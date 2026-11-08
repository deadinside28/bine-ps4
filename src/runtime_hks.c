// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Mods that replace single functions of a plain-text HKS file.
 *
 * The game's own action/script/c0000.hks is compiled byte code and is never edited here.  A mod
 * that ships the full plain-text file is the base; another mod (or the same one) places
 * <target>.override or <target>.patch.hks files with top-level `function Name(...) ... end`
 * definitions.  They are merged by name in the mod load order: the later definition wins and two
 * mods defining one function are reported.  The result is cached under <user>/modcache by the
 * hash of the final text, the way runtime_archive.c caches rebuilt archives.
 *
 * The parser only scans Lua-like syntax (strings, -- and --[[ ]] comments, nested
 * function/if/for/while/repeat blocks); nothing is executed. */
#define _GNU_SOURCE
#include "runtime_hks.h"
#include "runtime_mods.h"
#include "../gpu/shim/bb_env.h"
#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#define HKS_MAX (32u << 20) /* a plain-text script; the retail c0000.hks is 0.7 MiB */
#define HKS_CACHE 1024
#define HKS_DEPTH 256
#define HKS_REASON 256

typedef struct {
    char *name;
    size_t start, end; /* the `function` keyword .. the matching `end` */
} HksDef;

typedef struct {
    HksDef *items;
    size_t count, capacity;
    size_t return_start; /* a top-level `return`, where appended functions must go before */
    int has_return;
} HksDefs;

typedef struct {
    const char *text;
    size_t size, pos, line;
    char reason[HKS_REASON];
} Scanner;

typedef enum { TOKEN_EOF, TOKEN_WORD, TOKEN_OTHER } TokenKind;

typedef struct {
    TokenKind kind;
    size_t start, end, line;
} Token;

typedef enum { BLOCK_FUNCTION, BLOCK_IF, BLOCK_FOR, BLOCK_WHILE, BLOCK_REPEAT, BLOCK_DO } BlockKind;

typedef struct {
    BlockKind kind;
    int top;         /* the `function` started at the top level */
    int awaiting_do; /* for/while: its header `do` is not another block */
    char *name;
    size_t start;
} Frame;

typedef struct {
    const char *name;
    const char *text;
    size_t size;
    const char *mod;
    int used;
} HksOverride;

typedef struct {
    HksOverride *items;
    size_t count, capacity;
} HksOverrides;

typedef struct {
    char *data;
    size_t size, capacity;
} Buffer;

static void set_reason(char *reason, size_t size, const char *format, ...) {
    if (!reason || !size || reason[0]) return;
    va_list args;
    va_start(args, format);
    vsnprintf(reason, size, format, args);
    va_end(args);
}

static void copy_text(char *out, size_t size, const char *text) {
    if (!size) return;
    snprintf(out, size, "%s", text ? text : "");
}

/* The path as players write it (below dvdroot_ps4). */
static const char *display_path(const char *target) {
    return !strncasecmp(target, "dvdroot_ps4/", 12) ? target + 12 : target;
}

/* --- scanner ------------------------------------------------------------- */

static int long_open(const char *text, size_t size, size_t pos, size_t *body, int *level) {
    if (pos >= size || text[pos] != '[') return 0;
    size_t p = pos + 1;
    int n = 0;
    while (p < size && text[p] == '=') { ++p; ++n; }
    if (p >= size || text[p] != '[') return 0;
    *body = p + 1;
    *level = n;
    return 1;
}

/* Skips a long string/comment whose opener is at +pos+.  1 done, -1 broken, 0 not a long bracket. */
static int skip_long(Scanner *s, size_t pos) {
    size_t body = 0;
    int level = 0;
    if (!long_open(s->text, s->size, pos, &body, &level)) return 0;
    for (size_t i = body; i < s->size; ++i) {
        if (s->text[i] == '\n') ++s->line;
        if (s->text[i] != ']') continue;
        size_t j = i + 1;
        int n = 0;
        while (j < s->size && s->text[j] == '=') { ++j; ++n; }
        if (n == level && j < s->size && s->text[j] == ']') {
            s->pos = j + 1;
            return 1;
        }
    }
    set_reason(s->reason, sizeof(s->reason), "unclosed long string/comment");
    return -1;
}

/* Skips whitespace, line comments and block comments.  -1 when a long bracket is broken. */
static int skip_space(Scanner *s) {
    for (;;) {
        while (s->pos < s->size && isspace((unsigned char)s->text[s->pos])) {
            if (s->text[s->pos] == '\n') ++s->line;
            ++s->pos;
        }
        if (s->pos + 1 < s->size && s->text[s->pos] == '-' && s->text[s->pos + 1] == '-') {
            if (s->pos + 2 < s->size && s->text[s->pos + 2] == '[') {
                const int r = skip_long(s, s->pos + 2);
                if (r < 0) return -1;
                if (r > 0) continue;
            }
            s->pos += 2;
            while (s->pos < s->size && s->text[s->pos] != '\n') ++s->pos;
            continue;
        }
        return 0;
    }
}

static Token next_token(Scanner *s) {
    Token t = {TOKEN_EOF, s->pos, s->pos, s->line};
    if (skip_space(s)) {
        t.kind = TOKEN_EOF;
        return t;
    }
    t.line = s->line;
    t.start = s->pos;
    if (s->pos >= s->size) return t;
    const char c = s->text[s->pos];
    if (c == '"' || c == '\'') {
        ++s->pos;
        while (s->pos < s->size && s->text[s->pos] != c) {
            if (s->text[s->pos] == '\\' && s->pos + 1 < s->size) {
                if (s->text[s->pos + 1] == '\n') ++s->line;
                s->pos += 2;
                continue;
            }
            if (s->text[s->pos] == '\n') ++s->line;
            ++s->pos;
        }
        if (s->pos >= s->size) {
            set_reason(s->reason, sizeof(s->reason), "line %zu: unclosed string", t.line);
            t.kind = TOKEN_EOF;
            return t;
        }
        ++s->pos;
        t.kind = TOKEN_OTHER;
    } else if (c == '[') {
        const int r = skip_long(s, s->pos);
        if (r < 0) {
            t.kind = TOKEN_EOF;
            return t;
        }
        if (r > 0) t.kind = TOKEN_OTHER;
        else { ++s->pos; t.kind = TOKEN_OTHER; }
    } else if (isalpha((unsigned char)c) || c == '_') {
        while (s->pos < s->size &&
               (isalnum((unsigned char)s->text[s->pos]) || s->text[s->pos] == '_'))
            ++s->pos;
        t.kind = TOKEN_WORD;
    } else {
        ++s->pos;
        t.kind = TOKEN_OTHER;
    }
    t.end = s->pos;
    return t;
}

static int word_is(const Scanner *s, const Token *t, const char *word) {
    const size_t n = strlen(word);
    return t->end - t->start == n && !memcmp(s->text + t->start, word, n);
}

/* --- parser -------------------------------------------------------------- */

static int defs_add(HksDefs *defs, const char *name, size_t start, size_t end) {
    if (defs->count == defs->capacity) {
        const size_t capacity = defs->capacity ? defs->capacity * 2 : 64;
        HksDef *grown = realloc(defs->items, capacity * sizeof(*grown));
        if (!grown) return 0;
        defs->items = grown;
        defs->capacity = capacity;
    }
    char *copy = strdup(name);
    if (!copy) return 0;
    defs->items[defs->count++] = (HksDef){copy, start, end};
    return 1;
}

static void defs_free(HksDefs *defs) {
    for (size_t i = 0; i < defs->count; ++i) free(defs->items[i].name);
    free(defs->items);
    defs->items = NULL;
    defs->count = defs->capacity = 0;
}

/* The name after `function` (a dotted/colon name is kept as written). */
static char *read_name(Scanner *s, Token first) {
    size_t begin = first.start, end = first.end;
    for (;;) {
        const size_t save_pos = s->pos, save_line = s->line;
        Token sep = next_token(s);
        if (sep.kind != TOKEN_OTHER || sep.end - sep.start != 1 ||
            (s->text[sep.start] != '.' && s->text[sep.start] != ':')) {
            s->pos = save_pos;
            s->line = save_line;
            break;
        }
        Token part = next_token(s);
        if (part.kind != TOKEN_WORD) {
            s->pos = save_pos;
            s->line = save_line;
            break;
        }
        end = part.end;
    }
    char *name = strndup(s->text + begin, end - begin);
    if (!name) set_reason(s->reason, sizeof(s->reason), "out of memory");
    return name;
}

/* `x.return` is a field name, not the top-level statement that must stay last in a chunk. */
static int after_dot(const Scanner *s, size_t pos) {
    while (pos && isspace((unsigned char)s->text[pos - 1])) --pos;
    return pos && (s->text[pos - 1] == '.' || s->text[pos - 1] == ':');
}

/* +functions_only+: every top-level token must be a `function` definition (an override file).
 * Without it the text is a whole script: top-level assignments and calls are fine. */
static int parse_hks(const char *text, size_t size, int functions_only, HksDefs *defs,
                     char *reason, size_t reason_size) {
    Scanner s = {text, size, 0, 1, {0}};
    Frame stack[HKS_DEPTH];
    int depth = 0;
    int failed = 0;
    if (size >= 3 && (unsigned char)text[0] == 0xef && (unsigned char)text[1] == 0xbb &&
        (unsigned char)text[2] == 0xbf)
        s.pos = 3; /* UTF-8 BOM */
    while (!failed) {
        Token t = next_token(&s);
        if (s.reason[0]) { failed = 1; break; }
        if (t.kind == TOKEN_EOF) break;
        if (t.kind != TOKEN_WORD) {
            if (functions_only && depth == 0) {
                set_reason(s.reason, sizeof(s.reason),
                           "line %zu: only function definitions are allowed", t.line);
                failed = 1;
            }
            continue;
        }
        if (depth >= HKS_DEPTH) {
            set_reason(s.reason, sizeof(s.reason), "line %zu: blocks are nested too deeply", t.line);
            failed = 1;
            break;
        }
        if (word_is(&s, &t, "function")) {
            Token name_token = next_token(&s);
            if (s.reason[0]) { failed = 1; break; }
            const int anonymous = name_token.kind == TOKEN_OTHER &&
                                  name_token.end - name_token.start == 1 &&
                                  s.text[name_token.start] == '(';
            char *name = NULL;
            if (!anonymous) {
                if (name_token.kind != TOKEN_WORD) {
                    set_reason(s.reason, sizeof(s.reason), "line %zu: expected a function name",
                               name_token.line);
                    failed = 1;
                    break;
                }
                name = read_name(&s, name_token);
                if (!name) { failed = 1; break; }
            }
            const int top = depth == 0 && !anonymous;
            stack[depth++] = (Frame){BLOCK_FUNCTION, top, 0, name, t.start};
        } else if (word_is(&s, &t, "if")) {
            stack[depth++] = (Frame){BLOCK_IF, 0, 0, NULL, t.start};
        } else if (word_is(&s, &t, "for")) {
            stack[depth++] = (Frame){BLOCK_FOR, 0, 1, NULL, t.start};
        } else if (word_is(&s, &t, "while")) {
            stack[depth++] = (Frame){BLOCK_WHILE, 0, 1, NULL, t.start};
        } else if (word_is(&s, &t, "repeat")) {
            stack[depth++] = (Frame){BLOCK_REPEAT, 0, 0, NULL, t.start};
        } else if (word_is(&s, &t, "do")) {
            if (depth && (stack[depth - 1].kind == BLOCK_FOR ||
                          stack[depth - 1].kind == BLOCK_WHILE) &&
                stack[depth - 1].awaiting_do)
                stack[depth - 1].awaiting_do = 0;
            else
                stack[depth++] = (Frame){BLOCK_DO, 0, 0, NULL, t.start};
        } else if (word_is(&s, &t, "until")) {
            if (!depth || stack[depth - 1].kind != BLOCK_REPEAT) {
                set_reason(s.reason, sizeof(s.reason), "line %zu: unexpected until", t.line);
                failed = 1;
            } else {
                --depth;
            }
        } else if (word_is(&s, &t, "end")) {
            if (!depth) {
                set_reason(s.reason, sizeof(s.reason), "line %zu: unexpected end", t.line);
                failed = 1;
            } else {
                Frame frame = stack[--depth];
                if (frame.kind == BLOCK_REPEAT) {
                    set_reason(s.reason, sizeof(s.reason),
                               "line %zu: repeat expects until, not end", t.line);
                    free(frame.name);
                    failed = 1;
                } else if (frame.kind == BLOCK_FUNCTION && frame.top) {
                    if (!defs_add(defs, frame.name, frame.start, t.end)) {
                        set_reason(s.reason, sizeof(s.reason), "out of memory");
                        free(frame.name);
                        failed = 1;
                    } else {
                        free(frame.name);
                    }
                } else {
                    free(frame.name);
                }
            }
        } else if (word_is(&s, &t, "then") || word_is(&s, &t, "else") ||
                   word_is(&s, &t, "elseif")) {
            /* Part of an if block; it does not change the nesting. */
        } else if (!functions_only && depth == 0 && !defs->has_return &&
                   word_is(&s, &t, "return") && !after_dot(&s, t.start)) {
            /* Appended functions go before it: Lua wants a top-level return last. */
            defs->return_start = t.start;
            defs->has_return = 1;
        } else if (functions_only && depth == 0) {
            set_reason(s.reason, sizeof(s.reason),
                       "line %zu: only function definitions are allowed", t.line);
            failed = 1;
        }
    }
    const int unclosed = depth;
    while (depth > 0) free(stack[--depth].name);
    if (!failed && s.reason[0]) failed = 1;
    if (!failed && unclosed > 0) {
        set_reason(s.reason, sizeof(s.reason), "unclosed block");
        failed = 1;
    }
    if (!failed && functions_only && !defs->count) {
        set_reason(s.reason, sizeof(s.reason), "no function definitions");
        failed = 1;
    }
    if (!failed) return 1;
    set_reason(reason, reason_size, "%s", s.reason[0] ? s.reason : "syntax error");
    return 0;
}

/* --- overrides and the merged text --------------------------------------- */

static HksOverride *override_find(HksOverrides *overrides, const char *name) {
    for (size_t i = 0; i < overrides->count; ++i)
        if (!strcmp(overrides->items[i].name, name)) return &overrides->items[i];
    return NULL;
}

static int override_add(HksOverrides *overrides, const char *name, const char *text, size_t size,
                        const char *mod) {
    if (overrides->count == overrides->capacity) {
        const size_t capacity = overrides->capacity ? overrides->capacity * 2 : 16;
        HksOverride *grown = realloc(overrides->items, capacity * sizeof(*grown));
        if (!grown) return 0;
        overrides->items = grown;
        overrides->capacity = capacity;
    }
    char *copy = strdup(name);
    if (!copy) return 0;
    char *mod_copy = strdup(mod);
    if (!mod_copy) { free(copy); return 0; }
    overrides->items[overrides->count++] = (HksOverride){copy, text, size, mod_copy, 0};
    return 1;
}

static void overrides_free(HksOverrides *overrides) {
    for (size_t i = 0; i < overrides->count; ++i) {
        free((char *)overrides->items[i].name);
        free((char *)overrides->items[i].mod);
    }
    free(overrides->items);
    overrides->items = NULL;
    overrides->count = overrides->capacity = 0;
}

/* 1 when this is the last definition of its name (the one the script engine effectively uses). */
static int last_definition(const HksDefs *defs, size_t index) {
    for (size_t i = index + 1; i < defs->count; ++i)
        if (!strcmp(defs->items[i].name, defs->items[index].name)) return 0;
    return 1;
}

static int buffer_add(Buffer *buffer, const void *data, size_t size) {
    if (buffer->size + size + 1 > buffer->capacity) {
        size_t capacity = buffer->capacity ? buffer->capacity : 4096;
        while (capacity < buffer->size + size + 1) capacity *= 2;
        char *grown = realloc(buffer->data, capacity);
        if (!grown) return 0;
        buffer->data = grown;
        buffer->capacity = capacity;
    }
    memcpy(buffer->data + buffer->size, data, size);
    buffer->size += size;
    buffer->data[buffer->size] = 0;
    return 1;
}

static int buffer_text(Buffer *buffer, const char *text) {
    return buffer_add(buffer, text, strlen(text));
}

static void trim_span(const char **text, size_t *size) {
    const char *p = *text;
    size_t n = *size;
    while (n && isspace((unsigned char)*p)) { ++p; --n; }
    while (n && isspace((unsigned char)p[n - 1])) --n;
    *text = p;
    *size = n;
}

static int read_file(const char *path, char **out, size_t *size, char *reason,
                     size_t reason_size) {
    struct stat s;
    *out = NULL;
    *size = 0;
    if (stat(path, &s) || !S_ISREG(s.st_mode)) {
        set_reason(reason, reason_size, "cannot read %s: %s", path, strerror(errno));
        return 0;
    }
    if (s.st_size < 0 || (uint64_t)s.st_size > HKS_MAX) {
        set_reason(reason, reason_size, "%s is too large", path);
        return 0;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        set_reason(reason, reason_size, "cannot read %s: %s", path, strerror(errno));
        return 0;
    }
    const size_t n = (size_t)s.st_size;
    char *text = malloc(n + 1);
    if (!text) {
        fclose(f);
        set_reason(reason, reason_size, "out of memory for %s", path);
        return 0;
    }
    if (fread(text, 1, n, f) != n) {
        fclose(f);
        free(text);
        set_reason(reason, reason_size, "cannot read %s", path);
        return 0;
    }
    fclose(f);
    text[n] = 0;
    *out = text;
    *size = n;
    return 1;
}

/* Plain text, not the compiled HKS (which contains NUL bytes and starts with 0x1b). */
static int plain_text(const char *text, size_t size) {
    if (size && (unsigned char)text[0] == 0x1b) return 0;
    return memchr(text, 0, size) == NULL;
}

static uint64_t hash_add(uint64_t hash, const void *data, size_t size) {
    const unsigned char *p = data;
    for (size_t i = 0; i < size; ++i) {
        hash ^= p[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

/* A cache file with the content's hash in its name: a complete file of the expected size is the
 * same text, so the game may use it. */
static int cache_file(const char *dir, const char *data, size_t size, char *out, size_t out_size,
                      char *reason, size_t reason_size) {
    uint64_t hash = UINT64_C(1469598103934665603);
    hash = hash_add(hash, "bine-mod-hks-v1", sizeof("bine-mod-hks-v1") - 1);
    hash = hash_add(hash, data, size);
    if (snprintf(out, out_size, "%s/%016llx.hks", dir, (unsigned long long)hash) >= (int)out_size) {
        set_reason(reason, reason_size, "the cache path is too long");
        return 0;
    }
    struct stat s;
    if (!stat(out, &s) && S_ISREG(s.st_mode) && s.st_size == (off_t)size) return 1;
    if (mkdir(dir, 0755) && errno != EEXIST) {
        set_reason(reason, reason_size, "cannot create %s: %s", dir, strerror(errno));
        return 0;
    }
    char temp[HKS_CACHE + 64];
    snprintf(temp, sizeof(temp), "%s.%ld.tmp", out, (long)getpid());
    FILE *f = fopen(temp, "wb");
    if (!f) {
        set_reason(reason, reason_size, "cannot write %s: %s", temp, strerror(errno));
        return 0;
    }
    const int write_failed = fwrite(data, 1, size, f) != size;
    const int flush_failed = fflush(f) != 0 || fsync(fileno(f)) != 0;
    const int close_failed = fclose(f) != 0;
    if (write_failed || flush_failed || close_failed || rename(temp, out)) {
        unlink(temp);
        if (!stat(out, &s) && S_ISREG(s.st_mode) && s.st_size == (off_t)size) return 1;
        set_reason(reason, reason_size, "cannot place %s: %s", out, strerror(errno));
        return 0;
    }
    return 1;
}

static void build_target(const char *target, size_t first, size_t last, const char *cache_dir) {
    const char *shown = display_path(target);
    char base_source[HKS_CACHE], base_mod[160];
    int full_conflict = 0;
    if (!runtime_mods_script_base(target, base_source, sizeof(base_source), base_mod,
                                  sizeof(base_mod), &full_conflict)) {
        printf("Mods: script %s: no plain-text base; the game's own file is compiled. Add a mod "
               "with the full plain-text file (a base mod) to apply the override files.\n",
               shown);
        return;
    }
    char reason[HKS_REASON] = {0};
    char *base = NULL;
    size_t base_size = 0;
    if (!read_file(base_source, &base, &base_size, reason, sizeof(reason))) {
        printf("Mods: script %s: base \"%s\": %s (overrides are not applied)\n", shown, base_mod,
               reason);
        return;
    }
    if (!plain_text(base, base_size)) {
        printf("Mods: script %s: base \"%s\" is compiled HKS, not plain text; merging is "
               "impossible. Ship the full plain-text file in a mod.\n",
               shown, base_mod);
        free(base);
        return;
    }
    HksDefs defs = {0};
    if (!parse_hks(base, base_size, 0, &defs, reason, sizeof(reason))) {
        printf("Mods: script %s: base \"%s\": %s (overrides are not applied)\n", shown, base_mod,
               reason);
        defs_free(&defs);
        free(base);
        return;
    }

    HksOverrides overrides = {0};
    char **buffers = NULL;
    size_t buffer_count = 0, buffer_capacity = 0;
    int failed = 0, conflicts = 0;
    for (size_t i = first; i < last && !failed; ++i) {
        char patch_source[HKS_CACHE], patch_mod[160];
        if (!runtime_mods_script_patch((int)i, NULL, 0, patch_source, sizeof(patch_source),
                                       patch_mod, sizeof(patch_mod)))
            continue;
        char *text = NULL;
        size_t text_size = 0;
        if (!read_file(patch_source, &text, &text_size, reason, sizeof(reason))) {
            printf("Mods: script %s: %s: %s (skipped)\n", shown, patch_mod, reason);
            continue;
        }
        if (!plain_text(text, text_size)) {
            printf("Mods: script %s: %s: not a plain-text override (skipped)\n", shown, patch_mod);
            free(text);
            continue;
        }
        HksDefs patch_defs = {0};
        if (!parse_hks(text, text_size, 1, &patch_defs, reason, sizeof(reason))) {
            printf("Mods: script %s: %s: %s (skipped)\n", shown, patch_mod, reason);
            defs_free(&patch_defs);
            free(text);
            continue;
        }
        if (buffer_count == buffer_capacity) {
            const size_t capacity = buffer_capacity ? buffer_capacity * 2 : 8;
            char **grown = realloc(buffers, capacity * sizeof(*grown));
            if (!grown) {
                printf("Mods: script %s: out of memory (skipped)\n", shown);
                defs_free(&patch_defs);
                free(text);
                failed = 1;
                break;
            }
            buffers = grown;
            buffer_capacity = capacity;
        }
        buffers[buffer_count++] = text; /* the spans below point into it */
        for (size_t k = 0; k < patch_defs.count; ++k) {
            const char *body = text + patch_defs.items[k].start;
            size_t body_size = patch_defs.items[k].end - patch_defs.items[k].start;
            trim_span(&body, &body_size);
            HksOverride *known = override_find(&overrides, patch_defs.items[k].name);
            if (known) {
                if (strcmp(known->mod, patch_mod)) {
                    runtime_mods_add_function_conflict(target, patch_defs.items[k].name,
                                                       known->mod, patch_mod);
                    ++conflicts;
                    char *mod_copy = strdup(patch_mod);
                    if (!mod_copy) {
                        printf("Mods: script %s: out of memory (skipped)\n", shown);
                        failed = 1;
                        break;
                    }
                    free((char *)known->mod);
                    known->mod = mod_copy;
                }
                known->text = body;
                known->size = body_size;
            } else if (!override_add(&overrides, patch_defs.items[k].name, body, body_size,
                                     patch_mod)) {
                printf("Mods: script %s: out of memory (skipped)\n", shown);
                failed = 1;
                break;
            }
        }
        defs_free(&patch_defs);
    }
    if (!failed && overrides.count) {
        Buffer out = {0};
        size_t cursor = 0;
        for (size_t i = 0; i < defs.count && !failed; ++i) {
            const HksDef *def = &defs.items[i];
            HksOverride *replacement = last_definition(&defs, i) ? override_find(&overrides, def->name) : NULL;
            if (!replacement) continue;
            if (!buffer_add(&out, base + cursor, def->start - cursor) ||
                !buffer_add(&out, replacement->text, replacement->size) ||
                !buffer_text(&out, "\n")) {
                failed = 1;
                break;
            }
            cursor = def->end;
            replacement->used = 1;
        }
        size_t split = base_size;
        if (!failed && defs.has_return && defs.return_start >= cursor &&
            defs.return_start <= base_size)
            split = defs.return_start;
        if (!failed && !buffer_add(&out, base + cursor, split - cursor)) failed = 1;
        for (size_t i = 0; i < overrides.count && !failed; ++i) {
            HksOverride *override = &overrides.items[i];
            if (override->used) continue;
            if (out.size && out.data[out.size - 1] != '\n' && !buffer_text(&out, "\n")) {
                failed = 1;
                break;
            }
            if (!buffer_add(&out, override->text, override->size) ||
                !buffer_text(&out, "\n")) {
                failed = 1;
                break;
            }
            override->used = 1;
        }
        if (!failed && !buffer_add(&out, base + split, base_size - split)) failed = 1;
        if (!failed) {
            char cached[HKS_CACHE];
            if (cache_file(cache_dir, out.data, out.size, cached, sizeof(cached), reason,
                           sizeof(reason))) {
                if (!runtime_mods_set_generated_source(target, cached))
                    printf("Mods: script %s: the merged file is not in the file map\n", shown);
                int mods = 0, used = 0;
                for (size_t i = 0; i < overrides.count; ++i) {
                    if (!overrides.items[i].used) continue;
                    ++used;
                    int seen = 0;
                    for (size_t k = 0; k < i; ++k)
                        if (overrides.items[k].used &&
                            !strcmp(overrides.items[k].mod, overrides.items[i].mod))
                            seen = 1;
                    if (!seen) ++mods;
                }
                printf("Mods: script %s: base \"%s\"%s, %d function(s) from %d mod(s), %d "
                       "conflict(s) -> %s\n",
                       shown, base_mod,
                       full_conflict ? " (full-file replacements conflict; the later one is the "
                                       "base)"
                                     : "",
                       used, mods, conflicts, cached);
            } else {
                printf("Mods: script %s: %s (the base file is used)\n", shown, reason);
            }
        } else {
            printf("Mods: script %s: out of memory (the base file is used)\n", shown);
        }
        free(out.data);
    } else if (!failed) {
        printf("Mods: script %s: no usable function definitions (the base file is used)\n", shown);
    }
    for (size_t i = 0; i < buffer_count; ++i) free(buffers[i]);
    free(buffers);
    overrides_free(&overrides);
    defs_free(&defs);
    free(base);
}

void runtime_hks_build(const char *user) {
    const int patches = runtime_mods_script_patch_count();
    if (!patches) return;
    if (bb_env_off("BB_MOD_SCRIPTS")) {
        printf("Mods: script merging disabled by BB_MOD_SCRIPTS=0\n");
        return;
    }
    char cache_dir[HKS_CACHE];
    const char *configured = bb_env("BB_MOD_CACHE_DIR");
    if (configured && *configured) {
        copy_text(cache_dir, sizeof(cache_dir), configured);
    } else {
        snprintf(cache_dir, sizeof(cache_dir), "%s/modcache", user && *user ? user : "user");
    }
    if (strlen(cache_dir) + 32 >= sizeof(cache_dir)) {
        printf("Mods: the script cache path is too long: %s\n", cache_dir);
        return;
    }
    /* The patch list is sorted by target, then by mod load order. */
    size_t i = 0;
    while (i < (size_t)patches) {
        char target[HKS_CACHE], previous[HKS_CACHE];
        if (!runtime_mods_script_patch((int)i, target, sizeof(target), NULL, 0, NULL, 0)) {
            ++i;
            continue;
        }
        copy_text(previous, sizeof(previous), target);
        size_t j = i + 1;
        for (; j < (size_t)patches; ++j) {
            char next[HKS_CACHE];
            if (!runtime_mods_script_patch((int)j, next, sizeof(next), NULL, 0, NULL, 0)) break;
            if (strcasecmp(next, previous)) break;
        }
        build_target(previous, i, j, cache_dir);
        i = j;
    }
}
