// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* bine: folder mods with a mod.toml manifest.
 *
 * Every folder under the mods root is one mod: its files stand over the game's /app0 (and
 * /hostapp).  The manifests decide the load order (a higher priority is applied later and
 * wins), enabled.toml decides which mods run (the overlay's Mods page writes it for the next
 * start), and every path two mods provide is reported in the log and in conflicts.txt.
 *
 * A root without mod.toml is one loose mod (the BB_MODS_DIR behaviour of earlier versions).
 * run.sh/run.py still merge the legacy mods before the game starts; BB_MODS_LEGACY_MERGED
 * tells this module not to apply those a second time. */
#define _GNU_SOURCE
#include "runtime_mods.h"
#include "bine/mod_api.h"
#include "runtime_hks.h"
#include "../gpu/shim/bb_env.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#define MODS_MAX 64
#define MOD_PATH 1024
#define MOD_NAME 160
#define MOD_DESC 512
#define MOD_ID 96
#define MOD_VERSION 64
#define MOD_DEPS 8
#define MOD_GAMES 8
#define MAX_STATE_NAMES 128

/* The game folders a bare mod may start with (dvdroot_ps4 is implied). */
static const char *const game_folders[] = {
    "action", "adhoc", "chr", "event", "facegen", "font", "map", "menu", "movie", "msg",
    "mtd", "obj", "other", "param", "paramdef", "parts", "remo", "script", "sfx", "shader",
    "sound",
};

typedef struct {
    char dir[MOD_PATH];         /* the mod's folder */
    char folder[MOD_NAME];      /* the directory name: the state's stable key */
    char name[MOD_NAME];        /* mod.toml name, or the folder */
    char version[MOD_VERSION], author[MOD_NAME], description[MOD_DESC], game[24];
    char id[MOD_ID];            /* package id: unique across the load order */
    char license[MOD_NAME];
    char requires[MOD_DEPS][MOD_NAME], conflicts[MOD_DEPS][MOD_NAME];
    int require_count, conflict_count;
    char games[MOD_GAMES][24];  /* title ids this mod supports; empty: `game` or any */
    int game_count;
    int api;                    /* mods API the mod is written against (default 1) */
    int signed_package;         /* mod.sig is present (checked by tools/mod-install.sh) */
    int priority, order;
    int manifest_enabled;       /* mod.toml enabled (default 1) */
    int enabled;                /* after enabled.toml */
    int legacy;                 /* no mod.toml: the old loose-file layout */
    int locked;                 /* already merged by run.sh/run.py */
    int applied;                /* its files are in the overlay this run */
    int rejected, skipped;      /* not applied; reason says why */
    int relationship_skip;      /* skipped by the id/requires/conflicts checks: recomputable */
    char reason[256];
    char content_root[MOD_PATH]; /* host folder the files are read from */
    char prefix[24];             /* virtual first component, or empty */
    int files;
} Mod;

typedef struct {
    char *key;    /* case-folded path below /app0 */
    char *path;   /* the path as the mod wrote it (for listings) */
    char *source; /* host file */
    int mod;
    unsigned seq;
    int drop;
} ModFile;

typedef struct {
    char path[512], loser[MOD_NAME], winner[MOD_NAME];
} Conflict;

/* A `<target>.override` / `<target>.patch.hks` file: functions merged into the plain-text target
 * by src/runtime_hks.c.  Not part of the file overlay itself. */
typedef struct {
    char *target; /* the guest path below /app0 (dvdroot_ps4/action/script/c0000.hks) */
    char *source; /* host file */
    int mod;
    unsigned seq;
} ModPatch;

static Mod mods[MODS_MAX];
static int mod_count;
static ModFile *files;
static size_t file_count, file_capacity;
static ModPatch *patches;
static size_t patch_count, patch_capacity;
static Conflict *conflicts;
static int conflict_count, conflict_capacity;
static char root[MOD_PATH], enabled_file[MOD_PATH], conflicts_file[MOD_PATH];
static int configured;
static int changed;
static pthread_mutex_t state_lock=PTHREAD_MUTEX_INITIALIZER;

static void copy_string(char *to, size_t size, const char *from) {
    if (!size) return;
    if (!from) from = "";
    size_t n = strlen(from);
    if (n >= size) n = size - 1;
    memcpy(to, from, n);
    to[n] = 0;
}

/* out = a + "/" + b, truncated to size. */
static void join_path(char *out, size_t size, const char *a, const char *b) {
    if (!size) return;
    size_t n = strlen(a), m = strlen(b), used = 0;
    if (n >= size) n = size - 1;
    memcpy(out, a, n);
    used = n;
    if (used + 1 < size) out[used++] = '/';
    if (m > size - 1 - used) m = size - 1 - used;
    memcpy(out + used, b, m);
    out[used + m] = 0;
}

static char *trim(char *text) {
    while (*text && isspace((unsigned char)*text)) ++text;
    char *end = text + strlen(text);
    while (end > text && isspace((unsigned char)end[-1])) *--end = 0;
    return text;
}

static void fold(char *to, size_t size, const char *from) {
    size_t i = 0;
    for (; from[i] && i + 1 < size; ++i) to[i] = (char)tolower((unsigned char)from[i]);
    to[i] = 0;
}

static int directory(const char *path) {
    struct stat s;
    return !stat(path, &s) && S_ISDIR(s.st_mode);
}

static int regular(const char *path) {
    struct stat s;
    return !lstat(path, &s) && S_ISREG(s.st_mode);
}

/* An entry of +dir+ whose name matches +name+ ignoring case (mods made on Windows). */
static int child_path(const char *dir, const char *name, char *out, size_t size) {
    DIR *d = opendir(dir);
    if (!d) return 0;
    int found = 0;
    for (struct dirent *e; (e = readdir(d));) {
        if (!strcasecmp(e->d_name, name)) {
            join_path(out, size, dir, e->d_name);
            found = 1;
            break;
        }
    }
    closedir(d);
    return found;
}

static int child_dir(const char *dir, const char *name, char *out, size_t size) {
    if (!child_path(dir, name, out, size)) return 0;
    struct stat s;
    return !lstat(out, &s) && S_ISDIR(s.st_mode); /* a symlinked layout is not a mod */
}

static int game_folder(const char *name) {
    for (size_t i = 0; i < sizeof(game_folders) / sizeof(game_folders[0]); ++i)
        if (!strcasecmp(name, game_folders[i])) return 1;
    return 0;
}

/* Resolves +relative+ below +base+ component by component, matching case as the PS4 does. */
static int resolve_case(const char *base, const char *relative, char *out, size_t size) {
    copy_string(out, size, base);
    const char *p = relative;
    while (*p) {
        while (*p == '/') ++p;
        if (!*p) break;
        const char *end = strchr(p, '/');
        size_t n = end ? (size_t)(end - p) : strlen(p);
        if (n >= MOD_NAME) return 0;
        char part[MOD_NAME], next[MOD_PATH];
        memcpy(part, p, n);
        part[n] = 0;
        if (!child_path(out, part, next, sizeof(next))) return 0;
        copy_string(out, size, next);
        p += n;
    }
    return 1;
}

/* The part of a guest path below /app0 (or /hostapp).  A relative path is an app0 path too. */
static const char *relative_guest(const char *guest) {
    if (!guest || !guest[0]) return NULL;
    if (!strncmp(guest, "/app0/", 6)) return guest + 6;
    if (!strncmp(guest, "/hostapp/", 9)) return guest + 9;
    if (guest[0] == '/') return NULL;
    return guest;
}

/* The path below the mod's content root (its virtual prefix removed). */
static int mod_relative(const Mod *m, const char *relative, char *out, size_t size) {
    const char *rest = relative;
    if (m->prefix[0]) {
        size_t n = strlen(m->prefix);
        if (strncasecmp(rest, m->prefix, n) || (rest[n] && rest[n] != '/')) return 0;
        rest += n;
        while (*rest == '/') ++rest;
    } else if (strncasecmp(rest, "dvdroot_ps4", 11) ||
               (rest[11] && rest[11] != '/')) {
        return 0; /* metadata beside dvdroot_ps4 is not game content */
    }
    copy_string(out, size, rest);
    return 1;
}

/* --- mod.toml ------------------------------------------------------------ */

static int unquote(const char *value, char *out, size_t size) {
    if (*value != '"') return -1;
    ++value;
    size_t n = 0;
    while (*value && *value != '"') {
        char c = *value++;
        if (c == '\\') {
            if (!*value) return -1;
            c = *value++;
            if (c == 'n') c = '\n';
            else if (c == 't') c = '\t';
            else if (c != '\\' && c != '"') return -1;
        }
        if (n + 1 < size) out[n++] = c;
    }
    if (*value != '"') return -1;
    out[n] = 0;
    return 0;
}

/* Removes a # comment that is not inside a string. */
static void strip_comment(char *text) {
    int quoted = 0;
    for (char *p = text; *p; ++p) {
        if (*p == '\\' && quoted && p[1]) { ++p; continue; }
        if (*p == '"') quoted = !quoted;
        else if (*p == '#' && !quoted) { *p = 0; return; }
    }
}

static char *read_text(const char *path, size_t *length);

/* An array's closing bracket, outside a string. */
static int array_closed(const char *text) {
    int quoted = 0;
    for (const char *p = text; *p; ++p) {
        if (*p == '\\' && quoted && p[1]) { ++p; continue; }
        if (*p == '"') quoted = !quoted;
        else if (*p == ']' && !quoted) return 1;
    }
    return 0;
}

/* `[ "one", "two" ]`, with the comments already removed. */
static int parse_array(const char *value, char out[][MOD_NAME], int maximum, int *count,
                       char *reason, size_t reason_size, unsigned line) {
    const char *p = value;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != '[') {
        snprintf(reason, reason_size, "mod.toml line %u: expected an array", line);
        return -1;
    }
    ++p;
    int n = 0;
    for (;;) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
        if (!*p) {
            snprintf(reason, reason_size, "mod.toml line %u: unclosed array", line);
            return -1;
        }
        if (*p == ']') { ++p; break; }
        if (*p != '"') {
            snprintf(reason, reason_size, "mod.toml line %u: expected a quoted string in the array",
                     line);
            return -1;
        }
        ++p;
        char item[MOD_NAME];
        size_t used = 0;
        while (*p && *p != '"') {
            char c = *p++;
            if (c == '\\') {
                if (!*p) {
                    snprintf(reason, reason_size, "mod.toml line %u: unterminated escape", line);
                    return -1;
                }
                c = *p++;
                if (c == 'n') c = '\n';
                else if (c == 't') c = '\t';
                else if (c != '\\' && c != '"') {
                    snprintf(reason, reason_size, "mod.toml line %u: bad escape", line);
                    return -1;
                }
            }
            if (used + 1 < sizeof(item)) item[used++] = c;
        }
        if (*p != '"') {
            snprintf(reason, reason_size, "mod.toml line %u: unterminated string", line);
            return -1;
        }
        ++p;
        item[used] = 0;
        if (n >= maximum) {
            snprintf(reason, reason_size, "mod.toml line %u: more than %d array entries", line,
                     maximum);
            return -1;
        }
        copy_string(out[n++], MOD_NAME, item);
    }
    while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
    if (*p && *p != '#') {
        snprintf(reason, reason_size, "mod.toml line %u: unexpected text after the array", line);
        return -1;
    }
    *count = n;
    return 0;
}

static void join_names(char *out, size_t size, char values[][MOD_NAME], int count) {
    size_t used = 0;
    out[0] = 0;
    for (int i = 0; i < count; ++i) {
        const char *separator = i ? ", " : "";
        int written = snprintf(out + used, size - used, "%s%s", separator, values[i]);
        if (written < 0) break;
        used += (size_t)written;
        if (used >= size) { out[size - 1] = 0; break; }
    }
}

/* A manifest may span arrays over several lines (`params = [` in the SDK examples), so the lines
 * of one key are joined before the value is read.  Unknown keys are still consumed that way, and
 * otherwise ignored: a newer manifest loads in an older build. */
static int parse_manifest(const char *path, Mod *m, char *reason, size_t reason_size) {
    size_t length = 0;
    char *text = read_text(path, &length);
    if (!text) {
        snprintf(reason, reason_size, "cannot read mod.toml: %s", strerror(errno));
        return -1;
    }
    int result = 0;
    char *line = text;
    unsigned number = 0;
    while (*line) {
        char *next = strchr(line, '\n');
        if (next) *next++ = 0;
        else next = line + strlen(line);
        ++number;
        strip_comment(line);
        char *key_text = trim(line);
        if (!*key_text) { line = next; continue; }
        if (*key_text == '[') { /* optional tables: the known keys are accepted anywhere */
            if (!strchr(key_text, ']')) {
                snprintf(reason, reason_size, "mod.toml line %u: unclosed table", number);
                result = -1;
                break;
            }
            line = next;
            continue;
        }
        char *eq = strchr(key_text, '=');
        if (!eq) {
            snprintf(reason, reason_size, "mod.toml line %u: expected key = value", number);
            result = -1;
            break;
        }
        *eq = 0;
        char *key = trim(key_text), *value = trim(eq + 1);
        char joined[4096];
        if (value[0] == '[' && !array_closed(value)) {
            size_t used = strlen(value);
            if (used >= sizeof(joined)) {
                snprintf(reason, reason_size, "mod.toml line %u: array is too long", number);
                result = -1;
                break;
            }
            memcpy(joined, value, used + 1);
            while (!array_closed(joined)) {
                if (!*next) {
                    snprintf(reason, reason_size, "mod.toml line %u: unclosed array", number);
                    result = -1;
                    break;
                }
                char *continuation = next;
                next = strchr(next, '\n');
                if (next) *next++ = 0;
                else next = continuation + strlen(continuation);
                ++number;
                strip_comment(continuation);
                char *part = trim(continuation);
                size_t add = strlen(part);
                if (used + 1 + add >= sizeof(joined)) {
                    snprintf(reason, reason_size, "mod.toml line %u: array is too long", number);
                    result = -1;
                    break;
                }
                joined[used++] = ' ';
                memcpy(joined + used, part, add + 1);
                used += add;
            }
            if (result) break;
            value = joined;
        }
        char string[512];
        if (!strcmp(key, "name") || !strcmp(key, "version") || !strcmp(key, "author") ||
            !strcmp(key, "description") || !strcmp(key, "game") || !strcmp(key, "id") ||
            !strcmp(key, "license")) {
            if (unquote(value, string, sizeof(string))) {
                snprintf(reason, reason_size, "mod.toml line %u: expected a quoted string", number);
                result = -1;
                break;
            }
            if (!strcmp(key, "name")) copy_string(m->name, sizeof(m->name), string);
            else if (!strcmp(key, "version")) copy_string(m->version, sizeof(m->version), string);
            else if (!strcmp(key, "author")) copy_string(m->author, sizeof(m->author), string);
            else if (!strcmp(key, "description")) copy_string(m->description, sizeof(m->description), string);
            else if (!strcmp(key, "id")) copy_string(m->id, sizeof(m->id), string);
            else if (!strcmp(key, "license")) copy_string(m->license, sizeof(m->license), string);
            else copy_string(m->game, sizeof(m->game), string);
        } else if (!strcmp(key, "priority") || !strcmp(key, "order") || !strcmp(key, "api")) {
            char *end = NULL;
            errno = 0;
            long v = strtol(value, &end, 10);
            if (!*value || !end || *trim(end) || errno == ERANGE || v < INT_MIN || v > INT_MAX) {
                snprintf(reason, reason_size, "mod.toml line %u: expected an integer", number);
                result = -1;
                break;
            }
            if (!strcmp(key, "priority")) m->priority = (int)v;
            else if (!strcmp(key, "order")) m->order = (int)v;
            else m->api = (int)v;
        } else if (!strcmp(key, "enabled")) {
            if (!strcasecmp(value, "true")) m->manifest_enabled = 1;
            else if (!strcasecmp(value, "false")) m->manifest_enabled = 0;
            else {
                snprintf(reason, reason_size, "mod.toml line %u: expected true or false", number);
                result = -1;
                break;
            }
        } else if (!strcmp(key, "authors")) {
            char values[MOD_DEPS][MOD_NAME];
            int count = 0;
            if (parse_array(value, values, MOD_DEPS, &count, reason, reason_size, number)) {
                result = -1;
                break;
            }
            if (!m->author[0]) join_names(m->author, sizeof(m->author), values, count);
        } else if (!strcmp(key, "games")) {
            char values[MOD_GAMES][MOD_NAME];
            int count = 0;
            if (parse_array(value, values, MOD_GAMES, &count, reason, reason_size, number)) {
                result = -1;
                break;
            }
            m->game_count = count;
            for (int i = 0; i < count; ++i) copy_string(m->games[i], sizeof(m->games[i]), values[i]);
        } else if (!strcmp(key, "requires")) {
            if (parse_array(value, m->requires, MOD_DEPS, &m->require_count, reason, reason_size,
                            number)) {
                result = -1;
                break;
            }
        } else if (!strcmp(key, "conflicts")) {
            if (parse_array(value, m->conflicts, MOD_DEPS, &m->conflict_count, reason, reason_size,
                            number)) {
                result = -1;
                break;
            }
        }
        /* Unknown keys are left to later versions. */
        line = next;
    }
    if (!result && m->api > BINE_MOD_API_VERSION) {
        snprintf(m->reason, sizeof(m->reason),
                 "needs mods API %d, this build supports %d (update bine)", m->api,
                 BINE_MOD_API_VERSION);
        m->rejected = 1;
    } else if (!result && m->api < BINE_MOD_API_MIN) {
        snprintf(m->reason, sizeof(m->reason),
                 "mods API %d is not supported (this build supports %d..%d)", m->api,
                 BINE_MOD_API_MIN, BINE_MOD_API_VERSION);
        m->rejected = 1;
    }
    free(text);
    return result;
}

/* --- enabled.toml -------------------------------------------------------- */

static char *read_text(const char *path, size_t *length) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) || (*length = (size_t)ftell(f)) > (4u << 20)) { fclose(f); return NULL; }
    rewind(f);
    char *text = malloc(*length + 1);
    if (!text) { fclose(f); return NULL; }
    if (fread(text, 1, *length, f) != *length) { free(text); fclose(f); return NULL; }
    text[*length] = 0;
    fclose(f);
    return text;
}

static const char *find_key(const char *text, const char *key) {
    size_t n = strlen(key);
    for (const char *p = text; (p = strstr(p, key)); p += n) {
        if (p > text && p[-1] != '\n' && !isspace((unsigned char)p[-1])) continue;
        const char *line = p;
        while (line > text && line[-1] != '\n') --line;
        while (*line == ' ' || *line == '\t') ++line;
        if (line != p) continue; /* a key after other text or a comment is not state */
        const char *q = p + n;
        while (*q == ' ' || *q == '\t') ++q;
        if (*q == '=') return q + 1;
    }
    return NULL;
}

static int string_array(const char *text, const char *key, char names[][MOD_NAME], int maximum) {
    const char *p = find_key(text, key);
    if (!p) return 0;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != '[') return 0;
    ++p;
    int count = 0;
    for (;;) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
        if (*p == '#') { while (*p && *p != '\n') ++p; continue; }
        if (*p == ']' || !*p) break;
        if (*p != '"') break;
        char value[MOD_NAME];
        size_t n = 0;
        ++p;
        while (*p && *p != '"') {
            char c = *p++;
            if (c == '\\' && *p) c = *p++;
            if (n + 1 < sizeof(value)) value[n++] = c;
        }
        if (*p != '"') break;
        ++p;
        value[n] = 0;
        if (count < maximum) copy_string(names[count++], MOD_NAME, value);
    }
    return count;
}

static void put_quoted(FILE *f, const char *text) {
    fputc('"', f);
    for (const char *p = text; *p; ++p) {
        if (*p == '"' || *p == '\\') fputc('\\', f);
        fputc(*p, f);
    }
    fputc('"', f);
}

static int save_state(void) {
    if (!root[0]) return 0;
    char temp[MOD_PATH + 16];
    snprintf(temp, sizeof(temp), "%s.bbtmp", enabled_file);
    FILE *f = fopen(temp, "w");
    if (!f) {
        printf("Mods: cannot write %s: %s\n", enabled_file, strerror(errno));
        return 0;
    }
    fprintf(f, "# bine mods: state for the next start (the game's Mods page writes it)\n");
    fprintf(f, "order = [");
    int first = 1;
    for (int i = 0; i < mod_count; ++i) {
        if (mods[i].locked) continue;
        if (!first) fprintf(f, ", ");
        put_quoted(f, mods[i].folder);
        first = 0;
    }
    fprintf(f, "]\n\nenabled = [");
    first = 1;
    for (int i = 0; i < mod_count; ++i) {
        if (mods[i].locked || !mods[i].enabled) continue;
        if (!first) fprintf(f, ", ");
        put_quoted(f, mods[i].folder);
        first = 0;
    }
    fprintf(f, "]\n\ndisabled = [");
    first = 1;
    for (int i = 0; i < mod_count; ++i) {
        if (mods[i].locked || mods[i].enabled) continue;
        if (!first) fprintf(f, ", ");
        put_quoted(f, mods[i].folder);
        first = 0;
    }
    fprintf(f, "]\n");
    if (!fclose(f) && !rename(temp, enabled_file)) return 1;
    printf("Mods: cannot save %s\n", enabled_file);
    unlink(temp);
    return 0;
}

/* --- discovery ----------------------------------------------------------- */

static int manifest_exists(const char *dir, char *path, size_t size) {
    return child_path(dir, "mod.toml", path, size) && regular(path);
}

static int sdk_folder(const char *name);

/* A mods root that is itself one loose overlay: dvdroot_ps4 directly, or the game's folders
 * directly.  A root with app0/, a serial folder or a mod folder is a collection, not one mod. */
static int root_loose_layout(const char *dir) {
    char dvd[MOD_PATH];
    if (child_dir(dir, "dvdroot_ps4", dvd, sizeof(dvd))) return 1;
    int folders = 0, foreign = 0;
    DIR *d = opendir(dir);
    if (!d) return 0;
    for (struct dirent *e; (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char full[MOD_PATH];
        join_path(full, sizeof(full), dir, e->d_name);
        if (!directory(full)) continue;
        ++folders;
        if (!game_folder(e->d_name) && !sdk_folder(e->d_name)) foreign = 1;
    }
    closedir(d);
    return folders && !foreign;
}

/* The mods SDK's own folders (docs/MODDING.md): a mod may carry only these, with no game files
 * at all (a pass, an injection, a Lua script or replaced textures). */
static int sdk_folder(const char *name) {
    return !strcasecmp(name, "scripts") || !strcasecmp(name, "shaders") ||
           !strcasecmp(name, "passes") || !strcasecmp(name, "textures");
}

/* A mod whose content is only the SDK folders, plus metadata files.  Other content folders
 * disqualify it, so a top-level scripts/ does not hide a mod's app0/, <serial>/ or bare game
 * folders. */
static int sdk_only_layout(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return 0;
    int content = 0;
    for (struct dirent *e; (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char full[MOD_PATH];
        join_path(full, sizeof(full), dir, e->d_name);
        if (directory(full)) {
            if (!sdk_folder(e->d_name)) {
                closedir(d);
                return 0;
            }
            content = 1;
            continue;
        }
        if (!regular(full)) continue;
        const char *dot = strrchr(e->d_name, '.');
        if (!dot || (strcasecmp(dot, ".txt") && strcasecmp(dot, ".md") &&
                     strcasecmp(dot, ".toml") && strcasecmp(dot, ".jpg") &&
                     strcasecmp(dot, ".png") && strcasecmp(dot, ".ini") &&
                     strcasecmp(dot, ".json") && strcasecmp(dot, ".sig"))) {
            closedir(d);
            return 0;
        }
    }
    closedir(d);
    return content;
}

static int content_layout(const char *dir, const char *serial, char *base, size_t base_size,
                          char *prefix, size_t prefix_size, int depth) {
    if (depth > 4 || !directory(dir)) return 0;
    char dvd[MOD_PATH];
    if (child_dir(dir, "dvdroot_ps4", dvd, sizeof(dvd))) {
        copy_string(base, base_size, dir);
        prefix[0] = 0;
        return 1;
    }
    char app0[MOD_PATH];
    if (child_dir(dir, "app0", app0, sizeof(app0)) &&
        child_dir(app0, "dvdroot_ps4", dvd, sizeof(dvd))) {
        copy_string(base, base_size, app0);
        prefix[0] = 0;
        return 1;
    }
    if (serial && serial[0]) {
        char serial_dir[MOD_PATH];
        if (child_dir(dir, serial, serial_dir, sizeof(serial_dir)) &&
            child_dir(serial_dir, "dvdroot_ps4", dvd, sizeof(dvd))) {
            copy_string(base, base_size, serial_dir);
            prefix[0] = 0;
            return 1;
        }
    }
    /* A serial folder of another game (the mod author's own dump). */
    DIR *d = opendir(dir);
    if (d) {
        for (struct dirent *e; (e = readdir(d));) {
            if (!strncmp(e->d_name, "CUSA", 4) && strlen(e->d_name) == 9) {
                char serial_dir[MOD_PATH];
                if (child_dir(dir, e->d_name, serial_dir, sizeof(serial_dir)) &&
                    child_dir(serial_dir, "dvdroot_ps4", dvd, sizeof(dvd))) {
                    copy_string(base, base_size, serial_dir);
                    prefix[0] = 0;
                    closedir(d);
                    return 1;
                }
            }
        }
        closedir(d);
    }
    /* The mods SDK's own content (scripts/, shaders/, passes/, textures/): the mod folder is the
     * root the Lua, pass and injection loaders read from.  After the game layouts above. */
    if (sdk_only_layout(dir)) {
        copy_string(base, base_size, dir);
        prefix[0] = 0;
        return 1;
    }
    /* The game's folders directly: chr/, parts/, ... */
    int folders = 0, foreign = 0;
    d = opendir(dir);
    if (d) {
        for (struct dirent *e; (e = readdir(d));) {
            if (e->d_name[0] == '.') continue;
            char full[MOD_PATH];
            join_path(full, sizeof(full), dir, e->d_name);
            if (!directory(full)) continue;
            ++folders;
            if (!game_folder(e->d_name) && !sdk_folder(e->d_name)) foreign = 1;
        }
        closedir(d);
    }
    if (folders && !foreign) {
        copy_string(base, base_size, dir);
        copy_string(prefix, prefix_size, "dvdroot_ps4");
        return 1;
    }
    /* One wrapper folder (an archive extracted into a folder of its name); readme and images
     * beside it are fine. */
    char only[MOD_PATH];
    int wrappers = 0, files = 0;
    d = opendir(dir);
    if (d) {
        for (struct dirent *e; (e = readdir(d));) {
            if (e->d_name[0] == '.') continue;
            char full[MOD_PATH];
            join_path(full, sizeof(full), dir, e->d_name);
            if (directory(full)) {
                if (++wrappers == 1) copy_string(only, sizeof(only), full);
            } else if (regular(full)) {
                const char *dot = strrchr(e->d_name, '.');
                if (!dot || (strcasecmp(dot, ".txt") && strcasecmp(dot, ".md") &&
                             strcasecmp(dot, ".toml") && strcasecmp(dot, ".jpg") &&
                             strcasecmp(dot, ".png") && strcasecmp(dot, ".ini") &&
                             strcasecmp(dot, ".json") && strcasecmp(dot, ".sig")))
                    ++files;
            }
        }
        closedir(d);
    }
    if (wrappers == 1 && !files)
        return content_layout(only, serial, base, base_size, prefix, prefix_size, depth + 1);
    return 0;
}

static int add_file(Mod *m, const char *relative, const char *source, unsigned seq) {
    if (file_count == file_capacity) {
        size_t capacity = file_capacity ? file_capacity * 2 : 256;
        ModFile *grown = realloc(files, capacity * sizeof(*files));
        if (!grown) return -1;
        files = grown;
        file_capacity = capacity;
    }
    ModFile *entry = &files[file_count];
    entry->key = strdup(relative);
    entry->path = strdup(relative);
    entry->source = strdup(source);
    if (!entry->key || !entry->path || !entry->source) {
        free(entry->key); free(entry->path); free(entry->source);
        return -1;
    }
    for (char *p = entry->key; *p; ++p) *p = (char)tolower((unsigned char)*p);
    entry->mod = (int)(m - mods);
    entry->seq = seq;
    entry->drop = 0;
    ++file_count;
    return 1;
}

/* `X.hks.override` and `X.hks.patch.hks` are script patches for X.hks, not game files. */
static int script_override_target(const char *path, char *target, size_t size) {
    const size_t n = strlen(path);
    size_t cut = 0;
    if (n > 9 && !strcasecmp(path + n - 9, ".override")) cut = 9;
    else if (n > 10 && !strcasecmp(path + n - 10, ".patch.hks")) cut = 10;
    if (!cut || n - cut <= 4 || strncasecmp(path + n - cut - 4, ".hks", 4)) return 0;
    const size_t base = n - cut;
    if (base >= size) return 0;
    memcpy(target, path, base);
    target[base] = 0;
    return 1;
}

static int add_patch(Mod *m, const char *target, const char *source, unsigned seq) {
    if (patch_count == patch_capacity) {
        size_t capacity = patch_capacity ? patch_capacity * 2 : 16;
        ModPatch *grown = realloc(patches, capacity * sizeof(*patches));
        if (!grown) return -1;
        patches = grown;
        patch_capacity = capacity;
    }
    ModPatch *entry = &patches[patch_count];
    entry->target = strdup(target);
    entry->source = strdup(source);
    if (!entry->target || !entry->source) {
        free(entry->target);
        free(entry->source);
        return -1;
    }
    entry->mod = (int)(m - mods);
    entry->seq = seq;
    ++patch_count;
    return 1;
}

static int walk_mod(Mod *m, const char *dir, const char *relative, unsigned *seq, int bare) {
    DIR *d = opendir(dir);
    if (!d) {
        snprintf(m->reason, sizeof(m->reason), "cannot read %s: %s", dir, strerror(errno));
        m->rejected = 1;
        return -1;
    }
    for (struct dirent *e; (e = readdir(d));) {
        if (e->d_name[0] == '.') continue;
        char full[MOD_PATH], next[MOD_PATH];
        join_path(full, sizeof(full), dir, e->d_name);
        if (relative[0]) join_path(next, sizeof(next), relative, e->d_name);
        else copy_string(next, sizeof(next), e->d_name);
        struct stat s;
        if (lstat(full, &s)) continue;
#ifdef S_ISLNK
        if (S_ISLNK(s.st_mode)) {
            snprintf(m->reason, sizeof(m->reason), "symlinks are unsupported: %.200s", full);
            m->rejected = 1;
            closedir(d);
            return -1;
        }
#endif
        if (S_ISDIR(s.st_mode)) {
            /* The SDK's folders are not game content, even in a bare layout whose game folders
             * imply dvdroot_ps4. */
            if (!relative[0] && bare && sdk_folder(e->d_name)) continue;
            if (walk_mod(m, full, next, seq, bare)) { closedir(d); return -1; }
            continue;
        }
        if (!S_ISREG(s.st_mode)) continue;
        /* Executable/system replacements are refused as a whole mod, as scripts/mods.py
         * does; any other file beside dvdroot_ps4 (readme, screenshot, mod.toml) is metadata
         * and ignored.  A bare mod's root files are metadata as well (its game paths all start
         * with a game folder). */
        if (!strcasecmp(next, "eboot.bin") || !strcasecmp(next, "sce_module") ||
            !strcasecmp(next, "sce_sys")) {
            snprintf(m->reason, sizeof(m->reason),
                     "executable/system replacement is unsupported: %.200s", next);
            m->rejected = 1;
            closedir(d);
            return -1;
        }
        if (bare && !strchr(next, '/')) continue;
        char guest[MOD_PATH], key[MOD_PATH];
        if (m->prefix[0]) join_path(guest, sizeof(guest), m->prefix, next);
        else copy_string(guest, sizeof(guest), next);
        fold(key, sizeof(key), guest);
        if (strncmp(key, "dvdroot_ps4/", 12)) continue;
        char patch_target[MOD_PATH];
        if (script_override_target(guest, patch_target, sizeof(patch_target))) {
            if (add_patch(m, patch_target, full, (*seq)++) < 0) {
                snprintf(m->reason, sizeof(m->reason), "out of memory");
                m->rejected = 1;
                closedir(d);
                return -1;
            }
            ++m->files;
            continue;
        }
        int added = add_file(m, guest, full, (*seq)++);
        if (added < 0) {
            snprintf(m->reason, sizeof(m->reason), "out of memory");
            m->rejected = 1;
            closedir(d);
            return -1;
        }
        m->files += added;
    }
    closedir(d);
    return 0;
}

static int mod_compare(const void *a, const void *b) {
    const Mod *x = a, *y = b;
    if (x->rejected != y->rejected) return x->rejected ? 1 : -1;
    if (x->priority != y->priority) return x->priority < y->priority ? -1 : 1;
    if (x->order != y->order) return x->order < y->order ? -1 : 1;
    return strcasecmp(x->folder, y->folder);
}

/* --- package relationships (docs/MODDING.md, "Mod packages") --------------- */

typedef struct {
    char id[MOD_NAME];
    char op[3];              /* "", >=, >, <=, <, = */
    char version[MOD_VERSION];
} Requirement;

/* A loose `MAJOR[.MINOR[.PATCH]][-pre][+build]`: older manifests say "1.0" and keep loading. */
static int version_like(const char *text) {
    const char *p = text;
    if (!p || !*p || !isdigit((unsigned char)*p)) return 0;
    while (isdigit((unsigned char)*p)) ++p;
    for (int part = 1; part < 3 && *p == '.'; ++part) {
        ++p;
        if (!isdigit((unsigned char)*p)) return 0;
        while (isdigit((unsigned char)*p)) ++p;
    }
    if (*p == '-' || *p == '+') {
        ++p;
        if (!*p) return 0;
        while (*p && !isspace((unsigned char)*p)) ++p;
    }
    return !*p;
}

static int has_prerelease(const char *text) {
    const char *dash = strchr(text, '-');
    const char *plus = strchr(text, '+');
    return dash && (!plus || dash < plus);
}

static int version_compare(const char *a, const char *b) {
    unsigned long long va[3] = {0, 0, 0}, vb[3] = {0, 0, 0};
    const char *pa = a, *pb = b;
    for (int i = 0; i < 3; ++i) {
        char *end = NULL;
        unsigned long long v = strtoull(pa, &end, 10);
        if (end != pa) { va[i] = v; pa = end; }
        else break;
        if (i < 2 && *pa == '.') ++pa;
        else if (i < 2) break;
    }
    for (int i = 0; i < 3; ++i) {
        char *end = NULL;
        unsigned long long v = strtoull(pb, &end, 10);
        if (end != pb) { vb[i] = v; pb = end; }
        else break;
        if (i < 2 && *pb == '.') ++pb;
        else if (i < 2) break;
    }
    for (int i = 0; i < 3; ++i) {
        if (va[i] != vb[i]) return va[i] < vb[i] ? -1 : 1;
    }
    const int a_pre = has_prerelease(a), b_pre = has_prerelease(b);
    if (a_pre != b_pre) return a_pre ? -1 : 1;
    return 0;
}

/* "id", "id >= 1.2.0", "id < 2.0" or "id 1.2.0" (exact). */
static int parse_requirement(const char *text, Requirement *req, char *reason, size_t size) {
    memset(req, 0, sizeof(*req));
    const char *p = text;
    while (isspace((unsigned char)*p)) ++p;
    size_t n = 0;
    while (*p && !isspace((unsigned char)*p) && *p != '<' && *p != '>' && *p != '=') {
        const unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) {
            snprintf(reason, size, "\"%.80s\": the id has an unsupported character", text);
            return -1;
        }
        if (n + 1 >= sizeof(req->id)) {
            snprintf(reason, size, "\"%.80s\": the id is too long", text);
            return -1;
        }
        req->id[n++] = (char)c;
        ++p;
    }
    if (!n) {
        snprintf(reason, size, "\"%.80s\": a dependency has no id", text);
        return -1;
    }
    while (isspace((unsigned char)*p)) ++p;
    if (!*p) return 0;
    if (*p == '>' && p[1] == '=') { copy_string(req->op, sizeof(req->op), ">="); p += 2; }
    else if (*p == '<' && p[1] == '=') { copy_string(req->op, sizeof(req->op), "<="); p += 2; }
    else if (*p == '=' && p[1] == '=') { copy_string(req->op, sizeof(req->op), "="); p += 2; }
    else if (*p == '>' || *p == '<' || *p == '=') {
        req->op[0] = *p++;
        req->op[1] = 0;
    } else {
        copy_string(req->op, sizeof(req->op), "=");
    }
    while (isspace((unsigned char)*p)) ++p;
    copy_string(req->version, sizeof(req->version), p);
    char *end = req->version + strlen(req->version);
    while (end > req->version && isspace((unsigned char)end[-1])) *--end = 0;
    if (!req->version[0]) {
        snprintf(reason, size, "\"%.80s\": a version is required after the operator", text);
        return -1;
    }
    if (!version_like(req->version)) {
        snprintf(reason, size, "\"%.60s\": \"%.30s\" is not a version", text, req->version);
        return -1;
    }
    return 0;
}

static void requirement_label(const Requirement *req, char *out, size_t size) {
    char text[MOD_NAME + MOD_VERSION + 4];
    if (req->version[0]) snprintf(text, sizeof(text), "%s %s %s", req->id, req->op, req->version);
    else snprintf(text, sizeof(text), "%s", req->id);
    copy_string(out, size, text);
}

static int version_satisfies(const char *found, const Requirement *req) {
    if (!req->version[0]) return 1;
    const int cmp = version_compare(found ? found : "", req->version);
    if (!strcmp(req->op, ">=")) return cmp >= 0;
    if (!strcmp(req->op, ">")) return cmp > 0;
    if (!strcmp(req->op, "<=")) return cmp <= 0;
    if (!strcmp(req->op, "<")) return cmp < 0;
    return cmp == 0;
}

/* An enabled provider for a dependency or a conflict: a skipped mod cannot satisfy either. */
static Mod *find_mod_by_id(const char *id, const Mod *self) {
    for (int i = 0; i < mod_count; ++i) {
        Mod *m = &mods[i];
        if (m == self || m->rejected || m->skipped || !m->enabled || !m->id[0]) continue;
        if (!strcmp(m->id, id)) return m;
    }
    return NULL;
}

/* `id` is the package's identity: a second *enabled* folder with the same id is not applied. */
static void check_duplicate_ids(void) {
    for (int i = 0; i < mod_count; ++i) {
        Mod *m = &mods[i];
        if (m->rejected || m->skipped || !m->enabled || !m->id[0]) continue;
        for (int j = 0; j < i; ++j) {
            if (mods[j].rejected || mods[j].skipped || !mods[j].enabled ||
                strcmp(mods[j].id, m->id))
                continue;
            snprintf(m->reason, sizeof(m->reason), "duplicate id \"%.60s\" (also used by \"%.60s\")",
                     m->id, mods[j].folder);
            m->skipped = 1;
            m->relationship_skip = 1;
            break;
        }
    }
}

/* The Mods page can change `enabled` while the game runs: passes, injections and Lua re-poll, so
 * the id/dependency/conflict verdict has to be recomputed, not only at startup. */
static void clear_relationship_skips(void) {
    for (int i = 0; i < mod_count; ++i) {
        Mod *m = &mods[i];
        if (!m->relationship_skip) continue;
        m->relationship_skip = 0;
        m->skipped = 0;
        m->reason[0] = 0;
    }
}

/* Missing/disabled dependencies and declared conflicts skip only the mod that declares them; the
 * game and the other mods keep loading.  Repeats until a skipped provider cannot leave a dependent
 * looking satisfied. */
static void resolve_relationships(void) {
    check_duplicate_ids();
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < mod_count; ++i) {
            Mod *m = &mods[i];
            if (m->rejected || m->skipped || !m->enabled) continue;
            for (int r = 0; r < m->require_count; ++r) {
                Requirement req;
                char why[128] = "";
                if (parse_requirement(m->requires[r], &req, why, sizeof(why))) {
                    snprintf(m->reason, sizeof(m->reason), "bad requires entry: %s", why);
                    m->skipped = 1;
                    m->relationship_skip = 1;
                    changed = 1;
                    break;
                }
                char label[MOD_NAME + MOD_VERSION];
                requirement_label(&req, label, sizeof(label));
                Mod *dep = find_mod_by_id(req.id, m);
                if (!dep) {
                    snprintf(m->reason, sizeof(m->reason),
                             "needs \"%.120s\", but it is not installed or enabled", label);
                    m->skipped = 1;
                    m->relationship_skip = 1;
                    changed = 1;
                    break;
                }
                if (!version_satisfies(dep->version, &req)) {
                    snprintf(m->reason, sizeof(m->reason),
                             "needs \"%.120s\", but \"%.60s\" is version \"%.40s\"", label,
                             dep->folder, dep->version[0] ? dep->version : "unknown");
                    m->skipped = 1;
                    m->relationship_skip = 1;
                    changed = 1;
                    break;
                }
            }
            if (m->skipped) continue;
            for (int c = 0; c < m->conflict_count; ++c) {
                Requirement req;
                char why[128] = "";
                if (parse_requirement(m->conflicts[c], &req, why, sizeof(why))) {
                    snprintf(m->reason, sizeof(m->reason), "bad conflicts entry: %s", why);
                    m->skipped = 1;
                    m->relationship_skip = 1;
                    changed = 1;
                    break;
                }
                Mod *other = find_mod_by_id(req.id, m);
                if (other && version_satisfies(other->version, &req)) {
                    snprintf(m->reason, sizeof(m->reason),
                             "conflicts with \"%.80s\" (\"%.80s\" is enabled)", req.id,
                             other->folder);
                    m->skipped = 1;
                    m->relationship_skip = 1;
                    changed = 1;
                    break;
                }
            }
        }
    }
}

static void apply_order(char names[][MOD_NAME], int count) {
    if (count <= 0) return;
    Mod ordered[MODS_MAX];
    int used[MODS_MAX] = {0}, n = 0;
    for (int k = 0; k < count; ++k) {
        for (int i = 0; i < mod_count; ++i) {
            if (!used[i] && !strcmp(mods[i].folder, names[k])) {
                ordered[n++] = mods[i];
                used[i] = 1;
                break;
            }
        }
    }
    for (int i = 0; i < mod_count; ++i)
        if (!used[i]) ordered[n++] = mods[i];
    memcpy(mods, ordered, sizeof(Mod) * (size_t)n);
}

static int add_mod(const char *dir, const char *folder, const char *serial, int locked) {
    char manifest[MOD_PATH];
    const int has_manifest = manifest_exists(dir, manifest, sizeof(manifest));
    if (!has_manifest && locked) {
        /* run.sh/run.py already merged this loose mod.  Keep it in the list so the page can
         * say so, but it contributes no files here.  Folders that are not mods are skipped. */
        char base[MOD_PATH], prefix[24];
        if (!content_layout(dir, serial, base, sizeof(base), prefix, sizeof(prefix), 0)) return 0;
        if (mod_count >= MODS_MAX) return 0;
        snprintf(mods[mod_count].dir, sizeof(mods[0].dir), "%s", dir);
        copy_string(mods[mod_count].folder, sizeof(mods[0].folder), folder);
        copy_string(mods[mod_count].name, sizeof(mods[0].name), folder);
        mods[mod_count].legacy = 1;
        mods[mod_count].enabled = 1;
        mods[mod_count].manifest_enabled = 1;
        mods[mod_count].locked = 1;
        ++mod_count;
        return 1;
    }
    char base[MOD_PATH], prefix[24];
    if (!content_layout(dir, serial, base, sizeof(base), prefix, sizeof(prefix), 0)) {
        if (!has_manifest) return 0; /* not a mod folder: nothing to report */
        if (mod_count >= MODS_MAX) return 0;
        Mod *m = &mods[mod_count++];
        memset(m, 0, sizeof(*m));
        copy_string(m->dir, sizeof(m->dir), dir);
        copy_string(m->folder, sizeof(m->folder), folder);
        copy_string(m->name, sizeof(m->name), folder);
        m->manifest_enabled = 1;
        m->api = BINE_MOD_API_MIN;
        copy_string(m->reason, sizeof(m->reason),
                    "no game files (dvdroot_ps4 or chr/, ...) and no SDK content "
                    "(scripts/, shaders/, passes/ or textures/)");
        m->rejected = 1;
        return 1;
    }
    if (mod_count >= MODS_MAX) {
        printf("Mods: more than %d mods: %s is ignored\n", MODS_MAX, folder);
        return 0;
    }
    Mod *m = &mods[mod_count++];
    memset(m, 0, sizeof(*m));
    copy_string(m->dir, sizeof(m->dir), dir);
    copy_string(m->folder, sizeof(m->folder), folder);
    copy_string(m->name, sizeof(m->name), folder);
    copy_string(m->content_root, sizeof(m->content_root), base);
    copy_string(m->prefix, sizeof(m->prefix), prefix);
    m->legacy = !has_manifest;
    m->manifest_enabled = 1;
    m->api = BINE_MOD_API_MIN; /* a manifest without `api` is version 1 */
    /* An id is a package identity, not a folder name: tools/mod-install.sh writes the folder. */
    char signature[MOD_PATH];
    m->signed_package = child_path(dir, "mod.sig", signature, sizeof(signature)) &&
                        regular(signature);
    if (!has_manifest) {
        if (bb_env_on("BB_MOD_REQUIRE_SIGNED") && !m->signed_package) {
            copy_string(m->reason, sizeof(m->reason),
                        "BB_MOD_REQUIRE_SIGNED=1: the loose mod has no mod.sig signature");
            m->skipped = 1;
        }
        return 1;
    }
    char reason[256];
    if (parse_manifest(manifest, m, reason, sizeof(reason))) {
        copy_string(m->reason, sizeof(m->reason), reason);
        m->rejected = 1;
        return 1;
    }
    if (!m->name[0]) copy_string(m->name, sizeof(m->name), folder);
    if (!m->rejected && !m->skipped) {
        int matches = 0;
        if (m->game_count > 0) {
            for (int i = 0; i < m->game_count; ++i)
                if (serial && serial[0] && !strcasecmp(m->games[i], serial)) matches = 1;
        } else if (!m->game[0]) {
            matches = 1; /* no game list: every game */
        } else if (serial && serial[0] && !strcasecmp(m->game, serial)) {
            matches = 1;
        }
        if (!matches && serial && serial[0]) {
            char wanted[24], running[24];
            copy_string(wanted, sizeof(wanted), m->game_count > 0 ? m->games[0] : m->game);
            copy_string(running, sizeof(running), serial);
            if (m->game_count > 0) {
                snprintf(m->reason, sizeof(m->reason), "for %.20s%s, not for this game (%.20s)",
                         wanted, m->game_count > 1 ? " and other games" : "", running);
            } else {
                snprintf(m->reason, sizeof(m->reason), "for %.20s, not for this game (%.20s)",
                         wanted, running);
            }
            m->skipped = 1;
        }
    }
    if (!m->rejected && !m->skipped && bb_env_on("BB_MOD_REQUIRE_SIGNED") && !m->signed_package) {
        copy_string(m->reason, sizeof(m->reason),
                    "BB_MOD_REQUIRE_SIGNED=1: the package has no mod.sig signature");
        m->skipped = 1;
    }
    return 1;
}

/* --- overlay map --------------------------------------------------------- */

static int file_compare(const void *a, const void *b) {
    const ModFile *x = a, *y = b;
    int c = strcmp(x->key, y->key);
    if (c) return c;
    return x->seq < y->seq ? -1 : x->seq > y->seq ? 1 : 0;
}

/* Groups the patches by target; inside a target the mod load order (the index) decides. */
static int patch_compare(const void *a, const void *b) {
    const ModPatch *x = a, *y = b;
    int c = strcasecmp(x->target, y->target);
    if (c) return c;
    if (x->mod != y->mod) return x->mod < y->mod ? -1 : 1;
    c = strcasecmp(x->source, y->source);
    if (c) return c;
    return x->seq < y->seq ? -1 : x->seq > y->seq ? 1 : 0;
}

static ModFile *file_find(const char *key) {
    size_t lo = 0, hi = file_count;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = strcmp(files[mid].key, key);
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    if (lo < file_count && !strcmp(files[lo].key, key)) return &files[lo];
    return NULL;
}

/* Index of the first entry whose key is >= prefix. */
static size_t lower_bound(const char *prefix) {
    size_t lo = 0, hi = file_count;
    size_t n = strlen(prefix);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (strncmp(files[mid].key, prefix, n) < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void add_conflict(const char *path, const char *loser, const char *winner) {
    if (conflict_count == conflict_capacity) {
        int capacity = conflict_capacity ? conflict_capacity * 2 : 64;
        Conflict *grown = realloc(conflicts, (size_t)capacity * sizeof(*conflicts));
        if (!grown) return;
        conflicts = grown;
        conflict_capacity = capacity;
    }
    Conflict *c = &conflicts[conflict_count++];
    copy_string(c->path, sizeof(c->path), path);
    copy_string(c->loser, sizeof(c->loser), loser);
    copy_string(c->winner, sizeof(c->winner), winner);
    printf("Mods: conflict: %s: %s -> %s (winner %s)\n", path, loser, winner, winner);
}

/* Keeps the last mod of every path, reports the replacements and refuses file/directory
 * conflicts (a later file cannot stand over a folder another mod already provides). */
static void build_conflicts(void) {
    qsort(files, file_count, sizeof(*files), file_compare);
    size_t out = 0;
    for (size_t i = 0; i < file_count;) {
        size_t j = i + 1;
        while (j < file_count && !strcmp(files[j].key, files[i].key)) ++j;
        ModFile *winner = NULL;
        for (size_t k = i; k < j; ++k)
            if (!files[k].drop && !mods[files[k].mod].rejected) winner = &files[k];
        if (winner) {
            for (size_t k = i; k < j; ++k) {
                if (&files[k] == winner || files[k].drop || mods[files[k].mod].rejected) continue;
                if (files[k].mod != winner->mod)
                    add_conflict(winner->path, mods[files[k].mod].name, mods[winner->mod].name);
            }
            for (size_t k = i; k < j; ++k) {
                if (&files[k] == winner) continue;
                free(files[k].key);
                free(files[k].path);
                free(files[k].source);
            }
            files[out++] = *winner;
        } else {
            for (size_t k = i; k < j; ++k) {
                free(files[k].key);
                free(files[k].path);
                free(files[k].source);
            }
        }
        i = j;
    }
    file_count = out;
    /* A path that is a file in one mod and a directory in another: the later one wins. */
    for (size_t i = 0; i < file_count; ++i) {
        char prefix[MOD_PATH];
        copy_string(prefix, sizeof(prefix), files[i].key);
        for (char *slash = strchr(prefix, '/'); slash; slash = strchr(slash + 1, '/')) {
            *slash = 0;
            ModFile *blocker = file_find(prefix);
            *slash = '/';
            if (!blocker || blocker == &files[i] || blocker->drop || files[i].drop) continue;
            const int later_wins = files[i].seq > blocker->seq;
            const char *winner = mods[later_wins ? files[i].mod : blocker->mod].name;
            const char *loser = mods[later_wins ? blocker->mod : files[i].mod].name;
            add_conflict(files[i].path, loser, winner);
            if (later_wins) blocker->drop = 1;
            else files[i].drop = 1;
        }
    }
    out = 0;
    for (size_t i = 0; i < file_count; ++i) {
        if (files[i].drop) {
            free(files[i].key);
            free(files[i].path);
            free(files[i].source);
        } else {
            files[out++] = files[i];
        }
    }
    file_count = out;
}

static void write_conflicts(void) {
    if (!conflicts_file[0]) return;
    FILE *f = fopen(conflicts_file, "w");
    if (!f) {
        printf("Mods: cannot write %s: %s\n", conflicts_file, strerror(errno));
        return;
    }
    fprintf(f, "# bine mods: files provided by more than one mod; the later one wins\n");
    if (!conflict_count) fprintf(f, "# no conflicts\n");
    for (int i = 0; i < conflict_count; ++i)
        fprintf(f, "%s: %s -> %s (winner %s)\n", conflicts[i].path, conflicts[i].loser,
                conflicts[i].winner, conflicts[i].winner);
    fclose(f);
}

/* --- setup --------------------------------------------------------------- */

static void reset(void) {
    for (size_t i = 0; i < file_count; ++i) {
        free(files[i].key);
        free(files[i].path);
        free(files[i].source);
    }
    free(files);
    files = NULL;
    file_count = file_capacity = 0;
    for (size_t i = 0; i < patch_count; ++i) {
        free(patches[i].target);
        free(patches[i].source);
    }
    free(patches);
    patches = NULL;
    patch_count = patch_capacity = 0;
    free(conflicts);
    conflicts = NULL;
    conflict_count = conflict_capacity = 0;
    memset(mods, 0, sizeof(mods));
    mod_count = 0;
    root[0] = enabled_file[0] = conflicts_file[0] = 0;
    changed = 0;
}

int runtime_mods_configure(const char *user, const char *title_id) {
    reset();
    configured = 1;
    if (bb_env_off("BB_MODS_ENABLED")) {
        printf("Mods: disabled by BB_MODS_ENABLED=0\n");
        return 0;
    }
    const char *dir = bb_env("BB_MODS_DIR");
    char default_root[MOD_PATH];
    if (!dir || !*dir) {
        snprintf(default_root, sizeof(default_root), "%s/mods", user && *user ? user : "user");
        dir = default_root;
    }
    if (strlen(dir) >= sizeof(root)) {
        printf("Mods: the mods folder path is too long: %s\n", dir);
        return 0;
    }
    copy_string(root, sizeof(root), dir);
    mkdir(root, 0755);
    char resolved[PATH_MAX];
#ifdef _WIN32
    if (_fullpath(resolved, root, sizeof(resolved))) copy_string(root, sizeof(root), resolved);
#else
    if (realpath(root, resolved)) copy_string(root, sizeof(root), resolved);
#endif
    snprintf(enabled_file, sizeof(enabled_file), "%s/enabled.toml", root);
    snprintf(conflicts_file, sizeof(conflicts_file), "%s/conflicts.txt", root);
    printf("Mods: folder %s\n", root);
    printf("Mods: API %d (this build supports %d..%d; a manifest without api is version 1)\n",
           BINE_MOD_API_VERSION, BINE_MOD_API_MIN, BINE_MOD_API_VERSION);

    char *text = read_text(enabled_file, &(size_t){0});
    char order_names[MAX_STATE_NAMES][MOD_NAME], enabled_names[MAX_STATE_NAMES][MOD_NAME],
        disabled_names[MAX_STATE_NAMES][MOD_NAME];
    int order_count = 0, enabled_count = 0, disabled_count = 0;
    if (text) {
        order_count = string_array(text, "order", order_names, MAX_STATE_NAMES);
        enabled_count = string_array(text, "enabled", enabled_names, MAX_STATE_NAMES);
        disabled_count = string_array(text, "disabled", disabled_names, MAX_STATE_NAMES);
        free(text);
    }

    const int legacy_merged = bb_env_on("BB_MODS_LEGACY_MERGED");
    char manifest[MOD_PATH];
    /* A root that is itself an overlay (dvdroot_ps4, app0/ or the game's folders directly) is
     * one legacy mod; a root holding mod folders is a collection.  The depth 4 stops
     * content_layout's wrapper-folder rule: one mod folder inside the root must stay a mod. */
    const int root_manifest = manifest_exists(root, manifest, sizeof(manifest));
    const int root_is_mod = root_manifest || root_loose_layout(root);
    if (root_is_mod) {
        /* BB_MODS_DIR itself is one mod (old loose overlay or a single manifest). */
        const char *name = strrchr(root, '/');
        add_mod(root, name ? name + 1 : root, title_id, root_manifest ? 0 : legacy_merged);
    } else {
        DIR *d = opendir(root);
        char names[MODS_MAX][MOD_NAME];
        int count = 0;
        if (d) {
            for (struct dirent *e; (e = readdir(d));) {
                if (e->d_name[0] == '.') continue;
                char full[MOD_PATH];
                join_path(full, sizeof(full), root, e->d_name);
                if (!directory(full)) continue;
                if (count < MODS_MAX) copy_string(names[count++], MOD_NAME, e->d_name);
            }
            closedir(d);
        }
        for (int i = 1; i < count; ++i)
            for (int j = i; j > 0 && strcasecmp(names[j - 1], names[j]) > 0; --j) {
                char swap[MOD_NAME];
                memcpy(swap, names[j - 1], sizeof(swap));
                memcpy(names[j - 1], names[j], sizeof(swap));
                memcpy(names[j], swap, sizeof(swap));
            }
        for (int i = 0; i < count; ++i) {
            char full[MOD_PATH];
            join_path(full, sizeof(full), root, names[i]);
            add_mod(full, names[i], title_id, legacy_merged);
        }
    }

    qsort(mods, (size_t)mod_count, sizeof(*mods), mod_compare);
    apply_order(order_names, order_count);
    for (int i = 0; i < mod_count; ++i) {
        Mod *m = &mods[i];
        m->enabled = m->manifest_enabled;
        for (int k = 0; k < enabled_count; ++k)
            if (!strcmp(enabled_names[k], m->folder)) m->enabled = 1;
        for (int k = 0; k < disabled_count; ++k)
            if (!strcmp(disabled_names[k], m->folder)) m->enabled = 0;
        if (m->locked) m->enabled = 1; /* run.sh already chose the legacy set */
    }
    resolve_relationships();

    unsigned seq = 0;
    int applied = 0;
    for (int i = 0; i < mod_count; ++i) {
        Mod *m = &mods[i];
        if (m->rejected || m->skipped || !m->enabled || m->locked) {
            printf("Mods: %s \"%s\" (%s): %s\n", m->legacy ? "legacy" : "manifest", m->name,
                   m->folder, m->rejected ? m->reason : m->skipped ? m->reason
                                            : m->locked ? "merged by the launcher"
                                            : "disabled");
            continue;
        }
        if (walk_mod(m, m->content_root, "", &seq, !strcmp(m->prefix, "dvdroot_ps4"))) {
            printf("Mods: rejected \"%s\" (%s): %s\n", m->name, m->folder, m->reason);
            /* A provider rejected here must not leave its dependents looking satisfied. */
            clear_relationship_skips();
            resolve_relationships();
            continue;
        }
        m->applied = 1;
        ++applied;
        printf("Mods: applied \"%s\" (%s): %d files, priority %d%s\n", m->name, m->folder,
               m->files, m->priority, m->legacy ? ", legacy" : "");
    }
    build_conflicts();
    if (patch_count) qsort(patches, patch_count, sizeof(*patches), patch_compare);
    runtime_hks_build(user);
    write_conflicts();
    printf("Mods: %d of %d mods applied, %zu files, %d conflicts\n", applied, mod_count,
           file_count, conflict_count);
    if (!applied) printf("Mods: nothing to apply (put mods with mod.toml in %s)\n", root);
    return applied;
}

/* --- looking files up ---------------------------------------------------- */

int runtime_mods_translate(const char *guest, char *out, size_t size) {
    const char *relative = relative_guest(guest);
    if (!relative || !*relative || !file_count) return 0;
    char key[MOD_PATH];
    fold(key, sizeof(key), relative);
    ModFile *entry = file_find(key);
    if (!entry) return 0;
    snprintf(out, size, "%s", entry->source);
    return 1;
}

int runtime_mods_list_dir(const char *guest, void *context, RuntimeModsEntry visit) {
    const char *relative = relative_guest(guest);
    if (!relative || !file_count || !visit) return 0;
    char clean[MOD_PATH], prefix[MOD_PATH];
    copy_string(clean, sizeof(clean), relative);
    for (size_t n = strlen(clean); n && clean[n - 1] == '/';) clean[--n] = 0;
    if (*clean) snprintf(prefix, sizeof(prefix), "%s/", clean);
    else prefix[0] = 0;
    for (char *p = prefix; *p; ++p) *p = (char)tolower((unsigned char)*p);
    size_t n = strlen(prefix);
    size_t i = lower_bound(prefix);
    int offered = 0;
    for (; i < file_count && !strncmp(files[i].key, prefix, n); ++i) {
        const char *rest = files[i].path + n;
        if (!*rest) continue;
        const char *slash = strchr(rest, '/');
        char name[MOD_NAME];
        size_t length = slash ? (size_t)(slash - rest) : strlen(rest);
        if (!length || length >= sizeof(name)) continue;
        memcpy(name, rest, length);
        name[length] = 0;
        visit(context, name, slash != NULL);
        ++offered;
    }
    return offered;
}

int runtime_mods_host_dir(const char *guest, char *out, size_t size) {
    const char *relative = relative_guest(guest);
    if (!relative || !mod_count) return 0;
    pthread_mutex_lock(&state_lock);
    for (int i = 0; i < mod_count; ++i) {
        Mod *m = &mods[i];
        /* The file map is fixed at start-up: toggling a mod in the page must not change which
         * folders exist until the next start. */
        if (!m->applied || !m->content_root[0]) continue;
        char rest[MOD_PATH], path[MOD_PATH];
        if (!mod_relative(m, relative, rest, sizeof(rest))) continue;
        join_path(path, sizeof(path), m->content_root, rest);
        if (directory(path)) {
            snprintf(out, size, "%s", path);
            pthread_mutex_unlock(&state_lock);
            return 1;
        }
        char resolved[MOD_PATH];
        if (resolve_case(m->content_root, rest, resolved, sizeof(resolved)) &&
            directory(resolved)) {
            snprintf(out, size, "%s", resolved);
            pthread_mutex_unlock(&state_lock);
            return 1;
        }
    }
    pthread_mutex_unlock(&state_lock);
    return 0;
}

int runtime_mods_dir_implied(const char *guest) {
    const char *relative = relative_guest(guest);
    if (!relative || !*relative || !file_count) return 0;
    char clean[MOD_PATH], prefix[MOD_PATH];
    copy_string(clean, sizeof(clean), relative);
    for (size_t n = strlen(clean); n && clean[n - 1] == '/';) clean[--n] = 0;
    snprintf(prefix, sizeof(prefix), "%s/", clean);
    for (char *p = prefix; *p; ++p) *p = (char)tolower((unsigned char)*p);
    const size_t n = strlen(prefix);
    const size_t i = lower_bound(prefix);
    return i < file_count && !strncmp(files[i].key, prefix, n);
}

/* --- files inside archives ----------------------------------------------- */

/* The folded lookup prefixes of an archive path: the path itself, then (for a .dcx file) the
 * same path without ".dcx", as an extracted archive is often named.  The first one wins. */
static int archive_prefixes(const char *relative, char prefixes[2][MOD_PATH], size_t lengths[2]) {
    char folded[MOD_PATH];
    fold(folded, sizeof(folded), relative);
    size_t n = strlen(folded);
    while (n && folded[n - 1] == '/') folded[--n] = 0;
    if (!n) return 0;
    snprintf(prefixes[0], MOD_PATH, "%s/", folded);
    lengths[0] = strlen(prefixes[0]);
    lengths[1] = 0;
    if (n > 4 && !strcmp(folded + n - 4, ".dcx")) {
        folded[n - 4] = 0;
        snprintf(prefixes[1], MOD_PATH, "%s/", folded);
        lengths[1] = strlen(prefixes[1]);
    }
    return 1;
}

static int archive_implied_relative(const char *relative) {
    char prefixes[2][MOD_PATH];
    size_t lengths[2];
    if (!file_count || !archive_prefixes(relative, prefixes, lengths)) return 0;
    for (int p = 0; p < 2; ++p) {
        if (!lengths[p]) continue;
        const size_t i = lower_bound(prefixes[p]);
        if (i < file_count && !strncmp(files[i].key, prefixes[p], lengths[p])) return 1;
    }
    return 0;
}

int runtime_mods_archive_implied(const char *guest) {
    const char *relative = relative_guest(guest);
    if (!relative || !*relative || !file_count) return 0;
    return archive_implied_relative(relative);
}

int runtime_mods_archive_entries(const char *guest, void *context, RuntimeModsArchiveEntry visit) {
    const char *relative = relative_guest(guest);
    if (!relative || !*relative || !file_count || !visit) return 0;
    char prefixes[2][MOD_PATH];
    size_t lengths[2];
    if (!archive_prefixes(relative, prefixes, lengths)) return 0;
    int offered = 0;
    for (int p = 0; p < 2; ++p) {
        if (!lengths[p]) continue;
        size_t i = lower_bound(prefixes[p]);
        for (; i < file_count && !strncmp(files[i].key, prefixes[p], lengths[p]); ++i) {
            const char *inner = files[i].path + lengths[p];
            if (inner <= files[i].path || files[i].path[lengths[p] - 1] != '/' || !*inner) continue;
            visit(context, inner, files[i].source);
            ++offered;
        }
    }
    return offered;
}

/* --- script patches (src/runtime_hks.c) ---------------------------------- */

int runtime_mods_script_patch_count(void) { return (int)patch_count; }

int runtime_mods_script_patch(int index, char *target, size_t target_size, char *source,
                              size_t source_size, char *mod, size_t mod_size) {
    if (index < 0 || (size_t)index >= patch_count) return 0;
    const ModPatch *patch = &patches[index];
    if (target && target_size) copy_string(target, target_size, patch->target);
    if (source && source_size) copy_string(source, source_size, patch->source);
    if (mod && mod_size) copy_string(mod, mod_size, mods[patch->mod].name);
    return 1;
}

int runtime_mods_script_base(const char *target, char *source, size_t source_size, char *mod,
                             size_t mod_size, int *conflict) {
    if (conflict) *conflict = 0;
    if (!target || !*target) return 0;
    char key[MOD_PATH];
    fold(key, sizeof(key), target);
    ModFile *entry = file_find(key);
    if (!entry) return 0;
    if (source && source_size) copy_string(source, source_size, entry->source);
    if (mod && mod_size) copy_string(mod, mod_size, mods[entry->mod].name);
    if (conflict)
        for (int i = 0; i < conflict_count; ++i)
            if (!strcasecmp(conflicts[i].path, target)) { *conflict = 1; break; }
    return 1;
}

int runtime_mods_set_generated_source(const char *target, const char *source) {
    if (!target || !*target || !source) return 0;
    char key[MOD_PATH];
    fold(key, sizeof(key), target);
    ModFile *entry = file_find(key);
    if (!entry) return 0;
    char *copy = strdup(source);
    if (!copy) return 0;
    free(entry->source);
    entry->source = copy;
    return 1;
}

void runtime_mods_add_function_conflict(const char *target, const char *function,
                                        const char *loser, const char *winner) {
    char label[MOD_PATH + 96];
    snprintf(label, sizeof(label), "%s (function %.80s)", target ? target : "", function ? function : "");
    add_conflict(label, loser, winner);
}

/* --- the Mods page ------------------------------------------------------- */

static const Mod *mod_at(int index) {
    return index >= 0 && index < mod_count ? &mods[index] : NULL;
}

int runtime_mods_count(void) { return mod_count; }
const char *runtime_mods_root(void) { return root; }
const char *runtime_mods_name(int index) { const Mod *m = mod_at(index); return m ? m->name : ""; }
const char *runtime_mods_folder(int index) { const Mod *m = mod_at(index); return m ? m->folder : ""; }
const char *runtime_mods_content_root(int index) {
    const Mod *m = mod_at(index);
    return m ? m->content_root : "";
}
int runtime_mods_applied(int index) {
    const Mod *m = mod_at(index);
    return m ? m->applied : 0;
}
/* Enabled and allowed by this build's API and by its dependencies: the Lua, pass, injection and
 * texture loaders must not read a mod the manifest layer refused. */
int runtime_mods_usable(int index) {
    const Mod *m = mod_at(index);
    return m && m->enabled && !m->rejected && !m->skipped && !m->locked;
}
int runtime_mods_api_version(void) { return BINE_MOD_API_VERSION; }
int runtime_mods_api_min(void) { return BINE_MOD_API_MIN; }
const char *runtime_mods_version(int index) { const Mod *m = mod_at(index); return m ? m->version : ""; }
const char *runtime_mods_author(int index) { const Mod *m = mod_at(index); return m ? m->author : ""; }
const char *runtime_mods_description(int index) { const Mod *m = mod_at(index); return m ? m->description : ""; }
int runtime_mods_priority(int index) { const Mod *m = mod_at(index); return m ? m->priority : 0; }
int runtime_mods_files(int index) { const Mod *m = mod_at(index); return m ? m->files : 0; }
int runtime_mods_locked(int index) { const Mod *m = mod_at(index); return m ? m->locked : 0; }
int runtime_mods_changed(void) { return changed; }

const char *runtime_mods_status(int index) {
    const Mod *m = mod_at(index);
    if (!m) return "";
    if (m->rejected) return m->reason;
    if (m->skipped) return m->reason;
    if (m->locked) return "merged by the launcher";
    if (!m->enabled) return "disabled";
    return "applied";
}

int runtime_mods_enabled(int index) {
    const Mod *m = mod_at(index);
    return m ? m->enabled : 0;
}

int runtime_mods_conflict_count(void) { return conflict_count; }

int runtime_mods_conflict(int index, char *path, size_t path_size, char *loser, size_t loser_size,
                          char *winner, size_t winner_size) {
    if (index < 0 || index >= conflict_count) return 0;
    copy_string(path, path_size, conflicts[index].path);
    copy_string(loser, loser_size, conflicts[index].loser);
    copy_string(winner, winner_size, conflicts[index].winner);
    return 1;
}

int runtime_mods_movable(int index) {
    if (index < 0 || index >= mod_count) return 0;
    const Mod *m = &mods[index];
    return !m->locked && !m->rejected && !m->skipped;
}

int runtime_mods_set_enabled(int index, int enabled) {
    if (!runtime_mods_movable(index)) return 0;
    pthread_mutex_lock(&state_lock);
    mods[index].enabled = enabled != 0;
    changed = 1;
    /* Passes, injections and Lua re-poll at runtime: recompute now, not only at the next start. */
    clear_relationship_skips();
    resolve_relationships();
    const int saved = save_state();
    pthread_mutex_unlock(&state_lock);
    return saved;
}

int runtime_mods_move(int index, int delta) {
    const int to = index + delta;
    if (!runtime_mods_movable(index) || to < 0 || to >= mod_count ||
        !runtime_mods_movable(to))
        return 0;
    pthread_mutex_lock(&state_lock);
    Mod swap = mods[to];
    mods[to] = mods[index];
    mods[index] = swap;
    changed = 1;
    const int saved = save_state();
    pthread_mutex_unlock(&state_lock);
    return saved;
}

int runtime_mods_save_state(void) {
    pthread_mutex_lock(&state_lock);
    const int saved = save_state();
    pthread_mutex_unlock(&state_lock);
    return saved;
}

/* Keeps the declarations in runtime_mods.h referenced by the overlay build. */
void runtime_mods_link_check(void) {
    (void)configured;
}
