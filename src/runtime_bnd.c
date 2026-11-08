// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* BND4, the little-endian file archive of Bloodborne (and later FromSoftware games).
 *
 * Header 0x40 bytes, then fileCount entries of entrySize bytes (0x24 in the retail files):
 *   0x00 flags, 0x04 id, 0x08 size (u64), 0x10 unpacked size (u64),
 *   0x18 data offset, 0x1c file id, 0x20 name offset (all little-endian).
 * The name table follows the entries; its offsets are absolute, the names are UTF-16LE with
 * Windows separators.  The data area starts at the next 16-byte boundary after the name table
 * and the entries' payloads are packed in order.
 *
 * Only the data of existing entries is replaced here: the name table, the entry order and every
 * unknown header/entry field are copied from the original, so an unchanged archive is rebuilt
 * byte for byte.  Per-entry compressed payloads (size != unpacked size) are copied untouched and
 * cannot be replaced: Bloodborne's archives do not use them. */
#define _GNU_SOURCE
#include "runtime_bnd.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define BND_HEADER 0x40u
#define BND_ENTRY 0x24u
#define BND_MAX_ENTRIES 200000u
#define BND_NAME 768u

typedef struct {
    uint64_t size, unpacked;
    uint32_t offset, name_offset;
    char name[BND_NAME];
} BndEntry;

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t le64(const uint8_t *p) {
    return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32;
}

static void put_le32(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16);
    p[3] = (uint8_t)(value >> 24);
}

static void put_le64(uint8_t *p, uint64_t value) {
    put_le32(p, (uint32_t)value);
    put_le32(p + 4, (uint32_t)(value >> 32));
}

static void note(char *reason, size_t reason_size, const char *format, ...) {
    if (!reason || !reason_size || reason[0]) return;
    va_list args;
    va_start(args, format);
    vsnprintf(reason, reason_size, format, args);
    va_end(args);
}

int runtime_bnd_is(const uint8_t *data, size_t size) {
    return data && size >= 4 && !memcmp(data, "BND4", 4);
}

/* UTF-16LE, NUL terminated, to UTF-8 with '/' separators.  False on a broken or overlong name. */
static int utf16_name(const uint8_t *units, size_t bytes, char *out, size_t out_size) {
    size_t o = 0;
    for (size_t i = 0; i + 1 < bytes; i += 2) {
        uint32_t c = (uint32_t)units[i] | (uint32_t)units[i + 1] << 8;
        if (!c) {
            out[o] = 0;
            return 1;
        }
        if (c >= 0xd800 && c <= 0xdbff) {
            if (i + 3 >= bytes) return 0;
            uint32_t low = (uint32_t)units[i + 2] | (uint32_t)units[i + 3] << 8;
            if (low < 0xdc00 || low > 0xdfff) return 0;
            c = 0x10000 + ((c - 0xd800) << 10) + (low - 0xdc00);
            i += 2;
        } else if (c >= 0xdc00 && c <= 0xdfff) {
            return 0;
        }
        unsigned char bytes_out[4];
        size_t n;
        if (c < 0x80) {
            bytes_out[0] = (unsigned char)c;
            n = 1;
        } else if (c < 0x800) {
            bytes_out[0] = (unsigned char)(0xc0 | c >> 6);
            bytes_out[1] = (unsigned char)(0x80 | (c & 0x3f));
            n = 2;
        } else if (c < 0x10000) {
            bytes_out[0] = (unsigned char)(0xe0 | c >> 12);
            bytes_out[1] = (unsigned char)(0x80 | (c >> 6 & 0x3f));
            bytes_out[2] = (unsigned char)(0x80 | (c & 0x3f));
            n = 3;
        } else {
            bytes_out[0] = (unsigned char)(0xf0 | c >> 18);
            bytes_out[1] = (unsigned char)(0x80 | (c >> 12 & 0x3f));
            bytes_out[2] = (unsigned char)(0x80 | (c >> 6 & 0x3f));
            bytes_out[3] = (unsigned char)(0x80 | (c & 0x3f));
            n = 4;
        }
        if (o + n + 1 > out_size) return 0;
        memcpy(out + o, bytes_out, n);
        o += n;
    }
    return 0;
}

/* The mod's path below the archive, '/' separated; false for an empty or "."/".." path. */
static int normalize_inner(const char *inner, char *out, size_t size) {
    size_t n = strlen(inner);
    if (!n || n + 1 > size) return 0;
    memcpy(out, inner, n + 1);
    for (char *p = out; *p; ++p)
        if (*p == '\\') *p = '/';
    char *start = out;
    while (*start == '/') ++start;
    if (start != out) memmove(out, start, strlen(start) + 1);
    if (!out[0] || strstr(out, "..")) return 0;
    return 1;
}

/* An entry is named by its full path, any path suffix, or its bare file name. */
static int name_matches(const char *full, const char *inner) {
    if (!strcasecmp(full, inner)) return 1;
    const size_t fl = strlen(full), il = strlen(inner);
    if (il < fl && full[fl - il - 1] == '/' && !strcasecmp(full + fl - il, inner)) return 1;
    const char *base = strrchr(full, '/');
    base = base ? base + 1 : full;
    return !strcasecmp(base, inner);
}

/* Reads and validates the header and the entry table.  NULL with a reason on failure. */
static BndEntry *parse(const uint8_t *data, size_t size, uint32_t *count, uint32_t *header_size,
                       uint32_t *entry_size, uint32_t *names_start, uint32_t *names_end,
                       char *reason, size_t reason_size) {
    if (!runtime_bnd_is(data, size)) {
        note(reason, reason_size, "not a BND4 archive");
        return NULL;
    }
    if (size < BND_HEADER) {
        note(reason, reason_size, "a truncated BND4 header");
        return NULL;
    }
    *count = le32(data + 0x0c);
    *header_size = le32(data + 0x10);
    *entry_size = le32(data + 0x20);
    *names_end = le32(data + 0x28);
    if (*count > BND_MAX_ENTRIES || *header_size < BND_HEADER || *entry_size < BND_ENTRY ||
        *entry_size > 0x100 || *header_size > size) {
        note(reason, reason_size, "unexpected BND4 header fields");
        return NULL;
    }
    const uint64_t table = (uint64_t)*header_size + (uint64_t)*count * *entry_size;
    if (table > size || table > UINT32_MAX) {
        note(reason, reason_size, "the BND4 entry table does not fit the file");
        return NULL;
    }
    *names_start = (uint32_t)table;
    if (*names_end < *names_start || *names_end > size) {
        note(reason, reason_size, "the BND4 name table does not fit the file");
        return NULL;
    }
    BndEntry *entries = calloc(*count ? *count : 1, sizeof(*entries));
    if (!entries) {
        note(reason, reason_size, "out of memory for the BND4 entries");
        return NULL;
    }
    for (uint32_t i = 0; i < *count; ++i) {
        const uint8_t *e = data + *header_size + (size_t)i * *entry_size;
        entries[i].size = le64(e + 0x08);
        entries[i].unpacked = le64(e + 0x10);
        entries[i].offset = le32(e + 0x18);
        entries[i].name_offset = le32(e + 0x20);
        if (entries[i].offset > size || entries[i].size > size - entries[i].offset) {
            note(reason, reason_size, "a BND4 entry points outside the file");
            free(entries);
            return NULL;
        }
        if (entries[i].name_offset >= *names_end || entries[i].name_offset < *names_start) {
            entries[i].name[0] = 0; /* an unnamed entry cannot be replaced, but is still copied */
            continue;
        }
        if (!utf16_name(data + entries[i].name_offset,
                        *names_end - entries[i].name_offset, entries[i].name,
                        sizeof(entries[i].name)))
            entries[i].name[0] = 0;
        for (char *p = entries[i].name; *p; ++p)
            if (*p == '\\') *p = '/';
    }
    return entries;
}

uint8_t *runtime_bnd_rebuild(const uint8_t *data, size_t size,
                             const RuntimeBndReplace *replacements, size_t count,
                             size_t *out_size, int *applied, char *reason, size_t reason_size) {
    if (out_size) *out_size = 0;
    if (applied) *applied = 0;
    if (reason && reason_size) reason[0] = 0;
    uint32_t entries_count, header_size, entry_size, names_start, names_end;
    BndEntry *entries = parse(data, size, &entries_count, &header_size, &entry_size, &names_start,
                              &names_end, reason, reason_size);
    if (!entries) return NULL;

    int *target = malloc((entries_count ? entries_count : 1) * sizeof(*target));
    if (!target) {
        free(entries);
        note(reason, reason_size, "out of memory for the BND4 plan");
        return NULL;
    }
    for (uint32_t i = 0; i < entries_count; ++i) target[i] = -1;

    int matched = 0;
    for (size_t r = 0; r < count; ++r) {
        char inner[BND_NAME];
        if (!replacements[r].inner || !normalize_inner(replacements[r].inner, inner, sizeof(inner))) {
            note(reason, reason_size, "a mod has an invalid path below the archive");
            continue;
        }
        int found = -1, matches = 0;
        for (uint32_t i = 0; i < entries_count; ++i) {
            if (entries[i].name[0] && name_matches(entries[i].name, inner)) {
                found = (int)i;
                ++matches;
            }
        }
        if (matches == 0) {
            note(reason, reason_size, "%s is not an entry of this archive", inner);
            continue;
        }
        if (replacements[r].size && !replacements[r].data) {
            note(reason, reason_size, "%s has no contents", inner);
            continue;
        }
        if (matches > 1) {
            note(reason, reason_size, "%s matches %d entries; use a longer path", inner, matches);
            continue;
        }
        if (entries[found].size != entries[found].unpacked) {
            note(reason, reason_size, "%s is a compressed entry; replacing it is unsupported", inner);
            continue;
        }
        if (target[found] >= 0) {
            note(reason, reason_size, "two mod files match the entry %s", entries[found].name);
            continue;
        }
        target[found] = (int)r;
        ++matched;
    }
    if (!matched) {
        free(target);
        free(entries);
        if (reason && reason_size && !reason[0]) note(reason, reason_size, "no entry matched");
        return NULL;
    }

    /* Same-size replacements keep the original layout, gaps and offsets: a rebuild that changes
     * nothing is then byte for byte the game's archive, whatever padding the retail file has. */
    int same_layout = 1;
    for (uint32_t i = 0; i < entries_count; ++i)
        if (target[i] >= 0 && replacements[target[i]].size != entries[i].size) same_layout = 0;
    if (same_layout) {
        uint8_t *copy = malloc((size_t)size);
        if (!copy) {
            note(reason, reason_size, "out of memory for the rebuilt archive");
            free(target);
            free(entries);
            return NULL;
        }
        memcpy(copy, data, (size_t)size);
        for (uint32_t i = 0; i < entries_count; ++i)
            if (target[i] >= 0 && entries[i].size)
                memcpy(copy + entries[i].offset, replacements[target[i]].data,
                       (size_t)entries[i].size);
        if (out_size) *out_size = (size_t)size;
        if (applied) *applied = matched;
        free(target);
        free(entries);
        return copy;
    }

    /* Re-laid out payloads start on 16-byte boundaries, as the retail writer places them. */
    const uint64_t new_data_start = ((uint64_t)names_end + 15u) & ~(uint64_t)15u;
    uint64_t total = new_data_start;
    for (uint32_t i = 0; i < entries_count; ++i) {
        uint64_t n = target[i] >= 0 ? replacements[target[i]].size : entries[i].size;
        total = (total + 15u) & ~(uint64_t)15u;
        if (total > UINT32_MAX || n > UINT32_MAX - total) {
            note(reason, reason_size, "the rebuilt archive would exceed 4 GiB");
            free(target);
            free(entries);
            return NULL;
        }
        total += n;
    }
    uint8_t *out = calloc(1, (size_t)total);
    if (!out) {
        note(reason, reason_size, "out of memory for the rebuilt archive");
        free(target);
        free(entries);
        return NULL;
    }
    memcpy(out, data, header_size);
    memcpy(out + header_size, data + header_size, (size_t)entries_count * entry_size);
    memcpy(out + names_start, data + names_start, names_end - names_start);

    uint64_t cursor = new_data_start;
    for (uint32_t i = 0; i < entries_count; ++i) {
        uint8_t *e = out + header_size + (size_t)i * entry_size;
        const uint8_t *payload = data + entries[i].offset;
        uint64_t payload_size = entries[i].size;
        cursor = (cursor + 15u) & ~(uint64_t)15u;
        if (target[i] >= 0) {
            payload = replacements[target[i]].data;
            payload_size = replacements[target[i]].size;
            put_le64(e + 0x08, payload_size);
            put_le64(e + 0x10, payload_size);
        }
        put_le32(e + 0x18, (uint32_t)cursor);
        if (payload_size) memcpy(out + cursor, payload, (size_t)payload_size);
        cursor += payload_size;
    }
    if (out_size) *out_size = (size_t)cursor;
    if (applied) *applied = matched;
    free(target);
    free(entries);
    return out;
}
