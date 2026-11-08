// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* DCX (DFLT) and BND4 round-trips, and the archive a mod's inner files build. */
#define _GNU_SOURCE
#include "../src/runtime_archive.h"
#include "../src/runtime_bnd.h"
#include "../src/runtime_dcx.h"
#include "../src/runtime_mods.h"
#include <assert.h>
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define P0_SIZE 0x11
#define P1_SIZE 0x23
#define TEST_PATH 4096
#define TEST_LONG 8192

static void copy_path(char *to, size_t size, const char *from) {
    const size_t n = strlen(from);
    assert(n < size);
    memcpy(to, from, n + 1);
}

static uint32_t get_le32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t get_le64(const uint8_t *p) {
    return (uint64_t)get_le32(p) | (uint64_t)get_le32(p + 4) << 32;
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void put_le64(uint8_t *p, uint64_t v) {
    put_le32(p, (uint32_t)v);
    put_le32(p + 4, (uint32_t)(v >> 32));
}

static uint8_t payload_byte(size_t entry, size_t i) {
    return (uint8_t)(0x30 + entry * 0x20 + i);
}

static size_t utf16le(const char *text, uint8_t *out) {
    size_t n = 0;
    for (; *text; ++text) {
        out[n++] = (uint8_t)*text;
        out[n++] = 0;
    }
    out[n++] = 0;
    out[n++] = 0;
    return n;
}

/* A BND4 shaped like the retail files: 0x40 header, 0x24 entries, UTF-16LE names, data at the
 * next 16-byte boundary.  Two entries, a00.tae and a01.tae. */
static uint8_t *make_bnd(size_t *out_size) {
    static const char *names[2] = {
        "N:\\SPRJ\\data\\INTERROOT_ps4\\chr\\c0000\\tae\\a00.tae",
        "N:\\SPRJ\\data\\INTERROOT_ps4\\chr\\c0000\\tae\\a01.tae",
    };
    uint8_t name_bytes[2][256];
    size_t name_len[2];
    for (int i = 0; i < 2; ++i) name_len[i] = utf16le(names[i], name_bytes[i]);
    const size_t names_start = 0x40 + 2 * 0x24;
    const size_t name_off[2] = {names_start, names_start + name_len[0]};
    const size_t names_end = names_start + name_len[0] + name_len[1];
    const size_t data_start = (names_end + 15) & ~(size_t)15;
    const size_t sizes[2] = {P0_SIZE, P1_SIZE};
    size_t total = data_start;
    for (int i = 0; i < 2; ++i) {
        total = (total + 15) & ~(size_t)15;
        total += sizes[i];
    }
    uint8_t *b = calloc(1, total);
    assert(b);
    memcpy(b, "BND4", 4);
    put_le32(b + 0x08, 0x00010000);
    put_le32(b + 0x0c, 2);
    put_le32(b + 0x10, 0x40);
    memcpy(b + 0x18, "07D7R6\0\0", 8);
    put_le32(b + 0x20, 0x24);
    put_le32(b + 0x28, (uint32_t)names_end);
    put_le32(b + 0x30, 0x7401);
    memcpy(b + names_start, name_bytes[0], name_len[0]);
    memcpy(b + names_start + name_len[0], name_bytes[1], name_len[1]);
    size_t off = data_start;
    for (int i = 0; i < 2; ++i) {
        uint8_t *e = b + 0x40 + i * 0x24;
        off = (off + 15) & ~(size_t)15;
        put_le32(e + 0x00, 0x40);
        put_le32(e + 0x04, 0xffffffff);
        put_le64(e + 0x08, sizes[i]);
        put_le64(e + 0x10, sizes[i]);
        put_le32(e + 0x18, (uint32_t)off);
        put_le32(e + 0x1c, 4000000u + (uint32_t)i);
        put_le32(e + 0x20, (uint32_t)name_off[i]);
        for (size_t k = 0; k < sizes[i]; ++k) b[off + k] = payload_byte((size_t)i, k);
        off += sizes[i];
    }
    *out_size = total;
    return b;
}

/* The payload of an uncompressed entry, by its name suffix. */
static int find_entry(const uint8_t *bnd, size_t size, const char *suffix, const uint8_t **data,
                      size_t *data_size) {
    if (!runtime_bnd_is(bnd, size)) return 0;
    const uint32_t count = get_le32(bnd + 0x0c), hsize = get_le32(bnd + 0x10);
    const uint32_t esize = get_le32(bnd + 0x20);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *e = bnd + hsize + (size_t)i * esize;
        const uint64_t n = get_le64(e + 0x08);
        const uint32_t off = get_le32(e + 0x18);
        if (off > size || n > size - off) continue;
        const uint32_t name_off = get_le32(e + 0x20);
        const uint32_t names_end = get_le32(bnd + 0x28);
        if (name_off >= names_end) continue;
        char name[256];
        size_t o = 0;
        int ok = 0;
        for (uint32_t p = name_off; p + 1 < names_end && o + 1 < sizeof(name); p += 2) {
            uint32_t c = (uint32_t)bnd[p] | (uint32_t)bnd[p + 1] << 8;
            if (!c) { ok = 1; break; }
            name[o++] = c < 0x80 ? (char)c : '?';
        }
        name[o] = 0;
        if (!ok) continue;
        for (char *p = name; *p; ++p)
            if (*p == '\\') *p = '/';
        const size_t nl = strlen(name), sl = strlen(suffix);
        if (nl >= sl && !strcmp(name + nl - sl, suffix)) {
            *data = bnd + off;
            *data_size = (size_t)n;
            return 1;
        }
    }
    return 0;
}

static void make_dirs(const char *path) {
    char copy[TEST_LONG];
    copy_path(copy, sizeof(copy), path);
    for (char *p = copy + 1; *p; ++p) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(copy, 0755);
        *p = '/';
    }
    mkdir(copy, 0755);
}

static void write_file(const char *path, const void *data, size_t size) {
    char copy[TEST_LONG];
    copy_path(copy, sizeof(copy), path);
    char *slash = strrchr(copy, '/');
    assert(slash);
    *slash = 0;
    make_dirs(copy);
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(data, 1, size, f) == size);
    assert(!fclose(f));
}

static uint8_t *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    assert(f);
    assert(!fseek(f, 0, SEEK_END));
    const long end = ftell(f);
    assert(end >= 0);
    assert(!fseek(f, 0, SEEK_SET));
    uint8_t *data = malloc((size_t)end + 1);
    assert(data);
    assert(fread(data, 1, (size_t)end, f) == (size_t)end);
    assert(!fclose(f));
    *size = (size_t)end;
    return data;
}

static void remove_tree(const char *path) {
    DIR *d = opendir(path);
    if (d) {
        for (struct dirent *e; (e = readdir(d));) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            char child[TEST_LONG + 256];
            snprintf(child, sizeof(child), "%s/%s", path, e->d_name);
            struct stat s;
            if (!lstat(child, &s)) {
                if (S_ISDIR(s.st_mode)) remove_tree(child);
                else unlink(child);
            }
        }
        closedir(d);
    }
    rmdir(path);
}

int main(void) {
    size_t bnd_size = 0;
    uint8_t *bnd = make_bnd(&bnd_size);

    /* An unchanged entry rebuilt through the serializer must give the same bytes. */
    uint8_t same[P0_SIZE];
    for (size_t i = 0; i < sizeof(same); ++i) same[i] = payload_byte(0, i);
    RuntimeBndReplace keep = {"a00.tae", same, sizeof(same)};
    size_t out_size = 0;
    int applied = 0;
    char reason[512] = {0};
    uint8_t *out = runtime_bnd_rebuild(bnd, bnd_size, &keep, 1, &out_size, &applied, reason,
                                      sizeof(reason));
    assert(out && applied == 1 && out_size == bnd_size);
    assert(!memcmp(out, bnd, bnd_size));
    free(out);

    /* Two replacements with other sizes: the offsets follow the new sizes. */
    static const uint8_t first[] = "FIRST";
    static const uint8_t second[] = "SECOND!";
    RuntimeBndReplace two[2] = {
        {"a00.tae", first, sizeof(first) - 1},
        {"tae/a01.tae", second, sizeof(second) - 1},
    };
    reason[0] = 0;
    out = runtime_bnd_rebuild(bnd, bnd_size, two, 2, &out_size, &applied, reason, sizeof(reason));
    assert(out && applied == 2 && !reason[0]);
    const uint8_t *data = NULL;
    size_t data_size = 0;
    assert(find_entry(out, out_size, "a00.tae", &data, &data_size));
    assert(data_size == sizeof(first) - 1 && !memcmp(data, first, data_size));
    const size_t first_off = (size_t)(data - out);
    assert(find_entry(out, out_size, "a01.tae", &data, &data_size));
    assert(data_size == sizeof(second) - 1 && !memcmp(data, second, data_size));
    const size_t second_off = (size_t)(data - out);
    assert(first_off % 16 == 0 && second_off % 16 == 0);
    const size_t new_data = (get_le32(out + 0x28) + 15u) & ~(size_t)15;
    assert(first_off == new_data);
    assert(second_off == ((first_off + sizeof(first) - 1 + 15u) & ~(size_t)15));
    assert(out_size == second_off + sizeof(second) - 1);
    free(out);

    /* An unmatched file is skipped with a reason; the matched one still applies. */
    RuntimeBndReplace mixed[2] = {
        {"a00.tae", first, sizeof(first) - 1},
        {"not-there.tae", second, sizeof(second) - 1},
    };
    reason[0] = 0;
    out = runtime_bnd_rebuild(bnd, bnd_size, mixed, 2, &out_size, &applied, reason, sizeof(reason));
    assert(out && applied == 1 && strstr(reason, "not-there.tae"));
    free(out);
    reason[0] = 0;
    out = runtime_bnd_rebuild(bnd, bnd_size, &mixed[1], 1, &out_size, &applied, reason,
                              sizeof(reason));
    assert(!out && applied == 0 && strstr(reason, "not-there.tae"));

    /* DCX DFLT at both ends of the compression range, and an unsupported method. */
    for (int level = 0; level <= 9; level += 9) {
        size_t dcx_size = 0;
        uint8_t *dcx = runtime_dcx_deflate(bnd, bnd_size, level, &dcx_size, reason, sizeof(reason));
        assert(dcx && dcx_size > 0x4c && !memcmp(dcx, "DCX\0", 4));
        assert(!memcmp(dcx + 0x28, "DFLT", 4));
        size_t plain_size = 0;
        uint8_t *plain = runtime_dcx_inflate(dcx, dcx_size, &plain_size, reason, sizeof(reason));
        assert(plain && plain_size == bnd_size && !memcmp(plain, bnd, bnd_size));
        free(plain);
        if (!level) {
            dcx[0x28] = 'K'; dcx[0x29] = 'R'; dcx[0x2a] = 'A'; dcx[0x2b] = 'K';
            reason[0] = 0;
            plain = runtime_dcx_inflate(dcx, dcx_size, &plain_size, reason, sizeof(reason));
            assert(!plain && strstr(reason, "DFLT"));
        }
        free(dcx);
    }

    /* A mod's inner files: both spellings, through the cache. */
    char root[] = "/tmp/bbport-archive-XXXXXX";
    assert(mkdtemp(root));
    char user[TEST_PATH], game[TEST_PATH], path[TEST_LONG];
    snprintf(user, sizeof(user), "%s/user", root);
    snprintf(game, sizeof(game), "%s/game", root);
    size_t source_dcx_size = 0;
    uint8_t *source_dcx = runtime_dcx_deflate(bnd, bnd_size, 6, &source_dcx_size, reason,
                                              sizeof(reason));
    assert(source_dcx);
    snprintf(path, sizeof(path), "%s/dvdroot_ps4/chr/test.anibnd.dcx", game);
    write_file(path, source_dcx, source_dcx_size);
    snprintf(path, sizeof(path), "%s/dvdroot_ps4/chr/test2.anibnd.dcx", game);
    write_file(path, source_dcx, source_dcx_size);
    free(source_dcx);

    char mods[TEST_PATH + 16];
    snprintf(mods, sizeof(mods), "%s/mods", user);
    snprintf(path, sizeof(path), "%s/A/mod.toml", mods);
    write_file(path, "name = \"A\"\n", 10);
    snprintf(path, sizeof(path), "%s/A/dvdroot_ps4/chr/test.anibnd.dcx/a00.tae", mods);
    write_file(path, first, sizeof(first) - 1);
    snprintf(path, sizeof(path), "%s/B/mod.toml", mods);
    write_file(path, "name = \"B\"\n", 10);
    snprintf(path, sizeof(path), "%s/B/unpacked/chr/test2.anibnd/a00.tae", mods);
    write_file(path, second, sizeof(second) - 1);

    unsetenv("BB_MODS_DIR");
    unsetenv("BB_MODS_ENABLED");
    unsetenv("BB_MOD_ARCHIVES");
    unsetenv("BB_MOD_CACHE_DIR");
    unsetenv("BB_MOD_DCX_LEVEL");
    runtime_archive_configure(user);
    assert(runtime_mods_configure(user, "CUSA03173") == 2);
    assert(runtime_archive_implied("/app0/dvdroot_ps4/chr/test.anibnd.dcx"));
    assert(runtime_archive_implied("/hostapp/dvdroot_ps4/chr/test2.anibnd.dcx"));
    assert(!runtime_archive_implied("/app0/dvdroot_ps4/chr/other.dcx"));

    char source[TEST_LONG], cached[TEST_LONG];
    snprintf(source, sizeof(source), "%s/dvdroot_ps4/chr/test.anibnd.dcx", game);
    assert(runtime_archive_prepare("/app0/dvdroot_ps4/chr/test.anibnd.dcx", source, cached,
                                   sizeof(cached)) == 1);
    assert(strstr(cached, "/modcache/"));
    size_t cached_size = 0;
    uint8_t *cached_data = read_file(cached, &cached_size);
    uint8_t *plain = runtime_dcx_inflate(cached_data, cached_size, &cached_size, reason,
                                         sizeof(reason));
    assert(plain);
    assert(find_entry(plain, cached_size, "a00.tae", &data, &data_size));
    assert(data_size == sizeof(first) - 1 && !memcmp(data, first, data_size));
    free(plain);
    free(cached_data);

    snprintf(source, sizeof(source), "%s/dvdroot_ps4/chr/test2.anibnd.dcx", game);
    assert(runtime_archive_prepare("/app0/dvdroot_ps4/chr/test2.anibnd.dcx", source, cached,
                                   sizeof(cached)) == 1);
    cached_data = read_file(cached, &cached_size);
    plain = runtime_dcx_inflate(cached_data, cached_size, &cached_size, reason, sizeof(reason));
    assert(plain);
    assert(find_entry(plain, cached_size, "a00.tae", &data, &data_size));
    assert(data_size == sizeof(second) - 1 && !memcmp(data, second, data_size));
    free(plain);
    free(cached_data);

    /* No mods: the archive is not touched. */
    char empty[TEST_PATH];
    snprintf(empty, sizeof(empty), "%s/user-empty", root);
    char empty_mods[TEST_PATH + 16];
    snprintf(empty_mods, sizeof(empty_mods), "%s/mods", empty);
    make_dirs(empty_mods);
    runtime_archive_configure(empty);
    assert(runtime_mods_configure(empty, "CUSA03173") == 0);
    snprintf(source, sizeof(source), "%s/dvdroot_ps4/chr/test.anibnd.dcx", game);
    assert(!runtime_archive_prepare("/app0/dvdroot_ps4/chr/test.anibnd.dcx", source, cached,
                                    sizeof(cached)));

    free(bnd);
    remove_tree(root);
    puts("DCX DFLT, BND4 round-trip and mod archive layering PASS");
    return 0;
}
