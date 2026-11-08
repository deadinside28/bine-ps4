// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Files a mod places inside a game archive (BND4 inside DCX).
 *
 * A mod may give a folder the archive's name (<mod>/chr/c0000.anibnd.dcx/a00.tae, or the
 * extracted spelling <mod>/unpacked/chr/c0000.anibnd/tae/a00.tae).  When the game opens the
 * archive, the game's own file is unpacked, the named entries are replaced, the archive is
 * wrapped in DCX again (DFLT, zlib) and cached under <user>/modcache.  The cache name is the
 * hash of the source, every replacement and the compression level, so an edit invalidates it.
 *
 * Without mod files inside archives this module does no I/O: runtime_archive_implied() only
 * checks the mods' in-memory file map. */
#define _GNU_SOURCE
#include "runtime_archive.h"
#include "runtime_bnd.h"
#include "runtime_dcx.h"
#include "runtime_mods.h"
#include "../gpu/shim/bb_env.h"
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define ARCHIVE_MAX (512u << 20)   /* a compressed game archive */
#define REPLACE_MAX (256u << 20)   /* one file inside it */
#define ARCHIVE_CACHE 1024
#define ARCHIVE_GUEST 512
#define ARCHIVE_FILES 4096

typedef struct {
    char *inner;
    char *source;
} ArchiveFile;

typedef struct {
    ArchiveFile *files;
    size_t count, capacity;
} ArchiveFiles;

typedef struct {
    char guest[ARCHIVE_GUEST], source[ARCHIVE_CACHE], cached[ARCHIVE_CACHE];
    off_t size;
    time_t sec;
    long nsec;
    int used;
} ArchiveMemo;

static char cache_dir[ARCHIVE_CACHE];
static int cache_level = 6;
static int enabled = 1;
static pthread_mutex_t archive_lock = PTHREAD_MUTEX_INITIALIZER;
static ArchiveMemo memo[64];
static unsigned memo_next;
static char failed[32][ARCHIVE_GUEST];
static unsigned failed_count;

static void copy_text(char *out, size_t size, const char *text) {
    if (!size) return;
    snprintf(out, size, "%s", text ? text : "");
}

static void note(char *reason, size_t reason_size, const char *format, ...) {
    if (!reason || !reason_size || reason[0]) return;
    va_list args;
    va_start(args, format);
    vsnprintf(reason, reason_size, format, args);
    va_end(args);
}

/* FNV-1a: the cache key only has to react to any content change. */
static uint64_t hash_add(uint64_t hash, const void *data, size_t size) {
    const unsigned char *p = data;
    for (size_t i = 0; i < size; ++i) {
        hash ^= p[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int read_file(const char *path, size_t limit, uint8_t **out, size_t *out_size,
                     char *reason, size_t reason_size) {
    struct stat s;
    *out = NULL;
    *out_size = 0;
    if (stat(path, &s) || !S_ISREG(s.st_mode)) {
        note(reason, reason_size, "cannot read %s: %s", path, strerror(errno));
        return 0;
    }
    if (s.st_size < 0 || (uint64_t)s.st_size > limit) {
        note(reason, reason_size, "%s is too large", path);
        return 0;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        note(reason, reason_size, "cannot read %s: %s", path, strerror(errno));
        return 0;
    }
    const size_t size = (size_t)s.st_size;
    uint8_t *data = malloc(size ? size : 1);
    if (!data) {
        fclose(f);
        note(reason, reason_size, "out of memory for %s", path);
        return 0;
    }
    if (fread(data, 1, size, f) != size) {
        fclose(f);
        free(data);
        note(reason, reason_size, "cannot read %s", path);
        return 0;
    }
    fclose(f);
    *out = data;
    *out_size = size;
    return 1;
}

static void collect_file(void *context, const char *inner, const char *source) {
    ArchiveFiles *files = context;
    if (files->count >= ARCHIVE_FILES) return;
    for (size_t i = 0; i < files->count; ++i)
        if (!strcasecmp(files->files[i].inner, inner)) return; /* the .dcx spelling came first */
    if (files->count == files->capacity) {
        const size_t capacity = files->capacity ? files->capacity * 2 : 16;
        ArchiveFile *grown = realloc(files->files, capacity * sizeof(*grown));
        if (!grown) return;
        files->files = grown;
        files->capacity = capacity;
    }
    char *inner_copy = strdup(inner), *source_copy = strdup(source);
    if (!inner_copy || !source_copy) {
        free(inner_copy);
        free(source_copy);
        return;
    }
    files->files[files->count].inner = inner_copy;
    files->files[files->count].source = source_copy;
    ++files->count;
}

static int file_compare(const void *a, const void *b) {
    const ArchiveFile *x = a, *y = b;
    return strcasecmp(x->inner, y->inner);
}

static void free_files(ArchiveFiles *files) {
    for (size_t i = 0; i < files->count; ++i) {
        free(files->files[i].inner);
        free(files->files[i].source);
    }
    free(files->files);
    files->files = NULL;
    files->count = files->capacity = 0;
}

static int failure_reported(const char *guest) {
    for (unsigned i = 0; i < failed_count; ++i)
        if (!strcmp(failed[i], guest)) return 1;
    if (failed_count < sizeof(failed) / sizeof(failed[0]))
        copy_text(failed[failed_count++], ARCHIVE_GUEST, guest);
    return 0;
}

static void report_failure(const char *guest, const char *reason) {
    if (!failure_reported(guest))
        printf("Mods: %s: %s (the game's own file is used)\n", guest, reason);
}

/* A cache file written completely: a magic and a plausible header (a crash may leave a
 * truncated rename target on a filesystem without the data flushed). */
static int cache_usable(const char *path) {
    struct stat s;
    if (stat(path, &s) || !S_ISREG(s.st_mode) || s.st_size < 4) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t magic[4];
    const size_t n = fread(magic, 1, sizeof(magic), f);
    fclose(f);
    if (n != sizeof(magic)) return 0;
    if (!memcmp(magic, "DCX\0", 4)) return s.st_size >= 0x4c;
    if (!memcmp(magic, "BND4", 4)) return s.st_size >= 0x40;
    return 0;
}

static int memo_find(const char *guest, const char *source, const struct stat *s) {
    for (size_t i = 0; i < sizeof(memo) / sizeof(memo[0]); ++i) {
        const ArchiveMemo *m = &memo[i];
        if (!m->used || strcmp(m->guest, guest) || strcmp(m->source, source)) continue;
        if (m->size != s->st_size || m->sec != s->st_mtim.tv_sec || m->nsec != s->st_mtim.tv_nsec)
            continue;
        if (!cache_usable(m->cached)) continue;
        return (int)i;
    }
    return -1;
}

static void memo_put(const char *guest, const char *source, const struct stat *s,
                     const char *cached) {
    ArchiveMemo *m = &memo[memo_next++ % (sizeof(memo) / sizeof(memo[0]))];
    copy_text(m->guest, sizeof(m->guest), guest);
    copy_text(m->source, sizeof(m->source), source);
    copy_text(m->cached, sizeof(m->cached), cached);
    m->size = s->st_size;
    m->sec = s->st_mtim.tv_sec;
    m->nsec = s->st_mtim.tv_nsec;
    m->used = 1;
}

void runtime_archive_configure(const char *user) {
    pthread_mutex_lock(&archive_lock);
    memset(memo, 0, sizeof(memo));
    memo_next = 0;
    failed_count = 0;
    enabled = !bb_env_off("BB_MOD_ARCHIVES");
    cache_level = (int)bb_env_int("BB_MOD_DCX_LEVEL", 6);
    if (cache_level < 0) cache_level = 0;
    if (cache_level > 9) cache_level = 9;
    const char *configured = bb_env("BB_MOD_CACHE_DIR");
    if (configured && *configured) {
        copy_text(cache_dir, sizeof(cache_dir), configured);
    } else {
        snprintf(cache_dir, sizeof(cache_dir), "%s/modcache",
                 user && *user ? user : "user");
    }
    if (strlen(cache_dir) + 32 >= sizeof(cache_dir)) {
        printf("Mods: the archive cache path is too long: %s\n", cache_dir);
        cache_dir[0] = 0;
    }
    pthread_mutex_unlock(&archive_lock);
}

int runtime_archive_implied(const char *guest) {
    if (!enabled) return 0;
    return runtime_mods_archive_implied(guest);
}

int runtime_archive_prepare(const char *guest, const char *source, char *out, size_t size) {
    if (!guest || !source || !out || !size) return 0;
    pthread_mutex_lock(&archive_lock);
    if (!enabled || !cache_dir[0]) {
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    struct stat source_stat;
    if (stat(source, &source_stat) || !S_ISREG(source_stat.st_mode)) {
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    const int known = memo_find(guest, source, &source_stat);
    if (known >= 0) {
        snprintf(out, size, "%s", memo[known].cached);
        pthread_mutex_unlock(&archive_lock);
        return 1;
    }

    ArchiveFiles files = {0};
    if (!runtime_mods_archive_entries(guest, &files, collect_file) || !files.count) {
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    qsort(files.files, files.count, sizeof(*files.files), file_compare);

    char reason[512] = {0};
    RuntimeBndReplace *replacements = calloc(files.count, sizeof(*replacements));
    uint8_t **owned = calloc(files.count, sizeof(*owned));
    size_t replacement_count = 0;
    if (!replacements || !owned) {
        note(reason, sizeof(reason), "out of memory");
        report_failure(guest, reason);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    for (size_t i = 0; i < files.count; ++i) {
        uint8_t *data = NULL;
        size_t data_size = 0;
        char problem[512] = {0};
        if (!read_file(files.files[i].source, REPLACE_MAX, &data, &data_size, problem,
                       sizeof(problem))) {
            if (!reason[0]) note(reason, sizeof(reason), "%s", problem);
            continue;
        }
        replacements[replacement_count].inner = files.files[i].inner;
        replacements[replacement_count].data = data;
        replacements[replacement_count].size = data_size;
        owned[replacement_count] = data;
        ++replacement_count;
    }
    if (!replacement_count) {
        if (reason[0]) report_failure(guest, reason);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }

    uint8_t *source_data = NULL;
    size_t source_size = 0;
    if (!read_file(source, ARCHIVE_MAX, &source_data, &source_size, reason, sizeof(reason))) {
        report_failure(guest, reason);
        for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    uint64_t hash = UINT64_C(1469598103934665603);
    hash = hash_add(hash, "bine-mod-archive-v1", sizeof("bine-mod-archive-v1") - 1);
    hash = hash_add(hash, source_data, source_size);
    for (size_t i = 0; i < replacement_count; ++i) {
        hash = hash_add(hash, replacements[i].inner, strlen(replacements[i].inner));
        const uint64_t n = replacements[i].size;
        hash = hash_add(hash, &n, sizeof(n));
        hash = hash_add(hash, replacements[i].data, replacements[i].size);
    }
    const unsigned char level = (unsigned char)cache_level;
    hash = hash_add(hash, &level, sizeof(level));
    char cached[ARCHIVE_CACHE + 64];
    snprintf(cached, sizeof(cached), "%s/%016llx.dcx", cache_dir, (unsigned long long)hash);

    if (cache_usable(cached)) {
        memo_put(guest, source, &source_stat, cached);
        snprintf(out, size, "%s", cached);
        for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 1;
    }

    const int was_dcx = runtime_dcx_is(source_data, source_size);
    uint8_t *raw = NULL;
    size_t raw_size = 0;
    int raw_owned = 1;
    if (was_dcx) {
        raw = runtime_dcx_inflate(source_data, source_size, &raw_size, reason, sizeof(reason));
        free(source_data);
        source_data = NULL;
        if (!raw) {
            report_failure(guest, reason);
            for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
            free(replacements);
            free(owned);
            free_files(&files);
            pthread_mutex_unlock(&archive_lock);
            return 0;
        }
    } else if (runtime_bnd_is(source_data, source_size)) {
        raw = source_data;
        raw_size = source_size;
        source_data = NULL;
        raw_owned = 1;
    } else {
        note(reason, sizeof(reason), "not a DCX or BND4 file");
        report_failure(guest, reason);
        free(source_data);
        for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }

    int applied = 0;
    size_t built_size = 0;
    uint8_t *built = runtime_bnd_rebuild(raw, raw_size, replacements, replacement_count,
                                         &built_size, &applied, reason, sizeof(reason));
    if (raw_owned) free(raw);
    if (!built) {
        report_failure(guest, reason);
        for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    if (reason[0]) printf("Mods: %s: %s\n", guest, reason);

    uint8_t *payload = built;
    size_t payload_size = built_size;
    if (was_dcx) {
        char compression[256] = {0};
        payload = runtime_dcx_deflate(built, built_size, cache_level, &payload_size, compression,
                                      sizeof(compression));
        free(built);
        built = NULL;
        if (!payload) {
            report_failure(guest, compression);
            for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
            free(replacements);
            free(owned);
            free_files(&files);
            pthread_mutex_unlock(&archive_lock);
            return 0;
        }
    }

    if (mkdir(cache_dir, 0755) && errno != EEXIST) {
        note(reason, sizeof(reason), "cannot create %s: %s", cache_dir, strerror(errno));
        report_failure(guest, reason);
        free(payload);
        for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    char temp[ARCHIVE_CACHE + 96];
    snprintf(temp, sizeof(temp), "%s.%ld.tmp", cached, (long)getpid());
    FILE *cache_file = fopen(temp, "wb");
    if (!cache_file) {
        note(reason, sizeof(reason), "cannot write %s: %s", temp, strerror(errno));
        report_failure(guest, reason);
        free(payload);
        for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    const int write_failed = fwrite(payload, 1, payload_size, cache_file) != payload_size;
    const int flush_failed = fflush(cache_file) != 0 || fsync(fileno(cache_file)) != 0;
    const int close_failed = fclose(cache_file) != 0;
    if (write_failed || flush_failed || close_failed) {
        unlink(temp);
        note(reason, sizeof(reason), "cannot write %s", temp);
        report_failure(guest, reason);
        free(payload);
        for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
        free(replacements);
        free(owned);
        free_files(&files);
        pthread_mutex_unlock(&archive_lock);
        return 0;
    }
    if (rename(temp, cached)) {
        unlink(temp);
        if (!cache_usable(cached)) {
            note(reason, sizeof(reason), "cannot place %s: %s", cached, strerror(errno));
            report_failure(guest, reason);
            free(payload);
            for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
            free(replacements);
            free(owned);
            free_files(&files);
            pthread_mutex_unlock(&archive_lock);
            return 0;
        }
    }
    printf("Mods: rebuilt %s: %d of %zu file(s) replaced (%zu -> %zu bytes) -> %s\n", guest,
           applied, replacement_count, source_size, payload_size, cached);
    memo_put(guest, source, &source_stat, cached);
    snprintf(out, size, "%s", cached);
    free(payload);
    for (size_t i = 0; i < replacement_count; ++i) free(owned[i]);
    free(replacements);
    free(owned);
    free_files(&files);
    pthread_mutex_unlock(&archive_lock);
    return 1;
}
