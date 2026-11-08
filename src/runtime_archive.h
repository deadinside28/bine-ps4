// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Rebuilt game archives for files placed inside them by mods.  src/runtime_archive.c. */
#ifndef BB_RUNTIME_ARCHIVE_H
#define BB_RUNTIME_ARCHIVE_H

#include <stddef.h>

/* Sets the cache folder (<user>/modcache, or BB_MOD_CACHE_DIR) and the BB_* switches. */
void runtime_archive_configure(const char *user);

/* 1 when mods provide files below this guest archive path (cheap, no file I/O). */
int runtime_archive_implied(const char *guest);

/* Builds the archive for +guest+ from the game's +source+ and the mods' inner files; returns 1
 * and the cached host path in +out+.  On any problem returns 0 and the game's file stays. */
int runtime_archive_prepare(const char *guest, const char *source, char *out, size_t size);

#endif
