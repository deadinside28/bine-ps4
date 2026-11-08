// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* BND4 archive reading and rebuilding.  src/runtime_bnd.c. */
#ifndef BB_RUNTIME_BND_H
#define BB_RUNTIME_BND_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *inner;   /* the mod's path below the archive ("tae/a00.tae", "a00.tae") */
    const uint8_t *data; /* replacement contents */
    size_t size;
} RuntimeBndReplace;

int runtime_bnd_is(const uint8_t *data, size_t size);

/* Rebuilds a BND4 with the existing entries replaced.  Returns a malloc'ed archive (or NULL).
 * *applied receives the number of entries replaced.  Unmatched or ambiguous files are skipped
 * with the first reason in `reason`. */
uint8_t *runtime_bnd_rebuild(const uint8_t *data, size_t size,
                             const RuntimeBndReplace *replacements, size_t count,
                             size_t *out_size, int *applied, char *reason, size_t reason_size);

#endif
