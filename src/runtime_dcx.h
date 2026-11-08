// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* The DFLT (zlib) DCX wrapper of FromSoftware's files.  src/runtime_dcx.c. */
#ifndef BB_RUNTIME_DCX_H
#define BB_RUNTIME_DCX_H

#include <stddef.h>
#include <stdint.h>

/* 1 when the buffer starts with "DCX\0". */
int runtime_dcx_is(const uint8_t *data, size_t size);

/* Inflates a DFLT DCX; returns a malloc'ed buffer (or NULL and a reason). */
uint8_t *runtime_dcx_inflate(const uint8_t *data, size_t size, size_t *out_size, char *reason,
                             size_t reason_size);

/* Wraps a payload in a DFLT DCX with zlib level 0..9; returns a malloc'ed buffer (or NULL). */
uint8_t *runtime_dcx_deflate(const uint8_t *data, size_t size, int level, size_t *out_size,
                             char *reason, size_t reason_size);

#endif
