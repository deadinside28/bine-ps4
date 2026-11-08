// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* The DCX wrapper of FromSoftware's files: "DCX\0", a DCS block with the sizes (big endian),
 * the compression parameters ("DCP\0" "DFLT" for zlib) and "DCA\0" before the stream.
 *
 * Bloodborne 1.09 uses DFLT for every .dcx file checked (all 26,913 of the retail dvdroot_ps4);
 * KRAK (Oodle) and other methods are refused instead of being guessed at. */
#define _GNU_SOURCE
#include "runtime_dcx.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#define DCX_MAX (512u << 20)
#define DCX_HEADER 0x4cu

static uint32_t be32(const uint8_t *p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

static void put_be32(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)(value >> 24);
    p[1] = (uint8_t)(value >> 16);
    p[2] = (uint8_t)(value >> 8);
    p[3] = (uint8_t)value;
}

int runtime_dcx_is(const uint8_t *data, size_t size) {
    return data && size >= 4 && !memcmp(data, "DCX\0", 4);
}

uint8_t *runtime_dcx_inflate(const uint8_t *data, size_t size, size_t *out_size, char *reason,
                             size_t reason_size) {
    if (out_size) *out_size = 0;
#define FAIL(text) do { if (reason && reason_size) snprintf(reason, reason_size, "%s", text); return NULL; } while (0)
    if (!data || !runtime_dcx_is(data, size)) FAIL("not a DCX file");
    if (size < DCX_HEADER) FAIL("a truncated DCX header");
    const uint32_t dcs = be32(data + 8), dcp = be32(data + 12), stream = be32(data + 20);
    if (dcs > size || dcs + 12 > size || memcmp(data + dcs, "DCS\0", 4)) FAIL("no DCS block");
    if (dcp > size || dcp + 8 > size || memcmp(data + dcp, "DCP\0", 4)) FAIL("no DCP block");
    if (memcmp(data + dcp + 4, "DFLT", 4)) FAIL("DCX compression is not DFLT (only zlib is supported)");
    if (stream > size || stream < 8 || memcmp(data + stream - 8, "DCA\0", 4)) FAIL("no DCA block");
    const uint32_t unpacked = be32(data + dcs + 4);
    if (!unpacked || unpacked > DCX_MAX) FAIL("a DCX size outside the supported range");
    uint8_t *out = malloc(unpacked);
    if (!out) FAIL("out of memory for a DCX payload");
    uLongf length = unpacked;
    if (uncompress(out, &length, data + stream, (uLong)(size - stream)) != Z_OK || length != unpacked) {
        free(out);
        FAIL("the DCX zlib stream does not unpack");
    }
    if (out_size) *out_size = unpacked;
    return out;
#undef FAIL
}

uint8_t *runtime_dcx_deflate(const uint8_t *data, size_t size, int level, size_t *out_size,
                             char *reason, size_t reason_size) {
    if (out_size) *out_size = 0;
#define FAIL(text) do { if (reason && reason_size) snprintf(reason, reason_size, "%s", text); return NULL; } while (0)
    if (size > UINT32_MAX) FAIL("the payload is larger than DCX can describe");
    if (level < 0) level = 0;
    if (level > 9) level = 9;
    uLong bound = compressBound((uLong)size);
    if (bound > UINT32_MAX || bound > SIZE_MAX - DCX_HEADER) FAIL("the compressed payload is too large");
    uint8_t *out = malloc(DCX_HEADER + (size_t)bound);
    if (!out) FAIL("out of memory for a DCX payload");
    uLongf packed = bound;
    if (compress2(out + DCX_HEADER, &packed, data, (uLong)size, level) != Z_OK) {
        free(out);
        FAIL("zlib refused the payload");
    }
    memset(out, 0, DCX_HEADER);
    memcpy(out, "DCX\0", 4);
    put_be32(out + 4, 0x00010000u);
    put_be32(out + 8, 0x18);
    put_be32(out + 12, 0x24);
    put_be32(out + 16, 0x44);
    put_be32(out + 20, DCX_HEADER);
    memcpy(out + 0x18, "DCS\0", 4);
    put_be32(out + 0x1c, (uint32_t)size);
    put_be32(out + 0x20, (uint32_t)packed);
    memcpy(out + 0x24, "DCP\0", 4);
    memcpy(out + 0x28, "DFLT", 4);
    put_be32(out + 0x2c, 0x20);
    out[0x30] = (uint8_t)level; /* the retail files put the level as one byte here */
    /* The retail DCP block ends with 00 01 01 00; keep it (the value is not known to matter). */
    out[0x40] = 0x00; out[0x41] = 0x01; out[0x42] = 0x01; out[0x43] = 0x00;
    memcpy(out + 0x44, "DCA\0", 4);
    put_be32(out + 0x48, 8);
    if (out_size) *out_size = DCX_HEADER + (size_t)packed;
    return out;
#undef FAIL
}
