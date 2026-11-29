// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Native arm64 builds (force-included by CMakeLists.txt): the x86 intrinsics the host side of
// bine-ps4 uses for cycle counts, spin waits and CRC32C. The guest's own x86-64 code never reaches
// these: on arm64 it runs in bbcpu. From bloodborne-runtime's gpu/shim/bbport_arm64_compat.h by
// Pablo Souza (GPL-2.0-or-later there), licensed here under MPL-2.0 by its author.
#pragma once
#if defined(__aarch64__)
#include <stdint.h>

/* __rdtsc counts the arm64 virtual timer scaled to ~2.4 GHz, so thresholds written in x86 cycles
 * keep their meaning (24 MHz on Apple Silicon). */
static inline uint64_t __rdtsc(void) {
    uint64_t ticks;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(ticks));
    return ticks * 100;
}
static inline void _mm_pause(void) { __asm__ volatile("yield"); }
static inline void _mm_lfence(void) { __asm__ volatile("dsb ld" ::: "memory"); }
#define __builtin_ia32_pause() __asm__ volatile("yield")

/* SSE4.2's crc32 instruction computes CRC32C (Castagnoli), which arm64 has as crc32c*: the same
 * values. */
static inline uint32_t _mm_crc32_u8(uint32_t crc, uint8_t v) { return __builtin_arm_crc32cb(crc, v); }
static inline uint32_t _mm_crc32_u16(uint32_t crc, uint16_t v) { return __builtin_arm_crc32ch(crc, v); }
static inline uint32_t _mm_crc32_u32(uint32_t crc, uint32_t v) { return __builtin_arm_crc32cw(crc, v); }
static inline uint64_t _mm_crc32_u64(uint64_t crc, uint64_t v) {
    return __builtin_arm_crc32cd((uint32_t)crc, v);
}
/* Xbyak assembles x86-64 code (guest hooks, SRT walkers) that bbcpu runs: its 64-bit mode. */
#define XBYAK64 1
#define XBYAK64_GCC 1
#endif
