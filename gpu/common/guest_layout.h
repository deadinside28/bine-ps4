// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// The guest's address layout, all below 1 TiB: PS4 code and GPU descriptors pack pointers into
// 40 bits, so nothing the guest sees may lie above it.
//
// [BINE_LOW_MIN, BINE_USER_MIN): host-owned memory the guest sees (src/runtime_memory/low.c). The
//   game's image is the first block placed there, so it starts at BINE_IMAGE_BASE; then stacks,
//   trampolines and thread records.
// [BINE_USER_MIN, BINE_USER_MAX): the game's own mappings (direct and flexible memory); its heaps
//   sit at BINE_USER_MIN + their physical address.
//
// Linux and Windows: low range from 32 GiB, the game's from 64 GiB. Native arm64 macOS: a process
// cannot map anything below 0x7000000000 (the system's shared region), and the host's own
// allocations (Metal, the system allocator) start there, so the same layout moves up to 512 GiB.
// The sizes stay the same (a 32 GiB low range), so windows measured from BINE_LOW_MIN, such as the
// GPU page table's, cover the same memory on every host.
//
// C, C++ and (through CMake's BINE_GUEST_LOW_MIN_GIB) the compute shaders read these values.
#ifndef BINE_GUEST_LAYOUT_H
#define BINE_GUEST_LAYOUT_H

#if defined(__APPLE__) && defined(__aarch64__)
#define BINE_LOW_MIN 0x8000000000ull
#define BINE_USER_MIN 0x8800000000ull
#else
#define BINE_LOW_MIN 0x0800000000ull
#define BINE_USER_MIN 0x1000000000ull
#endif
#define BINE_USER_MAX 0xfc00000000ull
#define BINE_IMAGE_BASE BINE_LOW_MIN

#endif
