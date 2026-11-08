// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the first consumer of the libGnm replacement layer, the resource object registry. The
// game creates its textures and buffers through libGnm; these observers record the object and its
// data address in the port. A T#/V# that reaches a draw is then looked up by its data address,
// which is the lookup the replacement path would use instead of guessing from the descriptor.
// Nothing here changes the render.
#pragma once

#include <cstdint>

namespace BbGnmObjects {

/// Called once by the libGnm layer before it finds and hooks the functions.
void RegisterImplementations();

/// BB_GNM_LIB=1 (the layer's own switch); false keeps the draw path free.
bool Enabled();

/// Observer producers from DCB resource/target binders (guest threads, lock-free).
void PublishTransientBuffer(std::uint64_t address, std::uint64_t size);
void PublishBoundTexture(std::uint64_t address, std::uint32_t width, std::uint32_t height);
void PublishTargetTexture(std::uint64_t address, std::uint32_t width, std::uint32_t height);
void PublishDepthTarget(std::uint64_t address, bool verify_depth = true);

/// Draw path, GPU thread: one T#/V#/target whose binding is being set up.
void NoteTexture(std::uint64_t address);
void NoteBuffer(std::uint64_t address, std::uint64_t size);
void CountTsharp(std::uint64_t address, std::uint32_t format, std::uint32_t width,
                 std::uint32_t height, std::uint32_t levels);
void CountVsharp(std::uint64_t address, std::uint32_t format, std::uint32_t stride,
                 std::uint32_t num_records);
void NoteColorTarget(std::uint64_t address);
void NoteDepthTarget(std::uint64_t address);

/// Every BB_GNM_LIB_REPORT seconds (layer's reporter thread).
void Report();

/// Unit-test helper: true when `address` is currently known to the registry/recent cache.
bool IsKnownAddressForTest(std::uint64_t address);

} // namespace BbGnmObjects
