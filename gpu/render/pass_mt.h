// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: render passes on worker threads, first slice (docs/PASS_MT.md). The command stream is
// cut at render-pass ends instead of inside an open pass; the pass is recorded as one unit by a
// recording thread while stage B prepares the next one. BB_PASS_MT=1 turns it on (default off).
// The preflight here is the seam for a pass worker: it checks a pass's prepared guest-memory
// slices and their BbMem::ChunkEpoch stamps without touching any Vulkan state.
#pragma once

#include <cstdint>

#include "common/types.h"

namespace Vulkan::PassMt {

/// BB_PASS_MT=1 (read once): cut recording segments at render-pass ends.
[[nodiscard]] bool Enabled();

/// A segment cut made at a pass end: `bytes` of commands handed to a recording thread.
void NoteCut(std::uint64_t bytes);

/// Pass structure (diagnostics, only with BB_PASS_MT=1): a render pass opened, a draw recorded.
void NotePass();
void NoteDraw();

/// A guest-memory range a pass reads, captured when its descriptor/buffer plan was made. `stamp`
/// is BbMem::ChunkEpoch::StampNow: a chunk digest while the range is write-trapped, else the
/// global CPU-change epoch.
struct Slice {
    VAddr address = 0;
    u64 size = 0;
    u64 stamp = 0;
};

/// A pass's prepared slices and the BbGnmConsts chunk-resolution generation they were resolved
/// under. Fixed size: a pass worker copies this by value and validates it on its own thread.
inline constexpr u32 MaxSlices = 64;

struct PassSlices {
    u64 generation = 0;
    u32 num_slices = 0;
    Slice slices[MaxSlices]{};
};

enum class SliceFault : u8 {
    None = 0,
    Empty,           ///< a zero-length slice (no stamp can cover it)
    OutOfRange,      ///< outside ChunkEpoch's 2^40 chunk space or a u64 wrap
    InvalidCount,    ///< num_slices > MaxSlices
    GenerationMoved, ///< BbGnmConsts' chunk resolution changed since the pass was prepared
    StampMoved,      ///< the CPU changed the range since its stamp was captured
};

struct Check {
    SliceFault fault = SliceFault::None;
    u32 slice = 0; ///< the first failing slice (no fault: the number of slices checked)
    [[nodiscard]] bool Ok() const noexcept { return fault == SliceFault::None; }
};

/// BbMem::ChunkEpoch::StampNow for a pass slice.
[[nodiscard]] u64 CaptureStamp(VAddr address, u64 size);

/// BbGnmConsts::MakeChunkCacheGeneration: the key of its O(1) 64-KiB chunk resolution. A pass whose
/// generation moved must be resolved again (its chunks may point to another MemorySource).
[[nodiscard]] u64 GenerationNow(u64 unmaps_queued, u64 layer_generation, u64 source_version);

/// Validates a pass's slices, splitting them over up to `workers` threads (the caller's thread is
/// one of them). The input is read-only and nothing shared is written: each worker writes only its
/// own result, merged by the lowest failing slice. Only the chunk table's atomics are read.
[[nodiscard]] Check CheckPass(const PassSlices& pass, u64 current_generation, u32 workers = 1);

/// Capture for the next preflight: called by the producer thread for each guest range the pass
/// reads. Duplicate ranges keep their first stamp. The record is validated and cleared by the
/// next NotePass.
void NoteSlice(VAddr address, u64 size, u64 generation);

/// The BbGnmConsts chunk-resolution generation current at the next pass boundary; NotePass rejects
/// a record whose slices were captured under another one. Call before the scheduler starts a pass.
void NoteGeneration(u64 generation);

/// Preflight counters (diagnostics; the unit test also checks the capture path). Producer thread
/// only, like the counters it reads.
struct Stats {
    std::uint64_t preflights = 0; ///< passes with slices validated
    std::uint64_t slices = 0;     ///< slices validated
    std::uint64_t stale = 0;      ///< passes rejected (a fault above)
};
[[nodiscard]] Stats GetStats();

} // namespace Vulkan::PassMt
