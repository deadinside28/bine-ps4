// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: unit test for BB_GNM_DIRECT_CONSTS' ring tracking: a slab's first lap is a warmup, a
// wrap whose previous tick the GPU has not finished copies, the tick finishing lets the wrap
// through, and a cached 64-KiB chunk answer dies with the generation (layer mapping, source list).
#include "gnm_lib/bbport_gnm_consts.h"

#include "layer/bblayer_gpu_memory.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

extern "C" int bb_test_trap_covered;

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u64 kBase = 0x1000000000ull;      // 16-KiB slab aligned, below the 2^40 limit
constexpr u64 kPhysBase = 0x2000000000ull;  // where the guest range is in the source
constexpr u64 kSourceSize = 1ull << 20;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

bool Translate(u64 va, u64* phys, u64* end) {
    if (va < kBase || va >= kBase + kSourceSize) {
        return false;
    }
    *phys = kPhysBase + (va - kBase);
    *end = kBase + kSourceSize;
    return true;
}

bool TickFree(u64) {
    return true;
}

bool TickBusy(u64) {
    return false;
}

u64 Generation() {
    return BbGnmConsts::MakeChunkCacheGeneration(
        0, 0, BbLayer::GpuMemory::Get().SourceVersion());
}

BbGnmConsts::DirectSlice Resolve(u64 address, u64 generation, u64 tick, bool free_or_busy) {
    return BbGnmConsts::TryResolveDirect(address, 256, 16, generation, tick,
                                         free_or_busy ? TickFree : TickBusy);
}

} // namespace

int main() {
    Check(BbGnmConsts::MakeChunkCacheGeneration(1, 2, 3) !=
              BbGnmConsts::MakeChunkCacheGeneration(2, 2, 3),
          "an unmap changes the chunk cache generation");
    Check(BbGnmConsts::MakeChunkCacheGeneration(1, 2, 3) !=
              BbGnmConsts::MakeChunkCacheGeneration(1, 3, 3),
          "a layer mapping change changes the generation");
    Check(BbGnmConsts::MakeChunkCacheGeneration(1, 2, 3) !=
              BbGnmConsts::MakeChunkCacheGeneration(1, 2, 4),
          "a new source changes the generation");

    BbGnmConsts::SetModeForTest(BbGnmConsts::Mode::On);
    BbGnmConsts::ResetForTest();

    // The guest writes three forward slices into one 16-KiB slab (the cballoc ring is confirmed
    // by its third step) and binds the first through a V#.
    BbGnmConsts::NoteSlice(kBase + 0, 256, BbGnmConsts::Origin::CbAlloc);
    BbGnmConsts::NoteSlice(kBase + 256, 256, BbGnmConsts::Origin::CbAlloc);
    BbGnmConsts::NoteSlice(kBase + 512, 256, BbGnmConsts::Origin::CbAlloc);

    // The layer's memory module: [kBase, kBase + 1 MiB) is one guest source.
    auto& layer = BbLayer::GpuMemory::Get();
    layer.SetTranslate(Translate);
    void* const owner = reinterpret_cast<void*>(0x1234);
    layer.AddGuestSource(kPhysBase, kSourceSize, reinterpret_cast<VkBuffer>(std::uintptr_t{1}), 0,
                         owner);

    // First lap: confirmed by the guest, but the EOP distance is not known yet.
    auto slice = Resolve(kBase, Generation(), 1, true);
    Check(slice.reject == BbGnmConsts::RejectReason::Warmup, "the first lap is a warmup copy");
    Check(BbGnmConsts::GetSummary().warmup_copy == 1, "the warmup copy is counted");
    // Stage A's cursor advances to the end of the lap (so the next slice can be a wrap).
    slice = Resolve(kBase + 512, Generation(), 1, true);
    Check(slice.reject == BbGnmConsts::RejectReason::Warmup, "the lap end is still a warmup");

    // The guest's next allocation wraps the ring; the previous tick (1) has finished.
    BbGnmConsts::NoteSlice(kBase + 0, 256, BbGnmConsts::Origin::CbAlloc);
    const u64 generation = Generation();
    slice = Resolve(kBase, generation, 2, true);
    Check(slice.reject == BbGnmConsts::RejectReason::None, "a proven wrap resolves the chunk");
    Check(slice.source != nullptr && slice.offset == 0, "the direct slice points at the source");
    Check(slice.ring_id != 0 && slice.ring_id != ~0u, "the direct id is a valid V2SetSkip tag");
    Check(BbGnmConsts::GetSummary().wraps_detected >= 1, "the wrap is counted");

    // The 64-KiB chunk answer is cached by the generation; a new generation re-resolves it.
    const u64 hits = BbGnmConsts::GetSummary().chunk_cache_hits;
    const u64 misses = BbGnmConsts::GetSummary().chunk_cache_misses;
    slice = Resolve(kBase + 256, generation, 3, true);
    Check(slice.reject == BbGnmConsts::RejectReason::None, "a forward slice stays direct");
    Check(BbGnmConsts::GetSummary().chunk_cache_hits == hits + 1, "the chunk answer is a hit");
    Check(BbGnmConsts::GetSummary().chunk_cache_misses == misses, "a hit is not a miss");
    slice = Resolve(kBase + 512, generation + 1, 4, true);
    Check(slice.reject == BbGnmConsts::RejectReason::None, "a new generation still resolves");
    Check(BbGnmConsts::GetSummary().chunk_cache_misses == misses + 1,
          "a new generation misses the cached chunk");

    // The ring wraps again while the GPU has not finished the tick that read the old tail.
    BbGnmConsts::NoteSlice(kBase + 512, 256, BbGnmConsts::Origin::CbAlloc);
    BbGnmConsts::NoteSlice(kBase + 0, 256, BbGnmConsts::Origin::CbAlloc);
    slice = Resolve(kBase, generation, 5, false);
    Check(slice.reject == BbGnmConsts::RejectReason::WrapHazard,
          "a wrap over an unfinished tick copies");
    Check(BbGnmConsts::GetSummary().wrap_hazard_copy >= 1, "the hazard copy is counted");

    // The GPU catches up: the old tail is free, the bytes the game wrote there are readable.
    slice = Resolve(kBase, generation, 6, true);
    Check(slice.reject == BbGnmConsts::RejectReason::None, "the finished tick lets the wrap through");

    // A static asset whose range is write-trapped is safe without any lap of the ring.
    bb_test_trap_covered = 1;
    slice = Resolve(kBase + 0x10000, Generation(), 1, false);
    Check(slice.reject == BbGnmConsts::RejectReason::None, "a trapped asset binds directly");
    Check(slice.from_trapped, "the trapped origin is reported");
    Check(slice.offset == 0x10000, "the direct offset is the source-relative address");
    const u64 trapped_hits = BbGnmConsts::GetSummary().chunk_cache_hits;
    slice = Resolve(kBase + 0x10000, Generation(), 1, false);
    Check(slice.reject == BbGnmConsts::RejectReason::None, "the trapped asset is cached");
    Check(BbGnmConsts::GetSummary().chunk_cache_hits == trapped_hits + 1,
          "the second trapped lookup is a chunk cache hit");
    slice = Resolve(kBase + 0x10008, Generation(), 1, false);
    Check(slice.reject == BbGnmConsts::RejectReason::Unaligned,
          "an unaligned direct offset copies");

    // The source goes away (the runtime gave the chunk back): the same answer must not bind it.
    layer.RemoveGuestSource(owner);
    slice = Resolve(kBase + 0x10000, Generation(), 1, false);
    Check(slice.reject == BbGnmConsts::RejectReason::NoChunkSource,
          "a removed source is not resolved from the cache");
    bb_test_trap_covered = 0;

    BbGnmConsts::ResetForTest();
    std::printf("PASS: gnm consts ring tracking\n");
    return 0;
}
