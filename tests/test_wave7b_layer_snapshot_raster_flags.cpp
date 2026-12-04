// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 7B, Package 7B-3 unit & multithreaded stress test suite:
//   1. Opt-in environment switches BB_LAYER_CHUNK_TABLE, BB_RASTER_FRAME_FLAGS, and
//      BB_SPAN_ADMIT_FRAME_START default to 0 and react to bb_env_cache_epoch() invalidation.
//   2. LayerChunkSnapshot (512B L1d-resident 16-entry seqlock table, 0 bytes in PT_TLS):
//      O(1) offset resolution, chunk-boundary miss, overflow guard, OnMap/OnWiden/OnUnmap
//      carving & coalescing, pre-retirement InvalidateBuffer, and Stamps invalidation.
//   3. Multithreaded seqlock stress test: 4 concurrent reader threads + concurrent writer
//      executing Map / Widen / Unmap cycles, verifying zero torn reads and zero stale retired
//      chunk pointers after OnUnmap.
//   4. BufferCache::NoteBindingWriteTick 64-KiB chunk fast-skip (TrySkipBindingWriteChunk):
//      2 scalar fields, zero TLS, accurate per-tick/per-chunk deduplication and boundary handling.
//   5. Rasterizer frame_fast_flags_ aggregation & invalidation (frame/display boundary +
//      bb_env_cache_epoch()) and single-target ClosedPassMemo TargetViewDirectory generation check.

#ifndef BINE_WAVE7B3_STANDALONE_TEST
#define BINE_WAVE7B3_STANDALONE_TEST
#endif

#include "buffers/buffer_cache.h"
#include "render/rasterizer.h"
#include "render/target_view_directory.h"
#include "shim/bb_env.h"

#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace VideoCore {
class Buffer {
public:
    std::uint64_t id = 0;
    std::uint64_t phys_Origin = 0;
    std::uint64_t expected_va_anchor = 0;
    std::atomic<bool> retired{false};
};
} // namespace VideoCore

namespace {

struct ScopedEnvVar {
    const char* name;
    bool had_old = false;
    char old_buf[128]{};

    ScopedEnvVar(const char* var_name, const char* value) : name{var_name} {
        if (const char* prev = std::getenv(var_name)) {
            had_old = true;
            std::snprintf(old_buf, sizeof(old_buf), "%s", prev);
        }
        Set(var_name, value);
    }

    ~ScopedEnvVar() {
        Set(name, had_old ? old_buf : nullptr);
    }

    static void Set(const char* var_name, const char* value) {
#ifndef _WIN32
        if (value != nullptr) {
            ::setenv(var_name, value, 1);
        } else {
            ::unsetenv(var_name);
        }
#else
        _putenv_s(var_name, value != nullptr ? value : "");
#endif
        bb_env_invalidate_cache();
    }
};

[[nodiscard]] vk::Image FakeVkImage(u64 tag) noexcept {
    return vk::Image{std::bit_cast<VkImage>(tag)};
}

[[nodiscard]] vk::ImageView FakeVkView(u64 tag) noexcept {
    return vk::ImageView{std::bit_cast<VkImageView>(tag)};
}

void TestOptInDefaultsAndEpochSwitch() {
    ScopedEnvVar g1{"BB_LAYER_CHUNK_TABLE", nullptr};
    ScopedEnvVar g2{"BB_RASTER_FRAME_FLAGS", nullptr};
    ScopedEnvVar g3{"BB_SPAN_ADMIT_FRAME_START", nullptr};

    assert(!VideoCore::LayerChunkTableEnabled());
    assert(!Vulkan::RasterFrameFlagsEnabled());
    assert(!Vulkan::SpanAdmitFrameStartEnabled());

    ScopedEnvVar::Set("BB_LAYER_CHUNK_TABLE", "1");
    ScopedEnvVar::Set("BB_RASTER_FRAME_FLAGS", "1");
    ScopedEnvVar::Set("BB_SPAN_ADMIT_FRAME_START", "1");

    assert(VideoCore::LayerChunkTableEnabled());
    assert(Vulkan::RasterFrameFlagsEnabled());
    assert(Vulkan::SpanAdmitFrameStartEnabled());

    ScopedEnvVar::Set("BB_LAYER_CHUNK_TABLE", "0");
    ScopedEnvVar::Set("BB_RASTER_FRAME_FLAGS", "0");
    ScopedEnvVar::Set("BB_SPAN_ADMIT_FRAME_START", "0");

    assert(!VideoCore::LayerChunkTableEnabled());
    assert(!Vulkan::RasterFrameFlagsEnabled());
    assert(!Vulkan::SpanAdmitFrameStartEnabled());
}

void TestLayerChunkSnapshotFunctional() {
    using Snapshot = VideoCore::LayerChunkSnapshot;
    static_assert(sizeof(Snapshot::ChunkEntry) == 32);
    static_assert(sizeof(std::array<Snapshot::ChunkEntry, Snapshot::kNumEntries>) == 512);

    Snapshot snap{};
    assert(snap.Sequence() == 0);

    VideoCore::Buffer chunk_a{.id = 1, .phys_Origin = 0x100000, .expected_va_anchor = 0x100000000ull};
    VideoCore::Buffer chunk_b{.id = 2, .phys_Origin = 0x900000, .expected_va_anchor = 0x110000000ull};

    const Snapshot::Stamps st1{
        .owner_id = 7,
        .unmaps_queued = 0,
        .ready_maps_queued = 3,
        .source_version = 11,
    };

    constexpr u64 kVaA = 0x100000000ull;
    constexpr u64 kSize64M = 64ull << 20;
    constexpr u64 kSize256M = 256ull << 20;
    constexpr u64 kBaseOffA = 0x40000ull;

    snap.OnMap(kVaA, kVaA + kSize64M, &chunk_a, kBaseOffA, &st1);
    assert((snap.Sequence() & 1ull) == 0ull);
    assert(snap.Sequence() > 0ull);

    std::pair<const VideoCore::Buffer*, u64> hit{};
    // Interior sub-range hit: O(1) offset = base_offset + (address - guest_va_begin).
    assert(snap.TryLookup(kVaA + 0x12340ull, 0x1000ull, st1, hit));
    assert(hit.first == &chunk_a);
    assert(hit.second == kBaseOffA + 0x12340ull);

    // Boundary crossing past chunk end must miss (delegates to PoolLock slow path / clamp_huge).
    assert(!snap.TryLookup(kVaA + kSize64M - 0x800ull, 0x1000ull, st1, hit));

    // Zero size and 64-bit address wraparound must safely miss.
    assert(!snap.TryLookup(kVaA, 0ull, st1, hit));
    assert(!snap.TryLookup(~u64{0} - 0xFFull, 0x200ull, st1, hit));

    // Lazy Widen extends [kVaA, kVaA + 64MiB) -> [kVaA, kVaA + 256MiB) seamlessly.
    snap.OnWiden(kVaA, kVaA + kSize256M, &chunk_a, kBaseOffA, &st1);
    assert(snap.TryLookup(kVaA + kSize64M - 0x800ull, 0x1000ull, st1, hit));
    assert(hit.first == &chunk_a);
    assert(hit.second == kBaseOffA + kSize64M - 0x800ull);

    // Interior OnUnmap splits [kVaA, kVaA + 256MiB) around [kVaA + 128MiB, kVaA + 160MiB).
    constexpr u64 kHoleBegin = kVaA + (128ull << 20);
    constexpr u64 kHoleEnd = kVaA + (160ull << 20);
    Snapshot::Stamps st2 = st1;
    st2.unmaps_queued = 1;
    snap.OnUnmap(kHoleBegin, kHoleEnd, &st2);

    // Old stamp must miss immediately.
    assert(!snap.TryLookup(kVaA + 0x1000ull, 0x1000ull, st1, hit));
    // Unmapped hole and cross-hole ranges must miss.
    assert(!snap.TryLookup(kHoleBegin, 0x1000ull, st2, hit));
    assert(!snap.TryLookup(kHoleBegin - 0x800ull, 0x1000ull, st2, hit));
    // Left and right surviving pieces preserve exact offsets.
    assert(snap.TryLookup(kVaA + 0x2000ull, 0x4000ull, st2, hit));
    assert(hit.first == &chunk_a && hit.second == kBaseOffA + 0x2000ull);
    assert(snap.TryLookup(kHoleEnd + 0x5000ull, 0x4000ull, st2, hit));
    assert(hit.first == &chunk_a && hit.second == kBaseOffA + (kHoleEnd - kVaA) + 0x5000ull);

    // Map second chunk and test InvalidateBuffer before deferred deletion.
    constexpr u64 kVaB = 0x200000000ull;
    snap.OnMap(kVaB, kVaB + kSize64M, &chunk_b, 0x8000ull, &st2);
    assert(snap.TryLookup(kVaB + 0x100ull, 0x200ull, st2, hit));
    assert(hit.first == &chunk_b && hit.second == 0x8100ull);

    snap.InvalidateBuffer(&chunk_b);
    assert(!snap.TryLookup(kVaB + 0x100ull, 0x200ull, st2, hit));
    assert(snap.TryLookup(kVaA + 0x2000ull, 0x1000ull, st2, hit));

    // SyncStampsOrClear drops cached entries when source_version / unmaps move.
    Snapshot::Stamps st3 = st2;
    st3.source_version = 12;
    snap.SyncStampsOrClear(st3);
    assert(!snap.TryLookup(kVaA + 0x2000ull, 0x1000ull, st3, hit));
}

void TestLayerChunkSnapshotMultithreadedStress() {
    using Snapshot = VideoCore::LayerChunkSnapshot;
    Snapshot snap{};

    // 32 distinct chunk buffers cycled across 20 virtual regions (forces 16-slot eviction too).
    constexpr size_t kPoolBuffers = 32;
    constexpr size_t kRegions = 20;
    constexpr u64 kRegionStride = 512ull << 20; // 512 MiB spacing
    constexpr u64 kBaseVa = 0x1000000000ull;

    std::array<VideoCore::Buffer, kPoolBuffers> buffers{};
    for (size_t i = 0; i < kPoolBuffers; ++i) {
        const size_t reg = i % kRegions;
        buffers[i].id = i + 1;
        buffers[i].phys_Origin = (i + 1) * (16ull << 20);
        buffers[i].expected_va_anchor = kBaseVa + reg * kRegionStride;
        buffers[i].retired.store(false, std::memory_order_relaxed);
    }

    // Encode deterministic base_offset formula per buffer id:
    // For any buffer `b`, at `va >= b.expected_va_anchor`, expected offset is:
    //   (b.id * 0x10000ull) + (va - b.expected_va_anchor).
    auto expected_offset_for = [](const VideoCore::Buffer& b, u64 va) noexcept -> u64 {
        return (b.id * 0x10000ull) + (va - b.expected_va_anchor);
    };

    std::atomic<bool> start_flag{false};
    std::atomic<bool> stop_flag{false};
    std::atomic<u64> total_reads{0};
    std::atomic<u64> total_hits{0};

    constexpr size_t kNumReaders = 4;
    std::array<std::thread, kNumReaders> readers;
    for (size_t tid = 0; tid < kNumReaders; ++tid) {
        readers[tid] = std::thread([&, tid]() {
            while (!start_flag.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            u64 state = 0x9E3779B97F4A7C15ull ^ (u64(tid + 1) * 0xBF58476D1CE4E5B9ull);
            u64 local_reads = 0;
            u64 local_hits = 0;
            while (!stop_flag.load(std::memory_order_relaxed) || local_reads < 40000) {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                const u64 rnd = state * 0x2545F4914F6CDD1Dull;

                const size_t reg = static_cast<size_t>(rnd % kRegions);
                const u64 reg_va = kBaseVa + reg * kRegionStride;
                const u64 sub_off = ((rnd >> 8) & 0x7FFFull) * 0x1000ull; // 0 .. ~128 MiB
                const u64 req_va = reg_va + sub_off;
                const u64 req_sz = (((rnd >> 24) & 0xFull) + 1ull) * 0x100ull;

                std::pair<const VideoCore::Buffer*, u64> out{};
                if (snap.TryLookup(req_va, req_sz, out)) {
                    assert(out.first != nullptr);
                    assert(out.first >= buffers.data() &&
                           out.first < buffers.data() + buffers.size());
                    assert(out.first->expected_va_anchor == reg_va);
                    assert(out.second == expected_offset_for(*out.first, req_va));
                    ++local_hits;
                }
                ++local_reads;
            }
            total_reads.fetch_add(local_reads, std::memory_order_relaxed);
            total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        });
    }

    std::thread writer([&]() {
        start_flag.store(true, std::memory_order_release);
        for (u32 iter = 0; iter < 6000; ++iter) {
            const size_t buf_idx = iter % kPoolBuffers;
            VideoCore::Buffer& buf = buffers[buf_idx];
            const u64 reg_va = buf.expected_va_anchor;
            const u64 base_off = buf.id * 0x10000ull;

            constexpr u64 kNarrow = 32ull << 20;
            constexpr u64 kWide = 192ull << 20;

            buf.retired.store(false, std::memory_order_release);
            // 1. Map initial 32 MiB window.
            snap.OnMap(reg_va, reg_va + kNarrow, &buf, base_off);
            // 2. Widen to 192 MiB window.
            snap.OnWiden(reg_va, reg_va + kWide, &buf, base_off);
            // 3. Partial unmap of middle or head window while preserving linear invariant.
            if ((iter & 3u) == 0u) {
                snap.OnUnmap(reg_va + (64ull << 20), reg_va + (96ull << 20));
            } else if ((iter & 3u) == 1u) {
                snap.OnUnmap(reg_va, reg_va + (16ull << 20));
            }
            // 4. Full unmap of region strictly before marking chunk retired.
            if ((iter % 5u) == 4u) {
                snap.OnUnmap(reg_va, reg_va + kWide);
                buf.retired.store(true, std::memory_order_release);
                // Post-OnUnmap check: no reader on this thread or new seqlock epoch can hit reg_va.
                std::pair<const VideoCore::Buffer*, u64> verify_miss{};
                assert(!snap.TryLookup(reg_va + 0x1000ull, 0x100ull, verify_miss));
            }
        }
        stop_flag.store(true, std::memory_order_release);
    });

    writer.join();
    for (auto& t : readers) {
        t.join();
    }

    assert((snap.Sequence() & 1ull) == 0ull);
    assert(total_reads.load() >= 160000ull);
    assert(total_hits.load() > 0ull);
}

void TestNoteBindingWriteTickFastSkip() {
    u64 last_chunk = ~0ull;
    u64 last_tick = ~0ull;

    constexpr VAddr kChunkBase = 0x104020000ull; // 64 KiB aligned (chunk 0x10402)
    constexpr u64 kTick1 = 100ull;
    constexpr u64 kTick2 = 101ull;

    // First write into chunk 0x10402 on tick 100 must NOT skip (populates scalar state).
    assert(!VideoCore::TrySkipBindingWriteChunk(kChunkBase + 0x100ull, 256ull, kTick1, last_chunk,
                                                last_tick));
    assert(last_chunk == (kChunkBase >> 16));
    assert(last_tick == kTick1);

    // Subsequent writes at different offsets/sizes inside the same 64 KiB chunk on tick 100 skip!
    assert(VideoCore::TrySkipBindingWriteChunk(kChunkBase + 0x400ull, 512ull, kTick1, last_chunk,
                                               last_tick));
    assert(VideoCore::TrySkipBindingWriteChunk(kChunkBase + 0xFF00ull, 0x100ull, kTick1,
                                               last_chunk, last_tick));

    // Cross-64KiB-boundary write must NOT skip.
    assert(!VideoCore::TrySkipBindingWriteChunk(kChunkBase + 0xFF80ull, 0x100ull, kTick1,
                                                last_chunk, last_tick));

    // New scheduler_tick on the same 64 KiB chunk must NOT skip on first touch, then skips again.
    assert(!VideoCore::TrySkipBindingWriteChunk(kChunkBase + 0x200ull, 128ull, kTick2, last_chunk,
                                                last_tick));
    assert(last_tick == kTick2);
    assert(VideoCore::TrySkipBindingWriteChunk(kChunkBase + 0x800ull, 128ull, kTick2, last_chunk,
                                               last_tick));

    // Different 64 KiB chunk on the same tick must NOT skip, and updates last_chunk.
    constexpr VAddr kNextChunkBase = kChunkBase + 0x10000ull;
    assert(!VideoCore::TrySkipBindingWriteChunk(kNextChunkBase + 0x40ull, 64ull, kTick2,
                                                last_chunk, last_tick));
    assert(last_chunk == (kNextChunkBase >> 16));
    assert(VideoCore::TrySkipBindingWriteChunk(kNextChunkBase + 0x900ull, 64ull, kTick2,
                                               last_chunk, last_tick));

    // Zero-size is a no-op skip; address past 40-bit space or overflow never falsely skips.
    assert(VideoCore::TrySkipBindingWriteChunk(kNextChunkBase, 0ull, kTick2, last_chunk, last_tick));
    assert(!VideoCore::TrySkipBindingWriteChunk(1ull << 40, 64ull, kTick2, last_chunk, last_tick));
    assert(!VideoCore::TrySkipBindingWriteChunk(~u64{0} - 15ull, 32ull, kTick2, last_chunk,
                                                last_tick));
}

void TestRasterFrameFastFlagsAndClosedPassDir() {
    ScopedEnvVar g_flags{"BB_RASTER_FRAME_FLAGS", "0"};
    ScopedEnvVar g_dir{"BB_TARGET_VIEW_DIR", "1"};

    Vulkan::RasterFrameFlagsInputs live_state{
        .v2_motion_wanted = true,
        .upscaler_enabled = true,
        .upscaler_raster_scaling = false,
        .upscaler_accumulating = true,
        .upscaler_in_ui_phase = false,
        .upscaler_is_scaled = true,
        .inf_taa_enabled = false,
        .inf_taa_active = false,
        .inf_taa_scene_jitter = false,
        .frame_capture_active = false,
        .draw_census_enabled = true,
        .camera_motion_enabled = true,
    };
    u32 sample_calls = 0;
    auto sampler = [&]() noexcept {
        ++sample_calls;
        return live_state;
    };

    Vulkan::RasterFrameFlagsTracker tracker{};
    // With BB_RASTER_FRAME_FLAGS=0, tracker stores 0.
    assert(tracker.Get(sampler) == 0u);
    assert(sample_calls == 0u);

    // Flipping BB_RASTER_FRAME_FLAGS=1 bumps bb_env_cache_epoch() -> next Get() refreshes lazily!
    ScopedEnvVar::Set("BB_RASTER_FRAME_FLAGS", "1");
    const u32 f1 = tracker.Get(sampler);
    assert(sample_calls == 1u);
    assert((f1 & Vulkan::kRasterFastSwitchOn) != 0u);
    assert((f1 & Vulkan::kRasterFastV2MotionWanted) != 0u);
    assert((f1 & Vulkan::kRasterFastUpscalerEnabled) != 0u);
    assert((f1 & Vulkan::kRasterFastUpscalerAccumulating) != 0u);
    assert((f1 & Vulkan::kRasterFastUpscalerInUiPhase) == 0u);
    assert((f1 & Vulkan::kRasterFastDrawCensusEnabled) != 0u);
    assert((f1 & Vulkan::kRasterFastFrameCaptureActive) == 0u);

    // Repeated reads within the same frame & env epoch do NOT re-sample underlying subsystems.
    assert(tracker.Get(sampler) == f1);
    assert(sample_calls == 1u);

    // Frame boundary / UI transition refresh picks up updated state immediately.
    live_state.upscaler_in_ui_phase = true;
    live_state.frame_capture_active = true;
    tracker.Refresh(sampler);
    const u32 f2 = tracker.Get(sampler);
    assert(sample_calls == 2u);
    assert((f2 & Vulkan::kRasterFastUpscalerInUiPhase) != 0u);
    assert((f2 & Vulkan::kRasterFastFrameCaptureActive) != 0u);

    // Turning BB_RASTER_FRAME_FLAGS back to 0 invalidates via bb_env_cache_epoch().
    ScopedEnvVar::Set("BB_RASTER_FRAME_FLAGS", "0");
    assert(tracker.Get(sampler) == 0u);

    // Single-target post-process & UI ClosedPassMemo validation against TargetViewDirectory:
    Vulkan::Wave5::TargetViewDirectory dir{};
    constexpr u64 kPostColorAddr = 0x240000000ull;
    constexpr u64 kUiDepthAddr = 0x244000000ull;
    const vk::Image cb_img_1 = FakeVkImage(0xA001ull);
    const vk::Image cb_img_2 = FakeVkImage(0xA002ull);
    const vk::Image db_img_1 = FakeVkImage(0xB001ull);

    dir.Publish(Vulkan::Wave5::TargetViewEntry{
        .guest_addr = kPostColorAddr,
        .guest_size = 1920ull * 1080ull * 4ull,
        .image = cb_img_1,
        .image_view = FakeVkView(0xC001ull),
        .format = vk::Format::eR8G8B8A8Unorm,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
    });
    dir.Publish(Vulkan::Wave5::TargetViewEntry{
        .guest_addr = kUiDepthAddr,
        .guest_size = 1920ull * 1080ull * 4ull,
        .image = db_img_1,
        .image_view = FakeVkView(0xD001ull),
        .format = vk::Format::eD32Sfloat,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = true,
        .has_stencil = false,
    });

    Vulkan::ClosedPassTargetDirStamp memo_stamp{};
    constexpr u64 kEntryStamp = 0x123456789ABCDEF0ull;

    // 1st validation seeds TargetViewDirectory generation baseline; 2nd validation (after an
    // unrelated TextureCache::RegistryGeneration() bump on other textures!) continues to hit!
    assert(Vulkan::ValidateSingleTargetDirGenerations(
        dir, kEntryStamp, kPostColorAddr, vk::Format::eR8G8B8A8Unorm, 1920, 1080, cb_img_1, 0, 0,
        1, true, kUiDepthAddr, vk::Format::eD32Sfloat, 1920, 1080, db_img_1, 0, 0, 1, memo_stamp));
    assert(memo_stamp.cb0_dir_gen != 0 && memo_stamp.db_dir_gen != 0);

    // Unrelated target published elsewhere in TargetViewDirectory bumps dir.Epoch(), while
    // kPostColorAddr and kUiDepthAddr keep their per-slot generation -> STILL HITS!
    dir.Publish(Vulkan::Wave5::TargetViewEntry{
        .guest_addr = 0x280000000ull,
        .guest_size = 512ull * 512ull * 4ull,
        .image = FakeVkImage(0xE999ull),
        .image_view = FakeVkView(0xF999ull),
        .format = vk::Format::eR8G8B8A8Unorm,
        .width = 512,
        .height = 512,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
    });
    assert(Vulkan::ValidateSingleTargetDirGenerations(
        dir, kEntryStamp, kPostColorAddr, vk::Format::eR8G8B8A8Unorm, 1920, 1080, cb_img_1, 0, 0,
        1, true, kUiDepthAddr, vk::Format::eD32Sfloat, 1920, 1080, db_img_1, 0, 0, 1, memo_stamp));

    // Re-publishing kPostColorAddr (even with same handle or new handle) advances its slot
    // generation -> ClosedPassMemo MUST reject stale memo_stamp!
    dir.Publish(Vulkan::Wave5::TargetViewEntry{
        .guest_addr = kPostColorAddr,
        .guest_size = 1920ull * 1080ull * 4ull,
        .image = cb_img_1,
        .image_view = FakeVkView(0xC002ull),
        .format = vk::Format::eR8G8B8A8Unorm,
        .width = 1920,
        .height = 1080,
        .num_samples = 1,
        .base_mip_level = 0,
        .base_array_layer = 0,
        .layer_count = 1,
        .is_depth = false,
        .has_stencil = false,
    });
    assert(!Vulkan::ValidateSingleTargetDirGenerations(
        dir, kEntryStamp, kPostColorAddr, vk::Format::eR8G8B8A8Unorm, 1920, 1080, cb_img_1, 0, 0,
        1, true, kUiDepthAddr, vk::Format::eD32Sfloat, 1920, 1080, db_img_1, 0, 0, 1, memo_stamp));

    // Invalidating or swapping image handle also rejects immediately.
    assert(!Vulkan::ValidateSingleTargetDirGenerations(
        dir, kEntryStamp + 1, kPostColorAddr, vk::Format::eR8G8B8A8Unorm, 1920, 1080, cb_img_2, 0,
        0, 1, false, 0, vk::Format::eUndefined, 0, 0, vk::Image{}, 0, 0, 1, memo_stamp));
    dir.InvalidateAddress(kPostColorAddr);
    assert(!Vulkan::ValidateSingleTargetDirGenerations(
        dir, kEntryStamp + 2, kPostColorAddr, vk::Format::eR8G8B8A8Unorm, 1920, 1080, cb_img_1, 0,
        0, 1, false, 0, vk::Format::eUndefined, 0, 0, vk::Image{}, 0, 0, 1, memo_stamp));
}

} // namespace

int main() {
    TestOptInDefaultsAndEpochSwitch();
    TestLayerChunkSnapshotFunctional();
    TestLayerChunkSnapshotMultithreadedStress();
    TestNoteBindingWriteTickFastSkip();
    TestRasterFrameFastFlagsAndClosedPassDir();
    std::printf("[PASS] wave7b-layer-snapshot-raster-flags-test: all checks passed.\n");
    return 0;
}
