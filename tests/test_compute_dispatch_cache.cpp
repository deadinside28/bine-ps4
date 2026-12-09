// SPDX-License-Identifier: MPL-2.0
// Standalone CPU unit tests for ComputeDispatchCache / DirectCompute:
// 1. Single-pass ExtractCopyShaderSummaryRaw bit-exact equivalence against 3-pass reference.
// 2. changed_ud_mask, partial inline scalar push updates, and SRT pointer / ChunkEpoch invalidation.
// 3. ComputeSpecWitness (UD/SRT format changes, paged-mask stability) and ComputeCodeEpochStamp.
// 4. Intra-series compute stream deduplication and tick / render-pass / IndirectGuard invalidation.
// 5. Mandatory barrier & is_written preservation across cache hits (CS1 write A -> CS2 read A).

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "render/compute_dispatch_cache.h"

namespace {

using namespace Vulkan::DirectCompute;

// Reference 3-pass implementation mirroring shader_hle.cpp BuildRanges / CopyShaderRanges.
CopyRangeList ReferenceBuildRanges(const std::vector<CopyControlWord>& ctl, bool destinations,
                                   u64 base, u64 stride, u64 gap) {
    CopyRangeList out;
    out.reserve(ctl.size());
    for (const auto& w : ctl) {
        const u64 begin = base + u64(destinations ? w.dst_idx : w.src_idx) * stride;
        const u64 end = begin + (u64(w.end) + 1ull) * stride;
        out.emplace_back(begin, end);
    }
    std::sort(out.begin(), out.end());
    std::size_t merged = 0;
    for (std::size_t i = 1; i < out.size(); ++i) {
        if (out[i].first <= out[merged].second + gap) {
            out[merged].second = std::max(out[merged].second, out[i].second);
        } else {
            out[++merged] = out[i];
        }
    }
    out.resize(out.empty() ? 0 : merged + 1);
    for (auto& r : out) {
        r.second -= r.first;
    }
    return out;
}

void TestCopySummarySinglePass() {
    CopySummaryScratch scratch{};
    CopyRangeList writes, src_ranges, dst_ranges;

    // 1a. Monotonically increasing control list (sort-free O(N) fast path).
    {
        std::vector<CopyControlWord> mono;
        for (u32 i = 0; i < 64; ++i) {
            // dst strides by 16 bytes; small gaps merge under 256 B, big jump every 16 entries.
            const u32 group_jump = (i / 16) * 8192u;
            mono.push_back(CopyControlWord{
                .dst_idx = group_jump + i * 20u,
                .src_idx = group_jump + i * 24u,
                .end = 15u, // 16 elements * 16 B = 256 B
            });
        }
        const u64 src_base = 0x100000000ull;
        const u64 dst_base = 0x200000000ull;
        const u64 stride = 16ull;
        const u64 dest_gap = 256ull;
        const u64 paged_gap = 64_KB;

        const bool ok = ExtractCopyShaderSummaryRaw(
            mono.data(), u32(mono.size()), src_base, stride, dst_base, stride, dest_gap, paged_gap,
            true, true, writes, src_ranges, dst_ranges, scratch);
        assert(ok);
        assert(scratch.last_src_monotonic);
        assert(scratch.last_dst_monotonic);

        const auto ref_writes = ReferenceBuildRanges(mono, true, dst_base, stride, dest_gap);
        const auto ref_src = ReferenceBuildRanges(mono, false, src_base, stride, paged_gap);
        const auto ref_dst = ReferenceBuildRanges(mono, true, dst_base, stride, paged_gap);
        assert(writes == ref_writes);
        assert(src_ranges == ref_src);
        assert(dst_ranges == ref_dst);
    }

    // 1b. Shuffled, overlapping, and gap-merged control list.
    {
        const std::vector<CopyControlWord> shuffled = {
            {.dst_idx = 5000, .src_idx = 9000, .end = 31},
            {.dst_idx = 10, .src_idx = 400, .end = 15},
            {.dst_idx = 18, .src_idx = 410, .end = 63},   // overlaps previous
            {.dst_idx = 95, .src_idx = 20000, .end = 7},  // merges under dest_gap=256 (13*16=208 <= 256)
            {.dst_idx = 5020, .src_idx = 8990, .end = 10},
            {.dst_idx = 100000, .src_idx = 50, .end = 127},
            {.dst_idx = 100200, .src_idx = 100, .end = 3},
            {.dst_idx = 1200, .src_idx = 9100, .end = 255},
        };
        const u64 src_base = 0x300000000ull;
        const u64 dst_base = 0x400000000ull;
        const u64 stride = 16ull;
        const u64 dest_gap = 256ull;
        const u64 paged_gap = 64_KB;

        const bool ok = ExtractCopyShaderSummaryRaw(
            shuffled.data(), u32(shuffled.size()), src_base, stride, dst_base, stride, dest_gap,
            paged_gap, true, true, writes, src_ranges, dst_ranges, scratch);
        assert(ok);
        assert(!scratch.last_src_monotonic);
        assert(!scratch.last_dst_monotonic);

        const auto ref_writes = ReferenceBuildRanges(shuffled, true, dst_base, stride, dest_gap);
        const auto ref_src = ReferenceBuildRanges(shuffled, false, src_base, stride, paged_gap);
        const auto ref_dst = ReferenceBuildRanges(shuffled, true, dst_base, stride, paged_gap);
        assert(writes == ref_writes);
        assert(src_ranges == ref_src);
        assert(dst_ranges == ref_dst);
    }

    std::printf("PASS: TestCopySummarySinglePass\n");
}

void TestDirtyMaskScalarPushAndSrtInvalidation() {
    ComputeDispatchCache cache;
    const void* const fake_pipe = reinterpret_cast<const void*>(0x12340000ull);

    std::array<u32, 16> ud{};
    // Slots 0..1: SRT root pointer; Slots 2..5: direct V#; Slot 6: inline scalar frame counter.
    alignas(64) std::array<u32, 16> srt_table{};
    const VAddr srt_addr = reinterpret_cast<VAddr>(srt_table.data());
    ud[0] = static_cast<u32>(srt_addr & 0xFFFFFFFFull);
    ud[1] = static_cast<u32>((srt_addr >> 32) & 0xFFFFull);
    ud[2] = 0xAAAA0000u;
    ud[3] = 0x00000001u;
    ud[4] = 0x00001000u;
    ud[5] = 0x00000000u;
    ud[6] = 42u; // inline scalar push constant

    const u16 desc_mask = 0x003Fu;   // slots 0..5
    const u16 scalar_mask = 0x0040u; // slot 6

    std::array<std::atomic<u32>, 16> fake_epochs{};
    for (auto& e : fake_epochs) {
        e.store(1u, std::memory_order_relaxed);
    }
    const VAddr srt_guest_addr = 0x00020000ull; // chunk 2
    const auto initial_stamp =
        ComputeCodeEpochStamp(srt_guest_addr, 64, fake_epochs.data(), fake_epochs.size(), 16);
    assert(initial_stamp.valid);

    const u16 first_changed = cache.DirtyTracker().SyncAndGetChangedMask(ud);
    assert(first_changed == 0xFFFFu);

    const u64 rel_hash = ComputeDispatchCache::HashMaskedUserData(ud, desc_mask);
    auto& entry = cache.Allocate(fake_pipe, rel_hash, desc_mask);
    entry.descriptor_ud_mask = desc_mask;
    entry.scalar_ud_mask = scalar_mask;
    entry.has_flat_ssbo = false;
    entry.buffer_binding_gen = 7;
    entry.texture_registry_gen = 3;
    entry.texture_sampler_epoch = 1;
    entry.srt_root_count = 1;
    entry.srt_roots[0] = CachedSrtRootStamp{srt_guest_addr, 64, initial_stamp.stamp};
    entry.push_size = 64;
    entry.scalar_ud_byte_offset[6] = 16; // byte offset 16 inside push_bytes
    std::memcpy(entry.push_bytes.data() + 16, &ud[6], sizeof(u32));
    entry.set0_hash = 0xCAFEBABE12345678ull;
    entry.valid = true;

    // 2a. Change ONLY scalar slot 6 -> cache HIT, set0_hash preserved, only bytes [16..20) updated.
    ud[6] = 99u;
    const u16 changed_scalar = cache.DirtyTracker().SyncAndGetChangedMask(ud);
    assert(changed_scalar == (1u << 6));
    auto* hit = cache.Lookup(fake_pipe, ud, 7, 3, 1);
    assert(hit == &entry);
    ComputeDispatchCache::ApplyScalarPushUpdates(*hit, ud, changed_scalar);
    u32 pushed_val = 0;
    std::memcpy(&pushed_val, hit->push_bytes.data() + 16, sizeof(u32));
    assert(pushed_val == 99u);
    assert(hit->set0_hash == 0xCAFEBABE12345678ull);

    // 2b. Bump ChunkEpoch for SRT root chunk -> stamp check detects stale SRT root.
    fake_epochs[2].fetch_add(1u, std::memory_order_acq_rel);
    const auto after_bump =
        ComputeCodeEpochStamp(srt_guest_addr, 64, fake_epochs.data(), fake_epochs.size(), 16);
    assert(after_bump.valid);
    assert(after_bump.stamp != hit->srt_roots[0].epoch_stamp);

    // 2c. Change SRT table pointer (slot 0) -> cache MISS (0 stale hits).
    ud[0] ^= 0x100u;
    const u16 changed_srt = cache.DirtyTracker().SyncAndGetChangedMask(ud);
    assert(changed_srt == (1u << 0));
    assert(cache.Lookup(fake_pipe, ud, 7, 3, 1) == nullptr);

    std::printf("PASS: TestDirtyMaskScalarPushAndSrtInvalidation\n");
}

bool TestAlwaysMapped(VAddr, u64) {
    return true;
}

bool TestPagedClassifier(const std::array<u32, 4>& sharp_dwords, u64) {
    // Classify buffer as paged iff size (word 2) >= 64 MiB.
    return sharp_dwords[2] >= (64u << 20);
}

void TestComputeSpecWitnessAndCodeEpoch() {
    alignas(64) std::array<u32, 16> srt_table{};
    const VAddr srt_addr = reinterpret_cast<VAddr>(srt_table.data());

    std::array<u32, 16> ud{};
    ud[0] = static_cast<u32>(srt_addr & 0xFFFFFFFFull);
    ud[1] = static_cast<u32>((srt_addr >> 32) & 0xFFFFull);
    // Direct formatted V# at slots 2..5 (format in word 3 = ud[5]).
    ud[2] = 0x10000000u;
    ud[3] = 0x00000000u;
    ud[4] = 128u << 20; // >= 64 MiB => paged
    ud[5] = 0x00080000u;
    // T# format word inside SRT table at dword offset 3.
    srt_table[3] = 0x00112233u;

    ComputeSpecWitnessDesc desc{};
    assert(desc.AddDirectWord(5, 0x00FF0000u));
    assert(desc.AddTableWord(0, 3, 0xFFFFFFFFu));
    desc.paged_count = 1;
    desc.paged_buffers[0] = PagedWitnessBuffer{
        .table_mask = 0,
        .ud_slot = {2, 3, 4, 5},
        .table_dword_offset = {},
        .immediate = {},
        .immediate_mask = 0,
    };
    desc.supported = true;

    u64 h0 = 0;
    assert(EvaluateComputeSpecWitness(desc, ud, 0xfefebf9full, true, h0, &TestAlwaysMapped,
                                      &TestPagedClassifier));

    // Changing only base_address (ud[2]) while keeping paged status identical preserves witness hash!
    ud[2] = 0x20000000u;
    u64 h_same_paged = 0;
    assert(EvaluateComputeSpecWitness(desc, ud, 0xfefebf9full, true, h_same_paged,
                                      &TestAlwaysMapped, &TestPagedClassifier));
    assert(h_same_paged == h0);

    // Changing direct V# format bits (ud[5]) MUST change witness hash!
    ud[5] = 0x00090000u;
    u64 h_fmt_ud = 0;
    assert(EvaluateComputeSpecWitness(desc, ud, 0xfefebf9full, true, h_fmt_ud, &TestAlwaysMapped,
                                      &TestPagedClassifier));
    assert(h_fmt_ud != h0);
    ud[5] = 0x00080000u;

    // Changing T# format word inside SRT table MUST change witness hash!
    srt_table[3] = 0x00445566u;
    u64 h_fmt_srt = 0;
    assert(EvaluateComputeSpecWitness(desc, ud, 0xfefebf9full, true, h_fmt_srt, &TestAlwaysMapped,
                                      &TestPagedClassifier));
    assert(h_fmt_srt != h0);
    srt_table[3] = 0x00112233u;

    // Changing buffer size so IsPagedBuffer flips MUST change witness hash!
    ud[4] = 4096u; // < 64 MiB => not paged
    u64 h_unpaged = 0;
    assert(EvaluateComputeSpecWitness(desc, ud, 0xfefebf9full, true, h_unpaged, &TestAlwaysMapped,
                                      &TestPagedClassifier));
    assert(h_unpaged != h0);

    // Code ChunkEpoch stamp invalidation.
    std::array<std::atomic<u32>, 32> code_epochs{};
    for (auto& e : code_epochs) {
        e.store(5u, std::memory_order_relaxed);
    }
    const VAddr pgm_addr = 0x0004F800ull; // spans chunk 4 and chunk 5
    const u64 code_bytes = 4096ull;
    const auto s0 = ComputeCodeEpochStamp(pgm_addr, code_bytes, code_epochs.data(),
                                          code_epochs.size(), 16);
    assert(s0.valid && s0.stamp == 10u);

    // Unrelated chunk 9 bump does not invalidate code stamp.
    code_epochs[9].fetch_add(1u, std::memory_order_acq_rel);
    const auto s1 = ComputeCodeEpochStamp(pgm_addr, code_bytes, code_epochs.data(),
                                          code_epochs.size(), 16);
    assert(s1.valid && s1.stamp == s0.stamp);

    // Covered chunk 5 bump invalidates code stamp.
    code_epochs[5].fetch_add(1u, std::memory_order_acq_rel);
    const auto s2 = ComputeCodeEpochStamp(pgm_addr, code_bytes, code_epochs.data(),
                                          code_epochs.size(), 16);
    assert(s2.valid && s2.stamp != s0.stamp);

    std::printf("PASS: TestComputeSpecWitnessAndCodeEpoch\n");
}

void TestStreamDeduplicationAndInvalidation() {
    ComputeDispatchCache cache;
    const u64 pipe_a = 0x1001ull;
    const u64 layout_a = 0x2001ull;
    const u64 set0_a = 0xAAAA1111ull;
    const u64 set0_b = 0xBBBB2222ull;

    // First dispatch in tick 10, pass 3, cmd_epoch 1, record_serial 100 -> must bind & push.
    auto p1 = cache.PlanStreamRecord(10, 3, 1, 100, pipe_a, layout_a, set0_a);
    assert(p1.need_bind_pipeline && p1.need_push_descriptors);
    cache.NoteRecordSerial(101);

    // Immediate consecutive dispatch (record_serial 101) with same pipeline & set0 -> skip both!
    auto p2 = cache.PlanStreamRecord(10, 3, 1, 101, pipe_a, layout_a, set0_a);
    assert(!p2.need_bind_pipeline && !p2.need_push_descriptors);
    cache.NoteRecordSerial(102);

    // Next consecutive dispatch (record_serial 102) with different set0 -> skip bindPipeline, push set0!
    auto p3 = cache.PlanStreamRecord(10, 3, 1, 102, pipe_a, layout_a, set0_b);
    assert(!p3.need_bind_pipeline && p3.need_push_descriptors);
    cache.NoteRecordSerial(103);

    // Intervening command (e.g. detiler or GameVkDirect FlushPendingGameVkSpans) bumped
    // record_serial from 103 to 104 -> MUST re-bind pipeline and push descriptors!
    auto p_intervening = cache.PlanStreamRecord(10, 3, 1, 104, pipe_a, layout_a, set0_b);
    assert(p_intervening.need_bind_pipeline && p_intervening.need_push_descriptors);
    cache.NoteRecordSerial(105);

    // Command buffer epoch change (e.g. MaybeSplit) -> MUST re-bind both!
    auto p_cmd_epoch = cache.PlanStreamRecord(10, 3, 2, 105, pipe_a, layout_a, set0_b);
    assert(p_cmd_epoch.need_bind_pipeline && p_cmd_epoch.need_push_descriptors);
    cache.NoteRecordSerial(106);

    // Tick change (10 -> 11) -> must re-bind both!
    auto p4 = cache.PlanStreamRecord(11, 3, 2, 106, pipe_a, layout_a, set0_b);
    assert(p4.need_bind_pipeline && p4.need_push_descriptors);
    cache.NoteRecordSerial(107);

    // IndirectGuard invalidation -> must re-bind both even on consecutive record_serial!
    cache.InvalidateStreamState();
    auto p5 = cache.PlanStreamRecord(11, 3, 2, 107, pipe_a, layout_a, set0_b);
    assert(p5.need_bind_pipeline && p5.need_push_descriptors);
    cache.NoteRecordSerial(108);

    // KickRecording batching every kKickBatchSize (=8) dispatches.
    cache.ResetKickBatch();
    u32 kicks = 0;
    for (u32 i = 0; i < 24; ++i) {
        if (cache.ShouldKickRecording()) {
            ++kicks;
        }
    }
    assert(kicks == 3u);

    std::printf("PASS: TestStreamDeduplicationAndInvalidation\n");
}

// Minimal hazard tracker modeling Runtime::IsBufferAccessed / AccessBuffer / FlushBarriers.
struct MockHazardRuntime {
    std::unordered_map<const void*, bool> dirty_writes;
    u32 flushes = 0;

    bool IsBufferAccessed(const void* buf, bool is_written) const {
        const auto it = dirty_writes.find(buf);
        if (it == dirty_writes.end()) {
            return false;
        }
        // RAW (prev write -> read) or WAW (prev write -> write) requires a barrier.
        return it->second || is_written;
    }

    void AccessBuffer(const void* buf, bool is_written) {
        dirty_writes[buf] = dirty_writes[buf] || is_written;
    }

    void FlushBarriers() {
        dirty_writes.clear();
        ++flushes;
    }
};

void TestBarrierPreservationOnCacheHit() {
    ComputeDispatchCache cache;
    MockHazardRuntime rt;

    const void* const cs1_pipe = reinterpret_cast<const void*>(0x5001ull);
    const void* const cs2_pipe = reinterpret_cast<const void*>(0x5002ull);
    const void* const buf_a = reinterpret_cast<const void*>(0x9000ull);

    std::array<u32, 16> ud_cs1{};
    ud_cs1[0] = 0x1111u;
    std::array<u32, 16> ud_cs2{};
    ud_cs2[0] = 0x2222u;

    // Populate CS1 (writes Buffer A) and CS2 (reads Buffer A).
    {
        auto& e1 = cache.Allocate(cs1_pipe, ComputeDispatchCache::HashMaskedUserData(ud_cs1, 0xFFFFu));
        e1.buffer_binding_gen = 1;
        e1.bound_buffer_count = 1;
        e1.bound_buffers[0] = CachedBufferMeta{buf_a, 0x100000ull, 0, 0, 4096, true, true, false};
        e1.valid = true;

        auto& e2 = cache.Allocate(cs2_pipe, ComputeDispatchCache::HashMaskedUserData(ud_cs2, 0xFFFFu));
        e2.buffer_binding_gen = 1;
        e2.bound_buffer_count = 1;
        e2.bound_buffers[0] = CachedBufferMeta{buf_a, 0x100000ull, 0, 0, 4096, false, true, false};
        e2.valid = true;
    }

    auto run_cached_dispatch = [&](const void* pipe, const std::array<u32, 16>& ud) -> bool {
        auto* hit = cache.Lookup(pipe, ud, 1, 0, 0);
        assert(hit != nullptr);
        bool needs_barrier = false;
        for (u32 i = 0; i < hit->bound_buffer_count; ++i) {
            const auto& b = hit->bound_buffers[i];
            needs_barrier |= rt.IsBufferAccessed(b.buffer_ptr, b.is_written);
        }
        if (needs_barrier) {
            rt.FlushBarriers();
        }
        for (u32 i = 0; i < hit->bound_buffer_count; ++i) {
            const auto& b = hit->bound_buffers[i];
            rt.AccessBuffer(b.buffer_ptr, b.is_written);
        }
        return needs_barrier;
    };

    // CS1 (hit): writes Buffer A (no prior write -> no barrier needed).
    assert(!run_cached_dispatch(cs1_pipe, ud_cs1));
    assert(rt.flushes == 0u);

    // CS2 (hit): reads Buffer A -> MUST detect RAW hazard and flush barrier!
    assert(run_cached_dispatch(cs2_pipe, ud_cs2));
    assert(rt.flushes == 1u);

    // CS1 (hit) again: writes Buffer A -> WAR/WAW hazard tracked cleanly.
    (void)run_cached_dispatch(cs1_pipe, ud_cs1);
    assert(run_cached_dispatch(cs2_pipe, ud_cs2));
    assert(rt.flushes >= 2u);

    std::printf("PASS: TestBarrierPreservationOnCacheHit\n");
}

void TestPartialMaskSpreadAcrossSets() {
    ComputeDispatchCache cache;
    const void* const pipe = reinterpret_cast<const void*>(0x6000ull);
    constexpr u16 kPartialMask = 0x0003u;
    constexpr u32 kVariants = 12; // > kWays (4), would thrash a single 4-way home set

    for (u32 i = 0; i < kVariants; ++i) {
        std::array<u32, 16> ud{};
        ud[0] = 0xA000u + i;
        ud[1] = 0xB000u + (i * 17u);
        ud[2] = i * 3u; // scalar slot, ignored by kPartialMask
        const u64 rel_hash = ComputeDispatchCache::HashMaskedUserData(ud, kPartialMask);
        auto& e = cache.Allocate(pipe, rel_hash, kPartialMask);
        e.descriptor_ud_mask = kPartialMask;
        e.buffer_binding_gen = 1;
        e.push_bytes[0] = static_cast<u8>(i + 1u);
        e.valid = true;
    }

    for (u32 i = 0; i < kVariants; ++i) {
        std::array<u32, 16> ud{};
        ud[0] = 0xA000u + i;
        ud[1] = 0xB000u + (i * 17u);
        ud[2] = 0xDEAD0000u + i; // different scalar slot must still hit
        auto* hit = cache.Lookup(pipe, ud, 1, 0, 0);
        assert(hit != nullptr);
        assert(hit->push_bytes[0] == static_cast<u8>(i + 1u));
    }

    std::printf("PASS: TestPartialMaskSpreadAcrossSets\n");
}

void TestExpandedCapacityAndConstantTableHash() {
    assert(ComputeFastpathEnabled());
    // 1024-slot cache (256 sets x 4 ways): 300 distinct partial-mask entries for one pipeline
    // should fit with high retention (>250 hits) instead of thrashing a 128-slot cache.
    auto cache = std::make_unique<ComputeDispatchCache>();
    const void* const pipe = reinterpret_cast<const void*>(0x8800ull);
    constexpr u16 kMask = 0x0003u;
    for (u32 i = 0; i < 300; ++i) {
        std::array<u32, 16> ud{};
        ud[0] = 0x1000u + i;
        ud[1] = 0x2000u + i * 7u;
        const u64 rel = ComputeDispatchCache::HashMaskedUserData(ud, kMask);
        auto& e = cache->Allocate(pipe, rel, kMask);
        e.descriptor_ud_mask = kMask;
        e.buffer_binding_gen = 1;
        e.constant_table_count = 1;
        e.constant_tables[0] = CachedConstantTableRef{
            .buffer_info_index = 0,
            .srt_root_index = 0,
            .bytes = 128,
            .offset = u64(i) * 256ull,
            .stream_lap = 1,
            .content_hash = 0xCAFE0000ull + i,
        };
        e.buffer_info_count = 1;
        e.buffer_infos[0] = CachedBufferInfo{0x1111ull, u64(i) * 256ull, 128};
        e.write_count = 1;
        e.writes[0] = CachedWriteDesc{1000, 0, 1, 7, 0, 0, 1};
        e.set0_hash = ComputeDispatchCache::HashSet0Descriptors(
            0x9999ull, std::span<const CachedWriteDesc>{e.writes.data(), 1},
            std::span<const CachedBufferInfo>{e.buffer_infos.data(), 1},
            std::span<const CachedImageInfo>{});
        e.valid = true;
    }
    u32 hits = 0;
    for (u32 i = 0; i < 300; ++i) {
        std::array<u32, 16> ud{};
        ud[0] = 0x1000u + i;
        ud[1] = 0x2000u + i * 7u;
        auto* hit = cache->Lookup(pipe, ud, 1, 1, 1);
        if (hit != nullptr && hit->constant_table_count == 1 && hit->writes[0].is_const_table == 1) {
            ++hits;
        }
    }
    assert(hits >= 250);
    // Adaptive miss filter: 64 consecutive misses trigger bypass except every 256th probe,
    // and NoteCacheHit resets the streak back to 0.
    const void* const miss_pipe = reinterpret_cast<const void*>(0x9900ull);
    for (u32 i = 0; i < 64; ++i) {
        assert(!cache->ShouldBypassCache(miss_pipe));
        cache->NoteCacheMiss(miss_pipe);
    }
    u32 bypassed = 0;
    for (u32 i = 0; i < 256; ++i) {
        if (cache->ShouldBypassCache(miss_pipe)) {
            ++bypassed;
        }
    }
    assert(bypassed == 255);
    cache->NoteCacheHit(miss_pipe);
    assert(!cache->ShouldBypassCache(miss_pipe));
    std::printf("PASS: TestExpandedCapacityAndConstantTableHash (%u/300 hits, bypass=%u/256)\n",
                hits, bypassed);
}

} // namespace

int main() {
    setenv("BB_DIRECT_COMPUTE", "1", 1);
    setenv("BB_DIRECT_COMPUTE_FAST", "1", 1);
    setenv("BB_DIRECT_COMPUTE_V2_CACHE", "1", 1);
    setenv("BB_COMPUTE_MEMO_ALL", "1", 1);
    setenv("BB_COPY_RANGES_SINGLE_PASS", "1", 1);
    TestCopySummarySinglePass();
    TestDirtyMaskScalarPushAndSrtInvalidation();
    TestComputeSpecWitnessAndCodeEpoch();
    TestStreamDeduplicationAndInvalidation();
    TestBarrierPreservationOnCacheHit();
    TestPartialMaskSpreadAcrossSets();
    TestExpandedCapacityAndConstantTableHash();
    {
        // Regression test (B.6.2): interleaved A -> B -> A where global DirtyTracker sees
        // changed_ud_mask == 0 on A's second dispatch after B happened to share the last UD word!
        ComputeDispatchCache cache;
        const void* const pipe_a = reinterpret_cast<const void*>(0x7100ull);
        std::array<u32, 16> ud_a1{};
        ud_a1[0] = 0x100u; // descriptor slot
        ud_a1[2] = 0xAAAA1111u; // scalar push slot
        const u64 h_a = ComputeDispatchCache::HashMaskedUserData(ud_a1, 0x0001u);
        auto& entry_a = cache.Allocate(pipe_a, h_a, 0x0001u);
        entry_a.descriptor_ud_mask = 0x0001u;
        entry_a.scalar_ud_mask = 0x0004u;
        entry_a.scalar_ud_byte_offset[2] = 0u;
        entry_a.push_size = 16u;
        entry_a.buffer_binding_gen = 1u;
        entry_a.valid = true;
        ComputeDispatchCache::ApplyScalarPushUpdates(entry_a, ud_a1, 0xFFFFu);
        u32 read_back = 0;
        std::memcpy(&read_back, entry_a.push_bytes.data(), sizeof(u32));
        assert(read_back == 0xAAAA1111u);

        // Now dispatch A again with a NEW scalar ud[2] = 0xBBBB2222u, but suppose an interleaved
        // dispatch B already updated DirtyTracker::prev_ud[2] to 0xBBBB2222u so changed_ud_mask==0!
        std::array<u32, 16> ud_a2 = ud_a1;
        ud_a2[2] = 0xBBBB2222u;
        ComputeDispatchCache::ApplyScalarPushUpdates(entry_a, ud_a2, 0x0000u);
        std::memcpy(&read_back, entry_a.push_bytes.data(), sizeof(u32));
        assert(read_back == 0xBBBB2222u);
        std::puts("PASS: TestInterleavedScalarPushUpdatesWithZeroChangedMask");
    }
    std::printf("ALL compute_dispatch_cache tests passed!\n");
    return 0;
}
