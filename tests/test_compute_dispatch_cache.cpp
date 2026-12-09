// SPDX-License-Identifier: MPL-2.0
// Standalone CPU unit tests for ComputeDispatchCache / DirectCompute:
// 1. Single-pass ExtractCopyShaderSummaryRaw bit-exact equivalence against 3-pass reference.
// 2. changed_ud_mask, partial inline scalar push updates, and SRT pointer / ChunkEpoch invalidation.
// 3. ComputeSpecWitness (UD/SRT format changes, paged-mask stability) and ComputeCodeEpochStamp.
// 4. Intra-series compute stream deduplication and tick / render-pass / IndirectGuard invalidation.
// 5. Mandatory barrier & is_written preservation across cache hits (CS1 write A -> CS2 read A).
// 6. BB_COMPUTE_FAST_BIND pipeline-level ComputeBindingPlan bit-exact parity vs slow reference.
// 7. ComputeBufferMemo epoch invalidation and strict RO -> RW write-tracking / barrier soundness.
// 8. RepeatComputeProgramMemo invalidation and >8 V# ComputeSpecWitness coverage.
// 9. ComputeFastBindScratch prefix-only reset, interval coalescing, and set0_hash==0 bind dedup.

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

static u32 g_mapped_check_calls = 0;
bool TestCountingMapped(VAddr addr, u64 size) {
    ++g_mapped_check_calls;
    return addr != 0 && size != 0;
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

// ---------------------------------------------------------------------------
// Step 2 (BB_COMPUTE_FAST_BIND) Unit Tests
// ---------------------------------------------------------------------------

struct DecodedMockVsharp {
    VAddr base_addr = 0;
    u64 size = 0;
};

// Matches fast 16-byte GCN V# base & size decoding in v2_bind_compute.cpp / raster_dispatch.cpp.
DecodedMockVsharp DecodeMockVsharp(const std::array<u32, 4>& d) {
    const VAddr base = VAddr(d[0]) | (VAddr(d[1] & 0x3FFFu) << 32);
    const u32 stride = (d[1] >> 16) & 0x3FFFu;
    const u32 num_records = d[2];
    const u64 sz = (stride == 0) ? u64(num_records) : u64(stride) * u64(num_records);
    return {base, sz};
}

std::array<u32, 4> EncodeMockVsharp(VAddr base, u32 stride, u32 num_records, u32 word3 = 0) {
    return {
        static_cast<u32>(base & 0xFFFFFFFFull),
        static_cast<u32>(((base >> 32) & 0x3FFFull) | ((u64(stride) & 0x3FFFull) << 16)),
        num_records,
        word3,
    };
}

struct MockArenaBuffer {
    VAddr arena_base = 0;
    u64 arena_size = 0;
    u64 vk_handle = 0;
    u64 bda_base = 0;
    bool is_in_place = true;
    bool demoted_mirror = false;
    u32 obtain_calls = 0;
    u32 writable_setup_calls = 0;
};

struct DispatchBindSnapshot {
    std::vector<CachedWriteDesc> writes;
    std::vector<CachedBufferInfo> buffer_infos;
    std::array<u8, 32> buf_offsets{};
    std::array<u32, 16> ud_regs{};
    bool needs_barrier = false;
};

void TestComputeBindingPlanParityFastVsSlow() {
    assert(ComputeFastBindEnabled());

    // Simulate a 13-descriptor V2 compute pipeline matching the open-world profile:
    // - Flat user-data SSBO at binding 0
    // - 1 stage constant table at binding 100 (root SGPR 0, 128 B)
    // - 1 inline constant table descriptor at binding 101 (root SGPR 0, 64 B)
    // - 1 GDS buffer at binding 2
    // - 1 BDA page-table buffer at binding 3
    // - 8 V# storage buffers across bindings 4..11:
    //     * binding 4: DirectUdContig4 (ud[2..5], RO, offset_index=0)
    //     * binding 5: DirectUdContig4 (ud[6..9], RW base, offset_index=1)
    //     * binding 6: DirectUdMix4 (ud[10..11] + immediate stride/size/word3, RO, offset_index=2)
    //     * binding 7: DirectUdMix4 (ud[12..13] + immediate size, Store writable, offset_index=3)
    //     * binding 8: OneLevelSrtContig4 (SRT root ud[0..1], byte offset 0, RO, offset_index=4)
    //     * binding 9: OneLevelSrtContig4 (SRT root ud[0..1], byte offset 16, RW, offset_index=5)
    //     * binding 10: OneLevelSrtContig4 (SRT root ud[0..1], byte offset 32, Formatted, offset_index=6)
    //     * binding 11: OneLevelSrtMix4 (SRT root ud[0..1] base + immediate size, RO, offset_index=7)
    // Plus ud[14], ud[15] scalar user-data words.
    const void* const pipe_key = reinterpret_cast<const void*>(0xABCD1300ull);
    const std::array<ComputePlanInputTable, 1> stage_tables{{
        ComputePlanInputTable{.root = 0, .bytes = 128},
    }};
    std::array<u32, 16> root_max_bytes{};
    root_max_bytes[0] = 128;

    constexpr u32 N = ComputePlanInputDesc::kFlatNone;
    std::array<ComputePlanInputDesc, 11> descs{};

    // Inline constant table (binding 101, root 0, 64 B)
    descs[0] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::Constants,
        .binding = 101,
        .dwords = 16,
    };
    descs[0].source[0] = 0;

    // GDS buffer (binding 2)
    descs[1] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::GdsBuffer,
        .binding = 2,
    };

    // BDA page table (binding 3, writes = true)
    descs[2] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::BdaPageTable,
        .binding = 3,
        .has_bda_usage = true,
        .bda_writes = true,
    };

    // Binding 4: DirectUdContig4 RO (ud[2..5], offset_index = 0)
    descs[3] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 4,
        .offset_index = 0,
        .dwords = 4,
        .source = {2, 3, 4, 5, N, N, N, N},
    };

    // Binding 5: DirectUdContig4 RW (ud[6..9], offset_index = 1)
    descs[4] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 5,
        .offset_index = 1,
        .dwords = 4,
        .is_written_base = true,
        .source = {6, 7, 8, 9, N, N, N, N},
    };

    // Binding 6: DirectUdMix4 RO (ud[10..11] + immediate size=2048, offset_index = 2)
    descs[5] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 6,
        .offset_index = 2,
        .dwords = 4,
        .source = {10, 11, N, N, N, N, N, N},
        .immediate = {0, 0, 2048, 0, 0, 0, 0, 0},
    };

    // Binding 7: DirectUdMix4 Store-writable (ud[12..13] + immediate size=1024, offset_index = 3)
    descs[6] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 7,
        .offset_index = 3,
        .dwords = 4,
        .is_store = true,
        .source = {12, 13, N, N, N, N, N, N},
        .immediate = {0, 0, 1024, 0, 0, 0, 0, 0},
    };

    // Binding 8: OneLevelSrtContig4 RO (root 0, table bytes 0..16, offset_index = 4)
    descs[7] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 8,
        .offset_index = 4,
        .dwords = 4,
        .table_mask = 0x0Fu,
        .source = {0, 0, 0, 0, N, N, N, N},
        .table_offset = {0, 4, 8, 12, 0, 0, 0, 0},
    };

    // Binding 9: OneLevelSrtContig4 RW (root 0, table bytes 16..32, offset_index = 5)
    descs[8] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 9,
        .offset_index = 5,
        .dwords = 4,
        .table_mask = 0x0Fu,
        .is_written_base = true,
        .source = {0, 0, 0, 0, N, N, N, N},
        .table_offset = {16, 20, 24, 28, 0, 0, 0, 0},
    };

    // Binding 10: OneLevelSrtContig4 Formatted (root 0, table bytes 32..48, offset_index = 6)
    descs[9] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 10,
        .offset_index = 6,
        .dwords = 4,
        .table_mask = 0x0Fu,
        .is_formatted = true,
        .source = {0, 0, 0, 0, N, N, N, N},
        .table_offset = {32, 36, 40, 44, 0, 0, 0, 0},
    };

    // Binding 11: OneLevelSrtMix4 RO (root 0 bytes 48..56 + immediate size=4096, offset_index = 7)
    descs[10] = ComputePlanInputDesc{
        .kind = ComputePlanDescKind::StorageBuffer,
        .binding = 11,
        .offset_index = 7,
        .dwords = 4,
        .table_mask = 0x03u,
        .source = {0, 0, N, N, N, N, N, N},
        .immediate = {0, 0, 4096, 0, 0, 0, 0, 0},
        .table_offset = {48, 52, 0, 0, 0, 0, 0, 0},
    };

    ComputeBindingPlan built_plan{};
    const bool plan_ok = BuildComputeBindingPlan(
        pipe_key, /*has_flat_ssbo=*/true, /*flat_ssbo_binding=*/0, /*packs_ud=*/true,
        /*ud_mask=*/0xC000u, /*stage_uses_dma=*/false, /*constant_table_binding_base=*/100,
        stage_tables, root_max_bytes, descs, built_plan);
    assert(plan_ok && built_plan.supported);
    assert(built_plan.slot_count == 13u);
    assert(built_plan.srt_root_count == 1u);
    assert(built_plan.packed_ud_count == 2u);
    assert(built_plan.slots[5].sharp_source == ComputeSharpSourceKind::DirectUdContig4);
    assert(built_plan.slots[7].sharp_source == ComputeSharpSourceKind::DirectUdMix4);
    assert(built_plan.slots[9].sharp_source == ComputeSharpSourceKind::OneLevelSrtContig4);
    assert(built_plan.slots[12].sharp_source == ComputeSharpSourceKind::OneLevelSrtMix4);

    ComputeDispatchCache cache;
    const auto& cached_plan = cache.StoreBindingPlan(built_plan, /*pipeline_cache_epoch=*/3);
    assert(cache.FindBindingPlan(pipe_key, 3) == &cached_plan);
    assert(cache.FindBindingPlan(pipe_key, 4) == nullptr);

    // Backing guest buffer arenas (unaligned sub-allocations exercise StorageMinAlignment=16 & buf_offsets).
    std::array<MockArenaBuffer, 4> arenas{{
        {0x100000000ull, 16u << 20, 0xB0F0ull, 0x800000000ull, true, true, 0, 0},
        {0x200000000ull, 16u << 20, 0xB0F1ull, 0x810000000ull, true, true, 0, 0},
        {0x300000000ull, 16u << 20, 0xB0F2ull, 0x820000000ull, true, true, 0, 0},
        {0x400000000ull, 16u << 20, 0xB0F3ull, 0x830000000ull, true, true, 0, 0},
    }};
    constexpr u64 kAlign = 16ull;
    constexpr u64 kNullVkBuf = 0xDEAD0000ull;
    constexpr u64 kStreamVkBuf = 0x57EA0000ull;
    constexpr u64 kGdsVkBuf = 0x6D500000ull;
    constexpr u64 kBdaPtVkBuf = 0xBDA00000ull;

    auto resolve_arena = [&](VAddr addr) -> MockArenaBuffer* {
        for (auto& a : arenas) {
            if (addr >= a.arena_base && addr < a.arena_base + a.arena_size) {
                return &a;
            }
        }
        return nullptr;
    };

    ComputeBufferMemoPredicates memo_preds{
        .user = nullptr,
        .stamp_holds = [](void*, u64, VAddr, u64) noexcept { return true; },
        .is_gpu_modified = [](void*, VAddr, u64) noexcept { return false; },
        .is_mirrored = [](void*, VAddr, u64) noexcept { return false; },
        .has_mirror_gpu_modified = [](void*, VAddr, u64) noexcept { return false; },
        .touch_stream = [](void*, u64, u32, u64, u64) noexcept { return true; },
        .allow_write_ready_ro_reuse = true,
    };

    MockHazardRuntime slow_rt;
    MockHazardRuntime fast_rt;
    constexpr bool kVsharpWritableOn = true;

    alignas(64) std::array<std::array<u32, 32>, 64> srt_ring{};

    for (u32 iter = 0; iter < 64; ++iter) {
        auto& srt = srt_ring[iter];
        const VAddr srt_addr = reinterpret_cast<VAddr>(srt.data());

        // Global buffers stay shared across dispatches (hitting ComputeBufferMemo), while
        // per-dispatch object/output buffers shift with unaligned +4/+8/+12 byte offsets!
        const auto s_global_ro = EncodeMockVsharp(arenas[0].arena_base + 0x1004ull, 4, 256);
        const auto s_obj_rw =
            EncodeMockVsharp(arenas[1].arena_base + u64(iter) * 0x200ull + 0x8ull, 16, 32);
        const VAddr mix_ro_addr = arenas[0].arena_base + 0x800Cull;
        const VAddr mix_store_addr = arenas[2].arena_base + u64(iter % 4u) * 0x400ull + 0x4ull;

        const auto srt_v0 = EncodeMockVsharp(arenas[0].arena_base + 0x20000ull, 16, 128);
        const auto srt_v1 =
            EncodeMockVsharp(arenas[3].arena_base + u64(iter) * 0x100ull + 0xCull, 4, 64);
        const auto srt_v2 = EncodeMockVsharp(arenas[2].arena_base + 0x40004ull, 4, 512, 0x00080000u);
        const VAddr srt_v3_addr = arenas[0].arena_base + 0x60008ull;

        std::memcpy(&srt[0], srt_v0.data(), 16);
        std::memcpy(&srt[4], srt_v1.data(), 16);
        std::memcpy(&srt[8], srt_v2.data(), 16);
        srt[12] = static_cast<u32>(srt_v3_addr & 0xFFFFFFFFull);
        srt[13] = static_cast<u32>((srt_v3_addr >> 32) & 0x3FFFull);

        std::array<u32, 16> ud{};
        ud[0] = static_cast<u32>(srt_addr & 0xFFFFFFFFull);
        ud[1] = static_cast<u32>((srt_addr >> 32) & 0xFFFFull);
        std::memcpy(&ud[2], s_global_ro.data(), 16);
        std::memcpy(&ud[6], s_obj_rw.data(), 16);
        ud[10] = static_cast<u32>(mix_ro_addr & 0xFFFFFFFFull);
        ud[11] = static_cast<u32>((mix_ro_addr >> 32) & 0x3FFFull);
        ud[12] = static_cast<u32>(mix_store_addr & 0xFFFFFFFFull);
        ud[13] = static_cast<u32>((mix_store_addr >> 32) & 0x3FFFull);
        ud[14] = 0xF000u + iter;
        ud[15] = 0x7700u + iter * 3u;

        const u64 flat_stream_off = u64(iter) * 256ull;
        const u64 stage_tbl_off = 0x10000ull + u64(iter) * 256ull;
        const u64 inline_tbl_off = 0x20000ull + u64(iter) * 256ull;

        // ---------------- Reference Slow Path (BB_COMPUTE_FAST_BIND=0) ----------------
        DispatchBindSnapshot slow_snap{};
        {
            // Packed scalar UD
            slow_snap.ud_regs[0] = ud[14];
            slow_snap.ud_regs[1] = ud[15];

            // 1. Flat SSBO
            slow_snap.buffer_infos.push_back({kStreamVkBuf, flat_stream_off, 64});
            slow_snap.writes.push_back({0, 0, 1, 7u, 0, 0, 0});

            // 2. Stage constant table (binding 100)
            assert(TestCountingMapped(srt_addr, 128));
            slow_snap.buffer_infos.push_back({kStreamVkBuf, stage_tbl_off, 128});
            slow_snap.writes.push_back({100, 0, 1, 7u, 1, 0, 1});

            // 3. Walk all descriptors from scratch
            std::vector<FastBoundBuffer> slow_bound;
            u32 buffer_ordinal = 0;
            for (const auto& d : descs) {
                if (d.kind == ComputePlanDescKind::Constants) {
                    assert(TestCountingMapped(srt_addr, u64(d.dwords) * 4ull));
                    const u16 idx = static_cast<u16>(slow_snap.buffer_infos.size());
                    slow_snap.buffer_infos.push_back({kStreamVkBuf, inline_tbl_off, u64(d.dwords) * 4ull});
                    slow_snap.writes.push_back({d.binding, 0, 1, 7u, idx, 0, 1});
                } else if (d.kind == ComputePlanDescKind::GdsBuffer) {
                    const u16 idx = static_cast<u16>(slow_snap.buffer_infos.size());
                    slow_snap.buffer_infos.push_back({kGdsVkBuf, 0, 64_KB});
                    slow_snap.writes.push_back({d.binding, 0, 1, 7u, idx, 0, 0});
                    slow_snap.needs_barrier |= slow_rt.IsBufferAccessed(
                        reinterpret_cast<const void*>(kGdsVkBuf), true);
                    slow_bound.push_back(
                        {reinterpret_cast<const void*>(kGdsVkBuf), 0, 65536u, true, 0});
                } else if (d.kind == ComputePlanDescKind::BdaPageTable) {
                    const u16 idx = static_cast<u16>(slow_snap.buffer_infos.size());
                    slow_snap.buffer_infos.push_back({kBdaPtVkBuf, 0, 1_MB});
                    slow_snap.writes.push_back({d.binding, 0, 1, 7u, idx, 0, 0});
                    if (d.has_bda_usage) {
                        slow_snap.needs_barrier |= slow_rt.IsBufferAccessed(
                            reinterpret_cast<const void*>(kBdaPtVkBuf), d.bda_writes);
                        slow_bound.push_back({reinterpret_cast<const void*>(kBdaPtVkBuf), 0,
                                              1048576u, d.bda_writes, 0});
                    }
                } else if (d.kind == ComputePlanDescKind::StorageBuffer) {
                    const u32 ord = buffer_ordinal++;
                    assert(ord == d.offset_index);
                    std::array<u32, 4> sharp{};
                    for (u32 i = 0; i < 4; ++i) {
                        if ((d.table_mask & (1u << i)) != 0) {
                            const VAddr word_addr = srt_addr + d.table_offset[i];
                            assert(TestCountingMapped(word_addr, 4));
                            std::memcpy(&sharp[i], reinterpret_cast<const void*>(word_addr), 4);
                        } else if (d.source[i] != N) {
                            sharp[i] = ud[d.source[i]];
                        } else {
                            sharp[i] = d.immediate[i];
                        }
                    }
                    const auto dec = DecodeMockVsharp(sharp);
                    const bool is_written =
                        d.is_written_base || (kVsharpWritableOn && d.is_store);
                    auto* arena = resolve_arena(dec.base_addr);
                    const u16 idx = static_cast<u16>(slow_snap.buffer_infos.size());
                    if (!arena || dec.size == 0) {
                        slow_snap.buf_offsets[ord] = 0;
                        slow_snap.buffer_infos.push_back({kNullVkBuf, 0, ~0ull});
                    } else {
                        const u64 raw_off = dec.base_addr - arena->arena_base;
                        const u64 aligned_off = raw_off & ~(kAlign - 1ull);
                        const u8 adjust = static_cast<u8>(raw_off - aligned_off);
                        const u64 range = dec.size + adjust;
                        slow_snap.buf_offsets[ord] = adjust;
                        slow_snap.buffer_infos.push_back({arena->vk_handle, aligned_off, range});
                        slow_snap.needs_barrier |= slow_rt.IsBufferAccessed(arena, is_written);
                        slow_bound.push_back(
                            {arena, raw_off, static_cast<u32>(dec.size), is_written, dec.base_addr});
                    }
                    slow_snap.writes.push_back({d.binding, 0, 1, 7u, idx, 0, 0});
                }
            }
            if (slow_snap.needs_barrier) {
                slow_rt.FlushBarriers();
            }
            for (const auto& b : slow_bound) {
                slow_rt.AccessBuffer(b.buffer_ptr, b.is_written);
            }
        }

        // ---------------- Fast Plan Path (BB_COMPUTE_FAST_BIND=1) ----------------
        DispatchBindSnapshot fast_snap{};
        {
            auto& scratch = cache.FastBindScratch();
            scratch.BeginDispatch();

            for (u8 k = 0; k < cached_plan.packed_ud_count; ++k) {
                fast_snap.ud_regs[k] = ud[cached_plan.packed_ud_regs[k]];
            }

            g_mapped_check_calls = 0;
            std::array<const u8*, ComputeBindingPlan::kMaxPlanSrtRoots> root_ptrs{};
            std::array<u32, ComputeBindingPlan::kMaxPlanSrtRoots> root_bytes{};
            PrepareComputeSrtRoots(cached_plan, ud, {}, root_ptrs, root_bytes, &TestCountingMapped);
            // Single coalesced is_mapped check for the entire 1-level SRT root!
            assert(g_mapped_check_calls == 1u);

            for (u32 si = 0; si < cached_plan.slot_count; ++si) {
                const auto& slot = cached_plan.slots[si];
                const u16 wi = static_cast<u16>(scratch.write_count++);
                auto& w = scratch.writes[wi];
                auto& bi = scratch.buffer_infos[wi];
                w = CachedWriteDesc{
                    .dst_binding = slot.dst_binding,
                    .dst_array_element = 0,
                    .descriptor_count = 1,
                    .vk_descriptor_type = slot.vk_descriptor_type,
                    .info_index = wi,
                    .is_image = 0,
                    .is_const_table = 0,
                };

                switch (slot.kind) {
                case ComputePlanSlotKind::FlatUserData:
                    bi = {kStreamVkBuf, flat_stream_off, 64};
                    break;
                case ComputePlanSlotKind::StageConstantTable:
                    w.is_const_table = 1;
                    bi = {kStreamVkBuf, stage_tbl_off, slot.const_bytes};
                    break;
                case ComputePlanSlotKind::InlineConstantTable:
                    w.is_const_table = 1;
                    bi = {kStreamVkBuf, inline_tbl_off, slot.const_bytes};
                    break;
                case ComputePlanSlotKind::GdsBuffer:
                    bi = {kGdsVkBuf, 0, 64_KB};
                    scratch.needs_barrier |=
                        fast_rt.IsBufferAccessed(reinterpret_cast<const void*>(kGdsVkBuf), true);
                    scratch.AddBoundBuffer(reinterpret_cast<const void*>(kGdsVkBuf), 0, 65536u,
                                           true, 0);
                    break;
                case ComputePlanSlotKind::BdaPageTable:
                    bi = {kBdaPtVkBuf, 0, 1_MB};
                    if (slot.has_bda_usage) {
                        scratch.needs_barrier |= fast_rt.IsBufferAccessed(
                            reinterpret_cast<const void*>(kBdaPtVkBuf), slot.bda_writes);
                        scratch.AddBoundBuffer(reinterpret_cast<const void*>(kBdaPtVkBuf), 0,
                                               1048576u, slot.bda_writes, 0);
                    }
                    break;
                case ComputePlanSlotKind::StorageBuffer: {
                    std::array<u32, 4> sharp{};
                    const bool resolved = ResolveComputeSlotSharp4(
                        slot, ud, {}, root_ptrs, root_bytes, sharp, &TestCountingMapped);
                    assert(resolved);
                    const auto dec = DecodeMockVsharp(sharp);
                    const bool is_written = slot.IsWritten(kVsharpWritableOn);

                    const auto* memo = cache.BufferMemo().Lookup(
                        dec.base_addr, dec.size, is_written, kVsharpWritableOn, /*binding_gen=*/1,
                        /*tick=*/100 + iter, /*second=*/5, memo_preds);
                    if (memo != nullptr) {
                        fast_snap.buf_offsets[slot.offset_index] = memo->bound_adjust;
                        bi = {memo->vk_buffer, memo->bound_offset, memo->bound_range};
                        scratch.needs_barrier |= fast_rt.IsBufferAccessed(memo->buffer_ptr, is_written);
                        scratch.AddBoundBuffer(memo->buffer_ptr, memo->raw_offset,
                                               static_cast<u32>(dec.size), is_written, dec.base_addr);
                    } else {
                        auto* arena = resolve_arena(dec.base_addr);
                        assert(arena != nullptr);
                        ++arena->obtain_calls;
                        if (is_written) {
                            ++arena->writable_setup_calls;
                        }
                        const u64 raw_off = dec.base_addr - arena->arena_base;
                        const u64 aligned_off = raw_off & ~(kAlign - 1ull);
                        const u8 adjust = static_cast<u8>(raw_off - aligned_off);
                        const u64 range = dec.size + adjust;
                        fast_snap.buf_offsets[slot.offset_index] = adjust;
                        bi = {arena->vk_handle, aligned_off, range};
                        cache.BufferMemo().Store(ComputeBufferMemoEntry{
                            .guest_addr = dec.base_addr,
                            .guest_size = dec.size,
                            .buffer_ptr = arena,
                            .vk_buffer = arena->vk_handle,
                            .bound_offset = aligned_off,
                            .bound_range = range,
                            .raw_offset = raw_off,
                            .bda = arena->bda_base + raw_off,
                            .binding_gen = 1,
                            .epoch_stamp = 1,
                            .tick = 100 + iter,
                            .coarse_second = 5,
                            .bound_adjust = adjust,
                            .is_in_place = true,
                            .is_stream = false,
                            .write_ready = is_written,
                            .valid = true,
                        });
                        scratch.needs_barrier |= fast_rt.IsBufferAccessed(arena, is_written);
                        scratch.AddBoundBuffer(arena, raw_off, static_cast<u32>(dec.size),
                                               is_written, dec.base_addr);
                    }
                    break;
                }
                }
            }
            // Zero extra is_mapped calls needed inside ResolveComputeSlotSharp4!
            assert(g_mapped_check_calls == 1u);

            fast_snap.needs_barrier = scratch.needs_barrier;
            if (scratch.needs_barrier) {
                fast_rt.FlushBarriers();
            }
            for (u32 bi = 0; bi < scratch.coalesced_bound_count; ++bi) {
                const auto& b = scratch.coalesced_bound_buffers[bi];
                fast_rt.AccessBuffer(b.buffer_ptr, b.is_written);
            }
            fast_snap.writes.assign(scratch.writes.begin(),
                                    scratch.writes.begin() + scratch.write_count);
            fast_snap.buffer_infos.assign(scratch.buffer_infos.begin(),
                                          scratch.buffer_infos.begin() + scratch.write_count);
        }

        // Assert 100% bit-exact parity across all 13 descriptors, offsets, push regs, and barriers!
        assert(fast_snap.writes.size() == slow_snap.writes.size());
        assert(fast_snap.buffer_infos.size() == slow_snap.buffer_infos.size());
        for (std::size_t i = 0; i < slow_snap.writes.size(); ++i) {
            assert(fast_snap.writes[i].dst_binding == slow_snap.writes[i].dst_binding);
            assert(fast_snap.writes[i].vk_descriptor_type == slow_snap.writes[i].vk_descriptor_type);
            assert(fast_snap.writes[i].descriptor_count == slow_snap.writes[i].descriptor_count);
            assert(fast_snap.writes[i].is_const_table == slow_snap.writes[i].is_const_table);
            assert(fast_snap.buffer_infos[i].vk_buffer == slow_snap.buffer_infos[i].vk_buffer);
            assert(fast_snap.buffer_infos[i].offset == slow_snap.buffer_infos[i].offset);
            assert(fast_snap.buffer_infos[i].range == slow_snap.buffer_infos[i].range);
        }
        assert(fast_snap.buf_offsets == slow_snap.buf_offsets);
        assert(fast_snap.ud_regs == slow_snap.ud_regs);
        assert(fast_snap.needs_barrier == slow_snap.needs_barrier);
    }

    // Shared global arena[0] backs 4 constant V#s per dispatch (4 * 64 = 256 binds); with 1-bit LRU
    // ComputeBufferMemo retains hot global buffers under 128 streaming per-dispatch buffers!
    assert(arenas[0].obtain_calls >= 4u && arenas[0].obtain_calls <= 8u);
    assert(slow_rt.flushes == fast_rt.flushes);
    std::printf("PASS: TestComputeBindingPlanParityFastVsSlow (arena0 obtain=%u/256)\n",
                arenas[0].obtain_calls);
}

void TestComputeBufferMemoEpochsAndRoToRwSoundness() {
    ComputeBufferMemo memo;

    struct PredState {
        u64 live_stamp = 10;
        bool gpu_modified = false;
        bool mirrored = false;
        bool mirror_gpu_mod = false;
        bool stream_alive = true;
    } state;

    ComputeBufferMemoPredicates preds{
        .user = &state,
        .stamp_holds = [](void* u, u64 stored, VAddr, u64) noexcept {
            return static_cast<PredState*>(u)->live_stamp == stored;
        },
        .is_gpu_modified = [](void* u, VAddr, u64) noexcept {
            return static_cast<PredState*>(u)->gpu_modified;
        },
        .is_mirrored = [](void* u, VAddr, u64) noexcept {
            return static_cast<PredState*>(u)->mirrored;
        },
        .has_mirror_gpu_modified = [](void* u, VAddr, u64) noexcept {
            return static_cast<PredState*>(u)->mirror_gpu_mod;
        },
        .touch_stream = [](void* u, u64, u32, u64, u64) noexcept {
            return static_cast<PredState*>(u)->stream_alive;
        },
        .allow_write_ready_ro_reuse = true,
    };

    const VAddr addr = 0x50000108ull;
    const u64 size = 4096ull;
    const void* const host_chunk_buf = reinterpret_cast<const void*>(0xCC01ull);
    const void* const vram_cached_buf = reinterpret_cast<const void*>(0xCC02ull);

    // 1. Store RO entry (write_ready = false, e.g. prior to writable in-place mirror demotion).
    memo.Store(ComputeBufferMemoEntry{
        .guest_addr = addr,
        .guest_size = size,
        .buffer_ptr = vram_cached_buf,
        .vk_buffer = 0x1111ull,
        .bound_offset = 0x100ull,
        .bound_range = size + 8ull,
        .raw_offset = 0x108ull,
        .bda = 0x90000108ull,
        .binding_gen = 42,
        .epoch_stamp = 10,
        .tick = 1,
        .coarse_second = 7,
        .bound_adjust = 8,
        .is_in_place = false,
        .is_stream = false,
        .write_ready = false,
        .valid = true,
    });

    // RO lookup hits cleanly.
    const auto* ro_hit = memo.Lookup(addr, size, /*is_written=*/false, /*writable_on=*/true,
                                     /*cur_binding_gen=*/42, /*cur_tick=*/1, /*cur_second=*/7, preds);
    assert(ro_hit != nullptr && ro_hit->vk_buffer == 0x1111ull && ro_hit->bound_adjust == 8);

    // 2. CRITICAL SOUNDNESS CHECK: RO -> RW upgrade on the same (addr, size) MUST MISS!
    // Otherwise VsharpBind::BindWritableInPlace mirror demotion, write-tracking setup, and
    // texture-cache invalidation would be bypassed!
    const auto* rw_upgrade = memo.Lookup(addr, size, /*is_written=*/true, /*writable_on=*/true,
                                         /*cur_binding_gen=*/42, /*cur_tick=*/2, /*cur_second=*/7,
                                         preds);
    assert(rw_upgrade == nullptr);

    // Caller now executes slow BindWritableInPlace (demoting VRAM mirror -> host in-place buffer)
    // and stores upgraded entry with write_ready = true.
    memo.Store(ComputeBufferMemoEntry{
        .guest_addr = addr,
        .guest_size = size,
        .buffer_ptr = host_chunk_buf,
        .vk_buffer = 0x2222ull,
        .bound_offset = 0x100ull,
        .bound_range = size + 8ull,
        .raw_offset = 0x108ull,
        .bda = 0xA0000108ull,
        .binding_gen = 42,
        .epoch_stamp = 10,
        .tick = 2,
        .coarse_second = 7,
        .bound_adjust = 8,
        .is_in_place = true,
        .is_stream = false,
        .write_ready = true,
        .valid = true,
    });

    // Subsequent RW lookup now HITS the write_ready in-place entry, and caller replays barriers!
    MockHazardRuntime rt;
    u32 tracked_writes = 0;
    for (u32 d = 0; d < 3; ++d) {
        const auto* rw_hit = memo.Lookup(addr, size, /*is_written=*/true, /*writable_on=*/true,
                                         /*cur_binding_gen=*/42, /*cur_tick=*/2 + d,
                                         /*cur_second=*/7, preds);
        assert(rw_hit != nullptr && rw_hit->write_ready && rw_hit->vk_buffer == 0x2222ull);
        ++tracked_writes;
        if (rt.IsBufferAccessed(rw_hit->buffer_ptr, true)) {
            rt.FlushBarriers();
        }
        rt.AccessBuffer(rw_hit->buffer_ptr, true);
    }
    assert(tracked_writes == 3u && rt.flushes == 2u); // WAW barriers flushed between RW hits!

    // If a VRAM mirror is re-established later (`is_mirrored == true`), RW lookup MUST miss so
    // the mirror gets demoted!
    state.mirrored = true;
    assert(memo.Lookup(addr, size, true, true, 42, 6, 7, preds) == nullptr);
    state.mirrored = false;

    // Re-store write_ready entry to test remaining epoch gates:
    memo.Store(ComputeBufferMemoEntry{
        .guest_addr = addr,
        .guest_size = size,
        .buffer_ptr = host_chunk_buf,
        .vk_buffer = 0x2222ull,
        .bound_offset = 0x100ull,
        .bound_range = size + 8ull,
        .raw_offset = 0x108ull,
        .bda = 0xA0000108ull,
        .binding_gen = 42,
        .epoch_stamp = 10,
        .tick = 6,
        .coarse_second = 7,
        .bound_adjust = 8,
        .is_in_place = true,
        .is_stream = false,
        .write_ready = true,
        .valid = true,
    });

    // 3. BufferCache::BindingGeneration() bump -> immediate MISS!
    assert(memo.Lookup(addr, size, true, true, /*cur_binding_gen=*/43, 6, 7, preds) == nullptr);
    // 4. coarse_second advance -> immediate MISS!
    assert(memo.Lookup(addr, size, true, true, 42, 6, /*cur_second=*/8, preds) == nullptr);

    // 5. Non-in-place RO entry invalidates on ChunkEpoch change or IsRegionGpuModified!
    const VAddr ro_addr = 0x60000000ull;
    memo.Store(ComputeBufferMemoEntry{
        .guest_addr = ro_addr,
        .guest_size = 1024,
        .buffer_ptr = vram_cached_buf,
        .vk_buffer = 0x3333ull,
        .bound_offset = 0,
        .bound_range = 1024,
        .binding_gen = 42,
        .epoch_stamp = 10,
        .tick = 6,
        .coarse_second = 7,
        .is_in_place = false,
        .write_ready = false,
        .valid = true,
    });
    assert(memo.Lookup(ro_addr, 1024, false, true, 42, 6, 7, preds) != nullptr);
    state.gpu_modified = true;
    assert(memo.Lookup(ro_addr, 1024, false, true, 42, 6, 7, preds) == nullptr);
    state.gpu_modified = false;

    memo.Store(ComputeBufferMemoEntry{
        .guest_addr = ro_addr,
        .guest_size = 1024,
        .buffer_ptr = vram_cached_buf,
        .vk_buffer = 0x3333ull,
        .bound_offset = 0,
        .bound_range = 1024,
        .binding_gen = 42,
        .epoch_stamp = 10,
        .tick = 6,
        .coarse_second = 7,
        .is_in_place = false,
        .write_ready = false,
        .valid = true,
    });
    state.live_stamp = 11; // CPU modified guest memory chunk!
    assert(memo.Lookup(ro_addr, 1024, false, true, 42, 6, 7, preds) == nullptr);
    state.live_stamp = 10;

    // 6. Stream buffer slice invalidates when stream lap wraps (`touch_stream == false`).
    const VAddr stream_addr = 0x70000000ull;
    memo.Store(ComputeBufferMemoEntry{
        .guest_addr = stream_addr,
        .guest_size = 512,
        .buffer_ptr = vram_cached_buf,
        .vk_buffer = 0x4444ull,
        .bound_offset = 256,
        .bound_range = 512,
        .binding_gen = 42,
        .epoch_stamp = 10,
        .tick = 6,
        .stream_lap = 3,
        .coarse_second = 7,
        .is_in_place = false,
        .is_stream = true,
        .write_ready = false,
        .valid = true,
    });
    assert(memo.Lookup(stream_addr, 512, false, true, 42, 6, 7, preds) != nullptr);
    state.stream_alive = false;
    assert(memo.Lookup(stream_addr, 512, false, true, 42, 6, 7, preds) == nullptr);

    std::printf("PASS: TestComputeBufferMemoEpochsAndRoToRwSoundness\n");
}

void TestRepeatComputeProgramMemoAndWidePagedWitness() {
    // 13-V# compute shader (paged_count = 13 > old 8-buffer limit!) reading V#s from a 1-level SRT.
    alignas(64) std::array<u32, 64> srt_words{};
    const VAddr srt_addr = reinterpret_cast<VAddr>(srt_words.data());
    std::array<u32, 16> ud{};
    ud[0] = static_cast<u32>(srt_addr & 0xFFFFFFFFull);
    ud[1] = static_cast<u32>((srt_addr >> 32) & 0xFFFFull);

    ComputeSpecWitnessDesc witness{};
    // Formatted V# word3 at SRT dword offset 3 (buffer #0)
    assert(witness.AddTableWord(0, 3, 0x00FF0000u));
    witness.paged_count = 13;
    for (u8 b = 0; b < 13; ++b) {
        const u16 base_dw = static_cast<u16>(b * 4u);
        srt_words[base_dw + 0] = 0x10000000u + b * 0x1000u;
        srt_words[base_dw + 1] = 0u;
        srt_words[base_dw + 2] = 4096u; // < 64 MiB => non-paged
        srt_words[base_dw + 3] = (b == 0) ? 0x00080000u : 0u;
        witness.paged_buffers[b] = PagedWitnessBuffer{
            .table_mask = 0x0Fu,
            .ud_slot = {0, 0, 0, 0},
            .table_dword_offset = {
                static_cast<u16>(base_dw + 0u),
                static_cast<u16>(base_dw + 1u),
                static_cast<u16>(base_dw + 2u),
                static_cast<u16>(base_dw + 3u),
            },
            .immediate = {},
            .immediate_mask = 0,
        };
    }
    witness.supported = true;

    u64 init_witness_hash = 0;
    g_mapped_check_calls = 0;
    assert(EvaluateComputeSpecWitness(witness, ud, 0x1313ULL, /*paged_active=*/true,
                                      init_witness_hash, &TestCountingMapped,
                                      &TestPagedClassifier));
    // All 13 SRT V#s + 1 SRT format word share root SGPR 0 -> coalesced into 1 is_mapped call!
    assert(g_mapped_check_calls == 1u);

    std::array<std::atomic<u32>, 16> code_epochs{};
    for (auto& e : code_epochs) {
        e.store(3u, std::memory_order_relaxed);
    }
    const VAddr pgm_addr = 0x00030000ull; // chunk 3
    const u32 code_dwords = 256u;
    const auto code_stamp = ComputeCodeEpochStamp(pgm_addr, u64(code_dwords) * 4ull,
                                                  code_epochs.data(), code_epochs.size(), 16);
    assert(code_stamp.valid);

    RepeatComputeProgramKey key{
        .pgm_addr = pgm_addr,
        .settings_words = {0x11223344u, 0x00000100u}, // includes lds_size
        .resource_limits = 0u,
        .num_thread_x = 64u,
        .num_thread_y = 1u,
        .num_thread_z = 1u,
        .v2_on = true,
        .paged_active = true,
        .pipeline_cache_epoch = 1u,
    };

    const void* const fake_compute_pipe = reinterpret_cast<const void*>(0xCAFE1300ull);
    void* const fake_info_ptr = reinterpret_cast<void*>(0xBEEF1300ull);

    RepeatComputeProgramMemo memo;
    memo.Store(RepeatComputeProgramEntry{
        .key = key,
        .code_dwords = code_dwords,
        .code_hash = 0x9988776655443322ull,
        .code_stamp = code_stamp,
        .pgm_hash = 0x1313ULL,
        .has_spec_witness = true,
        .spec_witness_hash = init_witness_hash,
        .spec_witness = witness,
        .pipeline_ptr = fake_compute_pipe,
        .mutable_info_ptr = fake_info_ptr,
        .valid = true,
    });

    struct CodeVerifyState {
        bool binary_unchanged = true;
        u32 hash_checks = 0;
    } verify_state;

    RepeatComputeProgramCallbacks cb{
        .user = &verify_state,
        .sync_and_is_mapped = [](void*, VAddr, u64) noexcept { return true; },
        .verify_code_hash = [](void* u, VAddr, u64, u64) noexcept {
            auto* st = static_cast<CodeVerifyState*>(u);
            ++st->hash_checks;
            return st->binary_unchanged;
        },
        .is_mapped = &TestCountingMapped,
        .is_paged = &TestPagedClassifier,
        .test_epoch_table = code_epochs.data(),
        .test_epoch_slots = code_epochs.size(),
    };

    // 32 back-to-back dispatches changing SRT buffer base addresses hit in O(1)!
    for (u32 i = 0; i < 32; ++i) {
        for (u8 b = 0; b < 13; ++b) {
            srt_words[b * 4u] = 0x20000000u + i * 0x400u + b * 0x100u;
        }
        const auto* hit = memo.Lookup(key, ud, cb);
        assert(hit != nullptr && hit->pipeline_ptr == fake_compute_pipe);
    }

    // Flipping IsPagedBuffer on buffer #12 (index 12 >= old cap of 8!) MUST invalidate!
    srt_words[12u * 4u + 2u] = 128u << 20; // >= 64 MiB => paged!
    assert(memo.Lookup(key, ud, cb) == nullptr);
    srt_words[12u * 4u + 2u] = 4096u;
    assert(memo.Lookup(key, ud, cb) != nullptr);

    // Changing V# format bits on buffer #0 MUST invalidate!
    srt_words[3] = 0x00090000u;
    assert(memo.Lookup(key, ud, cb) == nullptr);
    srt_words[3] = 0x00080000u;
    assert(memo.Lookup(key, ud, cb) != nullptr);

    // Non-format bits in word 3 (e.g. mtype/element_size/index_stride) and non-paged num_records
    // changes (word 2) must NOT invalidate when masked with 0xC007FFFFu!
    {
        ComputeSpecWitnessDesc masked_w{};
        assert(masked_w.AddTableWord(0, 3u, 0xC007FFFFu));
        masked_w.supported = true;
        srt_words[2] = 1024u;
        srt_words[3] = 0x00080000u;
        u64 h0 = 0;
        assert(EvaluateComputeSpecWitness(masked_w, ud, 0x1313ULL, false, h0, &TestCountingMapped,
                                          &TestPagedClassifier));
        srt_words[2] = 4096u;
        srt_words[3] = 0x0FF80000u; // only non-format bits (19..27) changed
        u64 h1 = 0;
        assert(EvaluateComputeSpecWitness(masked_w, ud, 0x1313ULL, false, h1, &TestCountingMapped,
                                          &TestPagedClassifier));
        assert(h1 == h0);
        srt_words[3] = 0x0FF81000u; // num_format bit changed
        u64 h2 = 0;
        assert(EvaluateComputeSpecWitness(masked_w, ud, 0x1313ULL, false, h2, &TestCountingMapped,
                                          &TestPagedClassifier));
        assert(h2 != h0);
        srt_words[2] = 4096u;
        srt_words[3] = 0x00080000u;
    }

    // RepeatComputeProgramMemo holds >8 (up to kSlots=32) distinct programs without eviction.
    {
        RepeatComputeProgramMemo wide_memo;
        for (u32 p = 0; p < 24; ++p) {
            auto pk = key;
            pk.pgm_addr += u64(p + 1u) * 0x1000ull;
            wide_memo.Store(RepeatComputeProgramEntry{
                .key = pk,
                .code_dwords = code_dwords,
                .code_hash = 0x9988776655443322ull,
                .code_stamp = code_stamp,
                .pgm_hash = 0x2000ULL + p,
                .has_spec_witness = false,
                .pipeline_ptr = fake_compute_pipe,
                .mutable_info_ptr = fake_info_ptr,
                .valid = true,
            });
        }
        for (u32 p = 0; p < 24; ++p) {
            auto pk = key;
            pk.pgm_addr += u64(p + 1u) * 0x1000ull;
            assert(wide_memo.Lookup(pk, ud, cb) != nullptr);
        }
    }

    // Changing shader address, workgroup dimensions, shared memory (settings_words), or
    // PipelineCache::ComputeMemoEpoch() MUST invalidate!
    {
        auto k_addr = key;
        k_addr.pgm_addr += 0x1000ull;
        assert(memo.Lookup(k_addr, ud, cb) == nullptr);

        auto k_dim = key;
        k_dim.num_thread_x = 128u;
        assert(memo.Lookup(k_dim, ud, cb) == nullptr);

        auto k_lds = key;
        k_lds.settings_words[1] ^= 0x80u;
        assert(memo.Lookup(k_lds, ud, cb) == nullptr);

        auto k_epoch = key;
        k_epoch.pipeline_cache_epoch = 2u;
        assert(memo.Lookup(k_epoch, ud, cb) == nullptr);
    }

    // Zero binary XXH3 hash checks were needed while ChunkEpoch held!
    assert(verify_state.hash_checks == 0u);

    // Benign neighbor write in same 64 KiB chunk bumps ChunkEpoch -> triggers 1 hash check and re-stamps.
    code_epochs[3].fetch_add(1u, std::memory_order_acq_rel);
    assert(memo.Lookup(key, ud, cb) != nullptr);
    assert(verify_state.hash_checks == 1u);

    // Actual shader binary overwrite in guest memory (ChunkEpoch bump + hash mismatch) MUST invalidate!
    verify_state.binary_unchanged = false;
    code_epochs[3].fetch_add(1u, std::memory_order_acq_rel);
    assert(memo.Lookup(key, ud, cb) == nullptr);
    assert(verify_state.hash_checks == 2u);

    std::printf("PASS: TestRepeatComputeProgramMemoAndWidePagedWitness\n");
}

void TestFastBindScratchCoalescingAndZeroSet0HashDedup() {
    ComputeFastBindScratch scratch{};
    scratch.BeginDispatch();

    const void* const buf_x = reinterpret_cast<const void*>(0x1000ull);
    const void* const buf_y = reinterpret_cast<const void*>(0x2000ull);

    // 1. Exact duplicate binding upgrades RO -> RW in-place without adding a second entry!
    scratch.AddBoundBuffer(buf_x, 0x1000ull, 256u, /*is_written=*/false, 0x80001000ull);
    scratch.AddBoundBuffer(buf_x, 0x1000ull, 256u, /*is_written=*/true, 0x80001000ull);
    assert(scratch.raw_bound_count == 2u);
    assert(scratch.coalesced_bound_count == 1u);
    assert(scratch.coalesced_bound_buffers[0].is_written);
    assert(scratch.coalesced_bound_buffers[0].size == 256u);

    // 2. Contiguous sub-range [0x2000, 0x2200) + [0x2200, 0x2600) on buf_y with same RO status and
    // contiguous guest VA coalesces into one [0x2000, 0x2600) AccessGuestBuffer interval!
    scratch.AddBoundBuffer(buf_y, 0x2000ull, 0x200u, false, 0x90002000ull);
    scratch.AddBoundBuffer(buf_y, 0x2200ull, 0x400u, false, 0x90002200ull);
    assert(scratch.coalesced_bound_count == 2u);
    assert(scratch.coalesced_bound_buffers[1].offset == 0x2000ull);
    assert(scratch.coalesced_bound_buffers[1].size == 0x600u);

    // 3. Paged buffer entries (buffer_ptr == nullptr) coalesce into one global paged hazard marker
    // with `is_written` OR-upgraded (for single AccessGlobal + DropWriteShadows replay).
    scratch.AddBoundBuffer(nullptr, 0, 4096u, false, 0xA0000000ull);
    scratch.AddBoundBuffer(nullptr, 0, 4096u, true, 0xA0001000ull);
    assert(scratch.coalesced_bound_count == 3u);
    assert(scratch.coalesced_bound_buffers[2].buffer_ptr == nullptr);
    assert(scratch.coalesced_bound_buffers[2].is_written);

    // Prefix-only reset records previous active high-water marks and resets active counts in O(1).
    scratch.write_count = 13u;
    scratch.ResetActivePrefix();
    assert(scratch.prev_write_count == 13u);
    assert(scratch.prev_coalesced_bound_count == 3u);
    assert(scratch.write_count == 0u && scratch.coalesced_bound_count == 0u);

    // 4. PlanStreamRecord with set0_hash == 0 (unhashed fast-bind changing-UD dispatches):
    // MUST deduplicate vkCmdBindPipeline on consecutive same-pipeline dispatches while ALWAYS
    // keeping need_push_descriptors = true!
    ComputeDispatchCache cache;
    const u64 pipe_a = 0x7777ull;
    const u64 pipe_b = 0x8888ull;
    const u64 layout_a = 0x3333ull;

    const auto d1 = cache.PlanStreamRecord(5, 1, 1, 200, pipe_a, layout_a, /*set0_hash=*/0);
    assert(d1.need_bind_pipeline && d1.need_push_descriptors);
    cache.NoteRecordSerial(201);

    const auto d2 = cache.PlanStreamRecord(5, 1, 1, 201, pipe_a, layout_a, /*set0_hash=*/0);
    assert(!d2.need_bind_pipeline && d2.need_push_descriptors);
    cache.NoteRecordSerial(202);

    // Switching to a hashed cache-hit dispatch on the same pipeline still skips bindPipeline,
    // and still pushes descriptors because previous set0_hash was 0!
    const auto d3 = cache.PlanStreamRecord(5, 1, 1, 202, pipe_a, layout_a, 0xABCD1234ull);
    assert(!d3.need_bind_pipeline && d3.need_push_descriptors);
    cache.NoteRecordSerial(203);

    // Changing pipeline forces need_bind_pipeline = true.
    const auto d4 = cache.PlanStreamRecord(5, 1, 1, 203, pipe_b, layout_a, /*set0_hash=*/0);
    assert(d4.need_bind_pipeline && d4.need_push_descriptors);

    std::printf("PASS: TestFastBindScratchCoalescingAndZeroSet0HashDedup\n");
}

} // namespace

int main() {
    setenv("BB_COMPUTE_FAST_BIND", "1", 1);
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
    TestComputeBindingPlanParityFastVsSlow();
    TestComputeBufferMemoEpochsAndRoToRwSoundness();
    TestRepeatComputeProgramMemoAndWidePagedWitness();
    TestFastBindScratchCoalescingAndZeroSet0HashDedup();
    std::printf("ALL compute_dispatch_cache tests passed!\n");
    return 0;
}
