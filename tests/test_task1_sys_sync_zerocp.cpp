// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Comprehensive standalone unit test for Carbon Task 1:
//   1. `env_ops` wiring, `ps4_core_api.h` cached env fallback, and `ShaderV2ModuleKey` epoch cache.
//   2. O(1) `ZeroCpInFlightTracker` ring (`BB_ZERO_CP_TRACKER_RING`) & 64-slot `AssembledSubmissionPlan`
//      pool + O(1) `SubmissionRegShadow` (`BB_ZERO_CP_PLAN_POOL`).
//   3. Bit-exact `MergeRanges` / `BuildRanges` adaptive LSD Radix Sort + 4-way 4096-slot ring-arena
//      memo (`BB_COPY_HLE_RADIX_MEMO`), including `runs > 34`, duplicates, overlaps, >4 GiB VAs,
//      and >4096 unique keys without `.clear()` or leaks.
//   4. `V2ReadyReads` 64 KiB `chunk_read_tick` (`BB_V2_READY_CHUNK_TICKS=1` vs `=0`), 64-bit
//      `num_records * stride > 4 GiB` overflow guard, and lock-free `newest <= done` vs `> done`.
//   5. `V2BindTables::IsMappedFast` (`BB_MAPPED_RANGE_CACHE=1` vs `=0`) interval coalescing,
//      `memory_generation` invalidation, `memory_generation == 0` non-caching, and `ChunkEpoch` gate.

// Intentionally include `platform/ps4_core_api.h` BEFORE `shim/bb_env.h` to verify that TUs
// pulling `ps4_core_api.h` first route through the seqlock cache rather than raw `getenv()`.
#include "platform/ps4_core_api.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "games/game_profile.h"
#include "render/pipeline_store.h"
#include "cp/zero_cp_assembler.h"
#include "render/v2_ready_reads.h"
#include "render/v2_bind_tables.h"
#include "memory/chunk_epoch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#define BINE_TASK1_CHECK(cond)                                                                     \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                 \
            std::abort();                                                                          \
        }                                                                                          \
    } while (false)

namespace Vulkan::ShaderV2 {
bool VsharpWritableOn() { return !bb_env_off("BB_V2_VSHARP_WRITABLE"); }
bool VsharpFmtNullOn() { return !bb_env_off("BB_V2_VSHARP_FMT_NULL"); }
bool ReadyNestedSrtWanted() { return !bb_env_off("BB_V2_READY_NESTED_SRT"); }
} // namespace Vulkan::ShaderV2

namespace Vulkan::PipelineStore {
u64 ShaderV2TranslatorHash() { return 0x5452414E53563231ull; }
} // namespace Vulkan::PipelineStore

namespace Vulkan::CopyHleTest {
void MergeRangesForTest(std::vector<std::pair<unsigned long long, unsigned long long>>& out,
                        std::size_t first, u64 gap);
void BuildRangesForTest(std::vector<std::pair<unsigned long long, unsigned long long>>& out,
                        const void* raw_ctl, u32 groups, bool destinations, u64 base, u64 stride,
                        u64 gap);
void ResetMemoForTest() noexcept;
bool IsRadixMemoEnabledForTest() noexcept;
} // namespace Vulkan::CopyHleTest

namespace {

struct ScopedEnv {
    const char* name;
    ScopedEnv(const char* var_name, const char* val) noexcept : name(var_name) {
        if (val != nullptr) {
            ::setenv(name, val, 1);
        } else {
            ::unsetenv(name);
        }
        bb_env_invalidate_cache();
    }
    void Set(const char* val) noexcept {
        if (val != nullptr) {
            ::setenv(name, val, 1);
        } else {
            ::unsetenv(name);
        }
        bb_env_invalidate_cache();
    }
    ~ScopedEnv() {
        ::unsetenv(name);
        bb_env_invalidate_cache();
    }
};

void EmitPm4(std::vector<u32>& out, BbCp::Op op, std::initializer_list<u32> body) {
    BINE_TASK1_CHECK(body.size() >= 1u && body.size() <= 0x4000u);
    const u32 hdr = (3u << 30) | (static_cast<u32>(body.size() - 1u) << 16) |
                    (static_cast<u32>(op) << 8);
    out.push_back(hdr);
    out.insert(out.end(), body.begin(), body.end());
}

// ---------------------------------------------------------------------------
// 1. Node 1.1: `env_ops` callbacks, `ps4_core_api.h` fallback, and `ShaderV2ModuleKey`
// ---------------------------------------------------------------------------
void TestNode1EnvOpsAndModuleKeyCache() {
    const BineEnvOps* ops = bb_env_bine_ops();
    BINE_TASK1_CHECK(ops != nullptr);
    BINE_TASK1_CHECK(ops->get_str != nullptr && ops->get_bool != nullptr &&
                     ops->get_int != nullptr && ops->get_float != nullptr);

    // Verify `ps4_core_api.h` helpers (`BinePs4::EnvOps() == nullptr`) route through `bb_env.h`
    // seqlock cache rather than raw `bine_env_get(nullptr, ...)` / `getenv()`:
    constexpr const char* kVar = "BB_TASK1_TEST_ENV_VAR";
    ::setenv(kVar, "42", 1);
    bb_env_invalidate_cache();
    const u32 ep1 = bb_env_cache_epoch();
    BINE_TASK1_CHECK(BinePs4::EnvOps() == nullptr);
    BINE_TASK1_CHECK(std::strcmp(bb_env(kVar), "42") == 0);
    BINE_TASK1_CHECK(bb_env_int(kVar, 0) == 42);

    // Prove `ps4_core_api.h`'s `bb_env(kVar)` populated a seqlock slot in `bb_env_cache_state()`:
    bool found_in_seqlock = false;
    const BbEnvCacheState* st = bb_env_cache_state();
    for (u32 idx = 0; idx < BB_ENV_CACHE_SLOTS; ++idx) {
        const BbEnvCacheSlot& slot = st->slots[idx];
        if (slot.seq >= 2u && (slot.seq & 1u) == 0u &&
            slot.name_len == std::strlen(kVar) &&
            std::memcmp(slot.name_words, kVar, slot.name_len) == 0) {
            found_in_seqlock = true;
            break;
        }
    }
    BINE_TASK1_CHECK(found_in_seqlock);
    BINE_TASK1_CHECK(bine_env_int(ops, kVar, 0) == 42);

    // Also verify `BinePs4::SetCoreApi` with populated `api.env_ops`:
    BineCoreApi core_api{};
    core_api.struct_size = static_cast<std::uint32_t>(sizeof(core_api));
    core_api.abi_version = BINE_FRONTEND_ABI_VERSION;
    core_api.env_ops = ops;
    BinePs4::SetCoreApi(&core_api);
    BINE_TASK1_CHECK(BinePs4::EnvOps() == ops);
    BINE_TASK1_CHECK(bb_env_int(kVar, 0) == 42);

    // Mutate environment + invalidate seqlock epoch: must observe "99" and increment epoch!
    ::setenv(kVar, "99", 1);
    bb_env_invalidate_cache();
    const u32 ep2 = bb_env_cache_epoch();
    BINE_TASK1_CHECK(ep2 != ep1);
    BINE_TASK1_CHECK(bb_env_int(kVar, 0) == 99);
    BINE_TASK1_CHECK(bine_env_int(ops, kVar, 0) == 99);
    ::unsetenv("BB_TASK1_TEST_ENV_VAR");
    bb_env_invalidate_cache();
    BinePs4::SetCoreApi(nullptr);

    // Verify `ShaderV2ModuleKey` cache (`BB_V2_MODULE_KEY_CACHE=1` vs `=0`) & invalidation:
    BineGameHints hints{};
    bine_game_hints_init(&hints);
    hints.flags = 0u;
    BineHost::RegisterGameHints(&hints);

    ScopedEnv cache_sw("BB_V2_MODULE_KEY_CACHE", "1");
    ScopedEnv aw_sw("BB_V2_ACCESS_WORDS", nullptr);

    const u64 stage_hash = 0x123456789ABCDEF0ull;
    const u64 k_default_cached = Vulkan::PipelineStore::ShaderV2ModuleKey(stage_hash);

    cache_sw.Set("0");
    const u64 k_default_uncached = Vulkan::PipelineStore::ShaderV2ModuleKey(stage_hash);
    BINE_TASK1_CHECK(k_default_cached == k_default_uncached);

    cache_sw.Set("1");
    BINE_TASK1_CHECK(Vulkan::PipelineStore::ShaderV2ModuleKey(stage_hash) == k_default_cached);

    // Flipping `BB_V2_ACCESS_WORDS=1` + `bb_env_invalidate_cache()` must immediately change key:
    aw_sw.Set("1");
    const u64 k_aw1_cached = Vulkan::PipelineStore::ShaderV2ModuleKey(stage_hash);
    BINE_TASK1_CHECK(k_aw1_cached != k_default_cached);

    cache_sw.Set("0");
    const u64 k_aw1_uncached = Vulkan::PipelineStore::ShaderV2ModuleKey(stage_hash);
    BINE_TASK1_CHECK(k_aw1_cached == k_aw1_uncached);

    // Changing `GameHints` profile flags in-place via `RegisterGameHints` must also invalidate:
    cache_sw.Set("1");
    aw_sw.Set(nullptr);
    const u64 k_before_hints = Vulkan::PipelineStore::ShaderV2ModuleKey(stage_hash);
    hints.flags = BINE_HINT_ACTIVE | BINE_HINT_HAS_V2_DEFER_LANE_SEL; // disables V2DeferLaneSelect
    BineHost::RegisterGameHints(&hints);
    const u64 k_after_hints = Vulkan::PipelineStore::ShaderV2ModuleKey(stage_hash);
    BINE_TASK1_CHECK(k_after_hints != k_before_hints);

    hints.flags = 0u;
    BineHost::RegisterGameHints(&hints);
}

// ---------------------------------------------------------------------------
// 2. Node 1.3: O(1) `ZeroCpInFlightTracker` ring + `AssembledSubmissionPlan` pool
// ---------------------------------------------------------------------------
void TestNode3ZeroCpRingAndPlanPool() {
    using namespace BbCp;
    using namespace BbCp::ZeroCp;

    for (const bool ring_on : {true, false}) {
        SetTrackerRingEnabledForTest(ring_on);
        ZeroCpInFlightTracker tracker;
        std::atomic<u64> seq_counter{0};

        std::vector<u32> write_dcb;
        const u64 base_va = 0x2000000ull;
        EmitPm4(write_dcb, Op::WriteData,
                {u32(2u << 8), u32(base_va), u32(base_va >> 32), 0xABCD1234u});
        ZeroCpCeState ce{};
        AssembleOptions opts{};
        opts.min_mapped_guest_va = 0x1000ull;

        AssembledSubmissionPlan sample_plan{};
        AssembleSubmissionPlan(0x1000000ull, write_dcb, {}, {}, {}, ce, opts, sample_plan);
        BINE_TASK1_CHECK(sample_plan.Covered() && !sample_plan.exported_writes.empty());

        // Stress 40,000 submissions wrapping the 16,384-slot ring >2.4x with sliding window of 64:
        constexpr u64 kTotalSubmits = 40000ull;
        constexpr u64 kWindow = 64ull;
        for (u64 i = 1ull; i <= kTotalSubmits; ++i) {
            const u64 s = tracker.AllocateAndReserveStamp(seq_counter, false);
            BINE_TASK1_CHECK(s == i);

            const u64 addr_i = base_va + (i & 255ull) * 8ull;
            sample_plan.exported_writes[0].addr = addr_i;
            sample_plan.exported_writes[0].imm = i * 0x101ull;
            tracker.CommitPlanWrites(s, sample_plan);

            BINE_TASK1_CHECK(tracker.HasOverlappingWrite(addr_i, 4u));
            std::array<u8, 4> resolved_val{};
            std::array<u8, 4> resolved_flags{};
            BINE_TASK1_CHECK(
                tracker.ResolveBytes(addr_i, 4u, resolved_val.data(), resolved_flags.data()));
            u32 got_word = 0u;
            std::memcpy(&got_word, resolved_val.data(), sizeof(u32));
            BINE_TASK1_CHECK(got_word == static_cast<u32>(i * 0x101ull));

            const u64 dseq = tracker.MarkDecoded(s);
            if (i > kWindow) {
                tracker.RetireDecodedUpTo(dseq - kWindow);
            }
        }
        tracker.RetireDecodedUpTo(tracker.CurrentDecodeSeq());
        BINE_TASK1_CHECK(tracker.PendingCount() == 0u);
        BINE_TASK1_CHECK(tracker.RetiredStamp() == kTotalSubmits);
        BINE_TASK1_CHECK(tracker.SubmitOverflowCount() == 0u);

        // Out-of-order queue retirement (`AscQueue` #40002 finishes before `GfxQueue` #40001):
        sample_plan.exported_writes[0].addr = base_va;
        sample_plan.exported_writes[0].imm = 0xABCD1234ull;
        const u64 s_gfx = tracker.AllocateAndReserveStamp(seq_counter, false);
        const u64 s_asc = tracker.AllocateAndReserveStamp(seq_counter, true);
        tracker.CommitPlanWrites(s_gfx, sample_plan);
        std::vector<u32> acb;
        const u64 asc_va = base_va + 0x4000ull;
        EmitPm4(acb, Op::WriteData, {u32(5u << 8), u32(asc_va), u32(asc_va >> 32), 77u});
        tracker.RecordComputeSubmission(s_asc, acb, 48u, 0x1000ull);
        BINE_TASK1_CHECK(tracker.HasOverlappingWrite(base_va, 4u));
        BINE_TASK1_CHECK(tracker.HasOverlappingWrite(asc_va, 4u));

        const u64 d_asc = tracker.MarkDecoded(s_asc);
        tracker.RetireDecodedUpTo(d_asc);
        BINE_TASK1_CHECK(!tracker.HasOverlappingWrite(asc_va, 4u));
        BINE_TASK1_CHECK(tracker.HasOverlappingWrite(base_va, 4u));
        BINE_TASK1_CHECK(tracker.RetiredStamp() < s_gfx);

        const u64 d_gfx = tracker.MarkDecoded(s_gfx);
        tracker.RetireDecodedUpTo(d_gfx);
        BINE_TASK1_CHECK(tracker.PendingCount() == 0u);
        BINE_TASK1_CHECK(tracker.RetiredStamp() == s_asc);

        // Rare ring-window overflow fallback & self-healing recovery (`max_active_submits = 8`,
        // `max_entries = 16` with 24 concurrent undecoded submissions):
        tracker.Clear();
        tracker.SetMaxActiveSubmitsForTest(8u);
        tracker.SetMaxEntries(16u);
        std::atomic<u64> ov_counter{0};
        std::vector<u64> ov_stamps;
        for (u64 k = 0; k < 24ull; ++k) {
            const u64 st_k = tracker.AllocateAndReserveStamp(ov_counter, false);
            sample_plan.exported_writes[0].addr = base_va + k * 16ull;
            sample_plan.exported_writes[0].imm = 0x5000ull + k;
            tracker.CommitPlanWrites(st_k, sample_plan);
            ov_stamps.push_back(st_k);
        }
        BINE_TASK1_CHECK(tracker.SubmitOverflowCount() > 0u);
        // While unretired evicted submits/entries exist, conservative hazard check returns true:
        BINE_TASK1_CHECK(tracker.HasOverlappingWrite(base_va + 0x90000ull, 4u));
        u64 last_dseq = 0;
        for (u64 st_k : ov_stamps) {
            last_dseq = tracker.MarkDecoded(st_k);
        }
        tracker.RetireDecodedUpTo(last_dseq);
        BINE_TASK1_CHECK(tracker.PendingCount() == 0u);
        BINE_TASK1_CHECK(!tracker.HasOverlappingWrite(base_va + 0x90000ull, 4u));
        BINE_TASK1_CHECK(tracker.RetiredStamp() == ov_stamps.back());
    }
    SetTrackerRingEnabledForTest(true);

    // Verify 64-slot `AssembledSubmissionPlan` pool reuse, `recycled_ce_ram`, timing skip, and
    // O(1) `LookupCurrentRegValue` parity (`BB_ZERO_CP_PLAN_POOL=1` vs `=0`):
    SetPlanPoolEnabledForTest(true);
    ClearSubmissionPlanPoolForTest();
    BINE_TASK1_CHECK(SubmissionPlanPoolSizeForTest() == 0u);

    auto p1 = AcquireSubmissionPlan();
    BINE_TASK1_CHECK(p1 != nullptr);
    const AssembledSubmissionPlan* raw_ptr = p1.get();

    std::vector<u32> ccb_write;
    EmitPm4(ccb_write, Op::WriteConstRam, {0x40u, 0xDEADBEEFu});

    std::vector<u32> reg_wait_dcb;
    const u32 sh_reg = Bank::Sh + 12u;
    EmitPm4(reg_wait_dcb, Op::SetShReg, {12u, 0xCAFE1234u});
    // Register-space WaitRegMem (`func = 2` Equal, `mem_space = 0`):
    EmitPm4(reg_wait_dcb, Op::WaitRegMem, {2u, sh_reg, 0u, 0xCAFE1234u, 0xFFFFFFFFu, 4u});

    ZeroCpCeState ce{};
    AssembleOptions opts{};
    opts.reject_unmet_waits = true;
    opts.measure_timing = false;
    SetAllowUnmetWaitForTest(false);

    AssembleSubmissionPlan(0x1000000ull, reg_wait_dcb, ccb_write, {}, {}, ce, opts, *p1);
    BINE_TASK1_CHECK(p1->Covered());
    BINE_TASK1_CHECK(p1->assemble_ns == 0ull); // `steady_clock::now()` skipped!
    BINE_TASK1_CHECK(p1->final_ce_ram != nullptr);
    const auto* ce_ram_addr = p1->final_ce_ram.get();
    const std::size_t ops_cap = p1->ops.capacity();
    const std::size_t regs_cap = p1->reg_deltas.capacity();
    const std::size_t sh_cap = p1->mirror_summary.sh_deltas.capacity();
    BINE_TASK1_CHECK(ops_cap > 0u && regs_cap > 0u && sh_cap > 0u);

    ReleaseSubmissionPlan(std::move(p1));
    BINE_TASK1_CHECK(SubmissionPlanPoolSizeForTest() == 1u);

    auto p2 = AcquireSubmissionPlan();
    BINE_TASK1_CHECK(p2.get() == raw_ptr);
    BINE_TASK1_CHECK(p2->ops.capacity() == ops_cap);
    BINE_TASK1_CHECK(p2->reg_deltas.capacity() == regs_cap);
    BINE_TASK1_CHECK(p2->mirror_summary.sh_deltas.capacity() == sh_cap);
    BINE_TASK1_CHECK(p2->final_ce_ram == nullptr && p2->recycled_ce_ram.get() == ce_ram_addr);

    // Second assembly with `WriteConstRam` reuses `recycled_ce_ram` with zero 48 KiB malloc:
    opts.measure_timing = true;
    AssembleSubmissionPlan(0x1000000ull, reg_wait_dcb, ccb_write, {}, {}, ce, opts, *p2);
    BINE_TASK1_CHECK(p2->Covered());
    BINE_TASK1_CHECK(p2->final_ce_ram.get() == ce_ram_addr);

    // Verify `ClearState` invalidates both prior `SetShReg` AND `initial_regs` in `LookupCurrentRegValue`:
    std::vector<u32> init_regs(AssembledSubmissionPlan::kNumGfxRegs, 0u);
    init_regs[sh_reg] = 0xCAFE1234u;
    opts.initial_regs = init_regs.data();
    opts.initial_regs_count = init_regs.size();

    std::vector<u32> clear_then_wait_dcb;
    EmitPm4(clear_then_wait_dcb, Op::SetShReg, {12u, 0xCAFE1234u});
    EmitPm4(clear_then_wait_dcb, Op::ClearState, {0u});
    EmitPm4(clear_then_wait_dcb, Op::WaitRegMem, {2u, sh_reg, 0u, 0xCAFE1234u, 0xFFFFFFFFu, 4u});

    AssembledSubmissionPlan p_pooled{}, p_unpooled{};
    SetPlanPoolEnabledForTest(true);
    AssembleSubmissionPlan(0x1000000ull, clear_then_wait_dcb, {}, {}, {}, ce, opts, p_pooled);
    SetPlanPoolEnabledForTest(false);
    AssembleSubmissionPlan(0x1000000ull, clear_then_wait_dcb, {}, {}, {}, ce, opts, p_unpooled);
    BINE_TASK1_CHECK(!p_pooled.Covered() &&
                     p_pooled.uncovered == UncoveredReason::UnmetWaitLabel);
    BINE_TASK1_CHECK(p_pooled.uncovered == p_unpooled.uncovered);

    SetAllowUnmetWaitForTest(true);
    SetPlanPoolEnabledForTest(true);
    ReleaseSubmissionPlan(std::move(p2));
    ClearSubmissionPlanPoolForTest();
}

// ---------------------------------------------------------------------------
// 3. Node 1.4: LSD Radix Sort + 4-way 4096-slot ring-arena memo (`shader_hle.cpp`)
// ---------------------------------------------------------------------------
void TestNode4CopyHleRadixSortAndRingMemo() {
    using Range = std::pair<unsigned long long, unsigned long long>;
    struct CopyControlPod {
        u32 dst_idx;
        u32 src_idx;
        u32 end;
    };

    std::mt19937_64 rng{0xC0FFEE2026ULL};

    const std::array<u64, 4> base_vas{
        0x0000100000ull,
        0x1042C00000ull, // > 65 GiB PS4 Direct Memory
        0x7F0000000000ull,
        0xFFFF00000000ull,
    };
    for (u64 base : base_vas) {
        for (u64 gap : {0ull, 64ull, 256ull}) {
            std::vector<Range> input;
            input.emplace_back(1234ull, 5678ull); // Prefix before `first = 1` must remain untouched!
            for (int i = 0; i < 512; ++i) {
                // Alternate high/low offsets to guarantee `runs > 200 >> 34`:
                const u64 spread = (i & 1) ? ((rng() & 0x3FFFFFFFFFull)) : ((rng() & 0xFFFFull));
                const unsigned long long b = base + spread;
                const unsigned long long len = 16ull + (rng() & 0x3FFull);
                input.emplace_back(b, b + len);
                if ((i % 7) == 0) {
                    input.emplace_back(b, b + len * 2ull);
                    input.emplace_back(b + len / 2ull, b + len * 3ull);
                }
            }

            std::vector<Range> got_radix = input;
            std::vector<Range> got_std = input;

            {
                ScopedEnv sw("BB_COPY_HLE_RADIX_MEMO", "1");
                BINE_TASK1_CHECK(Vulkan::CopyHleTest::IsRadixMemoEnabledForTest());
                Vulkan::CopyHleTest::MergeRangesForTest(got_radix, 1u, gap);
            }
            {
                ScopedEnv sw("BB_COPY_HLE_RADIX_MEMO", "0");
                BINE_TASK1_CHECK(!Vulkan::CopyHleTest::IsRadixMemoEnabledForTest());
                Vulkan::CopyHleTest::MergeRangesForTest(got_std, 1u, gap);
            }
            BINE_TASK1_CHECK(got_radix == got_std);
        }
    }

    // `BuildRanges` across >4096 unique keys (6,000 keys) & >65,536 arena elements wrapping the
    // 65,536-slot circular arena multiple times without `.clear()`, crash, or stale corruption:
    Vulkan::CopyHleTest::ResetMemoForTest();
    ScopedEnv memo_on("BB_COPY_HLE_RADIX_MEMO", "1");

    std::vector<std::vector<CopyControlPod>> all_controls(6000);
    for (std::size_t k = 0; k < all_controls.size(); ++k) {
        auto& ctl = all_controls[k];
        ctl.resize(80u);
        for (u32 g = 0; g < 80u; ++g) {
            const u32 idx = ((80u - g) * 37u + static_cast<u32>(k * 13u)) & 0xFFFFu;
            ctl[g] = CopyControlPod{idx * 4u, idx * 2u, (g & 3u)};
        }
        std::vector<Range> out_cached;
        Vulkan::CopyHleTest::BuildRangesForTest(
            out_cached, ctl.data(), static_cast<u32>(ctl.size()), true,
            0x1080000000ull + u64(k) * 0x1000ull, 16ull, 256ull);

        std::vector<Range> out_hit;
        Vulkan::CopyHleTest::BuildRangesForTest(
            out_hit, ctl.data(), static_cast<u32>(ctl.size()), true,
            0x1080000000ull + u64(k) * 0x1000ull, 16ull, 256ull);
        BINE_TASK1_CHECK(out_hit == out_cached);
    }

    for (std::size_t k : {std::size_t{0}, std::size_t{1}, std::size_t{17}, std::size_t{2048},
                          std::size_t{5998}, std::size_t{5999}}) {
        const auto& ctl = all_controls[k];
        std::vector<Range> got_arena, got_ref;
        {
            ScopedEnv sw("BB_COPY_HLE_RADIX_MEMO", "1");
            Vulkan::CopyHleTest::BuildRangesForTest(
                got_arena, ctl.data(), static_cast<u32>(ctl.size()), true,
                0x1080000000ull + u64(k) * 0x1000ull, 16ull, 256ull);
        }
        {
            ScopedEnv sw("BB_COPY_HLE_RADIX_MEMO", "0");
            Vulkan::CopyHleTest::ResetMemoForTest();
            Vulkan::CopyHleTest::BuildRangesForTest(
                got_ref, ctl.data(), static_cast<u32>(ctl.size()), true,
                0x1080000000ull + u64(k) * 0x1000ull, 16ull, 256ull);
        }
        BINE_TASK1_CHECK(got_arena == got_ref);
    }
}

// ---------------------------------------------------------------------------
// 4. Node 1.5A: `V2ReadyReads` (`BB_V2_READY_CHUNK_TICKS=1` vs `=0`)
// ---------------------------------------------------------------------------
struct MockTimelineSem {
    u64 refreshed_tick = 0;
    u32 refresh_calls = 0;
};

u64 MockSemRefreshFn(void* ctx) noexcept {
    auto* m = static_cast<MockTimelineSem*>(ctx);
    ++m->refresh_calls;
    return m->refreshed_tick;
}

void TestNode5V2ReadyReadsChunkTicks() {
    namespace RR = Vulkan::V2ReadyReads;
    namespace TA = Vulkan::V2ReadyReads::TestApi;

    RR::SetChunkTicksEnabledForTest(1);
    BINE_TASK1_CHECK(RR::ChunkTicksEnabled());
    TA::ResetForTest();

    const VAddr read_va = 0x10400200ull;
    TA::NoteReadRange(read_va, 0x400ull, 25ull);
    TA::NoteReadRange(read_va + 0x100ull, 0x100ull, 25ull);

    MockTimelineSem sem{};

    // 1) Miss in a different 64 KiB chunk (`0x1041`): returns 0 WITHOUT calling Refresh()!
    sem = {10ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(10ull, &MockSemRefreshFn, &sem, 0x10410000ull, 256ull) == 0ull);
    BINE_TASK1_CHECK(sem.refresh_calls == 0u);

    // 2) `newest <= known_done` (`25 <= 25`): lock-free fast path returns 0 WITHOUT Refresh()!
    sem = {25ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(25ull, &MockSemRefreshFn, &sem, read_va, 256ull) == 0ull);
    BINE_TASK1_CHECK(sem.refresh_calls == 0u);

    // 3) `newest > known_done` (`25 > 20`), `Refresh()` advances GPU tick to `26 >= 25` -> `0`:
    sem = {26ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(20ull, &MockSemRefreshFn, &sem, read_va, 256ull) == 0ull);
    BINE_TASK1_CHECK(sem.refresh_calls == 1u);

    // 4) `newest > known_done` (`25 > 20`) AND `refreshed_done == 22 < 25`:
    sem = {22ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(20ull, &MockSemRefreshFn, &sem, read_va + 0x100ull, 64ull) == 25ull);
    BINE_TASK1_CHECK(sem.refresh_calls == 1u);
    sem = {22ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(20ull, &MockSemRefreshFn, &sem, 0x10408000ull, 128ull) == 0ull);
    BINE_TASK1_CHECK(sem.refresh_calls == 1u);

    // 5) 64-bit V# `num_records * stride > 4 GiB` (`0x10000100 * 16 = 0x100001000 > 16_MB`):
    const VAddr vsharp_base = 0x20000000ull;
    const u32 stride16 = 16u;
    const std::array<u32, 4> huge_vsharp{
        static_cast<u32>(vsharp_base),
        static_cast<u32>((vsharp_base >> 32) & 0xFFu) | (stride16 << 16),
        0x10000100u,
        0u,
    };
    BINE_TASK1_CHECK(!TA::NoteVSharpWords(huge_vsharp, 40ull));
    BINE_TASK1_CHECK(TA::UnboundedLargeCount() == 1ull);
    BINE_TASK1_CHECK(TA::UnknownTickValue() == 40ull);
    sem = {30ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(30ull, &MockSemRefreshFn, &sem, 0x30000000ull, 64ull) == 40ull);

    // 6) Clean rollback `BB_V2_READY_CHUNK_TICKS=0`:
    RR::SetChunkTicksEnabledForTest(0);
    BINE_TASK1_CHECK(!RR::ChunkTicksEnabled());
    TA::ResetForTest();
    TA::NoteReadRange(0x18000000ull, 512ull, 15ull);
    sem = {10ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(10ull, &MockSemRefreshFn, &sem, 0x18000000ull, 64ull) == 15ull);
    BINE_TASK1_CHECK(
        TA::NewestOverMock(10ull, &MockSemRefreshFn, &sem, 0x19000000ull, 64ull) == 0ull);
    sem = {15ull, 0u};
    BINE_TASK1_CHECK(
        TA::NewestOverMock(15ull, &MockSemRefreshFn, &sem, 0x18000000ull, 64ull) == 0ull);

    RR::SetChunkTicksEnabledForTest(-1);
    TA::ResetForTest();
}

// ---------------------------------------------------------------------------
// 5. Node 1.5B & 1.5C: `IsMappedFast` (`BB_MAPPED_RANGE_CACHE`) & `ChunkEpoch` gate
// ---------------------------------------------------------------------------
struct MockGuestMapState {
    u64 mapped_lo = 0;
    u64 mapped_hi = 0;
    u64 generation = 2;
    bool return_null_gen = false;
    u64 is_mapped_calls = 0;
    int trap_covered = 0;
    BineGuestRangeCallback bump_hook = nullptr;
} g_mock_map;

int MockIsMapped(std::uint64_t addr, std::uint64_t size) {
    ++g_mock_map.is_mapped_calls;
    if (size == 0u) {
        return 1;
    }
    const u64 hi = addr + size;
    if (hi < addr) {
        return 0;
    }
    return (addr >= g_mock_map.mapped_lo && hi <= g_mock_map.mapped_hi) ? 1 : 0;
}

const std::uint64_t* MockMemGen() {
    return g_mock_map.return_null_gen ? nullptr : &g_mock_map.generation;
}

int MockTrapCovered(std::uint64_t, std::uint64_t) {
    return g_mock_map.trap_covered;
}

void MockSetChunkBumpHook(BineGuestRangeCallback hook) {
    g_mock_map.bump_hook = hook;
}

void TestNode5IsMappedFastAndChunkEpochGate() {
    BineGuestMemoryOps mem_ops{};
    bine_guest_memory_ops_init(&mem_ops);
    mem_ops.is_mapped = &MockIsMapped;
    mem_ops.memory_generation = &MockMemGen;
    mem_ops.trap_covered = &MockTrapCovered;
    mem_ops.set_chunk_bump_hook = &MockSetChunkBumpHook;
    BineHost::RegisterGuestMemory(&mem_ops);

    Vulkan::V2BindTables::ResetMappedRangeCacheForTest();
    ScopedEnv cache_on("BB_MAPPED_RANGE_CACHE", "1");

    // 1) Mapped 64 MiB Direct Memory region `[0x1040000000, 0x1044000000)` at even `generation = 2`:
    g_mock_map.mapped_lo = 0x1040000000ull;
    g_mock_map.mapped_hi = 0x1044000000ull;
    g_mock_map.generation = 2ull;
    g_mock_map.return_null_gen = false;
    g_mock_map.is_mapped_calls = 0ull;

    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040001000ull, 64u));
    BINE_TASK1_CHECK(g_mock_map.is_mapped_calls == 1ull);

    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1041500000ull, 128u));
    BINE_TASK1_CHECK(g_mock_map.is_mapped_calls == 2ull);

    // 1,000 scattered + page-straddling queries across `[0x1040000000, 0x1042000000)` -> 0 calls!
    for (u32 step = 0; step < 1000u; ++step) {
        const VAddr va = 0x1040000FF0ull + u64(step) * 0x7FF0ull;
        BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(va, 64u));
    }
    BINE_TASK1_CHECK(g_mock_map.is_mapped_calls == 2ull);

    BINE_TASK1_CHECK(!Vulkan::V2BindTables::QueryIsMappedFast(0x1050000000ull, 32u));

    // 2) Instant invalidation when `memory_generation` advances (`2 -> 4`) and region shrinks:
    g_mock_map.mapped_hi = 0x1040800000ull;
    g_mock_map.generation = 4ull;
    BINE_TASK1_CHECK(!Vulkan::V2BindTables::QueryIsMappedFast(0x1041500000ull, 32u));
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 32u));

    // 3) `memory_generation == 0`, odd `generation == 5`, and `nullptr`: MUST NOT cache across calls!
    g_mock_map.generation = 0ull;
    const u64 before_zero = g_mock_map.is_mapped_calls;
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 16u));
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 16u));
    BINE_TASK1_CHECK(g_mock_map.is_mapped_calls == before_zero + 2ull);

    g_mock_map.generation = 5ull;
    const u64 before_odd = g_mock_map.is_mapped_calls;
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 16u));
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 16u));
    BINE_TASK1_CHECK(g_mock_map.is_mapped_calls == before_odd + 2ull);

    g_mock_map.return_null_gen = true;
    const u64 before_null = g_mock_map.is_mapped_calls;
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 16u));
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 16u));
    BINE_TASK1_CHECK(g_mock_map.is_mapped_calls == before_null + 2ull);
    g_mock_map.return_null_gen = false;
    g_mock_map.generation = 6ull;

    // 4) Rollback `BB_MAPPED_RANGE_CACHE=0`:
    cache_on.Set("0");
    Vulkan::V2BindTables::ResetMappedRangeCacheForTest();
    BINE_TASK1_CHECK(Vulkan::V2BindTables::QueryIsMappedFast(0x1040100000ull, 16u));

    // 5) `BbMem::ChunkEpoch` runtime bump deduplication (`BB_CHUNK_EPOCH_GATE=1`):
    BbMem::ChunkEpoch::Init();
    BINE_TASK1_CHECK(BbMem::ChunkEpoch::table != nullptr && g_mock_map.bump_hook != nullptr);
    const VAddr chunk_va = 0x104020000ull;
    g_mock_map.trap_covered = 0;
    const u64 d0 = BbMem::ChunkEpoch::Digest(chunk_va, 64u);
    for (int i = 0; i < 32; ++i) {
        g_mock_map.bump_hook(chunk_va, 64u);
    }
    const u64 d1 = BbMem::ChunkEpoch::Digest(chunk_va, 64u);
    BINE_TASK1_CHECK(d1 == d0 + 1ull);

    BbMem::ChunkEpoch::BeginTrapChange();
    g_mock_map.bump_hook(chunk_va, 64u);
    BbMem::ChunkEpoch::EndTrapChange();
    const u64 d2 = BbMem::ChunkEpoch::Digest(chunk_va, 64u);
    BINE_TASK1_CHECK(d2 == d1 + 1ull);
}

} // namespace

int main() {
    TestNode1EnvOpsAndModuleKeyCache();
    TestNode3ZeroCpRingAndPlanPool();
    TestNode4CopyHleRadixSortAndRingMemo();
    TestNode5V2ReadyReadsChunkTicks();
    TestNode5IsMappedFastAndChunkEpochGate();
    std::printf("PASS: task1-sys-sync-zerocp-test\n");
    return 0;
}
