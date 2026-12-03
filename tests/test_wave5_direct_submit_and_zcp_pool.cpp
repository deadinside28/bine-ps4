// SPDX-License-Identifier: GPL-3.0-or-later
// Wave 5 Task 1 unit tests:
//   1. Lock-free SPSC DirectSubmitBatchRing + DirectSubmitPool 100 000-batch stress test
//   2. DirectSubmitBatch lifecycle & Vulkan command-pool reset ordering/thread invariants
//   3. External primary command buffer (`extra_primary_cbs`) strict submission order
//   4. Zero-CP SegmentAccumulator & LookupCurrentRegValue parity (`BB_ZCP_COMPACT_ACCUM=1` vs `=0`)
//      plus O(dirty cache lines) Clear() verification
//   5. Environment flag defaults & overrides (`BB_VK_DIRECT_SUBMIT` default 0,
//      `BB_ZCP_COMPACT_ACCUM` default 1)

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <thread>
#include <vector>

#include "cp/zero_cp_assembler.h"
#include "gcn/regs.h"
#include "render/direct_submit_batch.h"
#include "shim/bb_env.h"

namespace {

[[nodiscard]] vk::CommandBuffer MakeFakeCmdBuf(std::uintptr_t tag) noexcept {
    return vk::CommandBuffer{reinterpret_cast<VkCommandBuffer>(tag)};
}

[[nodiscard]] vk::CommandPool MakeFakeCmdPool(std::uintptr_t tag) noexcept {
    return vk::CommandPool{reinterpret_cast<VkCommandPool>(tag)};
}

// ---------------------------------------------------------------------------
// 1. SPSC DirectSubmitBatchRing + DirectSubmitPool 100 000-batch stress test
// ---------------------------------------------------------------------------
void TestSpscRingAndPoolStress() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitBatchRing;
    using Vulkan::DirectSubmitHooks;
    using Vulkan::DirectSubmitPool;

    static_assert(DirectSubmitBatchRing::kCapacity == 32u);

    // 1A: Deterministic boundary checks (empty, full, wrap-around).
    {
        DirectSubmitBatchRing ring;
        std::array<DirectSubmitBatch, 33> dummy{};
        DirectSubmitBatch* out = nullptr;
        assert(ring.Empty());
        assert(ring.Size() == 0u);
        assert(!ring.TryPop(out));

        for (u32 i = 0; i < DirectSubmitBatchRing::kCapacity; ++i) {
            dummy[i].batch_seq = i + 1u;
            assert(ring.TryPush(&dummy[i]));
        }
        assert(!ring.Empty());
        assert(ring.Size() == DirectSubmitBatchRing::kCapacity);
        assert(!ring.TryPush(&dummy[32]));

        for (u32 i = 0; i < DirectSubmitBatchRing::kCapacity; ++i) {
            assert(ring.TryPop(out));
            assert(out == &dummy[i]);
            assert(out->batch_seq == i + 1u);
        }
        assert(ring.Empty());
        assert(!ring.TryPop(out));
    }

    // 1B: Raw SPSC ring multithreaded stress test (100 000 batches, FIFO, no loss/duplication).
    {
        constexpr u64 kTotalBatches = 100'000ull;
        constexpr std::size_t kSlotWindow = 64u;
        DirectSubmitBatchRing submit_ring;
        DirectSubmitBatchRing return_ring;
        std::array<DirectSubmitBatch, kSlotWindow> slots{};
        for (std::size_t i = 0; i < kSlotWindow; ++i) {
            slots[i].pool_index = static_cast<u32>(i);
        }

        std::atomic<u64> consumed_count{0};
        std::thread consumer([&] {
            u64 expected_seq = 1ull;
            while (expected_seq <= kTotalBatches) {
                DirectSubmitBatch* b = nullptr;
                if (!submit_ring.TryPop(b)) {
                    std::this_thread::yield();
                    continue;
                }
                assert(b != nullptr);
                assert(b->batch_seq == expected_seq);
                assert(b->timeline_tick == expected_seq * 7ull);
                ++expected_seq;
                consumed_count.fetch_add(1u, std::memory_order_relaxed);
                while (!return_ring.TryPush(b)) {
                    std::this_thread::yield();
                }
            }
        });

        for (std::size_t i = 0; i < DirectSubmitBatchRing::kCapacity; ++i) {
            assert(return_ring.TryPush(&slots[i]));
        }

        for (u64 seq = 1ull; seq <= kTotalBatches; ++seq) {
            DirectSubmitBatch* b = nullptr;
            while (!return_ring.TryPop(b)) {
                std::this_thread::yield();
            }
            b->batch_seq = seq;
            b->timeline_tick = seq * 7ull;
            while (!submit_ring.TryPush(b)) {
                std::this_thread::yield();
            }
            if ((seq & 0x3FFFull) == 0ull) {
                std::this_thread::yield();
            }
        }

        consumer.join();
        assert(consumed_count.load(std::memory_order_relaxed) == kTotalBatches);
        assert(submit_ring.Empty());
    }

    // 1C: Full DirectSubmitPool SPSC + wakeup + Drain + Shutdown stress test (100 000 batches).
    {
        constexpr u64 kTotalPoolBatches = 100'000ull;
        std::atomic<u64> completed_gpu_tick{0};
        std::atomic<u64> expected_submit_seq{1};

        DirectSubmitHooks hooks{};
        hooks.reset_pool = [](DirectSubmitBatch&) {};
        hooks.submit_batch = [&](DirectSubmitBatch& b) {
            const u64 exp = expected_submit_seq.fetch_add(1u, std::memory_order_relaxed);
            assert(b.batch_seq == exp);
            assert(b.timeline_tick == exp);
            completed_gpu_tick.store(b.timeline_tick, std::memory_order_release);
        };
        hooks.query_completed_tick = [&]() -> u64 {
            return completed_gpu_tick.load(std::memory_order_acquire);
        };
        hooks.wait_for_tick = [&](u64 t) {
            while (completed_gpu_tick.load(std::memory_order_acquire) < t) {
                std::this_thread::yield();
            }
        };

        DirectSubmitPool pool{std::move(hooks)};
        for (u64 seq = 1ull; seq <= kTotalPoolBatches; ++seq) {
            DirectSubmitBatch* b = pool.AcquireFreeBatch();
            assert(b != nullptr);
            b->batch_seq = seq;
            b->timeline_tick = seq;
            pool.EnqueueSubmit(b);

            // Periodically pause producer so bb:VkSubmit enters sleep and tests wakeup path.
            if (seq == 25'000ull || seq == 50'000ull || seq == 75'000ull) {
                pool.Drain();
                std::this_thread::sleep_for(std::chrono::microseconds(300));
            }
        }

        pool.Drain();
        assert(pool.PendingBatchCount() == 0u);
        assert(pool.SubmittedBatchCount() == kTotalPoolBatches);
        assert(pool.RetiredBatchCount() == kTotalPoolBatches);
        assert(pool.LastRetiredTick() == kTotalPoolBatches);
        assert(pool.FreeBatchCount() == Vulkan::kBatchPoolSize);

        pool.Shutdown();
        // Idempotent second Shutdown():
        pool.Shutdown();
    }
}

// ---------------------------------------------------------------------------
// 2. DirectSubmitBatch lifecycle (mock ResetPool / Submit / WaitTick)
// ---------------------------------------------------------------------------
void TestDirectSubmitBatchLifecycleInvariants() {
    using Vulkan::DirectSubmitBatch;
    using Vulkan::DirectSubmitHooks;
    using Vulkan::DirectSubmitPool;
    using Vulkan::kBatchPoolSize;

    constexpr u64 kTestBatches = 2'048ull;
    const std::thread::id producer_tid = std::this_thread::get_id();

    std::atomic<u64> submitted_gpu_tick{0};
    std::atomic<u64> completed_gpu_tick{0};
    std::atomic<bool> stop_gpu_sim{false};

    std::array<std::atomic<u64>, kBatchPoolSize> slot_last_submitted_tick{};
    std::array<std::atomic<u64>, kBatchPoolSize> slot_last_cleanup_tick{};
    std::atomic<u64> reset_calls{0};
    std::atomic<u64> cleanup_calls{0};

    // Asynchronous mock GPU execution thread lagging slightly behind queue submissions so all
    // 16 DirectSubmitBatch slots stay in flight and exercise timeline waits before pool reset.
    std::thread mock_gpu([&] {
        while (!stop_gpu_sim.load(std::memory_order_acquire)) {
            const u64 sub = submitted_gpu_tick.load(std::memory_order_acquire);
            const u64 cur = completed_gpu_tick.load(std::memory_order_relaxed);
            if (cur < sub) {
                const u64 step = std::min<u64>(sub, cur + 3ull);
                completed_gpu_tick.store(step, std::memory_order_release);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(25));
        }
        completed_gpu_tick.store(submitted_gpu_tick.load(std::memory_order_acquire),
                                 std::memory_order_release);
    });

    DirectSubmitPool pool;
    for (u32 i = 0; i < kBatchPoolSize; ++i) {
        pool.BatchAt(i).InitHandles(i, MakeFakeCmdPool(0xA000u + i),
                                    MakeFakeCmdBuf(0xB000u + i * 2u),
                                    MakeFakeCmdBuf(0xB000u + i * 2u + 1u));
    }

    DirectSubmitHooks hooks{};
    hooks.reset_pool = [&](DirectSubmitBatch& b) {
        // VUID-vkResetCommandPool-commandPool-00040:
        // 1) Strictly on producer thread (never on bb:VkSubmit!).
        assert(std::this_thread::get_id() == producer_tid);
        assert(std::this_thread::get_id() != pool.WorkerThreadId());
        // 2) Never before the GPU has completed `timeline_tick` of the batch's last submit!
        const u64 last_tick = slot_last_submitted_tick[b.pool_index].load(std::memory_order_acquire);
        const u64 gpu_done = completed_gpu_tick.load(std::memory_order_acquire);
        assert(last_tick != 0ull);
        assert(gpu_done >= last_tick);
        // 3) Deferred cleanups for that tick must have already executed upon retirement.
        assert(slot_last_cleanup_tick[b.pool_index].load(std::memory_order_acquire) == last_tick);
        reset_calls.fetch_add(1u, std::memory_order_relaxed);
    };
    hooks.submit_batch = [&](DirectSubmitBatch& b) {
        assert(std::this_thread::get_id() == pool.WorkerThreadId());
        assert(std::this_thread::get_id() != producer_tid);
        slot_last_submitted_tick[b.pool_index].store(b.timeline_tick, std::memory_order_release);
        submitted_gpu_tick.store(b.timeline_tick, std::memory_order_release);
    };
    hooks.query_completed_tick = [&]() -> u64 {
        return completed_gpu_tick.load(std::memory_order_acquire);
    };
    hooks.wait_for_tick = [&](u64 target_tick) {
        assert(std::this_thread::get_id() == pool.WorkerThreadId());
        while (completed_gpu_tick.load(std::memory_order_acquire) < target_tick) {
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    };

    pool.Start(std::move(hooks));

    for (u64 tick = 1ull; tick <= kTestBatches; ++tick) {
        DirectSubmitBatch* b = pool.AcquireFreeBatch();
        assert(b != nullptr);
        assert(!b->pre_used);
        assert(!b->main_open);
        assert(b->extra_primary_cbs.empty());

        const u32 slot = b->pool_index;
        (void)b->EnsureMainOpen(
            [](vk::CommandPool) { return MakeFakeCmdBuf(0xF000u); },
            [](vk::CommandBuffer) {});
        (void)b->Finalize([](vk::CommandBuffer) {}, [](vk::CommandBuffer) {});

        b->timeline_tick = tick;
        b->batch_seq = tick;
        b->deferred_cleanups.push_back([&, slot, tick] {
            assert(completed_gpu_tick.load(std::memory_order_acquire) >= tick);
            slot_last_cleanup_tick[slot].store(tick, std::memory_order_release);
            cleanup_calls.fetch_add(1u, std::memory_order_relaxed);
        });
        pool.EnqueueSubmit(b);
    }

    pool.Drain();
    pool.Shutdown();
    stop_gpu_sim.store(true, std::memory_order_release);
    mock_gpu.join();

    assert(cleanup_calls.load(std::memory_order_relaxed) == kTestBatches);
    // All 16 slots were acquired for 2048 batches => 2048 - 16 = 2032 pool resets on recycle.
    assert(reset_calls.load(std::memory_order_relaxed) == kTestBatches - kBatchPoolSize);
}

// ---------------------------------------------------------------------------
// 3. extra_primary_cbs strict submission order preservation
// ---------------------------------------------------------------------------
void TestExtraPrimaryCbsOrdering() {
    using Vulkan::DirectSubmitBatch;

    DirectSubmitBatch batch{};
    const vk::CommandPool pool = MakeFakeCmdPool(0x5001u);
    const vk::CommandBuffer pre_cb = MakeFakeCmdBuf(0x1001u);
    const vk::CommandBuffer main_cb0 = MakeFakeCmdBuf(0x2001u);
    const vk::CommandBuffer ext_cb0 = MakeFakeCmdBuf(0x3001u);
    const vk::CommandBuffer ext_cb1 = MakeFakeCmdBuf(0x3002u);
    const vk::CommandBuffer ext_cb2 = MakeFakeCmdBuf(0x3003u);

    batch.InitHandles(0u, pool, pre_cb, main_cb0);

    std::uintptr_t next_cont_id = 0x2002u;
    std::vector<vk::CommandBuffer> begun_cbs;
    std::vector<vk::CommandBuffer> ended_cbs;

    const auto alloc_cont = [&](vk::CommandPool p) {
        assert(p == pool);
        return MakeFakeCmdBuf(next_cont_id++);
    };
    const auto begin_cb = [&](vk::CommandBuffer cb) { begun_cbs.push_back(cb); };
    const auto end_cb = [&](vk::CommandBuffer cb) { ended_cbs.push_back(cb); };

    // Case 3A: pre_cmdbuf -> main_cmdbuf(0) -> extra_primary_cbs -> main_cmdbuf(1)
    assert(batch.EnsurePreOpen(begin_cb) == pre_cb);
    assert(batch.EnsureMainOpen(alloc_cont, begin_cb) == main_cb0);

    const std::array<vk::CommandBuffer, 3> ext_group_a{ext_cb0, vk::CommandBuffer{}, ext_cb1};
    batch.AppendExternalPrimaryCommandBuffers(ext_group_a, end_cb);
    assert(!batch.main_open);
    assert(ended_cbs.size() == 1u && ended_cbs[0] == main_cb0);

    const vk::CommandBuffer main_cb1 = batch.EnsureMainOpen(alloc_cont, begin_cb);
    assert(main_cb1 == MakeFakeCmdBuf(0x2002u));
    assert(batch.main_open);

    const auto submitted_a = batch.Finalize(end_cb, end_cb);
    assert(submitted_a.size() == 5u);
    assert(submitted_a[0] == pre_cb);
    assert(submitted_a[1] == main_cb0);
    assert(submitted_a[2] == ext_cb0);
    assert(submitted_a[3] == ext_cb1);
    assert(submitted_a[4] == main_cb1);

    // Case 3B: Pool reset reuses already-allocated continuation CBs without reallocating,
    // and preserves multiple interleaved external CB groups without pre_cmdbuf.
    batch.PrepareAfterPoolReset();
    begun_cbs.clear();
    ended_cbs.clear();
    const std::uintptr_t alloc_before = next_cont_id;

    assert(batch.EnsureMainOpen(alloc_cont, begin_cb) == main_cb0);
    batch.AppendExternalPrimaryCommandBuffers(std::span<const vk::CommandBuffer>{&ext_cb0, 1u},
                                              end_cb);
    const vk::CommandBuffer reused_cont = batch.EnsureMainOpen(alloc_cont, begin_cb);
    assert(reused_cont == main_cb1);
    assert(next_cont_id == alloc_before); // Zero new primary CB allocations after reset!

    batch.AppendExternalPrimaryCommandBuffers(std::span<const vk::CommandBuffer>{&ext_cb2, 1u},
                                              end_cb);
    const auto submitted_b = batch.Finalize(end_cb, end_cb);
    assert(submitted_b.size() == 4u);
    assert(submitted_b[0] == main_cb0);
    assert(submitted_b[1] == ext_cb0);
    assert(submitted_b[2] == main_cb1);
    assert(submitted_b[3] == ext_cb2);
}

// ---------------------------------------------------------------------------
// 4. SegmentAccumulator & LookupCurrentRegValue (BB_ZCP_COMPACT_ACCUM=1 vs =0)
// ---------------------------------------------------------------------------
void AssertSegmentClean(const BbCp::ZeroCp::SegmentAccumulator& seg) {
    assert(seg.dirty_lines[0] == 0ull);
    assert(seg.dirty_lines[1] == 0ull);
    for (std::uint64_t mask : seg.known) {
        assert(mask == 0ull);
    }
    assert(seg.overflow_regs.empty());
    assert(!seg.HasPendingRegs());
}

void TestSegmentAccumulatorAndLookupParity() {
    using namespace BbCp;
    using namespace BbCp::ZeroCp;

    // 4A: Verify CompactRegIndex <-> CompactWordToPm4 bijection for all mapped words in 0..0xCFFF.
    for (std::uint32_t w = 0; w < Gcn::kRawNumRegs; ++w) {
        const std::uint32_t c_idx = Gcn::CompactRegIndex(w);
        assert(c_idx < Gcn::kCompactNumWords);
        if (c_idx >= Gcn::kCompactShGfxBase) {
            assert(Gcn::CompactWordToPm4(c_idx) == w);
        } else {
            assert(Gcn::CompactWordToPm4(c_idx) == 0u);
        }
    }

    // 4B: Verify single-line dirty marking and O(dirty_lines) Clear() precision.
    {
        SegmentAccumulator seg;
        seg.ResetMode(0u, 0u, nullptr, nullptr, true);
        AssertSegmentClean(seg);

        constexpr std::uint32_t kCtxReg = 0xA042u;
        const std::uint32_t c_idx = Gcn::CompactRegIndex(kCtxReg);
        assert(c_idx >= Gcn::kCompactShGfxBase);
        const std::uint32_t expected_line = c_idx >> 4;

        seg.WriteReg(kCtxReg, 0xDEADBEEFu);
        assert(seg.dirty_lines[expected_line >> 6] == (1ull << (expected_line & 63u)));
        assert(seg.dirty_lines[1u - (expected_line >> 6)] == 0ull);
        assert(std::popcount(seg.dirty_lines[0]) + std::popcount(seg.dirty_lines[1]) == 1);

        AssembledSubmissionPlan empty_plan{};
        AssembleOptions empty_opts{};
        std::uint32_t looked_up = 0u;
        assert(LookupCurrentRegValue(kCtxReg, seg, empty_plan, empty_opts, looked_up));
        assert(looked_up == 0xDEADBEEFu);

        seg.Clear();
        AssertSegmentClean(seg);
        assert(!LookupCurrentRegValue(kCtxReg, seg, empty_plan, empty_opts, looked_up));
    }

    // 4C: Randomized fuzz comparison of BB_ZCP_COMPACT_ACCUM=1 vs =0 across SH, Context, Uconfig,
    // aliasing unmapped/unknown MMIO (< 64 compact sink), out-of-range MMIO, range writes,
    // segment flushes, Clear(), and OnClearState().
    {
        std::mt19937_64 rng{0x57415645355F5431ull};
        std::vector<std::uint32_t> initial_regs(AssembledSubmissionPlan::kNumGfxRegs);
        for (std::size_t i = 0; i < initial_regs.size(); ++i) {
            initial_regs[i] = static_cast<std::uint32_t>(0x80000000u ^ (i * 2654435761u));
        }

        const auto pick_random_reg = [&]() -> std::uint32_t {
            const std::uint32_t bucket = static_cast<std::uint32_t>(rng() % 7u);
            switch (bucket) {
            case 0: // SH Graphics (0x2C00..0x2D7F)
                return 0x2C00u + static_cast<std::uint32_t>(rng() % 384u);
            case 1: // SH Compute (0x2E00..0x2E7F)
                return 0x2E00u + static_cast<std::uint32_t>(rng() % 128u);
            case 2: // Context (0xA000..0xA3BF)
                return 0xA000u + static_cast<std::uint32_t>(rng() % 960u);
            case 3: // Uconfig Low (0xC000..0xC07F)
                return 0xC000u + static_cast<std::uint32_t>(rng() % 128u);
            case 4: // Uconfig VGT (0xC200..0xC27F)
                return 0xC200u + static_cast<std::uint32_t>(rng() % 128u);
            case 5: { // Unknown / unmapped MMIO including deliberate sink-offset aliases!
                static constexpr std::array<std::uint32_t, 12> kUnknownAliases{
                    0x0010u, 0x2010u, 0x2050u, 0x2BFFu, 0x2D85u, 0x2F10u,
                    0x9FF0u, 0xA3C5u, 0xA410u, 0xC090u, 0xC110u, 0xCFEEu,
                };
                if ((rng() & 1u) != 0u) {
                    return kUnknownAliases[rng() % kUnknownAliases.size()];
                }
                return static_cast<std::uint32_t>(rng() % AssembledSubmissionPlan::kNumGfxRegs);
            }
            default: // Out-of-bounds MMIO (>= 0xD000) + RMW special regs
                if ((rng() & 1u) != 0u) {
                    return (rng() & 2u) != 0u ? Reg::VgtDmaBaseHi : Reg::CpStrmoutCntl;
                }
                return 0xD000u + static_cast<std::uint32_t>(rng() % 256u);
            }
        };

        SegmentAccumulator seg_compact;
        SegmentAccumulator seg_legacy_shadow;
        SegmentAccumulator seg_legacy_noshadow;
        CompactRegShadow compact_shadow;
        SubmissionRegShadow legacy_shadow;

        AssembledSubmissionPlan plan_compact;
        AssembledSubmissionPlan plan_legacy_shadow;
        AssembledSubmissionPlan plan_legacy_noshadow;

        for (u32 trial = 0; trial < 250u; ++trial) {
            const bool provide_initial = (trial % 3u) != 0u;
            AssembleOptions opts{};
            opts.initial_regs = provide_initial ? initial_regs.data() : nullptr;
            opts.initial_regs_count = provide_initial ? initial_regs.size() : 0u;

            const auto init_vgt = static_cast<std::uint32_t>(rng());
            const auto init_strm = static_cast<std::uint32_t>(rng());

            plan_compact.ResetKeepCapacity();
            plan_legacy_shadow.ResetKeepCapacity();
            plan_legacy_noshadow.ResetKeepCapacity();

            seg_compact.ResetMode(init_vgt, init_strm, &compact_shadow, nullptr, true);
            seg_legacy_shadow.ResetMode(init_vgt, init_strm, nullptr, &legacy_shadow, false);
            seg_legacy_noshadow.ResetMode(init_vgt, init_strm, nullptr, nullptr, false);
            AssertSegmentClean(seg_compact);

            std::vector<std::uint32_t> probe_regs;
            probe_regs.reserve(128u);
            probe_regs.push_back(0x0010u);
            probe_regs.push_back(0x2010u);
            probe_regs.push_back(0xA410u);
            probe_regs.push_back(Reg::VgtDmaBaseHi);
            probe_regs.push_back(Reg::CpStrmoutCntl);

            for (u32 step = 0; step < 120u; ++step) {
                const u32 action = static_cast<u32>(rng() % 100u);
                if (action < 55u) {
                    const std::uint32_t reg = pick_random_reg();
                    const auto val = static_cast<std::uint32_t>(rng());
                    seg_compact.WriteReg(reg, val);
                    seg_legacy_shadow.WriteReg(reg, val);
                    seg_legacy_noshadow.WriteReg(reg, val);
                    probe_regs.push_back(reg);
                } else if (action < 80u) {
                    const std::uint32_t base = pick_random_reg();
                    const std::uint32_t cnt = 1u + static_cast<std::uint32_t>(rng() % 24u);
                    std::array<std::uint32_t, 24> vals{};
                    for (std::uint32_t k = 0; k < cnt; ++k) {
                        vals[k] = static_cast<std::uint32_t>(rng());
                        probe_regs.push_back(base + k);
                    }
                    seg_compact.WriteRegRange(base, vals.data(), cnt);
                    seg_legacy_shadow.WriteRegRange(base, vals.data(), cnt);
                    seg_legacy_noshadow.WriteRegRange(base, vals.data(), cnt);
                } else if (action < 92u) {
                    seg_compact.FlushRegsAndExtents(plan_compact, step * 4u);
                    seg_legacy_shadow.FlushRegsAndExtents(plan_legacy_shadow, step * 4u);
                    seg_legacy_noshadow.FlushRegsAndExtents(plan_legacy_noshadow, step * 4u);
                    AssertSegmentClean(seg_compact);
                } else if (action < 97u) {
                    seg_compact.OnClearState();
                    plan_compact.ops.push_back(PlanOp{.kind = PlanOpKind::ClearState});
                    plan_compact.op_aux_offs.push_back(~0u);

                    seg_legacy_shadow.OnClearState();
                    plan_legacy_shadow.ops.push_back(PlanOp{.kind = PlanOpKind::ClearState});
                    plan_legacy_shadow.op_aux_offs.push_back(~0u);

                    seg_legacy_noshadow.OnClearState();
                    plan_legacy_noshadow.ops.push_back(PlanOp{.kind = PlanOpKind::ClearState});
                    plan_legacy_noshadow.op_aux_offs.push_back(~0u);
                    AssertSegmentClean(seg_compact);
                } else {
                    // Direct Clear() on standalone accumulators without shadow:
                    SegmentAccumulator tmp_compact;
                    SegmentAccumulator tmp_legacy;
                    tmp_compact.ResetMode(0u, 0u, nullptr, nullptr, true);
                    tmp_legacy.ResetMode(0u, 0u, nullptr, nullptr, false);
                    for (u32 j = 0; j < 16u; ++j) {
                        const std::uint32_t r = pick_random_reg();
                        const auto v = static_cast<std::uint32_t>(rng());
                        tmp_compact.WriteReg(r, v);
                        tmp_legacy.WriteReg(r, v);
                    }
                    tmp_compact.Clear();
                    tmp_legacy.Clear();
                    AssertSegmentClean(tmp_compact);
                    AssembledSubmissionPlan empty_p{};
                    for (u32 j = 0; j < 8u; ++j) {
                        const std::uint32_t q = pick_random_reg();
                        std::uint32_t vc = 0, vl = 0;
                        const bool hc = LookupCurrentRegValue(q, tmp_compact, empty_p, opts, vc);
                        const bool hl = LookupCurrentRegValue(q, tmp_legacy, empty_p, opts, vl);
                        assert(hc == hl);
                        if (hc) {
                            assert(vc == vl);
                        }
                    }
                }

                assert(seg_compact.cur_vgt_dma_base_hi == seg_legacy_shadow.cur_vgt_dma_base_hi);
                assert(seg_compact.cur_cp_strmout_cntl == seg_legacy_shadow.cur_cp_strmout_cntl);

                for (std::size_t p = 0; p < 16u; ++p) {
                    const std::uint32_t q =
                        (p < probe_regs.size())
                            ? probe_regs[probe_regs.size() - 1u - p]
                            : pick_random_reg();
                    std::uint32_t val_c = 0x11111111u;
                    std::uint32_t val_ls = 0x22222222u;
                    std::uint32_t val_ln = 0x33333333u;
                    const bool has_c =
                        LookupCurrentRegValue(q, seg_compact, plan_compact, opts, val_c);
                    const bool has_ls = LookupCurrentRegValue(q, seg_legacy_shadow,
                                                              plan_legacy_shadow, opts, val_ls);
                    const bool has_ln = LookupCurrentRegValue(q, seg_legacy_noshadow,
                                                              plan_legacy_noshadow, opts, val_ln);
                    assert(has_c == has_ls);
                    assert(has_c == has_ln);
                    if (has_c) {
                        assert(val_c == val_ls);
                        assert(val_c == val_ln);
                    }
                }
            }

            // Finalize segments and verify ReplayPlanState produces identical 0xD000 register file!
            seg_compact.FlushAll(plan_compact, 999u);
            seg_legacy_shadow.FlushAll(plan_legacy_shadow, 999u);
            AssertSegmentClean(seg_compact);

            std::vector<std::uint32_t> regs_compact = initial_regs;
            std::vector<std::uint32_t> regs_legacy = initial_regs;
            const auto clear_fn = [](std::uint32_t* regs, std::size_t count, void*) {
                std::fill_n(regs, count, 0xA5A5A5A5u);
            };
            ReplayPlanState(plan_compact, regs_compact.data(), regs_compact.size(), nullptr, 0u,
                            nullptr, nullptr, nullptr, nullptr, clear_fn, nullptr);
            ReplayPlanState(plan_legacy_shadow, regs_legacy.data(), regs_legacy.size(), nullptr, 0u,
                            nullptr, nullptr, nullptr, nullptr, clear_fn, nullptr);
            assert(regs_compact == regs_legacy);
        }
    }

    // 4D: End-to-end AssembleSubmissionPlan with register-backed WaitRegMem under =1 vs =0.
    {
        auto make_pkt3 = [](Op op, std::initializer_list<std::uint32_t> body) {
            std::vector<std::uint32_t> out;
            out.reserve(1u + body.size());
            const auto count_minus_1 = static_cast<std::uint32_t>(body.size() - 1u);
            out.push_back(0xC0000000u | (count_minus_1 << 16) | (static_cast<std::uint32_t>(op) << 8));
            out.insert(out.end(), body.begin(), body.end());
            return out;
        };
        auto append_pkt = [](std::vector<std::uint32_t>& dcb, const std::vector<std::uint32_t>& p) {
            dcb.insert(dcb.end(), p.begin(), p.end());
        };

        std::vector<std::uint32_t> dcb;
        // SetContextReg 0xA100 = 0xCAFE1234
        append_pkt(dcb, make_pkt3(Op::SetContextReg, {0x0100u, 0xCAFE1234u}));
        // SetConfigReg 0x2010 = 0x778899AA (unmapped MMIO)
        append_pkt(dcb, make_pkt3(Op::SetConfigReg, {0x0010u, 0x778899AAu}));
        // Span covering a DrawIndexAuto so previous segment flushes before WaitRegMem!
        const auto span_off = static_cast<std::uint32_t>(dcb.size());
        append_pkt(dcb, make_pkt3(Op::DrawIndexAuto, {3u, 0x2u}));
        const auto span_dw = static_cast<std::uint32_t>(dcb.size()) - span_off;
        // Register-mode WaitRegMem Equal (cmp_func=2, is_mem=0) on flushed Context reg 0xA100
        // and flushed unmapped Config reg 0x2010:
        append_pkt(dcb, make_pkt3(Op::WaitRegMem, {2u, 0xA100u, 0u, 0xCAFE1234u, 0xFFFFFFFFu, 4u}));
        append_pkt(dcb, make_pkt3(Op::WaitRegMem, {2u, 0x2010u, 0u, 0x778899AAu, 0xFFFFFFFFu, 4u}));
        append_pkt(dcb, make_pkt3(Op::SetShReg, {0x000Cu, 0x11223344u, 0x55667788u}));
        append_pkt(dcb, make_pkt3(Op::SetUconfigReg, {0x003Fu, 0x00000003u}));
        // Active-segment WaitRegMem Equal on SH reg 0x2C0D and Uconfig reg 0xC03F:
        append_pkt(dcb, make_pkt3(Op::WaitRegMem, {2u, 0x2C0Du, 0u, 0x55667788u, 0xFFFFFFFFu, 4u}));
        append_pkt(dcb, make_pkt3(Op::WaitRegMem, {2u, 0xC03Fu, 0u, 0x00000003u, 0xFFFFFFFFu, 4u}));

        const std::array<ZeroCpSpanSlice, 1> spans{{
            ZeroCpSpanSlice{.dcb_off = span_off, .dwords = span_dw, .draws = 1u, .flags = 0u},
        }};
        ZeroCpCeState ce{};
        AssembleOptions opts{};
        opts.reject_unmet_waits = true;
        SetAllowUnmetWaitForTest(false);

        SetCompactAccumEnabledForTest(true);
        AssembledSubmissionPlan plan_on{};
        AssembleSubmissionPlan(0x1000000ull, dcb, {}, spans, {}, ce, opts, plan_on);

        SetCompactAccumEnabledForTest(false);
        AssembledSubmissionPlan plan_off{};
        AssembleSubmissionPlan(0x1000000ull, dcb, {}, spans, {}, ce, opts, plan_off);

        SetCompactAccumEnabledForTest(-1);

        assert(plan_on.Covered());
        assert(plan_off.Covered());
        assert(plan_on.final_cp_strmout_cntl == plan_off.final_cp_strmout_cntl);
        assert(plan_on.final_vgt_dma_base_hi == plan_off.final_vgt_dma_base_hi);

        std::vector<std::uint32_t> regs_on(AssembledSubmissionPlan::kNumGfxRegs, 0u);
        std::vector<std::uint32_t> regs_off(AssembledSubmissionPlan::kNumGfxRegs, 0u);
        ReplayPlanState(plan_on, regs_on.data(), regs_on.size(), nullptr, 0u, nullptr, nullptr,
                        nullptr, nullptr);
        ReplayPlanState(plan_off, regs_off.data(), regs_off.size(), nullptr, 0u, nullptr, nullptr,
                        nullptr, nullptr);
        assert(regs_on == regs_off);
        assert(regs_on[0xA100u] == 0xCAFE1234u);
        assert(regs_on[0x2010u] == 0x778899AAu);
        assert(regs_on[0x2C0Cu] == 0x11223344u);
        assert(regs_on[0x2C0Du] == 0x55667788u);
        assert(regs_on[0xC03Fu] == 0x00000003u);

        // Verify ClearState invalidates earlier register writes identically in =1 and =0:
        std::vector<std::uint32_t> dcb_unmet;
        append_pkt(dcb_unmet, make_pkt3(Op::SetContextReg, {0x0100u, 0xCAFE1234u}));
        append_pkt(dcb_unmet, make_pkt3(Op::ClearState, {0u}));
        append_pkt(dcb_unmet,
                   make_pkt3(Op::WaitRegMem, {2u, 0xA100u, 0u, 0xCAFE1234u, 0xFFFFFFFFu, 4u}));
        SetCompactAccumEnabledForTest(true);
        AssembledSubmissionPlan unmet_on{};
        AssembleSubmissionPlan(0x1000000ull, dcb_unmet, {}, {}, {}, ce, opts, unmet_on);
        SetCompactAccumEnabledForTest(false);
        AssembledSubmissionPlan unmet_off{};
        AssembleSubmissionPlan(0x1000000ull, dcb_unmet, {}, {}, {}, ce, opts, unmet_off);
        assert(unmet_on.uncovered == UncoveredReason::UnmetWaitLabel);
        assert(unmet_off.uncovered == UncoveredReason::UnmetWaitLabel);

        SetCompactAccumEnabledForTest(-1);
        SetAllowUnmetWaitForTest(true);
    }
}

// ---------------------------------------------------------------------------
// 5. Environment flags BB_VK_DIRECT_SUBMIT (default 0) & BB_ZCP_COMPACT_ACCUM (default 1)
// ---------------------------------------------------------------------------
void TestEnvFlagDefaultsAndOverrides() {
    Vulkan::SetDirectSubmitEnabledForTest(-1);
    BbCp::ZeroCp::SetCompactAccumEnabledForTest(-1);

    unsetenv("BB_VK_DIRECT_SUBMIT");
    unsetenv("BB_ZCP_COMPACT_ACCUM");
    bb_env_invalidate_cache();

    // Mandatory defaults: BB_VK_DIRECT_SUBMIT=0 (opt-in), BB_ZCP_COMPACT_ACCUM=1 (default on).
    assert(!Vulkan::DirectSubmitEnabled());
    assert(BbCp::ZeroCp::CompactAccumEnabled());

    setenv("BB_VK_DIRECT_SUBMIT", "1", 1);
    setenv("BB_ZCP_COMPACT_ACCUM", "0", 1);
    bb_env_invalidate_cache();
    assert(Vulkan::DirectSubmitEnabled());
    assert(!BbCp::ZeroCp::CompactAccumEnabled());

    setenv("BB_VK_DIRECT_SUBMIT", "0", 1);
    setenv("BB_ZCP_COMPACT_ACCUM", "1", 1);
    bb_env_invalidate_cache();
    assert(!Vulkan::DirectSubmitEnabled());
    assert(BbCp::ZeroCp::CompactAccumEnabled());

    unsetenv("BB_VK_DIRECT_SUBMIT");
    unsetenv("BB_ZCP_COMPACT_ACCUM");
    bb_env_invalidate_cache();
    assert(!Vulkan::DirectSubmitEnabled());
    assert(BbCp::ZeroCp::CompactAccumEnabled());
}

} // namespace

int main() {
    TestEnvFlagDefaultsAndOverrides();
    TestSpscRingAndPoolStress();
    TestDirectSubmitBatchLifecycleInvariants();
    TestExtraPrimaryCbsOrdering();
    TestSegmentAccumulatorAndLookupParity();
    std::printf("PASS: wave5-direct-submit-and-zcp-pool-test\n");
    return 0;
}
