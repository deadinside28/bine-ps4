// SPDX-License-Identifier: MPL-2.0
// DirectSubmitBatch + DirectSubmitBatchRing + DirectSubmitPool + SubmitLatencyTrace:
// thin C++ adapter over `bine-sdk/include/bine/gpu_render_abi.h` for `DirectSubmitPool` and
// `SubmitLatencyTrace`, keeping inline `DirectSubmitBatch`, `DirectSubmitBatchRing`, and
// `ExecuteDirectSubmitBatchSlices` zero-copy on the producer/worker hot paths.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <bine/gpu_render_abi.h>
#include <boost/container/small_vector.hpp>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

inline constexpr u32 kBatchPoolSize = BINE_GPU_DIRECT_BATCH_POOL_SIZE;
inline constexpr u32 kHarvestWatermark = kBatchPoolSize / 2u;
inline constexpr u32 kDirectSubmitRingSize = BINE_GPU_DIRECT_SUBMIT_RING_SIZE;
inline constexpr u32 kLatencyBoundLowBurst = BINE_GPU_LATENCY_BOUND_LOW_BURST;

/// Queries `BB_VK_DIRECT_SUBMIT` (`=0` by default, opt-in `=1`) via the seqlock env cache.
[[nodiscard]] bool DirectSubmitEnabled() noexcept;

/// Overrides `DirectSubmitEnabled()` in unit tests (`-1`: read env, `0`: force off, `1`: force on).
void SetDirectSubmitEnabledForTest(int mode) noexcept;

/// Queries `BB_SUBMIT_COALESCE_MULTI` (`=0` by default, opt-in `=1`) via the seqlock env cache.
[[nodiscard]] bool SubmitCoalesceMultiEnabled() noexcept;

/// Overrides `SubmitCoalesceMultiEnabled()` in unit tests (`-1`: env, `0`: off, `1`: on).
void SetSubmitCoalesceMultiForTest(int mode) noexcept;

/// Queries `BB_SUBMIT_LATENCY_BOUND` (`=0` by default, opt-in `=1`) via the seqlock env cache.
[[nodiscard]] bool SubmitLatencyBoundEnabled() noexcept;

/// Overrides `SubmitLatencyBoundEnabled()` in unit tests (`-1`: env, `0`: off, `1`: on).
void SetSubmitLatencyBoundForTest(int mode) noexcept;

/// Queries `BB_SUBMIT_LATENCY_TRACE` (`=0` by default, opt-in `=1`, zero-cost when `=0`).
[[nodiscard]] bool SubmitLatencyTraceEnabled() noexcept;

/// Overrides `SubmitLatencyTraceEnabled()` in unit tests (`-1`: env, `0`: off, `1`: on).
void SetSubmitLatencyTraceForTest(int mode) noexcept;

/// Low-overhead lock-free critical-path latency breakdown delegated to `BineCore::Render`.
namespace SubmitLatencyTrace {

enum class Metric : u32 {
    RingQueue = 0,
    WaitCopy,
    SubmitLock,
    VkSubmit,
    SubmitToNotify,
    WsiAcquire,
    WaitSubmitted,
    WaitFramePool,
    WsiPresent,
    InterSubmitGap,
    Count,
};

inline constexpr u32 kMetricCount = static_cast<u32>(Metric::Count);
inline constexpr u32 kRingSampleCapacity = 2048u;
static_assert((kRingSampleCapacity & (kRingSampleCapacity - 1u)) == 0u,
              "Latency trace sample ring capacity must be a power of two");

struct Percentiles {
    u32 sample_count = 0;
    u32 p50_us = 0;
    u32 p95_us = 0;
    u32 p99_us = 0;
    u32 max_us = 0;
};

struct Snapshot {
    std::array<Percentiles, kMetricCount> metrics{};
    [[nodiscard]] const Percentiles& operator[](Metric m) const noexcept {
        return metrics[static_cast<u32>(m)];
    }
    [[nodiscard]] bool HasAnySamples() const noexcept {
        for (const Percentiles& p : metrics) {
            if (p.sample_count != 0u) {
                return true;
            }
        }
        return false;
    }
};

[[nodiscard]] u64 NowNs() noexcept;
void RecordUs(Metric metric, u32 duration_us) noexcept;
void RecordNs(Metric metric, u64 duration_ns) noexcept;
void NoteSubmitReturnedNs(u64 submit_return_ns) noexcept;
void NoteNextEnqueueOrSubmitNs(u64 ts_ns) noexcept;
[[nodiscard]] Snapshot TakeWindowSnapshotAndReset() noexcept;
std::size_t FormatSummaryLine(const Snapshot& snap, char* out_buf, std::size_t out_cap) noexcept;
void OnFlipMaybePrint(std::chrono::steady_clock::time_point now) noexcept;
void ResetForTest() noexcept;

} // namespace SubmitLatencyTrace

/// Monotonic lock-free watermark helper used by `Scheduler::NoteSubmitted` and unit tests.
inline bool AdvanceSubmittedWatermark(std::atomic<u64>& target, u64 candidate,
                                      std::memory_order success_order = std::memory_order_release) noexcept {
    u64 noted = target.load(std::memory_order_relaxed);
    while (noted < candidate) {
        if (target.compare_exchange_weak(noted, candidate, success_order,
                                         std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

/// Reusable per-submission command-pool & primary command-buffer bundle.
struct DirectSubmitBatch {
    vk::CommandPool pool{};
    vk::CommandBuffer pre_cmdbuf{};
    vk::CommandBuffer main_cmdbuf{};
    u64 timeline_tick = 0;
    bool pre_used = false;
    bool main_open = false;
    boost::container::small_vector<vk::CommandBuffer, 16> extra_primary_cbs;
    std::vector<std::function<void()>> deferred_cleanups;

    u32 pool_index = 0;
    u64 batch_seq = 0;
    u64 enqueue_ts_ns = 0;
    bool pre_open = false;
    bool initial_main_consumed = false;
    bool needs_pool_reset = false;
    bool is_frame_end = false;
    bool urgent_flush = false;
    bool needs_copy_wait = false;
    bool submit_aborted = false;
    vk::CommandBuffer initial_main_cmdbuf{};
    boost::container::small_vector<vk::CommandBuffer, 8> continuation_main_cbs;
    u32 used_continuation_cbs = 0;
    boost::container::small_vector<vk::CommandBuffer, 32> ordered_cbs;
    boost::container::small_vector<vk::CommandBuffer, 32> final_submit_cbs;

    void InitHandles(u32 index, vk::CommandPool cmd_pool, vk::CommandBuffer pre_cb,
                     vk::CommandBuffer main_cb) noexcept {
        pool_index = index;
        pool = cmd_pool;
        pre_cmdbuf = pre_cb;
        initial_main_cmdbuf = main_cb;
        main_cmdbuf = main_cb;
        timeline_tick = 0;
        batch_seq = 0;
        enqueue_ts_ns = 0;
        pre_used = false;
        pre_open = false;
        main_open = false;
        initial_main_consumed = false;
        needs_pool_reset = false;
        is_frame_end = false;
        urgent_flush = false;
        needs_copy_wait = false;
        submit_aborted = false;
        used_continuation_cbs = 0;
        extra_primary_cbs.clear();
        ordered_cbs.clear();
        final_submit_cbs.clear();
        deferred_cleanups.clear();
    }

    void PrepareAfterPoolReset() noexcept {
        timeline_tick = 0;
        batch_seq = 0;
        enqueue_ts_ns = 0;
        pre_used = false;
        pre_open = false;
        main_open = false;
        initial_main_consumed = false;
        needs_pool_reset = false;
        is_frame_end = false;
        urgent_flush = false;
        needs_copy_wait = false;
        submit_aborted = false;
        used_continuation_cbs = 0;
        main_cmdbuf = initial_main_cmdbuf;
        extra_primary_cbs.clear();
        ordered_cbs.clear();
        final_submit_cbs.clear();
    }

    template <typename BeginFn>
    vk::CommandBuffer EnsurePreOpen(BeginFn&& begin_fn) {
        if (!pre_open) {
            begin_fn(pre_cmdbuf);
            pre_used = true;
            pre_open = true;
            needs_pool_reset = true;
        }
        return pre_cmdbuf;
    }

    template <typename AllocFn, typename BeginFn>
    vk::CommandBuffer EnsureMainOpen(AllocFn&& alloc_fn, BeginFn&& begin_fn) {
        if (main_open) {
            return main_cmdbuf;
        }
        vk::CommandBuffer cb{};
        if (!initial_main_consumed) {
            initial_main_consumed = true;
            cb = initial_main_cmdbuf;
        } else if (used_continuation_cbs < continuation_main_cbs.size()) {
            cb = continuation_main_cbs[used_continuation_cbs++];
        } else {
            cb = alloc_fn(pool);
            continuation_main_cbs.push_back(cb);
            ++used_continuation_cbs;
        }
        begin_fn(cb);
        main_cmdbuf = cb;
        main_open = true;
        needs_pool_reset = true;
        return main_cmdbuf;
    }

    template <typename EndMainFn>
    void AppendExternalPrimaryCommandBuffers(std::span<const vk::CommandBuffer> cbs,
                                             EndMainFn&& end_main_fn) {
        bool has_valid = false;
        for (const vk::CommandBuffer cb : cbs) {
            if (cb) {
                has_valid = true;
                break;
            }
        }
        if (!has_valid) {
            return;
        }
        if (main_open) {
            end_main_fn(main_cmdbuf);
            main_open = false;
            if (main_cmdbuf) {
                ordered_cbs.push_back(main_cmdbuf);
            }
        }
        for (const vk::CommandBuffer cb : cbs) {
            if (cb) {
                extra_primary_cbs.push_back(cb);
                ordered_cbs.push_back(cb);
            }
        }
    }

    template <typename EndPreFn, typename EndMainFn>
    std::span<const vk::CommandBuffer> Finalize(EndPreFn&& end_pre_fn, EndMainFn&& end_main_fn) {
        final_submit_cbs.clear();
        if (pre_used) {
            if (pre_open) {
                end_pre_fn(pre_cmdbuf);
                pre_open = false;
            }
            if (pre_cmdbuf) {
                final_submit_cbs.push_back(pre_cmdbuf);
            }
        }
        if (!ordered_cbs.empty()) {
            for (const vk::CommandBuffer cb : ordered_cbs) {
                final_submit_cbs.push_back(cb);
            }
            if (main_open) {
                end_main_fn(main_cmdbuf);
                main_open = false;
                if (main_cmdbuf) {
                    final_submit_cbs.push_back(main_cmdbuf);
                }
            }
        } else {
            if (main_open) {
                end_main_fn(main_cmdbuf);
                main_open = false;
                if (main_cmdbuf) {
                    final_submit_cbs.push_back(main_cmdbuf);
                }
            }
            for (const vk::CommandBuffer cb : extra_primary_cbs) {
                if (cb) {
                    final_submit_cbs.push_back(cb);
                }
            }
        }
        return {final_submit_cbs.data(), final_submit_cbs.size()};
    }

    [[nodiscard]] std::span<const vk::CommandBuffer> SubmittedCommandBuffers() const noexcept {
        return {final_submit_cbs.data(), final_submit_cbs.size()};
    }
};

struct DirectSubmitSliceOutcome {
    vk::Result result = vk::Result::eSuccess;
    u32 submit_calls = 0;
    u32 submitted_prefix_count = 0;
    std::size_t submitted_cb_count = 0;
};

template <typename HasBeforeSubmitFn, typename GetFenceFn, typename ShouldSplitAfterFn,
          typename WithSubmitLocksFn, typename SubmitSliceLockedFn, typename ClearBeforeSubmitFn,
          typename PublishSliceFn>
DirectSubmitSliceOutcome ExecuteDirectSubmitBatchSlices(
    std::span<DirectSubmitBatch* const> batches,
    bool latency_bound,
    bool trace_latency,
    HasBeforeSubmitFn&& has_before_submit,
    GetFenceFn&& get_fence,
    ShouldSplitAfterFn&& should_split_after,
    WithSubmitLocksFn&& with_submit_locks,
    SubmitSliceLockedFn&& submit_slice_locked,
    ClearBeforeSubmitFn&& clear_before_submit,
    PublishSliceFn&& publish_slice) {
    DirectSubmitSliceOutcome outcome{};
    const u32 count = static_cast<u32>(std::min<std::size_t>(batches.size(), kBatchPoolSize));
    if (count == 0u) {
        return outcome;
    }

    struct PlannedSlice {
        u32 begin = 0;
        u32 end = 0;
        vk::Fence fence{};
    };
    std::array<PlannedSlice, kBatchPoolSize> slices{};
    u32 num_slices = 0u;
    u32 slice_begin = 0u;

    for (u32 i = 0u; i < count; ++i) {
        if (i > slice_begin && has_before_submit(i)) {
            slices[num_slices++] = PlannedSlice{slice_begin, i, vk::Fence{}};
            slice_begin = i;
        }
        const vk::Fence fence = get_fence(i);
        const bool urgent_cut = latency_bound && (i + 1u < count) && should_split_after(i);
        if (fence || urgent_cut || i + 1u == count) {
            slices[num_slices++] = PlannedSlice{slice_begin, i + 1u, fence};
            slice_begin = i + 1u;
        }
    }

    if (latency_bound) {
        for (u32 s = 0u; s < num_slices; ++s) {
            const PlannedSlice& sl = slices[s];
            u64 post_submit_ns = 0ull;
            const vk::Result res = with_submit_locks(sl.begin, sl.end, trace_latency, [&]() {
                return submit_slice_locked(sl.begin, sl.end, sl.fence, trace_latency,
                                           post_submit_ns);
            });
            ++outcome.submit_calls;
            for (u32 k = sl.begin; k < sl.end; ++k) {
                clear_before_submit(k);
            }
            if (res != vk::Result::eSuccess) {
                outcome.result = res;
                for (u32 k = sl.begin; k < count; ++k) {
                    batches[k]->submit_aborted = true;
                    if (k >= sl.end) {
                        clear_before_submit(k);
                    }
                }
                return outcome;
            }
            u64 slice_max_tick = 0ull;
            for (u32 k = sl.begin; k < sl.end; ++k) {
                slice_max_tick = std::max(slice_max_tick, batches[k]->timeline_tick);
                outcome.submitted_cb_count += batches[k]->SubmittedCommandBuffers().size();
            }
            outcome.submitted_prefix_count = sl.end;
            publish_slice(sl.begin, sl.end, slice_max_tick, post_submit_ns);
        }
        return outcome;
    }

    u64 last_post_submit_ns = 0ull;
    const vk::Result res = with_submit_locks(0u, count, trace_latency, [&]() {
        vk::Result sub_res = vk::Result::eSuccess;
        for (u32 s = 0u; s < num_slices; ++s) {
            const PlannedSlice& sl = slices[s];
            sub_res = submit_slice_locked(sl.begin, sl.end, sl.fence, trace_latency,
                                          last_post_submit_ns);
            ++outcome.submit_calls;
            if (sub_res != vk::Result::eSuccess) {
                break;
            }
            outcome.submitted_prefix_count = sl.end;
        }
        return sub_res;
    });
    for (u32 k = 0u; k < count; ++k) {
        clear_before_submit(k);
    }
    outcome.result = res;
    if (res != vk::Result::eSuccess) {
        for (u32 k = outcome.submitted_prefix_count; k < count; ++k) {
            batches[k]->submit_aborted = true;
        }
    }
    if (outcome.submitted_prefix_count != 0u) {
        u64 prefix_max_tick = 0ull;
        for (u32 k = 0u; k < outcome.submitted_prefix_count; ++k) {
            prefix_max_tick = std::max(prefix_max_tick, batches[k]->timeline_tick);
            outcome.submitted_cb_count += batches[k]->SubmittedCommandBuffers().size();
        }
        publish_slice(0u, outcome.submitted_prefix_count, prefix_max_tick, last_post_submit_ns);
    }
    return outcome;
}

/// Cache-line-isolated lock-free SPSC power-of-two ring (`kCapacity = 32`) of `DirectSubmitBatch*`.
class DirectSubmitBatchRing {
public:
    static constexpr u32 kCapacity = kDirectSubmitRingSize;
    static constexpr u32 kMask = kCapacity - 1u;
    static_assert((kCapacity & (kCapacity - 1u)) == 0u, "Ring capacity must be a power of two");

    constexpr DirectSubmitBatchRing() noexcept = default;

    DirectSubmitBatchRing(const DirectSubmitBatchRing&) = delete;
    DirectSubmitBatchRing& operator=(const DirectSubmitBatchRing&) = delete;

    [[nodiscard]] bool TryPush(DirectSubmitBatch* batch,
                               std::memory_order publish_order = std::memory_order_release) noexcept {
        const u32 tail = tail_.load(std::memory_order_relaxed);
        const u32 head = head_.load(std::memory_order_acquire);
        if (tail - head >= kCapacity) {
            return false;
        }
        slots_[tail & kMask] = batch;
        tail_.store(tail + 1u, publish_order);
        return true;
    }

    [[nodiscard]] bool TryPop(DirectSubmitBatch*& out_batch,
                              std::memory_order check_order = std::memory_order_acquire) noexcept {
        const u32 head = head_.load(std::memory_order_relaxed);
        const u32 tail = tail_.load(check_order);
        if (head == tail) {
            return false;
        }
        out_batch = slots_[head & kMask];
        head_.store(head + 1u, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool Empty(std::memory_order order = std::memory_order_acquire) const noexcept {
        return head_.load(order) == tail_.load(order);
    }

    [[nodiscard]] u32 Size() const noexcept {
        const u32 tail = tail_.load(std::memory_order_acquire);
        const u32 head = head_.load(std::memory_order_acquire);
        return tail - head;
    }

    [[nodiscard]] u32 Head() const noexcept {
        return head_.load(std::memory_order_acquire);
    }

    [[nodiscard]] u32 Tail() const noexcept {
        return tail_.load(std::memory_order_acquire);
    }

private:
    alignas(64) std::atomic<u32> head_{0};
    alignas(64) std::atomic<u32> tail_{0};
    alignas(64) std::array<DirectSubmitBatch*, kCapacity> slots_{};
};

struct DirectSubmitHooks {
    std::function<void(DirectSubmitBatch&)> reset_pool{};
    std::function<void(DirectSubmitBatch&)> submit_batch{};
    std::function<void(std::span<DirectSubmitBatch* const>)> submit_batches{};
    std::function<u64()> query_completed_tick{};
    std::function<void(u64)> wait_for_tick{};
    std::function<bool()> has_urgent_waiter{};
    std::function<void()> on_worker_start{};
};

/// Thin C++ adapter delegating the 16-slot SPSC `bb:VkSubmit` submission/retirement state machine
/// to `BineCore::Render::DirectSubmitPool` via `BineGpuRenderApi`.
class DirectSubmitPool {
public:
    DirectSubmitPool() noexcept;
    explicit DirectSubmitPool(DirectSubmitHooks hooks);
    ~DirectSubmitPool();

    DirectSubmitPool(const DirectSubmitPool&) = delete;
    DirectSubmitPool& operator=(const DirectSubmitPool&) = delete;

    void Start(DirectSubmitHooks hooks);

    [[nodiscard]] DirectSubmitBatch& BatchAt(u32 index) noexcept {
        return batches_[index];
    }
    [[nodiscard]] const DirectSubmitBatch& BatchAt(u32 index) const noexcept {
        return batches_[index];
    }

    [[nodiscard]] DirectSubmitBatch* AcquireFreeBatch();
    void EnqueueSubmit(DirectSubmitBatch* batch);
    void WakeConsumer() noexcept;
    void Drain();
    void Shutdown();

    [[nodiscard]] u32 QueuedSubmitCount() const noexcept;
    [[nodiscard]] u32 FreeBatchCount() const noexcept;
    [[nodiscard]] u64 PendingBatchCount() const noexcept;
    [[nodiscard]] u64 SubmittedBatchCount() const noexcept;
    [[nodiscard]] u64 SubmittedMultiCallCount() const noexcept;
    [[nodiscard]] u64 RetiredBatchCount() const noexcept;
    [[nodiscard]] u64 LastRetiredTick() const noexcept;
    [[nodiscard]] u64 ConsumerWakeups() const noexcept;
    [[nodiscard]] u64 ConsumerPollWakeups() const noexcept;
    [[nodiscard]] u64 HarvestCallCount() const noexcept;
    [[nodiscard]] std::thread::id WorkerThreadId() const noexcept {
        return worker_tid_.load(std::memory_order_acquire);
    }

    [[nodiscard]] BineGpuDirectSubmitPoolHandle AbiHandle() const noexcept {
        return handle_;
    }

private:
    static void ResetPoolTrampoline(void* user_data, uint32_t batch_index);
    static void SubmitSingleTrampoline(void* user_data, uint32_t batch_index,
                                       uint64_t enqueue_ts_ns, uint32_t* inout_aborted);
    static void SubmitMultiTrampoline(void* user_data, const uint32_t* batch_indices,
                                      const uint64_t* enqueue_ts_ns, uint32_t count,
                                      uint32_t* out_aborted_mask);
    static void RetireBatchTrampoline(void* user_data, uint32_t batch_index);
    static uint64_t QueryCompletedTickTrampoline(void* user_data);
    static void WaitForTickTrampoline(void* user_data, uint64_t target_tick);
    static int32_t HasUrgentWaiterTrampoline(void* user_data);
    static void OnWorkerStartTrampoline(void* user_data);
    static uint32_t QueryModesTrampoline(void* user_data);

    [[nodiscard]] BineGpuDirectSubmitStats ReadStats() const noexcept;

    std::array<DirectSubmitBatch, kBatchPoolSize> batches_{};
    DirectSubmitHooks hooks_{};
    BineGpuDirectSubmitPoolHandle handle_{nullptr};
    std::atomic<bool> started_{false};
    std::atomic<std::thread::id> worker_tid_{};
};

} // namespace Vulkan
