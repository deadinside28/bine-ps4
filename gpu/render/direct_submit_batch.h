// SPDX-License-Identifier: MPL-2.0
// DirectSubmitBatch + DirectSubmitBatchRing + DirectSubmitPool + SubmitLatencyTrace:
// 16-slot reusable primary command-buffer batch pool recorded directly on the producer thread
// (bb:GpuComm) and handed over lock-free SPSC rings to the lightweight bb:VkSubmit queue-submit
// and timeline-retirement thread for the translation layer runtime.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

inline constexpr u32 kBatchPoolSize = 16u;
inline constexpr u32 kHarvestWatermark = kBatchPoolSize / 2u;
inline constexpr u32 kDirectSubmitRingSize = 32u;
inline constexpr u32 kLatencyBoundLowBurst = 2u;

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

/// Low-overhead lock-free critical-path latency breakdown for `VkSubmit` and WSI presentation
/// boundaries (`BB_SUBMIT_LATENCY_TRACE=1`; zero heap allocations, zero TLS).
namespace SubmitLatencyTrace {

enum class Metric : u32 {
    RingQueue = 0,      ///< `ring_q_us`: EnqueueSubmit -> pop on `bb:VkSubmit`
    WaitCopy,           ///< `wait_copy_us`: `BbCopy::WaitAsync()`
    SubmitLock,         ///< `submit_lock_us`: wait for `submit_mutex` + `QueueMutex()`
    VkSubmit,           ///< `vk_submit_us`: driver `vkQueueSubmit2`
    SubmitToNotify,     ///< `submit_to_notify_us`: `vkQueueSubmit2` return -> `NoteSubmitted` + deferred
    WsiAcquire,         ///< `wsi_acquire_us`: `vkAcquireNextImageKHR`
    WaitSubmitted,      ///< `wait_submitted_us`: `Presenter` wait in `WaitSubmitted`
    WaitFramePool,      ///< `wait_frame_pool_us`: `GetRenderFrame` (`free_cv` + `present_done` fence)
    WsiPresent,         ///< `wsi_present_us`: `vkQueuePresentKHR`
    InterSubmitGap,     ///< `inter_submit_gap_us`: previous `submit2` return -> next enqueue/submit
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
/// Advances `target` to `max(target, candidate)` and returns `true` iff `target` increased.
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

/// Reusable per-submission command-pool & primary command-buffer bundle (`DXVK` `DxvkCommandList` /
/// `Mesa Zink` `zink_batch_state` hybrid).
///
/// Vulkan synchronization invariant (`VUID-vkResetCommandPool-commandPool-00040`):
/// - `vkResetCommandPool` on `pool`, `vkBeginCommandBuffer`, `vkCmd*`, and `vkEndCommandBuffer` on
///   `pre_cmdbuf` / `main_cmdbuf` execute strictly on the single producer thread (`bb:GpuComm`),
///   and ONLY after `bb:VkSubmit` has confirmed GPU completion of `timeline_tick`.
struct DirectSubmitBatch {
    vk::CommandPool pool{};
    vk::CommandBuffer pre_cmdbuf{};   // барьеры / загрузки / пролог
    vk::CommandBuffer main_cmdbuf{};  // основной поток команд
    u64 timeline_tick = 0;
    bool pre_used = false;
    bool main_open = false;
    // Внешние primary CB (подготовка под Волну 5 Задача 3: порядок сабмита сохраняется!)
    boost::container::small_vector<vk::CommandBuffer, 16> extra_primary_cbs;
    std::vector<std::function<void()>> deferred_cleanups; // вызываются после завершения timeline_tick

    // Internal ordering & pool-reuse state (preserves strict pre -> main_0 -> extra -> main_1 ...):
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

    /// Resets per-submission state on the producer thread right after `vkResetCommandPool(pool)`.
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

    /// Opens `pre_cmdbuf` on first prelude write within this batch (producer thread only).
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

    /// Ensures an active `main_cmdbuf` is open for recording (allocating/reusing a continuation
    /// primary CB from `pool` if an earlier `main_cmdbuf` was closed before `extra_primary_cbs`).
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

    /// Closes any currently open `main_cmdbuf` segment and appends external primary command buffers
    /// in exact stream order so subsequent `EnsureMainOpen` commands execute strictly after `cbs`.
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

    /// Closes `pre_cmdbuf` (if `pre_used`) and `main_cmdbuf` (if `main_open`) on the producer
    /// thread and materializes the exact submission sequence:
    ///   `pre_cmdbuf` -> `main_cmdbuf (0)` -> `extra_primary_cbs` -> `main_cmdbuf (1)` -> ...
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

/// Partitions `batches[0 .. count)` into `vkQueueSubmit2` slices respecting `before_submit` and
/// `fence` boundaries (plus urgent/frame-end prefix splits under `latency_bound == true`).
///
/// Vulkan & concurrency invariants:
/// - When `latency_bound == true` (`BB_SUBMIT_LATENCY_BOUND=1`), each slice acquires external queue
///   synchronization via `with_submit_locks`, runs `submit_slice_locked(begin, end, fence, ...)`,
///   and releases those locks BEFORE invoking `publish_slice(begin, end, slice_max_tick, post_ns)`
///   (`NoteSubmitted` + `RunSubmissionDeferredBatch`).
/// - `publish_slice` is invoked ONLY for contiguous prefixes whose `submit2` returned `eSuccess`,
///   strictly monotonically without ever skipping an earlier producer tick.
/// - If any slice returns a non-`eSuccess` result (such as `eErrorDeviceLost`), all unsubmitted
///   batches `[failed_slice_begin .. count)` are marked `submit_aborted = true`, their
///   `before_submit` lists are cleared via `clear_before_submit`, and `publish_slice` is NOT
///   called for the failed or unsubmitted tail.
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

    // Legacy `BB_SUBMIT_LATENCY_BOUND=0`: execute all planned slices under a single lock scope
    // before publishing the completed prefix.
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

    /// Single-producer non-blocking push. Returns `false` only if all `kCapacity` slots are full.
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

    /// Single-consumer non-blocking pop. Returns `false` when the ring is empty.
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

/// Backend hooks decoupling `DirectSubmitPool`'s SPSC + `bb:VkSubmit` state machine from raw
/// Vulkan driver calls so both `Vulkan::Scheduler` and headless CPU unit tests run identical code.
struct DirectSubmitHooks {
    /// Invoked strictly on the producer thread when recycling a previously submitted batch,
    /// AFTER `bb:VkSubmit` has confirmed `completed_tick >= batch.timeline_tick`.
    std::function<void(DirectSubmitBatch&)> reset_pool{};
    /// Invoked strictly on `bb:VkSubmit` to issue a single-batch `vkQueueSubmit2` (`BB_SUBMIT_COALESCE_MULTI=0`).
    std::function<void(DirectSubmitBatch&)> submit_batch{};
    /// Invoked strictly on `bb:VkSubmit` to issue one coalesced `vkQueueSubmit2` across a burst of
    /// ready batches (`1 .. kBatchPoolSize`) under `BB_SUBMIT_COALESCE_MULTI=1`.
    std::function<void(std::span<DirectSubmitBatch* const>)> submit_batches{};
    /// Non-blocking query of the latest GPU-completed timeline semaphore value.
    std::function<u64()> query_completed_tick{};
    /// Blocking host wait until the GPU timeline semaphore reaches at least `tick`.
    std::function<void(u64)> wait_for_tick{};
    /// Optional lock-free query returning `true` when `Present`, `WaitSubmitted`, or EOP waiters
    /// are actively blocked waiting for an unsubmitted batch (`BB_SUBMIT_LATENCY_BOUND=1`).
    std::function<bool()> has_urgent_waiter{};
    /// Optional one-time thread initialization callback on `bb:VkSubmit` entry.
    std::function<void()> on_worker_start{};
};

/// Manages the 16-slot `DirectSubmitBatch` pool, lock-free `submit_ring` and `free_ring`, and the
/// `bb:VkSubmit` submission/retirement thread.
class DirectSubmitPool {
public:
    DirectSubmitPool() noexcept;
    explicit DirectSubmitPool(DirectSubmitHooks hooks);
    ~DirectSubmitPool();

    DirectSubmitPool(const DirectSubmitPool&) = delete;
    DirectSubmitPool& operator=(const DirectSubmitPool&) = delete;

    /// Initializes callbacks (if default-constructed) and starts the `bb:VkSubmit` worker thread.
    void Start(DirectSubmitHooks hooks);

    /// Accesses batch slot `index` (`0 .. kBatchPoolSize - 1`) for initial handle setup / teardown.
    [[nodiscard]] DirectSubmitBatch& BatchAt(u32 index) noexcept {
        return batches_[index];
    }
    [[nodiscard]] const DirectSubmitBatch& BatchAt(u32 index) const noexcept {
        return batches_[index];
    }

    /// Producer thread: pops the next completed batch from `free_ring` (waiting only when all 16
    /// batches are in flight) and runs `reset_pool` on the producer thread if needed.
    [[nodiscard]] DirectSubmitBatch* AcquireFreeBatch();

    /// Producer thread: enqueues a finalized `DirectSubmitBatch` into `submit_ring` and wakes
    /// `bb:VkSubmit` ONLY when the consumer thread is currently sleeping.
    void EnqueueSubmit(DirectSubmitBatch* batch);

    /// Ensures `bb:VkSubmit` is awake if sleeping.
    void WakeConsumer() noexcept;

    /// Drains `submit_ring` and waits until all in-flight batches have finished on GPU, executed
    /// their `deferred_cleanups`, and returned to `free_ring`.
    void Drain();

    /// Drains all work and cleanly stops + joins `bb:VkSubmit`. Idempotent.
    void Shutdown();

    [[nodiscard]] u32 QueuedSubmitCount() const noexcept {
        return submit_ring_.Size();
    }
    [[nodiscard]] u32 FreeBatchCount() const noexcept {
        return free_ring_.Size();
    }
    [[nodiscard]] u64 PendingBatchCount() const noexcept {
        return pending_batches_.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 SubmittedBatchCount() const noexcept {
        return submitted_batches_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 SubmittedMultiCallCount() const noexcept {
        return submitted_multi_calls_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 RetiredBatchCount() const noexcept {
        return retired_batches_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 LastRetiredTick() const noexcept {
        return last_retired_tick_.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 ConsumerWakeups() const noexcept {
        return consumer_wakeups_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 ConsumerPollWakeups() const noexcept {
        return consumer_poll_wakeups_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 HarvestCallCount() const noexcept {
        return harvest_calls_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::thread::id WorkerThreadId() const noexcept {
        return worker_tid_.load(std::memory_order_acquire);
    }

private:
    static constexpr u32 kWakeConsumerSleeping = 1u << 0;
    static constexpr u32 kWakeWorkPending = 1u << 1;

    static constexpr u32 kRetireHasWaiters = 1u << 0;
    static constexpr u32 kRetireBatchFreed = 1u << 1;

    void WorkerLoop();
    u32 HarvestCompletedNonBlocking();
    void WaitAndRetireOldest();
    void RetireFrontBatchNoNotify(DirectSubmitBatch* batch);
    void NotifyFreeWaitersIfNeeded();

    std::array<DirectSubmitBatch, kBatchPoolSize> batches_{};
    DirectSubmitBatchRing submit_ring_{};
    DirectSubmitBatchRing free_ring_{};

    // Consumer-owned fixed-capacity FIFO of submitted, not-yet-retired batches (`0` heap allocs):
    std::array<DirectSubmitBatch*, kBatchPoolSize> in_flight_{};
    u32 in_flight_head_ = 0;
    u32 in_flight_tail_ = 0;
    u32 in_flight_count_ = 0;

    DirectSubmitHooks hooks_{};
    std::mutex wake_mutex_;
    std::condition_variable submit_cv_;
    std::condition_variable free_cv_;

    alignas(64) std::atomic<u32> wake_state_{0};
    alignas(64) std::atomic<u32> retire_state_{0};
    std::atomic<u32> producer_waiting_free_{0};
    std::atomic<u32> drain_waiters_{0};
    std::atomic<bool> started_{false};
    std::atomic<bool> stop_requested_{false};

    alignas(64) std::atomic<u64> pending_batches_{0};
    std::atomic<u64> submitted_batches_{0};
    std::atomic<u64> submitted_multi_calls_{0};
    std::atomic<u64> retired_batches_{0};
    std::atomic<u64> last_retired_tick_{0};
    std::atomic<u64> consumer_wakeups_{0};
    std::atomic<u64> consumer_poll_wakeups_{0};
    std::atomic<u64> harvest_calls_{0};

    std::atomic<std::thread::id> worker_tid_{};
    std::thread submit_thread_;
};

} // namespace Vulkan
