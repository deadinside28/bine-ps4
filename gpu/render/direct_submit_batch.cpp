// SPDX-License-Identifier: MPL-2.0
// DirectSubmitPool, BB_VK_DIRECT_SUBMIT / BB_SUBMIT_COALESCE_MULTI / BB_SUBMIT_LATENCY_BOUND,
// and BB_SUBMIT_LATENCY_TRACE thin C++ adapter over `BineGpuRenderApi`.

#include "render/direct_submit_batch.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "render/render_abi_loader.h"
#include "shim/bb_env.h"

namespace Vulkan {

namespace {

std::atomic<int> g_direct_submit_override{-1};
std::atomic<int> g_submit_coalesce_multi_override{-1};
std::atomic<int> g_submit_latency_bound_override{-1};
std::atomic<int> g_submit_latency_trace_override{-1};

[[nodiscard]] uint32_t CurrentDirectModeMask() noexcept {
    uint32_t mask = BINE_GPU_DIRECT_MODE_NONE;
    if (DirectSubmitEnabled()) {
        mask |= BINE_GPU_DIRECT_MODE_ENABLED;
    }
    if (SubmitCoalesceMultiEnabled()) {
        mask |= BINE_GPU_DIRECT_MODE_COALESCE_MULTI;
    }
    if (SubmitLatencyBoundEnabled()) {
        mask |= BINE_GPU_DIRECT_MODE_LATENCY_BOUND;
    }
    if (SubmitLatencyTraceEnabled()) {
        mask |= BINE_GPU_DIRECT_MODE_LATENCY_TRACE;
    }
    return mask;
}

void SyncDirectSubmitModesToCore() noexcept {
    RenderAbi::RequireRenderApi()->direct_submit_set_modes(CurrentDirectModeMask());
}

} // namespace

bool DirectSubmitEnabled() noexcept {
    const int ov = g_direct_submit_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_VK_DIRECT_SUBMIT") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetDirectSubmitEnabledForTest(int mode) noexcept {
    g_direct_submit_override.store(mode, std::memory_order_relaxed);
    SyncDirectSubmitModesToCore();
}

bool SubmitCoalesceMultiEnabled() noexcept {
    const int ov = g_submit_coalesce_multi_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_SUBMIT_COALESCE_MULTI") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetSubmitCoalesceMultiForTest(int mode) noexcept {
    g_submit_coalesce_multi_override.store(mode, std::memory_order_relaxed);
    SyncDirectSubmitModesToCore();
}

bool SubmitLatencyBoundEnabled() noexcept {
    const int ov = g_submit_latency_bound_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_SUBMIT_LATENCY_BOUND") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetSubmitLatencyBoundForTest(int mode) noexcept {
    g_submit_latency_bound_override.store(mode, std::memory_order_relaxed);
    SyncDirectSubmitModesToCore();
}

bool SubmitLatencyTraceEnabled() noexcept {
    const int ov = g_submit_latency_trace_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_SUBMIT_LATENCY_TRACE") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetSubmitLatencyTraceForTest(int mode) noexcept {
    g_submit_latency_trace_override.store(mode, std::memory_order_relaxed);
    SyncDirectSubmitModesToCore();
}

namespace SubmitLatencyTrace {

u64 NowNs() noexcept {
    return RenderAbi::RequireRenderApi()->latency_trace_now_ns();
}

void RecordUs(Metric metric, u32 duration_us) noexcept {
    RenderAbi::RequireRenderApi()->latency_trace_record_us(static_cast<uint32_t>(metric),
                                                           duration_us);
}

void RecordNs(Metric metric, u64 duration_ns) noexcept {
    RenderAbi::RequireRenderApi()->latency_trace_record_ns(static_cast<uint32_t>(metric),
                                                           duration_ns);
}

void NoteSubmitReturnedNs(u64 submit_return_ns) noexcept {
    RenderAbi::RequireRenderApi()->latency_trace_note_submit_returned_ns(submit_return_ns);
}

void NoteNextEnqueueOrSubmitNs(u64 ts_ns) noexcept {
    RenderAbi::RequireRenderApi()->latency_trace_note_next_enqueue_ns(ts_ns);
}

Snapshot TakeWindowSnapshotAndReset() noexcept {
    BineGpuLatencySnapshot abi_snap{};
    bine_gpu_latency_snapshot_init(&abi_snap);
    (void)RenderAbi::RequireRenderApi()->latency_trace_take_snapshot_and_reset(&abi_snap);
    Snapshot out{};
    for (u32 m = 0u; m < kMetricCount; ++m) {
        out.metrics[m].sample_count = abi_snap.metrics[m].sample_count;
        out.metrics[m].p50_us = abi_snap.metrics[m].p50_us;
        out.metrics[m].p95_us = abi_snap.metrics[m].p95_us;
        out.metrics[m].p99_us = abi_snap.metrics[m].p99_us;
        out.metrics[m].max_us = abi_snap.metrics[m].max_us;
    }
    return out;
}

std::size_t FormatSummaryLine(const Snapshot& snap, char* out_buf, std::size_t out_cap) noexcept {
    if (out_buf == nullptr || out_cap == 0u) {
        return 0u;
    }
    BineGpuLatencySnapshot abi_snap{};
    bine_gpu_latency_snapshot_init(&abi_snap);
    for (u32 m = 0u; m < kMetricCount; ++m) {
        abi_snap.metrics[m].sample_count = snap.metrics[m].sample_count;
        abi_snap.metrics[m].p50_us = snap.metrics[m].p50_us;
        abi_snap.metrics[m].p95_us = snap.metrics[m].p95_us;
        abi_snap.metrics[m].p99_us = snap.metrics[m].p99_us;
        abi_snap.metrics[m].max_us = snap.metrics[m].max_us;
    }
    const uint32_t cap32 =
        static_cast<uint32_t>(std::min<std::size_t>(out_cap, 0xFFFF'FFFFull));
    return RenderAbi::RequireRenderApi()->latency_trace_format_summary(&abi_snap, out_buf, cap32);
}

void OnFlipMaybePrint(std::chrono::steady_clock::time_point now) noexcept {
    const bool enabled = SubmitLatencyTraceEnabled();
    if (!enabled) {
        return;
    }
    const u64 now_ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
    RenderAbi::RequireRenderApi()->latency_trace_on_flip_maybe_print(now_ns, 1);
}

void ResetForTest() noexcept {
    RenderAbi::RequireRenderApi()->latency_trace_reset();
}

} // namespace SubmitLatencyTrace

DirectSubmitPool::DirectSubmitPool() noexcept {
    for (u32 i = 0; i < kBatchPoolSize; ++i) {
        batches_[i].pool_index = i;
    }
    SyncDirectSubmitModesToCore();
    handle_ = RenderAbi::RequireRenderApi()->direct_submit_pool_create();
}

DirectSubmitPool::DirectSubmitPool(DirectSubmitHooks hooks) : DirectSubmitPool() {
    Start(std::move(hooks));
}

DirectSubmitPool::~DirectSubmitPool() {
    Shutdown();
    if (handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->direct_submit_pool_destroy(handle_);
        handle_ = nullptr;
    }
}

void DirectSubmitPool::ResetPoolTrampoline(void* user_data, uint32_t batch_index) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self == nullptr || batch_index >= kBatchPoolSize) {
            return;
        }
        DirectSubmitBatch& batch = self->batches_[batch_index];
        if (batch.needs_pool_reset) {
            if (self->hooks_.reset_pool) {
                self->hooks_.reset_pool(batch);
            }
            batch.PrepareAfterPoolReset();
        }
    } catch (...) {
    }
}

void DirectSubmitPool::SubmitSingleTrampoline(void* user_data, uint32_t batch_index,
                                              uint64_t enqueue_ts_ns, uint32_t* inout_aborted) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self == nullptr || batch_index >= kBatchPoolSize) {
            return;
        }
        DirectSubmitBatch& batch = self->batches_[batch_index];
        batch.enqueue_ts_ns = enqueue_ts_ns;
        if (self->hooks_.submit_batch) {
            self->hooks_.submit_batch(batch);
        }
        if (inout_aborted != nullptr && batch.submit_aborted) {
            *inout_aborted = 1u;
        }
    } catch (...) {
        if (inout_aborted != nullptr) {
            *inout_aborted = 1u;
        }
    }
}

void DirectSubmitPool::SubmitMultiTrampoline(void* user_data, const uint32_t* batch_indices,
                                             const uint64_t* enqueue_ts_ns, uint32_t count,
                                             uint32_t* out_aborted_mask) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self == nullptr || batch_indices == nullptr || count == 0u) {
            return;
        }
        const u32 n = std::min<u32>(count, kBatchPoolSize);
        std::array<DirectSubmitBatch*, kBatchPoolSize> burst{};
        for (u32 i = 0u; i < n; ++i) {
            const u32 idx = batch_indices[i];
            DirectSubmitBatch& b = self->batches_[idx];
            if (enqueue_ts_ns != nullptr) {
                b.enqueue_ts_ns = enqueue_ts_ns[i];
            }
            burst[i] = &b;
        }
        if (self->hooks_.submit_batches) {
            self->hooks_.submit_batches(std::span<DirectSubmitBatch* const>{burst.data(), n});
        }
        if (out_aborted_mask != nullptr) {
            uint32_t mask = 0u;
            for (u32 i = 0u; i < n; ++i) {
                if (burst[i]->submit_aborted) {
                    mask |= (1u << i);
                }
            }
            *out_aborted_mask = mask;
        }
    } catch (...) {
        if (out_aborted_mask != nullptr) {
            *out_aborted_mask = 0xFFFF'FFFFu;
        }
    }
}

void DirectSubmitPool::RetireBatchTrampoline(void* user_data, uint32_t batch_index) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self == nullptr || batch_index >= kBatchPoolSize) {
            return;
        }
        DirectSubmitBatch& batch = self->batches_[batch_index];
        for (auto& cleanup : batch.deferred_cleanups) {
            if (cleanup) {
                cleanup();
            }
        }
        batch.deferred_cleanups.clear();
    } catch (...) {
    }
}

uint64_t DirectSubmitPool::QueryCompletedTickTrampoline(void* user_data) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self != nullptr && self->hooks_.query_completed_tick) {
            return self->hooks_.query_completed_tick();
        }
    } catch (...) {
    }
    return 0ull;
}

void DirectSubmitPool::WaitForTickTrampoline(void* user_data, uint64_t target_tick) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self != nullptr && self->hooks_.wait_for_tick) {
            self->hooks_.wait_for_tick(target_tick);
        }
    } catch (...) {
    }
}

int32_t DirectSubmitPool::HasUrgentWaiterTrampoline(void* user_data) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self != nullptr && self->hooks_.has_urgent_waiter) {
            return self->hooks_.has_urgent_waiter() ? 1 : 0;
        }
    } catch (...) {
    }
    return 0;
}

void DirectSubmitPool::OnWorkerStartTrampoline(void* user_data) {
    try {
        auto* self = static_cast<DirectSubmitPool*>(user_data);
        if (self == nullptr) {
            return;
        }
        self->worker_tid_.store(std::this_thread::get_id(), std::memory_order_release);
        if (self->hooks_.on_worker_start) {
            self->hooks_.on_worker_start();
        }
    } catch (...) {
    }
}

uint32_t DirectSubmitPool::QueryModesTrampoline(void* /*user_data*/) {
    return CurrentDirectModeMask();
}

void DirectSubmitPool::Start(DirectSubmitHooks hooks) {
    bool expected = false;
    if (!started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    hooks_ = std::move(hooks);
    SyncDirectSubmitModesToCore();

    BineGpuDirectSubmitHooks abi_hooks{};
    bine_gpu_direct_submit_hooks_init(&abi_hooks);
    abi_hooks.reset_pool_fn = &DirectSubmitPool::ResetPoolTrampoline;
    abi_hooks.submit_batch_fn =
        hooks_.submit_batch ? &DirectSubmitPool::SubmitSingleTrampoline : nullptr;
    abi_hooks.submit_batches_fn =
        hooks_.submit_batches ? &DirectSubmitPool::SubmitMultiTrampoline : nullptr;
    abi_hooks.retire_batch_fn = &DirectSubmitPool::RetireBatchTrampoline;
    abi_hooks.query_completed_tick_fn =
        hooks_.query_completed_tick ? &DirectSubmitPool::QueryCompletedTickTrampoline : nullptr;
    abi_hooks.wait_for_tick_fn =
        hooks_.wait_for_tick ? &DirectSubmitPool::WaitForTickTrampoline : nullptr;
    abi_hooks.has_urgent_waiter_fn =
        hooks_.has_urgent_waiter ? &DirectSubmitPool::HasUrgentWaiterTrampoline : nullptr;
    abi_hooks.on_worker_start_fn = &DirectSubmitPool::OnWorkerStartTrampoline;
    abi_hooks.query_modes_fn = &DirectSubmitPool::QueryModesTrampoline;
    abi_hooks.user_data = this;

    (void)RenderAbi::RequireRenderApi()->direct_submit_pool_start(handle_, &abi_hooks);
}

DirectSubmitBatch* DirectSubmitPool::AcquireFreeBatch() {
    uint32_t idx = 0u;
    if (RenderAbi::RequireRenderApi()->direct_submit_pool_acquire_free(handle_, &idx) == 0 ||
        idx >= kBatchPoolSize) {
        std::abort();
    }
    DirectSubmitBatch& batch = batches_[idx];
    if (batch.needs_pool_reset) {
        if (hooks_.reset_pool) {
            hooks_.reset_pool(batch);
        }
        batch.PrepareAfterPoolReset();
    }
    return &batch;
}

void DirectSubmitPool::EnqueueSubmit(DirectSubmitBatch* batch) {
    if (batch == nullptr) {
        return;
    }
    batch->needs_pool_reset = true;
    batch->submit_aborted = false;

    const bool trace_lat = SubmitLatencyTraceEnabled();
    if (trace_lat) [[unlikely]] {
        SyncDirectSubmitModesToCore();
        batch->enqueue_ts_ns = SubmitLatencyTrace::NowNs();
    } else {
        batch->enqueue_ts_ns = 0ull;
    }

    BineGpuDirectBatchMeta meta{};
    bine_gpu_direct_batch_meta_init(&meta);
    meta.timeline_tick = batch->timeline_tick;
    meta.batch_seq = batch->batch_seq;
    meta.enqueue_ts_ns = batch->enqueue_ts_ns;
    meta.pool_index = batch->pool_index;
    uint32_t flags = BINE_GPU_DIRECT_BATCH_NEEDS_POOL_RESET;
    if (batch->is_frame_end) {
        flags |= BINE_GPU_DIRECT_BATCH_IS_FRAME_END;
    }
    if (batch->urgent_flush) {
        flags |= BINE_GPU_DIRECT_BATCH_URGENT_FLUSH;
    }
    if (batch->needs_copy_wait) {
        flags |= BINE_GPU_DIRECT_BATCH_NEEDS_COPY_WAIT;
    }
    meta.flags = flags;

    if (RenderAbi::RequireRenderApi()->direct_submit_pool_enqueue(handle_, &meta) == 0) {
        std::abort();
    }
}

void DirectSubmitPool::WakeConsumer() noexcept {
    RenderAbi::RequireRenderApi()->direct_submit_pool_wake(handle_);
}

void DirectSubmitPool::Drain() {
    RenderAbi::RequireRenderApi()->direct_submit_pool_drain(handle_);
}

void DirectSubmitPool::Shutdown() {
    RenderAbi::RequireRenderApi()->direct_submit_pool_shutdown(handle_);
    started_.store(false, std::memory_order_release);
}

BineGpuDirectSubmitStats DirectSubmitPool::ReadStats() const noexcept {
    BineGpuDirectSubmitStats st{};
    bine_gpu_direct_submit_stats_init(&st);
    (void)RenderAbi::RequireRenderApi()->direct_submit_pool_get_stats(handle_, &st);
    return st;
}

u32 DirectSubmitPool::QueuedSubmitCount() const noexcept {
    return ReadStats().queued_submits;
}

u32 DirectSubmitPool::FreeBatchCount() const noexcept {
    return ReadStats().free_batches;
}

u64 DirectSubmitPool::PendingBatchCount() const noexcept {
    return ReadStats().pending_batches;
}

u64 DirectSubmitPool::SubmittedBatchCount() const noexcept {
    return ReadStats().submitted_batches;
}

u64 DirectSubmitPool::SubmittedMultiCallCount() const noexcept {
    return ReadStats().submitted_multi_calls;
}

u64 DirectSubmitPool::RetiredBatchCount() const noexcept {
    return ReadStats().retired_batches;
}

u64 DirectSubmitPool::LastRetiredTick() const noexcept {
    return ReadStats().last_retired_tick;
}

u64 DirectSubmitPool::ConsumerWakeups() const noexcept {
    return ReadStats().consumer_wakeups;
}

u64 DirectSubmitPool::ConsumerPollWakeups() const noexcept {
    return ReadStats().consumer_poll_wakeups;
}

u64 DirectSubmitPool::HarvestCallCount() const noexcept {
    return ReadStats().harvest_calls;
}

} // namespace Vulkan
