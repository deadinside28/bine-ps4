// SPDX-License-Identifier: MPL-2.0
// SubmitCoalescer & PendingGpuLabelTable adapter over `BineGpuRenderApi` (`libbine_core.so`).

#include "render/submit_coalescer.h"

#include <algorithm>

#include "render/render_abi_loader.h"
#include "shim/bb_env.h"

namespace Vulkan {

namespace {

int32_t IsGpuIdleTrampoline(void* user_data) noexcept {
    try {
        const auto* in = static_cast<const BoundaryInputs*>(user_data);
        return (in != nullptr && in->is_gpu_idle_fn && in->is_gpu_idle_fn()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int32_t IsGpuDrainingTrampoline(void* user_data) noexcept {
    try {
        const auto* in = static_cast<const BoundaryInputs*>(user_data);
        return (in != nullptr && in->is_gpu_draining_fn && in->is_gpu_draining_fn()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

BineGpuSubmitCoalescerConfig ToAbiConfig(const SubmitCoalescerConfig& cfg) noexcept {
    BineGpuSubmitCoalescerConfig abi{};
    bine_gpu_submit_coalescer_config_init(&abi);
    abi.enabled = cfg.enabled ? 1u : 0u;
    abi.eop_latency_flush = cfg.eop_latency_flush ? 1u : 0u;
    abi.max_units = cfg.max_units;
    abi.idle_min_units = cfg.idle_min_units;
    abi.small_submit_units = cfg.small_submit_units;
    abi.max_coalesce_us = cfg.max_coalesce_us;
    return abi;
}

} // namespace

SubmitCoalescerConfig SubmitCoalescerConfig::FromEnv() noexcept {
    static const SubmitCoalescerConfig cfg = [] {
        SubmitCoalescerConfig out{};
        out.enabled = bb_env_on("BB_SUBMIT_COALESCE") != 0;
        out.eop_latency_flush = bb_env_on("BB_EOP_LATENCY_FLUSH") != 0;
        const long long max_units = bb_env_int("BB_SUBMIT_COALESCE_MAX_UNITS", 768ll);
        out.max_units = static_cast<std::uint32_t>(std::clamp(max_units, 1ll, 1ll << 20));
        const long long idle_min = bb_env_int("BB_SUBMIT_COALESCE_IDLE_MIN_UNITS", 192ll);
        out.idle_min_units = static_cast<std::uint32_t>(std::clamp(idle_min, 0ll, 1ll << 20));
        const long long max_us = bb_env_int("BB_SUBMIT_COALESCE_MAX_US", 6000ll);
        out.max_coalesce_us = static_cast<std::uint64_t>(std::clamp(max_us, 0ll, 1'000'000ll));
        return out;
    }();
    SubmitCoalescerConfig live = cfg;
    live.eop_latency_flush = BB_ENV_CACHED_BOOL("BB_EOP_LATENCY_FLUSH", 0);
    return live;
}

PendingGpuLabelTable::PendingGpuLabelTable() noexcept
    : handle_{RenderAbi::RequireRenderApi()->label_table_create()} {}

PendingGpuLabelTable::~PendingGpuLabelTable() {
    if (handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->label_table_destroy(handle_);
        handle_ = nullptr;
    }
}

void PendingGpuLabelTable::Record(std::uint64_t address, std::uint64_t value,
                                  std::uint64_t tick) noexcept {
    RenderAbi::RequireRenderApi()->label_table_record(handle_, address, value, tick);
}

bool PendingGpuLabelTable::LookupLatest(std::uint64_t address, std::uint64_t completed_tick,
                                        std::uint64_t& out_value,
                                        std::uint64_t* out_tick) const noexcept {
    uint64_t val = 0;
    uint64_t tick = 0;
    const int32_t found = RenderAbi::RequireRenderApi()->label_table_lookup_latest(
        handle_, address, completed_tick, &val, out_tick != nullptr ? &tick : nullptr);
    if (found == 0) {
        return false;
    }
    out_value = val;
    if (out_tick != nullptr) {
        *out_tick = tick;
    }
    return true;
}

void PendingGpuLabelTable::Clear() noexcept {
    RenderAbi::RequireRenderApi()->label_table_clear(handle_);
}

SubmitCoalescer::SubmitCoalescer() noexcept : SubmitCoalescer(SubmitCoalescerConfig::FromEnv()) {}

SubmitCoalescer::SubmitCoalescer(SubmitCoalescerConfig config) noexcept : config_{config} {
    const BineGpuSubmitCoalescerConfig abi_cfg = ToAbiConfig(config_);
    handle_ = RenderAbi::RequireRenderApi()->submit_coalescer_create(&abi_cfg);
}

SubmitCoalescer::~SubmitCoalescer() {
    if (handle_ != nullptr) {
        RenderAbi::RequireRenderApi()->submit_coalescer_destroy(handle_);
        handle_ = nullptr;
    }
}

void SubmitCoalescer::RecordGpuLabel(std::uint64_t address, std::uint64_t value,
                                     std::uint64_t tick, std::uint64_t now_ns) noexcept {
    RenderAbi::RequireRenderApi()->submit_coalescer_record_gpu_label(handle_, address, value, tick,
                                                                     now_ns);
}

void SubmitCoalescer::MarkCpuObservedBoundary(std::uint64_t tick, CpuBoundaryKind kind) noexcept {
    MarkCpuObservedBoundaryMask(tick, static_cast<std::uint32_t>(kind));
}

void SubmitCoalescer::MarkCpuObservedBoundaryMask(std::uint64_t tick,
                                                  std::uint32_t mask) noexcept {
    RenderAbi::RequireRenderApi()->submit_coalescer_mark_cpu_boundary_mask(handle_, tick, mask);
}

std::uint32_t SubmitCoalescer::CpuObservedBoundaryFlags(
    std::uint64_t current_tick) const noexcept {
    return RenderAbi::RequireRenderApi()->submit_coalescer_get_cpu_boundary_flags(handle_,
                                                                                  current_tick);
}

bool SubmitCoalescer::LookupLatestGpuLabel(std::uint64_t address, std::uint64_t completed_tick,
                                           std::uint64_t& out_value,
                                           std::uint64_t* out_tick) const noexcept {
    uint64_t val = 0;
    uint64_t tick = 0;
    const int32_t ok = RenderAbi::RequireRenderApi()->submit_coalescer_lookup_latest_gpu_label(
        handle_, address, completed_tick, /*use_internal_completed=*/0, &val,
        out_tick != nullptr ? &tick : nullptr);
    if (ok == 0) {
        return false;
    }
    out_value = val;
    if (out_tick != nullptr) {
        *out_tick = tick;
    }
    return true;
}

bool SubmitCoalescer::LookupLatestGpuLabel(std::uint64_t address, std::uint64_t& out_value,
                                           std::uint64_t* out_tick) const noexcept {
    uint64_t val = 0;
    uint64_t tick = 0;
    const int32_t ok = RenderAbi::RequireRenderApi()->submit_coalescer_lookup_latest_gpu_label(
        handle_, address, 0ull, /*use_internal_completed=*/1, &val,
        out_tick != nullptr ? &tick : nullptr);
    if (ok == 0) {
        return false;
    }
    out_value = val;
    if (out_tick != nullptr) {
        *out_tick = tick;
    }
    return true;
}

void SubmitCoalescer::OnTickCompleted(std::uint64_t completed_tick) noexcept {
    RenderAbi::RequireRenderApi()->submit_coalescer_on_tick_completed(handle_, completed_tick);
}

std::uint64_t SubmitCoalescer::CompletedTick() const noexcept {
    return RenderAbi::RequireRenderApi()->submit_coalescer_get_completed_tick(handle_);
}

bool SubmitCoalescer::HasUnsubmitted(std::uint64_t current_tick) const noexcept {
    return RenderAbi::RequireRenderApi()->submit_coalescer_has_unsubmitted(handle_, current_tick) !=
           0;
}

std::uint32_t SubmitCoalescer::UnsubmittedGpuLabelCount(std::uint64_t current_tick) const noexcept {
    return RenderAbi::RequireRenderApi()->submit_coalescer_unsubmitted_gpu_label_count(
        handle_, current_tick);
}

std::uint64_t SubmitCoalescer::UnflushedDeadlineNs(std::uint64_t current_tick) const noexcept {
    return RenderAbi::RequireRenderApi()->submit_coalescer_unflushed_deadline_ns(handle_,
                                                                                 current_tick);
}

void SubmitCoalescer::OnFlushed(std::uint64_t next_tick, std::uint64_t now_ns) noexcept {
    RenderAbi::RequireRenderApi()->submit_coalescer_on_flushed(handle_, next_tick, now_ns);
}

void SubmitCoalescer::NoteFlushTelemetry(std::uint32_t recorded_units,
                                         bool eop_latency_triggered) noexcept {
    RenderAbi::RequireRenderApi()->submit_coalescer_note_flush_telemetry(
        handle_, recorded_units, eop_latency_triggered ? 1 : 0);
}

std::uint64_t SubmitCoalescer::EopLatencyFlushes() const noexcept {
    uint64_t eop = 0;
    RenderAbi::RequireRenderApi()->submit_coalescer_get_telemetry(handle_, /*reset=*/0, &eop,
                                                                  nullptr);
    return eop;
}

std::uint64_t SubmitCoalescer::SmallSubmits() const noexcept {
    uint64_t small = 0;
    RenderAbi::RequireRenderApi()->submit_coalescer_get_telemetry(handle_, /*reset=*/0, nullptr,
                                                                  &small);
    return small;
}

void SubmitCoalescer::ExchangeTelemetry(std::uint64_t& out_eop_flushes,
                                        std::uint64_t& out_small_submits) noexcept {
    uint64_t eop = 0;
    uint64_t small = 0;
    RenderAbi::RequireRenderApi()->submit_coalescer_get_telemetry(handle_, /*reset=*/1, &eop,
                                                                  &small);
    out_eop_flushes = eop;
    out_small_submits = small;
}

void SubmitCoalescer::SetPendingCpuSignals(std::uint32_t count) noexcept {
    RenderAbi::RequireRenderApi()->submit_coalescer_set_pending_cpu_signals(handle_, count);
}

std::uint32_t SubmitCoalescer::PendingCpuSignals() const noexcept {
    return RenderAbi::RequireRenderApi()->submit_coalescer_get_pending_cpu_signals(handle_);
}

FlushDecision SubmitCoalescer::DecideBoundary(const BoundaryInputs& in) {
    BineGpuBoundaryInputs abi_in{};
    bine_gpu_boundary_inputs_init(&abi_in);
    abi_in.current_tick = in.current_tick;
    abi_in.now_ns = in.now_ns;
    abi_in.recorded_units = in.recorded_units;
    abi_in.unsubmitted_gpu_labels = in.unsubmitted_gpu_labels;
    abi_in.more_queued_submits = in.more_queued_submits;
    uint32_t flags = BINE_GPU_BOUNDARY_INPUT_NONE;
    if (in.has_cpu_signals) {
        flags |= BINE_GPU_BOUNDARY_INPUT_HAS_CPU_SIGNALS;
    }
    if (in.explicit_sync) {
        flags |= BINE_GPU_BOUNDARY_INPUT_EXPLICIT_SYNC;
    }
    if (in.eop_latency_flush) {
        flags |= BINE_GPU_BOUNDARY_INPUT_EOP_LATENCY_FLUSH;
    }
    if (in.cpu_observed_boundary) {
        flags |= BINE_GPU_BOUNDARY_INPUT_CPU_OBSERVED_BOUNDARY;
    }
    abi_in.flags = flags;
    abi_in.is_gpu_idle_fn = in.is_gpu_idle_fn ? &IsGpuIdleTrampoline : nullptr;
    abi_in.is_gpu_draining_fn = in.is_gpu_draining_fn ? &IsGpuDrainingTrampoline : nullptr;
    abi_in.user_data = const_cast<BoundaryInputs*>(&in);

    BineGpuFlushDecision abi_out{};
    bine_gpu_flush_decision_init(&abi_out);
    (void)RenderAbi::RequireRenderApi()->submit_coalescer_decide_boundary(handle_, &abi_in,
                                                                          &abi_out);
    FlushDecision out{};
    out.action = static_cast<FlushAction>(abi_out.action);
    out.reason = static_cast<FlushReason>(abi_out.reason);
    out.next_wakeup_ns = abi_out.next_wakeup_ns;
    return out;
}

} // namespace Vulkan
