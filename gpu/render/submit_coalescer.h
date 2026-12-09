// SPDX-License-Identifier: MPL-2.0
// SubmitCoalescer & PendingGpuLabelTable: thin C++ adapters over
// `bine-sdk/include/bine/gpu_render_abi.h` with zero steady-state heap allocations.
#pragma once

#include <cstdint>
#include <functional>

#include <bine/gpu_render_abi.h>

namespace Vulkan {

struct SubmitCoalescerConfig {
    bool enabled = true;
    bool eop_latency_flush = false;
    std::uint32_t max_units = 768u;
    std::uint32_t idle_min_units = 192u;
    std::uint32_t small_submit_units = 32u;
    std::uint64_t max_coalesce_us = 6000ull;

    [[nodiscard]] constexpr std::uint64_t MaxCoalesceNs() const noexcept {
        return max_coalesce_us * 1000ull;
    }

    [[nodiscard]] static SubmitCoalescerConfig FromEnv() noexcept;
};

enum class FlushAction : std::uint8_t {
    Defer = 0,
    FlushNow = 1,
};

enum class FlushReason : std::uint8_t {
    None = 0,
    ExplicitSync = 1,
    MaxUnits = 2,
    MaxCoalesceWindow = 3,
    GpuIdle = 4,
    GpuDraining = 5,
    CpuObservedBoundary = 6,
};

/// Explicit CPU-observed dependency flags marked on an open timeline tick under
/// `BB_EOP_LATENCY_FLUSH=1` without breaking batching on ordinary intra-frame GPU markers.
enum class CpuBoundaryKind : std::uint32_t {
    None = 0u,
    PendingIrq = 1u << 0,
    GuestWait = 1u << 1,
    SubmitDone = 1u << 2,
    WaitRegMemStall = 1u << 3,
    CpPause = 1u << 4,
};

struct FlushDecision {
    FlushAction action = FlushAction::Defer;
    FlushReason reason = FlushReason::None;
    std::uint64_t next_wakeup_ns = 0;
};

struct BoundaryInputs {
    std::uint64_t current_tick = 0;
    std::uint64_t now_ns = 0;
    std::uint32_t recorded_units = 0;
    std::uint32_t unsubmitted_gpu_labels = 0;
    std::uint32_t more_queued_submits = 0;
    bool has_cpu_signals = false;
    bool explicit_sync = false;
    bool eop_latency_flush = false;
    bool cpu_observed_boundary = false;
    std::function<bool()> is_gpu_idle_fn{};
    std::function<bool()> is_gpu_draining_fn{};
};

/// Fixed-size, heap-allocation-free table of recent GPU-written label values backed by `BineCore`.
class PendingGpuLabelTable {
public:
    static constexpr std::uint32_t kRingSize = 512u;
    static constexpr std::uint32_t kRingMask = kRingSize - 1u;
    static constexpr std::uint32_t kHashSize = 1024u;
    static constexpr std::uint32_t kHashMask = kHashSize - 1u;
    static constexpr std::uint16_t kEmptySlot = 0xFFFFu;

    PendingGpuLabelTable() noexcept;
    ~PendingGpuLabelTable();

    PendingGpuLabelTable(const PendingGpuLabelTable&) = delete;
    PendingGpuLabelTable& operator=(const PendingGpuLabelTable&) = delete;

    void Record(std::uint64_t address, std::uint64_t value, std::uint64_t tick) noexcept;

    [[nodiscard]] bool LookupLatest(std::uint64_t address, std::uint64_t completed_tick,
                                    std::uint64_t& out_value,
                                    std::uint64_t* out_tick = nullptr) const noexcept;

    void Clear() noexcept;

private:
    BineGpuLabelTableHandle handle_{nullptr};
};

/// Coalesces submission-boundary flushes and tracks pending GPU-written labels via `BineCore`.
class SubmitCoalescer {
public:
    SubmitCoalescer() noexcept;
    explicit SubmitCoalescer(SubmitCoalescerConfig config) noexcept;
    ~SubmitCoalescer();

    SubmitCoalescer(const SubmitCoalescer&) = delete;
    SubmitCoalescer& operator=(const SubmitCoalescer&) = delete;

    [[nodiscard]] bool Enabled() const noexcept {
        return config_.enabled;
    }

    [[nodiscard]] bool EopLatencyFlushEnabled() const noexcept {
        return config_.eop_latency_flush;
    }

    [[nodiscard]] const SubmitCoalescerConfig& Config() const noexcept {
        return config_;
    }

    void RecordGpuLabel(std::uint64_t address, std::uint64_t value, std::uint64_t tick,
                        std::uint64_t now_ns) noexcept;

    void MarkCpuObservedBoundary(std::uint64_t tick, CpuBoundaryKind kind) noexcept;
    void MarkCpuObservedBoundaryMask(std::uint64_t tick, std::uint32_t mask) noexcept;

    [[nodiscard]] std::uint32_t CpuObservedBoundaryFlags(std::uint64_t current_tick) const noexcept;
    [[nodiscard]] bool HasCpuObservedBoundary(std::uint64_t current_tick) const noexcept {
        return CpuObservedBoundaryFlags(current_tick) != 0u;
    }

    [[nodiscard]] bool LookupLatestGpuLabel(std::uint64_t address, std::uint64_t completed_tick,
                                            std::uint64_t& out_value,
                                            std::uint64_t* out_tick = nullptr) const noexcept;

    [[nodiscard]] bool LookupLatestGpuLabel(std::uint64_t address, std::uint64_t& out_value,
                                            std::uint64_t* out_tick = nullptr) const noexcept;

    void OnTickCompleted(std::uint64_t completed_tick) noexcept;

    [[nodiscard]] std::uint64_t CompletedTick() const noexcept;

    [[nodiscard]] bool HasUnsubmitted(std::uint64_t current_tick) const noexcept;

    [[nodiscard]] std::uint32_t UnsubmittedGpuLabelCount(std::uint64_t current_tick) const noexcept;

    [[nodiscard]] std::uint64_t UnflushedDeadlineNs(std::uint64_t current_tick) const noexcept;

    void OnFlushed(std::uint64_t next_tick, std::uint64_t now_ns) noexcept;

    void NoteFlushTelemetry(std::uint32_t recorded_units, bool eop_latency_triggered) noexcept;

    [[nodiscard]] std::uint64_t EopLatencyFlushes() const noexcept;

    [[nodiscard]] std::uint64_t SmallSubmits() const noexcept;

    void ExchangeTelemetry(std::uint64_t& out_eop_flushes,
                           std::uint64_t& out_small_submits) noexcept;

    void SetPendingCpuSignals(std::uint32_t count) noexcept;

    [[nodiscard]] std::uint32_t PendingCpuSignals() const noexcept;

    [[nodiscard]] FlushDecision DecideBoundary(const BoundaryInputs& in);

private:
    SubmitCoalescerConfig config_{};
    BineGpuSubmitCoalescerHandle handle_{nullptr};
};

} // namespace Vulkan
