// SPDX-License-Identifier: MPL-2.0
// SubmitCoalescer: coalesces libSceGnmDriver submission boundaries and tracks GPU-written labels
// in a fixed-size, lock-free-readable ring + open-addressed index without allocating empty CPU
// signal callbacks or waking bb:GpuSignals.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>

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
    PendingIrq = 1u << 0,      ///< Interrupt EOP (`IntSel != None`), semaphore signal, or CPU label
    GuestWait = 1u << 1,       ///< `WaitGpuIdle`, `WaitPreviousFrame`, or `sceKernelWaitEqueue`
    SubmitDone = 1u << 2,      ///< `sceGnmSubmitDone` frame boundary
    WaitRegMemStall = 1u << 3, ///< Unmet `WAIT_REG_MEM` stall on the command processor
    CpPause = 1u << 4,         ///< Command processor pausing with unsubmitted EOP work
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

/// Fixed-size, heap-allocation-free table of recent GPU-written label values (512-entry ring
/// indexed by a 1024-slot tombstone-free open-addressed hash table, protected by a seqlock for
/// lock-free O(1) lookups).
class PendingGpuLabelTable {
public:
    static constexpr std::uint32_t kRingSize = 512u;
    static constexpr std::uint32_t kRingMask = kRingSize - 1u;
    static constexpr std::uint32_t kHashSize = 1024u;
    static constexpr std::uint32_t kHashMask = kHashSize - 1u;
    static constexpr std::uint16_t kEmptySlot = 0xFFFFu;

    PendingGpuLabelTable() noexcept;

    /// Records the latest GPU-written label `(address, value)` at timeline `tick`.
    void Record(std::uint64_t address, std::uint64_t value, std::uint64_t tick) noexcept;

    /// Returns true and writes `out_value` (and optionally `out_tick`) if `address` has a recorded
    /// entry whose `tick > completed_tick`.
    [[nodiscard]] bool LookupLatest(std::uint64_t address, std::uint64_t completed_tick,
                                    std::uint64_t& out_value,
                                    std::uint64_t* out_tick = nullptr) const noexcept;

    void Clear() noexcept;

private:
    struct Entry {
        std::atomic<std::uint64_t> address{0};
        std::atomic<std::uint64_t> value{0};
        std::atomic<std::uint64_t> tick{0};
        std::atomic<std::uint64_t> seq{0};
    };

    [[nodiscard]] static constexpr std::uint32_t HashAddr(std::uint64_t address) noexcept {
        std::uint64_t x = address >> 2;
        x ^= x >> 17;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 31;
        return static_cast<std::uint32_t>(x) & kHashMask;
    }

    void LockWriter() noexcept;
    void UnlockWriter() noexcept;
    void RemoveFromHash(std::uint64_t address, std::uint16_t expected_ring_idx) noexcept;

    alignas(64) std::atomic<std::uint64_t> seq_lock_{0};
    std::atomic_flag write_lock_ = ATOMIC_FLAG_INIT;
    std::uint64_t next_seq_ = 0;
    std::array<Entry, kRingSize> ring_{};
    std::array<std::atomic<std::uint16_t>, kHashSize> hash_table_{};
};

/// Coalesces submission-boundary flushes and tracks pending GPU-written labels for the
/// translation layer runtime.
class SubmitCoalescer {
public:
    SubmitCoalescer() noexcept;
    explicit SubmitCoalescer(SubmitCoalescerConfig config) noexcept;

    [[nodiscard]] bool Enabled() const noexcept {
        return config_.enabled;
    }

    [[nodiscard]] bool EopLatencyFlushEnabled() const noexcept {
        return config_.eop_latency_flush;
    }

    [[nodiscard]] const SubmitCoalescerConfig& Config() const noexcept {
        return config_;
    }

    /// Records a GPU-written label in the current open timeline tick without queueing a CPU
    /// callback on bb:GpuSignals.
    void RecordGpuLabel(std::uint64_t address, std::uint64_t value, std::uint64_t tick,
                        std::uint64_t now_ns) noexcept;

    /// Marks an explicit CPU-observed sync/IRQ/wait boundary on `tick` without forcing flushes on
    /// ordinary intra-frame GPU markers.
    void MarkCpuObservedBoundary(std::uint64_t tick, CpuBoundaryKind kind) noexcept;
    void MarkCpuObservedBoundaryMask(std::uint64_t tick, std::uint32_t mask) noexcept;

    [[nodiscard]] std::uint32_t CpuObservedBoundaryFlags(std::uint64_t current_tick) const noexcept;
    [[nodiscard]] bool HasCpuObservedBoundary(std::uint64_t current_tick) const noexcept {
        return CpuObservedBoundaryFlags(current_tick) != 0u;
    }

    /// O(1) lock-free lookup of the newest GPU-written label for `address` with
    /// `tick > completed_tick`.
    [[nodiscard]] bool LookupLatestGpuLabel(std::uint64_t address, std::uint64_t completed_tick,
                                            std::uint64_t& out_value,
                                            std::uint64_t* out_tick = nullptr) const noexcept;

    /// Overload using the last completed tick reported via `OnTickCompleted`.
    [[nodiscard]] bool LookupLatestGpuLabel(std::uint64_t address, std::uint64_t& out_value,
                                            std::uint64_t* out_tick = nullptr) const noexcept;

    /// Advances the known GPU-completed tick watermark.
    void OnTickCompleted(std::uint64_t completed_tick) noexcept;

    [[nodiscard]] std::uint64_t CompletedTick() const noexcept {
        return completed_tick_.load(std::memory_order_acquire);
    }

    /// True if GPU-written labels have been recorded into `current_tick` and not yet flushed.
    [[nodiscard]] bool HasUnsubmitted(std::uint64_t current_tick) const noexcept;

    /// Number of GPU-written labels recorded into `current_tick` since the last flush.
    [[nodiscard]] std::uint32_t UnsubmittedGpuLabelCount(std::uint64_t current_tick) const noexcept;

    /// Armed anti-spin-wait flush deadline (steady_clock ns) for `current_tick`, or 0 if none.
    [[nodiscard]] std::uint64_t UnflushedDeadlineNs(std::uint64_t current_tick) const noexcept;

    /// Resets per-tick unflushed tracking after `Rasterizer::Flush()` advances the timeline tick.
    void OnFlushed(std::uint64_t next_tick, std::uint64_t now_ns) noexcept;

    /// Records flush telemetry when diagnostic counters are enabled.
    void NoteFlushTelemetry(std::uint32_t recorded_units, bool eop_latency_triggered) noexcept;

    [[nodiscard]] std::uint64_t EopLatencyFlushes() const noexcept {
        return eop_latency_flushes_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t SmallSubmits() const noexcept {
        return small_submits_.load(std::memory_order_relaxed);
    }

    void ExchangeTelemetry(std::uint64_t& out_eop_flushes,
                           std::uint64_t& out_small_submits) noexcept {
        out_eop_flushes = eop_latency_flushes_.exchange(0, std::memory_order_relaxed);
        out_small_submits = small_submits_.exchange(0, std::memory_order_relaxed);
    }

    void SetPendingCpuSignals(std::uint32_t count) noexcept {
        pending_cpu_signals_.store(count, std::memory_order_release);
    }

    [[nodiscard]] std::uint32_t PendingCpuSignals() const noexcept {
        return pending_cpu_signals_.load(std::memory_order_acquire);
    }

    /// Pure policy decision for a submission or batch boundary.
    [[nodiscard]] FlushDecision DecideBoundary(const BoundaryInputs& in) noexcept;

private:
    std::uint64_t EnsureFirstUnflushedNs(std::uint64_t current_tick,
                                         std::uint64_t now_ns) noexcept;

    SubmitCoalescerConfig config_{};
    PendingGpuLabelTable label_table_{};
    std::atomic<std::uint64_t> completed_tick_{0};
    std::atomic<std::uint64_t> unflushed_tick_{0};
    std::atomic<std::uint32_t> unflushed_gpu_labels_{0};
    std::atomic<std::uint64_t> first_unflushed_ns_{0};
    std::atomic<std::uint64_t> unflushed_deadline_ns_{0};
    std::atomic<std::uint32_t> pending_cpu_signals_{0};
    std::atomic<std::uint64_t> cpu_boundary_tick_{0};
    std::atomic<std::uint32_t> cpu_boundary_flags_{0};
    std::atomic<std::uint64_t> eop_latency_flushes_{0};
    std::atomic<std::uint64_t> small_submits_{0};
};

} // namespace Vulkan
