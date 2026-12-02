// SPDX-License-Identifier: MPL-2.0
// SubmitCoalescer implementation: lock-free-readable GPU label table and submission-boundary
// coalescing policy for the PS4-to-Vulkan translation layer.

#include "render/submit_coalescer.h"

#include <algorithm>
#include <cstdlib>

#include "shim/bb_env.h"

namespace Vulkan {

namespace {

inline void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

} // namespace

SubmitCoalescerConfig SubmitCoalescerConfig::FromEnv() noexcept {
    static const SubmitCoalescerConfig cfg = [] {
        SubmitCoalescerConfig out{};
        out.enabled = !bb_env_off("BB_SUBMIT_COALESCE");
        const long long max_units = bb_env_int("BB_SUBMIT_COALESCE_MAX_UNITS", 768ll);
        out.max_units = static_cast<std::uint32_t>(std::clamp(max_units, 1ll, 1ll << 20));
        const long long idle_min = bb_env_int("BB_SUBMIT_COALESCE_IDLE_MIN_UNITS", 192ll);
        out.idle_min_units = static_cast<std::uint32_t>(std::clamp(idle_min, 0ll, 1ll << 20));
        const long long max_us = bb_env_int("BB_SUBMIT_COALESCE_MAX_US", 1500ll);
        out.max_coalesce_us = static_cast<std::uint64_t>(std::clamp(max_us, 0ll, 1'000'000ll));
        return out;
    }();
    return cfg;
}

PendingGpuLabelTable::PendingGpuLabelTable() noexcept {
    for (auto& slot : hash_table_) {
        slot.store(kEmptySlot, std::memory_order_relaxed);
    }
}

void PendingGpuLabelTable::LockWriter() noexcept {
    while (write_lock_.test_and_set(std::memory_order_acquire)) {
        CpuRelax();
    }
}

void PendingGpuLabelTable::UnlockWriter() noexcept {
    write_lock_.clear(std::memory_order_release);
}

void PendingGpuLabelTable::RemoveFromHash(std::uint64_t address,
                                          std::uint16_t expected_ring_idx) noexcept {
    std::uint32_t slot = HashAddr(address);
    for (std::uint32_t probe = 0; probe < kHashSize; ++probe) {
        const std::uint16_t cur = hash_table_[slot].load(std::memory_order_relaxed);
        if (cur == kEmptySlot) {
            return;
        }
        if (cur == expected_ring_idx) {
            std::uint32_t hole = slot;
            std::uint32_t next = (hole + 1u) & kHashMask;
            for (std::uint32_t step = 0; step < kHashSize; ++step) {
                const std::uint16_t next_idx = hash_table_[next].load(std::memory_order_relaxed);
                if (next_idx == kEmptySlot) {
                    break;
                }
                const std::uint32_t home =
                    HashAddr(ring_[next_idx].address.load(std::memory_order_relaxed));
                const std::uint32_t dist_hole = (hole - home) & kHashMask;
                const std::uint32_t dist_next = (next - home) & kHashMask;
                if (dist_hole < dist_next) {
                    hash_table_[hole].store(next_idx, std::memory_order_relaxed);
                    hole = next;
                }
                next = (next + 1u) & kHashMask;
            }
            hash_table_[hole].store(kEmptySlot, std::memory_order_relaxed);
            return;
        }
        slot = (slot + 1u) & kHashMask;
    }
}

void PendingGpuLabelTable::Record(std::uint64_t address, std::uint64_t value,
                                  std::uint64_t tick) noexcept {
    if (address == 0) {
        return;
    }
    LockWriter();
    const std::uint64_t v = seq_lock_.load(std::memory_order_relaxed);
    seq_lock_.store(v + 1u, std::memory_order_release);

    const std::uint16_t ring_idx = static_cast<std::uint16_t>(next_seq_ & kRingMask);
    const std::uint64_t new_seq = ++next_seq_;

    // Evict any live occupant at `ring_idx` before reusing the ring slot.
    if (ring_[ring_idx].seq.load(std::memory_order_relaxed) != 0) {
        const std::uint64_t old_addr = ring_[ring_idx].address.load(std::memory_order_relaxed);
        RemoveFromHash(old_addr, ring_idx);
        ring_[ring_idx].seq.store(0, std::memory_order_relaxed);
    }

    // Update existing hash entry for `address` in place, or insert at the first empty slot.
    std::uint32_t slot = HashAddr(address);
    for (std::uint32_t probe = 0; probe < kHashSize; ++probe) {
        const std::uint16_t cur = hash_table_[slot].load(std::memory_order_relaxed);
        if (cur == kEmptySlot) {
            hash_table_[slot].store(ring_idx, std::memory_order_relaxed);
            break;
        }
        if (ring_[cur].address.load(std::memory_order_relaxed) == address) {
            // Supersede the previous ring entry so future eviction of `cur` does not disturb `slot`.
            ring_[cur].seq.store(0, std::memory_order_relaxed);
            hash_table_[slot].store(ring_idx, std::memory_order_relaxed);
            break;
        }
        slot = (slot + 1u) & kHashMask;
    }

    ring_[ring_idx].address.store(address, std::memory_order_relaxed);
    ring_[ring_idx].value.store(value, std::memory_order_relaxed);
    ring_[ring_idx].tick.store(tick, std::memory_order_relaxed);
    ring_[ring_idx].seq.store(new_seq, std::memory_order_relaxed);

    seq_lock_.store(v + 2u, std::memory_order_release);
    UnlockWriter();
}

bool PendingGpuLabelTable::LookupLatest(std::uint64_t address, std::uint64_t completed_tick,
                                        std::uint64_t& out_value,
                                        std::uint64_t* out_tick) const noexcept {
    if (address == 0) {
        return false;
    }
    for (;;) {
        const std::uint64_t v1 = seq_lock_.load(std::memory_order_acquire);
        if ((v1 & 1u) != 0) {
            CpuRelax();
            continue;
        }

        bool found = false;
        std::uint64_t cand_value = 0;
        std::uint64_t cand_tick = 0;
        std::uint32_t slot = HashAddr(address);
        for (std::uint32_t probe = 0; probe < kHashSize; ++probe) {
            const std::uint16_t idx = hash_table_[slot].load(std::memory_order_relaxed);
            if (idx == kEmptySlot) {
                break;
            }
            if (idx < kRingSize) {
                const auto& entry = ring_[idx];
                if (entry.seq.load(std::memory_order_relaxed) != 0 &&
                    entry.address.load(std::memory_order_relaxed) == address) {
                    cand_value = entry.value.load(std::memory_order_relaxed);
                    cand_tick = entry.tick.load(std::memory_order_relaxed);
                    found = true;
                    break;
                }
            }
            slot = (slot + 1u) & kHashMask;
        }

        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t v2 = seq_lock_.load(std::memory_order_relaxed);
        if (v1 != v2) {
            CpuRelax();
            continue;
        }

        if (!found || cand_tick <= completed_tick) {
            return false;
        }
        out_value = cand_value;
        if (out_tick != nullptr) {
            *out_tick = cand_tick;
        }
        return true;
    }
}

void PendingGpuLabelTable::Clear() noexcept {
    LockWriter();
    const std::uint64_t v = seq_lock_.load(std::memory_order_relaxed);
    seq_lock_.store(v + 1u, std::memory_order_release);

    next_seq_ = 0;
    for (auto& entry : ring_) {
        entry.address.store(0, std::memory_order_relaxed);
        entry.value.store(0, std::memory_order_relaxed);
        entry.tick.store(0, std::memory_order_relaxed);
        entry.seq.store(0, std::memory_order_relaxed);
    }
    for (auto& slot : hash_table_) {
        slot.store(kEmptySlot, std::memory_order_relaxed);
    }

    seq_lock_.store(v + 2u, std::memory_order_release);
    UnlockWriter();
}

SubmitCoalescer::SubmitCoalescer() noexcept : config_(SubmitCoalescerConfig::FromEnv()) {}

SubmitCoalescer::SubmitCoalescer(SubmitCoalescerConfig config) noexcept : config_(config) {}

std::uint64_t SubmitCoalescer::EnsureFirstUnflushedNs(std::uint64_t current_tick,
                                                      std::uint64_t now_ns) noexcept {
    const std::uint64_t tracked_tick = unflushed_tick_.load(std::memory_order_acquire);
    if (tracked_tick != current_tick) {
        unflushed_tick_.store(current_tick, std::memory_order_release);
        unflushed_gpu_labels_.store(0, std::memory_order_release);
        first_unflushed_ns_.store(now_ns, std::memory_order_release);
        unflushed_deadline_ns_.store(now_ns + config_.MaxCoalesceNs(), std::memory_order_release);
        return now_ns;
    }
    const std::uint64_t first = first_unflushed_ns_.load(std::memory_order_acquire);
    if (first == 0 && now_ns != 0) {
        first_unflushed_ns_.store(now_ns, std::memory_order_release);
        unflushed_deadline_ns_.store(now_ns + config_.MaxCoalesceNs(), std::memory_order_release);
        return now_ns;
    }
    return first;
}

void SubmitCoalescer::RecordGpuLabel(std::uint64_t address, std::uint64_t value,
                                     std::uint64_t tick, std::uint64_t now_ns) noexcept {
    label_table_.Record(address, value, tick);
    const std::uint64_t tracked_tick = unflushed_tick_.load(std::memory_order_acquire);
    if (tracked_tick != tick) {
        unflushed_tick_.store(tick, std::memory_order_release);
        first_unflushed_ns_.store(now_ns, std::memory_order_release);
        unflushed_deadline_ns_.store(now_ns + config_.MaxCoalesceNs(), std::memory_order_release);
        unflushed_gpu_labels_.store(1u, std::memory_order_release);
    } else {
        if (first_unflushed_ns_.load(std::memory_order_acquire) == 0 && now_ns != 0) {
            first_unflushed_ns_.store(now_ns, std::memory_order_release);
            unflushed_deadline_ns_.store(now_ns + config_.MaxCoalesceNs(),
                                         std::memory_order_release);
        }
        unflushed_gpu_labels_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

bool SubmitCoalescer::LookupLatestGpuLabel(std::uint64_t address, std::uint64_t completed_tick,
                                           std::uint64_t& out_value,
                                           std::uint64_t* out_tick) const noexcept {
    const std::uint64_t effective_completed =
        std::max(completed_tick, completed_tick_.load(std::memory_order_acquire));
    return label_table_.LookupLatest(address, effective_completed, out_value, out_tick);
}

bool SubmitCoalescer::LookupLatestGpuLabel(std::uint64_t address, std::uint64_t& out_value,
                                           std::uint64_t* out_tick) const noexcept {
    return label_table_.LookupLatest(address, completed_tick_.load(std::memory_order_acquire),
                                     out_value, out_tick);
}

void SubmitCoalescer::OnTickCompleted(std::uint64_t completed_tick) noexcept {
    std::uint64_t cur = completed_tick_.load(std::memory_order_relaxed);
    while (completed_tick > cur &&
           !completed_tick_.compare_exchange_weak(cur, completed_tick, std::memory_order_release,
                                                  std::memory_order_relaxed)) {
    }
}

bool SubmitCoalescer::HasUnsubmitted(std::uint64_t current_tick) const noexcept {
    return unflushed_tick_.load(std::memory_order_acquire) == current_tick &&
           unflushed_gpu_labels_.load(std::memory_order_acquire) != 0;
}

std::uint32_t SubmitCoalescer::UnsubmittedGpuLabelCount(std::uint64_t current_tick) const noexcept {
    if (unflushed_tick_.load(std::memory_order_acquire) != current_tick) {
        return 0;
    }
    return unflushed_gpu_labels_.load(std::memory_order_acquire);
}

std::uint64_t SubmitCoalescer::UnflushedDeadlineNs(std::uint64_t current_tick) const noexcept {
    if (unflushed_tick_.load(std::memory_order_acquire) != current_tick) {
        return 0;
    }
    return unflushed_deadline_ns_.load(std::memory_order_acquire);
}

void SubmitCoalescer::OnFlushed(std::uint64_t next_tick, std::uint64_t /*now_ns*/) noexcept {
    unflushed_tick_.store(next_tick, std::memory_order_release);
    unflushed_gpu_labels_.store(0, std::memory_order_release);
    first_unflushed_ns_.store(0, std::memory_order_release);
    unflushed_deadline_ns_.store(0, std::memory_order_release);
}

FlushDecision SubmitCoalescer::DecideBoundary(const BoundaryInputs& in) noexcept {
    if (in.explicit_sync) {
        return {FlushAction::FlushNow, FlushReason::ExplicitSync, 0};
    }

    const std::uint32_t gpu_labels =
        std::max(in.unsubmitted_gpu_labels, UnsubmittedGpuLabelCount(in.current_tick));
    const bool has_work = (in.recorded_units > 0) || (gpu_labels > 0) || in.has_cpu_signals;
    if (!has_work) {
        return {FlushAction::Defer, FlushReason::None, 0};
    }

    const std::uint64_t first_ns = EnsureFirstUnflushedNs(in.current_tick, in.now_ns);
    const std::uint64_t max_ns = config_.MaxCoalesceNs();
    const std::uint64_t deadline_ns = first_ns + max_ns;
    const std::uint64_t elapsed_ns = (in.now_ns >= first_ns) ? (in.now_ns - first_ns) : 0ull;

    if (in.recorded_units >= config_.max_units) {
        return {FlushAction::FlushNow, FlushReason::MaxUnits, 0};
    }

    if (elapsed_ns >= max_ns) {
        return {FlushAction::FlushNow, FlushReason::MaxCoalesceWindow, 0};
    }

    if (in.more_queued_submits > 0) {
        if (in.recorded_units >= config_.idle_min_units && in.is_gpu_idle_fn &&
            in.is_gpu_idle_fn()) {
            return {FlushAction::FlushNow, FlushReason::GpuIdle, 0};
        }
        unflushed_deadline_ns_.store(deadline_ns, std::memory_order_release);
        return {FlushAction::Defer, FlushReason::None, deadline_ns};
    }

    // Queue is momentarily empty (AfterBatch): flush immediately only when the GPU is idle and
    // enough work has accumulated; otherwise arm the anti-spin-wait deadline.
    if (in.recorded_units >= config_.idle_min_units && in.is_gpu_idle_fn && in.is_gpu_idle_fn()) {
        return {FlushAction::FlushNow, FlushReason::GpuIdle, 0};
    }

    unflushed_deadline_ns_.store(deadline_ns, std::memory_order_release);
    return {FlushAction::Defer, FlushReason::None, deadline_ns};
}

} // namespace Vulkan
