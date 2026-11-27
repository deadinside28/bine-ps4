// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

namespace Vulkan {

/// Tracks consecutive native buffer-copy compute dispatches (e.g. Bloodborne's fefebf9f)
/// whose guest memory read/write ranges are known on the CPU, so disjoint dispatches
/// can share a single barrier at the end of the burst instead of flushing after every dispatch.
struct CopyShaderBatch {
    using Range = std::pair<unsigned long long, unsigned long long>; // (address, size)
    static constexpr size_t MaxTrackedRanges = 512;

    bool active = false;
    bool recording = false;
    std::vector<Range> writes;
    std::vector<Range> reads;

    void Reset() noexcept {
        if (recording) {
            return;
        }
        active = false;
        writes.clear();
        reads.clear();
    }

    static bool RangesOverlap(const Range& a, const Range& b) noexcept {
        if (a.second == 0 || b.second == 0) {
            return false;
        }
        return a.first < b.first ? (b.first - a.first < a.second)
                                 : (a.first - b.first < b.second);
    }

    static bool AnyOverlap(std::span<const Range> lhs, const std::vector<Range>& rhs) noexcept {
        for (const auto& [l_addr, l_len] : lhs) {
            if (!l_len) {
                continue;
            }
            for (const auto& [r_addr, r_len] : rhs) {
                if (RangesOverlap({l_addr, l_len}, {r_addr, r_len})) {
                    return true;
                }
            }
        }
        return false;
    }

    /// Returns true if a copy dispatch with `next_writes`, `next_reads`, and optional
    /// `ctl_range` has no RAW/WAW/WAR hazards against the currently batched dispatches.
    [[nodiscard]] bool CanBatch(std::span<const Range> next_writes,
                                std::span<const Range> next_reads,
                                Range ctl_range = {0, 0}) const noexcept {
        if (!active) {
            return false;
        }
        const size_t total_w = writes.size() + next_writes.size();
        const size_t total_r = reads.size() + next_reads.size() + (ctl_range.second ? 1u : 0u);
        if (total_w > MaxTrackedRanges || total_r > MaxTrackedRanges) {
            return false;
        }
        if (AnyOverlap(next_writes, writes) || AnyOverlap(next_writes, reads) ||
            AnyOverlap(next_reads, writes)) {
            return false;
        }
        if (ctl_range.second) {
            for (const auto& w_span : writes) {
                if (RangesOverlap(ctl_range, w_span)) {
                    return false;
                }
            }
        }
        return true;
    }

    void Append(std::span<const Range> next_writes, std::span<const Range> next_reads,
                Range ctl_range = {0, 0}) {
        recording = false;
        if (!active) {
            writes.clear();
            reads.clear();
        }
        for (const auto& w : next_writes) {
            if (w.second != 0) {
                writes.push_back(w);
            }
        }
        for (const auto& r : next_reads) {
            if (r.second != 0) {
                reads.push_back(r);
            }
        }
        if (ctl_range.second != 0) {
            reads.push_back(ctl_range);
        }
        active = true;
    }
};

} // namespace Vulkan
