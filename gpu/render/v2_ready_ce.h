// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <atomic>
#include <memory>

#include "shader/abi_v2/ready.h"
#include "shader/profile.h"

namespace Vulkan::V2Ready {

/// Monotonic for the session: an address once used by CE must keep snapshot semantics even
/// after unmap/remap. The CP publishes the bits before it waits for earlier readers.
class CeTracker {
public:
    CeTracker() : bits{std::make_unique<std::atomic<u64>[]>(Shader::AbiV2::ReadyCeBitmapWords)} {}

    bool Note(VAddr address, u64 size) noexcept {
        u64 first, end;
        if (!Range(address, size, first, end)) {
            return false;
        }
        bool changed = false;
        for (u64 chunk = first; chunk < end; ++chunk) {
            const u64 mask = u64{1} << (chunk % 64);
            changed |= (bits[chunk / 64].fetch_or(mask, std::memory_order_release) & mask) == 0;
        }
        if (changed) {
            any.store(true, std::memory_order_release);
        }
        return changed;
    }

    bool Touches(VAddr address, u64 size) const noexcept {
        if (!Any()) {
            return false;
        }
        u64 first, end;
        if (!Range(address, size, first, end)) {
            return false;
        }
        for (u64 chunk = first; chunk < end; ++chunk) {
            if ((bits[chunk / 64].load(std::memory_order_acquire) & (u64{1} << (chunk % 64))) != 0) {
                return true;
            }
        }
        return false;
    }

    bool Any() const noexcept { return any.load(std::memory_order_acquire); }

private:
    static bool Range(VAddr address, u64 size, u64& first, u64& end) noexcept {
        constexpr u64 base = Shader::PageTableBase;
        constexpr u64 limit = base + Shader::PageTableSpan;
        if (size == 0 || address >= limit || (address < base && size <= base - address)) {
            return false;
        }
        if (address < base) {
            size -= base - address;
            address = base;
        }
        size = std::min(size, limit - address);
        first = (address - base) >> Shader::AbiV2::ReadyCeChunkShift;
        end = ((address - base + size - 1) >> Shader::AbiV2::ReadyCeChunkShift) + 1;
        return true;
    }

    std::unique_ptr<std::atomic<u64>[]> bits;
    std::atomic<bool> any{false};
};

} // namespace Vulkan::V2Ready
