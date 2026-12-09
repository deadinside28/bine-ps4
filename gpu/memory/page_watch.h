// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport memory: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for `PageWatch`,
// wiring PS4 guest write-watch, page-protection, and signal fault routing callbacks.
#pragma once

#include <memory>

#include <bine/gpu_resources_abi.h>

#include "common/types.h"
#include "memory/page_bits.h"

namespace Vulkan {
class Rasterizer;
}

namespace BbMem {

inline constexpr u32 PageShift = 12;
inline constexpr u64 PageSize = 1ull << PageShift;
inline constexpr u32 RegionShift = 22;
inline constexpr u64 RegionSize = 1ull << RegionShift;
inline constexpr size_t PagesPerRegion = RegionSize / PageSize;
inline constexpr u32 AddressBits = 40;
inline constexpr size_t NumPages = 1ull << (AddressBits - PageShift);
inline constexpr size_t NumRegions = 1ull << (AddressBits - RegionShift);

using RegionPages = PageBits<PagesPerRegion>;

constexpr VAddr PageStart(VAddr address) {
    return address & ~(PageSize - 1);
}
constexpr VAddr NextPage(VAddr address) {
    return PageStart(address) + PageSize;
}

class PageWatch {
public:
    explicit PageWatch(Vulkan::Rasterizer* rasterizer);
    ~PageWatch();
    PageWatch(const PageWatch&) = delete;
    PageWatch& operator=(const PageWatch&) = delete;

    [[nodiscard]] BineGpuPageWatchHandle AbiHandle() const noexcept;

    template <bool watch>
    void WatchImage(VAddr address, u64 size);

    template <bool watch, bool reads>
    void WatchRegion(VAddr region, const RegionPages& mask);

    struct Impl;

private:
    std::unique_ptr<Impl> impl;
};

} // namespace BbMem
