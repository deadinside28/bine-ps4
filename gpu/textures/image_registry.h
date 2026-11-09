// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: which images lie over each 1 MiB page of the guest's address space, as a
// two-level table (1024 x 1024 pages over 40 bits; second-level blocks made on first use).
#pragma once

#include <array>
#include <memory>

#include <boost/container/small_vector.hpp>

#include "common/types.h"
#include "textures/types.h"

namespace VideoCore {

class ImageRegistry {
public:
    static constexpr u32 PageBits = 20;
    using Ids = boost::container::small_vector<ImageId, 16>;

    /// The images over `page`, or null when no image ever was.
    Ids* Find(u64 bine_page) {
        Block* bine_block = blocks[(bine_page >> BlockBits) & (NumBlocks - 1)].get();
        return bine_block ? &(*bine_block)[bine_page & (PagesPerBlock - 1)] : nullptr;
    }
    /// The images over `page` (its block made if needed).
    Ids& At(u64 bine_page) {
        auto& bine_block = blocks[(bine_page >> BlockBits) & (NumBlocks - 1)];
        if (!bine_block) {
            bine_block = std::make_unique<Block>();
        }
        return (*bine_block)[bine_page & (PagesPerBlock - 1)];
    }

    /// Calls `func(ids)` for the pages of [address, address + size) that hold images, until it
    /// returns true.
    template <typename Func>
    void ForEachPage(VAddr bine_address, u64 bine_size, Func&& bine_func) {
        const u64 bine_last = (bine_address + bine_size - 1) >> PageBits;
        for (u64 bine_page = bine_address >> PageBits; bine_page <= bine_last; ++bine_page) {
            if (Ids* bine_ids = Find(bine_page); bine_ids && !bine_ids->empty() && bine_func(*bine_ids)) {
                return;
            }
        }
    }
    /// Calls `func(page)` for every page of [address, address + size).
    template <typename Func>
    static void ForEachPageIndex(VAddr bine_address, u64 bine_size, Func&& bine_func) {
        const u64 bine_last = (bine_address + bine_size - 1) >> PageBits;
        for (u64 bine_page = bine_address >> PageBits; bine_page <= bine_last; ++bine_page) {
            bine_func(bine_page);
        }
    }

private:
    static constexpr u32 BlockBits = 10;
    static constexpr u64 PagesPerBlock = 1ull << BlockBits;
    static constexpr u64 NumBlocks = 1ull << (40 - PageBits - BlockBits);
    using Block = std::array<Ids, PagesPerBlock>;

    std::array<std::unique_ptr<Block>, NumBlocks> blocks{};
};

} // namespace VideoCore
