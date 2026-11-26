// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "common/enum.h"
#include "common/types.h"

namespace VideoCore {

enum ImageFlagBits : u32 {
    Empty = 0x0u,
    MaybeCpuDirty = 0x1u,
    CpuDirty = 0x2u,
    GpuDirty = 0x4u,
    GpuModified = 0x8u,
    Registered = 0x40u,
    Picked = 0x80u,
    Dirty = MaybeCpuDirty | CpuDirty | GpuDirty,
};
DECLARE_ENUM_FLAG_OPERATORS(ImageFlagBits)

struct ImageContentState {
    struct Usage {
        u32 texture : 1 = 0;
        u32 storage : 1 = 0;
        u32 render_target : 1 = 0;
        u32 depth_target : 1 = 0;
        u32 vo_surface : 1 = 0;

        bool operator==(const Usage&) const noexcept = default;
    };

    ImageFlagBits flags = ImageFlagBits::Dirty;
    u8 resident_level = 0;
    u8 prompt_icon = 0;
    u8 prompt_atlas = 0;
    Usage usage{};
    u32 prompt_upload = 0;
    u64 gpu_write_tick = 0;
    u64 hash = 0;
    u64 maybe_dirty_hash = 0;
    std::array<u64, 16> mip_hashes{};

    bool operator==(const ImageContentState&) const noexcept = default;
};

namespace ImageContent {

class Transaction;
extern thread_local Transaction* current;

[[nodiscard]] bool Enabled();
[[nodiscard]] bool Observe();
[[nodiscard]] std::unique_lock<std::recursive_mutex> Lock();

struct Conflicts {
    u32 cells = 0;
    u32 uploads = 0;
    u32 over_writes = 0;
    u32 dirty_skipped = 0;
};

class Cell {
public:
    Cell() = default;
    ~Cell();
    Cell(Cell&& other) noexcept;
    Cell& operator=(Cell&& other) noexcept;
    Cell(const Cell&) = delete;
    Cell& operator=(const Cell&) = delete;

    [[nodiscard]] ImageContentState& Access();
    [[nodiscard]] const ImageContentState& Access() const;

    void CpuChanged(ImageFlagBits dirtied);
    void CpuWatchRearmed();

    template <typename HashFn>
    [[nodiscard]] u64 CaptureCpuBaseline(HashFn&& compute_hash) {
        const auto guard = Lock();
        if (!watch_baseline.has_value()) {
            watch_baseline = compute_hash();
        }
        return *watch_baseline;
    }

private:
    friend class Transaction;

    struct Handle {
        Cell* owner;
    };

    ImageContentState published{};
    u64 revision = 0;
    u64 cpu_revision = 0;
    u64 cpu_dirty_revision = 0;
    u64 cpu_maybe_revision = 0;
    u64 gpu_dirty_revision = 0;
    std::optional<u64> watch_baseline{};
    std::shared_ptr<Handle> handle{};
};

class Transaction {
public:
    [[nodiscard]] ImageContentState& Access(Cell& cell);
    [[nodiscard]] bool Validate() const;
    [[nodiscard]] bool Commit();
    [[nodiscard]] Conflicts Classify() const;
    void ForceCommit();

    void Clear() noexcept {
        entries.clear();
    }
    [[nodiscard]] std::size_t Size() const noexcept {
        return entries.size();
    }

private:
    struct Entry {
        std::shared_ptr<Cell::Handle> handle;
        ImageContentState base{};
        ImageContentState local{};
        u64 revision{};
        u64 cpu_revision{};
    };

    static void SyncCpu(Entry& entry, const Cell& cell);
    [[nodiscard]] static ImageContentState Merge(const Entry& entry,
                                                 const ImageContentState& current_state);
    void Publish();

    std::unordered_map<Cell::Handle*, Entry> entries;
};

inline ImageContentState& Cell::Access() {
    return current != nullptr ? current->Access(*this) : published;
}

inline const ImageContentState& Cell::Access() const {
    return current != nullptr ? current->Access(*const_cast<Cell*>(this)) : published;
}

} // namespace ImageContent
} // namespace VideoCore
