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
    Empty = 0,
    MaybeCpuDirty = 1 << 0,
    CpuDirty = 1 << 1,
    GpuDirty = 1 << 2,
    GpuModified = 1 << 3, ///< the GPU wrote it as an image
    Registered = 1 << 6, ///< cache membership, stored separately from content
    Picked = 1 << 7, ///< region walk mark, stored separately from content
    Dirty = MaybeCpuDirty | CpuDirty | GpuDirty,
};
DECLARE_ENUM_FLAG_OPERATORS(ImageFlagBits)

struct ImageContentState {
    ImageFlagBits flags = ImageFlagBits::Dirty;
    u8 resident_level = 0; ///< levels below this are not uploaded (sampled min LOD); 0: all
    u8 prompt_icon = 0, prompt_atlas = 0; ///< BbPrompts icon/atlas + 1
    struct Usage {
        u32 texture : 1 = 0;
        u32 storage : 1 = 0;
        u32 render_target : 1 = 0;
        u32 depth_target : 1 = 0;
        u32 vo_surface : 1 = 0;
        bool operator==(const Usage&) const = default;
    } usage;
    u32 prompt_upload = 0; ///< upload that supplied the prompt atlas bytes
    u64 gpu_write_tick = 0; ///< scheduler tick of the last potentially writable binding
    u64 hash = 0, maybe_dirty_hash = 0;
    std::array<u64, 16> mip_hashes{};
    bool operator==(const ImageContentState&) const = default;
};

namespace ImageContent {
class Transaction;
extern thread_local Transaction* current;
bool Enabled();
// BB_EXP_PASS_CONTENT=2: workers are not forced into order; a conflicting pass is counted and
// published anyway (diagnostic: its body is not replayed, the frame may be wrong).
bool Observe();

struct Conflicts {
    u32 cells = 0;         ///< cells an earlier pass published to (or destroyed) after this one read them
    u32 uploads = 0;       ///< of them, the pass cleared Dirty: it uploaded the guest copy
    u32 over_writes = 0;   ///< of those, an earlier pass wrote the image on the GPU: upload over it
    u32 dirty_skipped = 0; ///< the earlier pass made it Dirty again, this one did not upload
};
// Short metadata lock only. Never hold it while recording, waiting for the GPU or a worker.
std::unique_lock<std::recursive_mutex> Lock();

class Cell {
public:
    Cell() = default;
    ~Cell();
    Cell(Cell&& other) noexcept;
    Cell& operator=(Cell&& other) noexcept;
    Cell(const Cell&) = delete;
    Cell& operator=(const Cell&) = delete;
    ImageContentState& Access();
    const ImageContentState& Access() const;
    // Under Lock; only the bits this invalidation set. Guest memory changed outside any pass
    // (a CPU write, or a sequencer GPU write: GpuDirty). An already set bit gives no visible
    // change to merge, so each Dirty bit keeps its own revision.
    void CpuChanged(ImageFlagBits dirtied);
    // Page watching is shared, even while content is private. Keep the baseline of the first
    // invalidation until the pages are watched again; a later callback must not hide writes
    // that occurred while those pages were unwatched.
    void CpuWatchRearmed();
    template <typename Hash>
    u64 CaptureCpuBaseline(Hash&& hash) {
        auto lock = Lock();
        if (!watch_baseline) { watch_baseline = hash(); }
        return *watch_baseline;
    }

private:
    friend class Transaction;
    struct Handle { Cell* owner; };
    ImageContentState published;
    u64 revision = 0, cpu_revision = 0;
    u64 cpu_dirty_revision = 0, cpu_maybe_revision = 0, gpu_dirty_revision = 0;
    std::optional<u64> watch_baseline;
    std::shared_ptr<Handle> handle; // allocated only when a transaction first touches the cell
};

class Transaction {
public:
    ImageContentState& Access(Cell& cell);
    bool Validate() const;
    // All cells are validated before any are published. False publishes nothing: discard the
    // draft commands and replay from the new committed state before trying again.
    // Earlier passes publish only through Commit (revision). A write outside any transaction
    // (sequencer task, presenter) is logically after every open pass: Commit merges the pass's
    // own changes under it field by field instead of overwriting it with the pass's snapshot.
    bool Commit();
    // Observe mode: what made Validate fail, then publish the valid cells regardless.
    Conflicts Classify() const;
    void ForceCommit();
    void Clear() { entries.clear(); }
    std::size_t Size() const { return entries.size(); }

private:
    struct Entry {
        std::shared_ptr<Cell::Handle> handle;
        ImageContentState base; ///< published state it started from, CPU merges folded in
        ImageContentState local;
        u64 revision, cpu_revision;
    };
    static void SyncCpu(Entry& entry, const Cell& cell);
    static ImageContentState Merge(const Entry& entry, const ImageContentState& now);
    void Publish(); // under Lock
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
