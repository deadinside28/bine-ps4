// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "textures/image_content.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <utility>

namespace VideoCore::ImageContent {
namespace { std::recursive_mutex metadata_mutex; }
thread_local Transaction* current = nullptr;

namespace {
long long Mode() {
    static const long long mode = bb_env_int("BB_EXP_PASS_CONTENT", 0);
    return mode;
}
} // namespace

bool Enabled() {
    return Mode() == 1 || Mode() == 2;
}

bool Observe() {
    return Mode() == 2;
}

std::unique_lock<std::recursive_mutex> Lock() {
    return std::unique_lock{metadata_mutex};
}

Cell::~Cell() {
    if (handle) {
        auto lock = Lock();
        handle->owner = nullptr;
    }
}
Cell::Cell(Cell&& other) noexcept { *this = std::move(other); }
Cell& Cell::operator=(Cell&& other) noexcept {
    if (this == &other) { return *this; }
    auto lock = Lock();
    if (handle) { handle->owner = nullptr; }
    published = other.published;
    revision = other.revision;
    cpu_revision = other.cpu_revision;
    cpu_dirty_revision = other.cpu_dirty_revision;
    cpu_maybe_revision = other.cpu_maybe_revision;
    gpu_dirty_revision = other.gpu_dirty_revision;
    watch_baseline = other.watch_baseline;
    handle = std::move(other.handle);
    if (handle) { handle->owner = this; }
    return *this;
}

void Cell::CpuChanged(ImageFlagBits dirtied) {
    if (current != nullptr) { return; }
    ++cpu_revision;
    if (True(dirtied & ImageFlagBits::CpuDirty)) { cpu_dirty_revision = cpu_revision; }
    if (True(dirtied & ImageFlagBits::MaybeCpuDirty)) { cpu_maybe_revision = cpu_revision; }
    if (True(dirtied & ImageFlagBits::GpuDirty)) { gpu_dirty_revision = cpu_revision; }
}

void Cell::CpuWatchRearmed() {
    auto lock = Lock();
    watch_baseline.reset();
}

ImageContentState& Transaction::Access(Cell& cell) {
    auto lock = Lock();
    if (!cell.handle) { cell.handle = std::make_shared<Cell::Handle>(&cell); }
    if (auto it = entries.find(cell.handle.get()); it != entries.end()) {
        SyncCpu(it->second, cell);
        return it->second.local;
    }
    return entries.emplace(cell.handle.get(), Entry{
        cell.handle, cell.published, cell.published, cell.revision, cell.cpu_revision})
        .first->second.local;
}

void Transaction::SyncCpu(Entry& entry, const Cell& cell) {
    if (entry.cpu_revision == cell.cpu_revision) { return; }
    // A guest write is real, not speculative. Preserve it even when this pass had already
    // cleared its private Dirty bit: the next access must upload it again.
    // Published flags can still contain old Dirty bits cleared by this private upload. Merge
    // only new invalidations, not those stale bits from the start of the transaction.
    // Merged bits go into the base too: a later private upload that clears them again has seen
    // the new bytes, and Merge must keep that clear rather than the published bit.
    if (cell.cpu_dirty_revision > entry.cpu_revision) {
        entry.local.flags |= ImageFlagBits::CpuDirty;
        entry.base.flags |= ImageFlagBits::CpuDirty;
    }
    if (cell.gpu_dirty_revision > entry.cpu_revision) {
        entry.local.flags |= ImageFlagBits::GpuDirty;
        entry.base.flags |= ImageFlagBits::GpuDirty;
    }
    if (cell.cpu_maybe_revision > entry.cpu_revision) {
        entry.local.flags |= ImageFlagBits::MaybeCpuDirty;
        entry.base.flags |= ImageFlagBits::MaybeCpuDirty;
        entry.local.maybe_dirty_hash = entry.base.maybe_dirty_hash = cell.published.maybe_dirty_hash;
    }
    entry.local.hash = entry.base.hash = cell.published.hash;
    entry.cpu_revision = cell.cpu_revision;
}

template <typename T>
static T Pick(const T& base, const T& local, const T& now) {
    return now == base ? local : now; // an outside write is later than the pass
}

ImageContentState Transaction::Merge(const Entry& entry, const ImageContentState& now) {
    const ImageContentState& base = entry.base;
    const ImageContentState& local = entry.local;
    ImageContentState out = local;
    const ImageFlagBits outside = now.flags ^ base.flags;
    out.flags = (local.flags & ~outside) | (now.flags & outside);
    out.resident_level = Pick(base.resident_level, local.resident_level, now.resident_level);
    out.prompt_icon = Pick(base.prompt_icon, local.prompt_icon, now.prompt_icon);
    out.prompt_atlas = Pick(base.prompt_atlas, local.prompt_atlas, now.prompt_atlas);
    out.prompt_upload = Pick(base.prompt_upload, local.prompt_upload, now.prompt_upload);
    // Usage only accumulates; the write tick only grows.
    out.usage.texture = local.usage.texture | now.usage.texture;
    out.usage.storage = local.usage.storage | now.usage.storage;
    out.usage.render_target = local.usage.render_target | now.usage.render_target;
    out.usage.depth_target = local.usage.depth_target | now.usage.depth_target;
    out.usage.vo_surface = local.usage.vo_surface | now.usage.vo_surface;
    out.gpu_write_tick = std::max(local.gpu_write_tick, now.gpu_write_tick);
    out.hash = Pick(base.hash, local.hash, now.hash);
    out.maybe_dirty_hash = Pick(base.maybe_dirty_hash, local.maybe_dirty_hash, now.maybe_dirty_hash);
    for (std::size_t i = 0; i < out.mip_hashes.size(); ++i) {
        out.mip_hashes[i] = Pick(base.mip_hashes[i], local.mip_hashes[i], now.mip_hashes[i]);
    }
    return out;
}

bool Transaction::Validate() const {
    auto lock = Lock();
    for (const auto& [key, entry] : entries) {
        (void)key;
        if (!entry.handle->owner || entry.handle->owner->revision != entry.revision) { return false; }
    }
    return true;
}

bool Transaction::Commit() {
    auto lock = Lock();
    if (!Validate()) { return false; }
    Publish();
    return true;
}

void Transaction::ForceCommit() {
    auto lock = Lock();
    Publish();
}

Conflicts Transaction::Classify() const {
    auto lock = Lock();
    Conflicts out;
    for (const auto& [key, entry] : entries) {
        (void)key;
        const Cell* cell = entry.handle->owner;
        if (cell && cell->revision == entry.revision) { continue; }
        ++out.cells;
        if (!cell) { continue; }
        constexpr auto dirty = ImageFlagBits::Dirty;
        const bool uploaded = True(entry.base.flags & dirty) && False(entry.local.flags & dirty);
        if (uploaded) {
            ++out.uploads;
            if (True(cell->published.flags & ImageFlagBits::GpuModified) &&
                cell->published.gpu_write_tick > entry.base.gpu_write_tick) {
                ++out.over_writes;
            }
        } else if (True(cell->published.flags & dirty) && False(entry.local.flags & dirty)) {
            ++out.dirty_skipped;
        }
    }
    return out;
}

void Transaction::Publish() {
    for (auto& [key, entry] : entries) {
        (void)key;
        if (!entry.handle->owner) { continue; } // destroyed meanwhile (observe mode only)
        Cell& cell = *entry.handle->owner;
        SyncCpu(entry, cell);
        if (entry.local == entry.base) {
            continue; // read only: nothing of its own; outside writes stay as they are
        }
        const ImageContentState merged = Merge(entry, cell.published);
        if (!(cell.published == merged)) {
            cell.published = merged;
            ++cell.revision;
        }
    }
}
} // namespace VideoCore::ImageContent
