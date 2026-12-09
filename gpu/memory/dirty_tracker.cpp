// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport memory: out-of-line thin C++ adapter wiring `DirtyTracker` to `<bine/gpu_resources_abi.h>`.
#include "memory/dirty_tracker.h"

#include "bbport_toggles.h"
#include "buffers/gpu_write_epoch.h"
#include "common/assert.h"
#include "core/emulator_settings.h"
#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

namespace BbMem {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

[[nodiscard]] uint32_t CurrentReadbacksMode() noexcept {
    switch (static_cast<GpuReadbacksMode>(EmulatorSettings.GetReadbacksMode())) {
    case GpuReadbacksMode::Disabled:
        return BINE_GPU_READBACKS_DISABLED;
    case GpuReadbacksMode::Relaxed:
        return BINE_GPU_READBACKS_FAST;
    case GpuReadbacksMode::Precise:
        return BINE_GPU_READBACKS_PRECISE;
    }
    return BINE_GPU_READBACKS_DISABLED;
}

[[nodiscard]] uint32_t CurrentHotPagesEnabled() noexcept {
    static const bool env_on = bb_env_on("BB_HOT_PAGES");
    return (env_on && !BbToggle::Disabled(BbToggle::HotPages)) ? 1u : 0u;
}

BineGpuDirtyTrackerConfig BuildConfig() noexcept {
    BineGpuDirtyTrackerConfig cfg{};
    bine_gpu_dirty_tracker_config_init(&cfg);
    cfg.readbacks_mode = CurrentReadbacksMode();
    cfg.hot_pages_enabled = CurrentHotPagesEnabled();
    cfg.lock_free_upload_check = !BbToggle::Disabled(BbToggle::LockFreeUploadCheck) ? 1u : 0u;
    cfg.early_exit_enabled = !BbToggle::Disabled(BbToggle::PageTrackingEarlyExit) ? 1u : 0u;
    static_assert(sizeof(BbStats::tracker_faults) == sizeof(uint64_t));
    cfg.tracker_faults_counter = reinterpret_cast<uint64_t*>(&BbStats::tracker_faults);
    cfg.hot_pages_counter = reinterpret_cast<uint64_t*>(&BbStats::hot_pages);
    return cfg;
}

} // namespace

DirtyTracker::DirtyTracker(PageWatch& watch) : api_{RequireResourcesApi()} {
    const BineGpuDirtyTrackerConfig cfg = BuildConfig();
    last_readbacks_mode_.store(cfg.readbacks_mode, std::memory_order_relaxed);
    last_hot_pages_.store(cfg.hot_pages_enabled, std::memory_order_relaxed);
    const int32_t rc = api_->dirty_tracker_create(watch.AbiHandle(), &cfg, &handle_);
    ASSERT_MSG(rc == 0 && handle_ != nullptr, "dirty_tracker_create failed ({})", rc);
}

DirtyTracker::~DirtyTracker() {
    if (api_ != nullptr && handle_ != nullptr) {
        api_->dirty_tracker_destroy(handle_);
        handle_ = nullptr;
    }
}

void DirtyTracker::RefreshRuntimeSettings() {
    const uint32_t rb = CurrentReadbacksMode();
    const uint32_t hp = CurrentHotPagesEnabled();
    const uint32_t prev_rb = last_readbacks_mode_.load(std::memory_order_relaxed);
    const uint32_t prev_hp = last_hot_pages_.load(std::memory_order_relaxed);
    if (rb != prev_rb || hp != prev_hp) {
        last_readbacks_mode_.store(rb, std::memory_order_relaxed);
        last_hot_pages_.store(hp, std::memory_order_relaxed);
        const BineGpuDirtyTrackerConfig cfg = BuildConfig();
        api_->dirty_tracker_update_config(handle_, &cfg);
    }
}

bool DirtyTracker::IsRegionCpuModified(VAddr address, u64 size) {
    return api_->dirty_tracker_is_modified(handle_, address, size, 0) != 0;
}

bool DirtyTracker::IsRegionGpuModified(VAddr address, u64 size) {
    return api_->dirty_tracker_is_modified(handle_, address, size, 1) != 0;
}

void DirtyTracker::MarkRegionAsCpuModified(VAddr address, u64 size) {
    RefreshRuntimeSettings();
    BumpCpuChangeEpoch();
    api_->dirty_tracker_change(handle_, address, size, 0, 1);
}

void DirtyTracker::UnmarkRegionAsGpuModified(VAddr address, u64 size) {
    RefreshRuntimeSettings();
    api_->dirty_tracker_change(handle_, address, size, 1, 0);
}

void DirtyTracker::ExtendWriteFault(VAddr window, u64 size) {
    BumpCpuChangeEpoch();
    api_->dirty_tracker_extend_write_fault(handle_, window, size);
}

void DirtyTracker::InvalidateRaw(VAddr address, u64 size, BineGpuActionFn on_flush,
                                 void* user_data) {
    RefreshRuntimeSettings();
    BumpCpuChangeEpoch();
    api_->dirty_tracker_invalidate(handle_, address, size, on_flush, user_data);
}

void DirtyTracker::ForEachUploadRaw(VAddr address, u64 size, bool is_written,
                                    BineGpuRangeVisitorFn on_range, BineGpuActionFn on_upload,
                                    void* user_data) {
    RefreshRuntimeSettings();
    api_->dirty_tracker_for_each_upload(handle_, address, size, is_written ? 1 : 0, on_range,
                                        on_upload, user_data);
    if (is_written) {
        BbGpuWriteEpoch::Bump();
    }
}

void DirtyTracker::ForEachDownloadRaw(VAddr address, u64 size, bool clear,
                                      BineGpuRangeVisitorFn on_range, void* user_data) {
    RefreshRuntimeSettings();
    api_->dirty_tracker_for_each_download(handle_, address, size, clear ? 1 : 0, on_range,
                                          user_data);
}

} // namespace BbMem
