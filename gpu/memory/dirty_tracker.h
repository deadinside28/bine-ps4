// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport memory: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for
// `DirtyTracker` (4 MiB region CPU/GPU page-dirty bitmap & hot-page tracker).
#pragma once

#include <atomic>
#include <utility>

#include <bine/gpu_resources_abi.h>

#include "buffers/gpu_write_epoch.h"
#include "common/types.h"
#include "memory/chunk_epoch.h"
#include "memory/page_watch.h"

namespace BbMem {

enum class Side { Cpu, Gpu };

class DirtyTracker {
public:
    explicit DirtyTracker(PageWatch& watch);
    ~DirtyTracker();
    DirtyTracker(const DirtyTracker&) = delete;
    DirtyTracker& operator=(const DirtyTracker&) = delete;

    bool IsRegionCpuModified(VAddr address, u64 size);
    bool IsRegionGpuModified(VAddr address, u64 size);
    void MarkRegionAsCpuModified(VAddr address, u64 size);
    void UnmarkRegionAsGpuModified(VAddr address, u64 size);
    void ExtendWriteFault(VAddr window, u64 size);

    template <typename FlushFn>
    void InvalidateRegion(VAddr address, u64 size, FlushFn&& on_flush) {
        auto thunk = [](void* ctx) { (*static_cast<std::remove_reference_t<FlushFn>*>(ctx))(); };
        InvalidateRaw(address, size, thunk, &on_flush);
    }

    template <typename RangeFn, typename UploadFn>
    void ForEachUploadRange(VAddr address, u64 size, bool is_written, RangeFn&& func,
                            UploadFn&& on_upload) {
        struct Ctx {
            std::remove_reference_t<RangeFn>* range_fn;
            std::remove_reference_t<UploadFn>* upload_fn;
        } ctx{&func, &on_upload};
        auto on_r = [](void* raw, uint64_t a, uint64_t s) {
            (*static_cast<Ctx*>(raw)->range_fn)(static_cast<VAddr>(a), s);
        };
        auto on_u = [](void* raw) { (*static_cast<Ctx*>(raw)->upload_fn)(); };
        ForEachUploadRaw(address, size, is_written, on_r, on_u, &ctx);
    }

    template <bool clear, typename RangeFn>
    void ForEachDownloadRange(VAddr address, u64 size, RangeFn&& func) {
        auto on_r = [](void* raw, uint64_t a, uint64_t s) {
            (*static_cast<std::remove_reference_t<RangeFn>*>(raw))(static_cast<VAddr>(a), s);
        };
        ForEachDownloadRaw(address, size, clear, on_r, &func);
    }

private:
    void InvalidateRaw(VAddr address, u64 size, BineGpuActionFn on_flush, void* user_data);
    void ForEachUploadRaw(VAddr address, u64 size, bool is_written, BineGpuRangeVisitorFn on_range,
                          BineGpuActionFn on_upload, void* user_data);
    void ForEachDownloadRaw(VAddr address, u64 size, bool clear, BineGpuRangeVisitorFn on_range,
                            void* user_data);
    void RefreshRuntimeSettings();

    const BineGpuResourcesApi* api_{nullptr};
    BineGpuDirtyTrackerHandle handle_{nullptr};
    std::atomic<uint32_t> last_readbacks_mode_{0xFFFFFFFFu};
    std::atomic<uint32_t> last_hot_pages_{0xFFFFFFFFu};
};

} // namespace BbMem
