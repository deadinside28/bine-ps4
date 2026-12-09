// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport memory: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for `PageWatch`,
// retaining only PS4 x86 `REG_RIP` / `FaultSites` / `WriterCensus` / `Rasterizer` signal routing.
#include "memory/page_watch.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <ucontext.h>

#include <bine/gpu_resources_abi.h>

#include "bblayer_write_traps.h"
#include "bbport_toggles.h"
#include "buffers/memory_model.h"
#include "common/assert.h"
#include "common/signal_context.h"
#include "core/memory.h"
#include "core/signals.h"
#include "memory/fault_sites.h"
#include "memory/writer_census.h"
#include "render/rasterizer.h"
#include "render/v2_ready_table_traps.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

namespace BbMem {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

bool ImageTraps() {
    static const bool on = [] {
        const bool enabled = !bb_env_off("BB_IMAGE_TRAPS") && !VideoCore::WriteVerify();
        if (enabled) {
            std::printf("Guest memory: writes under images are trapped (BB_IMAGE_TRAPS=0: "
                        "announced writes only)\n");
        }
        return enabled;
    }();
    return on;
}

Core::MemoryPermission ToCorePerms(uint32_t perm_flags) noexcept {
    Core::MemoryPermission out = Core::MemoryPermission::None;
    if ((perm_flags & BINE_GPU_PAGE_PERM_READ) != 0u) {
        out |= Core::MemoryPermission::Read;
    }
    if ((perm_flags & BINE_GPU_PAGE_PERM_WRITE) != 0u) {
        out |= Core::MemoryPermission::Write;
    }
    return out;
}

} // namespace

struct PageWatch::Impl {
    static inline Vulkan::Rasterizer* rasterizer = nullptr;
    const BineGpuResourcesApi* api{nullptr};
    BineGpuPageWatchHandle handle{nullptr};

    explicit Impl(Vulkan::Rasterizer* rasterizer_) : api{RequireResourcesApi()} {
        rasterizer = rasterizer_;
        Core::Signals::Instance()->RegisterAccessViolationHandler(OnFault, 1);

        BineGpuPageWatchConfig cfg{};
        bine_gpu_page_watch_config_init(&cfg);
        cfg.write_verify = VideoCore::WriteVerify() ? 1u : 0u;
        cfg.image_traps_mode = ImageTraps() ? 1 : 0;
        cfg.fast_writer_faults = bb_env_on("BB_FAST_WRITER_FAULTS") ? 1u : 0u;

        BineGpuPageWatchOps ops{};
        bine_gpu_page_watch_ops_init(&ops);
        ops.on_write_watch = [](void*, uint64_t addr, uint64_t sz, uint32_t watch) {
            BineHost::SetWriteWatch(addr, sz, watch != 0u);
        };
        ops.on_protect = [](void*, uint64_t addr, uint64_t sz, uint32_t perm_flags) {
            const Core::MemoryPermission perms = ToCorePerms(perm_flags);
            ASSERT_MSG(perms != Core::MemoryPermission::Write, "write-only pages");
            Core::Memory::Instance()->GetAddressSpace().Protect(addr, sz, perms);
        };
        ops.on_image_trap = [](void*, uint64_t addr, uint64_t sz, uint32_t enable) {
            BbLayer::WriteTraps::Set(addr, sz, BbLayer::WriteTraps::Image, enable != 0u);
        };

        const int32_t rc = api->page_watch_create(&cfg, &ops, &handle);
        ASSERT_MSG(rc == 0 && handle != nullptr, "page_watch_create failed ({})", rc);
    }

    ~Impl() {
        if (api != nullptr && handle != nullptr) {
            api->page_watch_destroy(handle);
            handle = nullptr;
        }
    }

    static bool OnFault(void* context, void* fault_address);
};

bool PageWatch::Impl::OnFault(void* context, void* fault_address) {
    const auto address = reinterpret_cast<VAddr>(fault_address);
    const u64 rip = u64(static_cast<const ucontext_t*>(context)->uc_mcontext.gregs[REG_RIP]);
    FaultSites::Note(context, address);
    if (WriterCensus::OnFault(context, address)) {
        FaultSites::Done();
        return true;
    }
    const bool gpu_thread = rasterizer->IsGpuSideThread();
    if (gpu_thread) {
        BbStats::gpu_signal_faults.fetch_add(1, std::memory_order_relaxed);
    }
    const bool write = Common::IsWriteError(context);
    const unsigned reasons = BbLayer::WriteTraps::Reasons(address);
    if (reasons & BbLayer::WriteTraps::VramData) {
        return rasterizer->OnVramDataAccess(address, gpu_thread);
    }
    if (reasons & BbLayer::WriteTraps::Probe) {
        return rasterizer->OnProbeAccess(address, rip, write, gpu_thread);
    }
    if (reasons & BbLayer::WriteTraps::QueryReads) {
        return rasterizer->OnOcclusionPageAccess(address, rip, write, gpu_thread);
    }
    if (write && (reasons & BbLayer::WriteTraps::Table) != 0 &&
        Vulkan::V2ReadyTableTraps::OnFault(*rasterizer, address)) {
        FaultSites::Done();
        return true;
    }
    if (!write) {
        BbStats::read_faults.fetch_add(1, std::memory_order_relaxed);
        BbStats::Timer timer{BbStats::t_read_faults};
        return rasterizer->ReadMemory(address, 8, gpu_thread);
    }
    if (ImageTraps() && !(reasons & BbLayer::WriteTraps::Image)) {
        int prot = 0, type = -1;
        uintptr_t end = 0;
        return BineHost::VmaInfo(address, &prot, &type, &end) && (prot & 0x2);
    }
    static const bool fast_writers = bb_env_on("BB_FAST_WRITER_FAULTS");
    thread_local VAddr last_fast = 0;
    if (fast_writers && !gpu_thread && last_fast != address && BineHost::IsDynamicWriter(rip)) {
        last_fast = address;
        BbStats::fast_writer_faults.fetch_add(1, std::memory_order_relaxed);
        rasterizer->OnCpuWrite(address & ~VAddr{0xffff}, 0x10000);
        FaultSites::Done();
        return true;
    }
    last_fast = 0;
    BbStats::Timer timer{BbStats::t_write_faults};
    const bool handled = rasterizer->OnWriteFault(address, gpu_thread, rip);
    FaultSites::Done();
    return handled;
}

PageWatch::PageWatch(Vulkan::Rasterizer* rasterizer) : impl{std::make_unique<Impl>(rasterizer)} {}

PageWatch::~PageWatch() = default;

BineGpuPageWatchHandle PageWatch::AbiHandle() const noexcept {
    return impl ? impl->handle : nullptr;
}

template <bool watch>
void PageWatch::WatchImage(VAddr address, u64 size) {
    impl->api->page_watch_image(impl->handle, address, size, watch ? 1 : 0);
}

template <bool watch, bool reads>
void PageWatch::WatchRegion(VAddr region, const RegionPages& mask) {
    std::array<uint64_t, BINE_GPU_REGION_WORDS> raw_words{};
    for (const auto& [start, stop] : mask) {
        for (size_t bit = start; bit < stop; ++bit) {
            raw_words[bit >> 6] |= (uint64_t{1} << (bit & 63u));
        }
    }
    impl->api->page_watch_region(impl->handle, region, raw_words.data(), watch ? 1 : 0,
                                 reads ? 1 : 0);
}

template void PageWatch::WatchImage<true>(VAddr, u64);
template void PageWatch::WatchImage<false>(VAddr, u64);
template void PageWatch::WatchRegion<true, true>(VAddr, const RegionPages&);
template void PageWatch::WatchRegion<true, false>(VAddr, const RegionPages&);
template void PageWatch::WatchRegion<false, true>(VAddr, const RegionPages&);
template void PageWatch::WatchRegion<false, false>(VAddr, const RegionPages&);

} // namespace BbMem
