// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// bbport: BufferCache, the way back to the CPU: guest reads of memory the GPU wrote (readbacks,
// downloads on the readback queue), the layer's copy-backs, and the twins of small GPU-written
// bytes. Split out of buffer_cache.cpp (2026-10-26); shared state in buffer_cache_internal.h.


#include <chrono>
#include <array>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <magic_enum/magic_enum.hpp>
#include "shader/profile.h"
#include "bbport_copy.h"
#include "bbport_toggles.h"
#include "bbport_sections.h"
#include "bbport_free_check.h"
#include "bbport_guest_memory.h"
#include "bblayer_gpu_memory.h"
#include "bblayer_write_traps.h"
#include "layer/buffer_cache_layer_internal.h"
#include "common/alignment.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "cp/command_processor.h"
#include "buffers/buffer.h"
#include "buffers/buffer_cache.h"
#include "memory/dirty_tracker.h"
#include "render/pipeline.h"
#include "render/vk_submit_sync.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/texture_cache.h"
#include "buffers/buffer_cache_internal.h"

#include <mutex>
#include <pthread.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <fmt/format.h>
#include <sys/mman.h>
#include <ucontext.h>
#include "common/signal_context.h"
#include "core/signals.h"
#include <bine/gpu_resources_abi.h>
#include "buffers/buffer_cache_internal.h"

namespace VideoCore {

namespace {
thread_local const char* readback_requester = "";
thread_local bool readback_is_write = false;

/// bbport: copies finished GPU data out of an arena on the readback queue (Instance), waiting
/// only for those writes (the timeline semaphore at their tick), not for the queued frames.
class FastReadback {
public:
    explicit FastReadback(const Vulkan::Instance& bine_instance)
        : instance_{bine_instance},
          device{bine_instance.GetDevice()},
          queue{bine_instance.GetReadbackQueue()},
          api_{bine_gpu_resources_get_api()} {
        if (!queue) {
            return;
        }
        pool = Vulkan::Check(device.createCommandPoolUnique({
            .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            .queueFamilyIndex = bine_instance.GetReadbackQueueFamilyIndex(),
        }));
        cmdbuf = Vulkan::Check(device.allocateCommandBuffers({
            .commandPool = *pool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 1,
        }))[0];
        fence = Vulkan::Check(device.createFenceUnique({}));
    }
    ~FastReadback() {
        if (api_ != nullptr && buf_handle_ != nullptr) {
            api_->buffer_destroy(buf_handle_);
            buf_handle_ = nullptr;
        }
    }

    [[nodiscard]] bool Available() const noexcept {
        return bool(queue) && bine_gpu_resources_api_usable(api_) != 0;
    }

    /// Copies `copies` (destination offsets from 0) of `arena` once `semaphore` reaches `tick`;
    /// returns the host copy, or null on failure (the caller takes the regular path).
    const u8* Copy(const Buffer* bine_arena, std::span<const vk::BufferCopy> bine_copies, u64 bine_total,
                   vk::Semaphore bine_semaphore, u64 bine_tick) {
        if (!Ensure(bine_total)) {
            return nullptr;
        }
        Vulkan::Check(cmdbuf.reset());
        Vulkan::Check(cmdbuf.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit}));
        cmdbuf.copyBuffer(bine_arena->Handle(), buffer, bine_copies);
        const vk::MemoryBarrier2 bine_toHost{
            .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eHost,
            .dstAccessMask = vk::AccessFlagBits2::eHostRead,
        };
        cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &bine_toHost});
        Vulkan::Check(cmdbuf.end());
        const vk::SemaphoreSubmitInfo bine_wait{
            .semaphore = bine_semaphore,
            .value = bine_tick,
            .stageMask = vk::PipelineStageFlagBits2::eTransfer,
        };
        const vk::CommandBufferSubmitInfo bine_command{.commandBuffer = cmdbuf};
        const vk::SubmitInfo2 bine_submit{
            .waitSemaphoreInfoCount = 1,
            .pWaitSemaphoreInfos = &bine_wait,
            .commandBufferInfoCount = 1,
            .pCommandBufferInfos = &bine_command,
        };
        vk::Result bine_submitResult;
        {
            // A different queue, but vkDeviceWaitIdle (swapchain recreation) is device-wide.
            Vulkan::SubmitLock bine_queue_lock{Vulkan::QueueMutex(), "readback.submit"};
            if (Vulkan::SubmitSync::Enabled()) {
                Vulkan::SubmitSync::Record(device, queue, Vulkan::SubmitKind::Readback,
                                           {&bine_wait, 1}, {});
            }
            bine_submitResult = queue.submit2(bine_submit, *fence);
        }
        if (bine_submitResult != vk::Result::eSuccess) {
            return nullptr;
        }
        const auto bine_result = device.waitForFences(*fence, vk::True, UINT64_MAX);
        Vulkan::Check(device.resetFences(*fence));
        if (bine_result != vk::Result::eSuccess) {
            return nullptr;
        }
        api_->buffer_invalidate(buf_handle_, 0ull, capacity);
        return mapped;
    }

private:
    bool Ensure(u64 bine_size) {
        if (bine_size <= capacity) {
            return true;
        }
        if (bine_gpu_resources_api_usable(api_) == 0) {
            return false;
        }
        if (buf_handle_ != nullptr) {
            api_->buffer_destroy(buf_handle_);
            buf_handle_ = nullptr;
            buffer = vk::Buffer{};
            mapped = nullptr;
            capacity = 0;
        }
        const u64 bine_newCapacity = std::max<u64>(std::bit_ceil(bine_size), 1_MB);
        BineGpuBufferConfig cfg{};
        bine_gpu_buffer_config_init(&cfg);
        cfg.size_bytes = bine_newCapacity;
        cfg.memory_type = BINE_GPU_MEM_HOST_CACHED;
        cfg.usage_flags = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        BineGpuBufferState st{};
        bine_gpu_buffer_state_init(&st);
        if (api_->buffer_create(instance_.AbiHandle(), &cfg, &buf_handle_, &st) != 0 ||
            buf_handle_ == nullptr || st.valid == 0u || st.vk_buffer == nullptr ||
            st.mapped_data == nullptr) {
            if (buf_handle_ != nullptr) {
                api_->buffer_destroy(buf_handle_);
                buf_handle_ = nullptr;
            }
            return false;
        }
        buffer = vk::Buffer{static_cast<VkBuffer>(st.vk_buffer)};
        mapped = static_cast<u8*>(st.mapped_data);
        capacity = bine_newCapacity;
        return true;
    }

    const Vulkan::Instance& instance_;
    vk::Device device;
    vk::Queue queue;
    const BineGpuResourcesApi* api_{nullptr};
    vk::UniqueCommandPool pool;
    vk::CommandBuffer cmdbuf;
    vk::UniqueFence fence;
    BineGpuBufferHandle buf_handle_{nullptr};
    vk::Buffer buffer{};
    u8* mapped = nullptr;
    u64 capacity = 0;
};
std::mutex fast_readback_mutex;
/// One readback queue user for the old model's downloads and the module's read traps.
FastReadback& SharedReadback(const Vulkan::Instance& bine_instance) {
    static FastReadback bine_readback{bine_instance};
    return bine_readback;
}
} // namespace

void BufferCache::ReadMemory(VAddr bine_deviceAddr, u64 bine_size, bool bine_isWrite, bool bine_assumeLocks) {
    BbStats::readbacks.fetch_add(1, std::memory_order_relaxed);
    std::array<char, 16> bine_requester{};
    if (Readbacks()) {
        pthread_getname_np(pthread_self(), bine_requester.data(), bine_requester.size());
    }
    const auto bine_flushRequest = [this, bine_deviceAddr, bine_size, bine_isWrite, bine_requester] {
        readback_requester = bine_requester.data();
        readback_is_write = bine_isWrite;
        const u32 bine_firstBlock = bine_deviceAddr >> block_shift;
        const u32 bine_lastBlock = (bine_deviceAddr + bine_size - 1) >> block_shift;
        const auto* bine_arena = GetArena(bine_firstBlock, bine_lastBlock);
        if (!bine_arena) {
            return;
        }

        // GPU-modified ranges come as many small scattered islands,
        // so the download is widened to a window around the request
        constexpr u64 bine_windowSize = 512_KB;
        const VAddr bine_arenaEnd = bine_arena->cpu_addr + bine_arena->size_bytes;
        const VAddr bine_windowStart =
            std::max<VAddr>(Common::AlignDown(bine_deviceAddr, bine_windowSize), bine_arena->cpu_addr);
        const VAddr bine_windowEnd = std::min<VAddr>(
            std::max<VAddr>(bine_windowStart + bine_windowSize, bine_deviceAddr + bine_size), bine_arenaEnd);
        // bbport (BB_GPU_WRITE_TWINS): bytes the GPU is still writing on the faulting page are
        // twinned instead of waited for (see TwinsEnabled).
        if (bine_isWrite && TwinsEnabled()) {
            const VAddr bine_pageBegin = Common::AlignDown(bine_deviceAddr, BbMem::PageSize);
            const VAddr bine_pageEnd = Common::AlignUp(bine_deviceAddr + bine_size, BbMem::PageSize);
            u64 bine_tick = 0, bine_gpuBytes = 0;
            gpu_modified_ranges.ForEachInRange(bine_pageBegin, bine_pageEnd - bine_pageBegin,
                                               [&](VAddr bine_start, VAddr bine_end) {
                                                   bine_gpuBytes += bine_end - bine_start;
                                                   bine_tick = std::max(bine_tick, NewestGpuWrite(
                                                                             bine_start, bine_end - bine_start));
                                               });
            if (bine_gpuBytes != 0 && bine_gpuBytes <= TwinsMaxBytes() && bine_tick != 0 &&
                !scheduler.IsFree(bine_tick)) {
                {
                    std::scoped_lock bine_lk{twins_mutex};
                    gpu_modified_ranges.ForEachInRange(
                        bine_pageBegin, bine_pageEnd - bine_pageBegin, [&](VAddr bine_start, VAddr bine_end) {
                            // Parts with a twin keep their older snapshot: the guest bytes may
                            // have been written since it was taken.
                            ForEachTwinRun(bine_start, bine_end, [&](VAddr bine_from, VAddr bine_to, TwinRun bine_run) {
                                if (bine_run == TwinRun::None) {
                                    // The backing view: the page may be read-protected.
                                    std::vector<u8> bine_bytes(bine_to - bine_from);
                                    Core::Memory::Instance()->ReadBacking(bine_from, bine_bytes.data(),
                                                                          bine_to - bine_from);
                                    twins[bine_from] = std::move(bine_bytes);
                                }
                            });
                        });
                }
                memory_tracker->MarkRegionAsCpuModified(bine_deviceAddr, bine_size);
                twin_faults.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        // bbport (BB_GPU_WRITE_TWINS): the window around the fault is downloaded only when the GPU has
        // done its writes there; else just the faulting page (the other pages stay GPU-modified
        // and protected), instead of waiting for GPU writes that have nothing to do with it.
        VAddr bine_downloadStart = bine_windowStart, bine_downloadEnd = bine_windowEnd;
        if (bine_isWrite && TwinsEnabled()) {
            u64 bine_windowTick = 0;
            gpu_modified_ranges.ForEachInRange(
                bine_windowStart, bine_windowEnd - bine_windowStart, [&](VAddr bine_start, VAddr bine_end) {
                    bine_windowTick = std::max(bine_windowTick, NewestGpuWrite(bine_start, bine_end - bine_start));
                });
            if (bine_windowTick != 0 && !scheduler.IsFree(bine_windowTick)) {
                bine_downloadStart = Common::AlignDown(bine_deviceAddr, BbMem::PageSize);
                bine_downloadEnd = Common::AlignUp(bine_deviceAddr + bine_size, BbMem::PageSize);
            }
        }
        DownloadMemory(bine_arena, bine_downloadStart, bine_downloadEnd - bine_downloadStart);
        if (bine_isWrite) {
            memory_tracker->MarkRegionAsCpuModified(bine_deviceAddr, bine_size);
        }
    };
    if (bine_assumeLocks) {
        bine_flushRequest();
    } else {
        liverpool->SendCommand<true>(std::move(bine_flushRequest));
    }
}

bool BufferCache::LayerReadTrapHit(VAddr bine_address, TrapCaller bine_caller) {
    if (!(BbLayer::WriteTraps::Reasons(bine_address) & BbLayer::WriteTraps::VramData)) {
        return false;
    }
    layer_read_trap_hits.fetch_add(1, std::memory_order_relaxed);
    switch (bine_caller) {
    case TrapCaller::Guest:
        // Commands run with the draw pipe drained (RunCommands): flushes and copies are safe.
        liverpool->SendCommand<true>([this, bine_address] { LayerCopyBackForCpu(bine_address, true); });
        break;
    case TrapCaller::CommandThread:
        LayerCopyBackForCpu(bine_address, true); // the caller drained the draw pipe
        break;
    case TrapCaller::RecordingThread:
        LayerCopyBackForCpu(bine_address, false);
        break;
    }
    return true;
}

void BufferCache::LayerCopyBackForCpu(VAddr bine_address, bool bine_mayRecord) {
    if (!(BbLayer::WriteTraps::Reasons(bine_address) & BbLayer::WriteTraps::VramData)) {
        return; // copied back meanwhile
    }
    // The GPU's data in the block's VRAM copy (one readback for the block, not for each page),
    // once the GPU has written it: on the readback queue, without waiting for the queued frames.
    const VAddr bine_from = Common::AlignDown(bine_address, block_size);
    boost::container::small_vector<vk::BufferCopy, 8> bine_copies;
    boost::container::small_vector<VAddr, 8> bine_guests;
    const Buffer* bine_mirrorBuffer = nullptr;
    u64 bine_total = 0, bine_tick = 0;
    if (const auto bine_mirror = BbLayer::GpuMemory::Get().MirrorAt(bine_from)) {
        bine_mirrorBuffer = static_cast<const Buffer*>(bine_mirror->owner);
        gpu_modified_ranges.ForEachInRange(bine_from, block_size, [&](VAddr bine_start, VAddr bine_end) {
            bine_copies.push_back({bine_mirrorBuffer->Offset(bine_start), bine_total, bine_end - bine_start});
            bine_guests.push_back(bine_start);
            bine_total += Common::AlignUp(bine_end - bine_start, 64);
            bine_tick = std::max(bine_tick, NewestGpuWrite(bine_start, bine_end - bine_start));
        });
    }
    bool bine_copied = bine_copies.empty();
    if (!bine_copies.empty() && !bine_mayRecord && bine_tick != 0 && !scheduler.IsSubmitted(bine_tick)) {
        // The recording thread itself, before its own GPU writes are submitted: they cannot be
        // waited for here. The page is read as it is in the game's memory (as without read
        // traps); the GPU's data stays marked for later copies back.
        layer_read_trap_stale.fetch_add(1, std::memory_order_relaxed);
        std::scoped_lock bine_lk{layer_read_trap_mutex};
        BbLayer::WriteTraps::Set(bine_from, block_size, BbLayer::WriteTraps::VramData, false);
        layer_read_trapped.Subtract(bine_from, block_size);
        return;
    }
    if (!bine_copies.empty()) {
        if (bine_tick != 0 && !scheduler.IsFree(bine_tick)) {
            if (bine_mayRecord) {
                scheduler.Wait(bine_tick); // submitted, and done
            } else {
                scheduler.GetWorkSemaphore()->Wait(bine_tick); // submitted already: done
            }
        }
        auto& bine_readback = SharedReadback(instance);
        if (bine_readback.Available() && !BbToggle::Disabled(BbToggle::ReadbackQueue)) {
            std::scoped_lock bine_lk{fast_readback_mutex};
            if (const u8* bine_data = bine_readback.Copy(bine_mirrorBuffer, bine_copies, bine_total,
                                               scheduler.GetWorkSemaphore()->Handle(), bine_tick)) {
                for (size_t bine_i = 0; bine_i < bine_copies.size(); ++bine_i) {
                    memory->TryWriteBacking(std::bit_cast<u8*>(bine_guests[bine_i]),
                                            bine_data + bine_copies[bine_i].dstOffset, bine_copies[bine_i].size);
                }
                bine_copied = true;
            }
        }
        if (bine_copied) {
            gpu_modified_ranges.Subtract(bine_from, block_size);
        } else if (bine_mayRecord) {
            // No readback queue: a copy in stream order, waited for.
            LayerCopyBack(bine_from >> block_shift, (bine_from >> block_shift) + 1);
            scheduler.Finish();
        } else {
            layer_read_trap_stale.fetch_add(1, std::memory_order_relaxed);
        }
        layer_read_trap_bytes.fetch_add(bine_total, std::memory_order_relaxed);
    } else if (layer_copy_back_tick != 0 && !scheduler.IsFree(layer_copy_back_tick)) {
        // A copy back recorded is not done yet.
        if (bine_mayRecord) {
            scheduler.Wait(layer_copy_back_tick);
        } else if (scheduler.IsSubmitted(layer_copy_back_tick)) {
            scheduler.GetWorkSemaphore()->Wait(layer_copy_back_tick);
        } else {
            layer_read_trap_stale.fetch_add(1, std::memory_order_relaxed);
        }
    }
    std::scoped_lock bine_lk{layer_read_trap_mutex};
    BbLayer::WriteTraps::Set(bine_from, block_size, BbLayer::WriteTraps::VramData, false);
    layer_read_trapped.Subtract(bine_from, block_size);
}

bool BufferCache::LayerCpuReadPending(VAddr bine_address, u64 bine_size) {
    // (BB_LAYER_CPU_READ_SYNC, finding 4) A CPU reader (the shader program decoder) reads guest
    // memory directly: bytes the GPU wrote into a mirror only are zeros/stale there until copied
    // back. This asks whether there are such bytes in the range: no copy, no GPU wait.
    if (!LayerCpuReadSyncOn() || bine_size == 0 || !LayerActive() ||
        bine_address + bine_size < bine_address) {
        return false;
    }
    const VAddr bine_end = bine_address + bine_size;
    for (VAddr bine_block = bine_address >> block_shift; bine_block <= (bine_end - 1) >> block_shift;
         ++bine_block) {
        const VAddr bine_from = bine_block << block_shift;
        const VAddr bine_lo = std::max(bine_address, bine_from);
        const VAddr bine_hi = std::min(bine_end, bine_from + block_size);
        if (bine_hi > bine_lo && gpu_modified_ranges.Intersects(bine_lo, bine_hi - bine_lo) &&
            Layer().AnyValid(bine_block, bine_block + 1)) {
            return true;
        }
    }
    return false;
}

bool BufferCache::LayerSyncCpuRead(VAddr bine_address, u64 bine_size, bool bine_mayRecord) {
    if (!LayerCpuReadPending(bine_address, bine_size)) {
        return false;
    }
    const VAddr bine_end = bine_address + bine_size;
    bool bine_any = false;
    for (VAddr bine_block = bine_address >> block_shift; bine_block <= (bine_end - 1) >> block_shift;
         ++bine_block) {
        const VAddr bine_from = bine_block << block_shift;
        const VAddr bine_lo = std::max(bine_address, bine_from);
        const VAddr bine_hi = std::min(bine_end, bine_from + block_size);
        if (bine_hi <= bine_lo || !gpu_modified_ranges.Intersects(bine_lo, bine_hi - bine_lo)) {
            continue;
        }
        const auto bine_mirror = Layer().MirrorAt(bine_from);
        if (!Layer().AnyValid(bine_block, bine_block + 1) || !bine_mirror) {
            continue;
        }
        const auto* bine_mirrorBuffer = static_cast<const Buffer*>(bine_mirror->owner);
        // Only the asked range (a program is a few hundred bytes in a 64 KiB block).
        boost::container::small_vector<vk::BufferCopy, 8> bine_copies;
        boost::container::small_vector<VAddr, 8> bine_guests;
        u64 bine_total = 0, bine_tick = 0;
        gpu_modified_ranges.ForEachInRange(bine_lo, bine_hi - bine_lo, [&](VAddr bine_start, VAddr bine_stop) {
            bine_copies.push_back({bine_mirrorBuffer->Offset(bine_start), bine_total,
                                   bine_stop - bine_start});
            bine_guests.push_back(bine_start);
            bine_total += Common::AlignUp(bine_stop - bine_start, 64);
            bine_tick = std::max(bine_tick, NewestGpuWrite(bine_start, bine_stop - bine_start));
        });
        if (bine_copies.empty()) {
            continue; // taken back meanwhile
        }
        // The mirror at `tick` holds the bytes: waiting for a copy from it that is not run yet
        // would read the older data (the same wait a read trap does).
        if (bine_tick != 0 && !scheduler.IsFree(bine_tick)) {
            if (bine_mayRecord) {
                scheduler.Wait(bine_tick); // the caller drained its pipe: the submission may go
            } else if (scheduler.IsSubmitted(bine_tick)) {
                scheduler.GetWorkSemaphore()->Wait(bine_tick);
            } else {
                layer_cpu_read_sync_stale.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
        }
        bool bine_copied = false;
        bool bine_readback_copied = false;
        u64 bine_synced = 0;
        auto& bine_readback = SharedReadback(instance);
        if (bine_readback.Available() && !BbToggle::Disabled(BbToggle::ReadbackQueue)) {
            std::scoped_lock bine_lk{fast_readback_mutex};
            if (const u8* bine_data = bine_readback.Copy(bine_mirrorBuffer, bine_copies, bine_total,
                                                         scheduler.GetWorkSemaphore()->Handle(),
                                                         bine_tick)) {
                for (size_t bine_i = 0; bine_i < bine_copies.size(); ++bine_i) {
                    memory->TryWriteBacking(std::bit_cast<u8*>(bine_guests[bine_i]),
                                            bine_data + bine_copies[bine_i].dstOffset,
                                            bine_copies[bine_i].size);
                    bine_synced += bine_copies[bine_i].size;
                }
                bine_copied = true;
                bine_readback_copied = true;
            }
        }
        // (finding 4) The fallback used to subtract the marks of every requested range after this,
        // copied or not. Only an in-stream copy that really took a piece takes its mark away
        // (LayerCopyBackRange does that per piece); the marked intervals are copied, not the
        // block around them.
        if (!bine_copied && bine_mayRecord) {
            for (size_t bine_i = 0; bine_i < bine_copies.size(); ++bine_i) {
                bine_synced += LayerCopyBackRange(bine_mirrorBuffer, bine_guests[bine_i],
                                                  bine_copies[bine_i].size, true);
            }
            bine_copied = bine_synced != 0;
            if (bine_copied) {
                scheduler.Finish();
            }
        }
        if (!bine_copied) {
            layer_cpu_read_sync_stale.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (bine_readback_copied) {
            for (size_t bine_i = 0; bine_i < bine_copies.size(); ++bine_i) {
                gpu_modified_ranges.Subtract(bine_guests[bine_i], bine_copies[bine_i].size);
            }
        }
        layer_cpu_read_sync_bytes.fetch_add(bine_synced, std::memory_order_relaxed);
        bine_any = true;
    }
    return bine_any;
}

void BufferCache::DownloadMemory(const Buffer* bine_arena, VAddr bine_deviceAddr, u64 bine_size) {
    boost::container::small_vector<vk::BufferCopy, 1> bine_copies;
    u64 bine_totalSizeBytes = 0;
    const VAddr bine_arenaBase = bine_arena->cpu_addr;
    memory_tracker->ForEachDownloadRange<false>(bine_deviceAddr, bine_size, [&](u64 bine_address, u64 bine_size) {
        const auto bine_addDownload = [&](VAddr bine_start, VAddr bine_end) {
            const u64 bine_newOffset = bine_start - bine_arenaBase;
            const u64 bine_newSize = bine_end - bine_start;
            bine_copies.push_back(vk::BufferCopy{
                .srcOffset = bine_newOffset,
                .dstOffset = bine_totalSizeBytes,
                .size = bine_newSize,
            });
            // Align up to avoid cache conflicts
            constexpr u64 bine_align = 64ULL;
            constexpr u64 bine_mask = ~(bine_align - 1ULL);
            bine_totalSizeBytes += (bine_newSize + bine_align - 1) & bine_mask;
        };
        gpu_modified_ranges.ForEachInRange(bine_address, bine_size, bine_addDownload);
        gpu_modified_ranges.Subtract(bine_address, bine_size);
    });
    if (bine_totalSizeBytes == 0) {
        return;
    }
    const auto bine_writeRange = [&](VAddr bine_guest, const u8* bine_src, u64 bine_bytes) {
        BbFreeCheck::Check(bine_guest, bine_bytes, bine_src, BbFreeCheck::BufferDownload);
        memory->TryWriteBacking(std::bit_cast<u8*>(bine_guest), bine_src, bine_bytes);
    };
    const auto bine_writeBack = [&](const u8* bine_data, u64 bine_dataOffset) {
        std::unique_lock bine_twinsLock{twins_mutex, std::defer_lock};
        if (TwinsEnabled()) {
            bine_twinsLock.lock();
        }
        for (const auto& bine_copy : bine_copies) {
            const VAddr bine_guest = bine_arenaBase + bine_copy.srcOffset;
            const u8* bine_src = bine_data + (bine_copy.dstOffset - bine_dataOffset);
            if (!TwinsEnabled() || twins.empty()) {
                bine_writeRange(bine_guest, bine_src, bine_copy.size);
                continue;
            }
            // bbport (BB_GPU_WRITE_TWINS): guest bytes written since their twin was made stay;
            // the page is CPU-modified, so its next upload carries them to the arena.
            ForEachTwinRun(bine_guest, bine_guest + bine_copy.size, [&](VAddr bine_from, VAddr bine_to, TwinRun bine_run) {
                if (bine_run != TwinRun::Changed) {
                    bine_writeRange(bine_from, bine_src + (bine_from - bine_guest), bine_to - bine_from);
                }
            });
            EraseTwins(bine_guest, bine_guest + bine_copy.size);
        }
    };
    const auto bine_waitStart = std::chrono::steady_clock::now();
    const u64 bine_tickBefore = scheduler.CurrentTick();
    // bbport: the readback queue copies the data once the GPU has done the newest write into
    // it (waiting for that submission only when it is still queued); the graphics queue would
    // first run all queued work (~a frame: 20-30 ms stutters whenever the game wrote into
    // memory a GPU pass had written).
    u64 bine_writeTick = 0;
    for (const auto& bine_copy : bine_copies) {
        bine_writeTick = std::max(bine_writeTick, NewestGpuWrite(bine_arenaBase + bine_copy.srcOffset, bine_copy.size));
    }
    const bool bine_writeDone = bine_writeTick != 0 && scheduler.IsFree(bine_writeTick);
    bool bine_fast = false;
    auto& bine_readback = SharedReadback(instance);
    if (bine_writeTick != 0 && bine_readback.Available() && !BbToggle::Disabled(BbToggle::ReadbackQueue)) {
        if (!bine_writeDone) {
            scheduler.Wait(bine_writeTick);
        }
        {
            std::scoped_lock bine_lk{fast_readback_mutex};
            if (const u8* bine_data = bine_readback.Copy(bine_arena, bine_copies, bine_totalSizeBytes,
                                               scheduler.GetWorkSemaphore()->Handle(),
                                               bine_writeTick)) {
                bine_writeBack(bine_data, 0);
                bine_fast = true;
            }
        }
    }
    if (!bine_fast) {
        const auto bine_download =
            staging_pool.Request(bine_totalSizeBytes, VideoCore::MemoryType::HostCached);
        for (auto& bine_copy : bine_copies) {
            bine_copy.dstOffset += bine_download.offset;
        }
        runtime.CopyBuffer(bine_arena, bine_download.buffer, bine_copies);
        scheduler.Finish();
        bine_download.buffer->Invalidate(bine_download.offset, bine_download.size);
        bine_writeBack(bine_download.mapped, bine_download.offset);
    }
    if (auto* bine_log = Readbacks()) {
        const auto bine_now = std::chrono::steady_clock::now();
        std::scoped_lock bine_lk{bine_log->mutex};
        std::fprintf(bine_log->file, "%.4f,%s,%#llx,%llu,%llu,%zu,%d,%.3f,%lld,%d,%d\n",
                     std::chrono::duration<double>(bine_now - bine_log->start).count(), readback_requester,
                     (unsigned long long)bine_deviceAddr, (unsigned long long)(bine_size >> 10),
                     (unsigned long long)(bine_totalSizeBytes >> 10), bine_copies.size(),
                     readback_is_write ? 1 : 0,
                     std::chrono::duration<double, std::milli>(bine_now - bine_waitStart).count(),
                     bine_writeTick ? (long long)(bine_tickBefore - bine_writeTick) : -1LL, bine_writeDone ? 1 : 0,
                     bine_fast ? 1 : 0);
        if (!bine_writeDone && bine_writeTick != 0) {
            // The GPU-written bindings this readback waited for (newest first).
            const u64 bine_n = written_head.load();
            u32 bine_shown = 0;
            for (u64 bine_i = bine_n; bine_i-- > (bine_n > written_bindings.size() ? bine_n - written_bindings.size() : 0) &&
                            bine_shown < 4;) {
                const WrittenBinding bine_b = written_bindings[bine_i % written_bindings.size()];
                bool bine_overlaps = false;
                u64 bine_cpuLo = ~0ull, bine_cpuHi = 0;
                for (const auto& bine_copy : bine_copies) {
                    const u64 bine_a = bine_arenaBase + bine_copy.srcOffset;
                    bine_overlaps |= bine_b.address < bine_a + bine_copy.size && bine_a < bine_b.address + bine_b.size;
                    bine_cpuLo = std::min(bine_cpuLo, bine_a);
                    bine_cpuHi = std::max(bine_cpuHi, bine_a + bine_copy.size);
                }
                if (bine_overlaps) {
                    std::fprintf(bine_log->file,
                                 "# waited for GPU write %#llx+%llu (%lld ticks before), downloaded "
                                 "%#llx..%#llx\n",
                                 (unsigned long long)bine_b.address, (unsigned long long)bine_b.size,
                                 (long long)(bine_tickBefore - bine_b.tick), (unsigned long long)bine_cpuLo,
                                 (unsigned long long)bine_cpuHi);
                    ++bine_shown;
                }
            }
        }
        std::fflush(bine_log->file);
    }
    memory_tracker->UnmarkRegionAsGpuModified(bine_deviceAddr, bine_size);
}

void BufferCache::DropTwins(VAddr bine_addr, u64 bine_size) {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    if (TwinsEnabled()) {
        std::scoped_lock bine_lk{twins_mutex};
        EraseTwins(bine_addr, bine_addr + bine_size);
    }
}

} // namespace VideoCore
