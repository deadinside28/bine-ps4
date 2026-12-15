// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// bbport: BufferCache, guest memory to the GPU: synchronizing CPU-modified ranges (uploads,
// chunk copies), memory from images, and the arena's pending sparse binds. Split out of
// buffer_cache.cpp (2026-10-26); shared state in buffer_cache_internal.h.


#include "memory/chunk_epoch.h"
#include <chrono>
#include "shim/bb_env.h"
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
#include "common/alignment.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "cp/command_processor.h"
#include "buffers/buffer.h"
#include "buffers/buffer_cache.h"
#include "layer/buffer_cache_layer_internal.h"
#include "memory/dirty_tracker.h"
#include "render/pipeline.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/vk_submit_sync.h"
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
#include "buffers/buffer_cache_internal.h"
#include "render/pass_pool_caches_lock.h"

namespace VideoCore {

bool BufferCache::IsInPlace(VAddr bine_addr, u64 bine_size) const {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    if (bine_size == 0) {
        return false;
    }
    if (LayerMode()) {
        return BbLayer::GpuMemory::Get().Resolve(bine_addr, bine_size).kind ==
               BbLayer::Resolution::Kind::InPlace;
    }
    const u64 bine_first = bine_addr >> block_shift, bine_last = (bine_addr + bine_size - 1) >> block_shift;
    // bbport: asked for every binding; the answer holds while the residency is unchanged.
    thread_local std::array<ResidencyMemo, 256> bine_inPlaceMemo{};
    auto& bine_memo = bine_inPlaceMemo[bine_first & (bine_inPlaceMemo.size() - 1)];
    const u64 bine_generation = ResidencyGeneration();
    if (bine_memo.first != bine_first || bine_memo.last != bine_last || bine_memo.generation != bine_generation) {
        bine_memo = {bine_first, bine_last, bine_generation, false, in_place_blocks.Contains(bine_first, bine_last + 1)};
    }
    return bine_memo.in_place;
}

bool BufferCache::SynchronizeMemory(const Buffer* bine_arena, VAddr bine_deviceAddr, u32 bine_size,
                                    bool bine_isWritten, bool bine_isTexelBuffer) {
    boost::container::small_vector<std::pair<vk::Buffer, vk::BufferCopy>, 4> bine_chunkCopies;
    // bbport: the arena is the game's memory there: nothing to upload, no
    // write tracking, and GPU writes need no readback. Images aliasing it still sync.
    if (!LayerMode() && IsInPlace(bine_deviceAddr, bine_size)) {
        return bine_isTexelBuffer && !bine_isWritten &&
               SynchronizeMemoryFromImage(bine_arena, bine_arena->Offset(bine_deviceAddr), bine_deviceAddr, bine_size);
    }
    // Partly in place: only the parts in VRAM are synced. An upload over a block in place would
    // write an older copy of the game's memory back into it after the game wrote it again.
    if (in_place_blocks.Overlaps(bine_deviceAddr >> block_shift,
                                                  ((bine_deviceAddr + bine_size - 1) >> block_shift) + 1)) {
        const VAddr bine_end = bine_deviceAddr + bine_size;
        bool bine_image = false;
        in_place_blocks.ForEachGap(
            bine_deviceAddr >> block_shift, ((bine_end - 1) >> block_shift) + 1, [&](u64 bine_first, u64 bine_last) {
                const VAddr bine_from = std::max<VAddr>(bine_deviceAddr, bine_first << block_shift);
                const VAddr bine_to = std::min<VAddr>(bine_end, bine_last << block_shift);
                if (bine_from < bine_to) {
                    bine_image |= SynchronizeMemory(bine_arena, bine_from, static_cast<u32>(bine_to - bine_from),
                                               bine_isWritten, bine_isTexelBuffer);
                }
            });
        return bine_image;
    }
    boost::container::small_vector<vk::BufferCopy, 4> bine_copies;
    size_t bine_totalSizeBytes{};
    const Buffer* bine_srcBuffer{};
    memory_tracker->ForEachUploadRange(
        bine_deviceAddr, bine_size, bine_isWritten,
        [&](u64 bine_addr, u64 bine_size) {
            bine_copies.emplace_back(bine_totalSizeBytes, bine_addr, bine_size);
            ++BbMem::ChunkEpoch::uploads_seen; // BB_CHUNK_COHERENCE=shadow
            bine_totalSizeBytes += bine_size;
        },
        [&] {
            // bbport (BB_GPU_WRITE_TWINS): bytes whose guest copy still matches its twin keep the
            // GPU's data in the arena; twin bytes the guest wrote since are uploaded and no
            // longer GPU-modified.
            if (TwinsEnabled() && !bine_copies.empty()) {
                std::scoped_lock bine_lk{twins_mutex};
                if (!twins.empty()) {
                    boost::container::small_vector<vk::BufferCopy, 4> bine_kept;
                    boost::container::small_vector<std::pair<VAddr, VAddr>, 4> bine_changed;
                    u64 bine_offset = 0;
                    for (const auto& bine_copy : bine_copies) {
                        ForEachTwinRun(bine_copy.dstOffset, bine_copy.dstOffset + bine_copy.size,
                                       [&](VAddr bine_from, VAddr bine_to, TwinRun bine_run) {
                                           if (bine_run == TwinRun::Unchanged) {
                                               twin_kept_bytes.fetch_add(bine_to - bine_from);
                                               return;
                                           }
                                           if (bine_run == TwinRun::Changed) {
                                               twin_guest_bytes.fetch_add(bine_to - bine_from);
                                               gpu_modified_ranges.Subtract(bine_from, bine_to - bine_from);
                                               bine_changed.emplace_back(bine_from, bine_to);
                                           }
                                           bine_kept.push_back({bine_offset, bine_from, bine_to - bine_from});
                                           bine_offset += bine_to - bine_from;
                                       });
                    }
                    // Changed parts are uploaded now: their twins are done.
                    for (const auto& [from, to] : bine_changed) {
                        EraseTwins(from, to);
                    }
                    bine_copies.assign(bine_kept.begin(), bine_kept.end());
                    bine_totalSizeBytes = bine_offset;
                }
            }
            // bbport: what lies in a guest memory chunk is copied by the GPU
            // straight from it (no CPU copy into staging); the rest goes through staging.
            if (ChunkUploads() && !bine_copies.empty()) {
                boost::container::small_vector<vk::BufferCopy, 4> bine_staged;
                u64 bine_stagedBytes = 0;
                for (const auto& bine_copy : bine_copies) {
                    const VAddr bine_address = bine_copy.dstOffset;
                    u64 bine_phys = 0;
                    uintptr_t bine_mappingEnd = 0;
                    const BbGuestMemory::Chunk* bine_chunk = nullptr;
                    if (BineHost::DirectPhys(bine_address, &bine_phys, &bine_mappingEnd) &&
                        bine_address + bine_copy.size <= bine_mappingEnd &&
                        (bine_chunk = BbGuestMemory::Find(bine_phys)) != nullptr &&
                        bine_phys + bine_copy.size <= bine_chunk->phys + bine_chunk->size) {
                        bine_chunkCopies.push_back({bine_chunk->buffer,
                                                {bine_phys - bine_chunk->phys, bine_address - bine_arena->cpu_addr,
                                                 bine_copy.size}});
                        continue;
                    }
                    bine_staged.push_back({bine_stagedBytes, bine_copy.dstOffset, bine_copy.size});
                    bine_stagedBytes += bine_copy.size;
                }
                bine_copies.assign(bine_staged.begin(), bine_staged.end());
                bine_totalSizeBytes = bine_stagedBytes;
            }
            bine_srcBuffer = UploadCopies(bine_arena, bine_copies, bine_totalSizeBytes);
        });

    if (bine_srcBuffer) {
        runtime.CopyBuffer(bine_srcBuffer, bine_arena, bine_copies);
    }
    for (const auto& [chunk_buffer, copy] : bine_chunkCopies) {
        BbStats::buffer_upload_bytes.fetch_add(copy.size, std::memory_order_relaxed);
        // bbport BB_LAYER_MEMORY: the GPU writes the game's memory too (through the chunk's
        // buffer wrapper): a copy from it waits for those writes like any buffer copy.
        if (LayerMode()) {
            const VAddr bine_address = bine_arena->cpu_addr + copy.dstOffset;
            if (const auto bine_source = LayerInPlace(bine_address, copy.size)) {
                const vk::BufferCopy bine_wrapped{bine_source->second, copy.dstOffset, copy.size};
                runtime.CopyBuffer(bine_source->first, bine_arena, std::span{&bine_wrapped, 1});
                continue;
            }
        }
        runtime.CopyFromGuestChunk(chunk_buffer, bine_arena, std::span{&copy, 1});
    }
    if (bine_isTexelBuffer && !bine_isWritten) {
        return SynchronizeMemoryFromImage(bine_arena, bine_arena->Offset(bine_deviceAddr), bine_deviceAddr, bine_size);
    }
    return false;
}

const Buffer* BufferCache::UploadCopies(const Buffer* bine_arena, std::span<vk::BufferCopy> bine_copies,
                                        size_t bine_totalSizeBytes) {
    if (bine_copies.empty()) {
        return nullptr;
    }
    BbStats::buffer_upload_bytes.fetch_add(bine_totalSizeBytes, std::memory_order_relaxed);
    const auto bine_staging = staging_pool.Request(bine_totalSizeBytes, MemoryType::HostUncached);
    // bbport: the guest memory is copied into staging on the copy threads, started now in
    // groups of about 1 MiB; submission and guest-visible fences wait for them
    // (Scheduler::WaitHostCopies).
    if (!BbToggle::Disabled(BbToggle::DeferredUploads) && bine_totalSizeBytes < 1_MB) {
        // Small uploads join the calling thread's batch.
        for (auto& bine_copy : bine_copies) {
            SmallGuestCopy({
                .run = &RunGuestCopy,
                .context = this,
                .source = bine_copy.dstOffset,
                .destination = reinterpret_cast<u64>(bine_staging.mapped + bine_copy.srcOffset),
                .size = bine_copy.size,
                .extra = reinterpret_cast<u64>(bine_staging.buffer),
            });
            bine_copy.srcOffset += bine_staging.offset;
            bine_copy.dstOffset -= bine_arena->cpu_addr;
        }
        return bine_staging.buffer;
    }
    if (!BbToggle::Disabled(BbToggle::DeferredUploads)) {
        struct HostCopy {
            VAddr source;
            u8* destination;
            u64 size;
        };
        using Group = boost::container::small_vector<HostCopy, 8>;
        auto bine_group = std::make_shared<Group>();
        u64 bine_groupBytes = 0;
        const auto bine_launch = [&] {
            BbCopy::Async([bine_group, bine_memory = memory, bine_staging] {
                for (const auto& bine_copy : *bine_group) {
                    bine_memory->CopySparseMemory(bine_copy.source, bine_copy.destination, bine_copy.size);
                }
                bine_staging.Flush();
            });
            for (const auto& bine_copy : *bine_group) {
                scheduler.NoteHostCopySource(bine_copy.source, bine_copy.size);
            }
        };
        for (auto& bine_copy : bine_copies) {
            bine_group->push_back({bine_copy.dstOffset, bine_staging.mapped + bine_copy.srcOffset, bine_copy.size});
            bine_groupBytes += bine_copy.size;
            bine_copy.srcOffset += bine_staging.offset;
            bine_copy.dstOffset -= bine_arena->cpu_addr;
            if (bine_groupBytes >= 1_MB) {
                bine_launch();
                bine_group = std::make_shared<Group>();
                bine_groupBytes = 0;
            }
        }
        if (!bine_group->empty()) {
            bine_launch();
        }
        return bine_staging.buffer;
    }
    const auto bine_copy = [&](std::size_t bine_i) {
        memory->CopySparseMemory(bine_copies[bine_i].dstOffset, bine_staging.mapped + bine_copies[bine_i].srcOffset,
                                 bine_copies[bine_i].size);
    };
    if (bine_totalSizeBytes >= 2_MB && bine_copies.size() > 1) {
        BbCopy::ParallelFor(bine_copies.size(), bine_copy);
    } else {
        for (std::size_t bine_i = 0; bine_i < bine_copies.size(); ++bine_i) {
            bine_copy(bine_i);
        }
    }
    for (auto& bine_copy : bine_copies) {
        bine_copy.srcOffset += bine_staging.offset;
        bine_copy.dstOffset -= bine_arena->cpu_addr;
    }
    bine_staging.Flush();
    return bine_staging.buffer;
}

bool BufferCache::SynchronizeMemoryFromImage(const Buffer* bine_arena, u64 bine_arenaOffset,
                                             VAddr bine_deviceAddr, u32 bine_size,
                                             std::pair<const Buffer*, u64>* bine_vramCopy) {
    if (auto bine_type = texture_cache.IsMeta(bine_deviceAddr)) {
        if (*bine_type == TextureCache::MetaType::HTile) {
            static constexpr u32 bine_zmaskUncompressed = 0xf;
            runtime.FillBuffer(bine_arena, bine_arenaOffset, bine_size, bine_zmaskUncompressed);
            return true;
        } else {
            LOG_WARNING(Render_Vulkan, "Unhandled metadata type {}", magic_enum::enum_name(*bine_type));
        }
    }
    // bbport: most texel buffers alias no image; remember misses until images change.
    const u64 bine_generation = texture_cache.RegistryGeneration();
    auto& bine_miss = image_miss_cache[((bine_deviceAddr >> 6) ^ bine_size * 0x9E3779B1u) % image_miss_cache.size()];
    // BB_EXP_TEXEL_STATS=1 (diagnostics): why the miss memo does not answer, every 5 s.
    static const bool texel_stats = bb_env_on("BB_EXP_TEXEL_STATS") != 0;
    if (texel_stats) {
        static std::atomic<u64> calls, other_key, other_generation, pending_hit, plain_hit;
        static std::atomic<u64> last_print{0};
        ++calls;
        if (bine_miss.address != bine_deviceAddr || bine_miss.size != bine_size) {
            ++other_key;
        } else if (bine_miss.generation != bine_generation) {
            ++other_generation;
        } else if (bine_miss.pending) {
            ++pending_hit;
        } else {
            ++plain_hit;
        }
        const u64 now = u64(std::chrono::steady_clock::now().time_since_epoch().count() / 1000000000);
        if (now - last_print.load() >= 5) {
            last_print = now;
            std::printf("Texel buffer image checks (5 s): %llu, slot of another range %llu, images "
                        "changed %llu, memo hits %llu (unwritten image %llu)\n",
                        (unsigned long long)calls.exchange(0), (unsigned long long)other_key.exchange(0),
                        (unsigned long long)other_generation.exchange(0),
                        (unsigned long long)(plain_hit.exchange(0) + pending_hit.load()),
                        (unsigned long long)pending_hit.exchange(0));
        }
    }
    if (bine_miss.address == bine_deviceAddr && bine_miss.size == bine_size && bine_miss.generation == bine_generation &&
        !BbToggle::Disabled(BbToggle::TextureBindingMemo)) {
        if (!bine_miss.pending) {
            return false;
        }
        // The image found last time, until the GPU writes it (then the walk below finds it).
        const Image* bine_pending = texture_cache.TryGetImage(bine_miss.pending, bine_miss.pending_uid);
        if (bine_pending && !bine_pending->SafeToDownload()) {
            return false;
        }
    }
    const ImageId bine_imageId = texture_cache.FindImageFromRange(bine_deviceAddr, bine_size);
    if (!bine_imageId) {
        // An image not yet rendered to (or written over by the CPU) is found once the GPU draws
        // into it, which changes no generation: such an image is remembered by its id and asked
        // whether it is written yet. Memoized as a plain miss, the buffer read stale memory until
        // the next image came or went (#308: frozen motion blur after a lamp or a warp, gone on
        // respawn).
        const ImageId bine_unwritten = texture_cache.FindImageFromRange(bine_deviceAddr, bine_size, false);
        if (!bine_unwritten) {
            bine_miss = {bine_deviceAddr, bine_size, bine_generation};
        } else {
            bine_miss = {bine_deviceAddr, bine_size, bine_generation, bine_unwritten,
                         texture_cache.TryGetImage(bine_unwritten, 0)->image_uid};
        }
        if (bine_unwritten && bb_env("BB_TILE_BACK_LOG")) {
            static std::atomic<u32> bine_printed{0};
            if (bine_printed.fetch_add(1) < 100) {
                std::printf("Tile back: image at %#llx+%u not written by the GPU yet\n",
                            (unsigned long long)bine_deviceAddr, bine_size);
            }
        }
        return false;
    }
    // bbport: the lookups above only read what the texture binding helper leaves alone; the
    // copy below changes image state, so the helper finishes first.
    runtime.BeforeImageAccess();
    Image& bine_image = texture_cache.GetImage(bine_imageId);
    ASSERT_MSG(bine_deviceAddr == bine_image.info.guest_address,
               "Texel buffer aliases image subresources {:x} : {:x}", bine_deviceAddr,
               bine_image.info.guest_address);
    boost::container::small_vector<vk::BufferImageCopy, 8> bine_bufferCopies;
    for (u32 bine_mip = 0; bine_mip < bine_image.info.resources.levels; bine_mip++) {
        const auto& bine_mipInfo = bine_image.info.mips_layout[bine_mip];
        const u32 bine_width = std::max(bine_image.info.size.width >> bine_mip, 1u);
        const u32 bine_height = std::max(bine_image.info.size.height >> bine_mip, 1u);
        const u32 bine_depth = std::max(bine_image.info.size.depth >> bine_mip, 1u);
        if (bine_arenaOffset + bine_mipInfo.offset + bine_mipInfo.size > bine_arena->size_bytes) {
            break;
        }
        bine_bufferCopies.push_back(vk::BufferImageCopy{
            .bufferOffset = bine_mipInfo.offset,
            .bufferRowLength = bine_mipInfo.pitch,
            .bufferImageHeight = bine_mipInfo.height,
            .imageSubresource{
                .aspectMask = bine_image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = bine_mip,
                .baseArrayLayer = 0,
                .layerCount = bine_image.info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {bine_width, bine_height, bine_depth},
        });
    }
    if (bine_bufferCopies.empty()) {
        return false;
    }
    // bbport BB_TILE_BACK_LOG=1 (diagnostics): each image written back into the game's memory
    // because a texel buffer reads it, with the age of its last GPU write in submissions.
    static const bool bine_tileBackLog = bb_env("BB_TILE_BACK_LOG") != nullptr;
    if (bine_tileBackLog) {
        static std::atomic<u32> bine_printed{0};
        if (bine_printed.fetch_add(1) < 400) {
            std::printf("Tile back: image %#llx %ux%u fmt %u tile %u size %llu, read %#llx+%u; last "
                        "GPU write %lld submissions ago, flags %#x\n",
                        (unsigned long long)bine_image.info.guest_address, bine_image.info.size.width,
                        bine_image.info.size.height, u32(bine_image.info.pixel_format),
                        u32(bine_image.info.tile_mode), (unsigned long long)bine_image.info.guest_size,
                        (unsigned long long)bine_deviceAddr, bine_size,
                        bine_image.Content().gpu_write_tick ? (long long)(scheduler.CurrentTick() -
                                                           bine_image.Content().gpu_write_tick)
                                             : -1ll,
                        u32(bine_image.Content().flags));
        }
    }
    auto& bine_tileManager = texture_cache.GetTileManager();
    // bbport: tiled in VRAM on its way to host memory (BB_LAYER_MEMORY): the shader reads that
    // copy, not the game's memory over the bus (uncached for the GPU on NVIDIA). Measured small
    // on its own (3.6 -> 3.5 ms a frame of copy dispatches with BB_GUEST_UNCACHED on an RX 7800
    // XT: their writes cost, see IsComputeImageCopy). The bytes past the image come from where
    // they are.
    // BB_TILE_BIND_VRAM=0: read in place.
    static const bool bine_bindVram = !bb_env_off("BB_TILE_BIND_VRAM");
    const bool bine_wantVram = bine_vramCopy && bine_bindVram && bine_deviceAddr == bine_image.info.guest_address;
    const auto bine_tiled = bine_tileManager.TileImage(bine_image, bine_bufferCopies, bine_arena, bine_arenaOffset,
                                              bine_wantVram ? bine_size : 0);
    if (bine_wantVram && bine_tiled.first) {
        // A binding may end at the end of its chunk's buffer (LayerInPlace).
        const u64 bine_end = std::min<u64>(bine_size, bine_arena->SizeBytes() - bine_arenaOffset);
        if (bine_end > bine_image.info.guest_size) {
            const vk::BufferCopy bine_tail{.srcOffset = bine_arenaOffset + bine_image.info.guest_size,
                                      .dstOffset = bine_tiled.second + bine_image.info.guest_size,
                                      .size = bine_end - bine_image.info.guest_size};
            runtime.CopyBuffer(bine_arena, bine_tiled.first, {&bine_tail, 1});
        }
        *bine_vramCopy = bine_tiled;
    }
    DropShadows(bine_deviceAddr, bine_size);
    // A GPU write like any other: what the GPU copies there each frame (a render target read as a
    // texel buffer) goes to VRAM instead of crossing PCIe twice (written there, read back).
    NoteGpuWrite(bine_deviceAddr, bine_size);
    return true;
}

void BufferCache::SubmitPendingArenaBinds(Vulkan::SubmitInfo& bine_info) {
    // The submission going out has the tick before the current one.
    const u64 bine_submitted = scheduler.CurrentTick() - 1;
    // Pass pool: mirrors are made or dropped only at a submission with no pass open
    // (PassPoolCaches::PassesOpen); the rest wait for one (an optimisation and lazy copy-backs).
    const bool bine_moves = !Vulkan::PassPoolCaches::PassesOpen();
    if (!bine_moves) {
        Vulkan::PassPoolCaches::NoteMovesDeferred();
    }
    if (pending_binds.empty()) {
        if (bine_moves) {
            QueueCopyBacks(bine_submitted);
            QueuePromotions(bine_submitted);
        if (DgpuSafePromoteOn() && runtime.HasPendingWriteBarriers()) {
            scheduler.EndRendering();
            runtime.FlushBarriers();
        }
        }
        return;
    }

    // bbport: blocks moved in place wait for the submission that may still
    // upload into their VRAM copy (ProcessDemotions).
    const u64 bine_waitTick = bind_wait_tick;
    const auto bine_waitSema = scheduler.GetWorkSemaphore()->Handle();
    bind_wait_tick = 0;
    const auto bine_signalSema = memory_semaphore.Handle();
    const u64 bine_signalTick = memory_semaphore.NextTick();
    // The arena binds are signalled by vkQueueBindSparse, not by a submit2: the ring checks must
    // not call a wait on this timeline pending (vk_submit_sync.h).
    Vulkan::SubmitSync::NoteBindSignal(bine_signalSema);
    bine_info.AddWait(bine_signalSema, bine_signalTick);

    // The binds go into the queue right before the submission (BB_ASYNC_SUBMIT: later, from a
    // recording thread), after the submissions still on their way there.
    auto bine_binds = std::make_shared<std::vector<ArenaBinds>>(std::move(pending_binds));
    pending_binds.clear();
    const u64 bine_tick = bine_info.scheduler_tick;
    bine_info.before_submit.push_back([this, bine_binds, bine_waitTick, bine_waitSema, bine_signalTick,
                                      bine_signalSema, bine_tick] {
        // The bindSparse goes out before this submission's own signal (in the same queue): a wait
        // on a tick at or past it would never be satisfied.
        Vulkan::SubmitSync::NoteBindWait(bine_waitTick, bine_tick);
        std::vector<vk::SparseBufferMemoryBindInfo> bine_bufferBinds;
        bine_bufferBinds.reserve(bine_binds->size());
        u64 bine_ranges = 0;
        for (const auto& bine_arenaBinds : *bine_binds) {
            bine_ranges += bine_arenaBinds.binds.size();
            bine_bufferBinds.emplace_back(vk::SparseBufferMemoryBindInfo{
                .buffer = bine_arenaBinds.arena->Handle(),
                .bindCount = static_cast<u32>(bine_arenaBinds.binds.size()),
                .pBinds = bine_arenaBinds.binds.data(),
            });
        }
        const vk::TimelineSemaphoreSubmitInfo bine_timelineSi = {
            .waitSemaphoreValueCount = bine_waitTick ? 1u : 0u,
            .pWaitSemaphoreValues = bine_waitTick ? &bine_waitTick : nullptr,
            .signalSemaphoreValueCount = 1u,
            .pSignalSemaphoreValues = &bine_signalTick,
        };
        const vk::BindSparseInfo bine_sparseInfo = {
            .pNext = &bine_timelineSi,
            .waitSemaphoreCount = bine_waitTick ? 1u : 0u,
            .pWaitSemaphores = bine_waitTick ? &bine_waitSema : nullptr,
            .bufferBindCount = static_cast<u32>(bine_bufferBinds.size()),
            .pBufferBinds = bine_bufferBinds.data(),
            .signalSemaphoreCount = 1u,
            .pSignalSemaphores = &bine_signalSema,
        };
        const auto bine_bindStart = std::chrono::steady_clock::now();
        auto bine_submitResult = instance.GetGraphicsQueue().bindSparse(bine_sparseInfo);
        const auto bine_bindMs =
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                std::chrono::steady_clock::now() - bine_bindStart)
                .count();
        arena_bind_calls.fetch_add(1, std::memory_order_relaxed);
        arena_bind_ranges.fetch_add(bine_ranges, std::memory_order_relaxed);
        arena_bind_signaled.store(bine_signalTick, std::memory_order_relaxed);
        if (bine_bindMs >= 50.0) {
            std::printf("Guest memory: vkQueueBindSparse of %llu ranges took %.0f ms in the driver\n",
                        (unsigned long long)bine_ranges, bine_bindMs);
        }
        if (bine_submitResult == vk::Result::eErrorDeviceLost) {
            Vulkan::Breadcrumbs::ReportDeviceLost("submit");
        }
        ASSERT_MSG(bine_submitResult != vk::Result::eErrorDeviceLost, "Device lost during submit");
    });
    if (bine_moves) {
        QueueCopyBacks(bine_submitted); // bound with the next submission
        QueuePromotions(bine_submitted);
        if (DgpuSafePromoteOn() && runtime.HasPendingWriteBarriers()) {
            scheduler.EndRendering();
            runtime.FlushBarriers();
        }
    }
}

void BufferCache::ReportArenaBinds() {
    const u64 bine_signaled = arena_bind_signaled.load(std::memory_order_relaxed);
    const auto [result, done] =
        instance.GetDevice().getSemaphoreCounterValue(memory_semaphore.Handle());
    std::printf("Arena binds: %llu vkQueueBindSparse calls (%llu ranges); the last one signals %llu, "
                "the GPU is at %llu%s\n",
                (unsigned long long)arena_bind_calls.load(), (unsigned long long)arena_bind_ranges.load(),
                (unsigned long long)bine_signaled,
                result == vk::Result::eSuccess ? (unsigned long long)done : 0ull,
                result == vk::Result::eSuccess && done < bine_signaled
                    ? ": the submissions after it wait for a bind not done yet"
                    : "");
}

} // namespace VideoCore
