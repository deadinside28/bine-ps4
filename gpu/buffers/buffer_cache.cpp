// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include "shim/bb_env.h"
#include <array>
#include <cstdio>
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
#include "shim/bine_host_bridge.h"
#include "bblayer_gpu_memory.h"
#include "bblayer_write_traps.h"
#include "common/alignment.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "cp/command_processor.h"
#include "buffers/buffer.h"
#include "buffers/buffer_cache.h"
#include "render/vk_draw_pipe.h"
#include "buffers/buffer_cache_budget.h"
#include "gnm_lib/bbport_hot_consts.h"
#include "memory/dirty_tracker.h"
#include "render/game_vk_prep_arena.h"
#include "render/pipeline.h"
#include "render/v2_vsharp_bind.h"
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
#include <vk_mem_alloc.h>

/// The layer's memory module asks the runtime where direct memory is mapped.
static bool LayerTranslate(uint64_t bine_va, uint64_t* bine_phys, uint64_t* bine_end) {
    uintptr_t bine_mapEnd = 0;
    if (!BineHost::DirectPhys(bine_va, bine_phys, &bine_mapEnd)) {
        return false;
    }
    *bine_end = bine_mapEnd;
    return true;
}

namespace VideoCore {

/// On an integrated GPU (Steam Deck) VRAM is the same memory: everything stays in place there.
bool integrated_gpu = false;
/// bbport: Garlic memory (type 3) is cached in VRAM, Onion in place. Optimizations, for A/B: VRAM copies uploaded by GPU copies from the
/// guest chunks (BB_CHUNK_UPLOADS=0: CPU staging), texture data bound in place whatever its type
/// (BB_INPLACE_TEXTURES=1; off: by type).
bool ChunkUploads() {
    static const bool bine_on = !bb_env_off("BB_CHUNK_UPLOADS");
    return bine_on;
}
bool ChunkTextures() {
    static const bool bine_on = !bb_env_off("BB_CHUNK_TEXTURES");
    return bine_on;
}
bool InPlaceTextures() {
    static const bool bine_on = [] {
        // Off by default: sampled data looked smeared and ghosted with it (2026-10-04).
        return bb_env_on("BB_INPLACE_TEXTURES");
    }();
    return bine_on;
}

/// bbport: the arena keeps the first binding of every block while the game runs (imported host
/// memory, NVIDIA): game data is read in place over the bus, never moved to VRAM and back, and
/// the few blocks outside the guest chunks get system memory, not VRAM. On NVIDIA (GTX 1660 Ti,
/// 615.71) the first blocks moved to VRAM held the GPU for 10 s and more, the desktop with it.
/// BB_FIXED_ARENA=1/0 forces it on/off (tests). Valid once the BufferCache checked the chunks.
bool FixedArena() {
    // Only sparse rebinding needs this NVIDIA workaround. The layer has ordinary chunk
    // buffers and VRAM mirrors, so fixing an arena that it does not use would disable all
    // its promotions on host-import GPUs (GTX 1660 Ti: zero mirrors and 10-15 FPS).
    if (BbGuestMemory::LayerMemory()) {
        return false;
    }
    static const bool bine_on = [] {
        const char* bine_env = bb_env("BB_FIXED_ARENA");
        const bool bine_fixed = bine_env && *bine_env ? bine_env[0] != '0' : BbGuestMemory::HostImported();
        if (bine_fixed) {
            std::printf("Guest memory: the arena keeps its first bindings (game data read in place, "
                        "no copies in VRAM)\n");
        }
        return bine_fixed;
    }();
    return bine_on;
}

bool MixStats() {
    static const bool bine_on = bb_env_on("BB_RESIDENCY_MIX");
    return bine_on;
}

/// bbport BB_LAYER_MEMORY=1: the layer's memory module (gpu/layer) binds the game's memory: a
/// range in place is a range of its chunk's buffer, with separate VRAM mirrors and no sparse
/// arena. FixedArena must not prohibit those mirrors.
bool LayerMode() {
    return BbGuestMemory::LayerMemory();
}

bool GarlicInVram() {
    static const bool bine_on = [] {
        const char* bine_env = bb_env("BB_GARLIC_VRAM");
        return bine_env ? bine_env[0] != '0' : !integrated_gpu;
    }();
    return bine_on && !FixedArena();
}

static constexpr size_t GDS_BUFFER_SIZE = 64_KB;
/// The stream ring: 128 MiB, 32 on GPUs with 3 GiB of VRAM or less (a frame streams about
/// 0.4 MiB, BB_STREAM_STATS); BB_STREAM_BUFFER_MB another size.
static size_t StreamBufferSize(const Vulkan::Instance& bine_instance) {
    const char* bine_env = bb_env("BB_STREAM_BUFFER_MB");
    const u64 bine_mb = bine_env ? std::strtoull(bine_env, nullptr, 10) : 0;
    const bool bine_small = !bine_instance.IsIntegrated() && bine_instance.GetTotalMemoryBudget() <= (3ull << 30);
    return (bine_mb ? bine_mb : bine_small ? 32ull : 128ull) << 20;
}

static constexpr auto ARENA_USAGE =
    vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eIndirectBuffer |
    vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eIndexBuffer |
    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eUniformBuffer |
    vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc;

std::optional<u32> FindArenaMemoryType(const vk::PhysicalDeviceMemoryProperties& bine_properties,
                                       vk::MemoryPropertyFlags bine_wanted, u32 bine_memoryTypeBits) {
    for (u32 bine_i = 0; bine_i < bine_properties.memoryTypeCount; ++bine_i) {
        if (((bine_memoryTypeBits >> bine_i) & 1) == 0) {
            continue;
        }
        const auto bine_flags = bine_properties.memoryTypes[bine_i].propertyFlags;
        if ((bine_flags & bine_wanted) == bine_wanted) {
            return bine_i;
        }
    }
    return std::nullopt;
}

BufferCache::BufferCache(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
                         Vulkan::Runtime& bine_runtime, BbCp::CommandProcessor* bine_liverpool,
                         TextureCache& bine_textureCache, BbMem::PageWatch& bine_tracker)
    : instance{bine_instance}, scheduler{bine_scheduler}, runtime{bine_runtime},
      staging_pool{bine_runtime.GetStagingPool()}, liverpool{bine_liverpool},
      memory{Core::Memory::Instance()}, texture_cache{bine_textureCache},
      memory_tracker{std::make_unique<BbMem::DirtyTracker>(bine_tracker)},
      stream_buffer{instance, scheduler, MemoryType::Stream, StreamBufferSize(instance)},
      gds_buffer{instance, 0, GDS_BUFFER_SIZE, MemoryType::Stream, "GDS Buffer"},
      memory_semaphore{instance} {
    integrated_gpu = instance.IsIntegrated();
    // bbport: the memory model needs the game's direct memory in chunks the GPU can use in place
    // (dma-buf export or host memory import: BbGuestMemory::Usable).
    if (!BbGuestMemory::MemoryModuleFits(instance) || !BbGuestMemory::Usable(instance)) {
        GuestMemoryUnusable("neither a dma-buf of system memory nor imported host memory passed "
                            "the startup checks (see the \"Guest memory:\" lines above)");
    }
    // Hooks in the game's own code, from its profile (games/). BB_GUEST_HOOKS=0: none, as for a
    // game the port knows nothing about.
    const bool has_hooks = BineHost::HasInstallHooks();
    if (has_hooks && !bb_env_off("BB_GUEST_HOOKS")) {
        static BufferCache* bine_hookedCache = this;
        BineHost::InstallGameHooks(
            +[](u64 bine_address, u64 bine_size) {
                bine_hookedCache->NoteFreshRange(bine_address, bine_size);
            },
            +[](u64 bine_address, u64 bine_size) {
                bine_hookedCache->LayerDomainDead(bine_address, bine_size); // queued: the GPU thread forgets it
            },
            +[](u64 bine_address, u64 bine_size) {
                bine_hookedCache->LayerDomainAdd(bine_address, bine_size);
            });
    } else if (has_hooks) {
        std::printf("Guest hooks: off (BB_GUEST_HOOKS=0): nothing in the game's own code is hooked\n");
    }
    if (LayerMode()) {
        BbLayer::GpuMemory::Get().SetTranslate(&LayerTranslate);
        std::printf("Guest memory: the layer's memory module binds the game's memory in place "
                    "(chunk buffers, no sparse arena for it; BB_LAYER_MEMORY=1)\n");
    }
    const std::array<u32, 2> bine_families = {instance.GetGraphicsQueueFamilyIndex(),
                                         instance.GetReadbackQueueFamilyIndex()};
    const bool bine_shared = bool(instance.GetReadbackQueue()); // as Buffer creates the arenas
    const vk::BufferCreateInfo bine_probeCi = {
        .flags =
            vk::BufferCreateFlagBits::eSparseResidency | vk::BufferCreateFlagBits::eSparseBinding,
        .size = ARENA_PAGE_SIZE,
        .usage = ARENA_USAGE,
        .sharingMode = bine_shared ? vk::SharingMode::eConcurrent : vk::SharingMode::eExclusive,
        .queueFamilyIndexCount = bine_shared ? 2u : 0u,
        .pQueueFamilyIndices = bine_shared ? bine_families.data() : nullptr,
    };
    const vk::DeviceBufferMemoryRequirements bine_reqInfo = {
        .pCreateInfo = &bine_probeCi,
    };
    const auto bine_device = instance.GetDevice();
    const auto bine_reqs = bine_device.getBufferMemoryRequirements(bine_reqInfo).memoryRequirements;
    block_size = Common::AlignUp(std::max<u64>(bine_reqs.alignment, MIN_BLOCK_SIZE), bine_reqs.alignment);
    ASSERT_MSG(std::popcount(block_size) == 1, "Sparse block size {} is not a power of two",
               block_size);
    block_shift = std::bit_width(block_size) - 1;
    blocks_per_arena_page_shift = ARENA_PAGE_BITS - block_shift;
    blocks_per_arena_page = ARENA_PAGE_SIZE / block_size;
    BbLayer::GpuMemory::Get().SetBlockShift(static_cast<u32>(block_shift));
    group_use.assign(u64{1} << (ADDRESS_SPACE_BITS - USE_GROUP_BITS), 0);
    group_demoted.assign(group_use.size(), 0);
    layer_group_use.assign(group_use.size(), 0);
    arena_memory_type_index =
        FindArenaMemoryType(instance.GetMemoryProperties(), vk::MemoryPropertyFlagBits::eDeviceLocal,
                       bine_reqs.memoryTypeBits)
            .value();
    arena_memory_type_bits = bine_reqs.memoryTypeBits;
    // BB_ARENA_VRAM_ONLY=1 (tests): the arena takes VRAM only, as NVIDIA's sparse buffers do
    // (with BB_RESIDENCY_VRAM_LIMIT_MB: VRAM running out on such a card).
    if (bb_env_on("BB_ARENA_VRAM_ONLY")) {
        arena_memory_type_bits = 1u << arena_memory_type_index;
    } else {
        const auto& bine_properties = instance.GetMemoryProperties();
        for (u32 bine_i = 0; bine_i < bine_properties.memoryTypeCount; ++bine_i) {
            const auto bine_flags = bine_properties.memoryTypes[bine_i].propertyFlags;
            if (((bine_reqs.memoryTypeBits >> bine_i) & 1) && !(bine_flags & vk::MemoryPropertyFlagBits::eDeviceLocal) &&
                (bine_flags & vk::MemoryPropertyFlagBits::eHostVisible)) {
                arena_fallback_type_index = bine_i;
                break;
            }
        }
    }

    // The window of guest addresses the table covers (Shader::PageTableBase, PageTableSpan).
    const u64 bine_bdaPagetableSize = (Shader::PageTableSpan >> block_shift) * sizeof(vk::DeviceAddress) *
                                   (LayerActive() ? 2 : 1);
    const u64 bine_faultBlocks = blocks_per_arena_page * NUM_ARENA_PAGES;
    fault_manager =
        std::make_unique<FaultBuffer>(instance, scheduler, *this, block_shift, bine_faultBlocks);
    bda_pagetable_buffer = std::make_unique<Buffer>(
        instance, 0, bine_bdaPagetableSize, MemoryType::DeviceLocal, "BDA Page Table Buffer");
    runtime.FillBuffer(bda_pagetable_buffer.get(), 0u, bine_bdaPagetableSize, 0u);
    Vulkan::GameVkDirect::NotePrepTransferDirty();
}

BufferCache::~BufferCache() {
    Vulkan::VsharpBind::ReleaseNullVsharp(&instance);
}

void BufferCache::InvalidateMemory(VAddr bine_deviceAddr, u64 bine_size, bool bine_assumeLocks) {
    if (LayerMode()) {
        LayerNoteCpuWrite(bine_deviceAddr, bine_size);
    }
    memory_tracker->InvalidateRegion(bine_deviceAddr, bine_size, [this, bine_deviceAddr, bine_size, bine_assumeLocks] {
        ReadMemory(bine_deviceAddr, bine_size, true, bine_assumeLocks);
    });
}

// bbport: the game fills its per-frame buffers (constants, skinning output) sequentially and
// every 4 KiB page cost a protection fault (~110k/s in Hunter's Nightmare, a fifth of each
// render worker's time in the kernel). A fault unprotects the aligned window around it instead;
// pages marked CPU-modified without being written only cost an upload when bound.
// Item: context = BufferCache, source = guest address, destination = host pointer, size,
// extra = the Buffer whose mapping holds the destination (flushed after the copy).
void BufferCache::RunGuestCopy(const BbCopy::Item& bine_item) {
    auto* bine_cache = static_cast<BufferCache*>(bine_item.context);
    auto* bine_dst = reinterpret_cast<u8*>(bine_item.destination);
    bine_cache->memory->CopySparseMemory(bine_item.source, bine_dst, bine_item.size);
    auto* bine_buffer = reinterpret_cast<Buffer*>(bine_item.extra);
    bine_buffer->Flush(bine_dst - bine_buffer->mapped_data.data(), bine_item.size);
}

// Small guest copies run on the recording thread (it spins for work: no wakeup, and it is
// idle most of the time); PoolSmallCopies (toggle 524288) batches them for the copy threads.
// Each source is noted once the copy is queued (a WaitHostCopies started after the note covers it).
void BufferCache::SmallGuestCopy(const BbCopy::Item& bine_item) {
    if (!scheduler.IsRecordingDeferred()) {
        // bbport: commands recorded on this thread (direct mode: the draw or dispatch after the
        // upscaler's passes; or BB_VK_RECORD_THREAD=0): the copy runs now, before the commands
        // that read it. In this thread's copy batch it ran at the next submission at the
        // earliest, possibly after a WRITE_DATA had changed its source (that wait runs only the
        // GpuComm thread's own batch). Suspected in the vertex explosions with
        // BB_VK_RECORD_THREAD=0 (issue #39).
        bine_item.run(bine_item);
    } else if (!BbToggle::Disabled(BbToggle::PoolSmallCopies)) {
        scheduler.RecordHostCopy([bine_item] { bine_item.run(bine_item); });
    } else {
        BbCopy::QueueCopy(bine_item);
    }
    scheduler.NoteHostCopySource(bine_item.source, bine_item.size);
}

void BufferCache::ExtendWriteFault(VAddr bine_deviceAddr, u64 bine_guestRip) {
    NoteCpuWrite(bine_deviceAddr, bine_guestRip);
    static const u64 bine_window = [] {
        const char* bine_env = bb_env("BB_FAULT_WINDOW");
        const u64 bine_kib = bine_env ? std::strtoull(bine_env, nullptr, 10) : 256;
        return std::bit_ceil(std::clamp<u64>(bine_kib, 4, 1024)) * 1024;
    }();
    if (bine_window <= BbMem::PageSize || BbToggle::Disabled(BbToggle::FaultWindow)) {
        return;
    }
    memory_tracker->ExtendWriteFault(Common::AlignDown(bine_deviceAddr, bine_window), bine_window);
}

std::pair<const Buffer*, u64> BufferCache::ObtainBufferImpl(VAddr bine_deviceAddr, u32 bine_size,
                                                            bool bine_isWritten, bool bine_isTexelBuffer) {
    // Based on SrShadowy/bloodborne_pc@d390bb2 by SrShadowy: a zero-size binding would wrap
    // device_addr + size - 1 and index the arena pages out of bounds. Nothing is read or written;
    // the stream buffer is the harmless empty binding.
    if (bine_size == 0) {
        return {&stream_buffer, 0};
    }
    BB_SECTION(ObtainBuffer);
    const bool bine_stats = BufferStatsEnabled();
    if (bine_stats) {
        PrintBufferStats();
        NoteHotUse(bine_deviceAddr, bine_size);
    }
    // bbport: buffers in the game's direct memory are used where they are. Small
    // read-only ones (constants) are still copied when bound (the stream path below): commands
    // decoded later (WriteData, constant RAM dumps) change them on the CPU in decode order, and
    // a draw decoded before must keep its values (buffer renaming). GPU writes are noted for
    // that: a range the GPU has yet to write is not copied.
    if (bine_isWritten && (!shadows.empty() || !write_shadows.empty())) {
        if (precise_writes && force_writes_in_place) {
            // The copy shader: it writes only the ranges its list names, not the whole
            // destination it binds (dropping by the binding wiped the copies of the dispatches
            // before it, back to back, before their draws read them).
            for (const auto& [addr, len] : *precise_writes) {
                DropShadows(addr, len);
            }
        } else {
            DropShadows(bine_deviceAddr, bine_size);
        }
    }
    // bbport: a read-only binding of blocks that were resident and in place the last time, with
    // the residency unchanged since (most bindings in place, constants with
    // BB_CONSTANTS_IN_PLACE): the arena where it is, without the residency walk.
    struct InPlaceMemo {
        u64 first = ~0ULL, last = 0, generation = 0;
        const Buffer* arena = nullptr;
    };
    // bbport BB_LAYER_MEMORY: the game's memory in place through its chunk buffer (the module
    // says which); what is not whole in one chunk takes the paths below (VRAM copies).
    // Small read-only bindings the layer serves in place (constants the GPU wrote into the game's
    // memory, read over PCIe by every wave) from the VRAM copy made after their writer
    // (ShadowGpuWrites), when there is one.
    const auto bine_smallToVram = [&](std::pair<const Buffer*, u64> bine_bound) {
        if (bine_isWritten || bine_isTexelBuffer || bine_size > STREAM_THRESHOLD || write_shadows.empty()) {
            return bine_bound;
        }
        if (std::string_view{BoundPlace(bine_bound.first)} != "game memory") {
            return bine_bound;
        }
        const auto bine_shadow = GpuWriteShadow(bine_deviceAddr, bine_size);
        if (!bine_shadow) {
            BbStats::write_shadow_misses.fetch_add(1, std::memory_order_relaxed);
            return bine_bound;
        }
        BbStats::write_shadow_hits.fetch_add(1, std::memory_order_relaxed);
        return *bine_shadow;
    };
    // BB_BIND_MEMO_FAST=verify: the memo's answer against the full path's, counted and logged.
    // The full path for a pure in-place answer is LayerBind's LayerInPlace: the same (buffer,
    // offset) the memo holds (before bine_smallToVram, which both paths share).
    std::optional<std::pair<const Buffer*, u64>> bine_bindMemoVerify;
    const auto bine_checkBindMemo = [&](const std::pair<const Buffer*, u64>& bine_bound) {
        if (!bine_bindMemoVerify) {
            return;
        }
        const bool bine_same = bine_bound == *bine_bindMemoVerify;
        (bine_same ? BbStats::bind_memo_verify_hits : BbStats::bind_memo_verify_mismatches)
            .fetch_add(1, std::memory_order_relaxed);
        if (!bine_same) {
            std::fprintf(stderr,
                         "Bind memo fast path verify: %#llx+%#x the full path bound %p+%llu, the "
                         "memo had %p+%llu\n",
                         (unsigned long long)bine_deviceAddr, bine_size,
                         static_cast<const void*>(bine_bound.first),
                         (unsigned long long)bine_bound.second,
                         static_cast<const void*>(bine_bindMemoVerify->first),
                         (unsigned long long)bine_bindMemoVerify->second);
        }
        bine_bindMemoVerify.reset();
    };
    // BB_SUBM_CONSTS=1: a small constant whose slice slides along a ring misses the memo every
    // time, and the miss costs a trap pass and a full LayerBind; the in-place lookup below is
    // memoized by range and already what such a binding takes.
    // BB_BIND_MEMO_FAST: the memo never holds a small reading binding that is neither mirrored
    // nor a constant bound in place (those are stream copies): the probe, Maintain and the trap
    // pass for them were 29.5% of its lookups, all misses.
    if (LayerMode() && !bine_isWritten && !bine_isTexelBuffer && !bine_stats && BindMemoOn() &&
        !in_place_direct &&
        (bine_size > STREAM_THRESHOLD || ConstantsInPlace() || !BindMemoFastOn() ||
         LayerMirrored(bine_deviceAddr, bine_size))) {
        // A reading binding resolved before, with nothing changed since (BindMemo).
        if (maintained_epoch != packet_epoch) {
            Maintain();
        }
        LayerProcessTraps();
        const auto bine_memo = BindMemoSlot(bine_deviceAddr, bine_size);
        const u32 bine_curSecond = BbStats::coarse_second.load(std::memory_order_relaxed);
        const bool bine_addrGenMatch = bine_memo.key.address == bine_deviceAddr &&
                                       bine_memo.key.size == bine_size &&
                                       bine_memo.key.generation == layer_generation.load(std::memory_order_relaxed);
        const bool bine_othersMatch = bine_addrGenMatch && bine_memo.key.second == bine_curSecond;
        if (bine_memo.shadow) {
            ShadowBindMemo(bine_memo, bine_deviceAddr, bine_size,
                           bine_othersMatch && bine_memo.key.epoch == BbMem::cpu_change_epoch.load(
                                                                 std::memory_order_acquire),
                           bine_othersMatch);
        }
        if (bine_othersMatch && BindMemoHolds(bine_memo.key, bine_deviceAddr, bine_size)) {
            (bine_memo.value.vram ? BbStats::bound_vram_bytes : BbStats::bound_in_place_bytes)
                .fetch_add(bine_size, std::memory_order_relaxed);
            NoteBindMemo(0);
            return bine_smallToVram({bine_memo.value.buffer, bine_memo.value.offset});
        }
        // BB_BIND_MEMO_FAST: an in-place answer does not depend on what the CPU wrote elsewhere
        // since; it stays right for the rest of the frame it was resolved in. =0 keeps the old
        // epoch-only rule (the A arm of an A/B on one binary).
        const u32 bine_curFrame =
            static_cast<u32>(BbStats::frame_number.load(std::memory_order_relaxed));
        if (bine_othersMatch && !bine_memo.value.vram && bine_memo.value.frame == bine_curFrame &&
            BindMemoFastOn()) {
            if (BindMemoFastVerify()) {
                bine_bindMemoVerify = {bine_memo.value.buffer, bine_memo.value.offset};
            } else {
                BbStats::bound_in_place_bytes.fetch_add(bine_size, std::memory_order_relaxed);
                BbStats::bind_memo_frame_hits.fetch_add(1, std::memory_order_relaxed);
                NoteBindMemo(0);
                return bine_smallToVram({bine_memo.value.buffer, bine_memo.value.offset});
            }
        }
        if (!bine_memo.shadow && bine_addrGenMatch &&
            !(bine_memo.key.epoch & BbMem::ChunkEpoch::GlobalFlag) &&
            BindMemoHolds(bine_memo.key, bine_deviceAddr, bine_size)) {
            NoteUse(bine_deviceAddr, bine_size);
            if (bine_memo.value.vram) {
                const u64 bine_first = bine_deviceAddr >> block_shift;
                const u64 bine_end = ((bine_deviceAddr + bine_size - 1) >> block_shift) + 1;
                NoteBlocksBound(bine_first, bine_end);
                NoteDirectUse(bine_deviceAddr, bine_size);
            }
            bine_memo.key.second = bine_curSecond;
            (bine_memo.value.vram ? BbStats::bound_vram_bytes : BbStats::bound_in_place_bytes)
                .fetch_add(bine_size, std::memory_order_relaxed);
            NoteBindMemo(0);
            bine_bindMemoVerify.reset(); // the memo held by its epoch: not the frame rule's case
            return bine_smallToVram({bine_memo.value.buffer, bine_memo.value.offset});
        }
        NoteBindMemo(bine_memo.key.address != bine_deviceAddr || bine_memo.key.size != bine_size ? 1
                     : bine_memo.key.generation != layer_generation.load(std::memory_order_relaxed) ? 2
                     : bine_memo.key.second != bine_curSecond                                    ? 3
                                                                                                 : 4);
    }
    if (in_place_direct && maintained_epoch != packet_epoch) {
        Maintain(); // what the memo above does first: residency changes queued since
    }
    // Unified memory: a small reading binding where the game's memory is (memory_model.h).
    static const bool bine_smallInPlace = SmallReadsInPlace(instance.IsIntegrated());
    if (bine_smallInPlace && LayerMode() && !bine_isWritten && !bine_isTexelBuffer && !bine_stats &&
        bine_size <= STREAM_THRESHOLD && !LayerMirrored(bine_deviceAddr, bine_size)) {
        if (const auto bine_bound = LayerInPlace(bine_deviceAddr, bine_size)) {
            BbStats::bound_in_place_bytes.fetch_add(bine_size, std::memory_order_relaxed);
            bine_checkBindMemo(*bine_bound);
            return *bine_bound;
        }
    }
    if (LayerMode() && (bine_isWritten || bine_size > STREAM_THRESHOLD || ConstantsInPlace() ||
                        IsRegionGpuModified(bine_deviceAddr, bine_size) || LayerMirrored(bine_deviceAddr, bine_size))) {
        if (const auto bine_bound = LayerBind(bine_deviceAddr, bine_size, bine_isWritten, bine_isTexelBuffer)) {
            bine_checkBindMemo(*bine_bound);
            return bine_smallToVram(*bine_bound);
        }
        if (bine_bindMemoVerify) {
            // The memo said in place; LayerBind declined (the range is not one chunk buffer now).
            BbStats::bind_memo_verify_mismatches.fetch_add(1, std::memory_order_relaxed);
            bine_bindMemoVerify.reset();
        }
        if (!bine_isWritten && !bine_isTexelBuffer) {
            if (const auto bine_stitched = LayerStitch(bine_deviceAddr, bine_size)) {
                return *bine_stitched;
            }
        }
        NoteLayerMiss(bine_deviceAddr, bine_size, bine_isWritten);
    }
    if (bine_bindMemoVerify) {
        // The full path did not take LayerBind at all (the layer changed under the memo).
        BbStats::bind_memo_verify_mismatches.fetch_add(1, std::memory_order_relaxed);
        bine_bindMemoVerify.reset();
    }
    thread_local std::array<InPlaceMemo, 256> bine_inPlaceReads{};
    const u64 bine_memoFirst = bine_deviceAddr >> block_shift;
    const u64 bine_memoLast = (bine_deviceAddr + bine_size - 1) >> block_shift;
    auto& bine_readMemo = bine_inPlaceReads[bine_memoFirst & (bine_inPlaceReads.size() - 1)];
    const bool bine_memoCandidate = !LayerMode() && !bine_isWritten &&
                                !bine_isTexelBuffer && !bine_stats &&
                                (bine_size > STREAM_THRESHOLD || ConstantsInPlace());
    if (bine_memoCandidate && maintained_epoch != packet_epoch) {
        Maintain(); // what EnsureResident does first: residency changes queued since
    }
    if (bine_memoCandidate && bine_readMemo.first == bine_memoFirst && bine_readMemo.last == bine_memoLast &&
        bine_readMemo.generation == ResidencyGeneration()) {
        NoteUse(bine_memoFirst << block_shift, (bine_memoLast - bine_memoFirst + 1) << block_shift);
        BbStats::bound_in_place_bytes.fetch_add(bine_size, std::memory_order_relaxed);
        return {bine_readMemo.arena, bine_readMemo.arena->Offset(bine_deviceAddr)};
    }
    if ((bine_isWritten || bine_size > STREAM_THRESHOLD || ConstantsInPlace() ||
                           IsRegionGpuModified(bine_deviceAddr, bine_size))) {
        const u64 bine_firstBlock = bine_deviceAddr >> block_shift;
        const u64 bine_lastBlock = (bine_deviceAddr + bine_size - 1) >> block_shift;
        const auto* bine_arena = GetArena(bine_firstBlock, bine_lastBlock);
        if (!bine_arena) {
            // GetArena refuses a binding outside the page table or over more than two 4 GiB pages
            // (d390bb2): keep the draw alive through the stream buffer instead of dereferencing null.
            return {&stream_buffer, 0};
        }
        // GPU-written buffers: in place with write tracking (CPU reads of them stay coherent, as
        // before). Without it the GPU is a writer we hear of, like the loaders: VRAM wherever whole
        // blocks are known data, as a default heap. The CPU does not read what the GPU wrote there
        // (no readbacks: BB_READBACKS was relaxed before too); BB_GPU_WRITES_IN_PLACE=1 keeps them
        // in place (PCIe, ~9 ms a frame on an RX 7800 XT).
        static const bool bine_writesInPlaceForced = bb_env_on("BB_GPU_WRITES_IN_PLACE");
        const bool bine_writesInPlace = bine_writesInPlaceForced || force_writes_in_place;
        if (bine_isWritten && !bine_writesInPlace) {
            NoteGpuWrite(bine_deviceAddr, bine_size);
        }
        EnsureResident(bine_arena, bine_firstBlock, bine_lastBlock, bine_isWritten && bine_writesInPlace);
        if (MixStats()) {
            NoteResidencyMix(bine_firstBlock, bine_lastBlock, bine_size, bine_isWritten);
        }
        if (bine_isWritten && bine_size > 64_KB && BbStats::enabled) {
            NoteLargeGpuWrite(bine_deviceAddr, bine_size);
        }
        if (IsInPlace(bine_deviceAddr, bine_size)) {
            if (bine_isWritten) {
                WatchGpuWrite(bine_deviceAddr, bine_size, __LINE__), WriteTicks().Note(bine_deviceAddr, bine_size, scheduler.CurrentTick());
            }
            BbStats::bound_in_place_bytes.fetch_add(bine_size, std::memory_order_relaxed);
            if (bine_isWritten) {
                BbStats::bound_in_place_written_bytes.fetch_add(bine_size, std::memory_order_relaxed);
            }
            std::pair<const Buffer*, u64> bine_vramCopy{};
            if (bine_isTexelBuffer && !bine_isWritten) {
                SynchronizeMemoryFromImage(bine_arena, bine_arena->Offset(bine_deviceAddr), bine_deviceAddr, bine_size,
                                           &bine_vramCopy);
            }
            TraceBinding(bine_deviceAddr, bine_size, bine_isWritten, bine_isWritten ? 0 : 2);
            if (bine_vramCopy.first) {
                return bine_vramCopy; // the image tiled in VRAM (SynchronizeMemoryFromImage)
            }
            if (!bine_isWritten && !bine_isTexelBuffer) {
                if (const auto bine_shadow = ShadowCopy(bine_deviceAddr, bine_size)) {
                    return *bine_shadow;
                }
            }
            if (bine_memoCandidate) {
                bine_readMemo = {bine_memoFirst, bine_memoLast, ResidencyGeneration(), bine_arena};
            }
            return {bine_arena, bine_arena->Offset(bine_deviceAddr)};
        }
    }
    // BB_EXP_NO_STREAM=1 (experiment, the flicker): never through the stream buffer.
    static const bool bine_noStream = bb_env("BB_EXP_NO_STREAM") != nullptr;
    // For read-only buffers use device local stream buffer to reduce renderpass breaks.
    if (!bine_isWritten && bine_size <= STREAM_THRESHOLD && !IsRegionGpuModified(bine_deviceAddr, bine_size) &&
        !bine_noStream) {
        BB_SECTION(ObtainStream);
        std::optional<BbHotConsts::Snapshot> bine_hotConsts;
        if (BbHotConsts::CensusEnabled()) {
            bine_hotConsts.emplace(bine_deviceAddr, bine_size, BbHotConsts::Stream);
        }
        if (bine_stats) {
            auto& bine_region = Stats().regions[RegionKey(bine_deviceAddr)];
            ++bine_region.stream_count;
            bine_region.stream_bytes += bine_size;
        }
        // bbport: the guest data is copied on a copy thread, started now; submission and
        // guest-visible fences wait for it (Scheduler::WaitHostCopies).
        if (!stream_buffer.mapped_data.empty() &&
            !BbToggle::Disabled(BbToggle::DeferredStreamCopies)) {
            if (const auto bine_offset = stream_buffer.Reserve(bine_size, instance.UniformMinAlignment())) {
                SmallGuestCopy({
                    .run = &RunGuestCopy,
                    .context = this,
                    .source = bine_deviceAddr,
                    .destination = reinterpret_cast<u64>(stream_buffer.mapped_data.data() + *bine_offset),
                    .size = bine_size,
                    .extra = reinterpret_cast<u64>(static_cast<Buffer*>(&stream_buffer)),
                });
                if (bine_hotConsts) {
                    bine_hotConsts->Copied(bine_size); // the queued copy covers these bytes
                }
                TraceBinding(bine_deviceAddr, bine_size, false, 3);
                return {&stream_buffer, *bine_offset};
            }
        }
        const auto [data, offset] = stream_buffer.Map(bine_size, instance.UniformMinAlignment());
        memory->CopySparseMemory(bine_deviceAddr, data, bine_size);
        stream_buffer.Commit();
        if (bine_hotConsts) {
            bine_hotConsts->Copied(bine_size);
        }
        TraceBinding(bine_deviceAddr, bine_size, false, 3);
        return {&stream_buffer, offset};
    }
    const u64 bine_firstBlock = bine_deviceAddr >> block_shift;
    const u64 bine_lastBlock = (bine_deviceAddr + bine_size - 1) >> block_shift;
    const auto* bine_arena = GetArena(bine_firstBlock, bine_lastBlock);
    if (!bine_arena) {
        return {&stream_buffer, 0}; // d390bb2: no arena for an impossible span
    }
    EnsureResident(bine_arena, bine_firstBlock, bine_lastBlock);
    BB_SECTION(ObtainVram);
    if (!bine_isWritten) {
    }
    const u64 bine_uploadedBefore = BbStats::buffer_upload_bytes.load(std::memory_order_relaxed);
    BbStats::bound_vram_bytes.fetch_add(bine_size, std::memory_order_relaxed);
    SynchronizeMemory(bine_arena, bine_deviceAddr, bine_size, bine_isWritten, bine_isTexelBuffer);
    if (bine_stats) {
        auto& bine_region = Stats().regions[RegionKey(bine_deviceAddr)];
        ++bine_region.arena_count;
        bine_region.arena_bytes += bine_size;
        bine_region.upload_bytes +=
            BbStats::buffer_upload_bytes.load(std::memory_order_relaxed) - bine_uploadedBefore;
    }
    if (bine_isWritten) {
        gpu_modified_ranges.Add(bine_deviceAddr, bine_size);
        WatchGpuWrite(bine_deviceAddr, bine_size, __LINE__), WriteTicks().Note(bine_deviceAddr, bine_size, scheduler.CurrentTick());
        if (Readbacks()) {
            written_bindings[written_head.fetch_add(1) % written_bindings.size()] =
                WrittenBinding{bine_deviceAddr, bine_size, scheduler.CurrentTick()};
        }
    }
    TraceBinding(bine_deviceAddr, bine_size, bine_isWritten, bine_isWritten ? 1 : 4);
    return {bine_arena, bine_arena->Offset(bine_deviceAddr)};
}

std::optional<std::pair<const Buffer*, u64>> BufferCache::CommandWriteMirror(VAddr bine_deviceAddr,
                                                                           u32 bine_size) {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    if (!LayerMode() || bine_size == 0) {
        return std::nullopt;
    }
    const auto bine_resolution = BbLayer::GpuMemory::Get().Resolve(bine_deviceAddr, bine_size);
    if (bine_resolution.kind != BbLayer::Resolution::Kind::Mirror) {
        return std::nullopt;
    }
    // Not over volatile blocks (refreshed from the game's memory anyway) or data only the GPU has
    // there (copied back before a demotion; a write beside it keeps the rules simple).
    const u64 bine_first = bine_deviceAddr >> block_shift, bine_end = ((bine_deviceAddr + bine_size - 1) >> block_shift) + 1;
    if (layer_volatile.Overlaps(bine_first, bine_end) || gpu_modified_ranges.Intersects(bine_deviceAddr, bine_size)) {
        return std::nullopt;
    }
    auto* bine_mirror = static_cast<Buffer*>(bine_resolution.span.source->owner);
    return std::pair<const Buffer*, u64>{bine_mirror, bine_mirror->Offset(bine_deviceAddr)};
}

std::optional<std::pair<const Buffer*, u64>> BufferCache::CommandWriteTarget(VAddr bine_deviceAddr,
                                                                           u32 bine_size) {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    if (bine_size == 0) {
        return std::nullopt;
    }
    if (LayerMode()) {
        // Written by the GPU in place: a VRAM copy of it would be stale (step 3a), unless the
        // range is whole in one mirror: then the caller writes that copy too (CommandWriteMirror).
        // Demoting it made watched blocks (BB_LAYER_WATCH) go back and forth between VRAM and in
        // place (WRITE_DATA beside the data shaders read: 2 GiB a minute).
        if (!CommandWriteMirror(bine_deviceAddr, bine_size)) {
            LayerDemote(bine_deviceAddr >> block_shift, ((bine_deviceAddr + bine_size - 1) >> block_shift) + 1,
                        true, 2);
        }
        const auto bine_target = LayerInPlace(bine_deviceAddr, bine_size);
        if (bine_target) {
            NoteCommandWriteTick(bine_deviceAddr, bine_size, scheduler.CurrentTick());
        }
        return bine_target;
    }
    const u64 bine_firstBlock = bine_deviceAddr >> block_shift;
    const u64 bine_lastBlock = (bine_deviceAddr + bine_size - 1) >> block_shift;
    const auto* bine_arena = GetArena(bine_firstBlock, bine_lastBlock);
    if (!bine_arena) {
        return std::nullopt; // d390bb2: no arena for an impossible span
    }
    EnsureResident(bine_arena, bine_firstBlock, bine_lastBlock);
    if (!IsInPlace(bine_deviceAddr, bine_size)) {
        return std::nullopt;
    }
    NoteCommandWriteTick(bine_deviceAddr, bine_size, scheduler.CurrentTick());
    return std::pair<const Buffer*, u64>{bine_arena, bine_arena->Offset(bine_deviceAddr)};
}

std::pair<const Buffer*, u64> BufferCache::ObtainBufferForImage(VAddr bine_deviceAddr, u32 bine_size) {
    // Based on SrShadowy/bloodborne_pc@d390bb2 by SrShadowy: a zero-size image binding would
    // wrap the range and index the arena pages out of bounds; give it the empty stream binding.
    if (bine_size == 0) {
        return {&stream_buffer, 0};
    }
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    // bbport: texture data is read by the GPU from the game's memory itself:
    // through the arena where it is bound in place, else (BB_CHUNK_TEXTURES) from its guest
    // memory chunk.
    if (LayerMode()) {
        // From its mirror where the data is in VRAM (the GPU may have written it there), else
        // in place (a mixed range: the GPU's data in mirrors copied back first, LayerBind). No
        // mirror is made for an upload: the image holds the data in VRAM.
        if (const auto bine_source = LayerBind(bine_deviceAddr, bine_size, false, false, false)) {
            TraceBinding(bine_deviceAddr, bine_size, false, 6);
            return *bine_source;
        }
        if (const auto bine_stitched = LayerStitch(bine_deviceAddr, bine_size)) {
            return *bine_stitched;
        }
        NoteLayerMiss(bine_deviceAddr, bine_size, false);
    } else {
        const u64 bine_firstBlock = bine_deviceAddr >> block_shift;
        const u64 bine_lastBlock = (bine_deviceAddr + bine_size - 1) >> block_shift;
        if (InPlaceTextures()) {
            if (const auto* bine_inPlaceArena = GetArena(bine_firstBlock, bine_lastBlock)) {
                EnsureResident(bine_inPlaceArena, bine_firstBlock, bine_lastBlock, true);
            }
        }
        if (IsInPlace(bine_deviceAddr, bine_size)) {
            const auto* bine_arena = GetArena(bine_firstBlock, bine_lastBlock);
            if (!bine_arena) {
                return {&stream_buffer, 0}; // d390bb2: no arena for an impossible span
            }
            TraceBinding(bine_deviceAddr, bine_size, false, 5);
            return {bine_arena, bine_arena->Offset(bine_deviceAddr)};
        }
        if (ChunkTextures() && !IsRegionGpuModified(bine_deviceAddr, bine_size)) {
            if (const auto bine_source = GuestChunkSource(bine_deviceAddr, bine_size)) {
                TraceBinding(bine_deviceAddr, bine_size, false, 6);
                    return *bine_source;
            }
        }
    }
    if (IsRegionGpuModified(bine_deviceAddr, bine_size)) {
        TraceBinding(bine_deviceAddr, bine_size, false, 7);
        return ObtainBuffer(bine_deviceAddr, bine_size, false);
    }
    TraceBinding(bine_deviceAddr, bine_size, false, 9);
    const auto bine_staging = staging_pool.Request(bine_size, VideoCore::MemoryType::HostUncached,
                                              instance.StorageMinAlignment());
    if (!BbToggle::Disabled(BbToggle::DeferredUploads)) {
        // bbport: texture data is copied on the copy threads (streaming: 100+ MB per frame);
        // the upload reads the staging only after submission, which waits for the copies.
        constexpr u64 bine_chunk = 1_MB;
        for (u64 bine_offset = 0; bine_offset < bine_staging.size; bine_offset += bine_chunk) {
            const BbCopy::Item bine_item{
                .run = &RunGuestCopy,
                .context = this,
                .source = bine_deviceAddr + bine_offset,
                .destination = reinterpret_cast<u64>(bine_staging.mapped + bine_offset),
                .size = std::min(bine_chunk, bine_staging.size - bine_offset),
                .extra = reinterpret_cast<u64>(bine_staging.buffer),
            };
            if (bine_staging.size < bine_chunk) {
                SmallGuestCopy(bine_item);
            } else {
                BbCopy::Async([bine_item] { bine_item.run(bine_item); });
                scheduler.NoteHostCopySource(bine_item.source, bine_item.size);
            }
        }
        return {bine_staging.buffer, bine_staging.offset};
    }
    memory->CopySparseMemory(bine_deviceAddr, bine_staging.mapped, bine_staging.size);
    bine_staging.Flush();
    return {bine_staging.buffer, bine_staging.offset};
}

bool BufferCache::IsRegionCpuModified(VAddr bine_addr, size_t bine_size) {
    return memory_tracker->IsRegionCpuModified(bine_addr, bine_size);
}

bool BufferCache::HasGpuWrittenInRange(VAddr bine_addr, size_t bine_size) {
    const auto pool_lock = PoolLock();
    if (gpu_modified_ranges.Intersects(bine_addr, bine_size)) {
        return true;
    }
    return IsRegionGpuModified(bine_addr, bine_size);
}

bool BufferCache::HasMirrorGpuModifiedInRange(VAddr bine_addr, size_t bine_size) {
    const auto pool_lock = PoolLock();
    if (gpu_modified_ranges.Intersects(bine_addr, bine_size)) {
        return true;
    }
    static const bool bine_gpuDataCheck = !bb_env_off("BB_GPU_DATA_CHECK");
    return bine_gpuDataCheck && !LayerMode() &&
           gpu_written_bytes.Overlaps(bine_addr, bine_addr + bine_size) &&
           !IsInPlace(bine_addr, bine_size);
}

bool BufferCache::IsRegionGpuModified(VAddr bine_addr, size_t bine_size) {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    if (memory_tracker->IsRegionGpuModified(bine_addr, bine_size)) {
        return true;
    }
    // bbport: GPU writes are not tracked per page; one not done yet counts.
    // So does what the GPU wrote into a VRAM copy (NoteGpuWrite: its data, as a default heap):
    // the game's memory under it is older (issue #122). BB_GPU_DATA_CHECK=0: not counted.
    static const bool bine_gpuDataCheck = !bb_env_off("BB_GPU_DATA_CHECK");
    if (bine_gpuDataCheck && !LayerMode() && gpu_written_bytes.Overlaps(bine_addr, bine_addr + bine_size) &&
        !IsInPlace(bine_addr, bine_size)) {
        return true;
    }
    const u64 bine_tick = NewestGpuWrite(bine_addr, bine_size);
    if (bine_tick == 0 || scheduler.GetWorkSemaphore()->IsFree(bine_tick)) {
        return false;
    }
    // Asking the driver is a system call, and the GPU command thread asks for thousands of
    // constant bindings a frame: at most every ~250 us per thread (until then the write
    // counts as not done, which only takes the slower, always correct path; the GPU signal
    // thread refreshes the known tick on every fence anyway).
    thread_local u64 bine_lastRefresh = 0;
    if (const u64 bine_now = __rdtsc(); bine_now - bine_lastRefresh > 800000) {
        bine_lastRefresh = bine_now;
        scheduler.GetWorkSemaphore()->Refresh();
    }
    return !scheduler.GetWorkSemaphore()->IsFree(bine_tick);
}

u32 BufferCache::GpuModifiedWhy(VAddr bine_addr, size_t bine_size) {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    if (memory_tracker->IsRegionGpuModified(bine_addr, bine_size)) {
        return 1;
    }
    if (!LayerMode() && gpu_written_bytes.Overlaps(bine_addr, bine_addr + bine_size) && !IsInPlace(bine_addr, bine_size)) {
        return 2;
    }
    const u64 bine_tick = NewestGpuWrite(bine_addr, bine_size);
    if (bine_tick != 0 && !scheduler.GetWorkSemaphore()->IsFree(bine_tick)) {
        static std::atomic<u64> bine_seen{0};
        if (const u64 bine_n = bine_seen.fetch_add(1); bine_n % 20000 == 0 && bine_n < 20000 * 40) {
            std::printf("GPU-modified why: %#llx+%zu page tick %llu precise tick %llu (now done %llu)\n",
                        (unsigned long long)bine_addr, bine_size,
                        (unsigned long long)WriteTicks().Newest(bine_addr, bine_size),
                        (unsigned long long)PreciseTicks().Newest(bine_addr, bine_size),
                        (unsigned long long)scheduler.GetWorkSemaphore()->KnownGpuTick());
        }
        return 3;
    }
    return 0;
}

void BufferCache::ProcessFaultBuffer() {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    fault_manager->ProcessFaultBuffer();
}

void BufferCache::SynchronizeDmaBuffers() {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    for (const auto& bine_range : resident_ranges) {
        const u64 bine_page = bine_range.start >> (ARENA_PAGE_BITS - block_shift);
        const VAddr bine_deviceAddr = bine_range.start << block_shift;
        const u64 bine_size = (bine_range.end - bine_range.start) << block_shift;
        SynchronizeMemory(address_space[bine_page], bine_deviceAddr, bine_size, false, false);
    }
}

const Buffer* BufferCache::GetArena(u64 bine_firstBlock, u64 bine_lastBlock) {
    // Based on SrShadowy/bloodborne_pc@d390bb2 by SrShadowy: a malformed binding (size 0 used to
    // wrap, an address past the table) must not index address_space out of bounds; the callers
    // fall back instead.
    if (bine_firstBlock > bine_lastBlock) {
        return nullptr;
    }
    // Arenas cover whole 4 GiB pages of the address space; a binding lies in at most two pages.
    const u64 bine_firstPage = bine_firstBlock >> blocks_per_arena_page_shift;
    const u64 bine_lastPage = bine_lastBlock >> blocks_per_arena_page_shift;
    if (bine_firstPage >= NUM_ARENA_PAGES || bine_lastPage >= NUM_ARENA_PAGES) {
        static std::atomic<u64> reported{0};
        const u64 n = reported.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || n % 1024 == 0) {
            LOG_ERROR(Render, "GetArena page out of bounds: {}..{} ({} pages), binding skipped",
                      bine_firstPage, bine_lastPage, NUM_ARENA_PAGES);
        }
        return nullptr;
    }
    if (bine_lastPage - bine_firstPage > 1) {
        static std::atomic<u64> reported{0};
        const u64 n = reported.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || n % 1024 == 0) {
            LOG_ERROR(Render, "GetArena spans {} pages ({}..{}), binding skipped",
                      bine_lastPage - bine_firstPage + 1, bine_firstPage, bine_lastPage);
        }
        return nullptr;
    }
    const Buffer* bine_first = address_space[bine_firstPage];
    const Buffer* bine_last = address_space[bine_lastPage];
    if (bine_first == bine_last) {
        if (!bine_first) {
            Buffer& bine_created =
                arenas.emplace_back(instance, bine_firstPage << ARENA_PAGE_BITS,
                                    (bine_lastPage - bine_firstPage + 1) << ARENA_PAGE_BITS,
                                    MemoryType::Sparse);
            bine_created.is_arena = true;
            bine_first = &bine_created;
            address_space[bine_firstPage] = bine_first;
            address_space[bine_lastPage] = bine_first;
            if (bb_env("BB_BDA_LOG")) {
                std::printf("BDA: arena %#llx+%#llx at GPU %#llx\n",
                            (unsigned long long)bine_first->cpu_addr,
                            (unsigned long long)bine_first->size_bytes,
                            (unsigned long long)bine_first->BufferDeviceAddress());
            }
        }
        return bine_first;
    }

    // Different arenas (or one and none): one arena over both, their resident blocks bound into
    // it again.
    LOG_WARNING(Render, "Migrating arena");
    const VAddr bine_base = bine_first ? bine_first->cpu_addr : bine_firstPage << ARENA_PAGE_BITS;
    const u64 bine_firstSize = bine_first ? bine_first->size_bytes : ARENA_PAGE_SIZE;
    const u64 bine_lastSize = bine_last ? bine_last->size_bytes : ARENA_PAGE_SIZE;
    const u64 bine_baseBlock = bine_base >> block_shift;
    const u64 bine_endBlock = (bine_base + bine_firstSize + bine_lastSize) >> block_shift;
    Buffer& bine_mergedArena =
        arenas.emplace_back(instance, bine_base, bine_firstSize + bine_lastSize, MemoryType::Sparse);
    bine_mergedArena.is_arena = true;
    const Buffer* bine_merged = &bine_mergedArena;
    auto* bine_binds = BindsForArena(bine_merged);
    resident_ranges.ForEachInRange(bine_baseBlock, bine_endBlock, [&](const Backing& bine_backing) {
        const u64 bine_start = std::max(bine_baseBlock, bine_backing.start);
        const u64 bine_end = std::min(bine_endBlock, bine_backing.end);
        bine_binds->binds.push_back(vk::SparseMemoryBind{
            .resourceOffset = (bine_start - bine_baseBlock) << block_shift,
            .size = (bine_end - bine_start) << block_shift,
            .memory = bine_backing.memory,
            .memoryOffset = (bine_backing.offset + (bine_start - bine_backing.start)) << block_shift,
        });
    });
    const auto bine_assign = [&](u64 bine_page, u64 bine_bytes) {
        for (u64 bine_i = 0; bine_i < (bine_bytes >> ARENA_PAGE_BITS); ++bine_i) {
            if (bine_page + bine_i < NUM_ARENA_PAGES) {
                address_space[bine_page + bine_i] = bine_merged;
            }
        }
    };
    bine_assign(bine_base >> ARENA_PAGE_BITS, bine_firstSize);
    bine_assign(bine_lastPage, bine_lastSize);
    return bine_merged;
}

bool BufferCache::PoolConcurrent() {
    static const bool on = [] {
        const char* env = bb_env("BB_PASS_POOL");
        return env != nullptr && std::strcmp(env, "worker") == 0;
    }();
    return on;
}

std::recursive_mutex& BufferCache::PoolMutex() const {
    return texture_cache.mutex;
}

} // namespace VideoCore

namespace VideoCore {
std::unique_lock<std::recursive_mutex> BufferCache::PoolLock() const {
    if (!PoolConcurrent() || !Vulkan::DrawPipe::OnStageB()) {
        return {};
    }
    return std::unique_lock<std::recursive_mutex>{PoolMutex()};
}
} // namespace VideoCore

namespace VideoCore {
thread_local std::array<BufferCache::PagedRanges, 2> BufferCache::paged_ranges{};
} // namespace VideoCore
