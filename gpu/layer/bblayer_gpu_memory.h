// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport layer: the PS4 GPU's view of memory on a PC GPU, without sparse resources.
//
// The PS4 GPU addresses the one shared memory through its own virtual memory: every V#, T# and
// pointer a shader gets is a guest virtual address. Here the GPU reaches that memory through
// ordinary Vulkan buffers ("sources"): the game's own memory (chunks of direct memory the GPU can
// use where they are: dma-buf or imported host memory) and mirrors (VRAM copies of guest ranges,
// kept current by the caller). A range that lies whole in one source is bound like any buffer;
// the module answers where. Mirrors cover runs of blocks moved to VRAM: one buffer per run (runs
// that meet are merged into a new mirror), so a range all in VRAM is one buffer range too.
//
// Independent of the shadPS4 code: plain Vulkan handles, guest addresses, physical addresses of
// direct memory. See docs/MEMORY_MODULE_PLAN.ru.md.
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace BbLayer {

/// A Vulkan buffer over memory the GPU reads guest data from.
struct MemorySource {
    enum class Kind : std::uint8_t {
        Guest,  ///< a chunk of the game's direct memory, used in place (CPU-coherent)
        Mirror, ///< a VRAM copy of guest addresses [base, base + size)
    };
    Kind kind = Kind::Guest;
    std::uint64_t base = 0; ///< Guest: first physical address it holds; Mirror: first guest address
    std::uint64_t size = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress device_address = 0; ///< 0 when the memory has no device address
    void* owner = nullptr;              ///< the caller's object for this source (its buffer wrapper)
    std::uint64_t ready_tick = 0;       ///< scheduler tick whose copy populates this mirror (0: settled)
};

/// Part of a guest range in one source: [va, va + size) is at `offset` in `source`.
struct Span {
    const MemorySource* source = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t va = 0;
    std::uint64_t size = 0;
};

/// A guest range bound in one in-place guest source (BB_GAME_VK_DIRECT's lock-free lookup).
struct InPlaceBinding {
    VkBuffer buffer = VK_NULL_HANDLE;
    std::uint64_t offset = 0;
    std::uint64_t valid_version = 0; ///< ValidVersion() at the answer; stale when it moved
};

/// Where a guest range is for the GPU.
struct Resolution {
    enum class Kind : std::uint8_t {
        None,    ///< not GPU-visible game memory (no source holds its start)
        InPlace, ///< whole in one guest chunk, nothing of it in VRAM
        Mirror,  ///< whole in one mirror, every block of it valid there
        Mixed,   ///< in place and in VRAM, across mirrors or chunks
    };
    Kind kind = Kind::None;
    Span span; ///< InPlace, Mirror
};

/// The guest's translation of a virtual address of direct memory: its physical address and the
/// end of the mapping (one physically contiguous run) it lies in. False: not direct memory.
using GuestTranslate = bool (*)(std::uint64_t va, std::uint64_t* phys, std::uint64_t* end);

/// BB_ZERO_SCAN (diagnostics): notes guest addresses the GPU uses.
void NoteGpuTouch(std::uint64_t va, std::uint64_t size);

/// Lazy guest memory: makes [phys, phys + size) of direct memory a source (an import of the
/// game's memory where the GPU had none); true when a source now holds at least its start.
using GuestPopulate = bool (*)(std::uint64_t phys, std::uint64_t size);
/// Lazy guest memory: where the run of physical memory from `phys` the populate callback just
/// refused as never written (a hole of the game's memory) ends; 0 for none.
using GuestHoleEnd = std::uint64_t (*)(std::uint64_t phys);
/// Ranges below this (the paged buffer size) are given a source holding them whole.
inline constexpr std::uint64_t WholeLimit = std::uint64_t{64} << 20;

class GpuMemory {
public:
    static GpuMemory& Get();

    void SetTranslate(GuestTranslate translate);
    /// Lazy guest memory (GuestPopulate): sources are made on demand and may overlap.
    void SetPopulate(GuestPopulate populate);
    void SetHoleEnd(GuestHoleEnd hole_end);
    /// After a guest address failed to resolve: where the never written memory there ends (a
    /// paged binding skips it whole), or 0.
    std::uint64_t UnbackedEnd(std::uint64_t va) const;
    /// Blocks (the unit moved to VRAM) of 1 << shift bytes.
    void SetBlockShift(std::uint32_t shift);
    std::uint32_t BlockShift() const {
        return block_shift;
    }

    /// A chunk of direct memory [phys, phys + size) the GPU uses in place through `buffer`.
    /// Chunks stay for the whole run; with lazy guest memory they may overlap (the same pages
    /// imported again for a range across two).
    void AddGuestSource(std::uint64_t phys, std::uint64_t size, VkBuffer buffer,
                        VkDeviceAddress device_address, void* owner);

    /// The guest source `owner` made (AddGuestSource) is gone (a heap's piece given back): later
    /// lookups do not find it. Its MemorySource stays allocated (a reader may hold the old list).
    void RemoveGuestSource(void* owner);

    /// Diagnostics: the physical address a GPU address in a guest source holds, or ~0.
    std::uint64_t PhysOfDevice(std::uint64_t device_address) const;

    /// The guest source holding physical address `phys` that reaches the furthest, or null.
    /// With lazy guest memory a missing one is made (GuestPopulate) for `want` bytes from phys.
    const MemorySource* GuestSource(std::uint64_t phys, std::uint64_t want = 1) const;

    /// [va, va + size) whole in one guest source and physically contiguous: bound in place as
    /// one buffer range. Empty when part of it is not direct memory in a source, or it spans
    /// two sources or two mappings that are not contiguous in physical memory.
    std::optional<Span> ResolveInPlace(std::uint64_t va, std::uint64_t size) const;

    /// Lock-free: like ResolveInPlace, but never calls GuestPopulate and never takes write_mutex
    /// (a game thread asks while recording). False: no single guest source holds the range.
    [[nodiscard]] bool ResolveInPlaceNoPopulate(std::uint64_t va, std::uint64_t size,
                                                InPlaceBinding& out) noexcept;

    /// The longest start of [va, va + size) that ResolveInPlace would take (its span), or empty
    /// when even va is not in a source.
    std::optional<Span> ResolvePrefix(std::uint64_t va, std::uint64_t size) const;

    /// Lock-free check (no GuestPopulate side effect): every 64 KiB page-table block covering
    /// [va, va + size) translates to direct memory with an imported GPU GuestSource carrying a
    /// non-zero device address.
    bool IsRangeBackedForPageTable(std::uint64_t va, std::uint64_t size) const noexcept;

    /// Where [va, va + size) is: in place, in one mirror, or mixed (see Resolution).
    Resolution Resolve(std::uint64_t va, std::uint64_t size) const;

    // --- Mirrors (VRAM copies). The caller allocates and frees their buffers; the module keeps
    // which guest range each covers and which blocks hold current data. ---

    /// A mirror of guest addresses [start, start + size). Mirrors never overlap.
    void AddMirror(std::uint64_t start, std::uint64_t size, VkBuffer buffer,
                   VkDeviceAddress device_address, void* owner,
                   std::uint64_t ready_tick = 0);
    /// Updates `ready_tick` on an existing mirror starting at `start` when new blocks are copied in.
    void SetMirrorReadyTick(std::uint64_t start, std::uint64_t ready_tick);
    /// Clears `ready_tick` on mirrors whose populating tick is free and advances ValidVersion once.
    bool ClearSettledMirrorReadyTicks(bool (*is_tick_free)(void* ctx, std::uint64_t tick) noexcept,
                                      void* ctx) noexcept;
    /// Forgets the mirror starting at `start` (its blocks must be invalid or moved first).
    void RemoveMirror(std::uint64_t start);
    /// The mirror holding guest address va, or null (a copy: valid until the next change).
    std::optional<MemorySource> MirrorAt(std::uint64_t va) const;
    /// Single-lock lookup: resolves `[va, va + size)` to a single covering mirror whose spanned
    /// blocks are all valid, returning the mirror and `valid_version` captured under the same lock.
    bool ResolveValidMirror(std::uint64_t va, std::uint64_t size, MemorySource& out_mirror,
                            std::uint64_t& out_valid_version) const;
    /// Like ResolveValidMirror, but also uses a lock-free fast path when no blocks are valid and
    /// returns a proven-empty `[out_miss_start, out_miss_end)` range on miss (valid until
    /// `out_valid_version` changes) so callers can cache negative lookups over whole gaps/blocks.
    bool ResolveValidMirrorOrMissRange(std::uint64_t va, std::uint64_t size,
                                       MemorySource& out_mirror,
                                       std::uint64_t& out_valid_version,
                                       std::uint64_t& out_miss_start,
                                       std::uint64_t& out_miss_end) const;
    /// Mirrors overlapping [start, end), in address order.
    std::vector<MemorySource> MirrorsIn(std::uint64_t start, std::uint64_t end) const;

    /// Blocks [first, end) hold current data in their mirror (it must cover them) / no longer.
    void MarkValid(std::uint64_t first_block, std::uint64_t end_block);
    void MarkInvalid(std::uint64_t first_block, std::uint64_t end_block);
    bool AnyValid(std::uint64_t first_block, std::uint64_t end_block) const;
    bool AllValid(std::uint64_t first_block, std::uint64_t end_block) const;
    /// Valid runs within [first, end): f(run_first, run_end).
    template <typename F>
    void ForEachValid(std::uint64_t first_block, std::uint64_t end_block, F&& f) const {
        std::shared_lock lk{mirror_mutex};
        auto it = valid.upper_bound(first_block);
        if (it != valid.begin()) {
            --it;
        }
        for (; it != valid.end() && it->first < end_block; ++it) {
            const std::uint64_t a = std::max(it->first, first_block);
            const std::uint64_t b = std::min(it->second, end_block);
            if (a < b) {
                f(a, b);
            }
        }
    }
    /// Bytes of valid blocks (statistics).
    std::uint64_t ValidBytes() const;
    /// Changes with MarkValid and MarkInvalid, and with mirror handle changes when D1 may bind
    /// read-only mirrors. Callers memoize answers by this version without taking the lock.
    std::uint64_t ValidVersion() const {
        return valid_version.load(std::memory_order_acquire);
    }
    /// Changes whenever SetMirrorReadyTick raises a mirror's ready_tick without altering ValidVersion().
    std::uint64_t MirrorTickVersion() const {
        return mirror_tick_version.load(std::memory_order_acquire);
    }

    /// Changes whenever a guest source is added or removed: a cached {source, offset} answer
    /// (BbGnmConsts' 64-KiB chunk cache, LayerBind's memos) is stale from then on.
    std::uint64_t SourceVersion() const {
        return source_version.load(std::memory_order_acquire);
    }

    /// Calls f(Span) for each piece of [va, va + size): pieces in place carry their source,
    /// the rest a null source (not GPU-visible game memory). In address order.
    template <typename F>
    void ForEachInPlace(std::uint64_t va, std::uint64_t size, F&& f) const {
        const std::uint64_t end = va + size;
        for (std::uint64_t at = va; at < end;) {
            std::uint64_t phys = 0, map_end = 0;
            if (!translate || !translate(at, &phys, &map_end) || map_end <= at) {
                // Not direct memory: up to the next mapping we know of is unknown; one page.
                const std::uint64_t next = std::min(end, (at | 0xfff) + 1);
                f(Span{nullptr, 0, at, next - at});
                at = next;
                continue;
            }
            std::uint64_t piece = std::min(end, map_end) - at;
            const MemorySource* source = GuestSource(phys, piece);
            if (source) {
                piece = std::min(piece, source->base + source->size - phys);
            }
            if (source) {
                NoteGpuTouch(at, piece);
            }
            f(Span{source, source ? phys - source->base : 0, at, piece});
            at += piece;
        }
    }

private:
    bool AnyValidLocked(std::uint64_t first_block, std::uint64_t end_block) const;
    bool AllValidLocked(std::uint64_t first_block, std::uint64_t end_block) const;

    GuestTranslate translate = nullptr;
    GuestPopulate populate = nullptr;
    GuestHoleEnd hole_end = nullptr;
    /// The longest guest source (lookups walk back that far over overlapping ones).
    std::atomic<std::uint64_t> longest_source{0};
    const MemorySource* FindSource(std::uint64_t phys, std::uint64_t want) const;
    std::uint32_t block_shift = 16;
    std::mutex write_mutex;
    /// Sorted by base; replaced whole on each addition (readers take no lock; old lists stay
    /// allocated, a few hundred additions at most).
    std::atomic<const std::vector<MemorySource*>*> guest_sources{nullptr};
    std::atomic<std::uint64_t> source_version{0};

    mutable std::shared_mutex mirror_mutex;
    std::atomic<std::uint64_t> valid_version{0};
    std::atomic<std::uint64_t> mirror_tick_version{0};
    std::map<std::uint64_t, MemorySource> mirrors;   ///< by start (guest address)
    std::map<std::uint64_t, std::uint64_t> valid;    ///< valid block runs: first -> end
    std::uint64_t valid_blocks = 0;
    std::atomic<std::uint64_t> valid_blocks_atomic{0};
};

} // namespace BbLayer
