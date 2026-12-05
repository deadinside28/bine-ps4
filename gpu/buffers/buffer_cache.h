// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: the buffer cache: guest memory bound for the GPU. Ranges lie in sparse arenas
// (one per 4 GiB of the address space, blocks bound on demand: VRAM copies uploaded from the
// guest, or the game's own memory in place), in the layer's memory module (chunk buffers and VRAM
// mirrors), or are copied per draw into the stream buffer (small constants). See
// buffer_cache.cpp and layer/buffer_cache_layer.cpp.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>

#include "common/types.h"
#include "shim/bb_env.h"

namespace VideoCore {

class Buffer;

/// BB_LAYER_CHUNK_TABLE=1 (opt-in, default 0): lock-free L1-resident seqlock chunk table for
/// BufferCache::LayerInPlace and 64-KiB chunk fast-skip in BufferCache::NoteBindingWriteTick.
[[nodiscard]] inline bool LayerChunkTableEnabled() noexcept {
    return bb_env_cached_bool("BB_LAYER_CHUNK_TABLE", 0) != 0;
}

/// Compact global seqlock snapshot of guest direct-memory chunks: 16 x 32B = 512B (8 L1d cache
/// lines, 0 bytes in PT_TLS). Writers update under an odd/even sequence counter strictly before
/// retiring any chunk buffer to the scheduler's deferred deletion queue.
struct LayerChunkSnapshot {
    static constexpr size_t kNumEntries = 16;
    static constexpr u32 kMaxReadRetries = 4;

    struct ChunkEntry {
        u64 guest_va_begin = 0;
        u64 guest_va_end = 0;
        const Buffer* chunk_buf = nullptr;
        u64 base_offset = 0;
    };
    static_assert(sizeof(ChunkEntry) == 32, "ChunkEntry must be exactly 32 bytes");
    static_assert(sizeof(std::array<ChunkEntry, kNumEntries>) == 512,
                  "LayerChunkSnapshot entry table must be 512 bytes (wholly L1d-resident)");

    struct Stamps {
        u64 owner_id = 0;
        u64 unmaps_queued = 0;
        u64 ready_maps_queued = 0;
        u64 source_version = 0;
        constexpr bool operator==(const Stamps&) const noexcept = default;
    };

    alignas(64) std::array<ChunkEntry, kNumEntries> entries{};
    alignas(64) std::atomic<u64> seq{0}; // even = stable; odd = writer updating
    Stamps stamps{};
    u32 victim_clock = 0;
    alignas(64) mutable std::mutex write_mutex{};

    [[nodiscard]] u64 Sequence() const noexcept {
        return seq.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool TryLookup(VAddr address, u64 size,
                                 std::pair<const Buffer*, u64>& out) const noexcept {
        return TryLookupImpl(address, size, nullptr, out);
    }

    [[nodiscard]] bool TryLookup(VAddr address, u64 size, const Stamps& expected,
                                 std::pair<const Buffer*, u64>& out) const noexcept {
        return TryLookupImpl(address, size, &expected, out);
    }

    void OnMap(u64 va_begin, u64 va_end, const Buffer* chunk_buf, u64 base_offset,
               const Stamps* new_stamps = nullptr) noexcept {
        if (va_begin >= va_end || chunk_buf == nullptr) {
            return;
        }
        std::scoped_lock lk{write_mutex};
        const u64 odd = BeginWriteLocked();
        if (new_stamps != nullptr) {
            StoreStampsRelease(*new_stamps);
        }
        InsertOrMergeLocked(va_begin, va_end, chunk_buf, base_offset);
        EndWriteLocked(odd);
    }

    void OnWiden(u64 va_begin, u64 va_end, const Buffer* chunk_buf, u64 base_offset,
                 const Stamps* new_stamps = nullptr) noexcept {
        if (va_begin >= va_end || chunk_buf == nullptr) {
            return;
        }
        std::scoped_lock lk{write_mutex};
        const u64 odd = BeginWriteLocked();
        if (new_stamps != nullptr) {
            StoreStampsRelease(*new_stamps);
        }
        InsertOrMergeLocked(va_begin, va_end, chunk_buf, base_offset);
        EndWriteLocked(odd);
    }

    void OnUnmap(u64 va_begin, u64 va_end, const Stamps* new_stamps = nullptr) noexcept {
        if (va_begin >= va_end) {
            return;
        }
        std::scoped_lock lk{write_mutex};
        const u64 odd = BeginWriteLocked();
        if (new_stamps != nullptr) {
            StoreStampsRelease(*new_stamps);
        }
        CarveOutRangeLocked(va_begin, va_end);
        EndWriteLocked(odd);
    }

    void InvalidateBuffer(const Buffer* retired_buf) noexcept {
        if (retired_buf == nullptr) {
            return;
        }
        std::scoped_lock lk{write_mutex};
        const u64 odd = BeginWriteLocked();
        for (size_t i = 0; i < kNumEntries; ++i) {
            const ChunkEntry cur = LoadEntryRelaxed(entries[i]);
            if (cur.chunk_buf == retired_buf) {
                StoreEntryRelease(entries[i], ChunkEntry{});
            }
        }
        EndWriteLocked(odd);
    }

    void SyncStampsOrClear(const Stamps& live_stamps) noexcept {
        const u64 cur_seq = seq.load(std::memory_order_acquire);
        if (cur_seq != 0 && (cur_seq & 1ull) == 0 && LoadStampsAcquire() == live_stamps) {
            return;
        }
        std::scoped_lock lk{write_mutex};
        if (seq.load(std::memory_order_relaxed) != 0 && LoadStampsRelaxed() == live_stamps) {
            return;
        }
        const u64 odd = BeginWriteLocked();
        for (size_t i = 0; i < kNumEntries; ++i) {
            StoreEntryRelease(entries[i], ChunkEntry{});
        }
        StoreStampsRelease(live_stamps);
        victim_clock = 0;
        EndWriteLocked(odd);
    }

    void Clear() noexcept {
        std::scoped_lock lk{write_mutex};
        const u64 odd = BeginWriteLocked();
        for (size_t i = 0; i < kNumEntries; ++i) {
            StoreEntryRelease(entries[i], ChunkEntry{});
        }
        StoreStampsRelease(Stamps{});
        victim_clock = 0;
        EndWriteLocked(odd);
    }

private:
    static void CpuRelax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }

    [[nodiscard]] u64 BeginWriteLocked() noexcept {
        return seq.fetch_add(1ull, std::memory_order_acq_rel) + 1ull;
    }

    void EndWriteLocked(u64 odd) noexcept {
        seq.store(odd + 1ull, std::memory_order_release);
    }

    static void StoreEntryRelease(ChunkEntry& dst, const ChunkEntry& val) noexcept {
        __atomic_store_n(&dst.guest_va_begin, val.guest_va_begin, __ATOMIC_RELEASE);
        __atomic_store_n(&dst.guest_va_end, val.guest_va_end, __ATOMIC_RELEASE);
        __atomic_store_n(&dst.chunk_buf, val.chunk_buf, __ATOMIC_RELEASE);
        __atomic_store_n(&dst.base_offset, val.base_offset, __ATOMIC_RELEASE);
    }

    [[nodiscard]] static ChunkEntry LoadEntryRelaxed(const ChunkEntry& src) noexcept {
        return ChunkEntry{
            .guest_va_begin = __atomic_load_n(&src.guest_va_begin, __ATOMIC_RELAXED),
            .guest_va_end = __atomic_load_n(&src.guest_va_end, __ATOMIC_RELAXED),
            .chunk_buf = __atomic_load_n(&src.chunk_buf, __ATOMIC_RELAXED),
            .base_offset = __atomic_load_n(&src.base_offset, __ATOMIC_RELAXED),
        };
    }

    void StoreStampsRelease(const Stamps& val) noexcept {
        __atomic_store_n(&stamps.owner_id, val.owner_id, __ATOMIC_RELEASE);
        __atomic_store_n(&stamps.unmaps_queued, val.unmaps_queued, __ATOMIC_RELEASE);
        __atomic_store_n(&stamps.ready_maps_queued, val.ready_maps_queued, __ATOMIC_RELEASE);
        __atomic_store_n(&stamps.source_version, val.source_version, __ATOMIC_RELEASE);
    }

    [[nodiscard]] Stamps LoadStampsAcquire() const noexcept {
        return Stamps{
            .owner_id = __atomic_load_n(&stamps.owner_id, __ATOMIC_ACQUIRE),
            .unmaps_queued = __atomic_load_n(&stamps.unmaps_queued, __ATOMIC_ACQUIRE),
            .ready_maps_queued = __atomic_load_n(&stamps.ready_maps_queued, __ATOMIC_ACQUIRE),
            .source_version = __atomic_load_n(&stamps.source_version, __ATOMIC_ACQUIRE),
        };
    }

    [[nodiscard]] Stamps LoadStampsRelaxed() const noexcept {
        return Stamps{
            .owner_id = __atomic_load_n(&stamps.owner_id, __ATOMIC_RELAXED),
            .unmaps_queued = __atomic_load_n(&stamps.unmaps_queued, __ATOMIC_RELAXED),
            .ready_maps_queued = __atomic_load_n(&stamps.ready_maps_queued, __ATOMIC_RELAXED),
            .source_version = __atomic_load_n(&stamps.source_version, __ATOMIC_RELAXED),
        };
    }

    void CarveOutRangeLocked(u64 cut_begin, u64 cut_end) noexcept {
        for (size_t i = 0; i < kNumEntries; ++i) {
            const ChunkEntry cur = LoadEntryRelaxed(entries[i]);
            if (cur.chunk_buf == nullptr || cur.guest_va_begin >= cur.guest_va_end) {
                continue;
            }
            if (cut_end <= cur.guest_va_begin || cut_begin >= cur.guest_va_end) {
                continue;
            }
            if (cut_begin <= cur.guest_va_begin && cur.guest_va_end <= cut_end) {
                StoreEntryRelease(entries[i], ChunkEntry{});
            } else if (cut_begin <= cur.guest_va_begin && cut_end < cur.guest_va_end) {
                const u64 delta = cut_end - cur.guest_va_begin;
                StoreEntryRelease(entries[i], ChunkEntry{
                                                  .guest_va_begin = cut_end,
                                                  .guest_va_end = cur.guest_va_end,
                                                  .chunk_buf = cur.chunk_buf,
                                                  .base_offset = cur.base_offset + delta,
                                              });
            } else if (cur.guest_va_begin < cut_begin && cur.guest_va_end <= cut_end) {
                StoreEntryRelease(entries[i], ChunkEntry{
                                                  .guest_va_begin = cur.guest_va_begin,
                                                  .guest_va_end = cut_begin,
                                                  .chunk_buf = cur.chunk_buf,
                                                  .base_offset = cur.base_offset,
                                              });
            } else {
                // Unmap splits an interior window: keep prefix in `i` and place suffix in a free slot.
                StoreEntryRelease(entries[i], ChunkEntry{
                                                  .guest_va_begin = cur.guest_va_begin,
                                                  .guest_va_end = cut_begin,
                                                  .chunk_buf = cur.chunk_buf,
                                                  .base_offset = cur.base_offset,
                                              });
                const u64 right_off = cur.base_offset + (cut_end - cur.guest_va_begin);
                for (size_t j = 0; j < kNumEntries; ++j) {
                    const ChunkEntry slot_j = LoadEntryRelaxed(entries[j]);
                    if (slot_j.chunk_buf == nullptr || slot_j.guest_va_begin >= slot_j.guest_va_end) {
                        StoreEntryRelease(entries[j], ChunkEntry{
                                                          .guest_va_begin = cut_end,
                                                          .guest_va_end = cur.guest_va_end,
                                                          .chunk_buf = cur.chunk_buf,
                                                          .base_offset = right_off,
                                                      });
                        break;
                    }
                }
            }
        }
    }

    void InsertOrMergeLocked(u64 va_begin, u64 va_end, const Buffer* buf, u64 base_off) noexcept {
        u64 merged_begin = va_begin;
        u64 merged_end = va_end;
        u64 merged_base = base_off;
        for (size_t i = 0; i < kNumEntries; ++i) {
            const ChunkEntry cur = LoadEntryRelaxed(entries[i]);
            if (cur.chunk_buf != buf || cur.guest_va_begin >= cur.guest_va_end) {
                continue;
            }
            if (cur.guest_va_end < merged_begin || merged_end < cur.guest_va_begin) {
                continue;
            }
            const bool linear_ok =
                (merged_begin >= cur.guest_va_begin)
                    ? (cur.base_offset + (merged_begin - cur.guest_va_begin) == merged_base)
                    : (merged_base + (cur.guest_va_begin - merged_begin) == cur.base_offset);
            if (linear_ok) {
                if (cur.guest_va_begin < merged_begin) {
                    merged_base = cur.base_offset;
                    merged_begin = cur.guest_va_begin;
                }
                merged_end = std::max(merged_end, cur.guest_va_end);
            }
        }
        CarveOutRangeLocked(merged_begin, merged_end);
        size_t dst_idx = kNumEntries;
        for (size_t i = 0; i < kNumEntries; ++i) {
            const ChunkEntry cur = LoadEntryRelaxed(entries[i]);
            if (cur.chunk_buf == nullptr || cur.guest_va_begin >= cur.guest_va_end) {
                dst_idx = i;
                break;
            }
        }
        if (dst_idx == kNumEntries) {
            dst_idx = static_cast<size_t>(victim_clock++ & (kNumEntries - 1u));
        }
        StoreEntryRelease(entries[dst_idx], ChunkEntry{
                                                .guest_va_begin = merged_begin,
                                                .guest_va_end = merged_end,
                                                .chunk_buf = buf,
                                                .base_offset = merged_base,
                                            });
    }

    [[nodiscard]] bool TryLookupImpl(VAddr address, u64 size, const Stamps* expected,
                                     std::pair<const Buffer*, u64>& out) const noexcept {
        if (size == 0 || address > ~u64{0} - size) {
            return false;
        }
        const u64 req_end = address + size;
        for (u32 retry = 0; retry < kMaxReadRetries; ++retry) {
            const u64 s1 = seq.load(std::memory_order_acquire);
            if ((s1 & 1ull) != 0ull) {
                CpuRelax();
                continue;
            }
            if (s1 == 0ull) {
                return false;
            }
            if (expected != nullptr) {
                const Stamps cur_stamps = LoadStampsAcquire();
                if (cur_stamps != *expected) {
                    if (seq.load(std::memory_order_acquire) == s1) {
                        return false;
                    }
                    CpuRelax();
                    continue;
                }
            }
            bool need_retry = false;
            for (size_t i = 0; i < kNumEntries; ++i) {
                const u64 b = __atomic_load_n(&entries[i].guest_va_begin, __ATOMIC_ACQUIRE);
                const u64 e = __atomic_load_n(&entries[i].guest_va_end, __ATOMIC_ACQUIRE);
                if (b < e && address >= b && req_end <= e) {
                    const Buffer* const buf =
                        __atomic_load_n(&entries[i].chunk_buf, __ATOMIC_ACQUIRE);
                    const u64 base = __atomic_load_n(&entries[i].base_offset, __ATOMIC_ACQUIRE);
                    const u64 s2 = seq.load(std::memory_order_acquire);
                    if (s1 != s2) {
                        need_retry = true;
                        break;
                    }
                    if (buf != nullptr) {
                        out = {buf, base + (address - b)};
                        return true;
                    }
                }
            }
            if (!need_retry && seq.load(std::memory_order_acquire) == s1) {
                return false;
            }
            CpuRelax();
        }
        return false;
    }
};

inline LayerChunkSnapshot& GlobalLayerChunkSnapshot() noexcept {
    static LayerChunkSnapshot snapshot{};
    return snapshot;
}

/// Fast-skip helper for BufferCache::NoteBindingWriteTick: returns true when `[address, address + size)`
/// lies wholly within the same 64-KiB fine page already noted for `scheduler_tick` (2 scalar fields
/// on BufferCache, 0 bytes in PT_TLS).
[[nodiscard]] inline bool TrySkipBindingWriteChunk(VAddr address, u64 size, u64 scheduler_tick,
                                                   u64& io_last_chunk,
                                                   u64& io_last_tick) noexcept {
    static constexpr u64 kFineChunkShift = 16; // 64 KiB (GpuWriteTicks::FineShift)
    static constexpr u64 kAddressBits = 40;    // GpuWriteTicks::AddressBits
    if (size == 0) {
        return true;
    }
    if (address > ~u64{0} - size) {
        return false;
    }
    const u64 last_byte = address + size - 1u;
    if ((last_byte >> kAddressBits) != 0u) {
        return false;
    }
    const u64 c0 = address >> kFineChunkShift;
    const u64 c1 = last_byte >> kFineChunkShift;
    if (c0 != c1) {
        return false;
    }
    const u64 prev_chunk = __atomic_load_n(&io_last_chunk, __ATOMIC_RELAXED);
    const u64 prev_tick = __atomic_load_n(&io_last_tick, __ATOMIC_RELAXED);
    if (prev_chunk == c0 && prev_tick == scheduler_tick) {
        return true;
    }
    __atomic_store_n(&io_last_chunk, c0, __ATOMIC_RELAXED);
    __atomic_store_n(&io_last_tick, scheduler_tick, __ATOMIC_RELAXED);
    return false;
}

} // namespace VideoCore

#ifndef BINE_WAVE7B3_STANDALONE_TEST

namespace BbCp {
class CommandProcessor;
}
namespace BbMem {
class PageWatch;
class DirtyTracker;
} // namespace BbMem

#include "bbport_copy.h"

#include <deque>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <source_location>
#include <unordered_map>
#include <boost/container/small_vector.hpp>

#include "common/interval_set.h"
#include "buffers/bind_memo.h"
#include "buffers/buffer.h"
#include "buffers/fault_buffer.h"
#include "buffers/range_set.h"
#include "textures/types.h"
#include "vulkan/timeline.h"


namespace Core {
class MemoryManager;
}

namespace BbLayer {
struct MemorySource;
}

namespace Vulkan {
class GraphicsPipeline;
class Rasterizer;
struct SubmitInfo;
class Runtime;
class StagingBufferPool;
} // namespace Vulkan

namespace VideoCore {

class TextureCache;



/// bbport: an IntervalList whose every change advances `generation`: lookups of the buffer
/// cache's residency remember their answers for as long as nothing changed (ResidencyMemo).
/// Device-class default switch: enabled on discrete GPUs and disabled on integrated UMA GPUs
/// unless explicitly overridden in the environment (`=0`/`off`/`false` vs `=1`/`on`/`true`).
[[nodiscard]] inline bool DeviceClassEnvOn(const char* bine_name, bool bine_integrated) noexcept {
    const char* v = bb_env(bine_name);
    if (v == nullptr || v[0] == '\0') {
        return !bine_integrated;
    }
    return !bb_env_off(bine_name);
}

template <class IV = Interval>
class TrackedIntervalList : public IntervalList<IV> {
public:
    void Add(IV bine_value) {
        ++generation;
        IntervalList<IV>::Add(bine_value);
    }
    void Subtract(u64 bine_start, u64 bine_end) {
        ++generation;
        IntervalList<IV>::Subtract(bine_start, bine_end);
    }
    void Clear() {
        ++generation;
        IntervalList<IV>::Clear();
    }
    static inline u64 generation = 1;
};

class BufferCache final {
    static constexpr u64 MIN_BLOCK_SIZE = u64{16} << 10;
    static constexpr u64 ADDRESS_SPACE_BITS = 40;
    static constexpr u64 ARENA_PAGE_BITS = 32;
    static constexpr u64 NUM_ARENA_PAGES = u64{1} << (ADDRESS_SPACE_BITS - ARENA_PAGE_BITS);
    static constexpr u64 ARENA_PAGE_SIZE = u64{1} << ARENA_PAGE_BITS;

public:
    /// Read-only bindings up to this size are copied into a stream buffer (bbport: public for
    /// the draw pipeline's constant ring).
    static constexpr u64 STREAM_THRESHOLD = 16_KB;

    explicit BufferCache(const Vulkan::Instance& bine_instance, Vulkan::Scheduler& bine_scheduler,
                         Vulkan::Runtime& bine_runtime, BbCp::CommandProcessor* bine_liverpool,
                         TextureCache& bine_textureCache, BbMem::PageWatch& bine_tracker);
    ~BufferCache();

    /// Returns a pointer to GDS device local buffer.
    [[nodiscard]] const Buffer* GetGdsBuffer() const noexcept {
        return &gds_buffer;
    }

    /// Retrieves the stream buffer.
    StreamBuffer& GetStreamBuffer() noexcept { return stream_buffer; }

    /// Retrieves the fault buffer.
    [[nodiscard]] Buffer* GetFaultBuffer() noexcept { return fault_manager->GetFaultBuffer(); }

    /// Retrieves the device local DBA page table buffer.
    /// The mirrors' share of the driver's VRAM budget the texture collector's mark does not take
    /// (the collector lowers its marks while they hold less).
    static u64 LayerMirrorFloor(u64 bine_budget);
    /// At most this much of the floor is kept free for the mirrors (LayerMirrorFloor).
    static u64 LayerMirrorHeadroom(u64 bine_budget);
    [[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return bda_pagetable_buffer.get(); }

    /// Returns minimum granularity of a sparse memory bind.
    u32 GetSparsePageShift() const noexcept { return block_shift; }

    /// Invalidates any buffer in the logical page range.
    void InvalidateMemory(VAddr bine_deviceAddr, u64 bine_size, bool bine_assumeLocks = false);

    /// bbport: a guest write fault at `device_addr` was handled; unprotect its neighbourhood.
    void ExtendWriteFault(VAddr bine_deviceAddr, u64 bine_guestRip = 0);

    /// Flushes any GPU modified buffer in the logical page range back to CPU memory.
    void ReadMemory(VAddr bine_deviceAddr, u64 bine_size, bool bine_isWrite = false, bool bine_assumeLocks = false);

    /// BB_LAYER_PROBE (diagnostics): a CPU access to a probed page, counted; the trap goes.
    bool LayerProbeHit(VAddr bine_address, u64 bine_rip, bool bine_write, bool bine_gpuThread);
    /// Who hit a read trap: a guest (or runtime) thread, the GPU command thread (stage A, the
    /// draw pipe drained) or the draw recording thread (stage B: it may not record or flush).
    enum class TrapCaller { Guest, CommandThread, RecordingThread };
    /// bbport BB_LAYER_READ_TRAPS: a CPU access hit a page whose newest data the GPU wrote into a
    /// VRAM copy only: the block's GPU data is copied back into the game's memory first (a guest's
    /// access on the GPU command thread). False: not such a page.
    bool LayerReadTrapHit(VAddr bine_address, TrapCaller bine_caller);

    /// bbport: a new draw or dispatch is being recorded: the per-binding housekeeping of
    /// EnsureResident (unmaps, demotions, assets, late writes) runs once for it, not per binding.
    void NewPacket() {
        const auto pool_lock = PoolLock();
        ++packet_epoch;
    }
    /// bbport: GPU writes of the bindings resolved now stay in the game's memory (no VRAM copy).
    /// Per thread: set around one thread's bindings (pass workers resolve bindings at once).
    inline static thread_local bool force_writes_in_place = false;
    /// BB_SUBM_CONSTS=1: the binding resolved now is a small read-only constant stage A already
    /// checked (not GPU-written, not mirrored) and noted as read: it is looked up where the game's
    /// memory is (LayerInPlace), without the bind memo whose key (a sliding ring address) misses.
    /// Per thread: ObtainBuffer runs on other threads too (command, textures, guest faults), and
    /// their bindings must not take this path.
    inline static thread_local bool in_place_direct = false;
    /// bbport: with force_writes_in_place, the bytes the bindings now resolved really write (the copy
    /// shader's control list, CopyShaderDestinations: address, size); null: all of each binding.
    inline static thread_local const std::vector<std::pair<unsigned long long, unsigned long long>>*
        precise_writes = nullptr;
    /// The game's copy shader (its control list, CopyShaderRanges): for a paged binding at one of
    /// these bases only the blocks of its ranges get page table entries (and imports), not the
    /// GiB it binds. Set around its binding, like precise_writes.
    struct PagedRanges {
        u64 base = 0;
        const std::vector<std::pair<unsigned long long, unsigned long long>>* ranges = nullptr;
    };
    static thread_local std::array<PagedRanges, 2> paged_ranges; // buffer_cache.cpp

    /// Finds a buffer for the specified region.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBuffer(VAddr bine_deviceAddr, u32 bine_size,
                                                             bool bine_isWritten,
                                                             bool bine_isTexelBuffer = false) {
        // BB_PASS_POOL=worker: pass workers and the sequencer find buffers at once, and the
        // layer's range sets and maps are not thread-safe (a double free in RangeSet::Add):
        // one lock, the texture cache's, which the two caches already take in nested calls.
        std::unique_lock<std::recursive_mutex> bine_lk{PoolMutex(), std::defer_lock};
        if (PoolConcurrent()) {
            bine_lk.lock();
        }
        const auto bine_result = ObtainBufferImpl(bine_deviceAddr, bine_size, bine_isWritten, bine_isTexelBuffer);
        NoteBoundBufferRead(bine_result.first, bine_deviceAddr, bine_size);
        return bine_result;
    }
    /// Whether pass workers may run (BB_PASS_POOL=worker), and the lock they share.
    static bool PoolConcurrent();
    std::recursive_mutex& PoolMutex() const;
    /// The pool's cache lock for one call into this cache from any thread (BB_PASS_POOL=worker):
    /// the pass workers and the sequencer use it at once (BB_PASS_POOL_LOCK=calls). The texture
    /// cache's, so the two caches never take two locks in either order.
    /// On stage B threads only (the sequencer, pass workers): stage A, guest faults and copy threads
    /// keep this cache's own locking as before (a fault handler holds the tracker's region locks).
    [[nodiscard]] std::unique_lock<std::recursive_mutex> PoolLock() const;
    /// Replays ObtainBuffer's in-place read note when a caller reuses a memoized buffer binding.
    void NoteBoundBufferRead(const Buffer* bine_buffer, VAddr bine_deviceAddr, u32 bine_size) const {
        if (in_place_read_hook && bine_buffer != &stream_buffer) {
            // The hook's table has one writer at a time (stage B): workers take turns.
            const auto pool_lock = PoolLock();
            in_place_read_hook(in_place_read_context, bine_deviceAddr, bine_size);
        }
    }
    /// Runs per-packet residency housekeeping and layer trap handling before checking an external
    /// binding memo (v2 buffer memo / V2SetSkip), matching ObtainBufferImpl's own entry order.
    void PrepareBindingLookups() {
        const auto pool_lock = PoolLock();
        if (maintained_epoch != packet_epoch) {
            SyncLayerChunkSnapshotBeforeMaintain();
            Maintain();
        }
        if (LayerActive()) {
            LayerProcessTraps();
        }
    }
    /// BB_VK_GAME_SECONDARIES: whether PrepareBindingLookups would do housekeeping now (the
    /// packet's residency work, or the layer's queued traps, CPU writes, uploads, unmaps and
    /// page-table rebuilds). A secondary capture cannot hold the copies and barriers that work
    /// records, and running it there would consume the queues its inline replay still needs: the
    /// capture refuses instead, before any of it. Takes the pool's cache lock itself: the epochs
    /// and the layer's flags are written under it by the packet and trap paths.
    [[nodiscard]] bool HasPendingMaintenanceForSecondary() const;
    /// BB_VK_GAME_SECONDARIES: where a capture may bind [address, address + size) read-only,
    /// resolved without housekeeping, promotion, demotion, upload, verify or copy — none of
    /// which a RENDER_PASS_CONTINUE secondary can carry, and all of which move host state the
    /// inline replay of a refused pass needs. Empty when no such answer is safe: pending
    /// maintenance, an unknown or mixed range, a volatile or CPU-written mirror, a GPU-modified
    /// page, or the verify mode. Never memoized: the caller must not write its bind memo.
    [[nodiscard]] std::optional<std::pair<const Buffer*, u64>> TryObtainReadOnly(VAddr bine_address,
                                                                                u32 bine_size);
    /// Whether an ObtainBuffer answer for a clean read (!is_written && !is_texel_buffer) may be
    /// memoized across draws while tick, coarse_second, BindingGeneration(), !IsRegionGpuModified
    /// and ChunkEpoch::StampHolds hold.
    [[nodiscard]] bool IsReadBindingReusable(const Buffer* bine_buffer, VAddr bine_address, u64 bine_size) const;
    /// Called for every binding the GPU will read where it is (not a stream copy): the rasterizer
    /// notes them so that a constant RAM dump over them waits for the GPU, and only those.
    void (*in_place_read_hook)(void*, VAddr, u64) = nullptr;
    void* in_place_read_context = nullptr;
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBufferImpl(VAddr bine_deviceAddr, u32 bine_size,
                                                                 bool bine_isWritten,
                                                                 bool bine_isTexelBuffer);

    /// Attempts to obtain a buffer without modifying the cache contents.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBufferForImage(VAddr bine_deviceAddr, u32 bine_size);

    /// bbport: where a command processor write (WRITE_DATA) the GPU performs in
    /// stream order lands: the arena over the game's memory, if the range is bound there in place.
    /// Not counted as a GPU write of the block (those move blocks to VRAM): it is CPU data, as a PC
    /// game's constant updates. The range counts as GPU-modified until the GPU has done it, so no
    /// copy of it is taken before (IsRegionGpuModified).
    [[nodiscard]] std::optional<std::pair<const Buffer*, u64>> CommandWriteTarget(VAddr bine_deviceAddr,
                                                                                u32 bine_size);
    /// bbport BB_LAYER_MEMORY: the mirror holding all of a command write's range, written along
    /// with the game's memory (the range keeps its VRAM copy); empty: none, it goes in place.
    [[nodiscard]] std::optional<std::pair<const Buffer*, u64>> CommandWriteMirror(VAddr bine_deviceAddr,
                                                                                u32 bine_size);

    /// Return true when a region is modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(VAddr bine_addr, size_t bine_size);

    /// Return true when a region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr bine_addr, size_t bine_size);
    /// True when [addr, addr + size) has GPU-written data that may not be present in guest RAM
    /// (un-copied VRAM mirror writes in gpu_modified_ranges, page-tracked GPU writes, or in-flight
    /// GPU/command writes). Safe for the CP thread to guard in-place index reads against GPU writes.
    [[nodiscard]] bool HasGpuWrittenInRange(VAddr bine_addr, size_t bine_size);
    /// True only when [addr, addr + size) has GPU-written data in a VRAM mirror/copy that may
    /// not be present in the in-place backing buffer (ignores in-place GPU writes).
    [[nodiscard]] bool HasMirrorGpuModifiedInRange(VAddr bine_addr, size_t bine_size);
    /// Diagnostics (BB_TRACE_CB): which check of IsRegionGpuModified holds: 1 the page tracker,
    /// 2 bytes the GPU wrote into a VRAM copy, 3 a GPU write not done yet, 0 none.
    [[nodiscard]] u32 GpuModifiedWhy(VAddr bine_addr, size_t bine_size);

    /// Processes the fault buffer.
    void ProcessFaultBuffer();

    /// Synchronizes all buffers needed for DMA.
    void SynchronizeDmaBuffers();

    /// bbport (BB_GPU_WRITE_TWINS): forgets the twins of unmapped guest memory.
    void DropTwins(VAddr bine_addr, u64 bine_size);

    /// Commits pending sparse buffer memory binds. Must be called before every scheduler submit.
    void SubmitPendingArenaBinds(Vulkan::SubmitInfo& bine_info);
    /// bbport (GPU watchdog): prints how far the GPU got with the arena binds (vkQueueBindSparse).
    void ReportArenaBinds();

    /// bbport: the game unmapped [addr, addr + size) (a guest thread): arena
    /// blocks bound to its memory there are unbound before the next binding (GPU side).
    void UnmapInPlace(VAddr bine_addr, u64 bine_size);
    /// A game allocation [addr, addr + size) the game's profile knows (a heap block): VRAM copies
    /// of data in it stay within it (one mirror per such domain, no merge across its edges).
    void LayerDomainAdd(VAddr bine_addr, u64 bine_size);
    /// The game freed it: its domain goes, and its whole blocks' VRAM copies with it (queued as an
    /// unmap; the blocks it shares with neighbours stay).
    void LayerDomainDead(VAddr bine_addr, u64 bine_size);
    /// bbport: drops the images of ranges LayerDomainDead queued. Not under the texture cache's
    /// mutex (Rasterizer::OnSubmit; Maintain runs inside texture lookups).
    /// `started_stamp`: the highest submission stage A had started when this was queued; a range
    /// freed before it (an image there may be the new allocation's already) counts as late.
    void ProcessDeadImages(u64 bine_startedStamp);
    [[nodiscard]] bool DeadImagesPending() const noexcept {
        return dead_images_pending.load(std::memory_order_acquire);
    }
    /// Whether the range is bound to the game's own memory (no uploads, tracking or readbacks).
    [[nodiscard]] bool IsInPlace(VAddr bine_addr, u64 bine_size) const;
    /// Changes whenever the residency or layer mapping behind a bound range changes. A memo of
    /// what ObtainBuffer returned for a read-only range stays valid while this and
    /// BbMem::cpu_change_epoch hold (the same pair the layer's binding memo uses).
    [[nodiscard]] u64 BindingGeneration() const noexcept {
        return ResidencyGeneration() + layer_generation.load(std::memory_order_acquire);
    }
    /// bbport: [addr, addr + size) gets data through a path
    /// the GPU side hears of (file reads, the game's resource loaders, DMA): its blocks may then
    /// keep a VRAM copy (any thread).
    void NoteAssetWrite(VAddr bine_addr, u64 bine_size);
    /// bbport: the game's GPU memory allocator handed out [addr, addr + size) again (any thread): its
    /// blocks lose the asset mark and are bound in place, since what writes them next may be code
    /// the GPU side does not hear of.
    void NoteFreshRange(VAddr bine_addr, u64 bine_size);
    /// bbport, without write tracking: the command processor wrote `data` at addr in decode order.
    /// Where the GPU's data there lives in VRAM (GPU-modified, not in place) the same bytes are
    /// written into it in stream order and true is returned; else the caller invalidates.
    bool UpdateGpuWritten(VAddr bine_addr, std::span<const u8> bine_data);
    /// Returns true if UpdateGpuWritten would record a GPU buffer update for [addr, addr + size).
    [[nodiscard]] bool WouldUpdateGpuWritten(VAddr bine_addr, u64 bine_size);
    /// bbport: copies of [addr, addr + size) in VRAM (ShadowCopy) are stale from here on in stream
    /// order: the GPU or the command processor wrote there (GPU side thread).
    void DropShadows(VAddr bine_addr, u64 bine_size,
                     std::source_location bine_caller = std::source_location::current());
    /// bbport BB_LAYER_MEMORY (GPU side thread, right after a dispatch, outside any render pass):
    /// the small ranges it wrote in the game's memory are copied by the GPU into VRAM, and later
    /// small read-only bindings of them in this submission read that copy instead of the game's
    /// memory over PCIe (constants the game's copy shader writes: every wave of a G-buffer pass
    /// read them across the bus, the GPU busy at low power). One copy after the writer, no render
    /// pass cut. Off by default (no gain measured on AMD); BB_WRITE_SHADOWS=1 or experiment bit
    /// 512: on.
    void ShadowGpuWrites(std::span<const std::pair<unsigned long long, unsigned long long>> bine_ranges);
    /// A GPU write of unknown range (a paged binding): every ShadowGpuWrites copy may be stale.
    void DropWriteShadows();
    /// bbport, without write tracking (any thread): the command processor wrote these bytes into the
    /// game's memory outside the command stream (labels, timestamps, occlusion results; through
    /// the backing mapping, which nothing sees). Where VRAM holds a copy of them it gets them too, at
    /// the next binding.
    void NoteLateCommandWrite(VAddr bine_addr, const void* bine_data, u64 bine_size);
    /// bbport, without write tracking (any thread): the CPU wrote [addr, addr + size) next to data
    /// the GPU keeps in VRAM. Exactly those bytes are copied into VRAM from the game's memory at the
    /// next binding: no readback of the GPU's data, nothing uploaded over it.
    void NotePreciseUpload(VAddr bine_addr, u64 bine_size);
    /// bbport: the CPU wrote [addr, addr + size) where the GPU side asked to hear of it (no write
    /// tracking): counted per block like a write fault, for moving per-frame data in place.
    void NoteCpuWriteRange(VAddr bine_addr, u64 bine_size);
    /// BB_CHUNK_TEXTURES: texture data read by the GPU straight from the guest memory chunk it is
    /// in (no CPU copy, no VRAM buffer copy), when the range is contiguous there. Also the target
    /// of labels the GPU writes (Rasterizer::WriteLabelOnGpu). GPU side threads.
    std::optional<std::pair<const Buffer*, u64>> GuestChunkSource(VAddr bine_address, u64 bine_size);
    /// bbport BB_GNM_DIRECT_CONSTS: the buffer the game's memory is bound through for a layer
    /// guest source (the chunk's wrapper), without an ObtainBuffer lookup; null for a source
    /// that is not a guest chunk.
    const Buffer* GuestSourceBuffer(const BbLayer::MemorySource* bine_source);
    /// bbport BB_GNM_DIRECT_CONSTS: the parts of BindingGeneration a cached 64-KiB chunk answer
    /// must be invalidated by: a queued unmap, a changed layer mapping, a new/removed source.
    [[nodiscard]] u64 UnmapsQueued() const noexcept {
        return unmaps_queued.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 ReadyMapsQueued() const noexcept {
        return ready_maps_queued.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 LayerGeneration() const noexcept {
        return layer_generation.load(std::memory_order_acquire);
    }
    /// bbport BB_LAYER_MEMORY: whether the layer's memory module binds the game's memory.
    static bool LayerActive();
    /// bbport BB_LAYER_MEMORY: [addr, addr + size) touches a block with a VRAM copy (it may hold the
    /// GPU's newest data): bound through the module, never copied from the game's memory.
    [[nodiscard]] static bool LayerMirrored(VAddr bine_addr, u64 bine_size);
    /// Paged bindings in use (BB_LAYER_PAGED=0: off); GPU-written data in VRAM (BB_LAYER_GPU_WRITES).
    static bool LayerPagedActive();
    /// BB_LAYER_GPU_WRITES: where GPU writes may land in VRAM copies: 0 nowhere (in place), 1 (the
    /// default) in blocks the CPU has not written since they were handed out (layer_cpu_blocks:
    /// render targets and other GPU-only data), 2 anywhere.
    static int LayerGpuWritesMode();
    bool LayerGpuWriteToVram(VAddr bine_address, u64 bine_size);
    /// A paged binding (Shader::IsPagedBuffer): the record its shader reads ({address, size,
    /// trash address}, see EmitContext::PagedPointer), with page table entries for the range.
    std::pair<const Buffer*, u64> LayerPagedRecord(VAddr bine_address, u64 bine_size, bool bine_isWritten);
    /// The CPU wrote [address, address + size): VRAM copies there are refreshed before paged
    /// bindings read them.
    void LayerNoteCpuWrite(VAddr bine_address, u64 bine_size);
    void LayerNoteReadyMap(VAddr bine_address, u64 bine_size);
    bool LayerPrepareReadyPageTable(bool* out_updated = nullptr);
    [[nodiscard]] bool LayerHasReadyPageTablePending() const noexcept;
    void LayerZeroEntries(u64 bine_first, u64 bine_end);
    [[nodiscard]] Buffer* GetOrCreateReadyZeroBuffer();
    /// bbport BB_LAYER_MEMORY: [address, address + size) in place as a range of its chunk's buffer,
    /// when the layer's memory module finds it whole in one chunk.
    /// clamp_huge: a binding of 64 MiB or more that runs on past its chunk is cut at the end of
    /// the part in place (the descriptor range is clamped to the buffer).
    std::optional<std::pair<const Buffer*, u64>> LayerInPlace(VAddr bine_address, u64 bine_size,
                                                              bool bine_clampHuge = false);
    /// The image at device_addr, if any, tiled into `buffer` at `offset` (where the range is).
    /// `vram_copy`: where the shader may read the whole range instead, when the image was tiled
    /// in VRAM on its way to host memory (BB_TILE_BIND_VRAM; else left alone).
    bool SynchronizeMemoryFromImage(const Buffer* bine_buffer, u64 bine_offset,
                                    VAddr bine_deviceAddr, u32 bine_size,
                                    std::pair<const Buffer*, u64>* bine_vramCopy = nullptr);
    /// Direct in-place writable V# bookkeeping for Stage B (drops shadows, marks dynamic/write-tick
    /// and suppresses stale VRAM promotion without going through ObtainBuffer).
    void NoteVsharpWritableDirect(VAddr bine_address, u64 bine_size);
    std::optional<std::pair<const Buffer*, u64>> LayerInPlaceUncached(VAddr bine_address, u64 bine_size,
                                                                      bool bine_clampHuge);
    /// BB_TRACE_SHADER: what a binding got: the game's memory (a chunk buffer), a copy in the
    /// stream buffer, or another buffer (VRAM mirrors, the arena).
    [[nodiscard]] const char* BoundPlace(const Buffer* bine_buffer) const {
        if (bine_buffer == &stream_buffer) {
            return "stream copy";
        }
        return bine_buffer != nullptr && bine_buffer->is_chunk_buffer ? "game memory"
                                                                       : "other (VRAM)";
    }
    /// Whether any part of the range is.
    [[nodiscard]] bool IsAnyInPlace(VAddr bine_addr, u64 bine_size) const {
        if (LayerActive() && bine_size != 0) {
            return !IsInVramLayer(bine_addr, bine_size); // bbport BB_LAYER_MEMORY: not all in one mirror
        }
        return bine_size != 0 &&
               in_place_blocks.Overlaps(bine_addr >> block_shift, ((bine_addr + bine_size - 1) >> block_shift) + 1);
    }
    /// bbport BB_LAYER_MEMORY: [addr, addr + size) whole in one VRAM mirror.
    [[nodiscard]] bool IsInVramLayer(VAddr bine_addr, u64 bine_size) const;
    /// Queues loaded, trap-armable blocks (and split valid mirrors) of a D1 read-only VB/IB range
    /// for promotion/coalescing on the submission thread (BB_DGPU_PROMOTE_VB_MIRRORS).
    void QueueD1ReadPromotion(VAddr bine_addr, u64 bine_size);
    /// Drains pending CPU write traps on the GPU thread before D1 span validation/execution.
    [[nodiscard]] bool LayerHasPendingTrapsForD1() const noexcept;
    void LayerProcessTrapsForD1();
    [[nodiscard]] bool IsSchedulerTickFree(u64 bine_tick) const noexcept;

private:
    struct ArenaBinds final {
        const Buffer* arena;
        boost::container::small_vector<vk::SparseMemoryBind, 32> binds;

        explicit ArenaBinds(const Buffer* bine_arena) : arena{bine_arena} {}
    };

    ArenaBinds* BindsForArena(const Buffer* bine_arena) {
        auto bine_it = std::ranges::find(pending_binds, bine_arena,
                                         [](const ArenaBinds& bine_binds) { return bine_binds.arena; });
        if (bine_it != pending_binds.end()) {
            return std::addressof(*bine_it);
        }
        return &pending_binds.emplace_back(bine_arena);
    }

    const Buffer* GetArena(u64 bine_firstBlock, u64 bine_lastBlock);

    /// `in_place`: bind what can be in place even when Garlic (texture data, read once into an
    /// image: a VRAM copy of it would only cost an upload).
    void EnsureResident(const Buffer* bine_arena, u64 bine_firstBlock, u64 bine_lastBlock,
                        bool bine_inPlace = false);
    /// Binds the blocks of [start, end) that are direct memory in a guest memory
    /// chunk to that memory; the others are added to `rest` (VRAM, as before).
    struct ResidentBind {
        u64 start, end; ///< blocks
        vk::DeviceMemory memory;
        u64 offset;
    };
    void BindInPlace(u64 bine_start, u64 bine_end, std::vector<ResidentBind>& bine_out, IntervalList<>& bine_rest,
                     bool bine_anyType = false);
    /// bbport: the housekeeping EnsureResident did before every binding (Process*), once a packet.
    void SyncLayerChunkSnapshotBeforeMaintain() noexcept;
    void Maintain();
    u64 packet_epoch = 1, maintained_epoch = 0;
    /// bbport: answers of EnsureResident ("all resident") and IsInPlace for block ranges, valid
    /// while resident_ranges and in_place_blocks keep their generation.
    struct ResidencyMemo {
        u64 first = ~0ull, last = 0, generation = 0;
        bool resident = false, in_place = false;
    };
    std::array<ResidencyMemo, 256> residency_memo{};
    static u64 ResidencyGeneration() noexcept {
        return TrackedIntervalList<Backing>::generation + TrackedIntervalList<>::generation;
    }
    void ProcessPendingUnmaps();
    /// bbport: a write fault (guest thread). Blocks the CPU keeps writing (faults in
    /// 3 frames of 60) move from VRAM to the game's memory in place: dynamic data, like an upload
    /// heap; static data stays in VRAM, like a default heap.
    void NoteCpuWrite(VAddr bine_address, u64 bine_guestRip);
    /// GPU side: moves the requested blocks once the submission that may still upload into their
    /// VRAM copy was submitted; the rebind waits for it on the GPU (bind_wait_tick).
    void ProcessDemotions();
    u64 demotions_scanned_tick = ~0ULL;
    void ProcessPendingAssets();
    void ProcessLateWrites();
    /// BB_FRAME_STATS: GPU-written bindings over 64 KiB, reported every 5 s (where they are bound,
    /// which images lie over them).
    void NoteLargeGpuWrite(VAddr bine_addr, u64 bine_size);
    /// bbport on a discrete GPU: BB_SHADOWS=1 (off by default: 85 copies, 20 MB a
    /// frame in Yahar'gul cost more than reading in place, 48 -> 44 FPS): a read-only binding of data the
    /// CPU writes in place is copied once per submission by the GPU into VRAM and bound there, as a
    /// PC game copies an upload heap into a default heap: one sequential copy over PCIe instead of
    /// every shader reading it across the bus.
    std::optional<std::pair<const Buffer*, u64>> ShadowCopy(VAddr bine_addr, u64 bine_size);
    struct Shadow {
        VAddr addr;
        u64 size, offset;
    };
public:
    /// Vertex data bound in place (the CPU writes it often: ~26 MB a frame in heavy views, read by
    /// the depth, G-buffer and shadow passes over the bus each): copied by the CPU into the stream
    /// buffer once per guest submission and bound there (no copy command: no pass break).
    /// BB_HOT_VERTEX_COPY=1 or experiment bit 1024.
    std::optional<std::pair<const Buffer*, u64>> HotVertexCopy(VAddr bine_addr, u64 bine_size);
    static bool HotVertexCopyOn();
    /// BB_VERTEX_READ_COPY=1 (experiment bit 2048 inverts it): of such a range [addr, addr+size)
    /// only [lo, hi) is copied, the bytes the draw's vertex and instance range reads (~1/10 of
    /// the bound bytes); the result is where addr would be (the rest there is never read).
    std::optional<std::pair<const Buffer*, u64>> HotVertexCopySpan(VAddr bine_addr, u64 bine_size, u64 bine_lo,
                                                                   u64 bine_hi);
    static bool VertexReadCopyOn();
    void ClearHotCopies() {
        const auto pool_lock = PoolLock();
        hot_copies.clear();
    }
private:
    struct HotCopy {
        VAddr addr;
        u64 size, offset;
    };
    std::vector<HotCopy> hot_copies; ///< this guest submission's copies
    std::unique_ptr<StreamBuffer> shadow_buffer;
    std::vector<Shadow> shadows; ///< this submission's copies
    u64 shadow_tick = 0;
    /// ShadowGpuWrites: the VRAM copy (in shadow_buffer) holding [addr, addr + size).
    std::optional<std::pair<const Buffer*, u64>> GpuWriteShadow(VAddr bine_addr, u64 bine_size);
    struct WriteShadow {
        u64 size, offset;
        u64 stamp; ///< write_shadow_reserved when made: valid until the ring comes round
    };
    std::map<VAddr, WriteShadow> write_shadows; ///< by address, never overlapping
    u64 write_shadow_reserved = 0;              ///< bytes ShadowGpuWrites took from the ring
    /// BB_TRACE_SIZE=bytes (diagnostics): bindings over GPU-written buffers of that size, counted by
    /// the path they take, reported every 5 s.
    void TraceBinding(VAddr bine_addr, u64 bine_size, bool bine_isWritten, int bine_kind);
    std::vector<std::pair<VAddr, u64>> traced_ranges;
    std::array<u64, 10> trace_counts{};
    u64 trace_texel = 0, trace_min = ~0ull, trace_max = 0;
    std::chrono::steady_clock::time_point trace_report{};
    struct LargeWrite {
        VAddr addr = 0;
        u64 size = 0, count = 0;
        u64 fresh = 0; ///< ranges handed out again over it in the window
        bool in_place = false;
        std::string images;
    };
    std::unordered_map<u64, LargeWrite> large_writes;
    std::chrono::steady_clock::time_point large_writes_report{};
    /// Without write tracking: [addr, addr + size) is bound for GPU writes (GPU side thread).
    void NoteGpuWrite(VAddr bine_addr, u64 bine_size);
    /// Whether a block may keep a VRAM copy without write tracking: Garlic data only loaders wrote.
    bool VramEligible(u64 bine_block);
    /// Called as a submission goes out (its tick `submitted`): candidate blocks get VRAM for the next
    /// submission, bound once `submitted` is done on the GPU, filled from the game's memory there.
    /// Called as a submission goes out: blocks partly handed out again whose GPU data is in VRAM get
    /// that data copied back into the game's memory at its end, and are bound in place for the
    /// next submission (once `submitted` is done).
    void QueueCopyBacks(u64 bine_submitted);
    void QueuePromotions(u64 bine_submitted);
    void ReportInPlaceBlocks(); ///< bbport BB_RESIDENCY_REPORT (diagnostics)
    /// Arena residency memory from the 64 MiB blocks: the memory and the byte offset in it.
    std::pair<vk::DeviceMemory, u64> AllocateResidency(u64 bine_bytes);
    /// bbport: BbStats::residency_unused_bytes after the free list or the current block changed.
    void NoteResidencyUnused();
    /// bbport: idle VRAM blocks (see group_use).
    void NoteUse(VAddr bine_address, u64 bine_size);
    /// bbport BB_RESIDENCY_MIX=1 (diagnostics): bindings over blocks in VRAM and in place at once.
    void NoteResidencyMix(u64 bine_firstBlock, u64 bine_lastBlock, u64 bine_size, bool bine_isWritten);
    void ProcessIdleBlocks();
    /// A VRAM slot of a block that left it: reused by the next move to VRAM.
    void ReleaseResidencySlot(vk::DeviceMemory bine_memory, u64 bine_offset);
    /// Unbinds a VRAM block of memory the game unmapped (uploaded again if mapped and used).
    void EvictVramBlock(u64 bine_block);
    /// bbport: chunks without blocks for 5 s, their rebinds long done: back to the driver.
    void FreeEmptyChunks(u32 bine_now);
    [[nodiscard]] static u32 VramIdleSeconds();
    void DownloadMemory(const Buffer* bine_arena, VAddr bine_deviceAddr, u64 bine_size);

    bool SynchronizeMemory(const Buffer* bine_arena, VAddr bine_deviceAddr, u32 bine_size, bool bine_isWritten,
                           bool bine_isTexelBuffer);

    /// bbport: batched small copies on the copy threads (BbCopy::QueueCopy).
    static void RunGuestCopy(const BbCopy::Item& bine_item);
    void SmallGuestCopy(const BbCopy::Item& bine_item);

    const Buffer* UploadCopies(const Buffer* bine_arena, std::span<vk::BufferCopy> bine_copies,
                               size_t bine_totalSizeBytes);

    /// BB_LAYER_MEMORY (statistics): a binding not whole in one chunk.
    void NoteLayerMiss(VAddr bine_address, u64 bine_size, bool bine_isWritten);
    /// bbport BB_LAYER_MEMORY (buffer_cache_layer.cpp): a binding through the layer's memory
    /// module: a mirror in VRAM, or in place (empty: neither; the arena takes it). may_promote
    /// false (image uploads): a mirror only where the range is in VRAM already, none made for it.
    /// bbport: reading bindings LayerBind resolved to a whole mirror or in place, reused while
    /// nothing moved (layer_generation), the CPU marked nothing modified anywhere
    /// (BbMem::cpu_change_epoch: no upload can be due; with BB_CHUNK_COHERENCE=1 for a range
    /// under write traps the digest of its own 64 KiB chunks' epochs, BbMem::ChunkEpoch) and
    /// within the same second (the idle
    /// tracking's use marks are per second). BB_BIND_MEMO=0: every binding takes the full path.
    /// The lookup checks only the key: 32 bytes, so two of them share a cache line and probing
    /// inFAMOUS's ~20k bindings stays in L2. The 56-byte whole entry was ~2 MB and the key load
    /// alone was 3% of the draw thread.
    /// BB_BIND_MEMO_FAST (default on): a pure in-place answer also holds for the rest of the frame
    /// it was resolved in, though the CPU marked memory modified elsewhere since (the game's
    /// memory is bound where it is: no upload is due). =0: every hit needs the epoch to hold, as
    /// before; =verify: such hits are checked against the full path (mismatches must be 0).
    struct BindMemoSlotRef {
        BindMemoKey& key;
        BindMemoValue& value;
        u64* shadow; ///< BB_CHUNK_COHERENCE=shadow: the slot's chunk stamp (else null)
    };
    /// What a memo's epoch is compared against, read before SynchronizeMemory (the global epoch
    /// and, where the range has chunks, their digest).
    struct BindMemoStamp {
        u64 global = 0;
        u64 digest = 0;
        bool chunks = false; ///< `digest` valid
    };
    static BindMemoStamp BindMemoStampNow(VAddr bine_address, u64 bine_size);
    /// Whether the key's epoch still holds (the global epoch, or the range's chunk digest). With
    /// BB_PASS_WORKERS a validated pass preflight stamp may answer it (PassMt::PreflightHolds).
    bool BindMemoHolds(const BindMemoKey& bine_key, VAddr bine_address, u64 bine_size) const;
    /// BB_CHUNK_COHERENCE=shadow: one lookup's decision of both rules, counted.
    static void ShadowBindMemo(const BindMemoSlotRef& bine_memo, VAddr bine_address, u64 bine_size, bool bine_globalHit,
                               bool bine_othersMatch);
    static BindMemoSlotRef BindMemoSlot(VAddr bine_address, u64 bine_size);
    static bool BindMemoOn();
    static bool BindMemoFastOn();
    static bool BindMemoFastVerify();
    void StoreBindMemo(VAddr bine_address, u64 bine_size, const BindMemoStamp& bine_stamp, const Buffer* bine_buffer,
                       u64 bine_offset, bool bine_vram);
    std::optional<std::pair<const Buffer*, u64>> LayerBind(VAddr bine_address, u64 bine_size, bool bine_isWritten,
                                                           bool bine_isTexelBuffer,
                                                           bool bine_mayPromote = true);
    /// Whether a block may get a VRAM copy (all of it loaded data, in a guest chunk).
    bool LayerEligible(u64 bine_block);
public:
    /// BB_VERTEX_IN_PLACE=1 (diagnostics): vertex ranges bound in place, unique blocks per frame
    /// by why they have no VRAM copy, every 2 s.
    void NoteVertexInPlace(VAddr bine_address, u64 bine_size);
    /// BB_COPY_WHERE=1 (diagnostics): where the copy shader's sources and destinations are.
    void NoteCopyWhere(const std::vector<std::pair<unsigned long long, unsigned long long>>& bine_src,
                       const std::vector<std::pair<unsigned long long, unsigned long long>>& bine_dst,
                       u32 bine_groups);
    void NoteCopyGap(u64 bine_gap);
private:
    /// BB_LAYER_WATCH: whether a block with unannounced bytes may get a watched VRAM copy.
    bool LayerWatchable(u64 bine_block);
    static bool LayerWatchEnabled();
    static bool LayerWatchHot();
    /// A watched block the CPU wrote: uploaded again before the next binding, trap set again.
    void LayerRefreshWatched(u64 bine_block);
    /// Every block of [first_block, end_block) in VRAM already or eligible (LayerEligible).
    /// Candidate blocks (sorted) copied to VRAM: mirrors created or merged.
    void LayerPromote(const std::vector<u64>& bine_blocks);
    u64 LayerPromoteRun(u64 bine_firstBlock, u64 bine_endBlock);
    /// The end block of a mirror over [lo, hi) that grows: room above it to grow into.
    u64 LayerGrowthEnd(u64 bine_lo, u64 bine_hi);
    u64 LayerGrowthStart(u64 bine_lo, u64 bine_hi);
    /// Blocks [first, end) back in place (copy_back: what the GPU wrote in VRAM first).
    /// reason (statistics): 0 written binding, 1 mixed binding, 2 command write, 3 demotion
    /// request, 4 copy back, 5 unmap, 6 idle, 7 unbound.
    /// `since`: second a deferred demotion was first held back for an unsubmitted copy-back
    /// (finding 2); 0 when this is the first attempt.
    void LayerDemote(u64 bine_firstBlock, u64 bine_endBlock, bool bine_copyBack, int bine_reason,
                     u32 bine_since = 0);
    /// Frees retired mirrors the GPU is done with.
    void LayerMaintain();
    /// Mirrored blocks not bound for BB_VRAM_IDLE_SECONDS go back in place.
    void LayerProcessIdle();
    /// VRAM near the texture collector's critical mark: idle mirrors go back in place.
    void LayerYieldToImages(u32 bine_now);
    /// Makes mirrors with memory left without valid blocks again over those blocks only.
    u64 LayerCompactMirrors(u64 bine_wanted);
    /// The GPU writes [address, address + size) in the submission being recorded (write ticks).
    void NoteWriteTick(VAddr bine_address, u64 bine_size);
    /// NoteWriteTick for a written binding: only the parts precise_writes names, when it is set.
    void NoteBindingWriteTick(VAddr bine_address, u64 bine_size);
    /// Page table entry of a block (LayerPagedRecord), its writes, and rewrites after changes.
    void LayerWriteEntries(u64 bine_firstBlock, u64 bine_endBlock);
    void LayerRepublish(u64 bine_firstBlock, u64 bine_endBlock);
    /// CPU writes into blocks with VRAM copies, uploaded before paged bindings.
    void LayerFlushUploads();
    void LayerForgetGpuData();
    /// The GPU's data in mirrors over [first, end) copied into the game's memory (blocks stay).
    void LayerCopyBack(u64 bine_firstBlock, u64 bine_endBlock);
    /// (BB_LAYER_COPYBACK_SPLIT) The GPU's [from, from + bytes) of `mirror` copied into the game's
    /// memory, cut at the guest's mappings: each copied piece loses its GPU-modified mark, a piece
    /// with no buffer to copy through keeps it (counted; copied again later, never silently
    /// dropped). Returns the bytes copied; `tick_out` (optional) the tick of the last copy recorded.
    u64 LayerCopyBackRange(const Buffer* bine_mirror, VAddr bine_from, u64 bine_bytes, bool bine_split,
                           u64* bine_tickOut = nullptr, bool bine_mirrorNotes = true);
    /// (BB_LAYER_DEMOTE_COPY_WAIT) Demotions held back until their copy-back was submitted: with no
    /// way to wait for the copy (a recording thread cannot submit the work it is inside), the block
    /// stays in VRAM, valid and trapped, instead of being called in place before its copy has run.
    struct LayerPendingDemote {
        u64 first;
        u64 end;
        int reason;
        u64 tick; ///< the copy-back's tick: the demotion ends once it is free (run)
        u32 since; ///< second the demotion was first held back; 0: set at the next deferral
    };
    void LayerFinishPendingDemotes();
    std::mutex layer_pending_demotes_mutex;
    std::vector<LayerPendingDemote> layer_pending_demotes;
    /// (BB_LAYER_PROMOTE_ARMABLE) Whether a write trap can protect the whole block: it lies in one
    /// writable mapping, as LayerArmTraps requires. True when the check is off.
    [[nodiscard]] bool LayerTrapArmable(u64 bine_block);

    /// Blocks of [first, end) that may go to VRAM become promotion candidates.
    void LayerQueuePromotion(u64 bine_firstBlock, u64 bine_endBlock);
    /// Unknown blocks (LayerEligible false) made volatile in a mirror (layer_volatile).
    void LayerMakeVolatile(const std::vector<u64>& bine_blocks);
    /// Write traps on blocks with VRAM copies (buffer_cache_layer.cpp): set when a block gets its
    /// copy, removed when it goes back in place or the CPU announces a write there (then it goes
    /// back in place too); hits are handled before the next binding.
    void LayerArmTraps(u64 bine_firstBlock, u64 bine_endBlock);
    void LayerDisarmTraps(u64 bine_firstBlock, u64 bine_endBlock, bool bine_demote);
    void LayerProcessTraps();
    static u64 LayerTrapFaults();
    /// Before a binding of a mirror over volatile blocks: their bytes in it refreshed.
    void LayerRefreshVolatile(VAddr bine_address, u64 bine_size);
    static bool GarlicInVramForLayer();
    /// VRAM past BB_VRAM_PROMOTE_PERCENT of the budget, or within PromoteCriticalMargin of the
    /// texture collector's critical mark: no new copies of loaded blocks for now.
    bool VramPromotionsPaused();
    /// Headroom below the texture collector's critical mark: copies stop at it, and idle mirrors
    /// go back in place past it (LayerYieldToImages). 384 MiB, at most 1/12 of the VRAM budget:
    /// on a 2 GB card (budget 1646 MiB) 384 MiB held the usage at ~1 GB (GTX 1050 laptop).
    u64 PromoteCriticalMargin() const;
    /// Freed beyond the pause mark when stale mirrors go (LayerYieldToImages): room for the
    /// copies waiting. 256 MiB, at most 1/16 of the budget.
    u64 StaleHeadroom() const;

    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    // bbport: texel buffer ranges known not to alias an image, per image registry generation.
    struct ImageMiss {
        VAddr address = 0;
        u32 size = 0;
        u64 generation = ~0ULL;
        /// An image is there but the GPU has not written it yet (#308): asked again in O(1)
        /// until it has, instead of two region walks per binding (~6 % of stage B, inFAMOUS).
        ImageId pending{};
        u64 pending_uid = 0;
    };
    /// 4096: inFAMOUS binds more texel buffers than 256 slots hold (~11 % of the checks fell on a
    /// slot of another range and walked its pages again).
    std::array<ImageMiss, 4096> image_miss_cache{};
    Vulkan::Runtime& runtime;
    Vulkan::StagingBufferPool& staging_pool;
    BbCp::CommandProcessor* liverpool;
    Core::MemoryManager* memory;
    TextureCache& texture_cache;
    std::unique_ptr<BbMem::DirtyTracker> memory_tracker;

    StreamBuffer stream_buffer;
    Buffer gds_buffer;
    RangeSet gpu_modified_ranges;

    std::unique_ptr<Buffer> bda_pagetable_buffer;
    std::unique_ptr<FaultBuffer> fault_manager;

    std::vector<ArenaBinds> pending_binds;
    std::array<const Buffer*, NUM_ARENA_PAGES> address_space{};
    std::deque<Buffer> arenas;
    Vulkan::Semaphore memory_semaphore;
    /// bbport BB_LAYER_MEMORY: mirrors by start address, retired ones with the tick to wait for.
    std::map<VAddr, std::unique_ptr<Buffer>> layer_mirrors;
    /// LayerDomainAdd's domains: start -> end (bytes), under layer_domains_mutex.
    std::map<VAddr, VAddr> layer_domains;
    std::mutex layer_domains_mutex;
    /// LayerPromote / LayerMergeAcross: deciding and making a mirror is one step (pass workers
    /// and the sequencer at once). Recursive: a merge promotes.
    std::recursive_mutex layer_promote_mutex;
    /// The domain holding blocks [first, end) whole: its blocks [lo, hi) (edges rounded in).
    std::optional<std::pair<u64, u64>> LayerDomainOf(u64 bine_first, u64 bine_end);
    /// BB_LAYER_DOMAINS: mirrors over [first, end), all of it valid in VRAM, merged into one.
    bool LayerMergeAcross(u64 bine_first, u64 bine_end, bool bine_forceMerge = false);
    /// LayerPromoteRun for a run within one domain at most.
    u64 LayerPromoteOne(u64 bine_first, u64 bine_end, bool bine_domainsOn);
    /// LayerPromoteRun's second half: the run [first, end) into a mirror over [lo, hi) made of
    /// `touching` (the one there when it is exactly that, else a new one they are copied into).
    u64 LayerPromoteInto(u64 bine_first, u64 bine_end, u64 bine_lo, u64 bine_hi,
                         const std::vector<BbLayer::MemorySource>& bine_touching);
    std::vector<std::pair<std::unique_ptr<Buffer>, u64>> layer_retired;
    /// A mirror over [start, start + bytes): a pooled one of its size class, else a new one.
    std::unique_ptr<Buffer> LayerNewMirror(VAddr bine_start, u64 bine_bytes);
    /// Whether a new mirror of `bytes` fits in what the GPU has left (our device memory live now,
    /// not the driver's once-a-second reading): else the run waits, read in place meanwhile.
    bool LayerRoomFor(u64 bine_bytes);
    /// A retired mirror the GPU is done with: kept for LayerNewMirror (BB_MIRROR_POOL_MB) or freed.
    void LayerReleaseMirror(std::unique_ptr<Buffer> bine_mirror);
    /// Pool memory over `keep` bytes, and entries older than a minute, freed (oldest first).
    void LayerTrimMirrorPool(u64 bine_keep);
    /// When each mirror was made (by its start): young ones are not compacted (LayerCompactMirrors).
    std::unordered_map<VAddr, u32> layer_mirror_born;
    std::multimap<u64, std::pair<std::unique_ptr<Buffer>, u32>> mirror_pool; ///< by allocation size; second it came
    u64 mirror_pool_bytes = 0;
    u64 mirror_pool_reuses = 0, mirror_pool_misses = 0;
    /// Retired mirrors to free, a few a frame (LayerDrainMirrorFrees).
    std::deque<std::unique_ptr<Buffer>> mirror_free_queue;
    void LayerDrainMirrorFrees();
    std::atomic<u64> layer_generation{0};
    u64 layer_copied_back_bytes = 0; ///< statistics
    IntervalList<> layer_published; ///< blocks whose page table entries are written
    /// BB_PAGED_VERIFY=1 (diagnostics): the current-view entries as written (block -> address).
    std::unordered_map<u64, u64> layer_shadow;
    void LayerVerifyPaged(VAddr bine_address, u64 bine_size, bool bine_isWritten);
    /// A read binding not whole in one import of lazy guest memory: its pieces copied by the GPU,
    /// in stream order, into the stream buffer (fresh at every binding); empty when a piece is in
    /// no import or it is too large.
    std::optional<std::pair<const Buffer*, u64>> LayerStitch(VAddr bine_address, u64 bine_size);
    std::mutex layer_uploads_mutex;
    std::vector<std::pair<VAddr, u64>> layer_pending_uploads;
    /// CPU writes the GPU side heard of: their bytes lose their GPU-modified marks (LayerForgetGpuData).
    std::vector<std::pair<VAddr, u64>> layer_cpu_written;
    std::atomic<bool> layer_cpu_written_pending{false};
    std::atomic<bool> layer_uploads_pending{false};
    std::mutex ready_map_mutex;
    std::vector<std::pair<VAddr, u64>> ready_pending_maps;
    std::atomic<bool> ready_map_pending{false};
    std::atomic<u64> ready_maps_queued{0};
    std::atomic<bool> ready_initial_seeded{false};
    std::atomic<bool> ready_pagetable_dirty{false};
    std::unique_ptr<Buffer> layer_trash; ///< where paged accesses out of range go
    /// What read-only paged bindings read where nothing is mapped (memory never written: zeros).
    std::unique_ptr<Buffer> layer_zeros;
    /// Blocks with bytes nobody announced (an edge shared with other data, padding between
    /// images) in a mirror only so that the rest of a reading binding's range can be there:
    /// refreshed from the game's memory for every binding over them. Paged bindings and the
    /// module's readers see them in place.
    IntervalList<> layer_volatile;
    /// Blocks the CPU wrote since they were handed out (traps, announced writes): GPU writes there
    /// stay in place (LayerGpuWriteToVram).
    IntervalList<> layer_cpu_blocks;
    /// When each block of layer_cpu_blocks was last marked (BbStats::coarse_second). A mark the
    /// CPU has not renewed for BB_LAYER_CPU_MARK_SECONDS goes once the GPU writes the whole block
    /// (LayerExpireCpuMarks): the game reused the memory without an allocation we hear of.
    std::unordered_map<u64, u32> layer_cpu_mark_second;
    /// When GPU writes over a mixed range made blocks dynamic (layer_write_bounces, not the CPU's):
    /// such marks expire as the CPU's do (LayerExpireCpuMarks).
    std::unordered_map<u64, u32> layer_dynamic_second;
    void LayerMarkCpuBlocks(u64 bine_first, u64 bine_end);
    void MarkWritableInPlaceBlocks(u64 bine_first, u64 bine_end);
    void LayerExpireCpuMarks(VAddr bine_address, u64 bine_size);
    /// Blocks with bytes the CPU wrote unannounced, in a mirror for reading bindings anyway
    /// (BB_LAYER_WATCH, LayerWatchable): a write trap catches the CPU's next write, the block is
    /// uploaded again before the next binding and the trap set again. The GPU never writes them
    /// in VRAM (layer_cpu_blocks). On NVIDIA shaders reading the game's memory over the bus were
    /// slow where the model of 0.3 had copies in VRAM.
    IntervalList<> layer_watched;
    /// Blocks a range the GPU writes covers only in part (its first and last, the rest of them
    /// unannounced bytes), moved to VRAM with it all the same (LayerBind): a trap catches the CPU
    /// writing beside it, and the GPU's bytes there are copied back before the block goes in place.
    /// A frame-sized buffer of 305 blocks went in place for two such blocks (#149).
    IntervalList<> layer_edge_blocks;
    /// Watched blocks that went back in place for writes (LayerDemote): not watched again.
    IntervalList<> layer_watch_failed;
    std::unordered_map<u64, u8> layer_watch_strikes; ///< watched blocks sent back for requests
    /// Ranges a GPU-writing binding sent back in place once (LayerBind): the second time they
    /// stay there (dynamic_blocks).
    IntervalList<> layer_write_bounces;
    /// Per 2 MiB of guest addresses (as group_use): the second a binding last took a mirror there
    /// directly (LayerBind), or blocks there moved to VRAM. Paged bindings do not count. Stale
    /// ones go back in place first when VRAM is short (LayerYieldToImages).
    std::vector<u32> layer_group_use;
    void NoteDirectUse(VAddr bine_address, u64 bine_size);
    /// Dynamic blocks made so by the CPU's writes (ProcessDemotions), not by the GPU's.
    IntervalList<> layer_cpu_hot;
    u64 layer_volatile_refresh_bytes = 0; ///< statistics
    u64 layer_volatile_in_pass_bytes = 0; ///< statistics: volatile reads bound in place in passes
    /// BB_LAYER_READ_TRAPS: pages trapped for reads since the GPU wrote them in a VRAM copy only
    /// (their mutex: the draw recording thread arms, the GPU command thread lifts), the newest
    /// copy back recorded (a page without GPU data left waits for it), statistics.
    RangeSet layer_read_trapped;
    std::mutex layer_read_trap_mutex;
    u64 layer_copy_back_tick = 0;
    std::atomic<u64> layer_read_trap_hits{0}, layer_read_trap_bytes{0};
    static bool LayerReadTrapsOn();
    void LayerArmReadTraps(VAddr bine_address, u64 bine_size);
    /// BB_LAYER_PROBE=1 (diagnostics): which CPU code touches blocks the GPU writes in place for
    /// the CPU's sake (layer_cpu_blocks), and how soon. Nothing moves; see LayerArmProbe.
    static bool LayerProbeOn();
    void LayerArmProbe(VAddr bine_address, u64 bine_size);
    void LayerPrintProbe();
    /// BB_LAYER_VERIFY=1 (diagnostics): a VRAM copy read while the game's bytes changed and no
    /// trap or announced write said so (a stale copy) is reported with what is known of the block.
    static bool LayerVerifyOn();
    void LayerVerifyMirror(VAddr bine_address, u64 bine_size, bool bine_isTexelBuffer);
    void LayerVerifyForget(u64 bine_first, u64 bine_end);
    /// `may_record`: the scheduler may be flushed and copies recorded (not on the recording
    /// thread, which may be inside a render pass with its own commands half recorded).
    void LayerCopyBackForCpu(VAddr bine_address, bool bine_mayRecord);
    /// (BB_LAYER_CPU_READ_SYNC) A CPU reader outside the layer's read traps is about to read
    /// [address, address + size) (shader program code): the GPU's newest bytes there, in a mirror
    /// only, are copied back first (one readback; waited for when `may_record`, else only when the
    /// writes were submitted — a recording thread cannot wait for its own unsubmitted work).
    /// False: nothing was there, or the GPU's writes were not submitted yet (counted).
    friend class Vulkan::Rasterizer; // SyncProgramWrites reads program code on the GPU thread
    bool LayerSyncCpuRead(VAddr bine_address, u64 bine_size, bool bine_mayRecord);
    /// The same question without copying anything (the caller drains its pipe before the sync).
    [[nodiscard]] bool LayerCpuReadPending(VAddr bine_address, u64 bine_size);
    std::atomic<u64> layer_read_trap_stale{0}; ///< recording thread hits on unsubmitted GPU data
    std::mutex d1_promote_mutex;
    IntervalList<> d1_promote_blocks;
    std::vector<std::pair<u64, u64>> d1_merge_ranges;
    std::atomic<bool> d1_promote_pending{false};
    std::array<std::atomic<u64>, 512> d1_promote_memo{};
    /// Statistics: (2) GPU-modified bytes a copy-back had to leave marked; (5) demotions whose
    /// copies were not submitted yet (could not be waited for); (4) bytes copied back for CPU
    /// readers, and reads that could not be (unsubmitted GPU data).
    std::atomic<u64> layer_copyback_kept_bytes{0};
    std::atomic<u64> layer_copyback_unfinished{0};
    std::atomic<u64> layer_cpu_read_sync_bytes{0}, layer_cpu_read_sync_stale{0};
    /// (finding 1) GPU-modified bytes a demotion could not copy back and had to drop because the
    /// caller needs the block in place at once (a written binding or command write). Kept and
    /// counted apart from `kept`, which stays in VRAM for a later copy.
    std::atomic<u64> layer_copyback_lost_bytes{0};

    u64 layer_watch_refreshes = 0;        ///< statistics: watched blocks uploaded again
    /// Statistics: trap hits announced; by the game's code on watched / other blocks; by other
    /// code on watched / other blocks.
    std::array<u64, 5> layer_trap_kinds{};
    std::atomic<u64> arena_bind_calls{0}, arena_bind_ranges{0}; ///< vkQueueBindSparse calls, ranges
    std::atomic<u64> arena_bind_signaled{0}; ///< memory_semaphore value the last call signals

    struct Backing : public Interval {
        vk::DeviceMemory memory;
        u64 offset; ///< in blocks, like start and end (SubRange, CanMergeWith)
        constexpr bool CanMergeWith(const Backing& bine_other) const noexcept {
            return memory == bine_other.memory && offset + (end - start) == bine_other.offset;
        }
        constexpr Backing SubRange(u64 bine_a, u64 bine_b) const noexcept {
            return {{bine_a, bine_b}, memory, offset + (bine_a - start)};
        }
    };
    TrackedIntervalList<Backing> resident_ranges;
    /// bbport: blocks bound to the game's own memory, and guest unmaps to apply.
    TrackedIntervalList<> in_place_blocks;
    std::mutex pending_unmaps_mutex;
    std::vector<std::pair<VAddr, u64>> pending_unmaps;
    std::atomic<bool> unmaps_pending{false};
    std::atomic<u64> unmaps_queued{0}; ///< every UnmapInPlace (LayerInPlace's memo)
    static inline std::atomic<u64> next_layer_snapshot_owner_id{1};
    u64 layer_snapshot_owner_id =
        next_layer_snapshot_owner_id.fetch_add(1ull, std::memory_order_relaxed);
    u64 last_binding_write_chunk = ~0ull;
    u64 last_binding_write_tick = ~0ull;
    /// bbport: ranges the game's allocator freed (LayerDomainDead): their images go (ProcessDeadImages).
    struct DeadRange {
        VAddr addr;
        u64 size;
        u64 stamp; ///< BbStats::guest_submit_stamp when freed
    };
    std::vector<DeadRange> dead_image_ranges;
    std::atomic<bool> dead_images_pending{false};
    std::mutex dynamic_mutex;
    std::unordered_map<u64, std::pair<u32, u32>> cpu_write_frames; ///< block -> last frame, frames
    std::unordered_map<u64, std::pair<u32, u32>> gpu_write_frames; ///< written range -> last frame, frames
    std::vector<u64> demote_requests;
    std::atomic<bool> demotes_requested{false};
    struct Demotion {
        u64 block;
        u64 tick;         ///< requested at
        bool cpu_written; ///< written by the CPU often: in place from now on (else: handed out again)
        bool idle = false;  ///< bbport: not bound for BB_VRAM_IDLE_SECONDS (ProcessIdleBlocks)
        bool force = false; ///< bbport: its chunk is emptied, idle or not (back once bound)
    };
    std::vector<Demotion> demotions_waiting;
    IntervalList<> dynamic_blocks;                     ///< bound in place even when Garlic
    /// Bytes last written through a path the GPU side hears of (file reads, the game's resource
    /// loaders, DMA) and not handed out again by the game's GPU memory allocator since. Only blocks
    /// made of such bytes keep a VRAM copy: anything else in a block may be written by code we do
    /// not hear of.
    IntervalList<> asset_bytes;
    IntervalList<> promote_candidates; ///< in-place blocks that may get a VRAM copy again
    IntervalList<> copy_back_blocks;   ///< VRAM blocks with GPU data, handed out again in part
    IntervalList<> gpu_written_bytes;  ///< bound for GPU writes since handed out (known data too)
    u64 promoted_bytes = 0;
    /// VRAM slots of blocks that left VRAM, for the next blocks moved there (in their chunks).
    u64 free_slot_count = 0;
    std::mutex pending_assets_mutex;
    struct PendingRange {
        VAddr addr;
        u64 size;
        bool fresh; ///< handed out again by the game's GPU memory allocator (else: an asset)
    };
    std::vector<PendingRange> pending_assets;
    std::atomic<bool> assets_pending{false};
    std::mutex late_writes_mutex;
    std::vector<std::pair<VAddr, std::vector<u8>>> late_writes;
    std::vector<std::pair<VAddr, u64>> precise_uploads;
    std::atomic<bool> late_writes_pending{false};
    u64 bind_wait_tick = 0;                            ///< the next arena binds wait for it
    std::array<std::unique_ptr<Buffer>, 4096> chunk_buffers{}; ///< per guest memory chunk (Chunk::index)
    /// The chunk index each chunk_buffers slot was made for: index % 4096 repeats, and a buffer
    /// of another chunk in the slot would bind the wrong memory (and a wrong size).
    std::array<std::uint64_t, 4096> chunk_buffer_owner{};

    u32 arena_memory_type_index{};
    /// bbport: system memory for residency when VRAM is full (4 GB cards), if sparse binding takes it
    std::optional<u32> arena_fallback_type_index;
    u32 arena_memory_type_bits = 0; ///< memory types the arena's blocks can be bound to
    vk::DeviceMemory residency_memory{}; ///< bbport: the 64 MiB block arena residency comes from
    u64 residency_size = 0, residency_used = 0;
    std::future<vk::DeviceMemory> spare_residency; ///< the next block, allocated in the background
    /// bbport: VRAM blocks no longer needed. Per 2 MiB of guest addresses, the second
    /// (BbStats::coarse_second) it was last bound: blocks in VRAM unused for BB_VRAM_IDLE_SECONDS
    /// (60, 0: never) go back to the game's memory, and residency chunks left without blocks
    /// go back to the driver (ProcessIdleBlocks). Blocks of unmapped memory leave VRAM too.
    static constexpr u64 USE_GROUP_BITS = 21;
    std::vector<u32> group_use;
    /// Per block of mirrored data, by 2 MiB group (allocated when first used): the second a binding
    /// last named it (its promotion counts). Blocks promoted with their neighbours and not bound
    /// go back in place (LayerProcessIdle, BB_MIRROR_UNBOUND_SECONDS).
    std::vector<std::unique_ptr<u32[]>> block_bound;
    /// Per 2 MiB group: the second blocks there last left VRAM for being idle, yielding to images
    /// or unbound; they are not promoted again for BB_MIRROR_REPROMOTE_SECONDS (15): on a 2 GB card
    /// the same data went out and back in, gigabytes a session over PCIe (2026-10-24).
    std::vector<u32> group_demoted_second;
    bool LayerRecentlyDemoted(u64 bine_first, u64 bine_end) const;
    void NoteBlocksBound(u64 bine_first, u64 bine_end);
    u32 BlockBoundSecond(u64 bine_block) const;
    /// Groups with blocks moved in place for idleness, and those blocks: bound again, they get a
    /// VRAM copy again (QueuePromotions). Else the GPU kept reading them over PCIe (FPS 90 -> 55).
    std::vector<u8> group_demoted;
    IntervalList<> idle_demoted;
    struct ResidencyChunk {
        u64 size;
        u64 used;         ///< bytes handed out and not returned
        u32 empty_second; ///< when `used` dropped to 0
        u64 empty_tick;   ///< the submission then being recorded (it carries the rebinds)
        std::vector<u64> free_offsets; ///< slots of blocks that left (byte offsets)
        u32 evacuated_second = 0;      ///< when its blocks were last sent away (ProcessIdleBlocks)
    };
    std::unordered_map<VkDeviceMemory, ResidencyChunk> residency_chunks;
    u32 idle_scan_second = 0;
    u32 last_evacuation = 0; ///< ProcessIdleBlocks: when a chunk was last emptied
    u32 block_size{};
    u32 block_shift{};
    u32 blocks_per_arena_page{};
    u32 blocks_per_arena_page_shift{};
};

} // namespace VideoCore

#endif // BINE_WAVE7B3_STANDALONE_TEST
