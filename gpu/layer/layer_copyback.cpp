// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// bbport BB_LAYER_MEMORY: GPU data back into the game's memory (copy-back), the CPU read
// probes and read traps, queued promotions and volatile blocks. Split out of
// buffer_cache_layer.cpp (2026-10-26); shared helpers in buffer_cache_layer_internal.h.
#include "memory/chunk_epoch.h"
#include <algorithm>
#include "common/alignment.h"
#include "shim/bb_env.h"
#include <bit>
#include <array>
#include <atomic>
#include <mutex>
#include <unordered_set>
#include <sys/mman.h>
#include <ucontext.h>
#include <map>
#include <tuple>
#include <string>
#include <cstdio>
#include <fmt/format.h>
#include <unordered_map>
#include <xxhash.h>
#include "bbport_guest_memory.h"
#include "bbport_sections.h"
#include "bbport_toggles.h"
#include "shim/bine_host_bridge.h"
#include "buffers/buffer_cache.h"
#include "memory/dirty_tracker.h"
#include "common/signal_context.h"
#include "core/signals.h"
#include "vulkan/instance.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "textures/texture_cache.h"
// After the Vulkan headers of the video core (their configuration).
#include "bblayer_gpu_memory.h"
#include "bblayer_write_traps.h"
#include "layer/buffer_cache_layer_internal.h"
#include "layer/layer_copyback_plan.h"

namespace VideoCore {

u64 BufferCache::LayerCopyBackRange(const Buffer* bine_mirror, VAddr bine_from, u64 bine_bytes,
                                    bool bine_split, u64* bine_tickOut, bool bine_mirrorNotes) {
    if (bine_mirror == nullptr || bine_bytes == 0) {
        return 0;
    }
    const auto copy_piece = [&](VAddr bine_a, u64 bine_size) {
        const auto target = LayerInPlace(bine_a, bine_size);
        if (!target) {
            return false;
        }
        const vk::BufferCopy copy{bine_mirror->Offset(bine_a), target->second, bine_size};
        if (bine_mirrorNotes) {
            // A copy-back of a reading binding notes these; a demotion never did (its old side
            // effects stay as they were when the flags are off).
            BineHost::NoteMirrorCopy(bine_a, bine_size);
        }
        BineHost::NoteGpuWrite(bine_a, bine_size, 0, 13u);
        runtime.CopyBuffer(bine_mirror, target->first, std::span{&copy, 1});
        if (bine_mirrorNotes) {
            BbMem::ChunkEpoch::Bump(bine_a, bine_size);
            layer_copied_back_bytes += bine_size;
            layer_copy_back_tick = scheduler.CurrentTick();
            if (bine_tickOut != nullptr) {
                *bine_tickOut = layer_copy_back_tick;
            }
        }
        gpu_modified_ranges.Subtract(bine_a, bine_size); // only what really went back
        return true;
    };
    if (!bine_split) {
        return copy_piece(bine_from, bine_bytes) ? bine_bytes : 0;
    }
    const auto pieces = BbLayer::PlanCopyBack(bine_from, bine_bytes, [](VAddr at, u64 at_most) {
        const auto span = Layer().ResolvePrefix(at, at_most);
        return span ? span->size : u64{0};
    });
    u64 copied = 0;
    for (const auto& piece : pieces) {
        if (!piece.copyable) {
            continue; // no buffer holds it: another chunk's slot, a hole; the caller counts it
        }
        if (copy_piece(piece.from, piece.size)) {
            copied += piece.size;
        }
    }
    return copied;
}

void BufferCache::LayerFinishPendingDemotes() {
    // A demotion may call this to settle its own block before going on; from inside the finish
    // loop the pending list is already swapped out and a nested call would only spin.
    static thread_local bool in_finish = false;
    if (in_finish) {
        return;
    }
    std::vector<LayerPendingDemote> pending;
    {
        std::scoped_lock lk{layer_pending_demotes_mutex};
        if (layer_pending_demotes.empty()) {
            return;
        }
        pending.swap(layer_pending_demotes);
    }
    in_finish = true;
    for (const auto& entry : pending) {
        // The copy-back recorded for the block: done once its tick is free. Waiting here is the
        // point of the flag (a maintain thread is not inside the copy's own submission, so a
        // submitted tick is safe to wait for); not submitted yet: the block stays in VRAM and is
        // tried again, for up to five seconds (maintenance runs many times per frame on the
        // recording thread, so a count of passes would give up before its submission).
        if (!scheduler.IsFree(entry.tick)) {
            const u32 now_second = BbStats::coarse_second.load(std::memory_order_relaxed);
            if (scheduler.IsSubmitted(entry.tick)) {
                scheduler.GetWorkSemaphore()->Wait(entry.tick);
            } else if (entry.since == 0 || now_second - entry.since < 5) {
                std::scoped_lock lk{layer_pending_demotes_mutex};
                layer_pending_demotes.push_back(
                    {entry.first, entry.end, entry.reason, entry.tick,
                     entry.since != 0 ? entry.since : now_second});
                continue;
            } else {
                layer_copyback_unfinished.fetch_add(1, std::memory_order_relaxed);
            }
        }
        LayerDemote(entry.first, entry.end, true, entry.reason, entry.since ? entry.since : 1);
    }
    in_finish = false;
}

void BufferCache::LayerCopyBack(u64 first, u64 end) {
    LayerForgetGpuData();
    // The GPU's data in mirrors over [first, end) into the game's memory; the blocks stay valid
    // in VRAM (both copies equal now).
    // Each part of a valid run from the mirror holding it (a run may go on into a neighbour).
    std::vector<std::tuple<u64, u64, Buffer*>> pieces;
    ForEachValidPiece(Layer(), first, end, block_shift,
                      [&](const BbLayer::MemorySource& mirror, u64 a, u64 b) {
                          pieces.emplace_back(a, b, static_cast<Buffer*>(mirror.owner));
                      });
    static const bool split = LayerCopyBackSplitOn();
    for (const auto& [a, b, buffer] : pieces) {
        const VAddr from = a << block_shift;
        const u64 bytes = (b - a) << block_shift;
        if (!gpu_modified_ranges.Intersects(from, bytes)) {
            continue;
        }
        // Copied before any mark is taken away: a Subtract inside ForEachInRange would move the
        // ranges it is walking (finding 2: it was subtracted after, copied or not).
        std::vector<std::pair<VAddr, u64>> written;
        gpu_modified_ranges.ForEachInRange(from, bytes, [&](VAddr w_from, VAddr w_to) {
            written.emplace_back(w_from, w_to - w_from);
        });
        for (const auto& [w_from, w_bytes] : written) {
            const u64 copied = LayerCopyBackRange(buffer, w_from, w_bytes, split);
            if (copied != w_bytes && split) {
                // The block stays valid: a later copy-back finds the rest marked and can try
                // again (another chunk's buffer slot was busy). Never silently dropped.
                layer_copyback_kept_bytes.fetch_add(w_bytes - copied, std::memory_order_relaxed);
            }
        }
        if (!split) {
            gpu_modified_ranges.Subtract(from, bytes);
        }
    }
}


// BB_LAYER_PROBE=1 (diagnostics): a GPU write kept in place because the CPU once wrote the block
// makes its pages no access; the CPU's first access after it is counted (by code address, read or
// write, GPU side or not) and lifts the trap. The data stays where it is, so nothing changes for
// the game but the faults: it shows which of these blocks the CPU really uses after the GPU.
namespace {
struct ProbeSlot {
    std::atomic<u64> key{0}; ///< block << 20 ^ code address, written once
    std::atomic<u32> reads{0}, writes{0}, gpu_side{0};
};
std::array<ProbeSlot, 1024> probe_slots;
std::atomic<u64> probe_hits{0}, probe_lost{0}, probe_armed_bytes{0};
} // namespace

bool BufferCache::LayerProbeOn() {
    static const bool on = bb_env_on("BB_LAYER_PROBE");
    return on;
}

void BufferCache::LayerArmProbe(VAddr address, u64 size) {
    if (!LayerProbeOn() || size == 0) {
        return;
    }
    constexpr u64 Page = 4096;
    const VAddr from = Common::AlignUp(address, Page); // whole pages only: never the CPU's edges
    const VAddr to = Common::AlignDown(address + size, Page);
    if (to <= from) {
        return;
    }
    for (VAddr page = from; page < to;) {
        // Runs of pages not armed yet (one call each).
        if (BbLayer::WriteTraps::Reasons(page) & BbLayer::WriteTraps::Probe) {
            page += Page;
            continue;
        }
        VAddr end = page + Page;
        while (end < to && !(BbLayer::WriteTraps::Reasons(end) & BbLayer::WriteTraps::Probe)) {
            end += Page;
        }
        BbLayer::WriteTraps::Set(page, end - page, BbLayer::WriteTraps::Probe, true);
        probe_armed_bytes.fetch_add(end - page, std::memory_order_relaxed);
        page = end;
    }
}

bool BufferCache::LayerProbeHit(VAddr address, u64 rip, bool write, bool gpu_thread) {
    if (!(BbLayer::WriteTraps::Reasons(address) & BbLayer::WriteTraps::Probe)) {
        return false;
    }
    probe_hits.fetch_add(1, std::memory_order_relaxed);
    const u64 key = ((address >> block_shift) << 20) ^ (rip & 0xFFFFF) ^ (rip >> 20 << 44);
    for (u64 i = 0; i < probe_slots.size(); ++i) {
        auto& slot = probe_slots[(key * 0x9E3779B97F4A7C15ull >> 54) + i & (probe_slots.size() - 1)];
        u64 expected = 0;
        if (slot.key.load(std::memory_order_relaxed) == key ||
            slot.key.compare_exchange_strong(expected, key, std::memory_order_relaxed) ||
            expected == key) {
            (write ? slot.writes : slot.reads).fetch_add(1, std::memory_order_relaxed);
            if (gpu_thread) {
                slot.gpu_side.fetch_add(1, std::memory_order_relaxed);
            }
            BbLayer::WriteTraps::Set(Common::AlignDown(address, 4096), 4096,
                                     BbLayer::WriteTraps::Probe, false);
            return true;
        }
    }
    probe_lost.fetch_add(1, std::memory_order_relaxed);
    BbLayer::WriteTraps::Set(Common::AlignDown(address, 4096), 4096, BbLayer::WriteTraps::Probe,
                             false);
    return true;
}

void BufferCache::LayerPrintProbe() {
    if (!LayerProbeOn()) {
        return;
    }
    struct Row {
        u64 key;
        u32 reads, writes, gpu_side;
    };
    std::vector<Row> rows;
    for (auto& slot : probe_slots) {
        if (const u64 key = slot.key.load(std::memory_order_relaxed)) {
            rows.push_back({key, slot.reads.exchange(0), slot.writes.exchange(0),
                            slot.gpu_side.exchange(0)});
        }
    }
    std::ranges::sort(rows, [](const Row& a, const Row& b) {
        return a.reads + a.writes > b.reads + b.writes;
    });
    std::printf("Layer probe: %llu first accesses in 10 s (%llu not recorded), %llu MiB armed\n",
                (unsigned long long)probe_hits.exchange(0),
                (unsigned long long)probe_lost.exchange(0),
                (unsigned long long)(probe_armed_bytes.exchange(0) >> 20));
    for (size_t i = 0; i < rows.size() && i < 12 && rows[i].reads + rows[i].writes; ++i) {
        const u64 block = rows[i].key >> 20;
        std::printf("  block %#llx: reads %u, writes %u (GPU side %u), code ..%05llx\n",
                    (unsigned long long)(block << block_shift), rows[i].reads, rows[i].writes,
                    rows[i].gpu_side, (unsigned long long)(rows[i].key & 0xFFFFF));
    }
}

// BB_LAYER_READ_TRAPS=1: what the GPU writes into a VRAM copy only is no access for the CPU until
// it is copied back (LayerReadTrapHit): the game or the translator reading it on the CPU would
// see stale data (on the PS4 the memory is one). Off by default for now.
bool BufferCache::LayerReadTrapsOn() {
    static const bool on = bb_env_on("BB_LAYER_READ_TRAPS");
    return on;
}

void BufferCache::LayerArmReadTraps(VAddr address, u64 size) {
    if (!LayerReadTrapsOn() || size == 0) {
        return;
    }
    constexpr u64 Page = 4096;
    const VAddr from = Common::AlignDown(address, Page);
    const VAddr to = Common::AlignUp(address + size, Page);
    std::scoped_lock lk{layer_read_trap_mutex};
    if (layer_read_trapped.Contains(from, to - from)) {
        return;
    }
    layer_read_trapped.ForEachNotInRange(from, to - from, [&](VAddr gap, u64 bytes) {
        BbLayer::WriteTraps::Set(gap, bytes, BbLayer::WriteTraps::VramData, true);
    });
    layer_read_trapped.Add(from, to - from);
}

void BufferCache::LayerQueuePromotion(u64 first, u64 end) {
    // Hashed by the whole range: indexed by its first block alone, ranges starting in the same
    // block (vertex streams of one buffer) took each other's slot, 1 call in 8 walked its blocks
    // again (~18, the module's lock each), ~4% of the draw recording thread. Looked at again
    // each second too: blocks become known data without anything moving (loads, GPU writes).
    struct Memo {
        u64 first = ~0ULL, end = 0, generation = 0;
        u32 second = 0;
    };
    thread_local auto memo = std::make_unique<std::array<Memo, 4096>>(); // see LayerBind
    auto& m = (*memo)[((first * 0x9E3779B97F4A7C15ull) ^ (end * 0xC2B2AE3D27D4EB4Full)) >> 52];
    const u32 second = BbStats::coarse_second.load(std::memory_order_relaxed);
    if (m.first == first && m.end == end && m.generation == layer_generation &&
        m.second == second) {
        return;
    }
    m = {first, end, layer_generation, second};
    if (!GarlicInVramForLayer()) {
        return;
    }
    // And by block: ranges of data the game writes each frame at new addresses (its rings) are
    // new every time, their blocks are not.
    struct BlockMemo {
        u64 block = ~0ULL, generation = 0;
        u32 second = 0;
    };
    thread_local auto block_memo = std::make_unique<std::array<BlockMemo, 4096>>();
    for (u64 block = first; block < end; ++block) {
        auto& b = (*block_memo)[(block * 0x9E3779B97F4A7C15ull) >> 52];
        if (b.block == block && b.generation == layer_generation && b.second == second) {
            continue;
        }
        b = {block, layer_generation, second};
        if (!Layer().AnyValid(block, block + 1) && VramEligible(block)) {
            promote_candidates.Add({block, block + 1});
        }
    }
}

bool BufferCache::IsInVramLayer(VAddr addr, u64 size) const {
    return Layer().Resolve(addr, size).kind == BbLayer::Resolution::Kind::Mirror;
}

void BufferCache::QueueD1ReadPromotion(VAddr addr, u64 size) {
    {
        static std::atomic<u64> promo_cache{0};
        const bool integrated = instance.IsIntegrated();
        const u32 ep = bb_env_cache_epoch();
        const u64 key = (u64(ep) << 2) | (integrated ? 2ull : 0ull) | 1ull;
        const u64 cur = promo_cache.load(std::memory_order_relaxed);
        bool enabled = false;
        if ((cur & ~0x8000000000000000ull) == key) {
            enabled = (cur & 0x8000000000000000ull) != 0;
        } else {
            enabled = DeviceClassEnvOn("BB_DGPU_PROMOTE_VB_MIRRORS", integrated);
            promo_cache.store(key | (enabled ? 0x8000000000000000ull : 0ull),
                              std::memory_order_relaxed);
        }
        if (!enabled) {
            return;
        }
    }
    if (!LayerActive() || !GarlicInVramForLayer() || size == 0 || addr == 0 ||
        size > (u64{256} << 20) || addr > ~u64{0} - size) {
        return;
    }
    const u64 first = addr >> block_shift;
    const u64 end = ((addr + size - 1) >> block_shift) + 1;
    if (first >= end) {
        return;
    }
    const u32 second = BbStats::coarse_second.load(std::memory_order_relaxed);
    const u64 gen = layer_generation.load(std::memory_order_relaxed);
    const u64 sig = ((first * 0x9E3779B97F4A7C15ull) ^ (end * 0xC2B2AE3D27D4EB4Full) ^
                     (gen * 0xBF58476D1CE4E5B9ull) ^ u64(second)) | 1ull;
    auto& slot = d1_promote_memo[(sig >> 32) & (d1_promote_memo.size() - 1)];
    if (slot.load(std::memory_order_relaxed) == sig) {
        return;
    }
    slot.store(sig, std::memory_order_relaxed);

    if (Layer().AllValid(first, end)) {
        const auto mirrors = Layer().MirrorsIn(first << block_shift, end << block_shift);
        if (mirrors.size() >= 2) {
            std::scoped_lock lk{d1_promote_mutex};
            if (d1_merge_ranges.size() < 256) {
                d1_merge_ranges.emplace_back(first, end);
                d1_promote_pending.store(true, std::memory_order_release);
            }
        }
        return;
    }

    boost::container::small_vector<u64, 32> blocks_to_add;
    for (u64 block = first; block < end; ++block) {
        if (Layer().AnyValid(block, block + 1)) {
            continue;
        }
        if (LayerEligible(block) && LayerTrapArmable(block)) {
            blocks_to_add.push_back(block);
        }
    }
    if (blocks_to_add.empty()) {
        return;
    }
    {
        std::scoped_lock lk{d1_promote_mutex};
        for (const u64 block : blocks_to_add) {
            d1_promote_blocks.Add({block, block + 1});
        }
        d1_promote_pending.store(true, std::memory_order_release);
    }
}


void BufferCache::LayerMakeVolatile(const std::vector<u64>& blocks) {
    for (const u64 block : blocks) {
        if (Layer().AnyValid(block, block + 1) || !Layer().ResolveInPlace(block << block_shift, block_size)) {
            continue; // in VRAM already, or not a whole block of a chunk (no source to refresh from)
        }
        // Volatile before the page table entries are rewritten (they keep it in place).
        layer_volatile.Add({block, block + 1});
        LayerPromoteRun(block, block + 1);
        if (!Layer().AnyValid(block, block + 1)) {
            layer_volatile.Subtract(block, block + 1);
        }
    }
}

void BufferCache::LayerRefreshVolatile(VAddr address, u64 size) {
    BbStats::Timer timer{BbStats::t_layer[5]};
    // The binding's bytes in volatile blocks: uploaded from the game's memory by the
    // SynchronizeMemory that follows (as CPU-modified: a GPU copy from its chunk, in stream
    // order). Only reading bindings use them (LayerBind).
    const u64 first = address >> block_shift;
    const u64 end = ((address + size - 1) >> block_shift) + 1;
    layer_volatile.ForEachInRange(first, end, [&](const Interval& iv) {
        const VAddr from = std::max<VAddr>(address, iv.start << block_shift);
        const VAddr to = std::min<VAddr>(address + size, iv.end << block_shift);
        if (from >= to) {
            return;
        }
        memory_tracker->UnmarkRegionAsGpuModified(from, to - from);
        gpu_modified_ranges.Subtract(from, to - from);
        memory_tracker->MarkRegionAsCpuModified(from, to - from);
        layer_volatile_refresh_bytes += to - from;
    });
}

} // namespace VideoCore
