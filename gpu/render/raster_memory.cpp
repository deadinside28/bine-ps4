// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, DMA (fills, copies, GDS reads) and the guest memory events the
// caches follow: CPU writes, write faults, readbacks, GPU mappings.
//
// DMA into memory the GPU uses in place, or whose newest data is in a VRAM copy, is done by the
// GPU in stream order: on the CPU now it would land before earlier draws read
// the old data. Elsewhere (unbound memory: shader code, descriptors the command processor reads)
// the CPU does it in decode order.

#include "render/raster_internal.h"
#include "bbgpu.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_census.h"
#include "memory/chunk_epoch.h"
#include "memory/writer_census.h"
#include "render/v2_ready.h"
#include "render/v2_ready_ce_ring.h"
#include "render/v2_ready_table_traps.h"

namespace Vulkan {

namespace {
using BufferSlice = std::pair<const VideoCore::Buffer*, u64>;

inline auto MakeMappedInterval(VAddr addr, u64 size) {
    return boost::icl::interval<VAddr>::right_open(addr, addr + size);
}

void RecordCpuDmaSideEffects(VAddr dst, u32 num_bytes) {
    BbWriteLog::Note(dst, std::bit_cast<const void*>(dst), num_bytes, BbWriteLog::Dma);
    BbGnmCensus::NoteWrite(dst, num_bytes, BbGnmCensus::Dma);
    if (BbMem::WriterCensus::Enabled()) {
        BbMem::WriterCensus::NoteWrite(
            dst, num_bytes, BBGPU_WRITE_DMA,
            reinterpret_cast<std::uintptr_t>(__builtin_return_address(0)));
    }
}
} // namespace

/// Whether the GPU's view of [address, address + size) is not the game's memory alone: used in
/// place, written by the GPU, or mirrored in VRAM (BB_LAYER_MEMORY).
static bool GpuHolds(VideoCore::BufferCache& cache, VAddr address, u64 size) {
    return cache.IsAnyInPlace(address, size) || cache.IsRegionGpuModified(address, size) ||
           VideoCore::BufferCache::LayerMirrored(address, size);
}

void Rasterizer::FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds,
                            bool wait_ready) {
    const bool cpu_fill = !is_gds && !GpuHolds(buffer_cache, address, num_bytes);
    if (!CanExecuteDmaBeforePendingBatch(address, 0, num_bytes, is_gds, false, cpu_fill)) {
        FlushPendingGameVkSpans();
    }
    DrainDrawPipe();
    ASSERT_MSG(address % 4 == 0 && num_bytes % 4 == 0,
               "FillBuffer address and size must be a multiple of 4 bytes");
    if (!is_gds) {
        BbGnmAdmitContracts::NoteGpuCommandWrite(address, num_bytes);
        // The metadata address is distinct from the attachment's pixel range. A clear must
        // follow earlier draws even when the CPU-only DMA fast path could move the fill.
        if (texture_cache.IsMeta(address)) {
            FlushPendingGameVkSpans();
            scheduler.EndRenderingForMetadataClear();
        }
        const bool meta = texture_cache.ClearMeta(address);
        if (FrameCapture::Active()) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  fill %#llx size %u value %#x meta %u",
                          static_cast<unsigned long long>(address), num_bytes, value, u32(meta));
            FrameCapture::Note(note);
        }
        if (!GpuHolds(buffer_cache, address, num_bytes)) {
            // Ready reads are not enumerated in the legacy in-place range tracker.
            if (wait_ready) {
                WaitForReadyReadsOf(address, num_bytes);
            }
            BbFreeCheck::Check(address, num_bytes, &value, BbFreeCheck::DmaFill);
            // BB_GAME_ASYNC publishers read these tables from the game's threads: the fill and
            // its chunk counters become visible as one write they can check against.
            BbGameAsync::BeginGpuMemWrite();
            u32* words = std::bit_cast<u32*>(address);
            std::fill_n(words, num_bytes / sizeof(u32), value);
            // The GPU thread wrote guest memory that may hold a draw's tables: any snapshot the
            // game's threads published before this is stale (BB_GAME_ASYNC).
            BbMem::ChunkEpoch::Bump(address, num_bytes);
            BbGameAsync::EndGpuMemWrite();
            RecordCpuDmaSideEffects(address, num_bytes);
            NoteAssetWrite(address, num_bytes);
            return;
        }
    }
    if (cpu_fill) {
        FlushPendingGameVkSpans();
    }
    const auto [buffer, offset] = is_gds ? BufferSlice{buffer_cache.GetGdsBuffer(), address}
                                         : buffer_cache.ObtainBuffer(address, num_bytes, true);
    runtime.FillBuffer(buffer, offset, num_bytes, value);
}

bool Rasterizer::DmaMayWriteOnCpu(VAddr dst, u32 num_bytes) {
    // FillBuffer's and CopyBuffer's test.
    return !GpuHolds(buffer_cache, dst, num_bytes);
}

bool Rasterizer::DmaMayCopyOnCpu(VAddr dst, VAddr src, u32 num_bytes) {
    // CopyBuffer's test: on the CPU when neither side is the GPU's: the source not newer in VRAM
    // (BB_LAYER_MEMORY) nor an image's memory.
    return !GpuHolds(buffer_cache, dst, num_bytes) &&
           !buffer_cache.IsRegionGpuModified(src, num_bytes) &&
           !VideoCore::BufferCache::LayerMirrored(src, num_bytes) &&
           !texture_cache.FindImageFromRange(src, num_bytes);
}

void Rasterizer::CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    const bool cpu_copy = !dst_gds && !src_gds && DmaMayCopyOnCpu(dst, src, num_bytes);
    if (!CanExecuteDmaBeforePendingBatch(dst, src, num_bytes, dst_gds, src_gds, cpu_copy)) {
        FlushPendingGameVkSpans();
    }
    DrainDrawPipe();
    if (!dst_gds) {
        BbGnmAdmitContracts::NoteGpuCommandWrite(dst, num_bytes);
    }
    if (!dst_gds && !src_gds && DmaMayCopyOnCpu(dst, src, num_bytes)) {
        WaitForReadyReadsOf(dst, num_bytes);
        BbFreeCheck::Check(dst, num_bytes, std::bit_cast<const void*>(src), BbFreeCheck::DmaCopy);
        // Same as FillBuffer: the copy and the counters of the chunks it covers are published
        // to BB_GAME_ASYNC readers as one in-flight GPU-side write.
        BbGameAsync::BeginGpuMemWrite();
        std::memcpy(std::bit_cast<void*>(dst), std::bit_cast<void*>(src), num_bytes);
        BbMem::ChunkEpoch::Bump(dst, num_bytes);
        BbGameAsync::EndGpuMemWrite();
        RecordCpuDmaSideEffects(dst, num_bytes);
        NoteAssetWrite(dst, num_bytes);
        return;
    }
    if (cpu_copy) {
        FlushPendingGameVkSpans();
    }
    texture_cache.InvalidateMemoryFromGPU(dst, num_bytes);
    auto resolve = [&](VAddr addr, bool for_write, bool gds) -> BufferSlice {
        if (gds) {
            return {buffer_cache.GetGdsBuffer(), addr};
        }
        return buffer_cache.ObtainBuffer(addr, num_bytes, for_write, true);
    };
    const auto [src_buf, src_off] = resolve(src, false, src_gds);
    const auto [dst_buf, dst_off] = resolve(dst, true, dst_gds);
    vk::BufferCopy region{};
    region.srcOffset = src_off;
    region.dstOffset = dst_off;
    region.size = num_bytes;
    runtime.CopyBuffer(src_buf, dst_buf, std::span{&region, 1});
}

bool Rasterizer::InvalidateMemory(VAddr addr, u64 size, bool assume_locks) {
    V2ReadyCeRing::InvalidateRange(addr, size);
    FlushPendingGameVkSpans();
    DrainDrawPipe();
    if (IsMapped(addr, size)) {
        buffer_cache.InvalidateMemory(addr, size, assume_locks);
        texture_cache.InvalidateMemory(addr, size);
        return true;
    }
    return false;
}

void Rasterizer::NoteAssetWrite(VAddr addr, u64 size) {
    const u64 acc = BbGnmCensus::BeginAccounting();
    buffer_cache.NoteAssetWrite(addr, size);
    InvalidateAfterWrite(addr, size);
    BbGnmCensus::EndAccounting(acc, addr, size);
}

void Rasterizer::InvalidateAfterWrite(VAddr addr, u64 size) {
    V2ReadyCeRing::InvalidateRange(addr, size);
    if (!buffer_cache.IsRegionGpuModified(addr, size)) {
        InvalidateMemory(addr, size);
        return;
    }
    DrainDrawPipe();
    buffer_cache.NotePreciseUpload(addr, size);
    texture_cache.InvalidateMemory(addr, size);
}

void Rasterizer::NoteCommandWrite(VAddr addr, const void* data, u64 size, bool recording_thread) {
    V2ReadyCeRing::InvalidateRange(addr, size);
    if (!IsMapped(addr, size)) {
        return;
    }
    BbGnmCensus::NoteWrite(addr, size, BbGnmCensus::Command);
    if (!recording_thread) {
        if (draw_pipe && OnStageA()) {
            DrainDrawPipe();
        } else if (pending_game_vk.active && buffer_cache.WouldUpdateGpuWritten(addr, size)) {
            FlushPendingGameVkSpans();
        }
    }
    buffer_cache.DropShadows(addr, size);
    const std::span<const u8> bytes{static_cast<const u8*>(data), size};
    if (!buffer_cache.UpdateGpuWritten(addr, bytes)) {
        buffer_cache.InvalidateMemory(addr, size, recording_thread);
    }
    texture_cache.InvalidateMemory(addr, size);
}

void Rasterizer::OnCpuWrite(VAddr addr, u64 size) {
    V2ReadyTableTraps::BeforeAnnouncedWrite(*this, addr, size);
    const u64 census_acc = BbGnmCensus::BeginAccounting();
    BbStats::cpu_write_notes.fetch_add(1, std::memory_order_relaxed);
    BbStats::cpu_write_note_bytes.fetch_add(size, std::memory_order_relaxed);
    if (IsMapped(addr, size)) {
        buffer_cache.NoteCpuWriteRange(addr, size);
        InvalidateAfterWrite(addr, size);
    }
    BbGnmCensus::EndAccounting(census_acc, addr, size);
}

bool Rasterizer::OnWriteFault(VAddr addr, bool assume_locks, u64 guest_rip) {
    const u64 census_acc = BbGnmCensus::BeginAccounting();
    DrainDrawPipe();
    const bool fault_hit = InvalidateMemory(addr, 8, assume_locks);
    if (fault_hit) {
        BbGnmCensus::NoteWrite(addr, 8, BbGnmCensus::Direct);
        buffer_cache.ExtendWriteFault(addr, guest_rip);
    }
    BbGnmCensus::EndAccounting(census_acc, addr, 8);
    return fault_hit;
}

bool Rasterizer::ReadMemory(VAddr addr, u64 size, bool assume_locks) {
    DrainDrawPipe();
    const bool mapped = IsMapped(addr, size);
    if (mapped) {
        buffer_cache.ReadMemory(addr, size, false, assume_locks);
    }
    return mapped;
}

void Rasterizer::ProcessDownloadImages() {
    // Write-backs wait for the GPU: never on a pass worker (a label goes into a pass only when
    // none are queued, PassTasks::RunsInPass; one queued meanwhile goes with the next label).
    if (DrawPipe::InPassWorker()) {
        return;
    }
    DrainDrawPipe();
    texture_cache.ProcessDownloadImages();
}

bool Rasterizer::IsMapped(VAddr addr, u64 size) {
    if (!size) {
        return false;
    }
    const u64 max_addr = std::numeric_limits<VAddr>::max();
    if (addr > max_addr - size) {
        return false;
    }
    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    const auto span = boost::icl::interval<VAddr>::right_open(addr, addr + size);
    return boost::icl::contains(mapped_ranges, span);
}

void Rasterizer::MapMemory(VAddr addr, u64 size) {
    if (size) {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges += boost::icl::interval<VAddr>::right_open(addr, addr + size);
    }
    buffer_cache.LayerNoteReadyMap(addr, size);
}

void Rasterizer::UnmapMemory(VAddr addr, u64 size) {
    buffer_cache.UnmapInPlace(addr, size);
    V2Ready::NotePageTableUnmapped();
    buffer_cache.DropTwins(addr, size);
    DrainDrawPipe();
    buffer_cache.InvalidateMemory(addr, size);
    texture_cache.UnmapMemory(addr, size);
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges -= boost::icl::interval<VAddr>::right_open(addr, addr + size);
    }
}

} // namespace Vulkan
