// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/runtime.h"
#include "common/alignment.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <atomic>
#include <bit>

#include <boost/container/small_vector.hpp>
#include <vulkan/vulkan_format_traits.hpp>

#include "bbport_toggles.h"
#include "render/game_vk_prep_arena.h"
#include "render/gcn_to_vk.h"
#include "render/settled_census.h"
#include "render/vk_gpu_profiler.h"
#include "textures/blitter.h"
#include "upscale/vk_scene_resolution.h"
#include "vulkan/instance.h"
#include "render/scheduler.h"

namespace Vulkan {

namespace {

using Stage = vk::PipelineStageFlagBits2;
using AccessBit = vk::AccessFlagBits2;
using Layout = vk::ImageLayout;

constexpr vk::AccessFlags2 ReadAccesses =
    AccessBit::eIndexRead | AccessBit::eVertexAttributeRead | AccessBit::eUniformRead |
    AccessBit::eShaderRead | AccessBit::eColorAttachmentRead |
    AccessBit::eDepthStencilAttachmentRead | AccessBit::eTransferRead | AccessBit::eMemoryRead;
constexpr vk::AccessFlags2 WriteAccesses =
    AccessBit::eShaderWrite | AccessBit::eColorAttachmentWrite |
    AccessBit::eDepthStencilAttachmentWrite | AccessBit::eTransferWrite | AccessBit::eMemoryWrite |
    AccessBit::eTransformFeedbackWriteEXT;

/// BB_VK_GAME_SECONDARIES: a transfer, fill, upload or clear entered from inside a secondary
/// capture. The refusal it is part of runs before any command or host-state change, so the pass
/// is replayed inline whole; the print (at most eight, with the caller) proves in the run's log
/// that nothing else reaches the GPU from a dead capture.
void NoteSecondaryRefusal(const char* bine_what, void* bine_caller) {
    static std::atomic<u32> bine_printed{0};
    if (bine_printed.fetch_add(1, std::memory_order_relaxed) < 8) {
        std::printf("Secondary capture: %s refused from %p (the pass replays inline)\n",
                    bine_what, bine_caller);
    }
}

/// The Vulkan image type of a GCN one (1D, 2D or 3D).
vk::ImageType DimensionOf(Gcn::ImageType type) noexcept {
    switch (type) {
    case Gcn::ImageType::Color1D:
    case Gcn::ImageType::Color1DArray:
        return vk::ImageType::e1D;
    case Gcn::ImageType::Color2D:
    case Gcn::ImageType::Color2DMsaa:
    case Gcn::ImageType::Color2DArray:
        return vk::ImageType::e2D;
    case Gcn::ImageType::Color3D:
        return vk::ImageType::e3D;
    default:
        UNREACHABLE_MSG("image type {}", u32(type));
    }
}

/// Layer counts for a copy that Vulkan accepts: 3D images have one; same types copy the same
/// number; between 2D and 3D the 2D layers match the 3D depth.
std::pair<u32, u32> CopyLayers(const VideoCore::ImageInfo& src, const VideoCore::ImageInfo& dst,
                               u32 depth) {
    const auto src_type = DimensionOf(src.type);
    const auto dst_type = DimensionOf(dst.type);
    u32 src_layers = src_type == vk::ImageType::e3D ? 1 : src.resources.layers;
    u32 dst_layers = dst_type == vk::ImageType::e3D ? 1 : dst.resources.layers;
    if (src_type == dst_type) {
        src_layers = dst_layers = std::min(src_layers, dst_layers);
    } else if (src_type == vk::ImageType::e2D && dst_type == vk::ImageType::e3D) {
        src_layers = depth;
    } else if (src_type == vk::ImageType::e3D && dst_type == vk::ImageType::e2D) {
        dst_layers = depth;
    }
    return {src_layers, dst_layers};
}

/// The bytes of the buffer a buffer <-> image copy reaches (from its offset).
u32 BufferImageCopySize(const vk::BufferImageCopy& copy, vk::Format format) {
    const u32 row_length = copy.bufferRowLength ? copy.bufferRowLength : copy.imageExtent.width;
    const u32 height = copy.bufferImageHeight ? copy.bufferImageHeight : copy.imageExtent.height;
    const auto block = vk::blockExtent(format);
    const u32 block_size = vk::blockSize(format);
    const u32 row_pitch = (row_length / block[0]) * block_size;
    const u32 slice_pitch = (height / block[1]) * row_pitch;
    const u32 width_blocks = (copy.imageExtent.width + block[0] - 1) / block[0];
    const u32 height_blocks = (copy.imageExtent.height + block[1] - 1) / block[1];
    const u32 slices = copy.imageExtent.depth * copy.imageSubresource.layerCount;
    return (slices - 1) * slice_pitch + (height_blocks - 1) * row_pitch + width_blocks * block_size;
}

/// The written image now holds what the source holds (or new GPU data) and no stale upload.
void MarkCopied(VideoCore::Image* dst, VideoCore::ImageFlagBits modified) {
    dst->Content().flags |= modified;
    dst->Content().flags &= ~VideoCore::ImageFlagBits::Dirty;
}

/// BB_INTERNAL_CRUMBS: the size a transfer's crumb names; the sum costs nothing while the flag
/// is off (one static check), and a hang in a copy with a wrong size is what the crumb is for.
u64 CrumbBufferBytes(std::span<const vk::BufferCopy> copies) {
    if (!Breadcrumbs::InternalCrumbsEnabled()) {
        return 0;
    }
    u64 total = 0;
    for (const auto& copy : copies) {
        total += copy.size;
    }
    return total;
}

u64 CrumbImageBytes(std::span<const vk::BufferImageCopy> copies, vk::Format format) {
    if (!Breadcrumbs::InternalCrumbsEnabled()) {
        return 0;
    }
    u64 total = 0;
    for (const auto& copy : copies) {
        total += BufferImageCopySize(copy, format);
    }
    return total;
}

} // namespace

Runtime::Runtime(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_},
      blitter{std::make_unique<VideoCore::ImageBlitter>(instance_, scheduler_)},
      staging_pool{instance_, scheduler_} {}

Runtime::~Runtime() = default;

void Runtime::TickFrame() {
    staging_pool.TickFrame();
}

bool Runtime::IsBufferAccessed(const VideoCore::Buffer* buffer, u64 offset, u64 size,
                               bool check_read) {
    if (B().global_write || (check_read && B().global_read)) {
        return true; // a paged access has no range with which to exclude this RAW/WAR hazard
    }
    if (!check_read && !bool(B().pending_writes)) {
        return false;
    }
    if (size == 0) {
        return false;
    }
    const u64 id = reinterpret_cast<u64>(buffer);
    const u64 last = offset + size - 1;
    return B().accesses.Overlaps(id, offset, last, AccessTracker::Kind::Write) ||
           (check_read && B().accesses.Overlaps(id, offset, last, AccessTracker::Kind::Read));
}

void Runtime::AccessBuffer(const VideoCore::Buffer* buffer, u64 offset, u64 size,
                           vk::PipelineStageFlags2 stage, vk::AccessFlags2 access) {
    B().copy_batch.Reset();
    const u64 id = reinterpret_cast<u64>(buffer);
    u64 first = offset;
    u64 last = offset + size - 1;
    if (access & WriteAccesses) {
        B().accesses.Insert(id, first, last, AccessTracker::Kind::Write);
        B().unknown_write = true;
    }
    if (access & ReadAccesses) {
        // Reads as they are: at 4 KiB granularity (to join neighbouring ring allocations) a write
        // next to a read in the same page waited for a barrier. inFAMOUS Second Son: 518 small
        // dispatches a frame writing next to each other's reads, a barrier each (1.8 ms of GPU);
        // Bloodborne 156 -> 165 FPS (PC) without them. Toggle bit 2048: the 4 KiB pages again.
        if (BbToggle::Disabled(BbToggle::CoarseReadTracking)) {
            first &= ~u64{0xFFF};
            last |= 0xFFF;
        }
        B().accesses.Insert(id, first, last, AccessTracker::Kind::Read);
    }
    B().pending_stages |= stage;
    B().pending_writes |= access & WriteAccesses;
    if ((access & AccessBit::eTransferWrite) && buffer != nullptr && buffer->CpuAddr() != 0) {
        GameVkDirect::NotePrepTransferDirty();
    }
}

void Runtime::AccessGuestBuffer(const VideoCore::Buffer* buffer, u64 offset, u64 size,
                                vk::PipelineStageFlags2 stage, vk::AccessFlags2 access,
                                VAddr guest) {
    const bool unknown = B().unknown_write;
    AccessBuffer(buffer, offset, size, stage, access);
    if ((access & ReadAccesses) && size != 0) {
        B().guest_reads.Insert(0, guest, guest + size - 1, AccessTracker::Kind::Read);
    }
    if (access & WriteAccesses) {
        B().unknown_write = unknown;
        B().guest_writes.Insert(0, guest, guest + size - 1, AccessTracker::Kind::Write);
    }
}

bool Runtime::PagedReadNeedsBarrier(VAddr address, u64 size) const {
    static const bool precise = !bb_env_off("BB_PAGED_READ_RANGES");
    if (!precise) {
        return HasPendingWrites();
    }
    return B().global_write || B().unknown_write ||
           (size != 0 &&
            B().guest_writes.Overlaps(0, address, address + size - 1, AccessTracker::Kind::Write));
}

void Runtime::AccessGlobal(vk::PipelineStageFlags2 stage, vk::AccessFlags2 access) {
    B().copy_batch.Reset();
    B().pending_stages |= stage;
    if (access & AccessBit::eShaderRead) {
        B().global_read = true;
    }
    if (access & AccessBit::eShaderWrite) {
        B().pending_writes |= AccessBit::eShaderWrite;
        B().global_write = true;
    }
}

void Runtime::FlushBarriers() {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    BeforeImageAccess();
    const bool memory = bool(B().pending_stages);
    if (!memory && B().image_barriers.empty()) {
        return;
    }
    if (SettledCensus::Enabled()) {
        SettledCensus::OnFlush();
    }
    if (tls_log_next_flush) [[unlikely]] {
        tls_log_next_flush = false;
        static u32 told = 0;
        if (told++ < 12) {
            std::printf("Barrier after dispatch: memory %d, %zu image barriers\n", int(memory),
                        B().image_barriers.size());
            for (const auto& b : B().image_barriers) {
                std::printf("  image %p aspect %#x levels %u+%u layers %u+%u %s -> %s\n",
                            static_cast<void*>(VkImage(b.image)), u32(b.subresourceRange.aspectMask),
                            b.subresourceRange.baseMipLevel, b.subresourceRange.levelCount,
                            b.subresourceRange.baseArrayLayer, b.subresourceRange.layerCount,
                            vk::to_string(b.oldLayout).c_str(), vk::to_string(b.newLayout).c_str());
            }
        }
    }
    static const bool trace = bb_env_on("BB_PASS_BREAK_TRACE");
    const bool was_rendering = scheduler.IsRendering();
    scheduler.EndRendering();
    if (trace && was_rendering) {
        scheduler.SetPassEndCaller(__builtin_return_address(0));
        static std::atomic<u64> with_memory{0}, images_only{0};
        if ((memory ? with_memory : images_only).fetch_add(1) % 20000 == 0) {
            std::printf("FlushBarriers in a pass: %llu with memory (writes %#llx from stages %#llx), %llu images only\n",
                        (unsigned long long)with_memory.load(), (unsigned long long)u64(B().pending_writes),
                        (unsigned long long)u64(B().pending_stages), (unsigned long long)images_only.load());
        }
    }
    static const bool narrow_barriers = !bb_env_off("BB_BARRIER_NARROW");
    vk::PipelineStageFlags2 dst_stage = Stage::eAllCommands;
    vk::AccessFlags2 dst_access = AccessBit::eMemoryRead | AccessBit::eMemoryWrite;
    if (narrow_barriers && memory) {
        if (!B().pending_writes) {
            // Read-only WAR dependency: execution barrier suffices without L1/L2 cache
            // invalidation (saves redundant cache flushes on image-only pass transitions).
            dst_access = {};
        } else if (B().pending_stages == Stage::eComputeShader &&
                   B().pending_writes == AccessBit::eShaderWrite) {
            // Compute shader buffer writes do not write color/depth attachments (storage images
            // emit their own ImageMemoryBarrier2); avoid eMemoryRead|Write attachment flushes.
            dst_access = AccessBit::eShaderRead | AccessBit::eShaderWrite |
                         AccessBit::eUniformRead | AccessBit::eVertexAttributeRead |
                         AccessBit::eIndexRead | AccessBit::eIndirectCommandRead |
                         AccessBit::eTransferRead | AccessBit::eTransferWrite;
        }
    }
    scheduler.RecordInternal("barriers", 0, [barrier = vk::MemoryBarrier2{
                          .srcStageMask = B().pending_stages,
                          .srcAccessMask = B().pending_writes,
                          .dstStageMask = dst_stage,
                          .dstAccessMask = dst_access,
                      },
                      memory,
                      images = scheduler.RecordData(std::span<const vk::ImageMemoryBarrier2>(
                          B().image_barriers.data(), B().image_barriers.size()))](vk::CommandBuffer cmdbuf) {
        cmdbuf.pipelineBarrier2({
            .memoryBarrierCount = memory ? 1u : 0u,
            .pMemoryBarriers = &barrier,
            .imageMemoryBarrierCount = u32(images.size()),
            .pImageMemoryBarriers = images.data(),
        });
    });
    if (tls_barriers == nullptr && memory && (B().pending_writes & AccessBit::eTransferWrite)) {
        if (!GameVkDirect::PrepTransferDirty()) {
            prelude_transfer_dirty = false;
        }
        if (!prelude_transfer_dirty) {
            GameVkDirect::ClearPrepTransferDirty();
        }
    }
    B().pending_stages = {};
    B().pending_writes = {};
    B().image_barriers.clear();
    B().accesses.Clear();
    B().guest_writes.Clear();
    B().guest_reads.Clear();
    B().global_write = false;
    B().global_read = false;
    B().unknown_write = false;
    B().copy_batch.Reset();
}

bool Runtime::Transit(VideoCore::Image* image, vk::ImageLayout dst_layout,
                      vk::PipelineStageFlags2 dst_stage, vk::AccessFlags2 dst_access,
                      std::optional<VideoCore::SubresourceRange> range,
                      std::source_location caller) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return false;
    }
    BeforeImageAccess();
    if (scene_targets) {
        scene_targets->NativeAccess(*image, dst_access, caller);
    }
    const size_t before = B().image_barriers.size();
    image->GetBarriers(B().image_barriers, dst_layout, dst_access, dst_stage, range);
    const bool transitioned = B().image_barriers.size() != before;
    if (transitioned && SettledCensus::Enabled()) {
        SettledCensus::OnTransit();
    }
    return transitioned;
}

Runtime::TransferMark::TransferMark(Runtime& runtime, const char* what,
                                    const VideoCore::Image& image) {
    profiler = GpuProfiler::Get();
    if (!profiler || !profiler->Records(&runtime.scheduler)) {
        profiler = nullptr;
        return;
    }
    resume = profiler->Current();
    const auto& info = image.info;
    const u64 key = (u64(reinterpret_cast<uintptr_t>(what)) << 20) ^
                    (u64(info.pixel_format) << 40) ^ (u64(info.size.width) << 16) ^
                    info.size.height ^ 0x7A5Full;
    profiler->Mark(key, [&] {
        return fmt::format("{} {} {}x{}", what, vk::to_string(info.pixel_format),
                           info.size.width, info.size.height);
    });
}

Runtime::TransferMark::~TransferMark() {
    if (profiler && resume) {
        profiler->Resume(resume);
    }
}

void Runtime::CopyBuffer(const VideoCore::Buffer* src, const VideoCore::Buffer* dst,
                         std::span<const vk::BufferCopy> copies) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("CopyBuffer", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    scheduler.EndRendering();
    // Many regions (HLE copy shaders) are tracked as one bounding range per buffer:
    // conservative for barriers, and two lookups instead of two per region.
    const bool bounded = copies.size() > 4;
    u64 src_min = ~0ULL, src_max = 0, dst_min = ~0ULL, dst_max = 0;
    bool needs_flush = false;
    for (const auto& copy : copies) {
        if (bounded) {
            src_min = std::min<u64>(src_min, copy.srcOffset);
            src_max = std::max<u64>(src_max, copy.srcOffset + copy.size);
            dst_min = std::min<u64>(dst_min, copy.dstOffset);
            dst_max = std::max<u64>(dst_max, copy.dstOffset + copy.size);
        } else {
            needs_flush = needs_flush || IsBufferAccessed(src, copy.srcOffset, copy.size) ||
                          IsBufferAccessed(dst, copy.dstOffset, copy.size, true);
        }
    }
    if (bounded) {
        needs_flush = IsBufferAccessed(src, src_min, src_max - src_min) ||
                      IsBufferAccessed(dst, dst_min, dst_max - dst_min, true);
    }
    // BB_GPU_PROFILE: buffer copies get a mark of their own (by size class), as image transfers.
    GpuProfiler* profiler = GpuProfiler::Get();
    u64 resume = 0;
    if (profiler && profiler->Records(&scheduler)) {
        u64 total = 0;
        for (const auto& copy : copies) {
            total += copy.size;
        }
        const u32 log2 = total ? u32(std::bit_width(total) - 1) : 0;
        resume = profiler->Current();
        profiler->Mark(0xB0FC'0000ull + log2, [log2] {
            return fmt::format("buffer copy, {} KiB class", (1ull << log2) >> 10);
        });
    }
    if (needs_flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("buffer copy", CrumbBufferBytes(copies),
                            [src = src->Handle(), dst = dst->Handle(),
                      regions = scheduler.RecordData(copies)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyBuffer(src, dst, u32(regions.size()), regions.data());
    });
    if (resume) {
        profiler->Resume(resume);
    }
    if (bounded) {
        AccessBuffer(src, src_min, src_max - src_min, Stage::eCopy, AccessBit::eTransferRead);
        AccessBuffer(dst, dst_min, dst_max - dst_min, Stage::eCopy, AccessBit::eTransferWrite);
        return;
    }
    for (const auto& copy : copies) {
        AccessBuffer(src, copy.srcOffset, copy.size, Stage::eCopy, AccessBit::eTransferRead);
        AccessBuffer(dst, copy.dstOffset, copy.size, Stage::eCopy, AccessBit::eTransferWrite);
    }
}

bool Runtime::PreludePassCurrent() {
    if (!Scheduler::PassPreludeEnabled() || !scheduler.PreludeOpen() || tls_barriers != nullptr) {
        return false;
    }
    if (const u64 serial = scheduler.RenderPassSerial(); serial != prelude_pass_serial) {
        prelude_pass_serial = serial;
        prelude_writes.clear();
        prelude_reads.clear();
        prelude_guest_writes.clear();
        prelude_guest_reads.clear();
    }
    return true;
}

bool Runtime::PreludeOverlaps(const VideoCore::Buffer* buffer, u64 offset, u64 size,
                              bool reads) const {
    const auto overlaps = [&](const std::vector<PreludeWrite>& ranges) {
        return std::ranges::any_of(ranges, [&](const PreludeWrite& range) {
            return range.buffer == buffer && offset < range.offset + range.size &&
                   range.offset < offset + size;
        });
    };
    return overlaps(prelude_writes) || (reads && overlaps(prelude_reads));
}

bool Runtime::TakePreludeWrite(const VideoCore::Buffer* dst, u64 offset, u64 size) {
    if (!PreludePassCurrent()) {
        return false;
    }
    // A paged binding read some range of the game's memory: it may be this one.
    if (B().global_read || IsBufferAccessed(dst, offset, size, true) ||
        PreludeOverlaps(dst, offset, size, true)) {
        return false;
    }
    // The same memory bound through another buffer (by the game's address).
    if (const VAddr guest = dst->CpuAddr(); guest != 0 && size != 0) {
        const u64 address = guest + offset;
        const auto in = [&](const std::vector<std::pair<u64, u64>>& list) {
            return std::ranges::any_of(list, [&](const auto& range) {
                return address < range.first + range.second && range.first < address + size;
            });
        };
        if (B().guest_writes.Overlaps(0, address, address + size - 1, AccessTracker::Kind::Write) ||
            B().guest_reads.Overlaps(0, address, address + size - 1, AccessTracker::Kind::Read) ||
            in(prelude_guest_writes) || in(prelude_guest_reads)) {
            return false;
        }
        prelude_guest_writes.emplace_back(address, size);
    }
    prelude_writes.push_back({dst, offset, size});
    return true;
}

bool Runtime::TakePreludeRanges(std::span<const PreludeRange> ranges) {
    if (!PreludePassCurrent() || B().global_write) {
        return false;
    }
    for (const auto& range : ranges) {
        if (range.buffer == nullptr) {
            return false; // a paged binding: its range is not known
        }
        const bool clash =
            range.write ? B().global_read ||
                              IsBufferAccessed(range.buffer, range.offset, range.size, true) ||
                              PreludeOverlaps(range.buffer, range.offset, range.size, true)
                        : IsBufferAccessed(range.buffer, range.offset, range.size, false) ||
                              PreludeOverlaps(range.buffer, range.offset, range.size, false);
        if (clash) {
            return false;
        }
    }
    for (const auto& range : ranges) {
        (range.write ? prelude_writes : prelude_reads)
            .push_back({range.buffer, range.offset, range.size});
    }
    return true;
}

void Runtime::FillBuffer(const VideoCore::Buffer* dst, u64 offset, u64 size, u32 value) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("FillBuffer", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    // BB_PASS_PRELUDE: before the open pass, which then goes on (its later draws see the fill
    // through the prelude's barrier; nothing it recorded so far touched the range).
    // BB_INTERNAL_CRUMBS: left unnamed: the fill is recorded where the pass begins, so a crumb
    // noted now would be marked inside the pass and name a different gap (a rare path).
    if (TakePreludeWrite(dst, offset, size) &&
        scheduler.RecordBeforePass([dst = dst->Handle(), offset, size, value](vk::CommandBuffer cmdbuf) {
            cmdbuf.fillBuffer(dst, offset, size, value);
        })) {
        if (dst != nullptr && dst->CpuAddr() != 0) {
            prelude_transfer_dirty = true;
            GameVkDirect::NotePrepTransferDirty();
        }
        return;
    }
    scheduler.EndRendering();
    if (IsBufferAccessed(dst, offset, size, true)) {
        FlushBarriers();
    }
    scheduler.RecordInternal("buffer fill", size, [dst = dst->Handle(), offset, size, value](vk::CommandBuffer cmdbuf) {
        cmdbuf.fillBuffer(dst, offset, size, value);
    });
    AccessBuffer(dst, offset, size, Stage::eClear, AccessBit::eTransferWrite);
}

void Runtime::CopyFromGuestChunk(vk::Buffer src, const VideoCore::Buffer* dst,
                                 std::span<const vk::BufferCopy> copies) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("CopyFromGuestChunk", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (copies.empty()) {
        return;
    }
    scheduler.EndRendering();
    const bool needs_flush = std::ranges::any_of(copies, [&](const vk::BufferCopy& copy) {
        return IsBufferAccessed(dst, copy.dstOffset, copy.size, true);
    });
    if (needs_flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("guest chunk copy", CrumbBufferBytes(copies),
                            [src, dst = dst->Handle(),
                      regions = scheduler.RecordData(copies)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyBuffer(src, dst, u32(regions.size()), regions.data());
    });
    for (const auto& copy : copies) {
        AccessBuffer(dst, copy.dstOffset, copy.size, Stage::eCopy, AccessBit::eTransferWrite);
    }
}

void Runtime::UpdateBuffer(const VideoCore::Buffer* dst, u64 offset, std::span<const u8> data) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("UpdateBuffer", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (data.empty()) {
        return;
    }
    scheduler.EndRendering();
    if (IsBufferAccessed(dst, offset, data.size(), true)) {
        FlushBarriers();
    }
    constexpr size_t Piece = 32 * 1024; // vkCmdUpdateBuffer takes 64 KiB at most
    for (size_t at = 0; at < data.size(); at += Piece) {
        const auto piece = data.subspan(at, std::min(Piece, data.size() - at));
        scheduler.RecordInternal("buffer update", piece.size_bytes(),
                                [dst = dst->Handle(), to = offset + at,
                          bytes = scheduler.RecordData(piece)](vk::CommandBuffer cmdbuf) {
            cmdbuf.updateBuffer(dst, to, bytes.size_bytes(), bytes.data());
        });
    }
    AccessBuffer(dst, offset, data.size(), Stage::eClear, AccessBit::eTransferWrite);
}

void Runtime::UploadImage(VideoCore::Image* dst, const VideoCore::Buffer* src,
                          std::span<const vk::BufferImageCopy> copies, vk::Format format) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("UploadImage", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (format == vk::Format::eUndefined) {
        format = dst->info.pixel_format;
    }
    SetBackingSamples(dst, dst->info.num_samples, false);
    scheduler.EndRendering();
    const TransferMark mark{*this, "image upload", *dst};
    bool needs_flush =
        Transit(dst, Layout::eTransferDstOptimal, Stage::eCopy, AccessBit::eTransferWrite);
    for (const auto& copy : copies) {
        needs_flush = needs_flush ||
                      IsBufferAccessed(src, copy.bufferOffset, BufferImageCopySize(copy, format));
    }
    if (needs_flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("image upload", CrumbImageBytes(copies, format),
                            [src = src->Handle(), image = dst->GetImage(),
                      regions = scheduler.RecordData(copies)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyBufferToImage(src, image, Layout::eTransferDstOptimal, u32(regions.size()),
                                 regions.data());
    });
    for (const auto& copy : copies) {
        AccessBuffer(src, copy.bufferOffset, BufferImageCopySize(copy, format), Stage::eCopy,
                     AccessBit::eTransferRead);
    }
    dst->Content().flags &= ~VideoCore::ImageFlagBits::Dirty;
}

void Runtime::DownloadImage(VideoCore::Image* src, const VideoCore::Buffer* dst,
                            std::span<const vk::BufferImageCopy> copies) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("DownloadImage", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    SetBackingSamples(src, src->info.num_samples);
    scheduler.EndRendering();
    const TransferMark mark{*this, "image download", *src};
    bool needs_flush =
        Transit(src, Layout::eTransferSrcOptimal, Stage::eCopy, AccessBit::eTransferRead);
    for (const auto& copy : copies) {
        needs_flush = needs_flush ||
                      IsBufferAccessed(dst, copy.bufferOffset,
                                       BufferImageCopySize(copy, src->info.pixel_format), true);
    }
    if (needs_flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("image download", CrumbImageBytes(copies, src->info.pixel_format),
                            [image = src->GetImage(), dst = dst->Handle(),
                      regions = scheduler.RecordData(copies)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyImageToBuffer(image, Layout::eTransferSrcOptimal, dst, u32(regions.size()),
                                 regions.data());
    });
    for (const auto& copy : copies) {
        AccessBuffer(dst, copy.bufferOffset, BufferImageCopySize(copy, src->info.pixel_format),
                     Stage::eCopy, AccessBit::eTransferWrite);
    }
}

void Runtime::PrepareTransfer(VideoCore::Image* src, VideoCore::Image* dst,
                              vk::PipelineStageFlags2 stage, bool extra_flush) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    scheduler.EndRendering();
    bool needs_flush = Transit(src, Layout::eTransferSrcOptimal, stage, AccessBit::eTransferRead);
    needs_flush |= Transit(dst, Layout::eTransferDstOptimal, stage, AccessBit::eTransferWrite);
    if (needs_flush || extra_flush) {
        FlushBarriers();
    }
}

void Runtime::CopyImageRegions(VideoCore::Image* src, VideoCore::Image* dst,
                               std::span<const vk::ImageCopy> regions) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    scheduler.RecordInternal("image copy", 0,
                            [src = src->GetImage(), dst = dst->GetImage(),
                      regions = scheduler.RecordData(regions)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyImage(src, Layout::eTransferSrcOptimal, dst, Layout::eTransferDstOptimal,
                         u32(regions.size()), regions.data());
    });
}

void Runtime::CopyImage(VideoCore::Image* src, VideoCore::Image* dst) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (src->info.pixel_format != dst->info.pixel_format) {
        LOG_DEBUG(Render_Vulkan, "image copy between formats {} and {}",
                  vk::to_string(src->info.pixel_format), vk::to_string(dst->info.pixel_format));
    }
    SetBackingSamples(dst, dst->info.num_samples, false);
    SetBackingSamples(src, src->info.num_samples);

    const auto src_type = DimensionOf(src->info.type);
    const auto dst_type = DimensionOf(dst->info.type);
    const vk::ImageAspectFlags src_aspect = src->aspect_mask & ~vk::ImageAspectFlagBits::eStencil;
    const vk::ImageAspectFlags dst_aspect = dst->aspect_mask & ~vk::ImageAspectFlagBits::eStencil;
    const u32 depth =
        dst->info.type == Gcn::ImageType::Color3D ? dst->info.size.depth : src->info.size.depth;
    const u32 levels = std::min(src->info.resources.levels, dst->info.resources.levels);
    boost::container::small_vector<vk::ImageCopy, 16> regions;
    for (u32 mip = 0; mip < levels; ++mip) {
        const u32 width = std::max(src->info.size.width >> mip, 1u);
        const u32 height = std::max(src->info.size.height >> mip, 1u);
        const u32 mip_depth = std::max(depth >> mip, 1u);
        auto [src_layers, dst_layers] = CopyLayers(src->info, dst->info, mip_depth);
        u32 extent_depth = 1;
        if (src_type == vk::ImageType::e2D && dst_type == vk::ImageType::e3D) {
            extent_depth = src_layers; // 2D layers into depth slices
        } else if (src_type == vk::ImageType::e3D && dst_type == vk::ImageType::e2D) {
            extent_depth = dst_layers;
        } else if (src_type == vk::ImageType::e3D) {
            src_layers = dst_layers = 1;
            extent_depth = mip_depth;
        } else {
            src_layers = dst_layers = std::min(src_layers, dst_layers);
        }
        regions.push_back({
            .srcSubresource = {src_aspect, mip, 0, src_layers},
            .dstSubresource = {dst_aspect, mip, 0, dst_layers},
            .extent = {width, height, extent_depth},
        });
    }
    PrepareTransfer(src, dst, Stage::eCopy);
    CopyImageRegions(src, dst, regions);
    MarkCopied(dst, src->Content().flags & VideoCore::ImageFlagBits::GpuModified);
}

void Runtime::CopyImageThroughBuffer(VideoCore::Image* src, VideoCore::Image* dst,
                                     const VideoCore::Buffer* buffer, u64 offset) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    ASSERT(src->info.resources.layers == dst->info.resources.layers &&
           std::min(src->info.resources.levels, dst->info.resources.levels) == 1);
    SetBackingSamples(dst, dst->info.num_samples, false);
    SetBackingSamples(src, src->info.num_samples);
    vk::BufferImageCopy download{
        .bufferOffset = offset,
        .imageSubresource = {src->aspect_mask & ~vk::ImageAspectFlagBits::eStencil, 0, 0,
                             src->info.resources.layers},
        .imageExtent = {src->info.size.width, src->info.size.height, src->info.size.depth},
    };
    const u32 size = BufferImageCopySize(download, src->info.pixel_format);
    PrepareTransfer(src, dst, Stage::eCopy, IsBufferAccessed(buffer, offset, size, true));
    vk::BufferImageCopy upload = download;
    upload.imageSubresource.aspectMask = dst->aspect_mask & ~vk::ImageAspectFlagBits::eStencil;
    scheduler.RecordInternal("image copy through buffer", size,
                            [src = src->GetImage(), dst = dst->GetImage(), buffer = buffer->Handle(),
                      download, upload](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyImageToBuffer(src, Layout::eTransferSrcOptimal, buffer, download);
        const vk::MemoryBarrier2 written{
            .srcStageMask = Stage::eCopy,
            .srcAccessMask = AccessBit::eTransferWrite,
            .dstStageMask = Stage::eCopy,
            .dstAccessMask = AccessBit::eTransferRead,
        };
        cmdbuf.pipelineBarrier2({
            .dependencyFlags = vk::DependencyFlagBits::eByRegion,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &written,
        });
        cmdbuf.copyBufferToImage(buffer, dst, Layout::eTransferDstOptimal, upload);
    });
    AccessBuffer(buffer, offset, size, Stage::eCopy,
                 AccessBit::eTransferWrite | AccessBit::eTransferRead);
    MarkCopied(dst, src->Content().flags & VideoCore::ImageFlagBits::GpuModified);
}

void Runtime::CopyMip(VideoCore::Image* src, VideoCore::Image* dst, u32 mip, u32 slice) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    const u32 dst_shift = dst->info.props.is_block ? 2 : 0;
    const u32 src_shift = src->info.props.is_block ? 2 : 0;
    ASSERT(std::max(dst->info.size.width >> (mip + dst_shift), 1u) ==
           (src->info.size.width >> src_shift));
    ASSERT(std::max(dst->info.size.height >> (mip + dst_shift), 1u) ==
           (src->info.size.height >> src_shift));
    ASSERT(std::max(dst->info.mips_layout[mip].pitch >> dst_shift, 1u) ==
           (src->info.pitch >> src_shift));
    const auto [src_layers, dst_layers] = CopyLayers(src->info, dst->info, src->info.size.depth);
    const vk::ImageCopy region{
        .srcSubresource = {src->aspect_mask, 0, 0, src_layers},
        .dstSubresource = {src->aspect_mask, mip, slice, dst_layers},
        .extent = {src->info.size.width, src->info.size.height, src->info.size.depth},
    };
    SetBackingSamples(dst, dst->info.num_samples);
    SetBackingSamples(src, src->info.num_samples);
    PrepareTransfer(src, dst, Stage::eCopy);
    CopyImageRegions(src, dst, {&region, 1});
    MarkCopied(dst, src->Content().flags & VideoCore::ImageFlagBits::GpuModified);
}

void Runtime::CopyColorAndDepth(VideoCore::Image* src, VideoCore::Image* dst) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (src->info.num_samples == 1 && dst->info.num_samples == 1) {
        if (instance.IsMaintenance8Supported() ||
            src->info.props.is_depth == dst->info.props.is_depth) {
            CopyImage(src, dst);
            return;
        }
        // Depth and color images cannot be copied into each other without maintenance8: through a
        // VRAM buffer of the image's size (a fixed 128 MiB one was 7 % of a 2 GB card).
        // Room for 8 bytes a texel too (a host depth/stencil format may take more than the guest's).
        const auto& extent = src->info.size;
        const size_t texels = size_t(extent.width) * extent.height * extent.depth * src->info.resources.layers;
        const size_t copy_size = Common::AlignUp(
            std::max<size_t>({src->info.guest_size, dst->info.guest_size, texels * 8, 1_MB}), 1_MB);
        const auto staging = staging_pool.Request(copy_size, VideoCore::MemoryType::DeviceLocal);
        CopyImageThroughBuffer(src, dst, staging.buffer, staging.offset);
        return;
    }
    if (src->info.num_samples == 1 && dst->info.props.is_depth) {
        // A draw puts the source's channels into the samples of the destination.
        bool needs_flush = Transit(src, Layout::eShaderReadOnlyOptimal, Stage::eFragmentShader,
                                   AccessBit::eShaderRead);
        needs_flush |= Transit(dst, Layout::eDepthStencilAttachmentOptimal,
                               Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                               AccessBit::eDepthStencilAttachmentWrite);
        if (needs_flush) {
            FlushBarriers();
        }
        blitter->ColorAsMsDepth(dst->info.size.width, dst->info.size.height,
                                dst->info.num_samples, src->info.pixel_format,
                                dst->info.pixel_format, src->GetImage(), dst->GetImage());
        return;
    }
    LOG_WARNING(Render_Vulkan, "copy between multisampled color and depth images: not done");
}

void Runtime::CopyDepthStencil(VideoCore::Image* src, VideoCore::Image* dst,
                               const VideoCore::SubresourceRange& range) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    PrepareTransfer(src, dst, Stage::eCopy);
    const vk::ImageSubresourceLayers layers{src->aspect_mask & dst->aspect_mask, 0,
                                            range.base.layer, range.extent.layers};
    const vk::ImageCopy region{
        .srcSubresource = layers,
        .dstSubresource = layers,
        .extent = {dst->info.size.width, dst->info.size.height, 1},
    };
    CopyImageRegions(src, dst, {&region, 1});
    MarkCopied(dst, VideoCore::ImageFlagBits::GpuModified);
}

void Runtime::ResolveImage(VideoCore::Image* src, VideoCore::Image* dst,
                           const VideoCore::SubresourceRange& src_range,
                           const VideoCore::SubresourceRange& dst_range) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    SetBackingSamples(dst, 1, false);
    const bool resolve = src->backing->num_samples != 1;
    PrepareTransfer(src, dst, resolve ? Stage::eResolve : Stage::eCopy);
    const auto [src_layers, dst_layers] = CopyLayers(src->info, dst->info, 1);
    const vk::ImageSubresourceLayers src_layers_info{vk::ImageAspectFlagBits::eColor, 0,
                                                     src_range.base.layer, src_layers};
    const vk::ImageSubresourceLayers dst_layers_info{vk::ImageAspectFlagBits::eColor, 0,
                                                     dst_range.base.layer, dst_layers};
    const vk::Extent3D extent{src->info.size.width, src->info.size.height, 1};
    if (resolve) {
        scheduler.RecordInternal("image resolve", 0,
                                [src = src->GetImage(), dst = dst->GetImage(),
                          region = vk::ImageResolve{.srcSubresource = src_layers_info,
                                                    .dstSubresource = dst_layers_info,
                                                    .extent = extent}](vk::CommandBuffer cmdbuf) {
            cmdbuf.resolveImage(src, Layout::eTransferSrcOptimal, dst, Layout::eTransferDstOptimal,
                                region);
        });
    } else {
        const vk::ImageCopy region{
            .srcSubresource = src_layers_info,
            .dstSubresource = dst_layers_info,
            .extent = extent,
        };
        CopyImageRegions(src, dst, {&region, 1});
    }
    MarkCopied(dst, VideoCore::ImageFlagBits::GpuModified);
}

void Runtime::ClearImage(VideoCore::Image* dst, const VideoCore::SubresourceRange& range,
                         const vk::ClearValue& value) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("ClearImage", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    scheduler.EndRendering();
    if (scene_targets) {
        scene_targets->BeginClear(*dst, range);
    }
    if (Transit(dst, Layout::eTransferDstOptimal, Stage::eClear, AccessBit::eTransferWrite,
                range)) {
        FlushBarriers();
    }
    const vk::ImageSubresourceRange vk_range{vk::ImageAspectFlagBits::eColor, range.base.level,
                                             range.extent.levels, range.base.layer,
                                             range.extent.layers};
    scheduler.RecordInternal("image clear", 0, [image = dst->GetImage(), color = value.color,
                      vk_range](vk::CommandBuffer cmdbuf) {
        cmdbuf.clearColorImage(image, Layout::eTransferDstOptimal, color, vk_range);
    });
    if (scene_targets) {
        scene_targets->EndClear(*dst, range, value.color);
    }
    MarkCopied(dst, VideoCore::ImageFlagBits::GpuModified);
}

void Runtime::SetBackingSamples(VideoCore::Image* image, u32 num_samples, bool copy_backing) {
    if (scheduler.InSecondary()) {
        // A sample-count change replaces the image's backing (and may blit into it): the open
        // secondary cannot hold that, and the inline replay must see the backing it expects.
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    BeforeImageAccess();
    auto& backing = image->backing;
    if (!backing || backing->num_samples == num_samples) {
        return;
    }
    const auto& info = image->info;
    ASSERT_MSG(!info.props.is_depth, "only color images change sample counts");
    VideoCore::Image::BackingImage* target;
    const auto it = std::ranges::find_if(image->backing_images, [&](const auto& b) {
        return b.num_samples == num_samples &&
               b.image.image_ci.usage == backing->image.image_ci.usage &&
               b.image.image_ci.flags == backing->image.image_ci.flags &&
               std::ranges::equal(b.image.ViewFormats(), backing->image.ViewFormats());
    });
    if (it != image->backing_images.end()) {
        target = std::addressof(*it);
    } else {
        auto create_info = backing->image.image_ci;
        create_info.samples = GcnToVk::NumSamples(num_samples, image->supported_samples);
        target = &image->backing_images.emplace_back();
        target->num_samples = num_samples;
        target->image = VideoCore::HostImage{instance.GetDevice(), instance.GetAllocator()};
        target->image.Create(create_info, backing->image.ViewFormats());
        SetObjectName(instance.GetDevice(), target->image.image,
                      "Image {}x{}x{} {} {} {:#x}:{:#x} L:{} M:{} S:{} (backing)",
                      info.size.width, info.size.height, info.size.depth,
                      Gcn::NameOf(info.tile_mode), vk::to_string(info.pixel_format),
                      info.guest_address, info.guest_size, info.resources.layers,
                      info.resources.levels, num_samples);
    }

    if (copy_backing) {
        scheduler.EndRendering();
        ASSERT(info.resources.levels == 1 && info.resources.layers == 1);
        Transit(image, Layout::eShaderReadOnlyOptimal, Stage::eFragmentShader,
                AccessBit::eShaderRead);
        // The new backing's old contents do not matter.
        constexpr auto Stages = Stage::eColorAttachmentOutput;
        constexpr auto Accesses = AccessBit::eColorAttachmentRead | AccessBit::eColorAttachmentWrite;
        constexpr auto TargetLayout = Layout::eColorAttachmentOptimal;
        B().image_barriers.push_back({
            .srcStageMask = Stage::eAllCommands,
            .srcAccessMask = AccessBit::eMemoryRead | AccessBit::eMemoryWrite,
            .dstStageMask = Stages,
            .dstAccessMask = Accesses,
            .oldLayout = Layout::eUndefined,
            .newLayout = TargetLayout,
            .image = target->image,
            .subresourceRange = {image->aspect_mask, 0, 1, 0, info.resources.layers},
        });
        FlushBarriers();
        blitter->CopyMsImage(info.size.width, info.size.height, target->num_samples,
                             info.pixel_format, backing->num_samples > 1, backing->image,
                             target->image);
        target->state.layout = TargetLayout;
        target->state.access_mask = Accesses;
        target->state.pl_stage = Stages;
    }
    backing = target;
}

bool Runtime::EnsureBackingUsage(VideoCore::Image* image, vk::ImageUsageFlags add_usage,
                                 bool need_mutable_any) {
    if (!image || image->replacement || !image->backing || image->info.props.is_depth ||
        image->info.props.is_block) {
        return false;
    }
    const bool has_usage = (image->usage_flags & add_usage) == add_usage;
    const bool has_mutable =
        !need_mutable_any ||
        ((image->backing->image.image_ci.flags & vk::ImageCreateFlagBits::eMutableFormat) &&
         image->backing->image.ViewFormats().empty());
    if (has_usage && has_mutable) {
        return true;
    }
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return false;
    }
    if (VideoCore::Image::tls_shadows != nullptr) {
        return false;
    }
    BeforeImageAccess();
    auto& backing = image->backing;
    if (!backing) {
        return false;
    }
    const auto& info = image->info;
    vk::ImageUsageFlags new_usage = image->usage_flags | add_usage;
    vk::ImageCreateFlags new_flags = backing->image.image_ci.flags;
    std::array<vk::Format, VideoCore::HostImage::MaxViewFormats> new_formats{};
    u32 new_format_count = 0;
    if (need_mutable_any) {
        new_flags |=
            vk::ImageCreateFlagBits::eMutableFormat | vk::ImageCreateFlagBits::eExtendedUsage;
    } else {
        const auto cur_formats = backing->image.ViewFormats();
        new_format_count = u32(cur_formats.size());
        std::copy_n(cur_formats.begin(), new_format_count, new_formats.begin());
        if (add_usage & vk::ImageUsageFlagBits::eStorage) {
            const auto is_srgb = [](vk::Format f) {
                return f == vk::Format::eR8G8B8A8Srgb || f == vk::Format::eB8G8R8A8Srgb ||
                       f == vk::Format::eR8Srgb || f == vk::Format::eR8G8Srgb;
            };
            if (is_srgb(backing->image.image_ci.format) ||
                std::ranges::any_of(cur_formats, is_srgb)) {
                new_flags |= vk::ImageCreateFlagBits::eExtendedUsage;
            }
        }
    }
    if (add_usage & vk::ImageUsageFlagBits::eStorage) {
        const auto props = instance.GetImageFormatProperties(
            backing->image.image_ci.format, backing->image.image_ci.imageType,
            vk::ImageTiling::eOptimal, new_usage, new_flags);
        if (props.result != vk::Result::eSuccess ||
            !(props.value.imageFormatProperties.sampleCounts & backing->image.image_ci.samples)) {
            new_usage &= ~vk::ImageUsageFlagBits::eStorage;
            if ((new_usage == image->usage_flags) && !need_mutable_any) {
                return false;
            }
        }
    }
    const std::span<const vk::Format> target_formats{new_formats.data(), new_format_count};
    VideoCore::Image::BackingImage* target = nullptr;
    const auto it = std::ranges::find_if(image->backing_images, [&](const auto& b) {
        return b.num_samples == backing->num_samples && b.image.image_ci.usage == new_usage &&
               b.image.image_ci.flags == new_flags &&
               std::ranges::equal(b.image.ViewFormats(), target_formats);
    });
    if (it != image->backing_images.end()) {
        target = std::addressof(*it);
    } else {
        auto create_info = backing->image.image_ci;
        create_info.usage = new_usage;
        create_info.flags = new_flags;
        target = &image->backing_images.emplace_back();
        target->num_samples = backing->num_samples;
        target->image = VideoCore::HostImage{instance.GetDevice(), instance.GetAllocator()};
        target->image.recyclable = backing->image.recyclable;
        target->image.Create(create_info, target_formats);
        SetObjectName(instance.GetDevice(), target->image.image,
                      "Image {}x{}x{} {} {} {:#x}:{:#x} L:{} M:{} S:{} (promoted)",
                      info.size.width, info.size.height, info.size.depth,
                      Gcn::NameOf(info.tile_mode), vk::to_string(info.pixel_format),
                      info.guest_address, info.guest_size, info.resources.layers,
                      info.resources.levels, backing->num_samples);
    }
    const bool has_contents =
        backing->state.layout != Layout::eUndefined || !backing->subresource_states.empty();
    if (has_contents) {
        scheduler.EndRendering();
        Transit(image, Layout::eTransferSrcOptimal, Stage::eTransfer, AccessBit::eTransferRead);
        B().image_barriers.push_back({
            .srcStageMask = Stage::eAllCommands,
            .srcAccessMask = AccessBit::eMemoryRead | AccessBit::eMemoryWrite,
            .dstStageMask = Stage::eTransfer,
            .dstAccessMask = AccessBit::eTransferWrite,
            .oldLayout = Layout::eUndefined,
            .newLayout = Layout::eTransferDstOptimal,
            .image = target->image,
            .subresourceRange = {image->aspect_mask, 0, info.resources.levels, 0,
                                 info.resources.layers},
        });
        FlushBarriers();
        const vk::Image src_img = backing->image;
        const vk::Image dst_img = target->image;
        boost::container::small_vector<vk::ImageCopy, 16> regions;
        for (u32 mip = 0; mip < info.resources.levels; ++mip) {
            regions.push_back({
                .srcSubresource = {image->aspect_mask, mip, 0, info.resources.layers},
                .dstSubresource = {image->aspect_mask, mip, 0, info.resources.layers},
                .extent = {std::max(1u, info.size.width >> mip),
                           std::max(1u, info.size.height >> mip),
                           std::max(1u, info.size.depth >> mip)},
            });
        }
        scheduler.RecordCrumb({.name = "Promote image backing"}, [=](vk::CommandBuffer cmdbuf) {
            cmdbuf.copyImage(src_img, vk::ImageLayout::eTransferSrcOptimal, dst_img,
                             vk::ImageLayout::eTransferDstOptimal, regions);
        });
        target->subresource_states.clear();
        target->settled = false;
        target->settled_uniform = false;
        target->state.layout = Layout::eTransferDstOptimal;
        target->state.access_mask = AccessBit::eTransferWrite;
        target->state.pl_stage = Stage::eTransfer;
    } else if (it != image->backing_images.end()) {
        target->subresource_states.clear();
        target->settled = false;
        target->settled_uniform = false;
    }
    image->usage_flags = new_usage;
    backing = target;
    VideoCore::BumpImageStateEpoch();
    return true;
}

} // namespace Vulkan

namespace Vulkan {

bool Runtime::TakePreludeGuest(GuestRanges writes, GuestRanges reads,
                               std::span<const PreludeRange> buffers) {
    // Paged accesses of unknown range, or a write not known by the game's address, since the
    // last barrier: any of them may be one of these ranges.
    if (!PreludePassCurrent() || B().global_write || B().global_read || B().unknown_write) {
        return false;
    }
    const auto in = [](const std::vector<std::pair<u64, u64>>& list, u64 address, u64 size) {
        return std::ranges::any_of(list, [&](const auto& range) {
            return address < range.first + range.second && range.first < address + size;
        });
    };
    for (const auto& [address, size] : writes) {
        if (size == 0) {
            continue;
        }
        const u64 last = address + size - 1;
        if (B().guest_writes.Overlaps(0, address, last, AccessTracker::Kind::Write) ||
            B().guest_reads.Overlaps(0, address, last, AccessTracker::Kind::Read) ||
            in(prelude_guest_writes, address, size) || in(prelude_guest_reads, address, size)) {
            return false;
        }
    }
    for (const auto& [address, size] : reads) {
        if (size != 0 &&
            (B().guest_writes.Overlaps(0, address, address + size - 1, AccessTracker::Kind::Write) ||
             in(prelude_guest_writes, address, size))) {
            return false;
        }
    }
    for (const auto& range : buffers) {
        if (range.buffer != nullptr &&
            (range.write ? IsBufferAccessed(range.buffer, range.offset, range.size, true) ||
                               PreludeOverlaps(range.buffer, range.offset, range.size, true)
                         : IsBufferAccessed(range.buffer, range.offset, range.size, false) ||
                               PreludeOverlaps(range.buffer, range.offset, range.size, false))) {
            return false;
        }
    }
    for (const auto& [address, size] : writes) {
        prelude_guest_writes.emplace_back(address, size);
    }
    for (const auto& [address, size] : reads) {
        prelude_guest_reads.emplace_back(address, size);
    }
    for (const auto& range : buffers) {
        if (range.buffer != nullptr) {
            (range.write ? prelude_writes : prelude_reads)
                .push_back({range.buffer, range.offset, range.size});
        }
    }
    return true;
}

bool Runtime::CanBatchCopyShader(GuestRanges writes, GuestRanges reads,
                                 CopyShaderBatch::Range ctl_range) const noexcept {
    if (!B().image_barriers.empty() || B().unknown_write) {
        return false;
    }
    return B().copy_batch.CanBatch(writes, reads, ctl_range);
}

void Runtime::SetCopyShaderBatchRecording(bool recording) noexcept {
    B().copy_batch.recording = recording;
}

void Runtime::NoteCopyShaderBatch(GuestRanges writes, GuestRanges reads,
                                  CopyShaderBatch::Range ctl_range) {
    B().copy_batch.Append(writes, reads, ctl_range);
}

} // namespace Vulkan
