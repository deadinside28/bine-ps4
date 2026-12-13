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
#include "render/v2_ready.h"
#include "render/worker_command_stream.h"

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
    if (type == Gcn::ImageType::Color3D) {
        return vk::ImageType::e3D;
    }
    if (type == Gcn::ImageType::Color1D || type == Gcn::ImageType::Color1DArray) {
        return vk::ImageType::e1D;
    }
    if (type == Gcn::ImageType::Color2D || type == Gcn::ImageType::Color2DMsaa ||
        type == Gcn::ImageType::Color2DArray) {
        return vk::ImageType::e2D;
    }
    UNREACHABLE_MSG("image type {}", u32(type));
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
    const auto texel_block = vk::blockExtent(format);
    const u32 bytes_per_block = vk::blockSize(format);
    const u32 stride_texels = copy.bufferRowLength ? copy.bufferRowLength : copy.imageExtent.width;
    const u32 plane_texels =
        copy.bufferImageHeight ? copy.bufferImageHeight : copy.imageExtent.height;
    const u32 row_bytes = (stride_texels / texel_block[0]) * bytes_per_block;
    const u32 slice_bytes = (plane_texels / texel_block[1]) * row_bytes;
    const u32 used_x = (copy.imageExtent.width + texel_block[0] - 1) / texel_block[0];
    const u32 used_y = (copy.imageExtent.height + texel_block[1] - 1) / texel_block[1];
    const u32 total_slices = copy.imageExtent.depth * copy.imageSubresource.layerCount;
    return (total_slices - 1) * slice_bytes + (used_y - 1) * row_bytes + used_x * bytes_per_block;
}

[[nodiscard]] bool AttachmentDefinedFixEnabled() noexcept {
    static const bool on = !bb_env_off("BB_ATTACHMENT_DEFINED_FIX");
    return on;
}

void MarkAttachmentContentsDefined(const VideoCore::Image* dst) noexcept {
    if (AttachmentDefinedFixEnabled() && dst != nullptr &&
        VideoCore::Image::tls_shadows == nullptr && dst->info.guest_address != 0 &&
        dst->info.guest_size != 0) {
        GameVkDirect::GlobalAttachmentContentsTracker().SetImageDefinedContents(
            dst->image_uid, dst->info.guest_address, dst->info.guest_size, true);
    }
}

/// The written image now holds what the source holds (or new GPU data) and no stale upload.
void MarkCopied(VideoCore::Image* dst, VideoCore::ImageFlagBits modified) {
    dst->Content().flags |= modified;
    dst->Content().flags &= ~VideoCore::ImageFlagBits::Dirty;
    MarkAttachmentContentsDefined(dst);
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

bool Runtime::IsBufferAccessed(const VideoCore::Buffer* buf, u64 byte_offset, u64 byte_size,
                               bool include_reads) {
    auto& stream = B();
    if (stream.global_write || (include_reads && stream.global_read)) {
        return true;
    }
    if ((!include_reads && !bool(stream.pending_writes)) || byte_size == 0) {
        return false;
    }
    const u64 key = reinterpret_cast<uintptr_t>(buf);
    const u64 end_incl = byte_offset + byte_size - 1;
    if (stream.accesses.Overlaps(key, byte_offset, end_incl, AccessTracker::Kind::Write)) {
        return true;
    }
    return include_reads &&
           stream.accesses.Overlaps(key, byte_offset, end_incl, AccessTracker::Kind::Read);
}

void Runtime::AccessBuffer(const VideoCore::Buffer* buf, u64 byte_offset, u64 byte_size,
                           vk::PipelineStageFlags2 stage_mask, vk::AccessFlags2 access_mask) {
    auto& stream = B();
    stream.copy_batch.Reset();
    const u64 key = reinterpret_cast<uintptr_t>(buf);
    u64 lo = byte_offset;
    u64 hi = byte_offset + byte_size - 1;
    if (access_mask & WriteAccesses) {
        stream.accesses.Insert(key, lo, hi, AccessTracker::Kind::Write);
        stream.unknown_write = true;
    }
    if (access_mask & ReadAccesses) {
        if (BbToggle::Disabled(BbToggle::CoarseReadTracking)) {
            lo &= ~u64{0xFFF};
            hi |= 0xFFF;
        }
        stream.accesses.Insert(key, lo, hi, AccessTracker::Kind::Read);
    }
    stream.pending_stages |= stage_mask;
    stream.pending_writes |= access_mask & WriteAccesses;
    if ((access_mask & AccessBit::eTransferWrite) && buf != nullptr && buf->CpuAddr() != 0) {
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
    if (access & (AccessBit::eShaderRead | AccessBit::eUniformRead)) {
        B().global_read = true;
        B().non_ready_global_read = true;
    }
    if (access & AccessBit::eShaderWrite) {
        B().pending_writes |= AccessBit::eShaderWrite;
        B().global_write = true;
    }
}

void Runtime::AccessReadyRead(vk::PipelineStageFlags2 stage, vk::AccessFlags2 access) {
    B().copy_batch.Reset();
    B().pending_stages |= stage;
    if (access & (AccessBit::eShaderRead | AccessBit::eUniformRead)) {
        B().global_read = true;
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
    const auto dst_stage = Stage::eAllCommands;
    auto dst_access = AccessBit::eMemoryRead | AccessBit::eMemoryWrite;
    if (narrow_barriers && memory) {
        if (!B().pending_writes) {
            // Read-only WAR dependency: execution barrier suffices without L1/L2 cache
            // invalidation (saves redundant cache flushes on image-only pass transitions).
            dst_access = vk::AccessFlags2{};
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
    const auto src_stage = B().pending_stages;
    const auto src_access = B().pending_writes;
    auto img_barriers = scheduler.RecordData(
        std::span<const vk::ImageMemoryBarrier2>(B().image_barriers.data(),
                                                 B().image_barriers.size()));
    scheduler.RecordInternal(
        "barriers", 0,
        [src_stage, src_access, dst_stage, dst_access, memory, img_barriers](
            vk::CommandBuffer cmdbuf) {
            vk::MemoryBarrier2 mem_dep{};
            mem_dep.dstStageMask = dst_stage;
            mem_dep.dstAccessMask = dst_access;
            mem_dep.srcStageMask = src_stage;
            mem_dep.srcAccessMask = src_access;
            vk::DependencyInfo dep_info{};
            dep_info.imageMemoryBarrierCount = u32(img_barriers.size());
            dep_info.pImageMemoryBarriers = img_barriers.data();
            if (memory) {
                dep_info.memoryBarrierCount = 1;
                dep_info.pMemoryBarriers = &mem_dep;
            }
            cmdbuf.pipelineBarrier2(dep_info);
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
    B().non_ready_global_read = false;
    B().unknown_write = false;
    B().copy_batch.Reset();
}

bool Runtime::Transit(VideoCore::Image* target, vk::ImageLayout new_layout,
                      vk::PipelineStageFlags2 dst_stage_mask, vk::AccessFlags2 dst_access_mask,
                      std::optional<VideoCore::SubresourceRange> sub_range,
                      std::source_location caller) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return false;
    }
    BeforeImageAccess();
    if (scene_targets != nullptr) {
        scene_targets->NativeAccess(*target, dst_access_mask, caller);
    }
    auto& barriers = B().image_barriers;
    const size_t prev_count = barriers.size();
    target->GetBarriers(barriers, new_layout, dst_access_mask, dst_stage_mask, sub_range);
    const bool added = barriers.size() != prev_count;
    if (V2Ready::BarrierFixEnabled() && target != nullptr && target->self_id &&
        VideoCore::Image::tls_shadows == nullptr) {
        const auto ro_layout = target->info.props.is_depth
                                   ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                   : vk::ImageLayout::eShaderReadOnlyOptimal;
        constexpr vk::AccessFlags2 kWriteBits =
            AccessBit::eMemoryWrite | AccessBit::eShaderWrite | AccessBit::eTransferWrite |
            AccessBit::eColorAttachmentWrite | AccessBit::eDepthStencilAttachmentWrite;
        if (new_layout != ro_layout || (dst_access_mask & kWriteBits) != vk::AccessFlags2{}) {
            V2Ready::NoteWrittenTarget(target->self_id, target->image_uid);
        }
    }
    if (added && SettledCensus::Enabled()) {
        SettledCensus::OnTransit();
    }
    return added;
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

void Runtime::CopyBuffer(const VideoCore::Buffer* source, const VideoCore::Buffer* target,
                         std::span<const vk::BufferCopy> regions) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("CopyBuffer", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    scheduler.EndRendering();
    const bool bounded = regions.size() > 4;
    u64 src_lo = ~0ULL;
    u64 src_hi = 0;
    u64 dst_lo = ~0ULL;
    u64 dst_hi = 0;
    bool flush = false;
    for (const auto& reg : regions) {
        if (bounded) {
            src_lo = std::min<u64>(src_lo, reg.srcOffset);
            src_hi = std::max<u64>(src_hi, reg.srcOffset + reg.size);
            dst_lo = std::min<u64>(dst_lo, reg.dstOffset);
            dst_hi = std::max<u64>(dst_hi, reg.dstOffset + reg.size);
        } else {
            flush = flush || IsBufferAccessed(source, reg.srcOffset, reg.size) ||
                    IsBufferAccessed(target, reg.dstOffset, reg.size, true);
        }
    }
    if (bounded) {
        flush = IsBufferAccessed(source, src_lo, src_hi - src_lo) ||
                IsBufferAccessed(target, dst_lo, dst_hi - dst_lo, true);
    }
    GpuProfiler* profiler = GpuProfiler::Get();
    u64 resume = 0;
    if (profiler != nullptr && profiler->Records(&scheduler)) {
        u64 total = 0;
        for (const auto& reg : regions) {
            total += reg.size;
        }
        const u32 log2 = total ? static_cast<u32>(std::bit_width(total) - 1) : 0u;
        resume = profiler->Current();
        profiler->Mark(0xB0FC'0000ull + log2, [log2] {
            return fmt::format("buffer copy, {} KiB class", (1ull << log2) >> 10);
        });
    }
    if (flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("buffer copy", CrumbBufferBytes(regions),
                             [src_h = source->Handle(), dst_h = target->Handle(),
                              copied = scheduler.RecordData(regions)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyBuffer(src_h, dst_h, static_cast<u32>(copied.size()), copied.data());
    });
    if (resume != 0) {
        profiler->Resume(resume);
    }
    if (bounded) {
        AccessBuffer(source, src_lo, src_hi - src_lo, Stage::eCopy, AccessBit::eTransferRead);
        AccessBuffer(target, dst_lo, dst_hi - dst_lo, Stage::eCopy, AccessBit::eTransferWrite);
        return;
    }
    for (const auto& reg : regions) {
        AccessBuffer(source, reg.srcOffset, reg.size, Stage::eCopy, AccessBit::eTransferRead);
        AccessBuffer(target, reg.dstOffset, reg.size, Stage::eCopy, AccessBit::eTransferWrite);
    }
}

bool Runtime::PreludePassCurrent() {
    if (!(Scheduler::PassPreludeEnabled() || Scheduler::CopyShaderPreludeEnabled()) ||
        !scheduler.PreludeOpen() || tls_barriers != nullptr) {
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

void Runtime::FillBuffer(const VideoCore::Buffer* target, u64 byte_offset, u64 byte_size,
                         u32 fill_word) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("FillBuffer", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (TakePreludeWrite(target, byte_offset, byte_size) &&
        scheduler.RecordBeforePass(
            [buf_h = target->Handle(), byte_offset, byte_size, fill_word](
                vk::CommandBuffer cmdbuf) {
                cmdbuf.fillBuffer(buf_h, byte_offset, byte_size, fill_word);
            })) {
        if (target != nullptr && target->CpuAddr() != 0) {
            prelude_transfer_dirty = true;
            GameVkDirect::NotePrepTransferDirty();
        }
        return;
    }
    scheduler.EndRendering();
    if (IsBufferAccessed(target, byte_offset, byte_size, true)) {
        FlushBarriers();
    }
    scheduler.RecordInternal(
        "buffer fill", byte_size,
        [buf_h = target->Handle(), byte_offset, byte_size, fill_word](vk::CommandBuffer cmdbuf) {
            cmdbuf.fillBuffer(buf_h, byte_offset, byte_size, fill_word);
        });
    AccessBuffer(target, byte_offset, byte_size, Stage::eClear, AccessBit::eTransferWrite);
}

void Runtime::CopyFromGuestChunk(vk::Buffer source, const VideoCore::Buffer* target,
                                 std::span<const vk::BufferCopy> regions) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("CopyFromGuestChunk", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (regions.empty()) {
        return;
    }
    scheduler.EndRendering();
    const bool flush = std::ranges::any_of(regions, [&](const vk::BufferCopy& reg) {
        return IsBufferAccessed(target, reg.dstOffset, reg.size, true);
    });
    if (flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("guest chunk copy", CrumbBufferBytes(regions),
                             [source, dst_h = target->Handle(),
                              copied = scheduler.RecordData(regions)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyBuffer(source, dst_h, static_cast<u32>(copied.size()), copied.data());
    });
    for (const auto& reg : regions) {
        AccessBuffer(target, reg.dstOffset, reg.size, Stage::eCopy, AccessBit::eTransferWrite);
    }
}

void Runtime::UpdateBuffer(const VideoCore::Buffer* target, u64 byte_offset,
                           std::span<const u8> bytes) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("UpdateBuffer", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (bytes.empty()) {
        return;
    }
    scheduler.EndRendering();
    if (IsBufferAccessed(target, byte_offset, bytes.size(), true)) {
        FlushBarriers();
    }
    constexpr size_t MaxChunkBytes = 32 * 1024;
    for (size_t pos = 0; pos < bytes.size(); pos += MaxChunkBytes) {
        const auto chunk = bytes.subspan(pos, std::min(MaxChunkBytes, bytes.size() - pos));
        scheduler.RecordInternal("buffer update", chunk.size_bytes(),
                                 [buf_h = target->Handle(), dst_off = byte_offset + pos,
                                  copied = scheduler.RecordData(chunk)](vk::CommandBuffer cmdbuf) {
            cmdbuf.updateBuffer(buf_h, dst_off, copied.size_bytes(), copied.data());
        });
    }
    AccessBuffer(target, byte_offset, bytes.size(), Stage::eClear, AccessBit::eTransferWrite);
}

void Runtime::UploadImage(VideoCore::Image* target, const VideoCore::Buffer* source,
                          std::span<const vk::BufferImageCopy> regions, vk::Format override_format) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("UploadImage", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    const vk::Format fmt =
        override_format == vk::Format::eUndefined ? target->info.pixel_format : override_format;
    SetBackingSamples(target, target->info.num_samples, false);
    scheduler.EndRendering();
    const TransferMark mark{*this, "image upload", *target};
    bool flush =
        Transit(target, Layout::eTransferDstOptimal, Stage::eCopy, AccessBit::eTransferWrite);
    for (const auto& reg : regions) {
        flush = flush || IsBufferAccessed(source, reg.bufferOffset, BufferImageCopySize(reg, fmt));
    }
    if (flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("image upload", CrumbImageBytes(regions, fmt),
                             [buf_h = source->Handle(), img_h = target->GetImage(),
                              copied = scheduler.RecordData(regions)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyBufferToImage(buf_h, img_h, Layout::eTransferDstOptimal, u32(copied.size()),
                                 copied.data());
    });
    for (const auto& reg : regions) {
        AccessBuffer(source, reg.bufferOffset, BufferImageCopySize(reg, fmt), Stage::eCopy,
                     AccessBit::eTransferRead);
    }
    target->Content().flags &= ~VideoCore::ImageFlagBits::Dirty;
    MarkAttachmentContentsDefined(target);
}

void Runtime::DownloadImage(VideoCore::Image* source, const VideoCore::Buffer* target,
                            std::span<const vk::BufferImageCopy> regions) {
    if (scheduler.InSecondary()) {
        NoteSecondaryRefusal("DownloadImage", __builtin_return_address(0));
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    SetBackingSamples(source, source->info.num_samples);
    scheduler.EndRendering();
    const TransferMark mark{*this, "image download", *source};
    const vk::Format fmt = source->info.pixel_format;
    bool flush =
        Transit(source, Layout::eTransferSrcOptimal, Stage::eCopy, AccessBit::eTransferRead);
    for (const auto& reg : regions) {
        flush =
            flush || IsBufferAccessed(target, reg.bufferOffset, BufferImageCopySize(reg, fmt), true);
    }
    if (flush) {
        FlushBarriers();
    }
    scheduler.RecordInternal("image download", CrumbImageBytes(regions, fmt),
                             [img_h = source->GetImage(), buf_h = target->Handle(),
                              copied = scheduler.RecordData(regions)](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyImageToBuffer(img_h, Layout::eTransferSrcOptimal, buf_h, u32(copied.size()),
                                 copied.data());
    });
    for (const auto& reg : regions) {
        AccessBuffer(target, reg.bufferOffset, BufferImageCopySize(reg, fmt), Stage::eCopy,
                     AccessBit::eTransferWrite);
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

    const auto src_dim = DimensionOf(src->info.type);
    const auto dst_dim = DimensionOf(dst->info.type);
    const vk::ImageAspectFlags src_mask = src->aspect_mask & ~vk::ImageAspectFlagBits::eStencil;
    const vk::ImageAspectFlags dst_mask = dst->aspect_mask & ~vk::ImageAspectFlagBits::eStencil;
    const u32 base_depth =
        dst->info.type == Gcn::ImageType::Color3D ? dst->info.size.depth : src->info.size.depth;
    const u32 mip_count = std::min(src->info.resources.levels, dst->info.resources.levels);
    boost::container::small_vector<vk::ImageCopy, 16> copies;
    for (u32 level = 0; level < mip_count; ++level) {
        const u32 mip_w = std::max(src->info.size.width >> level, 1u);
        const u32 mip_h = std::max(src->info.size.height >> level, 1u);
        const u32 mip_d = std::max(base_depth >> level, 1u);
        auto [src_cnt, dst_cnt] = CopyLayers(src->info, dst->info, mip_d);
        u32 copy_d = 1;
        if (src_dim == dst_dim && src_dim == vk::ImageType::e3D) {
            src_cnt = 1;
            dst_cnt = 1;
            copy_d = mip_d;
        } else if (src_dim != dst_dim &&
                   (src_dim == vk::ImageType::e3D || dst_dim == vk::ImageType::e3D)) {
            copy_d = src_dim == vk::ImageType::e2D ? src_cnt : dst_cnt;
        } else {
            const u32 common = std::min(src_cnt, dst_cnt);
            src_cnt = common;
            dst_cnt = common;
        }
        vk::ImageCopy entry{};
        entry.extent = vk::Extent3D{mip_w, mip_h, copy_d};
        entry.srcSubresource = vk::ImageSubresourceLayers{src_mask, level, 0, src_cnt};
        entry.dstSubresource = vk::ImageSubresourceLayers{dst_mask, level, 0, dst_cnt};
        copies.push_back(entry);
    }
    const auto gpu_mod = src->Content().flags & VideoCore::ImageFlagBits::GpuModified;
    PrepareTransfer(src, dst, Stage::eCopy);
    CopyImageRegions(src, dst, copies);
    MarkCopied(dst, gpu_mod);
}

void Runtime::CopyImageThroughBuffer(VideoCore::Image* src, VideoCore::Image* dst,
                                     const VideoCore::Buffer* buffer, u64 offset) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    ASSERT(src->info.resources.layers == dst->info.resources.layers);
    ASSERT(std::min(src->info.resources.levels, dst->info.resources.levels) == 1);
    SetBackingSamples(src, src->info.num_samples);
    SetBackingSamples(dst, dst->info.num_samples, false);
    const vk::ImageAspectFlags color_depth_mask = ~vk::ImageAspectFlags{vk::ImageAspectFlagBits::eStencil};
    vk::BufferImageCopy to_buf{};
    to_buf.bufferOffset = offset;
    to_buf.imageExtent =
        vk::Extent3D{src->info.size.width, src->info.size.height, src->info.size.depth};
    to_buf.imageSubresource =
        vk::ImageSubresourceLayers{src->aspect_mask & color_depth_mask, 0, 0,
                                   src->info.resources.layers};
    const u32 byte_count = BufferImageCopySize(to_buf, src->info.pixel_format);
    const bool buf_hazard = IsBufferAccessed(buffer, offset, byte_count, true);
    PrepareTransfer(src, dst, Stage::eCopy, buf_hazard);
    vk::BufferImageCopy from_buf = to_buf;
    from_buf.imageSubresource.aspectMask = dst->aspect_mask & color_depth_mask;
    const vk::Image src_img = src->GetImage();
    const vk::Image dst_img = dst->GetImage();
    const vk::Buffer buf_handle = buffer->Handle();
    scheduler.RecordInternal("image copy through buffer", byte_count,
                             [src_img, dst_img, buf_handle, to_buf,
                              from_buf](vk::CommandBuffer cmd) {
        const std::array<vk::BufferImageCopy, 1> dl_regions{to_buf};
        cmd.copyImageToBuffer(src_img, vk::ImageLayout::eTransferSrcOptimal, buf_handle,
                              dl_regions);
        vk::MemoryBarrier2 mem_dep{};
        mem_dep.dstStageMask = Stage::eCopy;
        mem_dep.dstAccessMask = AccessBit::eTransferRead;
        mem_dep.srcStageMask = Stage::eCopy;
        mem_dep.srcAccessMask = AccessBit::eTransferWrite;
        vk::DependencyInfo dep_info{};
        dep_info.dependencyFlags = vk::DependencyFlagBits::eByRegion;
        dep_info.memoryBarrierCount = 1;
        dep_info.pMemoryBarriers = &mem_dep;
        cmd.pipelineBarrier2(dep_info);
        const std::array<vk::BufferImageCopy, 1> ul_regions{from_buf};
        cmd.copyBufferToImage(buf_handle, dst_img, vk::ImageLayout::eTransferDstOptimal,
                              ul_regions);
    });
    AccessBuffer(buffer, offset, byte_count, Stage::eCopy,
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
    SetBackingSamples(src, src->info.num_samples);
    SetBackingSamples(dst, dst->info.num_samples);
    const auto [src_cnt, dst_cnt] = CopyLayers(src->info, dst->info, src->info.size.depth);
    vk::ImageCopy copy_op{};
    copy_op.dstSubresource = vk::ImageSubresourceLayers{src->aspect_mask, mip, slice, dst_cnt};
    copy_op.srcSubresource = vk::ImageSubresourceLayers{src->aspect_mask, 0, 0, src_cnt};
    copy_op.extent = vk::Extent3D{src->info.size.width, src->info.size.height, src->info.size.depth};
    const auto gpu_mod = src->Content().flags & VideoCore::ImageFlagBits::GpuModified;
    PrepareTransfer(src, dst, Stage::eCopy);
    const std::array<vk::ImageCopy, 1> ops{copy_op};
    CopyImageRegions(src, dst, ops);
    MarkCopied(dst, gpu_mod);
}

void Runtime::CopyColorAndDepth(VideoCore::Image* src, VideoCore::Image* dst) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    if (src->info.num_samples == 1 && dst->info.num_samples == 1) {
        const bool same_domain = (src->info.props.is_depth == dst->info.props.is_depth);
        if (same_domain || instance.IsMaintenance8Supported()) {
            CopyImage(src, dst);
            return;
        }
        const auto& sz = src->info.size;
        const size_t texels = size_t(sz.width) * sz.height * sz.depth * src->info.resources.layers;
        const size_t min_bytes =
            std::max<size_t>({src->info.guest_size, dst->info.guest_size, texels * 8, 1_MB});
        const auto buf =
            staging_pool.Request(Common::AlignUp(min_bytes, 1_MB), VideoCore::MemoryType::DeviceLocal);
        CopyImageThroughBuffer(src, dst, buf.buffer, buf.offset);
        return;
    }
    if (src->info.num_samples != 1 || !dst->info.props.is_depth) {
        LOG_WARNING(Render_Vulkan, "copy between multisampled color and depth images: not done");
        return;
    }
    const bool flush_src =
        Transit(src, Layout::eShaderReadOnlyOptimal, Stage::eFragmentShader, AccessBit::eShaderRead);
    const bool flush_dst =
        Transit(dst, Layout::eDepthStencilAttachmentOptimal,
                Stage::eEarlyFragmentTests | Stage::eLateFragmentTests,
                AccessBit::eDepthStencilAttachmentWrite);
    if (flush_src || flush_dst) {
        FlushBarriers();
    }
    const auto& dst_info = dst->info;
    blitter->ColorAsMsDepth(dst_info.size.width, dst_info.size.height, dst_info.num_samples,
                            src->info.pixel_format, dst_info.pixel_format, src->GetImage(),
                            dst->GetImage());
    MarkAttachmentContentsDefined(dst);
}

void Runtime::CopyDepthStencil(VideoCore::Image* src, VideoCore::Image* dst,
                               const VideoCore::SubresourceRange& range) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    PrepareTransfer(src, dst, Stage::eCopy);
    const vk::ImageAspectFlags aspect = src->aspect_mask & dst->aspect_mask;
    const vk::Extent3D copy_ext{dst->info.size.width, dst->info.size.height, 1};
    const vk::ImageSubresourceLayers sub{aspect, 0, range.base.layer, range.extent.layers};
    vk::ImageCopy copy_op{};
    copy_op.srcSubresource = sub;
    copy_op.dstSubresource = sub;
    copy_op.extent = copy_ext;
    const std::array<vk::ImageCopy, 1> ops{copy_op};
    MarkCopied(dst, VideoCore::ImageFlagBits::GpuModified);
    CopyImageRegions(src, dst, ops);
}

void Runtime::ResolveImage(VideoCore::Image* src, VideoCore::Image* dst,
                           const VideoCore::SubresourceRange& src_range,
                           const VideoCore::SubresourceRange& dst_range) {
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Transfer);
        return;
    }
    const vk::Extent3D extent{src->info.size.width, src->info.size.height, 1};
    SetBackingSamples(dst, 1, false);
    const bool ms_resolve = src->backing->num_samples > 1;
    PrepareTransfer(src, dst, ms_resolve ? Stage::eResolve : Stage::eCopy);
    const auto [src_cnt, dst_cnt] = CopyLayers(src->info, dst->info, 1);
    const vk::ImageAspectFlags color_aspect = vk::ImageAspectFlagBits::eColor;
    const vk::ImageSubresourceLayers src_sub{color_aspect, 0, src_range.base.layer, src_cnt};
    const vk::ImageSubresourceLayers dst_sub{color_aspect, 0, dst_range.base.layer, dst_cnt};
    if (ms_resolve) {
        vk::ImageResolve resolve_op{};
        resolve_op.dstSubresource = dst_sub;
        resolve_op.srcSubresource = src_sub;
        resolve_op.extent = extent;
        const vk::Image src_img = src->GetImage();
        const vk::Image dst_img = dst->GetImage();
        scheduler.RecordInternal("image resolve", 0,
                                 [src_img, dst_img, resolve_op](vk::CommandBuffer cmd) {
            const std::array<vk::ImageResolve, 1> ops{resolve_op};
            cmd.resolveImage(src_img, vk::ImageLayout::eTransferSrcOptimal, dst_img,
                             vk::ImageLayout::eTransferDstOptimal, ops);
        });
    } else {
        vk::ImageCopy copy_op{};
        copy_op.dstSubresource = dst_sub;
        copy_op.srcSubresource = src_sub;
        copy_op.dstSubresource = dst_sub;
        CopyImageRegions(src, dst, std::span{&copy_op, 1});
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
    vk::ImageSubresourceRange sub_range{};
    sub_range.aspectMask = vk::ImageAspectFlagBits::eColor;
    sub_range.baseMipLevel = range.base.level;
    sub_range.levelCount = range.extent.levels;
    sub_range.baseArrayLayer = range.base.layer;
    sub_range.layerCount = range.extent.layers;
    scheduler.RecordInternal("image clear", 0, [img = dst->GetImage(), clear_col = value.color,
                      sub_range](vk::CommandBuffer cmdbuf) {
        cmdbuf.clearColorImage(img, Layout::eTransferDstOptimal, clear_col, sub_range);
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
                      "Image {}x{}x{} {} {:#x}+{:#x} S:{} (backing)",
                      info.size.width, info.size.height, info.size.depth,
                      vk::to_string(info.pixel_format), info.guest_address, info.guest_size,
                      num_samples);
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
        vk::ImageMemoryBarrier2 init_barrier{};
        init_barrier.oldLayout = Layout::eUndefined;
        init_barrier.newLayout = TargetLayout;
        init_barrier.image = target->image;
        init_barrier.subresourceRange =
            vk::ImageSubresourceRange{image->aspect_mask, 0, 1, 0, info.resources.layers};
        init_barrier.srcStageMask = Stage::eAllCommands;
        init_barrier.srcAccessMask = AccessBit::eMemoryRead | AccessBit::eMemoryWrite;
        init_barrier.dstStageMask = Stages;
        init_barrier.dstAccessMask = Accesses;
        B().image_barriers.push_back(init_barrier);
        FlushBarriers();
        blitter->CopyMsImage(info.size.width, info.size.height, target->num_samples,
                             info.pixel_format, backing->num_samples > 1, backing->image,
                             target->image);
        target->state.layout = TargetLayout;
        target->state.access_mask = Accesses;
        target->state.pl_stage = Stages;
    }
    const bool changed = (backing != target);
    backing = target;
    if (changed) {
        VideoCore::BumpImageStateEpoch();
        if (V2Ready::BarrierFixEnabled() && image->self_id) {
            V2Ready::NoteImageModified(image->self_id);
        }
    }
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
                      "Image {}x{}x{} {} {:#x}+{:#x} S:{} (promoted)",
                      info.size.width, info.size.height, info.size.depth,
                      vk::to_string(info.pixel_format), info.guest_address, info.guest_size,
                      backing->num_samples);
    }
    const bool has_contents =
        backing->state.layout != Layout::eUndefined || !backing->subresource_states.empty();
    if (has_contents) {
        scheduler.EndRendering();
        Transit(image, Layout::eTransferSrcOptimal, Stage::eTransfer, AccessBit::eTransferRead);
        vk::ImageMemoryBarrier2 init_barrier{};
        init_barrier.oldLayout = Layout::eUndefined;
        init_barrier.newLayout = Layout::eTransferDstOptimal;
        init_barrier.image = target->image;
        init_barrier.subresourceRange = vk::ImageSubresourceRange{
            image->aspect_mask, 0, info.resources.levels, 0, info.resources.layers};
        init_barrier.srcStageMask = Stage::eAllCommands;
        init_barrier.srcAccessMask = AccessBit::eMemoryRead | AccessBit::eMemoryWrite;
        init_barrier.dstStageMask = Stage::eTransfer;
        init_barrier.dstAccessMask = AccessBit::eTransferWrite;
        B().image_barriers.push_back(init_barrier);
        FlushBarriers();
        const vk::Image src_img = backing->image;
        const vk::Image dst_img = target->image;
        boost::container::small_vector<vk::ImageCopy, 16> copy_list;
        for (u32 mip_idx = 0; mip_idx < info.resources.levels; ++mip_idx) {
            vk::ImageCopy item{};
            item.extent.width = std::max(1u, info.size.width >> mip_idx);
            item.extent.height = std::max(1u, info.size.height >> mip_idx);
            item.extent.depth = std::max(1u, info.size.depth >> mip_idx);
            item.srcSubresource = vk::ImageSubresourceLayers{
                image->aspect_mask, mip_idx, 0, info.resources.layers};
            item.dstSubresource = item.srcSubresource;
            copy_list.push_back(item);
        }
        scheduler.RecordCrumb({.name = "Promote image backing"}, [=](vk::CommandBuffer cmd) {
            cmd.copyImage(src_img, vk::ImageLayout::eTransferSrcOptimal, dst_img,
                          vk::ImageLayout::eTransferDstOptimal, copy_list);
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
    if (V2Ready::BarrierFixEnabled() && image->self_id) {
        V2Ready::NoteImageModified(image->self_id);
    }
    return true;
}

} // namespace Vulkan

namespace Vulkan {

bool Runtime::TakePreludeGuest(GuestRanges writes, GuestRanges reads,
                               std::span<const PreludeRange> buffers,
                               bool allow_ready_global_read,
                               CopyShaderBatch::Range ctl_read) {
    // Paged accesses of unknown range, or a write not known by the game's address, since the
    // last barrier: any of them may be one of these ranges. When `allow_ready_global_read` is
    // true, the caller already verified V2Ready/D1 reads via V2ReadyReads::NewestOver.
    const bool blocked_global_read =
        B().global_read && (!allow_ready_global_read || B().non_ready_global_read);
    if (!PreludePassCurrent() || B().global_write || blocked_global_read || B().unknown_write) {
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
    if (ctl_read.second != 0 &&
        (B().guest_writes.Overlaps(0, ctl_read.first, ctl_read.first + ctl_read.second - 1,
                                   AccessTracker::Kind::Write) ||
         in(prelude_guest_writes, ctl_read.first, ctl_read.second))) {
        return false;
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
    if (ctl_read.second != 0) {
        prelude_guest_reads.emplace_back(ctl_read.first, ctl_read.second);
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
