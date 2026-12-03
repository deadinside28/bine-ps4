// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
#include "render/worker_inline_ops.h"

#include <cstring>

#include "shim/bb_env.h"

namespace Vulkan::Wave5 {

namespace {

constexpr u32 kMaxCoalescedWbiWords = 256; // 1024 B stack batch (well within 65536 B Vulkan cap)

[[nodiscard]] inline bool RangeOverlapsPairs(
    u64 begin, u64 end, std::span<const std::pair<u64, u64>> ranges) noexcept {
    if (begin >= end || ranges.empty()) {
        return false;
    }
    for (const auto& [r_begin, r_end] : ranges) {
        if (r_end > r_begin && begin < r_end && end > r_begin) {
            return true;
        }
    }
    return false;
}

void EmitMemoryBarrier2(VkCommandBuffer cb, const vk::detail::DispatchLoaderDynamic& dld,
                        VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                        VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept {
    if (!dld.vkCmdPipelineBarrier2 && !dld.vkCmdPipelineBarrier2KHR) {
        return;
    }
    const VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask = dst_stage,
        .dstAccessMask = dst_access,
    };
    const VkDependencyInfo dep_info{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pNext = nullptr,
        .dependencyFlags = 0,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &barrier,
        .bufferMemoryBarrierCount = 0,
        .pBufferMemoryBarriers = nullptr,
        .imageMemoryBarrierCount = 0,
        .pImageMemoryBarriers = nullptr,
    };
    if (dld.vkCmdPipelineBarrier2) {
        dld.vkCmdPipelineBarrier2(cb, &dep_info);
    } else {
        dld.vkCmdPipelineBarrier2KHR(cb, &dep_info);
    }
}

} // namespace

bool WorkerInlineEopEnabled() noexcept {
    return bb_env_cached_bool("BB_WORKER_INLINE_EOP", 1) != 0;
}

bool WorkerDmaHoistEnabled() noexcept {
    return bb_env_cached_bool("BB_WORKER_DMA_HOIST", 1) != 0;
}

void WorkerInlineOpsState::Reset() noexcept {
    cpu_visible_eops.clear();
    pending_wbi_writes.clear();
    tracked_copies.fill(TrackedCopyRange{});
    tracked_copy_cursor = 0;
}

bool WorkerInlineOpsState::RecordInlineEop(vk::CommandBuffer main_cb, bool has_buffer_marker2,
                                           vk::Buffer dst_buf, vk::DeviceSize dst_off,
                                           u64 guest_addr, u64 value, u32 size_bytes,
                                           bool trigger_int,
                                           const vk::detail::DispatchLoaderDynamic* dld) noexcept {
    if (!WorkerInlineEopEnabled()) {
        return false;
    }
    if (!dst_buf || guest_addr == 0 || (size_bytes != 4u && size_bytes != 8u)) {
        return false;
    }
    if ((dst_off & 3u) != 0u || (guest_addr & 3u) != 0u) {
        return false;
    }

    const vk::detail::DispatchLoaderDynamic& dispatch = dld ? *dld : VULKAN_HPP_DEFAULT_DISPATCHER;
    const bool use_marker2 = has_buffer_marker2 && dispatch.vkCmdWriteBufferMarker2AMD != nullptr;
    const bool use_marker1 =
        has_buffer_marker2 && !use_marker2 && dispatch.vkCmdWriteBufferMarkerAMD != nullptr;

    if (use_marker2 || use_marker1) {
        if (!main_cb) {
            return false;
        }
        const VkCommandBuffer raw_cb = static_cast<VkCommandBuffer>(main_cb);
        const VkBuffer raw_buf = static_cast<VkBuffer>(dst_buf);
        // For 64-bit EOP labels, emit the high 32-bit word first so a CPU thread polling the low
        // word never observes the new low word paired with a stale high word.
        if (use_marker2) {
            if (size_bytes == 8u) {
                dispatch.vkCmdWriteBufferMarker2AMD(
                    raw_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, raw_buf,
                    static_cast<VkDeviceSize>(dst_off + 4u), static_cast<u32>(value >> 32));
            }
            dispatch.vkCmdWriteBufferMarker2AMD(
                raw_cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, raw_buf,
                static_cast<VkDeviceSize>(dst_off), static_cast<u32>(value));
        } else {
            if (size_bytes == 8u) {
                dispatch.vkCmdWriteBufferMarkerAMD(
                    raw_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, raw_buf,
                    static_cast<VkDeviceSize>(dst_off + 4u), static_cast<u32>(value >> 32));
            }
            dispatch.vkCmdWriteBufferMarkerAMD(
                raw_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, raw_buf,
                static_cast<VkDeviceSize>(dst_off), static_cast<u32>(value));
        }
    } else {
        pending_wbi_writes.push_back(PendingWbiWrite{
            .dst_buffer = dst_buf,
            .dst_offset = dst_off,
            .value = value,
            .size_bytes = size_bytes,
        });
    }

    if (trigger_int) {
        const u64 stored_val =
            (size_bytes == 4u) ? static_cast<u64>(static_cast<u32>(value)) : value;
        cpu_visible_eops.push_back(CpuVisibleEop{
            .guest_addr = guest_addr,
            .value = stored_val,
            .data_sel = static_cast<u8>(size_bytes == 8u ? 2u : 1u),
            .trigger_int = true,
        });
    }

    return true;
}

void WorkerInlineOpsState::FlushPendingWbiWrites(
    vk::CommandBuffer cb, const vk::detail::DispatchLoaderDynamic* dld) noexcept {
    if (pending_wbi_writes.empty() || !cb) {
        return;
    }

    const vk::detail::DispatchLoaderDynamic& dispatch = dld ? *dld : VULKAN_HPP_DEFAULT_DISPATCHER;
    const VkCommandBuffer raw_cb = static_cast<VkCommandBuffer>(cb);

    // Wait for all earlier graphics/compute work before publishing deferred EOP labels.
    EmitMemoryBarrier2(raw_cb, dispatch, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);

    std::array<u32, kMaxCoalescedWbiWords> batch_words{};
    vk::Buffer run_buf{};
    vk::DeviceSize run_off = 0;
    u32 run_word_count = 0;

    const auto flush_run = [&]() noexcept {
        if (run_word_count == 0u || !run_buf) {
            run_word_count = 0u;
            return;
        }
        if (dispatch.vkCmdUpdateBuffer) {
            dispatch.vkCmdUpdateBuffer(raw_cb, static_cast<VkBuffer>(run_buf),
                                       static_cast<VkDeviceSize>(run_off),
                                       static_cast<VkDeviceSize>(run_word_count) * sizeof(u32),
                                       batch_words.data());
        }
        run_word_count = 0u;
    };

    for (const PendingWbiWrite& w : pending_wbi_writes) {
        if (!w.dst_buffer || (w.size_bytes != 4u && w.size_bytes != 8u)) {
            continue;
        }
        const u32 words_needed = w.size_bytes / 4u;
        const vk::DeviceSize run_end = run_off + static_cast<vk::DeviceSize>(run_word_count) * 4u;

        if (run_word_count != 0u) {
            const bool same_buf = (w.dst_buffer == run_buf);
            const bool contiguous =
                same_buf && (w.dst_offset == run_end) &&
                (run_word_count + words_needed <= kMaxCoalescedWbiWords);
            if (!contiguous) {
                const bool overlaps_current_run =
                    same_buf && (w.dst_offset < run_end) &&
                    (w.dst_offset + w.size_bytes > run_off);
                flush_run();
                if (overlaps_current_run) {
                    EmitMemoryBarrier2(raw_cb, dispatch, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                           VK_PIPELINE_STAGE_2_HOST_BIT,
                                       VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);
                }
            }
        }

        if (run_word_count == 0u) {
            run_buf = w.dst_buffer;
            run_off = w.dst_offset;
        }

        batch_words[run_word_count++] = static_cast<u32>(w.value);
        if (words_needed == 2u) {
            batch_words[run_word_count++] = static_cast<u32>(w.value >> 32);
        }
    }

    flush_run();

    EmitMemoryBarrier2(raw_cb, dispatch, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                       VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
                           VK_ACCESS_2_HOST_READ_BIT);

    pending_wbi_writes.clear();
}

void WorkerInlineOpsState::NoteHoistedCopy(u64 dst_addr, u32 num_bytes) noexcept {
    if (dst_addr == 0u || num_bytes == 0u) {
        return;
    }
    const u64 begin = dst_addr;
    const u64 end = (num_bytes > ~u64{0} - begin) ? ~u64{0} : (begin + num_bytes);

    // Avoid consuming a second slot if the caller explicitly notes the exact same copy that
    // ClassifyDma just recorded.
    const u32 prev_idx = (tracked_copy_cursor + kMaxTrackedCopies - 1u) % kMaxTrackedCopies;
    const TrackedCopyRange& prev = tracked_copies[prev_idx];
    if (prev.valid && prev.begin == begin && prev.end == end) {
        return;
    }

    const u32 idx = tracked_copy_cursor % kMaxTrackedCopies;
    tracked_copies[idx] = TrackedCopyRange{
        .begin = begin,
        .end = end,
        .valid = true,
    };
    tracked_copy_cursor = (idx + 1u) % kMaxTrackedCopies;
}

bool WorkerInlineOpsState::OverlapsTrackedCopies(u64 begin, u64 end) const noexcept {
    if (begin >= end) {
        return false;
    }
    for (const TrackedCopyRange& r : tracked_copies) {
        if (r.valid && begin < r.end && end > r.begin) {
            return true;
        }
    }
    return false;
}

DmaPlacement WorkerInlineOpsState::ClassifyDma(
    const DmaOpDesc& op,
    std::span<const std::pair<u64, u64>> active_target_ranges,
    std::span<const std::pair<u64, u64>> pass_read_ranges,
    bool pass_open) noexcept {
    if (op.dst_gds || op.src_gds || op.num_bytes == 0u || op.dst_addr == 0u) {
        return DmaPlacement::FallbackToCp;
    }
    if (op.num_bytes > ~u64{0} - op.dst_addr) {
        return DmaPlacement::FallbackToCp;
    }
    if (!op.is_fill) {
        if (op.src_addr == 0u || op.num_bytes > ~u64{0} - op.src_addr) {
            return DmaPlacement::FallbackToCp;
        }
    } else if ((op.dst_addr & 3u) != 0u || (op.num_bytes & 3u) != 0u) {
        // vkCmdFillBuffer requires 4-byte aligned offset and size.
        return DmaPlacement::FallbackToCp;
    }

    const u64 dst_begin = op.dst_addr;
    const u64 dst_end = op.dst_addr + op.num_bytes;
    const u64 src_begin = op.src_addr;
    const u64 src_end = op.is_fill ? 0ull : (op.src_addr + op.num_bytes);

    if (!pass_open || !WorkerDmaHoistEnabled()) {
        NoteHoistedCopy(op.dst_addr, op.num_bytes);
        return DmaPlacement::EmitInMainSuspend;
    }

    // 1. Active RT/DB hazard: writing into an active attachment (WAW/WAR) or copying from an
    //    active attachment written earlier in the pass (RAW).
    if (RangeOverlapsPairs(dst_begin, dst_end, active_target_ranges) ||
        (!op.is_fill && RangeOverlapsPairs(src_begin, src_end, active_target_ranges))) {
        NoteHoistedCopy(op.dst_addr, op.num_bytes);
        return DmaPlacement::EmitInMainSuspend;
    }

    // 2. WAR hazard against buffer/descriptor ranges already read by earlier draws in the pass.
    if (RangeOverlapsPairs(dst_begin, dst_end, pass_read_ranges)) {
        NoteHoistedCopy(op.dst_addr, op.num_bytes);
        return DmaPlacement::EmitInMainSuspend;
    }

    // 3. 8-slot WAW/RAW tracker across preceding DMAs: preserve exact DMA1 -> DMA2 ordering.
    if (OverlapsTrackedCopies(dst_begin, dst_end) ||
        (!op.is_fill && OverlapsTrackedCopies(src_begin, src_end))) {
        NoteHoistedCopy(op.dst_addr, op.num_bytes);
        return DmaPlacement::EmitInMainSuspend;
    }

    NoteHoistedCopy(op.dst_addr, op.num_bytes);
    return DmaPlacement::HoistToPrologue;
}

} // namespace Vulkan::Wave5
