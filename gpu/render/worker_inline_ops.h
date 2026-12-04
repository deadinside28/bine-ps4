// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
// WorkerInlineOps: cross-game building blocks for primary WorkerCommandStream recording in the
// translation layer:
//   1. Inline 0x47 EVENT_WRITE_EOP emission inside active vkCmdBeginRendering via
//      vkCmdWriteBufferMarker2AMD (with coalesced wbi_batch vkCmdUpdateBuffer fallback on GPUs
//      without VK_AMD_buffer_marker, plus compact cpu_visible_eops tracking for bb:GpuSignals).
//   2. Inline 0x50 DMA_DATA hazard classification (HoistToPrologue vs EmitInMainSuspend vs
//      FallbackToCp) with an 8-slot WAW/RAW copy tracker modeled after vkd3d-proton.
#pragma once

#include <array>
#include <span>
#include <utility>
#include <vector>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan::Wave5 {

struct CpuVisibleEop {
    u64 guest_addr = 0;
    u64 value = 0;
    u8 data_sel = 0;       // 1 = 32-bit, 2 = 64-bit
    bool trigger_int = false;
};

struct PendingWbiWrite {
    vk::Buffer dst_buffer{};
    vk::DeviceSize dst_offset = 0;
    u64 value = 0;
    u32 size_bytes = 4; // 4 or 8
};

struct DmaOpDesc {
    u64 dst_addr = 0;
    u64 src_addr = 0;
    u32 num_bytes = 0;
    bool is_fill = false;
    u32 fill_value = 0;
    bool dst_gds = false;
    bool src_gds = false;
};

enum class DmaPlacement : u8 {
    HoistToPrologue,   // Не пересекается с активными RT/DB и уже записанными чтениями прохода
    EmitInMainSuspend, // RAW/WAR зависимость — временно приостановить проход и записать в main_cb
    FallbackToCp,      // GDS или неразрешимый адрес — откат в CP
};

struct TrackedCopyRange {
    u64 begin = 0;
    u64 end = 0;
    bool valid = false;
};

class WorkerInlineOpsState {
public:
    static constexpr u32 kMaxTrackedCopies = 8;

    void Reset() noexcept;

    // 0x47 EVENT_WRITE_EOP:
    // Если has_buffer_marker2 == true: пишет vkCmdWriteBufferMarker2AMD прямо в активный main_cb
    // (разрешено спецификацией ВНУТРИ vkCmdBeginRendering без разрыва прохода!).
    // Иначе: складывает в pending_wbi_writes для коалесцированного vkCmdUpdateBuffer при закрытии прохода.
    // Если trigger_int == true: добавляет запись в cpu_visible_eops для bb:GpuSignals.
    bool RecordInlineEop(vk::CommandBuffer main_cb, bool has_buffer_marker2,
                         vk::Buffer dst_buf, vk::DeviceSize dst_off,
                         u64 guest_addr, u64 value, u32 size_bytes, bool trigger_int,
                         const vk::detail::DispatchLoaderDynamic* dld = nullptr) noexcept;

    void FlushPendingWbiWrites(vk::CommandBuffer cb,
                               const vk::detail::DispatchLoaderDynamic* dld = nullptr) noexcept;

    // 0x50 DMA_DATA: классификация (HoistToPrologue vs EmitInMainSuspend vs FallbackToCp)
    // с проверкой пересечений против active_targets, pass_read_ranges ([begin, end) интервалы)
    // и 8-слотового WAW-трекера tracked_copies[8].
    [[nodiscard]] DmaPlacement ClassifyDma(
        const DmaOpDesc& op,
        std::span<const std::pair<u64, u64>> active_target_ranges,
        std::span<const std::pair<u64, u64>> pass_read_ranges,
        bool pass_open) noexcept;

    void NoteHoistedCopy(u64 dst_addr, u32 num_bytes) noexcept;
    [[nodiscard]] bool OverlapsTrackedCopies(u64 begin, u64 end) const noexcept;

    std::vector<CpuVisibleEop> cpu_visible_eops;
    std::vector<PendingWbiWrite> pending_wbi_writes;
    std::array<TrackedCopyRange, kMaxTrackedCopies> tracked_copies{};
    u32 tracked_copy_cursor = 0;
};

[[nodiscard]] bool WorkerInlineEopEnabled() noexcept;
[[nodiscard]] bool WorkerDmaHoistEnabled() noexcept;

} // namespace Vulkan::Wave5
