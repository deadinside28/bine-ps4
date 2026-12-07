// SPDX-License-Identifier: MPL-2.0
// Pure pass-scale / UI-redirect prediction and pre-pass DMA deferral helpers for GameVkDirect.

#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace Vulkan::GameVkDirect {

/// Inputs needed to resolve a draw's live `target_scale` and `scene_size` without touching
/// Vulkan/TextureCache state.
struct PassScaleInput {
    std::uint64_t cb0_addr = 0;
    std::uint64_t raw_cb0_addr = 0;
    std::uint64_t db_addr = 0;
    /// Count of active colour targets (CB0..CB7) with non-zero address and non-zero target mask
    /// when color_control is not Disable.
    std::uint32_t active_color_count = 0;
    /// Guest pitch/height of the primary bound target (CB0 if bound, else DB).
    std::uint32_t target_width = 0;
    std::uint32_t target_height = 0;
    /// True when the draw's viewport or clip-disabled mode uses native UI coordinates (1920x1080).
    bool native_viewport = false;
    /// True when the upscaler is currently in its UI phase for this frame.
    bool ui_phase_active = false;
    /// True when the recorder predicted the UI phase has started ahead of `bb:GpuComm`.
    bool ui_phase_predicted = false;

    std::uint64_t env_ui_color_addr = 0;
    std::uint64_t env_ui_depth_addr = 0;
    std::uint32_t env_ui_guest_width = 0;
    std::uint32_t env_ui_guest_height = 0;
    std::uint32_t env_ui_output_width = 0;
    std::uint32_t env_ui_output_height = 0;
    bool env_ui_native_ui = false;

    std::uint32_t env_scene_size = 0;
    std::array<float, 2> env_target_scale{1.0f, 1.0f};
    /// Sticky scene size and scale from the last non-zero scene pass so frame N+1 G-buffer
    /// draws recorded while frame N is still in its UI phase resolve the scene scale accurately.
    std::uint32_t env_configured_scene_size = 0;
    std::array<float, 2> env_configured_scene_scale{1.0f, 1.0f};

    /// BB_PASS_SCALE_SLICED_FIX: pass dimensions inferred from PA_CL_VPORT_0 / PA_SC_SCREEN_SCISSOR
    /// when target_width == 0 && target_height == 0 in a sliced DCB, plus colour/scene indicators.
    std::uint32_t inferred_width = 0;
    std::uint32_t inferred_height = 0;
    std::uint32_t scene_guest_width = 0;
    std::uint32_t scene_guest_height = 0;
    bool has_ps = true;
    bool has_color_output = true;
    bool matches_scene_rt_addr = false;

    bool scale_key_enabled = true;
    bool scale_predict_enabled = true;
    bool ui_scale_fix_enabled = true;
    bool sliced_fix_enabled = true;
    bool depth_no_ui_scale_enabled = true;
};

struct PassScaleOutput {
    std::array<float, 2> scale{1.0f, 1.0f};
    std::uint32_t scene_size = 0;
};

/// Resolves the live `target_scale` and `scene_size` for a draw recorded ahead of `bb:GpuComm`.
[[nodiscard]] PassScaleOutput ResolveEffectivePassScale(const PassScaleInput& in) noexcept;

/// Half-open guest virtual address range `[begin, end)`.
struct DmaAddressRange {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

/// Returns true if `[addr, addr + size)` overlaps any half-open range in `ranges`.
[[nodiscard]] bool DmaRangeOverlapsAny(std::uint64_t addr, std::uint64_t size,
                                       std::span<const DmaAddressRange> ranges) noexcept;

/// Pure memory-ordering check for `BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA`: returns true when a
/// guest-memory `DMA_DATA` (`FillBuffer`/`CopyBuffer`) may execute directly in the primary command
/// buffer ahead of an un-opened `pending_game_vk` batch without flushing the batch.
[[nodiscard]] bool CanDeferDmaBeforeBatch(bool defer_enabled, bool batch_active,
                                          bool batch_in_open_pass, bool scheduler_is_rendering,
                                          std::uint64_t dst, std::uint64_t src,
                                          std::uint32_t num_bytes, bool dst_gds, bool src_gds,
                                          std::span<const DmaAddressRange> target_ranges,
                                          std::span<const DmaAddressRange> span_read_ranges,
                                          bool any_ready_read_overlaps) noexcept;

} // namespace Vulkan::GameVkDirect
