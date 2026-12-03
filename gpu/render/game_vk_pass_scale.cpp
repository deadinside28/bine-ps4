// SPDX-License-Identifier: MPL-2.0
// Pure pass-scale / UI-redirect prediction and pre-pass DMA deferral helpers for GameVkDirect.

#include "render/game_vk_pass_scale.h"

namespace Vulkan::GameVkDirect {

namespace {

constexpr std::uint32_t kTilePadSlack = 128u;

[[nodiscard]] std::array<float, 2> ComputeUiScale(std::uint32_t guest_w, std::uint32_t guest_h,
                                                  std::uint32_t out_w, std::uint32_t out_h,
                                                  bool native_coords) noexcept {
    const std::uint32_t denom_w = native_coords ? 1920u : guest_w;
    const std::uint32_t denom_h = native_coords ? 1080u : guest_h;
    if (denom_w == 0 || denom_h == 0 || out_w == 0 || out_h == 0) {
        return {1.0f, 1.0f};
    }
    return {static_cast<float>(out_w) / static_cast<float>(denom_w),
            static_cast<float>(out_h) / static_cast<float>(denom_h)};
}

[[nodiscard]] bool TargetMatchesSceneDimensions(std::uint32_t target_w, std::uint32_t target_h,
                                                std::uint32_t scene_w,
                                                std::uint32_t scene_h) noexcept {
    if (scene_w == 0 || scene_h == 0 || target_w == 0 || target_h == 0) {
        return false;
    }
    return target_w >= scene_w && target_h >= scene_h &&
           target_w <= scene_w + kTilePadSlack && target_h <= scene_h + kTilePadSlack;
}

} // namespace

PassScaleOutput ResolveEffectivePassScale(const PassScaleInput& in) noexcept {
    if (!in.scale_key_enabled) {
        return {in.env_target_scale, in.env_scene_size};
    }

    bool is_ui_target = false;
    if (!in.ui_scale_fix_enabled) {
        // Legacy behaviour (BB_GAME_VK_DIRECT_UI_SCALE_FIX=0).
        is_ui_target =
            in.env_ui_output_width != 0 &&
            ((in.cb0_addr != 0 && in.cb0_addr == in.env_ui_color_addr) ||
             (in.cb0_addr == 0 && in.db_addr != 0 &&
              (in.db_addr == in.env_ui_depth_addr || in.raw_cb0_addr == in.env_ui_color_addr)));
    } else if (in.env_ui_output_width != 0 && in.env_ui_output_height != 0 &&
               in.active_color_count <= 1u &&
               (in.ui_phase_active || in.ui_phase_predicted)) {
        // Mirror ApplyTargetRedirect's exact redirect cancellation rules:
        // 1) Depth-only passes (cb0_addr == 0) are UI targets ONLY when db_addr matches
        //    env_ui_depth_addr (never via stale raw_cb0_addr left in CB_COLOR0_BASE).
        // 2) Colour passes require cb0_addr == env_ui_color_addr, single colour target,
        //    and if a depth target is bound it must match env_ui_depth_addr.
        const bool depth_ok =
            (in.db_addr == 0) || (in.env_ui_depth_addr == 0) ||
            (in.db_addr == in.env_ui_depth_addr);
        if (in.cb0_addr != 0) {
            is_ui_target = (in.cb0_addr == in.env_ui_color_addr) && depth_ok;
        } else {
            is_ui_target =
                (in.db_addr != 0 && in.env_ui_depth_addr != 0 &&
                 in.db_addr == in.env_ui_depth_addr &&
                 (in.raw_cb0_addr == 0 || in.raw_cb0_addr == in.env_ui_color_addr));
        }
    }

    if (is_ui_target) {
        const bool native_coords = in.env_ui_native_ui && in.native_viewport;
        return {ComputeUiScale(in.env_ui_guest_width, in.env_ui_guest_height,
                               in.env_ui_output_width, in.env_ui_output_height, native_coords),
                0u};
    }

    // Non-UI target: pick the active scene reference. Across the frame N UI -> frame N+1 G-buffer
    // boundary, live env_scene_size is temporarily 0; fall back to the sticky configured scene
    // parameters so GXWorker predicts the G-buffer scene scale accurately.
    std::uint32_t ref_scene_size = in.env_scene_size;
    std::array<float, 2> ref_scale = in.env_target_scale;
    bool from_configured = false;
    if (ref_scene_size == 0) {
        if (!in.ui_scale_fix_enabled || in.env_configured_scene_size == 0) {
            return {{1.0f, 1.0f}, 0u};
        }
        ref_scene_size = in.env_configured_scene_size;
        ref_scale = in.env_configured_scene_scale;
        from_configured = true;
    }

    if (in.scale_predict_enabled) {
        const std::uint32_t scene_w = ref_scene_size & 0xFFFFu;
        const std::uint32_t scene_h = ref_scene_size >> 16;
        if (from_configured) {
            // When extrapolating across a frame boundary from configured_scene_size, require an
            // explicit target-dimension match to avoid mis-scaling offscreen/shadow passes.
            if (!TargetMatchesSceneDimensions(in.target_width, in.target_height, scene_w,
                                              scene_h)) {
                return {{1.0f, 1.0f}, 0u};
            }
        } else if (scene_w != 0 && scene_h != 0 && in.target_width != 0 &&
                   in.target_height != 0 &&
                   !TargetMatchesSceneDimensions(in.target_width, in.target_height, scene_w,
                                                 scene_h)) {
            return {{1.0f, 1.0f}, 0u};
        }
    }

    return {ref_scale, ref_scene_size};
}

bool DmaRangeOverlapsAny(std::uint64_t addr, std::uint64_t size,
                         std::span<const DmaAddressRange> ranges) noexcept {
    if (size == 0 || ranges.empty()) {
        return false;
    }
    const std::uint64_t end = (size > ~std::uint64_t{0} - addr) ? ~std::uint64_t{0} : (addr + size);
    for (const DmaAddressRange& r : ranges) {
        if (r.end > r.begin && addr < r.end && end > r.begin) {
            return true;
        }
    }
    return false;
}

bool CanDeferDmaBeforeBatch(bool defer_enabled, bool batch_active, bool batch_in_open_pass,
                            bool scheduler_is_rendering, std::uint64_t dst, std::uint64_t src,
                            std::uint32_t num_bytes, bool dst_gds, bool src_gds,
                            std::span<const DmaAddressRange> target_ranges,
                            std::span<const DmaAddressRange> span_read_ranges,
                            bool any_ready_read_overlaps) noexcept {
    if (!batch_active) {
        return true;
    }
    if (!defer_enabled || dst_gds || src_gds || num_bytes == 0 || batch_in_open_pass ||
        scheduler_is_rendering) {
        return false;
    }
    if (DmaRangeOverlapsAny(dst, num_bytes, target_ranges)) {
        return false;
    }
    if (src != 0 && DmaRangeOverlapsAny(src, num_bytes, target_ranges)) {
        return false;
    }
    // WAR hazard: an already-accumulated span in the pending batch reads [dst, dst + num_bytes).
    if (any_ready_read_overlaps || DmaRangeOverlapsAny(dst, num_bytes, span_read_ranges)) {
        return false;
    }
    return true;
}

} // namespace Vulkan::GameVkDirect
