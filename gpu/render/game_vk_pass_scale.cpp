// SPDX-License-Identifier: MPL-2.0
// Pure pass-scale / UI-redirect prediction and pre-pass DMA deferral helpers for GameVkDirect.

#include "render/game_vk_pass_scale.h"

namespace Vulkan::GameVkDirect {

namespace {

constexpr std::uint32_t kTilePadSlack = 128u;
constexpr std::uint32_t kViewportMatchSlack = 16u;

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

[[nodiscard]] bool InferredMatchesSceneDimensions(std::uint32_t inferred_w,
                                                  std::uint32_t inferred_h,
                                                  std::uint32_t scene_w,
                                                  std::uint32_t scene_h) noexcept {
    if (scene_w == 0 || scene_h == 0 || inferred_w == 0 || inferred_h == 0) {
        return false;
    }
    const std::uint32_t dw = inferred_w > scene_w ? (inferred_w - scene_w) : (scene_w - inferred_w);
    const std::uint32_t dh = inferred_h > scene_h ? (inferred_h - scene_h) : (scene_h - inferred_h);
    return dw <= kViewportMatchSlack && dh <= kViewportMatchSlack;
}

} // namespace

PassScaleOutput ResolveEffectivePassScale(const PassScaleInput& in) noexcept {
    if (!in.scale_key_enabled) {
        return {in.env_target_scale, in.env_scene_size};
    }

    bool is_ui_target = false;
    if (!in.ui_scale_fix_enabled) {
        // Legacy behaviour (BB_GAME_VK_DIRECT_UI_SCALE_FIX=0).
        // A depth-only or color-disabled pass (cb0_addr == 0) outside UI phase is never a UI
        // redirect pass even when it binds the same depth buffer as the UI pass.
        is_ui_target =
            in.env_ui_output_width != 0 &&
            ((in.cb0_addr != 0 && in.cb0_addr == in.env_ui_color_addr) ||
             (in.cb0_addr == 0 && in.db_addr != 0 &&
              (!in.depth_no_ui_scale_enabled || in.ui_phase_active || in.ui_phase_predicted) &&
              (in.db_addr == in.env_ui_depth_addr || in.raw_cb0_addr == in.env_ui_color_addr)));
        if (is_ui_target && in.sliced_fix_enabled && in.cb0_addr == 0 &&
            in.env_ui_guest_width != 0 && in.env_ui_guest_height != 0) {
            if (in.target_width != 0 && in.target_height != 0) {
                if (!TargetMatchesSceneDimensions(in.target_width, in.target_height,
                                                  in.env_ui_guest_width, in.env_ui_guest_height)) {
                    is_ui_target = false;
                }
            } else if (in.inferred_width != 0 && in.inferred_height != 0 && !in.native_viewport) {
                if (!InferredMatchesSceneDimensions(in.inferred_width, in.inferred_height,
                                                    in.env_ui_guest_width,
                                                    in.env_ui_guest_height)) {
                    is_ui_target = false;
                }
            } else if (!in.has_ps && in.db_addr != in.env_ui_depth_addr) {
                is_ui_target = false;
            }
        }
    } else if (in.env_ui_output_width != 0 && in.env_ui_output_height != 0 &&
               in.active_color_count <= 1u &&
               (in.ui_phase_active || in.ui_phase_predicted)) {
        const bool guest_size_matches =
            in.env_ui_guest_width == 0 || in.env_ui_guest_height == 0 ||
            in.target_width == 0 || in.target_height == 0 ||
            TargetMatchesSceneDimensions(in.target_width, in.target_height,
                                         in.env_ui_guest_width, in.env_ui_guest_height);
        if (in.cb0_addr != 0) {
            // TemporalUpscaler::OnDraw adopts a newly bound UI stencil/depth buffer via
            // PrepareUiDepth(depth) whenever color == ui_color.
            is_ui_target = guest_size_matches &&
                           ((in.cb0_addr == in.env_ui_color_addr) ||
                            (in.ui_phase_predicted && !in.matches_scene_rt_addr));
        } else if (in.db_addr != 0) {
            is_ui_target =
                (in.env_ui_depth_addr != 0 && in.db_addr == in.env_ui_depth_addr &&
                 (in.raw_cb0_addr == 0 || in.raw_cb0_addr == in.env_ui_color_addr)) ||
                (in.raw_cb0_addr != 0 && in.raw_cb0_addr == in.env_ui_color_addr &&
                 guest_size_matches);
        }
    }

    if (is_ui_target) {
        const bool native_coords = in.env_ui_native_ui && in.native_viewport;
        return {ComputeUiScale(in.env_ui_guest_width, in.env_ui_guest_height,
                               in.env_ui_output_width, in.env_ui_output_height, native_coords),
                0u};
    }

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
        const std::uint32_t scene_w =
            in.scene_guest_width != 0 ? in.scene_guest_width : (ref_scene_size & 0xFFFFu);
        const std::uint32_t scene_h =
            in.scene_guest_height != 0 ? in.scene_guest_height : (ref_scene_size >> 16);
        if (in.target_width != 0 && in.target_height != 0) {
            if (scene_w != 0 && scene_h != 0 &&
                !TargetMatchesSceneDimensions(in.target_width, in.target_height, scene_w,
                                              scene_h)) {
                return {{1.0f, 1.0f}, 0u};
            }
        } else if (in.sliced_fix_enabled) {
            if (!in.matches_scene_rt_addr && scene_w != 0 && scene_h != 0) {
                const bool has_inferred = in.inferred_width != 0 && in.inferred_height != 0;
                const bool inferred_matches =
                    has_inferred &&
                    InferredMatchesSceneDimensions(in.inferred_width, in.inferred_height, scene_w,
                                                   scene_h);
                if (has_inferred && !inferred_matches) {
                    return {{1.0f, 1.0f}, 0u};
                }
                if (!has_inferred && (!in.has_ps || !in.has_color_output)) {
                    return {{1.0f, 1.0f}, 0u};
                }
                if (from_configured && !inferred_matches) {
                    return {{1.0f, 1.0f}, 0u};
                }
            } else if (from_configured && !in.matches_scene_rt_addr) {
                return {{1.0f, 1.0f}, 0u};
            }
        } else if (from_configured) {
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
    if (any_ready_read_overlaps || DmaRangeOverlapsAny(dst, num_bytes, span_read_ranges)) {
        return false;
    }
    return true;
}

} // namespace Vulkan::GameVkDirect
