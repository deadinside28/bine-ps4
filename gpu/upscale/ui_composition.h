// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Vulkan::UiComposition {

enum class Background { None, Copy, Temporal };

// UI composition must not require scene depth/camera or an active FSR context.
constexpr Background Choose(bool scaled, bool ui_draw, bool scene_ready, bool fsr_active) {
    if (!scaled || !ui_draw) {
        return Background::None;
    }
    return scene_ready && fsr_active ? Background::Temporal : Background::Copy;
}

inline bool NativeViewport(float width, float height) {
    return std::abs(std::abs(width) - 1920.0f) < 0.5f &&
           std::abs(std::abs(height) - 1080.0f) < 0.5f;
}

// Scaleform draws, including the first stencil/movie pass. A native-size viewport
// alone also matches every fullscreen post pass when guest targets stay at 1080p.
constexpr bool MovieShader(uint64_t hash) {
    return hash == 0x34e8a281 || hash == 0x81d336ce || hash == 0x09957251 ||
           hash == 0x24042a9b || hash == 0xa400228b ||
           // The title menu while it animates (its highlight): without these its frames were
           // shown at the game's 1080p between output-size ones, a flicker (BB_UI_TRACE=1).
           hash == 0xbb4d5f8c || hash == 0xe94b5b06 || hash == 0x9951d199 ||
           hash == 0x44072322 || hash == 0xa334a845;
}

// Where a pass drawn into the output-size image goes: it fills the output. The game's UI is drawn
// for the output's aspect ratio already: its Scaleform movies show their wider (taller) view
// squeezed into the 1920x1080 frame (BbGuestHooks: their viewport has the output's pixel aspect
// ratio), which the output stretches back.
inline std::array<float, 2> Scale(uint32_t guest_width, uint32_t guest_height, uint32_t output_width,
                                  uint32_t output_height, bool native_coordinates) {
    return {float(output_width) / float(native_coordinates ? 1920 : guest_width),
            float(output_height) / float(native_coordinates ? 1080 : guest_height)};
}

// Where the game's 16:9 screen ends in such a frame (normalized, at most 1): x on a wider output,
// y on a taller one.
inline std::array<float, 2> ScreenEdges(uint32_t output_width, uint32_t output_height) {
    const float k = float(output_width) * 1080.0f / (float(output_height) * 1920.0f);
    return {std::min(1.0f, 1.0f / k), std::min(1.0f, k)};
}

// The UI's full-screen fills and backgrounds (the menus' dimming, fades) reach the output's
// edges: their vertices in the corners of the game's screen, or past them, are moved to the
// output's corners by the vertex shader (push constant motion_param: the screen's edges, x in the
// high 16 bits, y in bits 1-15, bit 0 set when clip space +y is the bottom of the screen (the
// draw's viewport y scale positive); EmitUiEdgeStretch). 0: none.
inline uint32_t EdgeParam(float edge_x, float edge_y, bool y_down) {
    const auto q = [](float f, float max) { return uint32_t(std::lround(std::clamp(f, 0.0f, 1.0f) * max)); };
    return std::max(2u, q(edge_x, 65535.0f) << 16 | q(edge_y, 32767.0f) << 1) | (y_down ? 1u : 0u);
}

// Per-draw UI edge stretch decision shared by inline (Rasterizer::UiEdgeStretch) and D1
// (GameVkDirect) paths. Full-screen pictures (e.g. 2048x1024 title art), font glyph atlases
// (2048x2048), stencil-masked UI, clip-disabled draws, and motion-vector draws keep their
// 16:9 proportions (returns 0). Non-masked full-screen fills/fades snap their 16:9 corners
// to any non-16:9 output aspect ratio (21:9, 16:10, 4:3, etc.).
struct EdgeStretchInput {
    uint32_t output_width = 0;
    uint32_t output_height = 0;
    bool native_ui = false;
    bool native_viewport = false;
    bool clip_disabled = false;
    bool motion_vectors = false;
    bool stencil_active = false;
    bool allow_big_textures = false;
    bool has_primary_texture = false;
    bool primary_texture_known = true;
    uint32_t primary_tex_width = 0;
    uint32_t primary_tex_height = 0;
    bool y_down = false;
};

inline uint32_t DrawEdgeParam(const EdgeStretchInput& in) noexcept {
    if (!in.native_ui || !in.native_viewport || in.clip_disabled || in.motion_vectors ||
        in.stencil_active || in.output_width == 0 || in.output_height == 0) {
        return 0u;
    }
    const auto edges = ScreenEdges(in.output_width, in.output_height);
    if (edges[0] >= 1.0f && edges[1] >= 1.0f) {
        return 0u;
    }
    if (in.has_primary_texture && !in.allow_big_textures) {
        if (!in.primary_texture_known || in.primary_tex_width >= 2048u ||
            in.primary_tex_height >= 2048u) {
            return 0u;
        }
    }
    return EdgeParam(edges[0], edges[1], in.y_down);
}

// Tracks whether the off-screen UI image still holds the latest UI across frames where the guest
// only re-presents its display buffer without redrawing UI (e.g., title/menu idle loops).
struct PersistentRedirect {
    bool ui_image_valid = false;
    bool ui_color_drawn_without_redirect = false;

    constexpr void OnUiPhase() noexcept {
        ui_image_valid = true;
        ui_color_drawn_without_redirect = false;
    }

    constexpr void OnSceneStart() noexcept {
        ui_image_valid = false;
        ui_color_drawn_without_redirect = false;
    }

    constexpr void OnNonDisplayTarget(bool same_ui_color) noexcept {
        if (same_ui_color) {
            ui_color_drawn_without_redirect = true;
        } else {
            ui_image_valid = false;
            ui_color_drawn_without_redirect = false;
        }
    }

    [[nodiscard]] constexpr bool CanPreserveUiImage(bool keep_redirect, bool same_ui_color,
                                                    bool has_scene_depth,
                                                    bool ui_resources_match) const noexcept {
        return keep_redirect && ui_image_valid && same_ui_color && !has_scene_depth &&
               ui_resources_match;
    }

    // Returns the new display_redirect for the frame's display pass.
    constexpr bool OnFrameStart(bool keep_redirect, bool ui_phase, bool scaled,
                              bool output_changed, bool has_ui_image) noexcept {
        if (!keep_redirect) {
            return ui_phase;
        }
        if (ui_phase) {
            OnUiPhase();
        } else if (!scaled || output_changed || !has_ui_image || ui_color_drawn_without_redirect) {
            OnSceneStart();
        }
        return ui_image_valid;
    }
};

} // namespace Vulkan::UiComposition
