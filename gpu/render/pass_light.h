// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the pass pool's light recorder (plan 2b-2b, slice S1). A pool pass whose draws are all
// Ready is certified once: its render targets and its beginning are resolved once, then every
// Ready draw records without the per-draw admission (V2Ready gate) and publication checks, and
// without the render-target lookup. A draw that does not fit records the ordinary way, in the
// same segment (the per-draw rollback of docs/PASS_POOL.ru.md).
#pragma once

#include <cstdint>

namespace VideoCore {
class TextureCache;
} // namespace VideoCore

namespace Vulkan {

class Rasterizer;
class GraphicsPipeline;
struct PreparedDraw;

namespace PassLight {

/// Why a draw did not take the light path (the counters name them by index).
enum class Refusal : std::uint8_t {
    None,      ///< the light path takes it
    Off,       ///< BB_PASS_LIGHT is off
    Shadow,    ///< =shadow: counted, recorded the ordinary way
    NotPool,   ///< not a pass worker's draw
    PassMixed, ///< =1: this pool pass already saw a draw that is not Ready
    NoPipeline,
    NotReady,  ///< the pipeline is the non-Ready fallback
    Motion,    ///< motion vectors (the upscaler's history)
    Display,   ///< the display pass (it ends the frame)
    ZeroCount, ///< nothing to draw
    Unavailable,
    MipBias,   ///< the upscaler's scene mip bias is active
    Pending,   ///< work the Ready tables must publish first
    Epoch,     ///< the Ready tables' epoch moved
    NotAllowed,///< V2Ready::RecordAllowed refused
    Count
};

/// BB_PASS_LIGHT=1 / =mixed (read once): the light path records.
[[nodiscard]] bool Enabled();
/// BB_PASS_LIGHT=shadow (read once): the decision and its counters, the ordinary recording.
[[nodiscard]] bool Shadow();
/// BB_PASS_LIGHT=mixed: light every Ready draw, not only those of a whole-Ready pass.
[[nodiscard]] bool Mixed();

/// The decision on facts: the unit test drives this, the worker fills them from the packet.
[[nodiscard]] Refusal Decide(bool off, bool shadow, bool mixed, bool pool_worker, bool pass_open,
                             bool pass_certified, bool pipeline_ready, bool motion, bool display,
                             bool zero_count, bool available, bool mip_bias, bool pending,
                             bool epoch_ok, bool record_allowed) noexcept;

/// A pass worker opened/closed a pool pass.
void NotePassStart();
void NotePassEnd();
/// A pass worker's packet: a draw whose pipeline is Ready, or anything else.
void NoteDraw(bool ready);

/// The record entry is Rasterizer::DrawLight (rasterizer.h, defined in pass_light.cpp): it asks
/// Wants' facts, records light when the decision is None and the ordinary way otherwise.

/// True inside the light record for a draw (DrawRecord/BeginDraw skip what the pass certified).
[[nodiscard]] bool Active() noexcept;
/// The next ordinary draw of this pass should capture it (a new pass began, or a light draw
/// found the captured state stale).
[[nodiscard]] bool NeedCapture() noexcept;
/// A light draw that binds one of the pass's own targets (a feedback loop) or a target the
/// image cache wants rebound: the ordinary beginning must decide its layout and re-resolve it.
/// The captured state is dropped (the open pass no longer matches it).
[[nodiscard]] bool TargetsNeedOrdinaryBegin(VideoCore::TextureCache& bine_cache);

/// The refusal names, for the report line.
[[nodiscard]] const char* RefusalName(Refusal refusal) noexcept;

} // namespace PassLight
} // namespace Vulkan
