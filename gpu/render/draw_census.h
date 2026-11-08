// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_DRAW_CENSUS=1 (diagnostics) — how much of a frame's draws the previous frame already
// had, and in what shape: the measure for reusing draws across frames (docs/DRAW_REUSE.ru.md).
//
// Each recorded draw is described by parts the recording thread already holds: the pipeline
// with the pass's attachments, the descriptors of its images and samplers, its buffers (with
// and without their offsets), its draw parameters and viewports, and its constants (the
// constant ring's bytes and the user data). A draw is looked up in the previous frame at
// several depths; the deepest match tells what a reuse would have had to redo.
#pragma once

#include "common/types.h"

namespace DrawCensus {

[[nodiscard]] bool Enabled();

struct Parts {
    u64 pipe = 0;      ///< pipeline + render pass attachments
    u64 textures = 0;  ///< image views, layouts, samplers
    u64 sizes = 0;     ///< every buffer binding's size, strides, the index type
    u64 buffers = 0;   ///< shader buffers read in place: handle, offset, size
    u64 vertices = 0;  ///< vertex and index buffers: handle, offset
    u64 guest_vertices = 0; ///< the same by the game's addresses (the V# ranges, the index base)
    u64 params = 0;    ///< draw counts, first vertex/instance, viewports, scissors
    u64 constants = 0; ///< bytes of the per-draw copies (constant ring, stream), user data
    u32 ring_bindings = 0, stream_bindings = 0, buffer_bindings = 0, vertex_bindings = 0;
};

/// The recording thread, for each draw (before it is recorded). `pass_begins`: it begins a
/// render pass. `frame`: BbStats::gpu_frames.
void Note(const Parts& parts, bool pass_begins, u64 frame);

} // namespace DrawCensus
