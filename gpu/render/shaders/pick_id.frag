#version 460
// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport frame picker: a flat draw-ID fragment shader for an R32_UINT target. The rasterizer
// replays the draw with the game's vertex stage, so coverage and depth-independent order match;
// the ID arrives in PushData::scene_size (offset 124), which a vertex stage never reads.
layout(push_constant) uniform Aux {
    uint pad[31];
    uint draw_id;
} aux;

layout(location = 0) out uint out_id;

void main() {
    out_id = aux.draw_id;
}
