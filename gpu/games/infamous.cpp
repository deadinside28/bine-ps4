// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// inFAMOUS Second Son (CUSA00004, 1.07): what the translator knows about it. The game draws its
// scene and UI into one render-size target and stretches that finished frame to the video-out
// size (patches.xml "Render at 1280x720" / "Render at 960x540"); display_fsr1 lets
// upscale/inf_display_fsr1 do that stretch with FSR 1 instead (BB_INF_FSR1=1, off by default).
#include "game_profile.h"

#include <iterator>

#include "bbgpu/shaders/inf_particle_sort_comp.h"
#include "bbgpu/shaders/inf_particle_sort_verify_comp.h"

namespace Game {
namespace {
constexpr const char* Serials[] = {"CUSA00004"};

// cs_0xa16fa93a: the particle-list merge (art/cache/all_shaders.xpps; see
// docs/inf_particle_sort.md). It reads lanes' storage writes with no barrier between the steps
// of one dispatch, and its width loop never ends on a zero width. The replacement keeps the
// merge and the buffer toggling and adds the group barrier; off until an A/B proves it.
constexpr ReplacementShader InfReplacementShaders[] = {
    {
        .pgm_hash = 0xa16fa93aull,
        .env = "BB_INF_PARTICLE_SORT",
        .name = "infamous particle sort",
        .spirv = INF_PARTICLE_SORT_COMP,
        .spirv_words = std::size(INF_PARTICLE_SORT_COMP),
        .expected_buffers = 5,
        .verify_env = "BB_INF_PARTICLE_SORT_VERIFY",
        .verify_spirv = INF_PARTICLE_SORT_VERIFY_COMP,
        .verify_words = std::size(INF_PARTICLE_SORT_VERIFY_COMP),
    },
};

/// Safe production defaults for inFAMOUS Second Son:
/// - `BB_V2_READY=full` + `BB_GAME_VK_DIRECT=1`; Stage 1/2 (`BB_GAME_VK_DIRECT_HOOK_DIRECT`,
///   `BB_ZERO_CP_ASSEMBLER`) remain safe opt-in `"0"` until full hardware sign-off.
/// - `BB_IMAGE_DCC_RT=1`: achieves 48/48 (100%) DCC at 960x540 and 35/43 at 1280x720.
constexpr EnvDefault InfamousEnvDefaults[] = {
    {"BB_V2_READY", "full"},
    {"BB_GAME_VK_DIRECT", "1"},
    {"BB_GAME_VK_DIRECT_HOOK_DIRECT", "0"},
    {"BB_ZERO_CP_ASSEMBLER", "0"},
    {"BB_IMAGE_DCC_RT", "1"},
};
} // namespace

extern const Profile InfamousProfile = {
    .name = "inFAMOUS Second Son",
    .serials = Serials,
    // The v2 compute modules write wrong buffer data here: the removed v1-vs-v2 verifier on the
    // bridge reported, for example, cs 58652d72: 2596 of 3936 written bytes differ, one buffer's
    // dwords get stray high bits (old 00000051, v2 2b380051). With compute v2 the game dies within
    // seconds of the bridge level load (guest signal 11 at a fixed offset with a garbage address,
    // or a host fault in BufferCache::GetArena); BB_SHADER_V2_COMPUTE=0 stops it. A deny list
    // built from the crashing run does not: the compute program hashes differ between runs.
    // Keep the game's dispatches on the old pipeline until the translation is fixed;
    // BB_SHADER_V2_COMPUTE=1 forces them back for a bisection.
    .shader_v2_compute = false,
    .replacement_shaders = InfReplacementShaders,
    .display_fsr1 = true,
    .display_bgra = true,
    // The draw-side indirect guard stays on: G14 turned it off for ~245 indirect draws a frame
    // without measuring the price, and an unguarded streamed instance count (seen: ~1.1e9) goes
    // straight into vkCmdDraw*Indirect and can take the device down. BB_INDIRECT_DRAW_GUARD=0 is
    // the manual rollback; indirect *dispatches* stay guarded on every game.
    .indirect_draw_guard = true,
    .env_defaults = InfamousEnvDefaults,
};

} // namespace Game
