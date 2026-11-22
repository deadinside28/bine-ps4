// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Game profiles: what the translator knows about one game, kept out of its core. The core (the
// command processor, the caches, the shader recompiler) runs any game on its generic paths and
// asks the active profile only for the rest: hooks in the game's own code that announce its
// writes earlier than a write trap would, guest code known to write per-frame data, shaders with
// a known purpose. A game without a profile runs on the generic paths alone. One file per game
// (games/<game>.cpp) defines its profile; game_profile.cpp lists them.
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "shim/bb_env.h"

namespace Game {

/// Guest addresses [begin, end).
struct CodeRange {
    std::uint64_t begin = 0, end = 0;
};

/// A function of the game a mod may hook by name (`hook("bloodborne.analog_getter", f)`) instead
/// of spelling its byte signature. The signature is scanned in the loaded image like any other.
struct NamedCode {
    const char* name = nullptr;
    const char* signature = nullptr;
};

/// A host shader that runs instead of a captured program, by its GCN program hash. It must use
/// the captured program's buffers as its bindings in the same order and the same PushData block;
/// the compute pipeline keeps the layout the translator made for the captured program.
struct ReplacementShader {
    std::uint64_t pgm_hash = 0;
    const char* env = nullptr;  ///< the variable that turns it on (BB_*); off when unset
    const char* name = nullptr; ///< for the log
    const std::uint32_t* spirv = nullptr;
    std::size_t spirv_words = 0;
    /// The captured program's buffer count (0: no check): the replacement binds them in order.
    /// The captured program's own buffers come first; the translator's own (the page table, the
    /// fault buffer) may follow and the replacement may leave them unread.
    std::size_t expected_buffers = 0;
    /// Optional variant compiled with INF_SORT_VERIFY (its counters go through a device address
    /// taken from the push data).
    const char* verify_env = nullptr;
    const std::uint32_t* verify_spirv = nullptr;
    std::size_t verify_words = 0;
};

/// What the core offers a profile's hooks.
struct CoreServices {
    /// The game handed out GPU memory [address, address + size): what the GPU had there is dead.
    void (*fresh_range)(std::uint64_t address, std::uint64_t size) = nullptr;
    /// The game freed GPU memory [address, address + size) (a heap block): its VRAM copies go.
    void (*dead_range)(std::uint64_t address, std::uint64_t size) = nullptr;
    /// The game allocated [address, address + size) (a heap block): VRAM copies stay within it.
    void (*live_range)(std::uint64_t address, std::uint64_t size) = nullptr;
};

struct Profile {
    const char* name = nullptr;
    /// The param.sfo TITLE_IDs it is for.
    std::span<const char* const> serials;
    /// Hooks in the game's code (each checks the bytes it replaces: another build of the game is
    /// left alone). They make the core learn of writes sooner; it does not depend on them for
    /// what it shows (write traps catch what nobody announces).
    void (*install_hooks)(const CoreServices& services) = nullptr;
    /// Guest code known to write per-frame data into GPU memory: the blocks it writes stay in
    /// the game's memory from its first write instead of after a few frames.
    std::span<const CodeRange> dynamic_writers;
    /// A compute shader (GCN program hash) that only copies buffers, into memory the translator
    /// reads on the CPU: its stores go through to the game's memory; 0 = none known.
    std::uint64_t buffer_copy_shader = 0;
    /// The v2 compute translator may take this game's dispatches. Off for a game whose modules
    /// write wrong buffer data (the removed v1-vs-v2 verifier reported it) until it is fixed;
    /// BB_SHADER_V2_COMPUTE=1 still forces them for a bisection.
    bool shader_v2_compute = true;
    /// Host shaders that run in place of captured programs (render/shader_replace); each is
    /// behind its own variable, off by default.
    std::span<const ReplacementShader> replacement_shaders;
    /// Its hooks make the game's camera follow the output's aspect ratio (a wider output sees
    /// more to the sides). Without them an output of another shape keeps the game's 16:9 picture
    /// in its middle: drawn wider, the game's own shading (data packed per pixel column) breaks.
    bool camera_aspect = false;
    /// The game's direct memory allocations (bit i: its i-th, in order) the GPU never uses: they
    /// get no GPU memory and stay in the runtime's memfd (RAM only as the game touches them).
    /// Should the GPU bind them after all, the arena serves it (copies). BB_HOST_ONLY_DEFAULT=0: none.
    std::uint64_t host_only_allocations = 0;
    /// Its display pass may be replaced by FSR 1 over the finished frame (upscale/inf_display_fsr1;
    /// BB_INF_FSR1=1 turns it on, off by default).
    bool display_fsr1 = false;
    /// Its video-out buffers are B8G8R8A8 in memory while the guest render targets are R8G8B8A8
    /// (the game's display pass swaps channels): the host image of display_fsr1 must be BGRA.
    bool display_bgra = false;
    /// Whether the game's indirect draws are checked on the GPU before a draw (vk_indirect_guard).
    /// Off for a game whose indirect draws are known safe: the guard is a compute dispatch and
    /// ends the render pass the draw is in. Indirect dispatches stay guarded on every game.
    bool indirect_draw_guard = true;
    /// v2 code generation: one lane select per written VGPR at the end of an EXEC stretch
    /// (BB_V2_DEFER_LANE_SELECT) and the stretch's vector-only instructions in a structured if on the
    /// lane's EXEC bit (BB_V2_LANE_REGIONS). Both are on for every game; a profile names a value
    /// only to turn one off (then every program of that game keeps the per-write select path).
    /// Measured on Bloodborne: its heavy fragment programs got cheaper (Steam Deck +9-11 % FPS,
    /// GPU work a frame -25 %). The variables override the profile both ways.
    std::optional<bool> v2_defer_lane_select;
    std::optional<bool> v2_lane_regions;
    /// Functions mods may name in `hook()` (the mods' Lua SDK, shim/bbport_mod_lua.cpp).
    std::span<const NamedCode> mod_functions;
};

/// One value of a game's knowledge profile (profiles/<game>.toml, docs/MODDING.md). The file
/// says what the game's content means in terms a mod can use: which program hash is the player,
/// which bone is the hip, which byte signature is a function. A program hash is the hex text
/// the frame debugger shows (an integer in the file works too); a table is a section
/// ([character.bones]).
enum class ProfileValueType : std::uint8_t {
    None,
    String,
    Integer,
    Float,
    Boolean,
    Array,
    Table,
};

struct ProfileValue {
    ProfileValueType type = ProfileValueType::None;
    std::string text;
    std::int64_t integer = 0;
    double number = 0.0;
    bool boolean = false;
    std::vector<ProfileValue> array;
    /// Order kept: files are small, and a profile reads better in its own order.
    std::vector<std::pair<std::string, ProfileValue>> table;

    /// A field of a table, or null.
    [[nodiscard]] const ProfileValue* Field(std::string_view name) const;
};

/// The value at a dotted key (`render.player_vs`) of the active game's knowledge profile, or
/// null. An empty string, array or table counts as unknown: a profile uses it to mark a fact
/// that has not been found yet (TODO).
const ProfileValue* Lookup(std::string_view key);

/// The program hash for a mod's shader alias: `name` is `grass` (or `grass.vs`), `stage` is `vs`
/// or `ps`; looks up `render.grass_vs`. False when the profile has no such hash (0 is unknown).
bool ResolveShaderAlias(std::string_view name, std::string_view stage, std::uint64_t& hash);

/// Loads the knowledge profile for the game: profiles/<serial>.toml, a file whose [profile]
/// serials name it, or <slug of profile_name>.toml, the first found in the search folders
/// (BB_GAME_PROFILES_DIR, else <data>/profiles, <user>/profiles, ./profiles). Never fails the
/// game: a bad file is logged and the rest of the port runs.
void LoadKnowledge(const char* serial, const char* profile_name);

/// Forgets the loaded profile (Select and the tests).
void ResetKnowledge();

/// Test seam: one folder only, no BB_GAME_PROFILES_DIR and no default folders.
bool LoadKnowledgeForTest(const char* folder, const char* serial, const char* profile_name);

/// Chooses the profile for the game by its TITLE_ID (bbgpu_init). BB_GAME_PROFILE=none runs the
/// game as an unknown one (no profile), for checking the generic paths.
void Select(const char* serial);

/// The active profile, or nullptr (an unknown game, or BB_GAME_PROFILE=none).
const Profile* Active();

/// The active profile's buffer copy shader, or 0.
inline std::uint64_t BufferCopyShader() {
    const Profile* profile = Active();
    return profile ? profile->buffer_copy_shader : 0;
}

/// Whether the active profile lets the v2 compute translator take its dispatches.
inline bool ShaderV2Compute() {
    const Profile* profile = Active();
    return profile == nullptr || profile->shader_v2_compute;
}

/// Whether the active profile guards indirect draw arguments on the GPU before draws.
inline bool IndirectDrawGuard() {
    const Profile* profile = Active();
    return !profile || profile->indirect_draw_guard;
}

/// v2 code generation switches: the variable when set (=0/=1), else the active profile.
/// -1: the variable is not set; else its value (read once: the module key asks per pipeline).
inline int EnvSwitch(const char* name) {
    return bb_env(name) == nullptr ? -1 : (bb_env_on(name) != 0 ? 1 : 0);
}
inline bool V2DeferLaneSelect() {
    static const int env = EnvSwitch("BB_V2_DEFER_LANE_SELECT");
    if (env >= 0) {
        return env != 0;
    }
    const Profile* profile = Active();
    return !profile || profile->v2_defer_lane_select.value_or(true);
}
inline bool V2LaneRegions() {
    static const int env = EnvSwitch("BB_V2_LANE_REGIONS");
    if (env >= 0) {
        return env != 0;
    }
    const Profile* profile = Active();
    return !profile || profile->v2_lane_regions.value_or(true);
}
/// BB_V2_ACCESS_WORDS: a multi-dword access of the plain V# path is addressed by one dword
/// index plus the word offset, so the words stay adjacent for the driver's widening. Read each
/// time (not latched): it changes the emitted module and the module key asks the same question.
inline bool V2AccessWords() {
    return bb_env_on("BB_V2_ACCESS_WORDS") != 0;
}
/// BB_V2_EXPORT_F16_DIRECT: a compressed export whose pair is V_CVT_PKRTZ_F16_F32 may send the
/// pair's float sources to an ABGR_FP16 attachment instead of packing and unpacking them.
inline bool V2ExportF16Direct() {
    return bb_env_on("BB_V2_EXPORT_F16_DIRECT") != 0;
}

/// Whether guest_rip is in code the active profile knows to write per-frame data.
bool IsDynamicWriter(std::uint64_t guest_rip);

/// Whether the active profile's camera follows the output's aspect ratio.
inline bool CameraAspect() {
    const Profile* profile = Active();
    return profile && profile->camera_aspect;
}

} // namespace Game
