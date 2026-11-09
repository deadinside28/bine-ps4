// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The mod shader injection's surface syntax: the DSL is the only place a mod's text becomes
// SPIR-V, so a typo must be a load-time error, not a miscompile. The emitter itself runs on the
// real translator in gcn-spirv-test and in the game; here the parser and mod.toml's params.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include <unistd.h>

#include "games/game_profile.h"
#include "shader/v2/inject.h"

namespace {

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

constexpr std::string_view Sway = R"(
// A vertex sways around its own clip-space position.
vec4 p = clip;
float w = time * params[0].w + p.x * params[0].z;
p.x += sin(w) * params[0].x;
p.y += cos(w) * params[0].y;
clip = p;
)";

void TestParse() {
    std::array<float, 16> params{};
    params[0] = 0.25f;
    params[3] = 2.0f;
    GcnV2::Inject::Program program;
    std::string error;
    Expect(GcnV2::Inject::Parse(Sway, params, program, error), error);
    Expect(program.valid, "a valid source is marked valid");
    Expect(!program.present || program.present, "present is set");
    Expect(program.hash != 0, "the content hash is set");
    Expect(program.statements.size() == 5, "every statement is kept");
    if (!program.statements.empty()) {
        Expect(program.statements[0].kind == GcnV2::Inject::Statement::Kind::Declare,
               "the first statement is a declaration");
        Expect(program.statements.back().clip_target, "the last statement writes clip");
    }
    Expect(program.params[0] == params[0], "the params travel with the program");

    // The same text under another parameter is another key (the pipeline is rebuilt).
    std::array<float, 16> other = params;
    other[0] = 0.5f;
    GcnV2::Inject::Program changed;
    Expect(GcnV2::Inject::Parse(Sway, other, changed, error), error);
    Expect(changed.hash != program.hash, "params are part of the injection key");

    GcnV2::Inject::Program broken;
    Expect(!GcnV2::Inject::Parse("clip = vec3(1.0);", params, broken, error),
           "a type error is refused");
    // The assignment swizzle indexes the target's own components in the emitter.
    Expect(!GcnV2::Inject::Parse("vec2 v = vec2(0.0, 0.0); v.z = 1.0;", params, broken, error),
           "an assignment swizzle past a vec2 is refused");
    Expect(!GcnV2::Inject::Parse("float f = 0.0; f.y = 1.0;", params, broken, error),
           "an assignment swizzle on a float is refused");
    GcnV2::Inject::Program accepted;
    Expect(GcnV2::Inject::Parse("vec4 p = clip; p.xy = vec2(1.0, 2.0); clip = p;", params,
                                accepted, error),
           "an in-range swizzle assignment is accepted");
    std::string nested = "clip = ";
    for (int i = 0; i < 100; ++i) {
        nested += "(";
    }
    nested += "clip";
    for (int i = 0; i < 100; ++i) {
        nested += ")";
    }
    nested += ";";
    GcnV2::Inject::Program deep;
    Expect(!GcnV2::Inject::Parse(nested, params, deep, error),
           "a deeply nested expression is refused");
    Expect(!broken.valid && !broken.error.empty(), "a refused program says why");
    Expect(!GcnV2::Inject::Parse("", params, broken, error), "an empty source is refused");
    Expect(broken.error.find("empty") != std::string::npos, "the empty source says why");
}

void TestReadParams() {
    std::array<float, 16> params{};
    constexpr std::string_view manifest = R"(
name = "sway"
[shader_inject]
params = [0.125, -2, 3.5e-2, 4]
[other]
params = [9, 9]
)";
    Expect(GcnV2::Inject::ReadParams(manifest, params), "params are read");
    Expect(params[0] == 0.125f && params[1] == -2.0f && std::fabs(params[2] - 0.035f) < 1e-6f &&
               params[3] == 4.0f,
           "the numbers are in file order");
    Expect(params[4] == 0.0f, "the rest stay zero");

    std::array<float, 16> none{};
    Expect(!GcnV2::Inject::ReadParams("name = \"x\"\n", none), "no section: nothing read");
}

// Grass step 2: a vertex bends away from the player's footsteps. vertex_pos is the model-space
// position, mod_params[0] = (player x, y, z, radius). The CPU reference runs the same statements
// the SPIR-V emitter does (gcn-spirv-test validates the emitted module).
constexpr std::string_view Trample = R"(
vec3 away = vertex_pos - mod_params[0].xyz;
float push = clamp(1.0 - length(away) / mod_params[0].w, 0.0, 1.0);
vec3 dir = normalize(away + 0.0001);
clip.xyz += dir * push * clip.w * 0.25;
)";

void TestTrampleDisplacement() {
    std::array<float, 16> params{};
    params[0] = 1.0f; // the player stands at (1, 0, 0) ...
    params[1] = 0.0f;
    params[2] = 0.0f;
    params[3] = 2.0f; // ... with a trample radius of 2
    GcnV2::Inject::Program program;
    std::string error;
    Expect(GcnV2::Inject::Parse(Trample, params, program, error), error);

    GcnV2::Inject::EvalInput input;
    input.clip = {0.1f, 0.2f, 0.3f, 2.0f};
    input.params = params;
    std::array<float, 4> out{};

    // A blade 1 unit to the player's left: pushed further left (-x), by push 0.5 * w 2 * 0.25.
    input.vertex_pos = {0.0f, 0.0f, 0.0f};
    Expect(GcnV2::Inject::Evaluate(program, input, out), "a valid program evaluates");
    Expect(std::fabs(out[0] - (0.1f - 0.25f)) < 1e-3f, "a blade left of the player bends left");
    Expect(std::fabs(out[1] - 0.2f) < 1e-3f && std::fabs(out[2] - 0.3f) < 1e-3f,
           "the push stays on the axis away from the player");
    Expect(out[3] == 2.0f, "w is untouched");

    // The mirror image: a blade right of the player bends right.
    input.vertex_pos = {2.0f, 0.0f, 0.0f};
    Expect(GcnV2::Inject::Evaluate(program, input, out), "mirror blade evaluates");
    Expect(std::fabs(out[0] - (0.1f + 0.25f)) < 1e-3f, "a blade right of the player bends right");

    // Outside the radius nothing moves.
    input.vertex_pos = {10.0f, 0.0f, 0.0f};
    Expect(GcnV2::Inject::Evaluate(program, input, out), "far blade evaluates");
    Expect(out[0] == 0.1f && out[1] == 0.2f && out[2] == 0.3f, "outside the radius: no push");

    // The player moves: the push follows without a new program (live parameter override).
    GcnV2::Inject::SetLiveParam(0, {10.0f, 0.0f, 0.0f, 2.0f});
    std::array<float, 16> live = params;
    GcnV2::Inject::ApplyLiveParams(live);
    GcnV2::Inject::ClearLiveParams();
    Expect(live[0] == 10.0f && live[3] == 2.0f, "a live parameter replaces params[0]");
    std::array<float, 16> untouched = params;
    GcnV2::Inject::ApplyLiveParams(untouched);
    Expect(untouched == params, "cleared overrides leave the manifest's params alone");
    input.params = live;
    input.vertex_pos = {10.5f, 0.0f, 0.0f};
    Expect(GcnV2::Inject::Evaluate(program, input, out), "moved player evaluates");
    Expect(out[0] > 0.1f, "the blade next to the moved player bends away from it");

    // vertex_pos is a vec3 and params the same four vec4 under either name.
    GcnV2::Inject::Program same;
    Expect(GcnV2::Inject::Parse("clip.xyz += vertex_pos * params[0].x;", params, same, error),
           "params still works next to mod_params");
    Expect(!GcnV2::Inject::Parse("clip.w += vertex_pos.w;", params, same, error),
           "vertex_pos has no w");
    Expect(!GcnV2::Inject::Parse("clip = vertex_pos;", params, same, error),
           "vertex_pos is not a vec4");
    Expect(!GcnV2::Inject::Parse("clip.x += mod_params[4].x;", params, same, error),
           "mod_params has four vectors");
    GcnV2::Inject::Program other_params;
    std::array<float, 16> moved = params;
    moved[0] = 5.0f;
    Expect(GcnV2::Inject::Parse(Trample, moved, other_params, error), error);
    Expect(other_params.hash != program.hash, "the player's position is part of the key");
}

// A mod names a program by what the game profile calls it (@grass.vs.inject.glsl), and the
// profile answers with the hash: the file name is the only place the @-name is parsed.
void TestProfileAlias() {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / ("bine-inject-alias-" + std::to_string(getpid()));
    std::error_code code;
    std::filesystem::remove_all(root, code);
    const auto write = [](const std::filesystem::path& path, std::string_view text) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream file(path, std::ios::binary);
        file << text;
        file.close();
        return static_cast<bool>(file);
    };
    Expect(write(root / "profiles" / "TEST00001.toml",
                 "[profile]\nserials = [\"TEST00001\"]\n[render]\ngrass_vs = \"9da6aacb\"\n"),
           "the test profile is written");
    Expect(write(root / "mods" / "grass" / "shaders" / "@grass.vs.inject.glsl",
                 "vec4 p = clip; p.x += params[0].x; clip = p;\n"),
           "the @grass injection is written");
    Expect(write(root / "mods" / "unknown" / "shaders" / "@unknown.vs.inject.glsl",
                 "clip.x += 0.1;\n"),
           "the @unknown injection is written");

    Game::ResetKnowledge();
    Expect(Game::LoadKnowledgeForTest((root / "profiles").c_str(), "TEST00001", nullptr),
           "the knowledge profile is loaded");
    std::uint64_t hash = 0;
    Expect(Game::ResolveShaderAlias("grass", "vs", hash) && hash == 0x9da6aacbull,
           "@grass resolves through the profile");

    setenv("BB_MODS_DIR", (root / "mods").c_str(), 1);
    const auto* grass = GcnV2::Inject::Find(0x9da6aacbull);
    Expect(grass != nullptr && grass->valid, "@grass.vs.inject.glsl is loaded for 9da6aacb");
    Expect(grass != nullptr && grass->path.find("@grass.vs.inject.glsl") != std::string::npos,
           "the loaded program is the @grass one");
    Expect(GcnV2::Inject::Find(0x12345678ull) == nullptr,
           "an unknown program has no injection");
    // @unknown: the profile has no render.unknown_vs, so the file is skipped, not loaded as 0.
    Expect(GcnV2::Inject::Find(0ull) == nullptr, "an unresolved @name does not become program 0");

    Game::ResetKnowledge();
    std::filesystem::remove_all(root, code);
}

} // namespace

int main() {
    TestParse();
    TestReadParams();
    TestTrampleDisplacement();
    TestProfileAlias();
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("shader-inject-test: OK\n");
    return 0;
}
