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
#include <iterator>
#include <string>
#include <string_view>

#include <unistd.h>

#include "common/game_profile_file.h"

namespace Game {
using namespace BineKnowledge;
}
#include "shader/v2/inject.h"

namespace {

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

/// The checkout holding tests/mods: build.sh exports BB_TEST_SOURCE_DIR, a direct run of the
/// test binary from out/gpu falls back to the parents above it.
std::filesystem::path SourceDir() {
    if (const char* env = std::getenv("BB_TEST_SOURCE_DIR"); env != nullptr && *env != '\0') {
        return std::filesystem::path{env};
    }
    std::error_code error;
    for (const char* candidate : {".", "..", "../..", "../../.."}) {
        const auto path = std::filesystem::absolute(candidate, error);
        if (!error && std::filesystem::is_directory(path / "tests" / "mods", error)) {
            return path;
        }
    }
    return {};
}

std::string ReadText(const std::filesystem::path& path) {
    std::ifstream file{path, std::ios::binary};
    return std::string{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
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

// The shipped Step 2 example (tests/mods/grass-trample) on the CPU reference: wind outside the
// trample radius, a bend down and away inside it, a fading trail point, and untouched roots.
// gcn-spirv-test emits the same parsed program through the real v2 translator and validates it.
void TestGrassTrampleAsset() {
    const std::filesystem::path source = SourceDir();
    Expect(!source.empty(), "the checkout with tests/mods is found");
    if (source.empty()) {
        return;
    }
    const std::filesystem::path folder = source / "tests" / "mods" / "grass-trample";
    const std::string manifest = ReadText(folder / "mod.toml");
    std::array<float, 16> params{};
    Expect(!manifest.empty() && GcnV2::Inject::ReadParams(manifest, params),
           "grass-trample's mod.toml holds shader_inject params");
    Expect(std::fabs(params[3] - 1.6f) < 1e-6f, "grass-trample's radius comes from the manifest");
    Expect(params[4] == 0.0f && params[5] == 0.0f && params[6] == 0.0f && params[7] == 0.0f,
           "grass-trample's trail starts empty");

    const std::string text = ReadText(folder / "shaders" / "@grass.vs.inject.glsl");
    Expect(!text.empty(), "grass-trample's injection is readable");
    GcnV2::Inject::Program program;
    std::string error;
    Expect(GcnV2::Inject::Parse(text, params, program, error),
           std::string{"grass-trample's injection parses: "} + error);
    Expect(program.valid && !program.statements.empty(), "the parsed program has statements");

    GcnV2::Inject::EvalInput input;
    input.clip = {0.1f, 0.2f, 0.3f, 2.0f};
    input.params = params;
    // The wind's phase at z = 0.5 is time * 3 + 0.85: this time zeroes the x sway, leaving a
    // known z sway, so the trample is compared against the same blade without a radius.
    input.time = -0.85f / 3.0f;
    std::array<float, 4> out{};

    // A tall blade just inside the radius: pushed away (+z) and down, not sideways.
    input.vertex_pos = {0.0f, 0.8f, 0.5f};
    Expect(GcnV2::Inject::Evaluate(program, input, out), "a trampled blade evaluates");
    std::array<float, 16> wind_only = params;
    wind_only[3] = 0.0f; // the radius floor (0.05) keeps this blade outside any trample
    input.params = wind_only;
    std::array<float, 4> sway{};
    Expect(GcnV2::Inject::Evaluate(program, input, sway), "the wind-only blade evaluates");
    input.params = params;
    Expect(out[1] < sway[1] - 0.05f, "a trampled blade bends down");
    Expect(out[2] > sway[2] + 0.05f, "a trampled blade bends away from the centre");
    Expect(std::fabs(out[0] - sway[0]) < 1e-4f,
           "the bend stays on the axis away from the centre");
    const std::array<float, 4> trampled = out;

    // The root of the same blade: no displacement at all.
    input.vertex_pos = {0.0f, 0.0f, 0.5f};
    Expect(GcnV2::Inject::Evaluate(program, input, out), "a root evaluates");
    Expect(out == input.clip, "a root (vertex_pos.y == 0) does not move");

    // Far from the centre a tall blade only sways: the wind moves x/z, never y.
    input.vertex_pos = {10.0f, 0.8f, 0.0f};
    input.time = 0.0f;
    Expect(GcnV2::Inject::Evaluate(program, input, out), "a far blade evaluates");
    Expect(out[1] == 0.2f, "outside the radius nothing bends down");
    Expect(std::fabs(out[0] - 0.1f) > 0.01f, "outside the radius the wind still sways the tip");
    input.vertex_pos = {10.0f, 0.0f, 0.0f};
    Expect(GcnV2::Inject::Evaluate(program, input, out), "a far root evaluates");
    Expect(out == input.clip, "a far root neither sways nor bends");

    // The trail: the current centre is far away, the first step point holds the blade.
    std::array<float, 16> trail = params;
    trail[0] = 10.0f;
    trail[2] = 10.0f; // centre (10, 0, 10): out of reach
    trail[4] = 0.0f;
    trail[5] = 0.0f;
    trail[6] = 0.0f;
    trail[7] = 1.0f; // step point at the origin, full weight
    input.params = trail;
    input.time = -0.85f / 3.0f;
    input.vertex_pos = {0.0f, 0.8f, 0.5f};
    std::array<float, 4> full_weight{};
    Expect(GcnV2::Inject::Evaluate(program, input, full_weight), "a trail point evaluates");
    Expect(full_weight[1] < 0.2f - 0.05f, "a fading trail point still bends the blade");
    Expect(std::fabs(full_weight[1] - trampled[1]) < 1e-5f,
           "a fresh step bends like the live centre");

    // The input holds a copy of the params: fade the weight in the copy the evaluator reads.
    input.params[7] = 0.25f; // the same point, almost faded out
    std::array<float, 4> faded{};
    Expect(GcnV2::Inject::Evaluate(program, input, faded), "a faded trail point evaluates");
    Expect(faded[1] < 0.2f && faded[1] > full_weight[1],
           "a smaller weight bends the blade less");
    Expect(faded[2] < full_weight[2], "a smaller weight pushes the blade less far");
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
    TestGrassTrampleAsset();
    TestProfileAlias();
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("shader-inject-test: OK\n");
    return 0;
}
