// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The game knowledge profile's file format and lookups (profiles/<game>.toml, docs/MODDING.md):
// a broken file must never take the game down, an empty value is "unknown", and a mod's @name
// must resolve to the hash the profile names.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "common/game_profile_file.h"

namespace Game {
using namespace BineKnowledge;
}

namespace {

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

std::filesystem::path TempDir(std::string_view name) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() /
                     ("bine-game-profile-" + std::string(name) + "-" + std::to_string(stamp));
    std::error_code error;
    std::filesystem::remove_all(dir, error);
    std::filesystem::create_directories(dir, error);
    return dir;
}

void Write(const std::filesystem::path& path, std::string_view text) {
    std::ofstream file{path, std::ios::binary};
    file << text;
}

void TestFormat() {
    const auto dir = TempDir("format");
    Write(dir / "CUSA00004.toml", R"(
# A game profile with every value a mod can read.
[profile]
name = "Test Game"
serials = ["CUSA00004", "CUSA09999"]

[render]
player_vs = "c77a0097"
empty_vs = ""
hex = 0xdead_beef
negative = -12
fraction = 1.5
truth = true

[character.bones]
Hip = "hips"
"Left Arm" = "left_arm"

[logic]
find_me = "C3 90"
trailing = "C5 F8 57 C0" # a comment after a value

[formats]
archives = ["BND4", "DCX"] # a value may be an array
)");
    Expect(Game::LoadKnowledgeForTest(dir.string().c_str(), "CUSA09999", nullptr),
           "a serial listed in the profile selects it");
    const Game::ProfileValue* name = Game::Lookup("profile.name");
    Expect(name != nullptr && name->type == Game::ProfileValueType::String &&
               name->text == "Test Game",
           "a string value");
    const Game::ProfileValue* player = Game::Lookup("render.player_vs");
    Expect(player != nullptr && player->type == Game::ProfileValueType::String &&
               player->text == "c77a0097",
           "a program hash is the hex text the frame debugger shows");
    const Game::ProfileValue* empty = Game::Lookup("render.empty_vs");
    Expect(empty == nullptr, "an empty string is unknown");
    const Game::ProfileValue* hex = Game::Lookup("render.hex");
    Expect(hex != nullptr && hex->integer == 0xdeadbeef, "underscores in a number");
    const Game::ProfileValue* negative = Game::Lookup("render.negative");
    Expect(negative != nullptr && negative->integer == -12, "a negative integer");
    const Game::ProfileValue* fraction = Game::Lookup("render.fraction");
    Expect(fraction != nullptr && fraction->type == Game::ProfileValueType::Float &&
               fraction->number == 1.5,
           "a floating-point value");
    const Game::ProfileValue* truth = Game::Lookup("render.truth");
    Expect(truth != nullptr && truth->type == Game::ProfileValueType::Boolean && truth->boolean,
           "a boolean");
    const Game::ProfileValue* bones = Game::Lookup("character.bones");
    Expect(bones != nullptr && bones->type == Game::ProfileValueType::Table,
           "a nested table");
    const Game::ProfileValue* arm = bones ? bones->Field("Left Arm") : nullptr;
    Expect(arm != nullptr && arm->text == "left_arm", "a quoted key");
    const Game::ProfileValue* logic = Game::Lookup("logic.find_me");
    Expect(logic != nullptr && logic->text == "C3 90", "a byte signature");
    const Game::ProfileValue* archives = Game::Lookup("formats.archives");
    Expect(archives != nullptr && archives->type == Game::ProfileValueType::Array &&
               archives->array.size() == 2 && archives->array[1].text == "DCX",
           "an array");
    Expect(Game::Lookup("render.nothing") == nullptr, "a missing key is null");
    Expect(Game::Lookup("render.player_vs.extra") == nullptr, "a path through an integer is null");

    std::uint64_t hash = 0;
    Expect(Game::ResolveShaderAlias("player", "vs", hash) && hash == 0xc77a0097,
           "@player.vs -> render.player_vs");
    hash = 0;
    Expect(Game::ResolveShaderAlias("player.vs", "", hash) && hash == 0xc77a0097,
           "a name with its stage");
    hash = 0;
    Expect(!Game::ResolveShaderAlias("grass", "vs", hash), "an unknown name does not resolve");
    Expect(!Game::ResolveShaderAlias("", "vs", hash), "an empty name does not resolve");

    // A later profile replaces the values, and ResetKnowledge forgets it.
    Game::ResetKnowledge();
    Expect(Game::Lookup("profile.name") == nullptr, "ResetKnowledge forgets the profile");
    std::filesystem::remove_all(dir);
}

void TestSelection() {
    const auto dir = TempDir("selection");
    Write(dir / "CUSA00004.toml", "[profile]\nname = \"Exact\"\n");
    Write(dir / "other.toml", "[profile]\nname = \"Serial\"\nserials = [\"CUSA00004\"]\n");
    Write(dir / "bloodborne.toml", "[profile]\nname = \"Bloodborne\"\n");
    Expect(Game::LoadKnowledgeForTest(dir.string().c_str(), "CUSA00004", nullptr),
           "the exact <serial>.toml is found");
    const Game::ProfileValue* name = Game::Lookup("profile.name");
    Expect(name != nullptr && name->text == "Exact", "the exact file wins over a serial list");

    // Only the profile name is known: its slug names the file.
    Expect(Game::LoadKnowledgeForTest(dir.string().c_str(), "CUSAXXXXX", "Bloodborne"),
           "a file named after the profile's slug is found");
    const Game::ProfileValue* again = Game::Lookup("profile.name");
    Expect(again != nullptr && again->text == "Bloodborne", "the slug file's values");

    std::filesystem::remove_all(dir);
}

void TestBrokenFile() {
    const auto dir = TempDir("broken");
    Write(dir / "CUSA00004.toml", "[render]\nplayer_vs = [1, 2\n");
    Expect(!Game::LoadKnowledgeForTest(dir.string().c_str(), "CUSA00004", nullptr),
           "a broken file is refused");
    Expect(Game::Lookup("render.player_vs") == nullptr, "nothing is loaded from a broken file");

    Write(dir / "CUSA00004.toml", "[profile]\nname = \"A\"\nname = \"B\"\n");
    Expect(!Game::LoadKnowledgeForTest(dir.string().c_str(), "CUSA00004", nullptr),
           "a duplicate key is refused");

    Write(dir / "CUSA00004.toml", "[[render]]\nname = \"x\"\n");
    Expect(!Game::LoadKnowledgeForTest(dir.string().c_str(), "CUSA00004", nullptr),
           "array tables are refused");

    // No file at all: the port keeps its built-in paths.
    std::filesystem::remove(dir / "CUSA00004.toml");
    Expect(!Game::LoadKnowledgeForTest(dir.string().c_str(), "CUSA00004", nullptr),
           "an empty folder has no profile");
    Expect(Game::Lookup("render.player_vs") == nullptr, "a failed load loads nothing");
    std::filesystem::remove_all(dir);
}

void TestShippedBloodborne() {
    // build.sh runs the tests from the checkout; the shipped file must parse and carry the names
    // the example mod uses. Without the file (another working folder) this check is skipped.
    if (!std::filesystem::is_regular_file("profiles/bloodborne.toml")) {
        return;
    }
    Expect(Game::LoadKnowledgeForTest("profiles", "CUSA03173", "Bloodborne"),
           "the shipped Bloodborne profile loads for one of its serials");
    std::uint64_t hash = 0;
    Expect(Game::ResolveShaderAlias("grass", "vs", hash) && hash == 0x9da6aacbu,
           "Bloodborne's grass program");
    Expect(Game::ResolveShaderAlias("player", "vs", hash) && hash == 0xc77a0097u,
           "Bloodborne's player program");
    Expect(Game::Lookup("logic.analog_getter") != nullptr, "Bloodborne's analog getter");
    Expect(Game::Lookup("render.sky_vs") == nullptr, "an unknown program stays TODO");
    Game::ResetKnowledge();
}

} // namespace

int main() {
    TestFormat();
    TestSelection();
    TestBrokenFile();
    TestShippedBloodborne();
    if (failures == 0) {
        std::printf("game-profile-test: PASS\n");
        return 0;
    }
    std::printf("game-profile-test: %d failure(s)\n", failures);
    return 1;
}
