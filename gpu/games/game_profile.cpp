// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "game_profile.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Game {

// One per game (games/<game>.cpp).
extern const Profile BloodborneProfile;
extern const Profile InfamousProfile;

namespace {
constexpr std::array<const Profile*, 2> Profiles = {&BloodborneProfile, &InfamousProfile};
std::atomic<const Profile*> active{nullptr};
} // namespace

void Select(const char* serial) {
    ResetKnowledge();
    const char* env = bb_env("BB_GAME_PROFILE");
    if (env && std::strcmp(env, "none") == 0) {
        std::printf("Game profile: none (BB_GAME_PROFILE=none): the game runs as an unknown one\n");
        // The knowledge file is not the code profile: a game without hooks may still have one.
        LoadKnowledge(serial, nullptr);
        return;
    }
    const Profile* chosen = nullptr;
    for (const Profile* profile : Profiles) {
        const bool match = serial && std::ranges::any_of(profile->serials, [&](const char* s) {
                               return std::strcmp(s, serial) == 0;
                           });
        if (match) {
            chosen = profile;
            break;
        }
    }
    if (chosen != nullptr) {
        active.store(chosen, std::memory_order_release);
        std::printf("Game profile: %s (%s)\n", chosen->name, serial);
    } else {
        std::printf("Game profile: none for %s: the generic paths only\n", serial ? serial : "?");
    }
    // The knowledge file is separate from the code profile: any game may have one, including a
    // game with no hooks or fixes of its own.
    LoadKnowledge(serial, chosen ? chosen->name : nullptr);
}

const Profile* Active() {
    return active.load(std::memory_order_acquire);
}

bool IsDynamicWriter(std::uint64_t guest_rip) {
    const Profile* profile = Active();
    return profile && std::ranges::any_of(profile->dynamic_writers, [&](const CodeRange& r) {
               return guest_rip >= r.begin && guest_rip < r.end;
           });
}

} // namespace Game
