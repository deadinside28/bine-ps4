// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_STAGE_MEMO — stage A collects a shader stage's constant bindings once per stage
// instead of once per buffer ("fewer bindings per draw"). A v2 stage whose whole user data (every
// V# and table pointer its constants come from) equals what the same program had at an earlier
// draw, with nothing in between that could change the checks' answers (the same submission tick,
// the same buffer and layer generations, no GPU write noted anywhere since), gets that draw's
// ring bindings again and notes the same pending reads, without resolving a V# or checking a
// buffer. Only stages whose every binding reads the game's memory where it is (RingDirect,
// RingInPlaceDirect) are kept: a ring copy, a root snapshot or a GPU write is per draw.
//   =census  count what would be replayed, change nothing
//   =verify  run the full path anyway and compare it with the memo (mismatches printed)
//   =1       replay
// Every 5 s with any mode: stages seen, eligible, replayed (or would be) and mismatches.

#pragma once

#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "render/rasterizer.h"

namespace Vulkan {

namespace StageMemo {
enum class Mode { Off, Census, Verify, On };
[[nodiscard]] Mode GetMode();
} // namespace StageMemo

class Rasterizer::StageMemoRun {
public:
    /// The stage's identity and where its results go. Looks the memo up; with =1 and a valid
    /// entry the bindings and notes are replayed at once (Replayed()).
    StageMemoRun(Rasterizer& rasterizer, const Shader::Info& stage, const void* plan,
                 boost::container::static_vector<RingBinding, MaxRingBindings>& out,
                 std::vector<u8>& v2_roots, bool* v2_desc_indexed);
    /// After the full path: compares (=verify) and captures an eligible stage.
    ~StageMemoRun();
    StageMemoRun(const StageMemoRun&) = delete;
    StageMemoRun& operator=(const StageMemoRun&) = delete;

    [[nodiscard]] bool Replayed() const noexcept {
        return replayed;
    }

    struct State {
        u64 tick = 0, binding_generation = 0, chunk_generation = 0, layer_valid = 0;
        u64 write_epoch = 0;
        bool operator==(const State&) const = default;
    };
    static constexpr u32 MaxBindings = 24;
    static constexpr u32 MaxNotes = 32;
    struct Entry {
        u64 program = 0;
        const void* plan = nullptr;
        u64 user_data = 0;
        State state{};
        u32 count = 0, notes_count = 0;
        bool desc_indexed = false;
        std::array<RingBinding, MaxBindings> bindings;
        std::array<std::pair<VAddr, u64>, MaxNotes> notes;
    };

private:
    [[nodiscard]] State Now() const;

    Rasterizer& rasterizer;
    const Shader::Info& stage;
    const void* plan;
    boost::container::static_vector<RingBinding, MaxRingBindings>& out;
    std::vector<u8>& v2_roots;
    bool* v2_desc_indexed;
    const size_t out_begin;
    const size_t roots_begin;
    u64 user_data = 0;
    State state{};
    Entry* slot = nullptr;
    bool hit = false;
    bool replayed = false;
    std::vector<std::pair<VAddr, u64>> notes;
    std::vector<std::pair<VAddr, u64>>* saved_notes = nullptr;
    bool saved_gpu_write = false;
};

} // namespace Vulkan
