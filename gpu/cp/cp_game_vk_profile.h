// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "cp/cp_packets.h"
#include "platform/game_vk_pm4_profile.h"
#include "platform/ps4_host_bridge.h"

namespace BbCp {

inline bool ProfilePm4() noexcept {
    const auto* ops = BinePs4::GameVk();
    return ops && ops->profile_enabled && ops->note_prof_sample && ops->profile_enabled();
}

template <bool Enabled>
struct Pm4ProfileScope {
    void Start(u32, const u32* = nullptr) const noexcept {}
    void Finish(bool = true) const noexcept {}
};

template <>
struct Pm4ProfileScope<true> {
    void Start(u32 header, const u32* graphics_body = nullptr) noexcept {
        const Header pm4{header};
        const Op op = pm4.Opcode();
        const bool marker = graphics_body != nullptr && op == Op::Nop &&
                            pm4.BodyWords() > 1 &&
                            (graphics_body[0] == NopPayload::MarkerPush ||
                             graphics_body[0] == NopPayload::ColorMarkerPush ||
                             graphics_body[0] == NopPayload::MarkerPop ||
                             graphics_body[0] == NopPayload::MarkerSet);
        id = BineVkProf::Pm4Base + (marker ? BineVkProf::Pm4MarkerNop : u32(op));
        start = BinePs4::GameVkProfScope::NowNs();
    }

    void Finish(bool completed = true) const noexcept {
        const u64 elapsed = BinePs4::GameVkProfScope::NowNs() - start;
        const auto* ops = BinePs4::GameVk();
        if (ops && ops->note_prof_sample) {
            ops->note_prof_sample(id + (completed ? 0 : BineVkProf::Pm4Retry), elapsed);
        }
    }

private:
    u64 start{};
    u32 id{};
};

} // namespace BbCp
