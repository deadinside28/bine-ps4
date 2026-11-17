// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_PLAIN_UPGRADE: a cached plain selection re-asks the Ready admission when a Ready
// variant for one of its stages was published after the selection was remembered. Without it a
// plain pipeline chosen while the scan had no admission for its stages keeps drawing on the old
// path for the rest of the session (the 3a-2 record admits ~99 % of those draws).
#pragma once
#include "common/types.h"
#include "shim/bb_env.h"

namespace Vulkan {

struct Program;

/// BB_V2_READY_PLAIN_UPGRADE=1 (read once; default off). False costs one cached-bool check per
/// remembered draw and no publication lookup.
inline bool PlainUpgradeWanted() {
    static const bool wanted = bb_env_on("BB_V2_READY_PLAIN_UPGRADE") != 0;
    return wanted;
}

/// The publication generation of a remembered selection's two stages, packed (vertex high,
/// fragment low). A new Ready variant published for a stage changes its half; the value lives in
/// the Program, so the draw-time check reads two hot fields.
[[nodiscard]] u64 ReadyPublishGeneration(const Program* vertex, const Program* fragment);

/// True when a Ready variant was published since `seen` was taken. Then `seen` names the current
/// generation, so the caller runs the full selection once and the next hit is cheap again.
bool PlainUpgradeDue(u64& seen, u64 current);

} // namespace Vulkan
