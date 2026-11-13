// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_EXP_STAGE_SIG=1 — can stage A collect a stage's constant buffers once per stage
// instead of once per buffer ("fewer bindings per draw")? Per shader stage of each draw: how many
// ring bindings it made, and whether its whole user data (the SGPRs, so every V# and table
// pointer the constants come from) equals what the same program had at its previous draw, with
// and without the buffer cache's binding generation unchanged meanwhile. Read-only; every 5 s.

#pragma once

#include <cstdint>
#include <span>

namespace StageSigCensus {

bool Enabled();
/// Stage A, after CollectRingBindings for one stage: the program, its flat user data, the
/// buffer cache's binding generation and how many ring bindings the stage added.
void Note(std::uint64_t pgm_hash, std::span<const std::uint32_t> user_data,
          std::uint64_t generation, std::uint32_t bindings);

} // namespace StageSigCensus
