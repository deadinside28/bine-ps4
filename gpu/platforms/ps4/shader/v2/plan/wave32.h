// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: conservative static analysis of 64-lane wave dependencies.
// A program is eligible for Wave32 execution (BB_V2_AUTO_WAVE32=1) only when it is strictly
// lane-independent and uses no subgroup collectives, wave-mask values (EXEC/VCC/Ballot),
// cross-lane swizzles, GDS wave ops, state-machine CFG fallback, or compute LDS/barriers.
#pragma once

#include "platform/ps4_core_api.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/ps4_core_proxy.h"
#include "shader/v2/spirv/spirv.h"

namespace GcnV2::Plan {

/// Returns true when the translated program or its resource plan may depend on a 64-lane
/// wavefront, and false only when every operation in the program is provably independent of the
/// subgroup width (safe to compile and execute with requiredSubgroupSize = 32).
[[nodiscard]] bool RequiresWave64(const Ps4Abi::IrProgram& program, const Plan& plan,
                                  Spirv::Stage stage) noexcept;

/// Exact Workgroup LDS byte footprint required by SplitComputeWave (subgroup_size == 32)
/// wave rendezvous/ballot/shuffle lowering. Returns 0 when no cross-half synchronization
/// or LDS exchange is emitted (BB_V2_COND_WAVE_SYNC=0 restores conservative reservation).
[[nodiscard]] u32 ComputeWaveScratchBytes(const Ps4Abi::IrProgram& program, const Plan& plan,
                                          u32 subgroup_size, u32 threads) noexcept;

} // namespace GcnV2::Plan

namespace GcnV2 {
using Plan::ComputeWaveScratchBytes;
using Plan::RequiresWave64;
} // namespace GcnV2
