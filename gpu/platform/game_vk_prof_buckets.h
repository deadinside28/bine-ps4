// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT_PROFILE bucket ids, shared by the two sides of the BineCoreApi boundary:
// libbine_ps4 times the command processor (BinePs4::GameVkProfScope) and libbbgpu times the
// render/scheduler entry points (GameVkDirect::DirectProfScope). Both feed the same array in
// the recorder, so the numbering here is the single source of truth for the report.
#pragma once

#include <cstdint>

namespace BineVkProf {

enum class Bucket : std::uint8_t {
    // Draw recording (game threads) and span execution, as before the 2026-11-29 split.
    TryTakeSpan = 0,
    TryExecuteSpan,
    ExecuteSpan,
    FlushBatch,
    ApplyDelta,
    InlineDraw,
    ComputeDispatch,
    SubmitSignals,
    FastPackets,
    // The command processor's unbucketed time: the per-packet handler, the submission's
    // begin/end, queued commands, submissions and waits.
    PacketSwitch,
    BeginGraphics,
    RunCommands,
    EndRetire,
    EndPrep,
    EndSubmit,
    EndCe,
    SchedulerFlush,
    QueueSubmit,
    WaitFence,
    WaitLabel,
    WaitRegMem,
    WaitReadyReads,
    WaitCe,
    EventBarrier,
    DmaCopy,
    ExecTargets,
    ExecReadyPrep,
    FlushNoteDraw,
    FlushExecSec,
    Count
};

} // namespace BineVkProf
