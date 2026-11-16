// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the frame statistics' account of draw entries and dispatches that were not recorded,
// and why: a pass operation is not a draw, a failed pipeline selection is a lost draw. Counted at
// the entry points (render/rasterizer.cpp, render/raster_indirect.cpp, render/raster_dispatch.cpp)
// and at the places the pipeline selection fails; printed once a statistics window. The entry
// total includes the indirect draws (BbStats::draws counts the direct ones only).
#pragma once

#include "common/types.h"

namespace SkipCensus {

/// Where an entry point let a draw entry (a draw packet, which may be a pass operation) go.
enum class Site : u32 {
    Recorded,      ///< a pipeline was selected: recorded (the denominator)
    PassPacket,    ///< not a draw: the pass operation was handed to the recording thread
    PassOperation, ///< not a draw: the pass operation ran on this thread (FilterDraw)
    NoPipeline,    ///< the pipeline selection failed: the draw (dispatch) is lost
    Count,
};

/// Why the pipeline selection failed. Set where it fails, read by the entry point that counted
/// the skip (a thread's own selection, the entry point runs right after it).
enum class Reason : u32 {
    None,
    NoStageProgram,   ///< a stage is enabled with no program, or the program has no address
    NotWholeProgram,  ///< LooksLikeProgram: the code is not a whole program (not copied in, freed)
    NotDecoding,      ///< ProgramDecodes: an instruction is garbage after a read back of the writes
    FetchShader,      ///< the vertex program's fetch shader (pointer or code) does not decode
    NoV2Info,         ///< the v2 front end has no Info for the program (nothing was cached)
    NoV2Module,       ///< the v2 gate bound no module for a stage the front end filled (no v1 left)
    AsyncPending,     ///< the pipeline is compiled in the background; the draw comes a frame later
    UnsupportedStage, ///< the stage mode, or a device feature the pipeline needs, is missing
    Other,            ///< failed further on (a key no pipeline was made for, a compile error)
    Count,
};

/// The pass operations FilterDraw runs instead of a draw (render/raster_targets.cpp).
enum class Op : u32 { Skip, FastClear, Resolve, DepthCopy, Count };

/// Called by the pipeline selection: the reason a following failure is counted under.
void SetReason(Reason reason);
/// Called by a draw or dispatch entry point after a failed selection; resets the reason.
Reason TakeReason();
void NoteDraw(Site site, Reason reason = Reason::None);
void NoteDispatch(Site site, Reason reason = Reason::None);
void NoteOp(Op op);
/// The statistics window's line (per frame): what was not recorded, by exit and reason.
void Report(u32 frames);

} // namespace SkipCensus
