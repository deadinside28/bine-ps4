// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: per-draw preparation on the game's own GX threads. PS4 games build their command
// buffers in parallel; at the entry of dcb.drawIndex* the draw's PM4 packets, the SRT tables its
// user data points at and the V#s of its vertex streams are hot in that core's cache. The
// observer scans the DCB slice since the previous draw, mirrors the SH register block, and
// publishes the flattened user data into a lock-free ring keyed by the exact guest address of
// the DRAW_INDEX packet. Stage A then uses that copy instead of walking the resource tables
// again. No thread of the port's own is created; with BB_GAME_ASYNC=1 the draw preparation
// workers (bb:DrawScan/bb:DrawPrep*) are not started unless BB_PREP_WORKERS asks for them.
//
// BB_GAME_ASYNC=1: on; =verify: also walk the tables live on Stage A and compare; =0: off
// (default). The libGnm draw hooks are installed while the mode is not off.
#pragma once

#include <cstdint>
#include <optional>

#include "shader/frontend/fetch_shader.h"

namespace Shader {
struct Info;
}

namespace Gcn {
struct Buffer;
}

namespace BbGameAsync {

enum class Mode : std::uint8_t {
    Off = 0,
    On = 1,
    Verify = 2,
};

Mode GetMode();
bool Enabled();
/// The game's threads prepare draws: the libGnm dcb.drawIndex* hooks are worth installing.
bool ProducerWanted();

struct Summary {
    std::uint64_t prepared;         ///< draws the game threads published
    std::uint64_t prep_skipped;     ///< no metadata yet, a DCB reset, an oversized stage
    std::uint64_t prep_faults;      ///< a table pointer of the guest did not read
    std::uint64_t imported;         ///< draws seen through libSceGnmDriver (no DCB to scan)
    std::uint64_t lookups;          ///< direct draws Stage A looked up
    std::uint64_t hits;             ///< ...and found a published slot for
    std::uint64_t ud_mismatch;      ///< the slot's user data differed from the live registers
    std::uint64_t program_mismatch; ///< the live program's walker or table size differed
    std::uint64_t seq_race;         ///< the ring wrapped over the slot while it was read
    std::uint64_t verified;         ///< =verify: live walker runs compared
    std::uint64_t verify_mismatch;  ///< =verify: ...that differed from the published copy
    std::uint64_t index_misses;     ///< the address was not in the index
    std::uint64_t vsharp_hits;      ///< draws whose V#s Stage A took from the slot
    std::uint64_t vsharp_mismatch;  ///< =verify: V#s that differed from the live read
};
Summary GetSummary();
void Report();

/// Copies the immutable part of a translated program (its SRT walker, flattened size and fetch
/// shader attributes) into the lock-free tables the game threads read. Called once per program
/// from PipelineCache::GetProgram; never from a game thread. `fetch` is the permutation's fetch
/// shader data: the V# table locations it reads are captured for the game threads.
void PublishProgram(std::uint64_t pgm_base, const Shader::Info& info_template,
                    const std::optional<Shader::Gcn::FetchShaderData>& fetch = {});

/// Producer: the entry of dcb.drawIndex* (the DRAW_INDEX packet is about to be written at the
/// command buffer's cmdptr). `draw_op` is the libGnm draw method for statistics.
void ObserveDraw(std::uint64_t dcb_ptr, std::uint32_t draw_op);

/// A draw that entered through a libSceGnmDriver import: there is no Gnm::CommandBuffer to scan.
void NoteImportedDraw();

/// Consumer, Stage A: the direct draw whose DRAW_INDEX packet sits at `guest_draw_addr`.
/// BeginDraw publishes the slot to Shader::flat_buf_provider; EndDraw clears it.
void BeginDraw(std::uint64_t guest_draw_addr);
void EndDraw();

/// Consumer, Stage A after the pipeline selection: the same slot, without installing the flat
/// user data provider (the V#s of the vertex streams are taken later, in PostDraw).
void BeginSlot(std::uint64_t guest_draw_addr);
void EndSlot();

/// The published V#s of the draw's vertex streams (the fetch shader attributes). False: no slot
/// for this address, no fetched attributes, or the live user data moved on; the caller then
/// reads the tables itself, as before.
bool TakeVsharps(const Shader::Info& vs, Gcn::Buffer* out, std::uint32_t expected_count);
/// =verify: Stage A's live V# read differed from the published one (the live value is used).
void NoteVsharpVerifyMismatch();

/// RAII around one draw's pipeline selection (BeginDraw/EndDraw).
struct ScopedDraw {
    explicit ScopedDraw(std::uint64_t guest_draw_addr) {
        BeginDraw(guest_draw_addr);
    }
    ~ScopedDraw() {
        EndDraw();
    }
    ScopedDraw(const ScopedDraw&) = delete;
    ScopedDraw& operator=(const ScopedDraw&) = delete;
};

/// RAII around the rest of Stage A: the slot for the V#s, no flat user data provider.
struct ScopedDrawSlot {
    explicit ScopedDrawSlot(std::uint64_t guest_draw_addr) {
        BeginSlot(guest_draw_addr);
    }
    ~ScopedDrawSlot() {
        EndSlot();
    }
    ScopedDrawSlot(const ScopedDrawSlot&) = delete;
    ScopedDrawSlot& operator=(const ScopedDrawSlot&) = delete;
};

/// Unit-test helpers.
void ResetForTest();
bool LookupForTest(std::uint64_t guest_draw_addr);
void SetModeForTest(Mode mode);

} // namespace BbGameAsync
