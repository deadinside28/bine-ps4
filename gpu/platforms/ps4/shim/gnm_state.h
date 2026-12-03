// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: draw state collected from the game's libGnm calls (BB_GNM_SHADOW), compared with the
// register state the command processor rebuilt from the submitted PM4. The hook side only copies
// the arguments of the busiest setters into a per-command-buffer block; the GPU thread compares
// that block with its own registers at each direct draw and reports the differences.
#pragma once

#include <array>
#include <cstdint>
#include <memory>

namespace Gcn {
union Regs;
} // namespace Gcn

namespace BbGnmShadow {

/// BB_GNM_SHADOW=1. False when off; every entry point below then returns immediately.
bool Enabled();

/// BB_GNM_READY_PROBE=1: the Ready-draw coverage probe. All libGnm command buffer methods are
/// observed and the packets each call writes are folded into the per-command-buffer state; only
/// draws BbGnmReady admitted are counted, per field group. Off by default and separate from
/// BB_GNM_SHADOW (which keeps its hand-written setters and all-draw comparison).
bool ReadyProbeEnabled();

/// BB_GNM_READY_CAPTURE=shadow: record every draw from the libGnm call as a delta of its command
/// buffer, stitch the deltas in submission order and compare the resulting compact admission
/// record with the command processor's state at the draw. Off by default; every entry point is
/// then a no-op.
bool CaptureEnabled();

/// Whether the capture stitches whole submitted buffers (the v2 fold): what the record admission
/// reads. False for BB_GNM_READY_CAPTURE=shadow1, whose v1 log path folds no submission, so a
/// consumer that replaces the scan must not take CaptureEnabled() alone.
bool CaptureFoldsWords();

/// Whether a draw needs the BbGnmReady admission check on the GPU thread: the Ready probe and the
/// capture both compare only admitted draws.
bool NeedsAdmission();

/// BB_V2_READY_ADMIT_RECORD=shadow (read once): the pass record also carries both stages' user
/// data and provenance masks, and the libGnm set*InUserData hooks note the packet addresses the
/// admission verdict derives its lib bits from. Off: no additional field is filled or copied.
bool AdmitWanted();

/// Once, from PatchImage, before any game code runs (the image is still writable).
void Init(unsigned char* image, std::uint64_t size);

/// Whether the libGnm function at `offset` needs the observing hook for the shadow state.
bool WantsOffset(std::uint64_t offset);

/// Hook exit, game thread: `args` are rdi..r9 at the entry of the call, [before, after) is what
/// the call wrote into its command buffer. Copies the arguments into the buffer's shadow state;
/// a draw call also stores a state snapshot under the address of the draw packet it wrote.
void RecordCall(std::uint64_t offset, std::uint64_t cb, const std::uint64_t* args,
                std::uint64_t before, std::uint64_t after, bool nested = false);

/// GPU thread, at a direct draw: finds the snapshot by the draw packet's guest address and reads
/// the command processor's register file (`Gcn::Regs::reg_array`). Counts matches per field.
/// `ready_admitted` marks a draw BbGnmReady admitted; the Ready probe then counts its field
/// coverage, other draws are ignored by the probe (the BB_GNM_SHADOW comparison is unchanged).
/// `submit_stamp` identifies the submission a capture record belongs to (BB_GNM_READY_CAPTURE).
void CompareDraw(std::uint64_t packet, std::uint32_t op, const std::uint32_t* words,
                 const std::uint32_t* reg_array, bool ready_admitted = false,
                 std::uint64_t submit_stamp = 0);
void CompareDraw(std::uint64_t packet, std::uint32_t op, const std::uint32_t* words,
                 const Gcn::Regs& regs, bool ready_admitted = false,
                 std::uint64_t submit_stamp = 0);

/// Whether a draw at `draw` (the submitted packet's guest address) was published for `stamp` by
/// the Ready admission scan. Passed in by the command processor: this file does not link against
/// the libGnm layer (the shadow test builds it alone).
using ReadyLookup = bool (*)(std::uint64_t draw, std::uint64_t stamp);
/// Optional per-draw skip predicate: returns true if `draw` (guest packet address) was already
/// recorded by GameVkDirect and does not need Ready admission / capture publishing.
using SkipDrawFn = bool (*)(std::uint64_t draw);

/// Submission thread, in submission order after BbGnmReady::ObserveSubmission: applies the
/// command buffer's words (read from `words`, whose packets live at `guest_dcb` in guest memory)
/// to the context left by the previous submission and publishes compact admission records for
/// the draws BbGnmReady admitted (BB_GNM_READY_CAPTURE=shadow). `keepalive` keeps a command
/// processor's copy of the buffer alive while a queued job (BB_GNM_READY_CAPTURE_ASYNC) reads it.
void ObserveSubmission(const void* words, std::uint32_t dwords, std::uint64_t guest_dcb,
                       std::uint64_t stamp, ReadyLookup ready_lookup = nullptr,
                       std::shared_ptr<const void> keepalive = nullptr,
                       SkipDrawFn skip_draw = nullptr);

/// GPU thread, before decoding a submission: waits until the queue has folded it (no-op when the
/// capture is off or synchronous; bounded so a missed job cannot park the command processor).
/// BB_V2_READY_STITCH_OVERLAP skips this wait: CompareDraw then runs against records the fold is
/// still publishing, so its no-record counters are diagnostics only (the admission never reads
/// them, and the record table's seqlock makes the concurrent lookup safe).
void WaitSubmission(std::uint64_t stamp);

/// BB_V2_READY_STITCH_OVERLAP: whether the asynchronous fold still owes `stamp` its per-draw
/// records. False when the capture is off/synchronous, the submission was never queued, or the
/// fold already finished it; the overlap path then skips the waits and reads what is published.
bool FoldPending(std::uint64_t stamp);

/// BB_GNM_READY_CAPTURE_ASYNC: the fold runs on its own worker (read once at start-up). The
/// overlap mode has nothing to overlap without it.
bool CaptureAsync();

// ---- BB_GNM_READY_CAPTURE_PASS=shadow: the recorded pass stream ---------------------------------
//
// The fold hands the consumer (gpu/render/ready_pass_shadow.cpp) the draws and the ordered stream
// events of every submission, with the target registers a pass cut is made from. The render side
// registers the sinks; the shadow test and every run without the flag leave them null, and the
// fold costs one relaxed load per packet.

/// The classes of the packets that are not draws. A task packet ends the pass stage B counts (the
/// pool's NoteTask); a boundary task also ends the pool's segment; the others only name the
/// stream position (`barrier`: an ordered memory operation the recording does not fold).
enum PassEventClass : std::uint32_t {
    PassEventTask = 1,     ///< a packet the command processor turns into a task (any kind)
    PassEventClear = 2,    ///< CLEAR_STATE: registers only, no task
    PassEventBarrier = 3,  ///< an ordered memory packet with no draw-pipe task (ACQUIRE/WAIT/...)
    PassEventLabel = 4,    ///< a guest marker, no task
    PassEventDispatch = 5, ///< a dispatch, no task
    PassEventZpass = 6,    ///< ZPASS_DONE: a task only while the port translates occlusion queries
    PassEventIndirect = 7, ///< an indirect draw (S3: the recorded pass cannot replay it)
    PassEventSubmitEnd = 8,///< end of one submitted buffer (S4b: closes the open recorded subpass)
};

struct PassDraw {
    std::uint64_t packet = 0; ///< guest address of the draw packet (the stage B join key)
    std::uint64_t stamp = 0;  ///< the submission
    std::uint64_t vs_pgm = 0; ///< PGM address of the vertex program (from the recorded registers)
    std::uint64_t ps_pgm = 0;
    std::uint32_t color_mask = 0;
    std::array<std::uint32_t, 8 * 11> color{}; ///< CB_COLORn_BASE..FMASK_SLICE, 11 a target
    std::array<std::uint32_t, 8> depth{};      ///< DB_Z_INFO..DB_DEPTH_SLICE
    std::array<std::uint32_t, 8> blend{};      ///< CB_BLEND0_CONTROL..7
    std::uint32_t color_control = 0;           ///< CB_COLOR_CONTROL
    std::uint32_t shader_mask = 0;             ///< CB_SHADER_MASK
    std::uint32_t primitive = 0;               ///< VGT_PRIMITIVE_TYPE
    std::array<std::uint32_t, 6> raster{};     ///< PA_CL_CLIP_CNTL..PA_SC_MODE_CNTL_0
    // ---- BB_GNM_READY_CAPTURE_KEY=shadow: the rest of the graphics pipeline key ---------------
    // Filled only when the consumer asked for the extended record (SetPassSink's `extended`);
    // every word below is already in the fold's register mirror, so the extra cost is the copy.
    std::uint32_t color_export_format = 0;    ///< SPI_SHADER_COL_FORMAT
    std::uint32_t depth_render_override = 0;  ///< DB_RENDER_OVERRIDE
    std::uint32_t stage_enable = 0;           ///< VGT_SHADER_STAGES_EN
    std::uint32_t ls_hs_config = 0;           ///< VGT_LS_HS_CONFIG
    std::array<std::uint32_t, 8> depth_extra{}; ///< DB_RENDER_CONTROL..VGT_SHADER_STAGES_EN
    std::array<std::uint32_t, 8> ps_config{};   ///< SPI_VS_OUT_CONFIG..SPI_SHADER_COL_FORMAT
    std::array<std::uint32_t, 9> vgt{};         ///< VGT_INDX_OFFSET..VGT_INSTANCE_STEP_RATE_1
    // ---- BB_V2_READY_ADMIT_RECORD=shadow: the admission verdict's inputs ----------------------
    // Filled only when the sink asked for them (`SetPassSink`'s `admit`): the 16 user-data words
    // of each stage, a valid bit per word the fold has, and a lib bit per word whose packet a
    // libGnm set*InUserData call named (the scan's provenance check, without its Consume).
    std::array<std::uint32_t, 16> vs_ud{};
    std::array<std::uint32_t, 16> ps_ud{};
    std::uint16_t vs_ud_valid = 0;
    std::uint16_t ps_ud_valid = 0;
    std::uint16_t vs_ud_lib = 0;
    std::uint16_t ps_ud_lib = 0;
    std::array<std::uint64_t, 2> aux_pgm{};   ///< LsHs: [HS, DS]; EsGs: [GS, 0]
    std::array<std::array<std::uint32_t, 16>, 2> aux_ud{};
    std::array<std::uint16_t, 2> aux_ud_valid{};
    std::array<std::uint16_t, 2> aux_ud_lib{};
    bool stage_enable_known = true;
    std::uint32_t op = 0;      ///< the draw packet's PM4 opcode
    std::uint32_t count = 0;   ///< its index/vertex count
    std::uint32_t index_offset = 0; ///< DRAW_INDEX_OFFSET_2's offset into the bound buffer
    std::uint64_t index_addr = 0; ///< DRAW_INDEX_2's index buffer address from the packet
    std::uint32_t mrt_mask = 0; ///< the fragment stage's exports, from the admission slot
    bool stages_published = false; ///< the admission slot was still readable (BbGnmReady)
    bool ready = false; ///< the fold published a Ready record for this draw
};

struct PassEvent {
    std::uint64_t packet = 0;
    std::uint64_t stamp = 0;
    std::uint32_t op = 0;
    std::uint32_t cls = 0;      ///< PassEventClass
    bool boundary = false;
};

/// BB_GNM_READY_CAPTURE_PASS: an ordered task the port queued itself (Rasterizer::RunInOrder).
/// The record's stream has no PM4 packet for it, so the consumer inserts it by position: after
/// `packet` of `stamp` when `packet != 0`, before the stamp's first packet when it is 0. Stage B
/// runs the same task as a Task packet and cuts its pass there.
struct PassPortTask {
    std::uint64_t stamp = 0;
    std::uint64_t packet = 0;
    std::uint64_t kind = 0; ///< the task function pointer (the stage B task name)
    bool boundary = false;
};

using PassDrawSink = void (*)(const PassDraw&);
using PassEventSink = void (*)(const PassEvent&);
using PassTaskSink = void (*)(const PassPortTask&);

/// BB_GNM_READY_CAPTURE_PASS=shadow (read once). Also turns the capture itself on.
/// `extended` asks for the BB_GNM_READY_CAPTURE_KEY fields of PassDraw; a null `task` sink
/// leaves the port's ordered tasks out of the recorded stream.
bool PassWanted();
void SetPassSink(PassDrawSink draw, PassEventSink event, PassTaskSink task = nullptr,
                 bool extended = false, bool admit = false);

/// Hook side, the libGnm set*InUserData calls: remembers that the packet at `guest_write_addr`
/// was written by the library, for the record's provenance masks (the admission's equivalent of
/// BbGnmReady::NoteLibSetReg's ticket, kept apart from the scan's one-shot Consume). No-op when
/// BB_V2_READY_ADMIT_RECORD is off.
void NoteLibSetReg(std::uint64_t guest_write_addr);

/// Submission thread: the position of the PM4 packet being decoded, for the ordered tasks the
/// port queues while it runs (Rasterizer::RunInOrder). `packet == 0`: before the submission's
/// first packet. Never carries across submissions: the command processor sets it at each packet.
void SetPortTaskContext(std::uint64_t stamp, std::uint64_t packet);

/// Submission thread, at RunInOrder: publishes the task with the current context. No-op when
/// no pass consumer is registered or the caller is outside a submission (no stamp).
void NotePortTaskEnqueued(const void* task, bool boundary);

/// GPU thread, when the command processor applies a register packet: remembers the packet address
/// so a mismatch can name the API function that last wrote the register (BB_GNM_OBSERVE).
void NoteRegisterPacket(std::uint32_t first_reg, std::uint32_t count, std::uint64_t packet);

/// Hook cost sample: TSC ticks of one sampled call (the hooks time one call in 16).
void NoteHookCost(std::uint64_t cycles);

/// Every 5 s from the census report thread; `tsc_hz` calibrates NoteHookCost. Exchanges the
/// interval counters, so a report covers the time since the previous one.
void Report(double tsc_hz);

#if defined(BB_GNM_STATE_TEST)
namespace Test {
/// A fresh shadow state for one test (no env, no image).
void Reset();
void SetEnabled(bool enabled);
/// The 16 SPI_SHADER_USER_DATA base values the game's setPointerInUserData reads.
std::uint64_t Compared();
std::uint64_t FullMatch();
std::uint64_t Mismatches(unsigned group);
} // namespace Test
#endif

} // namespace BbGnmShadow
