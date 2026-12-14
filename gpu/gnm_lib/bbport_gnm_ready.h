// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <span>
#include "bine/frontend.h"
#include "platform/ps4_core_api.h"
#include "resources/ready_draw_admission.h"
#include "shim/gnm_fold_record.h"

namespace Gcn {
struct Buffer;
union Regs;
} // namespace Gcn

namespace BbCp::ZeroCp {
struct MirrorSummary;
} // namespace BbCp::ZeroCp

namespace BbGnmReady {

enum SharpHookBit : u32 {
    kHookVsharp = 1u << 0,
    kHookTsharp = 1u << 1,
    kHookSsharp = 1u << 2,
    kHookPointer = 1u << 3,
    kHookAllCovered = 1u << 4,
    kHookUserData = 1u << 5,
    kHookUserDataRegion = 1u << 6,
    kHookVsharpGfx4 = 1u << 7,
    kHookTsharpGfx4 = 1u << 8,
    kHookSsharpGfx4 = 1u << 9,
};

/// The fetch shader's attribute list (VertexAttribute without the dependency on the shader
/// front end): what the admission needs to resolve a draw's V#s from its user data. Published
/// with the vertex stage; `attributes[0..count)` are valid.
struct FetchAttrDesc {
    u8 semantic = 0;
    u8 dest_vgpr = 0;
    u8 num_elements = 0;
    u16 sgpr_base = 0;
    u8 dword_offset = 0;
    u8 instance_data = 0;
    u8 inst_offset = 0;
    u8 data_format = 0;
    u8 num_format = 0;
    bool inline_ud = false; ///< sgpr_base is IR::NumScalarRegs: the V# is in the user data itself
};

struct FetchSpecDesc {
    u32 size = 0;
    s8 vertex_offset_sgpr = -1;
    s8 instance_offset_sgpr = -1;
    bool has_fetch = false;
    u32 count = 0;
    std::array<FetchAttrDesc, 16> attributes{};
};

/// BB_GNM_READY_CAPTURE_KEY=shadow / BB_V2_READY_DRAW_POOL=shadow: the draw conditions that
/// decide which variant stage B's pair gate picks. The record can name the primitive type, the
/// presence of a fragment program and an indirect draw; motion is stage B's selection and has no
/// field in the record, so a publication for it is kept apart and a lookup from the record
/// prefers the non-motion variant.
enum ChosenCondition : u32 {
    kChosenHasPs = 1u << 8,
    kChosenIndirect = 1u << 9,
    kChosenMotion = 1u << 10,
    kChosenLsHs = 1u << 11,
    kChosenEsGs = 1u << 12,
};

/// The stage-B variant published for (program address, stage, draw conditions, variant class):
/// what the pipeline key names for that stage (its `stage_hashes` entry and its share of
/// `v2_stages`), with the module state and flags that identify it. The admission table above
/// keeps only Ready variants; this table keeps the last Ready and the last non-Ready variant of
/// the same conditions apart, so the record can name either without the shared program info.
struct ChosenStageInfo {
    u64 pgm_addr = 0;
    u64 pgm_hash = 0;
    u64 stage_state = 0; ///< the state the stage hash was built from
    u64 stage_hash = 0;  ///< GraphicsPipelineKey::stage_hashes[sw_stage]
    u32 sw_stage = 0;
    u32 flags = 0;    ///< StageFlag of the chosen module (0: the old module)
    u32 v2_bits = 0;  ///< this stage's share of GraphicsPipelineKey::v2_stages
    u32 conditions = 0; ///< ChosenCondition bits | the primitive type
    bool valid = false;
};

/// The per-stage module capabilities the pipeline key names besides (hash, state): a v2 module
/// from the translator with flat user data, a pulled vertex module, a table module.
enum StageFlag : u32 {
    kStageReady = 1u << 0,
    kStageFlatUd = 1u << 1,
    kStageVertexPulled = 1u << 2,
    kStageTable = 1u << 3,
    kStageMotion = 1u << 4,
};

struct StagePublishInfo {
    u64 pgm_addr = 0;
    u64 pgm_hash = 0;
    u32 sw_stage = 0;
    u64 stage_state = 0;
    u16 root_ptr_mask = 0;
    u16 cpu_root_ptr_mask = 0;
    std::array<u32, 16> root_read_bytes{};
    u16 sharp_ud_mask = 0;
    bool force_degamma = false;
    bool uses_scene_mip_bias = false;
    bool has_images = false;
    bool ready = false;
    u32 flags = kStageReady;   ///< StageFlag
    u32 mrt_mask = 0;          ///< the fragment stage's exports (a vertex stage publishes 0)
    FetchSpecDesc fetch{};     ///< the vertex stage's fetch attributes (empty elsewhere)
    std::span<const BineReadyResourceSlot> resources{};
    /// A vertex stage's storage-buffer descriptors, for the admission's motion-buffer answer
    /// (BbResources::VsMotionBuf). `vertex_sharps_known` false: the publisher did not name them.
    std::span<const BineReadyDescriptorBinding> vertex_sharps{};
    bool vertex_sharps_known = false;
};

/// One admitted stage of a draw: the program and draw state the admission validated.
struct AdmittedStageInfo {
    u64 pgm_hash = 0;
    u64 stage_state = 0;
    u64 ready_fetch = 0; ///< ReadyFetchSpec hash from the draw's V#s (a fragment stage: 0)
    u32 sw_stage = 0;
    u32 flags = 0;     ///< StageFlag of the published module
    u32 mrt_mask = 0;  ///< the fragment stage's exports
};

struct Summary {
    u64 submissions = 0;
    u64 draws_seen = 0;
    u64 draws_admitted = 0;
    u64 draws_rejected_no_slot = 0;
    u64 draws_rejected_mismatch = 0;
    u64 draws_rejected_stage = 0;
    u64 draws_rejected_unready = 0;
    u64 lib_set_regs = 0;
    u64 rollover_set_regs = 0;
    u64 cp_draws_admitted = 0;
    u64 cp_draws_rejected_ce = 0;
    u64 cp_draws_rejected_hooks = 0;
    u64 cp_draws_rejected_prov = 0;
    u64 cp_draws_rejected_resolve = 0;
    u64 cp_draws_rejected_register = 0;
    u64 cp_draws_rejected_seq = 0;
    u64 cp_draws_rejected_untrapped = 0;
    u64 images_preregistered = 0;
    u64 samplers_preregistered = 0;
    u64 stages_published = 0;
    u64 scan_jobs = 0;
    u64 scan_waits = 0;
    u64 scan_wait_cycles = 0;
    u64 scan_backpressure = 0;
    u64 verify_checks = 0;
    u64 verify_mismatch = 0;
    u64 verify_state_diff = 0;
    u64 verify_unsafe = 0;
    u64 verify_conservative = 0;
    /// BB_V2_READY_ADMIT_RECORD=1 + BB_V2_READY_SCAN_OFF_CAPTURED=1: submissions the scan did not
    /// walk (the fold publishes their admission), and of those the ones whose fold did not cover
    /// every admitted draw and fell back to the scan.
    u64 scan_skipped = 0;
    u64 scan_fallback = 0;
    u64 record_draws_admitted = 0;
    u64 record_draws_refused = 0;
    u64 record_refused_hooks = 0;
    u64 record_refused_seq = 0;
    u64 record_refused_untrapped = 0;
    u64 record_refused_ce = 0;
    u64 record_refused_resolve = 0;
    u64 record_refused_register = 0;
    u64 record_refused_prov = 0;
    u64 record_refused_nostage = 0;
    u64 record_refused_nocandidate = 0;
    u64 record_captured_submissions = 0;
    u64 record_uncaptured_submissions = 0;
    u64 record_mirror_updates = 0;
    u64 cb_arena_hits = 0;
    u64 cb_arena_outside = 0;
    u64 ccb_dumps_noted = 0;
    u64 ccb_walks_incomplete = 0;
    u64 prewarm_image_hits = 0;
    u64 prewarm_sampler_hits = 0;
    u32 sharp_hooks_mask = 0;
};

namespace Detail {
extern std::atomic<int8_t> g_wanted_fast;
extern std::atomic<int8_t> g_lib_tickets_fast;
bool WantedSlow() noexcept;
bool LibTicketsNeededSlow() noexcept;
} // namespace Detail

[[nodiscard]] inline bool Wanted() noexcept {
    const int8_t v = Detail::g_wanted_fast.load(std::memory_order_relaxed);
    if (v >= 0) [[likely]] {
        return v != 0;
    }
    return Detail::WantedSlow();
}

/// Fast inline check for whether `NoteLibSetReg` / `BbGnmShadow::NoteLibSetReg` tickets have any
/// active consumer (avoids out-of-line calls and indirect ops-table probes on every libGnm hook).
[[nodiscard]] inline bool LibTicketsNeeded() noexcept {
    const int8_t v = Detail::g_lib_tickets_fast.load(std::memory_order_relaxed);
    if (v >= 0) [[likely]] {
        return v != 0;
    }
    return Detail::LibTicketsNeededSlow();
}

void NoteSharpHooksInstalled(u32 sharp_hook_mask) noexcept;
u32 SharpHooksInstalled() noexcept;

void NoteLibSetReg(u64 guest_write_addr) noexcept;
bool IsLibSetReg(u64 guest_write_addr) noexcept;
bool ConsumeLibSetReg(u64 guest_write_addr) noexcept;

/// Flushes per-thread libGnm ticket rings once on entry and suppresses redundant per-miss flushes
/// inside `IsLibSetReg` / `ConsumeLibSetReg` for the duration of a submission scan/assembly.
struct ScopedTicketScan {
    bool prev = false;
    explicit ScopedTicketScan(bool active = true) noexcept;
    ~ScopedTicketScan();
};

/// True when the variant was not in the table (a new address, program hash or stage state); a
/// republish of one the table already holds writes the same words and answers false. The caller
/// uses it to move the program's Ready publication generation (BB_V2_READY_PLAIN_UPGRADE).
bool PublishReadyStage(const StagePublishInfo& info) noexcept;

/// BB_GPL_PREPUBLISH_READY: register a ShaderScanner-precompiled Ready image-bearing stage keyed
/// by (pgm_hash, sw_stage) before its guest load address is known. The first submission referencing
/// that program address materializes it into the published table on demand via DirectBinaryInfo so
/// the first frame admits immediately through GPL without compiling a monolithic ready=0 fallback.
bool PublishPrecompiledReadyStage(const StagePublishInfo& info) noexcept;

/// Persist/load the precompiled Ready stage table (gpl_ready_meta.bin) across warm GPL starts.
bool SavePrecompiledReadyStages(const char* path, u32 v2_module_version, u64 translator_hash,
                                u64 ready_flags, u64 game_scan_fingerprint) noexcept;
u64 LoadPrecompiledReadyStages(const char* path, u32 v2_module_version, u64 translator_hash,
                               u64 ready_flags, u64 game_scan_fingerprint) noexcept;

/// Stage B thread, when the pair gate has chosen the actual variant for (program address, stage)
/// under these draw conditions. Only the key shadow and the draw pool consume it; the admission
/// table and the Ready path stay as they are. The memo is keyed by the variant too, so a repeated
/// selection of the same variant publishes nothing.
void PublishChosenStage(const ChosenStageInfo& info) noexcept;

/// Fold thread: the variant stage B chose for (program address, stage) under the conditions the
/// record can name (`conditions & ~kChosenMotion`), of the requested class (`want_ready`: the
/// admission named a Ready stage for this draw, or a plain/table one). Exact conditions are
/// preferred, then the same conditions with kChosenMotion, then any entry whose known condition
/// bits agree. Reads only this table; no Shader::Info.
[[nodiscard]] bool PublishedChosenStage(u64 pgm_addr, u32 sw_stage, u32 conditions,
                                        bool want_ready, ChosenStageInfo& out) noexcept;

/// The pair gate's answer for the draw currently held by BeginDraw: whether the final pipeline
/// stage B draws for it uses the Ready pair. This is the draw-level *oracle* of the
/// BB_V2_READY_DRAW_POOL diagnostic: the record's key is built on the fold thread, which runs
/// ahead of stage B, so it cannot read this; the pool reads it when stage B joins the draw, to
/// tell a key that guessed wrong from a key that names another variant. Step 3 replaces the
/// oracle with the admission computed from the record itself.
///
/// The selection runs inside the draw's ScopedDraw, and the value lands in that draw's admission
/// slot, so the pool reads it by (packet, stamp) next to the stages it already names. A draw whose
/// selection made no Ready pair publishes false; the value is only trusted when the slot's
/// seqlock still names the draw.
void PublishPairReady(bool ready) noexcept;
[[nodiscard]] bool PublishedPairReady(u64 guest_draw_addr, u64 submit_stamp,
                                      bool& ready) noexcept;

/// BB_V2_READY_TRACE_UNADMITTED: why the draw now being recorded had no usable admission slot.
/// The Record* values are the refusal the fold published for this same draw (a compact verdict
/// ring, on only while the diagnostic is on); the rest are BeginDraw's own slot checks.
enum class SlotRefusal : u8 {
    None = 0,
    NoSlot,           ///< no ring entry (or the address hash now names another packet)
    StampMismatch,    ///< the slot belongs to another submission of the same packet address
    Seqlock,          ///< the slot was rewritten while it was read
    GpuWrite,         ///< a GPU-side write is in flight and the read is not one-shot covered
    Chunks,           ///< a read chunk is not trapped or was written since the admission
    OneShot,          ///< a command-buffer range the admission relied on was written
    Epoch,            ///< the bindless table epoch moved since the admission
    Context,          ///< the Ready context became unavailable
    SeqNotCovered,    ///< the draw's T#/S# registrations are not published yet
    RecordHooks,      ///< the fold refused: libGnm hooks do not cover the draw
    RecordSeq,        ///< the fold refused: a write/epoch moved while it read the tables
    RecordNoStage,    ///< the fold refused: it saw no shader program
    RecordNoCandidate,///< the fold refused: nothing published for the draw's programs
    RecordResolve,    ///< the fold refused: a table location did not resolve
    RecordUntrapped,  ///< the fold refused: a read chunk is not trapped
    RecordCe,         ///< the fold refused: the constant engine touches a root
    RecordRegister,   ///< the fold refused: a T#/S# did not register
    RecordProv,       ///< the fold refused: the draw's user data is not fully from libGnm
    RecordAdmitted,   ///< the fold admitted the draw, yet BeginDraw found no usable slot
    RecordNoVerdict,  ///< the diagnostic ring has no verdict for this draw
    Count,
};

const char* SlotRefusalName(SlotRefusal reason) noexcept;

/// The last BeginDraw refusal on this thread (None when it took a slot). Read by the draw's
/// census right after the pipeline selection, before the thread's next BeginDraw.
SlotRefusal LastSlotRefusal() noexcept;

/// The scan's per-draw answer (HandleDrawPacket), in the order the scan reaches the checks.
enum class DrawDecisionReason : u8 {
    Early = 0,
    NoStageHeader,
    NoCandidate,
    Hooks,
    SeqEarly,
    Resolve,
    Untrapped,
    Ce,
    Register,
    Prov,
    SeqLate, ///< admitted stages, but the late trap/sequence check refused the draw
    Admitted,
};

/// BB_V2_READY_ADMIT_RECORD=shadow: the admission decision the scan made for one draw, kept in
/// its own ring. A refused draw publishes no admission slot (HasPublishedDraw must keep meaning
/// "a draw the scan admitted"), so the record's verdict has an oracle of its own: the class the
/// scan rejected with, or "admitted" with a digest of the admitted (stage, hash, state) set.
struct DrawDecisionInfo {
    DrawDecisionReason reason = DrawDecisionReason::Early;
    u32 admitted_count = 0;
    u64 stage_digest = 0;    ///< XOR of mix(sw_stage, pgm_hash, stage_state) over the set
    /// The scan reached Admitted but the late trap/sequence check refused the draw; kept apart
    /// from `reason` because the verify-mode comparison also distinguishes it there.
    bool seq_rejected = false;
    u64 tsc = 0;             ///< when the scan published this answer; the record runs later
};
[[nodiscard]] bool PublishedDrawDecision(u64 guest_draw_addr, u64 submit_stamp,
                                         DrawDecisionInfo& out) noexcept;

/// `visit` runs under the publication lock for each Ready variant of (pgm_addr, stage) the scan's
/// LookupPublishedCandidates would return; `resources` points into the table and is valid only
/// inside the callback. The record admission (BB_V2_READY_ADMIT_RECORD) is its only caller.
using RecordedStageVisitor = void (*)(void* ctx, const BbResources::PublishedStageView& stage);
void VisitRecordedStages(u64 pgm_addr, u32 sw_stage, RecordedStageVisitor visit,
                         void* ctx) noexcept;

/// True when the last variant published at (pgm_addr, sw_stage) is exactly this one: the module
/// hash and state, and the fragment stage's MRT mask, which the admission reads but the module
/// key does not name. Republishing an identical variant writes the same words the admission
/// reads, so the selection may skip the fetch parse and the resource copy. The check runs under
/// the publish lock, so a true answer names what the table holds. The fetch spec is not compared:
/// see the memo's note in bbport_gnm_ready.cpp.
[[nodiscard]] bool ReadyStagePublished(u64 pgm_addr, u32 sw_stage, u64 pgm_hash, u64 stage_state,
                                       u32 mrt_mask) noexcept;

/// `keepalive` owns the bytes `dwords` points into (the port's submitted command-buffer copy):
/// with BB_V2_READY_SCAN_ASYNC the scan runs later on its own thread, so the queue keeps it alive.
void ObserveSubmission(const u32* dwords, std::size_t dword_count, u64 guest_dcb,
                       u64 submit_stamp, std::shared_ptr<const void> keepalive = {}) noexcept;
/// Fast-forwards `g_mirror` (`CpMirror`) and evicts matched `g_lib_regs` provenance tickets in
/// O(delta) from a covered Zero-CP plan (`P2-1`), running directly under `g_sub_mutex` (`Mode::Off`)
/// or serialized in stamp order on `BbGnmReadyQueue` (`Mode::Async`) with zero DCB copy/scan.
void FastForwardFromZeroCp(const BbCp::ZeroCp::MirrorSummary& summary,
                           std::span<const u64> lib_tickets, u64 submit_stamp,
                           bool force_mirror_when_record_admit = false) noexcept;

/// BB_V2_READY_ADMIT_RECORD=1 with BB_V2_READY_SCAN_OFF_CAPTURED=1 (read once, then gated on the
/// capture being on): the fold publishes the admission verdict from the record and
/// ObserveSubmission walks no PM4. The mirror of the fallback scan is updated from the fold's own
/// stitch, so a submission the fold could not cover still gets a correct scan.
bool RecordAdmissionWanted() noexcept;

/// The whole mode: both flags and the capture the fold reads. False leaves every path exactly as
/// it was before the two flags existed.
bool RecordAdmissionActive() noexcept;

/// Fold thread, per draw: the admission the scan would have published, computed from the recorded
/// state (`BbResources::Admit`). An admitted draw gets the same DrawSlot the scan publishes
/// (BeginDraw/SlotStillAdmissible unchanged), so stage A's early-out and the Ready gate ask the
/// same question. False when the draw is refused (no slot). Publishes before the caller's
/// PublishPassDraw, so the draw's `ready` is this answer.
bool PublishRecordedAdmission(const BbResources::RecordedDrawState& draw, u64 guest_draw_addr,
                              u64 submit_stamp) noexcept;

/// Fold thread, after a submission: `captured` (every admitted draw of the submission got a
/// record) updates the fallback scan's mirror from the stitch and runs no scan; otherwise the
/// fallback scan walks `words` and publishes this submission's slots. No-op when the mode is off.
void NoteFoldedSubmission(bool captured, bool workers, const BbGnmShadow::FoldContext& mirror,
                          const u32* words, std::size_t dword_count, u64 guest_dcb,
                          u64 submit_stamp) noexcept;

/// BB_V2_READY_ADMIT_WORKERS: the pool publishes a submission's record note itself, so the
/// fold-shaped `captured`/`uncaptured` report counters are fed from the settle instead of from
/// NoteFoldedSubmission (which then only keeps the mirror and the fallback scan).
void CountSettledSubmission(bool captured) noexcept;

bool BeginDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept;
/// BB_GAME_VK_DIRECT_ON_DEMAND_ADMIT: admit one inline draw on bb:GpuComm directly from
/// `regs` (without BbGnmShadow or BbGnmReady::ObserveSubmission) and enter its slot.
bool BeginDrawOnDemand(const Gcn::Regs& regs, u64 guest_draw_addr, u64 submit_stamp,
                       u64 dcb_lo = 0, u64 dcb_hi = 0, u64 ib_lo = 0, u64 ib_hi = 0) noexcept;
void EndDraw() noexcept;
bool HasAdmittedDraw() noexcept;
u64 CurrentRequiredSeq() noexcept;

/// Fold thread, for the pass record (BB_PASS_RECORD_SKIP): the admission slot's required table
/// sequence and its T#/S# index block for a draw the calling thread does not hold. Reads the
/// slot under its seqlock and counts nothing (the stage-A counters belong to BeginDraw). False
/// when the scan published no slot for (address, stamp) or the slot was reused while it was
/// read; `req_seq` and `out` are then left empty.
bool ReadSlotForRecord(u64 guest_draw_addr, u64 submit_stamp, u64& req_seq,
                       BineReadyIndexBlock& out) noexcept;

/// The same admission checks as BeginDraw, without taking the thread-local slot: the Ready probe
/// asks whether this draw would be admitted, just before the rasterizer records it.
bool ProbeDrawAdmission(u64 guest_draw_addr, u64 submit_stamp) noexcept;

/// Whether the submission scan published a slot for this draw (BB_GNM_READY_CAPTURE asks right
/// after ObserveSubmission, to materialize a full record only where one can be compared).
bool HasPublishedDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept;

/// The admission slot of a draw (BB_GNM_READY_CAPTURE_KEY): the stages it admitted, with the
/// program hash, draw state, Ready fetch spec, stage flags and MR T mask that were published at
/// compilation. False when the slot is gone or belongs to another submission (the ring reuses
/// slots). Reads the immutable slot under its seqlock; never the shared Shader::Info.
///
/// `vs_motion_buf` (optional): the draw's vertex-buffer motion answer the admission took
/// (BbResources::VsMotionBuf), Unknown when the admission did not look or the slot is gone.
bool PublishedDrawStages(u64 guest_draw_addr, u64 submit_stamp,
                         std::span<AdmittedStageInfo> out, u32& count,
                         BbResources::VsMotionBuf* vs_motion_buf = nullptr) noexcept;

/// The vertex stage's V#s for the pass record's replay (BB_PASS_RECORD_VSHARP): read on the fold
/// thread while the draw's admission slot is still the draw's, so a pool worker never reads the
/// game's SRT tables after the ring was reused (issue #44). `draw` supplies the admission slot,
/// the vertex program address and the fold's user data with its valid-word mask. kMissing: no
/// admitted vertex stage, no published Ready variant with that (hash, state), a snapshot whose
/// hash differs from the admission's ReadyFetchSpec (the game rewrote the table since), or an
/// attribute that cannot be read safely; no partial snapshot is returned. kPulled: the module
/// loads its own fetch attributes (BB_V2_READY_VERTEX_PULL); `count` stays 0 and `out` is unused.
/// kReady: out[0..count) holds the V#s in fetch-attribute order.
enum class VertexSharpState : std::uint8_t { kMissing, kReady, kPulled };
[[nodiscard]] VertexSharpState ReadVertexSharpsForRecord(const BbGnmShadow::PassDraw& draw,
                                                         std::span<Gcn::Buffer> out,
                                                         std::uint32_t& count) noexcept;

/// BB_V2_READY_INDEX_ON_WORKERS: the T#/S# index block of the draw the calling thread holds
/// (BeginDraw/ScopedDraw), copied under the slot's seqlock. False when there is no slot, the
/// worker did not build a block (the switch was off at admission), or the slot was reused;
/// `out` is then an empty block.
bool CurrentIndexBlock(BineReadyIndexBlock& out) noexcept;

/// BB_GNM_READY_CAPTURE_KEY=shadow (read once): the admission also resolves the vertex fetch
/// V#s into a ReadyFetchSpec hash and AdmittedStageInfo carries the stage's flags and MR T mask.
bool CaptureKeyWanted() noexcept;

struct OnDemandTag {};

struct ScopedDraw {
    ScopedDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept {
        active = BeginDraw(guest_draw_addr, submit_stamp);
    }
    ScopedDraw(OnDemandTag, const Gcn::Regs& regs, u64 guest_draw_addr, u64 submit_stamp,
               u64 dcb_lo = 0, u64 dcb_hi = 0, u64 ib_lo = 0, u64 ib_hi = 0) noexcept {
        active = BeginDrawOnDemand(regs, guest_draw_addr, submit_stamp, dcb_lo, dcb_hi, ib_lo,
                                   ib_hi);
    }
    ~ScopedDraw() {
        if (active) {
            EndDraw();
        }
    }
    ScopedDraw(const ScopedDraw&) = delete;
    ScopedDraw& operator=(const ScopedDraw&) = delete;

    bool active = false;
};

bool IsStageAdmitted(u32 sw_stage, u64 pgm_hash, u64 stage_state) noexcept;
/// The same lookup without the rejected-stage counter: the plain-pipeline upgrade probe asks for
/// stages that the scan may not have admitted, and its misses are not admission refusals.
bool ProbeStageAdmitted(u32 sw_stage, u64 pgm_hash, u64 stage_state) noexcept;

/// The identity of the admission slot the calling thread holds (0: none): its ring index and its
/// seqlock value. Either a new draw's slot or a rewritten one changes it, so (pipeline, this
/// value) names one set of admitted stages: the plain-pipeline upgrade memoizes its last probe by
/// it and does not ask again for the same slot.
[[nodiscard]] u64 AdmittedSlotSeq() noexcept;

Summary GetSummary() noexcept;
void Report() noexcept;

void ResetForTest() noexcept;
void SetWantedForTest(int wanted) noexcept;
/// Forces the BB_V2_READY_ADMIT_RECORD decision-slot publication (-1: read the env again).
void SetAdmitRecordForTest(int wanted) noexcept;
/// Forces BB_V2_READY_SCAN_OFF_CAPTURED (-1: read the env again).
void SetScanOffCapturedForTest(int wanted) noexcept;
void SetSharpHooksInstalledForTest(u32 sharp_hook_mask) noexcept;
/// Test and bench only: the calling thread holds an admission slot with these stages, so the
/// probe's lookup can be exercised without a scan. ClearAdmittedStagesForTest (or ResetForTest)
/// drops it.
void SetAdmittedStagesForTest(std::span<const AdmittedStageInfo> stages, u32 slot_index = 0,
                              BbResources::VsMotionBuf vs_motion_buf =
                                  BbResources::VsMotionBuf::Unknown) noexcept;
/// Test only: publishes these stages into the draw ring under (guest_draw_addr, submit_stamp),
/// where PublishedDrawStages (the pass record's key builder) finds them.
void PublishDrawStagesForTest(u64 guest_draw_addr, u64 submit_stamp,
                              std::span<const AdmittedStageInfo> stages,
                              BbResources::VsMotionBuf vs_motion_buf) noexcept;
void ClearAdmittedStagesForTest() noexcept;
bool GetMirrorStateForTest(u32 sh_idx, u32& out_val, u16& out_ps_lib, u16& out_vs_lib,
                           u32& out_stage_en, bool& out_stage_en_known,
                           bool& out_rollover) noexcept;

} // namespace BbGnmReady
