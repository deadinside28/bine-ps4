#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include "common/types.h"

namespace Vulkan::ShaderV2 {
struct ReadyResourceSlot;
} // namespace Vulkan::ShaderV2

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

/// The per-stage module capabilities the pipeline key names besides (hash, state): a v2 module
/// from the translator with flat user data, a pulled vertex module, a table module.
enum StageFlag : u32 {
    kStageReady = 1u << 0,
    kStageFlatUd = 1u << 1,
    kStageVertexPulled = 1u << 2,
    kStageTable = 1u << 3,
};

struct StagePublishInfo {
    u64 pgm_addr = 0;
    u64 pgm_hash = 0;
    u32 sw_stage = 0;
    u64 stage_state = 0;
    u16 root_ptr_mask = 0;
    std::array<u32, 16> root_read_bytes{};
    u16 sharp_ud_mask = 0;
    bool force_degamma = false;
    bool has_images = false;
    bool ready = false;
    u32 flags = kStageReady;   ///< StageFlag
    u32 mrt_mask = 0;          ///< the fragment stage's exports (a vertex stage publishes 0)
    FetchSpecDesc fetch{};     ///< the vertex stage's fetch attributes (empty elsewhere)
    std::span<const Vulkan::ShaderV2::ReadyResourceSlot> resources{};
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
    u32 sharp_hooks_mask = 0;
};

bool Wanted() noexcept;

void NoteSharpHooksInstalled(u32 sharp_hook_mask) noexcept;
u32 SharpHooksInstalled() noexcept;

void NoteLibSetReg(u64 guest_write_addr) noexcept;
bool IsLibSetReg(u64 guest_write_addr) noexcept;
bool ConsumeLibSetReg(u64 guest_write_addr) noexcept;

void PublishReadyStage(const StagePublishInfo& info) noexcept;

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

bool BeginDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept;
void EndDraw() noexcept;
bool HasAdmittedDraw() noexcept;
u64 CurrentRequiredSeq() noexcept;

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
bool PublishedDrawStages(u64 guest_draw_addr, u64 submit_stamp,
                         std::span<AdmittedStageInfo> out, u32& count) noexcept;

/// BB_GNM_READY_CAPTURE_KEY=shadow (read once): the admission also resolves the vertex fetch
/// V#s into a ReadyFetchSpec hash and AdmittedStageInfo carries the stage's flags and MR T mask.
bool CaptureKeyWanted() noexcept;

struct ScopedDraw {
    ScopedDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept {
        active = BeginDraw(guest_draw_addr, submit_stamp);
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

Summary GetSummary() noexcept;
void Report() noexcept;

void ResetForTest() noexcept;
void SetWantedForTest(int wanted) noexcept;
void SetSharpHooksInstalledForTest(u32 sharp_hook_mask) noexcept;

} // namespace BbGnmReady
