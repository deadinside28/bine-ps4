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
    std::span<const Vulkan::ShaderV2::ReadyResourceSlot> resources{};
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
