// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_GPU_FLAT_PREP. The recording CPU writes one compact input record
// per Ready draw; a compute shader turns it into a device-local ReadyGpuDrawRow from the
// pipeline's immutable plan and the Set 2 tables. The compute dispatch must be recorded before
// the pass opens (no compute inside a render pass); a draw recorded into an already open pass
// keeps a host-visible row built the old way, and the compact module reads either row through the
// same BDA.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "common/types.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class Buffer;
class BufferCache;
}

namespace Vulkan {

class Instance;
class Pipeline;
class Rasterizer;
class Scheduler;

namespace V2Ready {

/// One draw's GPU-prep state, carried in the draw context from the gate to the record phase.
struct GpuPrepDraw {
    bool enabled = false; ///< the compact path was prepared for this draw
    bool gpu = false;     ///< the row was dispatched to compute (false: host row)
    bool verify = false;  ///< the CPU reference row is built at the record phase
    bool multistage = false; ///< ReadyGpuMultiDrawRow (BB_V2_READY_GEOM_TESS)
    u32 plan_id = 0;      ///< the pipeline's immutable plan, saved by GpuPrepPrepare
    u32 input = 0;        ///< input ring slot
    u32 row_id = 0;       ///< row id inside the arena
    u64 rows_base = 0;    ///< BDA of the arena the row id indexes
    /// Verify: the CPU reference row (a host row reserved before the dispatch) and the lookup
    /// state it was built under. The dispatch publishes its BDA into the input record before the
    /// flush, so nothing writes that record after the command buffer may already read it.
    u32 reference_row_id = 0;
    u64 reference_rows_base = 0;
    u64 reference_bda = 0;
    u64 reference_snapshot = 0;
    /// Verify, normal order (Dispatch before Record): the lookup fingerprint seen by the dispatch
    /// and the scheduler tick it was recorded in. The record phase notes its own fingerprint and
    /// the same tick must still be current: only then does the CPU reference row answer the same
    /// question the compute dispatch asked. Both stay zero when the draw is not verified.
    u64 dispatch_snapshot = 0;
    u64 record_snapshot = 0;
    u64 dispatch_tick = 0;
};

/// Creates the plan/input/row arenas and the compute pipeline. `ready_set_layout` is Set 2 (the
/// compute pipeline shares it); `zero_bda` is the Ready zero page. False disables the feature
/// for the run (the caller must then compile non-compact variants; the flags are read once).
[[nodiscard]] bool GpuPrepInitialize(const Instance& instance, Scheduler& scheduler,
                              vk::DescriptorSetLayout ready_set_layout,
                              vk::DeviceAddress zero_bda);
void GpuPrepShutdown() noexcept;
[[nodiscard]] bool GpuPrepAvailable() noexcept;
/// The verify control buffer, or null while the feature is off. Set 2 binding 4 must name it
/// again whenever the descriptor set is reallocated.
[[nodiscard]] const VideoCore::Buffer* GpuPrepControlBuffer() noexcept;

/// Gate phase: builds (once) the pipeline's plan and reserves one input record. `aux_ud` is the
/// HS/DS/GS user data in ReadyAuxSlot order (ignored by a single-stage plan). False leaves the
/// draw on the CPU path; `out.enabled` is then false.
[[nodiscard]] bool GpuPrepPrepare(Rasterizer& rasterizer, const Pipeline& pipeline,
                           std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                           const std::array<std::array<u32, 16>, 3>& aux_ud, u32 table_epoch,
                           u32 table_masks, u32 page_shift, bool verify, GpuPrepDraw& out);

/// Record phase, before the pass opens: reserves a device-local row, publishes the input and
/// records the compute dispatch with its barriers. False when the row could not be reserved.
[[nodiscard]] bool GpuPrepDispatch(Rasterizer& rasterizer, Scheduler& scheduler, bool multistage,
                            GpuPrepDraw& out);

/// BB_V2_GPU_FLAT_PREP pass batch: a pass recorder (5a-2) prepares every draw of a pass with
/// GpuPrepPrepare while collecting the contexts here, then calls GpuPrepBatchDispatch once
/// before the pass opens. All rows of the batch then come from compute dispatches issued
/// together (one per run of consecutive input slots, since the input ring may wrap inside a
/// batch); the queued draws share the row arena base the compact pass block names. The inline
/// recording path does not use this: it dispatches the pass's first draw itself.
struct GpuPrepBatch {
    bool multistage = false; ///< every queued draw uses the same row shape
    bool active = false;
    u32 count = 0;
    std::vector<GpuPrepDraw*> draws;
};
void GpuPrepBatchBegin(GpuPrepBatch& batch, bool multistage) noexcept;
[[nodiscard]] bool GpuPrepBatchAdd(GpuPrepBatch& batch, GpuPrepDraw& draw) noexcept;
/// False (and every queued draw keeps `gpu == false`, i.e. its host-row fallback) when the plan
/// or the tables cannot be used or a row cannot be reserved. A batch is consumed either way.
[[nodiscard]] bool GpuPrepBatchDispatch(GpuPrepBatch& batch, Rasterizer& rasterizer,
                                        Scheduler& scheduler);
void GpuPrepBatchReset(GpuPrepBatch& batch) noexcept;

/// Record phase fallback for a draw inside an open pass: reserves a host-visible row; the caller
/// fills it with HostRowPtr and pushes its base/id. Its BDA is valid for PhysicalStorageBuffer.
[[nodiscard]] bool GpuPrepReserveHostRow(Scheduler& scheduler, bool multistage, u32& row_id,
                                  u64& rows_base);
[[nodiscard]] u8* GpuPrepHostRowPtr(u32 row_id, bool multistage);
void GpuPrepFlushHostRow(u32 row_id, bool multistage);
[[nodiscard]] u64 GpuPrepRowBda(u64 rows_base, u32 row_id, bool multistage) noexcept;

/// Verify: the layer, bindless-mirror and table state the draw's CPU reference row was resolved
/// under, and the tick it was recorded in. Recorded only in the host-side draw state: the compute
/// dispatch compares it with the state it saw and keeps the row out of the comparison when the
/// two differ. Call it in the record phase, where the compact push's epoch/masks are fixed.
[[nodiscard]] bool GpuPrepNoteRecordState(VideoCore::BufferCache& buffer_cache, GpuPrepDraw& out,
                                          u32 epoch, u32 masks);

/// Verify: the fingerprint of the lookup state (layer, bindless-mirror generation, epoch/masks)
/// a reference row is resolved under. The dispatch only publishes the verify flag when its own
/// fingerprint is still this one.
[[nodiscard]] u64 GpuPrepLookupSnapshot(VideoCore::BufferCache& buffer_cache, u32 epoch,
                                        u32 masks) noexcept;

/// Test hook for Alloc(): whether the slot at `cursor` may be reused in `current_tick`. False is
/// the intra-tick wrap (commands of the tick being recorded still read that slot); a non-zero
/// `wait_tick` names the previous submission that must finish before the slot is rewritten.
[[nodiscard]] bool GpuPrepRingSlotForUnitTest(u32 cursor, u32 count, const u64* ticks,
                                              u64 current_tick, u32& slot, u64& wait_tick);

/// A deleted T#/S# clears a mirror entry without moving the table epoch; the next published
/// pass restores the guarantee that a GPU lookup cannot miss an entry the CPU reference would
/// have pushed. Until then Ready draws use host rows (and the CPU index walk).
void GpuPrepNoteImageDeleted() noexcept;
/// `seen_deleted` is the deletion counter sampled before the table flush; publishing it after
/// the flush must not hide a deletion that raced the flush window.
[[nodiscard]] u64 GpuPrepDeletedSnapshot() noexcept;
void GpuPrepNoteTablesPublished(u64 seen_deleted) noexcept;

/// Prints the verify control window. Periodic callers print it once; `final` (shutdown, after
/// the GPU finished) always prints the authoritative counters even if a periodic print ran.
void GpuPrepPrintSummary(bool final = false);
/// BB_V2_GPU_FLAT_PREP=verify: reads the host-cached counters once per frame boundary and
/// prints a line when they moved (and at least every 30 s).
void GpuPrepFrameBoundaryReport();

} // namespace V2Ready
} // namespace Vulkan
