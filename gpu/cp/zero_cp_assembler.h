// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Zero-CP Steps 3–4 + Stage 3 (BB_ZERO_CP_ASSEMBLER = 0 | dry_run | 1):
// Submit-hook assembler that merges recorded Vulkan draw spans (`ZeroCpSpanSlice`), 32-byte POD
// non-draw DCB records (`DcbNonDrawRecord`), segmented register/compute/extent deltas, multi-level
// `INDIRECT_BUFFER` calls/chains, `COND_EXEC`, `SET_PREDICATION`, and Constant Engine (`ccb`)
// versioned `DumpConstRam` snapshots into a single linear execution plan, with 100% per-packet
// submission coverage verdicts, non-blocking queue-full fallback to `CommandProcessor`, and
// bit-exact `cp.regs` + `constant_ram` + `predication` state conservation.
// Pure C++23 + `cp_pm4.h` + `zero_cp_records.h` (zero Vulkan/fmt dependencies).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "cp/cp_pm4.h"
#include "cp/zero_cp_records.h"

namespace BbCp::ZeroCp {

enum class AssemblerMode : std::uint8_t {
    Off = 0,
    DryRun = 1,
    On = 2,
};

/// Magic word stored in word[1] of an 8-byte IT_NOP guard emitted by fast libGnm DCB replace.
inline constexpr std::uint32_t kReplacedPm4Magic = 0x6875BEEFu;

[[nodiscard]] AssemblerMode GetAssemblerMode() noexcept;
[[nodiscard]] AssemblerMode ParseAssemblerEnvModeForTest() noexcept;
[[nodiscard]] bool AssemblerEnabled() noexcept;
[[nodiscard]] bool AssemblerDryRun() noexcept;
[[nodiscard]] bool AssemblerSwitchOn() noexcept;
void SetAssemblerModeForTest(AssemblerMode mode) noexcept;

/// BB_ZERO_CP_ALLOW_UNMET_WAIT (default 1): allow unmet WaitRegMem in Zero-CP plans unless a
/// subsequent CondExec or active SetPredication in the same submission depends on GPU-written RAM.
[[nodiscard]] bool AllowUnmetWaitEnabled() noexcept;
void SetAllowUnmetWaitForTest(bool enabled) noexcept;

/// BB_ZERO_CP_TRACKER_RING (default 1): O(1) indexed ring for ZeroCpInFlightTracker.
[[nodiscard]] bool TrackerRingEnabled() noexcept;
void SetTrackerRingEnabledForTest(bool enabled) noexcept;

/// BB_ZERO_CP_PLAN_POOL (default 1): 64-slot reusable plan pool, O(1) reg shadow & scratch reuse.
[[nodiscard]] bool PlanPoolEnabled() noexcept;
void SetPlanPoolEnabledForTest(bool enabled) noexcept;

/// BB_ZCP_COMPACT_ACCUM (default 1, fallback 0): O(1) CompactRegIndex + known[28] + dirty_lines[2]
/// accumulator and LookupCurrentRegValue without linear pending_regs scanning or memset resets.
[[nodiscard]] bool CompactAccumEnabled() noexcept;
void SetCompactAccumEnabledForTest(int mode) noexcept;
inline void SetCompactAccumEnabledForTest(bool enabled) noexcept {
    SetCompactAccumEnabledForTest(enabled ? 1 : 0);
}

enum class UncoveredReason : std::uint8_t {
    None = 0,
    UncoveredDraw = 1,
    IndirectDraw = 2,
    IndirectBuffer = 3,
    CondExec = 4,
    PredicationActive = 5,
    UncoveredNonDraw = 6,
    UnmetWaitLabel = 7,
    CcbUnsupported = 8,
    CcbCounterDeadlock = 9,
    RolloverHazard = 10,
    InvalidPm4 = 11,
    QueueFull = 12,
    RepairedBuffer = 13,
};

[[nodiscard]] const char* UncoveredReasonName(UncoveredReason r) noexcept;

struct RegWordDelta {
    std::uint32_t word = 0;
    std::uint32_t value = 0;
};

struct CsWordDelta {
    std::uint16_t cs_word = 0; ///< Word index inside `Gcn::ComputeProgram` (`0..79`)
    std::uint16_t reserved = 0;
    std::uint32_t value = 0;
};

struct CbExtentHint {
    std::uint8_t slot = 0;
    std::uint8_t is_db = 0;
    std::uint16_t reserved = 0;
    std::uint32_t raw_extent = 0;
};

enum class PlanOpKind : std::uint8_t {
    ApplyRegSegment = 0,       ///< Apply `reg_deltas[aux0 .. aux0 + aux1)` to `cp.regs`
    ClearState = 1,            ///< Execute `CLEAR_STATE` reset on `cp.regs`
    ApplyCsSegment = 2,        ///< Apply `cs_deltas[aux0 .. aux0 + aux1)` to `ComputeProgram`
    ApplyExtentSegment = 3,    ///< Apply `extent_hints[aux0 .. aux0 + aux1)` to CB/DB extents
    SetIndirectArgsBase = 4,   ///< Update `indirect_args_addr = a0`
    CcbDump = 5,               ///< Versioned CE dump: `dst=a0`, `bytes=aux1`, `staging_off=aux0`
    ExecuteSpan = 6,           ///< Execute recorded draw span `spans[aux0]` (`dcb_off`, `dwords`)
    DispatchDirect = 7,        ///< Compute dispatch (`x=low(a0), y=high(a0), z=aux0, init=aux1`)
    DispatchIndirect = 8,      ///< Compute indirect dispatch (`data_offset=aux0, init=aux1`)
    EventWriteOcclusion = 9,   ///< ZPASS_DONE / PIXEL_PIPE_STAT_DUMP (`dst=a0`, `ev_type=aux0`)
    EventWriteEop = 10,        ///< End-of-pipe fence/irq (`dcb_off` points to 6-dword packet)
    EventWriteEos = 11,        ///< End-of-shader fence/GDS (`dcb_off` points to 5-dword packet)
    DmaData = 12,              ///< Non-noop DMA_DATA (`dcb_off` points to 7-dword packet)
    WriteDataInline = 13,      ///< Inline WRITE_DATA (`dst=a0`, `imm=a1`, `bytes=aux0`, `sel=aux1`)
    CopyData = 14,             ///< COPY_DATA (`dcb_off` points to 6-dword packet)
    MemSemaphoreSignal = 15,   ///< MEM_SEMAPHORE signal (`dcb_off` points to 3-dword packet)
    WaitRegMem = 16,           ///< Verified-met or stream-ordered WAIT_REG_MEM (`dcb_off`)
    PrepareFlip = 17,          ///< Patched flip NOP (`dcb_off`)
    MarkerOp = 18,             ///< Guest debug marker push/pop/color (`dcb_off`, `words=aux0`)
    ReleaseMem = 19,           ///< Compute/MEC release fence (`dcb_off` points to 7-dword packet)
    SetPredication = 20,       ///< Conserves `cp.predication` (`dcb_off` points to 3-dword packet)
    PredicatedDrawSkipped = 21,///< Skipped predicated draw/dispatch (`aux0=skipped, aux1=top_draws`)
    InlinePredicatedDraw = 22, ///< Predicated direct draw evaluated to `KnownDraw` (`dcb_off`)
    DrawIndirect = 23,         ///< Indirect draw (`flags=op, a0=args_va, a1=cnt_va, aux0=off, aux1=cnt`)
    InlineDraw = 24,           ///< Uncovered direct draw executed inline (`dcb_off`)
};

/// `PlanOp::slice_info` bit 0: when set, `dcb_off` indexes `plan.ib_words` instead of `work.dcb`.
inline constexpr std::uint16_t kPlanOpFromIb = 0x0001u;

[[nodiscard]] constexpr std::uint16_t PackPlanSliceInfo(bool from_ib,
                                                        std::uint32_t slice_idx) noexcept {
    return static_cast<std::uint16_t>((from_ib ? kPlanOpFromIb : 0u) | ((slice_idx & 0x7FFFu) << 1));
}

struct alignas(8) PlanOp {
    PlanOpKind kind = PlanOpKind::ApplyRegSegment;
    std::uint8_t flags = 0;
    std::uint16_t slice_info = 0; ///< bit 0: `kPlanOpFromIb`; bits 1..15: `walk_slices` index
    std::uint32_t dcb_off = 0;    ///< Offset in `dcb_words` (`!from_ib`) or `plan.ib_words` (`from_ib`)
    std::uint64_t a0 = 0;
    std::uint64_t a1 = 0;
    std::uint32_t aux0 = 0;
    std::uint32_t aux1 = 0;
};

static_assert(sizeof(PlanOp) == 32, "PlanOp must be compact 32 bytes");

/// Contiguous executed slice of PM4 dwords (either in top-level `dcb_words` or `plan.ib_words`).
/// Breaks only at `INDIRECT_BUFFER` call/chain/return boundaries and taken `COND_EXEC` skips so
/// `RunZeroCpPlan` hashes executed register packets in exact hardware order.
struct WalkSlice {
    std::uint32_t word_off = 0;        ///< Start offset in `dcb_words` or `plan.ib_words`
    std::uint32_t dwords = 0;          ///< Executed dwords in `[word_off, word_off + dwords)`
    std::uint64_t guest_va = 0;        ///< Guest VA corresponding to `word_off`
    std::uint32_t ib_frame_off = 0;    ///< Start offset of enclosing buffer in `dcb_words`/`ib_words`
    std::uint32_t ib_frame_dwords = 0; ///< Total dwords of enclosing buffer
    std::uint64_t ib_frame_guest_va = 0; ///< Guest base VA of enclosing buffer
    std::uint8_t from_ib = 0;          ///< 0 = `dcb_words`, 1 = `plan.ib_words`
    std::uint8_t depth = 0;            ///< IB call depth (`0..4`)
    std::uint16_t reserved = 0;
};

/// Optional pre-recorded `ZeroCpSpanSlice`s belonging to a nested `INDIRECT_BUFFER` guest VA.
struct ZeroCpIbSpanSet {
    std::uint64_t ib_guest_addr = 0;
    std::span<const ZeroCpSpanSlice> spans{};
    std::span<const SpanZeroCpSummary> summaries{};
};

/// Safe guest-memory reader (`BineGuestMemoryOps::is_mapped` + `read_backing`).
/// Returns `true` and copies `num_bytes` from `guest_va` into `out_dst` when `[guest_va, +num_bytes)`
/// is mapped and readable without triggering page faults; when `nullptr`, falls back to host pointer
/// `memcpy` after `IsMappedGuestRange` (for standalone unit tests).
using ReadGuestBytesFn = bool (*)(void* ctx, std::uint64_t guest_va, void* out_dst,
                                  std::size_t num_bytes) noexcept;

/// Optional query returning `true` when `[guest_va, +num_bytes)` holds newer GPU-written or
/// VRAM-mirrored data not visible in host RAM, forbidding early CPU evaluation of `COND_EXEC` or
/// `SET_PREDICATION` unless proven by stream-ordered PM4 writes.
using IsGpuModifiedFn = bool (*)(void* ctx, std::uint64_t guest_va,
                                 std::size_t num_bytes) noexcept;

/// Optional query returning `true` when `[guest_va, +num_bytes)` is mapped strictly read-only
/// and backed by non-aliasable memory (neither CPU nor GPU write permission granted and no shared
/// direct-memory physical alias possible), proving no GPU compute shader or second RW mapping can
/// overwrite its PM4 words.
using IsGuestRangeReadOnlyFn = bool (*)(void* ctx, std::uint64_t guest_va,
                                        std::size_t num_bytes) noexcept;

/// Callback matching `BineGuestMemoryOps::vma_info(va, &prot, &type, &end)`.
using GuestVmaInfoQueryFn = bool (*)(void* ctx, std::uint64_t guest_va, std::int32_t* out_prot,
                                     std::int32_t* out_type, std::uint64_t* out_end) noexcept;

/// Verifies that `[guest_va, +num_bytes)` is covered by contiguous read-only, non-direct VMAs
/// (`type < 0` and `(prot & (0x02 | 0x20)) == 0`). Direct-memory VMAs (`type >= 0`) share a
/// `MAP_SHARED` `memfd`/`dma-buf` pool and may have writable aliases at other guest VAs (#35).
[[nodiscard]] inline bool IsVmaRangeUnaliasedReadOnly(GuestVmaInfoQueryFn query_vma, void* ctx,
                                                      std::uint64_t guest_va,
                                                      std::size_t num_bytes) noexcept {
    if (num_bytes == 0u) {
        return true;
    }
    if (query_vma == nullptr) {
        return false;
    }
    const std::uint64_t end_va = guest_va + num_bytes;
    if (end_va < guest_va) {
        return false;
    }
    std::uint64_t cur = guest_va;
    while (cur < end_va) {
        std::int32_t prot = 0;
        std::int32_t type = 0;
        std::uint64_t vma_end = 0;
        if (!query_vma(ctx, cur, &prot, &type, &vma_end) || vma_end <= cur) {
            return false;
        }
        // `type >= 0` denotes `KIND_DIRECT` (`sceKernelMapDirectMemory`), whose underlying physical
        // block can be mapped concurrently at a second RW virtual address via `MAP_SHARED` (#35).
        if (type >= 0 || (prot & (0x02 | 0x20)) != 0) {
            return false;
        }
        cur = vma_end;
    }
    return true;
}

struct GuestMemoryCallbacks {
    ReadGuestBytesFn read_bytes = nullptr;
    void* read_ctx = nullptr;
    IsGpuModifiedFn is_gpu_modified = nullptr;
    void* gpu_modified_ctx = nullptr;
    IsGuestRangeReadOnlyFn is_read_only = nullptr;
    void* read_only_ctx = nullptr;
};

/// Single-scan predecoded CCB dump range shared between `BbGnmAdmitContracts` and `ZeroCpAssembler`.
struct PredecodedCcbDump {
    std::uint64_t dst_addr = 0;
    std::uint32_t bytes = 0;
};

enum class PredecodedCcbOpKind : std::uint8_t {
    SetCeBase = 0,
    WriteConstRam = 1,
    DumpConstRam = 2,
    IncrementCeCounter = 3,
    WaitOnDeCounterDiff = 4,
};

struct PredecodedCcbOp {
    PredecodedCcbOpKind kind = PredecodedCcbOpKind::SetCeBase;
    std::uint8_t reserved0 = 0;
    std::uint16_t ram_off = 0;
    std::uint32_t bytes_or_arg = 0;
    std::uint64_t dst_or_base = 0;
    std::uint32_t payload_off = 0;
    std::uint32_t reserved1 = 0;
};

struct PredecodedCcb {
    bool valid = false;
    bool base_known_for_contracts = true;
    std::uint64_t final_ce_dst_base = 0;
    std::vector<PredecodedCcbDump> dumps{};
    std::vector<PredecodedCcbOp> ops{};
    std::vector<std::uint8_t> write_bytes{};
};

/// Decodes `ccb_words` (plus up to 4 nested `IndirectBufferConst` levels) once into `out_ccb` so
/// `SubmitGfx` feeds `BbGnmAdmitContracts` BEFORE `on_submit_gfx` and `ZeroCpAssembler` steps the
/// predecoded op stream with zero second CCB PM4 scan.
class ZeroCpInFlightTracker;

bool PredecodeCcb(std::span<const std::uint32_t> ccb_words,
                  std::uint64_t initial_ce_dst_base,
                  bool initial_base_known,
                  std::uint8_t max_guest_va_bits,
                  std::uint64_t min_mapped_guest_va,
                  PredecodedCcb& out_ccb,
                  GuestMemoryCallbacks mem_cb = {},
                  const ZeroCpInFlightTracker* in_flight_tracker = nullptr) noexcept;

struct ZeroCpCeState;
void ApplyPredecodedCcbToShadow(ZeroCpCeState& inout_ce,
                                const PredecodedCcb& predecoded) noexcept;

/// Constant Engine state snapshot carried across submissions (48 KiB RAM + base + counters).
struct ZeroCpCeState {
    static constexpr std::size_t kConstRamBytes = 48u * 1024u;
    std::array<std::uint8_t, kConstRamBytes> constant_ram{};
    std::uint64_t ce_dst_base = 0;
    std::uint32_t ce_count = 0;
    std::uint32_t de_count = 0;
};

class ZeroCpInFlightTracker;

/// Non-destructive query callback for `BbGnmReady::IsLibSetReg(guest_pkt_va)` (`P2-1`).
using PeekLibSetRegFn = bool (*)(void* ctx, std::uint64_t guest_pkt_va) noexcept;

/// Compact cross-submission register & `libGnm` provenance summary (`P2-1`) computed in O(1)
/// extra work during `AssembleSubmissionPlan` so `CommandProcessor::SubmitGfx` can fast-forward
/// `BbGameAsync::g_sub_mirror` and `BbGnmReady::g_mirror` without re-scanning PM4 packets.
struct MirrorSummary {
    static constexpr std::uint32_t kShWords = 0x200u;
    static constexpr std::uint32_t kShMaskWords = kShWords / 64u;
    static constexpr std::uint32_t kNumStages = 6u; // PS=0, VS=1, GS=2, ES=3, HS=4, LS=5

    bool valid = false;
    bool had_clear_state = false;

    /// Bitset and compact list of graphics SH words (`0 .. 0x1FF`) written (after the last
    /// `ClearState` if `had_clear_state` is true, or across the whole submission otherwise).
    std::array<std::uint64_t, kShMaskWords> sh_written{};
    std::vector<RegWordDelta> sh_deltas{};

    /// `VGT_INSTANCE_STEP_RATE_0` (`0xA2A8`) and `_1` (`0xA2A9`) post-clear writes (`BbGameAsync`):
    std::uint8_t step_written_mask = 0; ///< bit 0: step_rate_0, bit 1: step_rate_1
    std::uint8_t has_stage_enable = 0;  ///< 1 if `VGT_SHADER_STAGES_EN` (`0xA2D5`) was written
    /// `BbGnmReady` rollover provenance transfer flags across submission boundaries:
    std::uint8_t used_initial_rollover = 0;
    std::uint8_t initial_rollover_reaches_end = 0;
    std::uint8_t end_nop_pending = 0;
    std::uint8_t end_boundary_lib_ticket = 0;
    std::uint16_t reserved = 0;

    std::uint32_t step_rate_0 = 1u;
    std::uint32_t step_rate_1 = 1u;
    std::uint32_t stage_enable = 0u;

    /// Per-stage 16-word user-data provenance (`block + 4 .. block + 19` for PS/VS/GS/ES/HS/LS):
    std::array<std::uint16_t, kNumStages> ud_written{};
    std::array<std::uint16_t, kNumStages> ud_lib_set{};
    std::array<std::uint16_t, kNumStages> ud_from_initial_rollover{};

    void ResetKeepCapacity() noexcept {
        valid = false;
        had_clear_state = false;
        sh_written.fill(0ull);
        sh_deltas.clear();
        step_written_mask = 0u;
        has_stage_enable = 0u;
        used_initial_rollover = 0u;
        initial_rollover_reaches_end = 0u;
        end_nop_pending = 0u;
        end_boundary_lib_ticket = 0u;
        reserved = 0u;
        step_rate_0 = 1u;
        step_rate_1 = 1u;
        stage_enable = 0u;
        ud_written.fill(0u);
        ud_lib_set.fill(0u);
        ud_from_initial_rollover.fill(0u);
    }
};

/// Compact per-write descriptor exported by `AssembledSubmissionPlan` into `ZeroCpInFlightTracker`.
struct ExportedMemWrite {
    enum class Kind : std::uint8_t {
        KnownGfxOrdered = 0,
        UnknownGpuWrite = 1,
        ComputeDispatchBarrier = 2,
    };
    Kind kind = Kind::KnownGfxOrdered;
    std::uint8_t inline_bytes = 0; ///< `1..8` when stored in `imm`; `0` when in `exported_write_bytes`
    std::uint16_t reserved = 0;
    std::uint32_t bytes = 0;
    std::uint64_t addr = 0;
    std::uint64_t imm = 0;         ///< Inline bytes (`<= 8`) or byte offset in `exported_write_bytes`
};

struct AssembleOptions {
    /// Require every hooked non-draw opcode in top-level DCB (`Dispatch*`, `EventWriteEop`,
    /// `WaitRegMem`, `DmaData`, `WaitOnCe`, `IncrementDe`, `ReleaseMem`) to match `hook_records`.
    bool require_hook_records = false;
    /// Reject `WaitRegMem` packets whose memory condition is not yet met by live guest memory or
    /// an earlier in-submission `EventWriteEop`/`EventWriteEos`/`WriteDataInline`/`CcbDump` store.
    bool reject_unmet_waits = true;
    /// Enable guest debug marker ops (`MarkerPush`/`ColorMarkerPush`/`MarkerPop`).
    bool guest_markers_enabled = false;
    /// Enable multi-level `Op::IndirectBuffer` (`0x3F`, up to 4 nested call levels + chains).
    bool allow_indirect_buffers = false;
    /// Enable `Op::CondExec` (`0x22`, 3-dword GFX6 and 4-dword CIK/PS4 forms).
    bool allow_cond_exec = false;
    /// Enable `Op::SetPredication` (`0x20`, `Clear`/`ZPass`/`PrimCount`/`Bool64`/`Bool32`).
    bool allow_predication = false;
    /// Enable `Op::DrawIndirect*` (`0x24`, `0x25`, `0x2C`, `0x38`, `0x9D`) as `PlanOpKind::DrawIndirect`.
    bool allow_indirect_draws = false;
    /// Emit `PlanOpKind::InlineDraw` for uncovered direct draws instead of failing with `UncoveredDraw`.
    bool allow_inline_draws = false;
    /// Allow `Op::EventWrite` (`ZPASS_DONE` / `PIXEL_PIPE_STAT_DUMP`) coalesced inside a
    /// continuing `GameVkDirect` secondary command buffer (`PlanOpKind::ExecuteSpan`), tracking
    /// its GPU counter writes in `mem_events` / `exported_writes` (`P2-2`).
    bool allow_span_occlusion = false;
    /// Snapshot top-level `ExecuteSpan` PM4 words into `plan.aux_words` so late `try_execute_span`
    /// rejection replays draws and events losslessly even when `SubmittedCopy` is skipped.
    bool snapshot_top_spans = true;
    /// When true (default), `COND_EXEC` and `SET_PREDICATION` track compute dispatches in
    /// chronological order alongside known PM4 writes, rejecting live RAM or pre-dispatch writes
    /// unless proven overwritten by a newer stream-ordered write after the dispatch.
    bool strict_compute_cond_sync = true;
    /// Force legacy 3-dword `COND_EXEC` body decoding (`BB_CP_COND_EXEC_LEGACY=1`).
    bool cond_exec_legacy = false;
    /// Whether `CommandProcessor::predication.active` was left `true` by an earlier submission.
    bool initial_predication_active = false;
    /// Virtual address width ceiling for guest memory dereferences (`40` bits on PS4 Orbis;
    /// `48` bits default for host-pointer unit tests).
    std::uint8_t max_guest_va_bits = 48;
    /// Number of 16-byte `(begin, end)` ZPass occlusion counter pairs (`8` on base PS4).
    std::uint32_t num_counter_pairs = 8u;
    /// Minimum valid mapped guest VA for dereferencing IB / `COND_EXEC` / `SET_PREDICATION` memory.
    std::uint64_t min_mapped_guest_va = 0x100000ull;
    /// Optional initial `VgtDmaBaseHi` word (`0xA1F9`) from `cp.regs`.
    std::uint32_t initial_vgt_dma_base_hi = 0;
    /// Optional initial `CpStrmoutCntl` word (`0xC03F`) from `cp.regs`.
    std::uint32_t initial_cp_strmout_cntl = 0;
    /// Optional initial graphics registers (`0xD000` words) for register-backed `WaitRegMem`.
    const std::uint32_t* initial_regs = nullptr;
    std::size_t initial_regs_count = 0;
    /// Optional CCB hook record verification against top-level `ccb_words`.
    bool require_ccb_records = false;
    std::span<const CcbHookRecord> ccb_records{};
    /// Optional pre-built `SpanZeroCpSummary` array indexed by `(slice.flags >> 1) - 1`.
    std::span<const SpanZeroCpSummary> span_summaries{};
    /// Optional non-span elided DCB state segments (`BB_GNM_DCB_REPLACE=elide`).
    std::span<const ZeroCpElidedSegment> elided_segments{};
    /// Optional single-pass predecoded CCB stream to avoid re-scanning `ccb_words` PM4.
    const PredecodedCcb* predecoded_ccb = nullptr;
    /// Optional recorded draw spans keyed by nested `INDIRECT_BUFFER` guest addresses.
    std::span<const ZeroCpIbSpanSet> ib_span_sets{};
    /// Optional inter-submission tracker of in-flight GFX labels and GPU/ASC memory writes (`P1-6`).
    const ZeroCpInFlightTracker* in_flight_tracker = nullptr;
    /// Optional non-destructive `BbGnmReady::IsLibSetReg` query (`P2-1`) so `AssembleSubmissionPlan`
    /// captures exact `libGnm` user-data provenance without mutating `g_lib_regs` on fallback.
    PeekLibSetRegFn peek_lib_set_reg = nullptr;
    void* peek_lib_set_reg_ctx = nullptr;
    /// Optional safe guest memory & GPU-modified range callbacks.
    GuestMemoryCallbacks mem_cb{};
    /// Record wall-clock `assemble_ns` via `steady_clock::now()` when Zero-CP report/telemetry is on.
    bool measure_timing = false;
};

struct AssembledSubmissionPlan {
    static constexpr std::uint32_t kNumGfxRegs = Bank::End; // 0xD000 words
    static constexpr std::uint32_t kComputeShOffset = 0x200u;
    static constexpr std::uint32_t kComputeWords = 80u;     // sizeof(Gcn::ComputeProgram) / 4
    static constexpr std::uint32_t kMaxIbDepth = 4u;

    UncoveredReason uncovered = UncoveredReason::None;
    std::uint32_t uncovered_dcb_off = 0;
    std::uint32_t uncovered_opcode = 0;

    std::uint64_t guest_dcb_addr = 0;
    std::uint32_t dcb_dwords = 0;
    std::uint32_t ccb_dwords = 0;
    std::uint64_t assemble_ns = 0;

    std::uint32_t total_draws = 0;
    std::uint32_t span_draws = 0;
    std::uint32_t indirect_draws = 0;
    std::uint32_t inline_predicated_draws = 0;
    std::uint32_t inline_uncovered_draws = 0;
    std::uint32_t ccb_dumps = 0;
    std::uint32_t ib_calls = 0;
    std::uint32_t ib_chains = 0;
    std::uint32_t cond_exec_evaluated = 0;
    std::uint32_t cond_exec_skipped = 0;
    std::uint32_t predicated_skipped = 0;
    std::uint32_t summarized_spans = 0;
    std::uint32_t summarized_dwords = 0;
    std::uint32_t replaced_nop_packets = 0;
    bool had_clear_state = false;
    bool has_final_indirect_args = false;
    bool final_predication_active = false;
    bool has_compute_dispatch = false;
    std::uint64_t final_indirect_args_addr = 0;

    std::vector<ZeroCpSpanSlice> spans;
    std::vector<PlanOp> ops;
    /// Parallel to `ops` (`~0u` when unused): start index in `aux_words` holding snapshotted PM4
    /// words so `RunZeroCpPlan` never reads `work.dcb` when `SubmittedCopy` is skipped.
    std::vector<std::uint32_t> op_aux_offs;
    std::vector<std::uint32_t> aux_words;
    std::vector<RegWordDelta> reg_deltas;
    std::vector<CsWordDelta> cs_deltas;
    std::vector<CbExtentHint> extent_hints;
    /// Immutable snapshot of nested/chained `INDIRECT_BUFFER` words referenced by `PlanOp`s and
    /// `WalkSlice`s when `from_ib != 0`.
    std::vector<std::uint32_t> ib_words;
    /// Ordered executed PM4 slices (1 slice on flat linear DCBs; multiple slices across IB jumps
    /// and taken `COND_EXEC` skips).
    std::vector<WalkSlice> walk_slices;
    /// Final 2-word RMW graphics shadow values so `SubmitGfx` skips a second PM4 DCB scan.
    std::uint32_t final_vgt_dma_base_hi = 0;
    std::uint32_t final_cp_strmout_cntl = 0;

    /// Exported memory write log for `ZeroCpInFlightTracker::CommitPlanWrites` (`P1-6`).
    std::vector<ExportedMemWrite> exported_writes;
    std::vector<std::uint8_t> exported_write_bytes;

    /// Cross-submission `BbGameAsync` + `BbGnmReady` mirror summary (`P2-1`) and matched
    /// `g_lib_regs` ticket addresses to evict when the Zero-CP plan commits.
    MirrorSummary mirror_summary{};
    std::vector<std::uint64_t> lib_set_reg_tickets{};

    /// Contiguous staging buffer holding immutable versioned `DumpConstRam` byte slices.
    std::vector<std::uint8_t> ccb_staging_bytes;
    /// Copy-on-write Constant Engine RAM: allocated ONLY when `ccb` executes `WriteConstRam`,
    /// keeping `AssembledSubmissionPlan` ~240 B instead of 49 KiB on empty/read-only CCBs.
    using ConstRamArray = std::array<std::uint8_t, ZeroCpCeState::kConstRamBytes>;
    std::unique_ptr<ConstRamArray> final_ce_ram{};
    std::unique_ptr<ConstRamArray> recycled_ce_ram{};
    std::uint64_t final_ce_dst_base = 0;
    std::uint32_t final_ce_count = 0;
    std::uint32_t final_de_count = 0;

    [[nodiscard]] bool Covered() const noexcept { return uncovered == UncoveredReason::None; }

    void ResetKeepCapacity() noexcept {
        uncovered = UncoveredReason::None;
        uncovered_dcb_off = 0;
        uncovered_opcode = 0;
        guest_dcb_addr = 0;
        dcb_dwords = 0;
        ccb_dwords = 0;
        assemble_ns = 0;
        total_draws = 0;
        span_draws = 0;
        indirect_draws = 0;
        inline_predicated_draws = 0;
        inline_uncovered_draws = 0;
        ccb_dumps = 0;
        ib_calls = 0;
        ib_chains = 0;
        cond_exec_evaluated = 0;
        cond_exec_skipped = 0;
        predicated_skipped = 0;
        summarized_spans = 0;
        summarized_dwords = 0;
        replaced_nop_packets = 0;
        had_clear_state = false;
        has_final_indirect_args = false;
        final_predication_active = false;
        has_compute_dispatch = false;
        final_indirect_args_addr = 0;
        spans.clear();
        ops.clear();
        op_aux_offs.clear();
        aux_words.clear();
        reg_deltas.clear();
        cs_deltas.clear();
        extent_hints.clear();
        ib_words.clear();
        walk_slices.clear();
        final_vgt_dma_base_hi = 0;
        final_cp_strmout_cntl = 0;
        exported_writes.clear();
        exported_write_bytes.clear();
        mirror_summary.ResetKeepCapacity();
        lib_set_reg_tickets.clear();
        ccb_staging_bytes.clear();
        if (final_ce_ram) {
            recycled_ce_ram = std::move(final_ce_ram);
        }
        final_ce_dst_base = 0;
        final_ce_count = 0;
        final_de_count = 0;
    }

    void ClearForReuse() noexcept {
        if (PlanPoolEnabled()) {
            ResetKeepCapacity();
            return;
        }
        ResetKeepCapacity();
        mirror_summary = {};
        recycled_ce_ram.reset();
    }
};

inline constexpr std::size_t kSubmissionPlanPoolCapacity = 64u;
[[nodiscard]] std::unique_ptr<AssembledSubmissionPlan> AcquireSubmissionPlan() noexcept;
void ReleaseSubmissionPlan(std::unique_ptr<AssembledSubmissionPlan>&& plan) noexcept;
void ClearSubmissionPlanPoolForTest() noexcept;
[[nodiscard]] std::size_t SubmissionPlanPoolSizeForTest() noexcept;

/// Legacy generation-stamped 0xD000-word shadow used only when `BB_ZCP_COMPACT_ACCUM=0`.
struct SubmissionRegShadow {
    std::array<std::uint32_t, AssembledSubmissionPlan::kNumGfxRegs> values{};
    std::array<std::uint32_t, AssembledSubmissionPlan::kNumGfxRegs> gen{};
    std::uint32_t cur_gen = 1u;
    bool had_clear_state = false;

    void BumpGen() noexcept {
        if (++cur_gen == 0u) {
            gen.fill(0u);
            cur_gen = 1u;
        }
    }

    void ResetSubmission() noexcept {
        BumpGen();
        had_clear_state = false;
    }

    void OnClearState() noexcept {
        BumpGen();
        had_clear_state = true;
    }

    void Write(std::uint32_t word, std::uint32_t value) noexcept {
        values[word] = value;
        gen[word] = cur_gen;
    }
};

/// Compact cross-segment register shadow (`1792` words + `known[28]` + `dirty_lines[2]`) over
/// `Gcn::CompactRegs` with O(dirty cache lines) reset and cold overflow list for unmapped MMIO.
struct CompactRegShadow {
    static constexpr std::uint32_t kCompactWords = 1792u;
    static constexpr std::uint32_t kCompactSubPages = 28u;
    static constexpr std::uint32_t kCompactLineWords = 16u;
    static constexpr std::uint32_t kCompactLines = kCompactWords / kCompactLineWords; // 112
    static constexpr std::uint32_t kDirtyLineWords = (kCompactLines + 63u) / 64u;     // 2

    alignas(64) std::array<std::uint32_t, kCompactWords> compact_words{};
    std::array<std::uint64_t, kCompactSubPages> known{};      // 224 B (1 bit per compact word)
    std::array<std::uint64_t, kDirtyLineWords> dirty_lines{}; // 16 B  (1 bit per 64 B cache line)
    std::vector<RegWordDelta> overflow_regs{};                // Cold unmapped MMIO (< 0xD000)
    bool had_clear_state = false;

    void Clear() noexcept;
    void ResetSubmission() noexcept;
    void OnClearState() noexcept;
    void WriteOverflowReg(std::uint32_t word, std::uint32_t value);
    [[nodiscard]] bool TryLookup(std::uint32_t reg_idx, std::uint32_t& out_val) const noexcept;
};

/// Deduplicating segment accumulator for graphics registers, compute SH words, and CB/DB extents.
/// Under `BB_ZCP_COMPACT_ACCUM=1` (default), indexes mapped GCN registers in O(1) via
/// `Gcn::CompactRegIndex(reg_idx)` + `known[28]` (`224 B`) and resets in O(dirty cache lines) via
/// `dirty_lines[2]` (`16 B`). Under `BB_ZCP_COMPACT_ACCUM=0`, preserves the legacy `pending_regs`
/// vector + open-addressed hash table path.
struct SegmentAccumulator {
    static constexpr std::uint32_t kCompactWords = CompactRegShadow::kCompactWords;
    static constexpr std::uint32_t kCompactSubPages = CompactRegShadow::kCompactSubPages;
    static constexpr std::uint32_t kCompactLineWords = CompactRegShadow::kCompactLineWords;
    static constexpr std::uint32_t kCompactLines = CompactRegShadow::kCompactLines;
    static constexpr std::uint32_t kDirtyLineWords = CompactRegShadow::kDirtyLineWords;

    static constexpr std::size_t kRegIndexCap = 2048u;
    static constexpr std::size_t kRegMaxProbes = 16u;

    // Compact accumulator storage (`BB_ZCP_COMPACT_ACCUM=1`):
    alignas(64) std::array<std::uint32_t, kCompactWords> compact_words{};
    std::array<std::uint64_t, kCompactSubPages> known{};      // 224 B
    std::array<std::uint64_t, kDirtyLineWords> dirty_lines{}; // 16 B
    std::vector<RegWordDelta> overflow_regs{};

    // Legacy accumulator storage (`BB_ZCP_COMPACT_ACCUM=0`):
    std::vector<RegWordDelta> pending_regs{};
    std::array<std::uint16_t, kRegIndexCap> reg_hash_words{};
    std::array<std::uint16_t, kRegIndexCap> reg_hash_pos{};
    std::array<std::uint16_t, kRegIndexCap> reg_hash_gen{};
    std::uint16_t reg_cur_gen = 1u;

    std::vector<CsWordDelta> pending_cs{};
    std::vector<CbExtentHint> pending_extents{};
    std::uint32_t cur_vgt_dma_base_hi = 0;
    std::uint32_t cur_cp_strmout_cntl = 0;
    CompactRegShadow* compact_shadow = nullptr;
    SubmissionRegShadow* reg_shadow = nullptr;
    bool compact_mode = CompactAccumEnabled();

    /// Resets register state in O(dirty cache lines) via `dirty_lines[2]` (no `memset` or reallocs).
    void Clear() noexcept;
    void ClearPendingRegs() noexcept { Clear(); }

    void ResetMode(std::uint32_t vgt_hi, std::uint32_t strmout,
                   CompactRegShadow* c_shadow, SubmissionRegShadow* legacy_shadow,
                   bool enable_compact) noexcept;
    void Reset(std::uint32_t vgt_hi = 0, std::uint32_t strmout = 0,
               CompactRegShadow* c_shadow = nullptr,
               SubmissionRegShadow* legacy_shadow = nullptr) noexcept {
        ResetMode(vgt_hi, strmout, c_shadow, legacy_shadow, CompactAccumEnabled());
    }
    void OnClearState() noexcept;

    [[nodiscard]] bool HasPendingRegs() const noexcept;
    [[nodiscard]] bool TryLookup(std::uint32_t reg_idx, std::uint32_t& out_val) const noexcept;

    void WriteReg(std::uint32_t word, std::uint32_t value);
    void WriteRegRange(std::uint32_t first_word, const std::uint32_t* vals, std::uint32_t count);
    void WriteCs(std::uint16_t cs_word, std::uint32_t value);
    void WriteExtent(std::uint8_t slot, bool is_db, std::uint32_t raw_extent);

    void FlushRegsAndExtents(AssembledSubmissionPlan& plan, std::uint32_t dcb_off,
                             std::uint16_t slice_info = 0);
    void FlushCs(AssembledSubmissionPlan& plan, std::uint32_t dcb_off,
                 std::uint16_t slice_info = 0);
    void FlushAll(AssembledSubmissionPlan& plan, std::uint32_t dcb_off,
                  std::uint16_t slice_info = 0);

private:
    void WriteOverflowReg(std::uint32_t word, std::uint32_t value);
};

[[nodiscard]] bool LookupCurrentRegValue(std::uint32_t reg_idx, const SegmentAccumulator& seg,
                                         const AssembledSubmissionPlan& plan,
                                         const AssembleOptions& opts,
                                         std::uint32_t& out_val) noexcept;

/// Builds a complete `AssembledSubmissionPlan` from `(dcb_words, ccb_words)`, recorded draw
/// `span_slices`, non-draw `hook_records`, and the initial Constant Engine state `initial_ce`
/// without mutating `initial_ce` or guest memory. On any uncovered packet, returns immediately
/// with `plan.uncovered != UncoveredReason::None` and zero side effects.
void AssembleSubmissionPlan(std::uint64_t guest_dcb_addr,
                            std::span<const std::uint32_t> dcb_words,
                            std::span<const std::uint32_t> ccb_words,
                            std::span<const ZeroCpSpanSlice> span_slices,
                            std::span<const DcbNonDrawRecord> hook_records,
                            const ZeroCpCeState& initial_ce,
                            const AssembleOptions& opts,
                            AssembledSubmissionPlan& out_plan) noexcept;

using ClearStateResetFn = void (*)(std::uint32_t* regs, std::size_t reg_count, void* user_ctx);

/// Advances `inout_ce.constant_ram` and `inout_ce.ce_dst_base` across all `WriteConstRam` and
/// `SetBase(2)` packets in `ccb_words` (including up to 4 levels of `IndirectBufferConst`).
bool AdvanceCeShadowFromCcb(ZeroCpCeState& inout_ce,
                            std::span<const std::uint32_t> ccb_words,
                            std::uint8_t max_guest_va_bits = 48,
                            std::uint64_t min_mapped_guest_va = 0x1000ull,
                            GuestMemoryCallbacks mem_cb = {},
                            const ZeroCpInFlightTracker* in_flight_tracker = nullptr) noexcept;

/// Advances the submitter's RMW shadow (`VgtDmaBaseHi`, `CpStrmoutCntl`, `predication_active`)
/// across `dcb_words` and up to 4 levels of `Op::IndirectBuffer` when a submission falls back to CP.
/// Returns `true` when the resulting RMW shadow is exact, or `false` when an unresolved `COND_EXEC`
/// or unreadable IB makes the shadow uncertain until `CommandProcessor` decodes the submission.
bool AdvanceRmwShadowFromDcb(std::uint32_t& inout_vgt_dma_base_hi,
                             std::uint32_t& inout_cp_strmout_cntl,
                             bool& inout_predication_active,
                             std::span<const std::uint32_t> dcb_words,
                             std::uint8_t max_guest_va_bits = 40,
                             std::uint64_t min_mapped_guest_va = 0x100000ull,
                             bool cond_exec_legacy = false,
                             GuestMemoryCallbacks mem_cb = {}) noexcept;

void ReplayPlanState(const AssembledSubmissionPlan& plan,
                     std::uint32_t* inout_regs, std::size_t reg_count,
                     std::uint32_t* inout_cs_words, std::size_t cs_word_count,
                     std::uint32_t* inout_cb_extents8, std::uint32_t* inout_db_extent,
                     std::uint64_t* inout_indirect_args_addr,
                     ZeroCpCeState* inout_ce,
                     ClearStateResetFn clear_reset_fn = nullptr,
                     void* clear_user_ctx = nullptr) noexcept;

/// Thread-safe inter-submission tracker (`P1-6`) of stream-ordered GFX fence/data stores and
/// asynchronous/GPU-computed memory writes (`DmaData`, `CopyData`, `ZPass`, EOP clock, `SubmitAsc`)
/// so cross-submission `WaitRegMem`, `CondExec`, and `SetPredication` resolve stream-ordered GFX
/// labels without `UnmetWaitLabel` fallbacks while rejecting TOCTOU hazards against unretired GPU
/// or compute-queue writes.
class ZeroCpInFlightTracker {
public:
    static constexpr std::size_t kDefaultMaxEntries = 4096u;
    static constexpr std::uint32_t kMaxStagedWriteBytes = 512u;

    explicit ZeroCpInFlightTracker(std::size_t max_entries = kDefaultMaxEntries) noexcept;

    static constexpr std::size_t kDefaultMaxActiveSubmits = 16384u;

    void SetMaxEntries(std::size_t max_entries) noexcept;
    void SetMaxActiveSubmitsForTest(std::size_t max_active_submits) noexcept;
    [[nodiscard]] std::size_t PendingCount() const noexcept;
    [[nodiscard]] std::uint64_t RetiredStamp() const noexcept;
    [[nodiscard]] std::uint64_t SubmitOverflowCount() const noexcept;
    void Clear() noexcept;

    /// Atomically increments `stamp_counter` and registers the newly allocated submission stamp
    /// inside `active_submits_` under `mutex_` BEFORE releasing the lock, preventing a faster
    /// queue (`SubmitAsc`) from advancing `retired_stamp_` past an earlier in-progress `SubmitGfx`.
    std::uint64_t AllocateAndReserveStamp(std::atomic<std::uint64_t>& stamp_counter,
                                          bool is_asc = false) noexcept;

    /// Explicitly reserves `submit_stamp` in `active_submits_` before plan assembly or queue work.
    void ReserveSubmission(std::uint64_t submit_stamp, bool is_asc = false) noexcept;

    /// Commits all memory writes exported by a covered `AssembledSubmissionPlan` under `submit_stamp`.
    void CommitPlanWrites(std::uint64_t submit_stamp,
                          const AssembledSubmissionPlan& plan) noexcept;

    /// Advances RMW + CE shadows AND records all memory writes of a fallback GFX submission.
    /// Returns `true` when the RMW shadow remains exact, or `false` when an unresolved `COND_EXEC`
    /// or unreadable IB requires synchronizing the RMW shadow from `CommandProcessor` after decode.
    bool RecordFallbackGfxSubmission(std::uint64_t submit_stamp,
                                     std::span<const std::uint32_t> dcb_words,
                                     std::span<const std::uint32_t> ccb_words,
                                     ZeroCpCeState& inout_ce,
                                     std::uint32_t& inout_vgt_dma_base_hi,
                                     std::uint32_t& inout_cp_strmout_cntl,
                                     bool& inout_predication_active,
                                     std::uint32_t num_counter_pairs = 8u,
                                     std::uint8_t max_guest_va_bits = 40,
                                     std::uint64_t min_mapped_guest_va = 0x100000ull,
                                     bool cond_exec_legacy = false,
                                     GuestMemoryCallbacks mem_cb = {}) noexcept;

    /// Scans an async compute submission (`SubmitAsc`) and records all memory-writing packets as
    /// `UnknownGpuWrite` hazards until GPU completion is confirmed.
    void RecordComputeSubmission(std::uint64_t submit_stamp,
                                 std::span<const std::uint32_t> acb_words,
                                 std::uint8_t max_guest_va_bits = 40,
                                 std::uint64_t min_mapped_guest_va = 0x100000ull,
                                 GuestMemoryCallbacks mem_cb = {}) noexcept;

    /// Marks `submit_stamp` as decoded on `bb:GpuComm` and assigns it the next monotonic decode
    /// sequence number, so out-of-order queue completion (`AscQueue` ahead of waiting `GfxQueue`)
    /// never retires an undecoded submission's hazard entries.
    std::uint64_t MarkDecoded(std::uint64_t submit_stamp) noexcept;
    [[nodiscard]] std::uint64_t CurrentDecodeSeq() const noexcept;

    /// Prunes only entries whose submission has been decoded (`decode_seq <= completed_decode_seq`)
    /// and completed on the GPU, preserving any older submission still waiting in another queue.
    void RetireDecodedUpTo(std::uint64_t completed_decode_seq) noexcept;

    /// Prunes all tracked writes from submissions with `submit_stamp <= completed_submit_stamp`.
    void RetireUpTo(std::uint64_t completed_submit_stamp) noexcept;

    /// Returns `true` if any unretired GFX or ASC submission executed a compute dispatch (or has
    /// an unrecorded `AscQueue` reservation `!= ignore_unrecorded_stamp`) whose arbitrary UAV/SSBO
    /// writes are not enumerated in PM4 write packets.
    [[nodiscard]] bool HasUnretiredComputeDispatch(
        std::uint64_t ignore_unrecorded_stamp = 0) const noexcept;

    /// Returns `true` if any unretired asynchronous compute (`AscQueue`) submission executed (or
    /// is still recording) a compute dispatch or suffered write eviction.
    [[nodiscard]] bool HasUnretiredAsyncCompute() const noexcept;

    /// Returns `true` if `[addr, addr + num_bytes)` can be concurrently modified by an unretired
    /// `AscQueue` submission (either via an async compute dispatch, an unretired evicted submit, a
    /// reserved-in-progress ASC submit, or an explicit async PM4 write overlapping the range).
    [[nodiscard]] bool HasAsyncWriteHazard(std::uint64_t addr,
                                           std::size_t num_bytes) const noexcept;

    /// Returns `true` if any unretired tracked write, unretired evicted overflow submission, or
    /// unrecorded `AscQueue` reservation (`stamp != ignore_unrecorded_stamp`) may overlap
    /// `[addr, addr + num_bytes)`. Used to reject GPU/DMA/ASC-modified nested IBs.
    [[nodiscard]] bool HasOverlappingWrite(
        std::uint64_t addr, std::size_t num_bytes,
        std::uint64_t ignore_unrecorded_stamp = 0) const noexcept;

    /// Resolves `unresolved_mask` bytes (`num_bytes <= 64`, or arbitrary `num_bytes` via `resolved`
    /// flags) in `[addr, addr + num_bytes)`. Returns `false` if any unresolved byte hits an active
    /// `UnknownGpuWrite` hazard, tracker overflow, or (when `forbid_compute_clobber` is true) an
    /// unretired compute dispatch newer than or asynchronous with a candidate write.
    [[nodiscard]] bool ResolveBytes(std::uint64_t addr, std::size_t num_bytes,
                                    std::uint8_t* inout_dst,
                                    std::uint8_t* inout_resolved_flags,
                                    bool forbid_compute_clobber = false) const noexcept;

private:
    static constexpr std::uint32_t kNullIdx = ~0u;

    struct Entry {
        ExportedMemWrite::Kind kind = ExportedMemWrite::Kind::KnownGfxOrdered;
        std::uint8_t inline_bytes = 0;
        bool is_asc = false;
        bool live = true;
        std::uint32_t bytes = 0;
        std::uint32_t next_in_submit = kNullIdx;
        std::uint64_t submit_stamp = 0;
        std::uint64_t decode_seq = ~0ull;
        std::uint64_t order_seq = 0;
        std::uint64_t addr = 0;
        std::uint64_t imm = 0;
        std::vector<std::uint8_t> staged{};
    };

    struct ActiveSubmit {
        std::uint64_t submit_stamp = 0;
        std::uint64_t decode_seq = ~0ull;
        std::uint64_t last_compute_order_seq = 0;
        bool evicted_writes = false;
        bool has_compute = false;
        bool has_writes = false;
        bool recorded = false;
        bool is_asc = false;
    };

    struct SubmitSlot {
        std::uint64_t submit_stamp = 0;
        std::uint64_t decode_seq = ~0ull;
        std::uint64_t last_compute_order_seq = 0;
        std::uint32_t order_prev = kNullIdx;
        std::uint32_t order_next = kNullIdx;
        std::uint32_t decoded_prev = kNullIdx;
        std::uint32_t decoded_next = kNullIdx;
        std::uint32_t first_entry = kNullIdx;
        std::uint32_t last_entry = kNullIdx;
        bool occupied = false;
        bool in_decoded_list = false;
        bool evicted_writes = false;
        bool has_compute = false;
        bool has_writes = false;
        bool recorded = false;
        bool is_asc = false;
    };

    static constexpr std::size_t kMaxEvictedBitmapBits = 1u << 20; // 1M stamps = 128 KiB max

    ActiveSubmit* GetOrCreateSubmitLocked(std::uint64_t submit_stamp, bool is_asc = false) noexcept;
    void InitRingLocked() noexcept;
    [[nodiscard]] std::uint32_t FindSlotIdxLocked(std::uint64_t submit_stamp) const noexcept;
    SubmitSlot* GetOrCreateSlotLocked(std::uint64_t submit_stamp, bool is_asc = false,
                                      std::uint32_t* out_idx = nullptr) noexcept;
    void MoveSubmitSlotLocked(std::uint32_t from_idx, std::uint32_t to_idx) noexcept;
    void EraseSlotTableEntryLocked(std::uint32_t slot_idx) noexcept;
    void UnlinkSlotOrderLocked(std::uint32_t slot_idx) noexcept;
    void UnlinkSlotDecodedLocked(std::uint32_t slot_idx) noexcept;
    void LinkSlotDecodedTailLocked(std::uint32_t slot_idx) noexcept;
    void NoteSlotStateDeltaLocked(const SubmitSlot& s, int sign) noexcept;
    void RetireSlotEntriesLocked(SubmitSlot& s) noexcept;
    void AdvanceEntryTailLocked() noexcept;
    void CompactEntryRingLocked() noexcept;
    void AppendRingEntryLocked(Entry&& e, bool is_asc = false) noexcept;
    void PruneOrphanedRingEntriesLocked() noexcept;

    void MarkExistingRecordedLocked(std::uint64_t submit_stamp) noexcept;
    void MarkStampEvictedUndecodedLocked(std::uint64_t stamp) noexcept;
    [[nodiscard]] bool IsStampEvictedUndecodedLocked(std::uint64_t stamp) const noexcept;
    bool ClearStampEvictedUndecodedLocked(std::uint64_t stamp) noexcept;
    [[nodiscard]] bool HasUnretiredEvictedSubmitsLocked() const noexcept;
    [[nodiscard]] bool HasEvictedUnretiredLocked() const noexcept;
    void AppendEntryLocked(Entry&& e, bool is_asc = false) noexcept;

    mutable std::mutex mutex_;
    bool use_ring_ = true;
    std::size_t max_entries_ = kDefaultMaxEntries;
    std::size_t max_active_submits_ = kDefaultMaxActiveSubmits;
    std::uint64_t retired_stamp_ = 0;
    std::uint64_t max_decoded_retired_stamp_ = 0;
    std::uint64_t next_decode_seq_ = 0;
    std::uint64_t retired_decode_seq_ = 0;
    std::uint64_t next_order_seq_ = 0;
    std::uint64_t evicted_undecoded_submits_ = 0;
    std::uint64_t evicted_bitmap_base_stamp_ = 0;
    std::uint64_t max_evicted_stamp_ = 0;
    std::uint64_t max_evicted_decode_seq_ = 0;
    std::uint64_t max_evicted_decoded_stamp_ = 0;
    std::uint64_t submit_overflow_events_ = 0;
    bool evicted_entries_until_drain_ = false;
    bool sticky_unbounded_eviction_ = false;
    bool has_orphaned_entries_ = false;
    std::vector<std::uint64_t> evicted_undecoded_bits_{};

    // O(1) indexed ring storage (`BB_ZERO_CP_TRACKER_RING=1`):
    std::vector<SubmitSlot> submit_ring_{};
    std::uint32_t submit_ring_mask_ = 0u;
    std::size_t active_submit_count_ = 0u;
    std::uint32_t oldest_slot_ = kNullIdx;
    std::uint32_t newest_slot_ = kNullIdx;
    std::uint32_t decoded_head_ = kNullIdx;
    std::uint32_t decoded_tail_ = kNullIdx;
    std::size_t ring_compute_submits_ = 0u;
    std::size_t ring_asc_unrecorded_ = 0u;
    std::size_t ring_asc_compute_or_evicted_ = 0u;
    std::size_t ring_evicted_write_submits_ = 0u;

    std::vector<Entry> entry_ring_{};
    std::uint32_t entry_ring_mask_ = 0u;
    std::uint64_t entry_tail_ = 0ull;
    std::uint64_t entry_head_ = 0ull;
    std::size_t live_entry_count_ = 0u;
    std::size_t ring_asc_live_entries_ = 0u;

    // Legacy fallback storage (`BB_ZERO_CP_TRACKER_RING=0`):
    std::deque<Entry> entries_;
    std::deque<ActiveSubmit> active_submits_;
};

/// Bounded non-blocking submission plan queue (Step 3 rule: if full or busy, never wait on a game
/// thread — immediately return `false` so the caller hands the submission to `CommandProcessor`).
class ZeroCpSubmitQueue {
public:
    explicit ZeroCpSubmitQueue(std::size_t max_depth = 64) noexcept : max_depth_(max_depth) {}

    void SetMaxEntriesForTest(std::size_t max_depth) noexcept { SetMaxDepth(max_depth); }
    void SetMaxDepth(std::size_t max_depth) noexcept;
    [[nodiscard]] std::size_t MaxDepth() const noexcept;
    [[nodiscard]] std::size_t Pending() const noexcept;

    [[nodiscard]] bool TryEnqueue(AssembledSubmissionPlan&& plan) noexcept;
    [[nodiscard]] bool TryDequeue(AssembledSubmissionPlan& out_plan) noexcept;
    void Clear() noexcept;

private:
    mutable std::mutex mutex_;
    std::size_t max_depth_ = 64;
    std::deque<AssembledSubmissionPlan> queue_;
};

struct ZeroCpAssemblerStats {
    std::uint64_t submits_inspected = 0;
    std::uint64_t submits_covered = 0;
    std::uint64_t submits_executed = 0;
    std::uint64_t submits_fallback = 0;
    std::uint64_t dry_run_verified = 0;
    std::uint64_t dry_run_mismatches = 0;
    std::uint64_t ccb_dumps_staged = 0;
    std::uint64_t ccb_bytes_staged = 0;
    std::uint64_t assemble_ns_total = 0;
    std::uint64_t draw_prep_skipped = 0;
    std::uint64_t game_async_fast_forwarded = 0;
    std::uint64_t gnm_ready_fast_forwarded = 0;
    std::uint64_t spans_summarized = 0;
    std::uint64_t span_dwords_skipped_zero_pm4 = 0;
    std::uint64_t submitted_copy_skipped = 0;
    std::uint64_t submitted_copy_bytes_saved = 0;
    std::uint64_t aux_snapshot_bytes = 0;
    std::uint64_t predecoded_ccb_commits = 0;
    std::uint64_t tracker_submit_overflows = 0;
    std::array<std::uint64_t, 16> fallback_by_reason{};
};

void NoteAssemblerSubmissionResult(const AssembledSubmissionPlan& plan, bool executed) noexcept;
void NoteAssemblerDryRunVerify(bool matched) noexcept;
void NoteZeroCpBypassedScans(bool skipped_draw_prep, bool fast_forwarded_async,
                             bool fast_forwarded_ready) noexcept;
void NoteZeroCpCopyAndCcbSavings(bool skipped_copy, std::uint64_t bytes_saved,
                                 bool predecoded_ccb,
                                 std::uint64_t aux_snapshot_bytes = 0ull) noexcept;
[[nodiscard]] ZeroCpAssemblerStats GetAssemblerStats() noexcept;
void ResetAssemblerStatsForTest() noexcept;
void ReportZeroCpAssembler() noexcept;
void ReportZeroCpPeriodic() noexcept;

} // namespace BbCp::ZeroCp
