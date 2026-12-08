// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Zero-CP Step 2 (BB_ZERO_CP_RECORDS): compact 32-byte POD records for non-draw DCB commands
// (Compute dispatch, EOP/EOS events, WaitRegMem, DmaData, AcquireMem, CE/DE counters, Flip,
// Predication), pooled per-chunk slab arena, and 1-to-1 PM4 stream verifier.
// Pure C++23 + cp_pm4.h (zero Vulkan/fmt dependencies) so unit tests run standalone on CPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include "cp/cp_pm4.h"

namespace BbCp::ZeroCp {

enum class RecordsMode : std::uint8_t {
    Off = 0,
    On = 1,
    Verify = 2,
};

[[nodiscard]] RecordsMode GetRecordsMode() noexcept;
[[nodiscard]] bool RecordsEnabled() noexcept;
[[nodiscard]] bool RecordsVerify() noexcept;
/// True when either `BB_ZERO_CP_RECORDS` or `BB_ZERO_CP_ASSEMBLER` needs non-draw hook records.
[[nodiscard]] bool RecordsCaptureWanted() noexcept;
void SetRecordsModeForTest(RecordsMode mode) noexcept;

enum class NonDrawKind : std::uint8_t {
    None = 0,
    DispatchDirect = 1,
    DispatchIndirect = 2,
    EventWrite = 3,
    EventWriteEop = 4,
    EventWriteEos = 5,
    WaitRegMem = 6,
    DmaData = 7,
    WriteDataInline = 8,
    CopyData = 9,
    MemSemaphore = 10,
    AcquireMem = 11,
    WaitOnCe = 12,
    IncrementDe = 13,
    PrepareFlip = 14,
    SetPredication = 15,
    ReleaseMem = 16,
    IndirectBufferCall = 17,
};

[[nodiscard]] const char* NonDrawKindName(NonDrawKind kind) noexcept;

/// Flag encodings stored in `DcbNonDrawRecord::flags` for each `NonDrawKind`.
namespace RecFlags {
// DispatchDirect / DispatchIndirect: bit 0 = PM4 header predication bit
[[nodiscard]] constexpr std::uint16_t PackDispatch(bool predicated) noexcept {
    return predicated ? 0x1u : 0u;
}
[[nodiscard]] constexpr bool DispatchIsPredicated(std::uint16_t f) noexcept {
    return (f & 0x1u) != 0u;
}

// EventWriteEop: bits [0..2] = DataSel, bits [4..5] = IntSel
[[nodiscard]] constexpr std::uint16_t PackEop(std::uint32_t data_sel,
                                              std::uint32_t int_sel) noexcept {
    return static_cast<std::uint16_t>((data_sel & 0x7u) | ((int_sel & 0x3u) << 4));
}
[[nodiscard]] constexpr std::uint32_t EopDataSel(std::uint16_t f) noexcept { return f & 0x7u; }
[[nodiscard]] constexpr std::uint32_t EopIntSel(std::uint16_t f) noexcept {
    return (f >> 4) & 0x3u;
}

// WaitRegMem: bits [0..2] = cmp_func, bit 4 = is_memory, bit 5 = is_pfp
[[nodiscard]] constexpr std::uint16_t PackWait(std::uint32_t cmp_func, bool is_memory,
                                               bool is_pfp = false) noexcept {
    return static_cast<std::uint16_t>((cmp_func & 0x7u) | (is_memory ? 0x10u : 0u) |
                                      (is_pfp ? 0x20u : 0u));
}
[[nodiscard]] constexpr std::uint32_t WaitFunc(std::uint16_t f) noexcept { return f & 0x7u; }
[[nodiscard]] constexpr bool WaitIsMemory(std::uint16_t f) noexcept { return (f & 0x10u) != 0; }

// DmaData: bits [0..1] = dst_sel, bits [4..5] = src_sel, bit 7 = is_noop_reg (0x3022C)
[[nodiscard]] constexpr std::uint16_t PackDma(std::uint32_t dst_sel, std::uint32_t src_sel,
                                              bool is_noop = false) noexcept {
    return static_cast<std::uint16_t>((dst_sel & 0x3u) | ((src_sel & 0x3u) << 4) |
                                      (is_noop ? 0x80u : 0u));
}
[[nodiscard]] constexpr std::uint32_t DmaDstSel(std::uint16_t f) noexcept { return f & 0x3u; }
[[nodiscard]] constexpr std::uint32_t DmaSrcSel(std::uint16_t f) noexcept {
    return (f >> 4) & 0x3u;
}
[[nodiscard]] constexpr bool DmaIsNoOp(std::uint16_t f) noexcept { return (f & 0x80u) != 0; }

// EventWrite: bits [0..5] = event_type, bits [8..11] = event_index, bit 15 = non_occlusion_noop
[[nodiscard]] constexpr std::uint16_t PackEvent(std::uint32_t type, std::uint32_t index,
                                                bool non_occ) noexcept {
    return static_cast<std::uint16_t>((type & 0x3Fu) | ((index & 0xFu) << 8) |
                                      (non_occ ? 0x8000u : 0u));
}
[[nodiscard]] constexpr bool EventIsNonOcclusion(std::uint16_t f) noexcept {
    return (f & 0x8000u) != 0;
}
} // namespace RecFlags

/// Exact 32-byte POD descriptor (2 records per 64B cache line) sorted by `dcb_off` (in dwords).
struct alignas(8) DcbNonDrawRecord {
    std::uint32_t dcb_off = 0;    ///< Packet start offset in dwords from DCB slice start
    NonDrawKind kind = NonDrawKind::None;
    std::uint8_t pkt_dwords = 0;  ///< Total PM4 packet length (header + body) in dwords
    std::uint16_t flags = 0;      ///< Kind-specific packed flags (`RecFlags::*`)
    std::uint64_t a0 = 0;         ///< Primary 64-bit guest VA or `(y << 32) | x`
    std::uint64_t a1 = 0;         ///< Secondary 64-bit guest VA / immediate value / `(mask << 32) | ref`
    std::uint32_t a2 = 0;         ///< Byte count (`DmaData`/`WriteData`), `z` (`Dispatch`), or `offset`
    std::uint32_t hook_id = 0;    ///< Originating libGnm hook ID (or `0` when synthesized from PM4)
};

static_assert(sizeof(DcbNonDrawRecord) == 32, "DcbNonDrawRecord must be exactly 32 bytes");
static_assert(offsetof(DcbNonDrawRecord, a0) == 8, "a0 must be 8-byte aligned at +8");
static_assert(offsetof(DcbNonDrawRecord, a1) == 16, "a1 must be 8-byte aligned at +16");
static_assert(std::is_trivially_copyable_v<DcbNonDrawRecord>,
              "DcbNonDrawRecord must be trivially copyable POD");

/// Canonical 32-byte POD hook record alias used across DCB and ACB (`dispatch.*`) hooks.
using GnmHookRecord = DcbNonDrawRecord;

/// Constant Engine (`ConstantCommandBuffer` / `ccb.*`) hook operation kinds.
enum class CcbOpKind : std::uint8_t {
    None = 0,
    WriteConstRam = 1,       ///< Op::WriteConstRam (0x81): writeToCpRam / allocateCpRamWrite
    DumpConstRam = 2,        ///< Op::DumpConstRam (0x83): cpRamDump
    DumpConstRamOffset = 3,  ///< Op::DumpConstRamOffset (0x9E)
    IncrementCeCounter = 4,  ///< Op::IncrementCeCounter (0x84): incrementCeCounter*
    WaitOnDeCounterDiff = 5, ///< Op::WaitOnDeCounterDiff (0x88): waitOnDeCounterDiff
    SetCeBase = 6,           ///< Op::SetBase (0x76, idx=2)
    IndirectBufferConst = 7, ///< Op::IndirectBufferConst (0x33): callCommandBuffer
};

[[nodiscard]] const char* CcbOpKindName(CcbOpKind kind) noexcept;

/// Exact 32-byte POD descriptor for ConstantCommandBuffer (`ccb.*`) hook stream.
struct alignas(8) CcbHookRecord {
    std::uint32_t ccb_off = 0;    ///< Packet start offset in dwords from CCB slice start
    CcbOpKind kind = CcbOpKind::None;
    std::uint8_t pkt_dwords = 0;  ///< Total PM4 packet length in dwords (clamped to 255)
    std::uint16_t flags = 0;      ///< bit 0 = inline_alloc (0x11fd3e0) or chain (IB_CONST)
    std::uint64_t a0 = 0;         ///< `dst_gpu_addr` (Dump), first 8B payload (Write), `ib_addr`
    std::uint64_t a1 = 0;         ///< `ram_byte_off` (`0..0xBFFF`)
    std::uint32_t a2 = 0;         ///< `num_dwords`, `diff`, `inc_amount`, or `ib_dwords`
    std::uint32_t hook_id = 0;    ///< Originating libGnm hook ID (e.g. `0x11FD280u`)
};

static_assert(sizeof(CcbHookRecord) == 32, "CcbHookRecord must be exactly 32 bytes");
static_assert(offsetof(CcbHookRecord, a0) == 8, "CcbHookRecord::a0 must be at +8");
static_assert(offsetof(CcbHookRecord, a1) == 16, "CcbHookRecord::a1 must be at +16");
static_assert(std::is_trivially_copyable_v<CcbHookRecord>,
              "CcbHookRecord must be trivially copyable POD");

/// Compact register delta entry inside `SpanZeroCpSummary`.
struct SpanZeroCpRegDelta {
    std::uint32_t word = 0;
    std::uint32_t value = 0;
};

/// Compact CB/DB extent hint entry inside `SpanZeroCpSummary`.
struct SpanZeroCpExtentHint {
    std::uint8_t slot = 0;
    std::uint8_t is_db = 0;
    std::uint16_t reserved = 0;
    std::uint32_t raw_extent = 0;
};

/// Pre-built register/extent/occlusion delta summary produced at `GameVkDirect::PublishBuild`
/// so `ZeroCpAssembler` fast-forwards across covered `ExecuteSpan`s in O(deltas) with 0 PM4 reads.
struct SpanZeroCpSummary {
    bool valid = false;
    bool has_index_base = false;
    bool explicit_vgt_dma_base_hi = false;
    bool has_index_type = false;
    bool has_num_instances = false;
    bool has_strmout_flush = false;
    bool has_indirect_args = false;
    std::uint64_t final_index_base = 0;
    std::uint32_t final_index_type = 0;
    std::uint64_t final_indirect_args = 0;
    std::uint32_t final_num_instances = 1u;
    std::vector<SpanZeroCpRegDelta> reg_deltas{};
    std::vector<SpanZeroCpExtentHint> extent_hints{};
    std::vector<std::uint64_t> occlusion_event_addrs{};
};

/// Bit packing for `ZeroCpSpanSlice::flags` (preserving `sizeof(ZeroCpSpanSlice) == 16`):
///   - bit 0 (`0x1`): `has_target_hint_reg`
///   - bits 1..31 (`flags >> 1`): `1 + summary_idx` (`0` = no `SpanZeroCpSummary` attached)
namespace SpanSliceFlags {
inline constexpr std::uint32_t kHasTargetHintReg = 0x1u;
[[nodiscard]] constexpr std::uint32_t Pack(bool has_target_hint_reg,
                                           std::uint32_t summary_plus_one = 0u) noexcept {
    return (has_target_hint_reg ? kHasTargetHintReg : 0u) | (summary_plus_one << 1);
}
[[nodiscard]] constexpr bool HasTargetHintReg(std::uint32_t flags) noexcept {
    return (flags & kHasTargetHintReg) != 0u;
}
[[nodiscard]] constexpr std::uint32_t SummaryPlusOne(std::uint32_t flags) noexcept {
    return flags >> 1;
}
} // namespace SpanSliceFlags

/// Lightweight 16-byte POD span descriptor handed off from `GameVkDirect::OnSubmitGfx` to
/// `ZeroCpAssembler` on the same submitter thread (without altering `include/bine/frontend.h`).
struct alignas(8) ZeroCpSpanSlice {
    std::uint32_t dcb_off = 0; ///< Span start offset in dwords from submitted DCB start
    std::uint32_t dwords = 0;  ///< Span length in dwords
    std::uint32_t draws = 0;   ///< Number of direct draws covered inside this span
    std::uint32_t flags = 0;   ///< `SpanSliceFlags::Pack(has_target_hint_reg, summary_idx + 1)`
};

static_assert(sizeof(ZeroCpSpanSlice) == 16, "ZeroCpSpanSlice must be 16 bytes");
static_assert(std::is_trivially_copyable_v<ZeroCpSpanSlice>);

void PublishSubmitSpanSlices(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                             std::span<const ZeroCpSpanSlice> slices,
                             std::span<const SpanZeroCpSummary> summaries = {}) noexcept;
bool TakePublishedSubmitSpanSlices(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                                   std::vector<ZeroCpSpanSlice>& out_slices,
                                   std::vector<SpanZeroCpSummary>* out_summaries = nullptr) noexcept;

/// Compute SH register delta (`0x2E00 + cs_word`, `cs_word < 80`) inside an elided DCB segment.
struct ZeroCpElidedCsDelta {
    std::uint16_t cs_word = 0;
    std::uint16_t reserved = 0;
    std::uint32_t value = 0;
};

/// Non-span elided DCB state mutation slice captured on `DcbStream` under
/// `BB_GNM_DCB_REPLACE=elide` so `ZeroCpAssembler` conserves `cp.regs`, `ComputeProgram`,
/// index/instance state, `CLEAR_STATE`, and CB/DB extent hints without reading elided PM4 words.
struct ZeroCpElidedSegment {
    std::uint32_t dcb_off = 0;
    std::uint32_t dwords = 0;
    bool has_clear_state = false;
    bool has_index_base = false;
    bool explicit_vgt_dma_base_hi = false;
    bool has_index_type = false;
    bool has_num_instances = false;
    bool has_strmout_flush = false;
    bool has_indirect_args = false;
    std::uint64_t final_index_base = 0;
    std::uint32_t final_index_type = 0;
    std::uint32_t final_num_instances = 1u;
    std::uint64_t final_indirect_args = 0;
    std::vector<SpanZeroCpRegDelta> reg_deltas{};
    std::vector<ZeroCpElidedCsDelta> cs_deltas{};
    std::vector<SpanZeroCpExtentHint> extent_hints{};
};

[[nodiscard]] bool ZeroCpElideSegmentsEnabled() noexcept;
void SetZeroCpElideSegmentsForTest(int mode) noexcept;
void PublishSubmitElidedSegments(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                                 std::span<const ZeroCpElidedSegment> segments) noexcept;
bool TakePublishedSubmitElidedSegments(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                                       std::vector<ZeroCpElidedSegment>& out_segments) noexcept;

using ConsumeRecordedDrawFn = bool (*)(std::uint64_t packet_addr) noexcept;
void PublishSubmitShadowDraws(std::span<const std::uint64_t> draw_addrs,
                              ConsumeRecordedDrawFn consume_fn) noexcept;
void SettlePublishedShadowDraws(bool shadow_skipped) noexcept;

/// Pooled 8 KiB slab holding 256 `DcbNonDrawRecord` items (DXVK DxvkCsChunk-style recycling).
struct DcbRecordSlab {
    static constexpr std::size_t kCapacity = 256;
    std::uint32_t used = 0;
    DcbRecordSlab* next = nullptr;
    DcbNonDrawRecord items[kCapacity]{};
};

/// Recycled slab allocator with bounded free-list to keep steady-state frames allocation-free.
class DcbRecordArena {
public:
    DcbRecordArena() = default;
    ~DcbRecordArena();

    DcbRecordArena(const DcbRecordArena&) = delete;
    DcbRecordArena& operator=(const DcbRecordArena&) = delete;

    [[nodiscard]] DcbRecordSlab* AcquireSlab() noexcept;
    void ReleaseChain(DcbRecordSlab* head) noexcept;

    [[nodiscard]] std::uint64_t AllocatedSlabs() const noexcept;
    [[nodiscard]] std::uint64_t RecycledHits() const noexcept;

private:
    static constexpr std::size_t kMaxPooledSlabs = 128; // up to 1 MiB pooled
    DcbRecordSlab* free_head_ = nullptr;
    std::size_t free_count_ = 0;
    std::uint64_t allocated_slabs_ = 0;
    std::uint64_t recycled_hits_ = 0;
};

/// Decodes a single PM4 type-3 non-draw packet into its canonical `DcbNonDrawRecord`.
/// Returns `true` if `op` is a non-draw action/sync packet represented by `NonDrawKind`
/// (returns `false` for pure register setters, draws, fillers, `IndirectBuffer`, `CondExec`).
[[nodiscard]] bool DecodePm4NonDrawPacket(Op op, const std::uint32_t* body,
                                          std::uint32_t body_words, std::uint32_t dcb_off,
                                          DcbNonDrawRecord& out) noexcept;

/// Compares a hook-emitted record against a PM4-decoded reference record at the same `dcb_off`.
[[nodiscard]] bool RecordsMatch(const DcbNonDrawRecord& hook_rec,
                                const DcbNonDrawRecord& pm4_rec) noexcept;

/// Hook emission entry point for `bbport_gnm_dcb.cpp`. Reads `(beginptr, endptr, cmdptr)` from
/// `dcb_ptr`, checks chunk rollover (`endptr - cmdptr >= needed_dwords * 4`), computes `dcb_off`,
/// and appends to the per-chunk slab chain.
void EmitDcbHookRecord(std::uint64_t dcb_ptr, std::uint32_t needed_dwords,
                       DcbNonDrawRecord rec) noexcept;

/// Explicit range emission (used by unit tests and direct callers that already read DCB pointers).
bool EmitChunkRecord(std::uint64_t beginptr, std::uint64_t endptr, std::uint64_t cmdptr,
                     std::uint32_t needed_dwords, DcbNonDrawRecord rec) noexcept;

/// Direct packet-address emission for NID-imported `libSceGnmDriver` command writers (`gnm_commands.cpp`)
/// that receive raw `u32* cmdbuf` without a `Gnm::DrawCommandBuffer` header.
void EmitAddressRecord(std::uint64_t pkt_addr, DcbNonDrawRecord rec) noexcept;

/// Replaces an earlier `PrepareFlip` reservation record at `packet_addr` with the exact PM4
/// non-draw records (`WriteDataInline` + `PrepareFlip` + optional `WriteDataInline`/`EventWriteEop`)
/// written in-place by `PatchFlip` (`gnm_driver.cpp`).
void ReplacePatchedFlipRecords(std::uint64_t packet_addr, const std::uint32_t* packet_words,
                               std::uint32_t word_count) noexcept;

/// Extracts (and removes) all recorded `DcbNonDrawRecord`s falling inside
/// `[guest_dcb_addr, guest_dcb_addr + dcb_dwords * 4)`, normalizing each `dcb_off` relative to
/// `guest_dcb_addr` and sorting by `dcb_off`. Returns `false` if the chunk recorded a rollover
/// hazard.
bool TakeSubmittedRecords(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                          std::vector<DcbNonDrawRecord>& out_records) noexcept;

struct VerifySummary {
    std::uint32_t pm4_records = 0;
    std::uint32_t hook_records = 0;
    std::uint32_t matched = 0;
    std::uint32_t missing_hook = 0;
    std::uint32_t extra_hook = 0;
    std::uint32_t field_mismatches = 0;
    bool exact = true;
};

/// Verifies `hook_records` against the actual PM4 words of a submitted DCB `[dcb_words, dwords)`.
[[nodiscard]] VerifySummary VerifyRecordsAgainstPm4(
    std::span<const std::uint32_t> dcb_words,
    std::span<const DcbNonDrawRecord> hook_records) noexcept;

/// Submit-time hook called from `CommandProcessor::SubmitGfx` when `RecordsCaptureWanted()` is
/// true: harvests `out_records` for the submission and, in `Verify` mode, runs
/// `VerifyRecordsAgainstPm4`.
bool OnSubmitGfxRecords(std::uint64_t guest_dcb_addr, std::span<const std::uint32_t> dcb_words,
                        std::vector<DcbNonDrawRecord>& out_records) noexcept;

/// Decodes a single PM4 type-3 Constant Engine packet into its canonical `CcbHookRecord`.
[[nodiscard]] bool DecodePm4CcbPacket(Op op, const std::uint32_t* body, std::uint32_t body_words,
                                      std::uint32_t ccb_off, CcbHookRecord& out) noexcept;

/// Compares a hook-emitted `CcbHookRecord` against a PM4-decoded reference record.
[[nodiscard]] bool CcbRecordsMatch(const CcbHookRecord& hook_rec,
                                   const CcbHookRecord& pm4_rec) noexcept;

/// Hook emission entry point for `ConstantCommandBuffer` (`ccb.*`) methods.
void EmitCcbHookRecord(std::uint64_t ccb_ptr, std::uint32_t needed_dwords,
                       CcbHookRecord rec) noexcept;

/// Explicit CCB chunk range emission (used by unit tests and direct callers).
bool EmitCcbChunkRecord(std::uint64_t beginptr, std::uint64_t endptr, std::uint64_t cmdptr,
                        std::uint32_t needed_dwords, CcbHookRecord rec) noexcept;

/// Extracts (and removes) all recorded `CcbHookRecord`s inside `[guest_ccb_addr, +ccb_dwords*4)`.
bool TakeSubmittedCcbRecords(std::uint64_t guest_ccb_addr, std::uint32_t ccb_dwords,
                             std::vector<CcbHookRecord>& out_records) noexcept;

/// Verifies `hook_records` 1-to-1 against the actual PM4 words of a submitted CCB.
[[nodiscard]] VerifySummary VerifyCcbRecordsAgainstPm4(
    std::span<const std::uint32_t> ccb_words,
    std::span<const CcbHookRecord> hook_records) noexcept;

/// Submit-time CCB hook called from `CommandProcessor::SubmitGfx` when `!ccb_words.empty()`.
bool OnSubmitGfxCcbRecords(std::uint64_t guest_ccb_addr, std::span<const std::uint32_t> ccb_words,
                           std::vector<CcbHookRecord>& out_records) noexcept;

struct ZeroCpRecordStats {
    std::uint64_t hooks_emitted = 0;
    std::uint64_t rollover_skips = 0;
    std::uint64_t submits_harvested = 0;
    std::uint64_t submits_verified = 0;
    std::uint64_t records_matched = 0;
    std::uint64_t missing_hook_records = 0;
    std::uint64_t extra_hook_records = 0;
    std::uint64_t field_mismatches = 0;
    std::uint64_t slabs_allocated = 0;
    std::uint64_t slabs_recycled = 0;
    std::uint64_t ccb_hooks_emitted = 0;
    std::uint64_t ccb_submits_harvested = 0;
    std::uint64_t ccb_records_matched = 0;
    std::uint64_t ccb_mismatches = 0;
};

[[nodiscard]] ZeroCpRecordStats GetRecordStats() noexcept;
void ResetRecordStateForTest() noexcept;
void ReportZeroCpRecords() noexcept;

} // namespace BbCp::ZeroCp
