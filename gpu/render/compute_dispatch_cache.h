// SPDX-License-Identifier: MPL-2.0
// ComputeDispatchCache / DirectCompute: cached fast path for compute dispatches, O(1) chunk-epoch
// code validation, ComputeSpecWitness specialization hashing, single-pass copy-shader range
// extraction, CS user-data dirty tracking, pipeline-level V2 compute binding plans, epoch-gated
// buffer/BDA resolution memoization, repeat-program GetComputePipeline memoization, and
// zero-allocation compute scratch bindings.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "common/types.h"

namespace Vulkan {

class Rasterizer;

namespace DirectCompute {

/// BB_COMPUTE_FASTPATH (default 1): enables 1024-slot ComputeDispatchCache, V2 compute
/// constant-table/SRT slice caching, and DirectCompute defaults unless explicitly disabled.
[[nodiscard]] bool ComputeFastpathEnabled() noexcept;

/// BB_COMPUTE_FAST_BIND (default 1, rollback =0): enables pipeline-level V2 compute descriptor
/// binding templates, epoch-gated ComputeBufferMemo with sound RO->RW write-tracking, O(1)
/// repeat-program GetComputePipeline memoization, and zero-allocation ComputeFastBindScratch.
[[nodiscard]] bool ComputeFastBindEnabled() noexcept;

/// BB_DIRECT_COMPUTE (default 1 when BB_COMPUTE_FASTPATH=1): enables ComputeDispatchCache,
/// single-lambda compute recording, intra-series bindPipeline/pushDescriptorSetKHR deduplication,
/// and batched KickRecording.
[[nodiscard]] bool DirectComputeEnabled() noexcept;

/// BB_DIRECT_COMPUTE_FAST (default 1): spreads partial-mask ComputeDispatchCache entries across
/// all sets using per-pipeline cached masks, validates bound images per-image instead of failing
/// on global ImageStateEpoch bumps, and avoids redundant descriptor vector copies on cache hits.
[[nodiscard]] bool DirectComputeFastEnabled() noexcept;

/// BB_DIRECT_COMPUTE_V2_CACHE (default 1): allows V2FlatStages() compute shaders into
/// ComputeDispatchCache with cached flat user-data stream slices.
[[nodiscard]] bool DirectComputeV2CacheEnabled() noexcept;

/// BB_COMPUTE_MEMO_ALL (default 1 when BB_COMPUTE_FAST_BIND=1 or BB_COMPUTE_FASTPATH=1): extends
/// ComputePipelineMemo to all V2 compute shaders via ComputeSpecWitness and replaces full binary
/// XXH3 hashing with O(1) ChunkEpoch code stamps.
[[nodiscard]] bool ComputeMemoAllEnabled() noexcept;

/// BB_COPY_RANGES_SINGLE_PASS (default 1): extracts copy-shader destination writes and 64 KiB
/// source/destination paged ranges in a single linear pass over the guest control list.
[[nodiscard]] bool CopyRangesSinglePassEnabled() noexcept;

// ---------------------------------------------------------------------------
// 1. O(1) Code ChunkEpoch Stamp
// ---------------------------------------------------------------------------

struct CodeEpochStamp {
    u64 stamp = 0;
    bool valid = false;
};

/// Computes an O(1) epoch stamp over the 64 KiB chunks covering [pgm_addr, pgm_addr + code_bytes).
/// Uses an explicit `epoch_table` when supplied (for standalone unit tests); otherwise queries
/// BbMem::ChunkEpoch::table when chunk-epoch tracking is active and the range is write-trapped.
[[nodiscard]] CodeEpochStamp ComputeCodeEpochStamp(
    VAddr pgm_addr, u64 code_bytes, const std::atomic<u32>* epoch_table = nullptr,
    u64 epoch_table_slots = 0, u32 chunk_shift = 16) noexcept;

// ---------------------------------------------------------------------------
// 2. ComputeSpecWitness (specialization witness for ComputePipelineMemo)
// ---------------------------------------------------------------------------

static constexpr u32 kMaxSpecWitnessEntries = 32;
static constexpr u32 kMaxPagedWitnessBuffers = 32;

/// One specializing dword read from CS user-data or a 1-level SRT table.
struct SpecWitnessEntry {
    u8 ud_slot = 0;            ///< CS user_data slot (or low slot of 64-bit SRT root pointer)
    u8 is_table = 0;           ///< 0: direct cs.user_data[ud_slot]; 1: *(ptr + table_dword_offset*4)
    u16 table_dword_offset = 0;
    u32 word_mask = 0xFFFFFFFFu;
};

/// One V# buffer descriptor whose paged status (IsPagedBuffer) is part of the compute module key.
struct PagedWitnessBuffer {
    u8 table_mask = 0;
    std::array<u8, 4> ud_slot{};
    std::array<u16, 4> table_dword_offset{};
    std::array<u32, 4> immediate{};
    u8 immediate_mask = 0;
};

struct ComputeSpecWitnessDesc {
    std::array<SpecWitnessEntry, kMaxSpecWitnessEntries> entries{};
    u8 count = 0;
    std::array<PagedWitnessBuffer, kMaxPagedWitnessBuffers> paged_buffers{};
    u8 paged_count = 0;
    bool supported = false;

    void Clear() noexcept {
        count = 0;
        paged_count = 0;
        supported = false;
    }

    bool AddDirectWord(u8 ud_slot, u32 word_mask = 0xFFFFFFFFu) noexcept {
        for (u8 i = 0; i < count; ++i) {
            if (entries[i].is_table == 0 && entries[i].ud_slot == ud_slot) {
                entries[i].word_mask |= word_mask;
                return true;
            }
        }
        if (count >= kMaxSpecWitnessEntries) {
            supported = false;
            return false;
        }
        entries[count++] = SpecWitnessEntry{ud_slot, 0, 0, word_mask};
        return true;
    }

    bool AddTableWord(u8 ptr_ud_slot, u16 dword_offset, u32 word_mask = 0xFFFFFFFFu) noexcept {
        for (u8 i = 0; i < count; ++i) {
            if (entries[i].is_table != 0 && entries[i].ud_slot == ptr_ud_slot &&
                entries[i].table_dword_offset == dword_offset) {
                entries[i].word_mask |= word_mask;
                return true;
            }
        }
        if (count >= kMaxSpecWitnessEntries) {
            supported = false;
            return false;
        }
        entries[count++] = SpecWitnessEntry{ptr_ud_slot, 1, dword_offset, word_mask};
        return true;
    }
};

using IsMappedFn = bool (*)(VAddr addr, u64 size);
using IsPagedFn = bool (*)(const std::array<u32, 4>& sharp_dwords, u64 pgm_hash);

/// Evaluates `desc` against live `user_data` (and guest SRT tables guarded by `is_mapped`,
/// coalescing mapped-range checks per 1-level SRT root). When `paged_active` is true and
/// `is_paged != nullptr`, also folds the exact paged-buffer bitmask into `out_hash` without
/// hashing raw buffer base addresses.
[[nodiscard]] bool EvaluateComputeSpecWitness(
    const ComputeSpecWitnessDesc& desc, std::span<const u32> user_data, u64 pgm_hash,
    bool paged_active, u64& out_hash, IsMappedFn is_mapped = nullptr,
    IsPagedFn is_paged = nullptr) noexcept;

// ---------------------------------------------------------------------------
// 3. Single-pass Copy-Shader Summary Extraction (BB_COPY_RANGES_SINGLE_PASS)
// ---------------------------------------------------------------------------

using CopyRangeList = std::vector<std::pair<unsigned long long, unsigned long long>>;

struct CopyControlWord {
    u32 dst_idx;
    u32 src_idx;
    u32 end;
};
static_assert(sizeof(CopyControlWord) == 12);

/// Reusable heap-owned scratch vectors (no large thread_local buffers).
struct CopySummaryScratch {
    CopyRangeList raw_src;
    CopyRangeList raw_dst;
    std::vector<CopyControlWord> compacted_ctl;
    bool last_src_monotonic = false;
    bool last_dst_monotonic = false;
};

/// Deduplicates exact-duplicate `CopyControlWord` entries (including FD4 ring tail padding in
/// 1024-group dispatches) using a stack-local open-addressed table. Populates `out_compacted`
/// only when `kept < groups`; clears `out_compacted` and returns `groups` when all entries are
/// distinct.
[[nodiscard]] u32 CompactCopyControlWords(
    const CopyControlWord* ctl, u32 groups,
    std::vector<CopyControlWord>& out_compacted) noexcept;

/// Single-pass extraction of copy-shader destination write ranges (`dest_gap`), source paged
/// ranges (`paged_gap`), and destination paged ranges (`paged_gap`). Takes an O(N) sort-free
/// fast path whenever guest control entries have monotonically non-decreasing addresses.
[[nodiscard]] bool ExtractCopyShaderSummaryRaw(
    const CopyControlWord* ctl, u32 groups, u64 src_base, u64 src_stride, u64 dst_base,
    u64 dst_stride, u64 dest_gap, u64 paged_gap, bool want_writes, bool want_paged,
    CopyRangeList& out_writes, CopyRangeList& out_src_ranges, CopyRangeList& out_dst_ranges,
    CopySummaryScratch& scratch, bool dedup_ctl = false) noexcept;

// ---------------------------------------------------------------------------
// 4. CS User-Data Dirty Tracking (0x2E40..0x2E4F)
// ---------------------------------------------------------------------------

/// Computes a 16-bit mask of changed CS user-data registers in ~2 ns.
[[nodiscard]] inline u16 ComputeChangedUdMask(const std::array<u32, 16>& prev_ud,
                                              const std::array<u32, 16>& cur_ud) noexcept {
    u16 mask = 0;
    for (u32 i = 0; i < 16; ++i) {
        if (prev_ud[i] != cur_ud[i]) {
            mask |= static_cast<u16>(1u << i);
        }
    }
    return mask;
}

struct CsDirtyTracker {
    std::array<u32, 16> last_ud{};
    u16 dirty_ud_mask = 0xFFFFu;
    u32 prog_gen = 0;
    bool valid = false;

    /// Called from cp_compute.cpp on SET_SH_REG inside the compute SH register window.
    void NoteComputeShRegWrite(u32 rel_word_offset, u32 count) noexcept {
        constexpr u32 kUdWordOffset = 0x40;
        constexpr u32 kUdWords = 16;
        if (rel_word_offset < kUdWordOffset) {
            ++prog_gen;
        }
        const u32 write_end = rel_word_offset + count;
        const u32 ud_lo = std::max(rel_word_offset, kUdWordOffset);
        const u32 ud_hi = std::min(write_end, kUdWordOffset + kUdWords);
        for (u32 w = ud_lo; w < ud_hi; ++w) {
            dirty_ud_mask |= static_cast<u16>(1u << (w - kUdWordOffset));
        }
    }

    /// Compares `cur_ud` against the last snapshot (protecting against any direct Regs() write
    /// that bypassed cp_compute.cpp), updates `last_ud`, and returns the exact changed mask.
    [[nodiscard]] u16 SyncAndGetChangedMask(const std::array<u32, 16>& cur_ud) noexcept {
        if (!valid) {
            last_ud = cur_ud;
            dirty_ud_mask = 0;
            valid = true;
            return 0xFFFFu;
        }
        const u16 changed = ComputeChangedUdMask(last_ud, cur_ud);
        last_ud = cur_ud;
        dirty_ud_mask = 0;
        return changed;
    }

    void Reset() noexcept {
        dirty_ud_mask = 0xFFFFu;
        valid = false;
    }
};

/// Global per-queue dirty tracker updated by cp_compute.cpp (safe for direct PM4 paths too).
inline CsDirtyTracker& QueueDirtyTracker(u32 queue_idx) noexcept {
    static constexpr u32 kMaxQueues = 64;
    static std::array<CsDirtyTracker, kMaxQueues> trackers{};
    return trackers[queue_idx < kMaxQueues ? queue_idx : 0];
}

// ---------------------------------------------------------------------------
// 5. Pipeline-Level V2 Compute Binding Plan (BB_COMPUTE_FAST_BIND)
// ---------------------------------------------------------------------------

enum class ComputePlanDescKind : u8 {
    StorageBuffer = 0,
    Constants = 1,
    GdsBuffer = 2,
    BdaPageTable = 3,
    SampledImage = 4,
    StorageImage = 5,
    Sampler = 6,
};

enum class ComputePlanSlotKind : u8 {
    FlatUserData = 0,
    StageConstantTable = 1,
    InlineConstantTable = 2,
    StorageBuffer = 3,
    GdsBuffer = 4,
    BdaPageTable = 5,
};

enum class ComputeSharpSourceKind : u8 {
    DirectUdContig4 = 0,    ///< 4 contiguous dwords in flat[source[0]..source[0]+3]
    DirectUdMix4 = 1,       ///< 4 inline/immediate dwords (table_mask == 0)
    OneLevelSrtContig4 = 2, ///< 4 contiguous dwords in 1-level SRT root at table_offset[0]
    OneLevelSrtMix4 = 3,    ///< mixed inline/immediate + 1-level SRT root dwords
    GenericFallback = 4,    ///< 2-level nested SRT or non-4-dword fallback
};

struct ComputePlanInputTable {
    u32 root = 0;
    u32 bytes = 0;
};

struct ComputePlanInputDesc {
    static constexpr u32 kFlatNone = ~0u;

    ComputePlanDescKind kind = ComputePlanDescKind::StorageBuffer;
    u32 binding = 0;
    u32 offset_index = ~0u; ///< dense buffer_ordinal slot in PushData::buf_offsets
    u8 dwords = 0;
    u8 table_mask = 0;
    u8 nested_mask = 0;
    bool paged = false;
    bool is_written_base = false; ///< UsageWrite | UsageAtomic
    bool is_store = false;        ///< UsageStore (enabled when VsharpWritableOn)
    bool is_formatted = false;    ///< UsageFormatted
    bool has_bda_usage = false;   ///< BdaPageTable resource.usage != 0
    bool bda_writes = false;      ///< BdaPageTable UsageWrite | UsageStore | UsageAtomic
    std::array<u32, 8> source{kFlatNone, kFlatNone, kFlatNone, kFlatNone,
                              kFlatNone, kFlatNone, kFlatNone, kFlatNone};
    std::array<u32, 8> immediate{};
    std::array<u32, 8> table_offset{};
    std::array<u32, 8> ptr_offset{};
};

struct ComputeSrtRootPlan {
    u8 root_sgpr = 0;
    u32 max_end_byte = 0;
};

struct ComputePlanSlot {
    ComputePlanSlotKind kind = ComputePlanSlotKind::StorageBuffer;
    ComputeSharpSourceKind sharp_source = ComputeSharpSourceKind::GenericFallback;
    u32 dst_binding = 0;
    u32 vk_descriptor_type = 7; ///< VK_DESCRIPTOR_TYPE_STORAGE_BUFFER (= 7)
    u32 offset_index = ~0u;
    u16 desc_index = 0xFFFFu;   ///< index in V2Descriptors(Compute)
    u8 srt_root_idx = 0xFFu;
    u8 const_root_sgpr = 0xFFu;
    u32 const_bytes = 0;
    u32 const_hint_bytes = 0;
    bool is_written_base = false;
    bool is_store = false;
    bool is_texel = false;
    bool is_paged = false;
    bool has_bda_usage = false;
    bool bda_writes = false;
    u8 dwords = 0;
    u8 table_mask = 0;
    u8 nested_mask = 0;
    std::array<u32, 4> source{};
    std::array<u32, 4> immediate{};
    std::array<u32, 4> table_offset{};

    [[nodiscard]] bool IsWritten(bool vsharp_writable_on) const noexcept {
        return is_written_base || (vsharp_writable_on && is_store);
    }
};

struct ComputeBindingPlan {
    static constexpr u32 kMaxPlanSlots = 64;
    static constexpr u32 kMaxPlanSrtRoots = 16;

    const void* pipeline_key = nullptr;
    u32 slot_count = 0;
    u32 srt_root_count = 0;
    u8 packed_ud_count = 0;
    std::array<u8, 16> packed_ud_regs{};
    u16 descriptor_ud_mask = 0;
    bool has_flat_ssbo = false;
    u32 flat_ssbo_binding = 0;
    bool has_images_or_samplers = false;
    bool uses_dma = false;
    bool supported = false;
    std::array<ComputeSrtRootPlan, kMaxPlanSrtRoots> srt_roots{};
    std::array<ComputePlanSlot, kMaxPlanSlots> slots{};
};

/// Precomputes a pipeline-level V2 compute binding template preserving exact `BindV2Descriptors`
/// write order (`FlatUserData` -> `StageConstantTable`s -> `V2Descriptors` in plan order) and
/// `offset_index` (`buffer_ordinal++`) alignment.
[[nodiscard]] bool BuildComputeBindingPlan(
    const void* pipeline_key, bool has_flat_ssbo, u32 flat_ssbo_binding, bool packs_ud,
    u32 ud_mask, bool stage_uses_dma, u32 constant_table_binding_base,
    std::span<const ComputePlanInputTable> stage_tables, std::span<const u32> root_max_bytes,
    std::span<const ComputePlanInputDesc> descriptors, ComputeBindingPlan& out_plan,
    const char** out_reason = nullptr) noexcept;

struct ComputeStagedSrt {
    u32 root = 0;
    const u8* data = nullptr;
    u32 size = 0;
};

/// Resolves and pre-validates deduplicated 1-level SRT root pointers once per dispatch.
void PrepareComputeSrtRoots(
    const ComputeBindingPlan& plan, std::span<const u32> flat_ud,
    std::span<const ComputeStagedSrt> staged_srts,
    std::array<const u8*, ComputeBindingPlan::kMaxPlanSrtRoots>& out_root_ptrs,
    std::array<u32, ComputeBindingPlan::kMaxPlanSrtRoots>& out_root_verified_bytes,
    IsMappedFn is_mapped = nullptr) noexcept;

/// Resolves 4 V# sharp dwords for a `StorageBuffer` plan slot using pre-validated SRT roots.
/// Returns false if `slot.sharp_source == GenericFallback` or if any source word is unmapped /
/// out of bounds (zeroing `out_dwords` on failure so callers bind null/zero identically).
[[nodiscard]] bool ResolveComputeSlotSharp4(
    const ComputePlanSlot& slot, std::span<const u32> flat_ud,
    std::span<const ComputeStagedSrt> staged_srts,
    const std::array<const u8*, ComputeBindingPlan::kMaxPlanSrtRoots>& srt_root_ptrs,
    const std::array<u32, ComputeBindingPlan::kMaxPlanSrtRoots>& srt_root_verified_bytes,
    std::array<u32, 4>& out_dwords, IsMappedFn is_mapped = nullptr) noexcept;

// ---------------------------------------------------------------------------
// 6. Epoch-Gated Buffer Resolution & BDA Memo (ComputeBufferMemo)
// ---------------------------------------------------------------------------

struct ComputeBufferMemoEntry {
    VAddr guest_addr = 0;
    u64 guest_size = 0;
    const void* buffer_ptr = nullptr; ///< const VideoCore::Buffer*
    u64 vk_buffer = 0;
    u64 bound_offset = 0;             ///< aligned down to StorageMinAlignment
    u64 bound_range = 0;              ///< clamped descriptor range
    u64 raw_offset = 0;               ///< unaligned offset inside Buffer*
    u64 bda = 0;                      ///< BufferDeviceAddress() + raw_offset
    u64 binding_gen = 0;              ///< BufferCache::BindingGeneration()
    u64 epoch_stamp = 0;              ///< ChunkEpoch stamp (for read-only coherence)
    u64 tick = 0;                     ///< Scheduler::CurrentTick()
    u64 stream_lap = 0;               ///< StreamBuffer::Lap() when is_stream
    u32 coarse_second = 0;            ///< BbStats::coarse_second
    u8 bound_adjust = 0;              ///< raw_offset - bound_offset (< 256)
    bool epoch_uses_global = false;   ///< true if epoch_stamp carries ChunkEpoch::GlobalFlag
    bool is_in_place = false;         ///< buffer->is_chunk_buffer
    bool is_stream = false;           ///< buffer == &stream_buffer
    bool write_ready = false;         ///< true ONLY after writable in-place bind succeeded
    bool valid = false;
};

struct ComputeBufferMemoPredicates {
    void* user = nullptr;
    bool (*stamp_holds)(void* user, u64 stored_stamp, VAddr addr, u64 size) noexcept = nullptr;
    bool (*is_gpu_modified)(void* user, VAddr addr, u64 size) noexcept = nullptr;
    bool (*is_mirrored)(void* user, VAddr addr, u64 size) noexcept = nullptr;
    bool (*has_mirror_gpu_modified)(void* user, VAddr addr, u64 size) noexcept = nullptr;
    bool (*touch_stream)(void* user, u64 offset, u32 size, u64 lap, u64 tick) noexcept = nullptr;
    bool allow_write_ready_ro_reuse = true;
};

class ComputeBufferMemo {
public:
    static constexpr u32 kSets = 64;
    static constexpr u32 kWays = 2;

    [[nodiscard]] const ComputeBufferMemoEntry* Lookup(
        VAddr guest_addr, u64 guest_size, bool is_written, bool writable_on, u64 cur_binding_gen,
        u64 cur_tick, u32 cur_second, const ComputeBufferMemoPredicates& preds) noexcept;

    void Store(const ComputeBufferMemoEntry& entry) noexcept;

    void InvalidateRange(VAddr guest_addr, u64 guest_size) noexcept;

    void Clear() noexcept;

private:
    static u32 SetIndex(VAddr addr, u64 size) noexcept {
        const u64 h = ((u64(addr) >> 6) * 0x9E3779B97F4A7C15ull) ^ (size * 0xBF58476D1CE4E5B9ull);
        return static_cast<u32>((h ^ (h >> 32)) & (kSets - 1u));
    }

    struct Set {
        std::array<ComputeBufferMemoEntry, kWays> ways{};
        u8 rr = 0;
    };
    std::array<Set, kSets> sets_{};
};

// ---------------------------------------------------------------------------
// 7. Repeat-Program GetComputePipeline Memo (RepeatComputeProgramMemo)
// ---------------------------------------------------------------------------

struct RepeatComputeProgramKey {
    VAddr pgm_addr = 0;
    std::array<u32, 2> settings_words{};
    u32 resource_limits = 0;
    u32 num_thread_x = 0;
    u32 num_thread_y = 0;
    u32 num_thread_z = 0;
    bool v2_on = false;
    bool paged_active = false;
    u64 pipeline_cache_epoch = 0;

    [[nodiscard]] bool operator==(const RepeatComputeProgramKey&) const noexcept = default;
};

struct RepeatComputeProgramEntry {
    RepeatComputeProgramKey key{};
    u32 code_dwords = 0;
    u64 code_hash = 0;
    CodeEpochStamp code_stamp{};
    u64 pgm_hash = 0;
    bool has_spec_witness = false;
    u64 spec_witness_hash = 0;
    ComputeSpecWitnessDesc spec_witness{};
    const void* pipeline_ptr = nullptr; ///< const ComputePipeline*
    void* mutable_info_ptr = nullptr;   ///< Shader::Info* (Program::info)
    u64 last_use = 0;
    bool valid = false;
};

struct RepeatComputeProgramCallbacks {
    void* user = nullptr;
    bool (*sync_and_is_mapped)(void* user, VAddr pgm_addr, u64 code_bytes) noexcept = nullptr;
    bool (*verify_code_hash)(void* user, VAddr pgm_addr, u64 code_bytes,
                             u64 expected_hash) noexcept = nullptr;
    IsMappedFn is_mapped = nullptr;
    IsPagedFn is_paged = nullptr;
    const std::atomic<u32>* test_epoch_table = nullptr;
    u64 test_epoch_slots = 0;
};

enum class RepeatMemoMissReason : u8 {
    None = 0,
    InvalidAddr,
    EmptyOrEvicted,
    KeyEpoch,
    KeyPaged,
    KeyThreads,
    KeySettings,
    KeyRsrc,
    KeyV2,
    Unmapped,
    CodeHash,
    WitnessEval,
    WitnessHash,
};

class RepeatComputeProgramMemo {
public:
    static constexpr u32 kSlots = 32;

    [[nodiscard]] const RepeatComputeProgramEntry* Lookup(
        const RepeatComputeProgramKey& key, std::span<const u32> user_data,
        const RepeatComputeProgramCallbacks& cb,
        RepeatMemoMissReason* out_miss_reason = nullptr) noexcept;

    void Store(const RepeatComputeProgramEntry& entry) noexcept;

    void Clear() noexcept;

private:
    std::array<RepeatComputeProgramEntry, kSlots> entries_{};
    u32 last_hit_idx_ = 0;
    u64 clock_ = 0;
};

// ---------------------------------------------------------------------------
// 8. ComputeDispatchCache & Zero-Allocation ComputeFastBindScratch
// ---------------------------------------------------------------------------

struct CachedBufferInfo {
    u64 vk_buffer = 0;
    u64 offset = 0;
    u64 range = 0;
};

struct CachedImageInfo {
    u64 vk_sampler = 0;
    u64 vk_image_view = 0;
    u32 vk_image_layout = 0;
    u32 pad = 0;
};

struct CachedWriteDesc {
    u32 dst_binding = 0;
    u32 dst_array_element = 0;
    u32 descriptor_count = 1;
    u32 vk_descriptor_type = 0;
    u16 info_index = 0;
    u8 is_image = 0;
    u8 is_const_table = 0;
};

struct CachedBufferMeta {
    const void* buffer_ptr = nullptr; ///< const VideoCore::Buffer* (nullptr for paged bindings)
    VAddr guest_addr = 0;
    u64 offset = 0;
    u64 epoch_stamp = 0;
    u32 size = 0;
    bool is_written = false;
    bool is_in_place = false;
    bool is_paged = false;
};

struct CachedImageMeta {
    u32 image_id_index = 0;
    u32 view_id_index = 0;
    u64 image_uid = 0;
    u32 expected_layout = 0;
    bool is_storage_write = false;
};

struct CachedSrtRootStamp {
    VAddr address = 0;
    u32 bytes = 0;
    u64 epoch_stamp = 0;
};

struct CachedConstantTableRef {
    u16 buffer_info_index = 0xFFFFu;
    u16 srt_root_index = 0xFFFFu;
    u32 bytes = 0;
    u64 offset = 0;
    u64 stream_lap = 0;
    u64 content_hash = 0;
};

struct ComputeStreamRecordPlan {
    bool need_bind_pipeline = true;
    bool need_push_descriptors = true;
};

struct FastBoundBuffer {
    const void* buffer_ptr = nullptr; ///< const VideoCore::Buffer* (nullptr = paged)
    u64 offset = 0;
    u32 size = 0;
    bool is_written = false;
    VAddr guest = 0;
};

struct FastStreamSliceMemo {
    u64 tag = 0;
    VAddr guest_addr = 0;
    u32 bytes = 0;
    u64 vk_buffer = 0;
    u64 offset = 0;
    u64 stream_lap = 0;
    u64 content_hash = 0;
    std::array<u32, 16> inline_words{};
    bool has_inline_words = false;
    bool valid = false;
};

/// Zero-allocation scratch storage for fast V2 compute binding. Reuses fixed-capacity arrays and
/// resets only active prefix counts (`0..prev_count`) while coalescing duplicate/contiguous buffer
/// hazard-tracking ranges.
struct ComputeFastBindScratch {
    static constexpr u32 kMaxWrites = 64;
    static constexpr u32 kMaxBoundBuffers = kMaxWrites;
    static constexpr u32 kMaxStreamMemos = 8;

    u32 write_count = 0;
    u32 prev_write_count = 0;
    u32 raw_bound_count = 0;
    u32 prev_raw_bound_count = 0;
    u32 coalesced_bound_count = 0;
    u32 prev_coalesced_bound_count = 0;
    bool needs_barrier = false;
    u64 set0_hash = 0;

    std::array<CachedBufferInfo, kMaxWrites> buffer_infos{};
    std::array<CachedWriteDesc, kMaxWrites> writes{};
    std::array<FastBoundBuffer, kMaxBoundBuffers> raw_bound_buffers{};
    std::array<FastBoundBuffer, kMaxBoundBuffers> coalesced_bound_buffers{};
    std::array<FastStreamSliceMemo, kMaxStreamMemos> stream_memos{};

    void BeginDispatch() noexcept {
        prev_write_count = write_count;
        prev_raw_bound_count = raw_bound_count;
        prev_coalesced_bound_count = coalesced_bound_count;
        write_count = 0;
        raw_bound_count = 0;
        coalesced_bound_count = 0;
        needs_barrier = false;
        set0_hash = 0;
    }

    void ResetActivePrefix() noexcept {
        prev_write_count = write_count;
        prev_raw_bound_count = raw_bound_count;
        prev_coalesced_bound_count = coalesced_bound_count;
        write_count = 0;
        raw_bound_count = 0;
        coalesced_bound_count = 0;
        needs_barrier = false;
        set0_hash = 0;
    }

    /// Appends a bound buffer and coalesces duplicate or contiguous intervals with matching
    /// `buffer_ptr` and compatible `is_written` / `guest` mapping so post-dispatch
    /// `AccessGuestBuffer` performs minimal interval-tree insertions.
    void AddBoundBuffer(const void* buffer_ptr, u64 offset, u32 size, bool is_written,
                        VAddr guest) noexcept;
};

class ComputeDispatchCache {
public:
    static constexpr u32 kSets = 256;
    static constexpr u32 kWays = 4;
    static constexpr u32 kPipelineMaskSlots = 256;
    static constexpr u32 kBindingPlanSlots = 256;
    static constexpr u32 kMaxCachedBuffers = 32;
    static constexpr u32 kMaxCachedImages = 16;
    static constexpr u32 kMaxCachedWrites = 48;
    static constexpr u32 kMaxSrtRoots = 8;
    static constexpr u32 kKickBatchSize = 8;
    static constexpr u32 kPushDataMaxBytes = 128;

    struct Entry {
        const void* pipeline_key = nullptr;
        u64 relevant_ud_hash = 0;
        u16 descriptor_ud_mask = 0xFFFFu; ///< UD slots affecting descriptors/SRT/flat SSBO
        u16 scalar_ud_mask = 0;           ///< UD slots affecting only inline push_data.ud_regs
        bool has_flat_ssbo = false;
        u16 flat_buffer_info_index = 0xFFFFu;
        u32 flat_size = 0;
        u64 flat_offset = 0;
        u64 flat_stream_lap = 0;
        u64 flat_hash = 0;

        // Validation epochs
        u64 buffer_binding_gen = 0;
        u64 texture_registry_gen = 0;
        u64 texture_sampler_epoch = 0;
        u64 image_state_epoch = 0;
        u32 srt_root_count = 0;
        std::array<CachedSrtRootStamp, kMaxSrtRoots> srt_roots{};
        u32 constant_table_count = 0;
        std::array<CachedConstantTableRef, kMaxSrtRoots> constant_tables{};

        // Cached push constant block (raw 128-byte Shader::PushData image)
        std::array<u8, kPushDataMaxBytes> push_bytes{};
        u32 push_size = 0;
        /// Byte offset inside `push_bytes` for each scalar CS user_data register (0xFF = none).
        std::array<u8, 16> scalar_ud_byte_offset{};

        // Cached set-0 descriptors
        u32 buffer_info_count = 0;
        std::array<CachedBufferInfo, kMaxCachedWrites> buffer_infos{};
        u32 image_info_count = 0;
        std::array<CachedImageInfo, kMaxCachedWrites> image_infos{};
        u32 write_count = 0;
        std::array<CachedWriteDesc, kMaxCachedWrites> writes{};
        u64 set0_hash = 0;

        // Mandatory barrier / coherence metadata
        u32 bound_buffer_count = 0;
        std::array<CachedBufferMeta, kMaxCachedBuffers> bound_buffers{};
        u32 bound_image_count = 0;
        std::array<CachedImageMeta, kMaxCachedImages> bound_images{};

        u64 last_use = 0;
        bool valid = false;
    };

    /// Returns the heap-allocated ComputeDispatchCache instance owned for `owner`.
    static ComputeDispatchCache& For(const Rasterizer* owner);

    /// Computes a deterministic 64-bit hash of the CS user_data slots selected by `ud_mask`.
    [[nodiscard]] static u64 HashMaskedUserData(const std::array<u32, 16>& user_data,
                                                u16 ud_mask) noexcept;

    /// Computes a deterministic 64-bit hash over set-0 descriptor writes and their infos.
    [[nodiscard]] static u64 HashSet0Descriptors(u64 layout_handle,
                                                 std::span<const CachedWriteDesc> writes,
                                                 std::span<const CachedBufferInfo> buf_infos,
                                                 std::span<const CachedImageInfo> img_infos) noexcept;

    struct PublishedComputeProgram {
        VAddr cs_pgm_addr = 0;
        u64 code_bytes = 0;
        CodeEpochStamp code_stamp{};
        u64 fallback_chunk_stamp = 0;
        bool has_fallback_chunk_stamp = false;
        const void* pipeline_key = nullptr;
        u64 vk_pipeline = 0;
        u64 vk_layout = 0;
        u16 descriptor_ud_mask = 0xFFFFu;
        u64 relevant_ud_hash = 0;
        u32 max_push_descriptors = 0;
        bool uses_push_descriptors = false;
        bool valid = false;
    };

    /// Looks up a matching valid entry for `(pipeline_key, user_data)` whose buffer/texture
    /// generations match. Caller must still validate `srt_roots` and `bound_images` live state.
    [[nodiscard]] Entry* Lookup(const void* pipeline_key, const std::array<u32, 16>& user_data,
                                u64 buffer_binding_gen, u64 texture_registry_gen,
                                u64 texture_sampler_epoch) noexcept;

    /// Thread-safe snapshot lookup for worker threads recording `BB_PRIMARY_STREAM_COMPUTE=1`.
    [[nodiscard]] bool LookupSnapshot(const void* pipeline_key,
                                      const std::array<u32, 16>& user_data,
                                      u64 buffer_binding_gen, u64 texture_registry_gen,
                                      u64 texture_sampler_epoch, Entry& out_entry) noexcept;

    /// Publishes a compiled compute pipeline's metadata so worker threads can resolve
    /// `(cs_pgm_addr, cs_user_data)` without locking `PipelineCache`.
    void PublishComputeProgram(const PublishedComputeProgram& prog) noexcept;

    [[nodiscard]] bool LookupPublishedProgram(VAddr cs_pgm_addr,
                                              const std::array<u32, 16>& user_data,
                                              PublishedComputeProgram& out_prog) const noexcept;

    [[nodiscard]] std::unique_lock<std::mutex> Lock() const noexcept {
        return std::unique_lock<std::mutex>{cache_mutex_};
    }

    /// Returns true when `pipeline_key` has a sustained miss streak and should bypass exact-UD
    /// cache lookup/population (probing periodically to detect phase changes).
    [[nodiscard]] bool ShouldBypassCache(const void* pipeline_key) noexcept;

    void NoteCacheHit(const void* pipeline_key) noexcept;
    void NoteCacheMiss(const void* pipeline_key) noexcept;

    /// Applies partial inline scalar push-constant updates to `entry` for any changed slots in
    /// `changed_ud_mask & entry.scalar_ud_mask` without invalidating set-0 descriptors.
    static void ApplyScalarPushUpdates(Entry& entry, const std::array<u32, 16>& cur_ud,
                                       u16 changed_ud_mask) noexcept;

    /// Allocates or evicts (LRU) a slot in the set for `(pipeline_key, relevant_ud_hash)`.
    [[nodiscard]] Entry& Allocate(const void* pipeline_key, u64 relevant_ud_hash,
                                  u16 descriptor_ud_mask = 0xFFFFu) noexcept;

    /// Invalidates all cached entries, plans, repeat-program memos, and buffer memos.
    void ClearEntries() noexcept;

    /// Looks up a cached `ComputeBindingPlan` for `(pipeline_key, pipeline_cache_epoch)`.
    [[nodiscard]] const ComputeBindingPlan* FindBindingPlan(
        const void* pipeline_key, u64 pipeline_cache_epoch) const noexcept;

    /// Stores a precomputed `ComputeBindingPlan` for `(pipeline_key, pipeline_cache_epoch)` and
    /// returns a pointer to the cached plan slot.
    const ComputeBindingPlan& StoreBindingPlan(const ComputeBindingPlan& plan,
                                               u64 pipeline_cache_epoch) noexcept;

    /// Decides whether `bindPipeline` and `pushDescriptorSetKHR` can be skipped within an
    /// uninterrupted compute series on the same scheduler tick, render pass, command buffer
    /// epoch, and record serial (no intervening commands recorded into the stream).
    /// Passing `set0_hash == 0` marks descriptors unhashed (`need_push_descriptors = true`) while
    /// still deduplicating `bindPipeline` when `pipeline_token` matches on the same stream.
    [[nodiscard]] ComputeStreamRecordPlan PlanStreamRecord(
        u64 scheduler_tick, u64 render_pass_serial, u64 cmd_buffer_epoch, u64 record_serial,
        u64 pipeline_token, u64 layout_token, u64 set0_hash) noexcept;

    void NoteRecordSerial(u64 record_serial) noexcept {
        last_record_serial = record_serial;
    }

    /// Forces full re-bind on the next compute dispatch (e.g. after IndirectGuard, PassPrelude,
    /// or non-direct fallback).
    void InvalidateStreamState() noexcept {
        bound_scheduler_tick = ~0ull;
        bound_render_pass_serial = ~0ull;
        bound_cmd_buffer_epoch = ~0ull;
        last_record_serial = ~0ull;
        last_pipeline_token = 0;
        last_layout_token = 0;
        last_set0_hash = 0;
    }

    /// Batches scheduler.KickRecording() to at most once every kKickBatchSize dispatches.
    [[nodiscard]] bool ShouldKickRecording() noexcept {
        if (++dispatches_since_kick >= kKickBatchSize) {
            dispatches_since_kick = 0;
            return true;
        }
        return false;
    }

    void ResetKickBatch() noexcept {
        dispatches_since_kick = 0;
    }

    CsDirtyTracker& DirtyTracker() noexcept {
        return dirty_tracker;
    }

    CopySummaryScratch& CopyScratch() noexcept {
        return copy_scratch;
    }

    ComputeBufferMemo& BufferMemo() noexcept {
        return *buffer_memo_;
    }

    RepeatComputeProgramMemo& RepeatProgramMemo() noexcept {
        return *repeat_program_memo_;
    }

    ComputeFastBindScratch& FastBindScratch() noexcept {
        return *fast_bind_scratch_;
    }

private:
    static u32 SetIndex(const void* pipeline_key, u64 relevant_ud_hash) noexcept {
        const u64 p = reinterpret_cast<std::uintptr_t>(pipeline_key);
        const u64 h = (p >> 4) ^ (relevant_ud_hash * 0x9E3779B97F4A7C15ull);
        return static_cast<u32>(h & (kSets - 1u));
    }

    static u32 MaskSlot(const void* pipeline_key) noexcept {
        const u64 p = reinterpret_cast<std::uintptr_t>(pipeline_key);
        return static_cast<u32>(((p >> 4) ^ (p >> 12)) & (kPipelineMaskSlots - 1u));
    }

    static u32 PlanSlot(const void* pipeline_key) noexcept {
        const u64 p = reinterpret_cast<std::uintptr_t>(pipeline_key);
        return static_cast<u32>(((p >> 4) ^ (p >> 13)) & (kBindingPlanSlots - 1u));
    }

    struct PipelineMaskSlot {
        const void* pipeline_key = nullptr;
        u16 descriptor_ud_mask = 0xFFFFu;
        bool valid = false;
        u16 miss_streak = 0;
        u16 probe_tick = 0;
    };

    struct BindingPlanCacheSlot {
        u64 pipeline_cache_epoch = 0;
        bool valid = false;
        ComputeBindingPlan plan{};
    };

    std::unique_ptr<std::array<std::array<Entry, kWays>, kSets>> sets_storage =
        std::make_unique<std::array<std::array<Entry, kWays>, kSets>>();
    std::array<PipelineMaskSlot, kPipelineMaskSlots> pipeline_masks{};
    std::unique_ptr<std::array<BindingPlanCacheSlot, kBindingPlanSlots>> binding_plans_ =
        std::make_unique<std::array<BindingPlanCacheSlot, kBindingPlanSlots>>();
    std::unique_ptr<ComputeBufferMemo> buffer_memo_ = std::make_unique<ComputeBufferMemo>();
    std::unique_ptr<RepeatComputeProgramMemo> repeat_program_memo_ =
        std::make_unique<RepeatComputeProgramMemo>();
    std::unique_ptr<ComputeFastBindScratch> fast_bind_scratch_ =
        std::make_unique<ComputeFastBindScratch>();
    u64 lru_clock = 0;

    // Intra-series compute command-stream deduplication state
    u64 bound_scheduler_tick = ~0ull;
    u64 bound_render_pass_serial = ~0ull;
    u64 bound_cmd_buffer_epoch = ~0ull;
    u64 last_record_serial = ~0ull;
    u64 last_pipeline_token = 0;
    u64 last_layout_token = 0;
    u64 last_set0_hash = 0;
    u32 dispatches_since_kick = 0;

    static constexpr u32 kPublishedPrograms = 64;
    mutable std::mutex cache_mutex_{};
    std::array<PublishedComputeProgram, kPublishedPrograms> published_programs_{};

    CsDirtyTracker dirty_tracker{};
    CopySummaryScratch copy_scratch{};
};

} // namespace DirectCompute
} // namespace Vulkan
