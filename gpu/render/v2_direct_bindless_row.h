// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 6 Task 3: Zero-Compute Direct Bindless Row emission for the PS4 -> Vulkan translation layer.
// Assembles and caches active binary slices of ReadyGpuDrawRow on the host when all descriptors
// and roots resolve cleanly, bypassing 384-byte ReadyGpuPrepInput writes, WitnessMix hashing,
// compute SlotChunk pre-dispatch waves, and V2ReadyReads::NoteDrawChunkTicksImpl.
// Strictly 0 bytes in PT_TLS (per-thread template caches live on the heap via OS TLS keys).
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "common/types.h"
#include "render/game_vk_prep_arena.h"
#include "render/v2_ready_flat.h"
#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class BufferCache;
}

namespace Vulkan {
class Pipeline;
class Scheduler;
namespace GameVkDirect {
struct WorkerCommandStream;
}
}

namespace Vulkan::V2DirectBindless {

inline constexpr u32 kNoArenaSlot = 0xFFFFFFFFu;
inline constexpr u32 kMaxRowBytes =
    u32(sizeof(Shader::AbiV2::ReadyGpuDrawRow) + sizeof(Shader::AbiV2::ReadyFlatExtArgs));
static_assert(kMaxRowBytes == 1536u);

/// Returns true when BB_V2_DIRECT_BINDLESS_FAST=1 is active (default =0; instant rollback =0).
[[nodiscard]] bool FastEnabled() noexcept;

/// Test override: -1 re-reads BB_V2_DIRECT_BINDLESS_FAST from environment, 0 forces off, 1 forces on.
void SetFastEnabledForTest(int mode_override) noexcept;

/// Combined generation token of bindless descriptor releases and V2Ready host index mirrors.
[[nodiscard]] u64 CurrentBindlessGen() noexcept;
void SetBindlessGenForTest(u64 gen_override, bool active) noexcept;

/// Key identifying a cached binary ReadyGpuDrawRow image in DirectBindlessTemplateCache.
struct DirectBindlessTemplateKey {
    u64 pipeline_id = 0;
    u64 material_hash = 0;
    u32 table_epoch = 0;
    u64 bindless_gen = 0;

    bool operator==(const DirectBindlessTemplateKey&) const noexcept = default;
};

/// One cached binary ReadyGpuDrawRow image and its active byte spans.
struct CachedDirectRow {
    u64 stamp = 0; ///< Matches DirectBindlessTemplateCache::CurrentStamp() while valid
    DirectBindlessTemplateKey key{};
    u64 effective_ud_hash = 0;
    u64 invalidation_epoch = 0;
    u64 resolve_snapshot = 0;
    u64 cpu_change_epoch = 0;
    u64 gpu_written_ver = 0;
    bool typed_hw = false;
    bool nested_srt = false;
    u16 flat_active_bytes = 0; ///< Active prefix [0 .. flat_active_bytes) inside ReadyFlatArgs
    u16 core_end_bytes = 704;  ///< End offset [512 .. core_end_bytes) covering UD, indices, and pull[]
    u16 ext_active_bytes = 0;  ///< Active prefix [0 .. ext_active_bytes) inside ReadyFlatExtArgs
    u16 active_bytes = 0;      ///< Total active bytes copied on steady-state hit
    bool has_guest_roots = false;
    u8 srt_root_count = 0;
    std::array<u64, 8> srt_roots{};
    std::array<u32, 8> srt_sizes{};
    std::array<u64, 8> srt_epochs{};
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<u32, 8> image_index{};
    std::array<u32, 8> sampler_index{};
    std::array<u32, 4> ps_image_index_ext{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    std::array<u32, 4> ps_sampler_index_ext{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    alignas(64) std::array<u8, kMaxRowBytes> data{};
};

/// Per-thread heap-allocated 2-way template cache (0 bytes in PT_TLS).
class DirectBindlessTemplateCache {
public:
    static constexpr u32 kNumSets = 256u;
    static constexpr u32 kNumWays = 2u;
    static constexpr u32 kBaseMemoSlots = 8u;

    DirectBindlessTemplateCache() noexcept = default;

    /// Invalidates every cached template entry in O(1) by advancing the stamp counter.
    void InvalidateAll() noexcept {
        ++current_stamp_;
        if (current_stamp_ == 0u) {
            entries_ = {};
            current_stamp_ = 1u;
        }
        for (auto& b : base_memos_) {
            b.valid = false;
        }
    }

    /// Synchronizes with global epoch invalidation notifications and explicit epoch tuples.
    void SyncEpochs(u32 table_epoch, u64 invalidation_epoch, u64 bindless_gen,
                    u64 global_inv_seq) noexcept {
        if (!epochs_seeded_) {
            epochs_seeded_ = true;
            last_table_epoch_ = table_epoch;
            last_inv_epoch_ = invalidation_epoch;
            last_bindless_gen_ = bindless_gen;
            last_global_inv_seq_ = global_inv_seq;
            return;
        }
        if (last_table_epoch_ != table_epoch || last_inv_epoch_ != invalidation_epoch ||
            last_bindless_gen_ != bindless_gen || last_global_inv_seq_ != global_inv_seq) {
            InvalidateAll();
            last_table_epoch_ = table_epoch;
            last_inv_epoch_ = invalidation_epoch;
            last_bindless_gen_ = bindless_gen;
            last_global_inv_seq_ = global_inv_seq;
        }
    }

    [[nodiscard]] u64 CurrentStamp() const noexcept { return current_stamp_; }

    [[nodiscard]] const CachedDirectRow* Lookup(const DirectBindlessTemplateKey& key,
                                                u64 effective_ud_hash,
                                                u64 invalidation_epoch,
                                                u64 resolve_snapshot,
                                                u64 cpu_change_epoch,
                                                u64 gpu_written_ver,
                                                bool typed_hw,
                                                bool nested_srt,
                                                const std::array<u32, 16>& vs_ud,
                                                const std::array<u32, 16>& ps_ud,
                                                const std::array<u32, 8>& image_index,
                                                const std::array<u32, 8>& sampler_index,
                                                const std::array<u32, 4>& ps_image_index_ext,
                                                const std::array<u32, 4>& ps_sampler_index_ext) noexcept;

    CachedDirectRow& AllocateSlot(const DirectBindlessTemplateKey& key,
                                  u64 effective_ud_hash) noexcept;

    struct PipelineBaseMemo {
        bool valid = false;
        const Pipeline* pipeline = nullptr;
        u64 pipeline_id = 0;
        bool typed_hw = false;
        bool nested_srt = false;
        u32 table_epoch = 0;
        u64 invalidation_epoch = 0;
        u64 resolve_snapshot = 0;
        u64 cpu_change_epoch = 0;
        u64 gpu_written_ver = 0;
        u16 flat_active_bytes = 0;
        u16 pull_active_bytes = 0;
        u16 ext_active_bytes = 0;
        const V2Ready::FlatRowDepMap* dep_map = nullptr;
        std::array<u32, 16> vs_ud{};
        std::array<u32, 16> ps_ud{};
        Shader::AbiV2::ReadyFlatArgs flat{};
        std::array<Shader::AbiV2::ReadyFlatPullAttr, Shader::AbiV2::ReadyFlatPullAttrCount> pull{};
        Shader::AbiV2::ReadyFlatExtArgs ext{};
    };

    [[nodiscard]] PipelineBaseMemo* FindBaseMemo(const Pipeline* pipeline, u64 pipeline_id,
                                                 bool typed_hw, bool nested_srt,
                                                 u32 table_epoch, u64 invalidation_epoch,
                                                 u64 resolve_snapshot, u64 cpu_change_epoch,
                                                 u64 gpu_written_ver) noexcept;

    PipelineBaseMemo& AcquireBaseMemoSlot(const Pipeline* pipeline, u64 pipeline_id) noexcept;

private:
    [[nodiscard]] static u32 SetIndex(const DirectBindlessTemplateKey& key,
                                      u64 effective_ud_hash) noexcept;

    u64 current_stamp_ = 1u;
    bool epochs_seeded_ = false;
    u32 last_table_epoch_ = 0u;
    u64 last_inv_epoch_ = 0u;
    u64 last_bindless_gen_ = 0u;
    u64 last_global_inv_seq_ = 0u;
    u32 next_base_memo_ = 0u;
    std::array<u8, kNumSets> mru_way_{};
    std::array<std::array<CachedDirectRow, kNumWays>, kNumSets> entries_{};
    std::array<PipelineBaseMemo, kBaseMemoSlots> base_memos_{};
};

/// Returns the calling thread's heap-allocated DirectBindlessTemplateCache (0 bytes in PT_TLS).
[[nodiscard]] DirectBindlessTemplateCache& GetThreadTemplateCache() noexcept;

/// Globally invalidates all per-thread DirectBindlessTemplateCache instances in O(1).
void InvalidateAllTemplateCaches() noexcept;

/// Observes live (table_epoch, invalidation_epoch, bindless_gen) and triggers global cache
/// invalidation whenever any of them advances.
void SyncObservedEpochs(u32 table_epoch, u64 invalidation_epoch, u64 bindless_gen) noexcept;

/// Parameters for TryEmitDirectBindlessRow.
struct DirectEmitParams {
    VideoCore::BufferCache* buffer_cache = nullptr;
    const Pipeline* pipeline = nullptr;
    u64 pipeline_id = 0;
    u64 material_hash = 0;
    u32 table_epoch = 0;
    u64 bindless_gen = 0;
    u64 invalidation_epoch = 0;
    u64 resolve_snapshot = 0;
    u64 cpu_change_epoch = 0;
    u64 gpu_written_ver = 0;
    bool host_ok = false;
    bool typed_hw = false;
    bool nested_srt = false;
    bool allow_row_delta = true;
    u32 arena_slot = kNoArenaSlot;
    std::span<const u32> vs_ud{};
    std::span<const u32> ps_ud{};
    std::array<u32, 8> image_index{};
    std::array<u32, 8> sampler_index{};
    std::array<u32, 4> ps_image_index_ext{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    std::array<u32, 4> ps_sampler_index_ext{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    u8 srt_root_count = 0;
    std::array<u64, 8> srt_roots{};
    std::array<u32, 8> srt_sizes{};
    std::array<u64, 8> srt_epochs{};
    bool srt_epochs_precomputed = false;
};

struct DirectEmitResult {
    bool emitted = false;
    bool template_hit = false;
    bool direct_ready = false;
    u16 active_bytes = 0;
};

#ifdef BINE_DIRECT_BINDLESS_STANDALONE_TEST
/// Standalone CTest hook allowing row-builder injection without linking full VideoCore/Pipeline.
using StandaloneFlatRowBuilderFn = V2Ready::DirectFlatBuildResult (*)(
    void* user_ctx, const DirectEmitParams& params, Shader::AbiV2::ReadyFlatArgs& out_flat,
    std::span<Shader::AbiV2::ReadyFlatPullAttr> out_pull,
    Shader::AbiV2::ReadyFlatExtArgs* out_ext) noexcept;

void SetStandaloneFlatRowBuilderForTest(StandaloneFlatRowBuilderFn fn, void* user_ctx) noexcept;
#endif

/// Emits ReadyGpuDrawRow directly into `dst_ready_row` using `cache` (template hit -> compact
/// memcpy; miss with host_ok -> single host BuildDirectFlatRow + cache store). Returns false on
/// disabled toggle, host_ok == false, or any unresolved descriptor/root so the caller falls back
/// transparently to standard PrepInput + V2Ready compute.
[[nodiscard]] bool TryEmitDirectBindlessRow(
    DirectBindlessTemplateCache& cache,
    const DirectEmitParams& params,
    Shader::AbiV2::ReadyGpuDrawRow* dst_ready_row,
    DirectEmitResult* out_result = nullptr) noexcept;

[[nodiscard]] bool TryEmitDirectBindlessRow(
    const DirectEmitParams& params,
    Shader::AbiV2::ReadyGpuDrawRow* dst_ready_row,
    DirectEmitResult* out_result = nullptr) noexcept;

/// Tracks per-arena-slot direct_ready state and previously written byte bounds on the heap.
void MarkSlotDirectReady(u32 slot, bool direct_ready) noexcept;
[[nodiscard]] bool IsSlotDirectReady(u32 slot) noexcept;
[[nodiscard]] bool ConsumeSlotDirectVramDirty(u32 slot) noexcept;
[[nodiscard]] bool HasAnyDirectVramDirty(
    std::span<const GameVkDirect::SlotChunk> chunks) noexcept;
void NoteArenaSlotFallback(u32 slot) noexcept;
void ResetArenaSlotTrackingForTest() noexcept;

/// Filters `direct_ready` slots out of compute SlotChunk dispatch runs while preserving the full
/// allocated chunk list in `out_retire_chunks` so `retire_tick` slot retirement stays intact.
/// Pass coalesce=false before checking per-chunk arena metadata.
void FilterAndCoalesceComputeChunks(
    std::span<const GameVkDirect::SlotChunk> input_chunks,
    std::vector<GameVkDirect::SlotChunk>& out_compute_chunks,
    std::vector<GameVkDirect::SlotChunk>* out_retire_chunks = nullptr,
    bool coalesce = true) noexcept;

/// Memory visibility barrier helpers: HOST_WRITE -> ALL_GRAPHICS_SHADER_READ (once per batch).
[[nodiscard]] vk::MemoryBarrier2 BuildHostToGraphicsBarrier(
    bool include_transfer = false) noexcept;
void NoteHostRowWritten() noexcept;
[[nodiscard]] bool HasPendingHostRowWrites() noexcept;
[[nodiscard]] bool ConsumePendingHostRowWritesForBatch(u64 batch_tick) noexcept;
void EmitHostWriteBarrier(vk::CommandBuffer cmd, bool include_transfer = false) noexcept;
void EnsurePrimaryPrologueBarrier(vk::CommandBuffer prologue_cmd) noexcept;
bool EnsurePrimaryPrologueBarrier(GameVkDirect::WorkerCommandStream& stream) noexcept;
void FlushBatchHostWriteBarrier(Scheduler* scheduler, u64 tick) noexcept;

/// Telemetry counters (reported under BB_GAME_VK_DIRECT_REPORT=1 or on shutdown when non-zero).
struct DirectBindlessStats {
    u64 direct_template_hits = 0;
    u64 direct_host_builds = 0;
    u64 compute_fallbacks = 0;
    u64 prep_bytes_saved = 0;
    u64 compute_chunks_elided = 0;
    u64 read_tick_calls_elided = 0;
    u64 host_barriers_emitted = 0;
};

void NoteComputeChunkElided(u64 count = 1) noexcept;
void NoteReadTickCallElided(u64 count = 1) noexcept;
[[nodiscard]] DirectBindlessStats GetStats() noexcept;
void ResetStats() noexcept;
void PrintReport(bool force = false) noexcept;

} // namespace Vulkan::V2DirectBindless
