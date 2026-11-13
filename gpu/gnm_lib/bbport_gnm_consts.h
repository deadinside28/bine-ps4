// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: zero-copy small constants (BB_GNM_DIRECT_CONSTS) backed by BbGnmLib 42/42 knowledge,
// lock-free 16-KiB constant-ring slab wraparound tracking, O(1) 64-KiB chunk resolution in
// BbLayer::GpuMemory, and collision-free 64-KiB chunk packet tracking for DumpConstRam/WRITE_DATA.
#pragma once

#include <cstdint>
#include <functional>

namespace BbLayer {
struct MemorySource;
}
namespace Core {
class MemoryManager;
}

namespace BbGnmConsts {

enum class Mode : std::uint8_t {
    Off = 0,
    On = 1,
    Shadow = 2,
    Uma = 3,
};

enum class Origin : std::uint8_t {
    BufferInitConst = 0, ///< Gnm::Buffer::initAsConstantBuffer
    BufferSetBase = 1,   ///< Gnm::Buffer::setBaseAddress
    CbAlloc = 2,         ///< dcb.allocateFromCommandBuffer
    DcbSetVsharp = 3,    ///< dcb.setVsharpInUserData
};

enum class RejectReason : std::uint8_t {
    None = 0,
    Warmup = 1,        ///< first lap of a ring slab (calibrating EOP wrap distance)
    WrapHazard = 2,    ///< ring wrapped while previous lap's GPU tick was unfinished
    SubEopArena = 3,   ///< slab wraps faster than the GPU EOP window
    Unconfirmed = 4,   ///< neither monotonic ring slab nor write-trapped static asset
    Unaligned = 5,     ///< direct chunk offset violates minStorageBufferOffsetAlignment
    NoChunkSource = 6, ///< not whole in a single BbLayer::MemorySource guest chunk
};

struct DirectSlice {
    const BbLayer::MemorySource* source = nullptr;
    std::uint64_t offset = 0;
    std::uint32_t ring_id = 0; ///< non-zero, != ~0u tag for V2SetSkip
    bool from_trapped = false; ///< true: static AssetObject under ChunkEpoch::Trapped
    bool from_hook = false;    ///< true: slab also observed through libGnm guest hooks
    RejectReason reject = RejectReason::None;
};

struct Summary {
    std::uint64_t hook_notes;
    std::uint64_t hook_arena_direct;
    std::uint64_t inline_arena_direct;
    std::uint64_t trapped_direct;
    std::uint64_t warmup_copy;
    std::uint64_t wrap_hazard_copy;
    std::uint64_t sub_eop_copy;
    std::uint64_t unaligned_copy;
    std::uint64_t no_source_copy;
    std::uint64_t other_copy;
    std::uint64_t gpu_hazard_copy;
    std::uint64_t chunk_cache_hits;
    std::uint64_t chunk_cache_misses;
    std::uint64_t wraps_detected;
    std::uint64_t hot_wraps_detected;
    std::uint64_t shadow_checked;
    std::uint64_t shadow_changed_bind;
    std::uint64_t shadow_changed_eop;
    std::uint64_t shadow_rejected_changed_eop;
};

/// BB_GNM_DIRECT_CONSTS=0|1|uma|shadow (default uma: zero-copy only where small reads are in
/// place; =1 forces it on discrete GPUs too; read once unless overridden in tests).
Mode GetMode();

/// True when direct zero-copy binding should run on the draw path.
bool DirectEnabled(bool small_reads_in_place, bool layer_memory);

/// True when =shadow byte verification and dry-run classification are active.
bool ShadowEnabled(bool layer_memory);

/// Whether the guest-thread observers must journal constant slices for the direct/shadow modes on
/// this machine: set once by the draw path (the default UMA mode journals nothing on a discrete
/// GPU, where the direct binding is never taken). The journal costs a memcpy and atomics in the
/// game's own setVsharp/initAsConstantBuffer calls, so a mode that cannot use it must not pay.
bool SliceTracking();
void SetSliceTracking(bool on);

/// Combined cache generation key for O(1) 64-KiB chunk resolution.
std::uint64_t MakeChunkCacheGeneration(std::uint64_t unmaps_queued, std::uint64_t layer_generation,
                                       std::uint64_t source_version);

/// Guest-thread producer (4.4 ns hooks in BbGnmObjects / BbGnmDcb, lock-free, zero TLS).
void NoteSlice(std::uint64_t address, std::uint32_t size, Origin origin);

/// Records a small constant rejected earlier by GPU-modified / pending-write / mirror checks.
void NoteGpuHazardCopy();

/// Stage A / draw thread: evaluates [address, address + size) for direct zero-copy binding and
/// resolves its {BbLayer::MemorySource*, offset} in O(1) per 64-KiB chunk.
DirectSlice TryResolveDirect(std::uint64_t address, std::uint32_t size,
                             std::uint64_t storage_alignment, std::uint64_t cache_generation,
                             std::uint64_t current_submit_tick,
                             const std::function<bool(std::uint64_t)>& is_tick_free);

/// BB_EXP_TRUST_CONSTS (experiment, unsafe): the chunk resolution of TryResolveDirect alone, with no
/// readiness proof (the game may rewrite the bytes before the GPU reads them). Measures what the
/// per-binding checks cost stage A.
DirectSlice ResolveChunkOnly(std::uint64_t address, std::uint32_t size,
                             std::uint64_t storage_alignment, std::uint64_t cache_generation);

/// Collision-free 64-KiB chunk packet tracking (avoids hashed PendingReads false ConstRam waits).
void NoteStageARead(std::uint64_t address, std::uint64_t size, std::uint64_t packet);
void NoteStageBRead(std::uint64_t address, std::uint64_t size, std::uint64_t packet,
                    std::uint64_t current_tick);
std::uint64_t NewestStageARead(std::uint64_t address, std::uint64_t size);
std::uint64_t NewestStageBRead(std::uint64_t address, std::uint64_t size);

/// Shadow mode (=shadow): high bit set on returned id so it never collides with SubmConsts ids.
inline constexpr std::uint64_t ShadowIdBit = std::uint64_t{1} << 63;
std::uint64_t CaptureShadow(Core::MemoryManager& memory, std::uint64_t address, std::uint32_t size,
                            bool direct_approved, const std::uint8_t** out_bytes);
void DiscardShadow(std::uint64_t id);
void OnShadowBind(Core::MemoryManager& memory, std::uint64_t id, std::uint64_t tick,
                  const std::function<void(std::function<void()>)>& signal_after_gpu);

/// Snapshot of counters and periodic report line (called from BbGnmObjects::Report and shadow).
Summary GetSummary();
void Report();

/// Unit-test helpers.
void SetModeForTest(Mode mode, bool force_gnm_lib = true);
void ResetForTest();

} // namespace BbGnmConsts
