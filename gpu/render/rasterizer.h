// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the Rasterizer turns the command processor's draws, dispatches and DMA into
// Vulkan work: pipeline selection, resource binding, render passes and dynamic state, recorded on
// the GPU command thread or on the draw recording thread (the two-stage draw pipeline). It also
// writes the fences and labels the guest observes, in GPU order. Its parts are in
// render/raster_*.cpp (raster_internal.h).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include "render/target_view_directory.h"
#include "shim/bb_env.h"

namespace Vulkan {

/// BB_RASTER_FRAME_FLAGS=0 (default 1): aggregate frame/display-pass flags in Rasterizer.
[[nodiscard]] inline bool RasterFrameFlagsEnabled() noexcept {
    return BB_ENV_CACHED_BOOL("BB_RASTER_FRAME_FLAGS", true);
}

/// BB_SPAN_ADMIT_FRAME_START=0 (default 1): publish live frame jitter in OnFrameStart().
[[nodiscard]] inline bool SpanAdmitFrameStartEnabled() noexcept {
    return BB_ENV_CACHED_BOOL("BB_SPAN_ADMIT_FRAME_START", true);
}

enum RasterFastFlagBits : u32 {
    kRasterFastSwitchOn              = 1u << 0,
    kRasterFastV2MotionWanted        = 1u << 1,
    kRasterFastUpscalerEnabled       = 1u << 2,
    kRasterFastUpscalerRasterScaling = 1u << 3,
    kRasterFastUpscalerAccumulating  = 1u << 4,
    kRasterFastUpscalerInUiPhase     = 1u << 5,
    kRasterFastUpscalerIsScaled      = 1u << 6,
    kRasterFastInfTaaEnabled         = 1u << 7,
    kRasterFastInfTaaActive          = 1u << 8,
    kRasterFastInfTaaSceneJitter     = 1u << 9,
    kRasterFastFrameCaptureActive    = 1u << 10,
    kRasterFastDrawCensusEnabled     = 1u << 11,
    kRasterFastCameraMotionEnabled   = 1u << 12,
};

struct RasterFrameFlagsInputs {
    bool v2_motion_wanted = false;
    bool upscaler_enabled = false;
    bool upscaler_raster_scaling = false;
    bool upscaler_accumulating = false;
    bool upscaler_in_ui_phase = false;
    bool upscaler_is_scaled = false;
    bool inf_taa_enabled = false;
    bool inf_taa_active = false;
    bool inf_taa_scene_jitter = false;
    bool frame_capture_active = false;
    bool draw_census_enabled = false;
    bool camera_motion_enabled = false;
};

[[nodiscard]] constexpr u32 PackRasterFrameFastFlags(bool switch_on,
                                                     const RasterFrameFlagsInputs& in) noexcept {
    if (!switch_on) {
        return 0u;
    }
    u32 bits = kRasterFastSwitchOn;
    if (in.v2_motion_wanted) bits |= kRasterFastV2MotionWanted;
    if (in.upscaler_enabled) bits |= kRasterFastUpscalerEnabled;
    if (in.upscaler_raster_scaling) bits |= kRasterFastUpscalerRasterScaling;
    if (in.upscaler_accumulating) bits |= kRasterFastUpscalerAccumulating;
    if (in.upscaler_in_ui_phase) bits |= kRasterFastUpscalerInUiPhase;
    if (in.upscaler_is_scaled) bits |= kRasterFastUpscalerIsScaled;
    if (in.inf_taa_enabled) bits |= kRasterFastInfTaaEnabled;
    if (in.inf_taa_active) bits |= kRasterFastInfTaaActive;
    if (in.inf_taa_scene_jitter) bits |= kRasterFastInfTaaSceneJitter;
    if (in.frame_capture_active) bits |= kRasterFastFrameCaptureActive;
    if (in.draw_census_enabled) bits |= kRasterFastDrawCensusEnabled;
    if (in.camera_motion_enabled) bits |= kRasterFastCameraMotionEnabled;
    return bits;
}

/// Epoch-aware tracker backing `Rasterizer::frame_fast_flags_` (refreshes on frame/display-pass
/// boundaries and whenever `bb_env_cache_epoch()` advances).
struct RasterFrameFlagsTracker {
    u32 flags = 0;
    u32 env_epoch = ~0u;

    template <typename SampleFn>
    void Refresh(SampleFn&& sample, u32 epoch_now = bb_env_cache_epoch()) noexcept {
        const bool switch_on = RasterFrameFlagsEnabled();
        const u32 packed = switch_on ? PackRasterFrameFastFlags(true, sample()) : 0u;
        __atomic_store_n(&flags, packed, __ATOMIC_RELEASE);
        __atomic_store_n(&env_epoch, epoch_now, __ATOMIC_RELEASE);
    }

    template <typename SampleFn>
    [[nodiscard]] u32 Get(SampleFn&& sample) noexcept {
        const u32 cur_ep = bb_env_cache_epoch();
        if (__atomic_load_n(&env_epoch, __ATOMIC_ACQUIRE) != cur_ep) [[unlikely]] {
            Refresh(sample, cur_ep);
        }
        return __atomic_load_n(&flags, __ATOMIC_ACQUIRE);
    }
};

/// Validates a single-target ClosedPassMemo entry against `Wave5::TargetViewDirectory` generation
/// so post-process and UI passes survive unrelated `TextureCache::RegistryGeneration()` bumps while
/// invalidating immediately when the target itself is republished or removed in `TargetViewDirectory`.
struct ClosedPassTargetDirStamp {
    u64 entry_stamp = 0;
    u64 cb0_dir_gen = 0;
    u64 db_dir_gen = 0;
};

[[nodiscard]] inline bool ValidateSingleTargetDirGenerations(
    const Wave5::TargetViewDirectory& dir, u64 expected_entry_stamp,
    u64 cb0_addr, vk::Format cb0_fmt, u32 cb0_w, u32 cb0_h, vk::Image expected_cb0_img,
    u32 cb0_mip, u32 cb0_layer, u32 cb0_layers,
    bool has_depth, u64 db_addr, vk::Format db_fmt, u32 db_w, u32 db_h, vk::Image expected_db_img,
    u32 db_mip, u32 db_layer, u32 db_layers,
    ClosedPassTargetDirStamp& io_stamp) noexcept {
    Wave5::TargetViewEntry tv_cb0{};
    if (cb0_addr == 0 || !dir.Lookup(cb0_addr, cb0_fmt, cb0_w, cb0_h, /*is_depth=*/false, tv_cb0)) {
        return false;
    }
    if (tv_cb0.generation == 0 || tv_cb0.image != expected_cb0_img ||
        tv_cb0.base_mip_level != cb0_mip || tv_cb0.base_array_layer != cb0_layer ||
        tv_cb0.layer_count != cb0_layers) {
        return false;
    }
    Wave5::TargetViewEntry tv_db{};
    if (has_depth) {
        if (db_addr == 0 || !dir.Lookup(db_addr, db_fmt, db_w, db_h, /*is_depth=*/true, tv_db)) {
            return false;
        }
        if (tv_db.generation == 0 || tv_db.image != expected_db_img ||
            tv_db.base_mip_level != db_mip || tv_db.base_array_layer != db_layer ||
            tv_db.layer_count != db_layers) {
            return false;
        }
    }
    if (io_stamp.entry_stamp != expected_entry_stamp || io_stamp.cb0_dir_gen == 0) {
        io_stamp.entry_stamp = expected_entry_stamp;
        io_stamp.cb0_dir_gen = tv_cb0.generation;
        io_stamp.db_dir_gen = has_depth ? tv_db.generation : 0u;
        return true;
    }
    if (tv_cb0.generation != io_stamp.cb0_dir_gen) {
        return false;
    }
    if (has_depth && tv_db.generation != io_stamp.db_dir_gen) {
        return false;
    }
    return true;
}

} // namespace Vulkan

#ifndef BINE_WAVE7B3_STANDALONE_TEST

namespace BbCp {
class CommandProcessor;
}

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <boost/icl/interval_set.hpp>
#include <thread>
#include "common/recursive_lock.h"
#include "common/shared_first_mutex.h"
#include "buffers/buffer_cache.h"
#include "memory/page_watch.h"
#include "render/vk_bind_helper.h"
#include "shader/abi_v2/bindings.h"
#include "upscale/vk_camera_motion.h"
#include "render/vk_constant_ring.h"
#include "upscale/vk_scene_resolution.h"
#include "upscale/vk_object_motion.h"
#include "render/pass_target_fastpath.h"
#include "render/v2_ready_index_block.h"
#include "render/v2_ready_gpu_prep.h"
#include "render/v2_ready_flat.h"
#include "render/vertex_layout_memo.h"
#include "render/vk_draw_pipe.h"
#include "render/post_draw_thread.h"
#include "render/stream_submit.h"
#include "render/scene_jitter_state.h"
#include "render/vk_draw_prep.h"
#include "render/v2_root_cache.h"
#include "upscale/vk_temporal_upscaler.h"
#include "upscale/inf_taa_fsr.h"
#include "upscale/vk_vbao.h"
#include "render/dynamic_state_cache.h"
#include "render/dynamic_state_epoch.h"
#include "render/pipeline_cache.h"
#include "render/scheduler.h"
#include "render/v2_bind_tables.h"
#include "textures/texture_cache.h"
#include "render/pass_tasks.h"
#include "render/game_vk_stream.h"
#include "render/game_vk_recorder.h"
#include "render/v2_ready_reads.h"
#include "render/worker_command_stream.h"
#include "render/submit_coalescer.h"


namespace Core {
class MemoryManager;
}

namespace Vulkan {

class GraphicsPipeline;
class Runtime;
class InfDisplayFsr1;
class V2JitterShader;
class V2MaterialBundleCache;

namespace PassLight {
enum class Refusal : std::uint8_t;
} // namespace PassLight

namespace ShaderV2 {
} // namespace ShaderV2

/// BB_V2_INSTANCE_MOTION (default on): instanced draws find their object motion history by the
/// hash of their world matrices (render/v2_motion_bind.cpp).
bool V2InstanceMotionEnabled();

class PassRunner;
struct PassJob;

namespace GameVkDirect {
struct RecordedSpan;
struct GameThreadCtx;
}

class Rasterizer {
public:
    explicit Rasterizer(const Instance& bine_instance, Scheduler& bine_scheduler, Runtime& bine_runtime,
                        BbCp::CommandProcessor* bine_liverpool);
    ~Rasterizer() noexcept;

    [[nodiscard]] Runtime& GetRuntime() noexcept {
        return (runtime);
    }

    [[nodiscard]] Scheduler& GetScheduler() noexcept {
        return scheduler;
    }

    [[nodiscard]] const Instance& GetInstance() const noexcept {
        return instance;
    }

    /// BB_GAME_VK_DIRECT: the GPU thread executes a span the game thread recorded in place of its
    /// draw packets. False (and the span is recycled) when the live pass no longer fits.
    [[nodiscard]] bool ExecuteGameVkSpan(GameVkDirect::RecordedSpan& bine_span);

    /// BB_GAME_VK_DIRECT_BATCH: whether a run of same-pass spans is waiting for its single pass
    /// instance (they execute on the command processor thread only).
    [[nodiscard]] bool HasPendingGameVkSpans() const noexcept {
        return pending_game_vk.active;
    }
    [[nodiscard]] bool TryReusePendingGameVkHashes(u64 reg_gen, u32 primitive_type,
                                                   u64& out_static_hash,
                                                   u64& out_dynamic_base_hash) const noexcept {
        if ((!GameVkDirect::ExecOptEnabled() && !pending_game_vk.active) ||
            pending_game_vk_hash_cache.reg_gen != reg_gen ||
            pending_game_vk_hash_cache.primitive_type != primitive_type) {
            return false;
        }
        out_static_hash = pending_game_vk_hash_cache.static_hash;
        out_dynamic_base_hash = pending_game_vk_hash_cache.dynamic_base_hash;
        return true;
    }
    void NotePendingGameVkHashes(u64 reg_gen, u32 primitive_type, u64 static_hash,
                                 u64 dynamic_base_hash) noexcept {
        pending_game_vk_hash_cache.reg_gen = reg_gen;
        pending_game_vk_hash_cache.primitive_type = primitive_type;
        pending_game_vk_hash_cache.static_hash = static_hash;
        pending_game_vk_hash_cache.dynamic_base_hash = dynamic_base_hash;
    }

    /// BB_GAME_VK_DIRECT_OCCLUSION_BATCH: whether an occlusion EVENT_WRITE can be queued into the
    /// active pending span batch instead of flushing it immediately.
    [[nodiscard]] bool CanBatchOcclusionEvent() const noexcept;

    /// BB_GAME_VK_DIRECT_OCCLUSION_BATCH: queues an occlusion EVENT_WRITE after the currently
    /// buffered spans in `pending_game_vk` so it runs in stream order during batch flush.
    [[nodiscard]] bool EnqueuePendingGameVkOcclusion(VAddr bine_address, u32 bine_pairs);

    /// BB_GAME_VK_DIRECT_BATCH: executes the pending run now (a no-op when none is pending, and
    /// on threads that must not record: only the command processor thread mutates the run).
    /// BB_GAME_VK_DIRECT: executes the run of same-pass spans recorded since the last flush.
    /// `bine_retireAtSubmission`: the submission that carries them has not taken its timeline
    /// tick yet (a mid-DCB hand-over), so retire the secondaries at its actual tick.
    void FlushPendingGameVkSpans(bool bine_retireAtSubmission = false);

    [[nodiscard]] VideoCore::BufferCache& GetBufferCache() noexcept {
        return (buffer_cache);
    }

    [[nodiscard]] TemporalUpscaler& GetUpscaler() noexcept {
        return (*upscaler);
    }

    /// The inFAMOUS display FSR 1 path's image for `address`, if it replaced that display pass.
    bool InfDisplayOverride(VAddr bine_address, TemporalUpscaler::Display& bine_display);

    [[nodiscard]] VideoCore::TextureCache& GetTextureCache() noexcept {
        return texture_cache;
    }

    void Draw(bool bine_isIndexed, u32 bine_indexOffset = 0,
              const PreparedDraw* bine_prepared = nullptr, u64 bine_guestDrawAddr = 0,
              u64 bine_submitStamp = 0);
    void SetDirectCbRanges(u64 dcb_lo, u64 dcb_hi, u64 ib_lo, u64 ib_hi) noexcept {
        direct_dcb_lo = dcb_lo;
        direct_dcb_hi = dcb_hi;
        direct_ib_lo = ib_lo;
        direct_ib_hi = ib_hi;
    }
    void SetDirectIbRange(u64 ib_lo, u64 ib_hi) noexcept {
        direct_ib_lo = ib_lo;
        direct_ib_hi = ib_hi;
    }

    /// BB_PASS_RECORD_SKIP (render/pass_record.cpp, defined in pass_light.cpp): record one draw
    /// of a pass replayed from the record. The recorded user data becomes the draw's stage table
    /// (pass_light.h), then the light recorder (a pool worker) or the ordinary one (the
    /// sequencer's in-order fallback) records it. `stages` points into the pinned pass.
    /// `vsharps` is the producer's V# snapshot (BB_PASS_RECORD_VSHARP); empty when the record has
    /// none, and installed as W().packet_vsharps only for the duration of this draw.
    void ReplayRecordedDraw(const GraphicsPipeline* bine_pipeline,
                            const Shader::Info::UdSnapshot* bine_stages, u32 bine_numStages,
                            const Vulkan::V2Ready::IndexBlock* bine_index, bool bine_isIndexed,
                            u32 bine_indexOffset, u64 bine_readyInvEpoch, u64 bine_readyReqSeq,
                            u64 bine_dynEpoch, bool bine_light,
                            std::span<const Gcn::Buffer> bine_vsharps,
                            const Vulkan::V2Ready::GpuPrepDraw* bine_preDispatched = nullptr);
    /// BB_V2_GPU_FLAT_PREP=verify: builds the CPU reference row for a draw the pass recorder
    /// prepared before the pass opened (no DrawBindingContext around to park it in). The
    /// record's user data and V# snapshot are installed only for the call: the row must name
    /// the same roots and indices the replay of this draw will use.
    [[nodiscard]] bool PrepareVerifyReferenceRowFor(const GraphicsPipeline& bine_pipeline,
                                                    const Shader::Info::UdSnapshot* bine_stages,
                                                    u32 bine_numStages,
                                                    std::span<const Gcn::Buffer> bine_vsharps,
                                                    Vulkan::V2Ready::GpuPrepDraw& bine_prep);

    /// bbport: draw preparation workers (vk_draw_prep.h), fed and consumed by Liverpool.
    DrawPreparation& GetDrawPreparation() {
        return *draw_prep;
    }
    void DrawIndirect(bool bine_isIndexed, VAddr bine_argAddress, u32 bine_offset, u32 bine_size, u32 bine_maxCount,
                      VAddr bine_countAddress, u16 bine_vertexSgprOffset, u16 bine_instanceSgprOffset,
                      u64 bine_guestDrawAddr = 0, u64 bine_submitStamp = 0);

    void DispatchDirect();
    void DispatchIndirect(VAddr bine_address, u32 bine_offset, u32 bine_size);

    void ScopeMarker(fmt::string_view bine_fmt, fmt::format_args bine_args, auto&& bine_func) {
        if (host_markers_enabled) {
            ScopeMarkerBegin(fmt::vformat(bine_fmt, bine_args));
            bine_func();
            ScopeMarkerEnd();
        } else {
            bine_func();
        }
    }

    void ScopeMarkerBegin(const std::string_view& bine_str, bool bine_fromGuest = false);
    void ScopeMarkerEnd(bool bine_fromGuest = false);
    void ScopedMarkerInsertColor(const std::string_view& bine_str, const u32 bine_color,
                                 bool bine_fromGuest = false);

    /// `bine_waitReady=false`: the caller already resolved the whole range with
    /// WaitForReadyReadsOf (a fill written word by word, CopyDataTask).
    void FillBuffer(VAddr bine_address, u32 bine_numBytes, u32 bine_value, bool bine_isGds,
                    bool bine_waitReady = true);
    void CopyBuffer(VAddr bine_dst, VAddr bine_src, u32 bine_numBytes, bool bine_dstGds, bool bine_srcGds);
    /// bbport: whether FillBuffer/CopyBuffer into guest memory at `dst` may write it on the CPU
    /// now (otherwise the GPU writes it, in stream order).
    [[nodiscard]] bool DmaMayWriteOnCpu(VAddr bine_dst, u32 bine_numBytes);
    /// DmaMayWriteOnCpu's test for the destination plus CopyBuffer's for the source (not newer
    /// in VRAM, no image's memory): a DMA copy the CPU would make.
    [[nodiscard]] bool DmaMayCopyOnCpu(VAddr bine_dst, VAddr bine_src, u32 bine_numBytes);
    /// BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA: true when a guest-memory DMA_DATA may run in the
    /// primary command buffer ahead of an un-opened pending_game_vk batch without flushing it.
    [[nodiscard]] bool CanExecuteDmaBeforePendingBatch(VAddr dst, VAddr src, u32 num_bytes,
                                                       bool dst_gds, bool src_gds,
                                                       bool cpu_only_dma = false) noexcept;
    bool InvalidateMemory(VAddr bine_addr, u64 bine_size, bool bine_assumeLocks = false);
    /// bbport: data written into GPU memory by a path we hear of (file reads, the game's resource
    /// loaders, DMA on the CPU): invalidated, and an asset for the buffer cache.
    void NoteAssetWrite(VAddr bine_addr, u64 bine_size);
    /// bbport: the CPU has written [addr, addr + size): invalidated, its bytes kept over GPU data that
    /// is read back first.
    void InvalidateAfterWrite(VAddr bine_addr, u64 bine_size);
    /// bbport (any thread): the command processor wrote these bytes outside the command stream
    /// (labels, timestamps, occlusion results): VRAM copies of them get them too.
    void NoteLateCommandWrite(VAddr bine_addr, const void* bine_data, u64 bine_size) {
        buffer_cache.NoteLateCommandWrite(bine_addr, bine_data, bine_size);
    }
    /// bbport: the command processor wrote `size` bytes of `data` at addr with the CPU in decode order
    /// (WriteData, a constant RAM dump; the decoder reads them there). Where the GPU's own data there
    /// is in VRAM the bytes go into it in stream order, else the caches are invalidated (no write
    /// tracking). `recording_thread`: the draw recording thread, which owns the caches (no drain).
    void NoteCommandWrite(VAddr bine_addr, const void* bine_data, u64 bine_size, bool bine_recordingThread);
    /// bbport (stage A, BB_CONSTRAM_PIPE, default on): before the command processor writes guest
    /// memory with the CPU (a constant RAM dump), waits until the recording thread has run the
    /// queued packets that read those bytes (their buffer bindings, DMA), not all of them.
    void WaitForPendingReads(VAddr bine_address, u64 bine_size);
    /// The constant engine is about to dump constant RAM (BB_CE_LAZY_ROOTS): from now on stage A
    /// snapshots every v2 SRT root into the heap/ring copy again, because a dump may replace the
    /// live table between a draw's recording and stage B's CPU-side resolution. Called before
    /// WaitForPendingReads, so the packets recorded lazily (which noted their reads) are consumed
    /// before the dump writes.
    void NoteConstRamDump() noexcept {
        const_ram_used_.store(true, std::memory_order_relaxed);
    }
    void NoteReadyCeDump(VAddr address, u64 size);
    /// Stage A, the game's memory in place: waits until the GPU has run `packet` (drawn reading in
    /// place what a CPU write is about to replace), when it has not yet.
    void WaitForInPlaceReads(u64 bine_packet);
    /// A CPU write over guest memory the GPU may still read in place (stage B or stage A after a
    /// drain; BB_SUBM_CONSTS invariant S2): waits for the newest tick that read them.
    void WaitForInPlaceReadsOf(VAddr bine_address, u64 bine_size);
    /// Stage A: waits for `tick` (submitted first when it still records) for a reader the caller
    /// resolved itself (BB_V2_READY_CE_RANGE: the Ready range table's tick for a constant RAM
    /// dump), counted as a ConstRam GPU wait.
    void WaitForInPlaceTick(u64 bine_tick);
    /// BB_V2_READY: the same for the Ready draws, whose shaders read guest memory through the GPU
    /// page table: waits for the newest queued Ready draw whose reads overlap the write
    /// (render/v2_ready_reads.cpp; BB_V2_READY_WRITE_WAIT=0: Finish()).
    void WaitForReadyReadsOf(VAddr bine_address, u64 bine_size);
    /// The same wait for a thread that must not submit (a guest thread in a fault handler or a
    /// libc copy): its Record would go into the sequencer's chunk while stage B records into it.
    /// The flush goes out from the producer (stage A through the command processor, then the
    /// recording side; see v2_ready_reads.cpp), and this thread waits for it without a timeout:
    /// skipping the wait would let the write land under the queued reads. A long watchdog only
    /// prints diagnostics. Nothing to wait for when no queued Ready draw reads the range.
    void WaitForReadyReadsOfNoSubmit(VAddr bine_address, u64 bine_size);
    /// BB_V2_READY_TRAP_STATS (diagnostic): the newest queued tick whose Ready reads overlap the
    /// write's 64 KiB chunk, the 4 KiB pages it spans and its exact range, plus the recording and
    /// GPU-done ticks (the queue depth a table trap's wait works against).
    void ReadyReadAttribution(VAddr bine_address, u64 bine_size, u64* bine_chunk_tick,
                              u64* bine_page_tick, u64* bine_exact_tick, u64* bine_recording,
                              u64* bine_done);
    /// NoteCommandWrite for a write made on stage A: handed to the recording thread in order (a copy
    /// of the bytes) instead of draining it first.
    void NoteCommandWriteInOrder(VAddr bine_addr, const void* bine_data, u64 bine_size);
    /// bbport: a guest thread wrote [addr, addr + size) with a libc import (memcpy, memset, memmove)
    /// over pages the caches watch (no write tracking): what a write fault did.
    void OnCpuWrite(VAddr bine_addr, u64 bine_size);
    /// GPU thread, before a write the guest can observe (see Scheduler::WaitHostCopies).
    void WaitHostCopies() {
        DrainDrawPipe();
        scheduler.WaitHostCopies();
    }
    /// Before a write into [address, address + size): waits only when a host copy may still read
    /// it (Scheduler::WaitHostCopiesFor). BB_HOST_COPY_WAITS=all: always (the old behaviour).
    void WaitHostCopiesFor(VAddr bine_address, u64 bine_size) {
        DrainDrawPipe();
        static const bool bine_all = [] {
            const char* bine_env = bb_env("BB_HOST_COPY_WAITS");
            return bine_env && std::string_view{bine_env} == "all";
        }();
        if (bine_all) {
            scheduler.WaitHostCopies();
        } else {
            scheduler.WaitHostCopiesFor(bine_address, bine_size);
        }
    }
    /// Notes the guest memory a host copy issued now reads (see Scheduler::NoteHostCopySource).
    void NoteHostCopySource(VAddr bine_address, u64 bine_size) {
        scheduler.NoteHostCopySource(bine_address, bine_size);
    }

    /// bbport: GPU command thread: waits until the draw recording thread has recorded every
    /// draw handed to it (vk_draw_pipe.h); no-op on other threads.
    /// `line`/`function`: the caller, for the statistics of where stage A waits.
    void DrainDrawPipe(u32 bine_reason = DrawPipe::ReasonRasterizer, u32 bine_line = __builtin_LINE(),
                       const char* bine_function = __builtin_FUNCTION());
    /// Runs `task(rasterizer, copy of data)` in order with the draws: on the draw recording
    /// thread while the draw pipeline is in use (PipelinedTasks), else here after a drain.
    using OrderedTask = void (*)(Rasterizer& bine_rasterizer, const u8* bine_data);
    /// Returns true when the task was handed to the recording thread (not run yet).
    /// `reads_guest_memory`: the task may read guest memory (a CPU write on stage A over memory
    /// waits for it, WaitForPendingReads); false for fences, flips and signals.
    bool RunInOrder(OrderedTask bine_task, const void* bine_data, u32 bine_size,
                    u64 bine_toggle = BbToggle::PipelinedTasks, bool bine_readsGuestMemory = true);
    /// Stage A: the draw pipe position after the last handed-over packet, and whether the
    /// recording thread has run everything before a position.
    [[nodiscard]] u64 DrawPipeHead() const {
        return draw_pipe ? draw_pipe->Head() : 0;
    }
    [[nodiscard]] bool DrawPipeReached(u64 bine_position) const {
        return !draw_pipe || draw_pipe->Reached(bine_position);
    }
    /// Stage A: no draws waiting for the recording thread.
    [[nodiscard]] bool DrawPipeIdle() const {
        if (post_thread && !post_thread->Idle()) {
            return false; // draws still queued for packing (BB_POST_THREAD)
        }
        return !draw_pipe || draw_pipe->Idle();
    }
    /// Stage A, end of a submission: its prepared draws stay alive until the recording thread
    /// has recorded them (instead of a drain).
    void RetireSubmission();
    /// Stage A: guest memory the recording thread will write for work handed to it (storage
    /// buffers, DMA, WriteData, fences); constants overlapping it are bound there, not copied here.
    void NotePendingGpuWrite(VAddr bine_address, u64 bine_size);
    /// Stage A, right after the command processor wrote [address, address + size) into guest memory
    /// in stream order (a constant RAM dump): a ring copy of those bytes from before is stale.
    void NoteStreamWrite(VAddr bine_address, u64 bine_size);
    /// GPU command thread: a copy into guest memory by the command processor (DMA_DATA), kept
    /// until the GPU has run it for the program checks (SyncProgramWrites).
    void NoteCopyIntoMemory(VAddr bine_address, u64 bine_size);
    /// Stage A: guest memory the recording thread will read for the next packet (buffer bindings).
    void NotePendingRead(VAddr bine_address, u64 bine_size);
    /// bbport: runs `signal` once the GPU has finished every command recorded
    /// before this call (the submission of the current tick), in call order, on a thread that
    /// waits on the work semaphore: fences the guest sees when the work is done, not when it is
    /// recorded. `label` and `value`: the fence it writes (PendingSignalValue).
    void SignalAfterGpu(std::function<void()> bine_signal, VAddr bine_label = 0, u64 bine_value = 0);
    /// Whether signals wait for work not submitted yet (the GPU command thread submits it when
    /// it runs out of work, or the guest could wait for them forever).
    bool HasUnsubmittedSignals();
    /// For a stall report: the signals waiting for the GPU, the ticks and the draw pipe.
    std::string DescribeSignals();
    /// bbport (in stream order: the recording thread): a WRITE_DATA performed by
    /// the GPU, as the command processor does, instead of a CPU store now (ahead of the GPU work
    /// recorded before it). Values of up to 8 bytes are registered for WAIT_REG_MEM until the GPU
    /// has written them. False: not in place (or BB_GPU_COMMAND_WRITES=0), the caller stores it.
    bool WriteDataOnGpu(VAddr bine_address, const void* bine_data, u32 bine_size);
    /// bbport (in stream order: the recording thread): an end-of-pipe label
    /// (EVENT_WRITE_EOP/EOS) written by the GPU itself once the work recorded before it is done,
    /// as the command processor does: a buffer marker into the game's memory, where the CPU sees
    /// it. Registered for WAIT_REG_MEM like the CPU-written ones. False (the caller signals it
    /// from the CPU): not in GPU-visible guest memory, no VK_AMD_buffer_marker, BB_GPU_LABELS=0.
    bool WriteLabelOnGpu(VAddr bine_address, u64 bine_value, u32 bine_numBytes);
    /// Pass pool (sequencer, PassTasks::RunsInPass): labels may be written inside a pass by its
    /// worker now: no image write-backs queued, no occlusion results to write before a label,
    /// no BB_FREE_CHECK. Creates the timestamp writer here, not on a worker.
    bool LabelsMayRunInPass();
    /// Pass pool (sequencer): a WRITE_DATA there would be written by the GPU (WriteDataOnGpu).
    bool WriteDataGoesOnGpu(VAddr bine_address, u32 bine_size);
    /// Pass pool (the stitcher, in pass order): queues the signals a pass made for its tick.
    void QueuePassSignals(u64 bine_tick, std::vector<PassTasks::Signal>& bine_signals);
    /// bbport: a ZPASS_DONE event (the game's occlusion query) at `address` for `pairs` depth
    /// blocks, in stream order (vk_occlusion.h). False when it is left to the caller (the old
    /// memory model).
    bool OcclusionEvent(VAddr bine_address, u32 bine_pairs);
    /// Whether ZPASS_DONE events go to OcclusionEvent (the new memory model).
    static bool OcclusionTranslated();
    [[nodiscard]] bool IsOcclusionQueryOpen() const noexcept;
    /// ZPASS_DONE events translated so far.
    u64 OcclusionEvents() const;
    /// bbport (in stream order): the GPU clock (PS4: 100 MHz) written as 64 bits
    /// at `address` by the GPU, at the end of the pipe or when it gets there (vk_timestamps.h).
    /// False (the caller writes it with the CPU): BB_GPU_TIMESTAMPS=0, no timestamps, the old model.
    bool WriteTimestampOnGpu(VAddr bine_address, bool bine_endOfPipe);
    /// A fault on a page of occlusion counters watched for the game's first access
    /// (BB_OCCLUSION_READ_TRACE); false: not such a page.
    bool OnOcclusionPageAccess(VAddr bine_addr, u64 bine_rip, bool bine_write, bool bine_gpuThread);
    /// A CPU access hit a page whose newest data the GPU wrote into a VRAM copy only
    /// (BB_LAYER_READ_TRAPS): copied back first. False: not such a page.
    bool OnVramDataAccess(VAddr bine_addr, bool bine_gpuThread);
    /// BB_LAYER_PROBE (diagnostics): a CPU access to a probed block (BufferCache::LayerProbeHit).
    bool OnProbeAccess(VAddr bine_addr, u64 bine_rip, bool bine_write, bool bine_gpuThread) {
        return buffer_cache.LayerProbeHit(bine_addr, bine_rip, bine_write, bine_gpuThread);
    }
    /// End of a guest submission: submits the work recorded so far when signals wait for it and
    /// the last submission is BB_HONEST_FLUSH_US (1000) old: the GPU starts on it as the hardware
    /// would, instead of at the end of the frame, and the guest's mid-frame waits end sooner.
    void SubmitForSignals();
    /// bbport BB_PIPE_SIGNALS (default on with honest labels; 0: off): on the GPU command thread with
    /// the draw pipe, fences, the GPU idle and frame signals and the submissions for them are
    /// handed to the draw recording thread as ordered tasks instead of that thread being drained
    /// first (the GPU command thread waited for it ~15 times a frame and the GPU ran dry meanwhile).
    bool PipeSignals() const;
    /// BB_PIPE_SIGNALS with the draw pipe, asked from any thread (the signal thread): stage A then
    /// queues the flush as an ordered task (SendLightCommand) instead of draining the pipe for it.
    bool PipeSignalsEnabled() const;
    /// Stage A: the fences the recording thread ran up to `position` are in the signal queue (or
    /// written): a fence it ran but holds still (PublishSignals) is not visible there yet.
    bool SignalsPublished(u64 bine_position) const;
    /// Stage A (BB_PIPE_SIGNALS): the recording thread hands over its signals and submits the work
    /// they wait for, in order, when it gets there (one request in flight at a time).
    void RequestSignalFlush();
    u64 CurrentTick() const {
        return scheduler.CurrentTick();
    }
    /// The newest queued value of the fence at `address` (a WaitRegMem in the same stream is met
    /// by it in stream order).
    bool PendingSignalValue(VAddr bine_address, u64& bine_value);
    /// The GPU command thread or the draw recording thread (fault handling runs inline there).
    bool IsGpuSideThread() const;
    /// A guest write hit a protected page.
    /// `guest_rip`: the guest instruction that wrote (0: unknown), see BufferCache::NoteCpuWrite.
    bool OnWriteFault(VAddr bine_addr, bool bine_assumeLocks, u64 bine_guestRip = 0);
    bool ReadMemory(VAddr bine_addr, u64 bine_size, bool bine_assumeLocks = false);
    void ProcessDownloadImages();
    bool IsMapped(VAddr bine_addr, u64 bine_size);
    void MapMemory(VAddr bine_addr, u64 bine_size);
    void UnmapMemory(VAddr bine_addr, u64 bine_size);

    u64 Flush();
    /// Pushes pending work up to `bine_targetTick` at a safe span/pass boundary without waiting
    /// for GPU completion.
    void FlushToTick(u64 bine_targetTick);
    /// BB_STREAM_SUBMIT: the GPU work recorded since the last submission (a span run, an inline
    /// draw, a dispatch, an ordered copy). A relaxed store: only StreamSubmitAtBoundary reads it.
    void NoteStreamWork() noexcept {
        static const bool enabled = bb_env_on("BB_STREAM_SUBMIT");
        if (enabled) {
            stream_dirty.store(true, std::memory_order_relaxed);
        }
    }
    /// BB_STREAM_SUBMIT: at a PM4 packet boundary of a long decode, hands the work recorded so far
    /// to the GPU when it has run dry (Rasterizer::Flush: it closes the pass, publishes the
    /// signals and submits). False: nothing was submitted (the flag is off, the threshold has not
    /// passed, or the GPU still has work).
    bool StreamSubmitAtBoundary();
    void Finish();
    /// BB_PASS_DUMP (diagnostics): rows of chosen render targets at each display pass.
    void DumpPassImages(char bine_tag);
    /// BB_TRACE_GPU_INPUTS (diagnostics): the traced draw's buffer ranges, dumped at the display pass.
    void DumpTracedInputs();
    struct TracedRange {
        vk::Buffer buffer;
        vk::DeviceSize offset, size;
    };
    std::vector<TracedRange> traced_inputs;
    u64 traced_inputs_frame = 0;
    /// BB_EXP_FLIP_LAG (recording thread, at a flip): waits for the GPU to finish the frame before.
    void WaitPreviousFrame();
    /// Stage A, before a submission is decoded: images in memory the game freed before submitting
    /// it go first, in order with the draws (ProcessDeadImages). At the frame's end only, a block
    /// freed and handed out again lost the images the GPU had made in it since (black blotches, a
    /// reflection gone: BB_HEAP_SHRINK, 2026-10-25).
    void ProcessDeadImagesInOrder();
    /// A guest submission starts decoding: in order with the draws, the hot vertex copies of the
    /// one before go (BufferCache::HotVertexCopy).
    void NewGuestWorkInOrder();
    /// `started_stamp`: BbStats::started_submit_stamp when it was queued (ProcessDeadImages).
    void OnSubmit(u64 bine_startedStamp);

    PipelineCache& GetPipelineCache() {
        return pipeline_cache;
    }

    template <typename Func>
    void ForEachMappedRangeInRange(VAddr bine_addr, u64 bine_size, Func&& bine_func) {
        const auto bine_range = decltype(mapped_ranges)::interval_type::right_open(bine_addr, bine_addr + bine_size);
        Common::RecursiveSharedLock bine_lock{mapped_ranges_mutex};
        for (const auto& bine_mappedRange : (mapped_ranges & bine_range)) {
            bine_func(bine_mappedRange);
        }
    }

    std::thread::id GetGpuCommandProcessorThread();

    /// The frame-end task (CommandProcessor::SignalDecodedFrames) of guest frame `frame`, in order
    /// with the draws.
    void NoteFrameEndTask(u64 bine_frame);

    /// BB_POST_THREAD: stage A waits for the draws it queued for packing (before a command
    /// processor packet other than registers and direct draws).
    void FlushPostThread() {
        FlushPost();
    }
    /// BB_POST_THREAD: draws still queued for packing.
    [[nodiscard]] bool PostQueued() const {
        return post_thread && !post_thread->Idle();
    }
    /// Publishes pending Ready admissions/modified images; returns how many slots it handled.
    u32 PublishReadyResources(bool republish_active_targets = false);
    /// Recomputes the scene mip-bias flag of the Ready gate (cheap; PublishReadyResources did it).
    void UpdateReadyMipBias();
    void PublishReadySubmissionInOrder();
    bool FastPassBeginUsable(const GraphicsPipeline* bine_pipeline);

private:
    struct DrawBindingContext;
    /// After the display pass's draw: frame generation, preceded by the frame's own retirement.
    void RecordPendingFrameGeneration();
    void PrepareRenderState(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    /// A memo hit returns the memo's state itself: the caller takes a reference (a 300-byte
    /// RenderState copy per draw was ~1 % of the draw thread in inFAMOUS's bridge).
    const RenderState& BeginRendering(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    RenderState BeginRenderingFull(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    /// BB_FAST_PASS_TARGETS: the target lookup and the pass-state hints of PrepareRenderState,
    /// split so the cached lookup skips only the six FindTargetMemoized calls.
    void ResolveTargetsFull(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    void ApplyTargetHints(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    bool TryFastPassTargets(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    bool TryClosedPassTargets(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    struct DrawWorker;
    [[nodiscard]] bool MatchesSingleTargetClosedPass(
        const DrawWorker& worker, size_t entry_index, const Gcn::Regs& regs, u32 mrt_mask,
        u8 num_samples, const std::array<u8, Gcn::NUM_COLOR_BUFFERS>& color_samples,
        u32 motion_vectors,
        const std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS>& cb_extent,
        Gcn::CbDbExtent db_extent, bool scene_started_now, bool upscaler_on, bool raster_scale,
        u64 up_state, u64 taa_state, u8 cam_mode, u64 inval_epoch,
        bool keep_tmask_zero) const noexcept;
    void SeedSingleTargetClosedPassDir(const DrawWorker& worker, size_t entry_index) const noexcept;
    void StoreClosedPassMemo(const GraphicsPipeline* bine_pipeline, const DrawBindingContext& bine_ctx,
                             const RenderState& bine_state, bool bine_reduced);
    void StoreTargetSnapshot(const GraphicsPipeline* bine_pipeline, const DrawBindingContext& bine_ctx);
    void RestoreTargetSnapshotDescs(DrawBindingContext& bine_ctx) const;
    /// BB_DRAW_CENSUS=1: the bound draw's parts for render/draw_census.
    void NoteDrawCensus(const GraphicsPipeline* bine_pipeline, const RenderState& bine_state,
                        bool bine_passBegins, bool bine_isIndexed, u32 bine_firstVertex, u32 bine_firstInstance,
                        const DrawBindingContext& bine_ctx);
    /// BB_V2_SERIES_CENSUS=1: the bound table draw's series key for render/v2_series.
    void NoteV2SeriesCensus(const GraphicsPipeline* bine_pipeline, bool bine_passBegins,
                            const DrawBindingContext& bine_ctx);
    /// bbport frame debugger: what a hide/isolate filter matches (the pipeline, shaders, counts,
    /// guest streams and sampled textures). Only called while a capture or a filter is on.
    u64 FrameDebugKey(const GraphicsPipeline* bine_pipeline, const DrawBindingContext& bine_ctx,
                      bool bine_isIndexed, u32 bine_indexOffset, u32 bine_numIndices, u32 bine_numInstances,
                      u32 bine_firstVertex, u32 bine_firstInstance) const;
    /// bbport frame picker (raster_frame_pick.cpp): replays the draw into the R32_UINT ID target
    /// right after its real draw, with the same vertex/index buffers, layout and dynamic state.
    /// Only during a capture whose pick is armed; `state` is the pass it draws into.
    void RecordPickDraw(const GraphicsPipeline* bine_pipeline, const RenderState& bine_state,
                        bool bine_isIndexed, u32 bine_numIndices, u32 bine_numInstances, u32 bine_firstVertex,
                        u32 bine_firstInstance, u32 bine_pickId);
    /// The capture just ended: copies the ID target to the host for the click readback.
    void FinishPickCapture();
    struct PickState;
    std::shared_ptr<PickState> pick_state;
    /// The upscaler's redirection of the pass's targets to its output-size images.
    struct TargetRedirect {
        TemporalUpscaler::Target target{};
        bool color = false, depth = false;
        std::pair<u32, u32> guest_extent{1, 1};
        std::pair<vk::ImageView, vk::ImageLayout> original_color{};
    };
    /// Whether the pass draws into the reduced scene proxies; `pass_size`:
    /// the proxies' common size.
    bool ReducedPass(const GraphicsPipeline* bine_pipeline, const DrawBindingContext& bine_ctx,
                     std::optional<SceneResolution::Size>& bine_passSize);
    void BindColorAttachments(RenderState& bine_state, const GraphicsPipelineKey& bine_key, bool bine_reduced,
                              TargetRedirect& bine_redirect, DrawBindingContext& bine_ctx);
    void BindDepthAttachment(RenderState& bine_state, bool bine_reduced, TargetRedirect& bine_redirect,
                            DrawBindingContext& bine_ctx);
    /// The rectangle a draw covers (viewport 0 and scissors), clamped to width x height (frame
    /// capture notes).
    vk::Rect2D ClearDrawRect(u32 bine_width, u32 bine_height) const;
    void ApplyTargetRedirect(RenderState& bine_state, const TargetRedirect& bine_redirect,
                             const DrawBindingContext& bine_ctx);
    /// bbport: a draw continuing the open render pass with the same inputs gets the same render
    /// state (RenderStateMemo); nothing can have broken the pass in between (barriers, copies and
    /// dispatches end it).
    struct BeginSignature {
        std::array<VideoCore::ImageId, Gcn::NUM_COLOR_BUFFERS + 1> ids{};
        std::array<VideoCore::ImageViewInfo, Gcn::NUM_COLOR_BUFFERS + 1> views{};
        u32 mrt_mask = 0;
        u32 num_samples = 0;
        std::array<u8, Gcn::NUM_COLOR_BUFFERS> color_samples{};
        bool motion = false;
        bool scene_started = false;
        bool raster_scaling = false;
        u64 upscaler_state = 0;
        u64 inf_taa_state = 0;
        u64 generation = 0;
        u32 depth_control = 0;
        bool depth_valid = false;
        bool stencil_valid = false;
        bool native_viewport = false; ///< the UI composition's placement depends on it
        bool operator==(const BeginSignature&) const = default;
    };
    BeginSignature MakeBeginSignature(const GraphicsPipeline* bine_pipeline,
                                     const DrawBindingContext& bine_ctx) const;
    /// The game's UI in an output of another aspect ratio: where its 16:9 screen ends
    /// (UiComposition::ScreenEdges), 0: not such a pass.
    struct UiPlacement {
        float edge_x = 0.0f, edge_y = 0.0f;
    };
    struct BeginMemo {
        bool valid = false;
        BeginSignature signature;
        RenderState state;
        u32 scene_size = 0;
        std::array<float, 2> target_scale{};
        UiPlacement ui_placement;
    };
    /// BB_VERTEX_LAYOUT_MEMO: the cached dynamic vertex input layouts, allocated on first use.
    void Resolve();
    void DepthStencilCopy(bool bine_isDepth, bool bine_isStencil);
    void EliminateFastClear();

    void UpdateDynamicState(const GraphicsPipeline* bine_pipeline, bool bine_isIndexed,
                            const DrawBindingContext& bine_ctx) const;
    /// BB_FAST_DRAW_STATE: UpdateDynamicState unless the draw's own dynamic-state inputs and the
    /// packet epoch are the same as the ones the current command buffer state was built from.
    void UpdateDynamicStateForDraw(const GraphicsPipeline* bine_pipeline, bool bine_isIndexed,
                                   const DrawBindingContext& bine_ctx);
    void UpdateDynamicStateForDraw(const GraphicsPipeline* bine_pipeline, bool bine_isIndexed,
                                   DrawBindingContext& bine_ctx);
    void UpdateViewportScissorState() const;
    void UpdateDepthStencilState() const;
    void UpdatePrimitiveState(bool bine_isIndexed) const;
    void UpdateRasterizationState() const;
    /// Hands the setters' changes to the recorder (raster_state.cpp).
    void CommitDynamicState() const;
    /// The setters other than the colour write masks: a draw that changes only those records
    /// one command instead of rebuilding the state.
    void UpdateDynamicStateWithoutMasks(bool bine_isIndexed, const DrawBindingContext& bine_ctx) const;

    bool FilterDraw();
    bool FilterDrawPasses() const;
    [[nodiscard]] bool ScenePassUsesProxies(const GraphicsPipeline& pipeline) const noexcept;
    [[nodiscard]] bool PrepareNativeReadyImages(const GraphicsPipeline& pipeline);
    /// Parts of DrawRecord and DrawIndirectRecord: the upscaler's view of the draw, the push
    /// data scaled to the target drawn into, and the pipeline bind, dynamic state and render
    /// pass (`jitter_eligible`: not a full-screen pass).
    void NoteUpscalerDraw(const GraphicsPipeline* bine_pipeline, const DrawBindingContext& bine_ctx);
    /// BB_GAME_VK_DIRECT: the same hook for a span's recorded draws, in draw order. The span
    /// executor reports them before it begins the span's pass, as DrawRecord does per draw.
    void NoteUpscalerSpan(const GameVkDirect::RecordedSpan& span,
                          const DrawBindingContext& bine_ctx);
    /// Reads Bloodborne's 864-byte scene camera constants from the vertex stage's StorageBuffer
    /// descriptors once per G-buffer pass (shared by PrepareReadyResources and ExecuteGameVkSpan).
    void CaptureSceneCameraConstants(const GraphicsPipeline& pipeline);
    /// Computes the live scene-pass pixel and NDC jitter for V2JitterShader from the current pass
    /// depth, viewport scale, and upscaler state.
    void ComputeScenePassJitter(const DrawBindingContext& ctx,
                                std::array<float, 2>& out_pixel_jitter,
                                std::array<float, 2>& out_ndc_jitter);
    void ScaleToTarget(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    void BeginDraw(const GraphicsPipeline* bine_pipeline, const RenderState& bine_state, bool bine_isIndexed,
                   bool bine_jitterEligible, DrawBindingContext& bine_ctx,
                   const Vulkan::V2Ready::GpuPrepDraw* bine_preDispatched = nullptr);
    /// BB_PASS_MT: closes the previous pass and makes the deferred segment cut before the draw
    /// records its vertex/index commands (those are per command buffer and would otherwise be
    /// left in the previous segment). Must be called once the draw's RenderState is known.
    void CutPendingPassBefore(const RenderState& bine_state);
    /// BB_PASS_MT: the BbGnmConsts chunk-resolution generation current at this pass boundary.
    [[nodiscard]] u64 PassGeneration() const;
    /// ChunkEpoch::StampHolds, answered from a validated pass preflight stamp when one vouches
    /// for the range (BB_PASS_WORKERS; pass_mt.h), else in full.
    [[nodiscard]] bool PassEpochHolds(u64 bine_stored, VAddr bine_address, u64 bine_size) const;
    /// Everything of a direct draw after the pipeline selection (GPU thread or stage B).
    void DrawRecord(const GraphicsPipeline* bine_pipeline, const PreparedDraw* bine_usedPrepared,
                    bool bine_isIndexed, u32 bine_indexOffset, u64 bine_readyInvEpoch = 0,
                    u64 bine_readyReqSeq = 0,
                    const Vulkan::V2Ready::IndexBlock* bine_readyIndex = nullptr,
                    const Vulkan::V2Ready::GpuPrepDraw* bine_preDispatched = nullptr);
    /// bbport pass light (render/pass_light.h, defined in pass_light.cpp): whether this draw's
    /// facts let the light path take it (pass_light::Decide), and the record itself (light when
    /// the verdict is None, the ordinary way otherwise).
    bool PassLightWants(PassLight::Refusal& bine_refusal, const GraphicsPipeline* bine_pipeline,
                        u64 bine_readyInvEpoch, u64 bine_readyReqSeq);
    void DrawLight(const GraphicsPipeline* bine_pipeline, const PreparedDraw* bine_usedPrepared,
                   bool bine_isIndexed, u32 bine_indexOffset, u64 bine_readyInvEpoch,
                   u64 bine_readyReqSeq,
                   const Vulkan::V2Ready::IndexBlock* bine_readyIndex = nullptr,
                   const Vulkan::V2Ready::GpuPrepDraw* bine_preDispatched = nullptr);
    /// bbport pass light (render/pass_light.h): the pool pass's render targets and beginning,
    /// captured on its first draw and reused by the light Ready draws after it.
    bool CapturePassLightState(const RenderState& bine_state, const DrawBindingContext& bine_ctx,
                               const GraphicsPipeline* bine_pipeline, bool bine_targets_resolved);
    bool ReusePassLightState(DrawBindingContext& bine_ctx, RenderState& bine_state,
                             const GraphicsPipeline* bine_pipeline);
    /// DrawRecord's object/instance motion: the history anchor, the index range and the v2
    /// instance hashes of the draw (raster_indirect.cpp).
    void PrepareMotion(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx, bool bine_isIndexed,
                       u32 bine_indexOffset);
    static bool DrawPipeWanted();
    bool UseDrawPipe() const;
    bool OnStageA() const;
    /// Arguments of an indirect draw: `args` holds `max_count` commands `stride` apart.
    struct IndirectDraw {
        VAddr args;
        VAddr count; ///< the draw count, or 0 for max_count draws
        u32 stride;
        u32 max_count;
            u16 vertex_sgpr_offset = 0;
        u16 instance_sgpr_offset = 0;
    };
    /// Everything of an indirect draw after the pipeline selection (GPU thread or stage B).
    void DrawIndirectRecord(const GraphicsPipeline* bine_pipeline, bool bine_isIndexed,
                            const IndirectDraw& bine_indirect);
    /// Everything of an indirect dispatch after the pipeline selection.
    void DispatchIndirectRecord(const ComputePipeline* bine_pipeline, VAddr bine_args, u32 bine_size);
    /// Hands a draw (or, with `cs`, a dispatch) to the recording thread.
    void PostDraw(const Pipeline* bine_pipeline, const PreparedDraw* bine_usedPrepared, bool bine_isIndexed,
                  u32 bine_indexOffset, const Gcn::ComputeProgram* bine_cs = nullptr,
                  const IndirectDraw* bine_indirect = nullptr, u64 bine_readyInvEpoch = 0,
                  u64 bine_readyReqSeq = 0, u64 bine_guestDrawAddr = 0,
                  u64 bine_submitStamp = 0,
                  const Vulkan::V2Ready::IndexBlock* bine_readyIndex = nullptr);
    /// PostDraw on the register file and draw extents it is given (stage A's own, or the post
    /// thread's copy). On the post thread `dirty` is the record's copy and stays as it is.
    void PostDrawOn(const Gcn::Regs& regs, Gcn::RegDirty& dirty,
                    const std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS>& cb_extent,
                    const Gcn::CbDbExtent& db_extent, const Pipeline* pipeline,
                    const PreparedDraw* used_prepared, bool is_indexed, u32 index_offset,
                    const Gcn::ComputeProgram* cs, const IndirectDraw* indirect,
                    u64 ready_inv_epoch = 0, u64 ready_req_seq = 0, u64 guest_draw_addr = 0,
                    u64 submit_stamp = 0,
                    const Vulkan::V2Ready::IndexBlock* ready_index = nullptr);
    /// BB_PASS_RECORD_SKIP (defined in raster_pipe.cpp): stage A sends a certified pass as one
    /// short marker packet (the pass number in its pipeline word, its dirty register blocks as
    /// the pass's starting state); the pool worker replays the draws from the record.
    void PostRecordedPass(u64 bine_pass, u64 bine_guestDrawAddr, u64 bine_submitStamp);
    /// BB_POST_THREAD (render/raster_post_thread.cpp): whether a direct draw may go to the post
    /// thread, the record of one, running a record, and stage A's wait for the queue to run dry
    /// (before anything else it does on PostDraw's state).
    bool PostThreadTakes() const;
    void EnqueuePostDraw(const GraphicsPipeline* pipeline, const PreparedDraw* used_prepared,
                         bool is_indexed, u32 index_offset, u64 ready_inv_epoch = 0,
                         u64 ready_req_seq = 0, u64 guest_draw_addr = 0, u64 submit_stamp = 0,
                         const Vulkan::V2Ready::IndexBlock* ready_index = nullptr);
    static void RunPostRecord(void* context, const u8* record, u32 size);
    void FlushPost();
    void StartPostThread();
    /// Stage A, queue empty: the blocks `dirty` marks (all of them after CLEAR_STATE) into
    /// post_regs, as the post thread would have applied them.
    void SyncPostRegs(const Gcn::RegDirty& dirty);
    /// Everything of a direct dispatch after the pipeline selection (GPU thread or stage B).
    void DispatchRecord(const ComputePipeline* bine_pipeline);
    /// The compute registers of the dispatch being recorded.
    const Gcn::ComputeProgram& CsRegs() const;
    static void RunDrawPacket(void* bine_rasterizer, const u8* bine_packet, u32 bine_size);
    /// Pass pool: a pass worker runs a packet stage B handed it (RunDrawPacket without routing).
    static void RunPassPacket(void* bine_rasterizer, const u8* bine_packet, u32 bine_size);
    /// BB_PASS_POOL=worker, stage B: hands a draw or dispatch packet to the pass worker (true) or
    /// lets it run here (a task, after the worker is idle; no free segment).
    bool RoutePacket(const u8* bine_packet, u32 bine_size);
    /// BB_EXP_POOL_BEFORE_SCENE=1: while the upscaler follows the frame, whether this packet (its
    /// registers applied) still goes to the pass pool: the frame has not reached the scene colour.
    bool PoolBeforeScene(bool task);
    /// BB_PASS_POOL=worker: stage B is about to sleep for want of packets: the open pass ends.
    static void OnPipeIdle(void* bine_rasterizer);
    struct RingBinding;
    /// Stage A ring entries: one per guest buffer of the old walker (`NUM_BUFFERS`) or, for a
    /// pure-v2 stage with no old buffer list, one per plan V# (also capped by the plan's
    /// `NUM_BUFFERS` slots), plus the v2 SRT root snapshots (`NUM_USER_DATA_REGS`) and the flat
    /// record. The two buffer lists are exclusive: a stage has one or the other.
    static constexpr u32 MaxRingBindings = Shader::NUM_BUFFERS + Shader::NUM_USER_DATA_REGS + 1;
    void CollectRingBindings(const Shader::Info& bine_stage, const PreparedDraw* bine_prepared,
                             boost::container::static_vector<RingBinding, MaxRingBindings>& bine_out,
                             std::vector<u8>& bine_v2Roots,
                             std::span<const ShaderV2::DescriptorBinding> bine_v2Descriptors,
                             const Gcn::ComputeProgram* bine_cs = nullptr,
                             bool bine_v2Stage = false, bool bine_v2Flat = false,
                             bool bine_v2NeedsBuffers = true,
                             const Pipeline::V2StageSummary* bine_v2Summary = nullptr,
                             bool* bine_v2DescIndexed = nullptr);
    /// Stage A: the flat user-data record of a v2 stage whose module reads it, into the ring (an
    /// earlier packet's copy when the words are unchanged). render/v2_flat_ring.cpp.
    void CollectV2FlatRecord(const Shader::Info& bine_stage, u64 bine_alignment,
                             boost::container::static_vector<RingBinding, MaxRingBindings>& bine_out);
    /// Stage A (BB_V2_VSHARP_INPLACE): a read-only, unformatted v2 V# the GPU reads where the
    /// game's memory is: a RingDirect entry (no ring copy, no readiness proof). False: the
    /// caller binds it the old way. render/v2_vsharp_inplace.cpp.
    bool CollectVsharpInPlace(u32 bine_index, VAddr bine_address, u64 bine_size, u64 bine_sharpSize,
                              bool bine_isWritten, bool bine_isFormatted,
                              boost::container::static_vector<RingBinding, MaxRingBindings>& bine_out,
                              const Shader::Info* bine_stage = nullptr,
                              const Gcn::Buffer* bine_sharp = nullptr);
    /// Stage A: decides whether the draw being packed writes the scene's camera space: the main
    /// G-buffer's extent, not screen-space (clip disabled), not its RG16F velocity pass and not
    /// the TAA replacement's UI/output target. Such a draw's viewport is shifted by the packet's
    /// jitter phase: every vertex shader's clip position is translated in screen space, including
    /// ones that build it from a per-instance MVP and never read the camera constant buffer.
    void UpdateJitterPass(const GraphicsPipeline* bine_pipeline);
    /// render/scene_jitter.cpp (BB_INF_TAA_JITTER=game): whether this stage's constants are
    /// read for the scene camera, the read of one constant binding, and the frame's end (the
    /// next jitter phase) after the display pass's packet.
    bool SceneCameraWanted(const Shader::Info& stage) const;
    void ProbeSceneCamera(const Shader::Info& stage, u32 index, bool is_written, VAddr address,
                          u64 size);
    void EndSceneJitterFrame();
    /// BB_V2_JITTER_SHADER=1: stage-B equivalents (in-order recording thread), leaving stage A
    /// free of scene/camera probing so v2 stage-A skip/memo paths apply unconditionally.
    void UpdateStageBSceneJitter(const GraphicsPipeline* bine_pipeline);
    void ProbeStageBSceneCamera(const Shader::Info& stage, u32 slot, VAddr address, u64 size,
                                const void* staged_bytes = nullptr);
    void EndStageBSceneJitterFrame();
    /// Stage A (BB_COPY_SKIP_SAME): the copy shader call being posted, handed to bb:CopyFilter.
    void PostCopyFilterJob(const Shader::Info& bine_cs, u32 bine_groups);
    /// BB_RING_DEDUP: CollectRingBindings' copy of guest bytes, reusing the ring's earlier copy
    /// of the same bytes (fewer writes over the bus; on discrete GPUs, off integrated ones).
    bool CopyRingDeduplicated(u32 bine_index, VAddr bine_address, u64 bine_size, u64 bine_alignment,
                              boost::container::static_vector<RingBinding, MaxRingBindings>& bine_out);
    /// BB_RING_MEMO: the same copy skipped while the guest range did not change since its last
    /// copy (no hashing: generations and the ring's hold say so). `probe_only`: only a hit is
    /// answered (a new copy is left to the caller's direct binding or to a real call).
    bool CopyRingMemoized(u32 bine_index, VAddr bine_address, u64 bine_size, u64 bine_alignment,
                          boost::container::static_vector<RingBinding, MaxRingBindings>& bine_out,
                          bool bine_probeOnly = false, bool bine_skipLookup = false,
                          V2RootCache* bine_rootCache = nullptr, u64* bine_snapshotAt = nullptr);
    bool RingMemoOn() const;
    void TraceRingBinding(const Shader::Info& bine_stage, u32 bine_index, VAddr bine_address, u64 bine_size,
                          bool bine_copied, bool bine_copyable, bool bine_constantsInPlace,
                          bool bine_hleCandidate);
    void PrintPipeStats();
    /// The registers of the draw being recorded: stage B's copy there, else Liverpool's.
    const Gcn::Regs& Regs() const;
    Gcn::CbDbExtent CbExtent(u32 bine_index) const;
    Gcn::CbDbExtent DbExtent() const;

    void BindBuffers(const Shader::Info& bine_stage, const PreparedStage* bine_prepared,
                     Shader::Backend::Bindings& bine_binding,
                     Shader::PushData& bine_pushData, u32& bine_writeIndex,
                     DrawBindingContext& bine_ctx);
    /// A buffer the translator adds (GDS, flattened user data, clip planes, page table, fault
    /// buffer, LDS) / a guest V#, at buffer slot `slot`: into buffer_infos.
    void BindSpecialBuffer(const Shader::BufferResource& bine_desc, const Shader::Info& bine_stage, u32 bine_slot,
                           u64 bine_alignment, DrawBindingContext& bine_ctx);
    void BindGuestBuffer(const Shader::BufferResource& bine_desc, const Gcn::Buffer& bine_vsharp,
                         const Shader::Info& bine_stage, u32 bine_slot, Shader::PushData& bine_pushData,
                         u64 bine_alignment, DrawBindingContext& bine_ctx);
    /// `on_helper`: run by the texture binding helper; out-of-date images are not refreshed.
    void NoteDisplayLut(const Shader::Info& bine_stage, u32 bine_firstImageIdx,
                        const DrawBindingContext& bine_ctx);
    void BindTextures(const Shader::Info& bine_stage, const PreparedStage* bine_prepared,
                      Shader::Backend::Bindings& bine_binding, u32& bine_writeIndex, bool& bine_barrier,
                      DrawBindingContext& bine_ctx, bool bine_onHelper = false);
    /// One v2 stage: its flattened user data as a storage buffer and the Plan descriptors at
    /// their slots (render/v2_bind_image.cpp).
    void BindV2Descriptors(const Pipeline& bine_pipeline, const Shader::Info& bine_stage, u32 bine_stageIndex,
                           std::span<const ShaderV2::DescriptorBinding> bine_descriptors,
                           Shader::Backend::Bindings& bine_binding, Shader::PushData& bine_pushData,
                           bool& bine_usesDma, u32& bine_writeIndex, const PreparedStage* bine_prepared,
                           DrawBindingContext& bine_ctx);
    bool BindResources(const Pipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    /// BB_V2_SET_SKIP: the flat user-data record of a v2 stage (a stream copy or its memo),
    /// without touching the context's descriptor arrays.
    struct V2FlatBinding {
        vk::Buffer buffer;
        u64 offset;
        u32 size;
        vk::DeviceAddress address; ///< device address of the same range (BB_V2_TABLE)
    };
    struct RingStage;
    /// `ring_stage`: this stage's ring entries, found once by BindV2Descriptors (null when stage
    /// A left none).
    [[nodiscard]] V2FlatBinding PrepareV2Flat(const Shader::Info& bine_stage, u32 bine_stageIndex,
                                              const RingStage* bine_ringStage);
    /// BB_V2_SET_SKIP: this v2 stage's binding is exactly the previous draw's (same plan,
    /// descriptor words, buffer ranges and image generations), whether or not the other stage
    /// of a mixed pair is still on the old backend.
    [[nodiscard]] bool V2StageReusable(DrawBindingContext& bine_ctx, const Pipeline& bine_pipeline,
                                       const Shader::Info& bine_stage, u32 bine_stageIndex);
    /// Re-appends that stage's descriptor infos/writes to the fresh context (the arrays are
    /// cleared per draw), refreshes the flat record and push constants, and replays the image
    /// flags/transitions and buffer accesses.
    void V2ReplayStage(DrawBindingContext& bine_ctx, const Shader::Info& bine_stage, u32 bine_stageIndex,
                       u32& bine_writeIndex, bool& bine_usesDma, bool bine_usesFlat);
    /// The record phase of the split: push constants and descriptor sets from the prepared
    /// context. Dynamic state and the vertex/index binds are recorded by BeginDraw and the emit
    /// functions from the same context; barriers stay where the draw flushed them before.
    void RecordDrawBindings(const Pipeline& bine_pipeline, DrawBindingContext& bine_ctx);
    /// BB_DRAW_SPLIT=verify: the preparation/record split self-check (see DrawBindingContext).
    /// The environment is read once (the member below); the capture and the check are cold,
    /// out-of-line functions so the disabled path is a predictable branch and no 13 KiB
    /// snapshot lives on the stack of every draw.
    static bool DrawSplitWanted();
    void CaptureDrawSplit(const DrawBindingContext& bine_ctx);
    void CheckDrawSplit(const DrawBindingContext& bine_ctx);
    /// BB_DRAW_SPLIT=verify: preparations that recorded commands (barriers, uploads, diagnostics).
    static std::atomic<u64> split_prepare_records;
    /// The layout transition of an image a shader reads (or writes, `is_storage`); true when
    /// it records a barrier.
    bool TransitSampled(VideoCore::Image& bine_image, const VideoCore::TextureCache::ImageDesc& bine_desc,
                        const VideoCore::Image::Binding& bine_binding, bool bine_isStorage);
    void ForceAnisotropy(Gcn::Sampler& bine_sharp, bool bine_isDepth,
                         const DrawBindingContext& bine_ctx) const;
    void ForceAnisotropy(Gcn::Sampler& bine_sharp, bool bine_isDepth,
                         bool bine_pipelineIsCompute) const;
    /// BB_ANISO asks for more anisotropy and the game's samplers are not kept
    /// (BbToggle::ForcedAniso): the binders skip ForceAnisotropy entirely, not just its body.
    static bool ForceAnisoWanted() noexcept;
    /// bbport: a stage's resolved textures remembered by its prepared T# hashes
    /// (TextureSetMemo): a hit only redoes the per-draw effects (binding flags, transitions).
    struct TextureSetEntry {
        VideoCore::ImageId id{}; ///< after the depth redirect; null descriptor when invalid
        vk::ImageView view;
        const void* backing = nullptr;
        VideoCore::SubresourceRange range;
        bool proxy = false; ///< sampled from the scene proxy (view: SampleProxy on each use)
        VAddr address = 0;  ///< the T#'s memory (RangeGeneration)
        u32 size = 0;
    };
    struct TextureSet {
        u64 key = 0;
        const Shader::Info* stage = nullptr;
        u64 generation = ~0ull;   ///< TextureSetGeneration when it was resolved
        u64 scene_generation = 0; ///< SceneTargets::Generation of the proxy views
        u32 count = 0;
        /// 0: `hashes` (a prepared draw's per-image hashes) is the key; 1: the key hashes the
        /// raw T#s (BB_FAST_TEXTURE_SET, no draw preparation).
        u32 kind = 0;
        static constexpr u32 MaxImages = 16; ///< larger sets are not memoized
        std::array<u64, MaxImages> hashes{};
        std::array<TextureSetEntry, MaxImages> entries{};
        /// BB_FAST_TEXTURE_SET: the stage's resolved samplers and what they were resolved from.
        static constexpr u32 MaxSamplers = 16; ///< larger sets take the normal sampler path
        std::array<vk::Sampler, MaxSamplers> samplers{};
        u64 sampler_key = 0;
        u64 sampler_epoch = 0; ///< TextureCache::SamplerEpoch of the handles (see GC)
        u32 sampler_count = 0;
    };
    void BindSamplers(const Shader::Info& bine_stage, const PreparedStage* bine_prepared,
                      Shader::Backend::Bindings& bine_binding, u32& bine_writeIndex,
                      DrawBindingContext& bine_ctx, TextureSet* bine_sink = nullptr);
    /// BB_FAST_TEXTURE_SET: emits the samplers remembered with a set (the raw S#s, the stage's
    /// LOD bias, the border base and the forced anisotropy unchanged): no ForceAnisotropy, no
    /// sampler cache lookup. False: resolve them as usual.
    bool BindSamplersFromSet(const TextureSet& bine_set, const Shader::Info& bine_stage,
                             const PreparedStage* bine_prepared,
                             Shader::Backend::Bindings& bine_binding, u32& bine_writeIndex,
                             DrawBindingContext& bine_ctx);
    /// 32768 sets, 4 ways each: the direct mapping collided on 98.8 % of the misses (a whole
    /// material's textures re-resolved). Same memory, different layout.
    static constexpr u32 TextureSetWays = 4;
    static constexpr u32 TextureSetSlots = 32768;
    static constexpr u32 TextureSetBuckets = TextureSetSlots / TextureSetWays;
    static_assert(TextureSetBuckets * TextureSetWays == TextureSetSlots);
    /// The images over the set's T#s changed when this does (RangeGeneration of each).
    u64 TextureSetGeneration(const TextureSet& bine_set) const;
    /// BB_FAST_TEXTURE_SET (default on): the set key is one hash over the raw T#s instead of a
    /// hash per image, and a hit reuses the stage's resolved samplers.
    static bool FastTextureSet();
    /// The key of the raw T#s of `stage`'s images and their resource flags.
    static u64 FastImageSetKey(const Shader::Info& bine_stage, const Gcn::Image* bine_sharps);
    /// The key of a stage's raw S#s and the draw's sampler state.
    static u64 SamplerSetKey(const Shader::Info& bine_stage, const Gcn::Sampler* bine_sharps,
                             float bine_lodBias, VAddr bine_borderBase, bool bine_forceAniso);
    /// Returns true when the stage's images were bound from the memo.
    bool BindTexturesFromSet(const Shader::Info& bine_stage, const u64* bine_imageHashes,
                             const Gcn::Image* bine_sharps, u32 bine_firstImageIdx,
                             bool& bine_barrier, TextureSet*& bine_slot,
                             DrawBindingContext& bine_ctx);
    /// The prepared sharps of `stage` in the current prepared draw, if they fit it.
    const PreparedStage* FindPreparedStage(const Shader::Info& bine_stage,
                                          const DrawBindingContext& bine_ctx) const;
    /// Whether the helper may bind textures for this pipeline at all (fixed descriptor layout,
    /// no storage writes that invalidate cached images).
    bool HelperEligible(const Pipeline* bine_pipeline) const;
    /// Whether every texture of `stage` takes the memoized path without refreshing, creating or
    /// redirecting anything that records commands or touches the buffer cache.
    bool TexturesBindableOnHelper(const Shader::Info& bine_stage, const PreparedStage* bine_prepared);
    /// The context a texture helper task fills: the helper must write the same context that
    /// BindResources prepared (worker slot), not the recording thread's draw_bindings.
    struct TextureTaskJob {
        Rasterizer* self;
        DrawBindingContext* ctx;
    };
    static void RunTextureTask(void* bine_context);
    static void JoinBindHelper(void* bine_rasterizer);

    /// Display pass: counts the frame (BbStats::gpu_frames) and, with BB_BUFFER_STATS, the lag.
    void NoteFrameStart();
    /// Refreshes `frame_fast_flags_` and, under `BB_SPAN_ADMIT_FRAME_START=1`, publishes the
    /// upcoming frame's live jitter phase in `PublishGameVkDrawEnv` so opening scene spans are not
    /// rejected by `env.frame != BbStats::gpu_frames`.
    void OnFrameStart(bool after_display_pass = false);
    void RefreshFrameFastFlags(u32 env_epoch) noexcept;
    void RefreshFrameFastFlags() noexcept {
        RefreshFrameFastFlags(bb_env_cache_epoch());
    }
    [[nodiscard]] u32 FrameFastFlags() const noexcept {
        const u32 cur_ep = bb_env_cache_epoch();
        if (__atomic_load_n(&frame_fast_flags_epoch_, __ATOMIC_ACQUIRE) != cur_ep) [[unlikely]] {
            const_cast<Rasterizer*>(this)->RefreshFrameFastFlags(cur_ep);
        }
        return __atomic_load_n(&frame_fast_flags_, __ATOMIC_ACQUIRE);
    }
    [[nodiscard]] bool FastV2MotionWanted() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastV2MotionWanted) != 0u)
                                               : V2MotionWanted();
    }
    [[nodiscard]] bool FastUpscalerEnabled() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastUpscalerEnabled) != 0u)
                                               : (upscaler != nullptr && upscaler->Enabled());
    }
    [[nodiscard]] bool FastUpscalerRasterScaling() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastUpscalerRasterScaling) != 0u)
                                               : (upscaler != nullptr && upscaler->RasterScaling());
    }
    [[nodiscard]] bool FastUpscalerAccumulating() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastUpscalerAccumulating) != 0u)
                                               : (upscaler != nullptr && upscaler->Accumulating());
    }
    [[nodiscard]] bool FastUpscalerInUiPhase() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastUpscalerInUiPhase) != 0u)
                                               : (upscaler != nullptr && upscaler->InUiPhase());
    }
    [[nodiscard]] bool FastUpscalerIsScaled() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastUpscalerIsScaled) != 0u)
                                               : (upscaler != nullptr && upscaler->IsScaled());
    }
    [[nodiscard]] bool FastInfTaaEnabled() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastInfTaaEnabled) != 0u)
                                               : (inf_taa_fsr != nullptr && inf_taa_fsr->Enabled());
    }
    [[nodiscard]] bool FastInfTaaActive() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u ? ((f & kRasterFastInfTaaActive) != 0u)
                                               : (inf_taa_fsr != nullptr && inf_taa_fsr->Active());
    }
    [[nodiscard]] bool FastInfTaaSceneJitterEnabled() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u
                   ? ((f & kRasterFastInfTaaSceneJitter) != 0u)
                   : (inf_taa_fsr != nullptr && inf_taa_fsr->SceneJitterEnabled());
    }
    [[nodiscard]] bool FastFrameCaptureActive() const noexcept;
    [[nodiscard]] bool FastDrawCensusEnabled() const noexcept;
    [[nodiscard]] bool FastCameraMotionEnabled() const noexcept {
        const u32 f = FrameFastFlags();
        return (f & kRasterFastSwitchOn) != 0u
                   ? ((f & kRasterFastCameraMotionEnabled) != 0u)
                   : (camera_motion != nullptr && camera_motion->Enabled());
    }
    /// BB_GPU_PROFILE: a timestamp where a render pass starts (vk_gpu_profiler.h).
    void MarkPass(const GraphicsPipeline* bine_pipeline, const RenderState& bine_state,
                  const DrawBindingContext& bine_ctx);
    void BindVertexBuffers(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx,
                           const PreparedDraw* bine_prepared = nullptr);
    void BindIndexBuffer(u32 bine_indexOffset, DrawBindingContext& bine_ctx);
    /// bbport: BindVertexBuffers/BindIndexBuffer in two halves: obtaining the buffers
    /// (vertex_binds, index_bind) and recording the binds.
    void ResolveVertexBuffers(const GraphicsPipeline* bine_pipeline, const PreparedDraw* bine_prepared,
                              DrawBindingContext& bine_ctx);
    void EmitVertexBuffers(const DrawBindingContext& bine_ctx);
    void ResolveIndexBuffer(u32 bine_indexOffset, DrawBindingContext& bine_ctx);
    void EmitIndexBuffer(const DrawBindingContext& bine_ctx);

    void ResetBindings(bool bine_isCompute, DrawBindingContext& bine_ctx);
    /// bbport BB_VK_GAME_SECONDARIES: a draw of a refused capture made bindings that no command
    /// uses (the whole pass is replayed inline and binds them again). Drop the images' binding
    /// states and the context's lists; the runtime accesses and the pass-mt slices are left alone
    /// because the replay performs them itself.
    void DiscardAbortedDrawBindings(DrawBindingContext& bine_ctx);
    /// bbport BB_DRAW_WATCH=1 (diagnostics): a draw whose viewport, targets or textures differ from
    /// what the same shaders and target had before, for one frame.
    void WatchDraw(const GraphicsPipeline* bine_pipeline, const RenderState& bine_state,
                   const DrawBindingContext& bine_ctx);

    bool IsComputeMetaClear(const Pipeline* bine_pipeline);
    bool IsComputeImageCopy(const Pipeline* bine_pipeline, bool bine_dryRun = false);
    bool IsComputeImageClear(const Pipeline* bine_pipeline);

private:
    friend class VideoCore::BufferCache;
    friend class PassRunner;

    /// BB_GAME_VK_DIRECT_BATCH: one recorded secondary of the pending same-pass run, with the
    /// prep-arena chunks its draws read (dispatched once for the whole run).
    struct PendingGameVkSpan {
        vk::CommandBuffer secondary_cmdbuf{};
        GameVkDirect::WorkerCommandStream* primary_stream = nullptr;
        GameVkDirect::GameThreadCtx* owner = nullptr;
        std::vector<GameVkDirect::SlotChunk> slot_chunks{};
        /// BB_V2_READY_WRITE_WAIT: the Ready draws the secondary carries, logged when the flush
        /// records it (the CPU-write wait must cover the tick the span is submitted in).
        std::vector<GameVkDirect::ReadyDrawReads> ready_reads{};
        std::vector<u32> occlusion_query_slots{};
        std::vector<GameVkDirect::SpanOcclusionEventRecord> occlusion_events{};
        std::vector<GameVkDirect::SpanByteRange> exact_read_ranges{};
        V2ReadyReads::SpanDedupReadSummary span_dedup_reads{};
    };
    /// BB_GAME_VK_DIRECT_BATCH: everything a run of same-pass spans must agree on before one pass
    /// instance (one compute prep dispatch + one executeCommands call) may hold all of them. The
    /// fields are the join key; `has_clear` pins a run of one when the pass begins with a clear.
    struct PendingGameVkBatch {
        bool active = false;
        bool was_rendering_same_pass = false;
        bool has_clear = false;
        bool has_mirror_ib = false;
        bool has_mirror_vb = false;
        bool has_indirect_barrier = false;
        bool has_inline_occlusion = false;
        /// The batch executes into a pass already open for secondary contents: its prep chunks
        /// were pre-dispatched, so the flush appends executeCommands without closing the pass.
        bool in_open_pass = false;
        RenderState state{};
        /// Target ImageIds bound by this batch's pass (`ctx.bound_images` from the opening span).
        /// Re-marked `is_target = 1` around a flush-time V2Ready::PreparePass so
        /// PublishReadyResources does not transit batch.state's attachments to sampled layouts
        /// before vkCmdBeginRendering (VUID-vkCmdBeginRendering-pRenderingInfo-09588/09590/09592).
        boost::container::small_vector<VideoCore::ImageId, 10> target_images{};
        PipelineRenderingFormats formats{};
        u64 formats_hash = 0;
        u32 table_epoch = 0;
        u32 table_masks = 0;
        u64 invalidation_epoch = 0;
        /// The highest Ready registration sequence the batch's spans require. The flush must
        /// publish it (PreparePass) before the secondaries' draws read the tables; a span that
        /// is not covered may not join the run (and a run that is still not covered after the
        /// prepare is executed only with a diagnostic: the guest packets were already skipped).
        u64 max_ready_req_seq = 0;
        vk::DescriptorSet set1{};
        vk::DescriptorSet set2{};
        u32 scene_size = 0;
        /// The pass constant `motion_param` the run was recorded with; a span whose value moved
        /// must not join (BB_GAME_VK_DIRECT_MOTION_KEY).
        u32 motion_param = 0;
        std::array<float, 2> target_scale{1.0f, 1.0f};
        u64 registry_generation = 0;
        bool scene_started = false;
        u32 upscaler_redirect = 0;
        u32 inf_taa_redirect = 0;
        u32 mrt_mask = 0;
        u8 num_samples = 0;
        u32 motion_vectors = 0;
        std::array<u8, Gcn::NUM_COLOR_BUFFERS> color_samples{};
        bool depth_enable = false;
        bool depth_write_enable = false;
        bool stencil_enable = false;
        bool native_viewport = false;
        std::array<u32, GameVkDirect::kPassRangeWordCount> pass_regs{};
        u64 verified_pass_reg_gen = ~0ull;
        /// BB_V2_JITTER_SHADER: the pass's NDC jitter at the time its span was recorded, so a
        /// flush that opens the run's pass writes the value the draws were recorded with.
        std::array<float, 2> jitter_ndc{0.0f, 0.0f};
        bool jitter_scene = false;
        struct PendingOcclusionEvent {
            u32 after_span_idx = 0;
            VAddr address = 0;
            u32 pairs = 0;
        };
        std::vector<PendingGameVkSpan> spans{};
        std::vector<PendingOcclusionEvent> occlusion_events{};
        u32 total_chunks = 0;
    };
    /// Only the command processor thread mutates this run; a game thread's hook sees `active`
    /// false or returns before touching it.
    PendingGameVkBatch pending_game_vk{};
    PendingGameVkBatch spare_game_vk_batch{};
    std::vector<GameVkDirect::SlotChunk> scratch_compute_chunks_{};
    [[nodiscard]] bool IsOnGpuCommThread() const noexcept;
    struct {
        u64 reg_gen = ~0ull;
        u32 primitive_type = 0;
        u64 static_hash = 0;
        u64 dynamic_base_hash = 0;
    } pending_game_vk_hash_cache{};

    const Instance& instance;
    Scheduler& scheduler;
    Runtime& runtime;
    BbMem::PageWatch page_watch;
    VideoCore::BufferCache buffer_cache;
    VideoCore::TextureCache texture_cache;
    BbCp::CommandProcessor* liverpool = nullptr;
    Core::MemoryManager* memory = nullptr;
    boost::icl::interval_set<VAddr> mapped_ranges{};
    Common::SharedFirstMutex mapped_ranges_mutex{};
    PipelineCache pipeline_cache;
    std::unique_ptr<DrawPreparation> draw_prep;
    std::unique_ptr<CameraMotion> camera_motion; // bbport: motion vectors (docs/upscaler.md)
    std::unique_ptr<SceneTargets> scene_targets;
    bool scene_started = false;
    // Frame generation after the frame's retirement (RecordPendingFrameGeneration): the last
    // frame-end task seen in order, the frame retired early and the guest work recorded after.
    u64 frame_end_task = 0, early_retired = 0, work_after_early = 0;
    /// BB_COPY_WHERE: draws and dispatches recorded, and the count at the last copy shader call.
    std::atomic<u64> work_total{0}; ///< pass workers count too
    u64 last_copy_work = 0;
    /// BB_UI_DRAWS_PS: the direct draw's index offset and whether it is indexed (for the trace).
    /// Per thread (rasterizer.cpp): pass workers record draws at once.
    struct UiTraceDraw {
        u32 index_offset = 0;
        bool is_indexed = false;
        u32 redirect = 0; ///< BeginRenderingFull: 1 color, 2 depth redirected, 4 stencil attached
    };
    static thread_local UiTraceDraw ui_trace_draw;
    void NoteInPlaceVertexReads(const GraphicsPipeline* bine_pipeline, bool bine_isIndexed, u32 bine_indexOffset);
    /// BB_VERTEX_READ_COPY: the direct draw whose vertex buffers are being resolved (null pipeline:
    /// an indirect draw, its counts unknown), and the span of its vertex range its streams read.
    /// Per thread (rasterizer.cpp): pass workers resolve draws at once.
    struct ReadDraw {
        const GraphicsPipeline* pipeline = nullptr;
        u32 index_offset = 0;
        bool is_indexed = false;
    };
    static thread_local ReadDraw read_draw;
    /// BB_COPY_SKIP_SAME: the copy shader's filtered control list, bound as its buffer 0 by the
    /// next BindBuffers (DispatchRecord sets and clears it).
    struct CopyControlOverride {
        const VideoCore::StreamBuffer* buffer = nullptr;
        u64 offset = 0, size = 0;
    };
    /// Per thread (rasterizer.cpp): pass workers record dispatches at once.
    static thread_local CopyControlOverride copy_control;
    u64 early_frames = 0, early_unsafe = 0;
    std::unique_ptr<V2JitterShader> v2_jitter_shader;
    std::unique_ptr<ObjectMotion> object_motion;
    bool gbuffer_draw = false;
    /// BB_V2_UNIVERSAL_CAMERA: the draw's vertex program may give the scene camera through its
    /// motion plan (PrepareRenderState); its depth target and viewport signs.
    bool universal_camera_draw = false;
    VideoCore::ImageId universal_depth{};
    float universal_x_sign = 1.0f, universal_y_sign = 1.0f;
    /// What the v2 binder noted of the draw's motion plan (render/v2_motion_bind.cpp). Reset
    /// by PrepareRenderState.
    struct V2MotionSources {
        std::array<float, 16> camera{}, projection{};
        bool has_camera = false, has_projection = false, camera_sent = false;
        VAddr instance_address = 0;
        u64 instance_size = 0;
        u32 instance_stride = 0;
        bool has_instance = false;
        /// The plan's camera has no translation: the engine's instance matrices are
        /// camera-relative (render/v2_motion_bind.cpp).
        bool camera_relative = false;
    } v2_motion;
    /// `table_bytes`/`table_bytes_size`: the stage-A snapshot of a constant table (a Constants
    /// descriptor's root), read instead of the live guest memory that the constant engine has
    /// replaced by now (BB_V2_STAGEA_TABLES).
    void NoteV2Motion(const Pipeline& bine_pipeline, const Shader::Info& bine_stage,
                      const ShaderV2::DescriptorBinding& bine_resource, VAddr bine_address, u64 bine_size,
                      u32 bine_stride, bool bine_table, const u8* bine_tableBytes = nullptr,
                      u32 bine_tableBytesSize = 0);
    /// The hashes of the draw's instance world matrices into v2_instance_hashes; false when the
    /// instance buffer is not readable there.
    bool HashV2Instances(const GcnV2::Plan::MotionPlan& bine_plan, u32 bine_instances, u32 bine_firstInstance);
    /// BB_GAME_VK_DIRECT_MOTION_DYNAMIC: computes per-draw `motion_param` via ObjectMotion on
    /// the GPU thread for a span's dynamic motion draws and writes them into ReadyGpuPrepInput
    /// before prep dispatch.
    void PrepareSpanDynamicMotion(const GameVkDirect::RecordedSpan& span);
    /// BB_V2_READY_CE_RING: resolves CE snapshot BDAs on the GPU thread for a span's CE-const
    /// draws and writes their override BDA into ReadyGpuPrepInput before prep dispatch.
    void PrepareSpanCeConstants(GameVkDirect::RecordedSpan& span);
    /// Whether any reader of the plan's camera/instance matrices is on this run (temporal
    /// upscaler or BB_DEBUG_MOTION camera, object motion). False: the per-draw plan work is
    /// skipped (upscaler=none has no velocity attachment).
    [[nodiscard]] bool V2MotionWanted() const;
    void PrepareReadyResources(const Pipeline& pipeline, DrawBindingContext& ctx);
    void RecordReadyBindings(const Pipeline& pipeline, DrawBindingContext& ctx);
    /// BB_V2_READY_TSHARP_INDEX: resolves the draw's T#/S# index in the prepare phase (or takes
    /// the admission worker's block) and returns false when a matched descriptor has no mirror
    /// entry: the caller must draw the non-Ready twin, before anything is bound.
    [[nodiscard]] bool GateReadyIndex(const GraphicsPipeline& pipeline, DrawBindingContext& ctx,
                                      bool reject_scene_proxy = false);
    /// BB_V2_GPU_FLAT_PREP: fills a host-visible ReadyGpuDrawRow with the CPU-built flat args,
    /// user data and T#/S# indices; returns the row's arena base and id.
    [[nodiscard]] bool FillReadyCompactHostRow(const Pipeline& pipeline, DrawBindingContext& ctx,
                                               const Shader::AbiV2::ReadyPushData& push,
                                               u32& row_id, u64& rows_base);
    /// BB_V2_GPU_FLAT_PREP=verify: builds the CPU reference row before the compute dispatch
    /// publishes its input record, so the verify flag and the row BDA are in the record before
    /// the command buffer can execute it.
    [[nodiscard]] bool PrepareVerifyReferenceRow(const Pipeline& pipeline,
                                                 DrawBindingContext& ctx);
    std::unique_ptr<TemporalUpscaler> upscaler; // bbport: FSR (docs/upscaler.md)
    /// bbport: FSR 3 in place of inFAMOUS's own TAA resolve (BB_INF_TAA_FSR).
    std::unique_ptr<InfTaaFsr> inf_taa_fsr;
    /// bbport: FSR 1 over inFAMOUS's finished frame in the display pass (BB_INF_FSR1).
    std::unique_ptr<InfDisplayFsr1> inf_display_fsr1;
    /// Stage A: advances only when a packet carries a dynamic-state register word. Stage B skips
    /// the rebuild while the packet's epoch and the draw's other inputs are unchanged.
    DynamicStateEpoch dyn_state_epoch_tracker;
    /// The scene and camera state of the game's own TAA (render/scene_jitter_state.h).
    SceneJitterState scene_jitter;
    /// The game module that drives it (inFAMOUS: inf_taa_fsr); null: no game TAA.
    SceneJitterSource* scene_jitter_source = nullptr;
    /// Stage-B scene jitter state when BB_V2_JITTER_SHADER=1.
    struct StageBSceneJitter {
        u32 phase = 0;
        u32 scene_width = 0;
        u32 scene_height = 0;
        u32 shifted_draws = 0;
        bool scene_pass = false;
        bool scene_draw = false;
        bool camera_draw = false;
        std::array<float, 2> game_offset{};
        u32 game_frame = ~0u;
        u64 camera_stage = 0;
        u32 camera_slot = ~0u;
        std::array<float, 2> gbuffer_vp_scale{960.0f, -540.0f};
    } b_scene_jitter{};
    std::unique_ptr<Vbao> vbao; // bbport: GT-VBAO in place of the game's SSAO (docs/vbao.md)
    std::array<float, 2> draw_jitter{};         ///< viewport offset of the current draw, pixels
    /// BB_V2_JITTER_SHADER: the current draw's scene-pass sub-pixel jitter in pixels, the value
    /// its v2 vertex shader reads from the pass BDA buffer. A direct span records only whether
    /// the draw is jittered; the GPU thread writes the pass's value when it opens the pass.
    std::array<float, 2> b_pass_pixel_jitter{};
    /// BB_V2_JITTER_SHADER: the NDC value the pass-start write put into the BDA buffer (the same
    /// for every draw of the pass); published with the environment so a direct span carries it.
    std::array<float, 2> b_pass_jitter_ndc{};
    /// BB_V2_JITTER_SHADER: the NDC jitter the currently open pass's BDA buffer holds, as the
    /// last pass-start write computed it. A direct span that wants to join an open pass may only
    /// do so when this matches; a span that opens its own pass writes its value first.
    std::array<float, 2> jitter_pass_ndc{};
    bool jitter_pass_valid = false;
    bool suppress_ui_phase_for_frame_start_ = false;
    u32 frame_fast_flags_ = 0;
    u32 frame_fast_flags_epoch_ = ~0u;
    std::array<float, 2> target_scale{1.0f, 1.0f}; ///< pass drawn into the upscaler's output-size images
    struct UiRedirectEnv {
        VAddr color_addr = 0;
        VAddr depth_addr = 0;
        u32 guest_width = 0;
        u32 guest_height = 0;
        u32 output_width = 0;
        u32 output_height = 0;
        bool native_ui = false;
    };
    UiRedirectEnv ui_redirect_env{};
    void PublishGameVkDrawEnv(const DrawBindingContext& ctx) const noexcept;
    UiPlacement ui_placement;
    /// A solid fill of the UI on the edges of the game's screen reaches the output's edges.
    void UiEdgeStretch(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx);
    const bool host_markers_enabled;
    const bool guest_markers_enabled;

    struct ImageDescCacheEntry;

    /// Everything one draw's (or dispatch's) resource preparation resolves: its targets, the
    /// descriptor writes and the info arrays they point into, the buffers and images it marks as
    /// bound, the push constants and the vertex/index inputs. BindResources fills it; the record
    /// phase (RecordDrawBindings and the emit functions) only reads it. It is a member for now
    /// because the recording is still single-threaded; slice 2 gives each preparation thread its
    /// own context and commits in order.
    struct DrawBindingContext {
        using RenderTargetInfo = std::pair<VideoCore::ImageId, VideoCore::TextureCache::ImageDesc>;
        std::array<RenderTargetInfo, (Gcn::NUM_COLOR_BUFFERS)> cb_descs{};
        RenderTargetInfo db_desc{};
        /// BB_GAME_VK_DIRECT_CLEAR_KEEP: the colour targets whose clear meta BindColorAttachments
        /// consumed for the pass being begun, so a span rejected after the begin can restore it.
        std::vector<std::pair<VAddr, u32>> clear_keep{};
        /// BB_V2_READY_INDEX_ON_WORKERS: stage A's copy of the admission worker's T#/S# index
        /// block for this draw. RecordReadyBindings uses it only while its table epoch and
        /// mirror generation still match, and otherwise walks the descriptors as before.
        Vulkan::V2Ready::IndexBlock ready_index{};
        Vulkan::V2Ready::AuxIndexBlock ready_aux_index{};
        bool is_indirect = false;
        Vulkan::V2Ready::ReservedFlatRow ready_flat_row{};
        /// BB_V2_GPU_FLAT_PREP: the compact row this draw reads (a compute dispatch or a host
        /// row); disabled keeps the pushed-block path.
        Vulkan::V2Ready::GpuPrepDraw gpu_prep{};
        // Every stage of the draw appends to the same arrays until the descriptor set is
        // written, and each stage may bind up to one array's worth (Shader::NUM_*): the caps
        // cover all of them, not one stage. The v2 binder's SRT-table V#s add more buffer
        // descriptors than the old list of the same stage had, so a pair could exceed one cap.
        boost::container::static_vector<vk::DescriptorImageInfo,
                                        (Shader::NUM_IMAGES + Shader::NUM_SAMPLERS) *
                                            Shader::MaxStageTypes>
            image_infos{};
        boost::container::static_vector<vk::DescriptorBufferInfo,
                                        Shader::NUM_BUFFERS * Shader::MaxStageTypes>
            buffer_infos{};
        /// The guest constant tables a v2 module reads a V#'s stride from
        /// (Shader::AbiV2::ConstantTableBinding(stage, SGPR)): separate from the buffers so the
        /// old path's capacity is not shared with the v2 table ABI.
        boost::container::static_vector<vk::DescriptorBufferInfo,
                                        Shader::NUM_USER_DATA_REGS * Shader::MaxStageTypes>
            constant_table_infos;
        boost::container::static_vector<VideoCore::ImageId,
                                        Shader::NUM_IMAGES * Shader::MaxStageTypes>
            bound_images{};
        struct BoundBuffer final {
            const VideoCore::Buffer* buffer = nullptr;
            u64 offset;
            u32 size;
            bool is_written;
            VAddr guest = 0; ///< the game's address it binds (0: not the game's memory)
        };
        boost::container::static_vector<BoundBuffer, Shader::NUM_BUFFERS * Shader::MaxStageTypes>
            bound_buffers;
        u32 set_write_index{};
        Pipeline::DescriptorWrites set_writes;
        Shader::PushData push_data;
        /// BB_SHADER_V2 mod injection: this draw's second push block (empty otherwise).
        Shader::AbiV2::ModPushData mod_push;
        /// BB_V2_BINDLESS: this draw's set-1 indices (packed in the second push block).
        Shader::AbiV2::BindlessPushData bindless_push;
        /// BB_V2_BINDLESS: an image bind took a new set-1 element (a new view or another
        /// layout of one): the draw is not counted as layout-stable in the frame stats.
        bool bindless_descriptor_written{};
        /// BB_V2_TABLE: this draw's V# entries by stage half + dense plan buffer index; a
        /// missing entry is {0, 0}, which the shader's bounds check answers as zero.
        std::array<u64, Shader::AbiV2::TableEntries> table_address{};
        std::array<u32, Shader::AbiV2::TableEntries> table_size{};
        /// BB_V2_MATERIAL_MEMO (render/v2_material_memo.h): this context's per-stage bundle
        /// caches. Shared by the drawing context and its draw-split snapshot (the entries are
        /// validated memos, not per-draw state); a stage's cache is allocated on its first
        /// eligible bind.
        std::array<std::shared_ptr<V2MaterialBundleCache>, Shader::MaxStageTypes>
            material_bundles{};
        /// False when a V# of a table draw could not be resolved: the draw still names its row
        /// (the shader reads zero) but the frame stats do not count it as fully table-driven.
        bool table_complete{};
        /// BB_V2_TABLE: this draw's row (the push constant names it; with BB_V2_TABLE_DRAW_ID it
        /// is the base row of the draw's multi-draw series).
        u32 table_row = ~0u;
        // bbport: bindings point at their description instead of copying it (a hot spot): into
        // image_desc_cache for memoized lookups (pinned for the current BindTextures call), else
        // into image_desc_storage.
        using ImageBindingInfo =
            std::pair<VideoCore::ImageId, const VideoCore::TextureCache::ImageDesc*>;
        boost::container::static_vector<ImageBindingInfo, Shader::NUM_IMAGES> image_bindings;
        struct VertexBinds {
            using Size = vk::DeviceSize;
            VertexInputs<vk::VertexInputAttributeDescription2EXT> attributes;
            VertexInputs<vk::VertexInputBindingDescription2EXT> bindings;
            VertexInputs<vk::Buffer> host_buffers;
            VertexInputs<Size> host_offsets;
            VertexInputs<Size> host_sizes;
            VertexInputs<Size> host_strides;
            u32 num_buffers = 0;
        } vertex_binds;
        struct IndexBind {
            vk::Buffer handle;
            u64 offset;
            vk::IndexType type;
        } index_bind{};
        u64 emit_index_offset = ~0ull; ///< rebased bindIndexBuffer offset (~0ull: index_bind.offset)
        /// BB_DRAW_CENSUS: the guest ranges of the draw's vertex streams (hash) and its index address.
        u64 census_guest_vertices = 0;
        VAddr census_guest_index = 0;
        /// The direct draw whose vertex/index buffers BindResources may resolve early.
        struct DrawInputs {
            const GraphicsPipeline* pipeline;
            const PreparedDraw* prepared;
            u32 index_offset;
            bool is_indexed;
            bool pending;
            bool resolved;
        } draw_inputs{};
        struct TextureTask {
            struct Stage {
                const Shader::Info* info;
                const PreparedStage* prepared;
                Shader::Backend::Bindings binding;
                u32 write_index;
            };
            std::array<Stage, Shader::MaxStageTypes> stages;
            u32 count = 0;
            u32 completed = 0; ///< stages the helper bound; the rest are bound after the join
            bool barrier = false;
        } texture_task;
        /// The memoized cache entry of each image binding (FindImage memo taken), else null.
        boost::container::static_vector<ImageDescCacheEntry*, Shader::NUM_IMAGES>
            image_binding_entries;
        const PreparedDraw* bind_prepared = nullptr; ///< whose pipeline this Draw uses
        float sampler_lod_bias = 0.0f;   ///< bbport: extra bias of this draw's samplers
        bool pipeline_is_compute = false; ///< the bound pipeline of BindResources
        bool compute_hle_checked = false; ///< DispatchRecord already checked compute HLE
        bool attachment_feedback_loop{};
        bool needs_barrier{};
        /// Drop the descriptor sets and infos of the previous draw (BindResources).
        void ClearDescriptorWrites() {
            set_write_index = 0;
            set_writes.clear();
            buffer_infos.clear();
            constant_table_infos.clear();
            image_infos.clear();
        }
        /// A digest of the prepared descriptors and push constants (BB_DRAW_SPLIT=verify).
        [[nodiscard]] u64 Digest() const;
        /// The descriptor writes point into the info arrays, and the sizes agree.
        [[nodiscard]] bool Validate() const;
    };

    // bbport: texture descriptions depend only on the T# and three resource flags; building
    // them (mip layout sizes) for every binding of every draw was a hot spot.
    /// What a lookup and a memoized binding read comes first (two cache lines); the two image
    /// descriptions (448 bytes each) after it are read only when the memo misses. Interleaved,
    /// the 4096 entries (4 MiB, the Steam Deck's whole L3) cost a cache miss a field.
    struct alignas(64) ImageDescCacheEntry {
        std::array<u64, 4> sharp{};
        u32 flags = ~0u;
        // Memoized FindImage for bindings without mip overrides (TextureBindingMemo).
        VideoCore::ImageId found_id{};
        u64 found_generation = ~0ULL;
        u64 pinned = 0; ///< bind_epoch of the BindTextures call referencing found_desc
        u64 last_use = 0;
        // Memoized FindView for found_id (after the depth redirect): valid while the entry's
        // FindImage memo holds and the image keeps this backing (TextureViewMemo).
        VideoCore::TextureCache::ViewMemo view_memo;
        VideoCore::TextureCache::ImageDesc found_desc;
        VideoCore::TextureCache::ImageDesc desc;
    };
    /// Entries replacing pinned cache slots during one BindTextures call. A deque keeps the
    /// entries' addresses stable while it grows: image_binding_entries holds their pointers and
    /// a draw may pin more distinct T#s than the cache's two ways hold (a v2 module with many
    /// images used to fill the fixed vector and throw).
    // bbport: render/depth target lookups memoized by their raw register bytes while image
    // registrations are unchanged (the descriptions depend only on those registers).
    struct TargetMemo {
        std::array<u8, 256> key{};
        u32 key_size = 0;
        u64 generation = ~0ULL;
        VideoCore::ImageId image_id{};
        VideoCore::TextureCache::ImageDesc desc;
    };
    std::array<TargetMemo, 64> target_memo{};
    // bbport: consecutive draws mostly keep their targets; the slot's description (cb_descs,
    // db_desc) is then still the right one and is neither looked up nor copied.
    struct LastTarget {
        std::array<u8, 256> key{};
        u32 key_size = 0;
        u64 generation = ~0ULL;
        VideoCore::ImageId image_id{};
    };
    template <typename... Parts>
    VideoCore::ImageId FindTargetMemoized(VideoCore::TextureCache::ImageDesc& bine_desc,
                                          LastTarget& bine_last, auto&& bine_makeDesc,
                                          const Parts&... bine_parts);
    /// `hash` is ImageDescHash(sharp, res), computed by a draw-preparation worker or here.
    ImageDescCacheEntry& CachedImageDescEntry(const Gcn::Image& bine_sharp,
                                              const Shader::ImageResource& bine_res, u64 bine_hash);
    ImageDescCacheEntry& CachedImageDescEntry(const Gcn::Image& bine_sharp,
                                              const Shader::ImageResource& bine_res) {
        return CachedImageDescEntry(bine_sharp, bine_res, ImageDescHash(bine_sharp, bine_res));
    }
    const VideoCore::TextureCache::ImageDesc& CachedImageDesc(const Gcn::Image& bine_sharp,
                                                              const Shader::ImageResource& bine_res) {
        return CachedImageDescEntry(bine_sharp, bine_res).desc;
    }

    /// BB_DRAW_SPLIT=verify, latched once: the prepare/record split is checked.
    const bool draw_split_verify = DrawSplitWanted();
    /// The context captured before the record phase (written only with draw_split_verify).
    DrawBindingContext split_prepared;

    static bool BindHelperWanted();
    BindHelper bind_helper{BindHelperWanted()};
    /// Draws whose textures the helper bound completely, partly or not at all (BB_FRAME_STATS).
    u64 helper_full = 0, helper_partial = 0, helper_serial = 0;
    std::atomic<bool> fault_process_pending{false}; ///< set by pass workers too

    // bbport: two-stage draw pipeline (stage B state; the thread is the last member so it
    // stops first).
    static inline thread_local const Gcn::Regs* stage_regs = nullptr;
    /// The post thread's draw extents (CbExtent/DbExtent there; stage B reads its worker's).
    static inline thread_local const std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS>*
        post_cb_extent = nullptr;
    static inline thread_local const Gcn::CbDbExtent* post_db_extent = nullptr;
    static inline thread_local const Gcn::ComputeProgram* stage_cs = nullptr;
    bool pipe_synced = false;
    /// Stage A: small read-only guest buffers copied into the constant ring for a packet.
    struct RingBinding {
        u32 index;  ///< buffer resource of the stage
        u32 size;
        u64 offset; ///< in the ring; RingPending / RingNotCopied with resolve workers
        VAddr address;
        u32 ring;   ///< 0: stage A's constant_ring, 1 + n: resolve worker n's
        u32 always_note; ///< resolve workers: note the read even when copied (HLE compute)
        u64 shadow = 0;  ///< BB_SUBM_CONSTS=shadow: the id of the sample of the copied bytes
        /// BB_GNM_DIRECT_CONSTS: the binding reads the game's memory itself (no ring copy):
        /// stage A resolved the chunk and the offset, stage B only writes the descriptor.
        const VideoCore::Buffer* direct = nullptr;
        u64 direct_offset = 0;
    };
    static constexpr u64 RingPending = ~0ull;    ///< stage A left the copy to a resolve worker
    static constexpr u64 RingNotCopied = ~1ull;  ///< the worker left it to stage B (ObtainBuffer)
    static constexpr u64 RingDirect = ~3ull;     ///< BB_GNM_DIRECT_CONSTS: bound where it is
    /// BB_SUBM_CONSTS=1: stage A found the buffer small and read-only and noted the read, copying
    /// nothing; stage B binds the game's memory (BufferCache::in_place_direct).
    static constexpr u64 RingInPlaceDirect = ~2ull;
    /// BB_V2_STAGEA_TABLES: a v2 SRT root table that only the CPU reads (an image/sampler
    /// descriptor table; no GPU-side table descriptor or constant buffer names the root). Stage A
    /// copies it into the packet's ordinary-memory root blob and skips the constant-ring copy: a
    /// ring entry would allocate WRITE_COMBINED space, copy and flush bytes only stage B reads
    /// from the blob. Distinct from RingDirect (a buffer bound where it is); any value at or
    /// above RingSpecialMin keeps the GPU-side ring decoders from using it as an offset.
    static constexpr u64 RingCpuOnlyRoot = ~4ull;
    /// Smallest sentinel value among [RingCpuOnlyRoot..RingPending] (~4ull..~0ull in unsigned
    /// 64-bit arithmetic). All valid constant-ring offsets are < Capacity << RingSpecialMin.
    static constexpr u64 RingSpecialMin = RingCpuOnlyRoot;
    static_assert(RingSpecialMin <= RingDirect && RingSpecialMin <= RingInPlaceDirect &&
                  RingSpecialMin <= RingNotCopied && RingSpecialMin <= RingPending);
    /// BB_CE_LAZY_ROOTS: a v2 SRT root table that only reads through the constant ring on the GPU
    /// while no constant-engine dump has been seen. A RingBinding in the root range with this
    /// address holds the ring copy (the GPU-side table descriptor binds it) but no bytes in the
    /// packet's ordinary-memory blob: the CPU-side descriptor resolution reads the live guest
    /// table instead (a dump over it waits for this packet, WaitForPendingReads).
    static constexpr VAddr RingRootRingOnly = ~VAddr{0};
    /// BB_STAGE_MEMO (render/stage_memo.h): one CollectRingBindings call's lookup, replay or
    /// capture of the stage's bindings and pending-read notes.
    class StageMemoRun;
    /// While a StageMemoRun captures (stage A): the pending reads noted, and whether a GPU write
    /// was noted (a stage that notes one is not replayed).
    static inline thread_local std::vector<std::pair<VAddr, u64>>* tls_read_notes = nullptr;
    static inline thread_local bool tls_gpu_write_noted = false;
    /// The flat user-data record of a v2 stage: stage A copies it into the ring, stage B binds
    /// it without a stream copy. Not a buffer resource of the stage.
    static constexpr u32 FlatRingIndex = ~0u;
    /// BB_V2_STAGEA_TABLES: a v2 SRT root table (BB_SHADER_V2's table_mask descriptors) copied
    /// into the constant ring on stage A, indexed by `V2RootRingBase + root`. The range 0xC0..0xCF
    /// is disjoint from buffer indices (< NUM_BUFFERS), FlatRingIndex (~0u) and the resolve
    /// markers. Its `address` field holds the byte offset into the packet's root blob (ordinary
    /// memory), where stage B reads the CPU-side table words without touching the ring.
    static constexpr u32 V2RootRingBase = 0xC0;
    /// Stage 2 (resolve workers): checks and copies the constants stage A left pending in a packet.
    static void ResolvePacket(void* bine_context, u8* bine_packet, u32 bine_size, u64 bine_number, u32 bine_worker);
    std::vector<std::unique_ptr<ConstantRing>> worker_rings; ///< one per resolve worker
    [[nodiscard]] vk::Buffer RingHandle(u32 bine_ring) const {
        return bine_ring == 0 ? constant_ring->Handle() : worker_rings[bine_ring - 1]->Handle();
    }
    /// BB_V2_TABLE: the ring's device address for a table entry.
    [[nodiscard]] vk::DeviceAddress RingAddress(u32 bine_ring) const {
        return bine_ring == 0 ? constant_ring->Address() : worker_rings[bine_ring - 1]->Address();
    }
    /// Stage A: the newest draw pipe packet that reads guest memory, hashed per granule: 256 bytes
    /// for bindings up to 4 KiB, 16 KiB up to 256 KiB, 1 MiB above (a note costs a few granules,
    /// a lookup checks all three). A collision only makes a write wait longer.
    struct PendingReads {
        // Granules by the size noted: big buffers (12 MiB ones read by every draw in another game)
        // cost a few slots, not one per MiB.
        static constexpr u64 Shifts[4] = {8, 14, 20, 23};
        static constexpr u64 Limits[3] = {4_KB, 256_KB, 4_MB};
        static constexpr u32 Bits = 14;
        // Atomic: resolve workers note reads and look up writes while stage A notes them.
        std::array<std::vector<std::atomic<u64>>, 4> tables{
            std::vector<std::atomic<u64>>(1u << Bits), std::vector<std::atomic<u64>>(1u << Bits),
            std::vector<std::atomic<u64>>(1u << Bits), std::vector<std::atomic<u64>>(1u << Bits)};
        static u64 Slot(u64 bine_granule, u32 bine_level) {
            return ((bine_granule * 4 + bine_level) * 0x9E3779B97F4A7C15ull) >> (64 - Bits);
        }
        /// Ranges past Limits[2] (another game's vertex buffers span whole heaps, the same few every
        /// draw): one entry each while they repeat; one pushed out goes into the tables first.
        /// Written by stage A only.
        struct Big {
            std::atomic<VAddr> begin{0}, end{0};
            std::atomic<u64> packet{0};
        };
        std::array<Big, 16> big{};
        std::array<std::atomic<u64>, 4> level_newest{}; ///< the newest packet noted per level
        /// Per 2 MiB (hashed): the newest packet noted over it at any level. A lookup walks the
        /// fine levels only in the 2 MiB pieces it names that are newer than `done` (a 1 MiB range
        /// was 4096 granules of level 0 on every lookup: 18 % of the Deck's command thread).
        static constexpr u64 SummaryShift = 21;
        std::vector<std::atomic<u64>> summary = std::vector<std::atomic<u64>>(1u << Bits);
        u32 big_next = 0;
        /// The same read bound by several stages of one draw (same packet) is raised once.
        /// With one writer these live in the object: a general-dynamic TLS lookup took four GOT
        /// loads a note on the PC (the draw thread's hottest samples in inFAMOUS's bridge).
        VAddr last_address = ~VAddr{0};
        u64 last_size = 0, last_packet = ~u64{0};
        /// BB_PENDING_DEDUP: a few recent notes of the single writer. A constant buffer bound by
        /// several stages of one draw, or by consecutive draws of a packet, is raised once: the
        /// last-only memo above misses it when another binding sits between the notes. Raising the
        /// same packet again is idempotent, so a hit only skips stores.
        static constexpr u32 NoteMemoSlots = 64;
        struct NoteMemo {
            VAddr address = ~VAddr{0};
            u64 size = 0;
            u64 packet = ~u64{0};
        };
        std::array<NoteMemo, NoteMemoSlots> note_memo{};
        void Note(VAddr bine_address, u64 bine_size, u64 bine_packet) {
            static const bool bine_noteDedup = !bb_env_off("BB_PENDING_DEDUP");
            if (bine_noteDedup && single_writer) {
                auto& bine_memo = note_memo[((bine_address >> 8) ^ (bine_size * 0x9E3779B97F4A7C15ull)) &
                                       (NoteMemoSlots - 1)];
                if (bine_memo.address == bine_address && bine_memo.size == bine_size && bine_memo.packet == bine_packet) {
                    return;
                }
                bine_memo = {bine_address, bine_size, bine_packet};
            } else if (single_writer) {
                if (bine_address == last_address && bine_size == last_size && bine_packet == last_packet) {
                    return;
                }
                last_address = bine_address;
                last_size = bine_size;
                last_packet = bine_packet;
            } else {
                // Keyed by the table too: the rasterizer has several (pending reads, GPU reads,
                // queued writes) and the same range may be noted in two of them in a row.
                static thread_local const PendingReads* bine_lastTable = nullptr;
                static thread_local VAddr bine_lastThreadAddress = ~VAddr{0};
                static thread_local u64 bine_lastThreadSize = 0, bine_lastThreadPacket = ~u64{0};
                if (bine_lastTable == this && bine_address == bine_lastThreadAddress &&
                    bine_size == bine_lastThreadSize && bine_packet == bine_lastThreadPacket) {
                    return;
                }
                bine_lastTable = this;
                bine_lastThreadAddress = bine_address;
                bine_lastThreadSize = bine_size;
                bine_lastThreadPacket = bine_packet;
            }
            if (bine_size > Limits[2]) {
                for (auto& bine_b : big) {
                    if (bine_b.begin.load(std::memory_order_relaxed) == bine_address &&
                        bine_b.end.load(std::memory_order_relaxed) == bine_address + bine_size) {
                        bine_b.packet.store(std::max(bine_b.packet.load(std::memory_order_relaxed), bine_packet),
                                       std::memory_order_relaxed);
                        return;
                    }
                }
                auto& bine_out = big[big_next++ % big.size()];
                if (const VAddr bine_end = bine_out.end.load(std::memory_order_relaxed); bine_end != 0) {
                    const VAddr bine_begin = bine_out.begin.load(std::memory_order_relaxed);
                    NoteTables(bine_begin, bine_end - bine_begin, bine_out.packet.load(std::memory_order_relaxed));
                }
                bine_out.packet.store(bine_packet, std::memory_order_relaxed);
                bine_out.begin.store(bine_address, std::memory_order_relaxed);
                bine_out.end.store(bine_address + bine_size, std::memory_order_release);
                return;
            }
            NoteTables(bine_address, bine_size, bine_packet);
        }
        /// One thread notes (stage A, no resolve workers): a slot is raised with a plain store, not
        /// a compare-exchange (a locked instruction per 256-byte granule: ~12 % of the PC's GPU
        /// command thread with the lookups).
        bool single_writer = false;
        void Raise(std::atomic<u64>& bine_slot, u64 bine_packet) {
            u64 bine_seen = bine_slot.load(std::memory_order_relaxed);
            if (bine_seen >= bine_packet) {
                return;
            }
            if (single_writer) {
                bine_slot.store(bine_packet, std::memory_order_relaxed);
                return;
            }
            while (bine_seen < bine_packet &&
                   !bine_slot.compare_exchange_weak(bine_seen, bine_packet, std::memory_order_relaxed)) {
            }
        }
        void NoteTables(VAddr bine_address, u64 bine_size, u64 bine_packet) {
            const u32 bine_level = bine_size <= Limits[0] ? 0 : bine_size <= Limits[1] ? 1 : bine_size <= Limits[2] ? 2 : 3;
            for (u64 bine_g = bine_address >> SummaryShift; bine_g <= (bine_address + bine_size - 1) >> SummaryShift; ++bine_g) {
                Raise(summary[Slot(bine_g, 4)], bine_packet);
            }
            auto& bine_table = tables[bine_level];
            Raise(level_newest[bine_level], bine_packet);
            for (u64 bine_g = bine_address >> Shifts[bine_level]; bine_g <= (bine_address + bine_size - 1) >> Shifts[bine_level];
                 ++bine_g) {
                Raise(bine_table[Slot(bine_g, bine_level)], bine_packet);
            }
        }
        /// `done`: packets up to it count as none (a level whose newest note is that old is not
        /// walked: a large range walked granule by granule on every level cost the Deck's
        /// recording thread 5 %).
        u64 Newest(VAddr bine_address, u64 bine_size, u64 bine_done = 0) const {
            u64 bine_newest = 0;
            for (const auto& bine_b : big) {
                if (bine_b.begin.load(std::memory_order_relaxed) < bine_address + bine_size &&
                    bine_address < bine_b.end.load(std::memory_order_acquire)) {
                    bine_newest = std::max(bine_newest, bine_b.packet.load(std::memory_order_relaxed));
                }
            }
            const u64 bine_end = bine_address + bine_size;
            static const bool bine_useSummary = !bb_env_off("BB_PENDING_SUMMARY");
            for (u64 bine_c = bine_address >> SummaryShift; bine_c <= (bine_end - 1) >> SummaryShift; ++bine_c) {
                if (bine_useSummary && summary[Slot(bine_c, 4)].load(std::memory_order_relaxed) <= bine_done) {
                    continue; // nothing newer noted over these 2 MiB
                }
                const u64 bine_lo = std::max<u64>(bine_address, bine_c << SummaryShift);
                const u64 bine_hi = std::min(bine_end, (bine_c + 1) << SummaryShift);
                for (u32 bine_level = 0; bine_level < 4; ++bine_level) {
                    if (level_newest[bine_level].load(std::memory_order_relaxed) <= bine_done) {
                        continue;
                    }
                    for (u64 bine_g = bine_lo >> Shifts[bine_level]; bine_g <= (bine_hi - 1) >> Shifts[bine_level]; ++bine_g) {
                        bine_newest = std::max(bine_newest, tables[bine_level][Slot(bine_g, bine_level)].load(
                                                      std::memory_order_relaxed));
                    }
                }
            }
            return bine_newest;
        }
    };
    PendingReads pending_reads;
    /// BB_CE_LAZY_ROOTS: a constant-engine DumpConstRam has run (cp_graphics.cpp); from then on
    /// stage A keeps the v2 SRT root snapshot instead of resolving them from live memory.
    std::atomic<bool> const_ram_used_{false};
    /// Stage B: the bindings it gave the GPU where they are (not stream copies), by the packet
    /// that bound them (BufferCache::in_place_read_hook). A dump over memory only stage B read
    /// (copied) waits for stage B, not for the GPU (the laptop: ~30 GPU waits a second, 35 % of
    /// the GPU command thread, frames of 30 and 60 ms alternating).
    PendingReads gpu_reads;
    /// Stage A: packets whose constants a resolve worker copies, by the bytes they read (a
    /// constant RAM dump over them waits for the workers first: WaitForPendingReads).
    PendingReads pending_resolve;
    /// Stage B: the scheduler tick each recent packet was recorded in (packet number & mask).
    struct PacketTick {
        std::atomic<u64> packet{0}, tick{0};
    };
    std::unique_ptr<std::array<PacketTick, 1u << 16>> packet_ticks =
        std::make_unique<std::array<PacketTick, 1u << 16>>();
    PendingReads pending_write_table; ///< the same per granule for GPU writes queued (NotePendingGpuWrite)
    /// BB_RING_MEMO (stage A): the last copy into the constant ring of each guest range. A hit
    /// reuses that ring position while the bytes cannot have changed since: the same CPU-write
    /// epoch and binding generation, the same scheduler tick, no stream write over the range and
    /// no GPU write to it. The epoch moves on every CPU-side mark (fault, invalidate, reset),
    /// but a store to an already-modified page is not seen: the memo serves ranges the guest
    /// does not rewrite from the CPU between binds (verify measures this). Reuse decides
    /// liveness.
    struct RingMemoEntry {
        VAddr address = 0;
        u64 size = 0;
        u64 epoch = 0;        ///< BbMem::cpu_change_epoch when copied
        u64 generation = 0;   ///< BufferCache::BindingGeneration when copied
        u64 tick = 0;         ///< Scheduler::CurrentTick when copied
        u64 at = 0;           ///< monotonic ring position of the copy
        u64 stream_write = 0; ///< NoteStreamWrite sequence when copied
    };
    std::unique_ptr<RingMemoEntry[]> ring_memo;
    u32 ring_memo_bits = 0;
    /// Stage A: the ring bindings of the packet being built, one vector per stage. PostDraw runs
    /// only on the command thread, so this is a member, not a thread_local: the static TLS block
    /// is carved out of the guest thread's stack (PT_TLS) and these ~19 KiB of vectors pushed it
    /// over the limit.
    std::unique_ptr<std::array<boost::container::static_vector<RingBinding, MaxRingBindings>,
                               Shader::MaxStageTypes>>
        post_draw_rings;
    /// BB_RING_MEMO_VERIFY (diagnostics): a plain-memory copy of each entry's bytes (any range the
    /// memo takes, in the first 4096 table slots), compared on a hit; a mismatch is counted and
    /// the copy is made again. 64 MiB with the default 4096 slots, allocated only with verify on.
    static constexpr u32 RingMemoShadowBytes =
        static_cast<u32>(VideoCore::BufferCache::STREAM_THRESHOLD);
    std::unique_ptr<u8[]> ring_memo_shadow;
    std::unique_ptr<u8[]> ring_memo_verify_now; ///< comparison scratch, not thread_local (16 KiB)
    u32 ring_memo_shadow_slots = 0;
    u64 ring_memo_verify_checked = 0, ring_memo_verify_bad = 0;
    static bool RingMemoVerifyOn();
    /// Stage A: the command processor's writes into guest memory in stream order (a ring; a copy
    /// older than the ring is not reused, its writes may have been pushed out).
    struct StreamWrite {
        VAddr begin = 0, end = 0;
        u64 seq = 0;
    };
    static constexpr u32 StreamWriteSlots = 256;
    std::array<StreamWrite, StreamWriteSlots> stream_writes{};
    u64 stream_write_seq = 0;
    bool StreamWroteSince(VAddr bine_address, u64 bine_size, u64 bine_seq) const;
    u64 ring_memo_hits = 0, ring_memo_misses = 0, ring_memo_stale = 0, ring_memo_ring_old = 0,
        ring_memo_full = 0, ring_memo_saved = 0;
    u32 ring_memo_printed = 0;
    /// BB_V2_STAGEA_TABLES: the ordinary-memory copy of each root snapshot, so a ring-memo hit
    /// does not walk the guest page tables again.
    V2RootCache v2_root_cache;
    /// Copies into guest memory by the command processor since the GPU last ran everything
    /// (a ring; `copies_begin`..`copies_end` bounds them all, empty when begin >= end).
    struct CopyIntoMemory {
        VAddr begin, end;
    };
    std::array<CopyIntoMemory, 64> copies_into_memory{};
    u32 num_copies_into_memory = 0;
    VAddr copies_begin = ~VAddr{0}, copies_end = 0;
    void SyncProgramWrites(VAddr bine_address, u64 bine_size);
    u64 untracked_reads_packet = 0; ///< newest packet reading guest memory it does not list
    /// BB_V2_READY_CE_RANGE: newest packet with a Ready stage, whose constant reads are resolved
    /// per range by the Ready table instead (a dump waits for the recorder to log them first).
    u64 ready_reads_packet = 0;
    /// Newest ordered task reading guest memory (RunInOrder): read on the recording thread when it
    /// runs, so a dump over it waits for the recording thread only, never for the GPU (the frame's
    /// OnSubmit task made every later dump wait for the GPU: Deck 12 % of stage A, laptop 35 %).
    u64 untracked_cpu_reads_packet = 0;
    u64 constram_waits_skipped = 0; ///< statistics: CPU writes that did not have to wait
    /// Statistics: constant RAM work that waited for the GPU (WaitForInPlaceReads on stage A, a CPU
    /// WRITE_DATA on stage B). Atomic: the two count from different threads; the report resets them.
    std::atomic<u64> constram_gpu_waits{0};
    std::atomic<u64> constram_gpu_wait_cycles{0};
    bool scene_debug_frame = false; ///< BB_SCENE_DEBUG: this frame's passes are printed
    bool PendingWriteOverlaps(VAddr bine_address, u64 bine_size);
    /// Stage B: the ring bindings of the stages of the packet being recorded, and the packet's
    /// ordinary-memory copy of the v2 SRT root tables (BB_V2_STAGEA_TABLES) for CPU-side reads.
    struct RingStage {
        const Shader::Info* info;
        const RingBinding* bindings;
        u32 count;
        const u8* roots;
        u32 root_size;
        /// BB_V2_PLAN_RING: the entries' `index` are v2 plan descriptor indices (desc_index),
        /// not the stage's legacy buffer indices, even on a stage that still has a buffer list.
        bool indexed_by_v2_desc = false;
    };
    /// bbport pass pool (docs/PASS_POOL.ru.md): the state one draw-recording thread owns, the
    /// packet it records and its own copy of the registers. Stage B uses main_worker; a pass
    /// worker sets tls_worker to its own.
    struct DrawWorker {
        u32 packet_jitter_phase = 0; ///< the BB_INF_TAA_JITTER phase of the packet being recorded
        u64 packet_dyn_state_epoch = 0; ///< the dynamic-state epoch of the packet being recorded
        u32 packet_jitter_copies = 0; ///< the packet's count of viewport-shifted scene draws
        u32 packet_jitter_scene = 0;  ///< the packet's draw is a scene draw (viewport shift)
        std::array<float, 2> packet_game_jitter{}; ///< BB_INF_TAA_JITTER=game: the packet's offset
        Gcn::Regs pipe_regs{};
        /// pipe_regs' blocks written since its last CLEAR_STATE (Gcn::ResetRegs).
        Gcn::RegTouched pipe_touched;
        std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> pipe_cb_extent{};
        Gcn::CbDbExtent pipe_db_extent{};
        u64 stage_b_packet = 0; ///< the packet this thread runs (RunDrawPacket)
        std::array<RingStage, Shader::MaxStageTypes> ring_stages{};
        std::array<std::vector<u32>, Shader::Info::MaxUdSnapshots> fallback_flat_ud{};
        u32 num_ring_stages = 0;
        /// The vertex stream V#s of the packet being recorded (empty elsewhere).
        std::span<const Gcn::Buffer> packet_vsharps;
        /// The dispatch being reset wrote its paged bindings at known ranges only (the copy
        /// shader's destination list), handed to BufferCache::ShadowGpuWrites.
        bool paged_writes_known = false;
        /// BB_VERTEX_IN_PLACE: the draw's vertex streams bound in place {base, stride, size}
        /// (ResolveVertexBuffers), for what its indices read of them (DrawRecord).
        std::vector<std::array<u64, 3>> in_place_streams;
        bool motion_draw = false;
        u64 motion_geometry{};    ///< vertex-stream identity of the current direct draw
        std::vector<u64> v2_instance_hashes;
        // Memos of the binder and the render state (a cache each: a miss is always safe).
        /// BB_FAST_PASS_TARGETS: the targets of the last draw and what identified them.
        std::unique_ptr<PassTargetFastPath::Snap> pass_target_snap;
        bool fast_pass_hit = false;
        struct ClosedPassMemoEntry {
            PassTargetFastPath::Key key{};
            u32 depth_control_raw = 0;
            bool depth_valid = false;
            bool stencil_valid = false;
            bool native_viewport = false;
            bool reduced = false;
            std::array<VideoCore::ImageId, Gcn::NUM_COLOR_BUFFERS> cb_ids{};
            std::array<u64, Gcn::NUM_COLOR_BUFFERS> cb_uids{};
            std::array<const VideoCore::Image::BackingImage*, Gcn::NUM_COLOR_BUFFERS> cb_backings{};
            std::array<VideoCore::TextureCache::ImageDesc, Gcn::NUM_COLOR_BUFFERS> cb_descs{};
            VideoCore::ImageId db_id{};
            u64 db_uid = 0;
            const VideoCore::Image::BackingImage* db_backing = nullptr;
            VideoCore::TextureCache::ImageDesc db_desc{};
            RenderState state{};
            u32 scene_size = 0;
            std::array<float, 2> target_scale{1.0f, 1.0f};
            UiPlacement ui_placement{};
            mutable ClosedPassTargetDirStamp target_dir_stamp{};
            u64 last_used = 0;
            bool valid = false;
        };
        std::unique_ptr<std::array<ClosedPassMemoEntry, 16>> closed_pass_memo;
        const ClosedPassMemoEntry* closed_pass_hit = nullptr;
        u64 closed_pass_clock = 0;
        /// Explicit invalidation epoch for ClosedPassMemo (distinct from per-pass begin_memo_epoch).
        u64 closed_pass_inval_epoch = 0;
        /// Bumped whenever the render-state memo is replaced or invalidated.
        u64 begin_memo_epoch = 0;
        /// What BeginRendering resolved on the full path (referenced until the next call).
        RenderState current_state;
        BeginMemo begin_memo;
        u64 begin_memo_hits = 0, begin_memo_misses = 0;
        std::unique_ptr<VertexLayoutMemo::Table> vertex_layout_memo;
        std::array<TextureSet, TextureSetSlots> texture_sets{};
        std::array<u8, TextureSetBuckets> texture_set_clock{};
        u64 texture_set_hits = 0, texture_set_misses = 0;
        std::array<u64, 4> texture_set_why{}; ///< misses: other key, generation, image check, new
        /// Sets resolved but not remembered: storage, bound twice and written (general layout),
        /// a render target of the pass, bindings missing.
        std::array<u64, 4> texture_set_unstored{};
        std::array<ImageDescCacheEntry, 4096> image_desc_cache{};
        u64 desc_use_counter = 0;
        std::deque<ImageDescCacheEntry> image_desc_overflow;
        boost::container::static_vector<VideoCore::TextureCache::ImageDesc, Shader::NUM_IMAGES * 2>
            image_desc_storage;
        u64 bind_epoch = 0;
        std::array<LastTarget, Gcn::NUM_COLOR_BUFFERS + 1> last_targets{}; ///< CBs, then DB
        /// BB_FAST_DRAW_STATE: the inputs UpdateDynamicState last built the command buffer state
        /// from (invalid while another path set the state).
        DynamicStateCache dyn_state_cache;
        /// The draw's binding context: target descriptions stay in it between draws of the same
        /// targets (LastTarget), so it is the drawing thread's own.
        DrawBindingContext draw_bindings;
        u64 proxy_samples = 0; ///< texture bindings that read a scene proxy (statistics)
    };
    DrawWorker main_worker;
    /// BB_PASS_POOL=stream: the segment stage B records the current pass into.
    std::unique_ptr<Scheduler::RecordStream> pool_stream;
    /// BB_PASS_POOL=worker: the pass worker and the pass it is handed packets of. Stage B keeps
    /// main_worker's registers current with every packet (it cuts the passes by them).
    std::unique_ptr<PassRunner> pass_runner;
    PassJob* open_pass = nullptr;
    /// BB_EXP_POOL_BEFORE_SCENE: this frame reached the scene colour (the upscaler follows the frame
    /// from there; the passes before it go to the pool).
    bool scene_phase = false;
    /// BB_EXP_POOL_ORDERED_LANE: the open pass is on the in-order lane; the frames the scene colour
    /// stayed the same (the upscaler makes no images then: nothing on a worker waits for the GPU).
    bool open_pass_ordered = false;
    /// T2.3 (BB_EXP_POOL_DMA_TASK): the task RoutePacket just let run without waiting for the workers.
    bool task_under_owners = false;
    VAddr steady_scene = 0;
    u32 steady_frames = 0;
    [[nodiscard]] bool OrderedLaneReady() const;
    static inline thread_local DrawWorker* tls_worker = nullptr;
    /// BB_EXP_POOL_ORDERED_LANE: this pass worker runs the frame's in-order passes.
    static inline thread_local bool tls_in_order = false;
    /// Whether this thread follows the frame in order (stage B, or the pool's in-order lane): the
    /// temporal upscaler's per-draw hooks run only there.
    [[nodiscard]] bool InOrder() noexcept {
        return tls_in_order || &W() == &main_worker;
    }
    [[nodiscard]] DrawWorker& W() noexcept {
        return tls_worker != nullptr ? *tls_worker : main_worker;
    }
    [[nodiscard]] const DrawWorker& W() const noexcept {
        return tls_worker != nullptr ? *tls_worker : main_worker;
    }
    /// The stage's ring entries, found once per bind instead of per descriptor: the v2 binder
    /// used to rescan every stage of the packet for each V# and each root.
    [[nodiscard]] const RingStage* FindRingStage(const Shader::Info& bine_stage) const {
        for (u32 bine_i = 0; bine_i < W().num_ring_stages; ++bine_i) {
            if (W().ring_stages[bine_i].info == &bine_stage) {
                return &W().ring_stages[bine_i];
            }
        }
        return nullptr;
    }
    const RingBinding* FindRingBinding(const Shader::Info& bine_stage, u32 bine_index) const {
        for (u32 bine_i = 0; bine_i < W().num_ring_stages; ++bine_i) {
            if (W().ring_stages[bine_i].info == &bine_stage) {
                for (u32 bine_j = 0; bine_j < W().ring_stages[bine_i].count; ++bine_j) {
                    if (W().ring_stages[bine_i].bindings[bine_j].index == bine_index) {
                        // Left to stage B by its resolve worker: bound as without a ring.
                        const auto& bine_binding = W().ring_stages[bine_i].bindings[bine_j];
                        if (bine_binding.direct != nullptr) {
                            return &bine_binding;
                        }
                        return bine_binding.offset >= RingSpecialMin ? nullptr : &bine_binding;
                    }
                }
                return nullptr;
            }
        }
        return nullptr;
    }
    /// The same, for the v2 binder: it rebuilds a V# from user data, so it knows the guest range
    /// the old path's buffer index would name, not that index. The copied size can differ from
    /// the V# the module reads (the ring holds at least the clamped range from the address).
    /// BB_SUBM_CONSTS=1: stage A left this buffer in place (RingInPlaceDirect).
    bool IsInPlaceDirect(const Shader::Info& bine_stage, u32 bine_index) const {
        for (u32 bine_i = 0; bine_i < W().num_ring_stages; ++bine_i) {
            if (W().ring_stages[bine_i].info == &bine_stage) {
                for (u32 bine_j = 0; bine_j < W().ring_stages[bine_i].count; ++bine_j) {
                    if (W().ring_stages[bine_i].bindings[bine_j].index == bine_index) {
                        return W().ring_stages[bine_i].bindings[bine_j].offset == RingInPlaceDirect;
                    }
                }
                return false;
            }
        }
        return false;
    }
    const RingBinding* FindRingBinding(const Shader::Info& bine_stage, VAddr bine_address,
                                       u64 bine_minSize = 0) const {
        for (u32 bine_i = 0; bine_i < W().num_ring_stages; ++bine_i) {
            if (W().ring_stages[bine_i].info != &bine_stage) {
                continue;
            }
            for (u32 bine_j = 0; bine_j < W().ring_stages[bine_i].count; ++bine_j) {
                const auto& bine_binding = W().ring_stages[bine_i].bindings[bine_j];
                // A root snapshot's address is its blob offset, not a guest address.
                if (bine_binding.index >= V2RootRingBase &&
                    bine_binding.index < V2RootRingBase + Shader::NUM_USER_DATA_REGS) {
                    continue;
                }
                if (bine_binding.address == bine_address && bine_binding.size >= bine_minSize) {
                    if (bine_binding.direct != nullptr) {
                        return &bine_binding;
                    }
                    return bine_binding.offset >= RingSpecialMin ? nullptr : &bine_binding;
                }
            }
            return nullptr;
        }
        return nullptr;
    }
    /// Stage B: the stage-A snapshot of a v2 SRT root (BB_V2_STAGEA_TABLES). `binding` is the
    /// constant-ring copy the GPU-side table descriptor binds; `data`/`size` are the packet's
    /// ordinary-memory copy the CPU-side descriptor resolution reads. Null binding: no snapshot
    /// (the old note/guest read path).
    struct V2RootView {
        const RingBinding* binding = nullptr;
        const u8* data = nullptr;
        u32 size = 0;
    };
    [[nodiscard]] V2RootView FindV2Root(const Shader::Info& bine_stage, u32 bine_root) const {
        if (bine_root >= Shader::NUM_USER_DATA_REGS) {
            return {};
        }
        for (u32 bine_i = 0; bine_i < W().num_ring_stages; ++bine_i) {
            const RingStage& ring_stage = W().ring_stages[bine_i];
            if (ring_stage.info != &bine_stage) {
                continue;
            }
            for (u32 bine_j = 0; bine_j < ring_stage.count; ++bine_j) {
                const RingBinding& binding = ring_stage.bindings[bine_j];
                if (binding.index != V2RootRingBase + bine_root) {
                    continue;
                }
                V2RootView view{&binding, nullptr, binding.size};
                if (binding.address != RingRootRingOnly && ring_stage.roots != nullptr &&
                    binding.address + binding.size <= ring_stage.root_size) {
                    view.data = ring_stage.roots + binding.address;
                }
                return view;
            }
            return {};
        }
        return {};
    }
    /// Stage B: the root snapshots of the stage being bound, as V2BindTables::Resolve wants them.
    /// Returns the count written to `bine_out` (at most NUM_USER_DATA_REGS). `ring_stage` is the
    /// stage's RingStage found once by the caller.
    u32 CollectV2StagedTables(const RingStage* bine_ringStage,
                              std::span<V2BindTables::StagedTable> bine_out) const {
        if (bine_ringStage == nullptr) {
            return 0;
        }
        // One pass over the stage's ring entries: the roots are the only entries in the
        // V2RootRingBase range, and calling FindV2Root per register scanned them sixteen times.
        u32 count = 0;
        for (u32 bine_j = 0; bine_j < bine_ringStage->count && count < bine_out.size(); ++bine_j) {
            const RingBinding& binding = bine_ringStage->bindings[bine_j];
            if (binding.index < V2RootRingBase ||
                binding.index >= V2RootRingBase + Shader::NUM_USER_DATA_REGS ||
                binding.address == RingRootRingOnly || bine_ringStage->roots == nullptr ||
                binding.address + binding.size > bine_ringStage->root_size ||
                binding.size == 0) {
                continue;
            }
            bine_out[count++] = {binding.index - V2RootRingBase,
                                 bine_ringStage->roots + binding.address, binding.size};
        }
        return count;
    }
    /// The v2 binder's storage buffer arm (render/v2_bind_buffer.cpp): a read-only V# of the plan,
    /// bound from the constant-ring copy or the BufferCache like the old path. `desc_index` is
    /// the plan descriptor being bound; `ring_by_desc` (when not null) is the stage's ring entries
    /// indexed by it, collected once for a pure-v2 stage so the bind skips the V# decode.
    void BindV2Buffer(const Pipeline& bine_pipeline, const Shader::Info& bine_stage, std::span<const u32> bine_flat,
                      const ShaderV2::DescriptorBinding& bine_resource, u32 bine_descIndex,
                      const RingBinding* const* bine_ringByDesc, u32& bine_setWriteIndex,
                      const PreparedStage* bine_prepared,
                      std::span<const V2BindTables::StagedTable> bine_staged,
                      DrawBindingContext& bine_ctx);
    /// The compute slice's V# and GDS arms (render/v2_bind_compute.cpp): a dispatch's V# may be
    /// written, so it follows the old compute path's write tracking rather than the draw binder.
    void BindV2ComputeBuffer(const Shader::Info& bine_stage, std::span<const u32> bine_flat,
                             const ShaderV2::DescriptorBinding& bine_resource, u32& bine_setWriteIndex,
                             DrawBindingContext& bine_ctx);
    void BindV2GdsBuffer(const ShaderV2::DescriptorBinding& bine_resource, u32& bine_setWriteIndex,
                         DrawBindingContext& bine_ctx);
    std::unique_ptr<ConstantRing> constant_ring;
    std::unique_ptr<class OcclusionQueries> occlusion;
    std::unique_ptr<class ButtonPrompts> prompts; ///< bbport: the key guide icons for the device in use
    std::unique_ptr<class GpuTimestamps> timestamps;
    std::unique_ptr<class IndirectGuard> indirect_guard; ///< stage B only (lazily)
    /// Submissions (prepared draws) kept alive until stage B reaches the position.
    std::deque<std::pair<u64, std::shared_ptr<const void>>> pipe_keepalive;
    std::unique_ptr<DrawPipe> draw_pipe;
    /// BB_POST_THREAD: the post thread (render/raster_post_thread.cpp). After draw_pipe, so it
    /// stops (runs its last records into the pipe) before the pipe goes.
    std::unique_ptr<PostDrawThread> post_thread;
    /// The post thread's register file: liverpool->regs as of the last draw handed to it (stage A
    /// keeps it current itself while the queue is empty).
    std::unique_ptr<Gcn::Regs> post_regs;
    bool post_regs_valid = false;

    /// Labels written once the GPU has run the work (SignalAfterGpu). Last: its thread stops before the scheduler goes.
    struct GpuSignal {
        u64 tick;
        std::function<void()> signal;
        VAddr label;
        u64 value;
    };
    void GpuSignalLoop(std::stop_token bine_token);
    /// bbport: GpuSignalLoop has waited 10 s for `tick`: prints whether the GPU or the port is stuck.
    void GpuWatchdog(u64 bine_tick);
    std::mutex gpu_signals_mutex;
    std::condition_variable_any gpu_signals_cv;
    std::deque<GpuSignal> gpu_signals;
    /// bbport: signals registered on the draw recording thread since it last handed them over
    /// (PublishSignals: at the end of each guest submission and at every flush), one lock per
    /// batch instead of per fence (~450 fences a frame).
    std::vector<GpuSignal> local_signals;
    std::mutex local_signals_mutex;
    std::atomic<u32> local_signal_count{0};
    void PublishSignals();
    /// Draw pipe position up to which the recording thread's signals are handed over: fences
    /// handed to it before are in gpu_signals (or written).
    std::atomic<u64> signals_published_upto{0};
    std::atomic<bool> signal_flush_requested{false};
    std::atomic<bool> next_flush_is_eop_latency{false};
    std::jthread gpu_signal_thread;
    /// gpu_signal_thread started (under gpu_signals_mutex): a flag, as joinable() is a system call
    /// on Windows (libc++ asks for the thread's id).
    bool gpu_signal_started = false;
    SubmitCoalescer submit_coalescer;
    void SubmitForSignalsNow();
    /// The task SubmitForSignals queues (a named function: the pass pool tells it apart).
    static void SubmitForSignalsTask(Rasterizer& self, const u8*) {
        self.SubmitForSignalsNow();
    }
    /// The task NewGuestWorkInOrder queues (BB_HOT_VERTEX_COPY, or live toggles).
    static void ClearHotCopiesTask(Rasterizer& self, const u8*);
    /// The recording thread, before each draw or dispatch: the work recorded so far goes to an idle
    /// GPU without waiting for the end of the guest submission (raster_signals.cpp).
    void FlushForIdleGpu();
    /// BB_GAME_VK_IDLE_FLUSH: the same for BB_GAME_VK_DIRECT, whose spans are recorded by the GPU
    /// command thread and never pass DrawRecord (raster_signals.cpp).
    void FlushForIdleGpuGameVk();
    /// Records GPU work of the direct decode (draws of a span, an inline fallback draw, a compute
    /// dispatch) and asks the policy whether the tick may be handed over now (raster_signals.cpp).
    void NoteGameVkIdleWork(u32 bine_units);
    u64 prelude_d1_pass_serial = 0;
    std::vector<GameVkDirect::SpanByteRange> prelude_d1_reads;
    /// Work the direct decode has recorded in the current timeline tick (a submission elsewhere
    /// resets it: see NoteGameVkIdleWork). Not the pending run: a pass change executes that run
    /// into the scheduler's stream long before the submission.
    u32 game_vk_idle_units = 0;
    /// The unit count of the next driver probe; a busy answer never clears `game_vk_idle_units`,
    /// it only moves this forward (half of BB_GAME_VK_IDLE_FLUSH_DRAWS).
    u32 game_vk_idle_next_check = 0;
    u64 game_vk_idle_units_tick = 0;
    u32 recorded_since_flush = 0;
    u64 direct_dcb_lo = 0;
    u64 direct_dcb_hi = 0;
    u64 direct_ib_lo = 0;
    u64 direct_ib_hi = 0;
    /// steady_clock nanoseconds of the last submission (written by both pipeline stages).
    std::atomic<s64> last_flush_ns{0};
    /// BB_STREAM_SUBMIT: work recorded since the last submission, and the gate that paces the
    /// mid-decode checks (see stream_submit.h). Padded apart: the stores come from draw recording.
    alignas(64) std::atomic<bool> stream_dirty{false};
    std::atomic<bool> primary_direct_target_dir_allowed{true};
    GameVkDirect::PrimaryFixupPool primary_fixup_pool;
    GameVkDirect::PrimaryStreamWave5HookState primary_stream_hook_state{};
};

} // namespace Vulkan

#endif // BINE_WAVE7B3_STANDALONE_TEST
