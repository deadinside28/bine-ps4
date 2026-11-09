// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the Rasterizer turns the command processor's draws, dispatches and DMA into
// Vulkan work: pipeline selection, resource binding, render passes and dynamic state, recorded on
// the GPU command thread or on the draw recording thread (the two-stage draw pipeline). It also
// writes the fences and labels the guest observes, in GPU order. Its parts are in
// render/raster_*.cpp (raster_internal.h).
#pragma once

#include <atomic>
#include <cstring>
#include <string>
#include "shim/bb_env.h"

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
#include "render/vk_draw_pipe.h"
#include "render/vk_draw_prep.h"
#include "upscale/vk_temporal_upscaler.h"
#include "upscale/inf_taa_fsr.h"
#include "upscale/vk_vbao.h"
#include "render/pipeline_cache.h"
#include "render/scheduler.h"
#include "render/shader_v2_real_verify.h"
#include "textures/texture_cache.h"


namespace Core {
class MemoryManager;
}

namespace Vulkan {

class GraphicsPipeline;
class Runtime;
class InfDisplayFsr1;

namespace ShaderV2 {
class Verifier;
class RealVerifier;
struct RealAttachment;
struct RealBufferRange;
} // namespace ShaderV2

/// BB_V2_INSTANCE_MOTION (default on): instanced draws find their object motion history by the
/// hash of their world matrices (render/v2_motion_bind.cpp).
bool V2InstanceMotionEnabled();

class Rasterizer {
public:
    explicit Rasterizer(const Instance& instance, Scheduler& scheduler, Runtime& runtime,
                        BbCp::CommandProcessor* liverpool);
    ~Rasterizer();

    [[nodiscard]] Runtime& GetRuntime() noexcept {
        return runtime;
    }

    [[nodiscard]] VideoCore::BufferCache& GetBufferCache() noexcept {
        return buffer_cache;
    }

    [[nodiscard]] TemporalUpscaler& GetUpscaler() noexcept {
        return *upscaler;
    }

    /// The inFAMOUS display FSR 1 path's image for `address`, if it replaced that display pass.
    bool InfDisplayOverride(VAddr address, TemporalUpscaler::Display& display);

    [[nodiscard]] VideoCore::TextureCache& GetTextureCache() noexcept {
        return texture_cache;
    }

    void Draw(bool is_indexed, u32 index_offset = 0, const PreparedDraw* prepared = nullptr);

    /// bbport: draw preparation workers (vk_draw_prep.h), fed and consumed by Liverpool.
    DrawPreparation& GetDrawPreparation() {
        return *draw_prep;
    }
    void DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 size, u32 max_count,
                      VAddr count_address, u16 vertex_sgpr_offset, u16 instance_sgpr_offset);

    void DispatchDirect();
    void DispatchIndirect(VAddr address, u32 offset, u32 size);

    void ScopeMarker(fmt::string_view fmt, fmt::format_args args, auto&& func) {
        if (host_markers_enabled) {
            ScopeMarkerBegin(fmt::vformat(fmt, args));
            func();
            ScopeMarkerEnd();
        } else {
            func();
        }
    }

    void ScopeMarkerBegin(const std::string_view& str, bool from_guest = false);
    void ScopeMarkerEnd(bool from_guest = false);
    void ScopedMarkerInsert(const std::string_view& str, bool from_guest = false);
    void ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                 bool from_guest = false);

    void FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds);
    void CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds);
    /// bbport: whether FillBuffer/CopyBuffer into guest memory at `dst` may write it on the CPU
    /// now (otherwise the GPU writes it, in stream order).
    [[nodiscard]] bool DmaMayWriteOnCpu(VAddr dst, u32 num_bytes);
    bool InvalidateMemory(VAddr addr, u64 size, bool assume_locks = false);
    /// bbport: data written into GPU memory by a path we hear of (file reads, the game's resource
    /// loaders, DMA on the CPU): invalidated, and an asset for the buffer cache.
    void NoteAssetWrite(VAddr addr, u64 size);
    /// bbport: the CPU has written [addr, addr + size): invalidated, its bytes kept over GPU data that
    /// is read back first.
    void InvalidateAfterWrite(VAddr addr, u64 size);
    /// bbport (any thread): the command processor wrote these bytes outside the command stream
    /// (labels, timestamps, occlusion results): VRAM copies of them get them too.
    void NoteLateCommandWrite(VAddr addr, const void* data, u64 size) {
        buffer_cache.NoteLateCommandWrite(addr, data, size);
    }
    /// bbport: the command processor wrote `size` bytes of `data` at addr with the CPU in decode order
    /// (WriteData, a constant RAM dump; the decoder reads them there). Where the GPU's own data there
    /// is in VRAM the bytes go into it in stream order, else the caches are invalidated (no write
    /// tracking). `recording_thread`: the draw recording thread, which owns the caches (no drain).
    void NoteCommandWrite(VAddr addr, const void* data, u64 size, bool recording_thread);
    /// bbport (stage A, BB_CONSTRAM_PIPE, default on): before the command processor writes guest
    /// memory with the CPU (a constant RAM dump), waits until the recording thread has run the
    /// queued packets that read those bytes (their buffer bindings, DMA), not all of them.
    void WaitForPendingReads(VAddr address, u64 size);
    /// Stage A, the game's memory in place: waits until the GPU has run `packet` (drawn reading in
    /// place what a CPU write is about to replace), when it has not yet.
    void WaitForInPlaceReads(u64 packet);
    /// A CPU write over guest memory the GPU may still read in place (stage B or stage A after a
    /// drain; BB_SUBM_CONSTS invariant S2): waits for the newest tick that read them.
    void WaitForInPlaceReadsOf(VAddr address, u64 size);
    /// NoteCommandWrite for a write made on stage A: handed to the recording thread in order (a copy
    /// of the bytes) instead of draining it first.
    void NoteCommandWriteInOrder(VAddr addr, const void* data, u64 size);
    /// bbport: a guest thread wrote [addr, addr + size) with a libc import (memcpy, memset, memmove)
    /// over pages the caches watch (no write tracking): what a write fault did.
    void OnCpuWrite(VAddr addr, u64 size);
    /// GPU thread, before a write the guest can observe (see Scheduler::WaitHostCopies).
    void WaitHostCopies() {
        DrainDrawPipe();
        scheduler.WaitHostCopies();
    }
    /// Before a write into [address, address + size): waits only when a host copy may still read
    /// it (Scheduler::WaitHostCopiesFor). BB_HOST_COPY_WAITS=all: always (the old behaviour).
    void WaitHostCopiesFor(VAddr address, u64 size) {
        DrainDrawPipe();
        static const bool all = [] {
            const char* env = bb_env("BB_HOST_COPY_WAITS");
            return env && std::string_view{env} == "all";
        }();
        if (all) {
            scheduler.WaitHostCopies();
        } else {
            scheduler.WaitHostCopiesFor(address, size);
        }
    }
    /// Notes the guest memory a host copy issued now reads (see Scheduler::NoteHostCopySource).
    void NoteHostCopySource(VAddr address, u64 size) {
        scheduler.NoteHostCopySource(address, size);
    }

    /// bbport: GPU command thread: waits until the draw recording thread has recorded every
    /// draw handed to it (vk_draw_pipe.h); no-op on other threads.
    /// `line`/`function`: the caller, for the statistics of where stage A waits.
    void DrainDrawPipe(u32 reason = DrawPipe::ReasonRasterizer, u32 line = __builtin_LINE(),
                       const char* function = __builtin_FUNCTION());
    /// Runs `task(rasterizer, copy of data)` in order with the draws: on the draw recording
    /// thread while the draw pipeline is in use (PipelinedTasks), else here after a drain.
    using OrderedTask = void (*)(Rasterizer& rasterizer, const u8* data);
    /// Returns true when the task was handed to the recording thread (not run yet).
    /// `reads_guest_memory`: the task may read guest memory (a CPU write on stage A over memory
    /// waits for it, WaitForPendingReads); false for fences, flips and signals.
    bool RunInOrder(OrderedTask task, const void* data, u32 size,
                    u64 toggle = BbToggle::PipelinedTasks, bool reads_guest_memory = true);
    /// Stage A: the draw pipe position after the last handed-over packet, and whether the
    /// recording thread has run everything before a position.
    [[nodiscard]] u64 DrawPipeHead() const {
        return draw_pipe ? draw_pipe->Head() : 0;
    }
    [[nodiscard]] bool DrawPipeReached(u64 position) const {
        return !draw_pipe || draw_pipe->Reached(position);
    }
    /// Stage A: no draws waiting for the recording thread.
    [[nodiscard]] bool DrawPipeIdle() const {
        return !draw_pipe || draw_pipe->Idle();
    }
    /// Stage A, end of a submission: its prepared draws stay alive until the recording thread
    /// has recorded them (instead of a drain).
    void RetireSubmission();
    /// Stage A: guest memory the recording thread will write for work handed to it (storage
    /// buffers, DMA, WriteData, fences); constants overlapping it are bound there, not copied here.
    void NotePendingGpuWrite(VAddr address, u64 size);
    /// Stage A, right after the command processor wrote [address, address + size) into guest memory
    /// in stream order (a constant RAM dump): a ring copy of those bytes from before is stale.
    void NoteStreamWrite(VAddr address, u64 size);
    /// GPU command thread: a copy into guest memory by the command processor (DMA_DATA), kept
    /// until the GPU has run it for the program checks (SyncProgramWrites).
    void NoteCopyIntoMemory(VAddr address, u64 size);
    /// Stage A: guest memory the recording thread will read for the next packet (buffer bindings).
    void NotePendingRead(VAddr address, u64 size);
    /// bbport: runs `signal` once the GPU has finished every command recorded
    /// before this call (the submission of the current tick), in call order, on a thread that
    /// waits on the work semaphore: fences the guest sees when the work is done, not when it is
    /// recorded. `label` and `value`: the fence it writes (PendingSignalValue).
    void SignalAfterGpu(std::function<void()> signal, VAddr label = 0, u64 value = 0);
    /// Whether signals wait for work not submitted yet (the GPU command thread submits it when
    /// it runs out of work, or the guest could wait for them forever).
    bool HasUnsubmittedSignals();
    /// For a stall report: the signals waiting for the GPU, the ticks and the draw pipe.
    std::string DescribeSignals();
    /// bbport (draw recording thread): `data` written into the game's memory by the
    /// GPU in stream order, like the command processor's writes; false when the range is not
    /// bound in place (the caller writes it with the CPU).
    bool WriteGuestMemory(VAddr address, const void* data, u32 size);
    /// bbport (in stream order: the recording thread): a WRITE_DATA performed by
    /// the GPU, as the command processor does, instead of a CPU store now (ahead of the GPU work
    /// recorded before it). Values of up to 8 bytes are registered for WAIT_REG_MEM until the GPU
    /// has written them. False: not in place (or BB_GPU_COMMAND_WRITES=0), the caller stores it.
    bool WriteDataOnGpu(VAddr address, const void* data, u32 size);
    /// bbport (in stream order: the recording thread): an end-of-pipe label
    /// (EVENT_WRITE_EOP/EOS) written by the GPU itself once the work recorded before it is done,
    /// as the command processor does: a buffer marker into the game's memory, where the CPU sees
    /// it. Registered for WAIT_REG_MEM like the CPU-written ones. False (the caller signals it
    /// from the CPU): not in GPU-visible guest memory, no VK_AMD_buffer_marker, BB_GPU_LABELS=0.
    bool WriteLabelOnGpu(VAddr address, u64 value, u32 num_bytes);
    /// bbport: a ZPASS_DONE event (the game's occlusion query) at `address` for `pairs` depth
    /// blocks, in stream order (vk_occlusion.h). False when it is left to the caller (the old
    /// memory model).
    bool OcclusionEvent(VAddr address, u32 pairs);
    /// Whether ZPASS_DONE events go to OcclusionEvent (the new memory model).
    static bool OcclusionTranslated();
    /// ZPASS_DONE events translated so far.
    u64 OcclusionEvents() const;
    /// bbport (in stream order): the GPU clock (PS4: 100 MHz) written as 64 bits
    /// at `address` by the GPU, at the end of the pipe or when it gets there (vk_timestamps.h).
    /// False (the caller writes it with the CPU): BB_GPU_TIMESTAMPS=0, no timestamps, the old model.
    bool WriteTimestampOnGpu(VAddr address, bool end_of_pipe);
    /// A fault on a page of occlusion counters watched for the game's first access
    /// (BB_OCCLUSION_READ_TRACE); false: not such a page.
    bool OnOcclusionPageAccess(VAddr addr, u64 rip, bool write, bool gpu_thread);
    /// A CPU access hit a page whose newest data the GPU wrote into a VRAM copy only
    /// (BB_LAYER_READ_TRAPS): copied back first. False: not such a page.
    bool OnVramDataAccess(VAddr addr, bool gpu_thread);
    /// BB_LAYER_PROBE (diagnostics): a CPU access to a probed block (BufferCache::LayerProbeHit).
    bool OnProbeAccess(VAddr addr, u64 rip, bool write, bool gpu_thread) {
        return buffer_cache.LayerProbeHit(addr, rip, write, gpu_thread);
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
    /// Stage A: the fences the recording thread ran up to `position` are in the signal queue (or
    /// written): a fence it ran but holds still (PublishSignals) is not visible there yet.
    bool SignalsPublished(u64 position) const;
    /// Stage A (BB_PIPE_SIGNALS): the recording thread hands over its signals and submits the work
    /// they wait for, in order, when it gets there (one request in flight at a time).
    void RequestSignalFlush();
    u64 CurrentTick() const {
        return scheduler.CurrentTick();
    }
    /// The newest queued value of the fence at `address` (a WaitRegMem in the same stream is met
    /// by it in stream order).
    bool PendingSignalValue(VAddr address, u64& value);
    /// The GPU command thread or the draw recording thread (fault handling runs inline there).
    bool IsGpuSideThread() const;
    /// A guest write hit a protected page.
    /// `guest_rip`: the guest instruction that wrote (0: unknown), see BufferCache::NoteCpuWrite.
    bool OnWriteFault(VAddr addr, bool assume_locks, u64 guest_rip = 0);
    bool ReadMemory(VAddr addr, u64 size, bool assume_locks = false);
    void ProcessDownloadImages();
    bool IsMapped(VAddr addr, u64 size);
    void MapMemory(VAddr addr, u64 size);
    void UnmapMemory(VAddr addr, u64 size);

    u64 Flush();
    void Finish();
    /// BB_PASS_DUMP (diagnostics): rows of chosen render targets at each display pass.
    void DumpPassImages(char tag);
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
    void OnSubmit(u64 started_stamp);

    PipelineCache& GetPipelineCache() {
        return pipeline_cache;
    }

    template <typename Func>
    void ForEachMappedRangeInRange(VAddr addr, u64 size, Func&& func) {
        const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        Common::RecursiveSharedLock lock{mapped_ranges_mutex};
        for (const auto& mapped_range : (mapped_ranges & range)) {
            func(mapped_range);
        }
    }

    std::thread::id GetGpuCommandProcessorThread();

    /// The frame-end task (CommandProcessor::SignalDecodedFrames) of guest frame `frame`, in order
    /// with the draws.
    void NoteFrameEndTask(u64 frame);

private:
    struct DrawBindingContext;
    /// After the display pass's draw: frame generation, preceded by the frame's own retirement.
    void RecordPendingFrameGeneration();
    void PrepareRenderState(const GraphicsPipeline* pipeline, DrawBindingContext& ctx);
    /// A memo hit returns the memo's state itself: the caller takes a reference (a 300-byte
    /// RenderState copy per draw was ~1 % of the draw thread in inFAMOUS's bridge).
    const RenderState& BeginRendering(const GraphicsPipeline* pipeline, DrawBindingContext& ctx);
    RenderState BeginRenderingFull(const GraphicsPipeline* pipeline, DrawBindingContext& ctx);
    /// What BeginRendering resolved on the full path (referenced until the next call).
    RenderState current_state;
    /// BB_DRAW_CENSUS=1: the bound draw's parts for render/draw_census.
    void NoteDrawCensus(const GraphicsPipeline* pipeline, const RenderState& state,
                        bool pass_begins, bool is_indexed, u32 first_vertex, u32 first_instance,
                        const DrawBindingContext& ctx);
    /// BB_V2_SERIES_CENSUS=1: the bound table draw's series key for render/v2_series.
    void NoteV2SeriesCensus(const GraphicsPipeline* pipeline, bool pass_begins,
                            const DrawBindingContext& ctx);
    /// bbport frame debugger: what a hide/isolate filter matches (the pipeline, shaders, counts,
    /// guest streams and sampled textures). Only called while a capture or a filter is on.
    u64 FrameDebugKey(const GraphicsPipeline* pipeline, const DrawBindingContext& ctx,
                      bool is_indexed, u32 index_offset, u32 num_indices, u32 num_instances,
                      u32 first_vertex, u32 first_instance) const;
    /// bbport frame picker (raster_frame_pick.cpp): replays the draw into the R32_UINT ID target
    /// right after its real draw, with the same vertex/index buffers, layout and dynamic state.
    /// Only during a capture whose pick is armed; `state` is the pass it draws into.
    void RecordPickDraw(const GraphicsPipeline* pipeline, const RenderState& state,
                        bool is_indexed, u32 num_indices, u32 num_instances, u32 first_vertex,
                        u32 first_instance, u32 pick_id);
    /// The capture just ended: copies the ID target to the host for the click readback.
    void FinishPickCapture();
    void DestroyPick();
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
    bool ReducedPass(const GraphicsPipeline* pipeline, const DrawBindingContext& ctx,
                     std::optional<SceneResolution::Size>& pass_size);
    void BindColorAttachments(RenderState& state, const GraphicsPipelineKey& key, bool reduced,
                              TargetRedirect& redirect, DrawBindingContext& ctx);
    void BindDepthAttachment(RenderState& state, bool reduced, TargetRedirect& redirect,
                            DrawBindingContext& ctx);
    /// The rectangle a draw covers (viewport 0 and scissors), clamped to width x height (frame
    /// capture notes).
    vk::Rect2D ClearDrawRect(u32 width, u32 height) const;
    void ApplyTargetRedirect(RenderState& state, const TargetRedirect& redirect,
                             const DrawBindingContext& ctx);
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
    BeginSignature MakeBeginSignature(const GraphicsPipeline* pipeline,
                                     const DrawBindingContext& ctx) const;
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
    } begin_memo;
    u64 begin_memo_hits = 0, begin_memo_misses = 0;
    void Resolve();
    void DepthStencilCopy(bool is_depth, bool is_stencil);
    void EliminateFastClear();

    void UpdateDynamicState(const GraphicsPipeline* pipeline, bool is_indexed,
                            const DrawBindingContext& ctx) const;
    void UpdateViewportScissorState() const;
    void UpdateDepthStencilState() const;
    void UpdatePrimitiveState(bool is_indexed) const;
    void UpdateRasterizationState() const;
    void UpdateColorBlendingState(const GraphicsPipeline* pipeline,
                                  const DrawBindingContext& ctx) const;

    bool FilterDraw();
    bool FilterDrawPasses() const;
    /// Parts of DrawRecord and DrawIndirectRecord: the upscaler's view of the draw, the push
    /// data scaled to the target drawn into, and the pipeline bind, dynamic state and render
    /// pass (`jitter_eligible`: not a full-screen pass).
    /// BB_SHADER_V2=verify: everything the same draw needs to be recorded again (a direct draw's
    /// counts, or an indirect draw's argument buffers).
    struct VerifyDraw {
        bool indirect = false;
        u32 num_indices = 0;
        u32 num_instances = 0;
        u32 first_vertex = 0;
        u32 first_instance = 0;
        vk::Buffer args{};
        u64 args_offset = 0;
        u32 stride = 0;
        u32 max_count = 0;
        vk::Buffer counts{};
        u64 counts_offset = 0;
        DrawIndirectParams params{};
    };
    void NoteUpscalerDraw(const GraphicsPipeline* pipeline, const DrawBindingContext& ctx);
    void ScaleToTarget(const GraphicsPipeline* pipeline, DrawBindingContext& ctx);
    void BeginDraw(const GraphicsPipeline* pipeline, const RenderState& state, bool is_indexed,
                   bool jitter_eligible, DrawBindingContext& ctx, const VerifyDraw* verify);
    /// BB_PASS_MT: closes the previous pass and makes the deferred segment cut before the draw
    /// records its vertex/index commands (those are per command buffer and would otherwise be
    /// left in the previous segment). Must be called once the draw's RenderState is known.
    void CutPendingPassBefore(const RenderState& state);
    /// BB_PASS_MT: the BbGnmConsts chunk-resolution generation current at this pass boundary.
    [[nodiscard]] u64 PassGeneration() const;
    /// ChunkEpoch::StampHolds, answered from a validated pass preflight stamp when one vouches
    /// for the range (BB_PASS_WORKERS; pass_mt.h), else in full.
    [[nodiscard]] bool PassEpochHolds(u64 stored, VAddr address, u64 size) const;
    /// BB_SHADER_V2=verify: draws `pipeline`'s draw into two scratch targets, once with the old
    /// pipeline and once with this one, and compares them after finishing the GPU.
    void VerifyV2Draw(const GraphicsPipeline* pipeline, const RenderState& state, bool is_indexed,
                      const DrawBindingContext& ctx, const VerifyDraw& draw);
    /// BB_SHADER_V2=verify2: the old pipeline of a v2 draw, selected where the selection sees the
    /// draw's registers (the GPU command thread) and remembered by the v2 pipeline pointer: the
    /// recording thread may not re-select with the right register set.
    const GraphicsPipeline* Verify2OldGraphics(const GraphicsPipeline* pipeline,
                                               const DrawIndirectParams& params, bool indirect);
    const ComputePipeline* Verify2OldCompute(const ComputePipeline* pipeline);
    /// The pass targets can be copied to and restored from host memory for this draw.
    bool Verify2CanCapture(const RenderState& state, DrawBindingContext& ctx);
    bool Verify2Attachments(const RenderState& state, DrawBindingContext& ctx,
                            std::array<ShaderV2::RealAttachment, 10>& attachments);
    /// Snapshot the pass's targets after the pass began (its clears are already stored) and
    /// reopen it without the clears; the v2 draw follows. False: nothing captured.
    bool Verify2Begin(const GraphicsPipeline* pipeline, const RenderState& state, bool is_indexed,
                      DrawBindingContext& ctx, const VerifyDraw& draw);
    /// Copy the v2 result, restore the snapshot, run the old pipeline with the same pass and draw
    /// state into the same targets, copy that result and compare. The old result stays.
    void Verify2End(const GraphicsPipeline* pipeline, const RenderState& state, bool is_indexed,
                    DrawBindingContext& ctx, const VerifyDraw& draw);
    /// The draw command a VerifyDraw names (direct counts or indirect argument buffers).
    static void RecordVerifyDraw(vk::CommandBuffer cmdbuf, const VerifyDraw& draw,
                                 bool is_indexed);
    /// BB_SHADER_V2=verify2: snapshot the buffers this dispatch writes, record the v2 dispatch,
    /// copy its result and restore the snapshot. `indirect`: the v2 dispatch's argument buffer.
    bool Verify2ComputeStart(const ComputePipeline* pipeline, DrawBindingContext& ctx, bool indirect,
                             vk::Buffer args, u64 args_offset, u32 max_count, u32 stride,
                             u32 groups,
                             std::vector<ShaderV2::RealBufferRange>& ranges);
    /// After the old dispatch: copy its result and compare. True when every written range was
    /// covered (the program may be marked verified).
    bool Verify2ComputeEnd(u64 cs_hash, const std::vector<ShaderV2::RealBufferRange>& ranges);
    /// Everything of a direct draw after the pipeline selection (GPU thread or stage B).
    void DrawRecord(const GraphicsPipeline* pipeline, const PreparedDraw* used_prepared,
                    bool is_indexed, u32 index_offset);
    /// DrawRecord's object/instance motion: the history anchor, the index range and the v2
    /// instance hashes of the draw (raster_indirect.cpp).
    void PrepareMotion(const GraphicsPipeline* pipeline, DrawBindingContext& ctx, bool is_indexed,
                       u32 index_offset);
    static bool DrawPipeWanted();
    bool UseDrawPipe() const;
    bool OnStageA() const;
    /// Arguments of an indirect draw: `args` holds `max_count` commands `stride` apart.
    struct IndirectDraw {
        VAddr args;
        VAddr count; ///< the draw count, or 0 for max_count draws
        u32 stride;
        u32 max_count;
    };
    /// Everything of an indirect draw after the pipeline selection (GPU thread or stage B).
    void DrawIndirectRecord(const GraphicsPipeline* pipeline, bool is_indexed,
                            const IndirectDraw& indirect);
    /// Everything of an indirect dispatch after the pipeline selection.
    void DispatchIndirectRecord(const ComputePipeline* pipeline, VAddr args, u32 size);
    /// Hands a draw (or, with `cs`, a dispatch) to the recording thread.
    void PostDraw(const Pipeline* pipeline, const PreparedDraw* used_prepared, bool is_indexed,
                  u32 index_offset, const Gcn::ComputeProgram* cs = nullptr,
                  const IndirectDraw* indirect = nullptr);
    /// Everything of a direct dispatch after the pipeline selection (GPU thread or stage B).
    void DispatchRecord(const ComputePipeline* pipeline);
    /// BB_SHADER_V2=verify: runs the dispatch with the old pipeline on the same inputs (the
    /// written buffers are snapshotted and put back), then with the v2 one, and compares the
    /// outputs (render/raster_v2_compute_verify.cpp). True when the dispatch is done here: the
    /// caller records nothing more. `ctx` receives the v2 bindings when it starts binding.
    bool VerifyV2Dispatch(const ComputePipeline& pipeline, DrawBindingContext& ctx);
    /// The compute registers of the dispatch being recorded.
    const Gcn::ComputeProgram& CsRegs() const;
    static void RunDrawPacket(void* rasterizer, const u8* packet, u32 size);
    struct RingBinding;
    void CollectRingBindings(const Shader::Info& stage, const PreparedDraw* prepared,
                             boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS + 1>& out,
                             const Gcn::ComputeProgram* cs = nullptr, bool v2_stage = false,
                             bool v2_flat = false);
    /// Stage A: the flat user-data record of a v2 stage whose module reads it, into the ring (an
    /// earlier packet's copy when the words are unchanged). render/v2_flat_ring.cpp.
    void CollectV2FlatRecord(const Shader::Info& stage, u64 alignment,
                             boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS + 1>& out);
    /// Stage A: decides whether the draw being packed writes the scene's camera space: the main
    /// G-buffer's extent, not screen-space (clip disabled), not its RG16F velocity pass and not
    /// the TAA replacement's UI/output target. Such a draw's viewport is shifted by the packet's
    /// jitter phase: every vertex shader's clip position is translated in screen space, including
    /// ones that build it from a per-instance MVP and never read the camera constant buffer.
    void UpdateJitterPass(const GraphicsPipeline* pipeline);
    /// Stage A (BB_COPY_SKIP_SAME): the copy shader call being posted, handed to bb:CopyFilter.
    void PostCopyFilterJob(const Shader::Info& cs, u32 groups);
    /// BB_RING_DEDUP: CollectRingBindings' copy of guest bytes, reusing the ring's earlier copy
    /// of the same bytes (fewer writes over the bus; on discrete GPUs, off integrated ones).
    bool CopyRingDeduplicated(u32 index, VAddr address, u64 size, u64 alignment,
                              boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS + 1>& out);
    /// BB_RING_MEMO: the same copy skipped while the guest range did not change since its last
    /// copy (no hashing: generations and the ring's hold say so). `probe_only`: only a hit is
    /// answered (a new copy is left to the caller's direct binding or to a real call).
    bool CopyRingMemoized(u32 index, VAddr address, u64 size, u64 alignment,
                          boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS + 1>& out,
                          bool probe_only = false);
    static bool RingMemoOn();
    void TraceRingBinding(const Shader::Info& stage, u32 index, VAddr address, u64 size,
                          bool copied, bool copyable, bool constants_in_place,
                          bool hle_candidate);
    void PrintPipeStats();
    /// The registers of the draw being recorded: stage B's copy there, else Liverpool's.
    const Gcn::Regs& Regs() const;
    Gcn::CbDbExtent CbExtent(u32 index) const;
    Gcn::CbDbExtent DbExtent() const;

    void BindBuffers(const Shader::Info& stage, const PreparedStage* prepared,
                     Shader::Backend::Bindings& binding,
                     Shader::PushData& push_data, u32& write_index,
                     DrawBindingContext& ctx);
    /// A buffer the translator adds (GDS, flattened user data, clip planes, page table, fault
    /// buffer, LDS) / a guest V#, at buffer slot `slot`: into buffer_infos.
    void BindSpecialBuffer(const Shader::BufferResource& desc, const Shader::Info& stage, u32 slot,
                           u64 alignment, DrawBindingContext& ctx);
    void BindGuestBuffer(const Shader::BufferResource& desc, const Gcn::Buffer& vsharp,
                         const Shader::Info& stage, u32 slot, Shader::PushData& push_data,
                         u64 alignment, DrawBindingContext& ctx);
    /// `on_helper`: run by the texture binding helper; out-of-date images are not refreshed.
    void NoteDisplayLut(const Shader::Info& stage, u32 first_image_idx,
                        const DrawBindingContext& ctx);
    void BindTextures(const Shader::Info& stage, const PreparedStage* prepared,
                      Shader::Backend::Bindings& binding, u32& write_index, bool& barrier,
                      DrawBindingContext& ctx, bool on_helper = false);
    /// One v2 stage: its flattened user data as a storage buffer and the Plan descriptors at
    /// their slots (render/v2_bind_image.cpp).
    void BindV2Descriptors(const Pipeline& pipeline, const Shader::Info& stage, u32 stage_index,
                           std::span<const ShaderV2::DescriptorBinding> descriptors,
                           Shader::Backend::Bindings& binding, Shader::PushData& push_data,
                           bool& uses_dma, u32& write_index, const PreparedStage* prepared,
                           DrawBindingContext& ctx);
    bool BindResources(const Pipeline* pipeline, DrawBindingContext& ctx);
    /// BB_V2_SET_SKIP: the flat user-data record of a v2 stage (a stream copy or its memo),
    /// without touching the context's descriptor arrays.
    struct V2FlatBinding {
        vk::Buffer buffer;
        u64 offset;
        u32 size;
        vk::DeviceAddress address; ///< device address of the same range (BB_V2_TABLE)
    };
    [[nodiscard]] V2FlatBinding PrepareV2Flat(const Shader::Info& stage, u32 stage_index);
    /// BB_V2_SET_SKIP: this v2 stage's binding is exactly the previous draw's (same plan,
    /// descriptor words, buffer ranges and image generations), whether or not the other stage
    /// of a mixed pair is still on the old backend.
    [[nodiscard]] bool V2StageReusable(DrawBindingContext& ctx, const Pipeline& pipeline,
                                       const Shader::Info& stage, u32 stage_index);
    /// Re-appends that stage's descriptor infos/writes to the fresh context (the arrays are
    /// cleared per draw), refreshes the flat record and push constants, and replays the image
    /// flags/transitions and buffer accesses.
    void V2ReplayStage(DrawBindingContext& ctx, const Shader::Info& stage, u32 stage_index,
                       u32& write_index, bool& uses_dma, bool uses_flat);
    /// The record phase of the split: push constants and descriptor sets from the prepared
    /// context. Dynamic state and the vertex/index binds are recorded by BeginDraw and the emit
    /// functions from the same context; barriers stay where the draw flushed them before.
    void RecordDrawBindings(const Pipeline& pipeline, DrawBindingContext& ctx);
    /// BB_DRAW_SPLIT=verify: the preparation/record split self-check (see DrawBindingContext).
    /// The environment is read once (the member below); the capture and the check are cold,
    /// out-of-line functions so the disabled path is a predictable branch and no 13 KiB
    /// snapshot lives on the stack of every draw.
    static bool DrawSplitWanted();
    void CaptureDrawSplit(const DrawBindingContext& ctx);
    void CheckDrawSplit(const DrawBindingContext& ctx);
    /// BB_DRAW_SPLIT=verify: preparations that recorded commands (barriers, uploads, diagnostics).
    static std::atomic<u64> split_prepare_records;
    /// The layout transition of an image a shader reads (or writes, `is_storage`); true when
    /// it records a barrier.
    bool TransitSampled(VideoCore::Image& image, const VideoCore::TextureCache::ImageDesc& desc,
                        const VideoCore::Image::Binding& binding, bool is_storage);
    void ForceAnisotropy(Gcn::Sampler& sharp, bool is_depth,
                         const DrawBindingContext& ctx) const;
    /// BB_ANISO asks for more anisotropy and the game's samplers are not kept
    /// (BbToggle::ForcedAniso): the binders skip ForceAnisotropy entirely, not just its body.
    static bool ForceAnisoWanted() noexcept;
    void BindSamplers(const Shader::Info& stage, const PreparedStage* prepared,
                      Shader::Backend::Bindings& binding, u32& write_index,
                      DrawBindingContext& ctx);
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
        static constexpr u32 MaxImages = 16; ///< larger sets are not memoized
        std::array<u64, MaxImages> hashes{};
        std::array<TextureSetEntry, MaxImages> entries{};
    };
    std::array<TextureSet, 32768> texture_sets{};
    u64 texture_set_hits = 0, texture_set_misses = 0;
    std::array<u64, 4> texture_set_why{}; ///< misses: other key, generation, image check, new
    /// Sets resolved but not remembered: storage, bound twice and written (general layout),
    /// a render target of the pass, bindings missing.
    std::array<u64, 4> texture_set_unstored{};
    /// The images over the set's T#s changed when this does (RangeGeneration of each).
    u64 TextureSetGeneration(const TextureSet& set) const;
    /// Returns true when the stage's images were bound from the memo.
    bool BindTexturesFromSet(const Shader::Info& stage, const u64* image_hashes,
                             u32 first_image_idx, bool& barrier, TextureSet*& slot,
                             DrawBindingContext& ctx);
    /// The prepared sharps of `stage` in the current prepared draw, if they fit it.
    const PreparedStage* FindPreparedStage(const Shader::Info& stage,
                                          const DrawBindingContext& ctx) const;
    /// Whether the helper may bind textures for this pipeline at all (fixed descriptor layout,
    /// no storage writes that invalidate cached images).
    bool HelperEligible(const Pipeline* pipeline) const;
    /// Whether every texture of `stage` takes the memoized path without refreshing, creating or
    /// redirecting anything that records commands or touches the buffer cache.
    bool TexturesBindableOnHelper(const Shader::Info& stage, const PreparedStage* prepared);
    /// The context a texture helper task fills: the helper must write the same context that
    /// BindResources prepared (worker slot), not the recording thread's draw_bindings.
    struct TextureTaskJob {
        Rasterizer* self;
        DrawBindingContext* ctx;
    };
    static void RunTextureTask(void* context);
    static void JoinBindHelper(void* rasterizer);

    /// Display pass: counts the frame (BbStats::gpu_frames) and, with BB_BUFFER_STATS, the lag.
    void NoteFrameStart();
    /// BB_GPU_PROFILE: a timestamp where a render pass starts (vk_gpu_profiler.h).
    void MarkPass(const GraphicsPipeline* pipeline, const RenderState& state,
                  const DrawBindingContext& ctx);
    void BindVertexBuffers(const GraphicsPipeline* pipeline, DrawBindingContext& ctx,
                           const PreparedDraw* prepared = nullptr);
    void BindIndexBuffer(u32 index_offset, DrawBindingContext& ctx);
    /// bbport: BindVertexBuffers/BindIndexBuffer in two halves: obtaining the buffers
    /// (vertex_binds, index_bind) and recording the binds.
    void ResolveVertexBuffers(const GraphicsPipeline* pipeline, const PreparedDraw* prepared,
                              DrawBindingContext& ctx);
    void EmitVertexBuffers(const DrawBindingContext& ctx);
    void ResolveIndexBuffer(u32 index_offset, DrawBindingContext& ctx);
    void EmitIndexBuffer(const DrawBindingContext& ctx);

    void ResetBindings(bool is_compute, DrawBindingContext& ctx);
    /// bbport: the dispatch being reset wrote its paged bindings at known ranges only (the copy
    /// shader's destination list), handed to BufferCache::ShadowGpuWrites.
    bool paged_writes_known = false;
    /// bbport BB_DRAW_WATCH=1 (diagnostics): a draw whose viewport, targets or textures differ from
    /// what the same shaders and target had before, for one frame.
    void WatchDraw(const GraphicsPipeline* pipeline, const RenderState& state,
                   const DrawBindingContext& ctx);

    bool IsComputeMetaClear(const Pipeline* pipeline);
    bool IsComputeImageCopy(const Pipeline* pipeline, bool dry_run = false);
    bool IsComputeImageClear(const Pipeline* pipeline);

private:
    friend class VideoCore::BufferCache;

    const Instance& instance;
    Scheduler& scheduler;
    Runtime& runtime;
    BbMem::PageWatch page_watch;
    VideoCore::BufferCache buffer_cache;
    VideoCore::TextureCache texture_cache;
    BbCp::CommandProcessor* liverpool;
    Core::MemoryManager* memory;
    boost::icl::interval_set<VAddr> mapped_ranges;
    Common::SharedFirstMutex mapped_ranges_mutex;
    PipelineCache pipeline_cache;
    std::unique_ptr<DrawPreparation> draw_prep;
    std::unique_ptr<CameraMotion> camera_motion; // bbport: motion vectors (docs/upscaler.md)
    std::unique_ptr<SceneTargets> scene_targets;
    bool scene_started = false;
    // Frame generation after the frame's retirement (RecordPendingFrameGeneration): the last
    // frame-end task seen in order, the frame retired early and the guest work recorded after.
    u64 frame_end_task = 0, early_retired = 0, work_after_early = 0;
    /// BB_COPY_WHERE: draws and dispatches recorded, and the count at the last copy shader call.
    u64 work_total = 0, last_copy_work = 0;
    /// BB_VERTEX_IN_PLACE: the draw's vertex streams bound in place {base, stride, size}
    /// (ResolveVertexBuffers), for what its indices read of them (DrawRecord).
    std::vector<std::array<u64, 3>> in_place_streams;
    /// BB_UI_DRAWS_PS: the direct draw's index offset and whether it is indexed (for the trace).
    struct {
        u32 index_offset = 0;
        bool is_indexed = false;
        u32 redirect = 0; ///< BeginRenderingFull: 1 color, 2 depth redirected, 4 stencil attached
    } ui_trace_draw;
    void NoteInPlaceVertexReads(const GraphicsPipeline* pipeline, bool is_indexed, u32 index_offset);
    /// BB_VERTEX_READ_COPY: the direct draw whose vertex buffers are being resolved (null pipeline:
    /// an indirect draw, its counts unknown), and the span of its vertex range its streams read.
    struct {
        const GraphicsPipeline* pipeline = nullptr;
        u32 index_offset = 0;
        bool is_indexed = false;
    } read_draw;
    /// BB_COPY_SKIP_SAME: the copy shader's filtered control list, bound as its buffer 0 by the
    /// next BindBuffers (DispatchRecord sets and clears it).
    struct CopyControlOverride {
        const VideoCore::StreamBuffer* buffer = nullptr;
        u64 offset = 0, size = 0;
    } copy_control;
    u64 early_frames = 0, early_unsafe = 0;
    std::unique_ptr<ObjectMotion> object_motion;
    bool motion_draw = false;
    u64 motion_geometry{};    ///< vertex-stream identity of the current direct draw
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
    std::vector<u64> v2_instance_hashes;
    void NoteV2Motion(const Pipeline& pipeline, const Shader::Info& stage,
                      const ShaderV2::DescriptorBinding& resource, VAddr address, u64 size,
                      u32 stride, bool table);
    /// The hashes of the draw's instance world matrices into v2_instance_hashes; false when the
    /// instance buffer is not readable there.
    bool HashV2Instances(const GcnV2::Plan::MotionPlan& plan, u32 instances, u32 first_instance);
    /// Whether any reader of the plan's camera/instance matrices is on this run (temporal
    /// upscaler or BB_DEBUG_MOTION camera, object motion). False: the per-draw plan work is
    /// skipped (upscaler=none has no velocity attachment).
    [[nodiscard]] bool V2MotionWanted() const;
    std::unique_ptr<TemporalUpscaler> upscaler; // bbport: FSR (docs/upscaler.md)
    /// bbport: FSR 3 in place of inFAMOUS's own TAA resolve (BB_INF_TAA_FSR).
    std::unique_ptr<InfTaaFsr> inf_taa_fsr;
    /// bbport: FSR 1 over inFAMOUS's finished frame in the display pass (BB_INF_FSR1).
    std::unique_ptr<InfDisplayFsr1> inf_display_fsr1;
    /// BB_INF_TAA_JITTER: the frame's camera-jitter phase. Stage A advances it after the display
    /// pass's packet (one phase per presented frame); every draw packet carries the phase it was
    /// packed with, so FSR and the scene's constant copies agree even when stage B runs later.
    u32 inf_jitter_phase = 0;
    u32 packet_jitter_phase = 0; ///< stage B: the phase of the packet being recorded
    /// Scene draws stage A viewport-shifted since the last display pass (this frame). FSR gets the
    /// offset only when this is nonzero in mode 1: without the shift the scene is not jittered.
    u32 inf_jitter_copies = 0;
    u32 packet_jitter_copies = 0; ///< stage B: the same count, from the packet
    u32 packet_jitter_scene = 0;  ///< stage B: the packet's draw is a scene draw (viewport shift)
    bool jitter_scene_draw = false; ///< stage A: this draw is the scene, its viewport is shifted
    /// BB_INF_TAA_JITTER=game: this scene draw's constants include the camera (read for its own
    /// projection jitter, not shifted).
    bool jitter_camera_draw = false;
    /// BB_INF_TAA_JITTER=game: the current frame's game offset (render pixels), and stage B's
    /// copy from the packet.
    std::array<float, 2> inf_game_jitter{};
    std::array<float, 2> packet_game_jitter{};
    u32 inf_game_jitter_frame = ~0u; ///< stage A: the frame inf_game_jitter was read for
    /// BB_INF_TAA_JITTER=game: the vertex stage and binding slot the camera constants were found
    /// at (`inf_camera_index == ~0u`: scan the scene draws again). Once learned, a frame reads
    /// exactly that binding, not every 240-byte vertex constant.
    u64 inf_camera_stage = 0;
    u32 inf_camera_index = ~0u;
    u32 inf_scene_width = 0, inf_scene_height = 0; ///< the main G-buffer's extent
    /// BB_PASS_DUMP=scene-color0,scene-depth: the last scene pass's targets, recorded on stage A.
    /// The guest allocator gives different addresses from run to run, so a fixed dump address is
    /// not the pass's image (the same address can name another view or allocation).
    std::atomic<u64> inf_scene_color0{0};
    std::atomic<u64> inf_scene_depth{0};
    std::atomic<u32> inf_scene_record_width{0};
    std::atomic<u32> inf_scene_record_height{0};
    /// The same targets as image ids: one guest address can name several views (a cleared copy
    /// and the pass's depth); the id is the image the draw bound.
    std::atomic<u32> inf_scene_color0_id{0xFFFFFFFFu};
    std::atomic<u32> inf_scene_depth_id{0xFFFFFFFFu};
    std::atomic<u64> inf_scene_color0_uid{0};
    std::atomic<u64> inf_scene_depth_uid{0};
    std::unique_ptr<Vbao> vbao; // bbport: GT-VBAO in place of the game's SSAO (docs/vbao.md)
    std::array<float, 2> draw_jitter{};         ///< viewport offset of the current draw, pixels
    std::array<float, 2> target_scale{1.0f, 1.0f}; ///< pass drawn into the upscaler's output-size images
    UiPlacement ui_placement;
    /// A solid fill of the UI on the edges of the game's screen reaches the output's edges.
    void UiEdgeStretch(const GraphicsPipeline* pipeline, DrawBindingContext& ctx);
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
        std::array<RenderTargetInfo, Gcn::NUM_COLOR_BUFFERS> cb_descs;
        std::pair<VideoCore::ImageId, VideoCore::TextureCache::ImageDesc> db_desc;
        boost::container::static_vector<vk::DescriptorImageInfo, Shader::NUM_IMAGES> image_infos;
        boost::container::static_vector<vk::DescriptorBufferInfo, Shader::NUM_BUFFERS>
            buffer_infos;
        /// The guest constant tables a v2 module reads a V#'s stride from
        /// (Shader::AbiV2::ConstantTableBinding(stage, SGPR)): separate from the buffers so the
        /// old path's capacity is not shared with the v2 table ABI.
        boost::container::static_vector<vk::DescriptorBufferInfo, Shader::NUM_USER_DATA_REGS>
            constant_table_infos;
        boost::container::static_vector<VideoCore::ImageId, Shader::NUM_IMAGES> bound_images;
        struct BoundBuffer {
            const VideoCore::Buffer* buffer;
            u64 offset;
            u32 size;
            bool is_written;
            VAddr guest = 0; ///< the game's address it binds (0: not the game's memory)
        };
        boost::container::static_vector<BoundBuffer, Shader::NUM_BUFFERS> bound_buffers;
        /// BB_SHADER_V2=verify2: the sampled image, view and layout each path actually put into
        /// its descriptor, in image_infos order (diagnostic; empty otherwise).
        struct SampledView {
            VideoCore::ImageId image_id;
            vk::ImageView view;
            vk::ImageLayout layout;
            u32 is_target;
            u32 is_bound;
            u32 force_general;
        };
        std::vector<SampledView> sampled_views;
        /// BB_SHADER_V2=verify2: the sampler each path bound for a descriptor, with the S# it was
        /// built from and whether it was created as a depth-compare sampler.
        struct SampledSampler {
            vk::Sampler sampler;
            std::array<u64, 2> sharp;
            u32 binding;
            bool depth;
        };
        std::vector<SampledSampler> sampled_samplers;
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
        /// False when a V# of a table draw could not be resolved: the draw still names its row
        /// (the shader reads zero) but the frame stats do not count it as fully table-driven.
        bool table_complete{};
        // bbport: bindings point at their description instead of copying it (a hot spot): into
        // image_desc_cache for memoized lookups (pinned for the current BindTextures call), else
        // into image_desc_storage.
        using ImageBindingInfo =
            std::pair<VideoCore::ImageId, const VideoCore::TextureCache::ImageDesc*>;
        boost::container::static_vector<ImageBindingInfo, Shader::NUM_IMAGES> image_bindings;
        struct VertexBinds {
            VertexInputs<vk::VertexInputAttributeDescription2EXT> attributes;
            VertexInputs<vk::VertexInputBindingDescription2EXT> bindings;
            VertexInputs<vk::Buffer> host_buffers;
            VertexInputs<vk::DeviceSize> host_offsets;
            VertexInputs<vk::DeviceSize> host_sizes;
            VertexInputs<vk::DeviceSize> host_strides;
            u32 num_buffers = 0;
        } vertex_binds;
        struct IndexBind {
            vk::Buffer handle;
            u64 offset;
            vk::IndexType type;
        } index_bind{};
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
        bool attachment_feedback_loop{};
        bool needs_barrier{};
        /// Drop the descriptor sets and infos of the previous draw (BindResources).
        void ClearDescriptorWrites() {
            set_write_index = 0;
            set_writes.clear();
            buffer_infos.clear();
            constant_table_infos.clear();
            image_infos.clear();
            sampled_views.clear();
            sampled_samplers.clear();
        }
        /// BB_SHADER_V2=verify2: remember a bound sampler (`sharp`: the S# it was created from).
        void NoteSampledSampler(vk::Sampler sampler, const Gcn::Sampler& sharp, u32 binding,
                                bool depth) {
            SampledSampler record{sampler, {}, binding, depth};
            std::memcpy(record.sharp.data(), &sharp, sizeof(u64) * 2);
            sampled_samplers.push_back(record);
        }
        /// BB_SHADER_V2=verify2: remember what a sampled descriptor points at (`image`: null for
        /// a null view).
        void NoteSampledView(VideoCore::ImageId image_id, vk::ImageView view,
                             vk::ImageLayout layout, const VideoCore::Image* image) {
            sampled_views.push_back(
                {image_id, view, layout, image != nullptr ? image->binding.is_target : 0u,
                 image != nullptr ? image->binding.is_bound : 0u,
                 image != nullptr ? image->binding.force_general : 0u});
        }
        /// A digest of the prepared descriptors and push constants (BB_DRAW_SPLIT=verify).
        [[nodiscard]] u64 Digest() const;
        /// The descriptor writes point into the info arrays, and the sizes agree.
        [[nodiscard]] bool Validate() const;
    };
    DrawBindingContext draw_bindings;
    /// BB_SHADER_V2=verify (shader_v2_verify.h): the scratch targets, host copies and the
    /// per-program comparison. Null unless the mode is on.
    std::unique_ptr<ShaderV2::Verifier> v2_verify;
    /// BB_SHADER_V2=verify2 (shader_v2_real_verify.h): the real-pass copies and comparisons.
    std::unique_ptr<ShaderV2::RealVerifier> v2_real_verify;
    /// The old and the v2 module pairs' bindings for a verify draw.
    DrawBindingContext verify_old_bindings;
    DrawBindingContext verify_v2_bindings;
    /// BB_SHADER_V2=verify (raster_v2_compute_verify.cpp): the host snapshot of a dispatch's
    /// written buffers, kept between verified dispatches.
    std::unique_ptr<VideoCore::Buffer> v2_compute_verify_host;
    u64 v2_compute_verify_host_size = 0;
    DrawBindingContext verify2_old_bindings; ///< verify2's replay of one draw
    bool v2_verify2_pending = false; ///< Verify2Begin snapshot the draw's targets
    std::mutex verify2_old_mutex;
    std::unordered_map<const GraphicsPipeline*, const GraphicsPipeline*> verify2_old_graphics;
    std::unordered_map<const ComputePipeline*, const ComputePipeline*> verify2_old_compute;
    bool verify2_old_failed_logged = false;
    /// The selection parameters of the indirect draw being recorded (BB_SHADER_V2=verify asks
    /// for its old pipeline after the guard moved the arguments).
    DrawIndirectParams indirect_params{};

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
    std::array<ImageDescCacheEntry, 4096> image_desc_cache{};
    u64 desc_use_counter = 0;
    /// Entries replacing pinned cache slots during one BindTextures call. A deque keeps the
    /// entries' addresses stable while it grows: image_binding_entries holds their pointers and
    /// a draw may pin more distinct T#s than the cache's two ways hold (a v2 module with many
    /// images used to fill the fixed vector and throw).
    std::deque<ImageDescCacheEntry> image_desc_overflow;
    boost::container::static_vector<VideoCore::TextureCache::ImageDesc, Shader::NUM_IMAGES * 2>
        image_desc_storage;
    u64 bind_epoch = 0;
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
    std::array<LastTarget, Gcn::NUM_COLOR_BUFFERS + 1> last_targets{}; ///< CBs, then DB
    template <typename... Parts>
    VideoCore::ImageId FindTargetMemoized(VideoCore::TextureCache::ImageDesc& desc,
                                          LastTarget& last, auto&& make_desc,
                                          const Parts&... parts);
    /// `hash` is ImageDescHash(sharp, res), computed by a draw-preparation worker or here.
    ImageDescCacheEntry& CachedImageDescEntry(const Gcn::Image& sharp,
                                              const Shader::ImageResource& res, u64 hash);
    ImageDescCacheEntry& CachedImageDescEntry(const Gcn::Image& sharp,
                                              const Shader::ImageResource& res) {
        return CachedImageDescEntry(sharp, res, ImageDescHash(sharp, res));
    }
    const VideoCore::TextureCache::ImageDesc& CachedImageDesc(const Gcn::Image& sharp,
                                                              const Shader::ImageResource& res) {
        return CachedImageDescEntry(sharp, res).desc;
    }

    /// BB_DRAW_SPLIT=verify, latched once: the prepare/record split is checked.
    const bool draw_split_verify = DrawSplitWanted();
    /// The context captured before the record phase (written only with draw_split_verify).
    DrawBindingContext split_prepared;
    /// Slice 2b: one preparation context per worker. Worker 0 is the recording thread and uses
    /// draw_bindings; each other slot is allocated on first use and reused by that worker, so
    /// preparation never aliases another thread's scratch. Preparation still runs on the
    /// recording thread, so nothing takes a slot above 0 yet; the mutex guards the lazy slots
    /// for the first calls from preparation threads.
    std::vector<std::unique_ptr<DrawBindingContext>> prepare_contexts;
    std::mutex prepare_contexts_mutex;
    static constexpr u32 MaxPrepareWorkers = 16;
    DrawBindingContext& PrepareContext(u32 worker);

    static bool BindHelperWanted();
    BindHelper bind_helper{BindHelperWanted()};
    /// Draws whose textures the helper bound completely, partly or not at all (BB_FRAME_STATS).
    u64 helper_full = 0, helper_partial = 0, helper_serial = 0;
    bool fault_process_pending{};

    // bbport: two-stage draw pipeline (stage B state; the thread is the last member so it
    // stops first).
    static inline thread_local const Gcn::Regs* stage_regs = nullptr;
    static inline thread_local const Gcn::ComputeProgram* stage_cs = nullptr;
    Gcn::Regs pipe_regs{};
    /// pipe_regs' blocks written since its last CLEAR_STATE (Gcn::ResetRegs).
    Gcn::RegTouched pipe_touched;
    bool pipe_synced = false;
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> pipe_cb_extent{};
    Gcn::CbDbExtent pipe_db_extent{};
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
    /// The flat user-data record of a v2 stage: stage A copies it into the ring, stage B binds
    /// it without a stream copy. Not a buffer resource of the stage.
    static constexpr u32 FlatRingIndex = ~0u;
    /// Stage 2 (resolve workers): checks and copies the constants stage A left pending in a packet.
    static void ResolvePacket(void* context, u8* packet, u32 size, u64 number, u32 worker);
    std::vector<std::unique_ptr<ConstantRing>> worker_rings; ///< one per resolve worker
    [[nodiscard]] vk::Buffer RingHandle(u32 ring) const {
        return ring == 0 ? constant_ring->Handle() : worker_rings[ring - 1]->Handle();
    }
    /// BB_V2_TABLE: the ring's device address for a table entry.
    [[nodiscard]] vk::DeviceAddress RingAddress(u32 ring) const {
        return ring == 0 ? constant_ring->Address() : worker_rings[ring - 1]->Address();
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
        static u64 Slot(u64 granule, u32 level) {
            return ((granule * 4 + level) * 0x9E3779B97F4A7C15ull) >> (64 - Bits);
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
        static constexpr u32 NoteMemoSlots = 16;
        struct NoteMemo {
            VAddr address = ~VAddr{0};
            u64 size = 0;
            u64 packet = ~u64{0};
        };
        std::array<NoteMemo, NoteMemoSlots> note_memo{};
        void Note(VAddr address, u64 size, u64 packet) {
            static const bool note_dedup = bb_env_on("BB_PENDING_DEDUP");
            if (note_dedup && single_writer) {
                auto& memo = note_memo[((address >> 8) ^ (size * 0x9E3779B97F4A7C15ull)) &
                                       (NoteMemoSlots - 1)];
                if (memo.address == address && memo.size == size && memo.packet == packet) {
                    return;
                }
                memo = {address, size, packet};
            } else if (single_writer) {
                if (address == last_address && size == last_size && packet == last_packet) {
                    return;
                }
                last_address = address;
                last_size = size;
                last_packet = packet;
            } else {
                // Keyed by the table too: the rasterizer has several (pending reads, GPU reads,
                // queued writes) and the same range may be noted in two of them in a row.
                static thread_local const PendingReads* last_table = nullptr;
                static thread_local VAddr last_thread_address = ~VAddr{0};
                static thread_local u64 last_thread_size = 0, last_thread_packet = ~u64{0};
                if (last_table == this && address == last_thread_address &&
                    size == last_thread_size && packet == last_thread_packet) {
                    return;
                }
                last_table = this;
                last_thread_address = address;
                last_thread_size = size;
                last_thread_packet = packet;
            }
            if (size > Limits[2]) {
                for (auto& b : big) {
                    if (b.begin.load(std::memory_order_relaxed) == address &&
                        b.end.load(std::memory_order_relaxed) == address + size) {
                        b.packet.store(std::max(b.packet.load(std::memory_order_relaxed), packet),
                                       std::memory_order_relaxed);
                        return;
                    }
                }
                auto& out = big[big_next++ % big.size()];
                if (const VAddr end = out.end.load(std::memory_order_relaxed); end != 0) {
                    const VAddr begin = out.begin.load(std::memory_order_relaxed);
                    NoteTables(begin, end - begin, out.packet.load(std::memory_order_relaxed));
                }
                out.packet.store(packet, std::memory_order_relaxed);
                out.begin.store(address, std::memory_order_relaxed);
                out.end.store(address + size, std::memory_order_release);
                return;
            }
            NoteTables(address, size, packet);
        }
        /// One thread notes (stage A, no resolve workers): a slot is raised with a plain store, not
        /// a compare-exchange (a locked instruction per 256-byte granule: ~12 % of the PC's GPU
        /// command thread with the lookups).
        bool single_writer = false;
        void Raise(std::atomic<u64>& slot, u64 packet) {
            u64 seen = slot.load(std::memory_order_relaxed);
            if (seen >= packet) {
                return;
            }
            if (single_writer) {
                slot.store(packet, std::memory_order_relaxed);
                return;
            }
            while (seen < packet &&
                   !slot.compare_exchange_weak(seen, packet, std::memory_order_relaxed)) {
            }
        }
        void NoteTables(VAddr address, u64 size, u64 packet) {
            const u32 level = size <= Limits[0] ? 0 : size <= Limits[1] ? 1 : size <= Limits[2] ? 2 : 3;
            for (u64 g = address >> SummaryShift; g <= (address + size - 1) >> SummaryShift; ++g) {
                Raise(summary[Slot(g, 4)], packet);
            }
            auto& table = tables[level];
            Raise(level_newest[level], packet);
            for (u64 g = address >> Shifts[level]; g <= (address + size - 1) >> Shifts[level];
                 ++g) {
                Raise(table[Slot(g, level)], packet);
            }
        }
        /// `done`: packets up to it count as none (a level whose newest note is that old is not
        /// walked: a large range walked granule by granule on every level cost the Deck's
        /// recording thread 5 %).
        u64 Newest(VAddr address, u64 size, u64 done = 0) const {
            u64 newest = 0;
            for (const auto& b : big) {
                if (b.begin.load(std::memory_order_relaxed) < address + size &&
                    address < b.end.load(std::memory_order_acquire)) {
                    newest = std::max(newest, b.packet.load(std::memory_order_relaxed));
                }
            }
            const u64 end = address + size;
            static const bool use_summary = !bb_env_off("BB_PENDING_SUMMARY");
            for (u64 c = address >> SummaryShift; c <= (end - 1) >> SummaryShift; ++c) {
                if (use_summary && summary[Slot(c, 4)].load(std::memory_order_relaxed) <= done) {
                    continue; // nothing newer noted over these 2 MiB
                }
                const u64 lo = std::max(address, c << SummaryShift);
                const u64 hi = std::min(end, (c + 1) << SummaryShift);
                for (u32 level = 0; level < 4; ++level) {
                    if (level_newest[level].load(std::memory_order_relaxed) <= done) {
                        continue;
                    }
                    for (u64 g = lo >> Shifts[level]; g <= (hi - 1) >> Shifts[level]; ++g) {
                        newest = std::max(newest, tables[level][Slot(g, level)].load(
                                                      std::memory_order_relaxed));
                    }
                }
            }
            return newest;
        }
    };
    PendingReads pending_reads;
    /// Stage B: the bindings it gave the GPU where they are (not stream copies), by the packet
    /// that bound them (BufferCache::in_place_read_hook). A dump over memory only stage B read
    /// (copied) waits for stage B, not for the GPU (the laptop: ~30 GPU waits a second, 35 % of
    /// the GPU command thread, frames of 30 and 60 ms alternating).
    PendingReads gpu_reads;
    u64 stage_b_packet = 0; ///< the packet stage B runs (RunDrawPacket)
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
    bool StreamWroteSince(VAddr address, u64 size, u64 seq) const;
    u64 ring_memo_hits = 0, ring_memo_misses = 0, ring_memo_stale = 0, ring_memo_ring_old = 0,
        ring_memo_full = 0, ring_memo_saved = 0;
    u32 ring_memo_printed = 0;
    /// Copies into guest memory by the command processor since the GPU last ran everything
    /// (a ring; `copies_begin`..`copies_end` bounds them all, empty when begin >= end).
    struct CopyIntoMemory {
        VAddr begin, end;
    };
    std::array<CopyIntoMemory, 64> copies_into_memory{};
    u32 num_copies_into_memory = 0;
    VAddr copies_begin = ~VAddr{0}, copies_end = 0;
    void SyncProgramWrites(VAddr address, u64 size);
    u64 untracked_reads_packet = 0; ///< newest packet reading guest memory it does not list
    /// Newest ordered task reading guest memory (RunInOrder): read on the recording thread when it
    /// runs, so a dump over it waits for the recording thread only, never for the GPU (the frame's
    /// OnSubmit task made every later dump wait for the GPU: Deck 12 % of stage A, laptop 35 %).
    u64 untracked_cpu_reads_packet = 0;
    u64 constram_waits_skipped = 0; ///< statistics: CPU writes that did not have to wait
    /// Statistics: constant RAM work that waited for the GPU (WaitForInPlaceReads on stage A, a CPU
    /// WRITE_DATA on stage B). Atomic: the two count from different threads; the report resets them.
    std::atomic<u64> constram_gpu_waits{0};
    std::atomic<u64> constram_gpu_wait_cycles{0};
    u64 proxy_samples = 0; ///< texture bindings that read a scene proxy (statistics)
    bool scene_debug_frame = false; ///< BB_SCENE_DEBUG: this frame's passes are printed
    bool PendingWriteOverlaps(VAddr address, u64 size);
    /// Stage B: the ring bindings of the stages of the packet being recorded.
    struct RingStage {
        const Shader::Info* info;
        const RingBinding* bindings;
        u32 count;
    };
    std::array<RingStage, Shader::MaxStageTypes> ring_stages{};
    u32 num_ring_stages = 0;
    /// bbport: the vertex stream V#s of the packet being recorded (stage B; empty elsewhere).
    std::span<const Gcn::Buffer> packet_vsharps;
    const RingBinding* FindRingBinding(const Shader::Info& stage, u32 index) const {
        for (u32 i = 0; i < num_ring_stages; ++i) {
            if (ring_stages[i].info == &stage) {
                for (u32 j = 0; j < ring_stages[i].count; ++j) {
                    if (ring_stages[i].bindings[j].index == index) {
                        // Left to stage B by its resolve worker: bound as without a ring.
                        const auto& binding = ring_stages[i].bindings[j];
                        if (binding.direct != nullptr) {
                            return &binding;
                        }
                        return binding.offset >= RingInPlaceDirect ? nullptr : &binding;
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
    bool IsInPlaceDirect(const Shader::Info& stage, u32 index) const {
        for (u32 i = 0; i < num_ring_stages; ++i) {
            if (ring_stages[i].info == &stage) {
                for (u32 j = 0; j < ring_stages[i].count; ++j) {
                    if (ring_stages[i].bindings[j].index == index) {
                        return ring_stages[i].bindings[j].offset == RingInPlaceDirect;
                    }
                }
                return false;
            }
        }
        return false;
    }
    const RingBinding* FindRingBinding(const Shader::Info& stage, VAddr address) const {
        for (u32 i = 0; i < num_ring_stages; ++i) {
            if (ring_stages[i].info != &stage) {
                continue;
            }
            for (u32 j = 0; j < ring_stages[i].count; ++j) {
                const auto& binding = ring_stages[i].bindings[j];
                if (binding.address == address) {
                    if (binding.direct != nullptr) {
                        return &binding;
                    }
                    return binding.offset >= RingInPlaceDirect ? nullptr : &binding;
                }
            }
            return nullptr;
        }
        return nullptr;
    }
    /// The v2 binder's storage buffer arm (render/v2_bind_buffer.cpp): a read-only V# of the plan,
    /// bound from the constant-ring copy or the BufferCache like the old path.
    void BindV2Buffer(const Pipeline& pipeline, const Shader::Info& stage, std::span<const u32> flat,
                      const ShaderV2::DescriptorBinding& resource, u32& set_write_index,
                      const PreparedStage* prepared, DrawBindingContext& ctx);
    /// The compute slice's V# and GDS arms (render/v2_bind_compute.cpp): a dispatch's V# may be
    /// written, so it follows the old compute path's write tracking rather than the draw binder.
    void BindV2ComputeBuffer(const Shader::Info& stage, std::span<const u32> flat,
                             const ShaderV2::DescriptorBinding& resource, u32& set_write_index,
                             DrawBindingContext& ctx);
    void BindV2GdsBuffer(const ShaderV2::DescriptorBinding& resource, u32& set_write_index,
                         DrawBindingContext& ctx);
    std::unique_ptr<ConstantRing> constant_ring;
    std::unique_ptr<class OcclusionQueries> occlusion;
    std::unique_ptr<class ButtonPrompts> prompts; ///< bbport: the key guide icons for the device in use
    std::unique_ptr<class GpuTimestamps> timestamps;
    std::unique_ptr<class IndirectGuard> indirect_guard; ///< stage B only (lazily)
    /// Submissions (prepared draws) kept alive until stage B reaches the position.
    std::deque<std::pair<u64, std::shared_ptr<const void>>> pipe_keepalive;
    std::unique_ptr<DrawPipe> draw_pipe;

    /// Labels written once the GPU has run the work (SignalAfterGpu). Last: its thread stops before the scheduler goes.
    struct GpuSignal {
        u64 tick;
        std::function<void()> signal;
        VAddr label;
        u64 value;
    };
    void GpuSignalLoop(std::stop_token token);
    /// bbport: GpuSignalLoop has waited 10 s for `tick`: prints whether the GPU or the port is stuck.
    void GpuWatchdog(u64 tick);
    std::mutex gpu_signals_mutex;
    std::condition_variable_any gpu_signals_cv;
    std::deque<GpuSignal> gpu_signals;
    /// bbport: signals registered on the draw recording thread since it last handed them over
    /// (PublishSignals: at the end of each guest submission and at every flush), one lock per
    /// batch instead of per fence (~450 fences a frame).
    std::vector<GpuSignal> local_signals;
    std::atomic<u32> local_signal_count{0};
    void PublishSignals();
    /// Draw pipe position up to which the recording thread's signals are handed over: fences
    /// handed to it before are in gpu_signals (or written).
    std::atomic<u64> signals_published_upto{0};
    std::atomic<bool> signal_flush_requested{false};
    std::jthread gpu_signal_thread;
    /// gpu_signal_thread started (under gpu_signals_mutex): a flag, as joinable() is a system call
    /// on Windows (libc++ asks for the thread's id).
    bool gpu_signal_started = false;
    void SubmitForSignalsNow();
    /// The recording thread, before each draw or dispatch: the work recorded so far goes to an idle
    /// GPU without waiting for the end of the guest submission (raster_signals.cpp).
    void FlushForIdleGpu();
    u32 recorded_since_flush = 0;
    /// steady_clock nanoseconds of the last submission (written by both pipeline stages).
    std::atomic<s64> last_flush_ns{0};
};

} // namespace Vulkan
