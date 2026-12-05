// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: transfers between buffers and images recorded on the draw scheduler, with the
// barriers they need. Buffer accesses since the last barrier are tracked by range (a transfer
// over a range written before, or writing one read before, flushes a barrier first); image
// layout changes are collected from the images' own state and flushed together.
#pragma once

#include <source_location>

#include <array>
#include <memory>
#include <optional>
#include <span>

#include "buffers/buffer.h"
#include "common/types.h"
#include "render/copy_shader_batch.h"
#include "textures/image.h"
#include "textures/types.h"
#include "vulkan/access_tracker.h"
#include "vulkan/staging_pool.h"

namespace VideoCore {
class ImageBlitter;
}

namespace Vulkan {

class GpuProfiler;
class Instance;
class Scheduler;
class SceneTargets;

class Runtime {
public:
    Runtime(const Instance& instance, Scheduler& scheduler);
    ~Runtime();

    Scheduler& GetScheduler() {
        return scheduler;
    }
    const Instance& GetInstance() const {
        return instance;
    }
    StagingBufferPool& GetStagingPool() {
        return staging_pool;
    }
    void TickFrame();

    /// The upscaler's scene targets: told about native accesses of the images they stand for.
    SceneTargets* scene_targets = nullptr;

    void CopyBuffer(const VideoCore::Buffer* source, const VideoCore::Buffer* target,
                    std::span<const vk::BufferCopy> regions);
    void FillBuffer(const VideoCore::Buffer* target, u64 byte_offset, u64 byte_size, u32 fill_word);
    /// Copies from the game's memory itself (a guest memory chunk's buffer, written by the CPU)
    /// into `target`: uploads without a CPU copy.
    void CopyFromGuestChunk(vk::Buffer source, const VideoCore::Buffer* target,
                            std::span<const vk::BufferCopy> regions);
    /// `bytes` written into `target` by the GPU in stream order (vkCmdUpdateBuffer pieces).
    void UpdateBuffer(const VideoCore::Buffer* target, u64 byte_offset, std::span<const u8> bytes);

    /// Queues `image`'s transition for an access (true if a barrier was added).
    bool Transit(VideoCore::Image* target, vk::ImageLayout new_layout,
                 vk::PipelineStageFlags2 dst_stage_mask, vk::AccessFlags2 dst_access_mask,
                 std::optional<VideoCore::SubresourceRange> sub_range = {},
                 std::source_location caller = std::source_location::current());

    /// BB_GPU_PROFILE: a profiler segment for a transfer of `image` while it lives; the
    /// segment it interrupted continues afterwards.
    class TransferMark {
    public:
        TransferMark(Runtime& runtime, const char* what, const VideoCore::Image& image);
        ~TransferMark();
        TransferMark(const TransferMark&) = delete;
        TransferMark& operator=(const TransferMark&) = delete;

    private:
        GpuProfiler* profiler = nullptr;
        u64 resume = 0;
    };

    /// `format` (when not undefined) is the format of `copies`' image, which may differ from the
    /// guest's (texture replacement): the staging-buffer range tracking needs the copy's own.
    void UploadImage(VideoCore::Image* target, const VideoCore::Buffer* source,
                     std::span<const vk::BufferImageCopy> regions,
                     vk::Format override_format = vk::Format::eUndefined);
    void DownloadImage(VideoCore::Image* source, const VideoCore::Buffer* target,
                       std::span<const vk::BufferImageCopy> regions);
    /// All common levels (and layers or depth slices) of `source` into `target`.
    void CopyImage(VideoCore::Image* source, VideoCore::Image* target);
    /// `source` (one level) into level `mip_level`, layer `array_slice` of `target`.
    void CopyMip(VideoCore::Image* source, VideoCore::Image* target, u32 mip_level, u32 array_slice);
    /// Between color and depth images (one of them may be multisampled depth).
    void CopyColorAndDepth(VideoCore::Image* source, VideoCore::Image* target);
    void CopyDepthStencil(VideoCore::Image* source, VideoCore::Image* target,
                          const VideoCore::SubresourceRange& sub_range);
    void ResolveImage(VideoCore::Image* source, VideoCore::Image* target,
                      const VideoCore::SubresourceRange& src_sub_range,
                      const VideoCore::SubresourceRange& dst_sub_range);
    void ClearImage(VideoCore::Image* target, const VideoCore::SubresourceRange& sub_range,
                    const vk::ClearValue& clear_val);

    /// Switches `image` to its backing with `num_samples` (made on first use), copying the
    /// contents over when `copy_backing`.
    void SetBackingSamples(VideoCore::Image* image, u32 num_samples, bool copy_backing = true);

    /// Promotes `image`'s backing to include `add_usage` and/or unrestricted `eMutableFormat |
    /// eExtendedUsage`, copying existing contents if needed. Returns false if deferred/aborted.
    bool EnsureBackingUsage(VideoCore::Image* image, vk::ImageUsageFlags add_usage,
                            bool need_mutable_any = false);

    /// Records an access of [byte_offset, byte_offset + byte_size) of `buf` by commands just recorded.
    void AccessBuffer(const VideoCore::Buffer* buf, u64 byte_offset, u64 byte_size,
                      vk::PipelineStageFlags2 stage_mask, vk::AccessFlags2 access_mask);
    /// Whether a barrier must come before reading (or with `include_reads`, writing) the range.
    bool IsBufferAccessed(const VideoCore::Buffer* buf, u64 byte_offset, u64 byte_size,
                          bool include_reads = false);
    /// BB_LAYER_MEMORY: a shader reached memory through the page table (any buffer of the
    /// game's memory). A write there makes every later access wait for a barrier.
    void AccessGlobal(vk::PipelineStageFlags2 stage, vk::AccessFlags2 access);
    /// Marks a V2Ready read whose guest address ranges are tracked in V2ReadyReads (sets
    /// `global_read` for barriers without setting `non_ready_global_read`).
    void AccessReadyRead(vk::PipelineStageFlags2 stage, vk::AccessFlags2 access);
    /// Whether any buffer write (tracked or through the page table) waits for a barrier: a read
    /// of unknown range (a paged binding) needs one then, and only then.
    bool HasPendingWrites() const {
        return B().global_write || bool(B().pending_writes);
    }
    [[nodiscard]] bool HasPendingWriteBarriers() const noexcept { return HasPendingWrites() || !B().image_barriers.empty(); }
    /// Whether a barrier recorded up to here has not been flushed yet: it cannot be recorded
    /// inside a render pass, so a span that skips its packets must not run before it.
    [[nodiscard]] bool HasPendingBarriers() {
        BeforeImageAccess();
        return bool(B().pending_stages) || !B().image_barriers.empty();
    }
    /// HasPendingBarriers without the read-only stages: a pending write or image transition only.
    /// A span joining an open pass only reads what earlier draws wrote, so reads need no barrier.
    [[nodiscard]] bool HasPendingWriteBarriers() {
        BeforeImageAccess();
        return HasPendingWrites() || !B().image_barriers.empty();
    }
    /// AccessBuffer for a binding of the game's memory at `guest`: its write is also known by the
    /// game's address (PagedReadNeedsBarrier).
    void AccessGuestBuffer(const VideoCore::Buffer* buffer, u64 offset, u64 size,
                           vk::PipelineStageFlags2 stage, vk::AccessFlags2 access, VAddr guest);
    /// Whether a paged binding reading the game's memory in [address, address + size) must wait
    /// for a barrier: a write through the page table, a write of unknown address (copies,
    /// uploads), or a binding's write over that range. inFAMOUS Second Son: 518 dispatches a
    /// frame, each writing a few KiB next to the last one's and reading a large table paged,
    /// had a barrier each (1.8 ms of the frame's GPU time).
    bool PagedReadNeedsBarrier(VAddr address, u64 size) const;

    /// Records the queued barriers (memory and image layouts).
    [[gnu::noinline]] void FlushBarriers();

    /// Runs before this thread changes image state (layouts, pending image barriers): the
    /// rasterizer joins its texture binding helper there (BindHelper).
    void SetImageAccessHook(void (*hook)(void*), void* context) {
        image_access_hook = hook;
        image_access_context = context;
    }
    void BeforeImageAccess() {
        if (image_access_hook) {
            image_access_hook(image_access_context);
        }
    }

private:
    /// Records the copies between two images in transfer layouts (after their transitions).
    void CopyImageRegions(VideoCore::Image* src, VideoCore::Image* dst,
                          std::span<const vk::ImageCopy> regions);
    /// Through a buffer, for depth <-> color copies without maintenance8.
    void CopyImageThroughBuffer(VideoCore::Image* src, VideoCore::Image* dst,
                                const VideoCore::Buffer* buffer, u64 offset);
    /// The transitions for a transfer from `src` into `dst`, flushed if any.
    void PrepareTransfer(VideoCore::Image* src, VideoCore::Image* dst,
                         vk::PipelineStageFlags2 stage, bool extra_flush = false);

    /// BB_PASS_PRELUDE: whether a transfer write of [offset, offset + size) of `dst` may run before
    /// the open render pass instead of ending it: nothing since the last barrier read or wrote the
    /// range (the pass's draws included), and no earlier prelude command of this pass wrote it.
    /// True notes the range as written by the prelude.
    bool TakePreludeWrite(const VideoCore::Buffer* dst, u64 offset, u64 size);
public:
    /// A buffer range a command moved into the prelude reads or writes.
    struct PreludeRange {
        const VideoCore::Buffer* buffer{};
        u64 offset{};
        u64 size{};
        bool write{};
    };
    /// BB_PASS_PRELUDE: whether a whole command touching only these buffer ranges (a dispatch with
    /// no image and no paged binding) may run before the open pass: no write overlaps anything
    /// accessed since the last barrier or by the prelude, no read overlaps a write since the
    /// last barrier or by the prelude. True notes the ranges.
    bool TakePreludeRanges(std::span<const PreludeRange> ranges);
    /// The same for a dispatch whose accesses are known by the game's address (the copy shader:
    /// its precise destinations and its source pages, (address, size)) plus its bound buffers.
    using GuestRanges = std::span<const std::pair<unsigned long long, unsigned long long>>;
    bool TakePreludeGuest(GuestRanges writes, GuestRanges reads,
                          std::span<const PreludeRange> buffers,
                          bool allow_ready_global_read = false,
                          CopyShaderBatch::Range ctl_read = {0, 0});
    /// BB_COPY_SHADER_BATCH_BARRIER: true when a native copy shader dispatch is disjoint
    /// from the active consecutive copy-shader burst and no other barrier/write intervened.
    [[nodiscard]] bool CanBatchCopyShader(GuestRanges writes, GuestRanges reads,
                                          CopyShaderBatch::Range ctl_range = {0, 0}) const noexcept;
    void SetCopyShaderBatchRecording(bool recording) noexcept;
    void NoteCopyShaderBatch(GuestRanges writes, GuestRanges reads,
                             CopyShaderBatch::Range ctl_range = {0, 0});
private:
    struct PreludeWrite {
        const VideoCore::Buffer* buffer;
        u64 offset;
        u64 size;
    };
    /// Overlaps a range the prelude wrote (or, with `reads`, also one it read).
    bool PreludeOverlaps(const VideoCore::Buffer* buffer, u64 offset, u64 size, bool reads) const;
    /// The open pass changed: the prelude ranges are another pass's.
    bool PreludePassCurrent();
    std::vector<PreludeWrite> prelude_writes;
    std::vector<PreludeWrite> prelude_reads;
    std::vector<std::pair<u64, u64>> prelude_guest_writes; ///< (address, size)
    std::vector<std::pair<u64, u64>> prelude_guest_reads;
    u64 prelude_pass_serial = ~0ull;
    bool prelude_transfer_dirty = false;

    void (*image_access_hook)(void*) = nullptr;
    void* image_access_context = nullptr;
    const Instance& instance;
    Scheduler& scheduler;
    std::unique_ptr<VideoCore::ImageBlitter> blitter;
    StagingBufferPool staging_pool;
public:
    /// bbport pass pool (docs/PASS_POOL.ru.md): the accesses and transitions since one command
    /// stream's last barrier. Stage B uses main_barriers; a pass worker sets tls_barriers to its
    /// own (its pass starts after a barrier).
    struct BarrierStream {
        AccessTracker accesses;
        VideoCore::Image::Barriers image_barriers;
        vk::PipelineStageFlags2 pending_stages{};  ///< of accesses since the last barrier
        vk::AccessFlags2 pending_writes{};         ///< their write accesses
        bool global_write = false;                 ///< AccessGlobal wrote since the last barrier
        bool global_read = false; ///< AccessGlobal read (no range) since the last barrier
        bool non_ready_global_read = false;        ///< non-V2Ready paged read of unknown range
        bool unknown_write = false;                ///< a buffer write not known by the game's address
        AccessTracker guest_writes;                ///< binding writes by the game's address
        AccessTracker guest_reads; ///< binding reads by the game's address (BB_PASS_PRELUDE)
        CopyShaderBatch copy_batch;                ///< consecutive disjoint copy-shader burst
    };
    BarrierStream main_barriers;
    static inline thread_local BarrierStream* tls_barriers = nullptr;
    /// BB_BARRIER_LOG_AFTER=<cs hash> (diagnostics): set after that dispatch; the next flush prints
    /// its image barriers and clears it.
    static inline thread_local bool tls_log_next_flush = false;
    [[nodiscard]] BarrierStream& B() noexcept {
        return tls_barriers != nullptr ? *tls_barriers : main_barriers;
    }
    [[nodiscard]] const BarrierStream& B() const noexcept {
        return tls_barriers != nullptr ? *tls_barriers : main_barriers;
    }
};

} // namespace Vulkan
