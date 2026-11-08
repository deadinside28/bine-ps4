// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_SHADER_V2=verify2. The real pass is drawn with the v2 modules once and
// with the old pipeline once, into the pass's own render targets: the targets are copied to host
// memory before and after both draws and restored in between, so the old result is what stays in
// the frame. Draws of a pair that already agreed run the old pipeline only. Compute dispatches
// are compared the same way over the buffers their v2 plan writes.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <utility>

#include "buffers/buffer.h"
#include "common/types.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class Image;
}

namespace Vulkan {
class Instance;
class Scheduler;
class Runtime;
} // namespace Vulkan

namespace Vulkan::ShaderV2 {

/// One target of the pass a verified draw writes: the image, the layout it is in, and the aspect
/// copied for the comparison (colour, depth or stencil).
struct RealAttachment {
    VideoCore::Image* image = nullptr;
    vk::ImageLayout layout = vk::ImageLayout::eUndefined;
    vk::Format format = vk::Format::eUndefined;
    vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor;
    u32 width = 0;
    u32 height = 0;
    u32 level = 0;
    u32 layer = 0;
    u32 texel_bytes = 0;
    bool depth = false;   ///< compare the stored codes of a depth aspect
    bool stencil = false; ///< compare the bytes of a stencil aspect
};

/// One buffer range a verified compute dispatch writes: the buffer is already obtained as the
/// dispatch bound it (guest memory, VRAM mirror or GDS).
struct RealBufferRange {
    const VideoCore::Buffer* buffer = nullptr;
    u64 offset = 0;
    u64 size = 0;
};

class RealVerifier {
public:
    RealVerifier(const Instance& instance, Scheduler& scheduler, Runtime& runtime);
    ~RealVerifier();

    RealVerifier(const RealVerifier&) = delete;
    RealVerifier& operator=(const RealVerifier&) = delete;

    /// BB_SHADER_V2_VERIFY2_ALL=1: compare every draw/dispatch, not the first that changes a
    /// target of each program (pair). The default keeps the load of a level finite.
    [[nodiscard]] bool All() const {
        return all;
    }

    [[nodiscard]] bool DrawDone(u64 vs_hash, u64 ps_hash) const;
    /// Counts one comparison of the pair; it is done after the first difference or after
    /// MaxAttempts draws (the first draws of a program may be another pass, and some draws
    /// change no target at all). `all` disables both.
    void MarkDrawDone(u64 vs_hash, u64 ps_hash, bool differed);
    [[nodiscard]] bool ComputeDone(u64 cs_hash) const;
    void MarkComputeDone(u64 cs_hash, bool differed);

    /// Copies the target to the snapshot/A/B host buffer; ReadImageA/ReadImageB leave the image
    /// in TRANSFER_SRC (call RestoreImageSnapshot/RestoreImageA or ReturnImageLayout next).
    bool SnapshotImage(const RealAttachment& attachment, u32 slot);
    bool ReadImageA(const RealAttachment& attachment, u32 slot);
    bool ReadImageB(const RealAttachment& attachment, u32 slot);
    bool RestoreImageSnapshot(const RealAttachment& attachment, u32 slot);
    bool RestoreImageA(const RealAttachment& attachment, u32 slot);
    void ReturnImageLayout(const RealAttachment& attachment);

    /// Compares the host copies of one attachment. Returns false when neither pass changed a
    /// texel of the target (the comparison proves nothing; the pair stays unverified). Prints the
    /// result of the first covered comparison of a program pair.
    bool CompareDraw(u64 vs_hash, u64 ps_hash, const RealAttachment& attachment, u32 slot,
                     bool& differed);

    bool SnapshotBuffer(const RealBufferRange& range, u32 slot);
    bool ReadBufferA(const RealBufferRange& range, u32 slot);
    bool ReadBufferB(const RealBufferRange& range, u32 slot);
    bool RestoreBufferSnapshot(const RealBufferRange& range, u32 slot);
    bool RestoreBufferA(const RealBufferRange& range, u32 slot);

    /// Compares the host copies of one written buffer range; false when neither pass wrote it.
    bool CompareBuffer(u64 cs_hash, const RealBufferRange& range, u32 slot, bool& differed);

    void Summary();

private:
    struct ImageCopies {
        std::array<std::unique_ptr<VideoCore::Buffer>, 3> host; ///< snapshot, v2 result, old result
        u64 bytes = 0;
        bool depth = false;
        bool stencil = false;
        vk::Format format = vk::Format::eUndefined;
        u32 width = 0;
        u32 height = 0;
    };
    struct BufferCopies {
        std::array<std::unique_ptr<VideoCore::Buffer>, 3> host;
        u64 bytes = 0;
    };
    struct DrawStat {
        u64 draws = 0;
        u64 pixels = 0;
        u64 total = 0;
        u64 max_code = 0;
        double max_float = 0.0;
    };
    struct ComputeStat {
        u64 dispatches = 0;
        u64 bytes = 0;
        u64 differ = 0;
        u64 max_delta = 0;
    };

    ImageCopies* ImageCopiesFor(const RealAttachment& attachment, u32 slot, bool allocate);
    BufferCopies* BufferCopiesFor(u64 bytes, u32 slot, bool allocate);

    void TransitionTo(VideoCore::Image& image, const RealAttachment& attachment,
                      vk::ImageLayout layout, vk::PipelineStageFlags2 stage,
                      vk::AccessFlags2 access);
    void TransitionBack(VideoCore::Image& image, const RealAttachment& attachment);

    /// Covered comparisons of one program (pair) before it counts as verified with no
    /// difference. One draw is not enough: a program draws into several passes, and its first
    /// in-level draw may not be the one the v2 bug affects (v2-realverify 2026-11-04).
    static constexpr u32 MaxAttempts = 8;

    const Instance& instance;
    Scheduler& scheduler;
    Runtime& runtime;
    bool all = false;

    mutable std::mutex mutex;
    std::set<std::pair<u64, u64>> draw_done;
    std::set<u64> compute_done;
    std::map<std::pair<u64, u64>, u32> draw_attempts;
    std::map<u64, u32> compute_attempts;
    std::set<std::pair<u64, u64>> draw_printed;
    std::set<std::pair<u64, u64>> sample_printed;
    std::set<u64> compute_printed;
    std::set<std::pair<u64, u64>> draw_uncovered;
    std::set<u64> compute_uncovered;
    std::map<std::pair<u64, u64>, DrawStat> draw_stats;
    std::map<u64, ComputeStat> compute_stats;

    std::mutex copies_mutex;
    std::map<std::tuple<u32, u32, u32, u32, bool, bool>, std::unique_ptr<ImageCopies>> image_copies;
    std::map<std::pair<u64, u32>, std::unique_ptr<BufferCopies>> buffer_copies;
};

} // namespace Vulkan::ShaderV2
