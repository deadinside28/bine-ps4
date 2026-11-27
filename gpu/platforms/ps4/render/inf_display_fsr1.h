// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: inFAMOUS Second Son's finished frame (scene and UI, at the game's render size) is
// upscaled by FSR 1 (EASU + RCAS) in its display pass instead of the game's bilinear stretch.
// The game profile asks for this path; BB_INF_FSR1=1 switches it on (off by default). Variant S:
// the UI is part of the small frame and upscales with it (text is softer than native UI).

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "common/types.h"
#include "textures/image.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class TextureCache;
}

namespace Vulkan {

class Instance;
class Runtime;
class Scheduler;

class InfDisplayFsr1 {
public:
    InfDisplayFsr1(const Instance& instance, Scheduler& scheduler,
                   VideoCore::TextureCache& texture_cache, Runtime& runtime);
    ~InfDisplayFsr1();
    InfDisplayFsr1(const InfDisplayFsr1&) = delete;
    InfDisplayFsr1& operator=(const InfDisplayFsr1&) = delete;

    /// The game profile has this path and BB_INF_FSR1=1.
    [[nodiscard]] bool Wanted() const noexcept {
        return wanted;
    }

    /// The game's display pass of `display` is about to draw its finished frame `source`. True:
    /// the draw is replaced by FSR 1 into a host output-size image (Override presents it).
    /// `display_format` is the display target's format: the presenter samples the host image
    /// through a view of it (RGBA vs BGRA byte order must be the target's).
    bool OnDisplayDraw(VAddr display, VideoCore::ImageId source, vk::Format display_format);

    /// The presenter's image for a display buffer this path replaced, if any.
    struct Display {
        vk::Image image;
        vk::Format format;
        u32 width = 0, height = 0;
    };
    bool Override(VAddr address, Display& display);

private:
    struct Target {
        VideoCore::HostImage image; ///< presented: the video-out channel order (B8/R8)
        vk::UniqueImageView store_view; ///< RGBA8 view of `image` for RCAS (BGR stores when BGRA)
        vk::Format format = vk::Format::eR8G8B8A8Unorm;
        u32 width = 0, height = 0;
        /// The presenter's flip this image was recorded for (`flips` + 1): it is shown for that
        /// flip only, so a draw left to the game is not covered by an image from an earlier one.
        u64 flip = ~0ull;
        bool valid = false;
    };
    struct SourceView {
        vk::Image image{};
        u64 uid = 0;
        vk::UniqueImageView view;
    };

    bool EnsureResources(u32 width, u32 height, u32 out_width, u32 out_height,
                         vk::Format out_format);
    bool EnsureSource(VideoCore::Image& image);
    bool CreateTarget(Target& target, vk::Format format, u32 width, u32 height);
    void Record(VAddr display, VideoCore::Image& source, Target& target, u32 width, u32 height,
                u32 out_width, u32 out_height);
    bool OutputSize(u32& width, u32& height) const;
    /// The display pass of `address` is left to the game: its flip must show the guest buffer.
    void Invalidate(VAddr address);

    const Instance& instance;
    Scheduler& scheduler;
    VideoCore::TextureCache& texture_cache;
    Runtime& runtime;
    bool wanted = false;
    bool bgra_output = false; ///< the video-out buffers' channel order (the profile's)

    // EASU (FSR 1) and RCAS compute pipelines; sizes are a create parameter of the images only.
    vk::UniqueDescriptorSetLayout easu_layout, rcas_layout;
    vk::UniquePipelineLayout easu_pipeline_layout, rcas_pipeline_layout;
    vk::UniquePipeline easu_pipeline, rcas_pipeline;
    vk::UniqueSampler sampler;
    SourceView source_view;

    VideoCore::HostImage intermediate; ///< EASU output, RGBA16F, the RCAS input
    vk::UniqueImageView intermediate_view;
    u32 width = 0, height = 0;
    u32 out_width = 0, out_height = 0;
    vk::Format out_format = vk::Format::eR8G8B8A8Unorm;
    bool resources_ready = false;

    std::mutex mutex;
    std::unordered_map<VAddr, Target> displays;
    /// Flips the presenter has asked for (Override): the next one is `flips + 1`. A display
    /// draw recorded in between belongs to that flip.
    u64 flips = 0;
    u64 handled_frame = ~0ull;
    u64 printed = 0;
};

} // namespace Vulkan
