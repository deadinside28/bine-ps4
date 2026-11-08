// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: a mod's full-screen pass over the finished frame (docs/MODDING.md). The pass is
// a GLSL fragment shader compiled at run time with glslang (the compiler of the built-in
// shaders), so a mod needs no per-game profile and no restart: editing the file or the manifest
// rebuilds it. Passes run after the display encoding (gamma/sRGB and sharpening) and after the
// game's UI, before the frame is presented; with no pass the presenter's path is unchanged.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class ModPasses {
public:
    /// One pass, as one frame records it: the pipeline and its parameters are immutable while a
    /// frame is in flight; a reload makes a new object and leaves the old one to the in-flight
    /// command buffers.
    struct Pass {
        std::string name;
        std::string path;
        std::array<float, 16> params{};
        vk::Pipeline pipeline{};
    };
    using PassList = std::vector<std::shared_ptr<const Pass>>;

    explicit ModPasses(vk::Device device);
    ~ModPasses();

    /// Polls the enabled mods (rate-limited) and returns the passes to run this frame, in order,
    /// their pipelines built for `format`. Empty with no mods: the caller keeps its plain path.
    PassList BeginFrame(vk::Format format);

    /// Records one pass: samples `input` (left in the shader-read layout) into `output` (left in
    /// the color-attachment layout). `input_layout`/`output_layout` are the images' current
    /// layouts; a pass chain ping-pongs between the frame's two scratch images.
    void Render(vk::CommandBuffer cmdbuf, const Pass& pass, vk::Image input_image,
                vk::ImageView input_view, vk::ImageLayout input_layout, vk::Image output_image,
                vk::ImageView output_view, vk::ImageLayout output_layout, vk::Extent2D size) const;

    /// BB_MOD_PASSES=0 turns the layer off; otherwise a mod opts in with its own pass files.
    static bool Enabled();

    /// Test seam: compiles a pass source with the same glslang setup, without a Vulkan device.
    static bool CompileSourceForTest(std::string_view source, std::string& error);

private:
    struct Entry;
    using EntryList = std::vector<std::unique_ptr<Entry>>;

    void Poll();
    [[nodiscard]] bool Build(Entry& entry, vk::Format format);

    vk::Device device;
    vk::UniqueSampler sampler;
    vk::UniqueDescriptorSetLayout set_layout;
    vk::UniquePipelineLayout layout;
    vk::DescriptorSetLayout set_layout_handle{};
    vk::PipelineLayout layout_handle{};

    struct State;
    std::unique_ptr<State> state;
};

} // namespace Vulkan
