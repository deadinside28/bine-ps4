// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Graphics pipelines: the fixed-function state from the pipeline key, the translated and the
// generated stages, and the frame picker's ID variant.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <type_traits>
#include <utility>

#include <boost/container/static_vector.hpp>

#include "common/assert.h"
#include "common/serdes.h"
#include "render/gcn_to_vk.h"
#include "render/game_vk_state.h"
#include "render/pipeline.h"
#include "render/pipeline_common.h"
#include "render/gpl_pipeline_cache.h"
#include "render/gpl_spirv_cache.h"
#include "render/pipeline_gpl.h"
#include "render/pipeline_rendering_formats.h"
#include "render/ready_color_spec.h"
#include "bine_dev_inspector.h"
#include "render/scheduler.h"
#include "render/shader_stats.h"
#include "shim/bbport_toggles.h"
#include "shader/abi_v2/bindings.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/info.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/spirv/spirv_aux.h"
#include "shader/resource.h"
#include "render/pipeline_cache.h"
#include "render/driver_pcache.h"
#include "render/shader_replace.h"
#include "render/shader_v2.h"
#include "render/v2_ready.h"
#include "render/v2_ready_census.h"
#include "render/v2_table.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"
#include "bbgpu/shaders/pick_id_frag.h"

namespace Vulkan {

// Real driver pipeline creations (pipeline_cache.cpp). A GPL optimized-cache hit returns a
// ready VkPipeline and adds nothing; an object taken from the pipeline store is `preloading`
// and is counted as an object only.
extern std::atomic<u32> g_bb_compiles;
extern std::atomic<u32> g_bb_compiles_total;

namespace {

/// The dynamic state: everything Vulkan allows except what the key holds.
boost::container::static_vector<vk::DynamicState, 32> DynamicStates(const Instance& instance,
                                                                    bool has_vertex_bindings) {
    using State = vk::DynamicState;
    boost::container::static_vector<State, 32> states = {
        State::eBlendConstants,     State::eDepthTestEnable,
        State::eViewportWithCount,  State::eScissorWithCount,
        State::eDepthBiasEnable,    State::eDepthWriteEnable,
        State::eDepthCompareOp,     State::eDepthBias,
        State::eStencilTestEnable,  State::eStencilReference,
        State::eStencilWriteMask,   State::eStencilCompareMask,
        State::eStencilOp,          State::eFrontFace,
        State::eCullMode,           State::eRasterizerDiscardEnable,
        State::ePrimitiveRestartEnable, State::eLineWidth,
    };
    if (instance.IsDepthBoundsSupported()) {
        states.push_back(State::eDepthBounds);
        states.push_back(State::eDepthBoundsTestEnable);
    }
    if (instance.IsDynamicColorWriteMaskSupported()) {
        states.push_back(State::eColorWriteMaskEXT);
    }
    if (GameVkDirect::DynamicTopologyEnabled()) {
        states.push_back(State::ePrimitiveTopology);
    }
    if (Toggles::GplEds3Enabled() && instance.IsGplEds3Supported()) {
        states.push_back(State::ePolygonModeEXT);
        states.push_back(State::eDepthClampEnableEXT);
        states.push_back(State::eDepthClipEnableEXT);
        states.push_back(State::eDepthClipNegativeOneToOneEXT);
        states.push_back(State::eProvokingVertexModeEXT);
    } else if (GameVkDirect::DynamicDepthClipClampEnabled()) {
        if (instance.IsDynamicDepthClipEnableSupported()) {
            states.push_back(State::eDepthClipEnableEXT);
        }
        if (instance.IsDynamicDepthClipNegativeOneToOneSupported()) {
            states.push_back(State::eDepthClipNegativeOneToOneEXT);
        }
        if (instance.IsDynamicDepthClampEnableSupported()) {
            states.push_back(State::eDepthClampEnableEXT);
        }
    }
    if (instance.IsVertexInputDynamicState()) {
        states.push_back(State::eVertexInputEXT);
    } else if (has_vertex_bindings) {
        states.push_back(State::eVertexInputBindingStride);
    }
    return states;
}

/// Vulkan ignores factors for min/max, but a factor zeroing one operand makes the operation a
/// selection (min(s, 0) = 0, max(s, 0) = s for normalized alpha): an equivalent add.
struct AlphaBlendOp {
    vk::BlendFactor src;
    vk::BlendFactor dst;
    vk::BlendOp op;
};

AlphaBlendOp ResolveAlphaBlendOp(vk::BlendFactor src, vk::BlendFactor dst, vk::BlendOp op) {
    if (op != vk::BlendOp::eMin && op != vk::BlendOp::eMax) {
        return {src, dst, op};
    }
    const bool want_max = op == vk::BlendOp::eMax;
    if (src == vk::BlendFactor::eOne && dst == vk::BlendFactor::eZero) {
        return {want_max ? vk::BlendFactor::eOne : vk::BlendFactor::eZero,
                vk::BlendFactor::eZero, vk::BlendOp::eAdd};
    }
    if (src == vk::BlendFactor::eZero && dst == vk::BlendFactor::eOne) {
        return {vk::BlendFactor::eZero,
                want_max ? vk::BlendFactor::eOne : vk::BlendFactor::eZero, vk::BlendOp::eAdd};
    }
    return {src, dst, op};
}

/// The blend state of color attachment `i`, with GCN's differences from Vulkan emulated.
vk::PipelineColorBlendAttachmentState BlendAttachment(const Instance& instance,
                                                      const GraphicsPipelineKey& key, u32 i) {
    const auto& control = key.blend_controls[i];
    const auto src_color = GcnToVk::BlendFactor(control.color_src_factor);
    const auto dst_color = GcnToVk::BlendFactor(control.color_dst_factor);
    const auto color_blend = GcnToVk::BlendOp(control.color_func);
    const bool separate = control.separate_alpha_blend;
    const auto src_alpha = separate ? GcnToVk::BlendFactor(control.alpha_src_factor) : src_color;
    const auto dst_alpha = separate ? GcnToVk::BlendFactor(control.alpha_dst_factor) : dst_color;
    const auto alpha_blend = separate ? GcnToVk::BlendOp(control.alpha_func) : color_blend;

    const auto [out_src_alpha, out_dst_alpha, out_alpha_op] =
        ResolveAlphaBlendOp(src_alpha, dst_alpha, alpha_blend);
    const bool self_scale = key.color_buffers[i].blend_self_scale;
    const auto scaled_min_max = [](vk::BlendOp op, vk::BlendFactor src, vk::BlendFactor dst) {
        return (op == vk::BlendOp::eMin || op == vk::BlendOp::eMax) &&
               (src != vk::BlendFactor::eOne || dst != vk::BlendFactor::eOne);
    };
    if ((scaled_min_max(color_blend, src_color, dst_color) && !self_scale) ||
        scaled_min_max(out_alpha_op, out_src_alpha, out_dst_alpha)) {
        LOG_WARNING(Render_Vulkan,
                    "Unimplemented use of min/max blend op with blend factor not equal to one.");
    }

    constexpr auto AllComponents = vk::ColorComponentFlagBits::eA | vk::ColorComponentFlagBits::eB |
                                   vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eR;
    vk::PipelineColorBlendAttachmentState state{};
    state.blendEnable = control.enable;
    state.srcColorBlendFactor = src_color;
    state.dstColorBlendFactor = dst_color;
    state.colorBlendOp = color_blend;
    state.srcAlphaBlendFactor = out_src_alpha;
    state.dstAlphaBlendFactor = out_dst_alpha;
    state.alphaBlendOp = out_alpha_op;
    state.colorWriteMask =
        instance.IsDynamicColorWriteMaskSupported() ? AllComponents : key.write_masks[i];
    // The shader squares its output for this attachment (PsColorBuffer::blend_self_scale): the
    // factors must not scale again.
    if (self_scale) {
        LOG_WARNING(Render_Vulkan,
                    "Emulating scaled min/max blend with squared shader output on attachment {}",
                    i);
        state.srcColorBlendFactor = vk::BlendFactor::eOne;
        state.dstColorBlendFactor = vk::BlendFactor::eOne;
    }
    // With alpha masked out of the export (CB_SHADER_MASK), GCN blends with source alpha 1;
    // the shader still writes 0 there, so alpha-based color factors are resolved here.
    const bool alpha_masked_out =
        (key.cb_shader_mask.GetMask(i) & Gcn::ColorBufferMask::ComponentA) == 0;
    const auto alpha_as_one = [](vk::BlendFactor factor) {
        if (factor == vk::BlendFactor::eSrcAlpha) {
            return vk::BlendFactor::eOne;
        }
        return vk::BlendFactor::eZero; // 1 - A
    };
    const auto uses_source_alpha = [](vk::BlendFactor factor) {
        return factor == vk::BlendFactor::eSrcAlpha || factor == vk::BlendFactor::eOneMinusSrcAlpha;
    };
    if (alpha_masked_out && uses_source_alpha(src_color)) {
        state.srcColorBlendFactor = alpha_as_one(src_color);
    }
    if (alpha_masked_out && uses_source_alpha(dst_color)) {
        state.dstColorBlendFactor = alpha_as_one(dst_color);
    }
    return state;
}

/// bine-dev-sdk: hands the pair's v2 plans to BineQueryDrawSemantics (once per pipeline).
void NoteDevSemantics(
    std::span<const Shader::Info*, MaxShaderStages> infos,
    const std::array<const std::vector<ShaderV2::DescriptorBinding>*, MaxShaderStages>& descriptors,
    const std::array<const GcnV2::Plan::MotionPlan*, MaxShaderStages>& motion,
    const std::array<GcnV2::Plan::UpscaleHints, MaxShaderStages>& upscale) {
    constexpr u32 vertex = u32(Shader::SwStage::Vertex);
    constexpr u32 fragment = u32(Shader::SwStage::Fragment);
    if (infos[vertex] == nullptr || descriptors[vertex] == nullptr) {
        return;
    }
    BineDev::PipelinePlans plans;
    plans.vs_hash = infos[vertex]->pgm_hash;
    plans.vs_motion = motion[vertex];
    plans.vs_hints = &upscale[vertex];
    plans.num_descriptors = u32(descriptors[vertex]->size());
    if (infos[fragment] != nullptr) {
        plans.ps_hash = infos[fragment]->pgm_hash;
        if (descriptors[fragment] != nullptr) {
            plans.ps_hints = &upscale[fragment];
            plans.num_descriptors += u32(descriptors[fragment]->size());
        }
    }
    BineDev::NotePipeline(plans);
}

using RasterChain = vk::StructureChain<vk::PipelineRasterizationStateCreateInfo,
                                       vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT,
                                       vk::PipelineRasterizationDepthClipStateCreateInfoEXT>;

struct RasterStates {
    vk::PipelineRasterizationStateCreateInfo base;
    vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking;
    vk::PipelineRasterizationDepthClipStateCreateInfoEXT depth_clip;
};

RasterStates MakeRasterStates(const Instance& instance, const GraphicsPipelineKey& key) {
    RasterStates states{};
    states.base = vk::PipelineRasterizationStateCreateInfo{
        .depthClampEnable = key.depth_clamp_enable &&
                            (!key.depth_clip_enable || instance.IsDepthClipEnableSupported()),
        .rasterizerDiscardEnable = false,
        .polygonMode = GcnToVk::PolygonMode(key.polygon_mode),
        .lineWidth = 1.0f,
    };
    states.provoking = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT{
        .provokingVertexMode = key.provoking_vtx_last == Gcn::ProvokingVtxLast::First
                                   ? vk::ProvokingVertexModeEXT::eFirstVertex
                                   : vk::ProvokingVertexModeEXT::eLastVertex,
    };
    states.depth_clip = vk::PipelineRasterizationDepthClipStateCreateInfoEXT{
        .depthClipEnable = key.depth_clip_enable,
    };
    return states;
}

RasterChain MakeRasterChain(const Instance& instance, const GraphicsPipelineKey& key) {
    const RasterStates states = MakeRasterStates(instance, key);
    RasterChain chain{states.base, states.provoking, states.depth_clip};
    if (!instance.IsProvokingVertexSupported()) {
        chain.unlink<vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT>();
    }
    if (!instance.IsDepthClipEnableSupported()) {
        chain.unlink<vk::PipelineRasterizationDepthClipStateCreateInfoEXT>();
    }
    return chain;
}

void FillVertexInput(const GraphicsPipeline::SerializationSupport& support,
                     vk::PipelineVertexInputDivisorStateCreateInfo& divisor_state,
                     vk::PipelineVertexInputStateCreateInfo& vertex_input) {
    divisor_state = vk::PipelineVertexInputDivisorStateCreateInfo{
        .vertexBindingDivisorCount = static_cast<u32>(support.divisors.size()),
        .pVertexBindingDivisors = support.divisors.data(),
    };
    vertex_input = vk::PipelineVertexInputStateCreateInfo{
        .pNext = support.divisors.empty() ? nullptr : &divisor_state,
        .vertexBindingDescriptionCount = static_cast<u32>(support.vertex_bindings.size()),
        .pVertexBindingDescriptions = support.vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(support.vertex_attributes.size()),
        .pVertexAttributeDescriptions = support.vertex_attributes.data(),
    };
}

/// BB_VERTEX_REBASE: whether the vertex stage's v0 can still read the draw's vertex id after
/// firstVertex moves. The fetch shader's stores replace v0 when an attribute starts there, and
/// the prologue subtracts gl_BaseVertex when the driver carries the base in user data; both
/// backends make that choice from the same draw state (translate.cpp EmitPrologue,
/// spirv_value.cpp VertexInputValue).
bool VertexIdMovesWithFirstVertex(const Shader::RuntimeInfo& vs_runtime,
                                  const std::optional<Shader::Gcn::FetchShaderData>& fetch) {
    if (fetch) {
        for (const auto& attribute : fetch->attributes) {
            if (attribute.dest_vgpr == 0) {
                return false;
            }
        }
    }
    if (vs_runtime.sw.vs.vertex_sgpr_offset == 0) {
        return true;
    }
    // The SPI_SHADER_USER_DATA offset of a vertex base in this stage's register window.
    static constexpr std::array<u32, 6> StageUserDataBase{0u, 0x4cu, 0u, 0xccu, 0u, 0x14cu};
    const u32 hw_stage = u32(vs_runtime.hw_stage);
    if (hw_stage >= StageUserDataBase.size()) {
        return true;
    }
    const s32 reg = s32(vs_runtime.sw.vs.vertex_sgpr_offset) - s32(StageUserDataBase[hw_stage]);
    // When the fetch shader adds the base itself, the prologue leaves v0 as the raw id.
    const bool subtracts = reg >= 0 && reg < s32(Shader::NUM_USER_DATA_REGS) &&
                           (!fetch || fetch->vertex_offset_sgpr == -1);
    return !subtracts;
}

} // namespace

GraphicsPipeline::GraphicsPipeline(
    const Instance& instance, Scheduler& sched, DescriptorHeap& heap,
    const Shader::Profile& prof, const GraphicsPipelineKey& key_arg,
    vk::PipelineCache pcache, std::span<const Shader::Info*, MaxShaderStages> stage_infos,
    std::span<const Shader::RuntimeInfo, MaxShaderStages> runtime_list,
    std::optional<const Shader::Gcn::FetchShaderData> initial_fetch,
    std::span<const vk::ShaderModule> module_list, SerializationSupport& support, bool warm,
    const Deferral* deferral, std::function<void(const SerializationSupport&)> on_compiled,
    std::array<const std::vector<ShaderV2::DescriptorBinding>*, MaxShaderStages> v2_descriptors_,
    std::array<const GcnV2::Plan::MotionPlan*, MaxShaderStages> v2_motion_,
    bool mod_push, const std::array<float, 16>& mod_params_,
    std::array<GcnV2::Plan::UpscaleHints, MaxShaderStages> v2_upscale_, bool table_draw_id_,
    u32 v2_elided_tcs_factors_,
    std::array<u64, MaxShaderStages> ready_stage_states_, bool uses_ready_images_,
    std::array<u16, MaxShaderStages> ready_root_masks_,
    std::array<std::array<u32, 16>, MaxShaderStages> ready_root_bytes_,
    std::array<bool, MaxShaderStages> ready_force_degamma_,
    ShaderV2::ReadyRefusal ready_refusal_, u32 ready_refusal_stage_,
    u8 ready_refusal_detail_, bool uses_ready_scene_mip_bias_,
    std::array<u16, MaxShaderStages> ready_cpu_root_masks_,
    std::array<u16, MaxShaderStages> ready_const_only_root_masks_,
    std::array<std::vector<ShaderV2::ReadyNestedSrtSpan>, MaxShaderStages> ready_nested_srts_,
    GplManager* gpl_manager,
    std::array<u64, MaxShaderStages> ready_module_stage_states_)
    : Pipeline{instance, sched, heap, prof, false}, key{key_arg},
      fetch_shader{std::move(initial_fetch)},
      ready_module_stage_states{ready_module_stage_states_} {
    v2_stages = key.v2_stages;
    ready_refusal = ready_refusal_;
    ready_refusal_stage = u8(ready_refusal_stage_);
    ready_refusal_detail = ready_refusal_detail_;
    uses_table = (v2_stages & Shader::AbiV2::TableStageBit) != 0;
    table_draw_id = uses_table && table_draw_id_;
    v2_elided_tcs_factors = v2_elided_tcs_factors_;
    has_mod_push = mod_push;
    mod_params = mod_params_;
    uses_ready_images = UsesReady() && uses_ready_images_;
    uses_ready_scene_mip_bias = UsesReady() && uses_ready_scene_mip_bias_;
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if (v2_descriptors_[stage] != nullptr) {
            v2_descriptors[stage] = *v2_descriptors_[stage];
            v2_upscale[stage] = v2_upscale_[stage];
            v2_ready_stage_states[stage] = ready_stage_states_[stage];
            v2_ready_root_masks[stage] = ready_root_masks_[stage];
            v2_ready_cpu_root_masks[stage] = ready_cpu_root_masks_[stage];
            v2_ready_const_only_root_masks[stage] = ready_const_only_root_masks_[stage];
            v2_ready_root_bytes[stage] = ready_root_bytes_[stage];
            v2_ready_nested_srts[stage] = std::move(ready_nested_srts_[stage]);
            v2_ready_force_degamma[stage] = ready_force_degamma_[stage];
            v2_ready_stage_has_resources[stage] = std::ranges::any_of(
                v2_descriptors[stage], [](const auto& descriptor) {
                    return descriptor.kind == ShaderV2::DescriptorKind::SampledImage ||
                           descriptor.kind == ShaderV2::DescriptorKind::Sampler;
                });
            constexpr u32 kNativeImageUsageMask = u32(
                GcnV2::Plan::UsageLoad | GcnV2::Plan::UsageStore | GcnV2::Plan::UsageAtomic |
                GcnV2::Plan::UsageQuery | GcnV2::Plan::UsageGatherLevelZero);
            if (std::ranges::any_of(v2_descriptors[stage], [](const auto& descriptor) {
                    return descriptor.kind == ShaderV2::DescriptorKind::StorageImage ||
                           (descriptor.kind == ShaderV2::DescriptorKind::SampledImage &&
                            (descriptor.usage & kNativeImageUsageMask) != 0);
                })) {
                uses_native_image_ops = true;
            }
        }
        if (v2_motion_[stage] != nullptr) {
            v2_motion[stage] = *v2_motion_[stage];
            v2_motion_present[stage] = true;
        }
    }
    std::ranges::copy(stage_infos, stages.begin());
    V2ReadyCensus::NotePipelineBuilt(
        v2_stages, ready_refusal, ready_refusal_stage,
        stages[u32(Shader::SwStage::Vertex)] != nullptr
            ? stages[u32(Shader::SwStage::Vertex)]->pgm_hash
            : 0,
        stages[u32(Shader::SwStage::Fragment)] != nullptr
            ? stages[u32(Shader::SwStage::Fragment)]->pgm_hash
            : 0);
    // BB_VERTEX_REBASE: folding a vertex-buffer offset into firstVertex is invisible only while
    // the vertex stage does not read the id that moves with it. The old motion path also
    // subtracts the draw's own (unshifted) vertex offset from gl_VertexIndex.
    const Shader::RuntimeInfo& vs_runtime = runtime_list[u32(Shader::SwStage::Vertex)];
    can_rebase_first_vertex =
        stages[u32(Shader::SwStage::Vertex)] != nullptr && key.motion_vectors == 0 &&
        (key.v2_stages & Shader::AbiV2::VertexPullStageBit) == 0 &&
        vs_runtime.sw_stage == Shader::SwStage::Vertex &&
        !VertexIdMovesWithFirstVertex(vs_runtime, fetch_shader);
    NoteDevSemantics(stage_infos, v2_descriptors_, v2_motion_, v2_upscale_);
    CreateLayouts(AllGraphicsStageBits, "Graphics", GetDebugString());
    const std::vector<Shader::RuntimeInfo> stage_runtime_infos(runtime_list.begin(),
                                                               runtime_list.end());
    std::array<vk::ShaderModule, MaxShaderStages> stage_modules{};
    std::copy_n(module_list.begin(), std::min<size_t>(module_list.size(), MaxShaderStages),
                stage_modules.begin());
    // Try GPL fast-linking first for v2 Ready pipelines (including CatalogTwin / pulled).
    // LinkFast takes < 0.15ms when PreRaster & FS stage libraries are already cached.
    // On a cold stage library miss (20-50ms in ACO/RADV), offload to the deferred compiler
    // thread when BB_GPL_DEFER_STAGE_MISS=1 (default) so the main GPU thread never hitches.
    if (!warm && gpl_manager != nullptr) {
        const bool defer_miss = deferral != nullptr && !bb_env_off("BB_GPL_DEFER_STAGE_MISS");
        bool gpl_stage_miss = false;
        if (BuildWithGpl(*gpl_manager, runtime_list, stage_modules, support, pcache, defer_miss,
                         &gpl_stage_miss)) {
            return;
        }
        if (gpl_stage_miss && deferral != nullptr) {
            BuildOrDefer(deferral, [this, gpl_manager, stage_runtime_infos, stage_modules, pcache,
                                    on_compiled = std::move(on_compiled)] {
                SerializationSupport deferred_data{};
                if (!BuildWithGpl(*gpl_manager,
                                  std::span<const Shader::RuntimeInfo, MaxShaderStages>{
                                      stage_runtime_infos.data(), MaxShaderStages},
                                  stage_modules, deferred_data, pcache, false, nullptr)) {
                    Build(std::span<const Shader::RuntimeInfo, MaxShaderStages>{
                              stage_runtime_infos.data(), MaxShaderStages},
                          stage_modules, deferred_data, pcache, false);
                }
                if (on_compiled &&
                    (pipeline || active_handle.load(std::memory_order_acquire))) {
                    on_compiled(deferred_data);
                }
            });
            return;
        }
    }
    // Deferred only with dynamic vertex input: the static one reads the V#s through the stages'
    // user data, which the GPU command thread rewrites draw by draw.
    if (deferral == nullptr || warm || !instance.IsVertexInputDynamicState()) {
        Build(runtime_list, stage_modules, support, pcache, warm);
        return;
    }
    BuildOrDefer(deferral, [this, stage_runtime_infos, stage_modules, pcache,
                            on_compiled = std::move(on_compiled)] {
        SerializationSupport deferred_data{};
        Build(std::span<const Shader::RuntimeInfo, MaxShaderStages>{
                  stage_runtime_infos.data(), MaxShaderStages},
              stage_modules, deferred_data, pcache, false);
        if (on_compiled && (pipeline || active_handle.load(std::memory_order_acquire))) {
            on_compiled(deferred_data);
        }
    });
}

void GraphicsPipeline::Build(std::span<const Shader::RuntimeInfo, MaxShaderStages> runtime_infos,
                             const std::array<vk::ShaderModule, MaxShaderStages>& modules,
                             SerializationSupport& sdata, vk::PipelineCache pipeline_cache,
                             bool preloading) {
    const vk::Device device = instance.GetDevice();
    const auto debug_name = GetDebugString();
    const auto& fs_info = runtime_infos[u32(Shader::SwStage::Fragment)].hw.fs;

    // Vertex input (static only without dynamic vertex input).
    // A pulled vertex module (BB_V2_READY_VERTEX_PULL) declares no inputs.
    if (!preloading && !instance.IsVertexInputDynamicState() && !VertexPulled()) {
        VertexInputs<Gcn::Buffer> vertex_sharps;
        const auto& vs_runtime = runtime_infos[u32(Shader::SwStage::Vertex)].sw.vs;
        auto& input_attributes = sdata.vertex_attributes;
        auto& input_bindings = sdata.vertex_bindings;
        auto& input_divisors = sdata.divisors;
        GetVertexInputs(input_attributes, input_bindings, input_divisors, vertex_sharps,
                        vs_runtime.step_rate_0, vs_runtime.step_rate_1);
    }
    vk::PipelineVertexInputDivisorStateCreateInfo divisor_state{};
    vk::PipelineVertexInputStateCreateInfo vertex_input{};
    FillVertexInput(sdata, divisor_state, vertex_input);

    // Rect and quad lists are drawn as patches (auxiliary tessellation shaders).
    const vk::PipelineInputAssemblyStateCreateInfo input_assembly{
        .topology = GcnToVk::PrimitiveType(key.prim_type),
    };
    const bool is_rect_list = key.prim_type == Gcn::PrimitiveType::RectList;
    const bool is_quad_list = key.prim_type == Gcn::PrimitiveType::QuadList;
    const vk::PipelineTessellationStateCreateInfo tessellation_state{
        .patchControlPoints = is_rect_list ? 3U : (is_quad_list ? 4U : key.patch_control_points),
    };

    RasterChain raster_chain = MakeRasterChain(instance, key);

    if (!preloading) {
        const auto sample_counts =
            instance.GetColorSampleCounts() & instance.GetDepthSampleCounts();
        vk::PipelineMultisampleStateCreateInfo multisample_state{};
        multisample_state.rasterizationSamples =
            GcnToVk::NumSamples(key.num_samples, sample_counts);
        multisample_state.sampleShadingEnable =
            fs_info.addr_flags.persp_sample_ena || fs_info.addr_flags.linear_sample_ena;
        sdata.multisampling = multisample_state;
    }
    const vk::PipelineViewportDepthClipControlCreateInfoEXT clip_space_control{
        .negativeOneToOne = key.clip_space == Gcn::ClipSpace::MinusWToW,
    };
    const vk::PipelineViewportStateCreateInfo viewport_info{
        .pNext = instance.IsDepthClipControlSupported() ? &clip_space_control : nullptr,
    };
    const auto dynamic_states = DynamicStates(instance, !sdata.vertex_bindings.empty());
    const vk::PipelineDynamicStateCreateInfo dynamic_info{
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };

    // BB_SPEC_CONST: the color-export state stays out of the module and is supplied here, from
    // the pipeline key (a preloaded pipeline has no runtime_infos from the cache). A v2 fragment
    // module declares the same 56 ids (swizzle and format) and the binder sets the v2 export
    // state from the key too.
    const bool v2_fragment = (key.v2_stages & (1u << u32(Shader::SwStage::Fragment))) != 0;
    std::array<u32, Shader::AbiV2::SpecConstantCount> spec_values{};
    std::array<vk::SpecializationMapEntry, Shader::AbiV2::SpecConstantCount> spec_entries{};
    vk::SpecializationInfo fragment_spec{};
    const bool dyn_ready_fs_spec =
        UsesDynamicReadyFsColorSpec(UsesReady(), IsMultiStageReady()) &&
        V2Ready::GpuFlatPrepUsable();
    if (!dyn_ready_fs_spec && (v2_fragment || Shader::AbiV2::Enabled()) &&
        stages[u32(Shader::SwStage::Fragment)] &&
        stages[u32(Shader::SwStage::Fragment)]->mrt_mask != 0) {
        Shader::AbiV2::FillColorConstants(spec_values, key.color_buffers);
        for (u32 id = 0; id < Shader::AbiV2::SpecConstantCount; ++id) {
            spec_entries[id] =
                vk::SpecializationMapEntry{id, id * u32(sizeof(u32)), u32(sizeof(u32))};
        }
        fragment_spec =
            vk::SpecializationInfo{Shader::AbiV2::SpecConstantCount, spec_entries.data(),
                                   Shader::AbiV2::SpecConstantCount * sizeof(u32),
                                   spec_values.data()};
    }

    // Stages: the translated ones, or generated ones where the primitive needs them.
    boost::container::static_vector<vk::PipelineShaderStageCreateInfo, MaxShaderStages> shaders;
    bool any_wave32 = false;
    const auto add_stage = [&](vk::ShaderStageFlagBits stage, vk::ShaderModule module,
                               const vk::SpecializationInfo* specialization = nullptr,
                               std::optional<Shader::SwStage> sw_stage = std::nullopt) {
        const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo* wave_info =
            Pipelines::WaveSize(instance, stage);
        if (sw_stage.has_value()) {
            const u32 s = u32(*sw_stage);
            if ((key.v2_stages & (1u << s)) != 0 &&
                ShaderV2::IsWave32ModuleKey(key.stage_hashes[s]) &&
                instance.CanAutoWave32(stage)) {
                wave_info = &Pipelines::Wave32;
                any_wave32 = true;
            }
        }
        shaders.push_back({
            .pNext = wave_info,
            .stage = stage,
            .module = module,
            .pName = "main",
            .pSpecializationInfo = specialization,
        });
    };
    const auto translated = [&](Shader::SwStage stage) -> vk::ShaderModule {
        return stages[u32(stage)] ? modules[u32(stage)] : vk::ShaderModule{};
    };
    if (const auto module = translated(Shader::SwStage::Vertex)) {
        add_stage(vk::ShaderStageFlagBits::eVertex, module, nullptr, Shader::SwStage::Vertex);
    }
    if (const auto module = translated(Shader::SwStage::Geometry)) {
        add_stage(vk::ShaderStageFlagBits::eGeometry, module, nullptr, Shader::SwStage::Geometry);
    }
    const auto resolve_aux_tess_fs = [&](const Shader::HwFragmentRuntimeInfo& eff_fs) {
        const auto* vs_stage = stages[u32(Shader::SwStage::Vertex)];
        const auto* fs_stage = stages[u32(Shader::SwStage::Fragment)];
        const auto& limits = instance.GetProperties().limits;
        const bool use_sem =
            vs_stage != nullptr && fs_stage != nullptr &&
            (key.v2_stages & (1u << u32(Shader::SwStage::Vertex))) != 0 &&
            (key.v2_stages & (1u << u32(Shader::SwStage::Fragment))) != 0 &&
            ShaderV2::UseSemanticLocationsForPair(
                limits.maxVertexOutputComponents, limits.maxFragmentInputComponents,
                vs_stage->pgm_hash, fs_stage->pgm_hash, &eff_fs);
        const auto aux_locs = ShaderV2::ResolveAuxTessLocations(
            eff_fs, fs_stage != nullptr ? fs_stage->pgm_hash : 0ull, use_sem);
        return ShaderV2::MakeAuxTessFragmentInfo(aux_locs);
    };
    if (const auto module = translated(Shader::SwStage::TessellationControl)) {
        add_stage(vk::ShaderStageFlagBits::eTessellationControl, module, nullptr,
                  Shader::SwStage::TessellationControl);
    } else if (is_rect_list || is_quad_list) {
        if (!preloading) {
            const bool forward_ready_row = SupportsReadyMultiDraw();
            const auto aux_fs = resolve_aux_tess_fs(fs_info);
            sdata.tcs = GcnV2::Spirv::EmitAuxTessShader(
                is_quad_list ? GcnV2::Spirv::AuxTessKind::QuadListTCS
                             : GcnV2::Spirv::AuxTessKind::RectListTCS,
                aux_fs, forward_ready_row);
        }
        add_stage(vk::ShaderStageFlagBits::eTessellationControl, CompileSPV(sdata.tcs, device));
    }
    if (const auto module = translated(Shader::SwStage::TessellationEval)) {
        add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, module, nullptr,
                  Shader::SwStage::TessellationEval);
    } else if (is_rect_list || is_quad_list) {
        if (!preloading) {
            const bool forward_ready_row = SupportsReadyMultiDraw();
            const auto aux_fs = resolve_aux_tess_fs(fs_info);
            sdata.tes = GcnV2::Spirv::EmitAuxTessShader(
                GcnV2::Spirv::AuxTessKind::PassthroughTES, aux_fs, forward_ready_row);
        }
        add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, CompileSPV(sdata.tes, device));
    }
    if (const auto module = translated(Shader::SwStage::Fragment)) {
        add_stage(vk::ShaderStageFlagBits::eFragment, module,
                  fragment_spec.mapEntryCount != 0 ? &fragment_spec : nullptr,
                  Shader::SwStage::Fragment);
    } else if (preloading ? !sdata.fragment.empty() : fs_info.clip_distance_emulation) {
        if (!preloading) {
            const auto& vs = runtime_infos[u32(Shader::SwStage::Vertex)].hw.vs;
            sdata.fragment = GcnV2::Spirv::EmitDiscardFragmentShader(vs.outputs);
        }
        add_stage(vk::ShaderStageFlagBits::eFragment, CompileSPV(sdata.fragment, device));
    }

    // Attachments: the same helper fills a secondary's inheritance info (rendering formats).
    PipelineRenderingFormats rendering_formats;
    FillPipelineRenderingFormats(instance, key, rendering_formats);
    const vk::PipelineRenderingCreateInfo rendering_info = rendering_formats.PipelineCreateInfo();
    std::array<vk::PipelineColorBlendAttachmentState, Gcn::NUM_COLOR_BUFFERS> blend_attachments;
    for (u32 i = 0; i < key.num_color_attachments; i++) {
        blend_attachments[i] = BlendAttachment(instance, key, i);
    }
    vk::PipelineColorBlendStateCreateInfo blend_info{};
    blend_info.logicOpEnable =
        instance.IsLogicOpSupported() && key.logic_op != Gcn::ColorControl::LogicOp::Copy;
    blend_info.logicOp = GcnToVk::LogicOp(key.logic_op);
    blend_info.attachmentCount = key.num_color_attachments;
    blend_info.pAttachments = blend_attachments.data();
    blend_info.blendConstants = std::array{1.0f, 1.0f, 1.0f, 1.0f};
    // Required without extended dynamic state 3 (it is all dynamic in practice).
    constexpr vk::PipelineDepthStencilStateCreateInfo depth_stencil_info{};

    vk::GraphicsPipelineCreateInfo pipeline_ci{};
    pipeline_ci.pNext = &rendering_info;
    pipeline_ci.flags = BbShaderStats::PipelineFlags();
    pipeline_ci.stageCount = static_cast<u32>(shaders.size());
    pipeline_ci.pStages = shaders.data();
    pipeline_ci.pVertexInputState =
        !instance.IsVertexInputDynamicState() ? &vertex_input : nullptr;
    pipeline_ci.pInputAssemblyState = &input_assembly;
    pipeline_ci.pTessellationState = &tessellation_state;
    pipeline_ci.pViewportState = &viewport_info;
    pipeline_ci.pRasterizationState = &raster_chain.get();
    pipeline_ci.pMultisampleState = &sdata.multisampling;
    pipeline_ci.pDepthStencilState =
        !instance.IsExtendedDynamicState3Supported() ? &depth_stencil_info : nullptr;
    pipeline_ci.pColorBlendState = &blend_info;
    pipeline_ci.pDynamicState = &dynamic_info;
    pipeline_ci.layout = GetLayout();
    DriverPcache::PipelineCreateLock cache_lock{instance.IsValidationEnabled()};
    // Based on bloodborne-native/bloodborne-runtime@332a775 by Pablo Souza: some drivers
    // (MoltenVK) reject a pipeline their shaders compiled for. Keep the empty pipeline and let the
    // cache return no pipeline (the draw is skipped) instead of stopping the game. A preloaded
    // cache entry that is rejected is still a damaged entry: WarmUp rebuilds the cache.
    auto result = device.createGraphicsPipelineUnique(pipeline_cache, pipeline_ci);
    if (result.result != vk::Result::eSuccess) {
        if (preloading) {
            throw Serialization::CorruptData{
                fmt::format("cached graphics pipeline rejected by the driver: {}",
                            vk::to_string(result.result))};
        }
        static std::atomic<u64> rejected{0};
        const u64 n = rejected.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || n % 256 == 0) {
            LOG_ERROR(Render_Vulkan,
                      "Failed to create graphics pipeline {}: {}; its draws are skipped "
                      "({} rejected so far)",
                      debug_name, vk::to_string(result.result), n);
        }
        return;
    }
    pipeline = std::move(result.value);
    if (!preloading) {
        // The driver made this pipeline: count the real vkCreateGraphicsPipelines call. A
        // preloaded object is rebuilt from the pipeline store and is not a compile of this run.
        ++g_bb_compiles;
        g_bb_compiles_total.fetch_add(1, std::memory_order_relaxed);
    }
    if (key.v2_stages != 0) {
        ShaderV2::NotePipelineSubgroupSize(any_wave32);
    }
    SetObjectName(device, *pipeline, "Graphics Pipeline {}", debug_name);
    std::array<BbShaderStats::Stage, MaxShaderStages> stats_stages{};
    size_t num_stats_stages = 0;
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if (stages[stage]) {
            stats_stages[num_stats_stages++] = {
                stages[stage]->pgm_hash, key.stage_hashes[stage],
                std::hash<GraphicsPipelineKey>{}(key), u32(stages[stage]->hw_stage), stage};
        }
    }
    BbShaderStats::Capture(device, *pipeline, std::span{stats_stages.data(), num_stats_stages});

    // The frame picker's ID variant recreates the fixed state from this.
    pick_support = sdata;
    pick_modules = modules;
    driver_cache = pipeline_cache;
}

bool GraphicsPipeline::BuildWithGpl(GplManager& gpl_manager,
                                    std::span<const Shader::RuntimeInfo, MaxShaderStages> runtime_infos,
                                    const std::array<vk::ShaderModule, MaxShaderStages>& modules,
                                    SerializationSupport& sdata, vk::PipelineCache cache,
                                    bool defer_on_stage_miss, bool* out_would_miss) {
    // BB_COMPILE_TRACE: why a Ready pipeline did not take the GPL path (the 44 of the entrance
    // that compile in every session). Only Ready keys: non-Ready ones never reach GPL by design.
    static const bool gpl_trace = bb_env_on("BB_COMPILE_TRACE");
    const bool trace = gpl_trace && UsesReady();
    const u64 trace_hash = trace ? std::hash<GraphicsPipelineKey>{}(key) : 0;
    const auto refuse = [&](const char* why) {
        if (trace) {
            std::printf("Pipe trace: gpl_refused=%s %#llx\n", why,
                        static_cast<unsigned long long>(trace_hash));
        }
        return false;
    };
    if (!gpl_manager.IsSupported()) {
        return refuse("unsupported");
    }
    const bool gpl_non_ready =
        !UsesReady() && key.v2_stages != 0 && !bb_env_off("BB_GPL_NON_READY");
    if (!UsesReady() && !gpl_non_ready) {
        return refuse("not_ready");
    }
    const bool is_multistage = IsMultiStageReady();
    if (is_multistage && bb_env_off("BB_GPL_MULTISTAGE")) {
        return refuse("multistage");
    }
    // Dynamic GPL libraries omit specialization values. The full Ready push layout
    // has no draw ID to carry them, so use the specialized monolithic pipeline.
    if (UsesReady() && BbToggle::GplFsDynamicSpec() && !V2Ready::GpuFlatPrepUsable()) {
        return refuse("no_compact_draw_id");
    }
    if (BbShaderStats::PipelineFlags() != vk::PipelineCreateFlags{}) {
        return refuse("shader_stats");
    }
    const bool is_rect_list = key.prim_type == Gcn::PrimitiveType::RectList;
    const bool is_quad_list = key.prim_type == Gcn::PrimitiveType::QuadList;
    constexpr u32 kVs = u32(Shader::SwStage::Vertex);
    constexpr u32 kFs = u32(Shader::SwStage::Fragment);
    constexpr u32 kTcs = u32(Shader::SwStage::TessellationControl);
    constexpr u32 kTes = u32(Shader::SwStage::TessellationEval);
    constexpr u32 kGs = u32(Shader::SwStage::Geometry);
    const bool has_fs = stages[kFs] != nullptr;
    const bool has_tcs = stages[kTcs] != nullptr;
    const bool has_tes = stages[kTes] != nullptr;
    const bool has_gs = stages[kGs] != nullptr;
    if (stages[kVs] == nullptr || !modules[kVs] || (has_fs && !modules[kFs]) ||
        (has_tcs && !modules[kTcs]) || (has_tes && !modules[kTes]) ||
        (has_gs && !modules[kGs])) {
        return refuse("missing_stage_module");
    }
    const u32 active_stage_mask =
        (1u << kVs) | (has_fs ? (1u << kFs) : 0u) | (has_tcs ? (1u << kTcs) : 0u) |
        (has_tes ? (1u << kTes) : 0u) | (has_gs ? (1u << kGs) : 0u);
    if (gpl_non_ready && (key.v2_stages & active_stage_mask) != active_stage_mask) {
        return refuse("not_all_v2");
    }
    const auto& fs_info = runtime_infos[kFs].hw.fs;
    if (fs_info.clip_distance_emulation) {
        return refuse("clip_emulation");
    }
    const bool dynamic_vi = !VertexPulled() && instance.IsVertexInputDynamicState();
    if (!VertexPulled() && !dynamic_vi) {
        return refuse("no_dynamic_vi");
    }

    const vk::Device device = instance.GetDevice();
    const vk::PipelineLayout layout = GetLayout();
    const auto sample_counts =
        instance.GetColorSampleCounts() & instance.GetDepthSampleCounts();
    const vk::SampleCountFlagBits num_samples =
        GcnToVk::NumSamples(key.num_samples, sample_counts);
    sdata.multisampling = vk::PipelineMultisampleStateCreateInfo{
        .rasterizationSamples = num_samples,
        .sampleShadingEnable =
            has_fs && (fs_info.addr_flags.persp_sample_ena || fs_info.addr_flags.linear_sample_ena),
    };

    // 1. Vertex Input key
    const GplVertexInputKey vi_key{
        .topology = GcnToVk::PrimitiveType(key.prim_type),
        .primitive_restart_enable = false,
        .vertex_input_dynamic_state = instance.IsVertexInputDynamicState(),
        .dynamic_topology = GameVkDirect::DynamicTopologyEnabled(),
    };

    // 2. Pre-Rasterization key
    const auto resolve_subgroup = [&](vk::ShaderStageFlagBits stage, u32 sw) -> std::optional<u32> {
        if ((key.v2_stages & (1u << sw)) != 0 &&
            ShaderV2::IsWave32ModuleKey(key.stage_hashes[sw]) &&
            instance.CanAutoWave32(stage)) {
            return 32u;
        }
        if (const auto* wave_info = Pipelines::WaveSize(instance, stage)) {
            return wave_info->requiredSubgroupSize;
        }
        return std::nullopt;
    };
    const auto stage_gpl_hash = [&](u32 sw, u64* out_state = nullptr) -> u64 {
        if (stages[sw] == nullptr) {
            if (out_state != nullptr) {
                *out_state = 0;
            }
            return 0ull;
        }
        const u64 st = UsesReady()
                           ? (ready_module_stage_states[sw] != 0 ? ready_module_stage_states[sw]
                                                                 : v2_ready_stage_states[sw])
                           : 0ull;
        if (out_state != nullptr) {
            *out_state = st;
        }
        return UsesReady() ? ShaderV2::StageHash(stages[sw]->pgm_hash, sw, st)
                           : key.stage_hashes[sw];
    };
    u64 vs_stage_state = 0;
    const u64 vs_gpl_hash = stage_gpl_hash(kVs, &vs_stage_state);
    const u64 tcs_gpl_hash = stage_gpl_hash(kTcs);
    const u64 tes_gpl_hash = stage_gpl_hash(kTes);
    const u64 gs_gpl_hash = stage_gpl_hash(kGs);
    const bool statics_ext = GameVkDirect::DynamicDepthClipClampEnabled();
    const bool dyn_neg_one =
        statics_ext && instance.IsDynamicDepthClipNegativeOneToOneSupported();
    const bool dyn_depth_clip = statics_ext && instance.IsDynamicDepthClipEnableSupported();
    const bool dyn_depth_clamp = statics_ext && instance.IsDynamicDepthClampEnableSupported();
    u64 aux_tcs_hash = 0;
    u64 aux_tes_hash = 0;
    const bool use_aux_tess = !has_tcs && !has_tes && (is_rect_list || is_quad_list);
    if (use_aux_tess) {
        const bool forward_ready_row = SupportsReadyMultiDraw();
        Shader::HwFragmentRuntimeInfo empty_fs_info{};
        const auto& eff_fs_info = has_fs ? fs_info : empty_fs_info;
        const auto& limits = instance.GetProperties().limits;
        const bool use_sem =
            has_fs && stages[kVs] != nullptr &&
            (key.v2_stages & (1u << kVs)) != 0 && (key.v2_stages & (1u << kFs)) != 0 &&
            ShaderV2::UseSemanticLocationsForPair(
                limits.maxVertexOutputComponents, limits.maxFragmentInputComponents,
                stages[kVs]->pgm_hash, stages[kFs]->pgm_hash, &eff_fs_info);
        const auto aux_locs = ShaderV2::ResolveAuxTessLocations(
            eff_fs_info, has_fs ? stages[kFs]->pgm_hash : 0ull, use_sem);
        const auto aux_fs = ShaderV2::MakeAuxTessFragmentInfo(aux_locs);
        sdata.tcs = GcnV2::Spirv::EmitAuxTessShader(
            is_quad_list ? GcnV2::Spirv::AuxTessKind::QuadListTCS
                         : GcnV2::Spirv::AuxTessKind::RectListTCS,
            aux_fs, forward_ready_row);
        sdata.tes = GcnV2::Spirv::EmitAuxTessShader(
            GcnV2::Spirv::AuxTessKind::PassthroughTES, aux_fs, forward_ready_row);
        aux_tcs_hash = XXH3_64bits(sdata.tcs.data(), sdata.tcs.size() * sizeof(u32));
        aux_tes_hash = XXH3_64bits(sdata.tes.data(), sdata.tes.size() * sizeof(u32));
    }
    GplPreRasterKey pr_key{
        .vs_hash = vs_gpl_hash,
        .gs_hash = gs_gpl_hash,
        .tcs_hash = has_tcs ? tcs_gpl_hash : aux_tcs_hash,
        .tes_hash = has_tes ? tes_gpl_hash : aux_tes_hash,
        .layout = layout,
        .polygon_mode = GcnToVk::PolygonMode(key.polygon_mode),
        .provoking_vertex = key.provoking_vtx_last == Gcn::ProvokingVtxLast::First
                                ? vk::ProvokingVertexModeEXT::eFirstVertex
                                : vk::ProvokingVertexModeEXT::eLastVertex,
        .patch_control_points =
            use_aux_tess ? (is_rect_list ? 3U : 4U) : key.patch_control_points,
        .negative_one_to_one =
            dyn_neg_one ? false : (key.clip_space == Gcn::ClipSpace::MinusWToW),
        .depth_clip_enable = dyn_depth_clip ? true : static_cast<bool>(key.depth_clip_enable),
        .depth_clamp_enable =
            dyn_depth_clamp
                ? false
                : (key.depth_clamp_enable &&
                   (!key.depth_clip_enable || instance.IsDepthClipEnableSupported())),
    };
    if (gpl_manager.IsEds3PreRasterEnabled()) {
        NormalizePreRasterKeyEds3(pr_key);
    }
    vk::UniqueShaderModule owned_aux_tcs;
    vk::UniqueShaderModule owned_aux_tes;
    if (use_aux_tess && !gpl_manager.HasPreRaster(pr_key)) {
        auto [r1, m1] = device.createShaderModuleUnique({
            .codeSize = sdata.tcs.size() * sizeof(u32),
            .pCode = sdata.tcs.data(),
        });
        auto [r2, m2] = device.createShaderModuleUnique({
            .codeSize = sdata.tes.size() * sizeof(u32),
            .pCode = sdata.tes.data(),
        });
        if (r1 != vk::Result::eSuccess || !m1 || r2 != vk::Result::eSuccess || !m2) {
            return refuse("aux_tess_module_failed");
        }
        owned_aux_tcs = std::move(m1);
        owned_aux_tes = std::move(m2);
    }
    const GplPreRasterDesc pr_desc{
        .vs_module = modules[kVs],
        .gs_module = has_gs ? modules[kGs] : vk::ShaderModule{},
        .tcs_module =
            has_tcs ? modules[kTcs] : (owned_aux_tcs ? *owned_aux_tcs : vk::ShaderModule{}),
        .tes_module =
            has_tes ? modules[kTes] : (owned_aux_tes ? *owned_aux_tes : vk::ShaderModule{}),
        .vs_subgroup_size = resolve_subgroup(vk::ShaderStageFlagBits::eVertex, kVs),
        .gs_subgroup_size =
            has_gs ? resolve_subgroup(vk::ShaderStageFlagBits::eGeometry, kGs) : std::nullopt,
        .tcs_subgroup_size =
            has_tcs ? resolve_subgroup(vk::ShaderStageFlagBits::eTessellationControl, kTcs)
                    : std::nullopt,
        .tes_subgroup_size =
            has_tes ? resolve_subgroup(vk::ShaderStageFlagBits::eTessellationEvaluation, kTes)
                    : std::nullopt,
    };

    // 3. Fragment Shader key
    const u64 fs_stage_state =
        (UsesReady() && has_fs) ? (ready_module_stage_states[kFs] != 0 ? ready_module_stage_states[kFs]
                                                                        : v2_ready_stage_states[kFs])
                                : 0ull;
    const u64 fs_gpl_hash =
        has_fs ? (UsesReady() ? ShaderV2::StageHash(stages[kFs]->pgm_hash, kFs, fs_stage_state)
                              : key.stage_hashes[kFs])
               : 0ull;
    const bool dyn_fs_spec =
        UsesDynamicReadyFsColorSpec(UsesReady(), is_multistage) || !has_fs;
    GplFragmentShaderDesc fs_desc{
        .fs_module = has_fs ? modules[kFs] : vk::ShaderModule{},
        .fs_subgroup_size =
            has_fs ? resolve_subgroup(vk::ShaderStageFlagBits::eFragment, kFs) : std::nullopt,
    };
    if (!dyn_fs_spec && has_fs) {
        if (!bb_env_off("BB_GPL_CANONICAL_COLOR_SPEC")) {
            Shader::AbiV2::FillCanonicalColorConstants(fs_desc.spec_values, key.color_buffers,
                                                       u32(stages[kFs]->mrt_mask));
        } else {
            Shader::AbiV2::FillColorConstants(fs_desc.spec_values, key.color_buffers);
        }
    }
    const GplFragmentShaderKey fs_key{
        .fs_hash = fs_gpl_hash,
        .color_spec_hash = dyn_fs_spec ? 0ull
                                       : GplManager::HashColorSpecConstants(fs_desc.spec_values),
        .layout = layout,
        .rasterization_samples = num_samples,
        .sample_shading_enable = static_cast<bool>(sdata.multisampling.sampleShadingEnable),
        .has_spec_constants = !dyn_fs_spec && has_fs,
    };

    // 4. Fragment Output key
    PipelineRenderingFormats rendering_formats;
    FillPipelineRenderingFormats(instance, key, rendering_formats);
    GplFragmentOutputDesc fo_desc{};
    for (u32 i = 0; i < key.num_color_attachments; ++i) {
        fo_desc.blend_attachments[i] = BlendAttachment(instance, key, i);
    }
    fo_desc.logic_op_enable =
        instance.IsLogicOpSupported() && key.logic_op != Gcn::ColorControl::LogicOp::Copy;
    fo_desc.logic_op = GcnToVk::LogicOp(key.logic_op);
    fo_desc.color_samples = rendering_formats.color_samples;
    fo_desc.depth_samples = rendering_formats.sample_counts.depthStencilAttachmentSamples;
    fo_desc.mixed_depth_samples = rendering_formats.mixed_depth_samples;
    const GplFragmentOutputKey fo_key{
        .num_color_attachments = key.num_color_attachments,
        .color_formats = rendering_formats.color_formats,
        .depth_format = rendering_formats.depth_format,
        .stencil_format = rendering_formats.stencil_format,
        .rasterization_samples = num_samples,
        .sample_shading_enable = static_cast<bool>(sdata.multisampling.sampleShadingEnable),
        .blend_hash = GplManager::HashBlendState(fo_desc, key.num_color_attachments),
    };

    const GplFullPipelineKey full_key{vi_key, pr_key, fs_key, fo_key};
    const auto note_subgroup = [&] {
        if (key.v2_stages != 0) {
            const bool any_wave32 = (pr_desc.vs_subgroup_size && *pr_desc.vs_subgroup_size == 32u) ||
                                    (fs_desc.fs_subgroup_size && *fs_desc.fs_subgroup_size == 32u);
            ShaderV2::NotePipelineSubgroupSize(any_wave32);
        }
    };

    if (auto opt_pipe = gpl_manager.FindOptimized(full_key)) {
        if (trace) {
            std::printf("Pipe trace: gpl_hit %#llx\n",
                        static_cast<unsigned long long>(trace_hash));
        }
        gpl_shared_pipeline = std::move(opt_pipe);
        active_handle.store(static_cast<VkPipeline>(**gpl_shared_pipeline),
                            std::memory_order_release);
        note_subgroup();
        pick_support = sdata;
        pick_modules = modules;
        driver_cache = cache;
        return true;
    }

    const vk::PipelineLayout ready_pipe_layout = V2Ready::PipelineLayout();
    const bool fossilize_warm_fix =
        BbToggle::GplFossilizeWarmHitFix() &&
        ShaderV2::GplSpirvIndexedCache::Global().IsDriverWarmed();
    const u32 vs_sg_resolved =
        pr_desc.vs_subgroup_size.value_or(instance.SubgroupSize(vk::ShaderStageFlagBits::eVertex));
    const u32 fs_sg_resolved =
        has_fs ? fs_desc.fs_subgroup_size.value_or(
                     instance.SubgroupSize(vk::ShaderStageFlagBits::eFragment))
               : 0u;
    const bool pr_canonical_raster =
        gpl_manager.IsEds3PreRasterEnabled() ||
        (pr_key.polygon_mode == vk::PolygonMode::eFill &&
         pr_key.provoking_vertex == vk::ProvokingVertexModeEXT::eFirstVertex &&
         !pr_key.negative_one_to_one && pr_key.depth_clip_enable && !pr_key.depth_clamp_enable);
    const bool pr_fossilize_warmed =
        fossilize_warm_fix && UsesReady() && !has_gs && !has_tcs && !has_tes && !use_aux_tess &&
        pr_key.patch_control_points == 0u && pr_key.layout == ready_pipe_layout &&
        pr_canonical_raster &&
        ShaderV2::GplSpirvIndexedCache::Global().HasWarmedPreRaster(
            stages[kVs]->pgm_hash, vs_stage_state, vs_sg_resolved);
    const bool fs_fossilize_warmed =
        fossilize_warm_fix && has_fs && UsesReady() && fs_key.layout == ready_pipe_layout &&
        fs_key.rasterization_samples == vk::SampleCountFlagBits::e1 &&
        ShaderV2::GplSpirvIndexedCache::Global().HasWarmedFragmentShader(
            stages[kFs]->pgm_hash, fs_stage_state, fs_sg_resolved, fs_key.sample_shading_enable,
            fs_key.has_spec_constants, fs_key.has_spec_constants ? &fs_desc.spec_values : nullptr);

    const bool pr_needs_compile = !gpl_manager.HasPreRaster(pr_key) && !pr_fossilize_warmed;
    const bool fs_needs_compile =
        has_fs && !gpl_manager.HasFragmentShader(fs_key) && !fs_fossilize_warmed;
    if (defer_on_stage_miss && (pr_needs_compile || fs_needs_compile)) {
        if (out_would_miss != nullptr) {
            *out_would_miss = true;
        }
        return false;
    }

    // Record unknown full pipeline state so the next precompile LTO-links it ahead of time.
    if (UsesReady() && has_fs && !is_rect_list && !is_quad_list && !is_multistage) {
        GplPipelineStateEntry rec{};
        rec.vi_key = vi_key;
        rec.pr_key = pr_key;
        rec.vs_pgm_hash = stages[kVs]->pgm_hash;
        rec.vs_stage_state_hash = vs_stage_state;
        rec.vs_subgroup_size = vs_sg_resolved;
        rec.fs_key = fs_key;
        rec.fs_pgm_hash = stages[kFs]->pgm_hash;
        rec.fs_stage_state_hash = fs_stage_state;
        rec.fs_subgroup_size = fs_sg_resolved;
        rec.fs_spec_values = fs_desc.spec_values;
        rec.fo_key = fo_key;
        rec.fo_desc = fo_desc;
        GplPipelineStateCache::Global().RecordPipeline(std::move(rec));
    }

    bool vi_miss = false;
    bool pr_miss = false;
    bool fs_miss = false;
    bool fo_miss = false;
    const vk::Pipeline vi_lib = gpl_manager.GetOrCreateVertexInput(vi_key, cache, &vi_miss);
    const vk::Pipeline pr_lib = gpl_manager.GetOrCreatePreRaster(pr_key, pr_desc, cache, &pr_miss);
    const vk::Pipeline fs_lib = gpl_manager.GetOrCreateFragmentShader(fs_key, fs_desc, cache, &fs_miss);
    const vk::Pipeline fo_lib = gpl_manager.GetOrCreateFragmentOutput(fo_key, fo_desc, cache, &fo_miss);
    const bool real_fs_miss = has_fs && fs_miss;
    const bool pr_real_miss = pr_miss && !pr_fossilize_warmed;
    const bool fs_real_miss = real_fs_miss && !fs_fossilize_warmed;
    if ((pr_real_miss || fs_real_miss) && BbToggle::GplMissDiagEnabled()) [[unlikely]] {
        if (pr_real_miss) {
            ReportRuntimeGplPreRasterMiss(stages[kVs]->pgm_hash, vs_stage_state, pr_key,
                                          pr_desc.vs_subgroup_size, ready_pipe_layout);
        }
        if (fs_real_miss) {
            ReportRuntimeGplFragmentMiss(stages[kFs]->pgm_hash, fs_stage_state, fs_key,
                                         fs_desc, u32(stages[kFs]->mrt_mask),
                                         ready_pipe_layout);
        }
    }

    pipeline = gpl_manager.LinkFast(vi_lib, pr_lib, fs_lib, fo_lib, layout, cache);
    // A real vkCreateGraphicsPipelines link (the optimized-cache hit above returned early).
    // The background LTO link (LinkOptimized) is cache preparation, not this count.
    // Only increment g_bb_compiles / g_bb_compiles_total on an actual shader stage library miss
    // (PreRaster / FragmentShader) not already warmed in DriverPcache via Fossilize, so ~2.8 us
    // LinkFast hits, Fossilize driver-cache restores, and shaderless vi/fo/depth-only state-lib
    // misses do not spam the HUD shader-compile counter.
    if (pr_real_miss || fs_real_miss) {
        ++g_bb_compiles;
        g_bb_compiles_total.fetch_add(1, std::memory_order_relaxed);
    }
    if (trace) {
        std::printf("Pipe trace: gpl_link %#llx vi_miss=%d pr_miss=%d fs_miss=%d "
                    "fo_miss=%d pr_warm=%d fs_warm=%d vs=%016llx:%016llx fs=%016llx:%016llx color_spec=%016llx "
                    "poly=%u provoking=%u depth=%u%u%u samples=%u mrt=%u blend=%016llx\n",
                    static_cast<unsigned long long>(trace_hash), vi_miss, pr_miss, real_fs_miss, fo_miss,
                    pr_fossilize_warmed ? 1 : 0, fs_fossilize_warmed ? 1 : 0,
                    static_cast<unsigned long long>(stages[kVs]->pgm_hash),
                    static_cast<unsigned long long>(vs_stage_state),
                    static_cast<unsigned long long>(has_fs ? stages[kFs]->pgm_hash : 0ull),
                    static_cast<unsigned long long>(fs_stage_state),
                    static_cast<unsigned long long>(fs_key.color_spec_hash),
                    u32(pr_key.polygon_mode), u32(pr_key.provoking_vertex), pr_key.negative_one_to_one,
                    pr_key.depth_clip_enable, pr_key.depth_clamp_enable, u32(num_samples),
                    fo_key.num_color_attachments, static_cast<unsigned long long>(fo_key.blend_hash));
    }
    active_handle.store(static_cast<VkPipeline>(*pipeline), std::memory_order_release);

    note_subgroup();
    SetObjectName(device, *pipeline, "Graphics Pipeline (GPL) {}", GetDebugString());

    if (gpl_manager.RetainsLtoInfo()) {
        gpl_lto_state = std::make_shared<GplLtoState>();
        gpl_manager.EnqueueLtoTask(
            [this, &gpl_manager, lto_state = gpl_lto_state, full_key, vi_lib, pr_lib, fs_lib,
             fo_lib, layout, cache]() {
                vk::UniquePipeline lto_pipe =
                    gpl_manager.LinkOptimized(vi_lib, pr_lib, fs_lib, fo_lib, layout, cache);
                if (!lto_pipe) {
                    return;
                }
                auto shared_opt = std::make_shared<vk::UniquePipeline>(std::move(lto_pipe));
                gpl_manager.StoreOptimized(full_key, shared_opt);
                std::scoped_lock lk{lto_state->mutex};
                if (!lto_state->alive.load(std::memory_order_acquire)) {
                    return;
                }
                gpl_shared_pipeline = std::move(shared_opt);
                vk::UniquePipeline old_pipe = std::move(pipeline);
                active_handle.store(static_cast<VkPipeline>(**gpl_shared_pipeline),
                                    std::memory_order_release);
                const u64 retire_frame = BbStats::gpu_frames.load(std::memory_order_relaxed) + 4;
                gpl_manager.RetirePipeline(std::move(old_pipe), retire_frame);
            });
    }

    pick_support = sdata;
    pick_modules = modules;
    driver_cache = cache;
    return true;
}

vk::Pipeline GraphicsPipeline::GetPickPipeline() const {
    if (pick_pipeline) {
        return *pick_pipeline;
    }
    const vk::Device device = instance.GetDevice();
    const vk::Format pick_format = vk::Format::eR32Uint;

    // Stages: the game's vertex (and tessellation/geometry) modules, the flat ID fragment.
    boost::container::static_vector<vk::PipelineShaderStageCreateInfo, MaxShaderStages> shaders;
    boost::container::static_vector<vk::UniqueShaderModule, 4> owned;
    const auto add_stage = [&](vk::ShaderStageFlagBits stage, vk::ShaderModule module,
                               std::optional<Shader::SwStage> sw_stage = std::nullopt) {
        if (module == nullptr) {
            return;
        }
        const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo* wave_info =
            Pipelines::WaveSize(instance, stage);
        if (sw_stage.has_value()) {
            const u32 s = u32(*sw_stage);
            if ((key.v2_stages & (1u << s)) != 0 &&
                ShaderV2::IsWave32ModuleKey(key.stage_hashes[s]) &&
                instance.CanAutoWave32(stage)) {
                wave_info = &Pipelines::Wave32;
            }
        }
        shaders.push_back({
            .pNext = wave_info,
            .stage = stage,
            .module = module,
            .pName = "main",
        });
    };
    owned.push_back(Check(device.createShaderModuleUnique({
        .codeSize = sizeof(PICK_ID_FRAG),
        .pCode = PICK_ID_FRAG,
    })));
    add_stage(vk::ShaderStageFlagBits::eVertex, pick_modules[u32(Shader::SwStage::Vertex)],
              Shader::SwStage::Vertex);
    add_stage(vk::ShaderStageFlagBits::eGeometry, pick_modules[u32(Shader::SwStage::Geometry)],
              Shader::SwStage::Geometry);
    vk::ShaderModule tcs = pick_modules[u32(Shader::SwStage::TessellationControl)];
    vk::ShaderModule tes = pick_modules[u32(Shader::SwStage::TessellationEval)];
    const bool has_game_tcs = tcs != nullptr;
    const bool has_game_tes = tes != nullptr;
    const bool patch = key.prim_type == Gcn::PrimitiveType::RectList ||
                       key.prim_type == Gcn::PrimitiveType::QuadList;
    if (!tcs && patch) {
        owned.push_back(vk::UniqueShaderModule{CompileSPV(pick_support.tcs, device)});
        tcs = *owned.back();
    }
    if (!tes && patch) {
        owned.push_back(vk::UniqueShaderModule{CompileSPV(pick_support.tes, device)});
        tes = *owned.back();
    }
    add_stage(vk::ShaderStageFlagBits::eTessellationControl, tcs,
              has_game_tcs ? std::optional{Shader::SwStage::TessellationControl} : std::nullopt);
    add_stage(vk::ShaderStageFlagBits::eTessellationEvaluation, tes,
              has_game_tes ? std::optional{Shader::SwStage::TessellationEval} : std::nullopt);
    add_stage(vk::ShaderStageFlagBits::eFragment, *owned.front());

    if (shaders.empty() || !pick_modules[u32(Shader::SwStage::Vertex)]) {
        return {};
    }

    vk::PipelineVertexInputDivisorStateCreateInfo divisor_state{};
    vk::PipelineVertexInputStateCreateInfo vertex_input{};
    FillVertexInput(pick_support, divisor_state, vertex_input);
    const vk::PipelineInputAssemblyStateCreateInfo input_assembly{
        .topology = GcnToVk::PrimitiveType(key.prim_type),
    };
    const bool is_rect_list = key.prim_type == Gcn::PrimitiveType::RectList;
    const bool is_quad_list = key.prim_type == Gcn::PrimitiveType::QuadList;
    const vk::PipelineTessellationStateCreateInfo tessellation_state{
        .patchControlPoints = is_rect_list ? 3U : (is_quad_list ? 4U : key.patch_control_points),
    };
    RasterChain raster_chain = MakeRasterChain(instance, key);
    const vk::PipelineViewportDepthClipControlCreateInfoEXT clip_control{
        .negativeOneToOne = key.clip_space == Gcn::ClipSpace::MinusWToW,
    };
    const vk::PipelineViewportStateCreateInfo viewport_info{
        .pNext = instance.IsDepthClipControlSupported() ? &clip_control : nullptr,
    };
    auto dynamic_states = DynamicStates(instance, !pick_support.vertex_bindings.empty());
    dynamic_states.erase(std::remove(dynamic_states.begin(), dynamic_states.end(),
                                     vk::DynamicState::eColorWriteMaskEXT),
                         dynamic_states.end());
    const vk::PipelineDynamicStateCreateInfo dynamic_info{
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    const vk::PipelineMultisampleStateCreateInfo multisampling{
        .rasterizationSamples = vk::SampleCountFlagBits::e1,
    };
    const vk::PipelineColorBlendAttachmentState attachment{
        .blendEnable = false,
        .colorWriteMask = vk::ColorComponentFlagBits::eA | vk::ColorComponentFlagBits::eB |
                          vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eR,
    };
    vk::PipelineColorBlendStateCreateInfo pick_blend_info{};
    pick_blend_info.logicOpEnable = false;
    pick_blend_info.attachmentCount = 1;
    pick_blend_info.pAttachments = &attachment;
    constexpr vk::PipelineDepthStencilStateCreateInfo depth_stencil_info{};
    // The ID pass shares the game's depth attachment (the equality test keeps the replayed draw
    // to the pixels the real draw wrote); its format is the pipeline key's.
    const vk::Format pick_depth_format =
        key.z_format != Gcn::DepthBuffer::ZFormat::Invalid
            ? instance.GetSupportedFormat(GcnToVk::DepthFormat(key.z_format, key.stencil_format),
                                          vk::FormatFeatureFlagBits2::eDepthStencilAttachment)
            : vk::Format::eUndefined;
    vk::PipelineRenderingCreateInfo pick_rendering_info{};
    pick_rendering_info.colorAttachmentCount = 1;
    pick_rendering_info.pColorAttachmentFormats = &pick_format;
    pick_rendering_info.depthAttachmentFormat = pick_depth_format;
    pick_rendering_info.stencilAttachmentFormat =
        key.stencil_format != Gcn::DepthBuffer::StencilFormat::Invalid ? pick_depth_format
                                                                      : vk::Format::eUndefined;
    vk::GraphicsPipelineCreateInfo pick_ci{};
    pick_ci.pNext = &pick_rendering_info;
    pick_ci.stageCount = static_cast<u32>(shaders.size());
    pick_ci.pStages = shaders.data();
    pick_ci.pVertexInputState =
        !instance.IsVertexInputDynamicState() ? &vertex_input : nullptr;
    pick_ci.pInputAssemblyState = &input_assembly;
    pick_ci.pTessellationState = &tessellation_state;
    pick_ci.pViewportState = &viewport_info;
    pick_ci.pRasterizationState = &raster_chain.get();
    pick_ci.pMultisampleState = &multisampling;
    pick_ci.pDepthStencilState =
        !instance.IsExtendedDynamicState3Supported() ? &depth_stencil_info : nullptr;
    pick_ci.pColorBlendState = &pick_blend_info;
    pick_ci.pDynamicState = &dynamic_info;
    pick_ci.layout = GetLayout();
    DriverPcache::PipelineCreateLock cache_lock{instance.IsValidationEnabled()};
    auto [result, created] = device.createGraphicsPipelineUnique(driver_cache, pick_ci);
    if (result != vk::Result::eSuccess) {
        std::printf("Frame picker: pipeline for %s refused: %s\n", GetDebugString().c_str(),
                    vk::to_string(result).c_str());
        return {};
    }
    pick_pipeline = std::move(created);
    SetObjectName(device, *pick_pipeline, "Pick Pipeline {}", GetDebugString());
    return *pick_pipeline;
}

GraphicsPipeline::~GraphicsPipeline() {
    if (gpl_lto_state) {
        std::scoped_lock lk{gpl_lto_state->mutex};
        gpl_lto_state->alive.store(false, std::memory_order_release);
    }
}

template <typename Attr, typename Bind>
void GraphicsPipeline::GetVertexInputs(
    VertexInputs<Attr>& attribute_list, VertexInputs<Bind>& binding_list,
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT>& divisor_list,
    VertexInputs<Gcn::Buffer>& sharp_list, u32 rate0, u32 rate1,
    std::span<const Gcn::Buffer> available_sharps) const {
    using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
    if (!fetch_shader.has_value() || fetch_shader->attributes.empty()) {
        return;
    }
    const auto& vertex_stage = GetStage(Shader::SwStage::Vertex);
    const bool given = available_sharps.size() == fetch_shader->attributes.size();
    for (u32 index = 0; const auto& attrib : fetch_shader->attributes) {
        const auto step_rate = attrib.GetStepRate();
        const auto buffer = given ? available_sharps[index] : attrib.GetSharp(vertex_stage);
        ++index;
        // An impossible format is a V# read while the game rewrote it (seen with BBSC on,
        // 2026-10-14: data format 9 with number format 7): a float format for this draw instead
        // of ending the session.
        vk::Format format = GcnToVk::TrySurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
        if (format == vk::Format::eUndefined) {
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 4) {
                LOG_WARNING(Render_Vulkan, "vertex attribute {} with data format {} and number "
                            "format {}: read as 32-bit floats", attrib.semantic,
                            u32(buffer.GetDataFmt()), u32(buffer.GetNumberFmt()));
            }
            format = vk::Format::eR32G32B32A32Sfloat;
        }
        attribute_list.push_back(Attr{
            .location = attrib.semantic,
            .binding = attrib.semantic,
            .format = format,
            .offset = 0,
        });
        Bind binding{};
        binding.binding = attrib.semantic;
        binding.stride = buffer.GetStride();
        if (step_rate == InstanceIdType::None) {
            binding.inputRate = vk::VertexInputRate::eVertex;
        } else {
            binding.inputRate = vk::VertexInputRate::eInstance;
        }
        binding_list.push_back(binding);
        const u32 divisor = step_rate == InstanceIdType::OverStepRate0   ? rate0
                            : step_rate == InstanceIdType::OverStepRate1 ? rate1
                                                                         : 1;
        if constexpr (std::is_same_v<Bind, vk::VertexInputBindingDescription2EXT>) {
            binding_list.back().divisor = divisor;
        } else if (step_rate != InstanceIdType::None) {
            divisor_list.push_back({.binding = attrib.semantic, .divisor = divisor});
        }
        sharp_list.emplace_back(buffer);
    }
}

template void GraphicsPipeline::GetVertexInputs(
    VertexInputs<vk::VertexInputAttributeDescription>&,
    VertexInputs<vk::VertexInputBindingDescription>&,
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT>&, VertexInputs<Gcn::Buffer>&, u32,
    u32, std::span<const Gcn::Buffer>) const;
template void GraphicsPipeline::GetVertexInputs(
    VertexInputs<vk::VertexInputAttributeDescription2EXT>&,
    VertexInputs<vk::VertexInputBindingDescription2EXT>&,
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT>&, VertexInputs<Gcn::Buffer>&, u32,
    u32, std::span<const Gcn::Buffer>) const;

} // namespace Vulkan
