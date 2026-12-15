// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, render targets: special passes (fast clear elimination, resolve, depth
// copies), target lookup, the render pass (BeginRendering) and the UI placement.

#include <bit>
#include <vulkan/vulkan_format_traits.hpp>
#include "gnm_lib/bbport_gnm_objects.h"
#include "render/game_vk_recorder.h"
#include "render/settled_census.h"
#include "render/game_vk_dirty_cache.h"
#include "render/raster_internal.h"
#include "render/v2_jitter_shader.h"
#include "render/rate_limit.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "render/skip_census.h"
#include "render/vk_game_secondaries.h"
#include "shim/bb_env.h"
#include "upscale/upscaler_hints.h"
#include "upscale/v2_camera_tracker.h"

namespace Vulkan {

namespace {

/// A depth attachment's description must name a depth image: RADV 26.3.0's binning divides by
/// the depth bytes per pixel, so a colour view bound as depth (R8G8B8A8) is a SIGFPE. Counted;
/// the rate-limited report names what the bad description held.
std::atomic<u64> non_depth_attachments{0};

bool DescribesDepthTarget(const VideoCore::TextureCache::ImageDesc& bine_desc) {
    const vk::Format bine_format = bine_desc.view_info.format;
    return bine_desc.type == VideoCore::TextureCache::BindingType::DepthTarget &&
           (vk::hasDepthComponent(bine_format) || vk::hasStencilComponent(bine_format));
}

/// What a draw is: a draw, nothing, or a pass the color/depth control registers ask for.
enum class DrawPass {
    Draw,
    Skip,               ///< FMask decompression (nothing to do), or no primitive type
    EliminateFastClear, ///< CB_COLOR_CONTROL.MODE: writes the fast clear color
    Resolve,            ///< MRT0 resolved into MRT1
    DepthStencilCopy,   ///< no color, forced dirty/valid depth or stencil to another surface
};

struct DrawPassInfo {
    DrawPass pass;
    bool depth_copy = false;
    bool stencil_copy = false;
};

DrawPassInfo DrawPassOf(const Gcn::Regs& bine_regs) {
    using Mode = Gcn::ColorControl::OperationMode;
    switch (bine_regs.color_control.mode) {
    case Mode::EliminateFastClear:
        return {DrawPass::EliminateFastClear};
    case Mode::FmaskDecompress:
        return {DrawPass::Skip};
    case Mode::Resolve:
        return {DrawPass::Resolve};
    default:
        break;
    }
    if (bine_regs.primitive_type == Gcn::PrimitiveType::None) {
        return {DrawPass::Skip};
    }
    // Games copy one depth/stencil surface to another with color off and the forced dirty and
    // valid bits, without a pixel shader: the copy is done here.
    const auto& bine_db = bine_regs.depth_buffer;
    const auto& bine_force = bine_regs.depth_render_override;
    const bool bine_depthCopy = bine_force.force_z_dirty && bine_force.force_z_valid && bine_db.DepthValid() &&
                            bine_db.DepthWriteValid() && bine_db.DepthAddress() != bine_db.DepthWriteAddress();
    const bool bine_stencilCopy = bine_force.force_stencil_dirty && bine_force.force_stencil_valid &&
                              bine_db.StencilValid() && bine_db.StencilWriteValid() &&
                              bine_db.StencilAddress() != bine_db.StencilWriteAddress();
    if (bine_regs.color_control.mode == Mode::Disable && (bine_depthCopy || bine_stencilCopy)) {
        return {DrawPass::DepthStencilCopy, bine_depthCopy, bine_stencilCopy};
    }
    return {DrawPass::Draw};
}

struct UiPrimaryTextureInfo {
    bool has_texture = false;
    bool known = true;
    u32 width = 0;
    u32 height = 0;
    VAddr address = 0;
};

/// Resolves the live PS sampled image dimensions for UI edge-stretch gating.
/// On Ready pipelines `PipelineCache::TryReadySelection` updates `ps->user_data` without
/// calling `RefreshFlatBuf()`, so reading `ps->images[0].GetSharp(*ps)` would inspect stale
/// `flattened_ud_buf` from an earlier draw (stretching full-screen 2048px title art on non-16:9).
UiPrimaryTextureInfo ResolveUiPrimaryTexture(const GraphicsPipeline* bine_pipeline,
                                             const Shader::Info* bine_ps) noexcept {
    UiPrimaryTextureInfo out{};
    if (bine_pipeline == nullptr || bine_ps == nullptr) {
        return out;
    }
    if (BB_ENV_CACHED_BOOL("BB_D1_UI_EDGE_STRETCH_FIX", true) && bine_pipeline->UsesReady()) {
        const auto descs = bine_pipeline->V2Descriptors(u32(Shader::SwStage::Fragment));
        const auto ud = bine_ps->UserData();
        bool found_sampled = false;
        for (const auto& desc : descs) {
            if (desc.kind != ShaderV2::DescriptorKind::SampledImage) {
                continue;
            }
            found_sampled = true;
            out.has_texture = true;
            std::array<u32, 8> dwords{};
            if (!V2BindTables::Resolve(desc, ud, dwords)) {
                out.known = false;
                return out;
            }
            Gcn::Image tex{};
            static_assert(sizeof(tex) == sizeof(dwords));
            std::memcpy(&tex, dwords.data(), sizeof(tex));
            if (!tex.Valid()) {
                continue;
            }
            const u32 w = u32(tex.width) + 1u;
            const u32 h = u32(tex.height) + 1u;
            if (out.width == 0u || w >= 2048u || h >= 2048u) {
                out.width = w;
                out.height = h;
                out.address = tex.Address();
            }
            if (w >= 2048u || h >= 2048u) {
                out.known = true;
                return out;
            }
        }
        if (found_sampled) {
            return out;
        }
        if (!bine_ps->images.empty()) {
            out.has_texture = true;
            out.known = false;
            return out;
        }
        return out;
    }
    if (!bine_ps->images.empty()) {
        out.has_texture = true;
        const auto bine_texture = bine_ps->images[0].GetSharp(*bine_ps);
        out.width = u32(bine_texture.width) + 1u;
        out.height = u32(bine_texture.height) + 1u;
        out.address = bine_texture.Address();
    }
    return out;
}

} // namespace

bool Rasterizer::FilterDrawPasses() const {
    return DrawPassOf(Regs()).pass == DrawPass::Draw;
}

bool Rasterizer::FilterDraw() {
    const auto bine_info = DrawPassOf(Regs());
    switch (bine_info.pass) {
    case DrawPass::Draw:
        return true;
    case DrawPass::Skip:
        SkipCensus::NoteOp(SkipCensus::Op::Skip);
        break;
    case DrawPass::EliminateFastClear:
        SkipCensus::NoteOp(SkipCensus::Op::FastClear);
        EliminateFastClear();
        break;
    case DrawPass::Resolve:
        SkipCensus::NoteOp(SkipCensus::Op::Resolve);
        Resolve();
        break;
    case DrawPass::DepthStencilCopy:
        SkipCensus::NoteOp(SkipCensus::Op::DepthCopy);
        DepthStencilCopy(bine_info.depth_copy, bine_info.stencil_copy);
        break;
    }
    return false;
}

template <typename... Parts>
VideoCore::ImageId Rasterizer::FindTargetMemoized(VideoCore::TextureCache::ImageDesc& bine_desc,
                                                  LastTarget& bine_last, auto&& bine_makeDesc,
                                                  const Parts&... bine_parts) {
    static_assert((sizeof(Parts) + ...) <= 256, "target memo key too large");
    std::array<u8, 256> bine_key{};
    u32 bine_keySize = 0;
    const auto bine_append = [&](const auto& bine_part) {
        std::memcpy(bine_key.data() + bine_keySize, &bine_part, sizeof(bine_part));
        bine_keySize += sizeof(bine_part);
    };
    (bine_append(bine_parts), ...);
    const u64 bine_generation = texture_cache.RegistryGeneration();
    const bool bine_memoEnabled = !BbToggle::Disabled(BbToggle::TextureBindingMemo);
    if (bine_memoEnabled && bine_last.generation == bine_generation && bine_last.key_size == bine_keySize &&
        std::memcmp(bine_last.key.data(), bine_key.data(), bine_keySize) == 0) {
        texture_cache.MarkFound(bine_last.image_id);
        return bine_last.image_id;
    }
    const auto bine_remember = [&](VideoCore::ImageId bine_imageId) {
        bine_last.key = bine_key;
        bine_last.key_size = bine_keySize;
        bine_last.generation = bine_generation;
        bine_last.image_id = bine_imageId;
    };
    u64 bine_hash = 0xCBF29CE484222325ull;
    for (u32 bine_i = 0; bine_i < bine_keySize; bine_i += 8) {
        u64 bine_word;
        std::memcpy(&bine_word, bine_key.data() + bine_i, 8);
        bine_hash = (bine_hash ^ bine_word) * 0x100000001B3ull;
        bine_hash ^= bine_hash >> 29;
    }
    auto& bine_memo = target_memo[bine_hash % target_memo.size()];
    if (bine_memo.generation == bine_generation && bine_memo.key_size == bine_keySize &&
        std::memcmp(bine_memo.key.data(), bine_key.data(), bine_keySize) == 0 && bine_memoEnabled) {
        bine_desc = bine_memo.desc;
        texture_cache.MarkFound(bine_memo.image_id);
        bine_remember(bine_memo.image_id);
        return bine_memo.image_id;
    }
    bine_makeDesc();
    const VideoCore::ImageId bine_imageId = texture_cache.FindImage(bine_desc);
    if (bine_generation == texture_cache.RegistryGeneration()) {
        bine_memo.key = bine_key;
        bine_memo.key_size = bine_keySize;
        bine_memo.generation = bine_generation;
        bine_memo.image_id = bine_imageId;
        bine_memo.desc = bine_desc;
        bine_remember(bine_imageId);
    } else {
        bine_last.generation = ~0ULL;
    }
    return bine_imageId;
}

void Rasterizer::ResolveTargetsFull(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx) {
    auto& bine_cbDescs = bine_ctx.cb_descs;
    auto& bine_dbDesc = bine_ctx.db_desc;
    auto& bine_boundImages = bine_ctx.bound_images;
    // Prefetch render targets to handle overlaps with bound textures (e.g. mipgen)
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    const auto& bine_regs = Regs();

    const bool bine_skipCbBinding =
        bine_regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const bool bine_keepTmaskZero =
        GameVkDirect::TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported();
    const s32 bine_numMrt = std::bit_width(bine_key.mrt_mask);
    for (s32 bine_cb = bine_numMrt; bine_cb < s32(Gcn::NUM_COLOR_BUFFERS); ++bine_cb) {
        bine_cbDescs[bine_cb].first = {};
    }
    for (s32 bine_cb = 0; bine_cb < bine_numMrt; ++bine_cb) {
        auto& [image_id, desc] = bine_cbDescs[bine_cb];
        const auto& bine_colBuf = bine_regs.color_buffers[bine_cb];
        const u32 bine_targetMask = bine_regs.color_target_mask.GetMask(bine_cb);
        if (bine_skipCbBinding || !bine_colBuf ||
            (!bine_keepTmaskZero && !bine_targetMask) ||
            (bine_key.mrt_mask & (1 << bine_cb)) == 0) {
            image_id = {};
            continue;
        }
        if (BbGnmObjects::Enabled() && bine_targetMask != 0) {
            BbGnmObjects::NoteColorTarget(bine_colBuf.Address());
        }
        const auto& bine_hint = CbExtent(bine_cb);
        const u32 bine_tag = 1;
        image_id = bine_boundImages.emplace_back(FindTargetMemoized(
            desc, W().last_targets[bine_cb], [&] { std::construct_at(&desc, bine_colBuf, bine_hint); }, bine_tag,
            bine_colBuf, bine_hint));
        auto& bine_image = texture_cache.GetImage(image_id);
        if (bine_targetMask == 0 && instance.HasDynamicRenderingUnusedAttachments() &&
            (bine_image.BindingState().is_bound || bine_image.BindingState().force_general)) {
            image_id = {};
            bine_boundImages.pop_back();
            continue;
        }
        bine_image.BindingState().is_target = 1u;
        if (bine_targetMask != 0) {
            V2Ready::NoteWrittenTarget(image_id, bine_image.image_uid);
        }
    }

    if ((bine_regs.depth_control.depth_enable && bine_regs.depth_buffer.DepthValid()) ||
        (bine_regs.depth_control.stencil_enable && bine_regs.depth_buffer.StencilValid())) {
        if (BbGnmObjects::Enabled() && bine_regs.depth_control.depth_enable &&
            bine_regs.depth_buffer.DepthValid()) {
            BbGnmObjects::NoteDepthTarget(bine_regs.depth_buffer.DepthAddress());
        }
        const auto bine_htileAddress = bine_regs.depth_htile_data_base.GetAddress();
        const auto& bine_hint = DbExtent();
        auto& [image_id, desc] = bine_dbDesc;
        const u32 bine_tag = 2;
        image_id = bine_boundImages.emplace_back(FindTargetMemoized(
            desc, W().last_targets[Gcn::NUM_COLOR_BUFFERS],
            [&] {
                std::construct_at(&desc, bine_regs.depth_buffer, bine_regs.depth_view, bine_regs.depth_control,
                                  bine_htileAddress, bine_hint);
            },
            bine_tag, bine_regs.depth_buffer, bine_regs.depth_view, bine_regs.depth_control, bine_htileAddress, bine_hint));
        auto& bine_image = texture_cache.GetImage(image_id);
        bine_image.BindingState().is_target = 1u;
        if (bine_regs.depth_control.depth_write_enable ||
            (bine_image.info.props.has_stencil && GameVkDirect::EffectiveStencilWrites(bine_regs))) {
            V2Ready::NoteWrittenTarget(image_id, bine_image.image_uid);
        }
    } else {
        bine_dbDesc.first = {};
    }
}

void Rasterizer::ApplyTargetHints(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx) {
    auto& bine_cbDescs = bine_ctx.cb_descs;
    auto& bine_dbDesc = bine_ctx.db_desc;
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    const auto& bine_regs = Regs();
    // bbport: the G-buffer pass (5+ color targets) holds the scene depth, and its constants the
    // main camera (shadow passes bind the same layout with the light's camera).
    gbuffer_draw = camera_motion->Enabled() && std::popcount(bine_key.mrt_mask) >= 5 && bine_dbDesc.first;
    v2_motion = {};
    universal_camera_draw = false;
    if (gbuffer_draw) {
        const auto& bine_vp = bine_regs.viewports[0];
        camera_motion->OnGBufferPass(bine_dbDesc.first, bine_vp.xscale < 0.0f ? -1.0f : 1.0f,
                                     bine_vp.yscale < 0.0f ? -1.0f : 1.0f);
        if (!bine_regs.IsClipDisabled() && bine_regs.viewport_control.xscale_enable &&
            bine_regs.viewport_control.yscale_enable && bine_vp.xscale != 0.0f &&
            bine_vp.yscale != 0.0f) {
            b_scene_jitter.gbuffer_vp_scale = {bine_vp.xscale, bine_vp.yscale};
        }
    }
    // BB_V2_UNIVERSAL_CAMERA: =verify reads the plan's camera in the same G-buffer draws as the
    // constants'; =1 where no game constants were seen, in any pass with a color target and a
    // depth target whose v2 vertex program has a camera in its plan (NoteV2Motion decides the
    // scene by the target's shape).
    if (bine_dbDesc.first && camera_motion->Enabled()) {
        const auto bine_mode = V2Camera::GetMode();
        if (bine_mode == V2Camera::Mode::Verify) {
            universal_camera_draw = gbuffer_draw;
        } else if (bine_mode == V2Camera::Mode::On && !camera_motion->LegacyCameraSeen() &&
                   std::popcount(bine_key.mrt_mask) >= 1 &&
                   (!V2JitterShader::Enabled() || !camera_motion->HasPassCamera())) {
            const auto* bine_plan = bine_pipeline->V2MotionPlan(u32(Shader::SwStage::Vertex));
            universal_camera_draw = bine_plan != nullptr && bine_plan->Valid();
        }
        if (universal_camera_draw) {
            const auto& bine_vp = bine_regs.viewports[0];
            universal_depth = bine_dbDesc.first;
            universal_x_sign = bine_vp.xscale < 0.0f ? -1.0f : 1.0f;
            universal_y_sign = bine_vp.yscale < 0.0f ? -1.0f : 1.0f;
        }
    }
    // The upscaler follows the frame in order: not from a pass worker (BB_EXP_POOL_BEFORE_SCENE
    // hands it the passes before the scene colour, where it has nothing to do).
    const bool bine_in_order = InOrder();
    if (upscaler->Enabled() && bine_in_order && bine_cbDescs[0].first) {
        upscaler->OnColorTarget(bine_cbDescs[0].first);
    }
    // bbport: scene color: a full-size RGBA16F target drawn with the scene depth.
    if (upscaler->Enabled() && bine_in_order && bine_dbDesc.first &&
        bine_dbDesc.first == camera_motion->Depth() &&
        bine_cbDescs[0].first && std::popcount(bine_key.mrt_mask) <= 2) {
        const auto& bine_color = texture_cache.GetImage(bine_cbDescs[0].first);
        const auto& bine_depth = texture_cache.GetImage(bine_dbDesc.first);
        if (bine_color.info.pixel_format == vk::Format::eR16G16B16A16Sfloat &&
            bine_color.info.size.width == bine_depth.info.size.width &&
            bine_color.info.size.height == bine_depth.info.size.height) {
            upscaler->OnSceneColor(bine_cbDescs[0].first);
            // Blended geometry without depth writes (not full-screen passes): transparents and
            // effects start. Blended layers writing depth (decals, wet/blood ground) are
            // surfaces and stay in the history. A v2 draw also says what its programs are
            // (sky, full-screen pass, translucent material); otherwise the draw's size decides.
            switch (UpscalerHints::ClassifySceneDraw(
                bine_pipeline->V2Upscale(u32(Shader::SwStage::Vertex)),
                bine_pipeline->V2Upscale(u32(Shader::SwStage::Fragment)),
                {.blend = bine_regs.blend_control[0].enable &&
                          !bine_regs.color_buffers[0].info.blend_bypass,
                 .depth_write = bine_regs.depth_control.depth_write_enable,
                 .small_draw =
                     bine_regs.num_indices <= 6 && bine_regs.num_instances.NumInstances() <= 1})) {
            case UpscalerHints::SceneDraw::Blended:
                upscaler->OnBlendedSceneDraw();
                break;
            case UpscalerHints::SceneDraw::Composite:
                // A full-screen pass over the scene (the fog composite): the transparents are in.
                upscaler->OnSceneComposite();
                break;
            case UpscalerHints::SceneDraw::None:
                break;
            }
        }
    }
}

void Rasterizer::PrepareRenderState(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx) {
    BB_SECTION(PrepareRenderState);
    UpscalerHints::NoteDraw(bine_pipeline->V2Upscale(u32(Shader::SwStage::Vertex)),
                            bine_pipeline->V2Upscale(u32(Shader::SwStage::Fragment)));
    const auto& bine_regs = Regs();
    if (bine_regs.color_control.degamma_enable) {
        static RateLimitedLog bine_report{std::chrono::seconds{10}};
        LOG_WARNING_RATE(bine_report, Render_Vulkan, "Color buffers require gamma correction");
    }
    W().fast_pass_hit = false;
    W().closed_pass_hit = nullptr;
    if (!TryFastPassTargets(bine_pipeline, bine_ctx) &&
        !TryClosedPassTargets(bine_pipeline, bine_ctx)) {
        // BB_VK_GAME_SECONDARIES: the full resolution binds attachments, transits layouts and may
        // clear or upload — host state a RENDER_PASS_CONTINUE secondary cannot carry and the
        // inline replay still needs. A captured draw must begin from the memoized state the
        // opening draw left; refuse before any of it runs.
        if (scheduler.InSecondary()) {
            scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::PassBegin);
            return;
        }
        ResolveTargetsFull(bine_pipeline, bine_ctx);
    }
    ApplyTargetHints(bine_pipeline, bine_ctx);
}

bool Rasterizer::TryFastPassTargets(const GraphicsPipeline* bine_pipeline,
                                    DrawBindingContext& bine_ctx) {
    const auto bine_mode = PassTargetFastPath::GetMode();
    if (bine_mode == PassTargetFastPath::Mode::Off || !W().pass_target_snap || !W().begin_memo.valid ||
        BbToggle::Disabled(BbToggle::RenderStateMemo) ||
        BbToggle::Disabled(BbToggle::TextureBindingMemo) || FrameCapture::Active() ||
        BbGnmObjects::Enabled() || draw_split_verify) {
        return false;
    }
    const auto& bine_regs = Regs();
    if (bine_regs.color_control.degamma_enable || !scheduler.IsRenderingWith(W().begin_memo.state)) {
        return false;
    }
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> bine_cbExtent;
    for (u32 bine_cb = 0; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_cbExtent[bine_cb] = CbExtent(bine_cb);
    }
    const bool bine_keepTmaskZero =
        GameVkDirect::TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported();
    if (!PassTargetFastPath::Matches(
            W().pass_target_snap->key, bine_regs, bine_key.mrt_mask, bine_key.num_samples,
            bine_key.color_samples, bine_key.motion_vectors, bine_cbExtent, DbExtent(),
            texture_cache.RegistryGeneration(), scene_started, upscaler->Enabled(),
            upscaler->RasterScaling(), upscaler->RedirectState(), inf_taa_fsr->RedirectState(),
            static_cast<u8>(V2Camera::GetMode()), W().begin_memo_epoch, bine_keepTmaskZero)) {
        return false;
    }

    const auto& bine_snap = *W().pass_target_snap;
    auto& bine_cbDescs = bine_ctx.cb_descs;
    auto& bine_dbDesc = bine_ctx.db_desc;
    auto& bine_boundImages = bine_ctx.bound_images;
    const u32 bine_numColor = std::bit_width(bine_key.mrt_mask);
    const bool bine_skipCbBinding =
        bine_regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        const auto& bine_colBuf = bine_regs.color_buffers[bine_cb];
        const u32 bine_targetMask = bine_regs.color_target_mask.GetMask(bine_cb);
        if (bine_keepTmaskZero && !bine_skipCbBinding && bine_colBuf && bine_targetMask != 0 &&
            (bine_key.mrt_mask & (1u << bine_cb)) != 0 && !bine_snap.cb_ids[bine_cb]) {
            return false;
        }
    }
    for (u32 bine_cb = bine_numColor; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_cbDescs[bine_cb].first = {};
    }
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        auto& bine_imageId = bine_cbDescs[bine_cb].first;
        const auto& bine_colBuf = bine_regs.color_buffers[bine_cb];
        const u32 bine_targetMask = bine_regs.color_target_mask.GetMask(bine_cb);
        const bool bine_active = !bine_skipCbBinding && bine_colBuf &&
                                 (bine_keepTmaskZero || bine_targetMask) &&
                                 (bine_key.mrt_mask & (1u << bine_cb));
        bine_imageId = bine_active ? bine_snap.cb_ids[bine_cb] : VideoCore::ImageId{};
        if (bine_active && bine_imageId) {
            auto& bine_img = texture_cache.GetImage(bine_imageId);
            if (bine_targetMask == 0 && instance.HasDynamicRenderingUnusedAttachments() &&
                (bine_img.BindingState().is_bound || bine_img.BindingState().force_general)) {
                bine_imageId = {};
                continue;
            }
            bine_boundImages.emplace_back(bine_imageId);
            texture_cache.MarkFound(bine_imageId);
            bine_img.BindingState().is_target = 1u;
            if (bine_targetMask != 0) {
                V2Ready::NoteWrittenTarget(bine_imageId, bine_img.image_uid);
            }
        }
    }
    const bool bine_hasDepth =
        (bine_regs.depth_control.depth_enable && bine_regs.depth_buffer.DepthValid()) ||
        (bine_regs.depth_control.stencil_enable && bine_regs.depth_buffer.StencilValid());
    if (bine_hasDepth) {
        bine_dbDesc.first = bine_snap.db_id;
        bine_boundImages.emplace_back(bine_dbDesc.first);
        if (bine_dbDesc.first) {
            texture_cache.MarkFound(bine_dbDesc.first);
            auto& db_img = texture_cache.GetImage(bine_dbDesc.first);
            db_img.BindingState().is_target = 1u;
            if (bine_regs.depth_control.depth_write_enable ||
                (db_img.info.props.has_stencil &&
                 GameVkDirect::EffectiveStencilWrites(bine_regs))) {
                V2Ready::NoteWrittenTarget(bine_dbDesc.first, db_img.image_uid);
            }
        }
    } else {
        bine_dbDesc.first = {};
    }
    W().fast_pass_hit = true;

    // BB_FAST_PASS_TARGETS=verify: the full lookup runs too and the ids (and the views of the
    // active targets) must agree; the full result stays in the context.
    if (bine_mode == PassTargetFastPath::Mode::Verify) {
        static u64 bine_checked = 0, bine_bad = 0;
        const auto bine_savedIds = bine_snap.cb_ids;
        const auto bine_savedDescs = bine_snap.cb_descs;
        const auto bine_savedDbId = bine_snap.db_id;
        const auto bine_savedDbDesc = bine_snap.db_desc;
        ResolveTargetsFull(bine_pipeline, bine_ctx);
        bool bine_same = true;
        for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
            bine_same = bine_same && bine_cbDescs[bine_cb].first == bine_savedIds[bine_cb];
            if (bine_savedIds[bine_cb]) {
                bine_same = bine_same &&
                            bine_cbDescs[bine_cb].second.view_info == bine_savedDescs[bine_cb].view_info;
            }
        }
        bine_same = bine_same && bine_dbDesc.first == bine_savedDbId;
        if (bine_savedDbId) {
            bine_same = bine_same && bine_dbDesc.second.view_info == bine_savedDbDesc.view_info;
        }
        ++bine_checked;
        if (!bine_same) {
            ++bine_bad;
            W().fast_pass_hit = false;
            if (bine_bad <= 8) {
                std::fprintf(stderr,
                             "BB_FAST_PASS_TARGETS=verify: mismatch (cols %u/%u, depth %u/%u)\n",
                             unsigned(bine_cbDescs[0].first.index),
                             unsigned(bine_savedIds[0].index),
                             unsigned(bine_dbDesc.first.index), unsigned(bine_savedDbId.index));
            }
        }
        if ((bine_checked & 0xFFFF) == 0) {
            std::printf("Pass targets fast path verify: %llu hits checked, %llu mismatches\n",
                        static_cast<unsigned long long>(bine_checked),
                        static_cast<unsigned long long>(bine_bad));
        }
    }
    return W().fast_pass_hit;
}

bool Rasterizer::TryClosedPassTargets(const GraphicsPipeline* bine_pipeline,
                                      DrawBindingContext& bine_ctx) {
    if (!GameVkDirect::ExecOptEnabled() ||
        PassTargetFastPath::GetMode() != PassTargetFastPath::Mode::On ||
        !W().closed_pass_memo || scheduler.InSecondary() ||
        BbToggle::Disabled(BbToggle::RenderStateMemo) ||
        BbToggle::Disabled(BbToggle::TextureBindingMemo) || FrameCapture::Active() ||
        BbGnmObjects::Enabled() || draw_split_verify) {
        return false;
    }
    const auto& bine_regs = Regs();
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    if (bine_regs.color_control.degamma_enable ||
        bine_regs.depth_render_control.depth_clear_enable ||
        bine_regs.depth_render_control.stencil_clear_enable || bine_key.motion_vectors ||
        std::popcount(bine_key.mrt_mask) >= 5) {
        return false;
    }
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> bine_cbExtent;
    for (u32 bine_cb = 0; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_cbExtent[bine_cb] = CbExtent(bine_cb);
    }
    const bool bine_keepTmaskZero =
        GameVkDirect::TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported();
    const u64 reg_gen = texture_cache.RegistryGeneration();
    const bool upscaler_on = FastUpscalerEnabled();
    const bool raster_scale = upscaler != nullptr && upscaler->RasterScaling();
    const u64 up_state = upscaler->RedirectState();
    const u64 taa_state = inf_taa_fsr->RedirectState();
    const u8 cam_mode = static_cast<u8>(V2Camera::GetMode());
    const Gcn::CbDbExtent db_ext = DbExtent();
    u32 depth_ctl_raw = 0;
    std::memcpy(&depth_ctl_raw, &bine_regs.depth_control, sizeof(u32));
    const bool depth_valid = bine_regs.depth_buffer.DepthValid();
    const bool stencil_valid = bine_regs.depth_buffer.StencilValid();
    const bool native_vp =
        UiComposition::NativeViewport(bine_regs.viewports[0].xscale * 2,
                                      bine_regs.viewports[0].yscale * 2) ||
        (bine_regs.IsClipDisabled() && !bine_regs.viewport_control.xscale_enable &&
         !bine_regs.viewport_control.yscale_enable);
    const bool single_target_dir_ext =
        RasterFrameFlagsEnabled() && Wave5::TargetViewDirEnabled() && bine_key.mrt_mask == 1u;

    DrawWorker& worker = W();
    DrawWorker::ClosedPassMemoEntry* match = nullptr;
    for (size_t idx = 0; idx < worker.closed_pass_memo->size(); ++idx) {
        auto& entry = (*worker.closed_pass_memo)[idx];
        if (!entry.valid || entry.reduced || entry.depth_control_raw != depth_ctl_raw ||
            entry.depth_valid != depth_valid || entry.stencil_valid != stencil_valid ||
            entry.native_viewport != native_vp) {
            continue;
        }
        if (PassTargetFastPath::Matches(
                entry.key, bine_regs, bine_key.mrt_mask, bine_key.num_samples,
                bine_key.color_samples, bine_key.motion_vectors, bine_cbExtent, db_ext, reg_gen,
                scene_started, upscaler_on, raster_scale, up_state, taa_state, cam_mode,
                worker.closed_pass_inval_epoch, bine_keepTmaskZero)) {
            if (single_target_dir_ext) {
                SeedSingleTargetClosedPassDir(worker, idx);
            }
            match = &entry;
            break;
        }
        if (single_target_dir_ext &&
            MatchesSingleTargetClosedPass(
                worker, idx, bine_regs, bine_key.mrt_mask, bine_key.num_samples,
                bine_key.color_samples, bine_key.motion_vectors, bine_cbExtent, db_ext,
                scene_started, upscaler_on, raster_scale, up_state, taa_state, cam_mode,
                worker.closed_pass_inval_epoch, bine_keepTmaskZero)) {
            match = &entry;
            break;
        }
    }
    if (match == nullptr) {
        return false;
    }

    const u32 bine_numColor = std::bit_width(bine_key.mrt_mask);
    const bool bine_skipCbBinding =
        bine_regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    constexpr auto kColorAccess =
        vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eColorAttachmentRead;
    constexpr auto kColorStage = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
    constexpr auto kDepthAccess = vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                                  vk::AccessFlagBits2::eDepthStencilAttachmentRead;
    constexpr auto kDepthStage = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                 vk::PipelineStageFlagBits2::eLateFragmentTests;

    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        const auto& bine_colBuf = bine_regs.color_buffers[bine_cb];
        const u32 bine_targetMask = bine_regs.color_target_mask.GetMask(bine_cb);
        const bool bine_active = !bine_skipCbBinding && bine_colBuf &&
                                 (bine_keepTmaskZero || bine_targetMask) &&
                                 (bine_key.mrt_mask & (1u << bine_cb));
        const VideoCore::ImageId id = match->cb_ids[bine_cb];
        if (bine_active != bool(id)) {
            return false;
        }
        if (!id) {
            continue;
        }
        const VideoCore::Image* img = texture_cache.TryGetImage(id, match->cb_uids[bine_cb]);
        if (img == nullptr || img->backing != match->cb_backings[bine_cb] || img->scene_proxy ||
            img->HasReplacement() || img->BindingState().is_bound ||
            img->BindingState().needs_rebind ||
            (u32(img->Content().flags) & u32(VideoCore::ImageFlagBits::Dirty)) != 0) {
            return false;
        }
        if (texture_cache.IsMetaCleared(bine_colBuf.CmaskAddress(),
                                        match->cb_descs[bine_cb].view_info.range.base.layer)) {
            return false;
        }
        if (!img->WholeInState(vk::ImageLayout::eColorAttachmentOptimal, kColorAccess, kColorStage)) {
            return false;
        }
    }
    const bool bine_hasDepth =
        (bine_regs.depth_control.depth_enable && depth_valid) ||
        (bine_regs.depth_control.stencil_enable && stencil_valid);
    if (bine_hasDepth != bool(match->db_id)) {
        return false;
    }
    if (match->db_id) {
        const VideoCore::Image* db_img =
            texture_cache.TryGetImage(match->db_id, match->db_uid);
        if (db_img == nullptr || db_img->backing != match->db_backing || db_img->scene_proxy ||
            db_img->HasReplacement() || db_img->BindingState().is_bound ||
            db_img->BindingState().needs_rebind ||
            (u32(db_img->Content().flags) & u32(VideoCore::ImageFlagBits::Dirty)) != 0) {
            return false;
        }
        if (texture_cache.IsMetaCleared(bine_regs.depth_htile_data_base.GetAddress(),
                                        match->db_desc.view_info.range.base.layer)) {
            return false;
        }
        if (!db_img->WholeInState(match->state.depth_stencil_attachment.image_layout, kDepthAccess,
                                  kDepthStage)) {
            return false;
        }
    }

    auto& bine_cbDescs = bine_ctx.cb_descs;
    auto& bine_dbDesc = bine_ctx.db_desc;
    auto& bine_boundImages = bine_ctx.bound_images;
    for (u32 bine_cb = bine_numColor; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_cbDescs[bine_cb].first = {};
    }
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        const VideoCore::ImageId id = match->cb_ids[bine_cb];
        bine_cbDescs[bine_cb].first = id;
        if (!id) {
            continue;
        }
        bine_cbDescs[bine_cb].second = match->cb_descs[bine_cb];
        bine_boundImages.emplace_back(id);
        texture_cache.MarkFound(id);
        auto& cb_img = texture_cache.GetImage(id);
        cb_img.BindingState().is_target = 1u;
        if (bine_regs.color_target_mask.GetMask(bine_cb) != 0) {
            V2Ready::NoteWrittenTarget(id, cb_img.image_uid);
        }
    }
    bine_dbDesc.first = match->db_id;
    if (match->db_id) {
        bine_dbDesc.second = match->db_desc;
        bine_boundImages.emplace_back(match->db_id);
        texture_cache.MarkFound(match->db_id);
        auto& db_img = texture_cache.GetImage(match->db_id);
        db_img.BindingState().is_target = 1u;
        if (bine_regs.depth_control.depth_write_enable ||
            (db_img.info.props.has_stencil && GameVkDirect::EffectiveStencilWrites(bine_regs))) {
            V2Ready::NoteWrittenTarget(match->db_id, db_img.image_uid);
        }
    }
    match->last_used = ++W().closed_pass_clock;
    W().closed_pass_hit = match;
    return true;
}

void Rasterizer::StoreClosedPassMemo(const GraphicsPipeline* bine_pipeline,
                                     const DrawBindingContext& bine_ctx,
                                     const RenderState& bine_state, bool bine_reduced) {
    if (bine_reduced || !GameVkDirect::ExecOptEnabled() ||
        PassTargetFastPath::GetMode() != PassTargetFastPath::Mode::On ||
        FrameCapture::Active() || BbGnmObjects::Enabled() || draw_split_verify) {
        return;
    }
    const auto& bine_regs = Regs();
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    if (bine_regs.color_control.degamma_enable || bine_ctx.attachment_feedback_loop ||
        bine_regs.depth_render_control.depth_clear_enable ||
        bine_regs.depth_render_control.stencil_clear_enable || bine_key.motion_vectors ||
        std::popcount(bine_key.mrt_mask) >= 5) {
        return;
    }
    if (!W().closed_pass_memo) {
        W().closed_pass_memo = std::make_unique<std::array<DrawWorker::ClosedPassMemoEntry, 16>>();
    }
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> bine_cbExtent;
    for (u32 bine_cb = 0; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_cbExtent[bine_cb] = CbExtent(bine_cb);
    }
    const u64 reg_gen = texture_cache.RegistryGeneration();
    const bool upscaler_on = upscaler->Enabled();
    const bool raster_scale = upscaler->RasterScaling();
    const u64 up_state = upscaler->RedirectState();
    const u64 taa_state = inf_taa_fsr->RedirectState();
    const u8 cam_mode = static_cast<u8>(V2Camera::GetMode());
    const Gcn::CbDbExtent db_ext = DbExtent();
    const bool bine_keepTmaskZero =
        GameVkDirect::TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported();
    u32 depth_ctl_raw = 0;
    std::memcpy(&depth_ctl_raw, &bine_regs.depth_control, sizeof(u32));
    const bool depth_valid = bine_regs.depth_buffer.DepthValid();
    const bool stencil_valid = bine_regs.depth_buffer.StencilValid();
    const bool native_vp =
        UiComposition::NativeViewport(bine_regs.viewports[0].xscale * 2,
                                      bine_regs.viewports[0].yscale * 2) ||
        (bine_regs.IsClipDisabled() && !bine_regs.viewport_control.xscale_enable &&
         !bine_regs.viewport_control.yscale_enable);

    const u32 bine_numColor = std::bit_width(bine_key.mrt_mask);
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        const VideoCore::ImageId id = bine_ctx.cb_descs[bine_cb].first;
        if (!id) {
            continue;
        }
        const VideoCore::Image* img = texture_cache.TryGetImage(id, 0);
        if (img == nullptr || img->backing == nullptr || img->HasReplacement() ||
            (!img->info.props.is_tiled || img->info.size.width <= 8)) {
            return;
        }
    }
    if (bine_ctx.db_desc.first) {
        const VideoCore::Image* db_img = texture_cache.TryGetImage(bine_ctx.db_desc.first, 0);
        if (db_img == nullptr || db_img->backing == nullptr || db_img->HasReplacement()) {
            return;
        }
    }

    DrawWorker::ClosedPassMemoEntry* dst = nullptr;
    for (auto& entry : *W().closed_pass_memo) {
        if (!entry.valid) {
            dst = &entry;
            break;
        }
        if (entry.depth_control_raw == depth_ctl_raw && entry.depth_valid == depth_valid &&
            entry.stencil_valid == stencil_valid && entry.native_viewport == native_vp &&
            PassTargetFastPath::Matches(
                entry.key, bine_regs, bine_key.mrt_mask, bine_key.num_samples,
                bine_key.color_samples, bine_key.motion_vectors, bine_cbExtent, db_ext, reg_gen,
                scene_started, upscaler_on, raster_scale, up_state, taa_state, cam_mode,
                W().closed_pass_inval_epoch, bine_keepTmaskZero)) {
            dst = &entry;
            break;
        }
        if (dst == nullptr || entry.last_used < dst->last_used) {
            dst = &entry;
        }
    }
    dst->valid = true;
    dst->last_used = ++W().closed_pass_clock;
    PassTargetFastPath::CaptureKey(
        dst->key, bine_regs, bine_key.mrt_mask, bine_key.num_samples, bine_key.color_samples,
        bine_key.motion_vectors, bine_cbExtent, db_ext, reg_gen, scene_started, upscaler_on,
        raster_scale, up_state, taa_state, cam_mode, W().closed_pass_inval_epoch);
    dst->depth_control_raw = depth_ctl_raw;
    dst->depth_valid = depth_valid;
    dst->stencil_valid = stencil_valid;
    dst->native_viewport = native_vp;
    dst->reduced = false;
    for (u32 bine_cb = 0; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        if (bine_cb < bine_numColor && bine_ctx.cb_descs[bine_cb].first) {
            const VideoCore::ImageId id = bine_ctx.cb_descs[bine_cb].first;
            const auto& img = texture_cache.GetImage(id);
            dst->cb_ids[bine_cb] = id;
            dst->cb_uids[bine_cb] = img.image_uid;
            dst->cb_backings[bine_cb] = img.backing;
            dst->cb_descs[bine_cb] = bine_ctx.cb_descs[bine_cb].second;
        } else {
            dst->cb_ids[bine_cb] = {};
            dst->cb_uids[bine_cb] = 0;
            dst->cb_backings[bine_cb] = nullptr;
        }
    }
    dst->db_id = bine_ctx.db_desc.first;
    if (dst->db_id) {
        const auto& db_img = texture_cache.GetImage(dst->db_id);
        dst->db_uid = db_img.image_uid;
        dst->db_backing = db_img.backing;
        dst->db_desc = bine_ctx.db_desc.second;
    } else {
        dst->db_uid = 0;
        dst->db_backing = nullptr;
    }
    dst->state = bine_state;
    dst->scene_size = bine_ctx.push_data.scene_size;
    dst->target_scale = target_scale;
    dst->ui_placement = ui_placement;
}

bool Rasterizer::FastPassBeginUsable(const GraphicsPipeline* bine_pipeline) {
    const auto bine_mode = PassTargetFastPath::GetMode();
    if (bine_mode == PassTargetFastPath::Mode::Off || !W().pass_target_snap || !W().begin_memo.valid ||
        W().begin_memo_epoch != W().pass_target_snap->key.memo_epoch ||
        !scheduler.IsRenderingWith(W().begin_memo.state)) {
        return false;
    }
    const auto& bine_regs = Regs();
    if (bine_regs.depth_render_control.depth_clear_enable ||
        bine_regs.depth_render_control.stencil_clear_enable) {
        return false;
    }
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> bine_cbExtent;
    for (u32 bine_cb = 0; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_cbExtent[bine_cb] = CbExtent(bine_cb);
    }
    const bool bine_keepTmaskZero =
        GameVkDirect::TmaskInPassEnabled() && instance.IsDynamicColorWriteMaskSupported();
    if (!PassTargetFastPath::Matches(
            W().pass_target_snap->key, bine_regs, bine_key.mrt_mask, bine_key.num_samples,
            bine_key.color_samples, bine_key.motion_vectors, bine_cbExtent, DbExtent(),
            texture_cache.RegistryGeneration(), scene_started, upscaler->Enabled(),
            upscaler->RasterScaling(), upscaler->RedirectState(), inf_taa_fsr->RedirectState(),
            static_cast<u8>(V2Camera::GetMode()), W().begin_memo_epoch, bine_keepTmaskZero)) {
        return false;
    }
    const u32 bine_numColor = std::bit_width(bine_key.mrt_mask);
    const bool bine_skipCbBinding =
        bine_regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        const auto bine_id = W().pass_target_snap->cb_ids[bine_cb];
        if (bine_keepTmaskZero && !bine_skipCbBinding && bine_regs.color_buffers[bine_cb] &&
            bine_regs.color_target_mask.GetMask(bine_cb) != 0 &&
            (bine_key.mrt_mask & (1u << bine_cb)) != 0 && !bine_id) {
            return false;
        }
        if (bine_id) {
            const auto& bine_image = texture_cache.GetImage(bine_id);
            if (bine_image.BindingState().is_bound || bine_image.BindingState().needs_rebind) {
                return false;
            }
        }
    }
    if (W().pass_target_snap->db_id) {
        const auto& bine_image = texture_cache.GetImage(W().pass_target_snap->db_id);
        if (bine_image.BindingState().is_bound || bine_image.BindingState().needs_rebind) {
            return false;
        }
    }
    return true;
}

void Rasterizer::StoreTargetSnapshot(const GraphicsPipeline* bine_pipeline,
                                     const DrawBindingContext& bine_ctx) {
    if (PassTargetFastPath::GetMode() == PassTargetFastPath::Mode::Off || !W().begin_memo.valid ||
        FrameCapture::Active() || BbGnmObjects::Enabled() || draw_split_verify) {
        return;
    }
    const auto& bine_regs = Regs();
    if (bine_regs.color_control.degamma_enable || bine_ctx.attachment_feedback_loop ||
        bine_regs.depth_render_control.depth_clear_enable ||
        bine_regs.depth_render_control.stencil_clear_enable) {
        return;
    }
    if (!W().pass_target_snap) {
        W().pass_target_snap = std::make_unique<PassTargetFastPath::Snap>();
    }
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> bine_cbExtent;
    for (u32 bine_cb = 0; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_cbExtent[bine_cb] = CbExtent(bine_cb);
    }
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    PassTargetFastPath::CaptureKey(
        W().pass_target_snap->key, bine_regs, bine_key.mrt_mask, bine_key.num_samples,
        bine_key.color_samples, bine_key.motion_vectors, bine_cbExtent, DbExtent(),
        texture_cache.RegistryGeneration(), scene_started, upscaler->Enabled(),
        upscaler->RasterScaling(), upscaler->RedirectState(), inf_taa_fsr->RedirectState(),
        static_cast<u8>(V2Camera::GetMode()), W().begin_memo_epoch);
    const u32 bine_numColor = std::bit_width(bine_key.mrt_mask);
    for (u32 bine_cb = 0; bine_cb < bine_numColor; ++bine_cb) {
        W().pass_target_snap->cb_ids[bine_cb] = bine_ctx.cb_descs[bine_cb].first;
        if (bine_ctx.cb_descs[bine_cb].first) {
            W().pass_target_snap->cb_descs[bine_cb] = bine_ctx.cb_descs[bine_cb].second;
        }
    }
    W().pass_target_snap->db_id = bine_ctx.db_desc.first;
    if (bine_ctx.db_desc.first) {
        W().pass_target_snap->db_desc = bine_ctx.db_desc.second;
    }
}

void Rasterizer::RestoreTargetSnapshotDescs(DrawBindingContext& bine_ctx) const {
    if (!W().pass_target_snap) {
        return;
    }
    // FindImage may adjust a target's base mip/slice and registers the target's metadata; the
    // snapshot kept what the pass memo saw.
    for (u32 bine_cb = 0; bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        if (W().pass_target_snap->cb_ids[bine_cb]) {
            bine_ctx.cb_descs[bine_cb].second = W().pass_target_snap->cb_descs[bine_cb];
        }
    }
    if (W().pass_target_snap->db_id) {
        bine_ctx.db_desc.second = W().pass_target_snap->db_desc;
    }
}

void Rasterizer::EliminateFastClear() {
    // The fast clear color is written where the CMASK says the target is still cleared.
    const auto& bine_colBuf = Regs().color_buffers[0];
    if (!bine_colBuf || !bine_colBuf.info.fast_clear) {
        return;
    }
    VideoCore::TextureCache::ImageDesc bine_desc(bine_colBuf, CbExtent(0));
    const auto bine_imageId = texture_cache.FindImage(bine_desc);
    texture_cache.FindRenderTarget(bine_imageId, bine_desc);
    const VAddr bine_cmask = bine_colBuf.CmaskAddress();
    if (!texture_cache.IsMetaCleared(bine_cmask, bine_colBuf.view.slice_start)) {
        return;
    }
    for (u32 bine_slice = bine_colBuf.view.slice_start; bine_slice <= bine_colBuf.view.slice_max; ++bine_slice) {
        texture_cache.TouchMeta(bine_cmask, bine_slice, false);
    }
    const VAddr bine_target = bine_colBuf.Address();
    ScopeMarker("EliminateFastClear:MRT={:#x}:M={:#x}", fmt::make_format_args(bine_target, bine_cmask), [&] {
                    runtime.ClearImage(&texture_cache.GetImage(bine_imageId), bine_desc.view_info.range,
                                       GcnToVk::ColorBufferClearValue(bine_colBuf));
                });
}

Rasterizer::BeginSignature Rasterizer::MakeBeginSignature(
    const GraphicsPipeline* bine_pipeline, const DrawBindingContext& bine_ctx) const {
    const auto& bine_cbDescs = bine_ctx.cb_descs;
    const auto& bine_dbDesc = bine_ctx.db_desc;
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    const auto& bine_regs = Regs();
    BeginSignature bine_sig;
    const u32 bine_numColor = std::bit_width(bine_key.mrt_mask);
    for (u32 bine_cb = 0; bine_cb < bine_numColor && bine_cb < Gcn::NUM_COLOR_BUFFERS; ++bine_cb) {
        bine_sig.ids[bine_cb] = bine_cbDescs[bine_cb].first;
        if (bine_cbDescs[bine_cb].first) {
            bine_sig.views[bine_cb] = bine_cbDescs[bine_cb].second.view_info;
        }
        bine_sig.color_samples[bine_cb] = bine_key.color_samples[bine_cb];
    }
    bine_sig.ids[Gcn::NUM_COLOR_BUFFERS] = bine_dbDesc.first;
    if (bine_dbDesc.first) {
        bine_sig.views[Gcn::NUM_COLOR_BUFFERS] = bine_dbDesc.second.view_info;
    }
    bine_sig.mrt_mask = bine_key.mrt_mask;
    bine_sig.num_samples = bine_key.num_samples;
    bine_sig.motion = bine_key.motion_vectors;
    bine_sig.scene_started = scene_started;
    bine_sig.raster_scaling = upscaler->RasterScaling();
    bine_sig.upscaler_state = upscaler->RedirectState();
    bine_sig.inf_taa_state = inf_taa_fsr->RedirectState();
    bine_sig.generation = texture_cache.RegistryGeneration();
    std::memcpy(&bine_sig.depth_control, &bine_regs.depth_control, sizeof(u32));
    bine_sig.depth_valid = bine_regs.depth_buffer.DepthValid();
    bine_sig.stencil_valid = bine_regs.depth_buffer.StencilValid();
    bine_sig.native_viewport = UiComposition::NativeViewport(bine_regs.viewports[0].xscale * 2,
                                                        bine_regs.viewports[0].yscale * 2) ||
                          (bine_regs.IsClipDisabled() && !bine_regs.viewport_control.xscale_enable &&
                           !bine_regs.viewport_control.yscale_enable);
    return bine_sig;
}

const RenderState& Rasterizer::BeginRendering(const GraphicsPipeline* bine_pipeline,
                                              DrawBindingContext& bine_ctx) {
    auto& bine_pushData = bine_ctx.push_data;
    auto& bine_attachmentFeedbackLoop = bine_ctx.attachment_feedback_loop;
    BB_SECTION(BeginRendering);
    // bbport: RenderStateMemo (see BeginMemo).
    const bool bine_memoOn = !BbToggle::Disabled(BbToggle::RenderStateMemo) && !FrameCapture::Active();
    if (BbStats::enabled && ((W().begin_memo_hits + W().begin_memo_misses) & 0x3FFFF) == 0x3FFFF) {
        std::printf("Render state memo: %llu hits, %llu misses; texture sets: %llu hits, %llu "
                    "misses\n",
                    static_cast<unsigned long long>(W().begin_memo_hits),
                    static_cast<unsigned long long>(W().begin_memo_misses),
                    static_cast<unsigned long long>(W().texture_set_hits),
                    static_cast<unsigned long long>(W().texture_set_misses));
        std::printf("  texture set misses: other key %llu, generation %llu, image check %llu, "
                    "other %llu\n",
                    (unsigned long long)W().texture_set_why[0], (unsigned long long)W().texture_set_why[1],
                    (unsigned long long)W().texture_set_why[2], (unsigned long long)W().texture_set_why[3]);
        std::printf("  texture sets not remembered: storage %llu, general layout %llu, render "
                    "target %llu, bindings missing %llu\n",
                    (unsigned long long)W().texture_set_unstored[0],
                    (unsigned long long)W().texture_set_unstored[1],
                    (unsigned long long)W().texture_set_unstored[2],
                    (unsigned long long)W().texture_set_unstored[3]);
        W().texture_set_unstored = {};
        std::printf("  scene proxies sampled directly: %llu bindings\n",
                    static_cast<unsigned long long>(W().proxy_samples));
        W().proxy_samples = 0;
        W().texture_set_why = {};
        W().begin_memo_hits = W().begin_memo_misses = W().texture_set_hits = W().texture_set_misses = 0;
    }
    if (W().closed_pass_hit != nullptr) {
        const auto* hit = W().closed_pass_hit;
        W().closed_pass_hit = nullptr;
        const auto& bine_regs = Regs();
        constexpr auto kColorAccess =
            vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eColorAttachmentRead;
        constexpr auto kColorStage = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
        constexpr auto kDepthAccess = vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                                      vk::AccessFlagBits2::eDepthStencilAttachmentRead;
        constexpr auto kDepthStage = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                     vk::PipelineStageFlagBits2::eLateFragmentTests;
        bool hit_usable = !hit->reduced &&
                          hit->key.memo_epoch == W().closed_pass_inval_epoch &&
                          !bine_regs.depth_render_control.depth_clear_enable &&
                          !bine_regs.depth_render_control.stencil_clear_enable;
        for (u32 cb = 0; hit_usable && cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
            const VideoCore::ImageId id = hit->cb_ids[cb];
            if (!id) {
                continue;
            }
            VideoCore::Image* img = texture_cache.TryGetImage(id, hit->cb_uids[cb]);
            hit_usable = img != nullptr && img->backing == hit->cb_backings[cb] &&
                         !img->scene_proxy &&
                         !img->HasReplacement() && !img->BindingState().is_bound &&
                         !img->BindingState().needs_rebind &&
                         (u32(img->Content().flags) & u32(VideoCore::ImageFlagBits::Dirty)) == 0 &&
                         img->WholeInState(vk::ImageLayout::eColorAttachmentOptimal, kColorAccess,
                                           kColorStage);
        }
        if (hit_usable && hit->db_id) {
            VideoCore::Image* db_img = texture_cache.TryGetImage(hit->db_id, hit->db_uid);
            hit_usable = db_img != nullptr && db_img->backing == hit->db_backing &&
                         !db_img->scene_proxy &&
                         !db_img->HasReplacement() && !db_img->BindingState().is_bound &&
                         !db_img->BindingState().needs_rebind &&
                         (u32(db_img->Content().flags) & u32(VideoCore::ImageFlagBits::Dirty)) == 0 &&
                         db_img->WholeInState(hit->state.depth_stencil_attachment.image_layout,
                                              kDepthAccess, kDepthStage);
        }
        if (hit_usable) {
            const u64 cur_tick = scheduler.CurrentTick();
            for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
                if (const VideoCore::ImageId id = hit->cb_ids[cb]; id) {
                    auto& img = texture_cache.GetImage(id);
                    img.Content().flags |= VideoCore::ImageFlagBits::GpuModified;
                    img.Content().gpu_write_tick = cur_tick;
                    img.Content().usage.render_target = 1;
                }
            }
            if (hit->db_id) {
                auto& db_img = texture_cache.GetImage(hit->db_id);
                db_img.Content().flags |= VideoCore::ImageFlagBits::GpuModified;
                db_img.Content().gpu_write_tick = cur_tick;
                db_img.Content().usage.depth_target = 1;
            }
            ++W().begin_memo_hits;
            bine_attachmentFeedbackLoop = false;
            bine_pushData.scene_size = hit->scene_size;
            target_scale = hit->target_scale;
            ui_placement = hit->ui_placement;
            W().current_state = hit->state;
            return W().current_state;
        }
    }
    if (bine_memoOn) {
        bool bine_fastUsable = false;
        if (W().fast_pass_hit && W().pass_target_snap) {
            bine_fastUsable = FastPassBeginUsable(bine_pipeline);
            if (PassTargetFastPath::GetMode() == PassTargetFastPath::Mode::Verify) {
                static u64 bine_fastChecked = 0, bine_fastBad = 0;
                const BeginSignature bine_signature = MakeBeginSignature(bine_pipeline, bine_ctx);
                const auto& bine_regs = Regs();
                bool bine_normalUsable = W().begin_memo.valid &&
                                         scheduler.IsRenderingWith(W().begin_memo.state) &&
                                         !bine_regs.depth_render_control.depth_clear_enable &&
                                         !bine_regs.depth_render_control.stencil_clear_enable &&
                                         bine_signature == W().begin_memo.signature;
                for (const auto bine_id : bine_signature.ids) {
                    if (bine_normalUsable && bine_id) {
                        const auto& bine_image = texture_cache.GetImage(bine_id);
                        bine_normalUsable =
                            !bine_image.BindingState().is_bound && !bine_image.BindingState().needs_rebind;
                    }
                }
                ++bine_fastChecked;
                if (bine_fastUsable != bine_normalUsable) {
                    ++bine_fastBad;
                    if (bine_fastBad <= 8) {
                        std::fprintf(stderr,
                                     "BB_FAST_PASS_TARGETS=verify: begin usable fast %d, full %d\n",
                                     int(bine_fastUsable), int(bine_normalUsable));
                    }
                }
                if ((bine_fastChecked & 0xFFFF) == 0) {
                    std::printf("Pass targets fast begin verify: %llu states checked, %llu "
                                "mismatches\n",
                                static_cast<unsigned long long>(bine_fastChecked),
                                static_cast<unsigned long long>(bine_fastBad));
                }
                if (!bine_normalUsable) {
                    bine_fastUsable = false;
                } else {
                    bine_fastUsable = true;
                }
            }
        }
        if (bine_fastUsable) {
            ++W().begin_memo_hits;
            bine_attachmentFeedbackLoop = false;
            bine_pushData.scene_size = W().begin_memo.scene_size;
            target_scale = W().begin_memo.target_scale;
            ui_placement = W().begin_memo.ui_placement;
            W().fast_pass_hit = false;
            return W().begin_memo.state;
        }
        if (!W().fast_pass_hit) {
            const BeginSignature bine_signature = MakeBeginSignature(bine_pipeline, bine_ctx);
            const auto& bine_regs = Regs();
            bool bine_usable = W().begin_memo.valid && scheduler.IsRenderingWith(W().begin_memo.state) &&
                          !bine_regs.depth_render_control.depth_clear_enable &&
                          !bine_regs.depth_render_control.stencil_clear_enable &&
                          bine_signature == W().begin_memo.signature;
            for (const auto bine_id : bine_signature.ids) {
                if (bine_usable && bine_id) {
                    const auto& bine_image = texture_cache.GetImage(bine_id);
                    bine_usable = !bine_image.BindingState().is_bound && !bine_image.BindingState().needs_rebind;
                }
            }
            if (bine_usable) {
                ++W().begin_memo_hits;
                bine_attachmentFeedbackLoop = false;
                bine_pushData.scene_size = W().begin_memo.scene_size;
                target_scale = W().begin_memo.target_scale;
                ui_placement = W().begin_memo.ui_placement;
                StoreTargetSnapshot(bine_pipeline, bine_ctx);
                return W().begin_memo.state;
            }
            ++W().begin_memo_misses;
        } else if (PassTargetFastPath::GetMode() != PassTargetFastPath::Mode::Verify) {
            // The fast setup resolved the targets but the fast Begin check failed (a target was
            // bound, the generation moved): the full beginning needs the descriptions.
            RestoreTargetSnapshotDescs(bine_ctx);
        }
    }
    // BB_VK_GAME_SECONDARIES: a capture begins from the instance its opening draw has, and its
    // attachment set belongs to the primary. Reaching the full beginning here means the memo and
    // the fast path did not describe this draw: the pass cannot be captured from it. Refuse
    // before any host state is spent, and never store an empty state as the memo.
    if (scheduler.InSecondary()) {
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::PassBegin);
        return W().current_state;
    }
    W().fast_pass_hit = false;
    W().begin_memo.valid = false;
    ++W().begin_memo_epoch;
    W().current_state = BeginRenderingFull(bine_pipeline, bine_ctx);
    if (bine_memoOn && !scheduler.SecondaryAborted() && !bine_attachmentFeedbackLoop) {
        // (is_clear of the depth attachment shares its bytes with has_depth.)
        bool bine_clears = W().current_state.depth_stencil_attachment.depth_clear ||
                      W().current_state.depth_stencil_attachment.stencil_clear;
        for (u32 bine_i = 0; bine_i < W().current_state.num_color_attachments; ++bine_i) {
            bine_clears |= W().current_state.color_attachments[bine_i].is_clear != 0;
        }
        if (!bine_clears) {
            // Recomputed after the full path: it may have started the scene (scene_started).
            W().begin_memo = {true, MakeBeginSignature(bine_pipeline, bine_ctx), W().current_state,
                          bine_pushData.scene_size, target_scale, ui_placement};
            ++W().begin_memo_epoch;
            StoreTargetSnapshot(bine_pipeline, bine_ctx);
            StoreClosedPassMemo(bine_pipeline, bine_ctx, W().current_state,
                                bine_pushData.scene_size != 0);
        }
    }
    return W().current_state;
}

bool Rasterizer::ReducedPass(const GraphicsPipeline* bine_pipeline, const DrawBindingContext& bine_ctx,
                             std::optional<SceneResolution::Size>& bine_passSize) {
    const auto& bine_cbDescs = bine_ctx.cb_descs;
    const auto& bine_dbDesc = bine_ctx.db_desc;
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    // A proxy attachment cannot represent MSAA or a feedback loop that reads the same image
    // through the guest's native descriptor during this draw.
    bool bine_reduced = scene_started && upscaler->RasterScaling() && bine_key.num_samples == 1;
    // BB_SCENE_DEBUG=<file>: once the file exists, why the passes of one frame keep the native
    // size (see NoteFrameStart).
    const bool bine_debugPass = scene_debug_frame && scene_started;
    std::string bine_why;
    if (bine_debugPass) {
        bine_why = fmt::format("pass vs {:08x} ps {:08x} mrt {:#x} samples {} raster_scaling {}:",
                          bine_pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                          bine_key.mrt_mask ? bine_pipeline->GetStage(Shader::SwStage::Fragment).pgm_hash
                                       : 0,
                          bine_key.mrt_mask, u32(bine_key.num_samples), upscaler->RasterScaling());
    }
    // Only this pass's attachments: slots past the mask's width keep earlier passes' targets,
    // often the G-buffer images the lighting passes sample (bound), which kept those native.
    const u32 bine_numAttachments = BbToggle::Disabled(BbToggle::SceneAttachmentsOnly)
                                    ? u32(bine_cbDescs.size())
                                    : u32(std::bit_width(bine_key.mrt_mask));
    // All attachments of a reduced pass share one proxy size (scene or half resolution).
    const auto bine_sameSize = [&](const VideoCore::Image& bine_image, u32 bine_level) {
        const auto bine_proxy = scene_targets->ProxySize(bine_image, bine_level);
        if (!bine_passSize) {
            bine_passSize = bine_proxy;
        }
        return *bine_passSize == bine_proxy;
    };
    for (u32 bine_cb = 0; bine_cb < bine_numAttachments; ++bine_cb) {
        const auto& [id, desc] = bine_cbDescs[bine_cb];
        if (!id) {
            continue;
        }
        const auto& bine_image = texture_cache.GetImage(id);
        const auto& bine_range = desc.view_info.range;
        // Mip levels of eligible chains have their own proxies (SceneTargets::Get).
        if (!scene_targets->Eligible(bine_image) || bine_image.BindingState().is_bound ||
            bine_image.BindingState().needs_rebind || bine_range.base.layer ||
            !bine_sameSize(bine_image, bine_range.base.level)) {
            bine_reduced = false;
        }
        if (bine_debugPass) {
            bine_why += fmt::format(" [{} {}x{} eligible {} bound {} rebind {} level {} layer {}]",
                               vk::to_string(bine_image.info.pixel_format), bine_image.info.size.width,
                               bine_image.info.size.height, scene_targets->Eligible(bine_image),
                               u32(bine_image.BindingState().is_bound), u32(bine_image.BindingState().needs_rebind),
                               bine_range.base.level, bine_range.base.layer);
        }
    }
    if (bine_dbDesc.first && (!scene_targets->Eligible(texture_cache.GetImage(bine_dbDesc.first)) ||
                          !bine_sameSize(texture_cache.GetImage(bine_dbDesc.first), 0))) {
        bine_reduced = false;
    }
    if (bine_debugPass) {
        if (bine_dbDesc.first) {
            const auto& bine_depth = texture_cache.GetImage(bine_dbDesc.first);
            bine_why += fmt::format(" depth [{} {}x{} eligible {}]",
                               vk::to_string(bine_depth.info.pixel_format), bine_depth.info.size.width,
                               bine_depth.info.size.height, scene_targets->Eligible(bine_depth));
        }
        std::printf("Scene pass: reduced %d %s\n", bine_reduced, bine_why.c_str());
    }
    if (BbStats::enabled) {
        BbStats::reduced_draws.fetch_add(bine_reduced, std::memory_order_relaxed);
        BbStats::scene_draws.fetch_add(scene_started, std::memory_order_relaxed);
    }
    return bine_reduced;
}

void Rasterizer::BindColorAttachments(RenderState& bine_state, const GraphicsPipelineKey& bine_key,
                                      bool bine_reduced, TargetRedirect& bine_redirect,
                                      DrawBindingContext& bine_ctx) {
    if (scheduler.InSecondary()) {
        // A capture records into a RENDER_PASS_CONTINUE secondary: the instance, its attachment
        // set and their layouts belong to the primary, and are the ones the opening draw left.
        // Resolving the targets again would touch host state the inline replay still needs
        // (a meta clear, a sample backing, an upload, a seen target) and then need a layout
        // transition a secondary cannot hold. The certified pass's later draws begin from the
        // memoized state; one that needs this path abandons the capture here, before any of it.
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::PassBegin);
        return;
    }
    auto& bine_cbDescs = bine_ctx.cb_descs;
    auto& bine_boundImages = bine_ctx.bound_images;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    auto& bine_attachmentFeedbackLoop = bine_ctx.attachment_feedback_loop;
    const auto& bine_regs = Regs();
    bine_state.num_color_attachments = std::bit_width(bine_key.mrt_mask);
    for (u32 bine_cb = 0; bine_cb < bine_state.num_color_attachments; ++bine_cb) {
        auto& [image_id, desc] = bine_cbDescs[bine_cb];
        auto& bine_attachment = bine_state.color_attachments[bine_cb];
        if (!image_id) {
            bine_attachment = {};
            continue;
        }
        auto* bine_image = &texture_cache.GetImage(image_id);
        if (bine_image->BindingState().needs_rebind) {
            W().last_targets[bine_cb].generation = ~0ULL; // FindImage may rewrite the description
            image_id = bine_boundImages.emplace_back(texture_cache.FindImage(desc));
            bine_image = &texture_cache.GetImage(image_id);
        }
        texture_cache.UpdateImage(image_id);
        if (bine_regs.color_target_mask.GetMask(bine_cb) != 0) {
            V2Ready::NoteWrittenTarget(image_id, bine_image->image_uid);
        }
        runtime.SetBackingSamples(bine_image, bine_key.color_samples[bine_cb]);
        if (!bine_reduced && bine_image->BindingState().is_bound &&
            instance.IsAttachmentFeedbackLoopLayoutSupported()) {
            runtime.EnsureBackingUsage(bine_image,
                                       vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT);
        }
        const auto& bine_view = texture_cache.FindRenderTarget(image_id, desc);
        const u32 bine_slice = bine_view.info.range.base.layer;
        const u32 bine_mip = bine_view.info.range.base.level;
        const auto& bine_colBuf = bine_regs.color_buffers[bine_cb];
        if (FrameCapture::Active() && (bine_slice || bine_image->info.resources.layers > 1)) {
            char bine_note[160];
            std::snprintf(bine_note, sizeof(bine_note),
                          "\n  color%u %#llx slice %u layers %u of %u (image type %u) view slices "
                          "%u-%u",
                          bine_cb, (unsigned long long)bine_image->info.guest_address, bine_slice,
                          bine_view.info.range.extent.layers, bine_image->info.resources.layers,
                          u32(bine_image->info.type), u32(bine_colBuf.view.slice_start),
                          u32(bine_colBuf.view.slice_max));
            FrameCapture::Note(bine_note);
        }
        const bool bine_isClear = texture_cache.IsMetaCleared(bine_colBuf.CmaskAddress(), bine_slice);
        if (bine_isClear && GameVkDirect::ClearKeepEnabled()) {
            // TouchMeta below consumes the bit; the caller may still reject the span after this
            // pass began, and the inline fallback then needs the clear back (CLEAR_KEEP).
            bine_ctx.clear_keep.emplace_back(bine_colBuf.CmaskAddress(), bine_slice);
        }
        texture_cache.TouchMeta(bine_colBuf.CmaskAddress(), bine_slice, false);

        constexpr auto bine_colorAccess =
            vk::AccessFlagBits2::eColorAttachmentWrite | vk::AccessFlagBits2::eColorAttachmentRead;
        if (bine_reduced) {
            // The proxy is drawn; the native image is resolved when something reads it.
        } else if (bine_image->BindingState().is_bound) {
            // Also sampled by this draw: a feedback loop.
            ASSERT_MSG(!bine_image->BindingState().force_general,
                       "Having image both as storage and render target is unsupported");
            runtime.FlushBarriers();
            if (V2Ready::BarrierFixEnabled() &&
                instance.IsAttachmentFeedbackLoopLayoutSupported() &&
                !(bine_image->usage_flags & vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT)) {
                runtime.EnsureBackingUsage(bine_image,
                                           vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT);
            }
            const bool fb_supported =
                instance.IsAttachmentFeedbackLoopLayoutSupported() &&
                bool(bine_image->usage_flags & vk::ImageUsageFlagBits::eAttachmentFeedbackLoopEXT);
            bine_needsBarrier |= runtime.Transit(
                bine_image,
                fb_supported ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
                             : vk::ImageLayout::eGeneral,
                vk::PipelineStageFlagBits2::eColorAttachmentOutput, bine_colorAccess);
            bine_attachmentFeedbackLoop = true;
        } else {
            bine_needsBarrier |= runtime.Transit(bine_image, vk::ImageLayout::eColorAttachmentOptimal,
                                             vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                             bine_colorAccess, desc.view_info.range);
        }
        bine_state.width = std::min<u32>(bine_state.width, std::max(bine_image->info.size.width >> bine_mip, 1u));
        bine_state.height = std::min<u32>(bine_state.height, std::max(bine_image->info.size.height >> bine_mip, 1u));
        bine_state.num_layers = std::min<u32>(bine_state.num_layers, bine_view.info.range.extent.layers);

        const auto bine_clearValue =
            bine_isClear ? GcnToVk::ColorBufferClearValue(bine_colBuf) : vk::ClearValue{};
        bine_attachment.image_view = *bine_view.image_view;
        bine_attachment.image_layout = bine_image->GetStateLayout();
        bine_attachment.clear_value = bine_clearValue.color.uint32;
        bine_attachment.is_clear = bine_isClear;
        if (bine_reduced) {
            const auto bine_target = scene_targets->Attachment(image_id, desc.view_info);
            bine_attachment.image_view = bine_target.view;
            bine_attachment.image_layout = bine_target.layout;
        }
        bine_image->Content().usage.render_target = 1u;
        if (bine_cb == 0 && inf_taa_fsr->Enabled() &&
            inf_taa_fsr->RedirectColor(image_id, desc.view_info, bine_redirect.target)) {
            bine_redirect.color = true;
            bine_redirect.guest_extent = {bine_image->info.size.width, bine_image->info.size.height};
            bine_redirect.original_color = {bine_attachment.image_view, bine_attachment.image_layout};
            bine_attachment.image_view = bine_redirect.target.view;
            bine_attachment.image_layout = bine_redirect.target.layout;
            bine_attachment.is_clear = 0;
            bine_attachment.clear_value = {};
        } else if (bine_cb == 0 && upscaler->Enabled()) {
            bine_redirect.color = upscaler->RedirectColor(image_id, desc.view_info, bine_redirect.target);
            if (bine_redirect.color) {
                bine_redirect.guest_extent = {bine_image->info.size.width, bine_image->info.size.height};
                bine_redirect.original_color = {bine_attachment.image_view, bine_attachment.image_layout};
                bine_attachment.image_view = bine_redirect.target.view;
                bine_attachment.image_layout = bine_redirect.target.layout;
            }
        }
    }
    for (u32 bine_cb = bine_state.num_color_attachments; bine_cb < bine_state.color_attachments.size(); ++bine_cb) {
        bine_state.color_attachments[bine_cb] = {};
    }
}

void Rasterizer::BindDepthAttachment(RenderState& bine_state, bool bine_reduced, TargetRedirect& bine_redirect,
                                    DrawBindingContext& bine_ctx) {
    if (scheduler.InSecondary()) {
        // Same as BindColorAttachments: the primary's instance already has (or has not) its
        // depth/stencil, and the replay's host state (HTile clears, the stencil association)
        // must not be spent on a capture that will be discarded.
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::PassBegin);
        return;
    }
    auto& bine_dbDesc = bine_ctx.db_desc;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    auto& bine_attachment = bine_state.depth_stencil_attachment;
    const auto bine_imageId = bine_dbDesc.first;
    if (!bine_imageId) {
        bine_attachment = {};
        return;
    }
    const auto& bine_regs = Regs();
    const auto& bine_desc = bine_dbDesc.second;
    auto& bine_image = texture_cache.GetImage(bine_imageId);
    if (!bine_image.info.props.is_depth || !DescribesDepthTarget(bine_desc)) {
        const u64 bine_count = non_depth_attachments.fetch_add(1, std::memory_order_relaxed) + 1;
        static RateLimitedLog bine_report{std::chrono::seconds{5}};
        LOG_WARNING_RATE(bine_report, Render_Vulkan,
                         "Depth attachment: skipped {}: image {} {}x{} {} at {:#x} (depth {}), "
                         "description type {} format {}; a non-depth view as depth is a RADV SIGFPE",
                         bine_count, u32(bine_imageId.index), bine_image.info.size.width,
                         bine_image.info.size.height, vk::to_string(bine_image.info.pixel_format),
                         bine_image.info.guest_address, bool(bine_image.info.props.is_depth),
                         u32(bine_desc.type), vk::to_string(bine_desc.view_info.format));
        bine_attachment = {};
        return;
    }
    const auto bine_htileAddress = bine_regs.depth_htile_data_base.GetAddress();
    const auto& bine_view = texture_cache.FindDepthTarget(bine_imageId, bine_desc);
    const u32 bine_slice = bine_view.info.range.base.layer;
    const bool bine_isDepthClear =
        (bine_regs.depth_render_control.depth_clear_enable && bine_regs.depth_control.depth_enable &&
         bine_regs.depth_control.depth_write_enable) ||
        texture_cache.IsMetaCleared(bine_htileAddress, bine_slice);
    const bool bine_isStencilClear = bine_regs.depth_render_control.stencil_clear_enable;
    texture_cache.TouchMeta(bine_htileAddress, bine_slice, false);
    ASSERT(bine_desc.view_info.range.extent.levels == 1 && !bine_image.BindingState().needs_rebind);

    // Read-only depth layouts unless it is also written as storage; stencil writes can be on
    // while depth writes are off.
    const bool bine_hasStencil = bine_image.info.props.has_stencil;
    const bool bine_storage = bine_desc.view_info.is_storage;
    const bool bine_stencilWrite =
        bine_hasStencil && GameVkDirect::EffectiveStencilWrites(bine_regs) && !bine_storage;
    if (bine_regs.depth_control.depth_write_enable || bine_stencilWrite || bine_isDepthClear ||
        bine_isStencilClear) {
        V2Ready::NoteWrittenTarget(bine_imageId, bine_image.image_uid);
    }
    const bool bine_noLiveColorViews = std::ranges::none_of(
        std::span{bine_state.color_attachments}.first(bine_state.num_color_attachments),
        [](const RenderAttachment& c) { return bool(c.image_view); });
    const bool bine_keepOpenWritableDepth =
        !bine_reduced && !bine_storage && !bine_stencilWrite && !bine_isDepthClear &&
        !bine_isStencilClear && bine_noLiveColorViews && !bine_image.BindingState().is_bound &&
        (bine_state.num_color_attachments == 0 ||
         (instance.IsDynamicColorWriteMaskSupported() && GameVkDirect::TmaskInPassEnabled())) &&
        scheduler.HasOpenWritableColorPassWithDepth(*bine_view.image_view);
    const auto bine_layout = (bine_storage || bine_keepOpenWritableDepth)
                                 ? (bine_hasStencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                                    : vk::ImageLayout::eDepthAttachmentOptimal)
                                 : bine_stencilWrite
                                       ? vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal
                                       : GameVkDirect::ReadOnlyDepthAttachmentLayout(
                                             bine_hasStencil,
                                             GameVkDirect::ReadyStableSampledLayoutEnabled());
    if (!bine_reduced) {
        vk::AccessFlags2 bine_depthAccess =
            (bine_isDepthClear || bine_isStencilClear)
                ? (vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                   vk::AccessFlagBits2::eDepthStencilAttachmentRead)
                : GameVkDirect::SelectDepthAttachmentTransitAccess(
                      bine_layout, GameVkDirect::VkNarrowBarriersEnabled());
        vk::PipelineStageFlags2 bine_depthStage = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                                  vk::PipelineStageFlagBits2::eLateFragmentTests;
        if (bine_layout == vk::ImageLayout::eDepthStencilReadOnlyOptimal &&
            GameVkDirect::ReadyStableSampledLayoutEnabled() && V2Ready::Available()) {
            // A Ready span can sample the depth view while testing against the attachment.
            // Make the last depth write visible to the shader as well as the attachment tests.
            bine_depthStage = vk::PipelineStageFlagBits2::eAllGraphics;
            bine_depthAccess |= vk::AccessFlagBits2::eShaderRead;
            if (!GameVkDirect::VkReadonlyStoreNoneEnabled()) {
                bine_depthAccess |= vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
            }
        }
        bine_needsBarrier |= runtime.Transit(&bine_image, bine_layout, bine_depthStage,
                                            bine_depthAccess, bine_desc.view_info.range);
    }
    bine_state.width = std::min<u32>(bine_state.width, bine_image.info.size.width);
    bine_state.height = std::min<u32>(bine_state.height, bine_image.info.size.height);
    bine_state.num_layers = std::min<u32>(bine_state.num_layers, bine_view.info.range.extent.layers);

    bine_attachment.image_view = *bine_view.image_view;
    bine_attachment.image_layout = bine_image.GetStateLayout();
    bine_attachment.clear_value = {};
    bine_attachment.is_clear = 0;
    if (bine_regs.depth_buffer.DepthValid()) {
        bine_attachment.has_depth = true;
        bine_attachment.depth_clear = bine_isDepthClear;
        bine_attachment.clear_value[0] =
            bine_isDepthClear ? std::bit_cast<u32>(bine_regs.depth_clear) : 0U;
    }
    if (bine_regs.depth_buffer.StencilValid()) {
        bine_attachment.clear_value[1] = bine_isStencilClear ? bine_regs.stencil_clear : 0u;
        bine_attachment.has_stencil = true;
        bine_attachment.stencil_clear = bine_isStencilClear;
    }
    if (bine_reduced) {
        static const bool ro_depth_proxy = !bb_env_off("BB_PROXY_RO_DEPTH_FIX");
        const bool bine_depthReadOnly =
            ro_depth_proxy && !bine_isDepthClear && !bine_isStencilClear &&
            !bine_regs.depth_control.depth_write_enable &&
            !GameVkDirect::EffectiveStencilWrites(bine_regs);
        if (bine_depthReadOnly) {
            if (const auto bine_ro =
                    scene_targets->SampleProxy(bine_image, bine_desc.view_info, /*no_transit=*/false)) {
                bine_attachment.image_view = bine_ro->view;
                bine_attachment.image_layout = bine_ro->layout;
            } else {
                const auto bine_target = scene_targets->Attachment(bine_imageId, bine_desc.view_info);
                bine_attachment.image_view = bine_target.view;
                bine_attachment.image_layout = bine_target.layout;
            }
        } else {
            const auto bine_target = scene_targets->Attachment(bine_imageId, bine_desc.view_info);
            bine_attachment.image_view = bine_target.view;
            bine_attachment.image_layout = bine_target.layout;
        }
    }
    bine_image.Content().usage.depth_target = true;
    // A pass without a colour attachment (a Scaleform mask: colour writes off) writes the stencil
    // the next draws into the colour target still bound test: its depth goes where theirs does,
    // into the UI's only with the UI's colour target. Redirected under another target (the HUD's
    // own), the masks were lost to the draws they cut out (drawn into the guest depth): the HUD's
    // item icon strip was drawn whole, a grid of item icons over the screen (2026-10-28).
    const bool bine_depthOnly = std::ranges::none_of(
        std::span{bine_state.color_attachments}.first(bine_state.num_color_attachments),
        [](const auto& bine_color) { return bool(bine_color.image_view); });
    const auto& bine_cb0 = bine_regs.color_buffers[0];
    const bool bine_otherTarget =
        bine_depthOnly && bine_cb0 && !(upscaler->IsUiColorAddress(bine_cb0.Address()) ||
                               inf_taa_fsr->IsUiColorAddress(bine_cb0.Address()));
    // A pass whose colour goes to the FSR output needs an output-size depth; so does a depth-only
    // mask written for that colour target. Any other pass keeps the game's depth (and matches its
    // render-size colour target).
    bool bine_infDepth = false;
    if (inf_taa_fsr->Enabled() && !bine_otherTarget && (bine_redirect.color || bine_depthOnly)) {
        TemporalUpscaler::Target bine_depthTarget;
        if (inf_taa_fsr->RedirectDepth(bine_imageId, bine_depthTarget)) {
            bine_infDepth = true;
            bine_redirect.depth = true;
            bine_redirect.guest_extent = {bine_image.info.size.width, bine_image.info.size.height};
            bine_attachment.image_view = bine_depthTarget.view;
            bine_attachment.image_layout = bine_depthTarget.layout;
            bine_redirect.target = bine_depthTarget;
        }
    }
    if (!bine_infDepth && upscaler->Enabled() && !bine_otherTarget) {
        TemporalUpscaler::Target bine_depthTarget;
        bine_redirect.depth = upscaler->RedirectDepth(bine_imageId, bine_depthTarget);
        if (bine_redirect.depth) {
            bine_redirect.guest_extent = {bine_image.info.size.width, bine_image.info.size.height};
            bine_attachment.image_view = bine_depthTarget.view;
            bine_attachment.image_layout = bine_depthTarget.layout;
            bine_redirect.target = bine_depthTarget;
        }
    }
}

void Rasterizer::ApplyTargetRedirect(RenderState& bine_state, const TargetRedirect& bine_redirect,
                                         const DrawBindingContext& bine_ctx) {
    const auto& bine_cbDescs = bine_ctx.cb_descs;
    const auto& bine_dbDesc = bine_ctx.db_desc;
    // A pass drawn into the upscaler's output-size images (UI, display pass): every attachment
    // must be redirected; viewports and scissors are scaled.
    target_scale = {1.0f, 1.0f};
    ui_placement = {};
    if (!bine_redirect.color && !bine_redirect.depth) {
        return;
    }
    u32 bine_colorTargets = 0;
    for (u32 bine_cb = 0; bine_cb < bine_state.num_color_attachments; ++bine_cb) {
        bine_colorTargets += bine_state.color_attachments[bine_cb].image_view ? 1 : 0;
    }
    const bool bine_hasDepth = bool(bine_dbDesc.first);
    if ((bine_colorTargets > 0 && !bine_redirect.color) || (bine_hasDepth && !bine_redirect.depth) ||
        bine_colorTargets > 1) {
        static u32 bine_warned = 0;
        if (bine_warned < 8) {
            ++bine_warned;
            const auto bine_describe = [&](VideoCore::ImageId bine_id) {
                if (!bine_id) {
                    return std::string{"-"};
                }
                const auto& bine_info = texture_cache.GetImage(bine_id).info;
                return fmt::format("{:#x} {}x{} {}", bine_info.guest_address, bine_info.size.width,
                                   bine_info.size.height, vk::to_string(bine_info.pixel_format));
            };
            std::printf("Upscaler: pass not redirected (color %s: %s, depth %s: %s, %u "
                        "targets)\n",
                        bine_redirect.color ? "yes" : "no", bine_describe(bine_cbDescs[0].first).c_str(),
                        bine_redirect.depth ? "yes" : "no", bine_describe(bine_dbDesc.first).c_str(),
                        bine_state.num_color_attachments);
        }
        // Drawn at the game's size after all.
        if (bine_redirect.color) {
            bine_state.color_attachments[0].image_view = bine_redirect.original_color.first;
            bine_state.color_attachments[0].image_layout = bine_redirect.original_color.second;
        }
        if (bine_redirect.depth) {
            auto& bine_depthImage = texture_cache.GetImage(bine_dbDesc.first);
            bine_state.depth_stencil_attachment.image_view =
                *texture_cache.FindDepthTarget(bine_dbDesc.first, bine_dbDesc.second).image_view;
            bine_state.depth_stencil_attachment.image_layout = bine_depthImage.GetStateLayout();
        }
        return;
    }
    const auto& bine_regs = Regs();
    bine_state.width = bine_redirect.target.width;
    bine_state.height = bine_redirect.target.height;
    // The UI movie viewport is 1920x1080 even when the scene is 960x540: a native viewport (or
    // native window-space UI vertices) must not be doubled again. The final display copy still
    // uses the guest render-size coordinates.
    const auto& bine_viewport = bine_regs.viewports[0];
    const bool bine_nativeCoordinates =
        bine_redirect.target.native_ui &&
        (UiComposition::NativeViewport(bine_viewport.xscale * 2, bine_viewport.yscale * 2) ||
         (bine_regs.IsClipDisabled() && !bine_regs.viewport_control.xscale_enable &&
          !bine_regs.viewport_control.yscale_enable));
    target_scale = UiComposition::Scale(bine_redirect.guest_extent.first, bine_redirect.guest_extent.second,
                                        bine_redirect.target.width, bine_redirect.target.height,
                                        bine_nativeCoordinates);
    if (bine_redirect.color) {
        const VAddr bine_cb0Addr =
            bine_cbDescs[0].first ? texture_cache.GetImage(bine_cbDescs[0].first).info.guest_address
                                  : 0;
        if (bine_cb0Addr != 0 && !FrameCapture::IsDisplayBuffer(bine_cb0Addr)) {
            const VAddr bine_keptDepthAddr =
                (ui_redirect_env.color_addr == bine_cb0Addr) ? ui_redirect_env.depth_addr : 0;
            ui_redirect_env = {
                .color_addr = bine_cb0Addr,
                .depth_addr = bine_dbDesc.first
                                  ? texture_cache.GetImage(bine_dbDesc.first).info.guest_address
                                  : bine_keptDepthAddr,
                .guest_width = bine_redirect.guest_extent.first,
                .guest_height = bine_redirect.guest_extent.second,
                .output_width = bine_redirect.target.width,
                .output_height = bine_redirect.target.height,
                .native_ui = bine_redirect.target.native_ui,
            };
        }
    } else if (bine_redirect.depth && bine_dbDesc.first && ui_redirect_env.output_width != 0) {
        ui_redirect_env.depth_addr = texture_cache.GetImage(bine_dbDesc.first).info.guest_address;
    }
    if (const auto bine_edges = UiComposition::ScreenEdges(bine_redirect.target.width, bine_redirect.target.height);
        bine_nativeCoordinates && (bine_edges[0] < 1.0f || bine_edges[1] < 1.0f)) {
        ui_placement = {bine_edges[0], bine_edges[1]};
    }
}

RenderState Rasterizer::BeginRenderingFull(const GraphicsPipeline* bine_pipeline,
                                              DrawBindingContext& bine_ctx) {
    if (SettledCensus::Enabled()) {
        SettledCensus::OnFullBegin();
    }
    auto& bine_cbDescs = bine_ctx.cb_descs;
    auto& bine_dbDesc = bine_ctx.db_desc;
    auto& bine_pushData = bine_ctx.push_data;
    auto& bine_needsBarrier = bine_ctx.needs_barrier;
    auto& bine_attachmentFeedbackLoop = bine_ctx.attachment_feedback_loop;
    bine_attachmentFeedbackLoop = false;
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    // The G-buffer pass of an eligible scene starts the scene (reduced to the proxies from
    // here on).
    if (std::popcount(bine_key.mrt_mask & 0x7f) >= 5 && bine_dbDesc.first &&
        scene_targets->EligibleScene(texture_cache.GetImage(bine_dbDesc.first))) {
        scene_started = true;
    }
    std::optional<SceneResolution::Size> bine_passSize;
    const bool bine_reduced = ReducedPass(bine_pipeline, bine_ctx, bine_passSize);
    bine_pushData.scene_size = bine_reduced ? SceneResolution::Pack(scene_targets->ShaderSceneSize()) : 0;
    // BB_PASS_DUMP=scene-color0,scene-depth: the exact images this G-buffer pass binds. The
    // guest address can name another view, so the dump needs the image ids. Recorded here
    // (after binding, before any redirect) and not gated by the jitter: the jitter-0 reference
    // dumps its own run's targets too.
    if (std::popcount(bine_key.mrt_mask) >= 5 && bine_dbDesc.first) {
        const auto& bine_depth = texture_cache.GetImage(bine_dbDesc.first);
        scene_jitter.depth_id.store(bine_dbDesc.first.index, std::memory_order_relaxed);
        scene_jitter.depth_uid.store(bine_depth.image_uid, std::memory_order_relaxed);
        scene_jitter.depth.store(bine_depth.info.guest_address, std::memory_order_relaxed);
        u32 rec_w = bine_depth.info.size.width;
        u32 rec_h = bine_depth.info.size.height;
        if (bine_cbDescs[0].first) {
            const auto& bine_color = texture_cache.GetImage(bine_cbDescs[0].first);
            scene_jitter.color0_id.store(bine_cbDescs[0].first.index, std::memory_order_relaxed);
            scene_jitter.color0_uid.store(bine_color.image_uid, std::memory_order_relaxed);
            scene_jitter.color0.store(bine_color.info.guest_address, std::memory_order_relaxed);
            rec_w = bine_color.info.size.width;
            rec_h = bine_color.info.size.height;
        }
        scene_jitter.record_width.store(rec_w, std::memory_order_relaxed);
        scene_jitter.record_height.store(rec_h, std::memory_order_relaxed);
    }
    // bbport: the main G-buffer starts a frame for the inFAMOUS TAA replacement: it ends the
    // previous frame's UI redirect (the game reuses the TAA output's address here) and gives the
    // scene depth the game's velocity was computed with.
    if (inf_taa_fsr->Enabled() && std::popcount(bine_key.mrt_mask) >= 5 && bine_dbDesc.first) {
        inf_taa_fsr->OnGBuffer(bine_dbDesc.first);
    }

    RenderState bine_state;
    bine_state.width = instance.GetMaxFramebufferWidth();
    bine_state.height = instance.GetMaxFramebufferHeight();
    bine_state.num_layers = std::numeric_limits<u16>::max();
    TargetRedirect bine_redirect{};
    BindColorAttachments(bine_state, bine_key, bine_reduced, bine_redirect, bine_ctx);
    BindDepthAttachment(bine_state, bine_reduced, bine_redirect, bine_ctx);
    ApplyTargetRedirect(bine_state, bine_redirect, bine_ctx);
    ui_trace_draw.redirect = (bine_redirect.color ? 1u : 0u) | (bine_redirect.depth ? 2u : 0u) |
                             (bine_state.depth_stencil_attachment.has_stencil ? 4u : 0u);
    if (bine_state.num_layers == std::numeric_limits<u16>::max()) {
        bine_state.num_layers = 1;
    }
    if (bine_reduced) {
        // Half-resolution passes keep the scene's factor (proxy / native = scene / native scene).
        const auto bine_size = scene_targets->Size();
        const auto bine_native = scene_targets->Native();
        const auto bine_proxy = bine_passSize.value_or(bine_size);
        bine_state.width = bine_proxy.width;
        bine_state.height = bine_proxy.height;
        target_scale = {float(bine_size.width) / float(bine_native.width),
                        float(bine_size.height) / float(bine_native.height)};
    }
    if (FrameCapture::Active()) {
        std::array<const VideoCore::ImageInfo*, Gcn::NUM_COLOR_BUFFERS> bine_colors{};
        for (u32 bine_cb = 0; bine_cb < bine_state.num_color_attachments; ++bine_cb) {
            if (bine_cbDescs[bine_cb].first) {
                bine_colors[bine_cb] = &texture_cache.GetImage(bine_cbDescs[bine_cb].first).info;
            }
        }
        const auto* bine_depth = bine_dbDesc.first ? &texture_cache.GetImage(bine_dbDesc.first).info : nullptr;
        if (FrameCapture::BeginPass(bine_colors.data(), bine_state.num_color_attachments, bine_depth) ==
            FrameCapture::PassEvent::Ended) {
            FinishPickCapture();
        }
    }
    if (bine_key.motion_vectors) {
        object_motion->Attach(bine_state, bine_state.width, bine_state.height); // the G-buffer's motion target
    }
    return bine_state;
}

void Rasterizer::UiEdgeStretch(const GraphicsPipeline* bine_pipeline, DrawBindingContext& bine_ctx) {
    auto& bine_pushData = bine_ctx.push_data;
    const auto& bine_cbDescs = bine_ctx.cb_descs;
    const auto& bine_dbDesc = bine_ctx.db_desc;
    // BB_UI_DRAWS=<file>: while it exists, one frame's UI draws (on another aspect ratio, or in
    // the upscaler's UI phase) are logged (then it is removed).
    static const char* bine_traceFile = bb_env("BB_UI_DRAWS");
    if (bine_traceFile && (ui_placement.edge_x != 0.0f || upscaler->InUiPhase())) {
        static u64 bine_tracedFrame = ~0ull;
        const u64 bine_frame = BbStats::frame_number.load(std::memory_order_relaxed);
        static bool bine_tracing = false;
        if (bine_frame != bine_tracedFrame) {
            if (bine_tracing) {
                std::remove(bine_traceFile);
            }
            bine_tracing = false;
            if (std::FILE* bine_f = std::fopen(bine_traceFile, "r")) {
                std::fclose(bine_f);
                bine_tracing = true;
            }
            bine_tracedFrame = bine_frame;
        }
        if (bine_tracing) {
            const auto& bine_vs = bine_pipeline->GetStage(Shader::SwStage::Vertex);
            const auto* bine_ps = bine_pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            const auto& bine_vp = Regs().viewports[0];
            u32 bine_tw = 0, bine_th = 0;
            u64 bine_texAddr = 0;
            if (bine_ps) {
                const UiPrimaryTextureInfo bine_texInfo =
                    ResolveUiPrimaryTexture(bine_pipeline, bine_ps);
                if (bine_texInfo.has_texture && bine_texInfo.known) {
                    bine_tw = bine_texInfo.width;
                    bine_th = bine_texInfo.height;
                    bine_texAddr = bine_texInfo.address;
                }
            }
            const auto& bine_sc = Regs().screen_scissor;
            const auto& bine_wsc = Regs().window_scissor;
            const auto& bine_vsc = Regs().viewport_scissors[0];
            std::printf("UI draw: vs %016llx ps %016llx images %zu (%ux%u) clip %d indices %u viewport "
                        "%.0fx%.0f at %.0f,%.0f scissors screen %d,%d-%d,%d window %d,%d-%d,%d vp %d,%d-%d,%d "
                        "vport_scissor %d target %#llx %ux%u mrt %#x depth %u stencil %d/%d func %u "
                        "ref %u mask %u wmask %u\n", (unsigned long long)bine_vs.pgm_hash,
                        (unsigned long long)(bine_ps ? bine_ps->pgm_hash : 0), bine_ps ? bine_ps->images.size() : 0, bine_tw, bine_th,
                        Regs().IsClipDisabled() ? 0 : 1, Regs().num_indices, bine_vp.xscale * 2, bine_vp.yscale * 2,
                        bine_vp.xoffset, bine_vp.yoffset, bine_sc.top_left_x, bine_sc.top_left_y, bine_sc.bottom_right_x,
                        bine_sc.bottom_right_y, bine_wsc.top_left_x, bine_wsc.top_left_y, bine_wsc.bottom_right_x,
                        bine_wsc.bottom_right_y, bine_vsc.top_left_x, bine_vsc.top_left_y, bine_vsc.bottom_right_x,
                        bine_vsc.bottom_right_y, Regs().mode_control.vport_scissor_enable ? 1 : 0,
                        (unsigned long long)Regs().color_buffers[0].Address(),
                        bine_cbDescs[0].first ? texture_cache.GetImage(bine_cbDescs[0].first).info.size.width : 0,
                        bine_cbDescs[0].first ? texture_cache.GetImage(bine_cbDescs[0].first).info.size.height : 0,
                        bine_pipeline->GetGraphicsKey().mrt_mask, u32(bine_dbDesc.first.index),
                        Regs().depth_control.stencil_enable ? 1 : 0,
                        Regs().depth_buffer.StencilValid() ? 1 : 0,
                        u32(Regs().depth_control.stencil_ref_func),
                        u32(Regs().stencil_ref_front.stencil_test_val),
                        u32(Regs().stencil_ref_front.stencil_mask),
                        u32(Regs().stencil_ref_front.stencil_write_mask));
            const auto& bine_r = Regs().reg_array;
            std::printf("UI draw:   cmask %#x blend %#x ztest %d zfunc %u tex %#llx cliprule %#x "
                        "rects %x-%x %x-%x %x-%x %x-%x generic %x-%x woff %x ui_color %u ui_depth %u "
                        "sten ops %#x db_render %#x stencil_clear %#x state %#llx redirect %u\n",
                        Regs().color_target_mask.GetMask(0), std::bit_cast<u32>(Regs().blend_control[0]),
                        Regs().depth_control.depth_enable ? 1 : 0, u32(Regs().depth_control.depth_func),
                        (unsigned long long)bine_texAddr, bine_r[0xA083], bine_r[0xA084], bine_r[0xA085], bine_r[0xA086],
                        bine_r[0xA087], bine_r[0xA088], bine_r[0xA089], bine_r[0xA08A], bine_r[0xA08B], bine_r[0xA090], bine_r[0xA091],
                        bine_r[0xA080], u32(upscaler->RedirectState() >> 8 & 0xFFFFFFF),
                        u32(upscaler->RedirectState() >> 36), bine_r[0xA10B], bine_r[0xA000], bine_r[0xA00A],
                        (unsigned long long)(upscaler->RedirectState() & 0xFF), ui_trace_draw.redirect);
            // BB_UI_DRAWS_PS=<hex>: that pixel shader's draws also dump their vertex streams
            // and the vertex shader's first constant buffer.
            static const u64 bine_dumpPs = [] {
                const char* bine_s = bb_env("BB_UI_DRAWS_PS");
                return bine_s ? std::strtoull(bine_s, nullptr, 16) : 0ull;
            }();
            if (bine_ps && bine_ps->pgm_hash == bine_dumpPs) {
                if (const auto& bine_fetch = bine_pipeline->GetFetchShader()) {
                    for (const auto& bine_attrib : bine_fetch->attributes) {
                        const auto bine_vb = bine_attrib.GetSharp(bine_vs);
                        std::printf("UI draw:   attr %u base %#llx stride %u records %u fmt %u/%u:",
                                    u32(bine_attrib.semantic), (unsigned long long)bine_vb.base_address,
                                    u32(bine_vb.GetStride()), u32(bine_vb.num_records), u32(bine_vb.data_format),
                                    u32(bine_vb.num_format));
                        const auto* bine_f = reinterpret_cast<const u32*>(bine_vb.base_address);
                        for (u32 bine_i = 0; bine_vb.base_address && bine_i < std::min<u32>(bine_vb.num_records, 24); ++bine_i) {
                            const u32 bine_at = bine_i * u32(bine_vb.GetStride()) / 4;
                            std::printf(" (%08x %08x)", bine_f[bine_at], bine_f[bine_at + 1]);
                        }
                        std::printf("\n");
                    }
                }
                if (!bine_vs.buffers.empty()) {
                    const auto bine_cb = bine_vs.buffers[0].GetSharp(bine_vs);
                    const auto* bine_f = reinterpret_cast<const float*>(bine_cb.base_address);
                    std::printf("UI draw:   vs cb %#llx:", (unsigned long long)bine_cb.base_address);
                    for (u32 bine_i = 0; bine_cb.base_address && bine_i < 16; ++bine_i) {
                        std::printf(" %g", bine_f[bine_i]);
                    }
                    std::printf("\n");
                }
                const u32 bine_indexSize =
                    Regs().index_buffer_type.index_type == Gcn::IndexType::Index16 ? 2u : 4u;
                const VAddr bine_ib = Regs().index_base_address.Address<VAddr>() +
                                 u64(ui_trace_draw.index_offset) * bine_indexSize;
                std::printf("UI draw:   indices at %#llx (offset %u, indexed %d, size %u, base vertex "
                            "%u):",
                            (unsigned long long)bine_ib, ui_trace_draw.index_offset,
                            ui_trace_draw.is_indexed ? 1 : 0, bine_indexSize, Regs().index_offset);
                for (u32 bine_i = 0; bine_ib && bine_i < std::min<u32>(Regs().num_indices, 30); ++bine_i) {
                    std::printf(" %u", bine_indexSize == 2 ? u32(reinterpret_cast<const u16*>(bine_ib)[bine_i])
                                                       : reinterpret_cast<const u32*>(bine_ib)[bine_i]);
                }
                std::printf("\n");
            }
        }
    }
    // Every vertex shader but the motion vectors' has the corner snap (EmitUiEdgeStretch). A
    // picture over the whole screen (the title's: 2048x1024) keeps its proportions, and so does
    // text (its glyph sheet is 2048x2048). Masked content (Scaleform's masks are stencil tests:
    // the HUD's item icons slide in a strip much taller than their slot) and the masks stay.
    const auto& bine_regs = Regs();
    if (ui_placement.edge_x == 0.0f || bine_regs.IsClipDisabled() ||
        bine_pipeline->GetGraphicsKey().motion_vectors ||
        (bine_regs.depth_control.stencil_enable && bine_regs.depth_buffer.StencilValid())) {
        return;
    }
    const auto* bine_ps = bine_pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    // Experiment bit 32 (BB_TOGGLE_FILE, while the game runs): big textures stretched too.
    if (bine_ps && !BbToggle::Experiment(32)) {
        const UiPrimaryTextureInfo bine_texInfo = ResolveUiPrimaryTexture(bine_pipeline, bine_ps);
        if (bine_texInfo.has_texture &&
            (!bine_texInfo.known || bine_texInfo.width >= 2048u || bine_texInfo.height >= 2048u)) {
            return;
        }
    }
    bine_pushData.motion_param = UiComposition::EdgeParam(ui_placement.edge_x, ui_placement.edge_y,
                                                       bine_regs.viewports[0].yscale > 0.0f);
}

void Rasterizer::Resolve() {
    const auto& bine_regs = Regs();
    VideoCore::TextureCache::ImageDesc bine_srcDesc{bine_regs.color_buffers[0], CbExtent(0)};
    VideoCore::TextureCache::ImageDesc bine_dstDesc{bine_regs.color_buffers[1], CbExtent(1)};
    auto& bine_src = texture_cache.GetImage(texture_cache.FindImage(bine_srcDesc, true));
    const auto bine_dstId = texture_cache.FindImage(bine_dstDesc, true);
    auto& bine_dst = texture_cache.GetImage(bine_dstId);
    V2Ready::NoteWrittenTarget(bine_dstId, bine_dst.image_uid);
    const VAddr bine_srcAddress = bine_regs.color_buffers[0].Address();
    const VAddr bine_dstAddress = bine_regs.color_buffers[1].Address();
    ScopeMarker("Resolve:MRT0={:#x}:MRT1={:#x}", fmt::make_format_args(bine_srcAddress, bine_dstAddress),
                [&] {
                    runtime.ResolveImage(&bine_src, &bine_dst, bine_srcDesc.view_info.range,
                                         bine_dstDesc.view_info.range);
                });
}

void Rasterizer::DepthStencilCopy(bool bine_isDepth, bool bine_isStencil) {
    // From the depth/stencil surface read to the one written (DB_*_READ_BASE vs WRITE_BASE).
    const auto& bine_regs = Regs();
    const auto& bine_db = bine_regs.depth_buffer;
    const auto bine_desc = [&](bool bine_write) {
        return VideoCore::TextureCache::ImageDesc(bine_db, bine_regs.depth_view, bine_regs.depth_control,
                                                  bine_regs.depth_htile_data_base.GetAddress(),
                                                  DbExtent(), bine_write);
    };
    auto bine_readDesc = bine_desc(false);
    auto bine_writeDesc = bine_desc(true);
    auto& bine_readImage = texture_cache.GetImage(texture_cache.FindImage(bine_readDesc));
    const auto bine_writeId = texture_cache.FindImage(bine_writeDesc);
    auto& bine_writeImage = texture_cache.GetImage(bine_writeId);
    V2Ready::NoteWrittenTarget(bine_writeId, bine_writeImage.image_uid);
    VideoCore::SubresourceRange bine_range;
    bine_range.base.layer = bine_regs.depth_view.slice_start;
    bine_range.extent.layers = bine_regs.depth_view.NumSlices() - bine_range.base.layer;
    const VAddr bine_depthRead = bine_db.DepthAddress(), bine_stencilRead = bine_db.StencilAddress();
    const VAddr bine_depthWrite = bine_db.DepthWriteAddress(), bine_stencilWrite = bine_db.StencilWriteAddress();
    ScopeMarker("DepthStencilCopy:DR={:#x}:SR={:#x}:DW={:#x}:SW={:#x}",
                fmt::make_format_args(bine_depthRead, bine_stencilRead, bine_depthWrite, bine_stencilWrite),
                [&] { runtime.CopyDepthStencil(&bine_readImage, &bine_writeImage, bine_range); });
}

} // namespace Vulkan
