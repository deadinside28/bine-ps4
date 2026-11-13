// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, texture and sampler binding with the memoized descriptions, lookups and texture
// sets.

#include <atomic>
#include "shim/bb_env.h"
#include <cstring>
#include <unordered_map>
#include <chrono>
#include "bbport_button_prompts.h"
#include <unordered_set>
#include <mutex>
#include "render/raster_internal.h"
#include "upscale/vk_frame_generation.h"
#include "gnm_lib/bbport_gnm_objects.h"

namespace Vulkan {

namespace {

/// BB_SHADER_V2=verify2: remember the real image/view/layout of every sampled descriptor, for
/// the first differing draw's dump. Off in every other mode.
bool Verify2RecordViews() {
    static const bool bine_on = [] {
        return std::strcmp(bb_shader_v2_mode(), "verify2") == 0;
    }();
    return bine_on;
}

u64 SteadyNowMs() {
    const auto bine_now = std::chrono::steady_clock::now();
    return u64(std::chrono::duration_cast<std::chrono::milliseconds>(bine_now.time_since_epoch()).count());
}

} // namespace

Rasterizer::ImageDescCacheEntry& Rasterizer::CachedImageDescEntry(const Gcn::Image& bine_sharp,
                                                                   const Shader::ImageResource& bine_res,
                                                                   u64 bine_hash) {
    std::array<u64, 4> bine_key;
    std::memcpy(bine_key.data(), &bine_sharp, sizeof(bine_key));
    const u32 bine_flags = u32(bine_res.is_written) | u32(bine_res.is_depth) << 1 | u32(bine_res.is_array) << 2;
    // Two-way set associative: a frame binds a few thousand distinct T#s.
    auto* bine_set = &W().image_desc_cache[(bine_hash % (W().image_desc_cache.size() / 2)) * 2];
    const auto bine_matches = [&](const ImageDescCacheEntry& bine_e) {
        return bine_e.flags == bine_flags && bine_e.sharp == bine_key;
    };
    const bool bine_disabled = BbToggle::Disabled(BbToggle::ImageDescCache);
    ImageDescCacheEntry* bine_slot = nullptr;
    if (!bine_disabled && bine_matches(bine_set[0])) {
        bine_slot = &bine_set[0];
    } else if (!bine_disabled && bine_matches(bine_set[1])) {
        bine_slot = &bine_set[1];
    } else {
        // Replace the least recently used way that no binding of this call points at.
        bine_slot = bine_set[0].last_use <= bine_set[1].last_use ? &bine_set[0] : &bine_set[1];
        if (bine_slot->pinned == W().bind_epoch) {
            bine_slot = bine_slot == &bine_set[0] ? &bine_set[1] : &bine_set[0];
        }
        if (bine_slot->pinned == W().bind_epoch) {
            bine_slot = &W().image_desc_overflow.emplace_back();
        }
    }
    bine_slot->last_use = ++W().desc_use_counter;
    auto& bine_entry = *bine_slot;
    if (bine_entry.flags != bine_flags || bine_entry.sharp != bine_key ||
        BbToggle::Disabled(BbToggle::ImageDescCache)) {
        bine_entry.desc = VideoCore::TextureCache::ImageDesc{bine_sharp, bine_res};
        bine_entry.sharp = bine_key;
        bine_entry.flags = bine_flags;
        bine_entry.found_generation = ~0ULL;
        bine_entry.view_memo = {};
    }
    return bine_entry;
}

bool Rasterizer::TransitSampled(VideoCore::Image& bine_image,
                                const VideoCore::TextureCache::ImageDesc& bine_desc,
                                const VideoCore::Image::Binding& bine_binding, bool bine_isStorage) {
    // Also a storage image of this draw (its own descriptor) or a render target (a feedback
    // loop): the whole image in the general or feedback loop layout. Depth images are never
    // storage, and a feedback loop makes no sense for them.
    if ((bine_binding.force_general || bine_binding.is_target) && !bine_image.info.props.is_depth) {
        if (instance.IsAttachmentFeedbackLoopLayoutSupported() && bine_image.BindingState().is_target) {
            return runtime.Transit(&bine_image, vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT,
                                   vk::PipelineStageFlagBits2::eAllGraphics,
                                   vk::AccessFlagBits2::eShaderRead);
        }
        return runtime.Transit(&bine_image, (vk::ImageLayout::eGeneral),
                               (vk::PipelineStageFlagBits2::eAllCommands),
                               vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eNone);
    }
    // The native image as it is (SceneTargets::sampled_access).
    scene_targets->sampled_access = true;
    bool bine_result;
    if (bine_isStorage) {
        bine_result = runtime.Transit(&bine_image, (vk::ImageLayout::eGeneral),
                                 (vk::PipelineStageFlagBits2::eAllCommands),
                                 vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                                 bine_desc.view_info.range);
    } else {
        const auto bine_newLayout = bine_image.info.props.is_depth
                                        ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                        : vk::ImageLayout::eShaderReadOnlyOptimal;
        static const bool bine_texStateFast = !bb_env_off("BB_TEX_STATE_FAST");
        if (bine_texStateFast && !bine_image.scene_proxy &&
            bine_image.WholeInState(bine_newLayout, vk::AccessFlagBits2::eShaderRead,
                                    vk::PipelineStageFlagBits2::eAllCommands)) {
            scene_targets->sampled_access = false;
            return false;
        }
        bine_result = runtime.Transit(&bine_image, bine_newLayout,
                                 vk::PipelineStageFlagBits2::eAllCommands,
                                 vk::AccessFlagBits2::eShaderRead, bine_desc.view_info.range);
    }
    scene_targets->sampled_access = false;
    return bine_result;
}

/// Bloodborne's display pass (fragment shader 0x38d65b32): image 1 is the LUT each byte of the
/// finished frame goes through, sampler 0 reads it. Noted for frame generation's frames.
void Rasterizer::NoteDisplayLut(const Shader::Info& bine_stage, u32 bine_firstImageIdx,
                                const DrawBindingContext& bine_ctx) {
    const auto& bine_imageInfos = bine_ctx.image_infos;
    constexpr u64 bine_displayLutShader = 0x38d65b32;
    if (bine_stage.pgm_hash != bine_displayLutShader || bine_stage.images.size() != 2 ||
        bine_stage.samplers.size() != 1 || bine_imageInfos.size() < bine_firstImageIdx + 3) {
        return;
    }
    static bool bine_told = false;
    if (!bine_told) {
        bine_told = true;
        const auto bine_t = bine_stage.images[1].GetSharp(bine_stage);
        std::printf("Frame generation: the display LUT is a %ux%u image, type %u, %u layers, data "
                    "format %u, number format %u (array %d)\n",
                    u32(bine_t.width) + 1, u32(bine_t.height) + 1, u32(bine_t.GetType()), bine_t.NumLayers(),
                    u32(bine_t.GetDataFmt()), u32(bine_t.GetNumberFmt()), int(bine_stage.images[1].is_array));
    }
    if (auto* bine_generation = upscaler->GetFrameGeneration()) {
        bine_generation->NoteDisplayLut(bine_imageInfos[bine_firstImageIdx + 1].imageView,
                                   bine_imageInfos[bine_firstImageIdx + 2].sampler,
                                   bine_imageInfos[bine_firstImageIdx + 1].imageLayout);
    }
}

void Rasterizer::BindTextures(const Shader::Info& bine_stage, const PreparedStage* bine_prepared,
                              Shader::Backend::Bindings& bine_binding, u32& bine_writeIndex,
                              bool& bine_barrier, DrawBindingContext& bine_ctx, bool bine_onHelper) {
    auto& bine_imageInfos = bine_ctx.image_infos;
    auto& bine_setWrites = bine_ctx.set_writes;
    auto& bine_imageBindings = bine_ctx.image_bindings;
    auto& bine_imageBindingEntries = bine_ctx.image_binding_entries;
    auto& bine_boundImages = bine_ctx.bound_images;
    const float bine_samplerLodBias = bine_ctx.sampler_lod_bias;
    const bool bine_pipelineIsCompute = bine_ctx.pipeline_is_compute;
    BB_SECTION(BindTextures);
    const u32 bine_firstImageIdx = bine_imageInfos.size();
    // The T#s and their description hashes: from the prepared draw, else read here once. The
    // texture set memo needs the hashes (98 % of the PC's sets came from it); without draw
    // preparation workers (Steam Deck, 4-thread CPUs) every draw bound each texture anew.
    const Gcn::Image* bine_sharps = bine_prepared ? bine_prepared->image_sharps : nullptr;
    const u64* bine_hashes = bine_prepared ? bine_prepared->image_hashes : nullptr;
    std::array<Gcn::Image, TextureSet::MaxImages> bine_localSharps;
    std::array<u64, TextureSet::MaxImages> bine_localHashes;
    // BB_FAST_TEXTURE_SET: without a draw preparation there is no per-image hash to reuse; the
    // set is keyed by one hash over the raw T#s instead (ImageDescHash is then only computed
    // where a set misses and resolves).
    const bool bine_fastSet = FastTextureSet();
    if (!bine_prepared && !bine_onHelper && !bine_stage.images.empty() &&
        bine_stage.images.size() <= TextureSet::MaxImages &&
        !BbToggle::Disabled(BbToggle::TextureSetMemo)) {
        for (u32 bine_i = 0; bine_i < bine_stage.images.size(); ++bine_i) {
            bine_localSharps[bine_i] = bine_stage.images[bine_i].GetSharp(bine_stage);
            if (!bine_fastSet) {
                bine_localHashes[bine_i] = ImageDescHash(bine_localSharps[bine_i], bine_stage.images[bine_i]);
            }
        }
        bine_sharps = bine_localSharps.data();
        if (!bine_fastSet) {
            bine_hashes = bine_localHashes.data();
        }
    }
    TextureSet* bine_setSlot = nullptr;
    if (!bine_onHelper && BindTexturesFromSet(bine_stage, bine_hashes, bine_sharps, bine_firstImageIdx, bine_barrier, bine_setSlot, bine_ctx)) {
        if (BbGnmObjects::Enabled()) {
            for (u32 bine_i = 0; bine_i < bine_stage.images.size(); ++bine_i) {
                const auto& bine_tsharp =
                    bine_sharps ? bine_sharps[bine_i] : bine_stage.images[bine_i].GetSharp(bine_stage);
                BbGnmObjects::CountTsharp(bine_tsharp.Address(), u32(bine_tsharp.GetDataFmt()),
                                          u32(bine_tsharp.width), u32(bine_tsharp.height),
                                          bine_tsharp.NumLevels());
            }
        }
        // Descriptor writes: one per image (no mip arrays in a memoized set).
        for (u32 bine_i = 0; bine_i < bine_stage.images.size(); ++bine_i) {
            bine_setWrites[bine_writeIndex++] = vk::WriteDescriptorSet{
                .dstBinding = bine_binding.unified++,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eSampledImage,
                .pImageInfo = &bine_imageInfos[bine_firstImageIdx + bine_i],
            };
        }
        if (!(bine_fastSet && bine_setSlot != nullptr && !Verify2RecordViews() &&
              BindSamplersFromSet(*bine_setSlot, bine_stage, bine_prepared, bine_binding,
                                  bine_writeIndex, bine_ctx))) {
            // A sampler GC (or a state the set cannot remember) refreshes the set's samplers.
            BindSamplers(bine_stage, bine_prepared, bine_binding, bine_writeIndex, bine_ctx,
                         bine_fastSet ? bine_setSlot : nullptr);
        }
        NoteDisplayLut(bine_stage, bine_firstImageIdx, bine_ctx);
        return;
    }
    bine_imageBindings.clear();
    bine_imageBindingEntries.clear();
    W().image_desc_overflow.clear();
    W().image_desc_storage.clear();
    ++W().bind_epoch;
    // To emulate storing to explicit mip levels, build a descriptor array with each mip level.
    boost::container::small_vector<u32, 8> bine_imageDescriptorArraySizes;
    // TextureSetMemo: what this call resolves, to remember when the set qualifies.
    std::array<TextureSetEntry, TextureSet::MaxImages> bine_resolved{};
    bool bine_setOk = bine_setSlot != nullptr;
    bool bine_setStored = false;
    // SampleSceneProxies: bindings that may read a reduced scene proxy instead of the native
    // image (normalized sampling only; see Shader::ImageResource::needs_native).
    boost::container::small_vector<bool, 16> bine_bindingProxyOk;
    const bool bine_sampleProxies = !BbToggle::Disabled(BbToggle::SampleSceneProxies) &&
                                !bine_onHelper && scene_targets->Reduced();
    // An invalid T# binds a null descriptor.
    const auto bine_bindNull = [&] {
        bine_imageBindings.emplace_back(VideoCore::ImageId{}, &W().image_desc_storage.emplace_back());
        bine_imageBindingEntries.push_back(nullptr);
        bine_bindingProxyOk.push_back(false);
        bine_imageDescriptorArraySizes.push_back(1);
    };

    for (u32 bine_imageIndex = 0; bine_imageIndex < bine_stage.images.size(); ++bine_imageIndex) {
        const auto& bine_imageDesc = bine_stage.images[bine_imageIndex];
        const auto bine_tsharp =
            bine_sharps ? bine_sharps[bine_imageIndex] : bine_imageDesc.GetSharp(bine_stage);
        if (BbGnmObjects::Enabled()) {
            BbGnmObjects::CountTsharp(bine_tsharp.Address(), u32(bine_tsharp.GetDataFmt()),
                                      u32(bine_tsharp.width), u32(bine_tsharp.height),
                                      bine_tsharp.NumLevels());
        }
        // bbport: a hash lookup per texture per draw for a diagnostic only.
        static const bool bine_warnMeta = bb_env("BB_WARN_META_TEXTURE") != nullptr;
        if (bine_warnMeta && texture_cache.IsMeta(bine_tsharp.Address())) {
            LOG_WARNING(Render_Vulkan, "Unexpected metadata read by a shader (texture)");
        }

        const auto bine_dataFmt = bine_tsharp.GetDataFmt();
        const auto bine_numFmt = bine_tsharp.GetNumberFmt();
        if (bine_tsharp.Address() == 0 || bine_dataFmt == Gcn::DataFormat::FormatInvalid) {
            bine_bindNull();
            continue;
        }

        if (!memory->IsValidGpuMapping(bine_tsharp.Address(), 0) ||
            !IsKnownFormat(bine_dataFmt, bine_numFmt) ||
            (bine_imageDesc.is_depth &&
             !GcnToVk::IsFormatDepthCompatible(GcnToVk::SurfaceFormat(bine_dataFmt, bine_numFmt)))) {
            LOG_WARNING(Render_Vulkan,
                        "Rejecting invalid T# address={:#x}, pitch={}, width={}, "
                        "data_format={}, num_format={}",
                        bine_tsharp.Address(), bine_tsharp.pitch, bine_tsharp.width, static_cast<u32>(bine_dataFmt),
                        static_cast<u32>(bine_numFmt));
            bine_bindNull();
            continue;
        }

        const Shader::MipStorageFallbackMode bine_mipFallbackMode = bine_imageDesc.mip_fallback_mode;
        // Same as image_desc.NumBindings(stage), without fetching the T# again.
        const u32 bine_numBindings =
            bine_mipFallbackMode == Shader::MipStorageFallbackMode::DynamicIndex
                ? static_cast<u32>(bine_tsharp.last_level - bine_tsharp.base_level + 1)
                : 1u;
        const bool bine_proxyCandidate = bine_sampleProxies && bine_numBindings == 1 &&
                                     !bine_imageDesc.needs_native && !bine_imageDesc.is_written &&
                                     bine_mipFallbackMode == Shader::MipStorageFallbackMode::None;

        auto& bine_descEntry =
            bine_hashes ? CachedImageDescEntry(bine_tsharp, bine_imageDesc, bine_hashes[bine_imageIndex])
                     : CachedImageDescEntry(bine_tsharp, bine_imageDesc);
        // BB_SCENE_DEBUG: proxied scene targets this binding reads at the native size, and why.
        const auto bine_debugNative = [&](const VideoCore::Image& bine_image) {
            if (!scene_debug_frame || bine_proxyCandidate || !bine_image.scene_proxy) return;
            std::printf("Scene native read: %s %016llx %s %ux%u needs_native %d written %d "
                        "bindings %u mip_fallback %d\n",
                        bine_stage.sw_stage == Shader::SwStage::Compute ? "cs" : "gfx",
                        (unsigned long long)bine_stage.pgm_hash,
                        vk::to_string(bine_image.info.pixel_format).c_str(), bine_image.info.size.width,
                        bine_image.info.size.height, int(bine_imageDesc.needs_native),
                        int(bine_imageDesc.is_written), bine_numBindings, int(bine_mipFallbackMode));
        };
        // The image bound: a stencil image with an associated depth image is read through the
        // depth-stencil image; one bound twice and written is used in the general layout.
        const auto bine_markBound = [&](VideoCore::ImageId& bine_imageId) {
            auto* bine_image = &texture_cache.GetImage(bine_imageId);
            if (const auto bine_depthImageId = texture_cache.GetAssociatedDepth(*bine_image)) {
                bine_imageId = bine_depthImageId;
                bine_image = &texture_cache.GetImage(bine_imageId);
            }
            bine_debugNative(*bine_image);
            if (bine_image->BindingState().is_bound) {
                const bool bine_wasGeneral = bine_image->BindingState().force_general != 0;
                bine_image->BindingState().force_general |= bine_imageDesc.is_written;
                if (!bine_wasGeneral && bine_image->BindingState().force_general) {
                    VideoCore::BumpImageStateEpoch();
                }
            }
            bine_image->BindingState().is_bound = 1u;
        };
        for (u32 bine_i = 0; bine_i < bine_numBindings; bine_i++) {
            // bbport: a plain binding (no mip override) of the same T# resolves to the same image
            // while no image was registered or unregistered.
            const VAddr bine_tsharpAddress = bine_descEntry.desc.info.guest_address;
            const u64 bine_tsharpSize = bine_descEntry.desc.info.guest_size;
            if (bine_mipFallbackMode == Shader::MipStorageFallbackMode::None &&
                texture_cache.HoldsRangeGeneration(bine_descEntry.found_generation, bine_tsharpAddress,
                                                   bine_tsharpSize) &&
                !BbToggle::Disabled(BbToggle::TextureBindingMemo)) {
                bine_descEntry.pinned = W().bind_epoch;
                auto& [image_id, _] =
                    bine_imageBindings.emplace_back(bine_descEntry.found_id, &bine_descEntry.found_desc);
                bine_imageBindingEntries.push_back(&bine_descEntry);
                bine_bindingProxyOk.push_back(bine_proxyCandidate);
                texture_cache.MarkFound(image_id);
                bine_markBound(image_id);
                continue;
            }
            auto& bine_desc = W().image_desc_storage.emplace_back(bine_descEntry.desc);
            auto& [image_id, _] = bine_imageBindings.emplace_back(VideoCore::ImageId{}, &bine_desc);
            bine_imageBindingEntries.push_back(nullptr);
            bine_bindingProxyOk.push_back(bine_proxyCandidate);

            if (bine_mipFallbackMode == Shader::MipStorageFallbackMode::ConstantIndex) {
                ASSERT(bine_numBindings == 1);
                bine_desc.view_info.range.base.level += bine_imageDesc.constant_mip_index;
                bine_desc.view_info.range.extent.levels = 1;
            } else if (bine_mipFallbackMode == Shader::MipStorageFallbackMode::DynamicIndex) {
                bine_desc.view_info.range.base.level += bine_i;
                bine_desc.view_info.range.extent.levels = 1;
            }

            const u64 bine_generation = texture_cache.RangeGeneration(bine_tsharpAddress, bine_tsharpSize);
            image_id = texture_cache.FindImage(bine_desc);
            if (bine_mipFallbackMode == Shader::MipStorageFallbackMode::None &&
                bine_generation == texture_cache.RangeGeneration(bine_tsharpAddress, bine_tsharpSize) &&
                bine_descEntry.pinned != W().bind_epoch) {
                bine_descEntry.found_generation = bine_generation;
                bine_descEntry.found_id = image_id;
                bine_descEntry.found_desc = bine_desc;
                bine_descEntry.view_memo = {};
            }
            bine_markBound(image_id);
        }

        bine_imageDescriptorArraySizes.push_back(bine_numBindings);
    }

    // Second pass to re-bind images that were updated after binding
    for (u32 bine_bindingIndex = 0; bine_bindingIndex < bine_imageBindings.size(); ++bine_bindingIndex) {
        auto& [image_id, desc_ptr] = bine_imageBindings[bine_bindingIndex];
        auto* bine_memoEntry = bine_imageBindingEntries[bine_bindingIndex];
        const auto& bine_desc = *desc_ptr;
        bool bine_isStorage = bine_desc.type == VideoCore::TextureCache::BindingType::Storage;
        if (!image_id) {
            bine_imageInfos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
            if (Verify2RecordViews()) {
                bine_ctx.NoteSampledView({}, VK_NULL_HANDLE, vk::ImageLayout::eGeneral, nullptr);
            }
        } else {
            if (auto& bine_oldImage = texture_cache.GetImage(image_id);
                bine_oldImage.BindingState().needs_rebind) {
                bine_oldImage.BindingState() = {};
                auto& bine_rebindDesc = W().image_desc_storage.emplace_back(bine_desc);
                desc_ptr = &bine_rebindDesc;
                image_id = texture_cache.FindImage(bine_rebindDesc);
                bine_memoEntry = nullptr;
                bine_setOk = false;
            }

            bine_boundImages.emplace_back(image_id);

            auto& bine_image = texture_cache.GetImage(image_id);
            auto& bine_imageView = texture_cache.FindTexture(
                image_id, bine_desc, bine_memoEntry ? &bine_memoEntry->view_memo : nullptr, !bine_onHelper);
            const auto bine_binding = bine_image.BindingState();

            // BB_PROMPT_TRACE=1: a 32x32 texture holding a key guide icon's bytes, and the image
            // the cache found for it (once per address).
            if (static const bool bine_trace = bb_env("BB_PROMPT_TRACE") != nullptr;
                bine_trace && bine_desc.info.size.width <= 128 && bine_desc.info.size.height <= 128) {
                static std::mutex bine_tracedMutex;
                static std::unordered_set<VAddr> bine_traced;
                const VAddr bine_address = bine_desc.info.guest_address;
                std::scoped_lock bine_lock{bine_tracedMutex};
                if (bine_traced.insert(bine_address).second) {
                    // Uncompressed ones are saved as they are in memory (out/present/tex_*.raw).
                    if (!bine_desc.info.props.is_block && bine_desc.info.num_bits == 32 &&
                        bine_desc.info.size.width <= 64 && bine_desc.info.size.height <= 64) {
                        char bine_path[256];
                        std::snprintf(bine_path, sizeof(bine_path), "out/present/tex_%llx_%ux%u_t%u.raw",
                                      (unsigned long long)bine_address, bine_desc.info.size.width,
                                      bine_desc.info.size.height, u32(bine_desc.info.tile_mode));
                        if (FILE* bine_f = std::fopen(bine_path, "wb")) {
                            std::fwrite(reinterpret_cast<const void*>(bine_address), 1,
                                        std::min<u32>(bine_desc.info.guest_size, 64 * 64 * 4), bine_f);
                            std::fclose(bine_f);
                        }
                    }
                    std::printf("Prompt trace: bound %#llx %ux%u %s (icon %u) -> image %#llx %ux%u "
                                "levels %u flag %u at %llu ms\n",
                                (unsigned long long)bine_address, bine_desc.info.size.width,
                                bine_desc.info.size.height, vk::to_string(bine_desc.info.pixel_format).c_str(),
                                bine_desc.info.guest_size >= 1024 ?
                                BbPrompts::IconOf(reinterpret_cast<const void*>(bine_address), 1024) : 0,
                                (unsigned long long)bine_image.info.guest_address, bine_image.info.size.width,
                                bine_image.info.size.height, bine_image.info.resources.levels, u32(bine_image.Content().prompt_icon),
                                (unsigned long long)SteadyNowMs());
                }
            }
            // BB_UI_TEXTURE_LOG=<file>: when the file appears, every texture the UI draws of the
            // next 2 s bind (once each), for finding what a HUD element samples.
            if (static const char* bine_uiLog = bb_env("BB_UI_TEXTURE_LOG");
                bine_uiLog && upscaler->Enabled() && upscaler->InUiPhase()) {
                static std::atomic<u64> bine_untilMs{0};
                static std::mutex bine_uiMutex;
                static std::unordered_set<VAddr> bine_uiSeen;
                const u64 bine_nowMs = SteadyNowMs();
                if (bine_untilMs.load() == 0 && std::remove(bine_uiLog) == 0) {
                    bine_untilMs = bine_nowMs + 2000;
                }
                if (bine_nowMs < bine_untilMs.load()) {
                    std::scoped_lock bine_lock{bine_uiMutex};
                    if (bine_uiSeen.insert(bine_desc.info.guest_address).second) {
                        // BC7 atlases' contents as the GPU holds them (out/present).
                        if (bine_desc.info.pixel_format == vk::Format::eBc7UnormBlock &&
                            bine_image.info.size.width >= 512) {
                            static int bine_dumped = 0;
                            scheduler.EndRendering();
                            const vk::Image bine_vkImage = bine_image.GetImage();
                            const u32 bine_w = bine_image.info.size.width, bine_h = bine_image.info.size.height;
                            const int bine_index = bine_dumped++;
                            scheduler.Record([this, bine_vkImage, bine_w, bine_h, bine_index](vk::CommandBuffer bine_cmdbuf) {
                                Vulkan::DumpRaw(instance, scheduler, bine_cmdbuf, bine_vkImage, bine_w, bine_h, 1, bine_index,
                                                "uiatlas", "bc7");
                            });
                        }
                        std::printf("UI texture: %#llx %ux%u levels %u %s tile %u -> image %#llx %ux%u\n",
                                    (unsigned long long)bine_desc.info.guest_address, bine_desc.info.size.width,
                                    bine_desc.info.size.height, bine_desc.info.resources.levels,
                                    vk::to_string(bine_desc.info.pixel_format).c_str(),
                                    u32(bine_desc.info.tile_mode),
                                    (unsigned long long)bine_image.info.guest_address,
                                    bine_image.info.size.width, bine_image.info.size.height);
                    }
                }
            }
            // BB_PROMPT_TRACE=1: larger block-compressed textures rescanned for an icon's micro
            // tile (the game may copy icons into an atlas on the GPU), every 5 s per address.
            if (static const bool bine_traceAtlas = bb_env("BB_PROMPT_TRACE") != nullptr;
                bine_traceAtlas && bine_desc.info.props.is_block) {
                static std::mutex bine_scanMutex;
                static std::unordered_map<VAddr, u64> bine_scanned;
                const VAddr bine_address = bine_desc.info.guest_address;
                const u64 bine_nowMs = SteadyNowMs();
                bool bine_scan = false;
                {
                    std::scoped_lock bine_lock{bine_scanMutex};
                    auto& bine_last = bine_scanned[bine_address];
                    if (bine_nowMs - bine_last > 5000) {
                        bine_last = bine_nowMs;
                        bine_scan = true;
                    }
                }
                if (bine_scan) {
                    const auto* bine_bytes = reinterpret_cast<const u8*>(bine_address);
                    // Any 16-byte block of the cross icon (KG_Cancel, 2) with colour in it: blocks
                    // stay whole whatever the layout.
                    if (const u8* bine_cancel = BbPrompts::IconBytes(2)) {
                        u32 bine_hits = 0, bine_first = 0;
                        for (u32 bine_offset = 0; bine_offset + 16 <= bine_desc.info.guest_size; bine_offset += 16) {
                            for (u32 bine_b : {27u, 28u, 35u, 36u}) {
                                if (std::memcmp(bine_bytes + bine_offset, bine_cancel + bine_b * 16, 16) == 0) {
                                    if (!bine_hits++) bine_first = bine_offset;
                                }
                            }
                        }
                        if (bine_hits) {
                            std::printf("Prompt trace: %u cross blocks in bound %#llx %ux%u %s from %#x\n",
                                        bine_hits, (unsigned long long)bine_address, bine_desc.info.size.width,
                                        bine_desc.info.size.height,
                                        vk::to_string(bine_desc.info.pixel_format).c_str(), bine_first);
                        }
                    }
                    for (u32 bine_offset = 0; bine_offset + 1024 <= bine_desc.info.guest_size; bine_offset += 1024) {
                        if (const u32 bine_icon = BbPrompts::IconOf(bine_bytes + bine_offset, 1024)) {
                            std::printf("Prompt trace: icon %u in bound %#llx %ux%u %s at %#x\n", bine_icon,
                                        (unsigned long long)bine_address, bine_desc.info.size.width,
                                        bine_desc.info.size.height,
                                        vk::to_string(bine_desc.info.pixel_format).c_str(), bine_offset);
                        }
                    }
                }
            }
            // bbport: one of the game's key guide icons, drawn by the port for the device in use
            // (vk_button_prompts.h). Not remembered in the texture set: the device may change.
            // A copy the GPU made (DMA) is recognised here, by its bytes in memory.
            if (bine_image.MaybePromptIcon() && prompts->Active()) {
                bine_image.Content().prompt_icon =
                    u8(BbPrompts::IconOf(reinterpret_cast<const void*>(bine_image.info.guest_address), 1024));
            }
            if (bine_image.Content().prompt_atlas && !bine_isStorage && prompts->Active()) {
                if (const vk::ImageView bine_atlas = prompts->AtlasView(runtime, bine_image, bine_desc.view_info)) {
                    bine_image.Content().usage.texture = 1u;
                    bine_imageInfos.emplace_back(VK_NULL_HANDLE, bine_atlas, vk::ImageLayout::eShaderReadOnlyOptimal);
                    if (Verify2RecordViews()) {
                        bine_ctx.NoteSampledView(image_id, bine_atlas, vk::ImageLayout::eShaderReadOnlyOptimal,
                                        &bine_image);
                    }
                    bine_setOk = false;
                    continue;
                }
            }
            if (bine_image.Content().prompt_icon && !bine_isStorage && prompts->Active()) {
                if (const vk::ImageView bine_icon = prompts->View(bine_image.Content().prompt_icon, bine_desc.view_info)) {
                    bine_image.Content().usage.texture = 1u;
                    bine_imageInfos.emplace_back(VK_NULL_HANDLE, bine_icon, vk::ImageLayout::eShaderReadOnlyOptimal);
                    if (Verify2RecordViews()) {
                        bine_ctx.NoteSampledView(image_id, bine_icon, vk::ImageLayout::eShaderReadOnlyOptimal,
                                        &bine_image);
                    }
                    bine_setOk = false;
                    continue;
                }
            }

            // bbport: a proxied scene image sampled with normalized coordinates reads the proxy:
            // no resample to the native size (the native image is not touched).
            if (bine_bindingProxyOk[bine_bindingIndex] && !bine_isStorage && !bine_binding.force_general &&
                !bine_binding.is_target &&
                !(upscaler->Enabled() && upscaler->RedirectsSampled(image_id)) &&
                !(inf_taa_fsr->Enabled() && inf_taa_fsr->RedirectsSampled(image_id))) {
                if (const auto bine_proxy = scene_targets->SampleProxy(bine_image, bine_desc.view_info)) {
                    bine_image.Content().usage.texture = 1u;
                    bine_imageInfos.emplace_back(VK_NULL_HANDLE, bine_proxy->view, bine_proxy->layout);
                    if (Verify2RecordViews()) {
                        bine_ctx.NoteSampledView(image_id, bine_proxy->view, bine_proxy->layout, &bine_image);
                    }
                    if (bine_setOk && bine_bindingIndex < bine_resolved.size()) {
                        bine_resolved[bine_bindingIndex] = {image_id, bine_proxy->view, bine_image.backing,
                                                   bine_desc.view_info.range, true};
                    }
                    ++W().proxy_samples;
                    continue;
                }
            }
            bine_barrier |= TransitSampled(bine_image, bine_desc, bine_binding, bine_isStorage);
            bine_image.Content().usage.storage |= bine_isStorage;
            bine_image.Content().usage.texture |= !bine_isStorage;
            if (FrameCapture::Active()) {
                FrameCapture::Sampled(bine_image.info, bine_isStorage);
                const auto& bine_range = bine_desc.view_info.range;
                if (bine_image.info.resources.layers > 1 || bine_range.base.layer ||
                    bine_desc.view_info.type != Gcn::ImageType::Color2D) {
                    FrameCapture::Pending(fmt::format(
                        "  view {:#x} {}: type {} layers {}+{} of {} (image type {})",
                        bine_image.info.guest_address, bine_isStorage ? "storage" : "sampled",
                        u32(bine_desc.view_info.type), bine_range.base.layer, bine_range.extent.layers,
                        bine_image.info.resources.layers, u32(bine_image.info.type)));
                }
            }

            vk::ImageView bine_view = *bine_imageView.image_view;
            vk::ImageLayout bine_layout = bine_image.GetStateLayout();
            if (!(inf_taa_fsr->Enabled() &&
                  inf_taa_fsr->RedirectSampled(image_id, bine_imageView.info, bine_view, bine_layout)) &&
                upscaler->Enabled()) {
                // bbport: the display pass reads the upscaled frame (scaled presets).
                upscaler->RedirectSampled(image_id, bine_imageView.info, bine_view, bine_layout);
            }
            bine_imageInfos.emplace_back(VK_NULL_HANDLE, bine_view, bine_layout);
            if (Verify2RecordViews()) {
                bine_ctx.NoteSampledView(image_id, bine_view, bine_layout, &bine_image);
            }
            if (bine_setOk && bine_bindingIndex < bine_resolved.size()) {
                bine_resolved[bine_bindingIndex] = {image_id, *bine_imageView.image_view, bine_image.backing,
                                           bine_desc.view_info.range};
                bine_resolved[bine_bindingIndex].address = bine_desc.info.guest_address;
                bine_resolved[bine_bindingIndex].size = bine_desc.info.guest_size;
                bine_setOk = !bine_isStorage && !bine_binding.force_general && !bine_binding.is_target;
                if (!bine_setOk) {
                    ++W().texture_set_unstored[bine_isStorage ? 0 : bine_binding.force_general ? 1 : 2];
                }
            }
        }
    }
    if (bine_setOk && bine_imageBindings.size() == bine_stage.images.size()) {
        // Remember the set: the same T#s resolve the same way while no image is (un)registered.
        bine_setSlot->scene_generation = scene_targets->Generation();
        bine_setSlot->count = static_cast<u32>(bine_stage.images.size());
        std::copy_n(bine_resolved.begin(), bine_setSlot->count, bine_setSlot->entries.begin());
        bine_setSlot->generation = TextureSetGeneration(*bine_setSlot);
        bine_setStored = true;
    } else if (bine_setSlot) {
        if (bine_setOk) {
            ++W().texture_set_unstored[3]; // fewer bindings than images
        }
        bine_setSlot->key = 0;
        bine_setSlot->sampler_count = 0;
        bine_setSlot->sampler_epoch = 0;
    }

    // One descriptor write per image resource: an array of single-level views for dynamic mip
    // indices.
    u32 bine_infoIndex = bine_firstImageIdx;
    u32 bine_bindingIndex = 0;
    for (const u32 bine_arraySize : bine_imageDescriptorArraySizes) {
        const bool bine_isStorage = bine_imageBindings[bine_bindingIndex].second->type ==
                                VideoCore::TextureCache::BindingType::Storage;
        bine_setWrites[bine_writeIndex++] = vk::WriteDescriptorSet{
            .dstBinding = bine_binding.unified,
            .descriptorCount = bine_arraySize,
            .descriptorType =
                bine_isStorage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage,
            .pImageInfo = &bine_imageInfos[bine_infoIndex],
        };
        bine_infoIndex += bine_arraySize;
        bine_bindingIndex += bine_arraySize;
        bine_binding.unified += bine_arraySize;
    }

    BindSamplers(bine_stage, bine_prepared, bine_binding, bine_writeIndex, bine_ctx,
                 bine_setStored ? bine_setSlot : nullptr);
    NoteDisplayLut(bine_stage, bine_firstImageIdx, bine_ctx);
}

// bbport: the PS4 build samples most scene textures with little or no anisotropic filtering.
// Behind the temporal upscaler the output shows the detail of the output's mip level, and
// surfaces seen at a grazing angle (stairs, floors, walls along the view) stay blurred.
// Mipmapped linear samplers of graphics draws get BB_ANISO (16; 0 = the game's) times.
static int ForcedAnisoRatio() {
    static const int bine_forced = [] {
        const char* bine_value = bb_env("BB_ANISO");
        return bine_value ? std::atoi(bine_value) : 16;
    }();
    return bine_forced;
}

bool Rasterizer::ForceAnisoWanted() noexcept {
    return ForcedAnisoRatio() > 1 && !BbToggle::Disabled(BbToggle::ForcedAniso);
}

void Rasterizer::ForceAnisotropy(Gcn::Sampler& bine_sharp, bool bine_isDepth,
                                 const DrawBindingContext& bine_ctx) const {
    const bool bine_pipelineIsCompute = bine_ctx.pipeline_is_compute;
    // The toggle and the forced ratio first: the census below cost an atomic and MaxAniso() on
    // every sampler descriptor when forcing was off, which is most of what this function cost.
    if (!ForceAnisoWanted() || bine_isDepth || bine_pipelineIsCompute) {
        return;
    }
    // The game's filters, once per kind: min filter, mip filter, ratio.
    static std::atomic<u64> bine_seen{0};
    const u32 bine_kind = u32(bine_sharp.xy_min_filter) * 3 * 5 + u32(bine_sharp.mip_filter) * 5 +
                     u32(bine_sharp.max_aniso);
    if (bine_kind < 64 && !(bine_seen.fetch_or(1ull << bine_kind) & (1ull << bine_kind))) {
        std::printf("Sampler: game uses min filter %u, mip filter %u, anisotropy %.0fx\n",
                    u32(bine_sharp.xy_min_filter), u32(bine_sharp.mip_filter), bine_sharp.MaxAniso());
    }
    if (bine_sharp.mip_filter == Gcn::MipFilter::None ||
        (bine_sharp.xy_min_filter != Gcn::Filter::Bilinear &&
         bine_sharp.xy_min_filter != Gcn::Filter::AnisoLinear)) {
        return;
    }
    const int bine_forced = ForcedAnisoRatio();
    const auto bine_ratio = bine_forced >= 16 ? Gcn::AnisoRatio::Sixteen
        : bine_forced >= 8 ? Gcn::AnisoRatio::Eight
        : bine_forced >= 4 ? Gcn::AnisoRatio::Four : Gcn::AnisoRatio::Two;
    // MaxAniso()'s value without the float conversion (this comparison alone was 2.7 % of the
    // draw thread): the S# field clamped to the 16x enum, as MaxAniso does.
    const u32 bine_current =
        1u << std::min<u32>(u32(bine_sharp.max_aniso), u32(Gcn::AnisoRatio::Sixteen));
    if (Gcn::IsAnisoFilter(bine_sharp.xy_min_filter) && bine_current >= u32(bine_forced)) {
        return;
    }
    bine_sharp.xy_min_filter = Gcn::Filter::AnisoLinear;
    if (bine_sharp.xy_mag_filter == Gcn::Filter::Bilinear) {
        bine_sharp.xy_mag_filter = Gcn::Filter::AnisoLinear;
    }
    bine_sharp.max_aniso = bine_ratio;
}

bool Rasterizer::FastTextureSet() {
    static const bool bine_on = !bb_env_off("BB_FAST_TEXTURE_SET");
    return bine_on;
}

u64 Rasterizer::FastImageSetKey(const Shader::Info& bine_stage, const Gcn::Image* bine_sharps) {
    const u32 bine_count = static_cast<u32>(bine_stage.images.size());
    // The resource flags are part of the set (a T# sampled as a depth or array resource is another
    // binding): two bits an image, in order.
    u64 bine_flags = 0;
    for (u32 bine_i = 0; bine_i < bine_count; ++bine_i) {
        bine_flags |= (u64(bine_stage.images[bine_i].is_depth) |
                       (u64(bine_stage.images[bine_i].is_array) << 1))
                      << (2 * bine_i);
    }
    const u64 bine_seed =
        (reinterpret_cast<u64>(&bine_stage) * 0x9E3779B97F4A7C15ull) ^ bine_flags;
    return XXH3_64bits_withSeed(bine_sharps, bine_count * sizeof(Gcn::Image), bine_seed);
}

u64 Rasterizer::SamplerSetKey(const Shader::Info& bine_stage, const Gcn::Sampler* bine_sharps,
                              float bine_lodBias, VAddr bine_borderBase, bool bine_forceAniso) {
    const u32 bine_count = static_cast<u32>(bine_stage.samplers.size());
    u32 bine_lod = 0;
    std::memcpy(&bine_lod, &bine_lodBias, sizeof(bine_lod));
    // The depth flag changes the sampler (its bias is dropped): one bit a sampler.
    u32 bine_flags = 0;
    for (u32 bine_i = 0; bine_i < bine_count; ++bine_i) {
        bine_flags |= u32(bine_stage.samplers[bine_i].is_depth) << bine_i;
    }
    u64 bine_seed = bine_borderBase * 0x9E3779B97F4A7C15ull;
    bine_seed ^= u64(bine_lod) << 32;
    bine_seed ^= u64(bine_flags) << 16;
    bine_seed ^= bine_forceAniso ? 0xD1B54A32D192ED03ull : 0;
    // 0 marks "no samplers remembered".
    return XXH3_64bits_withSeed(bine_sharps, bine_count * sizeof(Gcn::Sampler), bine_seed) | 1;
}

bool Rasterizer::BindSamplersFromSet(const TextureSet& bine_set, const Shader::Info& bine_stage,
                                     const PreparedStage* bine_prepared,
                                     Shader::Backend::Bindings& bine_binding, u32& bine_writeIndex,
                                     DrawBindingContext& bine_ctx) {
    const u32 bine_count = static_cast<u32>(bine_stage.samplers.size());
    if (bine_count == 0) {
        return true; // nothing to bind: the set's samplers are the empty set too
    }
    if (bine_count > TextureSet::MaxSamplers || bine_set.sampler_count != bine_count ||
        bine_set.sampler_key == 0 ||
        bine_set.sampler_epoch != texture_cache.SamplerEpoch()) {
        return false;
    }
    std::array<Gcn::Sampler, TextureSet::MaxSamplers> bine_sharps;
    for (u32 bine_i = 0; bine_i < bine_count; ++bine_i) {
        bine_sharps[bine_i] = bine_prepared ? bine_prepared->sampler_sharps[bine_i]
                                            : bine_stage.samplers[bine_i].GetSharp(bine_stage);
    }
    if (bine_set.sampler_key != SamplerSetKey(bine_stage, bine_sharps.data(), bine_ctx.sampler_lod_bias,
                                              Regs().ta_bc_base.Address<VAddr>(),
                                              ForceAnisoWanted())) {
        return false;
    }
    for (u32 bine_i = 0; bine_i < bine_count; ++bine_i) {
        bine_ctx.image_infos.emplace_back(bine_set.samplers[bine_i], VK_NULL_HANDLE,
                                          vk::ImageLayout::eGeneral);
        auto& bine_setWrite = bine_ctx.set_writes[bine_writeIndex++];
        bine_setWrite.dstSet = VK_NULL_HANDLE;
        bine_setWrite.dstBinding = bine_binding.unified++;
        bine_setWrite.dstArrayElement = 0;
        bine_setWrite.descriptorCount = 1;
        bine_setWrite.descriptorType = vk::DescriptorType::eSampler;
        bine_setWrite.pImageInfo = &bine_ctx.image_infos.back();
    }
    return true;
}

void Rasterizer::BindSamplers(const Shader::Info& bine_stage, const PreparedStage* bine_prepared,
                              Shader::Backend::Bindings& bine_binding, u32& bine_writeIndex,
                              DrawBindingContext& bine_ctx, TextureSet* bine_sink) {
    auto& bine_imageInfos = bine_ctx.image_infos;
    auto& bine_setWrites = bine_ctx.set_writes;
    const float bine_samplerLodBias = bine_ctx.sampler_lod_bias;
    const bool bine_pipelineIsCompute = bine_ctx.pipeline_is_compute;
    const u32 bine_count = static_cast<u32>(bine_stage.samplers.size());
    std::array<Gcn::Sampler, TextureSet::MaxSamplers> bine_sharps;
    const bool bine_sinkUsable =
        bine_sink != nullptr && bine_count <= TextureSet::MaxSamplers && !Verify2RecordViews();
    const u64 bine_samplerEpoch = bine_sinkUsable ? texture_cache.SamplerEpoch() : 0;
    for (u32 bine_samplerIndex = 0; bine_samplerIndex < bine_count; ++bine_samplerIndex) {
        const auto& bine_sampler = bine_stage.samplers[bine_samplerIndex];
        auto bine_ssharp =
            bine_prepared ? bine_prepared->sampler_sharps[bine_samplerIndex] : bine_sampler.GetSharp(bine_stage);
        if (bine_sinkUsable) {
            bine_sharps[bine_samplerIndex] = bine_ssharp; // as the game wrote it, before forcing
        }
        if (ForceAnisoWanted()) {
            ForceAnisotropy(bine_ssharp, bine_sampler.is_depth, bine_ctx);
        }
        const auto bine_vkSampler = texture_cache.GetSampler(
            bine_ssharp, Regs().ta_bc_base, bine_sampler.is_depth, bine_sampler.is_depth ? 0.0f : bine_samplerLodBias);
        if (bine_sinkUsable) {
            bine_sink->samplers[bine_samplerIndex] = bine_vkSampler;
        }
        if (Verify2RecordViews()) {
            bine_ctx.NoteSampledSampler(bine_vkSampler, bine_ssharp, bine_binding.unified, bine_sampler.is_depth);
        }
        bine_imageInfos.emplace_back(bine_vkSampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        auto& bine_setWrite = bine_setWrites[bine_writeIndex++];
        bine_setWrite.dstSet = VK_NULL_HANDLE;
        bine_setWrite.dstBinding = bine_binding.unified++;
        bine_setWrite.dstArrayElement = 0;
        bine_setWrite.descriptorCount = 1;
        bine_setWrite.descriptorType = vk::DescriptorType::eSampler;
        bine_setWrite.pImageInfo = &bine_imageInfos.back();
    }
    if (bine_sink != nullptr) {
        // Remember for the next draw of the set (or drop what an unusable set had). A sampler GC
        // during the loop has destroyed handles it returned: drop the memo then too.
        const bool bine_kept = bine_sinkUsable && bine_count != 0 &&
                               bine_samplerEpoch == texture_cache.SamplerEpoch();
        bine_sink->sampler_count = bine_kept ? bine_count : 0;
        bine_sink->sampler_epoch = bine_kept ? bine_samplerEpoch : 0;
        bine_sink->sampler_key =
            bine_kept ? SamplerSetKey(bine_stage, bine_sharps.data(), bine_samplerLodBias,
                                      Regs().ta_bc_base.Address<VAddr>(), ForceAnisoWanted())
                      : 0;
    }
}

u64 Rasterizer::TextureSetGeneration(const TextureSet& bine_set) const {
    u64 bine_generation = 0;
    for (u32 bine_i = 0; bine_i < bine_set.count; ++bine_i) {
        const auto& bine_entry = bine_set.entries[bine_i];
        if (bine_entry.id) {
            bine_generation += texture_cache.RangeGeneration(bine_entry.address, bine_entry.size);
        }
    }
    return bine_generation;
}

bool Rasterizer::BindTexturesFromSet(const Shader::Info& bine_stage, const u64* bine_imageHashes,
                                     const Gcn::Image* bine_sharps, u32 bine_firstImageIdx,
                                     bool& bine_barrier, TextureSet*& bine_slot,
                                     DrawBindingContext& bine_ctx) {
    auto& bine_imageInfos = bine_ctx.image_infos;
    auto& bine_setWrites = bine_ctx.set_writes;
    auto& bine_imageBindings = bine_ctx.image_bindings;
    auto& bine_imageBindingEntries = bine_ctx.image_binding_entries;
    auto& bine_boundImages = bine_ctx.bound_images;
    const u32 bine_count = static_cast<u32>(bine_stage.images.size());
    // BB_FAST_TEXTURE_SET without a prepared draw: no per-image hashes were computed, so one hash
    // over the raw T#s is the key (kind 1). A prepared draw's hashes are already there (kind 0).
    const bool bine_fast = FastTextureSet() && bine_imageHashes == nullptr && bine_sharps != nullptr;
    if ((!bine_fast && bine_imageHashes == nullptr) || bine_count == 0 ||
        bine_count > TextureSet::MaxImages || BbToggle::Disabled(BbToggle::TextureSetMemo) ||
        FrameCapture::Active()) {
        return false;
    }
    for (const auto& bine_image : bine_stage.images) {
        if (bine_image.is_written || bine_image.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
            return false;
        }
    }
    const u32 bine_kind = bine_fast ? 1u : 0u;
    u64 bine_key = bine_fast ? FastImageSetKey(bine_stage, bine_sharps)
                             : XXH3_64bits_withSeed(bine_imageHashes, bine_count * sizeof(u64),
                                                    reinterpret_cast<u64>(&bine_stage));
    bine_key |= 1; // 0 marks an empty slot
    // Four ways per bucket: a set of T#s shared by a material's draws should stay despite the
    // other materials of the scene that hash to the same bucket (the direct mapping collided).
    // Bit 0 is the empty-slot marker, so the bucket comes from the bits above it: masking the
    // key itself would use only the odd buckets.
    const size_t bine_bucket = (bine_key >> 1) & (TextureSetBuckets - 1);
    TextureSet* const bine_base = &W().texture_sets[bine_bucket * TextureSetWays];
    TextureSet* bine_set = nullptr;
    bool bine_sameKey = false;
    for (u32 bine_way = 0; bine_way < TextureSetWays; ++bine_way) {
        TextureSet& bine_candidate = bine_base[bine_way];
        if (bine_candidate.key != bine_key || bine_candidate.kind != bine_kind) {
            continue;
        }
        bine_sameKey = true;
        if (bine_candidate.stage == &bine_stage && bine_candidate.count == bine_count) {
            bine_set = &bine_candidate;
            break;
        }
    }
    if (bine_set == nullptr) {
        // Not remembered: an empty way, else round-robin within the bucket.
        bine_set = &bine_base[W().texture_set_clock[bine_bucket]++ & (TextureSetWays - 1)];
        for (u32 bine_way = 0; bine_way < TextureSetWays; ++bine_way) {
            if (bine_base[bine_way].key == 0) {
                bine_set = &bine_base[bine_way];
                break;
            }
        }
        ++W().texture_set_why[bine_sameKey ? 3 : 0];
        ++W().texture_set_misses;
        bine_set->key = bine_key;
        bine_set->kind = bine_kind;
        bine_set->stage = &bine_stage;
        bine_set->count = 0;
        bine_set->generation = ~0ull;
        bine_set->sampler_count = 0;
        bine_set->sampler_key = 0;
        bine_set->sampler_epoch = 0;
        if (!bine_fast) {
            std::copy_n(bine_imageHashes, bine_count, bine_set->hashes.begin());
        }
        bine_slot = bine_set;
        return false;
    }
    bine_slot = bine_set;
    const bool bine_sameSet =
        bine_set->scene_generation == scene_targets->Generation() &&
        (bine_fast || std::equal(bine_set->hashes.begin(), bine_set->hashes.begin() + bine_count,
                                 bine_imageHashes));
    if (!bine_sameSet) {
        ++W().texture_set_why[3];
        ++W().texture_set_misses;
        bine_set->count = 0;
        bine_set->generation = ~0ull;
        bine_set->sampler_count = 0;
        bine_set->sampler_key = 0;
        bine_set->sampler_epoch = 0;
        if (!bine_fast) {
            std::copy_n(bine_imageHashes, bine_count, bine_set->hashes.begin());
        }
        return false;
    }
    if (bine_set->generation != TextureSetGeneration(*bine_set)) {
        ++W().texture_set_why[1];
        ++W().texture_set_misses;
        bine_set->generation = ~0ull;
        return false;
    }
    // Every image still has the backing its view belongs to and needs no refresh.
    for (u32 bine_i = 0; bine_i < bine_count; ++bine_i) {
        const auto& bine_entry = bine_set->entries[bine_i];
        if (!bine_entry.id) {
            continue;
        }
        auto& bine_image = texture_cache.GetImage(bine_entry.id);
        // A key guide icon the GPU copied in, recognised by its bytes (then not from the set).
        if (bine_image.MaybePromptIcon() && prompts->Active()) {
            bine_image.Content().prompt_icon =
                u8(BbPrompts::IconOf(reinterpret_cast<const void*>(bine_image.info.guest_address), 1024));
        }
        // Proxy entries need a current proxy; native entries of a proxied image go through
        // BindTextures, which may sample the proxy instead.
        const bool bine_proxiesOn = !BbToggle::Disabled(BbToggle::SampleSceneProxies);
        if (bine_image.backing != bine_entry.backing || bine_image.BindingState().needs_rebind ||
            bine_image.BindingState().is_target || !texture_cache.IsUpToDate(bine_entry.id) ||
            ((bine_image.Content().prompt_icon || bine_image.Content().prompt_atlas) && prompts->Active()) ||
            (bine_entry.proxy ? !bine_proxiesOn ||
                               !scene_targets->ProxyCurrent(bine_image, bine_entry.range.base.level,
                                                            bine_entry.range.extent.levels)
                         : bine_image.scene_proxy && bine_proxiesOn) ||
            (upscaler->Enabled() && upscaler->RedirectsSampled(bine_entry.id)) ||
            (inf_taa_fsr->Enabled() && inf_taa_fsr->RedirectsSampled(bine_entry.id))) {
            ++W().texture_set_why[2];
            ++W().texture_set_misses;
            bine_set->generation = ~0ull;
            return false;
        }
    }
    ++W().texture_set_hits;
    // The slot stays for BindTextures: a hit also reuses the set's samplers.
    for (u32 bine_i = 0; bine_i < bine_count; ++bine_i) {
        const auto& bine_entry = bine_set->entries[bine_i];
        if (!bine_entry.id) {
            bine_imageInfos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
            if (Verify2RecordViews()) {
                bine_ctx.NoteSampledView({}, VK_NULL_HANDLE, vk::ImageLayout::eGeneral, nullptr);
            }
            continue;
        }
        texture_cache.MarkFound(bine_entry.id);
        auto& bine_image = texture_cache.GetImage(bine_entry.id);
        bine_image.BindingState().is_bound = 1u;
        bine_boundImages.emplace_back(bine_entry.id);
        bine_image.Content().usage.texture = 1u;
        if (bine_entry.proxy) {
            const vk::ImageLayout bine_layout =
                scene_targets->PrepareSample(bine_image, bine_entry.range.base.level);
            bine_imageInfos.emplace_back(VK_NULL_HANDLE, bine_entry.view, bine_layout);
            if (Verify2RecordViews()) {
                bine_ctx.NoteSampledView(bine_entry.id, bine_entry.view, bine_layout, &bine_image);
            }
            ++W().proxy_samples;
            continue;
        }
        const auto bine_newLayout = bine_image.info.props.is_depth
                                    ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                    : vk::ImageLayout::eShaderReadOnlyOptimal;
        // BB_TEX_STATE_FAST: the same set bound again while nothing changed its images (the common
        // case: level textures stay sampled for many draws) needs no transition at all. Skip the
        // call for images already wholly in the target state and access, including the stage the
        // transition would record (the bind passes eAllCommands). A scene proxy is left to
        // Transit: it may have to resolve the proxy first.
        static const bool bine_texStateFast = !bb_env_off("BB_TEX_STATE_FAST");
        if (!bine_texStateFast || bine_image.scene_proxy ||
            !bine_image.WholeInState(bine_newLayout, vk::AccessFlagBits2::eShaderRead,
                               vk::PipelineStageFlagBits2::eAllCommands)) {
            bine_barrier |= runtime.Transit(&bine_image, bine_newLayout,
                                       vk::PipelineStageFlagBits2::eAllCommands,
                                       vk::AccessFlagBits2::eShaderRead, bine_entry.range);
        }
        bine_imageInfos.emplace_back(VK_NULL_HANDLE, bine_entry.view, bine_image.GetStateLayout());
        if (Verify2RecordViews()) {
            bine_ctx.NoteSampledView(bine_entry.id, bine_entry.view, bine_image.GetStateLayout(), &bine_image);
        }
    }
    (void)bine_firstImageIdx;
    return true;
}

} // namespace Vulkan
