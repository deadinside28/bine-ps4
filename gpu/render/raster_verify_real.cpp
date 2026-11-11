// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_SHADER_V2=verify2. The real draw/dispatch is recorded with the v2
// modules and then with the old pipeline into the real targets; copies to host and restores in
// between let the comparison see blend, depth/stencil and the whole MRT state, and leave the old
// result in the frame.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <set>
#include <vector>

#include <vulkan/vulkan_format_traits.hpp>

#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "render/shader_v2_real_verify.h"
#include "render/v2_bind_tables.h"
#include "shader/v2/plan/plan.h"

namespace Vulkan {

namespace {

const char* V2KindName(ShaderV2::DescriptorKind kind) {
    switch (kind) {
    case ShaderV2::DescriptorKind::StorageBuffer:
        return "buffer";
    case ShaderV2::DescriptorKind::Constants:
        return "constants";
    case ShaderV2::DescriptorKind::SampledImage:
        return "image";
    case ShaderV2::DescriptorKind::StorageImage:
        return "storage-image";
    case ShaderV2::DescriptorKind::Sampler:
        return "sampler";
    case ShaderV2::DescriptorKind::GdsBuffer:
        return "gds";
    case ShaderV2::DescriptorKind::BdaPageTable:
        return "page-table";
    }
    return "?";
}

void DumpWords(const char* who, std::span<const u32> words, u32 limit) {
    const u32 count = std::min<u32>(u32(words.size()), limit);
    for (u32 at = 0; at < count; at += 8) {
        std::printf("V2 verify2 bind: %s [%u]", who, at);
        for (u32 i = at; i < std::min<u32>(at + 8, count); ++i) {
            std::printf(" %08x", words[i]);
        }
        std::printf("\n");
    }
}

void DumpStageData(const char* who, const Shader::Info& stage) {
    std::printf("V2 verify2 bind: %s stage %016llx sw %u program_base %#llx ud %zu flat %zu\n",
                who, static_cast<unsigned long long>(stage.pgm_hash), u32(stage.sw_stage),
                static_cast<unsigned long long>(stage.ProgramBase()), stage.UserData().size(),
                stage.FlatUserData().size());
    DumpWords(who, stage.UserData(), 64);
    DumpWords(who, stage.FlatUserData(), 128);
}

void DumpSharp(const char* who, u32 index, const ::Gcn::Image& sharp,
               const Shader::ImageResource* res, const VideoCore::Image* bound) {
    std::array<u64, 2> raw{};
    std::memcpy(raw.data(), &sharp, sizeof(raw));
    std::printf("V2 verify2 bind: %s #%u T# %016llx%016llx addr %#llx %ux%u d%u lvl %u..%u "
                "arr %u..%u pitch %u tile %u dfmt %u nfmt %u type %u minlod %u",
                who, index, static_cast<unsigned long long>(raw[0]),
                static_cast<unsigned long long>(raw[1]),
                static_cast<unsigned long long>(sharp.Address()), u32(sharp.width) + 1,
                u32(sharp.height) + 1, u32(sharp.depth) + 1, u32(sharp.base_level),
                u32(sharp.last_level), u32(sharp.base_array), u32(sharp.last_array),
                sharp.Pitch(), u32(sharp.tiling_index), u32(sharp.data_format),
                u32(sharp.num_format), u32(sharp.type), u32(sharp.min_lod));
    if (res != nullptr) {
        std::printf(" res depth%d array%d written%d native%d mipfb%d cmip%u", int(res->is_depth),
                    int(res->is_array), int(res->is_written), int(res->needs_native),
                    int(res->mip_fallback_mode), u32(res->constant_mip_index));
    }
    if (bound != nullptr) {
        std::printf(" -> img %#llx size %u %ux%u lv %u tile %u %s bits %u samples %u",
                    static_cast<unsigned long long>(bound->info.guest_address),
                    bound->info.guest_size, bound->info.size.width, bound->info.size.height,
                    bound->info.resources.levels, u32(bound->info.tile_mode),
                    vk::to_string(bound->info.pixel_format).c_str(), bound->info.num_bits,
                    bound->info.num_samples);
    }
    std::printf("\n");
}

void DumpSampler(const char* who, u32 index, const ::Gcn::Sampler& s) {
    std::array<u64, 2> raw{};
    std::memcpy(raw.data(), &s, sizeof(raw));
    std::printf("V2 verify2 bind: %s #%u S# %016llx%016llx clamp %u/%u/%u aniso %u cmp %u "
                "unnorm%d thresh %u trunc %u degamma%d bias %d filter %u/%u mip %u "
                "lod %.3f..%.3f bias %.3f border %u\n",
                who, index, static_cast<unsigned long long>(raw[0]),
                static_cast<unsigned long long>(raw[1]), u32(s.clamp_x), u32(s.clamp_y),
                u32(s.clamp_z), u32(s.max_aniso), u32(s.depth_compare_func),
                int(s.force_unnormalized), u32(s.aniso_threshold), int(s.mc_coord_trunc),
                int(s.force_degamma), int(s.aniso_bias), u32(s.xy_mag_filter),
                u32(s.xy_min_filter), u32(s.mip_filter), s.MinLod(), s.MaxLod(), s.LodBias(),
                u32(s.border_color_type));
}

void DumpBufferSharp(const char* who, u32 index, const ::Gcn::Buffer& b,
                     const Shader::BufferResource* res) {
    std::array<u64, 2> raw{};
    std::memcpy(raw.data(), &b, sizeof(::Gcn::Buffer));
    std::printf("V2 verify2 bind: %s #%u V# %016llx%016llx addr %#llx rec %u stride %u "
                "cache_swz %u swz %u elem %u index_stride %u tid %u dfmt %u nfmt %u type %u",
                who, index, static_cast<unsigned long long>(raw[0]),
                static_cast<unsigned long long>(raw[1]),
                static_cast<unsigned long long>(b.base_address), b.num_records, u32(b.stride),
                u32(b.cache_swizzle), u32(b.swizzle_enable), u32(b.element_size),
                u32(b.index_stride), u32(b.add_tid_enable), u32(b.data_format),
                u32(b.num_format), u32(b.type));
    if (res != nullptr) {
        std::printf(" res written%d formatted%d", int(res->is_written), int(res->is_formatted));
    }
    std::printf("\n");
}

void DumpV2Descriptor(const ShaderV2::DescriptorBinding& d, std::span<const u32> flat) {
    std::array<u32, 8> dwords{};
    const bool readable = V2BindTables::Resolve(d, flat, dwords);
    std::printf("V2 verify2 bind: v2 %s binding %u dwords %u table %02x usage %04x edits %08x "
                "readable %d src",
                V2KindName(d.kind), d.binding, u32(d.dwords), u32(d.table_mask), u32(d.usage),
                d.sampler_edits, int(readable));
    for (u32 i = 0; i < d.dwords && i < 8; ++i) {
        std::printf(" %u%s", d.source[i], (d.table_mask & (1u << i)) != 0 ? "@t" : "");
    }
    std::printf(" toff");
    for (u32 i = 0; i < d.dwords && i < 8; ++i) {
        std::printf(" %u", d.table_offset[i]);
    }
    std::printf(" imm");
    for (u32 i = 0; i < d.dwords && i < 8; ++i) {
        std::printf(" %08x", d.immediate[i]);
    }
    std::printf(" dwords");
    for (u32 i = 0; i < d.dwords && i < 8; ++i) {
        std::printf(" %08x", dwords[i]);
    }
    std::printf("\n");
    if (!readable) {
        return;
    }
    if (d.kind == ShaderV2::DescriptorKind::SampledImage ||
        d.kind == ShaderV2::DescriptorKind::StorageImage) {
        ::Gcn::Image sharp{};
        std::memcpy(&sharp, dwords.data(), sizeof(sharp));
        DumpSharp("v2", d.binding, sharp, nullptr, nullptr);
        std::printf("V2 verify2 bind: v2 desc is_depth %d is_array %d is_written %d "
                    "needs_native 1 mip_fallback none\n",
                    int((d.usage & u32(GcnV2::Plan::UsageCompare)) != 0),
                    int((d.usage & u32(GcnV2::Plan::UsageArray)) != 0), 0);
    } else if (d.kind == ShaderV2::DescriptorKind::Sampler) {
        ::Gcn::Sampler s{};
        std::memcpy(&s, dwords.data(), sizeof(s));
        DumpSampler("v2", d.binding, s);
    } else if (d.kind == ShaderV2::DescriptorKind::StorageBuffer) {
        ::Gcn::Buffer b{};
        std::memcpy(&b, dwords.data(), sizeof(::Gcn::Buffer));
        DumpBufferSharp("v2", d.binding, b, nullptr);
    }
}

template <typename Buffers>
void DumpBoundBuffers(const char* who, const Buffers& buffers) {
    std::printf("V2 verify2 bind: %s bound buffers %zu\n", who, buffers.size());
    for (u32 i = 0; i < buffers.size(); ++i) {
        const auto& b = buffers[i];
        std::printf("V2 verify2 bind: %s buffer #%u guest %#llx size %u offset %llu written %d "
                    "host %llu bytes\n",
                    who, i, static_cast<unsigned long long>(b.guest), b.size,
                    static_cast<unsigned long long>(b.offset), int(b.is_written),
                    static_cast<unsigned long long>(b.buffer != nullptr ? b.buffer->SizeBytes() : u64{0}));
    }
}

template <typename Ids>
void DumpBoundImages(const char* who, VideoCore::TextureCache& cache, const Ids& ids) {
    std::printf("V2 verify2 bind: %s bound images %zu\n", who, ids.size());
    for (u32 i = 0; i < ids.size(); ++i) {
        if (!ids[i]) {
            std::printf("V2 verify2 bind: %s image #%u null\n", who, i);
            continue;
        }
        const auto& image = cache.GetImage(ids[i]);
        std::printf("V2 verify2 bind: %s image #%u id %u %#llx size %u %ux%u lv %u tile %u %s "
                    "bits %u samples %u skip %u\n",
                    who, i, ids[i].index, static_cast<unsigned long long>(image.info.guest_address),
                    image.info.guest_size, image.info.size.width, image.info.size.height,
                    image.info.resources.levels, u32(image.info.tile_mode),
                    vk::to_string(image.info.pixel_format).c_str(), image.info.num_bits,
                    image.info.num_samples, u32(image.info.skip_levels));
    }
}

template <typename Ctx>
void DumpSampledViews(const char* who, VideoCore::TextureCache& cache, const Ctx& ctx) {
    std::printf("V2 verify2 bind: %s sampled descriptors %zu\n", who, ctx.sampled_views.size());
    for (u32 i = 0; i < ctx.sampled_views.size(); ++i) {
        const auto& r = ctx.sampled_views[i];
        if (!r.image_id) {
            std::printf("V2 verify2 bind: %s sampled #%u null view %p layout %s\n", who, i,
                        (void*)static_cast<VkImageView>(r.view),
                        vk::to_string(r.layout).c_str());
            continue;
        }
        auto& image = cache.GetImage(r.image_id);
        std::printf("V2 verify2 bind: %s sampled #%u id %u view %p layout %s image %p "
                    "guest %#llx size %u %ux%u fmt %s bits %u type %u levels %u layers %u "
                    "samples %u aspect %x tile %u depth %d target %u bound %u general %u "
                    "now %s\n",
                    who, i, r.image_id.index, (void*)static_cast<VkImageView>(r.view),
                    vk::to_string(r.layout).c_str(), (void*)static_cast<VkImage>(image.GetImage()),
                    static_cast<unsigned long long>(image.info.guest_address),
                    image.info.guest_size, image.info.size.width, image.info.size.height,
                    vk::to_string(image.info.pixel_format).c_str(), image.info.num_bits,
                    u32(image.info.type), image.info.resources.levels,
                    image.info.resources.layers, image.info.num_samples, u32(image.aspect_mask),
                    u32(image.info.tile_mode), int(image.info.props.is_depth), r.is_target,
                    r.is_bound, r.force_general,
                    vk::to_string(image.backing->state.layout).c_str());
        bool found = false;
        for (u32 v = 0; v < image.backing->image_view_ids.size(); ++v) {
            const auto& view = cache.GetImageView(image.backing->image_view_ids[v]);
            if (*view.image_view != r.view) {
                continue;
            }
            found = true;
            const auto& info = image.backing->image_view_infos[v];
            std::printf("V2 verify2 bind: %s   view fmt %s type %u lvl %u+%u layer %u+%u "
                        "map %u/%u/%u/%u minlod %u storage %d\n",
                        who, vk::to_string(info.format).c_str(), u32(info.type),
                        info.range.base.level, info.range.extent.levels, info.range.base.layer,
                        info.range.extent.layers, u32(info.mapping.r), u32(info.mapping.g),
                        u32(info.mapping.b), u32(info.mapping.a), info.min_lod,
                        int(info.is_storage));
        }
        if (!found) {
            std::printf("V2 verify2 bind: %s   view is not one of this image's cached views\n",
                        who);
        }
    }
}

template <typename Ctx>
void DumpSampledSamplers(const char* who, const Ctx& ctx) {
    std::printf("V2 verify2 bind: %s samplers %zu\n", who, ctx.sampled_samplers.size());
    for (u32 i = 0; i < ctx.sampled_samplers.size(); ++i) {
        const auto& s = ctx.sampled_samplers[i];
        std::printf("V2 verify2 bind: %s sampler #%u binding %u handle %p depth %d S# %016llx%016llx\n",
                    who, i, s.binding, (void*)static_cast<VkSampler>(s.sampler), int(s.depth),
                    static_cast<unsigned long long>(s.sharp[0]),
                    static_cast<unsigned long long>(s.sharp[1]));
    }
}

void DumpKey(const char* who, const GraphicsPipelineKey& key) {
    std::printf("V2 verify2 bind: %s key attachments %u mrt %x samples %u/%u zfmt %u stfmt %u "
                "clamp %u prim %u poly %u clipspace %u provoking %u depthclip %u logic %u "
                "cbshader %08x motion %u v2stages %x\n",
                who, key.num_color_attachments, key.mrt_mask, key.num_samples, key.depth_samples,
                u32(key.z_format), u32(key.stencil_format), u32(key.depth_clamp_enable),
                u32(key.prim_type), u32(key.polygon_mode), u32(key.clip_space),
                u32(key.provoking_vtx_last), u32(key.depth_clip_enable), u32(key.logic_op),
                key.cb_shader_mask.raw, key.motion_vectors, key.v2_stages);
    for (u32 i = 0; i < key.num_color_attachments && i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        const auto& cb = key.color_buffers[i];
        u32 blend_raw = 0;
        std::memcpy(&blend_raw, &key.blend_controls[i], sizeof(blend_raw));
        std::printf("V2 verify2 bind: %s color%u dfmt %u nfmt %u conv %u export %u selfscale %u "
                    "swizzle %u/%u/%u/%u blend %08x mask %x\n",
                    who, i, u32(cb.data_format), u32(cb.num_format), u32(cb.num_conversion),
                    u32(cb.export_format), u32(cb.blend_self_scale), u32(cb.swizzle.r),
                    u32(cb.swizzle.g), u32(cb.swizzle.b), u32(cb.swizzle.a), blend_raw,
                    u32(key.write_masks[i]));
    }
}

template <typename Ctx>
void DumpVerify2Bindings(VideoCore::TextureCache& cache, const GraphicsPipeline* v2,
                         Ctx& ctx, const GraphicsPipeline* old, Ctx& old_ctx,
                         const RenderState& state, const Gcn::Regs& regs) {
    const auto* v2_ps = v2->GetStages()[u32(Shader::SwStage::Fragment)];
    const auto* v2_vs = v2->GetStages()[u32(Shader::SwStage::Vertex)];
    const auto* old_ps = old->GetStages()[u32(Shader::SwStage::Fragment)];
    const auto* old_vs = old->GetStages()[u32(Shader::SwStage::Vertex)];
    const GraphicsPipelineKey& key = v2->GetGraphicsKey();
    std::printf("V2 verify2 bind: draw vs %016llx ps %016llx state %ux%u layers %u mrt %x "
                "attachments %u samples %u zfmt %u stfmt %u motion %u v2stages %x\n",
                static_cast<unsigned long long>(v2_vs != nullptr ? v2_vs->pgm_hash : 0),
                static_cast<unsigned long long>(v2_ps != nullptr ? v2_ps->pgm_hash : 0),
                state.width, state.height, state.num_layers, key.mrt_mask,
                key.num_color_attachments, key.num_samples, u32(key.z_format),
                u32(key.stencil_format), key.motion_vectors, key.v2_stages);
    DumpKey("v2", key);
    DumpKey("old", old->GetGraphicsKey());
    for (u32 i = 0; i < state.num_color_attachments && i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        if (!ctx.cb_descs[i].first) {
            std::printf("V2 verify2 bind: attachment color%u null\n", i);
            continue;
        }
        const auto& image = cache.GetImage(ctx.cb_descs[i].first);
        const auto& view = ctx.cb_descs[i].second.view_info;
        std::printf("V2 verify2 bind: attachment color%u %#llx size %u %ux%u lv %u tile %u %s "
                    "view %s lvl %u+%u layer %u+%u\n",
                    i, static_cast<unsigned long long>(image.info.guest_address),
                    image.info.guest_size, image.info.size.width, image.info.size.height,
                    image.info.resources.levels, u32(image.info.tile_mode),
                    vk::to_string(image.info.pixel_format).c_str(),
                    vk::to_string(view.format).c_str(), view.range.base.level,
                    view.range.extent.levels, view.range.base.layer, view.range.extent.layers);
    }
    if (ctx.db_desc.first) {
        const auto& image = cache.GetImage(ctx.db_desc.first);
        const auto& view = ctx.db_desc.second.view_info;
        std::printf("V2 verify2 bind: attachment depth %#llx size %u %ux%u lv %u tile %u %s "
                    "view %s lvl %u+%u layer %u+%u\n",
                    static_cast<unsigned long long>(image.info.guest_address), image.info.guest_size,
                    image.info.size.width, image.info.size.height, image.info.resources.levels,
                    u32(image.info.tile_mode), vk::to_string(image.info.pixel_format).c_str(),
                    vk::to_string(view.format).c_str(), view.range.base.level,
                    view.range.extent.levels, view.range.base.layer, view.range.extent.layers);
    }
    std::printf("V2 verify2 bind: regs viewport_control %08x screen_scissor %d,%d..%d,%d "
                "window_scissor %d,%d..%d,%d\n",
                std::bit_cast<u32>(regs.viewport_control), regs.screen_scissor.top_left_x,
                regs.screen_scissor.top_left_y, regs.screen_scissor.bottom_right_x,
                regs.screen_scissor.bottom_right_y, regs.window_scissor.top_left_x,
                regs.window_scissor.top_left_y, regs.window_scissor.bottom_right_x,
                regs.window_scissor.bottom_right_y);
    for (const char* who : {"v2", "old"}) {
        const Shader::PushData& push = std::strcmp(who, "v2") == 0 ? ctx.push_data : old_ctx.push_data;
        std::printf("V2 verify2 bind: %s push xoff %g yoff %g xscale %g yscale %g motion %u "
                    "scene %u offsets",
                    who, push.xoffset, push.yoffset, push.xscale, push.yscale, push.motion_param,
                    push.scene_size);
        for (u32 i = 0; i < Shader::NUM_BUFFERS; ++i) {
            if (push.buf_offsets[i] != 0) {
                std::printf(" %u=%u", i, u32(push.buf_offsets[i]));
            }
        }
        std::printf("\n");
        DumpWords(who, std::span{push.ud_regs}, Shader::NUM_USER_DATA_REGS);
    }
    if (v2_vs != nullptr) {
        DumpStageData("v2", *v2_vs);
    }
    if (v2_ps != nullptr) {
        DumpStageData("v2", *v2_ps);
    }
    // The v2 Plan's descriptors as they are now (a table word read after the draw shows a later
    // request; the bound image list below is what the draw actually got).
    for (const auto* stage : v2->GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        const auto descriptors = v2->V2Descriptors(u32(stage->sw_stage));
        std::printf("V2 verify2 bind: v2 stage %016llx descriptors %zu\n",
                    static_cast<unsigned long long>(stage->pgm_hash), descriptors.size());
        for (const auto& descriptor : descriptors) {
            DumpV2Descriptor(descriptor, stage->FlatUserData());
        }
    }
    for (const auto* stage : old->GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        DumpStageData("old", *stage);
        std::printf("V2 verify2 bind: old stage %016llx images %zu samplers %zu buffers %zu\n",
                    static_cast<unsigned long long>(stage->pgm_hash), stage->images.size(),
                    stage->samplers.size(), stage->buffers.size());
        for (u32 i = 0; i < stage->images.size(); ++i) {
            const auto sharp = stage->images[i].GetSharp(*stage);
            DumpSharp("old", i, sharp, &stage->images[i], nullptr);
        }
        for (u32 i = 0; i < stage->samplers.size(); ++i) {
            DumpSampler("old", i, stage->samplers[i].GetSharp(*stage));
        }
        for (u32 i = 0; i < stage->buffers.size(); ++i) {
            DumpBufferSharp("old", i, stage->buffers[i].GetSharp(*stage), &stage->buffers[i]);
        }
    }
    DumpSampledViews("v2", cache, ctx);
    DumpSampledViews("old", cache, old_ctx);
    DumpSampledSamplers("v2", ctx);
    DumpSampledSamplers("old", old_ctx);
    DumpBoundImages("v2", cache, ctx.bound_images);
    DumpBoundImages("old", cache, old_ctx.bound_images);
    DumpBoundBuffers("v2", ctx.bound_buffers);
    DumpBoundBuffers("old", old_ctx.bound_buffers);

    // The explicit difference notes: T#/V# sets and the flattened user data of the two stages.
    const auto* v2_frag = v2_ps;
    const auto* old_frag = old_ps;
    if (v2_frag != nullptr && old_frag != nullptr) {
        const auto a = v2_frag->FlatUserData();
        const auto b = old_frag->FlatUserData();
        u32 first = 0;
        const u32 count = std::min<u32>(u32(a.size()), u32(b.size()));
        while (first < count && a[first] == b[first]) {
            ++first;
        }
        if (first != count || a.size() != b.size()) {
            std::printf("V2 verify2 bind: DIFF flat fragment at word %u (%08x/%08x), sizes %zu/%zu\n",
                        first, first < a.size() ? a[first] : 0, first < b.size() ? b[first] : 0,
                        a.size(), b.size());
        } else {
            std::printf("V2 verify2 bind: flat fragment equal (%u words)\n", count);
        }
    }
    if (v2_vs != nullptr && old_vs != nullptr) {
        const auto a = v2_vs->FlatUserData();
        const auto b = old_vs->FlatUserData();
        u32 first = 0;
        const u32 count = std::min<u32>(u32(a.size()), u32(b.size()));
        while (first < count && a[first] == b[first]) {
            ++first;
        }
        if (first != count || a.size() != b.size()) {
            std::printf("V2 verify2 bind: DIFF flat vertex at word %u (%08x/%08x), sizes %zu/%zu\n",
                        first, first < a.size() ? a[first] : 0, first < b.size() ? b[first] : 0,
                        a.size(), b.size());
        } else {
            std::printf("V2 verify2 bind: flat vertex equal (%u words)\n", count);
        }
    }
    const auto same_image = [](u64 guest, u32 size, u32 levels, u32 tile, vk::Format format,
                               const VideoCore::Image& image) {
        return image.info.guest_address == guest && image.info.guest_size == size &&
               image.info.resources.levels == levels && u32(image.info.tile_mode) == tile &&
               image.info.pixel_format == format;
    };
    if (ctx.bound_images.size() != old_ctx.bound_images.size()) {
        std::printf("V2 verify2 bind: DIFF bound image count %zu/%zu\n", ctx.bound_images.size(),
                    old_ctx.bound_images.size());
    } else {
        for (u32 i = 0; i < ctx.bound_images.size(); ++i) {
            const auto& a = cache.GetImage(ctx.bound_images[i]);
            const auto& b = cache.GetImage(old_ctx.bound_images[i]);
            if (!same_image(a.info.guest_address, a.info.guest_size, a.info.resources.levels,
                            u32(a.info.tile_mode), a.info.pixel_format, b)) {
                std::printf("V2 verify2 bind: DIFF bound image #%u v2 %#llx/%u/%u/%u/%s old "
                            "%#llx/%u/%u/%u/%s\n",
                            i, static_cast<unsigned long long>(a.info.guest_address),
                            a.info.guest_size, a.info.resources.levels, u32(a.info.tile_mode),
                            vk::to_string(a.info.pixel_format).c_str(),
                            static_cast<unsigned long long>(b.info.guest_address),
                            b.info.guest_size, b.info.resources.levels, u32(b.info.tile_mode),
                            vk::to_string(b.info.pixel_format).c_str());
            }
        }
    }
    std::fflush(stdout);
}

std::mutex Verify2BindDumpMutex;
std::set<std::pair<u64, u64>> Verify2BindDumped;

} // namespace

void Rasterizer::RecordVerifyDraw(vk::CommandBuffer cmdbuf, const VerifyDraw& draw,
                                  bool is_indexed) {
    if (draw.indirect) {
        if (is_indexed) {
            if (draw.counts) {
                cmdbuf.drawIndexedIndirectCount(draw.args, draw.args_offset, draw.counts,
                                                draw.counts_offset, draw.max_count, draw.stride);
            } else {
                cmdbuf.drawIndexedIndirect(draw.args, draw.args_offset, draw.max_count,
                                           draw.stride);
            }
        } else if (draw.counts) {
            cmdbuf.drawIndirectCount(draw.args, draw.args_offset, draw.counts, draw.counts_offset,
                                     draw.max_count, draw.stride);
        } else {
            cmdbuf.drawIndirect(draw.args, draw.args_offset, draw.max_count, draw.stride);
        }
        return;
    }
    if (is_indexed) {
        cmdbuf.drawIndexed(draw.num_indices, draw.num_instances, 0, s32(draw.first_vertex),
                           draw.first_instance);
    } else {
        cmdbuf.draw(draw.num_indices, draw.num_instances, draw.first_vertex,
                    draw.first_instance);
    }
}

const GraphicsPipeline* Rasterizer::Verify2OldGraphics(const GraphicsPipeline* pipeline,
                                                       const DrawIndirectParams& params,
                                                       bool indirect) {
    if (v2_real_verify == nullptr || pipeline == nullptr) {
        return nullptr;
    }
    {
        std::scoped_lock lock{verify2_old_mutex};
        if (const auto it = verify2_old_graphics.find(pipeline); it != verify2_old_graphics.end()) {
            return it->second;
        }
    }
    // Only the GPU command thread sees the registers of this draw; the recording thread selects
    // nothing with its own (later) register copy.
    if (DrawPipe::OnStageB()) {
        return nullptr;
    }
    ShaderV2::ForceOldSelection(true);
    const GraphicsPipeline* old = pipeline_cache.GetGraphicsPipeline(params, nullptr, indirect);
    ShaderV2::ForceOldSelection(false);
    if (old == pipeline || old == nullptr || old->V2Stages() != 0) {
        return nullptr; // still compiling or not selectable yet: retry on a later draw
    }
    {
        std::scoped_lock lock{verify2_old_mutex};
        verify2_old_graphics.emplace(pipeline, old);
    }
    return old;
}

const ComputePipeline* Rasterizer::Verify2OldCompute(const ComputePipeline* pipeline) {
    if (v2_real_verify == nullptr || pipeline == nullptr) {
        return nullptr;
    }
    {
        std::scoped_lock lock{verify2_old_mutex};
        if (const auto it = verify2_old_compute.find(pipeline); it != verify2_old_compute.end()) {
            return it->second;
        }
    }
    if (DrawPipe::OnStageB()) {
        return nullptr;
    }
    ShaderV2::ForceOldSelection(true);
    const ComputePipeline* old = pipeline_cache.GetComputePipeline();
    ShaderV2::ForceOldSelection(false);
    if (old == pipeline || old == nullptr || old->V2Stages() != 0) {
        return nullptr; // still compiling or not selectable yet: retry on a later dispatch
    }
    {
        std::scoped_lock lock{verify2_old_mutex};
        verify2_old_compute.emplace(pipeline, old);
    }
    return old;
}

bool Rasterizer::Verify2Attachments(const RenderState& state, DrawBindingContext& ctx,
                                    std::array<ShaderV2::RealAttachment, 10>& attachments) {
    attachments = {};
    bool any = false;
    if (state.num_color_attachments > 8) {
        return false;
    }
    for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
        const auto image_id = ctx.cb_descs[cb].first;
        const auto& attachment = state.color_attachments[cb];
        if (!image_id || !attachment.image_view) {
            return false;
        }
        auto& image = texture_cache.GetImage(image_id);
        const auto& view = texture_cache.FindRenderTarget(image_id, ctx.cb_descs[cb].second);
        if (vk::ImageView(*view.image_view) != attachment.image_view) {
            return false; // the upscaler's or the reduced pass's proxy: not the pass's image
        }
        if (image.info.num_samples != 1 || image.info.pixel_format == vk::Format::eUndefined) {
            return false;
        }
        const vk::Format format = image.info.pixel_format;
        if (vk::isCompressed(format) || vk::blockSize(format) == 0) {
            return false;
        }
        if (attachment.image_layout != vk::ImageLayout::eColorAttachmentOptimal) {
            return false; // a feedback loop or storage use: not a plain pass target
        }
        const auto& range = ctx.cb_descs[cb].second.view_info.range;
        attachments[cb] = ShaderV2::RealAttachment{
            .image = &image,
            .layout = attachment.image_layout,
            .format = format,
            .aspect = vk::ImageAspectFlagBits::eColor,
            .width = state.width,
            .height = state.height,
            .level = range.base.level,
            .layer = range.base.layer,
            .texel_bytes = u32(vk::blockSize(format)),
            .depth = false,
            .stencil = false,
        };
        any = true;
    }
    const auto& ds = state.depth_stencil_attachment;
    if ((ds.has_depth || ds.has_stencil) && ds.image_view) {
        const auto image_id = ctx.db_desc.first;
        if (!image_id) {
            return false;
        }
        auto& image = texture_cache.GetImage(image_id);
        const auto& view = texture_cache.FindDepthTarget(image_id, ctx.db_desc.second);
        if (vk::ImageView(*view.image_view) != ds.image_view) {
            return false;
        }
        if (!image.info.props.is_depth || image.info.num_samples != 1) {
            return false;
        }
        const vk::Format format = image.info.pixel_format;
        const bool d16 = format == vk::Format::eD16Unorm || format == vk::Format::eD16UnormS8Uint;
        if (!d16 && format != vk::Format::eD32Sfloat && format != vk::Format::eD32SfloatS8Uint) {
            return false;
        }
        const auto& range = ctx.db_desc.second.view_info.range;
        const u32 level = range.base.level;
        // state.width/height are the draw area and stay ~1 for a depth-only pass; the target's
        // own level size is what the copy and the comparison cover.
        const u32 level_width =
            level < 32 ? std::max(1u, image.info.size.width >> level) : 1u;
        const u32 level_height =
            level < 32 ? std::max(1u, image.info.size.height >> level) : 1u;
        if (ds.has_depth) {
            attachments[8] = ShaderV2::RealAttachment{
                .image = &image,
                .layout = ds.image_layout,
                .format = format,
                .aspect = vk::ImageAspectFlagBits::eDepth,
                .width = level_width,
                .height = level_height,
                .level = range.base.level,
                .layer = range.base.layer,
                .texel_bytes = d16 ? 2u : 4u,
                .depth = true,
                .stencil = false,
            };
            any = true;
        }
        if (ds.has_stencil) {
            attachments[9] = ShaderV2::RealAttachment{
                .image = &image,
                .layout = ds.image_layout,
                .format = format,
                .aspect = vk::ImageAspectFlagBits::eStencil,
                .width = level_width,
                .height = level_height,
                .level = range.base.level,
                .layer = range.base.layer,
                .texel_bytes = 1,
                .depth = false,
                .stencil = true,
            };
            any = true;
        }
    }
    return any;
}

bool Rasterizer::Verify2CanCapture(const RenderState& state, DrawBindingContext& ctx) {
    if (v2_real_verify == nullptr) {
        return false;
    }
    if (state.num_layers != 1 || state.width == 0 || state.height == 0) {
        return false;
    }
    if (ctx.attachment_feedback_loop) {
        return false;
    }
    std::array<ShaderV2::RealAttachment, 10> attachments;
    return Verify2Attachments(state, ctx, attachments);
}

bool Rasterizer::Verify2Begin(const GraphicsPipeline* pipeline, const RenderState& state,
                              bool is_indexed, DrawBindingContext& ctx, const VerifyDraw& draw) {
    (void)pipeline;
    (void)is_indexed;
    (void)draw;
    if (v2_real_verify == nullptr || v2_verify2_pending) {
        return false;
    }
    std::array<ShaderV2::RealAttachment, 10> attachments;
    RenderState replay = state;
    for (u32 i = 0; i < replay.num_color_attachments; ++i) {
        replay.color_attachments[i].is_clear = 0;
    }
    replay.depth_stencil_attachment.depth_clear = false;
    replay.depth_stencil_attachment.stencil_clear = false;
    if (!Verify2Attachments(state, ctx, attachments)) {
        return false;
    }
    scheduler.EndRendering();
    bool ok = true;
    for (u32 slot = 0; slot < attachments.size(); ++slot) {
        if (attachments[slot].image == nullptr) {
            continue;
        }
        if (!v2_real_verify->SnapshotImage(attachments[slot], slot)) {
            ok = false;
            break;
        }
    }
    if (!ok) {
        // The copies already made left their images in TRANSFER_SRC: put them back before the
        // real pass goes on.
        for (u32 slot = 0; slot < attachments.size(); ++slot) {
            if (attachments[slot].image != nullptr) {
                v2_real_verify->ReturnImageLayout(attachments[slot]);
            }
        }
    }
    scheduler.BeginRendering(replay);
    scheduler.GetDynamicState().InvalidateViewports();
    if (!ok) {
        return false;
    }
    v2_verify2_pending = true;
    return true;
}

void Rasterizer::Verify2End(const GraphicsPipeline* pipeline, const RenderState& state,
                            bool is_indexed, DrawBindingContext& ctx, const VerifyDraw& draw) {
    if (!v2_verify2_pending) {
        return;
    }
    v2_verify2_pending = false;
    std::array<ShaderV2::RealAttachment, 10> attachments;
    if (v2_real_verify == nullptr || !Verify2Attachments(state, ctx, attachments)) {
        scheduler.EndRendering();
        return;
    }
    RenderState replay = state;
    for (u32 i = 0; i < replay.num_color_attachments; ++i) {
        replay.color_attachments[i].is_clear = 0;
    }
    replay.depth_stencil_attachment.depth_clear = false;
    replay.depth_stencil_attachment.stencil_clear = false;

    scheduler.EndRendering();
    for (u32 slot = 0; slot < attachments.size(); ++slot) {
        if (attachments[slot].image != nullptr) {
            v2_real_verify->ReadImageA(attachments[slot], slot);
        }
    }
    for (u32 slot = 0; slot < attachments.size(); ++slot) {
        if (attachments[slot].image != nullptr) {
            v2_real_verify->RestoreImageSnapshot(attachments[slot], slot);
        }
    }

    const GraphicsPipeline* old = Verify2OldGraphics(pipeline, draw.params, draw.indirect);
    DrawBindingContext& old_ctx = verify2_old_bindings;
    bool old_ok = old != nullptr && old != pipeline && old->V2Stages() == 0;
    if (old_ok) {
        old_ctx.cb_descs = ctx.cb_descs;
        old_ctx.db_desc = ctx.db_desc;
        old_ctx.vertex_binds = ctx.vertex_binds;
        old_ctx.index_bind = ctx.index_bind;
        old_ctx.attachment_feedback_loop = false;
        old_ctx.needs_barrier = false;
        old_ctx.bound_images.clear();
        old_ctx.bound_buffers.clear();
        old_ctx.bind_prepared = nullptr;
        const u32 motion = ctx.push_data.motion_param;
        const u32 scene = ctx.push_data.scene_size;
        old_ok = BindResources(old, old_ctx);
        if (old_ok) {
            old_ctx.push_data.motion_param = motion;
            old_ctx.push_data.scene_size = scene;
            ScaleToTarget(old, old_ctx);
            if (old_ctx.needs_barrier) {
                runtime.FlushBarriers();
            }
        }
    }
    if (!old_ok) {
        // Put the v2 output back: the draw already ran, and the frame keeps what v2 made.
        for (u32 slot = 0; slot < attachments.size(); ++slot) {
            if (attachments[slot].image != nullptr) {
                v2_real_verify->RestoreImageA(attachments[slot], slot);
            }
        }
        ResetBindings(false, old_ctx);
        if (!verify2_old_failed_logged) {
            verify2_old_failed_logged = true;
            const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            const auto* vs = pipeline->GetStages()[u32(Shader::SwStage::Vertex)];
            std::printf("V2 verify2: no old pipeline for vs %016llx ps %016llx: the v2 draw is "
                        "left as it ran\n",
                        static_cast<unsigned long long>(vs != nullptr ? vs->pgm_hash : 0),
                        static_cast<unsigned long long>(ps != nullptr ? ps->pgm_hash : 0));
        }
        return;
    }

    scheduler.BeginRendering(replay);
    scheduler.GetDynamicState().Invalidate();
    scheduler.InvalidateCommandDedup();
    UpdateDynamicState(old, is_indexed, old_ctx);
    EmitVertexBuffers(old_ctx);
    if (is_indexed) {
        EmitIndexBuffer(old_ctx);
    }
    RecordDrawBindings(*old, old_ctx);
    const VerifyDraw call = draw;
    const bool indexed = is_indexed;
    scheduler.Record([old, call, indexed](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, old->Handle());
        Rasterizer::RecordVerifyDraw(cmdbuf, call, indexed);
    });
    scheduler.EndRendering();
    for (u32 slot = 0; slot < attachments.size(); ++slot) {
        if (attachments[slot].image != nullptr) {
            v2_real_verify->ReadImageB(attachments[slot], slot);
            v2_real_verify->ReturnImageLayout(attachments[slot]);
        }
    }
    scheduler.Finish();
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    const auto* vs = pipeline->GetStages()[u32(Shader::SwStage::Vertex)];
    const u64 vs_hash = vs != nullptr ? vs->pgm_hash : 0;
    const u64 ps_hash = ps != nullptr ? ps->pgm_hash : 0;
    bool covered = false;
    bool differed = false;
    bool any_attachment = false;
    for (u32 slot = 0; slot < attachments.size(); ++slot) {
        if (attachments[slot].image != nullptr) {
            any_attachment = true;
            covered |= v2_real_verify->CompareDraw(vs_hash, ps_hash, attachments[slot], slot,
                                                   differed);
        }
    }
    // The first draw whose result differs: what each path bound for it (images, samplers,
    // buffers, user data, push constants, colour-target state, viewport/scissor).
    if (differed) {
        std::scoped_lock lock{Verify2BindDumpMutex};
        if (Verify2BindDumped.insert({vs_hash, ps_hash}).second) {
            DumpVerify2Bindings(texture_cache, pipeline, ctx, old, old_ctx, state, Regs());
        }
    }
    ResetBindings(false, old_ctx);
    // A draw that changed no target still counts: the pair is retried a bounded number of times
    // instead of paying the copies on every frame.
    if (covered || any_attachment) {
        v2_real_verify->MarkDrawDone(vs_hash, ps_hash, differed);
    }
    scheduler.GetDynamicState().Invalidate();
    scheduler.InvalidateCommandDedup();
}

bool Rasterizer::Verify2ComputeStart(const ComputePipeline* pipeline, DrawBindingContext& ctx,
                                     bool indirect, vk::Buffer args, u64 args_offset,
                                     u32 max_count, u32 stride, u32 groups,
                                     std::vector<ShaderV2::RealBufferRange>& ranges) {
    ranges.clear();
    if (v2_real_verify == nullptr || pipeline == nullptr) {
        return false;
    }
    const auto append = [&](const VideoCore::Buffer* buffer, u64 offset, u64 size) {
        if (size != 0) {
            ranges.push_back(ShaderV2::RealBufferRange{buffer, offset, size});
        }
    };
    // The copy shader writes the game's memory in place; its bound destination spans far more
    // than the control list writes. Take the precise destination ranges and map them through the
    // guest address each written binding covers (buffer_cache.precise_writes points at exactly
    // the ranges this dispatch's binding produced).
    bool precise = buffer_cache.force_writes_in_place && buffer_cache.precise_writes != nullptr &&
                   !buffer_cache.precise_writes->empty();
    if (precise) {
        for (const auto& [address, length] : *buffer_cache.precise_writes) {
            for (const auto& bound : ctx.bound_buffers) {
                if (!bound.is_written || bound.buffer == nullptr || bound.guest == 0 ||
                    bound.size == 0) {
                    continue;
                }
                const u64 guest_end = u64(bound.guest) + bound.size;
                const u64 from = std::max<u64>(address, bound.guest);
                const u64 to = std::min<u64>(address + length, guest_end);
                if (from >= to) {
                    continue;
                }
                const u64 offset = bound.offset + (from - bound.guest);
                if (offset >= bound.buffer->SizeBytes()) {
                    continue;
                }
                append(bound.buffer, offset,
                       std::min<u64>(to - from, bound.buffer->SizeBytes() - offset));
            }
        }
    }
    if (ranges.empty()) {
        precise = false;
        for (const auto& bound : ctx.bound_buffers) {
            if (!bound.is_written || bound.buffer == nullptr || bound.size == 0) {
                continue;
            }
            const ShaderV2::RealBufferRange range{bound.buffer, bound.offset, bound.size};
            const bool known = std::ranges::any_of(ranges, [&](const auto& existing) {
                return existing.buffer == range.buffer && existing.offset == range.offset &&
                       existing.size == range.size;
            });
            if (!known) {
                ranges.push_back(range);
            }
        }
    }
    if (ranges.empty()) {
        return false;
    }
    // One copy per nearby range: the control list names many small copies, and a gap between
    // two of them holds bytes neither pass writes (the snapshot restores both sides equally).
    std::sort(ranges.begin(), ranges.end(), [](const auto& l, const auto& r) {
        return l.buffer != r.buffer
                   ? std::less<const VideoCore::Buffer*>{}(l.buffer, r.buffer)
                   : l.offset < r.offset;
    });
    std::vector<ShaderV2::RealBufferRange> merged;
    merged.reserve(ranges.size());
    for (const auto& range : ranges) {
        if (!merged.empty() && merged.back().buffer == range.buffer) {
            auto& last = merged.back();
            const u64 last_end = last.offset + last.size;
            if (range.offset <= last_end) {
                last.size = std::max(last_end, range.offset + range.size) - last.offset;
                continue;
            }
            if (range.offset - last_end <= 4096) {
                last.size = range.offset + range.size - last.offset;
                continue;
            }
        }
        merged.push_back(range);
    }
    ranges.swap(merged);
    if (precise) {
        static std::atomic<u32> told{0};
        if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
            u64 bytes = 0;
            for (const auto& range : ranges) {
                bytes += range.size;
            }
            std::printf("V2 verify2: compute %016llx precise writes: %zu ranges, %llu bytes\n",
                        (unsigned long long)pipeline->GetStage(Shader::SwStage::Compute).pgm_hash,
                        ranges.size(), (unsigned long long)bytes);
            std::fflush(stdout);
        }
    }
    for (u32 i = 0; i < ranges.size(); ++i) {
        if (!v2_real_verify->SnapshotBuffer(ranges[i], i)) {
            return false;
        }
    }
    RecordDrawBindings(*pipeline, ctx);
    const vk::Pipeline handle = pipeline->Handle();
    if (indirect) {
        scheduler.Record([handle, args, args_offset](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, handle);
            cmdbuf.dispatchIndirect(args, args_offset);
        });
        (void)max_count;
        (void)stride;
    } else {
        const auto& cs = CsRegs();
        const u32 x = groups != 0 ? groups : cs.dim_x;
        const u32 y = cs.dim_y, z = cs.dim_z;
        scheduler.Record([handle, x, y, z](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, handle);
            cmdbuf.dispatch(x, y, z);
        });
    }
    ResetBindings(true, ctx);
    for (u32 i = 0; i < ranges.size(); ++i) {
        v2_real_verify->ReadBufferA(ranges[i], i);
    }
    for (u32 i = 0; i < ranges.size(); ++i) {
        v2_real_verify->RestoreBufferSnapshot(ranges[i], i);
    }
    return true;
}

bool Rasterizer::Verify2ComputeEnd(u64 cs_hash,
                                   const std::vector<ShaderV2::RealBufferRange>& ranges) {
    if (v2_real_verify == nullptr || ranges.empty()) {
        return false;
    }
    for (u32 i = 0; i < ranges.size(); ++i) {
        v2_real_verify->ReadBufferB(ranges[i], i);
    }
    scheduler.Finish();
    bool differed = false;
    for (u32 i = 0; i < ranges.size(); ++i) {
        v2_real_verify->CompareBuffer(cs_hash, ranges[i], i, differed);
    }
    // Also counts a dispatch neither pass changed, so a pair cannot retry on every frame.
    v2_real_verify->MarkComputeDone(cs_hash, differed);
    return differed;
}

} // namespace Vulkan
