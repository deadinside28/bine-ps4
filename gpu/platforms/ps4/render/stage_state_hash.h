// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Pure PS4 stage-state hashes for scanner and runtime V2 module keys.
#pragma once

#include <optional>

#include "common/hash.h"
#include "platform/ps4_core_api.h"
#include "shader/v2/spirv/spirv.h"

namespace BinePs4::StageHashUtil {

[[nodiscard]] inline bool CanonicalStateWanted() {
    static const bool enabled = !bb_env_off("BB_SHADER_PRECOMPILE_CANONICAL_STATE");
    return enabled;
}

[[nodiscard]] inline bool UnifiedComputeWanted() {
    static const bool enabled = !bb_env_off("BB_V2_UNIFIED_COMPUTE");
    return enabled;
}

[[nodiscard]] inline u64 StageHash(u64 pgm_hash, u32 sw_stage, u64 stage_state = 0) noexcept {
    // The outer GPL key uses the runtime combiner. BinePs4::HashCombine mixes stage data differently.
    return ::HashCombine(::HashCombine(pgm_hash, 0x5632000000000000ull | u64(sw_stage)), stage_state);
}

[[nodiscard]] inline u64 FloatModesHash(const GcnV2::Spirv::FloatModes& modes) noexcept {
    const bool bits[] = {
        modes.denorm_flush32,   modes.denorm_flush16,     modes.denorm_flush64,
        modes.denorm_preserve16, modes.denorm_preserve64, modes.round_to_zero32,
        modes.round_to_zero16,   modes.round_to_zero64,   modes.signed_zero_inf_nan16,
        modes.signed_zero_inf_nan32, modes.signed_zero_inf_nan64,
    };
    u64 hash = 0;
    for (u32 i = 0; i < sizeof(bits) / sizeof(bits[0]); ++i) {
        hash |= u64(bits[i]) << i;
    }
    return hash;
}

[[nodiscard]] inline u64 ComputeStageHash(const GcnV2::Spirv::ComputeInfo& compute,
                                          u32 subgroup_size, u64 fp_flags,
                                          std::optional<u64> formats, u64 table_formats) {
    u64 state = ::HashCombine(u64(compute.user_data_dwords), u64(subgroup_size));
    for (u32 i = 0; i < 3; ++i) {
        state = ::HashCombine(state, u64(compute.num_thread[i]) |
                                       (u64(compute.tgid_enable[i]) << 32));
    }
    state = ::HashCombine(state, u64(compute.lds_size));
    state = ::HashCombine(state, u64(fp_flags));

    if (formats) {
        state = ::HashCombine(state, *formats);
    }
    // FetchBufferFormat also lowers formatted V#s read from a constant table: the salt above sees
    // the words flattened for this dispatch, and this keys the table's live words as well.
    state = ::HashCombine(state, table_formats);
    // The module declares the images' dimensions, sampled types and storage-image formats; a
    // dispatch whose T#s differ must not reuse another's module (the cache hit path performs no
    // other format check).
    const bool unify_compute = UnifiedComputeWanted();
    for (const auto& image : compute.images) {
        state = ::HashCombine(state, u64(image.slot) | (u64(u32(image.dim)) << 8) |
                                       (u64(image.arrayed) << 12) | (u64(image.cube) << 13) |
                                       (u64(u32(image.sample)) << 14) |
                                       (u64(u32(image.format)) << 16) |
                                       (unify_compute ? 0ull : (u64(image.is_srgb) << 20)) |
                                       (unify_compute ? 0ull : (u64(image.single_mip) << 21)) |
                                       (u64(image.storage_swizzle) << 24));
    }
    for (const auto& sampler : compute.samplers) {
        state = ::HashCombine(state, u64(sampler.slot) | (u64(sampler.force_unnormalized) << 32) |
                                       (u64(sampler.force_degamma) << 33));
    }
    state = ::HashCombine(state, compute.paged_buffer_mask);
    state = ::HashCombine(state, u64(compute.sparse_page_shift) |
                                   (u64(compute.is_buffer_copy_shader) << 32));
    return state;
}

[[nodiscard]] inline u64 ComputePipelineHash(u64 backing, u64 state) {
    return ::HashCombine(backing, 0x43324D5055544531ull ^ state);
}

[[nodiscard]] inline u64 VertexStageHash(const GcnV2::Spirv::VertexStageInfo& info) noexcept {
    u64 hash = info.attributes.size();
    for (const auto& attribute : info.attributes) {
        hash = HashCombine(
            hash, u64(attribute.location) | (u64(attribute.dest_vgpr) << 8) |
                      (u64(u32(attribute.number_format)) << 16) |
                      (u64(u32(attribute.number_conversion)) << 24) |
                      (u64(u32(attribute.swizzle.array[0])) << 32) |
                      (u64(u32(attribute.swizzle.array[1])) << 40) |
                      (u64(u32(attribute.swizzle.array[2])) << 48) |
                      (u64(u32(attribute.swizzle.array[3])) << 56));
    }
    hash = HashCombine(hash, u64(info.num_input_vgprs) | (u64(info.step_rate_0) << 32));
    hash = HashCombine(hash, u64(info.step_rate_1) | (u64(info.depth_negative_one_to_one) << 32) |
                                 (u64(info.clip_disabled) << 33) |
                                 (u64(info.subtract_base_vertex) << 34) |
                                 (u64(info.subtract_base_instance) << 35));
    hash = HashCombine(hash, u64(info.base_vertex_sgpr));
    hash = HashCombine(hash, u64(info.base_instance_sgpr));
    hash = HashCombine(hash, u64(info.max_viewport_width) | (u64(info.max_viewport_height) << 32));
    for (const auto& vector : info.exports.position) {
        for (const auto& slot : vector) {
            hash = HashCombine(hash, u64(u32(slot.output)) | (u64(slot.index) << 8));
        }
    }
    if (info.has_param_locations) {
        hash = HashCombine(hash, 0x5041524D4C4F4301ull);
        for (u32 i = 0; i < info.param_locations.size(); ++i) {
            hash = HashCombine(hash, u64(info.param_locations[i]) | (u64(i) << 8));
        }
    }
    if (!info.images.empty()) {
        hash = HashCombine(hash, u64(info.images.size()));
        for (const auto& image : info.images) {
            hash = HashCombine(hash, u64(image.slot) | (u64(u32(image.dim)) << 8) |
                                         (u64(image.arrayed) << 16) |
                                         (u64(image.cube) << 17) |
                                         (u64(u32(image.sample)) << 18) |
                                         (u64(image.is_srgb) << 20) |
                                         (u64(u32(image.num_conversion)) << 21) |
                                         (u64(image.single_mip) << 24));
        }
    }
    if (!info.samplers.empty()) {
        hash = HashCombine(hash, u64(info.samplers.size()));
        for (const auto& sampler : info.samplers) {
            hash = HashCombine(hash, u64(sampler.slot) |
                                         (u64(sampler.force_unnormalized) << 32) |
                                         (u64(sampler.force_degamma) << 33));
        }
    }
    if (info.dynamic_user_clip_planes) {
        hash = HashCombine(hash, 0x5543500000000000ull | info.user_clip_plane_mask);
    } else if (info.user_clip_plane_mask != 0) {
        hash = HashCombine(hash, u64(info.user_clip_plane_mask));
        for (u32 plane = 0; plane < info.user_clip_planes.size(); ++plane) {
            if ((info.user_clip_plane_mask & (1u << plane)) == 0) {
                continue;
            }
            const auto& equation = info.user_clip_planes[plane];
            hash = HashCombine(hash, u64(equation[0]) | (u64(equation[1]) << 32));
            hash = HashCombine(hash, u64(equation[2]) | (u64(equation[3]) << 32));
        }
    }
    if (info.motion_vectors) {
        hash = HashCombine(hash, u64(1));
        hash = HashCombine(hash, info.motion_params_address);
        hash = HashCombine(hash, info.motion_positions_address);
    }
    if (!info.pulled.empty()) {
        hash = HashCombine(hash, 0x50554C4C00000000ull | info.pulled.size());
        for (const auto& a : info.pulled) {
            hash = HashCombine(hash, u64(a.dest_vgpr) | (u64(a.sgpr_base) << 8) |
                                         (u64(a.dword_offset) << 16) | (u64(a.inst_offset) << 24) |
                                         (u64(a.instance_data) << 32) | (u64(a.data_format) << 40) |
                                         (u64(a.num_format) << 48));
            if (a.static_dst_sel) {
                hash = HashCombine(hash, 0x44535453454C0000ull | a.dst_sel);
            }
        }
    }
    if (info.scene_jitter) {
        hash = HashCombine(hash, u64(2));
        hash = HashCombine(hash, info.scene_jitter_address);
    }
    if (info.clip_distance_emulation) {
        hash = HashCombine(hash, u64(4));
    }
    return hash;
}

[[nodiscard]] inline u64 FragmentStageHash(const GcnV2::Spirv::FragmentStageInfo& info) noexcept {
    const auto combine = [](u64 hash, bool value) { return HashCombine(hash, u64(value)); };
    u64 hash = 0;
    hash = combine(hash, info.persp_sample);
    hash = combine(hash, info.persp_center);
    hash = combine(hash, info.persp_centroid);
    hash = combine(hash, info.persp_pull_model);
    hash = combine(hash, info.linear_sample);
    hash = combine(hash, info.linear_center);
    hash = combine(hash, info.linear_centroid);
    hash = combine(hash, info.line_stipple);
    hash = combine(hash, info.dual_source_blending);
    hash = combine(hash, info.pos_x);
    hash = combine(hash, info.pos_y);
    hash = combine(hash, info.pos_z);
    hash = combine(hash, info.pos_w);
    hash = combine(hash, info.front_face);
    hash = combine(hash, info.ancillary);
    hash = combine(hash, info.sample_coverage);
    hash = combine(hash, info.en_pos_x);
    hash = combine(hash, info.en_pos_y);
    hash = combine(hash, info.en_pos_z);
    hash = combine(hash, info.en_pos_w);
    hash = combine(hash, info.en_front_face);
    hash = combine(hash, info.en_ancillary);
    hash = combine(hash, info.en_sample_coverage);
    hash = combine(hash, info.front_face_all_bits);
    hash = HashCombine(hash, u64(u32(info.barycentrics)));
    if (info.manual_interpolation) {
        hash = combine(hash, true);
    }
    if (info.integer_interpolation_fix) {
        hash = HashCombine(hash, u64(5));
    }
    if (info.clip_distance_emulation) {
        hash = HashCombine(hash, u64(3));
    }
    hash = combine(hash, info.bindless_all);
    hash = HashCombine(hash, u64(info.num_samples) | (u64(info.num_inputs) << 32));
    for (const auto& input : info.inputs) {
        hash = HashCombine(hash, u64(input.location) | (u64(input.default_value) << 8) |
                                     (u64(input.is_default) << 16) |
                                     (u64(input.is_flat) << 17) |
                                     (u64(input.is_passthrough) << 18));
    }
    if (!info.images.empty()) {
        hash = HashCombine(hash, u64(info.images.size()));
        for (const auto& image : info.images) {
            hash = HashCombine(hash, u64(image.slot) | (u64(u32(image.dim)) << 8) |
                                         (u64(image.arrayed) << 16) |
                                         (u64(image.cube) << 17) |
                                         (u64(u32(image.sample)) << 18) |
                                         (u64(image.is_srgb) << 20) |
                                         (u64(u32(image.num_conversion)) << 21) |
                                         (u64(image.single_mip) << 24));
        }
    }
    if (!info.samplers.empty()) {
        hash = HashCombine(hash, u64(info.samplers.size()));
        for (const auto& sampler : info.samplers) {
            hash = HashCombine(hash, u64(sampler.slot) |
                                         (u64(sampler.force_unnormalized) << 32) |
                                         (u64(sampler.force_degamma) << 33));
        }
    }
    if (info.motion_vectors) {
        hash = combine(hash, true);
    }
    return hash;
}

} // namespace BinePs4::StageHashUtil
