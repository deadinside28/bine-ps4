// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport frame debugger: the identity of a draw for the hide/isolate filter. It has to match the
// same draw in later frames, so it is built from the pipeline, the shader hashes, the draw
// parameters, the guest index address and the pass targets -- not from a frame-local ordinal,
// from the sampled-image bindings (the last bound stage owns that list), or from state that only a
// committed draw leaves behind (the dynamic viewport/scissor belong to the previous draw; a
// skipped draw would change the chain).
#include "render/rasterizer.h"
#include "render/raster_internal.h"

#include <xxhash.h>

namespace Vulkan {

u64 Rasterizer::FrameDebugKey(const GraphicsPipeline* pipeline, const DrawBindingContext& ctx,
                              bool is_indexed, u32 index_offset, u32 num_indices,
                              u32 num_instances, u32 first_vertex, u32 first_instance) const {
    const auto& regs = Regs();
    const u32 index_size =
        regs.index_buffer_type.index_type == Gcn::IndexType::Index16 ? 2u : 4u;
    const VAddr index_address =
        is_indexed ? regs.index_base_address.Address<VAddr>() + u64(index_offset) * index_size : 0;
    struct Key {
        u64 pipeline;
        u64 vs_hash, ps_hash;
        u64 guest_vertices, guest_index;
        u64 color_target, depth_target;
        u32 num_indices, num_instances;
        u32 first_vertex, first_instance;
        u32 indexed;
        u32 pad{}; ///< no uninitialized tail bytes: sizeof(Key) is hashed
    };
    static_assert(sizeof(Key) == 80, "Key must not gain padding: its bytes are hashed");
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    Key key{
        .pipeline = std::hash<GraphicsPipelineKey>{}(pipeline->GetGraphicsKey()),
        .vs_hash = pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
        .ps_hash = ps ? ps->pgm_hash : 0,
        .guest_vertices = ctx.census_guest_vertices,
        .guest_index = u64(index_address),
        .color_target = regs.color_buffers[0] ? u64(regs.color_buffers[0].Address()) : 0,
        .depth_target =
            regs.depth_buffer.DepthValid() ? u64(regs.depth_buffer.DepthAddress()) : 0,
        .num_indices = num_indices,
        .num_instances = num_instances,
        .first_vertex = first_vertex,
        .first_instance = first_instance,
        .indexed = is_indexed ? 1u : 0u,
    };
    return XXH3_64bits(&key, sizeof(key));
}

} // namespace Vulkan
