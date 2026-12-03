// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "memory/chunk_epoch.h"
#include "render/game_vk_recorder_internal.h"

namespace Vulkan::GameVkDirect::Detail {

bool BeginSpan(GameThreadCtx& ctx, const PublishedPipeline& pub,
               const PipelineRenderingFormats& formats, const PassEnv& env,
               u64 start_addr, const Gcn::Regs& regs,
               const std::array<float, 2>& effective_scale, u32 effective_scene_size) noexcept {
    RecordedSpan& span = ctx.build.span;
    span = {};
    span.start_addr = start_addr;
    span.formats = formats;
    span.formats_hash = HashRenderingFormats(formats);
    span.expected_static_hash = HashGamePipelineStaticState(regs, u32(regs.primitive_type));
    span.expected_inherited_hash = HashInheritedPassState(regs);
    span.expected_dynamic_base_hash = HashDynamicBaseState(regs);
    span.table_epoch = env.table_epoch;
    span.table_masks = env.table_masks;
    span.invalidation_epoch = env.invalidation_epoch;
    span.set1 = env.bindless_set;
    span.set2 = env.ready_set;
    span.gpu_write_seq = g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0;
    span.published = &pub;
    span.prim_topology = u32(regs.primitive_type);
    span.recorded_target_scale = effective_scale;
    span.jitter_scene = env.jitter_scene;
    span.jitter_ndc = {env.jitter_ndc[0], env.jitter_ndc[1]};
    Shader::AbiV2::ReadyCompactPassPush& pass = span.recorded_cpass;
    pass = {};
    FillPassTransform(regs, effective_scale.data(), pass);
    // A motion span's draws are the gated static class: the ordinary path's own parameter for
    // them is 0 (no history slot), whatever the last inline draw published in the environment.
    pass.motion_param = pub.motion_vectors ? 0u : env.ui_motion_param;
    pass.scene_size = effective_scene_size;
    pass.zero_bda_lo = u32(env.zero_bda);
    pass.zero_bda_hi = u32(env.zero_bda >> 32);
    pass.table_epoch = env.table_epoch;
    pass.table_masks = env.table_masks;
    const u64 rows = pub.multistage ? MultiRowsBaseBda() : RowsBaseBda();
    pass.rows_base_bda_lo = u32(rows);
    pass.rows_base_bda_hi = u32(rows >> 32);
    ctx.build.open = true;
    ctx.build.any_draw = false;
    ctx.build.last_pipeline = nullptr;
    ctx.build.last_dynamic_hash = 0;
    ctx.build.dyn_state.Reset();
    ctx.build.delta.Clear();
    ctx.build.occ.Reset();
    if (!ctx.build.occ_allocated_slots.empty()) {
        DiscardSpanOcclusionSlots(ctx.build.occ_allocated_slots);
        ctx.build.occ_allocated_slots.clear();
    }
    ctx.build.occ_recorded_events.clear();
    ctx.build.pending_hash = 0;
    ctx.build.pending_dwords = 0;
    ctx.build.committed_hash = 0;
    ctx.build.committed_dwords = 0;
    ctx.build.committed_first_word = 0;
    ctx.build.committed_last_word = 0;
    ctx.build.last_noted_ib_va = 0;
    ctx.build.last_noted_ib_size = 0;
    ctx.build.last_noted_vb_begin = 0;
    ctx.build.last_noted_vb_end = 0;
    ctx.build.last_hw_vb_pub = nullptr;
    ctx.build.last_hw_vb_first_block = 0;
    ctx.build.last_hw_vb_end_block = 0;
    NoteOpenSpan(ctx, true, start_addr);
    return true;
}

bool ReserveSlot(GameThreadCtx& ctx, u32& out_slot) noexcept {
    SpanSlots& slots = ctx.build.slots;
    if (slots.NeedsChunk()) {
        if (slots.held) {
            // The current chunk is full: flush it and keep it as part of this span.
            FlushInputs(slots.first, slots.used);
            if (HostPrepEnabled()) {
                if (ShaderV2::ReadyGpuFlatPrepVerify()) {
                    FlushVerifyRows(slots.first, slots.used);
                    if (HostPrepMultiEnabled()) {
                        FlushMultiVerifyRows(slots.first, slots.used);
                    }
                } else if (slots.host_ok) {
                    FlushRows(slots.first, slots.used);
                    if (HostPrepMultiEnabled()) {
                        FlushMultiRows(slots.first, slots.used);
                    }
                    MarkChunkHostPrepped(slots.first, slots.host_table_epoch, slots.host_inv_epoch,
                                         slots.host_ready_set, slots.host_resolve_snapshot);
                } else {
                    ctx.build.span.any_gpu_prep_needed = true;
                }
            }
            ctx.build.span.slot_chunks.push_back(slots.CompleteFull());
        }
        u32 first = 0;
        if (!ReserveChunk(kChunkSlots, first)) {
            // The completed chunks stay in the span so PublishBuild/CloseSpan can release them.
            g_count.spans_rejected_limit.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        slots.Begin(first);
    }
    out_slot = slots.Next();
    return true;
}

bool SplitHostPrepChunk(GameThreadCtx& ctx, u32& out_slot) noexcept {
    SpanSlots& slots = ctx.build.slots;
    if (!slots.held || slots.used == 0) {
        out_slot = slots.Next();
        return true;
    }
    FlushInputs(slots.first, slots.used);
    if (slots.host_ok) {
        FlushRows(slots.first, slots.used);
        if (HostPrepMultiEnabled()) {
            FlushMultiRows(slots.first, slots.used);
        }
        MarkChunkHostPrepped(slots.first, slots.host_table_epoch, slots.host_inv_epoch,
                             slots.host_ready_set, slots.host_resolve_snapshot);
    } else {
        ctx.build.span.any_gpu_prep_needed = true;
    }
    if (const u32 tail = slots.Tail(); tail != 0) {
        DiscardChunk(slots.first + slots.used, tail);
    }
    SlotChunk chunk{};
    if (slots.SealTail(chunk)) {
        ctx.build.span.slot_chunks.push_back(chunk);
    }
    u32 first = 0;
    if (!ReserveChunk(kChunkSlots, first)) {
        g_count.spans_rejected_limit.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    slots.Begin(first);
    out_slot = slots.Next();
    return true;
}

bool BeginSecondary(GameThreadCtx& ctx) noexcept {
    if (ctx.build.cmdbuf) {
        return true;
    }
    const RecordProfScope<true> bine_secondary{ctx, RecordProf::SecondaryBegin};
    const vk::CommandBuffer cmd = AcquireSecondary(ctx);
    if (!cmd) {
        return false;
    }
    RecordedSpan& span = ctx.build.span;
    // The pass environment decides whether this secondary may run inside an active query
    // scope; an unpublished environment means the draw cannot be recorded at all. Read it
    // before cmd.begin: a refusal must hand the never-begun command buffer back as it is.
    PassEnv env{};
    if (!ReadPassEnv(env) || !env.ready_layout) {
        PushReturned(ctx, {cmd, 0});
        return false;
    }
    // The secondary's inheritance flags must equal the primary's minus CONTENTS_SECONDARY
    // (VUID-vkCmdExecuteCommands-flags-06026). A mixed pass (session constant) begins every
    // instance with CONTENTS_INLINE|CONTENTS_SECONDARY, so the secondary declares INLINE too.
    const bool mixed_pass = g_scheduler != nullptr && g_scheduler->MixedPasses();
    ctx.build.rendering = span.formats.InheritanceRenderingInfo(
        mixed_pass ? vk::RenderingFlags{vk::RenderingFlagBits::eContentsInlineKHR}
                   : vk::RenderingFlags{});
    ctx.build.inheritance = vk::CommandBufferInheritanceInfo{};
    ctx.build.inheritance.renderPass = nullptr;
    ctx.build.inheritance.occlusionQueryEnable =
        env.caps.inherited_queries ? VK_TRUE : VK_FALSE;
    ctx.build.inheritance.queryFlags =
        (env.caps.inherited_queries && env.caps.occlusion_query_precise)
            ? vk::QueryControlFlagBits::ePrecise
            : vk::QueryControlFlags{};
    ctx.build.inheritance.pNext = &ctx.build.rendering;
    span.inherited_queries = env.caps.inherited_queries;
    const vk::CommandBufferBeginInfo info{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit |
                 vk::CommandBufferUsageFlagBits::eRenderPassContinue,
        .pInheritanceInfo = &ctx.build.inheritance,
    };
    const vk::PipelineLayout layout = env.ready_layout;
    {
        const RecordProfScope bine_vk_begin{ctx, RecordProf::VkBeginEnd};
        if (cmd.begin(info) != vk::Result::eSuccess) {
            PushReturned(ctx, {cmd, 0});
            return false;
        }
        if (env.bindless_set) {
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout,
                                   Shader::AbiV2::BindlessSet, env.bindless_set, {});
        }
        if (env.ready_set) {
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, Shader::AbiV2::ReadySet,
                                   env.ready_set, {});
        }
        cmd.pushConstants(layout, AllGraphicsStageBits, 0, sizeof(span.recorded_cpass),
                          &span.recorded_cpass);
    }
    ctx.build.last_cpass = span.recorded_cpass;
    ctx.build.has_last_write_masks = false;
    // A fresh command buffer starts with no bound index/vertex buffers: the first draw must
    // emit its bindings even if the previous secondary ended with the same ones.
    ctx.build.has_last_index = false;
    if (VbIbFastEnabled()) {
        ctx.build.has_last_vertex_input = false;
        ctx.build.last_vb_count = 0;
    }
    ctx.build.cmdbuf = cmd;
    return true;
}

bool RecordDrawCore(GameThreadCtx& ctx, BbCp::Op op, u32 body_words, u64 packet_addr,
                    u32 index_offset, const IndirectDrawSpec* indirect_spec) noexcept {
    const auto reject_fate = [&ctx, packet_addr](ZeroAbInlineReason reason) {
        ctx.prep_row_template.valid = false;
        ctx.last_draw_token.entry = nullptr;
        ctx.state_decode_memo.valid = false;
        if (ReportEnabled()) {
            NoteDrawFate(packet_addr, reason);
        }
        return false;
    };
    const RecordProfScope bine_prof{ctx, RecordProf::RecordDraw};
    DcbStream& stream = ctx.streams.Active();
    const bool indexed = IsIndexedDraw(op);

    PassEnv env{};
    bool env_ok = false;
    {
        const RecordProfScope bine_env{ctx, RecordProf::ReadPassEnv};
        env_ok = ReadPassEnv(env);
    }
    if (!env_ok) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_no_env.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "no_env", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (!env.jitter_zero) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_jitter.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "jitter", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    // BB_V2_JITTER_SHADER: a scene span carries the pass's NDC jitter so the GPU thread can put
    // it into the pass's BDA buffer before the span's draws run. The value is the one the last
    // inline draw published; after a frame boundary it belongs to the previous frame's phase, and
    // writing it would shift this frame's scene by the wrong sub-pixel offset. Refuse the draw
    // and let the inline path open the pass (or publish) with the live phase instead.
    if (env.jitter_scene &&
        env.frame != BbStats::gpu_frames.load(std::memory_order_relaxed)) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_jitter_stale.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "jitter_stale", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (!env.ready_layout || !env.bindless_set || !env.ready_set) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        g_count.env_sets.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("env", "layout_or_sets", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (!PrepArenaAvailable() || RowsBaseBda() == 0 || ctx.effective_regs == nullptr) {
        g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("state", nullptr, stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }

    const StagePrograms progs = ResolveStagePrograms(stream.shadow);
    const u64 vs = progs.vertex_pgm;
    const u64 ps = progs.ps_pgm;
    const u64 hs = progs.hs_pgm;
    const u64 ds = progs.ds_pgm;
    const u64 gs = progs.gs_pgm;
    if (!progs.valid_mode || vs == 0) {
        g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("state", "programs", stream, nullptr);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    const bool is_indirect = indirect_spec != nullptr && indirect_spec->active;
    const u16 ind_vtx_sgpr = is_indirect ? indirect_spec->vertex_sgpr_offset : 0u;
    const u16 ind_inst_sgpr = is_indirect ? indirect_spec->instance_sgpr_offset : 0u;
    const u64 ind_pipe_key =
        PackIndirectPipelineKey(is_indirect, ind_vtx_sgpr, ind_inst_sgpr);
    if (!is_indirect && ZeroIndexEnabled() && stream.shadow.num_indices == 0 && ctx.build.open &&
        ctx.build.span.draws != 0) {
        RecordedSpan& span = ctx.build.span;
        span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
        span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
        return true;
    }
    if (EarlyRejectEnabled() &&
        ((indexed && (stream.shadow.index_base_address.Address<u64>() == 0 ||
                      stream.shadow.num_indices == 0)) ||
         (!is_indirect && !indexed && stream.shadow.num_indices == 0))) {
        g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("index", "slice", stream, nullptr, 0);
        return reject_fate(ZeroAbInlineReason::RecIndex);
    }

    if (ResCacheEnabled() && ctx.res_cache == nullptr) {
        ctx.res_cache = std::make_unique<ResCache>();
    }
    ResCache* const res_cache = ctx.res_cache.get();
    const std::span<const u32> vs_ud = progs.vertex_prog->user_data;
    const std::span<const u32> ps_ud = progs.ps_prog->user_data;
    const std::span<const u32> hs_ud =
        progs.hs_prog != nullptr ? std::span<const u32>{progs.hs_prog->user_data} : std::span<const u32>{};
    const std::span<const u32> ds_ud =
        progs.ds_prog != nullptr ? std::span<const u32>{progs.ds_prog->user_data} : std::span<const u32>{};
    const std::span<const u32> gs_ud =
        progs.gs_prog != nullptr ? std::span<const u32>{progs.gs_prog->user_data} : std::span<const u32>{};

    bool motion_possible = false;
    MotionClass motion_class = MotionClass::Plain;
    bool motion_draw = false;
    u32 prim = 0;
    u64 fetch_addr = 0;
    bool self_contained = false;
    {
        const RecordProfScope bine_state{ctx, RecordProf::StateDecode};
        prim = u32(stream.shadow.primitive_type);
        const u32 cur_instances = stream.shadow.num_instances.NumInstances();
        auto& sm = ctx.state_decode_memo;
        const bool state_memo_hit =
            StateMemoEnabled() && sm.valid && sm.stream_serial == stream.serial && sm.vs == vs &&
            sm.num_instances == cur_instances && !sm.motion_has_external_table &&
            (stream.dirty_flags & (DirtyFlags::kPrograms | DirtyFlags::kStaticRegs |
                                   DirtyFlags::kPassTargets | DirtyFlags::kInstances)) == 0 &&
            (!sm.motion_possible || (stream.dirty_vs_ud_slots & sm.motion_vs_ud_mask) == 0) &&
            (sm.indexed == indexed || sm.self_contained);
        if (state_memo_hit) {
            motion_possible = sm.motion_possible;
            motion_class = sm.motion_class;
            motion_draw = sm.motion_draw;
            if (sm.fetch_base >= 0 && u32(sm.fetch_base) + 1 < Gcn::NUM_USER_DATA) {
                fetch_addr =
                    (u64(vs_ud[u32(sm.fetch_base)]) | (u64(vs_ud[u32(sm.fetch_base) + 1]) << 32)) &
                    kFetchAddressMask;
            }
            self_contained = sm.self_contained;
        } else {
            motion_possible = PipelineStore::MotionPossibleFromRegs(stream.shadow);
            u16 motion_vs_mask = 0u;
            bool motion_ext = false;
            if (motion_possible) {
                const ProgramWitness* const vs_witness = FindProgramWitness(vs);
                ComputeMotionUdMask(vs_witness, motion_vs_mask, motion_ext);
                motion_class = vs_witness != nullptr && vs_witness->valid
                                   ? ClassifyMotion(*vs_witness, vs_ud, cur_instances)
                                   : MotionClass::Unknown;
                switch (motion_class) {
                case MotionClass::Static:
                    BB_GVK_INC(ctx, motion_static);
                    break;
                case MotionClass::Dynamic:
                    BB_GVK_INC(ctx, motion_dynamic);
                    break;
                case MotionClass::Plain:
                    BB_GVK_INC(ctx, motion_plain);
                    break;
                case MotionClass::Unknown:
                    BB_GVK_INC(ctx, motion_unknown);
                    break;
                }
                if (motion_class == MotionClass::Unknown) {
                    g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                    g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                    g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
                    ReportDrawReject("pipe_miss", "motion_unknown", stream, nullptr);
                    return reject_fate(ZeroAbInlineReason::RecOther);
                }
                if (motion_class == MotionClass::Dynamic && !MotionDynamicEnabled()) {
                    g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                    g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                    g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
                    ReportDrawReject("pipe_miss", "motion_dynamic", stream, nullptr);
                    return reject_fate(ZeroAbInlineReason::RecOther);
                }
            }
            motion_draw = motion_class == MotionClass::Static ||
                          (motion_class == MotionClass::Dynamic && MotionDynamicEnabled());

            const s32 fetch_base = FindProgramFetch(vs);
            if (fetch_base >= 0 && u32(fetch_base) + 1 < Gcn::NUM_USER_DATA) {
                fetch_addr =
                    (u64(vs_ud[u32(fetch_base)]) | (u64(vs_ud[u32(fetch_base) + 1]) << 32)) &
                    kFetchAddressMask;
            }

            self_contained =
                stream.clear_state_seen ||
                (stream.Has(0xC242) && // VGT_PRIMITIVE_TYPE
                 PassStateKnown(stream) &&
                 DynamicStateKnown(stream.known, Gcn::Regs::NumRegs) &&
                 DrawStateKnown(stream.known, Gcn::Regs::NumRegs, indexed));

            if (StateMemoEnabled()) {
                sm.valid = true;
                sm.stream_serial = stream.serial;
                sm.vs = vs;
                sm.num_instances = cur_instances;
                sm.fetch_base = fetch_base;
                sm.motion_possible = motion_possible;
                sm.motion_has_external_table = motion_ext;
                sm.motion_vs_ud_mask = motion_vs_mask;
                sm.motion_class = motion_class;
                sm.motion_draw = motion_draw;
                sm.self_contained = self_contained;
                sm.indexed = indexed;
            }
        }
        if (is_indirect && motion_draw) {
            g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }

    const Gcn::Regs* effective = nullptr;
    MotionClass effective_motion_class = motion_class;
    const PublishedPipeline* pub = nullptr;
    PipelineRenderingFormats formats{};

    const bool witness_key_active = WitnessEnabled() && WitnessKeyEnabled();
    bool draw_witness_computed = false;
    bool draw_witness_ok = false;
    u64 draw_witness = 0;
    const auto ensure_draw_witness = [&]() -> bool {
        if (!draw_witness_computed) {
            draw_witness_computed = true;
            const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
            draw_witness_ok =
                TryComputeDrawWitness(vs, ps, hs, ds, gs, fetch_addr, vs_ud, ps_ud, hs_ud, ds_ud,
                                      gs_ud, res_cache, draw_witness) == WitnessCheck::Match;
        }
        return draw_witness_ok;
    };

    bool seed_cache_hit = false;
    u64 seed_dynamic_hash = 0;
    u64 seed_generation = 0;
    u64 draw_ready_req_seq = 0;
    VerifyDraw verify_draw{};
    HostRowIndices host_indices{};
    const HostRowIndices* active_host_indices = &host_indices;
    DrawResTags draw_res_tags{};
    bool draw_cache_hit = false;
    bool draw_cache_key_ready = false;
    DrawCache::Key draw_cache_key{};
    u32 draw_cache_set = 0;
    DrawCache::Entry* draw_cache_slot = nullptr;
    const FetchWitness* token_fetch_w = nullptr;
    const ProgramWitness* token_vs_w = nullptr;
    const ProgramWitness* token_ps_w = nullptr;
    u64 token_mat_hash = 0;

    const auto apply_draw_regs_to = [&](Gcn::Regs& seeded) {
        seeded.vs_program = stream.shadow.vs_program;
        seeded.ps_program = stream.shadow.ps_program;
        if (stream.shadow.stage_enable.raw != Gcn::ShaderStageEnable::VgtStages::Vs) {
            seeded.hs_program = stream.shadow.hs_program;
            seeded.gs_program = stream.shadow.gs_program;
            seeded.es_program = stream.shadow.es_program;
            seeded.ls_program = stream.shadow.ls_program;
        }
        seeded.index_base_address = stream.shadow.index_base_address;
        seeded.index_buffer_type = stream.shadow.index_buffer_type;
        seeded.num_indices = stream.shadow.num_indices;
        seeded.num_instances = stream.shadow.num_instances;
        seeded.index_offset = stream.shadow.index_offset;
    };

    if (!is_indirect && DrawCacheEnabled() && !GateFilterEnabled()) {
        const RecordProfScope<true> bine_cache{ctx, RecordProf::DrawCacheLookup};
        if (ctx.draw_cache == nullptr) {
            ctx.draw_cache = std::make_unique<DrawCache>(bb_cpu_deck_opt() != 0);
        }
        const bool opt = DrawCacheOptEnabled();
        const u64 formats_hint =
            self_contained
                ? 0ull
                : ((ctx.build.open && ctx.build.span.published != nullptr)
                       ? ctx.build.span.published->formats_hash
                       : stream.last_formats_hash);
        const u64 live_dir_gen = DirectoryGeneration();
        const ResCache::Epoch live_res_epoch_fast = CaptureResEpoch();
        const bool cur_instanced = stream.shadow.num_instances.NumInstances() > 1;
        bool last_token_hit = false;
        if (LastTokenEnabled()) {
            const auto& tok = ctx.last_draw_token;
            u64 check_hash = 0;
            if (tok.entry != nullptr && tok.entry->valid &&
                tok.entry->entry_generation == tok.entry_generation &&
                !tok.entry->ud_masks.has_aux_stage &&
                tok.stream_serial == stream.serial &&
                tok.static_regs_version == stream.static_regs_version &&
                (stream.dirty_flags & DirtyFlags::kMaterialMask) == 0u &&
                (stream.dirty_vs_ud_slots & tok.entry->ud_masks.vs_material_mask) == 0u &&
                (stream.dirty_ps_ud_slots & tok.entry->ud_masks.ps_material_mask) == 0u &&
                tok.vs == vs && tok.ps == ps && tok.fetch_addr == fetch_addr &&
                tok.self_contained == self_contained &&
                tok.scene_mip_bias_active == env.scene_mip_bias_active &&
                tok.instanced == cur_instanced && tok.directory_generation == live_dir_gen &&
                tok.res_epoch == live_res_epoch_fast && tok.entry->pub != nullptr &&
                (self_contained || formats_hint == 0 ||
                 tok.entry->pub->formats_hash == formats_hint) &&
                tok.entry->res_tags.StillValid() &&
                (!tok.entry->ud_masks.has_external_table ||
                 (ComputeMaterialDescriptorHash(tok.fetch_witness, tok.vs_witness, tok.ps_witness,
                                                nullptr, nullptr, nullptr, vs_ud, ps_ud, {}, {},
                                                {}, check_hash) &&
                  check_hash == tok.material_hash))) {
                last_token_hit = true;
                draw_cache_hit = true;
                draw_cache_slot = tok.entry;
                token_fetch_w = tok.fetch_witness;
                token_vs_w = tok.vs_witness;
                token_ps_w = tok.ps_witness;
                token_mat_hash = tok.material_hash;
                pub = tok.entry->pub;
                formats = tok.entry->formats;
                effective_motion_class = MotionClass(tok.entry->effective_motion_class);
                draw_ready_req_seq = tok.entry->draw_ready_req_seq;
                if (HostPrepEnabled()) {
                    active_host_indices = &tok.entry->host_indices;
                }
                if (VerifyMode()) {
                    verify_draw.images = tok.entry->verify_images;
                    verify_draw.samplers = tok.entry->verify_samplers;
                    verify_draw.res_key_hash = tok.entry->verify_res_key_hash;
                }
                if (ReportEnabled()) {
                    BB_GVK_INC(ctx, draw_cache_hits);
                }
            }
        }
        const WitnessMemo::Entry* const wmemo =
            last_token_hit ? nullptr
                           : ctx.draw_cache->witness_memo.Lookup(vs, ps, hs, ds, gs, fetch_addr,
                                                                 live_dir_gen);
        u64 cur_mat_hash = 0;
        if (last_token_hit) {
            // Fast O(1) hit: skipped witness_memo, ComputeMaterialDescriptorHash, and set probe.
        } else if (wmemo == nullptr) {
            if (ReportEnabled()) {
                BB_GVK_INC(ctx, draw_cache_misses);
                BB_GVK_INC(ctx, draw_cache_miss_wmemo);
            }
        } else if (!ComputeMaterialDescriptorHash(wmemo->fetch_witness, wmemo->vs_witness,
                                                  wmemo->ps_witness, wmemo->hs_witness,
                                                  wmemo->ds_witness, wmemo->gs_witness, vs_ud,
                                                  ps_ud, hs_ud, ds_ud, gs_ud, cur_mat_hash)) {
            if (ReportEnabled()) {
                BB_GVK_INC(ctx, draw_cache_misses);
                BB_GVK_INC(ctx, draw_cache_miss_mat_hash);
            }
        }
        if (wmemo != nullptr && cur_mat_hash != 0) {
            draw_cache_key_ready = true;
            draw_cache_key.vs = vs;
            draw_cache_key.ps = ps;
            draw_cache_key.hs = hs;
            draw_cache_key.ds = ds;
            draw_cache_key.gs = gs;
            draw_cache_key.fetch_addr = fetch_addr;
            draw_cache_key.material_hash = cur_mat_hash;
            draw_cache_key.motion_class = u8(motion_class);
            draw_cache_key.motion_draw = motion_draw;
            draw_cache_key.instanced = stream.shadow.num_instances.NumInstances() > 1;
            draw_cache_key.self_contained = self_contained;
            draw_cache_key.scene_mip_bias_active = env.scene_mip_bias_active;

            const ResCache::Epoch live_res_epoch = CaptureResEpoch();
            DrawCache::Entry* key_match = nullptr;
            const u32 num_ways = ctx.draw_cache->num_ways;
            std::span<DrawCache::Entry> set{};
            bool saw_pass_mismatch = false;
            bool self_formats_checked = false;
            bool self_formats_valid = false;
            u64 self_formats_hash = 0;
            const auto self_entry_matches = [&](const DrawCache::Entry& e) -> bool {
                if (e.stream_serial == stream.serial &&
                    e.static_regs_version == stream.static_regs_version) {
                    return true;
                }
                if (!opt || e.pub == nullptr) {
                    return false;
                }
                if (!SnapshotMatchesWrittenStatics(e.pub->snapshot, stream.shadow, stream.known,
                                                   Gcn::Regs::NumRegs)) {
                    return false;
                }
                if (!self_formats_checked) {
                    self_formats_checked = true;
                    PipelineRenderingFormats tmp_fmts{};
                    bool tmp_invalid = false;
                    if (g_instance != nullptr &&
                        BuildFormatsFromRegs(*g_instance, stream.shadow, tmp_fmts, &tmp_invalid,
                                             motion_draw) &&
                        !tmp_invalid) {
                        self_formats_valid = true;
                        self_formats_hash = HashRenderingFormats(tmp_fmts);
                    }
                }
                return self_formats_valid && e.pub->formats_hash == self_formats_hash;
            };

            draw_cache_set = DrawCache::SetIndex(draw_cache_key, ctx.draw_cache->num_sets);
            set = ctx.draw_cache->SetAt(draw_cache_set);
            if (!opt) {
                for (u32 w = 0; w < num_ways; ++w) {
                    if (set[w].valid && DrawCache::KeysEqual(set[w].key, draw_cache_key)) {
                        key_match = &set[w];
                        break;
                    }
                }
            } else {
                for (u32 w = 0; w < num_ways; ++w) {
                    if (!set[w].valid || !DrawCache::KeysEqual(set[w].key, draw_cache_key)) {
                        continue;
                    }
                    const bool pass_ok =
                        self_contained
                            ? self_entry_matches(set[w])
                            : (set[w].pub != nullptr &&
                               (formats_hint == 0 || set[w].pub->formats_hash == formats_hint) &&
                               SnapshotMatchesWrittenStatics(set[w].pub->snapshot, stream.shadow,
                                                             stream.known, Gcn::Regs::NumRegs));
                    if (pass_ok) {
                        key_match = &set[w];
                        break;
                    }
                    saw_pass_mismatch = true;
                }
            }

            if (key_match != nullptr) {
                bool valid = true;
                bool tag_refresh_hit = false;
                if (key_match->directory_generation != live_dir_gen) {
                    valid = false;
                    if (ReportEnabled()) {
                        BB_GVK_INC(ctx, draw_cache_miss_dir_gen);
                    }
                } else if (!(key_match->res_epoch == live_res_epoch)) {
                    valid = false;
                    if (ReportEnabled()) {
                        BB_GVK_INC(ctx, draw_cache_miss_epoch);
                    }
                } else if (!key_match->res_tags.StillValid()) {
                    if (opt && key_match->pub != nullptr) {
                        pub = key_match->pub;
                        formats = key_match->formats;
                        effective_motion_class = MotionClass(key_match->effective_motion_class);
                        WitnessCheck registered = WitnessCheck::Unresolved;
                        {
                            const RecordProfScope bine_reg{ctx, RecordProf::RegisterRes};
                            registered = RegisterDrawReadyResources(
                                *pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, draw_ready_req_seq,
                                VerifyMode() ? &verify_draw : nullptr, res_cache, &draw_res_tags,
                                HostPrepEnabled() ? &host_indices : nullptr);
                        }
                        const bool can_cache_refresh =
                            registered == WitnessCheck::Match && !draw_res_tags.overflow &&
                            (!HostPrepEnabled() || host_indices.CanCacheInDrawCache());
                        if (can_cache_refresh) {
                            tag_refresh_hit = true;
                            key_match->res_tags = draw_res_tags;
                            key_match->draw_ready_req_seq = draw_ready_req_seq;
                            if (HostPrepEnabled()) {
                                key_match->host_indices = host_indices;
                            }
                            if (PrepRowCacheEnabled()) {
                                key_match->prep_template.Build(
                                    pub->plan_id, pub->twin_plan_id, pub->multistage,
                                    host_indices.images, host_indices.samplers,
                                    host_indices.aux_images, host_indices.aux_samplers);
                            }
                            if (VerifyMode()) {
                                key_match->verify_images = verify_draw.images;
                                key_match->verify_samplers = verify_draw.samplers;
                                key_match->verify_res_key_hash = verify_draw.res_key_hash;
                            }
                            if (self_contained) {
                                key_match->stream_serial = stream.serial;
                                key_match->static_regs_version = stream.static_regs_version;
                            }
                            if (ReportEnabled()) {
                                BB_GVK_INC(ctx, draw_cache_tag_refresh);
                            }
                        } else {
                            if (registered == WitnessCheck::Match) {
                                key_match->valid = false;
                            }
                            pub = nullptr;
                            formats = {};
                            effective_motion_class = motion_class;
                            draw_ready_req_seq = 0;
                            host_indices = {};
                            draw_res_tags = {};
                            verify_draw = {};
                            valid = false;
                            if (ReportEnabled()) {
                                BB_GVK_INC(ctx, draw_cache_miss_tag);
                            }
                        }
                    } else {
                        valid = false;
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_miss_tag);
                        }
                    }
                } else if (!opt && self_contained) {
                    if (key_match->stream_serial != stream.serial ||
                        key_match->static_regs_version != stream.static_regs_version) {
                        valid = false;
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_miss_self_ver);
                        }
                    }
                } else if (!opt) {
                    if ((formats_hint != 0 && key_match->pub->formats_hash != formats_hint) ||
                        !SnapshotMatchesWrittenStatics(key_match->pub->snapshot, stream.shadow,
                                                       stream.known, Gcn::Regs::NumRegs)) {
                        valid = false;
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_miss_indirect);
                        }
                    }
                }
                if (valid) {
                    draw_cache_hit = true;
                    draw_cache_slot = key_match;
                    token_fetch_w = wmemo->fetch_witness;
                    token_vs_w = wmemo->vs_witness;
                    token_ps_w = wmemo->ps_witness;
                    token_mat_hash = cur_mat_hash;
                    const u8 old_lru = key_match->lru;
                    for (u32 w = 0; w < num_ways; ++w) {
                        if (set[w].lru > old_lru) {
                            --set[w].lru;
                        }
                    }
                    key_match->lru = u8(num_ways - 1);
                    if (!tag_refresh_hit) {
                        if (ReportEnabled()) {
                            BB_GVK_INC(ctx, draw_cache_hits);
                        }
                        pub = key_match->pub;
                        formats = key_match->formats;
                        effective_motion_class = MotionClass(key_match->effective_motion_class);
                        draw_ready_req_seq = key_match->draw_ready_req_seq;
                        if (HostPrepEnabled()) {
                            active_host_indices = &key_match->host_indices;
                        }
                        if (VerifyMode()) {
                            verify_draw.images = key_match->verify_images;
                            verify_draw.samplers = key_match->verify_samplers;
                            verify_draw.res_key_hash = key_match->verify_res_key_hash;
                        }
                        if (opt && self_contained) {
                            key_match->stream_serial = stream.serial;
                            key_match->static_regs_version = stream.static_regs_version;
                        }
                    }
                } else {
                    draw_cache_slot = key_match;
                    if (ReportEnabled()) {
                        g_count.draw_cache_misses.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else {
                if (ReportEnabled()) {
                    g_count.draw_cache_misses.fetch_add(1, std::memory_order_relaxed);
                    if (saw_pass_mismatch) {
                        if (self_contained) {
                            BB_GVK_INC(ctx, draw_cache_miss_self_ver);
                        } else {
                            BB_GVK_INC(ctx, draw_cache_miss_indirect);
                        }
                    } else {
                        BB_GVK_INC(ctx, draw_cache_miss_key);
                    }
                }
                for (u32 w = 0; w < num_ways; ++w) {
                    if (!set[w].valid || set[w].lru == 0) {
                        draw_cache_slot = &set[w];
                        break;
                    }
                }
                if (draw_cache_slot == nullptr) {
                    draw_cache_slot = &set[0];
                }
            }
        }
        if (draw_cache_hit) {
            if (self_contained) {
                effective = &stream.shadow;
            } else {
                Gcn::Regs& seeded = *ctx.effective_regs;
                if (ctx.last_seeded_pub == pub && ctx.last_seeded_serial == stream.serial &&
                    ctx.last_seeded_static_version == stream.static_regs_version) {
                    if (ctx.last_seeded_dynamic_version != stream.dynamic_version) {
                        if (stream.clear_state_seen) {
                            std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
                        } else {
                            for (const u32 word : stream.written_snapshot_words) {
                                if (word < Gcn::Regs::NumRegs) {
                                    seeded.reg_array[word] = stream.shadow.reg_array[word];
                                }
                            }
                        }
                        ctx.last_seeded_dynamic_version = stream.dynamic_version;
                        ctx.last_dynamic_hash = HashDynamicBaseState(seeded);
                    }
                    seed_cache_hit = true;
                    seed_dynamic_hash = ctx.last_dynamic_hash;
                } else {
                    ctx.last_seeded_pub = nullptr;
                    if (stream.clear_state_seen) {
                        std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
                    } else {
                        ApplyRegSnapshot(pub->snapshot, seeded);
                        for (const u32 word : stream.written_snapshot_words) {
                            if (word < Gcn::Regs::NumRegs) {
                                seeded.reg_array[word] = stream.shadow.reg_array[word];
                            }
                        }
                    }
                    ctx.last_seeded_pub = pub;
                    ctx.last_seeded_serial = stream.serial;
                    ctx.last_seeded_static_version = stream.static_regs_version;
                    ctx.last_seeded_dynamic_version = stream.dynamic_version;
                    if (draw_cache_slot != nullptr &&
                        draw_cache_slot->dynamic_serial == stream.serial &&
                        draw_cache_slot->dynamic_version == stream.dynamic_version) {
                        seed_cache_hit = true;
                        seed_dynamic_hash = draw_cache_slot->dynamic_hash;
                        ctx.last_dynamic_hash = draw_cache_slot->dynamic_hash;
                    }
                }
                apply_draw_regs_to(seeded);
                if (ZeroIndexEnabled() && seeded.num_indices == 0 && ctx.build.open &&
                    ctx.build.span.draws != 0) {
                    RecordedSpan& span = ctx.build.span;
                    span.dwords =
                        u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
                    span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
                    return true;
                }
                if ((indexed && (seeded.index_base_address.Address<u64>() == 0 ||
                                 seeded.num_indices == 0)) ||
                    (!indexed && seeded.num_indices == 0)) {
                    g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
                    ReportDrawReject("index", "slice", stream, pub, 0);
                    return reject_fate(ZeroAbInlineReason::RecIndex);
                }
                effective = &seeded;
            }
        }
    }

    // Path A: the stream knows the whole pass, so the draw's own register file is authoritative.
    if (!draw_cache_hit && self_contained) {
        const RecordProfScope bine_path_a{ctx, RecordProf::PathALookup};
        bool formats_invalid = false;
        const bool formats_known = BuildFormatsFromRegs(*g_instance, stream.shadow, formats,
                                                        &formats_invalid, motion_draw);
        if (formats_invalid) {
            g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_fmt_mismatch.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("pipe_fmt_corrupt", nullptr, stream, nullptr);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        if (formats_known) {
            const u64 static_hash = HashGamePipelineStaticState(stream.shadow, prim);
            const u64 formats_hash = HashRenderingFormats(formats);
            const u64 lookup_witness =
                (witness_key_active && ensure_draw_witness()) ? draw_witness : 0;
            if (!witness_key_active || draw_witness_ok) {
                const u64 dir_gen = PipeMemoEnabled() ? DirectoryGeneration() : 0;
                const u8 pref_clip =
                    stream.RangeKnown(0xA204u, 1u)
                        ? static_cast<u8>((stream.shadow.reg_array[0xA204u] >> 19) & 1u)
                        : (stream.has_clip_space ? stream.last_clip_space
                                                 : (env.active_clip_space & 1u));
                const int pref_clip_arg = ClipSpaceDualEnabled() ? int(pref_clip) : -1;
                const PipeMemo::ExactKey memo_key{vs,           ps,           hs,
                                                  ds,           gs,           static_hash,
                                                  fetch_addr,   formats_hash, lookup_witness,
                                                  motion_draw,  ind_pipe_key,
                                                  ClipSpaceDualEnabled() ? pref_clip : u8{0}};
                const PublishedPipeline* exact = nullptr;
                if (!PipeMemoEnabled() || !ctx.pipe_memo.LookupExact(memo_key, dir_gen, exact)) {
                    exact = FindPipeline(vs, ps, static_hash, fetch_addr, motion_draw, hs, ds, gs,
                                         lookup_witness, ind_pipe_key, pref_clip_arg);
                    if (PipeMemoEnabled() && exact != nullptr && exact->eligible && exact->handle &&
                        exact->plan_id != kInvalidPlanId && formats_hash == exact->formats_hash) {
                        ctx.pipe_memo.StoreExact(memo_key, dir_gen, exact);
                    }
                }
                if (exact != nullptr && exact->eligible && exact->handle &&
                    exact->plan_id != kInvalidPlanId && formats_hash == exact->formats_hash) {
                    if (witness_key_active) {
                        const bool gate_ok =
                            !GateFilterEnabled() ||
                            DrawGatesAllow(*exact, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud);
                        if (gate_ok && exact->witness_valid &&
                            CheckSceneMipBias(*exact, env.scene_mip_bias_active)) {
                            pub = exact;
                            effective = &stream.shadow;
                        } else {
                            NoteWitnessMiss(true);
                        }
                    } else {
                        WitnessCheck witness = WitnessCheck::Unresolved;
                        {
                            const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
                            witness = CheckDrawWitness(*exact, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud,
                                                       env.scene_mip_bias_active, res_cache);
                        }
                        if (witness == WitnessCheck::Match) {
                            pub = exact;
                            effective = &stream.shadow;
                        } else {
                            NoteWitnessMiss(witness == WitnessCheck::Mismatch);
                        }
                    }
                }
            } else {
                NoteWitnessMiss(false);
            }
        }
    }

    // Path B: a sliced DCB. Seed from every template variant of the (vs, ps) pair and keep the
    // ones whose static words the slice actually wrote still agree.
    // BB_GAME_VK_DIRECT_SEED_CACHE: while the stream's seed_version is unchanged, the template,
    // the seeded register file and both hashes built for the previous draw are still exactly
    // what this draw needs: only the per-draw index/program fields are refreshed.
    std::array<const PublishedPipeline*, kMaxTemplateVariants> matching{};
    u32 matching_count = 0;
    if (!draw_cache_hit && effective == nullptr) {
        const bool seed_cache_enabled = SeedCacheEnabled();
        bool cached = !is_indirect && seed_cache_enabled && ctx.seed_cache.valid &&
                      ctx.seed_cache.serial == stream.serial &&
                      ctx.seed_cache.version == stream.seed_version &&
                      ctx.seed_cache.directory_generation == DirectoryGeneration() &&
                      ctx.seed_cache.fetch_addr == fetch_addr &&
                      ctx.seed_cache.motion == motion_draw &&
                      ctx.seed_cache.pub != nullptr && !ctx.seed_cache.pub->is_indirect &&
                      (!ClipSpaceDualEnabled() || stream.RangeKnown(0xA204u, 1u) ||
                       SnapshotClipSpace(ctx.seed_cache.pub->snapshot) ==
                           (stream.has_clip_space ? stream.last_clip_space
                                                  : (env.active_clip_space & 1u)));
        if (cached) {
            if (witness_key_active) {
                if (!ensure_draw_witness() || !ctx.seed_cache.pub->witness_valid ||
                    ctx.seed_cache.pub->witness != draw_witness ||
                    !CheckSceneMipBias(*ctx.seed_cache.pub, env.scene_mip_bias_active) ||
                    (GateFilterEnabled() &&
                     !DrawGatesAllow(*ctx.seed_cache.pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud))) {
                    cached = false;
                }
            } else {
                WitnessCheck witness = WitnessCheck::Unresolved;
                {
                    const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
                    witness = CheckDrawWitness(*ctx.seed_cache.pub, vs_ud, ps_ud, hs_ud, ds_ud,
                                               gs_ud, env.scene_mip_bias_active, res_cache);
                }
                if (witness != WitnessCheck::Match) {
                    // The cached variant was published for another format, or its V# is unreadable
                    // now: the candidate pass below may still find a matching variant of the pair.
                    cached = false;
                }
            }
        }
        Gcn::Regs& seeded = *ctx.effective_regs;
        const auto apply_seed = [&](const PublishedPipeline& entry) {
            if (stream.clear_state_seen) {
                std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
            } else {
                ApplyRegSnapshot(entry.snapshot, seeded);
                for (const u32 word : stream.written_snapshot_words) {
                    if (word < Gcn::Regs::NumRegs) {
                        seeded.reg_array[word] = stream.shadow.reg_array[word];
                    }
                }
            }
        };
        // The per-draw registers are never part of the template seed: a sliced DCB writes them
        // before every draw, and the seed cache keeps them out of its key.
        const auto apply_draw_regs = [&] {
            seeded.vs_program = stream.shadow.vs_program;
            seeded.ps_program = stream.shadow.ps_program;
            seeded.hs_program = stream.shadow.hs_program;
            seeded.gs_program = stream.shadow.gs_program;
            seeded.es_program = stream.shadow.es_program;
            seeded.ls_program = stream.shadow.ls_program;
            seeded.index_base_address = stream.shadow.index_base_address;
            seeded.index_buffer_type = stream.shadow.index_buffer_type;
            seeded.num_indices = stream.shadow.num_indices;
            seeded.num_instances = stream.shadow.num_instances;
            seeded.index_offset = stream.shadow.index_offset;
        };
        if (seed_cache_enabled) {
            ctx.seed_lookup.Record(cached);
        }
        if (cached) {
            seed_cache_hit = true;
            pub = ctx.seed_cache.pub;
            seed_dynamic_hash = ctx.seed_cache.dynamic_hash;
        } else {
            // Read before the lookup: a publication racing the recording then only makes the
            // next draw miss (conservative), never reuse a variant the lookup did not see.
            seed_generation = DirectoryGeneration();
            u32 candidate_count = 0;
            {
                const RecordProfScope bine_prof{ctx, RecordProf::PathBLookup};
                std::array<const PublishedPipeline*, kMaxTemplateVariants> candidates{};
                if (!PipeMemoEnabled() ||
                    !ctx.pipe_memo.LookupCandidates(vs, ps, hs, ds, gs, seed_generation,
                                                    candidates, candidate_count)) {
                    candidate_count = FindCandidates(vs, ps, candidates, hs, ds, gs);
                    if (PipeMemoEnabled()) {
                        ctx.pipe_memo.StoreCandidates(vs, ps, hs, ds, gs, seed_generation,
                                                      candidates, candidate_count);
                    }
                }
                const PublishedPipeline* first_ineligible = nullptr;
                bool saw_ineligible = false;
                bool saw_no_plan = false;
                bool saw_fetch_mismatch = false;
                bool saw_statics_mismatch = false;
                bool saw_witness_mismatch = false;
                bool saw_witness_unresolved = false;
                bool saw_gate_ce = false;
                const PublishedPipeline* first_statics_candidate = nullptr;
                matching_count = 0;
                for (u32 i = 0; i < candidate_count; ++i) {
                    const PublishedPipeline* const candidate = candidates[i];
                    if (candidate == nullptr) {
                        continue;
                    }
                    if (!candidate->eligible) {
                        if (first_ineligible == nullptr) {
                            first_ineligible = candidate;
                        }
                        saw_ineligible = true;
                        continue;
                    }
                    // A self-contained stream's registers are authoritative for the motion bit;
                    // a slice's are not (its color/depth words may come from the seed), and the
                    // post-seed check below decides between the two variants.
                    if (self_contained &&
                        (candidate->motion_vectors ? 1 : 0) != (motion_draw ? 1 : 0)) {
                        continue;
                    }
                    if (candidate->is_indirect != is_indirect ||
                        (is_indirect &&
                         (candidate->indirect_vertex_sgpr != ind_vtx_sgpr ||
                          candidate->indirect_instance_sgpr != ind_inst_sgpr))) {
                        continue;
                    }
                    if (candidate->fetch_addr != fetch_addr) {
                        saw_fetch_mismatch = true;
                        continue; // another uber-shader fetch layout: its vertices are not ours
                    }
                    if (!candidate->handle || candidate->plan_id == kInvalidPlanId) {
                        saw_no_plan = true;
                        continue;
                    }
                    if (!SnapshotMatchesWrittenStatics(candidate->snapshot, stream.shadow,
                                                       stream.known, Gcn::Regs::NumRegs)) {
                        saw_statics_mismatch = true;
                        if (first_statics_candidate == nullptr) {
                            first_statics_candidate = candidate;
                        }
                        continue;
                    }
                    if (witness_key_active) {
                        if (!ensure_draw_witness()) {
                            saw_witness_unresolved = true;
                            break;
                        }
                        if (!candidate->witness_valid || candidate->witness != draw_witness ||
                            !CheckSceneMipBias(*candidate, env.scene_mip_bias_active) ||
                            (GateFilterEnabled() &&
                             !DrawGatesAllow(*candidate, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud,
                                             &saw_gate_ce))) {
                            saw_witness_mismatch = true;
                            continue;
                        }
                    } else {
                        WitnessCheck witness = WitnessCheck::Unresolved;
                        {
                            const RecordProfScope bine_witness{ctx, RecordProf::WitnessCheck};
                            witness = CheckDrawWitness(*candidate, vs_ud, ps_ud, hs_ud, ds_ud,
                                                       gs_ud, env.scene_mip_bias_active, res_cache);
                        }
                        if (witness != WitnessCheck::Match) {
                            saw_witness_mismatch |= witness == WitnessCheck::Mismatch;
                            saw_witness_unresolved |= witness == WitnessCheck::Unresolved;
                            continue;
                        }
                    }
                    matching[matching_count++] = candidate;
                }
                const u64 formats_hint =
                    (ctx.build.open && ctx.build.span.published != nullptr)
                        ? ctx.build.span.published->formats_hash
                        : stream.last_formats_hash;
                if (matching_count > 1 && formats_hint != 0) {
                    u32 kept = 0;
                    for (u32 i = 0; i < matching_count; ++i) {
                        if (matching[i]->formats_hash == formats_hint) {
                            matching[kept++] = matching[i];
                        }
                    }
                    if (kept != 0) {
                        matching_count = kept;
                    }
                }
                if (matching_count > 1 && ClipSpaceDualEnabled() &&
                    !stream.RangeKnown(0xA204u, 1u)) {
                    const u8 pref_clip = stream.has_clip_space ? stream.last_clip_space
                                                               : (env.active_clip_space & 1u);
                    u32 kept = 0;
                    for (u32 i = 0; i < matching_count; ++i) {
                        if (SnapshotClipSpace(matching[i]->snapshot) == pref_clip) {
                            matching[kept++] = matching[i];
                        }
                    }
                    if (kept != 0) {
                        matching_count = kept;
                    }
                }
                if (matching_count > 1 && stream.last_inherited_hash != 0) {
                    u32 kept = 0;
                    for (u32 i = 0; i < matching_count; ++i) {
                        if (matching[i]->inherited_state_hash == stream.last_inherited_hash) {
                            matching[kept++] = matching[i];
                        }
                    }
                    if (kept != 0) {
                        matching_count = kept;
                    }
                }
                if (matching_count != 0) {
                    u32 best = 0;
                    u32 best_score = 0;
                    u64 best_hits = 0;
                    for (u32 i = 0; i < matching_count; ++i) {
                        u32 score = 0;
                        if (formats_hint != 0 && matching[i]->formats_hash == formats_hint) {
                            score += 2;
                        }
                        if (stream.last_inherited_hash != 0 &&
                            matching[i]->inherited_state_hash == stream.last_inherited_hash) {
                            ++score;
                        }
                        const u64 hits = matching[i]->use_hits.load(std::memory_order_relaxed);
                        // Equal scores (0 included) fall back to the variant that served the
                        // most draws: a pass whose hint is unknown must not flip between
                        // variants.
                        if (i == 0 || score > best_score ||
                            (score == best_score && hits > best_hits)) {
                            best_score = score;
                            best_hits = hits;
                            best = i;
                        }
                    }
                    pub = matching[best];
                } else {
                    g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                    ZeroAbInlineReason pipe_reason = ZeroAbInlineReason::RecOther;
                    if (candidate_count == 0) {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = (hs != 0 || ds != 0 || gs != 0)
                                          ? ZeroAbInlineReason::RecNocandMultistage
                                          : ZeroAbInlineReason::RecNocandReady;
                        g_count.pipe_miss_nocand.fetch_add(1, std::memory_order_relaxed);
                        if (vs == 0) {
                            g_count.pipe_miss_vs_zero.fetch_add(1, std::memory_order_relaxed);
                        } else if (ps == 0) {
                            g_count.pipe_miss_ps_zero.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            g_count.pipe_miss_pair_unknown.fetch_add(1, std::memory_order_relaxed);
                        }
                        NoteMissPair(vs, ps);
                        ReportDrawReject("pipe_miss", "no_candidate", stream, nullptr,
                                         candidate_count);
                    } else if (saw_ineligible) {
                        g_count.pipe_ineligible.fetch_add(1, std::memory_order_relaxed);
                        ReportDrawReject("pipe_ineligible", nullptr, stream, first_ineligible,
                                         candidate_count);
                    } else if (saw_no_plan) {
                        g_count.pipe_no_plan.fetch_add(1, std::memory_order_relaxed);
                        ReportDrawReject("pipe_no_plan", nullptr, stream, nullptr,
                                         candidate_count);
                    } else if (saw_gate_ce) {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_witness.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecCe;
                        ReportDrawReject("pipe_miss", "gate_ce", stream, nullptr, candidate_count);
                    } else if (saw_witness_mismatch || saw_witness_unresolved) {
                        NoteWitnessMiss(saw_witness_mismatch);
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_witness.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecWitness;
                        ReportDrawReject("pipe_miss",
                                         saw_witness_mismatch ? "witness" : "witness_unresolved",
                                         stream, nullptr, candidate_count);
                    } else if (!saw_statics_mismatch && saw_fetch_mismatch) {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_fetch_addr.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecFetch;
                        ReportDrawReject("pipe_miss", "fetch_addr", stream, nullptr,
                                         candidate_count);
                    } else {
                        g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                        g_count.pipe_miss_statics.fetch_add(1, std::memory_order_relaxed);
                        pipe_reason = ZeroAbInlineReason::RecStatics;
                        if (ReportEnabled()) {
                            if (first_statics_candidate != nullptr) {
                                const StaticsMismatchKind kind = DiagnoseSnapshotStaticsMismatch(
                                    first_statics_candidate->snapshot, stream.shadow, stream.known,
                                    Gcn::Regs::NumRegs);
                                if (kind != StaticsMismatchKind::None) {
                                    g_count.statics_mismatch[u32(kind)].fetch_add(
                                        1, std::memory_order_relaxed);
                                }
                            }
                        }
                        ReportDrawReject("pipe_miss", "statics", stream, nullptr, candidate_count);
                    }
                    return reject_fate(pipe_reason);
                }
            }
            {
                const RecordProfScope bine_prof{ctx, RecordProf::SeedApply};
                ctx.last_seeded_pub = nullptr;
                apply_seed(*pub);
            }
        }
        // The per-draw registers are never part of the template seed: a sliced DCB writes them
        // before every draw, and the seed cache keeps them out of its key.
        apply_draw_regs();
        if (!is_indirect && ZeroIndexEnabled() && seeded.num_indices == 0 && ctx.build.open &&
            ctx.build.span.draws != 0) {
            RecordedSpan& span = ctx.build.span;
            span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
            span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
            return true;
        }
        if ((indexed && (seeded.index_base_address.Address<u64>() == 0 ||
                         seeded.num_indices == 0)) ||
            (!is_indirect && !indexed && seeded.num_indices == 0)) {
            g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("index", "slice", stream, pub, 0);
            return reject_fate(ZeroAbInlineReason::RecIndex);
        }
        if (!seed_cache_hit) {
            const RecordProfScope bine_prof{ctx, RecordProf::HashStatic};
            if (HashGamePipelineStaticState(seeded, u32(seeded.primitive_type)) !=
                pub->static_regs_hash) {
                g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss_seed.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("pipe_miss", "seed_hash", stream, pub, 0);
                return reject_fate(ZeroAbInlineReason::RecStatics);
            }
        }
        // A sliced stream's shadow may not carry the color/depth words that made the selected
        // pipeline motion: the seeded register file and the draw's own V#s decide the class. A
        // disagreement falls back rather than record a variant the live pass may not hold.
        {
            const auto motion_class_of = [&](const Gcn::Regs& regs) {
                if (!PipelineStore::MotionPossibleFromRegs(regs)) {
                    return MotionClass::Plain;
                }
                const ProgramWitness* const witness = FindProgramWitness(vs);
                return witness != nullptr && witness->valid
                           ? ClassifyMotion(*witness, vs_ud, regs.num_instances.NumInstances())
                           : MotionClass::Unknown;
            };
            const MotionClass seeded_class = motion_class_of(seeded);
            // The entry must be exactly the class the seeded registers name: a plain entry
            // cannot stand in for a dynamic draw (the old plain/static boolean let Dynamic pass
            // as Plain, recording a character without its motion attachment).
            const bool motion_match =
                pub->motion_vectors
                    ? (seeded_class == MotionClass::Static ||
                       (MotionDynamicEnabled() && seeded_class == MotionClass::Dynamic))
                    : (seeded_class == MotionClass::Plain);
            if (!motion_match) {
                g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("pipe_miss", "motion_seed", stream, pub);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            effective_motion_class = seeded_class;
        }
        formats = pub->formats;
        effective = &seeded;
    }

    // Register the chosen draw's own T#/S# before its secondary can read the Ready tables: the
    // prep lookup is by value, so a draw whose sharp was never published reads NoIndex (null
    // descriptors). A failed registration falls back to the old path, which registers and draws
    // with its own admission answer; registering the image here is the Step B half D1 never had.
    if (!draw_cache_hit) {
        const RecordProfScope bine_reg{ctx, RecordProf::RegisterRes};
        if (const WitnessCheck registered = RegisterDrawReadyResources(
                *pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, draw_ready_req_seq,
                VerifyMode() ? &verify_draw : nullptr, res_cache,
                DrawCacheEnabled() ? &draw_res_tags : nullptr,
                HostPrepEnabled() ? &host_indices : nullptr);
            registered != WitnessCheck::Match) {
            NoteWitnessMiss(false);
            g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
            g_count.pipe_miss_register.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("pipe_miss", "witness_register", stream, pub);
            return reject_fate(ZeroAbInlineReason::RecWitness);
        }
    }

    // BB_GAME_VK_DIRECT_DEPTH_MASK: the pass instance the span will continue omits an unattached
    // depth/stencil, so the secondary's inheritance must omit it too (VUID 06774/06775). Only
    // the inheritance block changes: `stream.last_formats_hash` keeps the pipeline's key hash so
    // Path B's variant hints still match the published pipeline. The omission is legal only under
    // VK_EXT_dynamic_rendering_unused_attachments (VUIDs 08914/08915); without the extension the
    // inheritance keeps the key's formats.
    const vk::SampleCountFlagBits pre_mask_samples = formats.rasterization_samples;
    if (g_instance != nullptr && g_instance->HasDynamicRenderingUnusedAttachments()) {
        MaskGameVkDepthFormats(*effective, formats);
    }
    if (formats.num_color_attachments == 0 && formats.depth_format == vk::Format::eUndefined &&
        formats.stencil_format == vk::Format::eUndefined &&
        !AllowAllMaskedDepthFormats(pre_mask_samples, formats)) {
        g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
        g_count.pipe_fmt_mismatch.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("pipe_fmt_mismatch", "all_masked", stream, pub);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }

    bool use_pulled_twin =
        HwVfetchTwinEnabled() && pub->hw_vertex_input &&
        pub->gpu_vb_rejected.load(std::memory_order_acquire) &&
        pub->twin_ready.load(std::memory_order_acquire);
    bool use_hw_vi = pub->hw_vertex_input && !use_pulled_twin;
    if (use_pulled_twin) {
        g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
    }

    const bool vbib_fast = VbIbFastEnabled();
    const std::span<const u32> eff_vs_ud = vs_ud;
    HwVertexInputDesc hw_vi;
    hw_vi.count = 0;
    std::array<vk::Buffer, kMaxHwVertexAttributes> hw_vb_buffers;
    std::array<vk::DeviceSize, kMaxHwVertexAttributes> hw_vb_offsets;
    std::array<vk::DeviceSize, kMaxHwVertexAttributes> hw_vb_sizes;
    std::array<VbMergedRange, kMaxHwVertexAttributes> vb_merged_ranges;
    u32 vb_merged_count = 0;
    std::array<bool, kMaxHwVertexAttributes> hw_vb_is_mirror;
    bool draw_has_mirror_vb = false;
    bool draw_has_vb_barrier = false;
    u64 draw_mirror_valid_version = 0;
    u64 vb_source_version = 0;
    if (use_hw_vi) {
        const RecordProfScope bine_prof{ctx, RecordProf::ResolveVb};
        if (!ResolveHwVertexBuffers(ctx.vb_cache, *pub, *effective, env.caps, hw_vi,
                                    hw_vb_buffers, hw_vb_offsets, hw_vb_sizes, vb_source_version,
                                    vbib_fast, eff_vs_ud, vbib_fast ? &vb_merged_ranges : nullptr,
                                    vbib_fast ? &vb_merged_count : nullptr)) {
            if (StaticsMaskEnabled() && pub->twin_ready.load(std::memory_order_acquire)) {
                use_pulled_twin = true;
                use_hw_vi = false;
                g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (StaticsMaskEnabled()) {
                    pub->vfetch_rejected.store(true, std::memory_order_release);
                }
                g_count.spans_rejected_vfetch.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("vfetch", nullptr, stream, pub);
                return reject_fate(ZeroAbInlineReason::RecVfetch);
            }
        } else if (GpuVbIbEnabled() && hw_vi.count > 0) {
            std::memset(hw_vb_is_mirror.data(), 0, hw_vi.count * sizeof(bool));
            bool gpu_vb_hit = false;
            bool gpu_vb_need_twin = false;
            const bool hw_vb_ok = GpuVbHwEnabled();
            const bool table_nonempty = !vbib_fast || (g_gpu_vb_table.Version() & 1ull) != 0;
            if (table_nonempty && vbib_fast && !hw_vb_ok) {
                for (u32 m = 0; m < vb_merged_count; ++m) {
                    const u64 va = vb_merged_ranges[m].begin;
                    const u64 sz = vb_merged_ranges[m].end - vb_merged_ranges[m].begin;
                    if (va != 0 && sz != 0 && IsGpuWrittenVbRange(va, sz)) {
                        gpu_vb_hit = true;
                        gpu_vb_need_twin = true;
                        break;
                    }
                }
            } else if (table_nonempty) {
                for (u32 i = 0; i < hw_vi.count; ++i) {
                    const u64 va = hw_vi.vas[i];
                    const u64 size = hw_vi.sizes[i];
                    if (va == 0 || size == 0 || !IsGpuWrittenVbRange(va, size)) {
                        continue;
                    }
                    gpu_vb_hit = true;
                    if (!hw_vb_ok) {
                        gpu_vb_need_twin = true;
                        break;
                    }
                    vk::Buffer mirror_buf{};
                    vk::DeviceSize mirror_off = 0;
                    u64 valid_version = 0;
                    if (TryResolveMirrorBuffer(va, size, mirror_buf, mirror_off, valid_version)) {
                        if (draw_has_mirror_vb && valid_version != draw_mirror_valid_version) {
                            gpu_vb_need_twin = true;
                            break;
                        }
                        hw_vb_buffers[i] = mirror_buf;
                        hw_vb_offsets[i] = mirror_off;
                        hw_vb_is_mirror[i] = true;
                        draw_has_mirror_vb = true;
                        draw_has_vb_barrier = true;
                        draw_mirror_valid_version = valid_version;
                        continue;
                    }
                    // No valid mirror covers the whole range: if no mirror holds any valid or
                    // GPU-modified data in [va, va + size), the GPU wrote directly to the in-place
                    // buffer already resolved above and a VertexAttributeInput barrier suffices.
                    const u32 block_shift = g_gpu_memory != nullptr ? g_gpu_memory->BlockShift() : 16;
                    const u64 first_block = va >> block_shift;
                    const u64 end_block =
                        ((size > ~u64{0} - va ? ~u64{0} : va + size - 1) >> block_shift) + 1;
                    if (g_gpu_memory != nullptr && g_buffer_cache != nullptr &&
                        !g_gpu_memory->AnyValid(first_block, end_block) &&
                        !g_buffer_cache->HasMirrorGpuModifiedInRange(va, size)) {
                        draw_has_vb_barrier = true;
                        continue;
                    }
                    gpu_vb_need_twin = true;
                    break;
                }
            }
            if (gpu_vb_need_twin) {
                draw_has_mirror_vb = false;
                draw_has_vb_barrier = false;
                if (pub->twin_ready.load(std::memory_order_acquire)) {
                    use_pulled_twin = true;
                    use_hw_vi = false;
                    g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
                    NoteZeroAbGpuVbTwinDraw();
                } else {
                    pub->vfetch_rejected.store(true, std::memory_order_release);
                    g_count.spans_rejected_vfetch.fetch_add(1, std::memory_order_relaxed);
                    ReportDrawReject("vfetch_gpu_vb", nullptr, stream, pub);
                    return reject_fate(ZeroAbInlineReason::RecVfetch);
                }
            } else if (gpu_vb_hit && draw_has_vb_barrier && ReportEnabled()) {
                NoteZeroAbGpuVbHwDraw();
            }
        }
    }

    const u64 draw_vs_hash =
        (pub->pipeline != nullptr)
            ? pub->pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash
            : 0u;
    std::array<float, 2> effective_scale{};
    u32 effective_scene_size = 0;
    EffectivePassScale(ctx, *effective, env, draw_vs_hash, effective_scale, effective_scene_size);

    // A span is one pass instance: everything the executor re-checks must still name it. The
    // invalidation epoch is deliberately absent: a bump only stales the rows, and
    // PreDispatchReadyChunks re-dispatches them with the live epoch. The source version is
    // checked per span by the executor, and only for an indexed/HW-VB span (its binding is
    // resolved now); a bump that touches no in-place block must not split every span of the frame.
    u32 slot = 0;
    {
        const RecordProfScope bine_span{ctx, RecordProf::SpanBegin};
        if (ctx.build.open) {
            const RecordedSpan& span = ctx.build.span;
            const u64 live_source_version =
                g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0;
            const bool color_formats_match =
                formats.num_color_attachments == span.formats.num_color_attachments &&
                formats.color_formats == span.formats.color_formats &&
                formats.color_samples == span.formats.color_samples;
            const bool color_unused_ok =
                formats.num_color_attachments == 0 && span.formats.num_color_attachments > 0 &&
                ((g_caps.color_write_mask && TmaskInPassEnabled() &&
                  effective->color_target_mask.raw == 0) ||
                 (SmaskInPassEnabled() && effective->color_shader_mask.raw == 0));
            const bool depth_formats_match =
                formats.depth_format == span.formats.depth_format &&
                formats.stencil_format == span.formats.stencil_format;
            const bool depth_unused_ok =
                formats.depth_format == vk::Format::eUndefined &&
                formats.stencil_format == vk::Format::eUndefined &&
                !effective->depth_control.depth_enable &&
                !effective->depth_control.stencil_enable &&
                !effective->depth_control.depth_bounds_enable &&
                (TmaskInPassEnabled() || SmaskInPassEnabled() || OcclusionBatchEnabled() ||
                 SpanOcclusionEnabled());
            const bool unused_attachments_ok =
                g_instance != nullptr && g_instance->HasDynamicRenderingUnusedAttachments() &&
                (color_formats_match || color_unused_ok) &&
                (depth_formats_match || depth_unused_ok) &&
                formats.rasterization_samples == span.formats.rasterization_samples &&
                formats.mixed_depth_samples == span.formats.mixed_depth_samples &&
                formats.sample_counts.depthStencilAttachmentSamples ==
                    span.formats.sample_counts.depthStencilAttachmentSamples;
            if ((!unused_attachments_ok && span.formats_hash != HashRenderingFormats(formats)) ||
                span.table_epoch != env.table_epoch || span.table_masks != env.table_masks ||
                span.set1 != env.bindless_set || span.set2 != env.ready_set ||
                (ScaleKeyEnabled() &&
                 (span.recorded_target_scale != effective_scale ||
                  span.recorded_cpass.scene_size != effective_scene_size)) ||
                (MotionKeyEnabled() &&
                 span.recorded_cpass.motion_param !=
                     (span.published != nullptr && span.published->motion_vectors
                          ? 0u
                          : env.ui_motion_param)) ||
                (span.has_in_place &&
                 (span.gpu_write_seq != live_source_version ||
                  (use_hw_vi && hw_vi.count > 0 && g_gpu_memory != nullptr &&
                   span.gpu_write_seq != vb_source_version))) ||
                ((span.has_mirror_ib || span.has_mirror_vb) && draw_has_mirror_vb &&
                 span.expected_valid_version != draw_mirror_valid_version)) {
                CloseSpan(ctx, CloseReason::EnvChange);
            }
        }
        if (!ctx.build.open) {
            const u64 neg_sig =
                ComputeSpanNegCacheSig(*pub, HashRenderingFormats(formats), effective_scale,
                                       effective_scene_size, *effective);
            if (ShouldSkipNegCachedSpan(neg_sig)) {
                stream.preamble.Clear();
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            const bool use_preamble =
                (RangeSkipEnabled() ||
                 (SpanOccEdgeFixEnabled() && !stream.preamble.occlusion_events.empty())) &&
                stream.preamble.dwords != 0 && stream.preamble.end_addr == packet_addr;
            const u64 span_start = use_preamble ? stream.preamble.start_addr : packet_addr;
            const u32 preamble_first_word = use_preamble ? stream.preamble.first_word : 0u;
            if (!BeginSpan(ctx, *pub, formats, env, span_start, *effective, effective_scale,
                           effective_scene_size)) {
                stream.preamble.Clear();
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            ctx.build.span.negcache_sig = neg_sig;
            if (use_preamble) {
                ctx.build.span.preamble_regs_delta = std::move(stream.preamble.writes);
                for (const auto& [word, value] : ctx.build.span.preamble_regs_delta) {
                    ctx.build.delta.RecordWrite(word, value);
                }
                if (stream.preamble.has_index_base) {
                    ctx.build.delta.NoteIndexBase(stream.preamble.index_base);
                }
                if (stream.preamble.has_index_type) {
                    ctx.build.delta.NoteIndexType(stream.preamble.index_type);
                }
                if (stream.preamble.has_num_instances) {
                    ctx.build.delta.NoteNumInstances(stream.preamble.num_instances);
                }
                if (stream.preamble.has_target_hint_reg) {
                    ctx.build.delta.NoteTargetHintReg();
                }
                if (stream.preamble.explicit_vgt_dma_base_hi) {
                    ctx.build.delta.pending_explicit_vgt_dma_base_hi = true;
                }
                if (stream.preamble.has_strmout_flush) {
                    ctx.build.delta.NoteStrmoutFlush();
                }
                if (stream.preamble.has_indirect_args) {
                    ctx.build.delta.NoteIndirectArgs(stream.preamble.indirect_args);
                }
                for (const auto& ext : stream.preamble.extents) {
                    ctx.build.delta.NoteExtentHint(ext);
                }
                for (const u64 occ_addr : stream.preamble.occlusion_events) {
                    ctx.build.occ.QueueEvent(occ_addr);
                }
                ctx.build.pending_hash = stream.preamble.hash;
                ctx.build.pending_dwords = stream.preamble.dwords;
                ctx.build.committed_first_word = stream.preamble.first_word;
                stream.preamble.Clear();
            }
            ctx.build.span.expected_first_header =
                use_preamble
                    ? preamble_first_word
                    : ((3u << 30) | (((body_words - 1u) & 0x3FFFu) << 16) | (u32(op) << 8));
        }

        if (!ReserveSlot(ctx, slot)) {
            ReportDrawReject("limit", nullptr, stream, pub);
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }

    IndexSource index{};
    if (indexed) {
        const RecordProfScope bine_prof{ctx, RecordProf::ResolveIndex};
        u32 override_index_count = 0u;
        if (is_indirect) {
            if (stream.ib_declared_indices == 0u) {
                g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
                ReportDrawReject("index", nullptr, stream, pub);
                CloseSpan(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecIndex);
            }
            override_index_count = stream.ib_declared_indices;
        }
        if (!ResolveIndexCached(ctx, *effective, op, index_offset, index, override_index_count)) {
            g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("index", nullptr, stream, pub);
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecIndex);
        }
        RecordedSpan& span = ctx.build.span;
        if (index.is_mirror) {
            if (((span.has_mirror_ib || span.has_mirror_vb) &&
                 span.expected_valid_version != index.valid_version) ||
                (draw_has_mirror_vb && draw_mirror_valid_version != index.valid_version)) {
                CloseSpan(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            span.has_mirror_ib = true;
            span.expected_valid_version = index.valid_version;
            if (ReportEnabled()) {
                NoteZeroAbGpuIbMirrorDraw();
            }
        } else {
            if (!span.has_in_place && g_gpu_memory != nullptr) {
                if (use_hw_vi && hw_vi.count > 0 &&
                    g_gpu_memory->SourceVersion() != vb_source_version) {
                    CloseSpan(ctx, CloseReason::DrawReject);
                    return reject_fate(ZeroAbInlineReason::RecOther);
                }
                span.gpu_write_seq = g_gpu_memory->SourceVersion();
            }
            if (!vbib_fast || index.va != ctx.build.last_noted_ib_va ||
                index.byte_size != ctx.build.last_noted_ib_size) {
                NoteSpanIndexRange(span.in_place_ranges, index.va, index.byte_size,
                                   g_gpu_memory->BlockShift());
                if (GpuVbIbEnabled() || ReportEnabled()) {
                    NoteSpanByteRange(span.exact_ib_ranges, index.va, index.byte_size);
                }
                if (vbib_fast) {
                    ctx.build.last_noted_ib_va = index.va;
                    ctx.build.last_noted_ib_size = index.byte_size;
                }
            }
        }
    }

    vk::Buffer ind_args_buf{};
    vk::DeviceSize ind_args_off = 0;
    vk::Buffer ind_cnt_buf{};
    vk::DeviceSize ind_cnt_off = 0;
    bool draw_has_indirect_mirror = false;
    bool draw_has_indirect_in_place = false;
    bool draw_has_indirect_barrier = false;
    if (is_indirect) {
        if (g_gpu_memory == nullptr || indirect_spec->max_count == 0 ||
            indirect_spec->args_va == 0) {
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        const auto resolve_ind_buf = [&](u64 va, u64 bytes, vk::Buffer& out_buf,
                                         vk::DeviceSize& out_off) -> bool {
            u64 mirror_ver = 0;
            if (TryResolveMirrorBuffer(va, bytes, out_buf, out_off, mirror_ver)) {
                RecordedSpan& sp = ctx.build.span;
                if ((sp.has_mirror_ib || sp.has_mirror_vb || sp.has_mirror_indirect) &&
                    sp.expected_valid_version != mirror_ver) {
                    return false;
                }
                sp.has_mirror_indirect = true;
                sp.expected_valid_version = mirror_ver;
                draw_has_indirect_mirror = true;
                draw_has_indirect_barrier = true;
                return true;
            }
            BbLayer::InPlaceBinding bind{};
            if (!g_gpu_memory->ResolveInPlaceNoPopulate(va, bytes, bind) || !bind.buffer) {
                return false;
            }
            const u32 block_shift = g_gpu_memory->BlockShift();
            const u64 first_blk = va >> block_shift;
            const u64 end_blk = ((va + bytes - 1u) >> block_shift) + 1u;
            if (g_gpu_memory->AnyValid(first_blk, end_blk) ||
                (g_buffer_cache != nullptr &&
                 g_buffer_cache->HasMirrorGpuModifiedInRange(va, bytes))) {
                return false;
            }
            if (g_buffer_cache != nullptr && g_buffer_cache->HasGpuWrittenInRange(va, bytes)) {
                draw_has_indirect_barrier = true;
            }
            RecordedSpan& sp = ctx.build.span;
            if (!sp.has_in_place && !draw_has_indirect_in_place) {
                sp.gpu_write_seq = g_gpu_memory->SourceVersion();
            } else if (sp.gpu_write_seq != g_gpu_memory->SourceVersion()) {
                return false;
            }
            NoteSpanIndexRange(sp.in_place_ranges, va, bytes, block_shift);
            if (GpuVbIbEnabled() || ReportEnabled()) {
                NoteSpanByteRange(sp.exact_ib_ranges, va, bytes);
            }
            out_buf = vk::Buffer(bind.buffer);
            out_off = bind.offset;
            draw_has_indirect_in_place = true;
            return true;
        };
        const u64 args_bytes = u64(indirect_spec->stride) * indirect_spec->max_count;
        if (!resolve_ind_buf(indirect_spec->args_va, args_bytes, ind_args_buf, ind_args_off)) {
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        if (indirect_spec->count_va != 0 &&
            !resolve_ind_buf(indirect_spec->count_va, 4u, ind_cnt_buf, ind_cnt_off)) {
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    (void)draw_has_indirect_mirror;

    if (!BeginSecondary(ctx)) {
        CloseSpan(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    const Pipeline* const draw_pipeline = use_pulled_twin ? pub->twin_pipeline : pub->pipeline;
    const bool host_ord8_fail = !HostPrepV2Enabled() && active_host_indices->ordinal_overflow;
    const bool host_eligible =
        HostPrepEnabled() && (!pub->multistage || HostPrepMultiEnabled()) &&
        g_buffer_cache != nullptr &&
        active_host_indices->CanHostPrep(HostPrepV2Enabled()) && draw_pipeline != nullptr;
    const u64 cur_snapshot = host_eligible ? V2Ready::ResolveSnapshot(*g_buffer_cache) : 0;
    const u64 cur_inv = host_eligible ? V2Ready::InvalidationEpoch() : 0;
    if (HostPrepV2Enabled() && !ShaderV2::ReadyGpuFlatPrepVerify() &&
        ctx.build.slots.NeedsHostPrepSplit(host_eligible, cur_snapshot, cur_inv, env.table_epoch,
                                            env.ready_set)) {
        if (!SplitHostPrepChunk(ctx, slot)) {
            ReportDrawReject("limit", nullptr, stream, pub);
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    u32 row = slot;
    if (pub->multistage && !ReserveMultiRow(slot, row)) {
        CloseSpan(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecMultistageRow);
    }
    vk::CommandBuffer cmd = ctx.build.cmdbuf;
    const vk::PipelineLayout layout = env.ready_layout;

    {
        const RecordProfScope bine_prep{ctx, RecordProf::PrepRow};
        Shader::AbiV2::ReadyGpuPrepInput* input = InputPtr(slot);
        if (input == nullptr) {
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        // BB_GAME_VK_DIRECT_PREP_NO_ZERO: the arena is zeroed once at allocation and only this
        // recorder writes an input record, so the unused fields (flags, aux user data, verify
        // row) are still zero; the classic path re-zeroes the whole 384-byte record per draw.
        const CachedPrepRowTemplate* const active_prep_tpl =
            (PrepRowCacheEnabled() && draw_cache_hit && draw_cache_slot != nullptr &&
             draw_cache_slot->prep_template.valid)
                ? &draw_cache_slot->prep_template
                : nullptr;
        if (active_prep_tpl != nullptr) {
            active_prep_tpl->WritePrepInput(*input, use_pulled_twin, row, env.table_epoch,
                                            env.table_masks, env.page_shift,
                                            !PrepNoZeroEnabled(), vs_ud, ps_ud, hs_ud, ds_ud,
                                            gs_ud);
        } else {
            FillReadyPrepInputFromRegs(
                *effective, use_pulled_twin ? pub->twin_plan_id : pub->plan_id, row,
                env.table_epoch, env.table_masks, env.page_shift, !PrepNoZeroEnabled(), *input);
        }

        if (HostPrepEnabled()) {
            const bool verify_prep = ShaderV2::ReadyGpuFlatPrepVerify();
            const bool nested_srt = ShaderV2::ReadyNestedSrtWanted();
            const bool draw_cache_opt = DrawCacheOptEnabled();
            const auto finish_host_row = [&](auto& dst, u64 verify_base_bda, u32 verify_index,
                                             u32 row_bytes) {
                if (draw_cache_opt) {
                    const std::size_t n_vs = std::min(vs_ud.size(), dst.vs_ud.size());
                    std::copy_n(vs_ud.begin(), n_vs, dst.vs_ud.begin());
                    if (n_vs < dst.vs_ud.size()) {
                        std::fill(dst.vs_ud.begin() + n_vs, dst.vs_ud.end(), 0u);
                    }
                    const std::size_t n_ps = std::min(ps_ud.size(), dst.ps_ud.size());
                    std::copy_n(ps_ud.begin(), n_ps, dst.ps_ud.begin());
                    if (n_ps < dst.ps_ud.size()) {
                        std::fill(dst.ps_ud.begin() + n_ps, dst.ps_ud.end(), 0u);
                    }
                    dst.motion_param = 0;
                } else {
                    std::copy_n(vs_ud.begin(), std::min(vs_ud.size(), dst.vs_ud.size()),
                                dst.vs_ud.begin());
                    std::copy_n(ps_ud.begin(), std::min(ps_ud.size(), dst.ps_ud.size()),
                                dst.ps_ud.begin());
                }
                if (active_prep_tpl != nullptr) {
                    active_prep_tpl->CopyPackedIndicesTo(dst.image_index, dst.sampler_index);
                } else {
                    for (u32 i = 0; i < dst.image_index.size(); ++i) {
                        dst.image_index[i] = u32(active_host_indices->images[i * 2]) |
                                             (u32(active_host_indices->images[i * 2 + 1]) << 16);
                        dst.sampler_index[i] = u32(active_host_indices->samplers[i * 2]) |
                                               (u32(active_host_indices->samplers[i * 2 + 1]) << 16);
                    }
                }
                if (verify_prep) {
                    const u64 ref_bda = verify_base_bda + u64(verify_index) * row_bytes;
                    input->flags |= Shader::AbiV2::ReadyGpuPrepInputVerify;
                    input->verify_row_bda_lo = u32(ref_bda);
                    input->verify_row_bda_hi = u32(ref_bda >> 32);
                } else if (ctx.build.slots.used == 0) {
                    ctx.build.slots.host_ok = true;
                    ctx.build.slots.host_resolve_snapshot = cur_snapshot;
                    ctx.build.slots.host_inv_epoch = cur_inv;
                    ctx.build.slots.host_table_epoch = env.table_epoch;
                    ctx.build.slots.host_ready_set = env.ready_set;
                } else if (ctx.build.slots.host_resolve_snapshot != cur_snapshot ||
                           ctx.build.slots.host_inv_epoch != cur_inv ||
                           ctx.build.slots.host_table_epoch != env.table_epoch ||
                           ctx.build.slots.host_ready_set != env.ready_set) {
                    ctx.build.slots.host_ok = false;
                    g_count.hp_fail_snap.fetch_add(1, std::memory_order_relaxed);
                }
            };
            bool filled = false;
            if (pub->multistage) {
                ctx.prep_row_template.valid = false;
                Shader::AbiV2::ReadyGpuMultiDrawRow* const dst_multi =
                    verify_prep ? MultiVerifyRowPtr(row) : MultiRowPtr(row);
                if (host_eligible && dst_multi != nullptr) {
                    const bool typed_hw = ShaderV2::ReadyTypedHwWanted();
                    const u32 multi_row_bytes =
                        Shader::AbiV2::ReadyGpuRowBytes(true, nested_srt);
                    std::span<Shader::AbiV2::ReadyFlatPullAttr> pull;
                    if (typed_hw) {
                        pull = dst_multi->pull;
                    }
                    Shader::AbiV2::ReadyFlatExtArgs* ext =
                        nested_srt ? reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(
                                         reinterpret_cast<u8*>(dst_multi) +
                                         Shader::AbiV2::ReadyGpuRowExtOffset(true))
                                   : nullptr;
                    if (draw_cache_opt) {
                        if (typed_hw || verify_prep) {
                            dst_multi->pull.fill({});
                        }
                        if (ext != nullptr) {
                            std::memset(ext, 0, sizeof(*ext));
                        }
                    } else {
                        std::memset(dst_multi, 0, multi_row_bytes);
                    }
                    V2Ready::AuxIndexBlock aux_index{};
                    if (active_prep_tpl != nullptr) {
                        for (u32 a = 0; a < Shader::AbiV2::ReadyAuxStageCount; ++a) {
                            aux_index.aux[a].image = active_prep_tpl->packed_aux_image_index[a];
                            aux_index.aux[a].sampler = active_prep_tpl->packed_aux_sampler_index[a];
                        }
                    } else {
                        for (u32 a = 0; a < Shader::AbiV2::ReadyAuxStageCount; ++a) {
                            for (u32 i = 0; i < 4; ++i) {
                                aux_index.aux[a].image[i] =
                                    u32(active_host_indices->aux_images[a][i * 2]) |
                                    (u32(active_host_indices->aux_images[a][i * 2 + 1]) << 16);
                                aux_index.aux[a].sampler[i] =
                                    u32(active_host_indices->aux_samplers[a][i * 2]) |
                                    (u32(active_host_indices->aux_samplers[a][i * 2 + 1]) << 16);
                            }
                        }
                    }
                    (void)V2Ready::BuildMultiStageFlatRow(
                        *g_buffer_cache, *draw_pipeline, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud,
                        aux_index, dst_multi->flat, pull, false, ext);
                    finish_host_row(*dst_multi, MultiVerifyRowsBaseBda(), row, multi_row_bytes);
                    filled = true;
                }
            } else {
                Shader::AbiV2::ReadyGpuDrawRow* const dst_row =
                    verify_prep ? VerifyRowPtr(slot) : RowPtr(slot);
                if (host_eligible && dst_row != nullptr) {
                    const bool typed_hw = ShaderV2::ReadyTypedHwWanted();
                    const u32 row_bytes = Shader::AbiV2::ReadyGpuRowBytes(false, nested_srt);
                    std::span<Shader::AbiV2::ReadyFlatPullAttr> pull;
                    if (typed_hw) {
                        pull = dst_row->pull;
                    }
                    Shader::AbiV2::ReadyFlatExtArgs* ext =
                        nested_srt ? reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(
                                         reinterpret_cast<u8*>(dst_row) +
                                         Shader::AbiV2::ReadyGpuRowExtOffset(false))
                                   : nullptr;
                    const bool tpl_ext_on = TemplateExtEnabled();
                    const u64 cur_cpu_epoch =
                        BbMem::cpu_change_epoch.load(std::memory_order_acquire);
                    const u64 cur_gpu_ver =
                        g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0ull;
                    const auto masked_ud_eq = [](std::span<const u32> live,
                                                 const std::array<u32, 16>& ref,
                                                 u16 mask) noexcept -> bool {
                        u32 m = mask;
                        while (m != 0u) {
                            const u32 s = u32(std::countr_zero(m));
                            m &= m - 1u;
                            const u32 lv = s < live.size() ? live[s] : 0u;
                            if (lv != ref[s]) {
                                return false;
                            }
                        }
                        return true;
                    };
                    const auto compute_used_ud_masks = [](const Pipeline& pipe, bool want_pull,
                                                          u16& out_vs, u16& out_ps) noexcept {
                        auto stage_mask = [&](u32 stage) noexcept -> u16 {
                            u16 m = 0;
                            u32 roots = u32(pipe.ReadyRootMask(stage)) & 0xFFFFu;
                            while (roots != 0u) {
                                const u32 r = u32(std::countr_zero(roots));
                                roots &= roots - 1u;
                                m |= (r < 15u) ? u16(3u << r) : u16(1u << 15);
                            }
                            for (const auto& ns : pipe.ReadyNestedSrts(stage)) {
                                if (ns.bytes != 0 && ns.root < 15u) {
                                    m |= u16(3u << ns.root);
                                }
                            }
                            for (const auto& desc : pipe.V2Descriptors(stage)) {
                                if (desc.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                                    continue;
                                }
                                const u32 dwords = std::min<u32>(desc.dwords, 8u);
                                for (u32 i = 0; i < dwords; ++i) {
                                    const u32 src = desc.source[i];
                                    if ((desc.table_mask & (1u << i)) != 0u) {
                                        if (src < 15u) {
                                            m |= u16(3u << src);
                                        }
                                    } else if (src < 16u) {
                                        m |= u16(1u << src);
                                    }
                                }
                            }
                            return m;
                        };
                        out_vs = stage_mask(u32(Shader::SwStage::Vertex));
                        out_ps = stage_mask(u32(Shader::SwStage::Fragment));
                        if (want_pull && !pipe.IsCompute() && pipe.VertexPulled()) {
                            const auto& fetch =
                                static_cast<const GraphicsPipeline&>(pipe).GetFetchShader();
                            if (fetch.has_value()) {
                                const std::size_t n = std::min<std::size_t>(
                                    fetch->attributes.size(),
                                    Shader::AbiV2::ReadyFlatPullAttrCount);
                                for (std::size_t i = 0; i < n; ++i) {
                                    const u32 b = fetch->attributes[i].sgpr_base;
                                    if (b >= 15u) {
                                        break;
                                    }
                                    out_vs |= u16(3u << b);
                                }
                            }
                        }
                    };
                    auto& tpl = ctx.prep_row_template;
                    const bool can_reuse_template =
                        PrepTemplateEnabled() && !verify_prep && tpl.valid &&
                        tpl.pipeline == draw_pipeline && tpl.stream_serial == stream.serial &&
                        (tpl_ext_on
                             ? (tpl.has_typed_hw == typed_hw &&
                                tpl.has_ext == (ext != nullptr) &&
                                tpl.resolve_snapshot == cur_snapshot &&
                                tpl.inv_epoch == cur_inv &&
                                tpl.table_epoch == env.table_epoch &&
                                tpl.cpu_change_epoch == cur_cpu_epoch &&
                                tpl.gpu_written_ver == cur_gpu_ver &&
                                (stream.dirty_flags &
                                 (DirtyFlags::kPrograms | DirtyFlags::kAuxUd)) == 0u &&
                                masked_ud_eq(vs_ud, tpl.vs_ud, tpl.used_vs_mask) &&
                                masked_ud_eq(ps_ud, tpl.ps_ud, tpl.used_ps_mask))
                             : (!typed_hw && ext == nullptr &&
                                (stream.dirty_flags &
                                 (DirtyFlags::kPrograms | DirtyFlags::kAuxUd)) == 0u &&
                                stream.dirty_vs_ud_slots == 0u &&
                                stream.dirty_ps_ud_slots == 0u));
                    if (can_reuse_template) {
                        if (!draw_cache_opt) {
                            std::memset(dst_row, 0, row_bytes);
                        }
                        std::memcpy(&dst_row->flat, &tpl.row.flat, sizeof(dst_row->flat));
                        if (tpl_ext_on) {
                            if (typed_hw) {
                                dst_row->pull = tpl.row.pull;
                            }
                            if (ext != nullptr) {
                                std::memcpy(ext, &tpl.ext, sizeof(*ext));
                            }
                        }
                    } else {
                        if (draw_cache_opt) {
                            if (typed_hw || verify_prep) {
                                dst_row->pull.fill({});
                            }
                            if (ext != nullptr) {
                                std::memset(ext, 0, sizeof(*ext));
                            }
                        } else {
                            std::memset(dst_row, 0, row_bytes);
                        }
                        (void)V2Ready::BuildFlatRow(*g_buffer_cache, *draw_pipeline, vs_ud, ps_ud,
                                                    dst_row->flat, pull, false, ext);
                        if (PrepTemplateEnabled() && !verify_prep &&
                            (tpl_ext_on || (!typed_hw && ext == nullptr))) {
                            std::memcpy(&tpl.row.flat, &dst_row->flat, sizeof(dst_row->flat));
                            if (tpl_ext_on) {
                                if (typed_hw) {
                                    tpl.row.pull = dst_row->pull;
                                }
                                if (ext != nullptr) {
                                    std::memcpy(&tpl.ext, ext, sizeof(*ext));
                                }
                                if (tpl.pipeline != draw_pipeline ||
                                    tpl.has_typed_hw != typed_hw) {
                                    compute_used_ud_masks(*draw_pipeline, typed_hw,
                                                          tpl.used_vs_mask, tpl.used_ps_mask);
                                }
                                tpl.has_typed_hw = typed_hw;
                                tpl.has_ext = (ext != nullptr);
                                tpl.resolve_snapshot = cur_snapshot;
                                tpl.inv_epoch = cur_inv;
                                tpl.table_epoch = env.table_epoch;
                                tpl.cpu_change_epoch = cur_cpu_epoch;
                                tpl.gpu_written_ver = cur_gpu_ver;
                                tpl.vs_ud.fill(0u);
                                tpl.ps_ud.fill(0u);
                                std::copy_n(vs_ud.begin(), std::min(vs_ud.size(), tpl.vs_ud.size()),
                                            tpl.vs_ud.begin());
                                std::copy_n(ps_ud.begin(), std::min(ps_ud.size(), tpl.ps_ud.size()),
                                            tpl.ps_ud.begin());
                            }
                            tpl.pipeline = draw_pipeline;
                            tpl.stream_serial = stream.serial;
                            tpl.valid = true;
                        } else {
                            tpl.valid = false;
                        }
                    }
                    finish_host_row(*dst_row, VerifyRowsBaseBda(), slot, row_bytes);
                    filled = true;
                } else {
                    ctx.prep_row_template.valid = false;
                }
            }
            if (!filled) {
                ctx.prep_row_template.valid = false;
                if (pub->multistage && !HostPrepMultiEnabled()) {
                    g_count.hp_fail_multi.fetch_add(1, std::memory_order_relaxed);
                } else if (active_host_indices->has_storage_image) {
                    g_count.hp_fail_storage.fetch_add(1, std::memory_order_relaxed);
                } else if (active_host_indices->has_pending) {
                    g_count.hp_fail_pending.fetch_add(1, std::memory_order_relaxed);
                } else if (host_ord8_fail) {
                    g_count.hp_fail_ord8.fetch_add(1, std::memory_order_relaxed);
                } else if (pub->multistage) {
                    g_count.hp_fail_multi.fetch_add(1, std::memory_order_relaxed);
                }
                if (verify_prep) {
                    input->flags &= ~Shader::AbiV2::ReadyGpuPrepInputVerify;
                }
                ctx.build.slots.host_ok = false;
            }
        }

        // BB_V2_READY_WRITE_WAIT: the span runs in a later submission than this recording, so its
        // draws are logged when the GPU thread flushes it (with the tick that carries it). Keep the
        // pipeline and the exact user data the row carries: the read ranges are resolved from them.
        if (Vulkan::V2ReadyReads::RangesWanted() && draw_pipeline != nullptr) {
            RecordedSpan& span = ctx.build.span;
            ReadyDrawReads reads;
            reads.pipeline = draw_pipeline;
            std::copy_n(input->vs_ud.begin(), reads.vs_ud.size(), reads.vs_ud.begin());
            std::copy_n(input->ps_ud.begin(), reads.ps_ud.size(), reads.ps_ud.begin());
            const u32 read_idx = u32(span.ready_reads.size());
            span.ready_reads.push_back(reads);
            if (V2ReadyCeRing::Enabled()) {
                for (const Shader::Info* stage : draw_pipeline->GetStages()) {
                    if (stage == nullptr) {
                        continue;
                    }
                    const u32 st = u32(stage->sw_stage);
                    const u16 mask = draw_pipeline->ReadyConstOnlyRootMask(st);
                    std::span<const u32> ud;
                    switch (stage->sw_stage) {
                    case Shader::SwStage::Vertex: ud = input->vs_ud; break;
                    case Shader::SwStage::Fragment: ud = input->ps_ud; break;
                    case Shader::SwStage::TessellationControl:
                        ud = input->aux_ud[Shader::AbiV2::ReadyAuxSlotHull];
                        break;
                    case Shader::SwStage::TessellationEval:
                        ud = input->aux_ud[Shader::AbiV2::ReadyAuxSlotDomain];
                        break;
                    case Shader::SwStage::Geometry:
                        ud = input->aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry];
                        break;
                    default: break;
                    }
                    if (mask != 0 && !ud.empty() &&
                        V2Ready::StageTouchesCe(mask, ud, draw_pipeline->ReadyRootBytes(st))) {
                        span.ce_draws.push_back({slot, read_idx});
                        V2ReadyCeRing::NoteRecorderCeDraw();
                        break;
                    }
                }
            }
        }
    }

    const RecordProfScope bine_vk_prof{ctx, RecordProf::VkRecord};
    const vk::Pipeline handle =
        use_pulled_twin
            ? (pub->twin_pipeline != nullptr ? pub->twin_pipeline->Handle() : pub->twin_handle)
            : (pub->pipeline != nullptr ? pub->pipeline->Handle() : pub->handle);
    if (!handle) {
        return false;
    }
    Shader::AbiV2::ReadyCompactPassPush cur_cpass = ctx.build.last_cpass;
    FillPassTransform(*effective, effective_scale.data(), cur_cpass);
    cur_cpass.motion_param = pub->motion_vectors ? 0u : env.ui_motion_param;
    const u64 draw_rows = pub->multistage ? MultiRowsBaseBda() : RowsBaseBda();
    cur_cpass.rows_base_bda_lo = u32(draw_rows);
    cur_cpass.rows_base_bda_hi = u32(draw_rows >> 32);
    const u64 dynamic_hash = seed_cache_hit ? seed_dynamic_hash : [&] {
        const RecordProfScope bine_prof{ctx, RecordProf::HashDynamic};
        return HashDynamicBaseState(*effective);
    }();
    if (!is_indirect && DrawCacheEnabled()) {
        if (!self_contained && !seed_cache_hit) {
            ctx.last_seeded_pub = pub;
            ctx.last_seeded_serial = stream.serial;
            ctx.last_seeded_static_version = stream.static_regs_version;
            ctx.last_seeded_dynamic_version = stream.dynamic_version;
            ctx.last_dynamic_hash = dynamic_hash;
            if (draw_cache_hit && draw_cache_slot != nullptr) {
                draw_cache_slot->dynamic_hash = dynamic_hash;
                draw_cache_slot->dynamic_version = stream.dynamic_version;
                draw_cache_slot->dynamic_serial = stream.serial;
            }
        }
        if (!draw_cache_hit && !GateFilterEnabled()) {
            const ProgramWitness* const vs_w = FindProgramWitness(pub->vs_pgm_addr);
            const ProgramWitness* const ps_w = FindProgramWitness(pub->ps_pgm_addr);
            const ProgramWitness* const hs_w = FindProgramWitness(pub->hs_pgm_addr);
            const ProgramWitness* const ds_w = FindProgramWitness(pub->ds_pgm_addr);
            const ProgramWitness* const gs_w = FindProgramWitness(pub->gs_pgm_addr);
            const FetchWitness* const fetch_w =
                fetch_addr != 0 ? FindFetchWitness(fetch_addr) : nullptr;
            const u64 store_dir_gen =
                seed_generation != 0 ? seed_generation : DirectoryGeneration();
            ctx.draw_cache->witness_memo.Store(vs, ps, hs, ds, gs, fetch_addr, store_dir_gen,
                                               vs_w, ps_w, hs_w, ds_w, gs_w, fetch_w);
            const bool host_cache_ok =
                !HostPrepEnabled() ||
                (DrawCacheOptEnabled() ? active_host_indices->CanCacheInDrawCache()
                                       : (active_host_indices->has_storage_image ||
                                          active_host_indices->CanHostPrep(HostPrepV2Enabled())));
            if (!draw_res_tags.overflow && host_cache_ok) {
                u64 mat_hash = draw_cache_key.material_hash;
                if (draw_cache_key_ready ||
                    ComputeMaterialDescriptorHash(fetch_w, vs_w, ps_w, hs_w, ds_w, gs_w, vs_ud,
                                                  ps_ud, hs_ud, ds_ud, gs_ud, mat_hash)) {
                    if (!draw_cache_key_ready) {
                        draw_cache_key.vs = vs;
                        draw_cache_key.ps = ps;
                        draw_cache_key.hs = hs;
                        draw_cache_key.ds = ds;
                        draw_cache_key.gs = gs;
                        draw_cache_key.fetch_addr = fetch_addr;
                        draw_cache_key.material_hash = mat_hash;
                        draw_cache_key.motion_class = u8(motion_class);
                        draw_cache_key.motion_draw = motion_draw;
                        draw_cache_key.instanced = stream.shadow.num_instances.NumInstances() > 1;
                        draw_cache_key.self_contained = self_contained;
                        draw_cache_key.scene_mip_bias_active = env.scene_mip_bias_active;
                        draw_cache_set = DrawCache::SetIndex(draw_cache_key, ctx.draw_cache->num_sets);
                    }
                    auto set = ctx.draw_cache->SetAt(draw_cache_set);
                    const u32 num_ways = ctx.draw_cache->num_ways;
                    if (draw_cache_slot == nullptr) {
                        for (u32 w = 0; w < num_ways; ++w) {
                            if (!set[w].valid || set[w].lru == 0) {
                                draw_cache_slot = &set[w];
                                break;
                            }
                        }
                        if (draw_cache_slot == nullptr) {
                            draw_cache_slot = &set[0];
                        }
                    }
                    DrawCache::Entry& e = *draw_cache_slot;
                    const u8 old_lru = e.valid ? e.lru : 0;
                    e.key = draw_cache_key;
                    e.effective_motion_class = u8(effective_motion_class);
                    e.stream_serial = stream.serial;
                    e.static_regs_version = stream.static_regs_version;
                    e.directory_generation = store_dir_gen;
                    e.res_epoch = CaptureResEpoch();
                    e.res_tags = draw_res_tags;
                    if (HostPrepEnabled()) {
                        e.host_indices = host_indices;
                    }
                    if (PrepRowCacheEnabled()) {
                        e.prep_template.Build(pub->plan_id, pub->twin_plan_id, pub->multistage,
                                              host_indices.images, host_indices.samplers,
                                              host_indices.aux_images, host_indices.aux_samplers);
                    } else {
                        e.prep_template.valid = false;
                    }
                    e.pub = pub;
                    e.formats = pub->formats;
                    e.draw_ready_req_seq = draw_ready_req_seq;
                    e.verify_images = verify_draw.images;
                    e.verify_samplers = verify_draw.samplers;
                    e.verify_res_key_hash = verify_draw.res_key_hash;
                    e.dynamic_hash = dynamic_hash;
                    e.dynamic_version = stream.dynamic_version;
                    e.dynamic_serial = stream.serial;
                    for (u32 w = 0; w < num_ways; ++w) {
                        if (&set[w] != &e && set[w].lru > old_lru) {
                            --set[w].lru;
                        }
                    }
                    e.ud_masks = ComputeUdDependencyMasks(
                        fetch_w, vs_w, ps_w, hs_w, ds_w, gs_w, pub->fetch_sgpr_base,
                        motion_possible);
                    ++e.entry_generation;
                    e.lru = u8(num_ways - 1);
                    e.valid = true;
                    token_fetch_w = fetch_w;
                    token_vs_w = vs_w;
                    token_ps_w = ps_w;
                    token_mat_hash = draw_cache_key.material_hash;
                }
            }
        }
    }
    const bool emit_empty_vi = !use_hw_vi || hw_vi.count == 0;
    const u64 vi_hash = (use_hw_vi && hw_vi.count > 0) ? HashHwVertexInput(hw_vi) : 0;
    const u32 instances = effective->num_instances.NumInstances();
    u32 first_vertex = effective->index_offset;
    u32 first_instance = 0;
    {
        const s32 base_vertex_sgpr = pub->fetch_vertex_offset_sgpr;
        const s32 base_instance_sgpr = pub->fetch_instance_offset_sgpr;
        if (first_vertex == 0 && base_vertex_sgpr >= 0 &&
            base_vertex_sgpr < s32(eff_vs_ud.size())) {
            first_vertex = eff_vs_ud[base_vertex_sgpr];
            if (first_vertex != 0) {
                BB_GVK_INC(ctx, draw_base_vertex);
            }
        }
        if (base_instance_sgpr >= 0 && base_instance_sgpr < s32(eff_vs_ud.size())) {
            first_instance = eff_vs_ud[base_instance_sgpr];
            if (first_instance != 0) {
                BB_GVK_INC(ctx, draw_base_instance);
            }
        }
    }
    const u32 count = effective->num_indices;
    if (MotionDynamicEnabled() && effective_motion_class == MotionClass::Dynamic &&
        pub->pipeline != nullptr) {
        DynamicMotionDraw dyn{};
        dyn.slot = slot;
        dyn.pipeline = pub->pipeline;
        dyn.index_addr = indexed ? index.va : 0;
        dyn.count = count;
        dyn.instances = instances;
        dyn.first_vertex = s32(first_vertex);
        dyn.first_instance = first_instance;
        dyn.index_size =
            indexed ? (index.type == vk::IndexType::eUint16 ? u8(2) : u8(4)) : u8(0);
        dyn.primitive_restart = effective->enable_primitive_restart != 0;
        std::copy_n(eff_vs_ud.begin(), std::min<std::size_t>(eff_vs_ud.size(), dyn.vs_ud.size()),
                    dyn.vs_ud.begin());
        ctx.build.span.dynamic_motion.push_back(dyn);
    }
    std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> live_write_masks =
        pub->write_masks;
    if (env.caps.color_write_mask && TmaskInPassActive() && pub->pipeline != nullptr) {
        const auto raw_masks = ComputeDynamicColorWriteMasks(
            *effective, pub->pipeline->GetGraphicsKey().mrt_mask, pub->motion_vectors != 0, true);
        for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
            live_write_masks[cb] = vk::ColorComponentFlags{raw_masks[cb]};
        }
    }
    if (SpanOcclusionActive()) {
        const vk::QueryPool qpool = SpanOcclusionQueryPool();
        const vk::QueryControlFlags qflags =
            env.caps.occlusion_query_precise ? vk::QueryControlFlagBits::ePrecise
                                             : vk::QueryControlFlags{};
        const bool occ_ok = ctx.build.occ.PrepareBeforeDraw(
            ctx.build.span.draws,
            [&](u32& new_slot) {
                if (!ReserveSpanOcclusionSlot(new_slot)) {
                    return false;
                }
                ctx.build.occ_allocated_slots.push_back(new_slot);
                return true;
            },
            [&](const SpanOcclusionEventRecord& rec) {
                ctx.build.occ_recorded_events.push_back(rec);
            },
            [&](u32 begin_slot) { cmd.beginQuery(qpool, begin_slot, qflags); },
            [&](u32 end_slot) { cmd.endQuery(qpool, end_slot); });
        if (!occ_ok) {
            CloseSpan(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    {
        const RecordProfScope bine_vk_calls{ctx, RecordProf::VkCalls};
        if (ctx.build.last_pipeline != handle) {
            cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
            ctx.build.last_pipeline = handle;
        }
        if (std::memcmp(&cur_cpass, &ctx.build.last_cpass, sizeof(cur_cpass)) != 0) {
            cmd.pushConstants(layout, AllGraphicsStageBits, 0, sizeof(cur_cpass), &cur_cpass);
            ctx.build.last_cpass = cur_cpass;
        }
        if (DynDiffEnabled()) {
            if (!ctx.build.dyn_state.valid || ctx.build.last_dynamic_hash != dynamic_hash) {
                EmitDynamicStateDiff(cmd, *effective, effective_scale.data(), env.caps,
                                     live_write_masks.data(), emit_empty_vi, ctx.build.dyn_state);
                ctx.build.last_dynamic_hash = dynamic_hash;
            } else {
                if (env.caps.color_write_mask &&
                    (!ctx.build.dyn_state.has_write_masks ||
                     std::memcmp(ctx.build.dyn_state.write_masks.data(), live_write_masks.data(),
                                 sizeof(ctx.build.dyn_state.write_masks)) != 0)) {
                    cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, live_write_masks.data());
                    ctx.build.dyn_state.write_masks = live_write_masks;
                    ctx.build.dyn_state.has_write_masks = true;
                }
                if (emit_empty_vi && env.caps.dynamic_vertex_input &&
                    ctx.build.dyn_state.vertex_input_mode !=
                        EmittedDynamicState::VertexInputMode::Empty) {
                    cmd.setVertexInputEXT({}, {});
                    ctx.build.dyn_state.vertex_input_mode =
                        EmittedDynamicState::VertexInputMode::Empty;
                }
            }
        } else if (ctx.build.last_dynamic_hash != dynamic_hash) {
            EmitDynamicState(cmd, *effective, effective_scale.data(), env.caps,
                             live_write_masks.data(), emit_empty_vi);
            ctx.build.last_dynamic_hash = dynamic_hash;
            ctx.build.last_write_masks = live_write_masks;
            ctx.build.has_last_write_masks = true;
            if (emit_empty_vi) {
                ctx.build.has_last_vertex_input = false;
            }
        } else {
            if (env.caps.color_write_mask &&
                (!ctx.build.has_last_write_masks ||
                 std::memcmp(ctx.build.last_write_masks.data(), live_write_masks.data(),
                             sizeof(ctx.build.last_write_masks)) != 0)) {
                cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, live_write_masks.data());
                ctx.build.last_write_masks = live_write_masks;
                ctx.build.has_last_write_masks = true;
            }
            if (emit_empty_vi && ctx.build.has_last_vertex_input && env.caps.dynamic_vertex_input) {
                cmd.setVertexInputEXT({}, {});
                ctx.build.has_last_vertex_input = false;
            }
        }
        if (use_hw_vi && hw_vi.count > 0) {
            const bool need_hw_vi =
                DynDiffEnabled()
                    ? (ctx.build.dyn_state.vertex_input_mode !=
                           EmittedDynamicState::VertexInputMode::Hw ||
                       ctx.build.last_vertex_input_hash != vi_hash)
                    : (!ctx.build.has_last_vertex_input ||
                       ctx.build.last_vertex_input_hash != vi_hash);
            if (need_hw_vi) {
                cmd.setVertexInputEXT(hw_vi.count, hw_vi.bindings.data(), hw_vi.count,
                                      hw_vi.attrs.data());
                ctx.build.last_vertex_input_hash = vi_hash;
                if (DynDiffEnabled()) {
                    ctx.build.dyn_state.vertex_input_mode =
                        EmittedDynamicState::VertexInputMode::Hw;
                } else {
                    ctx.build.has_last_vertex_input = true;
                }
            }
            bool vb_same = ctx.build.last_vb_count == hw_vi.count;
            if (vb_same) {
                for (u32 i = 0; i < hw_vi.count; ++i) {
                    if (ctx.build.last_vb_buffers[i] != hw_vb_buffers[i] ||
                        ctx.build.last_vb_offsets[i] != hw_vb_offsets[i] ||
                        ctx.build.last_vb_sizes[i] != hw_vb_sizes[i]) {
                        vb_same = false;
                        break;
                    }
                }
            }
            if (!vb_same) {
                cmd.bindVertexBuffers2(0, hw_vi.count, hw_vb_buffers.data(), hw_vb_offsets.data(),
                                       hw_vb_sizes.data(), nullptr);
                std::copy_n(hw_vb_buffers.data(), hw_vi.count, ctx.build.last_vb_buffers.data());
                std::copy_n(hw_vb_offsets.data(), hw_vi.count, ctx.build.last_vb_offsets.data());
                std::copy_n(hw_vb_sizes.data(), hw_vi.count, ctx.build.last_vb_sizes.data());
                ctx.build.last_vb_count = hw_vi.count;
            }
        }
        cmd.pushConstants(layout, AllGraphicsStageBits, Shader::AbiV2::ReadyCompactDrawIdOffset,
                          sizeof(u32), &row);
        if (indexed) {
            if (!PrepReuseEnabled() || !ctx.build.has_last_index ||
                ctx.build.last_index_buffer != index.buffer ||
                ctx.build.last_index_offset != index.offset ||
                ctx.build.last_index_type != index.type) {
                cmd.bindIndexBuffer(index.buffer, index.offset, index.type);
                ctx.build.last_index_buffer = index.buffer;
                ctx.build.last_index_offset = index.offset;
                ctx.build.last_index_type = index.type;
                ctx.build.has_last_index = true;
            }
            if (is_indirect) {
                if (ind_cnt_buf) {
                    cmd.drawIndexedIndirectCount(ind_args_buf, ind_args_off, ind_cnt_buf,
                                                 ind_cnt_off, indirect_spec->max_count,
                                                 indirect_spec->stride);
                } else {
                    cmd.drawIndexedIndirect(ind_args_buf, ind_args_off, indirect_spec->max_count,
                                            indirect_spec->stride);
                }
            } else {
                cmd.drawIndexed(count, instances, index.first_index, s32(first_vertex),
                                first_instance);
            }
        } else if (is_indirect) {
            if (ind_cnt_buf) {
                cmd.drawIndirectCount(ind_args_buf, ind_args_off, ind_cnt_buf, ind_cnt_off,
                                      indirect_spec->max_count, indirect_spec->stride);
            } else {
                cmd.drawIndirect(ind_args_buf, ind_args_off, indirect_spec->max_count,
                                 indirect_spec->stride);
            }
        } else {
            cmd.draw(count, instances, first_vertex, first_instance);
        }
    }

    ctx.build.slots.Advance();
    RecordedSpan& span = ctx.build.span;
    if (effective->depth_control.depth_enable && effective->depth_buffer.DepthValid() &&
        effective->depth_control.depth_write_enable &&
        !effective->depth_render_control.depth_clear_enable) {
        span.any_depth_write = true;
    }
    if (effective->depth_control.stencil_enable && effective->depth_buffer.StencilValid()) {
        span.any_stencil_test = true;
        if (EffectiveStencilWrites(*effective)) {
            span.any_stencil_write = true;
        }
    }
    ++span.draws;
    if (ReportEnabled() || (ShadowSkipEnabled() && !VerifyMode())) {
        span.draw_addrs.push_back(packet_addr);
        if (ReportEnabled()) {
            NoteDrawFate(packet_addr, ZeroAbInlineReason::SpanNotTaken);
        }
    }
    span.ready_req_seq = std::max(span.ready_req_seq, draw_ready_req_seq);
    // The inline path reports every single-target draw to the temporal upscaler before its pass
    // begins (Rasterizer::NoteUpscalerDraw). The span's draws are executed in place of that walk,
    // so capture what the hook reads and let the executor replay it in draw order.
    if (pub->pipeline != nullptr &&
        std::popcount(pub->pipeline->GetGraphicsKey().mrt_mask) == 1) {
        SpanUpscalerDraw note;
        note.pipeline = pub->pipeline;
        const auto& vp = effective->viewports[0];
        note.native_viewport = UiComposition::NativeViewport(vp.xscale * 2, vp.yscale * 2);
        span.upscaler_draws.push_back(note);
    }
    if (VerifyMode()) {
        // Per-draw entries: a continuing secondary may bind several pipelines, so VerifyPipeline
        // must compare each draw's selection with the handle its own recorded draw bound, and the
        // diagnostic needs that draw's resource summary. The catalog entry's handle is the pulled
        // twin the secondary binds; the draw's own selection is the entry's source pipeline.
        verify_draw.handle = pub->source_handle ? pub->source_handle : handle;
        verify_draw.entry = pub;
        verify_draw.first_vertex = first_vertex;
        verify_draw.first_instance = first_instance;
        verify_draw.index_offset = index_offset;
        span.draw_pipelines.push_back(verify_draw);
    }
    span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
    span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
    bool has_hw_vb = false;
    if (use_hw_vi && hw_vi.count > 0 && g_gpu_memory != nullptr) {
        const u32 block_shift = g_gpu_memory->BlockShift();
        if (vbib_fast && !draw_has_mirror_vb) {
            for (u32 m = 0; m < vb_merged_count; ++m) {
                const u64 va = vb_merged_ranges[m].begin;
                const u64 end = vb_merged_ranges[m].end;
                const u64 size = end - va;
                if (!span.has_in_place && !has_hw_vb && (!indexed || index.is_mirror)) {
                    span.gpu_write_seq = vb_source_version;
                }
                if (va != ctx.build.last_noted_vb_begin || end != ctx.build.last_noted_vb_end) {
                    NoteSpanIndexRange(span.in_place_ranges, va, size, block_shift);
                    if (GpuVbIbEnabled() || ReportEnabled()) {
                        NoteSpanByteRange(span.exact_vb_ranges, va, size);
                    }
                    ctx.build.last_noted_vb_begin = va;
                    ctx.build.last_noted_vb_end = end;
                }
                if (HwVfetchTwinEnabled() || ReportEnabled()) {
                    const u64 first_block = va >> block_shift;
                    const u64 last_byte = (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
                    const u64 last_block = last_byte >> block_shift;
                    const u64 end_block = last_block == ~u64{0} ? ~u64{0} : last_block + 1;
                    if (pub != ctx.build.last_hw_vb_pub ||
                        first_block != ctx.build.last_hw_vb_first_block ||
                        end_block != ctx.build.last_hw_vb_end_block) {
                        bool covered = false;
                        for (RecordedSpan::SpanHwVbPub& item : span.hw_vb_pubs) {
                            if (item.pub == pub && first_block <= item.end_block &&
                                item.first_block <= end_block) {
                                item.first_block = std::min(item.first_block, first_block);
                                item.end_block = std::max(item.end_block, end_block);
                                covered = true;
                                break;
                            }
                        }
                        if (!covered) {
                            span.hw_vb_pubs.push_back({pub, first_block, end_block});
                        }
                        ctx.build.last_hw_vb_pub = pub;
                        ctx.build.last_hw_vb_first_block = first_block;
                        ctx.build.last_hw_vb_end_block = end_block;
                    }
                }
                has_hw_vb = true;
            }
        } else {
            for (u32 i = 0; i < hw_vi.count; ++i) {
                if (hw_vb_is_mirror[i]) {
                    continue;
                }
                const u64 va = hw_vi.vas[i];
                const u64 size = hw_vi.sizes[i];
                if (va != 0 && size != 0) {
                    if (!span.has_in_place && !has_hw_vb && (!indexed || index.is_mirror)) {
                        span.gpu_write_seq = vb_source_version;
                    }
                    NoteSpanIndexRange(span.in_place_ranges, va, size, block_shift);
                    if (GpuVbIbEnabled() || ReportEnabled()) {
                        NoteSpanByteRange(span.exact_vb_ranges, va, size);
                    }
                    if (HwVfetchTwinEnabled() || ReportEnabled()) {
                        const u64 first_block = va >> block_shift;
                        const u64 last_byte =
                            (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
                        const u64 last_block = last_byte >> block_shift;
                        const u64 end_block = last_block == ~u64{0} ? ~u64{0} : last_block + 1;
                        bool covered = false;
                        for (RecordedSpan::SpanHwVbPub& item : span.hw_vb_pubs) {
                            if (item.pub == pub && first_block <= item.end_block &&
                                item.first_block <= end_block) {
                                item.first_block = std::min(item.first_block, first_block);
                                item.end_block = std::max(item.end_block, end_block);
                                covered = true;
                                break;
                            }
                        }
                        if (!covered) {
                            span.hw_vb_pubs.push_back({pub, first_block, end_block});
                        }
                    }
                    has_hw_vb = true;
                }
            }
        }
    }
    if (draw_has_mirror_vb) {
        span.has_mirror_vb = true;
        span.expected_valid_version = draw_mirror_valid_version;
    }
    if (draw_has_vb_barrier) {
        span.has_vb_barrier = true;
    }
    if (draw_has_indirect_barrier) {
        span.has_indirect_barrier = true;
    }
    span.has_in_place = span.has_in_place || (indexed && !index.is_mirror) || has_hw_vb ||
                        draw_has_indirect_in_place;
    ctx.build.any_draw = true;
    stream.last_formats_hash = pub->formats_hash;
    stream.last_inherited_hash = span.expected_inherited_hash;
    // BB_GAME_VK_DIRECT_SEED_CACHE: a successfully recorded Path B draw leaves exactly the seed
    // this stream's version names. A cache hit keeps the entry it just used.
    if (!is_indirect && SeedCacheEnabled() && !seed_cache_hit &&
        effective == ctx.effective_regs.get()) {
        ctx.seed_cache.valid = true;
        ctx.seed_cache.serial = stream.serial;
        ctx.seed_cache.version = stream.seed_version;
        ctx.seed_cache.directory_generation = seed_generation;
        ctx.seed_cache.pub = pub;
        ctx.seed_cache.dynamic_hash = dynamic_hash;
        ctx.seed_cache.fetch_addr = fetch_addr;
        // The bit the cache guards is the chosen entry's, not the shadow's: a sliced stream may
        // have looked the variant up before its registers were seeded.
        ctx.seed_cache.motion = pub->motion_vectors != 0;
    }
    if (LastTokenEnabled() && draw_cache_slot != nullptr && draw_cache_slot->valid) {
        auto& tok = ctx.last_draw_token;
        tok.entry = draw_cache_slot;
        tok.entry_generation = draw_cache_slot->entry_generation;
        tok.stream_serial = stream.serial;
        tok.static_regs_version = stream.static_regs_version;
        tok.directory_generation = draw_cache_slot->directory_generation;
        tok.res_epoch = draw_cache_slot->res_epoch;
        tok.vs = vs;
        tok.ps = ps;
        tok.fetch_addr = fetch_addr;
        tok.self_contained = self_contained;
        tok.scene_mip_bias_active = env.scene_mip_bias_active;
        tok.instanced = stream.shadow.num_instances.NumInstances() > 1;
        tok.fetch_witness = token_fetch_w;
        tok.vs_witness = token_vs_w;
        tok.ps_witness = token_ps_w;
        tok.material_hash = token_mat_hash;
    }
    stream.ClearDirty();
    ++ctx.recorded_draws;
    return true;
}


} // namespace Vulkan::GameVkDirect::Detail
