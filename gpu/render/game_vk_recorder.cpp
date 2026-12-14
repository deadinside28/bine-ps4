// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_recorder_internal.h"
#include "render/vk_indirect_guard.h"
#include "cp/zero_cp_assembler.h"
#include "gnm_lib/gnm_hle_direct_state.h"

namespace Vulkan::GameVkDirect {
namespace Detail {

Counters g_count;
std::atomic<bool> g_initialized{false};
std::atomic<bool> g_recorder_shutting_down{false};
std::mutex g_registry_mutex;
std::vector<std::shared_ptr<GameThreadCtx>> g_registry;
std::atomic<u32> g_open_spans_count{0};
std::atomic<int> g_hle_exact_gaps_override{-1};

[[nodiscard]] bool HleExactGapsEnabled() noexcept {
    const int ov = g_hle_exact_gaps_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    return BB_ENV_CACHED_BOOL("BB_GNM_HLE_EXACT_GAPS", true);
}
const Instance* g_instance = nullptr;
Scheduler* g_scheduler = nullptr;
BbLayer::GpuMemory* g_gpu_memory = nullptr;
VideoCore::BufferCache* g_buffer_cache = nullptr;
DynamicDeviceCaps g_caps{};
GpuWrittenPageTable g_gpu_vb_table;
GpuWrittenPageTable g_gpu_ib_table;
std::unique_ptr<std::array<SpanBucket, kSpanStripes>> g_spans;
std::unique_ptr<std::array<UnboundStripe, kUnboundPageStripes>> g_unbound_pages;

constexpr u32 kSpanOcclusionPoolSlots = 4096;
struct SpanOcclusionPoolState {
    std::mutex mutex;
    vk::UniqueQueryPool pool{};
    std::vector<u32> free_slots{};
    struct InFlightBatch {
        u64 tick = 0;
        std::vector<u32> slots{};
    };
    std::vector<InFlightBatch> in_flight{};
    std::atomic<bool> ready{false};
};
SpanOcclusionPoolState g_span_occ;

bool ReserveSpanOcclusionSlot(u32& out_slot) noexcept {
    if (!g_span_occ.ready.load(std::memory_order_acquire)) {
        return false;
    }
    std::scoped_lock lk{g_span_occ.mutex};
    if (g_span_occ.free_slots.empty() && g_scheduler != nullptr) {
        auto it = g_span_occ.in_flight.begin();
        while (it != g_span_occ.in_flight.end()) {
            if (!g_scheduler->IsFree(it->tick)) {
                ++it;
                continue;
            }
            g_span_occ.free_slots.insert(g_span_occ.free_slots.end(), it->slots.begin(),
                                         it->slots.end());
            it = g_span_occ.in_flight.erase(it);
        }
    }
    if (g_span_occ.free_slots.empty()) {
        return false;
    }
    out_slot = g_span_occ.free_slots.back();
    g_span_occ.free_slots.pop_back();
    return true;
}

void DiscardSpanOcclusionSlots(std::span<const u32> slots) noexcept {
    if (slots.empty() || !g_span_occ.ready.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lk{g_span_occ.mutex};
    g_span_occ.free_slots.insert(g_span_occ.free_slots.end(), slots.begin(), slots.end());
}

void TrackSubmittedOcclusionSlots(std::span<const u32> slots, u64 retire_tick) noexcept {
    if (slots.empty() || !g_span_occ.ready.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lk{g_span_occ.mutex};
    if (retire_tick == 0) {
        g_span_occ.free_slots.insert(g_span_occ.free_slots.end(), slots.begin(), slots.end());
        return;
    }
    if (!g_span_occ.in_flight.empty() && g_span_occ.in_flight.back().tick == retire_tick) {
        auto& dst = g_span_occ.in_flight.back().slots;
        dst.insert(dst.end(), slots.begin(), slots.end());
        return;
    }
    SpanOcclusionPoolState::InFlightBatch b{};
    b.tick = retire_tick;
    b.slots.assign(slots.begin(), slots.end());
    g_span_occ.in_flight.push_back(std::move(b));
}

void RetireCompletedOcclusionSlots(Scheduler& scheduler, bool force_all) noexcept {
    if (!g_span_occ.ready.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lk{g_span_occ.mutex};
    auto it = g_span_occ.in_flight.begin();
    while (it != g_span_occ.in_flight.end()) {
        if (!force_all && !scheduler.IsFree(it->tick)) {
            ++it;
            continue;
        }
        g_span_occ.free_slots.insert(g_span_occ.free_slots.end(), it->slots.begin(),
                                     it->slots.end());
        it = g_span_occ.in_flight.erase(it);
    }
}
std::atomic<u64> g_frame_index{0};
std::atomic<u64> g_session{0};
std::atomic<u64> g_active_session{0};
thread_local std::shared_ptr<GameThreadCtx> t_ctx_owner;
thread_local GameThreadCtx* t_ctx_fast = nullptr;
thread_local u64 t_ctx_session = 0;
std::atomic<int> g_witness_ext_override{-1};
std::atomic<bool> g_multi_draw_enabled{false};
std::atomic<u32> g_max_multi_draw_batch{0};

void FinalizePrimaryBuildBeforeClose(GameThreadCtx& ctx) noexcept {
    GameThreadCtx::Build& build = ctx.build;
    WorkerCommandStream* const pstream = build.primary_stream;
    if (pstream == nullptr) {
        return;
    }
    build.primary_stream = nullptr;
    build.has_primary_sig = false;
    RecordedSpan& span = build.span;
    const bool will_publish = build.open && span.draws != 0 && build.cmdbuf &&
                              span.dwords != 0 && build.committed_dwords == span.dwords;
    if (will_publish) {
        FlushPendingMultiDraw(build);
        if (const vk::QueryPool qpool = SpanOcclusionQueryPool(); qpool) {
            build.occ.FinalizeBeforeEnd([&](u32 slot) { build.cmdbuf.endQuery(qpool, slot); });
        }
        pstream->draw_count = span.draws;
        if (SealPrimaryStreamPassAndFixups(*pstream)) {
            span.primary_stream = pstream;
            return;
        }
    }
    if (pstream->main_rendering_active && pstream->main_cb) {
        pstream->main_cb.endRendering();
        pstream->main_rendering_active = false;
    }
    if (pstream->prologue_recording && pstream->prologue_cb) {
        (void)pstream->prologue_cb.end();
        pstream->prologue_recording = false;
    }
    if (pstream->main_cb) {
        (void)pstream->main_cb.end();
    }
    build.multi_draw.Reset();
    span.primary_stream = nullptr;
    build.cmdbuf = vk::CommandBuffer{};
    if (ctx.primary_pool) {
        ctx.primary_pool->RecycleStream(pstream, 0);
    }
}

bool TryRecordPrimaryBuildCompute(GameThreadCtx& ctx, DcbStream& stream, u64 cs_pgm_addr,
                                  const std::array<u32, 16>& cs_ud, u32 dim_x, u32 dim_y,
                                  u32 dim_z) noexcept {
    if (!PrimaryWorkerStreamsEnabled() || !PrimaryStreamComputeEnabled() ||
        ctx.build.primary_stream == nullptr || cs_pgm_addr == 0) {
        return false;
    }
    const PrimaryStreamHooks hooks = GetPrimaryStreamHooks();
    if (hooks.resolve_compute_context == nullptr) {
        return false;
    }
    PrimaryComputeContext comp_ctx{};
    if (!hooks.resolve_compute_context(cs_pgm_addr, cs_ud, comp_ctx, hooks.user_data)) {
        return false;
    }
    std::array<std::pair<u64, u64>, 9> rt_ranges{};
    u32 rt_count = 0;
    for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        if (stream.shadow.color_target_mask.GetMask(cb) != 0 && stream.shadow.color_buffers[cb]) {
            const u64 addr = stream.shadow.color_buffers[cb].Address();
            if (addr != 0) {
                rt_ranges[rt_count++] = {addr, 65536ull};
            }
        }
    }
    if (stream.shadow.depth_control.depth_enable && stream.shadow.depth_buffer.DepthValid()) {
        rt_ranges[rt_count++] = {stream.shadow.depth_buffer.DepthAddress(), 65536ull};
    }
    FlushPendingMultiDraw(ctx.build);
    return TryRecordStreamComputeDispatch(
        *ctx.build.primary_stream, comp_ctx, cs_ud, dim_x, dim_y, dim_z,
        std::span<const std::pair<u64, u64>>{rt_ranges.data(), rt_count});
}

[[nodiscard]] inline bool DirectHleActive() noexcept {
    return Enabled() && BbGnmHle::GnmHleDirectRegsEnabled() && !VerifyMode() &&
           !HookDirectVerify();
}

[[nodiscard]] inline bool DirectNoHashSpanMode() noexcept {
    return HookDirectOn() || DirectHleActive();
}

bool RecordDraw(GameThreadCtx& ctx, const u32* packet, u32 body_words, u64 packet_addr) noexcept {
    const BbCp::Op op = BbCp::Header{packet[0]}.Opcode();
    // body[0] is VGT_DMA_MAX_SIZE and body[1] the draw's index offset (cp_graphics.cpp passes
    // body[1] to Rasterizer::Draw); reading body[0] resolved the index buffer max_size * stride
    // past its start and drew garbage for every D1-recorded static mesh.
    const u32 index_offset =
        op == BbCp::Op::DrawIndexOffset2 ? DrawIndexOffset2Offset(packet + 1, body_words) : 0;
    return RecordDrawCore(ctx, op, body_words, packet_addr, index_offset);
}

GameThreadCtx* CtxForThreadSlow() noexcept {
    // `t_ctx_owner` is only valid while the session is alive: RecorderShutdown destroys every
    // context after WaitIdle, so the shutdown flag must be checked before the pointer is
    // dereferenced. The shared_ptr keeps the context (and its mutex) alive through the hook even
    // if shutdown takes the registry entry in between.
    if (!g_initialized.load(std::memory_order_acquire) ||
        g_recorder_shutting_down.load(std::memory_order_acquire)) {
        return nullptr;
    }
    const u64 session = g_session.load(std::memory_order_acquire);
    GameThreadCtx* ctx = t_ctx_owner.get();
    if (ctx != nullptr && t_ctx_session == session &&
        !g_recorder_shutting_down.load(std::memory_order_acquire) &&
        ctx->live.load(std::memory_order_acquire)) {
        t_ctx_fast = ctx;
        return ctx;
    }
    std::scoped_lock lock{g_registry_mutex};
    if (g_instance == nullptr || g_recorder_shutting_down.load(std::memory_order_acquire)) {
        return nullptr;
    }
    auto owned = std::make_shared<GameThreadCtx>();
    ctx = owned.get();
    owned->self = owned;
    const vk::CommandPoolCreateInfo pool_info{
        // Transient: every secondary is one-time submit and usually short-lived. Reset the
        // buffer (not the whole pool): reuse resets one buffer instead of a pool-wide barrier.
        .flags = vk::CommandPoolCreateFlagBits::eTransient |
                 vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = g_instance->GetGraphicsQueueFamilyIndex(),
    };
    auto created = g_instance->GetDevice().createCommandPoolUnique(pool_info);
    ctx->pool = std::move(created.value);
    // Template seeding starts from the CLEAR_STATE defaults; only snapshot-range words and the
    // per-draw registers are overwritten per draw.
    ctx->effective_regs = std::make_unique<Gcn::Regs>();
    ctx->effective_regs->SetDefaults();
    // A fresh stream starts from the CLEAR_STATE defaults with every word treated as seen (the
    // table creates it that way). The executor re-checks the inherited pass and dynamic state,
    // not the pipeline's static registers.
    g_registry.push_back(std::move(owned));
    t_ctx_owner = g_registry.back();
    t_ctx_fast = t_ctx_owner.get();
    t_ctx_session = GameVkHotpathOptEnabled() ? g_session.load(std::memory_order_acquire) : 0ull;
    for (u32 i = 0; i < kRecordProfCount; ++i) {
        t_ctx_owner->prof_ns[i].store(0, std::memory_order_relaxed);
        t_ctx_owner->prof_calls[i].store(0, std::memory_order_relaxed);
    }
    return t_ctx_owner.get();
}


bool HandlePacket(GameThreadCtx& ctx, DcbStream& stream, u64 packet_addr, const u32* packet,
                  u32 body_words, u32 max_rem_dwords = 0xFFFFu) noexcept {
    const BbCp::Op op = BbCp::Header{packet[0]}.Opcode();
    const bool shadow_1pass = Shadow1PassEnabled();
    // BB_HANDLE_SH_FAST=1 (default 1): graphics SetShReg (sh_off + reg_cnt <= 0x200) inside an
    // already-open contiguous span never breaks the span, never carries occlusion/target/extent
    // hints, and never touches preamble/indirect state. Bypass the full HandlePacket dispatch.
    if (op == BbCp::Op::SetShReg && ctx.build.open && shadow_1pass && body_words >= 1u &&
        BB_ENV_CACHED_BOOL("BB_HANDLE_SH_FAST", true)) {
        const u32 sh_off = packet[1] & 0xFFFFu;
        const u32 reg_cnt = body_words - 1u;
        if (sh_off < 0x200u && sh_off + reg_cnt <= 0x200u &&
            packet_addr == ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4u) {
            const u32 count = 1u + body_words;
            if (!DirectNoHashSpanMode() || ctx.build.committed_hash != 0 ||
                ctx.build.pending_hash != 0) {
                ctx.build.pending_hash =
                    HashPacketDwordsStep(ctx.build.pending_hash, packet, count);
            }
            ctx.build.pending_dwords += count;
            ApplyToShadow1Pass(stream, packet, body_words, op, &ctx.build.delta, nullptr);
            return true;
        }
    }
    // A changed CB_TARGET_MASK channel mask is expressible inside a continuing secondary only
    // through the dynamic colour write mask; without it (or with BB_GAME_VK_DIRECT_TMASK_SPAN=0)
    // every target-mask write still splits the span.
    const bool tmask_dynamic = g_caps.color_write_mask && TmaskSpanEnabled();
    const bool tmask_in_pass = g_caps.color_write_mask && TmaskInPassEnabled();
    const bool smask_in_pass = SmaskInPassEnabled();
    const bool db_ctl_filter = DbCtlFilterEnabled();
    u64 occ_event_addr = 0;
    const bool is_occ_event =
        op == BbCp::Op::EventWrite && SpanOcclusionActive() &&
        IsOcclusionEventWrite(packet + 1, body_words, &occ_event_addr);
    const bool occ_edge_fix = SpanOccEdgeFixEnabled();
    // Never pull ZPASS_DONE into an already-open span whose earlier draws were not covered by a
    // leading ZPASS_DONE: closing the uncovered prefix span before ZPASS_DONE lets the prefix run
    // under any open primary query via inherited_queries and starts a fresh covered span at this
    // ZPASS_DONE instead of rejecting the whole multi-draw occlusion span at execute time.
    const bool span_occ_uncovered_reject =
        occ_edge_fix && is_occ_event && ctx.build.open && ctx.build.span.draws != 0 &&
        !ctx.build.occ.covers_all_draws;
    const bool span_occ_ok =
        is_occ_event && !span_occ_uncovered_reject &&
        (!ctx.build.open ||
         (ctx.build.occ.CanAcceptEvent() &&
          ctx.build.occ_recorded_events.size() < SpanOcclusionCoalescer::kMaxEventsPerSpan));
    const bool indirect_span_ok = IndirectSpanEnabled() && !VerifyMode();
    if (op == BbCp::Op::DispatchDirect && PrimaryWorkerStreamsEnabled() &&
        PrimaryStreamComputeEnabled() && (packet[0] & 1u) == 0u && body_words >= 4u &&
        (packet[4] & 1u) != 0u && !stream.predicated && ctx.build.open &&
        ctx.build.primary_stream != nullptr &&
        packet_addr == ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4u) {
        const u64 cs_pgm = stream.shadow.cs_program.Address<u64>();
        if (TryRecordPrimaryBuildCompute(ctx, stream, cs_pgm, stream.shadow.cs_program.user_data,
                                         packet[1], packet[2], packet[3])) {
            const u32 disp_dwords = 1u + body_words;
            const bool hash_span = !DirectNoHashSpanMode() || ctx.build.committed_hash != 0 ||
                                   ctx.build.pending_hash != 0;
            if (hash_span) {
                ctx.build.pending_hash =
                    HashPacketDwordsStep(ctx.build.pending_hash, packet, disp_dwords);
                ctx.build.committed_hash = ctx.build.pending_hash;
                ctx.build.committed_last_word = packet[disp_dwords - 1u];
            }
            ctx.build.pending_dwords += disp_dwords;
            ctx.build.committed_dwords = ctx.build.pending_dwords;
            ctx.build.span.dwords = ctx.build.pending_dwords;
            ctx.build.span.end_cmdptr = packet_addr + u64(disp_dwords) * 4u;
            ctx.build.delta.CommitDraw();
            return true;
        }
        // Miss in ComputeDispatchCache: fall through to CloseSpanPrimaryAware -> CP fallback.
    }
    if (op == BbCp::Op::ClearState) {
        CloseSpanPrimaryAware(ctx, CloseReason::ClearState);
        stream.preamble.Clear();
        if (shadow_1pass) {
            ApplyToShadow1Pass(stream, packet, body_words, op);
        } else {
            ApplyToShadow(stream, packet, body_words, op);
        }
        stream.last_clip_space = 0;
        stream.has_clip_space = true;
        return true;
    }
    if (op == BbCp::Op::DrawIndirect || op == BbCp::Op::DrawIndirectMulti ||
        op == BbCp::Op::DrawIndexIndirect || op == BbCp::Op::DrawIndexIndirectMulti ||
        op == BbCp::Op::DrawIndexIndirectCountMulti) {
        ++ctx.observed_draws;
        const u32 min_bw =
            (op == BbCp::Op::DrawIndexIndirectCountMulti)
                ? 8u
                : ((op == BbCp::Op::DrawIndirectMulti || op == BbCp::Op::DrawIndexIndirectMulti)
                       ? 5u
                       : 4u);
        if (!indirect_span_ok || (packet[0] & 1u) != 0u || !stream.has_indirect_args_addr ||
            body_words < min_bw) {
            CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
            stream.preamble.Clear();
            return true;
        }
        const auto ind = BbCp::DrawIndirect::From(packet + 1, body_words);
        const bool indexed =
            op != BbCp::Op::DrawIndirect && op != BbCp::Op::DrawIndirectMulti;
        const u32 exp_stride = indexed ? 20u : 16u;
        u32 stride = exp_stride;
        u32 count = 1u;
        u64 count_va = 0u;
        if (op == BbCp::Op::DrawIndirectMulti || op == BbCp::Op::DrawIndexIndirectMulti) {
            count = ind.Count();
            stride = ind.Stride();
        } else if (op == BbCp::Op::DrawIndexIndirectCountMulti) {
            count = ind.MaxCount();
            stride = ind.CountStride();
            count_va = ind.CountInMemory() ? ind.CountAddress() : 0u;
        }
        if (count == 0u || stride != exp_stride) {
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            stream.preamble.Clear();
            return true;
        }
        if (ctx.build.open &&
            packet_addr != ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4u) {
            CloseSpanOtherPrimaryAware(ctx, OtherClose::NonContig);
            stream.preamble.Clear();
        }
        const IndirectDrawSpec spec{
            .active = true,
            .args_va = stream.indirect_args_addr + ind.DataOffset(),
            .count_va = count_va,
            .stride = stride,
            .max_count = count,
            .vertex_sgpr_offset = u16(ind.BaseVertexLoc()),
            .instance_sgpr_offset = u16(ind.StartInstanceLoc()),
        };
        if (!RecordDrawCore(ctx, op, body_words, packet_addr, 0u, &spec)) {
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            stream.preamble.Clear();
        } else if (ctx.build.open) {
            ctx.build.delta.CommitDraw();
            const u32 draw_dwords = 1u + body_words;
            if (!DirectNoHashSpanMode() || ctx.build.committed_hash != 0 ||
                ctx.build.pending_hash != 0) {
                if (ctx.build.pending_dwords == 0) {
                    ctx.build.committed_first_word = packet[0];
                    ctx.build.pending_hash =
                        HashPacketDwordsStep(kPacketHashInit, packet, draw_dwords);
                    ctx.build.pending_dwords = draw_dwords;
                } else {
                    ctx.build.pending_hash =
                        HashPacketDwordsStep(ctx.build.pending_hash, packet, draw_dwords);
                    ctx.build.pending_dwords += draw_dwords;
                }
                ctx.build.committed_hash = ctx.build.pending_hash;
                ctx.build.committed_dwords = ctx.build.pending_dwords;
                ctx.build.committed_last_word = packet[draw_dwords - 1];
            } else {
                ctx.build.pending_dwords += draw_dwords;
                ctx.build.committed_dwords = ctx.build.pending_dwords;
            }
        }
        return true;
    }
    if (op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexOffset2 ||
        op == BbCp::Op::DrawIndexAuto) {
        ++ctx.observed_draws;
        if (shadow_1pass) {
            ApplyToShadow1Pass(stream, packet, body_words, op);
        } else {
            ctx.packet_words.clear();
            ApplyToShadow(stream, packet, body_words, op, &ctx.packet_words);
        }
        if ((packet[0] & 1) != 0) {
            // A predicated draw: the command processor may skip it, so a secondary that always
            // draws cannot stand in for it.
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            stream.preamble.Clear();
            return true;
        }
        // A draw at another address than the span's next word cannot be folded into this span:
        // the skipped packets would replay a run the walk never saw. Close up to what was
        // committed (the previous accepted draw) and let RecordDraw open a fresh span here.
        if (ctx.build.open &&
            packet_addr !=
                ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4) {
            CloseSpanOtherPrimaryAware(ctx, OtherClose::NonContig);
            stream.preamble.Clear();
        }
        if (!RecordDraw(ctx, packet, body_words, packet_addr)) {
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            stream.preamble.Clear();
        } else if (ctx.build.open) {
            const RecordProfScope bine_delta{ctx, RecordProf::DeltaCommit};
            if (shadow_1pass) {
                if (op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexOffset2) {
                    ctx.build.delta.RecordWrite(BbCp::Reg::VgtDmaMaxSize,
                                                stream.shadow.reg_array[BbCp::Reg::VgtDmaMaxSize]);
                }
                ctx.build.delta.RecordWrite(BbCp::Reg::VgtNumIndices,
                                            stream.shadow.reg_array[BbCp::Reg::VgtNumIndices]);
                ctx.build.delta.RecordWrite(BbCp::Reg::VgtDrawInitiator,
                                            stream.shadow.reg_array[BbCp::Reg::VgtDrawInitiator]);
            } else {
                for (const u32 word : ctx.packet_words) {
                    ctx.build.delta.RecordWrite(word, stream.shadow.reg_array[word]);
                }
            }
            if (op == BbCp::Op::DrawIndex2) {
                // The other two draw packets do not write VGT_DMA_BASE.
                ctx.build.delta.NoteIndexBase(stream.shadow.index_base_address.Address<u64>());
            }
            ctx.build.delta.CommitDraw();
            const u32 draw_dwords = 1u + body_words;
            if (!DirectNoHashSpanMode() || ctx.build.committed_hash != 0 ||
                ctx.build.pending_hash != 0) {
                if (ctx.build.pending_dwords == 0) {
                    // This draw opened the span at packet_addr. BeginSpan reset the digest, so the
                    // base seed is exactly what a full run over [start_addr, ...) hashes.
                    ctx.build.committed_first_word = packet[0];
                    ctx.build.pending_hash =
                        HashPacketDwordsStep(kPacketHashInit, packet, draw_dwords);
                    ctx.build.pending_dwords = draw_dwords;
                } else {
                    ctx.build.pending_hash = HashPacketDwordsStep(ctx.build.pending_hash, packet,
                                                                  draw_dwords);
                    ctx.build.pending_dwords += draw_dwords;
                }
                ctx.build.committed_hash = ctx.build.pending_hash;
                ctx.build.committed_dwords = ctx.build.pending_dwords;
                ctx.build.committed_last_word = packet[draw_dwords - 1];
            } else {
                ctx.build.pending_dwords += draw_dwords;
                ctx.build.committed_dwords = ctx.build.pending_dwords;
            }
        }
        return true;
    }
    if (ctx.build.open && BreaksSpanForStream(stream, op, packet + 1, body_words,
                                              tmask_dynamic, db_ctl_filter, tmask_in_pass,
                                              smask_in_pass, (bb_cpu_deck_opt() != 0),
                                              span_occ_ok, indirect_span_ok)) {
        if (ctx.build.span.draws != 0) {
            g_count.breaks_op_opcode[u8(op)].fetch_add(1, std::memory_order_relaxed);
            if (op == BbCp::Op::SetContextReg) {
                const s32 bucket =
                    BreaksSpanPassRangeBucket(stream, op, packet + 1, body_words, tmask_dynamic,
                                              db_ctl_filter, tmask_in_pass, smask_in_pass);
                if (bucket >= 0 && bucket < 7) {
                    g_count.breaks_pass_bucket[u32(bucket)].fetch_add(1,
                                                                      std::memory_order_relaxed);
                }
            }
            if (op == BbCp::Op::DmaData) {
                // A copy other than the ignored 0x3022C dummy destination ends an open span;
                // name it so an unexpected split is diagnosed without a debugger.
                static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
                static std::atomic<u32> printed_dma{0};
                if (report && printed_dma.fetch_add(1, std::memory_order_relaxed) < 4) {
                    const BbCp::DmaData dma =
                        BbCp::DmaData::From(packet + 1, body_words);
                    std::printf("Game VK direct: DMA_DATA breaks a span: %u words, dst %u, "
                                "src %u, dst_register %d, dst 0x%llx, bytes %u\n",
                                body_words, u32(dma.Dst()), u32(dma.Src()),
                                int(dma.DstRegister()), (unsigned long long)dma.DstAddress(),
                                dma.Bytes());
                }
            }
        }
        CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
    } else if (ctx.build.open && ctx.build.span.draws != 0 && db_ctl_filter) {
        // BB_PASS_BREAK_TRACE: name the packet the ordinary rule would have split on, so a run
        // with the filter on still tells what it kept. The second walk runs only while the trace
        // is on; the counters are diagnostic and never read on the hot path. Counted per packet
        // (a packet that changes both tolerated words counts once), not per actual span boundary.
        static const bool trace = bb_env_on("BB_PASS_BREAK_TRACE");
        if (trace &&
            BreaksSpanForStream(stream, op, packet + 1, body_words, tmask_dynamic, false)) {
            const s32 bucket = BreaksSpanPassRangeBucket(stream, op, packet + 1, body_words,
                                                         tmask_dynamic, false);
            if (bucket == 0) {
                g_count.breaks_prevented_db_ctl.fetch_add(1, std::memory_order_relaxed);
            } else if (bucket == 4) {
                g_count.breaks_prevented_cb_smask.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (ctx.build.open) {
        // The packet is inside the span when it sits exactly at the span's next word; it is
        // folded into the digest here, while the guest still owns it. Anything else belongs to
        // the GPU thread's own walk: close up to the last accepted draw.
        if (packet_addr != ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4) {
            CloseSpanOtherPrimaryAware(ctx, OtherClose::NonContig);
            stream.preamble.Clear();
        } else {
            const u32 count = 1u + body_words;
            const bool hash_span = !DirectNoHashSpanMode() || ctx.build.committed_hash != 0 ||
                                   ctx.build.pending_hash != 0;
            if (hash_span) {
                ctx.build.pending_hash =
                    HashPacketDwordsStep(ctx.build.pending_hash, packet, count);
            }
            ctx.build.pending_dwords += count;
            if (op == BbCp::Op::SetContextReg && body_words >= 1 &&
                IsTargetHintReg(BbCp::Bank::Context + (packet[1] & 0xFFFF))) {
                // The skipped-span replay must emit this hint even when it does not hash the
                // packets; the flag is committed with the next accepted draw.
                ctx.build.delta.NoteTargetHintReg();
            }
            if (span_occ_ok) {
                if (ctx.build.span.draws != 0 && ctx.build.cmdbuf) {
                    FlushPendingMultiDraw(ctx.build);
                    const vk::QueryPool qpool = *g_span_occ.pool;
                    ctx.build.occ.CommitEventAfterDraws(
                        occ_event_addr,
                        [&](const SpanOcclusionEventRecord& rec) {
                            ctx.build.occ_recorded_events.push_back(rec);
                        },
                        [&](u32 slot) {
                            FlushPendingMultiDraw(ctx.build);
                            ctx.build.cmdbuf.endQuery(qpool, slot);
                        });
                    ctx.build.delta.CommitDraw();
                    if (hash_span) {
                        ctx.build.committed_hash = ctx.build.pending_hash;
                        ctx.build.committed_last_word = packet[count - 1];
                    }
                    ctx.build.committed_dwords = ctx.build.pending_dwords;
                    ctx.build.span.dwords = ctx.build.pending_dwords;
                    ctx.build.span.end_cmdptr = packet_addr + u64(count) * 4;
                } else {
                    ctx.build.occ.QueueEvent(occ_event_addr);
                }
            }
        }
    }
    const bool occ_preamble_wanted =
        occ_edge_fix && SpanOcclusionActive() &&
        (is_occ_event || !stream.preamble.occlusion_events.empty());
    const bool track_preamble = !ctx.build.open && (RangeSkipEnabled() || occ_preamble_wanted);
    bool preamble_target_hint = false;
    if (track_preamble) {
        const bool preamble_occ_ok =
            is_occ_event &&
            stream.preamble.occlusion_events.size() < SpanOcclusionCoalescer::kMaxEventsPerSpan;
        if (BreaksSpanForStream(stream, op, packet + 1, body_words, tmask_dynamic, db_ctl_filter,
                                tmask_in_pass, smask_in_pass, (bb_cpu_deck_opt() != 0),
                                preamble_occ_ok, indirect_span_ok)) {
            stream.preamble.Clear();
        } else {
            const u32 count = 1u + body_words;
            if (stream.preamble.dwords != 0 && stream.preamble.end_addr != packet_addr) {
                stream.preamble.Clear();
            }
            if (stream.preamble.dwords == 0) {
                stream.preamble.start_addr = packet_addr;
                stream.preamble.first_word = packet[0];
                stream.preamble.hash = HashPacketDwordsStep(kPacketHashInit, packet, count);
            } else {
                stream.preamble.hash = HashPacketDwordsStep(stream.preamble.hash, packet, count);
            }
            stream.preamble.end_addr = packet_addr + u64(count) * 4;
            stream.preamble.dwords += count;
            if (op == BbCp::Op::SetContextReg && body_words >= 1 &&
                IsTargetHintReg(BbCp::Bank::Context + (packet[1] & 0xFFFF))) {
                preamble_target_hint = true;
            }
            if (is_occ_event) {
                stream.preamble.occlusion_events.push_back(occ_event_addr);
            }
        }
    }
    const bool use_preamble_writes = track_preamble && stream.preamble.dwords != 0;
    if (shadow_1pass) {
        ApplyToShadow1Pass(stream, packet, body_words, op,
                           ctx.build.open ? &ctx.build.delta : nullptr,
                           use_preamble_writes ? &stream.preamble : nullptr);
    } else {
        ctx.packet_words.clear();
        ApplyToShadow(stream, packet, body_words, op, &ctx.packet_words);
    }
    if (op == BbCp::Op::SetContextReg && body_words >= 2u) {
        const u32 first_reg = BbCp::Bank::Context + (packet[1] & 0xFFFFu);
        const u32 reg_count = body_words - 1u;
        if (first_reg <= 0xA204u && 0xA204u < first_reg + reg_count) {
            stream.last_clip_space = static_cast<u8>((stream.shadow.reg_array[0xA204u] >> 19) & 1u);
            stream.has_clip_space = true;
        }
    }
    const bool is_set_base_indirect =
        (op == BbCp::Op::SetBase && body_words >= 3u && (packet[1] & 0xFu) == 1u);
    if (is_set_base_indirect) {
        stream.indirect_args_addr = BbCp::SetBase::From(packet + 1).Address();
        stream.has_indirect_args_addr = true;
    }
    const bool explicit_reg_op =
        (op == BbCp::Op::SetConfigReg || op == BbCp::Op::SetContextReg ||
         op == BbCp::Op::SetShReg || op == BbCp::Op::SetUconfigReg);
    BbCp::ZeroCp::SpanZeroCpExtentHint parsed_ext{};
    const bool has_parsed_ext =
        (op == BbCp::Op::SetContextReg) &&
        CapturePacketExtentHint(packet + 1, body_words, max_rem_dwords, parsed_ext);
    if (has_parsed_ext) {
        if (parsed_ext.is_db != 0u) {
            NoteStreamDbExtent(stream, parsed_ext.raw_extent);
        } else {
            NoteStreamCbExtent(stream, parsed_ext.slot, parsed_ext.raw_extent);
        }
    }
    const bool is_strmout_flush =
        (op == BbCp::Op::EventWrite && body_words >= 1 &&
         (packet[1] & 0x3Fu) == BbCp::EventWrite::SoVgtStreamoutFlush);
    if (use_preamble_writes) {
        if (!shadow_1pass) {
            for (const u32 word : ctx.packet_words) {
                if (word == BbCp::Reg::CpStrmoutCntl) {
                    stream.preamble.has_strmout_flush = false;
                }
                if (explicit_reg_op && word == BbCp::Reg::VgtDmaBaseHi) {
                    stream.preamble.explicit_vgt_dma_base_hi = true;
                }
                stream.preamble.writes.emplace_back(word, stream.shadow.reg_array[word]);
            }
            if (op == BbCp::Op::SetShReg && body_words > 1) {
                const u32 sh_off = packet[1] & 0xFFFFu;
                const u32 cnt = body_words - 1u;
                for (u32 k = 0; k < cnt; ++k) {
                    const u32 sh_idx = sh_off + k;
                    if (sh_idx >= 0x200u && sh_idx < 0x250u) {
                        stream.preamble.writes.emplace_back(BbCp::Bank::Sh + sh_idx, packet[2u + k]);
                    }
                }
            }
        }
        if (has_parsed_ext) {
            bool updated = false;
            for (auto& ce : stream.preamble.extents) {
                if (ce.is_db == parsed_ext.is_db && ce.slot == parsed_ext.slot) {
                    ce.raw_extent = parsed_ext.raw_extent;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                stream.preamble.extents.push_back(parsed_ext);
            }
        }
        if (is_strmout_flush) {
            stream.preamble.has_strmout_flush = true;
        }
        if (is_set_base_indirect) {
            stream.preamble.has_indirect_args = true;
            stream.preamble.indirect_args = stream.indirect_args_addr;
        }
        if (preamble_target_hint) {
            stream.preamble.has_target_hint_reg = true;
        }
        if (!shadow_1pass && op == BbCp::Op::SetContextReg) {
            for (const u32 word : ctx.packet_words) {
                if (word == BbCp::Reg::VgtDmaBaseHi || word == BbCp::Reg::VgtDmaBase) {
                    stream.preamble.has_index_base = true;
                    stream.preamble.index_base = stream.shadow.index_base_address.Address<u64>();
                    break;
                }
            }
        }
        switch (op) {
        case BbCp::Op::IndexBase:
            stream.preamble.has_index_base = true;
            stream.preamble.index_base = stream.shadow.index_base_address.Address<u64>();
            break;
        case BbCp::Op::IndexType:
            stream.preamble.has_index_type = true;
            stream.preamble.index_type = u32(stream.shadow.index_buffer_type.index_type);
            break;
        case BbCp::Op::NumInstances:
            stream.preamble.has_num_instances = true;
            stream.preamble.num_instances = stream.shadow.num_instances.NumInstances();
            break;
        default:
            break;
        }
    }
    if (ctx.build.open) {
        if (!shadow_1pass) {
            for (const u32 word : ctx.packet_words) {
                ctx.build.delta.RecordWrite(word, stream.shadow.reg_array[word], explicit_reg_op);
            }
            if (op == BbCp::Op::SetShReg && body_words > 1) {
                const u32 sh_off = packet[1] & 0xFFFFu;
                const u32 cnt = body_words - 1u;
                for (u32 k = 0; k < cnt; ++k) {
                    const u32 sh_idx = sh_off + k;
                    if (sh_idx >= 0x200u && sh_idx < 0x250u) {
                        ctx.build.delta.RecordWrite(BbCp::Bank::Sh + sh_idx, packet[2u + k], true);
                    }
                }
            }
        }
        if (has_parsed_ext) {
            ctx.build.delta.NoteExtentHint(parsed_ext);
        }
        if (is_strmout_flush) {
            ctx.build.delta.NoteStrmoutFlush();
        }
        if (is_set_base_indirect) {
            ctx.build.delta.NoteIndirectArgs(stream.indirect_args_addr);
        }
        if (!shadow_1pass && op == BbCp::Op::SetContextReg) {
            // An explicit VGT_DMA_BASE/HI write inside the span moves the 40-bit index base even
            // when neither draw packet follows before the next draw.
            for (const u32 word : ctx.packet_words) {
                if (word == BbCp::Reg::VgtDmaBaseHi || word == BbCp::Reg::VgtDmaBase) {
                    ctx.build.delta.NoteIndexBase(
                        stream.shadow.index_base_address.Address<u64>());
                    break;
                }
            }
        }
        switch (op) {
        case BbCp::Op::IndexBase:
            ctx.build.delta.NoteIndexBase(stream.shadow.index_base_address.Address<u64>());
            break;
        case BbCp::Op::IndexType:
            ctx.build.delta.NoteIndexType(u32(stream.shadow.index_buffer_type.index_type));
            break;
        case BbCp::Op::NumInstances:
            ctx.build.delta.NoteNumInstances(stream.shadow.num_instances.NumInstances());
            break;
        default:
            break;
        }
    }
    return true;
}

void WalkToStream(GameThreadCtx& ctx, DcbStream& stream, u64 cmdptr) noexcept {
    const RecordProfScope bine_prof{ctx, RecordProf::WalkTo};
    if (cmdptr == 0) {
        return;
    }
    const bool exact_gaps = HleExactGapsEnabled();
    bool is_active = (&stream == ctx.streams.active);
    if (stream.walk_lost) {
        if (exact_gaps) {
            ctx.build.dirty_fastpath.Reset();
            stream.dirty_lines_tracked = false;
            stream.dirty_lines = {~0ull, ~0ull};
        }
        stream.walk_lost = false;
        stream.walk_cursor = cmdptr;
        stream.preamble.Clear();
        return;
    }
    if (stream.walk_cursor == 0 || cmdptr < stream.walk_cursor) {
        if (is_active) {
            CloseSpanPrimaryAware(ctx, CloseReason::Rollover);
        }
        if (exact_gaps) {
            ctx.build.dirty_fastpath.Reset();
            stream.dirty_lines_tracked = false;
            stream.dirty_lines = {~0ull, ~0ull};
        }
        stream.walk_cursor = cmdptr;
        stream.preamble.Clear();
        return;
    }
    const u32* at = reinterpret_cast<const u32*>(stream.walk_cursor);
    const u32* stop = reinterpret_cast<const u32*>(cmdptr);
    bool exact_gap_ok = exact_gaps && is_active;
    auto invalidate_gap = [&]() noexcept {
        if (exact_gap_ok) {
            exact_gap_ok = false;
            ctx.build.dirty_fastpath.Reset();
            stream.dirty_lines_tracked = false;
            stream.dirty_lines = {~0ull, ~0ull};
        }
    };
    if (at < stop && !exact_gap_ok) {
        if (exact_gaps) {
            ctx.build.dirty_fastpath.Reset();
        }
        stream.dirty_lines_tracked = false;
        stream.dirty_lines = {~0ull, ~0ull};
    }
    while (at < stop) {
        u32 body_words = 0;
        switch (ClassifyPacket(at, stop, body_words)) {
        case PacketClass::Filler:
            if (is_active && ctx.build.open) {
                if (reinterpret_cast<u64>(at) ==
                    ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4) {
                    if (!DirectNoHashSpanMode() || ctx.build.committed_hash != 0 ||
                        ctx.build.pending_hash != 0) {
                        ctx.build.pending_hash =
                            HashPacketDwordsStep(ctx.build.pending_hash, at, 1);
                    }
                    ++ctx.build.pending_dwords;
                } else {
                    CloseSpanOtherPrimaryAware(ctx, OtherClose::NonContig);
                    stream.preamble.Clear();
                    invalidate_gap();
                }
            } else if (is_active && RangeSkipEnabled()) {
                const u64 filler_addr = reinterpret_cast<u64>(at);
                if (stream.preamble.dwords != 0 && stream.preamble.end_addr != filler_addr) {
                    stream.preamble.Clear();
                }
                if (stream.preamble.dwords == 0) {
                    stream.preamble.start_addr = filler_addr;
                    stream.preamble.first_word = *at;
                    stream.preamble.hash = HashPacketDwordsStep(kPacketHashInit, at, 1);
                } else {
                    stream.preamble.hash = HashPacketDwordsStep(stream.preamble.hash, at, 1);
                }
                stream.preamble.end_addr = filler_addr + 4;
                ++stream.preamble.dwords;
            }
            ++at;
            continue;
        case PacketClass::Packet: {
            const u64 packet_addr = reinterpret_cast<u64>(at);
            const BbCp::Op pkt_op = BbCp::Header{at[0]}.Opcode();
            if (&stream != ctx.streams.active) {
                invalidate_gap();
                if (pkt_op == BbCp::Op::DrawIndex2 || pkt_op == BbCp::Op::DrawIndexOffset2 ||
                    pkt_op == BbCp::Op::DrawIndexAuto ||
                    (IndirectSpanEnabled() &&
                     (pkt_op == BbCp::Op::DrawIndirect || pkt_op == BbCp::Op::DrawIndirectMulti ||
                      pkt_op == BbCp::Op::DrawIndexIndirect ||
                      pkt_op == BbCp::Op::DrawIndexIndirectMulti ||
                      pkt_op == BbCp::Op::DrawIndexIndirectCountMulti))) {
                    CloseSpanOtherPrimaryAware(ctx, OtherClose::DcbSwitch);
                    ctx.streams.Select(stream.dcb);
                    is_active = true;
                } else {
                    ApplyToShadow(stream, at, body_words, pkt_op);
                    if (pkt_op == BbCp::Op::SetBase && body_words >= 3u && (at[1] & 0xFu) == 1u) {
                        stream.indirect_args_addr = BbCp::SetBase::From(at + 1).Address();
                        stream.has_indirect_args_addr = true;
                    }
                    at += 1 + body_words;
                    continue;
                }
            }
            bool pkt_safe = false;
            u32 dirty_pm4_first = 0;
            u32 dirty_pm4_count = 0;
            if (exact_gap_ok && !stream.predicated && (at[0] & 1u) == 0u) {
                if (pkt_op == BbCp::Op::Nop) {
                    pkt_safe = true;
                } else if (pkt_op == BbCp::Op::SetShReg && (at[0] & 2u) == 0u && body_words >= 1u) {
                    const u32 sh_off = at[1] & 0xFFFFu;
                    const u32 reg_cnt = body_words - 1u;
                    if (sh_off < 0x200u && sh_off + reg_cnt <= 0x200u) {
                        pkt_safe = true;
                        dirty_pm4_first = BbCp::Bank::Sh + sh_off;
                        dirty_pm4_count = reg_cnt;
                    }
                } else if (pkt_op == BbCp::Op::SetContextReg && body_words >= 1u) {
                    const u32 ctx_off = at[1] & 0xFFFFu;
                    const u32 reg_cnt = body_words - 1u;
                    const u32 first_reg = BbCp::Bank::Context + ctx_off;
                    if (ctx_off < 0x400u && ctx_off + reg_cnt <= 0x400u &&
                        first_reg + reg_cnt <= Gcn::Regs::NumRegs) {
                        pkt_safe = true;
                        dirty_pm4_first = first_reg;
                        dirty_pm4_count = reg_cnt;
                    }
                }
            }
            const bool was_open = ctx.build.open;
            if (!HandlePacket(ctx, stream, packet_addr, at, body_words, u32(stop - at))) {
                invalidate_gap();
                stream.walk_lost = true;
                stream.walk_cursor = reinterpret_cast<u64>(at);
                return;
            }
            if (exact_gap_ok) {
                if (!pkt_safe || (was_open && !ctx.build.open) || stream.predicated) {
                    invalidate_gap();
                } else if (dirty_pm4_count != 0u && stream.dirty_lines_tracked) {
                    stream.MarkDirtyPm4Range(dirty_pm4_first, dirty_pm4_count);
                }
            }
            at += 1 + body_words;
            continue;
        }
        case PacketClass::Invalid: {
            invalidate_gap();
            if (&stream == ctx.streams.active) {
                CloseSpanOtherPrimaryAware(ctx, OtherClose::Invalid);
            }
            stream.preamble.Clear();
            static const bool imported_invalid_recover =
                !bb_env_off("BB_HOOK_DIRECT_IMPORTED_INVALID_RECOVER");
            if (HookDirectOn() && HookDirectAutoFallbackEnabled() &&
                (!imported_invalid_recover || stream.dcb < kImportedStreamKeyBase)) {
                const u64 addr = reinterpret_cast<u64>(at);
                const u64 offset = (stream.walk_begin != 0 && addr >= stream.walk_begin)
                                       ? addr - stream.walk_begin
                                       : 0;
                TriggerHookDirectAutoFallback("invalid packet word", *at, offset);
                stream.walk_lost = false;
                stream.walk_cursor = cmdptr;
                return;
            }
            static const bool report = bb_env_on("BB_GAME_VK_DIRECT_REPORT");
            static std::atomic<u32> printed_invalid{0};
            if (report && printed_invalid.fetch_add(1, std::memory_order_relaxed) < 4) {
                const u64 addr = reinterpret_cast<u64>(at);
                const u64 offset = (stream.walk_begin != 0 && addr >= stream.walk_begin)
                                       ? addr - stream.walk_begin
                                       : 0;
                std::printf("Game VK direct: invalid packet word %#010x at dcb %#llx + %#llx "
                            "(%lld dwords to cmdptr)\n",
                            *at, (unsigned long long)stream.dcb,
                            (unsigned long long)offset,
                            (long long)(stop - at));
            }
            stream.walk_lost = true;
            stream.walk_cursor = cmdptr;
            return;
        }
        case PacketClass::Stop:
            invalidate_gap();
            break;
        }
        break;
    }
    stream.walk_cursor = reinterpret_cast<u64>(at);
}

void WalkTo(GameThreadCtx& ctx, u64 cmdptr) noexcept {
    WalkToStream(ctx, ctx.streams.Active(), cmdptr);
}

/// Reads the DCB's pointers (beginptr, endptr, cmdptr) the way the shim's observer does.
bool ReadDcb(u64 dcb_ptr, u64& beginptr, u64& endptr, u64& cmdptr) noexcept {
    if (dcb_ptr == 0 || (dcb_ptr & 7u) != 0) {
        return false;
    }
    std::memcpy(&beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00), sizeof(u64));
    std::memcpy(&endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08), sizeof(u64));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10), sizeof(u64));
    return cmdptr != 0;
}

} // namespace Detail

using namespace Detail;

namespace {
std::atomic<bool> g_headless_test_mode{false};
} // namespace

Mode GetMode() noexcept {
    if (g_headless_test_mode.load(std::memory_order_relaxed)) {
        return Mode::On;
    }
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<Mode>(cache, []() noexcept {
        const char* value = bb_env("BB_GAME_VK_DIRECT");
        if (value == nullptr) {
            return Mode::Off;
        }
        if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
            std::strcmp(value, "true") == 0) {
            return Mode::On;
        }
        if (std::strcmp(value, "verify") == 0) {
            return Mode::Verify;
        }
        return Mode::Off;
    });
}

bool Enabled() noexcept {
    return GetMode() != Mode::Off;
}

bool VerifyMode() noexcept {
    return GetMode() == Mode::Verify;
}

bool ShadowSkipEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_SHADOW_SKIP");
    });
}

bool SpanOccEdgeFixEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_SPAN_OCC_EDGE_FIX") != 0;
    });
}

bool RangeSkipEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_RANGE_SKIP") != 0;
    });
}

bool OnDemandAdmitEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_ON_DEMAND_ADMIT");
    });
}


bool ConsumeRecordedDrawForShadow(u64 packet_addr) noexcept {
    return ConsumeRecordedDraw(packet_addr);
}

bool ReportEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_REPORT") != 0;
    });
}

bool ZeroIndexEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_ZERO_INDEX");
    });
}

bool HwVfetchEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_HW_VFETCH");
    });
}

bool HwVfetchTwinEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    return HwVfetchEnabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_HW_VFETCH_TWIN") != 0;
    });
}

bool IndirectSpanEnabled() noexcept {
    static std::atomic<uint64_t> cache{0};
    const bool env_ok = bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_INDIRECT") != 0;
    });
    return Enabled() && env_ok && ShaderV2::ReadyIndirectWanted() &&
           !IndirectGuard::DrawGuardEnabled(BineHost::IndirectDrawGuard());
}

bool MultiDrawEnabled() noexcept {
    return Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_MULTI_DRAW") &&
           Detail::g_multi_draw_enabled.load(std::memory_order_acquire);
}

u32 MaxMultiDrawBatchSize() noexcept {
    return MultiDrawEnabled()
               ? Detail::g_max_multi_draw_batch.load(std::memory_order_acquire)
               : 0u;
}

bool SpanOcclusionActive() noexcept {
    return SpanOcclusionEnabled() && g_span_occ.ready.load(std::memory_order_acquire);
}

vk::QueryPool SpanOcclusionQueryPool() noexcept {
    return g_span_occ.ready.load(std::memory_order_acquire) ? *g_span_occ.pool : vk::QueryPool{};
}

void RecorderInitialize(const Instance& instance, Scheduler& scheduler,
                        BbLayer::GpuMemory* gpu_memory,
                        VideoCore::BufferCache* buffer_cache) {
    if (!Enabled()) {
        Detail::g_multi_draw_enabled.store(false, std::memory_order_release);
        Detail::g_max_multi_draw_batch.store(0u, std::memory_order_release);
        GcnV2::Spirv::SetMultiDrawRuntimeUsable(false);
        return;
    }
    if (g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    g_spans = std::make_unique<std::array<SpanBucket, kSpanStripes>>();
    g_unbound_pages = std::make_unique<std::array<UnboundStripe, kUnboundPageStripes>>();
    g_frame_index.store(0, std::memory_order_relaxed);
    Initialize();
    g_instance = &instance;
    g_scheduler = &scheduler;
    g_gpu_memory = gpu_memory;
    g_buffer_cache = buffer_cache;
    g_caps = {};
    g_caps.max_viewport_width = instance.GetMaxViewportWidth();
    g_caps.max_viewport_height = instance.GetMaxViewportHeight();
    g_caps.max_framebuffer_width = instance.GetMaxFramebufferWidth();
    g_caps.max_framebuffer_height = instance.GetMaxFramebufferHeight();
    g_caps.max_vertex_stride = instance.GetMaxVertexInputBindingStride();
    g_caps.depth_range_unrestricted = instance.IsDepthRangeUnrestrictedSupported();
    g_caps.depth_bounds = instance.IsDepthBoundsSupported();
    g_caps.color_write_mask = instance.IsDynamicColorWriteMaskSupported();
    SetTmaskInPassSupported(g_caps.color_write_mask);
    g_caps.dynamic_vertex_input = instance.IsVertexInputDynamicState();
    g_caps.list_restart = instance.IsListRestartSupported();
    g_caps.patch_list_restart = instance.IsPatchListRestartSupported();
    g_caps.inherited_queries =
        InheritedQueriesEnabled() && instance.IsInheritedQueriesSupported();
    g_caps.occlusion_query_precise = instance.IsOcclusionQueryPrecise();
    g_caps.dynamic_depth_clip_enable = instance.IsDynamicDepthClipEnableSupported();
    g_caps.dynamic_depth_clip_negative_one_to_one =
        instance.IsDynamicDepthClipNegativeOneToOneSupported();
    g_caps.dynamic_depth_clamp_enable = instance.IsDynamicDepthClampEnableSupported();
    g_caps.depth_clip_enable = instance.IsDepthClipEnableSupported();
    g_caps.unused_attachments = instance.HasDynamicRenderingUnusedAttachments();
    SetDynamicDeviceCaps(g_caps);
    if (SpanOcclusionEnabled()) {
        std::scoped_lock lk{g_span_occ.mutex};
        auto qpool = instance.GetDevice().createQueryPoolUnique({
            .queryType = vk::QueryType::eOcclusion,
            .queryCount = kSpanOcclusionPoolSlots,
        });
        if (qpool.result == vk::Result::eSuccess) {
            g_span_occ.pool = std::move(qpool.value);
            g_span_occ.free_slots.resize(kSpanOcclusionPoolSlots);
            for (u32 i = 0; i < kSpanOcclusionPoolSlots; ++i) {
                g_span_occ.free_slots[i] = kSpanOcclusionPoolSlots - 1u - i;
            }
            g_span_occ.in_flight.clear();
            g_span_occ.ready.store(true, std::memory_order_release);
        }
    }
    if (!PrepArenaInitialize(instance)) {
        {
            std::scoped_lock lk{g_span_occ.mutex};
            g_span_occ.ready.store(false, std::memory_order_release);
            g_span_occ.free_slots.clear();
            g_span_occ.in_flight.clear();
            g_span_occ.pool.reset();
        }
        Shutdown();
        g_unbound_pages.reset();
        g_spans.reset();
        return;
    }
    PrepArenaSetBufferCache(buffer_cache);
    if (!V2Ready::GpuFlatPrepUsable() || !V2Ready::GpuPrepAvailable()) {
        std::printf("Game VK direct: warning - V2 GPU flat prep unavailable (usable=%d, "
                    "prep=%d; plan IDs will be unavailable)\n",
                    int(V2Ready::GpuFlatPrepUsable()), int(V2Ready::GpuPrepAvailable()));
    }
    const bool multi_draw_usable =
        !bb_env_off("BB_GAME_VK_DIRECT_MULTI_DRAW") &&
        V2Ready::GpuFlatPrepUsable() &&
        instance.IsMultiDrawSupported() &&
        instance.SupportsShaderDrawParameters() &&
        instance.MaxMultiDrawCount() >= 2u;
    g_multi_draw_enabled.store(multi_draw_usable, std::memory_order_release);
    g_max_multi_draw_batch.store(
        multi_draw_usable
            ? std::min<u32>(instance.MaxMultiDrawCount(), MultiDrawCoalescer::kMaxBatch)
            : 0u,
        std::memory_order_release);
    GcnV2::Spirv::SetMultiDrawRuntimeUsable(multi_draw_usable);
    g_recorder_shutting_down.store(false, std::memory_order_relaxed);
    const u64 sess = g_session.fetch_add(1, std::memory_order_acq_rel) + 1u;
    g_initialized.store(true, std::memory_order_release);
    g_active_session.store(sess, std::memory_order_release);
    std::printf("Game VK direct: %s, prep + directory ready\n", ModeName());
}

/// The caller must guarantee that no game's GX or draw/recording thread enters a recorder hook:
/// WaitIdle below only drains the Vulkan queue, and a context is destroyed as soon as the map is
/// cleared (the draw pipe/post threads stop when their members are destroyed, after this call).
void RecorderShutdown() noexcept {
    if (!g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    g_active_session.store(0ull, std::memory_order_release);
    g_recorder_shutting_down.store(true, std::memory_order_release);
    g_multi_draw_enabled.store(false, std::memory_order_release);
    g_max_multi_draw_batch.store(0u, std::memory_order_release);
    GcnV2::Spirv::ResetMultiDrawRuntimeUsable();
    g_headless_test_mode.store(false, std::memory_order_release);
    g_initialized.store(false, std::memory_order_release);
    // Invalidates every thread's cached `t_ctx` before its context is destroyed.
    g_session.fetch_add(1, std::memory_order_acq_rel);
    if (g_instance != nullptr) {
        // Device-wide wait (as on swapchain recreation): every queue call takes QueueMutex.
        SubmitLock bine_queue_lock{QueueMutex(), "recorder.waitIdle"};
        (void)g_instance->GetDevice().waitIdle();
    }
    Report();
    PrintPrimaryStreamReportIfAny();
    ClearPrimaryPassSignatureDirectory();
    t_ctx_fast = nullptr;
    t_ctx_owner = nullptr;
    std::vector<std::shared_ptr<GameThreadCtx>> doomed;
    {
        std::scoped_lock lock{g_registry_mutex};
        if (g_spans) {
            // Every span still in the map was never submitted: the buffers go back to the pool.
            for (SpanBucket& bucket : *g_spans) {
                std::scoped_lock spans{bucket.mutex};
                bucket.spans.clear();
            }
        }
        doomed.swap(g_registry);
    }
    // One context at a time, its ctx_mutex only: this serializes with a hook that entered before
    // the session bump. The caller's contract (no new GX/draw thread enters a hook after this
    // call) is what keeps another thread's cached raw `t_ctx` from being dereferenced here.
    for (const std::shared_ptr<GameThreadCtx>& ctx : doomed) {
        std::scoped_lock ctx_lk{ctx->ctx_mutex};
        while (ctx->fast_lock.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
        ctx->live.store(false, std::memory_order_release);
        if (ctx->build.primary_stream != nullptr) {
            ctx->build.primary_stream = nullptr;
            ctx->build.cmdbuf = vk::CommandBuffer{};
        } else if (ctx->build.cmdbuf) {
            (void)ctx->build.cmdbuf.reset();
        }
        ReleaseBuildChunks(ctx->build);
        ctx->build = {};
        // The return/free lists only hold command buffers of this pool; destroying the pool
        // frees them, and the context goes away with the registry entry just below.
        FlushHookDirectThreadCounters(*ctx);
        if (ctx->primary_pool) {
            ctx->primary_pool->Shutdown();
            ctx->primary_pool.reset();
        }
        ctx->owned.clear();
        ctx->pool.reset();
        ctx->fast_lock.clear(std::memory_order_release);
    }
    doomed.clear();
    {
        std::scoped_lock lk{g_span_occ.mutex};
        g_span_occ.ready.store(false, std::memory_order_release);
        g_span_occ.free_slots.clear();
        g_span_occ.in_flight.clear();
        g_span_occ.pool.reset();
    }
    Shutdown();
    PrepArenaShutdown();
    ClearSpanPools();
    g_unbound_pages.reset();
    g_spans.reset();
    SetDynamicDeviceCaps({});
    g_instance = nullptr;
    g_scheduler = nullptr;
    g_gpu_memory = nullptr;
    g_buffer_cache = nullptr;
}

SubmitSpanList::~SubmitSpanList() {
    // A list can outlive the recorder: the command processor owns its Work until it stops, and
    // RecorderShutdown deliberately drops the buckets without recycling (their contexts and the
    // prep arena are gone). Do not touch owner/arena pointers after that point.
    if (!g_initialized.load(std::memory_order_acquire)) {
        entries.clear();
        return;
    }
    for (SubmitSpanEntry& entry : entries) {
        if (!entry.consumed) {
            ReleaseUnusedSpan(entry.span);
        }
    }
}

void SubmitSpanListDeleter::operator()(SubmitSpanList* list) const noexcept {
    RecycleSubmitSpanList(list);
}

bool TryTakeSubmitSpan(SubmitSpanList& list, u32& next_idx, u32 cur_off,
                       const u32* packets, u32 max_dwords, RecordedSpan& out) noexcept {
    const DirectProfScope bine_prof{DirectProf::TryTakeSpan};
    auto& entries = list.entries;
    while (next_idx < entries.size() && entries[next_idx].start_off < cur_off) {
        ++next_idx;
    }
    if (next_idx >= entries.size()) {
        return false;
    }
    SubmitSpanEntry& entry = entries[next_idx];
    if (entry.start_off != cur_off || entry.consumed) {
        return false;
    }
    if (entry.dwords == 0 || entry.dwords > max_dwords) {
        ++g_count.spans_rejected_state;
        return false;
    }
    if (entry.first_word != 0 && packets != nullptr &&
        (packets[0] != entry.first_word || packets[entry.dwords - 1] != entry.last_word)) {
        return false;
    }
    entry.consumed = true;
    ++next_idx;
    out = std::move(entry.span);
    g_count.spans_taken.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool TryTakeSpan(u64 start_addr, const u32* packets, u32 max_dwords,
                 RecordedSpan& out, u64 submit_stamp) noexcept {
    if (!g_initialized.load(std::memory_order_acquire) || g_spans == nullptr) {
        return false;
    }
    const DirectProfScope bine_prof{DirectProf::TryTakeSpan};
    SpanBucket& bucket = BucketOf(start_addr);
    std::scoped_lock lock{bucket.mutex};
    for (std::size_t i = 0; i < bucket.spans.size(); ++i) {
        RecordedSpan& span = bucket.spans[i];
        if (span.start_addr != start_addr || span.dwords == 0) {
            continue;
        }
        if (span.dwords > max_dwords) {
            ++g_count.spans_rejected_state;
            continue;
        }
        if (span.packets_hash == 0) {
            if (span.bound_stamp != 0) {
                if (submit_stamp == 0 || span.bound_stamp != submit_stamp) {
                    continue;
                }
            } else {
                if (packets == nullptr || span.expected_first_header == 0 ||
                    packets[0] != span.expected_first_header) {
                    continue;
                }
                if (submit_stamp != 0 && DirectNoHashSpanMode()) {
                    bool has_stamp_match = false;
                    for (std::size_t k = i + 1; k < bucket.spans.size(); ++k) {
                        const RecordedSpan& later = bucket.spans[k];
                        if (later.start_addr == start_addr && later.packets_hash == 0 &&
                            later.bound_stamp == submit_stamp) {
                            has_stamp_match = true;
                            break;
                        }
                    }
                    if (has_stamp_match) {
                        continue;
                    }
                }
            }
            if (packets != nullptr && span.expected_first_header != 0 &&
                packets[0] != span.expected_first_header) {
                continue;
            }
        } else if (packets == nullptr) {
            if (submit_stamp != 0 && span.bound_stamp != 0 && span.bound_stamp != submit_stamp) {
                continue;
            }
        } else if (packets[0] != span.first_word || packets[span.dwords - 1] != span.last_word ||
                   HashPacketDwords(packets, span.dwords) != span.packets_hash) {
            // The ring buffer reuses this address with other packets: this span is another
            // frame's draw, not the one the command processor is about to walk.
            continue;
        }
        bool has_addr_dup = false;
        if (SpanPoolOptEnabled()) {
            for (std::size_t k = 0; k < bucket.spans.size(); ++k) {
                if (k != i && bucket.spans[k].start_addr == start_addr) {
                    has_addr_dup = true;
                    break;
                }
            }
        }
        out = std::move(span);
        if (SpanPoolOptEnabled() && !has_addr_dup) {
            if (i + 1 < bucket.spans.size()) {
                bucket.spans[i] = std::move(bucket.spans.back());
            }
            bucket.spans.pop_back();
        } else {
            bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
        }
        if (out.bound_stamp == 0 && (out.packets_hash == 0 || RangeSkipEnabled())) {
            RemoveUnboundSpan(out.start_addr);
        }
        g_count.spans_taken.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

void ReleaseUnusedSpan(RecordedSpan& span) noexcept {
    for (const SlotChunk& chunk : span.slot_chunks) {
        DiscardChunk(chunk.first_slot, chunk.count);
    }
    span.slot_chunks.clear();
    if (!span.occlusion_query_slots.empty()) {
        DiscardSpanOcclusionSlots(span.occlusion_query_slots);
        span.occlusion_query_slots.clear();
    }
    span.occlusion_events.clear();
    if (span.owner != nullptr && span.secondary_cmdbuf) {
        RecycleSecondary(span.owner, span.secondary_cmdbuf, 0);
    }
    span.primary_stream = nullptr;
    span.secondary_cmdbuf = nullptr;
    span.owner = nullptr;
}

WorkerCommandStream* ResolveOwnerPrimaryStream(GameThreadCtx* owner,
                                               vk::CommandBuffer main_cb) noexcept {
    if (owner == nullptr || !main_cb || !owner->primary_pool) {
        return nullptr;
    }
    return owner->primary_pool->FindStreamByMainCb(main_cb);
}

void RecycleSecondary(GameThreadCtx* owner, vk::CommandBuffer cmd, u64 retire_tick) noexcept {
    if (owner == nullptr || !cmd) {
        return;
    }
    if (owner->primary_pool && owner->primary_pool->TryRecycleByMainCb(cmd, retire_tick)) {
        return;
    }
    if (retire_tick != 0 && TickCheckEnabled() && g_scheduler != nullptr) {
        // The tick must name a submission that is already in the queue: a later tick than the
        // last handed to the queue cannot have covered this command buffer yet.
        const u64 submitted = g_scheduler->SubmittedTick();
        ASSERT_MSG(retire_tick <= submitted,
                   "Game VK direct: a secondary is retired at tick {} before its submission (last "
                   "submitted {})",
                   retire_tick, submitted);
    }
    PushReturned(*owner, ReturnedCmd{cmd, retire_tick});
}

bool ResolveSubmitTickEnabled(const char* env_val) noexcept {
    return Detail::ResolveSubmitTickEnabled(env_val);
}

bool SubmitTickEnabled() noexcept {
    return Detail::SubmitTickEnabled();
}

void DeferSpanRetire(Scheduler& scheduler, GameThreadCtx* owner, vk::CommandBuffer cmd,
                     std::span<const SlotChunk> chunks, bool at_submission,
                     std::span<const u32> occlusion_slots) noexcept {
    if (!at_submission && !Detail::SubmitTickEnabled()) {
        // Old behaviour (default): the tick of the recording, not of the submission.
        const u64 tick = scheduler.CurrentTick();
        for (const SlotChunk& chunk : chunks) {
            TrackSubmittedRange(chunk.first_slot, chunk.count, tick);
        }
        TrackSubmittedOcclusionSlots(occlusion_slots, tick);
        RecycleSecondary(owner, cmd, tick);
        return;
    }
    // The commands were just recorded; the submission that carries them takes its tick at its
    // own Flush. Holding a weak owner keeps the context (and its mutex) alive if the callback is
    // still pending when the session shuts down.
    std::weak_ptr<GameThreadCtx> weak;
    if (owner != nullptr) {
        weak = owner->self;
    }
    if (SpanPoolOptEnabled() && chunks.size() <= 2 && occlusion_slots.empty()) {
        struct InlineRetire {
            std::weak_ptr<GameThreadCtx> weak;
            vk::CommandBuffer cmd;
            std::array<SlotChunk, 2> chunks{};
            u32 count = 0;
            void operator()(u64 tick) const noexcept {
                for (u32 i = 0; i < count; ++i) {
                    TrackSubmittedRange(chunks[i].first_slot, chunks[i].count, tick);
                }
                if (const std::shared_ptr<GameThreadCtx> alive = weak.lock()) {
                    RecycleSecondary(alive.get(), cmd, tick);
                }
            }
        };
        static_assert(sizeof(InlineRetire) <= 48 &&
                      std::is_nothrow_move_constructible_v<InlineRetire>);
        InlineRetire inline_cb{.weak = std::move(weak), .cmd = cmd, .count = u32(chunks.size())};
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            inline_cb.chunks[i] = chunks[i];
        }
        scheduler.DeferToSubmission(std::move(inline_cb));
        return;
    }
    std::vector<SlotChunk> slots(chunks.begin(), chunks.end());
    std::vector<u32> occ_slots(occlusion_slots.begin(), occlusion_slots.end());
    scheduler.DeferToSubmission(
        [weak = std::move(weak), cmd, slots = std::move(slots),
         occ_slots = std::move(occ_slots)](u64 tick) {
            for (const SlotChunk& chunk : slots) {
                TrackSubmittedRange(chunk.first_slot, chunk.count, tick);
            }
            TrackSubmittedOcclusionSlots(occ_slots, tick);
            if (const std::shared_ptr<GameThreadCtx> alive = weak.lock()) {
                RecycleSecondary(alive.get(), cmd, tick);
            }
        });
}

void OnFrameBoundary(Scheduler& scheduler) noexcept {
    if (!g_initialized.load(std::memory_order_acquire) || g_spans == nullptr) {
        return;
    }
    const u64 frame = g_frame_index.fetch_add(1, std::memory_order_acq_rel) + 1;
    const bool pool_opt = SpanPoolOptEnabled();
    for (SpanBucket& bucket : *g_spans) {
        std::scoped_lock lock{bucket.mutex};
        for (std::size_t i = 0; i < bucket.spans.size();) {
            RecordedSpan& sp = bucket.spans[i];
            // Five frames without a take: the game is no longer about to walk this address.
            if (frame <= sp.publish_frame + 4) {
                ++i;
                continue;
            }
            if (ReportEnabled()) {
                NoteZeroAbSpanFate(sp.draw_addrs, ZeroAbInlineReason::ExecEvicted);
            }
            if (sp.bound_stamp == 0 && sp.packets_hash == 0) {
                RemoveUnboundSpan(sp.start_addr);
            }
            NoteSpanNegCacheReject(sp.negcache_sig);
            RecycleSecondary(sp.owner, sp.secondary_cmdbuf, 0);
            for (const SlotChunk& chunk : sp.slot_chunks) {
                DiscardChunk(chunk.first_slot, chunk.count);
            }
            if (!sp.occlusion_query_slots.empty()) {
                DiscardSpanOcclusionSlots(sp.occlusion_query_slots);
            }
            if (pool_opt) {
                RecordedSpan evicted = std::move(sp);
                if (i + 1 < bucket.spans.size()) {
                    bucket.spans[i] = std::move(bucket.spans.back());
                }
                bucket.spans.pop_back();
                RecyclePooledSpan(std::move(evicted));
            } else {
                bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
            }
            g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
        }
    }
    RetireCompleted(scheduler, true);
    RetireCompletedOcclusionSlots(scheduler, false);
    if (FrameFatesEnabled()) {
        OnFrameFatesBoundary(frame);
    }
}

/// Switches to the stream for `dcb_ptr` and applies the observer's pointers. A stream that is
/// simply continuing forward keeps its cursor and shadow; a new or restarted DCB closes the open
/// span first (its delta is read from the old stream's shadow) and starts self-contained.
namespace {
thread_local u32 g_tls_dcb_draw_hook_depth = 0;

[[nodiscard]] constexpr bool IsDirectDrawPm4Header(u32 hdr) noexcept {
    if ((hdr >> 30) != 3u) {
        return false;
    }
    const BbCp::Op op = BbCp::Header{hdr}.Opcode();
    return op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexAuto ||
           op == BbCp::Op::DrawIndexOffset2;
}
} // namespace

DcbStream& PrepareDcbStream(GameThreadCtx& ctx, u64 dcb_ptr, u64 beginptr, u64 endptr,
                            u64 cmdptr) noexcept {
    // A stream that already has programs keeps them across a chunk rollover: the DCB moved to
    // another range, but its register context is the game's, not the buffer's.
    const bool carry = beginptr != 0;
    DcbStream* stream = ctx.streams.active;
    if (stream != nullptr && stream->dcb == dcb_ptr) {
        if (beginptr != 0 && stream->walk_begin != beginptr) {
            CloseSpanPrimaryAware(ctx, CloseReason::Rollover);
            if (carry && stream->shadow.vs_program.Address<u64>() != 0) {
                AdvanceStreamChunk(*stream, beginptr, endptr, cmdptr);
            } else {
                ResetStreamCursor(*stream, beginptr, endptr, cmdptr);
            }
            if (stream->hook_direct && HookDirectVerify()) {
                ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
            }
            ctx.last_range_dcb = 0;
        } else {
            ExtendStreamEnd(*stream, endptr);
        }
        return *stream;
    }
    DcbStream* const prev = stream;
    CloseSpanOtherPrimaryAware(ctx, OtherClose::DcbSwitch);
    bool created = false;
    stream = ctx.streams.Select(dcb_ptr, &created);
    if (created && prev != nullptr && prev->shadow.vs_program.Address<u64>() != 0) {
        stream->CloneShadowFrom(*prev);
        AdvanceStreamChunk(*stream, beginptr, endptr, cmdptr);
        stream->last_formats_hash = prev->last_formats_hash;
        stream->last_inherited_hash = prev->last_inherited_hash;
        if (stream->hook_direct && HookDirectVerify()) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
        }
        ctx.last_range_dcb = 0;
    } else if (!created && stream->shadow.vs_program.Address<u64>() != 0 &&
        ((beginptr != 0 && stream->walk_begin != beginptr) ||
         (beginptr == 0 && stream->walk_cursor == 0))) {
        AdvanceStreamChunk(*stream, beginptr, endptr, cmdptr);
        if (stream->hook_direct && HookDirectVerify()) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
        }
        ctx.last_range_dcb = 0;
    } else if (StreamCursorNeedsReset(*stream, beginptr, cmdptr, created)) {
        ResetStreamCursor(*stream, beginptr, endptr, cmdptr);
        if (stream->hook_direct && HookDirectVerify()) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, beginptr, endptr, cmdptr);
        }
        ctx.last_range_dcb = 0;
    } else {
        ExtendStreamEnd(*stream, endptr);
    }
    return *stream;
}

/// The stream an imported driver's write at `ptr` belongs to. A close (`is_close`) must never
/// move to an untracked buffer or interrupt another DCB's open span: a compute buffer's boundary
/// call would otherwise end a graphics span it has nothing to do with. Returns null for a close
/// with no matching stream.
DcbStream* ResolveAddrStream(GameThreadCtx& ctx, u64 ptr, bool is_close) noexcept {
    DcbStream* const active = ctx.streams.active;
    if (active != nullptr) {
        if (active->walk_begin != 0 && ptr >= active->walk_begin &&
            (active->walk_end == 0 || ptr < active->walk_end ||
             (is_close && ptr == active->walk_end))) {
            return active;
        }
        // A stream with no range and no cursor is fresh or just cleared: the anchor only sets
        // its starting point. A stream that already walked has a real cursor that must not be
        // dragged to an unrelated anchor.
        if (!is_close && active->walk_begin == 0 && active->walk_cursor == 0) {
            return active;
        }
    }
    // The packet may belong to another DCB the thread is juggling: keep that DCB's stream and
    // its shadow rather than clobbering the active one.
    for (const auto& owned : ctx.streams.streams) {
        DcbStream* const stream = owned.get();
        if (stream->walk_begin == 0 || stream->walk_end == 0) {
            continue;
        }
        if (ptr < stream->walk_begin ||
            (!is_close ? ptr >= stream->walk_end : ptr > stream->walk_end)) {
            continue;
        }
        if (stream != ctx.streams.active) {
            CloseSpanOtherPrimaryAware(ctx, OtherClose::DcbSwitch);
            ctx.streams.Select(stream->dcb);
        }
        return stream;
    }
    // An imported buffer walked earlier that plausibly continues: the driver reuses its own
    // ring, so a nearby address is its next packet, not another buffer's.
    for (const auto& owned : ctx.streams.streams) {
        DcbStream* const stream = owned.get();
        if (stream->dcb < kImportedStreamKeyBase) {
            continue;
        }
        if (stream->walk_cursor == 0 || ptr < stream->walk_cursor ||
            ptr > stream->walk_cursor + 0x10000) {
            continue;
        }
        if (stream != ctx.streams.active) {
            CloseSpanOtherPrimaryAware(ctx, OtherClose::ImportedSwitch);
            ctx.streams.Select(stream->dcb);
        }
        return stream;
    }
    if (is_close) {
        return nullptr;
    }
    // A new untracked imported buffer. Its draw state continues the thread's register context,
    // so carry the active stream's shadow (Select never evicts the active entry, and touching
    // its LRU keeps it from being the victim if it was not active). Imported buffers are keyed
    // by their 1 MiB window, so revisiting one keeps its shadow instead of resetting it; the
    // format hints describe a specific draw and never carry.
    DcbStream* const prev = ctx.streams.active;
    const bool carry_shadow = prev != nullptr && prev->shadow.vs_program.Address<u64>() != 0;
    if (carry_shadow) {
        prev->last_use = ++ctx.streams.use_seq;
    }
    CloseSpanOtherPrimaryAware(ctx, OtherClose::ImportedSwitch);
    bool created = false;
    const u64 imported_key = kImportedStreamKeyBase | ((ptr >> 20) & 0xFFFFFFFFFFFFull);
    DcbStream* const stream = ctx.streams.Select(imported_key, &created);
    if (stream == nullptr) {
        return nullptr;
    }
    if (carry_shadow && prev != stream &&
        (created || stream->walk_cursor == 0 || stream->shadow.vs_program.Address<u64>() == 0)) {
        stream->CloneShadowFrom(*prev);
    }
    stream->last_formats_hash = 0;
    stream->last_inherited_hash = 0;
    stream->walk_begin = ptr;
    stream->walk_end = ptr;
    stream->walk_cursor = ptr;
    stream->walk_lost = false;
    stream->known.fill(0);
    stream->ClearLastDrawDedup();
    stream->clear_state_seen = false;
    stream->written_snapshot_words.clear();
    ++stream->seed_version;
    ++stream->pass_scale_version;
    ++stream->static_regs_version; ++stream->non_program_static_version;
    stream->shader_reg_override_mask = 0; stream->dirty_flags |= DirtyFlags::kStaticRegs;
    ++stream->dynamic_version; stream->dirty_flags |= DirtyFlags::kDynamicRegs;
    if (stream->hook_direct && HookDirectVerify()) {
        ResetHookDirectFromStream(*stream->hook_direct, *stream, ptr, ptr, ptr);
    }
    return stream;
}

void ObserveDcbRange(u64 dcb_ptr, u64 beginptr, u64 endptr, u64 cmdptr) noexcept {
    if (!Enabled() || dcb_ptr == 0 || beginptr == 0 || endptr <= beginptr) {
        return;
    }
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::ObserveRange};
    // BB_GAME_VK_DIRECT_RANGE_FAST: `streams`/`last_range_*` are owner-thread state (a submission
    // only closes the build, never the streams), so the repeated-call check does not need the
    // context lock. The slow path still does: it may close the open span another thread waits on.
    if (RangeFastEnabled()) {
        DcbStream* const active = ctx->streams.active;
        if (active != nullptr && active->dcb == dcb_ptr && active->walk_begin == beginptr &&
            active->walk_end == endptr) {
            return;
        }
        if (ctx->last_range_dcb == dcb_ptr && ctx->last_range_begin == beginptr &&
            ctx->last_range_end == endptr) {
            return;
        }
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return; // RecorderShutdown already destroyed this context's pool under the same lock
    }
    DcbStream* const active = ctx->streams.active;
    // The same hooked method on the same buffer repeats many times per packet: no lookup, no
    // walk. The context lock is already held: a submission on another thread may close this
    // thread's open span at any time, so the fast path is not lock-free.
    if (active != nullptr && active->dcb == dcb_ptr && active->walk_begin == beginptr &&
        active->walk_end == endptr) {
        return;
    }
    if (ctx->last_range_dcb == dcb_ptr && ctx->last_range_begin == beginptr &&
        ctx->last_range_end == endptr) {
        return;
    }
    ctx->last_range_dcb = dcb_ptr;
    ctx->last_range_begin = beginptr;
    ctx->last_range_end = endptr;
    DcbStream* s = ctx->streams.Find(dcb_ptr);
    if (s == nullptr) {
        s = ctx->streams.FindOrCreateNoActivate(dcb_ptr);
        if (s == nullptr) {
            return;
        }
        s->walk_begin = beginptr;
        s->walk_end = endptr;
        s->walk_cursor = (beginptr <= cmdptr) ? beginptr : cmdptr;
        s->walk_lost = false;
        s->known.fill(0);
        s->clear_state_seen = false;
        s->written_snapshot_words.clear();
        // The thread's register context continues across a new DCB (a compute command buffer or
        // a second draw buffer in the same frame); without one, start from the defaults.
        if (active != nullptr && active->shadow.vs_program.Address<u64>() != 0) {
            s->CloneShadowFrom(*active);
            s->last_formats_hash = active->last_formats_hash;
            s->last_inherited_hash = active->last_inherited_hash;
        } else {
            s->ResetShadowToDefaults();
        }
        ++s->seed_version;
        ++s->pass_scale_version;
        ++s->static_regs_version; ++s->non_program_static_version;
        s->shader_reg_override_mask = 0; s->dirty_flags |= DirtyFlags::kStaticRegs;
        ++s->dynamic_version; s->dirty_flags |= DirtyFlags::kDynamicRegs;
    } else if (s->walk_begin != beginptr || s->walk_cursor == 0) {
        // A chunk rollover or a jump into the buffer keeps the stream's shadow; only the walk
        // state restarts. Never switch `active` away from another DCB's open span.
        if (s == active) {
            CloseSpanPrimaryAware(*ctx, CloseReason::Rollover);
        }
        AdvanceStreamChunk(*s, beginptr, endptr, cmdptr);
        if (s->hook_direct && HookDirectVerify()) {
            ResetHookDirectFromStream(*s->hook_direct, *s, beginptr, endptr, cmdptr);
        }
    } else {
        ExtendStreamEnd(*s, endptr);
    }
    s->last_use = ++ctx->streams.use_seq;
}

namespace {

[[nodiscard]] HookDirectStateView MakeStreamView(DcbStream& s, SpanDeltaTracker* delta) noexcept {
    s.dirty_lines_tracked = true;
    return {
        s.shadow,
        s.known,
        s.written_snapshot_words,
        s.seed_version,
        s.static_regs_version,
        s.dynamic_version,
        s.clear_state_seen,
        s.predicated,
        delta,
        &s.dirty_flags,
        &s.dirty_vs_ud_slots,
        &s.dirty_ps_ud_slots,
        &s.dirty_lines,
        &s.non_program_static_version,
        &s.shader_reg_override_mask,
        &s.pass_scale_version,
    };
}

[[nodiscard]] constexpr bool IsPotentialSpanBreakReg(u32 reg_word) noexcept {
    return reg_word == 0xA000u || reg_word == 0xA08Eu || reg_word == 0xA201u ||
           reg_word == 0xA202u || reg_word == 0xA204u || reg_word == 0xA2AAu ||
           reg_word == 0xA2ABu || reg_word == 0xA2F8u || reg_word == 0xA2F9u;
}

template <typename Fn>
void WithHookDirectStream(u64 dcb_ptr, Fn&& fn) noexcept {
    if (!HookDirectVerify() || dcb_ptr == 0 || (dcb_ptr & 7u) != 0) {
        return;
    }
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    if (!ReadDcb(dcb_ptr, beginptr, endptr, cmdptr)) {
        return;
    }
    ObserveDcbRange(dcb_ptr, beginptr, endptr, cmdptr);
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    DcbStream* s = ctx->streams.Find(dcb_ptr);
    if (s == nullptr) {
        return;
    }
    if (!s->hook_direct) {
        s->hook_direct.reset(new HookDirectStream{});
    }
    fn(*s->hook_direct, *s, beginptr, endptr, cmdptr);
}

[[nodiscard]] inline bool ShouldBreakSpanOnReg(const DcbStream& stream, u32 reg_word,
                                                 u32 value) noexcept {
    if (!InPassRange(reg_word)) {
        return false;
    }
    if (stream.Has(reg_word) && stream.shadow.reg_array[reg_word] == value) {
        return false;
    }
    if (reg_word == 0xA08Eu && g_caps.color_write_mask && TmaskSpanEnabled() &&
        stream.Has(reg_word) &&
        (TmaskInPassEnabled() ||
         NonZeroColorTargetMask(stream.shadow.reg_array[reg_word]) ==
             NonZeroColorTargetMask(value))) {
        return false;
    }
    if (reg_word == 0xA000u && stream.Has(reg_word)) {
        const u32 before = stream.shadow.reg_array[reg_word];
        if (DbCtlFilterEnabled() && DbRenderControlKeepsPass(before, value)) {
            return false;
        }
        if (!DbCtlFilterEnabled() &&
            (before & kDbRenderControlPassMask) == (value & kDbRenderControlPassMask)) {
            return false;
        }
    }
    if (reg_word == 0xA08Fu && (DbCtlFilterEnabled() || SmaskInPassEnabled())) {
        return false;
    }
    return true;
}

void BindUnhashedSpansForSubmitInBuckets(u64 guest_dcb_addr, u32 dwords,
                                         u64 submit_stamp) noexcept {
    if (submit_stamp == 0 || guest_dcb_addr == 0 || dwords == 0 || g_spans == nullptr) {
        return;
    }
    const u64 end_addr = guest_dcb_addr + u64(dwords) * 4u;
    for (SpanBucket& bucket : *g_spans) {
        std::scoped_lock lock{bucket.mutex};
        for (std::size_t i = 0; i < bucket.spans.size(); ++i) {
            RecordedSpan& sp = bucket.spans[i];
            if (sp.bound_stamp != 0 || sp.packets_hash != 0 || sp.start_addr < guest_dcb_addr ||
                sp.start_addr + u64(sp.dwords) * 4u > end_addr) {
                continue;
            }
            bool newer_dup = false;
            for (std::size_t k = 0; k < bucket.spans.size(); ++k) {
                if (k != i && bucket.spans[k].bound_stamp == 0 &&
                    bucket.spans[k].packets_hash == 0 &&
                    bucket.spans[k].start_addr == sp.start_addr &&
                    bucket.spans[k].publish_seq > sp.publish_seq) {
                    newer_dup = true;
                    break;
                }
            }
            if (!newer_dup) {
                sp.bound_stamp = submit_stamp;
            }
        }
    }
}

template <bool UseRegRuns>
bool ConsumeAndWalkStreamImpl(GameThreadCtx& ctx, DcbStream& s, u64 dcb_ptr, u64 eff_begin,
                              u64 target_cmdptr, bool is_draw) noexcept {
    struct RunBuffers {
        std::array<BbGnmHle::RegRun, BbGnmHle::GnmHleDirectState::kInlineRuns> inline_runs;
        std::array<u32, BbGnmHle::GnmHleDirectState::kInlineWrites> inline_vals;
        u32 inline_run_count = 0u;
        u32 inline_val_count = 0u;
        std::vector<BbGnmHle::RegRun> overflow_runs;
        std::vector<u32> overflow_vals;
    };
    struct WriteBuffers {
        std::array<BbGnmHle::RegWrite, BbGnmHle::GnmHleDirectState::kInlineWrites> inline_buf;
        u32 inline_count = 0u;
        std::vector<BbGnmHle::RegWrite> overflow_buf;
    };
    std::conditional_t<UseRegRuns, RunBuffers, WriteBuffers> bufs;

    BbGnmHle::ConsumedDirectSlice slice{};
    bool zero_pm4 = false;
    if constexpr (UseRegRuns) {
        zero_pm4 = BbGnmHle::GnmHleDirectState::ConsumeDirectDeltaForStreamRuns(
            dcb_ptr, eff_begin, s.walk_cursor, target_cmdptr, is_draw, bufs.inline_runs.data(),
            static_cast<u32>(bufs.inline_runs.size()), bufs.inline_run_count, bufs.overflow_runs,
            bufs.inline_vals.data(), static_cast<u32>(bufs.inline_vals.size()),
            bufs.inline_val_count, bufs.overflow_vals, slice);
    } else {
        zero_pm4 = BbGnmHle::GnmHleDirectState::ConsumeDirectDeltaForStream(
            dcb_ptr, eff_begin, s.walk_cursor, target_cmdptr, is_draw, bufs.inline_buf.data(),
            static_cast<u32>(bufs.inline_buf.size()), bufs.inline_count, bufs.overflow_buf, slice);
    }

    const bool exact_gaps = HleExactGapsEnabled();
    if (!slice.hle_applied) {
        if (s.walk_cursor != target_cmdptr) {
            if (!exact_gaps) {
                ctx.build.dirty_fastpath.Reset();
            }
            if (HookDirectOn() && s.walk_cursor != 0 && target_cmdptr > s.walk_cursor) {
                ctx.hd_gap_bytes += (target_cmdptr - s.walk_cursor);
                ctx.hd_gap_packets += 1;
            }
            WalkToStream(ctx, s, target_cmdptr);
        }
        return zero_pm4 && !s.walk_lost;
    }

    // Phase 1: walk any unsynced raw PM4 prefix preceding the contiguous HLE window.
    if (slice.pm4_prefix_begin < slice.pm4_prefix_end) {
        if (!exact_gaps) {
            ctx.build.dirty_fastpath.Reset();
        }
        if (HookDirectOn() && s.walk_cursor != 0 && slice.pm4_prefix_end > s.walk_cursor) {
            ctx.hd_gap_bytes += (slice.pm4_prefix_end - s.walk_cursor);
            ctx.hd_gap_packets += 1;
        }
        WalkToStream(ctx, s, slice.pm4_prefix_end);
        if (s.walk_lost) {
            return false;
        }
    }

    // Phase 2: apply accumulated Direct HLE register writes without touching guest PM4 memory.
    if (s.walk_cursor == 0 || s.walk_cursor != slice.hle_begin) {
        if (&s == ctx.streams.active && s.walk_cursor != 0 && slice.hle_begin < s.walk_cursor) {
            CloseSpanPrimaryAware(ctx, CloseReason::Rollover);
        }
        s.walk_cursor = slice.hle_begin;
    }
    s.preamble.Clear();

    if (ctx.build.open && &s == ctx.streams.active) {
        if (ctx.build.committed_hash != 0 || ctx.build.pending_hash != 0 ||
            slice.hle_begin != ctx.build.span.start_addr + u64(ctx.build.pending_dwords) * 4u) {
            CloseSpanOtherPrimaryAware(ctx, OtherClose::NonContig);
        }
    }
    if (ctx.build.open && &s == ctx.streams.active) {
        const bool cs_breaks =
            (slice.delta_meta.dirty_groups & BbGnmHle::HleDirtyGroup::kCsShader) != 0u ||
            ((bb_cpu_deck_opt() == 0) &&
             (slice.delta_meta.dirty_groups & BbGnmHle::HleDirtyGroup::kCsUserData) != 0u);
        if (slice.delta_meta.has_predication || cs_breaks) {
            CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
        }
    }
    if (ctx.build.open && &s == ctx.streams.active && slice.delta_meta.extent_count != 0u) {
        for (u32 e = 0; e < slice.delta_meta.extent_count; ++e) {
            const auto& ext = slice.delta_meta.extents[e];
            const bool diff = (ext.is_db != 0u)
                                  ? StreamDbExtentDiffers(s, ext.raw_extent)
                                  : StreamCbExtentDiffers(s, ext.slot, ext.raw_extent);
            if (diff) {
                CloseSpanPrimaryAware(ctx, CloseReason::BreaksReg);
                break;
            }
        }
    }

    HookDirectStateView view = MakeStreamView(
        s, (ctx.build.open && &s == ctx.streams.active) ? &ctx.build.delta : nullptr);
    const auto breaks_span_word = [&](u32 reg_word, u32 val) noexcept {
        if (ShouldBreakSpanOnReg(s, reg_word, val)) {
            return true;
        }
        // Match IsNoopSetDepthRenderTarget: DB_HTILE_SURFACE (0xA00F) and
        // PA_SU_POLY_OFFSET_DB_FMT_CNTL (0xA2AF) also break an open span when changed.
        if (slice.delta_meta.db_dirty && (reg_word == 0xA00Fu || reg_word == 0xA2AFu)) {
            return !s.Has(reg_word) || s.shadow.reg_array[reg_word] != val;
        }
        return false;
    };

    const auto refresh_delta = [&]() noexcept {
        view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0)
                         ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin)
                         : nullptr;
    };
    const auto apply_cs_sh_word = [&](u32 word, u32 val) noexcept {
        if (ctx.build.open && &s == ctx.streams.active && (bb_cpu_deck_opt() == 0)) {
            CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
            refresh_delta();
        }
        s.MarkDirtyPm4Range(word, 1u);
        s.shadow.reg_array[word] = val;
        if (view.delta != nullptr && word < 0x2E50u) {
            view.delta->RecordWrite(word, val, true);
        }
    };
    const auto post_apply_range = [&](u32 word, u32 run) noexcept {
        if (word <= 0xA204u && 0xA204u < word + run) {
            s.last_clip_space = static_cast<u8>((s.shadow.reg_array[0xA204u] >> 19) & 1u);
            s.has_clip_space = true;
        }
        if (view.delta != nullptr &&
            ((word <= BbCp::Reg::VgtDmaBaseHi && BbCp::Reg::VgtDmaBaseHi < word + run) ||
             (word <= BbCp::Reg::VgtDmaBase && BbCp::Reg::VgtDmaBase < word + run))) {
            view.delta->NoteIndexBase(s.shadow.index_base_address.Address<u64>());
        }
    };
    const auto apply_special_op = [&](u16 op, u32 val, bool has_next, u16 next_op,
                                      u32 next_val) noexcept -> u32 {
        switch (op) {
        case BbGnmHle::RegOp::kIndexBaseLo:
            if (has_next && next_op == BbGnmHle::RegOp::kVgtDmaBaseHiByte) {
                const u64 ib_addr =
                    static_cast<u64>(val) | (static_cast<u64>(next_val & 0xFFu) << 32);
                s.ib_declared_indices = 0;
                ApplyHookSetIndexBuffer(view, ib_addr);
                return 2u;
            }
            ApplyHookWriteReg(view, BbCp::Reg::VgtDmaBase, val);
            if (view.delta != nullptr) {
                view.delta->NoteIndexBase(s.shadow.index_base_address.Address<u64>());
            }
            return 1u;
        case BbGnmHle::RegOp::kVgtDmaBaseHiByte: {
            const u32 hi =
                (s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) | (val & 0xFFu);
            s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] = hi;
            s.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 1u);
            if (view.delta != nullptr) {
                view.delta->RecordWrite(BbCp::Reg::VgtDmaBaseHi, hi);
                view.delta->NoteIndexBase(s.shadow.index_base_address.Address<u64>());
            }
            return 1u;
        }
        case BbGnmHle::RegOp::kIndexType:
            ApplyHookSetIndexSize(view, val);
            return 1u;
        case BbGnmHle::RegOp::kNumInstances:
            ApplyHookSetNumInstances(view, val);
            return 1u;
        case BbGnmHle::RegOp::kStreamoutFlush: {
            s.MarkDirtyPm4Range(BbCp::Reg::CpStrmoutCntl, 1u);
            const u32 v = s.shadow.reg_array[BbCp::Reg::CpStrmoutCntl] | 1u;
            s.shadow.reg_array[BbCp::Reg::CpStrmoutCntl] = v;
            if (view.delta != nullptr) {
                view.delta->RecordWrite(BbCp::Reg::CpStrmoutCntl, v);
                view.delta->NoteStrmoutFlush();
            }
            return 1u;
        }
        default:
            return 1u;
        }
    };

    if constexpr (UseRegRuns) {
        const BbGnmHle::RegRun* const runs =
            bufs.overflow_runs.empty() ? bufs.inline_runs.data() : bufs.overflow_runs.data();
        const std::size_t run_count =
            bufs.overflow_runs.empty() ? static_cast<std::size_t>(bufs.inline_run_count)
                                       : bufs.overflow_runs.size();
        const u32* const vals =
            bufs.overflow_vals.empty() ? bufs.inline_vals.data() : bufs.overflow_vals.data();
        std::size_t idx = 0;
        while (idx < run_count) {
            const BbGnmHle::RegRun r = runs[idx];
            if (r.start_reg < BbGnmHle::RegOp::kLimitPm4Word) [[likely]] {
                u32 cur_word = r.start_reg;
                u32 rem = r.count;
                const u32* cur_vals = vals + r.value_offset;
                while (rem > 0u) {
                    if (cur_word >= 0x2E00u && cur_word < 0x2E80u) {
                        apply_cs_sh_word(cur_word, cur_vals[0]);
                        ++cur_word;
                        ++cur_vals;
                        --rem;
                        continue;
                    }
                    const bool span_active = (ctx.build.open && &s == ctx.streams.active);
                    if (span_active && breaks_span_word(cur_word, cur_vals[0])) {
                        CloseSpanPrimaryAware(ctx, CloseReason::BreaksReg);
                        refresh_delta();
                    }
                    const bool still_active = (ctx.build.open && &s == ctx.streams.active);
                    u32 sub_run = 1u;
                    if (!still_active && !(cur_word < 0x2E80u && cur_word + rem > 0x2E00u)) {
                        sub_run = rem;
                    } else {
                        while (sub_run < rem) {
                            const u32 next_word = cur_word + sub_run;
                            if (next_word >= 0x2E00u && next_word < 0x2E80u) {
                                break;
                            }
                            if (still_active && breaks_span_word(next_word, cur_vals[sub_run])) {
                                break;
                            }
                            ++sub_run;
                        }
                    }
                    ApplyHookWriteRegRange(view, cur_word, sub_run, cur_vals);
                    post_apply_range(cur_word, sub_run);
                    cur_word += sub_run;
                    cur_vals += sub_run;
                    rem -= sub_run;
                }
                ++idx;
                continue;
            }
            const bool has_next = (idx + 1u) < run_count;
            const u16 next_op = has_next ? runs[idx + 1u].start_reg : 0u;
            const u32 next_val = has_next ? vals[runs[idx + 1u].value_offset] : 0u;
            idx += apply_special_op(r.start_reg, vals[r.value_offset], has_next, next_op, next_val);
        }
    } else {
        const BbGnmHle::RegWrite* const writes =
            bufs.overflow_buf.empty() ? bufs.inline_buf.data() : bufs.overflow_buf.data();
        const std::size_t write_count =
            bufs.overflow_buf.empty() ? static_cast<std::size_t>(bufs.inline_count)
                                      : bufs.overflow_buf.size();
        std::array<u32, 32> batch_vals{};
        std::size_t idx = 0;
        while (idx < write_count) {
            const BbGnmHle::RegWrite w = writes[idx];
            if (w.reg_offset < BbGnmHle::RegOp::kLimitPm4Word) [[likely]] {
                const u32 word = w.reg_offset;
                if (word >= 0x2E00u && word < 0x2E80u) {
                    apply_cs_sh_word(word, w.value);
                    ++idx;
                    continue;
                }
                if (ctx.build.open && &s == ctx.streams.active && breaks_span_word(word, w.value)) {
                    CloseSpanPrimaryAware(ctx, CloseReason::BreaksReg);
                    refresh_delta();
                }
                batch_vals[0] = w.value;
                u32 run = 1u;
                while (run < batch_vals.size() && (idx + run) < write_count) {
                    const BbGnmHle::RegWrite nw = writes[idx + run];
                    const u32 next_word = word + run;
                    if (nw.reg_offset != next_word ||
                        (next_word >= 0x2E00u && next_word < 0x2E80u)) {
                        break;
                    }
                    if (ctx.build.open && &s == ctx.streams.active &&
                        breaks_span_word(next_word, nw.value)) {
                        break;
                    }
                    batch_vals[run++] = nw.value;
                }
                ApplyHookWriteRegRange(view, word, run, batch_vals.data());
                post_apply_range(word, run);
                idx += run;
                continue;
            }
            const bool has_next = (idx + 1u) < write_count;
            const u16 next_op = has_next ? writes[idx + 1u].reg_offset : 0u;
            const u32 next_val = has_next ? writes[idx + 1u].value : 0u;
            idx += apply_special_op(w.reg_offset, w.value, has_next, next_op, next_val);
        }
    }

    if (slice.delta_meta.has_predication) {
        s.predicated = slice.delta_meta.predicated;
    }
    for (u32 e = 0; e < slice.delta_meta.extent_count; ++e) {
        const auto& ext = slice.delta_meta.extents[e];
        if (ext.is_db != 0u) {
            NoteStreamDbExtent(s, ext.raw_extent);
        } else {
            NoteStreamCbExtent(s, ext.slot, ext.raw_extent);
        }
    }
    if (view.delta != nullptr) {
        if (slice.delta_meta.has_target_hint_reg) {
            view.delta->NoteTargetHintReg();
        }
        for (u32 e = 0; e < slice.delta_meta.extent_count; ++e) {
            const auto& ext = slice.delta_meta.extents[e];
            view.delta->NoteExtentHint(BbCp::ZeroCp::SpanZeroCpExtentHint{
                .slot = ext.slot,
                .is_db = ext.is_db,
                .reserved = 0u,
                .raw_extent = ext.raw_extent,
            });
        }
    }
    if (ctx.build.open && &s == ctx.streams.active && slice.hle_end >= slice.hle_begin) {
        ctx.build.pending_dwords += static_cast<u32>((slice.hle_end - slice.hle_begin) / 4u);
    }
    s.ClearLastDrawDedup();
    s.walk_cursor = slice.hle_end;
    if (HookDirectOn() && slice.hle_end > slice.hle_begin) {
        ctx.hd_covered_bytes += (slice.hle_end - slice.hle_begin);
    }

    // Phase 3: walk only the narrow raw PM4 fallback tail [pm4_fallback_begin .. pm4_fallback_end).
    if (slice.pm4_fallback_begin < slice.pm4_fallback_end) {
        if (HookDirectOn()) {
            ctx.hd_gap_bytes += (slice.pm4_fallback_end - slice.pm4_fallback_begin);
            ctx.hd_gap_packets += 1;
        }
        WalkToStream(ctx, s, slice.pm4_fallback_end);
    }
    return zero_pm4 && !s.walk_lost;
}

bool ConsumeAndWalkStream(GameThreadCtx& ctx, DcbStream& s, u64 dcb_ptr, u64 beginptr,
                          u64 target_cmdptr, bool is_draw,
                          bool force_hle_for_test = false) noexcept {
    if (target_cmdptr == 0) {
        return false;
    }
    if ((!force_hle_for_test && !DirectHleActive()) || dcb_ptr == 0 ||
        dcb_ptr >= kImportedStreamKeyBase || BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        const bool exact = (!s.walk_lost && s.walk_cursor == target_cmdptr);
        if (!exact && !s.walk_lost) {
            ctx.build.dirty_fastpath.Reset();
            if (HookDirectOn() && s.walk_cursor != 0 && target_cmdptr > s.walk_cursor) {
                ctx.hd_gap_bytes += (target_cmdptr - s.walk_cursor);
                ctx.hd_gap_packets += 1;
            }
            WalkToStream(ctx, s, target_cmdptr);
        }
        return exact && !s.walk_lost;
    }

    const u64 eff_begin = (beginptr != 0u) ? beginptr : s.walk_begin;
    if (s.walk_lost) {
        BbGnmHle::GnmHleDirectState::NoteRangeConsumed(dcb_ptr, eff_begin, target_cmdptr);
        if (!is_draw) {
            WalkToStream(ctx, s, target_cmdptr);
        }
        return false;
    }

    if (BbGnmHle::GnmHleRegRunsEnabled()) [[likely]] {
        return ConsumeAndWalkStreamImpl<true>(ctx, s, dcb_ptr, eff_begin, target_cmdptr, is_draw);
    }
    return ConsumeAndWalkStreamImpl<false>(ctx, s, dcb_ptr, eff_begin, target_cmdptr, is_draw);
}

template <typename CheckBreakFn, typename ApplyFn, typename HdVerifyFn>
void WithRawCmdbufDirect(u64 raw_handle, u32 packet_bytes, u32 hook_id, bool passive_only,
                         bool is_reset_packet, CheckBreakFn&& check_break, ApplyFn&& apply_fn,
                         HdVerifyFn&& hd_verify_fn) noexcept {
    const u64 ptr = BbCp::GnmDirect::UnpackRawCmdbuf(raw_handle);
    if (ptr == 0 || (ptr & 3u) != 0) {
        return;
    }
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || !ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    if (HookDirectOn()) {
        DcbStream* const active = ctx->streams.active;
        if (active != nullptr && !active->walk_lost && active->walk_begin != 0 &&
            ptr >= active->walk_begin && ptr < active->walk_cursor) {
            // Dual-entry fast skip: `libSceGnm` entry hook already applied this exact call and
            // moved `walk_cursor` past `ptr`; avoid locking `ctx_mutex` or double-applying.
            return;
        }
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    // `passive_only` (`Marker`, `CsShader`): never create a synthetic `kImportedStreamKeyBase`
    // stream or hijack `ctx->streams.active` when called on an untracked async compute buffer.
    DcbStream* const s = ResolveAddrStream(*ctx, ptr, passive_only);
    if (s == nullptr) {
        return;
    }
    if (s->walk_begin != 0 && ptr >= s->walk_begin && ptr < s->walk_cursor) {
        return;
    }
    if (!HookDirectEnabled() && !HookDirectVerify()) {
        if (is_reset_packet) {
            if (s == ctx->streams.active) {
                CloseSpanPrimaryAware(*ctx, CloseReason::ClearState);
            }
            s->preamble.Clear();
            s->walk_lost = false;
            s->MarkAllDirty();
        } else {
            WalkToStream(*ctx, *s, ptr);
        }
        return;
    }

    // Verification modes keep `s` on the pure PM4 `WalkTo` oracle while `HookDirectVerify` also
    // feeds `s->hook_direct` so direct HLE helpers are continuously verified against `WalkTo`.
    if (VerifyMode() || HookDirectVerify()) {
        WalkToStream(*ctx, *s, ptr);
        if (HookDirectVerify() && s->dcb < kImportedStreamKeyBase) {
            if (!s->hook_direct) {
                s->hook_direct.reset(new HookDirectStream{});
            }
            if (s->hook_direct->expected_next_cmdptr <= ptr) {
                hd_verify_fn(*s->hook_direct, *s, s->walk_begin, s->walk_end, ptr);
            }
        }
        if (packet_bytes != 0 && (s->walk_end == 0 || ptr + packet_bytes <= s->walk_end)) {
            WalkToStream(*ctx, *s, ptr + packet_bytes);
        }
        return;
    }

    if (s->walk_cursor != ptr) {
        if (HookDirectOn() && s->walk_cursor != 0 && ptr > s->walk_cursor) {
            ctx->hd_gap_bytes += (ptr - s->walk_cursor);
            ctx->hd_gap_packets += 1;
        }
        WalkToStream(*ctx, *s, ptr);
    }
    if (s->walk_lost && !is_reset_packet) {
        s->last_hook_id = hook_id;
        return;
    }
    if (packet_bytes == 0 ||
        (s->dcb < kImportedStreamKeyBase && s->walk_end != 0 && ptr + packet_bytes > s->walk_end)) {
        s->last_hook_id = hook_id;
        return;
    }
    if (!HookDirectOn() && RangeSkipEnabled() &&
        !(ctx->build.open && s == ctx->streams.active)) {
        // Pre-span preamble capture under `BB_GAME_VK_DIRECT_RANGE_SKIP=1`: delegate to
        // `WalkToStream` so `s->preamble` records exact packet boundaries and writes.
        WalkToStream(*ctx, *s, ptr + packet_bytes);
        s->last_hook_id = hook_id;
        return;
    }

    check_break(*s, *ctx);

    if (ctx->build.open && s == ctx->streams.active) {
        if (ptr != ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
            CloseSpanOtherPrimaryAware(*ctx, OtherClose::NonContig);
            s->preamble.Clear();
        } else {
            const u32 dwords = packet_bytes / 4u;
            if (!HookDirectOn() || ctx->build.committed_hash != 0) {
                ctx->build.pending_hash = HashPacketDwordsStep(
                    ctx->build.pending_hash, reinterpret_cast<const u32*>(ptr), dwords);
            }
            ctx->build.pending_dwords += dwords;
        }
    }

    SpanDeltaTracker* const delta =
        (ctx->build.open && s == ctx->streams.active) ? &ctx->build.delta : nullptr;
    HookDirectStateView view = MakeStreamView(*s, delta);
    apply_fn(view, *s, *ctx);

    s->ClearLastDrawDedup();
    s->walk_cursor = ptr + packet_bytes;
    if (s->dcb >= kImportedStreamKeyBase && s->walk_end < s->walk_cursor) {
        s->walk_end = s->walk_cursor;
    }
    s->last_hook_id = hook_id;
    if (HookDirectOn()) {
        ctx->hd_covered_bytes += packet_bytes;
        if (ctx->hd_covered_bytes >= 65536) {
            FlushHookDirectThreadCounters(*ctx);
        }
    }
}

template <typename Fn>
void WithHookDirectOn(u64 dcb_ptr, u32 packet_bytes, u32 hook_id, bool potential_span_break,
                      Fn&& fn, bool passive_when_inactive = false,
                      bool elide_packet = true) noexcept {
    if (dcb_ptr == 0 || BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr) || (dcb_ptr & 7u) != 0) {
        return;
    }
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || !ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    if (!ReadDcb(dcb_ptr, beginptr, endptr, cmdptr) || cmdptr == 0) {
        return;
    }
    if (ctx->build.open && ctx->build.committed_hash != 0) {
        if (potential_span_break && (hook_id == 0x10738B0u || hook_id == 0x10739B0u)) {
            CloseDcbSpan(dcb_ptr);
        } else {
            ObserveDcbRange(dcb_ptr, beginptr, endptr, cmdptr);
        }
        return;
    }
    DcbStream* const active = ctx->streams.active;
    if (active == nullptr || active->dcb != dcb_ptr) {
        // Never switch `active` away from an open graphics span on another DCB, and never let a
        // compute-only hook (`passive_when_inactive` or `0x108*`) activate a ComputeCommandBuffer.
        if ((active != nullptr && ctx->build.open) || passive_when_inactive ||
            (hook_id & 0xFFF0000u) == 0x1080000u) {
            ObserveDcbRange(dcb_ptr, beginptr, endptr, cmdptr);
            return;
        }
    }
    // Lock-free fast-path for non-span-breaking state setters on the owner thread.
    DcbStream* s_fast = active;
    if (s_fast != nullptr && s_fast->dcb == dcb_ptr && !s_fast->walk_lost &&
        s_fast->walk_begin == beginptr && s_fast->walk_cursor == cmdptr && packet_bytes != 0 &&
        (endptr == 0 || cmdptr + packet_bytes <= endptr) &&
        !(potential_span_break && ctx->build.open && s_fast == active) &&
        !ctx->fast_lock.test_and_set(std::memory_order_acquire)) {
        if (ctx->live.load(std::memory_order_relaxed) && ctx->streams.active == s_fast &&
            s_fast->dcb == dcb_ptr && !s_fast->walk_lost && s_fast->walk_begin == beginptr &&
            s_fast->walk_cursor == cmdptr &&
            !(potential_span_break && ctx->build.open)) {
            ExtendStreamEnd(*s_fast, endptr);
            const bool capture_elide_fast =
                elide_packet && !ctx->build.open && BbCp::ZeroCp::ZeroCpElideSegmentsEnabled();
            if (!elide_packet && !ctx->build.open) {
                SealStreamElidedTracker(*s_fast);
            }
            if (capture_elide_fast && hook_id == 0x10728D0u) {
                // Seal any preceding elided segment before CLEAR_STATE so NoteClearState()
                // never wipes prior compute SH deltas (0x2E00..0x2E4F).
                SealStreamElidedTracker(*s_fast);
            }
            SpanDeltaTracker* const delta =
                ctx->build.open
                    ? &ctx->build.delta
                    : (capture_elide_fast
                           ? EnsureElidedTracker(*s_fast).PreparePacket(cmdptr, s_fast->walk_begin)
                           : nullptr);
            HookDirectStateView view = MakeStreamView(*s_fast, delta);
            if (capture_elide_fast && hook_id == 0x10728D0u) {
                EnsureElidedTracker(*s_fast).NoteClearState();
            }
            fn(view, *s_fast, *ctx, beginptr, endptr, cmdptr, false);
            if (ctx->build.open &&
                cmdptr == ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
                ctx->build.pending_dwords += packet_bytes / 4;
            } else if (!ctx->build.open && capture_elide_fast) {
                EnsureElidedTracker(*s_fast).AdvanceEnd(cmdptr, packet_bytes);
            }
            s_fast->ClearLastDrawDedup();
            s_fast->walk_cursor = cmdptr + packet_bytes;
            s_fast->last_hook_id = hook_id;
            ctx->hd_covered_bytes += packet_bytes;
            ctx->fast_lock.clear(std::memory_order_release);
            return;
        }
        ctx->fast_lock.clear(std::memory_order_release);
    }

    // Slow path: first DCB activation, idle DCB switch, gap-fallback, chunk rollover, or potential
    // span-break on the active Gfx DCB.
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    if (ctx->streams.active != nullptr && ctx->streams.active->dcb != dcb_ptr && ctx->build.open) {
        return;
    }
    DcbStream& s = PrepareDcbStream(*ctx, dcb_ptr, beginptr, endptr, cmdptr);
    if (s.walk_cursor != cmdptr) {
        if (s.walk_cursor != 0 && cmdptr > s.walk_cursor) {
            ctx->hd_gap_bytes += (cmdptr - s.walk_cursor);
            ctx->hd_gap_packets += 1;
        }
        SealStreamElidedTracker(s);
        WalkToStream(*ctx, s, cmdptr);
        if (!HookDirectOn()) {
            return;
        }
    }
    // If `WalkToStream` across an inline gap decoded an unhooked draw and opened a hashed span
    // (`committed_hash != 0`), leave `walk_cursor` at `cmdptr` so `WalkTo` hashes the upcoming
    // packet rather than advancing `pending_dwords` without updating `pending_hash`.
    if (ctx->build.open && &s == ctx->streams.active && ctx->build.committed_hash != 0) {
        s.last_hook_id = hook_id;
        return;
    }
    if (s.walk_lost && hook_id != 0x10728D0u) {
        s.last_hook_id = hook_id;
        return;
    }
    if (packet_bytes == 0 || (endptr != 0 && cmdptr + packet_bytes > endptr)) {
        // Variable-size packet (e.g. setHsShader) or rollover: leave walk_cursor at cmdptr so
        // the next hook/draw/submit walks this 1 packet via WalkTo (or `gnm_commands` handles it).
        if (potential_span_break && ctx->build.open && &s == ctx->streams.active &&
            (hook_id == 0x10738B0u || hook_id == 0x10739B0u)) {
            CloseSpanPrimaryAware(*ctx, CloseReason::CloseHook);
        }
        s.last_hook_id = hook_id;
        return;
    }
    if (!elide_packet) {
        SealStreamElidedTracker(s);
    }
    const bool was_open_before_fn = (ctx->build.open && &s == ctx->streams.active);
    const bool elide_seg_on = elide_packet && BbCp::ZeroCp::ZeroCpElideSegmentsEnabled();
    if (!was_open_before_fn && elide_seg_on && hook_id == 0x10728D0u) {
        SealStreamElidedTracker(s);
    }
    SpanDeltaTracker* const delta =
        was_open_before_fn
            ? &ctx->build.delta
            : (elide_seg_on ? EnsureElidedTracker(s).PreparePacket(cmdptr, s.walk_begin) : nullptr);
    HookDirectStateView view = MakeStreamView(s, delta);
    if (!was_open_before_fn && elide_seg_on && hook_id == 0x10728D0u) {
        EnsureElidedTracker(s).NoteClearState();
    }
    fn(view, s, *ctx, beginptr, endptr, cmdptr, true);
    if (ctx->build.open && &s == ctx->streams.active) {
        if (cmdptr == ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
            ctx->build.pending_dwords += packet_bytes / 4;
        } else {
            CloseSpanOtherPrimaryAware(*ctx, OtherClose::NonContig);
            s.preamble.Clear();
        }
    } else if (elide_seg_on) {
        EnsureElidedTracker(s).AdvanceEnd(cmdptr, packet_bytes);
    }
    s.ClearLastDrawDedup();
    s.walk_cursor = cmdptr + packet_bytes;
    s.last_hook_id = hook_id;
    ctx->hd_covered_bytes += packet_bytes;
    if (ctx->hd_covered_bytes >= 65536) {
        FlushHookDirectThreadCounters(*ctx);
        if (!HookDirectOn() && ctx->build.open && ctx->build.committed_hash == 0) {
            CloseSpanPrimaryAware(*ctx, CloseReason::CloseHook);
        }
    }
}

} // namespace

bool ConsumeHleStreamForTest(DcbStream& s, SpanDeltaTracker& out_delta, bool& span_open, u64 dcb_ptr,
                             u64 eff_begin, u64 target_cmdptr, bool is_draw) noexcept {
    auto ctx = std::make_unique<GameThreadCtx>();
    ctx->streams.active = &s;
    ctx->build.open = span_open;
    if (span_open) {
        ctx->build.span.start_addr = s.walk_cursor;
        ctx->build.pending_dwords = 0u;
        ctx->build.committed_hash = 0u;
        ctx->build.pending_hash = 0u;
        ctx->build.delta = std::move(out_delta);
    }
    const bool ok =
        ConsumeAndWalkStream(*ctx, s, dcb_ptr, eff_begin, target_cmdptr, is_draw, true);
    span_open = ctx->build.open;
    out_delta = std::move(ctx->build.delta);
    return ok;
}

void SetHleExactGapsForTest(int override_mode) noexcept {
    g_hle_exact_gaps_override.store(override_mode, std::memory_order_relaxed);
}

bool ConsumeHleStreamExactGapTest(DcbStream& s, SpanDeltaTracker& out_delta, bool& span_open,
                                 bool& dirty_fp_valid, u64 dcb_ptr, u64 eff_begin,
                                 u64 target_cmdptr, bool is_draw) noexcept {
    auto ctx = std::make_unique<GameThreadCtx>();
    ctx->streams.active = &s;
    ctx->build.open = span_open;
    ctx->build.dirty_fastpath.key.valid = dirty_fp_valid;
    if (span_open) {
        ctx->build.span.start_addr = s.walk_cursor;
        ctx->build.pending_dwords = 0u;
        ctx->build.committed_hash = 0u;
        ctx->build.pending_hash = 0u;
        ctx->build.delta = std::move(out_delta);
    }
    const bool ok =
        ConsumeAndWalkStream(*ctx, s, dcb_ptr, eff_begin, target_cmdptr, is_draw, true);
    span_open = ctx->build.open;
    dirty_fp_valid = ctx->build.dirty_fastpath.key.valid;
    out_delta = std::move(ctx->build.delta);
    return ok;
}

void ObserveHookSetReg(u64 dcb_ptr, u32 packet_bytes, u32 reg_word, u32 value,
                       u32 hook_id) noexcept {
    const bool may_break = IsPotentialSpanBreakReg(reg_word);
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, packet_bytes, hook_id, false, false,
            [&](DcbStream& s, GameThreadCtx& ctx) {
                if (may_break && ctx.build.open && &s == ctx.streams.active &&
                    ShouldBreakSpanOnReg(s, reg_word, value)) {
                    CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                }
            },
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookWriteReg(view, reg_word, value);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectWriteReg(hd, b, e, c, packet_bytes, reg_word, value, &s, hook_id);
            });
        return;
    }
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, packet_bytes, hook_id, may_break,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64,
                             u64, u64, bool locked) {
                             if (locked && may_break && ctx.build.open &&
                                 &s == ctx.streams.active &&
                                 ShouldBreakSpanOnReg(s, reg_word, value)) {
                                 CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                                 view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                             }
                             ApplyHookWriteReg(view, reg_word, value);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteReg(hd, b, e, c, packet_bytes, reg_word, value, &s, hook_id);
    });
}

void ObserveHookSetRegPair(u64 dcb_ptr, u32 packet_bytes, u32 first_word, u32 v0, u32 v1,
                           u32 hook_id) noexcept {
    const u32 vals[2] = {v0, v1};
    if (HookDirectOn()) {
        const bool may_break =
            IsPotentialSpanBreakReg(first_word) || IsPotentialSpanBreakReg(first_word + 1);
        WithHookDirectOn(dcb_ptr, packet_bytes, hook_id, may_break,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64,
                             u64, u64, bool locked) {
                             if (locked && may_break && ctx.build.open &&
                                 &s == ctx.streams.active &&
                                 (ShouldBreakSpanOnReg(s, first_word, v0) ||
                                  ShouldBreakSpanOnReg(s, first_word + 1, v1))) {
                                 CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                                 view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                             }
                             ApplyHookWriteRegRange(view, first_word, 2, vals);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteRegRange(hd, b, e, c, packet_bytes, first_word, 2, vals, &s, hook_id);
    });
}

void ObserveHookSetBlendColor(u64 dcb_ptr, u32 r, u32 g, u32 b, u32 a) noexcept {
    const u32 vals[4] = {r, g, b, a};
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 24u, 0x1073100u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookWriteRegRange(view, 0xA105u, 4, vals); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 beg, u64 end,
                                      u64 cmd) {
        HookDirectWriteRegRange(hd, beg, end, cmd, 24u, 0xA105u, 4, vals, &s, 0x1073100u);
    });
}

void ObserveHookSetUserData(u64 dcb_ptr, u32 packet_bytes, u32 stage, u32 start_slot, u32 count,
                            const u32* values, u32 hook_id) noexcept {
    if (HookDirectOn()) {
        const bool cs_stage = (stage == 0u && hook_id != 0x1075000u);
        const bool may_break = cs_stage && (bb_cpu_deck_opt() == 0);
        WithHookDirectOn(
            dcb_ptr, packet_bytes, hook_id, may_break,
            [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64, u64,
                bool locked) {
                if (locked && may_break && ctx.build.open && &s == ctx.streams.active) {
                    CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                    view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                }
                ApplyHookWriteUserData(view, stage, start_slot, count, values, hook_id);
            },
            /*passive_when_inactive=*/cs_stage);
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteUserData(hd, b, e, c, packet_bytes, stage, start_slot, count, values, &s,
                                hook_id);
    });
}

void ObserveHookSetPointerInUserData(u64 dcb_ptr, u32 stage, u32 start_slot, u64 ptr) noexcept {
    const u32 vals[2] = {u32(ptr), u32(ptr >> 32)};
    if (HookDirectOn()) {
        const bool cs_stage = (stage == 0u);
        const bool may_break = cs_stage && (bb_cpu_deck_opt() == 0);
        WithHookDirectOn(
            dcb_ptr, 16u, 0x1076390u, may_break,
            [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64, u64,
                bool locked) {
                if (locked && may_break && ctx.build.open && &s == ctx.streams.active) {
                    CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                    view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                }
                ApplyHookWriteUserData(view, stage, start_slot, 2, vals, 0x1076390u);
            },
            /*passive_when_inactive=*/cs_stage);
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectWriteUserData(hd, b, e, c, 16u, stage, start_slot, 2, vals, &s, 0x1076390u);
    });
}

void ObserveHookSetVsShader(u64 dcb_ptr, const u32* vs_regs, u32 modifier, bool update) noexcept {
    const u32 kBytes = VsShaderPacketBytes(vs_regs, modifier);
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x1075480u, false, false,
            [](DcbStream&, GameThreadCtx&) {},
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetVsShader(view, vs_regs, modifier, update);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetVsShader(hd, b, e, c, vs_regs, modifier, update, &s);
            });
        return;
    }
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, kBytes, 0x1075480u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetVsShader(view, vs_regs, modifier, update); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetVsShader(hd, b, e, c, vs_regs, modifier, update, &s);
    });
}

void ObserveHookSetEmbeddedVsShader(u64 dcb_ptr, const u32* vs_regs) noexcept {
    const u32 kBytes = EmbeddedVsShaderPacketBytes(vs_regs);
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x1075481u, false, false,
            [](DcbStream&, GameThreadCtx&) {},
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetEmbeddedVsShader(view, vs_regs);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetEmbeddedVsShader(hd, b, e, c, vs_regs, &s);
            });
    }
}

void ObserveHookSetPsShader(u64 dcb_ptr, const u32* ps_regs, bool update, bool sdk350,
                            u32 packet_bytes) noexcept {
    const u32 kBytes = PsShaderPacketBytes(ps_regs, packet_bytes);
    const bool writes_smask = (ps_regs == nullptr && sdk350) || (ps_regs != nullptr && !update);
    const bool may_break =
        writes_smask && !(DbCtlFilterEnabled() || SmaskInPassEnabled());
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x10753C0u, false, false,
            [&](DcbStream& s, GameThreadCtx& ctx) {
                if (may_break && ctx.build.open && &s == ctx.streams.active) {
                    const u32 new_smask = ps_regs == nullptr ? 0xFu : ps_regs[11];
                    if (ShouldBreakSpanOnReg(s, 0xA08Fu, new_smask)) {
                        CloseSpanPrimaryAware(ctx, CloseReason::BreaksReg);
                    }
                }
            },
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetPsShader(view, ps_regs, sdk350, update);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetPsShader(hd, b, e, c, ps_regs, update, sdk350, packet_bytes, &s);
            });
        return;
    }
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, kBytes, 0x10753C0u, may_break,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64,
                             u64, bool locked) {
                             if (locked && may_break && ctx.build.open && &s == ctx.streams.active) {
                                 const u32 new_smask = ps_regs == nullptr ? 0xFu : ps_regs[11];
                                 if (ShouldBreakSpanOnReg(s, 0xA08Fu, new_smask)) {
                                     CloseSpanPrimaryAware(ctx, CloseReason::BreaksReg);
                                     view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                                 }
                             }
                             ApplyHookSetPsShader(view, ps_regs, sdk350, update);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetPsShader(hd, b, e, c, ps_regs, update, sdk350, packet_bytes, &s);
    });
}

void ObserveHookSetEmbeddedPsShader(u64 dcb_ptr, const u32* ps_regs, u32 packet_bytes) noexcept {
    const u32 kBytes = EmbeddedPsShaderPacketBytes(ps_regs, packet_bytes);
    const bool may_break =
        ps_regs != nullptr && !(DbCtlFilterEnabled() || SmaskInPassEnabled());
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x10753C1u, false, false,
            [&](DcbStream& s, GameThreadCtx& ctx) {
                if (may_break && ctx.build.open && &s == ctx.streams.active &&
                    ShouldBreakSpanOnReg(s, 0xA08Fu, ps_regs[11])) {
                    CloseSpanPrimaryAware(ctx, CloseReason::BreaksReg);
                }
            },
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetEmbeddedPsShader(view, ps_regs);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetEmbeddedPsShader(hd, b, e, c, ps_regs, packet_bytes, &s);
            });
    }
}

void ObserveHookSetLsShader(u64 dcb_ptr, const u32* ls_regs, u32 modifier) noexcept {
    const u32 kBytes = LsShaderPacketBytes(ls_regs, modifier);
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x10757D0u, false, false,
            [](DcbStream&, GameThreadCtx&) {},
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetLsShader(view, ls_regs, modifier);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetLsShader(hd, b, e, c, ls_regs, modifier, &s);
            });
        return;
    }
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, kBytes, 0x10757D0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetLsShader(view, ls_regs, modifier); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetLsShader(hd, b, e, c, ls_regs, modifier, &s);
    });
}

void ObserveHookSetEsShader(u64 dcb_ptr, const u32* es_regs, u32 modifier) noexcept {
    const u32 kBytes = EsShaderPacketBytes(es_regs, modifier);
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x1075560u, false, false,
            [](DcbStream&, GameThreadCtx&) {},
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetEsShader(view, es_regs, modifier);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetEsShader(hd, b, e, c, es_regs, modifier, &s);
            });
        return;
    }
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, kBytes, 0x1075560u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetEsShader(view, es_regs, modifier); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetEsShader(hd, b, e, c, es_regs, modifier, &s);
    });
}

void ObserveHookSetHsShader(u64 dcb_ptr, const u32* hs_regs, u32 ls_hs_config,
                            bool update) noexcept {
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        const u32 kBytes = HsShaderPacketBytes(hs_regs);
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x10755D0u, false, false,
            [](DcbStream&, GameThreadCtx&) {},
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetHsShader(view, hs_regs, ls_hs_config, update);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetHsShader(hd, b, e, c, hs_regs, ls_hs_config, update, &s, true);
            });
        return;
    }
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 0u, 0x10755D0u, false,
                         [&](HookDirectStateView&, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {});
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetHsShader(hd, b, e, c, hs_regs, ls_hs_config, update, &s, false);
    });
}

void ObserveHookSetGsShader(u64 dcb_ptr, const u32* gs_regs, bool update) noexcept {
    const u32 kBytes = GsShaderPacketBytes(gs_regs);
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        WithRawCmdbufDirect(
            dcb_ptr, kBytes, 0x1075600u, false, false,
            [](DcbStream&, GameThreadCtx&) {},
            [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&) {
                ApplyHookSetGsShader(view, gs_regs, update);
            },
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectSetGsShader(hd, b, e, c, gs_regs, update, &s);
            });
        return;
    }
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, kBytes, 0x1075600u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetGsShader(view, gs_regs, update); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetGsShader(hd, b, e, c, gs_regs, update, &s);
    });
}

void ObserveHookSetIndexBuffer(u64 dcb_ptr, u64 index_addr) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 3u * 4u, 0x10752C0u, false,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx&, u64, u64, u64,
                             bool) {
                             s.ib_declared_indices = 0;
                             ApplyHookSetIndexBuffer(view, index_addr);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetIndexBuffer(hd, b, e, c, index_addr, &s);
    });
}

void ObserveHookSetIndexSize(u64 dcb_ptr, u32 index_size) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 2u * 4u, 0x1075270u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetIndexSize(view, index_size); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetIndexSize(hd, b, e, c, index_size, &s);
    });
}

void ObserveHookSetNumInstances(u64 dcb_ptr, u32 count) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 2u * 4u, 0x1075370u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) { ApplyHookSetNumInstances(view, count); });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetNumInstances(hd, b, e, c, count, &s);
    });
}

void ObserveHookSetViewport(u64 dcb_ptr, u32 vp_id, u32 dmin_bits, u32 dmax_bits, const u32* scale,
                            const u32* offset) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 12u * 4u, 0x10765E0u, false,
                         [&](HookDirectStateView& view, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {
                             ApplyHookSetViewport(view, vp_id, dmin_bits, dmax_bits, scale, offset);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetViewport(hd, b, e, c, vp_id, dmin_bits, dmax_bits, scale, offset, &s);
    });
}

void ObserveHookSetRenderTarget(u64 dcb_ptr, u32 slot, const u32* target, u32 sdk) noexcept {
    if (HookDirectOn()) {
        const u32 kBytes = RenderTargetPacketBytes(target, sdk);
        if (kBytes == 0u) {
            CloseDcbSpan(dcb_ptr);
            return;
        }
        WithHookDirectOn(
            dcb_ptr, kBytes, 0x10738B0u, true,
            [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64, u64,
                bool locked) {
                if (locked && ctx.build.open && &s == ctx.streams.active &&
                    (!SkipNoopRtCloseEnabled() || !IsNoopSetRenderTarget(s, slot, target, sdk))) {
                    CloseSpanPrimaryAware(ctx, CloseReason::CloseHook);
                    view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                }
                ApplyHookSetRenderTarget(view, slot, target, sdk);
                NoteStreamCbExtent(
                    s, slot,
                    (target == nullptr || target[0] == 0u)
                        ? 0u
                        : ((sdk >= 0x04000000u) ? target[15] : target[6]));
            });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetRenderTarget(hd, b, e, c, slot, target, sdk, &s);
    });
}

void ObserveHookSetDepthRenderTarget(u64 dcb_ptr, const u32* target) noexcept {
    if (HookDirectOn()) {
        const bool present =
            target != nullptr && (target[3] != 0 || ((target[6] >> 11) & 0x7FFu) != 0);
        const u32 kBytes = present ? 96u : 24u;
        WithHookDirectOn(
            dcb_ptr, kBytes, 0x10739B0u, true,
            [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64, u64,
                bool locked) {
                if (locked && ctx.build.open && &s == ctx.streams.active &&
                    (!SkipNoopRtCloseEnabled() || !IsNoopSetDepthRenderTarget(s, target))) {
                    CloseSpanPrimaryAware(ctx, CloseReason::CloseHook);
                    view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                }
                ApplyHookSetDepthRenderTarget(view, target);
                const bool db_pres =
                    target != nullptr &&
                    (target[3] != 0u || ((target[6] >> 11) & 0x7FFu) != 0u);
                NoteStreamDbExtent(
                    s, db_pres ? BbGnmHle::ExtractDepthRenderTargetExtent(target) : 0u);
            });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetDepthRenderTarget(hd, b, e, c, target, &s);
    });
}

void ObserveHookSetPredication(u64 dcb_ptr, u32 pred_op) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, 12u, 0x1077570u, true,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64,
                             u64, bool locked) {
                             if (locked && ctx.build.open && &s == ctx.streams.active) {
                                 CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                                 view.delta = nullptr;
                             }
                             s.predicated = (pred_op != 0);
                         },
                         /*passive_when_inactive=*/false,
                         /*elide_packet=*/false);
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectSetPredication(hd, b, e, c, pred_op, &s);
    });
}

void ObserveHookClearState(u64 dcb_ptr, u32 packet_bytes) noexcept {
    if (HookDirectOn()) {
        WithHookDirectOn(dcb_ptr, packet_bytes, 0x10728D0u, true,
                         [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64,
                             u64 cmdptr, bool locked) {
                             if (locked && ctx.build.open && &s == ctx.streams.active) {
                                 CloseSpanPrimaryAware(ctx, CloseReason::ClearState);
                                 SealStreamElidedTracker(s);
                                 if (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && cmdptr != 0) {
                                     StreamElidedTracker& tracker = EnsureElidedTracker(s);
                                     view.delta = tracker.PreparePacket(cmdptr, s.walk_begin);
                                     tracker.NoteClearState();
                                 } else {
                                     view.delta = nullptr;
                                 }
                             }
                             s.walk_lost = false;
                             s.ib_declared_indices = 0;
                             s.MarkAllDirty();
                             ApplyHookClearState(view);
                         });
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectClearState(hd, b, e, c, packet_bytes, &s);
    });
}

void ObserveHookAdvanceRaw(u64 dcb_ptr, u32 packet_bytes, u32 hook_id) noexcept {
    if (BbCp::GnmDirect::IsRawCmdbuf(dcb_ptr)) {
        BbCp::GnmDirect::InitStateKind init_kind{};
        if (BbCp::GnmDirect::DecodeRawInitStateKind(hook_id, init_kind)) {
            WithRawCmdbufDirect(
                dcb_ptr, packet_bytes, hook_id, /*passive_only=*/false, /*is_reset_packet=*/true,
                [](DcbStream& s, GameThreadCtx& ctx) {
                    if (&s == ctx.streams.active) {
                        CloseSpanPrimaryAware(ctx, CloseReason::ClearState);
                    }
                    s.preamble.Clear();
                },
                [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx&) {
                    s.walk_lost = false;
                    s.MarkAllDirty();
                    view.delta = (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled() && s.walk_cursor != 0) ? EnsureElidedTracker(s).PreparePacket(s.walk_cursor, s.walk_begin) : nullptr;
                    ApplyHookInitState(view, init_kind);
                },
                [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                    HookDirectInitState(hd, b, e, c, packet_bytes, init_kind, &s, hook_id);
                });
            return;
        }
        const bool is_cs = (hook_id == u32(BbCp::GnmDirect::RawHookId::CsShader));
        const bool may_break = is_cs;
        WithRawCmdbufDirect(
            dcb_ptr, packet_bytes, hook_id, /*passive_only=*/true, /*is_reset_packet=*/false,
            [&](DcbStream& s, GameThreadCtx& ctx) {
                if (may_break && ctx.build.open && &s == ctx.streams.active) {
                    CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                }
            },
            [](HookDirectStateView&, DcbStream&, GameThreadCtx&) {},
            [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e, u64 c) {
                HookDirectAdvanceRaw(hd, b, e, c, packet_bytes, &s, hook_id);
            });
        return;
    }
    const bool is_cs_dcb = (hook_id == 0x1075840u);
    const bool may_break = is_cs_dcb;
    if (HookDirectOn()) {
        WithHookDirectOn(
            dcb_ptr, packet_bytes, hook_id, may_break,
            [&](HookDirectStateView& view, DcbStream& s, GameThreadCtx& ctx, u64, u64, u64,
                bool locked) {
                if (locked && may_break && ctx.build.open && &s == ctx.streams.active) {
                    CloseSpanPrimaryAware(ctx, CloseReason::BreaksOp);
                    view.delta = nullptr;
                }
            },
            /*passive_when_inactive=*/is_cs_dcb,
            /*elide_packet=*/false);
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        HookDirectAdvanceRaw(hd, b, e, c, packet_bytes, &s, hook_id);
    });
}

void ObserveHookAllocate(u64 dcb_ptr, u32 bytes, u32 align_pow2) noexcept {
    if (HookDirectOn()) {
        if (bytes == 0 || align_pow2 >= 24) {
            WithHookDirectOn(dcb_ptr, 0u, 0x10760C0u, false,
                             [&](HookDirectStateView&, DcbStream&, GameThreadCtx&, u64, u64, u64,
                                 bool) {});
            return;
        }
        GameThreadCtx* ctx = CtxForThread();
        u64 b = 0, e = 0, c = 0;
        u32 total_bytes = 0;
        if (ctx != nullptr && ReadDcb(dcb_ptr, b, e, c) && c != 0 && e > c) {
            const u64 align = u64(1) << align_pow2;
            const u64 slice = (c + 8 + align - 1) & ~(align - 1);
            const u64 aligned_bytes = (u64(bytes) + 3u) & ~3ull;
            total_bytes = (slice + aligned_bytes <= e) ? u32(slice + aligned_bytes - c) : 0u;
        }
        WithHookDirectOn(dcb_ptr, total_bytes, 0x10760C0u, false,
                         [&](HookDirectStateView&, DcbStream&, GameThreadCtx&, u64, u64, u64,
                             bool) {});
        return;
    }
    WithHookDirectStream(dcb_ptr, [&](HookDirectStream& hd, const DcbStream& s, u64 b, u64 e,
                                      u64 c) {
        if (bytes == 0 || align_pow2 >= 24 || c == 0 || e <= c) {
            HookDirectAdvanceRaw(hd, b, e, c, 0, &s, 0x10760C0u);
            return;
        }
        const u64 align = u64(1) << align_pow2;
        const u64 slice = (c + 8 + align - 1) & ~(align - 1);
        const u64 aligned_bytes = (u64(bytes) + 3u) & ~3ull;
        const u64 total_bytes = (slice + aligned_bytes <= e) ? (slice + aligned_bytes - c) : 0;
        HookDirectAdvanceRaw(hd, b, e, c, u32(total_bytes), &s, 0x10760C0u);
    });
}

void ObserveDcbDraw(u64 dcb_ptr, u32 method, u64 beginptr, u64 endptr, u64 cmdptr,
                    u64 index_addr, u32 index_count, u32 index_offset) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdptr == 0) {
        return;
    }
    // Serializes this thread's walk with a submission on another thread that closes its span.
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    DcbStream& s = PrepareDcbStream(*ctx, dcb_ptr, beginptr, endptr, cmdptr);
    const bool is_inline_draw = (method == 3u);
    const u32 inline_nop_dwords = is_inline_draw ? index_offset : 0u;
    const u32 inline_nop_bytes = inline_nop_dwords * 4u;
    if (DirectNoHashSpanMode()) {
        // DcbMethod: 0=drawIndex (6 dw=24B), 1=drawIndexAuto (3 dw=12B),
        //            2=drawIndexOffset (5 dw=20B), 3=drawIndexInline (inline NOP + 6 dw=24B).
        const BbCp::Op op = (method == 0 || is_inline_draw)
                                ? BbCp::Op::DrawIndex2
                                : (method == 1 ? BbCp::Op::DrawIndexAuto
                                               : BbCp::Op::DrawIndexOffset2);
        const u32 draw_dwords = (method == 0 || is_inline_draw) ? 6u : (method == 1 ? 3u : 5u);
        const u32 draw_bytes = draw_dwords * 4u;
        const u32 reserve_bytes =
            is_inline_draw ? ((inline_nop_dwords + 8u) * 4u) : draw_bytes;
        const u32 total_advance_bytes = inline_nop_bytes + draw_bytes;
        if ((is_inline_draw && (inline_nop_dwords < 2u || index_addr == 0)) ||
            (endptr != 0 && cmdptr + reserve_bytes > endptr)) {
            // Rollover guard: libGnm is about to move this draw to a new chunk; consume/walk any
            // preceding state now and let the next chunk handle the rolled-over draw.
            (void)ConsumeAndWalkStream(*ctx, s, dcb_ptr, beginptr, cmdptr, false);
            if (HookDirectOn()) {
                ctx->hd_fallback_draws += 1;
            }
            return;
        }
        const bool exact = ConsumeAndWalkStream(*ctx, s, dcb_ptr, beginptr, cmdptr, true);
        if (s.walk_lost) {
            CloseSpanPrimaryAware(*ctx, CloseReason::DrawReject);
            if (HookDirectOn()) {
                ctx->hd_fallback_draws += 1;
            }
            return;
        }
        if (HookDirectOn()) {
            if (exact) {
                ctx->hd_direct_draws += 1;
            } else {
                ctx->hd_fallback_draws += 1;
            }
        }
        ++ctx->observed_draws;
        const u32 dma_max_size = index_count;
        s.shadow.num_indices = index_count;
        s.shadow.reg_array[BbCp::Reg::VgtDrawInitiator] =
            (op == BbCp::Op::DrawIndexAuto) ? 2u : 0u;
        s.MarkKnown(BbCp::Reg::VgtNumIndices, 1, &s.written_snapshot_words);
        s.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, &s.written_snapshot_words);
        if (op != BbCp::Op::DrawIndexAuto) {
            s.shadow.reg_array[BbCp::Reg::VgtDmaMaxSize] = dma_max_size;
            s.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1, &s.written_snapshot_words);
        }
        if (op == BbCp::Op::DrawIndex2) {
            const u32 lo = u32(index_addr);
            const u32 hi = (s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) |
                           (u32(index_addr >> 32) & 0xFFu);
            s.shadow.reg_array[BbCp::Reg::VgtDmaBase] = lo;
            s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] = hi;
            s.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2, &s.written_snapshot_words);
        }
        struct DcbDrawHookDepthGuard {
            DcbDrawHookDepthGuard() noexcept { ++g_tls_dcb_draw_hook_depth; }
            ~DcbDrawHookDepthGuard() noexcept { --g_tls_dcb_draw_hook_depth; }
        } depth_guard;
        const u64 draw_pkt_addr = cmdptr + inline_nop_bytes;
        const auto arm_draw_dedup = [&]() noexcept {
            if (HookDirectDedupDrawEnabled()) {
                const u32 max_span_bytes = std::max(reserve_bytes, total_advance_bytes) + 64u;
                s.last_draw_begin = cmdptr;
                s.last_draw_pkt_addr = draw_pkt_addr;
                s.last_draw_end_inclusive = cmdptr + max_span_bytes;
                s.last_draw_count = index_count;
                s.last_draw_op = static_cast<u8>(op);
                s.last_draw_valid = true;
            } else {
                s.last_draw_valid = false;
            }
        };
        if (s.predicated) {
            CloseSpanPrimaryAware(*ctx, CloseReason::DrawReject);
            s.walk_cursor = cmdptr + total_advance_bytes;
            if (DirectHleActive()) {
                BbGnmHle::GnmHleDirectState::NoteRangeConsumed(
                    dcb_ptr, beginptr, cmdptr + total_advance_bytes);
            }
            arm_draw_dedup();
            if (HookDirectOn()) {
                ctx->hd_covered_bytes += total_advance_bytes;
            }
            return;
        }
        const u32 draw_idx_offset = is_inline_draw ? 0u : index_offset;
        if (is_inline_draw) {
            if (ctx->build.open) {
                if (cmdptr != ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4 ||
                    ctx->build.committed_hash != 0) {
                    CloseSpanOtherPrimaryAware(*ctx, OtherClose::NonContig);
                } else {
                    ctx->build.pending_dwords += inline_nop_dwords;
                }
            }
            if (!ctx->build.open) {
                s.preamble.Clear();
            }
        } else if (ctx->build.open &&
                   cmdptr != ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
            CloseSpanOtherPrimaryAware(*ctx, OtherClose::NonContig);
        }
        if (!RecordDrawCore(*ctx, op, draw_dwords - 1u, draw_pkt_addr, draw_idx_offset)) {
            CloseSpanPrimaryAware(*ctx, CloseReason::DrawReject);
        } else if (ctx->build.open) {
            const RecordProfScope bine_delta{*ctx, RecordProf::DeltaCommit};
            if (op != BbCp::Op::DrawIndexAuto) {
                ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaMaxSize, dma_max_size);
            }
            ctx->build.delta.RecordWrite(BbCp::Reg::VgtNumIndices, s.shadow.num_indices);
            ctx->build.delta.RecordWrite(BbCp::Reg::VgtDrawInitiator,
                                         (op == BbCp::Op::DrawIndexAuto) ? 2u : 0u);
            if (op == BbCp::Op::DrawIndex2) {
                ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaBaseHi,
                                             s.shadow.reg_array[BbCp::Reg::VgtDmaBaseHi]);
                ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaBase,
                                             s.shadow.reg_array[BbCp::Reg::VgtDmaBase]);
                ctx->build.delta.NoteIndexBase(s.shadow.index_base_address.Address<u64>());
            }
            ctx->build.delta.CommitDraw();
            ctx->build.pending_dwords =
                u32((draw_pkt_addr + draw_bytes - ctx->build.span.start_addr) / 4);
            ctx->build.committed_dwords = ctx->build.pending_dwords;
            if (ctx->build.committed_hash == 0) {
                ctx->build.pending_hash = 0;
                ctx->build.committed_first_word = 0;
                ctx->build.committed_last_word = 0;
            }
        }
        s.walk_cursor = cmdptr + total_advance_bytes;
        if (DirectHleActive()) {
            BbGnmHle::GnmHleDirectState::NoteRangeConsumed(
                dcb_ptr, beginptr, cmdptr + total_advance_bytes);
        }
        arm_draw_dedup();
        if (HookDirectOn()) {
            ctx->hd_covered_bytes += total_advance_bytes;
            if (ctx->hd_direct_draws + ctx->hd_fallback_draws >= 64 ||
                ctx->hd_covered_bytes >= 65536) {
                FlushHookDirectThreadCounters(*ctx);
                if (!HookDirectOn() && ctx->build.open && ctx->build.committed_hash == 0) {
                    CloseSpanPrimaryAware(*ctx, CloseReason::CloseHook);
                }
            }
        }
        return;
    }
    WalkTo(*ctx, cmdptr);
    if (HookDirectVerify()) {
        if (!s.hook_direct) {
            s.hook_direct.reset(new HookDirectStream{});
        }
        VerifyHookDirectAgainstStream(*s.hook_direct, s, beginptr, endptr, cmdptr, true);
        if (is_inline_draw) {
            HookDirectNoteDrawInline(*s.hook_direct, beginptr, endptr, cmdptr, inline_nop_dwords,
                                     index_count, index_addr, &s);
        } else {
            // DcbMethod: 0=drawIndex (6 dw=24B), 1=drawIndexAuto (3 dw=12B), 2=drawIndexOffset (5 dw=20B).
            const u32 draw_bytes = method == 0 ? 24u : (method == 1 ? 12u : 20u);
            HookDirectNoteDraw(*s.hook_direct, beginptr, endptr, cmdptr, method, index_count,
                               method == 2u ? u64(index_offset) : index_addr, draw_bytes, &s);
        }
    }
}

void ObserveImportedDraw(const u32* cmdbuf, u32 op, u32 index_count, u64 index_arg, u32 flags) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr || op > 2u) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    const u64 ptr = reinterpret_cast<u64>(cmdbuf);
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    DcbStream* const s = ResolveAddrStream(*ctx, ptr, false);
    if (s == nullptr) {
        return;
    }

    // `gnm_commands.cpp` ImportedOp:
    //   0 = DrawIndex       -> 6-dw DRAW_INDEX_2 + 4-dw NOP = 10 dwords (40B), never predicated
    //   1 = DrawIndexAuto   -> 3-dw DRAW_INDEX_AUTO + 4-dw NOP = 7 dwords (28B), never predicated
    //   2 = DrawIndexOffset -> 5-dw DRAW_INDEX_OFFSET_2 + 4-dw NOP = 9 dwords (36B), flags & 1
    const BbCp::Op pm4_op = op == 0u ? BbCp::Op::DrawIndex2
                          : op == 1u ? BbCp::Op::DrawIndexAuto
                                     : BbCp::Op::DrawIndexOffset2;
    const u32 draw_dwords = op == 0u ? 6u : (op == 1u ? 3u : 5u);
    constexpr u32 kPadDwords = 4u;
    const u32 total_dwords = draw_dwords + kPadDwords;
    const u32 draw_bytes = draw_dwords * 4u;
    constexpr u32 kPadBytes = kPadDwords * 4u;
    const u32 total_bytes = total_dwords * 4u;

    // Dual-entry guard: if a hooked `libSceGnm` `dcb.drawIndex*` entry already recorded this draw
    // at `ptr` (`walk_cursor == ptr + draw_bytes`), extend `walk_cursor` (and `pending_dwords` on
    // stamp-bound spans) across the trailing 4-dword NOP padding that `gnm_commands.cpp` wrote.
    if (s->walk_begin != 0 && ptr >= s->walk_begin && ptr < s->walk_cursor) {
        const u64 draw_end = ptr + draw_bytes;
        const u64 total_end = ptr + total_bytes;
        s->ClearLastDrawDedup();
        if (DirectNoHashSpanMode() && !s->walk_lost && s->walk_cursor == draw_end &&
            (s->walk_end == 0 || total_end <= s->walk_end)) {
            if (ctx->build.open && s == ctx->streams.active && ctx->build.committed_hash == 0 &&
                draw_end == ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
                ctx->build.pending_dwords += kPadDwords;
            }
            s->walk_cursor = total_end;
            if (DirectHleActive() && s->dcb < kImportedStreamKeyBase) {
                BbGnmHle::GnmHleDirectState::NoteRangeConsumed(s->dcb, s->walk_begin, total_end);
            }
            if (HookDirectOn()) {
                ctx->hd_covered_bytes += kPadBytes;
            }
        }
        return;
    }

    // Bug #2 (`BB_HOOK_DIRECT_DEDUP_DRAW`): when `ObserveDcbDraw` already observed (and possibly
    // rejected as non-ready) this same draw at `[last_draw_begin, last_draw_end_inclusive]` and the
    // wrapped `libGnm` method emitted a prefix / larger reserve before calling `sceGnmDrawIndex*`
    // (`ptr >= s->walk_cursor`), drop the duplicate observation in O(1) before `RecordDrawCore`.
    if (DirectNoHashSpanMode() && HookDirectDedupDrawEnabled()) {
        bool is_dup = (g_tls_dcb_draw_hook_depth > 0);
        if (!is_dup && s->last_draw_valid && ptr >= s->last_draw_begin &&
            ptr <= s->last_draw_end_inclusive &&
            static_cast<u8>(pm4_op) == s->last_draw_op &&
            index_count == s->last_draw_count) {
            if (ptr <= s->last_draw_pkt_addr) {
                is_dup = true;
            } else {
                const bool prev_is_separate_draw =
                    (s->walk_end == 0 || s->last_draw_pkt_addr + 4u <= s->walk_end) &&
                    IsDirectDrawPm4Header(*reinterpret_cast<const u32*>(s->last_draw_pkt_addr));
                is_dup = !prev_is_separate_draw;
            }
        }
        if (is_dup) {
            const u64 prefix_begin = s->last_draw_valid ? s->last_draw_begin : ptr;
            s->ClearLastDrawDedup();
            // Apply any valid non-draw PM4 prefix written by libGnm in [prefix_begin, ptr).
            if (prefix_begin != 0 && ptr > prefix_begin &&
                (s->walk_end == 0 || ptr <= s->walk_end)) {
                const u32 first_hdr = *reinterpret_cast<const u32*>(prefix_begin);
                const u32 hdr_type = first_hdr >> 30;
                if ((hdr_type == 2u || hdr_type == 3u) && !IsDirectDrawPm4Header(first_hdr)) {
                    s->walk_cursor = prefix_begin;
                    WalkToStream(*ctx, *s, ptr);
                }
            }
            const u64 total_end = ptr + total_bytes;
            if (s->walk_end == 0 || total_end <= s->walk_end) {
                if (ctx->build.open && s == ctx->streams.active &&
                    ctx->build.committed_hash == 0) {
                    const u64 span_cur =
                        ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4u;
                    if (total_end > span_cur && ptr >= ctx->build.span.start_addr &&
                        ((total_end - span_cur) & 3u) == 0u) {
                        ctx->build.pending_dwords += u32((total_end - span_cur) / 4u);
                    }
                }
                if (total_end > s->walk_cursor) {
                    if (HookDirectOn()) {
                        ctx->hd_covered_bytes += (total_end - s->walk_cursor);
                    }
                    s->walk_cursor = total_end;
                    if (DirectHleActive() && s->dcb < kImportedStreamKeyBase) {
                        BbGnmHle::GnmHleDirectState::NoteRangeConsumed(
                            s->dcb, s->walk_begin, total_end);
                    }
                }
                if (s->dcb >= kImportedStreamKeyBase && s->walk_end < s->walk_cursor) {
                    s->walk_end = s->walk_cursor;
                }
            }
            return;
        }
    }

    // Verification modes keep `s` on the PM4 `WalkTo` oracle and verify `HookDirectStream` at draw.
    if (VerifyMode() || HookDirectVerify()) {
        WalkTo(*ctx, ptr);
        if (HookDirectVerify() && s->dcb < kImportedStreamKeyBase) {
            if (!s->hook_direct) {
                s->hook_direct.reset(new HookDirectStream{});
            }
            if (s->hook_direct->expected_next_cmdptr <= ptr) {
                VerifyHookDirectAgainstStream(*s->hook_direct, *s, s->walk_begin, s->walk_end, ptr,
                                              true);
                HookDirectNoteDraw(*s->hook_direct, s->walk_begin, s->walk_end, ptr, op,
                                   index_count, op == 1u ? 0u : index_arg, total_bytes, s);
            }
        }
        if (s->walk_end == 0 || ptr + total_bytes <= s->walk_end) {
            WalkTo(*ctx, ptr + total_bytes);
        }
        return;
    }

    if (s->dcb < kImportedStreamKeyBase && s->walk_end != 0 && ptr + total_bytes > s->walk_end) {
        if (s->walk_cursor != ptr) {
            (void)ConsumeAndWalkStream(*ctx, *s, s->dcb, s->walk_begin, ptr, false);
        }
        if (HookDirectOn()) {
            ctx->hd_fallback_draws += 1;
        }
        return;
    }

    const bool exact = ConsumeAndWalkStream(*ctx, *s, s->dcb, s->walk_begin, ptr, true);
    if (s->walk_lost) {
        CloseSpanPrimaryAware(*ctx, CloseReason::DrawReject);
        s->preamble.Clear();
        if (HookDirectOn()) {
            ctx->hd_fallback_draws += 1;
        }
        return;
    }
    if (HookDirectOn()) {
        if (exact) {
            ctx->hd_direct_draws += 1;
        } else {
            ctx->hd_fallback_draws += 1;
        }
    }

    ++ctx->observed_draws;
    s->shadow.num_indices = index_count;
    s->shadow.reg_array[BbCp::Reg::VgtDrawInitiator] = (op == 1u) ? 2u : 0u;
    s->MarkKnown(BbCp::Reg::VgtNumIndices, 1, nullptr);
    s->MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, nullptr);
    const u32 dma_max_size = index_count;
    if (op != 1u) {
        s->shadow.reg_array[BbCp::Reg::VgtDmaMaxSize] = dma_max_size;
        s->MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1, nullptr);
    }
    if (op == 0u) {
        s->ib_declared_indices = dma_max_size;
        const u32 lo = u32(index_arg);
        const u32 hi = (s->shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] & ~0xFFu) |
                       (u32(index_arg >> 32) & 0xFFu);
        s->shadow.reg_array[BbCp::Reg::VgtDmaBase] = lo;
        s->shadow.reg_array[BbCp::Reg::VgtDmaBaseHi] = hi;
        s->MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2, nullptr);
    }

    const bool pkt_predicated = (op == 2u) && ((flags & 1u) != 0u);
    if (pkt_predicated || s->predicated) {
        CloseSpanPrimaryAware(*ctx, CloseReason::DrawReject);
        s->preamble.Clear();
        s->walk_cursor = ptr + total_bytes;
        if (DirectHleActive() && s->dcb < kImportedStreamKeyBase) {
            BbGnmHle::GnmHleDirectState::NoteRangeConsumed(
                s->dcb, s->walk_begin, ptr + total_bytes);
        }
        if (s->dcb >= kImportedStreamKeyBase && s->walk_end < s->walk_cursor) {
            s->walk_end = s->walk_cursor;
        }
        if (HookDirectOn()) {
            ctx->hd_covered_bytes += total_bytes;
        }
        return;
    }

    if (ctx->build.open &&
        ptr != ctx->build.span.start_addr + u64(ctx->build.pending_dwords) * 4) {
        CloseSpanOtherPrimaryAware(*ctx, OtherClose::NonContig);
        s->preamble.Clear();
    }

    const u32 idx_offset = (op == 2u) ? u32(index_arg) : 0u;
    const bool recorded = RecordDrawCore(*ctx, pm4_op, draw_dwords - 1u, ptr, idx_offset);
    if (!recorded) {
        CloseSpanPrimaryAware(*ctx, CloseReason::DrawReject);
        s->preamble.Clear();
        if (!DirectNoHashSpanMode() && RangeSkipEnabled()) {
            // Fold the trailing 4-dword NOP into the fresh preamble just as `HandlePacket` would.
            const u64 nop_addr = ptr + draw_bytes;
            const u32* const nop_words = cmdbuf + draw_dwords;
            s->preamble.start_addr = nop_addr;
            s->preamble.first_word = nop_words[0];
            s->preamble.hash = HashPacketDwordsStep(kPacketHashInit, nop_words, kPadDwords);
            s->preamble.end_addr = nop_addr + kPadBytes;
            s->preamble.dwords = kPadDwords;
        }
    } else if (ctx->build.open) {
        const RecordProfScope bine_delta{*ctx, RecordProf::DeltaCommit};
        if (op != 1u) {
            ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaMaxSize, dma_max_size);
        }
        ctx->build.delta.RecordWrite(BbCp::Reg::VgtNumIndices, s->shadow.num_indices);
        ctx->build.delta.RecordWrite(BbCp::Reg::VgtDrawInitiator, (op == 1u) ? 2u : 0u);
        if (op == 0u) {
            ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaBaseHi,
                                         s->shadow.reg_array[BbCp::Reg::VgtDmaBaseHi]);
            ctx->build.delta.RecordWrite(BbCp::Reg::VgtDmaBase,
                                         s->shadow.reg_array[BbCp::Reg::VgtDmaBase]);
            ctx->build.delta.NoteIndexBase(s->shadow.index_base_address.Address<u64>());
        }
        ctx->build.delta.CommitDraw();

        const bool hashed_span = !DirectNoHashSpanMode() || ctx->build.committed_hash != 0;
        if (hashed_span) {
            if (ctx->build.pending_dwords == 0) {
                ctx->build.committed_first_word = cmdbuf[0];
                ctx->build.pending_hash =
                    HashPacketDwordsStep(kPacketHashInit, cmdbuf, draw_dwords);
                ctx->build.pending_dwords = draw_dwords;
            } else {
                ctx->build.pending_hash =
                    HashPacketDwordsStep(ctx->build.pending_hash, cmdbuf, draw_dwords);
                ctx->build.pending_dwords += draw_dwords;
            }
            ctx->build.committed_hash = ctx->build.pending_hash;
            ctx->build.committed_dwords = ctx->build.pending_dwords;
            ctx->build.committed_last_word = cmdbuf[draw_dwords - 1];
            ctx->build.pending_hash = HashPacketDwordsStep(
                ctx->build.pending_hash, cmdbuf + draw_dwords, kPadDwords);
            ctx->build.pending_dwords += kPadDwords;
        } else {
            ctx->build.pending_dwords += draw_dwords;
            ctx->build.committed_dwords = ctx->build.pending_dwords;
            ctx->build.pending_dwords += kPadDwords;
            ctx->build.pending_hash = 0;
            ctx->build.committed_first_word = 0;
            ctx->build.committed_last_word = 0;
        }
    }

    s->walk_cursor = ptr + total_bytes;
    if (DirectHleActive() && s->dcb < kImportedStreamKeyBase) {
        BbGnmHle::GnmHleDirectState::NoteRangeConsumed(
            s->dcb, s->walk_begin, ptr + total_bytes);
    }
    if (s->dcb >= kImportedStreamKeyBase && s->walk_end < s->walk_cursor) {
        s->walk_end = s->walk_cursor;
    }
    if (HookDirectOn()) {
        ctx->hd_covered_bytes += total_bytes;
        if (ctx->hd_direct_draws + ctx->hd_fallback_draws >= 64 ||
            ctx->hd_covered_bytes >= 65536) {
            FlushHookDirectThreadCounters(*ctx);
        }
    }
}

void ObserveRunAnchor(const u32* cmdbuf) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    const u64 ptr = reinterpret_cast<u64>(cmdbuf);
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    DcbStream* const s = ResolveAddrStream(*ctx, ptr, false);
    if (s == nullptr) {
        return;
    }
    if (DirectNoHashSpanMode() && s->walk_begin != 0 && ptr >= s->walk_begin &&
        ptr < s->walk_cursor) {
        // libGnm entry hook already advanced walk_cursor past this packet; avoid a false Rollover.
        return;
    }
    if (DirectHleActive() && s->dcb < kImportedStreamKeyBase) {
        (void)ConsumeAndWalkStream(*ctx, *s, s->dcb, s->walk_begin, ptr, false);
    } else {
        WalkTo(*ctx, ptr);
    }
}

void CloseDcbSpan(u64 dcb_ptr) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReadDcb(dcb_ptr, beginptr, endptr, cmdptr)) {
        if (ctx->streams.active != nullptr && ctx->streams.active->dcb == dcb_ptr) {
            CloseSpanPrimaryAware(*ctx, CloseReason::CloseHook);
        }
        return;
    }
    DcbStream& s = PrepareDcbStream(*ctx, dcb_ptr, beginptr, endptr, cmdptr);
    s.ClearLastDrawDedup();
    if (DirectHleActive()) {
        (void)ConsumeAndWalkStream(*ctx, s, dcb_ptr, beginptr, cmdptr, false);
    } else if (s.walk_cursor != cmdptr) {
        WalkTo(*ctx, cmdptr);
    }
    if (HookDirectVerify()) {
        if (!s.hook_direct) {
            s.hook_direct.reset(new HookDirectStream{});
        }
        VerifyHookDirectAgainstStream(*s.hook_direct, s, beginptr, endptr, cmdptr, false);
    }
    CloseSpanPrimaryAware(*ctx, CloseReason::CloseHook);
}

void CloseAddrSpan(const u32* cmdbuf) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    std::scoped_lock ctx_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return;
    }
    const RecordProfScope bine_prof{*ctx, RecordProf::Hook};
    DcbStream* const s = ResolveAddrStream(*ctx, reinterpret_cast<u64>(cmdbuf), true);
    if (s == nullptr) {
        return;
    }
    s->ClearLastDrawDedup();
    if (HookDirectVerify() && s->dcb < kImportedStreamKeyBase && s->hook_direct) {
        VerifyHookDirectAgainstStream(*s->hook_direct, *s, s->walk_begin, s->walk_end,
                                      reinterpret_cast<u64>(cmdbuf), false);
    }
    if (DirectHleActive() && s->dcb < kImportedStreamKeyBase) {
        (void)ConsumeAndWalkStream(*ctx, *s, s->dcb, s->walk_begin,
                                   reinterpret_cast<u64>(cmdbuf), false);
    } else {
        WalkTo(*ctx, reinterpret_cast<u64>(cmdbuf));
    }
    CloseSpanPrimaryAware(*ctx, CloseReason::CloseHook);
}

DcbStream* FindThreadDcbStreamForTest(u64 dcb_ptr) noexcept {
    GameThreadCtx* ctx = CtxForThread();
    return ctx != nullptr ? ctx->streams.Find(dcb_ptr) : nullptr;
}

u64 GetThreadObservedDrawsForTest() noexcept {
    GameThreadCtx* ctx = CtxForThread();
    return ctx != nullptr ? ctx->observed_draws : 0u;
}

u64 GetNoCandidateRejectsForTest() noexcept {
    return g_count.pipe_miss_nocand.load(std::memory_order_relaxed);
}

void OpenSyntheticSpanForTest(u64 start_addr) noexcept {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx != nullptr) {
        ResetBuildState(ctx->build);
        ctx->build.open = true;
        ctx->build.span.start_addr = start_addr;
        ctx->build.pending_dwords = 0u;
    }
}

bool IsThreadSpanOpenForTest(u32* out_pending_dwords) noexcept {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return false;
    }
    if (out_pending_dwords != nullptr) {
        *out_pending_dwords = ctx->build.pending_dwords;
    }
    return ctx->build.open;
}

void ClearThreadSpanForTest() noexcept {
    if (GameThreadCtx* ctx = CtxForThread(); ctx != nullptr) {
        ResetBuildState(ctx->build);
    }
}

void InitHeadlessRecorderForTest() noexcept {
    std::scoped_lock lock{g_registry_mutex};
    g_recorder_shutting_down.store(false, std::memory_order_release);
    const u64 sess = g_session.fetch_add(1, std::memory_order_acq_rel) + 1u;
    auto owned = std::make_shared<GameThreadCtx>();
    owned->self = owned;
    owned->effective_regs = std::make_unique<Gcn::Regs>();
    owned->effective_regs->SetDefaults();
    owned->live.store(true, std::memory_order_release);
    g_registry.push_back(owned);
    t_ctx_owner = std::move(owned);
    t_ctx_fast = t_ctx_owner.get();
    t_ctx_session = GameVkHotpathOptEnabled() ? sess : 0ull;
    g_headless_test_mode.store(true, std::memory_order_release);
    g_initialized.store(true, std::memory_order_release);
    g_active_session.store(sess, std::memory_order_release);
}

void ShutdownHeadlessRecorderForTest() noexcept {
    std::scoped_lock lock{g_registry_mutex};
    g_active_session.store(0ull, std::memory_order_release);
    g_headless_test_mode.store(false, std::memory_order_release);
    g_initialized.store(false, std::memory_order_release);
    BbGnmHle::GnmHleDirectState::ResetAllForTest();
    t_ctx_fast = nullptr;
    if (t_ctx_owner) {
        ResetBuildState(t_ctx_owner->build);
        t_ctx_owner->live.store(false, std::memory_order_release);
        t_ctx_owner.reset();
    }
    g_registry.clear();
}

SubmitCoverage OnSubmitGfx(u64 guest_dcb_addr, u32 dwords, const u32* words, u64 submit_stamp,
                           SubmitSpanListPtr* out_spans) {
    SubmitCoverage cov{};
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return cov;
    }
    // How often another thread's span is still open inside the range this submission covers — a
    // signal for CloseReason::Other spans that outlive their command buffer. The registry is
    // walked ~once per submission, never per draw, and the tracking stays on regardless of
    // BB_GAME_VK_DIRECT_REPORT so the report has the number. A span found here is closed by this
    // thread (BB_GAME_VK_DIRECT_SUBMIT_CLOSE): its worker may not reach the submission again, and
    // an open build would pin its secondary and prep chunks.
    const u32 self_open = ctx->has_open_span.load(std::memory_order_relaxed) ? 1u : 0u;
    if (guest_dcb_addr != 0 && dwords != 0 &&
        g_open_spans_count.load(std::memory_order_acquire) > self_open) {
        const u64 end_addr = guest_dcb_addr + u64(dwords) * 4;
        // BB_GAME_VK_DIRECT_SUBMIT_INTERSECT: a span that started before the range and continues
        // into it is submitted in part now and must close too. The address hint names only the
        // start, so the wider candidate sweep keeps every span that starts before the range's
        // end; the authoritative intersection is checked under the context's lock.
        const bool intersect = SubmitIntersectEnabled();
        // Step 1: snapshot candidates under the registry lock only. g_registry_mutex and a
        // ctx_mutex are never held together, and never two ctx_mutexes (RecorderShutdown,
        // Report and this function share that order).
        std::vector<std::shared_ptr<GameThreadCtx>> candidates;
        {
            std::scoped_lock lock{g_registry_mutex};
            for (const std::shared_ptr<GameThreadCtx>& other : g_registry) {
                if (other.get() == ctx || !other->live.load(std::memory_order_acquire) ||
                    !other->has_open_span.load(std::memory_order_acquire)) {
                    continue;
                }
                const u64 addr = other->open_span_addr.load(std::memory_order_relaxed);
                if (intersect ? addr < end_addr : (addr >= guest_dcb_addr && addr < end_addr)) {
                    candidates.push_back(other);
                }
            }
        }
        if (!candidates.empty()) {
            g_count.other_ctx_open_at_submit.fetch_add(candidates.size(),
                                                       std::memory_order_relaxed);
        }
        if (!candidates.empty() && SubmitCloseOthersEnabled()) {
            for (const auto& peer : candidates) {
                std::scoped_lock peer_lk{peer->ctx_mutex};
                while (peer->fast_lock.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#endif
                }
                const bool peer_live = peer->live.load(std::memory_order_acquire);
                if (g_recorder_shutting_down.load(std::memory_order_acquire) || !peer_live ||
                    !peer->build.open) {
                    peer->fast_lock.clear(std::memory_order_release);
                    continue;
                }
                const u64 span_start = peer->build.span.start_addr;
                const u32 span_words = peer->build.span.dwords;
                const bool in_range =
                    intersect ? SpanIntersectsSubmitRange(span_start, span_words, guest_dcb_addr,
                                                          dwords)
                              : (span_start >= guest_dcb_addr && span_start < end_addr);
                if (!in_range) {
                    peer->fast_lock.clear(std::memory_order_release);
                    continue;
                }
                CloseSpanPrimaryAware(*peer, CloseReason::Submit);
                peer->fast_lock.clear(std::memory_order_release);
                g_count.other_ctx_closed_at_submit.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    std::scoped_lock self_lk{ctx->ctx_mutex};
    if (!ctx->live.load(std::memory_order_relaxed)) {
        return cov;
    }
    DcbStream* stream = nullptr;
    if (guest_dcb_addr != 0 && dwords != 0) {
        const u64 end_addr = guest_dcb_addr + u64(dwords) * 4;
        for (const auto& owned : ctx->streams.streams) {
            DcbStream* const s = owned.get();
            if (s->walk_begin == guest_dcb_addr ||
                (s->walk_cursor >= guest_dcb_addr && s->walk_cursor <= end_addr) ||
                (s->walk_begin >= guest_dcb_addr && s->walk_begin < end_addr)) {
                stream = s;
                break;
            }
        }
        if (stream == nullptr) {
            // No tracked stream names this buffer. Only a stream with neither a range nor a
            // cursor (fresh or just cleared) may be walked to it: walking another DCB's cursor
            // across an unrelated address would decode whatever guest memory lies in between.
            DcbStream* active = ctx->streams.active;
            if (active != nullptr && active->walk_begin == 0 && active->walk_cursor == 0) {
                stream = active;
            }
        }
    } else {
        stream = ctx->streams.active;
    }
    if (ctx->streams.active != nullptr && ctx->streams.active != stream) {
        CloseSpanPrimaryAware(*ctx, CloseReason::Submit);
        if (stream != nullptr) {
            stream->preamble.Clear();
        }
    }
    if (stream != nullptr) {
        ctx->streams.active = stream;
        stream->last_use = ++ctx->streams.use_seq;
    }
    if (guest_dcb_addr != 0 && dwords != 0 && stream != nullptr) {
        const u64 submit_end = guest_dcb_addr + u64(dwords) * 4u;
        if (DirectHleActive() && stream->dcb < kImportedStreamKeyBase) {
            (void)ConsumeAndWalkStream(*ctx, *stream, stream->dcb, stream->walk_begin, submit_end,
                                       false);
        } else {
            WalkTo(*ctx, submit_end);
        }
    }
    CloseSpanPrimaryAware(*ctx, CloseReason::Submit);
    std::vector<AnchoredElidedSegment> submit_elided_anchored;
    if (stream != nullptr && stream->elided_tracker) {
        SealStreamElidedTracker(*stream);
        submit_elided_anchored = std::move(stream->elided_tracker->sealed);
        stream->elided_tracker->ClearAll();
    }
    if (stream != nullptr) {
        if (stream->dcb < kImportedStreamKeyBase) {
            BbGnmHle::GnmHleDirectState::ResetDcb(stream->dcb);
        }
        // A reused buffer starts over with a clean walk state; the register shadow persists
        // across submissions, but nothing of the old range or its known words survives.
        stream->walk_begin = 0;
        stream->walk_end = 0;
        stream->walk_cursor = 0;
        stream->walk_lost = false;
        stream->known.fill(0);
        stream->ClearLastDrawDedup();
        stream->clear_state_seen = false;
        stream->last_formats_hash = 0;
        stream->last_inherited_hash = 0;
        stream->written_snapshot_words.clear();
        stream->preamble.Clear();
        ++stream->seed_version;
    ++stream->pass_scale_version;
        ++stream->static_regs_version; ++stream->non_program_static_version;
        stream->shader_reg_override_mask = 0; stream->dirty_flags |= DirtyFlags::kStaticRegs;
        ++stream->dynamic_version; stream->dirty_flags |= DirtyFlags::kDynamicRegs;
        if (stream->hook_direct && HookDirectVerify()) {
            ResetHookDirectFromStream(*stream->hook_direct, *stream, 0, 0, 0);
        }
    }
    // The next frame's first hooked range must re-arm instead of hitting the fast path.
    ctx->last_range_dcb = 0;
    ctx->last_range_begin = 0;
    ctx->last_range_end = 0;
    const bool zero_cp_switch = BbCp::ZeroCp::AssemblerSwitchOn() && !VerifyMode();
    if (ShadowSkipEnabled() && !VerifyMode() && !zero_cp_switch && words != nullptr &&
        dwords != 0 && guest_dcb_addr != 0) {
        static thread_local std::vector<u64> covered_addrs;
        covered_addrs.clear();
        bool has_uncovered = false;
        u32 i = 0;
        while (i < dwords) {
            const u32 hdr = words[i];
            const u32 type = hdr >> 30;
            if (type == 2) {
                ++i;
                continue;
            }
            if (type != 3) {
                has_uncovered = true;
                break;
            }
            const BbCp::Header h{hdr};
            const u32 body_words = h.BodyWords();
            if (i + 1 + body_words > dwords) {
                has_uncovered = true;
                break;
            }
            switch (h.Opcode()) {
            case BbCp::Op::DrawIndex2:
            case BbCp::Op::DrawIndexOffset2:
            case BbCp::Op::DrawIndexAuto: {
                ++cov.total_draws;
                const u64 pkt_addr = guest_dcb_addr + u64(i) * 4;
                if (HasRecordedDraw(pkt_addr)) {
                    ++cov.recorded_draws;
                    if (!has_uncovered) {
                        covered_addrs.push_back(pkt_addr);
                    }
                } else {
                    has_uncovered = true;
                }
                break;
            }
            case BbCp::Op::DrawIndirect:
            case BbCp::Op::DrawIndirectMulti:
            case BbCp::Op::DrawIndexIndirect:
            case BbCp::Op::DrawIndexIndirectMulti:
            case BbCp::Op::DrawIndexIndirectCountMulti:
                ++cov.total_draws;
                has_uncovered = true;
                break;
            case BbCp::Op::IndirectBuffer:
                if (DirectNoHashSpanMode() && submit_stamp != 0 && body_words >= 3) {
                    const auto ib = BbCp::IndirectBuffer::From(words + i + 1);
                    if (DirectNoHashSpanMode()) {
                        BindSpansForSubmit(reinterpret_cast<u64>(ib.Address()), ib.Dwords(),
                                           submit_stamp);
                    } else {
                        BindUnhashedSpansForSubmitInBuckets(reinterpret_cast<u64>(ib.Address()),
                                                            ib.Dwords(), submit_stamp);
                    }
                }
                has_uncovered = true;
                break;
            case BbCp::Op::CondExec:
                has_uncovered = true;
                break;
            default:
                break;
            }
            i += 1 + body_words;
        }
        cov.all_covered = !has_uncovered && cov.total_draws == cov.recorded_draws;
        if (cov.all_covered) {
            for (const u64 addr : covered_addrs) {
                (void)ConsumeRecordedDraw(addr);
            }
        }
    }
    const bool zero_cp_asm = BbCp::ZeroCp::AssemblerEnabled();
    if (RangeSkipEnabled() && !VerifyMode() && out_spans != nullptr) {
        auto list = SubmitSpanListPtr(AcquireSubmitSpanList());
        TakeSpansForSubmitList(guest_dcb_addr, dwords, list->entries);
        if (zero_cp_asm) {
            std::vector<BbCp::ZeroCp::ZeroCpSpanSlice> slices;
            std::vector<BbCp::ZeroCp::SpanZeroCpSummary> summaries;
            slices.reserve(list->entries.size());
            summaries.reserve(list->entries.size());
            static thread_local std::vector<u64> pending_shadow_draws;
            pending_shadow_draws.clear();
            const bool collect_shadow = zero_cp_switch && ShadowSkipEnabled();
            for (const SubmitSpanEntry& e : list->entries) {
                u32 sum_p1 = 0u;
                if (e.span.zero_cp_summary.valid) {
                    summaries.push_back(e.span.zero_cp_summary);
                    sum_p1 = u32(summaries.size());
                }
                slices.push_back(BbCp::ZeroCp::ZeroCpSpanSlice{
                    .dcb_off = e.start_off,
                    .dwords = e.dwords,
                    .draws = e.span.draws,
                    .flags = BbCp::ZeroCp::SpanSliceFlags::Pack(e.span.has_target_hint_reg, sum_p1),
                });
                if (collect_shadow) {
                    pending_shadow_draws.insert(pending_shadow_draws.end(),
                                                e.span.draw_addrs.begin(),
                                                e.span.draw_addrs.end());
                }
            }
            BbCp::ZeroCp::PublishSubmitSpanSlices(guest_dcb_addr, dwords, slices, summaries);
            if (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled()) {
                std::vector<BbCp::ZeroCp::ZeroCpElidedSegment> pub_elided;
                const u64 submit_lo = guest_dcb_addr;
                const u64 submit_hi = guest_dcb_addr + u64(dwords) * 4ull;
                for (auto& ae : submit_elided_anchored) {
                    if (ae.start_addr < submit_lo || ae.end_addr > submit_hi ||
                        ae.end_addr <= ae.start_addr) {
                        continue;
                    }
                    const u32 el_off = static_cast<u32>((ae.start_addr - submit_lo) >> 2);
                    const u32 el_end = static_cast<u32>((ae.end_addr - submit_lo) >> 2);
                    bool overlaps_span = false;
                    for (const auto& sp : slices) {
                        if (!(el_end <= sp.dcb_off || el_off >= sp.dcb_off + sp.dwords)) {
                            overlaps_span = true;
                            break;
                        }
                    }
                    if (!overlaps_span) {
                        ae.seg.dcb_off = el_off;
                        ae.seg.dwords = el_end - el_off;
                        pub_elided.push_back(std::move(ae.seg));
                    }
                }
                std::sort(pub_elided.begin(), pub_elided.end(),
                          [](const auto& a, const auto& b) { return a.dcb_off < b.dcb_off; });
                BbCp::ZeroCp::PublishSubmitElidedSegments(guest_dcb_addr, dwords, pub_elided);
            }
            if (collect_shadow && !pending_shadow_draws.empty()) {
                BbCp::ZeroCp::PublishSubmitShadowDraws(pending_shadow_draws, &ConsumeRecordedDraw);
            }
        }
        if (!list->entries.empty()) {
            *out_spans = std::move(list);
        }
    } else {
        if (zero_cp_asm) {
            static thread_local std::vector<BbCp::ZeroCp::ZeroCpSpanSlice> slices;
            static thread_local std::vector<BbCp::ZeroCp::SpanZeroCpSummary> summaries;
            slices.clear();
            summaries.clear();
            static thread_local std::vector<u64> pending_shadow_draws;
            pending_shadow_draws.clear();
            const bool collect_shadow = zero_cp_switch && ShadowSkipEnabled();
            PeekSpansForZeroCp(guest_dcb_addr, dwords, words, submit_stamp, slices, summaries,
                               collect_shadow ? &pending_shadow_draws : nullptr);
            BbCp::ZeroCp::PublishSubmitSpanSlices(guest_dcb_addr, dwords, slices, summaries);
            if (BbCp::ZeroCp::ZeroCpElideSegmentsEnabled()) {
                std::vector<BbCp::ZeroCp::ZeroCpElidedSegment> pub_elided;
                const u64 submit_lo = guest_dcb_addr;
                const u64 submit_hi = guest_dcb_addr + u64(dwords) * 4ull;
                for (auto& ae : submit_elided_anchored) {
                    if (ae.start_addr < submit_lo || ae.end_addr > submit_hi ||
                        ae.end_addr <= ae.start_addr) {
                        continue;
                    }
                    const u32 el_off = static_cast<u32>((ae.start_addr - submit_lo) >> 2);
                    const u32 el_end = static_cast<u32>((ae.end_addr - submit_lo) >> 2);
                    bool overlaps_span = false;
                    for (const auto& sp : slices) {
                        if (!(el_end <= sp.dcb_off || el_off >= sp.dcb_off + sp.dwords)) {
                            overlaps_span = true;
                            break;
                        }
                    }
                    if (!overlaps_span) {
                        ae.seg.dcb_off = el_off;
                        ae.seg.dwords = el_end - el_off;
                        pub_elided.push_back(std::move(ae.seg));
                    }
                }
                std::sort(pub_elided.begin(), pub_elided.end(),
                          [](const auto& a, const auto& b) { return a.dcb_off < b.dcb_off; });
                BbCp::ZeroCp::PublishSubmitElidedSegments(guest_dcb_addr, dwords, pub_elided);
            }
            if (collect_shadow && !pending_shadow_draws.empty()) {
                BbCp::ZeroCp::PublishSubmitShadowDraws(pending_shadow_draws, &ConsumeRecordedDraw);
            }
        }
        if (!zero_cp_asm && DirectNoHashSpanMode() && submit_stamp != 0) {
            BindSpansForSubmit(guest_dcb_addr, dwords, submit_stamp);
        }
        if (!DirectNoHashSpanMode() && DirectHleActive() && submit_stamp != 0) {
            BindUnhashedSpansForSubmitInBuckets(guest_dcb_addr, dwords, submit_stamp);
        }
    }
    return cov;
}

/// The static half of the fetch-shader witness: the attribute layout and typed formats. The draw
/// may name another V# table (per-draw words) but not another fetch shader at the same address.

namespace {
std::atomic<u32> g_last_scene_size{0};
std::atomic<u32> g_last_scene_scale_x{std::bit_cast<u32>(1.0f)};
std::atomic<u32> g_last_scene_scale_y{std::bit_cast<u32>(1.0f)};
std::atomic<u64> g_last_scale_env_sig{0};
} // namespace

namespace Detail {
void ResetLastSceneScale() noexcept {
    static const bool env_reset_fix = !bb_env_off("BB_SCENE_ENV_RESET_FIX");
    if (!env_reset_fix) {
        return;
    }
    g_last_scene_size.store(0u, std::memory_order_relaxed);
    g_last_scene_scale_x.store(std::bit_cast<u32>(1.0f), std::memory_order_relaxed);
    g_last_scene_scale_y.store(std::bit_cast<u32>(1.0f), std::memory_order_relaxed);
    g_last_scale_env_sig.store(0ull, std::memory_order_release);
}
} // namespace Detail

void PublishDrawEnv(const Instance& instance, Scheduler& scheduler, u32 page_shift,
                    u32 scene_size, u32 motion_param, const float target_scale[2],
                    bool jitter_zero, bool jitter_scene, const float jitter_ndc[2],
                    u64 ui_color_addr, u64 ui_depth_addr, u32 ui_guest_width, u32 ui_guest_height,
                    u32 ui_output_width, u32 ui_output_height, bool ui_native_ui,
                    bool ui_phase_active, u8 active_clip_space, u64 ui_trigger_vs,
                    bool ui_scaled_session) noexcept {
    (void)scheduler;
    if (!g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    if (scene_size != 0) {
        g_last_scene_size.store(scene_size, std::memory_order_relaxed);
        g_last_scene_scale_x.store(std::bit_cast<u32>(target_scale[0]), std::memory_order_relaxed);
        g_last_scene_scale_y.store(std::bit_cast<u32>(target_scale[1]), std::memory_order_relaxed);
    }
    {
        u64 sig = 0xcbf29ce484222325ull;
        auto mix = [&](u64 v) noexcept { sig = (sig ^ v) * 0x100000001b3ull; };
        mix(g_last_scene_size.load(std::memory_order_relaxed));
        mix((u64(g_last_scene_scale_x.load(std::memory_order_relaxed)) << 32) |
            u64(g_last_scene_scale_y.load(std::memory_order_relaxed)));
        mix(ui_color_addr);
        mix(ui_depth_addr);
        mix((u64(ui_output_width) << 32) | u64(ui_output_height));
        mix(u64(ui_scaled_session ? 1u : 0u));
        if (g_last_scale_env_sig.exchange(sig, std::memory_order_acq_rel) != sig) {
            BumpScaleSceneEpoch();
        }
    }
    PassEnv env{};
    // PublishPassEnv compares the whole struct: every padding byte must be deterministic.
    std::memset(&env, 0, sizeof(env));
    env.ready_layout = V2Ready::PipelineLayout();
    env.bindless_set = Bindless::Available() ? Bindless::Set() : vk::DescriptorSet{};
    env.ready_set = V2Ready::Set();
    env.table_epoch = V2Ready::PublishedEpoch();
    env.table_masks = V2Ready::PublishedTableMasks();
    env.zero_bda = V2Ready::ZeroBda();
    env.single_rows_base = RowsBaseBda();
    env.page_shift = page_shift;
    env.scene_size = scene_size;
    env.ui_motion_param = motion_param;
    env.target_scale[0] = target_scale[0];
    env.target_scale[1] = target_scale[1];
    env.jitter_zero = jitter_zero;
    env.jitter_scene = jitter_scene;
    env.jitter_ndc[0] = jitter_ndc[0];
    env.jitter_ndc[1] = jitter_ndc[1];
    // The scene mip bias decides whether a G-buffer Ready module may draw at all (RecordAllowed);
    // the recording threads see it through the environment so they can fall back per draw.
    env.scene_mip_bias_active = V2Ready::SceneMipBiasActive();
    // The jitter buffer holds one frame's phase; RecordDraw refuses a scene span recorded against
    // another frame's value (the inline path republishes the live one).
    env.frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    env.invalidation_epoch = V2Ready::InvalidationEpoch();
    env.ui_color_addr = ui_color_addr;
    env.ui_depth_addr = ui_depth_addr;
    env.ui_guest_width = ui_guest_width;
    env.ui_guest_height = ui_guest_height;
    env.ui_output_width = ui_output_width;
    env.ui_output_height = ui_output_height;
    env.ui_native_ui = ui_native_ui ? 1u : 0u;
    env.ui_phase_active = ui_phase_active ? 1u : 0u;
    env.ui_trigger_vs = ui_trigger_vs;
    env.ui_scaled_session = ui_scaled_session ? 1u : 0u;
    env.configured_scene_size =
        scene_size != 0 ? scene_size : g_last_scene_size.load(std::memory_order_relaxed);
    env.configured_scene_scale[0] =
        scene_size != 0 ? target_scale[0]
                        : std::bit_cast<float>(g_last_scene_scale_x.load(std::memory_order_relaxed));
    env.configured_scene_scale[1] =
        scene_size != 0 ? target_scale[1]
                        : std::bit_cast<float>(g_last_scene_scale_y.load(std::memory_order_relaxed));
    env.active_clip_space = active_clip_space & 1u;
    env.caps = g_caps;
    env.caps.max_viewport_width = instance.GetMaxViewportWidth();
    env.caps.max_viewport_height = instance.GetMaxViewportHeight();
    env.caps.max_framebuffer_width = instance.GetMaxFramebufferWidth();
    env.caps.max_framebuffer_height = instance.GetMaxFramebufferHeight();
    PublishPassEnv(env);
}


} // namespace Vulkan::GameVkDirect
