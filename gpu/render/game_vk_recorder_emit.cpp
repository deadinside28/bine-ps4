// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "memory/chunk_epoch.h"
#include "render/game_vk_scale_history.h"
#include "render/game_vk_recorder_internal.h"
#include "shim/bbport_settings.h"
#include "render/clip_planes.h"
#include "render/v2_direct_bindless_row.h"
#include "shader/abi_v2/spec_constants.h"
#include "shim/bbport_toggles.h"
#include "upscale/ui_composition.h"
#ifndef _WIN32
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Vulkan::GameVkDirect::Detail {

static_assert(Shader::AbiV2::DynamicColorSpecNoRow == Shader::AbiV2::ReadyCompactNoRow);

namespace {

inline bool IsProcessMainThread() noexcept {
#ifndef _WIN32
    static thread_local const bool main_thread =
        (::getpid() == static_cast<pid_t>(::syscall(SYS_gettid)));
    return main_thread;
#else
    return false;
#endif
}

inline bool WorkerSpanReadDedupEnabled() noexcept {
    return BB_ENV_CACHED_BOOL("BB_V2_WORKER_SPAN_READ_DEDUP", false);
}

inline bool RecorderSessionPackEnabled() noexcept {
    return BB_ENV_CACHED_BOOL("BB_RECORDER_SESSION_PACK", true);
}

inline bool SeedDirtyPagesEnabled() noexcept {
    return BB_ENV_CACHED_BOOL("BB_SEED_DIRTY_PAGES", true);
}

inline bool DirectUiEdgeStretchFixEnabled() noexcept {
    return BB_ENV_CACHED_BOOL("BB_D1_UI_EDGE_STRETCH_FIX", true);
}

/// Computes the per-draw UI edge-stretch parameter for D1 draws, matching
/// Rasterizer::UiEdgeStretch so full-screen pictures (>=2048px), glyph atlases,
/// stencil-masked HUD elements, and clip-disabled draws keep their 16:9 proportions
/// on any non-16:9 output (21:9, 16:10, 4:3, etc.) instead of inheriting a stale
/// env.ui_motion_param from an earlier fade/dimming draw.
u32 ComputeDirectUiMotionParam(const GameThreadCtx& ctx, const Gcn::Regs& regs,
                               const PassEnv& env, const PublishedPipeline& pub,
                               std::span<const u32> ps_ud,
                               const std::array<float, 2>& effective_scale,
                               u32 effective_scene_size) noexcept {
    if (!DirectUiEdgeStretchFixEnabled()) {
        return pub.motion_vectors ? 0u : env.ui_motion_param;
    }
    if (pub.motion_vectors || effective_scene_size != 0u ||
        env.ui_output_width == 0u || env.ui_output_height == 0u || env.ui_native_ui == 0u) {
        return 0u;
    }
    const bool in_ui_phase =
        ctx.predicted_ui_phase || (env.ui_phase_active != 0u && !ctx.ui_phase_overridden_by_scene);
    if (!in_ui_phase || (effective_scale[0] == 1.0f && effective_scale[1] == 1.0f)) {
        return 0u;
    }
    const auto edges = UiComposition::ScreenEdges(env.ui_output_width, env.ui_output_height);
    if (edges[0] >= 1.0f && edges[1] >= 1.0f) {
        return 0u;
    }
    const auto& vp = regs.viewports[0];
    UiComposition::EdgeStretchInput in{};
    in.output_width = env.ui_output_width;
    in.output_height = env.ui_output_height;
    in.native_ui = true;
    in.native_viewport = UiComposition::NativeViewport(vp.xscale * 2.0f, vp.yscale * 2.0f);
    in.clip_disabled = regs.IsClipDisabled();
    in.motion_vectors = pub.motion_vectors != 0;
    in.stencil_active = regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
    in.allow_big_textures = BbToggle::Experiment(32);
    in.y_down = vp.yscale > 0.0f;
    if (!in.native_viewport || in.clip_disabled || in.stencil_active) {
        return 0u;
    }
    if (!in.allow_big_textures && pub.ps_pgm_addr != 0u) {
        const auto* const ps_stage =
            pub.pipeline != nullptr ? pub.pipeline->GetStages()[u32(Shader::SwStage::Fragment)]
                                    : nullptr;
        const bool stage_has_images = ps_stage != nullptr && !ps_stage->images.empty();
        if (const ProgramWitness* const ps_w = FindProgramWitness(pub.ps_pgm_addr);
            ps_w != nullptr && ps_w->valid) {
            bool found_sampled = false;
            for (const auto& res : ps_w->ready_resources) {
                if (res.kind != u8(ShaderV2::DescriptorKind::SampledImage)) {
                    continue;
                }
                found_sampled = true;
                in.has_primary_texture = true;
                std::array<u32, 8> dwords{};
                if (!WitnessResourceWords(res, ps_ud, dwords)) {
                    in.primary_texture_known = false;
                    break;
                }
                Gcn::Image tex{};
                static_assert(sizeof(tex) == sizeof(dwords));
                std::memcpy(&tex, dwords.data(), sizeof(tex));
                if (!tex.Valid()) {
                    continue;
                }
                const u32 w = u32(tex.width) + 1u;
                const u32 h = u32(tex.height) + 1u;
                if (in.primary_tex_width == 0u || w >= 2048u || h >= 2048u) {
                    in.primary_texture_known = true;
                    in.primary_tex_width = w;
                    in.primary_tex_height = h;
                }
                if (w >= 2048u || h >= 2048u) {
                    break;
                }
            }
            if (!found_sampled && stage_has_images) {
                in.has_primary_texture = true;
                in.primary_texture_known = false;
            }
        } else if (stage_has_images) {
            in.has_primary_texture = true;
            in.primary_texture_known = false;
        }
    }
    return UiComposition::DrawEdgeParam(in);
}

void RefreshSessionFlags(GameThreadCtx& c, const PassEnv& e) noexcept {
    const u64 inv_key = e.invalidation_epoch ^ (u64(bb_env_cache_epoch()) << 32);
    if ((c.session_flags & GameThreadCtx::kSessInitialized) != 0ull &&
        c.session_flags_frame == e.frame &&
        c.session_flags_inv_epoch == inv_key) {
        return;
    }
    u64 f = GameThreadCtx::kSessInitialized;
    if (GetMode() == Mode::Verify) f |= GameThreadCtx::kSessModeVerify;
    if (ReportEnabled()) f |= GameThreadCtx::kSessReport;
    if (DbCtlFilterEnabled()) f |= GameThreadCtx::kSessDbCtlFilter;
    if (TmaskInPassActive()) f |= GameThreadCtx::kSessTmaskInPass;
    if (SmaskInPassEnabled()) f |= GameThreadCtx::kSessSmaskInPass;
    if (Shadow1PassEnabled()) f |= GameThreadCtx::kSessShadow1Pass;
    if (IndirectSpanEnabled()) f |= GameThreadCtx::kSessIndirectSpan;
    if (HostPrepEnabled()) f |= GameThreadCtx::kSessHostPrep;
    if (HostPrepV2Enabled()) f |= GameThreadCtx::kSessHostPrepV2;
    if (HostPrepMultiEnabled()) f |= GameThreadCtx::kSessHostPrepMulti;
    if (VbIbFastEnabled()) f |= GameThreadCtx::kSessVbIbFast;
    if (DynDiffEnabled()) f |= GameThreadCtx::kSessDynDiff;
    if (ScaleKeyEnabled()) f |= GameThreadCtx::kSessScaleKey;
    if (MotionKeyEnabled()) f |= GameThreadCtx::kSessMotionKey;
    if (MotionDynamicEnabled()) f |= GameThreadCtx::kSessMotionDynamic;
    if (SpanOcclusionActive()) f |= GameThreadCtx::kSessSpanOcclusion;
    if (V2Ready::PassParamsBdaUsable()) f |= GameThreadCtx::kSessPassParamsBda;
    if (SkipUnusedPrepInputEnabled()) f |= GameThreadCtx::kSessSkipUnusedInput;
    if (RecordDrawDeltaEnabled()) f |= GameThreadCtx::kSessRecordDrawDelta;
    if (SrtMaterialCacheEnabled()) f |= GameThreadCtx::kSessSrtMaterialCache;
    if (PrimaryWorkerStreamsEnabled()) f |= GameThreadCtx::kSessPrimaryStreams;
    if (PrimaryStreamComputeEnabled()) f |= GameThreadCtx::kSessPrimaryCompute;
    if (ZeroIndexEnabled()) f |= GameThreadCtx::kSessZeroIndex;
    if (EarlyRejectEnabled()) f |= GameThreadCtx::kSessEarlyReject;
    if (ResCacheEnabled()) f |= GameThreadCtx::kSessResCache;
    if (StateMemoEnabled()) f |= GameThreadCtx::kSessStateMemo;
    if (WitnessEnabled()) f |= GameThreadCtx::kSessWitness;
    if (WitnessKeyEnabled()) f |= GameThreadCtx::kSessWitnessKey;
    if (DrawCacheEnabled()) f |= GameThreadCtx::kSessDrawCache;
    if (DrawCacheOptEnabled()) f |= GameThreadCtx::kSessDrawCacheOpt;
    if (GateFilterEnabled()) f |= GameThreadCtx::kSessGateFilter;
    if (LastTokenEnabled()) f |= GameThreadCtx::kSessLastToken;
    if (PrepRowCacheEnabled()) f |= GameThreadCtx::kSessPrepRowCache;
    if (PrepTemplateEnabled()) f |= GameThreadCtx::kSessPrepTemplate;
    if (PrepReuseEnabled()) f |= GameThreadCtx::kSessPrepReuse;
    if (SeedCacheEnabled()) f |= GameThreadCtx::kSessSeedCache;
    if (GpuVbIbEnabled()) f |= GameThreadCtx::kSessGpuVbIb;
    if (HwVfetchTwinEnabled()) f |= GameThreadCtx::kSessHwVfetchTwin;
    if (ShadowSkipEnabled()) f |= GameThreadCtx::kSessShadowSkip;
    if (V2DirectBindless::FastEnabled()) f |= GameThreadCtx::kSessDirectBindless;
    if (PipeMemoEnabled()) f |= GameThreadCtx::kSessPipeMemo;
    if (ClipSpaceDualEnabled()) f |= GameThreadCtx::kSessClipSpaceDual;
    if (StaticsMaskEnabled()) f |= GameThreadCtx::kSessStaticsMask;
    if (GpuVbHwEnabled()) f |= GameThreadCtx::kSessGpuVbHw;
    if (OcclusionBatchEnabled()) f |= GameThreadCtx::kSessOcclusionBatch;
    if (SpanOcclusionEnabled()) f |= GameThreadCtx::kSessSpanOccFlag;
    if (RangeSkipEnabled()) f |= GameThreadCtx::kSessRangeSkip;
    if (SpanOccEdgeFixEnabled()) f |= GameThreadCtx::kSessSpanOccEdgeFix;
    if (PreDispatchEnabled()) f |= GameThreadCtx::kSessPreDispatch;
    if (PrepNoZeroEnabled()) f |= GameThreadCtx::kSessPrepNoZero;
    if (TemplateExtEnabled()) f |= GameThreadCtx::kSessTemplateExt;
    if (RecorderSessionPackEnabled()) f |= GameThreadCtx::kSessSessionPack;
    if (SeedDirtyPagesEnabled()) f |= GameThreadCtx::kSessSeedDirtyPages;
    if (ReadVbMirrorsEnabled()) f |= GameThreadCtx::kSessReadVbMirrors;
    if (DirtyFastPathEnabled()) f |= GameThreadCtx::kSessDirtyFastPath;
    if (MultiDrawEnabled()) f |= GameThreadCtx::kSessMultiDraw;
    c.session_flags = f;
    c.session_flags_frame = e.frame;
    c.session_flags_inv_epoch = inv_key;
}

/// Global lock-free per-effective_regs dirty-page tracker (zero TLS footprint in libbbgpu.so,
/// zero layout change in GameThreadCtx). Each GameThreadCtx serializes access to its own
/// `effective_regs` under `ctx_mutex`.
struct alignas(64) RecorderEds3Slot {
    std::atomic<const GameThreadCtx*> owner{nullptr};
    u64 span_seq{0};
    VkCommandBuffer raw_cmd{VK_NULL_HANDLE};
    vk::PolygonMode poly{vk::PolygonMode::eFill};
    vk::ProvokingVertexModeEXT prov{vk::ProvokingVertexModeEXT::eFirstVertex};
    bool clip{true}, neg_one{false}, clamp{false}, valid{false};
};
std::array<RecorderEds3Slot, 128> g_rec_eds3_slots{};

RecorderEds3Slot* LookupRecEds3Slot(const GameThreadCtx& ctx) noexcept {
    const std::size_t b = (reinterpret_cast<std::uintptr_t>(&ctx) >> 6) & 127u;
    for (std::size_t i = 0; i < 128u; ++i) {
        auto& s = g_rec_eds3_slots[(b + i) & 127u];
        const GameThreadCtx* cur = s.owner.load(std::memory_order_acquire);
        if (cur == &ctx) return &s;
        if (cur == nullptr &&
            (s.owner.compare_exchange_strong(cur, &ctx, std::memory_order_acq_rel,
                                             std::memory_order_acquire) || cur == &ctx)) {
            return &s;
        }
    }
    return nullptr;
}

struct SeedDirtyPageSlot {
    std::atomic<Gcn::Regs*> owner{nullptr};
    u64 base_epoch = ~u64{0};
    u64 stream_serial = ~u64{0};
    std::array<u64, 2> nondefault_lines{~0ull, ~0ull};
    bool initialized = false;
};

constexpr u32 kSeedDirtySlotCount = 128u;
std::array<SeedDirtyPageSlot, kSeedDirtySlotCount> g_seed_dirty_slots{};

SeedDirtyPageSlot* FindSeedDirtySlot(Gcn::Regs* regs, bool allocate) noexcept {
    if (regs == nullptr) {
        return nullptr;
    }
    const u64 h = (reinterpret_cast<uintptr_t>(regs) >> 6) * 0x9E3779B97F4A7C15ull;
    const u32 start = u32((h ^ (h >> 32)) & (kSeedDirtySlotCount - 1u));
    for (u32 probe = 0; probe < kSeedDirtySlotCount; ++probe) {
        SeedDirtyPageSlot& s = g_seed_dirty_slots[(start + probe) & (kSeedDirtySlotCount - 1u)];
        Gcn::Regs* const cur = s.owner.load(std::memory_order_acquire);
        if (cur == regs) {
            return &s;
        }
        if (cur == nullptr && !allocate) {
            break;
        }
    }
    if (!allocate) {
        return nullptr;
    }
    for (u32 probe = 0; probe < kSeedDirtySlotCount; ++probe) {
        SeedDirtyPageSlot& s = g_seed_dirty_slots[(start + probe) & (kSeedDirtySlotCount - 1u)];
        Gcn::Regs* expected = nullptr;
        if (s.owner.compare_exchange_strong(expected, regs, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
            s.initialized = false;
            s.base_epoch = ~u64{0};
            s.stream_serial = ~u64{0};
            s.nondefault_lines = {~0ull, ~0ull};
            return &s;
        }
        if (expected == regs) {
            return &s;
        }
    }
    return nullptr;
}

std::array<u64, 2> ComputeDrawRegsDirtyMask() noexcept {
    std::array<u64, 2> mask{0ull, 0ull};
    const Gcn::Regs& ref = Gcn::DefaultRegs();
    const auto* const base = reinterpret_cast<const u8*>(ref.CompactData());
    const auto mark_field = [&](const void* field_ptr, std::size_t bytes) noexcept {
        const std::size_t off = static_cast<std::size_t>(
            reinterpret_cast<const u8*>(field_ptr) - base);
        const u32 first_line = static_cast<u32>(off >> 6);
        const u32 last_line = static_cast<u32>((off + bytes - 1u) >> 6);
        for (u32 line = first_line; line <= last_line && line < Gcn::kCompactNumLines; ++line) {
            mask[line >> 6] |= (1ull << (line & 63u));
        }
    };
    mark_field(&ref.vs_program, sizeof(ref.vs_program));
    mark_field(&ref.ps_program, sizeof(ref.ps_program));
    mark_field(&ref.hs_program, sizeof(ref.hs_program));
    mark_field(&ref.gs_program, sizeof(ref.gs_program));
    mark_field(&ref.es_program, sizeof(ref.es_program));
    mark_field(&ref.ls_program, sizeof(ref.ls_program));
    mark_field(&ref.index_base_address, sizeof(ref.index_base_address));
    mark_field(&ref.index_buffer_type, sizeof(ref.index_buffer_type));
    mark_field(&ref.num_indices, sizeof(ref.num_indices));
    mark_field(&ref.num_instances, sizeof(ref.num_instances));
    mark_field(&ref.index_offset, sizeof(ref.index_offset));
    return mask;
}

const std::array<u64, 2>& DrawRegsDirtyMask() noexcept {
    static const std::array<u64, 2> mask = ComputeDrawRegsDirtyMask();
    return mask;
}

void InvalidateSeededDirtyPages(Gcn::Regs& seeded) noexcept {
    if (SeedDirtyPageSlot* const s = FindSeedDirtySlot(&seeded, false)) {
        s->initialized = false;
        s->nondefault_lines = {~0ull, ~0ull};
    }
}

void NoteSeededDrawRegsApplied(Gcn::Regs& seeded, bool dirty_pages_on) noexcept {
    if (!dirty_pages_on) {
        return;
    }
    if (SeedDirtyPageSlot* const s = FindSeedDirtySlot(&seeded, false);
        s != nullptr && s->initialized) {
        const auto& dm = DrawRegsDirtyMask();
        s->nondefault_lines[0] |= dm[0];
        s->nondefault_lines[1] |= dm[1];
    }
}

void SyncSeededRegsFromStream(Gcn::Regs& seeded, const DcbStream& stream, bool dirty_pages_on,
                              u64 base_epoch) noexcept {
    if (!dirty_pages_on || !stream.dirty_lines_tracked) {
        std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
        InvalidateSeededDirtyPages(seeded);
        return;
    }
    SeedDirtyPageSlot* const slot = FindSeedDirtySlot(&seeded, true);
    if (slot == nullptr) {
        std::memcpy(&seeded, &stream.shadow, sizeof(seeded));
        return;
    }
    const bool clear_state_or_epoch_reset =
        !slot->initialized || slot->base_epoch != base_epoch ||
        slot->stream_serial != stream.serial ||
        (stream.dirty_flags & DirtyFlags::kAll) == DirtyFlags::kAll;
    if (clear_state_or_epoch_reset) {
        seeded.SetDefaults();
        slot->nondefault_lines = {0ull, 0ull};
        slot->base_epoch = base_epoch;
        slot->stream_serial = stream.serial;
        slot->initialized = true;
    }
    const u32* const def = Gcn::DefaultRegs().CompactData();
    const u32* const from = stream.shadow.CompactData();
    u32* const dst = seeded.CompactData();
    static constexpr u64 kValidMask0 = ~0ull;
    static constexpr u64 kValidMask1 = (1ull << (Gcn::kCompactNumLines - 64u)) - 1ull;
    for (u32 w = 0; w < 2u; ++w) {
        const u64 valid_mask = (w == 0u) ? kValidMask0 : kValidMask1;
        // Include compact lines 0..3 (sink [0..63]) so unmapped PM4 sink words match full memcpy.
        const u64 target_mask =
            ((w == 0u) ? (stream.dirty_lines[0] | 0xFull) : stream.dirty_lines[1]) & valid_mask;
        u64 copy_bits = target_mask;
        while (copy_bits != 0ull) {
            const u32 bit = static_cast<u32>(std::countr_zero(copy_bits));
            copy_bits &= copy_bits - 1ull;
            const u32 line = (w << 6) + bit;
            std::memcpy(dst + line * Gcn::kCompactLineWords,
                        from + line * Gcn::kCompactLineWords,
                        Gcn::kCompactLineWords * sizeof(u32));
        }
        u64 clear_bits = (slot->nondefault_lines[w] & ~target_mask) & valid_mask;
        while (clear_bits != 0ull) {
            const u32 bit = static_cast<u32>(std::countr_zero(clear_bits));
            clear_bits &= clear_bits - 1ull;
            const u32 line = (w << 6) + bit;
            std::memcpy(dst + line * Gcn::kCompactLineWords,
                        def + line * Gcn::kCompactLineWords,
                        Gcn::kCompactLineWords * sizeof(u32));
        }
        slot->nondefault_lines[w] = target_mask;
    }
}

struct SrtMaterialExtracted {
    bool ok = false;
    u8 root_count = 0;
    u64 inline_hash = 0;
    std::array<u64, 8> roots{};
    std::array<u32, 8> sizes{};
};

/// Extracts external SRT 64 KiB chunk spans and mixes all inline SGPR words + exact descriptor
/// table addresses without touching guest memory. Enables O(1) LastDrawToken and 256-slot
/// SrtMaterialCache hits for SRT shaders while ChunkEpoch::StampHolds holds.
bool ExtractSrtMaterialInfo(const FetchWitness* fetch_witness,
                            const ProgramWitness* vs_witness,
                            const ProgramWitness* ps_witness,
                            const ProgramWitness* hs_witness,
                            const ProgramWitness* ds_witness,
                            const ProgramWitness* gs_witness,
                            u64 hs_pgm, u64 ds_pgm, u64 gs_pgm,
                            std::span<const u32> vs_ud,
                            std::span<const u32> ps_ud,
                            std::span<const u32> hs_ud,
                            std::span<const u32> ds_ud,
                            std::span<const u32> gs_ud,
                            SrtMaterialExtracted& out,
                            bool direct_mix_fast) noexcept {
    out.ok = false;
    out.root_count = 0;
    out.inline_hash = 0;
    const auto mix_val = [direct_mix_fast](u64 cur, u64 v) noexcept -> u64 {
        if (direct_mix_fast) {
            u64 x = cur ^ (v + 0x9E3779B97F4A7C15ull + (cur << 6) + (cur >> 2));
            return (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        }
        return WitnessMix(cur, v);
    };
    const bool hotpath_opt = GameVkHotpathOptEnabled();
    std::array<u64, 8> root_chunks{};
    std::array<u64, 8> root_ends{};
    u64 h = 0x5352544D41543031ull;
    if (hs_pgm != 0 || ds_pgm != 0 || gs_pgm != 0) {
        h = mix_val(h, hs_pgm);
        h = mix_val(h, ds_pgm);
        h = mix_val(h, gs_pgm);
    }
    const auto add_span = [&](u64 va, u32 bytes) noexcept -> bool {
        h = mix_val(h, va);
        if (bytes == 0) {
            return true;
        }
        const u64 end = va + bytes;
        if (end < va) {
            return false;
        }
        const u64 chunk = va >> 16;
        const bool single_chunk = ((end - 1u) >> 16) == chunk;
        if (single_chunk && out.root_count > 0) {
            for (u32 i = out.root_count; i-- > 0;) {
                if (root_chunks[i] == chunk) {
                    const u64 nb = std::min(out.roots[i], va);
                    const u64 ne = std::max(root_ends[i], end);
                    out.roots[i] = nb;
                    root_ends[i] = ne;
                    out.sizes[i] = static_cast<u32>(ne - nb);
                    return true;
                }
            }
        }
        if (out.root_count >= out.roots.size()) {
            return false;
        }
        out.roots[out.root_count] = va;
        root_ends[out.root_count] = end;
        root_chunks[out.root_count] = single_chunk ? chunk : ~0ull;
        out.sizes[out.root_count] = bytes;
        ++out.root_count;
        return true;
    };

    if (fetch_witness != nullptr) {
        const u32* const vs_ptr = vs_ud.data();
        const std::size_t vs_sz = vs_ud.size();
        for (const WitnessAttribute& attr : fetch_witness->attributes) {
            const u32 sgpr = attr.sgpr_base;
            if (sgpr + 1u >= vs_sz) {
                return false;
            }
            const u64 table =
                (u64(vs_ptr[sgpr]) | (u64(vs_ptr[sgpr + 1u]) << 32)) & kFetchAddressMask;
            if (table == 0) {
                h = mix_val(h, 0x4E554C4C46544348ull);
            } else if (!add_span(table + u64(attr.dword_offset) * 4u, 16u)) {
                return false;
            }
        }
    }

    const auto scan_stage = [&](const ProgramWitness* witness,
                                std::span<const u32> ud) noexcept -> bool {
        if (witness == nullptr) {
            return true;
        }
        const u32* const ud_ptr = ud.data();
        const std::size_t ud_sz = ud.size();
        for (const WitnessBuffer& buf : witness->formatted_buffers) {
            const u32 count = std::min<u32>(buf.dwords, 8u);
            if (hotpath_opt && buf.contiguous_table) {
                const u32 root0 = buf.source[0];
                if (root0 + 1u >= ud_sz) {
                    return false;
                }
                const u64 table =
                    (u64(ud_ptr[root0]) | (u64(ud_ptr[root0 + 1u]) << 32)) & kFetchAddressMask;
                if (table == 0 || !add_span(table + buf.table_offset[0], count * 4u)) {
                    return false;
                }
                continue;
            }
            for (u32 w = 0; w < count; ++w) {
                if ((buf.table_mask & (1u << w)) != 0u) {
                    const u32 root = buf.source[w];
                    if (root + 1u >= ud_sz) {
                        return false;
                    }
                    const u64 table =
                        (u64(ud_ptr[root]) | (u64(ud_ptr[root + 1u]) << 32)) & kFetchAddressMask;
                    if (table == 0 || !add_span(table + buf.table_offset[w], 4u)) {
                        return false;
                    }
                } else if (w == 3u) {
                    if (buf.source[w] == ShaderV2::DescriptorBinding::FlatNone) {
                        h = mix_val(h, buf.immediate[w]);
                    } else if (buf.source[w] < ud_sz) {
                        h = mix_val(h, ud_ptr[buf.source[w]]);
                    } else {
                        return false;
                    }
                }
            }
        }
        for (const WitnessResource& res : witness->ready_resources) {
            const u32 count = std::min<u32>(res.dwords, 8u);
            if (hotpath_opt && res.contiguous_table) {
                const u32 root0 = res.source[0];
                if (root0 + 1u >= ud_sz) {
                    return false;
                }
                const u64 table =
                    (u64(ud_ptr[root0]) | (u64(ud_ptr[root0 + 1u]) << 32)) & kFetchAddressMask;
                if (table == 0 || !add_span(table + res.table_offset[0], count * 4u)) {
                    return false;
                }
                continue;
            }
            if (!hotpath_opt) {
                const u32 full_mask = (count == 32u) ? ~0u : ((1u << count) - 1u);
                if (count > 1u && (res.table_mask & full_mask) == full_mask) {
                    const u32 root0 = res.source[0];
                    const u32 off0 = res.table_offset[0];
                    bool contig = (root0 + 1u < ud_sz);
                    for (u32 w = 1; contig && w < count; ++w) {
                        if (res.source[w] != root0 || res.table_offset[w] != off0 + w * 4u) {
                            contig = false;
                        }
                    }
                    if (contig) {
                        const u64 table =
                            (u64(ud_ptr[root0]) | (u64(ud_ptr[root0 + 1u]) << 32)) &
                            kFetchAddressMask;
                        if (table == 0 || !add_span(table + off0, count * 4u)) {
                            return false;
                        }
                        continue;
                    }
                }
            }
            for (u32 w = 0; w < count; ++w) {
                if ((res.table_mask & (1u << w)) != 0u) {
                    const u32 root = res.source[w];
                    if (root + 1u >= ud_sz) {
                        return false;
                    }
                    const u64 table =
                        (u64(ud_ptr[root]) | (u64(ud_ptr[root + 1u]) << 32)) & kFetchAddressMask;
                    if (table == 0 || !add_span(table + res.table_offset[w], 4u)) {
                        return false;
                    }
                } else if (res.source[w] == ShaderV2::DescriptorBinding::FlatNone) {
                    h = mix_val(h, res.immediate[w]);
                } else if (res.source[w] < ud_sz) {
                    h = mix_val(h, ud_ptr[res.source[w]]);
                } else {
                    return false;
                }
            }
        }
        return true;
    };

    if (!scan_stage(vs_witness, vs_ud) || !scan_stage(ps_witness, ps_ud) ||
        !scan_stage(hs_witness, hs_ud) || !scan_stage(ds_witness, ds_ud) ||
        !scan_stage(gs_witness, gs_ud)) {
        return false;
    }
    out.inline_hash = h;
    out.ok = true;
    return true;
}

u32 SrtCacheSlotIndex(u64 vs, u64 ps, u64 fetch_addr, u64 inline_hash) noexcept {
    u64 h = WitnessMix(vs ^ (ps * 0x9E3779B97F4A7C15ull), fetch_addr);
    h = WitnessMix(h, inline_hash);
    return u32((h ^ (h >> 17)) & 255u);
}

} // namespace

bool BeginSpan(GameThreadCtx& ctx, const PublishedPipeline& pub,
               const PipelineRenderingFormats& formats, const PassEnv& env,
               u64 start_addr, const Gcn::Regs& regs,
               const std::array<float, 2>& effective_scale, u32 effective_scene_size,
               u32 initial_motion_param) noexcept {
    RefreshSessionFlags(ctx, env);
    RecordedSpan& span = ctx.build.span;
    span.ResetForReuse();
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
    // them is 0 (no history slot). Non-motion draws use per-draw ComputeDirectUiMotionParam.
    pass.motion_param = initial_motion_param;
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
    ++ctx.build.span_seq;
    ctx.build.flat_chunk_dedup_ok =
        V2ReadyReads::FlatRowChunksEnabled() && V2ReadyReads::ChunkTicksEnabled();
    if (ctx.build.flat_chunk_dedup_ok) {
        ctx.build.read_chunk_dedup.Reset();
    }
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
    ctx.build.chunk_inputs_omitted = false;
    ctx.build.last_cpass_bda = 0;
    ctx.build.has_last_resolved_hw_vb = false;
    ctx.build.last_resolved_hw_vb_pub = nullptr;
    ctx.build.last_emitted_draw_id = ~0u;
    ctx.build.dirty_fastpath.Reset();
    ctx.build.primary_stream = nullptr;
    ctx.build.has_primary_sig = false;
    if ((ctx.session_flags & GameThreadCtx::kSessPrimaryStreams) != 0ull &&
        (ctx.session_flags & GameThreadCtx::kSessModeVerify) == 0ull &&
        (ctx.session_flags & GameThreadCtx::kSessSpanOcclusion) == 0ull &&
        (g_scheduler == nullptr || !g_scheduler->HasCarriedScope())) {
        PrimaryPassSignature resolved_sig{};
        if (ResolvePrimaryPassSignature(regs, effective_scale.data(), resolved_sig) &&
            resolved_sig.color_count == formats.num_color_attachments) {
            bool fmt_ok = true;
            for (u32 i = 0; i < resolved_sig.color_count; ++i) {
                if (resolved_sig.colors[i].format != formats.color_formats[i]) {
                    fmt_ok = false;
                    break;
                }
            }
            const bool sig_has_depth = resolved_sig.has_depth && resolved_sig.depth.is_depth;
            const bool sig_has_stencil = resolved_sig.has_depth && resolved_sig.depth.has_stencil;
            const bool fmt_has_depth = formats.depth_format != vk::Format::eUndefined;
            const bool fmt_has_stencil = formats.stencil_format != vk::Format::eUndefined;
            if (sig_has_depth != fmt_has_depth || sig_has_stencil != fmt_has_stencil) {
                fmt_ok = false;
            }
            if (fmt_ok && sig_has_depth && resolved_sig.depth.format != formats.depth_format) {
                fmt_ok = false;
            }
            if (fmt_ok) {
                ctx.build.primary_sig = resolved_sig;
                ctx.build.has_primary_sig = true;
            }
        }
    }
    NoteOpenSpan(ctx, true, start_addr);
    return true;
}

bool ReserveSlot(GameThreadCtx& ctx, u32& out_slot) noexcept {
    SpanSlots& slots = ctx.build.slots;
    if (slots.NeedsChunk()) {
        if (slots.held) {
            // The current chunk is full: flush it and keep it as part of this span.
            if (!ctx.build.chunk_inputs_omitted) {
                FlushInputs(slots.first, slots.used);
            }
            const u64 rs_flags = ctx.session_flags;
            const bool rs_pack =
                (rs_flags & (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack)) ==
                (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack);
            const bool rs_host_prep = rs_pack
                                          ? ((rs_flags & GameThreadCtx::kSessHostPrep) != 0ull)
                                          : HostPrepEnabled();
            const bool rs_host_multi = rs_pack
                                           ? ((rs_flags & GameThreadCtx::kSessHostPrepMulti) != 0ull)
                                           : HostPrepMultiEnabled();
            const bool rs_direct_bindless =
                rs_pack ? ((rs_flags & GameThreadCtx::kSessDirectBindless) != 0ull)
                        : V2DirectBindless::FastEnabled();
            if (rs_host_prep) {
                if (ShaderV2::ReadyGpuFlatPrepVerify()) {
                    FlushVerifyRows(slots.first, slots.used);
                    if (rs_host_multi) {
                        FlushMultiVerifyRows(slots.first, slots.used);
                    }
                } else if (slots.host_ok) {
                    FlushRows(slots.first, slots.used);
                    if (rs_host_multi) {
                        FlushMultiRows(slots.first, slots.used);
                    }
                    MarkChunkHostPrepped(slots.first, slots.host_table_epoch, slots.host_inv_epoch,
                                         slots.host_ready_set, slots.host_resolve_snapshot,
                                         ctx.build.chunk_inputs_omitted);
                } else {
                    if (rs_direct_bindless) {
                        FlushRows(slots.first, slots.used);
                    }
                    ctx.build.span.any_gpu_prep_needed = true;
                }
            } else if (rs_direct_bindless) {
                FlushRows(slots.first, slots.used);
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
        ctx.build.chunk_inputs_omitted = false;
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
    if (!ctx.build.chunk_inputs_omitted) {
        FlushInputs(slots.first, slots.used);
    }
    const u64 sp_flags = ctx.session_flags;
    const bool sp_pack =
        (sp_flags & (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack)) ==
        (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack);
    const bool sp_host_multi = sp_pack
                                   ? ((sp_flags & GameThreadCtx::kSessHostPrepMulti) != 0ull)
                                   : HostPrepMultiEnabled();
    const bool sp_direct_bindless =
        sp_pack ? ((sp_flags & GameThreadCtx::kSessDirectBindless) != 0ull)
                : V2DirectBindless::FastEnabled();
    if (slots.host_ok) {
        FlushRows(slots.first, slots.used);
        if (sp_host_multi) {
            FlushMultiRows(slots.first, slots.used);
        }
        MarkChunkHostPrepped(slots.first, slots.host_table_epoch, slots.host_inv_epoch,
                             slots.host_ready_set, slots.host_resolve_snapshot,
                             ctx.build.chunk_inputs_omitted);
    } else {
        if (sp_direct_bindless) {
            FlushRows(slots.first, slots.used);
        }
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
    ctx.build.chunk_inputs_omitted = false;
    out_slot = slots.Next();
    return true;
}

bool BeginSecondary(GameThreadCtx& ctx) noexcept {
    if (ctx.build.cmdbuf) {
        return true;
    }
    const RecordProfScope<true> bine_secondary{ctx, RecordProf::SecondaryBegin};
    const u64 bs_flags = ctx.session_flags;
    const bool bs_pack =
        (bs_flags & (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack)) ==
        (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack);
    const bool bs_primary = bs_pack
                                ? ((bs_flags & GameThreadCtx::kSessPrimaryStreams) != 0ull)
                                : PrimaryWorkerStreamsEnabled();
    const bool bs_vbib_fast = bs_pack
                                  ? ((bs_flags & GameThreadCtx::kSessVbIbFast) != 0ull)
                                  : VbIbFastEnabled();
    const bool bs_pass_bda = bs_pack
                                 ? ((bs_flags & GameThreadCtx::kSessPassParamsBda) != 0ull)
                                 : V2Ready::PassParamsBdaUsable();
    if (ctx.build.has_primary_sig && bs_primary) {
        PassEnv penv{};
        if (ReadPassEnv(penv) && penv.ready_layout && g_instance != nullptr) {
            if (!ctx.primary_pool) {
                ctx.primary_pool = std::make_unique<WorkerPrimaryPool>(
                    g_instance->GetDevice(), g_instance->GetGraphicsQueueFamilyIndex());
            }
            WorkerCommandStream* const pstream = ctx.primary_pool->AcquireStream(
                [](u64 tick) noexcept { return g_scheduler == nullptr || g_scheduler->IsFree(tick); });
            if (pstream != nullptr) {
                const RecordProfScope bine_vk_begin{ctx, RecordProf::VkBeginEnd};
                if (BeginPrimaryStreamRendering(*pstream, ctx.build.primary_sig)) {
                    RecordedSpan& span = ctx.build.span;
                    span.inherited_queries = false;
                    const vk::CommandBuffer pcmd = pstream->main_cb;
                    const vk::PipelineLayout playout = penv.ready_layout;
                    if (penv.bindless_set) {
                        pcmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, playout,
                                                Shader::AbiV2::BindlessSet, penv.bindless_set, {});
                    }
                    if (penv.ready_set) {
                        pcmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, playout,
                                                Shader::AbiV2::ReadySet, penv.ready_set, {});
                    }
                    if (bs_pass_bda) {
                        u32 pass_slot = 0;
                        u64 pass_bda = 0;
                        (void)V2Ready::AllocatePassParamsSlot(span.recorded_cpass, pass_slot,
                                                              pass_bda);
                        span.pass_param_slots.push_back(SpanPassParamSlot{
                            .ring_slot = pass_slot,
                            .motion_vectors =
                                span.published != nullptr && span.published->motion_vectors != 0,
                            .cpass = span.recorded_cpass,
                        });
                        Shader::AbiV2::ReadyInlineCompactPush inline_push{};
                        inline_push.SetPassParamsBda(pass_bda);
                        pcmd.pushConstants(playout, AllGraphicsStageBits,
                                           Shader::AbiV2::ReadyInlineCompactPassBdaOffset, 8u,
                                           &inline_push);
                        ctx.build.last_cpass_bda = pass_bda;
                    } else {
                        pcmd.pushConstants(playout, AllGraphicsStageBits, 0,
                                           sizeof(span.recorded_cpass), &span.recorded_cpass);
                    }
                    ctx.build.last_cpass = span.recorded_cpass;
                    ctx.build.has_last_resolved_hw_vb = false;
                    ctx.build.last_resolved_hw_vb_pub = nullptr;
                    ctx.build.has_last_write_masks = false;
                    ctx.build.has_last_index = false;
                    ctx.build.last_emitted_draw_id = ~0u;
                    ctx.build.multi_draw.Reset();
                    ctx.build.has_last_vertex_input = false;
                    ctx.build.last_vb_count = 0;
                    ctx.build.primary_stream = pstream;
                    ctx.build.cmdbuf = pcmd;
                    return true;
                }
                ctx.primary_pool->RecycleStream(pstream, 0);
            }
        }
        // Seamless fallback to secondary command buffer when primary signature/stream is unavailable.
        ctx.build.has_primary_sig = false;
    }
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
        if (bs_pass_bda) {
            u32 pass_slot = 0;
            u64 pass_bda = 0;
            (void)V2Ready::AllocatePassParamsSlot(span.recorded_cpass, pass_slot, pass_bda);
            span.pass_param_slots.push_back(SpanPassParamSlot{
                .ring_slot = pass_slot,
                .motion_vectors = span.published != nullptr && span.published->motion_vectors != 0,
                .cpass = span.recorded_cpass,
            });
            Shader::AbiV2::ReadyInlineCompactPush inline_push{};
            inline_push.SetPassParamsBda(pass_bda);
            cmd.pushConstants(layout, AllGraphicsStageBits,
                              Shader::AbiV2::ReadyInlineCompactPassBdaOffset, 8u, &inline_push);
            ctx.build.last_cpass_bda = pass_bda;
        } else {
            cmd.pushConstants(layout, AllGraphicsStageBits, 0, sizeof(span.recorded_cpass),
                              &span.recorded_cpass);
        }
    }
    ctx.build.last_cpass = span.recorded_cpass;
    ctx.build.has_last_resolved_hw_vb = false;
    ctx.build.last_resolved_hw_vb_pub = nullptr;
    ctx.build.has_last_write_masks = false;
    // A fresh command buffer starts with no bound index/vertex buffers: the first draw must
    // emit its bindings even if the previous secondary ended with the same ones.
    ctx.build.has_last_index = false;
    ctx.build.last_emitted_draw_id = ~0u;
    ctx.build.multi_draw.Reset();
    ctx.build.has_last_vertex_input = false;
    ctx.build.last_vb_count = 0;
    ctx.build.cmdbuf = cmd;
    return true;
}

inline bool TrappedStampHolds(u64 stamp, VAddr va, u64 size) noexcept {
    static const bool strict = !bb_env_off("BB_D1_TRAPPED_STAMP_FIX");
    if (strict && (stamp & BbMem::ChunkEpoch::GlobalFlag) != 0) {
        return false;
    }
    return BbMem::ChunkEpoch::StampHolds(stamp, va, size);
}

bool RecordDrawCore(GameThreadCtx& ctx, BbCp::Op op, u32 body_words, u64 packet_addr,
                    u32 index_offset, const IndirectDrawSpec* indirect_spec) noexcept {
    const auto reject_fate = [&ctx, packet_addr](ZeroAbInlineReason reason) {
        ctx.prep_row_template.valid = false;
        ctx.last_draw_token.entry = nullptr;
        ctx.state_decode_memo.valid = false;
        ctx.build.dirty_fastpath.Reset();
        const bool report_on =
            ((ctx.session_flags &
              (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack)) ==
             (GameThreadCtx::kSessInitialized | GameThreadCtx::kSessSessionPack))
                ? ((ctx.session_flags & GameThreadCtx::kSessReport) != 0ull)
                : ReportEnabled();
        if (report_on) {
            NoteDrawFate(packet_addr, reason);
        }
        return false;
    };
    const RecordProfScope bine_prof{ctx, RecordProf::RecordDraw};
    DcbStream& stream = ctx.streams.Active();
    const bool indexed = IsIndexedDraw(op);

    bool env_ok = false;
    {
        const RecordProfScope bine_env{ctx, RecordProf::ReadPassEnv};
        env_ok = ReadPassEnvCached(ctx.cached_pass_env_seq, ctx.cached_pass_env);
    }
    const PassEnv& env = ctx.cached_pass_env;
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
    RefreshSessionFlags(ctx, env);
    const u64 sess_flags = ctx.session_flags;
    const bool sess_pack = (sess_flags & GameThreadCtx::kSessSessionPack) != 0ull;
    const bool sess_seed_dirty = (sess_flags & GameThreadCtx::kSessSeedDirtyPages) != 0ull;
    const bool sess_verify = (sess_flags & GameThreadCtx::kSessModeVerify) != 0ull;
    const bool sess_report = (sess_flags & GameThreadCtx::kSessReport) != 0ull;
    const bool sess_tmask = (sess_flags & GameThreadCtx::kSessTmaskInPass) != 0ull;
    const bool sess_smask = (sess_flags & GameThreadCtx::kSessSmaskInPass) != 0ull;
    const bool sess_indirect_span = (sess_flags & GameThreadCtx::kSessIndirectSpan) != 0ull;
    const bool sess_host_prep = (sess_flags & GameThreadCtx::kSessHostPrep) != 0ull;
    const bool sess_host_prep_v2 = (sess_flags & GameThreadCtx::kSessHostPrepV2) != 0ull;
    const bool sess_host_prep_multi = (sess_flags & GameThreadCtx::kSessHostPrepMulti) != 0ull;
    const bool sess_vbib_fast = (sess_flags & GameThreadCtx::kSessVbIbFast) != 0ull;
    const bool sess_dyn_diff = (sess_flags & GameThreadCtx::kSessDynDiff) != 0ull;
    const bool sess_scale_key = (sess_flags & GameThreadCtx::kSessScaleKey) != 0ull;
    const bool sess_motion_key = (sess_flags & GameThreadCtx::kSessMotionKey) != 0ull;
    const bool sess_motion_dyn = (sess_flags & GameThreadCtx::kSessMotionDynamic) != 0ull;
    const bool sess_span_occ = (sess_flags & GameThreadCtx::kSessSpanOcclusion) != 0ull;
    const bool sess_pass_bda = (sess_flags & GameThreadCtx::kSessPassParamsBda) != 0ull;
    const bool sess_skip_input = (sess_flags & GameThreadCtx::kSessSkipUnusedInput) != 0ull;
    const bool sess_row_delta = (sess_flags & GameThreadCtx::kSessRecordDrawDelta) != 0ull;
    const bool sess_srt_cache = (sess_flags & GameThreadCtx::kSessSrtMaterialCache) != 0ull;
    const bool sess_zero_index =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessZeroIndex) != 0ull) : ZeroIndexEnabled();
    const bool sess_early_reject =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessEarlyReject) != 0ull) : EarlyRejectEnabled();
    const bool sess_res_cache =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessResCache) != 0ull) : ResCacheEnabled();
    const bool sess_state_memo =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessStateMemo) != 0ull) : StateMemoEnabled();
    const bool sess_witness =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessWitness) != 0ull) : WitnessEnabled();
    const bool sess_witness_key =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessWitnessKey) != 0ull) : WitnessKeyEnabled();
    const bool sess_draw_cache =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessDrawCache) != 0ull) : DrawCacheEnabled();
    const bool sess_draw_cache_opt =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessDrawCacheOpt) != 0ull)
                  : DrawCacheOptEnabled();
    const bool sess_gate_filter =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessGateFilter) != 0ull) : GateFilterEnabled();
    const bool sess_last_token =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessLastToken) != 0ull) : LastTokenEnabled();
    const bool sess_prep_row_cache =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessPrepRowCache) != 0ull)
                  : PrepRowCacheEnabled();
    const bool sess_prep_template =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessPrepTemplate) != 0ull)
                  : PrepTemplateEnabled();
    const bool sess_prep_reuse =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessPrepReuse) != 0ull) : PrepReuseEnabled();
    const bool sess_seed_cache =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessSeedCache) != 0ull) : SeedCacheEnabled();
    const bool sess_gpu_vb_ib =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessGpuVbIb) != 0ull) : GpuVbIbEnabled();
    const bool sess_hw_vfetch_twin =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessHwVfetchTwin) != 0ull)
                  : HwVfetchTwinEnabled();
    const bool sess_shadow_skip =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessShadowSkip) != 0ull) : ShadowSkipEnabled();
    const bool sess_direct_bindless =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessDirectBindless) != 0ull)
                  : V2DirectBindless::FastEnabled();
    const bool sess_pipe_memo =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessPipeMemo) != 0ull) : PipeMemoEnabled();
    const bool sess_clip_dual =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessClipSpaceDual) != 0ull)
                  : ClipSpaceDualEnabled();
    const bool sess_statics_mask =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessStaticsMask) != 0ull) : StaticsMaskEnabled();
    const bool sess_gpu_vb_hw =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessGpuVbHw) != 0ull) : GpuVbHwEnabled();
    const bool sess_occ_batch =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessOcclusionBatch) != 0ull)
                  : OcclusionBatchEnabled();
    const bool sess_span_occ_flag =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessSpanOccFlag) != 0ull)
                  : SpanOcclusionEnabled();
    const bool sess_range_skip =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessRangeSkip) != 0ull) : RangeSkipEnabled();
    const bool sess_occ_edge_fix =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessSpanOccEdgeFix) != 0ull)
                  : SpanOccEdgeFixEnabled();
    const bool sess_pre_dispatch =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessPreDispatch) != 0ull) : PreDispatchEnabled();
    const bool sess_prep_no_zero =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessPrepNoZero) != 0ull) : PrepNoZeroEnabled();
    const bool sess_tpl_ext =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessTemplateExt) != 0ull) : TemplateExtEnabled();
    const bool sess_read_vb_mirrors =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessReadVbMirrors) != 0ull)
                  : ReadVbMirrorsEnabled();
    const bool sess_multi_draw =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessMultiDraw) != 0ull)
                  : MultiDrawEnabled();
    const bool sess_dirty_fastpath =
        sess_pack ? ((sess_flags & GameThreadCtx::kSessDirtyFastPath) != 0ull)
                  : DirtyFastPathEnabled();
    const bool sess_dirty_fp_v2 = DirtyFastPathV2Enabled();
    const u64 seed_base_epoch =
        env.invalidation_epoch ^ (u64(env.table_epoch) << 32);
    (void)sess_indirect_span;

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
    const auto is_special_draw_pass = [](const Gcn::Regs& r) noexcept -> bool {
        using Mode = Gcn::ColorControl::OperationMode;
        switch (r.color_control.mode) {
        case Mode::EliminateFastClear:
        case Mode::FmaskDecompress:
        case Mode::Resolve:
            return true;
        default:
            break;
        }
        if (r.primitive_type == Gcn::PrimitiveType::None) {
            return true;
        }
        if (r.color_control.mode == Mode::Disable) {
            const auto& db = r.depth_buffer;
            const auto& force = r.depth_render_override;
            const bool depth_copy =
                force.force_z_dirty && force.force_z_valid && db.DepthValid() &&
                db.DepthWriteValid() && db.DepthAddress() != db.DepthWriteAddress();
            const bool stencil_copy =
                force.force_stencil_dirty && force.force_stencil_valid && db.StencilValid() &&
                db.StencilWriteValid() && db.StencilAddress() != db.StencilWriteAddress();
            if (depth_copy || stencil_copy) {
                return true;
            }
        }
        return false;
    };
    {
        using Mode = Gcn::ColorControl::OperationMode;
        const bool known_cb_ctl = stream.clear_state_seen || stream.Has(0xA202);
        const bool known_prim = stream.clear_state_seen || stream.Has(0xC242);
        const bool known_db_ov = stream.clear_state_seen || stream.Has(0xA003);
        const Mode cb_mode = stream.shadow.color_control.mode;
        const bool stream_special_cb =
            known_cb_ctl && (cb_mode == Mode::EliminateFastClear ||
                             cb_mode == Mode::FmaskDecompress || cb_mode == Mode::Resolve);
        const bool stream_none_prim =
            known_prim && stream.shadow.primitive_type == Gcn::PrimitiveType::None;
        const auto& force = stream.shadow.depth_render_override;
        const bool stream_db_copy_ov =
            known_db_ov &&
            ((force.force_z_dirty && force.force_z_valid) ||
             (force.force_stencil_dirty && force.force_stencil_valid)) &&
            (!known_cb_ctl || cb_mode == Mode::Disable);
        if (stream_special_cb || stream_none_prim || stream_db_copy_ov) {
            g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("state", "pass_op", stream, nullptr);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    const bool is_indirect = indirect_spec != nullptr && indirect_spec->active;
    const u16 ind_vtx_sgpr = is_indirect ? indirect_spec->vertex_sgpr_offset : 0u;
    const u16 ind_inst_sgpr = is_indirect ? indirect_spec->instance_sgpr_offset : 0u;
    const u64 ind_pipe_key =
        PackIndirectPipelineKey(is_indirect, ind_vtx_sgpr, ind_inst_sgpr);
    if (!is_indirect && sess_zero_index && stream.shadow.num_indices == 0 && ctx.build.open &&
        ctx.build.span.draws != 0) {
        RecordedSpan& span = ctx.build.span;
        span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
        span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
        return true;
    }
    if (sess_early_reject &&
        ((indexed && (stream.shadow.index_base_address.Address<u64>() == 0 ||
                      stream.shadow.num_indices == 0)) ||
         (!is_indirect && !indexed && stream.shadow.num_indices == 0))) {
        g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
        ReportDrawReject("index", "slice", stream, nullptr, 0);
        return reject_fate(ZeroAbInlineReason::RecIndex);
    }

    if (sess_res_cache && ctx.res_cache == nullptr) {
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
            sess_state_memo && sm.valid && sm.stream_serial == stream.serial && sm.vs == vs &&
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
                if (motion_class == MotionClass::Dynamic && !sess_motion_dyn) {
                    g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
                    g_count.pipe_miss.fetch_add(1, std::memory_order_relaxed);
                    g_count.pipe_miss_motion.fetch_add(1, std::memory_order_relaxed);
                    ReportDrawReject("pipe_miss", "motion_dynamic", stream, nullptr);
                    return reject_fate(ZeroAbInlineReason::RecOther);
                }
            }
            motion_draw = motion_class == MotionClass::Static ||
                          (motion_class == MotionClass::Dynamic && sess_motion_dyn);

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

            if (sess_state_memo) {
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

    const bool witness_key_active = sess_witness && sess_witness_key;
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
    const DrawResTags* active_res_tags = &draw_res_tags;
    bool draw_cache_hit = false;
    bool draw_cache_key_ready = false;
    DrawCache::Key draw_cache_key{};
    u32 draw_cache_set = 0;
    DrawCache::Entry* draw_cache_slot = nullptr;
    const FetchWitness* token_fetch_w = nullptr;
    const ProgramWitness* token_vs_w = nullptr;
    const ProgramWitness* token_ps_w = nullptr;
    u64 token_mat_hash = 0;
    bool last_token_hit = false;
    SrtMaterialExtracted srt_extracted{};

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
        NoteSeededDrawRegsApplied(seeded, sess_seed_dirty);
    };

    DirtyFastPathDecision fp_dec{};
    bool pipe_mru_hit = false;
    bool fp_registered_ready = false;
    const PipeMruEntry* mru_hit_entry = nullptr;
    auto& fp = ctx.build.dirty_fastpath;
    if (sess_dirty_fastpath && !is_indirect && !sess_verify && !sess_gate_filter &&
        ctx.build.open && ctx.build.any_draw) {
        if (sess_report) {
            BB_GVK_INC(ctx, dirty_fp_total);
        }
        const u64 live_dir_gen_fp = DirectoryGeneration();
        const u32 cur_instances_fp = stream.shadow.num_instances.NumInstances();
        const bool cur_instanced_fp = cur_instances_fp > 1;
        const u8 cur_motion_class_fp = u8(motion_class);
        if (fp.key.valid && fp.pub != nullptr) {
            const ResCache::Epoch live_res_epoch_fp = CaptureResEpoch();
            bool srt_holds_fp = !fp.key.has_external_table;
            if (fp.key.has_external_table && fp.srt_valid) {
                srt_holds_fp = true;
                for (u32 k = 0; k < fp.srt_root_count; ++k) {
                    if (fp.srt_roots[k] != 0 &&
                        !TrappedStampHolds(fp.srt_epochs[k], fp.srt_roots[k], fp.srt_sizes[k])) {
                        srt_holds_fp = false;
                        break;
                    }
                }
            }
            bool fetch_tables_hold_fp = true;
            if (ctx.build.has_last_resolved_hw_vb) {
                for (u32 k = 0; k < ctx.build.last_resolved_hw_vb_table_count; ++k) {
                    const auto& ts = ctx.build.last_resolved_hw_vb_tables[k];
                    if (ts.va != 0 && !TrappedStampHolds(ts.stamp, ts.va, ts.bytes)) {
                        fetch_tables_hold_fp = false;
                        break;
                    }
                }
            }
            const DirtyFastPathLive fp_live{
                .enabled = true,
                .span_open = true,
                .any_draw = true,
                .is_indirect = false,
                .res_epoch_match = fp.has_material_snapshot && (fp.res_epoch == live_res_epoch_fp),
                .res_tags_valid = fp.has_material_snapshot && fp.res_tags.StillValid(),
                .srt_stamps_hold = srt_holds_fp,
                .fetch_table_stamps_hold = fetch_tables_hold_fp,
                .self_contained = self_contained,
                .instanced = cur_instanced_fp,
                .scene_mip_bias_active = env.scene_mip_bias_active,
                .motion_class = cur_motion_class_fp,
                .stream_serial = stream.serial,
                .pass_env_seq = ctx.cached_pass_env_seq,
                .directory_generation = live_dir_gen_fp,
                .static_regs_version = stream.static_regs_version,
                .dynamic_version = stream.dynamic_version,
                .vs = vs,
                .ps = ps,
                .hs = hs,
                .ds = ds,
                .gs = gs,
                .fetch_addr = fetch_addr,
                .dirty_flags = stream.dirty_flags,
                .dirty_vs_ud_slots = stream.dirty_vs_ud_slots,
                .dirty_ps_ud_slots = stream.dirty_ps_ud_slots,
            };
            fp_dec = EvaluateDirtyFastPath(fp.key, fp_live);
            // Sliced DCB in a motion-capable pass: re-validate ClassifyMotion when material UDs
            // changed (so Static/Dynamic/Plain switches never reuse the wrong motion variant).
            if (fp_dec.same_pipeline && !fp_dec.same_material && !self_contained &&
                fp.motion_possible_in_pass) {
                const bool mc_ok =
                    fp.vs_witness != nullptr && fp.vs_witness->valid &&
                    ClassifyMotion(*fp.vs_witness, vs_ud, cur_instances_fp) ==
                        MotionClass(fp.effective_motion_class);
                if (!mc_ok) {
                    fp_dec = DirtyFastPathDecision{};
                    fp_dec.miss = DirtyFastPathMiss::ProgramOrFetch;
                }
            }
        } else {
            fp_dec.miss = DirtyFastPathMiss::InvalidOrAux;
        }
        if (!fp_dec.same_pipeline && hs == 0 && ds == 0 && gs == 0 &&
            (stream.dirty_flags & (DirtyFlags::kPassTargets | DirtyFlags::kAuxUd)) == 0u) {
            const PipeMruLookupKey mru_key{
                .vs = vs,
                .ps = ps,
                .fetch_addr = fetch_addr,
                .stream_serial = stream.serial,
                .pass_env_seq = (sess_dirty_fp_v2 ? ((u64(env.table_epoch) << 32) ^ u64(env.table_masks) ^    (reinterpret_cast<u64>(VkDescriptorSet(env.bindless_set)) * 0x9E3779B97F4A7C15ull) ^    (reinterpret_cast<u64>(VkDescriptorSet(env.ready_set)) * 0xBF58476D1CE4E5B9ull) ^    (u64(env.active_clip_space) << 8) ^ (env.scene_mip_bias_active ? 1ull : 0ull) ^    (env.ui_phase_active ? 2ull : 0ull) ^ (env.ui_scaled_session ? 4ull : 0ull)) : ctx.cached_pass_env_seq),
                .directory_generation = live_dir_gen_fp,
                .non_program_static_version = stream.non_program_static_version,
                .motion_class = cur_motion_class_fp,
                .self_contained = self_contained,
                .instanced = cur_instanced_fp,
                .scene_mip_bias_active = env.scene_mip_bias_active,
            };
            mru_hit_entry = fp.pipe_mru.Lookup(mru_key, [&](const PipeMruEntry& e) noexcept {
                if (!self_contained && e.motion_possible_in_pass) {
                    if (e.vs_witness == nullptr || !e.vs_witness->valid) {
                        return false;
                    }
                    const MotionClass live_mc =
                        ClassifyMotion(*e.vs_witness, vs_ud, cur_instances_fp);
                    return live_mc != MotionClass::Unknown &&
                           live_mc == MotionClass(e.effective_motion_class);
                }
                return true;
            });
            if (mru_hit_entry != nullptr) {
                pipe_mru_hit = true;
                fp_dec = DirtyFastPathDecision{};
                fp_dec.same_pipeline = true;
            }
        }
        // Speculative same_pipeline with changed material (1-entry or pipe_mru): validate T#/S#
        // expected_spec_keys via RegisterDrawReadyResources right here. On any spec mismatch,
        // fall back cleanly to the full DrawCache / Directory::Lookup slow path instead of
        // rejecting the draw (another specialized variant may exist in Directory).
        if (fp_dec.same_pipeline && !fp_dec.same_material) {
            const PublishedPipeline* const spec_pub = pipe_mru_hit ? mru_hit_entry->pub : fp.pub;
            const RecordProfScope bine_reg{ctx, RecordProf::RegisterRes};
            const WitnessCheck registered = RegisterDrawReadyResources(
                *spec_pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, draw_ready_req_seq, nullptr,
                res_cache, (sess_draw_cache || sess_host_prep) ? &draw_res_tags : nullptr,
                sess_host_prep ? &host_indices : nullptr);
            if (registered == WitnessCheck::Match) {
                fp_registered_ready = true;
            } else {
                fp_dec = DirtyFastPathDecision{};
                fp_dec.miss = DirtyFastPathMiss::AmbiguousMat;
                pipe_mru_hit = false;
                mru_hit_entry = nullptr;
                draw_ready_req_seq = 0;
                draw_res_tags = {};
                host_indices = {};
            }
        }
        if (sess_report) {
            if (fp_dec.same_pipeline) {
                BB_GVK_INC(ctx, dirty_fp_pipe);
                if (pipe_mru_hit) {
                    BB_GVK_INC(ctx, dirty_fp_mru);
                } else {
                    if (fp_dec.same_material) {
                        BB_GVK_INC(ctx, dirty_fp_mat);
                    }
                    if (fp_dec.same_dynamic) {
                        BB_GVK_INC(ctx, dirty_fp_dyn);
                    }
                    if (fp_dec.same_vb) {
                        BB_GVK_INC(ctx, dirty_fp_vb);
                    }
                    if (fp_dec.same_ud) {
                        BB_GVK_INC(ctx, dirty_fp_ud);
                    }
                }
            } else {
                BB_GVK_INC(ctx, dirty_fp_miss[u32(fp_dec.miss)]);
            }
        }
        if (fp_dec.same_pipeline) {
            pub = pipe_mru_hit ? mru_hit_entry->pub : fp.pub;
            formats = fp_dec.same_dynamic ? fp.masked_formats : pub->formats;
            effective_motion_class = MotionClass(
                pipe_mru_hit ? mru_hit_entry->effective_motion_class : fp.effective_motion_class);
            if (fp_dec.same_material) {
                draw_cache_hit = true;
                const bool dc_slot_live =
                    fp.material_from_draw_cache && fp.draw_cache_slot != nullptr &&
                    fp.draw_cache_slot->valid &&
                    fp.draw_cache_slot->entry_generation == fp.entry_generation;
                last_token_hit = dc_slot_live;
                draw_cache_slot = dc_slot_live ? fp.draw_cache_slot : nullptr;
                token_fetch_w = fp.fetch_witness;
                token_vs_w = fp.vs_witness;
                token_ps_w = fp.ps_witness;
                token_mat_hash = fp.material_hash;
                draw_ready_req_seq = fp.draw_ready_req_seq;
                if (sess_host_prep) {
                    active_host_indices = &fp.host_indices;
                }
                if (sess_report) {
                    BB_GVK_INC(ctx, draw_cache_hits);
                }
                const DrawResTags& hit_tags = fp.res_tags;
                active_res_tags = &hit_tags;
                for (u8 i = 0; i < hit_tags.count; ++i) {
                    V2Ready::NoteImageTagUsed(hit_tags.tags[i]);
                }
            } else {
                // Material-independent fast path (1-entry or pipe_mru): reuse PublishedPipeline*
                // without Directory / DrawCache / ComputeMaterialDescriptorHash, while
                // RegisterDrawReadyResources below validates spec keys and registers fresh T#/S#.
                draw_cache_hit = false;
                last_token_hit = false;
                draw_cache_slot = nullptr;
                token_mat_hash = 0;
            }
            if (self_contained) {
                effective = &stream.shadow;
            } else {
                Gcn::Regs& seeded = *ctx.effective_regs;
                if (pipe_mru_hit) {
                    if (stream.clear_state_seen) {
                        SyncSeededRegsFromStream(seeded, stream, sess_seed_dirty, seed_base_epoch);
                    } else {
                        InvalidateSeededDirtyPages(seeded);
                        ApplyRegSnapshot(pub->snapshot, seeded);
                        for (const u32 word : stream.written_snapshot_words) {
                            if (word < Gcn::Regs::NumRegs) {
                                seeded.reg_array[word] = stream.shadow.reg_array[word];
                            }
                        }
                    }
                    ctx.last_seeded_dynamic_version = stream.dynamic_version;
                    ctx.last_dynamic_hash = HashDynamicBaseState(seeded);
                } else if (!fp_dec.same_dynamic &&
                           ctx.last_seeded_dynamic_version != stream.dynamic_version) {
                    if (stream.clear_state_seen) {
                        SyncSeededRegsFromStream(seeded, stream, sess_seed_dirty, seed_base_epoch);
                    } else {
                        InvalidateSeededDirtyPages(seeded);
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
                seed_dynamic_hash = fp_dec.same_dynamic ? fp.dynamic_hash : ctx.last_dynamic_hash;
                apply_draw_regs_to(seeded);
                if (sess_zero_index && seeded.num_indices == 0) {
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

    if (!fp_dec.same_pipeline && !is_indirect && sess_draw_cache && !sess_gate_filter) {
        const RecordProfScope<true> bine_cache{ctx, RecordProf::DrawCacheLookup};
        if (ctx.draw_cache == nullptr) {
            ctx.draw_cache = std::make_unique<DrawCache>(bb_cpu_deck_opt() != 0);
        }
        if (ctx.draw_cache_static_ok.size() != ctx.draw_cache->entries.size()) {
            ctx.draw_cache_static_ok.assign(ctx.draw_cache->entries.size(), {});
        }
        const auto static_ok_matches = [&](const DrawCache::Entry& e) noexcept -> bool {
            const std::size_t idx =
                static_cast<std::size_t>(&e - ctx.draw_cache->entries.data());
            auto& memo = ctx.draw_cache_static_ok[idx];
            if (memo.entry_generation == e.entry_generation &&
                memo.stream_serial == stream.serial &&
                memo.static_regs_version == stream.static_regs_version) {
                return true;
            }
            if (!SnapshotMatchesWrittenStatics(e.pub->snapshot, stream.shadow, stream.known,
                                               Gcn::Regs::NumRegs)) {
                return false;
            }
            memo.entry_generation = e.entry_generation;
            memo.stream_serial = stream.serial;
            memo.static_regs_version = stream.static_regs_version;
            return true;
        };
        const bool opt = sess_draw_cache_opt;
        const u64 formats_hint =
            self_contained
                ? 0ull
                : ((ctx.build.open && ctx.build.span.published != nullptr)
                       ? ctx.build.span.published->formats_hash
                       : stream.last_formats_hash);
        const u64 live_dir_gen = DirectoryGeneration();
        const ResCache::Epoch live_res_epoch_fast = CaptureResEpoch();
        const bool cur_instanced = stream.shadow.num_instances.NumInstances() > 1;
        if (sess_last_token) {
            auto& tok = ctx.last_draw_token;
            u64 check_hash = 0;
            bool srt_fast_ok = false;
            bool srt_recomputed_ok = false;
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
                tok.entry->res_tags.StillValid()) {
                if (!tok.entry->ud_masks.has_external_table) {
                    srt_fast_ok = true;
                } else {
                    if (sess_srt_cache && tok.srt_valid) {
                        srt_fast_ok = true;
                        for (u32 k = 0; k < tok.srt_root_count; ++k) {
                            if (tok.srt_roots[k] != 0 &&
                                !TrappedStampHolds(tok.srt_epochs[k], tok.srt_roots[k],
                                                   tok.srt_sizes[k])) {
                                srt_fast_ok = false;
                                break;
                            }
                        }
                    }
                    if (!srt_fast_ok &&
                        ComputeMaterialDescriptorHash(tok.fetch_witness, tok.vs_witness,
                                                      tok.ps_witness, nullptr, nullptr, nullptr,
                                                      vs_ud, ps_ud, {}, {}, {}, check_hash) &&
                        check_hash == tok.material_hash) {
                        srt_recomputed_ok = true;
                        if (sess_srt_cache && tok.srt_valid) {
                            for (u32 k = 0; k < tok.srt_root_count; ++k) {
                                tok.srt_epochs[k] =
                                    tok.srt_roots[k] != 0
                                        ? BbMem::ChunkEpoch::StampNow(tok.srt_roots[k],
                                                                      tok.srt_sizes[k])
                                        : 0ull;
                            }
                        }
                    }
                }
                if (srt_fast_ok || srt_recomputed_ok) {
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
                    if (sess_host_prep) {
                        active_host_indices = &tok.entry->host_indices;
                    }
                    if (sess_verify) {
                        verify_draw.images = tok.entry->verify_images;
                        verify_draw.samplers = tok.entry->verify_samplers;
                        verify_draw.res_key_hash = tok.entry->verify_res_key_hash;
                    }
                    if (sess_report) {
                        BB_GVK_INC(ctx, draw_cache_hits);
                    }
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
            if (sess_report) {
                BB_GVK_INC(ctx, draw_cache_misses);
                BB_GVK_INC(ctx, draw_cache_miss_wmemo);
            }
        } else {
            bool srt_cache_hit = false;
            u32 srt_slot_idx = 0;
            if (sess_srt_cache &&
                ExtractSrtMaterialInfo(wmemo->fetch_witness, wmemo->vs_witness,
                                       wmemo->ps_witness, wmemo->hs_witness, wmemo->ds_witness,
                                       wmemo->gs_witness, hs, ds, gs, vs_ud, ps_ud, hs_ud, ds_ud,
                                       gs_ud, srt_extracted, sess_direct_bindless) &&
                srt_extracted.root_count > 0) {
                srt_slot_idx = SrtCacheSlotIndex(vs, ps, fetch_addr, srt_extracted.inline_hash);
                const auto& sc = ctx.srt_material_cache[srt_slot_idx];
                if (sc.valid && sc.vs == vs && sc.ps == ps && sc.fetch_addr == fetch_addr &&
                    sc.aux_hash == srt_extracted.inline_hash &&
                    sc.root_count == srt_extracted.root_count) {
                    bool roots_match = true;
                    for (u32 k = 0; k < sc.root_count; ++k) {
                        if (sc.roots[k] != srt_extracted.roots[k] ||
                            sc.sizes[k] != srt_extracted.sizes[k] ||
                            (sc.roots[k] != 0 &&
                             !TrappedStampHolds(sc.epochs[k], sc.roots[k], sc.sizes[k]))) {
                            roots_match = false;
                            break;
                        }
                    }
                    if (roots_match) {
                        cur_mat_hash = sc.material_hash;
                        srt_cache_hit = true;
                    }
                }
            }
            if (!srt_cache_hit) {
                if (!ComputeMaterialDescriptorHash(
                        wmemo->fetch_witness, wmemo->vs_witness, wmemo->ps_witness,
                        wmemo->hs_witness, wmemo->ds_witness, wmemo->gs_witness, vs_ud, ps_ud,
                        hs_ud, ds_ud, gs_ud, cur_mat_hash)) {
                    if (sess_report) {
                        BB_GVK_INC(ctx, draw_cache_misses);
                        BB_GVK_INC(ctx, draw_cache_miss_mat_hash);
                    }
                } else if (sess_srt_cache && srt_extracted.ok && srt_extracted.root_count > 0) {
                    auto& sc = ctx.srt_material_cache[srt_slot_idx];
                    sc.valid = true;
                    sc.root_count = srt_extracted.root_count;
                    sc.vs = vs;
                    sc.ps = ps;
                    sc.fetch_addr = fetch_addr;
                    sc.aux_hash = srt_extracted.inline_hash;
                    sc.roots = srt_extracted.roots;
                    sc.sizes = srt_extracted.sizes;
                    for (u32 k = 0; k < srt_extracted.root_count; ++k) {
                        sc.epochs[k] = srt_extracted.roots[k] != 0
                                           ? BbMem::ChunkEpoch::StampNow(srt_extracted.roots[k],
                                                                         srt_extracted.sizes[k])
                                           : 0ull;
                    }
                    sc.material_hash = cur_mat_hash;
                }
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
                if (!static_ok_matches(e)) {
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
                               static_ok_matches(set[w]));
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
                    if (sess_report) {
                        BB_GVK_INC(ctx, draw_cache_miss_dir_gen);
                    }
                } else if (!(key_match->res_epoch == live_res_epoch)) {
                    valid = false;
                    if (sess_report) {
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
                                sess_verify ? &verify_draw : nullptr, res_cache, &draw_res_tags,
                                sess_host_prep ? &host_indices : nullptr);
                        }
                        const bool can_cache_refresh =
                            registered == WitnessCheck::Match && !draw_res_tags.overflow &&
                            (!sess_host_prep || host_indices.CanCacheInDrawCache());
                        if (can_cache_refresh) {
                            tag_refresh_hit = true;
                            key_match->res_tags = draw_res_tags;
                            key_match->draw_ready_req_seq = draw_ready_req_seq;
                            if (sess_host_prep) {
                                key_match->host_indices = host_indices;
                            }
                            if (sess_prep_row_cache) {
                                key_match->prep_template.Build(
                                    pub->plan_id, pub->twin_plan_id, pub->multistage,
                                    host_indices.images, host_indices.samplers,
                                    host_indices.aux_images, host_indices.aux_samplers,
                                    host_indices.ps_images_ext, host_indices.ps_samplers_ext);
                            }
                            if (sess_verify) {
                                key_match->verify_images = verify_draw.images;
                                key_match->verify_samplers = verify_draw.samplers;
                                key_match->verify_res_key_hash = verify_draw.res_key_hash;
                            }
                            if (self_contained) {
                                key_match->stream_serial = stream.serial;
                                key_match->static_regs_version = stream.static_regs_version;
                            }
                            if (sess_report) {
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
                            if (sess_report) {
                                BB_GVK_INC(ctx, draw_cache_miss_tag);
                            }
                        }
                    } else {
                        valid = false;
                        if (sess_report) {
                            BB_GVK_INC(ctx, draw_cache_miss_tag);
                        }
                    }
                } else if (!opt && self_contained) {
                    if (key_match->stream_serial != stream.serial ||
                        key_match->static_regs_version != stream.static_regs_version) {
                        valid = false;
                        if (sess_report) {
                            BB_GVK_INC(ctx, draw_cache_miss_self_ver);
                        }
                    }
                } else if (!opt) {
                    if (key_match->pub == nullptr ||
                        (formats_hint != 0 && key_match->pub->formats_hash != formats_hint) ||
                        !static_ok_matches(*key_match)) {
                        valid = false;
                        if (sess_report) {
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
                        if (sess_report) {
                            BB_GVK_INC(ctx, draw_cache_hits);
                        }
                        pub = key_match->pub;
                        formats = key_match->formats;
                        effective_motion_class = MotionClass(key_match->effective_motion_class);
                        draw_ready_req_seq = key_match->draw_ready_req_seq;
                        if (sess_host_prep) {
                            active_host_indices = &key_match->host_indices;
                        }
                        if (sess_verify) {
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
                    if (sess_report) {
                        g_count.draw_cache_misses.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else {
                if (sess_report) {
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
            if (draw_cache_slot != nullptr) {
                const DrawResTags& hit_tags = draw_cache_slot->res_tags;
                active_res_tags = &hit_tags;
                for (u8 i = 0; i < hit_tags.count; ++i) {
                    V2Ready::NoteImageTagUsed(hit_tags.tags[i]);
                }
            }
            if (self_contained) {
                effective = &stream.shadow;
            } else {
                Gcn::Regs& seeded = *ctx.effective_regs;
                if (ctx.last_seeded_pub == pub && ctx.last_seeded_serial == stream.serial &&
                    ctx.last_seeded_static_version == stream.static_regs_version) {
                    if (ctx.last_seeded_dynamic_version != stream.dynamic_version) {
                        if (stream.clear_state_seen) {
                            SyncSeededRegsFromStream(seeded, stream, sess_seed_dirty,
                                                     seed_base_epoch);
                        } else {
                            InvalidateSeededDirtyPages(seeded);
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
                        SyncSeededRegsFromStream(seeded, stream, sess_seed_dirty, seed_base_epoch);
                    } else {
                        InvalidateSeededDirtyPages(seeded);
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
                if (sess_zero_index && seeded.num_indices == 0 && ctx.build.open &&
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
    if (!draw_cache_hit && !fp_dec.same_pipeline && self_contained) {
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
            const u64 base_witness =
                (witness_key_active && ensure_draw_witness()) ? draw_witness : 0;
            if (!witness_key_active || draw_witness_ok) {
                const bool want_mip_bias =
                    witness_key_active &&
                    (ShaderV2::ReadyUnifiedMipBiasWanted() || env.scene_mip_bias_active) &&
                    formats.num_color_attachments >= 5;
                const u64 primary_witness =
                    witness_key_active ? SaltWitnessForSceneMipBias(base_witness, want_mip_bias)
                                       : base_witness;
                const u64 dir_gen = sess_pipe_memo ? DirectoryGeneration() : 0;
                const u8 pref_clip =
                    stream.RangeKnown(0xA204u, 1u)
                        ? static_cast<u8>((stream.shadow.reg_array[0xA204u] >> 19) & 1u)
                        : (stream.has_clip_space ? stream.last_clip_space
                                                 : (env.active_clip_space & 1u));
                const int pref_clip_arg = sess_clip_dual ? int(pref_clip) : -1;
                auto lookup_exact_for_witness = [&](u64 w_key) noexcept {
                    const PipeMemo::ExactKey memo_key{vs,          ps,           hs,
                                                      ds,          gs,           static_hash,
                                                      fetch_addr,  formats_hash, w_key,
                                                      motion_draw, ind_pipe_key,
                                                      sess_clip_dual ? pref_clip : u8{0}};
                    const PublishedPipeline* found = nullptr;
                    if (!sess_pipe_memo || !ctx.pipe_memo.LookupExact(memo_key, dir_gen, found)) {
                        found = FindPipeline(vs, ps, static_hash, fetch_addr, motion_draw, hs, ds,
                                             gs, w_key, ind_pipe_key, pref_clip_arg);
                        if (sess_pipe_memo && found != nullptr && found->eligible &&
                            found->handle && found->plan_id != kInvalidPlanId &&
                            formats_hash == found->formats_hash) {
                            ctx.pipe_memo.StoreExact(memo_key, dir_gen, found);
                        }
                    }
                    return found;
                };
                const PublishedPipeline* exact = lookup_exact_for_witness(primary_witness);
                if (exact == nullptr && primary_witness != base_witness) {
                    // >=5-MRT shaders without PS Ready images keep entry->scene_mip_bias == false.
                    exact = lookup_exact_for_witness(base_witness);
                }
                if (exact != nullptr && exact->eligible && exact->handle &&
                    exact->plan_id != kInvalidPlanId && formats_hash == exact->formats_hash) {
                    if (witness_key_active) {
                        const bool gate_ok =
                            !sess_gate_filter ||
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
    if (!draw_cache_hit && !fp_dec.same_pipeline && effective == nullptr) {
        const bool seed_cache_enabled = sess_seed_cache;
        bool cached = !is_indirect && seed_cache_enabled && ctx.seed_cache.valid &&
                      ctx.seed_cache.serial == stream.serial &&
                      ctx.seed_cache.version == stream.seed_version &&
                      ctx.seed_cache.directory_generation == DirectoryGeneration() &&
                      ctx.seed_cache.fetch_addr == fetch_addr &&
                      ctx.seed_cache.motion == motion_draw &&
                      ctx.seed_cache.pub != nullptr && !ctx.seed_cache.pub->is_indirect &&
                      (!sess_clip_dual || stream.RangeKnown(0xA204u, 1u) ||
                       SnapshotClipSpace(ctx.seed_cache.pub->snapshot) ==
                           (stream.has_clip_space ? stream.last_clip_space
                                                  : (env.active_clip_space & 1u)));
        if (cached) {
            if (witness_key_active) {
                if (!ensure_draw_witness() || !ctx.seed_cache.pub->witness_valid ||
                    ctx.seed_cache.pub->witness !=
                        SaltWitnessForSceneMipBias(draw_witness,
                                                   ctx.seed_cache.pub->scene_mip_bias) ||
                    !CheckSceneMipBias(*ctx.seed_cache.pub, env.scene_mip_bias_active) ||
                    (sess_gate_filter &&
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
                SyncSeededRegsFromStream(seeded, stream, sess_seed_dirty, seed_base_epoch);
            } else {
                InvalidateSeededDirtyPages(seeded);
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
            NoteSeededDrawRegsApplied(seeded, sess_seed_dirty);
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
                if (!sess_pipe_memo ||
                    !ctx.pipe_memo.LookupCandidates(vs, ps, hs, ds, gs, seed_generation,
                                                    candidates, candidate_count)) {
                    candidate_count = FindCandidates(vs, ps, candidates, hs, ds, gs);
                    if (sess_pipe_memo) {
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
                    // post-seed check below decides between the two variants. When motion vectors
                    // are globally off (spatial upscaler without FG), never pick a stale motion
                    // variant over a plain one (prevents live-switch pipe_miss_motion starvation).
                    const bool motion_globally_off =
                        BbSettings::IsSpatial(
                            BbSettings::Get().upscaler.load(std::memory_order_relaxed)) &&
                        BbSettings::Get().frame_generation.load(std::memory_order_relaxed) ==
                            BbSettings::FrameGenOff;
                    if ((self_contained &&
                         (candidate->motion_vectors ? 1 : 0) != (motion_draw ? 1 : 0)) ||
                        (motion_globally_off && candidate->motion_vectors)) {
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
                        if (!candidate->witness_valid ||
                            candidate->witness !=
                                SaltWitnessForSceneMipBias(draw_witness,
                                                           candidate->scene_mip_bias) ||
                            !CheckSceneMipBias(*candidate, env.scene_mip_bias_active) ||
                            (sess_gate_filter &&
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
                if (matching_count > 1 && sess_clip_dual &&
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
                        if (sess_report) {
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
        if (!is_indirect && sess_zero_index && seeded.num_indices == 0 && ctx.build.open &&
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
                       (sess_motion_dyn && seeded_class == MotionClass::Dynamic))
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
    if (!draw_cache_hit && !fp_registered_ready) {
        const RecordProfScope bine_reg{ctx, RecordProf::RegisterRes};
        if (const WitnessCheck registered = RegisterDrawReadyResources(
                *pub, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, draw_ready_req_seq,
                sess_verify ? &verify_draw : nullptr, res_cache,
                (sess_draw_cache || sess_host_prep) ? &draw_res_tags : nullptr,
                sess_host_prep ? &host_indices : nullptr);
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
    if (!fp_dec.same_dynamic) {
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
    }

    bool use_pulled_twin =
        sess_hw_vfetch_twin && pub->hw_vertex_input &&
        pub->gpu_vb_rejected.load(std::memory_order_acquire) &&
        pub->twin_ready.load(std::memory_order_acquire);
    bool use_hw_vi = pub->hw_vertex_input && !use_pulled_twin;
    if (use_pulled_twin) {
        g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
    }

    const bool vbib_fast = sess_vbib_fast;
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
    bool draw_has_read_vb_mirror = false;
    bool draw_has_vb_barrier = false;
    u64 draw_mirror_valid_version = 0;
    u64 vb_source_version = 0;
    bool skip_hw_vb_rebind = false;
    const bool read_vb_mirrors = sess_read_vb_mirrors;
    const bool prefer_read_vb_mirrors = read_vb_mirrors && sess_gpu_vb_ib && sess_gpu_vb_hw;

    const auto run_resolve_hw_vb = [&]() noexcept -> bool {
        const RecordProfScope bine_prof{ctx, RecordProf::ResolveVb};
        if (!ResolveHwVertexBuffers(ctx.vb_cache, *pub, *effective, env.caps, hw_vi,
                                    hw_vb_buffers, hw_vb_offsets, hw_vb_sizes, vb_source_version,
                                    vbib_fast, eff_vs_ud, vbib_fast ? &vb_merged_ranges : nullptr,
                                    vbib_fast ? &vb_merged_count : nullptr)) {
            if (sess_statics_mask && pub->twin_ready.load(std::memory_order_acquire)) {
                use_pulled_twin = true;
                use_hw_vi = false;
                g_count.vfetch_twin_draws.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            if (sess_statics_mask) {
                pub->vfetch_rejected.store(true, std::memory_order_release);
            }
            g_count.spans_rejected_vfetch.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("vfetch", nullptr, stream, pub);
            return false;
        }
        if (sess_gpu_vb_ib && hw_vi.count > 0) {
            std::memset(hw_vb_is_mirror.data(), 0, hw_vi.count * sizeof(bool));
            bool gpu_vb_hit = false;
            bool gpu_vb_need_twin = false;
            const bool hw_vb_ok = sess_gpu_vb_hw;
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
            } else if (table_nonempty || prefer_read_vb_mirrors) {
                for (u32 i = 0; i < hw_vi.count; ++i) {
                    const u64 va = hw_vi.vas[i];
                    const u64 size = hw_vi.sizes[i];
                    if (va == 0 || size == 0) {
                        continue;
                    }
                    const bool gpu_written = table_nonempty && IsGpuWrittenVbRange(va, size);
                    if (!gpu_written && !prefer_read_vb_mirrors) {
                        continue;
                    }
                    gpu_vb_hit |= gpu_written;
                    if (!hw_vb_ok) {
                        gpu_vb_need_twin = true;
                        break;
                    }
                    vk::Buffer mirror_buf{};
                    vk::DeviceSize mirror_off = 0;
                    u64 valid_version = 0;
                    static const bool safe_promote = !bb_env_off("BB_DGPU_SAFE_PROMOTE");
                    if (TryResolveMirrorBuffer(va, size, mirror_buf, mirror_off, valid_version,
                                               gpu_written || !safe_promote)) {
                        if (draw_has_mirror_vb && valid_version != draw_mirror_valid_version) {
                            if (!gpu_written) {
                                continue; // the original read-only binding is still usable
                            }
                            gpu_vb_need_twin = true;
                            break;
                        }
                        hw_vb_buffers[i] = mirror_buf;
                        hw_vb_offsets[i] = mirror_off;
                        hw_vb_is_mirror[i] = true;
                        draw_has_mirror_vb = true;
                        draw_has_read_vb_mirror |= !gpu_written;
                        if (gpu_written) {
                            draw_has_vb_barrier = true;
                        }
                        draw_mirror_valid_version = valid_version;
                        continue;
                    }
                    if (!gpu_written) {
                        if (g_buffer_cache != nullptr) {
                            g_buffer_cache->QueueD1ReadPromotion(va, size);
                        }
                        continue; // do not populate a mirror on the recording thread
                    }
                    const u32 block_shift =
                        g_gpu_memory != nullptr ? g_gpu_memory->BlockShift() : 16;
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
                    return false;
                }
            } else if (gpu_vb_hit && draw_has_vb_barrier && sess_report) {
                NoteZeroAbGpuVbHwDraw();
            }
        }
        return true;
    };

    if (use_hw_vi) {
        if (vbib_fast &&
            ctx.build.open && ctx.build.cmdbuf && ctx.build.any_draw &&
            ctx.build.has_last_resolved_hw_vb && ctx.build.last_resolved_hw_vb_pub == pub &&
            !ctx.build.last_resolved_hw_vb_has_barrier && g_gpu_memory != nullptr &&
            (!ctx.build.last_resolved_hw_vb_has_mirror ||
             g_gpu_memory->ValidVersion() == ctx.build.last_resolved_hw_vb_mirror_ver) &&
            g_gpu_memory->SourceVersion() == ctx.build.last_resolved_hw_vb_src_ver &&
            (!sess_gpu_vb_ib ||
             g_gpu_vb_table.Version() == ctx.build.last_resolved_hw_vb_gpu_vb_ver) &&
            effective->vgt_instance_step_rate_0 == ctx.build.last_resolved_hw_vb_step0 &&
            effective->vgt_instance_step_rate_1 == ctx.build.last_resolved_hw_vb_step1 &&
            (stream.dirty_vs_ud_slots & ctx.build.last_resolved_hw_vb_sgpr_mask) == 0u) {
            bool tables_hold = true;
            for (u32 k = 0; k < ctx.build.last_resolved_hw_vb_table_count; ++k) {
                const auto& ts = ctx.build.last_resolved_hw_vb_tables[k];
                if (ts.va != 0 && !TrappedStampHolds(ts.stamp, ts.va, ts.bytes)) {
                    tables_hold = false;
                    break;
                }
            }
            if (tables_hold) {
                skip_hw_vb_rebind = true;
                vb_source_version = ctx.build.last_resolved_hw_vb_src_ver;
                if (ctx.build.last_resolved_hw_vb_has_mirror) {
                    draw_has_mirror_vb = true;
                    draw_has_read_vb_mirror = true;
                    draw_mirror_valid_version = ctx.build.last_resolved_hw_vb_mirror_ver;
                }
            }
        }
        if (!skip_hw_vb_rebind && !run_resolve_hw_vb()) {
            return reject_fate(ZeroAbInlineReason::RecVfetch);
        }
    }

    const u64 cur_scene_seq = ScenePassEnvSeq();
    const bool reuse_pass_scale =
        fp_dec.same_dynamic && cur_scene_seq != 0ull && (cur_scene_seq & 1ull) == 0ull &&
        cur_scene_seq == fp.scene_env_seq;
    std::array<float, 2> effective_scale{};
    u32 effective_scene_size = 0;
    if (reuse_pass_scale) {
        effective_scale = fp.effective_scale;
        effective_scene_size = fp.effective_scene_size;
    } else {
        if (is_special_draw_pass(*effective)) {
            g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("state", "pass_op", stream, nullptr);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        const u64 draw_vs_hash =
            (pub->pipeline != nullptr)
                ? pub->pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash
                : 0u;
        EffectivePassScale(ctx, *effective, env, draw_vs_hash, effective_scale,
                           effective_scene_size);
    }

    static const bool predict_scale = !bb_env_off("BB_GAME_VK_DIRECT_SCALE_HISTORY");
    if (predict_scale && sess_scale_key && env.configured_scene_size != 0 && !reuse_pass_scale) {
        const auto mode = ScaleHistory::Predict(pub->pipeline);
        if (mode == ScaleHistory::Mode::Scene ||
            (mode == ScaleHistory::Mode::Unknown && pub->motion_vectors)) {
            effective_scale = {env.configured_scene_scale[0], env.configured_scene_scale[1]};
            effective_scene_size = env.configured_scene_size;
        } else if (mode == ScaleHistory::Mode::Native) {
            effective_scale = {1.0f, 1.0f};
            effective_scene_size = 0;
        }
    }

    const u32 want_motion_param = ComputeDirectUiMotionParam(
        ctx, *effective, env, *pub, ps_ud, effective_scale, effective_scene_size);

    const auto* const pre_draw_pipeline = use_pulled_twin ? pub->twin_pipeline : pub->pipeline;
    const bool dynamic_clip_planes = HasDynamicClipPlanes(*effective);
    const bool unified_fs_ms = !bb_env_off("BB_V2_READY_UNIFIED_FS_MULTISTAGE");
    const bool dyn_color_spec_active =
        BbToggle::GplFsDynamicSpec() && (!pub->multistage || unified_fs_ms) &&
        pre_draw_pipeline != nullptr;
    Shader::AbiV2::PackedDynamicColorSpec packed_dyn_color_spec{};
    if (dyn_color_spec_active) {
        const auto& gfx_key = pre_draw_pipeline->GetGraphicsKey();
        packed_dyn_color_spec = Shader::AbiV2::EncodeDynamicColorSpec(
            gfx_key.color_buffers, u32(gfx_key.mrt_mask),
            !bb_env_off("BB_GPL_CANONICAL_COLOR_SPEC"));
    }
    const bool needs_row_fallback =
        dyn_color_spec_active && packed_dyn_color_spec.needs_row_fallback;
    if (needs_row_fallback && dynamic_clip_planes) {
        CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (dynamic_clip_planes && !stream.clear_state_seen) {
        // A pipeline snapshot may predate an animation update in a different DCB. The
        // coefficient registers have to come from this stream or the normal draw path.
        const u32 mask = effective->clipper_control.user_clip_plane_enable;
        for (u32 plane = 0; plane < Gcn::NUM_CLIP_PLANES; ++plane) {
            if ((mask & (1u << plane)) == 0) {
                continue;
            }
            const u32 base = 0xA16Fu + plane * 4u;
            if (!(stream.known.Has(base) && stream.known.Has(base + 1) &&
                  stream.known.Has(base + 2) && stream.known.Has(base + 3))) {
                CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
        }
    }
    bool draw_samples_scene_proxy = false;
    const bool draw_samples_written_target = [&]() noexcept {
        if (active_host_indices->has_storage_image) {
            return true;
        }
        if (active_res_tags == nullptr || active_res_tags->overflow) {
            draw_samples_scene_proxy = true;
            return true;
        }
        bool written = false;
        for (u8 ti = 0; ti < active_res_tags->count; ++ti) {
            const u32 tag = active_res_tags->tags[ti];
            if (V2Ready::IsImageTagSceneProxy(tag)) {
                draw_samples_scene_proxy = true;
                written = true;
            } else if (V2Ready::IsImageTagEverWrittenTarget(tag)) {
                written = true;
            }
        }
        return written;
    }();
    bool reuse_direct_row = false;
    if (!draw_samples_written_target && !dynamic_clip_planes && !needs_row_fallback &&
        !sess_multi_draw && fp_dec.same_ud && fp.has_last_direct_row && ctx.build.open &&
        ctx.build.cmdbuf &&
        sess_direct_bindless && sess_host_prep && sess_host_prep_v2 && !pub->multistage &&
        !sess_verify && !ShaderV2::ReadyGpuFlatPrepVerify() && sess_pre_dispatch &&
        g_buffer_cache != nullptr && active_host_indices->CanHostPrep(sess_host_prep_v2) &&
        pre_draw_pipeline != nullptr &&
        !(sess_motion_dyn && effective_motion_class == MotionClass::Dynamic &&
          pub->pipeline != nullptr)) {
        const u64 live_inv_fp = V2Ready::InvalidationEpoch();
        const u64 live_snap_fp = V2Ready::ResolveSnapshot(*g_buffer_cache);
        const u64 live_bgen_fp = V2DirectBindless::CurrentBindlessGen();
        const u64 live_cpu_fp = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
        const u64 live_gpu_fp = g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0ull;
        if (live_inv_fp == fp.last_direct_inv_epoch &&
            live_snap_fp == fp.last_direct_resolve_snapshot &&
            live_bgen_fp == fp.last_direct_bindless_gen &&
            live_cpu_fp == fp.last_direct_cpu_epoch &&
            live_gpu_fp == fp.last_direct_gpu_ver &&
            env.table_epoch == fp.last_direct_table_epoch &&
            ShaderV2::ReadyTypedHwWanted() == fp.last_direct_typed_hw &&
            ShaderV2::ReadyNestedSrtWanted() == fp.last_direct_nested_srt) {
            reuse_direct_row = true;
        }
    }

    // A span is one pass instance: everything the executor re-checks must still name it.
    u32 slot = 0;
    {
        const RecordProfScope bine_span{ctx, RecordProf::SpanBegin};
        if (ctx.build.open) {
            const RecordedSpan& span = ctx.build.span;
            const u64 live_source_version =
                g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0;
            const bool omitted_epoch_moved =
                span.inputs_omitted &&
                (V2Ready::InvalidationEpoch() != span.host_inv_epoch ||
                 (g_buffer_cache != nullptr &&
                  V2Ready::ResolveSnapshot(*g_buffer_cache) != span.host_resolve_snapshot));
            bool need_close_span =
                omitted_epoch_moved ||
                (span.has_in_place &&
                 (span.gpu_write_seq != live_source_version ||
                  (use_hw_vi && (skip_hw_vb_rebind || hw_vi.count > 0) &&
                   g_gpu_memory != nullptr && span.gpu_write_seq != vb_source_version))) ||
                ((span.has_mirror_ib || span.has_mirror_vb) && draw_has_mirror_vb &&
                 span.expected_valid_version != draw_mirror_valid_version);
            if (!need_close_span && !reuse_pass_scale) {
                const bool color_formats_match =
                    formats.num_color_attachments == span.formats.num_color_attachments &&
                    formats.color_formats == span.formats.color_formats &&
                    formats.color_samples == span.formats.color_samples;
                const bool color_unused_ok =
                    formats.num_color_attachments == 0 && span.formats.num_color_attachments > 0 &&
                    ((g_caps.color_write_mask && sess_tmask &&
                      effective->color_target_mask.raw == 0) ||
                     (sess_smask && effective->color_shader_mask.raw == 0));
                const bool depth_formats_match =
                    formats.depth_format == span.formats.depth_format &&
                    formats.stencil_format == span.formats.stencil_format;
                const bool depth_unused_ok =
                    formats.depth_format == vk::Format::eUndefined &&
                    formats.stencil_format == vk::Format::eUndefined &&
                    !effective->depth_control.depth_enable &&
                    !effective->depth_control.stencil_enable &&
                    !effective->depth_control.depth_bounds_enable &&
                    ((sess_pack ? sess_tmask : TmaskInPassEnabled()) || sess_smask ||
                     sess_occ_batch || sess_span_occ_flag);
                const bool unused_attachments_ok =
                    g_instance != nullptr && g_instance->HasDynamicRenderingUnusedAttachments() &&
                    (color_formats_match || color_unused_ok) &&
                    (depth_formats_match || depth_unused_ok) &&
                    formats.rasterization_samples == span.formats.rasterization_samples &&
                    formats.mixed_depth_samples == span.formats.mixed_depth_samples &&
                    formats.sample_counts.depthStencilAttachmentSamples ==
                        span.formats.sample_counts.depthStencilAttachmentSamples;
                need_close_span =
                    (!unused_attachments_ok && span.formats_hash != HashRenderingFormats(formats)) ||
                    span.table_epoch != env.table_epoch || span.table_masks != env.table_masks ||
                    span.set1 != env.bindless_set || span.set2 != env.ready_set ||
                    (sess_scale_key &&
                     (span.recorded_target_scale != effective_scale ||
                      (!sess_pass_bda && span.recorded_cpass.scene_size != effective_scene_size))) ||
                    (sess_motion_key && !sess_pass_bda &&
                     span.recorded_cpass.motion_param != want_motion_param) ||
                    (ctx.build.primary_stream != nullptr && [&]() noexcept {
                        PrimaryPassSignature cur_sig{};
                        return !ResolvePrimaryPassSignature(*effective, effective_scale.data(),
                                                            cur_sig) ||
                               !ctx.build.primary_sig.CompatibleForSuspendResume(cur_sig);
                    }());
            }
            if (need_close_span) {
                reuse_direct_row = false;
                CloseSpanPrimaryAware(ctx, CloseReason::EnvChange);
                if (skip_hw_vb_rebind) {
                    skip_hw_vb_rebind = false;
                    if (!run_resolve_hw_vb()) {
                        return reject_fate(ZeroAbInlineReason::RecVfetch);
                    }
                }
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
                (sess_range_skip ||
                 (sess_occ_edge_fix && !stream.preamble.occlusion_events.empty())) &&
                stream.preamble.dwords != 0 && stream.preamble.end_addr == packet_addr;
            const u64 span_start = use_preamble ? stream.preamble.start_addr : packet_addr;
            const u32 preamble_first_word = use_preamble ? stream.preamble.first_word : 0u;
            if (!BeginSpan(ctx, *pub, formats, env, span_start, *effective, effective_scale,
                           effective_scene_size, want_motion_param)) {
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

        if (reuse_direct_row && ctx.build.open) {
            slot = fp.last_direct_slot;
        } else {
            reuse_direct_row = false;
            if (!ReserveSlot(ctx, slot)) {
                ReportDrawReject("limit", nullptr, stream, pub);
                CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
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
                CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecIndex);
            }
            override_index_count = stream.ib_declared_indices;
        }
        if (!ResolveIndexCached(ctx, *effective, op, index_offset, index, override_index_count)) {
            g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
            ReportDrawReject("index", nullptr, stream, pub);
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecIndex);
        }
        RecordedSpan& span = ctx.build.span;
        if (index.is_mirror) {
            if (((span.has_mirror_ib || span.has_mirror_vb) &&
                 span.expected_valid_version != index.valid_version) ||
                (draw_has_mirror_vb && draw_mirror_valid_version != index.valid_version)) {
                CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
            span.has_mirror_ib = true;
            if (index.needs_barrier) {
                span.has_ib_barrier = true;
            }
            span.expected_valid_version = index.valid_version;
            {
                static const bool safe_promote_ib = !bb_env_off("BB_DGPU_SAFE_PROMOTE");
                const bool allow_unsettled = index.needs_barrier || !safe_promote_ib;
                ctx.build.AddMirrorRef(index.va, index.byte_size, index.buffer, index.offset,
                                       allow_unsettled);
            }
            if (sess_report) {
                NoteZeroAbGpuIbMirrorDraw();
            }
        } else {
            if (!span.has_in_place && g_gpu_memory != nullptr) {
                if (use_hw_vi && hw_vi.count > 0 &&
                    g_gpu_memory->SourceVersion() != vb_source_version) {
                    CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                    return reject_fate(ZeroAbInlineReason::RecOther);
                }
                span.gpu_write_seq = g_gpu_memory->SourceVersion();
            }
            if (!vbib_fast || index.va != ctx.build.last_noted_ib_va ||
                index.byte_size != ctx.build.last_noted_ib_size) {
                NoteSpanIndexRange(span.in_place_ranges, index.va, index.byte_size,
                                   g_gpu_memory->BlockShift());
                if (sess_gpu_vb_ib || sess_report) {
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
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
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
                ctx.build.AddMirrorRef(va, bytes, out_buf, out_off, true);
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
            static const bool indirect_barrier_fix = !bb_env_off("BB_GAME_VK_INDIRECT_BARRIER_FIX");
            if (indirect_barrier_fix ||
                (g_buffer_cache != nullptr && g_buffer_cache->HasGpuWrittenInRange(va, bytes))) {
                draw_has_indirect_barrier = true;
            }
            RecordedSpan& sp = ctx.build.span;
            if (!sp.has_in_place && !draw_has_indirect_in_place) {
                sp.gpu_write_seq = g_gpu_memory->SourceVersion();
            } else if (sp.gpu_write_seq != g_gpu_memory->SourceVersion()) {
                return false;
            }
            NoteSpanIndexRange(sp.in_place_ranges, va, bytes, block_shift);
            if (sess_gpu_vb_ib || sess_report) {
                NoteSpanByteRange(sp.exact_ib_ranges, va, bytes);
            }
            out_buf = vk::Buffer(bind.buffer);
            out_off = bind.offset;
            draw_has_indirect_in_place = true;
            return true;
        };
        const u64 args_bytes = u64(indirect_spec->stride) * indirect_spec->max_count;
        if (!resolve_ind_buf(indirect_spec->args_va, args_bytes, ind_args_buf, ind_args_off)) {
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
        if (indirect_spec->count_va != 0 &&
            !resolve_ind_buf(indirect_spec->count_va, 4u, ind_cnt_buf, ind_cnt_off)) {
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    (void)draw_has_indirect_mirror;

    if (!BeginSecondary(ctx)) {
        CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    const Pipeline* const draw_pipeline = pre_draw_pipeline;
    const bool direct_bindless_on = sess_direct_bindless;
    bool emitted_direct_bindless_this_draw = false;
    u64 emitted_direct_inv = 0;
    u64 emitted_direct_snap = 0;
    u64 emitted_direct_bgen = 0;
    u64 emitted_direct_cpu = 0;
    u64 emitted_direct_gpu = 0;
    bool emitted_direct_typed_hw = false;
    bool emitted_direct_nested_srt = false;
    u32 row = slot;
    if (dyn_color_spec_active && row != Shader::AbiV2::ReadyCompactNoRow &&
        row > Shader::AbiV2::DynamicColorSpecRowMask) {
        CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    vk::CommandBuffer cmd = ctx.build.cmdbuf;
    const vk::PipelineLayout layout = env.ready_layout;

    if (!reuse_direct_row) {
    const bool verify_prep = ShaderV2::ReadyGpuFlatPrepVerify();
    const bool host_ord8_fail = !sess_host_prep_v2 && active_host_indices->ordinal_overflow;
    const bool host_eligible =
        sess_host_prep && !draw_samples_scene_proxy &&
        (!pub->multistage || sess_host_prep_multi) &&
        g_buffer_cache != nullptr &&
        active_host_indices->CanHostPrep(sess_host_prep_v2) && draw_pipeline != nullptr;
    const u64 cur_snapshot = host_eligible ? V2Ready::ResolveSnapshot(*g_buffer_cache) : 0;
    const u64 cur_inv = host_eligible ? V2Ready::InvalidationEpoch() : 0;
    const bool ranges_wanted = Vulkan::V2ReadyReads::RangesWanted() && draw_pipeline != nullptr;
    bool draw_touches_ce = false;
    if (ranges_wanted && V2ReadyCeRing::Enabled()) {
        for (const Shader::Info* stage : draw_pipeline->GetStages()) {
            if (stage == nullptr) {
                continue;
            }
            const u32 st = u32(stage->sw_stage);
            const u16 mask = draw_pipeline->ReadyConstOnlyRootMask(st);
            std::span<const u32> ud;
            switch (stage->sw_stage) {
            case Shader::SwStage::Vertex: ud = vs_ud; break;
            case Shader::SwStage::Fragment: ud = ps_ud; break;
            case Shader::SwStage::TessellationControl: ud = hs_ud; break;
            case Shader::SwStage::TessellationEval: ud = ds_ud; break;
            case Shader::SwStage::Geometry: ud = gs_ud; break;
            default: break;
            }
            if (mask != 0 && !ud.empty() &&
                V2Ready::StageTouchesCe(mask, ud, draw_pipeline->ReadyRootBytes(st))) {
                draw_touches_ce = true;
                break;
            }
        }
    }
    const bool need_dyn_motion_input =
        sess_motion_dyn && effective_motion_class == MotionClass::Dynamic &&
        pub->pipeline != nullptr;
    const bool direct_bindless_eligible =
        direct_bindless_on && !draw_samples_written_target && !dynamic_clip_planes &&
        !needs_row_fallback && sess_host_prep && sess_host_prep_v2 && !pub->multistage &&
        !verify_prep && !sess_verify && sess_pre_dispatch && host_eligible &&
        !need_dyn_motion_input && !draw_touches_ce;
    const bool want_skip_input =
        direct_bindless_eligible ||
        (sess_skip_input && !draw_samples_written_target && sess_host_prep && sess_host_prep_v2 &&
         !verify_prep && sess_pre_dispatch && host_eligible && !need_dyn_motion_input &&
         !draw_touches_ce);
    const bool need_chunk_split =
        (sess_host_prep_v2 && !verify_prep &&
         ctx.build.slots.NeedsHostPrepSplit(host_eligible, cur_snapshot, cur_inv, env.table_epoch,
                                            env.ready_set)) ||
        (ctx.build.slots.used > 0 && ctx.build.chunk_inputs_omitted != want_skip_input);
    if (need_chunk_split) {
        if (!SplitHostPrepChunk(ctx, slot)) {
            ReportDrawReject("limit", nullptr, stream, pub);
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    row = slot;
    if (dyn_color_spec_active && row != Shader::AbiV2::ReadyCompactNoRow &&
        row > Shader::AbiV2::DynamicColorSpecRowMask) {
        CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecOther);
    }
    if (pub->multistage && !ReserveMultiRow(slot, row)) {
        CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
        return reject_fate(ZeroAbInlineReason::RecMultistageRow);
    }

    {
        const RecordProfScope bine_prep{ctx, RecordProf::PrepRow};
        const CachedPrepRowTemplate* const active_prep_tpl =
            (sess_prep_row_cache && draw_cache_hit && draw_cache_slot != nullptr &&
             draw_cache_slot->prep_template.valid)
                ? &draw_cache_slot->prep_template
                : nullptr;
        bool direct_bindless_emitted = false;
        if (direct_bindless_on) [[unlikely]] {
            const int db_rc = [&]() __attribute__((noinline, cold)) -> int {
            Shader::AbiV2::ReadyGpuDrawRow* const direct_dst =
                (!pub->multistage && !verify_prep) ? RowPtr(slot) : nullptr;
            V2DirectBindless::DirectEmitParams dparams{};
            dparams.buffer_cache = g_buffer_cache;
            dparams.pipeline = draw_pipeline;
            dparams.pipeline_id =
                static_cast<u64>(reinterpret_cast<uintptr_t>(draw_pipeline));
            dparams.material_hash =
                token_mat_hash != 0 ? token_mat_hash : draw_cache_key.material_hash;
            dparams.table_epoch = env.table_epoch;
            dparams.bindless_gen = V2DirectBindless::CurrentBindlessGen();
            dparams.invalidation_epoch = cur_inv;
            dparams.resolve_snapshot = cur_snapshot;
            dparams.cpu_change_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
            dparams.gpu_written_ver =
                g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0ull;
            dparams.host_ok = direct_bindless_eligible && direct_dst != nullptr;
            dparams.typed_hw = ShaderV2::ReadyTypedHwWanted();
            dparams.nested_srt = ShaderV2::ReadyNestedSrtWanted();
            dparams.allow_row_delta = sess_row_delta;
            dparams.arena_slot = slot;
            dparams.vs_ud = vs_ud;
            dparams.ps_ud = ps_ud;
            if (dparams.host_ok) {
                if (active_prep_tpl != nullptr) {
                    active_prep_tpl->CopyPackedIndicesTo(dparams.image_index,
                                                         dparams.sampler_index);
                    active_prep_tpl->CopyPackedPsExtIndicesTo(dparams.ps_image_index_ext,
                                                              dparams.ps_sampler_index_ext);
                } else {
                    for (u32 i = 0; i < dparams.image_index.size(); ++i) {
                        dparams.image_index[i] =
                            u32(active_host_indices->images[i * 2]) |
                            (u32(active_host_indices->images[i * 2 + 1]) << 16);
                        dparams.sampler_index[i] =
                            u32(active_host_indices->samplers[i * 2]) |
                            (u32(active_host_indices->samplers[i * 2 + 1]) << 16);
                    }
                    for (u32 i = 0; i < dparams.ps_image_index_ext.size(); ++i) {
                        dparams.ps_image_index_ext[i] =
                            u32(active_host_indices->ps_images_ext[i * 2]) |
                            (u32(active_host_indices->ps_images_ext[i * 2 + 1]) << 16);
                        dparams.ps_sampler_index_ext[i] =
                            u32(active_host_indices->ps_samplers_ext[i * 2]) |
                            (u32(active_host_indices->ps_samplers_ext[i * 2 + 1]) << 16);
                    }
                }
                if (last_token_hit && ctx.last_draw_token.srt_valid) {
                    dparams.srt_root_count = ctx.last_draw_token.srt_root_count;
                    dparams.srt_roots = ctx.last_draw_token.srt_roots;
                    dparams.srt_sizes = ctx.last_draw_token.srt_sizes;
                    dparams.srt_epochs = ctx.last_draw_token.srt_epochs;
                    dparams.srt_epochs_precomputed = true;
                } else if (srt_extracted.ok && srt_extracted.root_count != 0) {
                    dparams.srt_root_count = srt_extracted.root_count;
                    dparams.srt_roots = srt_extracted.roots;
                    dparams.srt_sizes = srt_extracted.sizes;
                }
            }
            if (V2DirectBindless::TryEmitDirectBindlessRow(dparams, direct_dst)) {
                direct_bindless_emitted = true;
                if (ctx.build.slots.used == 0) {
                    ctx.build.slots.host_ok = true;
                    ctx.build.slots.host_resolve_snapshot = cur_snapshot;
                    ctx.build.slots.host_inv_epoch = cur_inv;
                    ctx.build.slots.host_table_epoch = env.table_epoch;
                    ctx.build.slots.host_ready_set = env.ready_set;
                    ctx.build.chunk_inputs_omitted = true;
                    V2DirectBindless::NoteComputeChunkElided();
                } else if (ctx.build.slots.host_resolve_snapshot != cur_snapshot ||
                           ctx.build.slots.host_inv_epoch != cur_inv ||
                           ctx.build.slots.host_table_epoch != env.table_epoch ||
                           ctx.build.slots.host_ready_set != env.ready_set) {
                    V2DirectBindless::MarkSlotDirectReady(slot, false);
                    V2DirectBindless::NoteArenaSlotFallback(slot);
                    direct_bindless_emitted = false;
                }
                if (direct_bindless_emitted) {
                    emitted_direct_bindless_this_draw = true;
                    emitted_direct_inv = cur_inv;
                    emitted_direct_snap = cur_snapshot;
                    emitted_direct_bgen = dparams.bindless_gen;
                    emitted_direct_cpu = dparams.cpu_change_epoch;
                    emitted_direct_gpu = dparams.gpu_written_ver;
                    emitted_direct_typed_hw = dparams.typed_hw;
                    emitted_direct_nested_srt = dparams.nested_srt;
                    ctx.build.span.inputs_omitted = true;
                    ctx.build.span.host_inv_epoch = cur_inv;
                    ctx.build.span.host_resolve_snapshot = cur_snapshot;
                    ctx.build.span.host_rebind_gen = V2Ready::ImageRebindGeneration();
                    if (ctx.build.primary_stream != nullptr) {
                        if (!ctx.build.prologue_host_barrier_emitted) {
                            if (V2DirectBindless::EnsurePrimaryPrologueBarrier(
                                    *ctx.build.primary_stream)) {
                                ctx.build.prologue_host_barrier_emitted = true;
                            }
                        }
                    } else {
                        static const bool lazy_db_barrier =
                            !bb_env_off("BB_V2_DIRECT_BINDLESS_LAZY_BARRIER");
                        if (!lazy_db_barrier) {
                            ctx.build.span.has_indirect_barrier = true;
                        }
                    }
                }
            }
            if (!direct_bindless_emitted && ctx.build.slots.used > 0 &&
                ctx.build.chunk_inputs_omitted) {
                if (!SplitHostPrepChunk(ctx, slot)) {
                    ReportDrawReject("limit", nullptr, stream, pub);
                    CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                    return 1;
                }
                row = slot;
                if (dyn_color_spec_active && row != Shader::AbiV2::ReadyCompactNoRow &&
                    row > Shader::AbiV2::DynamicColorSpecRowMask) {
                    CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                    return 1;
                }
                if (pub->multistage && !ReserveMultiRow(slot, row)) {
                    CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                    return 2;
                }
            }
            return 0;
            }();
            if (db_rc != 0) {
                return reject_fate(db_rc == 1 ? ZeroAbInlineReason::RecOther
                                              : ZeroAbInlineReason::RecMultistageRow);
            }
        }
        Shader::AbiV2::ReadyGpuPrepInput* input = nullptr;
        const auto ensure_prep_input = [&]() noexcept -> bool {
            if (input != nullptr) {
                return true;
            }
            input = InputPtr(slot);
            if (input == nullptr) {
                return false;
            }
            if (active_prep_tpl != nullptr) {
                active_prep_tpl->WritePrepInput(*input, use_pulled_twin, row, env.table_epoch,
                                                env.table_masks, env.page_shift,
                                                !sess_prep_no_zero, vs_ud, ps_ud, hs_ud, ds_ud,
                                                gs_ud);
            } else {
                FillReadyPrepInputFromRegs(
                    *effective, use_pulled_twin ? pub->twin_plan_id : pub->plan_id, row,
                    env.table_epoch, env.table_masks, env.page_shift, !sess_prep_no_zero, *input);
            }
            FillPrepClipPlanes(*input, *effective);
            if (needs_row_fallback) {
                static_assert(sizeof(input->clip_planes) >= 24 * sizeof(u32));
                if ((input->flags & Shader::AbiV2::ReadyGpuPrepInputClipPlanes) == 0u) {
                    input->clip_planes = {};
                }
                std::memcpy(reinterpret_cast<u8*>(&input->clip_planes) +
                                Shader::AbiV2::DynamicColorSpecRowClipDwordBase * sizeof(u32),
                            packed_dyn_color_spec.words.data(), sizeof(packed_dyn_color_spec.words));
                input->flags |= Shader::AbiV2::ReadyGpuPrepInputClipPlanes;
            }
            return true;
        };
        if (direct_bindless_on && !direct_bindless_emitted) [[unlikely]] {
            V2DirectBindless::MarkSlotDirectReady(slot, false);
            V2DirectBindless::NoteArenaSlotFallback(slot);
        }
        if (!direct_bindless_emitted && !want_skip_input && !ensure_prep_input()) {
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }

        bool flat_chunks_recorded = false;
        if (!direct_bindless_emitted && sess_host_prep) {
            const bool nested_srt = ShaderV2::ReadyNestedSrtWanted();
            const bool draw_cache_opt = sess_draw_cache_opt;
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
                    static const bool clear_motion_param =
                        !bb_env_off("BB_GAME_VK_DIRECT_PREP_CLEAR_MOTION_PARAM");
                    if (clear_motion_param) {
                        dst.motion_param = 0;
                    }
                }
                if (active_prep_tpl != nullptr) {
                    active_prep_tpl->CopyPackedIndicesTo(dst.image_index, dst.sampler_index);
                    active_prep_tpl->CopyPackedPsExtIndicesTo(dst.ps_image_index_ext,
                                                              dst.ps_sampler_index_ext);
                } else {
                    for (u32 i = 0; i < dst.image_index.size(); ++i) {
                        dst.image_index[i] = u32(active_host_indices->images[i * 2]) |
                                             (u32(active_host_indices->images[i * 2 + 1]) << 16);
                        dst.sampler_index[i] = u32(active_host_indices->samplers[i * 2]) |
                                               (u32(active_host_indices->samplers[i * 2 + 1]) << 16);
                    }
                    for (u32 i = 0; i < dst.ps_image_index_ext.size(); ++i) {
                        dst.ps_image_index_ext[i] =
                            u32(active_host_indices->ps_images_ext[i * 2]) |
                            (u32(active_host_indices->ps_images_ext[i * 2 + 1]) << 16);
                        dst.ps_sampler_index_ext[i] =
                            u32(active_host_indices->ps_samplers_ext[i * 2]) |
                            (u32(active_host_indices->ps_samplers_ext[i * 2 + 1]) << 16);
                    }
                }
                if (dynamic_clip_planes) {
                    dst.clip_planes = ReadClipPlanes(*effective);
                } else if (verify_prep) {
                    dst.clip_planes = {};
                }
                if (needs_row_fallback) {
                    static_assert(sizeof(dst.clip_planes) >=
                                  (Shader::AbiV2::DynamicColorSpecRowClipDwordBase +
                                   Shader::MaxColorBuffers) *
                                      sizeof(u32));
                    std::memcpy(reinterpret_cast<u8*>(&dst.clip_planes) +
                                    Shader::AbiV2::DynamicColorSpecRowClipDwordBase * sizeof(u32),
                                packed_dyn_color_spec.words.data(),
                                sizeof(packed_dyn_color_spec.words));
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
                        aux_index, dst_multi->flat, dst_multi->aux, pull, false, ext);
                    if (needs_row_fallback) {
                        std::memcpy(reinterpret_cast<u8*>(&dst_multi->clip_planes) +
                                        Shader::AbiV2::DynamicColorSpecRowClipDwordBase *
                                            sizeof(u32),
                                    packed_dyn_color_spec.words.data(),
                                    sizeof(packed_dyn_color_spec.words));
                    }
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
                    const bool tpl_ext_on = sess_tpl_ext;
                    const u64 cur_cpu_epoch =
                        BbMem::LoadCpuChangeEpoch(std::memory_order_acquire);
                    const u64 cur_gpu_ver =
                        g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0ull;
                    const auto diff_ud_mask = [](std::span<const u32> live,
                                                 const std::array<u32, 16>& ref,
                                                 u16 mask) noexcept -> u16 {
                        u16 diff = 0;
                        u32 m = mask;
                        while (m != 0u) {
                            const u32 s = u32(std::countr_zero(m));
                            m &= m - 1u;
                            const u32 lv = s < live.size() ? live[s] : 0u;
                            if (lv != ref[s]) {
                                diff |= u16(1u << s);
                            }
                        }
                        return diff;
                    };
                    auto& tpl = ctx.prep_row_template;
                    const bool tpl_tables_safe =
                        (!draw_pipeline->VertexPulled() &&
                         draw_pipeline->ReadyRootMask(0) == 0u &&
                         draw_pipeline->ReadyRootMask(1) == 0u) ||
                        (last_token_hit && ctx.last_draw_token.srt_valid);
                    const bool tpl_base_ok =
                        sess_prep_template && !verify_prep && tpl.valid && tpl_tables_safe &&
                        tpl.pipeline == draw_pipeline && tpl.stream_serial == stream.serial &&
                        tpl.resolve_snapshot == cur_snapshot &&
                        tpl.inv_epoch == cur_inv &&
                        tpl.table_epoch == env.table_epoch &&
                        tpl.cpu_change_epoch == cur_cpu_epoch &&
                        tpl.gpu_written_ver == cur_gpu_ver &&
                        (stream.dirty_flags &
                         (DirtyFlags::kPrograms | DirtyFlags::kAuxUd)) == 0u &&
                        (tpl_ext_on
                             ? (tpl.has_typed_hw == typed_hw &&
                                tpl.has_ext == (ext != nullptr))
                             : (!typed_hw && ext == nullptr &&
                                stream.dirty_vs_ud_slots == 0u &&
                                stream.dirty_ps_ud_slots == 0u));
                    u16 diff_vs = 0;
                    u16 diff_ps = 0;
                    if (tpl_base_ok) {
                        diff_vs = diff_ud_mask(vs_ud, tpl.vs_ud,
                                               tpl_ext_on ? tpl.used_vs_mask : u16(0xFFFFu));
                        diff_ps = diff_ud_mask(ps_ud, tpl.ps_ud,
                                               tpl_ext_on ? tpl.used_ps_mask : u16(0xFFFFu));
                    }
                    const auto& read_plan = draw_pipeline->GetReadyReadPlan();
                    const u32 flat_sb_cap = ext != nullptr ? 16u : 8u;
                    const bool flat_covers_pull =
                        !read_plan.has_vertex_attrs ||
                        (!draw_pipeline->VertexPulled() && use_hw_vi &&
                         !read_plan.vertex_always_unbounded) ||
                        (draw_pipeline->VertexPulled() && !read_plan.vertex_always_unbounded &&
                         read_plan.vertex_pull_attr_count <= pull.size());
                    const bool can_flat_chunks =
                        ranges_wanted && ctx.build.flat_chunk_dedup_ok && !draw_touches_ce &&
                        ctx.build.span.ce_draws.empty() && !verify_prep &&
                        !read_plan.always_unbounded && read_plan.max_sb_table_index < flat_sb_cap &&
                        flat_covers_pull &&
                        (!ctx.build.any_draw || ctx.build.span.span_dedup_reads.active);
                    V2ReadyReads::FlatChunkSink chunk_sink{
                        &ctx.build.read_chunk_dedup, &ctx.build.span.span_dedup_reads,
                        can_flat_chunks ? V2ReadyReads::WantFineRingNow() : false, false};
                    const bool tpl_chunks_ready =
                        !can_flat_chunks || (tpl.chunk_span_seq == ctx.build.span_seq);
                    const bool can_reuse_template =
                        tpl_base_ok && tpl_chunks_ready && diff_vs == 0u && diff_ps == 0u;
                    const bool can_delta_template =
                        !can_reuse_template && tpl_base_ok && tpl_chunks_ready && tpl_ext_on &&
                        sess_row_delta && tpl.dep_map != nullptr && tpl.dep_map->valid;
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
                    } else if (can_delta_template) {
                        (void)V2Ready::UpdateFlatRowDelta(
                            *g_buffer_cache, *draw_pipeline, *tpl.dep_map, diff_vs, diff_ps, vs_ud,
                            ps_ud, tpl.row.flat,
                            typed_hw
                                ? std::span<Shader::AbiV2::ReadyFlatPullAttr>{tpl.row.pull}
                                : std::span<Shader::AbiV2::ReadyFlatPullAttr>{},
                            false, ext != nullptr ? &tpl.ext : nullptr,
                            can_flat_chunks ? &chunk_sink : nullptr);
                        for (u32 bits = diff_vs; bits != 0u; bits &= bits - 1u) {
                            const u32 s = u32(std::countr_zero(bits));
                            tpl.vs_ud[s] = s < vs_ud.size() ? vs_ud[s] : 0u;
                        }
                        for (u32 bits = diff_ps; bits != 0u; bits &= bits - 1u) {
                            const u32 s = u32(std::countr_zero(bits));
                            tpl.ps_ud[s] = s < ps_ud.size() ? ps_ud[s] : 0u;
                        }
                        if (can_flat_chunks && chunk_sink.saw_vsharp) {
                            tpl.saw_vsharp = true;
                        }
                        if (!draw_cache_opt) {
                            std::memset(dst_row, 0, row_bytes);
                        }
                        std::memcpy(&dst_row->flat, &tpl.row.flat, sizeof(dst_row->flat));
                        if (typed_hw) {
                            dst_row->pull = tpl.row.pull;
                        }
                        if (ext != nullptr) {
                            std::memcpy(ext, &tpl.ext, sizeof(*ext));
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
                                                    dst_row->flat, pull, false, ext,
                                                    can_flat_chunks ? &chunk_sink : nullptr);
                        if (sess_prep_template && !verify_prep &&
                            (tpl_ext_on || (!typed_hw && ext == nullptr))) {
                            std::memcpy(&tpl.row.flat, &dst_row->flat, sizeof(dst_row->flat));
                            if (tpl_ext_on) {
                                if (typed_hw) {
                                    tpl.row.pull = dst_row->pull;
                                }
                                if (ext != nullptr) {
                                    std::memcpy(&tpl.ext, ext, sizeof(*ext));
                                }
                                if (tpl.dep_map == nullptr || tpl.pipeline != draw_pipeline ||
                                    tpl.has_typed_hw != typed_hw ||
                                    tpl.has_ext != (ext != nullptr)) {
                                    tpl.dep_map = &V2Ready::GetCachedFlatRowDepMap(
                                        *draw_pipeline, typed_hw, ext != nullptr);
                                    tpl.used_vs_mask = tpl.dep_map->used_vs_mask;
                                    tpl.used_ps_mask = tpl.dep_map->used_ps_mask;
                                }
                                tpl.has_typed_hw = typed_hw;
                                tpl.has_ext = (ext != nullptr);
                            } else {
                                tpl.has_typed_hw = false;
                                tpl.has_ext = false;
                            }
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
                            tpl.pipeline = draw_pipeline;
                            tpl.stream_serial = stream.serial;
                            tpl.chunk_span_seq = can_flat_chunks ? ctx.build.span_seq : 0ull;
                            tpl.saw_vsharp = chunk_sink.saw_vsharp;
                            tpl.valid = true;
                        } else {
                            tpl.valid = false;
                        }
                    }
                    if (can_flat_chunks) {
                        if (!read_plan.flat_roots_cover_all) {
                            for (const auto& r : read_plan.roots) {
                                const std::span<const u32> ud =
                                    (r.ud_slot == 0u) ? vs_ud : ((r.ud_slot == 1u) ? ps_ud : std::span<const u32>{});
                                if (u32(r.root) + 1u >= ud.size() || r.bytes == 0u) {
                                    chunk_sink.MarkUnknown(1u); // Unbounded::Root
                                    break;
                                }
                                const VAddr addr =
                                    u64(ud[r.root]) | (u64(ud[r.root + 1u] & 0xFFFFu) << 32);
                                if (addr != 0) {
                                    chunk_sink.Record(addr, r.bytes, false);
                                }
                            }
                            for (const auto& c : read_plan.consts) {
                                const std::span<const u32> ud =
                                    (c.ud_slot == 0u) ? vs_ud : ((c.ud_slot == 1u) ? ps_ud : std::span<const u32>{});
                                if (u32(c.root) + 1u >= ud.size()) {
                                    chunk_sink.MarkUnknown(2u); // Unbounded::Constants
                                    break;
                                }
                                const VAddr addr =
                                    u64(ud[c.root]) | (u64(ud[c.root + 1u] & 0xFFFFu) << 32);
                                if (addr != 0 && c.bytes != 0) {
                                    chunk_sink.Record(addr, c.bytes, false);
                                }
                            }
                        }
                        if (!draw_pipeline->VertexPulled() && use_hw_vi && !skip_hw_vb_rebind) {
                            for (u32 i = 0; i < hw_vi.count; ++i) {
                                if (hw_vi.vas[i] != 0 && hw_vi.sizes[i] != 0) {
                                    chunk_sink.Record(hw_vi.vas[i], hw_vi.sizes[i] + 16ull, false);
                                }
                            }
                        }
                        ctx.build.span.span_dedup_reads.active = true;
                        ++ctx.build.span.span_dedup_reads.total_draws;
                        if (chunk_sink.saw_vsharp || (can_reuse_template && tpl.saw_vsharp)) {
                            ++ctx.build.span.span_dedup_reads.vsharp_draws;
                        }
                        flat_chunks_recorded = true;
                    }
                    finish_host_row(*dst_row, VerifyRowsBaseBda(), slot, row_bytes);
                    filled = true;
                } else {
                    ctx.prep_row_template.valid = false;
                }
            }
            if (!filled) {
                ctx.prep_row_template.valid = false;
                if (pub->multistage && !sess_host_prep_multi) {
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
                if (!ensure_prep_input()) {
                    CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                    return reject_fate(ZeroAbInlineReason::RecOther);
                }
                if (verify_prep) {
                    input->flags &= ~Shader::AbiV2::ReadyGpuPrepInputVerify;
                }
                ctx.build.slots.host_ok = false;
                ctx.build.chunk_inputs_omitted = false;
            } else if (want_skip_input && ctx.build.slots.host_ok) {
                if (ctx.build.slots.used == 0) {
                    ctx.build.chunk_inputs_omitted = true;
                }
                ctx.build.span.inputs_omitted = true;
                ctx.build.span.host_inv_epoch = cur_inv;
                ctx.build.span.host_resolve_snapshot = cur_snapshot;
                ctx.build.span.host_rebind_gen = V2Ready::ImageRebindGeneration();
            } else if (!ensure_prep_input()) {
                CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
                return reject_fate(ZeroAbInlineReason::RecOther);
            }
        }

        // BB_V2_READY_WRITE_WAIT: keep user data from cached host span rather than reading WC input.
        if (ranges_wanted) {
            RecordedSpan& span = ctx.build.span;
            if (flat_chunks_recorded) {
                if (span.inputs_omitted) {
                    ReadyDrawReads reads{};
                    reads.pipeline = draw_pipeline;
                    std::copy_n(vs_ud.begin(), std::min(vs_ud.size(), reads.vs_ud.size()),
                                reads.vs_ud.begin());
                    std::copy_n(ps_ud.begin(), std::min(ps_ud.size(), reads.ps_ud.size()),
                                reads.ps_ud.begin());
                    span.ready_reads.push_back(reads);
                }
            } else {
                std::array<u32, 16> vs_ud_arr{};
                std::array<u32, 16> ps_ud_arr{};
                std::copy_n(vs_ud.begin(), std::min(vs_ud.size(), vs_ud_arr.size()),
                            vs_ud_arr.begin());
                std::copy_n(ps_ud.begin(), std::min(ps_ud.size(), ps_ud_arr.size()),
                            ps_ud_arr.begin());
                const bool worker_dedup =
                    !draw_touches_ce && span.ce_draws.empty() &&
                    V2ReadyReads::ChunkTicksEnabled() &&
                    (span.span_dedup_reads.active ||
                     V2ReadyReads::ReadTickSpanDedupEnabled() ||
                     (WorkerSpanReadDedupEnabled() && !IsProcessMainThread()));
                if (worker_dedup) {
                    V2ReadyReads::CollectDrawChunksIntoSpan(
                        ctx.build.read_chunk_dedup, span.span_dedup_reads, *draw_pipeline,
                        vs_ud_arr, ps_ud_arr, true);
                    if (span.inputs_omitted) {
                        ReadyDrawReads reads{};
                        reads.pipeline = draw_pipeline;
                        reads.vs_ud = vs_ud_arr;
                        reads.ps_ud = ps_ud_arr;
                        span.ready_reads.push_back(reads);
                    }
                } else {
                    if (draw_touches_ce && span.span_dedup_reads.active) {
                        if (span.inputs_omitted) {
                            span.span_dedup_reads.active = false;
                        } else {
                            if (!span.span_dedup_reads.has_unknown) {
                                span.span_dedup_reads.unknown_reason = 2u; // Unbounded::Constants (CE)
                            }
                            span.span_dedup_reads.has_unknown = true;
                        }
                    }
                    const bool prev_not_ce =
                        span.ce_draws.empty() ||
                        span.ce_draws.back().ready_read_index + 1u != span.ready_reads.size();
                    const bool skip_dup_ready_read =
                        !draw_touches_ce && prev_not_ce &&
                        V2ReadyReads::SpanDedupBoundedEnabled() &&
                        !draw_pipeline->IsMultiStageReady() && !span.ready_reads.empty() &&
                        span.ready_reads.back().pipeline == draw_pipeline &&
                        span.ready_reads.back().vs_ud == vs_ud_arr &&
                        span.ready_reads.back().ps_ud == ps_ud_arr;
                    if (!skip_dup_ready_read) {
                        ReadyDrawReads reads{};
                        reads.pipeline = draw_pipeline;
                        reads.vs_ud = vs_ud_arr;
                        reads.ps_ud = ps_ud_arr;
                        const u32 read_idx = u32(span.ready_reads.size());
                        span.ready_reads.push_back(reads);
                        if (draw_touches_ce) {
                            span.ce_draws.push_back({slot, read_idx});
                            V2ReadyCeRing::NoteRecorderCeDraw();
                        }
                    }
                }
            }
        }
    }
    } // end if (!reuse_direct_row)

    const RecordProfScope bine_vk_prof{ctx, RecordProf::VkRecord};
    const vk::Pipeline handle =
        use_pulled_twin
            ? (pub->twin_pipeline != nullptr ? pub->twin_pipeline->Handle() : pub->twin_handle)
            : (pub->pipeline != nullptr ? pub->pipeline->Handle() : pub->handle);
    if (!handle) {
        return false;
    }
    const u64 dynamic_hash =
        fp_dec.same_dynamic
            ? fp.dynamic_hash
            : (seed_cache_hit ? seed_dynamic_hash : [&] {
                  const RecordProfScope bine_prof{ctx, RecordProf::HashDynamic};
                  return HashDynamicBaseState(*effective);
              }());
    const u64 draw_rows = pub->multistage ? MultiRowsBaseBda() : RowsBaseBda();
    const bool skip_open_span_cpass =
        (fp_dec.same_dynamic && want_motion_param == ctx.build.last_cpass.motion_param) ||
        (sess_pack && ctx.build.any_draw && sess_scale_key &&
         (self_contained || seed_cache_hit) &&
         (stream.dirty_flags & (DirtyFlags::kDynamicRegs | DirtyFlags::kPassTargets)) == 0u &&
         dynamic_hash == ctx.build.last_dynamic_hash &&
         effective_scene_size == ctx.build.last_cpass.scene_size &&
         want_motion_param == ctx.build.last_cpass.motion_param &&
         u32(draw_rows) == ctx.build.last_cpass.rows_base_bda_lo &&
         u32(draw_rows >> 32) == ctx.build.last_cpass.rows_base_bda_hi);
    Shader::AbiV2::ReadyCompactPassPush cur_cpass{};
    if (!skip_open_span_cpass) {
        cur_cpass = ctx.build.last_cpass;
        FillPassTransform(*effective, effective_scale.data(), cur_cpass);
        cur_cpass.scene_size = effective_scene_size;
        cur_cpass.motion_param = want_motion_param;
        cur_cpass.rows_base_bda_lo = u32(draw_rows);
        cur_cpass.rows_base_bda_hi = u32(draw_rows >> 32);
    }
    if (!is_indirect && sess_draw_cache) {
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
        if (!draw_cache_hit && !fp_dec.same_pipeline && !sess_gate_filter) [[unlikely]] {
            [&]() __attribute__((noinline, cold)) {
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
                !sess_host_prep ||
                (sess_draw_cache_opt ? active_host_indices->CanCacheInDrawCache()
                                     : (active_host_indices->has_storage_image ||
                                        active_host_indices->CanHostPrep(sess_host_prep_v2)));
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
                    if (sess_host_prep) {
                        e.host_indices = host_indices;
                    }
                    if (sess_prep_row_cache) {
                        e.prep_template.Build(pub->plan_id, pub->twin_plan_id, pub->multistage,
                                              host_indices.images, host_indices.samplers,
                                              host_indices.aux_images, host_indices.aux_samplers,
                                              host_indices.ps_images_ext,
                                              host_indices.ps_samplers_ext);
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
                    if (ctx.draw_cache_static_ok.size() == ctx.draw_cache->entries.size()) {
                        const std::size_t memo_idx =
                            static_cast<std::size_t>(&e - ctx.draw_cache->entries.data());
                        ctx.draw_cache_static_ok[memo_idx] = GameThreadCtx::StaticOkMemo{
                            .entry_generation = e.entry_generation,
                            .stream_serial = stream.serial,
                            .static_regs_version = stream.static_regs_version,
                        };
                    }
                    token_fetch_w = fetch_w;
                    token_vs_w = vs_w;
                    token_ps_w = ps_w;
                    token_mat_hash = draw_cache_key.material_hash;
                }
            }
            }();
        }
    }
    const bool is_pulled_shader = draw_pipeline != nullptr && draw_pipeline->VertexPulled();
    const bool vi_already_set =
        sess_dyn_diff
            ? (ctx.build.dyn_state.vertex_input_mode !=
               EmittedDynamicState::VertexInputMode::Unset)
            : ctx.build.any_draw;
    const bool emit_empty_vi = !skip_hw_vb_rebind && (!use_hw_vi || hw_vi.count == 0) &&
                               !(is_pulled_shader && vi_already_set);
    const u64 vi_hash =
        (use_hw_vi && !skip_hw_vb_rebind && hw_vi.count > 0) ? HashHwVertexInput(hw_vi) : 0;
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
    if (sess_motion_dyn && effective_motion_class == MotionClass::Dynamic &&
        pub->pipeline != nullptr) [[unlikely]] {
        [&]() __attribute__((noinline, cold)) {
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
            std::copy_n(eff_vs_ud.begin(),
                        std::min<std::size_t>(eff_vs_ud.size(), dyn.vs_ud.size()),
                        dyn.vs_ud.begin());
            ctx.build.span.dynamic_motion.push_back(dyn);
        }();
    }
    std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> live_write_masks =
        fp_dec.same_dynamic ? fp.live_write_masks : pub->write_masks;
    if (!fp_dec.same_dynamic && env.caps.color_write_mask && sess_tmask &&
        pub->pipeline != nullptr) {
        const auto raw_masks = ComputeDynamicColorWriteMasks(
            *effective, pub->pipeline->GetGraphicsKey().mrt_mask, pub->motion_vectors != 0, true);
        for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
            live_write_masks[cb] = vk::ColorComponentFlags{raw_masks[cb]};
        }
    }
    if (sess_span_occ) {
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
            [&](u32 begin_slot) {
                FlushPendingMultiDraw(ctx.build);
                cmd.beginQuery(qpool, begin_slot, qflags);
            },
            [&](u32 end_slot) {
                FlushPendingMultiDraw(ctx.build);
                cmd.endQuery(qpool, end_slot);
            });
        if (!occ_ok) {
            CloseSpanPrimaryAware(ctx, CloseReason::DrawReject);
            return reject_fate(ZeroAbInlineReason::RecOther);
        }
    }
    {
        const RecordProfScope bine_vk_calls{ctx, RecordProf::VkCalls};
        if (ctx.build.last_pipeline != handle) {
            FlushPendingMultiDraw(ctx.build);
            cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
            ctx.build.last_pipeline = handle;
        }
        if (!skip_open_span_cpass &&
            std::memcmp(&cur_cpass, &ctx.build.last_cpass, sizeof(cur_cpass)) != 0) {
            FlushPendingMultiDraw(ctx.build);
            if (sess_pass_bda) {
                u32 pass_slot = 0;
                u64 pass_bda = 0;
                (void)V2Ready::AllocatePassParamsSlot(cur_cpass, pass_slot, pass_bda);
                ctx.build.span.pass_param_slots.push_back(SpanPassParamSlot{
                    .ring_slot = pass_slot,
                    .motion_vectors = pub->motion_vectors != 0,
                    .cpass = cur_cpass,
                });
                Shader::AbiV2::ReadyInlineCompactPush inline_push{};
                inline_push.SetPassParamsBda(pass_bda);
                cmd.pushConstants(layout, AllGraphicsStageBits,
                                  Shader::AbiV2::ReadyInlineCompactPassBdaOffset, 8u,
                                  &inline_push);
                ctx.build.last_cpass_bda = pass_bda;
            } else {
                cmd.pushConstants(layout, AllGraphicsStageBits, 0, sizeof(cur_cpass), &cur_cpass);
                ctx.build.last_emitted_draw_id = ~0u;
            }
            ctx.build.last_cpass = cur_cpass;
        }
        bool core_dyn = false;
        if (sess_dyn_diff) {
            if (!ctx.build.dyn_state.valid || ctx.build.last_dynamic_hash != dynamic_hash) {
                FlushPendingMultiDraw(ctx.build);
                EmitDynamicStateDiff(cmd, *effective, effective_scale.data(), env.caps,
                                     live_write_masks.data(), emit_empty_vi, ctx.build.dyn_state);
                core_dyn = true;
                ctx.build.last_dynamic_hash = dynamic_hash;
                if (emit_empty_vi) {
                    ctx.build.has_last_resolved_hw_vb = false;
                }
            } else {
                if (env.caps.color_write_mask &&
                    (!ctx.build.dyn_state.has_write_masks ||
                     std::memcmp(ctx.build.dyn_state.write_masks.data(), live_write_masks.data(),
                                 sizeof(ctx.build.dyn_state.write_masks)) != 0)) {
                    FlushPendingMultiDraw(ctx.build);
                    cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, live_write_masks.data());
                    ctx.build.dyn_state.write_masks = live_write_masks;
                    ctx.build.dyn_state.has_write_masks = true;
                }
                if (emit_empty_vi && env.caps.dynamic_vertex_input &&
                    ctx.build.dyn_state.vertex_input_mode !=
                        EmittedDynamicState::VertexInputMode::Empty) {
                    FlushPendingMultiDraw(ctx.build);
                    cmd.setVertexInputEXT({}, {});
                    ctx.build.dyn_state.vertex_input_mode =
                        EmittedDynamicState::VertexInputMode::Empty;
                    ctx.build.has_last_resolved_hw_vb = false;
                }
            }
        } else if (ctx.build.last_dynamic_hash != dynamic_hash) {
            FlushPendingMultiDraw(ctx.build);
            EmitDynamicState(cmd, *effective, effective_scale.data(), env.caps,
                             live_write_masks.data(), emit_empty_vi);
            core_dyn = true;
            ctx.build.last_dynamic_hash = dynamic_hash;
            ctx.build.last_write_masks = live_write_masks;
            ctx.build.has_last_write_masks = true;
            if (emit_empty_vi) {
                ctx.build.has_last_vertex_input = false;
                ctx.build.has_last_resolved_hw_vb = false;
            }
        } else {
            if (env.caps.color_write_mask &&
                (!ctx.build.has_last_write_masks ||
                 std::memcmp(ctx.build.last_write_masks.data(), live_write_masks.data(),
                             sizeof(ctx.build.last_write_masks)) != 0)) {
                FlushPendingMultiDraw(ctx.build);
                cmd.setColorWriteMaskEXT(0, Gcn::NUM_COLOR_BUFFERS, live_write_masks.data());
                ctx.build.last_write_masks = live_write_masks;
                ctx.build.has_last_write_masks = true;
            }
            if (emit_empty_vi && ctx.build.has_last_vertex_input && env.caps.dynamic_vertex_input) {
                FlushPendingMultiDraw(ctx.build);
                cmd.setVertexInputEXT({}, {});
                ctx.build.has_last_vertex_input = false;
                ctx.build.has_last_resolved_hw_vb = false;
            }
        }
        if (Toggles::GplEds3Enabled() && g_instance != nullptr && g_instance->IsGplEds3Supported()) {
            const vk::PolygonMode poly = GcnToVk::PolygonMode(effective->polygon_control.PolyMode());
            const vk::ProvokingVertexModeEXT prov =
                effective->polygon_control.provoking_vtx_last ==
                        Gcn::ProvokingVtxLast::Last
                    ? vk::ProvokingVertexModeEXT::eLastVertex
                    : vk::ProvokingVertexModeEXT::eFirstVertex;
            const bool clip = effective->clipper_control.ZclipEnable();
            const bool neg_one = (effective->clipper_control.clip_space == Gcn::ClipSpace::MinusWToW);
            const bool clamp = !effective->depth_render_override.disable_viewport_clamp &&
                               (!clip || env.caps.depth_clip_enable);
            RecorderEds3Slot* const s = LookupRecEds3Slot(ctx);
            const VkCommandBuffer raw_cmd = static_cast<VkCommandBuffer>(cmd);
            const bool full = (s == nullptr) || !s->valid || !ctx.build.any_draw ||
                              (s->span_seq != ctx.build.span_seq) || (s->raw_cmd != raw_cmd);
            const bool core_depth = core_dyn && StaticsExtEnabled();
            if (full || poly != s->poly) {
                FlushPendingMultiDraw(ctx.build);
                cmd.setPolygonModeEXT(poly);
            }
            if (full || prov != s->prov) {
                FlushPendingMultiDraw(ctx.build);
                cmd.setProvokingVertexModeEXT(prov);
            }
            if (!core_depth) {
                if (full || clip != s->clip) {
                    FlushPendingMultiDraw(ctx.build);
                    cmd.setDepthClipEnableEXT(clip);
                }
                if (full || neg_one != s->neg_one) {
                    FlushPendingMultiDraw(ctx.build);
                    cmd.setDepthClipNegativeOneToOneEXT(neg_one);
                }
                if (full || clamp != s->clamp) {
                    FlushPendingMultiDraw(ctx.build);
                    cmd.setDepthClampEnableEXT(clamp);
                }
            }
            if (s != nullptr) {
                s->span_seq = ctx.build.span_seq;
                s->raw_cmd = raw_cmd;
                s->poly = poly;
                s->prov = prov;
                s->clip = clip;
                s->neg_one = neg_one;
                s->clamp = clamp;
                s->valid = true;
            }
        }
        if (use_hw_vi && !skip_hw_vb_rebind && hw_vi.count > 0) {
            const bool need_hw_vi =
                sess_dyn_diff
                    ? (ctx.build.dyn_state.vertex_input_mode !=
                           EmittedDynamicState::VertexInputMode::Hw ||
                       ctx.build.last_vertex_input_hash != vi_hash)
                    : (!ctx.build.has_last_vertex_input ||
                       ctx.build.last_vertex_input_hash != vi_hash);
            if (need_hw_vi) {
                FlushPendingMultiDraw(ctx.build);
                cmd.setVertexInputEXT(hw_vi.count, hw_vi.bindings.data(), hw_vi.count,
                                      hw_vi.attrs.data());
                ctx.build.last_vertex_input_hash = vi_hash;
                if (sess_dyn_diff) {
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
                FlushPendingMultiDraw(ctx.build);
                cmd.bindVertexBuffers2(0, hw_vi.count, hw_vb_buffers.data(), hw_vb_offsets.data(),
                                       hw_vb_sizes.data(), nullptr);
                std::copy_n(hw_vb_buffers.data(), hw_vi.count, ctx.build.last_vb_buffers.data());
                std::copy_n(hw_vb_offsets.data(), hw_vi.count, ctx.build.last_vb_offsets.data());
                std::copy_n(hw_vb_sizes.data(), hw_vi.count, ctx.build.last_vb_sizes.data());
                ctx.build.last_vb_count = hw_vi.count;
            }
            if (vbib_fast && !draw_has_vb_barrier) {
                u16 sgpr_mask = 0;
                u8 tbl_count = 0;
                std::array<GameThreadCtx::Build::HwVbTableStamp, 4> tbls{};
                bool tbl_ok = true;
                for (const WitnessAttribute& attr : pub->fetch_attributes) {
                    if (u32(attr.sgpr_base) + 1u >= eff_vs_ud.size() || attr.sgpr_base >= 15u) {
                        tbl_ok = false;
                        break;
                    }
                    sgpr_mask |= u16(3u << u32(attr.sgpr_base));
                    const u64 tva = (u64(eff_vs_ud[attr.sgpr_base]) |
                                     (u64(eff_vs_ud[u32(attr.sgpr_base) + 1u]) << 32)) &
                                    kFetchAddressMask;
                    if (tva == 0) {
                        continue;
                    }
                    const u64 beg = tva + u64(attr.dword_offset) * 4u;
                    const u64 end = beg + 16u;
                    bool merged = false;
                    for (u8 k = 0; k < tbl_count; ++k) {
                        const u64 cur_end = tbls[k].va + tbls[k].bytes;
                        if ((tbls[k].va >> 16) == (beg >> 16) && ((end - 1u) >> 16) == (beg >> 16) &&
                            ((cur_end - 1u) >> 16) == (beg >> 16)) {
                            const u64 nb = std::min(tbls[k].va, beg);
                            const u64 ne = std::max(cur_end, end);
                            tbls[k].va = nb;
                            tbls[k].bytes = static_cast<u32>(ne - nb);
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        if (tbl_count >= tbls.size()) {
                            tbl_ok = false;
                            break;
                        }
                        tbls[tbl_count++] = {beg, 16u, 0ull};
                    }
                }
                if (tbl_ok) {
                    for (u8 k = 0; k < tbl_count; ++k) {
                        tbls[k].stamp = BbMem::ChunkEpoch::StampNow(tbls[k].va, tbls[k].bytes);
                    }
                    ctx.build.has_last_resolved_hw_vb = true;
                    ctx.build.last_resolved_hw_vb_pub = pub;
                    ctx.build.last_resolved_hw_vb_src_ver = vb_source_version;
                    ctx.build.last_resolved_hw_vb_gpu_vb_ver =
                        sess_gpu_vb_ib ? g_gpu_vb_table.Version() : 0ull;
                    ctx.build.last_resolved_hw_vb_step0 = effective->vgt_instance_step_rate_0;
                    ctx.build.last_resolved_hw_vb_step1 = effective->vgt_instance_step_rate_1;
                    ctx.build.last_resolved_hw_vb_sgpr_mask = sgpr_mask;
                    ctx.build.last_resolved_hw_vb_table_count = tbl_count;
                    ctx.build.last_resolved_hw_vb_tables = tbls;
                    ctx.build.last_resolved_hw_vb_has_mirror = draw_has_mirror_vb;
                    ctx.build.last_resolved_hw_vb_has_barrier = draw_has_vb_barrier;
                    ctx.build.last_resolved_hw_vb_mirror_ver =
                        draw_has_mirror_vb ? draw_mirror_valid_version : 0ull;
                } else {
                    ctx.build.has_last_resolved_hw_vb = false;
                }
            } else {
                ctx.build.has_last_resolved_hw_vb = false;
            }
        } else if (!use_hw_vi && !is_pulled_shader) {
            ctx.build.has_last_resolved_hw_vb = false;
        }
        if (indexed) {
            if (!sess_prep_reuse || !ctx.build.has_last_index ||
                ctx.build.last_index_buffer != index.buffer ||
                ctx.build.last_index_offset != index.offset ||
                ctx.build.last_index_type != index.type) {
                FlushPendingMultiDraw(ctx.build);
                cmd.bindIndexBuffer(index.buffer, index.offset, index.type);
                ctx.build.last_index_buffer = index.buffer;
                ctx.build.last_index_offset = index.offset;
                ctx.build.last_index_type = index.type;
                ctx.build.has_last_index = true;
            }
        }
        const u32 draw_id_offset = sess_pass_bda
                                       ? Shader::AbiV2::ReadyInlineCompactDrawIdOffset
                                       : Shader::AbiV2::ReadyCompactDrawIdOffset;
        const bool pipe_supports_md =
            !pub->multistage && pre_draw_pipeline != nullptr &&
            pre_draw_pipeline->SupportsReadyMultiDraw();
        const u32 shader_row =
            dyn_color_spec_active
                ? Shader::AbiV2::ComposeDynamicColorSpecDrawId(
                      row, packed_dyn_color_spec.draw_id_upper_bits)
                : row;
        ctx.build.multi_draw_dedup_draw_id = sess_dirty_fastpath;
        if (sess_multi_draw && !is_indirect && pipe_supports_md) {
            const u32 md_cap = MaxMultiDrawBatchSize();
            MultiDrawCoalescer::DrawParams md_draw{};
            md_draw.pipeline = handle;
            md_draw.layout = layout;
            md_draw.draw_id_offset = draw_id_offset;
            md_draw.indexed = indexed;
            md_draw.index_buffer = indexed ? index.buffer : vk::Buffer{};
            md_draw.index_offset = indexed ? index.offset : 0ull;
            md_draw.index_type = indexed ? index.type : vk::IndexType::eUint16;
            md_draw.count = count;
            md_draw.instances = instances;
            md_draw.first_index = indexed ? index.first_index : 0u;
            md_draw.first_vertex = first_vertex;
            md_draw.first_instance = first_instance;
            md_draw.row = shader_row;
            MultiDrawCoalescer::Stats md_stats{};
            ctx.build.multi_draw.AppendOrFlush(md_draw, md_cap, VkCmdMultiDrawSink{cmd},
                                               ctx.build.last_emitted_draw_id,
                                               sess_dirty_fastpath, &md_stats);
            if (md_stats.batches != 0u) {
                g_count.multidraw_batches.fetch_add(md_stats.batches, std::memory_order_relaxed);
                g_count.multidraw_draws.fetch_add(md_stats.draws, std::memory_order_relaxed);
                g_count.multidraw_saved_cmds.fetch_add(md_stats.saved_cmds,
                                                       std::memory_order_relaxed);
            }
        } else {
            FlushPendingMultiDraw(ctx.build);
            const u32 push_row =
                (is_indirect && pipe_supports_md && shader_row != Shader::AbiV2::ReadyCompactNoRow)
                    ? (shader_row | GcnV2::Spirv::ReadyMultiDrawPinnedRowBit)
                    : shader_row;
            if (!sess_dirty_fastpath || ctx.build.last_emitted_draw_id != push_row) {
                cmd.pushConstants(layout, AllGraphicsStageBits, draw_id_offset, sizeof(u32),
                                  &push_row);
                ctx.build.last_emitted_draw_id = push_row;
            }
            if (indexed) {
                if (is_indirect) {
                    if (ind_cnt_buf) {
                        cmd.drawIndexedIndirectCount(ind_args_buf, ind_args_off, ind_cnt_buf,
                                                     ind_cnt_off, indirect_spec->max_count,
                                                     indirect_spec->stride);
                    } else {
                        cmd.drawIndexedIndirect(ind_args_buf, ind_args_off,
                                                indirect_spec->max_count, indirect_spec->stride);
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
    }

    if (!reuse_direct_row) {
        ctx.build.slots.Advance();
    }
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
    if (pub->pipeline != nullptr && pub->pipeline->UsesReadyImages()) {
        span.any_ready_images = true;
        if (draw_samples_written_target) {
            span.any_written_target_image = true;
        }
        if (pub->pipeline->UsesNativeImageOps()) {
            span.any_native_image_ops = true;
        }
    }
    ++span.draws;
    if (sess_report || (sess_shadow_skip && !sess_verify)) {
        span.draw_addrs.push_back(packet_addr);
        if (sess_report) {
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
        // Only an explicit 1920x1080 viewport triggers UI-phase entry in BB_RENDER_RES sessions;
        // CLIP_DISABLE screen-space quads also match 2560x1080 fullscreen scene/post passes.
        note.native_viewport = UiComposition::NativeViewport(vp.xscale * 2, vp.yscale * 2);
        if (!sess_dirty_fp_v2 || span.upscaler_draws.empty() ||
            span.upscaler_draws.back().pipeline != note.pipeline ||
            span.upscaler_draws.back().native_viewport != note.native_viewport) {
            span.upscaler_draws.push_back(note);
        }
    }
    if (sess_verify) {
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
    bool has_hw_vb = skip_hw_vb_rebind;
    if (use_hw_vi && !skip_hw_vb_rebind && hw_vi.count > 0 && g_gpu_memory != nullptr) {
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
                    if (sess_gpu_vb_ib || sess_report) {
                        NoteSpanByteRange(span.exact_vb_ranges, va, size);
                    }
                    ctx.build.last_noted_vb_begin = va;
                    ctx.build.last_noted_vb_end = end;
                }
                if (sess_hw_vfetch_twin || sess_report) {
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
                    if (sess_gpu_vb_ib || sess_report) {
                        NoteSpanByteRange(span.exact_vb_ranges, va, size);
                    }
                    if (sess_hw_vfetch_twin || sess_report) {
                        const u64 first_block = va >> block_shift;
                        const u64 last_byte =
                            (size - 1 > ~u64{0} - va) ? ~u64{0} : (va + size - 1);
                        const u64 last_block = last_byte >> block_shift;
                        const u64 end_block = last_block == ~u64{0} ? ~u64{0} : last_block + 1;
                        if (!GameVkHotpathV3Enabled() || pub != ctx.build.last_hw_vb_pub ||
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
            }
        }
    }
    if (draw_has_mirror_vb) {
        span.has_mirror_vb = true;
        span.expected_valid_version = draw_mirror_valid_version;
        if (!skip_hw_vb_rebind) {
            static const bool safe_promote_vb = !bb_env_off("BB_DGPU_SAFE_PROMOTE");
            const bool allow_unsettled = draw_has_vb_barrier || !safe_promote_vb;
            for (u32 i = 0; i < hw_vi.count; ++i) {
                if (!hw_vb_is_mirror[i]) {
                    continue;
                }
                ctx.build.AddMirrorRef(hw_vi.vas[i], hw_vi.sizes[i], hw_vb_buffers[i],
                                       hw_vb_offsets[i], allow_unsettled);
            }
        }
        if (sess_report && draw_has_read_vb_mirror) {
            g_count.read_vb_mirror_draws.fetch_add(1, std::memory_order_relaxed);
        }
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
    if (!is_indirect && sess_seed_cache && !seed_cache_hit &&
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
    if (sess_last_token && draw_cache_slot != nullptr && draw_cache_slot->valid) {
        auto& tok = ctx.last_draw_token;
        if (direct_bindless_on && last_token_hit && tok.entry == draw_cache_slot &&
            tok.entry_generation == draw_cache_slot->entry_generation) {
            // Fast path: LastDrawToken and its SRT ChunkEpoch stamps already matched this draw;
            // skip re-running ExtractSrtMaterialInfo (WitnessMix) at the end of RecordDrawCore.
            tok.stream_serial = stream.serial;
            tok.static_regs_version = stream.static_regs_version;
        } else {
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
            tok.srt_valid = false;
            tok.srt_root_count = 0;
            if (sess_srt_cache && draw_cache_slot->ud_masks.has_external_table &&
                !draw_cache_slot->ud_masks.has_aux_stage) {
                SrtMaterialExtracted tok_srt{};
                const bool have_srt =
                    (direct_bindless_on && srt_extracted.ok)
                        ? ((tok_srt = srt_extracted), true)
                        : ExtractSrtMaterialInfo(token_fetch_w, token_vs_w, token_ps_w, nullptr,
                                                 nullptr, nullptr, 0, 0, 0, vs_ud, ps_ud, {}, {},
                                                 {}, tok_srt, direct_bindless_on);
                if (have_srt) {
                    tok.srt_valid = true;
                    tok.srt_root_count = tok_srt.root_count;
                    tok.srt_roots = tok_srt.roots;
                    tok.srt_sizes = tok_srt.sizes;
                    for (u32 k = 0; k < tok_srt.root_count; ++k) {
                        tok.srt_epochs[k] =
                            tok_srt.roots[k] != 0
                                ? BbMem::ChunkEpoch::StampNow(tok_srt.roots[k], tok_srt.sizes[k])
                                : 0ull;
                    }
                }
            }
        }
    }
    if (sess_dirty_fastpath && !is_indirect && !sess_verify && !sess_gate_filter &&
        ctx.build.open &&
        (fp_dec.same_pipeline || (draw_cache_slot != nullptr && draw_cache_slot->valid &&
                                  !draw_cache_slot->ud_masks.has_aux_stage))) {
        if (!fp_dec.same_pipeline) {
            fp.key.valid = true;
            fp.key.self_contained = self_contained;
            fp.key.instanced = stream.shadow.num_instances.NumInstances() > 1;
            fp.key.scene_mip_bias_active = env.scene_mip_bias_active;
            fp.key.motion_class = u8(motion_class);
            fp.key.stream_serial = stream.serial;
            fp.key.pass_env_seq = ctx.cached_pass_env_seq;
            fp.key.directory_generation = draw_cache_slot->directory_generation;
            fp.key.static_regs_version = stream.static_regs_version;
            fp.key.vs = vs;
            fp.key.ps = ps;
            fp.key.hs = hs;
            fp.key.ds = ds;
            fp.key.gs = gs;
            fp.key.fetch_addr = fetch_addr;
            fp.key.vs_material_mask = draw_cache_slot->ud_masks.vs_material_mask;
            fp.key.ps_material_mask = draw_cache_slot->ud_masks.ps_material_mask;
            u16 fetch_mask = draw_cache_slot->ud_masks.vs_vb_mask;
            for (const WitnessAttribute& attr : pub->fetch_attributes) {
                if (attr.sgpr_base < 15u) {
                    fetch_mask |= u16(3u << u32(attr.sgpr_base));
                }
            }
            fp.key.fetch_ud_mask = fetch_mask;
            fp.key.has_aux_stage = false;
            fp.key.has_external_table = draw_cache_slot->ud_masks.has_external_table;
            // Speculative material fast path: once (vs, ps, fetch_addr, motion_class) match,
            // RegisterDrawReadyResources validates T#/S# expected_spec_keys immediately and falls
            // back to Directory::Lookup on any spec mismatch. For sliced DCBs in motion-capable
            // passes, ClassifyMotion(*vs_witness, vs_ud, instances) is re-checked on material
            // changes so Plain/Static/Dynamic sliced draws all hit their exact pipeline variant.
            const bool effective_motion_possible = PipelineStore::MotionPossibleFromRegs(*effective);
            const ProgramWitness* const cur_vs_witness =
                (token_vs_w != nullptr && token_vs_w->valid) ? token_vs_w : FindProgramWitness(vs);
            const bool valid_sliced_motion =
                !effective_motion_possible ||
                (cur_vs_witness != nullptr && cur_vs_witness->valid &&
                 (effective_motion_class == MotionClass::Plain ||
                  effective_motion_class == MotionClass::Static ||
                  (sess_motion_dyn && effective_motion_class == MotionClass::Dynamic)));
            const bool allow_speculative_mat = self_contained || valid_sliced_motion;
            fp.key.material_independent = allow_speculative_mat;
            fp.motion_possible_in_pass = effective_motion_possible;
            if (allow_speculative_mat && hs == 0 && ds == 0 && gs == 0) {
                fp.pipe_mru.Insert(PipeMruEntry{
                    .valid = true,
                    .self_contained = self_contained,
                    .instanced = fp.key.instanced,
                    .scene_mip_bias_active = env.scene_mip_bias_active,
                    .has_external_table = fp.key.has_external_table,
                    .motion_possible_in_pass = effective_motion_possible,
                    .motion_class = u8(motion_class),
                    .effective_motion_class = u8(effective_motion_class),
                    .vs_material_mask = fp.key.vs_material_mask,
                    .ps_material_mask = fp.key.ps_material_mask,
                    .fetch_ud_mask = fp.key.fetch_ud_mask,
                    .vs = vs,
                    .ps = ps,
                    .fetch_addr = fetch_addr,
                    .stream_serial = stream.serial,
                    .pass_env_seq = (sess_dirty_fp_v2 ? ((u64(env.table_epoch) << 32) ^ u64(env.table_masks) ^    (reinterpret_cast<u64>(VkDescriptorSet(env.bindless_set)) * 0x9E3779B97F4A7C15ull) ^    (reinterpret_cast<u64>(VkDescriptorSet(env.ready_set)) * 0xBF58476D1CE4E5B9ull) ^    (u64(env.active_clip_space) << 8) ^ (env.scene_mip_bias_active ? 1ull : 0ull) ^    (env.ui_phase_active ? 2ull : 0ull) ^ (env.ui_scaled_session ? 4ull : 0ull)) : ctx.cached_pass_env_seq),
                    .directory_generation = draw_cache_slot->directory_generation,
                    .non_program_static_version = stream.non_program_static_version,
                    .pub = pub,
                    .fetch_witness = (token_fetch_w != nullptr && token_fetch_w->valid)
                                         ? token_fetch_w
                                         : FindFetchWitness(fetch_addr),
                    .vs_witness = cur_vs_witness,
                    .ps_witness = (token_ps_w != nullptr && token_ps_w->valid)
                                      ? token_ps_w
                                      : FindProgramWitness(ps),
                });
            }
            fp.entry_generation = draw_cache_slot->entry_generation;
            fp.res_epoch = draw_cache_slot->res_epoch;
            fp.pub = pub;
            fp.draw_cache_slot = draw_cache_slot;
            fp.effective_motion_class = u8(effective_motion_class);
            fp.draw_ready_req_seq = draw_ready_req_seq;
            fp.material_hash = token_mat_hash;
            fp.fetch_witness = token_fetch_w;
            fp.vs_witness = cur_vs_witness;
            fp.ps_witness = token_ps_w;
            fp.res_tags = draw_cache_slot->res_tags;
            fp.host_indices = draw_cache_slot->host_indices;
            fp.has_material_snapshot = !draw_cache_slot->res_tags.overflow;
            fp.material_from_draw_cache = true;
            fp.srt_valid = false;
            fp.srt_root_count = 0;
            if (fp.key.has_external_table && sess_last_token && ctx.last_draw_token.srt_valid &&
                ctx.last_draw_token.entry == draw_cache_slot) {
                fp.srt_valid = true;
                fp.srt_root_count = ctx.last_draw_token.srt_root_count;
                fp.srt_roots = ctx.last_draw_token.srt_roots;
                fp.srt_sizes = ctx.last_draw_token.srt_sizes;
                fp.srt_epochs = ctx.last_draw_token.srt_epochs;
            }
        } else if (pipe_mru_hit) {
            // Re-arm the 1-entry fast path to the MRU-selected pipeline so consecutive draws
            // using this shader hit EvaluateDirtyFastPath directly (including same_dynamic/vb/ud).
            fp.key.valid = true;
            fp.key.self_contained = mru_hit_entry->self_contained;
            fp.key.instanced = mru_hit_entry->instanced;
            fp.key.scene_mip_bias_active = mru_hit_entry->scene_mip_bias_active;
            fp.key.motion_class = mru_hit_entry->motion_class;
            fp.key.stream_serial = mru_hit_entry->stream_serial;
            fp.key.pass_env_seq = ctx.cached_pass_env_seq;
            fp.key.directory_generation = mru_hit_entry->directory_generation;
            fp.key.static_regs_version = stream.static_regs_version;
            fp.key.vs = mru_hit_entry->vs;
            fp.key.ps = mru_hit_entry->ps;
            fp.key.hs = 0;
            fp.key.ds = 0;
            fp.key.gs = 0;
            fp.key.fetch_addr = mru_hit_entry->fetch_addr;
            fp.key.vs_material_mask = mru_hit_entry->vs_material_mask;
            fp.key.ps_material_mask = mru_hit_entry->ps_material_mask;
            fp.key.fetch_ud_mask = mru_hit_entry->fetch_ud_mask;
            fp.key.has_aux_stage = false;
            fp.key.has_external_table = mru_hit_entry->has_external_table;
            fp.key.material_independent = true;
            fp.motion_possible_in_pass = mru_hit_entry->motion_possible_in_pass;
            fp.pub = pub;
            fp.draw_cache_slot = nullptr;
            fp.fetch_witness = mru_hit_entry->fetch_witness;
            fp.vs_witness = mru_hit_entry->vs_witness;
            fp.ps_witness = mru_hit_entry->ps_witness;
            fp.effective_motion_class = mru_hit_entry->effective_motion_class;
            fp.res_epoch = CaptureResEpoch();
            fp.res_tags = draw_res_tags;
            fp.host_indices = host_indices;
            fp.draw_ready_req_seq = draw_ready_req_seq;
            fp.has_material_snapshot = !draw_res_tags.overflow;
            fp.material_from_draw_cache = false;
            fp.material_hash = 0;
            fp.srt_valid = false;
            fp.srt_root_count = 0;
            static const bool skip_idle_srt_extract = !bb_env_off("BB_GAME_VK_SKIP_IDLE_SRT_EXTRACT");
            if (!skip_idle_srt_extract && sess_dirty_fp_v2 && sess_srt_cache &&
                fp.key.has_external_table) {
                if (fp.fetch_witness == nullptr && fetch_addr != 0) {
                    fp.fetch_witness = FindFetchWitness(fetch_addr);
                }
                if (fp.vs_witness == nullptr && vs != 0) {
                    fp.vs_witness = FindProgramWitness(vs);
                }
                if (fp.ps_witness == nullptr && ps != 0) {
                    fp.ps_witness = FindProgramWitness(ps);
                }
                const bool witnesses_valid =
                    (fetch_addr == 0 || (fp.fetch_witness != nullptr && fp.fetch_witness->valid)) &&
                    (vs == 0 || (fp.vs_witness != nullptr && fp.vs_witness->valid)) &&
                    (ps == 0 || (fp.ps_witness != nullptr && fp.ps_witness->valid));
                SrtMaterialExtracted mru_srt{};
                if (witnesses_valid &&
                    ExtractSrtMaterialInfo(fp.fetch_witness, fp.vs_witness, fp.ps_witness, nullptr,
                                           nullptr, nullptr, 0, 0, 0, vs_ud, ps_ud, {}, {}, {},
                                           mru_srt, direct_bindless_on)) {
                    fp.srt_valid = true;
                    fp.srt_root_count = mru_srt.root_count;
                    fp.srt_roots = mru_srt.roots;
                    fp.srt_sizes = mru_srt.sizes;
                    for (u32 k = 0; k < mru_srt.root_count; ++k) {
                        fp.srt_epochs[k] =
                            mru_srt.roots[k] != 0
                                ? BbMem::ChunkEpoch::StampNow(mru_srt.roots[k], mru_srt.sizes[k])
                                : 0ull;
                    }
                }
            }
        } else if (!fp_dec.same_material) {
            // Material-independent fast-path draw ran RegisterDrawReadyResources: refresh the
            // per-span material snapshot AND external SRT ChunkEpoch stamps so consecutive draws
            // with this SRT material hit same_material + same_ud directly.
            fp.res_epoch = CaptureResEpoch();
            fp.res_tags = draw_res_tags;
            fp.host_indices = host_indices;
            fp.draw_ready_req_seq = draw_ready_req_seq;
            fp.has_material_snapshot = !draw_res_tags.overflow;
            fp.material_from_draw_cache = false;
            fp.material_hash = 0;
            fp.srt_valid = false;
            fp.srt_root_count = 0;
            static const bool skip_idle_srt_extract = !bb_env_off("BB_GAME_VK_SKIP_IDLE_SRT_EXTRACT");
            if (!skip_idle_srt_extract && sess_dirty_fp_v2 && sess_srt_cache &&
                fp.key.has_external_table) {
                if (fp.fetch_witness == nullptr && fetch_addr != 0) {
                    fp.fetch_witness = FindFetchWitness(fetch_addr);
                }
                if (fp.vs_witness == nullptr && vs != 0) {
                    fp.vs_witness = FindProgramWitness(vs);
                }
                if (fp.ps_witness == nullptr && ps != 0) {
                    fp.ps_witness = FindProgramWitness(ps);
                }
                const bool witnesses_valid =
                    (fetch_addr == 0 || (fp.fetch_witness != nullptr && fp.fetch_witness->valid)) &&
                    (vs == 0 || (fp.vs_witness != nullptr && fp.vs_witness->valid)) &&
                    (ps == 0 || (fp.ps_witness != nullptr && fp.ps_witness->valid));
                SrtMaterialExtracted mat_srt{};
                if (witnesses_valid &&
                    ExtractSrtMaterialInfo(fp.fetch_witness, fp.vs_witness, fp.ps_witness, nullptr,
                                           nullptr, nullptr, 0, 0, 0, vs_ud, ps_ud, {}, {}, {},
                                           mat_srt, direct_bindless_on)) {
                    fp.srt_valid = true;
                    fp.srt_root_count = mat_srt.root_count;
                    fp.srt_roots = mat_srt.roots;
                    fp.srt_sizes = mat_srt.sizes;
                    for (u32 k = 0; k < mat_srt.root_count; ++k) {
                        fp.srt_epochs[k] =
                            mat_srt.roots[k] != 0
                                ? BbMem::ChunkEpoch::StampNow(mat_srt.roots[k], mat_srt.sizes[k])
                                : 0ull;
                    }
                }
            }
        }
        fp.key.dynamic_version = stream.dynamic_version;
        fp.scene_env_seq = cur_scene_seq;
        fp.masked_formats = formats;
        fp.effective_scale = effective_scale;
        fp.effective_scene_size = effective_scene_size;
        fp.dynamic_hash = dynamic_hash;
        fp.live_write_masks = live_write_masks;
        fp.use_pulled_twin = use_pulled_twin;
        fp.use_hw_vi = use_hw_vi;
        fp.vb_source_version = vb_source_version;
        fp.draw_has_mirror_vb = draw_has_mirror_vb;
        fp.draw_has_read_vb_mirror = draw_has_read_vb_mirror;
        fp.draw_has_vb_barrier = draw_has_vb_barrier;
        fp.draw_mirror_valid_version = draw_mirror_valid_version;
        fp.gpu_vb_table_ver = sess_gpu_vb_ib ? g_gpu_vb_table.Version() : 0ull;
        if (emitted_direct_bindless_this_draw) {
            fp.has_last_direct_row = true;
            fp.last_direct_slot = slot;
            fp.last_direct_inv_epoch = emitted_direct_inv;
            fp.last_direct_resolve_snapshot = emitted_direct_snap;
            fp.last_direct_bindless_gen = emitted_direct_bgen;
            fp.last_direct_cpu_epoch = emitted_direct_cpu;
            fp.last_direct_gpu_ver = emitted_direct_gpu;
            fp.last_direct_table_epoch = env.table_epoch;
            fp.last_direct_typed_hw = emitted_direct_typed_hw;
            fp.last_direct_nested_srt = emitted_direct_nested_srt;
        } else if (!reuse_direct_row) {
            fp.has_last_direct_row = false;
        }
    } else if (!sess_dirty_fastpath || !ctx.build.open ||
               (!fp_dec.same_pipeline &&
                (draw_cache_slot == nullptr || !draw_cache_slot->valid))) {
        fp.Reset();
    }
    stream.ClearDirty();
    ++ctx.recorded_draws;
    return true;
}

} // namespace Vulkan::GameVkDirect::Detail

extern "C" {

void bb_test_sync_seeded_dirty_pages(Gcn::Regs* seeded,
                                     const Vulkan::GameVkDirect::DcbStream* stream,
                                     bool dirty_pages_on, uint64_t base_epoch) noexcept {
    if (seeded == nullptr || stream == nullptr) {
        return;
    }
    Vulkan::GameVkDirect::Detail::SyncSeededRegsFromStream(*seeded, *stream, dirty_pages_on,
                                                           base_epoch);
}

void bb_test_invalidate_seeded_dirty_pages(Gcn::Regs* seeded) noexcept {
    if (seeded == nullptr) {
        return;
    }
    Vulkan::GameVkDirect::Detail::InvalidateSeededDirtyPages(*seeded);
}

void bb_test_note_seeded_draw_regs(Gcn::Regs* seeded, bool dirty_pages_on) noexcept {
    if (seeded == nullptr) {
        return;
    }
    Vulkan::GameVkDirect::Detail::NoteSeededDrawRegsApplied(*seeded, dirty_pages_on);
}

uint64_t bb_test_refresh_session_flags_for_ctx(Vulkan::GameVkDirect::GameThreadCtx* ctx,
                                               uint64_t frame,
                                               uint64_t inv_epoch) noexcept {
    if (ctx == nullptr) {
        return 0ull;
    }
    Vulkan::GameVkDirect::PassEnv env{};
    env.frame = frame;
    env.invalidation_epoch = inv_epoch;
    Vulkan::GameVkDirect::Detail::RefreshSessionFlags(*ctx, env);
    return ctx->session_flags;
}

} // extern "C"
