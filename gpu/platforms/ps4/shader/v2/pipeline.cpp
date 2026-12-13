// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/pipeline.h"

#include <unordered_map>
#include <mutex>
#include <list>
#include <cstring>
#include <cstdio>
#include <chrono>
#include <atomic>
#include <algorithm>

#include "platform/ps4_common.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/ps4_core_proxy.h"

namespace GcnV2 {

namespace {
std::string Trim(std::string message, size_t limit = 120) {
    if (message.size() > limit) {
        message.resize(limit);
    }
    return message;
}

u64 HashCode64(std::span<const u32> code) noexcept {
    u64 h = 0xcbf29ce484222325ull ^ u64(code.size());
    for (const u32 w : code) {
        h ^= u64(w);
        h *= 0x100000001b3ull;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31;
    return h;
}

/// Decode, CFG, IR and the plan: everything Translate needs before the draw's stage info can
/// name the module's image types. Both Translate and BuildProgramPlan run this one sequence, so
/// the plan the stage adapter resolved its T#s from is the plan the module is generated from.
bool BuildFrontEnd(std::span<const u32> code, FrontEnd& out) {
    out.code.assign(code.begin(), code.end());
    const auto bytes =
        std::span<const u8>{reinterpret_cast<const u8*>(code.data()), code.size() * sizeof(u32)};
    std::vector<Inst> insts;
    DecodeError decode_error;
    if (!DecodeProgram(bytes, insts, &decode_error)) {
        out.reason = "decode";
        out.detail = Trim(decode_error.message);
        return false;
    }
    for (const Inst& inst : insts) {
        if (std::strcmp(inst.name, "S_SWAPPC_B64") == 0) {
            out.has_fetch_shader = true;
            out.fetch_sgpr_base = inst.src[0].code;
            break;
        }
    }
    const auto flow_insts = BuildGcnFlowInsts(insts);
    std::string cfg_msg;
    if (!out.cfg.Build(flow_insts, &cfg_msg)) {
        out.reason = "cfg";
        out.detail = Trim(cfg_msg);
        return false;
    }
    out.cfg.AnalyzeExec(flow_insts);
    if (!out.cfg.ComputeDominators(&cfg_msg)) {
        out.reason = "dominators";
        out.detail = Trim(cfg_msg);
        return false;
    }
    if (!out.cfg.FindLoops(&cfg_msg)) {
        out.reason = "loops";
        out.detail = Trim(cfg_msg);
        return false;
    }
    if (!out.cfg.Structure(&cfg_msg)) {
        out.reason = "structure";
        out.detail = Trim(cfg_msg);
        return false;
    }
    const bool structured_exec = !bb_env_off("BB_V2_STRUCTURED_EXEC");
    const bool structured_exec_loop =
        structured_exec && !bb_env_off("BB_V2_STRUCTURED_EXEC_LOOP");
    if (structured_exec || structured_exec_loop) {
        static const bool lift_stats = bb_env_on("BB_V2_EXEC_LIFT_STATS") != 0;
        BineCfgExecLiftStats stats{};
        out.cfg.LiftExec(flow_insts, Ir::GcnAbiRegisterModel(), structured_exec,
                         structured_exec_loop, lift_stats ? &stats : nullptr);
        if (lift_stats) {
            enum StatIdx : size_t {
                Cand, If, IfElse, Demote, LCand, Loop, XLane, Sgpr, Wqm, ExecRd, Unbal, Shape,
                StatCount
            };
            static std::array<std::atomic<u64>, StatCount> g_stats{};
            static const bool reg = [] {
                std::atexit([] {
                    std::printf(
                        "V2 exec_lift: cand=%llu if=%llu if_else=%llu demote=%llu "
                        "loop_cand=%llu loop=%llu "
                        "rej(xlane=%llu sgpr=%llu wqm=%llu exec_rd=%llu unbal=%llu shape=%llu)\n",
                        (unsigned long long)g_stats[Cand].load(),
                        (unsigned long long)g_stats[If].load(),
                        (unsigned long long)g_stats[IfElse].load(),
                        (unsigned long long)g_stats[Demote].load(),
                        (unsigned long long)g_stats[LCand].load(),
                        (unsigned long long)g_stats[Loop].load(),
                        (unsigned long long)g_stats[XLane].load(),
                        (unsigned long long)g_stats[Sgpr].load(),
                        (unsigned long long)g_stats[Wqm].load(),
                        (unsigned long long)g_stats[ExecRd].load(),
                        (unsigned long long)g_stats[Unbal].load(),
                        (unsigned long long)g_stats[Shape].load());
                });
                return true;
            }();
            (void)reg;
            const std::array<u64, StatCount> deltas{
                stats.if_candidates, stats.if_lifted, stats.if_else_lifted,
                stats.demote_lifted, stats.loop_candidates, stats.loop_lifted,
                stats.rejected_cross_lane, stats.rejected_live_out_sgpr,
                stats.rejected_wqm_sample, stats.rejected_exec_read,
                stats.rejected_exec_unbalanced, stats.rejected_shape,
            };
            for (size_t i = 0; i < StatCount; ++i) {
                g_stats[i].fetch_add(deltas[i], std::memory_order_relaxed);
            }
        }
    }
    Ir::BuildError ir_error;
    if (!Ir::BuildIr(insts, out.cfg, out.ir, &ir_error, structured_exec || structured_exec_loop,
                     &out.cube_mem_nodes)) {
        out.reason = "ir";
        out.detail = Trim(ir_error.message);
        return false;
    }
    if ((bb_env_on("BB_V2_LOCAL_PREDICATE") != 0) ||
        (!bb_env_off("BB_V2_SSA_OPT") && !bb_env_off("BB_V2_LOCAL_PREDICATE"))) {
        out.ir.EliminateLocalBallots();
    }
    out.plan = Plan::BuildPlan(out.ir);
    out.ok = true;
    return true;
}

struct FrontEndKey {
    u64 hash = 0;
    size_t size = 0;

    bool operator==(const FrontEndKey&) const noexcept = default;
};

struct FrontEndKeyHash {
    size_t operator()(const FrontEndKey& key) const noexcept {
        return size_t(BinePs4::HashCombine(key.hash, u64(key.size)));
    }
};

struct FrontEndCache {
    static constexpr size_t MaxEntries = 4096;
    using List = std::list<std::shared_ptr<const FrontEnd>>;

    std::mutex mutex;
    List lru;
    std::unordered_multimap<FrontEndKey, List::iterator, FrontEndKeyHash> index;
    std::atomic<u64> hits{0};
    std::atomic<u64> misses{0};
};

FrontEndCache& Cache() {
    // Never destroyed on purpose: gpu/render/shader_v2.cpp registers std::atexit(PrintAtExit)
    // before the first AcquireFrontEnd, and the handler reads the stats through this mutex. A
    // function-local static would be destroyed before the handler (LIFO), which then locks a
    // dead mutex and walks a dead list.
    static FrontEndCache* cache = new FrontEndCache();
    return *cache;
}

} // namespace

bool FrontEndCacheEnabled() {
    return !bb_env_off("BB_V2_FRONTEND_CACHE");
}

std::shared_ptr<const FrontEnd> AcquireFrontEnd(std::span<const u32> code) {
    FrontEndCache& cache = Cache();
    if (!FrontEndCacheEnabled()) {
        cache.misses.fetch_add(1, std::memory_order_relaxed);
        auto fe = std::make_shared<FrontEnd>();
        BuildFrontEnd(code, *fe);
        return fe;
    }

    const FrontEndKey key{HashCode64(code), code.size()};
    {
        std::scoped_lock lock{cache.mutex};
        const auto [first, last] = cache.index.equal_range(key);
        for (auto it = first; it != last; ++it) {
            const auto& entry = *it->second;
            if (entry->code.size() == code.size() &&
                std::equal(code.begin(), code.end(), entry->code.begin())) {
                cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
                cache.hits.fetch_add(1, std::memory_order_relaxed);
                return entry;
            }
        }
    }

    cache.misses.fetch_add(1, std::memory_order_relaxed);
    auto built = std::make_shared<FrontEnd>();
    BuildFrontEnd(code, *built);
    std::shared_ptr<const FrontEnd> result = std::move(built);
    // The evicted entry is released after the lock: ~FrontEnd frees the CFG/IR/plan vectors,
    // which must not run under the cache mutex.
    std::shared_ptr<const FrontEnd> evicted;

    {
        std::scoped_lock lock{cache.mutex};
        const auto [first, last] = cache.index.equal_range(key);
        for (auto it = first; it != last; ++it) {
            const auto& entry = *it->second;
            if (entry->code.size() == code.size() &&
                std::equal(code.begin(), code.end(), entry->code.begin())) {
                cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
                return entry;
            }
        }
        if (cache.lru.size() >= FrontEndCache::MaxEntries) {
            const auto victim_it = std::prev(cache.lru.end());
            const auto& victim = *victim_it;
            const FrontEndKey victim_key{HashCode64(victim->code), victim->code.size()};
            const auto [v_first, v_last] = cache.index.equal_range(victim_key);
            for (auto it = v_first; it != v_last; ++it) {
                if (it->second == victim_it) {
                    cache.index.erase(it);
                    break;
                }
            }
            evicted = std::move(cache.lru.back());
            cache.lru.pop_back();
        }
        cache.lru.push_front(result);
        cache.index.emplace(key, cache.lru.begin());
    }
    return result;
}

FrontEndCacheStats GetFrontEndCacheStats() {
    FrontEndCache& cache = Cache();
    std::scoped_lock lock{cache.mutex};
    return FrontEndCacheStats{
        .hits = cache.hits.load(std::memory_order_relaxed),
        .misses = cache.misses.load(std::memory_order_relaxed),
        .entries = cache.lru.size(),
    };
}

void ResetFrontEndCache() {
    FrontEndCache& cache = Cache();
    std::scoped_lock lock{cache.mutex};
    cache.index.clear();
    cache.lru.clear();
    cache.hits.store(0, std::memory_order_relaxed);
    cache.misses.store(0, std::memory_order_relaxed);
}

bool BuildProgramPlan(std::span<const u32> code, Plan::Plan& plan, std::string& reason,
                      std::string& detail, Spirv::Stage stage, bool* requires_wave64) {
    const std::shared_ptr<const FrontEnd> fe = AcquireFrontEnd(code);
    if (!fe->ok) {
        if (requires_wave64 != nullptr) {
            *requires_wave64 = true;
        }
        reason = fe->reason;
        detail = fe->detail;
        return false;
    }
    if (requires_wave64 != nullptr) {
        *requires_wave64 = Plan::RequiresWave64(fe->ir, fe->plan, stage);
    }
    plan = fe->plan;
    return true;
}

Translation Translate(std::span<const u32> code, Spirv::Stage stage,
                      const TranslateOptions& options) {
    const std::shared_ptr<const FrontEnd> fe = AcquireFrontEnd(code);
    return Translate(*fe, stage, options);
}

Translation Translate(const FrontEnd& fe, Spirv::Stage stage,
                      const TranslateOptions& options) {
    Translation out;
    out.cfg = fe.cfg;
    out.ir = fe.ir;
    out.plan = fe.plan;
    if (!fe.ok) {
        out.reason = fe.reason;
        out.detail = fe.detail;
        return out;
    }
    out.requires_wave64 = Plan::RequiresWave64(out.ir, out.plan, stage);
    // The Pascal integer-interpolation fix: before the plan analyses see the program, a truncation
    // of an interpolated fragment input gets the 1 + 2^-16 scale the old backend applies on hosts
    // without barycentrics. A stage that does not need it keeps its IR unchanged (and its hash).
    if (stage == Spirv::Stage::Fragment && options.fragment != nullptr &&
        options.fragment->integer_interpolation_fix) {
        const u32 patched = out.ir.ApplyIntegerInterpolationFix();
        // The old backend's pass printed the same line for its first programs; it names the
        // program a scaled module belongs to when a run is read afterwards.
        if (patched != 0) {
            static std::atomic<u32> logged{0};
            if (logged.fetch_add(1) < 32) {
                std::printf("Shader: v2 integer interpolation fix, %u truncations in %016llx\n",
                            patched, static_cast<unsigned long long>(options.program_hash));
            }
        }
    }
    out.motion = Plan::AnalyzeMotionPlan(out.ir, out.plan);
    out.upscale = Plan::AnalyzeUpscale(out.ir, out.plan, stage, options.vertex, options.fragment);
    if (options.formats != nullptr) {
        std::string format_error;
        if (!Plan::ResolveBufferFormats(out.plan, *options.formats, &format_error)) {
            out.reason = "buffer_form";
            out.detail = Trim(format_error);
            return out;
        }
    }
    // BB_V2_BINDLESS: the set-1 arrays replace the per-slot descriptors of a fragment program
    // whose images are all plain 2D samples. The plan decides; the caller only asks for the mode.
    // The stage's specializations say which images keep their set-0 descriptor.
    out.bindless =
        options.bindless &&
        Spirv::BindlessCompatible(out.plan, stage,
                                  options.fragment != nullptr ? &options.fragment->images : nullptr,
                                  options.fragment != nullptr && options.fragment->bindless_all);
    // BB_V2_TABLE: the row replaces the push block and the V# descriptors. A mod injection owns
    // push offset 128 and is refused earlier; a compute module keeps its descriptors.
    out.table = options.table && options.injection == nullptr &&
                (stage == Spirv::Stage::Vertex || stage == Spirv::Stage::Fragment) &&
                Spirv::TableCompatible(out.plan, options.table_writable, options.table_fmt_null);
    out.table_draw_id = out.table && options.table_draw_id;
    Spirv::BindlessInfo bindless_info = Spirv::BindlessInfoFor(out.plan);
    Spirv::Error error;
    if (!Spirv::Generate(out.ir, out.cfg, out.plan, stage, out.spirv,
                         &error, options.exports, options.subgroup_size, options.compute,
                         options.geometry, options.tess, options.user_data_binding, options.vertex,
                         options.fragment, options.user_data_mask, options.user_data_vertex,
                         options.buffer_offsets, options.float_modes, options.injection,
                         out.bindless ? &bindless_info : nullptr, out.table, out.table_draw_id,
                         options.program_hash, options.ready, out.upscale.vs_role, &out.upscale,
                         options.sparse_page_shift)) {
        // If a writable V2Table module fails table guard/bounds lowering (for instance, a store
        // or atomic inside a loop header or past table row bounds), fall back to set-0
        // StorageBuffer descriptors for this program rather than refusing v2 translation.
        if (out.table && (options.table_writable || error.reason == "table_loop_store")) {
            out.table = false;
            out.table_draw_id = false;
            out.spirv.clear();
            error = {};
            if (Spirv::Generate(out.ir, out.cfg, out.plan, stage,
                                out.spirv, &error, options.exports, options.subgroup_size,
                                options.compute, options.geometry, options.tess,
                                options.user_data_binding, options.vertex, options.fragment,
                                options.user_data_mask, options.user_data_vertex,
                                options.buffer_offsets, options.float_modes, options.injection,
                                out.bindless ? &bindless_info : nullptr, false, false,
                                options.program_hash, options.ready, out.upscale.vs_role,
                                &out.upscale, options.sparse_page_shift)) {
                out.uses_flat_ud = error.uses_flat_ud;
                out.ok = true;
                return out;
            }
        }
        out.reason = error.reason.empty() ? "unknown" : error.reason;
        out.detail = Trim(error.detail);
        return out;
    }
    out.uses_flat_ud = error.uses_flat_ud;
    out.ok = true;
    return out;
}

namespace {

int Ps4FrontendGetRegisterModel(uint32_t wave_size, BineShaderRegisterModel* out_model) {
    if (out_model == nullptr) {
        return 0;
    }
    *out_model = Ir::GcnAbiRegisterModel();
    out_model->native_wave_size = wave_size != 0u ? wave_size : 64u;
    return 1;
}

int Ps4FrontendDescribeStage(const void* code_bytes, uint64_t code_size, uint32_t stage_hint,
                             BineShaderStageDesc* out_desc) {
    if (out_desc == nullptr) {
        return 0;
    }
    bine_shader_stage_desc_init(out_desc);
    out_desc->stage = stage_hint;
    out_desc->wave_size = 64u;
    if (code_bytes != nullptr && code_size >= sizeof(u32)) {
        const auto words = std::span<const u32>{static_cast<const u32*>(code_bytes),
                                                size_t(code_size / sizeof(u32))};
        out_desc->program_hash = HashCode64(words);
    }
    out_desc->register_model = Ir::GcnAbiRegisterModel();
    return 1;
}

int Ps4FrontendTranslateToIr(const void* code_bytes, uint64_t code_size, uint32_t /*stage_hint*/,
                             void* core_ir_builder, BineShaderResourceDesc* out_resources,
                             uint32_t max_resources, uint32_t* out_resource_count) {
    if (out_resource_count != nullptr) {
        *out_resource_count = 0;
    }
    if (code_bytes == nullptr || code_size == 0 || core_ir_builder == nullptr) {
        return 0;
    }
    auto* ctx = static_cast<BineShaderFrontendBuildContext*>(core_ir_builder);
    if (ctx->cfg == nullptr || ctx->ir == nullptr) {
        return 0;
    }
    const auto bytes =
        std::span<const u8>{static_cast<const u8*>(code_bytes), size_t(code_size)};
    std::vector<Inst> insts;
    DecodeError decode_error;
    if (!DecodeProgram(bytes, insts, &decode_error)) {
        return 0;
    }
    const auto flow_insts = BuildGcnFlowInsts(insts);
    auto cfg = Ps4Abi::CfgState::NonOwning(ctx->cfg);
    std::string cfg_msg;
    if (!cfg.Build(flow_insts, &cfg_msg)) {
        return 0;
    }
    cfg.AnalyzeExec(flow_insts);
    if (!cfg.ComputeDominators(&cfg_msg) || !cfg.FindLoops(&cfg_msg) ||
        !cfg.Structure(&cfg_msg)) {
        return 0;
    }
    const bool s_exec = bb_env_on("BB_V2_STRUCTURED_EXEC") != 0;
    const bool s_exec_loop = bb_env_on("BB_V2_STRUCTURED_EXEC_LOOP") != 0;
    if (s_exec || s_exec_loop) {
        cfg.LiftExec(flow_insts, Ir::GcnAbiRegisterModel(), s_exec, s_exec_loop, nullptr);
    }
    auto ir = Ps4Abi::IrProgram::NonOwning(ctx->ir);
    Ir::BuildError ir_error;
    if (!Ir::BuildIr(insts, cfg, ir, &ir_error, s_exec || s_exec_loop)) {
        return 0;
    }
    if ((bb_env_on("BB_V2_LOCAL_PREDICATE") != 0) ||
        (!bb_env_off("BB_V2_SSA_OPT") && !bb_env_off("BB_V2_LOCAL_PREDICATE"))) {
        ir.EliminateLocalBallots();
    }
    const Plan::Plan plan = Plan::BuildPlan(ir);
    if (out_resources != nullptr && out_resource_count != nullptr) {
        const u32 count =
            static_cast<u32>(std::min<size_t>(plan.resources.size(), max_resources));
        for (u32 i = 0; i < count; ++i) {
            const Plan::Resource& r = plan.resources[i];
            bine_shader_resource_desc_init(&out_resources[i]);
            out_resources[i].slot = i;
            switch (r.kind) {
            case Plan::ResourceKind::Constant:
                out_resources[i].kind = BINE_SHADER_RESOURCE_CONSTANT_BUF;
                break;
            case Plan::ResourceKind::Buffer:
                out_resources[i].kind =
                    (r.usage & (Plan::UsageFormatted | Plan::UsageTyped)) != 0
                        ? BINE_SHADER_RESOURCE_TEXEL_BUF
                        : BINE_SHADER_RESOURCE_STORAGE_BUF;
                break;
            case Plan::ResourceKind::Image:
                out_resources[i].kind = (r.usage & Plan::UsageStore) != 0
                                            ? BINE_SHADER_RESOURCE_STORAGE_IMAGE
                                            : BINE_SHADER_RESOURCE_SAMPLED_IMAGE;
                break;
            case Plan::ResourceKind::Sampler:
                out_resources[i].kind = BINE_SHADER_RESOURCE_SAMPLER;
                break;
            case Plan::ResourceKind::Shared:
                out_resources[i].kind = BINE_SHADER_RESOURCE_SHARED;
                break;
            case Plan::ResourceKind::Gds:
                out_resources[i].kind = BINE_SHADER_RESOURCE_GDS;
                break;
            }
            out_resources[i].usage_mask = r.usage;
        }
        *out_resource_count = count;
    }
    return 1;
}

const BineShaderFrontendVtable kPs4FrontendVtable{
    static_cast<uint32_t>(sizeof(BineShaderFrontendVtable)),
    BINE_SHADER_FRONTEND_ABI_VERSION,
    "ps4-gcn-v2",
    &Ps4FrontendGetRegisterModel,
    &Ps4FrontendDescribeStage,
    &Ps4FrontendTranslateToIr,
    nullptr,
    nullptr,
};

} // namespace

} // namespace GcnV2

extern "C" const BineShaderFrontendVtable* BineShaderFrontendGetVtable(void) {
    return &GcnV2::kPs4FrontendVtable;
}
