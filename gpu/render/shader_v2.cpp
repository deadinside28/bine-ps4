// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_v2.h"
#include "render/v2_ready.h"

#include <vector>
#include <unordered_map>
#include <map>
#include <set>
#include <array>
#include <tuple>
#include <utility>
#include <string_view>
#include <memory>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cctype>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <chrono>

#include "gcn/formats.h"
#include "gcn/regs_raster.h"
#include "common/hash.h"
#include "platforms/ps4/render/stage_state_hash.h"
#include "render/bindless.h"
#include "render/game_vk_directory.h"
#include "render/v2_frontend_cache.h"
#include "render/v2_vsharp_bind.h"
#include "shader/v2/inject.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "shim/bbport_toggles.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"
#include "shader/v2/ir/dump.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/slice.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/validate.h"
#include "render/v2_bind_tables.h"
#include "render/v2_table.h"
#include "render/v2_ready_gate.h"

namespace Vulkan::ShaderV2 {

namespace {

constexpr u32 PrintEvery = 1000;

struct HashList {
    bool all = false;
    bool none = false; ///< an explicit "none": the list is empty by request
    std::vector<u64> hashes;
};

HashList ParseHashList(const char* name) {
    HashList list;
    const char* text = bb_env(name);
    if (text == nullptr) {
        return list;
    }
    const std::string_view input{text};
    std::string token;
    const auto flush = [&] {
        if (token.empty()) {
            return;
        }
        std::string norm;
        norm.resize(token.size());
        for (size_t idx = 0; idx < token.size(); ++idx) {
            const unsigned char ch = static_cast<unsigned char>(token[idx]);
            norm[idx] = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A'))
                                                 : static_cast<char>(ch);
        }
        if (norm == "all") {
            list.all = true;
        } else if (norm == "none") {
            list.none = true;
        } else {
            const char* digits = norm.c_str();
            if (norm.size() >= 2 && digits[0] == '0' && digits[1] == 'x') {
                digits += 2;
            }
            char* stop_ptr = nullptr;
            const u64 parsed = std::strtoull(digits, &stop_ptr, 16);
            if (stop_ptr != digits && *stop_ptr == '\0') {
                list.hashes.push_back(parsed);
            }
        }
        token.clear();
    };
    for (const char c : input) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            token.push_back(c);
        } else {
            flush();
        }
    }
    flush();
    return list;
}

const HashList& AllowedHashes() {
    static const HashList list = [] {
        HashList parsed = ParseHashList("BB_SHADER_V2_ALLOW");
        // BB_SHADER_V2=on with no list: every program, which is what a release path needs. The
        // old default (unset = an empty list = nothing) made every draw take the selection's
        // refusal path and cost ~24 % FPS; an explicitly empty value still selects it for the
        // A/B of that path.
        if (bb_env("BB_SHADER_V2_ALLOW") == nullptr) {
            parsed.all = true;
        }
        return parsed;
    }();
    return list;
}

/// Programs whose v2 modules are built-in denied. Currently empty: an explicit
/// BB_SHADER_V2_DENY list still lets individual programs be held back for bisection.
constexpr std::array<u64, 0> BuiltinDenyHashes = {};

const HashList& DeniedHashes() {
    static const HashList list = [] {
        HashList parsed = ParseHashList("BB_SHADER_V2_DENY");
        if (parsed.none) {
            return HashList{};
        }
        if (bb_env("BB_SHADER_V2_DENY") != nullptr) {
            // An explicit list replaces the built-in one: retesting a single program must not
            // keep the other built-in hashes denied.
            return parsed;
        }
        HashList builtin;
        builtin.hashes.assign(BuiltinDenyHashes.begin(), BuiltinDenyHashes.end());
        return builtin;
    }();
    return list;
}

bool Denied(u64 pgm_hash) {
    const HashList& list = DeniedHashes();
    return std::ranges::find(list.hashes, pgm_hash) != list.hashes.end();
}

struct Stats {
    std::atomic<u64> considered{0};
    std::atomic<u64> generated{0};
    std::atomic<u64> refused{0};
    std::atomic<u64> pairs_used{0};
    std::atomic<u64> pairs_refused{0};
    std::mutex mutex;
    std::map<std::string, u64> refused_reasons;
    std::map<std::string, u64> pair_reasons;
    std::set<u64> noted_generated;
    u64 last_print = 0;
    // Per-pair refusal accounting: a refused draw's program pair is the unit the next slice is
    // chosen from, and the aggregate reason counters alone do not say which pair carries them.
    struct PairDraws {
        u64 vs_hash = 0;
        u64 ps_hash = 0;
        u64 draws = 0;
        std::map<std::string, u64> reasons;
    };
    std::map<std::pair<u64, u64>, PairDraws> pair_draws;
    /// Draws the translator never takes by design (see ByDesignFallback): reported apart from
    /// the refused pairs, which are the translator's work list.
    std::map<std::string, u64> fallback_reasons;
    std::atomic<u64> draws_fallback{0};
    std::map<u64, std::string> module_refusals;
    std::atomic<u64> draws_bound{0};
    std::atomic<u64> draws_refused{0};
    std::atomic<u32> rate_calls{0}; ///< the cheap print gate: one clock read in 64 calls
    std::chrono::steady_clock::time_point rate_time = std::chrono::steady_clock::now();
    u64 rate_bound = 0; ///< the counters as of the last periodic print (deltas are comparable)
    u64 rate_refused = 0;
    std::atomic<u64> w32_modules{0};
    std::atomic<u64> w64_modules{0};
    std::atomic<u64> w32_pipelines{0};
    std::atomic<u64> w64_pipelines{0};
};

Stats& State() {
    static Stats stats;
    return stats;
}

/// A draw that stays on the old pipeline because v2 replaces only the plain vertex and fragment
/// stages (tessellation, geometry and export-shader configurations): not a refused pair.
bool ByDesignFallback(std::string_view reason) {
    return reason.starts_with("stage_mode_");
}

void CountRefusal(std::string_view reason) {
    Stats& s = State();
    s.refused.fetch_add(1, std::memory_order_relaxed);
    std::scoped_lock lock{s.mutex};
    ++s.refused_reasons[std::string(reason)];
}

void PrintFrontEndCacheSummary(const char* when) {
    const GcnV2::FrontEndCacheStats fe = GcnV2::GetFrontEndCacheStats();
    std::printf("V2 frontend cache (%s): enabled=%d hits=%llu misses=%llu entries=%zu\n",
                when != nullptr ? when : "exit", GcnV2::FrontEndCacheEnabled() ? 1 : 0,
                static_cast<unsigned long long>(fe.hits),
                static_cast<unsigned long long>(fe.misses), fe.entries);
}

void PrintLocked(const char* when) {
    Stats& s = State();
    const u64 considered = s.considered.load(std::memory_order_relaxed);
    const u64 generated = s.generated.load(std::memory_order_relaxed);
    const u64 refused = s.refused.load(std::memory_order_relaxed);
    std::printf("V2 on (%s): %llu programs, %llu generated, %llu refused; pairs v2 %llu, "
                "pairs refused %llu\n",
                when, static_cast<unsigned long long>(considered),
                static_cast<unsigned long long>(generated),
                static_cast<unsigned long long>(refused),
                static_cast<unsigned long long>(s.pairs_used.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(s.pairs_refused.load(std::memory_order_relaxed)));
    if (!s.refused_reasons.empty()) {
        std::printf("V2 on refusals:");
        for (const auto& [reason, count] : s.refused_reasons) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(count));
        }
        std::printf("\n");
    }
    if (!s.pair_reasons.empty()) {
        std::printf("V2 on pair refusals:");
        for (const auto& [reason, count] : s.pair_reasons) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(count));
        }
        std::printf("\n");
    }
    PrintFrontEndCacheSummary(when);
    PrintAutoWave32Summary(when);
}

const char* DominantReason(const Stats::PairDraws& row) {
    const auto it = std::ranges::max_element(
        row.reasons, {}, [](const auto& entry) { return entry.second; });
    return it == row.reasons.end() ? "?" : it->first.c_str();
}

/// The top refused pairs, by draws: the exit summary is the only complete one (a stopped run
/// prints the same rows every 10 s from MaybePrintRates).
void PrintPairDrawsLocked() {
    Stats& s = State();
    if (!s.fallback_reasons.empty()) {
        std::printf("V2 old path by design (not refused): %llu draws;",
                    static_cast<unsigned long long>(s.draws_fallback.load(std::memory_order_relaxed)));
        for (const auto& [reason, draws] : s.fallback_reasons) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(draws));
        }
        std::printf("\n");
    }
    if (s.pair_draws.empty()) {
        return;
    }
    std::vector<const Stats::PairDraws*> top;
    top.reserve(s.pair_draws.size());
    for (const auto& [key, row] : s.pair_draws) {
        (void)key;
        top.push_back(&row);
    }
    std::ranges::sort(top, std::greater{}, [](const Stats::PairDraws* row) { return row->draws; });
    std::printf("V2 refused pairs:");
    for (size_t i = 0; i < std::min<size_t>(12, top.size()); ++i) {
        const auto& row = *top[i];
        std::printf(" vs %016llx ps %016llx %s %llu;",
                    static_cast<unsigned long long>(row.vs_hash),
                    static_cast<unsigned long long>(row.ps_hash), DominantReason(row),
                    static_cast<unsigned long long>(row.draws));
    }
    std::printf("\n");
    // The same draws grouped by reason: the slice is picked by the reason, the pair says which
    // program it comes from.
    std::map<std::string, u64> reasons;
    for (const auto& [key, row] : s.pair_draws) {
        (void)key;
        for (const auto& [reason, draws] : row.reasons) {
            reasons[reason] += draws;
        }
    }
    std::vector<std::pair<std::string, u64>> by_reason(reasons.begin(), reasons.end());
    std::ranges::sort(by_reason, std::greater{}, &std::pair<std::string, u64>::second);
    std::printf("V2 refused reasons:");
    for (size_t i = 0; i < std::min<size_t>(8, by_reason.size()); ++i) {
        std::printf(" %s %llu;", by_reason[i].first.c_str(),
                    static_cast<unsigned long long>(by_reason[i].second));
    }
    std::printf("\n");
}

/// The draw-rate and top-refused-pair snapshot. Called from the per-draw selection, so the
/// clock read and the lock happen once in 64 calls: they would otherwise show up in the very
/// cost this experiment measures. (The coarse second counter is not the gate: the texture
/// collector stops ticking during a level load and the summary would be missing exactly there.)
void MaybePrintRates() {
    Stats& s = State();
    if ((s.rate_calls.fetch_add(1, std::memory_order_relaxed) & 63u) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{s.mutex};
    if (now - s.rate_time < std::chrono::seconds(10)) {
        return;
    }
    s.rate_time = now;
    const u64 bound = s.draws_bound.load(std::memory_order_relaxed);
    const u64 refused = s.draws_refused.load(std::memory_order_relaxed);
    std::printf("V2 gated draws (10 s): bound %llu, refused %llu of %llu gated (cumulative "
                "%llu, %llu), frame %u\n",
                static_cast<unsigned long long>(bound - s.rate_bound),
                static_cast<unsigned long long>(refused - s.rate_refused),
                static_cast<unsigned long long>((bound - s.rate_bound) + (refused - s.rate_refused)),
                static_cast<unsigned long long>(bound), static_cast<unsigned long long>(refused),
                BbStats::frame_number.load(std::memory_order_relaxed));
    s.rate_bound = bound;
    s.rate_refused = refused;
    PrintPairDrawsLocked();
    PrintFrontEndCacheSummary("10 s");
    PrintAutoWave32Summary("10 s");
}

void PrintAtExit() {
    std::scoped_lock lock{State().mutex};
    PrintLocked("exit");
    PrintPairDrawsLocked();
}

void Bootstrap() {
    static const bool registered = [] {
        // The exit handler prints the refusal maps; the stats object must be constructed first,
        // so its destructor (registered after PrintAtExit) runs last. Otherwise a noted refusal
        // makes the handler walk freed map nodes.
        State();
        std::atexit(PrintAtExit);
        // Proves from the log that BB_SHADER_V2 reached this process, and which programs the
        // translator may take (the exit summary is lost when a test run is killed).
        const HashList& allow = AllowedHashes();
        const HashList& deny = DeniedHashes();
        std::printf("V2 on: allowlist %s (%zu hashes), denylist %zu hashes\n",
                    allow.all ? "all" : "list", allow.hashes.size(), deny.hashes.size());
        return true;
    }();
    (void)registered;
}

std::array<u32, 4> DefaultFallbackSamplerWords() noexcept {
    ::Gcn::Sampler sharp{};
    sharp.clamp_x = ::Gcn::ClampMode::ClampLastTexel;
    sharp.clamp_y = ::Gcn::ClampMode::ClampLastTexel;
    sharp.clamp_z = ::Gcn::ClampMode::ClampLastTexel;
    sharp.depth_compare_func = ::Gcn::DepthCompare::LessEqual;
    sharp.max_lod = 0xFFFu;
    sharp.xy_mag_filter = ::Gcn::Filter::Bilinear;
    sharp.xy_min_filter = ::Gcn::Filter::Bilinear;
    sharp.mip_filter = ::Gcn::MipFilter::Linear;
    std::array<u32, 4> words{};
    std::memcpy(words.data(), &sharp, sizeof(words));
    return words;
}

bool HasDynamicBufferWriteInIr(const GcnV2::Ps4Abi::IrProgram* ir,
                               const GcnV2::Plan::Plan& plan) noexcept {
    if (ir == nullptr) {
        return false;
    }
    const u32 bcount = ir->BlockCount();
    const u32 mcount = ir->MemCount();
    for (u32 bi = 0; bi < bcount; ++bi) {
        const u32 icount = ir->Block(bi).inst_count;
        for (u32 ii = 0; ii < icount; ++ii) {
            const auto inst = ir->Inst(bi, ii);
            if (inst.imm >= mcount) {
                continue;
            }
            const auto mem = ir->Mem(inst.imm);
            if (mem.kind != GcnV2::Ps4Abi::MemKind::BufferStore &&
                mem.kind != GcnV2::Ps4Abi::MemKind::BufferAtomic) {
                continue;
            }
            const u32 slot =
                inst.imm < plan.node_slots.size() ? plan.node_slots[inst.imm] : GcnV2::Plan::NoSlot;
            if (slot == GcnV2::Plan::NoSlot) {
                return true;
            }
        }
    }
    return false;
}

bool BindablePlan(const GcnV2::Plan::Plan& plan, bool needs_buffer_offsets,
                  GcnV2::Spirv::Stage stage, bool writable_on, std::string& reason,
                  const GcnV2::Ps4Abi::IrProgram* ir = nullptr,
                  bool allow_dynamic_bda = false,
                  bool allow_dynamic_sampler = false) {
    // The draw-time binder rebuilds a sharp from the flattened user data and binds a Vulkan
    // sampled image, sampler or storage buffer (a read V#: the module addresses it from the
    // sharp's base address). A written V# needs the old path's write tracking, a formatted V#
    // its draw-time format, a constant table a guest range, shared/GDS memory a backing buffer:
    // those stay on the old path until each has its own binder.
    if (!plan.dynamic.empty()) {
        const bool no_dyn_write = !HasDynamicBufferWriteInIr(ir, plan);
        const bool dynamic_ok =
            no_dyn_write &&
            std::all_of(plan.dynamic.begin(), plan.dynamic.end(), [&](const auto& dyn) {
                if (dyn.kind == GcnV2::Plan::ResourceKind::Constant ||
                    dyn.kind == GcnV2::Plan::ResourceKind::Buffer) {
                    return allow_dynamic_bda;
                }
                if (dyn.kind == GcnV2::Plan::ResourceKind::Sampler) {
                    return allow_dynamic_sampler;
                }
                return false;
            });
        if (!dynamic_ok) {
            reason = "plan_dynamic";
            return false;
        }
    }
    // The tessellation stages' LDS accesses are the patch the emitter maps onto the stage
    // interface (LS stores become outputs, HS/DS reads the arrayed patch), not Workgroup
    // memory: nothing is bound for them. Without this every LsHs pipeline was refused.
    const bool tess_lds = stage == GcnV2::Spirv::Stage::Local ||
                          stage == GcnV2::Spirv::Stage::Hull ||
                          stage == GcnV2::Spirv::Stage::Domain;
    if ((plan.shared_uses != 0 && !tess_lds) || plan.gds_uses != 0) {
        reason = "plan_shared";
        return false;
    }
    // Table descriptors bind like the other ones: the binder reads the same guest words the old
    // SRT walker copied into the flattened user data (v2_bind_image.cpp).
    // On by default: the heavy-scene frame is clean with the read V# binder, which follows the
    // old path's ring/ObtainBuffer choice; BB_SHADER_V2_BUFFER=0 keeps buffers on the old path.
    static const bool buffer_binder = !bb_env_off("BB_SHADER_V2_BUFFER");
    // The image-modifier binder and the table binder were verified apart. The combined case was
    // once refused on no evidence but a divergence that Wave 6's material table span has since
    // cut: the modifiers now lower (BB_V2_IMAGE_MODS) and the default takes the combination;
    // BB_V2_REFUSE_TABLE_IMAGE_MODS=1 restores the refusal for an A/B or a rollback.
    bool uses_table_word = false;
    bool has_image_mods = false;
    u32 num_buffers = 0;
    for (const auto& resource : plan.resources) {
        using ResourceKind = GcnV2::Plan::ResourceKind;
        const bool lowered_stage_io =
            resource.kind == ResourceKind::Buffer &&
            (VsharpBind::IsElidedHullFactorResource(resource, stage) ||
             (ir != nullptr &&
              GcnV2::Spirv::IsLoweredStageBufferResource(*ir, plan, stage, resource.slot)));
        if (!lowered_stage_io && allow_dynamic_bda &&
            GcnV2::Spirv::IsDynamicReadOnlyGraphicsPlanResource(resource)) {
            continue;
        }
        if (resource.kind == ResourceKind::Sampler && allow_dynamic_sampler &&
            GcnV2::Spirv::IsDynamicSamplerPlanResource(resource)) {
            if ((resource.sampler_edits & GcnV2::Plan::SamplerEditAnisoOffAtLod0) != 0) {
                const u32 img_slot =
                    (resource.dfmt != 0u && resource.dfmt != 0xFFFFu) ? u32(resource.dfmt - 1u)
                                                                      : GcnV2::Plan::NoSlot;
                if (img_slot >= plan.resources.size() ||
                    plan.resources[img_slot].kind != ResourceKind::Image ||
                    plan.resources[img_slot].dwords < 4 ||
                    plan.resources[img_slot].source_count < 4) {
                    reason = "plan_sampler_tlod";
                    return false;
                }
            }
            continue;
        }
        if (resource.kind == ResourceKind::Buffer) {
            // A lowered stage-I/O buffer emits no descriptor, but the emitter's dense
            // buffer_ordinal still counts it, so the cap must count it too.
            ++num_buffers;
        }
        if (lowered_stage_io) {
            continue;
        }
        if (resource.kind == ResourceKind::Constant) {
            // S_LOAD through a pointer in the user data (a constant table): the binder turns
            // the pointer into a guest buffer and the module reads at the SMRD offset. Only a
            // plain user-data pointer is supported; an immediate address has no guest range.
            if (resource.ref != GcnV2::Plan::RefKind::UserData || resource.source_count != 1 ||
                resource.sources[0].kind != GcnV2::Plan::RefKind::UserData) {
                reason = "plan_constant_ref";
                return false;
            }
            continue;
        }
        if (resource.kind == ResourceKind::Shared && tess_lds) {
            continue; // the patch interface, nothing to bind (see above)
        }
        if (resource.kind != ResourceKind::Image && resource.kind != ResourceKind::Sampler &&
            !(resource.kind == ResourceKind::Buffer && buffer_binder)) {
            reason = "plan_buffer";
            return false;
        }
        if (resource.dwords != (resource.kind == ResourceKind::Image ? 8u : 4u)) {
            reason = "plan_dwords";
            return false;
        }
        for (u32 i = 0; i < resource.dwords; ++i) {
            const auto& source = resource.sources[i];
            if (source.kind == GcnV2::Plan::RefKind::Dynamic) {
                reason = "plan_ref";
                return false;
            }
            if (source.kind != GcnV2::Plan::RefKind::UserData &&
                source.kind != GcnV2::Plan::RefKind::Immediate) {
                reason = "plan_ref";
                return false;
            }
            if (source.modified != 0) {
                // The tracer recognizes the game's S# dword 0 rewrites as pure sampler edits
                // (SamplerEdit*), and the binder replays them on the raw S#. Any other and/or
                // rewrite of a descriptor dword has no binder rule.
                if (resource.kind == ResourceKind::Sampler &&
                    source.modified == source.benign_ops) {
                    continue;
                }
                reason = "plan_modified";
                return false;
            }
            uses_table_word |= source.table;
            if (source.table && source.kind != GcnV2::Plan::RefKind::UserData) {
                // A table dword is read through the pointer in the user data; an immediate
                // table address has no guest range the binder can follow.
                reason = "plan_table";
                return false;
            }
        }
        if (resource.kind == ResourceKind::Image &&
            (resource.usage & (GcnV2::Plan::UsageStore | GcnV2::Plan::UsageAtomic)) != 0) {
            reason = "plan_storage_image";
            return false;
        }
        has_image_mods |= resource.kind == ResourceKind::Image && resource.image_mods != 0;
        // A hull program's tess-factor V# is store-only and unformatted, and the emitter turns
        // those stores into the tessellation level outputs (it refuses any other hull buffer
        // store), so nothing is written to guest memory.
        const bool hull_factors = VsharpBind::IsElidedHullFactorResource(resource, stage);
        if (resource.kind == ResourceKind::Buffer && !hull_factors && !writable_on &&
            (resource.usage & (GcnV2::Plan::UsageStore | GcnV2::Plan::UsageAtomic |
                               GcnV2::Plan::UsageWrite)) != 0) {
            // A V# the shader writes needs the old path's write tracking and barrier bookkeeping;
            // the v2 binder only reads guest ranges yet.
            reason = "plan_buffer_store";
            return false;
        }
        if (resource.kind == ResourceKind::Sampler &&
            (resource.sampler_edits & GcnV2::Plan::SamplerEditAnisoOffAtLod0) != 0) {
            const u32 img_slot =
                (resource.dfmt != 0u && resource.dfmt != 0xFFFFu) ? u32(resource.dfmt - 1u)
                                                                  : GcnV2::Plan::NoSlot;
            if (img_slot >= plan.resources.size() ||
                plan.resources[img_slot].kind != ResourceKind::Image ||
                plan.resources[img_slot].dwords < 4 ||
                plan.resources[img_slot].source_count < 4) {
                reason = "plan_sampler_tlod";
                return false;
            }
        }
        // The sampling modifiers (LOD, bias, derivatives, offsets, compare, LZ, LOD clamp)
        // select the value the module computes, not the descriptor; the one binding variant they
        // need is the gather-LZ sampler clone (render/v2_bind_image.cpp). Coarse derivatives and
        // the LOD clamp lower only with BB_V2_IMAGE_MODS (default on); with =0 the translator
        // refuses them before the plan.
    }
    static const bool refuse_table_image_mods = bb_env_on("BB_V2_REFUSE_TABLE_IMAGE_MODS");
    if (refuse_table_image_mods && uses_table_word && has_image_mods) {
        reason = "plan_table_image_mods";
        return false;
    }
    if (needs_buffer_offsets && num_buffers > Shader::NUM_BUFFERS) {
        // The binder reports the bytes below the storage alignment in
        // Shader::PushData::buf_offsets, one byte per buffer of the stage (the dense ordinal,
        // not the plan slot: images and samplers advance a slot too). A host whose storage
        // alignment is 4 bytes needs no offsets at all, so its plans are not capped here.
        reason = "plan_buffer_offset";
        return false;
    }
    reason.clear();
    return true;
}

u32 FlatIndex(const GcnV2::Plan::DwordSource& source) {
    // The tracer's root/offset address the flattened user data the same way the old path's
    // SharpFetch does: root is the SGPR of dword 0, offset is the byte distance to it.
    return source.root + source.offset / 4;
}

} // namespace

DescriptorBinding MakeDescriptor(const GcnV2::Plan::Resource& resource, u32 stage_slot,
                                 u32 buffer_ordinal) {
    using ResourceKind = GcnV2::Plan::ResourceKind;
    DescriptorBinding descriptor{};
    descriptor.binding = Shader::AbiV2::ResourceBindingForSlot(stage_slot, resource.slot);
    descriptor.offset_index = Shader::AbiV2::BufferOffsetIndex(stage_slot, buffer_ordinal);
    descriptor.dwords = u8(resource.dwords);
    descriptor.usage = u16(resource.usage);
    descriptor.sampler_edits = resource.sampler_edits;
    if (resource.kind == ResourceKind::Constant) {
        // S_LOAD through a table pointer in the user data: the module reads the guest range at
        // the SMRD offsets, so the binder needs the pointer's flat index and the extent the
        // traced accesses cover (offset of the first dword, then the loaded words).
        descriptor.kind = DescriptorKind::Constants;
        descriptor.source[0] = resource.root;
        descriptor.immediate[0] = resource.offset;
        return descriptor;
    }
    descriptor.kind = resource.kind == ResourceKind::Buffer ? DescriptorKind::StorageBuffer
                      : resource.kind == ResourceKind::Image ? DescriptorKind::SampledImage
                                                             : DescriptorKind::Sampler;
    for (u32 i = 0; i < resource.dwords && i < 8; ++i) {
        const auto& source = resource.sources[i];
        if (source.table) {
            // A V#/T#/S# in a constant table: source.root is the user-data SGPR holding the
            // 64-bit table pointer, source.offset the byte offset of this dword in it. The
            // binder reads the word from guest memory (the old SRT walker's read).
            descriptor.source[i] = source.root;
            descriptor.table_offset[i] = source.offset;
            descriptor.table_mask |= u8(1u << i);
            if (source.nested_table) {
                descriptor.ptr_offset[i] = source.ptr_offset;
                descriptor.nested_mask |= u8(1u << i);
            }
        } else if (source.kind == GcnV2::Plan::RefKind::UserData) {
            descriptor.source[i] = FlatIndex(source);
        } else {
            descriptor.source[i] = DescriptorBinding::FlatNone;
            descriptor.immediate[i] = u32(source.value);
        }
    }
    return descriptor;
}

u32 UserDataBinding(u32 sw_stage) {
    switch (Shader::SwStage(sw_stage)) {
    case Shader::SwStage::Vertex:
        return UserDataBindingVertex;
    case Shader::SwStage::TessellationControl:
        return UserDataBindingTessellationControl;
    case Shader::SwStage::TessellationEval:
        return UserDataBindingTessellationEval;
    case Shader::SwStage::Geometry:
        return UserDataBindingGeometry;
    default:
        return UserDataBindingFragment;
    }
}

u32 StageSlot(u32 sw_stage) {
    switch (Shader::SwStage(sw_stage)) {
    case Shader::SwStage::Vertex:
        return Shader::AbiV2::StageSlotVertex;
    case Shader::SwStage::TessellationControl:
        return Shader::AbiV2::StageSlotTessellationControl;
    case Shader::SwStage::TessellationEval:
        return Shader::AbiV2::StageSlotTessellationEval;
    case Shader::SwStage::Geometry:
        return Shader::AbiV2::StageSlotGeometry;
    case Shader::SwStage::Compute:
        return Shader::AbiV2::StageSlotCompute;
    default:
        return Shader::AbiV2::StageSlotFragment;
    }
}

u64 StageHash(u64 pgm_hash, u32 sw_stage, u64 stage_state) {
    // The old cache's stage hash is HashCombine(pgm_hash, permutation); the high salt keeps a
    // v2 module from ever matching an old permutation by accident. `stage_state` covers what a
    // vertex module's draw state adds (the fetch attributes and the epilogue flags).
    return BinePs4::StageHashUtil::StageHash(pgm_hash, sw_stage, stage_state);
}

void NoteRefusal(std::string reason) {
    CountRefusal(reason);
}

bool Enabled() {
    static const bool enabled = [] {
        return std::strcmp(bb_shader_v2_mode(), "on") == 0;
    }();
    if (enabled) {
        Bootstrap();
    }
    return enabled;
}

bool Allowed(u64 pgm_hash) {
    const HashList& list = AllowedHashes();
    return !Denied(pgm_hash) &&
           (list.all || std::ranges::find(list.hashes, pgm_hash) != list.hashes.end());
}

namespace {
const HashList& BindlessAllowedHashes() {
    static const HashList list = [] {
        HashList parsed = ParseHashList("BB_V2_BINDLESS_ALLOW");
        if (bb_env("BB_V2_BINDLESS_ALLOW") == nullptr) {
            parsed.all = true;
        }
        return parsed;
    }();
    return list;
}
} // namespace

bool BindlessWanted(const Shader::Info& info) {
    if (!Bindless::Requested() || !Bindless::Available()) {
        return false;
    }
    if (info.hw_stage != Shader::HwStage::Fragment) {
        return false;
    }
    // The bindless indices and the mod's parameters both start at push offset 128: a pipeline
    // carrying both would clobber one of them, so the injection wins and bindless stays off.
    if (!GcnV2::Inject::Empty()) {
        return false;
    }
    const HashList& list = BindlessAllowedHashes();
    return list.all || std::ranges::find(list.hashes, info.pgm_hash) != list.hashes.end();
}

bool BindlessAll() {
    static const bool on = !bb_env_off("BB_V2_BINDLESS_ALL");
    return on;
}

BindlessRefusal BindlessRefusalFor(const Shader::Info& info) {
    if (!Bindless::Requested()) {
        return BindlessRefusal::Disabled;
    }
    if (!Bindless::Available()) {
        return BindlessRefusal::Unavailable;
    }
    if (info.hw_stage != Shader::HwStage::Fragment) {
        return BindlessRefusal::FragmentNotV2;
    }
    if (!GcnV2::Inject::Empty()) {
        return BindlessRefusal::Injection;
    }
    const HashList& list = BindlessAllowedHashes();
    if (!list.all && std::ranges::find(list.hashes, info.pgm_hash) == list.hashes.end()) {
        return BindlessRefusal::NotAllowed;
    }
    return BindlessRefusal::None;
}

u64 BindlessStageState(const Shader::Info& info, u64 stage_state) {
    if (!BindlessWanted(info)) {
        return stage_state;
    }
    // The flag picks the set-1 arrays a module declares: the same program translated under the
    // other setting must not reuse this module from the disk cache.
    return HashCombine(stage_state,
                       0x424E444C45535331ull | (BindlessAll() ? (1ull << 63) : 0ull));
}

u64 BindlessStageStateForFragment(u64 pgm_hash, u64 stage_state) {
    if (!Bindless::Requested() || !Bindless::Available() || !GcnV2::Inject::Empty()) {
        return stage_state;
    }
    const HashList& list = BindlessAllowedHashes();
    if (!list.all && std::ranges::find(list.hashes, pgm_hash) == list.hashes.end()) {
        return stage_state;
    }
    return HashCombine(stage_state,
                       0x424E444C45535331ull | (BindlessAll() ? (1ull << 63) : 0ull));
}

namespace {

/// A buffer format as one key word: the module's unpack and conversion code depend on all of it.
u64 FormatWords(const GcnV2::Plan::BufferFormat& format) {
    u64 words = u64(u32(format.data_format)) | (u64(u32(format.num_format)) << 8) |
                (u64(u32(format.num_conversion)) << 16);
    for (u32 i = 0; i < 4; ++i) {
        words |= u64(u32(format.swizzle.array[i])) << (24 + i * 8);
    }
    return words;
}

} // namespace

u64 BufferFormatsState(const Shader::Info& info) {
    // A formatted buffer's module contains its unpack and conversion code, so the key must name
    // the draw's V# format. The old path's BufferSpecs do the same for the v1 permutation.
    const std::span<const u32> flat = info.FlatUserData();
    u64 hash = u64(info.buffers.size());
    for (const auto& buffer : info.buffers) {
        if (!buffer.is_formatted) {
            continue;
        }
        Gcn::Buffer sharp;
        if (flat.empty() || !buffer.sharp_fetch.Fetch(flat.data(), &sharp)) {
            hash = HashCombine(hash, 0x464F524D41544E41ull); // "FORMATNA": no readable V#
            continue;
        }
        hash = HashCombine(hash, FormatWords(GcnV2::Plan::FormatOfSharp(sharp)));
    }
    return hash;
}

namespace {

/// The formatted buffers of one program whose V# words come from a constant table, as binder
/// descriptors (only the word sources are used). Built once per program from its plan.
struct TableFormatSources {
    u64 pgm_hash = 0;
    std::vector<DescriptorBinding> buffers;
};

const TableFormatSources& TableFormatSourcesOf(u64 pgm_hash, std::span<const u32> code) {
    // A small per-thread direct-mapped front: the shared map's lock is off the per-draw path.
    struct Front {
        u64 pgm_hash = 0;
        const TableFormatSources* sources = nullptr;
    };
    static thread_local std::array<Front, 64> front{};
    Front& slot = front[(pgm_hash ^ (pgm_hash >> 17)) & 63u];
    if (slot.sources != nullptr && slot.pgm_hash == pgm_hash) {
        return *slot.sources;
    }
    static std::shared_mutex mutex;
    static std::unordered_map<u64, std::unique_ptr<TableFormatSources>> programs;
    const TableFormatSources* found = nullptr;
    {
        std::shared_lock lock{mutex};
        if (const auto it = programs.find(pgm_hash); it != programs.end()) {
            found = it->second.get();
        }
    }
    if (found == nullptr) {
        auto sources = std::make_unique<TableFormatSources>();
        sources->pgm_hash = pgm_hash;
        GcnV2::Plan::Plan plan;
        std::string reason;
        std::string detail;
        // A program the plan refuses never gets a module, so it has no format to key.
        if (!code.empty() && GcnV2::BuildProgramPlan(code, plan, reason, detail)) {
            for (const auto& resource : plan.resources) {
                if (resource.kind != GcnV2::Plan::ResourceKind::Buffer ||
                    (resource.usage & GcnV2::Plan::UsageFormatted) == 0) {
                    continue;
                }
                bool table = false;
                for (u32 i = 0; i < resource.source_count && i < resource.dwords; ++i) {
                    table |= resource.sources[i].table;
                }
                if (table) {
                    sources->buffers.push_back(MakeDescriptor(resource, 0));
                }
            }
        }
        std::unique_lock lock{mutex};
        found = programs.try_emplace(pgm_hash, std::move(sources)).first->second.get();
    }
    slot = {pgm_hash, found};
    return *found;
}

} // namespace

u64 TableFormatsState(const Shader::Info& info, std::span<const u32> code) {
    const TableFormatSources& sources = TableFormatSourcesOf(info.pgm_hash, code);
    if (sources.buffers.empty()) {
        return 0;
    }
    const std::span<const u32> flat = info.FlatUserData();
    u64 hash = 0x5442464D54535431ull; // "TBFMTST1"
    for (const DescriptorBinding& descriptor : sources.buffers) {
        std::array<u32, 8> dwords{};
        if (flat.empty() || !V2BindTables::Resolve(descriptor, flat, dwords)) {
            hash = HashCombine(hash, 0x464F524D41544E41ull); // "FORMATNA": no readable V#
            continue;
        }
        Gcn::Buffer sharp;
        std::memcpy(&sharp, dwords.data(), sizeof(sharp));
        hash = HashCombine(hash, FormatWords(GcnV2::Plan::FormatOfSharp(sharp)));
    }
    return hash;
}

bool TableWanted() {
    // Not cached: the rasterizer initializes the mode after this file's statics may first run.
    return V2Table::Requested() && V2Table::Available();
}

bool VsharpWritableOn() {
    static const bool enabled = !bb_env_off("BB_V2_VSHARP_WRITABLE");
    return enabled;
}

bool VsharpFmtNullOn() {
    static const bool enabled = !bb_env_off("BB_V2_VSHARP_FMT_NULL");
    return enabled;
}

u64 TableStageState(u64 stage_state, bool table, bool draw_id) {
    if (!table) {
        return stage_state;
    }
    u64 state = HashCombine(stage_state, 0x5441424C45343130ull);
    // The row-addressing mode is module content: a module built from the push row alone and one
    // that adds gl_DrawID read different words and must not share a cache entry.
    return draw_id ? HashCombine(state, 0x4452415749443031ull) : state;
}

bool ReadyWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        const BbEnvReadyMode mode = bb_env_ready_mode();
        if (mode == BB_ENV_READY_FULL) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::printf("V2 ready: BB_V2_READY=full preset\n");
            }
        }
        return mode != BB_ENV_READY_OFF;
    });
}

bool ReadyImagesWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        if (!ReadyWanted()) {
            return false;
        }
        const char* value = bb_env("BB_V2_READY_IMAGES");
        return !bb_env_off("BB_V2_READY_IMAGES") &&
               (!value || (std::strcmp(value, "off") != 0 && std::strcmp(value, "false") != 0));
    });
}

bool ReadyVerifyWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_ready_mode() == BB_ENV_READY_VERIFY;
    });
}

bool ReadyPageCacheWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_PAGE_CACHE");
    });
}

bool ReadyOneWalkWanted() {
    // The one-walk read reuses the cached page base, so without the cache it has nothing to reuse.
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && ReadyPageCacheWanted() && bb_env_on("BB_V2_READY_ONE_WALK");
    });
}

bool ReadySrtDirectWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_SRT_DIRECT");
    });
}

bool ReadyFormattedWanted() {
    // A Ready formatted read decodes the draw's V# format at run time, so the switch changes
    // the emitted decoder and belongs to the stage state. ModuleStageState still hashes
    // BufferFormatsState as well: the Ready selection keeps the non-Ready path's per-format
    // key, so the descriptor format and the module admission stay in step.
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_FORMATTED");
    });
}

bool ReadyTypedFastWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_TYPED_FAST");
    });
}

bool ReadyTypedSpecWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_TYPED_SPEC");
    });
}

bool ReadyTypedPullWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyTypedSpecWanted() && bb_env_on("BB_V2_READY_TYPED_PULL");
    });
}

bool ReadyTypedHwWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_TYPED_HW") && ReadyFlatRootsWanted();
    });
}

bool ReadyUniformReadsWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_UNIFORM_READS");
    });
}

bool DirectRequested() noexcept;

bool ReadyUniformFlatWanted() {
    static std::atomic<uint64_t> cache{0};
    const uint32_t bits = bb_env_detail::cached_epoch_value<uint32_t>(cache, []() noexcept {
        if (!ReadyWanted() || !ReadyFlatRootsWanted()) {
            return uint32_t{0};
        }
        if (bb_env_on("BB_V2_READY_UNIFORM_FLAT")) {
            return uint32_t{1};
        }
        const bool auto_eligible = DirectRequested() && !ReadyVerifyWanted() &&
                                   !bb_env_off("BB_V2_READY_UNIFORM_FLAT");
        return auto_eligible ? uint32_t{2} : uint32_t{0};
    });
    if (bits == 1u) {
        return true;
    }
    // Enable by default on discrete GPUs (where !DefaultFlatOnlyAllowed()); keep off on UMA/Deck.
    return bits == 2u && !V2Ready::DefaultFlatOnlyAllowed();
}

bool ReadyFlatOnlyWanted() {
    static std::atomic<uint64_t> cache{0};
    const uint32_t bits = bb_env_detail::cached_epoch_value<uint32_t>(cache, []() noexcept {
        if (!ReadyWanted() || !ReadyFlatRootsWanted()) {
            return uint32_t{0};
        }
        if (bb_env_on("BB_V2_READY_FLAT_ONLY")) {
            return uint32_t{1};
        }
        // Even on integrated UMA GPUs, mixed/split or unresolved flat entries can yield
        // ResolveBda == 0; keeping the page-table fallback arm by default avoids reading the
        // pushed zero page. BB_V2_READY_SAFE_FLAT_FALLBACK=0 restores legacy auto-promotion to
        // flat-only under BB_GAME_VK_DIRECT.
        const bool safe_flat_fallback = !bb_env_off("BB_V2_READY_SAFE_FLAT_FALLBACK");
        const bool auto_eligible = !safe_flat_fallback && DirectRequested() &&
                                   !ReadyVerifyWanted() && !bb_env_off("BB_V2_READY_FLAT_ONLY");
        return auto_eligible ? uint32_t{2} : uint32_t{0};
    });
    if (bits == 1u) {
        return true;
    }
    if (bits != 2u) {
        return false;
    }
    if (V2Ready::DefaultFlatOnlyAllowed()) {
        return true;
    }
    static std::atomic<uint64_t> dgpu_cache{0};
    const bool dgpu_flat_only = bb_env_detail::cached_epoch_value<bool>(dgpu_cache, []() noexcept {
        return !bb_env_off("BB_V2_READY_DGPU_FLAT_ONLY");
    });
    return dgpu_flat_only && !V2Ready::DgpuSplitFlatSeen();
}

bool ReadyPullFlatOnlyWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_PULL_FLAT_ONLY") && ReadyFlatRootsWanted();
    });
}

bool ReadyPullDstSelWanted() {
    static const bool on = [] {
        return ReadyWanted() && bb_env_on("BB_V2_READY_PULL_DST_SEL") && ReadyTypedSpecWanted();
    }();
    return on;
}

bool ReadyBdaConstWanted() {
    static const bool on = [] {
        return ReadyWanted() && bb_env_on("BB_V2_READY_BDA_CONST");
    }();
    return on;
}

bool ReadyModuleCacheWanted() {
    static const bool on = !bb_env_off("BB_V2_READY_MODULE_CACHE");
    return on;
}

bool ReadyDynamicBdaWanted() {
    static const bool on = !bb_env_off("BB_V2_READY_DYNAMIC_BDA");
    return on;
}

bool ValidateWanted() {
    return bb_env_on("BB_SHADER_V2_VALIDATE") != 0 ||
           bb_env("BB_SHADER_V2_SPIRV_DUMP") != nullptr;
}

bool ReadyNestedSrtWanted() {
    static const bool on = [] {
        return ReadyWanted() && !bb_env_off("BB_V2_READY_NESTED_SRT") && ReadyFlatRootsWanted();
    }();
    return on;
}

bool ReadyTypedLazyWindowWanted() {
    static const bool on = [] {
        return ReadyWanted() && bb_env_on("BB_V2_READY_TYPED_LAZY_WINDOW");
    }();
    return on;
}

bool ReadyUniformIndexWanted() {
    static const bool on = [] {
        return ReadyWanted() && bb_env_on("BB_V2_READY_UNIFORM_INDEX");
    }();
    return on;
}

bool ReadyLazySharpWanted() {
    static const bool on = [] {
        return ReadyWanted() && bb_env_on("BB_V2_READY_LAZY_SHARP");
    }();
    return on;
}

bool ReadyIndexPrologueWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        if (!ReadyWanted()) {
            return false;
        }
        if (bb_env_on("BB_V2_READY_INDEX_PROLOGUE")) {
            return true;
        }
        return DirectRequested() && !ReadyVerifyWanted() &&
               !bb_env_off("BB_V2_READY_INDEX_PROLOGUE");
    });
}

bool ReadyIndexOnlyWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        if (!ReadyWanted() || ReadyVerifyWanted()) {
            return false;
        }
        if (bb_env_on("BB_V2_READY_INDEX_ONLY")) {
            return true;
        }
        return DirectRequested() && !bb_env_off("BB_V2_READY_INDEX_ONLY");
    });
}

bool ReadyFlatCacheWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        if (!ReadyWanted()) {
            return false;
        }
        if (bb_env_on("BB_V2_READY_FLAT_CACHE")) {
            return true;
        }
        return DirectRequested() && !ReadyVerifyWanted() && !bb_env_off("BB_V2_READY_FLAT_CACHE");
    });
}

bool ReadySlim6MrtWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        if (!ReadyWanted() || ReadyVerifyWanted()) {
            return false;
        }
        if (bb_env_on("BB_V2_READY_SLIM_6MRT")) {
            return true;
        }
        return DirectRequested() && !bb_env_off("BB_V2_READY_SLIM_6MRT");
    });
}

bool ReadyFlatRootsWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        if (!ReadyWanted()) {
            return false;
        }
        if (bb_env_on("BB_V2_READY_FLAT_ROOTS")) {
            return true;
        }
        // The GPU flat prep (and so BB_GAME_VK_DIRECT) needs the flat-root module; an explicit
        // BB_V2_READY_FLAT_ROOTS=0 still wins.
        return ReadyGpuFlatPrepWanted() && !bb_env_off("BB_V2_READY_FLAT_ROOTS");
    });
}

bool ReadyLaneOpsWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_LANE_OPS");
    });
}

bool ReadyMipBiasWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && !bb_env_off("BB_V2_READY_MIP_BIAS");
    });
}

bool ReadyUnifiedMipBiasWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyMipBiasWanted() && !bb_env_off("BB_V2_READY_UNIFIED_MIP_BIAS");
    });
}

bool ReadyUnifiedFormatsWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && !bb_env_off("BB_V2_READY_UNIFIED_FORMATS");
    });
}

bool ReadyUnifiedFormatsActive() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyFormattedWanted() && !ReadyTypedSpecWanted() && ReadyUnifiedFormatsWanted();
    });
}

bool UnifiedImageSpecsWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_V2_UNIFIED_IMAGE_SPECS");
    });
}

bool UnifiedComputeWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_V2_UNIFIED_COMPUTE");
    });
}

bool UnifiedMotionJitterWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_V2_UNIFIED_MOTION_JITTER");
    });
}

bool ReadyMotionWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_MOTION");
    });
}

bool ReadyIndirectWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && !bb_env_off("BB_V2_READY_INDIRECT");
    });
}

bool DirectRequested() noexcept {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        const char* direct = bb_env("BB_GAME_VK_DIRECT");
        return direct != nullptr &&
               (std::strcmp(direct, "1") == 0 || std::strcmp(direct, "on") == 0 ||
                std::strcmp(direct, "true") == 0 || std::strcmp(direct, "verify") == 0);
    });
}

bool ReadyMotionParamFromRowWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() &&
               (bb_env_on("BB_GAME_VK_DIRECT_MOTION_DYNAMIC") ||
                (DirectRequested() && !bb_env_off("BB_GAME_VK_DIRECT_MOTION_DYNAMIC")));
    });
}

bool ReadyRectQuadWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_RECT_QUAD");
    });
}

bool ReadyGeomTessWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return ReadyWanted() && bb_env_on("BB_V2_READY_GEOM_TESS");
    });
}

bool ReadyGpuFlatPrepWanted() {
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        if (!ReadyWanted()) {
            return false;
        }
        const char* value = bb_env("BB_V2_GPU_FLAT_PREP");
        if (value != nullptr && (std::strcmp(value, "1") == 0 ||
                                 std::strcmp(value, "verify") == 0)) {
            return true;
        }
        // BB_GAME_VK_DIRECT publishes plan ids from this prep: without it every span would be
        // rejected as a pipeline miss. An explicit BB_V2_GPU_FLAT_PREP=0 still wins.
        const char* direct = bb_env("BB_GAME_VK_DIRECT");
        const bool direct_on = direct != nullptr &&
                               (std::strcmp(direct, "1") == 0 ||
                                std::strcmp(direct, "on") == 0 ||
                                std::strcmp(direct, "true") == 0 ||
                                std::strcmp(direct, "verify") == 0);
        return direct_on && !bb_env_off("BB_V2_GPU_FLAT_PREP");
    });
}

bool ReadyGpuFlatPrepVerify() {
    static const bool on = [] {
        if (!ReadyGpuFlatPrepWanted()) {
            return false;
        }
        const char* value = bb_env("BB_V2_GPU_FLAT_PREP");
        return value != nullptr && std::strcmp(value, "verify") == 0;
    }();
    return on;
}

bool ReadyGpuFlatPrepSingleWanted() {
    static const bool on = [] {
        return ReadyGpuFlatPrepWanted() && !bb_env_off("BB_V2_GPU_FLAT_PREP_SINGLE");
    }();
    return on;
}

bool ReadyGpuFlatPrepNarrowWanted() {
    static const bool on = [] {
        return ReadyGpuFlatPrepWanted() && bb_env_on("BB_V2_GPU_FLAT_PREP_NARROW");
    }();
    return on;
}

u32 ReadyCostMode() {
    static const u32 mode = [] {
        if (!ReadyWanted()) {
            return 0u;
        }
        const char* value = bb_env("BB_V2_READY_COST");
        if (value == nullptr) {
            return 0u;
        }
        if (std::strcmp(value, "nopage") == 0) return 1u;
        if (std::strcmp(value, "nophys") == 0) return 2u;
        if (std::strcmp(value, "nohash") == 0) return 3u;
        return 0u;
    }();
    return mode;
}

bool ReadyLog() {
    static const bool on = bb_env_on("BB_V2_READY_LOG");
    return on;
}

bool ComputeEnabled() {
    static const bool v2_mode_on = (std::strcmp(bb_shader_v2_mode(), "on") == 0);
    if (!v2_mode_on) {
        return false;
    }
    static const int env_override = [] {
        if (bb_env("BB_SHADER_V2_COMPUTE") == nullptr) {
            return -1;
        }
        return bb_env_off("BB_SHADER_V2_COMPUTE") ? 0 : 1;
    }();
    if (env_override >= 0) {
        return env_override != 0;
    }
    // Both Bloodborne and inFAMOUS Second Son set `.shader_v2_compute = true` in their profiles
    // because `ShaderV2Compute::TryStage` is the sole SPIR-V compute emitter on cold cache; keeping
    // `BineHost::ShaderV2Compute()` wired lets future titles or diagnostic profiles override via
    // `BINE_HINT_SHADER_V2_COMPUTE` without losing `BB_SHADER_V2_COMPUTE=0|1` precedence (#16).
    return BineHost::ShaderV2Compute();
}

Generated Generate(const Shader::Info& info, std::span<const u32> code, u32 user_data_binding,
                   const GcnV2::Spirv::VertexStageInfo* vertex_info,
                   const GcnV2::Spirv::FragmentStageInfo* fragment_info, bool buffer_offsets,
                   const GcnV2::Spirv::FloatModes* float_modes,
                   const GcnV2::Inject::Program* injection, bool table, bool table_draw_id,
                   std::optional<bool> bindless_override, u32 subgroup_size,
                   const GcnV2::Spirv::TessellationInfo* tess,
                   const GcnV2::Spirv::GeometryInfo* geometry, bool multistage,
                   const GcnV2::Spirv::ReadyInfo* ready,
                   std::optional<bool> vsharp_writable_override,
                   u32 sparse_page_shift) {
    const bool writable_on = vsharp_writable_override.value_or(VsharpWritableOn());
    Generated result;
    result.user_data_binding = user_data_binding;
    if (!Enabled() || !Allowed(info.pgm_hash)) {
        result.reason = "not_allowed";
        return result;
    }
    State().considered.fetch_add(1, std::memory_order_relaxed);
    const bool vertex_class = info.hw_stage == Shader::HwStage::Vertex ||
                              info.hw_stage == Shader::HwStage::Export ||
                              info.hw_stage == Shader::HwStage::Local;
    const bool fragment_class = info.hw_stage == Shader::HwStage::Fragment;
    GcnV2::Spirv::Stage stage = GcnV2::Spirv::Stage::Fragment;
    switch (info.sw_stage) {
    case Shader::SwStage::TessellationControl:
        stage = GcnV2::Spirv::Stage::Hull;
        break;
    case Shader::SwStage::TessellationEval:
        stage = GcnV2::Spirv::Stage::Domain;
        break;
    case Shader::SwStage::Geometry:
        stage = GcnV2::Spirv::Stage::Geometry;
        break;
    default:
        if (info.hw_stage == Shader::HwStage::Vertex) {
            stage = GcnV2::Spirv::Stage::Vertex;
        } else if (info.hw_stage == Shader::HwStage::Export) {
            stage = GcnV2::Spirv::Stage::Export;
        } else if (info.hw_stage == Shader::HwStage::Local) {
            stage = GcnV2::Spirv::Stage::Local;
        }
        break;
    }
    if (!vertex_class && !fragment_class && stage != GcnV2::Spirv::Stage::Hull &&
        stage != GcnV2::Spirv::Stage::Domain && stage != GcnV2::Spirv::Stage::Geometry) {
        result.reason = "stage";
        CountRefusal(result.reason);
        return result;
    }
    if (stage == GcnV2::Spirv::Stage::Hull || stage == GcnV2::Spirv::Stage::Domain) {
        if (tess == nullptr) {
            result.reason = "tess_state";
            CountRefusal(result.reason);
            return result;
        }
    }
    if (stage == GcnV2::Spirv::Stage::Geometry && geometry == nullptr) {
        result.reason = "geometry_state";
        CountRefusal(result.reason);
        return result;
    }
    // The push block carries 32 user-data slots. A plain VS+PS pair gives the vertex stage the
    // top and the fragment stage the bottom; a multi-stage draw's tessellation and geometry
    // stages read their record through their own Set-0 descriptor instead, so a hull, domain
    // or geometry module never shares a push slot with the fragment stage.
    // The packed record's slot direction follows the push block's stage split, which the binder
    // keys on the software stage: a vertex slot (the plain vertex, local or export program)
    // counts down from the top, the hull, domain, geometry and fragment slots count up from 0.
    const bool vertex_push = vertex_class && info.sw_stage == Shader::SwStage::Vertex;
    // The domain program runs on the hardware VS stage but is not the vertex slot: like the
    // hull and geometry stages it reads its record through Set 0 (the binder pushes no slots
    // for it, PacksUserData), so its slots never overlap the fragment stage's.
    const bool packed_user_data = vertex_push || fragment_class;
    const u32 stage_slot = GcnV2::Spirv::BindingSlot(stage);
    const bool bindless = bindless_override.value_or(BindlessWanted(info));
    // BUFFER_*_FORMAT_* takes its dfmt/nfmt from the V# the draw binds, and the module lowers
    // the format to unpack/conversion code. The old resource discovery already read those V#s
    // for this draw; find the one whose dwords the plan traced (the flat user-data locations
    // agree) and hand its sharp to the translator.
    const GcnV2::Plan::BufferFormatFetcher format_fetcher =
        [&info, stage_slot](const GcnV2::Plan::Resource& resource, Gcn::Buffer& sharp) {
            // A V# copied into the flattened user data (or held there in the first place): the
            // old resource discovery named its flat dwords. A table V# has no flat location to
            // match here: the walker copies its words to appended slots whose index this
            // translation does not know, so it is resolved through its descriptor below.
            for (const auto& buffer : info.buffers) {
                if (!buffer.is_formatted) {
                    continue;
                }
                for (u32 i = 0; i < resource.source_count && i < buffer.sharp_fetch.N; ++i) {
                    const auto& source = resource.sources[i];
                    if (source.table || source.kind != GcnV2::Plan::RefKind::UserData) {
                        continue;
                    }
                    if ((buffer.sharp_fetch.load_mask & (1u << i)) == 0 ||
                        buffer.sharp_fetch.offsets[i] != FlatIndex(source)) {
                        continue;
                    }
                    if (VsharpFmtNullOn()) {
                        const std::span<const u32> flat = info.FlatUserData();
                        if (flat.empty() || !buffer.sharp_fetch.Fetch(flat.data(), &sharp)) {
                            sharp = {};
                        }
                        return true;
                    }
                    sharp = buffer.GetSharp(info);
                    return sharp.Valid();
                }
            }
            // A V# in an SRT table: read its dwords through the table pointer exactly as the
            // binder will (V2BindTables::Resolve), so a table-formatted buffer lowers from the
            // same sharp the draw binds. An unbound/unmapped SRT slot under VsharpFmtNullOn
            // lowers to FormatInvalid (zero reads, dropped stores), matching TableFormatsState.
            const DescriptorBinding descriptor = MakeDescriptor(resource, stage_slot);
            std::array<u32, 8> dwords{};
            if (!V2BindTables::Resolve(descriptor, info.FlatUserData(), dwords)) {
                if (VsharpFmtNullOn()) {
                    sharp = {};
                    return true;
                }
                return false;
            }
            std::memcpy(&sharp, dwords.data(),
                        std::min(sizeof(sharp), size_t(descriptor.dwords) * sizeof(u32)));
            return VsharpFmtNullOn() || sharp.Valid();
        };
    GcnV2::TranslateOptions options{};
    options.exports = vertex_info != nullptr ? &vertex_info->exports : nullptr;
    options.subgroup_size = subgroup_size;
    options.user_data_binding = user_data_binding;
    options.formats =
        (ready != nullptr && !bb_env_off("BB_GPL_UNIFY_SYNTH")) ? nullptr : &format_fetcher;
    options.geometry = geometry;
    options.vertex = vertex_info;
    options.fragment = fragment_class ? fragment_info : nullptr;
    options.user_data_mask = packed_user_data ? info.ud_mask.mask : 0u;
    options.user_data_vertex = vertex_push;
    options.buffer_offsets = buffer_offsets;
    options.float_modes = float_modes;
    options.injection = injection;
    options.bindless = bindless;
    options.table = table;
    options.table_draw_id = table_draw_id;
    options.tess = tess;
    options.program_hash = info.pgm_hash;
    options.table_writable = writable_on;
    options.table_fmt_null = VsharpFmtNullOn();
    options.sparse_page_shift = sparse_page_shift;
    GcnV2::Spirv::ReadyInfo effective_ready{};
    if (ready != nullptr) {
        effective_ready = *ready;
        options.ready = &effective_ready;
        if (options.sparse_page_shift == 0 && ready->page_shift != 0) {
            options.sparse_page_shift = ready->page_shift;
        }
    } else {
        options.ready = nullptr;
    }
    const auto cached_fe =
        V2FrontEndCache::Global().GetOrBuild(info.pgm_hash, stage, subgroup_size, code);
    bool has_unbounded_srt = false;
    if (ready != nullptr && cached_fe != nullptr && cached_fe->front != nullptr &&
        cached_fe->front->ok) {
        if (!V2Ready::RootSpans(cached_fe->front->ir, result.ready_root_mask,
                                result.ready_root_bytes, result.reason,
                                &result.ready_nested_srts, ready->nested_srt,
                                ready->dynamic_bda, &has_unbounded_srt)) {
            return result;
        }
        if (has_unbounded_srt) {
            effective_ready.flat_only = false;
        }
    }
    GcnV2::Translation translation =
        (cached_fe != nullptr && cached_fe->front != nullptr)
            ? GcnV2::Translate(*cached_fe->front, stage, options)
            : GcnV2::Translate(code, stage, options);
    if (ready != nullptr && translation.ok && effective_ready.flat_only) {
        u16 tmp_mask = 0;
        std::array<u32, 16> tmp_bytes{};
        std::string tmp_reason;
        std::vector<ReadyNestedSrtSpan> tmp_nested;
        bool post_unbounded = false;
        if (V2Ready::RootSpans(translation.ir, tmp_mask, tmp_bytes, tmp_reason, &tmp_nested,
                               effective_ready.nested_srt, effective_ready.dynamic_bda,
                               &post_unbounded) &&
            post_unbounded) {
            effective_ready.flat_only = false;
            translation = GcnV2::Translate(code, stage, options);
        }
    }
    return FinishGenerated(info, translation, user_data_binding, vertex_info, fragment_info,
                           buffer_offsets, multistage, options.ready, writable_on);
}

Generated FinishGenerated(const Shader::Info& info, GcnV2::Translation& translation,
                          u32 user_data_binding,
                          const GcnV2::Spirv::VertexStageInfo* vertex_info,
                          const GcnV2::Spirv::FragmentStageInfo* fragment_info, bool buffer_offsets,
                          bool multistage, const GcnV2::Spirv::ReadyInfo* ready,
                          std::optional<bool> vsharp_writable_override, bool force_validate) {
    const bool writable_on = vsharp_writable_override.value_or(VsharpWritableOn());
    Generated result;
    result.user_data_binding = user_data_binding;
    const bool fragment_class = info.hw_stage == Shader::HwStage::Fragment;
    GcnV2::Spirv::Stage stage = GcnV2::Spirv::Stage::Fragment;
    switch (info.sw_stage) {
    case Shader::SwStage::TessellationControl:
        stage = GcnV2::Spirv::Stage::Hull;
        break;
    case Shader::SwStage::TessellationEval:
        stage = GcnV2::Spirv::Stage::Domain;
        break;
    case Shader::SwStage::Geometry:
        stage = GcnV2::Spirv::Stage::Geometry;
        break;
    default:
        if (info.hw_stage == Shader::HwStage::Vertex) {
            stage = GcnV2::Spirv::Stage::Vertex;
        } else if (info.hw_stage == Shader::HwStage::Export) {
            stage = GcnV2::Spirv::Stage::Export;
        } else if (info.hw_stage == Shader::HwStage::Local) {
            stage = GcnV2::Spirv::Stage::Local;
        }
        break;
    }
    const u32 stage_slot = GcnV2::Spirv::BindingSlot(stage);
    result.table = translation.table;
    result.table_draw_id = translation.table_draw_id;
    result.uses_flat_ud = translation.uses_flat_ud;
    {
        GcnV2::Plan::MotionPlan mp{};
        mp.camera_layout = static_cast<GcnV2::Plan::CameraLayout>(translation.motion.camera_layout);
        mp.camera_slot = translation.motion.camera_slot;
        mp.camera_offset = translation.motion.camera_offset;
        mp.projection_slot = translation.motion.projection_slot;
        mp.projection_offset = translation.motion.projection_offset;
        mp.has_bone_palette = translation.motion.has_bone_palette;
        mp.bone_slot = translation.motion.bone_slot;
        mp.bone_offset = translation.motion.bone_offset;
        mp.bone_stride = translation.motion.bone_stride;
        mp.has_instance_matrix = translation.motion.has_instance_matrix;
        mp.instance_slot = translation.motion.instance_slot;
        mp.instance_offset = translation.motion.instance_offset;
        mp.instance_stride = translation.motion.instance_stride;
        mp.instance_4x4 = translation.motion.instance_4x4;
        mp.has_procedural_vertex_offset = translation.motion.has_procedural_vertex_offset;
        result.motion = mp;
        GcnV2::Plan::UpscaleHints uh{};
        uh.vs_role = static_cast<GcnV2::Plan::VsRole>(translation.upscale.vs_role);
        uh.ps_class = static_cast<GcnV2::Plan::PsMaterialClass>(translation.upscale.ps_class);
        uh.screen_sampling = translation.upscale.screen_sampling;
        uh.surface_uv_mask = translation.upscale.surface_uv_mask;
        uh.sampler_surface_mask = translation.upscale.sampler_surface_mask;
        result.upscale = uh;
    }
    if (!translation.ok) {
        result.reason = translation.reason;
        result.detail = translation.detail;
        CountRefusal(result.reason);
        return result;
    }
    if (ready != nullptr) {
        bool post_unbounded = false;
        if (!V2Ready::RootSpans(translation.ir, result.ready_root_mask,
                                result.ready_root_bytes, result.reason,
                                &result.ready_nested_srts, ready->nested_srt,
                                ready->dynamic_bda, &post_unbounded)) {
            return result;
        }
        if (post_unbounded && ready->flat_only) {
            result.reason = "ready_srt_unbounded";
            return result;
        }
    }
    if (ready != nullptr && ready->nested_srt) {
        for (const auto& ns : result.ready_nested_srts) {
            if (ns.root < 15) {
                result.ready_cpu_root_mask |= u16(1u << ns.root);
            }
        }
    }
    if (ready != nullptr && vertex_info != nullptr && !vertex_info->pulled.empty()) {
        // BB_V2_READY_VERTEX_PULL: the module reads each attribute's V# from the fetch
        // shader's table at draw time, like an S_LOAD from that root: the same CE, backing,
        // provenance and CPU-write checks must cover it.
        for (const auto& a : vertex_info->pulled) {
            if (a.sgpr_base >= 15) {
                result.reason = "ready_pull_root";
                return result;
            }
            result.ready_root_mask |= u16(1u << a.sgpr_base);
            result.ready_cpu_root_mask |= u16(1u << a.sgpr_base);
            result.ready_root_bytes[a.sgpr_base] =
                std::max(result.ready_root_bytes[a.sgpr_base], u32(a.dword_offset) * 4u + 16u);
        }
    }
    if (!GcnV2::Slice::ProgramCompatible(translation.ir, translation.plan, stage, result.reason)) {
        CountRefusal(result.reason);
        return result;
    }
    const u32 mem_count = translation.ir.MemCount();
    for (u32 mid = 0; mid < mem_count; ++mid) {
        const auto mem = translation.ir.Mem(mid);
        if (mem.kind == GcnV2::Ps4Abi::MemKind::Interp && mem.attr < 32) {
            result.interp.inputs |= 1u << mem.attr;
            if (fragment_info != nullptr) {
                result.interp.locations[mem.attr] = fragment_info->inputs[mem.attr].location;
            }
        }
    }
    const bool allow_dynamic_bda =
        (ready != nullptr && ready->dynamic_bda) ||
        (ready == nullptr && bb_env_on("BB_V2_GRAPHICS_DYNAMIC_BDA") != 0);
    const bool allow_dynamic_sampler =
        !bb_env_off("BB_V2_DYNAMIC_SAMPLER") && (ready == nullptr || ready->allow_images);
    if (!BindablePlan(translation.plan, buffer_offsets, stage, writable_on, result.reason,
                      &translation.ir, allow_dynamic_bda, allow_dynamic_sampler)) {
        CountRefusal(result.reason);
        return result;
    }
    if (multistage) {
        // The stages of one LsHs/EsGs pipeline share PushData::buf_offsets: each has its own
        // eight-entry slice, so a plan with more guest buffers than that is refused. Lowered
        // stage I/O buffers (ES/GS rings and Hull factor V#s) emit no StorageBuffer, but the
        // module's dense buffer_ordinal still advances for them, so the slice must cover every
        // plan Buffer: the ordinal of a descriptor after an elided one would otherwise spill
        // into the neighbouring stage's slice.
        const u32 num_buffers = u32(std::ranges::count_if(
            translation.plan.resources, [](const GcnV2::Plan::Resource& resource) {
                return resource.kind == GcnV2::Plan::ResourceKind::Buffer;
            }));
        if (!Shader::AbiV2::MultistageBufferOffsetsFit(stage_slot, num_buffers)) {
            result.reason = "plan_buffer_offsets";
            CountRefusal(result.reason);
            return result;
        }
    }
    // The descriptor layout of the module, exactly as the SPIR-V generator decorated it: one
    // descriptor per Plan resource at its stage's binding range, plus the stage's own index
    // into PushData::buf_offsets for a buffer bound below its base address. The vertex range
    // sits above the old backend's, so a mixed pair's old stage cannot alias it.
    if (ready == nullptr && vertex_info != nullptr && vertex_info->dynamic_user_clip_planes) {
        result.descriptors.push_back({
            .binding = Shader::AbiV2::UserClipPlanesBinding,
            .kind = DescriptorKind::UserClipPlanes,
        });
    }
    if (ready == nullptr && vertex_info != nullptr && vertex_info->scene_jitter &&
        vertex_info->scene_jitter_address == 0) {
        result.descriptors.push_back({
            .binding = Shader::AbiV2::SceneJitterBinding,
            .kind = DescriptorKind::SceneJitter,
        });
    }
    u32 buffer_ordinal = 0;
    // The module bindless arrays count every plan Image (a storage image keeps its entry) and then
    // every plan Sampler: the same dense ordinal GcnV2::Spirv::OrdinalOf gives a slot, carried so
    // the admission can name the push-block entry of each T#/S# it resolves.
    u32 plan_image_ordinal = 0;
    u32 plan_sampler_ordinal = 0;
    const auto* stage_images = fragment_class && fragment_info != nullptr
                                   ? &fragment_info->images
                                   : (vertex_info != nullptr ? &vertex_info->images : nullptr);
    const auto* stage_samplers = fragment_class && fragment_info != nullptr
                                     ? &fragment_info->samplers
                                     : (vertex_info != nullptr ? &vertex_info->samplers : nullptr);
    if (ready != nullptr) {
        result.ready_scene_mip_bias = ready->scene_mip_bias;
        if (stage_samplers != nullptr) {
            result.ready_force_degamma =
                std::ranges::any_of(*stage_samplers, [](const auto& s) { return s.force_degamma; });
        }
    }
    bool needs_non_ready_bda_table = false;
    u16 non_ready_bda_usage = 0;
    bool needs_non_ready_dyn_sampler = false;
    u16 non_ready_dyn_sampler_usage = 0;
    if (ready == nullptr) {
        for (const auto& dyn : translation.plan.dynamic) {
            if (allow_dynamic_bda &&
                (dyn.kind == GcnV2::Plan::ResourceKind::Constant ||
                 dyn.kind == GcnV2::Plan::ResourceKind::Buffer)) {
                needs_non_ready_bda_table = true;
                non_ready_bda_usage |= u16(GcnV2::Plan::UsageRead);
            } else if (allow_dynamic_sampler &&
                       dyn.kind == GcnV2::Plan::ResourceKind::Sampler) {
                needs_non_ready_dyn_sampler = true;
            }
        }
        if (allow_dynamic_sampler) {
            for (u32 mid = 0; mid < mem_count; ++mid) {
                const auto mem = translation.ir.Mem(mid);
                const bool is_sampled =
                    mem.kind == GcnV2::Ps4Abi::MemKind::ImageSample ||
                    mem.kind == GcnV2::Ps4Abi::MemKind::ImageGather ||
                    (mem.kind == GcnV2::Ps4Abi::MemKind::ImageQuery &&
                     mem.image_query_op == GcnV2::Ps4Abi::ImageQueryOp::Lod);
                if (!is_sampled) {
                    continue;
                }
                const u32 s_slot = mid < translation.plan.node_sampler_slots.size()
                                       ? translation.plan.node_sampler_slots[mid]
                                       : GcnV2::Plan::NoSlot;
                if (s_slot == GcnV2::Plan::NoSlot) {
                    needs_non_ready_dyn_sampler = true;
                    if ((mem.image_mods &
                         GcnV2::Spirv::MimgBit(GcnV2::MimgModifier::Pcf)) != 0) {
                        non_ready_dyn_sampler_usage |= u16(GcnV2::Plan::UsageCompare);
                    }
                    if (mem.kind == GcnV2::Ps4Abi::MemKind::ImageGather &&
                        (mem.image_mods &
                         GcnV2::Spirv::MimgBit(GcnV2::MimgModifier::Level0)) != 0) {
                        non_ready_dyn_sampler_usage |= u16(GcnV2::Plan::UsageGatherLevelZero);
                    }
                }
            }
        }
    }
    for (const auto& resource : translation.plan.resources) {
        using ResourceKind = GcnV2::Plan::ResourceKind;
        const bool lowered_stage_io =
            !translation.table &&
            ((writable_on && VsharpBind::IsElidedHullFactorResource(resource, stage)) ||
             ((multistage || (ready != nullptr && ready->multistage)) &&
              GcnV2::Spirv::IsLoweredStageBufferResource(translation.ir, translation.plan,
                                                         stage, resource.slot)));
        if (!lowered_stage_io && allow_dynamic_bda &&
            GcnV2::Spirv::IsDynamicReadOnlyGraphicsPlanResource(resource)) {
            if (ready == nullptr) {
                needs_non_ready_bda_table = true;
                non_ready_bda_usage |= u16(resource.usage | GcnV2::Plan::UsageRead);
            }
            continue;
        }
        const bool dyn_sampler_res =
            resource.kind == ResourceKind::Sampler && allow_dynamic_sampler &&
            GcnV2::Spirv::IsDynamicSamplerPlanResource(resource);
        // A plan slot is a global resource index (images and samplers advance it too); the
        // push block's 40 offset bytes and the table row's entries count buffers instead.
        const u32 ordinal = resource.kind == ResourceKind::Buffer ? buffer_ordinal++ : 0;
        const u32 kind_ordinal =
            resource.kind == ResourceKind::Image       ? plan_image_ordinal++
            : resource.kind == ResourceKind::Sampler ? plan_sampler_ordinal++
                                                     : 0;
        if (dyn_sampler_res && ready != nullptr) {
            continue;
        }
        if (resource.kind == ResourceKind::Constant) {
            // S_LOAD through a table pointer in the user data: the module reads the guest range
            // at the SMRD offsets, so the binder needs the pointer's flat index and the extent
            // the traced accesses cover (offset of the first dword, then the loaded words).
            result.descriptors.push_back(MakeDescriptor(resource, stage_slot));
            continue;
        }
        if (resource.kind != ResourceKind::Buffer && resource.kind != ResourceKind::Image &&
            resource.kind != ResourceKind::Sampler) {
            continue; // refused by BindablePlan
        }
        // Hull factor stores and ES/GS hardware ring accesses lower directly to Vulkan stage
        // inputs/outputs with no guest StorageBuffer access on both non-Ready and Ready paths.
        if (lowered_stage_io) {
            if (stage == GcnV2::Spirv::Stage::Hull) {
                ++result.elided_tcs_factors;
            }
            continue;
        }
        DescriptorBinding descriptor = MakeDescriptor(resource, stage_slot, ordinal);
        if (dyn_sampler_res && ready == nullptr) {
            const auto def_smp = DefaultFallbackSamplerWords();
            descriptor.dwords = 4;
            for (u32 i = 0; i < 4; ++i) {
                const bool have_src = i < resource.source_count;
                const auto src = have_src ? resource.sources[i] : GcnV2::Plan::DwordSource{};
                const bool mod_ok =
                    src.modified == 0 || (i == 0 && src.modified == src.benign_ops);
                const bool static_ok =
                    have_src && mod_ok &&
                    (src.table ? (src.kind == GcnV2::Plan::RefKind::UserData && src.root < 15)
                               : (src.kind == GcnV2::Plan::RefKind::UserData
                                      ? (src.offset / 4u + src.root < 16u)
                                      : src.kind == GcnV2::Plan::RefKind::Immediate));
                if (!static_ok) {
                    descriptor.source[i] = DescriptorBinding::FlatNone;
                    descriptor.table_mask &= u8(~(1u << i));
                    descriptor.nested_mask &= u8(~(1u << i));
                    descriptor.immediate[i] = def_smp[i];
                }
            }
        }
        if (descriptor.kind == DescriptorKind::Sampler) {
            if ((resource.sampler_edits & GcnV2::Plan::SamplerEditAnisoOffAtLod0) != 0 &&
                resource.dfmt != 0u && resource.dfmt != 0xFFFFu) {
                const u32 img_slot = u32(resource.dfmt - 1u);
                if (img_slot < translation.plan.resources.size() &&
                    translation.plan.resources[img_slot].source_count >= 4) {
                    const auto& tsrc = translation.plan.resources[img_slot].sources[3];
                    descriptor.bindless_miss = 1u;
                    if (tsrc.table) {
                        descriptor.source[4] = tsrc.root;
                        descriptor.table_offset[4] = tsrc.offset;
                        descriptor.table_mask |= u8(1u << 4);
                        if (tsrc.nested_table) {
                            descriptor.ptr_offset[4] = tsrc.ptr_offset;
                            descriptor.nested_mask |= u8(1u << 4);
                        }
                    } else if (tsrc.kind == GcnV2::Plan::RefKind::UserData) {
                        descriptor.source[4] = FlatIndex(tsrc);
                    } else {
                        descriptor.source[4] = DescriptorBinding::FlatNone;
                        descriptor.immediate[4] = u32(tsrc.value);
                    }
                }
            }
            if (fragment_class) {
                descriptor.surface_uv = translation.upscale.SurfaceSampler(resource.slot);
            }
            if (ready != nullptr) {
                descriptor.apply_scene_mip_bias = GcnV2::Spirv::ResourceAppliesSceneMipBias(
                    resource, ready->scene_mip_bias, fragment_class, &translation.upscale,
                    ready->smart_mip_bias);
            }
        }
        if (descriptor.kind == DescriptorKind::StorageBuffer) {
            // BB_V2_TABLE: the shader's dense buffer ordinal, the order of the row's entries
            // (TableBufferIndex counts the same Buffer resources, elided ones included).
            descriptor.table_index = u8(ordinal);
        }
        // The translator's own bindless decision: the module of an image or sampler reads the
        // set-1 array, so the layout must not declare its slot and the binder pushes an index.
        // A stage may keep a 1-D/3-D/cube/integer image on its set-0 descriptor while the rest
        // of its images use the arrays (ImageBindlessEligible is the generator's same test).
        const GcnV2::Spirv::ImageSpecialization* image_spec =
            descriptor.kind == DescriptorKind::SampledImage && stage_images != nullptr
                ? GcnV2::Spirv::FindImageSpecialization(stage_images, resource.slot)
                : nullptr;
        if (image_spec && image_spec->cube && fragment_class && !bb_env_off("BB_V2_CUBE_DUMMY")) {
            descriptor.usage |= GcnV2::Plan::UsageCubeSlot;
        }
        const bool bindless_all =
            fragment_class && fragment_info != nullptr && fragment_info->bindless_all;
        descriptor.bindless =
            translation.bindless &&
            (descriptor.kind == DescriptorKind::Sampler ||
             (descriptor.kind == DescriptorKind::SampledImage &&
              GcnV2::Spirv::ImageBindlessEligible(resource, image_spec, bindless_all)));
        if (descriptor.bindless && descriptor.kind == DescriptorKind::SampledImage) {
            descriptor.bindless_kind = u8(GcnV2::Spirv::BindlessImageKindOf(resource, image_spec));
        } else if (descriptor.kind == DescriptorKind::SampledImage &&
                   (resource.usage & (GcnV2::Plan::UsageSample | GcnV2::Plan::UsageGather |
                                      GcnV2::Plan::UsageLoad)) != 0) {
            // The image-only census: this draw's stage reads the arrays, this image does not.
            if ((resource.usage & GcnV2::Plan::UsageStore) != 0) {
                descriptor.bindless_miss = u8(BindlessMiss::Storage);
            } else if (image_spec != nullptr && image_spec->cube) {
                descriptor.bindless_miss = u8(BindlessMiss::Cube);
            } else if (image_spec != nullptr && image_spec->dim != GcnV2::Spirv::ImageDim::Dim2D) {
                descriptor.bindless_miss = u8(BindlessMiss::Dim);
            } else if (image_spec != nullptr &&
                       image_spec->sample != GcnV2::Spirv::ImageSampleClass::Float) {
                descriptor.bindless_miss = u8(BindlessMiss::Integer);
            } else {
                descriptor.bindless_miss = u8(BindlessMiss::Other);
            }
        }
        if (ready != nullptr && (descriptor.kind == DescriptorKind::SampledImage ||
                                 descriptor.kind == DescriptorKind::Sampler)) {
            if (resource.source_count != descriptor.dwords || descriptor.dwords > 8) {
                result.reason = "ready_sharp_source";
                CountRefusal(result.reason);
                return result;
            }
            for (u32 i = 0; i < descriptor.dwords; ++i) {
                const auto& src = resource.sources[i];
                const bool mod_ok =
                    src.modified == 0 || (descriptor.kind == DescriptorKind::Sampler && i == 0 &&
                                          src.modified == src.benign_ops);
                const bool src_ok =
                    mod_ok &&
                    (src.table ? (src.kind == GcnV2::Plan::RefKind::UserData && src.root < 15)
                               : (src.kind == GcnV2::Plan::RefKind::UserData
                                      ? (src.offset == 0 && src.root < 16)
                                      : src.kind == GcnV2::Plan::RefKind::Immediate));
                if (!src_ok) {
                    result.reason = "ready_sharp_source";
                    CountRefusal(result.reason);
                    return result;
                }
            }
            for (u32 i = 0; i < descriptor.dwords && i < 8; ++i) {
                if (descriptor.source[i] < 16) {
                    result.ready_sharp_ud_mask |= u16(1u << descriptor.source[i]);
                    if (((descriptor.table_mask >> i) & 1u) != 0 && descriptor.source[i] + 1 < 16) {
                        result.ready_sharp_ud_mask |= u16(1u << (descriptor.source[i] + 1));
                    }
                }
            }
            ReadyResourceSlot slot{};
            slot.binding = descriptor;
            slot.plan_slot = resource.slot;
            slot.ordinal = kind_ordinal;
            if (descriptor.kind == DescriptorKind::SampledImage) {
                slot.expected_spec_key = GcnV2::Spirv::ReadyImageSpecKey(resource, image_spec);
                slot.bindless_kind = u8(GcnV2::Spirv::BindlessImageKindOf(resource, image_spec));
                // BB_GAME_VK_DIRECT_WITNESS_KEY only: the D1 program witness reads these; D0 keeps the old
                // (Plain2D) descriptor kind so its bindings and module cache stay unchanged.
                if (GameVkDirect::WitnessKeyEnabled()) {
                    descriptor.bindless_kind = slot.bindless_kind;
                    slot.binding.bindless_kind = slot.bindless_kind;
                }
            } else {
                const GcnV2::Spirv::SamplerSpecialization* sampler_spec =
                    stage_samplers != nullptr
                        ? GcnV2::Spirv::FindSamplerSpecialization(stage_samplers, resource.slot)
                        : nullptr;
                slot.expected_spec_key = GcnV2::Spirv::ReadySamplerSpecKey(
                    resource, sampler_spec, descriptor.apply_scene_mip_bias);
                slot.is_depth = (descriptor.usage & u16(GcnV2::Plan::UsageCompare)) != 0;
            }
            // BB_V2_GPU_FLAT_PREP: the plan key is module content, not a property of the first
            // draw that happens to build the plan; the compute shader hashes with it.
            descriptor.ready_spec_key = slot.expected_spec_key;
            descriptor.has_ready_spec_key = true;
            slot.binding.ready_spec_key = slot.expected_spec_key;
            slot.binding.has_ready_spec_key = true;
            result.ready_resources.push_back(std::move(slot));
        }
        if (descriptor.kind == DescriptorKind::SampledImage ||
            descriptor.kind == DescriptorKind::Sampler ||
            descriptor.kind == DescriptorKind::StorageBuffer) {
            const bool cpu_read =
                descriptor.kind != DescriptorKind::StorageBuffer ||
                (descriptor.usage & u16(GcnV2::Plan::UsageFormatted)) != 0 ||
                (vertex_info != nullptr && vertex_info->motion_vectors);
            for (u32 i = 0; i < descriptor.dwords && i < 8; ++i) {
                if (((descriptor.table_mask >> i) & 1u) != 0 && descriptor.source[i] < 15) {
                    const u16 bit = u16(1u << descriptor.source[i]);
                    if (cpu_read) {
                        result.ready_cpu_root_mask |= bit;
                    }
                }
            }
        }
        result.descriptors.push_back(descriptor);
    }
    if (ready == nullptr && needs_non_ready_bda_table) {
        DescriptorBinding bda_desc{};
        bda_desc.binding = Shader::AbiV2::BdaPageTableBinding;
        bda_desc.kind = DescriptorKind::BdaPageTable;
        bda_desc.usage = non_ready_bda_usage != 0 ? non_ready_bda_usage
                                                  : u16(GcnV2::Plan::UsageRead);
        result.descriptors.push_back(bda_desc);
    }
    if (ready == nullptr && needs_non_ready_dyn_sampler) {
        const auto def_smp = DefaultFallbackSamplerWords();
        DescriptorBinding smp_desc{};
        smp_desc.binding = Shader::AbiV2::DynamicSamplerBindingForSlot(stage_slot);
        smp_desc.kind = DescriptorKind::Sampler;
        smp_desc.dwords = 4;
        smp_desc.usage = non_ready_dyn_sampler_usage;
        for (u32 i = 0; i < 4; ++i) {
            smp_desc.source[i] = DescriptorBinding::FlatNone;
            smp_desc.immediate[i] = def_smp[i];
        }
        result.descriptors.push_back(smp_desc);
    }
    result.ready_cpu_root_mask &= result.ready_root_mask;
    result.ready_const_only_root_mask = result.ready_root_mask & ~result.ready_cpu_root_mask;
    std::string validation;
    if ((force_validate || ValidateWanted()) &&
        !GcnV2::ValidateModule(translation.spirv, validation)) {
        result.reason = "invalid";
        std::printf("V2 on: program %016llx: invalid module: %s\n",
                    static_cast<unsigned long long>(info.pgm_hash), validation.c_str());
        // BB_SHADER_V2_SPIRV_DUMP=<dir>: the rejected module too, for spirv-val/spirv-dis. The
        // stage and a hash of the module body are in the name: one program has several modules
        // (one per draw state), and a name without them let the last rejected variant overwrite
        // the others, so two runs could disagree on the "same" program's module.
        if (const char* dir = bb_env("BB_SHADER_V2_SPIRV_DUMP")) {
            u64 body = 0xcbf29ce484222325ull;
            for (const u32 word : translation.spirv) {
                body = (body ^ word) * 0x100000001b3ull;
            }
            char path[512];
            std::snprintf(path, sizeof(path), "%s/invalid_%016llx_%s_%016llx.spv", dir,
                          static_cast<unsigned long long>(info.pgm_hash),
                          GcnV2::Spirv::StageName(stage), static_cast<unsigned long long>(body));
            if (FILE* file = std::fopen(path, "wb")) {
                std::fwrite(translation.spirv.data(), sizeof(u32), translation.spirv.size(), file);
                std::fclose(file);
            }
            std::snprintf(path, sizeof(path), "%s/invalid_%016llx_%s_%016llx.ir", dir,
                          static_cast<unsigned long long>(info.pgm_hash),
                          GcnV2::Spirv::StageName(stage), static_cast<unsigned long long>(body));
            if (FILE* file = std::fopen(path, "w")) {
                const std::string text = translation.ir.Dump();
                std::fwrite(text.data(), 1, text.size(), file);
                std::fclose(file);
            }
        }
        CountRefusal(result.reason);
        return result;
    }
    result.spirv = std::move(translation.spirv);
    result.bindless = translation.bindless;
    result.ok = true;
    const u64 generated = State().generated.fetch_add(1, std::memory_order_relaxed) + 1;
    {
        // The allowlist is chosen from these lines: which programs the v2 gate accepts.
        std::scoped_lock lock{State().mutex};
        if (State().noted_generated.size() < 64 &&
            State().noted_generated.insert(HashCombine(info.pgm_hash, u64(info.hw_stage))).second) {
            std::printf("V2 on: program %016llx stage %u translated (%zu words, %zu descriptors)\n",
                        static_cast<unsigned long long>(info.pgm_hash),
                        static_cast<unsigned>(info.hw_stage), result.spirv.size(),
                        result.descriptors.size());
        }
    }
    if (generated % PrintEvery == 0) {
        std::scoped_lock lock{State().mutex};
        PrintLocked("progress");
    }
    return result;
}

void NotePair(bool used, std::string reason) {
    if (!Enabled()) {
        return;
    }
    Stats& s = State();
    if (used) {
        s.pairs_used.fetch_add(1, std::memory_order_relaxed);
        s.draws_bound.fetch_add(1, std::memory_order_relaxed);
        MaybePrintRates();
        return;
    }
    if (ByDesignFallback(reason)) {
        return; // counted by NotePairDraw, not as a refused pair
    }
    s.pairs_refused.fetch_add(1, std::memory_order_relaxed);
    s.draws_refused.fetch_add(1, std::memory_order_relaxed);
    if (reason.empty()) {
        MaybePrintRates();
        return;
    }
    {
        std::scoped_lock lock{s.mutex};
        ++s.pair_reasons[reason];
    }
    // The exit summary is lost when the run is stopped: show each class once as it appears.
    static std::mutex seen_mutex;
    static std::set<std::string> seen;
    {
        std::scoped_lock lock{seen_mutex};
        if (seen.size() < 32 && seen.insert(reason).second) {
            std::printf("V2 off: pair: %s\n", reason.c_str());
        }
    }
    MaybePrintRates();
}

void NotePairDraw(u64 vs_hash, u64 ps_hash, std::string reason) {
    if (!Enabled()) {
        return;
    }
    Stats& s = State();
    if (ByDesignFallback(reason)) {
        s.draws_fallback.fetch_add(1, std::memory_order_relaxed);
        std::scoped_lock lock{s.mutex};
        ++s.fallback_reasons[std::move(reason)];
        return;
    }
    {
        std::scoped_lock lock{s.mutex};
        Stats::PairDraws& row = s.pair_draws[{vs_hash, ps_hash}];
        row.vs_hash = vs_hash;
        row.ps_hash = ps_hash;
        ++row.draws;
        ++row.reasons[reason];
    }
    MaybePrintRates();
}

void NoteModuleRefusal(u64 stage_hash, std::string reason) {
    Stats& s = State();
    std::scoped_lock lock{s.mutex};
    if (s.module_refusals.size() < 4096) {
        s.module_refusals.emplace(stage_hash, std::move(reason));
    }
}

ReadyResourceDetail ReadyResourceDetailOf(std::string_view refusal) noexcept {
    const auto has = [refusal](std::string_view token) {
        return refusal.find(token) != std::string_view::npos;
    };
    if (has("v#-words")) return ReadyResourceDetail::BufferWords;
    if (has("v#-write")) return ReadyResourceDetail::BufferWrite;
    if (has("v#-store")) return ReadyResourceDetail::BufferStore;
    if (has("v#-atomic")) return ReadyResourceDetail::BufferAtomic;
    if (has("v#-formatted")) return ReadyResourceDetail::BufferFormatted;
    if (has("v#-typed")) return ReadyResourceDetail::BufferTyped;
    if (has("kind=shared")) return ReadyResourceDetail::ResourceShared;
    if (has("kind=gds")) return ReadyResourceDetail::ResourceGds;
    if (has("kind=image")) return ReadyResourceDetail::ResourceImageOff;
    if (has("kind=sampler")) return ReadyResourceDetail::ResourceSamplerOff;
    if (has("kind=")) return ReadyResourceDetail::ResourceOther;
    if (has("s#-words")) return ReadyResourceDetail::SamplerWords;
    if (has("t#-words")) return ReadyResourceDetail::ImageWords;
    if (has("t#-write")) return ReadyResourceDetail::ImageWrite;
    if (has("t#-store")) return ReadyResourceDetail::ImageStore;
    if (has("t#-atomic")) return ReadyResourceDetail::ImageAtomic;
    if (has("t#-storage")) return ReadyResourceDetail::ImageStorage;
    if (has("t#-bindless")) return ReadyResourceDetail::ImageBindless;
    return ReadyResourceDetail::None;
}

const char* ReadyResourceDetailName(ReadyResourceDetail detail) noexcept {
    switch (detail) {
    case ReadyResourceDetail::None: return "none";
    case ReadyResourceDetail::BufferWords: return "v#-words";
    case ReadyResourceDetail::BufferWrite: return "v#-write";
    case ReadyResourceDetail::BufferStore: return "v#-store";
    case ReadyResourceDetail::BufferAtomic: return "v#-atomic";
    case ReadyResourceDetail::BufferFormatted: return "v#-formatted";
    case ReadyResourceDetail::BufferTyped: return "v#-typed";
    case ReadyResourceDetail::ResourceShared: return "kind=shared";
    case ReadyResourceDetail::ResourceGds: return "kind=gds";
    case ReadyResourceDetail::ResourceImageOff: return "kind=image";
    case ReadyResourceDetail::ResourceSamplerOff: return "kind=sampler";
    case ReadyResourceDetail::ResourceOther: return "kind=other";
    case ReadyResourceDetail::SamplerWords: return "s#-words";
    case ReadyResourceDetail::ImageWords: return "t#-words";
    case ReadyResourceDetail::ImageWrite: return "t#-write";
    case ReadyResourceDetail::ImageStore: return "t#-store";
    case ReadyResourceDetail::ImageAtomic: return "t#-atomic";
    case ReadyResourceDetail::ImageStorage: return "t#-storage";
    case ReadyResourceDetail::ImageBindless: return "t#-bindless";
    default: return "?";
    }
}

std::string FormatPairMissingModuleReason(bool vs_present, bool fs_present, bool vs_state_ok,
                                          const std::string& vs_state_reason, u64 vs_key,
                                          u64 vs_pgm_hash, bool fs_state_ok,
                                          const std::string& fs_state_reason, u64 fs_key,
                                          u64 fs_pgm_hash) {
    const auto stage_why = [](bool state_ok, const std::string& state_reason, u64 mod_key,
                              u64 pgm_hash) -> std::string {
        if (!state_ok) {
            return state_reason.empty() ? "stage_state" : state_reason;
        }
        if (!Allowed(pgm_hash)) {
            return "not_allowed";
        }
        std::string why = ModuleRefusal(mod_key);
        return why.empty() ? "not_compiled" : why;
    };
    std::string detail = "not_generated";
    if (!vs_present) {
        detail += ":vs " + stage_why(vs_state_ok, vs_state_reason, vs_key, vs_pgm_hash);
    }
    if (!fs_present) {
        detail += ":ps " + stage_why(fs_state_ok, fs_state_reason, fs_key, fs_pgm_hash);
    }
    return detail;
}

std::string ModuleRefusal(u64 stage_hash) {
    Stats& s = State();
    std::scoped_lock lock{s.mutex};
    const auto it = s.module_refusals.find(stage_hash);
    return it == s.module_refusals.end() ? std::string{} : it->second;
}

void PrintSummary() {
    if (!Enabled()) {
        return;
    }
    std::scoped_lock lock{State().mutex};
    PrintLocked("summary");
}

namespace {

std::atomic<u32> g_auto_wave32_stage_mask{0};
std::shared_mutex g_auto_wave32_mutex;
std::unordered_map<u64, u32> g_module_subgroup_sizes;
std::unordered_map<u64, u32> g_compute_program_subgroup_sizes;

} // namespace

bool AutoWave32Enabled() {
    static const bool on = bb_env_on("BB_V2_AUTO_WAVE32") != 0;
    return on;
}

void SetAutoWave32Stages(u32 sw_stage_mask) {
    g_auto_wave32_stage_mask.store(sw_stage_mask, std::memory_order_relaxed);
}

bool AutoWave32StageSupported(u32 sw_stage) {
    return sw_stage < 32 &&
           ((g_auto_wave32_stage_mask.load(std::memory_order_relaxed) >> sw_stage) & 1u) != 0;
}

void NoteModuleSubgroupSize(u64 module_key, u32 subgroup_size, bool auto_wave32) {
    if (module_key == 0 || (subgroup_size != 32 && subgroup_size != 64) || !AutoWave32Enabled()) {
        return;
    }
    const u32 recorded = (auto_wave32 && subgroup_size == 32) ? 32u : 64u;
    bool inserted = false;
    {
        std::unique_lock lock{g_auto_wave32_mutex};
        inserted = g_module_subgroup_sizes.try_emplace(module_key, recorded).second;
    }
    if (inserted) {
        Stats& s = State();
        if (recorded == 32u) {
            s.w32_modules.fetch_add(1, std::memory_order_relaxed);
        } else {
            s.w64_modules.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

bool IsWave32ModuleKey(u64 module_key) {
    if (module_key == 0 || !AutoWave32Enabled()) {
        return false;
    }
    std::shared_lock lock{g_auto_wave32_mutex};
    const auto it = g_module_subgroup_sizes.find(module_key);
    return it != g_module_subgroup_sizes.end() && it->second == 32;
}

void NoteComputeModuleSubgroupSize(u64 module_key, u64 pgm_hash, u32 subgroup_size,
                                   bool auto_wave32) {
    NoteModuleSubgroupSize(module_key, subgroup_size, auto_wave32);
    if (pgm_hash == 0 || (subgroup_size != 32 && subgroup_size != 64) || !AutoWave32Enabled()) {
        return;
    }
    const u32 recorded = (auto_wave32 && subgroup_size == 32) ? 32u : 64u;
    std::unique_lock lock{g_auto_wave32_mutex};
    g_compute_program_subgroup_sizes[pgm_hash] = recorded;
}

bool IsAutoWave32ComputeProgram(u64 pgm_hash) {
    if (pgm_hash == 0 || !AutoWave32Enabled()) {
        return false;
    }
    std::shared_lock lock{g_auto_wave32_mutex};
    const auto it = g_compute_program_subgroup_sizes.find(pgm_hash);
    return it != g_compute_program_subgroup_sizes.end() && it->second == 32;
}

void NotePipelineSubgroupSize(bool any_wave32) {
    if (!AutoWave32Enabled()) {
        return;
    }
    Stats& s = State();
    if (any_wave32) {
        s.w32_pipelines.fetch_add(1, std::memory_order_relaxed);
    } else {
        s.w64_pipelines.fetch_add(1, std::memory_order_relaxed);
    }
}

void PrintAutoWave32Summary(const char* when) {
    if (!AutoWave32Enabled()) {
        return;
    }
    Stats& s = State();
    const u64 mod_w32 = s.w32_modules.load(std::memory_order_relaxed);
    const u64 mod_w64 = s.w64_modules.load(std::memory_order_relaxed);
    const u64 pipe_w32 = s.w32_pipelines.load(std::memory_order_relaxed);
    const u64 pipe_w64 = s.w64_pipelines.load(std::memory_order_relaxed);
    std::printf("auto_wave32 (%s): modules W32=%llu W64=%llu; pipelines W32=%llu W64=%llu\n",
                when != nullptr ? when : "exit",
                static_cast<unsigned long long>(mod_w32),
                static_cast<unsigned long long>(mod_w64),
                static_cast<unsigned long long>(pipe_w32),
                static_cast<unsigned long long>(pipe_w64));
}

GcnV2::Spirv::VertexExportMap ExportMapFromRuntimeInfo(const Shader::RuntimeInfo& runtime_info) {
    using Shader::Output;
    using GcnV2::Spirv::ExportOutput;
    GcnV2::Spirv::VertexExportMap map;
    const auto& outputs = runtime_info.hw.vs.outputs;
    const u32 vectors = std::min<u32>(runtime_info.hw.vs.num_outputs, outputs.size());
    const auto map_output = [](Output out) -> GcnV2::Spirv::ExportSlot {
        const u32 raw = static_cast<u32>(out);
        if (raw >= static_cast<u32>(Output::CullDist0) &&
            raw <= static_cast<u32>(Output::CullDist7)) {
            return {ExportOutput::CullDistance,
                    static_cast<u8>(raw - static_cast<u32>(Output::CullDist0))};
        }
        if (raw >= static_cast<u32>(Output::ClipDist0) &&
            raw <= static_cast<u32>(Output::ClipDist7)) {
            return {ExportOutput::ClipDistance,
                    static_cast<u8>(raw - static_cast<u32>(Output::ClipDist0))};
        }
        if (out == Output::PointSize) {
            return {ExportOutput::PointSize, 0};
        }
        if (out == Output::RenderTargetIndex) {
            return {ExportOutput::Layer, 0};
        }
        if (out == Output::ViewportIndex) {
            return {ExportOutput::ViewportIndex, 0};
        }
        return {};
    };
    for (u32 vec = 0; vec < vectors; ++vec) {
        for (u32 comp = 0; comp < outputs[vec].size(); ++comp) {
            map.position[vec][comp] = map_output(outputs[vec][comp]);
        }
    }
    return map;
}

} // namespace Vulkan::ShaderV2
