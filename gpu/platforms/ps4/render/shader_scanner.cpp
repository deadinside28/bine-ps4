// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_scanner.h"

#include <vector>
#include <unordered_map>
#include <thread>
#include <string>
#include <optional>
#include <mutex>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <atomic>
#include <algorithm>
#include <bit>

#ifndef _WIN32
#include <sys/resource.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"
#include <unordered_set>
#include "render/gpl_spirv_cache.h"
#include "render/gpl_state_cache.h"
#include "shim/bbport_toggles.h"
#include "render/shader_scan.h"
#include "render/stage_state_hash.h"
#include "render/stage_info_serdes.h"
#include "render/v2_frontend_cache.h"
#include "render/v2_stage_synth.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/spirv/spirv.h"

namespace Vulkan::ShaderV2 {

std::atomic<bool> g_bb_precompile_active{false};
std::atomic<u32> g_bb_precompile_phase{0};
std::atomic<u32> g_bb_precompile_done{0};
std::atomic<u32> g_bb_precompile_total{0};

namespace {

struct DiagKey {
    u64 pgm_hash = 0;
    u32 sw_stage = 0;
    bool operator==(const DiagKey&) const noexcept = default;
};

struct DiagKeyHash {
    size_t operator()(const DiagKey& k) const noexcept {
        return std::hash<u64>{}(k.pgm_hash ^ (u64(k.sw_stage) * 0x9e3779b97f4a7c15ULL));
    }
};

std::atomic<bool> g_diag_precompile_completed{false};
std::atomic<u32> g_diag_precompile_in_progress{0};
std::mutex g_diag_mutex;
std::unordered_map<DiagKey, ShaderScanner::DiagProgramRecord, DiagKeyHash> g_diag_records;

std::mutex g_sem_mutex;
std::unordered_map<u64, ShaderScanner::VsSemanticLookup> g_vs_semantics;
std::unordered_map<u64, ShaderScanner::PsSemanticLookup> g_ps_semantics;

u32 CountPlanInfoBuffers(const GcnV2::Plan::Plan& plan) noexcept {
    u32 count = 0;
    for (const auto& res : plan.resources) {
        if (res.kind != GcnV2::Plan::ResourceKind::Buffer &&
            res.kind != GcnV2::Plan::ResourceKind::Gds) {
            continue;
        }
        const u32 dwords = std::min<u32>(res.dwords, 4u);
        bool ok = true;
        for (u32 i = 0; i < dwords; ++i) {
            const auto kind = res.sources[i].kind;
            if (kind != GcnV2::Plan::RefKind::Immediate &&
                kind != GcnV2::Plan::RefKind::UserData) {
                ok = false;
                break;
            }
        }
        if (ok) {
            ++count;
        }
    }
    return count;
}

void RecordDiagProgram(u64 pgm_hash, u32 sw_stage, ShaderScanner::DiagProgramRecord&& rec) {
    std::lock_guard lock{g_diag_mutex};
    auto& dst = g_diag_records[DiagKey{pgm_hash, sw_stage}];
    if (!dst.scanned) {
        dst = std::move(rec);
        return;
    }
    dst.frontend_ok = dst.frontend_ok || rec.frontend_ok;
    dst.compile_spirv_enabled = dst.compile_spirv_enabled || rec.compile_spirv_enabled;
    dst.compile_stage_libraries = dst.compile_stage_libraries || rec.compile_stage_libraries;
    dst.warm_cache_run = dst.warm_cache_run || rec.warm_cache_run;
    if (dst.ready_layout_handle == 0) {
        dst.ready_layout_handle = rec.ready_layout_handle;
    }
    if (dst.refusal_reason.empty() && !rec.refusal_reason.empty()) {
        dst.refusal_reason = std::move(rec.refusal_reason);
    }
    for (auto& v : rec.variants) {
        dst.variants.push_back(std::move(v));
    }
}

void MarkDiagWarmLibCompiled(u64 pgm_hash, u32 sw_stage, u64 stage_state_hash,
                             u64 color_spec_hash) {
    std::lock_guard lock{g_diag_mutex};
    auto it = g_diag_records.find(DiagKey{pgm_hash, sw_stage});
    if (it == g_diag_records.end()) {
        return;
    }
    for (auto& v : it->second.variants) {
        if (v.stage_state_hash == stage_state_hash) {
            v.stage_lib_compiled = true;
            if (color_spec_hash != 0 &&
                std::find(v.color_spec_hashes.begin(), v.color_spec_hashes.end(),
                          color_spec_hash) == v.color_spec_hashes.end()) {
                v.color_spec_hashes.push_back(color_spec_hash);
            }
        }
    }
}

u64 SplitMix64(u64 x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::optional<GcnV2::Spirv::Stage> MapOrbShdrStage(u32 orb_type) noexcept {
    using S = GcnV2::Spirv::Stage;
    constexpr std::array<std::optional<S>, 9> kMap{{
        S::Fragment,
        S::Vertex,
        S::Export,
        S::Local,
        S::Compute,
        S::Geometry,
        std::nullopt,
        S::Hull,
        S::Domain,
    }};
    return orb_type < kMap.size() ? kMap[orb_type] : std::nullopt;
}

Shader::SwStage SwStageOf(GcnV2::Spirv::Stage stage) noexcept {
    using S = GcnV2::Spirv::Stage;
    using Sw = Shader::SwStage;
    if (stage == S::Fragment) return Sw::Fragment;
    if (stage == S::Compute) return Sw::Compute;
    if (stage == S::Geometry) return Sw::Geometry;
    if (stage == S::Hull) return Sw::TessellationControl;
    if (stage == S::Domain) return Sw::TessellationEval;
    return Sw::Vertex;
}

u32 ReadPrecompileMaxEnv() noexcept {
    const char* env = bb_env("BB_SHADER_PRECOMPILE_MAX");
    if (env == nullptr || env[0] == '\0') {
        return 0;
    }
    char* end = nullptr;
    const unsigned long val = std::strtoul(env, &end, 10);
    if (end == env || *end != '\0') {
        return 0;
    }
    return static_cast<u32>(val);
}

struct ScannedProgram {
    u64 hash = 0;
    u32 orb_type = 0;
    GcnV2::Spirv::Stage stage = GcnV2::Spirv::Stage::Fragment;
    std::vector<u32> code;
    std::array<u32, 3> compute_num_thread{64u, 1u, 1u};
    bool has_compute_num_thread = false;
    bool has_cs_meta = false;
    bool has_vs_meta = false;
    bool has_ps_meta = false;
    BbShaderScan::CsShaderMeta cs_meta{};
    BbShaderScan::VsShaderMeta vs_meta{};
    BbShaderScan::PsShaderMeta ps_meta{};
};

struct ScanCollector {
    std::mutex mutex;
    std::vector<ScannedProgram> programs;
    std::atomic<u64> fingerprint{0};
};

void CollectProgramVisitor(void* context, const BbShaderScan::Program& program,
                           std::span<const u8> code_bytes) {
    auto* collector = static_cast<ScanCollector*>(context);
    const auto stage = MapOrbShdrStage(program.type);
    if (!stage.has_value() || code_bytes.size() < sizeof(u32)) {
        return;
    }

    const u64 item_fp = SplitMix64(program.hash ^ (u64(program.type) << 56) ^
                                   (u64(program.length) << 32));
    collector->fingerprint.fetch_xor(item_fp, std::memory_order_relaxed);

    const size_t word_count = code_bytes.size() / sizeof(u32);
    std::vector<u32> words(word_count);
    std::memcpy(words.data(), code_bytes.data(), word_count * sizeof(u32));

    std::lock_guard lock{collector->mutex};
    collector->programs.push_back(ScannedProgram{
        .hash = program.hash,
        .orb_type = program.type,
        .stage = *stage,
        .code = std::move(words),
        .compute_num_thread = program.compute_num_thread,
        .has_compute_num_thread = program.has_compute_num_thread,
        .has_cs_meta = program.has_cs_meta,
        .has_vs_meta = program.has_vs_meta,
        .has_ps_meta = program.has_ps_meta,
        .cs_meta = program.cs_meta,
        .vs_meta = program.vs_meta,
        .ps_meta = program.ps_meta,
    });
}

u32 ComputeEntryUserDataMask(const GcnV2::FrontEnd& front) noexcept {
    u32 ud_mask = 0;
    const u32 n = front.ir.ValueCount();
    for (u32 i = 0; i < n; ++i) {
        const auto val = front.ir.Value(i);
        if (val.kind == GcnV2::Ps4Abi::ValueKind::Entry && val.var != GcnV2::Ps4Abi::NoVar) {
            const u16 v = u16(val.var);
            if (GcnV2::Ir::GcnReg::IsSgpr(v) && GcnV2::Ir::GcnReg::SgprIndex(v) < 16u) {
                ud_mask |= 1u << GcnV2::Ir::GcnReg::SgprIndex(v);
            }
        }
    }
    return ud_mask;
}

constexpr u32 kUserDataBindingVertex = 65534u;
constexpr u32 kUserDataBindingFragment = 65535u;

struct PreRasterDedupTracker {
    std::mutex mutex;
    std::unordered_set<u64> seen;
    bool TryInsert(u64 vs_hash, u32 sg) {
        std::lock_guard lk{mutex};
        return seen.insert(SplitMix64(vs_hash ^ (u64(sg) * 0x9e3779b97f4a7c15ULL))).second;
    }
};

bool CompileGplStageLibrary(const PrecompileOptions& opts, u64 pgm_hash,
                            GcnV2::Spirv::Stage stage, u64 stage_state_hash, u32 subgroup_size,
                            bool sample_shading_enable,
                            const std::array<u32, Shader::AbiV2::SpecConstantCount>* spec_values,
                            std::span<const u32> spirv,
                            PreRasterDedupTracker* pr_dedup = nullptr) {
    const auto* ready_ops = BinePs4::Ready();
    if (opts.gpl_manager == nullptr || ready_ops->gpl_is_supported(opts.gpl_manager) == 0 ||
        opts.device_handle == 0 || opts.ready_layout_handle == 0 || spirv.empty()) {
        return false;
    }
    if (stage != GcnV2::Spirv::Stage::Vertex && stage != GcnV2::Spirv::Stage::Fragment) {
        return false;
    }

    if (stage == GcnV2::Spirv::Stage::Vertex) {
        const u64 vs_hash = BinePs4::StageHashUtil::StageHash(
            pgm_hash, u32(Shader::SwStage::Vertex), stage_state_hash);
        if (pr_dedup != nullptr && opts.eds3_pre_raster &&
            !pr_dedup->TryInsert(vs_hash, subgroup_size)) {
            return true;
        }
        return ready_ops->gpl_create_pre_raster(
                   opts.gpl_manager, opts.device_handle, opts.ready_layout_handle,
                   opts.pipeline_cache_handle, vs_hash, subgroup_size, spirv.data(),
                   u64(spirv.size())) != 0;
    }

    const u64 fs_hash = BinePs4::StageHashUtil::StageHash(
        pgm_hash, u32(Shader::SwStage::Fragment), stage_state_hash);
    if (!ShouldUseFragmentColorSpecConstants()) {
        static constexpr std::array<u32, Shader::AbiV2::SpecConstantCount> kZeroSpecs{};
        return ready_ops->gpl_create_fragment(
                   opts.gpl_manager, opts.device_handle, opts.ready_layout_handle,
                   opts.pipeline_cache_handle, fs_hash, 0ull, subgroup_size,
                   sample_shading_enable ? 1 : 0, kZeroSpecs.data(), spirv.data(),
                   u64(spirv.size())) != 0;
    }
    const auto default_specs = IdentityColorSpecConstants();
    const auto& active_specs = spec_values != nullptr ? *spec_values : default_specs;
    const u64 color_spec_hash = ready_ops->gpl_hash_color_spec(active_specs.data());
    return ready_ops->gpl_create_fragment(
               opts.gpl_manager, opts.device_handle, opts.ready_layout_handle,
               opts.pipeline_cache_handle, fs_hash, color_spec_hash, subgroup_size,
               sample_shading_enable ? 1 : 0, active_specs.data(), spirv.data(),
               u64(spirv.size())) != 0;
}

bool StopRequested(const PrecompileOptions& opts) noexcept {
    return opts.stop_requested != nullptr &&
           opts.stop_requested->load(std::memory_order_acquire);
}

void LowerWorkerThreadPriority() noexcept {
#ifndef _WIN32
    setpriority(PRIO_PROCESS, 0, 10);
#endif
}

u64 ComputeReadyStageStateHash(u64 base_stage_hash, u64 pgm_hash, Shader::SwStage sw_stage,
                               u32 subgroup_size, const GcnV2::Spirv::ReadyInfo& ready_info,
                               bool needs_buffer_offsets,
                               const GcnV2::Spirv::FloatModes& float_modes,
                               u32 num_buffers = 0u) noexcept {
    const auto* ready_ops = BinePs4::Ready();
    if (ready_ops != nullptr && ready_ops->ready_stage_state_hash != nullptr) {
        const u32 fp_bits = BinePs4::StageInfoSerdes::PackFloatModeFlags(float_modes);
        const u32 packed = !bb_env_off("BB_GPL_UNIFY_SYNTH")
                               ? (u32(needs_buffer_offsets) | ((fp_bits & 0x7FFFu) << 1) |
                                  ((num_buffers & 0xFFFFu) << 16))
                               : (u32(needs_buffer_offsets) | (fp_bits << 1));
        return ready_ops->ready_stage_state_hash(
            base_stage_hash, pgm_hash, u32(sw_stage), subgroup_size, ready_info.page_shift,
            ready_info.allow_images ? 1 : 0, ready_info.verify ? 1 : 0,
            ready_info.scene_mip_bias ? 1 : 0, ready_info.multistage ? 1 : 0,
            ready_info.flat_only ? 1 : 0, static_cast<int32_t>(packed));
    }
    return base_stage_hash;
}

using ColorSpecArray = std::array<u32, Shader::AbiV2::SpecConstantCount>;

std::vector<std::pair<u64, std::optional<ColorSpecArray>>> BuildFragmentColorSpecVariants(
    u32 active_mrt_mask, const BbShaderScan::PsShaderMeta* ps_meta) {
    std::vector<std::pair<u64, std::optional<ColorSpecArray>>> out;
    const auto* ready_ops = BinePs4::Ready();
    if (!ShouldUseFragmentColorSpecConstants()) {
        return {{0ULL, std::nullopt}};
    }
    const auto hash_of = [&](const ColorSpecArray& arr) -> u64 {
        return (ready_ops && ready_ops->gpl_hash_color_spec)
                   ? ready_ops->gpl_hash_color_spec(arr.data())
                   : 0ULL;
    };
    const ColorSpecArray id_specs = IdentityColorSpecConstants();
    out.emplace_back(hash_of(id_specs), std::nullopt);
    if (bb_env_off("BB_GPL_UNIFY_SYNTH") || active_mrt_mask == 0u) {
        return out;
    }
    const auto try_add = [&](const ColorSpecArray& arr) {
        const u64 h = hash_of(arr);
        for (const auto& [eh, eopt] : out) {
            if ((h != 0ULL && eh == h) ||
                (eopt.has_value() ? (*eopt == arr) : (id_specs == arr))) {
                return;
            }
        }
        out.emplace_back(h, arr);
    };
    if (ps_meta != nullptr && ps_meta->spi_shader_col_format != 0u) {
        try_add(MakeCanonicalMrtColorSpecConstants(active_mrt_mask,
                                                   ps_meta->spi_shader_col_format, true));
    }
    try_add(MakeCanonicalMrtColorSpecConstants(active_mrt_mask, 0u, false));
    return out;
}

SpirvCacheItem MakeSpirvCacheEntry(
    u8 stage, u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size, bool sample_shading_enable,
    const std::array<u32, Shader::AbiV2::SpecConstantCount>* spec_values,
    std::span<const u32> spirv) {
    SpirvCacheItem entry{};
    const bool keep_spec =
        (spec_values != nullptr) &&
        !(stage == SpirvCacheItem::StageFragment && !ShouldUseFragmentColorSpecConstants());
    entry.stage = stage;
    entry.sample_shading_enable = sample_shading_enable;
    entry.has_spec_constants = keep_spec;
    entry.pgm_hash = pgm_hash;
    entry.stage_state_hash = stage_state_hash;
    entry.subgroup_size = subgroup_size;
    if (keep_spec) {
        entry.spec_values = *spec_values;
    }
    entry.spirv.assign(spirv.begin(), spirv.end());
    return entry;
}

[[nodiscard]] std::filesystem::path DefaultSpirvCachePath() {
    std::array<char, 1024> buf{};
    const int32_t len =
        BinePs4::Ready()->spirv_cache_default_path(buf.data(), static_cast<u32>(buf.size()));
    return (len > 0) ? std::filesystem::path{std::string_view{buf.data(), size_t(len)}}
                     : std::filesystem::path{};
}

/// The small runtime delta lives next to the canonical cache file actually in use (the path can
/// be overridden by the caller, e.g. by tests), sharing its header key.
[[nodiscard]] std::filesystem::path RuntimeSpirvPathBeside(const std::filesystem::path& cache) {
    std::filesystem::path path = cache;
    if (!path.empty()) {
        path.replace_filename("gpl_spirv_runtime.bin");
    }
    return path;
}

[[nodiscard]] std::filesystem::path SemanticsPathBeside(const std::filesystem::path& cache) {
    std::filesystem::path path = cache;
    if (!path.empty()) {
        path.replace_filename("gpl_semantics.bin");
    }
    return path;
}

constexpr u64 kSemanticsMagic = 0x424253454D303031ull; // "BBSEM001"

void SaveSemanticsCache(const std::filesystem::path& path, u64 fingerprint) {
    if (path.empty()) {
        return;
    }
    std::lock_guard lock{g_sem_mutex};
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    std::ofstream out{tmp, std::ios::binary | std::ios::trunc};
    if (!out) {
        return;
    }
    const u32 vs_count = static_cast<u32>(g_vs_semantics.size());
    const u32 ps_count = static_cast<u32>(g_ps_semantics.size());
    out.write(reinterpret_cast<const char*>(&kSemanticsMagic), sizeof(kSemanticsMagic));
    out.write(reinterpret_cast<const char*>(&fingerprint), sizeof(fingerprint));
    out.write(reinterpret_cast<const char*>(&vs_count), sizeof(vs_count));
    out.write(reinterpret_cast<const char*>(&ps_count), sizeof(ps_count));
    for (const auto& [hash, entry] : g_vs_semantics) {
        out.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
        out.write(reinterpret_cast<const char*>(entry.out_to_semantic.data()),
                  entry.out_to_semantic.size());
    }
    for (const auto& [hash, entry] : g_ps_semantics) {
        out.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
        out.write(reinterpret_cast<const char*>(&entry.num_inputs), sizeof(entry.num_inputs));
        out.write(reinterpret_cast<const char*>(entry.input_semantics.data()),
                  entry.input_semantics.size());
    }
    out.flush();
    if (!out) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return;
    }
    out.close();
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
}

bool LoadSemanticsCache(const std::filesystem::path& path, u64 expected_fingerprint) {
    if (path.empty()) {
        return false;
    }
    std::ifstream in{path, std::ios::binary};
    if (!in) {
        return false;
    }
    u64 magic = 0;
    u64 fp = 0;
    u32 vs_count = 0;
    u32 ps_count = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&fp), sizeof(fp));
    in.read(reinterpret_cast<char*>(&vs_count), sizeof(vs_count));
    in.read(reinterpret_cast<char*>(&ps_count), sizeof(ps_count));
    if (!in || magic != kSemanticsMagic || fp != expected_fingerprint || vs_count > 1000000u ||
        ps_count > 1000000u) {
        return false;
    }
    std::unordered_map<u64, ShaderScanner::VsSemanticLookup> vs_map;
    std::unordered_map<u64, ShaderScanner::PsSemanticLookup> ps_map;
    vs_map.reserve(vs_count);
    ps_map.reserve(ps_count);
    for (u32 i = 0; i < vs_count; ++i) {
        u64 hash = 0;
        ShaderScanner::VsSemanticLookup entry{};
        in.read(reinterpret_cast<char*>(&hash), sizeof(hash));
        in.read(reinterpret_cast<char*>(entry.out_to_semantic.data()),
                entry.out_to_semantic.size());
        if (!in) {
            return false;
        }
        vs_map.emplace(hash, entry);
    }
    for (u32 i = 0; i < ps_count; ++i) {
        u64 hash = 0;
        ShaderScanner::PsSemanticLookup entry{};
        in.read(reinterpret_cast<char*>(&hash), sizeof(hash));
        in.read(reinterpret_cast<char*>(&entry.num_inputs), sizeof(entry.num_inputs));
        in.read(reinterpret_cast<char*>(entry.input_semantics.data()),
                entry.input_semantics.size());
        if (!in || entry.num_inputs > 32u) {
            return false;
        }
        ps_map.emplace(hash, entry);
    }
    std::lock_guard lock{g_sem_mutex};
    g_vs_semantics = std::move(vs_map);
    g_ps_semantics = std::move(ps_map);
    return true;
}

void PopulateSemanticsFromScanned(const std::vector<ScannedProgram>& programs) {
    std::unordered_map<u64, ShaderScanner::VsSemanticLookup> vs_map;
    std::unordered_map<u64, ShaderScanner::PsSemanticLookup> ps_map;
    for (const ScannedProgram& sp : programs) {
        if (sp.has_vs_meta && sp.vs_meta.num_export_semantics > 0u) {
            ShaderScanner::VsSemanticLookup entry{};
            for (u32 i = 0; i < entry.out_to_semantic.size(); ++i) {
                entry.out_to_semantic[i] = u8(i);
            }
            bool ok = true;
            for (u32 i = 0; i < sp.vs_meta.num_export_semantics; ++i) {
                const auto& e = sp.vs_meta.export_semantics[i];
                if (e.out_index >= 32u || e.semantic >= 32u) {
                    ok = false;
                    break;
                }
                entry.out_to_semantic[e.out_index] = e.semantic;
            }
            if (ok) {
                vs_map[sp.hash] = entry;
            }
        }
        if (sp.has_ps_meta && sp.ps_meta.num_input_semantics > 0u) {
            ShaderScanner::PsSemanticLookup entry{};
            entry.num_inputs = sp.ps_meta.num_input_semantics;
            bool ok = entry.num_inputs <= 32u;
            for (u32 i = 0; i < entry.num_inputs && ok; ++i) {
                const u8 sem = sp.ps_meta.input_semantics[i].semantic;
                if (sem >= 32u) {
                    ok = false;
                    break;
                }
                entry.input_semantics[i] = sem;
            }
            if (ok) {
                ps_map[sp.hash] = entry;
            }
        }
    }
    std::lock_guard lock{g_sem_mutex};
    g_vs_semantics = std::move(vs_map);
    g_ps_semantics = std::move(ps_map);
}

[[nodiscard]] bool SpirvCacheLoad(const std::filesystem::path& path, const GplStateCacheKey& key,
                                  std::vector<SpirvCacheItem>& out_entries) {
    out_entries.clear();
    const std::string path_str = path.string();
    auto sink = [](void* ctx, uint8_t stage, int32_t sample_shading_enable,
                   int32_t has_spec_constants, uint64_t pgm_hash, uint64_t stage_state_hash,
                   uint32_t subgroup_size, const uint32_t* spec56, const uint32_t* spirv,
                   uint64_t spirv_words) {
        auto* list = static_cast<std::vector<SpirvCacheItem>*>(ctx);
        SpirvCacheItem item{};
        const bool keep_spec =
            (has_spec_constants != 0) &&
            !(stage == SpirvCacheItem::StageFragment && !ShouldUseFragmentColorSpecConstants());
        item.stage = stage;
        item.sample_shading_enable = (sample_shading_enable != 0);
        item.has_spec_constants = keep_spec;
        item.pgm_hash = pgm_hash;
        item.stage_state_hash = stage_state_hash;
        item.subgroup_size = subgroup_size;
        if (keep_spec && spec56 != nullptr) {
            std::memcpy(item.spec_values.data(), spec56, sizeof(item.spec_values));
        }
        if (spirv != nullptr && spirv_words > 0) {
            item.spirv.assign(spirv, spirv + spirv_words);
        }
        list->push_back(std::move(item));
    };
    return BinePs4::Ready()->spirv_cache_load(path_str.c_str(), key.v2_module_version,
                                              key.translator_hash, key.ready_flags,
                                              key.game_scan_fingerprint, sink, &out_entries) != 0;
}

[[nodiscard]] bool SpirvCacheSave(const std::filesystem::path& path, const GplStateCacheKey& key,
                                  const std::vector<SpirvCacheItem>& entries) {
    const std::string path_str = path.string();
    auto read_entry = [](void* ctx, uint64_t idx, uint8_t* out_stage,
                         int32_t* out_sample_shading, int32_t* out_has_spec,
                         uint64_t* out_pgm_hash, uint64_t* out_state_hash,
                         uint32_t* out_subgroup, uint32_t* out_spec56,
                         const uint32_t** out_spirv, uint64_t* out_words) -> int32_t {
        const auto& vec = *static_cast<const std::vector<SpirvCacheItem>*>(ctx);
        if (idx >= vec.size()) {
            return 0;
        }
        const auto& e = vec[size_t(idx)];
        *out_stage = e.stage;
        *out_sample_shading = e.sample_shading_enable ? 1 : 0;
        *out_has_spec = e.has_spec_constants ? 1 : 0;
        *out_pgm_hash = e.pgm_hash;
        *out_state_hash = e.stage_state_hash;
        *out_subgroup = e.subgroup_size;
        std::memcpy(out_spec56, e.spec_values.data(), sizeof(e.spec_values));
        *out_spirv = e.spirv.data();
        *out_words = u64(e.spirv.size());
        return 1;
    };
    return BinePs4::Ready()->spirv_cache_save(
               path_str.c_str(), key.v2_module_version, key.translator_hash, key.ready_flags,
               key.game_scan_fingerprint, u64(entries.size()), read_entry,
               const_cast<void*>(static_cast<const void*>(&entries))) != 0;
}

struct SpirvLookupKey {
    u8 stage;
    u64 pgm_hash;
    u64 stage_state_hash;
    u32 subgroup_size;
    bool operator==(const SpirvLookupKey&) const noexcept = default;
};

struct SpirvLookupKeyHash {
    size_t operator()(const SpirvLookupKey& k) const noexcept {
        size_t h = std::hash<u64>{}(k.pgm_hash);
        h ^= std::hash<u64>{}(k.stage_state_hash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (u64(k.subgroup_size) << 8) | k.stage;
        return h;
    }
};

void PrecompileKnownPipelines(const PrecompileOptions& options, const GplStateCacheKey& cache_key,
                              const std::vector<SpirvCacheItem>& items, u32 num_threads,
                              PrecompileStats& stats) {
    const auto* ready_ops = BinePs4::Ready();
    if (ready_ops == nullptr || ready_ops->gpl_precompile_pipelines == nullptr ||
        options.gpl_manager == nullptr || options.device_handle == 0 ||
        options.ready_layout_handle == 0 || items.empty() || StopRequested(options)) {
        return;
    }

    std::unordered_map<SpirvLookupKey, const SpirvCacheItem*, SpirvLookupKeyHash> index;
    index.reserve(items.size());
    for (const auto& item : items) {
        index.try_emplace(
            SpirvLookupKey{item.stage, item.pgm_hash, item.stage_state_hash, item.subgroup_size},
            &item);
    }

    auto lookup_fn = [](void* ctx, uint8_t stage, uint64_t pgm_hash, uint64_t stage_state_hash,
                        uint32_t subgroup_size, uint64_t* out_word_count) -> const uint32_t* {
        const auto* map = static_cast<const std::unordered_map<
            SpirvLookupKey, const SpirvCacheItem*, SpirvLookupKeyHash>*>(ctx);
        const auto it =
            map->find(SpirvLookupKey{stage, pgm_hash, stage_state_hash, subgroup_size});
        if (it == map->end() || it->second->spirv.empty()) {
            if (out_word_count) *out_word_count = 0;
            return nullptr;
        }
        if (out_word_count) *out_word_count = static_cast<u64>(it->second->spirv.size());
        return it->second->spirv.data();
    };

    g_bb_precompile_phase.store(3u, std::memory_order_relaxed);
    g_bb_precompile_done.store(0u, std::memory_order_relaxed);
    g_bb_precompile_total.store(0u, std::memory_order_relaxed);

    const auto t_link = std::chrono::steady_clock::now();
    volatile int32_t stop_val = StopRequested(options) ? 1 : 0;
    uint64_t loaded = 0;
    uint64_t skipped = 0;
    const uint64_t compiled = ready_ops->gpl_precompile_pipelines(
        options.gpl_manager, options.device_handle, options.ready_layout_handle,
        options.pipeline_cache_handle, cache_key.v2_module_version, cache_key.translator_hash,
        cache_key.ready_flags, cache_key.game_scan_fingerprint, num_threads, &stop_val, lookup_fn,
        &index, &loaded, &skipped);
    g_bb_precompile_total.store(static_cast<u32>(loaded), std::memory_order_relaxed);
    g_bb_precompile_done.store(static_cast<u32>(compiled + skipped), std::memory_order_relaxed);
    stats.link_opt_ms = BbTime::MillisecondsSince(t_link);
    stats.gpl_pipelines_loaded = loaded;
    stats.gpl_pipelines_compiled = compiled;
    stats.gpl_pipelines_skipped = skipped;
}

void PrecompileKnownPipelinesIndexed(const PrecompileOptions& options,
                                     const GplStateCacheKey& cache_key,
                                     const GplSpirvIndexedCache& index_cache, u32 num_threads,
                                     PrecompileStats& stats) {
    const auto* ready_ops = BinePs4::Ready();
    if (ready_ops == nullptr || ready_ops->gpl_precompile_pipelines == nullptr ||
        options.gpl_manager == nullptr || options.device_handle == 0 ||
        options.ready_layout_handle == 0 || !index_cache.IsOpen() ||
        index_cache.EntryCount() == 0 || StopRequested(options)) {
        return;
    }

    auto lookup_fn = [](void* ctx, uint8_t stage, uint64_t pgm_hash, uint64_t stage_state_hash,
                        uint32_t subgroup_size, uint64_t* out_word_count) -> const uint32_t* {
        const auto* cache = static_cast<const GplSpirvIndexedCache*>(ctx);
        thread_local std::vector<u32> tls_scratch;
        GplSpirvEntryRef ref{};
        if (!cache->Lookup(stage, pgm_hash, stage_state_hash, subgroup_size, ref, tls_scratch) ||
            ref.spirv.empty()) {
            if (out_word_count) *out_word_count = 0;
            return nullptr;
        }
        if (out_word_count) *out_word_count = static_cast<u64>(ref.spirv.size());
        return ref.spirv.data();
    };

    g_bb_precompile_phase.store(3u, std::memory_order_relaxed);
    g_bb_precompile_done.store(0u, std::memory_order_relaxed);
    g_bb_precompile_total.store(0u, std::memory_order_relaxed);

    const auto t_link = std::chrono::steady_clock::now();
    volatile int32_t stop_val = StopRequested(options) ? 1 : 0;
    uint64_t loaded = 0;
    uint64_t skipped = 0;
    const uint64_t compiled = ready_ops->gpl_precompile_pipelines(
        options.gpl_manager, options.device_handle, options.ready_layout_handle,
        options.pipeline_cache_handle, cache_key.v2_module_version, cache_key.translator_hash,
        cache_key.ready_flags, cache_key.game_scan_fingerprint, num_threads, &stop_val, lookup_fn,
        const_cast<void*>(static_cast<const void*>(&index_cache)), &loaded, &skipped);
    g_bb_precompile_total.store(static_cast<u32>(loaded), std::memory_order_relaxed);
    g_bb_precompile_done.store(static_cast<u32>(compiled + skipped), std::memory_order_relaxed);
    stats.link_opt_ms = BbTime::MillisecondsSince(t_link);
    stats.gpl_pipelines_loaded = loaded;
    stats.gpl_pipelines_compiled = compiled;
    stats.gpl_pipelines_skipped = skipped;
}

constexpr u32 kDriverWarmedMagic = 0x57445047u; // "GPDW"
constexpr u32 kDriverWarmedVersion = 1u;

#pragma pack(push, 1)
struct DriverWarmedStamp {
    u32 magic = kDriverWarmedMagic;
    u32 version = kDriverWarmedVersion;
    u32 v2_module_version = 0;
    u32 driver_vendor_id = 0;
    u32 driver_device_id = 0;
    u32 driver_version = 0;
    u64 translator_hash = 0;
    u64 ready_flags = 0;
    u64 game_dir_stamp = 0;
    u64 entry_count = 0;
    std::array<u8, 16> pipeline_cache_uuid{};
};
#pragma pack(pop)
static_assert(sizeof(DriverWarmedStamp) == 72);

std::filesystem::path DriverWarmedPathBeside(const std::filesystem::path& spirv_cache_path) {
    if (spirv_cache_path.empty()) {
        return {};
    }
    std::filesystem::path p = spirv_cache_path;
    p.replace_filename("gpl_driver_warmed.bin");
    return p;
}

bool IsDriverWarmedStampValid(const std::filesystem::path& stamp_path,
                              const GplStateCacheKey& cache_key,
                              const PrecompileOptions& options) {
    if (!options.has_driver_identity || stamp_path.empty()) {
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::exists(stamp_path, ec)) {
        return false;
    }
    std::ifstream in{stamp_path, std::ios::binary};
    if (!in) {
        return false;
    }
    DriverWarmedStamp stamp{};
    in.read(reinterpret_cast<char*>(&stamp), sizeof(stamp));
    if (in.gcount() != static_cast<std::streamsize>(sizeof(stamp))) {
        return false;
    }
    return stamp.magic == kDriverWarmedMagic && stamp.version == kDriverWarmedVersion &&
           stamp.v2_module_version == cache_key.v2_module_version &&
           stamp.translator_hash == cache_key.translator_hash &&
           stamp.ready_flags == cache_key.ready_flags &&
           (cache_key.game_scan_fingerprint == 0 ||
            stamp.game_dir_stamp == cache_key.game_scan_fingerprint) &&
           stamp.driver_vendor_id == options.driver_vendor_id &&
           stamp.driver_device_id == options.driver_device_id &&
           stamp.driver_version == options.driver_version &&
           stamp.pipeline_cache_uuid == options.driver_pipeline_cache_uuid;
}

bool SaveDriverWarmedStamp(const std::filesystem::path& stamp_path,
                           const GplStateCacheKey& cache_key, const PrecompileOptions& options,
                           u64 entry_count) {
    if (!options.has_driver_identity || stamp_path.empty()) {
        return false;
    }
    std::error_code ec;
    const auto parent = stamp_path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return false;
        }
    }
    DriverWarmedStamp stamp{};
    stamp.v2_module_version = cache_key.v2_module_version;
    stamp.driver_vendor_id = options.driver_vendor_id;
    stamp.driver_device_id = options.driver_device_id;
    stamp.driver_version = options.driver_version;
    stamp.translator_hash = cache_key.translator_hash;
    stamp.ready_flags = cache_key.ready_flags;
    stamp.game_dir_stamp = cache_key.game_scan_fingerprint;
    stamp.entry_count = entry_count;
    stamp.pipeline_cache_uuid = options.driver_pipeline_cache_uuid;

    const std::filesystem::path tmp_path{stamp_path.string() + ".tmp"};
    {
        std::ofstream out{tmp_path, std::ios::binary | std::ios::trunc};
        if (!out) {
            return false;
        }
        out.write(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
        out.flush();
        if (!out) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_path, stamp_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    return true;
}

struct ScopedFossilizeWarmGuard {
    const PrecompileOptions& opts;
    bool active = false;
    explicit ScopedFossilizeWarmGuard(const PrecompileOptions& o, bool enable) : opts{o} {
        if (enable && opts.set_fossilize_warm_mode) {
            opts.set_fossilize_warm_mode(true);
            active = true;
        }
    }
    ~ScopedFossilizeWarmGuard() {
        if (active && opts.set_fossilize_warm_mode) {
            opts.set_fossilize_warm_mode(false);
        }
    }
};

} // namespace

std::filesystem::path ShaderScanner::ResolveGameDirectory() {
    std::error_code ec;
    if (const char* env = bb_env("BB_SHADER_GAME_DIR"); env != nullptr && env[0] != '\0') {
        std::filesystem::path p{env};
        if (std::filesystem::is_directory(p, ec)) {
            return p;
        }
    }
#ifndef _WIN32
    std::ifstream cmdline{"/proc/self/cmdline", std::ios::binary};
    if (cmdline) {
        std::string raw((std::istreambuf_iterator<char>(cmdline)),
                        std::istreambuf_iterator<char>());
        std::vector<std::string> args;
        size_t pos = 0;
        while (pos < raw.size()) {
            const size_t nul = raw.find('\0', pos);
            const size_t end = (nul == std::string::npos) ? raw.size() : nul;
            if (end > pos) {
                args.emplace_back(raw.data() + pos, end - pos);
            }
            pos = end + 1;
        }
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i] == "--app0" && i + 1 < args.size()) {
                std::filesystem::path p{args[i + 1]};
                if (std::filesystem::is_directory(p, ec)) {
                    return p;
                }
            }
            if (args[i].ends_with("eboot.bin") || args[i].ends_with("eboot.elf")) {
                std::filesystem::path parent = std::filesystem::path{args[i]}.parent_path();
                if (!parent.empty() && std::filesystem::is_directory(parent, ec)) {
                    return parent;
                }
            }
        }
    }
#endif
    return {};
}

u32 ShaderScanner::WorkerThreadCount() {
    if (const char* env = bb_env("BB_IMPORT_THREADS"); env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(env, &end, 10);
        if (end != env && *end == '\0' && parsed >= 1) {
            return std::clamp(static_cast<u32>(parsed), 1u, 16u);
        }
    }
    const u32 hw = std::thread::hardware_concurrency();
    const u32 def = hw > 1u ? (hw - 1u) : 1u;
    return std::clamp(def, 1u, 16u);
}

bool ShaderScanner::HasValidWarmCache(const PrecompileOptions& options) {
    if (!options.use_spirv_cache) {
        return false;
    }
    const std::filesystem::path game_dir =
        options.game_dir.empty() ? ResolveGameDirectory() : options.game_dir;
    std::error_code ec;
    if (game_dir.empty() || !std::filesystem::is_directory(game_dir, ec)) {
        return false;
    }
    const u64 game_dir_stamp = ComputeGameDirStamp(game_dir);
    const Shader::Profile fallback_profile{};
    const Shader::Profile& profile =
        options.profile != nullptr ? *options.profile : fallback_profile;
    const GcnV2::Spirv::ReadyInfo ready_info =
        options.has_ready_info ? options.ready_info : MakeCanonicalReadyInfo(profile);
    const GplStateCacheKey cache_key =
        MakeDefaultGplStateCacheKey(ready_info, &profile, game_dir_stamp);
    const std::filesystem::path spirv_cache_path = options.gpl_spirv_cache_path.empty()
                                                       ? DefaultSpirvCachePath()
                                                       : options.gpl_spirv_cache_path;
    const std::string path_str = spirv_cache_path.string();
    return BinePs4::Ready()->spirv_cache_is_header_valid(
               path_str.c_str(), cache_key.v2_module_version, cache_key.translator_hash,
               cache_key.ready_flags, cache_key.game_scan_fingerprint) != 0;
}

bool ShaderScanner::HasValidDriverWarmedStamp(const PrecompileOptions& options) {
    if (!options.use_spirv_cache || !options.has_driver_identity) {
        return false;
    }
    const std::filesystem::path game_dir =
        options.game_dir.empty() ? ResolveGameDirectory() : options.game_dir;
    std::error_code ec;
    if (game_dir.empty() || !std::filesystem::is_directory(game_dir, ec)) {
        return false;
    }
    const u64 game_dir_stamp = ComputeGameDirStamp(game_dir);
    const Shader::Profile fallback_profile{};
    const Shader::Profile& profile =
        options.profile != nullptr ? *options.profile : fallback_profile;
    const GcnV2::Spirv::ReadyInfo ready_info =
        options.has_ready_info ? options.ready_info : MakeCanonicalReadyInfo(profile);
    const GplStateCacheKey cache_key =
        MakeDefaultGplStateCacheKey(ready_info, &profile, game_dir_stamp);
    const std::filesystem::path spirv_cache_path = options.gpl_spirv_cache_path.empty()
                                                       ? DefaultSpirvCachePath()
                                                       : options.gpl_spirv_cache_path;
    return IsDriverWarmedStampValid(DriverWarmedPathBeside(spirv_cache_path), cache_key, options);
}

PrecompileStats ShaderScanner::RunStartupPrecompile(const PrecompileOptions& options) {
    PrecompileStats stats{};
    const auto t_start = std::chrono::steady_clock::now();

    const bool miss_diag = bb_env_on("BB_GPL_MISS_DIAG") != 0;
    if (miss_diag) {
        std::lock_guard lock{g_diag_mutex};
        g_diag_records.clear();
    }
    g_diag_precompile_completed.store(false, std::memory_order_release);
    struct PrecompileActiveGuard {
        bool active = false;
        PrecompileStats& stats_ref;
        PrecompileActiveGuard(bool show_ui, PrecompileStats& st)
            : active(show_ui), stats_ref(st) {
            g_diag_precompile_in_progress.fetch_add(1u, std::memory_order_acq_rel);
            g_bb_precompile_phase.store(1u, std::memory_order_relaxed);
            g_bb_precompile_done.store(0u, std::memory_order_relaxed);
            g_bb_precompile_total.store(0u, std::memory_order_relaxed);
            if (active) {
                g_bb_precompile_active.store(true, std::memory_order_release);
            }
        }
        ~PrecompileActiveGuard() {
            if (active) {
                g_bb_precompile_active.store(false, std::memory_order_release);
            }
            if (stats_ref.ran && !stats_ref.stopped) {
                g_diag_precompile_completed.store(true, std::memory_order_release);
            }
            g_diag_precompile_in_progress.fetch_sub(1u, std::memory_order_acq_rel);
#ifdef __GLIBC__
            if (bb_env_off("BB_PRECOMPILE_HEAP_TRIM") == 0) {
                (void)malloc_trim(0);
            }
#endif
        }
    } active_guard(options.show_ui, stats);

    if (StopRequested(options)) {
        stats.stopped = true;
        return stats;
    }

    std::filesystem::path game_dir =
        options.game_dir.empty() ? ResolveGameDirectory() : options.game_dir;
    std::error_code ec;
    if (game_dir.empty() || !std::filesystem::is_directory(game_dir, ec)) {
        return stats;
    }

    const u64 game_dir_stamp = ComputeGameDirStamp(game_dir);
    stats.game_scan_fingerprint = game_dir_stamp;

    const Shader::Profile fallback_profile{};
    const Shader::Profile& profile =
        options.profile != nullptr ? *options.profile : fallback_profile;
    const GcnV2::Spirv::ReadyInfo ready_info =
        options.has_ready_info ? options.ready_info : MakeCanonicalReadyInfo(profile);
    const GplStateCacheKey cache_key =
        MakeDefaultGplStateCacheKey(ready_info, &profile, game_dir_stamp);

    // Load previously observed per-stage states from gpl_states.bin.
    std::unordered_map<u64, std::vector<GplStageStateEntry>> extra_by_program;
    if (options.load_gpl_states) {
        const std::filesystem::path states_path =
            options.gpl_states_path.empty() ? GplStateCache::DefaultPath() : options.gpl_states_path;
        if (GplStateCache::Global().Load(states_path, cache_key)) {
            auto loaded = GplStateCache::Global().AllEntries();
            stats.gpl_states_loaded = loaded.size();
            for (auto& entry : loaded) {
                extra_by_program[entry.pgm_hash].push_back(std::move(entry));
            }
        }
    }

    const u32 max_programs =
        options.max_programs != 0 ? options.max_programs : ReadPrecompileMaxEnv();
    const std::filesystem::path spirv_cache_path = options.gpl_spirv_cache_path.empty()
                                                       ? DefaultSpirvCachePath()
                                                       : options.gpl_spirv_cache_path;
    const std::filesystem::path runtime_spirv_path =
        RuntimeSpirvPathBeside(spirv_cache_path);
    const std::filesystem::path driver_warmed_path =
        DriverWarmedPathBeside(spirv_cache_path);

    // Fossilize-style warm start: mmap/offset-index gpl_spirv_cache.bin (~1-2 MiB RAM) and
    // skip pre-creating all 11k+ VkPipeline stage libraries when DriverPcache is already warmed.
    if (options.use_spirv_cache && max_programs == 0 && options.fossilize_cache &&
        GplSpirvIndexedCache::Global().Open(spirv_cache_path, cache_key, options.spirv_mmap)) {
        auto& index_cache = GplSpirvIndexedCache::Global();
        const size_t canonical_count = index_cache.EntryCount();
        (void)LoadSemanticsCache(SemanticsPathBeside(spirv_cache_path), game_dir_stamp);
        stats.ran = true;
        stats.cache_hit = true;
        stats.spirv_cache_loaded = canonical_count;

        if (index_cache.AppendFile(runtime_spirv_path, cache_key, options.spirv_mmap)) {
            stats.spirv_runtime_loaded = index_cache.EntryCount() - canonical_count;
        }

        const size_t total_entries = index_cache.EntryCount();
        const bool stamp_valid =
            IsDriverWarmedStampValid(driver_warmed_path, cache_key, options);

        if (total_entries > 0 && options.compile_spirv) {
            const u32 num_threads = std::min<u32>(
                options.num_threads != 0 ? options.num_threads : WorkerThreadCount(),
                static_cast<u32>(total_entries));

            PrecompileKnownPipelinesIndexed(options, cache_key, index_cache, num_threads, stats);

            if (!stamp_valid && options.compile_stage_libraries) {
                // SPIR-V cache is valid, but driver cache stamp is missing/mismatched:
                // warm all stage libraries into DriverPcache and immediately destroy them.
                g_bb_precompile_phase.store(2u, std::memory_order_relaxed);
                g_bb_precompile_done.store(0u, std::memory_order_relaxed);
                g_bb_precompile_total.store(static_cast<u32>(total_entries),
                                            std::memory_order_relaxed);
                std::printf("Precompile: Fossilize warming %zu stage libs into driver cache...\n",
                            total_entries);
                std::fflush(stdout);
                const auto t_lib = std::chrono::steady_clock::now();
                std::atomic<size_t> next_index{0};
                std::atomic<size_t> done_index{0};
                std::atomic<u64> pre_raster_compiled{0};
                std::atomic<u64> fragment_shader_compiled{0};
                std::atomic<u64> compute_compiled{0};
                std::atomic<bool> stopped{false};
                PreRasterDedupTracker warm_pr_dedup{};

                ScopedFossilizeWarmGuard fossilize_guard{options, true};
                auto warm_worker = [&] {
                    LowerWorkerThreadPriority();
                    std::vector<u32> scratch;
                    GplSpirvEntryRef e{};
                    for (;;) {
                        if (StopRequested(options)) {
                            stopped.store(true, std::memory_order_relaxed);
                            break;
                        }
                        const size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= total_entries) {
                            break;
                        }
                        if (index_cache.ReadAt(idx, e, scratch)) {
                            if (e.stage == SpirvCacheItem::StageCompute) {
                                if (options.compile_compute && options.on_compute_warm &&
                                    options.on_compute_warm(e.pgm_hash, e.stage_state_hash,
                                                            e.subgroup_size, e.spirv)) {
                                    compute_compiled.fetch_add(1, std::memory_order_relaxed);
                                }
                            } else {
                                const auto stage = (e.stage == SpirvCacheItem::StageVertex)
                                                       ? GcnV2::Spirv::Stage::Vertex
                                                       : GcnV2::Spirv::Stage::Fragment;
                                const auto* spec_ptr =
                                    (e.has_spec_constants &&
                                     (stage != GcnV2::Spirv::Stage::Fragment ||
                                      ShouldUseFragmentColorSpecConstants()))
                                        ? &e.spec_values
                                        : nullptr;
                                if (CompileGplStageLibrary(options, e.pgm_hash, stage,
                                                           e.stage_state_hash, e.subgroup_size,
                                                           e.sample_shading_enable, spec_ptr,
                                                           e.spirv, &warm_pr_dedup)) {
                                    if (stage == GcnV2::Spirv::Stage::Vertex) {
                                        pre_raster_compiled.fetch_add(1, std::memory_order_relaxed);
                                    } else {
                                        fragment_shader_compiled.fetch_add(
                                            1, std::memory_order_relaxed);
                                    }
                                }
                            }
                        }
                        const size_t done = done_index.fetch_add(1, std::memory_order_relaxed) + 1;
                        g_bb_precompile_done.fetch_add(1u, std::memory_order_relaxed);
                        if (done % 1000 == 0 || done == total_entries) {
                            const unsigned pct =
                                static_cast<unsigned>((done * 100) / total_entries);
                            std::printf("Precompile: Fossilize stage libs %zu/%zu (%u%%)\n", done,
                                        total_entries, pct);
                            std::fflush(stdout);
                        }
                    }
                };

                std::vector<std::thread> workers;
                if (num_threads > 1) {
                    workers.reserve(num_threads - 1);
                    for (u32 worker_id = 1; worker_id < num_threads; ++worker_id) {
                        workers.emplace_back(warm_worker);
                    }
                }
                warm_worker();
                for (auto& w : workers) {
                    w.join();
                }

                stats.lib_compile_ms = BbTime::MillisecondsSince(t_lib);
                stats.pre_raster_compiled = pre_raster_compiled.load(std::memory_order_relaxed);
                stats.fragment_shader_compiled =
                    fragment_shader_compiled.load(std::memory_order_relaxed);
                stats.compute_compiled = compute_compiled.load(std::memory_order_relaxed);
                stats.stopped = stopped.load(std::memory_order_relaxed);
                if (!stats.stopped) {
                    if (options.save_driver_pcache) {
                        options.save_driver_pcache();
                    }
                    stats.driver_warmed =
                        SaveDriverWarmedStamp(driver_warmed_path, cache_key, options, total_entries);
                }
            } else {
                stats.driver_warmed = stamp_valid;
                if (options.compile_compute && options.on_compute_warm) {
                    std::vector<u32> scratch;
                    GplSpirvEntryRef e{};
                    for (size_t i = 0; i < total_entries; ++i) {
                        if (StopRequested(options)) {
                            break;
                        }
                        if (index_cache.ReadAt(i, e, scratch) &&
                            e.stage == SpirvCacheItem::StageCompute) {
                            if (options.on_compute_warm(e.pgm_hash, e.stage_state_hash,
                                                        e.subgroup_size, e.spirv)) {
                                ++stats.compute_compiled;
                            }
                        }
                    }
                }
            }
        }

        index_cache.SetDriverWarmed(stats.driver_warmed);
        stats.wall_ms = BbTime::MillisecondsSince(t_start);
        LOG_INFO(Render,
                 "ShaderScanner: cache_hit=1 (fossilize=1, mmap={}, driver_warmed={}), indexed {} "
                 "entries from gpl_spirv_cache.bin (VS PreRaster warmed: {}, PS Fragment warmed: "
                 "{}, runtime delta: {}, {:.1f} ms), gpl_pipelines: {}/{} LTO-linked ({} skipped, "
                 "{:.1f} ms), gpl_states.bin loaded {} in {:.1f} ms",
                 index_cache.IsMapped() ? 1 : 0, stats.driver_warmed ? 1 : 0,
                 stats.spirv_cache_loaded, stats.pre_raster_compiled,
                 stats.fragment_shader_compiled, stats.spirv_runtime_loaded, stats.lib_compile_ms,
                 stats.gpl_pipelines_compiled, stats.gpl_pipelines_loaded,
                 stats.gpl_pipelines_skipped, stats.link_opt_ms, stats.gpl_states_loaded,
                 stats.wall_ms);
        std::printf(
            "ShaderScanner: cache_hit=1 (fossilize=1, mmap=%d, driver_warmed=%d), indexed %llu "
            "entries from gpl_spirv_cache.bin (VS PreRaster warmed: %llu, PS Fragment warmed: %llu, "
            "runtime delta: %llu, %.1f ms), gpl_pipelines: %llu/%llu LTO-linked (%llu skipped, %.1f ms), "
            "gpl_states.bin loaded %llu in %.1f ms\n",
            index_cache.IsMapped() ? 1 : 0, stats.driver_warmed ? 1 : 0,
            static_cast<unsigned long long>(stats.spirv_cache_loaded),
            static_cast<unsigned long long>(stats.pre_raster_compiled),
            static_cast<unsigned long long>(stats.fragment_shader_compiled),
            static_cast<unsigned long long>(stats.spirv_runtime_loaded), stats.lib_compile_ms,
            static_cast<unsigned long long>(stats.gpl_pipelines_compiled),
            static_cast<unsigned long long>(stats.gpl_pipelines_loaded),
            static_cast<unsigned long long>(stats.gpl_pipelines_skipped), stats.link_opt_ms,
            static_cast<unsigned long long>(stats.gpl_states_loaded), stats.wall_ms);
        return stats;
    }

    // Legacy warm start (BB_GPL_FOSSILIZE_CACHE=0): load all SPIR-V into heap RAM.
    std::vector<SpirvCacheItem> cached_spirv;
    if (options.use_spirv_cache && max_programs == 0 && !options.fossilize_cache &&
        SpirvCacheLoad(spirv_cache_path, cache_key, cached_spirv)) {
        (void)LoadSemanticsCache(SemanticsPathBeside(spirv_cache_path), game_dir_stamp);
        stats.ran = true;
        stats.cache_hit = true;
        stats.spirv_cache_loaded = cached_spirv.size();

        // The game's own Ready modules (exact stage states of the recorded full pipelines).
        // They live in a separate small delta so the canonical file can stay untouched.
        std::vector<SpirvCacheItem> runtime_spirv;
        if (SpirvCacheLoad(runtime_spirv_path, cache_key, runtime_spirv)) {
            stats.spirv_runtime_loaded = runtime_spirv.size();
            if (!runtime_spirv.empty()) {
                cached_spirv.insert(cached_spirv.end(),
                                    std::make_move_iterator(runtime_spirv.begin()),
                                    std::make_move_iterator(runtime_spirv.end()));
            }
        }

        if (miss_diag) {
            const auto* ready_ops = BinePs4::Ready();
            const auto default_specs = IdentityColorSpecConstants();
            const u64 default_cspec_hash =
                (ready_ops && ready_ops->gpl_hash_color_spec)
                    ? ready_ops->gpl_hash_color_spec(default_specs.data())
                    : 0ULL;
            for (const SpirvCacheItem& item : cached_spirv) {
                if (item.stage == SpirvCacheItem::StageCompute) {
                    continue;
                }
                const u32 sw = (item.stage == SpirvCacheItem::StageVertex)
                                   ? u32(Shader::SwStage::Vertex)
                                   : u32(Shader::SwStage::Fragment);
                DiagProgramRecord rec{};
                rec.scanned = true;
                rec.frontend_ok = true;
                rec.compile_spirv_enabled = options.compile_spirv;
                rec.compile_stage_libraries = options.compile_stage_libraries;
                rec.warm_cache_run = true;
                rec.orb_type = (item.stage == SpirvCacheItem::StageVertex) ? 1u : 0u;
                rec.ready_layout_handle = options.ready_layout_handle;
                DiagVariantRecord var{};
                var.stage_state_hash = item.stage_state_hash;
                var.stage_gpl_hash =
                    BinePs4::StageHashUtil::StageHash(item.pgm_hash, sw, item.stage_state_hash);
                var.subgroup_size = item.subgroup_size;
                var.sample_shading_enable = item.sample_shading_enable;
                var.stage_lib_compiled = options.compile_stage_libraries;
                var.from_warm_cache = true;
                var.ready_info = ready_info;
                if (item.stage == SpirvCacheItem::StageFragment && ShouldUseFragmentColorSpecConstants()) {
                    const u64 csh = (item.has_spec_constants && ready_ops &&
                                     ready_ops->gpl_hash_color_spec)
                                        ? ready_ops->gpl_hash_color_spec(item.spec_values.data())
                                        : default_cspec_hash;
                    if (csh != 0) {
                        var.color_spec_hashes.push_back(csh);
                    }
                }
                rec.variants.push_back(std::move(var));
                RecordDiagProgram(item.pgm_hash, sw, std::move(rec));
            }
        }
        if (!cached_spirv.empty() && options.compile_spirv) {
            const u32 num_threads = std::min<u32>(
                options.num_threads != 0 ? options.num_threads : WorkerThreadCount(),
                static_cast<u32>(cached_spirv.size()));

            // Link known full pipelines with LTO first so gameplay hits optimized pipelines.
            PrecompileKnownPipelines(options, cache_key, cached_spirv, num_threads, stats);

            // The old full sync precompile also built a stage library for every cached module.
            // The optimized path builds the libraries of the recorded pipelines inside
            // PrecompileKnownPipelines; the rest is compiled on demand and recorded for the
            // next start, so warming all of them only stretches the start.
            if (options.compile_stage_libraries) {
                g_bb_precompile_phase.store(2u, std::memory_order_relaxed);
                g_bb_precompile_done.store(0u, std::memory_order_relaxed);
                g_bb_precompile_total.store(static_cast<u32>(cached_spirv.size()),
                                            std::memory_order_relaxed);
                std::printf("Precompile: stage libs 0/%zu (warm cache)...\n",
                            cached_spirv.size());
                std::fflush(stdout);
                const auto t_lib = std::chrono::steady_clock::now();
                std::atomic<size_t> next_index{0};
                std::atomic<size_t> done_index{0};
                std::atomic<u64> pre_raster_compiled{0};
                std::atomic<u64> fragment_shader_compiled{0};
                std::atomic<u64> compute_compiled{0};
                std::atomic<bool> stopped{false};
                PreRasterDedupTracker warm_pr_dedup{};

                auto warm_worker = [&] {
                    LowerWorkerThreadPriority();
                    for (;;) {
                        if (StopRequested(options)) {
                            stopped.store(true, std::memory_order_relaxed);
                            break;
                        }
                        const size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= cached_spirv.size()) {
                            break;
                        }
                        const SpirvCacheItem& e = cached_spirv[idx];
                        if (e.stage == SpirvCacheItem::StageCompute) {
                            if (options.compile_compute && options.on_compute_warm &&
                                options.on_compute_warm(e.pgm_hash, e.stage_state_hash,
                                                        e.subgroup_size, e.spirv)) {
                                compute_compiled.fetch_add(1, std::memory_order_relaxed);
                            }
                        } else {
                            const auto stage = (e.stage == SpirvCacheItem::StageVertex)
                                                   ? GcnV2::Spirv::Stage::Vertex
                                                   : GcnV2::Spirv::Stage::Fragment;
                            const auto* spec_ptr =
                                (e.has_spec_constants &&
                                 (stage != GcnV2::Spirv::Stage::Fragment ||
                                  ShouldUseFragmentColorSpecConstants()))
                                    ? &e.spec_values
                                    : nullptr;
                            if (CompileGplStageLibrary(options, e.pgm_hash, stage,
                                                       e.stage_state_hash, e.subgroup_size,
                                                       e.sample_shading_enable, spec_ptr,
                                                       e.spirv, &warm_pr_dedup)) {
                                if (stage == GcnV2::Spirv::Stage::Vertex) {
                                    pre_raster_compiled.fetch_add(1, std::memory_order_relaxed);
                                } else {
                                    fragment_shader_compiled.fetch_add(1,
                                                                       std::memory_order_relaxed);
                                }
                            }
                        }
                        const size_t done = done_index.fetch_add(1, std::memory_order_relaxed) + 1;
                        g_bb_precompile_done.fetch_add(1u, std::memory_order_relaxed);
                        if (done % 500 == 0 || done == cached_spirv.size()) {
                            const unsigned pct =
                                static_cast<unsigned>((done * 100) / cached_spirv.size());
                            std::printf("Precompile: stage libs %zu/%zu (%u%%)\n", done,
                                        cached_spirv.size(), pct);
                            std::fflush(stdout);
                        }
                    }
                };

                std::vector<std::thread> workers;
                if (num_threads > 1) {
                    workers.reserve(num_threads - 1);
                    for (u32 worker_id = 1; worker_id < num_threads; ++worker_id) {
                        workers.emplace_back(warm_worker);
                    }
                }
                warm_worker();
                for (auto& w : workers) {
                    w.join();
                }

                stats.lib_compile_ms = BbTime::MillisecondsSince(t_lib);
                stats.pre_raster_compiled = pre_raster_compiled.load(std::memory_order_relaxed);
                stats.fragment_shader_compiled =
                    fragment_shader_compiled.load(std::memory_order_relaxed);
                stats.compute_compiled = compute_compiled.load(std::memory_order_relaxed);
                stats.stopped = stopped.load(std::memory_order_relaxed);
            } else {
                if (options.compile_compute && options.on_compute_warm) {
                    for (const SpirvCacheItem& e : cached_spirv) {
                        if (StopRequested(options)) {
                            break;
                        }
                        if (e.stage == SpirvCacheItem::StageCompute) {
                            if (options.on_compute_warm(e.pgm_hash, e.stage_state_hash,
                                                        e.subgroup_size, e.spirv)) {
                                ++stats.compute_compiled;
                            }
                        }
                    }
                }
                if (options.out_async_spirv != nullptr) {
                    *options.out_async_spirv = std::move(cached_spirv);
                }
            }
        }

        stats.wall_ms = BbTime::MillisecondsSince(t_start);
        LOG_INFO(Render,
                 "ShaderScanner: cache_hit=1, loaded {} entries from gpl_spirv_cache.bin "
                 "(VS PreRaster: {}, PS Fragment: {}, runtime delta: {}, lib {} {:.1f} ms), "
                 "gpl_pipelines: {}/{} LTO-linked ({} skipped, {:.1f} ms), "
                 "gpl_states.bin loaded {} in {:.1f} ms",
                 stats.spirv_cache_loaded, stats.pre_raster_compiled,
                 stats.fragment_shader_compiled, stats.spirv_runtime_loaded,
                 options.compile_stage_libraries ? "on" : "off", stats.lib_compile_ms,
                 stats.gpl_pipelines_compiled, stats.gpl_pipelines_loaded,
                 stats.gpl_pipelines_skipped, stats.link_opt_ms, stats.gpl_states_loaded,
                 stats.wall_ms);
        std::printf(
            "ShaderScanner: cache_hit=1, loaded %llu entries from gpl_spirv_cache.bin "
            "(VS PreRaster: %llu, PS Fragment: %llu, runtime delta: %llu, lib %s %.1f ms), "
            "gpl_pipelines: %llu/%llu LTO-linked (%llu skipped, %.1f ms), "
            "gpl_states.bin loaded %llu in %.1f ms\n",
            static_cast<unsigned long long>(stats.spirv_cache_loaded),
            static_cast<unsigned long long>(stats.pre_raster_compiled),
            static_cast<unsigned long long>(stats.fragment_shader_compiled),
            static_cast<unsigned long long>(stats.spirv_runtime_loaded),
            options.compile_stage_libraries ? "on" : "off", stats.lib_compile_ms,
            static_cast<unsigned long long>(stats.gpl_pipelines_compiled),
            static_cast<unsigned long long>(stats.gpl_pipelines_loaded),
            static_cast<unsigned long long>(stats.gpl_pipelines_skipped), stats.link_opt_ms,
            static_cast<unsigned long long>(stats.gpl_states_loaded), stats.wall_ms);
        return stats;
    }

    std::printf("Precompile: scanning game shaders...\n");
    std::fflush(stdout);
    const auto t_scan = std::chrono::steady_clock::now();
    std::vector<ScannedProgram> scanned_programs;
    {
        ScanCollector collector;
        const std::string game_dir_str = game_dir.string();
        if (BbShaderScan::ScanGame(game_dir_str.c_str(), nullptr, CollectProgramVisitor,
                                   &collector) != 0) {
            return stats;
        }
        stats.programs_scanned = collector.programs.size();
        std::sort(collector.programs.begin(), collector.programs.end(),
                  [](const ScannedProgram& a, const ScannedProgram& b) {
                      if (a.hash != b.hash) {
                          return a.hash < b.hash;
                      }
                      return a.orb_type < b.orb_type;
                  });
        collector.programs.erase(
            std::unique(collector.programs.begin(), collector.programs.end(),
                        [](const ScannedProgram& a, const ScannedProgram& b) {
                            return a.hash == b.hash && a.orb_type == b.orb_type;
                        }),
            collector.programs.end());
        if (max_programs != 0 && collector.programs.size() > max_programs) {
            collector.programs.resize(max_programs);
        }
        scanned_programs = std::move(collector.programs);
    }
    PopulateSemanticsFromScanned(scanned_programs);
    if (options.use_spirv_cache && max_programs == 0) {
        SaveSemanticsCache(SemanticsPathBeside(spirv_cache_path), game_dir_stamp);
    }
    stats.scan_ms = BbTime::MillisecondsSince(t_scan);
    stats.ran = true;
    stats.unique_programs = scanned_programs.size();

    if (scanned_programs.empty() || StopRequested(options)) {
        stats.stopped = StopRequested(options);
        stats.wall_ms = BbTime::MillisecondsSince(t_start);
        return stats;
    }

    const u32 num_threads =
        std::min<u32>(options.num_threads != 0 ? options.num_threads : WorkerThreadCount(),
                      static_cast<u32>(scanned_programs.size()));
    std::printf("Precompile: scanned %llu programs (%llu unique) in %.1f ms; compiling SPIR-V%s "
                "on %u thread(s)...\n",
                static_cast<unsigned long long>(stats.programs_scanned),
                static_cast<unsigned long long>(stats.unique_programs), stats.scan_ms,
                options.compile_stage_libraries ? " + stage libs" : "", num_threads);
    std::fflush(stdout);

    std::atomic<size_t> next_index{0};
    std::atomic<size_t> done_index{0};
    std::atomic<u64> frontend_warmed{0};
    std::atomic<u64> ready_eligible{0};
    std::atomic<u64> spirv_compiled{0};
    PreRasterDedupTracker cold_pr_dedup{};
    std::atomic<u64> pre_raster_compiled{0};
    std::atomic<u64> fragment_shader_compiled{0};
    std::atomic<u64> compute_compiled{0};
    std::atomic<u64> gpl_states_compiled{0};
    std::atomic<u64> v2_modules_populated{0};
    std::atomic<u64> failed_programs{0};
    std::atomic<bool> stopped{false};
    std::atomic<u64> lib_compile_ns{0};
    std::mutex spirv_collect_mutex;
    std::vector<SpirvCacheItem> collected_spirv;

    g_bb_precompile_phase.store(2u, std::memory_order_relaxed);
    g_bb_precompile_done.store(0u, std::memory_order_relaxed);
    g_bb_precompile_total.store(static_cast<u32>(scanned_programs.size()),
                                std::memory_order_relaxed);

    const bool trace = bb_env_on("BB_COMPILE_TRACE");
    const bool semantic_locations = SemanticLocationsActive(profile);
    const bool scan_ps_semantics = !semantic_locations && !bb_env_off("BB_GPL_UNIFY_SYNTH") &&
                                   !bb_env_off("BB_GPL_SCAN_PS_SEMANTICS");
    // Collect unique Gnmx VS export semantic -> PARAM out_index maps from game files so PS
    // shaders can precompile shifted interpolant location layouts without runtime discovery.
    std::vector<std::array<u8, 256>> unique_vs_exports;
    if (scan_ps_semantics) {
        std::unordered_set<u64> seen_export_maps;
        for (const ScannedProgram& sp : scanned_programs) {
            if (!sp.has_vs_meta || sp.vs_meta.num_export_semantics == 0u) {
                continue;
            }
            std::array<u8, 256> map{};
            map.fill(0xFFu);
            u64 h = 0xcbf29ce484222325ull;
            for (u32 i = 0; i < sp.vs_meta.num_export_semantics; ++i) {
                const auto& e = sp.vs_meta.export_semantics[i];
                map[e.semantic] = e.out_index;
                h = SplitMix64(h ^ (u64(e.semantic) | (u64(e.out_index) << 8) | (u64(i) << 16)));
            }
            if (seen_export_maps.insert(h).second) {
                unique_vs_exports.push_back(map);
            }
        }
        std::printf("Precompile: extracted %zu unique Gnmx VS export semantic maps\n",
                    unique_vs_exports.size());
        std::fflush(stdout);
    }
    auto worker = [&] {
        LowerWorkerThreadPriority();
        std::vector<SpirvCacheItem> local_spirv;
        for (;;) {
            if (StopRequested(options)) {
                stopped.store(true, std::memory_order_relaxed);
                break;
            }
            const size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
            if (idx >= scanned_programs.size()) {
                break;
            }
            const ScannedProgram& prog = scanned_programs[idx];
            const bool scan_multistage = !bb_env_off("BB_GPL_SCAN_MULTISTAGE");
            const bool is_multistage_vs =
                scan_multistage && (prog.stage == GcnV2::Spirv::Stage::Local ||
                                    prog.stage == GcnV2::Spirv::Stage::Export);
            const bool diag_graphics_stage =
                miss_diag && (prog.stage == GcnV2::Spirv::Stage::Vertex || is_multistage_vs ||
                              prog.stage == GcnV2::Spirv::Stage::Fragment);
            DiagProgramRecord diag_rec{};
            if (diag_graphics_stage) {
                diag_rec.scanned = true;
                diag_rec.compile_spirv_enabled = options.compile_spirv;
                diag_rec.compile_stage_libraries = options.compile_stage_libraries;
                diag_rec.orb_type = prog.orb_type;
                diag_rec.ready_layout_handle = options.ready_layout_handle;
            }
            auto cached =
                V2FrontEndCache::Global().GetOrBuild(prog.hash, prog.stage, 0u, prog.code);
            if (!cached || !cached->front || !cached->front->ok) {
                failed_programs.fetch_add(1, std::memory_order_relaxed);
                if (diag_graphics_stage) {
                    if (cached && cached->front) {
                        diag_rec.refusal_reason =
                            cached->front->detail.empty()
                                ? cached->front->reason
                                : (cached->front->reason + ": " + cached->front->detail);
                    } else {
                        diag_rec.refusal_reason = "frontend_build_failed";
                    }
                    RecordDiagProgram(prog.hash, u32(SwStageOf(prog.stage)), std::move(diag_rec));
                }
                continue;
            }
            if (diag_graphics_stage) {
                diag_rec.frontend_ok = true;
            }
            frontend_warmed.fetch_add(1, std::memory_order_relaxed);
            if (cached->ready_roots_ok || prog.stage == GcnV2::Spirv::Stage::Compute) {
                ready_eligible.fetch_add(1, std::memory_order_relaxed);
            }

            if (!options.compile_spirv) {
                if (diag_graphics_stage) {
                    diag_rec.refusal_reason = "compile_spirv_disabled";
                    RecordDiagProgram(prog.hash, u32(SwStageOf(prog.stage)), std::move(diag_rec));
                }
                continue;
            }
            const bool unify_synth = !bb_env_off("BB_GPL_UNIFY_SYNTH");
            const u32 plan_num_buffers =
                (unify_synth || diag_graphics_stage) ? CountPlanInfoBuffers(cached->front->plan)
                                                     : 0u;
            const BbShaderScan::VsShaderMeta* vs_meta_ptr =
                (unify_synth && prog.has_vs_meta) ? &prog.vs_meta : nullptr;
            const BbShaderScan::PsShaderMeta* ps_meta_ptr =
                (unify_synth && prog.has_ps_meta) ? &prog.ps_meta : nullptr;
            const BbShaderScan::CsShaderMeta* cs_meta_ptr =
                (unify_synth && prog.has_cs_meta) ? &prog.cs_meta : nullptr;
            const u32 active_mrt_mask =
                (prog.stage == GcnV2::Spirv::Stage::Fragment)
                    ? SynthesizeFragmentActiveMrtMask(*cached->front)
                    : 0u;
            const auto fs_color_specs =
                (prog.stage == GcnV2::Spirv::Stage::Fragment)
                    ? BuildFragmentColorSpecVariants(active_mrt_mask, ps_meta_ptr)
                    : std::vector<std::pair<u64, std::optional<ColorSpecArray>>>{};

            auto emit_vs_result = [&](CanonicalStageCompileResult& vres,
                                      const GcnV2::Spirv::ReadyInfo& base_ready_for_hash,
                                      u64& out_sh, u32& out_sg) -> bool {
                if (!vres.ok || vres.spirv.empty() || !vres.vertex_info.has_value()) {
                    return false;
                }
                spirv_compiled.fetch_add(1, std::memory_order_relaxed);
                const auto& mod_ready =
                    BinePs4::StageHashUtil::CanonicalStateWanted() ? vres.ready_info
                                                                   : base_ready_for_hash;
                GcnV2::Spirv::ReadyInfo hash_ready = mod_ready;
                if (unify_synth) {
                    // PipelineCache::ReadyModule hashes flat_only before AnalyzeReadyRootSpans
                    // downgrades unbounded dynamic-BDA roots to flat_only=false.
                    hash_ready.flat_only = base_ready_for_hash.flat_only;
                }
                const u32 ud_mask = ComputeEntryUserDataMask(*cached->front);
                const u64 base_sh = BinePs4::StageHashUtil::VertexStageHash(*vres.vertex_info);
                const u64 sh = ComputeReadyStageStateHash(
                    base_sh, prog.hash, Shader::SwStage::Vertex, vres.subgroup_size, hash_ready,
                    profile.needs_buffer_offsets, vres.float_modes, plan_num_buffers);
                if (trace) {
                    std::printf("Scan trace: pgm=%016llx stage=%u state=%016llx "
                                "base=%016llx fp=%03x\n",
                                static_cast<unsigned long long>(prog.hash), u32(prog.stage),
                                static_cast<unsigned long long>(sh),
                                static_cast<unsigned long long>(base_sh),
                                BinePs4::StageInfoSerdes::PackFloatModeFlags(vres.float_modes));
                }
                out_sh = sh;
                out_sg = vres.subgroup_size;
                bool ready_valid = true;
                if (options.on_ready_module && vres.translation.has_value()) {
                    vres.translation->spirv = std::move(vres.spirv);
                    const int rc = options.on_ready_module(
                        prog.hash, u32(Shader::SwStage::Vertex), sh, vres.subgroup_size, ud_mask,
                        &*vres.vertex_info, nullptr, mod_ready, *vres.translation);
                    vres.spirv = std::move(vres.translation->spirv);
                    if (rc < 0) {
                        ready_valid = false;
                    } else if (rc > 0) {
                        v2_modules_populated.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (!ready_valid) {
                    if (diag_graphics_stage && diag_rec.refusal_reason.empty()) {
                        diag_rec.refusal_reason = "on_ready_module_refused";
                    }
                    return false;
                }
                const bool compile_libs =
                    options.compile_stage_libraries && options.gpl_manager != nullptr;
                bool lib_ok = true;
                if (compile_libs) {
                    const auto t_lib = std::chrono::steady_clock::now();
                    lib_ok = CompileGplStageLibrary(
                        options, prog.hash, GcnV2::Spirv::Stage::Vertex, sh, vres.subgroup_size,
                        false, nullptr, vres.spirv, &cold_pr_dedup);
                    lib_compile_ns.fetch_add(
                        static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             std::chrono::steady_clock::now() - t_lib)
                                             .count()),
                        std::memory_order_relaxed);
                }
                if (lib_ok) {
                    if (compile_libs) {
                        pre_raster_compiled.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (options.use_spirv_cache) {
                        local_spirv.push_back(MakeSpirvCacheEntry(
                            SpirvCacheItem::StageVertex, prog.hash, sh, vres.subgroup_size, false,
                            nullptr, vres.spirv));
                    }
                }
                if (diag_graphics_stage) {
                    DiagVariantRecord dv{};
                    dv.stage_state_hash = sh;
                    dv.stage_gpl_hash = BinePs4::StageHashUtil::StageHash(
                        prog.hash, u32(Shader::SwStage::Vertex), sh);
                    dv.subgroup_size = vres.subgroup_size;
                    dv.num_buffers = plan_num_buffers;
                    dv.stage_lib_compiled = options.compile_stage_libraries && lib_ok;
                    dv.has_stage_info = true;
                    dv.float_modes = vres.float_modes;
                    dv.ready_info = hash_ready;
                    dv.vertex_info = *vres.vertex_info;
                    diag_rec.variants.push_back(std::move(dv));
                }
                return true;
            };

            auto emit_fs_result = [&](CanonicalStageCompileResult& fres,
                                      const GcnV2::Spirv::ReadyInfo& base_ready_for_hash,
                                      u64& out_sh, u32& out_sg) -> bool {
                if (!fres.ok || fres.spirv.empty() || !fres.fragment_info.has_value()) {
                    return false;
                }
                spirv_compiled.fetch_add(1, std::memory_order_relaxed);
                const auto& mod_ready =
                    BinePs4::StageHashUtil::CanonicalStateWanted() ? fres.ready_info
                                                                   : base_ready_for_hash;
                GcnV2::Spirv::ReadyInfo hash_ready = mod_ready;
                if (unify_synth) {
                    hash_ready.flat_only = base_ready_for_hash.flat_only;
                }
                const u32 ud_mask = ComputeEntryUserDataMask(*cached->front);
                const u64 base_sh = BinePs4::StageHashUtil::FragmentStageHash(*fres.fragment_info);
                const u64 sh = ComputeReadyStageStateHash(
                    base_sh, prog.hash, Shader::SwStage::Fragment, fres.subgroup_size, hash_ready,
                    profile.needs_buffer_offsets, fres.float_modes, plan_num_buffers);
                const bool sample_shading =
                    fres.fragment_info->persp_sample || fres.fragment_info->linear_sample;
                if (trace) {
                    std::printf("Scan trace: pgm=%016llx stage=%u state=%016llx "
                                "base=%016llx fp=%03x\n",
                                static_cast<unsigned long long>(prog.hash), u32(prog.stage),
                                static_cast<unsigned long long>(sh),
                                static_cast<unsigned long long>(base_sh),
                                BinePs4::StageInfoSerdes::PackFloatModeFlags(fres.float_modes));
                }
                out_sh = sh;
                out_sg = fres.subgroup_size;
                bool ready_valid = true;
                if (options.on_ready_module && fres.translation.has_value()) {
                    fres.translation->spirv = std::move(fres.spirv);
                    const int rc = options.on_ready_module(
                        prog.hash, u32(Shader::SwStage::Fragment), sh, fres.subgroup_size, ud_mask,
                        nullptr, &*fres.fragment_info, mod_ready, *fres.translation);
                    fres.spirv = std::move(fres.translation->spirv);
                    if (rc < 0) {
                        ready_valid = false;
                    } else if (rc > 0) {
                        v2_modules_populated.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (!ready_valid) {
                    if (diag_graphics_stage && diag_rec.refusal_reason.empty()) {
                        diag_rec.refusal_reason = "on_ready_module_refused";
                    }
                    return false;
                }
                const bool compile_libs =
                    options.compile_stage_libraries && options.gpl_manager != nullptr;
                std::vector<u64> compiled_cspec_hashes;
                bool any_lib_ok = !compile_libs;
                for (const auto& [cspec_hash, cspec_opt] : fs_color_specs) {
                    const ColorSpecArray* spec_ptr = cspec_opt.has_value() ? &*cspec_opt : nullptr;
                    bool lib_ok = true;
                    if (compile_libs) {
                        const auto t_lib = std::chrono::steady_clock::now();
                        lib_ok = CompileGplStageLibrary(options, prog.hash, prog.stage, sh,
                                                        fres.subgroup_size, sample_shading,
                                                        spec_ptr, fres.spirv);
                        lib_compile_ns.fetch_add(
                            static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::steady_clock::now() - t_lib)
                                                 .count()),
                            std::memory_order_relaxed);
                    }
                    if (lib_ok) {
                        any_lib_ok = true;
                        if (compile_libs) {
                            fragment_shader_compiled.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (cspec_hash != 0ULL) {
                            compiled_cspec_hashes.push_back(cspec_hash);
                        }
                        if (options.use_spirv_cache) {
                            local_spirv.push_back(MakeSpirvCacheEntry(
                                SpirvCacheItem::StageFragment, prog.hash, sh, fres.subgroup_size,
                                sample_shading, spec_ptr, fres.spirv));
                        }
                    }
                }
                if (diag_graphics_stage) {
                    DiagVariantRecord dv{};
                    dv.stage_state_hash = sh;
                    dv.stage_gpl_hash = BinePs4::StageHashUtil::StageHash(
                        prog.hash, u32(Shader::SwStage::Fragment), sh);
                    dv.subgroup_size = fres.subgroup_size;
                    dv.num_buffers = plan_num_buffers;
                    dv.sample_shading_enable = sample_shading;
                    dv.stage_lib_compiled = options.compile_stage_libraries && any_lib_ok;
                    dv.has_stage_info = true;
                    dv.float_modes = fres.float_modes;
                    dv.ready_info = hash_ready;
                    dv.fragment_info = *fres.fragment_info;
                    dv.color_spec_hashes = std::move(compiled_cspec_hashes);
                    diag_rec.variants.push_back(std::move(dv));
                }
                return true;
            };

            // 1. Canonical StageInfo synthesis + SPIR-V + GPL library compilation.
            bool has_canonical = false;
            u64 canonical_sh = 0;
            u32 canonical_sg = 0;
            bool has_motion_canonical = false;
            u64 motion_canonical_sh = 0;
            u32 motion_canonical_sg = 0;
            const bool unified_mip_bias = !bb_env_off("BB_V2_READY_MIP_BIAS") &&
                                          !bb_env_off("BB_V2_READY_UNIFIED_MIP_BIAS");
            GcnV2::Spirv::ReadyInfo stage_ready_info = ready_info;
            if (is_multistage_vs) {
                stage_ready_info.multistage = true;
            }
            if (prog.stage == GcnV2::Spirv::Stage::Fragment && unified_mip_bias &&
                std::popcount(active_mrt_mask) >= 5) {
                stage_ready_info.scene_mip_bias = true;
            }
            if (prog.stage == GcnV2::Spirv::Stage::Vertex || is_multistage_vs ||
                prog.stage == GcnV2::Spirv::Stage::Fragment ||
                (prog.stage == GcnV2::Spirv::Stage::Compute && options.compile_compute)) {
                CanonicalStageCompileResult res = TryCompileCanonicalStageSpirv(
                    *cached, profile, stage_ready_info,
                    prog.has_compute_num_thread ? std::optional{prog.compute_num_thread}
                                                : std::nullopt,
                    vs_meta_ptr, ps_meta_ptr, false, cs_meta_ptr);
                if (res.ok && !res.spirv.empty()) {
                    if ((prog.stage == GcnV2::Spirv::Stage::Vertex || is_multistage_vs) &&
                        res.vertex_info.has_value()) {
                        const GcnV2::Spirv::VertexStageInfo base_vs_info = *res.vertex_info;
                        has_canonical =
                            emit_vs_result(res, stage_ready_info, canonical_sh, canonical_sg);
                        // Screen-space / RectList / UI draws (and small-attribute sprite VS)
                        // frequently run with PA_CL_CLIP_CNTL.CLIP_DISABLE = 1.
                        if (prog.stage == GcnV2::Spirv::Stage::Vertex && unify_synth &&
                            !base_vs_info.clip_disabled &&
                            (!cached->has_fetch_shader || base_vs_info.attributes.size() <= 3u)) {
                            CanonicalStageCompileResult cd_res = TryCompileCanonicalStageSpirv(
                                *cached, profile, ready_info, std::nullopt, vs_meta_ptr, nullptr,
                                true);
                            u64 cd_sh = 0;
                            u32 cd_sg = 0;
                            (void)emit_vs_result(cd_res, ready_info, cd_sh, cd_sg);
                        }
                        // Precompile Sint (and Float on <=2-attr VS) variants when an attribute's
                        // IR usage inferred Uint, since fetch shaders may bind Sint or Float/Unorm.
                        if (unify_synth && !base_vs_info.attributes.empty() &&
                            base_vs_info.attributes.size() <= 5u) {
                            bool has_uint_attr = false;
                            for (const auto& attr : base_vs_info.attributes) {
                                if (attr.number_format == Gcn::NumberFormat::Uint) {
                                    has_uint_attr = true;
                                    break;
                                }
                            }
                            if (has_uint_attr) {
                                const u32 ud_mask = ComputeEntryUserDataMask(*cached->front);
                                const auto emit_nfmt_variant = [&](Gcn::NumberFormat alt_nfmt) {
                                    GcnV2::Spirv::VertexStageInfo alt_vs = base_vs_info;
                                    for (auto& attr : alt_vs.attributes) {
                                        if (attr.number_format == Gcn::NumberFormat::Uint) {
                                            attr.number_format = alt_nfmt;
                                        }
                                    }
                                    GcnV2::TranslateOptions v_opts{};
                                    v_opts.subgroup_size = res.subgroup_size;
                                    v_opts.user_data_binding = kUserDataBindingVertex;
                                    v_opts.user_data_vertex = true;
                                    v_opts.buffer_offsets = false;
                                    v_opts.program_hash = prog.hash;
                                    v_opts.sparse_page_shift = profile.sparse_page_shift;
                                    v_opts.ready = &res.ready_info;
                                    v_opts.user_data_mask = ud_mask;
                                    if (BinePs4::StageHashUtil::CanonicalStateWanted()) {
                                        v_opts.float_modes = &res.float_modes;
                                    }
                                    v_opts.vertex = &alt_vs;
                                    v_opts.exports = &alt_vs.exports;
                                    GcnV2::Translation tr = GcnV2::Translate(
                                        *cached->front, GcnV2::Spirv::Stage::Vertex, v_opts);
                                    if (tr.ok && !tr.spirv.empty()) {
                                        CanonicalStageCompileResult vres{};
                                        vres.ok = true;
                                        vres.stage = GcnV2::Spirv::Stage::Vertex;
                                        vres.subgroup_size = res.subgroup_size;
                                        vres.ready_info = res.ready_info;
                                        vres.float_modes = res.float_modes;
                                        vres.vertex_info = alt_vs;
                                        vres.spirv = std::move(tr.spirv);
                                        vres.translation = std::move(tr);
                                        u64 vsh = 0;
                                        u32 vsg = 0;
                                        (void)emit_vs_result(vres, ready_info, vsh, vsg);
                                    }
                                };
                                emit_nfmt_variant(Gcn::NumberFormat::Sint);
                                if (base_vs_info.attributes.size() <= 2u) {
                                    emit_nfmt_variant(Gcn::NumberFormat::Float);
                                }
                            }
                            bool has_zero_w_swz = false;
                            for (const auto& attr : base_vs_info.attributes) {
                                if (attr.swizzle.array[3] == Gcn::CompSwizzle::Zero) {
                                    has_zero_w_swz = true;
                                    break;
                                }
                            }
                            if (has_zero_w_swz) {
                                const u32 ud_mask = ComputeEntryUserDataMask(*cached->front);
                                GcnV2::Spirv::VertexStageInfo alt_vs = base_vs_info;
                                for (auto& attr : alt_vs.attributes) {
                                    if (attr.swizzle.array[3] == Gcn::CompSwizzle::Zero) {
                                        attr.swizzle.array[3] = Gcn::CompSwizzle::Alpha;
                                    }
                                }
                                GcnV2::TranslateOptions v_opts{};
                                v_opts.subgroup_size = res.subgroup_size;
                                v_opts.user_data_binding = kUserDataBindingVertex;
                                v_opts.user_data_vertex = true;
                                v_opts.buffer_offsets = false;
                                v_opts.program_hash = prog.hash;
                                v_opts.sparse_page_shift = profile.sparse_page_shift;
                                v_opts.ready = &res.ready_info;
                                v_opts.user_data_mask = ud_mask;
                                if (BinePs4::StageHashUtil::CanonicalStateWanted()) {
                                    v_opts.float_modes = &res.float_modes;
                                }
                                v_opts.vertex = &alt_vs;
                                v_opts.exports = &alt_vs.exports;
                                GcnV2::Translation tr = GcnV2::Translate(
                                    *cached->front, GcnV2::Spirv::Stage::Vertex, v_opts);
                                if (tr.ok && !tr.spirv.empty()) {
                                    CanonicalStageCompileResult vres{};
                                    vres.ok = true;
                                    vres.stage = GcnV2::Spirv::Stage::Vertex;
                                    vres.subgroup_size = res.subgroup_size;
                                    vres.ready_info = res.ready_info;
                                    vres.float_modes = res.float_modes;
                                    vres.vertex_info = alt_vs;
                                    vres.spirv = std::move(tr.spirv);
                                    vres.translation = std::move(tr);
                                    u64 vsh = 0;
                                    u32 vsg = 0;
                                    (void)emit_vs_result(vres, ready_info, vsh, vsg);
                                }
                            }
                        }
                    } else if (prog.stage == GcnV2::Spirv::Stage::Fragment &&
                               res.fragment_info.has_value()) {
                        has_canonical =
                            emit_fs_result(res, stage_ready_info, canonical_sh, canonical_sg);
                        // Precompile shifted interpolant location layouts derived from Gnmx VS
                        // export semantics + PS input semantics in the game files.
                        if (scan_ps_semantics && ps_meta_ptr != nullptr &&
                            ps_meta_ptr->num_input_semantics > 0u &&
                            res.fragment_info->num_inputs > 0u && !unique_vs_exports.empty()) {
                            const u64 canon_fhash =
                                BinePs4::StageHashUtil::FragmentStageHash(*res.fragment_info);
                            std::array<u64, 24> emitted_fhashes{};
                            u32 emitted_count = 0;
                            const u32 ud_mask = ComputeEntryUserDataMask(*cached->front);
                            for (const auto& vs_map : unique_vs_exports) {
                                if (emitted_count >= emitted_fhashes.size()) {
                                    break;
                                }
                                GcnV2::Spirv::FragmentStageInfo shifted = *res.fragment_info;
                                bool compatible = true;
                                bool changed = false;
                                const u32 n = std::min<u32>(shifted.num_inputs,
                                                            ps_meta_ptr->num_input_semantics);
                                for (u32 i = 0; i < n; ++i) {
                                    const u8 sem = ps_meta_ptr->input_semantics[i].semantic;
                                    const u8 out_idx = vs_map[sem];
                                    if (out_idx == 0xFFu) {
                                        compatible = false;
                                        break;
                                    }
                                    if (shifted.inputs[i].location != out_idx) {
                                        shifted.inputs[i].location = out_idx;
                                        changed = true;
                                    }
                                }
                                if (!compatible || !changed) {
                                    continue;
                                }
                                const u64 fhash =
                                    BinePs4::StageHashUtil::FragmentStageHash(shifted);
                                if (fhash == canon_fhash) {
                                    continue;
                                }
                                bool dup = false;
                                for (u32 k = 0; k < emitted_count; ++k) {
                                    if (emitted_fhashes[k] == fhash) {
                                        dup = true;
                                        break;
                                    }
                                }
                                if (dup) {
                                    continue;
                                }
                                emitted_fhashes[emitted_count++] = fhash;
                                GcnV2::TranslateOptions s_opts{};
                                s_opts.subgroup_size = res.subgroup_size;
                                s_opts.user_data_binding = kUserDataBindingFragment;
                                s_opts.user_data_vertex = false;
                                s_opts.buffer_offsets = false;
                                s_opts.program_hash = prog.hash;
                                s_opts.sparse_page_shift = profile.sparse_page_shift;
                                s_opts.ready = &res.ready_info;
                                s_opts.user_data_mask = ud_mask;
                                if (BinePs4::StageHashUtil::CanonicalStateWanted()) {
                                    s_opts.float_modes = &res.float_modes;
                                }
                                s_opts.fragment = &shifted;
                                s_opts.bindless = false;
                                GcnV2::Translation tr = GcnV2::Translate(
                                    *cached->front, GcnV2::Spirv::Stage::Fragment, s_opts);
                                if (tr.ok && !tr.spirv.empty()) {
                                    CanonicalStageCompileResult sres{};
                                    sres.ok = true;
                                    sres.stage = GcnV2::Spirv::Stage::Fragment;
                                    sres.subgroup_size = res.subgroup_size;
                                    sres.ready_info = res.ready_info;
                                    sres.float_modes = res.float_modes;
                                    sres.fragment_info = shifted;
                                    sres.spirv = std::move(tr.spirv);
                                    sres.translation = std::move(tr);
                                    u64 ssh = 0;
                                    u32 ssg = 0;
                                    (void)emit_fs_result(sres, stage_ready_info, ssh, ssg);
                                    if (CanSynthesizeMotionVariant(
                                            *cached->front, GcnV2::Spirv::Stage::Fragment, nullptr,
                                            &shifted)) {
                                        GcnV2::Spirv::FragmentStageInfo shifted_mot = shifted;
                                        shifted_mot.motion_vectors = true;
                                        GcnV2::Spirv::ReadyInfo mot_ready = res.ready_info;
                                        mot_ready.allow_motion = true;
                                        if (unified_mip_bias &&
                                            std::popcount(active_mrt_mask |
                                                          (1u << Shader::MotionVectors::Output)) >=
                                                5) {
                                            mot_ready.scene_mip_bias = true;
                                        }
                                        GcnV2::TranslateOptions m_opts = s_opts;
                                        m_opts.ready = &mot_ready;
                                        m_opts.fragment = &shifted_mot;
                                        GcnV2::Translation mtr = GcnV2::Translate(
                                            *cached->front, GcnV2::Spirv::Stage::Fragment, m_opts);
                                        if (mtr.ok && !mtr.spirv.empty()) {
                                            CanonicalStageCompileResult mres{};
                                            mres.ok = true;
                                            mres.stage = GcnV2::Spirv::Stage::Fragment;
                                            mres.subgroup_size = res.subgroup_size;
                                            mres.ready_info = mot_ready;
                                            mres.float_modes = res.float_modes;
                                            mres.fragment_info = shifted_mot;
                                            mres.spirv = std::move(mtr.spirv);
                                            mres.translation = std::move(mtr);
                                            u64 msh = 0;
                                            u32 msg = 0;
                                            (void)emit_fs_result(mres, mot_ready, msh, msg);
                                        }
                                    }
                                }
                            }
                        }
                        // Multi-cubemap fragment shaders (e.g. 2-3 reflection probes) may have
                        // unused probe slots bound to a 1x1 2D fallback T# at runtime. Precompile
                        // subset cubemap masks so dummy-2D probe bindings admit Ready and hit GPL.
                        if (unify_synth && bb_env_off("BB_V2_CUBE_DUMMY")) {
                            std::vector<size_t> cube_indices;
                            for (size_t ii = 0; ii < res.fragment_info->images.size(); ++ii) {
                                if (res.fragment_info->images[ii].cube) {
                                    cube_indices.push_back(ii);
                                }
                            }
                            const size_t k = cube_indices.size();
                            if (k >= 2u && k <= 3u) {
                                const u32 ud_mask = ComputeEntryUserDataMask(*cached->front);
                                const u32 full_mask = (1u << k) - 1u;
                                for (u32 mask = 0u; mask < full_mask; ++mask) {
                                    GcnV2::Spirv::FragmentStageInfo sub_fs = *res.fragment_info;
                                    sub_fs.images.clear();
                                    for (size_t ii = 0; ii < res.fragment_info->images.size(); ++ii) {
                                        const auto& img = res.fragment_info->images[ii];
                                        if (!img.cube) {
                                            sub_fs.images.push_back(img);
                                            continue;
                                        }
                                        const auto pos = std::find(cube_indices.begin(),
                                                                   cube_indices.end(), ii);
                                        const u32 bit = u32(pos - cube_indices.begin());
                                        if (((mask >> bit) & 1u) != 0u) {
                                            sub_fs.images.push_back(img);
                                        }
                                    }
                                    GcnV2::TranslateOptions c_opts{};
                                    c_opts.subgroup_size = res.subgroup_size;
                                    c_opts.user_data_binding = kUserDataBindingFragment;
                                    c_opts.user_data_vertex = false;
                                    c_opts.buffer_offsets = false;
                                    c_opts.program_hash = prog.hash;
                                    c_opts.sparse_page_shift = profile.sparse_page_shift;
                                    c_opts.ready = &res.ready_info;
                                    c_opts.user_data_mask = ud_mask;
                                    if (BinePs4::StageHashUtil::CanonicalStateWanted()) {
                                        c_opts.float_modes = &res.float_modes;
                                    }
                                    c_opts.fragment = &sub_fs;
                                    c_opts.bindless = false;
                                    GcnV2::Translation ctr = GcnV2::Translate(
                                        *cached->front, GcnV2::Spirv::Stage::Fragment, c_opts);
                                    if (ctr.ok && !ctr.spirv.empty()) {
                                        CanonicalStageCompileResult cres{};
                                        cres.ok = true;
                                        cres.stage = GcnV2::Spirv::Stage::Fragment;
                                        cres.subgroup_size = res.subgroup_size;
                                        cres.ready_info = res.ready_info;
                                        cres.float_modes = res.float_modes;
                                        cres.fragment_info = sub_fs;
                                        cres.spirv = std::move(ctr.spirv);
                                        cres.translation = std::move(ctr);
                                        u64 csh = 0;
                                        u32 csg = 0;
                                        (void)emit_fs_result(cres, ready_info, csh, csg);
                                        if (CanSynthesizeMotionVariant(
                                                *cached->front, GcnV2::Spirv::Stage::Fragment,
                                                nullptr, &sub_fs)) {
                                            GcnV2::Spirv::FragmentStageInfo sub_mot = sub_fs;
                                            sub_mot.motion_vectors = true;
                                            GcnV2::Spirv::ReadyInfo mot_ready = res.ready_info;
                                            mot_ready.allow_motion = true;
                                            if (unified_mip_bias &&
                                                std::popcount(
                                                    active_mrt_mask |
                                                    (1u << Shader::MotionVectors::Output)) >= 5) {
                                                mot_ready.scene_mip_bias = true;
                                            }
                                            GcnV2::TranslateOptions m_opts = c_opts;
                                            m_opts.ready = &mot_ready;
                                            m_opts.fragment = &sub_mot;
                                            GcnV2::Translation mtr = GcnV2::Translate(
                                                *cached->front, GcnV2::Spirv::Stage::Fragment,
                                                m_opts);
                                            if (mtr.ok && !mtr.spirv.empty()) {
                                                CanonicalStageCompileResult mres{};
                                                mres.ok = true;
                                                mres.stage = GcnV2::Spirv::Stage::Fragment;
                                                mres.subgroup_size = res.subgroup_size;
                                                mres.ready_info = mot_ready;
                                                mres.float_modes = res.float_modes;
                                                mres.fragment_info = sub_mot;
                                                mres.spirv = std::move(mtr.spirv);
                                                mres.translation = std::move(mtr);
                                                u64 msh = 0;
                                                u32 msg = 0;
                                                (void)emit_fs_result(mres, mot_ready, msh, msg);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // 5+ MRT G-buffer fragment shaders switch to scene_mip_bias=true once an
                        // upscaled scene target activates during gameplay. Under
                        // BB_V2_READY_UNIFIED_MIP_BIAS=1 (default), stage_ready_info already has
                        // scene_mip_bias=true so a single FS SPIR-V serves both native and upscaled.
                        if (unify_synth && std::popcount(active_mrt_mask) >= 5 &&
                            !stage_ready_info.scene_mip_bias &&
                            !bb_env_off("BB_V2_READY_MIP_BIAS")) {
                            GcnV2::Spirv::ReadyInfo mip_ready = stage_ready_info;
                            mip_ready.scene_mip_bias = true;
                            CanonicalStageCompileResult mip_res = TryCompileCanonicalStageSpirv(
                                *cached, profile, mip_ready, std::nullopt, nullptr, ps_meta_ptr,
                                false);
                            u64 mip_sh = 0;
                            u32 mip_sg = 0;
                            (void)emit_fs_result(mip_res, mip_ready, mip_sh, mip_sg);
                        }
                    } else if (prog.stage == GcnV2::Spirv::Stage::Compute &&
                               res.compute_info.has_value()) {
                        if (options.compile_compute) {
                            const auto emit_cs_result =
                                [&](const GcnV2::Spirv::ComputeInfo& ci,
                                    GcnV2::Translation& tr, bool is_primary) {
                                    if (!tr.ok || tr.spirv.empty()) {
                                        return;
                                    }
                                    spirv_compiled.fetch_add(1, std::memory_order_relaxed);
                                    const u64 sh = BinePs4::StageHashUtil::ComputeStageHash(
                                        ci, res.subgroup_size,
                                        BinePs4::StageHashUtil::FloatModesHash(ci.float_modes),
                                        std::optional<u64>{0ull}, 0ull);
                                    if (trace) {
                                        std::printf(
                                            "Scan trace: pgm=%016llx stage=%u state=%016llx sg=%u\n",
                                            static_cast<unsigned long long>(prog.hash),
                                            prog.orb_type, static_cast<unsigned long long>(sh),
                                            res.subgroup_size);
                                    }
                                    if (is_primary) {
                                        has_canonical = true;
                                        canonical_sh = sh;
                                        canonical_sg = res.subgroup_size;
                                    }
                                    if (options.on_compute_module) {
                                        const int rc = options.on_compute_module(
                                            prog.hash, sh, res.subgroup_size, ci, tr);
                                        if (rc > 0) {
                                            v2_modules_populated.fetch_add(
                                                1, std::memory_order_relaxed);
                                        }
                                    }
                                    compute_compiled.fetch_add(1, std::memory_order_relaxed);
                                    if (options.use_spirv_cache && !tr.spirv.empty()) {
                                        local_spirv.push_back(MakeSpirvCacheEntry(
                                            SpirvCacheItem::StageCompute, prog.hash, sh,
                                            res.subgroup_size, false, nullptr, tr.spirv));
                                    }
                                };
                            if (res.translation.has_value()) {
                                res.translation->spirv = std::move(res.spirv);
                                emit_cs_result(*res.compute_info, *res.translation, true);
                                res.spirv = std::move(res.translation->spirv);
                            }
                            // Precompile Dim3D / Cube / UInt image variants for generic CS copy/clear
                            // shaders (1-2 image slots) where GCN instructions alone don't pin the
                            // runtime T# dimension (da=1 -> 2DArray/3D/Cube) or texel class (Float/UInt).
                            if (!bb_env_off("BB_V2_COMPUTE_FORMATTED")) {
                                std::vector<u32> img_slots;
                                bool any_arrayed_img = false;
                                for (const auto& r : cached->front->plan.resources) {
                                    if (r.kind == GcnV2::Plan::ResourceKind::Image) {
                                        img_slots.push_back(r.slot);
                                        if ((r.usage & GcnV2::Plan::UsageArray) != 0) {
                                            any_arrayed_img = true;
                                        }
                                    }
                                }
                                if (!img_slots.empty() && img_slots.size() <= 2u) {
                                    const auto try_cs_img_variant =
                                        [&](const std::vector<GcnV2::Spirv::ImageSpecialization>&
                                                specs) {
                                            GcnV2::Spirv::ComputeInfo vci = *res.compute_info;
                                            vci.images = specs;
                                            GcnV2::TranslateOptions vopts{};
                                            vopts.subgroup_size = res.subgroup_size;
                                            vopts.user_data_binding = kUserDataBindingFragment;
                                            vopts.user_data_vertex = false;
                                            vopts.buffer_offsets = true;
                                            vopts.program_hash = prog.hash;
                                            vopts.sparse_page_shift = profile.sparse_page_shift;
                                            vopts.compute = &vci;
                                            vopts.float_modes = &vci.float_modes;
                                            GcnV2::Translation vtr = GcnV2::Translate(
                                                *cached->front, GcnV2::Spirv::Stage::Compute,
                                                vopts);
                                            emit_cs_result(vci, vtr, false);
                                        };
                                    // UInt texel variant for all image slots (Float -> UInt).
                                    if (res.compute_info->images.empty()) {
                                        std::vector<GcnV2::Spirv::ImageSpecialization> uint_specs;
                                        for (u32 s : img_slots) {
                                            GcnV2::Spirv::ImageSpecialization sp{};
                                            sp.slot = s;
                                            sp.dim = GcnV2::Spirv::ImageDim::Dim2D;
                                            sp.sample = GcnV2::Spirv::ImageSampleClass::UInt;
                                            uint_specs.push_back(sp);
                                        }
                                        try_cs_img_variant(uint_specs);
                                    }
                                    // Dim1D, Dim1DArray, Dim3D and Cube variants for single-image CS
                                    // where runtime T# dimension isn't pinned by GCN instructions alone.
                                    if (img_slots.size() == 1u &&
                                        res.compute_info->images.empty()) {
                                        GcnV2::Spirv::ImageSpecialization sp1d{};
                                        sp1d.slot = img_slots[0];
                                        sp1d.dim = GcnV2::Spirv::ImageDim::Dim1D;
                                        try_cs_img_variant({sp1d});
                                        GcnV2::Spirv::ImageSpecialization sp1da = sp1d;
                                        sp1da.arrayed = true;
                                        try_cs_img_variant({sp1da});
                                        GcnV2::Spirv::ImageSpecialization sp3d{};
                                        sp3d.slot = img_slots[0];
                                        sp3d.dim = GcnV2::Spirv::ImageDim::Dim3D;
                                        try_cs_img_variant({sp3d});
                                        if (any_arrayed_img) {
                                            GcnV2::Spirv::ImageSpecialization spcube{};
                                            spcube.slot = img_slots[0];
                                            spcube.dim = GcnV2::Spirv::ImageDim::Dim2D;
                                            spcube.arrayed = true;
                                            spcube.cube = true;
                                            try_cs_img_variant({spcube});
                                        }
                                    } else if (img_slots.size() == 2u &&
                                               res.compute_info->images.empty()) {
                                        for (u32 s : img_slots) {
                                            GcnV2::Spirv::ImageSpecialization sp3d{};
                                            sp3d.slot = s;
                                            sp3d.dim = GcnV2::Spirv::ImageDim::Dim3D;
                                            try_cs_img_variant({sp3d});
                                        }
                                    }
                                } else if (img_slots.empty() && profile.sparse_page_shift != 0u) {
                                    // Precompile paged_buffer_mask combinations for small
                                    // buffer-only CS (<=3 buffer slots) so paged guest-memory
                                    // dispatches hit precompiled SPIR-V without runtime overhead.
                                    std::vector<u32> buf_ordinals;
                                    u32 ordinal = 0;
                                    for (const auto& r : cached->front->plan.resources) {
                                        if (r.kind != GcnV2::Plan::ResourceKind::Buffer &&
                                            r.kind != GcnV2::Plan::ResourceKind::Gds) {
                                            continue;
                                        }
                                        if (r.kind == GcnV2::Plan::ResourceKind::Buffer &&
                                            r.dwords == 4u && ordinal < 64u) {
                                            buf_ordinals.push_back(ordinal);
                                        }
                                        ++ordinal;
                                    }
                                    if (!buf_ordinals.empty() && buf_ordinals.size() <= 3u) {
                                        const u32 combos = 1u << buf_ordinals.size();
                                        for (u32 bits = 1u; bits < combos; ++bits) {
                                            u64 pmask = 0;
                                            for (size_t b = 0; b < buf_ordinals.size(); ++b) {
                                                if ((bits & (1u << b)) != 0u) {
                                                    pmask |= (u64{1} << buf_ordinals[b]);
                                                }
                                            }
                                            GcnV2::Spirv::ComputeInfo vci = *res.compute_info;
                                            vci.paged_buffer_mask = pmask;
                                            GcnV2::TranslateOptions vopts{};
                                            vopts.subgroup_size = res.subgroup_size;
                                            vopts.user_data_binding = kUserDataBindingFragment;
                                            vopts.user_data_vertex = false;
                                            vopts.buffer_offsets = true;
                                            vopts.program_hash = prog.hash;
                                            vopts.sparse_page_shift = profile.sparse_page_shift;
                                            vopts.compute = &vci;
                                            vopts.float_modes = &vci.float_modes;
                                            GcnV2::Translation vtr = GcnV2::Translate(
                                                *cached->front, GcnV2::Spirv::Stage::Compute,
                                                vopts);
                                            emit_cs_result(vci, vtr, false);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 1b. Second canonical motion_vectors=true variant for motion-eligible VS/FS.
                    if (((prog.stage == GcnV2::Spirv::Stage::Vertex && ready_info.allow_motion) ||
                         prog.stage == GcnV2::Spirv::Stage::Fragment) &&
                        CanSynthesizeMotionVariant(
                            *cached->front, prog.stage,
                            res.vertex_info.has_value() ? &*res.vertex_info : nullptr,
                            res.fragment_info.has_value() ? &*res.fragment_info : nullptr)) {
                        GcnV2::Spirv::ReadyInfo motion_ready_info = stage_ready_info;
                        if (prog.stage == GcnV2::Spirv::Stage::Fragment && unified_mip_bias &&
                            std::popcount(active_mrt_mask |
                                          (1u << Shader::MotionVectors::Output)) >= 5) {
                            motion_ready_info.scene_mip_bias = true;
                        }
                        CanonicalStageCompileResult mres = TryCompileCanonicalMotionStageSpirv(
                            *cached, profile, motion_ready_info, vs_meta_ptr, ps_meta_ptr);
                        if (mres.ok && !mres.spirv.empty()) {
                            if (prog.stage == GcnV2::Spirv::Stage::Vertex &&
                                mres.vertex_info.has_value()) {
                                has_motion_canonical = emit_vs_result(
                                    mres, motion_ready_info, motion_canonical_sh,
                                    motion_canonical_sg);
                            } else if (prog.stage == GcnV2::Spirv::Stage::Fragment &&
                                       mres.fragment_info.has_value()) {
                                has_motion_canonical = emit_fs_result(
                                    mres, motion_ready_info, motion_canonical_sh,
                                    motion_canonical_sg);
                                if (unify_synth &&
                                    std::popcount(active_mrt_mask |
                                                  (1u << Shader::MotionVectors::Output)) >= 5 &&
                                    !motion_ready_info.scene_mip_bias &&
                                    !bb_env_off("BB_V2_READY_MIP_BIAS")) {
                                    GcnV2::Spirv::ReadyInfo mip_ready = motion_ready_info;
                                    mip_ready.scene_mip_bias = true;
                                    CanonicalStageCompileResult mip_mres =
                                        TryCompileCanonicalMotionStageSpirv(
                                            *cached, profile, mip_ready, vs_meta_ptr, ps_meta_ptr);
                                    u64 mip_msh = 0;
                                    u32 mip_msg = 0;
                                    (void)emit_fs_result(mip_mres, mip_ready, mip_msh, mip_msg);
                                }
                            }
                        }
                    }
                } else if (diag_graphics_stage) {
                    diag_rec.refusal_reason =
                        res.detail.empty() ? res.reason : (res.reason + ": " + res.detail);
                } else if (trace && prog.stage == GcnV2::Spirv::Stage::Compute) {
                    std::printf("Scan CS refuse: pgm=%016llx reason=%s detail=%s\n",
                                static_cast<unsigned long long>(prog.hash), res.reason.c_str(),
                                res.detail.c_str());
                }
            }

            // 2. Additional observed stage states loaded from gpl_states.bin.
            const auto extra_it = extra_by_program.find(prog.hash);
            if (extra_it != extra_by_program.end()) {
                const u32 ud_mask = ComputeEntryUserDataMask(*cached->front);
                for (const GplStageStateEntry& entry : extra_it->second) {
                    if (StopRequested(options)) {
                        stopped.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (entry.hw_stage != static_cast<u8>(prog.orb_type) &&
                        entry.sw_stage != static_cast<u8>(SwStageOf(prog.stage))) {
                        continue;
                    }
                    const bool entry_has_color_spec =
                        entry.has_color_spec_constants && ShouldUseFragmentColorSpecConstants();
                    if (((has_canonical && entry.stage_state_hash == canonical_sh &&
                          entry.subgroup_size == canonical_sg) ||
                         (has_motion_canonical && entry.stage_state_hash == motion_canonical_sh &&
                          entry.subgroup_size == motion_canonical_sg)) &&
                        !entry_has_color_spec) {
                        continue;
                    }
                    GcnV2::TranslateOptions tr_opts{};
                    tr_opts.subgroup_size = entry.subgroup_size;
                    tr_opts.user_data_binding = GcnV2::Spirv::IsVertexClass(prog.stage)
                                                    ? kUserDataBindingVertex
                                                    : kUserDataBindingFragment;
                    tr_opts.user_data_vertex = GcnV2::Spirv::IsVertexClass(prog.stage);
                    tr_opts.buffer_offsets = profile.needs_buffer_offsets;
                    tr_opts.program_hash = prog.hash;
                    tr_opts.user_data_mask = ud_mask;
                    tr_opts.float_modes = &entry.float_modes;
                    tr_opts.ready =
                        (prog.stage == GcnV2::Spirv::Stage::Compute) ? nullptr : &ready_info;

                    if (entry.has_vertex && GcnV2::Spirv::IsVertexClass(prog.stage)) {
                        tr_opts.vertex = &entry.vertex;
                        tr_opts.exports = &entry.vertex.exports;
                    } else if (entry.has_fragment &&
                               prog.stage == GcnV2::Spirv::Stage::Fragment) {
                        tr_opts.fragment = &entry.fragment;
                        tr_opts.bindless = false;
                    } else if (entry.has_compute &&
                               prog.stage == GcnV2::Spirv::Stage::Compute) {
                        tr_opts.compute = &entry.compute;
                        tr_opts.ready = nullptr;
                    } else {
                        continue;
                    }

                    GcnV2::Translation tr =
                        GcnV2::Translate(*cached->front, prog.stage, tr_opts);
                    if (tr.ok && !tr.spirv.empty()) {
                        gpl_states_compiled.fetch_add(1, std::memory_order_relaxed);
                        if (prog.stage == GcnV2::Spirv::Stage::Vertex && entry.has_vertex) {
                            bool ready_valid = true;
                            if (options.on_ready_module) {
                                const int rc = options.on_ready_module(
                                    prog.hash, u32(Shader::SwStage::Vertex),
                                    entry.stage_state_hash, entry.subgroup_size, ud_mask,
                                    &entry.vertex, nullptr, ready_info, tr);
                                if (rc < 0) {
                                    ready_valid = false;
                                } else if (rc > 0) {
                                    v2_modules_populated.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            if (ready_valid) {
                                bool lib_ok = true;
                                if (options.compile_stage_libraries) {
                                    const auto t_lib = std::chrono::steady_clock::now();
                                    lib_ok = CompileGplStageLibrary(
                                        options, prog.hash, prog.stage, entry.stage_state_hash,
                                        entry.subgroup_size, false, nullptr, tr.spirv,
                                        &cold_pr_dedup);
                                    lib_compile_ns.fetch_add(
                                        static_cast<u64>(
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now() - t_lib)
                                                .count()),
                                        std::memory_order_relaxed);
                                }
                                if (lib_ok) {
                                    if (options.compile_stage_libraries) {
                                        pre_raster_compiled.fetch_add(1,
                                                                      std::memory_order_relaxed);
                                    }
                                    if (options.use_spirv_cache) {
                                        local_spirv.push_back(MakeSpirvCacheEntry(
                                            SpirvCacheItem::StageVertex, prog.hash,
                                            entry.stage_state_hash, entry.subgroup_size, false,
                                            nullptr, tr.spirv));
                                    }
                                }
                            }
                        } else if (prog.stage == GcnV2::Spirv::Stage::Fragment &&
                                   entry.has_fragment) {
                            const auto* spec_ptr =
                                (entry.has_color_spec_constants &&
                                 ShouldUseFragmentColorSpecConstants())
                                    ? &entry.color_spec_constants
                                    : nullptr;
                            const bool sample_shading =
                                entry.fragment.persp_sample || entry.fragment.linear_sample;
                            bool ready_valid = true;
                            if (options.on_ready_module) {
                                const int rc = options.on_ready_module(
                                    prog.hash, u32(Shader::SwStage::Fragment),
                                    entry.stage_state_hash, entry.subgroup_size, ud_mask,
                                    nullptr, &entry.fragment, ready_info, tr);
                                if (rc < 0) {
                                    ready_valid = false;
                                } else if (rc > 0) {
                                    v2_modules_populated.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            if (ready_valid) {
                                bool lib_ok = true;
                                if (options.compile_stage_libraries) {
                                    const auto t_lib = std::chrono::steady_clock::now();
                                    lib_ok = CompileGplStageLibrary(
                                        options, prog.hash, prog.stage, entry.stage_state_hash,
                                        entry.subgroup_size, sample_shading, spec_ptr, tr.spirv);
                                    lib_compile_ns.fetch_add(
                                        static_cast<u64>(
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now() - t_lib)
                                                .count()),
                                        std::memory_order_relaxed);
                                }
                                if (lib_ok) {
                                    if (options.compile_stage_libraries) {
                                        fragment_shader_compiled.fetch_add(
                                            1, std::memory_order_relaxed);
                                    }
                                    if (options.use_spirv_cache) {
                                        local_spirv.push_back(MakeSpirvCacheEntry(
                                            SpirvCacheItem::StageFragment, prog.hash,
                                            entry.stage_state_hash, entry.subgroup_size,
                                            sample_shading, spec_ptr, tr.spirv));
                                    }
                                }
                            }
                        } else if (prog.stage == GcnV2::Spirv::Stage::Compute &&
                                   entry.has_compute) {
                            if (options.compile_compute) {
                                if (options.on_compute_module) {
                                    const int rc = options.on_compute_module(
                                        prog.hash, entry.stage_state_hash, entry.subgroup_size,
                                        entry.compute, tr);
                                    if (rc > 0) {
                                        v2_modules_populated.fetch_add(1,
                                                                       std::memory_order_relaxed);
                                    }
                                }
                                compute_compiled.fetch_add(1, std::memory_order_relaxed);
                                if (options.use_spirv_cache) {
                                    local_spirv.push_back(MakeSpirvCacheEntry(
                                        SpirvCacheItem::StageCompute, prog.hash,
                                        entry.stage_state_hash, entry.subgroup_size, false,
                                        nullptr, tr.spirv));
                                }
                            }
                        }
                    }
                }
            }
            if (diag_graphics_stage) {
                RecordDiagProgram(prog.hash, u32(SwStageOf(prog.stage)), std::move(diag_rec));
            }
            const size_t done = done_index.fetch_add(1, std::memory_order_relaxed) + 1;
            g_bb_precompile_done.fetch_add(1u, std::memory_order_relaxed);
            if (done % 500 == 0 || done == scanned_programs.size()) {
                const unsigned pct =
                    static_cast<unsigned>((done * 100) / scanned_programs.size());
                std::printf("Precompile: SPIR-V%s %zu/%zu (%u%%)\n",
                            options.compile_stage_libraries ? " & stage libs" : "", done,
                            scanned_programs.size(), pct);
                std::fflush(stdout);
            }
        }
        if (!local_spirv.empty()) {
            std::lock_guard lock{spirv_collect_mutex};
            collected_spirv.insert(collected_spirv.end(),
                                   std::make_move_iterator(local_spirv.begin()),
                                   std::make_move_iterator(local_spirv.end()));
        }
    };

    {
        ScopedFossilizeWarmGuard fossilize_guard{
            options, options.fossilize_cache && options.compile_stage_libraries};
        std::vector<std::thread> workers;
        if (num_threads > 1) {
            workers.reserve(num_threads - 1);
            for (u32 worker_id = 1; worker_id < num_threads; ++worker_id) {
                workers.emplace_back(worker);
            }
        }
        worker();
        for (auto& w : workers) {
            w.join();
        }
    }

    stats.frontend_warmed = frontend_warmed.load(std::memory_order_relaxed);
    stats.ready_eligible = ready_eligible.load(std::memory_order_relaxed);
    stats.spirv_compiled = spirv_compiled.load(std::memory_order_relaxed);
    stats.pre_raster_compiled = pre_raster_compiled.load(std::memory_order_relaxed);
    stats.fragment_shader_compiled = fragment_shader_compiled.load(std::memory_order_relaxed);
    stats.compute_compiled = compute_compiled.load(std::memory_order_relaxed);
    stats.gpl_states_compiled = gpl_states_compiled.load(std::memory_order_relaxed);
    stats.v2_modules_populated = v2_modules_populated.load(std::memory_order_relaxed);
    stats.failed_programs = failed_programs.load(std::memory_order_relaxed);
    stats.stopped = stopped.load(std::memory_order_relaxed);
    stats.lib_compile_ms = double(lib_compile_ns.load(std::memory_order_relaxed)) / 1e6;

    u64 spirv_saved = 0;
    if (!stats.stopped && options.use_spirv_cache && max_programs == 0 &&
        !collected_spirv.empty()) {
        if (SpirvCacheSave(spirv_cache_path, cache_key, collected_spirv)) {
            spirv_saved = collected_spirv.size();
        }
    }

    if (!stats.stopped && options.compile_spirv && !collected_spirv.empty()) {
        PrecompileKnownPipelines(options, cache_key, collected_spirv, num_threads, stats);
    }

    std::vector<SpirvCacheItem>().swap(collected_spirv);
    if (!stats.stopped && options.fossilize_cache) {
        if (options.use_spirv_cache && max_programs == 0 && spirv_saved > 0) {
            (void)GplSpirvIndexedCache::Global().Open(spirv_cache_path, cache_key,
                                                      options.spirv_mmap);
        }
        if (options.save_driver_pcache) {
            options.save_driver_pcache();
        }
        if (options.compile_stage_libraries && spirv_saved > 0) {
            stats.driver_warmed =
                SaveDriverWarmedStamp(driver_warmed_path, cache_key, options, spirv_saved);
            GplSpirvIndexedCache::Global().SetDriverWarmed(stats.driver_warmed);
        }
    }

    stats.wall_ms = BbTime::MillisecondsSince(t_start);

    LOG_INFO(Render,
             "ShaderScanner: cache_hit=0, {} programs scanned ({} unique, scan {:.1f} ms), "
             "{} FrontEnd warmed ({} Ready-eligible), {} SPIR-V compiled "
             "(VS PreRaster: {}, PS Fragment: {}, CS: {}, lib {} CPU {:.1f} ms), "
             "v2_modules populated {}, gpl_states.bin loaded {} (compiled {}), "
             "gpl_pipelines: {}/{} LTO-linked ({:.1f} ms), "
             "gpl_spirv_cache saved {} in {:.1f} ms{}",
             stats.programs_scanned, stats.unique_programs, stats.scan_ms, stats.frontend_warmed,
             stats.ready_eligible, stats.spirv_compiled, stats.pre_raster_compiled,
             stats.fragment_shader_compiled, stats.compute_compiled,
             options.compile_stage_libraries ? "on" : "off", stats.lib_compile_ms,
             stats.v2_modules_populated, stats.gpl_states_loaded, stats.gpl_states_compiled,
             stats.gpl_pipelines_compiled, stats.gpl_pipelines_loaded, stats.link_opt_ms,
             spirv_saved, stats.wall_ms, stats.stopped ? " [stopped]" : "");
    std::printf(
        "ShaderScanner: cache_hit=0, %llu programs scanned (%llu unique, scan %.1f ms), "
        "%llu FrontEnd warmed (%llu Ready-eligible), %llu SPIR-V compiled "
        "(VS PreRaster: %llu, PS Fragment: %llu, CS: %llu, lib %s CPU %.1f ms), "
        "v2_modules populated %llu, gpl_states.bin loaded %llu (compiled %llu), "
        "gpl_pipelines: %llu/%llu LTO-linked (%.1f ms), "
        "gpl_spirv_cache saved %llu in %.1f ms%s\n",
        static_cast<unsigned long long>(stats.programs_scanned),
        static_cast<unsigned long long>(stats.unique_programs), stats.scan_ms,
        static_cast<unsigned long long>(stats.frontend_warmed),
        static_cast<unsigned long long>(stats.ready_eligible),
        static_cast<unsigned long long>(stats.spirv_compiled),
        static_cast<unsigned long long>(stats.pre_raster_compiled),
        static_cast<unsigned long long>(stats.fragment_shader_compiled),
        static_cast<unsigned long long>(stats.compute_compiled),
        options.compile_stage_libraries ? "on" : "off", stats.lib_compile_ms,
        static_cast<unsigned long long>(stats.v2_modules_populated),
        static_cast<unsigned long long>(stats.gpl_states_loaded),
        static_cast<unsigned long long>(stats.gpl_states_compiled),
        static_cast<unsigned long long>(stats.gpl_pipelines_compiled),
        static_cast<unsigned long long>(stats.gpl_pipelines_loaded), stats.link_opt_ms,
        static_cast<unsigned long long>(spirv_saved), stats.wall_ms,
        stats.stopped ? " [stopped]" : "");

    return stats;
}

void ShaderScanner::WarmStageLibraries(const PrecompileOptions& options,
                                         std::vector<SpirvCacheItem> items) {
    if (items.empty() || !options.compile_spirv) {
        return;
    }
    const bool miss_diag = bb_env_on("BB_GPL_MISS_DIAG") != 0;
    struct WarmProgressGuard {
        WarmProgressGuard() {
            g_diag_precompile_in_progress.fetch_add(1u, std::memory_order_acq_rel);
        }
        ~WarmProgressGuard() {
            g_diag_precompile_in_progress.fetch_sub(1u, std::memory_order_acq_rel);
        }
    } warm_guard;
    const u32 num_threads = std::min<u32>(
        options.num_threads != 0 ? options.num_threads : 1u, static_cast<u32>(items.size()));
    std::atomic<size_t> next_index{0};
    auto worker = [&] {
        LowerWorkerThreadPriority();
        for (;;) {
            if (StopRequested(options)) {
                break;
            }
            const size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
            if (idx >= items.size()) {
                break;
            }
            const SpirvCacheItem& e = items[idx];
            if (e.stage == SpirvCacheItem::StageCompute) {
                continue;
            }
            const auto stage = (e.stage == SpirvCacheItem::StageVertex)
                                   ? GcnV2::Spirv::Stage::Vertex
                                   : GcnV2::Spirv::Stage::Fragment;
            const auto* spec_ptr =
                (e.has_spec_constants &&
                 (stage != GcnV2::Spirv::Stage::Fragment || ShouldUseFragmentColorSpecConstants()))
                    ? &e.spec_values
                    : nullptr;
            if (CompileGplStageLibrary(options, e.pgm_hash, stage, e.stage_state_hash,
                                       e.subgroup_size, e.sample_shading_enable, spec_ptr,
                                       e.spirv) &&
                miss_diag) {
                const u32 sw = (stage == GcnV2::Spirv::Stage::Vertex)
                                   ? u32(Shader::SwStage::Vertex)
                                   : u32(Shader::SwStage::Fragment);
                u64 csh = 0;
                if (stage == GcnV2::Spirv::Stage::Fragment && ShouldUseFragmentColorSpecConstants() && BinePs4::Ready() &&
                    BinePs4::Ready()->gpl_hash_color_spec) {
                    const auto def_specs = IdentityColorSpecConstants();
                    csh = BinePs4::Ready()->gpl_hash_color_spec(
                        spec_ptr ? spec_ptr->data() : def_specs.data());
                }
                MarkDiagWarmLibCompiled(e.pgm_hash, sw, e.stage_state_hash, csh);
            }
        }
    };
    std::vector<std::thread> workers;
    if (num_threads > 1) {
        workers.reserve(num_threads - 1);
        for (u32 i = 1; i < num_threads; ++i) {
            workers.emplace_back(worker);
        }
    }
    worker();
    for (auto& w : workers) {
        w.join();
    }
    std::vector<SpirvCacheItem>().swap(items);
#ifdef __GLIBC__
    if (bb_env_off("BB_PRECOMPILE_HEAP_TRIM") == 0) {
        (void)malloc_trim(0);
    }
#endif
}

bool ShaderScanner::HasCompletedPrecompile() noexcept {
    return g_diag_precompile_completed.load(std::memory_order_acquire);
}

bool ShaderScanner::IsPrecompileInProgress() noexcept {
    return g_diag_precompile_in_progress.load(std::memory_order_acquire) != 0u;
}

bool ShaderScanner::LookupDiagProgram(u64 pgm_hash, u32 sw_stage, DiagProgramRecord& out) {
    std::lock_guard lock{g_diag_mutex};
    const auto it = g_diag_records.find(DiagKey{pgm_hash, sw_stage});
    if (it == g_diag_records.end()) {
        out = {};
        return false;
    }
    out = it->second;
    return true;
}

void ShaderScanner::ResetDiagRecords() {
    std::lock_guard lock{g_diag_mutex};
    g_diag_records.clear();
    g_diag_precompile_completed.store(false, std::memory_order_release);
}

bool ShaderScanner::SemanticLocationsActive(u32 max_vertex_output_components,
                                            u32 max_fragment_input_components) noexcept {
    return !bb_env_off("BB_V2_SEMANTIC_LOCATIONS") &&
           max_vertex_output_components >= 128u &&
           max_fragment_input_components >= 128u;
}

bool ShaderScanner::SemanticLocationsActive(const Shader::Profile& profile) noexcept {
    return SemanticLocationsActive(profile.max_vertex_output_components,
                                   profile.max_fragment_input_components);
}

std::optional<ShaderScanner::VsSemanticLookup> ShaderScanner::LookupVsSemanticMap(u64 pgm_hash) {
    std::lock_guard lock{g_sem_mutex};
    const auto it = g_vs_semantics.find(pgm_hash);
    if (it == g_vs_semantics.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<ShaderScanner::PsSemanticLookup> ShaderScanner::LookupPsSemanticMap(u64 pgm_hash) {
    std::lock_guard lock{g_sem_mutex};
    const auto it = g_ps_semantics.find(pgm_hash);
    if (it == g_ps_semantics.end()) {
        return std::nullopt;
    }
    return it->second;
}

void ShaderScanner::SetSemanticsForTest(u64 vs_hash, const VsSemanticLookup* vs_map,
                                        u64 ps_hash, const PsSemanticLookup* ps_map) {
    std::lock_guard lock{g_sem_mutex};
    if (vs_hash != 0ull) {
        if (vs_map != nullptr) {
            g_vs_semantics[vs_hash] = *vs_map;
        } else {
            g_vs_semantics.erase(vs_hash);
        }
    }
    if (ps_hash != 0ull) {
        if (ps_map != nullptr) {
            g_ps_semantics[ps_hash] = *ps_map;
        } else {
            g_ps_semantics.erase(ps_hash);
        }
    }
}

void ShaderScanner::ClearSemanticsForTest() {
    std::lock_guard lock{g_sem_mutex};
    g_vs_semantics.clear();
    g_ps_semantics.clear();
}

} // namespace Vulkan::ShaderV2
