// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_scanner.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"
#include "render/gpl_state_cache.h"
#include "render/shader_scan.h"
#include "render/stage_state_hash.h"
#include "render/v2_frontend_cache.h"
#include "render/v2_stage_synth.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/spirv/spirv.h"

namespace Vulkan::ShaderV2 {

namespace {

u64 SplitMix64(u64 x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::optional<GcnV2::Spirv::Stage> MapOrbShdrStage(u32 orb_type) noexcept {
    switch (orb_type) {
    case 0:
        return GcnV2::Spirv::Stage::Fragment;
    case 1:
        return GcnV2::Spirv::Stage::Vertex;
    case 2:
        return GcnV2::Spirv::Stage::Export;
    case 3:
        return GcnV2::Spirv::Stage::Local;
    case 4:
        return GcnV2::Spirv::Stage::Compute;
    case 5:
        return GcnV2::Spirv::Stage::Geometry;
    case 7:
        return GcnV2::Spirv::Stage::Hull;
    case 8:
        return GcnV2::Spirv::Stage::Domain;
    default:
        return std::nullopt;
    }
}

Shader::SwStage SwStageOf(GcnV2::Spirv::Stage stage) noexcept {
    switch (stage) {
    case GcnV2::Spirv::Stage::Fragment:
        return Shader::SwStage::Fragment;
    case GcnV2::Spirv::Stage::Compute:
        return Shader::SwStage::Compute;
    case GcnV2::Spirv::Stage::Geometry:
        return Shader::SwStage::Geometry;
    case GcnV2::Spirv::Stage::Hull:
        return Shader::SwStage::TessellationControl;
    case GcnV2::Spirv::Stage::Domain:
        return Shader::SwStage::TessellationEval;
    case GcnV2::Spirv::Stage::Vertex:
    case GcnV2::Spirv::Stage::Export:
    case GcnV2::Spirv::Stage::Local:
    default:
        return Shader::SwStage::Vertex;
    }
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

bool CompileGplStageLibrary(const PrecompileOptions& opts, u64 pgm_hash,
                            GcnV2::Spirv::Stage stage, u64 stage_state_hash, u32 subgroup_size,
                            bool sample_shading_enable,
                            const std::array<u32, Shader::AbiV2::SpecConstantCount>* spec_values,
                            std::span<const u32> spirv) {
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
        return ready_ops->gpl_create_pre_raster(
                   opts.gpl_manager, opts.device_handle, opts.ready_layout_handle,
                   opts.pipeline_cache_handle, vs_hash, subgroup_size, spirv.data(),
                   u64(spirv.size())) != 0;
    }

    const auto default_specs = IdentityColorSpecConstants();
    const auto& active_specs = spec_values != nullptr ? *spec_values : default_specs;
    const u64 fs_hash = BinePs4::StageHashUtil::StageHash(
        pgm_hash, u32(Shader::SwStage::Fragment), stage_state_hash);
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

struct SpirvCacheItem {
    static constexpr u8 StageFragment = 0;
    static constexpr u8 StageVertex = 1;

    u8 stage = StageFragment;
    bool sample_shading_enable = false;
    bool has_spec_constants = false;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 64;
    std::array<u32, Shader::AbiV2::SpecConstantCount> spec_values{};
    std::vector<u32> spirv;
};

SpirvCacheItem MakeSpirvCacheEntry(
    u8 stage, u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size, bool sample_shading_enable,
    const std::array<u32, Shader::AbiV2::SpecConstantCount>* spec_values,
    std::span<const u32> spirv) {
    SpirvCacheItem entry{};
    entry.stage = stage;
    entry.sample_shading_enable = sample_shading_enable;
    entry.has_spec_constants = spec_values != nullptr;
    entry.pgm_hash = pgm_hash;
    entry.stage_state_hash = stage_state_hash;
    entry.subgroup_size = subgroup_size;
    if (spec_values != nullptr) {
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
        item.stage = stage;
        item.sample_shading_enable = (sample_shading_enable != 0);
        item.has_spec_constants = (has_spec_constants != 0);
        item.pgm_hash = pgm_hash;
        item.stage_state_hash = stage_state_hash;
        item.subgroup_size = subgroup_size;
        if (spec56 != nullptr) {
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
    return std::clamp(def, 1u, 12u);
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
    const GcnV2::Spirv::ReadyInfo ready_info = MakeCanonicalReadyInfo(profile);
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

PrecompileStats ShaderScanner::RunStartupPrecompile(const PrecompileOptions& options) {
    PrecompileStats stats{};
    const auto t_start = std::chrono::steady_clock::now();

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
    const GcnV2::Spirv::ReadyInfo ready_info = MakeCanonicalReadyInfo(profile);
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

    // Warm start: load precompiled SPIR-V from gpl_spirv_cache.bin without ScanGame/V2FrontEnd.
    std::vector<SpirvCacheItem> cached_spirv;
    if (options.use_spirv_cache && max_programs == 0 &&
        SpirvCacheLoad(spirv_cache_path, cache_key, cached_spirv)) {
        stats.ran = true;
        stats.cache_hit = true;
        stats.spirv_cache_loaded = cached_spirv.size();

        if (!cached_spirv.empty() && options.compile_spirv) {
            const u32 num_threads = std::min<u32>(
                options.num_threads != 0 ? options.num_threads : WorkerThreadCount(),
                static_cast<u32>(cached_spirv.size()));
            std::atomic<size_t> next_index{0};
            std::atomic<u64> pre_raster_compiled{0};
            std::atomic<u64> fragment_shader_compiled{0};
            std::atomic<bool> stopped{false};

            auto warm_worker = [&] {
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
                    const auto stage = (e.stage == SpirvCacheItem::StageVertex)
                                           ? GcnV2::Spirv::Stage::Vertex
                                           : GcnV2::Spirv::Stage::Fragment;
                    const auto* spec_ptr = e.has_spec_constants ? &e.spec_values : nullptr;
                    if (CompileGplStageLibrary(options, e.pgm_hash, stage, e.stage_state_hash,
                                               e.subgroup_size, e.sample_shading_enable, spec_ptr,
                                               e.spirv)) {
                        if (stage == GcnV2::Spirv::Stage::Vertex) {
                            pre_raster_compiled.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            fragment_shader_compiled.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            };

            std::vector<std::thread> pool;
            pool.reserve(num_threads > 0 ? num_threads - 1 : 0);
            for (u32 t = 1; t < num_threads; ++t) {
                pool.emplace_back(warm_worker);
            }
            warm_worker();
            for (auto& t : pool) {
                t.join();
            }

            stats.pre_raster_compiled = pre_raster_compiled.load(std::memory_order_relaxed);
            stats.fragment_shader_compiled =
                fragment_shader_compiled.load(std::memory_order_relaxed);
            stats.stopped = stopped.load(std::memory_order_relaxed);
        }

        stats.wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
                .count();
        LOG_INFO(Render,
                 "ShaderScanner: cache_hit=1, loaded {} entries from gpl_spirv_cache.bin "
                 "(VS PreRaster: {}, PS Fragment: {}), gpl_states.bin loaded {} in {:.1f} ms",
                 stats.spirv_cache_loaded, stats.pre_raster_compiled,
                 stats.fragment_shader_compiled, stats.gpl_states_loaded, stats.wall_ms);
        std::printf(
            "ShaderScanner: cache_hit=1, loaded %llu entries from gpl_spirv_cache.bin "
            "(VS PreRaster: %llu, PS Fragment: %llu), gpl_states.bin loaded %llu in %.1f ms\n",
            static_cast<unsigned long long>(stats.spirv_cache_loaded),
            static_cast<unsigned long long>(stats.pre_raster_compiled),
            static_cast<unsigned long long>(stats.fragment_shader_compiled),
            static_cast<unsigned long long>(stats.gpl_states_loaded), stats.wall_ms);
        return stats;
    }

    std::vector<ScannedProgram> scanned_programs;
    {
        ScanCollector collector;
        const std::string game_dir_str = game_dir.string();
        if (BbShaderScan::ScanGame(game_dir_str.c_str(), nullptr, CollectProgramVisitor,
                                   &collector) != 0) {
            return stats;
        }
        std::sort(collector.programs.begin(), collector.programs.end(),
                  [](const ScannedProgram& a, const ScannedProgram& b) {
                      return a.hash < b.hash;
                  });
        if (max_programs != 0 && collector.programs.size() > max_programs) {
            collector.programs.resize(max_programs);
        }
        scanned_programs = std::move(collector.programs);
    }

    stats.ran = true;
    stats.programs_scanned = scanned_programs.size();

    if (scanned_programs.empty() || StopRequested(options)) {
        stats.stopped = StopRequested(options);
        stats.wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
                .count();
        return stats;
    }

    const u32 num_threads =
        std::min<u32>(options.num_threads != 0 ? options.num_threads : WorkerThreadCount(),
                      static_cast<u32>(scanned_programs.size()));

    std::atomic<size_t> next_index{0};
    std::atomic<u64> frontend_warmed{0};
    std::atomic<u64> ready_eligible{0};
    std::atomic<u64> spirv_compiled{0};
    std::atomic<u64> pre_raster_compiled{0};
    std::atomic<u64> fragment_shader_compiled{0};
    std::atomic<u64> compute_compiled{0};
    std::atomic<u64> gpl_states_compiled{0};
    std::atomic<u64> failed_programs{0};
    std::atomic<bool> stopped{false};
    std::mutex spirv_collect_mutex;
    std::vector<SpirvCacheItem> collected_spirv;

    auto worker = [&] {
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
            auto cached =
                V2FrontEndCache::Global().GetOrBuild(prog.hash, prog.stage, 0u, prog.code);
            if (!cached || !cached->front || !cached->front->ok) {
                failed_programs.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            frontend_warmed.fetch_add(1, std::memory_order_relaxed);
            if (cached->ready_roots_ok || prog.stage == GcnV2::Spirv::Stage::Compute) {
                ready_eligible.fetch_add(1, std::memory_order_relaxed);
            }

            if (!options.compile_spirv) {
                continue;
            }

            // 1. Canonical StageInfo synthesis + SPIR-V + GPL library compilation.
            if (prog.stage == GcnV2::Spirv::Stage::Vertex ||
                prog.stage == GcnV2::Spirv::Stage::Fragment ||
                prog.stage == GcnV2::Spirv::Stage::Compute) {
                const CanonicalStageCompileResult res =
                    TryCompileCanonicalStageSpirv(*cached, profile, ready_info);
                if (res.ok && !res.spirv.empty()) {
                    spirv_compiled.fetch_add(1, std::memory_order_relaxed);
                    if (prog.stage == GcnV2::Spirv::Stage::Vertex && res.vertex_info.has_value()) {
                        const u64 sh = BinePs4::StageHashUtil::VertexStageHash(*res.vertex_info);
                        if (CompileGplStageLibrary(options, prog.hash, prog.stage, sh,
                                                   res.subgroup_size, false, nullptr, res.spirv)) {
                            pre_raster_compiled.fetch_add(1, std::memory_order_relaxed);
                            if (options.use_spirv_cache) {
                                local_spirv.push_back(MakeSpirvCacheEntry(
                                    SpirvCacheItem::StageVertex, prog.hash, sh,
                                    res.subgroup_size, false, nullptr, res.spirv));
                            }
                        }
                    } else if (prog.stage == GcnV2::Spirv::Stage::Fragment &&
                               res.fragment_info.has_value()) {
                        const u64 sh = BinePs4::StageHashUtil::FragmentStageHash(*res.fragment_info);
                        const bool sample_shading =
                            res.fragment_info->persp_sample || res.fragment_info->linear_sample;
                        if (CompileGplStageLibrary(options, prog.hash, prog.stage, sh,
                                                   res.subgroup_size, sample_shading, nullptr,
                                                   res.spirv)) {
                            fragment_shader_compiled.fetch_add(1, std::memory_order_relaxed);
                            if (options.use_spirv_cache) {
                                local_spirv.push_back(MakeSpirvCacheEntry(
                                    SpirvCacheItem::StageFragment, prog.hash, sh,
                                    res.subgroup_size, sample_shading, nullptr, res.spirv));
                            }
                        }
                    } else if (prog.stage == GcnV2::Spirv::Stage::Compute) {
                        compute_compiled.fetch_add(1, std::memory_order_relaxed);
                    }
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
                        tr_opts.bindless = ready_info.allow_images;
                    } else if (entry.has_compute &&
                               prog.stage == GcnV2::Spirv::Stage::Compute) {
                        tr_opts.compute = &entry.compute;
                        tr_opts.ready = nullptr;
                    } else {
                        continue;
                    }

                    const GcnV2::Translation tr =
                        GcnV2::Translate(*cached->front, prog.stage, tr_opts);
                    if (tr.ok && !tr.spirv.empty()) {
                        gpl_states_compiled.fetch_add(1, std::memory_order_relaxed);
                        if (prog.stage == GcnV2::Spirv::Stage::Vertex && entry.has_vertex) {
                            if (CompileGplStageLibrary(options, prog.hash, prog.stage,
                                                       entry.stage_state_hash, entry.subgroup_size,
                                                       false, nullptr, tr.spirv)) {
                                pre_raster_compiled.fetch_add(1, std::memory_order_relaxed);
                                if (options.use_spirv_cache) {
                                    local_spirv.push_back(MakeSpirvCacheEntry(
                                        SpirvCacheItem::StageVertex, prog.hash,
                                        entry.stage_state_hash, entry.subgroup_size, false, nullptr,
                                        tr.spirv));
                                }
                            }
                        } else if (prog.stage == GcnV2::Spirv::Stage::Fragment &&
                                   entry.has_fragment) {
                            const auto* spec_ptr = entry.has_color_spec_constants
                                                       ? &entry.color_spec_constants
                                                       : nullptr;
                            const bool sample_shading =
                                entry.fragment.persp_sample || entry.fragment.linear_sample;
                            if (CompileGplStageLibrary(options, prog.hash, prog.stage,
                                                       entry.stage_state_hash, entry.subgroup_size,
                                                       sample_shading, spec_ptr, tr.spirv)) {
                                fragment_shader_compiled.fetch_add(1, std::memory_order_relaxed);
                                if (options.use_spirv_cache) {
                                    local_spirv.push_back(MakeSpirvCacheEntry(
                                        SpirvCacheItem::StageFragment, prog.hash,
                                        entry.stage_state_hash, entry.subgroup_size, sample_shading,
                                        spec_ptr, tr.spirv));
                                }
                            }
                        } else if (prog.stage == GcnV2::Spirv::Stage::Compute) {
                            compute_compiled.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
        if (!local_spirv.empty()) {
            std::lock_guard lock{spirv_collect_mutex};
            collected_spirv.insert(collected_spirv.end(),
                                   std::make_move_iterator(local_spirv.begin()),
                                   std::make_move_iterator(local_spirv.end()));
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(num_threads > 0 ? num_threads - 1 : 0);
    for (u32 t = 1; t < num_threads; ++t) {
        pool.emplace_back(worker);
    }
    worker();
    for (auto& t : pool) {
        t.join();
    }

    stats.frontend_warmed = frontend_warmed.load(std::memory_order_relaxed);
    stats.ready_eligible = ready_eligible.load(std::memory_order_relaxed);
    stats.spirv_compiled = spirv_compiled.load(std::memory_order_relaxed);
    stats.pre_raster_compiled = pre_raster_compiled.load(std::memory_order_relaxed);
    stats.fragment_shader_compiled = fragment_shader_compiled.load(std::memory_order_relaxed);
    stats.compute_compiled = compute_compiled.load(std::memory_order_relaxed);
    stats.gpl_states_compiled = gpl_states_compiled.load(std::memory_order_relaxed);
    stats.failed_programs = failed_programs.load(std::memory_order_relaxed);
    stats.stopped = stopped.load(std::memory_order_relaxed);

    u64 spirv_saved = 0;
    if (!stats.stopped && options.use_spirv_cache && max_programs == 0 &&
        !collected_spirv.empty()) {
        if (SpirvCacheSave(spirv_cache_path, cache_key, collected_spirv)) {
            spirv_saved = collected_spirv.size();
        }
    }

    stats.wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();

    LOG_INFO(Render,
             "ShaderScanner: cache_hit=0, {} programs scanned, {} FrontEnd warmed ({} Ready-eligible), "
             "{} SPIR-V compiled (VS PreRaster: {}, PS Fragment: {}, CS: {}), "
             "gpl_states.bin loaded {} (compiled {}), gpl_spirv_cache saved {} in {:.1f} ms{}",
             stats.programs_scanned, stats.frontend_warmed, stats.ready_eligible,
             stats.spirv_compiled, stats.pre_raster_compiled, stats.fragment_shader_compiled,
             stats.compute_compiled, stats.gpl_states_loaded, stats.gpl_states_compiled,
             spirv_saved, stats.wall_ms, stats.stopped ? " [stopped]" : "");
    std::printf("ShaderScanner: cache_hit=0, %zu programs scanned, %llu FrontEnd warmed (%llu Ready-eligible), "
                "%llu SPIR-V compiled (VS PreRaster: %llu, PS Fragment: %llu, CS: %llu), "
                "gpl_states.bin loaded %llu (compiled %llu), gpl_spirv_cache saved %llu in %.1f ms%s\n",
                stats.programs_scanned, static_cast<unsigned long long>(stats.frontend_warmed),
                static_cast<unsigned long long>(stats.ready_eligible),
                static_cast<unsigned long long>(stats.spirv_compiled),
                static_cast<unsigned long long>(stats.pre_raster_compiled),
                static_cast<unsigned long long>(stats.fragment_shader_compiled),
                static_cast<unsigned long long>(stats.compute_compiled),
                static_cast<unsigned long long>(stats.gpl_states_loaded),
                static_cast<unsigned long long>(stats.gpl_states_compiled),
                static_cast<unsigned long long>(spirv_saved), stats.wall_ms,
                stats.stopped ? " [stopped]" : "");

    return stats;
}

} // namespace Vulkan::ShaderV2
