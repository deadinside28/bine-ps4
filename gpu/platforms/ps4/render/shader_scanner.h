// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: unified, game-agnostic startup shader scanner and parallel GPL precompiler.
// Uses BbShaderScan to discover all GCN OrbShdr programs in the game's files, warms
// V2FrontEndCache across worker threads (BB_IMPORT_THREADS), synthesizes canonical StageInfo
// via v2_stage_synth + loads observed states from gpl_states.bin, and compiles standalone
// PreRaster (VS) / FragmentShader (PS) GPL libraries and CS SPIR-V modules into driver.pcache.
#pragma once

#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "platform/ps4_core_api.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/spirv/spirv.h"

namespace Shader {
struct Profile;
} // namespace Shader

namespace Vulkan::ShaderV2 {

/// Atomic startup precompilation progress counters observed by BbOverlay (~30 Hz UI loop).
extern std::atomic<bool> g_bb_precompile_active;
extern std::atomic<u32> g_bb_precompile_phase;
extern std::atomic<u32> g_bb_precompile_done;
extern std::atomic<u32> g_bb_precompile_total;

struct SpirvCacheItem {
    static constexpr u8 StageFragment = 0;
    static constexpr u8 StageVertex = 1;
    static constexpr u8 StageCompute = 2;

    u8 stage = StageFragment;
    bool sample_shading_enable = false;
    bool has_spec_constants = false;
    u64 pgm_hash = 0;
    u64 stage_state_hash = 0;
    u32 subgroup_size = 64;
    std::array<u32, Shader::AbiV2::SpecConstantCount> spec_values{};
    std::vector<u32> spirv;
};

struct PrecompileOptions {
    /// Game root directory to scan. If empty, resolved via ResolveGameDirectory().
    std::filesystem::path game_dir;
    /// Path to `gpl_states.bin`. If empty, uses GplStateCache::DefaultPath().
    std::filesystem::path gpl_states_path;
    /// Path to `gpl_spirv_cache.bin`. If empty, uses GplSpirvCache::DefaultPath().
    std::filesystem::path gpl_spirv_cache_path;
    /// Optional cooperative cancellation flag checked on every loop iteration.
    std::atomic<bool>* stop_requested = nullptr;
    /// Target GPU shader profile (required for StageInfo synthesis and ReadyInfo).
    const Shader::Profile* profile = nullptr;
    /// Optional runtime ReadyInfo override (when has_ready_info is true, matches runtime keys).
    GcnV2::Spirv::ReadyInfo ready_info{};
    bool has_ready_info = false;
    /// Optional opaque GplManager pointer. When non-null and supported, VS/PS GPL libraries are compiled.
    void* gpl_manager = nullptr;
    bool eds3_pre_raster = false;
    /// Optional opaque Vulkan handles (VkDevice, V2Ready::PipelineLayout(), VkPipelineCache).
    u64 device_handle = 0;
    u64 ready_layout_handle = 0;
    u64 pipeline_cache_handle = 0;
    /// Maximum number of unique programs to process (0 = use BB_SHADER_PRECOMPILE_MAX or unlimited).
    u32 max_programs = 0;
    /// Worker thread count (0 = use BB_IMPORT_THREADS or min(hw_concurrency - 1, 12)).
    u32 num_threads = 0;
    /// When true, synthesizes StageInfo and compiles SPIR-V (+ GPL libraries if available).
    bool compile_spirv = true;
    /// When true (BB_SHADER_PRECOMPILE_LIBS=1), also creates a GPL stage library for every
    /// scanned program and observed state. Off by default: the only libraries the optimized
    /// path needs are built for the recorded full pipeline states, and every other variant is
    /// compiled on demand, so precompiling all of them only extends the cold start.
    bool compile_stage_libraries = false;
    /// When true, loads `gpl_states.bin` and compiles any additional observed stage states.
    bool load_gpl_states = true;
    /// When true, uses `gpl_spirv_cache.bin` for fast warm starts and saves it on cold starts.
    bool use_spirv_cache = true;
    /// When true (BB_GPL_FOSSILIZE_CACHE=1), cold/unwarmed starts build stage libraries into
    /// DriverPcache and immediately destroy them instead of retaining all VkPipelines in
    /// GplManager; warm starts skip pre-creating all 11k+ stage libraries and rely on
    /// DriverPcache + on-demand creation.
    bool fossilize_cache = false;
    /// When true (BB_GPL_SPIRV_MMAP=1), uses read-only mmap + compact offset index for
    /// `gpl_spirv_cache.bin` instead of loading all SPIR-V payloads into heap RAM.
    bool spirv_mmap = false;
    /// Driver identity for keying `gpl_driver_warmed.bin`.
    bool has_driver_identity = false;
    u32 driver_vendor_id = 0;
    u32 driver_device_id = 0;
    u32 driver_version = 0;
    std::array<u8, 16> driver_pipeline_cache_uuid{};
    /// Callback to toggle Fossilize warm-and-destroy mode on GplManager during stage warming.
    std::function<void(bool)> set_fossilize_warm_mode;
    /// Callback to flush DriverPcache to disk immediately after Fossilize warming.
    std::function<void()> save_driver_pcache;
    /// Optional output buffer for remaining uncompiled `SpirvCacheItem`s on a warm start when
    /// `compile_stage_libraries == false`, for background low-priority warming.
    std::vector<SpirvCacheItem>* out_async_spirv = nullptr;
    /// When true (BB_SHADER_PRECOMPILE_COMPUTE=1, default), precompiles compute SPIR-V and
    /// warms VkPipelineCache / V2 compute modules before gameplay.
    bool compile_compute = true;
    /// When true, updates `g_bb_precompile_active` so the synchronous startup overlay renders.
    /// Must remain false for background/async precompilation or when BB_SHADER_PRECOMPILE_UI=0.
    bool show_ui = false;
    /// Optional callback invoked for each translated Ready VS/PS stage (canonical + gpl_states.bin)
    /// so the host PipelineCache can validate, populate `v2_modules`, and save to `BlobStore`.
    /// Returns 1 if inserted, 0 if already cached, -1 if refused/invalid.
    using ReadyModuleCallback = std::function<int(
        u64 pgm_hash, u32 sw_stage, u64 stage_state_hash, u32 subgroup_size, u32 ud_mask,
        const GcnV2::Spirv::VertexStageInfo* vertex_info,
        const GcnV2::Spirv::FragmentStageInfo* fragment_info,
        const GcnV2::Spirv::ReadyInfo& ready_info, GcnV2::Translation& translation)>;
    ReadyModuleCallback on_ready_module;
    /// Optional callback invoked for each translated Compute stage (canonical + gpl_states.bin).
    /// Returns 1 if inserted, 0 if already cached, -1 if refused/invalid.
    using ComputeModuleCallback = std::function<int(
        u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size,
        const GcnV2::Spirv::ComputeInfo& compute_info, GcnV2::Translation& translation)>;
    ComputeModuleCallback on_compute_module;
    /// Optional callback invoked on warm start for cached `StageCompute` SPIR-V items to warm
    /// `VkPipelineCache`.
    using ComputeWarmCallback = std::function<bool(
        u64 pgm_hash, u64 stage_state_hash, u32 subgroup_size, std::span<const u32> spirv)>;
    ComputeWarmCallback on_compute_warm;
};

struct PrecompileStats {
    bool ran = false;
    bool cache_hit = false;
    bool driver_warmed = false;
    bool stopped = false;
    u64 programs_scanned = 0;
    u64 unique_programs = 0;
    u64 frontend_warmed = 0;
    u64 ready_eligible = 0;
    u64 spirv_compiled = 0;
    u64 spirv_cache_loaded = 0;
    u64 spirv_runtime_loaded = 0;
    u64 pre_raster_compiled = 0;
    u64 fragment_shader_compiled = 0;
    u64 compute_compiled = 0;
    u64 gpl_states_loaded = 0;
    u64 gpl_states_compiled = 0;
    u64 gpl_pipelines_loaded = 0;
    u64 gpl_pipelines_compiled = 0;
    u64 gpl_pipelines_skipped = 0;
    u64 v2_modules_populated = 0;
    u64 failed_programs = 0;
    u64 game_scan_fingerprint = 0;
    double scan_ms = 0.0;
    double lib_compile_ms = 0.0;
    double link_opt_ms = 0.0;
    double wall_ms = 0.0;
};

class ShaderScanner {
public:
    /// Game-agnostic resolution of the current game's directory:
    /// 1) BB_SHADER_GAME_DIR (if set and exists)
    /// 2) /proc/self/cmdline (--app0 or eboot.bin parent directory)
    [[nodiscard]] static std::filesystem::path ResolveGameDirectory();

    /// Worker thread count from BB_IMPORT_THREADS, defaulting to clamp(hw_concurrency - 1, 1, 12).
    [[nodiscard]] static u32 WorkerThreadCount();

    /// Fast O(1) check whether a valid `gpl_spirv_cache.bin` exists for `options`.
    [[nodiscard]] static bool HasValidWarmCache(const PrecompileOptions& options);

    /// Fast O(1) check whether a valid `gpl_driver_warmed.bin` stamp exists for `options`.
    [[nodiscard]] static bool HasValidDriverWarmedStamp(const PrecompileOptions& options);

    /// Runs the full startup scan, V2FrontEndCache warmup, canonical + gpl_states.bin
    /// StageInfo compilation, and GPL library precompilation.
    [[nodiscard]] static PrecompileStats RunStartupPrecompile(const PrecompileOptions& options);

    /// Background low-priority warming of remaining cached SPIR-V stage libraries.
    static void WarmStageLibraries(const PrecompileOptions& options,
                                   std::vector<SpirvCacheItem> items);

    struct DiagVariantRecord {
        u64 stage_state_hash = 0;
        u64 stage_gpl_hash = 0;
        u32 subgroup_size = 64;
        u32 num_buffers = 0;
        bool sample_shading_enable = false;
        bool stage_lib_compiled = false;
        bool from_warm_cache = false;
        bool has_stage_info = false;
        GcnV2::Spirv::FloatModes float_modes{};
        GcnV2::Spirv::ReadyInfo ready_info{};
        std::optional<GcnV2::Spirv::VertexStageInfo> vertex_info;
        std::optional<GcnV2::Spirv::FragmentStageInfo> fragment_info;
        std::vector<u64> color_spec_hashes;
    };

    struct DiagProgramRecord {
        bool scanned = false;
        bool frontend_ok = false;
        bool compile_spirv_enabled = false;
        bool compile_stage_libraries = false;
        bool warm_cache_run = false;
        u32 orb_type = 0;
        u64 ready_layout_handle = 0;
        std::string refusal_reason;
        std::vector<DiagVariantRecord> variants;
    };

    [[nodiscard]] static bool HasCompletedPrecompile() noexcept;
    [[nodiscard]] static bool IsPrecompileInProgress() noexcept;
    [[nodiscard]] static bool LookupDiagProgram(u64 pgm_hash, u32 sw_stage,
                                                DiagProgramRecord& out);
    static void ResetDiagRecords();

    struct VsSemanticLookup {
        std::array<u8, 32> out_to_semantic{};
    };
    struct PsSemanticLookup {
        u8 num_inputs = 0;
        std::array<u8, 32> input_semantics{};
    };
    [[nodiscard]] static bool SemanticLocationsActive(const Shader::Profile& profile) noexcept;
    [[nodiscard]] static bool SemanticLocationsActive(u32 max_vertex_output_components,
                                                      u32 max_fragment_input_components) noexcept;
    [[nodiscard]] static std::optional<VsSemanticLookup> LookupVsSemanticMap(u64 pgm_hash);
    [[nodiscard]] static std::optional<PsSemanticLookup> LookupPsSemanticMap(u64 pgm_hash);
    static void SetSemanticsForTest(u64 vs_hash, const VsSemanticLookup* vs_map,
                                    u64 ps_hash, const PsSemanticLookup* ps_map);
    static void ClearSemanticsForTest();
};

} // namespace Vulkan::ShaderV2
