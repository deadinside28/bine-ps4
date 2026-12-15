// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Tests GplStateCache (gpl_states.bin round-trip, deduplication, version/fingerprint/ready-flags
// invalidation) and ShaderScanner (parallel OrbShdr scan, V2FrontEndCache warmup, canonical
// StageInfo + gpl_states.bin SPIR-V & GplManager compilation).

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/hash.h"
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"
#include "render/gpl_spirv_cache.h"
#include "render/gpl_state_cache.h"
#include "render/pipeline_gpl.h"
#include "render/shader_scan.h"
#include "render/shader_scanner.h"
#include "render/stage_info_serdes.h"
#include "render/stage_state_hash.h"
#include "render/shader_v2.h"
#include "render/v2_float_modes.h"
#include "render/v2_frontend_cache.h"
#include "render/v2_ready_gate.h"
#include "render/v2_stage_synth.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/profile.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

int failures = 0;

void Expect(bool cond, std::string_view what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: got %llu, want %llu\n", std::string(what).c_str(),
                     static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        ++failures;
    }
}

Shader::Profile MakeTestProfile() {
    Shader::Profile p{};
    p.max_viewport_width = 1920;
    p.max_viewport_height = 1080;
    p.max_shared_memory_size = 65536;
    p.subgroup_size = 64;
    p.sparse_page_shift = 12;
    p.supported_spirv = 0x00010500;
    p.support_int8 = true;
    p.support_int16 = true;
    p.support_int64 = true;
    p.support_float16 = true;
    p.supports_amd_shader_explicit_vertex_parameter = true;
    p.supports_fragment_shader_barycentric = true;
    p.supports_shader_draw_parameters = true;
    return p;
}

constexpr u32 kSNoop = 0xBF800000u;
constexpr u32 kEndPgm = 0xBF810000u;

const std::array<u32, 4> kFullscreenVsCode{
    0x7E0002F2u, // V_MOV_B32 v0, 1.0f
    0xF80008CFu, // EXP POS0, en=0xF, done=1
    0x00000000u,
    kEndPgm,
};

const std::array<u32, 7> kFetchVsCode{
    0xBE822100u, // S_SWAPPC_B64 s[2:3], s[0:1]
    0x0A080904u, // V_MUL_F32 v4, v4, v4
    0x34101082u, // V_LSHLREV_B32 v8, 2, v8
    0x7E000304u, // V_MOV_B32 v0, v4
    0xF80008CFu, // EXP POS0, en=0xF, done=1
    0x00000000u,
    kEndPgm,
};

const std::array<u32, 6> kFragmentPsCode{
    0xC8100000u, // V_INTERP_P1_F32 v4, v0, attr0.x
    0xC8110001u, // V_INTERP_P2_F32 v4, v1, attr0.x
    0x0A080504u, // V_MUL_F32 v4, v4, v2
    0xF800080Fu, // EXP MRT0, en=0xF, done=1
    0x04040404u,
    kEndPgm,
};

const std::array<u32, 5> kComputeCsCode{
    0x7E000280u, // V_MOV_B32 v0, 0
    0x7E0202F2u, // V_MOV_B32 v1, 1.0f
    0xD8340000u, // DS_WRITE_B32
    0x00000100u,
    kEndPgm,
};

void WriteSyntheticOrbShdrFile(const std::filesystem::path& path, u32 orb_type, u64 hash,
                               std::span<const u32> body) {
    // Prologue: s_mov_b32 vcc_hi, literal (2 dwords). Total code bytes must be a multiple of 8
    // so ParseProgram's (literal + 1) * 8 == offset matches.
    std::vector<u32> words;
    words.push_back(BbShaderScan::MovVccHi);
    words.push_back(0u); // patched below
    for (const u32 w : body) {
        words.push_back(w);
    }
    if ((words.size() % 2) != 0) {
        words.push_back(kSNoop);
    }
    const u32 code_bytes = static_cast<u32>(words.size() * sizeof(u32));
    words[1] = (code_bytes / 8u) - 1u;

    std::vector<u8> file_bytes(code_bytes + BbShaderScan::BlockSize, 0);
    std::memcpy(file_bytes.data(), words.data(), code_bytes);

    u8* trailer = file_bytes.data() + code_bytes;
    std::memcpy(trailer, BbShaderScan::Signature, 7);
    const u32 bits = (code_bytes << 8) | ((orb_type & 0xFu) << 2);
    std::memcpy(trailer + 8, &bits, sizeof(bits));
    std::memcpy(trailer + 16, &hash, sizeof(hash));

    std::ofstream out{path, std::ios::binary};
    out.write(reinterpret_cast<const char*>(file_bytes.data()),
              static_cast<std::streamsize>(file_bytes.size()));
}

void TestCompactPsHeader() {
    using namespace Vulkan::ShaderV2;
    using namespace BbShaderScan;
    // WQM preserves old VGPRs across masked writes. The only system input after
    // the barycentric pair is an integer FrontFacing value at v2.
    constexpr std::array<u32, 12> code{
        MovVccHi, 5u, 0xBE80047Eu, 0xBEFE0A7Eu, // save EXEC, enter WQM
        0xC8100000u, 0xC8110001u,              // interpolate into v4
        0x36060481u, 0xBEFE0400u,              // v3 = v2 & 1, restore EXEC
        0xF800080Fu, 0x04040304u, kEndPgm, kSNoop,
    };
    constexpr u32 code_pos = 16 + 64;
    constexpr u32 trailer = code_pos + sizeof(code);
    std::array<u8, trailer + BlockSize> bytes{};
    const auto put = [&](size_t pos, u32 word) {
        std::memcpy(bytes.data() + pos, &word, sizeof(word));
    };
    std::memcpy(bytes.data(), "Shdr", 4);
    bytes[8] = 2;
    bytes[9] = 16;
    put(16, (1u << 24) | (sizeof(code) + BlockSize));
    put(24, 64);
    put(32, 0xc0081);
    put(44, 4);
    put(48, 0x1002);
    put(52, 0x1002);
    put(56, 1);
    put(60, 1u << 24);
    std::memcpy(bytes.data() + code_pos, code.data(), sizeof(code));
    std::memcpy(bytes.data() + trailer, Signature, 7);
    put(trailer + 8, (sizeof(code) - 4u) << 8);
    auto ps = ParseProgram(bytes, trailer);
    Expect(ps && ps->has_ps_meta, "compact PS with padded code and usage slot");
    if (ps && ps->has_ps_meta) {
        auto fe = V2FrontEndCache::Global().GetOrBuild(
            0xBBBB0101ULL, GcnV2::Spirv::Stage::Fragment, 0, code);
        Expect(fe && fe->front && fe->front->ok, "compact PS frontend");
        if (fe && fe->front && fe->front->ok) {
            const auto fs = SynthesizeCanonicalFragmentStageInfo(
                *fe->front, MakeTestProfile(), &ps->ps_meta);
            Expect(fs.persp_center && fs.front_face && fs.en_front_face && fs.front_face_all_bits,
                   "compact PS preserves integer FrontFacing");
            Expect(!fs.pos_x && !fs.pos_y && !fs.pos_z && !fs.pos_w &&
                       !fs.en_pos_x && !fs.en_pos_y && !fs.en_pos_z && !fs.en_pos_w,
                   "masked writes do not introduce FragCoord");
        }
    }
    put(24, 60);
    ps = ParseProgram(bytes, trailer);
    Expect(ps && !ps->has_ps_meta, "reject compact header pointing at another program");
}

void TestGplStateCache(const std::filesystem::path& tmp_dir) {
    using namespace Vulkan::ShaderV2;
    const Shader::Profile profile = MakeTestProfile();
    const GcnV2::Spirv::ReadyInfo ready = MakeCanonicalReadyInfo(profile);
    const GplStateCacheKey key = MakeDefaultGplStateCacheKey(ready, &profile, 0xCAFEBABE12345678ULL);
    const std::filesystem::path bin_path = tmp_dir / "cache" / "gpl_states.bin";

    GplStateCache cache;

    GplStageStateEntry vs_entry{};
    vs_entry.pgm_hash = 0x1001ULL;
    vs_entry.sw_stage = 0; // Vertex
    vs_entry.hw_stage = 1; // VS
    vs_entry.subgroup_size = 64;
    vs_entry.stage_state_hash = 0xAA01ULL;
    vs_entry.has_vertex = true;
    vs_entry.vertex.num_input_vgprs = 4;
    vs_entry.vertex.attributes.push_back({.location = 0, .dest_vgpr = 4});

    GplStageStateEntry ps_entry{};
    ps_entry.pgm_hash = 0x2002ULL;
    ps_entry.sw_stage = 4; // Fragment
    ps_entry.hw_stage = 0; // PS
    ps_entry.subgroup_size = 32;
    ps_entry.stage_state_hash = 0xBB02ULL;
    ps_entry.has_fragment = true;
    ps_entry.fragment.persp_center = true;
    ps_entry.fragment.num_inputs = 1;
    ps_entry.fragment.inputs[0].location = 0;
    ps_entry.has_color_spec_constants = true;
    ps_entry.color_spec_constants = IdentityColorSpecConstants();
    ps_entry.color_spec_constants[0] = 42u;

    GplStageStateEntry cs_entry{};
    cs_entry.pgm_hash = 0x3003ULL;
    cs_entry.sw_stage = 5; // Compute
    cs_entry.hw_stage = 4; // CS
    cs_entry.subgroup_size = 64;
    cs_entry.stage_state_hash = 0xCC03ULL;
    cs_entry.has_compute = true;
    cs_entry.compute.num_thread = {64u, 1u, 1u};
    cs_entry.compute.lds_size = 1024u;

    Expect(cache.RecordStageState(vs_entry), "Record VS entry");
    Expect(cache.RecordStageState(ps_entry), "Record PS entry");
    Expect(cache.RecordStageState(cs_entry), "Record CS entry");
    Expect(!cache.RecordStageState(vs_entry), "Duplicate VS entry deduplicated");
    ExpectEq(cache.Count(), 3, "Count == 3");
    Expect(cache.IsDirty(), "Cache is dirty before SaveIfDirty");

    Expect(cache.SaveIfDirty(bin_path, key), "SaveIfDirty succeeds");
    Expect(!cache.IsDirty(), "Cache is clean after SaveIfDirty");
    Expect(std::filesystem::exists(bin_path), "gpl_states.bin exists on disk");

    // Round-trip load
    GplStateCache loaded;
    Expect(loaded.Load(bin_path, key), "Load succeeds with matching key");
    ExpectEq(loaded.Count(), 3, "Loaded count == 3");
    const auto ps_list = loaded.EntriesForProgram(0x2002ULL, 0);
    ExpectEq(ps_list.size(), 1, "EntriesForProgram returns 1 PS entry");
    if (!ps_list.empty()) {
        Expect(ps_list[0].has_fragment && ps_list[0].fragment.persp_center,
               "Loaded PS FragmentStageInfo preserved");
        Expect(bb_env_off("BB_GPL_FS_DYNAMIC_SPEC")
                   ? ps_list[0].has_color_spec_constants && ps_list[0].color_spec_constants[0] == 42u
                   : !ps_list[0].has_color_spec_constants,
               "Loaded PS color_spec_constants preserved");
    }

    // Invalidation checks
    {
        GplStateCache invalid;
        auto bad_v2 = key;
        bad_v2.v2_module_version += 1;
        Expect(!invalid.Load(bin_path, bad_v2), "Invalidates on v2_module_version mismatch");
        ExpectEq(invalid.Count(), 0, "Invalidated cache has 0 entries");

        auto bad_hash = key;
        bad_hash.translator_hash ^= 1ULL;
        Expect(!invalid.Load(bin_path, bad_hash), "Invalidates on translator_hash mismatch");

        auto bad_ready = key;
        bad_ready.ready_flags ^= 1ULL;
        Expect(!invalid.Load(bin_path, bad_ready), "Invalidates on ready_flags mismatch");

        auto bad_fp = key;
        bad_fp.game_scan_fingerprint ^= 1ULL;
        Expect(!invalid.Load(bin_path, bad_fp), "Invalidates on game_scan_fingerprint mismatch");
    }

    // Corrupt / truncated file check
    {
        const std::filesystem::path bad_path = tmp_dir / "cache" / "corrupt.bin";
        std::ofstream out{bad_path, std::ios::binary};
        const char junk[] = "GPLS_CORRUPT";
        out.write(junk, sizeof(junk));
        out.close();
        GplStateCache corrupt_cache;
        Expect(!corrupt_cache.Load(bad_path, key), "Corrupt file rejected cleanly");
    }
}

bool HasVulkanGpu() {
#ifdef _WIN32
    static vk::detail::DynamicLoader loader;
#else
    static vk::detail::DynamicLoader loader{"libvulkan.so.1"};
#endif
    if (!loader.success()) {
        return false;
    }
    auto vkGetInstanceProcAddr =
        loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
    if (!vkGetInstanceProcAddr) {
        return false;
    }
    vk::detail::DispatchLoaderDynamic d;
    d.init(vkGetInstanceProcAddr);
    if (!d.vkCreateInstance) {
        return false;
    }
    const vk::ApplicationInfo app_info{
        .pApplicationName = "test_shader_scanner",
        .apiVersion = VK_API_VERSION_1_3,
    };
    auto [res, inst] = vk::createInstanceUnique({.pApplicationInfo = &app_info}, nullptr, d);
    if (res != vk::Result::eSuccess) {
        return false;
    }
    d.init(*inst);
    const auto [dev_res, devs] = inst->enumeratePhysicalDevices(d);
    return dev_res == vk::Result::eSuccess && !devs.empty();
}

void TestShaderScanner(const std::filesystem::path& tmp_dir) {
    using namespace Vulkan::ShaderV2;
    const std::filesystem::path game_dir = tmp_dir / "game";
    const std::filesystem::path sub_dir = game_dir / "shader_pak";
    std::filesystem::create_directories(sub_dir);

    WriteSyntheticOrbShdrFile(game_dir / "fs_vs.bin", 1u, 0xAAAA0001ULL, kFullscreenVsCode);
    WriteSyntheticOrbShdrFile(game_dir / "fetch_vs.bin", 1u, 0xAAAA0002ULL, kFetchVsCode);
    WriteSyntheticOrbShdrFile(sub_dir / "frag_ps.bin", 0u, 0xBBBB0001ULL, kFragmentPsCode);
    WriteSyntheticOrbShdrFile(sub_dir / "comp_cs.bin", 4u, 0xCCCC0001ULL, kComputeCsCode);
    // Duplicate hash in another file to verify deduplication
    WriteSyntheticOrbShdrFile(sub_dir / "fs_vs_dup.bin", 1u, 0xAAAA0001ULL, kFullscreenVsCode);

    const Shader::Profile profile = MakeTestProfile();
    const std::filesystem::path states_path = tmp_dir / "scanner_gpl_states.bin";

    // Optional real GPU + GPL compilation if host has a Vulkan device with GPL.
    std::unique_ptr<Vulkan::Instance> instance;
    std::unique_ptr<Vulkan::GplManager> gpl;
    vk::detail::DispatchLoaderDynamic d;
    vk::PipelineLayout ready_layout{};
    bool has_gpl_gpu = false;
    if (HasVulkanGpu()) {
        auto tmp_inst = std::make_unique<Vulkan::Instance>(0, false);
        if (tmp_inst->IsGraphicsPipelineLibrarySupported()) {
#ifdef _WIN32
            static vk::detail::DynamicLoader loader;
#else
            static vk::detail::DynamicLoader loader{"libvulkan.so.1"};
#endif
            d.init(loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr"));
            d.init(tmp_inst->GetInstance());
            d.init(tmp_inst->GetDevice());
            auto [l_res, l] = tmp_inst->GetDevice().createPipelineLayout({}, nullptr, d);
            if (l_res == vk::Result::eSuccess && l) {
                ready_layout = l;
                gpl = std::make_unique<Vulkan::GplManager>(*tmp_inst);
                instance = std::move(tmp_inst);
                has_gpl_gpu = true;
            }
        }
    }

    V2FrontEndCache::Global().Clear();
    GplStateCache::Global().Clear();

    PrecompileOptions opts{};
    opts.game_dir = game_dir;
    opts.gpl_states_path = states_path;
    opts.gpl_spirv_cache_path = tmp_dir / "scanner_gpl_spirv_cache.bin";
    opts.profile = &profile;
    if (has_gpl_gpu) {
        opts.gpl_manager = gpl.get();
        opts.device_handle = static_cast<u64>(
            reinterpret_cast<std::uintptr_t>(static_cast<VkDevice>(instance->GetDevice())));
        opts.ready_layout_handle = static_cast<u64>(
            reinterpret_cast<std::uintptr_t>(static_cast<VkPipelineLayout>(ready_layout)));
    }

    const PrecompileStats run1 = ShaderScanner::RunStartupPrecompile(opts);
    Expect(run1.ran, "Run1 ran");
    Expect(!run1.cache_hit, "Run1 is cold start (cache_hit=0)");
    ExpectEq(run1.programs_scanned, 4, "Run1 scanned 4 unique programs");
    ExpectEq(run1.frontend_warmed, 4, "Run1 warmed 4 FrontEnd entries");
    const bool fragment_motion =
        bb_env_on("BB_PRECOMPILE_MOTION_VARIANTS") && !bb_env_on("BB_V2_REFUSE_FS_MOTION");
    ExpectEq(run1.spirv_compiled,
             4 + int(fragment_motion) + 2 * int(!bb_env_off("BB_GPL_UNIFY_SYNTH")),
             "Run1 compiled the base modules, clip_disabled VS variants, and fragment motion");
    ExpectEq(run1.compute_compiled, 1, "Run1 compiled 1 CS module");
    ExpectEq(run1.gpl_states_loaded, 0, "Run1 loaded 0 gpl_states.bin entries");
    if (has_gpl_gpu) {
        // The default build translates SPIR-V but leaves the per-program GPL stage libraries
        // to the recorded pipelines and on-demand compiles.
        ExpectEq(run1.pre_raster_compiled, 0, "Run1 default: no per-program PreRaster libraries");
        ExpectEq(run1.fragment_shader_compiled, 0,
                 "Run1 default: no per-program FragmentShader libraries");
        Expect(std::filesystem::exists(opts.gpl_spirv_cache_path),
               "Run1 saved gpl_spirv_cache.bin");
        Expect(ShaderScanner::HasValidWarmCache(opts), "HasValidWarmCache true after Run1");
        std::printf("ShaderScanner GPL GPU test: default translate-only %.1f ms\n", run1.wall_ms);
    } else {
        std::printf("ShaderScanner CPU-only test (no GPU/GPL on host): SPIR-V=%llu (%.1f ms)\n",
                    static_cast<unsigned long long>(run1.spirv_compiled), run1.wall_ms);
    }

    // BB_SHADER_PRECOMPILE_LIBS=1 keeps the old full sync precompile: a stage library for
    // every scanned program. Run it on the same game without touching the warm cache.
    if (has_gpl_gpu) {
        V2FrontEndCache::Global().Clear();
        PrecompileOptions lib_opts = opts;
        lib_opts.use_spirv_cache = false;
        lib_opts.compile_stage_libraries = true;
        const PrecompileStats run1b = ShaderScanner::RunStartupPrecompile(lib_opts);
        Expect(run1b.pre_raster_compiled >= 2, "Run1b compiled >= 2 PreRaster GPL libraries");
        Expect(run1b.fragment_shader_compiled >= 1,
               "Run1b compiled >= 1 FragmentShader GPL library");
        opts.compile_stage_libraries = true; // run2/run3 exercise the old path too
    }

    // Record an extra observed PS stage state and save gpl_states.bin for Run2.
    {
        auto fe = V2FrontEndCache::Global().Find(0xBBBB0001ULL, GcnV2::Spirv::Stage::Fragment, 0);
        Expect(fe != nullptr && fe->front != nullptr, "PS FrontEnd cached in Global");
        if (fe && fe->front) {
            GplStageStateEntry extra{};
            extra.pgm_hash = 0xBBBB0001ULL;
            extra.sw_stage = 4;
            extra.hw_stage = 0;
            extra.subgroup_size = 64;
            extra.stage_state_hash = 0xDEAD0001ULL;
            extra.has_fragment = true;
            extra.fragment = SynthesizeCanonicalFragmentStageInfo(*fe->front, profile);
            extra.fragment.sample_coverage = false;
            extra.has_color_spec_constants = true;
            extra.color_spec_constants = IdentityColorSpecConstants();
            extra.color_spec_constants[0] = 7u;

            GplStateCache::Global().RecordStageState(std::move(extra));
            const auto ready = MakeCanonicalReadyInfo(profile);
            const auto key =
                MakeDefaultGplStateCacheKey(ready, &profile, run1.game_scan_fingerprint);
            Expect(GplStateCache::Global().SaveIfDirty(states_path, key),
                   "Saved gpl_states.bin for Run2");
        }
    }

    // Run 2: cold scan loading gpl_states.bin (bypassing gpl_spirv_cache.bin)
    V2FrontEndCache::Global().Clear();
    PrecompileOptions run2_opts = opts;
    run2_opts.use_spirv_cache = false;
    const PrecompileStats run2 = ShaderScanner::RunStartupPrecompile(run2_opts);
    Expect(run2.ran, "Run2 ran");
    ExpectEq(run2.programs_scanned, 4, "Run2 scanned 4 unique programs");
    ExpectEq(run2.gpl_states_loaded, 1, "Run2 loaded 1 entry from gpl_states.bin");
    ExpectEq(run2.gpl_states_compiled, 1, "Run2 compiled 1 entry from gpl_states.bin");

    // Run 3: warm start from gpl_spirv_cache.bin (no ScanGame, no V2FrontEndCache)
    if (has_gpl_gpu) {
        V2FrontEndCache::Global().Clear();
        const PrecompileStats run3 = ShaderScanner::RunStartupPrecompile(opts);
        Expect(run3.ran, "Run3 ran");
        Expect(run3.cache_hit, "Run3 warm cache_hit=1");
        ExpectEq(run3.programs_scanned, 0, "Run3 skipped ScanGame (programs_scanned == 0)");
        ExpectEq(run3.frontend_warmed, 0, "Run3 skipped V2FrontEndCache (frontend_warmed == 0)");
        Expect(run3.spirv_cache_loaded >= 3, "Run3 loaded >= 3 entries from gpl_spirv_cache.bin");
        Expect(run3.pre_raster_compiled >= 2, "Run3 compiled >= 2 PreRaster from warm cache");
        Expect(run3.fragment_shader_compiled >= 1,
               "Run3 compiled >= 1 FragmentShader from warm cache");
        ExpectEq(run3.gpl_states_loaded, 1, "Run3 still loaded 1 gpl_states.bin entry");
    }

    // Stop-requested cancellation test
    {
        std::atomic<bool> stop_flag{true};
        PrecompileOptions stop_opts = opts;
        stop_opts.stop_requested = &stop_flag;
        const auto t0 = std::chrono::steady_clock::now();
        const PrecompileStats stopped_stats = ShaderScanner::RunStartupPrecompile(stop_opts);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        Expect(stopped_stats.stopped, "RunStartupPrecompile honors stop_requested");
        Expect(!stopped_stats.ran, "Stopped precompile did not run");
        Expect(elapsed_ms < 100.0, "stop_requested cancellation < 100 ms");
    }

    if (gpl) {
        gpl->Shutdown();
    }
    if (ready_layout && instance) {
        instance->GetDevice().destroyPipelineLayout(ready_layout, nullptr, d);
    }
    GplStateCache::Global().Clear();
    V2FrontEndCache::Global().Clear();
}

void TestGplSpirvCacheAndStamp(const std::filesystem::path& tmp_dir) {
    using namespace Vulkan::ShaderV2;
    const std::filesystem::path stamp_dir = tmp_dir / "stamp_game";
    std::filesystem::create_directories(stamp_dir);
    ExpectEq(ComputeGameDirStamp(tmp_dir / "does_not_exist"), 0,
             "ComputeGameDirStamp returns 0 for missing dir");

    {
        std::ofstream eboot{stamp_dir / "eboot.bin", std::ios::binary};
        eboot << "ELF_STUB_1";
    }
    const u64 stamp1 = ComputeGameDirStamp(stamp_dir);
    Expect(stamp1 != 0, "ComputeGameDirStamp non-zero for valid dir");
    ExpectEq(ComputeGameDirStamp(stamp_dir), stamp1, "ComputeGameDirStamp is deterministic");

    {
        std::ofstream extra{stamp_dir / "archive.bnd", std::ios::binary};
        extra << "NEW_ARCHIVE";
    }
    const u64 stamp2 = ComputeGameDirStamp(stamp_dir);
    Expect(stamp2 != stamp1, "ComputeGameDirStamp changes when top-level file added");

    const Shader::Profile profile = MakeTestProfile();
    const GcnV2::Spirv::ReadyInfo ready = MakeCanonicalReadyInfo(profile);
    const GplStateCacheKey key = MakeDefaultGplStateCacheKey(ready, &profile, stamp2);
    const std::filesystem::path spirv_path = tmp_dir / "cache" / "gpl_spirv_cache.bin";

    GplSpirvCacheEntry vs{};
    vs.stage = GplSpirvCacheEntry::StageVertex;
    vs.pgm_hash = 0x1111ULL;
    vs.stage_state_hash = 0x2222ULL;
    vs.subgroup_size = 64;
    vs.spirv = {0x07230203u, 0x00010500u, 1u, 2u};

    GplSpirvCacheEntry ps{};
    ps.stage = GplSpirvCacheEntry::StageFragment;
    ps.sample_shading_enable = true;
    ps.has_spec_constants = true;
    ps.pgm_hash = 0x3333ULL;
    ps.stage_state_hash = 0x4444ULL;
    ps.subgroup_size = 32;
    ps.spec_values = IdentityColorSpecConstants();
    ps.spec_values[0] = 99u;
    ps.spirv = {0x07230203u, 0x00010500u, 3u, 4u, 5u};

    GplSpirvCacheEntry cs{};
    cs.stage = GplSpirvCacheEntry::StageCompute;
    cs.pgm_hash = 0x5555ULL;
    cs.stage_state_hash = 0x6666ULL;
    cs.subgroup_size = 64;
    cs.spirv = {0x07230203u, 0x00010500u, 6u, 7u, 8u, 9u};

    // Include a duplicate of vs to test deduplication
    const std::vector<GplSpirvCacheEntry> to_save{vs, ps, cs, vs};
    Expect(GplSpirvCache::Save(spirv_path, key, to_save), "GplSpirvCache::Save succeeds");
    Expect(GplSpirvCache::IsHeaderValid(spirv_path, key), "IsHeaderValid true for matching key");

    std::vector<GplSpirvCacheEntry> loaded;
    Expect(GplSpirvCache::Load(spirv_path, key, loaded), "GplSpirvCache::Load succeeds");
    ExpectEq(loaded.size(), 3, "Deduplicated entry count == 3");
    if (loaded.size() == 3) {
        ExpectEq(loaded[0].stage, GplSpirvCacheEntry::StageVertex, "Loaded VS stage");
        ExpectEq(loaded[0].spirv.size(), 4, "Loaded VS spirv size");
        ExpectEq(loaded[1].stage, GplSpirvCacheEntry::StageFragment, "Loaded PS stage");
        Expect(loaded[1].sample_shading_enable, "Loaded PS sample_shading_enable");
        Expect(loaded[1].has_spec_constants && loaded[1].spec_values[0] == 99u,
               "Loaded PS spec_values preserved");
        ExpectEq(loaded[2].stage, GplSpirvCacheEntry::StageCompute, "Loaded CS stage");
        ExpectEq(loaded[2].spirv.size(), 6, "Loaded CS spirv size");
    }

    auto bad_stamp = key;
    bad_stamp.game_scan_fingerprint ^= 1ULL;
    Expect(!GplSpirvCache::IsHeaderValid(spirv_path, bad_stamp),
           "IsHeaderValid false on game_dir_stamp mismatch");
    std::vector<GplSpirvCacheEntry> bad_loaded = loaded;
    Expect(!GplSpirvCache::Load(spirv_path, bad_stamp, bad_loaded),
           "Load fails on game_dir_stamp mismatch");
    ExpectEq(bad_loaded.size(), 0, "Failed Load clears out_entries");

    auto bad_hash = key;
    bad_hash.translator_hash ^= 1ULL;
    Expect(!GplSpirvCache::IsHeaderValid(spirv_path, bad_hash),
           "IsHeaderValid false on translator_hash mismatch");

    // Verify GplSpirvIndexedCache (mmap and pread fallback) matches GplSpirvCache::Load bit-for-bit.
    for (const bool use_mmap : {true, false}) {
        GplSpirvIndexedCache idx_cache;
        Expect(idx_cache.Open(spirv_path, key, use_mmap),
               use_mmap ? "GplSpirvIndexedCache::Open (mmap) succeeds"
                        : "GplSpirvIndexedCache::Open (pread) succeeds");
        ExpectEq(idx_cache.EntryCount(), 3, "Indexed entry count == 3");
        std::vector<u32> scratch;
        GplSpirvEntryRef ref{};
        Expect(idx_cache.Lookup(vs.stage, vs.pgm_hash, vs.stage_state_hash, vs.subgroup_size, ref,
                                scratch),
               "Indexed lookup VS succeeds");
        Expect(ref.spirv.size() == loaded[0].spirv.size() &&
                   std::equal(ref.spirv.begin(), ref.spirv.end(), loaded[0].spirv.begin()),
               "Indexed VS SPIR-V matches full load bit-for-bit");
        Expect(idx_cache.Lookup(ps.stage, ps.pgm_hash, ps.stage_state_hash, ps.subgroup_size, ref,
                                scratch),
               "Indexed lookup PS succeeds");
        Expect(ref.spirv.size() == loaded[1].spirv.size() &&
                   std::equal(ref.spirv.begin(), ref.spirv.end(), loaded[1].spirv.begin()),
               "Indexed PS SPIR-V matches full load bit-for-bit");
        Expect(idx_cache.Lookup(cs.stage, cs.pgm_hash, cs.stage_state_hash, cs.subgroup_size, ref,
                                scratch),
               "Indexed lookup CS succeeds");
        Expect(ref.spirv.size() == loaded[2].spirv.size() &&
                   std::equal(ref.spirv.begin(), ref.spirv.end(), loaded[2].spirv.begin()),
               "Indexed CS SPIR-V matches full load bit-for-bit");
        Expect(!idx_cache.Lookup(ps.stage, 0x9999ULL, ps.stage_state_hash, ps.subgroup_size, ref,
                                 scratch),
               "Indexed lookup misses unknown pgm_hash");
    }
}

void TestFossilizeWarmAndStamp(const std::filesystem::path& tmp_dir) {
    using namespace Vulkan::ShaderV2;
    const std::filesystem::path game_dir = tmp_dir / "fossilize_game";
    const std::filesystem::path cache_dir = tmp_dir / "fossilize_cache";
    std::filesystem::create_directories(game_dir);
    std::filesystem::create_directories(cache_dir);
    WriteSyntheticOrbShdrFile(game_dir / "fz_vs.sb", 1u, 0xF0550001ULL, kFullscreenVsCode);
    WriteSyntheticOrbShdrFile(game_dir / "fz_ps.sb", 0u, 0xF0550002ULL, kFragmentPsCode);

    const Shader::Profile profile = MakeTestProfile();
    std::vector<bool> warm_mode_history;
    int save_pcache_calls = 0;

    PrecompileOptions opts{};
    opts.game_dir = game_dir;
    opts.profile = &profile;
    opts.gpl_states_path = cache_dir / "gpl_states.bin";
    opts.gpl_spirv_cache_path = cache_dir / "gpl_spirv_cache.bin";
    opts.load_gpl_states = false;
    opts.use_spirv_cache = true;
    opts.compile_spirv = true;
    opts.compile_stage_libraries = true;
    opts.fossilize_cache = true;
    opts.spirv_mmap = true;
    opts.has_driver_identity = true;
    opts.driver_vendor_id = 0x1002u;
    opts.driver_device_id = 0x744Cu;
    opts.driver_version = 123u;
    opts.driver_pipeline_cache_uuid.fill(0xABu);
    opts.set_fossilize_warm_mode = [&](bool on) { warm_mode_history.push_back(on); };
    opts.save_driver_pcache = [&]() { ++save_pcache_calls; };
    opts.num_threads = 1;

    // Cold start: compiles SPIR-V, toggles Fossilize warm mode, saves driver stamp.
    const PrecompileStats cold = ShaderScanner::RunStartupPrecompile(opts);
    Expect(cold.ran && !cold.cache_hit, "Fossilize cold start ran with cache_hit=0");
    Expect(cold.driver_warmed, "Fossilize cold start marked driver_warmed=1");
    Expect(save_pcache_calls == 1, "Fossilize cold start flushed driver_pcache");
    Expect(warm_mode_history.size() == 2 && warm_mode_history[0] && !warm_mode_history[1],
           "Fossilize cold start toggled warm_mode true then false");
    Expect(std::filesystem::exists(cache_dir / "gpl_driver_warmed.bin"),
           "Fossilize cold start wrote gpl_driver_warmed.bin");
    Expect(ShaderScanner::HasValidDriverWarmedStamp(opts),
           "HasValidDriverWarmedStamp true after cold start");

    // Warm start: uses mmap-indexed cache and skips 11k+ stage-lib creation.
    warm_mode_history.clear();
    save_pcache_calls = 0;
    const PrecompileStats warm = ShaderScanner::RunStartupPrecompile(opts);
    Expect(warm.ran && warm.cache_hit, "Fossilize warm start hit gpl_spirv_cache.bin");
    Expect(warm.driver_warmed, "Fossilize warm start saw driver_warmed=1");
    ExpectEq(warm.pre_raster_compiled, 0, "Fossilize warm start skipped bulk PreRaster libs");
    ExpectEq(warm.fragment_shader_compiled, 0, "Fossilize warm start skipped bulk FS libs");
    Expect(warm_mode_history.empty(), "Fossilize warm start did not enter warm-and-destroy");
    Expect(GplSpirvIndexedCache::Global().IsOpen(), "Global GplSpirvIndexedCache is open");
    Expect(GplSpirvIndexedCache::Global().IsDriverWarmed(),
           "Global GplSpirvIndexedCache marks driver_warmed=true after Fossilize warm start");

    // Verify O(1) warmed stage lookup against indexed entries (both VS and FS, plus mismatch cases).
    {
        auto& gidx = GplSpirvIndexedCache::Global();
        std::vector<u32> scratch;
        GplSpirvEntryRef ref{};
        bool checked_vs = false;
        bool checked_fs = false;
        for (size_t i = 0; i < gidx.EntryCount(); ++i) {
            if (!gidx.ReadAt(i, ref, scratch)) {
                continue;
            }
            if (ref.stage == GplSpirvCacheEntry::StageVertex) {
                Expect(gidx.HasWarmedPreRaster(ref.pgm_hash, ref.stage_state_hash,
                                               ref.subgroup_size),
                       "HasWarmedPreRaster matches indexed VS stage");
                Expect(!gidx.HasWarmedPreRaster(ref.pgm_hash, ref.stage_state_hash ^ 1ULL,
                                                ref.subgroup_size),
                       "HasWarmedPreRaster rejects mismatched stage_state_hash");
                checked_vs = true;
            } else if (ref.stage == GplSpirvCacheEntry::StageFragment) {
                Expect(gidx.HasWarmedFragmentShader(
                           ref.pgm_hash, ref.stage_state_hash, ref.subgroup_size,
                           ref.sample_shading_enable, ref.has_spec_constants,
                           ref.has_spec_constants ? &ref.spec_values : nullptr),
                       "HasWarmedFragmentShader matches indexed FS stage");
                Expect(!gidx.HasWarmedFragmentShader(
                           ref.pgm_hash, ref.stage_state_hash, ref.subgroup_size,
                           !ref.sample_shading_enable, ref.has_spec_constants,
                           ref.has_spec_constants ? &ref.spec_values : nullptr),
                       "HasWarmedFragmentShader rejects mismatched sample_shading_enable");
                Expect(!gidx.HasWarmedFragmentShader(
                           ref.pgm_hash, ref.stage_state_hash, ref.subgroup_size,
                           ref.sample_shading_enable, !ref.has_spec_constants,
                           !ref.has_spec_constants ? &ref.spec_values : nullptr),
                       "HasWarmedFragmentShader rejects mismatched has_spec_constants");
                checked_fs = true;
            }
        }
        Expect(checked_vs && checked_fs, "Checked both VS and FS entries in Fossilize warm index");

        // Multi-spec chain test on same LookupKey and Close() resetting driver_warmed.
        GplSpirvIndexedCache spec_cache;
        const std::filesystem::path multi_path = cache_dir / "multi_spec.bin";
        GplStateCacheKey mk{};
        mk.v2_module_version = 1;
        mk.translator_hash = 0x12345678ULL;
        mk.ready_flags = 0x55ULL;
        mk.game_scan_fingerprint = 0x9999ULL;
        GplSpirvCacheEntry e1{};
        e1.stage = GplSpirvCacheEntry::StageFragment;
        e1.pgm_hash = 0xABC1ULL;
        e1.stage_state_hash = 0xDEF2ULL;
        e1.subgroup_size = 64u;
        e1.has_spec_constants = true;
        e1.spec_values.fill(0u);
        e1.spec_values[0] = 0x1111u;
        e1.spirv = {0x07230203u, 0x00010600u, 0u, 1u, 0u};
        GplSpirvCacheEntry e2 = e1;
        e2.spec_values[0] = 0x2222u;
        std::array<u32, GplMaxSpecConstants> missing_spec{};
        missing_spec[0] = 0x3333u;
        const bool prev_dyn = !bb_env_off("BB_GPL_FS_DYNAMIC_SPEC");
        setenv("BB_GPL_FS_DYNAMIC_SPEC", "0", 1);
        bb_env_invalidate_cache();
        Expect(GplSpirvCache::Save(multi_path, mk, {e1, e2}),
               "Save multi-spec GplSpirvCache succeeds");
        Expect(spec_cache.Open(multi_path, mk, false), "Open multi-spec cache succeeds");
        Expect(!spec_cache.IsDriverWarmed(), "Open starts with driver_warmed=false");
        Expect(!spec_cache.HasWarmedFragmentShader(e1.pgm_hash, e1.stage_state_hash, 64u, false,
                                                   true, &e1.spec_values),
               "HasWarmedFragmentShader false while driver_warmed=false");
        spec_cache.SetDriverWarmed(true);
        Expect(spec_cache.HasWarmedFragmentShader(e1.pgm_hash, e1.stage_state_hash, 64u, false,
                                                  true, &e1.spec_values),
               "HasWarmedFragmentShader hits first spec_values entry on same LookupKey");
        Expect(spec_cache.HasWarmedFragmentShader(e2.pgm_hash, e2.stage_state_hash, 64u, false,
                                                  true, &e2.spec_values),
               "HasWarmedFragmentShader hits second chained spec_values entry on same LookupKey");
        Expect(!spec_cache.HasWarmedFragmentShader(e1.pgm_hash, e1.stage_state_hash, 64u, false,
                                                   true, &missing_spec),
               "HasWarmedFragmentShader misses absent spec_values on same LookupKey");
        spec_cache.Close();
        Expect(!spec_cache.IsDriverWarmed(), "Close resets driver_warmed=false");
        if (prev_dyn) {
            unsetenv("BB_GPL_FS_DYNAMIC_SPEC");
        } else {
            setenv("BB_GPL_FS_DYNAMIC_SPEC", "0", 1);
        }
        bb_env_invalidate_cache();
    }

    // Mismatched driver UUID invalidates stamp.
    PrecompileOptions bad_uuid = opts;
    bad_uuid.driver_pipeline_cache_uuid[0] ^= 0xFFu;
    Expect(!ShaderScanner::HasValidDriverWarmedStamp(bad_uuid),
           "HasValidDriverWarmedStamp false on driver UUID mismatch");
}

void TestGplMissDiagLedger(const std::filesystem::path& tmp_dir) {
    using namespace Vulkan::ShaderV2;
    setenv("BB_GPL_MISS_DIAG", "1", 1);
    ShaderScanner::ResetDiagRecords();

    const std::filesystem::path game_dir = tmp_dir / "diag_game";
    std::filesystem::create_directories(game_dir);
    WriteSyntheticOrbShdrFile(game_dir / "diag_vs.sb", 1u, 0xD1A60001ULL, kFullscreenVsCode);
    WriteSyntheticOrbShdrFile(game_dir / "diag_ps.sb", 0u, 0xD1A60002ULL, kFragmentPsCode);
    const Shader::Profile profile = MakeTestProfile();
    PrecompileOptions opts{};
    opts.game_dir = game_dir;
    opts.profile = &profile;
    opts.load_gpl_states = false;
    opts.use_spirv_cache = false;
    opts.compile_spirv = true;
    opts.compile_stage_libraries = false;
    opts.num_threads = 1;
    const PrecompileStats st = ShaderScanner::RunStartupPrecompile(opts);
    Expect(st.ran && ShaderScanner::HasCompletedPrecompile(),
           "BB_GPL_MISS_DIAG marks precompile completed");
    Expect(!ShaderScanner::IsPrecompileInProgress(),
           "BB_GPL_MISS_DIAG clears in-progress flag after RunStartupPrecompile");

    ShaderScanner::DiagProgramRecord vs_rec{};
    Expect(ShaderScanner::LookupDiagProgram(0xD1A60001ULL, u32(Shader::SwStage::Vertex), vs_rec),
           "BB_GPL_MISS_DIAG recorded scanned VS program");
    Expect(vs_rec.scanned && vs_rec.frontend_ok && !vs_rec.variants.empty(),
           "BB_GPL_MISS_DIAG recorded VS variant");

    ShaderScanner::DiagProgramRecord missing_rec{};
    Expect(!ShaderScanner::LookupDiagProgram(0x99999999ULL, u32(Shader::SwStage::Vertex),
                                             missing_rec),
           "BB_GPL_MISS_DIAG returns false for unscanned hash");

    Vulkan::GplPreRasterKey pr_key{};
    pr_key.vs_hash = 0x1234ULL;
    const std::string not_scanned_msg = Vulkan::FormatGplPreRasterMissDiag(
        0x99999999ULL, 0x1111ULL, pr_key, 64u, vk::PipelineLayout{}, nullptr, nullptr);
    Expect(not_scanned_msg.find("NOT_SCANNED") != std::string::npos,
           "FormatGplPreRasterMissDiag reports NOT_SCANNED");

    Vulkan::GplRuntimeStageDiag rt_vs_diag{};
    rt_vs_diag.valid = true;
    rt_vs_diag.ready = true;
    rt_vs_diag.subgroup_size = vs_rec.variants[0].subgroup_size;
    rt_vs_diag.num_buffers = vs_rec.variants[0].num_buffers;
    rt_vs_diag.float_modes = vs_rec.variants[0].float_modes;
    rt_vs_diag.ready_info = vs_rec.variants[0].ready_info;
    rt_vs_diag.vertex_info = *vs_rec.variants[0].vertex_info;
    rt_vs_diag.vertex_info->clip_disabled = !rt_vs_diag.vertex_info->clip_disabled;
    const std::string diff_msg = Vulkan::FormatGplPreRasterMissDiag(
        0xD1A60001ULL, 0x2222ULL, pr_key, 64u, vk::PipelineLayout{}, &vs_rec, &rt_vs_diag);
    Expect(diff_msg.find("clip_disabled") != std::string::npos,
           "FormatGplPreRasterMissDiag reports exact VertexStageInfo field diff");

    unsetenv("BB_GPL_MISS_DIAG");
    ShaderScanner::ResetDiagRecords();
}

void TestPrecompileDefaultsAndStageHashParity() {
    // 1. Defaults: SYNC=1, LIBS=1, V2_MODULES=1 (unless explicitly set to 0).
    for (const char* name : {"BB_SHADER_PRECOMPILE_SYNC", "BB_SHADER_PRECOMPILE_LIBS",
                             "BB_SHADER_PRECOMPILE_V2_MODULES"}) {
        unsetenv(name);
        Expect(!bb_env_off(name), std::string(name) + " defaults to enabled (not off)");
        setenv(name, "0", 1);
        Expect(bb_env_off(name), std::string(name) + "=0 disables it");
        unsetenv(name);
    }

    // Captured runtime key. The scanner used a different namespace-local hash combiner.
    ExpectEq(BinePs4::StageHashUtil::StageHash(0x34e8a281ULL, u32(Shader::SwStage::Vertex),
                                               0x10cb1c4caa864cf7ULL),
             0x60512d39ba8e30a3ULL, "Scanner preserves the runtime GPL key");
    // 2. stage_state_hash parity between ShaderScanner (ready_stage_state_hash) and
    //    PipelineCache::ReadyModule (V2Ready::StageState, including bits 43..46).
    const auto* ready_ops = BinePs4::Ready();
    Expect(ready_ops != nullptr && ready_ops->ready_stage_state_hash != nullptr,
           "BinePs4::Ready()->ready_stage_state_hash available");
    if (ready_ops == nullptr || ready_ops->ready_stage_state_hash == nullptr) {
        return;
    }

    constexpr u64 pgm_hash = 0x123456789abcdef0ULL;
    constexpr u64 base_sh = 0xdeadbeefcafebabeULL;
    constexpr u32 subgroup_size = 64u;
    constexpr u32 page_shift = 16u;
    const GcnV2::Spirv::FloatModes default_modes{};
    const u64 fm_hash = Vulkan::ShaderV2::FloatModesHash(default_modes);

    for (const bool needs_buf_off : {false, true}) {
        for (const Shader::SwStage sw_stage :
             {Shader::SwStage::Vertex, Shader::SwStage::Fragment}) {
            const bool allow_images = true;
            const bool verify = false;
            const bool scene_mip_bias = (sw_stage == Shader::SwStage::Fragment);
            const bool multistage = false;
            const bool flat_only = false;

            const u64 scanner_sh = ready_ops->ready_stage_state_hash(
                base_sh, pgm_hash, u32(sw_stage), subgroup_size, page_shift,
                allow_images ? 1 : 0, verify ? 1 : 0, scene_mip_bias ? 1 : 0,
                multistage ? 1 : 0, flat_only ? 1 : 0, needs_buf_off ? 1 : 0);

            u64 runtime_state = base_sh;
            runtime_state ^= needs_buf_off ? (1ull << 63) : 0ull;
            runtime_state = HashCombine(runtime_state, fm_hash);
            runtime_state = HashCombine(runtime_state, 0ull);
            runtime_state = HashCombine(runtime_state, 0ull);
            if (sw_stage == Shader::SwStage::Fragment) {
                runtime_state =
                    Vulkan::ShaderV2::BindlessStageStateForFragment(pgm_hash, runtime_state);
            }
            runtime_state = HashCombine(runtime_state, u64(subgroup_size));
            const u64 runtime_sh = Vulkan::V2Ready::StageState(
                runtime_state, page_shift, allow_images, verify, scene_mip_bias, multistage,
                flat_only);

            ExpectEq(scanner_sh, runtime_sh,
                     "ShaderScanner stage_state_hash matches V2Ready::StageState");

            // Non-zero RADV FloatModes (0x201) + non-zero buffer count parity:
            GcnV2::Spirv::FloatModes radv_modes{};
            radv_modes.denorm_flush32 = true;
            radv_modes.signed_zero_inf_nan32 = true;
            radv_modes.denorm_preserve16 = true;
            constexpr u32 num_buffers = 5u;
            const u32 fp_bits = BinePs4::StageInfoSerdes::PackFloatModeFlags(radv_modes);
            const u32 packed = u32(needs_buf_off) | ((fp_bits & 0x7FFFu) << 1) |
                               ((num_buffers & 0xFFFFu) << 16);
            const u64 unified_scanner_sh = ready_ops->ready_stage_state_hash(
                base_sh, pgm_hash, u32(sw_stage), subgroup_size, page_shift,
                allow_images ? 1 : 0, verify ? 1 : 0, scene_mip_bias ? 1 : 0,
                multistage ? 1 : 0, flat_only ? 1 : 0, static_cast<int32_t>(packed));
            u64 unified_rt_state = base_sh;
            unified_rt_state ^= needs_buf_off ? (1ull << 63) : 0ull;
            unified_rt_state =
                HashCombine(unified_rt_state, Vulkan::ShaderV2::FloatModesHash(radv_modes));
            unified_rt_state = HashCombine(unified_rt_state, u64(num_buffers));
            unified_rt_state = HashCombine(unified_rt_state, 0ull);
            if (sw_stage == Shader::SwStage::Fragment) {
                unified_rt_state =
                    Vulkan::ShaderV2::BindlessStageStateForFragment(pgm_hash, unified_rt_state);
            }
            unified_rt_state = HashCombine(unified_rt_state, u64(subgroup_size));
            const u64 unified_rt_sh = Vulkan::V2Ready::StageState(
                unified_rt_state, page_shift, allow_images, verify, scene_mip_bias, multistage,
                flat_only);
            ExpectEq(unified_scanner_sh, unified_rt_sh,
                     "Unified RdyStageStateHash matches runtime FloatModes + BufferFormatsState");
        }
    }

    // BB_GPL_FS_DYNAMIC_SPEC changes emitted Ready single-stage SPIR-V (OpSpecConstant vs dynamic
    // push-constant / row loads), so StageState must distinguish =1 and =0 to avoid cross-loading
    // incompatible cached .v2 modules (e.g. BGRA->RGBA swap on rollback).
    const char* prev_dyn = std::getenv("BB_GPL_FS_DYNAMIC_SPEC");
    const std::string prev_dyn_val = prev_dyn != nullptr ? std::string(prev_dyn) : std::string{};
    const bool had_dyn = prev_dyn != nullptr;
#ifndef _WIN32
    setenv("BB_GPL_FS_DYNAMIC_SPEC", "1", 1);
    const u64 ss_dyn_on =
        Vulkan::V2Ready::StageState(0x123456789abcdef0ull, 16u, true, false, false, false, false);
    const u64 ss_multi_on =
        Vulkan::V2Ready::StageState(0x123456789abcdef0ull, 16u, true, false, false, true, false);
    setenv("BB_GPL_FS_DYNAMIC_SPEC", "0", 1);
    const u64 ss_dyn_off =
        Vulkan::V2Ready::StageState(0x123456789abcdef0ull, 16u, true, false, false, false, false);
    const u64 ss_multi_off =
        Vulkan::V2Ready::StageState(0x123456789abcdef0ull, 16u, true, false, false, true, false);
    if (had_dyn) {
        setenv("BB_GPL_FS_DYNAMIC_SPEC", prev_dyn_val.c_str(), 1);
    } else {
        unsetenv("BB_GPL_FS_DYNAMIC_SPEC");
    }
    Expect(ss_dyn_on != ss_dyn_off,
           "V2Ready::StageState separates BB_GPL_FS_DYNAMIC_SPEC=1 and =0 for single-stage");
    ExpectEq(ss_multi_on, ss_multi_off,
             "V2Ready::StageState ignores BB_GPL_FS_DYNAMIC_SPEC for multistage");
#endif
}

} // namespace

int main() {
#ifdef _WIN32
    const int pid = 0;
#else
    const int pid = static_cast<int>(getpid());
#endif
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("bine_test_shader_scanner_" + std::to_string(pid));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    TestCompactPsHeader();
    TestGplStateCache(tmp_dir);
    TestGplSpirvCacheAndStamp(tmp_dir);
    TestShaderScanner(tmp_dir);
    TestGplMissDiagLedger(tmp_dir);
    TestPrecompileDefaultsAndStageHashParity();
    TestFossilizeWarmAndStamp(tmp_dir);

    std::filesystem::remove_all(tmp_dir, ec);

    if (failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("PASS: test_shader_scanner\n");
    return 0;
}
