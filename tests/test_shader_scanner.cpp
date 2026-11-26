// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Tests GplStateCache (gpl_states.bin round-trip, deduplication, version/fingerprint/ready-flags
// invalidation) and ShaderScanner (parallel OrbShdr scan, V2FrontEndCache warmup, canonical
// StageInfo + gpl_states.bin SPIR-V & GplManager compilation).

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "render/gpl_state_cache.h"
#include "render/pipeline_gpl.h"
#include "render/shader_scan.h"
#include "render/shader_scanner.h"
#include "render/v2_frontend_cache.h"
#include "render/v2_stage_synth.h"
#include "shader/abi_v2/spec_constants.h"
#include "shader/profile.h"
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
        Expect(ps_list[0].has_color_spec_constants && ps_list[0].color_spec_constants[0] == 42u,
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
    opts.profile = &profile;
    if (has_gpl_gpu) {
        opts.gpl_manager = gpl.get();
        opts.device = instance->GetDevice();
        opts.ready_layout = ready_layout;
    }

    const PrecompileStats run1 = ShaderScanner::RunStartupPrecompile(opts);
    Expect(run1.ran, "Run1 ran");
    ExpectEq(run1.programs_scanned, 4, "Run1 scanned 4 unique programs");
    ExpectEq(run1.frontend_warmed, 4, "Run1 warmed 4 FrontEnd entries");
    ExpectEq(run1.spirv_compiled, 4, "Run1 compiled 4 SPIR-V modules");
    ExpectEq(run1.compute_compiled, 1, "Run1 compiled 1 CS module");
    ExpectEq(run1.gpl_states_loaded, 0, "Run1 loaded 0 gpl_states.bin entries");
    if (has_gpl_gpu) {
        Expect(run1.pre_raster_compiled >= 2, "Run1 compiled >= 2 PreRaster GPL libraries");
        Expect(run1.fragment_shader_compiled >= 1, "Run1 compiled >= 1 FragmentShader GPL library");
        std::printf("ShaderScanner GPL GPU test: VS PreRaster=%llu, PS Fragment=%llu (%.1f ms)\n",
                    static_cast<unsigned long long>(run1.pre_raster_compiled),
                    static_cast<unsigned long long>(run1.fragment_shader_compiled), run1.wall_ms);
    } else {
        std::printf("ShaderScanner CPU-only test (no GPU/GPL on host): SPIR-V=%llu (%.1f ms)\n",
                    static_cast<unsigned long long>(run1.spirv_compiled), run1.wall_ms);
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

    // Run 2: warm startup loading gpl_states.bin
    V2FrontEndCache::Global().Clear();
    const PrecompileStats run2 = ShaderScanner::RunStartupPrecompile(opts);
    Expect(run2.ran, "Run2 ran");
    ExpectEq(run2.programs_scanned, 4, "Run2 scanned 4 unique programs");
    ExpectEq(run2.gpl_states_loaded, 1, "Run2 loaded 1 entry from gpl_states.bin");
    ExpectEq(run2.gpl_states_compiled, 1, "Run2 compiled 1 entry from gpl_states.bin");

    if (gpl) {
        gpl->Shutdown();
    }
    if (ready_layout && instance) {
        instance->GetDevice().destroyPipelineLayout(ready_layout, nullptr, d);
    }
    GplStateCache::Global().Clear();
    V2FrontEndCache::Global().Clear();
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

    TestGplStateCache(tmp_dir);
    TestShaderScanner(tmp_dir);

    std::filesystem::remove_all(tmp_dir, ec);

    if (failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("PASS: test_shader_scanner\n");
    return 0;
}
