// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: the auxiliary SPIR-V emitters (rect/quad list tessellation and the
// clip-distance discard fragment shader), and PopulateInfoFromV2 on synthetic vertex, fragment
// and compute programs. The modules are validated with SPIRV-Tools
// when it is linked (gcn-spirv-test's setup); the metadata is checked field by field, including
// a T#/S# pair read from a guest constant table and refreshed after the table changed.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <set>
#include <span>
#include <string_view>
#include <vector>

#include "gcn/formats.h"
#include "gcn/sharps.h"
#include "render/shader_v2.h"
#include "render/v2_stage_info.h"
#include "render/v2_vsharp_bind.h"
#include "render/v2_bind_image.h"
#include "shader/abi_v2/bindings.h"
#include "shader/frontend/copy_shader.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/profile.h"
// RuntimeInfo::Initialize memsets a struct with non-trivial members (stage unions with NSDMIs);
// the project's own TUs do not use -Wclass-memaccess, only this -Werror test does.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wclass-memaccess"
#endif
#include "shader/runtime_info.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "shader/v2/pipeline.h"
#include "render/pipeline_cache.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/spirv/spirv_aux.h"

// Declared at namespace scope, not inside the test's anonymous namespace: a nested
// `namespace Vulkan` there would hide the real one from every check below it.
namespace Vulkan {
bool BuildGeometryOutputs(const Shader::CopyShaderData& copy, u32 output_vertices,
                          u32 dwords_per_vertex,
                          std::vector<GcnV2::Spirv::GeometryOutput>& geometry_outputs,
                          std::string& refuse_reason, bool ring_offset_fix = true);
bool BuildGeometryConfig(const PipelineSelection& selection,
                         GcnV2::Spirv::GeometryInfo& geometry,
                         std::vector<GcnV2::Spirv::GeometryOutput>& geometry_outputs,
                         std::string& refuse_reason);
} // namespace Vulkan

namespace Vulkan::ShaderV2 {
std::string FormatPairMissingModuleReason(bool vs_present, bool fs_present, bool vs_state_ok,
                                          const std::string& vs_state_reason, u64 vs_key,
                                          u64 vs_pgm_hash, bool fs_state_ok,
                                          const std::string& fs_state_reason, u64 fs_key,
                                          u64 fs_pgm_hash);
} // namespace Vulkan::ShaderV2

extern "C" {
// test_gpu_runtime_stubs.cpp: the renderer tests have no guest process; a test installs the
// guest ranges the descriptor resolver asks about.
extern int (*bb_test_memory_is_mapped)(uintptr_t, uint64_t);
extern void (*bb_test_memory_read_backing)(uintptr_t, void*, uint64_t);
}

#ifdef BB_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.h>
#endif

namespace {

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view what) {
    if (got != want) {
        std::printf("FAIL: %s: got 0x%llx, want 0x%llx\n", std::string(what).c_str(),
                    (unsigned long long)got, (unsigned long long)want);
        ++failures;
    }
}

#ifdef BB_HAVE_SPIRV_TOOLS
bool Validate(const std::vector<u32>& words, spv_target_env env) {
    spv_context context = spvContextCreate(env);
    if (context == nullptr) {
        return false;
    }
    spv_diagnostic diagnostic = nullptr;
    spv_const_binary_t binary{words.data(), words.size()};
    const spv_result_t result = spvValidate(context, &binary, &diagnostic);
    if (result != SPV_SUCCESS && diagnostic != nullptr) {
        std::printf("FAIL: validator: %s\n",
                    diagnostic->error != nullptr ? diagnostic->error : "unknown");
    }
    if (diagnostic != nullptr) {
        spvDiagnosticDestroy(diagnostic);
    }
    spvContextDestroy(context);
    return result == SPV_SUCCESS;
}
#else
bool Validate(const std::vector<u32>& words, spv_target_env env) {
    (void)words;
    (void)env;
    return true;
}
#endif

/// The opcode sequence of a module: instruction headers from index 5 on (after the SPIR-V
/// header), in emission order. Two emitters build the same module structure when their opcode
/// sequences match; operand ids and names are compared by the validator and the field checks.
std::vector<u16> OpcodeSequence(std::span<const u32> words) {
    std::vector<u16> opcodes;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        opcodes.push_back(u16(words[at] & 0xffffu));
        at += length;
    }
    return opcodes;
}

/// The Location decorations a module declares (one per interface variable in these modules).
std::set<u32> DecoratedLocations(std::span<const u32> words) {
    std::set<u32> locations;
    constexpr u32 OpDecorate = 71;
    constexpr u32 DecorationLocation = 30;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        const u32 opcode = words[at] & 0xffffu;
        if (opcode == OpDecorate && length >= 4 && words[at + 2] == DecorationLocation) {
            locations.insert(words[at + 3]);
        }
        at += length;
    }
    return locations;
}

u32 CountOpcode(std::span<const u32> words, u32 opcode) {
    u32 count = 0;
    for (size_t at = 5; at < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == opcode) {
            ++count;
        }
        at += length;
    }
    return count;
}

bool HasDescriptorBinding(std::span<const u32> words, u32 set, u32 binding) {
    constexpr u32 OpDecorate = 71;
    constexpr u32 DecorationBinding = 33;
    constexpr u32 DecorationDescriptorSet = 34;
    for (size_t at = 5; at + 3 < words.size();) {
        const u32 length = words[at] >> 16;
        if (length == 0 || at + length > words.size()) {
            break;
        }
        if ((words[at] & 0xffffu) == OpDecorate && words[at + 2] == DecorationDescriptorSet &&
            words[at + 3] == set) {
            const u32 target = words[at + 1];
            for (size_t other = 5; other + 3 < words.size();) {
                const u32 other_length = words[other] >> 16;
                if (other_length == 0 || other + other_length > words.size()) {
                    break;
                }
                if ((words[other] & 0xffffu) == OpDecorate && words[other + 1] == target &&
                    words[other + 2] == DecorationBinding && words[other + 3] == binding) {
                    return true;
                }
                other += other_length;
            }
        }
        at += length;
    }
    return false;
}

Shader::HwFragmentRuntimeInfo FragmentInfo() {
    // Three interpolated slots at distinct locations, plus a defaulted (not declared) one and a
    // flat slot: the aux shaders must declare exactly the non-default slots, at their OFFSETs.
    Shader::HwFragmentRuntimeInfo fs{};
    fs.num_inputs = 4;
    fs.inputs[0].param_index = 2;
    fs.inputs[1].param_index = 5;
    fs.inputs[1].is_flat = true;
    fs.inputs[2].param_index = 9;
    fs.inputs[2].is_default = true;
    fs.inputs[3].param_index = 7;
    return fs;
}

void TestAuxTessShaders() {
    const Shader::HwFragmentRuntimeInfo fs = FragmentInfo();
    const std::set<u32> expected{2, 5, 7};
    struct Case {
        const char* name;
        GcnV2::Spirv::AuxTessKind kind;
    };
    const std::array cases{
        Case{"quad-list TCS", GcnV2::Spirv::AuxTessKind::QuadListTCS},
        Case{"rect-list TCS", GcnV2::Spirv::AuxTessKind::RectListTCS},
        Case{"passthrough TES", GcnV2::Spirv::AuxTessKind::PassthroughTES},
    };
    for (const Case& test : cases) {
        const std::vector<u32> v2 = GcnV2::Spirv::EmitAuxTessShader(test.kind, fs);
        Expect(!v2.empty(), std::string(test.name) + ": module produced");
        ExpectEq(v2.front(), 0x07230203u, std::string(test.name) + ": SPIR-V magic");
        Expect(Validate(v2, SPV_ENV_VULKAN_1_3), std::string(test.name) + ": validates");
        Expect(DecoratedLocations(v2) == expected,
               std::string(test.name) + ": input/output locations are the slots' OFFSETs");
    }

    // The quad-list control points are reordered (1, 2, 0, 3), the rect list's fourth vertex is
    // the interpolated one and the evaluation shader indexes int(v) * 2 + int(u); the two TCS
    // modules differ in structure, so they cannot be confused.
    const std::vector<u32> quad =
        GcnV2::Spirv::EmitAuxTessShader(GcnV2::Spirv::AuxTessKind::QuadListTCS, fs);
    const std::vector<u32> rect =
        GcnV2::Spirv::EmitAuxTessShader(GcnV2::Spirv::AuxTessKind::RectListTCS, fs);
    Expect(OpcodeSequence(quad) != OpcodeSequence(rect), "quad and rect TCS differ");
}

void TestDiscardFragmentShader() {
    struct Case {
        const char* name;
        std::array<Shader::OutputMap, 3> outputs;
        u32 clip_components;
        std::set<u32> locations;
    };
    const auto identity = [] {
        Shader::OutputMap map{};
        map[0] = Shader::Output::RenderTargetIndex;
        map[1] = Shader::Output::PointSize;
        map[2] = Shader::Output::ViewportIndex;
        map[3] = Shader::Output::None;
        return map;
    };
    Case one{};
    one.name = "one clip distance location";
    one.outputs[0] = identity();
    one.outputs[0][1] = Shader::Output::ClipDist0;
    one.outputs[1] = identity();
    one.outputs[2] = identity();
    one.clip_components = 1;
    one.locations = {0};

    Case two{};
    two.name = "two clip distance locations";
    two.outputs[0] = identity();
    two.outputs[0][0] = Shader::Output::ClipDist0;
    two.outputs[0][3] = Shader::Output::ClipDist7;
    two.outputs[1] = identity();
    two.outputs[2] = identity();
    two.outputs[2][2] = Shader::Output::ClipDist3;
    two.clip_components = 3;
    two.locations = {0, 2};

    for (const Case& test : std::array{one, two}) {
        const std::vector<u32> v2 = GcnV2::Spirv::EmitDiscardFragmentShader(test.outputs);
        Expect(!v2.empty(), std::string(test.name) + ": module produced");
        Expect(Validate(v2, SPV_ENV_VULKAN_1_3), std::string(test.name) + ": validates");
        Expect(DecoratedLocations(v2) == test.locations,
               std::string(test.name) + ": one input per clip plane location");
        // One demote per negative plane, in the clip component's location.
        ExpectEq(CountOpcode(v2, 5380), test.clip_components,
                 std::string(test.name) + ": one OpDemoteToHelperInvocationEXT per clip component");
    }
}

// --- synthetic GCN programs ---------------------------------------------------------------
// The test encodes the handful of instructions each program needs from the ISA layouts the
// decoder uses (gcn/decoder.cpp), instead of going through the old translator.

u32 Sop1(u32 opcode, u32 ssrc) {
    return (0x17Du << 23) | (opcode << 8) | (ssrc & 0xFFu);
}

u32 Sopp(u32 opcode, u32 simm16 = 0) {
    return (0x17Fu << 23) | (opcode << 16) | (simm16 & 0xFFFFu);
}

/// S_LOAD_DWORDX4: SBASE is a scalar pair index (the old and v2 decoders multiply it by two).
u32 Smrd(u32 opcode, u32 sbase_pair, u32 sdst, u32 offset_dwords, bool immediate) {
    return (0x18u << 27) | (opcode << 22) | ((sbase_pair & 0x3Fu) << 9) |
           ((sdst & 0x7Fu) << 15) | (immediate ? (1u << 8) : 0u) | (offset_dwords & 0xFFu);
}

u32 Vopc(u32 opcode, u32 vsrc0, u32 vsrc1) {
    return (0x3Eu << 25) | (opcode << 17) | (vsrc0 & 0xFFu) | ((vsrc1 & 0xFFu) << 9);
}

u32 Vop2(u32 opcode, u32 src0, u32 vsrc1, u32 vdst) {
    return (opcode << 25) | (src0 & 0x1FFu) | ((vsrc1 & 0xFFu) << 9) | ((vdst & 0xFFu) << 17);
}

u32 Vintrp(u32 opcode, u32 vsrc0, u32 vdst, u32 attr, u32 chan) {
    return (0x32u << 26) | (opcode << 16) | (vsrc0 & 0xFFu) | ((vdst & 0xFFu) << 18) |
           ((chan & 3u) << 8) | ((attr & 0x3Fu) << 10);
}

u64 Exp(u32 target, u32 en, bool vm, std::array<u32, 4> vgprs) {
    u64 word = (0x3Eull << 26) | (u64(target) << 4) | (en & 0xFu);
    if (vm) {
        word |= 1ull << 12;
    }
    for (u32 i = 0; i < 4; ++i) {
        word |= u64(vgprs[i] & 0xFFu) << (32 + 8 * i);
    }
    return word;
}

u64 Mimg(u32 opcode, u32 dmask, u32 vaddr, u32 vdst, u32 srsrc, u32 ssamp) {
    u64 word = (0x3Cull << 26) | (u64(opcode) << 18) | (u64(dmask & 0xFu) << 8);
    word |= u64(vaddr & 0xFFu) << 32;
    word |= u64(vdst & 0xFFu) << 40;
    word |= u64(srsrc & 0x1Fu) << 48;
    word |= u64(ssamp & 0x1Fu) << 53;
    return word;
}

/// DS_SWIZZLE_B32: DS opcode 53, encoding 0x36; the swizzle fields are OFFSET0/OFFSET1
/// (the old and v2 translators read the mode from them).
u64 DsSwizzle(u32 offset0, u32 offset1, u32 vaddr, u32 vdst) {
    return (0x36ull << 26) | (53ull << 18) | (u64(offset0 & 0xFFu)) |
           (u64(offset1 & 0xFFu) << 8) | (u64(vaddr & 0xFFu) << 32) |
           (u64(vdst & 0xFFu) << 56);
}

/// MUBUF 64-bit encoding (encoding 0x38): buffer_load/store/atomic with VADDR, VDATA, SRSRC, SOFFSET.
u64 Mubuf(u32 opcode, u32 vaddr, u32 vdata, u32 srsrc_group, u32 soffset, u32 offset = 0,
          bool offen = false) {
    u64 word = (0x38ull << 26) | (u64(opcode & 0x7Fu) << 18) | u64(offset & 0xFFFu) |
               (offen ? (1ull << 12) : 0ull);
    word |= (u64(vaddr & 0xFFu) << 32) | (u64(vdata & 0xFFu) << 40) |
            (u64(srsrc_group & 0x1Fu) << 48) | (u64(soffset & 0xFFu) << 56);
    return word;
}

void Append(std::vector<u32>& words, u32 instruction) {
    words.push_back(instruction);
}

/// The 64-bit encodings (EXP, MIMG): low dword, then high dword.
void AppendWide(std::vector<u32>& words, u64 instruction) {
    words.push_back(u32(instruction));
    words.push_back(u32(instruction >> 32));
}

constexpr u32 OpS_END_PGM = 1;
constexpr u32 OpS_SWAPPC_B64 = 33;
constexpr u32 OpS_LOAD_DWORDX4 = 2;
constexpr u32 OpS_BARRIER = 10;
constexpr u32 OpV_INTERP_P2_F32 = 1;
constexpr u32 OpV_MBCNT_LO_U32_B32 = 35;
constexpr u32 OpIMAGE_SAMPLE = 32;
constexpr u32 OpIMAGE_STORE = 8;
constexpr u32 OpV_CMPX_GT_F32 = 20;
constexpr u32 OpV_CMPX_EQ_U32 = 210; // writes EXEC, so SSA DCE cannot drop the ballot
constexpr u32 NullTarget = 9;
constexpr u32 Position0Target = 12;
constexpr u32 Param0Target = 32;

std::array<u32, 2> PointerHalf(const void* address) {
    const u64 value = reinterpret_cast<std::uintptr_t>(address);
    return {u32(value), u32(value >> 32)};
}

/// A valid 2-D float T#: the test compares the sharp the metadata returns with it.
Gcn::Image MakeImage(u32 width, u32 height) {
    Gcn::Image image{};
    image.base_address = 0x12345;
    image.width = width;
    image.height = height;
    image.data_format = u64(Gcn::DataFormat::Format8_8_8_8);
    image.num_format = u64(Gcn::NumberFormat::Unorm);
    image.dst_sel_x = u64(Gcn::CompSwizzle::Red);
    image.dst_sel_y = u64(Gcn::CompSwizzle::Green);
    image.dst_sel_z = u64(Gcn::CompSwizzle::Blue);
    image.dst_sel_w = u64(Gcn::CompSwizzle::Alpha);
    image.type = u64(Gcn::ImageType::Color2D);
    return image;
}

// The T#/S# table this test builds lives in host memory; the v2 descriptor resolver asks the
// runtime whether the guest range is mapped, so the test answers for exactly that range.
uintptr_t GuestTableLo = 0;
uint64_t GuestTableBytes = 0;

int GuestTableMapped(uintptr_t address, uint64_t size) {
    return address >= GuestTableLo && address + size <= GuestTableLo + GuestTableBytes;
}

void GuestTableRead(uintptr_t address, void* out, uint64_t size) {
    std::memcpy(out, reinterpret_cast<const void*>(address), size);
}

Gcn::Sampler MakeSampler() {
    Gcn::Sampler sampler{};
    sampler.clamp_x = Gcn::ClampMode::Wrap;
    sampler.clamp_y = Gcn::ClampMode::Mirror;
    sampler.clamp_z = Gcn::ClampMode::ClampLastTexel;
    sampler.filter_mode = Gcn::FilterMode::Blend;
    sampler.min_lod = 0;
    sampler.max_lod = 12;
    return sampler;
}

void TestFragmentSrgbDegamma() {
    // A plain 2-D float sRGB T# with a FORCE_DEGAMMA S# is stage state even though it looks
    // like the ABI's default view: the host decodes sRGB, so the module must see is_srgb and
    // skip its own software decode (v1's `img.GetNumberFmt() != Srgb`).
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    std::array<u32, 12> table{};
    Gcn::Image image = MakeImage(64, 32);
    image.num_format = u64(Gcn::NumberFormat::Srgb);
    std::memcpy(table.data(), &image, sizeof(image));
    Gcn::Sampler sampler = MakeSampler();
    sampler.force_degamma = 1;
    std::memcpy(table.data() + 8, &sampler, sizeof(sampler));
    GuestTableLo = reinterpret_cast<uintptr_t>(table.data());
    GuestTableBytes = sizeof(table);
    bb_test_memory_is_mapped = GuestTableMapped;
    bb_test_memory_read_backing = GuestTableRead;
    const auto table_pointer = PointerHalf(table.data());
    user_data[2] = table_pointer[0];
    user_data[3] = table_pointer[1];

    std::vector<u32> code;
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 4, 0, true));  // T# dwords 0..3 from s[2:3]
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 8, 4, true));  // T# dwords 4..7
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 12, 8, true)); // S# at s[12:15]
    Append(code, Vintrp(OpV_INTERP_P2_F32, 0, 4, 0, 0));  // Param 0, smooth
    AppendWide(code, Mimg(OpIMAGE_SAMPLE, 0xF, 8, 10, 1, 3));
    AppendWide(code, Exp(0, 0xF, false, {0, 1, 2, 3}));
    Append(code, Sopp(OpS_END_PGM));

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
    runtime.hw.fs.addr_flags.persp_center_ena = 1;
    runtime.hw.fs.num_inputs = 1;
    runtime.hw.fs.inputs[0].param_index = 2;
    const Shader::Profile profile{};
    const auto params = Shader::ShaderParams{
        std::span<const u32, 16>{user_data}, std::span<const u32>{code}, 0xBEAD5ull};
    Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};
    Expect(Vulkan::PopulateInfoFromV2(info, code, runtime, profile), "srgb: populates");
    GcnV2::Spirv::FragmentStageInfo stage{};
    std::string reason;
    Expect(Vulkan::ShaderV2::BuildFragmentStageInfo(info, runtime, profile, code, stage, reason),
           "srgb: stage info builds");
    ExpectEq(stage.images.size(), 1, "srgb+degamma: the image specialization is kept");
    if (stage.images.size() == 1) {
        Expect(stage.images[0].is_srgb, "srgb+degamma: the module is told the view decodes");
    }
}

/// The v2 module key names a T#'s exact sampled class (UInt vs SInt). v1's ImageSpecialization
/// keeps only is_integer and num_conversion, which are the same for Uint and Sint (an 8-bit
/// format maps both to None): a draw that only changed the class used to take the remembered
/// pipeline of the other one. The stage state the memo now compares must separate them.
void TestModuleStageStateFragmentClass() {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    std::array<u32, 12> table{};
    Gcn::Image image = MakeImage(64, 32);
    image.num_format = u64(Gcn::NumberFormat::Uint);
    std::memcpy(table.data(), &image, sizeof(image));
    const Gcn::Sampler sampler = MakeSampler();
    std::memcpy(table.data() + 8, &sampler, sizeof(sampler));
    GuestTableLo = reinterpret_cast<uintptr_t>(table.data());
    GuestTableBytes = sizeof(table);
    bb_test_memory_is_mapped = GuestTableMapped;
    bb_test_memory_read_backing = GuestTableRead;
    const auto table_pointer = PointerHalf(table.data());
    user_data[2] = table_pointer[0];
    user_data[3] = table_pointer[1];

    std::vector<u32> code;
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 4, 0, true));  // T# dwords 0..3 from s[2:3]
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 8, 4, true));  // T# dwords 4..7
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 12, 8, true)); // S# at s[12:15]
    Append(code, Vintrp(OpV_INTERP_P2_F32, 0, 4, 0, 0));  // Param 0, smooth
    AppendWide(code, Mimg(OpIMAGE_SAMPLE, 0xF, 8, 10, 1, 3));
    AppendWide(code, Exp(0, 0xF, false, {0, 1, 2, 3}));
    Append(code, Sopp(OpS_END_PGM));

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
    runtime.hw.fs.addr_flags.persp_center_ena = 1;
    runtime.hw.fs.num_inputs = 1;
    runtime.hw.fs.inputs[0].param_index = 2;
    const Shader::Profile profile{};
    const auto params = Shader::ShaderParams{
        std::span<const u32, 16>{user_data}, std::span<const u32>{code}, 0xC1A55ull};
    Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};
    Expect(Vulkan::PopulateInfoFromV2(info, code, runtime, profile), "class: populates");
    ExpectEq(info.images.size(), 1, "class: one image");

    const Gcn::Image uint_sharp = info.images[0].GetSharp(info);
    ExpectEq(u32(uint_sharp.GetNumberFmt()), u32(Gcn::NumberFormat::Uint),
             "class: the T# reads as Uint");
    u64 uint_state = 0;
    std::string reason;
    GcnV2::Spirv::FragmentStageInfo uint_stage{};
    Expect(Vulkan::ShaderV2::ModuleStageState(info, runtime, profile, Gcn::VsOutputControl{}, {},
                                              code, uint_state, nullptr, &uint_stage, nullptr,
                                              reason),
           "class: stage state builds");
    Expect(uint_state != 0, "class: the module state is not empty");
    ExpectEq(uint_stage.images.size(), 1, "class: the image specialization is kept");
    if (uint_stage.images.size() == 1) {
        Expect(uint_stage.images[0].sample == GcnV2::Spirv::ImageSampleClass::UInt,
               "class: the module is told the T# is unsigned");
    }

    image.num_format = u64(Gcn::NumberFormat::Sint);
    std::memcpy(table.data(), &image, sizeof(image));
    info.RefreshFlatBuf(); // the T# the sharp is read from is the flattened table
    const Gcn::Image sint_sharp = info.images[0].GetSharp(info);
    ExpectEq(u32(sint_sharp.GetNumberFmt()), u32(Gcn::NumberFormat::Sint),
             "class: the T# now reads as Sint");
    u64 sint_state = 0;
    GcnV2::Spirv::FragmentStageInfo sint_stage{};
    Expect(Vulkan::ShaderV2::ModuleStageState(info, runtime, profile, Gcn::VsOutputControl{}, {},
                                              code, sint_state, nullptr, &sint_stage, nullptr,
                                              reason),
           "class: stage state builds after the table change");
    if (sint_stage.images.size() == 1) {
        Expect(sint_stage.images[0].sample == GcnV2::Spirv::ImageSampleClass::SInt,
               "class: the module is told the T# is signed");
    }
    Expect(sint_state != 0 && sint_state != uint_state,
           "class: UInt and SInt T#s are different module states");
    // The v1 image specialization cannot tell them apart: every field it copies is equal, so
    // the entry memo had one pipeline for both.
    ExpectEq(u32(Gcn::IsInteger(uint_sharp.GetNumberFmt())),
             u32(Gcn::IsInteger(sint_sharp.GetNumberFmt())), "class: v1 is_integer is the same");
    ExpectEq(u32(uint_sharp.GetNumberConversion()), u32(sint_sharp.GetNumberConversion()),
             "class: v1 num_conversion is the same");
    ExpectEq(u32(uint_sharp.GetViewType(false)), u32(sint_sharp.GetViewType(false)),
             "class: v1 image type is the same");
    Expect(uint_sharp.DstSelect() == sint_sharp.DstSelect(), "class: v1 dst_select is the same");
}

/// A host without fragment barycentrics (Pascal) has no exact interpolation of an integer
/// attribute. The stage used to refuse such programs (fs_integer_interp); the v2 IR pass applies
/// the old backend's scale instead, so the stage builds and its flag is module content: a module
/// built with it must not be reused by a host without it.
void TestIntegerInterpolationStage() {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    std::vector<u32> code;
    Append(code, Vintrp(OpV_INTERP_P2_F32, 0, 4, 0, 0)); // Param 0, smooth (v0 = barycentric I)
    Append(code, Sopp(OpS_END_PGM));

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
    runtime.hw.fs.addr_flags.persp_center_ena = 1;
    runtime.hw.fs.num_inputs = 1;
    runtime.hw.fs.inputs[0].param_index = 0;
    const Shader::Profile plain{};
    Shader::Profile pascal = plain;
    pascal.needs_integer_interpolation_fix = true;
    const auto params = Shader::ShaderParams{
        std::span<const u32, 16>{user_data}, std::span<const u32>{code}, 0x1A7E2ull};
    Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};
    Expect(Vulkan::PopulateInfoFromV2(info, code, runtime, plain), "integer interp: populates");

    GcnV2::Spirv::FragmentStageInfo stage{};
    std::string reason;
    Expect(Vulkan::ShaderV2::BuildFragmentStageInfo(info, runtime, pascal, code, stage, reason),
           "integer interp: a Pascal host builds the stage (no fs_integer_interp refusal)");
    Expect(stage.integer_interpolation_fix, "integer interp: the stage asks for the IR fix");

    GcnV2::Spirv::FragmentStageInfo plain_stage{};
    Expect(Vulkan::ShaderV2::BuildFragmentStageInfo(info, runtime, plain, code, plain_stage,
                                                    reason),
           "integer interp: a host with barycentrics builds the stage");
    Expect(!plain_stage.integer_interpolation_fix,
           "integer interp: the other host does not ask for it");
    Expect(Vulkan::ShaderV2::FragmentStageHash(stage) !=
               Vulkan::ShaderV2::FragmentStageHash(plain_stage),
           "integer interp: the flag is part of the stage hash");
}

/// A fetch attribute's exact number format and conversion are module content beyond v1's number
/// class: a 32-bit V# read as Unorm remaps to Uint and asks the module for Uint32ToUnorm, one
/// read as Uint remaps to Uint and needs no conversion. v1's VsAttribSpecialization keeps only
/// the class (Uint for both). The module key and the entry memo must separate the two states.
void TestModuleStageStateVertexFormat() {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    std::array<u32, 4> table{};
    static_assert(sizeof(Gcn::Buffer) == sizeof(table));
    Gcn::Buffer buffer{};
    buffer.base_address = 0x4000;
    buffer.stride = 16;
    buffer.num_records = 4;
    buffer.dst_sel_x = u64(Gcn::CompSwizzle::Red);
    buffer.dst_sel_y = u64(Gcn::CompSwizzle::Green);
    buffer.dst_sel_z = u64(Gcn::CompSwizzle::Blue);
    buffer.dst_sel_w = u64(Gcn::CompSwizzle::Alpha);
    buffer.num_format = u64(Gcn::NumberFormat::Unorm);
    buffer.data_format = u64(Gcn::DataFormat::Format32);
    std::memcpy(table.data(), &buffer, sizeof(buffer));
    // The fetch shader: s_load_dwordx4 s[4:7], s[0:1], 0 (the V# table), one
    // buffer_load_format_xyzw v1, v0, s[4:7], then s_setpc_b64 s[2:3]. The untyped (MUBUF)
    // format load keeps the V#'s own number format, so the table can carry Unorm (32-bit unorm
    // is not a host format) and the v2 stage reads Uint32ToUnorm from it.
    std::array<u32, 4> fetch_code{};
    fetch_code[0] = Smrd(OpS_LOAD_DWORDX4, 0, 4, 0, true);
    const u64 load = (0x38ull << 26) | (3ull << 18) | (u64(1) << 40) | (u64(1) << 48);
    fetch_code[1] = u32(load);
    fetch_code[2] = u32(load >> 32);
    constexpr u32 OpS_SETPC_B64 = 32;
    fetch_code[3] = Sop1(OpS_SETPC_B64, 2);
    const auto table_pointer = PointerHalf(table.data());
    const auto fetch_pointer = PointerHalf(fetch_code.data());
    user_data[0] = table_pointer[0];
    user_data[1] = table_pointer[1];
    user_data[2] = fetch_pointer[0];
    user_data[3] = fetch_pointer[1];

    std::vector<u32> code;
    Append(code, Sop1(OpS_SWAPPC_B64, 2));
    AppendWide(code, Exp(Position0Target, 0xF, false, {0, 1, 2, 3}));
    Append(code, Sopp(OpS_END_PGM));

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Vertex, Shader::SwStage::Vertex);
    runtime.props.num_input_vgprs = 3;
    const Shader::Profile profile{};
    const auto params = Shader::ShaderParams{
        std::span<const u32, 16>{user_data}, std::span<const u32>{code}, 0xF0F0ull};
    Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};
    Expect(Vulkan::PopulateInfoFromV2(info, code, runtime, profile), "attr format: populates");
    Expect(info.has_fetch_shader && !info.fetch_shader_invalid,
           "attr format: the fetch shader decodes");
    const Shader::Gcn::FetchShaderData* fetch = Shader::Gcn::ParseFetchShaderRef(info);
    Expect(fetch != nullptr && fetch->attributes.size() == 1,
           "attr format: one fetch attribute");
    if (fetch == nullptr || fetch->attributes.size() != 1) {
        return;
    }
    const Gcn::VsOutputControl output_control{};
    GcnV2::Spirv::VertexStageInfo unorm_stage{};
    std::string reason;
    Expect(Vulkan::ShaderV2::BuildVertexStageInfo(info, runtime, profile, output_control, {}, code,
                                                  unorm_stage, reason),
           "attr format: the Unorm stage builds");
    ExpectEq(unorm_stage.attributes.size(), 1, "attr format: one stage attribute");
    if (unorm_stage.attributes.size() == 1) {
        ExpectEq(u32(unorm_stage.attributes[0].number_format),
                 u32(Gcn::NumberFormat::Uint), "attr format: Unorm remaps to Uint");
        ExpectEq(u32(unorm_stage.attributes[0].number_conversion),
                 u32(Gcn::NumberConversion::Uint32ToUnorm),
                 "attr format: the module converts the 32-bit unorm");
    }
    u64 unorm_state = 0;
    Expect(Vulkan::ShaderV2::ModuleStageState(info, runtime, profile, output_control, {}, code,
                                              unorm_state, nullptr, nullptr, nullptr, reason),
           "attr format: the Unorm module state builds");

    const Gcn::Buffer unorm_sharp = fetch->attributes[0].GetSharp(info);
    buffer.num_format = u64(Gcn::NumberFormat::Uint);
    std::memcpy(table.data(), &buffer, sizeof(buffer));
    const Gcn::Buffer uint_sharp = fetch->attributes[0].GetSharp(info);
    ExpectEq(u32(uint_sharp.GetNumberFmt()), u32(Gcn::NumberFormat::Uint),
             "attr format: the Uint V# remaps to Uint");
    ExpectEq(u32(uint_sharp.GetNumberConversion()), u32(Gcn::NumberConversion::None),
             "attr format: the Uint V# needs no conversion");
    GcnV2::Spirv::VertexStageInfo uint_stage{};
    Expect(Vulkan::ShaderV2::BuildVertexStageInfo(info, runtime, profile, output_control, {}, code,
                                                  uint_stage, reason),
           "attr format: the Uint stage builds");
    if (uint_stage.attributes.size() == 1) {
        ExpectEq(u32(uint_stage.attributes[0].number_conversion),
                 u32(Gcn::NumberConversion::None), "attr format: no conversion in the module");
    }
    u64 uint_state = 0;
    Expect(Vulkan::ShaderV2::ModuleStageState(info, runtime, profile, output_control, {}, code,
                                              uint_state, nullptr, nullptr, nullptr, reason),
           "attr format: the Uint module state builds");
    Expect(unorm_state != 0 && uint_state != 0 && unorm_state != uint_state,
           "attr format: Unorm/32 and Uint/32 are different module states");
    Expect(Vulkan::ShaderV2::VertexStageHash(unorm_stage) !=
               Vulkan::ShaderV2::VertexStageHash(uint_stage),
           "attr format: the stage hashes differ");
    // The v1 attribute specialization cannot tell them apart: the class and the swizzle are the
    // same, and it stores no number conversion.
    Expect(Gcn::GetNumberClass(unorm_sharp.GetNumberFmt()) ==
               Gcn::GetNumberClass(uint_sharp.GetNumberFmt()),
           "attr format: v1 number class is the same");
    Expect(unorm_sharp.DstSelect() == uint_sharp.DstSelect(),
           "attr format: v1 dst_select is the same");
}

void TestVertexInfo() {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    // The minimal fetch shader: s_setpc_b64 s[0:1], no attributes (tests/test_fetch_shader.cpp).
    std::array<u32, 4> fetch_code{};
    fetch_code[0] = (0x17Du << 23) | (32u << 8);
    const auto pointer = PointerHalf(fetch_code.data());
    user_data[0] = pointer[0];
    user_data[1] = pointer[1];

    std::vector<u32> code;
    Append(code, Sop1(OpS_SWAPPC_B64, 0));
    AppendWide(code, Exp(Position0Target, 0xF, false, {0, 1, 2, 3}));
    AppendWide(code, Exp(Param0Target, 0x1, false, {4, 0, 0, 0}));
    AppendWide(code, Exp(Param0Target + 1, 0x1, false, {5, 0, 0, 0}));
    Append(code, Sopp(OpS_END_PGM));

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Vertex, Shader::SwStage::Vertex);
    runtime.props.num_input_vgprs = 3;
    const Shader::Profile profile{};
    const auto params = Shader::ShaderParams{
        std::span<const u32, 16>{user_data}, std::span<const u32>{code}, 0xF00Dull};
    Shader::Info info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, params};
    Expect(Vulkan::PopulateInfoFromV2(info, code, runtime, profile), "vertex: populates");
    Expect(!info.translation_failed, "vertex: not a translation failure");
    Expect(info.has_fetch_shader, "vertex: fetch shader found");
    ExpectEq(info.fetch_shader_sgpr_base, 0, "vertex: fetch shader SGPR pair");
    Expect(!info.fetch_shader_invalid, "vertex: valid fetch shader");
    Expect(info.stores.GetAny(Shader::IR::Attribute::Position0), "vertex: position exported");
    Expect(info.stores.GetAny(Shader::IR::Attribute::Param0), "vertex: param 0 exported");
    Expect(info.stores.GetAny(Shader::IR::Attribute(u32(Shader::IR::Attribute::Param0) + 1)), "vertex: param 1 exported");
    Expect(!info.stores.GetAny(Shader::IR::Attribute(u32(Shader::IR::Attribute::Param0) + 2)), "vertex: param 2 not exported");
    ExpectEq(info.mrt_mask, 0, "vertex: no render targets");
    // The S_SWAPPC_B64 pointer pair is not an IR user-data read (v1's EmitFetch consumes it), so
    // it must not appear in the pushed set.
    ExpectEq(info.ud_mask.mask, 0, "vertex: fetch pointer pair excluded from the user-data mask");
    ExpectEq(info.srt_info.flattened_bufsize_dw, Shader::NUM_USER_DATA_REGS,
             "vertex: flat buffer is the user data");
    ExpectEq(info.flattened_ud_buf.size(), Shader::NUM_USER_DATA_REGS,
             "vertex: flat buffer filled");

    // The same program with a null fetch shader pointer: ParseFetchShader fails, the stage is
    // flagged exactly as TranslateProgram does and the builder still returns true.
    std::array<u32, Shader::ShaderParams::NumShaderUserData> broken_user_data{};
    const auto broken_params = Shader::ShaderParams{
        std::span<const u32, 16>{broken_user_data}, std::span<const u32>{code}, 0xF00Eull};
    Shader::Info broken{Shader::HwStage::Vertex, Shader::SwStage::Vertex, broken_params};
    Expect(Vulkan::PopulateInfoFromV2(broken, code, runtime, profile),
           "vertex/invalid fetch: the draw is skipped, not a translation failure");
    Expect(broken.has_fetch_shader, "vertex/invalid fetch: fetch shader found");
    Expect(broken.fetch_shader_invalid, "vertex/invalid fetch: flagged invalid");
    Expect(!broken.translation_failed, "vertex/invalid fetch: not a translation failure");
}

void TestFragmentInfo() {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    // The guest constant table s[2:3] points at: the T# (8 dwords) then the S# (4 dwords).
    std::array<u32, 12> table{};
    const Gcn::Image image = MakeImage(64, 32);
    std::memcpy(table.data(), &image, sizeof(image));
    const Gcn::Sampler sampler = MakeSampler();
    std::memcpy(table.data() + 8, &sampler, sizeof(sampler));
    const auto table_pointer = PointerHalf(table.data());
    user_data[2] = table_pointer[0];
    user_data[3] = table_pointer[1];

    std::vector<u32> code;
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 4, 0, true));  // T# dwords 0..3 from s[2:3]
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 8, 4, true));  // T# dwords 4..7
    Append(code, Smrd(OpS_LOAD_DWORDX4, 1, 12, 8, true)); // S# at s[12:15]
    Append(code, Vintrp(OpV_INTERP_P2_F32, 0, 4, 0, 0));  // Param 0, smooth (v0 = barycentric I)
    AppendWide(code, Mimg(OpIMAGE_SAMPLE, 0xF, 8, 10, 1, 3));
    Append(code, Vopc(OpV_CMPX_GT_F32, 8, 9));
    AppendWide(code, Exp(NullTarget, 0x1, true, {8, 0, 0, 0})); // EXP null vm=1: the discard
    AppendWide(code, Exp(0, 0xF, false, {0, 1, 2, 3}));         // mrt0
    AppendWide(code, Exp(1, 0x3, false, {0, 1, 0, 0}));         // mrt1 xy
    Append(code, Sopp(OpS_END_PGM));

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
    runtime.hw.fs.addr_flags.persp_center_ena = 1; // v0/v1: Smooth I/J
    runtime.hw.fs.num_inputs = 1;
    runtime.hw.fs.inputs[0].param_index = 2;
    const Shader::Profile profile{};
    const auto params = Shader::ShaderParams{
        std::span<const u32, 16>{user_data}, std::span<const u32>{code}, 0xBEADull};
    Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};
    Expect(Vulkan::PopulateInfoFromV2(info, code, runtime, profile), "fragment: populates");
    ExpectEq(info.mrt_mask, 0b11, "fragment: two render targets");
    Expect(info.has_discard, "fragment: EXP null vm discards");
    Expect(info.stores.GetAny(Shader::IR::Attribute::RenderTarget0), "fragment: mrt0 stored");
    Expect(info.stores.GetAny(Shader::IR::Attribute::RenderTarget1), "fragment: mrt1 stored");
    Expect(info.stores.Get(Shader::IR::Attribute::RenderTarget1, 1),
           "fragment: mrt1.y stored");
    Expect(!info.stores.Get(Shader::IR::Attribute::RenderTarget1, 2),
           "fragment: mrt1.z not stored");
    Expect(info.loads.GetAny(Shader::IR::Attribute::Param0), "fragment: Param0 loaded");
    Expect(info.fs_interpolation[0].primary == Shader::Qualifier::Smooth,
           "fragment: Param0 is smooth");
    Expect(info.fs_interpolation[0].auxiliary == Shader::Qualifier::None,
           "fragment: no auxiliary qualifier");
    Expect(!info.has_storage_images, "fragment: no storage image");
    ExpectEq(info.buffers.size(), 0, "fragment: no buffer resources");
    ExpectEq(info.images.size(), 1, "fragment: one image");
    ExpectEq(info.samplers.size(), 1, "fragment: one sampler");
    if (info.images.size() == 1) {
        const Gcn::Image sharp = info.images[0].GetSharp(info);
        ExpectEq(sharp.base_address, image.base_address, "fragment: T# base address");
        ExpectEq(sharp.width, image.width, "fragment: T# width");
        ExpectEq(sharp.height, image.height, "fragment: T# height");
        ExpectEq(sharp.data_format, image.data_format, "fragment: T# data format");
        ExpectEq(sharp.type, image.type, "fragment: T# type");
    }
    if (info.samplers.size() == 1) {
        const Gcn::Sampler sharp = info.samplers[0].GetSharp(info);
        ExpectEq(u32(sharp.clamp_x), u32(sampler.clamp_x), "fragment: S# clamp x");
        ExpectEq(u32(sharp.clamp_y), u32(sampler.clamp_y), "fragment: S# clamp y");
        ExpectEq(u32(sharp.filter_mode), u32(sampler.filter_mode),
                 "fragment: S# filter mode");
    }
    // The table dwords are appended after the user data and the table pointer pair is a real
    // user-data read (the S_LOAD's address), so it is in the mask.
    ExpectEq(info.ud_mask.mask, (1u << 2) | (1u << 3),
             "fragment: user-data mask is the table pointer pair");
    ExpectEq(info.srt_info.flattened_bufsize_dw, Shader::NUM_USER_DATA_REGS + 12,
             "fragment: flat buffer holds the table dwords");
    ExpectEq(info.flattened_ud_buf.size(), Shader::NUM_USER_DATA_REGS + 12,
             "fragment: flat buffer filled");

    // The guest table is live memory: after it changes, the next draw's RefreshFlatBuf must
    // supply the new words (the generated walker reads the pointer pair again).
    const Gcn::Image updated = MakeImage(128, 64);
    std::memcpy(table.data(), &updated, sizeof(updated));
    info.RefreshFlatBuf();
    if (info.images.size() == 1) {
        const Gcn::Image sharp = info.images[0].GetSharp(info);
        ExpectEq(sharp.width, updated.width, "fragment: T# width refreshed");
        ExpectEq(sharp.height, updated.height, "fragment: T# height refreshed");
    }
}

void TestComputeInfo() {
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    // The storage image's T# sits in the user data itself (s[0:7]).
    const Gcn::Image image = MakeImage(256, 256);
    std::memcpy(user_data.data(), &image, sizeof(image));

    std::vector<u32> code;
    Append(code, Vopc(OpV_CMPX_EQ_U32, 0, 1));          // EXEC/VCC = v0 == v1, one subgroup ballot
    Append(code, Vop2(OpV_MBCNT_LO_U32_B32, 0, 1, 2));  // v2 = mbcnt(v0, v1): lane id
    Append(code, Sopp(OpS_BARRIER));
    AppendWide(code, Mimg(OpIMAGE_STORE, 0xF, 4, 0, 0, 0)); // image_store v4, s[0:7]
    Append(code, Sopp(OpS_END_PGM));

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Compute, Shader::SwStage::Compute);
    runtime.hw.cs.workgroup_size = {8, 8, 1};
    runtime.hw.cs.tgid_enable = {true, false, false};
    const Shader::Profile profile{};
    const auto params = Shader::ShaderParams{
        std::span<const u32, 16>{user_data}, std::span<const u32>{code}, 0xC0FFEEull};
    Shader::Info info{Shader::HwStage::Compute, Shader::SwStage::Compute, params};
    Expect(Vulkan::PopulateInfoFromV2(info, code, runtime, profile), "compute: populates");
    Expect(info.has_storage_images, "compute: storage image");
    Expect(info.uses_group_ballot, "compute: subgroup ballot");
    Expect(info.uses_lane_id, "compute: lane id");
    Expect(!info.has_discard, "compute: no discard");
    ExpectEq(info.mrt_mask, 0, "compute: no render targets");
    ExpectEq(info.images.size(), 1, "compute: one image");
    if (info.images.size() == 1) {
        Expect(info.images[0].is_written, "compute: image is written");
        Expect(info.images[0].GetSharp(info).base_address == image.base_address,
               "compute: inline T# read");
    }
    // The whole 256-bit T# (s[0:7]).
    ExpectEq(info.ud_mask.mask, 0xFFu, "compute: the T# dwords are the user data read");
    ExpectEq(info.srt_info.flattened_bufsize_dw, Shader::NUM_USER_DATA_REGS,
             "compute: flat buffer is the user data");
    Expect(info.loads.GetAny(Shader::IR::Attribute::LocalInvocationId),
           "compute: local invocation id loaded");
    Expect(info.loads.GetAny(Shader::IR::Attribute::WorkgroupId),
           "compute: workgroup id loaded");
}

/// `ShaderV2::Generate` hands `Shader::Profile::subgroup_size` to the translator: a
/// DS_SWIZZLE_B32 program must compile with the device's 64 and be refused with the "unknown"
/// 0 (the regression was a literal 0 in Generate, independent of the profile).
void TestV2GenerateWaveSize() {
    std::vector<u32> code;
    // AND 0, OR 0, XOR 1: the bitmask-swizzle form (VADDR v4, VDST v0).
    AppendWide(code, DsSwizzle(0x00, 0x04, 4, 0));
    Append(code, Sopp(OpS_END_PGM));
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    const auto params = Shader::ShaderParams{std::span<const u32, 16>{user_data},
                                             std::span<const u32>{code}, 0x5A1F2ull};
    Shader::Info info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, params};
    const Vulkan::ShaderV2::Generated unknown = Vulkan::ShaderV2::Generate(
        info, code, Vulkan::ShaderV2::UserDataBindingFragment, nullptr, nullptr, false, nullptr,
        nullptr, false, false, std::nullopt, 0);
    Expect(!unknown.ok, "v2 Generate: DS_SWIZZLE_B32 with wave size 0 is refused");
    Expect(unknown.reason == "wave_size", "v2 Generate: wave-size refusal reason");
    const Vulkan::ShaderV2::Generated generated = Vulkan::ShaderV2::Generate(
        info, code, Vulkan::ShaderV2::UserDataBindingFragment, nullptr, nullptr, false, nullptr,
        nullptr, false, false, std::nullopt, 64);
    Expect(generated.ok, "v2 Generate: DS_SWIZZLE_B32 with subgroup 64 compiles");
    if (generated.ok) {
        // Generate runs the validator; the test's own pass keeps it explicit.
        Expect(Validate(generated.spirv, SPV_ENV_VULKAN_1_3),
               "v2 Generate: subgroup-64 module validates");
    }
}

/// `BB_V2_VSHARP_WRITABLE`: a store-only unformatted Hull (TCS) tess-factor V# lowers directly to
/// gl_TessLevel* outputs, so `ShaderV2::Generate` elides its StorageBuffer descriptor, emits no
/// set-0 binding, counts `elided_tcs_factors == 1`, and `StageNeedsStorageBuffers` stays false.

/// Task 1: Pair module diagnostic propagation + null/unreadable formatted SRT V# + SamplerEditAnisoOffAtLod0.
void TestTask1FragmentModuleAndNullFormattedVsharp() {
    // 1a. Verify exact refusal propagation instead of anonymous missing_fragment_module / missing_vertex_module.
    const u64 fake_vs_key = 0x1111222233334444ull;
    const u64 fake_fs_key = 0x5555666677778888ull;
    Vulkan::ShaderV2::NoteModuleRefusal(fake_fs_key, "buffer_form: test_detail");
    const std::string fs_diag = Vulkan::ShaderV2::FormatPairMissingModuleReason(
        /*vs_present=*/true, /*fs_present=*/false,
        /*vs_state_ok=*/true, "", fake_vs_key, 0xABC01ull,
        /*fs_state_ok=*/true, "", fake_fs_key, 0xDEF02ull);
    Expect(fs_diag == "not_generated:ps buffer_form: test_detail",
           "Task 1: missing PS module propagates exact NoteModuleRefusal reason");

    const std::string fs_state_diag = Vulkan::ShaderV2::FormatPairMissingModuleReason(
        /*vs_present=*/true, /*fs_present=*/false,
        /*vs_state_ok=*/true, "", fake_vs_key, 0xABC01ull,
        /*fs_state_ok=*/false, "fs_fixed_pos", fake_fs_key, 0xDEF02ull);
    Expect(fs_state_diag == "not_generated:ps fs_fixed_pos",
           "Task 1: failed fs_state_ok propagates exact fs_reason");

    // 1b. Fragment shader reading an SRT-table formatted V# when the SRT pointer in user data is null (0):
    // Under default BB_V2_VSHARP_FMT_NULL=1, Generate must succeed and emit zero-format semantics instead
    // of failing format_fetcher and triggering missing_fragment_module.
    Expect(Vulkan::ShaderV2::VsharpFmtNullOn(), "Task 1: BB_V2_VSHARP_FMT_NULL defaults to on");
    std::vector<u32> ps_code;
    // s_load_dwordx4 s[4:7], s[2:3], 0x10 (IMM=1, offset=4 dwords -> 16 bytes)
    Append(ps_code, Smrd(0x02u, 1u, 4u, 4u, true));
    // buffer_load_format_xyzw v[0:3], v0, s[4:7], 0 idxen (op=3)
    AppendWide(ps_code, (0x38u << 26) | (3u << 18) | (1u << 13) |
                            (u64(0u) << 32) | (u64(0u) << 40) | (u64(1u) << 48) | (u64(0x80u) << 56));
    // exp mrt0 v0, v1, v2, v3 done vm
    AppendWide(ps_code, (0x3Eu << 26) | (0u << 4) | 0xFu | (1u << 11) | (1u << 12) |
                            (u64(0u) << 32) | (u64(1u) << 40) | (u64(2u) << 48) | (u64(3u) << 56));
    Append(ps_code, Sopp(OpS_END_PGM));

    std::array<u32, Shader::ShaderParams::NumShaderUserData> null_ud{}; // s[2:3] == 0 (null SRT)
    const auto ps_params = Shader::ShaderParams{std::span<const u32, 16>{null_ud},
                                                std::span<const u32>{ps_code}, 0x8634B07701ull};
    Shader::Info ps_info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, ps_params};
    GcnV2::Spirv::FragmentStageInfo fs_stage{};
    const auto ps_gen = Vulkan::ShaderV2::Generate(
        ps_info, ps_code, Vulkan::ShaderV2::UserDataBindingFragment, nullptr, &fs_stage, true,
        nullptr, nullptr, false, false, false, 64);
    Expect(ps_gen.ok, "Task 1: PS with null SRT formatted V# compiles cleanly");
    if (ps_gen.ok) {
        Expect(Validate(ps_gen.spirv, SPV_ENV_VULKAN_1_3),
               "Task 1: PS with null SRT formatted V# validates");
    }

    // 1c. SamplerEditAnisoOffAtLod0 (s_and_b32 s8, s8, 0xfffff1ff) associated with a single T# s[0:7]:
    // Must no longer refuse with plan_sampler_tlod and must pack T# dword 3 source into slot 4.
    std::vector<u32> tlod_code;
    // s_and_b32 s8, s8, 0xfffff1ff (SOP2 op=14, sdst=8, ssrc0=8, ssrc1=255 literal)
    Append(tlod_code, (2u << 30) | (14u << 23) | (8u << 16) | (255u << 8) | 8u);
    Append(tlod_code, 0xfffff1ffu);
    // image_sample v[0:3], v[0:1], s[0:7], s[8:11] dmask:0xf (MIMG op=0x20)
    AppendWide(tlod_code, (0x3Cu << 26) | (0x20u << 18) | (0xFu << 8) |
                              (u64(0u) << 32) | (u64(0u) << 40) | (u64(0u) << 48) | (u64(2u) << 53));
    AppendWide(tlod_code, (0x3Eu << 26) | 0xFu | (1u << 11) | (1u << 12) |
                              (u64(0u) << 32) | (u64(1u) << 40) | (u64(2u) << 48) | (u64(3u) << 56));
    Append(tlod_code, Sopp(OpS_END_PGM));
    const auto tlod_params = Shader::ShaderParams{std::span<const u32, 16>{null_ud},
                                                  std::span<const u32>{tlod_code}, 0x710DA1150ull};
    Shader::Info tlod_info{Shader::HwStage::Fragment, Shader::SwStage::Fragment, tlod_params};
    const auto tlod_gen = Vulkan::ShaderV2::Generate(
        tlod_info, tlod_code, Vulkan::ShaderV2::UserDataBindingFragment, nullptr, &fs_stage, true,
        nullptr, nullptr, false, false, false, 64);
    Expect(tlod_gen.ok, "Task 1: SamplerEditAnisoOffAtLod0 with unique T# compiles without plan_sampler_tlod");
    if (tlod_gen.ok) {
        Expect(Validate(tlod_gen.spirv, SPV_ENV_VULKAN_1_3), "Task 1: SamplerEditAnisoOffAtLod0 validates");
        const auto smp_it = std::ranges::find_if(tlod_gen.descriptors, [](const auto& d) {
            return d.kind == Vulkan::ShaderV2::DescriptorKind::Sampler;
        });
        Expect(smp_it != tlod_gen.descriptors.end() && smp_it->bindless_miss == 1u &&
                   smp_it->source[4] == 3u,
               "Task 1: Sampler descriptor carries associated T# dword 3 source");
    }
}

/// Task 2: Multistage ES ring buffer store elision + general writable V# in graphics/multistage.
void TestTask2MultistageEsRingAndWritableVsharp() {
    Expect(Vulkan::ShaderV2::VsharpWritableOn(), "Task 2: BB_V2_VSHARP_WRITABLE defaults to on");

    // 2a. Export (ES) shader writing to ESGS ring buffer (GLC|SLC BUFFER_STORE_DWORD):
    // Must elide the ring V# StorageBuffer even if writable_override=false, never refusing with plan_buffer_store!
    std::vector<u32> es_code;
    // buffer_store_dword v0, off, s[12:15], s4 offset:0 glc slc (op=28, glc=bit14, slc=bit54)
    const u64 es_ring_store = Mubuf(28u, 0u, 0u, 3u, 4u, 0u, false) | (u64(1u) << 14) | (u64(1u) << 54);
    AppendWide(es_code, es_ring_store);
    Append(es_code, Sopp(OpS_END_PGM));

    std::array<u32, Shader::ShaderParams::NumShaderUserData> ud{};
    const auto es_params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                                std::span<const u32>{es_code}, 0x16E3FA9F01ull};
    Shader::Info es_info{Shader::HwStage::Export, Shader::SwStage::Vertex, es_params};
    GcnV2::Spirv::VertexStageInfo vs_stage{};
    const u32 vs_ud = Vulkan::ShaderV2::UserDataBinding(u32(Shader::SwStage::Vertex));

    const auto es_gen = Vulkan::ShaderV2::Generate(
        es_info, es_code, vs_ud, &vs_stage, nullptr, true, nullptr, nullptr, false, false,
        false, 64, nullptr, nullptr, /*multistage=*/true, /*ready=*/nullptr,
        /*vsharp_writable_override=*/false);
    Expect(es_gen.ok, "Task 2: ES ring store compiles in multistage even with writable_override=false");
    if (es_gen.ok) {
        Expect(Validate(es_gen.spirv, SPV_ENV_VULKAN_1_3), "Task 2: ES ring store SPIR-V validates");
        const bool has_ssbo = std::ranges::any_of(es_gen.descriptors, [](const auto& d) {
            return d.kind == Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
        });
        Expect(!has_ssbo, "Task 2: ESGS ring V# StorageBuffer descriptor is elided");
    }

    // 2b. Genuine guest-memory writable V# in a Vertex shader (non-ring BUFFER_STORE_DWORD):
    std::vector<u32> vs_write_code;
    AppendWide(vs_write_code, Mubuf(28u, 0u, 0u, 0u, 0x80u, 0u, false));
    // exp pos0 v0, v0, v0, v0 done
    AppendWide(vs_write_code, (0x3Eu << 26) | (12u << 4) | 0xFu | (1u << 11) |
                                  (u64(0u) << 32) | (u64(0u) << 40) | (u64(0u) << 48) | (u64(0u) << 56));
    Append(vs_write_code, Sopp(OpS_END_PGM));
    const auto vs_w_params = Shader::ShaderParams{std::span<const u32, 16>{ud},
                                                  std::span<const u32>{vs_write_code}, 0xBEEF0002ull};
    Shader::Info vs_w_info{Shader::HwStage::Vertex, Shader::SwStage::Vertex, vs_w_params};
    const auto vs_w_gen = Vulkan::ShaderV2::Generate(
        vs_w_info, vs_write_code, vs_ud, &vs_stage, nullptr, true, nullptr, nullptr, false, false,
        false, 64, nullptr, nullptr, /*multistage=*/false);
    Expect(vs_w_gen.ok, "Task 2: Vertex shader with guest writable V# compiles by default");
    if (vs_w_gen.ok) {
        Expect(Validate(vs_w_gen.spirv, SPV_ENV_VULKAN_1_3),
               "Task 2: Vertex shader with guest writable V# validates");
        Expect(vs_w_gen.descriptors.size() == 1 &&
                   (vs_w_gen.descriptors[0].usage & GcnV2::Plan::UsageStore) != 0,
               "Task 2: Writable V# descriptor retains UsageStore for write tracking & barriers");
    }
}

/// Task 3: Dead/partial SMRD load pruning (4ca76892 pattern) + general runtime dynamic V#/Constant BDA compute.
void TestTask3ComputePlanDynamic() {
    // 3a. Multi-dword S_LOAD_DWORDX4 where word 0 (s4) is dead/unused while word 2 (s6) is used:
    // Previously BB_V2_SSA_OPT pruned s4 (inst.result == NoValue) and BuildPlan emitted a phantom
    // DynamicReason::Missing plan_dynamic refusal!
    std::vector<u32> partial_smrd_cs;
    // s_load_dwordx4 s[4:7], s[2:3], 0x0 (IMM=1, offset=0)
    Append(partial_smrd_cs, Smrd(0x02u, 1u, 4u, 0u, true));
    // v_mov_b32 v1, s6 (VOP1 op=1, vdst=1, src0=6) — uses word 2 (s6), leaving word 0 (s4) dead!
    Append(partial_smrd_cs, (0x3Fu << 25) | (1u << 17) | (1u << 9) | 6u);
    // buffer_store_dword v1, off, s[8:11], 0
    AppendWide(partial_smrd_cs, Mubuf(28u, 0u, 1u, 2u, 0x80u, 0u, false));
    Append(partial_smrd_cs, Sopp(OpS_END_PGM));

    GcnV2::Spirv::ComputeInfo cs_info{};
    cs_info.num_thread = {64, 1, 1};
    cs_info.user_data_dwords = 12;
    cs_info.sparse_page_shift = 12;
    cs_info.bda_pagetable_binding = Shader::AbiV2::BdaPageTableBinding;

    GcnV2::TranslateOptions cs_opts{};
    cs_opts.subgroup_size = 64;
    cs_opts.compute = &cs_info;
    cs_opts.user_data_binding = Vulkan::ShaderV2::UserDataBindingFragment;
    cs_opts.buffer_offsets = true;
    cs_opts.program_hash = 0x4CA7689201ull;

    const auto partial_tr = GcnV2::Translate(partial_smrd_cs, GcnV2::Spirv::Stage::Compute, cs_opts);
    Expect(partial_tr.ok, "Task 3a: CS with dead word-0 SMRD translates cleanly");
    Expect(partial_tr.plan.dynamic.empty(),
           "Task 3a: CS with dead word-0 SMRD produces zero phantom plan.dynamic entries");
    if (partial_tr.ok) {
        Expect(Validate(partial_tr.spirv, SPV_ENV_VULKAN_1_3),
               "Task 3a: CS with dead word-0 SMRD validates");
    }

    // 3b. Genuine runtime-dynamic V# in compute (V# base modified by dynamic VGPR readfirstlane / runtime SGPR math)
    // performing dynamic BUFFER_LOAD_DWORD, BUFFER_STORE_DWORD, and BUFFER_ATOMIC_ADD via BdaPageTable (16000)!
    std::vector<u32> dyn_cs;
    // v_readfirstlane_b32 s4, v0 (VOP1 op=2, vdst=4, src0=256+0) -> dynamic SGPR!
    Append(dyn_cs, (0x3Fu << 25) | (4u << 17) | (2u << 9) | 256u);
    // s_add_u32 s4, s0, s4 (SOP2 op=0, sdst=4, ssrc0=0, ssrc1=4) -> non-linear dynamic V# word 0
    Append(dyn_cs, (2u << 30) | (0u << 23) | (4u << 16) | (4u << 8) | 0u);
    // s_mov_b32 s5, s1; s_mov_b32 s6, s2; s_mov_b32 s7, s3 (SOP1 op=3)
    Append(dyn_cs, (0xBE800000u) | (5u << 16) | (3u << 8) | 1u);
    Append(dyn_cs, (0xBE800000u) | (6u << 16) | (3u << 8) | 2u);
    Append(dyn_cs, (0xBE800000u) | (7u << 16) | (3u << 8) | 3u);
    // buffer_load_dword v1, v0, s[4:7], 0 idxen (op=12, idxen=bit13)
    AppendWide(dyn_cs, (0x38u << 26) | (12u << 18) | (1u << 13) |
                           (u64(0u) << 32) | (u64(1u) << 40) | (u64(1u) << 48) | (u64(0x80u) << 56));
    // buffer_store_dword v1, v0, s[4:7], 0 idxen (op=28, idxen=bit13)
    AppendWide(dyn_cs, (0x38u << 26) | (28u << 18) | (1u << 13) |
                           (u64(0u) << 32) | (u64(1u) << 40) | (u64(1u) << 48) | (u64(0x80u) << 56));
    // buffer_atomic_add v1, v0, s[4:7], 0 idxen glc (op=50, idxen=bit13, glc=bit14)
    AppendWide(dyn_cs, (0x38u << 26) | (50u << 18) | (1u << 13) | (1u << 14) |
                           (u64(0u) << 32) | (u64(1u) << 40) | (u64(1u) << 48) | (u64(0x80u) << 56));
    Append(dyn_cs, Sopp(OpS_END_PGM));

    cs_opts.program_hash = 0xD74AC0DE02ull;
    const auto dyn_tr_off = GcnV2::Translate(dyn_cs, GcnV2::Spirv::Stage::Compute, cs_opts);
    Expect(!dyn_tr_off.ok,
           "Task 3b: CS with runtime-dynamic V# is gated off when BB_V2_COMPUTE_DYNAMIC_BDA=0");

    setenv("BB_V2_COMPUTE_DYNAMIC_BDA", "1", 1);
    bb_env_invalidate_cache();
    const auto dyn_tr = GcnV2::Translate(dyn_cs, GcnV2::Spirv::Stage::Compute, cs_opts);
    unsetenv("BB_V2_COMPUTE_DYNAMIC_BDA");
    bb_env_invalidate_cache();
    Expect(dyn_tr.ok, "Task 3b: CS with genuine runtime-dynamic V# load/store/atomic translates");
    Expect(!dyn_tr.plan.dynamic.empty(), "Task 3b: plan records genuine DynamicUse");
    if (dyn_tr.ok) {
        Expect(Validate(dyn_tr.spirv, SPV_ENV_VULKAN_1_3),
               "Task 3b: CS with dynamic BDA load/store/atomic passes spirv-val");
        Expect(HasDescriptorBinding(dyn_tr.spirv, 0u, Shader::AbiV2::BdaPageTableBinding),
               "Task 3b: CS with dynamic BDA declares bda_page_table at binding 16000");
        Expect(!HasDescriptorBinding(dyn_tr.spirv, 0u, 32768u + 256u),
               "Task 3b: CS with dynamic BDA emits no unbindable FallbackBuffer at 32768+");
    }
}

void TestHullWritableFactorElision() {
    GcnV2::Plan::Resource res{};
    res.kind = GcnV2::Plan::ResourceKind::Buffer;
    res.usage = GcnV2::Plan::UsageWrite | GcnV2::Plan::UsageStore;
    Expect(Vulkan::VsharpBind::IsElidedHullFactorResource(res, GcnV2::Spirv::Stage::Hull),
           "hull factor elision: store-only unformatted Hull buffer eligible");
    for (const u32 extra :
         {u32(GcnV2::Plan::UsageLoad), u32(GcnV2::Plan::UsageRead),
          u32(GcnV2::Plan::UsageAtomic), u32(GcnV2::Plan::UsageFormatted)}) {
        GcnV2::Plan::Resource blocked = res;
        blocked.usage |= extra;
        Expect(!Vulkan::VsharpBind::IsElidedHullFactorResource(blocked, GcnV2::Spirv::Stage::Hull),
               "hull factor elision: read/load/atomic/formatted disqualifies");
    }
    Expect(!Vulkan::VsharpBind::IsElidedHullFactorResource(res, GcnV2::Spirv::Stage::Vertex),
           "hull factor elision: non-Hull stage disqualifies");

    std::vector<u32> code;
    // BUFFER_STORE_DWORD v1, off, s[0:3], s4 offset:0 (s4 == tess.factor_buffer_sgpr)
    AppendWide(code, Mubuf(28u, 0u, 1u, 0u, 4u, 0u, false));
    Append(code, Sopp(OpS_END_PGM));

    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    const auto params = Shader::ShaderParams{std::span<const u32, 16>{user_data},
                                             std::span<const u32>{code}, 0x7C5FA01ull};
    Shader::Info info{Shader::HwStage::Hull, Shader::SwStage::TessellationControl, params};
    Shader::BufferResource written_buf{};
    written_buf.is_written = true;
    info.buffers.push_back(written_buf);

    GcnV2::Spirv::TessellationInfo tess{};
    tess.constants.ls_stride = 16;
    tess.constants.hs_cp_stride = 16;
    tess.constants.hs_output_base = 64;
    tess.constants.num_patches = 1;
    tess.constants.patch_const_size = 16;
    tess.constants.patch_const_base = 64;
    tess.constants.patch_output_size = 64;
    tess.input_control_points = 3;
    tess.output_control_points = 3;
    tess.primitive = Gcn::TessellationType::Triangle;
    tess.factor_buffer_sgpr = 4;

    const u32 hs_binding_slot = GcnV2::Spirv::BindingSlot(GcnV2::Spirv::Stage::Hull);
    const u32 hs_user_data =
        Vulkan::ShaderV2::UserDataBinding(u32(Shader::SwStage::TessellationControl));
    const Vulkan::ShaderV2::Generated generated = Vulkan::ShaderV2::Generate(
        info, code, hs_user_data, nullptr, nullptr, true, nullptr, nullptr, false, false,
        std::nullopt, 64, &tess, nullptr, true, /*ready=*/nullptr,
        /*vsharp_writable_override=*/true);
    Expect(generated.ok, "hull factor elision: Generate compiles with writable on");
    if (generated.ok) {
        Expect(Validate(generated.spirv, SPV_ENV_VULKAN_1_3),
               "hull factor elision: module validates");
        ExpectEq(generated.elided_tcs_factors, 1u,
                 "hull factor elision: counts 1 elided factor V#");
        const bool has_storage_desc = std::ranges::any_of(
            generated.descriptors, [](const Vulkan::ShaderV2::DescriptorBinding& d) {
                return d.kind == Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
            });
        Expect(!has_storage_desc, "hull factor elision: no StorageBuffer descriptor");
        Expect(!HasDescriptorBinding(
                   generated.spirv, 0u,
                   Shader::AbiV2::ResourceBindingForSlot(hs_binding_slot, 0u)),
               "hull factor elision: no set-0 StorageBuffer binding declared in SPIR-V");
        Expect(!Vulkan::VsharpBind::StageNeedsStorageBuffers(generated.descriptors, info, true),
               "hull factor elision: needs_buffers=false when writable on");
        Expect(Vulkan::VsharpBind::StageNeedsStorageBuffers(generated.descriptors, info, false),
               "hull factor elision: legacy written check keeps needs_buffers=true when off");
    }
}

void TestGeometryRingOffsetFix() {
    Shader::CopyShaderData copy{};
    copy.output_vertices = 4;
    copy.num_comps = 96;
    const auto param = [](u32 loc) {
        return static_cast<Shader::IR::Attribute>(u32(Shader::IR::Attribute::Param0) + loc);
    };
    copy.attr_map[0] = {Shader::IR::Attribute::Position0, 0};
    copy.attr_map[256] = {Shader::IR::Attribute::Position0, 1};
    copy.attr_map[12800] = {param(0), 2};
    copy.attr_map[23040] = {param(3), 3};
    // Multi-stream offset: stream 1 wraps modulo output_vertices * dwords_per_vertex * 64.
    const u32 stream_bytes = 4u * 96u * 64u;
    copy.attr_map[stream_bytes + 512] = {param(1), 0};

    std::vector<GcnV2::Spirv::GeometryOutput> outputs;
    std::string reason;
    Expect(Vulkan::BuildGeometryOutputs(copy, /*output_vertices=*/4, /*dwords_per_vertex=*/96,
                                        outputs, reason, /*ring_offset_fix=*/true),
           "gs ring offset fix: BuildGeometryOutputs succeeds");
    ExpectEq(outputs.size(), 5zu, "gs ring offset fix: 5 outputs");
    if (outputs.size() == 5) {
        ExpectEq(outputs[0].ring_offset, 0u, "gs ring offset fix: offset 0");
        Expect(outputs[0].position && outputs[0].component == 0, "gs ring offset fix: pos.x");
        ExpectEq(outputs[1].ring_offset, 256u, "gs ring offset fix: offset 256");
        Expect(outputs[1].position && outputs[1].component == 1, "gs ring offset fix: pos.y");
        ExpectEq(outputs[2].ring_offset, 12800u, "gs ring offset fix: offset 12800");
        Expect(!outputs[2].position && outputs[2].location == 0 && outputs[2].component == 2,
               "gs ring offset fix: param0.z");
        ExpectEq(outputs[3].ring_offset, 23040u, "gs ring offset fix: offset 23040");
        Expect(!outputs[3].position && outputs[3].location == 3 && outputs[3].component == 3,
               "gs ring offset fix: param3.w");
        ExpectEq(outputs[4].ring_offset, 512u, "gs ring offset fix: multi-stream wraps to 512");
        Expect(!outputs[4].position && outputs[4].location == 1 && outputs[4].component == 0,
               "gs ring offset fix: param1.x");
    }

    // Verify legacy mode reproduces the old x16 mismatch on non-zero offsets.
    std::vector<GcnV2::Spirv::GeometryOutput> legacy_outputs;
    Expect(Vulkan::BuildGeometryOutputs(copy, /*output_vertices=*/4, /*dwords_per_vertex=*/96,
                                        legacy_outputs, reason, /*ring_offset_fix=*/false),
           "gs ring offset legacy: BuildGeometryOutputs succeeds");
    Expect(legacy_outputs.size() == 5 && legacy_outputs[1].ring_offset != 256u,
           "gs ring offset legacy: non-zero offset is mismatched without fix");

    // Verify ParseCopyShader handles S_MOV_B32 LiteralConst (12800, 23040) and S_ADD_U32.
    // s_mov_b32 vcc_hi, 0x0; s_mov_b32 s0, 12800; s_mov_b32 s1, 23040; s_add_u32 s2, s0, 64;
    // buffer_load_dword v0, v1, s[4:7], s0 offen; buffer_load_dword v2, v1, s[4:7], s1 offen;
    // exp pos0, v0, off, off, off done; exp param0, v2, off, off, off; s_endpgm
    const std::vector<u32> copy_code{
        0xBEEB03FFu, 0x00000000u, // s_mov_b32 vcc_hi, 0
        0xBE8003FFu, 12800u,      // s_mov_b32 s0, 12800
        0xBE8103FFu, 23040u,      // s_mov_b32 s1, 23040
        0x8002FF00u, 256u,        // s_add_u32 s2, s0, 256 (13056)
        0xE0301000u, 0x00010001u, // buffer_load_dword v0, v1, s[4:7], s0 offen
        0xE0301000u, 0x01010201u, // buffer_load_dword v2, v1, s[4:7], s1 offen
        0xE0301000u, 0x02010301u, // buffer_load_dword v3, v1, s[4:7], s2 offen
        0xF80008C1u, 0x00000000u, // exp pos0, v0, off, off, off done (en=1, target=12)
        0xF8000203u, 0x00000302u, // exp param0, v2, v3, off, off (en=3, target=32)
        0xBF810000u,              // s_endpgm
    };
    const Shader::CopyShaderData parsed = Shader::ParseCopyShader(copy_code);
    ExpectEq(parsed.attr_map.size(), 3zu, "copy_shader: parsed 3 large-offset entries");
    Expect(parsed.attr_map.contains(12800u), "copy_shader: contains 12800");
    Expect(parsed.attr_map.contains(23040u), "copy_shader: contains 23040");
    Expect(parsed.attr_map.contains(13056u), "copy_shader: contains S_ADD_U32 13056");

    // Warm-start ShaderMeta deserialization leaves gs->gs_copy_data zeroed; BuildGeometryConfig
    // must re-parse gs_runtime.hw.gs.vs_copy instead of refusing with "geometry_state".
    Gcn::Regs gs_regs{};
    gs_regs.primitive_type = Gcn::PrimitiveType::PointList;
    gs_regs.vgt_gs_vert_itemsize[0] = 96u;
    Shader::Info gs_info{};
    gs_info.gs_copy_data = {};
    Vulkan::PipelineSelection selection{};
    selection.regs = &gs_regs;
    selection.infos[u32(Shader::SwStage::Geometry)] = &gs_info;
    auto& gs_rt = selection.runtime_infos[u32(Shader::SwStage::Geometry)];
    gs_rt.hw.gs.output_vertices = 4u;
    gs_rt.hw.gs.num_invocations = 1u;
    gs_rt.hw.gs.out_primitive[0] = Gcn::GsOutputPrimitiveType::TriangleStrip;
    gs_rt.hw.gs.vs_copy = copy_code;
    GcnV2::Spirv::GeometryInfo geometry{};
    std::vector<GcnV2::Spirv::GeometryOutput> cfg_outputs;
    std::string cfg_reason;
    Expect(Vulkan::BuildGeometryConfig(selection, geometry, cfg_outputs, cfg_reason),
           "BuildGeometryConfig re-parses empty gs_copy_data from vs_copy");
    Expect(cfg_reason != "geometry_state", "BuildGeometryConfig does not refuse geometry_state");
    ExpectEq(geometry.ring_vertices, parsed.output_vertices,
             "BuildGeometryConfig populates ring_vertices from parsed copy shader");
    ExpectEq(cfg_outputs.size(), 3zu, "BuildGeometryConfig populates 3 geometry outputs");
}

} // namespace

int main() {
    TestAuxTessShaders();
    TestDiscardFragmentShader();
    TestVertexInfo();
    TestFragmentInfo();
    TestFragmentSrgbDegamma();
    TestModuleStageStateFragmentClass();
    TestIntegerInterpolationStage();
    TestModuleStageStateVertexFormat();
    TestComputeInfo();
    TestV2GenerateWaveSize();
    TestHullWritableFactorElision();
    TestTask1FragmentModuleAndNullFormattedVsharp();
    TestTask2MultistageEsRingAndWritableVsharp();
    TestTask3ComputePlanDynamic();
    TestGeometryRingOffsetFix();
    if (failures != 0) {
        std::printf("v2-aux-and-info-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("v2-aux-and-info-test: PASS\n");
    return 0;
}
