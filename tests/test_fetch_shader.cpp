// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// A fetch shader is guest memory: its pointer in the user data can name code the game has not
// had copied in yet (or has reused). Garbage there must not stop the port: the parse says "not a
// fetch shader" and the draw is skipped. 0xd0000000 (a VOP3 number not in the format table) was
// seen at LEGO Dimensions' first cold start.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>

#include "gcn/decoder.h"
#include "gcn/sharps.h"
#include "render/shader_capture.h"
#include "render/shader_v2.h"
#include "render/v2_vertex_pull.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/params.h"

namespace {

void Check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "fetch-shader-test: %s\n", what);
        std::exit(1);
    }
}

} // namespace

int main() {
    // The field word: VOP3 encoding (0xd0000000), opcode number 942, which the format table does
    // not have. Decode stops the port here, TryDecode reports it. (0xd0000000 alone is VOP3
    // number 0, a valid V_CMP_F_F32: the encoding in the assertion is not the word.)
    std::array<u32, 2> code{0xD35D0000u, 0u};
    {
        const u32* pc = code.data();
        GcnIsa::GcnInst inst;
        Check(!GcnIsa::TryDecode(pc, inst), "a word the decoder does not know is not an instruction");
        Check(pc == code.data(), "a failed decode leaves the code pointer at the instruction");
        Check(Shader::Gcn::FetchShaderDwords(code.data()) == 0, "garbage has no fetch shader length");
    }

    // A vertex program's user data: s[0:1] holds the fetch shader's address (as the game leaves
    // it). Info::UserData is what GetFetchShaderCode reads.
    std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
    const auto point_at = [&user_data](const u32* at) {
        const u64 address = reinterpret_cast<std::uintptr_t>(at);
        user_data[0] = u32(address);
        user_data[1] = u32(address >> 32);
    };
    Shader::Info info{};
    info.has_fetch_shader = true;
    info.fetch_shader_sgpr_base = 0;
    info.user_data = user_data;

    point_at(code.data());
    Check(Shader::Gcn::ParseFetchShaderRef(info) == nullptr,
          "a garbage fetch shader parses to nothing (the draw is skipped)");

    // The minimal fetch shader: s_setpc_b64 s[0:1] and no attributes. The extra words are a
    // guard: a length in bytes instead of dwords would read them.
    std::array<u32, 8> setpc{};
    setpc[0] = (0x17Du << 23) | (32u << 8);
    point_at(setpc.data());
    Check(Shader::Gcn::FetchShaderDwords(setpc.data()) == 1,
          "s_setpc_b64 is one dword, not its byte length");
    const Shader::Gcn::FetchShaderData* parsed = Shader::Gcn::ParseFetchShaderRef(info);
    Check(parsed != nullptr, "s_setpc_b64 parses");
    Check(parsed->attributes.empty(), "no attributes without loads");
    Check(parsed->size == 4, "the fetch shader is its s_setpc_b64");

    // The code at an address can be replaced: the cached parse is not returned for new bytes.
    setpc[0] = 0xD35D0000u;
    Check(Shader::Gcn::ParseFetchShaderRef(info) == nullptr,
          "a changed code word is parsed again, not from the cache");

    // GetFetchShaderCode records a zero-size read of the fetch shader for the capture/pipeline
    // cache; taking that record used to run the fatal decoder over the same garbage.
    BbShaderCapture::BeginInput();
    Shader::guest_read_hook(code.data(), 0);
    const auto input = BbShaderCapture::TakeInput(
        info, Shader::RuntimeInfo{}, Shader::Backend::Bindings{}, std::span<const u32>{}, 0,
        std::span<const u32>{});
    Check(!input.empty(), "a garbage fetch shader input is recorded without stopping the port");
    Check(Shader::guest_read_hook == nullptr, "taking the input clears the read hook");

    // A program whose fetch shader pair is not in its user data: nothing to read.
    info.fetch_shader_sgpr_base = Shader::ShaderParams::NumShaderUserData - 1;
    Check(Shader::Gcn::ParseFetchShaderRef(info) == nullptr,
          "a fetch shader pair outside the user data parses to nothing");

    // BB_V2_READY_TYPED_PULL: a BUFFER_LOAD_FORMAT_* fetch has no instruction format (the V#'
    // supplies it). The pulled stage state must then carry the V#'s dfmt/nfmt, because
    // VertexStageHash keys the folded decoder by those two fields; a typed fetch keeps the
    // format its instruction names.
    setenv("BB_V2_READY", "1", 1);
    setenv("BB_V2_READY_VERTEX_PULL", "1", 1);
    setenv("BB_V2_READY_TYPED_SPEC", "1", 1);
    setenv("BB_V2_READY_TYPED_PULL", "1", 1);
    Shader::guest_read_hook = nullptr;
    std::array<u32, 8> vsharp_words{};
    Gcn::Buffer vsharp{};
    vsharp.data_format = u32(Gcn::DataFormat::Format32_32_32);
    vsharp.num_format = u32(Gcn::NumberFormat::Float);
    vsharp.stride = 32;
    vsharp.num_records = 4;
    std::memcpy(vsharp_words.data() + 1, &vsharp, sizeof(vsharp));
    std::array<u32, Shader::ShaderParams::NumShaderUserData> pull_ud{};
    const u64 vsharp_address = reinterpret_cast<u64>(vsharp_words.data());
    pull_ud[4] = u32(vsharp_address);
    pull_ud[5] = u32(vsharp_address >> 32);
    Shader::Info pull_info{};
    pull_info.user_data = pull_ud;
    Shader::Gcn::VertexAttribute attrib{};
    attrib.sgpr_base = 4;
    attrib.dword_offset = 1;
    u8 pulled_dfmt = 0;
    u8 pulled_nfmt = 0;
    Vulkan::V2VertexPull::PulledFormat(pull_info, attrib, pulled_dfmt, pulled_nfmt);
    Check(pulled_dfmt == u8(Gcn::DataFormat::Format32_32_32),
          "an untyped fetch takes the V#'s data format");
    Check(pulled_nfmt == u8(Gcn::NumberFormat::Float),
          "an untyped fetch takes the V#'s number format");
    attrib.data_format = u8(Gcn::DataFormat::Format8_8_8_8);
    attrib.num_format = u8(Gcn::NumberFormat::Unorm);
    Vulkan::V2VertexPull::PulledFormat(pull_info, attrib, pulled_dfmt, pulled_nfmt);
    Check(pulled_dfmt == u8(Gcn::DataFormat::Format8_8_8_8) &&
              pulled_nfmt == u8(Gcn::NumberFormat::Unorm),
          "a typed fetch keeps its instruction format");

    // The module key names the format the folded decoder bakes: a pulled stage state that
    // differs only in the copied V# format must not share a cached module.
    GcnV2::Spirv::VertexStageInfo stage_a{};
    stage_a.pulled.push_back({.dest_vgpr = 0,
                              .sgpr_base = 4,
                              .dword_offset = 1,
                              .inst_offset = 0,
                              .instance_data = 0,
                              .data_format = u8(Gcn::DataFormat::Format32_32_32),
                              .num_format = u8(Gcn::NumberFormat::Float)});
    GcnV2::Spirv::VertexStageInfo stage_b = stage_a;
    Check(Vulkan::ShaderV2::VertexStageHash(stage_a) ==
              Vulkan::ShaderV2::VertexStageHash(stage_b),
          "equal pulled stage states share a module key");
    stage_b.pulled[0].data_format = u8(Gcn::DataFormat::Format8_8_8_8);
    Check(Vulkan::ShaderV2::VertexStageHash(stage_a) !=
              Vulkan::ShaderV2::VertexStageHash(stage_b),
          "a pulled state with another V# format is another module key");

    std::printf("fetch-shader-test: PASS\n");
    return 0;
}
