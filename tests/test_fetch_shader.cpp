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
#include <span>

#include "gcn/decoder.h"
#include "render/shader_capture.h"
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

    std::printf("fetch-shader-test: PASS\n");
    return 0;
}
