// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: unit test for BB_GAME_ASYNC's game-thread preparation: a PM4 slice is scanned up to the
// DRAW_INDEX packet, the SH register block mirrored, the flattened user data published under the
// packet's guest address and used by Stage A's provider; only the user data registers the shader
// declares are required; the stages are prepared independently; the fetch shader's V#s are read
// on the game thread; a changed user data register is rejected; the ring wrap makes an old
// address a miss; =0 publishes nothing.
#include "gnm_lib/bbport_game_async.h"

#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/ir/passes/srt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kPsBase = 0x12345000u;
constexpr u32 kVsBase = 0x23456000u;
constexpr u32 kUnknownPsBase = 0x34567000u;
constexpr u32 kPartialVsBase = 0x45678000u;
constexpr u32 kVsharpBase = 0x56789000u;
constexpr u32 kFlatWords = 32;

struct Dcb {
    u64 begin;
    u64 end;
    u64 cmd;
};
static_assert(sizeof(Dcb) == 0x18 && offsetof(Dcb, cmd) == 0x10);

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

Shader::Info MakeInfo(Shader::HwStage hw_stage, Shader::SwStage sw_stage, u64 hash) {
    Shader::Info info{};
    info.hw_stage = hw_stage;
    info.sw_stage = sw_stage;
    info.pgm_hash = hash;
    return info;
}

/// A deterministic walker: the published copy and the live walk are the same function here.
u64 g_walks = 0;
void Walk(const u32* user_data, u32* flat) {
    ++g_walks;
    for (u32 i = 0; i < kFlatWords; ++i) {
        flat[i] = user_data[i % Shader::NUM_USER_DATA_REGS] ^ (0x5A5A0000u + i * 0x101u);
    }
}

/// A walker that reads only the four user data registers its shader declares.
void Walk4(const u32* user_data, u32* flat) {
    ++g_walks;
    for (u32 i = 0; i < kFlatWords; ++i) {
        flat[i] = user_data[i % 4] ^ (0x5A5A0000u + i * 0x101u);
    }
}

std::array<u32, kFlatWords> Expected(const std::array<u32, Shader::NUM_USER_DATA_REGS>& ud,
                                     Shader::PFN_SrtWalker walker = &Walk) {
    std::array<u32, kFlatWords> flat{};
    walker(ud.data(), flat.data());
    return flat;
}

/// Appends one PM4 type-3 packet with `body` dwords after the header (`body` includes the
/// register-offset dword of the SET_* packets).
void PutPacket(std::vector<u32>& out, u32 opcode, const u32* body, u32 body_words) {
    out.push_back(0xC0000000u | ((body_words - 1) << 16) | (opcode << 8));
    out.insert(out.end(), body, body + body_words);
}

/// SPI_SHADER_PGM_LO_xS..PGM_RSRC2_xS (4 dwords) and the `ud_count` user data registers the
/// shader uses, as dcb.setVsShader + setPointerInUserData write them. RSRC2 carries
/// num_user_regs: the game writes exactly that many USER_DATA dwords, not all 16.
std::array<u32, 20> ProgramBlock(u32 address, const std::array<u32, 16>& user_data,
                                 u32 ud_count) {
    std::array<u32, 20> block{};
    const u64 units = u64(address) >> 8;
    block[0] = u32(units);
    block[1] = u32(units >> 32);
    block[3] = ud_count << 1; // settings.num_user_regs
    std::memcpy(block.data() + 4, user_data.data(), sizeof(user_data));
    return block;
}

void PutShader(std::vector<u32>& out, u32 sh_offset, u32 address,
               const std::array<u32, 16>& user_data, u32 ud_count = 16) {
    const auto block = ProgramBlock(address, user_data, ud_count);
    const u32 block_words = 4 + ud_count;
    std::array<u32, 1 + 20> body{};
    body[0] = sh_offset;
    std::memcpy(body.data() + 1, block.data(), block_words * sizeof(u32));
    PutPacket(out, 0x76, body.data(), 1 + block_words);
}

void PutDrawIndex2(std::vector<u32>& out) {
    const std::array<u32, 5> body{0x40, 0x100, 0, 3, 2}; // max size, base lo/hi, count, initiator
    PutPacket(out, 0x27, body.data(), u32(body.size()));
}

std::array<u32, 16> Ud(u32 seed) {
    std::array<u32, 16> ud{};
    for (u32 i = 0; i < ud.size(); ++i) {
        ud[i] = seed + i * 0x01010101u;
    }
    return ud;
}

/// The fake fetch shader, its V# table and the user data pointing at both.
std::array<u32, 4> g_fetch_code{0x00800000u, 0, 0, 0};
u32* g_vsharp_table = nullptr;
std::array<u32, 16> g_vsharp_ud{};

void PublishStages() {
    Shader::Info ps = MakeInfo(Shader::HwStage::Fragment, Shader::SwStage::Fragment, 0x1111);
    ps.srt_info.walker_func = &Walk;
    ps.srt_info.flattened_bufsize_dw = kFlatWords;
    BbGameAsync::PublishProgram(kPsBase, ps);

    Shader::Info vs = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x2222);
    vs.srt_info.walker_func = &Walk;
    vs.srt_info.flattened_bufsize_dw = kFlatWords;
    BbGameAsync::PublishProgram(kVsBase, vs);

    Shader::Info partial = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x3333);
    partial.srt_info.walker_func = &Walk4;
    partial.srt_info.flattened_bufsize_dw = kFlatWords;
    BbGameAsync::PublishProgram(kPartialVsBase, partial);

    // No SRT walker at all: only the vertex streams' V#s are captured from this program.
    g_fetch_code[0] = 0x00800000u;
    // The V# table must be a guest-range address (the port masks table pointers to 40 bits):
    // a low mapping stands in for the game's constant ring.
    g_vsharp_table = static_cast<u32*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    Check(g_vsharp_table != MAP_FAILED, "the low V# table mapping failed");
    Gcn::Buffer sharp{};
    sharp.base_address = 0x4000;
    sharp.stride = 8;
    sharp.num_records = 4;
    std::memcpy(g_vsharp_table, &sharp, sizeof(sharp));
    std::memcpy(&g_vsharp_ud[0], &g_fetch_code, sizeof(u64));
    const u64 table = reinterpret_cast<u64>(g_vsharp_table);
    g_vsharp_ud[2] = u32(table);
    g_vsharp_ud[3] = u32(table >> 32);

    Shader::Info vsharp = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x4444);
    vsharp.pgm_base = kVsharpBase;
    vsharp.user_data = std::span<const u32>(g_vsharp_ud.data(), g_vsharp_ud.size());
    vsharp.has_fetch_shader = true;
    vsharp.fetch_shader_sgpr_base = 0;
    Shader::Gcn::FetchShaderData fetch;
    Shader::Gcn::VertexAttribute attribute{};
    attribute.semantic = 0;
    attribute.dest_vgpr = 0;
    attribute.num_elements = 1;
    attribute.sgpr_base = 2;
    attribute.dword_offset = 0;
    attribute.instance_data = Shader::Gcn::VertexAttribute::None;
    attribute.inst_offset = 4;
    fetch.attributes.push_back(attribute);
    BbGameAsync::PublishProgram(kVsharpBase, vsharp, fetch);
}

/// The flat user data Stage A gets for a draw with `ud` (false when the provider declined).
bool LiveFlat(u32 base, const std::array<u32, 16>& ud, std::array<u32, kFlatWords>& out,
              Shader::PFN_SrtWalker walker = &Walk, u32 words = kFlatWords) {
    Shader::Info info = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x2222);
    info.pgm_base = base;
    info.user_data = std::span<const u32>(ud.data(), ud.size());
    info.srt_info.walker_func = walker;
    info.srt_info.flattened_bufsize_dw = words;
    info.RefreshFlatBuf();
    if (info.flattened_ud_buf.size() != words) {
        return false;
    }
    std::memcpy(out.data(), info.flattened_ud_buf.data(), sizeof(u32) * words);
    return true;
}

/// True when RefreshFlatBuf took the published copy (the walker did not run).
bool ProviderFlat(u64 address, u32 base, const std::array<u32, 16>& ud,
                  std::array<u32, kFlatWords>& out, bool& hit,
                  Shader::PFN_SrtWalker walker = &Walk, u32 words = kFlatWords) {
    BbGameAsync::BeginDraw(address);
    g_walks = 0;
    const bool ok = LiveFlat(base, ud, out, walker, words);
    hit = ok && g_walks == 0;
    BbGameAsync::EndDraw();
    return ok;
}

} // namespace

int main() {
    BbGameAsync::SetModeForTest(BbGameAsync::Mode::On);
    PublishStages();

    // ---- the PM4 scan, the publication and Stage A's provider --------------------------------
    constexpr u32 kPacketCount = 1u << 16;
    std::vector<u32> stream(kPacketCount);
    Dcb dcb{reinterpret_cast<u64>(stream.data()),
            reinterpret_cast<u64>(stream.data()) + stream.size() * sizeof(u32),
            reinterpret_cast<u64>(stream.data())};
    std::vector<u32> packets;
    const auto ps_ud = Ud(0x1000);
    const auto vs_ud = Ud(0x2000);
    const std::array<u32, 1> clear{0};
    PutPacket(packets, 0x12, clear.data(), 1); // CLEAR_STATE (its body dword is unused)
    PutShader(packets, 0x08, kPsBase, ps_ud);
    PutShader(packets, 0x48, kVsBase, vs_ud);
    std::memcpy(reinterpret_cast<void*>(dcb.begin), packets.data(),
                packets.size() * sizeof(u32));
    u64 cmd = dcb.begin + packets.size() * sizeof(u32);
    dcb.cmd = cmd;
    // The DCB header lives outside the stream in reality; the observer reads it through `dcb`.
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    // Slot 0 must be found: the index stores slot + 1, so a stored 0 means "empty".
    Check(BbGameAsync::LookupForTest(cmd), "the draw's address is not in the ring");
    Check(BbGameAsync::GetSummary().prepared == 1, "one draw should have been prepared");

    std::array<u32, kFlatWords> got{};
    bool hit = false;
    Check(LiveFlat(kVsBase, vs_ud, got), "the vertex stage's flat data was not provided");
    Check(got == Expected(vs_ud), "the vertex stage's flat data differs from the walker's");
    Check(LiveFlat(kPsBase, ps_ud, got), "the pixel stage's flat data was not provided");
    Check(got == Expected(ps_ud), "the pixel stage's flat data differs from the walker's");
    // The walker must not run for a hit: this is the slot-0/index +1 path.
    Check(ProviderFlat(cmd, kVsBase, vs_ud, got, hit) && hit,
          "the vertex stage did not take the published copy");
    Check(got == Expected(vs_ud), "the provided vertex data differs from the walker's");
    Check(ProviderFlat(cmd, kPsBase, ps_ud, got, hit) && hit,
          "the pixel stage did not take the published copy");
    Check(got == Expected(ps_ud), "the provided pixel data differs from the walker's");

    // The provider is off outside BeginDraw/EndDraw.
    {
        Shader::Info info = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x2222);
        info.pgm_base = kVsBase;
        info.user_data = std::span<const u32>(vs_ud.data(), vs_ud.size());
        info.srt_info.walker_func = &Walk;
        info.srt_info.flattened_bufsize_dw = kFlatWords;
        info.RefreshFlatBuf();
        Check(info.flattened_ud_buf.size() == kFlatWords, "the live walk must still fill the data");
    }

    // A wrong user data register must be rejected and walked live (the value is the live one).
    std::array<u32, kFlatWords> mismatch{};
    auto other_ud = vs_ud;
    other_ud[3] ^= 0xDEADBEEFu;
    Check(ProviderFlat(cmd, kVsBase, other_ud, mismatch, hit), "the draw's data is missing");
    Check(!hit, "a wrong user data register was accepted");
    Check(mismatch == Expected(other_ud), "a wrong user data register was not walked live");
    Check(BbGameAsync::GetSummary().ud_mismatch >= 1, "the mismatch was not counted");

    // ---- the next draw: the walk skips the previous DRAW_INDEX packet ------------------------
    packets.clear();
    PutDrawIndex2(packets); // what dcb.drawIndex writes at the previous cmdptr
    std::memcpy(reinterpret_cast<void*>(dcb.cmd), packets.data(),
                packets.size() * sizeof(u32));
    u64 at = dcb.cmd + packets.size() * sizeof(u32);
    packets.clear();
    auto next_ud = vs_ud;
    next_ud[7] ^= 0x00FF00FFu;
    PutShader(packets, 0x48, kVsBase, next_ud);
    PutShader(packets, 0x08, kPsBase, ps_ud);
    std::memcpy(reinterpret_cast<void*>(at), packets.data(), packets.size() * sizeof(u32));
    at += packets.size() * sizeof(u32);
    dcb.cmd = at;
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    Check(BbGameAsync::LookupForTest(at), "the second draw was not published");
    Check(ProviderFlat(at, kVsBase, next_ud, got, hit) && hit,
          "the second draw did not take the published copy");
    Check(got == Expected(next_ud), "the scan did not pick up the second draw's user data");

    // ---- only the vertex stage has metadata: the slot is still published ---------------------
    packets.clear();
    PutShader(packets, 0x48, kVsBase, next_ud);
    PutShader(packets, 0x08, kUnknownPsBase, ps_ud); // no published PS program
    std::memcpy(reinterpret_cast<void*>(dcb.cmd), packets.data(),
                packets.size() * sizeof(u32));
    u64 only_vs = dcb.cmd + packets.size() * sizeof(u32);
    dcb.cmd = only_vs;
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    Check(BbGameAsync::LookupForTest(only_vs), "a VS-only draw was not published");
    Check(ProviderFlat(only_vs, kVsBase, next_ud, got, hit) && hit,
          "a VS-only draw did not provide its VS data");
    Check(ProviderFlat(only_vs, kUnknownPsBase, ps_ud, got, hit) && !hit,
          "a stage without metadata provided data");

    // ---- num_user_regs: only the declared registers are required and compared ----------------
    auto partial_ud = Ud(0x3000);
    packets.clear();
    PutShader(packets, 0x48, kPartialVsBase, partial_ud, 4);
    PutShader(packets, 0x08, kPsBase, ps_ud);
    std::memcpy(reinterpret_cast<void*>(dcb.cmd), packets.data(),
                packets.size() * sizeof(u32));
    u64 partial_at = dcb.cmd + packets.size() * sizeof(u32);
    dcb.cmd = partial_at;
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    Check(BbGameAsync::LookupForTest(partial_at), "a 4-register shader was skipped");
    Check(ProviderFlat(partial_at, kPartialVsBase, partial_ud, got, hit, &Walk4) && hit,
          "the partial stage did not take the published copy");
    Check(got == Expected(partial_ud, &Walk4), "the partial stage's data is wrong");
    // The registers beyond num_user_regs are stale in the SH bank: they must not decide a hit.
    auto stale_ud = partial_ud;
    stale_ud[9] ^= 0xDEADBEEFu;
    Check(ProviderFlat(partial_at, kPartialVsBase, stale_ud, got, hit, &Walk4) && hit,
          "an unused user data register rejected the slot");
    Check(got == Expected(partial_ud, &Walk4), "the stale registers changed the provided data");

    // ---- the fetch shader's V#s are read on the game thread ----------------------------------
    packets.clear();
    PutShader(packets, 0x48, kVsharpBase, g_vsharp_ud, 4);
    PutShader(packets, 0x08, kPsBase, ps_ud);
    std::memcpy(reinterpret_cast<void*>(dcb.cmd), packets.data(),
                packets.size() * sizeof(u32));
    u64 vsharp_at = dcb.cmd + packets.size() * sizeof(u32);
    dcb.cmd = vsharp_at;
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    Check(BbGameAsync::LookupForTest(vsharp_at), "the V# draw was not published");

    Shader::Info vsharp_info = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x4444);
    vsharp_info.pgm_base = kVsharpBase;
    vsharp_info.user_data = std::span<const u32>(g_vsharp_ud.data(), g_vsharp_ud.size());
    Gcn::Buffer taken[2]{};
    BbGameAsync::BeginDraw(vsharp_at);
    Check(BbGameAsync::TakeVsharps(vsharp_info, taken, 1), "the published V#s were not taken");
    Gcn::Buffer expected_sharp{};
    std::memcpy(&expected_sharp, g_vsharp_table, sizeof(expected_sharp));
    expected_sharp.base_address += 4; // the fetch shader's load offset
    Check(taken[0] == expected_sharp, "the published V# differs from the table's");
    Check(BbGameAsync::TakeVsharps(vsharp_info, taken, 2) == false, "a wrong count was accepted");
    auto moved_ud = g_vsharp_ud;
    moved_ud[3] ^= 0x00010000u;
    Shader::Info moved_info = vsharp_info;
    moved_info.user_data = std::span<const u32>(moved_ud.data(), moved_ud.size());
    Check(BbGameAsync::TakeVsharps(moved_info, taken, 1) == false,
          "a moved user data register was accepted");
    BbGameAsync::EndDraw();

    // ---- the ring wraps: an old address becomes a miss ---------------------------------------
    BbGameAsync::ResetForTest();
    std::fill(stream.begin(), stream.end(), 0);
    dcb.begin = reinterpret_cast<u64>(stream.data());
    dcb.end = dcb.begin + stream.size() * sizeof(u32);
    dcb.cmd = dcb.begin;
    packets.clear();
    PutShader(packets, 0x48, kVsBase, vs_ud);
    PutShader(packets, 0x08, kPsBase, ps_ud);
    std::memcpy(reinterpret_cast<void*>(dcb.begin), packets.data(),
                packets.size() * sizeof(u32));
    dcb.cmd = dcb.begin + packets.size() * sizeof(u32);
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    const u64 first = dcb.cmd;
    Check(BbGameAsync::LookupForTest(first), "the first draw of the wrap run is missing");
    // Each draw's packet sits where the previous observation started; the next scan skips it.
    std::vector<u32> draw;
    PutDrawIndex2(draw);
    for (u32 i = 0; i < 8300; ++i) {
        std::memcpy(reinterpret_cast<void*>(dcb.cmd), draw.data(),
                    draw.size() * sizeof(u32));
        dcb.cmd += draw.size() * sizeof(u32);
        BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    }
    Check(!BbGameAsync::LookupForTest(first), "the ring did not wrap the first address away");
    Check(BbGameAsync::LookupForTest(dcb.cmd), "the newest draw of the wrap run is missing");

    // ---- =0: nothing is prepared, nothing is looked up ---------------------------------------
    BbGameAsync::SetModeForTest(BbGameAsync::Mode::Off);
    BbGameAsync::ResetForTest();
    packets.clear();
    PutShader(packets, 0x48, kVsBase, vs_ud);
    PutShader(packets, 0x08, kPsBase, ps_ud);
    std::memcpy(reinterpret_cast<void*>(dcb.begin), packets.data(),
                packets.size() * sizeof(u32));
    dcb.cmd = dcb.begin + packets.size() * sizeof(u32);
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    Check(BbGameAsync::GetSummary().prepared == 0, "=0 prepared a draw");
    Check(!BbGameAsync::LookupForTest(dcb.cmd), "=0 published an address");

    std::printf("game-async-test: passed\n");
    return 0;
}
