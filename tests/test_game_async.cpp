// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: unit test for BB_GAME_ASYNC's game-thread preparation: a PM4 slice is scanned up to the
// DRAW_INDEX packet, the SH register block mirrored, the flattened user data published under the
// packet's guest address and used by Stage A's provider; only the user data registers the shader
// declares are required; the stages are prepared independently; the fetch shader's V#s are read
// on the game thread; a changed user data register is rejected; the ring wrap makes an old
// address a miss; =0 publishes nothing.
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_queue.h"
#include "cp/zero_cp_assembler.h"

#include "gcn/formats.h"
#include "gcn/sharps.h"
#include "memory/chunk_epoch.h"
#include "render/shader_v2.h"
#include "render/v2_ready.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/srt_walker.h"
#include "shader/v2/plan/plan.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <vector>

extern "C" {
extern int bb_test_trap_covered;
extern int (*bb_test_memory_is_mapped)(uintptr_t, uint64_t);
extern void (*bb_test_memory_read_backing)(uintptr_t, void*, uint64_t);
}

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kPsBase = 0x12345000u;
constexpr u32 kVsBase = 0x23456000u;
constexpr u32 kUnknownPsBase = 0x34567000u;
constexpr u32 kPartialVsBase = 0x45678000u;
constexpr u32 kVsharpBase = 0x56789000u;
constexpr u32 kSubVsBase = 0x67890000u;
constexpr u32 kFetchVsBase = 0x789A0000u;
constexpr u32 kFlatWords = 32;
constexpr u32 kDynVsBase = 0x7A000000u;
constexpr u32 kEpochVsBase = 0x7B000000u;
constexpr u32 kEpochSharpVsBase = 0x7C000000u;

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

/// What RefreshFlatBuf produces: the draw's user data registers, then the walker's copy. The
/// generated walker computes offsets through the flat buffer, so its result depends on that copy
/// being there.
std::array<u32, kFlatWords> ExpectedLive(const std::array<u32, 16>& ud,
                                         Shader::PFN_SrtWalker walker) {
    std::array<u32, kFlatWords> flat{};
    std::memcpy(flat.data(), ud.data(), sizeof(u32) * ud.size());
    walker(ud.data(), flat.data());
    return flat;
}

/// Reads a dynamic table dword offset from flat[0] (what the generated code's Compute does: it
/// loads a GetUserData offset from rsi, i.e. flat[0..15]) and records which entry it took.
u32* g_dyn_table = nullptr;
void WalkDynamic(const u32* user_data, u32* flat) {
    ++g_walks;
    const u32 offset = flat[0] & 3;
    flat[16] = offset;
    const u64 table = (u64(user_data[2]) | (u64(user_data[3]) << 32)) & 0xFFFFFFFFFFFull;
    if (table != 0) {
        flat[17] = *reinterpret_cast<const u32*>(table + u64(offset) * sizeof(u32));
    }
}

/// Reads the dword a user data table pointer points at.
void WalkTable(const u32* user_data, u32* flat) {
    ++g_walks;
    const u64 table = (u64(user_data[2]) | (u64(user_data[3]) << 32)) & 0xFFFFFFFFFFFull;
    if (table != 0) {
        flat[16] = *reinterpret_cast<const u32*>(table);
    }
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

/// The program header with `ud_count` declared user data registers, but only the first `written`
/// written (what a game does after CLEAR_STATE: the rest stay at their reset value, zero).
void PutShaderPart(std::vector<u32>& out, u32 sh_offset, u32 address,
                   const std::array<u32, 16>& user_data, u32 ud_count, u32 written) {
    const auto block = ProgramBlock(address, user_data, ud_count);
    std::vector<u32> body(1 + 4 + written);
    body[0] = sh_offset;
    std::memcpy(body.data() + 1, block.data(), 4 * sizeof(u32));
    std::memcpy(body.data() + 5, user_data.data(), written * sizeof(u32));
    PutPacket(out, 0x76, body.data(), u32(body.size()));
}

/// One user data pair of a stage (the fetch shader's code address, a table pointer).
void PutShPair(std::vector<u32>& out, u32 sh_block, u32 ud_index, u64 value) {
    const std::array<u32, 3> body{sh_block + 4 + ud_index, u32(value), u32(value >> 32)};
    PutPacket(out, 0x76, body.data(), u32(body.size()));
}

void PutDrawIndex2(std::vector<u32>& out) {
    const std::array<u32, 5> body{0x40, 0x100, 0, 3, 2}; // max size, base lo/hi, count, initiator
    PutPacket(out, 0x27, body.data(), u32(body.size()));
}

void PutDrawIndexAuto(std::vector<u32>& out, u32 count = 3) {
    const std::array<u32, 2> body{count, 2};
    PutPacket(out, 0x2D, body.data(), u32(body.size()));
}

void PutIndirectBuffer(std::vector<u32>& out, const u32* address, u32 dwords) {
    const u64 base = reinterpret_cast<u64>(address);
    const std::array<u32, 3> body{u32(base), u32(base >> 32), dwords};
    PutPacket(out, 0x3F, body.data(), u32(body.size()));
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
/// The submission test's vertex program: its fetch shader code address is UD[4..5], so a buffer
/// can change UD[0..1] without moving the fetch shader.
std::array<u32, 4> g_sub_fetch_code{0x00800000u, 0, 0, 0};
std::array<u32, 16> g_sub_ud{};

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
    const u64 fetch_code = reinterpret_cast<u64>(g_fetch_code.data());
    std::memcpy(&g_vsharp_ud[0], &fetch_code, sizeof(fetch_code));
    const u64 table = reinterpret_cast<u64>(g_vsharp_table);
    g_vsharp_ud[2] = u32(table);
    g_vsharp_ud[3] = u32(table >> 32);

    Shader::Info vsharp = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x4444);
    vsharp.pgm_base = kVsharpBase;
    vsharp.user_data = std::span<const u32>(g_vsharp_ud.data(), g_vsharp_ud.size());
    vsharp.has_fetch_shader = true;
    vsharp.fetch_shader_sgpr_base = 0;
    Shader::Gcn::FetchShaderData fetch;
    fetch.size = u32(sizeof(u32) * g_fetch_code.size());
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

    // A vertex program whose fetch shader address is UD[4..5] (UD[0..1] stay ordinary): the
    // submission tests change UD[0..1] between buffers and keep the V#s.
    const u64 sub_fetch = reinterpret_cast<u64>(g_sub_fetch_code.data());
    const u64 sub_table = reinterpret_cast<u64>(g_vsharp_table);
    g_sub_ud = Ud(0x9000);
    g_sub_ud[2] = u32(sub_table);
    g_sub_ud[3] = u32(sub_table >> 32);
    g_sub_ud[4] = u32(sub_fetch);
    g_sub_ud[5] = u32(sub_fetch >> 32);
    Shader::Info sub = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x5555);
    sub.pgm_base = kSubVsBase;
    sub.user_data = std::span<const u32>(g_sub_ud.data(), g_sub_ud.size());
    sub.has_fetch_shader = true;
    sub.fetch_shader_sgpr_base = 4;
    sub.srt_info.walker_func = &Walk;
    sub.srt_info.flattened_bufsize_dw = kFlatWords;
    Shader::Gcn::FetchShaderData sub_fetch_data;
    sub_fetch_data.size = u32(sizeof(u32) * g_sub_fetch_code.size());
    Shader::Gcn::VertexAttribute sub_attribute{};
    sub_attribute.sgpr_base = 2;
    sub_attribute.dword_offset = 0;
    sub_attribute.inst_offset = 4;
    sub_fetch_data.attributes.push_back(sub_attribute);
    BbGameAsync::PublishProgram(kSubVsBase, sub, sub_fetch_data);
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
                  Shader::PFN_SrtWalker walker = &Walk, u32 words = kFlatWords, u64 stamp = 0) {
    BbGameAsync::BeginDraw(address, stamp);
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
    constexpr u32 kPacketCount = 1u << 17;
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
    // Two GPU-side writers in flight (here on two host threads) must keep the publisher off the
    // tables: the counter packs generation and active writers, so a second writer does not make
    // the sequence look idle again.
    {
        BbGameAsync::BeginGpuMemWrite(); // writer 1: this (submission) thread
        std::atomic<bool> began{false};
        std::atomic<bool> finish{false};
        std::thread second{[&] {
            BbGameAsync::BeginGpuMemWrite(); // writer 2: its own depth, the same counter
            began.store(true, std::memory_order_release);
            while (!finish.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            BbGameAsync::EndGpuMemWrite();
        }};
        while (!began.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
        Check(!BbGameAsync::LookupForTest(cmd),
              "a draw was published while two GPU-side writers were in flight");
        finish.store(true, std::memory_order_release);
        second.join();
        BbGameAsync::EndGpuMemWrite();
    }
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

    // ---- CLEAR_STATE: the whole SH block is known zero again ---------------------------------
    // The game writes the program headers and only the first two user data registers; the rest
    // keep the zero CLEAR_STATE left them at. Those registers are known, not unknown, so the
    // draw is published and Stage A hits when its live registers carry the same zeros.
    auto clear_ps_ud = Ud(0x7000);
    auto clear_vs_ud = Ud(0x8000);
    packets.clear();
    PutPacket(packets, 0x12, clear.data(), 1);
    PutShaderPart(packets, 0x08, kPsBase, clear_ps_ud, 8, 2);
    PutShaderPart(packets, 0x48, kVsBase, clear_vs_ud, 8, 2);
    std::memcpy(reinterpret_cast<void*>(dcb.cmd), packets.data(),
                packets.size() * sizeof(u32));
    u64 clear_at = dcb.cmd + packets.size() * sizeof(u32);
    dcb.cmd = clear_at;
    BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    Check(BbGameAsync::LookupForTest(clear_at), "a draw after CLEAR_STATE was not published");
    auto clear_live_ud = clear_vs_ud;
    std::fill(clear_live_ud.begin() + 2, clear_live_ud.end(), 0u); // what the game left alone
    auto clear_walked_ud = clear_live_ud;
    clear_live_ud[9] = 0xDEADBEEFu; // beyond num_user_regs: stale, not compared
    Check(ProviderFlat(clear_at, kVsBase, clear_live_ud, got, hit) && hit,
          "the zeroed user data of CLEAR_STATE was not used");
    Check(got == Expected(clear_walked_ud), "the CLEAR_STATE user data differs");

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
    // More draws than the slot ring holds: the first publication must be overwritten.
    for (u32 i = 0; i < 16600; ++i) {
        std::memcpy(reinterpret_cast<void*>(dcb.cmd), draw.data(),
                    draw.size() * sizeof(u32));
        dcb.cmd += draw.size() * sizeof(u32);
        BbGameAsync::ObserveDraw(reinterpret_cast<u64>(&dcb), 0);
    }
    Check(!BbGameAsync::LookupForTest(first), "the ring did not wrap the first address away");
    Check(BbGameAsync::LookupForTest(dcb.cmd), "the newest draw of the wrap run is missing");

    // ---- ObserveSubmission: state inherited across the game's command buffers -----------------
    BbGameAsync::ResetForTest();
    {
        std::vector<u32> state;
        PutPacket(state, 0x12, clear.data(), 1);
        auto state_ps_ud = Ud(0xA000);
        PutShaderPart(state, 0x08, kPsBase, state_ps_ud, 8, 8);
        PutShaderPart(state, 0x48, kSubVsBase, g_sub_ud, 8, 6);
        BbGameAsync::ObserveSubmission(state.data(), state.size(),
                                       reinterpret_cast<u64>(state.data()), 1);
        Check(BbGameAsync::GetSummary().prepared == 0, "a state-only submission prepared a draw");

        std::vector<u32> inner;
        PutDrawIndexAuto(inner, 4);
        std::vector<u32> draws;
        const std::array<u32, 3> changed_pair{0x4C, 0x11112222u, 0x33334444u};
        PutPacket(draws, 0x76, changed_pair.data(), u32(changed_pair.size()));
        const size_t direct_at = draws.size();
        PutDrawIndex2(draws);
        PutIndirectBuffer(draws, inner.data(), u32(inner.size()));
        const u64 draws_base = reinterpret_cast<u64>(draws.data());
        BbGameAsync::ObserveSubmission(draws.data(), draws.size(), draws_base, 2);
        const u64 direct_addr = draws_base + direct_at * sizeof(u32);
        const u64 auto_addr = reinterpret_cast<u64>(inner.data());
        Check(BbGameAsync::LookupForTest(direct_addr), "the submission's direct draw is missing");
        Check(BbGameAsync::LookupForTest(auto_addr), "the submission's indirect draw is missing");
        Check(BbGameAsync::GetSummary().prepared == 2,
              "the two submission draws were not prepared");

        auto live_ud = g_sub_ud;
        live_ud[0] = 0x11112222u;
        live_ud[1] = 0x33334444u;
        live_ud[6] = 0;
        live_ud[7] = 0; // never written: CLEAR_STATE left them zero
        auto walked_ud = live_ud;
        std::fill(walked_ud.begin() + 8, walked_ud.end(), 0u);
        Check(ProviderFlat(direct_addr, kSubVsBase, live_ud, got, hit, &Walk, kFlatWords, 2) &&
                  hit,
              "the submission's draw did not take the published copy");
        Check(got == Expected(walked_ud), "the submission's flat data differs");
        // The slot belongs to submission 2: an earlier submission at the same guest address
        // must walk live (its frame's tables were overwritten by the later publication).
        Check(ProviderFlat(direct_addr, kSubVsBase, live_ud, got, hit, &Walk, kFlatWords, 1) &&
                  !hit,
              "a slot of another submission was taken");

        Shader::Info sub_info =
            MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x5555);
        sub_info.pgm_base = kSubVsBase;
        sub_info.user_data = std::span<const u32>(live_ud.data(), live_ud.size());
        Gcn::Buffer taken[2]{};
        BbGameAsync::BeginDraw(auto_addr, 2);
        Check(BbGameAsync::TakeVsharps(sub_info, taken, 1),
              "the submission's indirect draw has no V#s");
        Gcn::Buffer expected_sharp{};
        std::memcpy(&expected_sharp, g_vsharp_table, sizeof(expected_sharp));
        expected_sharp.base_address += 4;
        Check(taken[0] == expected_sharp, "the submission's V# differs from the table's");
        BbGameAsync::EndDraw();
    }

    // ---- FetchMeta: the pair arrives with the first live draw; every variant is published -----
    BbGameAsync::ResetForTest();
    {
        std::array<u32, 4> fetch_a{0x00800011u, 0, 0, 0};
        std::array<u32, 4> fetch_b{0x00800022u, 0, 0, 0};
        // A second descriptor after the first one in the same V# table.
        Gcn::Buffer second{};
        second.base_address = 0x8000;
        second.stride = 16;
        second.num_records = 8;
        std::memcpy(g_vsharp_table + 6, &second, sizeof(second));

        auto fetch_ud = Ud(0xC000);
        fetch_ud[6] = 0;
        fetch_ud[7] = 0; // the game declares 8 but writes 6
        const u64 table = reinterpret_cast<u64>(g_vsharp_table);
        fetch_ud[2] = u32(table);
        fetch_ud[3] = u32(table >> 32);
        fetch_ud[4] = u32(reinterpret_cast<u64>(fetch_a.data()));
        fetch_ud[5] = u32(reinterpret_cast<u64>(fetch_a.data()) >> 32);

        Shader::Info template_info =
            MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x6666);
        template_info.pgm_base = kFetchVsBase;
        template_info.user_data = std::span<const u32>(fetch_ud.data(), fetch_ud.size());
        template_info.has_fetch_shader = false;
        BbGameAsync::PublishProgram(kFetchVsBase, template_info); // no fetch shader pair yet

        Shader::Info live = template_info;
        live.has_fetch_shader = true;
        live.fetch_shader_sgpr_base = 4;
        Shader::Gcn::FetchShaderData fetch_a_data;
        fetch_a_data.size = u32(sizeof(u32) * fetch_a.size());
        Shader::Gcn::VertexAttribute attribute_a{};
        attribute_a.sgpr_base = 2;
        attribute_a.dword_offset = 0;
        attribute_a.inst_offset = 4;
        fetch_a_data.attributes.push_back(attribute_a);
        BbGameAsync::PublishProgram(kFetchVsBase, live, fetch_a_data); // learns s[4:5]

        auto fetch_ud_b = fetch_ud;
        fetch_ud_b[4] = u32(reinterpret_cast<u64>(fetch_b.data()));
        fetch_ud_b[5] = u32(reinterpret_cast<u64>(fetch_b.data()) >> 32);
        Shader::Info live_b = live;
        live_b.user_data = std::span<const u32>(fetch_ud_b.data(), fetch_ud_b.size());
        Shader::Gcn::FetchShaderData fetch_b_data;
        fetch_b_data.size = u32(sizeof(u32) * fetch_b.size());
        Shader::Gcn::VertexAttribute attribute_b{};
        attribute_b.sgpr_base = 2;
        attribute_b.dword_offset = 6;
        attribute_b.inst_offset = 8;
        fetch_b_data.attributes.push_back(attribute_b);
        BbGameAsync::PublishProgram(kFetchVsBase, live_b, fetch_b_data);

        std::vector<u32> words;
        PutPacket(words, 0x12, clear.data(), 1);
        PutShaderPart(words, 0x48, kFetchVsBase, fetch_ud, 8, 6);
        const size_t draw_a_at = words.size();
        PutDrawIndex2(words);
        PutShPair(words, 0x48, 4, reinterpret_cast<u64>(fetch_b.data()));
        const size_t draw_b_at = words.size();
        PutDrawIndex2(words);
        const u64 base = reinterpret_cast<u64>(words.data());
        BbGameAsync::ObserveSubmission(words.data(), words.size(), base, 3);
        const u64 draw_a_addr = base + draw_a_at * sizeof(u32);
        const u64 draw_b_addr = base + draw_b_at * sizeof(u32);
        Check(BbGameAsync::LookupForTest(draw_a_addr),
              "the first fetch variant was not published");
        Check(BbGameAsync::LookupForTest(draw_b_addr),
              "the second fetch variant was not published");

        Gcn::Buffer taken[2]{};
        Shader::Info info_a = live;
        BbGameAsync::BeginDraw(draw_a_addr, 3);
        Check(BbGameAsync::TakeVsharps(info_a, taken, 1), "variant A's V# was not published");
        Check(taken[0].base_address == 0x4004, "variant A's V# is wrong");
        BbGameAsync::EndDraw();
        Shader::Info info_b = live_b;
        BbGameAsync::BeginDraw(draw_b_addr, 3);
        Check(BbGameAsync::TakeVsharps(info_b, taken, 1), "variant B's V# was not published");
        Check(taken[0].base_address == 0x8008, "variant B's V# is wrong");
        BbGameAsync::EndDraw();
    }

    // ---- flat[0..15] is the draw's user data: the walker reads its dynamic offsets there ------
    BbGameAsync::ResetForTest();
    {
        g_dyn_table = static_cast<u32*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
        Check(g_dyn_table != MAP_FAILED, "the dynamic table mapping failed");
        for (u32 i = 0; i < 4; ++i) {
            g_dyn_table[i] = 0xD0000000u + i * 7u;
        }
        auto dyn_ud = Ud(0xE000);
        dyn_ud[0] = 0x12345679u; // & 3 = 1: a non-zero dynamic offset
        const u64 table = reinterpret_cast<u64>(g_dyn_table);
        dyn_ud[2] = u32(table);
        dyn_ud[3] = u32(table >> 32);
        Shader::Info dyn = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x7777);
        dyn.pgm_base = kDynVsBase;
        dyn.user_data = std::span<const u32>(dyn_ud.data(), 8);
        dyn.srt_info.walker_func = &WalkDynamic;
        dyn.srt_info.flattened_bufsize_dw = 18; // the user data and the two slots the walker writes
        BbGameAsync::PublishProgram(kDynVsBase, dyn);

        std::vector<u32> words;
        PutPacket(words, 0x12, clear.data(), 1);
        PutShader(words, 0x48, kDynVsBase, dyn_ud, 16);
        const size_t draw_at = words.size();
        PutDrawIndex2(words);
        const u64 base = reinterpret_cast<u64>(words.data());
        BbGameAsync::ObserveSubmission(words.data(), words.size(), base, 4);
        const u64 draw_addr = base + draw_at * sizeof(u32);
        Check(BbGameAsync::LookupForTest(draw_addr), "the dynamic-walker draw is missing");
        got.fill(0);
        Check(ProviderFlat(draw_addr, kDynVsBase, dyn_ud, got, hit, &WalkDynamic, 18, 4) && hit,
              "the dynamic-walker draw did not take the published copy");
        Check(got == ExpectedLive(dyn_ud, &WalkDynamic),
              "the published flat data differs from the live walk");
        Check(std::memcmp(got.data(), dyn_ud.data(), sizeof(u32) * 8) == 0,
              "flat[0..8) is not the draw's user data");
        Check(got[16] == (dyn_ud[0] & 3), "the walker did not read its dynamic offset from flat");
        Check(got[17] == g_dyn_table[dyn_ud[0] & 3], "the walker read the wrong table entry");
        Check(got[18] == 0, "the copy beyond the walker's slots is not zero");
    }

    // ---- a table rewritten after the snapshot invalidates it (ChunkEpoch) ---------------------
    BbMem::ChunkEpoch::Init();
    BbGameAsync::ResetForTest();
    {
        u32* const epoch_table = static_cast<u32*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                                                        -1, 0));
        Check(epoch_table != MAP_FAILED, "the epoch table mapping failed");
        *epoch_table = 0x11111111u;
        auto epoch_ud = Ud(0xF000);
        const u64 table = reinterpret_cast<u64>(epoch_table);
        epoch_ud[2] = u32(table);
        epoch_ud[3] = u32(table >> 32);
        Shader::Info epoch = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x8888);
        epoch.pgm_base = kEpochVsBase;
        epoch.user_data = std::span<const u32>(epoch_ud.data(), 8);
        epoch.srt_info.walker_func = &WalkTable;
        epoch.srt_info.flattened_bufsize_dw = 17; // the user data and the one slot the walker writes
        BbGameAsync::PublishProgram(kEpochVsBase, epoch);

        std::vector<u32> words;
        PutPacket(words, 0x12, clear.data(), 1);
        PutShader(words, 0x48, kEpochVsBase, epoch_ud, 8);
        const size_t draw_at = words.size();
        PutDrawIndex2(words);
        const u64 base = reinterpret_cast<u64>(words.data());
        BbGameAsync::ObserveSubmission(words.data(), words.size(), base, 5);
        const u64 draw_addr = base + draw_at * sizeof(u32);
        Check(BbGameAsync::LookupForTest(draw_addr), "the epoch draw is missing");
        got.fill(0);
        Check(ProviderFlat(draw_addr, kEpochVsBase, epoch_ud, got, hit, &WalkTable, 17, 5) && hit,
              "the epoch draw did not take the published copy");
        Check(got[16] == 0x11111111u, "the published table value is wrong");
        const u64 invalidated = BbGameAsync::GetSummary().ce_invalidated;
        *epoch_table = 0x22222222u;                  // the constant engine's write
        BbMem::ChunkEpoch::Bump(table, sizeof(u32)); // ...and its chunk counter
        got.fill(0);
        Check(ProviderFlat(draw_addr, kEpochVsBase, epoch_ud, got, hit, &WalkTable, 17, 5),
              "the live walk failed after the write");
        Check(!hit, "a snapshot over a bumped chunk was taken");
        Check(got[16] == 0x22222222u, "the live fallback did not read the new table value");
        Check(BbGameAsync::GetSummary().ce_invalidated > invalidated,
              "the chunk invalidation was not counted");

        // The same for the fetch shader's V# table: a write after the snapshot falls back live.
        u32* const sharp_code = static_cast<u32*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                                                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                                                       -1, 0));
        Check(sharp_code != MAP_FAILED, "the fetch code mapping failed");
        sharp_code[0] = 0x00800000u;
        Gcn::Buffer sharp{};
        sharp.base_address = 0x4000;
        sharp.stride = 8;
        sharp.num_records = 4;
        std::memcpy(g_vsharp_table, &sharp, sizeof(sharp));
        auto sharp_ud = Ud(0x1200);
        sharp_ud[6] = 0;
        sharp_ud[7] = 0; // the game declares 8 but writes 6
        const u64 sharp_table = reinterpret_cast<u64>(g_vsharp_table);
        const u64 code = reinterpret_cast<u64>(sharp_code);
        sharp_ud[2] = u32(sharp_table);
        sharp_ud[3] = u32(sharp_table >> 32);
        sharp_ud[4] = u32(code);
        sharp_ud[5] = u32(code >> 32);
        Shader::Info sharp_info = MakeInfo(Shader::HwStage::Vertex, Shader::SwStage::Vertex, 0x9999);
        sharp_info.pgm_base = kEpochSharpVsBase;
        sharp_info.user_data = std::span<const u32>(sharp_ud.data(), sharp_ud.size());
        sharp_info.has_fetch_shader = true;
        sharp_info.fetch_shader_sgpr_base = 4;
        Shader::Gcn::FetchShaderData sharp_fetch;
        sharp_fetch.size = 4 * sizeof(u32);
        Shader::Gcn::VertexAttribute sharp_attribute{};
        sharp_attribute.sgpr_base = 2;
        sharp_attribute.dword_offset = 0;
        sharp_attribute.inst_offset = 4;
        sharp_fetch.attributes.push_back(sharp_attribute);
        BbGameAsync::PublishProgram(kEpochSharpVsBase, sharp_info, sharp_fetch);

        words.clear();
        PutPacket(words, 0x12, clear.data(), 1);
        PutShaderPart(words, 0x48, kEpochSharpVsBase, sharp_ud, 8, 6);
        const size_t sharp_at = words.size();
        PutDrawIndex2(words);
        BbGameAsync::ObserveSubmission(words.data(), words.size(), base, 6);
        const u64 sharp_addr = base + sharp_at * sizeof(u32);
        Check(BbGameAsync::LookupForTest(sharp_addr), "the V# epoch draw is missing");
        Gcn::Buffer taken[1]{};
        BbGameAsync::BeginDraw(sharp_addr, 6);
        Check(BbGameAsync::TakeVsharps(sharp_info, taken, 1),
              "the V# snapshot was not published");
        Gcn::Buffer expected_sharp = sharp;
        expected_sharp.base_address += 4;
        Check(taken[0] == expected_sharp, "the published V# is wrong");
        BbGameAsync::EndDraw();

        Gcn::Buffer changed = sharp;
        changed.base_address = 0x9000;
        Gcn::Buffer changed_live = changed;
        changed_live.base_address += 4; // the fetch shader's load offset
        std::memcpy(g_vsharp_table, &changed, sizeof(changed));
        BbMem::ChunkEpoch::Bump(sharp_table, sizeof(Gcn::Buffer));
        BbGameAsync::BeginDraw(sharp_addr, 6);
        Check(!BbGameAsync::TakeVsharps(sharp_info, taken, 1),
              "a V# snapshot over a bumped chunk was taken");
        BbGameAsync::EndDraw();
        Check(sharp_fetch.attributes[0].GetSharp(sharp_info) == changed_live,
              "the live V# read did not see the new descriptor");
    }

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

    // ---- BbGnmReady + V2Ready admission, provenance, Set-2 grow & epoch tests ----------------
    {
        Vulkan::V2Ready::InitializeForUnitTest();
        BbGnmReady::ResetForTest();
        BbGnmReady::SetWantedForTest(1);
        BbGnmReady::SetSharpHooksInstalledForTest(BbGnmReady::kHookAllCovered);

        // Verify growable 8-way bucket table never silently evicts (resizes sets until limit).
        {
            u32 grown_sets = 0;
            bool became_unavailable = false;
            Check(Vulkan::V2Ready::TestGrowTableForUnitTest(true, 9u, grown_sets,
                                                            became_unavailable),
                  "V2Ready image table grows instead of evicting");
            Check(!became_unavailable && grown_sets > 2048u,
                  "V2Ready image table grew cleanly above default sets");
            Check(Vulkan::V2Ready::TestGrowTableForUnitTest(false, 9u, grown_sets,
                                                            became_unavailable) &&
                      !became_unavailable && grown_sets > 256u,
                  "V2Ready sampler table grows cleanly on 9th bucket collision");
            Check(Vulkan::V2Ready::TestGrowTableForUnitTest(true, ~0u, grown_sets,
                                                            became_unavailable) &&
                      became_unavailable,
                  "V2Ready sets context unavailable at max table collision instead of evicting");
        }
        Vulkan::V2Ready::InitializeForUnitTest();

        u32* const srt_mem = static_cast<u32*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                                                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1,
                                                    0));
        Check(srt_mem != MAP_FAILED, "Ready SRT mapping failed");

        Gcn::Image tsharp{};
        tsharp.base_address = 0x12345;
        tsharp.width = 64;
        tsharp.height = 32;
        tsharp.data_format = u64(Gcn::DataFormat::Format8_8_8_8);
        tsharp.num_format = u64(Gcn::NumberFormat::Unorm);
        tsharp.dst_sel_x = u64(Gcn::CompSwizzle::Red);
        tsharp.dst_sel_y = u64(Gcn::CompSwizzle::Green);
        tsharp.dst_sel_z = u64(Gcn::CompSwizzle::Blue);
        tsharp.dst_sel_w = u64(Gcn::CompSwizzle::Alpha);
        tsharp.type = u64(Gcn::ImageType::Color2D);

        Gcn::Sampler ssharp{};
        ssharp.clamp_x = Gcn::ClampMode::Wrap;
        ssharp.clamp_y = Gcn::ClampMode::Mirror;
        ssharp.clamp_z = Gcn::ClampMode::ClampLastTexel;
        ssharp.filter_mode = Gcn::FilterMode::Blend;
        ssharp.min_lod = 0;
        ssharp.max_lod = 12;

        std::memcpy(srt_mem, &tsharp, sizeof(tsharp));
        std::memcpy(srt_mem + 8, &ssharp, sizeof(ssharp));

        static uintptr_t ready_srt_lo = 0;
        static uintptr_t ready_srt_hi = 0;
        ready_srt_lo = reinterpret_cast<uintptr_t>(srt_mem);
        ready_srt_hi = ready_srt_lo + 4096;
        auto prev_mapped = bb_test_memory_is_mapped;
        auto prev_read = bb_test_memory_read_backing;
        bb_test_memory_is_mapped = +[](uintptr_t a, uint64_t sz) -> int {
            return a >= ready_srt_lo && a + sz <= ready_srt_hi ? 1 : 0;
        };
        bb_test_memory_read_backing = +[](uintptr_t a, void* out, uint64_t sz) {
            std::memcpy(out, reinterpret_cast<const void*>(a), sz);
        };

        std::array<u32, 8> tsharp_dwords{};
        std::array<u32, 4> ssharp_dwords{};
        std::memcpy(tsharp_dwords.data(), &tsharp, sizeof(tsharp));
        std::memcpy(ssharp_dwords.data(), &ssharp, sizeof(ssharp));

        BineReadyResourceSlot img_slot{};
        img_slot.plan_slot = 0;
        img_slot.binding.kind = static_cast<uint8_t>(Vulkan::ShaderV2::DescriptorKind::SampledImage);
        img_slot.binding.dwords = 8;
        img_slot.binding.usage = u16(GcnV2::Plan::UsageSample);
        img_slot.binding.table_mask = 0xFFu;
        for (u32 i = 0; i < 8; ++i) {
            img_slot.binding.source[i] = 2u;
            img_slot.binding.table_offset[i] = i * 4u;
        }
        bool is_null = false;
        Check(Vulkan::ShaderV2::MatchReadyImageSlot(tsharp_dwords, img_slot.binding.usage, false,
                                                    img_slot.expected_spec_key,
                                                    img_slot.bindless_kind, is_null) &&
                  !is_null,
              "MatchReadyImageSlot failed on test 2D T#");

        BineReadyResourceSlot smp_slot{};
        smp_slot.plan_slot = 1;
        smp_slot.binding.kind = static_cast<uint8_t>(Vulkan::ShaderV2::DescriptorKind::Sampler);
        smp_slot.binding.dwords = 4;
        smp_slot.binding.usage = u16(GcnV2::Plan::UsageSample);
        smp_slot.binding.table_mask = 0x0Fu;
        for (u32 i = 0; i < 4; ++i) {
            smp_slot.binding.source[i] = 2u;
            smp_slot.binding.table_offset[i] = 32u + i * 4u;
        }
        Check(Vulkan::ShaderV2::MatchReadySamplerSlot(ssharp_dwords, smp_slot.binding.usage, 0,
                                                      smp_slot.expected_spec_key, is_null) &&
                  !is_null,
              "MatchReadySamplerSlot failed on test S#");

        const std::array<BineReadyResourceSlot, 2> ps_slots{img_slot, smp_slot};
        constexpr u64 kReadyVsHash = 0x101010101u;
        constexpr u64 kReadyPsHash = 0x202020202u;
        constexpr u64 kReadyPsState = 0x55AAu;

        BbGnmReady::StagePublishInfo vs_pub{};
        vs_pub.pgm_addr = kVsBase;
        vs_pub.pgm_hash = kReadyVsHash;
        vs_pub.sw_stage = static_cast<u32>(Shader::SwStage::Vertex);
        vs_pub.stage_state = 0;
        vs_pub.ready = true;
        BbGnmReady::PublishReadyStage(vs_pub);

        BbGnmReady::StagePublishInfo ps_pub{};
        ps_pub.pgm_addr = kPsBase;
        ps_pub.pgm_hash = kReadyPsHash;
        ps_pub.sw_stage = static_cast<u32>(Shader::SwStage::Fragment);
        ps_pub.stage_state = kReadyPsState;
        ps_pub.root_ptr_mask = static_cast<u16>(1u << 2); // pair s2..s3
        ps_pub.root_read_bytes[2] = 48u;
        ps_pub.sharp_ud_mask = 0b1100u; // s2..s3
        ps_pub.has_images = true;
        ps_pub.ready = true;
        ps_pub.resources = ps_slots;
        BbGnmReady::PublishReadyStage(ps_pub);

        auto ready_ps_ud = Ud(0x5500);
        const u64 srt_ptr = reinterpret_cast<u64>(srt_mem);
        ready_ps_ud[2] = u32(srt_ptr);
        ready_ps_ud[3] = u32(srt_ptr >> 32);

        const u32 clear_body = 0;
        const u32 nop_body = 0;
        const int prev_trap = bb_test_trap_covered;
        bb_test_trap_covered = 1;
        std::vector<u32> words;

        // 1) Uncovered SET_SH_REG (without NoteLibSetReg) must be rejected by provenance.
        PutPacket(words, 0x12, &clear_body, 1);
        PutShader(words, 0x48, kVsBase, vs_ud);
        PutShader(words, 0x08, kPsBase, ready_ps_ud);
        const size_t bad_draw_at = words.size();
        PutDrawIndex2(words);
        const u64 bad_base = reinterpret_cast<u64>(words.data());
        BbGnmReady::ObserveSubmission(words.data(), words.size(), bad_base, 100);
        Check(BbGnmReady::GetSummary().cp_draws_rejected_prov >= 1,
              "uncovered SET_SH_REG rejected for provenance");
        Check(!BbGnmReady::BeginDraw(bad_base + bad_draw_at * sizeof(u32), 100),
              "uncovered draw admitted in BeginDraw");

        // 1b) Untrapped SRT page (bb_test_trap_covered = 0) must be rejected in HandleDrawPacket.
        {
            bb_test_trap_covered = 0;
            std::vector<u32> untrap;
            PutPacket(untrap, 0x12, &clear_body, 1);
            const size_t vs_u = untrap.size();
            PutShader(untrap, 0x48, kVsBase, vs_ud);
            const size_t ps_u = untrap.size();
            PutShader(untrap, 0x08, kPsBase, ready_ps_ud);
            const size_t untrap_draw_at = untrap.size();
            PutDrawIndex2(untrap);
            const u64 untrap_base = reinterpret_cast<u64>(untrap.data());
            BbGnmReady::NoteLibSetReg(untrap_base + vs_u * sizeof(u32));
            BbGnmReady::NoteLibSetReg(untrap_base + ps_u * sizeof(u32));
            const u64 prev_untrap = BbGnmReady::GetSummary().cp_draws_rejected_untrapped;
            BbGnmReady::ObserveSubmission(untrap.data(), untrap.size(), untrap_base, 1001);
            Check(BbGnmReady::GetSummary().cp_draws_rejected_untrapped > prev_untrap,
                  "untrapped SRT draw was not rejected in HandleDrawPacket");
            Check(!BbGnmReady::BeginDraw(untrap_base + untrap_draw_at * sizeof(u32), 1001),
                  "untrapped SRT draw admitted in BeginDraw");
            bb_test_trap_covered = 1;
        }

        // 2) Covered SET_SH_REG (direct + cross-DCB trailing-NOP rollover) admits draw & pre-registers.
        std::vector<u32> sub1;
        PutPacket(sub1, 0x12, &clear_body, 1);
        const size_t vs_pkt = sub1.size();
        PutShader(sub1, 0x48, kVsBase, vs_ud);
        const size_t ps_nop_pkt = sub1.size();
        PutPacket(sub1, 0x10, &nop_body, 1); // rollover trailing NOP marked by libGnm
        const u64 sub1_base = reinterpret_cast<u64>(sub1.data());
        BbGnmReady::NoteLibSetReg(sub1_base + vs_pkt * sizeof(u32));
        BbGnmReady::NoteLibSetReg(sub1_base + ps_nop_pkt * sizeof(u32));
        BbGnmReady::ObserveSubmission(sub1.data(), sub1.size(), sub1_base, 101);

        std::vector<u32> sub2;
        PutShader(sub2, 0x08, kPsBase, ready_ps_ud);
        const size_t ok_draw_at = sub2.size();
        PutDrawIndex2(sub2);
        const u64 ok_base = reinterpret_cast<u64>(sub2.data());
        BbGnmReady::ObserveSubmission(sub2.data(), sub2.size(), ok_base, 102);
        const auto sum_after = BbGnmReady::GetSummary();
        Check(sum_after.cp_draws_admitted >= 1 && sum_after.images_preregistered >= 1 &&
                  sum_after.samplers_preregistered >= 1 && sum_after.rollover_set_regs >= 1,
              "covered rollover submission did not admit draw and pre-register T#/S#");

        std::vector<Vulkan::V2Ready::PendingImageSlot> pending_imgs;
        std::vector<Vulkan::V2Ready::PendingSamplerSlot> pending_smps;
        Vulkan::V2Ready::TakePendingAdmissions(pending_imgs, pending_smps);
        Check(pending_imgs.size() == 1 && pending_smps.size() == 1,
              "pending admission queue count mismatch");
        u64 max_seq = 0;
        for (const auto& img : pending_imgs) {
            Vulkan::V2Ready::RegisterImage(img.tsharp, img.spec_key, 42u);
            max_seq = std::max(max_seq, img.reg_seq);
        }
        for (const auto& smp : pending_smps) {
            Vulkan::V2Ready::RegisterSampler(smp.ssharp, smp.spec_key, 7u);
            max_seq = std::max(max_seq, smp.reg_seq);
        }

        const u64 ok_draw_addr = ok_base + ok_draw_at * sizeof(u32);
        // Deferred publication check: StagePublishedSeq alone must not satisfy BeginDraw.
        Vulkan::V2Ready::StagePublishedSeq(max_seq);
        Check(!Vulkan::V2Ready::IsPublishedSeqCovered(max_seq),
              "StagePublishedSeq satisfied IsPublishedSeqCovered before CommitPublishedSeq");
        Check(!BbGnmReady::BeginDraw(ok_draw_addr, 102),
              "BeginDraw admitted draw with staged-only published_seq");
        Vulkan::V2Ready::CommitPublishedSeq(max_seq);
        Check(Vulkan::V2Ready::IsPublishedSeqCovered(max_seq),
              "CommitPublishedSeq did not publish max_seq");

        Check(BbGnmReady::BeginDraw(ok_draw_addr, 102), "covered admitted draw BeginDraw failed");
        Check(BbGnmReady::HasAdmittedDraw(), "HasAdmittedDraw false inside BeginDraw");
        Check(BbGnmReady::CurrentRequiredSeq() == max_seq, "CurrentRequiredSeq mismatch");
        Check(BbGnmReady::IsStageAdmitted(static_cast<u32>(Shader::SwStage::Fragment),
                                          kReadyPsHash, kReadyPsState) &&
                  !BbGnmReady::IsStageAdmitted(static_cast<u32>(Shader::SwStage::Fragment),
                                               kReadyPsHash, kReadyPsState + 1) &&
                  !BbGnmReady::IsStageAdmitted(static_cast<u32>(Shader::SwStage::Vertex),
                                               kReadyVsHash, 0),
              "IsStageAdmitted stage_state match failed");
        BbGnmReady::EndDraw();
        Check(!BbGnmReady::HasAdmittedDraw(), "HasAdmittedDraw stayed true after EndDraw");
        Check(BbGnmReady::CurrentRequiredSeq() == 0, "CurrentRequiredSeq non-zero after EndDraw");

        // 2b) One-shot NoteLibSetReg ticket consumption: DCB ring reuse without fresh hooks fails.
        {
            const u64 prev_prov = BbGnmReady::GetSummary().cp_draws_rejected_prov;
            BbGnmReady::ObserveSubmission(sub1.data(), sub1.size(), sub1_base, 103);
            BbGnmReady::ObserveSubmission(sub2.data(), sub2.size(), ok_base, 104);
            Check(BbGnmReady::GetSummary().cp_draws_rejected_prov > prev_prov,
                  "NoteLibSetReg ticket survived DCB reuse");
            Check(!BbGnmReady::BeginDraw(ok_draw_addr, 104),
                  "reused DCB without fresh NoteLibSetReg admitted in BeginDraw");
        }

        // 2c) Root-pointer provenance check when sharp_ud_mask == 0 but root_ptr_mask != 0.
        {
            constexpr u32 kPsRootOnlyBase = 0x13345000u;
            BbGnmReady::StagePublishInfo root_pub = ps_pub;
            root_pub.pgm_addr = kPsRootOnlyBase;
            root_pub.pgm_hash = kReadyPsHash + 1u;
            root_pub.sharp_ud_mask = 0;
            root_pub.root_ptr_mask = static_cast<u16>(1u << 2);
            root_pub.root_read_bytes[2] = 48u;
            BbGnmReady::PublishReadyStage(root_pub);

            std::vector<u32> root_sub;
            PutPacket(root_sub, 0x12, &clear_body, 1);
            const size_t vs_r = root_sub.size();
            PutShader(root_sub, 0x48, kVsBase, vs_ud);
            PutShader(root_sub, 0x08, kPsRootOnlyBase, ready_ps_ud); // uncovered root pair s2..s3
            PutDrawIndex2(root_sub);
            const u64 root_base = reinterpret_cast<u64>(root_sub.data());
            BbGnmReady::NoteLibSetReg(root_base + vs_r * sizeof(u32));
            const u64 prev_prov = BbGnmReady::GetSummary().cp_draws_rejected_prov;
            BbGnmReady::ObserveSubmission(root_sub.data(), root_sub.size(), root_base, 105);
            Check(BbGnmReady::GetSummary().cp_draws_rejected_prov > prev_prov,
                  "uncovered root_ptr_mask pair bypassed provenance check");
        }

        // 2d) The decision ring is a separate oracle: a refused draw publishes its class, and the
        // admission slot must stay absent (audit I4), even though both indices name the draw.
        {
            const u64 prev_prov = BbGnmReady::GetSummary().cp_draws_rejected_prov;
            BbGnmReady::SetAdmitRecordForTest(1);
            BbGnmReady::ObserveSubmission(words.data(), words.size(), bad_base, 107);
            Check(BbGnmReady::GetSummary().cp_draws_rejected_prov > prev_prov,
                  "re-observed prov draw was not rejected");
            const u64 bad_addr = bad_base + bad_draw_at * sizeof(u32);
            BbGnmReady::DrawDecisionInfo info{};
            Check(BbGnmReady::PublishedDrawDecision(bad_addr, 107, info) &&
                      info.reason == BbGnmReady::DrawDecisionReason::Prov,
                  "refused draw published no decision class");
            Check(!BbGnmReady::HasPublishedDraw(bad_addr, 107) &&
                      !BbGnmReady::BeginDraw(bad_addr, 107),
                  "a refused draw left an admission slot behind");
            BbGnmReady::SetAdmitRecordForTest(-1);
            BbGnmReady::DrawDecisionInfo off{};
            Check(!BbGnmReady::PublishedDrawDecision(bad_addr, 107, off),
                  "decision ring published while the flag is off");
        }

        // 3) ChunkEpoch bump invalidates SRT snapshot admission.
        BbMem::ChunkEpoch::Bump(srt_ptr, sizeof(u32));
        Check(!BbGnmReady::BeginDraw(ok_draw_addr, 102),
              "admitted draw survived ChunkEpoch bump");

        // 3b) Op::ClearState + covered PutShader succeeds, then BumpInvalidationEpochForUnitTest
        // invalidates both BeginDraw and V2Ready::RecordAllowed.
        {
            const u64 old_epoch = Vulkan::V2Ready::InvalidationEpoch();
            std::vector<u32> epoch_sub;
            PutPacket(epoch_sub, 0x12, &clear_body, 1);
            const size_t vs_e = epoch_sub.size();
            PutShader(epoch_sub, 0x48, kVsBase, vs_ud);
            const size_t ps_e = epoch_sub.size();
            PutShader(epoch_sub, 0x08, kPsBase, ready_ps_ud);
            const size_t e_draw_at = epoch_sub.size();
            PutDrawIndex2(epoch_sub);
            const u64 e_base = reinterpret_cast<u64>(epoch_sub.data());
            BbGnmReady::NoteLibSetReg(e_base + vs_e * sizeof(u32));
            BbGnmReady::NoteLibSetReg(e_base + ps_e * sizeof(u32));
            BbGnmReady::SetAdmitRecordForTest(1);
            BbGnmReady::ObserveSubmission(epoch_sub.data(), epoch_sub.size(), e_base, 106);
            // Headless unit test has no GPU FlushDirtyTables to clear dirty_image_buckets, so
            // PreRegisterImageSlot advances dirty_max_seq; commit it before BeginDraw checks seq.
            Vulkan::V2Ready::CommitPublishedSeq(max_seq + 10u);
            const u64 e_draw_addr = e_base + e_draw_at * sizeof(u32);
            BbGnmReady::DrawDecisionInfo admitted{};
            Check(BbGnmReady::PublishedDrawDecision(e_draw_addr, 106, admitted) &&
                      admitted.reason == BbGnmReady::DrawDecisionReason::Admitted &&
                      admitted.admitted_count >= 1,
                  "admitted draw published no Admitted decision");
            BbGnmReady::SetAdmitRecordForTest(-1);
            Check(Vulkan::V2Ready::RecordAllowed(old_epoch, max_seq),
                  "RecordAllowed rejected valid epoch before bump");
            Check(BbGnmReady::BeginDraw(e_draw_addr, 106),
                  "ClearState + covered PutShader draw failed before epoch bump");
            BbGnmReady::EndDraw();

            Vulkan::V2Ready::BumpInvalidationEpochForUnitTest();
            Check(!Vulkan::V2Ready::RecordAllowed(old_epoch, max_seq),
                  "RecordAllowed accepted stale invalidation_epoch");
            Check(!BbGnmReady::BeginDraw(e_draw_addr, 106),
                  "BeginDraw accepted stale invalidation_epoch after BumpInvalidationEpoch");
        }

        // 3c) StageRootsBacked / NotePageTableUnmapped checks.
        {
            Vulkan::V2Ready::SetBackingCheckForUnitTest(
                +[](VAddr, u64) -> bool { return false; });
            Check(!Vulkan::V2Ready::StageRootsBacked(ps_pub.root_ptr_mask, ready_ps_ud,
                                                     ps_pub.root_read_bytes),
                  "StageRootsBacked accepted unbacked root pointer");
            std::vector<u32> unbacked_sub;
            PutPacket(unbacked_sub, 0x12, &clear_body, 1);
            const size_t vs_b = unbacked_sub.size();
            PutShader(unbacked_sub, 0x48, kVsBase, vs_ud);
            const size_t ps_b = unbacked_sub.size();
            PutShader(unbacked_sub, 0x08, kPsBase, ready_ps_ud);
            const size_t b_draw_at = unbacked_sub.size();
            PutDrawIndex2(unbacked_sub);
            const u64 b_base = reinterpret_cast<u64>(unbacked_sub.data());
            BbGnmReady::NoteLibSetReg(b_base + vs_b * sizeof(u32));
            BbGnmReady::NoteLibSetReg(b_base + ps_b * sizeof(u32));
            const u64 prev_resolve = BbGnmReady::GetSummary().cp_draws_rejected_resolve;
            BbGnmReady::ObserveSubmission(unbacked_sub.data(), unbacked_sub.size(), b_base, 107);
            Check(BbGnmReady::GetSummary().cp_draws_rejected_resolve > prev_resolve,
                  "unbacked root pointer was not rejected in HandleDrawPacket");
            Check(!BbGnmReady::BeginDraw(b_base + b_draw_at * sizeof(u32), 107),
                  "unbacked draw admitted in BeginDraw");

            Vulkan::V2Ready::SetBackingCheckForUnitTest(nullptr);
            Check(Vulkan::V2Ready::StageRootsBacked(ps_pub.root_ptr_mask, ready_ps_ud,
                                                    ps_pub.root_read_bytes),
                  "StageRootsBacked did not recover after clearing unit-test backing hook");

            const u64 unmap_epoch = Vulkan::V2Ready::InvalidationEpoch();
            Vulkan::V2Ready::NotePageTableUnmapped();
            Check(Vulkan::V2Ready::InvalidationEpoch() != unmap_epoch &&
                      !Vulkan::V2Ready::RecordAllowed(unmap_epoch, 0),
                  "NotePageTableUnmapped did not invalidate previous invalidation_epoch");
        }

        // 3d) BB_V2_READY_SCAN_ASYNC: the scan runs on the queue's worker and the consumer waits
        // for the submission's number before it looks the slot up.
        {
            BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Async);
            std::vector<u32> async_sub;
            PutPacket(async_sub, 0x12, &clear_body, 1);
            const size_t vs_a = async_sub.size();
            PutShader(async_sub, 0x48, kVsBase, vs_ud);
            const size_t ps_a = async_sub.size();
            PutShader(async_sub, 0x08, kPsBase, ready_ps_ud);
            const size_t draw_a = async_sub.size();
            PutDrawIndex2(async_sub);
            const u64 async_base = reinterpret_cast<u64>(async_sub.data());
            BbGnmReady::NoteLibSetReg(async_base + vs_a * sizeof(u32));
            BbGnmReady::NoteLibSetReg(async_base + ps_a * sizeof(u32));
            BbGnmReady::ObserveSubmission(async_sub.data(), async_sub.size(), async_base, 108);
            Check(BbGnmReadyQueue::WaitForStamp(108), "async scan: submission was not queued");
            const auto async_sum = BbGnmReady::GetSummary();
            Check(async_sum.scan_jobs >= 1, "async scan: the worker ran no job");
            // Headless PreRegister stays dirty; the real gate commits on the GPU side. Commit the
            // scan's sequence before the draw-time check, as the other cases do.
            Vulkan::V2Ready::CommitPublishedSeq(max_seq + 1000000u);
            const u64 async_draw_addr = async_base + draw_a * sizeof(u32);
            Check(BbGnmReady::BeginDraw(async_draw_addr, 108),
                  "async scan: admitted draw not found after the scan");
            BbGnmReady::EndDraw();
            BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
        }

        // 3e) The TRAP_TABLES fallback scans the submission synchronously while the env still
        // says Async. The draw must not wait for a queue stamp that was never queued: the gate
        // follows the mode the submission actually took.
        {
            const u64 jobs_before = BbGnmReady::GetSummary().scan_jobs;
            BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
            std::vector<u32> fallback_sub;
            PutPacket(fallback_sub, 0x12, &clear_body, 1);
            const size_t vs_f = fallback_sub.size();
            PutShader(fallback_sub, 0x48, kVsBase, vs_ud);
            const size_t ps_f = fallback_sub.size();
            PutShader(fallback_sub, 0x08, kPsBase, ready_ps_ud);
            const size_t draw_f = fallback_sub.size();
            PutDrawIndex2(fallback_sub);
            const u64 fallback_base = reinterpret_cast<u64>(fallback_sub.data());
            BbGnmReady::NoteLibSetReg(fallback_base + vs_f * sizeof(u32));
            BbGnmReady::NoteLibSetReg(fallback_base + ps_f * sizeof(u32));
            BbGnmReady::ObserveSubmission(fallback_sub.data(), fallback_sub.size(), fallback_base,
                                          109);
            Check(BbGnmReady::GetSummary().scan_jobs == jobs_before,
                  "fallback scan queued a job");
            // The stamp itself was never queued: this is what a wait would hang on (here it
            // returns false at once, which the old gate turned into a rejected draw).
            Check(!BbGnmReadyQueue::WaitForStamp(109), "fallback scan queued the stamp");
            // The env's mode, not the submission's: this is what the gate must not trust.
            BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Async);
            Vulkan::V2Ready::CommitPublishedSeq(max_seq + 2000000u);
            Check(BbGnmReady::BeginDraw(fallback_base + draw_f * sizeof(u32), 109),
                  "fallback scan: the draw waited for a stamp that was never queued");
            BbGnmReady::EndDraw();
            BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
        }

        // 3f) BB_V2_READY_SCAN_OFF_CAPTURED: the submission scan does not run; the fold's record
        // verdict publishes the very slot BeginDraw reads, before the draw's pass record.
        {
            BbGnmReady::SetScanOffCapturedForTest(1);
            const auto before_off = BbGnmReady::GetSummary();
            std::vector<u32> off_sub;
            PutPacket(off_sub, 0x12, &clear_body, 1);
            const size_t vs_o = off_sub.size();
            PutShader(off_sub, 0x48, kVsBase, vs_ud);
            const size_t ps_o = off_sub.size();
            PutShader(off_sub, 0x08, kPsBase, ready_ps_ud);
            const size_t draw_o = off_sub.size();
            PutDrawIndex2(off_sub);
            const u64 off_base = reinterpret_cast<u64>(off_sub.data());
            BbGnmReady::NoteLibSetReg(off_base + vs_o * sizeof(u32));
            BbGnmReady::NoteLibSetReg(off_base + ps_o * sizeof(u32));
            BbGnmReady::ObserveSubmission(off_sub.data(), off_sub.size(), off_base, 110);
            const u64 off_draw_addr = off_base + draw_o * sizeof(u32);
            const auto after_off = BbGnmReady::GetSummary();
            Check(after_off.scan_skipped > before_off.scan_skipped,
                  "scan off: the submission was not counted as skipped");
            Check(after_off.scan_jobs == before_off.scan_jobs, "scan off: the scan still queued a job");
            Check(!BbGnmReady::HasPublishedDraw(off_draw_addr, 110),
                  "scan off: ObserveSubmission published an admission slot");
            Check(!BbGnmReady::BeginDraw(off_draw_addr, 110),
                  "scan off: a draw with no record verdict was admitted");

            // The fold's verdict: the same words the scan read, as the record has them (valid and
            // lib bits complete for both stages), published for that draw.
            BbResources::RecordedDrawState recorded;
            recorded.vs_pgm = kVsBase;
            recorded.ps_pgm = kPsBase;
            recorded.vs_ud = vs_ud;
            recorded.ps_ud = ready_ps_ud;
            recorded.vs_valid = 0xFFFFu;
            recorded.ps_valid = 0xFFFFu;
            recorded.vs_lib = 0xFFFFu;
            recorded.ps_lib = 0xFFFFu;
            Check(BbGnmReady::PublishRecordedAdmission(recorded, off_draw_addr, 110),
                  "record admission refused a draw the scan admits");
            Check(BbGnmReady::HasPublishedDraw(off_draw_addr, 110),
                  "record admission published no slot");
            // Headless PreRegister stays dirty: commit the sequence the slot requires, as the
            // other admission cases do.
            Vulkan::V2Ready::CommitPublishedSeq(max_seq + 3000000u);
            Check(BbGnmReady::BeginDraw(off_draw_addr, 110),
                  "record admission: BeginDraw did not find the published slot");
            Check(BbGnmReady::IsStageAdmitted(static_cast<u32>(Shader::SwStage::Fragment),
                                              kReadyPsHash, kReadyPsState),
                  "record admission: the slot names no admitted fragment stage");
            BbGnmReady::EndDraw();

            // A draw the record refuses publishes no slot and adds no admitted stage.
            BbResources::RecordedDrawState refused = recorded;
            refused.ps_lib = 0;
            refused.vs_lib = 0;
            const u64 refused_addr = off_draw_addr + 4;
            Check(!BbGnmReady::PublishRecordedAdmission(refused, refused_addr, 110),
                  "record admission admitted a draw without libGnm provenance");
            Check(!BbGnmReady::BeginDraw(refused_addr, 110),
                  "record admission left a slot for a refused draw");
            Check(BbGnmReady::GetSummary().record_draws_admitted >= 1 &&
                      BbGnmReady::GetSummary().record_refused_prov >= 1,
                  "record admission counters missed the admit/refuse pair");
            BbGnmReady::SetScanOffCapturedForTest(-1);
        }

        // 4) Turning Ready off disables admission.
        BbGnmReady::SetWantedForTest(0);
        BbGnmReady::ResetForTest();
        Check(!BbGnmReady::BeginDraw(ok_draw_addr, 102), "=0 admitted Ready draw");

        bb_test_trap_covered = prev_trap;
        bb_test_memory_is_mapped = prev_mapped;
        bb_test_memory_read_backing = prev_read;
        Vulkan::V2Ready::Shutdown();
        munmap(srt_mem, 4096);
    }


    // ---- Stage 4 Part 2 (P2-1): Zero-CP fast-forward mirror conservation (Off + Async) --------
    {
        BbGameAsync::ResetForTest();
        BbGameAsync::SetModeForTest(BbGameAsync::Mode::On);
        BbGnmReady::ResetForTest();
        BbGnmReady::SetWantedForTest(1);
        BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);

        auto peek_ready_lib = +[](void* /*ctx*/, u64 guest_va) noexcept -> bool {
            return BbGnmReady::IsLibSetReg(guest_va);
        };

        std::vector<u32> sub1;
        sub1.push_back(0xC0001200u); // CLEAR_STATE (1 body word)
        sub1.push_back(0u);
        const u32 sp_start = static_cast<u32>(sub1.size());
        // SET_SH_REG writing PS block `0x08..0x0D` (header + PS UD[0..1])
        const u32 ps_pkt_off = static_cast<u32>(sub1.size());
        sub1.push_back(0xC0057600u);
        sub1.push_back(0x0008u);
        sub1.push_back(kPsBase >> 8);
        sub1.push_back(0u);
        sub1.push_back(0x000C0000u);
        sub1.push_back(0x00000004u); // num_user_regs = 2
        sub1.push_back(0xABCD0001u); // PS UD[0]
        sub1.push_back(0xABCD0002u); // PS UD[1]
        // SET_CONTEXT_REG writing VGT_INSTANCE_STEP_RATE_0/1 (`0x02A8..0x02A9`)
        sub1.push_back(0xC0026900u);
        sub1.push_back(0x02A8u);
        sub1.push_back(3u);
        sub1.push_back(7u);
        // DRAW_INDEX_AUTO inside span
        sub1.push_back(0xC0012D00u);
        sub1.push_back(3u);
        sub1.push_back(0x2u);
        const u32 sp_dwords = static_cast<u32>(sub1.size()) - sp_start;

        const u64 sub1_va = reinterpret_cast<u64>(sub1.data());
        const u64 ps_ticket_va = sub1_va + u64(ps_pkt_off) * 4u;
        const u64 end_ticket_va = sub1_va + u64(sub1.size()) * 4u;
        BbGnmReady::NoteLibSetReg(ps_ticket_va);
        BbGnmReady::NoteLibSetReg(end_ticket_va);

        std::vector<BbCp::ZeroCp::ZeroCpSpanSlice> spans = {
            {.dcb_off = sp_start, .dwords = sp_dwords, .draws = 1u, .flags = 0u},
        };
        BbCp::ZeroCp::ZeroCpCeState ce{};
        BbCp::ZeroCp::AssembleOptions opts{};
        opts.max_guest_va_bits = 48;
        opts.min_mapped_guest_va = 0x1000ull;
        opts.peek_lib_set_reg = peek_ready_lib;

        BbCp::ZeroCp::AssembledSubmissionPlan plan1{};
        BbCp::ZeroCp::AssembleSubmissionPlan(sub1_va, sub1, {}, spans, {}, ce, opts, plan1);
        Check(plan1.Covered() && plan1.mirror_summary.valid,
              "P2-1: covered plan produced invalid mirror_summary");
        // Non-destructive before commit:
        Check(BbGnmReady::IsLibSetReg(ps_ticket_va) && BbGnmReady::IsLibSetReg(end_ticket_va),
              "P2-1: AssembleSubmissionPlan mutated g_lib_regs before commit");

        BbGameAsync::FastForwardFromZeroCp(plan1.mirror_summary);
        BbGnmReady::FastForwardFromZeroCp(plan1.mirror_summary, plan1.lib_set_reg_tickets, 200u);

        // Tickets must be evicted on commit so reused DCB ring addresses never see stale provenance!
        Check(!BbGnmReady::IsLibSetReg(ps_ticket_va) && !BbGnmReady::IsLibSetReg(end_ticket_va),
              "P2-1: FastForwardFromZeroCp left stale g_lib_regs tickets");

        u32 async_ud0 = 0, step0 = 0, step1 = 0;
        Check(BbGameAsync::GetSubmissionMirrorShForTest(0x0Cu, async_ud0) &&
                  async_ud0 == 0xABCD0001u,
              "P2-1: BbGameAsync mirror missed fast-forwarded PS UD[0]");
        Check(BbGameAsync::GetSubmissionMirrorStepRateForTest(0u, step0) && step0 == 3u &&
                  BbGameAsync::GetSubmissionMirrorStepRateForTest(1u, step1) && step1 == 7u,
              "P2-1: BbGameAsync mirror missed fast-forwarded step rates");

        u32 rdy_ud0 = 0, stage_en = 0;
        u16 ps_lib = 0, vs_lib = 0;
        bool stage_en_known = false, rollover = false;
        Check(BbGnmReady::GetMirrorStateForTest(0x0Cu, rdy_ud0, ps_lib, vs_lib, stage_en,
                                                stage_en_known, rollover) &&
                  rdy_ud0 == 0xABCD0001u && ps_lib == 0xFFFFu && rollover,
              "P2-1: BbGnmReady sync mirror missed fast-forwarded state or rollover");

        // Mode::Async queue serialization: stamp 201 inherits `rollover` from stamp 200 on worker!
        BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Async);
        std::vector<u32> sub2;
        sub2.push_back(0xC0001000u); // 2-dword NOP inside rollover window
        sub2.push_back(0u);
        sub2.push_back(0xC0017600u); // SET_SH_REG VS UD[0] (`0x4C`) with NO ticket of its own
        sub2.push_back(0x004Cu);
        sub2.push_back(0x55551111u);
        BbCp::ZeroCp::AssembledSubmissionPlan plan2{};
        BbCp::ZeroCp::AssembleSubmissionPlan(reinterpret_cast<u64>(sub2.data()), sub2, {}, {}, {},
                                             ce, opts, plan2);
        Check(plan2.Covered() && plan2.mirror_summary.valid, "P2-1: plan2 uncovered");
        BbGnmReady::FastForwardFromZeroCp(plan2.mirror_summary, plan2.lib_set_reg_tickets, 201u);
        Check(BbGnmReadyQueue::WaitForStamp(201u), "P2-1: Mode::Async WaitForStamp(201) failed");

        u32 rdy_vs_ud0 = 0;
        Check(BbGnmReady::GetMirrorStateForTest(0x4Cu, rdy_vs_ud0, ps_lib, vs_lib, stage_en,
                                                stage_en_known, rollover) &&
                  rdy_vs_ud0 == 0x55551111u && (vs_lib & 1u) != 0u && !rollover,
              "P2-1: Mode::Async worker failed to transfer rollover provenance");

        BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
        BbGnmReady::SetWantedForTest(0);
        BbGnmReady::ResetForTest();
        BbGameAsync::SetModeForTest(BbGameAsync::Mode::Off);
        BbGameAsync::ResetForTest();
    }

    std::printf("game-async-test: passed\n");
    return 0;
}
