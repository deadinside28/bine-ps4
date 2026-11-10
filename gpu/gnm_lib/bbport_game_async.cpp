// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_game_async.h"

#include "shader/info.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/ir/passes/srt.h"
#include "gcn/regs_shader.h"
#include "gcn/sharps.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace BbGameAsync {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---- Gnm::CommandBuffer and the SH register block -------------------------------------------
// Gnm::CommandBuffer across SDK 1.75..4.50: +0x00 beginptr, +0x08 endptr, +0x10 cmdptr.
constexpr u64 kDcbBegin = 0x00;
constexpr u64 kDcbEnd = 0x08;
constexpr u64 kDcbCmd = 0x10;

// The SH bank is 0x200 dwords; a stage's SPI_SHADER_PGM_LO_xS..PGM_RSRC2_xS is 4 dwords and
// the user data registers the shader uses follow at +4 (the game writes only those, not all 16).
// ShaderProgram: address (2), settings/rsrc1/rsrc2 (2), user data (16).
constexpr u32 kShWords = 0x200;
constexpr u32 kPsBlock = 0x08;
constexpr u32 kVsBlock = 0x48;
constexpr u32 kStageHeaderWords = 4;
constexpr u32 kUserDataDwords = 16;
constexpr u32 kMaxVsharps = 32;

// VGT_INSTANCE_STEP_RATE_0/1 in the context bank (gcn/regs.cpp checks the word indices).
constexpr u32 kStepRate0 = 0x2A8;
constexpr u32 kStepRate1 = 0x2A9;

// PM4 (cp/cp_pm4.h): type 3 headers; only the register writes matter here.
constexpr u32 kPm4Type2 = 2;
constexpr u32 kPm4Type3 = 3;
constexpr u32 kOpNop = 0x10;
constexpr u32 kOpClearState = 0x12;
constexpr u32 kOpIndirectBuffer = 0x3F;
constexpr u32 kOpLoadShReg = 0x5F;
constexpr u32 kOpLoadContextReg = 0x61;
constexpr u32 kOpSetContextReg = 0x69;
constexpr u32 kOpSetContextRegIndirect = 0x73;
constexpr u32 kOpSetShReg = 0x76;
constexpr u32 kOpSetShRegOffset = 0x77;

constexpr u64 kMaxScanBytes = 256 * 1024;
// Guest pointers keep their full 48-bit width (Shader::Info::ReadUdReg masks 0xFFFFFFFFFFFF).
constexpr u64 kAddressMask = 0xFFFFFFFFFFFFull;

// ---- Published program metadata --------------------------------------------------------------
struct StageMeta {
    u64 pgm_base = 0;
    u64 pgm_hash = 0;
    Shader::PFN_SrtWalker walker = nullptr;
    u32 flat_words = 0;
    Shader::HwStage hw_stage = Shader::HwStage::Vertex;
    /// The user data SGPR pair holding the fetch shader's code address, or -1.
    s32 fetch_sgpr = -1;
};

/// The fetch shader's attribute list (which V# table each vertex stream reads) for one
/// (vertex program, fetch shader address) pair: the same vertex program can be used with a
/// static and an instanced fetch shader.
struct FetchMeta {
    u64 pgm_base = 0;
    u64 fetch_addr = 0;
    u32 count = 0;
    Shader::Gcn::VertexAttribute attributes[kMaxVsharps]{};
};

constexpr u32 kMetaSlots = 4096;
std::atomic<const StageMeta*> g_metas[kMetaSlots];
std::atomic<const FetchMeta*> g_fetches[kMetaSlots];
std::mutex g_meta_mutex;
std::vector<std::unique_ptr<StageMeta>> g_meta_storage;
std::vector<std::unique_ptr<FetchMeta>> g_fetch_storage;

u64 MetaHash(u64 pgm_base, u32 hw_stage) {
    u64 v = (pgm_base >> 8) ^ (u64(hw_stage) * 0x9E3779B97F4A7C15ull);
    v ^= v >> 33;
    v *= 0xFF51AFD7ED558CCDull;
    v ^= v >> 33;
    return v;
}

const StageMeta* FindMeta(u64 pgm_base, Shader::HwStage hw_stage) {
    const u64 hash = MetaHash(pgm_base, u32(hw_stage));
    for (u32 probe = 0; probe < 8; ++probe) {
        const StageMeta* const meta =
            g_metas[(hash + probe) & (kMetaSlots - 1)].load(std::memory_order_acquire);
        if (meta == nullptr) {
            return nullptr;
        }
        if (meta->pgm_base == pgm_base && meta->hw_stage == hw_stage) {
            return meta;
        }
    }
    return nullptr;
}

u64 FetchHash(u64 pgm_base, u64 fetch_addr) {
    u64 v = ((pgm_base >> 8) ^ fetch_addr) * 0x9E3779B97F4A7C15ull;
    v ^= v >> 33;
    v *= 0xFF51AFD7ED558CCDull;
    v ^= v >> 33;
    return v;
}

const FetchMeta* FindFetch(u64 pgm_base, u64 fetch_addr) {
    if (fetch_addr == 0) {
        return nullptr;
    }
    const u64 hash = FetchHash(pgm_base, fetch_addr);
    for (u32 probe = 0; probe < 8; ++probe) {
        const FetchMeta* const meta =
            g_fetches[(hash + probe) & (kMetaSlots - 1)].load(std::memory_order_acquire);
        if (meta == nullptr) {
            return nullptr;
        }
        if (meta->pgm_base == pgm_base && meta->fetch_addr == fetch_addr) {
            return meta;
        }
    }
    return nullptr;
}

// ---- The published slot ring ----------------------------------------------------------------
constexpr u32 kSlots = 8192;
constexpr u32 kMaxFlatWords = 512;
constexpr u32 kIndexSlots = 1u << 16;

struct Slot {
    // Seqlock: odd while a game thread writes the slot, even when published (the published
    // value is the generation, so a wrapped slot is never mistaken for an older one).
    std::atomic<u64> seq{0};
    u64 cmdptr = 0;
    u64 vs_base = 0;
    u64 ps_base = 0;
    u64 vs_walker = 0;
    u64 ps_walker = 0;
    u32 vs_words = 0;
    u32 ps_words = 0;
    u8 vs_ud_count = 0;
    u8 ps_ud_count = 0;
    u8 vs_ready = 0;
    u8 ps_ready = 0;
    u8 vsharps_ready = 0;
    u32 vsharp_count = 0;
    u32 vs_ud[kUserDataDwords]{};
    u32 ps_ud[kUserDataDwords]{};
    u32 vs_flat[kMaxFlatWords]{};
    u32 ps_flat[kMaxFlatWords]{};
    Gcn::Buffer vsharps[kMaxVsharps]{};
};
static_assert(sizeof(Slot) < 5 * 1024, "a slot must stay small enough for the ring");

Slot g_slots[kSlots];
// Direct-mapped index: the producer replaces the bucket; a collision only costs a miss.
std::atomic<u32> g_index[kIndexSlots];
std::atomic<u32> g_next_slot{0};
std::atomic<u64> g_next_seq{0};

u32 IndexHash(u64 addr) {
    u64 v = addr * 0x9E3779B97F4A7C15ull;
    v ^= v >> 32;
    return u32(v) & (kIndexSlots - 1);
}

// ---- Statistics ------------------------------------------------------------------------------
std::atomic<u64> g_prepared{0}, g_prep_skipped{0}, g_prep_faults{0}, g_imported{0}, g_lookups{0},
    g_hits{0}, g_ud_mismatch{0}, g_program_mismatch{0}, g_seq_race{0}, g_verified{0},
    g_verify_mismatch{0}, g_index_misses{0}, g_vsharp_hits{0}, g_vsharp_mismatch{0};

// ---- The game thread's DCB state -------------------------------------------------------------
struct DcbEntry {
    u64 dcb = 0;
    u64 begin = 0;
    u64 scan = 0;
    u32 sh[kShWords]{};
    u64 sh_valid[8]{}; ///< bit per SH dword written since the reset
    u32 step_rate_0 = 1;
    u32 step_rate_1 = 1;
    u8 step_valid = 0;
};

constexpr u32 kCachedDcbs = 8;

struct ThreadState {
    DcbEntry entries[kCachedDcbs];
    u32 evict = 0;
};

thread_local ThreadState* tls_state = nullptr;

ThreadState& State() {
    if (tls_state == nullptr) {
        tls_state = new ThreadState;
    }
    return *tls_state;
}

void SetValid(DcbEntry& e, u32 index) {
    if (index < kShWords) {
        e.sh_valid[index >> 6] |= 1ull << (index & 63);
    }
}

bool IsValid(const DcbEntry& e, u32 index) {
    return index < kShWords && (e.sh_valid[index >> 6] & (1ull << (index & 63))) != 0;
}

bool RangeValid(const DcbEntry& e, u32 first, u32 count) {
    for (u32 i = 0; i < count; ++i) {
        if (!IsValid(e, first + i)) {
            return false;
        }
    }
    return true;
}

void Invalidate(DcbEntry& e) {
    std::memset(e.sh_valid, 0, sizeof(e.sh_valid));
    e.step_valid = 0;
}

void ResetEntry(DcbEntry& e, u64 dcb, u64 begin) {
    e.dcb = dcb;
    e.begin = begin;
    e.scan = begin;
    Invalidate(e);
}

void ApplyPacket(DcbEntry& e, u32 header, const u32* body, u32 body_words) {
    const u32 opcode = (header >> 8) & 0xFF;
    switch (opcode) {
    case kOpClearState:
        Invalidate(e);
        break;
    case kOpSetShReg: {
        const u32 first = body[0] & 0xFFFF;
        const u32 count = body_words - 1;
        for (u32 i = 0; i < count; ++i) {
            const u32 index = first + i;
            if (index < kShWords) {
                e.sh[index] = body[1 + i];
                SetValid(e, index);
            }
        }
        break;
    }
    case kOpSetContextReg: {
        const u32 first = body[0] & 0xFFFF;
        const u32 count = body_words - 1;
        for (u32 i = 0; i < count; ++i) {
            const u32 index = first + i;
            if (index == kStepRate0) {
                e.step_rate_0 = body[1 + i];
                e.step_valid |= 1u;
            } else if (index == kStepRate1) {
                e.step_rate_1 = body[1 + i];
                e.step_valid |= 2u;
            }
        }
        break;
    }
    // These load a base address or a block the scan cannot follow: the mirror and the step
    // rates are no longer known until the game writes them again.
    case kOpSetShRegOffset:
    case kOpLoadShReg:
    case kOpLoadContextReg:
    case kOpSetContextRegIndirect:
    case kOpIndirectBuffer:
        Invalidate(e);
        break;
    default:
        break;
    }
}

/// Walks the type-3 packets in [e.scan, cmd) on the game thread, where the game just wrote them.
/// False: a packet did not decode, the mirror may be wrong from there on (the validity bits
/// keep the draws safe: only what the game wrote again is used).
bool Scan(DcbEntry& e, u64 cmd) {
    if (cmd < e.scan || cmd - e.scan > kMaxScanBytes) {
        Invalidate(e);
        return false;
    }
    u64 at = e.scan;
    while (at < cmd) {
        u32 header = 0;
        std::memcpy(&header, reinterpret_cast<const void*>(at), sizeof(header));
        const u32 type = header >> 30;
        if (type == kPm4Type2) {
            at += 4;
            continue;
        }
        if (type != kPm4Type3) {
            Invalidate(e);
            return false;
        }
        const u32 body_words = ((header >> 16) & 0x3FFF) + 1;
        const u64 total = 4ull * (1 + body_words);
        if (at + total > cmd) {
            Invalidate(e);
            return false;
        }
        ApplyPacket(e, header, reinterpret_cast<const u32*>(at + 4), body_words);
        at += total;
    }
    return at == cmd;
}

/// Runs guest-memory reads of the game thread under the runtime's fault recovery: a table the
/// game has already freed is a skipped preparation, never a crash.
template <typename F>
bool Guarded(F&& body) {
    sigjmp_buf recover;
    if (sigsetjmp(recover, 0) != 0) {
        runtime_fault_recover = nullptr;
        return false;
    }
    runtime_fault_recover = &recover;
    body();
    runtime_fault_recover = nullptr;
    return true;
}

bool RunWalker(const StageMeta& meta, const u32* user_data, u32* flat) {
    return Guarded([&] { meta.walker(user_data, flat); });
}

/// The V# of one vertex attribute, read the way Shader::Info::ReadUdReg and
/// VertexAttribute::GetSharp do (the table pointer is the user data SGPR pair at `sgpr_base`).
/// False: the pair is outside the registers the shader declared.
bool ReadVsharp(const u32* ud, u32 ud_count, const Shader::Gcn::VertexAttribute& attribute,
                Gcn::Buffer& out) {
    out = {};
    const u32 sgpr = attribute.sgpr_base;
    if (sgpr >= ud_count || ud_count - sgpr < 2) {
        return false;
    }
    const u64 table_bits = u64(ud[sgpr]) | (u64(ud[sgpr + 1]) << 32);
    const u32* const table = reinterpret_cast<const u32*>(table_bits & kAddressMask);
    if (table == nullptr) {
        return true; // a null table supplies an empty descriptor, as ReadUdReg does
    }
    std::memcpy(&out, table + attribute.dword_offset, sizeof(out));
    out.base_address += attribute.inst_offset;
    if (attribute.data_format) {
        out.data_format = attribute.data_format;
        out.num_format = attribute.num_format;
    }
    return true;
}

bool ComputeVsharps(const FetchMeta& meta, const u32* ud, u32 ud_count, Gcn::Buffer* out) {
    bool complete = true;
    const bool survived = Guarded([&] {
        for (u32 i = 0; i < meta.count; ++i) {
            if (!ReadVsharp(ud, ud_count, meta.attributes[i], out[i])) {
                complete = false; // a table outside the declared registers: leave it live
                return;
            }
        }
    });
    return survived && complete;
}

void Forget(u64 cmd);

void Publish(const DcbEntry& e, u64 cmd) {
    using Shader::HwStage;
    Gcn::ShaderProgram vs{};
    Gcn::ShaderProgram ps{};
    u64 vs_base = 0;
    u64 ps_base = 0;
    u32 vs_ud_count = 0;
    u32 ps_ud_count = 0;
    bool vs_header = false;
    bool ps_header = false;
    if (RangeValid(e, kVsBlock, kStageHeaderWords)) {
        std::memcpy(&vs, &e.sh[kVsBlock], kStageHeaderWords * sizeof(u32));
        vs_base = reinterpret_cast<u64>(vs.Address<const u32*>());
        vs_ud_count = std::min<u32>(vs.settings.num_user_regs, kUserDataDwords);
        vs_header = vs_base != 0 && (vs_base & 3) == 0 &&
                    RangeValid(e, kVsBlock + kStageHeaderWords, vs_ud_count);
    }
    if (RangeValid(e, kPsBlock, kStageHeaderWords)) {
        std::memcpy(&ps, &e.sh[kPsBlock], kStageHeaderWords * sizeof(u32));
        ps_base = reinterpret_cast<u64>(ps.Address<const u32*>());
        ps_ud_count = std::min<u32>(ps.settings.num_user_regs, kUserDataDwords);
        ps_header = ps_base != 0 && (ps_base & 3) == 0 &&
                    RangeValid(e, kPsBlock + kStageHeaderWords, ps_ud_count);
    }
    if (!vs_header && !ps_header) {
        g_prep_skipped.fetch_add(1, std::memory_order_relaxed);
        Forget(cmd);
        return;
    }

    const StageMeta* const vs_meta = vs_header ? FindMeta(vs_base, HwStage::Vertex) : nullptr;
    const StageMeta* const ps_meta = ps_header ? FindMeta(ps_base, HwStage::Fragment) : nullptr;
    const bool vs_flat_ready = vs_meta != nullptr && vs_meta->walker != nullptr &&
                               vs_meta->flat_words != 0 && vs_meta->flat_words <= kMaxFlatWords;
    const bool ps_flat_ready = ps_meta != nullptr && ps_meta->walker != nullptr &&
                               ps_meta->flat_words != 0 && ps_meta->flat_words <= kMaxFlatWords;

    // The V#s are independent of the SRT walker: a vertex program whose tables need no walk
    // still has its vertex streams read from guest tables Stage A would have to chase.
    const FetchMeta* fetch_meta = nullptr;
    if (vs_header && vs_meta != nullptr && vs_meta->fetch_sgpr >= 0) {
        const u32 sgpr = u32(vs_meta->fetch_sgpr);
        if (sgpr + 1 < vs_ud_count) {
            u64 fetch_addr = 0;
            std::memcpy(&fetch_addr, &e.sh[kVsBlock + kStageHeaderWords + sgpr], sizeof(u64));
            fetch_meta = FindFetch(vs_base, fetch_addr);
        }
    }
    const bool vsharps_ready =
        fetch_meta != nullptr && fetch_meta->count != 0 && fetch_meta->count <= kMaxVsharps;

    if (!vs_flat_ready && !ps_flat_ready && !vsharps_ready) {
        g_prep_skipped.fetch_add(1, std::memory_order_relaxed);
        Forget(cmd);
        return;
    }

    const u32 id = g_next_slot.fetch_add(1, std::memory_order_relaxed) & (kSlots - 1);
    Slot& slot = g_slots[id];
    const u64 seq = g_next_seq.fetch_add(2, std::memory_order_relaxed) + 1;
    slot.seq.store(seq, std::memory_order_relaxed);
    std::memset(slot.vs_ud, 0, sizeof(slot.vs_ud));
    std::memset(slot.ps_ud, 0, sizeof(slot.ps_ud));
    slot.cmdptr = cmd;
    slot.vs_base = vs_base;
    slot.ps_base = ps_base;
    slot.vs_walker = vs_flat_ready ? reinterpret_cast<u64>(vs_meta->walker) : 0;
    slot.ps_walker = ps_flat_ready ? reinterpret_cast<u64>(ps_meta->walker) : 0;
    slot.vs_words = vs_flat_ready ? vs_meta->flat_words : 0;
    slot.ps_words = ps_flat_ready ? ps_meta->flat_words : 0;
    slot.vs_ud_count = u8(vs_header ? vs_ud_count : 0);
    slot.ps_ud_count = u8(ps_header ? ps_ud_count : 0);
    slot.vs_ready = 0;
    slot.ps_ready = 0;
    slot.vsharps_ready = 0;
    slot.vsharp_count = vsharps_ready ? fetch_meta->count : 0;
    if (vs_header && vs_ud_count != 0) {
        std::memcpy(slot.vs_ud, &e.sh[kVsBlock + kStageHeaderWords], vs_ud_count * sizeof(u32));
    }
    if (ps_header && ps_ud_count != 0) {
        std::memcpy(slot.ps_ud, &e.sh[kPsBlock + kStageHeaderWords], ps_ud_count * sizeof(u32));
    }

    bool vs_ready = vs_flat_ready && RunWalker(*vs_meta, slot.vs_ud, slot.vs_flat);
    bool ps_ready = ps_flat_ready && RunWalker(*ps_meta, slot.ps_ud, slot.ps_flat);
    bool vsharps_ok =
        vsharps_ready && ComputeVsharps(*fetch_meta, slot.vs_ud, vs_ud_count, slot.vsharps);
    if (vs_flat_ready && !vs_ready) {
        g_prep_faults.fetch_add(1, std::memory_order_relaxed);
    }
    if (ps_flat_ready && !ps_ready) {
        g_prep_faults.fetch_add(1, std::memory_order_relaxed);
    }
    if (vsharps_ready && !vsharps_ok) {
        g_prep_faults.fetch_add(1, std::memory_order_relaxed);
    }
    if (!vs_ready && !ps_ready && !vsharps_ok) {
        Forget(cmd); // the odd sequence number keeps the half-written slot unpublished
        return;
    }
    slot.vs_ready = vs_ready ? 1 : 0;
    slot.ps_ready = ps_ready ? 1 : 0;
    slot.vsharps_ready = vsharps_ok ? 1 : 0;
    if (!vsharps_ok) {
        slot.vsharp_count = 0;
    }
    slot.seq.store(seq + 1, std::memory_order_release);
    // The index stores slot + 1: 0 means "empty" (a slot 0 that stored 0 would be invisible).
    g_index[IndexHash(cmd)].store(id + 1, std::memory_order_release);
    g_prepared.fetch_add(1, std::memory_order_relaxed);
}

/// The slot the index holds for `addr`, with the even sequence it was validated at. The caller
/// compares its later reads against `out_seq`: once the slot is rewritten the sequence changes,
/// so a half-written slot (odd) is never consumed.
const Slot* Lookup(u64 addr, u64* out_seq) {
    const u32 packed = g_index[IndexHash(addr)].load(std::memory_order_acquire);
    if (packed == 0) {
        return nullptr;
    }
    const Slot& slot = g_slots[packed - 1];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1) != 0 || slot.cmdptr != addr) {
        return nullptr;
    }
    if (slot.seq.load(std::memory_order_acquire) != seq) {
        return nullptr;
    }
    if (out_seq != nullptr) {
        *out_seq = seq;
    }
    return &slot;
}

/// A draw at `cmd` was not published this time: drop the index entry an earlier occurrence of the
/// same address left (its tables may have changed since). A collision only loses a hit.
void Forget(u64 cmd) {
    std::atomic<u32>& bucket = g_index[IndexHash(cmd)];
    const u32 packed = bucket.load(std::memory_order_acquire);
    if (packed == 0) {
        return;
    }
    const Slot& slot = g_slots[packed - 1];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1) == 0 && slot.cmdptr == cmd) {
        bucket.store(0, std::memory_order_release);
    }
}

// ---- The Stage A consumer --------------------------------------------------------------------
thread_local const Slot* tls_slot = nullptr;
thread_local u64 tls_seq = 0;

bool FlatProvider(const Shader::Info& info, std::vector<u32>& flat) {
    const Slot* const slot = tls_slot;
    if (slot == nullptr) {
        return false;
    }
    const u64 seq = slot->seq.load(std::memory_order_acquire);
    if (seq != tls_seq) {
        g_seq_race.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const u32* ud = nullptr;
    const u32* source = nullptr;
    u32 words = 0;
    u32 ud_count = 0;
    u64 walker = 0;
    // The stages are prepared independently: many draws walk a table for only one of them.
    if (slot->vs_ready != 0 && info.pgm_base == slot->vs_base) {
        ud = slot->vs_ud;
        source = slot->vs_flat;
        words = slot->vs_words;
        ud_count = slot->vs_ud_count;
        walker = slot->vs_walker;
    } else if (slot->ps_ready != 0 && info.pgm_base == slot->ps_base) {
        ud = slot->ps_ud;
        source = slot->ps_flat;
        words = slot->ps_words;
        ud_count = slot->ps_ud_count;
        walker = slot->ps_walker;
    } else {
        return false;
    }
    if (words == 0 || words > kMaxFlatWords ||
        info.user_data.size() < ud_count ||
        std::memcmp(info.user_data.data(), ud, sizeof(u32) * ud_count) != 0) {
        g_ud_mismatch.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (info.srt_info.walker_func != reinterpret_cast<Shader::PFN_SrtWalker>(walker) ||
        info.srt_info.flattened_bufsize_dw != words) {
        g_program_mismatch.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    flat.resize(words);
    std::memcpy(flat.data(), source, sizeof(u32) * words);
    if (slot->seq.load(std::memory_order_acquire) != seq) {
        g_seq_race.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (GetMode() == Mode::Verify) {
        std::vector<u32> live(words);
        const bool survived = Guarded([&] {
            info.srt_info.walker_func(info.user_data.data(), live.data());
        });
        if (!survived) {
            g_verify_mismatch.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        g_verified.fetch_add(1, std::memory_order_relaxed);
        if (std::memcmp(live.data(), flat.data(), sizeof(u32) * words) != 0) {
            const u64 count = g_verify_mismatch.fetch_add(1, std::memory_order_relaxed) + 1;
            if (count <= 16) {
                u32 first = 0;
                while (first < words && live[first] == flat[first]) {
                    ++first;
                }
                std::printf("Game async: resource tables changed after the game thread read them "
                            "(%u of %u words, first %u: %#x -> %#x, program %016llx)\n",
                            1u, words, first,
                            first < words ? flat[first] : 0, first < words ? live[first] : 0,
                            static_cast<unsigned long long>(info.pgm_hash));
            }
            return false; // the live walk in RefreshFlatBuf is the one the old path used
        }
    }
    return true;
}

Mode ParseMode() {
    const char* const value = bb_env("BB_GAME_ASYNC");
    if (value == nullptr || *value == '\0') {
        return Mode::Off;
    }
    if (std::strcmp(value, "verify") == 0) {
        return Mode::Verify;
    }
    if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0) {
        return Mode::Off;
    }
    return Mode::On;
}

std::atomic<int> g_mode_override{-1};

void MaybeReport() {
    static const long long seconds = bb_env_int("BB_GAME_ASYNC_REPORT", 0);
    if (seconds <= 0) {
        return;
    }
    static std::atomic<u32> calls{0};
    if ((calls.fetch_add(1, std::memory_order_relaxed) & 0x3FF) != 0) {
        return;
    }
    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - window < std::chrono::seconds(seconds)) {
        return;
    }
    window = now;
    Report();
}

} // namespace

Mode GetMode() {
    static const Mode mode = ParseMode();
    const int override = g_mode_override.load(std::memory_order_relaxed);
    return override >= 0 ? Mode(override) : mode;
}

bool Enabled() {
    return GetMode() != Mode::Off;
}

bool ProducerWanted() {
    return Enabled();
}

Summary GetSummary() {
    Summary s{};
    s.prepared = g_prepared.load(std::memory_order_relaxed);
    s.prep_skipped = g_prep_skipped.load(std::memory_order_relaxed);
    s.prep_faults = g_prep_faults.load(std::memory_order_relaxed);
    s.imported = g_imported.load(std::memory_order_relaxed);
    s.lookups = g_lookups.load(std::memory_order_relaxed);
    s.hits = g_hits.load(std::memory_order_relaxed);
    s.ud_mismatch = g_ud_mismatch.load(std::memory_order_relaxed);
    s.program_mismatch = g_program_mismatch.load(std::memory_order_relaxed);
    s.seq_race = g_seq_race.load(std::memory_order_relaxed);
    s.verified = g_verified.load(std::memory_order_relaxed);
    s.verify_mismatch = g_verify_mismatch.load(std::memory_order_relaxed);
    s.index_misses = g_index_misses.load(std::memory_order_relaxed);
    s.vsharp_hits = g_vsharp_hits.load(std::memory_order_relaxed);
    s.vsharp_mismatch = g_vsharp_mismatch.load(std::memory_order_relaxed);
    return s;
}

void Report() {
    const Summary s = GetSummary();
    const double hit_rate = s.lookups != 0 ? 100.0 * double(s.hits) / double(s.lookups) : 0.0;
    std::printf("Game async: %llu prepared, %llu skipped (%llu faults), %llu imported; stage A "
                "%llu of %llu draws hit (%.1f%%): user data %llu, program %llu, sequence %llu, "
                "index %llu; verified %llu, mismatches %llu; vsharps %llu, vsharp mismatches "
                "%llu\n",
                static_cast<unsigned long long>(s.prepared),
                static_cast<unsigned long long>(s.prep_skipped),
                static_cast<unsigned long long>(s.prep_faults),
                static_cast<unsigned long long>(s.imported),
                static_cast<unsigned long long>(s.hits),
                static_cast<unsigned long long>(s.lookups), hit_rate,
                static_cast<unsigned long long>(s.ud_mismatch),
                static_cast<unsigned long long>(s.program_mismatch),
                static_cast<unsigned long long>(s.seq_race),
                static_cast<unsigned long long>(s.index_misses),
                static_cast<unsigned long long>(s.verified),
                static_cast<unsigned long long>(s.verify_mismatch),
                static_cast<unsigned long long>(s.vsharp_hits),
                static_cast<unsigned long long>(s.vsharp_mismatch));
}

void PublishProgram(u64 pgm_base, const Shader::Info& info_template,
                    const std::optional<Shader::Gcn::FetchShaderData>& fetch) {
    if (!ProducerWanted() || pgm_base == 0) {
        return;
    }
    const Shader::PersistentSrtInfo& srt = info_template.srt_info;
    const bool walker_ok = srt.walker_func != nullptr && srt.flattened_bufsize_dw != 0 &&
                           srt.flattened_bufsize_dw <= kMaxFlatWords;
    // The fetch shader's code address lives in a user data SGPR pair of the vertex program:
    // the game thread reads the same pair from its mirrored registers and finds this list.
    u64 fetch_addr = 0;
    bool have_fetch = false;
    if (info_template.hw_stage == Shader::HwStage::Vertex && info_template.has_fetch_shader &&
        fetch && !fetch->attributes.empty() && fetch->attributes.size() <= kMaxVsharps) {
        const u32 sgpr = info_template.fetch_shader_sgpr_base;
        const auto ud = info_template.user_data;
        if (sgpr < ud.size() && ud.size() - sgpr >= 2) {
            std::memcpy(&fetch_addr, &ud[sgpr], sizeof(fetch_addr));
            have_fetch = fetch_addr != 0;
        }
    }
    std::scoped_lock lock{g_meta_mutex};
    const u64 hash = MetaHash(pgm_base, u32(info_template.hw_stage));
    bool stage_found = false;
    for (u32 probe = 0; probe < 8; ++probe) {
        const StageMeta* const existing =
            g_metas[(hash + probe) & (kMetaSlots - 1)].load(std::memory_order_relaxed);
        if (existing != nullptr && existing->pgm_base == pgm_base &&
            existing->hw_stage == info_template.hw_stage) {
            stage_found = true;
            break;
        }
    }
    if (!stage_found) {
        auto meta = std::make_unique<StageMeta>();
        meta->pgm_base = pgm_base;
        meta->pgm_hash = info_template.pgm_hash;
        meta->walker = walker_ok ? srt.walker_func : nullptr;
        meta->flat_words = walker_ok ? u32(srt.flattened_bufsize_dw) : 0;
        meta->hw_stage = info_template.hw_stage;
        meta->fetch_sgpr = have_fetch ? s32(info_template.fetch_shader_sgpr_base) : -1;
        const StageMeta* const pointer = meta.get();
        g_meta_storage.push_back(std::move(meta));
        for (u32 probe = 0; probe < 8; ++probe) {
            const u32 index = (hash + probe) & (kMetaSlots - 1);
            const StageMeta* expected = nullptr;
            if (g_metas[index].compare_exchange_strong(expected, pointer,
                                                       std::memory_order_release)) {
                break;
            }
            if (expected != nullptr && expected->pgm_base == pgm_base &&
                expected->hw_stage == info_template.hw_stage) {
                break;
            }
        }
    }
    if (!have_fetch) {
        return;
    }
    const u64 fetch_hash = FetchHash(pgm_base, fetch_addr);
    for (u32 probe = 0; probe < 8; ++probe) {
        const FetchMeta* const existing =
            g_fetches[(fetch_hash + probe) & (kMetaSlots - 1)].load(std::memory_order_relaxed);
        if (existing != nullptr && existing->pgm_base == pgm_base &&
            existing->fetch_addr == fetch_addr) {
            return;
        }
    }
    auto meta = std::make_unique<FetchMeta>();
    meta->pgm_base = pgm_base;
    meta->fetch_addr = fetch_addr;
    meta->count = u32(fetch->attributes.size());
    std::copy_n(fetch->attributes.begin(), meta->count, meta->attributes);
    const FetchMeta* const pointer = meta.get();
    g_fetch_storage.push_back(std::move(meta));
    for (u32 probe = 0; probe < 8; ++probe) {
        const u32 index = (fetch_hash + probe) & (kMetaSlots - 1);
        const FetchMeta* expected = nullptr;
        if (g_fetches[index].compare_exchange_strong(expected, pointer,
                                                     std::memory_order_release)) {
            return;
        }
        if (expected != nullptr && expected->pgm_base == pgm_base &&
            expected->fetch_addr == fetch_addr) {
            return;
        }
    }
}

void ObserveDraw(u64 dcb_ptr, u32 draw_op) {
    if (!ProducerWanted() || dcb_ptr == 0 || (dcb_ptr & 7) != 0) {
        return;
    }
    u64 begin = 0, end = 0, cmd = 0;
    std::memcpy(&begin, reinterpret_cast<const void*>(dcb_ptr + kDcbBegin), sizeof(begin));
    std::memcpy(&end, reinterpret_cast<const void*>(dcb_ptr + kDcbEnd), sizeof(end));
    std::memcpy(&cmd, reinterpret_cast<const void*>(dcb_ptr + kDcbCmd), sizeof(cmd));
    if (begin == 0 || cmd < begin || cmd > end || ((cmd - begin) & 3) != 0) {
        return;
    }
    ThreadState& state = State();
    DcbEntry* entry = nullptr;
    for (DcbEntry& candidate : state.entries) {
        if (candidate.dcb == dcb_ptr) {
            entry = &candidate;
            break;
        }
    }
    if (entry == nullptr) {
        entry = &state.entries[state.evict++ % kCachedDcbs];
        ResetEntry(*entry, dcb_ptr, begin);
    } else if (entry->begin != begin) {
        ResetEntry(*entry, dcb_ptr, begin);
    }
    (void)draw_op;
    (void)end;
    if (cmd < entry->scan) {
        // The game came back to an earlier point of the same buffer: the mirror is stale.
        ResetEntry(*entry, dcb_ptr, begin);
    }
    if (!Scan(*entry, cmd)) {
        g_prep_skipped.fetch_add(1, std::memory_order_relaxed);
        Forget(cmd);
    } else {
        Publish(*entry, cmd);
    }
    entry->scan = cmd;
}

void NoteImportedDraw() {
    if (ProducerWanted()) {
        g_imported.fetch_add(1, std::memory_order_relaxed);
    }
}

void BeginDraw(u64 guest_draw_addr) {
    if (!Enabled() || guest_draw_addr == 0) {
        return;
    }
    g_lookups.fetch_add(1, std::memory_order_relaxed);
    u64 seq = 0;
    const Slot* const slot = Lookup(guest_draw_addr, &seq);
    if (slot == nullptr) {
        g_index_misses.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    tls_slot = slot;
    tls_seq = seq; // even: Lookup validated it, and a rewrite bumps it to an odd one
    Shader::flat_buf_provider = &FlatProvider;
    g_hits.fetch_add(1, std::memory_order_relaxed);
    MaybeReport();
}

void EndDraw() {
    tls_slot = nullptr;
    tls_seq = 0;
    Shader::flat_buf_provider = nullptr;
}

void BeginSlot(u64 guest_draw_addr) {
    if (!Enabled() || guest_draw_addr == 0) {
        return;
    }
    u64 seq = 0;
    const Slot* const slot = Lookup(guest_draw_addr, &seq);
    if (slot == nullptr) {
        return;
    }
    tls_slot = slot;
    tls_seq = seq;
}

void EndSlot() {
    tls_slot = nullptr;
    tls_seq = 0;
}

bool TakeVsharps(const Shader::Info& vs, Gcn::Buffer* out, u32 expected_count) {
    const Slot* const slot = tls_slot;
    if (slot == nullptr || slot->vsharps_ready == 0 || expected_count == 0 ||
        expected_count > kMaxVsharps || slot->vsharp_count != expected_count ||
        vs.ProgramBase() != slot->vs_base) {
        return false;
    }
    const u64 seq = slot->seq.load(std::memory_order_acquire);
    if (seq != tls_seq) {
        g_seq_race.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const u32 ud_count = slot->vs_ud_count;
    const auto ud = vs.UserData();
    if (ud.size() < ud_count ||
        std::memcmp(ud.data(), slot->vs_ud, sizeof(u32) * ud_count) != 0) {
        g_ud_mismatch.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    std::memcpy(out, slot->vsharps, sizeof(Gcn::Buffer) * expected_count);
    if (slot->seq.load(std::memory_order_acquire) != seq) {
        g_seq_race.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_vsharp_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void NoteVsharpVerifyMismatch() {
    g_vsharp_mismatch.fetch_add(1, std::memory_order_relaxed);
}

void ResetForTest() {
    g_prepared.store(0);
    g_prep_skipped.store(0);
    g_prep_faults.store(0);
    g_imported.store(0);
    g_lookups.store(0);
    g_hits.store(0);
    g_ud_mismatch.store(0);
    g_program_mismatch.store(0);
    g_seq_race.store(0);
    g_verified.store(0);
    g_verify_mismatch.store(0);
    g_index_misses.store(0);
    g_vsharp_hits.store(0);
    g_vsharp_mismatch.store(0);
    for (std::atomic<u32>& bucket : g_index) {
        bucket.store(0, std::memory_order_relaxed);
    }
    for (Slot& slot : g_slots) {
        slot.seq.store(0, std::memory_order_relaxed);
        slot.cmdptr = 0;
    }
    g_next_slot.store(0, std::memory_order_relaxed);
    g_next_seq.store(0, std::memory_order_relaxed);
    if (tls_state != nullptr) {
        delete tls_state;
        tls_state = nullptr;
    }
    EndDraw();
}

bool LookupForTest(u64 guest_draw_addr) {
    return Lookup(guest_draw_addr, nullptr) != nullptr;
}

void SetModeForTest(Mode mode) {
    g_mode_override.store(int(mode), std::memory_order_relaxed);
}

} // namespace BbGameAsync
