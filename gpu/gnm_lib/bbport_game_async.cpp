// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_game_async.h"
#include "cp/zero_cp_assembler.h"

#include "shader/info.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/srt_walker.h"
#include "gcn/regs_shader.h"
#include "gcn/sharps.h"
#include "cp/cp_packets.h"
#include "platform/ps4_core_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include <xxhash.h>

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
// COMPUTE_* shares the SH bank; the graphics walk hands these writes to the compute state
// (CommandProcessor::ApplyGraphicsRegisterPacket), so the graphics mirror skips them too.
constexpr u32 kComputeShOffset = 0x200;
constexpr u32 kComputeWords = sizeof(Gcn::ComputeProgram) / 4;

// VGT_INSTANCE_STEP_RATE_0/1 in the context bank (gcn/regs.cpp checks the word indices).
constexpr u32 kStepRate0 = 0x2A8;
constexpr u32 kStepRate1 = 0x2A9;

// PM4 (cp/cp_pm4.h): type 3 headers; only the register writes matter here.
constexpr u32 kPm4Type2 = 2;
constexpr u32 kPm4Type3 = 3;
constexpr u32 kOpNop = 0x10;
constexpr u32 kOpClearState = 0x12;
constexpr u32 kOpDrawIndex2 = 0x27;
constexpr u32 kOpDrawIndexAuto = 0x2D;
constexpr u32 kOpDrawIndexOffset2 = 0x35;
constexpr u32 kOpIndirectBuffer = 0x3F;
constexpr u32 kOpCondExec = 0x22; // COND_EXEC (0x45 is COND_WRITE)
constexpr u32 kOpLoadShReg = 0x5F;
constexpr u32 kOpLoadContextReg = 0x61;
constexpr u32 kOpSetContextReg = 0x69;
constexpr u32 kOpSetContextRegIndirect = 0x73;
constexpr u32 kOpSetShReg = 0x76;
constexpr u32 kOpSetShRegOffset = 0x77;

constexpr u64 kMaxScanBytes = 256 * 1024;
/// The submission scan follows the command processor's nesting (indirect buffers under indirect
/// buffers); deeper nesting is treated as an unknown stream.
constexpr int kMaxIndirectDepth = 4;
// Guest pointers keep their full 48-bit width (Shader::Info::ReadUdReg masks 0xFFFFFFFFFFFF).
constexpr u64 kAddressMask = 0xFFFFFFFFFFFFull;

// ---- Published program metadata --------------------------------------------------------------
struct StageMeta {
    u64 pgm_base = 0;
    u64 pgm_hash = 0;
    Shader::PFN_SrtWalker walker = nullptr;
    u32 flat_words = 0;
    Shader::HwStage hw_stage = Shader::HwStage::Vertex;
    /// The user data SGPR pair holding the fetch shader's code address, or -1. A preloaded
    /// program's first live draw brings the value; the game threads read it without the lock.
    std::atomic<s32> fetch_sgpr{-1};
};

/// The fetch shader's attribute list (which V# table each vertex stream reads) for one
/// (vertex program, fetch shader address) pair: the same vertex program can be used with a
/// static and an instanced fetch shader. The code itself is kept and compared: Bloodborne puts
/// fetch shaders in reused command memory, so the address alone names different shaders over time.
constexpr u32 kMaxFetchCodeDwords = 64;

struct FetchMeta {
    u64 pgm_base = 0;
    u64 fetch_addr = 0;
    u32 code_bytes = 0;
    u32 count = 0;
    u32 code[kMaxFetchCodeDwords]{};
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

template <typename F>
bool Guarded(F&& body);

const FetchMeta* FindFetch(u64 pgm_base, u64 fetch_addr) {
    fetch_addr &= kAddressMask;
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
        if (meta->pgm_base != pgm_base || meta->fetch_addr != fetch_addr) {
            continue;
        }
        // The address is reused guest memory: only the same code names this fetch shader. A
        // fault here (the game freed the page meanwhile) is a miss, never a crash.
        bool same = false;
        const bool read = Guarded([&] {
            same = std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(fetch_addr)),
                               meta->code, meta->code_bytes) == 0;
        });
        if (!read) {
            return nullptr;
        }
        if (same) {
            return meta;
        }
    }
    return nullptr;
}

// ---- The published slot ring ----------------------------------------------------------------
// A slot lives from its publication to Stage A's consumption, so the ring must hold the draws
// of the frames in flight: inFAMOUS Second Son publishes ~12.4k draws per frame.
constexpr u32 kSlots = 16384;
constexpr u32 kMaxFlatWords = 512;
constexpr u32 kIndexSlots = 1u << 16;
// The 64 KiB chunks of guest memory a stage's walk read, and of the fetch shader and V# tables
// a draw's vertex streams read. A slot is used only while every one still holds its counter.
constexpr u32 kMaxStageChunks = 32;
constexpr u32 kMaxVsharpChunks = 16;

/// One stage's guest chunks and the sum of their counters when the tables were read. An append
/// that would overflow the list makes the stage unusable for a slot (it is walked live later).
template <u32 N>
struct ChunkList {
    u32 chunks[N]{};
    u32 count = 0;

    bool Add(u64 address, u64 size) {
        if (BinePs4::ChunkEpoch::Table() == nullptr) {
            return true; // no per-chunk counters (BB_CHUNK_COHERENCE=0): nothing to watch
        }
        address &= kAddressMask;
        if (size == 0) {
            return true;
        }
        if (address >= BinePs4::ChunkEpoch::Limit) {
            return false; // no counter covers it: a snapshot there cannot be validated
        }
        if (size > BinePs4::ChunkEpoch::Limit - address) {
            size = BinePs4::ChunkEpoch::Limit - address;
        }
        const u32 first = u32(address >> BinePs4::ChunkEpoch::Shift);
        const u32 last = u32((address + size - 1) >> BinePs4::ChunkEpoch::Shift);
        for (u32 chunk = first; chunk <= last; ++chunk) {
            bool seen = false;
            for (u32 i = 0; i < count; ++i) {
                if (chunks[i] == chunk) {
                    seen = true;
                    break;
                }
            }
            if (seen) {
                continue;
            }
            if (count == N) {
                return false;
            }
            chunks[count++] = chunk;
        }
        return true;
    }
};

u64 SumChunks(const u32* chunks, u32 count) {
    auto* const table = BinePs4::ChunkEpoch::Table();
    if (table == nullptr) {
        return 0;
    }
    u64 sum = 0;
    for (u32 i = 0; i < count; ++i) {
        sum += __atomic_load_n(&table[chunks[i]], __ATOMIC_ACQUIRE);
    }
    return sum;
}

/// Whether a slot's snapshot may still be used: no counter of its chunks moved since it was
/// taken. An empty list means the walk read no guest table (the values came from the user data,
/// which the slot compares separately).
bool ChunksHold(const u32* chunks, u32 count, u64 epoch) {
    if (count == 0) {
        return true;
    }
    if (BinePs4::ChunkEpoch::Table() == nullptr) {
        return false;
    }
    return SumChunks(chunks, count) == epoch;
}

/// A snapshot handed from one thread to another must also be provably immune to direct stores:
/// every chunk write-trapped (a store then bumps it) and its counter unchanged.
bool ChunksTrappedAndHold(const u32* chunks, u32 count, u64 epoch) {
    if (count == 0) {
        return true; // nothing was read from guest memory
    }
    if (BinePs4::ChunkEpoch::Table() == nullptr) {
        return false;
    }
    for (u32 i = 0; i < count; ++i) {
        if (!BinePs4::ChunkEpoch::Trapped(u64(chunks[i]) << BinePs4::ChunkEpoch::Shift,
                                        u64(1) << BinePs4::ChunkEpoch::Shift)) {
            return false;
        }
    }
    return SumChunks(chunks, count) == epoch;
}

/// Every 48-bit guest pointer the generated walker dereferenced is in the flat buffer as two
/// adjacent dwords (WalkerBuilder::Visit copies a table's reads contiguously, and the roots are
/// the user data copied to flat[0..15]). Scans those pairs; false when the walk touched more
/// tables than the slot can watch (the stage is then left to the live path).
template <u32 N>
bool RecordFlatChunks(const u32* flat, u32 words, ChunkList<N>& out) {
    out.count = 0;
    for (u32 w = 0; w + 1 < words; ++w) {
        const u64 pointer = (u64(flat[w]) | (u64(flat[w + 1]) << 32)) & kAddressMask;
        if (pointer < 0x10000 || pointer >= BinePs4::ChunkEpoch::Limit || (pointer & 3) != 0) {
            continue;
        }
        // A table's reads stay well inside 16 KiB of its start.
        if (!out.Add(pointer, 16384)) {
            return false;
        }
    }
    return true;
}

/// The fetch shader's code and every V# table the parsed attributes read, from the mirrored user
/// data. False: an address the counters do not cover (the V#s are then read live).
bool RecordVsharpChunks(const FetchMeta& meta, const u32* ud, u32 ud_count,
                        ChunkList<kMaxVsharpChunks>& out) {
    out.count = 0;
    if (!out.Add(meta.fetch_addr, meta.code_bytes)) {
        return false;
    }
    for (u32 i = 0; i < meta.count; ++i) {
        const Shader::Gcn::VertexAttribute& attribute = meta.attributes[i];
        if (attribute.sgpr_base >= ud_count || ud_count - attribute.sgpr_base < 2) {
            return false;
        }
        const u64 table =
            (u64(ud[attribute.sgpr_base]) | (u64(ud[attribute.sgpr_base + 1]) << 32)) &
            kAddressMask;
        if (table == 0) {
            continue; // a null table supplies an empty descriptor, as ReadVsharp does
        }
        if (!out.Add(table + u64(attribute.dword_offset) * 4, sizeof(Gcn::Buffer))) {
            return false;
        }
    }
    return true;
}

struct Slot {
    // Seqlock: odd while a game thread writes the slot, even when published (the published
    // value is the generation, so a wrapped slot is never mistaken for an older one).
    std::atomic<u64> seq{0};
    u64 cmdptr = 0;
    /// The command processor's submission stamp; Stage A only takes a slot of its own
    /// submission (a later one may be a different frame at the same guest address).
    std::atomic<u64> stamp{0};
    u8 from_gx = 0; ///< temporary diagnosis: the flat data is the GX thread's draw-time snapshot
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
    /// The chunks whose counters the snapshot depends on, and their sum when it was read.
    u32 vs_chunks[kMaxStageChunks]{};
    u32 ps_chunks[kMaxStageChunks]{};
    u32 vsharp_chunks[kMaxVsharpChunks]{};
    u8 vs_chunk_count = 0;
    u8 ps_chunk_count = 0;
    u8 vsharp_chunk_count = 0;
    u64 vs_epoch = 0;
    u64 ps_epoch = 0;
    u64 vsharp_epoch = 0;
    u32 vs_ud[kUserDataDwords]{};
    u32 ps_ud[kUserDataDwords]{};
    u32 vs_flat[kMaxFlatWords]{};
    u32 ps_flat[kMaxFlatWords]{};
    Gcn::Buffer vsharps[kMaxVsharps]{};
};
static_assert(sizeof(Slot) < 6 * 1024, "a slot must stay small enough for the ring");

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
    g_verify_mismatch{0}, g_index_misses{0}, g_vsharp_hits{0}, g_vsharp_mismatch{0},
    g_reused_gx{0}, g_ce_invalidated{0};

// ---- Guest writes of the GPU side ------------------------------------------------------------
// The command processor writes guest memory (the constant engine's DumpConstRam, WRITE_DATA/
// DMA_DATA/COPY_DATA), and with BB_PIPELINED_MEMORY_WRITES the Stage-B memory tasks do too, each
// on its own host thread. A publisher that reads across one of those writes must not keep the
// torn tables. The counter packs (generation << 16) | active writers, so two writers in flight
// never leave the low word even; any begin or end changes the whole value the publisher saw.
constexpr u64 kGpuWriteGeneration = 1ull << 16;
std::atomic<u64> g_gpu_write_seq{0};
thread_local u32 tls_gpu_write_depth = 0;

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

/// CLEAR_STATE: the command processor resets the whole SH block to its defaults — all 512 words
/// are known again, as zero — and VGT_INSTANCE_STEP_RATE_0/1 to 1. The game then writes only the
/// registers a draw changes and relies on the rest being these values.
void ResetToClearState(DcbEntry& e) {
    std::memset(e.sh, 0, sizeof(e.sh));
    std::memset(e.sh_valid, 0xFF, sizeof(e.sh_valid));
    e.step_rate_0 = 1;
    e.step_rate_1 = 1;
    e.step_valid = 3;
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
        ResetToClearState(e);
        break;
    case kOpSetShReg: {
        const u32 first = body[0] & 0xFFFF;
        // The compute program lives in the same bank; graphics packets that write it go to the
        // compute state, not this file (CommandProcessor::ApplyGraphicsRegisterPacket).
        if (first >= kComputeShOffset && first <= kComputeShOffset + kComputeWords) {
            break;
        }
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
/// game has already freed is a skipped preparation, never a crash. Nested calls (a walker of an
/// indirect buffer's draw) keep the outer recovery installed.
template <typename F>
bool Guarded(F&& body) {
    sigjmp_buf recover;
    sigjmp_buf** const slot = BinePs4::Host::FaultRecoverSlot();
    sigjmp_buf* const saved = *slot;
    if (sigsetjmp(recover, 0) != 0) {
        *slot = saved;
        return false;
    }
    *slot = &recover;
    body();
    *slot = saved;
    return true;
}

/// The walker's generated code reads the user data registers it uses from the flat buffer
/// (`GetUserData` loads from rsi), and Shader::Info::ReadUdSharp reads direct S#/T#/V#s from
/// flat[0..15]: those dwords are the draw's user data, as RefreshFlatBuf writes them. The old
/// path copies the raw 16-dword register span (a program's declared count can be smaller than
/// the registers its walker roots read), so the slot keeps all 16 and the walk starts from them.
bool RunWalker(const StageMeta& meta, const u32* user_data, u32* flat) {
    std::memcpy(flat, user_data, kUserDataDwords * sizeof(u32));
    return Guarded([&] { meta.walker(user_data, flat); });
}

/// Walks a stage's SRT tables into the slot and records the chunks the walk read. A guest CPU
/// thread that rewrites a table mid-walk can leave a mix of two versions while SumChunks then
/// sees the new counter, so the snapshot would look current: walk once more and keep the result
/// only if the counters stay put across both walks. False: overflow or a second race.
bool SnapshotFlat(const StageMeta& meta, const u32* ud, u32* flat, u32 words, u64& epoch,
                  ChunkList<kMaxStageChunks>& chunks) {
    const u64 cpu0 = BinePs4::ChunkEpoch::CpuChangeEpoch();
    if (!RunWalker(meta, ud, flat) || !RecordFlatChunks(flat, words, chunks)) {
        return false;
    }
    epoch = SumChunks(chunks.chunks, chunks.count);
    if (BinePs4::ChunkEpoch::CpuChangeEpoch() == cpu0) {
        return true;
    }
    if (!RunWalker(meta, ud, flat) || !RecordFlatChunks(flat, words, chunks)) {
        return false;
    }
    return SumChunks(chunks.chunks, chunks.count) == epoch;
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

/// What the mirrored SH registers say about one direct draw: the programs of both stages, the
/// user data registers the game wrote for them and the published metadata those programs have.
struct DrawStages {
    u64 vs_base = 0;
    u64 ps_base = 0;
    u32 vs_ud_count = 0;
    u32 ps_ud_count = 0;
    const StageMeta* vs_meta = nullptr;
    const StageMeta* ps_meta = nullptr;
    const FetchMeta* fetch_meta = nullptr;
    bool vs_flat = false;
    bool ps_flat = false;
    bool vsharps = false;
};

/// A stage's program header and the user data registers it declares. False: the block or the
/// declared user data is not known in the mirror (the game has not written it since the reset).
bool ReadStage(const DcbEntry& e, u32 block, u64& base, u32& ud_count) {
    base = 0;
    ud_count = 0;
    if (!RangeValid(e, block, kStageHeaderWords)) {
        return false;
    }
    Gcn::ShaderProgram program{};
    std::memcpy(&program, &e.sh[block], kStageHeaderWords * sizeof(u32));
    base = reinterpret_cast<u64>(program.Address<const u32*>());
    ud_count = std::min<u32>(program.settings.num_user_regs, kUserDataDwords);
    return base != 0 && (base & 3) == 0 && RangeValid(e, block + kStageHeaderWords, ud_count);
}

bool PrepareStages(const DcbEntry& e, DrawStages& draw) {
    using Shader::HwStage;
    draw = {};
    const bool vs_header = ReadStage(e, kVsBlock, draw.vs_base, draw.vs_ud_count);
    const bool ps_header = ReadStage(e, kPsBlock, draw.ps_base, draw.ps_ud_count);
    if (!vs_header && !ps_header) {
        return false;
    }
    draw.vs_meta = vs_header ? FindMeta(draw.vs_base, HwStage::Vertex) : nullptr;
    draw.ps_meta = ps_header ? FindMeta(draw.ps_base, HwStage::Fragment) : nullptr;
    draw.vs_flat = draw.vs_meta != nullptr && draw.vs_meta->walker != nullptr &&
                   draw.vs_meta->flat_words != 0 && draw.vs_meta->flat_words <= kMaxFlatWords;
    draw.ps_flat = draw.ps_meta != nullptr && draw.ps_meta->walker != nullptr &&
                   draw.ps_meta->flat_words != 0 && draw.ps_meta->flat_words <= kMaxFlatWords;

    // The V#s are independent of the SRT walker: a vertex program whose tables need no walk
    // still has its vertex streams read from guest tables Stage A would have to chase.
    if (vs_header && draw.vs_meta != nullptr) {
        const s32 sgpr = draw.vs_meta->fetch_sgpr.load(std::memory_order_acquire);
        if (sgpr >= 0 && u32(sgpr) + 1 < draw.vs_ud_count) {
            u64 fetch_addr = 0;
            std::memcpy(&fetch_addr, &e.sh[kVsBlock + kStageHeaderWords + u32(sgpr)],
                        sizeof(u64));
            draw.fetch_meta = FindFetch(draw.vs_base, fetch_addr & kAddressMask);
        }
    }
    draw.vsharps = draw.fetch_meta != nullptr && draw.fetch_meta->count != 0 &&
                   draw.fetch_meta->count <= kMaxVsharps;
    return true;
}

void PublishPrepared(const DcbEntry& e, const DrawStages& draw, u64 cmd, u64 stamp,
                     u64 write_seq) {
    if (!draw.vs_flat && !draw.ps_flat && !draw.vsharps) {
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
    slot.stamp.store(stamp, std::memory_order_relaxed);
    slot.from_gx = 0;
    slot.vs_base = draw.vs_base;
    slot.ps_base = draw.ps_base;
    slot.vs_walker = draw.vs_flat ? reinterpret_cast<u64>(draw.vs_meta->walker) : 0;
    slot.ps_walker = draw.ps_flat ? reinterpret_cast<u64>(draw.ps_meta->walker) : 0;
    slot.vs_words = draw.vs_flat ? draw.vs_meta->flat_words : 0;
    slot.ps_words = draw.ps_flat ? draw.ps_meta->flat_words : 0;
    slot.vs_ud_count = u8(draw.vs_ud_count);
    slot.ps_ud_count = u8(draw.ps_ud_count);
    slot.vs_ready = 0;
    slot.ps_ready = 0;
    slot.vsharps_ready = 0;
    slot.vs_chunk_count = 0;
    slot.ps_chunk_count = 0;
    slot.vsharp_chunk_count = 0;
    slot.vs_epoch = 0;
    slot.ps_epoch = 0;
    slot.vsharp_epoch = 0;
    slot.vsharp_count = draw.vsharps ? draw.fetch_meta->count : 0;
    // The old path's flat buffer holds the raw 16-dword register span, so the slot keeps all of
    // it (the declared count can be smaller than the registers the walker roots read); the user
    // data check in the consumer still compares only the declared ones.
    std::memcpy(slot.vs_ud, &e.sh[kVsBlock + kStageHeaderWords], kUserDataDwords * sizeof(u32));
    std::memcpy(slot.ps_ud, &e.sh[kPsBlock + kStageHeaderWords], kUserDataDwords * sizeof(u32));

    bool vs_ready = false;
    bool ps_ready = false;
    bool vsharps_ok = false;
    // A write of the GPU side in flight over the tables: their bytes are not readable safely
    // right now (and a publisher that read across one would keep a torn snapshot).
    const bool clean = (write_seq & 0xFFFFull) == 0;
    if (clean && draw.vs_flat) {
        ChunkList<kMaxStageChunks> chunks;
        vs_ready = SnapshotFlat(*draw.vs_meta, slot.vs_ud, slot.vs_flat,
                                slot.vs_words, slot.vs_epoch, chunks);
        if (vs_ready) {
            std::copy_n(chunks.chunks, chunks.count, slot.vs_chunks);
            slot.vs_chunk_count = u8(chunks.count);
        }
    }
    if (clean && draw.ps_flat) {
        ChunkList<kMaxStageChunks> chunks;
        ps_ready = SnapshotFlat(*draw.ps_meta, slot.ps_ud, slot.ps_flat,
                                slot.ps_words, slot.ps_epoch, chunks);
        if (ps_ready) {
            std::copy_n(chunks.chunks, chunks.count, slot.ps_chunks);
            slot.ps_chunk_count = u8(chunks.count);
        }
    }
    if (clean && draw.vsharps) {
        ChunkList<kMaxVsharpChunks> chunks;
        const bool recorded =
            RecordVsharpChunks(*draw.fetch_meta, slot.vs_ud, draw.vs_ud_count, chunks);
        if (recorded) {
            // The write sequence is checked around the reads: a write of the GPU thread that
            // fills these tables between them invalidates the snapshot.
            const u64 epoch = SumChunks(chunks.chunks, chunks.count);
            vsharps_ok =
                ComputeVsharps(*draw.fetch_meta, slot.vs_ud, draw.vs_ud_count, slot.vsharps) &&
                SumChunks(chunks.chunks, chunks.count) == epoch;
            if (vsharps_ok) {
                slot.vsharp_epoch = epoch;
                std::copy_n(chunks.chunks, chunks.count, slot.vsharp_chunks);
                slot.vsharp_chunk_count = u8(chunks.count);
            }
        }
    }
    // A GPU-side write inside the reads above: the tables may have been copied torn. Publish
    // nothing this time; Stage A walks the tables live, as it did before this feature.
    if (!clean || g_gpu_write_seq.load(std::memory_order_acquire) != write_seq) {
        vs_ready = false;
        ps_ready = false;
        vsharps_ok = false;
        g_prep_skipped.fetch_add(1, std::memory_order_relaxed);
    }
    if (draw.vs_flat && !vs_ready) {
        g_prep_faults.fetch_add(1, std::memory_order_relaxed);
    }
    if (draw.ps_flat && !ps_ready) {
        g_prep_faults.fetch_add(1, std::memory_order_relaxed);
    }
    if (draw.vsharps && !vsharps_ok) {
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

void Publish(const DcbEntry& e, u64 cmd) {
    const u64 write_seq = g_gpu_write_seq.load(std::memory_order_acquire);
    DrawStages draw;
    if (!PrepareStages(e, draw)) {
        g_prep_skipped.fetch_add(1, std::memory_order_relaxed);
        Forget(cmd);
        return;
    }
    PublishPrepared(e, draw, cmd, 0, write_seq);
}

/// The slot the index holds for `addr`, with the even sequence it was validated at. The caller
/// compares its later reads against `out_seq`: once the slot is rewritten the sequence changes,
/// so a half-written slot (odd) is never consumed.
const Slot* Lookup(u64 addr, u64 stamp, u64* out_seq) {
    const u32 packed = g_index[IndexHash(addr)].load(std::memory_order_acquire);
    if (packed == 0) {
        return nullptr;
    }
    const Slot& slot = g_slots[packed - 1];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1) != 0 || slot.cmdptr != addr) {
        return nullptr;
    }
    if (stamp != 0 && slot.stamp.load(std::memory_order_relaxed) != stamp) {
        return nullptr; // another submission's slot: its tables may be another frame's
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

// ---- The submission thread's mirror ----------------------------------------------------------
// The game's command buffers inherit the GPU's register file in submission order: a state-only
// buffer usually sets most of what the next draws read. The submission thread sees every buffer
// in that order (CommandProcessor::SubmitGfx calls this under its queue mutex), so one mirror
// that lives across submissions has the state a GX thread's own DCB never holds. It starts as
// the command processor's reset state, which the first FrameInitState() (a CLEAR_STATE) confirms.
DcbEntry MakeSubmissionMirror() {
    DcbEntry e;
    ResetToClearState(e);
    return e;
}

DcbEntry g_sub_mirror = MakeSubmissionMirror();

/// Whether the slot a GX thread published for `cmd` holds this draw as the submission mirror
/// sees it: the same programs and user data (the registers the skips compare), and every table
/// it read still holds its counter. Its tables were read at the draw call, before the game could
/// reuse the scratch they live in: that snapshot is the one the draw uses. Bloodborne patches
/// SRT slots on the CPU between dcb.drawIndex and the submission: the write bumps its chunk, so
/// the unchanged counter proves the snapshot still has the draw's data (and the trapped pages
/// prove a later direct store would have bumped it too).
bool SlotMatches(const Slot& slot, const DcbEntry& e, const DrawStages& draw) {
    if (slot.vs_base != draw.vs_base || slot.ps_base != draw.ps_base ||
        slot.vs_ud_count != draw.vs_ud_count || slot.ps_ud_count != draw.ps_ud_count) {
        return false;
    }
    if (draw.vs_ud_count != 0 &&
        std::memcmp(slot.vs_ud, &e.sh[kVsBlock + kStageHeaderWords],
                    draw.vs_ud_count * sizeof(u32)) != 0) {
        return false;
    }
    if (draw.ps_ud_count != 0 &&
        std::memcmp(slot.ps_ud, &e.sh[kPsBlock + kStageHeaderWords],
                    draw.ps_ud_count * sizeof(u32)) != 0) {
        return false;
    }
    if (draw.vs_flat &&
        !(slot.vs_ready != 0 &&
          ChunksTrappedAndHold(slot.vs_chunks, slot.vs_chunk_count, slot.vs_epoch))) {
        return false;
    }
    if (draw.ps_flat &&
        !(slot.ps_ready != 0 &&
          ChunksTrappedAndHold(slot.ps_chunks, slot.ps_chunk_count, slot.ps_epoch))) {
        return false;
    }
    if (draw.vsharps &&
        !(slot.vsharps_ready != 0 &&
          ChunksTrappedAndHold(slot.vsharp_chunks, slot.vsharp_chunk_count,
                               slot.vsharp_epoch))) {
        return false;
    }
    return true;
}

/// Takes an already published slot over for this submission: the data stays, the generation
/// changes, so Stage A of this submission accepts it and older one does not.
bool Restamp(Slot& slot, u64 stamp) {
    u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1) != 0 || !slot.seq.compare_exchange_strong(seq, seq + 1)) {
        return false;
    }
    slot.stamp.store(stamp, std::memory_order_relaxed);
    slot.from_gx = 1;
    slot.seq.store(seq + 2, std::memory_order_release);
    return true;
}

void PublishSubmissionDraw(u64 cmd, u64 stamp) {
    const u64 write_seq = g_gpu_write_seq.load(std::memory_order_acquire);
    DrawStages draw;
    if (!PrepareStages(g_sub_mirror, draw)) {
        return; // this buffer has not bound a program: Stage A walks it live
    }
    const Slot* const found = Lookup(cmd, 0, nullptr);
    if (found != nullptr && SlotMatches(*found, g_sub_mirror, draw) &&
        Restamp(*const_cast<Slot*>(found), stamp)) {
        g_reused_gx.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    PublishPrepared(g_sub_mirror, draw, cmd, stamp, write_seq);
}

bool ScanSubmissionBuffer(const u32* words, std::size_t dwords, u64 guest_base, int depth,
                          u64 stamp);

/// COND_EXEC skips the dwords that follow it when the 32-bit guest word at its address is zero.
/// False: the word could not be read, the mirror is unknown from here on.
bool ScanCondExec(const u32* body, u32 body_words, std::size_t& skip) {
    skip = 0;
    if (body_words < 3) {
        return false;
    }
    const auto cond = BbCp::CondExec::From(body, body_words);
    if (cond.Dwords() == 0) {
        return true;
    }
    u32 value = 0;
    const bool read = Guarded([&] {
        value = *reinterpret_cast<const volatile u32*>(cond.Address());
    });
    if (!read) {
        return false;
    }
    if (value == 0) {
        skip = cond.Dwords();
    }
    return true;
}

/// Walks one submitted command buffer, applying the packets the graphics register file would see
/// and publishing every direct draw it passes. An indirect buffer is walked where the command
/// processor runs it (and a chained one replaces the rest of its caller, like the hardware).
bool ScanSubmissionBuffer(const u32* words, std::size_t dwords, u64 guest_base, int depth,
                          u64 stamp) {
    std::size_t at = 0;
    while (at < dwords) {
        const u32 header = words[at];
        const u32 type = header >> 30;
        if (type == kPm4Type2) {
            ++at;
            continue;
        }
        if (type != kPm4Type3) {
            return false;
        }
        const u32 body_words = ((header >> 16) & 0x3FFF) + 1;
        if (dwords - at < std::size_t(body_words) + 1) {
            return false;
        }
        const u32* const body = words + at + 1;
        const u32 opcode = (header >> 8) & 0xFF;
        if (opcode == kOpIndirectBuffer) {
            if (depth >= kMaxIndirectDepth || body_words < 3) {
                return false;
            }
            const auto ib = BbCp::IndirectBuffer::From(body);
            const u32* const address = ib.Address();
            if (address != nullptr && ib.Dwords() != 0) {
                bool scanned = false;
                if (!Guarded([&] {
                        scanned = ScanSubmissionBuffer(address, ib.Dwords(),
                                                       reinterpret_cast<u64>(address), depth + 1,
                                                       stamp);
                    })) {
                    return false;
                }
                if (!scanned) {
                    return false;
                }
            }
            if (ib.Chain()) {
                return true; // the command processor never returns to the rest of this buffer
            }
            at += 1 + body_words;
            continue;
        }
        if (opcode == kOpCondExec) {
            std::size_t skip = 0;
            if (!ScanCondExec(body, body_words, skip)) {
                return false;
            }
            if (skip != 0) {
                if (dwords - at < std::size_t(body_words) + 1 + skip) {
                    return false;
                }
                at += 1 + body_words + skip;
                // A correct count lands on a packet: a malformed skip leaves the mirror unknown.
                if (!BbCp::CondExecLegacy() && at < dwords &&
                    (words[at] >> 30) != 2 && (words[at] >> 30) != 3) {
                    return false;
                }
                continue;
            }
        }
        ApplyPacket(g_sub_mirror, header, body, body_words);
        if (opcode == kOpDrawIndex2 || opcode == kOpDrawIndexOffset2 ||
            opcode == kOpDrawIndexAuto) {
            PublishSubmissionDraw(guest_base + u64(at) * sizeof(u32), stamp);
        }
        at += 1 + body_words;
    }
    return true;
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
    const u32* chunks = nullptr;
    u32 words = 0;
    u32 ud_count = 0;
    u32 chunk_count = 0;
    u64 walker = 0;
    u64 epoch = 0;
    // The stages are prepared independently: many draws walk a table for only one of them.
    if (slot->vs_ready != 0 && info.pgm_base == slot->vs_base) {
        ud = slot->vs_ud;
        source = slot->vs_flat;
        chunks = slot->vs_chunks;
        words = slot->vs_words;
        ud_count = slot->vs_ud_count;
        chunk_count = slot->vs_chunk_count;
        walker = slot->vs_walker;
        epoch = slot->vs_epoch;
    } else if (slot->ps_ready != 0 && info.pgm_base == slot->ps_base) {
        ud = slot->ps_ud;
        source = slot->ps_flat;
        chunks = slot->ps_chunks;
        words = slot->ps_words;
        ud_count = slot->ps_ud_count;
        chunk_count = slot->ps_chunk_count;
        walker = slot->ps_walker;
        epoch = slot->ps_epoch;
    } else {
        return false;
    }
    if (!ChunksHold(chunks, chunk_count, epoch)) {
        // The constant engine (or another GPU-thread writer) rewrote a table after the snapshot:
        // the walker below reads the live tables as the old path did.
        g_ce_invalidated.fetch_add(1, std::memory_order_relaxed);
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
        // The walker reads its user data registers from the flat buffer; the live walk must
        // start from the same registers, not zeros (as RefreshFlatBuf does).
        std::vector<u32> live(words, 0);
        const u32 copy_words = std::min<u32>(u32(info.user_data.size()), words);
        std::memcpy(live.data(), info.user_data.data(), sizeof(u32) * copy_words);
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
                            "(%u of %u words, first %u: %#x -> %#x, program %016llx, %s)\n",
                            1u, words, first,
                            first < words ? flat[first] : 0, first < words ? live[first] : 0,
                            static_cast<unsigned long long>(info.pgm_hash),
                            slot->from_gx != 0 ? "GX snapshot" : "submission scan");
            }
            return false; // the live walk in RefreshFlatBuf is the one the old path used
        }
    }
    return true;
}

Mode ParseMode() {
    const char* const value = bb_env("BB_GAME_ASYNC");
    if (value == nullptr || *value == '\0') {
        return Mode::Off; // the ABBA of the stage-A memo: the scan costs more than it saves
    }
    if (std::strcmp(value, "verify") == 0) {
        return Mode::Verify;
    }
    if (std::strcmp(value, "sub") == 0) {
        return Mode::Submission;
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
    const Mode mode = GetMode();
    // Mode::Submission: the submission scan already publishes every draw it sees; a GX thread
    // walking the same DCB again only burns the game's CPU (its slot is never reused while the
    // SRT pages are untrapped, see ChunksTrappedAndHold).
    return mode == Mode::On || mode == Mode::Verify;
}

bool SubmissionWanted() {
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
    s.reused_gx = g_reused_gx.load(std::memory_order_relaxed);
    s.ce_invalidated = g_ce_invalidated.load(std::memory_order_relaxed);
    return s;
}

void Report() {
    const Summary s = GetSummary();
    const double hit_rate = s.lookups != 0 ? 100.0 * double(s.hits) / double(s.lookups) : 0.0;
    std::printf("Game async: %llu prepared, %llu skipped (%llu faults), %llu imported, %llu "
                "reused GX; stage A "
                "%llu of %llu draws hit (%.1f%%): user data %llu, program %llu, sequence %llu, "
                "index %llu; verified %llu, mismatches %llu; vsharps %llu, vsharp mismatches "
                "%llu; stale tables %llu\n",
                static_cast<unsigned long long>(s.prepared),
                static_cast<unsigned long long>(s.prep_skipped),
                static_cast<unsigned long long>(s.prep_faults),
                static_cast<unsigned long long>(s.imported),
                static_cast<unsigned long long>(s.reused_gx),
                static_cast<unsigned long long>(s.hits),
                static_cast<unsigned long long>(s.lookups), hit_rate,
                static_cast<unsigned long long>(s.ud_mismatch),
                static_cast<unsigned long long>(s.program_mismatch),
                static_cast<unsigned long long>(s.seq_race),
                static_cast<unsigned long long>(s.index_misses),
                static_cast<unsigned long long>(s.verified),
                static_cast<unsigned long long>(s.verify_mismatch),
                static_cast<unsigned long long>(s.vsharp_hits),
                static_cast<unsigned long long>(s.vsharp_mismatch),
                static_cast<unsigned long long>(s.ce_invalidated));
}

namespace {

// Stage A publishes a program's metadata on every draw that selects it: the SRT walker and the
// fetch shader pair with its code. After the first draw of a program the tables hold everything,
// so the per-thread direct-mapped cache below lets the common call return on a comparison, with
// no sigsetjmp and no hash-table probes. The key is exactly what the tables were built from; the
// code signature is the XXH3 of the bytes the caller has just decoded on this thread.
struct PublishedKey {
    u64 pgm_base = 0;
    u64 fetch_addr = 0;
    u64 code_sig = 0;
    s32 fetch_sgpr = -1;
    u8 hw_stage = 0;
    u8 pad[3]{};
};
static_assert(sizeof(PublishedKey) == 32);

constexpr u32 kPublishedSlots = 256;

// Heap-allocated on first use: a static 8 KiB array would be cut from the guest thread's stack
// area (see PITFALLS, PT_TLS), the pointer is the only static TLS the cache costs.
thread_local std::unique_ptr<PublishedKey[]> tls_published;

u32 PublishedIndex(u64 pgm_base, u64 fetch_addr) {
    u64 v = (pgm_base >> 4) ^ (fetch_addr >> 2);
    v ^= v >> 33;
    return u32(v) & (kPublishedSlots - 1);
}

bool Published(const PublishedKey& key) {
    if (!tls_published) {
        return false;
    }
    const PublishedKey& slot = tls_published[PublishedIndex(key.pgm_base, key.fetch_addr)];
    return slot.pgm_base == key.pgm_base && slot.fetch_addr == key.fetch_addr &&
           slot.code_sig == key.code_sig && slot.fetch_sgpr == key.fetch_sgpr &&
           slot.hw_stage == key.hw_stage;
}

void RememberPublished(const PublishedKey& key) {
    if (!tls_published) {
        tls_published = std::make_unique<PublishedKey[]>(kPublishedSlots);
    }
    tls_published[PublishedIndex(key.pgm_base, key.fetch_addr)] = key;
}

} // namespace

void PublishProgram(u64 pgm_base, const Shader::Info& info,
                    const std::optional<Shader::Gcn::FetchShaderData>& fetch) {
    if (!Enabled() || pgm_base == 0) {
        return;
    }
    const Shader::PersistentSrtInfo& srt = info.srt_info;
    const bool walker_ok = srt.walker_func != nullptr && srt.flattened_bufsize_dw != 0 &&
                           srt.flattened_bufsize_dw <= kMaxFlatWords;
    // The fetch shader's user data pair is a property of the vertex program; the attributes are
    // those of the permutation in use now. A program preloaded from the cache gets both from its
    // first live draw (`info.user_data` is that draw's).
    const s32 fetch_sgpr =
        info.hw_stage == Shader::HwStage::Vertex && info.has_fetch_shader
            ? s32(info.fetch_shader_sgpr_base)
            : -1;
    u64 fetch_addr = 0;
    bool have_fetch = false;
    if (fetch_sgpr >= 0 && fetch && !fetch->attributes.empty() &&
        fetch->attributes.size() <= kMaxVsharps) {
        const auto ud = info.user_data;
        if (u32(fetch_sgpr) < ud.size() && ud.size() - u32(fetch_sgpr) >= 2) {
            std::memcpy(&fetch_addr, &ud[fetch_sgpr], sizeof(fetch_addr));
            fetch_addr &= kAddressMask;
            have_fetch = fetch_addr != 0;
        }
    }
    // The fetch shader's code is part of the key: the game puts fetch shaders in memory it
    // rewrites, so the address alone names another shader later (the parse cache in
    // fetch_shader.cpp compares the code for the same reason). The signature is computed here,
    // directly: every caller just decoded this very code on this thread (RefreshProgramInfo or
    // StageSpecialization), so the pointer and the bytes through S_SETPC_B64 are valid.
    u32 code_bytes = 0;
    u64 code_sig = 0;
    if (have_fetch) {
        code_bytes = fetch->size;
        if (code_bytes == 0 || (code_bytes & 3) != 0 ||
            code_bytes > kMaxFetchCodeDwords * sizeof(u32)) {
            // A fetch shader the cache cannot identify: still publish the SRT walker, only the
            // V# snapshot is skipped (Stage A reads the live descriptors, as before).
            have_fetch = false;
            fetch_addr = 0;
            code_bytes = 0;
        } else {
            code_sig = XXH3_64bits(
                reinterpret_cast<const void*>(static_cast<std::uintptr_t>(fetch_addr)),
                code_bytes);
        }
    }
    PublishedKey key{pgm_base, fetch_addr, code_sig, fetch_sgpr, u8(info.hw_stage), {}};
    if (Published(key)) {
        return;
    }
    std::array<u32, kMaxFetchCodeDwords> code{};
    if (have_fetch &&
        !Guarded([&] {
            std::memcpy(code.data(),
                        reinterpret_cast<const void*>(static_cast<std::uintptr_t>(fetch_addr)),
                        code_bytes);
        })) {
        have_fetch = false;
        fetch_addr = 0;
        code_bytes = 0;
        key = {pgm_base, 0, 0, fetch_sgpr, u8(info.hw_stage), {}};
    }
    // Fast path: everything this program needs is published; every draw of it goes through here.
    {
        const StageMeta* const meta = FindMeta(pgm_base, info.hw_stage);
        if (meta != nullptr &&
            meta->fetch_sgpr.load(std::memory_order_acquire) == fetch_sgpr &&
            (!have_fetch || FindFetch(pgm_base, fetch_addr) != nullptr)) {
            RememberPublished(key);
            return;
        }
    }
    std::scoped_lock lock{g_meta_mutex};
    const u64 hash = MetaHash(pgm_base, u32(info.hw_stage));
    StageMeta* stage = nullptr;
    bool meta_ok = false; // this call left the StageMeta entry in the table
    for (u32 probe = 0; probe < 8; ++probe) {
        StageMeta* const existing = const_cast<StageMeta*>(
            g_metas[(hash + probe) & (kMetaSlots - 1)].load(std::memory_order_relaxed));
        if (existing != nullptr && existing->pgm_base == pgm_base &&
            existing->hw_stage == info.hw_stage) {
            stage = existing;
            meta_ok = true;
            break;
        }
    }
    if (stage == nullptr) {
        auto meta = std::make_unique<StageMeta>();
        meta->pgm_base = pgm_base;
        meta->pgm_hash = info.pgm_hash;
        meta->walker = walker_ok ? srt.walker_func : nullptr;
        meta->flat_words = walker_ok ? u32(srt.flattened_bufsize_dw) : 0;
        meta->hw_stage = info.hw_stage;
        meta->fetch_sgpr.store(fetch_sgpr, std::memory_order_relaxed);
        StageMeta* const pointer = meta.get();
        g_meta_storage.push_back(std::move(meta));
        for (u32 probe = 0; probe < 8; ++probe) {
            const u32 index = (hash + probe) & (kMetaSlots - 1);
            const StageMeta* expected = nullptr;
            if (g_metas[index].compare_exchange_strong(expected, pointer,
                                                       std::memory_order_release)) {
                meta_ok = true;
                break;
            }
            if (expected != nullptr && expected->pgm_base == pgm_base &&
                expected->hw_stage == info.hw_stage) {
                meta_ok = true;
                break;
            }
        }
    } else if (fetch_sgpr >= 0 && stage->fetch_sgpr.load(std::memory_order_relaxed) < 0) {
        // A preloaded program published before its first live draw had no fetch shader pair.
        stage->fetch_sgpr.store(fetch_sgpr, std::memory_order_release);
    }
    if (!have_fetch) {
        if (meta_ok) {
            RememberPublished(key);
        }
        return;
    }
    const u64 fetch_hash = FetchHash(pgm_base, fetch_addr);
    u32 free_probe = 8;
    for (u32 probe = 0; probe < 8; ++probe) {
        const FetchMeta* const existing =
            g_fetches[(fetch_hash + probe) & (kMetaSlots - 1)].load(std::memory_order_relaxed);
        if (existing == nullptr) {
            free_probe = probe; // the chain ends here: FindFetch stops at null too
            break;
        }
        if (existing->pgm_base != pgm_base || existing->fetch_addr != fetch_addr) {
            continue;
        }
        if (existing->code_bytes == code_bytes &&
            std::memcmp(existing->code, code.data(), code_bytes) == 0) {
            if (meta_ok) {
                RememberPublished(key);
            }
            return;
        }
        // Another fetch shader at the same reused address: keep probing for a free variant slot.
    }
    if (free_probe == 8) {
        return; // eight variants at one address: the cache gives up, the live path still works
    }
    auto meta = std::make_unique<FetchMeta>();
    meta->pgm_base = pgm_base;
    meta->fetch_addr = fetch_addr;
    meta->code_bytes = code_bytes;
    meta->count = u32(fetch->attributes.size());
    std::copy_n(code.begin(), code_bytes / sizeof(u32), meta->code);
    std::copy_n(fetch->attributes.begin(), meta->count, meta->attributes);
    const FetchMeta* const pointer = meta.get();
    g_fetch_storage.push_back(std::move(meta));
    g_fetches[(fetch_hash + free_probe) & (kMetaSlots - 1)].store(pointer,
                                                                  std::memory_order_release);
    if (meta_ok) {
        RememberPublished(key);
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

void ObserveDrawAt(u64 dcb_ptr, u64 draw_pkt_addr) {
    if (!ProducerWanted() || dcb_ptr == 0 || (dcb_ptr & 7) != 0 || draw_pkt_addr == 0) {
        return;
    }
    u64 begin = 0, end = 0, cmd = 0;
    std::memcpy(&begin, reinterpret_cast<const void*>(dcb_ptr + kDcbBegin), sizeof(begin));
    std::memcpy(&end, reinterpret_cast<const void*>(dcb_ptr + kDcbEnd), sizeof(end));
    std::memcpy(&cmd, reinterpret_cast<const void*>(dcb_ptr + kDcbCmd), sizeof(cmd));
    if (begin == 0 || cmd < begin || draw_pkt_addr < cmd || draw_pkt_addr + 24u > end ||
        ((cmd - begin) & 3) != 0 || ((draw_pkt_addr - cmd) & 3) != 0) {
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
    } else if (entry->begin != begin || cmd < entry->scan) {
        ResetEntry(*entry, dcb_ptr, begin);
    }
    if (!Scan(*entry, cmd)) {
        g_prep_skipped.fetch_add(1, std::memory_order_relaxed);
        Forget(draw_pkt_addr);
        entry->scan = cmd;
    } else {
        Publish(*entry, draw_pkt_addr);
        entry->scan = draw_pkt_addr + 24u;
    }
}

void NoteImportedDraw() {
    if (ProducerWanted()) {
        g_imported.fetch_add(1, std::memory_order_relaxed);
    }
}

void ObserveSubmission(const u32* dcb_words, std::size_t dwords, u64 guest_dcb_addr,
                       u64 submit_stamp) {
    if (!SubmissionWanted() || dcb_words == nullptr || dwords == 0) {
        return;
    }
    if (!ScanSubmissionBuffer(dcb_words, dwords, guest_dcb_addr, 0, submit_stamp)) {
        // A packet the mirror cannot follow: what it holds from here on is unknown. The draws
        // published before it are safe (their user data is compared against the live registers);
        // the following ones are walked live on Stage A as before.
        Invalidate(g_sub_mirror);
        g_prep_skipped.fetch_add(1, std::memory_order_relaxed);
    }
}

void FastForwardFromZeroCp(const BbCp::ZeroCp::MirrorSummary& summary) noexcept {
    if (!SubmissionWanted() || !summary.valid) {
        return;
    }
    if (summary.had_clear_state) {
        ResetToClearState(g_sub_mirror);
    }
    for (const auto& d : summary.sh_deltas) {
        if (d.word < kShWords) {
            g_sub_mirror.sh[d.word] = d.value;
            SetValid(g_sub_mirror, d.word);
        }
    }
    if ((summary.step_written_mask & 1u) != 0u) {
        g_sub_mirror.step_rate_0 = summary.step_rate_0;
        g_sub_mirror.step_valid |= 1u;
    }
    if ((summary.step_written_mask & 2u) != 0u) {
        g_sub_mirror.step_rate_1 = summary.step_rate_1;
        g_sub_mirror.step_valid |= 2u;
    }
}

void BeginDraw(u64 guest_draw_addr, u64 submit_stamp) {
    if (!Enabled() || guest_draw_addr == 0) {
        return;
    }
    g_lookups.fetch_add(1, std::memory_order_relaxed);
    u64 seq = 0;
    const Slot* const slot = Lookup(guest_draw_addr, submit_stamp, &seq);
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

void BeginSlot(u64 guest_draw_addr, u64 submit_stamp) {
    if (!Enabled() || guest_draw_addr == 0) {
        return;
    }
    u64 seq = 0;
    const Slot* const slot = Lookup(guest_draw_addr, submit_stamp, &seq);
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
    if (!ChunksHold(slot->vsharp_chunks, slot->vsharp_chunk_count, slot->vsharp_epoch)) {
        // The fetch shader or a V# table was rewritten after the game thread read it (the
        // constant engine's ring is the usual writer): read the live descriptors, as before.
        g_ce_invalidated.fetch_add(1, std::memory_order_relaxed);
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

void BeginGpuMemWrite() {
    if (tls_gpu_write_depth++ == 0) {
        g_gpu_write_seq.fetch_add(kGpuWriteGeneration + 1, std::memory_order_acq_rel);
    }
}

void EndGpuMemWrite() {
    if (--tls_gpu_write_depth == 0) {
        g_gpu_write_seq.fetch_sub(1, std::memory_order_release);
    }
}

std::uint64_t GpuWriteSeq() noexcept {
    return g_gpu_write_seq.load(std::memory_order_acquire);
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
    g_reused_gx.store(0);
    g_ce_invalidated.store(0);
    g_gpu_write_seq.store(0);
    for (std::atomic<u32>& bucket : g_index) {
        bucket.store(0, std::memory_order_relaxed);
    }
    for (Slot& slot : g_slots) {
        slot.seq.store(0, std::memory_order_relaxed);
        slot.cmdptr = 0;
        slot.stamp.store(0, std::memory_order_relaxed);
        slot.from_gx = 0;
    }
    g_next_slot.store(0, std::memory_order_relaxed);
    g_next_seq.store(0, std::memory_order_relaxed);
    g_sub_mirror = MakeSubmissionMirror();
    if (tls_state != nullptr) {
        delete tls_state;
        tls_state = nullptr;
    }
    EndDraw();
}

bool LookupForTest(u64 guest_draw_addr) {
    return Lookup(guest_draw_addr, 0, nullptr) != nullptr;
}

void SetModeForTest(Mode mode) {
    g_mode_override.store(int(mode), std::memory_order_relaxed);
}

bool GetSubmissionMirrorShForTest(u32 sh_idx, u32& out_val) noexcept {
    if (!IsValid(g_sub_mirror, sh_idx)) {
        out_val = 0;
        return false;
    }
    out_val = g_sub_mirror.sh[sh_idx];
    return true;
}

bool GetSubmissionMirrorStepRateForTest(u32 which, u32& out_val) noexcept {
    const u8 bit = which == 0u ? 1u : 2u;
    if ((g_sub_mirror.step_valid & bit) == 0u) {
        out_val = 0;
        return false;
    }
    out_val = which == 0u ? g_sub_mirror.step_rate_0 : g_sub_mirror.step_rate_1;
    return true;
}

} // namespace BbGameAsync
