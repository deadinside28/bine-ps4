// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the libGnm shadow state (BB_GNM_SHADOW). The hooks copy the arguments of the busiest
// setters, and of every direct draw, into a per-command-buffer block of the registers a draw
// depends on. The command processor compares that block with the state it rebuilt by walking the
// submitted PM4; the report says which fields agree, which do not, and what the hooks cost.
#include "gnm_state.h"

#include "bbport_gnm_hooks.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#else
static inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

namespace BbGnmShadow {
namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kShProgramPs = 0x2C08;
constexpr u32 kShProgramVs = 0x2C48;
constexpr u32 kShBlockWords = 20; // SPI_SHADER_PGM_LO_xS..USER_DATA_xS_15
constexpr u32 kShTracked = kShBlockWords * 2;

constexpr u32 kColorBase = 0xA318;
constexpr u32 kColorStride = 0xF;
constexpr u32 kColorRegs = 11; // CB_COLORn_BASE..CB_COLORn_FMASK_SLICE
constexpr u32 kColorTracked = 8 * kColorRegs;

constexpr u32 kDepthTracked = 12;
constexpr u32 kBlendTracked = 8;
constexpr u32 kScissorTracked = 2;
constexpr u32 kViewportTracked = 6;

// Compact tracked-register indices: the state block stays small enough to copy per draw.
enum Index : u32 {
    ISh = 0,                                           // 40
    IColor = ISh + kShTracked,                         // 88
    IDepth = IColor + kColorTracked,                   // 12
    IBlend = IDepth + kDepthTracked,                   // 8
    IDepthControl = IBlend + kBlendTracked,            // 1
    IColorControl = IDepthControl + 1,                 // 1
    IScissor = IColorControl + 1,                      // 2
    ITargetMask = IScissor + kScissorTracked,          // 1
    IPrimitive = ITargetMask + 1,                      // 1
    IInstances = IPrimitive + 1,                       // 1
    IViewport = IInstances + 1,                        // 6
    ITracked = IViewport + kViewportTracked,
};
constexpr u32 kValidWords = (ITracked + 63) / 64;

enum Group : u32 {
    GProgram,
    GUserData,
    GColor,
    GDepth,
    GBlend,
    GDepthControl,
    GColorControl,
    GScissor,
    GTargetMask,
    GPrimitive,
    GInstances,
    GViewport,
    GDrawArgs,
    GCount,
};

constexpr const char* GroupName[GCount] = {
    "shader program", "user data", "color targets", "depth target", "blend",
    "depth control",  "color control", "screen scissor", "target mask", "primitive type",
    "num instances",  "viewport",      "draw arguments",
};
u32 TrackedWord(u32 index) {
    if (index < 20) {
        return kShProgramPs + index;
    }
    if (index < ISh + kShTracked) {
        return kShProgramVs + (index - 20);
    }
    if (index < IDepth) {
        const u32 at = index - IColor;
        return kColorBase + (at / kColorRegs) * kColorStride + at % kColorRegs;
    }
    if (index < IBlend) {
        static constexpr u32 Words[kDepthTracked] = {
            0xA010, 0xA011, 0xA012, 0xA013, 0xA014, 0xA015, 0xA016, 0xA017,
            0xA00F, 0xA002, 0xA005, 0xA2AF,
        };
        return Words[index - IDepth];
    }
    if (index < IDepthControl) {
        return 0xA1E0 + index - IBlend;
    }
    if (index == IDepthControl) {
        return 0xA200;
    }
    if (index == IColorControl) {
        return 0xA202;
    }
    if (index < ITargetMask) {
        return 0xA00C + index - IScissor;
    }
    if (index == ITargetMask) {
        return 0xA08E;
    }
    if (index == IPrimitive) {
        return 0xC242;
    }
    if (index == IInstances) {
        return 0xC24D;
    }
    return 0xA10F + index - IViewport;
}

int ShIndex(u32 word) {
    if (word >= kShProgramPs && word < kShProgramPs + kShBlockWords) {
        return int(word - kShProgramPs);
    }
    if (word >= kShProgramVs && word < kShProgramVs + kShBlockWords) {
        return int(kShBlockWords + word - kShProgramVs);
    }
    return -1;
}

int ContextIndex(u32 word) {
    if (word >= kColorBase && word < kColorBase + 8 * kColorStride) {
        const u32 at = word - kColorBase;
        if (at % kColorStride < kColorRegs) {
            return int(IColor + (at / kColorStride) * kColorRegs + at % kColorStride);
        }
        return -1;
    }
    if (word >= 0xA010 && word < 0xA018) {
        return int(IDepth + word - 0xA010);
    }
    switch (word) {
    case 0xA00F:
        return int(IDepth + 8);
    case 0xA002:
        return int(IDepth + 9);
    case 0xA005:
        return int(IDepth + 10);
    case 0xA2AF:
        return int(IDepth + 11);
    case 0xA200:
        return int(IDepthControl);
    case 0xA202:
        return int(IColorControl);
    case 0xA08E:
        return int(ITargetMask);
    default:
        break;
    }
    if (word >= 0xA1E0 && word < 0xA1E8) {
        return int(IBlend + word - 0xA1E0);
    }
    if (word >= 0xA00C && word < 0xA00E) {
        return int(IScissor + word - 0xA00C);
    }
    if (word >= 0xA10F && word < 0xA10F + kViewportTracked) {
        return int(IViewport + word - 0xA10F);
    }
    return -1;
}

/// The tracked word of an absolute register index (the reverse of TrackedWord).
int TrackedIndex(u32 word) {
    if (const int index = ShIndex(word); index >= 0) {
        return index;
    }
    if (const int index = ContextIndex(word); index >= 0) {
        return index;
    }
    if (word == 0xC242) {
        return int(IPrimitive);
    }
    if (word == 0xC24D) {
        return int(IInstances);
    }
    return -1;
}

struct State {
    std::array<u32, ITracked> value{};
    std::array<u64, kValidWords> valid{};

    void Clear() {
        value.fill(0);
        valid.fill(0);
    }
    bool Has(u32 index) const {
        return (valid[index / 64] >> (index % 64)) & 1;
    }
    void Set(u32 index, u32 v) {
        value[index] = v;
        valid[index / 64] |= u64(1) << (index % 64);
    }
};

/// Who last wrote each tracked register on the API side (BB_GNM_SHADOW diagnostics): the hooked
/// call offset, or kFoldedWriter for packets folded from the stream, and the command buffer.
constexpr u32 kFoldedWriter = 0xFFFFFFFEu;
std::atomic<u32> api_writer[ITracked]{};
std::atomic<u64> api_cb[ITracked]{};
thread_local u32 write_origin = 0;
thread_local u64 write_origin_cb = 0;

void WriteSh(State& state, u32 word, u32 value) {
    if (const int index = ShIndex(word); index >= 0) {
        state.Set(u32(index), value);
        api_writer[index].store(write_origin, std::memory_order_relaxed);
        api_cb[index].store(write_origin_cb, std::memory_order_relaxed);
    }
}

void WriteContext(State& state, u32 word, u32 value) {
    if (const int index = ContextIndex(word); index >= 0) {
        state.Set(u32(index), value);
        api_writer[index].store(write_origin, std::memory_order_relaxed);
        api_cb[index].store(write_origin_cb, std::memory_order_relaxed);
    }
}

void WriteUconfig(State& state, u32 word, u32 value) {
    if (word == 0xC242) {
        state.Set(IPrimitive, value);
        api_writer[IPrimitive].store(write_origin, std::memory_order_relaxed);
        api_cb[IPrimitive].store(write_origin_cb, std::memory_order_relaxed);
    } else if (word == 0xC24D) {
        state.Set(IInstances, value);
        api_writer[IInstances].store(write_origin, std::memory_order_relaxed);
        api_cb[IInstances].store(write_origin_cb, std::memory_order_relaxed);
    }
}

/// One register of a packet in the command stream. PM4 offsets are bank-relative; a prebuilt API
/// block may carry absolute indices, so both are accepted.
void WriteBanked(State& state, u32 bank, u32 offset, u32 value) {
    if (bank == 0x2C00) {
        const u32 word = offset < 0x2000 ? bank + offset : offset;
        WriteSh(state, word, value);
    } else if (bank == 0xA000) {
        const u32 word = offset < 0x8000 ? bank + offset : offset;
        WriteContext(state, word, value);
    } else if (bank == 0xC000) {
        WriteUconfig(state, offset < 0x8000 ? bank + offset : offset, value);
    }
}

/// setVsShader/updateVsShader: the wrapper at 0x1075480/0x10754f0 passes the Gnm::VsShader
/// register block (PGM_LO, PGM_HI, RSRC1, RSRC2, out config, pos format, VS out cntl) and a
/// modifier. sceGnmSetVsShader writes PGM_LO/HI verbatim and folds the modifier into RSRC1's
/// VGPR/SGPR counts (`(rsrc1 & 0xFCFFFC3F) | modifier`) before the packet reaches the stream.
void RecordVsShader(State& state, const u32* regs, u32 modifier) {
    if (regs == nullptr) {
        return;
    }
    const u32 rsrc1 = modifier == 0 ? regs[2] : (regs[2] & 0xFCFFFC3Fu) | modifier;
    WriteSh(state, 0x2C48, regs[0]);
    WriteSh(state, 0x2C49, regs[1]);
    WriteSh(state, 0x2C4A, rsrc1);
    WriteSh(state, 0x2C4B, regs[3]);
}

/// Applies the register packets of a raw PM4 range the game wrote outside the hooked calls
/// (a "fill later" block, an inline setter). Parsing stops at the first packet that does not fit.
std::atomic<u64> fold_packets{0};
std::atomic<u64> fold_stops{0};
/// Why a gap scan stopped: [0] empty/unaligned range, [1] not a type-3 header, [2] packet past
/// the end; the index of each row is the opcode of the packet that stopped it (0xFF: no packet).
std::atomic<u64> fold_stop_kind[3][256];

void NoteFoldStop(u32 reason, u32 header) {
    const u32 op = (header >> 30) == 3 ? ((header >> 8) & 0xFF) : 0xFFu;
    fold_stop_kind[reason][op].fetch_add(1, std::memory_order_relaxed);
}

void ApplyPackets(State& state, u64 begin, u64 end) {
    if ((begin & 3) != 0 || end <= begin) {
        fold_stops.fetch_add(1, std::memory_order_relaxed);
        NoteFoldStop(0, 0);
        return;
    }
    for (u64 at = begin; at + 4 <= end;) {
        const auto* words = reinterpret_cast<const u32*>(at);
        const u32 header = words[0];
        if ((header >> 30) == 2) { // filler: the command processor skips one dword
            at += 4;
            continue;
        }
        if ((header >> 30) != 3 || at + 8 > end) {
            fold_stops.fetch_add(1, std::memory_order_relaxed);
            NoteFoldStop(1, header);
            return;
        }
        const u32 count = (header >> 16) & 0x3FFF;
        const u32 dwords = count + 2;
        if (at + u64(dwords) * 4 > end) {
            fold_stops.fetch_add(1, std::memory_order_relaxed);
            NoteFoldStop(2, header);
            return;
        }
        fold_packets.fetch_add(1, std::memory_order_relaxed);
        // The command processor applies a register packet whether or not the header is predicated.
        const u32 op = (header >> 8) & 0xFF;
        if (op == 0x12) { // CLEAR_STATE: the command processor resets every register.
            state.Clear();
        } else if (op == 0x76 || op == 0x69 || op == 0x79) {
            const u32 bank = op == 0x76 ? 0x2C00 : op == 0x69 ? 0xA000 : 0xC000;
            for (u32 k = 0; k < count; ++k) {
                WriteBanked(state, bank, words[1] + k, words[2 + k]);
            }
        }
        at += u64(dwords) * 4;
    }
}

constexpr u32 kSnapshotCount = 1 << 17;
constexpr u32 kSnapshotMask = kSnapshotCount - 1;
constexpr u32 kProbes = 8;

struct Example {
    std::atomic<u32> has{0};
    std::atomic<u64> packet{0};
    std::atomic<u32> op{0};
    std::atomic<u32> index{0};
    std::atomic<u32> expected{0};
    std::atomic<u32> actual{0};
    std::atomic<u32> api_writer{0};
    std::atomic<u64> api_cb{0};
    std::atomic<u64> draw_cb{0};
};

struct Snapshot {
    std::atomic<u32> seq{0};
    u64 packet{};
    u64 hash{};
    u64 api_addr{};
    u64 cb{};
    u32 api_count{};
    u32 op{};
    u32 kind{};
    u32 consumed{};
    State state;
};

struct GroupStat {
    std::atomic<u64> checks{0};
    std::atomic<u64> mismatches{0};
    std::atomic<u64> other_cb{0};
};

std::atomic<bool> enabled{false};
std::atomic<u64> compare_cb{0}; // the command buffer of the draw being compared (GPU thread)
std::unique_ptr<Snapshot[]> snapshots;
u16 user_data_base[16]{};
bool user_data_valid = false;

std::atomic<u64> api_draws{0};
std::atomic<u64> api_draws_no_packet{0};
std::atomic<u64> api_draws_never_compared{0};
std::atomic<u64> hook_cycles{0};
std::atomic<u64> hook_samples{0};
std::atomic<u64> user_data_applied{0};
std::atomic<u64> user_data_rejected{0};

std::atomic<u64> pm4_draws{0};
std::atomic<u64> compared{0};
std::atomic<u64> full_match{0};
std::atomic<u64> unmatched_pm4{0};
std::atomic<u64> unmatched_by_op[256];

GroupStat group_stats[GCount];
Example examples[GCount];

/// The PM4 packet that wrote each tracked register, and the API function behind it (0 when no
/// hooked call wrote that packet, 0xFFFFFFFF when it was changed after the call).
std::atomic<u32> reg_writer[ITracked];

constexpr u32 kWriterChanged = 0xFFFFFFFFu;
constexpr u32 kCauseSlots = 128;
struct CauseStat {
    std::atomic<u32> writer{0};
    std::atomic<u64> count{0};
};
CauseStat causes[GCount][kCauseSlots];
std::atomic<u64> why[GCount][3]; // 0 not hooked, 1 hooked but the rule differs, 2 inline/CE

u64 Mix(u64 value) {
    value ^= value >> 33;
    value *= 0xFF51AFD7ED558CCDull;
    value ^= value >> 33;
    return value;
}

u32 PacketHash(const u32* words, u32 count) {
    u32 hash = 2166136261u;
    for (u32 i = 0; i < count; ++i) {
        hash = (hash ^ words[i]) * 16777619u;
    }
    return hash;
}

bool IsDraw(u32 op) {
    switch (op) {
    case 0x24: // DRAW_INDIRECT
    case 0x25: // DRAW_INDEX_INDIRECT
    case 0x27: // DRAW_INDEX_2
    case 0x2C: // DRAW_INDIRECT_MULTI
    case 0x2D: // DRAW_INDEX_AUTO
    case 0x30: // DRAW_INDEX_MULTI_AUTO
    case 0x35: // DRAW_INDEX_OFFSET_2
    case 0x38: // DRAW_INDEX_INDIRECT_MULTI
    case 0x9D: // DRAW_INDEX_INDIRECT_COUNT_MULTI
        return true;
    default:
        return false;
    }
}

void RecordCause(Group group, u32 index) {
    const u32 writer = reg_writer[index].load(std::memory_order_relaxed);
    u32 slot = (writer * 2654435761u >> 19) & (kCauseSlots - 1);
    for (u32 probe = 0; probe < 4; ++probe, slot = (slot + 1) & (kCauseSlots - 1)) {
        CauseStat& cause = causes[group][slot];
        u32 known = cause.writer.load(std::memory_order_relaxed);
        if (known == writer) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (known == 0 && cause.writer.compare_exchange_strong(known, writer)) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (probe == 3) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const u32 category =
        writer == 0 || writer == kWriterChanged ? 2 : (WantsOffset(writer) ? 1 : 0);
    why[group][category].fetch_add(1, std::memory_order_relaxed);
}

void NoteExample(Group group, u64 packet, u32 op, u32 index, u32 expected, u32 actual) {
    Example& example = examples[group];
    if (example.has.exchange(1, std::memory_order_relaxed) == 0) {
        example.packet.store(packet, std::memory_order_relaxed);
        example.op.store(op, std::memory_order_relaxed);
        example.index.store(index, std::memory_order_relaxed);
        example.expected.store(expected, std::memory_order_relaxed);
        example.actual.store(actual, std::memory_order_relaxed);
        if (index < ITracked) {
            example.api_writer.store(api_writer[index].load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
            example.api_cb.store(api_cb[index].load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
        }
        example.draw_cb.store(compare_cb.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
    }
}

void StoreSnapshot(u64 packet, u64 hash, u32 op, u32 kind, u32 api_count, u64 api_addr, u64 cb,
                   const State& state) {
    u32 slot = u32(Mix(packet)) & kSnapshotMask;
    for (u32 probe = 0; probe < kProbes; ++probe) {
        Snapshot& snapshot = snapshots[slot];
        const u32 seq = snapshot.seq.load(std::memory_order_relaxed);
        if (seq & 1) {
            slot = (slot + 1) & kSnapshotMask;
            continue;
        }
        if (snapshot.packet != 0 && !snapshot.consumed) {
            api_draws_never_compared.fetch_add(1, std::memory_order_relaxed);
        }
        snapshot.seq.store(seq + 1, std::memory_order_relaxed);
        snapshot.packet = packet;
        snapshot.hash = hash;
        snapshot.api_addr = api_addr;
        snapshot.cb = cb;
        snapshot.api_count = api_count;
        snapshot.op = op;
        snapshot.kind = kind;
        snapshot.consumed = 0;
        snapshot.state = state;
        snapshot.seq.store(seq + 2, std::memory_order_release);
        api_draws.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    api_draws_no_packet.fetch_add(1, std::memory_order_relaxed);
}

bool FindSnapshot(u64 packet, u64 hash, Snapshot& out) {
    u32 slot = u32(Mix(packet)) & kSnapshotMask;
    for (u32 probe = 0; probe < kProbes; ++probe) {
        Snapshot& snapshot = snapshots[slot];
        const u32 first = snapshot.seq.load(std::memory_order_acquire);
        if (first & 1) {
            slot = (slot + 1) & kSnapshotMask;
            continue;
        }
        if (snapshot.packet == packet && snapshot.hash == hash) {
            out.packet = snapshot.packet;
            out.hash = snapshot.hash;
            out.api_addr = snapshot.api_addr;
            out.cb = snapshot.cb;
            out.api_count = snapshot.api_count;
            out.op = snapshot.op;
            out.kind = snapshot.kind;
            out.state = snapshot.state;
            if (snapshot.seq.load(std::memory_order_acquire) == first) {
                snapshot.consumed = 1;
                return true;
            }
        }
        slot = (slot + 1) & kSnapshotMask;
    }
    return false;
}

struct DcbState {
    std::atomic<u32> used{0};
    u64 cb{};
    u64 last_end{};     // write pointer after the previous hooked call
    u64 fill_begin{};   // allocateFromCommandBuffer block, filled by the game afterwards
    u64 fill_end{};
    bool fill_pending{};
    State state;
};

DcbState dcbs[16];

DcbState* FindDcb(u64 cb) {
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) != 0 && dcb.cb == cb) {
            return &dcb;
        }
    }
    for (DcbState& dcb : dcbs) {
        u32 expected = 0;
        if (dcb.used.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            dcb.cb = cb;
            dcb.last_end = 0;
            dcb.fill_pending = false;
            dcb.state.Clear();
            return &dcb;
        }
    }
    return nullptr;
}

void ScanForDraw(DcbState& dcb, u64 before, u64 after, u32 kind, u32 api_count, u64 api_addr) {
    if (after <= before || (after - before) < 8 || (after - before) > (1u << 14) ||
        (before & 3) != 0) {
        api_draws_no_packet.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    for (u64 at = before; at + 8 <= after;) {
        const u32 header = *reinterpret_cast<const u32*>(at);
        if ((header >> 30) != 3) {
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > after) {
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (IsDraw(op)) {
            StoreSnapshot(at, PacketHash(reinterpret_cast<const u32*>(at), words), op, kind,
                          api_count, api_addr, dcb.cb, dcb.state);
            return;
        }
        at += u64(words) * 4;
    }
    api_draws_no_packet.fetch_add(1, std::memory_order_relaxed);
}

/// The register a setPointerInUserData/setVsharp.../setTsharp.../setSsharp... call writes.
/// The game's own 16-entry table maps its user-data slot to an SPI_SHADER_USER_DATA base.
bool UserDataRegister(u32 slot, u32 offset, u32& word) {
    if (!user_data_valid || slot >= 16) {
        return false;
    }
    const u32 reg = u32(user_data_base[slot]) + offset;
    if (ShIndex(reg) < 0) {
        return false;
    }
    word = reg;
    return true;
}

void RecordUserData(DcbState& dcb, u32 slot, u32 offset, const u32* values, u32 count) {
    u32 word = 0;
    if (!UserDataRegister(slot, offset, word)) {
        user_data_rejected.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    user_data_applied.fetch_add(1, std::memory_order_relaxed);
    for (u32 i = 0; i < count; ++i) {
        WriteSh(dcb.state, word + i, values[i]);
    }
}

void RecordCallImpl(u64 offset, u64 cb, const u64* args, u64 before, u64 after) {
    DcbState* dcb = FindDcb(cb);
    if (dcb == nullptr) {
        return;
    }
    // A block the game reserved and filled after the call is complete by now.
    if (dcb->fill_pending) {
        const u64 begin = dcb->fill_begin;
        const u64 end = dcb->fill_end;
        dcb->fill_pending = false;
        write_origin = kFoldedWriter;
        write_origin_cb = cb;
        ApplyPackets(dcb->state, begin, end);
    }
    // Packets written between two hooked calls (a setter that is not hooked, an inline fill):
    // the command stream is the authority, so fold them into the state in stream order.
    if (dcb->last_end != 0 && before >= dcb->last_end && before - dcb->last_end <= (1u << 20)) {
        write_origin = kFoldedWriter;
        write_origin_cb = cb;
        ApplyPackets(dcb->state, dcb->last_end, before);
    }
    write_origin = u32(offset);
    write_origin_cb = cb;
    [&] {
    switch (offset) {
    case 0x10760c0: { // allocateFromCommandBuffer: the caller fills the returned block later
        const u32 shift = u32(args[2]) & 31;
        const u64 size = (u64(args[1]) + 3) & ~u64(3);
        const u64 align = shift <= 16 ? u64(1) << shift : 0;
        const u64 begin = align != 0 ? (before + 8 + align - 1) & ~(align - 1) : 0;
        if (begin >= before + 8 && size != 0 && size <= (1u << 16) && begin + size <= after) {
            dcb->fill_begin = begin;
            dcb->fill_end = begin + size;
            dcb->fill_pending = true;
        }
        return;
    }
    case 0x1076420: { // setUserData(slot, offset, value): one dword
        const u32 value = u32(args[3]);
        RecordUserData(*dcb, u32(args[1]), u32(args[2]), &value, 1);
        return;
    }
    // Direct draws: store the state snapshot under the draw packet's guest address.
    case 0x10740a0: // drawIndex (indices copied into the command buffer)
        ScanForDraw(*dcb, before, after, 3, u32(args[1]), 0);
        return;
    case 0x10741b0: // drawIndexAuto
        ScanForDraw(*dcb, before, after, 1, u32(args[1]), 0);
        return;
    case 0x1074360: // drawIndex
        ScanForDraw(*dcb, before, after, 2, u32(args[1]), args[2]);
        return;
    case 0x1074420: // drawIndexOffset
        ScanForDraw(*dcb, before, after, 4, 0, 0);
        return;

    // setVsShader/updateVsShader(dcb, vs_regs, modifier): the driver's PGM_LO/HI/RSRC1/RSRC2.
    case 0x1075480:
    case 0x10754f0:
        RecordVsShader(dcb->state, reinterpret_cast<const u32*>(args[1]), u32(args[2]));
        return;

    // User data: pointer (the 64-bit value itself), V# (4 dwords), T# (8), S# (4).
    case 0x1076390: {
        const u32 values[2] = {u32(args[3]), u32(args[3] >> 32)};
        RecordUserData(*dcb, u32(args[1]), u32(args[2]), values, 2);
        return;
    }
    case 0x10761a0:
        RecordUserData(*dcb, u32(args[1]), u32(args[2]),
                       reinterpret_cast<const u32*>(args[3]), 4);
        return;
    case 0x1076240:
        RecordUserData(*dcb, u32(args[1]), u32(args[2]),
                       reinterpret_cast<const u32*>(args[3]), 8);
        return;
    case 0x10762f0:
        RecordUserData(*dcb, u32(args[1]), u32(args[2]),
                       reinterpret_cast<const u32*>(args[3]), 4);
        return;

    case 0x10738b0: { // setRenderTarget(slot, target)
        const u32 slot = u32(args[1]);
        if (slot >= 8) {
            return;
        }
        const auto* target = reinterpret_cast<const u32*>(args[2]);
        if (target != nullptr && target[0] != 0) {
            for (u32 i = 0; i < kColorRegs; ++i) {
                WriteContext(dcb->state, kColorBase + slot * kColorStride + i, target[i]);
            }
        } else {
            // The API only clears CB_COLORn_CMASK for an empty target; the other words stay.
            WriteContext(dcb->state, kColorBase + slot * kColorStride + 4, 0);
        }
        return;
    }
    case 0x10739b0: { // setDepthRenderTarget(target)
        const auto* target = reinterpret_cast<const u32*>(args[1]);
        const bool present = target != nullptr &&
                             (target[3] != 0 || ((target[6] >> 11) & 0x7FF) != 0);
        if (!present) {
            WriteContext(dcb->state, 0xA010, 0);
            WriteContext(dcb->state, 0xA011, 0);
            return;
        }
        for (u32 i = 0; i < 8; ++i) {
            WriteContext(dcb->state, 0xA010 + i, target[i]);
        }
        WriteContext(dcb->state, 0xA00F, target[11]);
        WriteContext(dcb->state, 0xA002, target[8]);
        WriteContext(dcb->state, 0xA005, target[9]);
        WriteContext(dcb->state, 0xA2AF, target[10]);
        return;
    }

    case 0x1073090: // setBlendControl(slot, value)
        WriteContext(dcb->state, 0xA1E0 + (u32(args[1]) & 7), u32(args[2]) & 0xFFFF1FFFu);
        return;
    case 0x1073320: { // setCbControl(mode, value)
        const u32 value = ((u32(args[2]) << 16) & 0xFF0000u) | ((u32(args[1]) << 4) & 0x70u);
        WriteContext(dcb->state, 0xA202, value);
        return;
    }
    case 0x10733a0: // setDepthStencilControl(value)
        WriteContext(dcb->state, 0xA200, u32(args[1]) & 0xC07007FFu);
        return;
    case 0x10734c0: // setDepthStencilDisable()
        WriteContext(dcb->state, 0xA200, 0);
        return;
    case 0x1072fd0: // setRenderTargetMask(mask)
        WriteContext(dcb->state, 0xA08E, u32(args[1]));
        return;
    case 0x1073fe0: // setPrimitiveType(type)
        WriteUconfig(dcb->state, 0xC242, u32(args[1]) & 0x3Fu);
        return;
    case 0x1075370: // setNumInstances(count)
        WriteUconfig(dcb->state, 0xC24D, u32(args[1]));
        return;
    case 0x1076790: { // setScreenScissor(left, top, right, bottom)
        const u32 tl = (u32(args[1]) & 0xFFFFu) | ((u32(args[2]) & 0xFFFFu) << 16);
        const u32 br = (u32(args[3]) & 0xFFFFu) | ((u32(args[4]) & 0xFFFFu) << 16);
        WriteContext(dcb->state, 0xA00C, tl);
        WriteContext(dcb->state, 0xA00D, br);
        return;
    }
    case 0x10765e0: { // setViewport(index, scale/offset, z range)
        if (u32(args[1]) != 0 || args[2] == 0 || args[3] == 0) {
            return;
        }
        const auto* first = reinterpret_cast<const u32*>(args[2]);
        const auto* second = reinterpret_cast<const u32*>(args[3]);
        WriteContext(dcb->state, 0xA10F, first[0]);
        WriteContext(dcb->state, 0xA110, second[0]);
        WriteContext(dcb->state, 0xA111, first[1]);
        WriteContext(dcb->state, 0xA112, second[1]);
        WriteContext(dcb->state, 0xA113, first[2]);
        WriteContext(dcb->state, 0xA114, second[2]);
        return;
    }
    default:
        return;
    }
    }();
    dcb->last_end = after;
}

void CheckIndex(Group group, const State& state, u32 index, const u32* regs, u64 packet, u32 op,
                bool& all) {
    if (!state.Has(index)) {
        return;
    }
    const u32 expected = state.value[index];
    const u32 actual = regs[TrackedWord(index)];
    group_stats[group].checks.fetch_add(1, std::memory_order_relaxed);
    if (expected != actual) {
        group_stats[group].mismatches.fetch_add(1, std::memory_order_relaxed);
        if (api_cb[index].load(std::memory_order_relaxed) !=
            compare_cb.load(std::memory_order_relaxed)) {
            group_stats[group].other_cb.fetch_add(1, std::memory_order_relaxed);
        }
        RecordCause(group, index);
        NoteExample(group, packet, op, index, expected, actual);
        all = false;
    }
}

void CheckRange(Group group, const State& state, u32 first, u32 last, const u32* regs, u64 packet,
                u32 op, bool& all) {
    for (u32 index = first; index < last; ++index) {
        CheckIndex(group, state, index, regs, packet, op, all);
    }
}

void CheckDrawArgs(const Snapshot& snapshot, const u32* words, u64 packet, bool& all) {
    const u32 op = snapshot.op;
    if (snapshot.kind == 1 && op == 0x2D) { // drawIndexAuto: body[0] is the index count
        const u32 expected = snapshot.api_count;
        const u32 actual = words[1];
        group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
        if (expected != actual) {
            group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
            NoteExample(GDrawArgs, packet, op, 0xFFFFFFFFu, expected, actual);
            all = false;
        }
        return;
    }
    if ((snapshot.kind == 2 || snapshot.kind == 3) && op == 0x27) { // DRAW_INDEX_2
        const u32 expected_count = snapshot.api_count;
        const u32 actual_count = words[1];
        group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
        if (expected_count != actual_count) {
            group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
            NoteExample(GDrawArgs, packet, op, 0xFFFFFFFEu, expected_count, actual_count);
            all = false;
        }
        if (snapshot.kind == 2) {
            const u64 expected_addr = snapshot.api_addr & ~u64(1);
            const u64 actual_addr = u64(words[2]) | (u64(words[3]) << 32);
            group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
            if (expected_addr != actual_addr) {
                group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
                NoteExample(GDrawArgs, packet, op, 0xFFFFFFFDu, u32(expected_addr),
                            u32(actual_addr));
                all = false;
            }
        }
    }
}

} // namespace

bool Enabled() {
    return enabled.load(std::memory_order_relaxed);
}

void Init(unsigned char* image, std::uint64_t size) {
    if (!bb_env_on("BB_GNM_SHADOW")) {
        return;
    }
    snapshots = std::make_unique<Snapshot[]>(kSnapshotCount);
    user_data_valid = false;
    // setPointerInUserData reads a 16-entry u16 table of SPI_SHADER_USER_DATA bases. It is an
    // argument of the API call, not PM4: read its address once from the wrapper's own code.
    if (image != nullptr && size > 0x1076390 + 0x60) {
        const u8* fn = image + 0x1076390;
        for (u32 i = 0; i + 7 <= 0x60; ++i) {
            if (fn[i] == 0x48 && fn[i + 1] == 0x8D && fn[i + 2] == 0x35) {
                std::int32_t displacement = 0;
                std::memcpy(&displacement, fn + i + 3, sizeof(displacement));
                const auto* table = fn + i + 7 + displacement;
                if (table >= image && table + sizeof(user_data_base) <= image + size) {
                    std::memcpy(user_data_base, table, sizeof(user_data_base));
                    user_data_valid = true;
                }
                break;
            }
        }
    }
    enabled.store(true, std::memory_order_release);
}

bool WantsOffset(std::uint64_t offset) {
    switch (offset) {
    case 0x10740a0:
    case 0x10741b0:
    case 0x1074360:
    case 0x1074420:
    case 0x1075480:
    case 0x10754f0:
    case 0x10760c0:
    case 0x1076420:
    case 0x1076390:
    case 0x10761a0:
    case 0x1076240:
    case 0x10762f0:
    case 0x10738b0:
    case 0x10739b0:
    case 0x1073090:
    case 0x1073320:
    case 0x10733a0:
    case 0x10734c0:
    case 0x1072fd0:
    case 0x1073fe0:
    case 0x1075370:
    case 0x1076790:
    case 0x10765e0:
        return true;
    default:
        return false;
    }
}

void RecordCall(std::uint64_t offset, std::uint64_t cb, const std::uint64_t* args,
                std::uint64_t before, std::uint64_t after) {
    if (!enabled.load(std::memory_order_relaxed)) {
        return;
    }
    RecordCallImpl(offset, cb, args, before, after);
}

void CompareDraw(std::uint64_t packet, std::uint32_t op, const std::uint32_t* words,
                 const std::uint32_t* reg_array) {
    if (!enabled.load(std::memory_order_relaxed) || words == nullptr) {
        return;
    }
    const u32 header = words[0];
    if ((header >> 30) != 3) {
        return;
    }
    const u32 count = ((header >> 16) & 0x3FFF) + 2;
    pm4_draws.fetch_add(1, std::memory_order_relaxed);
    Snapshot snapshot;
    if (!FindSnapshot(packet, PacketHash(words, count), snapshot)) {
        unmatched_pm4.fetch_add(1, std::memory_order_relaxed);
        unmatched_by_op[op & 0xFF].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    compared.fetch_add(1, std::memory_order_relaxed);
    compare_cb.store(snapshot.cb, std::memory_order_relaxed);
    bool all = true;
    const State& state = snapshot.state;
    // The shader block: SPI_SHADER_PGM_LO/HI/RSRC1/2 and USER_DATA_0..15 of each stage.
    for (u32 index : {0u, 1u, 2u, 3u, 20u, 21u, 22u, 23u}) {
        CheckIndex(GProgram, state, index, reg_array, packet, op, all);
    }
    for (u32 index = 4; index < 20; ++index) {
        CheckIndex(GUserData, state, index, reg_array, packet, op, all);
    }
    for (u32 index = 24; index < 40; ++index) {
        CheckIndex(GUserData, state, index, reg_array, packet, op, all);
    }
    CheckRange(GColor, state, IColor, IDepth, reg_array, packet, op, all);
    CheckRange(GDepth, state, IDepth, IBlend, reg_array, packet, op, all);
    CheckRange(GBlend, state, IBlend, IDepthControl, reg_array, packet, op, all);
    CheckRange(GDepthControl, state, IDepthControl, IColorControl, reg_array, packet, op, all);
    CheckRange(GColorControl, state, IColorControl, IScissor, reg_array, packet, op, all);
    CheckRange(GScissor, state, IScissor, ITargetMask, reg_array, packet, op, all);
    CheckRange(GTargetMask, state, ITargetMask, IPrimitive, reg_array, packet, op, all);
    CheckRange(GPrimitive, state, IPrimitive, IInstances, reg_array, packet, op, all);
    CheckRange(GInstances, state, IInstances, IViewport, reg_array, packet, op, all);
    CheckRange(GViewport, state, IViewport, ITracked, reg_array, packet, op, all);
    CheckDrawArgs(snapshot, words, packet, all);
    if (all) {
        full_match.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteRegisterPacket(std::uint32_t first_reg, std::uint32_t count, std::uint64_t packet) {
    if (!enabled.load(std::memory_order_relaxed)) {
        return;
    }
    const u32 writer = BbGnmHooks::WriterOffset(packet);
    for (u32 k = 0; k < count; ++k) {
        const int index = TrackedIndex(first_reg + k);
        if (index >= 0) {
            reg_writer[index].store(writer, std::memory_order_relaxed);
        }
    }
}

void NoteHookCost(std::uint64_t cycles) {
    hook_cycles.fetch_add(cycles, std::memory_order_relaxed);
    hook_samples.fetch_add(1, std::memory_order_relaxed);
}

void Report(double tsc_hz) {
    if (!enabled.load(std::memory_order_relaxed)) {
        return;
    }
    const u64 draws = api_draws.exchange(0);
    const u64 no_packet = api_draws_no_packet.exchange(0);
    const u64 never = api_draws_never_compared.exchange(0);
    const u64 cycles = hook_cycles.exchange(0);
    const u64 samples = hook_samples.exchange(0);
    const u64 pm4 = pm4_draws.exchange(0);
    const u64 cmp = compared.exchange(0);
    const u64 full = full_match.exchange(0);
    const u64 unmatched = unmatched_pm4.exchange(0);
    const u64 ud_ok = user_data_applied.exchange(0);
    const u64 ud_bad = user_data_rejected.exchange(0);

    const double percent = cmp ? 100.0 * double(full) / double(cmp) : 0.0;
    std::printf("Gnm shadow: %llu direct draws from the API, %llu PM4 direct draws, "
                "%llu compared, %.2f%% full match; %llu PM4 draws without a snapshot\n",
                (unsigned long long)draws, (unsigned long long)pm4, (unsigned long long)cmp,
                percent, (unsigned long long)unmatched);
    if (no_packet || never) {
        std::printf("  API draws without a draw packet in the call: %llu; snapshots overwritten "
                    "before the GPU thread saw them: %llu\n",
                    (unsigned long long)no_packet, (unsigned long long)never);
    }
    if (samples != 0 && tsc_hz > 0.0) {
        const double ns = double(cycles) / double(samples) / tsc_hz * 1.0e9;
        const double per_draw = draws ? double(cycles) * 16.0 / double(draws) / tsc_hz * 1.0e6
                                      : 0.0;
        std::printf("  hook cost: %.1f ns per sampled call (1 in 16; %llu samples), "
                    "%.3f us per API draw\n",
                    ns, (unsigned long long)samples, per_draw);
    } else {
        std::printf("  hook cost: not measured yet\n");
    }
    if (ud_ok || ud_bad) {
        std::printf("  user data by slot: %llu applied, %llu with an unknown register\n",
                    (unsigned long long)ud_ok, (unsigned long long)ud_bad);
    }

    struct Row {
        Group group;
        u64 mismatches;
        u64 checks;
    };
    // On the heap: GCC 16 folds std::sort's insertion-sort threshold into a 16-element
    // subscript on a 13-element stack array, which -Werror turns into a false positive.
    const auto rows = std::make_unique<Row[]>(GCount);
    u32 row_count = 0;
    for (u32 group = 0; group < GCount; ++group) {
        const u64 checks = group_stats[group].checks.exchange(0);
        const u64 mismatches = group_stats[group].mismatches.exchange(0);
        if (mismatches != 0) {
            rows[row_count++] = {Group(group), mismatches, checks};
        }
    }
    std::sort(rows.get(), rows.get() + row_count,
              [](const Row& a, const Row& b) { return a.mismatches > b.mismatches; });
    for (u32 i = 0; i < row_count && i < 5; ++i) {
        const Row& row = rows[i];
        const double bad = row.checks ? 100.0 * double(row.mismatches) / double(row.checks) : 0.0;
        Example& example = examples[row.group];
        std::printf("  %s: %llu of %llu words differ (%.1f%%)", GroupName[row.group],
                    (unsigned long long)row.mismatches, (unsigned long long)row.checks, bad);
        if (example.has.exchange(0) != 0) {
            std::printf("; e.g. draw %#llx op 0x%02x index 0x%x: state %#x, PM4 %#x, "
                        "API %#x on cb %#llx (draw cb %#llx)",
                        (unsigned long long)example.packet.load(), example.op.load(),
                        example.index.load(), example.expected.load(), example.actual.load(),
                        example.api_writer.load(), (unsigned long long)example.api_cb.load(),
                        (unsigned long long)example.draw_cb.load());
        }
        std::printf("\n");
        if (const u64 other = group_stats[row.group].other_cb.exchange(0)) {
            std::printf("    %llu mismatches last written on another command buffer\n",
                        (unsigned long long)other);
        }
        // Which writer of the register in the submitted stream explains the difference.
        struct CauseRow {
            u32 writer;
            u64 count;
        };
        CauseRow cause_rows[kCauseSlots];
        u32 cause_count = 0;
        for (u32 slot = 0; slot < kCauseSlots; ++slot) {
            const u64 count = causes[row.group][slot].count.exchange(0, std::memory_order_relaxed);
            if (count != 0) {
                cause_rows[cause_count++] = {
                    causes[row.group][slot].writer.load(std::memory_order_relaxed), count};
            }
        }
        std::sort(cause_rows, cause_rows + cause_count,
                  [](const CauseRow& a, const CauseRow& b) { return a.count > b.count; });
        for (u32 k = 0; k < cause_count && k < 3; ++k) {
            const u32 writer = cause_rows[k].writer;
            const double share = row.mismatches
                                     ? 100.0 * double(cause_rows[k].count) / double(row.mismatches)
                                     : 0.0;
            std::printf("    %5.1f%% ", share);
            if (writer == 0) {
                std::printf("inline/CE/no API packet\n");
            } else if (writer == kWriterChanged) {
                std::printf("packet changed after the call\n");
            } else {
                std::printf("0x%07x %s\n", writer, WantsOffset(writer) ? "(hooked)" : "(not hooked)");
            }
        }
        const u64 not_hooked = why[row.group][0].exchange(0, std::memory_order_relaxed);
        const u64 hooked = why[row.group][1].exchange(0, std::memory_order_relaxed);
        const u64 inline_ce = why[row.group][2].exchange(0, std::memory_order_relaxed);
        if (not_hooked || hooked || inline_ce) {
            std::printf("    by cause: hooked rule %llu, not hooked %llu, inline/CE %llu\n",
                        (unsigned long long)hooked, (unsigned long long)not_hooked,
                        (unsigned long long)inline_ce);
        }
    }
    if (const u64 folds = fold_packets.exchange(0); folds != 0) {
        std::printf("  stream fold: %llu packets applied, %llu ranges stopped early\n",
                    (unsigned long long)folds,
                    (unsigned long long)fold_stops.exchange(0));
        for (u32 reason = 0; reason < 3; ++reason) {
            struct OpRow {
                u32 op;
                u64 count;
            };
            OpRow ops[256];
            u32 op_count = 0;
            for (u32 op = 0; op < 256; ++op) {
                const u64 count = fold_stop_kind[reason][op].exchange(0);
                if (count != 0) {
                    ops[op_count++] = {op, count};
                }
            }
            std::sort(ops, ops + op_count,
                      [](const OpRow& a, const OpRow& b) { return a.count > b.count; });
            for (u32 k = 0; k < op_count && k < 3; ++k) {
                std::printf("    stopped (%u) at %s 0x%02x: %llu\n", reason,
                            reason == 1 && ops[k].op == 0xFF ? "not type 3" : "op", ops[k].op,
                            (unsigned long long)ops[k].count);
            }
        }
    }
    for (u32 group = 0; group < GCount; ++group) {
        examples[group].has.store(0, std::memory_order_relaxed);
        group_stats[group].other_cb.store(0, std::memory_order_relaxed);
        for (u32 slot = 0; slot < kCauseSlots; ++slot) {
            causes[group][slot].count.store(0, std::memory_order_relaxed);
        }
        why[group][0].store(0, std::memory_order_relaxed);
        why[group][1].store(0, std::memory_order_relaxed);
        why[group][2].store(0, std::memory_order_relaxed);
    }
    if (unmatched != 0) {
        struct OpRow {
            u32 op;
            u64 count;
        };
        OpRow ops[256];
        u32 op_count = 0;
        for (u32 op = 0; op < 256; ++op) {
            if (const u64 count = unmatched_by_op[op].exchange(0)) {
                ops[op_count++] = {op, count};
            }
        }
        std::sort(ops, ops + op_count,
                  [](const OpRow& a, const OpRow& b) { return a.count > b.count; });
        for (u32 i = 0; i < op_count && i < 5; ++i) {
            std::printf("  no API snapshot: opcode 0x%02x, %llu draws\n", ops[i].op,
                        (unsigned long long)ops[i].count);
        }
    }
    std::fflush(stdout);
}

#if defined(BB_GNM_STATE_TEST)
namespace Test {
void Reset() {
    snapshots = std::make_unique<Snapshot[]>(kSnapshotCount);
    for (DcbState& dcb : dcbs) {
        dcb.used.store(0, std::memory_order_relaxed);
        dcb.cb = 0;
        dcb.last_end = 0;
        dcb.fill_pending = false;
        dcb.state.Clear();
    }
    for (u32 i = 0; i < 16; ++i) {
        user_data_base[i] = 0x2C08;
    }
    user_data_valid = true;
    api_draws.store(0);
    api_draws_no_packet.store(0);
    api_draws_never_compared.store(0);
    pm4_draws.store(0);
    compared.store(0);
    full_match.store(0);
    unmatched_pm4.store(0);
    user_data_applied.store(0);
    user_data_rejected.store(0);
    for (auto& count : unmatched_by_op) {
        count.store(0);
    }
    for (GroupStat& stat : group_stats) {
        stat.checks.store(0);
        stat.mismatches.store(0);
    }
    for (Example& example : examples) {
        example.has.store(0);
    }
    for (auto& writer : reg_writer) {
        writer.store(0);
    }
    for (auto& group : causes) {
        for (CauseStat& cause : group) {
            cause.writer.store(0);
            cause.count.store(0);
        }
    }
    for (auto& group : why) {
        for (auto& count : group) {
            count.store(0);
        }
    }
}
void SetEnabled(bool value) {
    enabled.store(value);
}
void SetUserDataTable(const std::uint16_t* base) {
    std::memcpy(user_data_base, base, sizeof(user_data_base));
    user_data_valid = true;
}
std::uint64_t Compared() {
    return compared.load();
}
std::uint64_t FullMatch() {
    return full_match.load();
}
std::uint64_t Mismatches(unsigned group) {
    return group < GCount ? group_stats[group].mismatches.load() : 0;
}
} // namespace Test
#endif

} // namespace BbGnmShadow
