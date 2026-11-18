// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "gnm_lib/bbport_gnm_admit_contracts.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <vector>

#include "cp/cp_packets.h"
#include "cp/cp_pm4.h"
#include "memory/chunk_epoch.h"
#include "render/shader_v2.h"
#include "render/v2_ready.h"
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "shader/v2/plan/plan.h"
#include "shim/bb_env.h"

namespace BbGnmAdmitContracts {
namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u64 kAddrMask = 0xFFFFFFFFFFFFull;

// -1 = read env, 0 = force off, 1 = force on.
std::atomic<int> g_test_override{-1};

bool EnvEnabled() noexcept {
    static const bool on = bb_env_on("BB_GNM_LIB_ADMIT_CONTRACTS") != 0;
    return on;
}

// ---- 1. Lock-free CbAlloc slice table + GPU-write taint table ---------------------------------
//
// Each CbAlloc entry fits in a single 64-bit atomic word:
//   bits [63:28] (36 bits): 4 KiB page number (slice_begin >> 12), covering 48-bit canonical VA
//   bits [27:18] (10 bits): dword offset within that 4 KiB page ((slice_begin & 0xFFF) >> 2)
//   bits [17:0]  (18 bits): slice length in dwords ((bytes + 3) >> 2, 1..262143 => up to ~1 MiB;
//                           0 means empty slot)
// A slice spanning multiple 4 KiB pages (up to kMaxSpanPages) inserts the same packed descriptor
// into each covered page's 8-way set so any sub-range lookup hashes `address >> 12` in O(1).

constexpr u32 kCbSets = 8192;
constexpr u32 kCbWays = 8;
constexpr u32 kMaxSpanPages = 16;

struct CbSet {
    std::array<std::atomic<u64>, kCbWays> slots{};
    std::atomic<u32> clock{0};
};

CbSet* CbTable() noexcept {
    static CbSet* const table = new CbSet[kCbSets]();
    return table;
}

[[nodiscard]] u32 HashPage(u64 page) noexcept {
    u64 h = page * 0x9E3779B97F4A7C15ull;
    h ^= h >> 31;
    return static_cast<u32>(h) & (kCbSets - 1u);
}

[[nodiscard]] u64 PackSlice(u64 begin, u32 len_dwords) noexcept {
    const u64 page = (begin & kAddrMask) >> 12;
    const u64 off_dw = (begin >> 2) & 0x3FFull;
    return (page << 28) | (off_dw << 18) | (u64(len_dwords) & 0x3FFFFull);
}

void UnpackSlice(u64 word, u64& out_begin, u64& out_end) noexcept {
    const u64 len_dw = word & 0x3FFFFull;
    if (len_dw == 0) {
        out_begin = 0;
        out_end = 0;
        return;
    }
    const u64 off_dw = (word >> 18) & 0x3FFull;
    const u64 page = word >> 28;
    out_begin = (page << 12) | (off_dw << 2);
    out_end = out_begin + (len_dw << 2);
}

void InsertCbPageEntry(u64 query_page, u64 packed, u64 begin, u64 end) noexcept {
    CbSet& set = CbTable()[HashPage(query_page)];
    for (u32 w = 0; w < kCbWays; ++w) {
        const u64 cur = set.slots[w].load(std::memory_order_relaxed);
        if (cur == packed) {
            return;
        }
        if (cur != 0) {
            u64 cur_b = 0;
            u64 cur_e = 0;
            UnpackSlice(cur, cur_b, cur_e);
            if (cur_b < end && begin < cur_e) {
                set.slots[w].store(packed, std::memory_order_release);
                return;
            }
        }
    }
    for (u32 w = 0; w < kCbWays; ++w) {
        u64 expected = 0;
        if (set.slots[w].compare_exchange_strong(expected, packed, std::memory_order_release,
                                                 std::memory_order_relaxed)) {
            return;
        }
    }
    const u32 victim = set.clock.fetch_add(1, std::memory_order_relaxed) & (kCbWays - 1u);
    set.slots[victim].store(packed, std::memory_order_release);
}

[[nodiscard]] bool LookupCbSlice(u64 address, u64 size) noexcept {
    const u64 end = address + size;
    const CbSet& set = CbTable()[HashPage(address >> 12)];
    for (u32 w = 0; w < kCbWays; ++w) {
        const u64 word = set.slots[w].load(std::memory_order_acquire);
        if (word == 0) {
            continue;
        }
        u64 b = 0;
        u64 e = 0;
        UnpackSlice(word, b, e);
        if (address >= b && end <= e) {
            return true;
        }
    }
    return false;
}

// GPU command-write taint set (4 KiB page tags for rare WRITE_DATA / DMA_DATA / COPY_DATA into
// guest memory; lock-free open-addressed 8-way set so IsOneShotCbRange stays O(1)).
constexpr u32 kGpuTaintSets = 2048;
constexpr u32 kGpuTaintWays = 8;

struct GpuTaintSet {
    std::array<std::atomic<u64>, kGpuTaintWays> pages{};
    std::atomic<u32> clock{0};
};

std::atomic<bool> g_any_gpu_taint{false};

GpuTaintSet* GpuTaintTable() noexcept {
    static GpuTaintSet* const table = new GpuTaintSet[kGpuTaintSets]();
    return table;
}

[[nodiscard]] u32 HashTaintPage(u64 page) noexcept {
    u64 h = (page ^ 0x517CC1B727220A95ull) * 0x9E3779B97F4A7C15ull;
    return static_cast<u32>(h >> 32) & (kGpuTaintSets - 1u);
}

void MarkGpuTaintPage(u64 page) noexcept {
    const u64 tag = page + 1ull;
    GpuTaintSet& set = GpuTaintTable()[HashTaintPage(page)];
    for (u32 w = 0; w < kGpuTaintWays; ++w) {
        if (set.pages[w].load(std::memory_order_relaxed) == tag) {
            return;
        }
    }
    for (u32 w = 0; w < kGpuTaintWays; ++w) {
        u64 expected = 0;
        if (set.pages[w].compare_exchange_strong(expected, tag, std::memory_order_release,
                                                 std::memory_order_relaxed)) {
            g_any_gpu_taint.store(true, std::memory_order_release);
            return;
        }
    }
    const u32 victim = set.clock.fetch_add(1, std::memory_order_relaxed) & (kGpuTaintWays - 1u);
    set.pages[victim].store(tag, std::memory_order_release);
    g_any_gpu_taint.store(true, std::memory_order_release);
}

[[nodiscard]] bool HasGpuTaint(u64 address, u64 size) noexcept {
    if (!g_any_gpu_taint.load(std::memory_order_acquire) || size == 0) {
        return false;
    }
    const u64 first_page = address >> 12;
    const u64 last_page = (address + size - 1) >> 12;
    if (last_page - first_page > 64) {
        return true;
    }
    for (u64 p = first_page; p <= last_page; ++p) {
        const u64 tag = p + 1ull;
        const GpuTaintSet& set = GpuTaintTable()[HashTaintPage(p)];
        for (u32 w = 0; w < kGpuTaintWays; ++w) {
            if (set.pages[w].load(std::memory_order_acquire) == tag) {
                return true;
            }
        }
    }
    return false;
}

std::atomic<u64> g_cb_arena_hits{0};
std::atomic<u64> g_cb_arena_outside{0};
std::atomic<u64> g_ccb_oneshot_dumps{0};
std::atomic<u64> g_ccb_tainted_dumps{0};

// ---- 2. Paired CCB shadow state (called in submission order) ----------------------------------

struct CcbShadowState {
    std::mutex mutex;
    std::array<u8, 48 * 1024> ram{};
    u64 ce_dst_base = 0;
};

CcbShadowState& CcbState() noexcept {
    static CcbShadowState* const st = new CcbShadowState();
    return *st;
}

struct PendingOneShotDump {
    u64 dst_va = 0;
    std::vector<u8> bytes;
};

bool WalkCcbRangeLocked(CcbShadowState& st, const u32* begin, const u32* end, int depth,
                        u64 dcb_lo, u64 dcb_hi, bool& saw_wait_de,
                        std::vector<PendingOneShotDump>& candidates) noexcept {
    const u32* at = begin;
    while (at < end) {
        const u32 header_raw = *at;
        if ((header_raw >> 30) == 2) {
            ++at;
            continue;
        }
        if ((header_raw >> 30) != 3) {
            return false;
        }
        const BbCp::Header header{header_raw};
        const u32 body_words = header.BodyWords();
        if (u64(end - at) < 1ull + body_words) {
            return false;
        }
        const u32* const body = at + 1;
        const u32 opcode = static_cast<u32>(header.Opcode());
        switch (opcode) {
        case static_cast<u32>(BbCp::Op::Nop):
        case static_cast<u32>(BbCp::Op::IncrementCeCounter):
            break;
        case static_cast<u32>(BbCp::Op::WaitOnDeCounterDiff):
            saw_wait_de = true;
            break;
        case static_cast<u32>(BbCp::Op::SetBase): {
            if (body_words >= 3) {
                const auto set = BbCp::SetBase::From(body);
                if (set.Index() == 2u) {
                    st.ce_dst_base = set.Address() & ~u64(3);
                }
            }
            break;
        }
        case static_cast<u32>(BbCp::Op::WriteConstRam): {
            if (body_words >= 2) {
                const u32 offset = BbCp::ConstRam::WriteOffset(body);
                const u32 write_bytes = (body_words - 1u) * sizeof(u32);
                if (offset < st.ram.size()) {
                    const u32 clamped =
                        std::min<u32>(write_bytes, static_cast<u32>(st.ram.size() - offset));
                    std::memcpy(st.ram.data() + offset, body + 1, clamped);
                }
            }
            break;
        }
        case static_cast<u32>(BbCp::Op::DumpConstRam):
        case 0x9Eu: { // IT_DUMP_CONST_RAM_OFFSET
            const u32 needed = opcode == 0x9Eu ? 3u : 4u;
            if (body_words < needed) {
                return false;
            }
            const u32 src_offset = BbCp::ConstRam::DumpOffset(body);
            const u32 dump_bytes = BbCp::ConstRam::DumpBytes(body);
            const u64 dst_va =
                (opcode == 0x9Eu ? (st.ce_dst_base + u64(body[2]))
                                 : BbCp::ConstRam::DumpAddress(body)) &
                kAddrMask;
            if (dump_bytes == 0) {
                break;
            }
            const bool in_cb_oneshot =
                !saw_wait_de && src_offset < st.ram.size() &&
                dump_bytes <= st.ram.size() - src_offset &&
                ((dcb_hi > dcb_lo && dst_va >= dcb_lo && dump_bytes <= dcb_hi - dst_va) ||
                 LookupCbSlice(dst_va, dump_bytes)) &&
                !HasGpuTaint(dst_va, dump_bytes);
            if (in_cb_oneshot) {
                (void)Vulkan::V2Ready::NoteCeDumpContract(dst_va, dump_bytes, true);
                if (!Vulkan::V2Ready::TouchesCeRange(dst_va, dump_bytes) &&
                    candidates.size() < 256) {
                    PendingOneShotDump item;
                    item.dst_va = dst_va;
                    item.bytes.assign(st.ram.data() + src_offset,
                                      st.ram.data() + src_offset + dump_bytes);
                    candidates.push_back(std::move(item));
                } else {
                    g_ccb_tainted_dumps.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                (void)Vulkan::V2Ready::NoteCeDumpContract(dst_va, dump_bytes, false);
                g_ccb_tainted_dumps.fetch_add(1, std::memory_order_relaxed);
            }
            break;
        }
        case static_cast<u32>(BbCp::Op::IndirectBufferConst): {
            if (body_words < 3 || depth >= 2) {
                return false;
            }
            const auto ib = BbCp::IndirectBuffer::From(body);
            const u32* const ib_ptr = ib.Address();
            const u32 ib_dwords = ib.Dwords();
            if (reinterpret_cast<u64>(ib_ptr) < 0x10000 || ib_dwords == 0 ||
                ib_dwords > (1u << 20)) {
                return false;
            }
            if (!WalkCcbRangeLocked(st, ib_ptr, ib_ptr + ib_dwords, depth + 1, dcb_lo, dcb_hi,
                                    saw_wait_de, candidates)) {
                return false;
            }
            if (ib.Chain()) {
                return true;
            }
            break;
        }
        default:
            return false;
        }
        at += 1 + body_words;
    }
    return true;
}

// ---- 3. Lock-free seqlock T#/S# pure derivation cache -----------------------------------------

constexpr u32 kPrewarmImageSlots = 1024;
constexpr u32 kPrewarmSamplerSlots = 256;

struct PrewarmImageSlot {
    std::atomic<u64> seq{0};
    std::array<u32, 8> words{};
    u32 spec_no_degamma = 0;
    u32 spec_degamma = 0;
    u8 kind_no_degamma = 0;
    u8 kind_degamma = 0;
    u8 matched_mask = 0; // bit0: !degamma matched, bit1: degamma matched
    u8 null_mask = 0;    // bit0: !degamma is_null, bit1: degamma is_null
};

struct PrewarmSamplerSlot {
    std::atomic<u64> seq{0};
    std::array<u32, 4> words{};
    u32 spec_key = 0;
    u8 matched = 0;
    u8 is_null = 0;
};

PrewarmImageSlot* ImagePrewarmTable() noexcept {
    static PrewarmImageSlot* const table = new PrewarmImageSlot[kPrewarmImageSlots]();
    return table;
}

PrewarmSamplerSlot* SamplerPrewarmTable() noexcept {
    static PrewarmSamplerSlot* const table = new PrewarmSamplerSlot[kPrewarmSamplerSlots]();
    return table;
}

[[nodiscard]] u32 HashImageWords(const std::array<u32, 8>& w) noexcept {
    u64 h = (u64(w[0]) | (u64(w[1]) << 32)) * 0x9E3779B97F4A7C15ull;
    h ^= (u64(w[2]) | (u64(w[3]) << 32)) * 0xC2B2AE3D27D4EB4Full;
    h ^= (u64(w[4]) | (u64(w[5]) << 32));
    return static_cast<u32>(h ^ (h >> 32)) & (kPrewarmImageSlots - 1u);
}

[[nodiscard]] u32 HashSamplerWords(const std::array<u32, 4>& w) noexcept {
    u64 h = (u64(w[0]) | (u64(w[1]) << 32)) * 0x9E3779B97F4A7C15ull;
    h ^= (u64(w[2]) | (u64(w[3]) << 32)) * 0xC2B2AE3D27D4EB4Full;
    return static_cast<u32>(h ^ (h >> 32)) & (kPrewarmSamplerSlots - 1u);
}

std::atomic<u64> g_prewarm_image_hits{0};
std::atomic<u64> g_prewarm_sampler_hits{0};

} // namespace

bool Enabled() noexcept {
    const int override_mode = g_test_override.load(std::memory_order_relaxed);
    if (override_mode >= 0) {
        return override_mode != 0;
    }
    return EnvEnabled();
}

void SetEnabledForTest(int mode) noexcept {
    g_test_override.store(mode, std::memory_order_release);
}

void ResetForTest() noexcept {
    CbSet* const cb = CbTable();
    for (u32 i = 0; i < kCbSets; ++i) {
        for (auto& s : cb[i].slots) {
            s.store(0, std::memory_order_relaxed);
        }
        cb[i].clock.store(0, std::memory_order_relaxed);
    }
    GpuTaintSet* const gt = GpuTaintTable();
    for (u32 i = 0; i < kGpuTaintSets; ++i) {
        for (auto& p : gt[i].pages) {
            p.store(0, std::memory_order_relaxed);
        }
        gt[i].clock.store(0, std::memory_order_relaxed);
    }
    g_any_gpu_taint.store(false, std::memory_order_relaxed);
    g_cb_arena_hits.store(0, std::memory_order_relaxed);
    g_cb_arena_outside.store(0, std::memory_order_relaxed);
    g_ccb_oneshot_dumps.store(0, std::memory_order_relaxed);
    g_ccb_tainted_dumps.store(0, std::memory_order_relaxed);
    g_prewarm_image_hits.store(0, std::memory_order_relaxed);
    g_prewarm_sampler_hits.store(0, std::memory_order_relaxed);
    {
        CcbShadowState& st = CcbState();
        std::scoped_lock lock{st.mutex};
        st.ram.fill(0);
        st.ce_dst_base = 0;
    }
    PrewarmImageSlot* const img = ImagePrewarmTable();
    for (u32 i = 0; i < kPrewarmImageSlots; ++i) {
        img[i].seq.store(0, std::memory_order_relaxed);
    }
    PrewarmSamplerSlot* const smp = SamplerPrewarmTable();
    for (u32 i = 0; i < kPrewarmSamplerSlots; ++i) {
        smp[i].seq.store(0, std::memory_order_relaxed);
    }
}

void NoteCbAllocSlice(u64 address, u32 bytes) noexcept {
    if (!Enabled() || bytes == 0) {
        return;
    }
    const u64 begin = (address & kAddrMask) & ~u64(3);
    const u32 aligned_bytes = (bytes + 3u) & ~3u;
    const u32 len_dw = aligned_bytes >> 2;
    if (begin < 0x10000 || len_dw == 0 || len_dw > 0x3FFFFu ||
        begin > BbMem::ChunkEpoch::Limit || aligned_bytes > BbMem::ChunkEpoch::Limit - begin) {
        return;
    }
    const u64 end = begin + aligned_bytes;
    const u64 first_page = begin >> 12;
    const u64 last_page = (end - 1) >> 12;
    if (last_page - first_page >= kMaxSpanPages) {
        return;
    }
    const u64 packed = PackSlice(begin, len_dw);
    for (u64 p = first_page; p <= last_page; ++p) {
        InsertCbPageEntry(p, packed, begin, end);
    }
}

void NoteGpuCommandWrite(u64 address, u64 bytes) noexcept {
    if (!Enabled() || bytes == 0) {
        return;
    }
    const u64 begin = address & kAddrMask;
    if (begin >= BbMem::ChunkEpoch::Limit) {
        return;
    }
    const u64 clamped = std::min<u64>(bytes, BbMem::ChunkEpoch::Limit - begin);
    const u64 first_page = begin >> 12;
    const u64 last_page = (begin + clamped - 1) >> 12;
    const u64 cap = std::min<u64>(last_page, first_page + 256);
    for (u64 p = first_page; p <= cap; ++p) {
        MarkGpuTaintPage(p);
    }
}

bool IsOneShotCbRange(u64 dcb_lo, u64 dcb_hi, u64 ib_lo, u64 ib_hi, u64 address,
                      u64 size) noexcept {
    if (!Enabled() || size == 0) {
        return false;
    }
    address &= kAddrMask;
    if (address >= BbMem::ChunkEpoch::Limit || size > BbMem::ChunkEpoch::Limit - address) {
        return false;
    }
    const bool in_dcb = dcb_hi > dcb_lo && address >= dcb_lo && size <= dcb_hi - address;
    const bool in_ib = ib_hi > ib_lo && address >= ib_lo && size <= ib_hi - address;
    if (!in_dcb && !in_ib && !LookupCbSlice(address, size)) {
        return false;
    }
    if (HasGpuTaint(address, size)) {
        return false;
    }
    if (Vulkan::V2Ready::TouchesCeRange(address, size)) {
        return false;
    }
    return true;
}

void NoteCbArenaHit() noexcept {
    g_cb_arena_hits.fetch_add(1, std::memory_order_relaxed);
}

void NoteCbArenaOutside() noexcept {
    g_cb_arena_outside.fetch_add(1, std::memory_order_relaxed);
}

u64 CbArenaHits() noexcept {
    return g_cb_arena_hits.load(std::memory_order_relaxed);
}

u64 CbArenaOutside() noexcept {
    return g_cb_arena_outside.load(std::memory_order_relaxed);
}

bool ObservePairedCcb(std::span<const u32> ccb, u64 dcb_lo, u64 dcb_hi,
                      u8* dcb_copy_bytes) noexcept {
    if (!Enabled() || ccb.empty()) {
        return false;
    }
    dcb_lo &= kAddrMask;
    dcb_hi &= kAddrMask;
    CcbShadowState& st = CcbState();
    std::scoped_lock lock{st.mutex};
    bool saw_wait_de = false;
    std::vector<PendingOneShotDump> candidates;
    const bool complete = WalkCcbRangeLocked(st, ccb.data(), ccb.data() + ccb.size(), 0, dcb_lo,
                                             dcb_hi, saw_wait_de, candidates);
    for (const PendingOneShotDump& item : candidates) {
        if (Vulkan::V2Ready::TouchesCeRange(item.dst_va, item.bytes.size())) {
            // A later dump in the same CCB overwrote an overlapping 64-byte line: keep guest
            // memory untouched until RunConstantEngine executes in stream order, and count it
            // under StageTouchesCe protection.
            g_ccb_tainted_dumps.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        std::memcpy(reinterpret_cast<void*>(item.dst_va), item.bytes.data(), item.bytes.size());
        if (dcb_copy_bytes != nullptr && dcb_hi > dcb_lo && item.dst_va >= dcb_lo &&
            item.bytes.size() <= dcb_hi - item.dst_va) {
            std::memcpy(dcb_copy_bytes + (item.dst_va - dcb_lo), item.bytes.data(),
                        item.bytes.size());
        }
        g_ccb_oneshot_dumps.fetch_add(1, std::memory_order_relaxed);
    }
    return complete;
}

u64 CcbOneShotDumps() noexcept {
    return g_ccb_oneshot_dumps.load(std::memory_order_relaxed);
}

u64 CcbTaintedDumps() noexcept {
    return g_ccb_tainted_dumps.load(std::memory_order_relaxed);
}

void PrewarmImageWords(const std::array<u32, 8>& words) noexcept {
    if (!Enabled()) {
        return;
    }
    PrewarmImageSlot& slot = ImagePrewarmTable()[HashImageWords(words)];
    const u64 s0 = slot.seq.load(std::memory_order_acquire);
    if (s0 != 0 && (s0 & 1ull) == 0 && slot.words == words) {
        if (slot.seq.load(std::memory_order_acquire) == s0) {
            return;
        }
    }
    constexpr u16 kSampleUsage = static_cast<u16>(GcnV2::Plan::UsageSample);
    u32 spec0 = 0;
    u8 kind0 = 0;
    bool null0 = false;
    const bool ok0 =
        Vulkan::ShaderV2::MatchReadyImageSlot(std::span<const u32, 8>{words}, kSampleUsage, false,
                                              spec0, kind0, null0);
    u32 spec1 = 0;
    u8 kind1 = 0;
    bool null1 = false;
    const bool ok1 =
        Vulkan::ShaderV2::MatchReadyImageSlot(std::span<const u32, 8>{words}, kSampleUsage, true,
                                              spec1, kind1, null1);
    u64 expected = s0 & ~1ull;
    if (!slot.seq.compare_exchange_strong(expected, expected + 1ull, std::memory_order_acq_rel,
                                          std::memory_order_relaxed)) {
        return; // another game thread is updating this cache slot; skip lock-free
    }
    slot.words = words;
    slot.spec_no_degamma = spec0;
    slot.spec_degamma = spec1;
    slot.kind_no_degamma = kind0;
    slot.kind_degamma = kind1;
    slot.matched_mask = static_cast<u8>((ok0 ? 1u : 0u) | (ok1 ? 2u : 0u));
    slot.null_mask = static_cast<u8>((null0 ? 1u : 0u) | (null1 ? 2u : 0u));
    slot.seq.store(expected + 2ull, std::memory_order_release);
}

void PrewarmSamplerWords(const std::array<u32, 4>& words) noexcept {
    if (!Enabled()) {
        return;
    }
    PrewarmSamplerSlot& slot = SamplerPrewarmTable()[HashSamplerWords(words)];
    const u64 s0 = slot.seq.load(std::memory_order_acquire);
    if (s0 != 0 && (s0 & 1ull) == 0 && slot.words == words) {
        if (slot.seq.load(std::memory_order_acquire) == s0) {
            return;
        }
    }
    constexpr u16 kSampleUsage = static_cast<u16>(GcnV2::Plan::UsageSample);
    u32 spec = 0;
    bool is_null = false;
    const bool ok = Vulkan::ShaderV2::MatchReadySamplerSlot(std::span<const u32, 4>{words},
                                                            kSampleUsage, 0u, spec, is_null);
    u64 expected = s0 & ~1ull;
    if (!slot.seq.compare_exchange_strong(expected, expected + 1ull, std::memory_order_acq_rel,
                                          std::memory_order_relaxed)) {
        return;
    }
    slot.words = words;
    slot.spec_key = spec;
    slot.matched = ok ? 1u : 0u;
    slot.is_null = is_null ? 1u : 0u;
    slot.seq.store(expected + 2ull, std::memory_order_release);
}

void PrewarmImageFromGuest(u64 sharp_ptr) noexcept {
    if (!Enabled() || sharp_ptr < 0x10000 || (sharp_ptr & 3u) != 0) {
        return;
    }
    std::array<u32, 8> words{};
    std::memcpy(words.data(), reinterpret_cast<const void*>(sharp_ptr), sizeof(words));
    PrewarmImageWords(words);
}

void PrewarmSamplerFromGuest(u64 sharp_ptr) noexcept {
    if (!Enabled() || sharp_ptr < 0x10000 || (sharp_ptr & 3u) != 0) {
        return;
    }
    std::array<u32, 4> words{};
    std::memcpy(words.data(), reinterpret_cast<const void*>(sharp_ptr), sizeof(words));
    PrewarmSamplerWords(words);
}

bool LookupPrewarmedImage(const std::array<u32, 8>& words, u32 usage, bool force_degamma,
                          BbResources::ReadyValues::ImageValue& out) noexcept {
    if (!Enabled() || usage != u32(GcnV2::Plan::UsageSample)) {
        return false;
    }
    const PrewarmImageSlot& slot = ImagePrewarmTable()[HashImageWords(words)];
    const u64 s1 = slot.seq.load(std::memory_order_acquire);
    if (s1 == 0 || (s1 & 1ull) != 0) {
        return false;
    }
    const std::array<u32, 8> snap_words = slot.words;
    const u32 spec = force_degamma ? slot.spec_degamma : slot.spec_no_degamma;
    const u8 kind = force_degamma ? slot.kind_degamma : slot.kind_no_degamma;
    const u8 bit = force_degamma ? 2u : 1u;
    const bool matched = (slot.matched_mask & bit) != 0;
    const bool is_null = (slot.null_mask & bit) != 0;
    if (slot.seq.load(std::memory_order_acquire) != s1 || snap_words != words) {
        return false;
    }
    out = BbResources::ReadyValues::ImageValue{};
    out.spec_key = spec;
    out.bindless_kind = kind;
    out.matched = matched;
    out.is_null = is_null;
    g_prewarm_image_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool LookupPrewarmedSampler(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                            BbResources::ReadyValues::SamplerValue& out) noexcept {
    if (!Enabled() || usage != u32(GcnV2::Plan::UsageSample) || sampler_edits != 0) {
        return false;
    }
    const PrewarmSamplerSlot& slot = SamplerPrewarmTable()[HashSamplerWords(words)];
    const u64 s1 = slot.seq.load(std::memory_order_acquire);
    if (s1 == 0 || (s1 & 1ull) != 0) {
        return false;
    }
    const std::array<u32, 4> snap_words = slot.words;
    const u32 spec = slot.spec_key;
    const bool matched = slot.matched != 0;
    const bool is_null = slot.is_null != 0;
    if (slot.seq.load(std::memory_order_acquire) != s1 || snap_words != words) {
        return false;
    }
    out = BbResources::ReadyValues::SamplerValue{};
    out.spec_key = spec;
    out.matched = matched;
    out.is_null = is_null;
    g_prewarm_sampler_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

u64 PrewarmImageHits() noexcept {
    return g_prewarm_image_hits.load(std::memory_order_relaxed);
}

u64 PrewarmSamplerHits() noexcept {
    return g_prewarm_sampler_hits.load(std::memory_order_relaxed);
}

} // namespace BbGnmAdmitContracts
