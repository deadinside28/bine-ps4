// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "gnm_lib/bbport_gnm_admit_contracts.h"

#include <sys/mman.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <csetjmp>
#include <cstring>
#include <mutex>

#include "cp/cp_packets.h"
#include "cp/cp_pm4.h"
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "shader/v2/plan/plan.h"

namespace BbGnmAdmitContracts {

namespace Detail {
std::atomic<int> g_mode{-1};
} // namespace Detail

namespace {

constexpr u64 kAddrMask = 0xFFFFFFFFFFFFull;

// -1 = read env, 0 = force off, 1 = force on.
std::atomic<int> g_test_override{-1};

/// Guest-memory reads of the game thread run under the runtime's fault recovery: an address the
/// guest already freed is a skipped preparation, never a crash.
template <typename F>
bool Guarded(F&& body) noexcept {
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

/// Whether every page of [address, address + bytes) is mapped. The fault recovery above only
/// exists in the running runtime; this keeps a garbage pointer (a mismatched libGnm ABI, a unit
/// test) from ever reaching the read. A page found mapped is remembered per thread: a mapping
/// that disappears later is the fault recovery's job.
std::atomic<u64> g_mapping_generation{0};

[[nodiscard]] bool GuestRangeMapped(u64 address, u64 bytes) noexcept {
    constexpr u64 kPage = 4096;
    if (bytes == 0) {
        return true;
    }
    if (address < 0x10000 || address >= BinePs4::ChunkEpoch::Limit ||
        bytes > BinePs4::ChunkEpoch::Limit - address) {
        return false;
    }
    const u64 first = address / kPage;
    const u64 last = (address + bytes - 1) / kPage;
    constexpr u32 kCacheSlots = 32;
    static thread_local std::array<u64, kCacheSlots> known{};
    static thread_local u64 known_generation = 0;
    const u64 generation = g_mapping_generation.load(std::memory_order_acquire);
    if (known_generation != generation) {
        known.fill(0); // a mapping went away since this thread looked
        known_generation = generation;
    }
    for (u64 page = first; page <= last; ++page) {
        u64& slot = known[(page * 0x9E3779B97F4A7C15ull) >> 59];
        if (slot == page + 1) {
            continue;
        }
#ifdef _WIN32
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(reinterpret_cast<const void*>(page * kPage), &mbi, sizeof(mbi)) == 0 ||
            mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0) {
            return false;
        }
#else
        unsigned char vec = 0;
        if (::mincore(reinterpret_cast<void*>(page * kPage), kPage, &vec) != 0) {
            return false;
        }
#endif
        slot = page + 1;
    }
    return true;
}

[[nodiscard]] bool ReadGuest(u64 address, void* dst, std::size_t bytes) noexcept {
    if ((address & 3u) != 0 || !GuestRangeMapped(address, bytes)) {
        return false;
    }
    return Guarded([&] { std::memcpy(dst, reinterpret_cast<const void*>(address), bytes); });
}

// ---- 1. Lock-free CbAlloc slice table + GPU-write taint ---------------------------------------
//
// Each CbAlloc entry fits in a single 64-bit atomic word:
//   bits [63:56] (8 bits):  arena epoch the slice was recorded in (1..255; 0 = empty)
//   bits [55:28] (28 bits): 4 KiB page number (slice_begin >> 12); guest VA is below 2^40
//   bits [27:18] (10 bits): dword offset within that 4 KiB page ((slice_begin & 0xFFF) >> 2)
//   bits [17:0]  (18 bits): slice length in whole dwords (bytes >> 2, 1..262143 => up to ~1 MiB)
// A slice spanning multiple 4 KiB pages (up to kMaxSpanPages) inserts the same packed descriptor
// into each covered page's 8-way set so any sub-range lookup hashes `address >> 12` in O(1).
//
// Lifetime: an entry is live in the epoch it was recorded in and the next one. The epoch moves at
// the GPU's frame boundary (the guest reuses command-buffer memory only after the GPU retired the
// frame that read it) and when a mapping disappears, so a reused address never keeps answering
// "one-shot" for memory the allocation no longer describes.

constexpr u32 kCbSets = 8192;
constexpr u32 kCbWays = 8;
constexpr u32 kMaxSpanPages = 16;
constexpr u32 kMaxEpoch = 255;

struct CbSet {
    std::array<std::atomic<u64>, kCbWays> slots{};
    std::atomic<u32> clock{0};
};

CbSet* CbTable() noexcept {
    static CbSet* const table = new CbSet[kCbSets]();
    return table;
}

std::atomic<u32> g_epoch{1};

[[nodiscard]] u32 PrevEpoch(u32 epoch) noexcept {
    return epoch <= 1 ? kMaxEpoch : epoch - 1u;
}

[[nodiscard]] bool EpochLive(u32 entry_epoch, u32 now) noexcept {
    return entry_epoch != 0 && (entry_epoch == now || entry_epoch == PrevEpoch(now));
}

[[nodiscard]] u32 HashPage(u64 page) noexcept {
    u64 h = page * 0x9E3779B97F4A7C15ull;
    h ^= h >> 31;
    return static_cast<u32>(h) & (kCbSets - 1u);
}

[[nodiscard]] u64 PackSlice(u32 epoch, u64 begin, u32 len_dwords) noexcept {
    const u64 page = (begin & kAddrMask) >> 12;
    const u64 off_dw = (begin >> 2) & 0x3FFull;
    return (u64(epoch) << 56) | ((page & 0xFFFFFFFull) << 28) | (off_dw << 18) |
           (u64(len_dwords) & 0x3FFFFull);
}

[[nodiscard]] u32 EpochOfWord(u64 word) noexcept {
    return static_cast<u32>(word >> 56);
}

void UnpackSlice(u64 word, u64& out_begin, u64& out_end) noexcept {
    const u64 len_dw = word & 0x3FFFFull;
    if (len_dw == 0) {
        out_begin = 0;
        out_end = 0;
        return;
    }
    const u64 off_dw = (word >> 18) & 0x3FFull;
    const u64 page = (word >> 28) & 0xFFFFFFFull;
    out_begin = (page << 12) | (off_dw << 2);
    out_end = out_begin + (len_dw << 2);
}

/// Removes `word` from the set of every page it covers: a slice that a newer one overlaps must
/// not keep vouching for the pages the newer one does not reach.
void EraseCbEntryEverywhere(u64 word) noexcept {
    u64 b = 0;
    u64 e = 0;
    UnpackSlice(word, b, e);
    if (e <= b) {
        return;
    }
    for (u64 page = b >> 12; page <= ((e - 1) >> 12); ++page) {
        CbSet& set = CbTable()[HashPage(page)];
        for (auto& slot : set.slots) {
            u64 expected = word;
            slot.compare_exchange_strong(expected, 0, std::memory_order_relaxed);
        }
    }
}

void InsertCbPageEntry(u64 query_page, u64 packed, u64 begin, u64 end) noexcept {
    const u32 epoch = EpochOfWord(packed);
    const u32 now = g_epoch.load(std::memory_order_acquire);
    CbSet& set = CbTable()[HashPage(query_page)];
    u32 stale = kCbWays;
    u32 stored = kCbWays;
    for (u32 w = 0; w < kCbWays; ++w) {
        const u64 cur = set.slots[w].load(std::memory_order_relaxed);
        if (cur == packed) {
            return;
        }
        if (cur == 0) {
            continue;
        }
        if (!EpochLive(EpochOfWord(cur), now)) {
            if (stale == kCbWays) {
                stale = w;
            }
            continue;
        }
        u64 cur_b = 0;
        u64 cur_e = 0;
        UnpackSlice(cur, cur_b, cur_e);
        if (cur_b < end && begin < cur_e) {
            // Every overlapped entry goes, not only the first one found.
            EraseCbEntryEverywhere(cur);
            if (stored == kCbWays) {
                set.slots[w].store(packed, std::memory_order_release);
                stored = w;
            }
        }
    }
    for (u32 w = 0; w < kCbWays && stored == kCbWays; ++w) {
        u64 expected = 0;
        if (set.slots[w].compare_exchange_strong(expected, packed, std::memory_order_release,
                                                 std::memory_order_relaxed)) {
            stored = w;
        }
    }
    if (stored == kCbWays && stale != kCbWays) {
        set.slots[stale].store(packed, std::memory_order_release);
        stored = stale;
    }
    if (stored == kCbWays) {
        const u32 victim = set.clock.fetch_add(1, std::memory_order_relaxed) & (kCbWays - 1u);
        set.slots[victim].store(packed, std::memory_order_release);
        stored = victim;
    }
    // The epoch is only eight bits wide: if it ran a full lap while this thread was inserting,
    // the word could look live again much later. Take it back.
    if (!EpochLive(epoch, g_epoch.load(std::memory_order_acquire))) {
        u64 expected = packed;
        set.slots[stored].compare_exchange_strong(expected, 0, std::memory_order_relaxed);
    }
}

[[nodiscard]] bool LookupCbSlice(u64 address, u64 size) noexcept {
    const u64 end = address + size;
    const u32 now = g_epoch.load(std::memory_order_acquire);
    const CbSet& set = CbTable()[HashPage(address >> 12)];
    for (u32 w = 0; w < kCbWays; ++w) {
        const u64 word = set.slots[w].load(std::memory_order_acquire);
        if (word == 0 || !EpochLive(EpochOfWord(word), now)) {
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

void ClearCbTable() noexcept {
    CbSet* const cb = CbTable();
    for (u32 i = 0; i < kCbSets; ++i) {
        for (auto& s : cb[i].slots) {
            s.store(0, std::memory_order_relaxed);
        }
        cb[i].clock.store(0, std::memory_order_relaxed);
    }
}

// GPU command-write taint: one bit per 4 KiB page of the guest address space the memory layer
// can name (2^40 bytes => 2^28 pages => 32 MiB of lazily faulted bitmap). Exact: there is no
// eviction and no overflow, so a tainted page can never be forgotten. Bits are only ever set
// (until a unit test resets them). If the bitmap cannot be mapped every query answers "tainted".
constexpr u64 kTaintPageCount = BinePs4::ChunkEpoch::Limit >> 12;
constexpr u64 kTaintWords = kTaintPageCount / 64;
constexpr u64 kMaxTaintQueryWords = u64{1} << 16;

std::atomic<bool> g_any_gpu_taint{false};

std::atomic<u64>* TaintBits() noexcept {
    static std::atomic<u64>* const bits = [] {
        void* mem = ::mmap(nullptr, kTaintWords * sizeof(u64), PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        return mem == MAP_FAILED ? nullptr : static_cast<std::atomic<u64>*>(mem);
    }();
    return bits;
}

[[nodiscard]] u64 PageMask(u64 word, u64 first_page, u64 last_page) noexcept {
    const u64 lo = word == (first_page >> 6) ? (first_page & 63u) : 0;
    const u64 hi = word == (last_page >> 6) ? (last_page & 63u) : 63;
    const u64 count = hi - lo + 1;
    return (count == 64 ? ~u64{0} : ((u64{1} << count) - 1u)) << lo;
}

void MarkGpuTaint(u64 address, u64 bytes) noexcept {
    std::atomic<u64>* const bits = TaintBits();
    if (bits != nullptr) {
        const u64 first_page = address >> 12;
        const u64 last_page = (address + bytes - 1) >> 12;
        for (u64 word = first_page >> 6; word <= (last_page >> 6); ++word) {
            bits[word].fetch_or(PageMask(word, first_page, last_page),
                                std::memory_order_release);
        }
    }
    // The bits first: a reader that sees the flag finds them.
    g_any_gpu_taint.store(true, std::memory_order_release);
    // The taint is visible before the write it announces can be.
    std::atomic_thread_fence(std::memory_order_release);
}

[[nodiscard]] bool HasGpuTaint(u64 address, u64 size) noexcept {
    if (!g_any_gpu_taint.load(std::memory_order_acquire) || size == 0) {
        return false;
    }
    const std::atomic<u64>* const bits = TaintBits();
    if (bits == nullptr || address >= BinePs4::ChunkEpoch::Limit) {
        return true;
    }
    if (size > BinePs4::ChunkEpoch::Limit - address) {
        size = BinePs4::ChunkEpoch::Limit - address;
    }
    const u64 first_page = address >> 12;
    const u64 last_page = (address + size - 1) >> 12;
    if ((last_page >> 6) - (first_page >> 6) > kMaxTaintQueryWords) {
        return true;
    }
    for (u64 word = first_page >> 6; word <= (last_page >> 6); ++word) {
        if ((bits[word].load(std::memory_order_acquire) &
             PageMask(word, first_page, last_page)) != 0) {
            return true;
        }
    }
    return false;
}

std::atomic<u64> g_cb_arena_hits{0};
std::atomic<u64> g_cb_arena_outside{0};
std::atomic<u64> g_ccb_dumps_noted{0};
std::atomic<u64> g_ccb_walks_incomplete{0};

// ---- 2. Paired CCB pre-scan (called in submission order) --------------------------------------

/// What the walk needs to remember between submissions: the constant engine's destination base
/// (IT_SET_BASE index 2), which lives as long as the command processor does.
struct CcbShadowState {
    std::mutex mutex;
    u64 ce_dst_base = 0;
    bool base_known = true;
};

CcbShadowState& CcbState() noexcept {
    static CcbShadowState* const st = new CcbShadowState();
    return *st;
}

constexpr u32 kMaxPendingDumps = 256;
constexpr int kMaxCcbDepth = 8;

struct CcbDump {
    u64 va = 0;
    u32 bytes = 0;
};

/// One walk's private view: committed to the shared state only when the whole CCB parsed.
struct CcbWalk {
    u64 ce_dst_base = 0;
    bool base_known = true;
    u32 dump_count = 0;
    std::array<CcbDump, kMaxPendingDumps> dumps{};
};

bool WalkCcbRange(CcbWalk& walk, const u32* begin, const u32* end, int depth) noexcept {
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
        // The constant engine ignores the predicate bit; so does this walk.
        const BbCp::Header header{header_raw};
        const u32 body_words = header.BodyWords();
        if (u64(end - at) < 1ull + body_words) {
            return false;
        }
        const u32* const body = at + 1;
        const u32 opcode = static_cast<u32>(header.Opcode());
        switch (opcode) {
        case static_cast<u32>(BbCp::Op::Nop):
        case static_cast<u32>(BbCp::Op::WriteConstRam):
        case static_cast<u32>(BbCp::Op::IncrementCeCounter):
        case static_cast<u32>(BbCp::Op::WaitOnDeCounterDiff):
            break;
        case static_cast<u32>(BbCp::Op::SetBase): {
            if (body_words >= 3) {
                const auto set = BbCp::SetBase::From(body);
                if (set.Index() == 2u) {
                    walk.ce_dst_base = set.Address() & ~u64(3);
                    walk.base_known = true;
                }
            }
            break;
        }
        case static_cast<u32>(BbCp::Op::DumpConstRam):
        case static_cast<u32>(BbCp::Op::DumpConstRamOffset): {
            const bool by_offset = opcode == static_cast<u32>(BbCp::Op::DumpConstRamOffset);
            if (body_words < (by_offset ? 3u : 4u) || (by_offset && !walk.base_known)) {
                return false;
            }
            const u32 dump_bytes = BbCp::ConstRam::DumpBytes(body);
            const u64 dst_va =
                (by_offset ? walk.ce_dst_base + u64(body[2]) : BbCp::ConstRam::DumpAddress(body)) &
                kAddrMask;
            if (dump_bytes == 0) {
                break;
            }
            if (walk.dump_count < kMaxPendingDumps) {
                walk.dumps[walk.dump_count++] = CcbDump{dst_va, dump_bytes};
            } else {
                // Past the pending list: taint right away. Tainting is monotone and only ever
                // makes admission more conservative, so doing it for a walk that later fails to
                // parse costs nothing but a refused draw.
                BinePs4::Ready()->note_ce_dump(dst_va, nullptr, dump_bytes);
                g_ccb_dumps_noted.fetch_add(1, std::memory_order_relaxed);
            }
            break;
        }
        case static_cast<u32>(BbCp::Op::IndirectBufferConst): {
            if (body_words < 3 || depth >= kMaxCcbDepth) {
                return false;
            }
            const auto ib = BbCp::IndirectBuffer::From(body);
            const u32* const ib_ptr = ib.Address();
            const u32 ib_dwords = ib.Dwords();
            if (reinterpret_cast<u64>(ib_ptr) < 0x10000 || ib_dwords == 0 ||
                ib_dwords > (1u << 20) ||
                !GuestRangeMapped(reinterpret_cast<u64>(ib_ptr), u64(ib_dwords) * 4)) {
                return false;
            }
            bool child_ok = false;
            if (!Guarded([&] {
                    child_ok = WalkCcbRange(walk, ib_ptr, ib_ptr + ib_dwords, depth + 1);
                }) ||
                !child_ok) {
                return false;
            }
            if (ib.Chain()) {
                return true; // the rest of this buffer never runs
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
//
// Every field a reader looks at is a relaxed atomic bracketed by the sequence word (a seqlock
// whose payload is atomic, so a reader racing the single writer is not a data race): the reader
// takes the sequence (acquire), reads the payload (relaxed), fences (acquire) and takes the
// sequence again; the writer claims the slot by making the sequence odd, writes the payload
// (relaxed) and publishes the next even sequence (release).

constexpr u32 kPrewarmImageSlots = 1024;
constexpr u32 kPrewarmSamplerSlots = 256;

struct PrewarmImageSlot {
    std::atomic<u64> seq{0};
    std::array<std::atomic<u32>, 8> words{};
    std::atomic<u32> spec_no_degamma{0};
    std::atomic<u32> spec_degamma{0};
    /// kind_no_degamma | kind_degamma << 8 | matched_mask << 16 | null_mask << 24; the masks use
    /// bit0 for !degamma and bit1 for degamma.
    std::atomic<u32> meta{0};
};

struct PrewarmSamplerSlot {
    std::atomic<u64> seq{0};
    std::array<std::atomic<u32>, 4> words{};
    std::atomic<u32> spec_key{0};
    std::atomic<u32> flags{0}; ///< bit0 matched, bit1 is_null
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

struct ImageSnapshot {
    std::array<u32, 8> words{};
    u32 spec_no_degamma = 0;
    u32 spec_degamma = 0;
    u32 meta = 0;
};

struct SamplerSnapshot {
    std::array<u32, 4> words{};
    u32 spec_key = 0;
    u32 flags = 0;
};

/// A consistent copy of the slot, or false (empty, being written, or rewritten while read).
[[nodiscard]] bool ReadImageSlot(const PrewarmImageSlot& slot, ImageSnapshot& out) noexcept {
    const u64 s1 = slot.seq.load(std::memory_order_acquire);
    if (s1 == 0 || (s1 & 1ull) != 0) {
        return false;
    }
    for (u32 i = 0; i < 8; ++i) {
        out.words[i] = slot.words[i].load(std::memory_order_relaxed);
    }
    out.spec_no_degamma = slot.spec_no_degamma.load(std::memory_order_relaxed);
    out.spec_degamma = slot.spec_degamma.load(std::memory_order_relaxed);
    out.meta = slot.meta.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    return slot.seq.load(std::memory_order_relaxed) == s1;
}

[[nodiscard]] bool ReadSamplerSlot(const PrewarmSamplerSlot& slot, SamplerSnapshot& out) noexcept {
    const u64 s1 = slot.seq.load(std::memory_order_acquire);
    if (s1 == 0 || (s1 & 1ull) != 0) {
        return false;
    }
    for (u32 i = 0; i < 4; ++i) {
        out.words[i] = slot.words[i].load(std::memory_order_relaxed);
    }
    out.spec_key = slot.spec_key.load(std::memory_order_relaxed);
    out.flags = slot.flags.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    return slot.seq.load(std::memory_order_relaxed) == s1;
}

std::atomic<u64> g_prewarm_image_hits{0};
std::atomic<u64> g_prewarm_sampler_hits{0};

} // namespace

namespace Detail {

bool ResolveEnabled() noexcept {
    const int override_mode = g_test_override.load(std::memory_order_acquire);
    int mode = override_mode;
    if (mode < 0) {
        static const bool env_on = bb_env_on("BB_GNM_LIB_ADMIT_CONTRACTS") != 0;
        mode = env_on ? 1 : 0;
    }
    g_mode.store(mode, std::memory_order_relaxed);
    return mode != 0;
}

void NoteCbAllocSliceImpl(u64 address, u32 bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    // The slice starts where the call put it and is never widened: an unaligned start is not
    // kept, and a length that is not whole dwords loses its tail instead of gaining bytes.
    const u64 begin = address & kAddrMask;
    const u32 len_dw = bytes >> 2;
    if ((begin & 3u) != 0 || begin < 0x10000 || len_dw == 0 || len_dw > 0x3FFFFu ||
        begin >= BinePs4::ChunkEpoch::Limit || u64(len_dw) * 4 > BinePs4::ChunkEpoch::Limit - begin) {
        return;
    }
    const u64 end = begin + u64(len_dw) * 4;
    const u64 first_page = begin >> 12;
    const u64 last_page = (end - 1) >> 12;
    if (last_page - first_page >= kMaxSpanPages) {
        return;
    }
    const u64 packed = PackSlice(g_epoch.load(std::memory_order_acquire), begin, len_dw);
    for (u64 p = first_page; p <= last_page; ++p) {
        InsertCbPageEntry(p, packed, begin, end);
    }
}

void NoteGpuCommandWriteImpl(u64 address, u64 bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    const u64 begin = address & kAddrMask;
    if (begin >= BinePs4::ChunkEpoch::Limit) {
        // Not an address the memory layer names; nothing one-shot can overlap it either.
        return;
    }
    MarkGpuTaint(begin, std::min<u64>(bytes, BinePs4::ChunkEpoch::Limit - begin));
}

bool IsOneShotCbRangeImpl(u64 dcb_lo, u64 dcb_hi, u64 ib_lo, u64 ib_hi, u64 address,
                          u64 size) noexcept {
    if (size == 0) {
        return false;
    }
    address &= kAddrMask;
    if (address >= BinePs4::ChunkEpoch::Limit || size > BinePs4::ChunkEpoch::Limit - address) {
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
    if (BinePs4::Ready()->touches_ce_range(address, size) != 0) {
        return false;
    }
    return true;
}

void AdvanceEpochImpl() noexcept {
    u32 now = g_epoch.load(std::memory_order_relaxed);
    u32 next = 0;
    do {
        next = now >= kMaxEpoch ? 1u : now + 1u;
    } while (!g_epoch.compare_exchange_weak(now, next, std::memory_order_acq_rel,
                                            std::memory_order_relaxed));
    if (next == 1) {
        // The epoch ran a full lap: nothing older than the previous epoch is live, and the lap's
        // leftovers must not look live again.
        ClearCbTable();
    }
}

void PrewarmImageFromGuestImpl(u64 sharp_ptr) noexcept {
    std::array<u32, 8> words{};
    if (ReadGuest(sharp_ptr, words.data(), sizeof(words))) {
        PrewarmImageWords(words);
    }
}

void PrewarmSamplerFromGuestImpl(u64 sharp_ptr) noexcept {
    std::array<u32, 4> words{};
    if (ReadGuest(sharp_ptr, words.data(), sizeof(words))) {
        PrewarmSamplerWords(words);
    }
}

} // namespace Detail

void SetEnabledForTest(int mode) noexcept {
    g_test_override.store(mode, std::memory_order_release);
    Detail::g_mode.store(mode, std::memory_order_release); // -1 = resolve again
}

void ResetForTest() noexcept {
    ClearCbTable();
    g_epoch.store(1, std::memory_order_relaxed);
    if (std::atomic<u64>* const bits = TaintBits(); bits != nullptr) {
        ::madvise(bits, kTaintWords * sizeof(u64), MADV_DONTNEED);
    }
    g_any_gpu_taint.store(false, std::memory_order_relaxed);
    g_cb_arena_hits.store(0, std::memory_order_relaxed);
    g_cb_arena_outside.store(0, std::memory_order_relaxed);
    g_ccb_dumps_noted.store(0, std::memory_order_relaxed);
    g_ccb_walks_incomplete.store(0, std::memory_order_relaxed);
    g_prewarm_image_hits.store(0, std::memory_order_relaxed);
    g_prewarm_sampler_hits.store(0, std::memory_order_relaxed);
    g_mapping_generation.fetch_add(1, std::memory_order_acq_rel);
    {
        CcbShadowState& st = CcbState();
        std::scoped_lock lock{st.mutex};
        st.ce_dst_base = 0;
        st.base_known = true;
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

bool OneShotRangesClean(const OneShotRanges& ranges) noexcept {
    // The reads the ranges justified are over; a GPU write that raced them tainted first.
    std::atomic_thread_fence(std::memory_order_acquire);
    for (u32 i = 0; i < ranges.count; ++i) {
        const u64 begin = OneShotRanges::Begin(ranges.packed[i]);
        const u64 size = OneShotRanges::Size(ranges.packed[i]);
        if (HasGpuTaint(begin, size) || BinePs4::Ready()->touches_ce_range(begin, size) != 0) {
            return false;
        }
    }
    return true;
}

void NoteAddressSpaceChanged() noexcept {
    if (!Enabled()) {
        return;
    }
    g_mapping_generation.fetch_add(1, std::memory_order_acq_rel);
    // Two steps leave no recorded epoch live.
    Detail::AdvanceEpochImpl();
    Detail::AdvanceEpochImpl();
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

bool IsCcbBaseKnown() noexcept {
    CcbShadowState& st = CcbState();
    std::scoped_lock lock{st.mutex};
    return st.base_known;
}

bool CommitPredecodedCcb(u64 final_ce_dst_base, std::span<const CeDumpRange> dumps) noexcept {
    if (!Enabled()) {
        return false;
    }
    {
        CcbShadowState& st = CcbState();
        std::scoped_lock lock{st.mutex};
        st.ce_dst_base = final_ce_dst_base & kAddrMask;
        st.base_known = true;
    }
    for (const CeDumpRange& d : dumps) {
        if (d.bytes != 0) {
            BinePs4::Ready()->note_ce_dump(d.va & kAddrMask, nullptr, d.bytes);
        }
    }
    g_ccb_dumps_noted.fetch_add(dumps.size(), std::memory_order_relaxed);
    return true;
}

void NoteIncompletePairedCcb() noexcept {
    if (!Enabled()) {
        return;
    }
    {
        CcbShadowState& st = CcbState();
        std::scoped_lock lock{st.mutex};
        st.base_known = false;
    }
    g_ccb_walks_incomplete.fetch_add(1, std::memory_order_relaxed);
}

bool ObservePairedCcb(std::span<const u32> ccb) noexcept {
    if (!Enabled() || ccb.empty()) {
        return false;
    }
    CcbShadowState& st = CcbState();
    std::scoped_lock lock{st.mutex};
    CcbWalk walk;
    walk.ce_dst_base = st.ce_dst_base;
    walk.base_known = st.base_known;
    if (!WalkCcbRange(walk, ccb.data(), ccb.data() + ccb.size(), 0)) {
        // The constant engine will execute what this walk could not follow; the base it ends
        // with is unknown until a later complete walk sets it again.
        st.base_known = false;
        g_ccb_walks_incomplete.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    st.ce_dst_base = walk.ce_dst_base;
    st.base_known = walk.base_known;
    for (u32 i = 0; i < walk.dump_count; ++i) {
        BinePs4::Ready()->note_ce_dump(walk.dumps[i].va, nullptr, walk.dumps[i].bytes);
    }
    g_ccb_dumps_noted.fetch_add(walk.dump_count, std::memory_order_relaxed);
    return true;
}

void InvalidateCcbState() noexcept {
    CcbShadowState& st = CcbState();
    std::scoped_lock lock{st.mutex};
    st.base_known = false;
}

u64 CcbDumpsNoted() noexcept {
    return g_ccb_dumps_noted.load(std::memory_order_relaxed);
}

u64 CcbWalksIncomplete() noexcept {
    return g_ccb_walks_incomplete.load(std::memory_order_relaxed);
}

void PrewarmImageWords(const std::array<u32, 8>& words) noexcept {
    if (!Enabled()) {
        return;
    }
    PrewarmImageSlot& slot = ImagePrewarmTable()[HashImageWords(words)];
    ImageSnapshot snap;
    if (ReadImageSlot(slot, snap) && snap.words == words) {
        return;
    }
    constexpr u16 kSampleUsage = static_cast<u16>(GcnV2::Plan::UsageSample);
    u32 spec0 = 0;
    u8 kind0 = 0;
    int32_t null0_i = 0;
    const bool ok0 = BinePs4::Ready()->match_ready_image_slot(
                         words.data(), kSampleUsage, 0, &spec0, &kind0, &null0_i, nullptr, 0) != 0;
    const bool null0 = (null0_i != 0);
    u32 spec1 = 0;
    u8 kind1 = 0;
    int32_t null1_i = 0;
    const bool ok1 = BinePs4::Ready()->match_ready_image_slot(
                         words.data(), kSampleUsage, 1, &spec1, &kind1, &null1_i, nullptr, 0) != 0;
    const bool null1 = (null1_i != 0);
    u64 expected = slot.seq.load(std::memory_order_relaxed) & ~1ull;
    if (!slot.seq.compare_exchange_strong(expected, expected + 1ull, std::memory_order_acq_rel,
                                          std::memory_order_relaxed)) {
        return; // another game thread is updating this cache slot; skip lock-free
    }
    for (u32 i = 0; i < 8; ++i) {
        slot.words[i].store(words[i], std::memory_order_relaxed);
    }
    slot.spec_no_degamma.store(spec0, std::memory_order_relaxed);
    slot.spec_degamma.store(spec1, std::memory_order_relaxed);
    slot.meta.store(u32(kind0) | (u32(kind1) << 8) | ((ok0 ? 1u : 0u) << 16) |
                        ((ok1 ? 2u : 0u) << 16) | ((null0 ? 1u : 0u) << 24) |
                        ((null1 ? 2u : 0u) << 24),
                    std::memory_order_relaxed);
    slot.seq.store(expected + 2ull, std::memory_order_release);
}

void PrewarmSamplerWords(const std::array<u32, 4>& words) noexcept {
    if (!Enabled()) {
        return;
    }
    PrewarmSamplerSlot& slot = SamplerPrewarmTable()[HashSamplerWords(words)];
    SamplerSnapshot snap;
    if (ReadSamplerSlot(slot, snap) && snap.words == words) {
        return;
    }
    constexpr u16 kSampleUsage = static_cast<u16>(GcnV2::Plan::UsageSample);
    u32 spec = 0;
    int32_t null_i = 0;
    const bool ok = BinePs4::Ready()->match_ready_sampler_slot(
                        words.data(), kSampleUsage, 0u, &spec, &null_i, 0) != 0;
    const bool is_null = (null_i != 0);
    u64 expected = slot.seq.load(std::memory_order_relaxed) & ~1ull;
    if (!slot.seq.compare_exchange_strong(expected, expected + 1ull, std::memory_order_acq_rel,
                                          std::memory_order_relaxed)) {
        return;
    }
    for (u32 i = 0; i < 4; ++i) {
        slot.words[i].store(words[i], std::memory_order_relaxed);
    }
    slot.spec_key.store(spec, std::memory_order_relaxed);
    slot.flags.store((ok ? 1u : 0u) | (is_null ? 2u : 0u), std::memory_order_relaxed);
    slot.seq.store(expected + 2ull, std::memory_order_release);
}

bool LookupPrewarmedImage(const std::array<u32, 8>& words, u32 usage, bool force_degamma,
                          BbResources::ReadyValues::ImageValue& out) noexcept {
    if (!Enabled() || usage != u32(GcnV2::Plan::UsageSample)) {
        return false;
    }
    ImageSnapshot snap;
    if (!ReadImageSlot(ImagePrewarmTable()[HashImageWords(words)], snap) || snap.words != words) {
        return false;
    }
    const u32 shift = force_degamma ? 1u : 0u;
    out = BbResources::ReadyValues::ImageValue{};
    out.spec_key = force_degamma ? snap.spec_degamma : snap.spec_no_degamma;
    out.bindless_kind = static_cast<u8>((snap.meta >> (shift * 8u)) & 0xFFu);
    out.matched = ((snap.meta >> 16) & (1u << shift)) != 0;
    out.is_null = ((snap.meta >> 24) & (1u << shift)) != 0;
    g_prewarm_image_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool LookupPrewarmedSampler(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                            BbResources::ReadyValues::SamplerValue& out) noexcept {
    if (!Enabled() || usage != u32(GcnV2::Plan::UsageSample) || sampler_edits != 0) {
        return false;
    }
    SamplerSnapshot snap;
    if (!ReadSamplerSlot(SamplerPrewarmTable()[HashSamplerWords(words)], snap) ||
        snap.words != words) {
        return false;
    }
    out = BbResources::ReadyValues::SamplerValue{};
    out.spec_key = snap.spec_key;
    out.matched = (snap.flags & 1u) != 0;
    out.is_null = (snap.flags & 2u) != 0;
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
