// SPDX-FileCopyrightText: Copyright 2026 bine-ps4 contributors
// SPDX-License-Identifier: MPL-2.0
// Unit tests for Carbon CPU-overhead slimming:
// 1. Per-thread LibTicketPool + ShadowTicketPool (multithreaded writes, ring wrap, thread-exit
//    auto-drain, one-shot ConsumeLibSetReg, DCB reuse, replay/verify log, on-demand skip).
// 2. Bitwise equivalence of RegsState::Update (normal path, CLEAR_STATE, Accumulate + reset,
//    ignored registers, as_flag ping-pong, polygon_control, ls_hs_config, dynamic topology,
//    MotionPossibleFromRegs) against full reference BlockKey recomputation.
// 3. Exhaustive equivalence of kPassRangeBits / ForEachPassWordInSpan and merged snapshot spans.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace {

using s16 = std::int16_t;
using s32 = std::int32_t;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// ============================================================================
// Part 1: NoteLibSetReg / IsLibSetReg / ConsumeLibSetReg & replay/verify harness
// ============================================================================

struct TicketHarness {
    static constexpr u64 kAddressMask = 0xFFFFFFFFFFFFull;
    static constexpr u32 kLibSets = 131072u;
    static constexpr u32 kLibWays = 4u;
    static constexpr u32 kSlots = 64u;
    static constexpr u32 kRingCap = 1024u;
    static constexpr u32 kRingMask = kRingCap - 1u;

    struct Bucket {
        std::atomic<u64> addrs[kLibWays]{};
        std::atomic<u32> next_way{0};
    };

    struct alignas(64) ThreadSlot {
        std::atomic<bool> in_use{false};
        alignas(64) std::atomic<u64> write_seq{0};
        std::atomic<u64> producer_calls{0};
        alignas(64) std::atomic<u64> read_seq{0};
        std::mutex drain_mutex;
        std::array<std::atomic<u64>, kRingCap> entries{};
    };

    struct LibCall {
        u64 addr = 0;
        bool taken = false;
    };

    struct ScanRecord {
        std::vector<LibCall> lib_calls;
    };

    struct ReplayState {
        const ScanRecord* snapshot = nullptr;
        std::size_t lib_index = 0;
    };

    static Bucket* Buckets() noexcept { static Bucket b[kLibSets]{}; return b; }
    inline static std::array<std::atomic<ThreadSlot*>, kSlots> g_pool{};
    inline static std::atomic<u32> g_slot_bound{0};
    inline static std::atomic<u64> g_lib_set_regs{0};
    inline static std::atomic<bool> g_opt_enabled{true};
    inline static std::atomic<bool> g_on_demand_admit{false};
    inline static std::atomic<bool> g_capture_folds{false};
    inline static std::atomic<int> g_test_wanted{-1};
    inline static constinit thread_local ThreadSlot* tls_slot = nullptr;
    inline static constinit thread_local bool tls_in_scan = false;
    inline static constinit thread_local ScanRecord* tls_log = nullptr;
    inline static constinit thread_local ReplayState* tls_replay = nullptr;

    static u32 Mix32(u64 x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return static_cast<u32>(x);
    }

    static u32 Hash(u64 addr) noexcept {
        return Mix32(addr >> 2) & (kLibSets - 1u);
    }

    static bool TicketsNeeded() noexcept {
        const int forced = g_test_wanted.load(std::memory_order_acquire);
        if (forced >= 0) {
            return forced != 0;
        }
        if (g_on_demand_admit.load(std::memory_order_relaxed) &&
            !g_capture_folds.load(std::memory_order_relaxed)) {
            return false;
        }
        return true;
    }

    static void InsertGlobal(u64 addr, bool count_stat) noexcept {
        Bucket& b = Buckets()[Hash(addr)];
        for (u32 w = 0; w < kLibWays; ++w) {
            if (b.addrs[w].load(std::memory_order_relaxed) == addr) {
                if (count_stat) {
                    g_lib_set_regs.fetch_add(1, std::memory_order_relaxed);
                }
                return;
            }
        }
        const u32 way = b.next_way.fetch_add(1, std::memory_order_relaxed) % kLibWays;
        b.addrs[way].store(addr, std::memory_order_release);
        if (count_stat) {
            g_lib_set_regs.fetch_add(1, std::memory_order_relaxed);
        }
    }

    static void DrainSlot(ThreadSlot& slot) noexcept {
        if (slot.read_seq.load(std::memory_order_acquire) ==
            slot.write_seq.load(std::memory_order_acquire)) {
            return;
        }
        std::scoped_lock lock{slot.drain_mutex};
        u64 r = slot.read_seq.load(std::memory_order_relaxed);
        const u64 w = slot.write_seq.load(std::memory_order_acquire);
        while (r < w) {
            InsertGlobal(slot.entries[r & kRingMask].load(std::memory_order_relaxed), false);
            ++r;
        }
        slot.read_seq.store(w, std::memory_order_release);
    }

    static void FlushAll() noexcept {
        const u32 bound = g_slot_bound.load(std::memory_order_acquire);
        for (u32 i = 0; i < bound; ++i) {
            if (ThreadSlot* s = g_pool[i].load(std::memory_order_acquire)) {
                DrainSlot(*s);
            }
        }
    }

    [[gnu::noinline]] static ThreadSlot* AcquireSlow() noexcept {
        struct ExitGuard {
            ThreadSlot* slot = nullptr;
            ~ExitGuard() {
                if (slot != nullptr) {
                    DrainSlot(*slot);
                    const u64 calls = slot->producer_calls.exchange(0, std::memory_order_relaxed);
                    if (calls != 0) {
                        g_lib_set_regs.fetch_add(calls, std::memory_order_relaxed);
                    }
                    tls_slot = nullptr;
                    slot->in_use.store(false, std::memory_order_release);
                }
            }
        };
        thread_local ExitGuard guard;
        for (u32 i = 0; i < kSlots; ++i) {
            ThreadSlot* s = g_pool[i].load(std::memory_order_acquire);
            if (s == nullptr) {
                auto* fresh = new ThreadSlot{};
                ThreadSlot* exp = nullptr;
                if (g_pool[i].compare_exchange_strong(exp, fresh, std::memory_order_acq_rel,
                                                      std::memory_order_acquire)) {
                    s = fresh;
                    u32 prev = g_slot_bound.load(std::memory_order_relaxed);
                    while (prev < i + 1u &&
                           !g_slot_bound.compare_exchange_weak(
                               prev, i + 1u, std::memory_order_release,
                               std::memory_order_relaxed)) {
                    }
                } else {
                    delete fresh;
                    s = exp;
                }
            }
            if (!s->in_use.exchange(true, std::memory_order_acq_rel)) {
                tls_slot = s;
                guard.slot = s;
                return s;
            }
        }
        return nullptr;
    }

    static void NoteLibSetReg(u64 guest_write_addr) noexcept {
        const u64 addr = guest_write_addr & kAddressMask;
        if (addr == 0) {
            return;
        }
        if (g_opt_enabled.load(std::memory_order_relaxed)) {
            if (!TicketsNeeded()) {
                return;
            }
            ThreadSlot* slot = tls_slot;
            if (slot == nullptr) {
                slot = AcquireSlow();
            }
            if (slot != nullptr) {
                slot->producer_calls.store(
                    slot->producer_calls.load(std::memory_order_relaxed) + 1u,
                    std::memory_order_relaxed);
                const u64 wseq = slot->write_seq.load(std::memory_order_relaxed);
                u64 rseq = slot->read_seq.load(std::memory_order_acquire);
                if (wseq != rseq &&
                    slot->entries[(wseq - 1u) & kRingMask].load(std::memory_order_relaxed) ==
                        addr) {
                    return;
                }
                if (wseq - rseq >= kRingCap) {
                    DrainSlot(*slot);
                    rseq = slot->read_seq.load(std::memory_order_acquire);
                    if (wseq - rseq >= kRingCap) {
                        InsertGlobal(addr, false);
                        return;
                    }
                }
                slot->entries[wseq & kRingMask].store(addr, std::memory_order_relaxed);
                slot->write_seq.store(wseq + 1u, std::memory_order_release);
                return;
            }
        }
        InsertGlobal(addr, true);
    }

    static bool IsLibSetReg(u64 guest_write_addr) noexcept {
        const u64 addr = guest_write_addr & kAddressMask;
        if (addr == 0) {
            return false;
        }
        const Bucket& b = Buckets()[Hash(addr)];
        for (u32 w = 0; w < kLibWays; ++w) {
            if (b.addrs[w].load(std::memory_order_acquire) == addr) {
                return true;
            }
        }
        if (g_opt_enabled.load(std::memory_order_relaxed) &&
            g_slot_bound.load(std::memory_order_acquire) != 0) {
            FlushAll();
            for (u32 w = 0; w < kLibWays; ++w) {
                if (b.addrs[w].load(std::memory_order_acquire) == addr) {
                    return true;
                }
            }
        }
        return false;
    }

    static bool ConsumeLibSetReg(u64 guest_write_addr) noexcept {
        const u64 addr = guest_write_addr & kAddressMask;
        if (addr == 0) {
            return false;
        }
        if (tls_replay != nullptr) {
            ReplayState& rep = *tls_replay;
            if (rep.snapshot != nullptr && rep.lib_index < rep.snapshot->lib_calls.size()) {
                const LibCall& call = rep.snapshot->lib_calls[rep.lib_index++];
                if (call.addr == addr) {
                    return call.taken;
                }
            }
            return false;
        }
        if (!tls_in_scan && g_opt_enabled.load(std::memory_order_relaxed) &&
            g_slot_bound.load(std::memory_order_acquire) != 0) {
            FlushAll();
        }
        Bucket& b = Buckets()[Hash(addr)];
        bool taken = false;
        for (u32 w = 0; w < kLibWays; ++w) {
            if (b.addrs[w].load(std::memory_order_acquire) != addr) {
                continue;
            }
            u64 exp = addr;
            if (b.addrs[w].compare_exchange_strong(exp, 0, std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
                taken = true;
                break;
            }
        }
        if (tls_log != nullptr) {
            tls_log->lib_calls.push_back(LibCall{addr, taken});
        }
        return taken;
    }

    static u64 TotalCalls() noexcept {
        u64 total = g_lib_set_regs.load(std::memory_order_relaxed);
        const u32 bound = g_slot_bound.load(std::memory_order_acquire);
        for (u32 i = 0; i < bound; ++i) {
            if (const ThreadSlot* s = g_pool[i].load(std::memory_order_acquire)) {
                total += s->producer_calls.load(std::memory_order_relaxed);
            }
        }
        return total;
    }

    static void Reset() noexcept {
        FlushAll();
        const u32 bound = g_slot_bound.load(std::memory_order_acquire);
        for (u32 i = 0; i < bound; ++i) {
            if (ThreadSlot* s = g_pool[i].load(std::memory_order_acquire)) {
                s->producer_calls.store(0, std::memory_order_relaxed);
            }
        }
        for (u32 bi = 0; bi < kLibSets; ++bi) { Bucket& b = Buckets()[bi]; {
            for (auto& a : b.addrs) {
                a.store(0, std::memory_order_relaxed);
            }
            b.next_way.store(0, std::memory_order_relaxed);
        }}
        g_lib_set_regs.store(0, std::memory_order_relaxed);
        g_opt_enabled.store(true, std::memory_order_relaxed);
        g_on_demand_admit.store(false, std::memory_order_relaxed);
        g_capture_folds.store(false, std::memory_order_relaxed);
        g_test_wanted.store(-1, std::memory_order_release);
    }
};

void TestLibTicketPoolSingleAndMultithreaded() {
    TicketHarness::Reset();

    // 1. On-demand admit without shadow capture skips ticket writes completely.
    TicketHarness::g_on_demand_admit.store(true);
    TicketHarness::g_capture_folds.store(false);
    TicketHarness::NoteLibSetReg(0x10004000ull);
    Check(!TicketHarness::IsLibSetReg(0x10004000ull), "on_demand_admit skips NoteLibSetReg");
    Check(TicketHarness::TotalCalls() == 0, "skipped NoteLibSetReg does not increment calls");

    // Explicit SetWantedForTest(1) overrides on_demand_admit for unit tests.
    TicketHarness::g_test_wanted.store(1, std::memory_order_release);
    TicketHarness::NoteLibSetReg(0x10004000ull);
    Check(TicketHarness::IsLibSetReg(0x10004000ull), "SetWantedForTest(1) enables tickets");
    Check(TicketHarness::ConsumeLibSetReg(0x10004000ull), "ConsumeLibSetReg takes ticket");
    Check(!TicketHarness::ConsumeLibSetReg(0x10004000ull), "ConsumeLibSetReg is one-shot");

    // 2. Re-publishing the exact same address after ConsumeLibSetReg (DCB ring reuse) must NOT be
    // suppressed as a stale consecutive duplicate.
    TicketHarness::NoteLibSetReg(0x10004000ull);
    Check(TicketHarness::ConsumeLibSetReg(0x10004000ull),
          "re-published DCB address after ConsumeLibSetReg must succeed");
    Check(!TicketHarness::ConsumeLibSetReg(0x10004000ull),
          "second consume after DCB reuse must fail");

    // 3. Duplicate across an intermediate flush (e.g. IsLibSetReg on another address) must coalesce
    // into one ticket and never leave a second phantom copy in the per-thread ring.
    TicketHarness::Reset();
    TicketHarness::NoteLibSetReg(0x20008000ull);
    Check(!TicketHarness::IsLibSetReg(0x20009990ull), "unrelated peek drains slot");
    TicketHarness::NoteLibSetReg(0x20008000ull);
    Check(TicketHarness::ConsumeLibSetReg(0x20008000ull), "coalesced ticket consumed once");
    Check(!TicketHarness::ConsumeLibSetReg(0x20008000ull),
          "duplicate across intermediate flush did not survive one-shot consume");

    // 4. Multithreaded stress: 8 GXWorker threads, each writing 1500 tickets (> kRingCap = 1024,
    // exercising both ring overflow drain and thread-exit RAII SlotExitGuard drain!), followed by
    // submission-time batch scan + ConsumeLibSetReg.
    TicketHarness::Reset();
    constexpr u32 kThreads = 8u;
    constexpr u32 kPerThread = 1500u;
    // Pre-select collision-free addresses (<= 2 per 4-way bucket) so 12,000 tickets never evict a
    // 4-way bucket while exercising ring wrap (> 1024) and thread-exit RAII auto-drain.
    std::vector<u64> all_addrs;
    all_addrs.reserve(kThreads * kPerThread);
    {
        std::vector<u8> bucket_load(TicketHarness::kLibSets, 0);
        u64 cand = 0x30000000ull;
        while (all_addrs.size() < kThreads * kPerThread) {
            const u32 h = TicketHarness::Hash(cand);
            if (bucket_load[h] < 2u) {
                ++bucket_load[h];
                all_addrs.push_back(cand);
            }
            cand += 64u;
        }
    }
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (u32 t = 0; t < kThreads; ++t) {
        workers.emplace_back([t, &all_addrs] {
            const std::size_t off = std::size_t(t) * kPerThread;
            for (u32 i = 0; i < kPerThread; ++i) {
                const u64 addr = all_addrs[off + i];
                TicketHarness::NoteLibSetReg(addr);
                if ((i & 3u) == 0u) {
                    TicketHarness::NoteLibSetReg(addr);
                }
            }
        });
    }
    for (auto& th : workers) {
        th.join();
    }

    const u64 expected_calls = u64(kThreads) * (kPerThread + (kPerThread + 3u) / 4u);
    Check(TicketHarness::TotalCalls() == expected_calls,
          "multithreaded producer_calls + thread-exit flush exact count");

    // Simulate ObserveSubmission scan batch: flush once at start, then consume with tls_in_scan=true.
    TicketHarness::FlushAll();
    TicketHarness::tls_in_scan = true;
    u32 consumed = 0;
    for (const u64 addr : all_addrs) {
        if (TicketHarness::ConsumeLibSetReg(addr)) {
            ++consumed;
        }
        Check(!TicketHarness::ConsumeLibSetReg(addr), "multithreaded ticket one-shot");
    }
    TicketHarness::tls_in_scan = false;
    Check(consumed == kThreads * kPerThread, "all multithreaded tickets delivered and consumed");

    // 5. Replay / verify mode (BB_V2_READY_SCAN_ASYNC=verify): authoritative run logs taken/missed
    // verdicts; subsequent live NoteLibSetReg writes must NOT alter the worker's replay run.
    TicketHarness::Reset();
    TicketHarness::NoteLibSetReg(0x40001000ull);
    TicketHarness::NoteLibSetReg(0x40002000ull);

    TicketHarness::ScanRecord sync_log;
    TicketHarness::tls_log = &sync_log;
    Check(TicketHarness::ConsumeLibSetReg(0x40001000ull), "verify sync call 0 taken");
    Check(!TicketHarness::ConsumeLibSetReg(0x40001000ull), "verify sync call 1 second consume false");
    Check(!TicketHarness::ConsumeLibSetReg(0x40003000ull), "verify sync call 2 missing false");
    Check(TicketHarness::ConsumeLibSetReg(0x40002000ull), "verify sync call 3 taken");
    TicketHarness::tls_log = nullptr;
    Check(sync_log.lib_calls.size() == 4u, "verify sync recorded 4 calls");

    // Mutate live state before replay runs (simulating next submission's hooks racing ahead).
    TicketHarness::NoteLibSetReg(0x40003000ull);

    TicketHarness::ReplayState replay{.snapshot = &sync_log, .lib_index = 0};
    TicketHarness::tls_replay = &replay;
    Check(TicketHarness::ConsumeLibSetReg(0x40001000ull), "verify replay call 0 taken");
    Check(!TicketHarness::ConsumeLibSetReg(0x40001000ull), "verify replay call 1 false");
    Check(!TicketHarness::ConsumeLibSetReg(0x40003000ull),
          "verify replay call 2 stays false despite later live NoteLibSetReg");
    Check(TicketHarness::ConsumeLibSetReg(0x40002000ull), "verify replay call 3 taken");
    Check(!TicketHarness::ConsumeLibSetReg(0x40002000ull), "verify replay past end returns false");
    TicketHarness::tls_replay = nullptr;

    // 6. Rollback flag (=0) exercises direct global path cleanly.
    TicketHarness::Reset();
    TicketHarness::g_opt_enabled.store(false);
    TicketHarness::NoteLibSetReg(0x50001000ull);
    Check(TicketHarness::IsLibSetReg(0x50001000ull), "opt=0 IsLibSetReg works");
    Check(TicketHarness::ConsumeLibSetReg(0x50001000ull), "opt=0 ConsumeLibSetReg works");
    Check(!TicketHarness::ConsumeLibSetReg(0x50001000ull), "opt=0 one-shot works");
}

// ============================================================================
// Part 2: RegsState::Update bitwise equivalence against full BlockKey reference
// ============================================================================

struct MockRegs {
    static constexpr u32 NumRegs = 0xD000u;
    static constexpr u32 BlockWords = 32u;
    static constexpr u32 NumBlocks = NumRegs / BlockWords; // 1664
    static constexpr size_t BitWords = (NumBlocks + 63u) / 64u; // 26

    std::array<u32, NumRegs> reg_array{};

    void SetDefaults() noexcept {
        reg_array.fill(0);
        constexpr u32 ScissorTopLeft = 0x80000000u;
        constexpr u32 ScissorBottomRight = 0x40004000u;
        const u32 One = std::bit_cast<u32>(1.0f);
        reg_array[0xA00D] = ScissorBottomRight;
        reg_array[0xA081] = ScissorTopLeft;
        reg_array[0xA082] = ScissorBottomRight;
        reg_array[0xA083] = 0xdeadbeefu;
        for (u32 rect = 0; rect < 4; ++rect) {
            reg_array[0xA085 + rect * 2] = ScissorBottomRight;
        }
        reg_array[0xA08C] = 0xaa99aaaau;
        reg_array[0xA08E] = 0xdeadbeefu;
        reg_array[0xA08F] = 0xdeadbeefu;
        reg_array[0xA090] = ScissorTopLeft;
        reg_array[0xA091] = ScissorBottomRight;
        for (u32 vp = 0; vp < 16; ++vp) {
            reg_array[0xA094 + vp * 2] = ScissorTopLeft;
            reg_array[0xA095 + vp * 2] = ScissorBottomRight;
            reg_array[0xA0B5 + vp * 2] = One;
        }
        reg_array[0xA0D4] = 0x2a00161au;
        reg_array[0xA1B6] = 0x00000002u;
        reg_array[0xA204] = 0x00090000u;
        reg_array[0xA205] = 0x00000004u;
        reg_array[0xA295] = 0x00000100u;
        reg_array[0xA296] = 0x00000080u;
        reg_array[0xA297] = 0x00000002u;
        reg_array[0xA2AA] = 0x00001000u;
        reg_array[0xA2F7] = 0x00001000u;
        reg_array[0xA2F9] = 0x00000005u;
        for (u32 adj = 0; adj < 4; ++adj) {
            reg_array[0xA2FA + adj] = One;
        }
        reg_array[0xA316] = 0x0000000eu;
        reg_array[0xA317] = 0x00000010u;
    }
};

struct MockDirty {
    std::bitset<MockRegs::NumBlocks> blocks{};
    bool reset = false;

    void Mark(u32 word, u32 count = 1) {
        if (count == 0 || word >= MockRegs::NumRegs) {
            return;
        }
        const u32 last = std::min(word + count, MockRegs::NumRegs) - 1;
        for (u32 b = word / MockRegs::BlockWords; b <= last / MockRegs::BlockWords; ++b) {
            blocks.set(b);
        }
    }
    void Clear() {
        blocks.reset();
        reset = false;
    }
};

struct Key128 {
    u64 low = 0;
    u64 high = 0;
    bool operator==(const Key128&) const = default;
};

// Deterministic 128-bit block hash matching XXH3_128bits_withSeed's interface.
Key128 HashBlock128(const u32* words, std::size_t block) noexcept {
    u64 lo = 0x9E3779B97F4A7C15ull ^ (u64(block + 1) * 0xBF58476D1CE4E5B9ull);
    u64 hi = 0xC2B2AE3D27D4EB4Full ^ (u64(block + 1) * 0x94D049BB133111EBull);
    for (u32 i = 0; i < 32; ++i) {
        u64 v = u64(words[i]) + u64(i) * 0x2545F4914F6CDD1Dull;
        lo ^= v;
        lo *= 0xFF51AFD7ED558CCDull;
        lo ^= lo >> 33;
        hi ^= (v << 17) | (v >> 47);
        hi *= 0xC4CEB9FE1A85EC53ull;
        hi ^= hi >> 31;
    }
    return {lo ^ hi, hi + lo * 3ull};
}

struct MemoHarness {
    static constexpr u32 kStageEnableWord = 0xA2D5u;
    static constexpr u32 kLsHsConfigWord = 0xA2D6u;
    static constexpr u32 kPolygonCtlWord = 0xA205u;
    static constexpr u32 kPrimTypeWord = 0xC242u;
    static constexpr u32 kTargetMaskWord = 0xA08Eu;

    using BlockMask = std::array<u64, MockRegs::BitWords>;

    struct alignas(16) SpecialBlockMask {
        std::array<u32, 32> keep{};
        std::array<u32, 32> flag{};
    };

    inline static bool g_dyn_topo = true;
    inline static bool g_tmask_in_pass = true;
    inline static bool g_motion_external = false;

    std::bitset<MockRegs::NumRegs> ignored{};
    std::bitset<MockRegs::NumRegs> as_flag{};
    std::array<u32, MockRegs::NumBlocks> ignore_masks{};
    std::array<u32, MockRegs::NumBlocks> flag_masks{};
    std::array<s16, MockRegs::NumBlocks> special_block_idx{};
    std::vector<SpecialBlockMask> special_masks;
    BlockMask significant_mask{};
    BlockMask non_default_mask{};
    BlockMask reset_always_mask{};
    std::unique_ptr<u32[]> hashed = std::make_unique<u32[]>(MockRegs::NumRegs);
    std::unique_ptr<u32[]> default_canon = std::make_unique<u32[]>(MockRegs::NumRegs);
    std::unique_ptr<Key128[]> blocks = std::make_unique<Key128[]>(MockRegs::NumBlocks);
    std::unique_ptr<Key128[]> default_blocks = std::make_unique<Key128[]>(MockRegs::NumBlocks);
    std::bitset<MockRegs::NumBlocks> changed{};
    Key128 default_sum{};
    Key128 sum{};
    bool valid = false;
    bool reset_seen = false;
    u64 resets = 0;
    u64 blocks_seen = 0;
    u64 blocks_hashed = 0;

    static u32 CanonicalPrim(u32 raw, bool aux_stages) noexcept {
        if (aux_stages) {
            return raw;
        }
        // Collapse TriangleList(4)/TriangleStrip(6)/PointList(1)/LineList(2) to canonical class.
        if (raw == 6u || raw == 4u || raw == 2u || raw == 1u) {
            return 4u;
        }
        return raw;
    }

    static bool MotionPossible(const MockRegs& r) noexcept {
        if (!g_motion_external) {
            return false;
        }
        // Simplified exact analog of MotionPossibleFromRegs: >=5 bound CBs + Vs-only stage_enable.
        if (r.reg_array[kStageEnableWord] != 0u) {
            return false;
        }
        u32 bound = 0;
        const u32 tmask = r.reg_array[kTargetMaskWord];
        for (u32 cb = 0; cb < 8; ++cb) {
            const u32 base = r.reg_array[0xA318u + cb * 15u];
            if (base != 0u && ((tmask >> (cb * 4u)) & 0xFu) != 0u) {
                ++bound;
            }
        }
        return bound >= 5u;
    }

    MemoHarness() {
        auto ignore_range = [&](u32 first, u32 count) {
            for (u32 w = first; w < first + count; ++w) {
                ignored.set(w);
            }
        };
        // Graphics stage user_data (16 words each) + cs_program (80 words).
        for (u32 st = 0; st < 6; ++st) {
            ignore_range(0x2C0Cu + st * 0x40u, 16u);
        }
        ignore_range(0x2E00u, 80u);
        // Dynamic state ranges matching RegsState::RegsState.
        ignore_range(0xA10Fu, 96u); // viewports (spans full blocks 1289, 1290)
        ignore_range(0xA094u, 64u); // viewport_scissors + viewport_depths (blocks 1285, 1286)
        ignore_range(0xA00Cu, 2u);  // screen_scissor
        ignore_range(0xA105u, 4u);  // blend_constants
        ignore_range(0xA10Bu, 3u);  // stencil_control/ref
        ignore_range(0xA200u, 1u);  // depth_control
        ignore_range(0xA000u, 1u);  // depth_render_control
        ignore_range(0xA1F9u, 2u);  // index_base_address
        ignore_range(0xC24Cu, 2u);  // num_indices, num_instances

        // Target base addresses as_flag + clear words ignored.
        for (u32 cb = 0; cb < 8; ++cb) {
            const u32 base = 0xA318u + cb * 15u;
            as_flag.set(base + 0u); // base_address
            as_flag.set(base + 7u); // cmask_base_address
            as_flag.set(base + 9u); // fmask_base_address
            ignore_range(base + 11u, 2u); // clear_word0..1
        }
        as_flag.set(0xA012u); // z_read_base
        as_flag.set(0xA014u); // z_write_base
        as_flag.set(0xA005u); // depth_htile_data_base

        for (u32 w = 0; w < MockRegs::NumRegs; ++w) {
            const u32 bit = 1u << (w % 32u);
            ignore_masks[w / 32u] |= ignored.test(w) ? bit : 0u;
            flag_masks[w / 32u] |= as_flag.test(w) ? bit : 0u;
        }

        const size_t ls_hs_blk = kLsHsConfigWord / 32u;
        const size_t poly_blk = kPolygonCtlWord / 32u;
        const size_t prim_blk = kPrimTypeWord / 32u;
        const size_t tmask_blk = kTargetMaskWord / 32u;

        for (size_t b = 0; b < MockRegs::NumBlocks; ++b) {
            if (~ignore_masks[b] != 0u) {
                significant_mask[b / 64u] |= u64{1} << (b % 64u);
            }
            const bool special = ignore_masks[b] != 0u || flag_masks[b] != 0u || b == ls_hs_blk ||
                                 b == poly_blk || b == prim_blk || b == tmask_blk;
            if (!special) {
                special_block_idx[b] = -1;
                continue;
            }
            special_block_idx[b] = static_cast<s16>(special_masks.size());
            SpecialBlockMask sm{};
            for (u32 w = 0; w < 32u; ++w) {
                const u32 bit = 1u << w;
                const size_t reg_w = b * 32u + w;
                if ((ignore_masks[b] & bit) != 0u) {
                    sm.keep[w] = 0u;
                    sm.flag[w] = 0u;
                } else if ((flag_masks[b] & bit) != 0u) {
                    sm.keep[w] = 0u;
                    sm.flag[w] = 1u;
                } else if (reg_w == kPolygonCtlWord) {
                    sm.keep[w] = 0x000800F8u;
                    sm.flag[w] = 0u;
                } else {
                    sm.keep[w] = 0xFFFFFFFFu;
                    sm.flag[w] = 0u;
                }
            }
            special_masks.push_back(sm);
        }

        auto def = std::make_unique<MockRegs>();
        def->SetDefaults();
        for (size_t b = 0; b < MockRegs::NumBlocks; ++b) {
            u32* dst = default_canon.get() + b * 32u;
            CanonicalizeBlock(*def, b, dst);
            default_blocks[b] = HashBlock128(dst, b);
            default_sum.low += default_blocks[b].low;
            default_sum.high += default_blocks[b].high;
            for (u32 w = 0; w < 32u; ++w) {
                if (dst[w] != 0u) {
                    reset_always_mask[b / 64u] |= u64{1} << (b % 64u);
                    break;
                }
            }
        }
        reset_always_mask[ls_hs_blk / 64u] |= u64{1} << (ls_hs_blk % 64u);
        reset_always_mask[prim_blk / 64u] |= u64{1} << (prim_blk % 64u);
        reset_always_mask[tmask_blk / 64u] |= u64{1} << (tmask_blk % 64u);
    }

    // Exact reference BlockKey matching original RegsState::BlockKey word-for-word.
    Key128 ReferenceBlockKey(const MockRegs& regs, size_t block) const noexcept {
        const size_t first = block * 32u;
        std::array<u32, 32> words{};
        std::memcpy(words.data(), regs.reg_array.data() + first, sizeof(words));
        if (const u32 ig = ignore_masks[block], fl = flag_masks[block]; ig | fl) {
            for (u32 w = 0; w < 32u; ++w) {
                const u32 bit = 1u << w;
                words[w] = (ig & bit) ? 0u : (fl & bit) ? u32(words[w] != 0u) : words[w];
            }
        }
        const u32 st_raw = regs.reg_array[kStageEnableWord];
        const bool hs_en = (st_raw & 0x10u) != 0u;
        const bool aux_stages = (st_raw & 0x3Eu) != 0u;
        if (kLsHsConfigWord / 32u == block && !hs_en) {
            words[kLsHsConfigWord - first] = 0u;
        }
        if (kPolygonCtlWord / 32u == block) {
            words[kPolygonCtlWord - first] &= 0x000800F8u;
        }
        if (kPrimTypeWord / 32u == block && g_dyn_topo) {
            words[kPrimTypeWord - first] = CanonicalPrim(words[kPrimTypeWord - first], aux_stages);
        }
        if (kTargetMaskWord / 32u == block && g_tmask_in_pass) {
            words[kTargetMaskWord - first] = MotionPossible(regs) ? 1u : 0u;
        }
        return HashBlock128(words.data(), block);
    }

    Key128 FullReferenceKey(const MockRegs& regs) const noexcept {
        Key128 total{};
        for (size_t b = 0; b < MockRegs::NumBlocks; ++b) {
            const Key128 k = ReferenceBlockKey(regs, b);
            total.low += k.low;
            total.high += k.high;
        }
        return total;
    }

    void CanonicalizeBlock(const MockRegs& regs, size_t block, u32* out_words) const noexcept {
        const size_t first = block * 32u;
        const u32* const src = regs.reg_array.data() + first;
        const s16 sidx = special_block_idx[block];
        if (sidx < 0) {
            std::memcpy(out_words, src, 32u * sizeof(u32));
            return;
        }
        const SpecialBlockMask& sm = special_masks[static_cast<size_t>(sidx)];
#if defined(__SSE2__)
        const __m128i zero = _mm_setzero_si128();
        for (u32 i = 0; i < 8u; ++i) {
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 4u));
            const __m128i k =
                _mm_load_si128(reinterpret_cast<const __m128i*>(sm.keep.data() + i * 4u));
            const __m128i f =
                _mm_load_si128(reinterpret_cast<const __m128i*>(sm.flag.data() + i * 4u));
            const __m128i nz = _mm_andnot_si128(_mm_cmpeq_epi32(x, zero), f);
            const __m128i c = _mm_or_si128(_mm_and_si128(x, k), nz);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_words + i * 4u), c);
        }
#else
        for (u32 w = 0; w < 32u; ++w) {
            const u32 v = src[w];
            out_words[w] = (v & sm.keep[w]) | (v != 0u ? sm.flag[w] : 0u);
        }
#endif
        const u32 st_raw = regs.reg_array[kStageEnableWord];
        const bool hs_en = (st_raw & 0x10u) != 0u;
        const bool aux_stages = (st_raw & 0x3Eu) != 0u;
        if (block == kLsHsConfigWord / 32u && !hs_en) {
            out_words[kLsHsConfigWord - first] = 0u;
        }
        if (block == kPrimTypeWord / 32u && g_dyn_topo) {
            out_words[kPrimTypeWord - first] =
                CanonicalPrim(out_words[kPrimTypeWord - first], aux_stages);
        }
        if (block == kTargetMaskWord / 32u && g_tmask_in_pass) {
            out_words[kTargetMaskWord - first] = MotionPossible(regs) ? 1u : 0u;
        }
    }

    static bool BlocksEqual32(const u32* a, const u32* b) noexcept {
#if defined(__SSE2__)
        __m128i acc = _mm_setzero_si128();
        for (u32 i = 0; i < 8u; ++i) {
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * 4u));
            const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i * 4u));
            acc = _mm_or_si128(acc, _mm_xor_si128(x, y));
        }
        return _mm_movemask_epi8(_mm_cmpeq_epi32(acc, _mm_setzero_si128())) == 0xFFFF;
#else
        return std::memcmp(a, b, 32u * sizeof(u32)) == 0;
#endif
    }

    void Accumulate(const MockDirty& dirty) noexcept {
        if (dirty.reset) {
            changed = dirty.blocks;
            reset_seen = true;
            return;
        }
        changed |= dirty.blocks;
    }

    void Invalidate() noexcept { valid = false; }

    Key128 Update(const MockRegs& regs, const MockDirty& pending) noexcept {
        const auto visit_block = [&](size_t block) {
            ++blocks_seen;
            const size_t first = block * 32u;
            u32* const last = hashed.get() + first;
            alignas(16) std::array<u32, 32> canon_buf;
            const u32* canon = nullptr;
            if (special_block_idx[block] < 0) {
                canon = regs.reg_array.data() + first;
                if (BlocksEqual32(canon, last)) {
                    return;
                }
            } else {
                CanonicalizeBlock(regs, block, canon_buf.data());
                canon = canon_buf.data();
                if (BlocksEqual32(canon, last)) {
                    return;
                }
            }
            std::memcpy(last, canon, 32u * sizeof(u32));
            const u64 bit = u64{1} << (block % 64u);
            if (BlocksEqual32(canon, default_canon.get() + first)) {
                non_default_mask[block / 64u] &= ~bit;
                const Key128 now = default_blocks[block];
                sum.low += now.low - blocks[block].low;
                sum.high += now.high - blocks[block].high;
                blocks[block] = now;
                return;
            }
            non_default_mask[block / 64u] |= bit;
            ++blocks_hashed;
            const Key128 now = HashBlock128(canon, block);
            sum.low += now.low - blocks[block].low;
            sum.high += now.high - blocks[block].high;
            blocks[block] = now;
        };

        if (!valid) {
            std::memcpy(hashed.get(), default_canon.get(), MockRegs::NumRegs * sizeof(u32));
            std::memcpy(blocks.get(), default_blocks.get(), MockRegs::NumBlocks * sizeof(Key128));
            sum = default_sum;
            non_default_mask = {};
            for (size_t w = 0; w < MockRegs::BitWords; ++w) {
                for (u64 bits = significant_mask[w]; bits != 0; bits &= bits - 1) {
                    visit_block(w * 64u + static_cast<size_t>(std::countr_zero(bits)));
                }
            }
            valid = true;
            changed.reset();
            reset_seen = false;
            return sum;
        }

        BlockMask pend_bits{};
        std::memcpy(&pend_bits, &pending.blocks, sizeof(BlockMask));
        if (pending.reset || reset_seen) {
            ++resets;
            BlockMask post_reset = pend_bits;
            if (!pending.reset) {
                BlockMask chg_bits{};
                std::memcpy(&chg_bits, &changed, sizeof(BlockMask));
                for (size_t w = 0; w < MockRegs::BitWords; ++w) {
                    post_reset[w] |= chg_bits[w];
                }
            }
            for (size_t w = 0; w < MockRegs::BitWords; ++w) {
                u64 bits = (non_default_mask[w] | post_reset[w] | reset_always_mask[w]) &
                           significant_mask[w];
                while (bits != 0) {
                    visit_block(w * 64u + static_cast<size_t>(std::countr_zero(bits)));
                    bits &= bits - 1;
                }
            }
            changed.reset();
            reset_seen = false;
            return sum;
        }

        BlockMask chg_bits{};
        std::memcpy(&chg_bits, &changed, sizeof(BlockMask));
        BlockMask to_visit{};
        bool any = false;
        for (size_t w = 0; w < MockRegs::BitWords; ++w) {
            const u64 m = (chg_bits[w] | pend_bits[w]) & significant_mask[w];
            to_visit[w] = m;
            any |= (m != 0);
        }

        const u32 st_raw = regs.reg_array[kStageEnableWord];
        const bool aux_stages = (st_raw & 0x3Eu) != 0u;
        const u32 want_prim = g_dyn_topo ? CanonicalPrim(regs.reg_array[kPrimTypeWord], aux_stages)
                                         : regs.reg_array[kPrimTypeWord];
        if (hashed[kPrimTypeWord] != want_prim) {
            to_visit[(kPrimTypeWord / 32u) / 64u] |= u64{1} << ((kPrimTypeWord / 32u) % 64u);
            any = true;
        }
        const u32 want_tmask =
            g_tmask_in_pass ? (MotionPossible(regs) ? 1u : 0u) : regs.reg_array[kTargetMaskWord];
        if (hashed[kTargetMaskWord] != want_tmask) {
            to_visit[(kTargetMaskWord / 32u) / 64u] |= u64{1} << ((kTargetMaskWord / 32u) % 64u);
            any = true;
        }

        if (any) {
            for (size_t w = 0; w < MockRegs::BitWords; ++w) {
                for (u64 bits = to_visit[w]; bits != 0; bits &= bits - 1) {
                    visit_block(w * 64u + static_cast<size_t>(std::countr_zero(bits)));
                }
            }
        }
        changed.reset();
        reset_seen = false;
        return sum;
    }
};

void TestRegsStateBitwiseEquivalence() {
    auto regs = std::make_unique<MockRegs>();
    regs->SetDefaults();
    MemoHarness memo;
    MockDirty dirty;

    // 1. Initial !valid state on SetDefaults().
    Key128 k = memo.Update(*regs, dirty);
    Check(k == memo.FullReferenceKey(*regs), "initial SetDefaults key bitwise equal");

    // 2. Ignored registers (user_data, viewports, viewport_scissors, cs_program) neither change key
    // nor trigger any block re-hash!
    const u64 hashed_before_ignored = memo.blocks_hashed;
    const u64 seen_before_ignored = memo.blocks_seen;
    for (u32 i = 0; i < 16; ++i) {
        regs->reg_array[0x2C0Cu + i] = 0x11110000u + i;
        regs->reg_array[0x2C4Cu + i] = 0x22220000u + i;
    }
    dirty.Mark(0x2C0Cu, 16);
    dirty.Mark(0x2C4Cu, 16);
    for (u32 i = 0; i < 64; ++i) {
        regs->reg_array[0xA120u + i] = 0x3F800000u + i; // inside pure-ignored viewport blocks
    }
    dirty.Mark(0xA120u, 64);
    for (u32 i = 0; i < 64; ++i) {
        regs->reg_array[0x2E00u + i] = 0xCAFE0000u + i; // pure-ignored cs_program blocks
    }
    dirty.Mark(0x2E00u, 64);
    const Key128 k_ign = memo.Update(*regs, dirty);
    dirty.Clear();
    Check(k_ign == k && k_ign == memo.FullReferenceKey(*regs),
          "ignored registers keep exact key");
    Check(memo.blocks_hashed == hashed_before_ignored,
          "ignored registers trigger zero block hashes");
    // Purely ignored blocks (viewports 1289..1290, cs_program 368..369) are filtered by
    // significant_mask before visit_block! Only the 2 mixed SH header/UD blocks are visited.
    Check(memo.blocks_seen - seen_before_ignored == 2u,
          "purely ignored blocks skipped by significant_mask");

    // 3. as_flag registers: 0 -> non-zero changes key; non-zero A -> non-zero B (ping-pong RT!)
    // neither changes key nor re-hashes; non-zero -> 0 restores exact key.
    regs->reg_array[0xA318u] = 0x00123400u; // CB0 base_address
    dirty.Mark(0xA318u, 1);
    const Key128 k_cb_on = memo.Update(*regs, dirty);
    dirty.Clear();
    Check(k_cb_on != k && k_cb_on == memo.FullReferenceKey(*regs),
          "as_flag 0 -> non-zero updates key");

    const u64 hashed_before_pingpong = memo.blocks_hashed;
    regs->reg_array[0xA318u] = 0x00998800u; // ping-pong to another non-zero RT base!
    dirty.Mark(0xA318u, 1);
    const Key128 k_cb_ping = memo.Update(*regs, dirty);
    dirty.Clear();
    Check(k_cb_ping == k_cb_on && k_cb_ping == memo.FullReferenceKey(*regs),
          "as_flag non-zero ping-pong preserves exact key");
    Check(memo.blocks_hashed == hashed_before_pingpong,
          "as_flag non-zero ping-pong skips XXH3 re-hash via canonicalized cache");

    regs->reg_array[0xA318u] = 0u;
    dirty.Mark(0xA318u, 1);
    Check(memo.Update(*regs, dirty) == k, "as_flag non-zero -> 0 restores exact key");
    dirty.Clear();

    // 4. polygon_control dynamic cull bits vs static PolyMode bits, ls_hs_config with hs_en=0/1,
    // cross-block stage_enable -> primitive_type, and MotionPossibleFromRegs cross-block flip.
    const u64 hashed_before_cull = memo.blocks_hashed;
    regs->reg_array[MemoHarness::kPolygonCtlWord] ^= 0x00000003u; // dynamic cull face bits
    dirty.Mark(MemoHarness::kPolygonCtlWord, 1);
    Check(memo.Update(*regs, dirty) == MemoHarness{}.FullReferenceKey(*regs),
          "polygon_control cull-bit change matches reference");
    Check(memo.blocks_hashed == hashed_before_cull,
          "polygon_control cull-bit change skips XXH3 re-hash");
    dirty.Clear();

    // ls_hs_config ignored while hs_en == 0, active when hs_en == 1.
    regs->reg_array[MemoHarness::kLsHsConfigWord] = 0x00040403u;
    dirty.Mark(MemoHarness::kLsHsConfigWord, 1);
    const Key128 k_no_hs = memo.Update(*regs, dirty);
    dirty.Clear();
    Check(k_no_hs == memo.FullReferenceKey(*regs), "ls_hs_config ignored when hs_en=0");

    regs->reg_array[MemoHarness::kPrimTypeWord] = 6u; // TriangleStrip -> canonical 4 when Vs-only
    dirty.Mark(MemoHarness::kPrimTypeWord, 1);
    Check(memo.Update(*regs, dirty) == memo.FullReferenceKey(*regs), "prim_type canonicalized");
    dirty.Clear();

    // Now enable hs_en in stage_enable WITHOUT marking prim_type_word dirty!
    regs->reg_array[MemoHarness::kStageEnableWord] = 0x10u; // hs_en = 1 -> aux_stages = true!
    dirty.Mark(MemoHarness::kStageEnableWord, 1);
    Check(memo.Update(*regs, dirty) == memo.FullReferenceKey(*regs),
          "cross-block stage_enable -> prim_type & ls_hs_config exact");
    dirty.Clear();

    // MotionPossible flip via external toggle + 5 bound MRTs without touching target_mask block!
    regs->SetDefaults();
    dirty.Clear();
    dirty.reset = true;
    Check(memo.Update(*regs, dirty) == memo.FullReferenceKey(*regs),
          "CLEAR_STATE after tessellation exact");
    dirty.Clear();

    for (u32 cb = 0; cb < 5; ++cb) {
        regs->reg_array[0xA318u + cb * 15u] = 0x1000u + cb;
        dirty.Mark(0xA318u + cb * 15u, 1);
    }
    Check(memo.Update(*regs, dirty) == memo.FullReferenceKey(*regs), "5 MRTs without motion exact");
    dirty.Clear();

    MemoHarness::g_motion_external = true; // flips MotionPossibleFromRegs without any dirty bits!
    Check(memo.Update(*regs, dirty) == memo.FullReferenceKey(*regs),
          "MotionPossible flip with empty pending.blocks still updates target_mask_block");
    MemoHarness::g_motion_external = false;

    // 5. CLEAR_STATE via Accumulate(dirty_before) + Accumulate(dirty_reset) + post-reset writes,
    // verifying O(dirty) block visits (< 32 blocks instead of 1,664!).
    regs->reg_array[0x2C08u] = 0xABCDEF00u;
    dirty.Mark(0x2C08u, 2);
    memo.Accumulate(dirty);
    dirty.Clear();

    regs->SetDefaults();
    MockDirty reset_dirty;
    reset_dirty.reset = true;
    regs->reg_array[0x2C48u] = 0x55667788u;
    reset_dirty.Mark(0x2C48u, 2);
    memo.Accumulate(reset_dirty);

    const u64 seen_before_reset = memo.blocks_seen;
    const Key128 k_after_reset = memo.Update(*regs, dirty);
    const u64 visited_on_reset = memo.blocks_seen - seen_before_reset;
    Check(k_after_reset == memo.FullReferenceKey(*regs),
          "Accumulate + CLEAR_STATE + post-reset write bitwise exact");
    Check(visited_on_reset < 32u, "CLEAR_STATE visits O(dirty) blocks instead of all 1664");

    // 6. 500-step pseudo-random fuzz comparing incremental fast Update against FullReferenceKey.
    u64 rng = 0xD1B54A32D192ED03ull;
    auto next_u32 = [&]() -> u32 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<u32>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    };
    const std::array<u32, 20> hot_words{{
        0x2C08u, 0x2C0Cu, 0x2C48u, 0x2C4Cu, 0x2E10u, 0xA000u, 0xA005u, 0xA010u, 0xA012u, 0xA08Eu,
        0xA096u, 0xA114u, 0xA191u, 0xA1E0u, 0xA202u, 0xA205u, 0xA2D5u, 0xA2D6u, 0xA318u, 0xC242u,
    }};
    for (u32 step = 0; step < 500u; ++step) {
        MockDirty step_dirty;
        const u32 action = next_u32() % 16u;
        if (action == 0u) {
            regs->SetDefaults();
            step_dirty.reset = true;
        } else if (action == 1u) {
            memo.Invalidate();
        } else if (action == 2u) {
            MemoHarness::g_motion_external = (next_u32() & 1u) != 0u;
            MemoHarness::g_dyn_topo = (next_u32() & 1u) != 0u;
        }
        const u32 writes = 1u + (next_u32() % 6u);
        for (u32 i = 0; i < writes; ++i) {
            const u32 w = (next_u32() & 3u) != 0u ? hot_words[next_u32() % hot_words.size()]
                                                  : (next_u32() % MockRegs::NumRegs);
            regs->reg_array[w] = (next_u32() & 7u) == 0u ? 0u : next_u32();
            step_dirty.Mark(w, 1);
        }
        if ((next_u32() & 3u) == 0u) {
            memo.Accumulate(step_dirty);
            step_dirty.Clear();
        }
        const Key128 fast_k = memo.Update(*regs, step_dirty);
        const Key128 ref_k = memo.FullReferenceKey(*regs);
        Check(fast_k == ref_k, "500-step fuzz RegsState::Update bitwise equivalence failed");
    }
}

// ============================================================================
// Part 3: PassRange bitset & MergedSnapshotSpan exhaustive equivalence
// ============================================================================

struct Range {
    u32 first;
    u32 last;
};

constexpr std::array<Range, 7> kPassRanges{{
    {0xA000, 0xA001},
    {0xA002, 0xA003},
    {0xA005, 0xA006},
    {0xA010, 0xA019},
    {0xA08E, 0xA090},
    {0xA202, 0xA203},
    {0xA318, 0xA390},
}};

constexpr u32 kPassBitsBase = 0xA000u;
constexpr u32 kPassBitsWords = 15u;
constexpr u32 kPassBitsEnd = kPassBitsBase + kPassBitsWords * 64u;

consteval std::array<u64, kPassBitsWords> BuildPassBits() {
    std::array<u64, kPassBitsWords> bits{};
    for (const Range& r : kPassRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            const u32 rel = w - kPassBitsBase;
            bits[rel / 64u] |= u64{1} << (rel % 64u);
        }
    }
    return bits;
}
constexpr auto kPassBits = BuildPassBits();

bool InPassSlow(u32 w) noexcept {
    for (const Range& r : kPassRanges) {
        if (w >= r.first && w < r.last) {
            return true;
        }
    }
    return false;
}

bool InPassFast(u32 w) noexcept {
    const u32 rel = w - kPassBitsBase;
    if (rel >= kPassBitsWords * 64u) {
        return false;
    }
    return (kPassBits[rel >> 6] & (u64{1} << (rel & 63u))) != 0u;
}

template <typename F>
bool ForEachPassFast(u32 index, u32 count, F&& fn) noexcept {
    if (count == 0u) {
        return false;
    }
    const u64 s64 = index;
    const u64 e64 = s64 + count;
    if (e64 <= kPassBitsBase || s64 >= kPassBitsEnd) {
        return false;
    }
    const u32 lo = static_cast<u32>(std::max<u64>(s64, kPassBitsBase));
    const u32 hi = static_cast<u32>(std::min<u64>(e64, kPassBitsEnd));
    const u32 rel_lo = lo - kPassBitsBase;
    const u32 rel_hi = hi - kPassBitsBase;
    const u32 w_first = rel_lo >> 6;
    const u32 w_last = (rel_hi - 1u) >> 6;
    for (u32 w = w_first; w <= w_last; ++w) {
        u64 mask = kPassBits[w];
        if (w == w_first) {
            mask &= ~0ull << (rel_lo & 63u);
        }
        if (w == w_last && (rel_hi & 63u) != 0u) {
            mask &= (u64{1} << (rel_hi & 63u)) - 1u;
        }
        while (mask != 0u) {
            const u32 bit = static_cast<u32>(std::countr_zero(mask));
            mask &= mask - 1u;
            const u32 word = kPassBitsBase + (w << 6) + bit;
            if (fn(word, word - index)) {
                return true;
            }
        }
    }
    return false;
}

void TestPassRangeBitsAndSnapshots() {
    for (u32 w = 0; w < 0x10000u; ++w) {
        Check(InPassFast(w) == InPassSlow(w), "InPassFast mismatch");
    }
    const std::array<std::pair<u32, u32>, 12> spans{{
        {0x2C08u, 20u},  {0x9FF0u, 32u},  {0xA000u, 1u},   {0xA001u, 1u},
        {0xA00Eu, 16u},  {0xA080u, 32u},  {0xA10Fu, 96u},  {0xA191u, 32u},
        {0xA1FDu, 12u},  {0xA310u, 140u}, {0xA38Fu, 64u},  {0xFFFFFFF0u, 32u},
    }};
    for (const auto& [idx, cnt] : spans) {
        std::vector<std::pair<u32, u32>> exp, got;
        for (u32 k = 0; k < cnt; ++k) {
            const u64 w64 = u64(idx) + k;
            if (w64 < 0x10000ull && InPassSlow(u32(w64))) {
                exp.emplace_back(u32(w64), k);
            }
        }
        (void)ForEachPassFast(idx, cnt, [&](u32 word, u32 k) {
            got.emplace_back(word, k);
            return false;
        });
        Check(exp == got, "ForEachPassFast visited sequence mismatch");
    }

    // Verify merged snapshot spans match kSnapshotRanges word-for-word.
    constexpr std::array<Range, 22> kSnapshotRanges{{
        {0xA000, 0xA00E}, {0xA010, 0xA018}, {0xA080, 0xA083}, {0xA08E, 0xA092}, {0xA094, 0xA0D4},
        {0xA103, 0xA104}, {0xA105, 0xA10E}, {0xA10F, 0xA16F}, {0xA16F, 0xA187}, {0xA191, 0xA1B9},
        {0xA1C3, 0xA1C6}, {0xA1E0, 0xA1E8}, {0xA200, 0xA208}, {0xA282, 0xA283}, {0xA292, 0xA293},
        {0xA2A5, 0xA2A6}, {0xA2A8, 0xA2AA}, {0xA2D5, 0xA2D7}, {0xA2DF, 0xA2E4}, {0xA2F8, 0xA2F9},
        {0xA318, 0xA390}, {0xC242, 0xC243},
    }};
    struct Merged {
        u32 reg_off;
        u32 slot_off;
        u32 len;
    };
    std::vector<Merged> merged;
    u32 total_slots = 0;
    for (const Range& r : kSnapshotRanges) {
        const u32 len = r.last - r.first;
        if (!merged.empty() && merged.back().reg_off + merged.back().len == r.first) {
            merged.back().len += len;
        } else {
            merged.push_back(Merged{r.first, total_slots, len});
        }
        total_slots += len;
    }
    Check(merged.size() == 21u, "kSnapshotRanges merges adjacent viewport+clip ranges to 21 spans");

    auto src = std::make_unique<MockRegs>();
    for (u32 i = 0; i < MockRegs::NumRegs; ++i) {
        src->reg_array[i] = 0xA5000000u ^ (i * 2654435761u);
    }
    std::vector<u32> snap_slow(total_slots), snap_fast(total_slots);
    u32 s = 0;
    for (const Range& r : kSnapshotRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            snap_slow[s++] = src->reg_array[w];
        }
    }
    for (const Merged& m : merged) {
        std::memcpy(snap_fast.data() + m.slot_off, src->reg_array.data() + m.reg_off,
                    m.len * sizeof(u32));
    }
    Check(snap_slow == snap_fast, "merged CaptureRegSnapshot bit-exact");

    auto dst_slow = std::make_unique<MockRegs>();
    auto dst_fast = std::make_unique<MockRegs>();
    dst_slow->reg_array.fill(0xDEAD0001u);
    dst_fast->reg_array.fill(0xDEAD0001u);
    s = 0;
    for (const Range& r : kSnapshotRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            dst_slow->reg_array[w] = snap_slow[s++];
        }
    }
    for (const Merged& m : merged) {
        std::memcpy(dst_fast->reg_array.data() + m.reg_off, snap_fast.data() + m.slot_off,
                    m.len * sizeof(u32));
    }
    Check(dst_slow->reg_array == dst_fast->reg_array, "merged ApplyRegSnapshot bit-exact");
}

} // namespace

int main() {
    TestLibTicketPoolSingleAndMultithreaded();
    TestRegsStateBitwiseEquivalence();
    TestPassRangeBitsAndSnapshots();
    std::printf("PASS: test_cpu_slimming_carbon\n");
    return 0;
}
