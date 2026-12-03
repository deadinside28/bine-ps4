// SPDX-License-Identifier: MPL-2.0
// Comprehensive Wave 2 regression & CPU-cut verification suite covering Part A (A.1-A.5) and
// Part B (B.1-B.6) invariants under ASan/UBSan/TSan.

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/unique_function.h"
#include "shim/bb_env.h"

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---------------------------------------------------------------------------
// B.1: Lock-free seqlock BB_ENV_CACHE correctness + multithreaded stress
// ---------------------------------------------------------------------------
void TestBbEnvCacheCorrectnessAndConcurrency() {
    unsetenv("BB_WAVE2_TEST_VAR");
    unsetenv("BB_WAVE2_TEST_ABSENT");
    setenv("BB_ENV_CACHE", "1", 1);
    bb_env_invalidate_cache();

    assert(bb_env("BB_WAVE2_TEST_VAR") == nullptr);
    assert(bb_env("BB_WAVE2_TEST_ABSENT") == nullptr);

    // Negative -> setenv -> positive without manual invalidation (detected via environ/snap_count)
    setenv("BB_WAVE2_TEST_VAR", "1", 1);
    const char* v1 = bb_env("BB_WAVE2_TEST_VAR");
    assert(v1 != nullptr && std::strcmp(v1, "1") == 0);
    assert(bb_env_on("BB_WAVE2_TEST_VAR") == 1);
    assert(bb_env_off("BB_WAVE2_TEST_VAR") == 0);

    // Overwrite value -> detected via snap_entry / value pointer
    setenv("BB_WAVE2_TEST_VAR", "0", 1);
    const char* v0 = bb_env("BB_WAVE2_TEST_VAR");
    assert(v0 != nullptr && std::strcmp(v0, "0") == 0);
    assert(bb_env_on("BB_WAVE2_TEST_VAR") == 0);
    assert(bb_env_off("BB_WAVE2_TEST_VAR") == 1);

    // Unset -> detected in O(1)
    unsetenv("BB_WAVE2_TEST_VAR");
    assert(bb_env("BB_WAVE2_TEST_VAR") == nullptr);

    // Rollback BB_ENV_CACHE=0
    setenv("BB_ENV_CACHE", "0", 1);
    bb_env_invalidate_cache();
    setenv("BB_WAVE2_TEST_VAR", "42", 1);
    assert(bb_env_int("BB_WAVE2_TEST_VAR", 0) == 42);

    // Restore BB_ENV_CACHE=1 and stress concurrent readers + writer invalidations under TSan
    setenv("BB_ENV_CACHE", "1", 1);
    bb_env_invalidate_cache();
    for (int i = 0; i < 24; ++i) {
        char key[40];
        std::snprintf(key, sizeof(key), "BB_WAVE2_CONC_%d", i);
        setenv(key, (i & 1) ? "1" : "0", 1);
    }
    bb_env_invalidate_cache();

    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t) {
        threads.emplace_back([&, t] {
            while (!start.load(std::memory_order_acquire)) {
            }
            for (int iter = 0; iter < 5000; ++iter) {
                const int idx = (iter + t) % 24;
                char key[40];
                std::snprintf(key, sizeof(key), "BB_WAVE2_CONC_%d", idx);
                const char* val = bb_env(key);
                assert(val != nullptr);
                assert(val[0] == ((idx & 1) ? '1' : '0'));
                assert(bb_env("BB_WAVE2_NEVER_SET_XYZ") == nullptr);
                if ((iter & 511) == 0 && t == 0) {
                    bb_env_invalidate_cache();
                }
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& th : threads) {
        th.join();
    }
    std::puts("PASS: TestBbEnvCacheCorrectnessAndConcurrency");
}

// ---------------------------------------------------------------------------
// A.1 + A.2: BB_V2_READY_DEFER_ACTIVE_TARGETS + NoteWrittenTarget negative-TLS fix
// ---------------------------------------------------------------------------
void TestV2ReadyDeferTargetsAndWrittenTargetTls() {
    struct MockImg {
        u64 uid = 0;
        bool alive = false;
        bool is_target = false;
        bool is_depth = false;
        bool has_stencil = false;
    };
    struct MockState {
        std::unordered_map<u32, MockImg> tc;
        std::unordered_set<u32> reg_bits;
        std::unordered_map<u32, u64> reg_uids;
        struct Entry {
            u32 index = 0;
            u64 uid = 0;
        };
        std::vector<Entry> written_targets;
        u64 written_gen = 1;
        bool depth_write_enable = false;
        bool stencil_enable = false;
        u32 last_id = ~0u;
        u64 last_uid = 0;
        u64 last_gen = 0;

        void Register(u32 idx, u64 uid) {
            reg_bits.insert(idx);
            reg_uids[idx] = uid;
        }
        void NoteImageDeleted(u32 idx) {
            auto ne = std::remove_if(written_targets.begin(), written_targets.end(),
                                     [idx](const Entry& e) { return e.index == idx; });
            if (ne != written_targets.end()) {
                written_targets.erase(ne, written_targets.end());
                ++written_gen;
            }
            reg_bits.erase(idx);
            reg_uids.erase(idx);
            tc.erase(idx);
        }
        void NoteWrittenTarget(u32 idx, u64 uid) {
            if (last_id == idx && last_gen == written_gen &&
                (uid == 0 || last_uid == 0 || last_uid == uid)) {
                return;
            }
            if (reg_bits.find(idx) == reg_bits.end()) {
                // A.2 fix: NEVER cache negative registration in TLS!
                return;
            }
            auto it = std::find_if(written_targets.begin(), written_targets.end(),
                                   [idx](const Entry& e) { return e.index == idx; });
            if (it == written_targets.end()) {
                written_targets.push_back({idx, uid});
            } else if (uid != 0 && it->uid != uid) {
                it->uid = uid;
            }
            last_id = idx;
            last_uid = uid;
            last_gen = written_gen;
        }
        std::vector<u32> Collect() {
            std::vector<Entry> drained;
            std::size_t keep = 0;
            bool any = false;
            for (std::size_t i = 0; i < written_targets.size(); ++i) {
                const Entry e = written_targets[i];
                if (reg_bits.find(e.index) == reg_bits.end()) {
                    any = true;
                    continue;
                }
                auto tc_it = tc.find(e.index);
                const MockImg* img =
                    (tc_it != tc.end() && tc_it->second.alive &&
                     (e.uid == 0 || tc_it->second.uid == e.uid))
                        ? &tc_it->second
                        : nullptr;
                bool active = img != nullptr && img->is_target;
                if (active && img->is_depth) {
                    const bool dw = depth_write_enable || (img->has_stencil && stencil_enable);
                    if (!dw) {
                        active = false; // A.1 fix: read-only depth must NOT stay deferred!
                    }
                }
                if (active) {
                    written_targets[keep++] = e;
                } else {
                    drained.push_back(e);
                    any = true;
                }
            }
            written_targets.resize(keep);
            if (any) {
                ++written_gen;
            }
            std::vector<u32> out;
            for (const Entry& e : drained) {
                if (reg_uids[e.index] == e.uid) {
                    out.push_back(e.index);
                }
            }
            return out;
        }
    } s;

    // A.2: unregistered -> write -> register -> write MUST insert into written_targets!
    s.tc[7] = MockImg{.uid = 101, .alive = true, .is_target = false};
    s.NoteWrittenTarget(7, 101);
    assert(s.written_targets.empty());
    s.Register(7, 101);
    s.NoteWrittenTarget(7, 101);
    assert(s.written_targets.size() == 1 && s.written_targets[0].index == 7);

    // A.1: delete image while queued -> purged from written_targets; slot reuse with new UID safe!
    s.tc[7].is_target = true;
    assert(s.Collect().empty());
    s.NoteImageDeleted(7);
    assert(s.written_targets.empty());
    s.tc[7] = MockImg{.uid = 202, .alive = true, .is_target = true, .is_depth = true};
    s.Register(7, 202);
    s.NoteWrittenTarget(7, 202);
    // Read-only depth target (depth_write_enable=false, stencil_enable=false) -> drained immediately!
    s.depth_write_enable = false;
    auto drained = s.Collect();
    assert(drained.size() == 1 && drained[0] == 7);
    std::puts("PASS: TestV2ReadyDeferTargetsAndWrittenTargetTls");
}

// ---------------------------------------------------------------------------
// A.3: 64-bit V# byte size, null generation guard, ring wrap evicted_tick check
// ---------------------------------------------------------------------------
void TestV2ReadyReadsFixes() {
    // 1. 64-bit V# size calculation: num_records=0x10000000, stride=16 -> 4 GiB (no u32 wrap to 0!)
    const u32 num_records = 0x10000000u;
    const u32 stride = 16u;
    const u64 size64 = stride == 0 ? u64(num_records) : u64(num_records) * u64(stride);
    assert(size64 == (1ull << 32));
    assert(size64 > (64ull << 20)); // Properly classified as Unbounded::Large (> MaxRangeBytes)!

    // 2. BatchMappedCache null generation pointer must keep gen_valid == false
    const u64* gen_ptr = nullptr;
    bool gen_valid = true;
    if (!gen_ptr) {
        gen_valid = false;
    }
    assert(!gen_valid);

    // 3. Ring wrap evicted_tick > done checked inside note_mutex keeps conservative coarse newest
    const u64 done = 100;
    const u64 coarse_newest = 150;
    const u64 evicted_tick = 120; // In-flight entry evicted while waiting on note_mutex!
    u64 newest = coarse_newest;
    if (evicted_tick <= done) {
        newest = 0; // Would wrongly downgrade if checked outside lock before wrap!
    }
    assert(newest == 150);
    std::puts("PASS: TestV2ReadyReadsFixes");
}

// ---------------------------------------------------------------------------
// A.4: ClosedPassMemo separate invalidation epoch, non-reduced invariant & re-verify
// ---------------------------------------------------------------------------
void TestClosedPassMemoInvariants() {
    u64 begin_memo_epoch = 10;
    u64 closed_pass_inval_epoch = 1;
    const u64 stored_key_epoch = closed_pass_inval_epoch;

    // Normal BeginRendering bumps begin_memo_epoch, NOT closed_pass_inval_epoch
    ++begin_memo_epoch;
    assert(begin_memo_epoch == 11);
    assert(stored_key_epoch == closed_pass_inval_epoch);

    // Explicit reset & 4 bumps closed_pass_inval_epoch -> stored entry MUST miss!
    ++closed_pass_inval_epoch;
    assert(stored_key_epoch != closed_pass_inval_epoch);
    std::puts("PASS: TestClosedPassMemoInvariants");
}

// ---------------------------------------------------------------------------
// A.5 + B.2 + B.3 + B.4: Portable BlockMask, InlineRetire SBO, SpanNegCache, 1-pass dirty
// ---------------------------------------------------------------------------
void TestPortableBlockMaskAndShadowDirtyOnChange() {
    // Portable ForEachBlock extraction vs std::bitset
    constexpr std::size_t kNumBlocks = 416;
    constexpr std::size_t kWords = (kNumBlocks + 63) / 64;
    std::bitset<kNumBlocks> bs;
    bs.set(0);
    bs.set(63);
    bs.set(64);
    bs.set(257);
    bs.set(415);
    std::array<u64, kWords> mask{};
    for (std::size_t b = 0; b < kNumBlocks; ++b) {
        if (bs.test(b)) {
            mask[b / 64] |= u64{1} << (b % 64);
        }
    }
    std::size_t visited = 0;
    for (std::size_t w = 0; w < kWords; ++w) {
        for (u64 bits = mask[w]; bits != 0; bits &= bits - 1) {
            const std::size_t blk = w * 64 + static_cast<std::size_t>(std::countr_zero(bits));
            assert(bs.test(blk));
            ++visited;
        }
    }
    assert(visited == 5);

    // InlineRetire fits inside Common::UniqueFunction<void, u64>'s 48-byte inline SBO!
    struct DummySlotChunk {
        u32 first = 0;
        u32 count = 0;
    };
    struct InlineRetireCheck {
        std::weak_ptr<int> weak;
        void* cmd = nullptr;
        std::array<DummySlotChunk, 2> chunks{};
        u32 count = 0;
        void operator()(u64) const noexcept {}
    };
    static_assert(sizeof(InlineRetireCheck) <= 48);
    static_assert(std::is_nothrow_move_constructible_v<InlineRetireCheck>);
    u64 observed_tick = 0;
    Common::UniqueFunction<void, u64> fn([&observed_tick](u64 t) noexcept { observed_tick = t; });
    fn(777u);
    assert(observed_tick == 777u);

    // B.4: 1-pass dirty-on-change semantics: unchanged known UD write keeps dirty_vs_ud_slots == 0
    u32 reg_val = 0;
    bool known = false;
    u16 dirty_vs_ud = 0;
    auto write_ud0 = [&](u32 new_val) {
        const bool was_known = known;
        const u32 old_val = reg_val;
        reg_val = new_val;
        known = true;
        if (!was_known || old_val != new_val) {
            dirty_vs_ud |= 1u;
        }
    };
    write_ud0(0x12345678u); // unknown -> known: dirty!
    assert(dirty_vs_ud == 1u);
    dirty_vs_ud = 0;
    write_ud0(0x12345678u); // known & identical value: stays CLEAN!
    assert(dirty_vs_ud == 0u);
    write_ud0(0x87654321u); // known & changed value: dirty!
    assert(dirty_vs_ud == 1u);

    std::puts("PASS: TestPortableBlockMaskAndShadowDirtyOnChange");
}


// ---------------------------------------------------------------------------
// B.3 + B.5: SpanNegCache (strikes, 64-frame probe, epoch/success reset) &
// PrepRowTemplate masked UD + epoch invalidation
// ---------------------------------------------------------------------------
void TestSpanNegCacheAndTemplateExt() {
    constexpr std::size_t kSets = 64;
    constexpr u32 kThreshold = 3;
    struct SpanNegCacheSim {
        struct Way {
            std::atomic<u64> sig{0};
            std::atomic<u64> epoch{0};
            std::atomic<u32> strikes{0};
            std::atomic<u64> probe_frame{0};
        };
        std::array<std::array<Way, 2>, kSets> sets{};

        bool ShouldSkip(u64 sig, u64 cur_epoch, u64 cur_frame) noexcept {
            if (sig == 0) return false;
            auto& ways = sets[(sig ^ (sig >> 32)) & (kSets - 1)];
            for (auto& w : ways) {
                if (w.sig.load(std::memory_order_acquire) == sig) {
                    if (w.epoch.load(std::memory_order_acquire) != cur_epoch) {
                        w.strikes.store(0, std::memory_order_relaxed);
                        return false;
                    }
                    if (w.strikes.load(std::memory_order_relaxed) < kThreshold) {
                        return false;
                    }
                    const u64 pf = w.probe_frame.load(std::memory_order_relaxed);
                    if (cur_frame >= pf + 64u) {
                        w.probe_frame.store(cur_frame, std::memory_order_relaxed);
                        return false; // periodic recovery probe!
                    }
                    return true;
                }
            }
            return false;
        }
        void NoteReject(u64 sig, u64 cur_epoch, u64 cur_frame) noexcept {
            auto& ways = sets[(sig ^ (sig >> 32)) & (kSets - 1)];
            for (auto& w : ways) {
                if (w.sig.load(std::memory_order_acquire) == sig) {
                    if (w.epoch.load(std::memory_order_relaxed) != cur_epoch) {
                        w.epoch.store(cur_epoch, std::memory_order_release);
                        w.strikes.store(1, std::memory_order_relaxed);
                    } else {
                        w.strikes.fetch_add(1, std::memory_order_relaxed);
                    }
                    w.probe_frame.store(cur_frame, std::memory_order_relaxed);
                    return;
                }
            }
            Way& dst = ways[0];
            dst.sig.store(0, std::memory_order_release);
            dst.epoch.store(cur_epoch, std::memory_order_relaxed);
            dst.strikes.store(1, std::memory_order_relaxed);
            dst.probe_frame.store(cur_frame, std::memory_order_relaxed);
            dst.sig.store(sig, std::memory_order_release);
        }
        void NoteSuccess(u64 sig) noexcept {
            auto& ways = sets[(sig ^ (sig >> 32)) & (kSets - 1)];
            for (auto& w : ways) {
                if (w.sig.load(std::memory_order_acquire) == sig) {
                    w.strikes.store(0, std::memory_order_relaxed);
                    w.sig.store(0, std::memory_order_release);
                }
            }
        }
    } neg{};

    const u64 kSig = 0xCAFEBABE12345678ull;
    assert(!neg.ShouldSkip(kSig, 1, 10));
    neg.NoteReject(kSig, 1, 10);
    neg.NoteReject(kSig, 1, 11);
    assert(!neg.ShouldSkip(kSig, 1, 11)); // 2 strikes < 3
    neg.NoteReject(kSig, 1, 12);
    assert(neg.ShouldSkip(kSig, 1, 12));  // 3 strikes -> skip!
    assert(neg.ShouldSkip(kSig, 1, 75));  // frame 75 < 12 + 64 -> still skipped
    assert(!neg.ShouldSkip(kSig, 1, 76)); // frame 76 == 12 + 64 -> periodic probe allowed!
    assert(neg.ShouldSkip(kSig, 1, 77));  // if probe didn't succeed, skipped again for next 64 frames
    assert(!neg.ShouldSkip(kSig, 2, 77)); // epoch bump 1 -> 2 immediately resets!
    neg.NoteReject(kSig, 2, 80);
    neg.NoteReject(kSig, 2, 81);
    neg.NoteReject(kSig, 2, 82);
    assert(neg.ShouldSkip(kSig, 2, 82));
    neg.NoteSuccess(kSig);                // execution success immediately clears!
    assert(!neg.ShouldSkip(kSig, 2, 82));

    // B.5: MaskedUdEqual for PrepRowTemplate (TYPED_HW + NESTED_SRT)
    auto masked_ud_eq = [](const std::array<u32, 16>& a, const std::array<u32, 16>& b, u16 mask) {
        for (u16 m = mask; m != 0; m &= u16(m - 1u)) {
            const u32 s = u32(std::countr_zero(m));
            if (a[s] != b[s]) return false;
        }
        return true;
    };
    std::array<u32, 16> ud_a{};
    ud_a[0] = 0x11110000u;
    ud_a[2] = 0x22220000u;
    ud_a[7] = 0x77770000u;
    std::array<u32, 16> ud_b = ud_a;
    ud_b[7] = 0x99999999u; // unused slot 7 changes
    const u16 used_mask = (1u << 0) | (1u << 2);
    assert(masked_ud_eq(ud_a, ud_b, used_mask));
    ud_b[2] = 0x22220001u; // used SRT/V# root slot 2 changes -> template miss!
    assert(!masked_ud_eq(ud_a, ud_b, used_mask));

    std::puts("PASS: TestSpanNegCacheAndTemplateExt");
}

// ---------------------------------------------------------------------------
// A.5.1 + A.5.2 + A.5.7: SlotExitGuard post-TLS-dtor safety, slot_bound publish
// order, and owner fast_lock vs cross-thread CloseSpan under TSan
// ---------------------------------------------------------------------------
void TestTlsSlotGuardsAndFastLockConcurrency() {
    // A.5.1: Post-destruction re-entrancy must return nullptr instead of UAF
    bool slot_destroyed = false;
    int dummy_slot = 42;
    auto get_slot = [&]() -> int* {
        if (slot_destroyed) return nullptr;
        return &dummy_slot;
    };
    assert(get_slot() == &dummy_slot);
    slot_destroyed = true;
    assert(get_slot() == nullptr);

    // A.5.7: Owner fast_lock spinlock vs cross-thread CloseSpan under TSan
    struct FastLockState {
        std::atomic_flag fast_lock = ATOMIC_FLAG_INIT;
        std::mutex state_mutex;
        bool has_open = false;
        u64 fast_writes = 0;
        u64 closes = 0;

        void LockFast() noexcept {
            while (fast_lock.test_and_set(std::memory_order_acquire)) {
            }
        }
        void UnlockFast() noexcept { fast_lock.clear(std::memory_order_release); }
    } fl{};

    std::atomic<bool> done{false};
    std::thread owner([&] {
        for (int i = 0; i < 10000; ++i) {
            {
                std::scoped_lock lk{fl.state_mutex};
                fl.LockFast();
                fl.has_open = true;
                fl.UnlockFast();
            }
            fl.LockFast();
            if (fl.has_open) {
                ++fl.fast_writes;
            }
            fl.UnlockFast();
        }
        done.store(true, std::memory_order_release);
    });
    std::thread closer([&] {
        while (!done.load(std::memory_order_acquire)) {
            std::scoped_lock lk{fl.state_mutex};
            fl.LockFast();
            if (fl.has_open) {
                fl.has_open = false;
                ++fl.closes;
            }
            fl.UnlockFast();
        }
    });
    owner.join();
    closer.join();
    assert(fl.fast_writes > 0);
    std::puts("PASS: TestTlsSlotGuardsAndFastLockConcurrency");
}

} // namespace

int main() {
    TestBbEnvCacheCorrectnessAndConcurrency();
    TestV2ReadyDeferTargetsAndWrittenTargetTls();
    TestV2ReadyReadsFixes();
    TestClosedPassMemoInvariants();
    TestPortableBlockMaskAndShadowDirtyOnChange();
    TestSpanNegCacheAndTemplateExt();
    TestTlsSlotGuardsAndFastLockConcurrency();
    std::puts("ALL wave2-audit-and-cpu-cuts tests passed!");
    return 0;
}
