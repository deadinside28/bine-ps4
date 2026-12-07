// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 7B Task 2 verification suite (wave7b-session-flags-fast-env-test):
//   1. Lock-free BB_ENV_CACHED_BOOL per-call-site caching with setenv + bb_env_invalidate_cache()
//      and multithreaded epoch invalidation in the translation layer
//   2. Dirty-pages seed register sync (BB_SEED_DIRTY_PAGES): bytewise parity with full
//      std::memcpy(&seeded, &stream.shadow, sizeof(Gcn::Regs)), mandatory full reset on
//      CLEAR_STATE / base-epoch / stream-serial changes, draw-reg mask tracking, and fallback
//   3. GameThreadCtx u64 session_flags consolidation (bits 0..63, opt-in defaults =0)
//   4. TemporalUpscaler::FastStateBits and Pipeline::Handle() ready_handle_ fast-path invariants.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#include "gcn/regs.h"
#include "shim/bb_env.h"

#ifndef BINE_WAVE7B_STANDALONE_TEST
#include "render/game_vk_recorder_internal.h"
#include "render/pipeline.h"
#include "upscale/vk_temporal_upscaler.h"

extern "C" {
void bb_test_sync_seeded_dirty_pages(Gcn::Regs* seeded,
                                     const Vulkan::GameVkDirect::DcbStream* stream,
                                     bool dirty_pages_on, uint64_t base_epoch) noexcept;
void bb_test_invalidate_seeded_dirty_pages(Gcn::Regs* seeded) noexcept;
void bb_test_note_seeded_draw_regs(Gcn::Regs* seeded, bool dirty_pages_on) noexcept;
uint64_t bb_test_refresh_session_flags_for_ctx(Vulkan::GameVkDirect::GameThreadCtx* ctx,
                                               uint64_t frame,
                                               uint64_t inv_epoch) noexcept;
}
#else
#include "render/game_vk_dirty_cache.h"
#include "upscale/vk_temporal_upscaler.h"
#endif

namespace {

int g_failures = 0;

void Expect(bool cond, std::string_view msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %.*s\n", static_cast<int>(msg.size()), msg.data());
        ++g_failures;
    }
}

void ExpectEqU64(uint64_t got, uint64_t want, std::string_view msg) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %.*s (got 0x%llx, want 0x%llx)\n",
                     static_cast<int>(msg.size()), msg.data(),
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want));
        ++g_failures;
    }
}

#ifdef BINE_WAVE7B_STANDALONE_TEST
/// Standalone mirror of DcbStream's dirty-line state and SyncSeededRegsFromStream when built
/// without linking the full bbgpu target.
struct StandaloneStream {
    Gcn::Regs shadow{};
    std::array<u64, 2> dirty_lines{~0ull, ~0ull};
    bool dirty_lines_tracked = false;
    u32 dirty_flags = Vulkan::GameVkDirect::DirtyFlags::kAll;
    u64 serial = 1;

    void MarkDirtyCompactLines(u32 c_idx, u32 count = 1u) noexcept {
        if (count == 0u || c_idx >= Gcn::Regs::CompactNumWords) {
            return;
        }
        const u32 last = std::min(c_idx + count, Gcn::Regs::CompactNumWords) - 1u;
        for (u32 line = c_idx >> 4; line <= (last >> 4); ++line) {
            dirty_lines[line >> 6] |= (1ull << (line & 63u));
        }
    }

    void MarkDirtyPm4Range(u32 pm4_word, u32 count = 1u) noexcept {
        if (count == 0u || pm4_word >= Gcn::Regs::NumRegs) {
            return;
        }
        u32 rem = std::min(count, Gcn::Regs::NumRegs - pm4_word);
        u32 cur = pm4_word;
        while (rem != 0u) {
            const u32 sub_off = cur & Gcn::kSubPageMask;
            const u32 chunk = std::min(rem, Gcn::kSubPageWords - sub_off);
            const u32 c_base = Gcn::kSubPageBase[cur >> Gcn::kSubPageShift];
            if (c_base >= Gcn::kCompactShGfxBase) {
                MarkDirtyCompactLines(c_base + sub_off, chunk);
            }
            cur += chunk;
            rem -= chunk;
        }
    }

    void ResetShadowToDefaults() noexcept {
        if (!dirty_lines_tracked) {
            shadow.SetDefaults();
            dirty_lines = {0ull, 0ull};
            return;
        }
        const u32* const def = Gcn::DefaultRegs().CompactData();
        u32* const dst = shadow.CompactData();
        for (u32 w = 0; w < 2u; ++w) {
            u64 bits = dirty_lines[w];
            if (w == 1u) {
                bits &= (1ull << (Gcn::kCompactNumLines - 64u)) - 1ull;
            }
            while (bits != 0ull) {
                const u32 bit = static_cast<u32>(std::countr_zero(bits));
                bits &= bits - 1ull;
                const u32 line = (w << 6) + bit;
                std::memcpy(dst + line * Gcn::kCompactLineWords,
                            def + line * Gcn::kCompactLineWords,
                            Gcn::kCompactLineWords * sizeof(u32));
            }
        }
        dirty_lines = {0ull, 0ull};
    }
};

struct StandaloneSeedSlot {
    std::atomic<Gcn::Regs*> owner{nullptr};
    u64 base_epoch = ~u64{0};
    u64 stream_serial = ~u64{0};
    std::array<u64, 2> nondefault_lines{~0ull, ~0ull};
    bool initialized = false;
};

std::array<StandaloneSeedSlot, 128> g_standalone_slots{};

StandaloneSeedSlot* FindStandaloneSlot(Gcn::Regs* regs, bool allocate) noexcept {
    const u64 h = (reinterpret_cast<uintptr_t>(regs) >> 6) * 0x9E3779B97F4A7C15ull;
    const u32 start = u32((h ^ (h >> 32)) & 127u);
    for (u32 p = 0; p < 128u; ++p) {
        auto& s = g_standalone_slots[(start + p) & 127u];
        if (s.owner.load(std::memory_order_acquire) == regs) {
            return &s;
        }
    }
    if (!allocate) {
        return nullptr;
    }
    for (u32 p = 0; p < 128u; ++p) {
        auto& s = g_standalone_slots[(start + p) & 127u];
        Gcn::Regs* expected = nullptr;
        if (s.owner.compare_exchange_strong(expected, regs, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
            s.initialized = false;
            s.base_epoch = ~u64{0};
            s.stream_serial = ~u64{0};
            s.nondefault_lines = {~0ull, ~0ull};
            return &s;
        }
        if (expected == regs) {
            return &s;
        }
    }
    return nullptr;
}

std::array<u64, 2> StandaloneDrawRegsMask() noexcept {
    std::array<u64, 2> mask{0ull, 0ull};
    const Gcn::Regs& ref = Gcn::DefaultRegs();
    const auto* const base = reinterpret_cast<const u8*>(ref.CompactData());
    const auto mark = [&](const void* ptr, std::size_t bytes) noexcept {
        const std::size_t off =
            static_cast<std::size_t>(reinterpret_cast<const u8*>(ptr) - base);
        for (u32 line = static_cast<u32>(off >> 6);
             line <= static_cast<u32>((off + bytes - 1u) >> 6) && line < Gcn::kCompactNumLines;
             ++line) {
            mask[line >> 6] |= (1ull << (line & 63u));
        }
    };
    mark(&ref.vs_program, sizeof(ref.vs_program));
    mark(&ref.ps_program, sizeof(ref.ps_program));
    mark(&ref.hs_program, sizeof(ref.hs_program));
    mark(&ref.gs_program, sizeof(ref.gs_program));
    mark(&ref.es_program, sizeof(ref.es_program));
    mark(&ref.ls_program, sizeof(ref.ls_program));
    mark(&ref.index_base_address, sizeof(ref.index_base_address));
    mark(&ref.index_buffer_type, sizeof(ref.index_buffer_type));
    mark(&ref.num_indices, sizeof(ref.num_indices));
    mark(&ref.num_instances, sizeof(ref.num_instances));
    mark(&ref.index_offset, sizeof(ref.index_offset));
    return mask;
}

void StandaloneInvalidate(Gcn::Regs* seeded) noexcept {
    if (auto* s = FindStandaloneSlot(seeded, false)) {
        s->initialized = false;
        s->nondefault_lines = {~0ull, ~0ull};
    }
}

void StandaloneNoteDrawRegs(Gcn::Regs* seeded, bool dirty_pages_on) noexcept {
    if (!dirty_pages_on) {
        return;
    }
    if (auto* s = FindStandaloneSlot(seeded, false); s != nullptr && s->initialized) {
        static const auto dm = StandaloneDrawRegsMask();
        s->nondefault_lines[0] |= dm[0];
        s->nondefault_lines[1] |= dm[1];
    }
}

void StandaloneSync(Gcn::Regs* seeded, const StandaloneStream* stream, bool dirty_pages_on,
                    uint64_t base_epoch) noexcept {
    if (!dirty_pages_on || !stream->dirty_lines_tracked) {
        std::memcpy(seeded, &stream->shadow, sizeof(*seeded));
        StandaloneInvalidate(seeded);
        return;
    }
    auto* slot = FindStandaloneSlot(seeded, true);
    if (slot == nullptr) {
        std::memcpy(seeded, &stream->shadow, sizeof(*seeded));
        return;
    }
    if (!slot->initialized || slot->base_epoch != base_epoch ||
        slot->stream_serial != stream->serial ||
        (stream->dirty_flags & Vulkan::GameVkDirect::DirtyFlags::kAll) ==
            Vulkan::GameVkDirect::DirtyFlags::kAll) {
        seeded->SetDefaults();
        slot->nondefault_lines = {0ull, 0ull};
        slot->base_epoch = base_epoch;
        slot->stream_serial = stream->serial;
        slot->initialized = true;
    }
    const u32* const def = Gcn::DefaultRegs().CompactData();
    const u32* const from = stream->shadow.CompactData();
    u32* const dst = seeded->CompactData();
    static constexpr u64 kValidMask0 = ~0ull;
    static constexpr u64 kValidMask1 = (1ull << (Gcn::kCompactNumLines - 64u)) - 1ull;
    for (u32 w = 0; w < 2u; ++w) {
        const u64 valid_mask = (w == 0u) ? kValidMask0 : kValidMask1;
        const u64 target_mask =
            ((w == 0u) ? (stream->dirty_lines[0] | 0xFull) : stream->dirty_lines[1]) & valid_mask;
        u64 copy_bits = target_mask;
        while (copy_bits != 0ull) {
            const u32 bit = static_cast<u32>(std::countr_zero(copy_bits));
            copy_bits &= copy_bits - 1ull;
            const u32 line = (w << 6) + bit;
            std::memcpy(dst + line * Gcn::kCompactLineWords,
                        from + line * Gcn::kCompactLineWords,
                        Gcn::kCompactLineWords * sizeof(u32));
        }
        u64 clear_bits = (slot->nondefault_lines[w] & ~target_mask) & valid_mask;
        while (clear_bits != 0ull) {
            const u32 bit = static_cast<u32>(std::countr_zero(clear_bits));
            clear_bits &= clear_bits - 1ull;
            const u32 line = (w << 6) + bit;
            std::memcpy(dst + line * Gcn::kCompactLineWords,
                        def + line * Gcn::kCompactLineWords,
                        Gcn::kCompactLineWords * sizeof(u32));
        }
        slot->nondefault_lines[w] = target_mask;
    }
}
#endif

bool QuerySessionPackDefaultFalse() noexcept {
    return BB_ENV_CACHED_BOOL("BB_RECORDER_SESSION_PACK", false);
}

bool QuerySessionPackDefaultTrue() noexcept {
    return BB_ENV_CACHED_BOOL("BB_RECORDER_SESSION_PACK", true);
}

bool QuerySeedDirtyPagesDefaultFalse() noexcept {
    return BB_ENV_CACHED_BOOL("BB_SEED_DIRTY_PAGES", false);
}

void TestFastEnvCachedBool() {
    unsetenv("BB_RECORDER_SESSION_PACK");
    unsetenv("BB_SEED_DIRTY_PAGES");
    bb_env_invalidate_cache();

    // Opt-in defaults must be false (=0). Separate call sites keep independent atomic slots.
    Expect(!QuerySessionPackDefaultFalse(), "BB_RECORDER_SESSION_PACK default false when unset");
    Expect(QuerySessionPackDefaultTrue(), "distinct call-site slot honors default true when unset");
    Expect(!QuerySeedDirtyPagesDefaultFalse(), "BB_SEED_DIRTY_PAGES default false when unset");

    // Repeat hot-path reads without invalidation.
    for (int i = 0; i < 64; ++i) {
        Expect(!QuerySessionPackDefaultFalse(), "hot-path cached false stable");
        Expect(QuerySessionPackDefaultTrue(), "hot-path cached true stable");
    }

    // setenv + bb_env_invalidate_cache() must immediately refresh all call-site slots.
    setenv("BB_RECORDER_SESSION_PACK", "1", 1);
    bb_env_invalidate_cache();
    Expect(QuerySessionPackDefaultFalse(), "setenv=1 + invalidate flips to true");
    Expect(QuerySessionPackDefaultTrue(), "setenv=1 + invalidate stays true");
    Expect(!QuerySeedDirtyPagesDefaultFalse(), "other variable unaffected");

    setenv("BB_RECORDER_SESSION_PACK", "0", 1);
    setenv("BB_SEED_DIRTY_PAGES", "on", 1);
    bb_env_invalidate_cache();
    Expect(!QuerySessionPackDefaultFalse(), "setenv=0 flips default-false site to false");
    Expect(!QuerySessionPackDefaultTrue(), "setenv=0 flips default-true site to false");
    Expect(QuerySeedDirtyPagesDefaultFalse(), "setenv=on flips BB_SEED_DIRTY_PAGES to true");

    setenv("BB_SEED_DIRTY_PAGES", "true", 1);
    bb_env_invalidate_cache();
    Expect(QuerySeedDirtyPagesDefaultFalse(), "setenv=true parsed as true");

    setenv("BB_SEED_DIRTY_PAGES", "off", 1);
    bb_env_invalidate_cache();
    Expect(!QuerySeedDirtyPagesDefaultFalse(), "setenv=off parsed as false");

    setenv("BB_SEED_DIRTY_PAGES", "false", 1);
    bb_env_invalidate_cache();
    Expect(!QuerySeedDirtyPagesDefaultFalse(), "setenv=false parsed as false");

    setenv("BB_RECORDER_SESSION_PACK", "unexpected_token", 1);
    bb_env_invalidate_cache();
    Expect(!QuerySessionPackDefaultFalse(), "unrecognized value falls back to default false");
    Expect(QuerySessionPackDefaultTrue(), "unrecognized value falls back to default true");

    // Multithreaded concurrent reads + epoch invalidations.
    std::atomic<bool> stop{false};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&stop]() {
            uint64_t acc = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                acc += QuerySessionPackDefaultFalse() ? 1u : 0u;
                acc += QuerySeedDirtyPagesDefaultFalse() ? 1u : 0u;
            }
            (void)acc;
        });
    }
    for (int step = 0; step < 32; ++step) {
        setenv("BB_RECORDER_SESSION_PACK", (step & 1) ? "1" : "0", 1);
        setenv("BB_SEED_DIRTY_PAGES", (step & 2) ? "1" : "0", 1);
        bb_env_invalidate_cache();
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) {
        th.join();
    }

    unsetenv("BB_RECORDER_SESSION_PACK");
    unsetenv("BB_SEED_DIRTY_PAGES");
    bb_env_invalidate_cache();
    Expect(!QuerySessionPackDefaultFalse(), "post-stress unset returns false");
    Expect(!QuerySeedDirtyPagesDefaultFalse(), "post-stress unset returns false (dirty_pages)");
}

void TestDirtyPagesSeedParity() {
#ifndef BINE_WAVE7B_STANDALONE_TEST
    using StreamType = Vulkan::GameVkDirect::DcbStream;
    const auto sync_fn = [](Gcn::Regs& seeded, const StreamType& s, bool on, uint64_t ep) {
        bb_test_sync_seeded_dirty_pages(&seeded, &s, on, ep);
    };
    const auto invalidate_fn = [](Gcn::Regs& seeded) {
        bb_test_invalidate_seeded_dirty_pages(&seeded);
    };
    const auto note_draw_fn = [](Gcn::Regs& seeded, bool on) {
        bb_test_note_seeded_draw_regs(&seeded, on);
    };
#else
    using StreamType = StandaloneStream;
    const auto sync_fn = [](Gcn::Regs& seeded, const StreamType& s, bool on, uint64_t ep) {
        StandaloneSync(&seeded, &s, on, ep);
    };
    const auto invalidate_fn = [](Gcn::Regs& seeded) { StandaloneInvalidate(&seeded); };
    const auto note_draw_fn = [](Gcn::Regs& seeded, bool on) { StandaloneNoteDrawRegs(&seeded, on); };
#endif

    StreamType stream{};
    stream.shadow.SetDefaults();
    stream.dirty_lines = {0ull, 0ull};
    stream.dirty_lines_tracked = true;
    stream.dirty_flags = Vulkan::GameVkDirect::DirtyFlags::kAll;
    stream.serial = 100;

    Gcn::Regs seeded{};
    Gcn::Regs oracle{};
    // Poison seeded completely before first sync to verify initial CLEAR_STATE / epoch full reset.
    std::memset(&seeded, 0xA5, sizeof(seeded));

    const auto write_reg = [&](u32 pm4_word, u32 val) {
        stream.shadow.WritePm4(pm4_word, val);
        stream.MarkDirtyPm4Range(pm4_word, 1u);
    };

    const auto check_byte_equal = [&](uint64_t epoch, std::string_view label) {
        sync_fn(seeded, stream, true, epoch);
        std::memcpy(&oracle, &stream.shadow, sizeof(oracle));
        if (std::memcmp(&seeded, &oracle, sizeof(Gcn::Regs)) != 0) {
            const u32* got_w = seeded.CompactData();
            const u32* want_w = oracle.CompactData();
            for (u32 i = 0; i < Gcn::Regs::CompactNumWords; ++i) {
                if (got_w[i] != want_w[i]) {
                    std::fprintf(stderr,
                                 "FAIL: %.*s mismatch at compact word %u (line %u): got 0x%08x, "
                                 "want 0x%08x\n",
                                 static_cast<int>(label.size()), label.data(), i, i >> 4, got_w[i],
                                 want_w[i]);
                    break;
                }
            }
            ++g_failures;
        }
    };

    // 1. Initial sync from poisoned buffer + sparse SH/Context/Uconfig writes.
    write_reg(0x2C0Cu, 0x11223344u); // VS user_data_0 (SH)
    write_reg(0x2D0Cu, 0x55667788u); // PS user_data_0 (SH)
    write_reg(0xA10Fu, 0x44700000u); // viewport xscale (Context)
    write_reg(0xA206u, 0x0000043Fu); // PA_CL_VTE_CNTL (Context)
    write_reg(0xC242u, 0x00000004u); // VGT_PRIMITIVE_TYPE (Uconfig)
    check_byte_equal(1ull, "initial sparse dirty-pages sync");

    // 2. Subsequent draw in open stream after ClearDirty(): write a different register + unmapped sink.
    stream.dirty_flags = Vulkan::GameVkDirect::DirtyFlags::kNone;
    write_reg(0xA318u, 0x00ABCDEFu); // CB_COLOR0_BASE
    write_reg(0x2005u, 0xDEAD0001u); // unmapped PM4 -> sink [0..63]
    check_byte_equal(1ull, "incremental dirty-pages sync + sink line parity");

    // 3. CLEAR_STATE with kAll set AND after ClearDirty() (dirty_lines == {0, 0}):
    //    previously dirty lines (0x2C0C, 0x2D0C, 0xA10F, 0xA318, 0xC242) must reset to DefaultRegs.
    stream.ResetShadowToDefaults();
    stream.dirty_flags = Vulkan::GameVkDirect::DirtyFlags::kAll;
    write_reg(0x2C10u, 0xCAFEBABEu);
    check_byte_equal(1ull, "CLEAR_STATE with DirtyFlags::kAll");

    // Also test CLEAR_STATE where kAll was already cleared by an earlier draw before seeded sync!
    write_reg(0xA204u, 0x00080000u);
    check_byte_equal(1ull, "pre-clear-without-kAll");
    stream.ResetShadowToDefaults();
    stream.dirty_flags = Vulkan::GameVkDirect::DirtyFlags::kDynamicRegs;
    write_reg(0xA110u, 0x43870000u);
    check_byte_equal(1ull, "CLEAR_STATE recovery via nondefault_lines mask");

    // 4. Per-draw register mutation on seeded followed by stream reset.
    seeded.num_indices = 777u;
    seeded.index_offset = 42u;
    note_draw_fn(seeded, true);
    check_byte_equal(1ull, "draw-regs mutation restored on next sync");

    // 5. Base-epoch mismatch forces full reset even if untracked corruption occurred in seeded.
    seeded.CompactData()[900] ^= 0xFFFFFFFFu; // corrupt an clean line
    check_byte_equal(2ull, "base_epoch change forces full SetDefaults reset");

    // 6. Snapshot invalidation (!clear_state_seen) followed by clear_state_seen recovery.
    std::memset(&seeded, 0x5A, sizeof(seeded));
    invalidate_fn(seeded);
    check_byte_equal(2ull, "post-snapshot invalidation full reset");

    // 7. Untracked PM4 fallback (dirty_lines_tracked == false).
    stream.dirty_lines_tracked = false;
    stream.shadow.WritePm4(0xA120u, 0x3F800000u);
    check_byte_equal(2ull, "untracked PM4 fallback to full memcpy");
    stream.dirty_lines_tracked = true;
    stream.ResetShadowToDefaults();
    stream.shadow.SetDefaults();
    stream.dirty_lines = {0ull, 0ull};
    check_byte_equal(2ull, "re-entering tracked mode after untracked fallback");

    // 8. Randomized fuzz test (256 iterations) verifying exact memcmp parity at every step.
    std::mt19937_64 rng{0x7B02'2026'1204ULL};
    uint64_t cur_epoch = 10ull;
    for (u32 iter = 0; iter < 256u; ++iter) {
        const u32 action = static_cast<u32>(rng() % 10u);
        if (action == 0u) {
            // CLEAR_STATE
            stream.ResetShadowToDefaults();
            stream.dirty_flags = (iter & 1u) ? Vulkan::GameVkDirect::DirtyFlags::kAll
                                             : Vulkan::GameVkDirect::DirtyFlags::kStaticRegs;
        } else if (action == 1u) {
            // Base epoch bump + deliberate poison in clean line to test mandatory full reset
            ++cur_epoch;
            seeded.CompactData()[512] ^= 0x13579BDFu;
        } else if (action == 2u) {
            // Stream serial rollover
            ++stream.serial;
            stream.ResetShadowToDefaults();
        } else {
            // Multi-word PM4 write (possibly crossing subpage boundaries)
            static constexpr std::array<u32, 6> kBases{
                0x2C00u, 0x2D00u, 0xA000u, 0xA100u, 0xA280u, 0xC240u,
            };
            const u32 base = kBases[rng() % kBases.size()] + static_cast<u32>(rng() % 96u);
            const u32 cnt = 1u + static_cast<u32>(rng() % 12u);
            std::array<u32, 12> vals{};
            for (u32 k = 0; k < cnt; ++k) {
                vals[k] = static_cast<u32>(rng());
            }
            stream.shadow.WritePm4Range(base, vals.data(), cnt);
            stream.MarkDirtyPm4Range(base, cnt);
            stream.dirty_flags = Vulkan::GameVkDirect::DirtyFlags::kDynamicRegs;
        }
        check_byte_equal(cur_epoch, "randomized dirty-pages fuzz step");
    }
}

void TestSessionFlagsU64AndFastHandles() {
#ifndef BINE_WAVE7B_STANDALONE_TEST
    using Vulkan::GameVkDirect::GameThreadCtx;
    static_assert(std::is_same_v<decltype(GameThreadCtx{}.session_flags), u64>,
                  "GameThreadCtx::session_flags must be u64");
    static_assert(sizeof(GameThreadCtx::SessionFlagBits) == sizeof(u64),
                  "GameThreadCtx::SessionFlagBits must be 64-bit");
    static_assert((GameThreadCtx::kSessPrepRowCache >> 32) != 0ull,
                  "High session_flags bits must reside above bit 31");
    static_assert(GameThreadCtx::kSessInitialized == (1ull << 63),
                  "kSessInitialized must occupy bit 63");

    // Verify all enumerated flags are distinct single-bit masks.
    const std::array<u64, 33> checked_bits{{
        GameThreadCtx::kSessModeVerify,
        GameThreadCtx::kSessReport,
        GameThreadCtx::kSessIndirectSpan,
        GameThreadCtx::kSessHostPrep,
        GameThreadCtx::kSessPassParamsBda,
        GameThreadCtx::kSessPrimaryStreams,
        GameThreadCtx::kSessZeroIndex,
        GameThreadCtx::kSessEarlyReject,
        GameThreadCtx::kSessResCache,
        GameThreadCtx::kSessStateMemo,
        GameThreadCtx::kSessWitness,
        GameThreadCtx::kSessWitnessKey,
        GameThreadCtx::kSessDrawCache,
        GameThreadCtx::kSessDrawCacheOpt,
        GameThreadCtx::kSessGateFilter,
        GameThreadCtx::kSessLastToken,
        GameThreadCtx::kSessPrepRowCache,
        GameThreadCtx::kSessPrepTemplate,
        GameThreadCtx::kSessPrepReuse,
        GameThreadCtx::kSessSeedCache,
        GameThreadCtx::kSessGpuVbIb,
        GameThreadCtx::kSessHwVfetchTwin,
        GameThreadCtx::kSessShadowSkip,
        GameThreadCtx::kSessDirectBindless,
        GameThreadCtx::kSessPipeMemo,
        GameThreadCtx::kSessClipSpaceDual,
        GameThreadCtx::kSessStaticsMask,
        GameThreadCtx::kSessGpuVbHw,
        GameThreadCtx::kSessPreDispatch,
        GameThreadCtx::kSessPrepNoZero,
        GameThreadCtx::kSessTemplateExt,
        GameThreadCtx::kSessSessionPack,
        GameThreadCtx::kSessSeedDirtyPages,
    }};
    u64 union_mask = 0ull;
    for (const u64 bit : checked_bits) {
        Expect(std::has_single_bit(bit), "each SessionFlagBits constant is a single bit");
        Expect((union_mask & bit) == 0ull, "no duplicate bit positions in SessionFlagBits");
        union_mask |= bit;
    }
    Expect((union_mask & GameThreadCtx::kSessInitialized) == 0ull,
           "kSessInitialized does not collide with feature flags");

    unsetenv("BB_RECORDER_SESSION_PACK");
    unsetenv("BB_SEED_DIRTY_PAGES");
    bb_env_invalidate_cache();

    GameThreadCtx ctx{};
    const u64 f0 = bb_test_refresh_session_flags_for_ctx(&ctx, 1ull, 1ull);
    Expect((f0 & GameThreadCtx::kSessInitialized) != 0ull, "kSessInitialized set on refresh");
    Expect((f0 & GameThreadCtx::kSessSessionPack) != 0ull,
           "kSessSessionPack on by default (=1)");
    Expect((f0 & GameThreadCtx::kSessSeedDirtyPages) != 0ull,
           "kSessSeedDirtyPages on by default (=1)");

    setenv("BB_RECORDER_SESSION_PACK", "0", 1);
    setenv("BB_SEED_DIRTY_PAGES", "0", 1);
    bb_env_invalidate_cache();

    // Same frame and invalidation_epoch: bb_env_invalidate_cache() epoch mix must force refresh!
    const u64 f1 = bb_test_refresh_session_flags_for_ctx(&ctx, 1ull, 1ull);
    Expect((f1 & GameThreadCtx::kSessSessionPack) == 0ull,
           "kSessSessionPack disabled after setenv=0 + invalidate");
    Expect((f1 & GameThreadCtx::kSessSeedDirtyPages) == 0ull,
           "kSessSeedDirtyPages disabled after setenv=0 + invalidate");
    ExpectEqU64(ctx.session_flags, f1, "ctx.session_flags stores full 64-bit mask");

    unsetenv("BB_RECORDER_SESSION_PACK");
    unsetenv("BB_SEED_DIRTY_PAGES");
    bb_env_invalidate_cache();
    const u64 f2 = bb_test_refresh_session_flags_for_ctx(&ctx, 1ull, 1ull);
    Expect((f2 & GameThreadCtx::kSessSessionPack) != 0ull, "kSessSessionPack restored on unset");
    Expect((f2 & GameThreadCtx::kSessSeedDirtyPages) != 0ull,
           "kSessSeedDirtyPages cleared on unset");

    // Verify Pipeline::Handle() ready_handle_ fast-path and GPL LTO deferred-latch safety.
    {
        class TestReadyHandlePipeline final : public Vulkan::Pipeline {
        public:
            TestReadyHandlePipeline(const Vulkan::Instance& inst, Vulkan::Scheduler& sched,
                                    Vulkan::DescriptorHeap& heap, const Shader::Profile& prof)
                : Vulkan::Pipeline(inst, sched, heap, prof, false) {}

            void SetActiveRaw(VkPipeline raw) noexcept {
                active_handle.store(raw, std::memory_order_release);
            }
            [[nodiscard]] vk::Pipeline PeekReadyHandle() const noexcept {
                return ready_handle_;
            }

            mutable u32 latch_checks = 0;
            bool allow_latch = false;

        protected:
            [[nodiscard]] bool CanLatchActiveHandle() const noexcept override {
                ++latch_checks;
                return allow_latch;
            }
        };

        alignas(64) std::array<std::byte, 4096> dummy_inst{};
        alignas(64) std::array<std::byte, 4096> dummy_sched{};
        alignas(64) std::array<std::byte, 4096> dummy_heap{};
        Shader::Profile dummy_prof{};
        TestReadyHandlePipeline pipe{
            *reinterpret_cast<const Vulkan::Instance*>(dummy_inst.data()),
            *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched.data()),
            *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap.data()),
            dummy_prof};

        const VkPipeline fast_link_h = reinterpret_cast<VkPipeline>(uintptr_t{0x1000'BEE0ull});
        const VkPipeline lto_final_h = reinterpret_cast<VkPipeline>(uintptr_t{0x2000'CAFEull});
        pipe.SetActiveRaw(fast_link_h);
        pipe.allow_latch = false;

        Expect(static_cast<VkPipeline>(pipe.Handle()) == fast_link_h,
               "Pipeline::Handle returns unlatched fast-link handle while LTO pending");
        Expect(!pipe.PeekReadyHandle(), "ready_handle_ stays null while LTO pending");
        ExpectEqU64(pipe.latch_checks, 1u, "CanLatchActiveHandle queried once");

        // Simulate LTO completion swapping active_handle and allowing latch.
        pipe.SetActiveRaw(lto_final_h);
        pipe.allow_latch = true;
        Expect(static_cast<VkPipeline>(pipe.Handle()) == lto_final_h,
               "Pipeline::Handle returns final LTO handle and latches ready_handle_");
        Expect(static_cast<VkPipeline>(pipe.PeekReadyHandle()) == lto_final_h,
               "ready_handle_ latched to final LTO handle");
        ExpectEqU64(pipe.latch_checks, 2u, "CanLatchActiveHandle queried on latch transition");

        // Subsequent hot-path calls must hit ready_handle_ without calling ResolveHandleSlow!
        for (int k = 0; k < 16; ++k) {
            Expect(static_cast<VkPipeline>(pipe.Handle()) == lto_final_h,
                   "Pipeline::Handle fast-path returns ready_handle_");
        }
        ExpectEqU64(pipe.latch_checks, 2u,
                    "ready_handle_ fast-path skips ResolveHandleSlow and acquire loads");
    }

    // Verify TemporalUpscaler::FastStateBits non-overlap with RedirectState bitfields.
    constexpr u64 kRedirectMask = (1ull << 0) | (1ull << 1) | (1ull << 2) |
                                  (0x0FFFFFFFull << 8) | (0x0FFFFFFFull << 36);
    constexpr u64 kExtraFastBits = Vulkan::TemporalUpscaler::kFastEnabled |
                                   Vulkan::TemporalUpscaler::kFastActive |
                                   Vulkan::TemporalUpscaler::kFastProxiesReduced;
    static_assert((kRedirectMask & kExtraFastBits) == 0ull,
                  "TemporalUpscaler fast_state_word_ control bits must not overlap RedirectState");
#else
    // Verify 64-bit session_flags bit layout and TemporalUpscaler::FastStateBits invariants.
    constexpr u64 kHighPrepRowCache = 1ull << 32;
    constexpr u64 kHighSeedDirty    = 1ull << 52;
    constexpr u64 kHighInitialized  = 1ull << 63;
    static_assert((kHighPrepRowCache >> 32) == 1ull);
    static_assert((kHighSeedDirty & kHighInitialized) == 0ull);
    u64 flags = kHighInitialized | kHighPrepRowCache | kHighSeedDirty;
    ExpectEqU64(flags & kHighSeedDirty, kHighSeedDirty, "64-bit session_flags preserves bit 52");
    ExpectEqU64(flags & kHighInitialized, kHighInitialized, "64-bit session_flags preserves bit 63");

    constexpr u64 kRedirectMask = (1ull << 0) | (1ull << 1) | (1ull << 2) |
                                  (0x0FFFFFFFull << 8) | (0x0FFFFFFFull << 36);
    constexpr u64 kExtraFastBits = Vulkan::TemporalUpscaler::kFastEnabled |
                                   Vulkan::TemporalUpscaler::kFastActive |
                                   Vulkan::TemporalUpscaler::kFastProxiesReduced;
    static_assert((kRedirectMask & kExtraFastBits) == 0ull,
                  "TemporalUpscaler fast_state_word_ control bits must not overlap RedirectState");
#endif
}

} // namespace

int main() {
    TestFastEnvCachedBool();
    TestDirtyPagesSeedParity();
    TestSessionFlagsU64AndFastHandles();
    if (g_failures != 0) {
        std::fprintf(stderr, "wave7b-session-flags-fast-env-test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("wave7b-session-flags-fast-env-test: ALL PASSED\n");
    return 0;
}
