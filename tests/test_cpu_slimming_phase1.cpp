// SPDX-FileCopyrightText: Copyright 2026 bine-ps4 contributors
// SPDX-License-Identifier: MPL-2.0
// Unit tests for Phase 1 CPU-overhead slimming: consteval kSnapshotSlotTable,
// kRegDirtyInfoTable, single-pass register classification, and NoteLibSetReg visibility.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s16 = std::int16_t;
using s32 = std::int32_t;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// Mirror the exact snapshot ranges & consteval tables from game_vk_state.h / game_vk_dirty_cache.h
// so this test builds standalone without Vulkan/fmt host dependencies.
constexpr u32 kNumRegs = 0xD000u;

struct SnapshotRange {
    u32 first;
    u32 last;
};

inline constexpr std::array<SnapshotRange, 22> kSnapshotRanges{{
    {0xA000, 0xA00E}, {0xA010, 0xA018}, {0xA080, 0xA083}, {0xA08E, 0xA092},
    {0xA094, 0xA0D4}, {0xA103, 0xA104}, {0xA105, 0xA10E}, {0xA10F, 0xA16F},
    {0xA16F, 0xA187}, {0xA191, 0xA1B9}, {0xA1C3, 0xA1C6}, {0xA1E0, 0xA1E8},
    {0xA200, 0xA208}, {0xA282, 0xA283}, {0xA292, 0xA293}, {0xA2A5, 0xA2A6},
    {0xA2A8, 0xA2AA}, {0xA2D5, 0xA2D7}, {0xA2DF, 0xA2E4}, {0xA2F8, 0xA2F9},
    {0xA318, 0xA390}, {0xC242, 0xC243},
}};

constexpr s32 LinearSnapshotSlot(u32 word) noexcept {
    u32 base = 0;
    for (const SnapshotRange& r : kSnapshotRanges) {
        if (word >= r.first && word < r.last) {
            return s32(base + (word - r.first));
        }
        base += r.last - r.first;
    }
    return -1;
}

inline constexpr u32 kSnapshotTableBegin = 0xA000u;
inline constexpr u32 kSnapshotTableEnd = 0xC243u;

consteval std::array<s16, kSnapshotTableEnd - kSnapshotTableBegin> BuildSnapshotSlotTable() noexcept {
    std::array<s16, kSnapshotTableEnd - kSnapshotTableBegin> table{};
    for (s16& s : table) {
        s = -1;
    }
    u32 base = 0;
    for (const SnapshotRange& r : kSnapshotRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            table[w - kSnapshotTableBegin] = s16(base + (w - r.first));
        }
        base += r.last - r.first;
    }
    return table;
}

inline constexpr auto kSnapshotSlotTable = BuildSnapshotSlotTable();

constexpr s32 FastSnapshotSlot(u32 word) noexcept {
    if (word >= kSnapshotTableBegin && word < kSnapshotTableEnd) {
        return s32(kSnapshotSlotTable[word - kSnapshotTableBegin]);
    }
    return -1;
}

constexpr bool IsTargetHintReg(u32 word) noexcept {
    if (word == 0xA010u) {
        return true;
    }
    if (word >= 0xA318u && word < 0xA390u) {
        const u32 off = word - 0xA318u;
        return (off % 0xFu) == 0u || (off % 0xFu) == 7u;
    }
    return false;
}

constexpr u32 StaticSeedWordMask(u32 word, bool mask_statics = true) noexcept {
    if (FastSnapshotSlot(word) < 0) {
        return 0u;
    }
    switch (word) {
    case 0xA205: return mask_statics ? 0x000800F8u : ~0u;
    case 0xA204: return mask_statics ? 0x0C09003Fu : ~0u;
    case 0xA003: return mask_statics ? 0x00020000u : ~0u;
    case 0xA202: return mask_statics ? 0x00FF0078u : ~0u;
    case 0xA2D6: return mask_statics ? 0x000FFFFFu : ~0u;
    case 0xA010:
    case 0xA011:
    case 0xA2D5:
    case 0xC242:
    case 0xA203:
    case 0xA08E:
    case 0xA08F:
    case 0xA1C3:
    case 0xA1C4:
    case 0xA1C5:
    case 0xA207:
    case 0xA2A8:
    case 0xA2A9:
    case 0xA2F8:
    case 0xA012:
    case 0xA013:
        return ~0u;
    default:
        break;
    }
    if ((word >= 0xA16F && word < 0xA187) || (word >= 0xA191 && word < 0xA1B9) ||
        (word >= 0xA1E0 && word < 0xA1E8)) {
        return ~0u;
    }
    if (word >= 0xA318 && word < 0xA390) {
        const u32 off = (word - 0xA318) % 15;
        return (off == 0 || off == 4 || off == 5) ? ~0u : 0u;
    }
    return 0u;
}

namespace DirtyFlags {
[[maybe_unused]] inline constexpr u32 kNone = 0u;
inline constexpr u32 kPrograms    = 1u << 0;
inline constexpr u32 kStaticRegs  = 1u << 1;
inline constexpr u32 kDynamicRegs = 1u << 2;
inline constexpr u32 kPassTargets = 1u << 3;
inline constexpr u32 kVsUd        = 1u << 4;
inline constexpr u32 kPsUd        = 1u << 5;
inline constexpr u32 kAuxUd       = 1u << 6;
inline constexpr u32 kIndexState  = 1u << 7;
inline constexpr u32 kInstances   = 1u << 8;
inline constexpr u32 kMaterialMask = kPrograms | kStaticRegs | kPassTargets | kAuxUd;
} // namespace DirtyFlags

struct RegDirtyInfo {
    static constexpr u8 kInSnapshot    = 1u << 0;
    static constexpr u8 kHasStaticMask = 1u << 1;
    static constexpr u8 kIsTargetHint  = 1u << 2;
    static constexpr u8 kIsPgmLo       = 1u << 3;
    static constexpr u8 kIsPgmHi       = 1u << 4;
    static constexpr u8 kIsStageEn     = 1u << 5;
    static constexpr u8 kIsVsUd        = 1u << 6;
    static constexpr u8 kIsPsUd        = 1u << 7;

    u16 dirty_flags = 0;
    u8 flags = 0;
    u8 ud_slot = 0xFFu;
};

consteval std::array<RegDirtyInfo, kNumRegs> BuildRegDirtyInfoTable() noexcept {
    std::array<RegDirtyInfo, kNumRegs> table{};
    for (const SnapshotRange& r : kSnapshotRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            RegDirtyInfo& info = table[w];
            info.flags |= RegDirtyInfo::kInSnapshot;
            if (StaticSeedWordMask(w, true) != 0u || StaticSeedWordMask(w, false) != 0u) {
                info.flags |= RegDirtyInfo::kHasStaticMask;
                info.dirty_flags |= u16(DirtyFlags::kStaticRegs);
            } else {
                info.dirty_flags |= u16(DirtyFlags::kDynamicRegs);
            }
            if (w == 0xA000u || (w >= 0xA010u && w < 0xA018u) || w == 0xA08Eu ||
                (w >= 0xA318u && w < 0xA390u)) {
                info.dirty_flags |= u16(DirtyFlags::kPassTargets);
            }
            if (IsTargetHintReg(w)) {
                info.flags |= RegDirtyInfo::kIsTargetHint;
            }
        }
    }
    table[0xA2D5u].flags |= RegDirtyInfo::kIsStageEn;
    table[0xA2D5u].dirty_flags |= u16(DirtyFlags::kPrograms | DirtyFlags::kStaticRegs);
    for (u32 stage = 0; stage < 6; ++stage) {
        const u32 pgm_base = 0x2C08u + stage * 0x40u;
        table[pgm_base + 0u].flags |= RegDirtyInfo::kIsPgmLo;
        table[pgm_base + 0u].dirty_flags |= u16(DirtyFlags::kPrograms);
        table[pgm_base + 1u].flags |= RegDirtyInfo::kIsPgmHi;
        table[pgm_base + 1u].dirty_flags |= u16(DirtyFlags::kPrograms);
        table[pgm_base + 2u].dirty_flags |= u16(DirtyFlags::kPrograms);
        table[pgm_base + 3u].dirty_flags |= u16(DirtyFlags::kPrograms);
        for (u32 slot = 0; slot < 16u; ++slot) {
            RegDirtyInfo& info = table[pgm_base + 4u + slot];
            info.ud_slot = u8(slot);
            if (stage == 0u) {
                info.flags |= RegDirtyInfo::kIsPsUd;
                info.dirty_flags |= u16(DirtyFlags::kPsUd);
            } else if (stage == 1u) {
                info.flags |= RegDirtyInfo::kIsVsUd;
                info.dirty_flags |= u16(DirtyFlags::kVsUd);
            } else {
                info.dirty_flags |= u16(DirtyFlags::kAuxUd);
            }
        }
    }
    table[0xA102u].dirty_flags |= u16(DirtyFlags::kIndexState);
    table[0xA1F9u].dirty_flags |= u16(DirtyFlags::kIndexState);
    table[0xA1FAu].dirty_flags |= u16(DirtyFlags::kIndexState);
    table[0xA29Eu].dirty_flags |= u16(DirtyFlags::kIndexState);
    table[0xA29Fu].dirty_flags |= u16(DirtyFlags::kIndexState);
    table[0xC24Du].dirty_flags |= u16(DirtyFlags::kInstances);
    return table;
}

inline constexpr auto kRegDirtyInfoTable = BuildRegDirtyInfoTable();

void TestSnapshotTableExhaustive() {
    for (u32 w = 0; w < kNumRegs; ++w) {
        Check(FastSnapshotSlot(w) == LinearSnapshotSlot(w),
              "kSnapshotSlotTable matches linear scan for every register");
    }
    Check(FastSnapshotSlot(0xD000u) == -1, "out-of-range word returns -1");
}

void TestRegDirtyTableExhaustive() {
    for (u32 w = 0; w < kNumRegs; ++w) {
        const RegDirtyInfo info = kRegDirtyInfoTable[w];
        Check(((info.flags & RegDirtyInfo::kInSnapshot) != 0) == (LinearSnapshotSlot(w) >= 0),
              "kInSnapshot matches LinearSnapshotSlot");
        Check(((info.flags & RegDirtyInfo::kIsTargetHint) != 0) == IsTargetHintReg(w),
              "kIsTargetHint matches IsTargetHintReg");
    }
    // VS UD slot 5 = 0x2C4C + 5 = 0x2C51
    const RegDirtyInfo vs5 = kRegDirtyInfoTable[0x2C51u];
    Check((vs5.flags & RegDirtyInfo::kIsVsUd) != 0 && vs5.ud_slot == 5u, "VS UD slot 5 metadata");
    Check((vs5.dirty_flags & DirtyFlags::kVsUd) != 0, "VS UD sets kVsUd");
    Check((vs5.dirty_flags & DirtyFlags::kMaterialMask) == 0,
          "VS UD does not unconditionally set kMaterialMask");

    // PS UD slot 12 = 0x2C0C + 12 = 0x2C18
    const RegDirtyInfo ps12 = kRegDirtyInfoTable[0x2C18u];
    Check((ps12.flags & RegDirtyInfo::kIsPsUd) != 0 && ps12.ud_slot == 12u, "PS UD slot 12 metadata");
    Check((ps12.dirty_flags & DirtyFlags::kMaterialMask) == 0,
          "PS UD does not unconditionally set kMaterialMask");

    // Program LO/HI & stage enable
    Check((kRegDirtyInfoTable[0x2C48u].flags & RegDirtyInfo::kIsPgmLo) != 0, "VS PGM_LO");
    Check((kRegDirtyInfoTable[0x2C49u].flags & RegDirtyInfo::kIsPgmHi) != 0, "VS PGM_HI");
    Check((kRegDirtyInfoTable[0xA2D5u].flags & RegDirtyInfo::kIsStageEn) != 0, "VGT_SHADER_STAGES_EN");
}

void TestSinglePassDirtyAndDeltaSemantics() {
    std::array<u32, kNumRegs> shadow{};
    std::array<u64, (kNumRegs + 63) / 64> known{};
    std::vector<u32> written_snapshot{};
    std::vector<std::pair<u32, u32>> delta_writes{};
    u64 seed_ver = 0, static_ver = 0, dyn_ver = 0;
    u32 dirty_flags = 0;
    u16 dirty_vs = 0, dirty_ps = 0;

    auto write_batch = [&](u32 first, u32 count, const u32* vals) {
        bool seed_ch = false, static_ch = false, dyn_ch = false;
        for (u32 i = 0; i < count; ++i) {
            const u32 w = first + i;
            const u32 old_v = shadow[w];
            const u32 new_v = vals[i];
            const u64 kbit = u64{1} << (w & 63u);
            u64& kw = known[w >> 6];
            const bool was_known = (kw & kbit) != 0;
            const RegDirtyInfo info = kRegDirtyInfoTable[w];
            if (!was_known) {
                kw |= kbit;
                if (info.flags & RegDirtyInfo::kInSnapshot) {
                    written_snapshot.push_back(w);
                    seed_ch = true;
                    if ((info.flags & RegDirtyInfo::kHasStaticMask) &&
                        StaticSeedWordMask(w, true) != 0) {
                        static_ch = true;
                    } else {
                        dyn_ch = true;
                    }
                }
                dirty_flags |= info.dirty_flags;
                if (info.flags & RegDirtyInfo::kIsVsUd) dirty_vs |= u16(1u << info.ud_slot);
                if (info.flags & RegDirtyInfo::kIsPsUd) dirty_ps |= u16(1u << info.ud_slot);
            }
            if (old_v != new_v) {
                shadow[w] = new_v;
                if (was_known) {
                    if (info.flags & RegDirtyInfo::kInSnapshot) {
                        seed_ch = true;
                        const u32 sm = (info.flags & RegDirtyInfo::kHasStaticMask)
                                           ? StaticSeedWordMask(w, true)
                                           : 0u;
                        if (sm != 0 && ((old_v & sm) != (new_v & sm))) {
                            static_ch = true;
                        } else {
                            dyn_ch = true;
                        }
                    }
                    dirty_flags |= info.dirty_flags;
                    if (info.flags & RegDirtyInfo::kIsVsUd) dirty_vs |= u16(1u << info.ud_slot);
                    if (info.flags & RegDirtyInfo::kIsPsUd) dirty_ps |= u16(1u << info.ud_slot);
                }
                if (info.flags & RegDirtyInfo::kIsStageEn) {
                    seed_ch = true;
                    static_ch = true;
                } else if ((info.flags & RegDirtyInfo::kIsPgmLo) ||
                           ((info.flags & RegDirtyInfo::kIsPgmHi) &&
                            ((old_v & 0xFFu) != (new_v & 0xFFu)))) {
                    seed_ch = true;
                }
            }
            delta_writes.emplace_back(w, new_v);
        }
        if (seed_ch) ++seed_ver;
        if (static_ch) ++static_ver;
        if (dyn_ch) ++dyn_ver;
    };

    // 1. First write of unknown static word with value 0 still bumps seed & static_ver
    const u32 z = 0u;
    write_batch(0xA1E0u, 1, &z);
    Check(seed_ver == 1 && static_ver == 1 && dyn_ver == 0, "unknown static word bumped versions");
    Check(written_snapshot.size() == 1 && written_snapshot[0] == 0xA1E0u, "snapshot word tracked");
    Check(delta_writes.size() == 1, "delta recorded");

    // 2. Rewrite same value on known word: NO version bump, NO dirty bump, YES delta record
    dirty_flags = 0; dirty_vs = 0; dirty_ps = 0;
    write_batch(0xA1E0u, 1, &z);
    Check(seed_ver == 1 && static_ver == 1 && dyn_ver == 0, "known identical write kept versions");
    Check(dirty_flags == 0, "known identical write kept dirty_flags clean");
    Check(delta_writes.size() == 2, "delta still recorded for identical write");

    // 3. Write 4-word VS UD V# at slots 4..7: sets dirty_vs bits 4..7 only, no material mask
    const u32 vsharp[4] = {0x1000u, 0x2000u, 0x3000u, 0x4000u};
    write_batch(0x2C4Cu + 4u, 4, vsharp);
    Check(dirty_vs == 0x00F0u && dirty_ps == 0u, "VS UD slots 4..7 marked dirty");
    Check((dirty_flags & DirtyFlags::kMaterialMask) == 0u, "VS UD did not taint material mask");
}

void TestLibTicketVisibilityAfterConsume() {
    struct Bucket {
        std::atomic<u64> addrs[4]{};
        std::atomic<u32> next_way{0};
    };
    Bucket b{};
    std::atomic<u64> global_stat{0};
    u32 tls_pending = 0;

    auto note = [&](u64 addr) {
        for (u32 w = 0; w < 4; ++w) {
            if (b.addrs[w].load(std::memory_order_relaxed) == addr) {
                if (++tls_pending >= 256u) {
                    global_stat.fetch_add(tls_pending, std::memory_order_relaxed);
                    tls_pending = 0;
                }
                return;
            }
        }
        const u32 way = b.next_way.fetch_add(1, std::memory_order_relaxed) % 4u;
        b.addrs[way].store(addr, std::memory_order_release);
        global_stat.fetch_add(tls_pending + 1u, std::memory_order_relaxed);
        tls_pending = 0;
    };
    auto consume = [&](u64 addr) -> bool {
        for (u32 w = 0; w < 4; ++w) {
            u64 expected = addr;
            if (b.addrs[w].compare_exchange_strong(expected, 0, std::memory_order_acq_rel)) {
                return true;
            }
        }
        return false;
    };

    note(0x100000u);
    for (int i = 0; i < 300; ++i) {
        note(0x100000u); // hits must not lose visibility
    }
    Check(consume(0x100000u), "ticket visible after repeated hits");
    Check(!consume(0x100000u), "second consume returns false");
    note(0x100000u); // re-publish after consume MUST succeed (no stale TLS suppress)
    Check(consume(0x100000u), "re-published ticket visible after consume");
    Check(global_stat.load() >= 257u, "batched stat flushed accurately");
}

} // namespace

int main() {
    TestSnapshotTableExhaustive();
    TestRegDirtyTableExhaustive();
    TestSinglePassDirtyAndDeltaSemantics();
    TestLibTicketVisibilityAfterConsume();
    std::printf("PASS: test_cpu_slimming_phase1\n");
    return 0;
}
