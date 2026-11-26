// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_hot_consts.h"

#include "platform/ps4_core_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

extern "C" std::uint64_t runtime_tsc_frequency(void);
// The guest's VMA table (runtime_memory.c): its kind (direct type, flexible) for class Other.
extern "C" int runtime_memory_vma_info(std::uintptr_t address, int* prot, int* type,
                                       std::uintptr_t* end);

namespace BbHotConsts {

std::atomic<bool> g_census_enabled{false};

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kMapBits = 16; ///< a range is a few dozen KiB: one page entry per 4 KiB
constexpr u32 kMapSlots = 1u << kMapBits;
constexpr u32 kMapMask = kMapSlots - 1;
constexpr u32 kRegionBits = 16; ///< 64 KiB regions in the top list
constexpr u32 kRegionSlots = 1u << kRegionBits;
/// How long a command buffer allocation or a constant dump counts as "recent": the game submits
/// the block at once, and frames may overlap (BB_SUBMIT_AHEAD). Time, not BbStats::gpu_frames:
/// that counter stops with BB_UPSCALER=none.
constexpr u64 kRecentMicroseconds = 250'000;
/// A range's pages are mapped one by one; the allocation hook is capped at 64 KiB and a dump is
/// usually a few pages. A larger range keeps its first pages only (the census says so).
constexpr u32 kMaxRangePages = 32;
/// The guest's layout (src/runtime_memory.c and low.c): host-owned image data and stacks below
/// the user arena, the game's direct/flexible mappings in it.
constexpr u64 kLowMin = 0x0800000000ull;
constexpr u64 kUserMin = 0x1000000000ull;

u64 Now() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

u64 RecentTicks() {
    static const u64 ticks = [] {
        const u64 hz = std::max<u64>(1, runtime_tsc_frequency());
        return std::max<u64>(1, hz * kRecentMicroseconds / 1'000'000);
    }();
    return ticks;
}

u32 MapIndex(u64 address) {
    return u32(((address >> 12) * 0x9E3779B97F4A7C15ull) >> (64 - kMapBits)) & kMapMask;
}

/// A page-map of recently published address ranges: [begin, end) and the time that wrote it.
struct RangeEntry {
    std::atomic<u64> begin{0};
    std::atomic<u64> end{0};
    std::atomic<u64> when{0}; ///< TSC of the publish
};
RangeEntry g_cb_map[kMapSlots];
RangeEntry g_dump_map[kMapSlots];
RangeEntry g_engine_map[kMapSlots];

std::atomic<u64> g_cb_ranges{0};
std::atomic<u64> g_dump_ranges{0};
std::atomic<u64> g_engine_ranges{0};
std::atomic<u64> g_map_pages_skipped{0};
std::atomic<u64> g_map_collisions{0};

void MapRange(RangeEntry* map, u64 begin, u64 size) {
    if (size == 0) {
        size = 1; // a membership marker for one address
    }
    const u64 end = begin + size;
    const u64 now = Now();
    const u64 first_page = begin >> 12;
    const u64 last_page = (end - 1) >> 12;
    u64 pages = 0;
    for (u64 page = first_page; page <= last_page && pages < kMaxRangePages; ++page, ++pages) {
        RangeEntry& entry = map[MapIndex(page << 12)];
        const u64 previous_end = entry.end.load(std::memory_order_relaxed);
        if (previous_end != 0) {
            const u64 previous_begin = entry.begin.load(std::memory_order_relaxed);
            const u64 when = entry.when.load(std::memory_order_relaxed);
            const bool recent = (now >= when ? now - when : when - now) <= RecentTicks();
            if (recent && (previous_begin != begin || previous_end != end)) {
                g_map_collisions.fetch_add(1, std::memory_order_relaxed);
            }
        }
        entry.when.store(now, std::memory_order_relaxed);
        entry.begin.store(begin, std::memory_order_relaxed);
        entry.end.store(end, std::memory_order_release);
    }
    if (last_page - first_page + 1 > kMaxRangePages) {
        g_map_pages_skipped.fetch_add(last_page - first_page + 1 - kMaxRangePages,
                                      std::memory_order_relaxed);
    }
}

bool Covers(const RangeEntry* map, u64 address) {
    const RangeEntry& entry = map[MapIndex(address)];
    const u64 end = entry.end.load(std::memory_order_acquire);
    if (address >= end) {
        return false;
    }
    const u64 begin = entry.begin.load(std::memory_order_relaxed);
    if (address < begin) {
        return false;
    }
    const u64 when = entry.when.load(std::memory_order_relaxed);
    const u64 now = Now();
    return (now >= when ? now - when : when - now) <= RecentTicks();
}

/// The engine ring's laps, per discovered region (Buffer.initAsConstantBuffer addresses). A
/// region is a span of visits; `begin` is its lowest address seen, `top` its high-water mark.
constexpr u32 kEngineRingSlots = 16;
constexpr u64 kEngineRingSpan = 8ull << 20;   ///< two rings are tens of MiB apart
constexpr u64 kEngineRingMinLap = 1ull << 20; ///< no ring evidence below a 1 MiB lap
constexpr u64 kEngineRingStart = 64ull << 10; ///< a lap returns near the region's start
constexpr u64 kEngineRingJump = 64ull << 10;  ///< smaller moves are buffer rebinds, not a lap
struct EngineRingTrack {
    std::atomic<u64> begin{0}; ///< lowest address seen; 0: free slot
    std::atomic<u64> last{0};
    std::atomic<u64> top{0};
    std::atomic<u64> calls{0};
    std::atomic<u64> bytes{0};
    std::atomic<u64> wraps{0};
};
EngineRingTrack g_engine_rings[kEngineRingSlots];
std::atomic<u64> g_engine_ring_full{0};

/// Per-chunk cache of the Other class: (chunk << 8) | (kind + 1), 0: empty.
constexpr u32 kOtherKindSlots = 4096;
std::atomic<u64> g_other_kinds[kOtherKindSlots];

OtherKind QueryOtherKind(u64 address) {
    if (address < kLowMin) {
        return Unmapped;
    }
    if (address < kUserMin) {
        return LowStatic;
    }
    int prot = 0;
    int type = -1;
    std::uintptr_t end = 0;
    if (!runtime_memory_vma_info(address, &prot, &type, &end)) {
        return Unmapped;
    }
    if (type < 0) {
        return Flexible; // KIND_FLEXIBLE carries no direct-memory type
    }
    switch (type) {
    case 0:
    case 3:
        return DirectOnion;
    case 1:
    case 2:
        return DirectGarlic;
    default:
        return DirectOther;
    }
}

OtherKind ClassifyOther(u64 address) {
    const u64 chunk = address >> 16;
    std::atomic<u64>& slot =
        g_other_kinds[((chunk * 0x9E3779B97F4A7C15ull) >> 52) & (kOtherKindSlots - 1)];
    const u64 key = chunk << 8;
    const u64 seen = slot.load(std::memory_order_relaxed);
    if ((seen & ~0xffull) == key && (seen & 0xffu) != 0) {
        return OtherKind((seen & 0xffu) - 1);
    }
    const OtherKind kind = QueryOtherKind(address);
    slot.store(key | (u64(kind) + 1u), std::memory_order_relaxed);
    return kind;
}

/// Per-class and per-path totals. The top list is direct-mapped by 64 KiB region; a collision
/// keeps the region that got the slot first (counted, never silently merged).
struct Totals {
    std::atomic<u64> bindings[OriginCount];
    std::atomic<u64> bytes[OriginCount];
    std::atomic<u64> cycles[OriginCount];
    std::atomic<u64> copied_bytes[OriginCount];
    std::atomic<u64> copied_bindings[OriginCount];
    std::atomic<u64> other_bindings[OtherKindCount];
    std::atomic<u64> other_bytes[OtherKindCount];
    std::atomic<u64> other_cycles[OtherKindCount];
    std::atomic<u64> path_bindings[PathCount];
    std::atomic<u64> path_cycles[PathCount];
};
Totals g_totals;

struct Region {
    std::atomic<u64> key{0}; ///< address >> 16, 0: empty
    std::atomic<u64> bindings{0};
    std::atomic<u64> bytes{0};
    std::atomic<u64> cycles{0};
    std::atomic<u64> classes[OriginCount];
};
Region g_regions[kRegionSlots];
std::atomic<u64> g_region_collisions{0};

const char* const kOriginNames[OriginCount] = {"command buffer", "const ram", "engine ring",
                                               "registry/other"};
const char* const kOtherKindNames[OtherKindCount] = {
    "low/static (image, stacks)", "flexible heap", "direct onion", "direct garlic",
    "direct other type", "unmapped"};
const char* const kPathNames[PathCount] = {"ring stage A", "ring resolver", "stream (queued)"};

Origin Classify(u64 address) {
    if (Covers(g_cb_map, address)) {
        return CommandBuffer;
    }
    if (Covers(g_dump_map, address)) {
        return ConstRam;
    }
    if (Covers(g_engine_map, address)) {
        return EngineRing;
    }
    return Other;
}

void NoteRegion(u64 address, u64 size, u64 cycles, Origin origin) {
    const u64 key = address >> 16;
    Region& region = g_regions[((address >> 16) * 0x9E3779B97F4A7C15ull) >> (64 - kRegionBits)];
    u64 seen = region.key.load(std::memory_order_relaxed);
    if (seen != key) {
        u64 expected = 0;
        if (!region.key.compare_exchange_strong(expected, key, std::memory_order_acq_rel,
                                                std::memory_order_relaxed)) {
            if (expected != key) {
                g_region_collisions.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }
    region.bindings.fetch_add(1, std::memory_order_relaxed);
    region.bytes.fetch_add(size, std::memory_order_relaxed);
    region.cycles.fetch_add(cycles, std::memory_order_relaxed);
    region.classes[origin].fetch_add(1, std::memory_order_relaxed);
}

void PrintPercent(u64 part, u64 total) {
    std::printf("%.1f%%", total ? 100.0 * double(part) / double(total) : 0.0);
}

} // namespace

void Init() {
    g_census_enabled.store(bb_env_on("BB_HOT_CONSTS_CENSUS"), std::memory_order_relaxed);
}

void NoteCommandBufferRange(u64, u64 before, u64 after, u64 requested, u32 shift_bits) {
    if (!CensusEnabled()) {
        return;
    }
    // The same parse as BbGnmShadow::RecordCallImpl (the draw state shadow needs the block too).
    const u32 shift = shift_bits & 31;
    const u64 size = (requested + 3) & ~u64(3);
    const u64 align = shift <= 16 ? u64(1) << shift : 0;
    const u64 begin = align != 0 ? (before + 8 + align - 1) & ~(align - 1) : 0;
    if (begin < before + 8 || size == 0 || size > (1u << 16) || begin + size > after) {
        return;
    }
    MapRange(g_cb_map, begin, size);
    g_cb_ranges.fetch_add(1, std::memory_order_relaxed);
}

void NoteConstRamWrite(u64 address, u64 size) {
    if (!CensusEnabled() || address == 0 || size == 0) {
        return;
    }
    MapRange(g_dump_map, address, size);
    g_dump_ranges.fetch_add(1, std::memory_order_relaxed);
}

void NoteEngineConstant(u64 address, u64 size) {
    if (!CensusEnabled() || address == 0) {
        return;
    }
    MapRange(g_engine_map, address, size);
    g_engine_ranges.fetch_add(1, std::memory_order_relaxed);

    // The ring's lap: find the region the address belongs to. Two rings tens of MiB apart and
    // per-context ring visits interleaved are the case this table is sized for.
    EngineRingTrack* track = nullptr;
    bool claimed = false;
    for (EngineRingTrack& candidate : g_engine_rings) {
        const u64 begin = candidate.begin.load(std::memory_order_relaxed);
        if (begin != 0 && address >= begin && address - begin < kEngineRingSpan) {
            track = &candidate;
            break;
        }
    }
    if (!track) {
        for (EngineRingTrack& candidate : g_engine_rings) {
            u64 expected = 0;
            if (candidate.begin.compare_exchange_strong(expected, address,
                                                        std::memory_order_relaxed)) {
                track = &candidate;
                claimed = true;
                break;
            }
        }
    }
    if (!track) {
        g_engine_ring_full.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    track->calls.fetch_add(1, std::memory_order_relaxed);
    track->bytes.fetch_add(size, std::memory_order_relaxed);
    if (claimed) {
        track->last.store(address, std::memory_order_relaxed);
        track->top.store(address + size, std::memory_order_relaxed);
        return;
    }
    const u64 begin = track->begin.load(std::memory_order_relaxed);
    const u64 last = track->last.load(std::memory_order_relaxed);
    u64 top = track->top.load(std::memory_order_relaxed);
    // A lap only: back near the region's start, after reaching the far half of the earlier lap.
    const bool lap = address < last && last - address >= kEngineRingJump &&
                     top >= begin + kEngineRingMinLap && address - begin <= kEngineRingStart &&
                     last - begin >= (top - begin) / 2;
    if (lap) {
        track->wraps.fetch_add(1, std::memory_order_relaxed);
        top = address + size; // the next lap's high-water mark starts here
    } else if (address + size > top) {
        top = address + size;
    }
    if (address < begin) {
        track->begin.store(address, std::memory_order_relaxed);
    }
    track->last.store(address, std::memory_order_relaxed);
    track->top.store(top, std::memory_order_relaxed);
}

Snapshot::Snapshot(u64 address, u64 size, Path path) {
    if (!CensusEnabled() || address == 0 || size == 0) {
        return;
    }
    start_ = Now();
    address_ = address;
    size_ = size;
    path_ = path;
}

Snapshot::~Snapshot() {
    if (start_ == 0) {
        return;
    }
    const u64 cycles = Now() - start_;
    const Origin origin = Classify(address_);
    g_totals.bindings[origin].fetch_add(1, std::memory_order_relaxed);
    g_totals.bytes[origin].fetch_add(size_, std::memory_order_relaxed);
    g_totals.cycles[origin].fetch_add(cycles, std::memory_order_relaxed);
    if (origin == Other) {
        const OtherKind kind = ClassifyOther(address_);
        g_totals.other_bindings[kind].fetch_add(1, std::memory_order_relaxed);
        g_totals.other_bytes[kind].fetch_add(size_, std::memory_order_relaxed);
        g_totals.other_cycles[kind].fetch_add(cycles, std::memory_order_relaxed);
    }
    if (copied_ != 0) {
        g_totals.copied_bytes[origin].fetch_add(copied_, std::memory_order_relaxed);
        g_totals.copied_bindings[origin].fetch_add(1, std::memory_order_relaxed);
    }
    g_totals.path_bindings[path_].fetch_add(1, std::memory_order_relaxed);
    g_totals.path_cycles[path_].fetch_add(cycles, std::memory_order_relaxed);
    NoteRegion(address_, size_, cycles, origin);
}

void Snapshot::Copied(u64 bytes) {
    if (start_ == 0) {
        return;
    }
    copied_ += bytes;
}

void Snapshot::Cancel() {
    start_ = 0;
}

void StartReporter() {
    if (!CensusEnabled() || bb_env_on("BB_GNM_LIB")) {
        return; // with the layer on, the registry's reporter prints the census too
    }
    static std::atomic<bool> started{false};
    if (started.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    std::thread([] {
        const auto seconds = std::max<long long>(1, bb_env_int("BB_GNM_LIB_REPORT", 5));
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(seconds));
            Report();
        }
    }).detach();
}

void Report() {
    if (!CensusEnabled()) {
        return;
    }
    const u64 hz = std::max<u64>(1, runtime_tsc_frequency());
    std::array<u64, OriginCount> bindings{}, bytes{}, cycles{}, copied{}, copied_bindings{};
    u64 total_bindings = 0, total_bytes = 0, total_cycles = 0, total_copied = 0,
        total_copied_bindings = 0;
    for (u32 origin = 0; origin < OriginCount; ++origin) {
        bindings[origin] = g_totals.bindings[origin].load(std::memory_order_relaxed);
        bytes[origin] = g_totals.bytes[origin].load(std::memory_order_relaxed);
        cycles[origin] = g_totals.cycles[origin].load(std::memory_order_relaxed);
        copied[origin] = g_totals.copied_bytes[origin].load(std::memory_order_relaxed);
        copied_bindings[origin] =
            g_totals.copied_bindings[origin].load(std::memory_order_relaxed);
        total_bindings += bindings[origin];
        total_bytes += bytes[origin];
        total_cycles += cycles[origin];
        total_copied += copied[origin];
        total_copied_bindings += copied_bindings[origin];
    }
    std::printf("hot consts census: %llu snapshot bindings, %.1f MiB, %.1f us (%.0f ns/bind), "
                "%llu copied %.1f MiB, ranges cb/dump/engine %llu/%llu/%llu\n",
                static_cast<unsigned long long>(total_bindings),
                double(total_bytes) / (1024.0 * 1024.0),
                double(total_cycles) * 1e6 / double(hz),
                total_bindings ? double(total_cycles) * 1e9 / double(hz) / double(total_bindings)
                               : 0.0,
                static_cast<unsigned long long>(total_copied_bindings),
                double(total_copied) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(g_cb_ranges.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_dump_ranges.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_engine_ranges.load(std::memory_order_relaxed)));
    for (u32 origin = 0; origin < OriginCount; ++origin) {
        std::printf("  %s: %llu (", kOriginNames[origin],
                    static_cast<unsigned long long>(bindings[origin]));
        PrintPercent(bindings[origin], total_bindings);
        std::printf("), %.1f MiB, %.1f us (%.0f ns/bind), copied %llu (",
                    double(bytes[origin]) / (1024.0 * 1024.0),
                    double(cycles[origin]) * 1e6 / double(hz),
                    bindings[origin] ? double(cycles[origin]) * 1e9 / double(hz) /
                                           double(bindings[origin])
                                     : 0.0,
                    static_cast<unsigned long long>(copied_bindings[origin]));
        PrintPercent(copied_bindings[origin], bindings[origin]);
        std::printf(")\n");
    }
    std::printf("  registry/other by mapping:");
    for (u32 kind = 0; kind < OtherKindCount; ++kind) {
        const u64 count = g_totals.other_bindings[kind].load(std::memory_order_relaxed);
        std::printf(" %s %llu (", kOtherKindNames[kind],
                    static_cast<unsigned long long>(count));
        PrintPercent(count, bindings[Other]);
        std::printf(", %.1f MiB, %.1f us)",
                    double(g_totals.other_bytes[kind].load(std::memory_order_relaxed)) /
                        (1024.0 * 1024.0),
                    double(g_totals.other_cycles[kind].load(std::memory_order_relaxed)) * 1e6 /
                        double(hz));
    }
    u64 ring_regions = 0;
    u64 ring_wraps = 0;
    for (const EngineRingTrack& track : g_engine_rings) {
        if (track.begin.load(std::memory_order_relaxed) == 0) {
            continue;
        }
        ++ring_regions;
        ring_wraps += track.wraps.load(std::memory_order_relaxed);
    }
    std::printf("\n  engine ring: %llu regions, %llu wraps, %llu visits not tracked",
                static_cast<unsigned long long>(ring_regions),
                static_cast<unsigned long long>(ring_wraps),
                static_cast<unsigned long long>(g_engine_ring_full.load(std::memory_order_relaxed)));
    for (const EngineRingTrack& track : g_engine_rings) {
        const u64 begin = track.begin.load(std::memory_order_relaxed);
        if (begin == 0) {
            continue;
        }
        std::printf(" [0x%011llx..0x%011llx calls %llu (%.1f MiB) wraps %llu]",
                    static_cast<unsigned long long>(begin),
                    static_cast<unsigned long long>(track.top.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(track.calls.load(std::memory_order_relaxed)),
                    double(track.bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(track.wraps.load(std::memory_order_relaxed)));
    }
    std::printf("  paths:");
    for (u32 path = 0; path < PathCount; ++path) {
        const u64 count = g_totals.path_bindings[path].load(std::memory_order_relaxed);
        const u64 path_cycles = g_totals.path_cycles[path].load(std::memory_order_relaxed);
        std::printf(" %s %llu (", kPathNames[path], static_cast<unsigned long long>(count));
        PrintPercent(count, total_bindings);
        std::printf(", %.1f us)", double(path_cycles) * 1e6 / double(hz));
    }
    std::printf("\n");
    std::array<u32, kRegionSlots> order{};
    u32 regions = 0;
    for (u32 i = 0; i < kRegionSlots; ++i) {
        if (g_regions[i].key.load(std::memory_order_relaxed) != 0) {
            order[regions++] = i;
        }
    }
    std::sort(order.begin(), order.begin() + regions, [](u32 a, u32 b) {
        return g_regions[a].bindings.load(std::memory_order_relaxed) >
               g_regions[b].bindings.load(std::memory_order_relaxed);
    });
    std::printf("  top regions (64 KiB, bindings, MiB, us, class):");
    for (u32 k = 0; k < std::min<u32>(10, regions); ++k) {
        const Region& region = g_regions[order[k]];
        const u64 key = region.key.load(std::memory_order_relaxed);
        u32 dominant = 0;
        for (u32 origin = 1; origin < OriginCount; ++origin) {
            if (region.classes[origin].load(std::memory_order_relaxed) >
                region.classes[dominant].load(std::memory_order_relaxed)) {
                dominant = origin;
            }
        }
        std::printf(" 0x%012llx %llu %.1f %.1f %s", static_cast<unsigned long long>(key << 16),
                    static_cast<unsigned long long>(region.bindings.load(std::memory_order_relaxed)),
                    double(region.bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                    double(region.cycles.load(std::memory_order_relaxed)) * 1e6 / double(hz),
                    kOriginNames[dominant]);
    }
    std::printf("; region collisions %llu, range-map collisions %llu, skipped pages %llu\n",
                static_cast<unsigned long long>(g_region_collisions.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_map_collisions.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_map_pages_skipped.load(std::memory_order_relaxed)));
    std::fflush(stdout);
}

} // namespace BbHotConsts
