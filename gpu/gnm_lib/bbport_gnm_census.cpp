// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_census.h"

#include "gcn/formats.h"
#include "platform/ps4_core_api.h"
#include "shim/bbport_toggles.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

extern "C" std::uint64_t runtime_tsc_frequency(void);

namespace BbGnmCensus {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kMaxObjects = 1u << 18; ///< the registry sees a few thousand objects per level
constexpr u32 kPageShift = 12;
constexpr u64 kPageSize = u64(1) << kPageShift;
constexpr u64 kPageCount = u64(1) << (40 - kPageShift);
constexpr u64 kAddressMask = (u64(1) << 40) - 1;
constexpr u32 kLeafShift = 12;              // pages per leaf
constexpr u32 kLeafPages = 1u << kLeafShift;
constexpr u32 kLeafCount = u32(kPageCount >> kLeafShift);
/// A diagnostic object maps at most this much into the page index; its byte count stays whole.
constexpr u64 kMappedBytes = 16u << 20;
constexpr u32 kStaticFrames = 120; ///< unchanged for this long: static (2 s at 60 fps)
constexpr u32 kGpuRecentFrames = 60;
constexpr u32 kLiveFrames = 300;
constexpr u32 kFrameWindow = 16;
constexpr u32 kPerFrameWrites = 3;
constexpr u32 kKindTexture = 1;
constexpr u32 kKindBuffer = 2;

struct Object {
    std::atomic<u64> address{0};
    std::atomic<u64> size{0};
    std::atomic<u32> kind{0};
    std::atomic<u32> first_frame{0};
    std::atomic<u32> last_write_frame{0};
    std::atomic<u32> last_cpu_frame{0};
    std::atomic<u32> last_gpu_frame{0};
    std::atomic<u32> last_ref_frame{0};
    std::atomic<u32> cpu_writes{0};
    std::atomic<u32> gpu_writes{0};
    std::atomic<u32> refs{0};
    std::atomic<u32> cpu_recent_mask{0};
    std::atomic<u32> cpu_mask_frame{0};
    std::atomic<u32> exact{0}; ///< size came from the image/V# description, not an estimate
};

Object g_objects[kMaxObjects];
std::atomic<u32> g_object_count{0};
// Small objects share a 4 KiB page, so the page map alone would re-register them on every bind
// (or report them as unknown); this direct-mapped cache keeps the exact address. A single word
// holds address<<kIndexBits | index so that a concurrent overwrite cannot mix two entries.
constexpr u32 kIndexBits = 21; ///< kMaxObjects (2^18) plus the +1 marker, 0 = miss
constexpr u32 kRecentShift = 16;
constexpr u32 kRecentSlots = 1u << kRecentShift;
std::atomic<u64> g_recent[kRecentSlots];
// page -> object index + 1, a two-level table: the leaves are allocated when an object first
// maps into them, so nothing is reserved for the untouched part of the address space.
std::atomic<std::atomic<u32>*> g_leaves[kLeafCount];
std::mutex g_register_mutex; // only the slow path of Register (a new object)

u32 RecentSlot(u64 address) {
    return u32((address * 11400714819323198485ull) >> (64 - kRecentShift));
}

u32 RecentFind(u64 address) {
    const u64 entry = g_recent[RecentSlot(address)].load(std::memory_order_acquire);
    return (entry >> kIndexBits) == address ? u32(entry & ((u64(1) << kIndexBits) - 1)) : 0;
}

void RecentNote(u64 address, u32 index) {
    g_recent[RecentSlot(address)].store((address << kIndexBits) | index,
                                        std::memory_order_release);
}

std::atomic<u64> g_src_events[SourceCount];
std::atomic<u64> g_src_bytes[SourceCount];
std::atomic<u64> g_class_bytes[SourceCount][ClassCount];
std::atomic<u64> g_class_events[SourceCount][ClassCount];
std::atomic<u64> g_unregistered_bytes[SourceCount];
std::atomic<u64> g_refs[ClassCount];
std::atomic<u64> g_bound_bytes[ClassCount];
std::atomic<u64> g_account_cycles[ClassCount];
std::atomic<u64> g_account_events[ClassCount];
std::atomic<u64> g_binding_cycles[ClassCount];
std::atomic<u64> g_binding_calls[ClassCount];

const char* const kSourceNames[SourceCount] = {"libc",  "file", "loader", "dma",
                                               "gpu",   "direct", "command"};
const char* const kClassNames[ClassCount] = {"unknown", "static", "gpu-only", "per-frame",
                                             "other"};

std::atomic<u32>* Leaf(u64 page) {
    const u32 leaf = u32(page >> kLeafShift);
    std::atomic<u32>* pages = g_leaves[leaf].load(std::memory_order_acquire);
    if (pages) {
        return pages;
    }
    pages = new (std::nothrow) std::atomic<u32>[kLeafPages];
    if (!pages) {
        return nullptr;
    }
    for (u32 i = 0; i < kLeafPages; ++i) {
        pages[i].store(0, std::memory_order_relaxed);
    }
    std::atomic<u32>* expected = nullptr;
    if (!g_leaves[leaf].compare_exchange_strong(expected, pages, std::memory_order_acq_rel)) {
        delete[] pages;
        return expected;
    }
    return pages;
}

std::atomic<u32>* LeafIfPresent(u64 page) {
    const u32 leaf = u32(page >> kLeafShift);
    return g_leaves[leaf].load(std::memory_order_acquire);
}

u32 Frame() {
    return BbStats::frame_number.load(std::memory_order_relaxed);
}

void MapObject(u32 index, u64 address, u64 size) {
    if (!address || address >= kPageCount * kPageSize) {
        return;
    }
    const u64 mapped = size ? std::min<u64>(size, kMappedBytes) : kPageSize;
    const u64 first = address >> kPageShift;
    const u64 last = std::min<u64>(kPageCount, (address + mapped + kPageSize - 1) >> kPageShift);
    for (u64 page = first; page < last; ++page) {
        std::atomic<u32>* pages = Leaf(page);
        if (!pages) {
            return;
        }
        pages[page & (kLeafPages - 1)].store(index + 1, std::memory_order_relaxed);
    }
}

u32 SeenAt(u64 page) {
    std::atomic<u32>* pages = LeafIfPresent(page);
    return pages ? pages[page & (kLeafPages - 1)].load(std::memory_order_relaxed) : 0;
}

void UpdateSize(u32 seen, u64 address, u64 size, bool exact) {
    Object& object = g_objects[seen - 1];
    const bool was_exact = object.exact.load(std::memory_order_relaxed) != 0;
    if (!size || (!exact && was_exact)) {
        return;
    }
    const u64 current = object.size.load(std::memory_order_relaxed);
    if (size == current) {
        if (exact) {
            object.exact.store(1, std::memory_order_relaxed);
        }
        return; // already mapped for this size: render targets bind again every frame
    }
    if (!exact && size <= current) {
        return;
    }
    object.size.store(size, std::memory_order_relaxed);
    if (exact) {
        object.exact.store(1, std::memory_order_relaxed);
    }
    MapObject(seen - 1, address, size);
}

u32 Register(u64 address, u64 size, u32 kind, bool exact = false) {
    if (!address) {
        return 0;
    }
    address &= kAddressMask;
    if (const u32 seen = RecentFind(address)) {
        UpdateSize(seen, address, size, exact);
        return seen;
    }
    const u64 first = address >> kPageShift;
    if (const u32 seen = SeenAt(first)) {
        Object& object = g_objects[seen - 1];
        if (object.address.load(std::memory_order_relaxed) == address) {
            RecentNote(address, seen);
            UpdateSize(seen, address, size, exact);
            return seen;
        }
    }
    std::scoped_lock lock{g_register_mutex};
    // Another binding thread may have registered the same address while we waited.
    if (const u32 seen = RecentFind(address)) {
        UpdateSize(seen, address, size, exact);
        return seen;
    }
    if (const u32 seen = SeenAt(first)) {
        Object& object = g_objects[seen - 1];
        if (object.address.load(std::memory_order_relaxed) == address) {
            RecentNote(address, seen);
            UpdateSize(seen, address, size, exact);
            return seen;
        }
    }
    const u32 index = g_object_count.fetch_add(1, std::memory_order_relaxed);
    if (index >= kMaxObjects) {
        return 0;
    }
    Object& object = g_objects[index];
    object.address.store(address, std::memory_order_relaxed);
    object.size.store(size, std::memory_order_relaxed);
    object.kind.store(kind, std::memory_order_relaxed);
    object.exact.store(exact ? 1 : 0, std::memory_order_relaxed);
    object.first_frame.store(Frame(), std::memory_order_relaxed);
    RecentNote(address, index + 1);
    MapObject(index, address, size);
    return index + 1;
}

u32 Find(u64 address) {
    if (!address || address >= kPageCount * kPageSize) {
        return 0;
    }
    if (const u32 seen = RecentFind(address)) {
        return seen;
    }
    return SeenAt(address >> kPageShift);
}

u32 Classify(const Object& object, u32 frame) {
    const u32 first = object.first_frame.load(std::memory_order_relaxed);
    const u32 last_cpu = object.last_cpu_frame.load(std::memory_order_relaxed);
    const u32 last_gpu = object.last_gpu_frame.load(std::memory_order_relaxed);
    const u32 last_write = object.last_write_frame.load(std::memory_order_relaxed);
    const u32 cpu_writes = object.cpu_writes.load(std::memory_order_relaxed);
    const u32 gpu_writes = object.gpu_writes.load(std::memory_order_relaxed);
    u32 recent = object.cpu_recent_mask.load(std::memory_order_relaxed);
    if (frame - object.cpu_mask_frame.load(std::memory_order_relaxed) > kFrameWindow) {
        recent = 0;
    }
    if (std::popcount(recent) >= kPerFrameWrites) {
        return PerFrame;
    }
    if (gpu_writes != 0 && frame - last_gpu <= kGpuRecentFrames &&
        (cpu_writes == 0 || frame - last_cpu > kStaticFrames)) {
        return GpuOnly;
    }
    if (frame - first >= kStaticFrames && (cpu_writes + gpu_writes == 0 ||
                                           frame - last_write >= kStaticFrames)) {
        return Static;
    }
    return Other;
}

void NoteWriteToObject(Object& object, Source source, u32 frame) {
    object.last_write_frame.store(frame, std::memory_order_relaxed);
    if (source == Gpu) {
        object.last_gpu_frame.store(frame, std::memory_order_relaxed);
        object.gpu_writes.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    object.last_cpu_frame.store(frame, std::memory_order_relaxed);
    object.cpu_writes.fetch_add(1, std::memory_order_relaxed);
    const u32 seen = object.cpu_mask_frame.load(std::memory_order_relaxed);
    if (frame - seen > kFrameWindow) {
        object.cpu_recent_mask.store(0, std::memory_order_relaxed);
        object.cpu_mask_frame.store(frame, std::memory_order_relaxed);
    }
    object.cpu_recent_mask.fetch_or(1u << (frame % kFrameWindow), std::memory_order_relaxed);
}

u64 EstimateTexture(std::uint32_t format, std::uint32_t width, std::uint32_t height) {
    const u64 texels = u64(width) * u64(height);
    u32 bits = 32;
    // Info() asserts on anything past BC7, while the renderer merely rejects such a T#: the
    // diagnostic must not turn a broken texture into a port stop.
    if (format != 0 && format <= u32(Gcn::DataFormat::FormatBc7)) {
        bits = Gcn::NumBitsPerElement(Gcn::DataFormat(format));
        if (bits == 0 || bits > 256) {
            bits = 32;
        }
    }
    return (texels * bits + 7) / 8;
}

void NoteBinding(u32 index, u64 size, u64 start) {
    const u32 frame = Frame();
    u32 cls = Unknown;
    if (index) {
        Object& object = g_objects[index - 1];
        cls = Classify(object, frame);
        object.last_ref_frame.store(frame, std::memory_order_relaxed);
        object.refs.fetch_add(1, std::memory_order_relaxed);
    }
    g_refs[cls].fetch_add(1, std::memory_order_relaxed);
    if (size) {
        g_bound_bytes[cls].fetch_add(size, std::memory_order_relaxed);
    }
    if (start) {
        g_binding_cycles[cls].fetch_add(__rdtsc() - start, std::memory_order_relaxed);
        g_binding_calls[cls].fetch_add(1, std::memory_order_relaxed);
    }
}

void Percent(u64 part, u64 total, char* out, std::size_t size) {
    if (total) {
        std::snprintf(out, size, "%.1f%%", 100.0 * double(part) / double(total));
    } else {
        std::snprintf(out, size, "n/a");
    }
}

} // namespace

bool Enabled() {
    static const bool enabled = bb_env_on("BB_COHERENCE_CENSUS");
    return enabled;
}

void NoteTextureObject(u64 address, u32 format, u32 width, u32 height, u32 levels) {
    if (!Enabled() || !address) {
        return;
    }
    (void)levels;
    Register(address, EstimateTexture(format, width, height), kKindTexture);
}

void NoteBufferObject(u64 address, u64 size) {
    if (!Enabled() || !address) {
        return;
    }
    Register(address, size, kKindBuffer, size != 0);
}

void NoteTextureBinding(u64 address, u32 format, u32 width, u32 height, u32 levels) {
    if (!Enabled() || !address) {
        return;
    }
    (void)levels;
    const u64 start = __rdtsc();
    const u64 size = EstimateTexture(format, width, height);
    // Bindings classify what the registry created; an address it never saw stays "unknown".
    NoteBinding(Find(address & kAddressMask), size, start);
}

void NoteBufferBinding(u64 address, u64 size) {
    if (!Enabled() || !address) {
        return;
    }
    const u64 start = __rdtsc();
    NoteBinding(Find(address & kAddressMask), size, start);
}

void NoteGpuTarget(u64 address, u64 size) {
    if (!Enabled() || !address) {
        return;
    }
    const u32 index = Register(address, size, kKindTexture, size != 0);
    if (!index) {
        return;
    }
    Object& object = g_objects[index - 1];
    const u32 frame = Frame();
    object.last_write_frame.store(frame, std::memory_order_relaxed);
    object.last_gpu_frame.store(frame, std::memory_order_relaxed);
    object.gpu_writes.fetch_add(1, std::memory_order_relaxed);
}

void NoteWrite(u64 address, u64 size, Source source) {
    if (!Enabled() || !size || source >= SourceCount) {
        return;
    }
    address &= kAddressMask;
    g_src_events[source].fetch_add(1, std::memory_order_relaxed);
    g_src_bytes[source].fetch_add(size, std::memory_order_relaxed);
    const u64 end = std::min<u64>(address + size, kPageCount * kPageSize);
    const u64 first_page = address >> kPageShift;
    const u32 start_object = RecentFind(address);
    const u32 frame = Frame();
    u32 first_index = 0;
    u32 first_class = Other;
    bool class_seen = false;
    for (u64 page = first_page; page < (end + kPageSize - 1) >> kPageShift; ++page) {
        const u64 from = std::max<u64>(address, page << kPageShift);
        const u64 to = std::min<u64>(end, (page + 1) << kPageShift);
        if (from >= to) {
            continue;
        }
        const u32 index = page == first_page && start_object ? start_object : SeenAt(page);
        if (!index) {
            g_unregistered_bytes[source].fetch_add(to - from, std::memory_order_relaxed);
            continue;
        }
        Object& object = g_objects[index - 1];
        if (!first_index) {
            first_index = index;
            NoteWriteToObject(object, source, frame);
        }
        const u32 cls = Classify(object, frame);
        g_class_bytes[source][cls].fetch_add(to - from, std::memory_order_relaxed);
        if (!class_seen) {
            first_class = cls;
            class_seen = true;
        }
    }
    if (first_index) {
        g_class_events[source][first_class].fetch_add(1, std::memory_order_relaxed);
    }
}

u64 BeginAccounting() {
    return Enabled() ? __rdtsc() : 0;
}

void EndAccounting(u64 start, u64 address, u64 size) {
    if (!start) {
        return;
    }
    const u64 cycles = __rdtsc() - start;
    const u32 index = Find(address & kAddressMask);
    u32 cls = Other;
    if (index) {
        cls = Classify(g_objects[index - 1], Frame());
    }
    (void)size;
    g_account_cycles[cls].fetch_add(cycles, std::memory_order_relaxed);
    g_account_events[cls].fetch_add(1, std::memory_order_relaxed);
}

void Report() {
    if (!Enabled()) {
        return;
    }
    static std::atomic<u64> last_events[SourceCount];
    static std::atomic<u64> last_bytes[SourceCount];
    static u64 tsc_hz = 0;
    if (!tsc_hz) {
        tsc_hz = std::max<u64>(1, runtime_tsc_frequency());
    }
    const u32 frame = Frame();
    const u64 draws = BbStats::draws.load(std::memory_order_relaxed);
    const u32 objects = std::min<u32>(g_object_count.load(std::memory_order_relaxed), kMaxObjects);
    std::array<u64, ClassCount> count{};
    std::array<u64, ClassCount> bytes{};
    u64 live = 0;
    u64 live_bytes = 0;
    u32 textures = 0;
    u32 buffers = 0;
    for (u32 i = 0; i < objects; ++i) {
        const Object& object = g_objects[i];
        const u32 first = object.first_frame.load(std::memory_order_relaxed);
        const u32 last_ref = object.last_ref_frame.load(std::memory_order_relaxed);
        const u32 last_write = object.last_write_frame.load(std::memory_order_relaxed);
        if (frame - first > kLiveFrames && frame - last_ref > kLiveFrames &&
            frame - last_write > kLiveFrames) {
            continue;
        }
        const u64 size = object.size.load(std::memory_order_relaxed);
        const u32 cls = Classify(object, frame);
        ++count[cls];
        bytes[cls] += size;
        ++live;
        live_bytes += size;
        if (object.kind.load(std::memory_order_relaxed) == kKindTexture) {
            ++textures;
        } else if (object.kind.load(std::memory_order_relaxed) == kKindBuffer) {
            ++buffers;
        }
    }
    u64 refs = 0, bound = 0;
    for (u32 cls = 0; cls < ClassCount; ++cls) {
        refs += g_refs[cls].load(std::memory_order_relaxed);
        bound += g_bound_bytes[cls].load(std::memory_order_relaxed);
    }
    std::printf("coherence census: frame %u, %llu draws, %u objects (%u live: %u textures, %u "
                "buffers), %.1f MiB live\n",
                frame, static_cast<unsigned long long>(draws), objects, live, textures, buffers,
                double(live_bytes) / (1024.0 * 1024.0));
    char pct[16];
    std::printf("  classes:");
    for (u32 cls = 1; cls < ClassCount; ++cls) {
        Percent(count[cls], live, pct, sizeof(pct));
        char ref_pct[16];
        Percent(g_refs[cls].load(std::memory_order_relaxed), refs, ref_pct, sizeof(ref_pct));
        std::printf(" %s %llu (%s, %.1f MiB, refs %llu %s, %.1f MiB bound)", kClassNames[cls],
                    static_cast<unsigned long long>(count[cls]), pct,
                    double(bytes[cls]) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(g_refs[cls].load(std::memory_order_relaxed)),
                    ref_pct,
                    double(g_bound_bytes[cls].load(std::memory_order_relaxed)) /
                        (1024.0 * 1024.0));
    }
    Percent(count[Unknown], live, pct, sizeof(pct));
    char unknown_refs[16];
    Percent(g_refs[Unknown].load(std::memory_order_relaxed), refs, unknown_refs,
            sizeof(unknown_refs));
    std::printf(" unknown objects %s refs %s\n", pct, unknown_refs);
    std::printf("  writes (events, MiB):");
    for (u32 src = 0; src < SourceCount; ++src) {
        const u64 events = g_src_events[src].load(std::memory_order_relaxed);
        const u64 written = g_src_bytes[src].load(std::memory_order_relaxed);
        const u64 events_delta = events - last_events[src].exchange(events);
        const u64 bytes_delta = written - last_bytes[src].exchange(written);
        std::printf(" %s %llu (%.1f) [+%llu, %.1f]", kSourceNames[src],
                    static_cast<unsigned long long>(events),
                    double(written) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(events_delta),
                    double(bytes_delta) / (1024.0 * 1024.0));
    }
    std::printf("\n  class writes (MiB by libc/file/loader/dma/gpu/direct/command):");
    for (u32 cls = 1; cls < ClassCount; ++cls) {
        std::printf(" %s", kClassNames[cls]);
        for (u32 src = 0; src < SourceCount; ++src) {
            std::printf(" %.1f", double(g_class_bytes[src][cls].load(std::memory_order_relaxed)) /
                                    (1024.0 * 1024.0));
        }
    }
    std::printf("; unregistered %.1f MiB",
                double(g_unregistered_bytes[0].load(std::memory_order_relaxed) +
                       g_unregistered_bytes[1].load(std::memory_order_relaxed) +
                       g_unregistered_bytes[2].load(std::memory_order_relaxed) +
                       g_unregistered_bytes[3].load(std::memory_order_relaxed) +
                       g_unregistered_bytes[4].load(std::memory_order_relaxed) +
                       g_unregistered_bytes[5].load(std::memory_order_relaxed) +
                       g_unregistered_bytes[6].load(std::memory_order_relaxed)) /
                    (1024.0 * 1024.0));
    std::printf("\n  cost (us/draw, cumulative):");
    for (u32 cls = 1; cls < ClassCount; ++cls) {
        const u64 account = g_account_cycles[cls].load(std::memory_order_relaxed);
        const u64 bind = g_binding_cycles[cls].load(std::memory_order_relaxed);
        std::printf(" %s account %.3f bind %.3f", kClassNames[cls],
                    draws ? 1e6 * double(account) / double(tsc_hz) / double(draws) : 0.0,
                    draws ? 1e6 * double(bind) / double(tsc_hz) / double(draws) : 0.0);
    }
    std::printf("\n");
    std::fflush(stdout);
}

} // namespace BbGnmCensus

extern "C" {
int bbgpu_coherence_census = 0;

void bbgpu_coherence_note_write(std::uintptr_t address, std::uint64_t size, int source) {
    if (!bbgpu_coherence_census || source < 0 || source >= int(BbGnmCensus::SourceCount)) {
        return;
    }
    BbGnmCensus::NoteWrite(address, size, BbGnmCensus::Source(source));
}
}

__attribute__((constructor)) static void InitCoherenceCensus() {
    bbgpu_coherence_census = BbGnmCensus::Enabled() ? 1 : 0;
}
