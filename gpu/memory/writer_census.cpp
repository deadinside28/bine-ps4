// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "memory/writer_census.h"
#include "common/guest_layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <ucontext.h>

#include "bbgpu.h"
#include "common/signal_context.h"
#include "layer/bblayer_write_traps.h"
#include "shim/bb_env.h"

namespace BbMem::WriterCensus {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kPageShift = 12;
constexpr u64 kPageSize = u64{1} << kPageShift;
constexpr u32 kSampleReason = BbLayer::WriteTraps::WriterCensus; ///< read-only, ours alone
constexpr u32 kMaxPages = 128;
constexpr u32 kRing = 1u << 14;
constexpr u32 kEntries = 1u << 12;
constexpr u32 kMaxProbe = 16;
constexpr u64 kGuestLow = BINE_IMAGE_BASE; ///< the guest image
constexpr u64 kGuestHigh = (BINE_USER_MIN + 0x200000000ull);
constexpr u64 kKeyMask = (u64{1} << 56) - 1;
constexpr u64 kTrapLimit = u64{1} << 40; ///< src/runtime_memory/gpu_traps.c ignores the rest

/// Candidate pages from the registry, a ring: the constant ring alone publishes thousands a
/// frame, so only a bounded window of the newest objects is sampled. Lock-free; the signal
/// handler and the registry run on different threads.
std::array<std::atomic<u64>, kRing> g_candidates;
std::atomic<u64> g_cursor{0};

/// Pages protected for the current sample (0: already hit or free).
std::array<std::atomic<u64>, kMaxPages> g_batch;
std::atomic<u32> g_batch_count{0};
std::atomic<u64> g_armed{0};
std::atomic<u64> g_faults{0};
std::atomic<u64> g_layer_faults{0};

/// A write site: the faulting instruction (direct) or the caller (declared), tagged by source in
/// the top byte. Guest and host addresses both stay below 2^56.
struct Entry {
    std::atomic<u64> tag{0};
    std::atomic<u64> events{0};
    std::atomic<u64> bytes{0};
};
std::array<Entry, kEntries> g_entries;
std::atomic<u64> g_dropped{0};

std::atomic<u64> g_source_events[4];
std::atomic<u64> g_source_bytes[4];

const char* const kSourceNames[4] = {"libc", "file", "dma", "direct"};

u64 Mix(u64 value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    value ^= value >> 33;
    return value;
}

bool GuestCode(u64 address) {
    return address >= kGuestLow && address < kGuestHigh;
}

/// Width of the store at `rip`: enough to tell a 16/32-byte SIMD store from a scalar one and to
/// estimate the bytes a sampled fault wrote. Unknown instructions count as one byte.
u32 StoreWidth(u64 rip) {
#if !defined(__x86_64__) && !defined(_M_X64)
    // The faulting code is bbcpu's arm64 translation, not x86: the width is unknown.
    (void)rip;
    return 0;
#endif
    const auto* p = reinterpret_cast<const u8*>(rip);
    u32 i = 0;
    bool opsize = false, rexw = false, rep = false, repne = false;
    for (; i < 15; ++i) {
        const u8 b = p[i];
        if (b == 0x66) {
            opsize = true;
        } else if (b == 0xF3) {
            rep = true;
        } else if (b == 0xF2) {
            repne = true;
        } else if (b == 0x67 || b == 0xF0 || b == 0x2E || b == 0x36 || b == 0x3E ||
                   b == 0x26 || b == 0x64 || b == 0x65) {
            // lock/segment prefixes: no size change
        } else if (b >= 0x40 && b <= 0x4F) {
            rexw = (b & 8) != 0;
        } else {
            break;
        }
    }
    if (i >= 15) {
        return 1;
    }
    const u8 op = p[i];
    if (op == 0xC5) { // VEX2: C5 <RvvvvLpp> <opcode>
        if (i + 2 >= 15) {
            return 16;
        }
        const u8 opcode = p[i + 2];
        if (opcode == 0x11) { // vmovss/vmovsd are scalar whatever the VEX.L bit says
            const u8 pp = p[i + 1] & 3;
            if (pp == 2) {
                return 4;
            }
            if (pp == 3) {
                return 8;
            }
        }
        if (opcode == 0x11 || opcode == 0x29 || opcode == 0x7F || opcode == 0x2B ||
            opcode == 0xE7) {
            return (p[i + 1] & 4) ? 32 : 16;
        }
        return 16;
    }
    if (op == 0xC4) { // VEX3: C4 <RXBmmmmm> <WvvvvLpp> <opcode>
        if (i + 3 >= 15) {
            return 16;
        }
        const u8 opcode = p[i + 3];
        if (opcode == 0x11) {
            const u8 pp = p[i + 2] & 3;
            if (pp == 2) {
                return 4;
            }
            if (pp == 3) {
                return 8;
            }
        }
        if (opcode == 0x11 || opcode == 0x29 || opcode == 0x7F || opcode == 0x2B ||
            opcode == 0xE7) {
            return (p[i + 2] & 4) ? 32 : 16;
        }
        return 16;
    }
    if (op == 0x0F) {
        if (i + 1 >= 15) {
            return 1;
        }
        switch (p[i + 1]) {
        case 0x11: // movups/movupd/movss/movsd
            return rep ? 4 : repne ? 8 : 16;
        case 0x29: // movaps
        case 0x2B: // movntps
        case 0xE7: // movntdq
            return 16;
        case 0x7F: // movdqa/movdqu/movq
            return opsize || rep ? 16 : 8;
        case 0x13: // movlps
        case 0x17: // movhps
            return 8;
        default:
            return 4;
        }
    }
    switch (op) {
    case 0x88:
    case 0xC6:
    case 0x86:
    case 0xAA: // stosb
    case 0xFE:
        return 1;
    case 0x89:
    case 0x87:
    case 0xAB: // stosd/q
    case 0xFF: // inc/dec r/m
    case 0x01:
    case 0x09:
    case 0x11:
    case 0x19:
    case 0x21:
    case 0x29:
    case 0x31:
    case 0x39:
        return rexw ? 8 : opsize ? 2 : 4;
    case 0xC7:
        return rexw ? 8 : opsize ? 2 : 4;
    case 0x81:
        return rexw ? 8 : opsize ? 2 : 4;
    case 0x83:
        return rexw ? 8 : opsize ? 2 : 4;
    case 0x00:
    case 0x08:
    case 0x10:
    case 0x18:
    case 0x20:
    case 0x28:
    case 0x30:
    case 0x38:
    case 0x80:
    case 0xC0:
        return 1;
    case 0xC1:
    case 0xD1:
    case 0xD3:
        return rexw ? 8 : opsize ? 2 : 4;
    case 0xD0:
    case 0xD2:
        return 1;
    default:
        return 1;
    }
}

/// Async-signal-safe: the fault handler and the layer's trap handler call this.
void Record(int source, u64 key, u64 bytes) {
    const u64 tag = (key & kKeyMask) | (u64(source) << 56);
    if (tag == 0) {
        return;
    }
    u64 slot = Mix(tag) & (kEntries - 1);
    for (u32 probe = 0; probe < kMaxProbe; ++probe, slot = (slot + 1) & (kEntries - 1)) {
        Entry& entry = g_entries[slot];
        u64 seen = entry.tag.load(std::memory_order_acquire);
        if (seen == tag) {
            entry.events.fetch_add(1, std::memory_order_relaxed);
            entry.bytes.fetch_add(bytes, std::memory_order_relaxed);
            return;
        }
        if (seen != 0) {
            continue;
        }
        u64 expected = 0;
        if (!entry.tag.compare_exchange_strong(expected, tag, std::memory_order_acq_rel,
                                               std::memory_order_acquire)) {
            if (expected != tag) {
                continue;
            }
        }
        entry.events.fetch_add(1, std::memory_order_relaxed);
        entry.bytes.fetch_add(bytes, std::memory_order_relaxed);
        return;
    }
    g_dropped.fetch_add(1, std::memory_order_relaxed);
}

void ForgetSamplePage(u64 page);

/// Records the fault of a sampled page and lifts the census's protection from it. Every thread
/// that faults here does this (the mprotect is idempotent): a page taken by another thread must
/// not leave this one faulting on a read-only page it no longer owns.
void TakeSamplePage(u64 page) {
    // Forget first: between lifting the trap and forgetting, Arm could pick the page again and
    // forget would drop the fresh slot, leaving its trap armed.
    ForgetSamplePage(page);
    BineHost::SetTrap(page, kPageSize, kSampleReason, 0);
}

u32 SamplePeriod() {
    static const u32 period = [] {
        long long value = bb_env_int("BB_WRITER_CENSUS_PERIOD", 30);
        return u32(std::clamp<long long>(value, 1, 3600));
    }();
    return period;
}

u32 SamplePages() {
    static const u32 pages = [] {
        long long value = bb_env_int("BB_WRITER_CENSUS_PAGES", 64);
        return u32(std::clamp<long long>(value, 1, kMaxPages));
    }();
    return pages;
}

void PushCandidate(u64 page) {
    if (!page || page >= kTrapLimit) {
        return;
    }
    const u64 slot = g_cursor.fetch_add(1, std::memory_order_relaxed) & (kRing - 1);
    g_candidates[slot].store(page, std::memory_order_relaxed);
}

/// The faulting thread's page is done: drop it from the batch so the next Arm does not clear a
/// newer trap somebody else may have set on it.
void ForgetSamplePage(u64 page) {
    const u32 count = g_batch_count.load(std::memory_order_acquire);
    for (u32 i = 0; i < count; ++i) {
        u64 expected = page;
        if (g_batch[i].compare_exchange_strong(expected, 0, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
            return;
        }
    }
}

void Disarm() {
    const u32 count = g_batch_count.exchange(0, std::memory_order_acq_rel);
    for (u32 i = 0; i < count; ++i) {
        const u64 page = g_batch[i].exchange(0, std::memory_order_acq_rel);
        if (page) {
            BineHost::SetTrap(page, kPageSize, kSampleReason, 0);
        }
    }
}

void Arm(u64 frame) {
    Disarm();
    const u32 wanted = SamplePages();
    const u64 published = g_cursor.load(std::memory_order_acquire);
    if (published < wanted) {
        return;
    }
    const u64 first = published - wanted;
    u32 count = 0;
    for (u32 i = 0; i < wanted && count < kMaxPages; ++i) {
        const u64 page = g_candidates[(first + i) & (kRing - 1)].load(std::memory_order_relaxed);
        if (!page || (page & (kPageSize - 1)) != 0) {
            continue;
        }
        bool duplicate = false;
        for (u32 j = 0; j < count; ++j) {
            if (g_batch[j].load(std::memory_order_relaxed) == page) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }
        // A page somebody already traps faults through its owner, which records the writer for
        // the layer's copies; a second reason only adds a fault.
        if (BbLayer::WriteTraps::Reasons(page) != 0) {
            continue;
        }
        // Publish the slot before the trap: a faulting thread looks the page up in the batch, and
        // a store after the trap could race that lookup.
        g_batch[count].store(page, std::memory_order_release);
        g_batch_count.store(count + 1, std::memory_order_release);
        BineHost::SetTrap(page, kPageSize, kSampleReason, 1);
        ++count;
        g_armed.fetch_add(1, std::memory_order_relaxed);
    }
    g_batch_count.store(count, std::memory_order_release);
    (void)frame;
}

struct Top {
    u64 tag = 0;
    u64 events = 0;
    u64 bytes = 0;
};

} // namespace

bool Enabled() {
    static const bool enabled = bb_env_on("BB_WRITER_CENSUS");
    return enabled;
}

void NoteObject(u64 address, u64 size) {
    if (!Enabled() || !address) {
        return;
    }
    const u64 base = address & ~(kPageSize - 1);
    PushCandidate(base);
    if (size > kPageSize && size <= kTrapLimit) {
        // A second page spread over the object, so large buffers are not all judged by their head.
        const u64 pages = (size + kPageSize - 1) >> kPageShift;
        const u64 page = base + (Mix(address) % pages) * kPageSize;
        if (page != base) {
            PushCandidate(page);
        }
    }
}

void NoteWrite(u64 address, u64 size, int source, u64 caller) {
    if (!Enabled() || source < 0 || source >= 4) {
        return;
    }
    g_source_events[source].fetch_add(1, std::memory_order_relaxed);
    g_source_bytes[source].fetch_add(size, std::memory_order_relaxed);
    if (caller) {
        Record(source, caller, size);
    }
}

void NoteLayerFault(u64 rip, u64 address) {
    if (!Enabled()) {
        return;
    }
    const u64 page = address & ~(kPageSize - 1);
    if (BbLayer::WriteTraps::Reasons(page) & kSampleReason) {
        TakeSamplePage(page);
    }
    g_layer_faults.fetch_add(1, std::memory_order_relaxed);
    const u32 width = StoreWidth(rip);
    g_source_events[3].fetch_add(1, std::memory_order_relaxed);
    g_source_bytes[3].fetch_add(width, std::memory_order_relaxed);
    Record(3, rip, width);
}

bool OnFault(void* context, u64 address) {
    if (!Enabled() || !Common::IsWriteError(context)) {
        return false;
    }
    const u64 page = address & ~(kPageSize - 1);
    // Only the census's own protection: a page it sampled once is left to the layer, the image
    // or the buffer tracker from then on. This keeps a no-access trap (VramData) reachable.
    if (!(BbLayer::WriteTraps::Reasons(page) & kSampleReason)) {
        return false;
    }
    TakeSamplePage(page);
    const u64 rip = reinterpret_cast<u64>(Common::GetRip(context));
    g_faults.fetch_add(1, std::memory_order_relaxed);
    const u32 width = StoreWidth(rip);
    g_source_events[3].fetch_add(1, std::memory_order_relaxed);
    g_source_bytes[3].fetch_add(width, std::memory_order_relaxed);
    Record(3, rip, width);
    return true;
}

void OnFrame(u64 frame) {
    if (!Enabled() || frame == 0) {
        return;
    }
    if (frame % SamplePeriod() != 0) {
        return;
    }
    Arm(frame);
}

void Report() {
    if (!Enabled()) {
        return;
    }
    std::array<Top, kEntries> tops;
    u32 used = 0;
    for (const Entry& entry : g_entries) {
        const u64 tag = entry.tag.load(std::memory_order_acquire);
        if (!tag) {
            continue;
        }
        tops[used++] = {tag, entry.events.load(std::memory_order_relaxed),
                        entry.bytes.load(std::memory_order_relaxed)};
    }
    std::printf("writer census: frames sampled, %llu page arms, %llu sample faults, %llu layer "
                "faults, %llu sites (%llu dropped)\n",
                static_cast<unsigned long long>(g_armed.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_faults.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_layer_faults.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(used),
                static_cast<unsigned long long>(g_dropped.load(std::memory_order_relaxed)));
    std::printf("  declared:");
    for (u32 source = 0; source < 3; ++source) {
        std::printf(" %s %llu events %.1f MiB", kSourceNames[source],
                    static_cast<unsigned long long>(g_source_events[source].load()),
                    double(g_source_bytes[source].load()) / (1024.0 * 1024.0));
    }
    std::printf("; sampled direct: %llu events (%.2f MiB estimated)\n",
                static_cast<unsigned long long>(g_source_events[3].load()),
                double(g_source_bytes[3].load()) / (1024.0 * 1024.0));

    const auto by_bytes = [](const Top& a, const Top& b) { return a.bytes > b.bytes; };
    const auto by_events = [](const Top& a, const Top& b) { return a.events > b.events; };
    const u32 shown = std::min<u32>(20, used);
    std::partial_sort(tops.begin(), tops.begin() + shown, tops.begin() + used, by_bytes);
    std::printf("  top sites by bytes (source address events bytes):");
    for (u32 i = 0; i < shown; ++i) {
        const u32 source = u32(tops[i].tag >> 56);
        std::printf("\n    %-6s %#012llx %llu %llu", kSourceNames[source],
                    static_cast<unsigned long long>(tops[i].tag & kKeyMask),
                    static_cast<unsigned long long>(tops[i].events),
                    static_cast<unsigned long long>(tops[i].bytes));
    }
    std::partial_sort(tops.begin(), tops.begin() + shown, tops.begin() + used, by_events);
    std::printf("\n  top sites by events (source address events bytes):");
    for (u32 i = 0; i < shown; ++i) {
        const u32 source = u32(tops[i].tag >> 56);
        std::printf("\n    %-6s %#012llx %llu %llu", kSourceNames[source],
                    static_cast<unsigned long long>(tops[i].tag & kKeyMask),
                    static_cast<unsigned long long>(tops[i].events),
                    static_cast<unsigned long long>(tops[i].bytes));
    }
    std::printf("\n");
    std::fflush(stdout);

    const char* path = bb_env("BB_WRITER_CENSUS_FILE");
    if (!path || !*path) {
        return;
    }
    std::FILE* file = std::fopen(path, "w");
    if (!file) {
        return;
    }
    for (u32 i = 0; i < used; ++i) {
        const u32 source = u32(tops[i].tag >> 56);
        const u64 key = tops[i].tag & kKeyMask;
        std::fprintf(file, "%s %c %#llx %llu %llu\n", kSourceNames[source],
                     GuestCode(key) ? 'g' : 'h', static_cast<unsigned long long>(key),
                     static_cast<unsigned long long>(tops[i].events),
                     static_cast<unsigned long long>(tops[i].bytes));
    }
    std::fclose(file);
}

} // namespace BbMem::WriterCensus

extern "C" {
int bbgpu_writer_census = 0;

void bbgpu_writer_note_write(std::uint64_t address, std::uint64_t size, int source,
                             std::uint64_t caller) {
    if (!bbgpu_writer_census) {
        return;
    }
    BbMem::WriterCensus::NoteWrite(address, size, source, caller);
}
}

__attribute__((constructor)) static void InitWriterCensus() {
    bbgpu_writer_census = BbMem::WriterCensus::Enabled() ? 1 : 0;
}
