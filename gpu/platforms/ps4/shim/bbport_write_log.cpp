// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_write_log.h"
#include "platform/ps4_core_api.h"
#include "bbport_free_check.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <sys/uio.h>
#include <algorithm>
#include "common/guest_context.h"
#include <unistd.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace BbWriteLog {
namespace {
struct Entry {
    std::uint64_t address, size, first, tsc;
    std::uint32_t source, tid;
};
constexpr std::size_t Size = 1 << 20;
std::array<Entry, Size> ring;
std::atomic<std::uint64_t> head{0};
// Writes that contained the suspicious qword (see Note), with the exact address.
std::array<Entry, 256> hits;
std::atomic<std::uint64_t> hits_head{0};
constexpr std::uint64_t Pattern = 0x0000005300000000ull;
const char* const source_names[] = {"backing",          "WriteData",           "fence",
                                    "EOP (decoded)",    "WriteData (decoded)", "EOS (decoded)",
                                    "DmaData",          "GPU mirror copy (queued)"};

/// BB_WRITE_LOG_RANGE=addr[:size] (diagnostics): the guest range whose GPU-side writes (with
/// BB_WRITE_LOG=1) are printed the moment they happen, not only at a fault — a corrupted field that
/// the guest reads much later (or in a run that never faults) still names the writer. Default size
/// 0x400. The runtime's own copies (libc, file reads) into the range are logged by gpu_traps.c
/// without BB_WRITE_LOG.
struct WatchedRange {
    std::uint64_t address = 0, size = 0;
};
WatchedRange RangeWatch() {
    static const WatchedRange range = [] {
        WatchedRange r;
        const char* env = bb_env("BB_WRITE_LOG_RANGE");
        if (!env || !*env) {
            return r;
        }
        char* end = nullptr;
        r.address = std::strtoull(env, &end, 0);
        r.size = (end && *end == ':') ? std::strtoull(end + 1, nullptr, 0) : 0x400;
        if (r.size == 0) {
            r.size = 0x400;
        }
        if (r.size > (1ull << 32)) {
            r.size = 1ull << 32; // a dump of a larger range at a fault would print for minutes
        }
        return r;
    }();
    return range;
}

void NoteRangeHit(const Entry& e) {
    const WatchedRange range = RangeWatch();
    if (range.address == 0 || e.address >= range.address + range.size ||
        range.address >= e.address + e.size) {
        return;
    }
    static std::atomic<std::uint32_t> printed{0};
    if (printed.fetch_add(1, std::memory_order_relaxed) >= 256) {
        return;
    }
    std::fprintf(stderr,
                 "Write log: RANGE %s %#llx +%llu over %#llx first %#llx tid %u\n",
                 e.source < std::size(source_names) ? source_names[e.source] : "?",
                 (unsigned long long)e.address, (unsigned long long)e.size,
                 (unsigned long long)range.address, (unsigned long long)e.first, e.tid);
}

void Push(std::array<Entry, Size>& r, std::atomic<std::uint64_t>& h, const Entry& e) {
    r[h.fetch_add(1, std::memory_order_relaxed) % r.size()] = e;
}
} // namespace

void Record(std::uint64_t address, const void* data, std::uint64_t size, Source source);

int Mode() {
    static const int mode = [] {
        const char* env = bb_env("BB_WRITE_LOG");
        return env ? std::atoi(env) : 0;
    }();
    return mode;
}

bool Enabled() {
    return Mode() == 1;
}

void NoteIntent(std::uint64_t address, const void* data, std::uint64_t size, Source source) {
    if (Mode() == 2) {
        Record(address, data, size, source);
    }
}

void Note(std::uint64_t address, const void* data, std::uint64_t size, Source source) {
    if (Enabled()) {
        Record(address, data, size, source);
    }
}

void NoteMirrorCopy(std::uint64_t address, std::uint64_t size) {
    if (!Enabled()) return;
    const std::array<unsigned char, 64> no_data{};
    Record(address, no_data.data(), size, MirrorCopyIntent);
}

void Record(std::uint64_t address, const void* data, std::uint64_t size, Source source) {
    static thread_local const std::uint32_t tid = static_cast<std::uint32_t>(gettid());
    Entry e{address, size, 0, __rdtsc(), source, tid};
    std::memcpy(&e.first, data, size < 8 ? size : 8);
    Push(ring, head, e);
    NoteRangeHit(e);
    // Only small writes are scanned: scanning downloads of megabytes delays them enough to hide
    // the race this log is for.
    if (size > 64) {
        return;
    }
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::uint64_t at = (8 - (address & 7)) & 7; at + 8 <= size; at += 8) {
        std::uint64_t v;
        std::memcpy(&v, bytes + at, 8);
        if (v == Pattern) {
            Entry hit = e;
            hit.address = address + at;
            hit.first = v;
            hits[hits_head.fetch_add(1, std::memory_order_relaxed) % hits.size()] = hit;
        }
    }
}
void DumpRange(std::uint64_t address, std::uint64_t size) {
    if (Mode() == 0) {
        std::fprintf(stderr, "Write log: off (BB_WRITE_LOG=1 lists the writes into this range)\n");
        return;
    }
    const std::uint64_t now = __rdtsc(), n = head.load();
    int shown = 0;
    for (std::uint64_t i = n; i-- > (n > Size ? n - Size : 0) && shown < 64;) {
        const Entry& e = ring[i % Size];
        if (e.address < address + size && address < e.address + e.size) {
            std::fprintf(stderr,
                         "Write log: into range %s %#llx +%llu first %#llx tid %u, %.3f s before\n",
                         e.source < std::size(source_names) ? source_names[e.source] : "?",
                         (unsigned long long)e.address, (unsigned long long)e.size,
                         (unsigned long long)e.first, e.tid, double(now - e.tsc) / 3.0e9);
            ++shown;
        }
    }
    std::fprintf(stderr, "Write log: %d of %llu logged writes in %#llx +%llu\n", shown,
                 (unsigned long long)n, (unsigned long long)address, (unsigned long long)size);
}
} // namespace BbWriteLog

extern "C" void bbgpu_dump_guest_writes(void* ucontext) {
    using namespace BbWriteLog;
    // The guest's registers at the fault (gpu/common/guest_context.h); zeros where the signal holds
    // none (native arm64 outside bbcpu's translated code).
    GuestContext storage{};
    const GuestContext* c = guest_context_of_signal(ucontext, &storage);
    BbFreeCheck::DumpAtFault(c ? std::uint64_t(GUEST_RAX(c)) : 0, c ? std::uint64_t(GUEST_R14(c)) : 0);
    if (Mode() == 0) {
        return;
    }
    std::uint64_t regs[8] = {};
    if (c) {
        const std::uint64_t at_fault[] = {std::uint64_t(GUEST_RAX(c)), std::uint64_t(GUEST_RBX(c)),
                                          std::uint64_t(GUEST_RCX(c)), std::uint64_t(GUEST_RDX(c)),
                                          std::uint64_t(GUEST_RSI(c)), std::uint64_t(GUEST_RDI(c)),
                                          std::uint64_t(GUEST_R14(c)), std::uint64_t(GUEST_R15(c))};
        std::copy(std::begin(at_fault), std::end(at_fault), regs);
    }
    const char* names[] = {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r14", "r15"};
    for (int i = 0; i < 8; ++i) {
        std::fprintf(stderr, "Write log: %s=%#llx\n", names[i], (unsigned long long)regs[i]);
    }
    const std::uint64_t now = __rdtsc();
    const auto print = [&](const Entry& e, const char* what) {
        std::fprintf(stderr,
                     "Write log: %s %s %#llx +%llu first %#llx tid %u, %.3f s before the fault\n",
                     what, e.source < std::size(source_names) ? source_names[e.source] : "?",
                     (unsigned long long)e.address, (unsigned long long)e.size,
                     (unsigned long long)e.first, e.tid, double(now - e.tsc) / 3.0e9);
    };
    // BB_WRITE_LOG_RANGE: the watched range's writes (printed live too) and its current content.
    if (const WatchedRange range = RangeWatch(); range.address) {
        DumpRange(range.address, range.size);
        int shown = 0;
        for (std::uint64_t at = range.address;
             at < range.address + range.size && shown < 256; at += 8, ++shown) {
            std::uint64_t value = 0;
            struct iovec local = {&value, sizeof value}, remote = {(void*)(uintptr_t)at, sizeof value};
            if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) != (ssize_t)sizeof value) {
                break;
            }
            std::fprintf(stderr, "Write log: range [%#llx] = %#llx\n", (unsigned long long)at,
                         (unsigned long long)value);
        }
    }
    const std::uint64_t nh = hits_head.load();
    for (std::uint64_t i = nh > hits.size() ? nh - hits.size() : 0; i < nh; ++i) {
        print(hits[i % hits.size()], "pattern");
    }
    // The block the guest read (rax) and all logged writes into it or its neighbours.
    const std::uint64_t block = regs[0];
    for (std::uint64_t at = block - 0x30; at < block + 0x60; at += 8) {
        std::uint64_t value = 0;
        struct iovec local = {&value, sizeof value}, remote = {(void*)(uintptr_t)at, sizeof value};
        if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) != (ssize_t)sizeof value) {
            std::fprintf(stderr, "Write log: [%#llx] unreadable\n", (unsigned long long)at);
            continue;
        }
        std::fprintf(stderr, "Write log: [%#llx] = %#llx\n", (unsigned long long)at,
                     (unsigned long long)value);
    }
    {
        const std::uint64_t n = head.load();
        int shown = 0;
        for (std::uint64_t i = n; i-- > (n > Size ? n - Size : 0) && shown < 200;) {
            const Entry& e = ring[i % Size];
            if (e.address + e.size > block - 0x30 && e.address < block + 0x60) {
                print(e, "in block");
                ++shown;
            }
        }
        shown = 0;
        for (std::uint64_t i = n; i-- > (n > Size ? n - Size : 0) && shown < 40;) {
            const Entry& e = ring[i % Size];
            if ((e.first & 0xffffffffull) == 0x53 || (e.first >> 32) == 0x53) {
                print(e, "value 0x53");
                ++shown;
            }
        }
    }
    // Writes that cover the chunk header the guest read (rax..rax+0x40) or the registers.
    const std::uint64_t n = head.load();
    int shown = 0;
    for (std::uint64_t i = n; i-- > (n > Size ? n - Size : 0) && shown < 64;) {
        const Entry& e = ring[i % Size];
        bool near = false;
        for (const auto r : regs) {
            near |= r + 0x1000 > e.address && r < e.address + e.size + 0x1000;
        }
        if (near) {
            print(e, "near");
            ++shown;
        }
    }
    std::fprintf(stderr, "Write log: %llu writes logged\n", (unsigned long long)n);
}
