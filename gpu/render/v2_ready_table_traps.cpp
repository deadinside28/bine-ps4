// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_table_traps.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>

#include <x86intrin.h>

#include "bblayer_write_traps.h"
#include "memory/chunk_epoch.h"
#include "render/rasterizer.h"
#include "shim/bb_env.h"
#include "shim/bbport_copy.h"
#include "shim/bbport_threads.h"
#include "shim/bbport_toggles.h"

namespace Vulkan::V2ReadyTableTraps {
namespace {

using BbLayer::WriteTraps::Table;

constexpr u64 kChunk = u64{1} << BbMem::ChunkEpoch::Shift;
/// The layer's own rule for a block the game may write (SCE_KERNEL_PROT_CPU_WRITE); the trap is
/// the runtime's page protection, on the same mappings.
constexpr int kCpuWrite = 0x2;

extern "C" uint64_t runtime_tsc_frequency(void);
extern "C" int runtime_memory_vma_info(std::uintptr_t address, int* prot, int* type,
                                      std::uintptr_t* end);

std::atomic<u64> g_armed{0}, g_already{0}, g_skipped{0}, g_faults{0}, g_announced{0}, g_lifts{0},
    g_waits{0}, g_wait_skips{0}, g_wait_cycles{0}, g_lift_cycles{0}, g_arm_cycles{0};

[[nodiscard]] bool ChunkTrapped(VAddr base) noexcept {
    return (BbLayer::WriteTraps::Reasons(base) & Table) != 0;
}

/// The whole chunk in one writable mapping: a chunk with an unmapped or read-only page would fault
/// on the game's write with no owner that could lift it.
[[nodiscard]] bool ChunkWritable(VAddr base) noexcept {
    int prot = 0, type = -1;
    uintptr_t end = 0;
    return runtime_memory_vma_info(base, &prot, &type, &end) && (prot & kCpuWrite) != 0 &&
           end >= base + kChunk;
}

void ArmChunk(VAddr base) noexcept {
    if (base >= BbMem::ChunkEpoch::Limit || BbMem::ChunkEpoch::Limit - base < kChunk) {
        g_skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (ChunkTrapped(base)) {
        g_already.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!ChunkWritable(base)) {
        g_skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 start = __rdtsc();
    BbLayer::WriteTraps::Set(base, kChunk, Table, true);
    g_arm_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
    g_armed.fetch_add(1, std::memory_order_relaxed);
}

void LiftChunk(VAddr base) noexcept {
    const u64 start = __rdtsc();
    BbLayer::WriteTraps::Set(base, kChunk, Table, false); // the runtime bumps the chunk's epoch
    g_lift_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
    g_lifts.fetch_add(1, std::memory_order_relaxed);
}

/// The write is about to land (a fault, or an announced copy): every queued Ready draw whose
/// recorded reads touch the chunk must have run. On the GPU side threads and its helper threads
/// (Vulkan recording, guest copy: the submissions wait for them) the write's own ordering waited
/// already, and waiting there could hold the GPU that must run those draws. A speculative reader
/// recovers at its own jump point instead of waiting. A guest thread must not submit the draws
/// itself (its Record would race stage B's chunk): it asks the producer for the submission and
/// waits for it without a timeout (v2_ready_reads.cpp).
void WaitReads(Rasterizer& rasterizer, VAddr base) noexcept {
    if (rasterizer.IsGpuSideThread() || BbThreads::gpu_side_helper || BbCopy::OnCopyThread() ||
        runtime_fault_recover != nullptr) {
        g_wait_skips.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 start = __rdtsc();
    rasterizer.WaitForReadyReadsOfNoSubmit(base, kChunk);
    g_wait_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
    g_waits.fetch_add(1, std::memory_order_relaxed);
}

struct Window {
    u64 armed = 0, faults = 0, announced = 0, waits = 0;
    bool valid = false;
    std::chrono::steady_clock::time_point last{};
};

Window& GetWindow() {
    static Window window;
    return window;
}

[[nodiscard]] double PerSecond(u64 delta, double seconds) noexcept {
    return seconds > 0.001 ? double(delta) / seconds : 0.0;
}

} // namespace

bool Enabled() {
    static const bool enabled = bb_env_on("BB_V2_READY_TRAP_TABLES");
    return enabled;
}

void Arm(VAddr address, u64 size) {
    if (!Enabled() || size == 0) {
        return;
    }
    const VAddr end = address + size; // callers pass the 4-byte SRT word; no wrap below 2^40
    for (u64 chunk = address >> BbMem::ChunkEpoch::Shift;
         chunk <= (end - 1) >> BbMem::ChunkEpoch::Shift; ++chunk) {
        ArmChunk(chunk << BbMem::ChunkEpoch::Shift);
    }
}

bool OnFault(Rasterizer& rasterizer, VAddr address) {
    if (!Enabled() || (BbLayer::WriteTraps::Reasons(address) & Table) == 0) {
        return false;
    }
    const VAddr base = address & ~(kChunk - 1);
    g_faults.fetch_add(1, std::memory_order_relaxed);
    WaitReads(rasterizer, base);
    LiftChunk(base);
    return true;
}

void BeforeAnnouncedWrite(Rasterizer& rasterizer, VAddr address, u64 size) {
    if (!Enabled() || size == 0) {
        return;
    }
    const VAddr end = address + size;
    for (u64 chunk = address >> BbMem::ChunkEpoch::Shift;
         chunk <= (end - 1) >> BbMem::ChunkEpoch::Shift; ++chunk) {
        const VAddr base = chunk << BbMem::ChunkEpoch::Shift;
        if (!ChunkTrapped(base)) {
            continue;
        }
        g_announced.fetch_add(1, std::memory_order_relaxed);
        WaitReads(rasterizer, base);
        LiftChunk(base);
    }
}

Summary GetSummary() {
    return Summary{
        .armed = g_armed.load(std::memory_order_relaxed),
        .already = g_already.load(std::memory_order_relaxed),
        .skipped = g_skipped.load(std::memory_order_relaxed),
        .faults = g_faults.load(std::memory_order_relaxed),
        .announced = g_announced.load(std::memory_order_relaxed),
        .lifts = g_lifts.load(std::memory_order_relaxed),
        .waits = g_waits.load(std::memory_order_relaxed),
        .wait_skips = g_wait_skips.load(std::memory_order_relaxed),
        .wait_cycles = g_wait_cycles.load(std::memory_order_relaxed),
        .lift_cycles = g_lift_cycles.load(std::memory_order_relaxed),
        .arm_cycles = g_arm_cycles.load(std::memory_order_relaxed),
    };
}

void Report() {
    if (!Enabled()) {
        return;
    }
    const Summary s = GetSummary();
    Window& window = GetWindow();
    const auto now = std::chrono::steady_clock::now();
    const double seconds =
        window.valid ? std::chrono::duration<double>(now - window.last).count() : 0.0;
    const u64 armed = s.armed - window.armed;
    const u64 faults = s.faults - window.faults;
    const u64 announced = s.announced - window.announced;
    const u64 waits = s.waits - window.waits;
    window = Window{.armed = s.armed, .faults = s.faults, .announced = s.announced,
                    .waits = s.waits, .valid = true, .last = now};
    const double hz = double(std::max<u64>(1, runtime_tsc_frequency()));
    const auto us_per = [hz](u64 cycles, u64 calls) {
        return calls == 0 ? 0.0 : double(cycles) * 1e6 / hz / double(calls);
    };
    std::printf("BbGnmReadyTableTraps: arm=%llu (+%llu, %.1f/s) already=%llu skipped=%llu "
                "faults=%llu (+%llu, %.1f/s) announced=%llu (+%llu) lifts=%llu waits=%llu (+%llu, "
                "skipped=%llu); cost us: arm=%.2f wait=%.2f lift=%.2f\n",
                (unsigned long long)s.armed, (unsigned long long)armed, PerSecond(armed, seconds),
                (unsigned long long)s.already, (unsigned long long)s.skipped,
                (unsigned long long)s.faults, (unsigned long long)faults,
                PerSecond(faults, seconds), (unsigned long long)s.announced,
                (unsigned long long)announced, (unsigned long long)s.lifts,
                (unsigned long long)s.waits, (unsigned long long)waits,
                (unsigned long long)s.wait_skips,
                us_per(s.arm_cycles, s.armed), us_per(s.wait_cycles, s.waits),
                us_per(s.lift_cycles, s.lifts));
}

} // namespace Vulkan::V2ReadyTableTraps
