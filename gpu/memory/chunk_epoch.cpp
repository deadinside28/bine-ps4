// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "memory/chunk_epoch.h"

#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <array>
#include <memory>

#include "bbport_toggles.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

namespace BbMem::ChunkEpoch {

namespace {

std::atomic<u32> g_trap_change_active{0};
std::atomic<u64> g_trap_change_epoch{1};

struct ChunkBumpThreadFilter {
    static constexpr size_t kSlots = 32;
    struct Slot {
        u32 chunk = ~0u;
        u32 expected_val = 0;
        u64 obs_epoch = 0;
        bool untrapped = false;
    };
    std::array<Slot, kSlots> slots{};
};

[[nodiscard]] bool UntrappedCacheEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_CHUNK_BUMP_UNTRAPPED_CACHE");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

ChunkBumpThreadFilter& GetChunkBumpThreadFilter() {
    static thread_local std::unique_ptr<ChunkBumpThreadFilter> tls_flt;
    if (!tls_flt) {
        tls_flt = std::make_unique<ChunkBumpThreadFilter>();
    }
    return *tls_flt;
}

void BumpFromRuntimeHook(VAddr address, u64 size) {
    auto* const slots = table;
    if (!slots || size == 0 || address >= Limit) {
        return;
    }
    if (!GateEnabled() || GetMode() == Mode::Shadow ||
        g_trap_change_active.load(std::memory_order_acquire) != 0u) {
        Bump(address, size);
        return;
    }
    const bool cache_untrapped = UntrappedCacheEnabled();
    const u64 trap_ep = g_trap_change_epoch.load(std::memory_order_acquire);
    const u64 obs_epoch =
        (BbStats::guest_submit_stamp.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull) ^
        (cpu_change_epoch.load(std::memory_order_relaxed) * 0xBF58476D1CE4E5B9ull) ^
        trap_ep ^ 1ull;
    ChunkBumpThreadFilter& flt = GetChunkBumpThreadFilter();
    const u64 last = (size > Limit - address ? Limit - 1 : address + size - 1) >> Shift;
    const size_t slot_mask = cache_untrapped ? (ChunkBumpThreadFilter::kSlots - 1u) : 7u;
    for (u64 chunk = address >> Shift; chunk <= last; ++chunk) {
        auto& s = flt.slots[static_cast<size_t>(chunk & slot_mask)];
        if (s.chunk == static_cast<u32>(chunk) && s.obs_epoch == obs_epoch &&
            slots[chunk].load(std::memory_order_relaxed) == s.expected_val) {
            if (cache_untrapped) {
                if (s.untrapped) {
                    continue;
                }
            } else if (!Trapped(chunk << Shift, u64{1} << Shift)) {
                continue;
            }
        }
        const u32 next_val = slots[chunk].fetch_add(1u, std::memory_order_acq_rel) + 1u;
        const bool is_untrapped =
            cache_untrapped ? (!Trapped(chunk << Shift, u64{1} << Shift)) : false;
        s = {static_cast<u32>(chunk), next_val, obs_epoch, is_untrapped};
    }
}

} // namespace

bool GateEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_CHUNK_EPOCH_GATE");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

void BeginTrapChange() noexcept {
    g_trap_change_active.fetch_add(1u, std::memory_order_acq_rel);
    g_trap_change_epoch.fetch_add(1ull, std::memory_order_acq_rel);
}

void EndTrapChange() noexcept {
    g_trap_change_epoch.fetch_add(1ull, std::memory_order_acq_rel);
    g_trap_change_active.fetch_sub(1u, std::memory_order_acq_rel);
}

Mode GetMode() {
    static const Mode mode = [] {
        const char* env = bb_env("BB_CHUNK_COHERENCE");
        if (!env || !*env) {
            return Mode::On;
        }
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) {
            return Mode::Off;
        }
        return std::strcmp(env, "shadow") == 0 ? Mode::Shadow : Mode::On;
    }();
    return mode;
}

void Init() {
    if (GetMode() == Mode::Off || table) {
        return;
    }
    void* const memory = mmap(nullptr, Slots * sizeof(u32), PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (memory == MAP_FAILED) {
        std::perror("bbport: chunk epoch table");
        return;
    }
    table = static_cast<std::atomic<u32>*>(memory);
    BineHost::SetChunkBumpHook([](std::uint64_t address, std::uint64_t size) {
        BumpFromRuntimeHook(std::uintptr_t(address), size);
    });
    if (GetMode() == Mode::Shadow) {
        std::atexit([] { PrintShadow("exit"); });
    }
}

bool Trapped(VAddr address, u64 size) {
    return BineHost::TrapCovered(address, size) != 0;
}

ShadowStats& Shadow() {
    static ShadowStats stats;
    return stats;
}

void PrintShadow(const char* when) {
    const auto& s = Shadow();
    std::printf("ChunkEpoch shadow (%s): lookups %llu, global hits %llu, chunk hits %llu, extra hits "
                "%llu (resolved %llu, unresolved %llu), chunk stricter %llu, MISMATCHES %llu, "
                "uploads in extra hits %llu\n",
                when, (unsigned long long)s.lookups.load(), (unsigned long long)s.global_hits.load(),
                (unsigned long long)s.chunk_hits.load(), (unsigned long long)s.extra_hits.load(),
                (unsigned long long)s.resolved.load(), (unsigned long long)s.unresolved.load(),
                (unsigned long long)s.chunk_stricter.load(), (unsigned long long)s.mismatches.load(),
                (unsigned long long)s.uploads.load());
    std::fflush(stdout);
}

} // namespace BbMem::ChunkEpoch
