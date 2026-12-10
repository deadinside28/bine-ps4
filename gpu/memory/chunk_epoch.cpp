// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport memory: thin C++ adapter over `bine-sdk/include/bine/gpu_resources_abi.h` for ChunkEpoch
// (with standalone-test fallback when `libbine_core.so` is not linked).
#include "memory/chunk_epoch.h"

#ifndef _WIN32
#include <pthread.h>
#include <sys/mman.h>
#endif
#include <array>
#include <new>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <bine/gpu_resources_abi.h>

#include "bbport_toggles.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

#if defined(BINE_TASK1_STANDALONE_TEST) || defined(BINE_COMPUTE_CACHE_STANDALONE_TEST) || \
    defined(BINE_WAVE7B_STANDALONE_TEST) || defined(BINE_WAVE9C_STANDALONE_TEST) ||       \
    defined(BINE_DIRECT_BINDLESS_STANDALONE_TEST) || defined(BINE_PRIMARY_STREAM_STANDALONE_TEST)
#define BINE_PS4_CHUNK_EPOCH_STANDALONE 1
#endif

namespace BbMem::ChunkEpoch {

namespace {

[[nodiscard]] bool UntrappedCacheEnabled() noexcept {
    static const bool on = !bb_env_off("BB_CHUNK_BUMP_UNTRAPPED_CACHE");
    return on;
}

#ifndef BINE_PS4_CHUNK_EPOCH_STANDALONE
[[nodiscard]] const BineGpuResourcesApi* ResourcesApi() noexcept {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    return bine_gpu_resources_api_usable(api) != 0 ? api : nullptr;
}
#else
std::atomic<u32> g_standalone_trap_active{0};
std::atomic<u32> g_standalone_trap_epoch{0};

struct StandaloneUntrappedFilter {
    static constexpr std::size_t kSlots = 32u;
    struct Slot {
        u32 chunk{0xFFFFFFFFu};
        u32 expected_val{0u};
        u64 obs_epoch{0ull};
        bool untrapped{false};
    };
    std::array<Slot, kSlots> slots{};
};

#ifndef _WIN32
pthread_key_t g_standalone_filter_key{};
pthread_once_t g_standalone_filter_once = PTHREAD_ONCE_INIT;

void DestroyStandaloneFilter(void* raw) {
    delete static_cast<StandaloneUntrappedFilter*>(raw);
}

void InitStandaloneFilterKey() {
    pthread_key_create(&g_standalone_filter_key, &DestroyStandaloneFilter);
}

StandaloneUntrappedFilter* GetStandaloneFilter() noexcept {
    pthread_once(&g_standalone_filter_once, &InitStandaloneFilterKey);
    auto* flt = static_cast<StandaloneUntrappedFilter*>(pthread_getspecific(g_standalone_filter_key));
    if (flt == nullptr) {
        flt = new (std::nothrow) StandaloneUntrappedFilter{};
        if (flt != nullptr) {
            pthread_setspecific(g_standalone_filter_key, flt);
        }
    }
    return flt;
}
#else
StandaloneUntrappedFilter* GetStandaloneFilter() noexcept {
    return nullptr;
}
#endif

void BumpStandaloneFromUntrappedRuntime(VAddr address, u64 size) noexcept {
    auto* const slots = table;
    if (!slots || size == 0 || address >= Limit) {
        return;
    }
    if (!GateEnabled() || GetMode() == Mode::Shadow ||
        g_standalone_trap_active.load(std::memory_order_acquire) != 0u) {
        Bump(address, size);
        return;
    }
    StandaloneUntrappedFilter* flt = GetStandaloneFilter();
    if (flt == nullptr) {
        Bump(address, size);
        return;
    }
    const bool cache_untrapped = UntrappedCacheEnabled();
    const u32 trap_ep = g_standalone_trap_epoch.load(std::memory_order_acquire);
    const u64 submit_stamp = BbStats::guest_submit_stamp.load(std::memory_order_relaxed);
    const u64 cpu_ep = LoadCpuChangeEpoch(std::memory_order_relaxed);
    const u64 obs_epoch = (submit_stamp * 0x9E3779B97F4A7C15ull) ^
                          (cpu_ep * 0xBF58476D1CE4E5B9ull) ^
                          static_cast<u64>(trap_ep) ^ 1ull;
    const u64 last = (size > Limit - address ? Limit - 1 : address + size - 1) >> Shift;
    const std::size_t slot_mask = cache_untrapped ? (StandaloneUntrappedFilter::kSlots - 1u) : 7u;
    for (u64 chunk = address >> Shift; chunk <= last; ++chunk) {
        auto& s = flt->slots[static_cast<std::size_t>(chunk & slot_mask)];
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
        const bool is_untrapped = cache_untrapped ? (!Trapped(chunk << Shift, u64{1} << Shift)) : false;
        s = {static_cast<u32>(chunk), next_val, obs_epoch, is_untrapped};
    }
}
#endif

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
#ifndef BINE_PS4_CHUNK_EPOCH_STANDALONE
    if (const BineGpuResourcesApi* api = ResourcesApi()) {
        api->chunk_epoch_begin_trap_change();
    }
#else
    if (GateEnabled()) {
        g_standalone_trap_active.fetch_add(1u, std::memory_order_acq_rel);
        g_standalone_trap_epoch.fetch_add(1u, std::memory_order_acq_rel);
    }
#endif
}

void EndTrapChange() noexcept {
#ifndef BINE_PS4_CHUNK_EPOCH_STANDALONE
    if (const BineGpuResourcesApi* api = ResourcesApi()) {
        api->chunk_epoch_end_trap_change();
    }
#else
    if (GateEnabled()) {
        g_standalone_trap_active.fetch_sub(1u, std::memory_order_acq_rel);
    }
#endif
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
#ifndef BINE_PS4_CHUNK_EPOCH_STANDALONE
    if (const BineGpuResourcesApi* api = ResourcesApi()) {
        if (api->chunk_epoch_get_shared != nullptr) {
            if (BineGpuChunkEpochSharedState* sh = api->chunk_epoch_get_shared()) {
                BindSharedCpuChangeEpoch(reinterpret_cast<std::atomic<u64>*>(&sh->cpu_change_epoch));
            }
        }
        if (GetMode() == Mode::Off || table != nullptr) {
            return;
        }
        BineGpuChunkEpochConfig cfg{};
        bine_gpu_chunk_epoch_config_init(&cfg);
        cfg.mode = (GetMode() == Mode::Shadow) ? BINE_GPU_CHUNK_EPOCH_SHADOW
                                               : BINE_GPU_CHUNK_EPOCH_ON;
        cfg.gate_enabled = GateEnabled() ? 1u : 0u;
        cfg.untrapped_bump_cache = UntrappedCacheEnabled() ? 1u : 0u;
        cfg.register_host_hooks = 1u;

        BineGpuChunkEpochOps ops{};
        bine_gpu_chunk_epoch_ops_init(&ops);
        ops.is_trapped = [](void*, uint64_t addr, uint64_t sz) -> int32_t {
            return BineHost::TrapCovered(addr, sz);
        };
        ops.guest_submit_stamp = reinterpret_cast<const uint64_t*>(&BbStats::guest_submit_stamp);

        BineGpuChunkEpochSharedState* shared = nullptr;
        if (api->chunk_epoch_init(&cfg, &ops, &shared) == 0 && shared != nullptr) {
            BindSharedCpuChangeEpoch(
                reinterpret_cast<std::atomic<u64>*>(&shared->cpu_change_epoch));
            if (shared->table != nullptr) {
                table = reinterpret_cast<std::atomic<u32>*>(shared->table);
                if (GetMode() == Mode::Shadow) {
                    std::atexit([] { PrintShadow("exit"); });
                }
                return;
            }
        }
    }
#else
    if (GetMode() == Mode::Off || table != nullptr) {
        return;
    }
    (void)UntrappedCacheEnabled();
#endif
    void* const memory = mmap(nullptr, Slots * sizeof(u32), PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (memory == MAP_FAILED) {
        std::perror("bbport: chunk epoch table");
        return;
    }
    table = static_cast<std::atomic<u32>*>(memory);
    BineHost::SetChunkBumpHook([](std::uint64_t address, std::uint64_t size) {
#ifdef BINE_PS4_CHUNK_EPOCH_STANDALONE
        BumpStandaloneFromUntrappedRuntime(std::uintptr_t(address), size);
#else
        Bump(std::uintptr_t(address), size);
#endif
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
    std::printf("ChunkEpoch shadow (%s): lookups %llu, global hits %llu, chunk hits %llu, extra "
                "hits %llu (resolved %llu, unresolved %llu), chunk stricter %llu, MISMATCHES %llu, "
                "uploads in extra hits %llu\n",
                when, static_cast<unsigned long long>(s.lookups.load()),
                static_cast<unsigned long long>(s.global_hits.load()),
                static_cast<unsigned long long>(s.chunk_hits.load()),
                static_cast<unsigned long long>(s.extra_hits.load()),
                static_cast<unsigned long long>(s.resolved.load()),
                static_cast<unsigned long long>(s.unresolved.load()),
                static_cast<unsigned long long>(s.chunk_stricter.load()),
                static_cast<unsigned long long>(s.mismatches.load()),
                static_cast<unsigned long long>(s.uploads.load()));
    std::fflush(stdout);
}

} // namespace BbMem::ChunkEpoch
