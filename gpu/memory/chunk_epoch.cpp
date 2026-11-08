// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "memory/chunk_epoch.h"

#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "shim/bb_env.h"

extern "C" {
void runtime_memory_set_chunk_bump_hook(void (*hook)(std::uintptr_t, std::uint64_t));
int runtime_memory_trap_covered(std::uintptr_t address, std::uint64_t size);
}

namespace BbMem::ChunkEpoch {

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
    runtime_memory_set_chunk_bump_hook(
        [](std::uintptr_t address, std::uint64_t size) { Bump(address, size); });
    if (GetMode() == Mode::Shadow) {
        std::atexit([] { PrintShadow("exit"); });
    }
}

bool Trapped(VAddr address, u64 size) {
    return runtime_memory_trap_covered(address, size) != 0;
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
