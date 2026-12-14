// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the port's environment variables (BB_*), read through here only. Every name is listed,
// with what it does, in bb_env_vars.def next to this file (docs/ENVIRONMENT.md is made from it by
// scripts/env_vars.py; tests/test_env_vars.py fails on a name read here and missing there, or listed
// there and read nowhere). C and C++.
#ifndef BB_ENV_H
#define BB_ENV_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
#include <atomic>
#endif

#ifndef _WIN32
/* The preset writes its switches with setenv. A strict C translation unit (no _GNU_SOURCE) gets
 * no declaration from glibc's stdlib.h; this one is the same as glibc's. */
#ifdef __cplusplus
extern "C" {
#endif
extern int setenv(const char* name, const char* value, int overwrite);
extern int unsetenv(const char* name);
extern char** environ;
#ifdef __cplusplus
}
#endif
#endif

#ifdef __cplusplus
#define BB_ENV_INLINE inline
#else
#define BB_ENV_INLINE static inline
#endif

#ifndef _WIN32
enum {
    BB_ENV_CACHE_SLOTS = 1024,
    BB_ENV_CACHE_MASK = BB_ENV_CACHE_SLOTS - 1,
    BB_ENV_CACHE_WAYS = 8,
    BB_ENV_CACHE_NAME_WORDS = 6,
    BB_ENV_CACHE_MAX_NAME = BB_ENV_CACHE_NAME_WORDS * 8 - 1
};

typedef struct BbEnvCacheSlot {
    uint64_t seq;
    uint64_t name_hash;
    uint32_t name_len;
    uint32_t env_idx;
    char** snap_environ;
    const char* snap_entry;
    uint32_t snap_count;
    uint32_t manual_epoch;
    const char* value;
    uint64_t name_words[BB_ENV_CACHE_NAME_WORDS];
} BbEnvCacheSlot;

typedef struct BbEnvCacheState {
    int init_state; /* 0 = uninit, 1 = initializing, 2 = enabled, 3 = disabled */
    unsigned char write_lock;
    uint32_t manual_epoch;
    uint32_t victim_clock;
    BbEnvCacheSlot slots[BB_ENV_CACHE_SLOTS];
} BbEnvCacheState;

BB_ENV_INLINE BbEnvCacheState* bb_env_cache_state(void) {
    static BbEnvCacheState state;
    return &state;
}

BB_ENV_INLINE void bb_env_invalidate_cache(void) {
    BbEnvCacheState* st = bb_env_cache_state();
    __atomic_fetch_add(&st->manual_epoch, 1u, __ATOMIC_ACQ_REL);
    const int cur_state = __atomic_load_n(&st->init_state, __ATOMIC_ACQUIRE);
    if (cur_state >= 2) {
        const char* cache_env = getenv("BB_ENV_CACHE");
        const int next_state = (cache_env != NULL && cache_env[0] == '0') ? 3 : 2;
        if (next_state != cur_state) {
            __atomic_store_n(&st->init_state, next_state, __ATOMIC_RELEASE);
        }
    }
}

BB_ENV_INLINE uint32_t bb_env_cache_epoch_direct(void) {
    BbEnvCacheState* st = bb_env_cache_state();
    return __atomic_load_n(&st->manual_epoch, __ATOMIC_ACQUIRE);
}
#else
BB_ENV_INLINE uint32_t* bb_env_win32_epoch_ptr(void) {
    static uint32_t epoch = 0u;
    return &epoch;
}
BB_ENV_INLINE void bb_env_invalidate_cache(void) {
#ifdef __cplusplus
    std::atomic_ref<uint32_t>{*bb_env_win32_epoch_ptr()}.fetch_add(1u, std::memory_order_acq_rel);
#else
    ++(*bb_env_win32_epoch_ptr());
#endif
}
BB_ENV_INLINE uint32_t bb_env_cache_epoch_direct(void) {
#ifdef __cplusplus
    return std::atomic_ref<uint32_t>{*bb_env_win32_epoch_ptr()}.load(std::memory_order_acquire);
#else
    return *bb_env_win32_epoch_ptr();
#endif
}
#endif

#ifndef BINE_BB_ENV_EPOCH_DEFINED
#define BINE_BB_ENV_EPOCH_DEFINED 1
static inline uint32_t bb_env_cache_epoch(void) {
    return bb_env_cache_epoch_direct();
}
#endif

/// One switch of the BB_V2_READY=full preset.
typedef struct BbEnvReadyPreset {
    const char* name;
    const char* value;
} BbEnvReadyPreset;

/// BB_V2_READY=full: the maintained set of the functional Ready switches (their names are in
/// docs/ENVIRONMENT.md). An entry is written into the environment only when its variable is
/// not set, so `BB_V2_READY=full BB_V2_READY_TYPED=0` keeps TYPED off. Diagnostics, experiments
/// and the switches that start worker threads are left out on purpose: the Steam Deck budget
/// (four cores, 15 W) does not pay for extra Ready workers. BB_V2_READY_FLAT_ONLY also stays out
/// of the D0 preset: BB_V2_READY=verify cannot compare its flat reads (the flat-only module has no
/// page-table arm), so D0 keeps it an explicit opt-in; with BB_GAME_VK_DIRECT (outside
/// BB_V2_READY=verify), ReadyFlatOnlyWanted() turns it on by default unless set to 0.
static const BbEnvReadyPreset bb_env_ready_preset_entries[] = {
    // Wider admission: the functional set the 2026-11 runs measured as growth of the Ready share.
    // Vertex pull is deliberately not here: D0 draws keep the hardware vertex fetch, and only
    // BB_GAME_VK_DIRECT (which records secondaries without a fixed-function vertex input) and
    // BB_PASS_LIGHT_VERTEX=pull turn it on. On the Deck G-buffer the pulled VS was ~3.7x C0 by
    // ticks; with the hardware fetch it dropped to ~1.6x before the flat-read fixes.
    {"BB_V2_READY_IMAGES", "1"},
    {"BB_V2_READY_TYPED", "1"},
    {"BB_V2_READY_FORMATTED", "1"},
    {"BB_V2_READY_RECT_QUAD", "1"},
    {"BB_V2_READY_GEOM_TESS", "1"},
    {"BB_V2_READY_LANE_OPS", "1"},
    {"BB_V2_READY_MIP_BIAS", "1"},
    {"BB_V2_READY_MOTION", "1"},
    {"BB_V2_READY_PLAIN_UPGRADE", "1"},
    // The read path and the draw's flat arguments:
    {"BB_V2_READY_PAGE_CACHE", "1"},
    {"BB_V2_READY_ONE_WALK", "1"},
    {"BB_V2_READY_SRT_DIRECT", "1"},
    {"BB_V2_READY_UNIFORM_READS", "1"},
    {"BB_V2_READY_TSHARP_INDEX", "1"},
    {"BB_V2_READY_INDEX_MEMO", "1"},
    {"BB_V2_READY_UNIFORM_INDEX", "1"},
    {"BB_V2_READY_LAZY_SHARP", "1"},
    {"BB_V2_READY_FLAT_ROOTS", "1"},
    {"BB_V2_READY_NESTED_SRT", "1"},
    {"BB_V2_GPU_FLAT_PREP", "1"},
    // One-prep-per-thin-pass was the largest Ready cost outside the shaders on the Bloodborne
    // D0 G-buffer (6.26 ms/frame, +12.9 % FPS); the 2026-11-23 Deck series verified the host row
    // and 4x180 s stability. Batch pass replay keeps its own prep and is not affected.
    {"BB_V2_GPU_FLAT_PREP_SINGLE", "0"},
    {"BB_V2_READY_BDA_CONST", "1"},
    // The typed decoders promoted by the 2026-11-22 Deck G-buffer series: TYPED_SPEC,
    // TYPED_LAZY_WINDOW and TYPED_FAST gave verify 0 and 24 artifact-free frames on D0.
    // TYPED_PULL and the pulled-attribute reads of TYPED_HW need BB_V2_READY_VERTEX_PULL
    // (D1 / BB_PASS_LIGHT_VERTEX=pull) and were measured with it in the same series; TYPED_HW
    // also sizes the CPU flat row (960 vs 512 bytes) whether vertex pull is on or off, and a
    // draw without pulled attributes does not read that part.
    {"BB_V2_READY_TYPED_SPEC", "1"},
    {"BB_V2_READY_TYPED_PULL", "1"},
    {"BB_V2_READY_TYPED_HW", "1"},
    {"BB_V2_READY_TYPED_LAZY_WINDOW", "1"},
    {"BB_V2_READY_TYPED_FAST", "1"},
    // Admission: the libGnm record verdict and the traps that keep its tables safe.
    {"BB_V2_READY_TRAP_TABLES", "1"},
    // The earlier preset armed the 4 KiB page guard; its mprotect cost on every table trap was
    // 1000-1900/frame on Bloodborne (2026-11-22 Neon audit), so the whole-chunk wait (the code
    // default) is the preset value again.
    {"BB_V2_READY_TRAP_PAGES", "0"},
    {"BB_V2_READY_ADMIT_RECORD", "1"},
    {"BB_V2_READY_SCAN_OFF_CAPTURED", "1"},
    {"BB_V2_READY_ADMIT_FAST", "1"},
    {"BB_V2_READY_WRITE_WAIT", "1"},
    // The O(1) contracts admit a table that is a libGnm/libc registered command-buffer range
    // without the draw-time mprotect trap or chunk epoch. Bloodborne's G-buffer draws were 80 %
    // of `gate_gnm_unadmitted` on the chunk check (the trap/epoch moved between publication and
    // the draw) while their tables are exactly those registered ranges (2026-11-21 measurement).
    {"BB_GNM_LIB_ADMIT_CONTRACTS", "1"},
    // Stage B's measured-safe per-pass gates (already on by default; named so the preset is whole).
    {"BB_V2_READY_B_STEP_GATE", "1"},
    {"BB_V2_READY_B_GATE_DEFER", "1"},
    {"BB_V2_READY_B_VERTEX_TRIM", "1"},
};

/// Copies the preset's switches into the environment, never overwriting a variable the caller
/// set (even an empty one). Cheap to call often: an unchanged variable is not written.
static inline void bb_env_apply_ready_preset(void) {
    const char* ready = getenv("BB_V2_READY");
    if (ready == NULL || strcmp(ready, "full") != 0) {
        return;
    }
    int changed = 0;
    for (size_t i = 0; i < sizeof(bb_env_ready_preset_entries) / sizeof(bb_env_ready_preset_entries[0]);
         ++i) {
        const BbEnvReadyPreset* entry = &bb_env_ready_preset_entries[i];
#ifndef _WIN32
        if (getenv(entry->name) == NULL) {
            setenv(entry->name, entry->value, 0);
            changed = 1;
        }
#else
        if (getenv(entry->name) == NULL) {
            _putenv_s(entry->name, entry->value);
            changed = 1;
        }
#endif
    }
    if (changed) {
        bb_env_invalidate_cache();
    }
}

/// Applies non-overwriting `(name, value)` defaults (e.g. from a selected game profile) and
/// expands `BB_V2_READY=full` if newly seeded. Explicit user environment variables always win.
static inline void bb_env_apply_defaults(const BbEnvReadyPreset* defs, size_t count) {
    if (defs == NULL || count == 0) {
        return;
    }
    int changed = 0;
    for (size_t i = 0; i < count; ++i) {
        if (defs[i].name == NULL || defs[i].value == NULL) {
            continue;
        }
#ifndef _WIN32
        if (getenv(defs[i].name) == NULL) {
            setenv(defs[i].name, defs[i].value, 0);
            changed = 1;
        }
#else
        if (getenv(defs[i].name) == NULL) {
            _putenv_s(defs[i].name, defs[i].value);
            changed = 1;
        }
#endif
    }
    if (changed) {
        bb_env_invalidate_cache();
    }
    bb_env_apply_ready_preset();
}

#ifndef _WIN32
BB_ENV_INLINE const char* bb_env_lookup_slow(BbEnvCacheState* st, const char* name,
                                             uint64_t name_hash, uint32_t len,
                                             const uint64_t* nw, uint32_t nwords,
                                             uint32_t preferred_slot) {
    char** const cur_env = __atomic_load_n(&environ, __ATOMIC_RELAXED);
    const uint32_t cur_ep = __atomic_load_n(&st->manual_epoch, __ATOMIC_ACQUIRE);
    uint32_t found_idx = 0xFFFFFFFFu;
    const char* found_entry = NULL;
    const char* found_val = NULL;
    uint32_t env_count = 0;
    if (cur_env != NULL) {
        for (uint32_t i = 0; cur_env[i] != NULL; ++i) {
            const char* entry = cur_env[i];
            if (strncmp(entry, name, len) == 0 && entry[len] == '=') {
                found_idx = i;
                found_entry = entry;
                found_val = entry + len + 1;
                break;
            }
            env_count = i + 1u;
        }
    }
    const char* snap_entry =
        (found_idx != 0xFFFFFFFFu)
            ? found_entry
            : ((env_count > 0 && cur_env != NULL) ? cur_env[env_count - 1u] : NULL);

    while (__atomic_test_and_set(&st->write_lock, __ATOMIC_ACQUIRE)) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
    uint32_t target = preferred_slot;
    if (target == 0xFFFFFFFFu) {
        const uint32_t base = (uint32_t)((name_hash ^ (name_hash >> 32)) & BB_ENV_CACHE_MASK);
        for (uint32_t w = 0; w < BB_ENV_CACHE_WAYS; ++w) {
            const uint32_t idx = (base + w) & BB_ENV_CACHE_MASK;
            BbEnvCacheSlot* s = &st->slots[idx];
            const uint64_t sq = __atomic_load_n(&s->seq, __ATOMIC_RELAXED);
            if (sq == 0) {
                target = idx;
                break;
            }
            if (s->name_hash == name_hash && s->name_len == len) {
                uint32_t k = 0;
                for (; k < nwords; ++k) {
                    if (s->name_words[k] != nw[k]) {
                        break;
                    }
                }
                if (k == nwords) {
                    target = idx;
                    break;
                }
            }
        }
        if (target == 0xFFFFFFFFu) {
            const uint32_t way = st->victim_clock++ & (BB_ENV_CACHE_WAYS - 1u);
            target = (base + way) & BB_ENV_CACHE_MASK;
        }
    }

    BbEnvCacheSlot* dst = &st->slots[target];
    const uint64_t old_seq = __atomic_load_n(&dst->seq, __ATOMIC_RELAXED);
    const uint64_t odd_seq = (old_seq & ~(uint64_t)1u) + 1u;
    (void)__atomic_exchange_n(&dst->seq, odd_seq, __ATOMIC_ACQ_REL);

    __atomic_store_n(&dst->name_hash, name_hash, __ATOMIC_RELAXED);
    __atomic_store_n(&dst->name_len, len, __ATOMIC_RELAXED);
    __atomic_store_n(&dst->env_idx, found_idx, __ATOMIC_RELAXED);
    __atomic_store_n(&dst->snap_environ, cur_env, __ATOMIC_RELAXED);
    __atomic_store_n(&dst->snap_entry, snap_entry, __ATOMIC_RELAXED);
    __atomic_store_n(&dst->snap_count, env_count, __ATOMIC_RELAXED);
    __atomic_store_n(&dst->manual_epoch, cur_ep, __ATOMIC_RELAXED);
    __atomic_store_n(&dst->value, found_val, __ATOMIC_RELAXED);
    for (uint32_t k = 0; k < BB_ENV_CACHE_NAME_WORDS; ++k) {
        __atomic_store_n(&dst->name_words[k], k < nwords ? nw[k] : 0u, __ATOMIC_RELAXED);
    }

    __atomic_store_n(&dst->seq, odd_seq + 1u, __ATOMIC_RELEASE);
    __atomic_clear(&st->write_lock, __ATOMIC_RELEASE);
    return found_val;
}
#endif

/// The variable's text, or NULL when it is not set. The first read also expands BB_V2_READY=full,
/// so every later read (here or through getenv) sees the preset. Defined unconditionally so TUs
/// that included `platform/ps4_core_api.h` before `shim/bb_env.h` still bind the seqlock cache.
BB_ENV_INLINE const char* bb_env_cached_get(const char* name) {
    if (name == NULL) {
        return NULL;
    }
#ifndef _WIN32
    BbEnvCacheState* st = bb_env_cache_state();
    int state = __atomic_load_n(&st->init_state, __ATOMIC_ACQUIRE);
    if (__builtin_expect(state < 2, 0)) {
        int expected = 0;
        if (__atomic_compare_exchange_n(&st->init_state, &expected, 1, 0, __ATOMIC_ACQ_REL,
                                        __ATOMIC_ACQUIRE)) {
            bb_env_apply_ready_preset();
            const char* cache_env = getenv("BB_ENV_CACHE");
            const int next_state = (cache_env != NULL && cache_env[0] == '0') ? 3 : 2;
            __atomic_store_n(&st->init_state, next_state, __ATOMIC_RELEASE);
            state = next_state;
        } else {
            while ((state = __atomic_load_n(&st->init_state, __ATOMIC_ACQUIRE)) < 2) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
    if (__builtin_expect(state == 3, 0)) {
        return getenv(name);
    }

    const size_t raw_len = strlen(name);
    if (__builtin_expect(raw_len == 0 || raw_len > BB_ENV_CACHE_MAX_NAME, 0)) {
        return getenv(name);
    }
    const uint32_t len = (uint32_t)raw_len;
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; ++i) {
        h ^= (uint8_t)name[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;

    uint64_t nw[BB_ENV_CACHE_NAME_WORDS];
    for (uint32_t k = 0; k < BB_ENV_CACHE_NAME_WORDS; ++k) {
        nw[k] = 0;
    }
    memcpy(nw, name, len);
    const uint32_t nwords = (len + 8u) >> 3;

    const uint32_t base = (uint32_t)((h ^ (h >> 32)) & BB_ENV_CACHE_MASK);
    uint32_t matched_slot = 0xFFFFFFFFu;
    char** const cur_env = __atomic_load_n(&environ, __ATOMIC_RELAXED);
    const uint32_t cur_ep = __atomic_load_n(&st->manual_epoch, __ATOMIC_ACQUIRE);

    for (uint32_t w = 0; w < BB_ENV_CACHE_WAYS; ++w) {
        const uint32_t idx = (base + w) & BB_ENV_CACHE_MASK;
        const BbEnvCacheSlot* slot = &st->slots[idx];
        const uint64_t s1 = __atomic_load_n(&slot->seq, __ATOMIC_ACQUIRE);
        if (s1 == 0) {
            break;
        }
        if ((s1 & 1u) != 0) {
            continue;
        }
        if (__atomic_load_n(&slot->name_hash, __ATOMIC_ACQUIRE) != h ||
            __atomic_load_n(&slot->name_len, __ATOMIC_ACQUIRE) != len) {
            continue;
        }
        uint32_t k = 0;
        for (; k < nwords; ++k) {
            if (__atomic_load_n(&slot->name_words[k], __ATOMIC_ACQUIRE) != nw[k]) {
                break;
            }
        }
        if (k != nwords) {
            continue;
        }
        matched_slot = idx;
        if (__atomic_load_n(&slot->manual_epoch, __ATOMIC_ACQUIRE) == cur_ep &&
            __atomic_load_n(&slot->snap_environ, __ATOMIC_ACQUIRE) == cur_env) {
            const uint32_t env_idx = __atomic_load_n(&slot->env_idx, __ATOMIC_ACQUIRE);
            const char* snap_entry = __atomic_load_n(&slot->snap_entry, __ATOMIC_ACQUIRE);
            const uint32_t snap_cnt = __atomic_load_n(&slot->snap_count, __ATOMIC_ACQUIRE);
            const char* val = __atomic_load_n(&slot->value, __ATOMIC_ACQUIRE);
            if (__atomic_load_n(&slot->seq, __ATOMIC_ACQUIRE) == s1) {
                int env_ok = 0;
                if (cur_env == NULL) {
                    env_ok = (env_idx == 0xFFFFFFFFu && snap_cnt == 0);
                } else if (env_idx != 0xFFFFFFFFu) {
                    env_ok = (cur_env[env_idx] == snap_entry);
                } else {
                    env_ok = (cur_env[snap_cnt] == NULL &&
                              (snap_cnt == 0 || cur_env[snap_cnt - 1u] == snap_entry));
                }
                if (env_ok) {
                    return val;
                }
            }
        }
        break;
    }
    return bb_env_lookup_slow(st, name, h, len, nw, nwords, matched_slot);
#else
    static int preset_state = 0;
    if (__atomic_load_n(&preset_state, __ATOMIC_ACQUIRE) != 2) {
        int expected = 0;
        if (__atomic_compare_exchange_n(&preset_state, &expected, 1, 0, __ATOMIC_ACQ_REL,
                                        __ATOMIC_ACQUIRE)) {
            bb_env_apply_ready_preset();
            __atomic_store_n(&preset_state, 2, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&preset_state, __ATOMIC_ACQUIRE) != 2) {
            }
        }
    }
    return getenv(name);
#endif
}

BB_ENV_INLINE int bb_env_cached_bool(const char* name, int default_value) {
    const char* v = bb_env_cached_get(name);
    if (v == NULL || v[0] == '\0') {
        return default_value;
    }
    if (v[0] == '1' || strcmp(v, "on") == 0 || strcmp(v, "true") == 0) {
        return 1;
    }
    if (v[0] == '0' || strcmp(v, "off") == 0 || strcmp(v, "false") == 0) {
        return 0;
    }
    return default_value;
}

#ifdef __cplusplus
namespace bb_env_detail {

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline bool cached_bool_slow(std::atomic<uint64_t>& slot, const char* name,
                             bool default_val) noexcept {
#ifndef _WIN32
    BbEnvCacheState* const st = bb_env_cache_state();
    if (__builtin_expect(__atomic_load_n(&st->init_state, __ATOMIC_ACQUIRE) < 2, 0)) {
        (void)bb_env_cached_get(name);
    }
    const uint32_t ep_before = __atomic_load_n(&st->manual_epoch, __ATOMIC_ACQUIRE);
    const bool val = bb_env_cached_bool(name, default_val ? 1 : 0) != 0;
    const int cur_state = __atomic_load_n(&st->init_state, __ATOMIC_ACQUIRE);
    const uint32_t ep_after = __atomic_load_n(&st->manual_epoch, __ATOMIC_ACQUIRE);
    const uint32_t tag = ep_after + 1u;
    if (__builtin_expect(cur_state == 2 && ep_before == ep_after && tag != 0u, 1)) {
        const uint64_t packed = (static_cast<uint64_t>(tag) << 32) | (val ? 1ULL : 0ULL);
        slot.store(packed, std::memory_order_relaxed);
    }
    return val;
#else
    const bool val = bb_env_cached_bool(name, default_val ? 1 : 0) != 0;
    slot.store((1ULL << 32) | (val ? 1ULL : 0ULL), std::memory_order_relaxed);
    return val;
#endif
}

inline bool cached_bool_fast(std::atomic<uint64_t>& slot, const char* name,
                             bool default_val) noexcept {
#ifndef _WIN32
    const uint64_t word = slot.load(std::memory_order_relaxed);
    const uint32_t cur_ep =
        __atomic_load_n(&bb_env_cache_state()->manual_epoch, __ATOMIC_RELAXED);
    const uint32_t want_tag = cur_ep + 1u;
    if (__builtin_expect(want_tag != 0u && static_cast<uint32_t>(word >> 32) == want_tag, 1)) {
        return (word & 1ULL) != 0ULL;
    }
    return cached_bool_slow(slot, name, default_val);
#else
    const uint64_t word = slot.load(std::memory_order_relaxed);
    if (__builtin_expect(static_cast<uint32_t>(word >> 32) == 1u, 1)) {
        return (word & 1ULL) != 0ULL;
    }
    return cached_bool_slow(slot, name, default_val);
#endif
}

/// Lock-free epoch-tagged cache for derived env values (bools, small enums, uint32_t):
/// `[63:32] = manual_epoch + 1`, `[31:0] = static_cast<uint32_t>(val)`.
/// Automatically recomputes whenever `bb_env_invalidate_cache()` advances the epoch
/// (e.g. when `Game::Select()` applies profile env defaults or `BB_V2_READY=full`).
template <typename T, typename ComputeFn>
inline T cached_epoch_value(std::atomic<uint64_t>& slot, ComputeFn&& compute) noexcept {
    const uint32_t cur_ep = bb_env_cache_epoch();
    const uint32_t want_tag = cur_ep + 1u;
    const uint64_t word = slot.load(std::memory_order_relaxed);
    if (__builtin_expect(want_tag != 0u && static_cast<uint32_t>(word >> 32) == want_tag, 1)) {
        return static_cast<T>(static_cast<uint32_t>(word));
    }
    const T val = compute();
    const uint32_t ep_after = bb_env_cache_epoch();
    const uint32_t tag = ep_after + 1u;
    if (__builtin_expect(ep_after == cur_ep && tag != 0u, 1)) {
        const uint64_t packed =
            (static_cast<uint64_t>(tag) << 32) | static_cast<uint32_t>(val);
        slot.store(packed, std::memory_order_relaxed);
    }
    return val;
}

} // namespace bb_env_detail

/// Lock-free per-call-site boolean environment switch cache in the translation layer:
/// `[63:32] = manual_epoch + 1`, `[0] = bool_val`.
/// Hot path performs 1 relaxed load of the static atomic slot and compares against `manual_epoch`
/// (0 `strlen`, 0 FNV-1a, 0 TLS, 100% compatible with `bb_env_invalidate_cache()`).
#define BB_ENV_CACHED_BOOL(name_literal, default_val)                                          \
    ([]() noexcept -> bool {                                                                   \
        static std::atomic<uint64_t> bb_env_bool_slot_{0ULL};                                  \
        return ::bb_env_detail::cached_bool_fast(bb_env_bool_slot_, (name_literal ""),         \
                                                 static_cast<bool>(default_val));              \
    }())
#else
#define BB_ENV_CACHED_BOOL(name_literal, default_val)                                          \
    (bb_env_cached_bool((name_literal ""), (default_val) ? 1 : 0) != 0)
#endif

BB_ENV_INLINE long long bb_env_cached_int(const char* name, long long fallback) {
    const char* v = bb_env_cached_get(name);
    if (v == NULL || v[0] == '\0') {
        return fallback;
    }
    const int hex = v[0] == '0' && (v[1] == 'x' || v[1] == 'X');
    return strtoll(v, NULL, hex ? 16 : 10);
}

BB_ENV_INLINE double bb_env_cached_float(const char* name, double fallback) {
    const char* v = bb_env_cached_get(name);
    return (v != NULL && v[0] != '\0') ? strtod(v, NULL) : fallback;
}

#ifdef __cplusplus
extern "C" inline
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, used))
#endif
const char* bb_env_cached_lookup(const char* name) {
    return bb_env_cached_get(name);
}

extern "C" inline
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, used))
#endif
uint32_t bb_env_cache_epoch_lookup(void) {
    return bb_env_cache_epoch_direct();
}
#endif

#ifndef BINE_BB_ENV_CORE_HELPERS_DEFINED
#define BINE_BB_ENV_CORE_HELPERS_DEFINED
BB_ENV_INLINE const char* bb_env(const char* name) {
    return bb_env_cached_get(name);
}

/// Set and starting with '1' (BB_X=1).
static inline int bb_env_on(const char* name) {
    const char* value = bb_env(name);
    return value && value[0] == '1';
}

/// Set and starting with '0' (BB_X=0: a feature on by default switched off).
static inline int bb_env_off(const char* name) {
    const char* value = bb_env(name);
    return value && value[0] == '0';
}

/// BB_CPU_DECK_OPT=1: Steam Deck CPU/TDP optimization pack (default 1).
static inline int bb_cpu_deck_opt(void) {
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) {
        on = !bb_env_off("BB_CPU_DECK_OPT");
    }
    return on;
}
#endif // BINE_BB_ENV_CORE_HELPERS_DEFINED

/// BB_SHADER_V2 with its default applied: unset or empty is "on" (the v2 translator draws);
/// "0" and "off" select "off"; any other value is returned as it is.
static inline const char* bb_shader_v2_mode(void) {
    const char* value = bb_env("BB_SHADER_V2");
    if (!value || !value[0]) {
        return "on";
    }
    if (strcmp(value, "0") == 0 || strcmp(value, "off") == 0) {
        return "off";
    }
    return value;
}

/// BB_SHADER_PRECOMPILE_GPL with its default applied: unset enables GPL when the game's own GX
/// threads record their draws (BB_GAME_VK_DIRECT=1/on/true, the D1 path: its published pipelines
/// are Ready and build their libraries through GPL). Unset without D1 keeps the old off default.
/// An explicit value is never overridden, so =0 stays the rollback (and =1 opts in outside D1).
static inline int bb_gpl_precompile_enabled(void) {
    const char* value = bb_env("BB_SHADER_PRECOMPILE_GPL");
    if (value != NULL) {
        return value[0] == '1';
    }
    const char* direct = bb_env("BB_GAME_VK_DIRECT");
    return direct != NULL &&
           (direct[0] == '1' || strcmp(direct, "on") == 0 || strcmp(direct, "true") == 0);
}

/// BB_V2_READY's value, as the Ready code reads it. `full` is the preset above; `1*`, `verify`
/// and `measure` keep their old meanings, anything else stays off.
typedef enum BbEnvReadyMode {
    BB_ENV_READY_OFF = 0,
    BB_ENV_READY_ON,
    BB_ENV_READY_VERIFY,
    BB_ENV_READY_MEASURE,
    BB_ENV_READY_FULL,
} BbEnvReadyMode;

static inline BbEnvReadyMode bb_env_ready_mode(void) {
    const char* value = bb_env("BB_V2_READY");
    if (value && value[0] == '1') {
        return BB_ENV_READY_ON;
    }
    if (value && strcmp(value, "verify") == 0) {
        return BB_ENV_READY_VERIFY;
    }
    if (value && strcmp(value, "measure") == 0) {
        return BB_ENV_READY_MEASURE;
    }
    if (value && strcmp(value, "full") == 0) {
        return BB_ENV_READY_FULL;
    }
    return BB_ENV_READY_OFF;
}

#ifndef BINE_BB_ENV_NUM_HELPERS_DEFINED
#define BINE_BB_ENV_NUM_HELPERS_DEFINED
/// The variable as a number (decimal, or hex after 0x), or `fallback` when it is not set or empty.
static inline long long bb_env_int(const char* name, long long fallback) {
    return bb_env_cached_int(name, fallback);
}

/// The variable as a decimal fraction, or `fallback` when it is not set or empty.
static inline double bb_env_float(const char* name, double fallback) {
    return bb_env_cached_float(name, fallback);
}
#endif // BINE_BB_ENV_NUM_HELPERS_DEFINED

#if defined(BINE_BASE_H) || (defined(__has_include) && __has_include("bine/base.h"))
#include "bine/base.h"

static inline const char* bb_env_ops_get_str_(void* user_data, const char* name) {
    (void)user_data;
    return bb_env_cached_get(name);
}

static inline int bb_env_ops_get_bool_(void* user_data, const char* name, int default_value) {
    (void)user_data;
    return bb_env_cached_bool(name, default_value);
}

static inline int64_t bb_env_ops_get_int_(void* user_data, const char* name, int64_t fallback) {
    (void)user_data;
    return (int64_t)bb_env_cached_int(name, (long long)fallback);
}

static inline double bb_env_ops_get_float_(void* user_data, const char* name, double fallback) {
    (void)user_data;
    return bb_env_cached_float(name, fallback);
}

static inline void bb_env_ops_apply_presets_(void* user_data) {
    (void)user_data;
    bb_env_apply_ready_preset();
}

static inline void bb_env_populate_bine_ops(BineEnvOps* ops) {
    if (ops == NULL) {
        return;
    }
    bine_env_ops_init(ops);
    ops->get_str = bb_env_ops_get_str_;
    ops->get_bool = bb_env_ops_get_bool_;
    ops->get_int = bb_env_ops_get_int_;
    ops->get_float = bb_env_ops_get_float_;
    ops->apply_presets = bb_env_ops_apply_presets_;
}

BB_ENV_INLINE const BineEnvOps* bb_env_bine_ops(void) {
    static BineEnvOps ops;
    static int init_state = 0;
    if (__atomic_load_n(&init_state, __ATOMIC_ACQUIRE) != 2) {
        int expected = 0;
        if (__atomic_compare_exchange_n(&init_state, &expected, 1, 0, __ATOMIC_ACQ_REL,
                                        __ATOMIC_ACQUIRE)) {
            bb_env_populate_bine_ops(&ops);
            __atomic_store_n(&init_state, 2, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&init_state, __ATOMIC_ACQUIRE) != 2) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
    return &ops;
}
#endif

#endif
