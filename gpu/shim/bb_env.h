// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the port's environment variables (BB_*), read through here only. Every name is listed,
// with what it does, in bb_env_vars.def next to this file (docs/ENVIRONMENT.md is made from it by
// scripts/env_vars.py; tests/test_env_vars.py fails on a name read here and missing there, or listed
// there and read nowhere). C and C++.
#ifndef BB_ENV_H
#define BB_ENV_H

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
/* The preset writes its switches with setenv. A strict C translation unit (no _GNU_SOURCE) gets
 * no declaration from glibc's stdlib.h; this one is the same as glibc's. */
extern int setenv(const char* name, const char* value, int overwrite);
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
    for (size_t i = 0; i < sizeof(bb_env_ready_preset_entries) / sizeof(bb_env_ready_preset_entries[0]);
         ++i) {
        const BbEnvReadyPreset* entry = &bb_env_ready_preset_entries[i];
#ifndef _WIN32
        if (getenv(entry->name) == NULL) {
            setenv(entry->name, entry->value, 0);
        }
#else
        if (getenv(entry->name) == NULL) {
            _putenv_s(entry->name, entry->value);
        }
#endif
    }
}

/// Applies non-overwriting `(name, value)` defaults (e.g. from a selected game profile) and
/// expands `BB_V2_READY=full` if newly seeded. Explicit user environment variables always win.
static inline void bb_env_apply_defaults(const BbEnvReadyPreset* defs, size_t count) {
    if (defs == NULL || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        if (defs[i].name == NULL || defs[i].value == NULL) {
            continue;
        }
#ifndef _WIN32
        if (getenv(defs[i].name) == NULL) {
            setenv(defs[i].name, defs[i].value, 0);
        }
#else
        if (getenv(defs[i].name) == NULL) {
            _putenv_s(defs[i].name, defs[i].value);
        }
#endif
    }
    bb_env_apply_ready_preset();
}

/// The variable's text, or NULL when it is not set. The first read in a translation unit also
/// expands BB_V2_READY=full, so every later read (here or through getenv) sees the preset.
/// 0: not expanded, 1: one thread is expanding, 2: done: setenv must not run beside a getenv
/// (glibc moves environ), and two first reads may start on two threads of the same TU.
#ifndef BINE_BB_ENV_CORE_HELPERS_DEFINED
#define BINE_BB_ENV_CORE_HELPERS_DEFINED
static inline const char* bb_env(const char* name) {
    static int preset_state = 0;
    if (__atomic_load_n(&preset_state, __ATOMIC_ACQUIRE) != 2) {
        int expected = 0;
        if (__atomic_compare_exchange_n(&preset_state, &expected, 1, 0, __ATOMIC_ACQ_REL,
                                        __ATOMIC_ACQUIRE)) {
            bb_env_apply_ready_preset();
            __atomic_store_n(&preset_state, 2, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&preset_state, __ATOMIC_ACQUIRE) != 2) {
                /* The other thread is writing the preset into the environment. */
            }
        }
    }
    return getenv(name);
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
    const char* value = bb_env(name);
    if (!value || !value[0]) {
        return fallback;
    }
    const int hex = value[0] == '0' && (value[1] == 'x' || value[1] == 'X');
    return strtoll(value, NULL, hex ? 16 : 10);
}

/// The variable as a decimal fraction, or `fallback` when it is not set or empty.
static inline double bb_env_float(const char* name, double fallback) {
    const char* value = bb_env(name);
    return value && value[0] ? strtod(value, NULL) : fallback;
}
#endif // BINE_BB_ENV_NUM_HELPERS_DEFINED

#endif
