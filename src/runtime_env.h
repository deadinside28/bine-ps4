/* SPDX-FileCopyrightText: Copyright 2026 bbport contributors
 * SPDX-License-Identifier: GPL-2.0-or-later */
/* Thin C99 runtime environment helpers over public `include/bine/base.h`.
 * Keeps `src/` independent of internal `gpu/shim/bb_env.h`. */
#ifndef BB_RUNTIME_ENV_H
#define BB_RUNTIME_ENV_H

#include "bine/base.h"

static inline const char *bb_env(const char *name) {
    return bine_env_get(NULL, name);
}

static inline int bb_env_on(const char *name) {
    return bine_env_on(NULL, name);
}

static inline int bb_env_off(const char *name) {
    return bine_env_off(NULL, name);
}

static inline long long bb_env_int(const char *name, long long fallback) {
    return (long long)bine_env_int(NULL, name, (int64_t)fallback);
}

static inline double bb_env_float(const char *name, double fallback) {
    return bine_env_float(NULL, name, fallback);
}

#endif /* BB_RUNTIME_ENV_H */
