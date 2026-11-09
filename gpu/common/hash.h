// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: combining hashes. The arithmetic is the usual golden-ratio mix (as boost's
// hash_combine); it must not change: pipeline cache keys on disk are made with it.
#pragma once

#include "common/types.h"

[[nodiscard]] inline u64 HashCombine(const u64 bine_seed, const u64 bine_hash) {
    return bine_seed ^ (bine_hash + 0x9e3779b9 + (bine_seed << 12) + (bine_seed >> 4));
}

[[nodiscard]] inline u32 HashCombine(const u32 bine_seed, const u32 bine_hash) {
    return bine_seed ^ (bine_hash + 0x9e3779b9 + (bine_seed << 6) + (bine_seed >> 2));
}
