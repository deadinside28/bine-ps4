// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "gnm_lib/bbport_gnm_consts.h"

#include <atomic>
#include <cstdint>

namespace BbGnmConsts::Detail {

extern std::atomic<std::uint64_t> g_hook_notes;
extern std::atomic<std::uint64_t> g_hook_origins[4];
extern std::atomic<std::uint64_t> g_hook_arena_direct;
extern std::atomic<std::uint64_t> g_inline_arena_direct;
extern std::atomic<std::uint64_t> g_trapped_direct;
extern std::atomic<std::uint64_t> g_warmup_copy;
extern std::atomic<std::uint64_t> g_wrap_hazard_copy;
extern std::atomic<std::uint64_t> g_subeop_recovered;
extern std::atomic<std::uint64_t> g_sub_eop_copy;
extern std::atomic<std::uint64_t> g_unaligned_copy;
extern std::atomic<std::uint64_t> g_no_source_copy;
extern std::atomic<std::uint64_t> g_other_copy;
extern std::atomic<std::uint64_t> g_gpu_hazard_copy;
extern std::atomic<std::uint64_t> g_chunk_cache_hits;
extern std::atomic<std::uint64_t> g_chunk_cache_misses;
extern std::atomic<std::uint64_t> g_wraps_detected;
extern std::atomic<std::uint64_t> g_hot_wraps_detected;

extern std::atomic<std::uint64_t> g_shadow_checked;
extern std::atomic<std::uint64_t> g_shadow_changed_bind;
extern std::atomic<std::uint64_t> g_shadow_changed_eop;
extern std::atomic<std::uint64_t> g_shadow_rejected_changed_eop;

void ResetShadowForTest();

} // namespace BbGnmConsts::Detail
