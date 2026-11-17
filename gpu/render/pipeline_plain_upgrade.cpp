// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_plain_upgrade.h"

#include <atomic>

#include "render/pipeline_cache.h"

namespace Vulkan {

u64 ReadyPublishGeneration(const Program* vertex, const Program* fragment) {
    const u64 vs = vertex != nullptr
        ? vertex->ready_publish_gen.load(std::memory_order_relaxed) : 0;
    const u64 ps = fragment != nullptr
        ? fragment->ready_publish_gen.load(std::memory_order_relaxed) : 0;
    return (vs << 32) | ps;
}

bool PlainUpgradeDue(u64& seen, u64 current) {
    if (seen == current) {
        return false;
    }
    seen = current;
    return true;
}

void PipelineCache::NoteReadyStagePublished(u64 pgm_hash, u32 sw_stage) {
    // The publication runs on the draw thread that owns program_cache (a Ready module compiled
    // by a draw-preparation worker is never published: ReadyModule skips the publish for it).
    const auto found = program_cache.find(pgm_hash);
    if (found == program_cache.end()) {
        return;
    }
    Program& program = *found->second;
    if (u32(program.info.sw_stage) != sw_stage) {
        return;
    }
    program.ready_publish_gen.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Vulkan
