// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_replace.h"

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <utility>

#include "buffers/buffer.h"
#include "games/game_profile.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "vulkan/instance.h"

namespace Vulkan::ShaderReplace {
namespace {

/// The verify counters' layout (inf_particle_sort.comp's SortGuard).
struct SortGuardWords {
    u32 hits, first, last, overflow;
    u32 checked, in_viol, in_groups, out_viol, worst_width, count_seen;
    u32 multi, wide_multi, steps_max, first_seen, last_seen;
};
constexpr u64 GuardBytes = 256;

/// Created once, on whichever thread first asks (pipelines are also built on the compiler's
/// workers); the address is published with the pointer.
std::once_flag guard_once;
std::atomic<VideoCore::Buffer*> guard_buffer{nullptr};
/// The program whose pipeline got the replacement module (plain or verify), so the bind path
/// knows the pages of its buffers must stay flat (the replacement reads them as arrays) and the
/// verify push words must be filled.
std::atomic<u64> replaced_hash{0};
std::atomic<u64> verify_hash{0};
u32 last_printed[5] = {};

bool EntryOn(const Game::ReplacementShader& entry) {
    return entry.env && bb_env_on(entry.env);
}

} // namespace

const Game::ReplacementShader* Find(u64 pgm_hash) {
    const Game::Profile* profile = Game::Active();
    if (!profile) {
        return nullptr;
    }
    for (const auto& entry : profile->replacement_shaders) {
        if (entry.pgm_hash == pgm_hash && EntryOn(entry)) {
            return &entry;
        }
    }
    return nullptr;
}

bool VerifyVariant(const Game::ReplacementShader& entry) {
    return entry.verify_env && entry.verify_spirv && bb_env_on(entry.verify_env);
}

vk::UniqueShaderModule CreateModule(vk::Device device, const Game::ReplacementShader& entry,
                                    bool verify) {
    const u32* code = verify ? entry.verify_spirv : entry.spirv;
    const size_t words = verify ? entry.verify_words : entry.spirv_words;
    const vk::ShaderModuleCreateInfo info{
        .codeSize = words * sizeof(u32),
        .pCode = code,
    };
    auto [result, module] = device.createShaderModuleUnique(info);
    if (result != vk::Result::eSuccess) {
        std::printf("Replacement shader %s: createShaderModule failed: %s\n", entry.name,
                    vk::to_string(result).c_str());
        return {};
    }
    return std::move(module);
}

vk::DeviceAddress GuardAddress(const Instance& instance) {
    std::call_once(guard_once, [&instance] {
        auto* buffer = new VideoCore::Buffer(instance, 0, GuardBytes, VideoCore::MemoryType::HostCached,
                                             "replacement shader verify counters");
        if (!buffer->Valid() || buffer->mapped_data.empty()) {
            delete buffer;
            std::printf("Replacement shader verify: no host-visible counter buffer; verify off\n");
            return;
        }
        std::memset(buffer->mapped_data.data(), 0, GuardBytes);
        buffer->Flush(0, GuardBytes);
        guard_buffer.store(buffer, std::memory_order_release);
    });
    VideoCore::Buffer* buffer = guard_buffer.load(std::memory_order_acquire);
    return buffer ? buffer->BufferDeviceAddress() : 0;
}

void NoteVerifyPipeline(u64 pgm_hash) {
    verify_hash.store(pgm_hash, std::memory_order_release);
}

bool VerifyFor(u64 pgm_hash) {
    return pgm_hash != 0 && verify_hash.load(std::memory_order_acquire) == pgm_hash;
}

void NoteReplaced(u64 pgm_hash) {
    replaced_hash.store(pgm_hash, std::memory_order_release);
}

bool Replaced(u64 pgm_hash) {
    return pgm_hash != 0 && replaced_hash.load(std::memory_order_acquire) == pgm_hash;
}

void ReportGuards() {
    VideoCore::Buffer* buffer = guard_buffer.load(std::memory_order_acquire);
    if (!buffer || !buffer->Valid() || buffer->mapped_data.empty()) {
        return;
    }
    // The device writes it; the host sees what the last submission left (diagnostics only: the
    // print runs at recording time, so the numbers may lag a frame).
    buffer->Invalidate(0, GuardBytes);
    auto* words = reinterpret_cast<SortGuardWords*>(buffer->mapped_data.data());
    const u32 checked = words->checked;
    if (checked == last_printed[0] && words->hits == last_printed[1] &&
        words->in_viol == last_printed[2] && words->out_viol == last_printed[3] &&
        words->multi == last_printed[4]) {
        return;
    }
    last_printed[0] = checked;
    last_printed[1] = words->hits;
    last_printed[2] = words->in_viol;
    last_printed[3] = words->out_viol;
    last_printed[4] = words->multi;
    std::printf("Particle sort verify: %u dispatches, %u bad input lanes in %u groups, %u bad "
                "output lanes, guard %u (first %u last %u, overflow %u), worst input width %u, "
                "count %u; %u multi-step (first %u last %u, above 64: %u), max %u steps\n",
                checked, words->in_viol, words->in_groups, words->out_viol, words->hits,
                words->first, words->last, words->overflow, words->worst_width, words->count_seen,
                words->multi, words->first_seen, words->last_seen, words->wide_multi,
                words->steps_max);
}

void ReportIfDue(u64 pgm_hash) {
    if (!VerifyFor(pgm_hash)) {
        return;
    }
    const u32 second = BbStats::coarse_second.load(std::memory_order_relaxed);
    static u32 printed = 0;
    if (second != printed) {
        printed = second;
        ReportGuards();
    }
}

} // namespace Vulkan::ShaderReplace
