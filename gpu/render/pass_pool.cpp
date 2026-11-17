// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pass_pool.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <xxhash.h>

#include "gcn/regs.h"
#include "shim/bb_env.h"

namespace Vulkan::PassPool {

namespace {

// Stage B only: no atomics.
struct Counters {
    u64 passes = 0;        ///< register-cut passes (a new signature, or the first draw after a task)
    u64 draws = 0;
    u64 dispatch_runs = 0; ///< runs of dispatches between draws
    u64 tasks = 0;
    u64 boundary_tasks = 0;
    u64 segments = 0;        ///< passes cut by targets and by boundary tasks only
    bool segment_open = false;
    u64 vulkan_passes = 0;
    u64 last_signature = 0;
    bool open = false;      ///< a draw pass is open (the next draw with the same signature joins it)
    bool in_dispatch = false;
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
} counters;

void Report() {
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - counters.window).count();
    if (seconds < 10.0) {
        return;
    }
    std::printf("Pass pool: %.0f passes/s (%.2f draws a pass), %.0f dispatch runs/s, %.0f tasks/s; "
                "%.0f Vulkan passes/s (%.2f a register pass); %.0f segments/s (%.2f draws a segment, %.0f boundary tasks/s)\n",
                double(counters.passes) / seconds,
                counters.passes ? double(counters.draws) / double(counters.passes) : 0.0,
                double(counters.dispatch_runs) / seconds, double(counters.tasks) / seconds,
                double(counters.vulkan_passes) / seconds,
                counters.passes ? double(counters.vulkan_passes) / double(counters.passes) : 0.0,
                double(counters.segments) / seconds,
                counters.segments ? double(counters.draws) / double(counters.segments) : 0.0,
                double(counters.boundary_tasks) / seconds);
    const u64 signature = counters.last_signature;
    const bool open = counters.open;
    const bool segment_open = counters.segment_open;
    counters = Counters{};
    counters.last_signature = signature;
    counters.open = open;
    counters.segment_open = segment_open;
}

} // namespace

bool StreamEnabled() {
    static const bool on = [] {
        const char* value = bb_env("BB_PASS_POOL");
        return value != nullptr && std::strcmp(value, "stream") == 0;
    }();
    return on;
}

bool WorkerEnabled() {
    static const bool on = [] {
        const char* value = bb_env("BB_PASS_POOL");
        // =record is the light recorder's name for the same worker (BB_PASS_LIGHT switches what
        // it records with); the pool's routing is the worker's.
        return value != nullptr &&
               (std::strcmp(value, "worker") == 0 || std::strcmp(value, "record") == 0);
    }();
    return on;
}

bool CensusEnabled() {
    static const bool on = [] {
        const char* value = bb_env("BB_PASS_POOL");
        return value != nullptr && std::strcmp(value, "census") == 0;
    }() || StreamEnabled() || WorkerEnabled();
    return on;
}

namespace {
u64 stream_signature = 0;
bool stream_open = false;
} // namespace

bool StartsPass(u64 signature) {
    const bool starts = !stream_open || signature != stream_signature;
    stream_signature = signature;
    stream_open = true;
    return starts;
}

void EndPass() {
    stream_open = false;
}

u64 TargetSignature(const Gcn::Regs& regs) {
    constexpr size_t Capacity = sizeof(u32) + sizeof(regs.depth_buffer) +
                                Gcn::NUM_COLOR_BUFFERS * sizeof(regs.color_buffers[0]);
    u8 bytes[Capacity];
    size_t size = 0;
    const auto put = [&](const void* data, size_t length) {
        std::memcpy(bytes + size, data, length);
        size += length;
    };
    put(&regs.color_target_mask.raw, sizeof(u32));
    for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        if (regs.color_target_mask.GetMask(cb) != 0) {
            put(&regs.color_buffers[cb], sizeof(regs.color_buffers[cb]));
        }
    }
    put(&regs.depth_buffer, sizeof(regs.depth_buffer));
    return XXH3_64bits(bytes, size);
}

void NoteDraw(u64 signature) {
    if (!counters.open || signature != counters.last_signature) {
        ++counters.passes;
    }
    if (!counters.segment_open || signature != counters.last_signature) {
        ++counters.segments;
        counters.segment_open = true;
    }
    counters.last_signature = signature;
    counters.open = true;
    counters.in_dispatch = false;
    ++counters.draws;
    Report();
}

void NoteDispatch() {
    if (!counters.in_dispatch) {
        ++counters.dispatch_runs;
        counters.in_dispatch = true;
    }
    // A dispatch between draws of the same targets does not end their pass: the pool records
    // it inside the pass, as stage B does now.
}

void NoteTask(bool boundary) {
    ++counters.tasks;
    counters.open = false;
    if (boundary) {
        ++counters.boundary_tasks;
        counters.segment_open = false;
    }
    counters.in_dispatch = false;
}

void NoteVulkanPass() {
    ++counters.vulkan_passes;
}

// The recording keeps the eleven CB_COLORn registers BASE..FMASK_SLICE and the eight DB_Z_INFO..
// DB_DEPTH_SLICE words; the target structs must hold them in register order, with nothing between.
static_assert(offsetof(Gcn::ColorBuffer, clear_word0) == 11 * sizeof(u32),
              "the recorded colour-buffer prefix is not the first 11 register words");
static_assert(sizeof(Gcn::ColorBuffer) == 15 * sizeof(u32), "CB_COLORn is 15 registers");
static_assert(sizeof(Gcn::DepthBuffer) == 8 * sizeof(u32), "DB_Z_INFO..DB_DEPTH_SLICE is 8 words");

u64 TargetSignatureRecorded(u32 mask, const u32* color, u32 color_stride, const u32* depth) {
    constexpr u32 ColorWords = 11;
    constexpr u32 DepthWords = 8;
    u8 bytes[sizeof(u32) + Gcn::NUM_COLOR_BUFFERS * ColorWords * sizeof(u32) +
             DepthWords * sizeof(u32)];
    size_t size = 0;
    std::memcpy(bytes, &mask, sizeof(mask));
    size += sizeof(mask);
    for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        if (((mask >> (cb * 4)) & 0xFu) == 0) {
            continue;
        }
        std::memcpy(bytes + size, color + size_t(cb) * color_stride, ColorWords * sizeof(u32));
        size += ColorWords * sizeof(u32);
    }
    std::memcpy(bytes + size, depth, DepthWords * sizeof(u32));
    size += DepthWords * sizeof(u32);
    return XXH3_64bits(bytes, size);
}

u64 TargetSignatureRecorded(const Gcn::Regs& regs) {
    return TargetSignatureRecorded(regs.color_target_mask.raw,
                                   reinterpret_cast<const u32*>(regs.color_buffers),
                                   sizeof(regs.color_buffers[0]) / sizeof(u32),
                                   reinterpret_cast<const u32*>(&regs.depth_buffer));
}

} // namespace Vulkan::PassPool
