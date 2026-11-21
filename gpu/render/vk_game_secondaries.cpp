// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/vk_game_secondaries.h"

#include <atomic>
#include <array>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/assert.h"
#include "render/pipeline_rendering_formats.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "vulkan/command_pool.h"
#include "vulkan/instance.h"

namespace Vulkan::VkGameSecondaries {
namespace {

struct Count {
    std::atomic<u64> passes{0};
    std::atomic<u64> draws{0};
    std::atomic<u64> refused{0};
    std::atomic<u64> aborted{0};

    void Reset() {
        passes.store(0, std::memory_order_relaxed);
        draws.store(0, std::memory_order_relaxed);
        refused.store(0, std::memory_order_relaxed);
        aborted.store(0, std::memory_order_relaxed);
    }
};

Count g_count;
/// Per-reason counts of abandoned captures (Report prints them with the aborts).
std::array<std::atomic<u64>, size_t(AbortReason::Count)> g_aborts{};

const char* ReasonName(AbortReason reason) noexcept {
    switch (reason) {
    case AbortReason::PassBegin: return "pass begin";
    case AbortReason::PassEnd: return "pass end";
    case AbortReason::SegmentCut: return "segment cut";
    case AbortReason::Sync: return "sync";
    case AbortReason::Direct: return "direct";
    case AbortReason::Submission: return "submission";
    case AbortReason::PendingOps: return "pending ops";
    case AbortReason::Ordered: return "ordered task";
    case AbortReason::Transfer: return "transfer";
    case AbortReason::Query: return "occlusion query";
    case AbortReason::NonReady: return "non-ready twin";
    case AbortReason::Count: break;
    }
    return "?";
}

/// One recording thread's secondary buffer, its pool and the inheritance info storage the
/// vkBeginCommandBuffer call points at. Only the owning thread touches it while recording; the
/// scheduler's registry destroys it after the thread stopped.
struct ThreadRecorder {
    const Scheduler* scheduler = nullptr;
    std::thread::id owner{};
    std::unique_ptr<SecondaryCommandPool> pool;
    PipelineRenderingFormats formats{};
    vk::CommandBuffer buffer{};
    vk::CommandBufferInheritanceInfo inheritance{};
    vk::CommandBufferInheritanceRenderingInfo rendering{};
    bool recording = false;
};

std::mutex g_mutex; ///< the registry only; a recorder itself is used by its thread alone
std::vector<std::unique_ptr<ThreadRecorder>> g_recorders;

/// The one pointer a thread keeps: 8 bytes of static TLS (the object is on the heap).
thread_local ThreadRecorder* tls_recorder = nullptr;

ThreadRecorder* RecorderFor(Scheduler& scheduler, const Instance& instance) {
    if (tls_recorder != nullptr && tls_recorder->scheduler == &scheduler) {
        return tls_recorder;
    }
    const std::thread::id self = std::this_thread::get_id();
    std::scoped_lock lock{g_mutex};
    for (auto& recorder : g_recorders) {
        if (recorder->scheduler == &scheduler && recorder->owner == self) {
            tls_recorder = recorder.get();
            return recorder.get();
        }
    }
    auto recorder = std::make_unique<ThreadRecorder>();
    recorder->scheduler = &scheduler;
    recorder->owner = self;
    recorder->pool = std::make_unique<SecondaryCommandPool>(
        instance, scheduler.GetWorkSemaphore());
    tls_recorder = recorder.get();
    g_recorders.push_back(std::move(recorder));
    return tls_recorder;
}

} // namespace

bool Enabled() {
    static const bool enabled = [] {
        const char* value = bb_env("BB_VK_GAME_SECONDARIES");
        return value != nullptr && value[0] == '1' &&
               (value[1] == '\0' || value[1] == ' ');
    }();
    return enabled;
}

void NoteAbort(AbortReason bine_reason) noexcept {
    const size_t index = size_t(bine_reason);
    if (index >= g_aborts.size()) {
        return;
    }
    g_aborts[index].fetch_add(1, std::memory_order_relaxed);
}

void NoteRefused() noexcept {
    g_count.refused.fetch_add(1, std::memory_order_relaxed);
}

Counters Snapshot() {
    return {g_count.passes.load(std::memory_order_relaxed),
            g_count.draws.load(std::memory_order_relaxed),
            g_count.refused.load(std::memory_order_relaxed),
            g_count.aborted.load(std::memory_order_relaxed)};
}

void Report() {
    if (!Enabled()) {
        return;
    }
    const Counters before = Snapshot();
    if (before.passes == 0 && before.refused == 0 && before.aborted == 0) {
        return;
    }
    g_count.Reset();
    std::printf("Vk game secondaries: %llu passes, %llu draws, %llu refused, %llu aborted\n",
                (unsigned long long)before.passes, (unsigned long long)before.draws,
                (unsigned long long)before.refused, (unsigned long long)before.aborted);
    if (before.aborted != 0) {
        std::printf("  Vk game secondaries aborts:");
        for (size_t i = 0; i < g_aborts.size(); ++i) {
            const u64 n = g_aborts[i].exchange(0, std::memory_order_relaxed);
            if (n != 0) {
                std::printf(" %s %llu;", ReasonName(AbortReason(i)), (unsigned long long)n);
            }
        }
        std::printf("\n");
    }
}

bool Active() noexcept {
    return tls_recorder != nullptr && tls_recorder->recording;
}

bool Begin(Scheduler& scheduler, const Instance& instance,
           const PipelineRenderingFormats& formats) {
    if (!Enabled() || Active()) {
        return false;
    }
    ThreadRecorder* const recorder = RecorderFor(scheduler, instance);
    if (recorder == nullptr) {
        g_count.refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const vk::CommandBuffer buffer = recorder->pool->Commit();
    recorder->buffer = buffer;
    recorder->formats = formats;
    // The struct's pointers must name the recorder's own storage, not the caller's stack
    // (PipelineRenderingFormats::operator= rebinds them; said out loud for the AMD chain).
    recorder->formats.sample_counts.pColorAttachmentSamples = recorder->formats.color_samples.data();
    // With mixed passes the primary carries CONTENTS_INLINE|CONTENTS_SECONDARY and this secondary
    // must declare INLINE (VUID-vkCmdExecuteCommands-flags-06026); otherwise both are empty.
    recorder->rendering = recorder->formats.InheritanceRenderingInfo(
        scheduler.MixedPasses() ? vk::RenderingFlags{vk::RenderingFlagBits::eContentsInlineKHR}
                                : vk::RenderingFlags{});
    recorder->inheritance = vk::CommandBufferInheritanceInfo{};
    recorder->inheritance.renderPass = nullptr;
    recorder->inheritance.pNext = &recorder->rendering;
    const vk::CommandBufferBeginInfo begin_info{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit |
                 vk::CommandBufferUsageFlagBits::eRenderPassContinue,
        .pInheritanceInfo = &recorder->inheritance,
    };
    const vk::Result result = buffer.begin(begin_info);
    if (result != vk::Result::eSuccess) {
        recorder->pool->Release(buffer);
        recorder->buffer = vk::CommandBuffer{};
        g_count.refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!scheduler.BeginSecondary(buffer)) {
        // The primary has no open pass (or a prelude is open): drop the recording at once.
        (void)buffer.end();
        recorder->pool->Release(buffer);
        recorder->buffer = vk::CommandBuffer{};
        g_count.refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    recorder->recording = true;
    return true;
}

bool Execute(Scheduler& scheduler, const RenderState& primary_state, u32 draws) {
    ThreadRecorder* const recorder = tls_recorder;
    if (recorder == nullptr || !recorder->recording) {
        return false;
    }
    recorder->recording = false;
    const bool ok = scheduler.EndSecondary(primary_state);
    const vk::CommandBuffer buffer = recorder->buffer;
    recorder->buffer = vk::CommandBuffer{};
    if (!ok) {
        // The recording holds a command a RENDER_PASS_CONTINUE secondary cannot contain: drop
        // it (the buffer was never submitted) and let the caller replay the pass inline.
        // Reset, not end: a secondary with illegal commands can fail to end.
        (void)buffer.reset();
        recorder->pool->Release(buffer);
        g_count.aborted.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const vk::Result result = buffer.end();
    if (result != vk::Result::eSuccess) {
        recorder->pool->Release(buffer);
        g_count.aborted.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // The primary's pass holds only the opening inline draw; executeCommands gets a rendering
    // instance of its own (contents bit + eLoad), and the logical pass goes on after it.
    scheduler.ReopenForSecondaries(buffer);
    g_count.passes.fetch_add(1, std::memory_order_relaxed);
    g_count.draws.fetch_add(draws, std::memory_order_relaxed);
    return true;
}

void Abort(Scheduler& scheduler, const RenderState& primary_state) {
    ThreadRecorder* const recorder = tls_recorder;
    if (recorder == nullptr || !recorder->recording) {
        return;
    }
    recorder->recording = false;
    (void)scheduler.EndSecondary(primary_state);
    const vk::CommandBuffer buffer = recorder->buffer;
    recorder->buffer = vk::CommandBuffer{};
    // Reset: the buffer holds commands a secondary may not end with (the abort's reason).
    (void)buffer.reset();
    recorder->pool->Release(buffer);
    g_count.aborted.fetch_add(1, std::memory_order_relaxed);
}

void ReleaseScheduler(const Scheduler& scheduler) {
    std::scoped_lock lock{g_mutex};
    for (auto it = g_recorders.begin(); it != g_recorders.end();) {
        if ((*it)->scheduler == &scheduler) {
            // The scheduler's threads stopped: a capture still open means a Begin without its
            // Execute/Abort, and the buffer's pool is about to die under it.
            ASSERT_MSG(!(*it)->recording, "a secondary capture outlived its scheduler");
            if (tls_recorder == it->get()) {
                tls_recorder = nullptr;
            }
            it = g_recorders.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace VkGameSecondaries
