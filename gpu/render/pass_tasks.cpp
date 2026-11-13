// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pass_tasks.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "cp/cp_packets.h"
#include "cp/cp_tasks.h"
#include "render/pass_pool_caches_lock.h"
#include "render/rasterizer.h"
#include "shim/bb_env.h"

namespace Vulkan::PassTasks {

thread_local std::vector<Signal>* tls_signals = nullptr;

bool Enabled() {
    static const bool enabled = !bb_env_off("BB_POOL_PASS_TASKS");
    return enabled;
}

bool RunsInPass(Rasterizer& rasterizer, Task task, const u8* body) {
    if (!Enabled()) {
        return false;
    }
    namespace Tasks = BbCp::Tasks;
    if (task == &Tasks::EventWriteEopTask) {
        return rasterizer.LabelsMayRunInPass();
    }
    if (task == &Tasks::EventWriteEosTask) {
        // GDS stores and the rest are CPU work after the host copies: the sequencer's.
        BbCp::EventWriteEos eos;
        std::memcpy(&eos, body, sizeof(eos));
        return eos.Command() == BbCp::EventWriteEos::SignalFence && rasterizer.LabelsMayRunInPass();
    }
    if (task == &Tasks::WriteDataTask) {
        const auto* packet = reinterpret_cast<const u32*>(body);
        const u32 body_words = BbCp::Header{packet[0]}.BodyWords();
        return rasterizer.WriteDataGoesOnGpu(BbCp::WriteData::Address(packet + 1),
                                             BbCp::WriteData::Bytes(body_words));
    }
    if (task == &Tasks::DmaDataTask) {
        // A GPU fill or copy. A CPU store first waits for the host copies reading its range,
        // which the sequencer's stream may still hold unhanded: never on a worker.
        BbCp::DmaData dma;
        std::memcpy(&dma, body, sizeof(dma));
        return !dma.DstIsMemory() || !rasterizer.DmaMayWriteOnCpu(dma.DstAddress(), dma.Bytes());
    }
    return false;
}

namespace {
struct Counts {
    std::array<const void*, 8> kinds{};
    std::array<std::array<u64, std::size_t(Outcome::Count)>, 8> by{};
    u64 submissions = 0;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
const char* KindName(const void* task) {
    namespace Tasks = BbCp::Tasks;
    if (task == reinterpret_cast<const void*>(&Tasks::EventWriteEopTask)) return "EOP";
    if (task == reinterpret_cast<const void*>(&Tasks::EventWriteEosTask)) return "EOS";
    if (task == reinterpret_cast<const void*>(&Tasks::WriteDataTask)) return "WRITE_DATA";
    if (task == reinterpret_cast<const void*>(&Tasks::DmaDataTask)) return "DMA_DATA";
    return nullptr;
}
Counts& Stats() {
    static Counts counts; // the sequencer only
    return counts;
}
} // namespace

void Count(const void* task, Outcome outcome) {
    static const bool stats = bb_env("BB_FRAME_STATS") != nullptr;
    if (!stats || KindName(task) == nullptr) {
        return;
    }
    Counts& counts = Stats();
    for (std::size_t k = 0; k < counts.kinds.size(); ++k) {
        if (counts.kinds[k] == task || counts.kinds[k] == nullptr) {
            counts.kinds[k] = task;
            ++counts.by[k][std::size_t(outcome)];
            break;
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - counts.last < std::chrono::seconds(10)) {
        return;
    }
    std::printf("Pass tasks (10 s): in passes / left: occlusion open, scene, not eligible, no segment:");
    for (std::size_t k = 0; k < counts.kinds.size() && counts.kinds[k] != nullptr; ++k) {
        const auto& b = counts.by[k];
        std::printf(" %s %llu / %llu %llu %llu %llu;", KindName(counts.kinds[k]),
                    (unsigned long long)b[0], (unsigned long long)b[1], (unsigned long long)b[2],
                    (unsigned long long)b[3], (unsigned long long)b[4]);
    }
    std::printf(" submissions without a wait %llu, of them leaving mirror moves for later %llu\n",
                (unsigned long long)counts.submissions,
                (unsigned long long)PassPoolCaches::TakeMovesDeferred());
    counts.by = {};
    counts.submissions = 0;
    counts.last = now;
}

} // namespace Vulkan::PassTasks

namespace Vulkan::PassTasks {
void CountSubmission() {
    ++Stats().submissions;
}
} // namespace Vulkan::PassTasks
