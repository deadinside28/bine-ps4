// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_SUBM_CONSTS=shadow (render/subm_consts_shadow.h).
#include "render/subm_consts_shadow.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "core/memory.h"
#include "shim/bb_env.h"

namespace Vulkan::SubmConsts {

namespace {

constexpr std::size_t MaxLive = 4096;

struct Sample {
    VAddr address = 0;
    bool changed_at_bind = false;
    std::vector<u8> bytes;
};

/// A tick's samples: checked once more when the GPU has finished the tick.
struct Batch {
    std::mutex mutex;
    std::vector<Sample> samples;
};

struct Counters {
    std::atomic<u64> sampled{0}, checked{0}, changed_bind{0}, changed_eop{0}, changed_eop_only{0};
    std::atomic<u64> eop_checked{0}, lost{0}, constram_waits{0};
};

Counters total, shown;
std::mutex live_mutex;
std::map<u64, std::unique_ptr<Sample>> live; // id -> sample, oldest first
u64 next_id = 1;
std::shared_ptr<Batch> current_batch; // stage B only
u64 current_tick = ~0ull;
std::atomic<std::chrono::steady_clock::rep> last_report{0};

u64 Load(const std::atomic<u64>& v) {
    return v.load(std::memory_order_relaxed);
}

void MaybeReport() {
    using clock = std::chrono::steady_clock;
    const auto now = clock::now().time_since_epoch().count();
    auto last = last_report.load(std::memory_order_relaxed);
    if (last == 0) {
        last_report.compare_exchange_strong(last, now);
        return;
    }
    if (now - last < std::chrono::duration_cast<clock::duration>(std::chrono::seconds(5)).count() ||
        !last_report.compare_exchange_strong(last, now)) {
        return;
    }
    const auto delta = [](const std::atomic<u64>& value, std::atomic<u64>& was) {
        const u64 now_value = value.load(std::memory_order_relaxed);
        return now_value - was.exchange(now_value, std::memory_order_relaxed);
    };
    const u64 checked = delta(total.checked, shown.checked);
    const u64 bind = delta(total.changed_bind, shown.changed_bind);
    const u64 eop = delta(total.changed_eop, shown.changed_eop);
    const u64 eop_only = delta(total.changed_eop_only, shown.changed_eop_only);
    const u64 eop_checked = delta(total.eop_checked, shown.eop_checked);
    const u64 lost = delta(total.lost, shown.lost);
    const u64 waits = delta(total.constram_waits, shown.constram_waits);
    std::printf("SubmConsts shadow (5 s): checked %llu, changed_before_bind %llu, "
                "changed_before_eop %llu, constram_waits %llu (eop_checked %llu, changed after "
                "bind only %llu, lost samples %llu; total checked %llu, bind %llu, eop %llu)\n",
                (unsigned long long)checked, (unsigned long long)bind, (unsigned long long)eop,
                (unsigned long long)waits, (unsigned long long)eop_checked,
                (unsigned long long)eop_only, (unsigned long long)lost,
                (unsigned long long)Load(total.checked), (unsigned long long)Load(total.changed_bind),
                (unsigned long long)Load(total.changed_eop));
    std::fflush(stdout);
}

} // namespace

Mode GetMode() {
    static const Mode mode = [] {
        const char* env = bb_env("BB_SUBM_CONSTS");
        if (env == nullptr) {
            return Mode::Off;
        }
        if (std::strcmp(env, "shadow") == 0) {
            return Mode::Shadow;
        }
        return std::strcmp(env, "1") == 0 ? Mode::On : Mode::Off;
    }();
    return mode;
}

u64 Capture(Core::MemoryManager& memory, VAddr address, u32 size, const u8** bytes) {
    static const u32 every = [] {
        const char* env = bb_env("BB_SUBM_CONSTS_SAMPLE");
        const int n = env ? std::atoi(env) : 4;
        return u32(n < 1 ? 1 : n);
    }();
    thread_local u32 counter = 0;
    if (counter++ % every != 0 || size == 0) {
        return 0;
    }
    auto sample = std::make_unique<Sample>();
    sample->address = address;
    sample->bytes.resize(size);
    memory.CopySparseMemory(address, sample->bytes.data(), size);
    *bytes = sample->bytes.data();
    std::scoped_lock lock{live_mutex};
    while (live.size() >= MaxLive) {
        live.erase(live.begin()); // bound by stage B long ago, or never
    }
    const u64 id = next_id++;
    live.emplace_hint(live.end(), id, std::move(sample));
    total.sampled.fetch_add(1, std::memory_order_relaxed);
    return id;
}

void Discard(u64 id) {
    std::scoped_lock lock{live_mutex};
    live.erase(id);
}

void OnBind(Core::MemoryManager& memory, u64 id, u64 tick,
            const std::function<void(std::function<void()>)>& signal_after_gpu) {
    Sample sample;
    {
        std::scoped_lock lock{live_mutex};
        const auto it = live.find(id);
        if (it == live.end()) {
            total.lost.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        sample = std::move(*it->second);
        live.erase(it);
    }
    thread_local std::vector<u8> now;
    now.resize(sample.bytes.size());
    memory.CopySparseMemory(sample.address, now.data(), now.size());
    total.checked.fetch_add(1, std::memory_order_relaxed);
    if (std::memcmp(now.data(), sample.bytes.data(), now.size()) != 0) {
        total.changed_bind.fetch_add(1, std::memory_order_relaxed);
        sample.changed_at_bind = true;
    }
    bool new_batch = false;
    if (!current_batch || current_tick != tick) {
        current_batch = std::make_shared<Batch>();
        current_tick = tick;
        new_batch = true;
    }
    // Push before queueing the check: from then on the callback must see this sample.
    {
        std::scoped_lock lock{current_batch->mutex};
        current_batch->samples.push_back(std::move(sample));
    }
    if (new_batch) {
        // At the end of the tick, before any label the guest waits for (same tick, queued after).
        signal_after_gpu([batch = current_batch, &memory] {
            std::scoped_lock lock{batch->mutex};
            std::vector<u8> eop;
            for (const Sample& s : batch->samples) {
                eop.resize(s.bytes.size());
                memory.CopySparseMemory(s.address, eop.data(), eop.size());
                total.eop_checked.fetch_add(1, std::memory_order_relaxed);
                if (std::memcmp(eop.data(), s.bytes.data(), eop.size()) != 0) {
                    total.changed_eop.fetch_add(1, std::memory_order_relaxed);
                    if (!s.changed_at_bind) {
                        total.changed_eop_only.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            batch->samples.clear();
            MaybeReport();
        });
    }
    MaybeReport();
}

void NoteConstRamWait() {
    total.constram_waits.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Vulkan::SubmConsts
