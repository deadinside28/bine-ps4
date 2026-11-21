// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/submit_waits.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <mutex>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "shim/bb_env.h"

namespace Vulkan::SubmitWaits {
namespace {

// SubmitInfo::MaxSemaphores: the most waits (or signals) one submission carries.
constexpr u32 MaxSemaphores = 4;
constexpr u32 RingSize = 256;
constexpr u32 TimelineSlots = 32;
constexpr u32 PrintedErrors = 16;
constexpr u32 PrintedReports = 12;
constexpr u32 PrintedSubmissions = 16;

struct Entry {
    u64 seq = 0;
    u64 tick = 0;
    u32 tid = 0;
    const char* kind = "?";
    const char* where = "?";
    u32 num_waits = 0;
    u32 num_signals = 0;
    vk::Semaphore waits[MaxSemaphores]{};
    u64 wait_values[MaxSemaphores]{};
    vk::Semaphore signals[MaxSemaphores]{};
    u64 signal_values[MaxSemaphores]{};
};

struct Timeline {
    vk::Semaphore semaphore{};
    const char* name = "?";
    u64 max_signal = 0; ///< the largest signal value recorded so far
    u64 max_wait = 0;   ///< the largest value a submission waited for
};

struct State {
    std::mutex mutex;
    std::array<Entry, RingSize> ring{};
    std::array<Timeline, TimelineSlots> timelines{};
    u32 timeline_count = 0;
    u64 next_seq = 1;
    u32 recorded = 0;
    u32 timeline_order = 0;
    u32 wait_before_signal = 0;
    u32 same_submit = 0;
    u32 bind_wait = 0;
    u32 reports = 0;
};

State& Get() {
    static State state;
    return state;
}

u64 HandleValue(vk::Semaphore semaphore) {
    return u64(static_cast<VkSemaphore>(semaphore));
}

std::string ThreadName(u32 tid) {
#ifdef _WIN32
    return std::to_string(tid);
#else
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%u/comm", tid);
    std::string name;
    if (FILE* file = std::fopen(path, "r")) {
        char buffer[32]{};
        if (std::fgets(buffer, sizeof(buffer), file)) {
            name = buffer;
            if (!name.empty() && name.back() == '\n') {
                name.pop_back();
            }
        }
        std::fclose(file);
    }
    if (name.empty()) {
        name = std::to_string(tid);
    }
    return name;
#endif
}

const char* TimelineName(const State& state, vk::Semaphore semaphore) {
    for (u32 i = 0; i < state.timeline_count; ++i) {
        if (state.timelines[i].semaphore == semaphore) {
            return state.timelines[i].name;
        }
    }
    return nullptr;
}

void AppendSemaphore(std::string& out, const State& state, vk::Semaphore semaphore, u64 value) {
    char line[96];
    if (const char* name = TimelineName(state, semaphore)) {
        std::snprintf(line, sizeof(line), "%s=%llu", name, (unsigned long long)value);
    } else {
        std::snprintf(line, sizeof(line), "0x%llx=%llu", (unsigned long long)HandleValue(semaphore),
                      (unsigned long long)value);
    }
    out += line;
}

void AppendEntry(std::string& out, const State& state, const Entry& entry) {
    char line[160];
    std::snprintf(line, sizeof(line), "  #%llu %s tick %llu %s: waits [",
                  (unsigned long long)entry.seq, entry.kind, (unsigned long long)entry.tick,
                  entry.where);
    out += line;
    for (u32 i = 0; i < entry.num_waits; ++i) {
        if (i != 0) {
            out += ", ";
        }
        AppendSemaphore(out, state, entry.waits[i], entry.wait_values[i]);
    }
    out += "] signals [";
    for (u32 i = 0; i < entry.num_signals; ++i) {
        if (i != 0) {
            out += ", ";
        }
        AppendSemaphore(out, state, entry.signals[i], entry.signal_values[i]);
    }
    std::snprintf(line, sizeof(line), "] thread %s\n", ThreadName(entry.tid).c_str());
    out += line;
}

} // namespace

bool Enabled() noexcept {
    static const bool enabled = bb_env_on("BB_SUBMIT_WAITS") != 0;
    return enabled;
}

void RegisterTimeline(vk::Semaphore semaphore, const char* name) noexcept {
    if (!Enabled()) {
        return;
    }
    State& state = Get();
    std::scoped_lock lk{state.mutex};
    if (state.timeline_count >= TimelineSlots || TimelineName(state, semaphore) != nullptr) {
        return;
    }
    Timeline& timeline = state.timelines[state.timeline_count++];
    timeline.semaphore = semaphore;
    timeline.name = name;
}

void Record(const char* kind, const char* where, u64 tick, const vk::Semaphore* waits,
            const u64* wait_values, u32 num_waits, const vk::Semaphore* signals,
            const u64* signal_values, u32 num_signals) noexcept {
    if (!Enabled()) {
        return;
    }
    State& state = Get();
    std::scoped_lock lk{state.mutex};
    // A timeline may only be signalled with a value greater than every pending one
    // (VUID-vkQueueSubmit2-semaphore-03258); a lower or equal value means two producers enqueued
    // their submissions in the other order than they took their ticks.
    for (u32 i = 0; i < num_signals; ++i) {
        Timeline* timeline = nullptr;
        for (u32 t = 0; t < state.timeline_count; ++t) {
            if (state.timelines[t].semaphore == signals[i]) {
                timeline = &state.timelines[t];
                break;
            }
        }
        if (timeline == nullptr) {
            continue;
        }
        if (timeline->max_signal != 0 && signal_values[i] <= timeline->max_signal) {
            if (++state.timeline_order <= PrintedErrors) {
                std::printf("BB_SUBMIT_WAITS TIMELINE ORDER: signal %s=%llu after %llu "
                            "(submission #%llu, %s %s, thread %s)\n",
                            timeline->name, (unsigned long long)signal_values[i],
                            (unsigned long long)timeline->max_signal,
                            (unsigned long long)state.next_seq, kind, where,
                            ThreadName(u32(gettid())).c_str());
                std::fflush(stdout);
            }
        } else if (signal_values[i] > timeline->max_signal) {
            timeline->max_signal = signal_values[i];
        }
    }
    // A wait whose value no submission has signalled yet: the queue would wait for a submission
    // that is behind it (or was never posted). Same-submit waits are counted apart: they can
    // never be satisfied at all.
    for (u32 i = 0; i < num_waits; ++i) {
        bool same = false;
        for (u32 s = 0; s < num_signals; ++s) {
            if (signals[s] == waits[i] && signal_values[s] <= wait_values[i]) {
                same = true;
            }
        }
        if (same) {
            if (++state.same_submit <= PrintedErrors) {
                std::printf("BB_SUBMIT_WAITS WAIT ON OWN SIGNAL: submission #%llu (%s %s, thread %s) "
                            "waits for a value its own submit2 signals\n",
                            (unsigned long long)state.next_seq, kind, where,
                            ThreadName(u32(gettid())).c_str());
                std::fflush(stdout);
            }
            continue;
        }
        for (u32 t = 0; t < state.timeline_count; ++t) {
            Timeline& timeline = state.timelines[t];
            if (timeline.semaphore != waits[i]) {
                continue;
            }
            if (wait_values[i] > timeline.max_wait) {
                timeline.max_wait = wait_values[i];
            }
            if (timeline.max_signal != 0 && wait_values[i] > timeline.max_signal) {
                if (++state.wait_before_signal <= PrintedErrors) {
                    std::printf("BB_SUBMIT_WAITS WAIT BEFORE SIGNAL: submission #%llu (%s %s, thread "
                                "%s) waits for %s=%llu, the last submitted signal is %llu\n",
                                (unsigned long long)state.next_seq, kind, where,
                                ThreadName(u32(gettid())).c_str(), timeline.name,
                                (unsigned long long)wait_values[i],
                                (unsigned long long)timeline.max_signal);
                    std::fflush(stdout);
                }
            }
            break;
        }
    }
    Entry& entry = state.ring[state.next_seq % RingSize];
    entry.seq = state.next_seq++;
    entry.tick = tick;
    entry.tid = u32(gettid());
    entry.kind = kind;
    entry.where = where;
    entry.num_waits = num_waits < MaxSemaphores ? num_waits : MaxSemaphores;
    entry.num_signals = num_signals < MaxSemaphores ? num_signals : MaxSemaphores;
    for (u32 i = 0; i < entry.num_waits; ++i) {
        entry.waits[i] = waits[i];
        entry.wait_values[i] = wait_values[i];
    }
    for (u32 i = 0; i < entry.num_signals; ++i) {
        entry.signals[i] = signals[i];
        entry.signal_values[i] = signal_values[i];
    }
    ++state.recorded;
}

void NoteBindWait(u64 wait_tick, u64 tick) noexcept {
    if (!Enabled() || wait_tick == 0 || tick == 0 || wait_tick < tick) {
        return;
    }
    State& state = Get();
    std::scoped_lock lk{state.mutex};
    if (++state.bind_wait <= PrintedErrors) {
        std::printf("BB_SUBMIT_WAITS BIND WAIT: vkQueueBindSparse waits for tick %llu before the "
                    "submission signalling %llu (thread %s)\n",
                    (unsigned long long)wait_tick, (unsigned long long)tick,
                    ThreadName(u32(gettid())).c_str());
        std::fflush(stdout);
    }
}

std::string Describe() {
    if (!Enabled()) {
        return {};
    }
    State& state = Get();
    std::scoped_lock lk{state.mutex};
    char line[256];
    std::snprintf(line, sizeof(line),
                  "GPU submissions (BB_SUBMIT_WAITS): %u recorded, %u timeline order, %u wait before "
                  "signal, %u on own signal, %u bind wait\n",
                  state.recorded, state.timeline_order, state.wait_before_signal, state.same_submit,
                  state.bind_wait);
    std::string out = line;
    for (u32 i = 0; i < state.timeline_count; ++i) {
        const Timeline& timeline = state.timelines[i];
        std::snprintf(line, sizeof(line), "  %s (0x%llx): last signal %llu, waits up to %llu\n",
                      timeline.name, (unsigned long long)HandleValue(timeline.semaphore),
                      (unsigned long long)timeline.max_signal,
                      (unsigned long long)timeline.max_wait);
        out += line;
    }
    if (state.recorded == 0) {
        return out;
    }
    const u64 newest = state.next_seq - 1;
    const u64 oldest = newest > PrintedSubmissions ? newest - PrintedSubmissions + 1 : 1;
    out += "  last submissions (oldest first):\n";
    for (u64 seq = oldest; seq <= newest; ++seq) {
        const Entry& entry = state.ring[seq % RingSize];
        if (entry.seq == seq) {
            AppendEntry(out, state, entry);
        }
    }
    return out;
}

void Report(const char* why) noexcept {
    if (!Enabled()) {
        return;
    }
    {
        State& state = Get();
        std::scoped_lock lk{state.mutex};
        if (state.reports >= PrintedReports) {
            return;
        }
        ++state.reports;
    }
    const std::string out = Describe();
    std::printf("GPU submissions at %s:\n%s", why, out.c_str());
    std::fflush(stdout);
}

} // namespace Vulkan::SubmitWaits
