// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/vk_submit_sync.h"

#include <array>
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>

#ifndef _WIN32
#include <execinfo.h>
#include <pthread.h>
#include <unistd.h>
#endif

#include "shim/bb_env.h"

namespace Vulkan {
namespace {

constexpr u32 RingSize = 256;
constexpr u32 MaxSemaphores = 4;
constexpr u32 MaxStack = 8;
constexpr u32 MaxTimeline = 32;
constexpr u32 MaxQueues = 8;
constexpr u32 MaxPendingReports = 16;
constexpr u32 MaxInversionReports = 16;

struct Wait {
    VkSemaphore semaphore;
    u64 value;
    u8 timeline;
    u8 pending; ///< no signal for this value was submitted when the wait was recorded
};

struct Signal {
    VkSemaphore semaphore;
    u64 value;
};

struct Entry {
    u64 seq;
    VkQueue queue;
    SubmitKind kind;
    u8 num_waits;
    u8 num_signals;
    char thread[16];
    Wait waits[MaxSemaphores];
    Signal signals[MaxSemaphores];
    u64 stack[MaxStack];
    u8 stack_depth;
};

std::array<Entry, RingSize> g_ring; ///< guarded by g_lock
VkSemaphore g_timeline[MaxTimeline] = {}; ///< guarded by g_lock
/// Timeline semaphores signalled by vkQueueBindSparse (arena binds): their waits are satisfied
/// by a queue call outside the submit2 ring, so the ring's checks would call them pending.
VkSemaphore g_bind_signals[MaxTimeline] = {}; ///< guarded by g_lock
u32 g_num_bind_signals = 0; ///< guarded by g_lock
u64 g_max_signal[MaxTimeline] = {}; ///< guarded by g_lock
u64 g_max_wait[MaxTimeline] = {}; ///< guarded by g_lock
u32 g_num_timeline = 0;
u64 g_next_seq = 1; ///< guarded by g_lock
std::atomic<VkDevice> g_device{nullptr};
std::atomic_flag g_lock = ATOMIC_FLAG_INIT;
u32 g_pending_reports = 0; ///< guarded by g_lock
u32 g_inversion_reports = 0; ///< guarded by g_lock
u32 g_timeline_order = 0; ///< guarded by g_lock
u32 g_own_signal = 0; ///< guarded by g_lock
u32 g_bind_wait = 0; ///< guarded by g_lock
constexpr u32 MaxErrorReports = 16;
VkSemaphore g_reported_sem[MaxPendingReports] = {}; ///< guarded by g_lock
VkQueue g_reported_queue[MaxPendingReports] = {}; ///< guarded by g_lock
u32 g_num_reported = 0; ///< guarded by g_lock

void Lock() noexcept {
    while (g_lock.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
}

void Unlock() noexcept {
    g_lock.clear(std::memory_order_release);
}

template <typename Handle>
u64 HandleBits(Handle handle) noexcept {
    static_assert(sizeof(Handle) == sizeof(u64));
    u64 bits = 0;
    std::memcpy(&bits, &handle, sizeof(bits));
    return bits;
}

const char* KindName(SubmitKind kind) noexcept {
    switch (kind) {
    case SubmitKind::Game: return "game";
    case SubmitKind::Present: return "present";
    case SubmitKind::Readback: return "readback";
    case SubmitKind::FrameGen: return "framegen";
    }
    return "?";
}

void CurrentThreadName(char (&out)[16]) noexcept {
    std::fill_n(out, sizeof(out), '\0');
#ifndef _WIN32
    if (pthread_getname_np(pthread_self(), out, sizeof(out)) != 0) {
        std::snprintf(out, sizeof(out), "tid %ld", static_cast<long>(::gettid()));
    }
#else
    const auto tid_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
    std::snprintf(out, sizeof(out), "tid %llx", static_cast<unsigned long long>(tid_hash));
#endif
}

int TimelineIndex(VkSemaphore semaphore) noexcept {
    for (u32 i = 0; i < g_num_timeline; ++i) {
        if (g_timeline[i] == semaphore) {
            return int(i);
        }
    }
    return -1;
}

bool IsTimeline(VkSemaphore semaphore) noexcept {
    return TimelineIndex(semaphore) >= 0;
}

bool IsBindSignal(VkSemaphore semaphore) noexcept {
    for (u32 i = 0; i < g_num_bind_signals; ++i) {
        if (g_bind_signals[i] == semaphore) {
            return true;
        }
    }
    return false;
}

bool CounterValue(vk::Device device, VkSemaphore semaphore, u64& value) {
    if (!device || !semaphore) {
        return false;
    }
    u64 counter = 0;
    const vk::Result rc = device.getSemaphoreCounterValue(semaphore, &counter);
    if (rc != vk::Result::eSuccess) {
        return false;
    }
    value = counter;
    return true;
}

u8 CaptureStack(u64* out_frames) noexcept {
#ifndef _WIN32
    void* addrs[MaxStack]{};
    const int n = ::backtrace(addrs, MaxStack);
    if (n <= 0) {
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        out_frames[i] = reinterpret_cast<u64>(addrs[i]);
    }
    return static_cast<u8>(n);
#else
    (void)out_frames;
    return 0;
#endif
}

void PrintStack(const u64* frames, u8 depth) {
#ifndef _WIN32
    if (depth == 0) {
        return;
    }
    void* addrs[MaxStack]{};
    for (u8 i = 0; i < depth; ++i) {
        addrs[i] = reinterpret_cast<void*>(frames[i]);
    }
    char** names = ::backtrace_symbols(addrs, depth);
    if (!names) {
        return;
    }
    for (u8 i = 0; i < depth; ++i) {
        std::printf("        %s\n", names[i] ? names[i] : "?");
    }
    std::free(names);
#else
    (void)frames;
    (void)depth;
#endif
}

/// A recorded signal of `semaphore` reaching `value`. A signal submitted before the wait (queue
/// order fine) wins over one submitted after it (the wait blocks the signal behind it).
struct SignalMatch {
    bool found = false;
    u64 seq = 0;
    VkQueue queue = nullptr;
    SubmitKind kind = SubmitKind::Game;
    char thread[16] = {};
};

SignalMatch FindSignal(u64 before_seq, VkSemaphore semaphore, u64 value) noexcept {
    SignalMatch before{};
    SignalMatch after{};
    for (const Entry& entry : g_ring) {
        if (entry.seq == 0 || entry.seq == before_seq) {
            continue; // a submission's own signal cannot satisfy its wait
        }
        for (u32 i = 0; i < entry.num_signals; ++i) {
            const Signal& signal = entry.signals[i];
            if (signal.semaphore != semaphore || signal.value < value) {
                continue;
            }
            SignalMatch& match = entry.seq < before_seq ? before : after;
            if (!match.found || entry.seq > match.seq) {
                match.found = true;
                match.seq = entry.seq;
                match.queue = entry.queue;
                match.kind = entry.kind;
                std::memcpy(match.thread, entry.thread, sizeof(match.thread));
            }
            break;
        }
    }
    return before.found ? before : after;
}

/// Prints a pending timeline wait with its source stack; once per (semaphore, queue).
void ReportPendingWait(const Wait& wait, VkQueue queue, SubmitKind kind, const char* thread,
                       const u64* stack, u8 depth) {
    if (g_pending_reports >= MaxPendingReports) {
        return;
    }
    for (u32 i = 0; i < g_num_reported; ++i) {
        if (g_reported_sem[i] == wait.semaphore && g_reported_queue[i] == queue) {
            return;
        }
    }
    if (g_num_reported < MaxPendingReports) {
        g_reported_sem[g_num_reported] = wait.semaphore;
        g_reported_queue[g_num_reported] = queue;
        ++g_num_reported;
    }
    ++g_pending_reports;
    std::printf("Submit sync: a wait on timeline 0x%llx value %llu has no submitted signal yet "
                "(queue 0x%llx, kind %s, thread %s)\n",
                (unsigned long long)HandleBits(wait.semaphore), (unsigned long long)wait.value,
                (unsigned long long)HandleBits(queue), KindName(kind), thread);
    PrintStack(stack, depth);
    std::fflush(stdout);
}

} // Anonymous namespace

bool SubmitSync::Enabled() {
    static const bool enabled = bb_env_on("BB_SUBMIT_SYNC_LOG") || bb_env_on("BB_SUBMIT_SYNC_CHECK");
    return enabled;
}

bool SubmitSync::CheckEnabled() {
    static const bool enabled = bb_env_on("BB_SUBMIT_SYNC_CHECK");
    return enabled;
}

void SubmitSync::NoteTimeline(vk::Semaphore semaphore) {
    if (!Enabled() || !semaphore) {
        return;
    }
    Lock();
    for (u32 i = 0; i < g_num_timeline; ++i) {
        if (g_timeline[i] == semaphore) {
            Unlock();
            return;
        }
    }
    if (g_num_timeline < MaxTimeline) {
        g_timeline[g_num_timeline++] = semaphore;
    }
    Unlock();
}

void SubmitSync::NoteBindSignal(vk::Semaphore semaphore) {
    if (!Enabled() || !semaphore) {
        return;
    }
    Lock();
    if (!IsBindSignal(semaphore) && g_num_bind_signals < MaxTimeline) {
        g_bind_signals[g_num_bind_signals++] = semaphore;
    }
    Unlock();
}

void SubmitSync::Record(vk::Device device, vk::Queue queue, SubmitKind kind,
                        std::span<const vk::SemaphoreSubmitInfo> waits,
                        std::span<const vk::SemaphoreSubmitInfo> signals) {
    if (!Enabled()) {
        return;
    }
    g_device.store(device, std::memory_order_relaxed);
    const bool check = CheckEnabled();
    u64 stack[MaxStack] = {};
    u8 stack_depth = 0;
    if (check && !waits.empty()) {
        stack_depth = CaptureStack(stack); // outside the lock: it allocates (the first call)
    }
    Lock();
    const u64 seq = g_next_seq++;
    Entry& entry = g_ring[seq % RingSize];
    entry = Entry{};
    entry.seq = seq;
    entry.queue = queue;
    entry.kind = kind;
    entry.num_waits = u8(std::min<size_t>(waits.size(), MaxSemaphores));
    entry.num_signals = u8(std::min<size_t>(signals.size(), MaxSemaphores));
    CurrentThreadName(entry.thread);
    std::memcpy(entry.stack, stack, sizeof(stack));
    entry.stack_depth = stack_depth;
    for (u32 i = 0; i < entry.num_waits; ++i) {
        Wait& wait = entry.waits[i];
        wait.semaphore = waits[i].semaphore;
        wait.value = waits[i].value;
        wait.timeline = IsTimeline(wait.semaphore) ? 1 : 0;
        wait.pending = 0;
    }
    for (u32 i = 0; i < entry.num_signals; ++i) {
        entry.signals[i].semaphore = signals[i].semaphore;
        entry.signals[i].value = signals[i].value;
    }
    bool reported_pending = false;
    if (check) {
        // The signals submitted before this call: a wait may be satisfied by one of them even if
        // it fell out of the ring. This submission's own signals are not evidence (they may be
        // behind the wait), so they are taken before the loop below updates the maxima.
        u64 signal_before[MaxTimeline];
        std::memcpy(signal_before, g_max_signal, sizeof(signal_before));
        // A timeline may only be signalled with a value greater than every pending one
        // (VUID-vkQueueSubmit2-semaphore-03258): a lower or equal value means two producers
        // enqueued their submissions in the other order than they took their ticks.
        for (u32 i = 0; i < entry.num_signals; ++i) {
            const int timeline = TimelineIndex(entry.signals[i].semaphore);
            if (timeline < 0) {
                continue;
            }
            const u64 value = entry.signals[i].value;
            if (g_max_signal[timeline] != 0 && value <= g_max_signal[timeline]) {
                if (++g_timeline_order <= MaxErrorReports) {
                    std::printf("Submit sync: TIMELINE ORDER: signal 0x%llx=%llu after %llu "
                                "(submission #%llu, %s, thread %s)\n",
                                (unsigned long long)HandleBits(entry.signals[i].semaphore),
                                (unsigned long long)value,
                                (unsigned long long)g_max_signal[timeline],
                                (unsigned long long)seq, KindName(kind), entry.thread);
                    std::fflush(stdout);
                }
            } else if (value > g_max_signal[timeline]) {
                g_max_signal[timeline] = value;
            }
        }
        for (u32 i = 0; i < entry.num_waits; ++i) {
            Wait& wait = entry.waits[i];
            if (!wait.timeline || IsBindSignal(wait.semaphore)) {
                continue; // binary, or signalled by vkQueueBindSparse outside this ring
            }
            // A wait on a value this very submission signals can never be satisfied: the signal
            // is behind the wait on the queue.
            bool own_signal = false;
            for (u32 s = 0; s < entry.num_signals; ++s) {
                if (entry.signals[s].semaphore == wait.semaphore &&
                    entry.signals[s].value <= wait.value) {
                    own_signal = true;
                    break;
                }
            }
            if (own_signal) {
                wait.pending = 1;
                if (++g_own_signal <= MaxErrorReports) {
                    std::printf("Submit sync: WAIT ON OWN SIGNAL: submission #%llu (%s, thread %s) "
                                "waits for 0x%llx value %llu its own submit2 signals\n",
                                (unsigned long long)seq, KindName(kind), entry.thread,
                                (unsigned long long)HandleBits(wait.semaphore),
                                (unsigned long long)wait.value);
                    std::fflush(stdout);
                }
                continue;
            }
            const int timeline = TimelineIndex(wait.semaphore);
            if (timeline >= 0 && wait.value > g_max_wait[timeline]) {
                g_max_wait[timeline] = wait.value;
            }
            u64 reached = 0;
            if (CounterValue(device, wait.semaphore, reached) && reached >= wait.value) {
                continue;
            }
            if (FindSignal(seq, wait.semaphore, wait.value).found) {
                continue; // the signal was submitted before this wait: queue order is fine
            }
            if (timeline >= 0 && signal_before[timeline] >= wait.value) {
                // Submitted before the wait, but older than the ring: FindSignal cannot see it,
                // and the ring's pending flag would be a false positive (the old monotonic
                // check had this right). `signal_before`: not this submission's own signal.
                continue;
            }
            wait.pending = 1;
            if (!reported_pending) {
                reported_pending = true; // one line per submission is enough
            }
        }
        // The deadlock itself: a signal submitted now for a queue whose earlier submission is
        // waiting for exactly it (same queue: the wait blocks the signal behind it forever).
        for (u32 i = 0; i < entry.num_signals; ++i) {
            const Signal& signal = entry.signals[i];
            for (const Entry& prior : g_ring) {
                if (prior.seq == 0 || prior.seq >= seq || prior.queue != queue) {
                    continue;
                }
                for (u32 w = 0; w < prior.num_waits; ++w) {
                    const Wait& wait = prior.waits[w];
                    if (wait.pending == 0 || wait.semaphore != signal.semaphore ||
                        wait.value > signal.value || g_inversion_reports >= MaxInversionReports) {
                        continue;
                    }
                    u64 reached = 0;
                    if (CounterValue(device, wait.semaphore, reached) && reached >= wait.value) {
                        continue; // satisfied meanwhile, e.g. by a signal of another queue
                    }
                    ++g_inversion_reports;
                    std::printf("Submit sync: SIGNAL AFTER WAIT on the same queue 0x%llx: wait #%llu "
                                "(%s, thread %s) waits for 0x%llx value %llu; its signal #%llu "
                                "(%s, thread %s) is submitted now\n",
                                (unsigned long long)HandleBits(queue),
                                (unsigned long long)prior.seq, KindName(prior.kind), prior.thread,
                                (unsigned long long)HandleBits(wait.semaphore),
                                (unsigned long long)wait.value, (unsigned long long)seq,
                                KindName(kind), entry.thread);
                    PrintStack(prior.stack, prior.stack_depth);
                    std::fflush(stdout);
                }
            }
        }
    }
    if (reported_pending) {
        for (u32 i = 0; i < entry.num_waits; ++i) {
            if (entry.waits[i].pending) {
                ReportPendingWait(entry.waits[i], queue, kind, entry.thread, entry.stack,
                                  entry.stack_depth);
                break;
            }
        }
    }
    Unlock();
}

void SubmitSync::NoteBindWait(u64 waitTick, u64 tick) {
    if (!Enabled() || waitTick == 0 || tick == 0 || waitTick < tick) {
        return;
    }
    Lock();
    if (++g_bind_wait <= MaxErrorReports) {
        char thread[16];
        CurrentThreadName(thread);
        std::printf("Submit sync: BIND WAIT: vkQueueBindSparse waits for tick %llu before the "
                    "submission signalling %llu (thread %s)\n",
                    (unsigned long long)waitTick, (unsigned long long)tick, thread);
        std::fflush(stdout);
    }
    Unlock();
}

void SubmitSync::Report(const char* reason) {
    if (!Enabled()) {
        return;
    }
    Lock();
    if (g_next_seq <= 1) {
        Unlock();
        return;
    }
    // A stall watchdog and several device-lost callers may report the same state: a few
    // snapshots (the loading stall and then the hang) are useful, a flood is not.
    static u32 reports = 0; // guarded by g_lock
    if (reports >= 12) {
        static bool exhausted_printed = false;
        if (!exhausted_printed) {
            exhausted_printed = true;
            std::printf("Submit sync: report budget exhausted (12); no more reports\n");
            std::fflush(stdout);
        }
        Unlock();
        return;
    }
    ++reports;
    const u64 oldest = g_next_seq > RingSize ? g_next_seq - RingSize : 1;
    VkDevice device = g_device.load(std::memory_order_relaxed);
    const vk::Device vk_device{device};
    // The reached values of every timeline semaphore in the ring (an ioctl each, once).
    struct Known {
        VkSemaphore semaphore;
        u64 value;
        bool known;
    } known[MaxTimeline];
    u32 num_known = 0;
    const auto known_value = [&](VkSemaphore semaphore) -> const Known* {
        for (u32 i = 0; i < num_known; ++i) {
            if (known[i].semaphore == semaphore) {
                return &known[i];
            }
        }
        if (num_known >= MaxTimeline) {
            return nullptr;
        }
        Known& entry = known[num_known++];
        entry.semaphore = semaphore;
        entry.known = CounterValue(vk_device, semaphore, entry.value);
        return &entry;
    };
    std::array<VkQueue, MaxQueues> queues{};
    u32 num_queues = 0;
    u32 live = 0;
    for (u64 seq = oldest; seq < g_next_seq; ++seq) {
        const Entry& entry = g_ring[seq % RingSize];
        if (entry.seq != seq) {
            continue;
        }
        ++live;
        bool seen = false;
        for (u32 q = 0; q < num_queues; ++q) {
            seen = seen || queues[q] == entry.queue;
        }
        if (!seen && num_queues < MaxQueues) {
            queues[num_queues++] = entry.queue;
        }
        for (u32 i = 0; i < entry.num_waits; ++i) {
            if (entry.waits[i].timeline) {
                (void)known_value(entry.waits[i].semaphore);
            }
        }
        for (u32 i = 0; i < entry.num_signals; ++i) {
            if (IsTimeline(entry.signals[i].semaphore) &&
                !IsBindSignal(entry.signals[i].semaphore)) {
                (void)known_value(entry.signals[i].semaphore);
            }
        }
    }
    std::printf("Submit sync (%s): %u of the last %u vkQueueSubmit2 calls, %u queue(s), "
                "%u pending-wait, %u signal-after-wait, %u timeline-order, %u own-signal, "
                "%u bind-wait reports\n",
                reason, live, RingSize, num_queues, g_pending_reports, g_inversion_reports,
                g_timeline_order, g_own_signal, g_bind_wait);
    for (u32 q = 0; q < num_queues; ++q) {
        const VkQueue queue = queues[q];
        u32 count = 0;
        u32 unjudged = 0;
        bool head_printed = false;
        for (u64 seq = oldest; seq < g_next_seq; ++seq) {
            const Entry& entry = g_ring[seq % RingSize];
            if (entry.seq != seq || entry.queue != queue) {
                continue;
            }
            ++count;
        }
        std::printf("  queue 0x%llx: %u submissions in the ring\n",
                    (unsigned long long)HandleBits(queue), count);
        // The head: the oldest submission the GPU is known not to have finished: a timeline
        // signal it has not reached. A submission without a timeline signal is not judged: its
        // fence is reset and reused after the wait, so the handle's state is not evidence.
        for (u64 seq = oldest; seq < g_next_seq && !head_printed; ++seq) {
            const Entry& entry = g_ring[seq % RingSize];
            if (entry.seq != seq || entry.queue != queue) {
                continue;
            }
            bool incomplete = false;
            bool unreadable = false;
            bool any_timeline = false;
            for (u32 sig_idx = 0; sig_idx < entry.num_signals; ++sig_idx) {
                const VkSemaphore sem = entry.signals[sig_idx].semaphore;
                if (!IsTimeline(sem) || IsBindSignal(sem)) {
                    continue;
                }
                any_timeline = true;
                const Known* known = known_value(sem);
                if (!known || !known->known) {
                    unreadable = true;
                } else if (known->value < entry.signals[sig_idx].value) {
                    incomplete = true;
                }
            }
            if (!any_timeline) {
                // A submission with binary semaphores only (a readback): its fence is reset and
                // reused right after the wait, so its state says nothing about this record. Do
                // not guess a head from it.
                ++unjudged;
                continue;
            }
            if (!incomplete && !unreadable) {
                continue;
            }
            head_printed = true;
            std::printf("    head #%llu: %s, thread %s%s, waits:\n", (unsigned long long)entry.seq,
                        KindName(entry.kind), entry.thread,
                        unreadable ? " (signals unreadable: device lost?)" : "");
            if (entry.num_waits == 0) {
                std::printf("      none (the submission is runnable; the GPU is inside it)\n");
            }
            for (u32 i = 0; i < entry.num_waits; ++i) {
                const Wait& wait = entry.waits[i];
                if (!wait.timeline) {
                    std::printf("      binary semaphore 0x%llx (signaled by the acquire; no value)\n",
                                (unsigned long long)HandleBits(wait.semaphore));
                    continue;
                }
                const Known* value = known_value(wait.semaphore);
                const bool read = value != nullptr && value->known;
                const bool reached = read && value->value >= wait.value;
                std::printf("      timeline 0x%llx value %llu: %s",
                            (unsigned long long)HandleBits(wait.semaphore),
                            (unsigned long long)wait.value,
                            !read ? "unreadable" : reached ? "reached" : "NOT reached");
                if (read && !reached) {
                    const SignalMatch match = FindSignal(entry.seq, wait.semaphore, wait.value);
                    if (match.found) {
                        std::printf("; its signal #%llu (%s, thread %s, queue 0x%llx) was submitted %s "
                                    "this wait",
                                    (unsigned long long)match.seq, KindName(match.kind), match.thread,
                                    (unsigned long long)HandleBits(match.queue),
                                    match.seq < entry.seq ? "before" : "after");
                    } else {
                        std::printf("; no signal in the ring (submitted later or never)");
                    }
                }
                std::printf("\n");
            }
            if (entry.stack_depth != 0 && entry.num_waits != 0) {
                PrintStack(entry.stack, entry.stack_depth);
            }
        }
        if (!head_printed) {
            std::printf("    no submission with an unreached timeline signal%s\n",
                        unjudged != 0 ? " (binary-only submissions are not judged)" : "");
        }
        // The most recent submissions of this queue: their waits and whether they are met.
        u32 shown = 0;
        for (u64 seq = g_next_seq; seq > oldest && shown < 16;) {
            --seq;
            const Entry& entry = g_ring[seq % RingSize];
            if (entry.seq != seq || entry.queue != queue) {
                continue;
            }
            ++shown;
            std::printf("    #%llu %s thread %s", (unsigned long long)entry.seq,
                        KindName(entry.kind), entry.thread);
            if (entry.num_signals != 0) {
                std::printf(" signals");
                for (u32 i = 0; i < entry.num_signals; ++i) {
                    std::printf(" 0x%llx=%llu",
                                (unsigned long long)HandleBits(entry.signals[i].semaphore),
                                (unsigned long long)entry.signals[i].value);
                }
            }
            if (entry.num_waits != 0) {
                std::printf(" waits");
                for (u32 i = 0; i < entry.num_waits; ++i) {
                    const Wait& wait = entry.waits[i];
                    if (!wait.timeline) {
                        std::printf(" 0x%llx=binary",
                                    (unsigned long long)HandleBits(wait.semaphore));
                        continue;
                    }
                    const Known* value = known_value(wait.semaphore);
                    const bool read = value != nullptr && value->known;
                    const bool reached = read && value->value >= wait.value;
                    std::printf(" 0x%llx=%llu%s",
                                (unsigned long long)HandleBits(wait.semaphore),
                                (unsigned long long)wait.value,
                                !read ? " UNREADABLE" : reached ? "" : " PENDING");
                }
            }
            std::printf("\n");
        }
    }
    std::fflush(stdout);
    Unlock();
}

} // namespace Vulkan
