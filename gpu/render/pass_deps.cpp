// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "render/pass_deps.h"

#include <atomic>
#include <chrono>
#include <execinfo.h>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <vector>

#include "render/pass_pool_caches_lock.h"
#include "shim/bb_env.h"

namespace Vulkan::PassDeps {
namespace {

struct Pass {
    u64 order;
    std::vector<Range> targets;
    bool writes_buffers = false;
    bool closed = false;  ///< diagnostics
    bool entered = false; ///< diagnostics
};

std::mutex mutex;
std::condition_variable done_cv;
std::vector<Pass> pending; ///< passes opened and not recorded yet, in order
thread_local u64 current = 0; ///< this worker's pass (0: none)
thread_local u32 no_wait = 0; ///< NoWait depth
std::atomic<u64> waits{0};

/// Waits (owners lock released) while `blocks` holds for some earlier pending pass.
template <typename Blocks>
void WaitWhile(Blocks blocks) {
    std::unique_lock lk{mutex};
    const auto blocked = [&] {
        for (const Pass& pass : pending) {
            if (pass.order >= current) {
                break;
            }
            if (blocks(pass)) {
                return true;
            }
        }
        return false;
    };
    if (!blocked()) {
        return;
    }
    waits.fetch_add(1, std::memory_order_relaxed);
    const PassPoolCaches::Released released;
    // A dependency the design missed would hang the frame: after 2 s, say where and go on.
    if (!done_cv.wait_for(lk, std::chrono::seconds(2), [&] { return !blocked(); })) {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) {
            std::printf("Pass deps: pass %llu waited 2 s for an earlier pass; going on\n",
                        (unsigned long long)current);
            for (const Pass& pass : pending) {
                if (pass.order < current && blocks(pass)) {
                    std::printf("  blocked by pass %llu: closed %d, entered %d, writes buffers %d\n",
                                (unsigned long long)pass.order, int(pass.closed),
                                int(pass.entered), int(pass.writes_buffers));
                }
            }
            std::printf("  pending passes %zu (first %llu)\n", pending.size(),
                        pending.empty() ? 0ull : (unsigned long long)pending.front().order);
            void* frames[24];
            const int depth = ::backtrace(frames, 24);
            std::fflush(stdout);
            ::backtrace_symbols_fd(frames, depth, 1);
        }
    }
}

} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_EXP_PASS_DEPS") != 0;
    return on;
}

void Open(u64 order, std::span<const Range> targets) {
    std::scoped_lock lk{mutex};
    pending.push_back({order, {targets.begin(), targets.end()}, false});
}

void WritesBuffers(u64 order) {
    std::scoped_lock lk{mutex};
    for (Pass& pass : pending) {
        if (pass.order == order) {
            pass.writes_buffers = true;
        }
    }
}

void Closed(u64 order) {
    std::scoped_lock lk{mutex};
    for (Pass& pass : pending) {
        if (pass.order == order) {
            pass.closed = true;
        }
    }
}

void Done(u64 order) {
    {
        std::scoped_lock lk{mutex};
        std::erase_if(pending, [order](const Pass& pass) { return pass.order == order; });
    }
    done_cv.notify_all();
}

void Enter(u64 order) {
    current = order;
    {
        std::scoped_lock lk{mutex};
        for (Pass& pass : pending) {
            if (pass.order == order) {
                pass.entered = true;
            }
        }
    }
    WaitWhile([](const Pass& pass) { return pass.writes_buffers; });
}

void Leave() {
    current = 0;
}

NoWait::NoWait() {
    ++no_wait;
}

NoWait::~NoWait() {
    --no_wait;
}

void WaitForWriters(VAddr address, u64 size) {
    if (current == 0 || no_wait != 0) {
        return;
    }
    const VAddr end = address + size;
    WaitWhile([&](const Pass& pass) {
        for (const Range& target : pass.targets) {
            if (target.start < end && address < target.end) {
                return true;
            }
        }
        return false;
    });
    static std::atomic<u64> last_report{0};
    if (const u64 n = waits.load(std::memory_order_relaxed); n >= last_report + 20000) {
        last_report.store(n, std::memory_order_relaxed);
        std::printf("Pass deps: %llu waits for earlier passes\n", (unsigned long long)n);
    }
}

} // namespace Vulkan::PassDeps
