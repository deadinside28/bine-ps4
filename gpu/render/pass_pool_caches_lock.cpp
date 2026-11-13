// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "render/pass_pool_caches_lock.h"

#include <atomic>

#include "shim/bb_env.h"

namespace Vulkan::PassPoolCaches {
namespace {
std::atomic<std::mutex*> owners_lock{nullptr};
thread_local bool held = false;
std::atomic<u64> open_passes{0};
std::atomic<u64> moves_deferred{0};
} // namespace

void Install(std::mutex* owners) {
    // BB_EXP_NO_CACHES_LOCK=1 (A/B): no lock outside the workers, as before.
    static const bool off = bb_env_on("BB_EXP_NO_CACHES_LOCK") != 0;
    if (off) {
        owners = nullptr;
    }
    owners_lock.store(owners, std::memory_order_release);
}

void NoteHeld(bool now_held) {
    held = now_held;
}

void NoteOpened() {
    open_passes.fetch_add(1, std::memory_order_acq_rel);
}

void NoteStitched() {
    open_passes.fetch_sub(1, std::memory_order_acq_rel);
}

bool PassesOpen() {
    return open_passes.load(std::memory_order_acquire) != 0;
}

void NoteMovesDeferred() {
    moves_deferred.fetch_add(1, std::memory_order_relaxed);
}

u64 TakeMovesDeferred() {
    return moves_deferred.exchange(0, std::memory_order_relaxed);
}

Scope::Scope() {
    std::mutex* const owners = owners_lock.load(std::memory_order_acquire);
    if (owners == nullptr || held) {
        return;
    }
    owners->lock();
    held = true;
    locked = owners;
}

Scope::~Scope() {
    if (locked != nullptr) {
        held = false;
        locked->unlock();
    }
}

} // namespace Vulkan::PassPoolCaches

namespace Vulkan::PassPoolCaches {

Released::Released() {
    std::mutex* const owners = owners_lock.load(std::memory_order_acquire);
    if (owners == nullptr || !held) {
        return;
    }
    held = false;
    owners->unlock();
    released = owners;
}

Released::~Released() {
    if (released != nullptr) {
        released->lock();
        held = true;
    }
}

} // namespace Vulkan::PassPoolCaches
