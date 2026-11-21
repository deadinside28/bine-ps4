// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_PASS_TRACE: the view registry behind the GPU-hang report (texture_view_trace.h).
#include "textures/texture_view_trace.h"

#include <atomic>
#include <mutex>
#include <unordered_map>

#include "shim/bb_env.h"

namespace VideoCore::TextureViewTrace {

namespace {

constexpr size_t MaxEntries = 16384;

struct Entry {
    ViewInfo info;
    bool freed = false;
    u32 freed_pass = 0;
    u32 previous_freed_pass = 0;
};

std::mutex g_mutex;
std::unordered_map<u64, Entry> g_views;
std::atomic<u32> g_pass{1};

void PruneLocked() {
    if (g_views.size() <= MaxEntries) {
        return;
    }
    for (auto it = g_views.begin(); it != g_views.end();) {
        if (it->second.freed) {
            it = g_views.erase(it);
        } else {
            ++it;
        }
    }
    if (g_views.size() > MaxEntries * 2) {
        g_views.clear();
    }
}

} // namespace

bool Enabled() noexcept {
    static const bool on = bb_env_on("BB_PASS_TRACE") != 0;
    return on;
}

u32 CurrentPass() noexcept {
    return g_pass.load(std::memory_order_relaxed);
}

void NextPass() noexcept {
    if (Enabled()) {
        g_pass.fetch_add(1, std::memory_order_relaxed);
    }
}

void RegisterView(const ViewInfo& bine_info) noexcept {
    if (!Enabled() || bine_info.view == 0) {
        return;
    }
    std::scoped_lock lock{g_mutex};
    Entry& entry = g_views[bine_info.view];
    if (entry.freed) {
        entry.previous_freed_pass = entry.freed_pass;
    }
    entry.info = bine_info;
    entry.freed = false;
    entry.freed_pass = 0;
    PruneLocked();
}

void UnregisterView(u64 bine_view) noexcept {
    if (!Enabled() || bine_view == 0) {
        return;
    }
    std::scoped_lock lock{g_mutex};
    const auto it = g_views.find(bine_view);
    if (it == g_views.end()) {
        return;
    }
    it->second.freed = true;
    it->second.freed_pass = g_pass.load(std::memory_order_relaxed);
}

Lookup LookupView(u64 bine_view) noexcept {
    Lookup out;
    if (!Enabled() || bine_view == 0) {
        return out;
    }
    std::scoped_lock lock{g_mutex};
    const auto it = g_views.find(bine_view);
    if (it == g_views.end()) {
        return out;
    }
    const u32 pass = g_pass.load(std::memory_order_relaxed);
    const Entry& entry = it->second;
    out.info = entry.info;
    out.known = true;
    out.freed = entry.freed;
    out.age = entry.info.created_pass < pass ? pass - entry.info.created_pass : 0;
    out.freed_age = entry.freed && entry.freed_pass < pass ? pass - entry.freed_pass : 0;
    out.reused = entry.previous_freed_pass != 0;
    // The header's contract: the passes between the destroy and the new create, not since the
    // destroy until now (the current registration may be thousands of passes old).
    out.previous_freed_age =
        out.reused && entry.info.created_pass > entry.previous_freed_pass
            ? entry.info.created_pass - entry.previous_freed_pass
            : 0;
    return out;
}

} // namespace VideoCore::TextureViewTrace
