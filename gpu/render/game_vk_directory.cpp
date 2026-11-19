// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_directory.h"

#include <array>
#include <cstring>

namespace Vulkan::GameVkDirect {
namespace {

inline u64 Mix(u64 hash, u64 value) noexcept {
    hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
    hash *= 0xFF51AFD7ED558CCDull;
    hash ^= hash >> 32;
    return hash;
}

inline u64 KeyHash(u64 vs, u64 ps, u64 static_hash) noexcept {
    u64 hash = Mix(0x564B444952454354ull, vs); // "VKDIRECT"
    hash = Mix(hash, ps);
    hash = Mix(hash, static_hash);
    return hash;
}

struct EntrySlot {
    std::atomic<u64> key{0}; ///< 0: never used; else KeyHash + 1
    std::atomic<u64> vs{0};
    std::atomic<u64> ps{0};
    std::atomic<u64> statics{0};
    std::atomic<const PublishedPipeline*> value{nullptr};
};

struct TemplateSlot {
    std::atomic<u64> vs{0};
    std::atomic<u64> ps{0};
    std::atomic<const PublishedPipeline*> value{nullptr};
    std::atomic<u8> ambiguous{0};
    std::atomic<u8> used{0};
};

struct EnvSlot {
    std::atomic<u64> seq{0};
    PassEnv env{};
};

struct Me {
    std::array<EntrySlot, kDirectorySlots> entries{};
    std::array<TemplateSlot, kTemplateSlots> templates{};
    EnvSlot env{};
    std::mutex publish_mutex; ///< publications only; readers take no lock
    std::vector<std::unique_ptr<PublishedPipeline>> storage;
    std::atomic<u64> published{0};
    std::atomic<u64> template_count{0};
    std::atomic<u64> ambiguous{0};
    std::atomic<u64> full{0};
    std::atomic<bool> initialized{false};
};

Me& State() {
    static Me me;
    return me;
}

} // namespace

void Initialize() noexcept {
    Me& me = State();
    if (me.initialized.exchange(true)) {
        return;
    }
    me.env.seq.store(0, std::memory_order_relaxed);
}

void Shutdown() noexcept {
    Me& me = State();
    std::scoped_lock lock{me.publish_mutex};
    me.storage.clear();
    for (auto& slot : me.entries) {
        slot.value.store(nullptr, std::memory_order_release);
        slot.key.store(0, std::memory_order_release);
    }
    for (auto& slot : me.templates) {
        slot.value.store(nullptr, std::memory_order_release);
        slot.used.store(0, std::memory_order_release);
        slot.ambiguous.store(0, std::memory_order_release);
    }
    me.initialized.store(false, std::memory_order_release);
}

void PublishPassEnv(const PassEnv& env) noexcept {
    Me& me = State();
    EnvSlot& slot = me.env;
    const u64 seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(seq + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    slot.env = env;
    std::atomic_thread_fence(std::memory_order_release);
    slot.seq.store(seq + 2, std::memory_order_relaxed);
}

bool ReadPassEnv(PassEnv& out) noexcept {
    Me& me = State();
    EnvSlot& slot = me.env;
    for (u32 attempt = 0; attempt < 64; ++attempt) {
        const u64 before = slot.seq.load(std::memory_order_acquire);
        if ((before & 1) != 0) {
            continue;
        }
        if (before == 0) {
            return false;
        }
        out = slot.env;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) == before) {
            return true;
        }
    }
    return false;
}

void PublishPipeline(std::unique_ptr<PublishedPipeline> entry) {
    if (!entry) {
        return;
    }
    Me& me = State();
    std::scoped_lock lock{me.publish_mutex};
    PublishedPipeline* const raw = entry.get();

    // The exact directory first: one entry per (vs, ps, static hash). Only an object that is
    // kept in `storage` may be named by the template table.
    const u64 key = KeyHash(raw->vs_pgm_addr, raw->ps_pgm_addr, raw->static_regs_hash);
    u32 index = u32(key) & (kDirectorySlots - 1);
    for (u32 probe = 0; probe < kDirectorySlots; ++probe, index = (index + 1) & (kDirectorySlots - 1)) {
        EntrySlot& slot = me.entries[index];
        const u64 seen = slot.key.load(std::memory_order_acquire);
        if (seen == 0) {
            slot.vs.store(raw->vs_pgm_addr, std::memory_order_relaxed);
            slot.ps.store(raw->ps_pgm_addr, std::memory_order_relaxed);
            slot.statics.store(raw->static_regs_hash, std::memory_order_relaxed);
            slot.value.store(raw, std::memory_order_relaxed);
            me.storage.push_back(std::move(entry));
            slot.key.store(key + 1, std::memory_order_release);
            me.published.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (seen == key + 1 && slot.vs.load(std::memory_order_relaxed) == raw->vs_pgm_addr &&
            slot.ps.load(std::memory_order_relaxed) == raw->ps_pgm_addr &&
            slot.statics.load(std::memory_order_relaxed) == raw->static_regs_hash) {
            return; // already published; the new copy is dropped
        }
        if (probe + 1 == kDirectorySlots) {
            me.full.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // The (vs, ps) template table learns from every kept publication, including the ones that
    // are not eligible for direct recording.
    const u64 template_key = Mix(raw->vs_pgm_addr, raw->ps_pgm_addr);
    u32 at = u32(template_key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, at = (at + 1) & (kTemplateSlots - 1)) {
        TemplateSlot& slot = me.templates[at];
        if (slot.used.load(std::memory_order_relaxed) == 0) {
            slot.vs.store(raw->vs_pgm_addr, std::memory_order_relaxed);
            slot.ps.store(raw->ps_pgm_addr, std::memory_order_relaxed);
            slot.value.store(raw, std::memory_order_relaxed);
            slot.ambiguous.store(0, std::memory_order_relaxed);
            slot.used.store(1, std::memory_order_release);
            me.template_count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (slot.vs.load(std::memory_order_relaxed) != raw->vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != raw->ps_pgm_addr) {
            continue;
        }
        const PublishedPipeline* const seen = slot.value.load(std::memory_order_relaxed);
        if (seen != nullptr &&
            (seen->formats_hash != raw->formats_hash ||
             seen->inherited_state_hash != raw->inherited_state_hash ||
             seen->dynamic_base_hash != raw->dynamic_base_hash ||
             seen->static_regs_hash != raw->static_regs_hash)) {
            if (slot.ambiguous.exchange(1, std::memory_order_relaxed) == 0) {
                me.ambiguous.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return;
    }
}

const PublishedPipeline* FindPipeline(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                      u64 static_regs_hash) noexcept {
    Me& me = State();
    const u64 key = KeyHash(vs_pgm_addr, ps_pgm_addr, static_regs_hash);
    u32 index = u32(key) & (kDirectorySlots - 1);
    for (u32 probe = 0; probe < kDirectorySlots; ++probe, index = (index + 1) & (kDirectorySlots - 1)) {
        const EntrySlot& slot = me.entries[index];
        const u64 seen = slot.key.load(std::memory_order_acquire);
        if (seen == 0) {
            return nullptr;
        }
        if (seen != key + 1) {
            continue;
        }
        if (slot.vs.load(std::memory_order_relaxed) == vs_pgm_addr &&
            slot.ps.load(std::memory_order_relaxed) == ps_pgm_addr &&
            slot.statics.load(std::memory_order_relaxed) == static_regs_hash) {
            return slot.value.load(std::memory_order_acquire);
        }
    }
    return nullptr;
}

const PublishedPipeline* FindTemplate(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                      u64 plain_static_hash) noexcept {
    Me& me = State();
    const u64 key = Mix(vs_pgm_addr, ps_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const TemplateSlot& slot = me.templates[index];
        if (slot.used.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }
        if (slot.vs.load(std::memory_order_relaxed) != vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != ps_pgm_addr) {
            continue;
        }
        if (slot.ambiguous.load(std::memory_order_acquire) != 0) {
            return nullptr;
        }
        const PublishedPipeline* const value = slot.value.load(std::memory_order_acquire);
        if (value == nullptr || !value->eligible ||
            value->plain_static_hash != plain_static_hash) {
            return nullptr;
        }
        return value;
    }
    return nullptr;
}

DirectoryCounters GetDirectoryCounters() noexcept {
    Me& me = State();
    return {me.published.load(std::memory_order_relaxed),
            me.template_count.load(std::memory_order_relaxed),
            me.ambiguous.load(std::memory_order_relaxed),
            me.full.load(std::memory_order_relaxed)};
}

} // namespace Vulkan::GameVkDirect
