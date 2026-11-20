// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_directory.h"

#include <array>
#include <cstring>
#include <type_traits>

namespace Vulkan::GameVkDirect {

static_assert(std::is_trivially_copyable_v<PassEnv>,
              "the seqlock copies PassEnv as plain bytes");
static_assert(sizeof(PassEnv) % sizeof(u64) == 0, "PassEnv must be a whole number of words");

namespace {

/// The pass environment as plain 64-bit words: the seqlock's payload must be read and written
/// atomically, so a non-atomic struct copy is not an option (that would be a formal data race).
constexpr u32 kPassEnvWords = sizeof(PassEnv) / sizeof(u64);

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

/// How many times an eligible entry's snapshot may be replaced by a publication with another
/// dynamic state. The first publication already carries the recording thread's state; shadow
/// cascades and other double-buffered state would otherwise re-allocate one object per draw.
constexpr u32 kSnapshotRefreshLimit = 4;

struct EntrySlot {
    std::atomic<u64> key{0}; ///< 0: never used; else KeyHash + 1
    std::atomic<u64> vs{0};
    std::atomic<u64> ps{0};
    std::atomic<u64> statics{0};
    std::atomic<const PublishedPipeline*> value{nullptr};
    /// Bounded replacements of an eligible entry (see kSnapshotRefreshLimit); 0 for the first.
    std::atomic<u32> snapshot_updates{0};
};

struct TemplateSlot {
    std::atomic<u64> vs{0};
    std::atomic<u64> ps{0};
    std::array<std::atomic<const PublishedPipeline*>, kMaxTemplateVariants> variants{};
    std::atomic<u32> variant_count{0};
    std::atomic<u8> ambiguous{0};
    std::atomic<u8> overflowed{0};
    std::atomic<u8> used{0};
};

struct EnvSlot {
    std::atomic<u64> seq{0};
    std::array<std::atomic<u64>, kPassEnvWords> words{};
};

struct Me {
    std::array<EntrySlot, kDirectorySlots> entries{};
    std::array<TemplateSlot, kTemplateSlots> templates{};
    EnvSlot env{};
    std::mutex publish_mutex; ///< publications only; readers take no lock
    /// Serializes environment writers (the draw recording threads); the seqlock itself assumes
    /// one writer at a time, and reads stay lock-free.
    std::mutex env_mutex;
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
    for (std::atomic<u64>& word : me.env.words) {
        word.store(0, std::memory_order_relaxed);
    }
}

void Shutdown() noexcept {
    Me& me = State();
    std::scoped_lock lock{me.publish_mutex};
    // ReadPassEnv stops here; pipeline lookups rely on the caller not racing the clear below.
    me.initialized.store(false, std::memory_order_release);
    me.storage.clear();
    for (auto& slot : me.entries) {
        slot.value.store(nullptr, std::memory_order_release);
        slot.snapshot_updates.store(0, std::memory_order_release);
        slot.key.store(0, std::memory_order_release);
    }
    for (auto& slot : me.templates) {
        for (auto& variant : slot.variants) {
            variant.store(nullptr, std::memory_order_release);
        }
        slot.variant_count.store(0, std::memory_order_release);
        slot.overflowed.store(0, std::memory_order_release);
        slot.used.store(0, std::memory_order_release);
        slot.ambiguous.store(0, std::memory_order_release);
    }
}

void PublishPassEnv(const PassEnv& env) noexcept {
    std::array<u64, kPassEnvWords> words{};
    std::memcpy(words.data(), &env, sizeof(env));
    Me& me = State();
    EnvSlot& slot = me.env;
    // Seqlock: the odd sequence publishes the payload, the even one commits it. The fences pair
    // with the reader's acquire fence, so a payload read that observes an unchanged sequence is
    // the one the writer stored. DrawRecord runs on recording workers, so the writers take a
    // mutex: a seqlock has exactly one writer at a time.
    std::scoped_lock lock{me.env_mutex};
    const u64 seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(seq + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    for (u32 i = 0; i < kPassEnvWords; ++i) {
        slot.words[i].store(words[i], std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_release);
    slot.seq.store(seq + 2, std::memory_order_relaxed);
}

bool ReadPassEnv(PassEnv& out) noexcept {
    Me& me = State();
    if (!me.initialized.load(std::memory_order_acquire)) {
        return false;
    }
    EnvSlot& slot = me.env;
    for (u32 attempt = 0; attempt < 64; ++attempt) {
        const u64 before = slot.seq.load(std::memory_order_acquire);
        if ((before & 1) != 0) {
            continue; // a publication is in progress
        }
        if (before == 0) {
            return false;
        }
        std::array<u64, kPassEnvWords> words{};
        for (u32 i = 0; i < kPassEnvWords; ++i) {
            words[i] = slot.words[i].load(std::memory_order_relaxed);
        }
        // Pairs with the writer's release fence; also keeps the payload loads above this point.
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) == before) {
            std::memcpy(&out, words.data(), sizeof(out));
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
            const PublishedPipeline* const existing =
                slot.value.load(std::memory_order_relaxed);
            // The key was first published before the pipeline could be recorded (a Ready variant
            // without a pulled vertex module, or a plan that appeared later): the exact table and
            // the template entry move to the eligible one.
            const bool upgrade = existing != nullptr && !existing->eligible && raw->eligible;
            // The first boot snapshot must not survive forever: while the entry is eligible, a
            // publication with another dynamic state replaces it, bounded so double-buffered
            // targets and shadow cascades do not allocate one object per draw. After the budget
            // the last snapshot is stable and NotePublishPipeline stops allocating.
            const bool refresh = existing != nullptr && existing->eligible && raw->eligible &&
                                 existing->dynamic_base_hash != raw->dynamic_base_hash &&
                                 slot.snapshot_updates.load(std::memory_order_relaxed) <
                                     kSnapshotRefreshLimit;
            if (upgrade || refresh) {
                if (refresh) {
                    slot.snapshot_updates.fetch_add(1, std::memory_order_release);
                }
                // The old object stays alive in `storage` until Shutdown; no reader keeps a
                // stale copy.
                me.storage.push_back(std::move(entry));
                slot.value.store(raw, std::memory_order_release);
                const u64 template_key = Mix(raw->vs_pgm_addr, raw->ps_pgm_addr);
                u32 at = u32(template_key) & (kTemplateSlots - 1);
                for (u32 probe = 0; probe < kTemplateSlots; ++probe,
                     at = (at + 1) & (kTemplateSlots - 1)) {
                    TemplateSlot& tslot = me.templates[at];
                    if (tslot.used.load(std::memory_order_relaxed) == 0) {
                        break;
                    }
                    if (tslot.vs.load(std::memory_order_relaxed) != raw->vs_pgm_addr ||
                        tslot.ps.load(std::memory_order_relaxed) != raw->ps_pgm_addr) {
                        continue;
                    }
                    const u32 count = tslot.variant_count.load(std::memory_order_acquire);
                    for (u32 i = 0; i < count; ++i) {
                        if (tslot.variants[i].load(std::memory_order_relaxed) == existing) {
                            tslot.variants[i].store(raw, std::memory_order_release);
                        }
                    }
                    break;
                }
                return;
            }
            return; // already published (or the refresh budget is spent); the copy is dropped
        }
        if (probe + 1 == kDirectorySlots) {
            me.full.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // The (vs, ps) template table learns from every kept publication, including the ones that
    // are not eligible for direct recording. Distinct variants stay selectable as candidates: a
    // sliced DCB picks the one whose static words its slice actually wrote.
    const u64 template_key = Mix(raw->vs_pgm_addr, raw->ps_pgm_addr);
    u32 at = u32(template_key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, at = (at + 1) & (kTemplateSlots - 1)) {
        TemplateSlot& slot = me.templates[at];
        if (slot.used.load(std::memory_order_relaxed) == 0) {
            slot.vs.store(raw->vs_pgm_addr, std::memory_order_relaxed);
            slot.ps.store(raw->ps_pgm_addr, std::memory_order_relaxed);
            slot.variants[0].store(raw, std::memory_order_relaxed);
            slot.variant_count.store(1, std::memory_order_release);
            slot.ambiguous.store(0, std::memory_order_relaxed);
            slot.overflowed.store(0, std::memory_order_relaxed);
            slot.used.store(1, std::memory_order_release);
            me.template_count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (slot.vs.load(std::memory_order_relaxed) != raw->vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != raw->ps_pgm_addr) {
            continue;
        }
        const u32 count = slot.variant_count.load(std::memory_order_acquire);
        for (u32 i = 0; i < count; ++i) {
            if (slot.variants[i].load(std::memory_order_relaxed) == raw) {
                return; // the exact key was already published; the new copy is dropped
            }
        }
        if (count < kMaxTemplateVariants) {
            slot.variants[count].store(raw, std::memory_order_relaxed);
            slot.variant_count.store(count + 1, std::memory_order_release);
            // Kept as a diagnostic (and for FindTemplate, which needs a unique answer).
            if (count >= 1 && slot.ambiguous.exchange(1, std::memory_order_relaxed) == 0) {
                me.ambiguous.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            slot.overflowed.store(1, std::memory_order_release);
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

bool HasStableEntry(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 static_regs_hash,
                    u64 dynamic_base_hash) noexcept {
    Me& me = State();
    const u64 key = KeyHash(vs_pgm_addr, ps_pgm_addr, static_regs_hash);
    u32 index = u32(key) & (kDirectorySlots - 1);
    for (u32 probe = 0; probe < kDirectorySlots; ++probe, index = (index + 1) & (kDirectorySlots - 1)) {
        const EntrySlot& slot = me.entries[index];
        const u64 seen = slot.key.load(std::memory_order_acquire);
        if (seen == 0) {
            return false;
        }
        if (seen != key + 1) {
            continue;
        }
        if (slot.vs.load(std::memory_order_relaxed) == vs_pgm_addr &&
            slot.ps.load(std::memory_order_relaxed) == ps_pgm_addr &&
            slot.statics.load(std::memory_order_relaxed) == static_regs_hash) {
            const PublishedPipeline* const value = slot.value.load(std::memory_order_acquire);
            return value != nullptr && value->eligible &&
                   (value->dynamic_base_hash == dynamic_base_hash ||
                    slot.snapshot_updates.load(std::memory_order_acquire) >=
                        kSnapshotRefreshLimit);
        }
    }
    return false;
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
        if (slot.ambiguous.load(std::memory_order_acquire) != 0 ||
            slot.overflowed.load(std::memory_order_acquire) != 0 ||
            slot.variant_count.load(std::memory_order_acquire) != 1) {
            return nullptr;
        }
        const PublishedPipeline* const value = slot.variants[0].load(std::memory_order_acquire);
        if (value == nullptr || !value->eligible ||
            value->plain_static_hash != plain_static_hash) {
            return nullptr;
        }
        return value;
    }
    return nullptr;
}

u32 FindCandidates(u64 vs_pgm_addr, u64 ps_pgm_addr,
                   std::array<const PublishedPipeline*, kMaxTemplateVariants>& out) noexcept {
    Me& me = State();
    const u64 key = Mix(vs_pgm_addr, ps_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const TemplateSlot& slot = me.templates[index];
        if (slot.used.load(std::memory_order_acquire) == 0) {
            return 0;
        }
        if (slot.vs.load(std::memory_order_relaxed) != vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != ps_pgm_addr) {
            continue;
        }
        if (slot.overflowed.load(std::memory_order_acquire) != 0) {
            return 0;
        }
        const u32 count = slot.variant_count.load(std::memory_order_acquire);
        if (count > kMaxTemplateVariants) {
            return 0;
        }
        for (u32 i = 0; i < count; ++i) {
            out[i] = slot.variants[i].load(std::memory_order_acquire);
            if (out[i] == nullptr) {
                return 0;
            }
        }
        return count;
    }
    return 0;
}

DirectoryCounters GetDirectoryCounters() noexcept {
    Me& me = State();
    return {me.published.load(std::memory_order_relaxed),
            me.template_count.load(std::memory_order_relaxed),
            me.ambiguous.load(std::memory_order_relaxed),
            me.full.load(std::memory_order_relaxed)};
}

} // namespace Vulkan::GameVkDirect
