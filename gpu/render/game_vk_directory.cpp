// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_directory.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "render/pipeline.h"
#include "shim/bb_env.h"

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

inline u64 KeyHash(u64 vs, u64 ps, u64 hs, u64 ds, u64 gs, u64 static_hash, u64 fetch_addr,
                   u64 motion, u64 witness, u64 indirect_key = 0) noexcept {
    u64 hash = Mix(0x564B444952454354ull, vs); // "VKDIRECT"
    hash = Mix(hash, ps);
    hash = Mix(hash, hs);
    hash = Mix(hash, ds);
    hash = Mix(hash, gs);
    hash = Mix(hash, static_hash);
    hash = Mix(hash, fetch_addr);
    // The motion attachment is not a register: the vertex V# sizes decide it per draw (a static
    // world piece and a character share the fixed-function state but not the pipeline).
    hash = Mix(hash, motion);
    if (witness != 0) {
        hash = Mix(hash, witness);
    }
    if (indirect_key != 0) {
        hash = Mix(hash, indirect_key);
    }
    return hash;
}

inline u64 TemplateKeyHash(u64 vs, u64 ps, u64 hs, u64 ds, u64 gs) noexcept {
    u64 hash = Mix(vs, ps);
    hash = Mix(hash, hs);
    hash = Mix(hash, ds);
    hash = Mix(hash, gs);
    return hash;
}

inline u64 MaterialSignature(const PublishedPipeline& p) noexcept {
    u64 sig = Mix(0x4D41545349473031ull, p.witness_valid ? p.witness : 0ull);
    sig = Mix(sig, p.motion_vectors ? 1ull : 0ull);
    sig = Mix(sig, u64(p.vs_ready_spec_keys.size()));
    for (const u32 k : p.vs_ready_spec_keys) {
        sig = Mix(sig, u64(k));
    }
    sig = Mix(sig, u64(p.ps_ready_spec_keys.size()));
    for (const u32 k : p.ps_ready_spec_keys) {
        sig = Mix(sig, u64(k));
    }
    return sig;
}

std::atomic<int> g_witness_key_override{-1};

/// How many times an eligible entry's snapshot may be replaced by a publication with another
/// dynamic state. The first publication already carries the recording thread's state; shadow
/// cascades and other double-buffered state would otherwise re-allocate one object per draw.
constexpr u32 kSnapshotRefreshLimit = 4;
/// How many times an eligible entry may follow a changed v2 module state. The stage hash is the
/// module the live path selected; a directory entry that keeps the first module of a (vs, ps,
/// static, fetch) key aliases every later specialization of the same fixed-function state (a UI
/// draw whose texture class was not known on the first publication). Bounded like the snapshot
/// refresh: a pair that alternates between two modules must not allocate one object per draw.
constexpr u32 kStageRefreshLimit = 8;
/// The adaptive refresh budget of one exact key at runtime (NoteDynamicMismatch).
constexpr u32 kMajorityRefreshLimit = 32;
/// A dominant mismatch must have served this many draws before its snapshot replaces the entry.
constexpr u64 kMajorityMissDraws = 64;

struct EntrySlot {
    std::atomic<u64> key{0}; ///< 0: never used; else KeyHash + 1
    std::atomic<u64> vs{0};
    std::atomic<u64> ps{0};
    std::atomic<u64> hs{0};
    std::atomic<u64> ds{0};
    std::atomic<u64> gs{0};
    std::atomic<u64> statics{0};
    /// The fetch address the key names (0 for a pair without a fetch shader): KeyHash is a hash,
    /// so the lookup compares the components it was built from before trusting a slot.
    std::atomic<u64> fetch{0};
    /// The V#/T#/S# specialization witness of the key (0 when BB_GAME_VK_DIRECT_WITNESS_KEY=0).
    std::atomic<u64> witness{0};
    /// Packed indirect SGPR key (0 for direct draws).
    std::atomic<u64> indirect_key{0};
    /// The motion-vector bit of the key (0/1).
    std::atomic<u8> motion{0};
    std::atomic<const PublishedPipeline*> value{nullptr};
    /// Dual clip_space snapshot slots: [0] for [-1,1] (MinusWToW), [1] for [0,1] (ZeroToW).
    std::array<std::atomic<const PublishedPipeline*>, 2> clip_variants{};
    /// Bounded replacements of an eligible entry (see kSnapshotRefreshLimit); 0 for the first.
    std::atomic<u32> snapshot_updates{0};
    /// Bounded replacements after the pipeline's v2 module state changed (kStageRefreshLimit).
    std::atomic<u32> stage_updates{0};
    /// Adaptive (majority-mismatch) refreshes of this key (kMajorityRefreshLimit).
    std::atomic<u32> majority_updates{0};
    /// Hash of the dynamic state that keeps mismatching, and the draw counts on both sides.
    std::atomic<u64> miss_dynamic_hash{0};
    std::atomic<u64> miss_draws{0};
    std::atomic<u64> hit_draws{0};
};

struct TemplateSlot {
    std::atomic<u64> vs{0};
    std::atomic<u64> ps{0};
    std::atomic<u64> hs{0};
    std::atomic<u64> ds{0};
    std::atomic<u64> gs{0};
    std::array<std::atomic<const PublishedPipeline*>, kMaxTemplateVariants> variants{};
    std::atomic<u32> variant_count{0};
    std::atomic<u8> ambiguous{0};
    std::atomic<u8> overflowed{0};
    std::atomic<u8> has_material_variants{0};
    std::atomic<u8> used{0};
    u64 first_material_sig = 0; ///< written/read only under publish_mutex
};

struct EnvSlot {
    std::atomic<u64> seq{0};
    std::array<std::atomic<u64>, kPassEnvWords> words{};
};

struct ProgramFetchSlot {
    std::atomic<u64> pgm{0}; ///< 0: never used (a program address is non-zero when known)
    std::atomic<s32> sgpr{-1};
};

struct ProgramWitnessSlot {
    std::atomic<u64> pgm{0}; ///< 0: never used
    std::atomic<const ProgramWitness*> value{nullptr};
};

struct FetchWitnessSlot {
    std::atomic<u64> fetch_addr{0}; ///< 0: never used
    std::atomic<const FetchWitness*> value{nullptr};
};

struct Me {
    std::array<EntrySlot, kDirectorySlots> entries{};
    std::array<TemplateSlot, kTemplateSlots> templates{};
    /// The vertex programs' fetch-shader SGPR pairs: published once per program, read lock-free
    /// by the recording threads (the exact key and the candidate match need the fetch address).
    std::array<ProgramFetchSlot, kTemplateSlots> program_fetch{};
    /// Per-program format witnesses (the plan's formatted V#s) and the objects they point at.
    std::array<ProgramWitnessSlot, kTemplateSlots> program_witness{};
    std::vector<std::unique_ptr<ProgramWitness>> witness_storage;
    /// Per-fetch-shader attribute layouts and the objects they point at.
    std::array<FetchWitnessSlot, kTemplateSlots> fetch_witness{};
    std::vector<std::unique_ptr<FetchWitness>> fetch_witness_storage;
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
    std::atomic<u64> template_overflowed{0};
    std::atomic<u64> witness_miss{0};
    std::atomic<u64> witness_unresolved{0};
    /// Bumped on every change to what FindPipeline/FindCandidates answer: a new entry, an
    /// upgraded or refreshed variant, a new template candidate, ambiguity or overflow.
    std::atomic<u64> generation{0};
    std::atomic<bool> initialized{false};
};

Me& State() {
    static Me me;
    return me;
}

/// Finds the exact slot of `(vs, ps, hs, ds, gs, statics, fetch, motion, witness)` without taking
/// a lock; null when absent.
EntrySlot* FindEntrySlot(Me& me, u64 vs_pgm_addr, u64 ps_pgm_addr, u64 hs_pgm_addr,
                         u64 ds_pgm_addr, u64 gs_pgm_addr, u64 static_regs_hash,
                         u64 fetch_addr, bool motion_vectors, u64 witness,
                         u64 indirect_key = 0) noexcept {
    const u64 key_witness = WitnessKeyEnabled() ? witness : 0;
    const u64 key = KeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr, gs_pgm_addr,
                            static_regs_hash, fetch_addr, motion_vectors ? 1 : 0, key_witness,
                            indirect_key);
    u32 index = u32(key) & (kDirectorySlots - 1);
    for (u32 probe = 0; probe < kDirectorySlots;
         ++probe, index = (index + 1) & (kDirectorySlots - 1)) {
        EntrySlot& slot = me.entries[index];
        const u64 seen = slot.key.load(std::memory_order_acquire);
        if (seen == 0) {
            return nullptr;
        }
        if (seen == key + 1 && slot.vs.load(std::memory_order_relaxed) == vs_pgm_addr &&
            slot.ps.load(std::memory_order_relaxed) == ps_pgm_addr &&
            slot.hs.load(std::memory_order_relaxed) == hs_pgm_addr &&
            slot.ds.load(std::memory_order_relaxed) == ds_pgm_addr &&
            slot.gs.load(std::memory_order_relaxed) == gs_pgm_addr &&
            slot.statics.load(std::memory_order_relaxed) == static_regs_hash &&
            slot.fetch.load(std::memory_order_relaxed) == fetch_addr &&
            slot.witness.load(std::memory_order_relaxed) == key_witness &&
            slot.indirect_key.load(std::memory_order_relaxed) == indirect_key &&
            slot.motion.load(std::memory_order_relaxed) == (motion_vectors ? 1 : 0)) {
            return &slot;
        }
    }
    return nullptr;
}

/// Points every template variant that names `from` at `to` (the publication path and the
/// adaptive refresh must leave the template table coherent with the exact table).
void ReplaceTemplateVariant(Me& me, const PublishedPipeline& from,
                            const PublishedPipeline* to) noexcept {
    const u64 template_key = TemplateKeyHash(from.vs_pgm_addr, from.ps_pgm_addr, from.hs_pgm_addr,
                                             from.ds_pgm_addr, from.gs_pgm_addr);
    u32 at = u32(template_key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots;
         ++probe, at = (at + 1) & (kTemplateSlots - 1)) {
        TemplateSlot& tslot = me.templates[at];
        if (tslot.used.load(std::memory_order_relaxed) == 0) {
            return;
        }
        if (tslot.vs.load(std::memory_order_relaxed) != from.vs_pgm_addr ||
            tslot.ps.load(std::memory_order_relaxed) != from.ps_pgm_addr ||
            tslot.hs.load(std::memory_order_relaxed) != from.hs_pgm_addr ||
            tslot.ds.load(std::memory_order_relaxed) != from.ds_pgm_addr ||
            tslot.gs.load(std::memory_order_relaxed) != from.gs_pgm_addr) {
            continue;
        }
        const u32 count = tslot.variant_count.load(std::memory_order_acquire);
        for (u32 i = 0; i < count; ++i) {
            if (tslot.variants[i].load(std::memory_order_relaxed) == &from) {
                tslot.variants[i].store(to, std::memory_order_release);
            }
        }
        if (to != nullptr && MaterialSignature(*to) != tslot.first_material_sig) {
            tslot.has_material_variants.store(1, std::memory_order_release);
        }
        return;
    }
}

} // namespace

bool Enabled() noexcept;

bool WitnessKeyEnabled() noexcept {
    const int override_val = g_witness_key_override.load(std::memory_order_acquire);
    if (override_val >= 0) {
        return override_val != 0;
    }
    static std::atomic<uint64_t> cache{0};
    return Enabled() && bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_GAME_VK_DIRECT_WITNESS_KEY");
    });
}

void SetWitnessKeyForTest(int state) noexcept {
    g_witness_key_override.store(state, std::memory_order_release);
}

namespace {
std::atomic<int> g_clip_space_dual_override{-1};
} // namespace

bool ClipSpaceDualEnabled() noexcept {
    const int ov = g_clip_space_dual_override.load(std::memory_order_acquire);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return bb_env_on("BB_GAME_VK_DIRECT_CLIP_SPACE_DUAL") != 0;
    });
}

void SetClipSpaceDualForTest(int state) noexcept {
    g_clip_space_dual_override.store(state, std::memory_order_release);
}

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
    me.generation.fetch_add(1, std::memory_order_release);
    me.storage.clear();
    for (auto& slot : me.entries) {
        slot.value.store(nullptr, std::memory_order_release);
        slot.clip_variants[0].store(nullptr, std::memory_order_release);
        slot.clip_variants[1].store(nullptr, std::memory_order_release);
        slot.snapshot_updates.store(0, std::memory_order_release);
        slot.majority_updates.store(0, std::memory_order_release);
        slot.miss_dynamic_hash.store(0, std::memory_order_release);
        slot.miss_draws.store(0, std::memory_order_release);
        slot.hit_draws.store(0, std::memory_order_release);
        slot.fetch.store(0, std::memory_order_release);
        slot.witness.store(0, std::memory_order_release);
        slot.indirect_key.store(0, std::memory_order_release);
        slot.motion.store(0, std::memory_order_release);
        slot.key.store(0, std::memory_order_release);
    }
    for (auto& slot : me.program_fetch) {
        slot.sgpr.store(-1, std::memory_order_release);
        slot.pgm.store(0, std::memory_order_release);
    }
    for (auto& slot : me.program_witness) {
        slot.value.store(nullptr, std::memory_order_release);
        slot.pgm.store(0, std::memory_order_release);
    }
    me.witness_storage.clear();
    for (auto& slot : me.fetch_witness) {
        slot.value.store(nullptr, std::memory_order_release);
        slot.fetch_addr.store(0, std::memory_order_release);
    }
    me.fetch_witness_storage.clear();
    for (auto& slot : me.templates) {
        for (auto& variant : slot.variants) {
            variant.store(nullptr, std::memory_order_release);
        }
        slot.variant_count.store(0, std::memory_order_release);
        slot.overflowed.store(0, std::memory_order_release);
        slot.has_material_variants.store(0, std::memory_order_release);
        slot.used.store(0, std::memory_order_release);
        slot.ambiguous.store(0, std::memory_order_release);
        slot.first_material_sig = 0;
    }
}

void PublishPassEnv(const PassEnv& env) noexcept {
    std::array<u64, kPassEnvWords> words{};
    std::memcpy(words.data(), &env, sizeof(env));
    Me& me = State();
    EnvSlot& slot = me.env;
    // Unchanged environments are the common case (one publication per draw): compare the
    // payload against the committed one without taking the writer's mutex. The acquire fence
    // keeps the payload loads above the sequence re-check; a writer that starts after the
    // first read only has to publish once, and the existing payload matches again.
    const u64 s = slot.seq.load(std::memory_order_acquire);
    if (s != 0 && (s & 1) == 0) {
        bool same = true;
        for (u32 i = 0; i < kPassEnvWords; ++i) {
            if (slot.words[i].load(std::memory_order_relaxed) != words[i]) {
                same = false;
                break;
            }
        }
        if (same) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.seq.load(std::memory_order_relaxed) == s) {
                return;
            }
        }
    }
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

bool ReadPassEnvCached(u64& cached_seq, PassEnv& cached_env) noexcept {
    static std::atomic<u64> flag_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = flag_state.load(std::memory_order_relaxed);
    bool use_cache = false;
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        use_cache = (cur & 1ull) != 0ull;
    } else {
        use_cache = !bb_env_off("BB_PASS_ENV_CACHE");
        flag_state.store((u64(ep) << 32) | 2ull | (use_cache ? 1ull : 0ull),
                         std::memory_order_relaxed);
    }
    if (!use_cache) {
        cached_seq = 0;
        return ReadPassEnv(cached_env);
    }
    Me& me = State();
    if (!me.initialized.load(std::memory_order_acquire)) {
        cached_seq = 0;
        return false;
    }
    EnvSlot& slot = me.env;
    const u64 seq0 = slot.seq.load(std::memory_order_acquire);
    if (seq0 != 0 && (seq0 & 1u) == 0u && seq0 == cached_seq) {
        return true;
    }
    for (u32 attempt = 0; attempt < 64; ++attempt) {
        const u64 before = slot.seq.load(std::memory_order_acquire);
        if ((before & 1u) != 0u) {
            continue;
        }
        if (before == 0) {
            cached_seq = 0;
            return false;
        }
        std::array<u64, kPassEnvWords> words{};
        for (u32 i = 0; i < kPassEnvWords; ++i) {
            words[i] = slot.words[i].load(std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) == before) {
            std::memcpy(&cached_env, words.data(), sizeof(cached_env));
            cached_seq = before;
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

    // The exact directory first: one entry per (vs, ps, hs, ds, gs, static hash, fetch address,
    // motion, witness when BB_GAME_VK_DIRECT_WITNESS_KEY=1).
    // Only an object that is kept in `storage` may be named by the template table.
    const u64 key_witness = WitnessKeyEnabled() ? raw->witness : 0;
    const u64 raw_ind_key = PackIndirectPipelineKey(
        raw->is_indirect, raw->indirect_vertex_sgpr, raw->indirect_instance_sgpr);
    const u8 clip_space = SnapshotClipSpace(raw->snapshot);
    const bool dual_clip = ClipSpaceDualEnabled();
    const u64 key = KeyHash(raw->vs_pgm_addr, raw->ps_pgm_addr, raw->hs_pgm_addr, raw->ds_pgm_addr,
                            raw->gs_pgm_addr, raw->static_regs_hash, raw->fetch_addr,
                            raw->motion_vectors ? 1 : 0, key_witness, raw_ind_key);
    u32 index = u32(key) & (kDirectorySlots - 1);
    for (u32 probe = 0; probe < kDirectorySlots; ++probe, index = (index + 1) & (kDirectorySlots - 1)) {
        EntrySlot& slot = me.entries[index];
        const u64 seen = slot.key.load(std::memory_order_acquire);
        if (seen == 0) {
            slot.vs.store(raw->vs_pgm_addr, std::memory_order_relaxed);
            slot.ps.store(raw->ps_pgm_addr, std::memory_order_relaxed);
            slot.hs.store(raw->hs_pgm_addr, std::memory_order_relaxed);
            slot.ds.store(raw->ds_pgm_addr, std::memory_order_relaxed);
            slot.gs.store(raw->gs_pgm_addr, std::memory_order_relaxed);
            slot.statics.store(raw->static_regs_hash, std::memory_order_relaxed);
            slot.fetch.store(raw->fetch_addr, std::memory_order_relaxed);
            slot.witness.store(key_witness, std::memory_order_relaxed);
            slot.indirect_key.store(raw_ind_key, std::memory_order_relaxed);
            slot.motion.store(raw->motion_vectors ? 1 : 0, std::memory_order_relaxed);
            slot.value.store(raw, std::memory_order_relaxed);
            slot.clip_variants[clip_space].store(raw, std::memory_order_relaxed);
            slot.clip_variants[clip_space ^ 1u].store(nullptr, std::memory_order_relaxed);
            slot.snapshot_updates.store(0, std::memory_order_relaxed);
            slot.stage_updates.store(0, std::memory_order_relaxed);
            slot.majority_updates.store(0, std::memory_order_relaxed);
            slot.miss_dynamic_hash.store(0, std::memory_order_relaxed);
            slot.miss_draws.store(0, std::memory_order_relaxed);
            slot.hit_draws.store(0, std::memory_order_relaxed);
            me.storage.push_back(std::move(entry));
            slot.key.store(key + 1, std::memory_order_release);
            me.published.fetch_add(1, std::memory_order_relaxed);
            me.generation.fetch_add(1, std::memory_order_release);
            break;
        }
        if (seen == key + 1 && slot.vs.load(std::memory_order_relaxed) == raw->vs_pgm_addr &&
            slot.ps.load(std::memory_order_relaxed) == raw->ps_pgm_addr &&
            slot.hs.load(std::memory_order_relaxed) == raw->hs_pgm_addr &&
            slot.ds.load(std::memory_order_relaxed) == raw->ds_pgm_addr &&
            slot.gs.load(std::memory_order_relaxed) == raw->gs_pgm_addr &&
            slot.statics.load(std::memory_order_relaxed) == raw->static_regs_hash &&
            slot.fetch.load(std::memory_order_relaxed) == raw->fetch_addr &&
            slot.witness.load(std::memory_order_relaxed) == key_witness &&
            slot.indirect_key.load(std::memory_order_relaxed) == raw_ind_key &&
            slot.motion.load(std::memory_order_relaxed) == (raw->motion_vectors ? 1 : 0)) {
            const PublishedPipeline* const existing_primary =
                slot.value.load(std::memory_order_relaxed);
            const PublishedPipeline* const existing_clip =
                dual_clip ? slot.clip_variants[clip_space].load(std::memory_order_relaxed)
                          : existing_primary;
            // Dual clip_space slot: if the opposite clip_space was already published and this
            // clip_space slot is still empty, populate it alongside the existing variant without
            // clobbering the opposite snapshot, and also register it in TemplateSlot.
            if (dual_clip && existing_primary != nullptr && existing_primary->eligible &&
                raw->eligible && existing_clip == nullptr) {
                if (existing_primary->gpu_vb_rejected.load(std::memory_order_acquire)) {
                    raw->gpu_vb_rejected.store(true, std::memory_order_release);
                }
                if (existing_primary->twin_ready.load(std::memory_order_acquire) &&
                    existing_primary->pipeline == raw->pipeline) {
                    raw->twin_pipeline = existing_primary->twin_pipeline;
                    raw->twin_handle = existing_primary->twin_handle;
                    raw->twin_plan_id = existing_primary->twin_plan_id;
                    raw->twin_ready.store(true, std::memory_order_release);
                }
                me.storage.push_back(std::move(entry));
                slot.clip_variants[clip_space].store(raw, std::memory_order_release);
                me.generation.fetch_add(1, std::memory_order_release);
                break;
            }
            const PublishedPipeline* const existing =
                existing_clip != nullptr ? existing_clip : existing_primary;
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
            // A Ready module is a specialization of the draw state (the T#/S# classes, the
            // fetch/vertex state). The directory key names only the fixed-function half, so the
            // first publication of a key must not keep serving a later draw whose live path
            // selected another module: the witness checks the T#/S# spec keys, not every module
            // field. Follow the live module while the budget lasts; once it is spent the entry
            // stops flipping (a pair alternating forever stays on its last module).
            const bool stage_change =
                existing != nullptr && existing->eligible && raw->eligible &&
                existing->pipeline != nullptr && raw->pipeline != nullptr &&
                existing->pipeline->GetGraphicsKey().stage_hashes !=
                    raw->pipeline->GetGraphicsKey().stage_hashes &&
                slot.stage_updates.load(std::memory_order_relaxed) < kStageRefreshLimit;
            if (upgrade || refresh || stage_change) {
                if (refresh) {
                    slot.snapshot_updates.fetch_add(1, std::memory_order_release);
                }
                if (stage_change) {
                    slot.stage_updates.fetch_add(1, std::memory_order_release);
                }
                if (existing->gpu_vb_rejected.load(std::memory_order_acquire)) {
                    raw->gpu_vb_rejected.store(true, std::memory_order_release);
                }
                if (existing->twin_ready.load(std::memory_order_acquire) &&
                    existing->pipeline == raw->pipeline) {
                    raw->twin_pipeline = existing->twin_pipeline;
                    raw->twin_handle = existing->twin_handle;
                    raw->twin_plan_id = existing->twin_plan_id;
                    raw->twin_ready.store(true, std::memory_order_release);
                }
                // The old object stays alive in `storage` until Shutdown; no reader keeps a
                // stale copy.
                me.storage.push_back(std::move(entry));
                if (!dual_clip || existing == existing_primary) {
                    slot.value.store(raw, std::memory_order_release);
                }
                slot.clip_variants[clip_space].store(raw, std::memory_order_release);
                slot.majority_updates.store(0, std::memory_order_relaxed);
                slot.miss_dynamic_hash.store(0, std::memory_order_relaxed);
                slot.miss_draws.store(0, std::memory_order_relaxed);
                slot.hit_draws.store(0, std::memory_order_relaxed);
                ReplaceTemplateVariant(me, *existing, raw);
                me.generation.fetch_add(1, std::memory_order_release);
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
    const u64 raw_mat_sig = MaterialSignature(*raw);
    const u64 template_key = TemplateKeyHash(raw->vs_pgm_addr, raw->ps_pgm_addr, raw->hs_pgm_addr,
                                             raw->ds_pgm_addr, raw->gs_pgm_addr);
    u32 at = u32(template_key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, at = (at + 1) & (kTemplateSlots - 1)) {
        TemplateSlot& slot = me.templates[at];
        if (slot.used.load(std::memory_order_relaxed) == 0) {
            slot.vs.store(raw->vs_pgm_addr, std::memory_order_relaxed);
            slot.ps.store(raw->ps_pgm_addr, std::memory_order_relaxed);
            slot.hs.store(raw->hs_pgm_addr, std::memory_order_relaxed);
            slot.ds.store(raw->ds_pgm_addr, std::memory_order_relaxed);
            slot.gs.store(raw->gs_pgm_addr, std::memory_order_relaxed);
            slot.variants[0].store(raw, std::memory_order_relaxed);
            slot.variant_count.store(1, std::memory_order_release);
            slot.ambiguous.store(0, std::memory_order_relaxed);
            slot.overflowed.store(0, std::memory_order_relaxed);
            slot.first_material_sig = raw_mat_sig;
            slot.has_material_variants.store(0, std::memory_order_relaxed);
            slot.used.store(1, std::memory_order_release);
            me.template_count.fetch_add(1, std::memory_order_relaxed);
            me.generation.fetch_add(1, std::memory_order_release);
            return;
        }
        if (slot.vs.load(std::memory_order_relaxed) != raw->vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != raw->ps_pgm_addr ||
            slot.hs.load(std::memory_order_relaxed) != raw->hs_pgm_addr ||
            slot.ds.load(std::memory_order_relaxed) != raw->ds_pgm_addr ||
            slot.gs.load(std::memory_order_relaxed) != raw->gs_pgm_addr) {
            continue;
        }
        const u32 count = slot.variant_count.load(std::memory_order_acquire);
        for (u32 i = 0; i < count; ++i) {
            if (slot.variants[i].load(std::memory_order_relaxed) == raw) {
                return; // the exact key was already published; the new copy is dropped
            }
        }
        if (raw_mat_sig != slot.first_material_sig) {
            slot.has_material_variants.store(1, std::memory_order_release);
        }
        if (count < kMaxTemplateVariants) {
            slot.variants[count].store(raw, std::memory_order_relaxed);
            slot.variant_count.store(count + 1, std::memory_order_release);
            // Kept as a diagnostic (and for FindTemplate, which needs a unique answer).
            if (count >= 1 && slot.ambiguous.exchange(1, std::memory_order_relaxed) == 0) {
                me.ambiguous.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            // The event, not the pair: a pair that keeps overflowing must not count (or print)
            // once per publication.
            if (slot.overflowed.exchange(1, std::memory_order_acq_rel) == 0) {
                if (me.template_overflowed.fetch_add(1, std::memory_order_relaxed) == 0) {
                    std::printf(
                        "Game VK direct report: template table overflowed for vs %#llx ps %#llx "
                        "(more than %u static variants; the pair cannot be recorded)\n",
                        (unsigned long long)raw->vs_pgm_addr,
                        (unsigned long long)raw->ps_pgm_addr, kMaxTemplateVariants);
                }
            }
        }
        me.generation.fetch_add(1, std::memory_order_release);
        return;
    }
}

void PublishProgramFetch(u64 vs_pgm_addr, s32 fetch_sgpr_base) noexcept {
    if (vs_pgm_addr == 0) {
        return;
    }
    Me& me = State();
    const u64 key = Mix(0x4654454348534752ull, vs_pgm_addr); // "FTECHSGR"
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots;
         ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        ProgramFetchSlot& slot = me.program_fetch[index];
        const u64 seen = slot.pgm.load(std::memory_order_acquire);
        if (seen == 0) {
            std::scoped_lock lock{me.publish_mutex};
            // Re-check under the lock: two GPU-thread callers would otherwise both claim the
            // same free slot and the later store would hide the first.
            if (slot.pgm.load(std::memory_order_relaxed) == 0) {
                slot.sgpr.store(fetch_sgpr_base, std::memory_order_relaxed);
                slot.pgm.store(vs_pgm_addr, std::memory_order_release);
            }
            return;
        }
        if (seen == vs_pgm_addr) {
            slot.sgpr.store(fetch_sgpr_base, std::memory_order_relaxed);
            return;
        }
    }
}

s32 FindProgramFetch(u64 vs_pgm_addr) noexcept {
    if (vs_pgm_addr == 0) {
        return -1;
    }
    Me& me = State();
    const u64 key = Mix(0x4654454348534752ull, vs_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots;
         ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const ProgramFetchSlot& slot = me.program_fetch[index];
        const u64 seen = slot.pgm.load(std::memory_order_acquire);
        if (seen == 0) {
            return -1;
        }
        if (seen == vs_pgm_addr) {
            return slot.sgpr.load(std::memory_order_relaxed);
        }
    }
    return -1;
}

const PublishedPipeline* FindPipeline(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                      u64 static_regs_hash, u64 fetch_addr,
                                      bool motion_vectors, u64 hs_pgm_addr,
                                      u64 ds_pgm_addr, u64 gs_pgm_addr, u64 witness,
                                      u64 indirect_key, int preferred_clip_space) noexcept {
    Me& me = State();
    const u64 key_witness = WitnessKeyEnabled() ? witness : 0;
    const u64 key = KeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr, gs_pgm_addr,
                            static_regs_hash, fetch_addr, motion_vectors ? 1 : 0, key_witness,
                            indirect_key);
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
            slot.hs.load(std::memory_order_relaxed) == hs_pgm_addr &&
            slot.ds.load(std::memory_order_relaxed) == ds_pgm_addr &&
            slot.gs.load(std::memory_order_relaxed) == gs_pgm_addr &&
            slot.statics.load(std::memory_order_relaxed) == static_regs_hash &&
            slot.fetch.load(std::memory_order_relaxed) == fetch_addr &&
            slot.witness.load(std::memory_order_relaxed) == key_witness &&
            slot.indirect_key.load(std::memory_order_relaxed) == indirect_key &&
            slot.motion.load(std::memory_order_relaxed) == (motion_vectors ? 1 : 0)) {
            if (ClipSpaceDualEnabled() &&
                (preferred_clip_space == 0 || preferred_clip_space == 1)) {
                if (const PublishedPipeline* const cv =
                        slot.clip_variants[u32(preferred_clip_space)].load(
                            std::memory_order_acquire);
                    cv != nullptr) {
                    return cv;
                }
            }
            return slot.value.load(std::memory_order_acquire);
        }
    }
    return nullptr;
}

bool HasStableEntry(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 static_regs_hash,
                    u64 fetch_addr, u64 dynamic_base_hash, bool motion_vectors,
                    u64 hs_pgm_addr, u64 ds_pgm_addr, u64 gs_pgm_addr, u64 witness,
                    u64 indirect_key) noexcept {
    Me& me = State();
    const u64 key_witness = WitnessKeyEnabled() ? witness : 0;
    const u64 key = KeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr, gs_pgm_addr,
                            static_regs_hash, fetch_addr, motion_vectors ? 1 : 0, key_witness,
                            indirect_key);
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
            slot.hs.load(std::memory_order_relaxed) == hs_pgm_addr &&
            slot.ds.load(std::memory_order_relaxed) == ds_pgm_addr &&
            slot.gs.load(std::memory_order_relaxed) == gs_pgm_addr &&
            slot.statics.load(std::memory_order_relaxed) == static_regs_hash &&
            slot.fetch.load(std::memory_order_relaxed) == fetch_addr &&
            slot.witness.load(std::memory_order_relaxed) == key_witness &&
            slot.indirect_key.load(std::memory_order_relaxed) == indirect_key &&
            slot.motion.load(std::memory_order_relaxed) == (motion_vectors ? 1 : 0)) {
            const PublishedPipeline* const value = slot.value.load(std::memory_order_acquire);
            if (value == nullptr || !value->eligible) {
                return false;
            }
            if (ClipSpaceDualEnabled()) {
                const PublishedPipeline* const v0 =
                    slot.clip_variants[0].load(std::memory_order_acquire);
                const PublishedPipeline* const v1 =
                    slot.clip_variants[1].load(std::memory_order_acquire);
                if (v0 != nullptr && v0->eligible && v0->dynamic_base_hash == dynamic_base_hash) {
                    v0->use_hits.fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                if (v1 != nullptr && v1->eligible && v1->dynamic_base_hash == dynamic_base_hash) {
                    v1->use_hits.fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                if (v0 == nullptr || v1 == nullptr) {
                    return false;
                }
            }
            value->use_hits.fetch_add(1, std::memory_order_relaxed);
            return value->dynamic_base_hash == dynamic_base_hash ||
                   slot.snapshot_updates.load(std::memory_order_acquire) >=
                       kSnapshotRefreshLimit;
        }
    }
    return false;
}

const PublishedPipeline* FindTemplate(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                      u64 plain_static_hash, u64 hs_pgm_addr,
                                      u64 ds_pgm_addr, u64 gs_pgm_addr) noexcept {
    Me& me = State();
    const u64 key = TemplateKeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr,
                                    gs_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const TemplateSlot& slot = me.templates[index];
        if (slot.used.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }
        if (slot.vs.load(std::memory_order_relaxed) != vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != ps_pgm_addr ||
            slot.hs.load(std::memory_order_relaxed) != hs_pgm_addr ||
            slot.ds.load(std::memory_order_relaxed) != ds_pgm_addr ||
            slot.gs.load(std::memory_order_relaxed) != gs_pgm_addr) {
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

bool IsTemplateUnambiguous(u64 vs_pgm_addr, u64 ps_pgm_addr,
                           const PublishedPipeline* expected, u64 hs_pgm_addr,
                           u64 ds_pgm_addr, u64 gs_pgm_addr) noexcept {
    if (expected == nullptr || !expected->eligible) {
        return false;
    }
    Me& me = State();
    const u64 key = TemplateKeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr,
                                    gs_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const TemplateSlot& slot = me.templates[index];
        if (slot.used.load(std::memory_order_acquire) == 0) {
            return false;
        }
        if (slot.vs.load(std::memory_order_relaxed) != vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != ps_pgm_addr ||
            slot.hs.load(std::memory_order_relaxed) != hs_pgm_addr ||
            slot.ds.load(std::memory_order_relaxed) != ds_pgm_addr ||
            slot.gs.load(std::memory_order_relaxed) != gs_pgm_addr) {
            continue;
        }
        if (slot.ambiguous.load(std::memory_order_acquire) != 0 ||
            slot.overflowed.load(std::memory_order_acquire) != 0 ||
            slot.variant_count.load(std::memory_order_acquire) != 1) {
            return false;
        }
        return slot.variants[0].load(std::memory_order_acquire) == expected;
    }
    return false;
}

bool IsMaterialIndependent(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 hs_pgm_addr,
                           u64 ds_pgm_addr, u64 gs_pgm_addr) noexcept {
    Me& me = State();
    const u64 key = TemplateKeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr,
                                    gs_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const TemplateSlot& slot = me.templates[index];
        if (slot.used.load(std::memory_order_acquire) == 0) {
            return false;
        }
        if (slot.vs.load(std::memory_order_relaxed) != vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != ps_pgm_addr ||
            slot.hs.load(std::memory_order_relaxed) != hs_pgm_addr ||
            slot.ds.load(std::memory_order_relaxed) != ds_pgm_addr ||
            slot.gs.load(std::memory_order_relaxed) != gs_pgm_addr) {
            continue;
        }
        return slot.has_material_variants.load(std::memory_order_acquire) == 0;
    }
    return false;
}

u32 FindCandidates(u64 vs_pgm_addr, u64 ps_pgm_addr,
                   std::array<const PublishedPipeline*, kMaxTemplateVariants>& out,
                   u64 hs_pgm_addr, u64 ds_pgm_addr, u64 gs_pgm_addr) noexcept {
    Me& me = State();
    const u64 key = TemplateKeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr,
                                    gs_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const TemplateSlot& slot = me.templates[index];
        if (slot.used.load(std::memory_order_acquire) == 0) {
            return 0;
        }
        if (slot.vs.load(std::memory_order_relaxed) != vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != ps_pgm_addr ||
            slot.hs.load(std::memory_order_relaxed) != hs_pgm_addr ||
            slot.ds.load(std::memory_order_relaxed) != ds_pgm_addr ||
            slot.gs.load(std::memory_order_relaxed) != gs_pgm_addr) {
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

void NoteDynamicHit(const PublishedPipeline& entry, u32 draws) noexcept {
    if (draws == 0) {
        return;
    }
    entry.use_hits.fetch_add(draws, std::memory_order_relaxed);
    Me& me = State();
    EntrySlot* const slot =
        FindEntrySlot(me, entry.vs_pgm_addr, entry.ps_pgm_addr, entry.hs_pgm_addr,
                      entry.ds_pgm_addr, entry.gs_pgm_addr, entry.static_regs_hash,
                      entry.fetch_addr, entry.motion_vectors, entry.witness, PackIndirectPipelineKey(entry.is_indirect, entry.indirect_vertex_sgpr, entry.indirect_instance_sgpr));
    if (slot == nullptr) {
        return;
    }
    if (slot->value.load(std::memory_order_acquire) == &entry) {
        slot->hit_draws.fetch_add(draws, std::memory_order_relaxed);
    }
}

void NoteDynamicMismatch(const PublishedPipeline& entry, const Gcn::Regs& live_regs,
                         u64 live_dynamic_hash, u32 draws) noexcept {
    if (draws == 0 || !entry.eligible) {
        return;
    }
    Me& me = State();
    EntrySlot* const slot =
        FindEntrySlot(me, entry.vs_pgm_addr, entry.ps_pgm_addr, entry.hs_pgm_addr,
                      entry.ds_pgm_addr, entry.gs_pgm_addr, entry.static_regs_hash,
                      entry.fetch_addr, entry.motion_vectors, entry.witness, PackIndirectPipelineKey(entry.is_indirect, entry.indirect_vertex_sgpr, entry.indirect_instance_sgpr));
    if (slot == nullptr || slot->value.load(std::memory_order_acquire) != &entry ||
        slot->majority_updates.load(std::memory_order_relaxed) >= kMajorityRefreshLimit) {
        return;
    }
    // One GPU thread at a time mismatches, but atomics keep the counters well defined if an
    // inline fallback ever lands on another thread.
    if (slot->miss_dynamic_hash.load(std::memory_order_relaxed) == live_dynamic_hash) {
        slot->miss_draws.fetch_add(draws, std::memory_order_relaxed);
    } else {
        slot->miss_dynamic_hash.store(live_dynamic_hash, std::memory_order_relaxed);
        slot->miss_draws.store(draws, std::memory_order_relaxed);
    }
    const u64 miss = slot->miss_draws.load(std::memory_order_relaxed);
    if (miss < kMajorityMissDraws || miss <= slot->hit_draws.load(std::memory_order_relaxed)) {
        return;
    }
    std::scoped_lock lock{me.publish_mutex};
    if (slot->value.load(std::memory_order_acquire) != &entry ||
        slot->majority_updates.load(std::memory_order_relaxed) >= kMajorityRefreshLimit) {
        return;
    }
    auto copy = std::make_unique<PublishedPipeline>();
    copy->handle = entry.handle;
    copy->source_handle = entry.source_handle;
    copy->pipeline = entry.pipeline;
    copy->plan_id = entry.plan_id;
    copy->multistage = entry.multistage;
    copy->eligible = entry.eligible;
    copy->hw_vertex_input = entry.hw_vertex_input;
    copy->ineligible_flags = entry.ineligible_flags;
    copy->formats = entry.formats;
    copy->formats_hash = entry.formats_hash;
    copy->static_regs_hash = entry.static_regs_hash;
    copy->plain_static_hash = entry.plain_static_hash;
    copy->inherited_state_hash = HashInheritedPassState(live_regs);
    copy->prim_topology = entry.prim_topology;
    copy->vgt_shader_stages_en = entry.vgt_shader_stages_en;
    copy->vs_pgm_addr = entry.vs_pgm_addr;
    copy->ps_pgm_addr = entry.ps_pgm_addr;
    copy->hs_pgm_addr = entry.hs_pgm_addr;
    copy->ds_pgm_addr = entry.ds_pgm_addr;
    copy->gs_pgm_addr = entry.gs_pgm_addr;
    copy->fetch_addr = entry.fetch_addr;
    copy->fetch_sgpr_base = entry.fetch_sgpr_base;
    copy->fetch_vertex_offset_sgpr = entry.fetch_vertex_offset_sgpr;
    copy->fetch_instance_offset_sgpr = entry.fetch_instance_offset_sgpr;
    copy->fetch_spec_hash = entry.fetch_spec_hash;
    copy->fetch_attributes = entry.fetch_attributes;
    copy->witness = entry.witness;
    copy->witness_valid = entry.witness_valid;
    copy->vs_ready_spec_keys = entry.vs_ready_spec_keys;
    copy->ps_ready_spec_keys = entry.ps_ready_spec_keys;
    copy->motion_vectors = entry.motion_vectors;
    copy->scene_mip_bias = entry.scene_mip_bias;
    copy->write_masks = entry.write_masks;
    copy->use_hits.store(entry.use_hits.load(std::memory_order_relaxed),
                         std::memory_order_relaxed);
    copy->gpu_vb_rejected.store(entry.gpu_vb_rejected.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
    copy->vfetch_rejected.store(entry.vfetch_rejected.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
    copy->twin_unavailable.store(entry.twin_unavailable.load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
    if (entry.twin_ready.load(std::memory_order_acquire)) {
        copy->twin_pipeline = entry.twin_pipeline;
        copy->twin_handle = entry.twin_handle;
        copy->twin_plan_id = entry.twin_plan_id;
        copy->twin_ready.store(true, std::memory_order_release);
    }
    copy->dynamic_base_hash = live_dynamic_hash;
    CaptureRegSnapshot(live_regs, copy->snapshot);
    PublishedPipeline* const raw = copy.get();
    me.storage.push_back(std::move(copy));
    slot->value.store(raw, std::memory_order_release);
    ReplaceTemplateVariant(me, entry, raw);
    // The adaptive refresh replaces the exact entry and the template variant: a seed cache that
    // holds the previous pointer must notice on its next draw.
    me.generation.fetch_add(1, std::memory_order_release);
    slot->majority_updates.fetch_add(1, std::memory_order_relaxed);
    slot->miss_draws.store(0, std::memory_order_relaxed);
    slot->hit_draws.store(0, std::memory_order_relaxed);
    slot->miss_dynamic_hash.store(0, std::memory_order_relaxed);
}

DirectoryCounters GetDirectoryCounters() noexcept {
    Me& me = State();
    return {me.published.load(std::memory_order_relaxed),
            me.template_count.load(std::memory_order_relaxed),
            me.ambiguous.load(std::memory_order_relaxed),
            me.full.load(std::memory_order_relaxed),
            me.template_overflowed.load(std::memory_order_relaxed),
            me.witness_miss.load(std::memory_order_relaxed),
            me.witness_unresolved.load(std::memory_order_relaxed)};
}

void PublishProgramWitness(u64 pgm_addr, ProgramWitness witness) noexcept {
    if (pgm_addr == 0) {
        return;
    }
    Me& me = State();
    const u64 key = Mix(0x464D545749544E53ull, pgm_addr); // "FMTWITNS"
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots;
         ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        ProgramWitnessSlot& slot = me.program_witness[index];
        const u64 seen = slot.pgm.load(std::memory_order_acquire);
        if (seen == pgm_addr) {
            // The plan is a property of the program's code, so the first publication usually
            // wins. A publication that could not name the formats (a stage without a v2 plan)
            // must not pin that answer forever: a later valid plan replaces it, and readers that
            // still hold the old pointer finish on an object that stays alive until Shutdown.
            const ProgramWitness* const existing = slot.value.load(std::memory_order_acquire);
            if (existing == nullptr || existing->valid || !witness.valid) {
                return;
            }
            std::scoped_lock lock{me.publish_mutex};
            const ProgramWitness* const recheck = slot.value.load(std::memory_order_acquire);
            if (recheck == nullptr || recheck->valid || !witness.valid) {
                return;
            }
            auto owned = std::make_unique<ProgramWitness>(std::move(witness));
            slot.value.store(owned.get(), std::memory_order_release);
            me.witness_storage.push_back(std::move(owned));
            return;
        }
        if (seen != 0) {
            continue;
        }
        std::scoped_lock lock{me.publish_mutex};
        const u64 claimed = slot.pgm.load(std::memory_order_relaxed);
        if (claimed == pgm_addr) {
            return; // another publisher won the race with the same program
        }
        if (claimed != 0) {
            continue; // a colliding program claimed this slot first
        }
        auto owned = std::make_unique<ProgramWitness>(std::move(witness));
        const ProgramWitness* const raw = owned.get();
        me.witness_storage.push_back(std::move(owned));
        slot.value.store(raw, std::memory_order_relaxed);
        slot.pgm.store(pgm_addr, std::memory_order_release);
        return;
    }
}

const ProgramWitness* FindProgramWitness(u64 pgm_addr) noexcept {
    if (pgm_addr == 0) {
        return nullptr;
    }
    Me& me = State();
    const u64 key = Mix(0x464D545749544E53ull, pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots;
         ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const ProgramWitnessSlot& slot = me.program_witness[index];
        const u64 seen = slot.pgm.load(std::memory_order_acquire);
        if (seen == 0) {
            return nullptr;
        }
        if (seen == pgm_addr) {
            return slot.value.load(std::memory_order_acquire);
        }
    }
    return nullptr;
}

void PublishFetchWitness(u64 fetch_addr, FetchWitness witness) noexcept {
    if (fetch_addr == 0 || !witness.valid) {
        return;
    }
    Me& me = State();
    const u64 key = Mix(0x4645544348574954ull, fetch_addr); // "FETCHWIT"
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots;
         ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        FetchWitnessSlot& slot = me.fetch_witness[index];
        const u64 seen = slot.fetch_addr.load(std::memory_order_acquire);
        if (seen == fetch_addr) {
            return;
        }
        if (seen != 0) {
            continue;
        }
        std::scoped_lock lock{me.publish_mutex};
        const u64 claimed = slot.fetch_addr.load(std::memory_order_relaxed);
        if (claimed == fetch_addr) {
            return;
        }
        if (claimed != 0) {
            continue;
        }
        auto owned = std::make_unique<FetchWitness>(std::move(witness));
        const FetchWitness* const raw = owned.get();
        me.fetch_witness_storage.push_back(std::move(owned));
        slot.value.store(raw, std::memory_order_relaxed);
        slot.fetch_addr.store(fetch_addr, std::memory_order_release);
        return;
    }
}

const FetchWitness* FindFetchWitness(u64 fetch_addr) noexcept {
    if (fetch_addr == 0) {
        return nullptr;
    }
    Me& me = State();
    const u64 key = Mix(0x4645544348574954ull, fetch_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots;
         ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const FetchWitnessSlot& slot = me.fetch_witness[index];
        const u64 seen = slot.fetch_addr.load(std::memory_order_acquire);
        if (seen == 0) {
            return nullptr;
        }
        if (seen == fetch_addr) {
            return slot.value.load(std::memory_order_acquire);
        }
    }
    return nullptr;
}

void NoteWitnessMiss(bool resolved) noexcept {
    Me& me = State();
    (resolved ? me.witness_miss : me.witness_unresolved).fetch_add(1, std::memory_order_relaxed);
}

TemplatePair LookupTemplatePair(u64 vs_pgm_addr, u64 ps_pgm_addr, u32& variants,
                                u64 hs_pgm_addr, u64 ds_pgm_addr, u64 gs_pgm_addr) noexcept {
    variants = 0;
    Me& me = State();
    const u64 key = TemplateKeyHash(vs_pgm_addr, ps_pgm_addr, hs_pgm_addr, ds_pgm_addr,
                                    gs_pgm_addr);
    u32 index = u32(key) & (kTemplateSlots - 1);
    for (u32 probe = 0; probe < kTemplateSlots; ++probe, index = (index + 1) & (kTemplateSlots - 1)) {
        const TemplateSlot& slot = me.templates[index];
        if (slot.used.load(std::memory_order_acquire) == 0) {
            return TemplatePair::Unknown;
        }
        if (slot.vs.load(std::memory_order_relaxed) != vs_pgm_addr ||
            slot.ps.load(std::memory_order_relaxed) != ps_pgm_addr ||
            slot.hs.load(std::memory_order_relaxed) != hs_pgm_addr ||
            slot.ds.load(std::memory_order_relaxed) != ds_pgm_addr ||
            slot.gs.load(std::memory_order_relaxed) != gs_pgm_addr) {
            continue;
        }
        variants = slot.variant_count.load(std::memory_order_acquire);
        if (variants == 0) {
            // Shutdown clears the count before the slot's `used` flag; a used slot with no
            // variants answers nothing, not "known with zero".
            return TemplatePair::Unknown;
        }
        if (slot.overflowed.load(std::memory_order_acquire) != 0) {
            return TemplatePair::Overflowed;
        }
        if (variants > kMaxTemplateVariants) {
            return TemplatePair::Overflowed;
        }
        return variants > 1 ? TemplatePair::Ambiguous : TemplatePair::Known;
    }
    return TemplatePair::Unknown;
}

u64 DirectoryGeneration() noexcept {
    return State().generation.load(std::memory_order_acquire);
}

} // namespace Vulkan::GameVkDirect
