// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: per-GX-thread caches for BB_GAME_VK_DIRECT (T#/S# Ready registration and pipeline
// directory lookups). Owned by GameThreadCtx (no thread_local storage, no cross-thread locks).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>

#include "platform/ps4_core_api.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_directory.h"
#include "resources/ready_value_epoch.h"
#include "shader/abi_v2/ready.h"

namespace Vulkan::GameVkDirect {

namespace Detail {
[[nodiscard]] bool RecordCpuProfileEnabled() noexcept;
}

struct LookupProfile {
    bool Record(bool hit) const noexcept {
        if (enabled) {
            ++counts[hit];
        }
        return hit;
    }

    const bool enabled = Detail::RecordCpuProfileEnabled();
    mutable std::array<u64, 2> counts{};
};

struct DrawResCache;
struct StageResCache;

/// Per-GX-thread cache for Ready T# and S# registration (BB_GAME_VK_DIRECT_RES_CACHE).
/// Keyed by sharp dwords + specialization key + usage/flags, validated against the table/
/// invalidation/bindless epochs and (for tagged render-target images) that image's write generation.
struct ResCache {
    ResCache() noexcept;
    ~ResCache() noexcept;
    ResCache(const ResCache&) = delete;
    ResCache& operator=(const ResCache&) = delete;
    static constexpr u32 kImageSets = 1024;
    static constexpr u32 kImageWays = 2;
    static constexpr u32 kSamplerSets = 256;
    static constexpr u32 kSamplerWays = 2;
    static constexpr u32 kMaxImageTag = 1u << 16;

    struct Epoch {
        u32 table_epoch = 0;
        u64 invalidation_epoch = 0;
        u64 release_epoch = 0;

        bool operator==(const Epoch& o) const noexcept = default;
    };

    struct ImageKey {
        std::array<u32, 8> dwords{};
        u32 spec_key = 0;
        u16 usage = 0;
        u8 bindless_kind = 0;
        bool force_degamma = false;

        bool operator==(const ImageKey& o) const noexcept {
            return spec_key == o.spec_key && usage == o.usage &&
                   bindless_kind == o.bindless_kind && force_degamma == o.force_degamma &&
                   dwords == o.dwords;
        }
    };

    struct ImageEntry {
        ImageKey key{};
        Epoch epoch{};
        u64 image_gen = 0;
        u64 required_seq = 0;
        u32 image_tag = 0;
        u16 table_slot = 0xFFFFu;
        u8 lru = 0;
        bool valid = false;
        bool is_null = false;
    };

    struct SamplerKey {
        std::array<u32, 4> raw4{};
        u32 spec_key = 0;
        u32 sampler_edits = 0;
        u16 usage = 0;
        bool apply_scene_mip_bias = false;

        bool operator==(const SamplerKey& o) const noexcept {
            return spec_key == o.spec_key && sampler_edits == o.sampler_edits &&
                   usage == o.usage && apply_scene_mip_bias == o.apply_scene_mip_bias &&
                   raw4 == o.raw4;
        }
    };

    struct SamplerEntry {
        SamplerKey key{};
        Epoch epoch{};
        u64 required_seq = 0;
        u16 table_slot = 0xFFFFu;
        u8 lru = 0;
        bool valid = false;
    };

    std::array<std::array<ImageEntry, kImageWays>, kImageSets> images{};
    std::array<std::array<SamplerEntry, kSamplerWays>, kSamplerSets> samplers{};

    static u64 Mix64(u64 h, u64 v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }

    static u32 ImageSet(const ImageKey& key) noexcept {
        u64 h = 0xcbf29ce484222325ull;
        for (const u32 w : key.dwords) {
            h = Mix64(h, w);
        }
        h = Mix64(h, u64(key.usage) | (u64(key.force_degamma ? 1u : 0u) << 16));
        return u32(h ^ (h >> 32)) & (kImageSets - 1u);
    }

    static u32 SamplerSet(const SamplerKey& key) noexcept {
        u64 h = 0xcbf29ce484222325ull;
        for (const u32 w : key.raw4) {
            h = Mix64(h, w);
        }
        h = Mix64(h, u64(key.sampler_edits) | (u64(key.usage) << 32) |
                         (u64(key.apply_scene_mip_bias ? 1u : 0u) << 48));
        return u32(h ^ (h >> 32)) & (kSamplerSets - 1u);
    }

    [[nodiscard]] bool LookupImage(const ImageKey& key, const Epoch& current_epoch,
                                   u64& out_required_seq, bool& out_is_null,
                                   u32* out_image_tag = nullptr,
                                   u64* out_image_gen = nullptr,
                                   u16* out_table_slot = nullptr) noexcept {
        auto& set = images[ImageSet(key)];
        for (u32 w = 0; w < kImageWays; ++w) {
            ImageEntry& entry = set[w];
            if (!entry.valid || !(entry.epoch == current_epoch) || !(entry.key == key)) {
                continue;
            }
            if (entry.image_tag != 0) {
                if (entry.image_tag > kMaxImageTag ||
                    BbResources::ReadyValues::ImageWriteGen(entry.image_tag) != entry.image_gen) {
                    continue;
                }
            }
            entry.lru = 1;
            set[1u - w].lru = 0;
            out_required_seq = entry.required_seq;
            out_is_null = entry.is_null;
            if (out_image_tag != nullptr) {
                *out_image_tag = entry.image_tag;
            }
            if (out_image_gen != nullptr) {
                *out_image_gen = entry.image_gen;
            }
            if (out_table_slot != nullptr) {
                *out_table_slot = entry.table_slot;
            }
            return res_lookup.Record(true);
        }
        return res_lookup.Record(false);
    }

    [[nodiscard]] bool LookupImageSpec(const ImageKey& key, const Epoch& current_epoch,
                                       u32& out_spec_key, u8& out_bindless_kind,
                                       bool& out_is_null) noexcept {
        auto& set = images[ImageSet(key)];
        for (u32 w = 0; w < kImageWays; ++w) {
            ImageEntry& entry = set[w];
            if (!entry.valid || !(entry.epoch == current_epoch) ||
                entry.key.usage != key.usage || entry.key.force_degamma != key.force_degamma ||
                entry.key.dwords != key.dwords) {
                continue;
            }
            if (entry.image_tag != 0) {
                if (entry.image_tag > kMaxImageTag ||
                    BbResources::ReadyValues::ImageWriteGen(entry.image_tag) != entry.image_gen) {
                    continue;
                }
            }
            entry.lru = 1;
            set[1u - w].lru = 0;
            out_spec_key = entry.key.spec_key;
            out_bindless_kind = entry.key.bindless_kind;
            out_is_null = entry.is_null;
            return res_lookup.Record(true);
        }
        return res_lookup.Record(false);
    }

    void StoreImage(const ImageKey& key, const Epoch& epoch, u32 image_tag, u64 image_gen,
                    u64 required_seq, bool is_null, u16 table_slot = 0xFFFFu) noexcept {
        if (image_tag > kMaxImageTag) {
            return;
        }
        auto& set = images[ImageSet(key)];
        u32 target = (!set[0].valid || set[0].lru == 0) ? 0u : 1u;
        for (u32 w = 0; w < kImageWays; ++w) {
            if (set[w].valid && set[w].key == key) {
                target = w;
                break;
            }
        }
        ImageEntry& entry = set[target];
        entry.key = key;
        entry.epoch = epoch;
        entry.image_tag = image_tag;
        entry.image_gen = image_gen;
        entry.required_seq = required_seq;
        entry.table_slot = table_slot;
        entry.is_null = is_null;
        entry.lru = 1;
        set[1u - target].lru = 0;
        entry.valid = true;
    }

    [[nodiscard]] bool LookupSampler(const SamplerKey& key, const Epoch& current_epoch,
                                     u64& out_required_seq,
                                     u16* out_table_slot = nullptr) noexcept {
        auto& set = samplers[SamplerSet(key)];
        for (u32 w = 0; w < kSamplerWays; ++w) {
            SamplerEntry& entry = set[w];
            if (!entry.valid || !(entry.epoch == current_epoch) || !(entry.key == key)) {
                continue;
            }
            entry.lru = 1;
            set[1u - w].lru = 0;
            out_required_seq = entry.required_seq;
            if (out_table_slot != nullptr) {
                *out_table_slot = entry.table_slot;
            }
            return res_lookup.Record(true);
        }
        return res_lookup.Record(false);
    }

    [[nodiscard]] bool LookupSamplerSpec(const SamplerKey& key, const Epoch& current_epoch,
                                         u32& out_spec_key) noexcept {
        auto& set = samplers[SamplerSet(key)];
        for (u32 w = 0; w < kSamplerWays; ++w) {
            SamplerEntry& entry = set[w];
            if (!entry.valid || !(entry.epoch == current_epoch) ||
                entry.key.sampler_edits != key.sampler_edits || entry.key.usage != key.usage ||
                entry.key.apply_scene_mip_bias != key.apply_scene_mip_bias ||
                entry.key.raw4 != key.raw4) {
                continue;
            }
            entry.lru = 1;
            set[1u - w].lru = 0;
            out_spec_key = entry.key.spec_key;
            return res_lookup.Record(true);
        }
        return res_lookup.Record(false);
    }

    void StoreSampler(const SamplerKey& key, const Epoch& epoch, u64 required_seq,
                      u16 table_slot = 0xFFFFu) noexcept {
        auto& set = samplers[SamplerSet(key)];
        u32 target = (!set[0].valid || set[0].lru == 0) ? 0u : 1u;
        for (u32 w = 0; w < kSamplerWays; ++w) {
            if (set[w].valid && set[w].key == key) {
                target = w;
                break;
            }
        }
        SamplerEntry& entry = set[target];
        entry.key = key;
        entry.epoch = epoch;
        entry.required_seq = required_seq;
        entry.table_slot = table_slot;
        entry.lru = 1;
        set[1u - target].lru = 0;
        entry.valid = true;
    }

    LookupProfile res_lookup;
    std::unique_ptr<DrawResCache> draw_res_cache;
    std::unique_ptr<StageResCache> stage_res_cache;
};

/// Per-GX-thread memo for pipeline directory lookups (BB_GAME_VK_DIRECT_PIPE_MEMO).
/// Invalidated whenever DirectoryGeneration() advances.
struct PipeMemo {
    static constexpr u32 kExactSlots = 16;
    static constexpr u32 kCandidateSlots = 16;

    struct ExactKey {
        u64 vs = 0;
        u64 ps = 0;
        u64 hs = 0;
        u64 ds = 0;
        u64 gs = 0;
        u64 static_hash = 0;
        u64 fetch_addr = 0;
        u64 formats_hash = 0;
        u64 witness = 0;
        bool motion = false;
        u64 indirect_key = 0;
        u8 clip_space = 0;

        bool operator==(const ExactKey& o) const noexcept {
            return vs == o.vs && ps == o.ps && hs == o.hs && ds == o.ds && gs == o.gs &&
                   static_hash == o.static_hash && fetch_addr == o.fetch_addr &&
                   formats_hash == o.formats_hash && witness == o.witness &&
                   motion == o.motion && indirect_key == o.indirect_key &&
                   clip_space == o.clip_space;
        }
    };

    struct ExactEntry {
        ExactKey key{};
        u64 directory_generation = 0;
        const PublishedPipeline* pub = nullptr;
        bool valid = false;
    };

    struct CandidatesEntry {
        u64 vs = 0;
        u64 ps = 0;
        u64 hs = 0;
        u64 ds = 0;
        u64 gs = 0;
        u64 directory_generation = 0;
        u32 count = 0;
        bool valid = false;
        std::array<const PublishedPipeline*, kMaxTemplateVariants> candidates{};
    };

    std::array<ExactEntry, kExactSlots> exact{};
    std::array<CandidatesEntry, kCandidateSlots> candidates{};

    static u32 ExactSlot(const ExactKey& key) noexcept {
        u64 h = ResCache::Mix64(key.vs, key.ps);
        h = ResCache::Mix64(h, key.hs);
        h = ResCache::Mix64(h, key.ds);
        h = ResCache::Mix64(h, key.gs);
        h = ResCache::Mix64(h, key.static_hash);
        h = ResCache::Mix64(h, key.fetch_addr);
        h = ResCache::Mix64(h, key.formats_hash ^ (key.motion ? 1ull : 0ull) ^
                                   (u64(key.clip_space) << 1));
        if (key.witness != 0) {
            h = ResCache::Mix64(h, key.witness);
        }
        if (key.indirect_key != 0) {
            h = ResCache::Mix64(h, key.indirect_key);
        }
        return u32(h ^ (h >> 32)) & (kExactSlots - 1u);
    }

    static u32 CandidateSlot(u64 vs, u64 ps, u64 hs = 0, u64 ds = 0, u64 gs = 0) noexcept {
        u64 h = ResCache::Mix64(vs, ps);
        h = ResCache::Mix64(h, hs);
        h = ResCache::Mix64(h, ds);
        h = ResCache::Mix64(h, gs);
        return u32(h ^ (h >> 32)) & (kCandidateSlots - 1u);
    }

    [[nodiscard]] bool LookupExact(const ExactKey& key, u64 dir_gen,
                                   const PublishedPipeline*& out_pub) const noexcept {
        const ExactEntry& entry = exact[ExactSlot(key)];
        if (!entry.valid || entry.directory_generation != dir_gen || !(entry.key == key)) {
            return pipe_lookup.Record(false);
        }
        out_pub = entry.pub;
        return pipe_lookup.Record(true);
    }

    void StoreExact(const ExactKey& key, u64 dir_gen, const PublishedPipeline* pub) noexcept {
        ExactEntry& entry = exact[ExactSlot(key)];
        entry.key = key;
        entry.directory_generation = dir_gen;
        entry.pub = pub;
        entry.valid = true;
    }

    [[nodiscard]] bool LookupCandidates(
        u64 vs, u64 ps, u64 hs, u64 ds, u64 gs, u64 dir_gen,
        std::array<const PublishedPipeline*, kMaxTemplateVariants>& out_candidates,
        u32& out_count) const noexcept {
        const CandidatesEntry& entry = candidates[CandidateSlot(vs, ps, hs, ds, gs)];
        if (!entry.valid || entry.directory_generation != dir_gen || entry.vs != vs ||
            entry.ps != ps || entry.hs != hs || entry.ds != ds || entry.gs != gs) {
            return pipe_lookup.Record(false);
        }
        out_count = entry.count;
        if (entry.count != 0) {
            std::copy_n(entry.candidates.begin(), entry.count, out_candidates.begin());
        }
        return pipe_lookup.Record(true);
    }

    void StoreCandidates(
        u64 vs, u64 ps, u64 hs, u64 ds, u64 gs, u64 dir_gen,
        const std::array<const PublishedPipeline*, kMaxTemplateVariants>& in_candidates,
        u32 count) noexcept {
        CandidatesEntry& entry = candidates[CandidateSlot(vs, ps, hs, ds, gs)];
        entry.vs = vs;
        entry.ps = ps;
        entry.hs = hs;
        entry.ds = ds;
        entry.gs = gs;
        entry.directory_generation = dir_gen;
        entry.count = std::min(count, kMaxTemplateVariants);
        if (entry.count != 0) {
            std::copy_n(in_candidates.begin(), entry.count, entry.candidates.begin());
        }
        entry.valid = true;
    }

    LookupProfile pipe_lookup;
};

/// Tagged render-target image dependencies recorded during RegisterDrawReadyResources.
/// If any tracked tag's ImageWriteGen advances, a cached draw entry must re-register.
struct DrawResTags {
    static constexpr u32 kMaxTags = 16;
    std::array<u32, kMaxTags> tags;
    std::array<u64, kMaxTags> gens;
    u8 count = 0;
    bool overflow = false;

    DrawResTags() noexcept : count(0), overflow(false) {}

    void Clear() noexcept {
        count = 0;
        overflow = false;
    }

    void Add(u32 tag, u64 gen) noexcept {
        if (tag == 0 || overflow) {
            return;
        }
        if (tag > ResCache::kMaxImageTag) {
            overflow = true;
            return;
        }
        for (u8 i = 0; i < count; ++i) {
            if (tags[i] == tag) {
                return;
            }
        }
        if (count >= kMaxTags) {
            overflow = true;
            return;
        }
        tags[count] = tag;
        gens[count] = gen;
        ++count;
    }

    [[nodiscard]] bool StillValid() const noexcept {
        if (overflow) {
            return false;
        }
        for (u8 i = 0; i < count; ++i) {
            if (BbResources::ReadyValues::ImageWriteGen(tags[i]) != gens[i]) {
                return false;
            }
        }
        return true;
    }
};

/// Small per-thread memo mapping (vs, ps, hs, ds, gs, fetch_addr) -> witness pointers so
/// DrawCache can compute `material_hash` before probing its 2048-entry table without calling
/// FindProgramWitness / FindFetchWitness on every draw.
struct WitnessMemo {
    static constexpr u32 kSets = 512;
    static constexpr u32 kWays = 4;

    struct Entry {
        bool valid = false;
        u8 lru = 0;
        u64 directory_generation = 0;
        u64 vs = 0;
        u64 ps = 0;
        u64 hs = 0;
        u64 ds = 0;
        u64 gs = 0;
        u64 fetch_addr = 0;
        const ProgramWitness* vs_witness = nullptr;
        const ProgramWitness* ps_witness = nullptr;
        const ProgramWitness* hs_witness = nullptr;
        const ProgramWitness* ds_witness = nullptr;
        const ProgramWitness* gs_witness = nullptr;
        const FetchWitness* fetch_witness = nullptr;
    };

    std::array<std::array<Entry, kWays>, kSets> sets{};

    static u32 SetIndex(u64 vs, u64 ps, u64 hs, u64 ds, u64 gs, u64 fetch_addr) noexcept {
        u64 h = ResCache::Mix64(vs, ps);
        h = ResCache::Mix64(h, hs ^ ds ^ gs);
        h = ResCache::Mix64(h, fetch_addr);
        return u32(h ^ (h >> 32)) & (kSets - 1u);
    }

    [[nodiscard]] const Entry* Lookup(u64 vs, u64 ps, u64 hs, u64 ds, u64 gs,
                                      u64 fetch_addr, u64 dir_gen) noexcept {
        auto& set = sets[SetIndex(vs, ps, hs, ds, gs, fetch_addr)];
        for (u32 w = 0; w < kWays; ++w) {
            Entry& e = set[w];
            if (e.valid && e.directory_generation == dir_gen && e.vs == vs && e.ps == ps &&
                e.hs == hs && e.ds == ds && e.gs == gs && e.fetch_addr == fetch_addr) {
                const u8 old_lru = e.lru;
                for (u32 i = 0; i < kWays; ++i) {
                    if (set[i].lru > old_lru) {
                        --set[i].lru;
                    }
                }
                e.lru = kWays - 1;
                return &e;
            }
        }
        return nullptr;
    }

    void Store(u64 vs, u64 ps, u64 hs, u64 ds, u64 gs, u64 fetch_addr, u64 dir_gen,
               const ProgramWitness* vs_w, const ProgramWitness* ps_w,
               const ProgramWitness* hs_w, const ProgramWitness* ds_w,
               const ProgramWitness* gs_w, const FetchWitness* fetch_w) noexcept {
        auto& set = sets[SetIndex(vs, ps, hs, ds, gs, fetch_addr)];
        u32 target = 0;
        bool found = false;
        for (u32 w = 0; w < kWays; ++w) {
            if (set[w].valid && set[w].vs == vs && set[w].ps == ps && set[w].hs == hs &&
                set[w].ds == ds && set[w].gs == gs && set[w].fetch_addr == fetch_addr) {
                target = w;
                found = true;
                break;
            }
        }
        if (!found) {
            for (u32 w = 0; w < kWays; ++w) {
                if (!set[w].valid || set[w].lru == 0) {
                    target = w;
                    break;
                }
            }
        }
        Entry& e = set[target];
        const u8 old_lru = e.valid ? e.lru : 0;
        e.directory_generation = dir_gen;
        e.vs = vs;
        e.ps = ps;
        e.hs = hs;
        e.ds = ds;
        e.gs = gs;
        e.fetch_addr = fetch_addr;
        e.vs_witness = vs_w;
        e.ps_witness = ps_w;
        e.hs_witness = hs_w;
        e.ds_witness = ds_w;
        e.gs_witness = gs_w;
        e.fetch_witness = fetch_w;
        for (u32 i = 0; i < kWays; ++i) {
            if (i != target && set[i].lru > old_lru) {
                --set[i].lru;
            }
        }
        e.lru = kWays - 1;
        e.valid = true;
    }
};

/// Per-draw Ready table slots collected during RegisterDrawReadyResources for HostPrep.
struct HostRowIndices {
    std::array<u16, 16> images{};
    std::array<u16, 16> samplers{};
    std::array<u16, 8> ps_images_ext{};
    std::array<u16, 8> ps_samplers_ext{};
    std::array<std::array<u16, Shader::AbiV2::ReadyAuxStageImages>,
               Shader::AbiV2::ReadyAuxStageCount>
        aux_images{};
    std::array<std::array<u16, Shader::AbiV2::ReadyAuxStageSamplers>,
               Shader::AbiV2::ReadyAuxStageCount>
        aux_samplers{};
    bool has_pending = false;
    bool ordinal_overflow = false;
    bool has_storage_image = false;

    HostRowIndices() noexcept {
        images.fill(0xFFFFu);
        samplers.fill(0xFFFFu);
        ps_images_ext.fill(0xFFFFu);
        ps_samplers_ext.fill(0xFFFFu);
        for (auto& a : aux_images) {
            a.fill(0xFFFFu);
        }
        for (auto& a : aux_samplers) {
            a.fill(0xFFFFu);
        }
    }

    [[nodiscard]] bool CanHostPrep(bool allow_ord8 = false) const noexcept {
        return !has_pending && !has_storage_image && (allow_ord8 || !ordinal_overflow);
    }

    [[nodiscard]] bool CanCacheInDrawCache() const noexcept {
        return !has_pending;
    }
};

/// Per-GX-thread draw/material cache (BB_GAME_VK_DIRECT_DRAW_CACHE).
/// Keyed by (vs, ps, hs, ds, gs, fetch_addr, material_hash, motion, self_contained,
/// scene_mip_bias_active), where `material_hash` covers ONLY the descriptors read by
/// WitnessCheck / RegisterDrawReadyResources (fetch V# word3, formatted buffer V# word3, and
/// Ready T#/S# dwords), ignoring per-object CB/VB pointers in user data.
/// For Path B, static register compatibility is verified per-hit via SnapshotMatchesWrittenStatics
/// instead of a monotonic version counter, so entries survive across chunks, submissions, and
/// temporary static register toggles.
struct DrawCache {
    static constexpr u32 kSets = 1024;
    static constexpr u32 kWays = 8;
    static constexpr u32 kCompactSets = 256;
    static constexpr u32 kCompactWays = 4;

    struct Key {
        u64 vs = 0;
        u64 ps = 0;
        u64 hs = 0;
        u64 ds = 0;
        u64 gs = 0;
        u64 fetch_addr = 0;
        u64 material_hash = 0;
        u8 motion_class = 0;
        bool motion_draw = false;
        bool instanced = false;
        bool self_contained = false;
        bool scene_mip_bias_active = false;
    };

    struct Entry {
        bool valid = false;
        u8 lru = 0;
        u8 effective_motion_class = 0;
        Key key{};
        u64 stream_serial = 0;
        u64 static_regs_version = 0;
        u64 directory_generation = 0;
        ResCache::Epoch res_epoch{};
        DrawResTags res_tags{};
        HostRowIndices host_indices{};
        CachedPrepRowTemplate prep_template{};
        const PublishedPipeline* pub = nullptr;
        PipelineRenderingFormats formats{};
        u64 draw_ready_req_seq = 0;
        u32 verify_images = 0;
        u32 verify_samplers = 0;
        u64 verify_res_key_hash = 0;
        u64 dynamic_hash = 0;
        u64 dynamic_version = 0;
        u64 dynamic_serial = 0;
        u32 entry_generation = 0;
        UdDependencyMasks ud_masks{};
    };

    WitnessMemo witness_memo{};
    u32 num_sets = kSets;
    u32 num_ways = kWays;
    std::vector<Entry> entries{};

    explicit DrawCache(bool compact = false)
        : num_sets(compact ? kCompactSets : kSets), num_ways(compact ? kCompactWays : kWays),
          entries(std::size_t(num_sets) * num_ways) {}

    [[nodiscard]] std::span<Entry> SetAt(u32 set) noexcept {
        return {entries.data() + std::size_t(set) * num_ways, num_ways};
    }

    static u32 SetIndex(const Key& key, u32 sets_count = kSets) noexcept {
        u64 h = ResCache::Mix64(key.vs, key.ps);
        h = ResCache::Mix64(h, key.hs ^ key.ds ^ key.gs);
        h = ResCache::Mix64(h, key.fetch_addr);
        h = ResCache::Mix64(h, key.material_hash);
        return u32(h ^ (h >> 32)) & (sets_count - 1u);
    }

    static bool KeysEqual(const Key& a, const Key& b) noexcept {
        return a.material_hash == b.material_hash && a.vs == b.vs && a.ps == b.ps &&
               a.fetch_addr == b.fetch_addr && a.hs == b.hs && a.ds == b.ds && a.gs == b.gs &&
               a.motion_class == b.motion_class && a.motion_draw == b.motion_draw &&
               a.instanced == b.instanced && a.self_contained == b.self_contained &&
               a.scene_mip_bias_active == b.scene_mip_bias_active;
    }
};

/// Per-GX-thread 64-entry (16 sets x 4 ways) material resource cache for
/// `RegisterDrawReadyResources` (`BB_GAME_VK_MAT_RES_CACHE`).
/// Skips `FindProgramWitness`, `WitnessResourceWords`, `V2BindTables::Resolve`, `IsMappedFast`,
/// and per-T#/S# `ResCache::LookupImage`/`LookupSampler` when the same `(PublishedPipeline,
/// masked VS/PS UserData)` material repeats while `ResCache::Epoch`, `DrawResTags`, and external
/// SRT `ChunkEpoch` stamps still hold.
struct DrawResCache {
    static constexpr u32 kSets = 128;
    static constexpr u32 kWays = 4;
    static constexpr u32 kWitnessSlots = 128;

    struct WitnessPtrEntry {
        const PublishedPipeline* entry = nullptr;
        const ProgramWitness* vs_witness = nullptr;
        const ProgramWitness* ps_witness = nullptr;
        bool valid = false;
    };

    struct Entry {
        const PublishedPipeline* entry = nullptr;
        u16 vs_ud_mask = 0;
        u16 ps_ud_mask = 0;
        std::array<u32, 16> vs_ud_vals{};
        std::array<u32, 16> ps_ud_vals{};
        u8 srt_count = 0;
        std::array<u64, 8> srt_va{};
        std::array<u32, 8> srt_size{};
        std::array<u64, 8> srt_stamp{};
        ResCache::Epoch epoch{};
        DrawResTags res_tags{};
        HostRowIndices host_indices{};
        u64 required_seq = 0;
        bool has_host_indices = false;
        bool valid = false;
        u8 lru = 0;
    };

    std::array<WitnessPtrEntry, kWitnessSlots> witness_ptrs{};
    std::array<std::array<Entry, kWays>, kSets> sets{};

    [[nodiscard]] static u32 WitnessSlot(const PublishedPipeline* entry) noexcept {
        const u64 p = reinterpret_cast<uintptr_t>(entry);
        return u32((p >> 6) ^ (p >> 14)) & (kWitnessSlots - 1u);
    }

    [[nodiscard]] bool LookupWitnessPtrs(const PublishedPipeline* entry,
                                         const ProgramWitness*& out_vs,
                                         const ProgramWitness*& out_ps) const noexcept {
        const auto& s = witness_ptrs[WitnessSlot(entry)];
        if (s.valid && s.entry == entry) {
            out_vs = s.vs_witness;
            out_ps = s.ps_witness;
            return true;
        }
        return false;
    }

    void StoreWitnessPtrs(const PublishedPipeline* entry, const ProgramWitness* vs_w,
                          const ProgramWitness* ps_w) noexcept {
        auto& s = witness_ptrs[WitnessSlot(entry)];
        s.entry = entry;
        s.vs_witness = vs_w;
        s.ps_witness = ps_w;
        s.valid = true;
    }

    [[nodiscard]] static u32 SetIndex(const PublishedPipeline* entry, u16 vs_mask, u16 ps_mask,
                                      std::span<const u32> vs_ud,
                                      std::span<const u32> ps_ud) noexcept {
        u64 h = reinterpret_cast<uintptr_t>(entry);
        u32 vm = vs_mask;
        while (vm != 0u) {
            const u32 slot = u32(std::countr_zero(vm));
            vm &= vm - 1u;
            h = ResCache::Mix64(h, slot < vs_ud.size() ? vs_ud[slot] : 0u);
        }
        u32 pm = ps_mask;
        while (pm != 0u) {
            const u32 slot = u32(std::countr_zero(pm));
            pm &= pm - 1u;
            h = ResCache::Mix64(h, slot < ps_ud.size() ? ps_ud[slot] : 0u);
        }
        return u32(h ^ (h >> 32)) & (kSets - 1u);
    }

    [[nodiscard]] static bool MaskedUdEqual(u16 mask, const std::array<u32, 16>& cached,
                                            std::span<const u32> live) noexcept {
        u32 m = mask;
        while (m != 0u) {
            const u32 slot = u32(std::countr_zero(m));
            m &= m - 1u;
            const u32 lv = slot < live.size() ? live[slot] : 0u;
            if (cached[slot] != lv) {
                return false;
            }
        }
        return true;
    }
};

/// Per-GX-thread per-stage (VS/PS) Ready resource cache (BB_GAME_VK_STAGE_RES_REUSE).
/// Heap-owned inside ResCache (0 bytes in PT_TLS). Reuses RegisterOneStageResources results
/// for an unchanged stage (e.g. PS material changed while VS geometry/resources stayed the same).
struct StageResCache {
    static constexpr u32 kSets = 64;
    static constexpr u32 kWays = 2;
    static constexpr u32 kMaxSpecKeys = 16;

    struct Entry {
        const ProgramWitness* witness = nullptr;
        u16 ud_mask = 0;
        u8 spec_key_count = 0;
        u8 srt_count = 0;
        std::array<u32, 16> ud_vals{};
        std::array<u32, kMaxSpecKeys> spec_keys{};
        std::array<u64, 8> srt_va{};
        std::array<u32, 8> srt_size{};
        std::array<u64, 8> srt_stamp{};
        ResCache::Epoch epoch{};
        DrawResTags res_tags{};
        std::array<u16, 16> host_images{};
        std::array<u16, 16> host_samplers{};
        u16 host_image_mask = 0;
        u16 host_sampler_mask = 0;
        u64 required_seq = 0;
        u32 images = 0;
        u32 samplers = 0;
        bool has_host_indices = false;
        bool has_storage_image = false;
        bool ordinal_overflow = false;
        bool valid = false;
        u8 lru = 0;
    };

    // Index 0 = VS, index 1 = PS.
    std::array<std::array<std::array<Entry, kWays>, kSets>, 2> stages{};

    [[nodiscard]] static u32 SetIndex(const ProgramWitness* witness, u16 ud_mask,
                                      std::span<const u32> ud,
                                      std::span<const u32> spec_keys) noexcept {
        u64 h = reinterpret_cast<uintptr_t>(witness);
        u32 m = ud_mask;
        while (m != 0u) {
            const u32 slot = u32(std::countr_zero(m));
            m &= m - 1u;
            h = ResCache::Mix64(h, slot < ud.size() ? ud[slot] : 0u);
        }
        for (const u32 k : spec_keys) {
            h = ResCache::Mix64(h, k);
        }
        return u32(h ^ (h >> 32)) & (kSets - 1u);
    }

    [[nodiscard]] static bool SpecKeysEqual(u8 count, const std::array<u32, kMaxSpecKeys>& cached,
                                            std::span<const u32> live) noexcept {
        if (count != live.size()) {
            return false;
        }
        for (u8 i = 0; i < count; ++i) {
            if (cached[i] != live[i]) {
                return false;
            }
        }
        return true;
    }
};

inline ResCache::ResCache() noexcept = default;
inline ResCache::~ResCache() noexcept = default;

} // namespace Vulkan::GameVkDirect
