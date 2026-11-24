// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: per-GX-thread caches for BB_GAME_VK_DIRECT (T#/S# Ready registration and pipeline
// directory lookups). Owned by GameThreadCtx (no thread_local storage, no cross-thread locks).
#pragma once

#include <algorithm>
#include <array>
#include <cstring>

#include "common/types.h"
#include "render/game_vk_directory.h"
#include "resources/ready_value_epoch.h"

namespace Vulkan::GameVkDirect {

/// Per-GX-thread cache for Ready T# and S# registration (BB_GAME_VK_DIRECT_RES_CACHE).
/// Keyed by sharp dwords + specialization key + usage/flags, validated against the table/
/// invalidation/bindless epochs and (for tagged render-target images) that image's write generation.
struct ResCache {
    static constexpr u32 kImageSlots = 1024;
    static constexpr u32 kSamplerSlots = 256;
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
        u8 usage = 0;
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
        bool valid = false;
        bool is_null = false;
    };

    struct SamplerKey {
        std::array<u32, 4> raw4{};
        u32 spec_key = 0;
        u32 sampler_edits = 0;
        u8 usage = 0;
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
        bool valid = false;
    };

    std::array<ImageEntry, kImageSlots> images{};
    std::array<SamplerEntry, kSamplerSlots> samplers{};

    static u64 Mix64(u64 h, u64 v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }

    static u32 ImageSlot(const ImageKey& key) noexcept {
        u64 h = 0xcbf29ce484222325ull;
        for (const u32 w : key.dwords) {
            h = Mix64(h, w);
        }
        h = Mix64(h, u64(key.usage) | (u64(key.force_degamma ? 1u : 0u) << 8));
        return u32(h ^ (h >> 32)) & (kImageSlots - 1u);
    }

    static u32 SamplerSlot(const SamplerKey& key) noexcept {
        u64 h = 0xcbf29ce484222325ull;
        for (const u32 w : key.raw4) {
            h = Mix64(h, w);
        }
        h = Mix64(h, u64(key.sampler_edits) | (u64(key.usage) << 32) |
                         (u64(key.apply_scene_mip_bias ? 1u : 0u) << 40));
        return u32(h ^ (h >> 32)) & (kSamplerSlots - 1u);
    }

    [[nodiscard]] bool LookupImage(const ImageKey& key, const Epoch& current_epoch,
                                   u64& out_required_seq, bool& out_is_null,
                                   u16* out_table_slot = nullptr) const noexcept {
        const ImageEntry& entry = images[ImageSlot(key)];
        if (!entry.valid || !(entry.epoch == current_epoch) || !(entry.key == key)) {
            return false;
        }
        if (entry.image_tag != 0) {
            if (entry.image_tag > kMaxImageTag ||
                BbResources::ReadyValues::ImageWriteGen(entry.image_tag) != entry.image_gen) {
                return false;
            }
        }
        out_required_seq = entry.required_seq;
        out_is_null = entry.is_null;
        if (out_table_slot != nullptr) {
            *out_table_slot = entry.table_slot;
        }
        return true;
    }

    [[nodiscard]] bool LookupImageSpec(const ImageKey& key, const Epoch& current_epoch,
                                       u32& out_spec_key, u8& out_bindless_kind,
                                       bool& out_is_null) const noexcept {
        const ImageEntry& entry = images[ImageSlot(key)];
        if (!entry.valid || !(entry.epoch == current_epoch) ||
            entry.key.usage != key.usage || entry.key.force_degamma != key.force_degamma ||
            entry.key.dwords != key.dwords) {
            return false;
        }
        if (entry.image_tag != 0) {
            if (entry.image_tag > kMaxImageTag ||
                BbResources::ReadyValues::ImageWriteGen(entry.image_tag) != entry.image_gen) {
                return false;
            }
        }
        out_spec_key = entry.key.spec_key;
        out_bindless_kind = entry.key.bindless_kind;
        out_is_null = entry.is_null;
        return true;
    }

    void StoreImage(const ImageKey& key, const Epoch& epoch, u32 image_tag, u64 image_gen,
                    u64 required_seq, bool is_null, u16 table_slot = 0xFFFFu) noexcept {
        if (image_tag > kMaxImageTag) {
            return;
        }
        ImageEntry& entry = images[ImageSlot(key)];
        entry.key = key;
        entry.epoch = epoch;
        entry.image_tag = image_tag;
        entry.image_gen = image_gen;
        entry.required_seq = required_seq;
        entry.table_slot = table_slot;
        entry.is_null = is_null;
        entry.valid = true;
    }

    [[nodiscard]] bool LookupSampler(const SamplerKey& key, const Epoch& current_epoch,
                                     u64& out_required_seq,
                                     u16* out_table_slot = nullptr) const noexcept {
        const SamplerEntry& entry = samplers[SamplerSlot(key)];
        if (!entry.valid || !(entry.epoch == current_epoch) || !(entry.key == key)) {
            return false;
        }
        out_required_seq = entry.required_seq;
        if (out_table_slot != nullptr) {
            *out_table_slot = entry.table_slot;
        }
        return true;
    }

    [[nodiscard]] bool LookupSamplerSpec(const SamplerKey& key, const Epoch& current_epoch,
                                         u32& out_spec_key) const noexcept {
        const SamplerEntry& entry = samplers[SamplerSlot(key)];
        if (!entry.valid || !(entry.epoch == current_epoch) ||
            entry.key.sampler_edits != key.sampler_edits || entry.key.usage != key.usage ||
            entry.key.apply_scene_mip_bias != key.apply_scene_mip_bias ||
            entry.key.raw4 != key.raw4) {
            return false;
        }
        out_spec_key = entry.key.spec_key;
        return true;
    }

    void StoreSampler(const SamplerKey& key, const Epoch& epoch, u64 required_seq,
                      u16 table_slot = 0xFFFFu) noexcept {
        SamplerEntry& entry = samplers[SamplerSlot(key)];
        entry.key = key;
        entry.epoch = epoch;
        entry.required_seq = required_seq;
        entry.table_slot = table_slot;
        entry.valid = true;
    }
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

        bool operator==(const ExactKey& o) const noexcept {
            return vs == o.vs && ps == o.ps && hs == o.hs && ds == o.ds && gs == o.gs &&
                   static_hash == o.static_hash && fetch_addr == o.fetch_addr &&
                   formats_hash == o.formats_hash && witness == o.witness &&
                   motion == o.motion;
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
        h = ResCache::Mix64(h, key.formats_hash ^ (key.motion ? 1ull : 0ull));
        if (key.witness != 0) {
            h = ResCache::Mix64(h, key.witness);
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
            return false;
        }
        out_pub = entry.pub;
        return true;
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
            return false;
        }
        out_count = entry.count;
        if (entry.count != 0) {
            std::copy_n(entry.candidates.begin(), entry.count, out_candidates.begin());
        }
        return true;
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
};

} // namespace Vulkan::GameVkDirect
