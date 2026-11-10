// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine BB_V2_MATERIAL_MEMO: a v2 fragment stage's whole bindless image/sampler bundle, keyed by
// the material descriptor table's identity (the SRT pointer SGPRs and their ChunkEpoch) instead
// of the resolved T#/S# words. A material table loaded once is read on every draw that names it;
// the cache lets a hit copy the bindless indices and skip every table read and texture-cache
// lookup of the stage. The entry is only a hint: the binder rechecks the images' own state and
// the key, so a stale entry falls back to the normal path.
#pragma once

#include <array>
#include <span>

#include "common/types.h"
#include "render/v2_bind_tables.h"
#include "shader/abi_v2/bindless.h"
#include "textures/types.h"

namespace Vulkan {

/// One sampled image of a cached bundle: the raw image the T# resolved to and the image bound
/// after the depth association of a stencil view (both ids as the binder uses them).
struct V2MaterialImage {
    VideoCore::ImageId raw_id{};
    VideoCore::ImageId image_id{};
};

/// The bundle of one stage at one material table state: the complete set-1 push block and the
/// images whose side effects (LRU touch, bound flag, bound-image list) a replay reproduces.
struct V2MaterialBundleEntry {
    u64 pgm_hash = 0;
    u64 flat_hash = 0;  ///< the masked user-data words the image/sampler descriptors read
    u64 chunk_hash = 0; ///< the ChunkEpoch digests of their guest tables (table descriptors)
    u64 state_sig = 0;  ///< per-draw sampler/image state: bias, anisotropy, upscaler, border
    u64 wide_generation = 0;
    u64 release_epoch = 0;
    u64 border_base = 0; ///< Regs().ta_bc_base: the cached samplers' border-colour table
    u64 last_use = 0;
    u16 num_images = 0;
    u16 num_samplers = 0;
    bool valid = false;
    Shader::AbiV2::BindlessPushData push{};
    std::array<V2MaterialImage, Shader::AbiV2::BindlessMaxStageImages> images{};
};

/// Fixed-size, 2-way set-associative per-stage cache (512 sets, 1024 entries: a scene's material
/// tables, not only the previous frame's). It belongs to one DrawBindingContext (heap-allocated
/// there), never to a thread: two preparation workers must not share entries without a lock.
class V2MaterialBundleCache {
public:
    static constexpr u32 Sets = 512;
    static constexpr u32 Ways = 2;

    /// The entry matching the key exactly, or null. A hit takes a new use serial.
    [[nodiscard]] V2MaterialBundleEntry* Find(u64 bucket, u64 pgm_hash, u64 flat_hash,
                                              u64 chunk_hash, u64 state_sig, u64 wide_generation,
                                              u64 release_epoch, u64 border_base);
    /// A fresh entry in the bucket: an invalid way first, else the least recently used one.
    [[nodiscard]] V2MaterialBundleEntry& Insert(u64 bucket);

private:
    std::array<std::array<V2MaterialBundleEntry, Ways>, Sets> sets{};
    u64 serial = 0;
};

/// The material identity a bucket is chosen from: program and the user-data words its image and
/// sampler descriptors read. The table digest and the per-draw state stay out, so a table rewrite
/// or a bias change replaces the entry instead of leaving it in another bucket.
[[nodiscard]] inline u64 MaterialBucket(u64 pgm_hash, u64 flat_hash) {
    return pgm_hash ^ (flat_hash * 0x9E3779B97F4A7C15ull);
}

/// The flat-word half of the key. False when a masked word is past the stage's user data (the
/// descriptor would not be readable, so the bundle must not be cached).
[[nodiscard]] bool MaterialFlatHash(u64 pgm_hash, u16 mask, std::span<const u32> flat, u64& out);

/// The guest-table half: one ChunkEpoch digest per table-pointer root. False when chunk tracking
/// is off, the range is not covered or trapped (a CPU store there would be invisible), or a
/// pointer/offset is unusable; the caller then leaves the draw to the normal resolver.
[[nodiscard]] bool MaterialChunkHash(u16 table_mask, const u32* table_min, const u32* table_max,
                                     std::span<const u32> flat, u64& out);

/// The same table half, preferring stage A's snapshot of the roots: when every root of
/// `table_mask` is covered by `staged`, the bytes are hashed directly from the packet's copy
/// (BB_V2_STAGEA_TABLES). That copy is what the draw saw, so the hash is valid even while the
/// constant engine rewrites the ring, and no ChunkEpoch trap walk is needed. A root outside the
/// snapshot falls back to MaterialChunkHash. `table_mask == 0` (all descriptor words inline) is
/// valid: the flat hash already covers them.
[[nodiscard]] bool MaterialStagedOrChunkHash(u16 table_mask, const u32* table_min,
                                             const u32* table_max, std::span<const u32> flat,
                                             std::span<const V2BindTables::StagedTable> staged,
                                             u64& out);

} // namespace Vulkan
