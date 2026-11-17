// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_INDEX_ON_WORKERS: the worker-built T#/S# index block. The block is only a cache of
// the mirror's answer, so its packing must be byte-for-byte what the recording walk writes, and
// its two stamps must be the only way it is trusted. No GPU and no guest process.
#include <array>
#include <cstdio>
#include <cstring>

#include "render/v2_ready_index_block.h"
#include "resources/ready_bindless_index.h"
#include "shader/abi_v2/ready.h"

namespace {

int failures = 0;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

using Vulkan::V2Ready::IndexBlock;
using Vulkan::V2Ready::IndexBlockUsable;
using Vulkan::V2Ready::IndexGeneration;
using Vulkan::V2Ready::IndexNoEntry;
using Vulkan::V2Ready::IndexPerStage;
using Vulkan::V2Ready::IndexWords;
using Vulkan::V2Ready::NoteImageIndex;
using Vulkan::V2Ready::NoteSamplerIndex;
using Vulkan::V2Ready::PutIndex;
using Vulkan::V2Ready::ResetBindlessIndexForTest;

u32 Entry(const std::array<u32, IndexWords>& words, u32 entry) {
    return (words[entry / 2u] >> ((entry % 2u) * 16u)) & 0xFFFFu;
}

} // namespace

int main() {
    static_assert(IndexWords == Shader::AbiV2::ReadyIndexWords);
    static_assert(IndexPerStage * 2u == 2u * IndexWords);
    static_assert(sizeof(IndexBlock::image) == sizeof(Shader::AbiV2::ReadyPushData::image_index));
    static_assert(sizeof(IndexBlock::sampler) ==
                  sizeof(Shader::AbiV2::ReadyPushData::sampler_index));

    IndexBlock block;
    block.ClearEntries();
    bool all_no_entry = true;
    for (u32 i = 0; i < 2u * IndexWords; ++i) {
        all_no_entry = all_no_entry && Entry(block.image, i) == IndexNoEntry &&
                       Entry(block.sampler, i) == IndexNoEntry;
    }
    Check(all_no_entry, "ClearEntries leaves every image and sampler entry ReadyNoIndex");

    // The packing the walk uses: entry / 2 word, (entry % 2) * 16 shift, an u16 mask. Fragment
    // entries are 0..7, vertex 8..15; samplers keep the same split in their own array.
    PutIndex(block.image, 0, 0x1234);
    PutIndex(block.image, 1, 0x5678);
    PutIndex(block.image, IndexPerStage, 0x9ABC);
    PutIndex(block.sampler, 7, 0xDEF0);
    Check(block.image[0] == 0x56781234u, "entries 0 and 1 share word 0, fragment low half");
    Check(block.image[IndexPerStage / 2u] == 0xFFFF9ABCu,
          "vertex entry 0 is word 4, low half, the other half stays ReadyNoIndex");
    Check(Entry(block.sampler, 7) == 0xDEF0u, "sampler ordinal 7 keeps its own array");
    Check(Entry(block.sampler, 6) == IndexNoEntry, "a neighbouring sampler entry is untouched");
    // A second write at the same ordinal replaces the u16 and leaves its neighbour alone.
    PutIndex(block.image, 1, 0x0001);
    Check(Entry(block.image, 0) == 0x1234u && Entry(block.image, 1) == 0x0001u,
          "PutIndex replaces one entry, not the word");
    // Past the block: ignored, and it cannot wrap into entry 0.
    PutIndex(block.image, 2u * IndexWords, 0xBAD0);
    PutIndex(block.image, 2u * IndexWords + 1u, 0xBAD1);
    Check(Entry(block.image, 0) == 0x1234u, "an ordinal past the block is ignored");

    // The guard: both stamps and the worker's validity bit. The generation is the mirror's write
    // counter, read before the lookups; the epoch is the table the lookups ran under.
    block.valid = true;
    block.epoch = 7;
    block.generation = 100;
    Check(IndexBlockUsable(block, 7, 100), "the stamps the lookups ran under are usable");
    Check(!IndexBlockUsable(block, 8, 100), "a table epoch change drops the block");
    Check(!IndexBlockUsable(block, 7, 101), "a mirror write drops the block");
    block.valid = false;
    Check(!IndexBlockUsable(block, 7, 100), "a block the worker did not build is never used");

    // Copying the fields into the real push block is what RecordReadyBindings does: the words
    // land where the module reads members 12..19 / 20..27.
    Shader::AbiV2::ReadyPushData push;
    block.valid = true;
    block.epoch = 7;
    block.generation = 100;
    push.table_epoch = block.epoch;
    push.image_index = block.image;
    push.sampler_index = block.sampler;
    Check(std::memcmp(push.image_index.data(), block.image.data(), sizeof(block.image)) == 0,
          "the image half copies into the push block unchanged");
    Check(std::memcmp(push.sampler_index.data(), block.sampler.data(), sizeof(block.sampler)) == 0,
          "the sampler half copies into the push block unchanged");

    // The mirror's generation is the block's validity stamp. The admission path re-registers the
    // images it already knows on most draws: the same answer must not move the generation, or no
    // block survives admission; a different answer must.
    ResetBindlessIndexForTest();
    std::array<u32, 8> tsharp{};
    tsharp[0] = 0x12345000;
    tsharp[3] = 0x00000123;
    const VideoCore::ImageId image{7};
    NoteImageIndex(tsharp, 0x11, 5, 3, image);
    const u64 after_first = IndexGeneration();
    NoteImageIndex(tsharp, 0x11, 5, 3, image);
    Check(IndexGeneration() == after_first,
          "an unchanged image registration does not move the generation");
    NoteImageIndex(tsharp, 0x11, 6, 3, image);
    Check(IndexGeneration() != after_first, "a new bindless index moves the generation");
    const u64 after_change = IndexGeneration();
    std::array<u32, 4> ssharp{};
    ssharp[0] = 0x00ABCDEF;
    NoteSamplerIndex(ssharp, 0x22, 9, 3);
    Check(IndexGeneration() != after_change, "a new sampler entry moves the generation");
    const u64 after_sampler = IndexGeneration();
    NoteSamplerIndex(ssharp, 0x22, 9, 3);
    Check(IndexGeneration() == after_sampler,
          "an unchanged sampler registration does not move the generation");
    ResetBindlessIndexForTest();

    if (failures != 0) {
        std::printf("%d ready index block checks failed\n", failures);
        return 1;
    }
    std::printf("ready index block: all checks passed\n");
    return 0;
}
