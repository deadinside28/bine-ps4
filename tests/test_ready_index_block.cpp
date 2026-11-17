// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_INDEX_BLOCK: the per-thread whole-stage index block. The question is whether a
// remembered block can outlive the mirror state it was taken at: the draw's table epoch and the
// mirror's generation are the two stamps this test moves under it. No GPU, no guest process.
#include <array>
#include <cstdio>

#include "render/v2_ready_index_block.h"

namespace {

int failures = 0;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

using Vulkan::V2Ready::ForgetIndexBlockForTest;
using Vulkan::V2Ready::IndexBlockAnswer;
using Vulkan::V2Ready::IndexBlockKey;
using Vulkan::V2Ready::IndexBlockResult;
using Vulkan::V2Ready::RecallIndexBlock;
using Vulkan::V2Ready::RememberIndexBlock;

} // namespace

int main() {
    using namespace Vulkan::V2Ready;

    ForgetIndexBlockForTest();

    constexpr u64 kPgm = 0x1234'5678'9abc'def0ull;
    const IndexBlockKey key{.flat_hash = 0x11, .table_hash = 0x22};
    IndexBlockAnswer remembered{};
    remembered.image = {0x0001'0002u, 0x0003'0004u, 0x0005'0006u, 0x0007'0008u};
    remembered.sampler = {0x0009'000Au, 0x000B'000Cu, 0x000D'000Eu, 0x000F'0010u};
    remembered.pushed = 6;
    remembered.fb_resolve = 1;
    remembered.fb_match = 0;
    remembered.fb_lookup = 1;
    remembered.entries = 8;
    remembered.scanned = 11;

    IndexBlockAnswer answer{};
    Check(RecallIndexBlock(kPgm, key, 7, 100, answer) == IndexBlockResult::Miss,
          "the block memo starts empty");

    RememberIndexBlock(kPgm, key, 7, 100, remembered);
    answer = {};
    Check(RecallIndexBlock(kPgm, key, 7, 100, answer) == IndexBlockResult::Hit,
          "a remembered block hits");
    Check(answer.image == remembered.image && answer.sampler == remembered.sampler,
          "a hit answers exactly the remembered words");
    Check(answer.pushed == 6 && answer.entries == 8 && answer.fb_lookup == 1,
          "a hit carries the counters a walk would have added");

    // Both stamps are the mirror state the indices were taken at: moving either is not a hit, and
    // the recall says which stamp moved so the caller's counters can tell the two apart.
    Check(RecallIndexBlock(kPgm, key, 8, 100, answer) == IndexBlockResult::StaleEpoch,
          "the table epoch is part of the hit");
    Check(RecallIndexBlock(kPgm, key, 7, 101, answer) == IndexBlockResult::StaleGeneration,
          "the mirror generation is part of the hit");

    // The stage variant and the words choose the entry: another module must not see this block.
    Check(RecallIndexBlock(kPgm ^ 1u, key, 7, 100, answer) == IndexBlockResult::Miss,
          "the stage module is part of the key");
    const IndexBlockKey other{.flat_hash = 0x11, .table_hash = 0x23};
    Check(RecallIndexBlock(kPgm, other, 7, 100, answer) == IndexBlockResult::Miss,
          "the table half is part of the key");
    const IndexBlockKey inline_other{.flat_hash = 0x12, .table_hash = 0x22};
    Check(RecallIndexBlock(kPgm, inline_other, 7, 100, answer) == IndexBlockResult::Miss,
          "the user-data half is part of the key");

    // A value that changed and changed back is the old value again: the memo answers it.
    Check(RecallIndexBlock(kPgm, key, 7, 100, answer) == IndexBlockResult::Hit,
          "an unchanged key still hits");

    ForgetIndexBlockForTest();
    Check(RecallIndexBlock(kPgm, key, 7, 100, answer) == IndexBlockResult::Miss,
          "forget clears this thread's blocks");

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS: ready index block\n");
    return 0;
}
