// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY_INDEX_MEMO: the per-thread memo in front of the draw's T#/S# index derivation. The
// question is whether a remembered index can outlive the mirror entry it was taken from: the
// mirror's generation and the table epoch are the two stamps this test moves under it. No GPU and
// no guest process.
#include <array>
#include <cstdio>

#include "resources/ready_bindless_index.h"
#include "resources/ready_index_memo.h"

namespace {

int failures = 0;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

using Vulkan::V2Ready::IndexAnswer;
using Vulkan::V2Ready::IndexMemoResult;
using Vulkan::V2Ready::RecallImageIndex;
using Vulkan::V2Ready::RecallSamplerIndex;
using Vulkan::V2Ready::RememberImageIndex;
using Vulkan::V2Ready::RememberSamplerIndex;

constexpr u32 kNoIndex = 0xFFFFu;

} // namespace

int main() {
    using namespace Vulkan::V2Ready;

    std::array<u32, 8> tsharp{};
    tsharp[0] = 0x12345000;
    tsharp[1] = 0x00000001;
    tsharp[3] = 0xA00B0001;
    const std::array<u32, 4> ssharp{0x00440000, 0x00440004, 0x00440008, 0xA00C0001};

    ResetBindlessIndexForTest();
    ForgetIndexMemoForTest();

    IndexAnswer answer{};
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::Miss,
          "the image memo starts empty");

    RememberImageIndex(tsharp, 0, false, 1, IndexGeneration(), IndexAnswer{true, 0x11, 42});
    answer = {};
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::Hit,
          "a remembered image answer hits");
    Check(answer.matched && answer.spec_key == 0x11 && answer.index == 42,
          "a hit answers exactly what was remembered");

    // The plan bits are part of the key: one T# asked for another specialization is another value.
    Check(RecallImageIndex(tsharp, 1, false, 1, answer) == IndexMemoResult::Miss,
          "the usage is part of the image key");
    Check(RecallImageIndex(tsharp, 0, true, 1, answer) == IndexMemoResult::Miss,
          "force_degamma is part of the image key");
    // A bucket collision is a miss, not a wrong hit.
    std::array<u32, 8> other = tsharp;
    other[3] ^= 0x1;
    Check(RecallImageIndex(other, 0, false, 1, answer) == IndexMemoResult::Miss,
          "another T# is another value");

    // A mirror write (a republish, a new registration) stales the remembered index.
    const u64 before = IndexGeneration();
    NoteImageIndex(tsharp, 0x11, 77, 1, VideoCore::ImageId{3});
    Check(IndexGeneration() != before, "a mirror insert bumps its generation");
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::IndexStale,
          "a mirror write stales the remembered index");
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::IndexStale,
          "the stale answer stays stale, it is never reused");
    // The caller re-reads the mirror and remembers the new answer under the current generation.
    RememberImageIndex(tsharp, 0, false, 1, IndexGeneration(), IndexAnswer{true, 0x11, 77});
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::Hit &&
              answer.index == 77,
          "the re-read index is remembered");

    // The table epoch is the other stamp: an index published under another epoch is not used.
    Check(RecallImageIndex(tsharp, 0, false, 2, answer) == IndexMemoResult::IndexStale,
          "another epoch stales the remembered index");

    // The derivation alone carries no mirror answer: it survives an epoch and a generation change.
    const std::array<u32, 8> invalid{1, 2, 3, 4, 5, 6, 7, 8};
    RememberImageIndex(invalid, 0, false, 1, IndexGeneration(), IndexAnswer{false, 0, kNoIndex});
    NoteImageIndex(tsharp, 0x11, 78, 1, VideoCore::ImageId{4});
    answer = {};
    Check(RecallImageIndex(invalid, 0, false, 9, answer) == IndexMemoResult::Hit &&
              !answer.matched && answer.index == kNoIndex,
          "a remembered non-match is a pure answer");

    // A matched value the mirror had no entry for is remembered as such; the entry's later
    // registration bumps the generation and the memo re-reads instead of keeping "no index".
    std::array<u32, 8> late = tsharp;
    late[0] += 0x100;
    RememberImageIndex(late, 0, false, 1, IndexGeneration(), IndexAnswer{true, 0x12, kNoIndex});
    Check(RecallImageIndex(late, 0, false, 1, answer) == IndexMemoResult::Hit &&
              answer.index == kNoIndex,
          "no index yet is a remembered answer");
    NoteImageIndex(late, 0x12, 90, 1, VideoCore::ImageId{5});
    Check(RecallImageIndex(late, 0, false, 1, answer) == IndexMemoResult::IndexStale,
          "the late registration stales the remembered 'no index'");

    // The sampler half answers the same way.
    Check(RecallSamplerIndex(ssharp, 0, 0, 1, answer) == IndexMemoResult::Miss,
          "the sampler memo starts empty");
    RememberSamplerIndex(ssharp, 0, 2, 1, IndexGeneration(), IndexAnswer{true, 0x21, 7});
    Check(RecallSamplerIndex(ssharp, 0, 2, 1, answer) == IndexMemoResult::Hit &&
              answer.index == 7,
          "a remembered sampler answer hits");
    Check(RecallSamplerIndex(ssharp, 0, 3, 1, answer) == IndexMemoResult::Miss,
          "sampler_edits are part of the sampler key");
    NoteSamplerIndex(ssharp, 0x21, 8, 1);
    Check(RecallSamplerIndex(ssharp, 0, 2, 1, answer) == IndexMemoResult::IndexStale,
          "a sampler mirror write stales the remembered index");

    // An image the table drops takes its mirror entries with it, so the memo must re-read.
    RememberImageIndex(tsharp, 0, false, 1, IndexGeneration(), IndexAnswer{true, 0x11, 78});
    NoteImageIndexDeleted(VideoCore::ImageId{4});
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::IndexStale,
          "a deleted image stales the remembered index");
    RememberImageIndex(tsharp, 0, false, 1, IndexGeneration(), IndexAnswer{true, 0x11, 78});
    DropImageIndices();
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::IndexStale,
          "a dropped table stales the remembered index");

    // Forget drops the derivations too.
    RememberImageIndex(tsharp, 0, false, 1, IndexGeneration(), IndexAnswer{true, 0x11, 1});
    ForgetIndexMemoForTest();
    Check(RecallImageIndex(tsharp, 0, false, 1, answer) == IndexMemoResult::Miss,
          "forget drops the remembered values");

    ResetBindlessIndexForTest();
    ForgetIndexMemoForTest();
    if (failures == 0) {
        std::printf("PASS: ready index memo\n");
        return 0;
    }
    std::printf("FAIL: %d checks\n", failures);
    return 1;
}
