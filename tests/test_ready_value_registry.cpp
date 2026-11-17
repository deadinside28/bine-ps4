// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_READY_VALUE_REGISTRY: the by-value T#/S# derivation, the registration memo's epoch and
// written-target invalidation, render-target registration/growth, and concurrent reads. No GPU
// and no guest process: the shader specialization is the production MatchReady* function.
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "common/slot_vector.h"
#include "gcn/sharps.h"
#include "render/shader_v2.h"
#include "render/v2_ready.h"
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "resources/ready_target_registry.h"
#include "resources/ready_value_cache.h"
#include "resources/ready_value_epoch.h"
#include "shader/v2/plan/plan.h"

namespace {

int failures = 0;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

std::array<u32, 8> MakeTSharp(u32 base = 0x12345, u32 width = 64) {
    Gcn::Image tsharp{};
    tsharp.base_address = base;
    tsharp.width = width;
    tsharp.height = 32;
    tsharp.data_format = u64(Gcn::DataFormat::Format8_8_8_8);
    tsharp.num_format = u64(Gcn::NumberFormat::Unorm);
    tsharp.dst_sel_x = u64(Gcn::CompSwizzle::Red);
    tsharp.dst_sel_y = u64(Gcn::CompSwizzle::Green);
    tsharp.dst_sel_z = u64(Gcn::CompSwizzle::Blue);
    tsharp.dst_sel_w = u64(Gcn::CompSwizzle::Alpha);
    tsharp.type = u64(Gcn::ImageType::Color2D);
    std::array<u32, 8> words{};
    std::memcpy(words.data(), &tsharp, sizeof(tsharp));
    return words;
}

std::array<u32, 4> MakeSSharp() {
    Gcn::Sampler ssharp{};
    ssharp.clamp_x = Gcn::ClampMode::Wrap;
    ssharp.clamp_y = Gcn::ClampMode::Mirror;
    ssharp.clamp_z = Gcn::ClampMode::ClampLastTexel;
    ssharp.filter_mode = Gcn::FilterMode::Blend;
    ssharp.min_lod = 0;
    ssharp.max_lod = 12;
    std::array<u32, 4> words{};
    std::memcpy(words.data(), &ssharp, sizeof(ssharp));
    return words;
}

void TestImageDerivation() {
    BbResources::ReadyValues::ResetImageValuesForUnitTest();
    const auto words = MakeTSharp();
    const u32 usage = u32(GcnV2::Plan::UsageSample);
    u32 expected_spec = 0;
    u8 expected_kind = 0;
    bool expected_null = false;
    Check(Vulkan::ShaderV2::MatchReadyImageSlot(words, u16(usage), false, expected_spec,
                                                expected_kind, expected_null),
          "direct MatchReadyImageSlot refused the test T#");
    Check(!expected_null, "test T# read as null");

    const auto first = BbResources::ReadyValues::LookupImage(words, usage, false);
    Check(!first.found && !first.hit, "first image lookup was a hit");
    Check(first.value.matched && first.value.spec_key == expected_spec &&
              first.value.bindless_kind == expected_kind && !first.value.is_null,
          "image derivation differs from MatchReadyImageSlot");

    const auto second = BbResources::ReadyValues::LookupImage(words, usage, false);
    Check(second.found && second.hit, "second image lookup was not a hit");
    Check(second.value.matched == first.value.matched &&
              second.value.spec_key == first.value.spec_key &&
              second.value.bindless_kind == first.value.bindless_kind,
          "cached image value changed");
    Check(BbResources::ReadyValues::ImageValueCount() == 1,
          "image key not deduplicated by value");

    // A different usage is a different key even when the derivation happens to agree.
    const auto other = BbResources::ReadyValues::LookupImage(words, usage | u32(GcnV2::Plan::UsageArray),
                                                            false);
    Check(!other.found, "usage bit did not enter the image key");
    Check(BbResources::ReadyValues::ImageValueCount() == 2,
          "usage variant was not inserted as its own entry");

    // A truly null T# is a derivation, not a miss.
    const std::array<u32, 8> null_words{};
    const auto null_lookup = BbResources::ReadyValues::LookupImage(null_words, usage, false);
    Check(null_lookup.value.matched && null_lookup.value.is_null,
          "null T# did not derive as null");
}

void TestSamplerDerivation() {
    BbResources::ReadyValues::ResetSamplerValuesForUnitTest();
    const auto words = MakeSSharp();
    const u32 usage = u32(GcnV2::Plan::UsageSample);
    u32 expected_spec = 0;
    bool expected_null = false;
    Check(Vulkan::ShaderV2::MatchReadySamplerSlot(words, u16(usage), 0, expected_spec,
                                                  expected_null),
          "direct MatchReadySamplerSlot refused the test S#");
    Check(!expected_null, "test S# read as null");

    const auto first = BbResources::ReadyValues::LookupSampler(words, usage, 0);
    Check(!first.found && first.value.matched && first.value.spec_key == expected_spec,
          "sampler derivation differs from MatchReadySamplerSlot");
    const auto second = BbResources::ReadyValues::LookupSampler(words, usage, 0);
    Check(second.found && second.hit && second.value.spec_key == expected_spec,
          "second sampler lookup was not a hit");

    const auto edited = BbResources::ReadyValues::LookupSampler(words, usage, 1);
    Check(!edited.found, "sampler_edits did not enter the sampler key");
    Check(BbResources::ReadyValues::SamplerValueCount() == 2,
          "sampler variant was not inserted as its own entry");
}

/// The memo a PreRegister answer is recorded with, status aside: the headless test has no GPU
/// flush, so its table stays pending; validity depends on the stamp and the image generation.
BbResources::ReadyValues::MemoFill FillOf(const Vulkan::V2Ready::ReadyRegisterResult& res,
                                          BbResources::ReadyValues::ValueStatus status,
                                          u64 required_seq) {
    namespace RV = BbResources::ReadyValues;
    RV::MemoFill fill{};
    fill.status = status;
    fill.required_seq = required_seq;
    fill.image_tag = res.image_tag;
    fill.image_gen = res.image_gen;
    fill.epoch = RV::CaptureMemoEpoch();
    return fill;
}

void TestMemo() {
    using namespace BbResources::ReadyValues;
    Vulkan::V2Ready::InitializeForUnitTest();
    ResetImageValuesForUnitTest();
    ResetImageWriteGensForUnitTest();
    InvalidateEpoch();
    const auto words = MakeTSharp(0x5000, 32);
    const u32 usage = u32(GcnV2::Plan::UsageSample);
    (void)LookupImage(words, usage, false);
    {
        MemoFill fill{};
        fill.status = ValueStatus::PublishedEligible;
        fill.epoch = CaptureMemoEpoch();
        NoteImageMemo(words, usage, false, fill);
    }
    Check(LookupImage(words, usage, false).memo_valid, "memo not valid at the same epoch");

    InvalidateEpoch();
    const auto after_epoch = LookupImage(words, usage, false);
    Check(after_epoch.hit && !after_epoch.memo_valid,
          "local epoch invalidation did not stale the memo while keeping the derivation");

    {
        MemoFill fill{};
        fill.status = ValueStatus::PublishedEligible;
        fill.epoch = CaptureMemoEpoch();
        NoteImageMemo(words, usage, false, fill);
    }
    Check(LookupImage(words, usage, false).memo_valid, "memo not revalidated after a note");

    // The scan captures the stamp before PreRegister: a flush during the call must stale the
    // memo, so the note may not refresh it with the pre-flush epoch.
    const ValueEpoch before_note = CaptureMemoEpoch();
    InvalidateEpoch();
    {
        MemoFill fill{};
        fill.status = ValueStatus::PublishedEligible;
        fill.epoch = before_note;
        Check(NoteImageMemo(words, usage, false, fill),
              "note with a pre-registration epoch did not find the value");
    }
    Check(!LookupImage(words, usage, false).memo_valid,
          "memo noted with a pre-registration epoch was used after a flush");

    // I1, per image: the answer carries the image tag and its write generation, and a write to
    // that image stales the memo. The registration alone must not.
    const u32 spec = LookupImage(words, usage, false).value.spec_key;
    Vulkan::V2Ready::RegisterImage(words, spec, 42u, VideoCore::ImageId(7), false, false);
    const auto res = Vulkan::V2Ready::PreRegisterImageSlot(words, spec);
    Check(res.image_tag == 8, "PreRegister did not report the image tag of the registered T#");
    Check(res.image_gen == ImageWriteGen(res.image_tag),
          "PreRegister's image generation is not the image's current one");
    {
        const MemoFill fill = FillOf(res, ValueStatus::PublishedEligible, 0);
        Check(NoteImageMemo(words, usage, false, fill), "note after registration failed");
    }
    Check(LookupImage(words, usage, false).memo_valid,
          "a registration without a write staled the memo");
    Vulkan::V2Ready::NoteWrittenTarget(VideoCore::ImageId(7));
    Check(!LookupImage(words, usage, false).memo_valid,
          "a write to the memo's own image did not stale it");
    Check(ImageWriteGen(res.image_tag) != res.image_gen,
          "NoteWrittenTarget did not bump the image's write generation (I1)");

    // A new registration queues a sequence, which moves the memo stamp: a memo filled before it
    // is refused even though its own image was not written.
    const auto res_now = Vulkan::V2Ready::PreRegisterImageSlot(words, spec);
    Check(NoteImageMemo(words, usage, false,
                        FillOf(res_now, ValueStatus::PublishedEligible, 0)),
          "re-note after the write failed");
    Check(LookupImage(words, usage, false).memo_valid, "memo not valid at the current stamp");
    const auto unknown = MakeTSharp(0x5800, 16);
    const u32 unknown_spec = LookupImage(unknown, usage, false).value.spec_key;
    const auto queued = Vulkan::V2Ready::PreRegisterImageSlot(unknown, unknown_spec);
    Check(queued.status == Vulkan::V2Ready::RegStatus::Pending,
          "an unknown T# did not queue a registration");
    Check(!LookupImage(words, usage, false).memo_valid,
          "a new registration did not move the memo stamp");
}

/// A write to a render target stales the memos of the T#s tagged with that image only: the other
/// image's memo keeps its answer (the global written-target generation used to stale every image
/// memo once per publish).
void TestPerImageWriteGeneration() {
    using namespace BbResources::ReadyValues;
    Vulkan::V2Ready::InitializeForUnitTest();
    ResetImageValuesForUnitTest();
    ResetImageWriteGensForUnitTest();
    InvalidateEpoch();
    const u32 usage = u32(GcnV2::Plan::UsageSample);
    const auto words_a = MakeTSharp(0x6000, 64);
    const auto words_b = MakeTSharp(0x7000, 64);
    const u32 spec_a = LookupImage(words_a, usage, false).value.spec_key;
    const u32 spec_b = LookupImage(words_b, usage, false).value.spec_key;
    Vulkan::V2Ready::RegisterImage(words_a, spec_a, 42u, VideoCore::ImageId(7), false, false);
    Vulkan::V2Ready::RegisterImage(words_b, spec_b, 43u, VideoCore::ImageId(9), false, false);
    const auto res_a = Vulkan::V2Ready::PreRegisterImageSlot(words_a, spec_a);
    const auto res_b = Vulkan::V2Ready::PreRegisterImageSlot(words_b, spec_b);
    Check(res_a.image_tag != 0 && res_b.image_tag != 0 && res_a.image_tag != res_b.image_tag,
          "two registered T#s did not carry two different image tags");
    Check(NoteImageMemo(words_a, usage, false,
                        FillOf(res_a, ValueStatus::PublishedEligible, 0)),
          "note A failed");
    Check(NoteImageMemo(words_b, usage, false,
                        FillOf(res_b, ValueStatus::PublishedEligible, 0)),
          "note B failed");
    Check(LookupImage(words_a, usage, false).memo_valid &&
              LookupImage(words_b, usage, false).memo_valid,
          "memos are not valid at their own images' generations");

    Vulkan::V2Ready::NoteWrittenTarget(VideoCore::ImageId(9));
    Check(LookupImage(words_a, usage, false).memo_valid,
          "a write to another target staled memo A");
    Check(!LookupImage(words_b, usage, false).memo_valid,
          "a write to its own target did not stale memo B");

    // The mirror case, with B refilled at the generation the write left behind.
    const auto res_b_now = Vulkan::V2Ready::PreRegisterImageSlot(words_b, spec_b);
    Check(NoteImageMemo(words_b, usage, false,
                        FillOf(res_b_now, ValueStatus::PublishedEligible, 0)),
          "re-note B failed");
    Check(LookupImage(words_b, usage, false).memo_valid, "memo B not valid after its re-note");
    Vulkan::V2Ready::NoteWrittenTarget(VideoCore::ImageId(7));
    Check(!LookupImage(words_a, usage, false).memo_valid,
          "a write to its own target did not stale memo A");
    Check(LookupImage(words_b, usage, false).memo_valid,
          "a write to another target staled memo B");

    // An image tag the generation table cannot track is never trusted.
    MemoFill far = FillOf(res_a, ValueStatus::PublishedEligible, 0);
    far.image_tag = (1u << 16) + 1u;
    far.image_gen = 0;
    Check(NoteImageMemo(words_a, usage, false, far), "out-of-range note failed");
    Check(!LookupImage(words_a, usage, false).memo_valid,
          "a memo with an image tag beyond the generation table was trusted");

    // I1 is per image, not per T#: two T#s tagged with the same target are staled together by one
    // write to it, and a T# on another target is left alone. The notes come after every
    // registration: a registration queues a sequence and moves the global memo stamp. A target
    // already written in this test cannot be reused (the write dedup would swallow the second
    // bump), so the pair gets its own image.
    const auto words_c = MakeTSharp(0xC000, 64);
    const auto words_d = MakeTSharp(0xD000, 64);
    const u32 spec_c = LookupImage(words_c, usage, false).value.spec_key;
    const u32 spec_d = LookupImage(words_d, usage, false).value.spec_key;
    Vulkan::V2Ready::RegisterImage(words_c, spec_c, 44u, VideoCore::ImageId(11), false, false);
    Vulkan::V2Ready::RegisterImage(words_d, spec_d, 45u, VideoCore::ImageId(11), false, false);
    const auto res_a2 = Vulkan::V2Ready::PreRegisterImageSlot(words_a, spec_a);
    const auto res_b2 = Vulkan::V2Ready::PreRegisterImageSlot(words_b, spec_b);
    const auto res_c = Vulkan::V2Ready::PreRegisterImageSlot(words_c, spec_c);
    const auto res_d = Vulkan::V2Ready::PreRegisterImageSlot(words_d, spec_d);
    Check(res_c.image_tag != 0 && res_c.image_tag == res_d.image_tag,
          "two T#s on one image did not carry the same image tag");
    Check(NoteImageMemo(words_a, usage, false,
                        FillOf(res_a2, ValueStatus::PublishedEligible, 0)),
          "re-note A before the shared-target check failed");
    Check(NoteImageMemo(words_b, usage, false,
                        FillOf(res_b2, ValueStatus::PublishedEligible, 0)),
          "re-note B before the shared-target check failed");
    Check(NoteImageMemo(words_c, usage, false,
                        FillOf(res_c, ValueStatus::PublishedEligible, 0)),
          "note C failed");
    Check(NoteImageMemo(words_d, usage, false,
                        FillOf(res_d, ValueStatus::PublishedEligible, 0)),
          "note D failed");
    Check(LookupImage(words_c, usage, false).memo_valid &&
              LookupImage(words_d, usage, false).memo_valid,
          "two memos on one image were not both valid after their notes");
    Vulkan::V2Ready::NoteWrittenTarget(VideoCore::ImageId(11));
    Check(!LookupImage(words_c, usage, false).memo_valid,
          "a write to the shared target left the first T# on it valid");
    Check(!LookupImage(words_d, usage, false).memo_valid,
          "a write to the shared target left the second T# on it valid");
    Check(LookupImage(words_a, usage, false).memo_valid &&
              LookupImage(words_b, usage, false).memo_valid,
          "a write to the shared target staled a T# on another image");
}

/// BB_V2_READY_ADMIT_FAST's front: a thread keeps the derivation of a value it has looked up, the
/// registration memo inside it follows the same epoch rule the table's memo does, and a reset
/// forgets every remembered value of the calling thread.
void TestThreadMemo() {
    using namespace BbResources::ReadyValues;
    Vulkan::V2Ready::InitializeForUnitTest();
    ResetImageValuesForUnitTest();
    ResetSamplerValuesForUnitTest();
    InvalidateEpoch();
    Check(CaptureValueEpoch().table_quiet, "the unit-test table did not start quiet");

    const auto words = MakeTSharp(0x5000, 32);
    const u32 usage = u32(GcnV2::Plan::UsageSample);
    const auto direct = LookupImage(words, usage, false);
    ImageValueKey key{};
    key.words = words;
    key.usage = usage;
    bool memo_valid = true;
    Check(RecallImageValue(key, memo_valid) == nullptr && !memo_valid,
          "a value no thread had remembered was recalled");
    RememberImageValue(key, direct.value);
    const ImageValue* remembered = RecallImageValue(key, memo_valid);
    Check(remembered != nullptr && !memo_valid,
          "a remembered derivation without a memo was reported as usable");
    Check(remembered != nullptr && remembered->spec_key == direct.value.spec_key &&
              remembered->matched == direct.value.matched,
          "the remembered derivation is not the table's");
    {
        MemoFill fill{};
        fill.status = ValueStatus::PublishedEligible;
        fill.epoch = CaptureMemoEpoch();
        RememberImageMemo(key, fill);
    }
    Check(RecallImageValue(key, memo_valid) != nullptr && memo_valid,
          "a note at the same epoch did not fill the remembered memo");
    InvalidateEpoch();
    Check(RecallImageValue(key, memo_valid) != nullptr && !memo_valid,
          "an epoch change did not refuse the remembered memo");

    const auto ssharp = MakeSSharp();
    const auto direct_s = LookupSampler(ssharp, usage, 0);
    SamplerValueKey skey{};
    skey.words = ssharp;
    skey.usage = usage;
    RememberSamplerValue(skey, direct_s.value);
    Check(RecallSamplerValue(skey, memo_valid) != nullptr && !memo_valid,
          "a remembered sampler without a memo was reported as usable");
    {
        MemoFill fill{};
        fill.status = ValueStatus::PublishedEligible;
        fill.epoch = CaptureMemoEpoch();
        RememberSamplerMemo(skey, fill);
    }
    Check(RecallSamplerValue(skey, memo_valid) != nullptr && memo_valid,
          "a sampler note at the same epoch did not fill the remembered memo");

    ForgetMemoizedValues();
    Check(RecallImageValue(key, memo_valid) == nullptr &&
              RecallSamplerValue(skey, memo_valid) == nullptr,
          "the reset did not forget the remembered values");
}

void TestTargets() {
    using namespace BbResources::ReadyValues;
    ResetTargetsForUnitTest();
    DrawTargets targets{};
    targets.count = 2;
    targets.targets[0] = {.base = 0x1000, .width = 1920, .height = 1080, .depth = 1,
                          .format = 1, .kind = 0, .index = 0};
    targets.targets[1] = {.base = 0x2000, .width = 1920, .height = 1080, .depth = 1,
                          .format = 2, .kind = 1, .index = 0};
    const u64 gen0 = TargetGeneration();
    Check(NoteDrawTargets(targets), "first target registration did not report a change");
    Check(TargetCount() == 2, "two targets were not registered");
    TargetInfo info{};
    Check(FindTarget(0x1000, info) && info.width == 1920 && info.height == 1080,
          "registered color target not found with its extent");
    Check(FindTarget(0x2000, info) && info.kind == 1, "registered depth target not found");
    Check(!NoteDrawTargets(targets), "identical targets reported a change");
    Check(TargetGeneration() == gen0 + 2, "identical targets bumped the generation");

    targets.targets[0].width = 1280;
    Check(NoteDrawTargets(targets), "changed extent did not report a change");
    Check(TargetGeneration() == gen0 + 3, "changed extent did not bump the generation");
    Check(FindTarget(0x1000, info) && info.width == 1280, "changed extent not updated");

    // Growth without eviction: every inserted address stays findable.
    ResetTargetsForUnitTest();
    DrawTargets many{};
    for (u32 i = 0; i < 300; ++i) {
        many.count = 1;
        many.targets[0] = {.base = 0x10000 + u64(i) * 0x1000, .width = 64, .height = 64,
                           .depth = 1, .format = u32(i), .kind = 0, .index = 0};
        NoteDrawTargets(many);
    }
    Check(TargetCount() == 300, "target table did not grow");
    bool all_found = true;
    for (u32 i = 0; i < 300; ++i) {
        all_found = all_found && FindTarget(0x10000 + u64(i) * 0x1000, info);
    }
    Check(all_found, "target table lost an entry while growing");
}

void TestConcurrentReads() {
    using namespace BbResources::ReadyValues;
    Vulkan::V2Ready::InitializeForUnitTest();
    ResetImageValuesForUnitTest();
    const u32 usage = u32(GcnV2::Plan::UsageSample);
    std::array<std::array<u32, 8>, 8> keys{};
    std::array<u32, 8> specs{};
    for (u32 i = 0; i < keys.size(); ++i) {
        keys[i] = MakeTSharp(0x20000 + i * 0x100, 32 + i);
        specs[i] = LookupImage(keys[i], usage, false).value.spec_key;
    }

    std::atomic<bool> stop{false};
    std::atomic<u32> bad{0};
    std::vector<std::thread> readers;
    for (u32 t = 0; t < 4; ++t) {
        readers.emplace_back([&, t] {
            for (u32 i = 0; i < 20000; ++i) {
                const u32 k = (i + t) % keys.size();
                const auto lookup = LookupImage(keys[k], usage, false);
                if (!lookup.found || !lookup.value.matched ||
                    lookup.value.spec_key != specs[k]) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    std::thread writer([&] {
        for (u32 i = 0; i < 400 && !stop.load(std::memory_order_relaxed); ++i) {
            const auto words = MakeTSharp(0x40000 + i * 0x100, 16 + i);
            (void)LookupImage(words, usage, false);
            MemoFill fill{};
            fill.status = ValueStatus::PublishedEligible;
            fill.epoch = CaptureMemoEpoch();
            NoteImageMemo(words, usage, false, fill);
        }
    });
    for (std::thread& reader : readers) {
        reader.join();
    }
    stop.store(true, std::memory_order_relaxed);
    writer.join();
    Check(bad.load() == 0, "concurrent reads saw a changed or missing derivation");
    Check(ImageValueCount() >= 400, "concurrent inserts lost entries");
}

} // namespace

int main() {
    // The registry's switch is read once per process; select shadow before the first read so these
    // tests see the registry's own values rather than whatever the host build defaults to.
    setenv("BB_READY_VALUE_REGISTRY", "shadow", 1);
    TestImageDerivation();
    TestSamplerDerivation();
    TestMemo();
    TestPerImageWriteGeneration();
    TestThreadMemo();
    TestTargets();
    TestConcurrentReads();
    if (failures != 0) {
        std::printf("%d ready-value registry checks failed\n", failures);
        return 1;
    }
    std::printf("ready-value registry tests passed\n");
    return 0;
}
