// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the libGnm draw-state shadow (BB_GNM_SHADOW) without a game or a GPU: the setters'
// arguments become a state block, and CompareDraw checks it against a synthetic register file.
#include "shim/gnm_state.h"
#include "shim/gnm_fold_record.h"
#include "shim/gnm_record_table.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

// The test links gnm_state.cpp without the hook layer; the writer attribution is not under test.
namespace BbGnmHooks {
std::uint32_t WriterOffset(std::uintptr_t) {
    return 0;
}
const char* FunctionDesc(std::uint64_t) {
    return "";
}
} // namespace BbGnmHooks

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

struct Args {
    u64 value[6];
    explicit Args(u64 rdi = 0, u64 rsi = 0, u64 rdx = 0, u64 rcx = 0, u64 r8 = 0) {
        value[0] = rdi;
        value[1] = rsi;
        value[2] = rdx;
        value[3] = rcx;
        value[4] = r8;
        value[5] = 0;
    }
};

/// The pass sink is a plain function pointer; the one test that installs it reaches its recorder
/// through here.
void* g_fold_recorder = nullptr;

} // namespace

int main() {
    using namespace BbGnmShadow;
    Test::Reset();
    Test::SetEnabled(true);

    const u64 cb = 0x1000;
    // setVsShader(dcb, vs_regs, modifier): the driver writes PGM_LO/HI verbatim and folds the
    // modifier into PGM_RSRC1 (`(rsrc1 & 0xFCFFFC3F) | modifier`).
    u32 vs[7]{};
    vs[0] = 0x0FE00100;
    vs[1] = 0;
    vs[2] = 0x00C00000;
    vs[3] = 0x00000010;
    for (u32 i = 4; i < 7; ++i) {
        vs[i] = 0x3000 + i;
    }
    RecordCall(0x1075480, cb, Args(cb, u64(vs), 0x3).value, 0, 0);

    // setUserData(slot 0, offset 0x8): one dword at 0x2C08 + 0x8.
    RecordCall(0x1076420, cb, Args(cb, 0, 0x8, 0xABCDEF01).value, 0, 0);

    // setPointerInUserData(slot 0, offset 0x10): the 64-bit pointer value itself, base 0x2C08.
    u64 pointer = 0xDEADBEEFCAFEBABEull;
    RecordCall(0x1076390, cb, Args(cb, 0, 0x10, pointer).value, 0, 0);

    // setSsharpInUserData(slot 0, offset 0x4): a sampler descriptor is four dwords.
    u32 sampler[4] = {0x4000, 0x4001, 0x4002, 0x4003};
    RecordCall(0x10762f0, cb, Args(cb, 0, 0x4, u64(sampler)).value, 0, 0);

    u32 target[11]{};
    for (u32 i = 0; i < 11; ++i) {
        target[i] = 0x2000 + i;
    }
    RecordCall(0x10738b0, cb, Args(cb, 0, u64(target)).value, 0, 0);

    u32 depth[13]{};
    for (u32 i = 0; i < 13; ++i) {
        depth[i] = 0x3000 + i;
    }
    RecordCall(0x10739b0, cb, Args(cb, u64(depth)).value, 0, 0);

    RecordCall(0x1073090, cb, Args(cb, 0, 0x12345678).value, 0, 0);
    RecordCall(0x1073320, cb, Args(cb, 5, 0xAB).value, 0, 0);
    RecordCall(0x10733a0, cb, Args(cb, 0xFFFFFFFF).value, 0, 0);
    RecordCall(0x1072fd0, cb, Args(cb, 0x1234).value, 0, 0);
    RecordCall(0x1073fe0, cb, Args(cb, 3).value, 0, 0);
    RecordCall(0x1075370, cb, Args(cb, 7).value, 0, 0);
    RecordCall(0x1076790, cb, Args(cb, 1, 2, 3, 4).value, 0, 0);

    u32 viewport_first[3] = {10, 11, 12};
    u32 viewport_second[3] = {20, 21, 22};
    RecordCall(0x10765e0, cb,
               Args(cb, 0, u64(viewport_first), u64(viewport_second)).value, 0, 0);

    std::array<u32, 0xD000> regs{};
    regs[0x2C48] = vs[0];
    regs[0x2C49] = vs[1];
    regs[0x2C4A] = (vs[2] & 0xFCFFFC3Fu) | 0x3;
    regs[0x2C4B] = vs[3];
    regs[0x2C10] = 0xABCDEF01;
    regs[0x2C18] = u32(pointer);
    regs[0x2C19] = u32(pointer >> 32);
    for (u32 i = 0; i < 4; ++i) {
        regs[0x2C0C + i] = sampler[i];
    }
    for (u32 i = 0; i < 11; ++i) {
        regs[0xA318 + i] = target[i];
    }
    for (u32 i = 0; i < 8; ++i) {
        regs[0xA010 + i] = depth[i];
    }
    regs[0xA00F] = depth[11];
    regs[0xA002] = depth[8];
    regs[0xA005] = depth[9];
    regs[0xA2AF] = depth[10];
    regs[0xA1E0] = 0x12345678u & 0xFFFF1FFFu;
    regs[0xA202] = ((0xABu << 16) & 0xFF0000u) | ((5u << 4) & 0x70u);
    regs[0xA200] = 0xFFFFFFFFu & 0xC07007FFu;
    regs[0xA08E] = 0x1234;
    regs[0xC242] = 3;
    regs[0xC24D] = 7;
    regs[0xA00C] = (1u & 0xFFFFu) | ((2u & 0xFFFFu) << 16);
    regs[0xA00D] = (3u & 0xFFFFu) | ((4u & 0xFFFFu) << 16);
    regs[0xA10F] = 10;
    regs[0xA110] = 20;
    regs[0xA111] = 11;
    regs[0xA112] = 21;
    regs[0xA113] = 12;
    regs[0xA114] = 22;

    u32 draw[3] = {0xC0012D00, 5, 2};
    RecordCall(0x10741b0, cb, Args(cb, 5).value, u64(draw), u64(draw + 3));
    CompareDraw(u64(draw), 0x2D, draw, regs.data());
    if (Test::FullMatch() != Test::Compared()) {
        for (unsigned group = 0; group < 13; ++group) {
            if (Test::Mismatches(group) != 0) {
                std::fprintf(stderr, "group %u: %llu mismatches\n", group,
                             (unsigned long long)Test::Mismatches(group));
            }
        }
    }
    Check(Test::Compared() == 1, "one draw compared");
    Check(Test::FullMatch() == 1, "the synthetic state matches");

    const auto good = regs;
    u32 draw2[3] = {0xC0012D00, 5, 2};
    RecordCall(0x10741b0, cb, Args(cb, 5).value, u64(draw2), u64(draw2 + 3));
    regs[0x2C48] ^= 1;
    CompareDraw(u64(draw2), 0x2D, draw2, regs.data());
    Check(Test::Compared() == 2, "two draws compared");
    Check(Test::FullMatch() == 1, "the changed shader word is a mismatch");
    Check(Test::Mismatches(0) == 1, "the shader program field counts one mismatch");

    u32 draw3[3] = {0xC0012D00, 6, 2};
    RecordCall(0x10741b0, cb, Args(cb, 5).value, u64(draw3), u64(draw3 + 3));
    CompareDraw(u64(draw3), 0x2D, draw3, good.data());
    Check(Test::Compared() == 3, "three draws compared");
    Check(Test::FullMatch() == 1, "the draw count differs from the API call");
    Check(Test::Mismatches(12) == 1, "the draw arguments field counts one mismatch");

    // ---- the compact capture record table: growth, refusal, reuse, submission notes ----------
    {
        const auto publish = [](u64 packet, u64 stamp) {
            CaptureRecord record;
            record.packet = packet;
            record.stamp = stamp;
            record.index_addr = 0x400000;
            record.count = 3;
            record.op = 0x2D;
            record.kind = 1;
            return RecordTable::Publish(record);
        };
        RecordTable::ResetForTest(8);
        for (u64 i = 0; i < 8; ++i) {
            Check(publish(0x10000 + i * 0x40, 7), "publish fills the first table");
        }
        Check(publish(0x20000, 7), "a publish that needs the table to grow");
        RecordTable::Stats stats = RecordTable::TakeStats();
        Check(stats.grows == 1, "the table grew once");
        Check(stats.slots == 16, "the grown table doubles the slots");
        Check(stats.dropped_on_grow == 0, "growth reinserts every live record");
        for (u64 i = 0; i < 8; ++i) {
            Check(RecordTable::FindAnyStamp(0x10000 + i * 0x40),
                  "a live record survives the growth");
        }

        // Fill the grown table to its cap: the next publish must be refused, not overwrite.
        for (u64 i = 2; i < 9; ++i) {
            Check(publish(0x20000 + i * 0x40, 7), "publish fills the grown table");
        }
        Check(!publish(0x30000, 7), "a publish at the cap is refused");
        stats = RecordTable::TakeStats();
        Check(stats.refused == 1, "the refusal is counted");
        Check(stats.grows == 1, "the table does not grow past its cap");
        Check(stats.dropped_on_grow == 0, "no live record is dropped at the cap");

        // A consumed slot is reusable; the record of the reused slot is gone, the new one is not.
        CaptureRecord found;
        Check(RecordTable::Find(0x10000, 7, found), "a repeated draw still gets a consumed record");
        Check(found.count == 3 && found.op == 0x2D && found.index_addr == 0x400000,
              "the grown record keeps its fields");
        Check(publish(0x40000, 7), "a publish reuses a consumed slot");
        Check(!RecordTable::Find(0x10000, 7, found), "a reused slot no longer returns the record");
        Check(RecordTable::Find(0x40000, 7, found), "the record that reused the slot is found");

        // The per-submission note: captured only when the fold walked the submission and every
        // Ready draw got a record.
        RecordTable::NoteSubmission(42, 5, 5, false, true);
        Check(RecordTable::SubmissionCaptured(42),
              "a complete submission with every record is captured");
        RecordTable::NoteSubmission(43, 5, 4, false, true);
        Check(!RecordTable::SubmissionCaptured(43), "a Ready draw without a record is not captured");
        RecordTable::NoteSubmission(44, 5, 5, false, false);
        Check(!RecordTable::SubmissionCaptured(44), "a fold stop leaves the submission uncaptured");
        RecordTable::NoteSubmission(45, 5, 5, true, true);
        Check(!RecordTable::SubmissionCaptured(45),
              "a refused publish leaves the submission uncaptured");
        Check(!RecordTable::SubmissionCaptured(46), "a submission without a note is not captured");
        stats = RecordTable::TakeStats();
        Check(stats.submissions == 4 && stats.uncaptured == 3,
              "the submission notes count the uncaptured ones");
        RecordTable::Reset();
    }

    // ---- BB_V2_READY_SCAN_OFF_CAPTURED: the fold publishes the verdict before the pass record --
    //
    // The Ready module is not linked here (it is installed by the command processor), so the two
    // callbacks are recorders: what is under test is the fold's order and the value it hands to
    // PublishPassDraw (draw.ready), not the admission itself.
    {
        setenv("BB_GNM_READY_CAPTURE", "shadow", 1);
        setenv("BB_V2_READY_ADMIT_RECORD", "1", 1);
        // The fold must run inline for the order to be the submission's: an inherited async queue
        // would move it to a worker and make these checks a race.
        unsetenv("BB_GNM_READY_CAPTURE_ASYNC");
        Init(nullptr, 0);
        Check(CaptureFoldsWords(), "the v2 fold is on for BB_GNM_READY_CAPTURE=shadow");

        struct Recorder {
            bool admit = true;
            int order[16]{};
            int count = 0;
            bool last_ready = false;
            int publishes = 0;
            bool saw_captured = false;
            int notes = 0;
            std::array<u32, 4> ps_words{};
            u32 ps_valid = 0;
        } recorder;

        const FoldRecordHooks hooks{
            .publish =
                +[](void* ctx, u64, u64, const BbResources::RecordedDrawState&) noexcept -> bool {
                    auto& r = *static_cast<Recorder*>(ctx);
                    r.order[r.count++] = 1;
                    ++r.publishes;
                    return r.admit;
                },
            .note_submission =
                +[](void* ctx, bool captured, bool, const FoldContext& mirror, const u32*, u32,
                     u64, u64) noexcept {
                    auto& r = *static_cast<Recorder*>(ctx);
                    r.order[r.count++] = 3;
                    r.saw_captured = captured;
                    ++r.notes;
                    if (mirror.ps_valid != 0) {
                        r.ps_words[0] = mirror.ps_words[0];
                        r.ps_words[1] = mirror.ps_words[1];
                    }
                    r.ps_valid = mirror.ps_valid;
                },
            .ctx = &recorder,
        };
        SetFoldRecordHooks(&hooks);
        SetPassSink(
            +[](const PassDraw& draw) {
                // The recorder is file-static for the plain C sink: one test, one instance.
                if (auto* r = static_cast<Recorder*>(g_fold_recorder)) {
                    r->order[r->count++] = 2;
                    r->last_ready = draw.ready;
                }
            },
            nullptr);

        const auto put = [](std::vector<u32>& out, u32 header, std::initializer_list<u32> body) {
            out.push_back(header | (u32(body.size() - 1) << 16));
            out.insert(out.end(), body.begin(), body.end());
        };
        const auto sh_regs = [](std::vector<u32>& out, u32 first, std::initializer_list<u32> v) {
            out.push_back(0xC0000000u | (u32(v.size()) << 16) | (0x76u << 8));
            out.push_back(first);
            out.insert(out.end(), v.begin(), v.end());
        };
        std::vector<u32> words;
        put(words, 0xC0000000u | (0x12u << 8), {0}); // CLEAR_STATE
        sh_regs(words, 0x2C48, {0x0FE00100u, 0, 0x00C00000u, 0x00000010u}); // VS program
        sh_regs(words, 0x2C08, {0x0FE00200u, 0, 0x00C00000u, 0x00000010u}); // PS program
        put(words, 0xC0000000u | (0x2Du << 8), {5, 2}); // DRAW_INDEX_AUTO
        const u64 base = reinterpret_cast<u64>(words.data());

        g_fold_recorder = &recorder;
        ObserveSubmission(words.data(), u32(words.size()), base, 201);
        g_fold_recorder = nullptr;
        Check(recorder.count == 3 && recorder.order[0] == 1 && recorder.order[1] == 2 &&
                  recorder.order[2] == 3,
              "the fold published the verdict before the draw's pass record and noted the "
              "submission last");
        Check(recorder.publishes == 1 && recorder.last_ready,
              "an admitted verdict did not reach draw.ready");
        Check(recorder.notes == 1, "the fold did not note the submission");
        Check(recorder.saw_captured,
              "the fold noted a submission whose record it published as uncaptured");
        Check((recorder.ps_valid & 1u) != 0 && recorder.ps_words[0] == 0x0FE00200u,
              "the fold's mirror context does not carry the submission's fragment program");

        recorder.admit = false;
        recorder.count = 0;
        g_fold_recorder = &recorder;
        ObserveSubmission(words.data(), u32(words.size()), base, 202);
        g_fold_recorder = nullptr;
        Check(recorder.count == 3 && recorder.order[0] == 1 && recorder.order[1] == 2,
              "a refused verdict skipped the publication order");
        Check(!recorder.last_ready, "a refused verdict still marked the draw Ready");

        SetFoldRecordHooks(nullptr);
        SetPassSink(nullptr, nullptr);
    }

    std::printf("gnm-state-test: PASS\n");
    return 0;
}
