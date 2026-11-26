// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_GNM_READY_PROBE and BB_GNM_SHADOW draw comparison, writer attribution, and reporting.
#include "gnm_state_internal.h"

namespace BbGnmShadow {
namespace Detail {
namespace {

struct Example {
    std::atomic<u32> has{0};
    std::atomic<u64> packet{0};
    std::atomic<u32> op{0};
    std::atomic<u32> index{0};
    std::atomic<u32> expected{0};
    std::atomic<u32> actual{0};
    std::atomic<u32> api_writer{0};
    std::atomic<u64> api_cb{0};
    std::atomic<u64> draw_cb{0};
};

struct GroupStat {
    std::atomic<u64> checks{0};
    std::atomic<u64> mismatches{0};
    std::atomic<u64> other_cb{0};
};

std::atomic<u64> compare_cb{0}; // the command buffer of the draw being compared (GPU thread)
GroupStat group_stats[GCount];
Example examples[GCount];

// ---- BB_GNM_READY_PROBE: field coverage of the draws BbGnmReady admitted -----------------------
struct ProbeStat {
    std::atomic<u64> draws{0};          ///< Ready draws with an API snapshot
    std::atomic<u64> full{0};           ///< every group known and equal (inheritance allowed)
    std::atomic<u64> full_strict{0};    ///< every group written on this command buffer
    std::atomic<u64> inherited{0};      ///< draws that needed a word from another command buffer
    std::atomic<u64> unmatched{0};      ///< Ready draws with no API snapshot (draw call not hooked)
    std::atomic<u64> group_complete[PGCount];
    std::atomic<u64> words_ok[PGCount];
    std::atomic<u64> words_inherited[PGCount];
    std::atomic<u64> words_default[PGCount]; ///< never written; PM4 has the reset value 0
    std::atomic<u64> words_unknown[PGCount];
    std::atomic<u64> words_mismatch[PGCount];
    std::atomic<u64> cause_inline[PGCount];  ///< draws with a word no API call wrote
    std::atomic<u64> cause_changed[PGCount]; ///< draws with a packet changed after the call
    std::atomic<u64> cause_writer[PGCount];  ///< draws with a known hooked writer that disagrees
    std::atomic<u64> full_without[PGCount];  ///< draws complete except for this one group
    std::atomic<u64> mismatch_api[PGCount];
    std::atomic<u64> mismatch_inherited[PGCount];
    std::atomic<u64> mismatch_stream[PGCount];
    std::atomic<u64> mismatch_pm4_inline[PGCount];
    std::atomic<u64> mismatch_pm4_fn[PGCount];
    std::atomic<u64> mismatch_pm4_changed[PGCount];
    std::atomic<u64> word_unknown[ITracked];  ///< occurrences per tracked register
    std::atomic<u64> word_mismatch[ITracked];
    std::atomic<u64> word_unknown_pm4[ITracked][3]; ///< [inline, hooked, changed after the call]
    std::atomic<u64> word_mismatch_origin[ITracked][3]; ///< [API call, inherited, stream]
    std::atomic<u64> word_mismatch_pm4[ITracked][3];    ///< [inline, hooked, changed after the call]
};
ProbeStat probe_stat;

/// Per group, the tracked words that belong to it (ranges; program and user data interleave).
struct ProbeRange {
    u32 first;
    u32 count;
};
constexpr ProbeRange kProbeRanges[PGCount][4] = {
    {{0, 4}, {20, 4}, {0, 0}, {0, 0}},                     // PGProgram
    {{4, 16}, {24, 16}, {0, 0}, {0, 0}},                   // PGUserData
    {{IBlend, 8}, {IColorControl, 1}, {IBlendConst, 4}, {0, 0}}, // PGBlend
    {{IDepthControl, 1}, {IDepthExtra, 6}, {0, 0}, {0, 0}},      // PGDepth
    {{IDepthExtra + 6, 2}, {IRaster, 6}, {0, 0}, {0, 0}},        // PGRaster
    {{IPsConfig, int(kPsConfigTracked)}, {IPsInputs, int(kPsInputTracked)}, {0, 0}, {0, 0}}, // PGPsInterface
    {{IPrimitive, 1}, {IInstances, 1}, {IVgt, 5}, {IVgt + 6, 3}}, // PGVertex
    {{IColor, int(kColorTracked)}, {ITargetMask, 1}, {IShaderMask, 1}, {0, 0}}, // PGColorTargets
    {{IDepth, int(kDepthTracked)}, {0, 0}, {0, 0}, {0, 0}},      // PGDepthTarget
    {{IViewport, 6}, {IScissor, 2}, {IScissorExtra, 9}, {0, 0}}, // PGViewportScissor
    {{0, 0}, {0, 0}, {0, 0}, {0, 0}},                            // PGDrawArgs (special)
};

/// The probe group a tracked index belongs to (-1 for none).
int ProbeGroupOf(u32 index) {
    for (u32 group = 0; group < PGCount; ++group) {
        for (const ProbeRange& range : kProbeRanges[group]) {
            if (range.count != 0 && index >= range.first && index < range.first + range.count) {
                return int(group);
            }
        }
    }
    return -1;
}

/// The PM4 writer of a tracked word: 0 inline (no hooked writer), 1 a hooked function, 2 a
/// hooked function whose packet the game changed after the call.
u32 WriterClass(u32 writer) {
    return writer == 0 ? 0u : writer == kWriterChanged ? 2u : 1u;
}

void NoteProbeWriter(u32 writer, u32& seen_mask, u32* seen_writers, u32& seen_count,
                     u32& group_mask) {
    if (writer == 0) {
        seen_mask |= kProbeCauseInline;
        group_mask |= kProbeCauseInline;
        return;
    }
    if (writer == kWriterChanged) {
        seen_mask |= kProbeCauseChanged;
        group_mask |= kProbeCauseChanged;
        return;
    }
    seen_mask |= kProbeCauseWriter;
    group_mask |= kProbeCauseWriter;
    for (u32 i = 0; i < seen_count; ++i) {
        if (seen_writers[i] == writer) {
            return;
        }
    }
    if (seen_count < 8) {
        seen_writers[seen_count++] = writer;
    }
}

/// The draw packet's own arguments (the hook sees the packet the call wrote): validates the
/// API arguments where the call carries them, and counts what the call does not expose.
struct DrawArgStat {
    std::atomic<u64> count_checked{0};
    std::atomic<u64> count_bad{0};
    std::atomic<u64> addr_checked{0};
    std::atomic<u64> addr_bad{0};
    std::atomic<u64> offset_calls{0}; ///< drawIndexOffset: the count/offset live in the packet
};
DrawArgStat draw_args;

void CheckReadyDrawArgs(const Snapshot& snapshot, const u32* words) {
    const u32 op = snapshot.op;
    if (op == 0x2D) { // DRAW_INDEX_AUTO: header, count, initiator
        if (snapshot.kind == 1) {
            draw_args.count_checked.fetch_add(1, std::memory_order_relaxed);
            if (words[1] != snapshot.api_count) {
                draw_args.count_bad.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return;
    }
    if (op == 0x27) { // DRAW_INDEX_2: header, max size, base, address hi, count, initiator
        draw_args.count_checked.fetch_add(1, std::memory_order_relaxed);
        if (words[4] != snapshot.api_count) {
            draw_args.count_bad.fetch_add(1, std::memory_order_relaxed);
        }
        if (snapshot.kind == 2) {
            draw_args.addr_checked.fetch_add(1, std::memory_order_relaxed);
            const u64 addr = u64(words[2]) | (u64(words[3]) << 32);
            if ((snapshot.api_addr & ~u64(1)) != addr) {
                draw_args.addr_bad.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return;
    }
    if (op == 0x35) { // DRAW_INDEX_OFFSET_2: header, max size, offset, count, initiator
        draw_args.offset_calls.fetch_add(1, std::memory_order_relaxed);
    }
}

/// The PM4 packet that wrote each tracked register, and the API function behind it (0 when no
/// hooked call wrote that packet, 0xFFFFFFFF when it was changed after the call).
std::atomic<u32> reg_writer[ITracked];

struct CauseStat {
    std::atomic<u32> writer{0};
    std::atomic<u64> count{0};
};
CauseStat causes[GCount][kCauseSlots];
CauseStat probe_causes[kCauseSlots];
std::atomic<u64> why[GCount][3]; // 0 not hooked, 1 hooked but the rule differs, 2 inline/CE

void StoreProbeWriter(u32 writer) {
    u32 slot = (writer * 2654435761u >> 19) & (kCauseSlots - 1);
    for (u32 probe = 0; probe < 4; ++probe, slot = (slot + 1) & (kCauseSlots - 1)) {
        CauseStat& cause = probe_causes[slot];
        u32 known = cause.writer.load(std::memory_order_relaxed);
        if (known == writer) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (known == 0 && cause.writer.compare_exchange_strong(known, writer)) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (probe == 3) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void RecordCause(Group group, u32 index) {
    const u32 writer = reg_writer[index].load(std::memory_order_relaxed);
    u32 slot = (writer * 2654435761u >> 19) & (kCauseSlots - 1);
    for (u32 probe = 0; probe < 4; ++probe, slot = (slot + 1) & (kCauseSlots - 1)) {
        CauseStat& cause = causes[group][slot];
        u32 known = cause.writer.load(std::memory_order_relaxed);
        if (known == writer) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (known == 0 && cause.writer.compare_exchange_strong(known, writer)) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (probe == 3) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const u32 category =
        writer == 0 || writer == kWriterChanged ? 2 : (WantsOffset(writer) ? 1 : 0);
    why[group][category].fetch_add(1, std::memory_order_relaxed);
}

void NoteExample(Group group, u64 packet, u32 op, u32 index, u32 expected, u32 actual) {
    Example& example = examples[group];
    if (example.has.exchange(1, std::memory_order_relaxed) == 0) {
        example.packet.store(packet, std::memory_order_relaxed);
        example.op.store(op, std::memory_order_relaxed);
        example.index.store(index, std::memory_order_relaxed);
        example.expected.store(expected, std::memory_order_relaxed);
        example.actual.store(actual, std::memory_order_relaxed);
        if (index < ITracked) {
            example.api_writer.store(api_writer[index].load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
            example.api_cb.store(api_cb[index].load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
        }
        example.draw_cb.store(compare_cb.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
    }
}

void CheckIndex(Group group, const State& state, u32 index, const u32* regs, u64 packet, u32 op,
                bool& all) {
    if (!state.Has(index)) {
        return;
    }
    const u32 expected = state.value[index];
    const u32 actual = regs[TrackedWord(index)];
    group_stats[group].checks.fetch_add(1, std::memory_order_relaxed);
    if (expected != actual) {
        group_stats[group].mismatches.fetch_add(1, std::memory_order_relaxed);
        if (api_cb[index].load(std::memory_order_relaxed) !=
            compare_cb.load(std::memory_order_relaxed)) {
            group_stats[group].other_cb.fetch_add(1, std::memory_order_relaxed);
        }
        RecordCause(group, index);
        NoteExample(group, packet, op, index, expected, actual);
        all = false;
    }
}

void CheckRange(Group group, const State& state, u32 first, u32 last, const u32* regs, u64 packet,
                u32 op, bool& all) {
    for (u32 index = first; index < last; ++index) {
        CheckIndex(group, state, index, regs, packet, op, all);
    }
}

void CheckDrawArgs(const Snapshot& snapshot, const u32* words, u64 packet, bool& all) {
    const u32 op = snapshot.op;
    if (snapshot.kind == 1 && op == 0x2D) { // drawIndexAuto: body[0] is the index count
        const u32 expected = snapshot.api_count;
        const u32 actual = words[1];
        group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
        if (expected != actual) {
            group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
            NoteExample(GDrawArgs, packet, op, 0xFFFFFFFFu, expected, actual);
            all = false;
        }
        return;
    }
    if ((snapshot.kind == 2 || snapshot.kind == 3) && op == 0x27) { // DRAW_INDEX_2
        const u32 expected_count = snapshot.api_count;
        // DRAW_INDEX_2: max size, base low, base high, index count, draw initiator.
        const u32 actual_count = words[4];
        group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
        if (expected_count != actual_count) {
            group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
            NoteExample(GDrawArgs, packet, op, 0xFFFFFFFEu, expected_count, actual_count);
            all = false;
        }
        if (snapshot.kind == 2) {
            const u64 expected_addr = snapshot.api_addr & ~u64(1);
            const u64 actual_addr = u64(words[2]) | (u64(words[3]) << 32);
            group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
            if (expected_addr != actual_addr) {
                group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
                NoteExample(GDrawArgs, packet, op, 0xFFFFFFFDu, u32(expected_addr),
                            u32(actual_addr));
                all = false;
            }
        }
    }
}

} // namespace

void CompareReadyProbe(const Snapshot& snapshot, const u32* words, const u32* regs) {
    const State& state = snapshot.state;
    probe_stat.draws.fetch_add(1, std::memory_order_relaxed);
    bool full = true;
    bool full_strict = true;
    bool used_inherited = false;
    u32 failed_mask = 0;
    const u32 color_target_mask = regs[TrackedWord(ITargetMask)];
    u32 seen_mask = 0;
    u32 seen_writers[8]{};
    u32 seen_count = 0;
    for (u32 group = 0; group < PGCount; ++group) {
        if (group == PGDrawArgs) {
            probe_stat.group_complete[PGDrawArgs].fetch_add(1, std::memory_order_relaxed);
            CheckReadyDrawArgs(snapshot, words);
            continue;
        }
        bool ok = true;
        bool ok_strict = true;
        u32 group_cause = 0;
        for (const ProbeRange& range : kProbeRanges[group]) {
            for (u32 i = 0; i < range.count; ++i) {
                const u32 index = range.first + i;
                if (group == PGColorTargets && index >= IColor && index < IColor + kColorTracked) {
                    const u32 slot = (index - IColor) / kColorRegs;
                    if (((color_target_mask >> slot) & 1u) == 0) {
                        continue;
                    }
                }
                const u8 origin = state.origin[index];
                if (origin == 0) {
                    if (regs[TrackedWord(index)] == 0) {
                        probe_stat.words_default[group].fetch_add(1, std::memory_order_relaxed);
                        ok_strict = false;
                        continue;
                    }
                    probe_stat.words_unknown[group].fetch_add(1, std::memory_order_relaxed);
                    probe_stat.word_unknown[index].fetch_add(1, std::memory_order_relaxed);
                    const u32 unknown_writer = reg_writer[index].load(std::memory_order_relaxed);
                    probe_stat.word_unknown_pm4[index][WriterClass(unknown_writer)].fetch_add(
                        1, std::memory_order_relaxed);
                    NoteProbeWriter(unknown_writer, seen_mask,
                                    seen_writers, seen_count, group_cause);
                    ok = false;
                    ok_strict = false;
                    continue;
                }
                if (state.value[index] != regs[TrackedWord(index)]) {
                    probe_stat.words_mismatch[group].fetch_add(1, std::memory_order_relaxed);
                    probe_stat.word_mismatch[index].fetch_add(1, std::memory_order_relaxed);
                    const u32 api_w = api_writer[index].load(std::memory_order_relaxed);
                    const u32 pm4_w = reg_writer[index].load(std::memory_order_relaxed);
                    const u32 api_class = origin == 2 ? 1u : api_w == kFoldedWriter ? 2u : 0u;
                    probe_stat.word_mismatch_origin[index][api_class].fetch_add(
                        1, std::memory_order_relaxed);
                    std::atomic<u64>& by_origin =
                        api_class == 1 ? probe_stat.mismatch_inherited[group]
                                       : api_class == 2 ? probe_stat.mismatch_stream[group]
                                                        : probe_stat.mismatch_api[group];
                    by_origin.fetch_add(1, std::memory_order_relaxed);
                    const u32 pm4_class = WriterClass(pm4_w);
                    probe_stat.word_mismatch_pm4[index][pm4_class].fetch_add(
                        1, std::memory_order_relaxed);
                    std::atomic<u64>& by_pm4 =
                        pm4_class == 0 ? probe_stat.mismatch_pm4_inline[group]
                                       : pm4_class == 2 ? probe_stat.mismatch_pm4_changed[group]
                                                        : probe_stat.mismatch_pm4_fn[group];
                    by_pm4.fetch_add(1, std::memory_order_relaxed);
                    ok = false;
                    ok_strict = false;
                    continue;
                }
                probe_stat.words_ok[group].fetch_add(1, std::memory_order_relaxed);
                if (origin == 2) {
                    probe_stat.words_inherited[group].fetch_add(1, std::memory_order_relaxed);
                    used_inherited = true;
                    ok_strict = false;
                }
            }
        }
        if (ok) {
            probe_stat.group_complete[group].fetch_add(1, std::memory_order_relaxed);
        } else {
            full = false;
            failed_mask |= u32(1) << group;
        }
        if (!ok_strict) {
            full_strict = false;
        }
        if ((group_cause & kProbeCauseInline) != 0) {
            probe_stat.cause_inline[group].fetch_add(1, std::memory_order_relaxed);
        }
        if ((group_cause & kProbeCauseChanged) != 0) {
            probe_stat.cause_changed[group].fetch_add(1, std::memory_order_relaxed);
        }
        if ((group_cause & kProbeCauseWriter) != 0) {
            probe_stat.cause_writer[group].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (full) {
        probe_stat.full.fetch_add(1, std::memory_order_relaxed);
    } else if ((failed_mask & (failed_mask - 1)) == 0) {
        const u32 group = u32(__builtin_ctz(failed_mask));
        if (group < PGCount) {
            probe_stat.full_without[group].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (full_strict) {
        probe_stat.full_strict.fetch_add(1, std::memory_order_relaxed);
    }
    if (used_inherited) {
        probe_stat.inherited.fetch_add(1, std::memory_order_relaxed);
    }
    for (u32 i = 0; i < seen_count; ++i) {
        StoreProbeWriter(seen_writers[i]);
    }
}

void CompareShadowDraw(const Snapshot& snapshot, u64 packet, u32 op, const u32* words,
                       const u32* reg_array) {
    compared.fetch_add(1, std::memory_order_relaxed);
    compare_cb.store(snapshot.cb, std::memory_order_relaxed);
    bool all = true;
    const State& state = snapshot.state;
    // The shader block: SPI_SHADER_PGM_LO/HI/RSRC1/2 and USER_DATA_0..15 of each stage.
    for (u32 index : {0u, 1u, 2u, 3u, 20u, 21u, 22u, 23u}) {
        CheckIndex(GProgram, state, index, reg_array, packet, op, all);
    }
    for (u32 index = 4; index < 20; ++index) {
        CheckIndex(GUserData, state, index, reg_array, packet, op, all);
    }
    for (u32 index = 24; index < 40; ++index) {
        CheckIndex(GUserData, state, index, reg_array, packet, op, all);
    }
    CheckRange(GColor, state, IColor, IDepth, reg_array, packet, op, all);
    CheckRange(GDepth, state, IDepth, IBlend, reg_array, packet, op, all);
    CheckRange(GBlend, state, IBlend, IDepthControl, reg_array, packet, op, all);
    CheckRange(GDepthControl, state, IDepthControl, IColorControl, reg_array, packet, op, all);
    CheckRange(GColorControl, state, IColorControl, IScissor, reg_array, packet, op, all);
    CheckRange(GScissor, state, IScissor, ITargetMask, reg_array, packet, op, all);
    CheckRange(GTargetMask, state, ITargetMask, IPrimitive, reg_array, packet, op, all);
    CheckRange(GPrimitive, state, IPrimitive, IInstances, reg_array, packet, op, all);
    CheckRange(GInstances, state, IInstances, IViewport, reg_array, packet, op, all);
    CheckRange(GViewport, state, IViewport, IViewport + kViewportTracked, reg_array, packet, op, all);
    CheckDrawArgs(snapshot, words, packet, all);
    if (all) {
        full_match.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteRegisterPacketImpl(u32 first_reg, u32 count, u64 packet) {
    const u32 writer = BbGnmHooks::WriterOffset(packet);
    for (u32 k = 0; k < count; ++k) {
        const int index = TrackedIndex(first_reg + k);
        if (index >= 0) {
            reg_writer[index].store(writer, std::memory_order_relaxed);
        }
    }
}

void NoteProbeUnmatchedReady() {
    probe_stat.unmatched.fetch_add(1, std::memory_order_relaxed);
}

void ReportShadow(double tsc_hz) {
    const u64 draws = api_draws.exchange(0);
    const u64 no_packet = api_draws_no_packet.exchange(0);
    const u64 never = api_draws_never_compared.exchange(0);
    const u64 cycles = hook_cycles.exchange(0);
    const u64 samples = hook_samples.exchange(0);
    const u64 pm4 = pm4_draws.exchange(0);
    const u64 cmp = compared.exchange(0);
    const u64 full = full_match.exchange(0);
    const u64 unmatched = unmatched_pm4.exchange(0);
    const u64 ud_ok = user_data_applied.exchange(0);
    const u64 ud_bad = user_data_rejected.exchange(0);

    const double percent = cmp ? 100.0 * double(full) / double(cmp) : 0.0;
    std::printf("Gnm shadow: %llu direct draws from the API, %llu PM4 direct draws, "
                "%llu compared, %.2f%% full match; %llu PM4 draws without a snapshot\n",
                (unsigned long long)draws, (unsigned long long)pm4, (unsigned long long)cmp,
                percent, (unsigned long long)unmatched);
    if (no_packet || never) {
        std::printf("  API draws without a draw packet in the call: %llu; snapshots overwritten "
                    "before the GPU thread saw them: %llu\n",
                    (unsigned long long)no_packet, (unsigned long long)never);
    }
    if (samples != 0 && tsc_hz > 0.0) {
        const double ns = double(cycles) / double(samples) / tsc_hz * 1.0e9;
        const double per_draw = draws ? double(cycles) * 16.0 / double(draws) / tsc_hz * 1.0e6
                                      : 0.0;
        std::printf("  hook cost: %.1f ns per sampled call (1 in 16; %llu samples), "
                    "%.3f us per API draw\n",
                    ns, (unsigned long long)samples, per_draw);
    } else {
        std::printf("  hook cost: not measured yet\n");
    }
    if (ud_ok || ud_bad) {
        std::printf("  user data by slot: %llu applied, %llu with an unknown register\n",
                    (unsigned long long)ud_ok, (unsigned long long)ud_bad);
    }

    struct Row {
        Group group;
        u64 mismatches;
        u64 checks;
    };
    const auto rows = std::make_unique<Row[]>(GCount);
    u32 row_count = 0;
    for (u32 group = 0; group < GCount; ++group) {
        const u64 checks = group_stats[group].checks.exchange(0);
        const u64 mismatches = group_stats[group].mismatches.exchange(0);
        if (mismatches != 0) {
            rows[row_count++] = {Group(group), mismatches, checks};
        }
    }
    std::sort(rows.get(), rows.get() + row_count,
              [](const Row& a, const Row& b) { return a.mismatches > b.mismatches; });
    for (u32 i = 0; i < row_count && i < 5; ++i) {
        const Row& row = rows[i];
        const double bad = row.checks ? 100.0 * double(row.mismatches) / double(row.checks) : 0.0;
        Example& example = examples[row.group];
        std::printf("  %s: %llu of %llu words differ (%.1f%%)", GroupName[row.group],
                    (unsigned long long)row.mismatches, (unsigned long long)row.checks, bad);
        if (example.has.exchange(0) != 0) {
            std::printf("; e.g. draw %#llx op 0x%02x index 0x%x: state %#x, PM4 %#x, "
                        "API %#x on cb %#llx (draw cb %#llx)",
                        (unsigned long long)example.packet.load(), example.op.load(),
                        example.index.load(), example.expected.load(), example.actual.load(),
                        example.api_writer.load(), (unsigned long long)example.api_cb.load(),
                        (unsigned long long)example.draw_cb.load());
        }
        std::printf("\n");
        if (const u64 other = group_stats[row.group].other_cb.exchange(0)) {
            std::printf("    %llu mismatches last written on another command buffer\n",
                        (unsigned long long)other);
        }
        struct CauseRow {
            u32 writer;
            u64 count;
        };
        CauseRow cause_rows[kCauseSlots];
        u32 cause_count = 0;
        for (u32 slot = 0; slot < kCauseSlots; ++slot) {
            const u64 count = causes[row.group][slot].count.exchange(0, std::memory_order_relaxed);
            if (count != 0) {
                cause_rows[cause_count++] = {
                    causes[row.group][slot].writer.load(std::memory_order_relaxed), count};
            }
        }
        std::sort(cause_rows, cause_rows + cause_count,
                  [](const CauseRow& a, const CauseRow& b) { return a.count > b.count; });
        for (u32 k = 0; k < cause_count && k < 3; ++k) {
            const u32 writer = cause_rows[k].writer;
            const double share = row.mismatches
                                     ? 100.0 * double(cause_rows[k].count) / double(row.mismatches)
                                     : 0.0;
            std::printf("    %5.1f%% ", share);
            if (writer == 0) {
                std::printf("inline/CE/no API packet\n");
            } else if (writer == kWriterChanged) {
                std::printf("packet changed after the call\n");
            } else {
                std::printf("0x%07x %s\n", writer, WantsOffset(writer) ? "(hooked)" : "(not hooked)");
            }
        }
        const u64 not_hooked = why[row.group][0].exchange(0, std::memory_order_relaxed);
        const u64 hooked = why[row.group][1].exchange(0, std::memory_order_relaxed);
        const u64 inline_ce = why[row.group][2].exchange(0, std::memory_order_relaxed);
        if (not_hooked || hooked || inline_ce) {
            std::printf("    by cause: hooked rule %llu, not hooked %llu, inline/CE %llu\n",
                        (unsigned long long)hooked, (unsigned long long)not_hooked,
                        (unsigned long long)inline_ce);
        }
    }
    if (const u64 folds = fold_packets.exchange(0); folds != 0) {
        std::printf("  stream fold: %llu packets applied, %llu ranges stopped early\n",
                    (unsigned long long)folds,
                    (unsigned long long)fold_stops.exchange(0));
        for (u32 reason = 0; reason < 3; ++reason) {
            struct OpRow {
                u32 op;
                u64 count;
            };
            OpRow ops[256];
            u32 op_count = 0;
            for (u32 op = 0; op < 256; ++op) {
                const u64 count = fold_stop_kind[reason][op].exchange(0);
                if (count != 0) {
                    ops[op_count++] = {op, count};
                }
            }
            std::sort(ops, ops + op_count,
                      [](const OpRow& a, const OpRow& b) { return a.count > b.count; });
            for (u32 k = 0; k < op_count && k < 3; ++k) {
                std::printf("    stopped (%u) at %s 0x%02x: %llu\n", reason,
                            reason == 1 && ops[k].op == 0xFF ? "not type 3" : "op", ops[k].op,
                            (unsigned long long)ops[k].count);
            }
        }
    }
    for (u32 group = 0; group < GCount; ++group) {
        examples[group].has.store(0, std::memory_order_relaxed);
        group_stats[group].other_cb.store(0, std::memory_order_relaxed);
        for (u32 slot = 0; slot < kCauseSlots; ++slot) {
            causes[group][slot].count.store(0, std::memory_order_relaxed);
        }
        why[group][0].store(0, std::memory_order_relaxed);
        why[group][1].store(0, std::memory_order_relaxed);
        why[group][2].store(0, std::memory_order_relaxed);
    }
    if (unmatched != 0) {
        struct OpRow {
            u32 op;
            u64 count;
        };
        OpRow ops[256];
        u32 op_count = 0;
        for (u32 op = 0; op < 256; ++op) {
            if (const u64 count = unmatched_by_op[op].exchange(0)) {
                ops[op_count++] = {op, count};
            }
        }
        std::sort(ops, ops + op_count,
                  [](const OpRow& a, const OpRow& b) { return a.count > b.count; });
        for (u32 i = 0; i < op_count && i < 5; ++i) {
            std::printf("  no API snapshot: opcode 0x%02x, %llu draws\n", ops[i].op,
                        (unsigned long long)ops[i].count);
        }
    }
    std::fflush(stdout);
}

#if defined(BB_GNM_STATE_TEST)
void ResetProbeForTest() {
    for (GroupStat& stat : group_stats) {
        stat.checks.store(0);
        stat.mismatches.store(0);
    }
    for (Example& example : examples) {
        example.has.store(0);
    }
    for (auto& writer : reg_writer) {
        writer.store(0);
    }
    for (auto& group : causes) {
        for (CauseStat& cause : group) {
            cause.writer.store(0);
            cause.count.store(0);
        }
    }
    for (auto& group : why) {
        for (auto& count : group) {
            count.store(0);
        }
    }
    for (auto& slot : probe_causes) {
        slot.writer.store(0);
        slot.count.store(0);
    }
    probe_stat.draws.store(0);
    probe_stat.full.store(0);
    probe_stat.full_strict.store(0);
    probe_stat.inherited.store(0);
    probe_stat.unmatched.store(0);
    for (u32 i = 0; i < PGCount; ++i) {
        probe_stat.group_complete[i].store(0);
        probe_stat.words_ok[i].store(0);
        probe_stat.words_inherited[i].store(0);
        probe_stat.words_default[i].store(0);
        probe_stat.words_unknown[i].store(0);
        probe_stat.words_mismatch[i].store(0);
        probe_stat.cause_inline[i].store(0);
        probe_stat.cause_changed[i].store(0);
        probe_stat.cause_writer[i].store(0);
        probe_stat.full_without[i].store(0);
        probe_stat.mismatch_api[i].store(0);
        probe_stat.mismatch_inherited[i].store(0);
        probe_stat.mismatch_stream[i].store(0);
        probe_stat.mismatch_pm4_inline[i].store(0);
        probe_stat.mismatch_pm4_fn[i].store(0);
        probe_stat.mismatch_pm4_changed[i].store(0);
    }
    for (u32 i = 0; i < ITracked; ++i) {
        probe_stat.word_unknown[i].store(0);
        probe_stat.word_mismatch[i].store(0);
        for (u32 k = 0; k < 3; ++k) {
            probe_stat.word_unknown_pm4[i][k].store(0);
            probe_stat.word_mismatch_pm4[i][k].store(0);
        }
        for (u32 k = 0; k < 3; ++k) {
            probe_stat.word_mismatch_origin[i][k].store(0);
        }
    }
    draw_args.count_checked.store(0);
    draw_args.count_bad.store(0);
    draw_args.addr_checked.store(0);
    draw_args.addr_bad.store(0);
    draw_args.offset_calls.store(0);
}

std::uint64_t TestMismatches(unsigned group) {
    return group < GCount ? group_stats[group].mismatches.load() : 0;
}
#endif

} // namespace Detail

void ReportReadyProbe(double tsc_hz) {
    using namespace Detail;
    const u64 draws = probe_stat.draws.exchange(0);
    const u64 full = probe_stat.full.exchange(0);
    const u64 full_strict = probe_stat.full_strict.exchange(0);
    const u64 inherited = probe_stat.inherited.exchange(0);
    const u64 unmatched = probe_stat.unmatched.exchange(0);
    const u64 calls = probe_calls.exchange(0);
    const u64 cycles = hook_cycles.exchange(0);
    const u64 samples = hook_samples.exchange(0);
    const u64 skipped = probe_fold_skipped.exchange(0);
    const u64 api_stored = api_draws.exchange(0);
    const u64 api_no_packet = api_draws_no_packet.exchange(0);
    const u64 api_overwritten = api_draws_never_compared.exchange(0);
    const u64 pm4 = pm4_draws.exchange(0);
    const auto pct = [&](u64 n) { return draws ? 100.0 * double(n) / double(draws) : 0.0; };
    std::printf("Gnm ready probe: %llu Ready-admitted draws with an API snapshot, %llu full API "
                "state (%.2f%%), %llu without inheritance (%.2f%%), %llu used inheritance; "
                "%llu Ready draws had no API snapshot; %llu hooked calls, %llu ranges not folded\n",
                (unsigned long long)draws, (unsigned long long)full, pct(full),
                (unsigned long long)full_strict, pct(full_strict), (unsigned long long)inherited,
                (unsigned long long)unmatched, (unsigned long long)calls,
                (unsigned long long)skipped);
    std::printf("  snapshots: %llu API draw packets stored, %llu calls without a draw packet, "
                "%llu overwritten before the GPU thread; %llu direct PM4 draws compared against; "
                "%llu calls had no command-buffer slot\n",
                (unsigned long long)api_stored, (unsigned long long)api_no_packet,
                (unsigned long long)api_overwritten, (unsigned long long)pm4,
                (unsigned long long)probe_dcb_miss.exchange(0));
    if (samples != 0 && tsc_hz > 0.0) {
        const double ns = double(cycles) / double(samples) / tsc_hz * 1.0e9;
        const double per_ready = draws ? double(cycles) * 16.0 / double(draws) / tsc_hz * 1.0e6
                                       : 0.0;
        std::printf("  hook cost: %.1f ns per sampled call (1 in 16; %llu samples), "
                    "%.3f us per Ready would-be draw\n",
                    ns, (unsigned long long)samples, per_ready);
    }
    for (u32 group = 0; group < PGCount; ++group) {
        const u64 complete = probe_stat.group_complete[group].exchange(0);
        const u64 ok = probe_stat.words_ok[group].exchange(0);
        const u64 inh = probe_stat.words_inherited[group].exchange(0);
        const u64 def = probe_stat.words_default[group].exchange(0);
        const u64 unknown = probe_stat.words_unknown[group].exchange(0);
        const u64 mismatch = probe_stat.words_mismatch[group].exchange(0);
        const u64 c_inline = probe_stat.cause_inline[group].exchange(0);
        const u64 c_changed = probe_stat.cause_changed[group].exchange(0);
        const u64 c_writer = probe_stat.cause_writer[group].exchange(0);
        std::printf("  %-20s complete %llu of %llu (%5.1f%%); words ok %llu, inherited %llu, "
                    "default 0 %llu, unknown %llu, differ %llu; draws cut: no API writer %llu, "
                    "changed after the call %llu, hooked writer differs %llu\n",
                    ProbeGroupName[group], (unsigned long long)complete,
                    (unsigned long long)draws, pct(complete), (unsigned long long)ok,
                    (unsigned long long)inh, (unsigned long long)def,
                    (unsigned long long)unknown, (unsigned long long)mismatch,
                    (unsigned long long)c_inline, (unsigned long long)c_changed,
                    (unsigned long long)c_writer);
    }
    for (u32 group = 0; group < PGCount; ++group) {
        if (const u64 n = probe_stat.full_without[group].exchange(0)) {
            std::printf("  full state if only %s were missing: %llu (%.1f%%)\n",
                        ProbeGroupName[group], (unsigned long long)n, pct(n));
        }
    }
    struct CauseRow {
        u32 writer;
        u64 count;
    };
    CauseRow rows[kCauseSlots];
    u32 row_count = 0;
    for (u32 slot = 0; slot < kCauseSlots; ++slot) {
        const u64 count = probe_causes[slot].count.exchange(0, std::memory_order_relaxed);
        if (count != 0) {
            rows[row_count++] = {probe_causes[slot].writer.load(std::memory_order_relaxed), count};
        }
    }
    std::sort(rows, rows + row_count,
              [](const CauseRow& a, const CauseRow& b) { return a.count > b.count; });
    if (row_count != 0) {
        std::printf("  top writers of words that are missing or differ (draws):\n");
    }
    for (u32 i = 0; i < row_count && i < 8; ++i) {
        const char* desc = BbGnmHooks::FunctionDesc(rows[i].writer);
        std::printf("    %#07x %-58s %llu draws\n", rows[i].writer, desc ? desc : "",
                    (unsigned long long)rows[i].count);
    }
    struct WordRow {
        u32 index;
        u64 unknown;
        u64 differ;
        u64 unknown_pm4[3];
        u64 origin[3];
        u64 pm4[3];
    };
    const auto words = std::make_unique<WordRow[]>(ITracked);
    const auto order = std::make_unique<u32[]>(ITracked);
    u32 word_count = 0;
    for (u32 i = 0; i < ITracked; ++i) {
        WordRow& row = words[word_count];
        row = WordRow{};
        row.index = i;
        row.unknown = probe_stat.word_unknown[i].exchange(0);
        row.differ = probe_stat.word_mismatch[i].exchange(0);
        if (row.unknown == 0 && row.differ == 0) {
            continue;
        }
        for (u32 k = 0; k < 3; ++k) {
            row.unknown_pm4[k] = probe_stat.word_unknown_pm4[i][k].exchange(0);
            row.pm4[k] = probe_stat.word_mismatch_pm4[i][k].exchange(0);
        }
        for (u32 k = 0; k < 3; ++k) {
            row.origin[k] = probe_stat.word_mismatch_origin[i][k].exchange(0);
        }
        order[word_count] = word_count;
        ++word_count;
    }
    const auto label = [](u32 word) -> const char* {
        static char text[32];
        if (word >= 0x2C0C && word <= 0x2C1B) {
            std::snprintf(text, sizeof(text), " (PS user data %u)", word - 0x2C0C);
            return text;
        }
        if (word >= 0x2C4C && word <= 0x2C5B) {
            std::snprintf(text, sizeof(text), " (VS user data %u)", word - 0x2C4C);
            return text;
        }
        return "";
    };
    const auto print_word = [&](u32 at, bool extended) {
        const WordRow& row = words[at];
        std::printf("    reg 0x%03x%s unknown %llu", TrackedWord(row.index), label(TrackedWord(row.index)),
                    (unsigned long long)row.unknown);
        if (extended) {
            std::printf(" (PM4 inline %llu, hooked %llu, changed %llu)",
                        (unsigned long long)row.unknown_pm4[0],
                        (unsigned long long)row.unknown_pm4[1],
                        (unsigned long long)row.unknown_pm4[2]);
        }
        std::printf(" differ %llu", (unsigned long long)row.differ);
        if (extended) {
            std::printf(" (API %llu, inherited %llu, stream %llu; PM4 inline %llu, hooked %llu, "
                        "changed %llu)",
                        (unsigned long long)row.origin[0], (unsigned long long)row.origin[1],
                        (unsigned long long)row.origin[2], (unsigned long long)row.pm4[0],
                        (unsigned long long)row.pm4[1], (unsigned long long)row.pm4[2]);
        }
        std::printf("\n");
    };
    std::sort(order.get(), order.get() + word_count, [&](u32 a, u32 b) {
        return words[a].unknown > words[b].unknown;
    });
    const u32 unknown_count = u32(std::count_if(order.get(), order.get() + word_count,
                                               [&](u32 at) { return words[at].unknown != 0; }));
    if (unknown_count != 0) {
        std::printf("  top words never written by libGnm (occurrences):\n");
        for (u32 i = 0; i < unknown_count && i < 20; ++i) {
            print_word(order[i], true);
        }
    }
    std::sort(order.get(), order.get() + word_count, [&](u32 a, u32 b) {
        return words[a].differ > words[b].differ;
    });
    const u32 differ_count = u32(std::count_if(order.get(), order.get() + word_count,
                                               [&](u32 at) { return words[at].differ != 0; }));
    if (differ_count != 0) {
        std::printf("  top words where the API value differs from PM4 (occurrences):\n");
        for (u32 i = 0; i < differ_count && i < 20; ++i) {
            print_word(order[i], true);
        }
    }
    for (const u32 detail_group :
         {PGUserData, PGPsInterface, PGColorTargets, PGVertex, PGViewportScissor}) {
        u32 detail_count = 0;
        for (u32 i = 0; i < word_count; ++i) {
            if (ProbeGroupOf(words[i].index) == int(detail_group)) {
                order[detail_count++] = i;
            }
        }
        if (detail_count == 0) {
            continue;
        }
        std::sort(order.get(), order.get() + detail_count, [&](u32 a, u32 b) {
            return words[a].unknown + words[a].differ > words[b].unknown + words[b].differ;
        });
        std::printf("  %s: top words (occurrences; never written / differs from PM4):\n",
                    ProbeGroupName[detail_group]);
        for (u32 i = 0; i < detail_count && i < 8; ++i) {
            print_word(order[i], true);
        }
    }
    std::printf("  draw args from the call's own packet: count checked %llu, differs %llu; "
                "address checked %llu, differs %llu; drawIndexOffset calls %llu (count/offset in "
                "the packet)\n",
                (unsigned long long)draw_args.count_checked.exchange(0),
                (unsigned long long)draw_args.count_bad.exchange(0),
                (unsigned long long)draw_args.addr_checked.exchange(0),
                (unsigned long long)draw_args.addr_bad.exchange(0),
                (unsigned long long)draw_args.offset_calls.exchange(0));
    std::fflush(stdout);
}

} // namespace BbGnmShadow
