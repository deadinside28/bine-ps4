// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "render/ready_admission_shadow.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "platform/ps4_common.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "resources/ready_draw_admission.h"
#include "shader/runtime_info.h"
#include "shim/gnm_state.h"

namespace Vulkan::ReadyAdmissionShadow {
namespace {

using BbGnmShadow::PassDraw;
using BbResources::AdmitReason;
using BbResources::AdmissionVerdict;

#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__aarch64__)
inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

constexpr u32 kSlots = 1u << 16;
constexpr u32 kSlotMask = kSlots - 1;

/// The scan's classes, in its own order (bbport_gnm_ready.cpp, `enum class Decision`).
enum ScanClass : u8 {
    ScanEarly = 0,
    ScanNoStageHeader,
    ScanNoCandidate,
    ScanHooks,
    ScanSeqEarly,
    ScanResolve,
    ScanUntrapped,
    ScanCe,
    ScanRegister,
    ScanProv,
    ScanSeqLate,
    ScanAdmitted,
    ScanClassCount,
};

const char* const kScanNames[ScanClassCount] = {
    "early", "no-stage", "no-candidate", "hooks", "seq-early", "resolve", "untrapped",
    "ce",    "register", "prov",        "seq-late", "admitted",
};

/// The record's rejecting classes: the scan's admission classes the record reproduces.
constexpr std::array<AdmitReason, 5> kStrictReasons{AdmitReason::Ce, AdmitReason::Resolve,
                                                    AdmitReason::Register, AdmitReason::Prov,
                                                    AdmitReason::Untrapped};

u32 StrictIndex(AdmitReason reason) {
    for (u32 i = 0; i < kStrictReasons.size(); ++i) {
        if (kStrictReasons[i] == reason) {
            return i;
        }
    }
    return kStrictReasons.size();
}

u32 StrictIndex(ScanClass cls) {
    switch (cls) {
    case ScanCe:
        return 0;
    case ScanResolve:
        return 1;
    case ScanRegister:
        return 2;
    case ScanProv:
        return 3;
    case ScanUntrapped:
        return 4;
    default:
        return kStrictReasons.size();
    }
}

const char* RecordName(AdmitReason reason) {
    switch (reason) {
    case AdmitReason::None:
        return "admitted";
    case AdmitReason::NoStage:
        return "no-stage";
    case AdmitReason::NoCandidate:
        return "no-candidate";
    case AdmitReason::Resolve:
        return "resolve";
    case AdmitReason::Untrapped:
        return "untrapped";
    case AdmitReason::Ce:
        return "ce";
    case AdmitReason::Register:
        return "register";
    case AdmitReason::Prov:
        return "prov";
    }
    return "?";
}

/// One draw's record verdict, kept until stage B joins it. The admitted set is reduced to the
/// scan's digest, so the join compares what the selection would read and not 8 stage copies.
struct Slot {
    std::atomic<u64> seq{0};
    u64 packet = 0;
    u64 stamp = 0;
    u64 digest = 0;
    u64 tsc = 0;
    u8 reason = u8(AdmitReason::NoStage);
    u8 admitted_count = 0;
};

std::array<Slot, kSlots> g_slots;

u64 SlotKey(u64 packet, u64 stamp) {
    return packet ^ (stamp * 0x9E3779B97F4A7C15ull);
}

/// The stage B classes, in the report's order. `admit` is the record's answer, `same` its class
/// when it refused with the scan's own class. Everything here is written from the stage B thread
/// only; the fold thread's counters live in FoldCounters because Report reads both.
struct Counters {
    u64 joined = 0;             ///< a record verdict and a scan decision met at stage B
    u64 scan_missing = 0;       ///< stage B looked, the scan's decision slot was gone
    u64 record_missing = 0;     ///< stage B looked, the record's slot was gone
    u64 record_unscored = 0;    ///< no-stage / no-candidate: the record cannot answer
    u64 record_nostage = 0;     ///< of those, the record saw no shader program at all
    u64 record_nocandidate = 0; ///< of those, nothing published for either program
    u64 scan_classes[ScanClassCount]{}; ///< every joined scan decision by class
    u64 both_admit = 0;         ///< both admitted the same stage set
    u64 admit_diff = 0;         ///< both admitted, the stage sets differ
    u64 admit_superset = 0;     ///< of those, the record admitted more stages
    u64 admit_subset = 0;       ///< of those, the record admitted fewer
    u64 admit_same_count = 0;   ///< of those, the same number of different stages
    u64 both_refuse_same = 0;   ///< both refused with the same class
    u64 both_refuse_diff = 0;   ///< both refused, the scan's class differs
    u64 false_admit[5]{};       ///< record admitted, the scan refused with a strict class
    u64 false_admit_after = 0;  ///< of those, the record verdict began after the scan published
    u64 timing_admit[ScanClassCount]{}; ///< record admitted, the scan refused on timing/publication
    u64 false_refuse[5]{};      ///< record refused, the scan admitted
    /// The plan's §2.3 question: stage B draws whose final pipeline carries gnm_unadmitted.
    u64 gnm_draws = 0;
    u64 gnm_scored = 0;         ///< of those, a record verdict that is not unscored
    u64 gnm_record_ready = 0;   ///< of those, the record would have admitted
    u64 stage_b_cycles = 0;     ///< joined draws only; the missing paths return before it
};

Counters g_c;

/// NoteRecorded runs on the fold thread, NoteStageBDraw/Report on stage B: the fold's half is
/// atomic so both threads can update and Report can take a consistent-enough window.
struct FoldCounters {
    std::atomic<u64> recorded{0};    ///< NoteRecorded calls while the flag is on
    std::atomic<u64> no_packet{0};   ///< recorded draws without a packet address
    std::atomic<u64> verdicts{0};    ///< record verdicts computed
    std::atomic<u64> hooks_unscored{0}; ///< no libGnm hooks: no verdict, no slot
    std::atomic<u64> cycles{0};
    std::atomic<u64> reasons[8]{};   ///< every record verdict by AdmitReason
};

FoldCounters g_f;

u64 DigestOf(const AdmissionVerdict& verdict) {
    u64 digest = 0;
    for (u32 i = 0; i < verdict.admitted_count && i < verdict.admitted.size(); ++i) {
        const BbResources::AdmittedStageView& stage = verdict.admitted[i];
        digest ^= BinePs4::HashCombine(BinePs4::HashCombine(stage.pgm_hash, stage.stage_state),
                                         u64(stage.sw_stage));
    }
    return digest;
}

ScanClass ClassOf(u32 reason, bool seq_rejected) {
    if (seq_rejected) {
        return ScanSeqLate;
    }
    if (reason >= u32(ScanClassCount)) {
        return ScanEarly;
    }
    return ScanClass(reason);
}

} // namespace

bool Enabled() {
    static const bool on = [] {
        const char* value = bb_env("BB_V2_READY_ADMIT_RECORD");
        return value != nullptr && std::strcmp(value, "shadow") == 0;
    }();
    return on;
}

void NoteRecorded(const PassDraw& draw) {
    if (!Enabled()) {
        return;
    }
    const u64 t0 = __rdtsc();
    g_f.recorded.fetch_add(1, std::memory_order_relaxed);
    if (draw.packet == 0) {
        g_f.no_packet.fetch_add(1, std::memory_order_relaxed);
        g_f.cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        return;
    }
    if ((BbGnmReady::SharpHooksInstalled() & BbGnmReady::kHookAllCovered) == 0) {
        // The scan refuses every draw before its provenance check; the record's own lib bits
        // would be meaningless, so the verdict is unscored (no slot is written).
        g_f.hooks_unscored.fetch_add(1, std::memory_order_relaxed);
        g_f.cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        return;
    }
    BbResources::RecordedDrawState state;
    state.vs_pgm = draw.vs_pgm;
    state.ps_pgm = draw.ps_pgm;
    state.vs_ud = draw.vs_ud;
    state.ps_ud = draw.ps_ud;
    state.vs_valid = draw.vs_ud_valid;
    state.ps_valid = draw.ps_ud_valid;
    state.vs_lib = draw.vs_ud_lib;
    state.ps_lib = draw.ps_ud_lib;
    state.stage_enable = draw.stage_enable;
    state.stage_enable_known = draw.stage_enable_known;
    state.aux_pgm = draw.aux_pgm;
    state.aux_ud = draw.aux_ud;
    state.aux_valid = draw.aux_ud_valid;
    state.aux_lib = draw.aux_ud_lib;
    const BbResources::StageVariantSource source{&BbGnmReady::VisitRecordedStages};
    const AdmissionVerdict verdict = BbResources::Admit(state, source);
    g_f.verdicts.fetch_add(1, std::memory_order_relaxed);
    g_f.reasons[u32(verdict.reason)].fetch_add(1, std::memory_order_relaxed);

    Slot& slot = g_slots[size_t(SlotKey(draw.packet, draw.stamp)) & kSlotMask];
    const u64 seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store((seq + 1u) | 1u, std::memory_order_release);
    slot.packet = draw.packet;
    slot.stamp = draw.stamp;
    slot.digest = DigestOf(verdict);
    slot.tsc = t0;
    slot.reason = u8(verdict.reason);
    slot.admitted_count = verdict.admitted_count;
    slot.seq.store(((seq + 1u) | 1u) + 1u, std::memory_order_release);
    g_f.cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

void NoteStageBDraw(std::uint64_t packet, std::uint64_t stamp, std::uint32_t ready_refusal) {
    if (!Enabled() || packet == 0) {
        return;
    }
    const u64 t0 = __rdtsc();
    constexpr std::uint32_t kReadyRefusalGateGnm = 25u;
    const bool gnm = ready_refusal == kReadyRefusalGateGnm;
    if (gnm) {
        ++g_c.gnm_draws;
    }

    BbGnmReady::DrawDecisionInfo decision;
    if (!BbGnmReady::PublishedDrawDecision(packet, stamp, decision)) {
        ++g_c.scan_missing;
        return;
    }
    // Copy the payload between the two seqlock loads: the writer may reuse the slot, and the
    // key comparison must name the same write the fields came from.
    const Slot& slot = g_slots[size_t(SlotKey(packet, stamp)) & kSlotMask];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    u8 reason = u8(AdmitReason::NoStage);
    u8 admitted_count = 0;
    u64 digest = 0;
    u64 record_tsc = 0;
    bool record_ok = (seq & 1u) == 0;
    if (record_ok) {
        const u64 slot_packet = slot.packet;
        const u64 slot_stamp = slot.stamp;
        reason = slot.reason;
        admitted_count = slot.admitted_count;
        digest = slot.digest;
        record_tsc = slot.tsc;
        record_ok = slot.seq.load(std::memory_order_acquire) == seq && slot_packet == packet &&
                    slot_stamp == stamp;
    }
    if (!record_ok) {
        ++g_c.record_missing;
        return;
    }
    ++g_c.joined;
    const ScanClass scan = ClassOf(u32(decision.reason), decision.seq_rejected);
    ++g_c.scan_classes[scan];
    const bool scan_admits = scan == ScanAdmitted;
    const bool record_admits = reason == u8(AdmitReason::None) && admitted_count != 0;
    const bool record_unscored =
        reason == u8(AdmitReason::NoStage) || reason == u8(AdmitReason::NoCandidate);
    const u32 gnm_strict = StrictIndex(scan);
    if (gnm && !record_unscored) {
        ++g_c.gnm_scored;
        if (record_admits) {
            ++g_c.gnm_record_ready;
        }
    }
    if (record_unscored) {
        ++g_c.record_unscored;
        if (reason == u8(AdmitReason::NoStage)) {
            ++g_c.record_nostage;
        } else {
            ++g_c.record_nocandidate;
        }
    } else if (record_admits) {
        if (scan_admits) {
            if (digest == decision.stage_digest && admitted_count == decision.admitted_count) {
                ++g_c.both_admit;
            } else {
                ++g_c.admit_diff;
                if (admitted_count > decision.admitted_count) {
                    ++g_c.admit_superset;
                } else if (admitted_count < decision.admitted_count) {
                    ++g_c.admit_subset;
                } else {
                    ++g_c.admit_same_count;
                }
            }
        } else if (gnm_strict < kStrictReasons.size()) {
            ++g_c.false_admit[gnm_strict];
            // The record runs on the fold thread, after the scan took its moment; a trap the
            // scan had not armed yet is the one timing-shaped way a strict class can disagree.
            if (record_tsc != 0 && decision.tsc != 0 && record_tsc > decision.tsc) {
                ++g_c.false_admit_after;
            }
        } else {
            ++g_c.timing_admit[scan];
        }
    } else {
        const u32 strict = StrictIndex(AdmitReason(reason));
        if (scan_admits) {
            ++g_c.false_refuse[strict < kStrictReasons.size() ? strict : 0];
        } else if (strict < kStrictReasons.size() && gnm_strict == strict) {
            ++g_c.both_refuse_same;
        } else {
            ++g_c.both_refuse_diff;
        }
    }
    g_c.stage_b_cycles += __rdtsc() - t0;
}

void Report() {
    if (!Enabled()) {
        return;
    }
    const Counters c = g_c;
    g_c = Counters{};
    const u64 fold_recorded = g_f.recorded.exchange(0, std::memory_order_relaxed);
    const u64 fold_no_packet = g_f.no_packet.exchange(0, std::memory_order_relaxed);
    const u64 fold_verdicts = g_f.verdicts.exchange(0, std::memory_order_relaxed);
    const u64 hooks_unscored = g_f.hooks_unscored.exchange(0, std::memory_order_relaxed);
    const u64 fold_cycles = g_f.cycles.exchange(0, std::memory_order_relaxed);
    std::array<u64, 8> record_reasons{};
    for (u32 i = 0; i < record_reasons.size(); ++i) {
        record_reasons[i] = g_f.reasons[i].exchange(0, std::memory_order_relaxed);
    }
    const double hz = double(BinePs4::Host::TscFrequency());
    const auto pct = [](u64 part, u64 whole) {
        return whole ? 100.0 * double(part) / double(whole) : 0.0;
    };
    const u64 scored = c.both_admit + c.admit_diff + c.both_refuse_same + c.both_refuse_diff;
    u64 timing_total = 0;
    for (u64 v : c.timing_admit) {
        timing_total += v;
    }
    u64 false_admit = 0;
    u64 false_refuse = 0;
    for (u64 v : c.false_admit) {
        false_admit += v;
    }
    for (u64 v : c.false_refuse) {
        false_refuse += v;
    }
    // The honest denominator: a false-admit/false-refuse is a disagreement, not an unscored
    // draw. Timing/publication verdicts stay outside (they are not comparable moments).
    const u64 scored_total = scored + false_admit + false_refuse;
    const u64 compared = scored_total + timing_total;
    std::printf("Ready admission from the record (BB_V2_READY_ADMIT_RECORD=shadow): recorded "
                "%llu, verdicts %llu (%llu without a packet, %llu hooks unscored), joined %llu; "
                "unscored %llu record (no-stage %llu, no-candidate %llu), %llu scan missing, "
                "%llu record missing\n",
                (unsigned long long)fold_recorded, (unsigned long long)fold_verdicts,
                (unsigned long long)fold_no_packet, (unsigned long long)hooks_unscored,
                (unsigned long long)c.joined, (unsigned long long)c.record_unscored,
                (unsigned long long)c.record_nostage, (unsigned long long)c.record_nocandidate,
                (unsigned long long)c.scan_missing, (unsigned long long)c.record_missing);
    std::printf("  all record verdicts by class:");
    for (u32 i = 0; i < record_reasons.size(); ++i) {
        if (record_reasons[i] != 0) {
            std::printf(" %s %llu", RecordName(AdmitReason(i)),
                        (unsigned long long)record_reasons[i]);
        }
    }
    std::printf("\n  scan decisions among joined:");
    for (u32 i = 0; i < ScanClassCount; ++i) {
        if (c.scan_classes[i] != 0) {
            std::printf(" %s %llu", kScanNames[i], (unsigned long long)c.scan_classes[i]);
        }
    }
    std::printf("\n  classes: admit agree %llu, different stage set %llu (record superset %llu, "
                "subset %llu, same count %llu); refuse same %llu, different class %llu; "
                "FALSE-ADMIT %llu, FALSE-REFUSE %llu\n",
                (unsigned long long)c.both_admit, (unsigned long long)c.admit_diff,
                (unsigned long long)c.admit_superset, (unsigned long long)c.admit_subset,
                (unsigned long long)c.admit_same_count, (unsigned long long)c.both_refuse_same,
                (unsigned long long)c.both_refuse_diff, (unsigned long long)false_admit,
                (unsigned long long)false_refuse);
    std::printf("  agreement: same class %.2f%%, same admit/refuse %.2f%%, of %llu compared "
                "(%llu scored incl. false-admit/refuse, %llu timing/publication)\n",
                pct(c.both_admit + c.both_refuse_same, compared),
                pct(c.both_admit + c.admit_diff + c.both_refuse_same + c.both_refuse_diff, compared),
                (unsigned long long)compared, (unsigned long long)scored_total,
                (unsigned long long)timing_total);
    std::printf("  false-admit by the scan's class:");
    bool any = false;
    for (u32 i = 0; i < kStrictReasons.size(); ++i) {
        if (c.false_admit[i] != 0) {
            std::printf(" %s %llu", RecordName(kStrictReasons[i]),
                        (unsigned long long)c.false_admit[i]);
            any = true;
        }
    }
    std::printf("%s; record verdict began after the scan published: %llu\n", any ? "" : " none",
                (unsigned long long)c.false_admit_after);
    std::printf("  record admits, scan refused on timing/publication:");
    any = false;
    for (u32 i = 0; i < ScanClassCount; ++i) {
        if (c.timing_admit[i] != 0) {
            std::printf(" %s %llu", kScanNames[i], (unsigned long long)c.timing_admit[i]);
            any = true;
        }
    }
    std::printf("%s\n", any ? "" : " none");
    std::printf("  false-refuse by the record's class:");
    any = false;
    for (u32 i = 0; i < kStrictReasons.size(); ++i) {
        if (c.false_refuse[i] != 0) {
            std::printf(" %s %llu", RecordName(kStrictReasons[i]),
                        (unsigned long long)c.false_refuse[i]);
            any = true;
        }
    }
    std::printf("%s\n", any ? "" : " none");
    std::printf("  plan 2.3, stage B draws with gnm_unadmitted: %llu, record verdict %llu, "
                "record would admit %llu (%.2f%% of the scored)\n",
                (unsigned long long)c.gnm_draws, (unsigned long long)c.gnm_scored,
                (unsigned long long)c.gnm_record_ready, pct(c.gnm_record_ready, c.gnm_scored));
    std::printf("  cost: record side %.1f ns/draw (fold thread, %llu), stage B side %.1f ns/draw "
                "(%llu joined)\n",
                fold_recorded && hz > 0.0 ? double(fold_cycles) / double(fold_recorded) / hz * 1e9
                                          : 0.0,
                (unsigned long long)fold_recorded,
                c.joined && hz > 0.0 ? double(c.stage_b_cycles) / double(c.joined) / hz * 1e9
                                     : 0.0,
                (unsigned long long)c.joined);
    std::fflush(stdout);
}

} // namespace Vulkan::ReadyAdmissionShadow
