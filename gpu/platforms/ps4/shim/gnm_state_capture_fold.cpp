// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_GNM_READY_CAPTURE=shadow submission folding, summary replay, async worker, and report.
#include "gnm_state_internal.h"

namespace BbGnmShadow::Detail {

// Declared in gnm_state_capture.cpp (shared across capture TUs via internal linkage? No, non-static).
extern std::atomic<u64> capture_hook_cycles;
extern std::atomic<u64> capture_hook_calls;
extern std::atomic<u64> capture_queue_cycles;
extern std::atomic<u64> capture_queue_jobs;
extern std::atomic<u64> capture_wait_timeouts;
extern std::atomic<u64> capture_submit_overrun;
extern std::atomic<u64> capture_resubmits;
extern std::atomic<u64> capture_overflow_cbs;
extern std::atomic<u64> capture_ranges_skipped;
extern std::atomic<u64> capture_published;
extern std::atomic<u64> capture_record_cycles;
extern std::atomic<u64> capture_record_calls;
extern std::atomic<u64> capture_nested;
extern std::atomic<u64> capture_nested_draws;
extern std::atomic<u64> capture_no_record_other_stamp;
extern std::atomic<u64> capture_publish_full;
extern std::atomic<u64> capture_base_bad;
extern std::atomic<u64> capture_v2_new_gens;
extern std::atomic<u64> capture_v2_evicted;
extern std::atomic<u64> capture_v2_markers;
extern std::atomic<u64> capture_v2_gen_bad;
extern std::atomic<u64> capture_summary_calls;
extern std::atomic<u64> capture_summary_ops;
extern std::atomic<u64> capture_summary_bad[kSummaryBadCount];
extern CaptureStat capture_stat;

thread_local bool tls_fold_lib_nop = false;
thread_local u32 tls_fold_lib_nop_dwords = 0;

namespace {

std::atomic<u64> diag_unmatched_draws{0};
std::atomic<u64> diag_unmatched_ready{0};
std::atomic<u64> diag_matched_ready_in_buffer{0};
std::atomic<u64> diag_matched_ready_marked{0};
std::atomic<u64> diag_unmatched_shown{0};
std::atomic<u64> diag_matched_shown{0};

enum class SubmitMiss : u32 {
    None = 0,
    NoUsedBuffer,
    NoOverlap,
    AlreadyFolded,
};

std::atomic<u64> capture_submit_miss_reason[4];

struct SubmissionDraws {
    u64 draws = 0;
    u64 ready = 0;
};

struct SummaryShadowDraw {
    u64 at = 0;
    u32 op = 0;
    BbResources::RecordedDrawState draw;
};

constexpr u32 kSummaryShadowDraws = 2048;

struct SummaryShadow {
    SummaryShadowDraw draws[kSummaryShadowDraws];
    u32 count = 0;
    u32 compared = 0;
    u32 extra = 0;
    bool active = false;
    bool has_final = false;
    FoldContext final_context;
};

thread_local std::unique_ptr<SummaryShadow> tls_summary_shadow;

struct FoldJob {
    std::shared_ptr<const void> keepalive;
    const u32* words = nullptr;
    u32 dwords = 0;
    u64 guest_dcb = 0;
    u64 stamp = 0;
    ReadyLookup ready_lookup = nullptr;
};

struct FoldQueue {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable idle;
    std::deque<FoldJob> jobs;
    u64 finished = 0;
    u64 enqueued = 0;
};

std::atomic<FoldQueue*> fold_queue{nullptr};

void PublishCaptureAt(CaptureGen& gen, u64 packet, u32 op, u64 stamp, bool ready,
                      ReadyLookup ready_lookup, SubmissionPublish* published) {
    CaptureDraw draw;
    draw.packet = packet;
    draw.op = u16(op);
    if (const CaptureMarker* marker = FindMarker(packet)) {
        draw.addr = marker->addr;
        draw.count = marker->count;
        draw.kind = marker->kind;
    } else {
        capture_v2_nomarker.fetch_add(1, std::memory_order_relaxed);
    }
    capture_draws.fetch_add(1, std::memory_order_relaxed);
    capture_v2_draws.fetch_add(1, std::memory_order_relaxed);
    if (ready) {
        if (published != nullptr) {
            ++published->ready;
        }
        bool refused = false;
        PublishCaptureRecord(draw, packet, stamp, RecordedStateOf(gen.state), refused);
        if (published != nullptr) {
            if (refused) {
                published->refused = true;
            } else {
                ++published->records;
            }
        }
    } else {
        RecordTable::NoteUnready(packet, stamp);
        capture_lookup_false.fetch_add(1, std::memory_order_relaxed);
        const u64 lshown = capture_v2_lookup_shown.fetch_add(1, std::memory_order_relaxed);
        if (lshown < 8 || (lshown >= 20000 && lshown < 20008)) {
            std::fprintf(stderr,
                         "capture: v2 lookup false at %#llx op %#x stamp %llu no-stamp %d marker "
                         "%d gen %llu range %#llx..%#llx cursor %#llx\n",
                         (unsigned long long)packet, (unsigned)op, (unsigned long long)stamp,
                         ready_lookup != nullptr ? int(ready_lookup(packet, 0)) : -1,
                         int(FindMarker(packet) != nullptr),
                         (unsigned long long)gen.generation, (unsigned long long)gen.lo,
                         (unsigned long long)gen.hi, (unsigned long long)gen.cursor);
        }
    }
}

bool PassRecordWorkersOn() noexcept {
    static const bool on = bb_env_on("BB_PASS_RECORD_WORKERS") != 0;
    return on;
}

bool AdmitWorkersOn(const FoldRecordHooks* hooks) noexcept {
    return hooks != nullptr && hooks->admit_workers != nullptr &&
           hooks->enqueue_draw != nullptr && hooks->end_submission != nullptr &&
           hooks->admit_workers(hooks->ctx) &&
           (pass_draw_sink.load(std::memory_order_relaxed) == nullptr || PassRecordWorkersOn());
}

void ShadowCompareDraw(u64 at, u32 op, const BbResources::RecordedDrawState& draw) {
    SummaryShadow* const shadow = tls_summary_shadow.get();
    if (shadow == nullptr || !shadow->active) {
        return;
    }
    capture_summary_compared.fetch_add(1, std::memory_order_relaxed);
    const u32 i = shadow->compared++;
    if (i >= shadow->count || shadow->draws[i].at != at) {
        capture_summary_draw_diff[0].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const SummaryShadowDraw& expected = shadow->draws[i];
    if (expected.op != op) {
        capture_summary_draw_diff[3].fetch_add(1, std::memory_order_relaxed);
    }
    const auto& a = expected.draw;
    if (a.vs_pgm != draw.vs_pgm || a.ps_pgm != draw.ps_pgm || a.aux_pgm != draw.aux_pgm ||
        a.stage_enable != draw.stage_enable || a.stage_enable_known != draw.stage_enable_known) {
        capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
    }
    bool ud = a.aux_ud != draw.aux_ud;
    for (u32 k = 0; k < 16; ++k) {
        ud |= a.vs_ud[k] != draw.vs_ud[k] || a.ps_ud[k] != draw.ps_ud[k];
    }
    if (ud) {
        capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
    }
    if (a.vs_valid != draw.vs_valid || a.ps_valid != draw.ps_valid ||
        a.vs_lib != draw.vs_lib || a.ps_lib != draw.ps_lib || a.aux_valid != draw.aux_valid ||
        a.aux_lib != draw.aux_lib) {
        capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
    }
}

bool FoldCaptureRange(CaptureGen& gen, u64 begin, u64 end, u64 publish_lo, u64 publish_hi,
                      u64 stamp, ReadyLookup ready_lookup, bool move_cursor, int depth,
                      bool executed, const u8* read_base, u64 guest_base,
                      SubmissionPublish* published = nullptr, bool prof = false,
                      SkipDrawFn skip_draw = nullptr) {
    const auto read_at = [&](u64 at) {
        return read_base != nullptr ? read_base + (at - guest_base)
                                    : reinterpret_cast<const u8*>(at);
    };
    const FoldRecordHooks* const hooks = FoldRecordHooksInstalled();
    const bool admit_workers = AdmitWorkersOn(hooks);
    const bool pass_workers =
        admit_workers && pass_draw_sink.load(std::memory_order_relaxed) != nullptr;
    bool complete = true;
    u64 at = begin;
    while (at + 8 <= end) {
        if (at < 0x10000) {
            capture_v2_gen_bad.fetch_add(1, std::memory_order_relaxed);
            complete = false;
            break;
        }
        if (depth < 2) {
            while (gen.extra_pos < gen.extra_count && gen.extras[gen.extra_pos].at <= at) {
                const CaptureExtra extra = gen.extras[gen.extra_pos++];
                if (!FoldCaptureRange(gen, extra.begin, extra.end, publish_lo, publish_hi, stamp,
                                      ready_lookup, false, depth + 1, false, read_base, guest_base,
                                      published, prof)) {
                    complete = false;
                }
                capture_v2_extra_folds.fetch_add(1, std::memory_order_relaxed);
            }
        }
        const u32 header = *reinterpret_cast<const u32*>(read_at(at));
        if ((header >> 30) == 2) {
            at += 4;
            continue;
        }
        if ((header >> 30) != 3) {
            if (move_cursor && at < publish_lo) {
                at = publish_lo & ~u64(3);
                capture_v2_prefix_skips.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            capture_v2_fold_stops.fetch_add(1, std::memory_order_relaxed);
            complete = false;
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > end) {
            capture_v2_fold_stops.fetch_add(1, std::memory_order_relaxed);
            complete = false;
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (op == 0x3F && depth < 6 && words >= 4) {
            const u32* const packet = reinterpret_cast<const u32*>(read_at(at));
            const u64 called = (u64(packet[1]) & ~u64(3)) | (u64(packet[2] & 0xFFFF) << 32);
            const u32 called_dwords = packet[3] & 0xFFFFFu;
            if (called >= 0x10000 && called_dwords >= 2 && called_dwords <= (1u << 20)) {
                const u64 called_end = called + u64(called_dwords) * 4;
                if (!FoldCaptureRange(gen, called, called_end, called, called_end, stamp,
                                      ready_lookup, false, depth + 1, executed, nullptr, 0,
                                      published, prof)) {
                    complete = false;
                }
                capture_v2_indirect.fetch_add(1, std::memory_order_relaxed);
            }
            if ((packet[3] & (1u << 20)) != 0) {
                break;
            }
            at += u64(words) * 4;
            continue;
        }
        PassEvent pass_event;
        if (executed && pass_event_sink.load(std::memory_order_relaxed) != nullptr &&
            ClassifyPassEvent(reinterpret_cast<const u32*>(read_at(at)), op, words - 2,
                              pass_event)) {
            pass_event.packet = at;
            pass_event.stamp = stamp;
            pass_event.op = op;
            if (pass_workers) {
                QueuePassEvent(stamp, pass_event);
            } else {
                PublishPassEvent(pass_event);
            }
        }
        if (prof) {
            CountFoldPackets();
        }
        const u64 t_apply = prof ? __rdtsc() : 0;
        if (pass_admit.load(std::memory_order_relaxed) ||
            fold_admit.load(std::memory_order_relaxed)) {
            NoteFoldedProvenance(gen.state, at, op, reinterpret_cast<const u32*>(read_at(at)),
                                 words - 2);
        }
        ApplyPacket(gen.state, reinterpret_cast<const u32*>(read_at(at)), op, words - 2, true);
        if (prof) {
            AddFoldPart(kFoldApply, __rdtsc() - t_apply);
        }
        if (IsDraw(op)) {
            if (skip_draw != nullptr && skip_draw(at)) {
                at += u64(words) * 4;
                continue;
            }
            const u64 t_verdict = prof ? __rdtsc() : 0;
            const u64 ib_lo = (publish_lo != gen.lo || publish_hi != gen.hi) ? publish_lo : 0;
            const u64 ib_hi = (publish_lo != gen.lo || publish_hi != gen.hi) ? publish_hi : 0;
            const BbResources::RecordedDrawState draw_state =
                RecordedStateOf(gen.state, gen.lo, gen.hi, ib_lo, ib_hi);
            if (admit_workers) {
                FoldDrawJob job;
                job.packet = at;
                job.stamp = stamp;
                job.op = op;
                job.record = at >= publish_lo && at < publish_hi;
                if (const CaptureMarker* marker = FindMarker(at)) {
                    job.index_addr = marker->addr;
                    job.count = marker->count;
                    job.kind = marker->kind;
                } else if (job.record) {
                    capture_v2_nomarker.fetch_add(1, std::memory_order_relaxed);
                }
                job.draw = draw_state;
                ShadowCompareDraw(at, op, job.draw);
                if (pass_workers && executed) {
                    PassDraw pass_draw;
                    BuildPassDraw(gen.state, at, stamp, op,
                                  reinterpret_cast<const u32*>(read_at(at)), false, pass_draw);
                    job.pass_draw_index = QueuePassDraw(stamp, pass_draw);
                }
                hooks->enqueue_draw(hooks->ctx, job);
            } else {
                const bool ready = hooks != nullptr && hooks->publish != nullptr
                                       ? hooks->publish(hooks->ctx, at, stamp, draw_state)
                                       : ready_lookup != nullptr && ready_lookup(at, stamp);
                ShadowCompareDraw(at, op, draw_state);
                if (prof) {
                    AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
                }
                if (at >= publish_lo && at < publish_hi) {
                    const u64 t_record = prof ? __rdtsc() : 0;
                    PublishCaptureAt(gen, at, op, stamp, ready, ready_lookup, published);
                    if (prof) {
                        AddFoldPart(kFoldRecord, __rdtsc() - t_record);
                    }
                }
                if (executed) {
                    const u64 t_pass = prof ? __rdtsc() : 0;
                    PublishPassDraw(gen.state, at, stamp, op,
                                    reinterpret_cast<const u32*>(read_at(at)), ready);
                    if (prof) {
                        AddFoldPart(kFoldPass, __rdtsc() - t_pass);
                    }
                }
            }
            if (admit_workers && prof) {
                AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
            }
        }
        at += u64(words) * 4;
    }
    if (move_cursor) {
        gen.cursor = at;
    }
    return complete;
}

CaptureGen* FindCaptureGenForSubmit(u64 lo, u64 hi, SubmitMiss* miss = nullptr) {
    CaptureGen* best = nullptr;
    bool saw_overlap = false;
    bool saw_folded = false;
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) == 0) {
            continue;
        }
        for (CaptureGen& gen : dcb.v2) {
            if (!gen.used || gen.hi < lo || gen.lo > hi) {
                continue;
            }
            saw_overlap = true;
            if (gen.started && gen.cursor > lo + 8) {
                saw_folded = true;
                continue;
            }
            if (best == nullptr || gen.generation > best->generation) {
                best = &gen;
            }
        }
    }
    if (miss != nullptr) {
        *miss = best != nullptr ? SubmitMiss::None
                : saw_folded      ? SubmitMiss::AlreadyFolded
                : saw_overlap     ? SubmitMiss::NoOverlap
                                  : SubmitMiss::NoUsedBuffer;
    }
    return best;
}

SubmissionDraws ScanSubmissionDraws(u64 guest_dcb, u32 dwords, u64 stamp, ReadyLookup ready_lookup) {
    SubmissionDraws out;
    if (guest_dcb == 0 || dwords == 0 || ready_lookup == nullptr) {
        return out;
    }
    const auto* words = reinterpret_cast<const u32*>(guest_dcb);
    for (u32 at = 0; at + 2 <= dwords;) {
        const u32 header = words[at];
        if ((header >> 30) == 2) {
            ++at;
            continue;
        }
        if ((header >> 30) != 3) {
            break;
        }
        const u32 n = ((header >> 16) & 0x3FFF) + 2;
        if (at + n > dwords) {
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (op == 0x27 || op == 0x2D || op == 0x35) {
            ++out.draws;
            if (ready_lookup(guest_dcb + u64(at) * 4, stamp)) {
                ++out.ready;
            }
        }
        at += n;
    }
    return out;
}

FoldContext FoldContextOf(const State& state) {
    FoldContext out;
    const auto copy_sh = [&](u32 sh_base, std::array<u32, 20>& words, u32& valid) {
        for (u32 i = 0; i < kShBlockWords; ++i) {
            if (state.Has(sh_base + i)) {
                words[i] = state.value[sh_base + i];
                valid |= 1u << i;
            }
        }
    };
    copy_sh(ISh, out.ps_words, out.ps_valid);
    copy_sh(ISh + kShBlockWords, out.vs_words, out.vs_valid);
    copy_sh(IShGs, out.gs_words, out.gs_valid);
    copy_sh(IShEs, out.es_words, out.es_valid);
    copy_sh(IShHs, out.hs_words, out.hs_valid);
    copy_sh(IShLs, out.ls_words, out.ls_valid);
    out.ps_lib = state.ps_ud_lib;
    out.vs_lib = state.vs_ud_lib;
    out.gs_lib = state.gs_ud_lib;
    out.es_lib = state.es_ud_lib;
    out.hs_lib = state.hs_ud_lib;
    out.ls_lib = state.ls_ud_lib;
    out.stage_enable =
        GeomTessOn() && state.Has(IDepthExtra + 7) ? state.value[IDepthExtra + 7] : 0u;
    out.stage_enable_known = (!GeomTessOn() || !state.stage_enable_invalidated) ? 1u : 0u;
    return out;
}

void ApplySummaryClear(State& state) {
    for (u32 i = 0; i < ITracked; ++i) {
        state.value[i] = capture_defaults[i];
        state.valid[i / 64] |= u64(1) << (i % 64);
        state.origin[i] = 1;
    }
    state.ps_ud_lib = 0xFFFF;
    state.vs_ud_lib = 0xFFFF;
    state.gs_ud_lib = 0xFFFF;
    state.es_ud_lib = 0xFFFF;
    state.hs_ud_lib = 0xFFFF;
    state.ls_ud_lib = 0xFFFF;
    state.stage_enable_invalidated = false;
}

void ApplySummaryLib(State& state, u32 written, u32 lib) {
    for (u32 i = 0; i < 16; ++i) {
        const u32 bit = 1u << i;
        if ((written & bit) == 0) {
            continue;
        }
        state.ps_ud_lib = (lib & bit) != 0 ? u16(state.ps_ud_lib | bit)
                                           : u16(state.ps_ud_lib & ~u16(bit));
    }
    for (u32 i = 0; i < 16; ++i) {
        const u32 bit = 1u << (16 + i);
        if ((written & bit) == 0) {
            continue;
        }
        state.vs_ud_lib = (lib & bit) != 0 ? u16(state.vs_ud_lib | (1u << i))
                                           : u16(state.vs_ud_lib & ~u16(1u << i));
    }
}

bool FoldSummaryRange(CaptureGen& fold, const CaptureSummaryLog& log, u32& pos, u64& at, u64 end,
                      u64 publish_lo, u64 publish_hi, u64 stamp, ReadyLookup ready_lookup,
                      SubmissionPublish* published, bool prof, bool publish,
                      SummaryShadow* shadow) {
    const FoldRecordHooks* const hooks = FoldRecordHooksInstalled();
    const bool admit_workers = AdmitWorkersOn(hooks);
    const bool provenance = pass_admit.load(std::memory_order_relaxed) ||
                            fold_admit.load(std::memory_order_relaxed);
    while (at < end) {
        if (pos + 2 > log.count) {
            return false;
        }
        const u32 span = log.words[pos];
        const u32 ops = log.words[pos + 1] & 0xFFu;
        const u32 entry_words = log.words[pos + 1] >> 8;
        if (span == 0 || (span & 3) != 0 || entry_words < 2 || pos + entry_words > log.count ||
            at + span > end) {
            return false;
        }
        u32 p = pos + 2;
        bool window_seen = false;
        for (u32 op_index = 0; op_index < ops; ++op_index) {
            if (p >= log.count) {
                return false;
            }
            const u32 opw = log.words[p++];
            const u32 kind = opw & 0xFFu;
            const u32 payload = opw >> 8;
            if (p + payload > log.count || p + payload > pos + entry_words) {
                return false;
            }
            if (kind == 1) {
                const u64 t_apply = prof ? __rdtsc() : 0;
                if (payload < 3) {
                    return false;
                }
                const u32 runs = log.words[p];
                const u32 written = log.words[p + 1];
                const u32 lib = log.words[p + 2];
                u32 v = p + 3;
                for (u32 run = 0; run < runs; ++run) {
                    const u32 head = log.words[v++];
                    const u32 first = head & 0xFFu;
                    const u32 count = head >> 8;
                    if (v + count > p + payload || first + count > ITracked) {
                        return false;
                    }
                    for (u32 k = 0; k < count; ++k) {
                        fold.state.Set(first + k, log.words[v++]);
                    }
                }
                if (provenance) {
                    ApplySummaryLib(fold.state, written, lib);
                }
                if (prof) {
                    AddFoldPart(kFoldApply, __rdtsc() - t_apply);
                }
                p += payload;
            } else if (kind == 2) {
                if (payload != 3) {
                    return false;
                }
                const u64 draw_at = u64(log.words[p]) | (u64(log.words[p + 1]) << 32);
                const u32 draw_op = log.words[p + 2];
                p += payload;
                const BbResources::RecordedDrawState draw_state =
                    RecordedStateOf(fold.state, fold.lo, fold.hi, 0, 0);
                if (!publish) {
                    if (shadow != nullptr && shadow->count < kSummaryShadowDraws) {
                        SummaryShadowDraw& out = shadow->draws[shadow->count++];
                        out.at = draw_at;
                        out.op = draw_op;
                        out.draw = draw_state;
                    }
                    continue;
                }
                const u64 t_verdict = prof ? __rdtsc() : 0;
                if (admit_workers) {
                    FoldDrawJob job;
                    job.packet = draw_at;
                    job.stamp = stamp;
                    job.op = draw_op;
                    job.record = draw_at >= publish_lo && draw_at < publish_hi;
                    if (const CaptureMarker* marker = FindMarker(draw_at)) {
                        job.index_addr = marker->addr;
                        job.count = marker->count;
                        job.kind = marker->kind;
                    } else if (job.record) {
                        capture_v2_nomarker.fetch_add(1, std::memory_order_relaxed);
                    }
                    job.draw = draw_state;
                    hooks->enqueue_draw(hooks->ctx, job);
                } else {
                    const bool ready = hooks != nullptr && hooks->publish != nullptr
                                           ? hooks->publish(hooks->ctx, draw_at, stamp, draw_state)
                                           : ready_lookup != nullptr &&
                                                 ready_lookup(draw_at, stamp);
                    if (prof) {
                        AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
                    }
                    if (draw_at >= publish_lo && draw_at < publish_hi) {
                        PublishCaptureAt(fold, draw_at, draw_op, stamp, ready, ready_lookup,
                                         published);
                    }
                }
                if (prof) {
                    AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
                }
            } else if (kind == 3) {
                if (payload != 0) {
                    return false;
                }
                const u64 t_apply = prof ? __rdtsc() : 0;
                ApplySummaryClear(fold.state);
                if (prof) {
                    AddFoldPart(kFoldApply, __rdtsc() - t_apply);
                }
                p += payload;
            } else if (kind == 4) {
                if (payload != 0) {
                    return false;
                }
                const u64 t_apply = prof ? __rdtsc() : 0;
                if (record_admission_masks) {
                    fold.state.valid.fill(0);
                    fold.state.ps_ud_lib = 0;
                    fold.state.vs_ud_lib = 0;
                    fold.state.gs_ud_lib = 0;
                    fold.state.es_ud_lib = 0;
                    fold.state.hs_ud_lib = 0;
                    fold.state.ls_ud_lib = 0;
                }
                if (prof) {
                    AddFoldPart(kFoldApply, __rdtsc() - t_apply);
                }
                p += payload;
            } else if (kind == 5) {
                if (payload != 1) {
                    return false;
                }
                tls_fold_lib_nop = true;
                tls_fold_lib_nop_dwords = log.words[p];
                p += payload;
                window_seen = true;
            } else {
                return false;
            }
        }
        if (!window_seen) {
            tls_fold_lib_nop = false;
            tls_fold_lib_nop_dwords = 0;
        }
        at += span;
        pos += entry_words;
    }
    return at == end;
}

void AdvanceSummaryCursor(CaptureGen& gen, u64 end) {
    if (gen.summary == nullptr || gen.summary->bad) {
        return;
    }
    const CaptureSummaryLog& log = *gen.summary;
    u32 pos = gen.summary_pos;
    u64 at = gen.summary_pos_at != 0 ? gen.summary_pos_at : gen.summary_at;
    if (at == 0) {
        return;
    }
    while (pos + 2 <= log.count && at < end) {
        const u32 span = log.words[pos];
        const u32 entry_words = log.words[pos + 1] >> 8;
        if (span == 0 || entry_words < 2 || pos + entry_words > log.count) {
            gen.summary->bad = true;
            return;
        }
        at += span;
        pos += entry_words;
    }
    gen.summary_pos = pos;
    gen.summary_pos_at = at;
}

void FoldSubmissionWords(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                         ReadyLookup ready_lookup, SkipDrawFn skip_draw = nullptr) {
    FlushShadowLibTickets();
    const u64 t0 = __rdtsc();
    capture_submissions.fetch_add(1, std::memory_order_relaxed);
    const u64 lo = guest_dcb;
    const u64 hi = lo + u64(dwords) * 4;
    const bool prof = FoldProfileOn();
    const u64 t_gen = prof ? __rdtsc() : 0;
    CaptureGen* found = nullptr;
    if (capture_async.load(std::memory_order_relaxed)) {
        capture_matched_submissions.fetch_add(1, std::memory_order_relaxed);
    } else {
        SubmitMiss miss = SubmitMiss::None;
        found = FindCaptureGenForSubmit(lo, hi, &miss);
        if (found != nullptr) {
            capture_matched_submissions.fetch_add(1, std::memory_order_relaxed);
        } else {
            capture_submit_misses.fetch_add(1, std::memory_order_relaxed);
            capture_submit_miss_reason[u32(miss)].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (prof) {
        AddFoldPart(kFoldGenLookup, __rdtsc() - t_gen);
    }
    CaptureGen fold;
    fold.base = lo;
    fold.lo = lo;
    fold.hi = hi;
    fold.cursor = lo;
    fold.started = true;
    const u64 t_state_in = prof ? __rdtsc() : 0;
    fold.state = stitched_context;
    if (prof) {
        AddFoldPart(kFoldStateIn, __rdtsc() - t_state_in);
    }
    SubmissionPublish published;
    u64 walk_begin = lo;
    bool complete = false;
    bool summary_done = false;
    if (SummaryMode() != 0) {
        if (!SummaryFoldReady()) {
            capture_summary_miss[capture_async.load(std::memory_order_relaxed) ? kSummaryMissAsync
                                                                              : kSummaryMissNotAdmitOnly]
                .fetch_add(1, std::memory_order_relaxed);
        } else if (found == nullptr || found->summary == nullptr) {
            capture_summary_miss[kSummaryMissNoGen].fetch_add(1, std::memory_order_relaxed);
        } else {
            CaptureSummaryLog& log = *found->summary;
            if (log.bad || log.count == 0) {
                capture_summary_miss[kSummaryMissBad].fetch_add(1, std::memory_order_relaxed);
            } else {
                u32 pos = found->summary_pos;
                u64 at = found->summary_pos_at != 0 ? found->summary_pos_at : found->summary_at;
                while (pos + 2 <= log.count && at < lo) {
                    const u32 span = log.words[pos];
                    const u32 entry_words = log.words[pos + 1] >> 8;
                    if (span == 0 || entry_words < 2 || pos + entry_words > log.count) {
                        log.bad = true;
                        at = 0;
                        break;
                    }
                    at += span;
                    pos += entry_words;
                }
                if (at != lo) {
                    capture_summary_miss[kSummaryMissStart].fetch_add(1, std::memory_order_relaxed);
                    found->summary_pos = pos;
                    found->summary_pos_at = at;
                    AdvanceSummaryCursor(*found, hi);
                } else if (SummaryMode() == 1) {
                    if (!tls_summary_shadow) {
                        tls_summary_shadow = std::make_unique<SummaryShadow>();
                    }
                    SummaryShadow& shadow = *tls_summary_shadow;
                    shadow.count = 0;
                    shadow.compared = 0;
                    shadow.extra = 0;
                    shadow.has_final = false;
                    shadow.active = false;
                    CaptureGen shadow_fold;
                    shadow_fold.base = lo;
                    shadow_fold.lo = lo;
                    shadow_fold.hi = hi;
                    shadow_fold.state = fold.state;
                    u32 shadow_pos = pos;
                    u64 shadow_at = at;
                    const bool saved_lib_nop = tls_fold_lib_nop;
                    const u32 saved_lib_nop_dwords = tls_fold_lib_nop_dwords;
                    const bool covered =
                        FoldSummaryRange(shadow_fold, log, shadow_pos, shadow_at, hi, lo, hi, stamp,
                                         ready_lookup, nullptr, prof, false, &shadow);
                    tls_fold_lib_nop = saved_lib_nop;
                    tls_fold_lib_nop_dwords = saved_lib_nop_dwords;
                    if (!covered) {
                        capture_summary_tails.fetch_add(1, std::memory_order_relaxed);
                    }
                    shadow.final_context = FoldContextOf(shadow_fold.state);
                    shadow.has_final = true;
                    shadow.active = true;
                    found->summary_pos = shadow_pos;
                    found->summary_pos_at = shadow_at;
                    AdvanceSummaryCursor(*found, hi);
                } else {
                    u32 summary_pos = pos;
                    u64 summary_at = at;
                    summary_done = FoldSummaryRange(fold, log, summary_pos, summary_at, hi, lo, hi,
                                                    stamp, ready_lookup, &published, prof, true,
                                                    nullptr);
                    found->summary_pos = summary_pos;
                    found->summary_pos_at = summary_at;
                    if (!summary_done) {
                        capture_summary_tails.fetch_add(1, std::memory_order_relaxed);
                        walk_begin = summary_at;
                    }
                    AdvanceSummaryCursor(*found, hi);
                }
            }
        }
    }
    const u64 t_walk = prof ? __rdtsc() : 0;
    if (!summary_done) {
        complete = FoldCaptureRange(fold, walk_begin, hi, lo, hi, stamp, ready_lookup, false, 0,
                                    true, reinterpret_cast<const u8*>(words), lo, &published,
                                    prof, skip_draw);
    } else {
        complete = true;
        capture_summary_folds.fetch_add(1, std::memory_order_relaxed);
    }
    if (tls_summary_shadow) {
        SummaryShadow& shadow = *tls_summary_shadow;
        if (shadow.active) {
            if (shadow.has_final) {
                const FoldContext words_context = FoldContextOf(fold.state);
                if (std::memcmp(&words_context, &shadow.final_context, sizeof(FoldContext)) != 0) {
                    capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (shadow.count > shadow.compared) {
                shadow.extra += shadow.count - shadow.compared;
                capture_summary_draw_diff[1].fetch_add(shadow.extra, std::memory_order_relaxed);
            }
            shadow.active = false;
        }
    }
    if (prof) {
        AddFoldPart(kFoldWalk, __rdtsc() - t_walk);
    }
    const u64 t_state_out = prof ? __rdtsc() : 0;
    stitched_context = fold.state;
    if (prof) {
        AddFoldPart(kFoldStateOut, __rdtsc() - t_state_out);
    }
    const u64 t_note = prof ? __rdtsc() : 0;
    const FoldRecordHooks* const hooks = FoldRecordHooksInstalled();
    const bool admit_workers = AdmitWorkersOn(hooks);
    if (PassEventSink const event_sink = pass_event_sink.load(std::memory_order_relaxed);
        event_sink != nullptr) {
        PassEvent submit_end{};
        submit_end.stamp = stamp;
        submit_end.cls = PassEventSubmitEnd;
        if (admit_workers && pass_draw_sink.load(std::memory_order_relaxed) != nullptr) {
            QueuePassEvent(stamp, submit_end);
        } else {
            event_sink(submit_end);
            pass_events_published.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!admit_workers) {
        RecordTable::NoteSubmission(stamp, u32(std::min<u64>(published.ready, 0xFFFFFFFFu)),
                                    u32(std::min<u64>(published.records, 0xFFFFFFFFu)),
                                    published.refused, complete);
    }
    if (prof) {
        AddFoldPart(kFoldNote, __rdtsc() - t_note);
    }
    if (hooks != nullptr && hooks->note_submission != nullptr) {
        const u64 t_mirror = prof ? __rdtsc() : 0;
        hooks->note_submission(hooks->ctx,
                               admit_workers ? complete : RecordTable::SubmissionCaptured(stamp),
                               admit_workers, FoldContextOf(stitched_context), words, dwords,
                               guest_dcb, stamp);
        if (prof) {
            AddFoldPart(kFoldMirror, __rdtsc() - t_mirror);
        }
    }
    if (admit_workers) {
        hooks->end_submission(hooks->ctx, stamp, complete);
    }
    capture_v2_folds.fetch_add(1, std::memory_order_relaxed);
    capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

void FoldWorker() {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), "bb:GnmFold");
#endif
    std::fprintf(stderr, "capture: async fold worker started (bb:GnmFold)\n");
    FoldQueue& queue = *fold_queue.load(std::memory_order_relaxed);
    for (;;) {
        FoldJob job;
        {
            std::unique_lock lock{queue.mutex};
            queue.wake.wait(lock, [&] { return !queue.jobs.empty(); });
            job = std::move(queue.jobs.front());
            queue.jobs.pop_front();
        }
        FoldSubmissionWords(job.words, job.dwords, job.guest_dcb, job.stamp, job.ready_lookup);
        {
            std::scoped_lock lock{queue.mutex};
            queue.finished = std::max(queue.finished, job.stamp);
            queue.idle.notify_all();
        }
    }
}

FoldQueue* CaptureFoldQueue() {
    FoldQueue* queue = fold_queue.load(std::memory_order_acquire);
    if (queue != nullptr) {
        return queue;
    }
    static std::mutex create_mutex;
    std::scoped_lock lock{create_mutex};
    queue = fold_queue.load(std::memory_order_relaxed);
    if (queue == nullptr) {
        queue = new FoldQueue;
        fold_queue.store(queue, std::memory_order_release);
        new std::thread(FoldWorker);
    }
    return queue;
}

void EnqueueFold(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                 ReadyLookup ready_lookup, std::shared_ptr<const void> keepalive) {
    const u64 t0 = __rdtsc();
    if (!keepalive) {
        auto snapshot = std::make_shared<std::vector<u32>>(words, words + dwords);
        words = snapshot->data();
        keepalive = std::move(snapshot);
    }
    FoldQueue* const queue = CaptureFoldQueue();
    {
        std::scoped_lock lock{queue->mutex};
        queue->jobs.push_back(
            FoldJob{std::move(keepalive), words, dwords, guest_dcb, stamp, ready_lookup});
        queue->enqueued = std::max(queue->enqueued, stamp);
    }
    queue->wake.notify_one();
    capture_queue_jobs.fetch_add(1, std::memory_order_relaxed);
    capture_queue_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

void CaptureObserveSubmissionV2(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                                ReadyLookup ready_lookup, std::shared_ptr<const void> keepalive,
                                SkipDrawFn skip_draw = nullptr) {
    const u64 lo = guest_dcb;
    const u64 hi = lo + u64(dwords) * 4;
    if (capture_async.load(std::memory_order_relaxed)) {
        EnqueueFold(words, dwords, guest_dcb, stamp, ready_lookup, std::move(keepalive));
        return;
    }
    if (FindCaptureGenForSubmit(lo, hi) == nullptr) {
        const u64 mshown = capture_v2_miss_shown.fetch_add(1, std::memory_order_relaxed);
        if ((mshown < 8 || (mshown >= 8000 && mshown < 8008)) && ready_lookup != nullptr) {
            const SubmissionDraws sd = ScanSubmissionDraws(lo, dwords, stamp, ready_lookup);
            std::fprintf(stderr,
                         "capture: v2 unmatched %#llx +%u dwords: %llu draws, %llu Ready\n",
                         (unsigned long long)lo, dwords, (unsigned long long)sd.draws,
                         (unsigned long long)sd.ready);
        }
    }
    FoldSubmissionWords(words, dwords, guest_dcb, stamp, ready_lookup, skip_draw);
}

bool AnyCaptureMarker(u64 packet) {
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) == 0) {
            continue;
        }
        const CaptureState& cap = dcb.capture;
        for (u32 d = 0; d < cap.draw_count; ++d) {
            if (cap.draws[d].packet == packet) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

void WaitForFoldedSubmission(u64 stamp) {
    if (!capture_enabled.load(std::memory_order_relaxed) ||
        !capture_async.load(std::memory_order_relaxed)) {
        return;
    }
    FoldQueue* const queue = fold_queue.load(std::memory_order_acquire);
    if (queue == nullptr) {
        return;
    }
    std::unique_lock lock{queue->mutex};
    if (stamp > queue->enqueued) {
        return;
    }
    if (!queue->idle.wait_for(lock, std::chrono::seconds(2),
                              [&] { return queue->finished >= stamp; })) {
        capture_wait_timeouts.fetch_add(1, std::memory_order_relaxed);
    }
}

bool FoldPendingImpl(u64 stamp) {
    if (!capture_enabled.load(std::memory_order_relaxed) ||
        !capture_async.load(std::memory_order_relaxed) || stamp == 0) {
        return false;
    }
    FoldQueue* const queue = fold_queue.load(std::memory_order_acquire);
    if (queue == nullptr) {
        return false;
    }
    std::scoped_lock lock{queue->mutex};
    if (stamp > queue->enqueued) {
        return false;
    }
    return queue->finished < stamp;
}

bool CaptureAsyncImpl() {
    return capture_enabled.load(std::memory_order_relaxed) &&
           capture_async.load(std::memory_order_relaxed);
}

void ReportCapture(double tsc_hz) {
    const u64 ready = capture_stat.ready_draws.exchange(0);
    const u64 compared = capture_stat.compared.exchange(0);
    const u64 no_record = capture_stat.no_record.exchange(0);
    const u64 full = capture_stat.full.exchange(0);
    const u64 full_strict = capture_stat.full_strict.exchange(0);
    const u64 draws = capture_draws.exchange(0);
    const u64 submissions = capture_submissions.exchange(0);
    const u64 hook_calls = capture_hook_calls.exchange(0);
    const u64 hook_cycles = capture_hook_cycles.exchange(0);
    const u64 submit_cycles = capture_submit_cycles.exchange(0);
    const u64 misses = capture_submit_misses.exchange(0);
    const u64 overrun = capture_submit_overrun.exchange(0);
    const u64 resubmits = capture_resubmits.exchange(0);
    const u64 overflow = capture_overflow_cbs.exchange(0);
    const u64 base_bad = capture_base_bad.exchange(0);
    const u64 publish_full = capture_publish_full.exchange(0);
    const RecordTable::Stats records = RecordTable::TakeStats();
    const u64 no_record_unready = capture_stat.no_record_unready.exchange(0);
    const u64 no_record_unfolded = capture_stat.no_record_unfolded.exchange(0);
    const u64 no_record_other_stamp = capture_no_record_other_stamp.exchange(0);
    const u64 any_stamp_scans = capture_any_stamp_scans.exchange(0);
    const auto pct = [&](u64 n) { return ready ? 100.0 * double(n) / double(ready) : 0.0; };
    std::printf("Gnm Ready capture: %llu submissions (%llu matched), %llu draws recorded, %llu "
                "published, %llu Ready draws at the GPU thread: %llu compared (%.2f%% with a "
                "record), %llu admission fields equal (%.2f%%), %llu all known (%.2f%%), %llu "
                "without a capture record (%llu sampled had one under another stamp)\n",
                (unsigned long long)submissions,
                (unsigned long long)capture_matched_submissions.exchange(0),
                (unsigned long long)draws, (unsigned long long)capture_published.exchange(0),
                (unsigned long long)ready, (unsigned long long)compared, pct(compared),
                (unsigned long long)full, pct(full), (unsigned long long)full_strict,
                pct(full_strict), (unsigned long long)no_record,
                (unsigned long long)no_record_other_stamp);
    std::printf("  record table: %llu slots (%llu grows), published %llu, consumed %llu, "
                "OVERWRITTEN UNREAD %llu, grow drops %llu, refused %llu; submissions noted %llu, "
                "uncaptured %llu; fold-before-decision notes %llu\n",
                (unsigned long long)records.slots, (unsigned long long)records.grows,
                (unsigned long long)records.published, (unsigned long long)records.consumed,
                (unsigned long long)records.overwritten_unread,
                (unsigned long long)records.dropped_on_grow, (unsigned long long)records.refused,
                (unsigned long long)records.submissions, (unsigned long long)records.uncaptured,
                (unsigned long long)records.unready);
    std::printf("  no record by reason: not Ready at fold %llu (set, may over-evict), never folded "
                "%llu; another stamp %llu (sampled: %llu misses scanned); refused publishes %llu\n",
                (unsigned long long)no_record_unready, (unsigned long long)no_record_unfolded,
                (unsigned long long)no_record_other_stamp, (unsigned long long)any_stamp_scans,
                (unsigned long long)publish_full);
    std::printf("  hook calls: %llu nested skipped (%llu of them draws); submit-time Ready lookup "
                "false for %llu draws\n",
                (unsigned long long)capture_nested.exchange(0),
                (unsigned long long)capture_nested_draws.exchange(0),
                (unsigned long long)capture_lookup_false.exchange(0));
    if (capture_version.load(std::memory_order_relaxed) == 2) {
        std::printf("  v2: %llu markers, %llu draws without a marker, %llu blocks (%llu evicted, "
                    "%llu bad base), %llu fold stops, %llu prefix skips, %llu extra folds, %llu "
                    "submission folds, %llu indirect buffers\n",
                    (unsigned long long)capture_v2_markers.exchange(0),
                    (unsigned long long)capture_v2_nomarker.exchange(0),
                    (unsigned long long)capture_v2_new_gens.exchange(0),
                    (unsigned long long)capture_v2_evicted.exchange(0),
                    (unsigned long long)capture_v2_gen_bad.exchange(0),
                    (unsigned long long)capture_v2_fold_stops.exchange(0),
                    (unsigned long long)capture_v2_prefix_skips.exchange(0),
                    (unsigned long long)capture_v2_extra_folds.exchange(0),
                    (unsigned long long)capture_v2_folds.exchange(0),
                    (unsigned long long)capture_v2_indirect.exchange(0));
    }
    if (SummaryMode() != 0) {
        std::printf("  hook summaries (%s): %llu calls, %llu ops; bad overflow %llu indirect %llu "
                    "allocate %llu gap %llu type %llu; folds %llu, tails %llu, miss async %llu "
                    "gen %llu start %llu bad %llu admit %llu; shadow compared %llu, diff "
                    "missing %llu extra %llu state %llu op %llu\n",
                    SummaryMode() == 1 ? "shadow" : "1",
                    (unsigned long long)capture_summary_calls.exchange(0),
                    (unsigned long long)capture_summary_ops.exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadOverflow].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadIndirect].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadAllocate].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadGap].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadType].exchange(0),
                    (unsigned long long)capture_summary_folds.exchange(0),
                    (unsigned long long)capture_summary_tails.exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissAsync].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissNoGen].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissStart].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissBad].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissNotAdmitOnly].exchange(0),
                    (unsigned long long)capture_summary_compared.exchange(0),
                    (unsigned long long)capture_summary_draw_diff[0].exchange(0),
                    (unsigned long long)capture_summary_draw_diff[1].exchange(0),
                    (unsigned long long)capture_summary_draw_diff[2].exchange(0),
                    (unsigned long long)capture_summary_draw_diff[3].exchange(0));
    } else {
        std::printf("  diag: unmatched submits carried %llu draws (%llu Ready); matched buffers "
                    "had %llu Ready draws in the stream, %llu published from markers\n",
                    (unsigned long long)diag_unmatched_draws.exchange(0),
                    (unsigned long long)diag_unmatched_ready.exchange(0),
                    (unsigned long long)diag_matched_ready_in_buffer.exchange(0),
                    (unsigned long long)diag_matched_ready_marked.exchange(0));
    }
    if (tsc_hz > 0.0) {
        const double ns_call = hook_calls ? double(hook_cycles) / double(hook_calls) / tsc_hz * 1e9
                                          : 0.0;
        const double hook_us = draws ? double(hook_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        const double submit_us = draws ? double(submit_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        const u64 queue_jobs = capture_queue_jobs.exchange(0);
        const u64 queue_cycles = capture_queue_cycles.exchange(0);
        const double queue_ns = queue_jobs ? double(queue_cycles) / double(queue_jobs) / tsc_hz * 1e9
                                           : 0.0;
        const double queue_us = draws ? double(queue_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        std::printf("  cost: %.1f ns per hooked call (%llu calls), game thread %.3f us/draw, "
                    "queue %llu jobs %.1f ns/job (%.3f us/draw), stitch %.3f us/draw, total on the "
                    "game threads %.3f us/draw, wait timeouts %llu\n",
                    ns_call, (unsigned long long)hook_calls, hook_us, (unsigned long long)queue_jobs,
                    queue_ns, queue_us, submit_us, hook_us + queue_us + (queue_jobs ? 0.0 : submit_us),
                    (unsigned long long)capture_wait_timeouts.load(std::memory_order_relaxed));
        const u64 record_calls = capture_record_calls.exchange(0);
        const u64 record_cycles = capture_record_cycles.exchange(0);
        const double record_ns =
            record_calls ? double(record_cycles) / double(record_calls) / tsc_hz * 1e9 : 0.0;
        const double record_us = draws ? double(record_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        std::printf("  record publish: %.1f ns per record (%llu records), fold thread %.3f us/draw\n",
                    record_ns, (unsigned long long)record_calls, record_us);
        if (FoldProfileOn()) {
            ReportFoldProfile(draws, submissions, tsc_hz);
        }
    } else {
        std::printf("  cost: not measured yet\n");
    }
    const u64 miss_nobuf =
        capture_submit_miss_reason[u32(SubmitMiss::NoUsedBuffer)].exchange(0);
    const u64 miss_nooverlap =
        capture_submit_miss_reason[u32(SubmitMiss::NoOverlap)].exchange(0);
    const u64 miss_folded =
        capture_submit_miss_reason[u32(SubmitMiss::AlreadyFolded)].exchange(0);
    std::printf("  chain: %llu submissions without a capture generation (no live generation "
                "%llu, no overlap %llu, already folded %llu; records are still folded from the "
                "submitted words), %llu resubmitted, %llu records past "
                "the buffer end, %llu overflowed buffers, %llu begin-pointer reads failed, "
                "%llu records published past the table, %llu call ranges "
                "not folded\n",
                (unsigned long long)misses, (unsigned long long)miss_nobuf,
                (unsigned long long)miss_nooverlap, (unsigned long long)miss_folded,
                (unsigned long long)resubmits,
                (unsigned long long)overrun, (unsigned long long)overflow,
                (unsigned long long)base_bad, (unsigned long long)publish_full,
                (unsigned long long)capture_ranges_skipped.exchange(0));
    const u64 args_checked = capture_stat.args_checked.exchange(0);
    const u64 args_bad = capture_stat.args_bad.exchange(0);
    std::printf("  draw args: %llu draws checked against the packet, %llu differ\n",
                (unsigned long long)args_checked, (unsigned long long)args_bad);
    for (ProbeGroup group : {PGProgram, PGUserData, PGDrawArgs}) {
        const u64 complete = capture_stat.group_complete[group].exchange(0);
        const u64 ok = capture_stat.words_ok[group].exchange(0);
        const u64 def = capture_stat.words_default[group].exchange(0);
        const u64 unknown = capture_stat.words_unknown[group].exchange(0);
        const u64 mismatch = capture_stat.words_mismatch[group].exchange(0);
        std::printf("  %-20s complete %llu of %llu (%5.1f%%); words ok %llu, default 0 %llu, "
                    "unknown %llu, differ %llu\n",
                    ProbeGroupName[group], (unsigned long long)complete,
                    (unsigned long long)ready, pct(complete), (unsigned long long)ok,
                    (unsigned long long)def, (unsigned long long)unknown,
                    (unsigned long long)mismatch);
    }
    struct WordRow {
        u32 index;
        u64 unknown;
        u64 differ;
    };
    const auto words = std::make_unique<WordRow[]>(ITracked);
    u32 word_count = 0;
    for (u32 i = 0; i < ITracked; ++i) {
        const u64 unknown = capture_stat.word_unknown[i].exchange(0);
        const u64 differ = capture_stat.word_mismatch[i].exchange(0);
        if (unknown != 0 || differ != 0) {
            words[word_count++] = {i, unknown, differ};
        }
    }
    std::sort(words.get(), words.get() + word_count, [](const WordRow& a, const WordRow& b) {
        return a.unknown + a.differ > b.unknown + b.differ;
    });
    for (u32 i = 0; i < word_count && i < 10; ++i) {
        std::printf("    reg 0x%03x unknown %llu, differ %llu\n", TrackedWord(words[i].index),
                    (unsigned long long)words[i].unknown, (unsigned long long)words[i].differ);
    }
    if (pass_draw_sink.load(std::memory_order_relaxed) != nullptr) {
        const u64 published = pass_draws_published.exchange(0);
        const u64 events = pass_events_published.exchange(0);
        const u64 cycles = pass_sink_cycles.exchange(0);
        const double ns = published != 0 && tsc_hz > 0.0
                              ? double(cycles) / double(published) / tsc_hz * 1e9
                              : 0.0;
        std::printf("  pass shadow: %llu draws and %llu events published to the consumer; "
                    "sink %.1f ns/draw on the fold thread\n",
                    (unsigned long long)published, (unsigned long long)events, ns);
    }
    std::fflush(stdout);
}

void CaptureObserveSubmission(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                              ReadyLookup ready_lookup, std::shared_ptr<const void> keepalive,
                              SkipDrawFn skip_draw) {
    if (!capture_enabled.load(std::memory_order_relaxed) || guest_dcb == 0 || dwords == 0 ||
        words == nullptr) {
        return;
    }
    if (capture_version.load(std::memory_order_relaxed) == 2) {
        CaptureObserveSubmissionV2(words, dwords, guest_dcb, stamp, ready_lookup,
                                   std::move(keepalive), skip_draw);
        return;
    }
    const u64 t0 = __rdtsc();
    capture_submissions.fetch_add(1, std::memory_order_relaxed);
    const u64 bytes = u64(dwords) * 4;
    CaptureState* found = nullptr;
    u64 best_generation = 0;
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) == 0) {
            continue;
        }
        CaptureState& cap = dcb.capture;
        if (cap.base != guest_dcb || (cap.log_count == 0 && cap.draw_count == 0)) {
            continue;
        }
        if (found == nullptr || cap.generation > best_generation) {
            found = &cap;
            best_generation = cap.generation;
        }
    }
    if (found == nullptr) {
        if (ready_lookup != nullptr) {
            const SubmissionDraws sd = ScanSubmissionDraws(guest_dcb, dwords, stamp, ready_lookup);
            diag_unmatched_draws.fetch_add(sd.draws, std::memory_order_relaxed);
            diag_unmatched_ready.fetch_add(sd.ready, std::memory_order_relaxed);
            if (diag_unmatched_shown.fetch_add(1, std::memory_order_relaxed) < 8) {
                std::fprintf(stderr,
                             "capture: unmatched %#llx +%u dwords, %llu draws, %llu Ready; packets:",
                             (unsigned long long)guest_dcb, dwords, (unsigned long long)sd.draws,
                             (unsigned long long)sd.ready);
                const auto* words_ptr = reinterpret_cast<const u32*>(guest_dcb);
                u32 shown = 0;
                for (u32 at = 0; at + 2 <= dwords && shown < 6;) {
                    const u32 header = words_ptr[at];
                    if ((header >> 30) == 2) {
                        ++at;
                        continue;
                    }
                    if ((header >> 30) != 3) {
                        break;
                    }
                    const u32 n = ((header >> 16) & 0x3FFF) + 2;
                    if (at + n > dwords) {
                        break;
                    }
                    const u32 op = (header >> 8) & 0xFF;
                    if (op == 0x27 || op == 0x2D || op == 0x35) {
                        const u64 packet = guest_dcb + u64(at) * 4;
                        std::fprintf(stderr, " %#llx%s%s", (unsigned long long)packet,
                                     ready_lookup(packet, stamp) ? "R" : "-",
                                     AnyCaptureMarker(packet) ? "M" : "-");
                        ++shown;
                    }
                    at += n;
                }
                std::fprintf(stderr, "\n");
            }
        }
        if (capture_submit_misses.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr, "capture: submit %#llx +%u dwords matched no buffer\n",
                         (unsigned long long)guest_dcb, dwords);
            u32 shown = 0;
            for (DcbState& dcb : dcbs) {
                if (dcb.used.load(std::memory_order_acquire) == 0 ||
                    (dcb.capture.log_count == 0 && dcb.capture.draw_count == 0)) {
                    continue;
                }
                std::fprintf(stderr, "  slot cb %#llx base %#llx next %#llx draws %u log %u gen %llu\n",
                             (unsigned long long)dcb.cb,
                             (unsigned long long)dcb.capture.base,
                             (unsigned long long)dcb.capture.next, dcb.capture.draw_count,
                             dcb.capture.log_count,
                             (unsigned long long)dcb.capture.generation);
                if (++shown == 4) {
                    break;
                }
            }
        }
        capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        return;
    }
    capture_matched_submissions.fetch_add(1, std::memory_order_relaxed);
    if (found->submitted) {
        capture_resubmits.fetch_add(1, std::memory_order_relaxed);
    }
    if (found->overflow) {
        capture_overflow_cbs.fetch_add(1, std::memory_order_relaxed);
        found->submitted = true;
        found->submitted_stamp = stamp;
        capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        return;
    }
    if (found->next > guest_dcb + bytes) {
        capture_submit_overrun.fetch_add(1, std::memory_order_relaxed);
    }
    const u32 log_count = found->log_count;
    const u32 draw_count = found->draw_count;
    const u64 submitted_end = guest_dcb + bytes;
    State ctx = stitched_context;
    u32 pos = 0;
    u64 local_published = 0;
    u64 local_false = 0;
    bool local_refused = false;
    bool local_complete = true;
    for (u32 d = 0; d < draw_count; ++d) {
        const CaptureDraw& draw = found->draws[d];
        const u32 upto = draw.log_pos <= log_count ? draw.log_pos : log_count;
        if (draw.log_pos > log_count) {
            local_complete = false;
        }
        for (; pos < upto; ++pos) {
            ApplyCaptureEntry(ctx, found->log[pos]);
        }
        const u64 packet = (draw.packet >= guest_dcb && draw.packet < submitted_end)
                               ? draw.packet
                               : guest_dcb + (draw.packet - found->base);
        capture_draws.fetch_add(1, std::memory_order_relaxed);
        if (ready_lookup != nullptr && ready_lookup(packet, stamp)) {
            bool refused = false;
            PublishCaptureRecord(draw, packet, stamp, RecordedStateOf(ctx), refused);
            if (refused) {
                local_refused = true;
            } else {
                ++local_published;
            }
        } else {
            ++local_false;
            const u64 failed = capture_lookup_false.fetch_add(1, std::memory_order_relaxed);
            if (failed < 6) {
                const u64 translated = guest_dcb + (draw.packet - found->base);
                std::fprintf(stderr,
                             "capture: lookup false packet %#llx (raw %#llx, translated %#llx: %d, "
                             "in range %d) stamp %llu; stamp-1 %d, +1 %d; range %#llx..%#llx base "
                             "%#llx\n",
                             (unsigned long long)packet, (unsigned long long)draw.packet,
                             (unsigned long long)translated,
                             ready_lookup != nullptr ? int(ready_lookup(translated, stamp)) : -1,
                             int(draw.packet >= guest_dcb && draw.packet < submitted_end),
                             (unsigned long long)stamp,
                             ready_lookup != nullptr ? int(ready_lookup(packet, stamp - 1)) : -1,
                             ready_lookup != nullptr ? int(ready_lookup(packet, stamp + 1)) : -1,
                             (unsigned long long)guest_dcb,
                             (unsigned long long)submitted_end,
                             (unsigned long long)found->base);
            }
        }
    }
    RecordTable::NoteSubmission(
        stamp, u32(std::min<u64>(u64(draw_count) - local_false, 0xFFFFFFFFu)),
        u32(std::min<u64>(local_published, 0xFFFFFFFFu)), local_refused, local_complete);
    if (ready_lookup != nullptr) {
        const SubmissionDraws sd = ScanSubmissionDraws(guest_dcb, dwords, stamp, ready_lookup);
        diag_matched_ready_in_buffer.fetch_add(sd.ready, std::memory_order_relaxed);
        diag_matched_ready_marked.fetch_add(local_published, std::memory_order_relaxed);
        if (diag_matched_shown.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr,
                         "capture: matched %#llx +%u dwords base %#llx: buffer %llu draws, %llu "
                         "Ready; capture %u draws, %llu published, %llu not Ready; range "
                         "%#llx..%#llx\n",
                         (unsigned long long)guest_dcb, dwords,
                         (unsigned long long)found->base, (unsigned long long)sd.draws,
                         (unsigned long long)sd.ready, draw_count,
                         (unsigned long long)local_published, (unsigned long long)local_false,
                         (unsigned long long)guest_dcb, (unsigned long long)submitted_end);
        }
    }
    for (; pos < log_count; ++pos) {
        ApplyCaptureEntry(ctx, found->log[pos]);
    }
    const u64 end = submitted_end;
    if (found->base == guest_dcb && found->next < end && !found->overflow.load(
            std::memory_order_relaxed)) {
        capture_sink = found;
        write_origin = kFoldedWriter;
        write_origin_cb = guest_dcb;
        for (u64 at = found->next; at + 8 <= end;) {
            const u32 header = *reinterpret_cast<const u32*>(at);
            if ((header >> 30) != 3) {
                break;
            }
            const u32 words_n = ((header >> 16) & 0x3FFF) + 2;
            if (words_n < 2 || at + u64(words_n) * 4 > end) {
                break;
            }
            ApplyPacket(ctx, reinterpret_cast<const u32*>(at), (header >> 8) & 0xFF, words_n - 2);
            at += u64(words_n) * 4;
        }
        capture_sink = nullptr;
        found->next = end;
    }
    stitched_context = ctx;
    found->submitted = true;
    found->submitted_stamp = stamp;
    capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

} // namespace BbGnmShadow::Detail
