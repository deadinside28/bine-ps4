// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/skip_census.h"

#include <array>
#include <atomic>
#include <cstdio>

namespace SkipCensus {
namespace {

/// The selection is finished before its entry point reads the reason: a thread's own selection.
thread_local Reason tls_reason = Reason::None;

std::atomic<u64> draw_sites[u32(Site::Count)];
std::atomic<u64> dispatch_sites[u32(Site::Count)];
std::atomic<u64> draw_reasons[u32(Reason::Count)];
std::atomic<u64> dispatch_reasons[u32(Reason::Count)];
std::atomic<u64> op_counts[u32(Op::Count)];

constexpr std::array<const char*, u32(Reason::Count)> ReasonNames{
    "none",      "no stage program", "not a whole program", "not decoding", "fetch shader",
    "no v2 info", "v2 module",        "async pending",       "stage unsupported", "other"};
constexpr std::array<const char*, u32(Op::Count)> OpNames{"skip", "fast clear", "resolve",
                                                          "depth copy"};

void Note(std::atomic<u64>* sites, std::atomic<u64>* reasons, Site site, Reason reason) {
    sites[u32(site)].fetch_add(1, std::memory_order_relaxed);
    if (site == Site::NoPipeline) {
        reasons[u32(reason == Reason::None ? Reason::Other : reason)]
            .fetch_add(1, std::memory_order_relaxed);
    }
}

/// The nonzero reasons of a window, "none" excepted (a failure always has one).
void PrintReasons(const std::array<u64, u32(Reason::Count)>& reasons, double per_frame) {
    bool any = false;
    for (u32 i = 1; i < u32(Reason::Count); ++i) {
        if (reasons[i] == 0) {
            continue;
        }
        std::printf("%s%s %.0f", any ? ", " : " (", ReasonNames[i],
                    double(reasons[i]) / per_frame);
        any = true;
    }
    std::printf("%s", any ? ")" : "");
}

} // namespace

void SetReason(Reason reason) {
    tls_reason = reason;
}

Reason TakeReason() {
    const Reason reason = tls_reason;
    tls_reason = Reason::None;
    return reason;
}

void NoteDraw(Site site, Reason reason) {
    Note(draw_sites, draw_reasons, site, reason);
}

void NoteDispatch(Site site, Reason reason) {
    Note(dispatch_sites, dispatch_reasons, site, reason);
}

void NoteOp(Op op) {
    op_counts[u32(op)].fetch_add(1, std::memory_order_relaxed);
}

void Report(u32 frames) {
    const double per_frame = frames != 0 ? double(frames) : 1.0;
    std::array<u64, u32(Site::Count)> draws{};
    std::array<u64, u32(Site::Count)> dispatches{};
    for (u32 i = 0; i < u32(Site::Count); ++i) {
        draws[i] = draw_sites[i].exchange(0, std::memory_order_relaxed);
        dispatches[i] = dispatch_sites[i].exchange(0, std::memory_order_relaxed);
    }
    std::array<u64, u32(Op::Count)> ops{};
    for (u32 i = 0; i < u32(Op::Count); ++i) {
        ops[i] = op_counts[i].exchange(0, std::memory_order_relaxed);
    }
    // Both reason histograms are drained every window, also when the dispatch line is not
    // printed: a reason must not be carried into the next window.
    std::array<u64, u32(Reason::Count)> draw_reason_counts{};
    std::array<u64, u32(Reason::Count)> dispatch_reason_counts{};
    for (u32 i = 0; i < u32(Reason::Count); ++i) {
        draw_reason_counts[i] = draw_reasons[i].exchange(0, std::memory_order_relaxed);
        dispatch_reason_counts[i] = dispatch_reasons[i].exchange(0, std::memory_order_relaxed);
    }
    const u64 draw_total = draws[u32(Site::Recorded)] + draws[u32(Site::PassPacket)] +
                           draws[u32(Site::PassOperation)] + draws[u32(Site::NoPipeline)];
    // The line is always printed: "no pipeline 0" is the statement that nothing was lost.
    std::printf("Draw entries not recorded/frame: %.0f of %.0f; pass packets %.0f, pass "
                "operations %.0f",
                double(draw_total - draws[u32(Site::Recorded)]) / per_frame,
                double(draw_total) / per_frame,
                double(draws[u32(Site::PassPacket)]) / per_frame,
                double(draws[u32(Site::PassOperation)]) / per_frame);
    bool any_op = false;
    for (u32 i = 0; i < u32(Op::Count); ++i) {
        if (ops[i] == 0) {
            continue;
        }
        std::printf("%s%s %.0f", any_op ? "," : " (", OpNames[i], double(ops[i]) / per_frame);
        any_op = true;
    }
    std::printf("%s; no pipeline %.0f", any_op ? ")" : "",
                double(draws[u32(Site::NoPipeline)]) / per_frame);
    PrintReasons(draw_reason_counts, per_frame);
    std::printf("\n");
    if (dispatches[u32(Site::Recorded)] != 0 || dispatches[u32(Site::NoPipeline)] != 0) {
        std::printf("Dispatches not recorded/frame: %.0f of %.0f",
                    double(dispatches[u32(Site::NoPipeline)]) / per_frame,
                    double(dispatches[u32(Site::Recorded)] + dispatches[u32(Site::NoPipeline)]) /
                        per_frame);
        PrintReasons(dispatch_reason_counts, per_frame);
        std::printf("\n");
    }
}

} // namespace SkipCensus
