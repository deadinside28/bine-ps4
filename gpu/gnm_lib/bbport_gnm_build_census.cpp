// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_GNM_BUILD_CENSUS (bbport_gnm_build_census.h).

#include "gnm_lib/bbport_gnm_build_census.h"

#include <atomic>
#include <chrono>
#include <cstdio>

#include "cp/cp_pm4.h"
#include "gcn/regs.h"
#include "platform/ps4_core_api.h"

namespace BbGnmBuildCensus {
namespace {

using namespace BbCp;
using BbCp::Header;

/// Word indices of the registers a pipeline choice cannot do without.
struct Keys {
    u32 vs, ps, cb0, db;
};
const Keys& KeyIndices() {
    static const Keys keys = [] {
        static Gcn::Regs regs{};
        const auto index = [](const void* field) {
            return u32((reinterpret_cast<const u8*>(field) -
                        reinterpret_cast<const u8*>(regs.reg_array.data())) /
                       sizeof(u32));
        };
        return Keys{index(&regs.vs_program), index(&regs.ps_program),
                    index(&regs.color_buffers[0]), index(&regs.depth_buffer)};
    }();
    return keys;
}

struct Run {
    const u32* begin = nullptr;
    const u32* end = nullptr; ///< walked up to here
    u32 draws = 0;
    bool clear = false;       ///< CLEAR_STATE in it
    bool vs = false, ps = false, cb0 = false, db = false;
    bool broken = false;      ///< a packet the walk could not read
};

std::atomic<u64> draws, covered, runs, runs_clear, run_draws, broken_runs, gaps_long;

void Walk(Run& run, const u32* to) {
    const Keys& keys = KeyIndices();
    const u32* at = run.end;
    while (at < to && !run.broken) {
        const u32 header = at[0];
        const u32 type = header >> 30;
        if (type == 2) {
            ++at;
            continue;
        }
        if (type != 3) {
            run.broken = true;
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 6) {
                std::printf("Gnm build census: type %u header %#010x at +%lld words after the last "
                            "draw (draw at +%lld), next words %#010x %#010x\n",
                            type, header, (long long)(at - run.end), (long long)(to - run.end),
                            at + 1 < to ? at[1] : 0u, at + 2 < to ? at[2] : 0u);
            }
            break;
        }
        const Header h{header};
        const u32 body_words = h.BodyWords();
        if (at + 1 + body_words > to) {
            break; // the draw packet itself, or a packet still being written
        }
        const u32* body = at + 1;
        u32 bank = 0;
        switch (h.Opcode()) {
        case Op::ClearState:
            run.clear = true;
            break;
        case Op::SetContextReg:
            bank = Bank::Context;
            break;
        case Op::SetShReg:
            bank = Bank::Sh;
            break;
        case Op::SetConfigReg:
            bank = Bank::Config;
            break;
        case Op::SetUconfigReg:
            bank = Bank::Uconfig;
            break;
        default:
            break;
        }
        if (bank != 0 && body_words >= 2) {
            const u32 first = bank + (body[0] & 0xFFFF);
            const u32 last = first + body_words - 1; // exclusive
            const auto covers = [&](u32 index) { return index >= first && index < last; };
            run.vs |= covers(keys.vs);
            run.ps |= covers(keys.ps);
            run.cb0 |= covers(keys.cb0);
            run.db |= covers(keys.db);
        }
        at += 1 + body_words;
    }
    run.end = at;
}

void Report() {
    static std::atomic<u64> last{0};
    const u64 now = u64(std::chrono::steady_clock::now().time_since_epoch().count() / 1000000000);
    u64 seen = last.load(std::memory_order_relaxed);
    if (now - seen < 5 || !last.compare_exchange_strong(seen, now)) {
        return;
    }
    const u64 d = draws.exchange(0), c = covered.exchange(0), r = runs.exchange(0);
    const u64 rc = runs_clear.exchange(0), rd = run_draws.exchange(0), b = broken_runs.exchange(0);
    const u64 g = gaps_long.exchange(0);
    std::printf("Gnm build census (5 s): %llu draws, %.1f%% with VS/PS/CB0/DB set earlier in their run; "
                "%llu runs (%.0f draws each, %llu from CLEAR_STATE, %llu unreadable), %llu long gaps\n",
                (unsigned long long)d, d ? 100.0 * double(c) / double(d) : 0.0,
                (unsigned long long)r, r ? double(rd) / double(r) : 0.0, (unsigned long long)rc,
                (unsigned long long)b, (unsigned long long)g);
}

} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_GNM_BUILD_CENSUS") != 0;
    return on;
}

void ObserveDraw(const u32* cmdbuf) {
    thread_local Run run;
    // A draw more than 1 MiB after the last one, or before it, starts another run (another
    // command buffer, or the same memory reused for the next one).
    const bool continues = run.end != nullptr && cmdbuf >= run.end &&
                           u64(cmdbuf - run.end) * sizeof(u32) < (1u << 20);
    if (!continues) {
        if (run.begin != nullptr) {
            runs.fetch_add(1, std::memory_order_relaxed);
            run_draws.fetch_add(run.draws, std::memory_order_relaxed);
            runs_clear.fetch_add(run.clear ? 1 : 0, std::memory_order_relaxed);
            broken_runs.fetch_add(run.broken ? 1 : 0, std::memory_order_relaxed);
        }
        if (run.end != nullptr) {
            gaps_long.fetch_add(1, std::memory_order_relaxed);
        }
        // The run is walked from the previous draw's packet only: its start is not known here.
        run = Run{cmdbuf, cmdbuf};
    } else {
        Walk(run, cmdbuf);
    }
    ++run.draws;
    draws.fetch_add(1, std::memory_order_relaxed);
    if (run.vs && run.ps && run.cb0 && run.db && !run.broken) {
        covered.fetch_add(1, std::memory_order_relaxed);
    }
    Report();
}

} // namespace BbGnmBuildCensus
