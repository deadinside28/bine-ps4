// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, compute dispatches (direct and indirect) and their recording.
// Split out of rasterizer.cpp (2026-10-26).


// The copy shader's history hashes ~5000 copies of ~250 bytes a frame: inlined, not a DLL call each.
#define XXH_INLINE_ALL
#include <algorithm>
#include <array>
#include <chrono>
#include <vector>
#include <xxhash.h>
#include <mutex>
#include "shim/bb_env.h"
#include <set>
#include <thread>
#include <unordered_map>
#include "common/thread.h"
#include <string>
#include <filesystem>
#include "render/game_vk_idle_flush.h"
#include "render/game_vk_recorder.h"
#include "render/raster_internal.h"
#include "render/game_vk_prep_arena.h"
#include "render/v2_ready_reads.h"
#include "render/shader_replace.h"
#include "memory/chunk_epoch.h"
#include "render/compute_dispatch_cache.h"
#include "render/shader_v2.h"
#include "render/v2_set_skip.h"
#include "render/skip_census.h"
#include "render/v2_series.h"
#include "shim/bine_host_bridge.h"
#include <vk_mem_alloc.h>


namespace Vulkan {

namespace {

struct ComputeCacheStats {
    static bool Enabled() noexcept {
        static const bool on = bb_env_on("BB_COMPUTE_CACHE_STATS") != 0;
        return on;
    }

    static ComputeCacheStats& Get() noexcept {
        static ComputeCacheStats s;
        return s;
    }

    std::atomic<u64> dispatch_direct{0};
    std::atomic<u64> dispatch_pipelined{0};
    std::atomic<u64> get_pipeline_ns{0};

    std::atomic<u64> record_calls{0};
    std::atomic<u64> hle_hits{0};
    std::atomic<u64> eligible{0};
    std::atomic<u64> inelig_v2{0};
    std::atomic<u64> inelig_flat{0};
    std::atomic<u64> inelig_ready{0};
    std::atomic<u64> inelig_table{0};
    std::atomic<u64> inelig_bindless{0};
    std::atomic<u64> inelig_modpush{0};
    std::atomic<u64> inelig_copy{0};
    std::atomic<u64> inelig_other{0};

    std::atomic<u64> lookup_hits{0};
    std::atomic<u64> lookup_misses{0};
    std::atomic<u64> valid_hits{0};

    std::atomic<u64> inv_srt_epoch{0};
    std::atomic<u64> inv_srt_gpu{0};
    std::atomic<u64> inv_buf_epoch{0};
    std::atomic<u64> inv_buf_gpu{0};
    std::atomic<u64> inv_img_epoch{0};
    std::atomic<u64> inv_img_missing{0};
    std::atomic<u64> inv_img_layout{0};
    std::atomic<u64> inv_img_ready{0};
    std::atomic<u64> inv_flat_size{0};

    std::atomic<u64> flat_touch_hits{0};
    std::atomic<u64> flat_touch_misses{0};

    std::atomic<u64> pop_ok{0};
    std::atomic<u64> pop_const_tbl{0};
    std::atomic<u64> pop_limits{0};
    std::atomic<u64> pop_srt_fail{0};
    std::atomic<u64> pop_stream_buf{0};
    std::atomic<u64> pop_not_reusable{0};
    std::atomic<u64> pop_not_chunk{0};
    std::atomic<u64> pop_scene_proxy{0};
    std::atomic<u64> pop_write_ptr{0};
    std::atomic<u64> pop_no_flat{0};

    std::atomic<u64> single_lambda{0};
    std::atomic<u64> skip_bind_pipe{0};
    std::atomic<u64> skip_push_desc{0};
    std::atomic<u64> fallback_bind{0};
    std::atomic<u64> barriers_flushed{0};
    std::atomic<u64> prelude_moved{0};
    std::atomic<u64> kicks{0};

    std::atomic<u64> ns_total{0};
    std::atomic<u64> ns_hle{0};
    std::atomic<u64> ns_lookup{0};
    std::atomic<u64> ns_bind_res{0};
    std::atomic<u64> ns_populate{0};
    std::atomic<u64> ns_barriers{0};
    std::atomic<u64> ns_record{0};
    std::atomic<u64> ns_reset{0};

    struct ProgEntry {
        u64 hash = 0;
        u64 hits = 0;
        u64 misses = 0;
        u64 inelig = 0;
    };
    std::mutex prog_mutex;
    std::array<ProgEntry, 32> progs{};

    void NoteProg(u64 hash, bool hit, bool miss, bool inelig) noexcept {
        std::scoped_lock lk{prog_mutex};
        ProgEntry* slot = nullptr;
        for (auto& p : progs) {
            if (p.hash == hash) {
                slot = &p;
                break;
            }
            if (p.hash == 0 && !slot) {
                slot = &p;
            }
        }
        if (!slot) {
            slot = &progs[0];
            for (auto& p : progs) {
                if (p.hits + p.misses + p.inelig < slot->hits + slot->misses + slot->inelig) {
                    slot = &p;
                }
            }
            *slot = ProgEntry{};
        }
        slot->hash = hash;
        if (hit) ++slot->hits;
        if (miss) ++slot->misses;
        if (inelig) ++slot->inelig;
    }

    void MaybeReport() noexcept {
        static std::atomic<u64> tick{0};
        if ((tick.fetch_add(1, std::memory_order_relaxed) & 63u) != 0) {
            return;
        }
        static std::mutex report_mutex;
        static auto last = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        std::unique_lock lk{report_mutex, std::try_to_lock};
        if (!lk.owns_lock() || now - last < std::chrono::seconds(5)) {
            return;
        }
        last = now;
        const u64 rec = record_calls.exchange(0, std::memory_order_relaxed);
        if (rec == 0) {
            return;
        }
        const u64 dd = dispatch_direct.exchange(0, std::memory_order_relaxed);
        const u64 dp = dispatch_pipelined.exchange(0, std::memory_order_relaxed);
        const u64 gp_ns = get_pipeline_ns.exchange(0, std::memory_order_relaxed);
        const u64 hle = hle_hits.exchange(0, std::memory_order_relaxed);
        const u64 elig = eligible.exchange(0, std::memory_order_relaxed);
        const u64 l_hit = lookup_hits.exchange(0, std::memory_order_relaxed);
        const u64 l_miss = lookup_misses.exchange(0, std::memory_order_relaxed);
        const u64 v_hit = valid_hits.exchange(0, std::memory_order_relaxed);
        const u64 ft_hit = flat_touch_hits.exchange(0, std::memory_order_relaxed);
        const u64 ft_miss = flat_touch_misses.exchange(0, std::memory_order_relaxed);
        const u64 p_ok = pop_ok.exchange(0, std::memory_order_relaxed);
        const u64 sl = single_lambda.exchange(0, std::memory_order_relaxed);
        const u64 sbp = skip_bind_pipe.exchange(0, std::memory_order_relaxed);
        const u64 spd = skip_push_desc.exchange(0, std::memory_order_relaxed);
        const u64 fb = fallback_bind.exchange(0, std::memory_order_relaxed);
        const u64 bf = barriers_flushed.exchange(0, std::memory_order_relaxed);
        const u64 pm = prelude_moved.exchange(0, std::memory_order_relaxed);
        const u64 kk = kicks.exchange(0, std::memory_order_relaxed);
        const double inv_n = 1.0 / double(rec);
        std::printf(
            "ComputeCacheStats (5s): direct=%llu pipe=%llu get_pipe=%.2fms rec=%llu hle=%llu elig=%llu "
            "l_hit=%llu (valid=%llu) l_miss=%llu flat_touch=%llu/%llu pop_ok=%llu | "
            "single_lambda=%llu skip_pipe=%llu skip_push=%llu fallback=%llu barriers=%llu prelude=%llu kicks=%llu\n",
            (unsigned long long)dd, (unsigned long long)dp, gp_ns * 1e-6, (unsigned long long)rec,
            (unsigned long long)hle, (unsigned long long)elig, (unsigned long long)l_hit,
            (unsigned long long)v_hit, (unsigned long long)l_miss, (unsigned long long)ft_hit,
            (unsigned long long)(ft_hit + ft_miss), (unsigned long long)p_ok,
            (unsigned long long)sl, (unsigned long long)sbp, (unsigned long long)spd,
            (unsigned long long)fb, (unsigned long long)bf, (unsigned long long)pm,
            (unsigned long long)kk);
        std::printf(
            "  Inelig: v2=%llu flat=%llu ready=%llu table=%llu bindless=%llu modpush=%llu copy=%llu other=%llu | "
            "Inv: srt_ep=%llu srt_gpu=%llu buf_ep=%llu buf_gpu=%llu img_ep=%llu img_miss=%llu img_lay=%llu img_rdy=%llu flat_sz=%llu | "
            "PopSkip: const=%llu lim=%llu srt=%llu stream=%llu reuse=%llu chunk=%llu proxy=%llu wptr=%llu noflat=%llu\n",
            (unsigned long long)inelig_v2.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inelig_flat.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inelig_ready.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inelig_table.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inelig_bindless.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inelig_modpush.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inelig_copy.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inelig_other.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_srt_epoch.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_srt_gpu.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_buf_epoch.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_buf_gpu.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_img_epoch.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_img_missing.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_img_layout.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_img_ready.exchange(0, std::memory_order_relaxed),
            (unsigned long long)inv_flat_size.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_const_tbl.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_limits.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_srt_fail.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_stream_buf.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_not_reusable.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_not_chunk.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_scene_proxy.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_write_ptr.exchange(0, std::memory_order_relaxed),
            (unsigned long long)pop_no_flat.exchange(0, std::memory_order_relaxed));
        std::printf(
            "  Phase ms (us/call): total=%.1f(%.1f) hle=%.1f(%.1f) lookup=%.1f(%.1f) bind=%.1f(%.1f) "
            "pop=%.1f(%.1f) bar=%.1f(%.1f) rec=%.1f(%.1f) rst=%.1f(%.1f)\n",
            ns_total.load(std::memory_order_relaxed) * 1e-6, ns_total.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n,
            ns_hle.load(std::memory_order_relaxed) * 1e-6, ns_hle.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n,
            ns_lookup.load(std::memory_order_relaxed) * 1e-6, ns_lookup.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n,
            ns_bind_res.load(std::memory_order_relaxed) * 1e-6, ns_bind_res.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n,
            ns_populate.load(std::memory_order_relaxed) * 1e-6, ns_populate.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n,
            ns_barriers.load(std::memory_order_relaxed) * 1e-6, ns_barriers.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n,
            ns_record.load(std::memory_order_relaxed) * 1e-6, ns_record.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n,
            ns_reset.load(std::memory_order_relaxed) * 1e-6, ns_reset.exchange(0, std::memory_order_relaxed) * 1e-3 * inv_n);
        {
            std::scoped_lock plk{prog_mutex};
            std::array<ProgEntry, 32> snap = progs;
            progs = {};
            std::sort(snap.begin(), snap.end(), [](const ProgEntry& a, const ProgEntry& b) {
                return (a.hits + a.misses + a.inelig) > (b.hits + b.misses + b.inelig);
            });
            std::printf("  Top progs:");
            for (size_t i = 0; i < 6 && snap[i].hash != 0; ++i) {
                std::printf(" %016llx(h=%llu,m=%llu,i=%llu)", (unsigned long long)snap[i].hash,
                            (unsigned long long)snap[i].hits, (unsigned long long)snap[i].misses,
                            (unsigned long long)snap[i].inelig);
            }
            std::printf("\n");
        }
        std::fflush(stdout);
    }
};

} // namespace

void Rasterizer::DispatchDirect() {
    NoteStreamWork(); // BB_STREAM_SUBMIT: a dispatch is GPU work a mid-decode flush may hand over
    FlushPendingGameVkSpans();
    BbStats::dispatches.fetch_add(1, std::memory_order_relaxed);
    // bbport: like draws, handed to the draw recording thread after the pipeline selection.
    const bool pipelined = UseDrawPipe() && !BbToggle::Disabled(BbToggle::PipelinedDispatch);
    if (!pipelined) {
        DrainDrawPipe();
    }
    const bool stats_on = ComputeCacheStats::Enabled();
    const auto t_pipe0 = stats_on ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (stats_on) {
        auto& st = ComputeCacheStats::Get();
        st.get_pipeline_ns.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_pipe0)
                    .count()),
            std::memory_order_relaxed);
        if (pipelined) {
            st.dispatch_pipelined.fetch_add(1, std::memory_order_relaxed);
        } else {
            st.dispatch_direct.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!pipeline) {
        SkipCensus::NoteDispatch(SkipCensus::Site::NoPipeline, SkipCensus::TakeReason());
        return;
    }
    SkipCensus::NoteDispatch(SkipCensus::Site::Recorded);
    // BB_DISPATCH_START_LOG=1 (diagnostics, the flicker): dispatches with a nonzero thread
    // group start (COMPUTE_START_X/Y/Z), which the translation does not apply.
    if (static const bool start_log = bb_env("BB_DISPATCH_START_LOG") != nullptr; start_log) {
        const auto& cs = CsRegs();
        static std::atomic<u32> printed{0};
        if ((cs.start_x | cs.start_y | cs.start_z) != 0 && printed.fetch_add(1) < 5000) {
            std::printf("Dispatch start: gpu frame %llu cs %016llx start %u,%u,%u dims %u,%u,%u\n",
                        (unsigned long long)BbStats::gpu_frames.load(std::memory_order_relaxed),
                        (unsigned long long)pipeline->GetStage(Shader::SwStage::Compute).pgm_hash,
                        cs.start_x, cs.start_y, cs.start_z, cs.dim_x, cs.dim_y, cs.dim_z);
        }
    }
    if (pipelined) {
        PostDraw(pipeline, nullptr, false, 0, &CsRegs());
        return;
    }
    {
        const GameVkDirect::DirectProfScope bine_prof{GameVkDirect::DirectProf::ComputeDispatch};
        DispatchRecord(pipeline);
    }
}

namespace {
/// BB_COPY_SKIP_SAME (on by default since 2026-10-28, =0 off; experiment bit 16384 inverts it
/// live): the game's copy
/// shader runs only the copies that change something. A copy is left out when the last copy into
/// exactly its destination (nothing else copied over it since) wrote the same bytes and the
/// destination already holds them (so whether that copy has run yet or not, they end up there).
/// The ~5000 copies a frame are checked on a thread of their own (bb:CopyFilter), fed by stage A
/// in packet order: on the draw recording thread they cost ~0.3 ms a frame (a weak CPU 3% slower).
/// While the draw recording thread is over 92% busy (under 85%: again) the filter is off: there
/// the CPU is the limit and its thread takes a core (8 threads: 1.5% slower; 16: 1.6% faster).
std::atomic<bool> copy_filter_room{true};

bool CopySkipSameOn() {
    static const bool on = !bb_env_off("BB_COPY_SKIP_SAME");
    return (on != BbToggle::Experiment(16384)) && copy_filter_room.load(std::memory_order_relaxed);
}

/// Stage B: copy_filter_room from its busy share, every ~0.3 s.
void UpdateCopyFilterRoom(const DrawPipe& pipe) {
    static u64 last_tsc = __rdtsc(), last_busy = 0;
    const u64 tsc = __rdtsc();
    if (tsc - last_tsc < 1'000'000'000ull) {
        return;
    }
    const u64 busy = pipe.busy_cycles.load(std::memory_order_relaxed);
    const double share = double(busy - last_busy) / double(tsc - last_tsc);
    last_tsc = tsc;
    last_busy = busy;
    const bool was = copy_filter_room.load(std::memory_order_relaxed);
    const bool room = share < (was ? 0.92 : 0.85);
    if (room != was) {
        copy_filter_room.store(room, std::memory_order_relaxed);
        std::printf("Copy filter: %s (draw recording thread %.0f%% busy)\n", room ? "on" : "off",
                    share * 100.0);
    }
}

using Ranges = std::vector<std::pair<unsigned long long, unsigned long long>>;

class CopyFilterThread {
public:
    struct Job {
        u64 packet = 0;
        u64 epoch = 0;
        std::vector<CopyEntry> entries;
        std::vector<u8> control; ///< the kept copies' control list entries; empty: all kept
        u32 kept = 0;
        // What DispatchRecord binds by, of all its copies (as CopyShaderDestinations and
        // CopyShaderRanges give them): worked out here, not on the draw recording thread.
        u64 base[2] = {};
        Ranges writes, ranges[2]; ///< destinations; sources, destinations by 64 KiB
    };

    static CopyFilterThread& Get() {
        static CopyFilterThread instance;
        return instance;
    }

    /// Stage A: the copies of the copy shader call in packet `packet` (taken from `entries`).
    /// A full queue posts nothing (stage B then finds no job and runs the call whole).
    void Post(u64 packet, std::vector<CopyEntry>& entries, u64 src_base, u64 dst_base) {
        const u64 at = head.load(std::memory_order_relaxed);
        // A slot is free once stage B took it and this thread checked it (either order).
        const u64 free_from = std::min(tail.load(std::memory_order_acquire),
                                       processed.load(std::memory_order_acquire));
        if (at - free_from >= jobs.size()) {
            return;
        }
        auto& job = jobs[at % jobs.size()];
        job.packet = packet;
        job.base[0] = src_base;
        job.base[1] = dst_base;
        job.entries.swap(entries);
        head.store(at + 1, std::memory_order_release);
        head.notify_one();
    }

    /// Stage B: the checked job for `packet`, or null (none: the history is dropped). Jobs of
    /// packets before it never reached here (another path ran them): dropped the same way.
    /// Not checked yet: null with `unchecked` set, taken (the call runs whole, which writes what
    /// the check will assume anyway: the history holds). Never waits for this thread.
    Job* Take(u64 packet, bool& unchecked) {
        unchecked = false;
        for (;;) {
            const u64 at = tail.load(std::memory_order_relaxed);
            if (at == head.load(std::memory_order_acquire)) {
                Invalidate();
                return nullptr;
            }
            Job& job = jobs[at % jobs.size()];
            if (job.packet == packet) {
                if (processed.load(std::memory_order_acquire) <= at) {
                    unchecked = true;
                    tail.store(at + 1, std::memory_order_release);
                    ++unchecked_calls;
                    return nullptr;
                }
                return &job;
            }
            if (job.packet > packet) {
                Invalidate();
                return nullptr;
            }
            Invalidate();
            tail.store(at + 1, std::memory_order_release);
        }
    }

    /// Stage B, after Take returned a job: done with it.
    void Release() {
        tail.store(tail.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }

    /// Stage B: a call did not run as its job said (not recorded, run whole after a check
    /// against an older history): the history starts again.
    void Invalidate() {
        epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    [[nodiscard]] u64 Epoch() const {
        return epoch.load(std::memory_order_acquire);
    }

private:
    struct Last {
        u64 size, hash;
    };

    /// The copies' destination (or source) ranges merged across gaps up to `gap`, as (address,
    /// size): what BuildRanges (shader_hle.cpp) makes of the same control list.
    static void MergedRanges(const std::vector<CopyEntry>& entries, bool destinations, u64 gap,
                             Ranges& out) {
        out.clear();
        for (const auto& e : entries) {
            const u64 begin = destinations ? e.dst : e.src;
            out.emplace_back(begin, begin + e.size);
        }
        std::sort(out.begin(), out.end());
        size_t merged = 0;
        for (size_t i = 1; i < out.size(); ++i) {
            if (out[i].first <= out[merged].second + gap) {
                out[merged].second = std::max(out[merged].second, out[i].second);
            } else {
                out[++merged] = out[i];
            }
        }
        out.resize(out.empty() ? 0 : merged + 1);
        for (auto& r : out) {
            r.second -= r.first;
        }
    }

    CopyFilterThread() : thread{[this] { Run(); }} {
        thread.detach();
    }

    void Run() {
        Common::SetCurrentThreadName("bb:CopyFilter");
        for (u64 at = 0;; ++at) {
            for (u64 h = head.load(std::memory_order_acquire); h <= at;
                 h = head.load(std::memory_order_acquire)) {
                head.wait(h, std::memory_order_acquire);
            }
            Check(jobs[at % jobs.size()]);
            processed.store(at + 1, std::memory_order_release);
        }
    }

    void Check(Job& job) {
        const u64 now_epoch = Epoch();
        if (now_epoch != history_epoch) {
            last.clear();
            ranges.clear();
            history_epoch = now_epoch;
        }
        job.epoch = now_epoch;
        const auto& entries = job.entries;
        hashes.clear();
        keep.clear();
        for (const auto& e : entries) {
            const u64 hash = XXH3_64bits(reinterpret_cast<const void*>(e.src), e.size);
            hashes.push_back(hash);
            const auto it = last.find(e.dst);
            const bool unchanged = it != last.end() && it->second.size == e.size &&
                                   it->second.hash == hash &&
                                   std::memcmp(reinterpret_cast<const void*>(e.dst),
                                               reinterpret_cast<const void*>(e.src), e.size) == 0;
            if (!unchanged) {
                keep.push_back(u32(hashes.size() - 1));
            }
        }
        total += entries.size();
        left_out += entries.size() - keep.size();
        ++calls;
        // The kept ones are noted. Noted copies never overlap each other: one into exactly a noted
        // destination updates it in place (the ordered map only for new destinations).
        for (const u32 i : keep) {
            const auto& e = entries[i];
            if (const auto it = last.find(e.dst); it != last.end() && it->second.size == e.size) {
                it->second = {e.size, hashes[i]};
                continue;
            }
            auto lo = ranges.lower_bound(e.dst);
            if (lo != ranges.begin()) {
                auto prev = std::prev(lo);
                if (prev->first + prev->second > e.dst) {
                    lo = prev;
                }
            }
            while (lo != ranges.end() && lo->first < e.dst + e.size) {
                last.erase(lo->first);
                lo = ranges.erase(lo);
            }
            ranges.emplace(e.dst, e.size);
            last[e.dst] = {e.size, hashes[i]};
        }
        job.kept = u32(keep.size());
        job.control.clear();
        if (keep.size() < entries.size()) {
            job.control.resize(keep.size() * 12);
            for (size_t j = 0; j < keep.size(); ++j) {
                std::memcpy(job.control.data() + j * 12,
                            reinterpret_cast<const void*>(entries[keep[j]].control), 12);
            }
        }
        if (last.size() > 200000) {
            Invalidate();
        }
        static const u64 dest_gap = CopyDestinationGap();
        MergedRanges(entries, true, dest_gap, job.writes);
        MergedRanges(entries, false, 64_KB, job.ranges[0]);
        MergedRanges(entries, true, 64_KB, job.ranges[1]);
        const u32 now = BbStats::coarse_second.load(std::memory_order_relaxed);
        if (now - printed >= 5) {
            static const bool where = bb_env_on("BB_COPY_WHERE");
            if (printed != 0 && where) {
                std::printf("Copy filter (5 s): %llu of %llu copies left out in %llu calls; "
                            "history restarted %llu times; %llu calls ran unchecked\n",
                            (unsigned long long)left_out, (unsigned long long)total,
                            (unsigned long long)calls,
                            (unsigned long long)(now_epoch - printed_epoch),
                            (unsigned long long)unchecked_calls.exchange(0));
            }
            printed = now;
            printed_epoch = now_epoch;
            total = left_out = calls = 0;
        }
    }

    std::array<Job, 512> jobs;
    std::atomic<u64> head{0};      ///< stage A posts
    std::atomic<u64> processed{0}; ///< this thread checked
    std::atomic<u64> tail{0};      ///< stage B took
    std::atomic<u64> epoch{0};
    std::atomic<u64> unchecked_calls{0};
    // This thread's.
    std::unordered_map<u64, Last> last; ///< destination -> its last copy
    std::map<u64, u64> ranges;          ///< destination -> size (the overlap check)
    std::vector<u64> hashes;
    std::vector<u32> keep;
    u64 history_epoch = 0, total = 0, left_out = 0, calls = 0, printed_epoch = 0;
    u32 printed = 0;
    std::thread thread;
};


bool ExtractCopyShaderSummary(const Shader::Info& cs, u32 groups, u64 dest_gap, u64 paged_gap,
                              bool want_writes, bool want_paged, Ranges& out_writes,
                              u64& out_src_base, Ranges& out_src_ranges, u64& out_dst_base,
                              Ranges& out_dst_ranges,
                              DirectCompute::CopySummaryScratch& scratch,
                              bool dedup_ctl = false) noexcept {
    const u64 hle_hash = BineHost::BufferCopyShader();
    if (!hle_hash || cs.pgm_hash != hle_hash || cs.buffers.size() < 3 || groups == 0) {
        return false;
    }
    const auto ctl_sharp = cs.buffers[0].GetSharp(cs);
    if (ctl_sharp.GetStride() != sizeof(DirectCompute::CopyControlWord) ||
        ctl_sharp.base_address == 0 ||
        u64(groups) * sizeof(DirectCompute::CopyControlWord) > ctl_sharp.GetSize()) {
        return false;
    }
    const auto src_sharp = cs.buffers[1].GetSharp(cs);
    const auto dst_sharp = cs.buffers[2].GetSharp(cs);
    out_src_base = src_sharp.base_address;
    out_dst_base = dst_sharp.base_address;
    const auto* ctl_ptr =
        reinterpret_cast<const DirectCompute::CopyControlWord*>(ctl_sharp.base_address);
    return DirectCompute::ExtractCopyShaderSummaryRaw(
        ctl_ptr, groups, src_sharp.base_address, src_sharp.GetStride(), dst_sharp.base_address,
        dst_sharp.GetStride(), dest_gap, paged_gap, want_writes, want_paged, out_writes,
        out_src_ranges, out_dst_ranges, scratch, dedup_ctl);
}

void ComputeDescriptorUdMasks(const ComputePipeline& pipeline, const Shader::Info& cs,
                              u16& out_desc_mask, u16& out_scalar_mask,
                              std::array<u8, 16>& out_scalar_byte_off,
                              bool& out_has_flat_ssbo) noexcept {
    out_scalar_byte_off.fill(0xFFu);
    constexpr u32 kComputeStage = u32(Shader::SwStage::Compute);
    out_has_flat_ssbo = (pipeline.V2FlatStages() & (1u << kComputeStage)) != 0;
    if (out_has_flat_ssbo && !DirectCompute::DirectComputeV2CacheEnabled()) {
        out_desc_mask = 0xFFFFu;
        out_scalar_mask = 0;
        return;
    }
    u16 desc_mask = 0;
    const auto descs = pipeline.V2Descriptors(kComputeStage);
    for (const auto& d : descs) {
        if (d.kind == ShaderV2::DescriptorKind::Constants) {
            if (d.source[0] < 15u) {
                desc_mask |= u16(3u << d.source[0]);
            }
            continue;
        }
        for (u32 w = 0; w < d.dwords && w < 8u; ++w) {
            if (d.source[w] == ShaderV2::DescriptorBinding::FlatNone) {
                continue;
            }
            if ((d.table_mask & (1u << w)) != 0) {
                if (d.source[w] < 15u) {
                    desc_mask |= u16(3u << d.source[w]);
                }
            } else if (d.source[w] < 16u) {
                desc_mask |= u16(1u << d.source[w]);
            }
        }
    }
    out_desc_mask = desc_mask;
    u16 scalar_mask = 0;
    if (cs.V2PacksUserData()) {
        u32 pending = cs.ud_mask.mask;
        u32 push_slot = 0;
        while (pending != 0) {
            const u32 reg = static_cast<u32>(__builtin_ctz(pending));
            pending &= pending - 1u;
            if (reg < 16u && (desc_mask & (1u << reg)) == 0 && push_slot < 16u) {
                scalar_mask |= u16(1u << reg);
                out_scalar_byte_off[reg] =
                    u8(offsetof(Shader::PushData, ud_regs) + push_slot * sizeof(u32));
            }
            ++push_slot;
        }
    }
    out_scalar_mask = scalar_mask;
}

template <typename Ctx>
void PopulateCtxDescriptorsFromEntry(
    Ctx& ctx, const DirectCompute::ComputeDispatchCache::Entry& entry) noexcept {
    for (u32 i = 0; i < entry.buffer_info_count; ++i) {
        const auto& bi = entry.buffer_infos[i];
        ctx.buffer_infos.emplace_back(vk::Buffer{std::bit_cast<VkBuffer>(bi.vk_buffer)}, bi.offset,
                                      bi.range);
    }
    for (u32 i = 0; i < entry.image_info_count; ++i) {
        const auto& ii = entry.image_infos[i];
        ctx.image_infos.emplace_back(vk::Sampler{std::bit_cast<VkSampler>(ii.vk_sampler)},
                                     vk::ImageView{std::bit_cast<VkImageView>(ii.vk_image_view)},
                                     static_cast<vk::ImageLayout>(ii.vk_image_layout));
    }
    ctx.set_writes.resize(entry.write_count);
    for (u32 i = 0; i < entry.write_count; ++i) {
        const auto& cw = entry.writes[i];
        vk::WriteDescriptorSet w{};
        w.dstBinding = cw.dst_binding;
        w.dstArrayElement = cw.dst_array_element;
        w.descriptorCount = cw.descriptor_count;
        w.descriptorType = static_cast<vk::DescriptorType>(cw.vk_descriptor_type);
        if (cw.is_image != 0) {
            w.pImageInfo = &ctx.image_infos[cw.info_index];
        } else {
            w.pBufferInfo = &ctx.buffer_infos[cw.info_index];
        }
        ctx.set_writes[i] = w;
    }
    ctx.set_write_index = entry.write_count;
}

u64 HashLiveSet0Writes(vk::PipelineLayout layout,
                       const Pipeline::DescriptorWrites& set_writes) noexcept {
    if (DirectCompute::ComputeFastpathEnabled()) {
        auto mix64 = [](u64 h, u64 v) noexcept {
            h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            return (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        };
        u64 h = mix64(0x9E3779B97F4A7C15ull, std::bit_cast<u64>(VkPipelineLayout(layout)));
        h = mix64(h, set_writes.size());
        for (const auto& w : set_writes) {
            h = mix64(h, u64(w.dstBinding) | (u64(w.dstArrayElement) << 16) |
                             (u64(w.descriptorCount) << 32) |
                             (u64(static_cast<u32>(w.descriptorType)) << 48));
            if (w.pImageInfo != nullptr && w.descriptorCount == 1) {
                h = mix64(h, std::bit_cast<u64>(VkSampler(w.pImageInfo->sampler)));
                h = mix64(h, std::bit_cast<u64>(VkImageView(w.pImageInfo->imageView)));
                h = mix64(h, static_cast<u32>(w.pImageInfo->imageLayout));
            } else if (w.pBufferInfo != nullptr && w.descriptorCount == 1) {
                h = mix64(h, std::bit_cast<u64>(VkBuffer(w.pBufferInfo->buffer)));
                h = mix64(h, w.pBufferInfo->offset);
                h = mix64(h, w.pBufferInfo->range);
            } else {
                return 0;
            }
        }
        return h;
    }
    std::array<DirectCompute::CachedWriteDesc, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
        writes{};
    std::array<DirectCompute::CachedBufferInfo, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
        bufs{};
    std::array<DirectCompute::CachedImageInfo, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
        imgs{};
    if (set_writes.size() > writes.size()) {
        return 0;
    }
    u32 bi = 0;
    u32 ii = 0;
    for (u32 i = 0; i < set_writes.size(); ++i) {
        const auto& w = set_writes[i];
        auto& cw = writes[i];
        cw.dst_binding = w.dstBinding;
        cw.dst_array_element = w.dstArrayElement;
        cw.descriptor_count = w.descriptorCount;
        cw.vk_descriptor_type = static_cast<u32>(w.descriptorType);
        if (w.pImageInfo != nullptr && w.descriptorCount == 1 && ii < imgs.size()) {
            cw.is_image = 1;
            cw.info_index = u16(ii);
            imgs[ii++] = DirectCompute::CachedImageInfo{
                .vk_sampler = std::bit_cast<u64>(VkSampler(w.pImageInfo->sampler)),
                .vk_image_view = std::bit_cast<u64>(VkImageView(w.pImageInfo->imageView)),
                .vk_image_layout = static_cast<u32>(w.pImageInfo->imageLayout),
            };
        } else if (w.pBufferInfo != nullptr && w.descriptorCount == 1 && bi < bufs.size()) {
            cw.is_image = 0;
            cw.info_index = u16(bi);
            bufs[bi++] = DirectCompute::CachedBufferInfo{
                .vk_buffer = std::bit_cast<u64>(VkBuffer(w.pBufferInfo->buffer)),
                .offset = w.pBufferInfo->offset,
                .range = w.pBufferInfo->range,
            };
        } else {
            return 0;
        }
    }
    return DirectCompute::ComputeDispatchCache::HashSet0Descriptors(
        std::bit_cast<u64>(VkPipelineLayout(layout)),
        std::span<const DirectCompute::CachedWriteDesc>{writes.data(), set_writes.size()},
        std::span<const DirectCompute::CachedBufferInfo>{bufs.data(), bi},
        std::span<const DirectCompute::CachedImageInfo>{imgs.data(), ii});
}

} // namespace

void Rasterizer::PostCopyFilterJob(const Shader::Info& cs, u32 groups) {
    if (!CopySkipSameOn() || !draw_pipe) {
        return;
    }
    thread_local std::vector<CopyEntry> entries;
    entries.clear();
    if (CopyShaderEntries(cs, groups, entries)) {
        CopyFilterThread::Get().Post(draw_pipe->NextPacket(), entries,
                                     cs.buffers[1].GetSharp(cs).base_address,
                                     cs.buffers[2].GetSharp(cs).base_address);
    }
}

void Rasterizer::DispatchRecord(const ComputePipeline* pipeline) {
    // BB_EXP_CALLS_PHASES bit 32 (diagnostic): a worker's whole dispatch under the cache lock.
    static const bool dispatch_locked = (bb_env_int("BB_EXP_CALLS_PHASES", 0) & 32) != 0;
    std::unique_lock<std::recursive_mutex> dispatch_lock;
    if (dispatch_locked && DrawPipe::InPassWorker()) {
        dispatch_lock = buffer_cache.PoolLock();
    }
    const bool stats_on = ComputeCacheStats::Enabled();
    const auto t_rec_start = stats_on ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    auto& ctx = W().draw_bindings;
    const bool split_verify = draw_split_verify;
    BB_SECTION(DispatchRecord);
    if (stats_on) {
        ComputeCacheStats::Get().record_calls.fetch_add(1, std::memory_order_relaxed);
    }
    FlushForIdleGpu();
    // BB_GAME_VK_IDLE_FLUSH: BB_GAME_VK_DIRECT records the dispatch into the same stream the span
    // path hands over; a dispatch is as much GPU work as three draws toward the submission cap.
    NoteGameVkIdleWork(GameVkIdleFlushPolicy::DispatchUnits);
    ++work_after_early;
    buffer_cache.NewPacket();
    FrameCapture::Poll();
    gbuffer_draw = false;
    if (V2Series::CensusEnabled()) {
        V2Series::NoteOther();
    }

    scheduler.PopPendingOperations();

    const auto& cs_program = CsRegs();

    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    // BB_SKIP_CS=hash[,hash...] (diagnostics): dispatches of these programs are left out.
    static const std::vector<u64> skipped_cs = [] {
        std::vector<u64> hashes;
        if (const char* env = bb_env("BB_SKIP_CS")) {
            for (const char* at = env; *at;) {
                char* end = nullptr;
                hashes.push_back(std::strtoull(at, &end, 16));
                at = *end ? end + 1 : end;
            }
        }
        return hashes;
    }();
    if (!skipped_cs.empty() && std::ranges::find(skipped_cs, cs.pgm_hash) != skipped_cs.end()) {
        return;
    }
    // After the resource binding: its transfers (image uploads, downloads) mark themselves.
    const auto mark = [&] {
        if (auto* profiler = GpuProfiler::Get()) {
            profiler->Mark(cs.pgm_hash ^ 0xD15Aull, [&] {
                return fmt::format("dispatch cs {:016x} ({}x{}x{} groups)", cs.pgm_hash,
                                   cs_program.dim_x, cs_program.dim_y, cs_program.dim_z);
            });
        }
    };
    if (upscaler->Enabled() && InOrder()) { // in order (raster_targets.cpp)
        upscaler->OnDispatch(cs.pgm_hash);
    }
    // Experiment bit 4096 (measurement only, wrong images): the game's copy shader not run at all,
    // to see what it costs the GPU with everything around it (breaks, waits on its writes).
    if (BbToggle::Experiment(4096) && BineHost::BufferCopyShader() != 0 &&
        cs.pgm_hash == BineHost::BufferCopyShader()) {
        return;
    }
    // BB_COPY_SKIP_SAME: the copies that change something (checked by bb:CopyFilter), as the
    // shader's control list (one entry per work group) in the stream buffer, bound instead of the
    // game's (BindBuffers); none: the call is left out.
    const bool copy_shader = BineHost::BufferCopyShader() != 0 && cs.pgm_hash == BineHost::BufferCopyShader();
    static const bool copy_filter_env = !bb_env_off("BB_COPY_SKIP_SAME") || bb_env("BB_TOGGLE_FILE");
    u32 kept_groups = 0; // with a filtered control list: its work groups
    bool copy_job = false; // the call runs as its job said (else the history starts again)
    thread_local Ranges copy_writes, copy_ranges[2];
    bool ranges_given = false; // copy_writes, copy_ranges and copy_bases from its checked job
    u64 copy_bases[2] = {};
    if (copy_shader && copy_filter_env && draw_pipe) {
        static const bool gate = bb_env_on("BB_COPY_FILTER_GATE");
        if (gate) {
            UpdateCopyFilterRoom(*draw_pipe);
        }
        auto& filter = CopyFilterThread::Get();
        // Switched off (busy, or live): the calls from now on run whole, past the history.
        static bool was_on = false;
        const bool filter_on = CopySkipSameOn();
        if (was_on && !filter_on) {
            filter.Invalidate();
        }
        was_on = filter_on;
        bool unchecked = false;
        auto* job = filter_on ? filter.Take(draw_pipe->RunningPacket(), unchecked) : nullptr;
        if (job) {
            copy_writes.swap(job->writes);
            copy_ranges[0].swap(job->ranges[0]);
            copy_ranges[1].swap(job->ranges[1]);
            copy_bases[0] = job->base[0];
            copy_bases[1] = job->base[1];
            ranges_given = true;
        }
        if (unchecked) {
            copy_job = true; // runs whole (its slot taken already)
        } else if (job && job->epoch == filter.Epoch()) {
            copy_job = true;
            if (job->kept == 0) {
                filter.Release();
                return;
            }
            if (!job->control.empty()) {
                auto& stream = buffer_cache.GetStreamBuffer();
                const u64 offset = stream.Copy(job->control.data(), job->control.size(),
                                               instance.StorageMinAlignment());
                copy_control = {&stream, offset, job->control.size()};
                kept_groups = job->kept;
            }
        } else if (CopySkipSameOn()) {
            filter.Invalidate(); // run whole after a check against an older history
        }
        if (job) {
            filter.Release();
        }
    }
    bool hle;
    const auto t_hle0 = stats_on ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    {
        BB_SECTION(ShaderHle);
        hle = ExecuteShaderHLE(cs, Regs(), cs_program, *this);
    }
    if (stats_on) {
        ComputeCacheStats::Get().ns_hle.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_hle0)
                    .count()),
            std::memory_order_relaxed);
    }
    if (hle) {
        if (stats_on) {
            ComputeCacheStats::Get().hle_hits.fetch_add(1, std::memory_order_relaxed);
            ComputeCacheStats::Get().ns_total.fetch_add(
                u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_rec_start)
                        .count()),
                std::memory_order_relaxed);
            ComputeCacheStats::Get().MaybeReport();
        }
        copy_control = {}; // the HLE ran the whole list (all its copies: the history holds)
        return;
    }
    const bool direct_compute_on = DirectCompute::DirectComputeEnabled();
    const bool direct_compute_v2_cache =
        direct_compute_on && DirectCompute::DirectComputeV2CacheEnabled();
    static const bool hle_stats_env = bb_env("BB_HLE_STATS") != nullptr;
    if (direct_compute_v2_cache && !hle_stats_env) {
        if (copy_shader) {
            ctx.compute_hle_checked = true;
        } else if (!pipeline->UsesReady()) {
            static const u32 hle_off = [] {
                const char* env = bb_env("BB_HLE_OFF");
                return env ? u32(std::strtoul(env, nullptr, 0)) : 0u;
            }();
            static const bool copy_log = bb_env("BB_IMAGE_COPY_LOG") != nullptr;
            if ((hle_off & 1) && copy_log) {
                IsComputeImageCopy(pipeline, true);
            }
            const bool matched_hle =
                (!(hle_off & 1) && IsComputeImageCopy(pipeline)) ||
                (!(hle_off & 2) && IsComputeMetaClear(pipeline)) ||
                (!(hle_off & 4) && IsComputeImageClear(pipeline));
            if (matched_hle) {
                if (V2SetSkip::SkipEnabled()) {
                    V2SetSkip::Invalidate();
                }
                return;
            }
            ctx.compute_hle_checked = true;
        }
    }
    // bbport: the game's copy shader running as itself (BB_COPY_SHADER_NATIVE): its destinations stay in
    // the game's memory. They hold data our translator reads on the CPU (next to shader code the
    // game uploads this way); a VRAM copy of them showed it a stale copy (a black scene). The
    // copy list read on the CPU (vk_shader_hle.cpp) kept them in place too.
    buffer_cache.force_writes_in_place =
        BineHost::BufferCopyShader() != 0 && cs.pgm_hash == BineHost::BufferCopyShader();
    // What it writes, from its control list: GPU-written marks on those bytes only (the bound
    // destination spans tens of MiB, marked whole it kept the constants there in place).
    // (From its checked job when it has one, the same ranges.)
    if (!ranges_given) {
        copy_writes.clear();
        copy_ranges[0].clear();
        copy_ranges[1].clear();
    }
    auto& direct_cache = DirectCompute::ComputeDispatchCache::For(this);
    bool writes_known = false;
    static const bool paged_ranges = !bb_env_off("BB_COPY_PAGED_RANGES");
    const bool want_writes = buffer_cache.force_writes_in_place && CopyDestinationsPrecise();
    const bool want_paged = buffer_cache.force_writes_in_place && paged_ranges;
    static const bool single_pass_copy = !bb_env_off("BB_COPY_RANGES_SINGLE_PASS");
    static const bool dedup_copy_ctl =
        bb_env_int("BB_COPY_SHADER_DEDUP_CTL", !instance.IsIntegrated()) != 0;
    if (!ranges_given && (want_writes || want_paged) && single_pass_copy) {
        u64 src_base = 0;
        u64 dst_base = 0;
        const bool try_dedup = dedup_copy_ctl && copy_control.buffer == nullptr;
        if (ExtractCopyShaderSummary(cs, cs_program.dim_x, CopyDestinationGap(), 64_KB,
                                     want_writes, want_paged, copy_writes, src_base,
                                     copy_ranges[0], dst_base, copy_ranges[1],
                                     direct_cache.CopyScratch(), try_dedup)) {
            if (try_dedup && !direct_cache.CopyScratch().compacted_ctl.empty()) {
                const auto& comp = direct_cache.CopyScratch().compacted_ctl;
                auto& stream = buffer_cache.GetStreamBuffer();
                const u64 bytes = comp.size() * sizeof(DirectCompute::CopyControlWord);
                const u64 offset =
                    stream.Copy(comp.data(), bytes, instance.StorageMinAlignment());
                copy_control = {&stream, offset, bytes};
                kept_groups = static_cast<u32>(comp.size());
            }
            if (want_writes) {
                buffer_cache.precise_writes = &copy_writes;
                writes_known = true;
            }
            if (want_paged) {
                buffer_cache.paged_ranges[0] = {src_base, &copy_ranges[0]};
                buffer_cache.paged_ranges[1] = {dst_base, &copy_ranges[1]};
            }
        }
    } else {
        if (want_writes &&
            (ranges_given ||
             CopyShaderDestinations(cs, cs_program.dim_x, CopyDestinationGap(), copy_writes))) {
            buffer_cache.precise_writes = &copy_writes;
            writes_known = true;
        }
        // Its paged bindings: page table entries (and imports of the game's memory) for the ranges
        // its list names only. Bound whole, every block of the GiB it binds was published: 0.7-1 GiB
        // of never used granules imported, all zeros (2026-10-23). BB_COPY_PAGED_RANGES=0: whole.
        if (want_paged) {
            for (int i = 0; i < 2; ++i) {
                if (ranges_given) {
                    buffer_cache.paged_ranges[i] = {copy_bases[i], &copy_ranges[i]};
                    continue;
                }
                copy_ranges[i].clear();
                u64 base = 0;
                if (CopyShaderRanges(cs, cs_program.dim_x, i + 1, 64_KB, base, copy_ranges[i])) {
                    buffer_cache.paged_ranges[i] = {base, &copy_ranges[i]};
                }
            }
        }
    }
    static const bool copy_where = bb_env_on("BB_COPY_WHERE");
    if (ranges_given && copy_where) {
        // The job's ranges against the control list's (diagnostics).
        thread_local Ranges check[3];
        u64 base[2] = {};
        for (auto& c : check) {
            c.clear();
        }
        const bool ok =
            CopyShaderDestinations(cs, cs_program.dim_x, CopyDestinationGap(), check[0]) &&
            CopyShaderRanges(cs, cs_program.dim_x, 1, 64_KB, base[0], check[1]) &&
            CopyShaderRanges(cs, cs_program.dim_x, 2, 64_KB, base[1], check[2]);
        static std::atomic<u32> mismatches{0};
        if (!ok || check[0] != copy_writes || check[1] != copy_ranges[0] ||
            check[2] != copy_ranges[1] || base[0] != copy_bases[0] || base[1] != copy_bases[1]) {
            if (mismatches.fetch_add(1) < 20) {
                std::printf("Copy filter: ranges differ (%zu/%zu writes, %zu/%zu src, %zu/%zu dst)\n",
                            check[0].size(), copy_writes.size(), check[1].size(),
                            copy_ranges[0].size(), check[2].size(), copy_ranges[1].size());
            }
        }
    }
    if (writes_known && copy_where) {
        thread_local std::vector<std::pair<unsigned long long, unsigned long long>> src;
        src.clear();
        u64 base = 0;
        if (CopyShaderRanges(cs, cs_program.dim_x, 1, CopyDestinationGap(), base, src)) {
            buffer_cache.NoteCopyWhere(src, copy_writes, cs_program.dim_x);
        }
    }
    const bool direct_compute_fast =
        direct_compute_on && DirectCompute::DirectComputeFastEnabled();
    const u16 changed_ud_mask =
        direct_compute_on ? direct_cache.DirtyTracker().SyncAndGetChangedMask(cs_program.user_data)
                          : 0xFFFFu;
    static const bool barrier_all_env = bb_env("BB_EXP_BARRIER_ALL") != nullptr;
    const bool cache_eligible =
        direct_compute_on && pipeline->V2Stages() != 0 &&
        (direct_compute_v2_cache || pipeline->V2FlatStages() == 0) &&
        !pipeline->UsesReady() && !pipeline->UsesTable() && !pipeline->HasBindless() &&
        !pipeline->HasModPush() && !copy_shader && copy_control.buffer == nullptr &&
        !split_verify && !FrameCapture::Active() && !ShaderReplace::VerifyFor(cs.pgm_hash) &&
        !V2SetSkip::CensusEnabled() && !barrier_all_env && !hle_stats_env && !cs.uses_dma;

    const bool bypass_cache =
        cache_eligible && direct_cache.ShouldBypassCache(pipeline);
    bool cache_hit = false;
    u64 cached_set0_hash = 0;
    const DirectCompute::ComputeDispatchCache::Entry* hit_entry = nullptr;
    bool deferred_hit_descriptors = false;
    DirectCompute::ComputeDispatchCache::Entry hit_snapshot{};
    const auto t_lookup0 = stats_on ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
    if (stats_on) {
        auto& st = ComputeCacheStats::Get();
        if (cache_eligible) {
            st.eligible.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (pipeline->V2Stages() == 0) st.inelig_v2.fetch_add(1, std::memory_order_relaxed);
            else if (!direct_compute_v2_cache && pipeline->V2FlatStages() != 0) st.inelig_flat.fetch_add(1, std::memory_order_relaxed);
            else if (pipeline->UsesReady()) st.inelig_ready.fetch_add(1, std::memory_order_relaxed);
            else if (pipeline->UsesTable()) st.inelig_table.fetch_add(1, std::memory_order_relaxed);
            else if (pipeline->HasBindless()) st.inelig_bindless.fetch_add(1, std::memory_order_relaxed);
            else if (pipeline->HasModPush()) st.inelig_modpush.fetch_add(1, std::memory_order_relaxed);
            else if (copy_shader || copy_control.buffer != nullptr) st.inelig_copy.fetch_add(1, std::memory_order_relaxed);
            else st.inelig_other.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (cache_eligible && !bypass_cache) {
        const auto cache_lk = direct_cache.Lock();
        if (auto* entry = direct_cache.Lookup(
                pipeline, cs_program.user_data, buffer_cache.BindingGeneration(),
                texture_cache.RegistryGeneration(), texture_cache.SamplerEpoch())) {
            if (stats_on) {
                ComputeCacheStats::Get().lookup_hits.fetch_add(1, std::memory_order_relaxed);
            }
            bool valid = true;
            for (u32 i = 0; i < entry->srt_root_count; ++i) {
                const auto& r = entry->srt_roots[i];
                if (!BbMem::ChunkEpoch::StampHolds(r.epoch_stamp, r.address, r.bytes)) {
                    if (stats_on) ComputeCacheStats::Get().inv_srt_epoch.fetch_add(1, std::memory_order_relaxed);
                    valid = false;
                    break;
                }
                if (buffer_cache.IsRegionGpuModified(r.address, r.bytes)) {
                    if (stats_on) ComputeCacheStats::Get().inv_srt_gpu.fetch_add(1, std::memory_order_relaxed);
                    valid = false;
                    break;
                }
            }
            if (valid) {
                for (u32 i = 0; i < entry->bound_buffer_count; ++i) {
                    const auto& b = entry->bound_buffers[i];
                    if (!b.is_paged && b.buffer_ptr != nullptr && !b.is_written &&
                        b.guest_addr != 0 && b.size != 0) {
                        if (!BbMem::ChunkEpoch::StampHolds(b.epoch_stamp, b.guest_addr, b.size)) {
                            if (stats_on) ComputeCacheStats::Get().inv_buf_epoch.fetch_add(1, std::memory_order_relaxed);
                            valid = false;
                            break;
                        }
                        if (buffer_cache.IsRegionGpuModified(b.guest_addr, b.size)) {
                            if (stats_on) ComputeCacheStats::Get().inv_buf_gpu.fetch_add(1, std::memory_order_relaxed);
                            valid = false;
                            break;
                        }
                    }
                }
            }
            const bool narrow_barriers = GameVkDirect::VkNarrowBarriersEnabled();
            const u64 cur_img_epoch = VideoCore::ImageStateEpoch();
            const bool img_epoch_same = entry->image_state_epoch == cur_img_epoch;
            if (valid && !direct_compute_fast && !narrow_barriers &&
                entry->bound_image_count > 0 && !img_epoch_same) {
                if (stats_on) ComputeCacheStats::Get().inv_img_epoch.fetch_add(1, std::memory_order_relaxed);
                valid = false;
            }
            if (valid && entry->bound_image_count > 0) {
                for (u32 i = 0; i < entry->bound_image_count; ++i) {
                    const auto& im = entry->bound_images[i];
                    const VideoCore::ImageId img_id{im.image_id_index};
                    auto* img = texture_cache.TryGetImage(img_id, im.image_uid);
                    if (img == nullptr || img->scene_proxy || !texture_cache.IsUpToDate(img_id)) {
                        if (stats_on) ComputeCacheStats::Get().inv_img_missing.fetch_add(1, std::memory_order_relaxed);
                        valid = false;
                        break;
                    }
                    if (!img_epoch_same || (!direct_compute_fast && !narrow_barriers)) {
                        if (static_cast<u32>(img->GetStateLayout()) != im.expected_layout) {
                            if (stats_on) ComputeCacheStats::Get().inv_img_layout.fetch_add(1, std::memory_order_relaxed);
                            valid = false;
                            break;
                        }
                        if (!im.is_storage_write &&
                            im.expected_layout != static_cast<u32>(vk::ImageLayout::eGeneral)) {
                            const auto expected =
                                static_cast<vk::ImageLayout>(im.expected_layout);
                            bool ready = false;
                            if (img->HasReplacement()) {
                                ready = GameVkDirect::IsComputeSampledReadStateReady(
                                    img->replacement->state_layout, expected,
                                    img->replacement->state_access,
                                    img->replacement->state_stage, false, narrow_barriers);
                            } else if (img->backing != nullptr) {
                                const auto& layouts = img->Layouts();
                                ready = GameVkDirect::IsComputeSampledReadStateReady(
                                    layouts.state.layout, expected, layouts.state.access_mask,
                                    layouts.state.pl_stage,
                                    !layouts.subresource_states.empty(), narrow_barriers);
                            }
                            if (!ready) {
                                if (stats_on) ComputeCacheStats::Get().inv_img_ready.fetch_add(1, std::memory_order_relaxed);
                                valid = false;
                                break;
                            }
                        }
                    }
                }
                if (valid && (direct_compute_fast || narrow_barriers) && !img_epoch_same) {
                    entry->image_state_epoch = cur_img_epoch;
                }
            }
            if (valid && entry->has_flat_ssbo) {
                const auto flat = cs.FlatUserData();
                const u32 cur_flat_size =
                    u32(std::max<size_t>(flat.size(), Shader::NUM_USER_DATA_REGS) * sizeof(u32));
                if (entry->flat_buffer_info_index >= entry->buffer_info_count ||
                    cur_flat_size != entry->flat_size) {
                    if (stats_on) ComputeCacheStats::Get().inv_flat_size.fetch_add(1, std::memory_order_relaxed);
                    valid = false;
                }
            }
            if (valid && entry->constant_table_count > 0) {
                for (u32 i = 0; i < entry->constant_table_count; ++i) {
                    const auto& t = entry->constant_tables[i];
                    if (t.srt_root_index >= entry->srt_root_count ||
                        t.buffer_info_index >= entry->buffer_info_count ||
                        !BineHost::IsMapped(entry->srt_roots[t.srt_root_index].address, t.bytes)) {
                        valid = false;
                        break;
                    }
                }
            }
            if (valid) {
                if (stats_on) {
                    ComputeCacheStats::Get().valid_hits.fetch_add(1, std::memory_order_relaxed);
                }
                bool set0_dirty = false;
                if (entry->has_flat_ssbo) {
                    const auto flat = cs.FlatUserData();
                    const u64 cur_flat_hash = XXH3_64bits(flat.data(), flat.size() * sizeof(u32));
                    auto& stream = buffer_cache.GetStreamBuffer();
                    const bool flat_ok =
                        (cur_flat_hash == entry->flat_hash) &&
                        stream.Touch(entry->flat_offset, entry->flat_size, entry->flat_stream_lap,
                                     scheduler.CurrentTick());
                    if (stats_on) {
                        if (flat_ok) ComputeCacheStats::Get().flat_touch_hits.fetch_add(1, std::memory_order_relaxed);
                        else ComputeCacheStats::Get().flat_touch_misses.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!flat_ok) {
                        std::array<u32, Shader::NUM_USER_DATA_REGS> padded;
                        const u32* data = flat.data();
                        if (flat.size() < padded.size()) {
                            std::ranges::copy(flat, padded.begin());
                            std::fill(padded.begin() + flat.size(), padded.end(), 0u);
                            data = padded.data();
                        }
                        const u64 copied = stream.Copy(data, entry->flat_size,
                                                       instance.StorageMinAlignment());
                        entry->flat_offset = copied;
                        entry->flat_stream_lap = stream.Lap();
                        entry->flat_hash = cur_flat_hash;
                        auto& fbi = entry->buffer_infos[entry->flat_buffer_info_index];
                        fbi.vk_buffer = std::bit_cast<u64>(VkBuffer(stream.Handle()));
                        fbi.offset = copied;
                        set0_dirty = true;
                    }
                }
                if (entry->constant_table_count > 0) {
                    auto& stream = buffer_cache.GetStreamBuffer();
                    for (u32 i = 0; i < entry->constant_table_count; ++i) {
                        auto& t = entry->constant_tables[i];
                        const auto& r = entry->srt_roots[t.srt_root_index];
                        const u64 cur_hash =
                            XXH3_64bits(reinterpret_cast<const void*>(r.address), t.bytes);
                        const bool tbl_ok =
                            (cur_hash == t.content_hash) &&
                            stream.Touch(t.offset, t.bytes, t.stream_lap, scheduler.CurrentTick());
                        if (!tbl_ok) {
                            const u64 copied =
                                stream.Copy(reinterpret_cast<const void*>(r.address), t.bytes,
                                            instance.StorageMinAlignment());
                            t.offset = copied;
                            t.stream_lap = stream.Lap();
                            t.content_hash = cur_hash;
                            auto& tbi = entry->buffer_infos[t.buffer_info_index];
                            tbi.vk_buffer = std::bit_cast<u64>(VkBuffer(stream.Handle()));
                            tbi.offset = copied;
                            tbi.range = t.bytes;
                            set0_dirty = true;
                        }
                    }
                }
                if (set0_dirty) {
                    entry->set0_hash =
                        DirectCompute::ComputeDispatchCache::HashSet0Descriptors(
                            std::bit_cast<u64>(VkPipelineLayout(pipeline->GetLayout())),
                            std::span<const DirectCompute::CachedWriteDesc>{entry->writes.data(),
                                                                            entry->write_count},
                            std::span<const DirectCompute::CachedBufferInfo>{
                                entry->buffer_infos.data(), entry->buffer_info_count},
                            std::span<const DirectCompute::CachedImageInfo>{
                                entry->image_infos.data(), entry->image_info_count});
                }
                DirectCompute::ComputeDispatchCache::ApplyScalarPushUpdates(
                    *entry, cs_program.user_data, changed_ud_mask);
                if (V2SetSkip::SkipEnabled()) {
                    V2SetSkip::Invalidate();
                }
                ctx.ClearDescriptorWrites();
                ctx.compute_hle_checked = false;
                ctx.pipeline_is_compute = true;
                ctx.sampler_lod_bias = 0.0f;
                ctx.bindless_push = {};
                ctx.bindless_descriptor_written = false;
                std::memcpy(&ctx.push_data, entry->push_bytes.data(), sizeof(ctx.push_data));
                deferred_hit_descriptors = direct_compute_fast &&
                                           pipeline->UsesPushDescriptors() &&
                                           entry->write_count < instance.MaxPushDescriptors();
                if (!deferred_hit_descriptors) {
                    PopulateCtxDescriptorsFromEntry(ctx, *entry);
                }
                for (u32 i = 0; i < entry->bound_buffer_count; ++i) {
                    const auto& b = entry->bound_buffers[i];
                    if (b.is_paged) {
                        ctx.bound_buffers.emplace_back(nullptr, 0, 0, b.is_written);
                        if (b.is_written) {
                            texture_cache.InvalidateMemoryFromGPU(b.guest_addr, b.size);
                        }
                        ctx.needs_barrier |=
                            b.is_written || runtime.PagedReadNeedsBarrier(b.guest_addr, b.size);
                    } else if (b.buffer_ptr != nullptr) {
                        const auto* buf = static_cast<const VideoCore::Buffer*>(b.buffer_ptr);
                        if (!b.is_written) {
                            buffer_cache.NoteBoundBufferRead(buf, b.guest_addr, b.size);
                            if (InPlaceReads::Enabled()) {
                                InPlaceReads::Note(b.guest_addr, b.size, scheduler.CurrentTick(),
                                                   cs.pgm_hash, 0);
                            }
                        }
                        ctx.bound_buffers.emplace_back(buf, b.offset, b.size, b.is_written,
                                                       b.guest_addr);
                        ctx.needs_barrier |=
                            runtime.IsBufferAccessed(buf, b.offset, b.size, b.is_written) ||
                            runtime.PagedReadNeedsBarrier(b.guest_addr, b.size);
                        if (b.is_written) {
                            texture_cache.InvalidateMemoryFromGPU(b.guest_addr, b.size);
                        }
                    }
                }
                for (u32 i = 0; i < entry->bound_image_count; ++i) {
                    const auto& im = entry->bound_images[i];
                    const VideoCore::ImageId img_id{im.image_id_index};
                    texture_cache.GetImage(img_id).BindingState().is_bound = 1u;
                    ctx.bound_images.push_back(img_id);
                    const auto expected_layout =
                        static_cast<vk::ImageLayout>(im.expected_layout);
                    if (!GameVkDirect::ComputeImageBindingNeedsGlobalBarrier(
                            expected_layout, im.is_storage_write, narrow_barriers)) {
                        continue;
                    }
                    runtime.AccessGlobal(
                        vk::PipelineStageFlagBits2::eComputeShader,
                        im.is_storage_write
                            ? (vk::AccessFlagBits2::eShaderRead |
                               vk::AccessFlagBits2::eShaderWrite)
                            : vk::AccessFlagBits2::eShaderRead);
                    ctx.needs_barrier = true;
                }
                cached_set0_hash = entry->set0_hash;
                hit_snapshot = *entry;
                hit_entry = &hit_snapshot;
                cache_hit = true;
                direct_cache.NoteCacheHit(pipeline);
            } else {
                entry->valid = false;
                direct_cache.NoteCacheMiss(pipeline);
            }
        } else {
            direct_cache.NoteCacheMiss(pipeline);
            if (stats_on) {
                ComputeCacheStats::Get().lookup_misses.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (stats_on) {
        auto& st = ComputeCacheStats::Get();
        st.ns_lookup.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_lookup0)
                    .count()),
            std::memory_order_relaxed);
        st.NoteProg(cs.pgm_hash, cache_hit, cache_eligible && !cache_hit, !cache_eligible);
    }

    const auto t_bind0 = stats_on ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    const bool bound = cache_hit ? true : BindResources(pipeline, ctx);
    if (stats_on && !cache_hit) {
        ComputeCacheStats::Get().ns_bind_res.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_bind0)
                    .count()),
            std::memory_order_relaxed);
    }
    const auto t_pop0 = stats_on ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    const bool cache_const_tables = DirectCompute::ComputeFastpathEnabled();
    const u32 total_buf_infos =
        u32(ctx.buffer_infos.size() + (cache_const_tables ? ctx.constant_table_infos.size() : 0));
    if (bound && !cache_hit && cache_eligible &&
        ((!cache_const_tables && !ctx.constant_table_infos.empty()) ||
         ctx.constant_table_infos.size() > DirectCompute::ComputeDispatchCache::kMaxSrtRoots ||
         ctx.set_writes.size() > DirectCompute::ComputeDispatchCache::kMaxCachedWrites ||
         total_buf_infos > DirectCompute::ComputeDispatchCache::kMaxCachedWrites ||
         ctx.image_infos.size() > DirectCompute::ComputeDispatchCache::kMaxCachedWrites ||
         ctx.bound_buffers.size() > DirectCompute::ComputeDispatchCache::kMaxCachedBuffers ||
         ctx.bound_images.size() > DirectCompute::ComputeDispatchCache::kMaxCachedImages)) {
        if (stats_on) {
            if (!cache_const_tables && !ctx.constant_table_infos.empty()) ComputeCacheStats::Get().pop_const_tbl.fetch_add(1, std::memory_order_relaxed);
            else ComputeCacheStats::Get().pop_limits.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (bound && !cache_hit && cache_eligible && !bypass_cache &&
        (cache_const_tables || ctx.constant_table_infos.empty()) &&
        ctx.constant_table_infos.size() <= DirectCompute::ComputeDispatchCache::kMaxSrtRoots &&
        ctx.set_writes.size() <= DirectCompute::ComputeDispatchCache::kMaxCachedWrites &&
        total_buf_infos <= DirectCompute::ComputeDispatchCache::kMaxCachedWrites &&
        ctx.image_infos.size() <= DirectCompute::ComputeDispatchCache::kMaxCachedWrites &&
        ctx.bound_buffers.size() <= DirectCompute::ComputeDispatchCache::kMaxCachedBuffers &&
        ctx.bound_images.size() <= DirectCompute::ComputeDispatchCache::kMaxCachedImages) {
        u16 desc_mask = 0xFFFFu;
        u16 scalar_mask = 0;
        std::array<u8, 16> scalar_byte_off{};
        bool has_flat_ssbo = true;
        ComputeDescriptorUdMasks(*pipeline, cs, desc_mask, scalar_mask, scalar_byte_off,
                                 has_flat_ssbo);
        const auto& stage_summary = pipeline->GetV2StageSummary(u32(Shader::SwStage::Compute));
        bool srt_ok = stage_summary.table_count <= DirectCompute::ComputeDispatchCache::kMaxSrtRoots;
        std::array<DirectCompute::CachedSrtRootStamp, DirectCompute::ComputeDispatchCache::kMaxSrtRoots>
            srt_stamps{};
        u32 srt_count = 0;
        if (srt_ok) {
            const auto flat = cs.FlatUserData();
            for (u32 i = 0; i < stage_summary.table_count; ++i) {
                const u32 root = stage_summary.tables[i].root;
                const u32 bytes = (stage_summary.tables[i].bytes + 3u) & ~3u;
                if (root + 1u >= flat.size() || bytes == 0) {
                    srt_ok = false;
                    break;
                }
                const VAddr addr =
                    (VAddr(flat[root]) | (VAddr(flat[root + 1u]) << 32)) & 0xFFFFFFFFFFFFull;
                if (addr == 0 || buffer_cache.IsRegionGpuModified(addr, bytes)) {
                    srt_ok = false;
                    break;
                }
                srt_stamps[srt_count++] = DirectCompute::CachedSrtRootStamp{
                    .address = addr,
                    .bytes = bytes,
                    .epoch_stamp = BbMem::ChunkEpoch::StampNow(addr, bytes),
                };
            }
        }
        bool writes_ok = srt_ok;
        auto* const stream_buf_ptr = &buffer_cache.GetStreamBuffer();
        for (const auto& b : ctx.bound_buffers) {
            if (b.buffer == stream_buf_ptr) {
                writes_ok = false;
                break;
            }
            if (b.buffer != nullptr && !b.is_written && b.guest != 0 && b.size != 0 &&
                !buffer_cache.IsReadBindingReusable(b.buffer, b.guest, b.size)) {
                writes_ok = false;
                break;
            }
            if (b.buffer != nullptr && b.is_written && !b.buffer->is_chunk_buffer) {
                writes_ok = false;
                break;
            }
        }
        if (writes_ok) {
            for (const VideoCore::ImageId img_id : ctx.bound_images) {
                if (texture_cache.GetImage(img_id).scene_proxy) {
                    writes_ok = false;
                    break;
                }
            }
        }
        for (const auto& w : ctx.set_writes) {
            if (w.descriptorCount != 1 || w.pTexelBufferView != nullptr ||
                w.dstBinding == Shader::AbiV2::BdaPageTableBinding) {
                writes_ok = false;
                break;
            }
            if (w.pBufferInfo != nullptr) {
                const bool in_bufs =
                    w.pBufferInfo >= ctx.buffer_infos.data() &&
                    w.pBufferInfo < ctx.buffer_infos.data() + ctx.buffer_infos.size();
                const bool in_const =
                    cache_const_tables &&
                    w.pBufferInfo >= ctx.constant_table_infos.data() &&
                    w.pBufferInfo <
                        ctx.constant_table_infos.data() + ctx.constant_table_infos.size();
                if (!in_bufs && !in_const) {
                    writes_ok = false;
                    break;
                }
                if (in_const) {
                    bool found_srt = false;
                    for (u32 si = 0; si < srt_count; ++si) {
                        const u32 expected_binding = Shader::AbiV2::ConstantTableBindingForSlot(
                            Shader::AbiV2::StageSlotCompute, stage_summary.tables[si].root);
                        if (w.dstBinding == expected_binding &&
                            BineHost::IsMapped(srt_stamps[si].address, srt_stamps[si].bytes)) {
                            found_srt = true;
                            break;
                        }
                    }
                    if (!found_srt) {
                        writes_ok = false;
                        break;
                    }
                }
            }
            if (w.pImageInfo != nullptr &&
                (w.pImageInfo < ctx.image_infos.data() ||
                 w.pImageInfo >= ctx.image_infos.data() + ctx.image_infos.size())) {
                writes_ok = false;
                break;
            }
        }
        u16 flat_buf_idx = 0xFFFFu;
        u32 flat_size = 0;
        u64 flat_offset = 0;
        u64 flat_lap = 0;
        u64 flat_hash = 0;
        if (writes_ok && has_flat_ssbo) {
            const u32 flat_binding_slot = ShaderV2::UserDataBinding(u32(Shader::SwStage::Compute));
            bool found_flat = false;
            for (const auto& w : ctx.set_writes) {
                if (w.dstBinding == flat_binding_slot && w.pBufferInfo != nullptr &&
                    w.pBufferInfo->buffer == stream_buf_ptr->Handle()) {
                    flat_buf_idx = u16(w.pBufferInfo - ctx.buffer_infos.data());
                    flat_size = u32(w.pBufferInfo->range);
                    flat_offset = w.pBufferInfo->offset;
                    flat_lap = stream_buf_ptr->Lap();
                    const auto flat = cs.FlatUserData();
                    flat_hash = XXH3_64bits(flat.data(), flat.size() * sizeof(u32));
                    found_flat = true;
                    break;
                }
            }
                if (!found_flat) {
                    writes_ok = false;
                }
            }
        if (stats_on && !writes_ok) {
            auto& st = ComputeCacheStats::Get();
            if (!srt_ok) st.pop_srt_fail.fetch_add(1, std::memory_order_relaxed);
            else {
                bool counted = false;
                for (const auto& b : ctx.bound_buffers) {
                    if (b.buffer == stream_buf_ptr) { st.pop_stream_buf.fetch_add(1, std::memory_order_relaxed); counted = true; break; }
                    if (b.buffer != nullptr && !b.is_written && b.guest != 0 && b.size != 0 &&
                        !buffer_cache.IsReadBindingReusable(b.buffer, b.guest, b.size)) {
                        st.pop_not_reusable.fetch_add(1, std::memory_order_relaxed); counted = true; break;
                    }
                    if (b.buffer != nullptr && b.is_written && !b.buffer->is_chunk_buffer) {
                        st.pop_not_chunk.fetch_add(1, std::memory_order_relaxed); counted = true; break;
                    }
                }
                if (!counted) {
                    for (const VideoCore::ImageId img_id : ctx.bound_images) {
                        if (texture_cache.GetImage(img_id).scene_proxy) {
                            st.pop_scene_proxy.fetch_add(1, std::memory_order_relaxed); counted = true; break;
                        }
                    }
                }
                if (!counted && has_flat_ssbo) st.pop_no_flat.fetch_add(1, std::memory_order_relaxed);
                else if (!counted) st.pop_write_ptr.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (writes_ok) {
            if (stats_on) ComputeCacheStats::Get().pop_ok.fetch_add(1, std::memory_order_relaxed);
            const u64 rel_hash = DirectCompute::ComputeDispatchCache::HashMaskedUserData(
                cs_program.user_data, desc_mask);
            u64 cs_code_bytes = 0;
            const VAddr cs_base = cs.ProgramBase();
            if (cs_program.Address<u32*>() != nullptr) {
                cs_code_bytes = Gcn::GetParams(cs_program).code.size_bytes();
            }
            const auto code_stamp =
                DirectCompute::ComputeCodeEpochStamp(cs_base, cs_code_bytes);
            {
                const auto cache_lk = direct_cache.Lock();
                auto& entry = direct_cache.Allocate(pipeline, rel_hash, desc_mask);
            entry.descriptor_ud_mask = desc_mask;
            entry.scalar_ud_mask = scalar_mask;
            entry.has_flat_ssbo = has_flat_ssbo;
            entry.flat_buffer_info_index = flat_buf_idx;
            entry.flat_size = flat_size;
            entry.flat_offset = flat_offset;
            entry.flat_stream_lap = flat_lap;
            entry.flat_hash = flat_hash;
            entry.scalar_ud_byte_offset = scalar_byte_off;
            entry.buffer_binding_gen = buffer_cache.BindingGeneration();
            entry.texture_registry_gen = texture_cache.RegistryGeneration();
            entry.texture_sampler_epoch = texture_cache.SamplerEpoch();
            entry.image_state_epoch = VideoCore::ImageStateEpoch();
            entry.srt_root_count = srt_count;
            entry.srt_roots = srt_stamps;
            entry.push_size = sizeof(ctx.push_data);
            std::memcpy(entry.push_bytes.data(), &ctx.push_data, sizeof(ctx.push_data));
            entry.buffer_info_count = u32(ctx.buffer_infos.size());
            for (u32 i = 0; i < ctx.buffer_infos.size(); ++i) {
                entry.buffer_infos[i] = DirectCompute::CachedBufferInfo{
                    .vk_buffer = std::bit_cast<u64>(VkBuffer(ctx.buffer_infos[i].buffer)),
                    .offset = ctx.buffer_infos[i].offset,
                    .range = ctx.buffer_infos[i].range,
                };
            }
            entry.constant_table_count = 0;
            entry.image_info_count = u32(ctx.image_infos.size());
            for (u32 i = 0; i < ctx.image_infos.size(); ++i) {
                entry.image_infos[i] = DirectCompute::CachedImageInfo{
                    .vk_sampler = std::bit_cast<u64>(VkSampler(ctx.image_infos[i].sampler)),
                    .vk_image_view = std::bit_cast<u64>(VkImageView(ctx.image_infos[i].imageView)),
                    .vk_image_layout = static_cast<u32>(ctx.image_infos[i].imageLayout),
                };
            }
            entry.write_count = u32(ctx.set_writes.size());
            for (u32 i = 0; i < ctx.set_writes.size(); ++i) {
                const auto& w = ctx.set_writes[i];
                DirectCompute::CachedWriteDesc cw{};
                cw.dst_binding = w.dstBinding;
                cw.dst_array_element = w.dstArrayElement;
                cw.descriptor_count = w.descriptorCount;
                cw.vk_descriptor_type = static_cast<u32>(w.descriptorType);
                if (w.pImageInfo != nullptr) {
                    cw.is_image = 1;
                    cw.info_index = u16(w.pImageInfo - ctx.image_infos.data());
                } else if (w.pBufferInfo != nullptr) {
                    cw.is_image = 0;
                    if (w.pBufferInfo >= ctx.buffer_infos.data() &&
                        w.pBufferInfo < ctx.buffer_infos.data() + ctx.buffer_infos.size()) {
                        cw.info_index = u16(w.pBufferInfo - ctx.buffer_infos.data());
                    } else {
                        const u16 bi_idx = u16(entry.buffer_info_count++);
                        entry.buffer_infos[bi_idx] = DirectCompute::CachedBufferInfo{
                            .vk_buffer = std::bit_cast<u64>(VkBuffer(w.pBufferInfo->buffer)),
                            .offset = w.pBufferInfo->offset,
                            .range = w.pBufferInfo->range,
                        };
                        cw.is_const_table = 1;
                        cw.info_index = bi_idx;
                        for (u32 si = 0; si < srt_count; ++si) {
                            const u32 expected_binding = Shader::AbiV2::ConstantTableBindingForSlot(
                                Shader::AbiV2::StageSlotCompute, stage_summary.tables[si].root);
                            if (w.dstBinding == expected_binding) {
                                const bool is_stream =
                                    (w.pBufferInfo->buffer == stream_buf_ptr->Handle());
                                const auto& r = srt_stamps[si];
                                entry.constant_tables[entry.constant_table_count++] =
                                    DirectCompute::CachedConstantTableRef{
                                        .buffer_info_index = bi_idx,
                                        .srt_root_index = u16(si),
                                        .bytes = r.bytes,
                                        .offset = is_stream ? w.pBufferInfo->offset : 0ull,
                                        .stream_lap = is_stream ? stream_buf_ptr->Lap() : ~0ull,
                                        .content_hash = XXH3_64bits(
                                            reinterpret_cast<const void*>(r.address), r.bytes),
                                    };
                                break;
                            }
                        }
                    }
                }
                entry.writes[i] = cw;
            }
            entry.set0_hash = DirectCompute::ComputeDispatchCache::HashSet0Descriptors(
                std::bit_cast<u64>(VkPipelineLayout(pipeline->GetLayout())),
                std::span<const DirectCompute::CachedWriteDesc>{entry.writes.data(),
                                                                entry.write_count},
                std::span<const DirectCompute::CachedBufferInfo>{entry.buffer_infos.data(),
                                                                 entry.buffer_info_count},
                std::span<const DirectCompute::CachedImageInfo>{entry.image_infos.data(),
                                                                entry.image_info_count});
            cached_set0_hash = entry.set0_hash;
            entry.bound_buffer_count = u32(ctx.bound_buffers.size());
            for (u32 i = 0; i < ctx.bound_buffers.size(); ++i) {
                const auto& b = ctx.bound_buffers[i];
                const u64 stamp =
                    (!b.is_written && b.buffer != nullptr && b.guest != 0 && b.size != 0)
                        ? BbMem::ChunkEpoch::StampNow(b.guest, b.size)
                        : 0ull;
                entry.bound_buffers[i] = DirectCompute::CachedBufferMeta{
                    .buffer_ptr = b.buffer,
                    .guest_addr = b.guest,
                    .offset = b.offset,
                    .epoch_stamp = stamp,
                    .size = b.size,
                    .is_written = b.is_written,
                    .is_in_place = b.buffer != nullptr && b.buffer->is_chunk_buffer,
                    .is_paged = b.buffer == nullptr,
                };
            }
            const bool narrow_barriers = GameVkDirect::VkNarrowBarriersEnabled();
            const bool cs_has_storage_image =
                std::ranges::any_of(cs.images, [](const auto& res) { return res.is_written; });
            entry.bound_image_count = u32(ctx.bound_images.size());
            for (u32 i = 0; i < ctx.bound_images.size(); ++i) {
                const VideoCore::ImageId img_id = ctx.bound_images[i];
                const auto& img = texture_cache.GetImage(img_id);
                const vk::ImageLayout cur_layout = img.GetStateLayout();
                entry.bound_images[i] = DirectCompute::CachedImageMeta{
                    .image_id_index = img_id.index,
                    .view_id_index = 0,
                    .image_uid = img.image_uid,
                    .expected_layout = static_cast<u32>(cur_layout),
                    .is_storage_write = (cur_layout == vk::ImageLayout::eGeneral) &&
                                        (!narrow_barriers || cs_has_storage_image),
                };
            }
            entry.valid = true;
            }
            if (!has_flat_ssbo && cs_base != 0 && cs_code_bytes != 0 &&
                pipeline->IsCompiled() && pipeline->UsesPushDescriptors()) {
                const bool use_fb_stamp = !code_stamp.valid;
                const u64 fb_stamp =
                    use_fb_stamp ? BbMem::ChunkEpoch::StampNow(cs_base, cs_code_bytes) : 0ull;
                direct_cache.PublishComputeProgram(
                    DirectCompute::ComputeDispatchCache::PublishedComputeProgram{
                        .cs_pgm_addr = cs_base,
                        .code_bytes = cs_code_bytes,
                        .code_stamp = code_stamp,
                        .fallback_chunk_stamp = fb_stamp,
                        .has_fallback_chunk_stamp = use_fb_stamp,
                        .pipeline_key = pipeline,
                        .vk_pipeline = std::bit_cast<u64>(VkPipeline(pipeline->Handle())),
                        .vk_layout = std::bit_cast<u64>(VkPipelineLayout(pipeline->GetLayout())),
                        .descriptor_ud_mask = desc_mask,
                        .relevant_ud_hash = rel_hash,
                        .max_push_descriptors = instance.MaxPushDescriptors(),
                        .uses_push_descriptors = true,
                        .valid = true,
                    });
            }
        }
    }
    if (stats_on && !cache_hit) {
        ComputeCacheStats::Get().ns_populate.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_pop0)
                    .count()),
            std::memory_order_relaxed);
    }
    if (!bound) {
        copy_control = {};
        buffer_cache.force_writes_in_place = false;
        buffer_cache.precise_writes = nullptr;
        buffer_cache.paged_ranges = {};
        if (copy_job) {
            CopyFilterThread::Get().Invalidate(); // its copies did not run
        }
        return;
    }
    if (copy_where && writes_known) {
        // Draws and other dispatches since the previous copy shader call: 0 = back to back.
        buffer_cache.NoteCopyGap(work_total - last_copy_work);
        last_copy_work = work_total;
    } else {
        ++work_total;
    }

    // Experiment bit 128 (measurement only, unsafe): the game's copy shader without the barriers
    // around it, to see what they cost.
    const bool skip_barriers = BbToggle::Experiment(128) && BineHost::BufferCopyShader() != 0 &&
                               cs.pgm_hash == BineHost::BufferCopyShader();
    // BB_PASS_PRELUDE: a dispatch binding only buffers (no image, no paged binding) that nothing
    // since the last barrier touched runs before the open render pass instead of ending it. Its
    // commands go into the pass's prelude; the prelude's barrier stands for its accesses.
    const bool ctx_has_images =
        !ctx.bound_images.empty() ||
        (deferred_hit_descriptors ? hit_entry->image_info_count != 0 : !ctx.image_infos.empty());
    bool prelude = false;
    if (Scheduler::PassPreludeEnabled() && scheduler.PreludeOpen() && !copy_shader &&
        !writes_known && !skip_barriers && kept_groups == 0 && !ctx_has_images &&
        !ctx.bound_buffers.empty()) {
        boost::container::static_vector<Runtime::PreludeRange,
                                        Shader::NUM_BUFFERS * Shader::MaxStageTypes>
            ranges;
        for (const auto& bound : ctx.bound_buffers) {
            ranges.push_back({bound.buffer, bound.offset, bound.size, bound.is_written});
        }
        prelude = runtime.TakePreludeRanges(ranges);
    }
    // The game's copy shader: its accesses by the game's address (the precise destinations and
    // the source pages its control list names); its whole paged bindings are not checked.
    const bool want_copy_prelude =
        Scheduler::PassPreludeEnabled() || Scheduler::CopyShaderPreludeEnabled();
    if (want_copy_prelude && scheduler.PreludeOpen() && copy_shader &&
        writes_known && !copy_ranges[0].empty() && !skip_barriers && !ctx_has_images) {
        const u64 cur_tick = scheduler.CurrentTick();
        const bool allow_ready =
            Scheduler::CopyShaderPreludeEnabled() && V2ReadyReads::RangesWanted() &&
            !GameVkDirect::TickHadQueuedPreDispatch(cur_tick);
        bool d1_overlap = false;
        if (allow_ready) {
            if (prelude_d1_pass_serial == scheduler.RenderPassSerial()) {
                for (const auto& [w_addr, w_size] : copy_writes) {
                    if (w_size == 0) {
                        continue;
                    }
                    const u64 w_end = w_addr + w_size;
                    for (const auto& r : prelude_d1_reads) {
                        if (w_addr < r.end && r.begin < w_end) {
                            d1_overlap = true;
                            break;
                        }
                    }
                    if (d1_overlap) {
                        break;
                    }
                }
            }
            for (const auto& [w_addr, w_size] : copy_writes) {
                if (d1_overlap) {
                    break;
                }
                if (w_size != 0 &&
                    V2ReadyReads::NewestOver(scheduler, w_addr, w_size) >= cur_tick) {
                    d1_overlap = true;
                }
            }
        }
        if (!d1_overlap) {
            CopyShaderBatch::Range pre_ctl{0, 0};
            if (!copy_control.buffer && !cs.buffers.empty()) {
                const auto ctl_sharp = cs.buffers[0].GetSharp(cs);
                if (ctl_sharp.base_address != 0) {
                    pre_ctl = {ctl_sharp.base_address,
                               u64(cs_program.dim_x) * ctl_sharp.GetStride()};
                }
            }
            boost::container::static_vector<Runtime::PreludeRange,
                                            Shader::NUM_BUFFERS * Shader::MaxStageTypes>
                buffers;
            for (const auto& bound_buf : ctx.bound_buffers) {
                buffers.push_back(
                    {bound_buf.buffer, bound_buf.offset, bound_buf.size, bound_buf.is_written});
            }
            prelude = runtime.TakePreludeGuest(copy_writes, copy_ranges[0], buffers, allow_ready,
                                               pre_ctl);
        }
    }
    // BB_PASS_PRELUDE_STATS=1: why dispatches inside a pass were not moved, every 5 s.
    static const bool prelude_stats = bb_env_on("BB_PASS_PRELUDE_STATS") != 0;
    if (prelude_stats && scheduler.PreludeOpen()) {
        static std::array<u64, 8> why{};
        static auto last = std::chrono::steady_clock::now();
        const u32 reason = prelude                       ? 0
                           : copy_shader || writes_known ? 1
                           : ctx_has_images              ? 2
                           : ctx.bound_buffers.empty()                              ? 3
                           : std::ranges::any_of(ctx.bound_buffers,
                                                 [](const auto& b) { return !b.buffer; })
                               ? 4
                           : skip_barriers || kept_groups != 0 ? 5
                                                                              : 6;
        ++why[reason];
        if (std::chrono::steady_clock::now() - last > std::chrono::seconds(5)) {
            last = std::chrono::steady_clock::now();
            std::printf("Pass prelude dispatches (5 s): moved %llu; kept: copy shader %llu, images "
                        "%llu, no buffer %llu, paged %llu, kept groups %llu, range clash %llu\n",
                        (unsigned long long)why[0], (unsigned long long)why[1],
                        (unsigned long long)why[2], (unsigned long long)why[3],
                        (unsigned long long)why[4], (unsigned long long)why[5],
                        (unsigned long long)why[6]);
            why = {};
        }
    }
    static const bool batch_copy_barriers = !bb_env_off("BB_COPY_SHADER_BATCH_BARRIER");
    const bool can_batch_copy =
        batch_copy_barriers && copy_shader && writes_known && !copy_ranges[0].empty() &&
        !skip_barriers && !prelude && ctx.bound_images.empty() && ctx.image_infos.empty();
    CopyShaderBatch::Range ctl_guest_range{0, 0};
    if (can_batch_copy && !copy_control.buffer && !cs.buffers.empty()) {
        const auto ctl_sharp = cs.buffers[0].GetSharp(cs);
        if (ctl_sharp.base_address != 0) {
            ctl_guest_range = {ctl_sharp.base_address,
                               u64(cs_program.dim_x) * ctl_sharp.GetStride()};
        }
    }
    const auto t_bar0 = stats_on ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    if (ctx.needs_barrier && !skip_barriers && !prelude) {
        const bool batch_copy =
            can_batch_copy &&
            runtime.CanBatchCopyShader(copy_writes, copy_ranges[0], ctl_guest_range);
        if (!batch_copy) {
            if (stats_on) ComputeCacheStats::Get().barriers_flushed.fetch_add(1, std::memory_order_relaxed);
            runtime.FlushBarriers();
        }
    }

    // Bound above; the rest of the dispatch must not see them.
    copy_control = {};
    buffer_cache.force_writes_in_place = false;
    buffer_cache.precise_writes = nullptr;
    buffer_cache.paged_ranges = {};

    if (!prelude) {
        scheduler.EndRendering();
        mark();
    } else if (stats_on) {
        ComputeCacheStats::Get().prelude_moved.fetch_add(1, std::memory_order_relaxed);
    }
    if (stats_on) {
        ComputeCacheStats::Get().ns_barriers.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_bar0)
                    .count()),
            std::memory_order_relaxed);
    }
    // BB_DISPATCH_LOG=1 (diagnostics): the shape of each kind of real compute dispatch, once: the
    // buffers (size, formatted, written), the groups, and what the image clear detector thinks.
    {
        // =hash: only that shader's dispatches, each of its first 40 with its barrier.
        static const char* const log_env = bb_env("BB_DISPATCH_LOG");
        static const u64 log_only = log_env ? std::strtoull(log_env, nullptr, 16) : 0;
        static const bool log = log_env && (log_only > 1 || bb_env_on("BB_DISPATCH_LOG"));
        if (log && log_only > 1) {
            static u32 told_one = 0;
            if (cs.pgm_hash == log_only && told_one++ < 40) {
                std::string line;
                for (const auto& b : cs.buffers) {
                    const auto sharp = b.GetSharp(cs);
                    line += fmt::format(" [{}{} {:#x}+{}]", b.is_formatted ? "F" : "R",
                                        b.is_written ? "W" : "r", sharp.base_address,
                                        sharp.GetSize());
                }
                std::printf("Dispatch %016llx x%u y%u z%u barrier %d:%s\n",
                            (unsigned long long)cs.pgm_hash, cs_program.dim_x, cs_program.dim_y,
                            cs_program.dim_z, int(ctx.needs_barrier && !skip_barriers), line.c_str());
            }
        } else if (log) {
            static std::mutex mutex;
            static std::set<std::string> told;
            std::string key = fmt::format("{:016x} x{} y{} z{}", cs.pgm_hash, cs_program.dim_x,
                                          cs_program.dim_y, cs_program.dim_z);
            for (const auto& b : cs.buffers) {
                key += fmt::format(" [{}{}{} {}]", b.is_formatted ? "F" : "R", b.is_written ? "W" : "r",
                                   b.is_formatted ? "" : "", b.GetSharp(cs).GetSize());
            }
            if (cs.buffers.size() >= 2 && cs.buffers[1].is_formatted && cs.buffers[1].is_written) {
                const auto target = cs.buffers[1].GetSharp(cs);
                const auto id = texture_cache.FindImageFromRange(target.base_address, target.GetSize(), false);
                if (id) {
                    const auto& image = texture_cache.GetImage(id);
                    key += fmt::format(" image(size {} bits {} depth {} fmt {})", image.info.guest_size,
                                       image.info.num_bits, image.info.props.is_depth ? 1 : 0,
                                       Gcn::NumBitsPerBlock(target.GetDataFmt()));
                } else {
                    key += fmt::format(" NO-IMAGE at {:#x}", target.base_address);
                }
            }
            std::scoped_lock lock{mutex};
            if (told.size() < 400 && told.insert(key).second) {
                std::printf("Dispatch shape: %s\n", key.c_str());
            }
        }
    }
    // BB_PASS_PRELUDE: from here to the dispatch itself, recorded into the pass's prelude.
    std::optional<Scheduler::PreludeCapture> prelude_capture;
    if (prelude) {
        prelude_capture.emplace(scheduler);
    }
    // BB_DRAW_SPLIT=verify: the record phase (descriptor writes and push constants) only reads
    // the prepared context.
    const u32 dim_x = kept_groups ? kept_groups : cs_program.dim_x;
    const u32 dim_y = cs_program.dim_y, dim_z = cs_program.dim_z;
    if (FrameCapture::Active()) {
        FrameCapture::Dispatch(cs.pgm_hash, dim_x, dim_y, dim_z);
    }
    const Breadcrumbs::Crumb crumb{
        .kind = Breadcrumbs::Kind::Dispatch,
        .hash = {cs.pgm_hash, 0},
        .program = {cs.ProgramBase(), 0},
        .count = {dim_x, dim_y, dim_z},
    };
    const Pipeline* const pipe = pipeline; // its handle taken where recorded
    const u32 live_write_count =
        deferred_hit_descriptors ? hit_entry->write_count : u32(ctx.set_writes.size());
    const bool single_lambda_ok =
        direct_compute_on && !prelude && !split_verify && !FrameCapture::Active() &&
        !pipeline->UsesReady() && !pipeline->UsesTable() && !pipeline->HasBindless() &&
        !pipeline->HasModPush() && pipeline->UsesPushDescriptors() &&
        live_write_count < instance.MaxPushDescriptors();
    const auto t_rec0 = stats_on ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    if (single_lambda_ok) {
        if (stats_on) ComputeCacheStats::Get().single_lambda.fetch_add(1, std::memory_order_relaxed);
        const vk::PipelineLayout layout = pipe->GetLayout();
        const u64 set0_hash =
            cached_set0_hash != 0 ? cached_set0_hash : HashLiveSet0Writes(layout, ctx.set_writes);
        const auto rec_plan =
            set0_hash != 0
                ? direct_cache.PlanStreamRecord(
                      scheduler.CurrentTick(), scheduler.RenderPassSerial(),
                      scheduler.CommandBufferEpoch(), scheduler.RecordSerial(),
                      reinterpret_cast<std::uintptr_t>(pipe),
                      std::bit_cast<u64>(VkPipelineLayout(layout)), set0_hash)
                : DirectCompute::ComputeStreamRecordPlan{true, true};
        if (set0_hash == 0) {
            direct_cache.InvalidateStreamState();
        }
        const Shader::PushData push = ctx.push_data;
        const bool need_bind = rec_plan.need_bind_pipeline;
        const bool need_push_desc = rec_plan.need_push_descriptors && live_write_count != 0;
        if (stats_on) {
            if (!need_bind) ComputeCacheStats::Get().skip_bind_pipe.fetch_add(1, std::memory_order_relaxed);
            if (!need_push_desc) ComputeCacheStats::Get().skip_push_desc.fetch_add(1, std::memory_order_relaxed);
        }
        if (!need_push_desc) {
            scheduler.RecordCrumb(crumb, [layout, push, pipe, need_bind, dim_x, dim_y,
                                          dim_z](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0u, sizeof(push),
                                     &push);
                if (need_bind) {
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
                }
                cmdbuf.dispatch(dim_x, dim_y, dim_z);
            });
        } else if (!scheduler.IsRecordingDeferred()) {
            if (deferred_hit_descriptors) {
                PopulateCtxDescriptorsFromEntry(ctx, *hit_entry);
                deferred_hit_descriptors = false;
            }
            const auto& writes_ref = ctx.set_writes;
            scheduler.RecordCrumb(crumb, [&](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0u, sizeof(push),
                                     &push);
                cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes_ref);
                if (need_bind) {
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
                }
                cmdbuf.dispatch(dim_x, dim_y, dim_z);
            });
        } else if (deferred_hit_descriptors) {
            const auto& entry = *hit_entry;
            std::array<vk::DescriptorImageInfo, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
                tmp_imgs;
            for (u32 i = 0; i < entry.image_info_count; ++i) {
                const auto& ii = entry.image_infos[i];
                tmp_imgs[i] = vk::DescriptorImageInfo{
                    vk::Sampler{std::bit_cast<VkSampler>(ii.vk_sampler)},
                    vk::ImageView{std::bit_cast<VkImageView>(ii.vk_image_view)},
                    static_cast<vk::ImageLayout>(ii.vk_image_layout)};
            }
            std::array<vk::DescriptorBufferInfo,
                       DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
                tmp_bufs;
            for (u32 i = 0; i < entry.buffer_info_count; ++i) {
                const auto& bi = entry.buffer_infos[i];
                tmp_bufs[i] = vk::DescriptorBufferInfo{
                    vk::Buffer{std::bit_cast<VkBuffer>(bi.vk_buffer)}, bi.offset, bi.range};
            }
            const std::span<const vk::DescriptorImageInfo> img_span{tmp_imgs.data(),
                                                                    entry.image_info_count};
            const std::span<const vk::DescriptorBufferInfo> buf_span{tmp_bufs.data(),
                                                                     entry.buffer_info_count};
            scheduler.ReserveRecordData(entry.write_count * sizeof(vk::WriteDescriptorSet) +
                                        img_span.size_bytes() + buf_span.size_bytes() + 128);
            const auto rec_imgs = scheduler.RecordData(img_span);
            const auto rec_bufs = scheduler.RecordData(buf_span);
            std::array<vk::WriteDescriptorSet, DirectCompute::ComputeDispatchCache::kMaxCachedWrites>
                tmp_writes;
            for (u32 i = 0; i < entry.write_count; ++i) {
                const auto& cw = entry.writes[i];
                vk::WriteDescriptorSet w{};
                w.dstBinding = cw.dst_binding;
                w.dstArrayElement = cw.dst_array_element;
                w.descriptorCount = cw.descriptor_count;
                w.descriptorType = static_cast<vk::DescriptorType>(cw.vk_descriptor_type);
                if (cw.is_image != 0) {
                    w.pImageInfo = rec_imgs.data() + cw.info_index;
                } else {
                    w.pBufferInfo = rec_bufs.data() + cw.info_index;
                }
                tmp_writes[i] = w;
            }
            const auto recorded = scheduler.RecordData(
                std::span<const vk::WriteDescriptorSet>{tmp_writes.data(), entry.write_count});
            scheduler.RecordCrumb(crumb, [layout, push, recorded, pipe, need_bind, dim_x, dim_y,
                                          dim_z](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0u, sizeof(push),
                                     &push);
                cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, recorded);
                if (need_bind) {
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
                }
                cmdbuf.dispatch(dim_x, dim_y, dim_z);
            });
        } else {
            const auto within = [](const auto* p_info, u32 count, const auto& arr) {
                return p_info >= arr.data() && p_info + count <= arr.data() + arr.size();
            };
            const std::span<const vk::DescriptorImageInfo> img_span{ctx.image_infos.data(),
                                                                    ctx.image_infos.size()};
            const std::span<const vk::DescriptorBufferInfo> buf_span{ctx.buffer_infos.data(),
                                                                     ctx.buffer_infos.size()};
            const std::span<const vk::DescriptorBufferInfo> tbl_span{
                ctx.constant_table_infos.data(), ctx.constant_table_infos.size()};
            scheduler.ReserveRecordData(ctx.set_writes.size() * sizeof(vk::WriteDescriptorSet) +
                                        img_span.size_bytes() + buf_span.size_bytes() +
                                        tbl_span.size_bytes() + 256);
            const auto recorded =
                scheduler.RecordData(std::span<const vk::WriteDescriptorSet>{ctx.set_writes});
            const auto rec_imgs = scheduler.RecordData(img_span);
            const auto rec_bufs = scheduler.RecordData(buf_span);
            const auto rec_tbls = scheduler.RecordData(tbl_span);
            for (auto& w : std::span{const_cast<vk::WriteDescriptorSet*>(recorded.data()),
                                     recorded.size()}) {
                if (w.pImageInfo && within(w.pImageInfo, w.descriptorCount, img_span)) {
                    w.pImageInfo = rec_imgs.data() + (w.pImageInfo - img_span.data());
                }
                if (w.pBufferInfo) {
                    if (within(w.pBufferInfo, w.descriptorCount, buf_span)) {
                        w.pBufferInfo = rec_bufs.data() + (w.pBufferInfo - buf_span.data());
                    } else if (within(w.pBufferInfo, w.descriptorCount, tbl_span)) {
                        w.pBufferInfo = rec_tbls.data() + (w.pBufferInfo - tbl_span.data());
                    }
                }
            }
            scheduler.RecordCrumb(crumb, [layout, push, recorded, pipe, need_bind, dim_x, dim_y,
                                          dim_z](vk::CommandBuffer cmdbuf) {
                cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0u, sizeof(push),
                                     &push);
                cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, recorded);
                if (need_bind) {
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
                }
                cmdbuf.dispatch(dim_x, dim_y, dim_z);
            });
        }
        if (set0_hash != 0) {
            direct_cache.NoteRecordSerial(scheduler.RecordSerial());
        }
    } else {
        if (stats_on) ComputeCacheStats::Get().fallback_bind.fetch_add(1, std::memory_order_relaxed);
        if (deferred_hit_descriptors) {
            PopulateCtxDescriptorsFromEntry(ctx, *hit_entry);
            deferred_hit_descriptors = false;
        }
        direct_cache.InvalidateStreamState();
        if (split_verify) {
            CaptureDrawSplit(ctx);
        }
        RecordDrawBindings(*pipeline, ctx);
        if (split_verify) {
            CheckDrawSplit(ctx);
        }
        scheduler.RecordCrumb(crumb, [=](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
            cmdbuf.dispatch(dim_x, dim_y, dim_z);
        });
    }
    prelude_capture.reset();
    const auto t_rst0 = stats_on ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    if (stats_on) {
        ComputeCacheStats::Get().ns_record.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(t_rst0 - t_rec0).count()),
            std::memory_order_relaxed);
    }
    static const u64 log_barriers_after = [] {
        const char* env = bb_env("BB_BARRIER_LOG_AFTER");
        return env ? std::strtoull(env, nullptr, 16) : 0ull;
    }();
    if (log_barriers_after != 0 && cs.pgm_hash == log_barriers_after) [[unlikely]] {
        Runtime::tls_log_next_flush = true;
    }
    // BB_GPU_PROFILE_SPLIT=1: what is recorded after a dispatch until the next mark gets its own
    // label instead of the dispatch's (a one-group dispatch measured ~1 ms on the Steam Deck).
    if (auto* profiler = GpuProfiler::Get()) {
        static const bool split = bb_env_on("BB_GPU_PROFILE_SPLIT") != 0;
        if (split) {
            profiler->Mark(cs.pgm_hash ^ 0xAF7Eull, [&] {
                return fmt::format("after dispatch cs {:016x}", cs.pgm_hash);
            });
        }
    }
    if (ShaderReplace::VerifyFor(cs.pgm_hash)) {
        ShaderReplace::ReportIfDue(cs.pgm_hash);
    }

    if (skip_barriers || prelude) {
        ctx.bound_buffers.clear(); // no write marks: the draws after it wait for nothing
    }
    W().paged_writes_known = writes_known;
    if (can_batch_copy) {
        runtime.SetCopyShaderBatchRecording(true);
    }
    ResetBindings(true, ctx);
    W().paged_writes_known = false;
    if (can_batch_copy) {
        runtime.NoteCopyShaderBatch(copy_writes, copy_ranges[0], ctl_guest_range);
    }
    // What it wrote in the game's memory (constants of the draws after it): copied into VRAM
    // here, outside any render pass, and read there instead of over the bus.
    if (writes_known && !skip_barriers) {
        buffer_cache.ShadowGpuWrites(copy_writes);
    }
    if (!direct_compute_on || direct_cache.ShouldKickRecording()) {
        if (stats_on) ComputeCacheStats::Get().kicks.fetch_add(1, std::memory_order_relaxed);
        scheduler.KickRecording();
    }
    if (stats_on) {
        const auto t_end = std::chrono::steady_clock::now();
        auto& st = ComputeCacheStats::Get();
        st.ns_reset.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_rst0).count()),
            std::memory_order_relaxed);
        st.ns_total.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_rec_start).count()),
            std::memory_order_relaxed);
        st.MaybeReport();
    }
}

void Rasterizer::DispatchIndirect(VAddr address, u32 offset, u32 size) {
    NoteStreamWork(); // BB_STREAM_SUBMIT: a dispatch is GPU work a mid-decode flush may hand over
    FlushPendingGameVkSpans();
    // Here, not in DispatchIndirectRecord: the draw pipe replays the record once per packet.
    // The frame stats count indirect dispatches only when the census needs the total (it
    // subtracts the compute queues' own dispatches from it).
    static const bool census = bb_env_on("BB_CP_CENSUS");
    if (census) {
        BbStats::dispatches.fetch_add(1, std::memory_order_relaxed);
    }
    // bbport: handed to the recording thread like direct dispatches.
    const bool pipelined = UseDrawPipe() && !BbToggle::Disabled(BbToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
    }
    const bool stats_on = ComputeCacheStats::Enabled();
    const auto t_pipe0 = stats_on ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (stats_on) {
        auto& st = ComputeCacheStats::Get();
        st.get_pipeline_ns.fetch_add(
            u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_pipe0)
                    .count()),
            std::memory_order_relaxed);
        if (pipelined) {
            st.dispatch_pipelined.fetch_add(1, std::memory_order_relaxed);
        } else {
            st.dispatch_direct.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!pipeline) {
        SkipCensus::NoteDispatch(SkipCensus::Site::NoPipeline, SkipCensus::TakeReason());
        return;
    }
    SkipCensus::NoteDispatch(SkipCensus::Site::Recorded);
    if (pipelined) {
        const IndirectDraw indirect = {address + offset, 0, size, 1};
        PostDraw(pipeline, nullptr, false, 0, &CsRegs(), &indirect);
        return;
    }
    DispatchIndirectRecord(pipeline, address + offset, size);
}

void Rasterizer::DispatchIndirectRecord(const ComputePipeline* pipeline, VAddr address,
                                        u32 size) {
    auto& ctx = W().draw_bindings;
    const bool split_verify = draw_split_verify;
    ++work_after_early;
    buffer_cache.NewPacket();
    scheduler.PopPendingOperations();
    if (!BindResources(pipeline, ctx)) {
        return;
    }
    const auto [buffer, base] = buffer_cache.ObtainBuffer(address, size, false);
    ctx.needs_barrier |= runtime.IsBufferAccessed(buffer, base, size);

    if (ctx.needs_barrier) {
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    // Group counts checked on the GPU first (vk_indirect_guard.h); recorded before the
    // pipeline's bindings, which the check's own pipeline would disturb.
    vk::Buffer args = buffer->Handle();
    u64 args_offset = base;
    auto& direct_cache = DirectCompute::ComputeDispatchCache::For(this);
    direct_cache.InvalidateStreamState();
    if (IndirectGuard::Enabled()) {
        // One guard and its ring for all threads: pass workers dispatch at once.
        const auto pool_lock = buffer_cache.PoolLock();
        if (!indirect_guard) {
            indirect_guard = std::make_unique<IndirectGuard>(instance, scheduler);
        }
        std::tie(args, args_offset) = indirect_guard->CheckArgs(*buffer, base);
    }
    if (split_verify) {
        CaptureDrawSplit(ctx);
    }
    RecordDrawBindings(*pipeline, ctx);
    if (split_verify) {
        CheckDrawSplit(ctx);
    }

    const vk::Buffer raw_args = buffer->Handle();
    const u64 raw_offset = base;
    const auto& cs_crumb = pipeline->GetStage(Shader::SwStage::Compute);
    const u32 args_slot = Breadcrumbs::ArgsSlot();
    const Breadcrumbs::Crumb crumb{
        .kind = Breadcrumbs::Kind::DispatchIndirect,
        .hash = {cs_crumb.pgm_hash, 0},
        .program = {cs_crumb.ProgramBase(), 0},
        .address = address,
        .count = {buffer_cache.IsInPlace(address, size) ? 1u : 0u, 0, 0},
        .args_slot = args_slot,
    };
    const Pipeline* const pipe = pipeline; // its handle taken where recorded
    scheduler.RecordCrumb(crumb, [=](vk::CommandBuffer cmdbuf) {
        Breadcrumbs::CopyArgs(cmdbuf, raw_args, raw_offset, args_slot); // what the game wrote
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
        cmdbuf.dispatchIndirect(args, args_offset);
    });
    ShaderReplace::ReportIfDue(cs_crumb.pgm_hash);

    ResetBindings(true, ctx);
    if (!DirectCompute::DirectComputeEnabled() || direct_cache.ShouldKickRecording()) {
        scheduler.KickRecording();
    }
}

} // namespace Vulkan
