// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/draw_census.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <unordered_set>

#include "shim/bb_env.h"

namespace DrawCensus {

namespace {

u64 Mix(u64 a, u64 b) {
    a ^= b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2);
    return a * 0xFF51AFD7ED558CCDull;
}

/// Stage B's wall clock (draw_census runs on the draw recording thread, which owns its state).
u64 ClockNs() {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

/// The depths a draw is found at in the previous frame, deepest first.
enum Level : u32 {
    Exact,     ///< the same draw, constants too
    Constants, ///< only its constants differ
    Params,    ///< also its counts or viewports
    Addresses, ///< also where its buffers are (the same sizes and strides)
    Sizes,     ///< also its buffers' sizes
    Textures,  ///< also its images or samplers: only the pipeline and the pass are the same
    New,       ///< a pipeline or pass the previous frame did not draw with
    NumLevels,
};
constexpr std::array<const char*, NumLevels> LevelNames{
    "exact", "constants", "+params", "+addresses", "+sizes", "+textures", "new"};

struct Frame {
    std::unordered_set<u64> keys[NumLevels - 1];
    std::unordered_set<u64> passes;       ///< sequences of a pass's draws (without constants)
    std::unordered_set<u64> shape_passes; ///< the same without buffer offsets and constants
    std::unordered_set<u64> pairs;        ///< (previous draw, draw) in a pass
    std::unordered_set<u64> buffers, vertices;
    void Clear() {
        for (auto& set : keys) {
            set.clear();
        }
        buffers.clear();
        vertices.clear();
        passes.clear();
        shape_passes.clear();
        pairs.clear();
    }
};

struct PassBucket {
    u64 passes = 0, draws = 0, ns = 0;
};

/// The pass sizes the time is reported by (T5: which passes are worth a worker of their own).
constexpr std::array<const char*, 6> PassBucketNames{"1", "2-4", "5-16", "17-64", "65-256",
                                                     "257+"};

u32 PassBucketOf(u64 draws) {
    if (draws <= 1) return 0;
    if (draws <= 4) return 1;
    if (draws <= 16) return 2;
    if (draws <= 64) return 3;
    if (draws <= 256) return 4;
    return 5;
}

struct Totals {
    u64 frames = 0, draws = 0;
    std::array<u64, NumLevels> levels{};
    u64 pipe_runs = 0, pipe_run2 = 0, pipe_run8 = 0;   ///< runs of the same pipeline in a pass
    u64 tex_runs = 0, tex_run2 = 0, tex_run8 = 0;      ///< ... and the same textures
    u64 passes = 0, pass_draws = 0, repeat_pass_draws = 0, shape_pass_draws = 0;
    u64 pass_ns = 0;                                  ///< stage B time inside passes
    std::array<PassBucket, 6> pass_buckets{};
    u64 pair_hits = 0;
    u64 same_buffers = 0, same_vertices = 0, same_guest = 0;
    u64 ring_bindings = 0, stream_bindings = 0, buffer_bindings = 0, vertex_bindings = 0;
};

struct State {
    Frame frames[2];
    u32 current = 0;
    u64 frame = ~0ull;
    Totals totals;
    std::chrono::steady_clock::time_point printed = std::chrono::steady_clock::now();

    // The pass being drawn.
    u64 pass_seq = 0, shape_seq = 0, pass_count = 0, last_key = 0;
    u64 pass_start_ns = 0;    ///< the first draw of the pass (its stage B time starts there)
    u64 last_note_end_ns = 0; ///< the previous draw: the frame ends there, not at the next one
    u64 census_ns = 0;        ///< the census's own time: not stage B, subtracted from the pass
    u64 pipe_key = 0, pipe_len = 0, tex_key = 0, tex_len = 0;

    Frame& Now() {
        return frames[current];
    }
    Frame& Before() {
        return frames[current ^ 1];
    }

    void EndRun(u64 len, u64& runs, u64& run2, u64& run8) {
        if (len == 0) {
            return;
        }
        ++runs;
        run2 += len >= 2 ? len : 0;
        run8 += len >= 8 ? len : 0;
    }

    void EndPass(u64 now) {
        EndRun(pipe_len, totals.pipe_runs, totals.pipe_run2, totals.pipe_run8);
        EndRun(tex_len, totals.tex_runs, totals.tex_run2, totals.tex_run8);
        pipe_len = tex_len = 0;
        pipe_key = tex_key = 0;
        if (pass_count != 0) {
            const u64 spent = now > pass_start_ns + census_ns ? now - pass_start_ns - census_ns : 0;
            const u64 ns = spent;
            const u32 bucket = PassBucketOf(pass_count);
            totals.pass_buckets[bucket].passes += 1;
            totals.pass_buckets[bucket].draws += pass_count;
            totals.pass_buckets[bucket].ns += ns;
            totals.pass_ns += ns;
            ++totals.passes;
            totals.pass_draws += pass_count;
            if (Before().passes.contains(pass_seq)) {
                totals.repeat_pass_draws += pass_count;
            }
            if (Before().shape_passes.contains(shape_seq)) {
                totals.shape_pass_draws += pass_count;
            }
            Now().passes.insert(pass_seq);
            Now().shape_passes.insert(shape_seq);
        }
        pass_seq = shape_seq = pass_count = last_key = 0;
        pass_start_ns = 0;
        census_ns = 0;
    }

    void EndFrame(u64 now) {
        EndPass(now);
        last_note_end_ns = 0;
        ++totals.frames;
        current ^= 1;
        Now().Clear();
        const auto now_tp = std::chrono::steady_clock::now();
        if (now_tp - printed < std::chrono::seconds(5) || totals.frames < 2) {
            return;
        }
        printed = now_tp;
        Print();
        totals = {};
    }

    void Print() const {
        const Totals& t = totals;
        const double draws = double(t.draws ? t.draws : 1);
        const auto pct = [&](u64 n) { return 100.0 * double(n) / draws; };
        std::printf("Draw census: %llu frames, %.0f draws a frame; found in the previous frame:",
                    (unsigned long long)t.frames, double(t.draws) / double(t.frames));
        for (u32 i = 0; i < NumLevels; ++i) {
            std::printf(" %s %.1f%%", LevelNames[i], pct(t.levels[i]));
        }
        std::printf("\n");
        std::printf("Draw census: runs in a pass: same pipeline %.1f draws/run (%.1f%% in runs >=2, "
                    "%.1f%% >=8); same pipeline+textures %.1f draws/run (%.1f%% >=2, %.1f%% >=8)\n",
                    t.pipe_runs ? double(t.draws) / double(t.pipe_runs) : 0.0, pct(t.pipe_run2),
                    pct(t.pipe_run8), t.tex_runs ? double(t.draws) / double(t.tex_runs) : 0.0,
                    pct(t.tex_run2), pct(t.tex_run8));
        std::printf("Draw census: %.1f passes a frame, %.1f draws a pass; stage B in passes %.2f "
                    "ms/frame (%.2f us/draw); draws in passes repeated as a whole %.1f%% "
                    "(%.1f%% with buffer offsets as data); draws whose predecessor in the pass was "
                    "the same last frame %.1f%%\n",
                    double(t.passes) / double(t.frames),
                    t.passes ? double(t.pass_draws) / double(t.passes) : 0.0,
                    double(t.pass_ns) / 1e6 / double(t.frames),
                    t.draws ? double(t.pass_ns) / 1000.0 / double(t.draws) : 0.0,
                    pct(t.repeat_pass_draws), pct(t.shape_pass_draws), pct(t.pair_hits));
        std::printf("Draw census: stage B time by draws in a pass:");
        const auto time_pct = [&](u64 ns) {
            return t.pass_ns ? 100.0 * double(ns) / double(t.pass_ns) : 0.0;
        };
        for (u32 i = 0; i < t.pass_buckets.size(); ++i) {
            const PassBucket& bucket = t.pass_buckets[i];
            std::printf(" %s %.0f%% (%.1f passes, %.1f draws/frame)", PassBucketNames[i],
                        time_pct(bucket.ns), double(bucket.passes) / double(t.frames),
                        double(bucket.draws) / double(t.frames));
        }
        std::printf("\n");
        std::printf("Draw census: bindings a draw: constant ring %.2f, stream copies %.2f, shader "
                    "buffers in place %.2f, vertex buffers %.2f; same as last frame (with the "
                    "pipeline, textures, sizes): shader buffers %.1f%%, vertex/index %.1f%% (by the game's addresses %.1f%%)\n",
                    double(t.ring_bindings) / draws, double(t.stream_bindings) / draws,
                    double(t.buffer_bindings) / draws, double(t.vertex_bindings) / draws,
                    pct(t.same_buffers), pct(t.same_vertices), pct(t.same_guest));
    }
};

State& Get() {
    thread_local State state;
    return state;
}

} // namespace

bool Enabled() {
    static const bool on = bb_env_on("BB_DRAW_CENSUS");
    return on;
}

void Note(const Parts& parts, bool pass_begins, u64 frame) {
    State& s = Get();
    const u64 now = ClockNs();
    if (frame != s.frame) {
        if (s.frame != ~0ull) {
            s.EndFrame(s.last_note_end_ns != 0 ? s.last_note_end_ns : now);
        }
        s.frame = frame;
    } else if (pass_begins) {
        s.EndPass(now);
    }
    if (s.pass_count == 0) {
        s.pass_start_ns = now;
    }
    // Deepest first: textures level = pipeline + textures, ... exact = everything.
    const u64 k_textures = Mix(parts.pipe, parts.textures);
    const u64 k_sizes = Mix(k_textures, parts.sizes);
    const u64 k_addresses = Mix(Mix(k_sizes, parts.buffers), parts.vertices);
    const u64 k_params = Mix(k_addresses, parts.params);
    const u64 k_exact = Mix(k_params, parts.constants);
    const std::array<u64, NumLevels - 1> keys{k_exact, k_params, k_addresses, k_sizes, k_textures,
                                              parts.pipe};
    // Which addresses stay: the shader buffers', the vertex and index buffers'.
    const u64 k_shader_buffers = Mix(k_sizes, parts.buffers);
    const u64 k_vertices = Mix(k_sizes, ~parts.vertices);
    const u64 k_guest = Mix(k_sizes, parts.guest_vertices ^ 0x5bd1e995ull);
    s.totals.same_guest += s.Before().vertices.contains(k_guest);
    s.Now().vertices.insert(k_guest);
    s.totals.same_buffers += s.Before().buffers.contains(k_shader_buffers);
    s.totals.same_vertices += s.Before().vertices.contains(k_vertices);
    s.Now().buffers.insert(k_shader_buffers);
    s.Now().vertices.insert(k_vertices);
    s.totals.ring_bindings += parts.ring_bindings;
    s.totals.stream_bindings += parts.stream_bindings;
    s.totals.buffer_bindings += parts.buffer_bindings;
    s.totals.vertex_bindings += parts.vertex_bindings;
    Level level = New;
    for (u32 i = 0; i < keys.size(); ++i) {
        if (s.Before().keys[i].contains(keys[i])) {
            level = Level(i);
            break;
        }
    }
    for (u32 i = 0; i < keys.size(); ++i) {
        s.Now().keys[i].insert(keys[i]);
    }
    ++s.totals.draws;
    ++s.totals.levels[level];

    // Runs of the same pipeline (one multi-draw with per-draw tables) and of the same pipeline
    // and textures (one multi-draw with constants and buffers as per-draw data).
    if (parts.pipe == s.pipe_key && s.pipe_len) {
        ++s.pipe_len;
    } else {
        s.EndRun(s.pipe_len, s.totals.pipe_runs, s.totals.pipe_run2, s.totals.pipe_run8);
        s.pipe_key = parts.pipe;
        s.pipe_len = 1;
    }
    if (k_textures == s.tex_key && s.tex_len) {
        ++s.tex_len;
    } else {
        s.EndRun(s.tex_len, s.totals.tex_runs, s.totals.tex_run2, s.totals.tex_run8);
        s.tex_key = k_textures;
        s.tex_len = 1;
    }

    // The pass as a sequence: replayed whole when the previous frame drew the same one.
    const u64 pair = Mix(s.last_key, k_params);
    if (s.pass_count != 0 && s.Before().pairs.contains(pair)) {
        ++s.totals.pair_hits;
    }
    s.Now().pairs.insert(pair);
    s.pass_seq = Mix(s.pass_seq, k_params);
    s.shape_seq = Mix(s.shape_seq, Mix(k_sizes, parts.params));
    s.last_key = k_params;
    ++s.pass_count;
    // The last draw's end, so the frame's last pass does not run into the next frame's gap.
    // census_ns holds the hash time of this note already: subtracting it from the end, not from
    // the start, keeps the last pass's own time.
    const u64 end = ClockNs();
    s.census_ns += end - now;
    s.last_note_end_ns = end;
}

} // namespace DrawCensus
