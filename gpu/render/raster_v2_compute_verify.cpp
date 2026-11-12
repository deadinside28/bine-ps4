// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, compute correctness check (BB_SHADER_V2=verify): a dispatch the v2 gate
// bound is run twice on the same inputs, once with the old pipeline and once with the v2 module,
// and the written buffers are compared on the host.
//
// The draw verify (raster_verify.cpp) can give each pass a scratch target of its own; a dispatch
// writes its outputs in place, so the order here is: snapshot the written buffers, run the old
// pipeline, keep its outputs, put the snapshot back, run v2 and compare. The v2 run is the one
// whose outputs the game keeps, so a verified dispatch costs two GPU runs and two finishes but
// needs no third run. Dispatches whose written buffers are too large, whose V# turns paged at
// bind time or whose old pipeline is missing keep the normal v2 path and are counted as skips.

#include "render/raster_internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "render/shader_v2.h"
#include "shader/info.h"
#include "shader/resource.h"
#include "shim/bb_env.h"

namespace Vulkan {

namespace {

struct ProgramStat {
    u64 dispatches = 0;
    u64 changed = 0;  ///< dispatches whose old run changed at least one output byte
    u64 differed = 0; ///< dispatches with at least one differing byte
    u64 multi_compared = 0; ///< dispatches whose outputs were compared as 16-byte multisets
    u64 multi_differed = 0; ///< of those, dispatches whose multiset differs (not just the order)
    u64 bytes = 0;
    u64 max_u32 = 0;
    double max_float = 0.0;
    u32 prints = 0;
};

struct State {
    std::mutex mutex;
    std::map<u64, u32> compared; ///< verified dispatches per program (the limit)
    std::map<u64, ProgramStat> stats;
    std::set<std::string> told_skips;
    bool registered = false;
};

State& VerifyState() {
    static State state;
    return state;
}

void PrintAtExit() {
    State& state = VerifyState();
    std::scoped_lock lock{state.mutex};
    if (state.stats.empty()) {
        return;
    }
    u64 dispatches = 0, differed = 0, multi_compared = 0, multi_differed = 0;
    for (const auto& [pgm, stat] : state.stats) {
        dispatches += stat.dispatches;
        differed += stat.differed;
        multi_compared += stat.multi_compared;
        multi_differed += stat.multi_differed;
    }
    std::printf("V2 compute verify: %llu dispatches compared, %llu with differing bytes, %llu of "
                "%llu with a differing 16-byte multiset, %zu programs\n",
                static_cast<unsigned long long>(dispatches),
                static_cast<unsigned long long>(differed),
                static_cast<unsigned long long>(multi_differed),
                static_cast<unsigned long long>(multi_compared), state.stats.size());
    for (const auto& [pgm, stat] : state.stats) {
        std::printf("V2 compute verify:   cs %016llx: %llu dispatches (%llu changed, %llu differ), "
                    "%llu bytes, %llu/%llu multiset differ, max |d| u32 %llu float %g\n",
                    static_cast<unsigned long long>(pgm),
                    static_cast<unsigned long long>(stat.dispatches),
                    static_cast<unsigned long long>(stat.changed),
                    static_cast<unsigned long long>(stat.differed),
                    static_cast<unsigned long long>(stat.bytes),
                    static_cast<unsigned long long>(stat.multi_differed),
                    static_cast<unsigned long long>(stat.multi_compared),
                    static_cast<unsigned long long>(stat.max_u32), stat.max_float);
    }
    std::fflush(stdout);
}

void Bootstrap() {
    State& state = VerifyState();
    if (state.registered) {
        return;
    }
    state.registered = true;
    std::atexit(PrintAtExit);
}

/// Say once why a dispatch was left to the normal v2 path (the same set of reasons, not each one).
void NoteSkip(const char* reason) {
    State& state = VerifyState();
    std::scoped_lock lock{state.mutex};
    if (state.told_skips.insert(reason).second) {
        std::printf("V2 compute verify: skip: %s\n", reason);
    }
}

struct Range {
    const VideoCore::Buffer* buffer = nullptr;
    u64 offset = 0;
    u64 size = 0;
    u64 host = 0; ///< offset of the pre-state in the host staging buffer
};

} // namespace

bool Rasterizer::VerifyV2Dispatch(const ComputePipeline& pipeline, DrawBindingContext& ctx) {
    if (!ShaderV2::Verify()) {
        return false;
    }
    constexpr u32 compute_stage = u32(Shader::SwStage::Compute);
    if ((pipeline.V2Stages() & (1u << compute_stage)) == 0) {
        return false;
    }
    Bootstrap();
    const Shader::Info& cs = pipeline.GetStage(Shader::SwStage::Compute);
    const auto& cs_regs = CsRegs();

    const u32 limit = u32(std::max<long long>(
        1, bb_env_int("BB_SHADER_V2_VERIFY_DISPATCHES", 16)));
    {
        State& state = VerifyState();
        std::scoped_lock lock{state.mutex};
        if (state.compared[cs.pgm_hash] >= limit) {
            return false;
        }
    }

    const u64 cap =
        u64(std::max<long long>(0, bb_env_int("BB_SHADER_V2_VERIFY_DISPATCH_BYTES", 16 << 20)));
    u64 estimate = 0;
    for (const auto& buffer : cs.buffers) {
        if (!buffer.is_written) {
            continue;
        }
        if (buffer.IsSpecial()) {
            estimate += 64 * 1024; // the GDS window
            continue;
        }
        const Gcn::Buffer sharp = buffer.GetSharp(cs);
        if (sharp.base_address == 0 || sharp.GetSize() == 0) {
            NoteSkip("empty buffer");
            return false;
        }
        if (Shader::IsPagedBuffer(VideoCore::BufferCache::LayerPagedActive(), sharp,
                                  buffer.is_formatted, cs.pgm_hash)) {
            // The old path may bind it paged per dispatch even when the program's gate passed.
            NoteSkip("paged buffer");
            return false;
        }
        estimate += sharp.GetSize();
    }
    if (estimate == 0) {
        NoteSkip("no written buffer");
        return false;
    }
    if (estimate > cap) {
        NoteSkip("written buffers too large");
        return false;
    }

    // The pipeline this dispatch would use with BB_SHADER_V2=off, as the draw verify does.
    ShaderV2::ForceOldSelection(true);
    const ComputePipeline* old = pipeline_cache.GetComputePipeline();
    ShaderV2::ForceOldSelection(false);
    if (old == nullptr || old == &pipeline || old->V2Stages() != 0) {
        NoteSkip("old pipeline not available");
        return false;
    }
    // Verify runs with the draw pipe off (ShaderV2::Verify() makes UseDrawPipe false), so the
    // selection above reads this dispatch's own CS registers; the hash still guards a selection
    // that went to another program, which would make the comparison meaningless.
    if (old->GetStage(Shader::SwStage::Compute).pgm_hash != cs.pgm_hash) {
        NoteSkip("old pipeline is another program");
        return false;
    }
    // BB_SHADER_V2_VERIFY_CONTROL=1: the second pass uses the old pipeline too; the comparison
    // must then report zero differences, so a nonzero result is a harness bug.
    static const bool control = [] {
        const char* value = bb_env("BB_SHADER_V2_VERIFY_CONTROL");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    static bool control_printed = false;
    if (control && !control_printed) {
        control_printed = true;
        std::printf("V2 compute verify: control: the second pass uses the old pipeline\n");
    }
    const ComputePipeline* second = control ? old : &pipeline;

    // The old bindings first, the second pass's last: the v2 descriptors are the ones the dispatch that
    // stays in the stream uses, so nothing may be prepared over them afterwards. Both must be
    // ready before the snapshot: preparing a binding can record uploads and move data.
    DrawBindingContext& old_ctx = verify_old_bindings;
    old_ctx = DrawBindingContext{};
    // The old bindings prepared but no old dispatch ran: drop them without marking GPU accesses
    // (a paged entry would drop write shadows the GPU never wrote).
    const auto forget_old_bindings = [&] {
        for (const VideoCore::ImageId id : old_ctx.bound_images) {
            texture_cache.GetImage(id).BindingState() = {};
        }
        old_ctx.bound_images.clear();
        old_ctx.bound_buffers.clear();
        old_ctx.needs_barrier = false;
    };
    // BindResources returns false after a host replacement (an HLE substitution) has done the
    // dispatch itself; the caller's normal path would then run the same substitution again (it is
    // chosen by the program, not by the pipeline), so claim the dispatch here.
    if (!BindResources(old, old_ctx)) {
        forget_old_bindings();
        return true;
    }
    if (!BindResources(second, ctx)) {
        forget_old_bindings();
        return true;
    }

    // The v2 binding is ready: from here the dispatch is recorded here, either compared or, when
    // the outputs cannot be snapshotted, exactly as the normal path would record it.
    const auto record_v2_only = [&] {
        scheduler.EndRendering();
        if (ctx.needs_barrier) {
            runtime.FlushBarriers();
        }
        RecordDrawBindings(*second, ctx);
        const ComputePipeline* pipe = second;
        const u32 dim_x = cs_regs.dim_x, dim_y = cs_regs.dim_y, dim_z = cs_regs.dim_z;
        scheduler.Record([pipe, dim_x, dim_y, dim_z](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
            cmdbuf.dispatch(dim_x, dim_y, dim_z);
        });
        ResetBindings(true, ctx);
        ++work_total;
        scheduler.KickRecording();
    };
    const auto add_ranges = [](const DrawBindingContext& bounds, std::vector<Range>& out) {
        for (const auto& bound : bounds.bound_buffers) {
            if (!bound.is_written) {
                continue;
            }
            // A paged binding is a null entry (the old path reaches it through the page table the
            // v2 module does not model); it cannot be snapshotted here.
            if (bound.buffer == nullptr || bound.size == 0) {
                return false;
            }
            if ((bound.offset & 3) != 0 || (bound.size & 3) != 0) {
                return false;
            }
            out.push_back({bound.buffer, bound.offset, bound.size, 0});
        }
        return true;
    };

    std::vector<Range> v2_ranges, old_ranges, ranges;
    bool usable = add_ranges(ctx, v2_ranges) && add_ranges(old_ctx, old_ranges);
    const auto same = [](const Range& a, const Range& b) {
        return a.buffer == b.buffer && a.offset == b.offset && a.size == b.size;
    };
    if (usable) {
        // A buffer the v2 module writes must be the very one the old pipeline writes: if the two
        // binders resolved a V# to different storage (a formatted/texel view, a moved copy), the
        // comparison would see different memory and say nothing about the translation.
        usable = std::ranges::all_of(v2_ranges, [&](const Range& range) {
            return std::ranges::any_of(old_ranges,
                                       [&](const Range& other) { return same(range, other); });
        });
        ranges = std::move(v2_ranges);
        ranges.insert(ranges.end(), old_ranges.begin(), old_ranges.end());
        std::ranges::sort(ranges, [](const Range& a, const Range& b) {
            return std::tie(a.buffer, a.offset, a.size) < std::tie(b.buffer, b.offset, b.size);
        });
        ranges.erase(std::unique(ranges.begin(), ranges.end(), same), ranges.end());
    }
    // The inputs decide the outputs: a dispatch whose read-only V# the two binders resolved to
    // different memory is not translation material either (the v2 module would run on different
    // input bytes, so a difference would say nothing about the translation and a match would
    // hide a binder bug).
    bool reads_aligned = true;
    if (usable) {
        std::vector<Range> v2_reads, old_reads;
        const auto add_reads = [](const DrawBindingContext& bounds, std::vector<Range>& out) {
            for (const auto& bound : bounds.bound_buffers) {
                if (bound.is_written || bound.buffer == nullptr || bound.size == 0) {
                    continue;
                }
                out.push_back({bound.buffer, bound.offset, bound.size, 0});
            }
        };
        add_reads(ctx, v2_reads);
        add_reads(old_ctx, old_reads);
        reads_aligned = std::ranges::all_of(v2_reads, [&](const Range& range) {
            return std::ranges::any_of(old_reads,
                                       [&](const Range& other) { return same(range, other); });
        });
    }
    u64 bytes = 0;
    if (usable) {
        for (const Range& range : ranges) {
            bytes += range.size;
        }
        usable = !ranges.empty() && bytes <= cap;
    }
    if (!usable) {
        NoteSkip(reads_aligned ? "outputs not snapshotable" : "reads bound differently");
        forget_old_bindings();
        record_v2_only();
        return true;
    }

    // One host buffer: the pre-state, the old outputs and the v2 outputs side by side.
    const u64 total = bytes * 3;
    if (v2_compute_verify_host == nullptr || v2_compute_verify_host_size < total) {
        v2_compute_verify_host = std::make_unique<VideoCore::Buffer>(
            instance, 0, total, VideoCore::MemoryType::HostCached, "V2 compute verify");
        v2_compute_verify_host_size = total;
        if (!v2_compute_verify_host->Valid() || v2_compute_verify_host->mapped_data.empty()) {
            v2_compute_verify_host.reset();
            v2_compute_verify_host_size = 0;
            NoteSkip("no host staging buffer");
            forget_old_bindings();
            record_v2_only();
            return true;
        }
    }
    VideoCore::Buffer& host = *v2_compute_verify_host;

    u64 at = 0;
    for (Range& range : ranges) {
        range.host = at;
        at += range.size;
    }
    const u64 old_base = bytes;
    const u64 v2_base = bytes * 2;

    scheduler.EndRendering();
    // Earlier GPU writes must be visible to the snapshot and to the old dispatch.
    runtime.FlushBarriers();
    for (const Range& range : ranges) {
        const vk::BufferCopy copy{.srcOffset = range.offset, .dstOffset = range.host,
                                  .size = range.size};
        runtime.CopyBuffer(range.buffer, &host, std::span{&copy, 1});
    }
    runtime.FlushBarriers(); // the snapshot's transfers before the dispatch reads the inputs

    // The old pipeline on the prepared bindings and the game's own dispatch shape.
    RecordDrawBindings(*old, old_ctx);
    {
        const ComputePipeline* pipe = old;
        const u64 pgm = cs.pgm_hash;
        const u32 dim_x = cs_regs.dim_x, dim_y = cs_regs.dim_y, dim_z = cs_regs.dim_z;
        const VAddr program = cs.ProgramBase();
        const Breadcrumbs::Crumb crumb{
            .kind = Breadcrumbs::Kind::Dispatch,
            .hash = {pgm, 0},
            .program = {program, 0},
            .count = {dim_x, dim_y, dim_z},
        };
        scheduler.RecordCrumb(crumb, [pipe, dim_x, dim_y, dim_z](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
            cmdbuf.dispatch(dim_x, dim_y, dim_z);
        });
    }
    ResetBindings(true, old_ctx);

    // The old outputs, then the pre-state back.
    for (const Range& range : ranges) {
        const vk::BufferCopy copy{.srcOffset = range.offset,
                                  .dstOffset = old_base + range.host, .size = range.size};
        runtime.CopyBuffer(range.buffer, &host, std::span{&copy, 1});
    }
    for (const Range& range : ranges) {
        const vk::BufferCopy copy{.srcOffset = range.host, .dstOffset = range.offset,
                                  .size = range.size};
        runtime.CopyBuffer(&host, range.buffer, std::span{&copy, 1});
    }
    runtime.FlushBarriers(); // the restore's writes before the v2 dispatch reads them

    // The v2 run: its outputs are the ones the game keeps.
    RecordDrawBindings(*second, ctx);
    {
        const ComputePipeline* pipe = second;
        const u64 pgm = cs.pgm_hash;
        const u32 dim_x = cs_regs.dim_x, dim_y = cs_regs.dim_y, dim_z = cs_regs.dim_z;
        const VAddr program = cs.ProgramBase();
        const Breadcrumbs::Crumb crumb{
            .kind = Breadcrumbs::Kind::Dispatch,
            .hash = {pgm, 0},
            .program = {program, 0},
            .count = {dim_x, dim_y, dim_z},
        };
        scheduler.RecordCrumb(crumb, [pipe, dim_x, dim_y, dim_z](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipe->Handle());
            cmdbuf.dispatch(dim_x, dim_y, dim_z);
        });
    }
    ResetBindings(true, ctx);
    for (const Range& range : ranges) {
        const vk::BufferCopy copy{.srcOffset = range.offset,
                                  .dstOffset = v2_base + range.host, .size = range.size};
        runtime.CopyBuffer(range.buffer, &host, std::span{&copy, 1});
    }
    scheduler.Finish();

    host.Invalidate(0, total);
    const u8* pre = host.mapped_data.data();
    State& state = VerifyState();
    std::scoped_lock lock{state.mutex};
    ProgramStat& stat = state.stats[cs.pgm_hash];
    ++stat.dispatches;
    ++state.compared[cs.pgm_hash];
    u64 dispatch_differed = 0, dispatch_changed = 0, dispatch_bytes = 0;
    u64 dispatch_multi = 0, dispatch_multi_ranges = 0;
    u64 dispatch_max_u32 = 0;
    double dispatch_max_float = 0.0;
    for (const Range& range : ranges) {
        const u8* before = pre + range.host;
        const u8* a = pre + old_base + range.host;
        const u8* b = pre + v2_base + range.host;
        bool changed = false;
        u64 differing = 0;
        bool first_seen = false;
        for (u64 i = 0; i < range.size; i += 4) {
            u32 old_word, v2_word, pre_word;
            std::memcpy(&old_word, a + i, 4);
            std::memcpy(&v2_word, b + i, 4);
            std::memcpy(&pre_word, before + i, 4);
            if (old_word != pre_word) {
                changed = true;
            }
            if (old_word == v2_word) {
                continue;
            }
            if (!first_seen) {
                first_seen = true;
                if (stat.prints < 8) {
                    ++stat.prints;
                    const float fa = std::bit_cast<float>(old_word);
                    const float fb = std::bit_cast<float>(v2_word);
                    std::printf("V2 compute verify: cs %016llx buffer +%llu byte %llu: old %08x v2 "
                                "%08x (float %g / %g)\n",
                                static_cast<unsigned long long>(cs.pgm_hash),
                                static_cast<unsigned long long>(range.offset),
                                static_cast<unsigned long long>(i),
                                old_word, v2_word, double(fa), double(fb));
                }
            }
            differing += 4;
            const u64 delta = old_word > v2_word ? u64(old_word) - v2_word
                                                 : u64(v2_word) - old_word;
            dispatch_max_u32 = std::max(dispatch_max_u32, delta);
            const float fa = std::bit_cast<float>(old_word);
            const float fb = std::bit_cast<float>(v2_word);
            const double fd = std::fabs(double(fa) - double(fb));
            if (std::isfinite(fd)) {
                dispatch_max_float = std::max(dispatch_max_float, fd);
            }
        }
        // An append buffer hands out its slots with an atomic counter: the records land in the
        // order the waves' atomics win, which differs between the old and the v2 run (and between
        // two runs of either). At 16-byte granularity a whole record is whole chunks, so a
        // permutation keeps the chunk multiset intact while the bytes differ. Bounded: a large
        // range is not an append buffer, and sorting it would cost more than this check is worth.
        bool multi_compared = false;
        u64 multi_differed = 0, multi_chunks = 0;
        if (differing != 0 && range.size <= (256u << 10) && (range.size % 16) == 0 &&
            (range.offset % 16) == 0) {
            multi_compared = true;
            multi_chunks = range.size / 16;
            std::vector<std::array<u32, 4>> a_chunks(multi_chunks), b_chunks(multi_chunks);
            for (u64 i = 0; i < range.size; i += 16) {
                std::memcpy(a_chunks[i / 16].data(), a + i, 16);
                std::memcpy(b_chunks[i / 16].data(), b + i, 16);
            }
            std::sort(a_chunks.begin(), a_chunks.end());
            std::sort(b_chunks.begin(), b_chunks.end());
            for (u64 i = 0; i < multi_chunks; ++i) {
                multi_differed += a_chunks[i] != b_chunks[i] ? 1 : 0;
            }
        }
        dispatch_bytes += range.size;
        dispatch_differed += differing;
        dispatch_changed += changed ? 1 : 0;
        if (multi_compared) {
            ++dispatch_multi_ranges;
            dispatch_multi += multi_differed;
        }
        if (first_seen && stat.prints < 8) {
            char multi_note[80] = "16-byte multiset not compared";
            if (multi_compared) {
                std::snprintf(multi_note, sizeof(multi_note), "16-byte multiset %llu of %llu chunks differ",
                              static_cast<unsigned long long>(multi_differed),
                              static_cast<unsigned long long>(multi_chunks));
            }
            std::printf("V2 compute verify: cs %016llx buffer +%llu (%llu bytes): %llu bytes "
                        "differ, %s, old %s\n",
                        static_cast<unsigned long long>(cs.pgm_hash),
                        static_cast<unsigned long long>(range.offset),
                        static_cast<unsigned long long>(range.size),
                        static_cast<unsigned long long>(differing), multi_note,
                        changed ? "changed" : "did not change it");
        }
    }
    stat.changed += dispatch_changed != 0 ? 1 : 0;
    stat.differed += dispatch_differed != 0 ? 1 : 0;
    if (dispatch_multi_ranges != 0) {
        ++stat.multi_compared;
        stat.multi_differed += dispatch_multi != 0 ? 1 : 0;
    }
    stat.bytes += dispatch_bytes;
    stat.max_u32 = std::max(stat.max_u32, dispatch_max_u32);
    stat.max_float = std::max(stat.max_float, dispatch_max_float);
    if (stat.dispatches <= 3 || dispatch_differed != 0) {
        const char* multi_note = "";
        if (dispatch_multi_ranges != 0) {
            multi_note = dispatch_multi == 0 ? "16-byte multiset equal, "
                                             : "16-byte multiset differs, ";
        }
        std::printf("V2 compute verify: cs %016llx %ux%ux%u: %zu buffers, %llu bytes, %llu "
                    "differ, %smax |d| u32 %llu float %g\n",
                    static_cast<unsigned long long>(cs.pgm_hash), cs_regs.dim_x, cs_regs.dim_y,
                    cs_regs.dim_z, ranges.size(), static_cast<unsigned long long>(dispatch_bytes),
                    static_cast<unsigned long long>(dispatch_differed), multi_note,
                    static_cast<unsigned long long>(dispatch_max_u32), dispatch_max_float);
        std::fflush(stdout);
    }
    ++work_total;
    scheduler.KickRecording();
    return true;
}

} // namespace Vulkan
