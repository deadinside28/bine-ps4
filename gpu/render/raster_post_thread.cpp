// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_POST_THREAD — stage A hands the packing of a direct draw (PostDraw) to the post
// thread (render/post_draw_thread.h). A record carries what PostDraw reads of stage A's state at
// the draw: the register blocks changed since the previous draw, the extents of the targets, the
// stages' user data and the V#s the pipeline selection read. The post thread keeps its own
// register file and runs PostDrawOn on it, in order. Stage A waits for the queue to run dry
// before it does anything else on PostDraw's state (FlushPost), and keeps the post thread's
// register file current itself while the queue is empty (SyncPostRegs).

#include "render/raster_internal.h"
#include "render/post_draw_thread.h"
#include "gnm_lib/bbport_game_async.h"
#include "shader/draw_sharps.h"
#include "shim/bb_env.h"

#include <chrono>

extern "C" uint64_t runtime_tsc_frequency(void);

namespace Vulkan {

namespace {

struct PostRecord {
    const GraphicsPipeline* pipeline;
    const PreparedDraw* used_prepared;
    u64 ready_inv_epoch;
    u64 ready_req_seq;
    u32 index_offset;
    u8 is_indexed;
    u8 full_regs; ///< the whole register file follows (CLEAR_STATE), not the blocks
    u16 num_blocks;
    u32 num_stages;
    u32 num_sharp_stages; ///< DrawSharps buffer entries
    u32 attribute_count;  ///< vertex attribute V#s (valid when attributes_info is set)
    u64 guest_draw_addr;  ///< BB_GNM_READY_CAPTURE_PASS: the draw packet's guest address
    u64 submit_stamp;     ///< and its submission
    /// BB_V2_READY_INDEX_ON_WORKERS: stage A's copy of the worker's index block, carried to the
    /// post thread so the packed packet names it too.
    Vulkan::V2Ready::IndexBlock ready_index{};
    const Shader::Info* attributes_info;
    Gcn::RegDirty dirty;
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> cb_extent;
    Gcn::CbDbExtent db_extent;
};

struct PostStage {
    const Shader::Info* info;
    VAddr pgm_base;
    u32 ud_size;
    u32 flat_size;
};

struct PostSharps {
    const Shader::Info* info;
    u32 stage;
    u32 count;
};

constexpr u32 Align8(u32 bytes) {
    return (bytes + 7) & ~7u;
}

bool PostThreadEnv() {
    static const bool on = bb_env_on("BB_POST_THREAD") != 0;
    return on;
}

} // namespace

bool Rasterizer::PostThreadTakes() const {
    static const bool pipe_verify = bb_env("BB_PIPE_VERIFY") != nullptr;
    // The game-async slots belong to the draw stage A holds; a constant engine dump may replace
    // tables between stage A and the post thread (the records would snapshot them late).
    return post_thread && pipe_synced && !pipe_verify &&
           BbGameAsync::GetMode() == BbGameAsync::Mode::Off &&
           !const_ram_used_.load(std::memory_order_relaxed);
}

void Rasterizer::FlushPost() {
    // Only the command thread queues records, so only it waits for them: stage B runs tasks
    // through the same entry points (SignalAfterGpu) while the post thread may wait for it.
    if (post_thread && !PostDrawThread::OnPostThread() &&
        std::this_thread::get_id() == liverpool->GetGpuCommandProcessorThread()) {
        post_thread->Flush();
    }
}

void Rasterizer::SyncPostRegs(const Gcn::RegDirty& dirty) {
    if (!post_regs_valid) {
        return; // copied whole at the next record
    }
    if (dirty.reset) {
        *post_regs = liverpool->regs;
        return;
    }
    dirty.ForEachBlock([&](size_t block) {
        std::memcpy(post_regs->reg_array.data() + block * Gcn::RegDirty::BlockWords,
                    liverpool->regs.reg_array.data() + block * Gcn::RegDirty::BlockWords,
                    Gcn::RegDirty::BlockWords * sizeof(u32));
    });
}

void Rasterizer::EnqueuePostDraw(const GraphicsPipeline* pipeline,
                                 const PreparedDraw* used_prepared, bool is_indexed,
                                 u32 index_offset, u64 ready_inv_epoch, u64 ready_req_seq,
                                 u64 guest_draw_addr, u64 submit_stamp,
                                 const Vulkan::V2Ready::IndexBlock* ready_index) {
    BB_SECTION(APostDraw);
    auto& dirty = liverpool->pipe_dirty;
    const auto& regs = liverpool->regs;
    bool full_regs = dirty.reset;
    if (!post_regs_valid) {
        // The first record (or the first after the register file was dropped) carries it whole.
        FlushPost();
        if (!post_regs) {
            post_regs = std::make_unique<Gcn::Regs>();
        }
        post_regs_valid = true;
        full_regs = true;
    }
    std::array<u16, Gcn::RegDirty::NumBlocks> blocks;
    u32 num_blocks = 0;
    if (!full_regs) {
        dirty.ForEachBlock([&](size_t block) { blocks[num_blocks++] = static_cast<u16>(block); });
    }
    const auto stages = pipeline->GetStages();
    const Shader::DrawSharps* sharps =
        Shader::DrawSharpsEnabled() ? &Shader::CurrentDrawSharps() : nullptr;

    u32 size = sizeof(PostRecord) + Align8(num_blocks * sizeof(u16)) +
               (full_regs ? u32(sizeof(Gcn::Regs))
                          : num_blocks * Gcn::RegDirty::BlockWords * u32(sizeof(u32)));
    u32 num_stages = 0;
    for (const auto* stage : stages) {
        if (stage) {
            ++num_stages;
            size += sizeof(PostStage) +
                    Align8(u32(stage->UserData().size() + stage->FlatUserData().size()) *
                           sizeof(u32));
        }
    }
    ASSERT(num_stages <= Shader::Info::MaxUdSnapshots);
    u32 num_sharp_stages = 0;
    if (sharps) {
        for (const auto& entry : sharps->stages) {
            if (entry.valid) {
                ++num_sharp_stages;
                size += sizeof(PostSharps) + entry.count * sizeof(Gcn::Buffer);
            }
        }
        if (sharps->vertex_attributes.valid) {
            size += sharps->vertex_attributes.count * sizeof(Gcn::Buffer);
        }
    }

    u8* const start = post_thread->Begin(size);
    u8* out = start;
    auto& record = *reinterpret_cast<PostRecord*>(out);
    record.pipeline = pipeline;
    record.used_prepared = used_prepared;
    record.ready_inv_epoch = ready_inv_epoch;
    record.ready_req_seq = ready_req_seq;
    record.index_offset = index_offset;
    record.is_indexed = is_indexed ? 1 : 0;
    record.full_regs = full_regs ? 1 : 0;
    record.num_blocks = static_cast<u16>(num_blocks);
    record.num_stages = num_stages;
    record.num_sharp_stages = num_sharp_stages;
    const bool attributes = sharps && sharps->vertex_attributes.valid;
    record.attributes_info = attributes ? sharps->vertex_attributes.info : nullptr;
    record.attribute_count = attributes ? sharps->vertex_attributes.count : 0;
    record.guest_draw_addr = guest_draw_addr;
    record.submit_stamp = submit_stamp;
    record.ready_index =
        ready_index != nullptr ? *ready_index : Vulkan::V2Ready::IndexBlock{};
    record.dirty = dirty;
    record.cb_extent = liverpool->last_cb_extent;
    record.db_extent = liverpool->last_db_extent;
    out += sizeof(PostRecord);
    std::memcpy(out, blocks.data(), num_blocks * sizeof(u16));
    out += Align8(num_blocks * sizeof(u16));
    if (full_regs) {
        std::memcpy(out, &regs, sizeof(Gcn::Regs));
        out += sizeof(Gcn::Regs);
    } else {
        for (u32 i = 0; i < num_blocks; ++i) {
            std::memcpy(out, regs.reg_array.data() + blocks[i] * Gcn::RegDirty::BlockWords,
                        Gcn::RegDirty::BlockWords * sizeof(u32));
            out += Gcn::RegDirty::BlockWords * sizeof(u32);
        }
    }
    for (const auto* stage : stages) {
        if (!stage) {
            continue;
        }
        const auto user_data = stage->UserData();
        const auto flat = stage->FlatUserData();
        *reinterpret_cast<PostStage*>(out) = {stage, stage->ProgramBase(), u32(user_data.size()),
                                              u32(flat.size())};
        out += sizeof(PostStage);
        std::memcpy(out, user_data.data(), user_data.size_bytes());
        std::memcpy(out + user_data.size_bytes(), flat.data(), flat.size_bytes());
        out += Align8(u32(user_data.size() + flat.size()) * sizeof(u32));
    }
    if (sharps) {
        for (u32 i = 0; i < sharps->stages.size(); ++i) {
            const auto& entry = sharps->stages[i];
            if (!entry.valid) {
                continue;
            }
            *reinterpret_cast<PostSharps*>(out) = {entry.info, i, entry.count};
            out += sizeof(PostSharps);
            std::memcpy(out, entry.sharps.data(), entry.count * sizeof(Gcn::Buffer));
            out += entry.count * sizeof(Gcn::Buffer);
        }
        if (attributes) {
            std::memcpy(out, sharps->vertex_attributes.sharps.data(),
                        record.attribute_count * sizeof(Gcn::Buffer));
            out += record.attribute_count * sizeof(Gcn::Buffer);
        }
    }
    ASSERT(u32(out - start) <= size);
    post_thread->Commit();
    // BB_FRAME_STATS: the queue's statistics every 5 s (records, stage A's waits for it).
    static const bool stats = bb_env("BB_FRAME_STATS") != nullptr;
    if (stats) {
        static u64 records = 0;
        static u64 last_flushes = 0, last_waits = 0;
        static auto last = std::chrono::steady_clock::now();
        ++records;
        const auto now = std::chrono::steady_clock::now();
        if (now - last >= std::chrono::seconds(5)) {
            const double seconds = std::chrono::duration<double>(now - last).count();
            const u64 flushes = post_thread->flushes.load(std::memory_order_relaxed);
            const u64 waits = post_thread->flush_waits.load(std::memory_order_relaxed);
            std::printf("Post thread: %.0f draws/s queued, %.0f waits/s by stage A, %.1f%% of its "
                        "time\n",
                        double(records) / seconds, double(flushes - last_flushes) / seconds,
                        100.0 * double(waits - last_waits) /
                            (seconds * double(std::max<u64>(runtime_tsc_frequency(), 1))));
            records = 0;
            last_flushes = flushes;
            last_waits = waits;
            last = now;
        }
    }
    // What PostDraw does to stage A's own state at the end of a draw.
    pipeline_cache.NoteRegsSent(dirty);
    dirty.Clear();
}

void Rasterizer::RunPostRecord(void* context, const u8* data, u32) {
    auto& self = *static_cast<Rasterizer*>(context);
    const auto& record = *reinterpret_cast<const PostRecord*>(data);
    const u8* in = data + sizeof(PostRecord);
    const auto* blocks = reinterpret_cast<const u16*>(in);
    in += Align8(record.num_blocks * sizeof(u16));
    Gcn::Regs& regs = *self.post_regs;
    if (record.full_regs) {
        std::memcpy(&regs, in, sizeof(Gcn::Regs));
        in += sizeof(Gcn::Regs);
    } else {
        for (u32 i = 0; i < record.num_blocks; ++i) {
            std::memcpy(regs.reg_array.data() + blocks[i] * Gcn::RegDirty::BlockWords, in,
                        Gcn::RegDirty::BlockWords * sizeof(u32));
            in += Gcn::RegDirty::BlockWords * sizeof(u32);
        }
    }
    for (u32 i = 0; i < record.num_stages; ++i) {
        const auto& stage = *reinterpret_cast<const PostStage*>(in);
        in += sizeof(PostStage);
        const auto* words = reinterpret_cast<const u32*>(in);
        Shader::Info::ud_snapshots[i] = {stage.info, words, stage.ud_size, words + stage.ud_size,
                                         stage.flat_size, stage.pgm_base};
        in += Align8((stage.ud_size + stage.flat_size) * sizeof(u32));
    }
    Shader::Info::num_ud_snapshots = record.num_stages;
    ++Shader::Info::ud_snapshot_epoch;
    if (Shader::DrawSharpsEnabled()) {
        auto& sharps = Shader::CurrentDrawSharps();
        sharps.Reset();
        for (u32 i = 0; i < record.num_sharp_stages; ++i) {
            const auto& entry = *reinterpret_cast<const PostSharps*>(in);
            in += sizeof(PostSharps);
            auto& stage = sharps.stages[entry.stage];
            stage.info = entry.info;
            stage.count = entry.count;
            stage.valid = true;
            std::memcpy(stage.sharps.data(), in, entry.count * sizeof(Gcn::Buffer));
            in += entry.count * sizeof(Gcn::Buffer);
        }
        if (record.attributes_info != nullptr) {
            auto& attributes = sharps.vertex_attributes;
            attributes.info = record.attributes_info;
            attributes.count = record.attribute_count;
            attributes.valid = true;
            std::memcpy(attributes.sharps.data(), in,
                        record.attribute_count * sizeof(Gcn::Buffer));
        }
    }
    stage_regs = &regs;
    post_cb_extent = &record.cb_extent;
    post_db_extent = &record.db_extent;
    Gcn::RegDirty dirty = record.dirty;
    self.PostDrawOn(regs, dirty, record.cb_extent, record.db_extent, record.pipeline,
                    record.used_prepared, record.is_indexed != 0, record.index_offset, nullptr,
                    nullptr, record.ready_inv_epoch, record.ready_req_seq, record.guest_draw_addr,
                    record.submit_stamp, &record.ready_index);
    post_cb_extent = nullptr;
    post_db_extent = nullptr;
    stage_regs = nullptr;
    Shader::Info::num_ud_snapshots = 0;
    ++Shader::Info::ud_snapshot_epoch;
}

void Rasterizer::StartPostThread() {
    if (!PostThreadEnv() || !draw_pipe) {
        return;
    }
    post_regs = std::make_unique<Gcn::Regs>();
    post_thread = std::make_unique<PostDrawThread>(&RunPostRecord, this);
    std::printf("GPU: draws packed on their own thread (BB_POST_THREAD)\n");
}

} // namespace Vulkan
