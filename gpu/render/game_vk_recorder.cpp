// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_recorder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "cp/command_processor.h"
#include "cp/cp_pm4.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/bindless.h"
#include "render/game_vk_directory.h"
#include "render/pipeline.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "render/v2_ready_gpu_prep.h"
#include "shader/abi_v2/bindless.h"
#include "shader/abi_v2/ready.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace Vulkan::GameVkDirect {
namespace {

constexpr u32 kChunkSlots = 32;
constexpr u32 kSpanStripes = 64;
constexpr u32 kSpansPerStripe = 64;

/// Register word ranges a RENDER_PASS_CONTINUE secondary may not change: the targets, the
/// target masks, the depth view/clear controls, the shader stages a pipeline was built from.
/// Word numbers are the ones the register file uses (gpu/gcn/regs.cpp).
struct WordRange {
    u32 first;
    u32 last; ///< exclusive
};
constexpr std::array<WordRange, 7> kPassRanges{{
    {0xA000, 0xA006}, ///< DB_RENDER_CONTROL, DB_DEPTH_VIEW, DB_RENDER_OVERRIDE,
                      ///< DB_HTILE_DATA_BASE
    {0xA010, 0xA019}, ///< DB_* info, addresses, size, slice
    {0xA08E, 0xA090}, ///< CB_TARGET_MASK, CB_SHADER_MASK
    {0xA200, 0xA204}, ///< DB_DEPTH_CONTROL, CB_COLOR_CONTROL, DB_SHADER_CONTROL
    {0xA2D5, 0xA2D8}, ///< VGT_SHADER_STAGES_EN, VGT_LS_HS_CONFIG, VGT_GS_VERT_ITEMSIZE
    {0xA318, 0xA390}, ///< CB_COLOR0_BASE..CB_COLOR7_*: targets and their views
    {0xC242, 0xC243}, ///< VGT_PRIMITIVE_TYPE (the pipeline's topology)
}};

bool InPassRange(u32 word) noexcept {
    for (const WordRange& range : kPassRanges) {
        if (word >= range.first && word < range.last) {
            return true;
        }
    }
    return false;
}

struct ReturnedCmd {
    vk::CommandBuffer cmd{};
    u64 retire_tick = 0;
};

struct SpanBucket {
    std::mutex mutex;
    std::vector<RecordedSpan> spans;
};

struct Counters {
    std::atomic<u64> observed_draws{0};
    std::atomic<u64> recorded_draws{0};
    std::atomic<u64> spans_published{0};
    std::atomic<u64> spans_taken{0};
    std::atomic<u64> spans_executed{0};
    std::atomic<u64> spans_rejected_env{0};
    std::atomic<u64> spans_rejected_pipeline{0};
    std::atomic<u64> spans_rejected_index{0};
    std::atomic<u64> spans_rejected_limit{0};
    std::atomic<u64> spans_rejected_state{0};
    std::atomic<u64> spans_rejected_execute{0};
    std::atomic<u64> spans_evicted{0};
    std::atomic<u64> verify_checked{0};
    std::atomic<u64> verify_mismatch{0};

    void Reset() {
        observed_draws.store(0, std::memory_order_relaxed);
        recorded_draws.store(0, std::memory_order_relaxed);
        spans_published.store(0, std::memory_order_relaxed);
        spans_taken.store(0, std::memory_order_relaxed);
        spans_executed.store(0, std::memory_order_relaxed);
        spans_rejected_env.store(0, std::memory_order_relaxed);
        spans_rejected_pipeline.store(0, std::memory_order_relaxed);
        spans_rejected_index.store(0, std::memory_order_relaxed);
        spans_rejected_limit.store(0, std::memory_order_relaxed);
        spans_rejected_state.store(0, std::memory_order_relaxed);
        spans_rejected_execute.store(0, std::memory_order_relaxed);
        spans_evicted.store(0, std::memory_order_relaxed);
        verify_checked.store(0, std::memory_order_relaxed);
        verify_mismatch.store(0, std::memory_order_relaxed);
    }
};

Counters g_count;
std::atomic<bool> g_initialized{false};
/// Set before WaitIdle in RecorderShutdown: no thread may create or touch a context afterwards.
std::atomic<bool> g_recorder_shutting_down{false};
std::mutex g_registry_mutex;
const Instance* g_instance = nullptr;
Scheduler* g_scheduler = nullptr;
BbLayer::GpuMemory* g_gpu_memory = nullptr;
DynamicDeviceCaps g_caps{};
std::unique_ptr<std::array<SpanBucket, kSpanStripes>> g_spans;
/// Bumped on every initialize/shutdown: a context cached in another thread's `t_ctx` from an
/// older session is never dereferenced after that session's contexts were destroyed.
std::atomic<u64> g_session{0};
thread_local GameThreadCtx* t_ctx = nullptr;
thread_local u64 t_ctx_session = 0;

} // namespace

struct GameThreadCtx {
    std::atomic<bool> live{true};
    vk::UniqueCommandPool pool{};
    std::vector<vk::CommandBuffer> owned{};

    /// Both lists live behind `return_mutex`: the GPU thread (and, on bucket eviction, another
    /// game thread) only pushes into `returned`; the owner drains it once per span close and
    /// moves an entry into `free_cmds` only after the scheduler says its tick is free.
    std::mutex return_mutex;
    std::vector<ReturnedCmd> returned{};
    std::vector<vk::CommandBuffer> free_cmds{};

    Gcn::Regs shadow{};
    std::array<u64, (Gcn::Regs::NumRegs + 63) / 64> known{};

    u64 dcb = 0;
    u64 walk_begin = 0;
    u64 walk_cursor = 0;
    u64 walk_end = 0;
    bool walk_lost = false;

    struct Build {
        bool open = false;
        RecordedSpan span{};
        u32 chunk_first = 0;
        u32 chunk_used = 0;
        bool chunk_has = false;
        vk::CommandBuffer cmdbuf{};
        vk::CommandBufferInheritanceInfo inheritance{};
        vk::CommandBufferInheritanceRenderingInfo rendering{};
        vk::Pipeline last_pipeline{};
        u64 last_dynamic_hash = 0;
        bool any_draw = false;
        /// Every register word the span's packets wrote, in walk order (deduplicated at publish).
        std::vector<u32> delta_words{};
    } build{};
    /// Scratch: the words of one walked packet, before it is known whether the packet is in
    /// the open span (a rejected draw closes it).
    std::vector<u32> packet_words{};

    void MarkKnown(u32 word, u32 count, std::vector<u32>* written = nullptr) noexcept {
        if (count == 0 || word >= Gcn::Regs::NumRegs) {
            return;
        }
        const u32 last = std::min(word + count, Gcn::Regs::NumRegs) - 1;
        for (u32 bit = word; bit <= last; ++bit) {
            known[bit / 64] |= u64{1} << (bit % 64);
            if (written != nullptr) {
                written->push_back(bit);
            }
        }
    }
    void MarkAllKnown() noexcept {
        known.fill(~0ull);
    }
    [[nodiscard]] bool Has(u32 word) const noexcept {
        return word < Gcn::Regs::NumRegs && (known[word / 64] & (u64{1} << (word % 64))) != 0;
    }
    [[nodiscard]] bool RangeKnown(u32 first, u32 count) const noexcept {
        for (u32 word = first; word < first + count; ++word) {
            if (!Has(word)) {
                return false;
            }
        }
        return true;
    }
};

namespace {

std::vector<std::unique_ptr<GameThreadCtx>> g_registry;

SpanBucket& BucketOf(u64 start_addr) noexcept {
    return (*g_spans)[u32(start_addr >> 2) & (kSpanStripes - 1)];
}

/// GPU thread (or a game thread evicting an old span): gives a secondary back to its owner.
/// Never touches the owner's pool; an entry whose tick is still in flight stays in `returned`.
void PushReturned(GameThreadCtx& ctx, ReturnedCmd entry) noexcept {
    std::scoped_lock lock{ctx.return_mutex};
    ctx.returned.push_back(entry);
}

/// Owning game thread: recycles the secondaries the GPU is done with into the free list.
void DrainReturned(GameThreadCtx& ctx) noexcept {
    std::scoped_lock lock{ctx.return_mutex};
    for (auto it = ctx.returned.begin(); it != ctx.returned.end();) {
        // A non-zero tick is a submission: the buffer may be re-recorded only after it finished.
        if (it->retire_tick != 0 &&
            (g_scheduler == nullptr || !g_scheduler->IsFree(it->retire_tick))) {
            ++it;
            continue;
        }
        ctx.free_cmds.push_back(it->cmd);
        it = ctx.returned.erase(it);
    }
}

vk::CommandBuffer AcquireSecondary(GameThreadCtx& ctx) noexcept {
    DrainReturned(ctx);
    if (!ctx.free_cmds.empty()) {
        const vk::CommandBuffer cmd = ctx.free_cmds.back();
        ctx.free_cmds.pop_back();
        return cmd;
    }
    if (g_instance == nullptr || !ctx.pool) {
        return {};
    }
    constexpr u32 kBatch = 4;
    const vk::CommandBufferAllocateInfo info{
        .commandPool = ctx.pool.get(),
        .level = vk::CommandBufferLevel::eSecondary,
        .commandBufferCount = kBatch,
    };
    vk::Device device = g_instance->GetDevice();
    vk::ResultValue<std::vector<vk::CommandBuffer>> allocated =
        device.allocateCommandBuffers(info);
    if (allocated.result != vk::Result::eSuccess) {
        return {};
    }
    for (std::size_t i = 0; i < allocated.value.size(); ++i) {
        ctx.owned.push_back(allocated.value[i]);
        if (i + 1 < allocated.value.size()) {
            ctx.free_cmds.push_back(allocated.value[i]);
        }
    }
    return allocated.value.empty() ? vk::CommandBuffer{} : allocated.value.front();
}

void ResetBuild(GameThreadCtx& ctx) noexcept {
    if (ctx.build.chunk_has && ctx.build.chunk_used < kChunkSlots) {
        DiscardChunk(ctx.build.chunk_first + ctx.build.chunk_used,
                     kChunkSlots - ctx.build.chunk_used);
    }
    ctx.build = {};
}

/// Closes the open span: flushes the inputs, ends the secondary and publishes it.
void PublishBuild(GameThreadCtx& ctx) noexcept {
    GameThreadCtx::Build& build = ctx.build;
    if (!build.open) {
        return;
    }
    RecordedSpan& span = build.span;
    const bool publish = span.draws != 0 && build.cmdbuf;
    if (publish) {
        const vk::Result result = build.cmdbuf.end();
        if (result != vk::Result::eSuccess) {
            (void)build.cmdbuf.reset();
            PushReturned(ctx, {build.cmdbuf, 0});
            ResetBuild(ctx);
            g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const u32 count = build.chunk_used;
        FlushInputs(build.chunk_first, count);
        // The register state after the span, for a command processor that skips its packets.
        std::vector<u32>& words = build.delta_words;
        std::sort(words.begin(), words.end());
        words.erase(std::unique(words.begin(), words.end()), words.end());
        span.final_regs_delta.clear();
        span.final_regs_delta.reserve(words.size());
        for (const u32 word : words) {
            span.final_regs_delta.emplace_back(word, ctx.shadow.reg_array[word]);
        }
        span.has_index_base = true;
        span.final_index_base = ctx.shadow.index_base_address.Address<u64>();
        span.has_index_type = true;
        span.final_index_type = u32(ctx.shadow.index_buffer_type.index_type);
        span.has_num_instances = true;
        span.final_num_instances = ctx.shadow.num_instances.NumInstances();
        span.secondary_cmdbuf = build.cmdbuf;
        span.owner = &ctx;
        span.slot_chunks.clear();
        span.slot_chunks.push_back(SlotChunk{build.chunk_first, count});
        if (count < kChunkSlots) {
            DiscardChunk(build.chunk_first + count, kChunkSlots - count);
        }
        build.chunk_has = false; // the unused tail was just released

        SpanBucket& bucket = BucketOf(span.start_addr);
        std::scoped_lock lock{bucket.mutex};
        if (bucket.spans.size() >= kSpansPerStripe) {
            RecordedSpan& old = bucket.spans.front();
            RecycleSecondary(old.owner, old.secondary_cmdbuf, 0);
            for (const SlotChunk& chunk : old.slot_chunks) {
                DiscardChunk(chunk.first_slot, chunk.count);
            }
            bucket.spans.erase(bucket.spans.begin());
            g_count.spans_evicted.fetch_add(1, std::memory_order_relaxed);
        }
        bucket.spans.push_back(std::move(span));
        g_count.spans_published.fetch_add(1, std::memory_order_relaxed);
    } else {
        // Nothing drawable: give the whole reservation back.
        if (build.chunk_has) {
            DiscardChunk(build.chunk_first, kChunkSlots);
            build.chunk_has = false;
        }
        if (build.cmdbuf) {
            (void)build.cmdbuf.reset();
            PushReturned(ctx, {build.cmdbuf, 0});
        }
    }
    ctx.build = {};
}

void CloseSpan(GameThreadCtx& ctx) noexcept {
    PublishBuild(ctx);
}

/// Applies one register-writing packet to the shadow and marks the words known. `written`, when
/// given, also receives every word the packet wrote, in packet order.
void ApplyToShadow(GameThreadCtx& ctx, const u32* packet, u32 body_words, BbCp::Op op,
                   std::vector<u32>* written = nullptr) noexcept {
    u64 checksum = 0;
    BbCp::CommandProcessor::ApplyGraphicsRegisterPacket(ctx.shadow, packet, checksum, nullptr,
                                                        nullptr, false, 0);
    const u32* body = packet + 1;
    switch (op) {
    case BbCp::Op::ClearState:
        ctx.MarkAllKnown();
        break;
    case BbCp::Op::SetConfigReg:
        ctx.MarkKnown(BbCp::Bank::Config + (body[0] & 0xFFFF), body_words - 1, written);
        break;
    case BbCp::Op::SetContextReg:
        ctx.MarkKnown(BbCp::Bank::Context + (body[0] & 0xFFFF), body_words - 1, written);
        break;
    case BbCp::Op::SetShReg:
        if ((body[0] & 0xFFFF) < 0x400) {
            ctx.MarkKnown(BbCp::Bank::Sh + (body[0] & 0xFFFF), body_words - 1, written);
        }
        break;
    case BbCp::Op::SetUconfigReg:
        ctx.MarkKnown(BbCp::Bank::Uconfig + (body[0] & 0xFFFF), body_words - 1, written);
        break;
    case BbCp::Op::IndexType:
        ctx.MarkKnown(BbCp::Reg::VgtDmaIndexType, 1, written);
        break;
    case BbCp::Op::NumInstances:
        ctx.MarkKnown(BbCp::Reg::VgtNumInstances, 1, written);
        break;
    case BbCp::Op::IndexBase:
        ctx.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 2, written);
        break;
    case BbCp::Op::IndexBufferSize:
        ctx.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        break;
    case BbCp::Op::DrawIndex2:
        ctx.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1, written);
        ctx.MarkKnown(BbCp::Reg::VgtDmaBase, 1, written);
        ctx.MarkKnown(BbCp::Reg::VgtDmaBaseHi, 1, written);
        ctx.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        ctx.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, written);
        break;
    case BbCp::Op::DrawIndexOffset2:
        ctx.MarkKnown(BbCp::Reg::VgtDmaMaxSize, 1, written);
        ctx.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        ctx.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, written);
        break;
    case BbCp::Op::DrawIndexAuto:
        ctx.MarkKnown(BbCp::Reg::VgtNumIndices, 1, written);
        ctx.MarkKnown(BbCp::Reg::VgtDrawInitiator, 1, written);
        break;
    default:
        break;
    }
}

/// Whether the packet changes state a continuing secondary may not carry. Draw packets and
/// plain register writes outside the pass ranges are the ones a span can contain.
bool BreaksSpan(BbCp::Op op, const u32* body, u32 body_words) noexcept {
    switch (op) {
    case BbCp::Op::Nop:
        return false;
    case BbCp::Op::DrawIndex2:
    case BbCp::Op::DrawIndexOffset2:
    case BbCp::Op::DrawIndexAuto:
        return false;
    case BbCp::Op::IndexType:
    case BbCp::Op::NumInstances:
    case BbCp::Op::IndexBufferSize:
        return false;
    case BbCp::Op::IndexBase:
        return false;
    case BbCp::Op::SetConfigReg:
    case BbCp::Op::SetContextReg:
    case BbCp::Op::SetShReg:
    case BbCp::Op::SetUconfigReg: {
        const u32 bank = op == BbCp::Op::SetConfigReg   ? BbCp::Bank::Config
                         : op == BbCp::Op::SetContextReg ? BbCp::Bank::Context
                         : op == BbCp::Op::SetShReg     ? BbCp::Bank::Sh
                                                        : BbCp::Bank::Uconfig;
        const u32 index = bank + (body[0] & 0xFFFF);
        const u32 count = body_words - 1;
        for (u32 word = index; word < index + count; ++word) {
            if (InPassRange(word)) {
                return true;
            }
        }
        return false;
    }
    default:
        return true;
    }
}

bool PassStateKnown(const GameThreadCtx& ctx) noexcept {
    return ctx.RangeKnown(0xA010, 9) && // DB_* info/addresses
           ctx.RangeKnown(0xA08E, 2) && // target masks
           ctx.RangeKnown(0xA202, 1) && // CB_COLOR_CONTROL
           ctx.RangeKnown(0xA318, 0x78) && // eight colour targets
           ctx.RangeKnown(0xA2D5, 1);      // VGT_SHADER_STAGES_EN
}

bool TargetFormatsKnown(const GameThreadCtx& ctx) noexcept {
    return PassStateKnown(ctx);
}

bool IsIndexedDraw(BbCp::Op op) noexcept {
    return op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexOffset2;
}

/// The viewport transform of the first viewport, as the pass push block carries it (raster_bind's
/// MakeUserData and ScaleToTarget).
void FillPassTransform(const Gcn::Regs& regs, const float target_scale[2],
                       Shader::AbiV2::ReadyCompactPassPush& push) noexcept {
    const auto& ctl = regs.viewport_control;
    const auto& vp = regs.viewports[0];
    push.xoffset = (ctl.xoffset_enable ? vp.xoffset : 0.f) * target_scale[0];
    push.xscale = (ctl.xscale_enable ? vp.xscale : 1.f) * target_scale[0];
    push.yoffset = (ctl.yoffset_enable ? vp.yoffset : 0.f) * target_scale[1];
    push.yscale = (ctl.yscale_enable ? vp.yscale : 1.f) * target_scale[1];
}

bool BeginSpan(GameThreadCtx& ctx, const PublishedPipeline& pub,
               const PipelineRenderingFormats& formats, const PassEnv& env,
               u64 start_addr) noexcept {
    RecordedSpan& span = ctx.build.span;
    span = {};
    span.start_addr = start_addr;
    span.formats = formats;
    span.formats_hash = HashRenderingFormats(formats);
    span.expected_inherited_hash = HashInheritedPassState(ctx.shadow);
    span.expected_dynamic_base_hash = HashDynamicBaseState(ctx.shadow);
    span.table_epoch = env.table_epoch;
    span.table_masks = env.table_masks;
    span.invalidation_epoch = env.invalidation_epoch;
    span.set1 = env.bindless_set;
    span.set2 = env.ready_set;
    span.gpu_mem_valid_version = g_gpu_memory != nullptr ? g_gpu_memory->ValidVersion() : 0;
    span.gpu_write_seq = g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0;
    span.published = &pub;
    span.prim_topology = u32(ctx.shadow.primitive_type);
    Shader::AbiV2::ReadyCompactPassPush& pass = span.recorded_cpass;
    pass = {};
    FillPassTransform(ctx.shadow, env.target_scale, pass);
    pass.motion_param = env.ui_motion_param;
    pass.scene_size = env.scene_size;
    pass.zero_bda_lo = u32(env.zero_bda);
    pass.zero_bda_hi = u32(env.zero_bda >> 32);
    pass.table_epoch = env.table_epoch;
    pass.table_masks = env.table_masks;
    const u64 rows = RowsBaseBda();
    pass.rows_base_bda_lo = u32(rows);
    pass.rows_base_bda_hi = u32(rows >> 32);
    ctx.build.open = true;
    ctx.build.any_draw = false;
    ctx.build.last_pipeline = nullptr;
    ctx.build.last_dynamic_hash = 0;
    ctx.build.delta_words.clear();
    return true;
}

bool ReserveSlot(GameThreadCtx& ctx, u32& out_slot) noexcept {
    if (!ctx.build.chunk_has || ctx.build.chunk_used >= kChunkSlots) {
        u32 first = 0;
        if (!ReserveChunk(kChunkSlots, first)) {
            g_count.spans_rejected_limit.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (ctx.build.chunk_has && ctx.build.chunk_used < kChunkSlots) {
            DiscardChunk(ctx.build.chunk_first + ctx.build.chunk_used,
                         kChunkSlots - ctx.build.chunk_used);
            ctx.build.chunk_has = false;
        }
        ctx.build.chunk_first = first;
        ctx.build.chunk_used = 0;
        ctx.build.chunk_has = true;
    }
    out_slot = ctx.build.chunk_first + ctx.build.chunk_used;
    return true;
}

bool BeginSecondary(GameThreadCtx& ctx) noexcept {
    if (ctx.build.cmdbuf) {
        return true;
    }
    const vk::CommandBuffer cmd = AcquireSecondary(ctx);
    if (!cmd) {
        return false;
    }
    RecordedSpan& span = ctx.build.span;
    ctx.build.rendering = span.formats.InheritanceRenderingInfo(vk::RenderingFlags{});
    ctx.build.inheritance = vk::CommandBufferInheritanceInfo{};
    ctx.build.inheritance.renderPass = nullptr;
    ctx.build.inheritance.pNext = &ctx.build.rendering;
    const vk::CommandBufferBeginInfo info{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit |
                 vk::CommandBufferUsageFlagBits::eRenderPassContinue,
        .pInheritanceInfo = &ctx.build.inheritance,
    };
    if (cmd.begin(info) != vk::Result::eSuccess) {
        PushReturned(ctx, {cmd, 0});
        return false;
    }
    PassEnv env{};
    if (!ReadPassEnv(env)) {
        (void)cmd.reset();
        PushReturned(ctx, {cmd, 0});
        return false;
    }
    const vk::PipelineLayout layout = env.ready_layout;
    if (!layout) {
        (void)cmd.reset();
        PushReturned(ctx, {cmd, 0});
        return false;
    }
    if (env.bindless_set) {
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout,
                               Shader::AbiV2::BindlessSet, env.bindless_set, {});
    }
    if (env.ready_set) {
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, Shader::AbiV2::ReadySet,
                               env.ready_set, {});
    }
    cmd.pushConstants(layout, AllGraphicsStageBits, 0, sizeof(span.recorded_cpass),
                      &span.recorded_cpass);
    ctx.build.cmdbuf = cmd;
    return true;
}

/// Index source of one draw, resolved read-only from the guest's memory.
struct IndexSource {
    vk::Buffer buffer{};
    u64 offset = 0;
    vk::IndexType type = vk::IndexType::eUint16;
    u32 count = 0;
    u32 first_index = 0;
};

bool ResolveIndex(const GameThreadCtx& ctx, BbCp::Op op, u32 index_offset,
                  IndexSource& out) noexcept {
    if (g_gpu_memory == nullptr) {
        return false;
    }
    const bool index16 = ctx.shadow.index_buffer_type.index_type == Gcn::IndexType::Index16;
    const u32 size = index16 ? 2u : 4u;
    const u64 base = ctx.shadow.index_base_address.Address<u64>() + u64(index_offset) * size;
    const u32 count = ctx.shadow.num_indices;
    if (base == 0 || count == 0) {
        return false;
    }
    BbLayer::InPlaceBinding binding{};
    if (!g_gpu_memory->ResolveInPlaceNoPopulate(base, u64(count) * size, binding)) {
        return false;
    }
    out.buffer = vk::Buffer(binding.buffer);
    out.offset = binding.offset;
    out.type = index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    out.count = count;
    out.first_index = 0;
    return static_cast<bool>(out.buffer);
}

bool RecordDraw(GameThreadCtx& ctx, const u32* packet, u32 body_words, u64 packet_addr) noexcept {
    const BbCp::Op op = BbCp::Header{packet[0]}.Opcode();
    const bool indexed = IsIndexedDraw(op);
    const u32 index_offset = op == BbCp::Op::DrawIndexOffset2 ? packet[1] : 0;

    PassEnv env{};
    if (!ReadPassEnv(env)) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!env.jitter_zero || !env.ready_layout || !env.bindless_set || !env.ready_set ||
        !DynamicStateKnown(ctx.known, Gcn::Regs::NumRegs) ||
        !DrawStateKnown(ctx.known, Gcn::Regs::NumRegs, indexed)) {
        g_count.spans_rejected_env.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!PassStateKnown(ctx) || !PrepArenaAvailable() || RowsBaseBda() == 0) {
        g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const u64 vs = ctx.shadow.vs_program.Address<u64>();
    const u64 ps = ctx.shadow.ps_program.Address<u64>();
    const u32 prim = u32(ctx.shadow.primitive_type);
    const u64 static_hash = HashGamePipelineStaticState(ctx.shadow, prim);
    PipelineRenderingFormats formats{};
    const bool formats_known = PassStateKnown(ctx) &&
                               BuildFormatsFromRegs(*g_instance, ctx.shadow, formats);
    const PublishedPipeline* pub = FindPipeline(vs, ps, static_hash);
    if (pub == nullptr || !formats_known) {
        const PublishedPipeline* tmpl =
            FindTemplate(vs, ps, HashGamePipelineStaticStateNoFormats(ctx.shadow, prim));
        if (tmpl != nullptr && (pub == nullptr || !formats_known)) {
            pub = tmpl;
            if (!formats_known) {
                formats = tmpl->formats;
            }
        }
    }
    if (pub == nullptr || !pub->eligible || !pub->handle || pub->plan_id == 0) {
        g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (formats_known && HashRenderingFormats(formats) != pub->formats_hash) {
        g_count.spans_rejected_pipeline.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!formats_known) {
        formats = pub->formats;
    }

    // A span is one pass instance: everything the executor re-checks must still name it.
    if (ctx.build.open) {
        const RecordedSpan& span = ctx.build.span;
        if (span.formats_hash != HashRenderingFormats(formats) ||
            span.table_epoch != env.table_epoch || span.invalidation_epoch != env.invalidation_epoch ||
            span.set1 != env.bindless_set || span.set2 != env.ready_set ||
            span.gpu_mem_valid_version !=
                (g_gpu_memory != nullptr ? g_gpu_memory->ValidVersion() : 0) ||
            span.gpu_write_seq != (g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0)) {
            CloseSpan(ctx);
        }
    }
    if (!ctx.build.open) {
        if (!BeginSpan(ctx, *pub, formats, env, packet_addr)) {
            return false;
        }
    }

    u32 slot = 0;
    if (!ReserveSlot(ctx, slot)) {
        CloseSpan(ctx);
        return false;
    }

    IndexSource index{};
    if (indexed && !ResolveIndex(ctx, op, index_offset, index)) {
        g_count.spans_rejected_index.fetch_add(1, std::memory_order_relaxed);
        CloseSpan(ctx);
        return false;
    }

    if (!BeginSecondary(ctx)) {
        CloseSpan(ctx);
        return false;
    }
    vk::CommandBuffer cmd = ctx.build.cmdbuf;
    const vk::PipelineLayout layout = env.ready_layout;

    Shader::AbiV2::ReadyGpuPrepInput* input = InputPtr(slot);
    if (input == nullptr) {
        CloseSpan(ctx);
        return false;
    }
    std::memset(input, 0, sizeof(*input));
    input->plan_id = pub->plan_id;
    input->table_epoch = env.table_epoch;
    input->table_masks = env.table_masks;
    input->page_shift = env.page_shift;
    input->row_id = slot;
    std::copy_n(ctx.shadow.vs_program.user_data.begin(),
                std::min<std::size_t>(ctx.shadow.vs_program.user_data.size(),
                                      input->vs_ud.size()),
                input->vs_ud.begin());
    std::copy_n(ctx.shadow.ps_program.user_data.begin(),
                std::min<std::size_t>(ctx.shadow.ps_program.user_data.size(),
                                      input->ps_ud.size()),
                input->ps_ud.begin());

    const vk::Pipeline handle = pub->handle;
    if (ctx.build.last_pipeline != handle) {
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
        ctx.build.last_pipeline = handle;
    }
    const u64 dynamic_hash = HashDynamicBaseState(ctx.shadow);
    if (ctx.build.last_dynamic_hash != dynamic_hash) {
        EmitDynamicState(cmd, ctx.shadow, env.target_scale, env.caps,
                         pub->write_masks.data());
        ctx.build.last_dynamic_hash = dynamic_hash;
    }
    const u32 row = slot;
    cmd.pushConstants(layout, AllGraphicsStageBits, Shader::AbiV2::ReadyCompactDrawIdOffset,
                      sizeof(u32), &row);

    const u32 instances = ctx.shadow.num_instances.NumInstances();
    const u32 first_vertex = ctx.shadow.index_offset;
    const u32 count = ctx.shadow.num_indices;
    if (indexed) {
        cmd.bindIndexBuffer(index.buffer, index.offset, index.type);
        cmd.drawIndexed(count, instances, index.first_index, s32(first_vertex), 0);
    } else {
        cmd.draw(count, instances, first_vertex, 0);
    }

    ctx.build.chunk_used += 1;
    RecordedSpan& span = ctx.build.span;
    ++span.draws;
    span.dwords = u32((packet_addr + u64(1u + body_words) * 4 - span.start_addr) / 4);
    span.end_cmdptr = packet_addr + u64(1u + body_words) * 4;
    span.has_indexed = span.has_indexed || indexed;
    ctx.build.any_draw = true;
    g_count.recorded_draws.fetch_add(1, std::memory_order_relaxed);
    return true;
}

GameThreadCtx* CtxForThread() noexcept {
    // `t_ctx` is only valid while the session is alive: RecorderShutdown destroys every context
    // after WaitIdle, so the shutdown flag must be checked before the pointer is dereferenced.
    if (!g_initialized.load(std::memory_order_acquire) ||
        g_recorder_shutting_down.load(std::memory_order_acquire)) {
        return nullptr;
    }
    const u64 session = g_session.load(std::memory_order_acquire);
    GameThreadCtx* ctx = t_ctx;
    if (ctx != nullptr && t_ctx_session == session &&
        !g_recorder_shutting_down.load(std::memory_order_acquire) &&
        ctx->live.load(std::memory_order_acquire)) {
        return ctx;
    }
    std::scoped_lock lock{g_registry_mutex};
    if (g_instance == nullptr || g_recorder_shutting_down.load(std::memory_order_acquire)) {
        return nullptr;
    }
    auto owned = std::make_unique<GameThreadCtx>();
    ctx = owned.get();
    const vk::CommandPoolCreateInfo pool_info{
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = g_instance->GetGraphicsQueueFamilyIndex(),
    };
    auto created = g_instance->GetDevice().createCommandPoolUnique(pool_info);
    ctx->pool = std::move(created.value);
    // A fresh game thread starts from the CLEAR_STATE defaults with every word treated as seen.
    // The executor re-checks the inherited pass and dynamic state, not the pipeline's static
    // registers, so this is only safe while a DCB writes the static state its draws use; an
    // earlier stream's shadow would be just as much of a guess.
    ctx->shadow.SetDefaults();
    ctx->MarkAllKnown();
    g_registry.push_back(std::move(owned));
    t_ctx = ctx;
    t_ctx_session = g_session.load(std::memory_order_acquire);
    return ctx;
}

void WalkTo(GameThreadCtx& ctx, u64 cmdptr) noexcept;

/// Handles one walked packet. Returns false when the walk must stop (a discontinuity).
bool HandlePacket(GameThreadCtx& ctx, u64 packet_addr, const u32* packet,
                  u32 body_words) noexcept {
    const BbCp::Op op = BbCp::Header{packet[0]}.Opcode();
    if (op == BbCp::Op::ClearState) {
        CloseSpan(ctx);
        ApplyToShadow(ctx, packet, body_words, op);
        return true;
    }
    if (op == BbCp::Op::DrawIndex2 || op == BbCp::Op::DrawIndexOffset2 ||
        op == BbCp::Op::DrawIndexAuto) {
        g_count.observed_draws.fetch_add(1, std::memory_order_relaxed);
        ctx.packet_words.clear();
        ApplyToShadow(ctx, packet, body_words, op, &ctx.packet_words);
        if ((packet[0] & 1) != 0) {
            // A predicated draw: the command processor may skip it, so a secondary that always
            // draws cannot stand in for it.
            CloseSpan(ctx);
            return true;
        }
        if (!RecordDraw(ctx, packet, body_words, packet_addr)) {
            CloseSpan(ctx);
        } else if (ctx.build.open) {
            ctx.build.delta_words.insert(ctx.build.delta_words.end(), ctx.packet_words.begin(),
                                         ctx.packet_words.end());
        }
        return true;
    }
    if (ctx.build.open && BreaksSpan(op, packet + 1, body_words)) {
        CloseSpan(ctx);
    }
    ctx.packet_words.clear();
    ApplyToShadow(ctx, packet, body_words, op, &ctx.packet_words);
    if (ctx.build.open) {
        ctx.build.delta_words.insert(ctx.build.delta_words.end(), ctx.packet_words.begin(),
                                     ctx.packet_words.end());
    }
    return true;
}

void WalkTo(GameThreadCtx& ctx, u64 cmdptr) noexcept {
    if (cmdptr == 0) {
        return;
    }
    if (ctx.walk_lost) {
        ctx.walk_lost = false;
        ctx.walk_cursor = cmdptr;
        return;
    }
    if (ctx.walk_cursor == 0 || cmdptr < ctx.walk_cursor) {
        // A jump backward (a rewind) or the first packet of a fresh stream: the packets in
        // between are unknown. The shadow stays (a persistent context), the executor's hashes
        // decide whether a span built from it may run.
        CloseSpan(ctx);
        ctx.walk_cursor = cmdptr;
        return;
    }
    const u32* at = reinterpret_cast<const u32*>(ctx.walk_cursor);
    const u32* stop = reinterpret_cast<const u32*>(cmdptr);
    while (at < stop) {
        const u32 header = *at;
        const u32 type = header >> 30;
        if (type == 2) {
            ++at;
            continue;
        }
        if (type == 3) {
            const BbCp::Header h{header};
            const u32 body_words = h.BodyWords();
            if (at + 1 + body_words > stop) {
                break; // the tail is not written yet: walked next time
            }
            const u64 packet_addr = reinterpret_cast<u64>(at);
            if (!HandlePacket(ctx, packet_addr, at, body_words)) {
                ctx.walk_lost = true;
                break;
            }
            at += 1 + body_words;
            continue;
        }
        if (type == 0) {
            if (at + 1 > stop) {
                break;
            }
            const u32 index = header & 0xFFFF;
            const u32* value = at + 1;
            if (index < Gcn::Regs::NumRegs) {
                if (ctx.build.open && InPassRange(index)) {
                    CloseSpan(ctx);
                }
                ctx.shadow.reg_array[index] = *value;
                ctx.MarkKnown(index, 1);
                if (ctx.build.open) {
                    ctx.build.delta_words.push_back(index);
                }
            }
            at += 2;
            continue;
        }
        break;
    }
    ctx.walk_cursor = reinterpret_cast<u64>(at);
}

/// Reads the DCB's pointers (beginptr, endptr, cmdptr) the way the shim's observer does.
bool ReadDcb(u64 dcb_ptr, u64& beginptr, u64& endptr, u64& cmdptr) noexcept {
    if (dcb_ptr == 0 || (dcb_ptr & 7u) != 0) {
        return false;
    }
    std::memcpy(&beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00), sizeof(u64));
    std::memcpy(&endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08), sizeof(u64));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10), sizeof(u64));
    return cmdptr != 0;
}

const char* ModeName() noexcept {
    switch (GetMode()) {
    case Mode::Verify: return "verify";
    case Mode::On: return "on";
    case Mode::Off: break;
    }
    return "off";
}

} // namespace

Mode GetMode() noexcept {
    static const Mode mode = [] {
        const char* value = bb_env("BB_GAME_VK_DIRECT");
        if (value == nullptr) {
            return Mode::Off;
        }
        if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
            std::strcmp(value, "true") == 0) {
            return Mode::On;
        }
        if (std::strcmp(value, "verify") == 0) {
            return Mode::Verify;
        }
        return Mode::Off;
    }();
    return mode;
}

bool Enabled() noexcept {
    return GetMode() != Mode::Off;
}

bool VerifyMode() noexcept {
    return GetMode() == Mode::Verify;
}

void RecorderInitialize(const Instance& instance, Scheduler& scheduler,
                       BbLayer::GpuMemory* gpu_memory) {
    if (!Enabled()) {
        return;
    }
    if (g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    g_spans = std::make_unique<std::array<SpanBucket, kSpanStripes>>();
    Initialize();
    g_instance = &instance;
    g_scheduler = &scheduler;
    g_gpu_memory = gpu_memory;
    g_caps = {};
    g_caps.max_viewport_width = instance.GetMaxViewportWidth();
    g_caps.max_viewport_height = instance.GetMaxViewportHeight();
    g_caps.depth_range_unrestricted = instance.IsDepthRangeUnrestrictedSupported();
    g_caps.depth_bounds = instance.IsDepthBoundsSupported();
    g_caps.color_write_mask = instance.IsDynamicColorWriteMaskSupported();
    g_caps.dynamic_vertex_input = instance.IsVertexInputDynamicState();
    g_caps.list_restart = instance.IsListRestartSupported();
    g_caps.patch_list_restart = instance.IsPatchListRestartSupported();
    if (!PrepArenaInitialize(instance)) {
        Shutdown();
        g_spans.reset();
        return;
    }
    g_recorder_shutting_down.store(false, std::memory_order_relaxed);
    g_session.fetch_add(1, std::memory_order_acq_rel);
    g_initialized.store(true, std::memory_order_release);
    std::printf("Game VK direct: %s, prep + directory ready\n", ModeName());
}

/// The caller must guarantee that no game's GX or draw/recording thread enters a recorder hook:
/// WaitIdle below only drains the Vulkan queue, and a context is destroyed as soon as the map is
/// cleared (the draw pipe/post threads stop when their members are destroyed, after this call).
void RecorderShutdown() noexcept {
    if (!g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    g_recorder_shutting_down.store(true, std::memory_order_release);
    g_initialized.store(false, std::memory_order_release);
    // Invalidates every thread's cached `t_ctx` before its context is destroyed.
    g_session.fetch_add(1, std::memory_order_acq_rel);
    if (g_instance != nullptr) {
        (void)g_instance->GetDevice().waitIdle();
    }
    Report();
    t_ctx = nullptr;
    {
        std::scoped_lock lock{g_registry_mutex};
        if (g_spans) {
            // Every span still in the map was never submitted: the buffers go back to the pool.
            for (SpanBucket& bucket : *g_spans) {
                std::scoped_lock spans{bucket.mutex};
                bucket.spans.clear();
            }
        }
        for (const std::unique_ptr<GameThreadCtx>& ctx : g_registry) {
            ctx->live.store(false, std::memory_order_release);
            if (ctx->build.cmdbuf) {
                (void)ctx->build.cmdbuf.reset();
            }
            if (ctx->build.chunk_has) {
                DiscardChunk(ctx->build.chunk_first, kChunkSlots);
            }
            ctx->build = {};
            // The return/free lists only hold command buffers of this pool; destroying the pool
            // frees them, and the context goes away with the registry entry just below.
            ctx->owned.clear();
            ctx->pool.reset();
        }
        g_registry.clear();
    }
    Shutdown();
    PrepArenaShutdown();
    g_spans.reset();
    g_instance = nullptr;
    g_scheduler = nullptr;
    g_gpu_memory = nullptr;
}

bool TryTakeSpan(u64 start_addr, u32 max_dwords, RecordedSpan& out) noexcept {
    if (!g_initialized.load(std::memory_order_acquire) || g_spans == nullptr) {
        return false;
    }
    SpanBucket& bucket = BucketOf(start_addr);
    std::scoped_lock lock{bucket.mutex};
    for (std::size_t i = 0; i < bucket.spans.size(); ++i) {
        RecordedSpan& span = bucket.spans[i];
        if (span.start_addr != start_addr || span.dwords == 0) {
            continue;
        }
        if (span.dwords > max_dwords) {
            ++g_count.spans_rejected_state;
            continue;
        }
        out = std::move(span);
        bucket.spans.erase(bucket.spans.begin() + std::ptrdiff_t(i));
        g_count.spans_taken.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

void ReleaseUnusedSpan(RecordedSpan& span) noexcept {
    for (const SlotChunk& chunk : span.slot_chunks) {
        DiscardChunk(chunk.first_slot, chunk.count);
    }
    span.slot_chunks.clear();
    if (span.owner != nullptr && span.secondary_cmdbuf) {
        RecycleSecondary(span.owner, span.secondary_cmdbuf, 0);
    }
    span.secondary_cmdbuf = nullptr;
    span.owner = nullptr;
}

void RecycleSecondary(GameThreadCtx* owner, vk::CommandBuffer cmd, u64 retire_tick) noexcept {
    if (owner == nullptr || !cmd) {
        return;
    }
    PushReturned(*owner, ReturnedCmd{cmd, retire_tick});
}

void ObserveDcbDraw(u64 dcb_ptr, u32 method, u64 beginptr, u64 endptr, u64 cmdptr,
                    u64 index_addr) {
    (void)method;
    (void)index_addr;
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdptr == 0) {
        return;
    }
    if (ctx->dcb != dcb_ptr) {
        CloseSpan(*ctx);
        ctx->dcb = dcb_ptr;
        ctx->walk_begin = beginptr;
        ctx->walk_end = endptr;
        if (beginptr != 0 && beginptr <= cmdptr) {
            ctx->walk_cursor = beginptr;
        } else {
            ctx->walk_cursor = cmdptr;
        }
        ctx->walk_lost = false;
        // Deliberate: a new DCB is treated as self-contained (the game's DCBs normally open with
        // the state they use) and must not inherit the previous stream's shadow. The defaults
        // are a guess; the executor's inherited/dynamic hashes reject a span whose pass state
        // disagrees, but they do not re-check the pipeline's static registers. Continuing inside
        // the same DCB keeps the shadow.
        ctx->shadow.SetDefaults();
        ctx->MarkAllKnown();
    }
    if (endptr != 0) {
        ctx->walk_end = endptr;
    }
    WalkTo(*ctx, cmdptr);
}

void ObserveImportedDraw(const u32* cmdbuf, u32 op, u32 index_count, u64 index_arg, u32 flags) {
    (void)op;
    (void)index_count;
    (void)index_arg;
    (void)flags;
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    const u64 ptr = reinterpret_cast<u64>(cmdbuf);
    if (ctx->dcb != ptr) {
        CloseSpan(*ctx);
        ctx->dcb = ptr;
        ctx->walk_begin = ptr;
        ctx->walk_end = ptr;
        // An imported driver's buffer usually continues the same GX stream: keep the shadow when
        // the cursor already reaches it, reset only for an unrelated buffer (or the first one).
        if (ctx->walk_cursor == 0 || ptr < ctx->walk_cursor || ptr > ctx->walk_cursor + 0x10000) {
            ctx->walk_cursor = ptr;
            ctx->shadow.SetDefaults();
            ctx->MarkAllKnown();
        }
    }
    WalkTo(*ctx, ptr);
}

void ObserveRunAnchor(const u32* cmdbuf) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    const u64 ptr = reinterpret_cast<u64>(cmdbuf);
    if (ctx->dcb != ptr && ctx->dcb == 0) {
        ctx->dcb = ptr;
        ctx->walk_cursor = ptr;
    }
    WalkTo(*ctx, ptr);
}

void CloseDcbSpan(u64 dcb_ptr) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    if (!ReadDcb(dcb_ptr, beginptr, endptr, cmdptr)) {
        return;
    }
    if (ctx->dcb != dcb_ptr) {
        ctx->dcb = dcb_ptr;
        ctx->walk_begin = beginptr;
        ctx->walk_end = endptr;
        ctx->walk_cursor = (beginptr != 0 && beginptr <= cmdptr) ? beginptr : cmdptr;
        ctx->walk_lost = false;
        ctx->shadow.SetDefaults();
        ctx->MarkAllKnown();
    }
    WalkTo(*ctx, cmdptr);
    CloseSpan(*ctx);
}

void CloseAddrSpan(const u32* cmdbuf) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr || cmdbuf == nullptr) {
        return;
    }
    WalkTo(*ctx, reinterpret_cast<u64>(cmdbuf));
    CloseSpan(*ctx);
}

void OnSubmitGfx(u64 guest_dcb_addr, u32 dwords) {
    GameThreadCtx* ctx = CtxForThread();
    if (ctx == nullptr) {
        return;
    }
    if (guest_dcb_addr != 0 && dwords != 0) {
        WalkTo(*ctx, guest_dcb_addr + u64(dwords) * 4);
    }
    CloseSpan(*ctx);
    ctx->dcb = 0;
    ctx->walk_begin = 0;
    ctx->walk_end = 0;
    ctx->walk_cursor = 0;
    ctx->walk_lost = false;
    // The context registers persist across submissions: the shadow stays, the next stream's
    // packets are applied on top of it.
}

void NotePublishPipeline(const Pipeline& pipeline, const GraphicsPipeline& graphics,
                         const Gcn::Regs& regs) noexcept {
    if (!g_initialized.load(std::memory_order_acquire) || g_instance == nullptr) {
        return;
    }
    if (!pipeline.UsesReady() || graphics.IsMultiStageReady()) {
        return;
    }
    const GraphicsPipelineKey& key = graphics.GetGraphicsKey();
    for (const vk::Format format : key.vertex_buffer_formats) {
        if (format != vk::Format::eUndefined) {
            return; // fixed-function vertex bindings: not a bindless draw
        }
    }
    auto entry = std::make_unique<PublishedPipeline>();
    entry->handle = pipeline.Handle();
    if (!entry->handle) {
        return;
    }
    entry->pipeline = &graphics;
    u32 plan_id = 0;
    entry->plan_id = V2Ready::GpuPrepEnsurePlanId(pipeline, plan_id) ? plan_id : 0;
    entry->multistage = false;
    const u32 prim = u32(regs.primitive_type);
    PipelineRenderingFormats formats{};
    const bool formats_ok = BuildFormatsFromRegs(*g_instance, regs, formats);
    entry->formats = formats;
    entry->formats_hash = HashRenderingFormats(formats);
    entry->static_regs_hash = HashGamePipelineStaticState(regs, prim);
    entry->plain_static_hash = HashGamePipelineStaticStateNoFormats(regs, prim);
    entry->inherited_state_hash = HashInheritedPassState(regs);
    entry->dynamic_base_hash = HashDynamicBaseState(regs);
    entry->prim_topology = prim;
    entry->vgt_shader_stages_en = u8(regs.stage_enable.raw);
    entry->vs_pgm_addr = regs.vs_program.Address<u64>();
    entry->ps_pgm_addr = regs.ps_program.Address<u64>();
    entry->write_masks = key.write_masks;
    entry->eligible = formats_ok && entry->plan_id != 0;
    PublishPipeline(std::move(entry));
}

void PublishDrawEnv(const Instance& instance, Scheduler& scheduler, u32 page_shift,
                    u32 scene_size, u32 motion_param, const float target_scale[2],
                    bool jitter_zero) noexcept {
    (void)scheduler;
    if (!g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    PassEnv env{};
    env.ready_layout = V2Ready::PipelineLayout();
    env.bindless_set = Bindless::Available() ? Bindless::Set() : vk::DescriptorSet{};
    env.ready_set = V2Ready::Set();
    env.table_epoch = V2Ready::PublishedEpoch();
    env.table_masks = V2Ready::PublishedTableMasks();
    env.zero_bda = V2Ready::ZeroBda();
    env.single_rows_base = RowsBaseBda();
    env.page_shift = page_shift;
    env.scene_size = scene_size;
    env.ui_motion_param = motion_param;
    env.target_scale[0] = target_scale[0];
    env.target_scale[1] = target_scale[1];
    env.jitter_zero = jitter_zero;
    env.invalidation_epoch = V2Ready::InvalidationEpoch();
    env.caps = g_caps;
    env.caps.max_viewport_width = instance.GetMaxViewportWidth();
    env.caps.max_viewport_height = instance.GetMaxViewportHeight();
    PublishPassEnv(env);
}

void Report() noexcept {
    if (!Enabled()) {
        return;
    }
    const u64 published = g_count.spans_published.exchange(0, std::memory_order_relaxed);
    const u64 taken = g_count.spans_taken.exchange(0, std::memory_order_relaxed);
    const u64 executed = g_count.spans_executed.exchange(0, std::memory_order_relaxed);
    const u64 recorded = g_count.recorded_draws.exchange(0, std::memory_order_relaxed);
    const u64 observed = g_count.observed_draws.exchange(0, std::memory_order_relaxed);
    if (published == 0 && taken == 0 && recorded == 0 && observed == 0) {
        return;
    }
    const DirectoryCounters dir = GetDirectoryCounters();
    std::printf("Game VK direct (%s): %llu spans published, %llu taken, %llu executed, "
                "%llu/%llu draws recorded, directory %llu pipelines, %llu templates, %llu "
                "ambiguous, %llu full\n",
                ModeName(), (unsigned long long)published, (unsigned long long)taken,
                (unsigned long long)executed, (unsigned long long)recorded,
                (unsigned long long)observed, (unsigned long long)dir.published,
                (unsigned long long)dir.templates, (unsigned long long)dir.ambiguous,
                (unsigned long long)dir.full);
    std::printf("Game VK direct rejects: env %llu, pipeline %llu, index %llu, limit %llu, "
                "state %llu, execute %llu, evicted %llu; verify %llu checked, %llu mismatch\n",
                (unsigned long long)g_count.spans_rejected_env.exchange(0),
                (unsigned long long)g_count.spans_rejected_pipeline.exchange(0),
                (unsigned long long)g_count.spans_rejected_index.exchange(0),
                (unsigned long long)g_count.spans_rejected_limit.exchange(0),
                (unsigned long long)g_count.spans_rejected_state.exchange(0),
                (unsigned long long)g_count.spans_rejected_execute.exchange(0),
                (unsigned long long)g_count.spans_evicted.exchange(0),
                (unsigned long long)g_count.verify_checked.exchange(0),
                (unsigned long long)g_count.verify_mismatch.exchange(0));
}

void NoteSpanFailed(bool execute_side) noexcept {
    if (execute_side) {
        g_count.spans_rejected_execute.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_count.spans_rejected_state.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteSpanExecuted() noexcept {
    g_count.spans_executed.fetch_add(1, std::memory_order_relaxed);
}

void NoteVerify(bool mismatch) noexcept {
    g_count.verify_checked.fetch_add(1, std::memory_order_relaxed);
    if (mismatch) {
        g_count.verify_mismatch.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace Vulkan::GameVkDirect
