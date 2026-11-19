// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_gpu_prep.h"

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "bbgpu/shaders/ready_flat_prep_comp.h"
#include "buffers/buffer.h"
#include "resources/ready_bindless_index.h"
#include "common/assert.h"
#include "render/pipeline.h"
#include "render/multi_draw.h"
#include "render/rasterizer.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "render/v2_ready_flat.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"

namespace Vulkan::V2Ready {
namespace {

using Shader::AbiV2::ReadyAuxSlotDomain;
using Shader::AbiV2::ReadyAuxSlotGeometry;
using Shader::AbiV2::ReadyAuxSlotHull;
using Shader::AbiV2::ReadyFlatArgs;
using Shader::AbiV2::ReadyGpuDrawRow;
using Shader::AbiV2::ReadyGpuMultiDrawRow;
using Shader::AbiV2::ReadyGpuPrepDispatchPush;
using Shader::AbiV2::ReadyGpuPrepInput;
using Shader::AbiV2::ReadyGpuPrepPlan;
using Shader::AbiV2::ReadyGpuPrepPlanStride;
using Shader::AbiV2::ReadyGpuPrepResolve;
using Shader::AbiV2::ReadyGpuPrepStage;
using Shader::AbiV2::ReadyMultiStageFlatArgs;
using Shader::AbiV2::ReadyGpuRowBytes;

constexpr u32 PlanCount = 1024;
constexpr u32 InputCount = 8192;
constexpr u32 DeviceRowsSingle = 16384;
constexpr u32 DeviceRowsMulti = 4096;
constexpr u32 HostRowsSingle = 4096;
constexpr u32 HostRowsMulti = 1024;

/// One front-to-back ring: a row/input is only reused when the submission that read it finished.
/// The GPU must be idle at the wrap; Rasterizer::FlushGpuForReadyPrep is a once-per-lap wait.
struct Ring {
    std::unique_ptr<VideoCore::Buffer> buffer;
    u32 count = 0;
    u32 bytes = 0;
    u32 cursor = 0;
    std::vector<u64> ticks;

    bool Valid() const noexcept { return buffer != nullptr && buffer->Valid(); }
    u64 BaseBda() const noexcept { return buffer->BufferDeviceAddress(); }
};

struct Me {
    const Instance* instance = nullptr;
    Scheduler* scheduler = nullptr;
    vk::UniquePipeline pipeline;
    std::unique_ptr<VideoCore::Buffer> plans;
    std::unique_ptr<VideoCore::Buffer> control;
    Ring inputs;
    Ring device_single;
    Ring device_multi;
    Ring host_single;
    Ring host_multi;
    std::mutex plan_mutex;
    std::unordered_map<const Pipeline*, u32> plan_ids;
    u32 plan_count = 0;
    std::atomic<u64> deleted{0};
    std::atomic<u64> published{0};
    std::atomic<u32> gpu_draws{0};
    std::atomic<u32> host_draws{0};
    std::atomic<u32> prepare_failures{0};
    std::atomic<u32> dispatch_failures{0};
    std::atomic<u32> verify_skipped{0};
};

std::unique_ptr<Me> me;

Ring MakeRing(const Instance& instance, u32 count, u32 bytes, VideoCore::MemoryType type,
              std::string_view name) {
    Ring ring;
    ring.count = count;
    ring.bytes = bytes;
    ring.ticks.assign(count, 0);
    ring.buffer = std::make_unique<VideoCore::Buffer>(instance, 0, u64(count) * bytes, type,
                                                      name);
    if (!ring.Valid()) {
        ring.buffer.reset();
        ring.ticks.clear();
        ring.count = 0;
    }
    return ring;
}

/// O(1) bookkeeping: the cursor only restarts after the whole lap's oldest submission finished.
bool Alloc(Ring& ring, Rasterizer* rasterizer, Scheduler& scheduler, u32& index) {
    if (!ring.Valid() || ring.count == 0) {
        return false;
    }
    if (ring.cursor >= ring.count) {
        u64 oldest = ring.ticks[0];
        for (u64 tick : ring.ticks) {
            oldest = std::min(oldest, tick);
        }
        if (oldest != 0 && !scheduler.IsFree(oldest)) {
            if (rasterizer == nullptr) {
                return false;
            }
            rasterizer->FlushGpuForReadyPrep();
        }
        ring.cursor = 0;
    }
    index = ring.cursor++;
    ring.ticks[index] = scheduler.CurrentTick();
    return true;
}

void FillResolve(const ShaderV2::DescriptorBinding& descriptor, ReadyGpuPrepResolve& out) {
    out = {};
    out.dwords = std::min<u32>(descriptor.dwords, Shader::AbiV2::ReadyGpuPrepResolveWords);
    out.table_mask = descriptor.table_mask;
    for (u32 i = 0; i < Shader::AbiV2::ReadyGpuPrepResolveWords; ++i) {
        out.source[i] = descriptor.source[i];
        out.immediate[i] = descriptor.immediate[i];
        out.table_offset[i] = descriptor.table_offset[i];
    }
}

bool BuildPlan(const Pipeline& pipeline, ReadyGpuPrepPlan& plan) {
    plan = {};
    plan.version = Shader::AbiV2::ReadyGpuPrepPlanVersion;
    const bool multistage = pipeline.IsMultiStageReady();
    plan.flags = multistage ? Shader::AbiV2::ReadyGpuPrepPlanMultistage : 0u;
    plan.row_stride = ReadyGpuRowBytes(multistage);
    const auto stages = pipeline.GetStages();
    for (u32 sw = 0; sw < Shader::AbiV2::ReadyGpuPrepMaxStages; ++sw) {
        const Shader::Info* info = stages[sw];
        if (info == nullptr) {
            continue;
        }
        ReadyGpuPrepStage& stage = plan.stages[sw];
        stage.root_mask = pipeline.ReadyRootMask(sw);
        const auto bytes = pipeline.ReadyRootBytes(sw);
        for (u32 i = 0; i < stage.root_bytes.size(); ++i) {
            stage.root_bytes[i] = i < bytes.size() ? bytes[i] : 0u;
        }
        if (sw == u32(Shader::SwStage::TessellationControl)) {
            stage.aux_slot = ReadyAuxSlotHull;
        } else if (sw == u32(Shader::SwStage::TessellationEval)) {
            stage.aux_slot = ReadyAuxSlotDomain;
        } else if (sw == u32(Shader::SwStage::Geometry)) {
            stage.aux_slot = ReadyAuxSlotGeometry;
        }
        const auto ud = info->UserData();
        const bool force_degamma = pipeline.ReadyForceDegamma(sw);
        u32 image_ordinal = 0;
        u32 sampler_ordinal = 0;
        for (const auto& descriptor : pipeline.V2Descriptors(sw)) {
            using ShaderV2::DescriptorKind;
            if (descriptor.kind == DescriptorKind::StorageBuffer) {
                if (stage.vsharp_count >= stage.vsharp.size() ||
                    descriptor.table_index >= Shader::AbiV2::ReadyFlatVSharpSlots) {
                    continue;
                }
                auto& slot = stage.vsharp[stage.vsharp_count++];
                slot.slot = descriptor.table_index;
                FillResolve(descriptor, slot.resolve);
                continue;
            }
            const bool image = descriptor.kind == DescriptorKind::SampledImage ||
                               descriptor.kind == DescriptorKind::StorageImage;
            const bool sampler = descriptor.kind == DescriptorKind::Sampler;
            if (!image && !sampler) {
                continue;
            }
            const u32 ordinal = image ? image_ordinal++ : sampler_ordinal++;
            if (ordinal >= Shader::AbiV2::ReadyGpuPrepMaxIndices) {
                continue;
            }
            auto& slots = image ? stage.images : stage.samplers;
            auto& count = image ? stage.image_count : stage.sampler_count;
            auto& slot = slots[count++];
            slot.ordinal = ordinal;
            FillResolve(descriptor, slot.resolve);
            std::array<u32, 8> words{};
            if (!V2BindTables::Resolve(descriptor, ud, words)) {
                continue;
            }
            if (image) {
                u8 kind = 0;
                bool is_null = false;
                u32 spec = 0;
                if (ShaderV2::MatchReadyImageSlot(std::span<const u32, 8>{words}, descriptor.usage,
                                                  force_degamma, spec, kind, is_null)) {
                    slot.spec_key = spec;
                }
            } else {
                const std::array<u32, 4> s4{words[0], words[1], words[2], words[3]};
                bool is_null = false;
                u32 spec = 0;
                if (ShaderV2::MatchReadySamplerSlot(s4, descriptor.usage,
                                                    descriptor.sampler_edits, spec, is_null,
                                                    descriptor.apply_scene_mip_bias)) {
                    slot.spec_key = spec;
                }
            }
            if (descriptor.apply_scene_mip_bias) {
                slot.flags |= Shader::AbiV2::ReadyGpuPrepIndexApplySceneMipBias;
            }
            if (force_degamma) {
                slot.flags |= Shader::AbiV2::ReadyGpuPrepIndexForceDegamma;
            }
        }
        plan.stage_mask |= 1u << sw;
    }
    return plan.stage_mask != 0;
}

bool PlanId(const Pipeline& pipeline, u32& out_id) {
    if (!me) {
        return false;
    }
    {
        std::scoped_lock lock{me->plan_mutex};
        const auto it = me->plan_ids.find(&pipeline);
        if (it != me->plan_ids.end()) {
            out_id = it->second;
            return true;
        }
    }
    ReadyGpuPrepPlan plan;
    if (!BuildPlan(pipeline, plan) || me->plan_count >= PlanCount) {
        return false;
    }
    u32 id = 0;
    {
        std::scoped_lock lock{me->plan_mutex};
        const auto it = me->plan_ids.find(&pipeline);
        if (it != me->plan_ids.end()) {
            out_id = it->second;
            return true;
        }
        id = me->plan_count++;
        me->plan_ids.emplace(&pipeline, id);
    }
    const u64 offset = u64(id) * ReadyGpuPrepPlanStride;
    if (me->plans->mapped_data.size() < offset + sizeof(plan)) {
        return false;
    }
    std::memcpy(me->plans->mapped_data.data() + offset, &plan, sizeof(plan));
    me->plans->Flush(offset, sizeof(plan));
    out_id = id;
    return true;
}

bool SafeForGpu() {
    return me != nullptr && me->deleted.load(std::memory_order_acquire) ==
                                 me->published.load(std::memory_order_acquire) &&
           !V2Ready::NeedsEpochSync();
}

/// The lookup state a verify row's answer depends on, in one value: the layer fingerprint, the
/// bindless-mirror generation and the table epoch/masks. Only equality is read. Splitmix64 is
/// applied to the running accumulator per part: a plain XOR would annihilate two equal parts, and
/// two different states must not collide into "unchanged". Zero is reserved for "not taken".
u64 VerifySnapshot(VideoCore::BufferCache& buffer_cache, u32 epoch, u32 masks) noexcept {
    const u64 parts[4] = {ResolveSnapshot(buffer_cache), IndexGeneration(), u64(epoch), u64(masks)};
    u64 h = 0x9E3779B97F4A7C15ull;
    for (const u64 part : parts) {
        h += part + 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        h ^= h >> 31;
    }
    return h != 0 ? h : 1ull;
}

} // namespace

bool GpuPrepInitialize(const Instance& instance, Scheduler& scheduler,
                vk::DescriptorSetLayout ready_set_layout, vk::DeviceAddress zero_bda) {
    (void)ready_set_layout;
    (void)zero_bda;
    if (me) {
        return true;
    }
    if (!ShaderV2::ReadyGpuFlatPrepWanted()) {
        return false;
    }
    auto created = std::make_unique<Me>();
    created->instance = &instance;
    created->scheduler = &scheduler;
    created->plans = std::make_unique<VideoCore::Buffer>(
        instance, 0, u64(PlanCount) * ReadyGpuPrepPlanStride, VideoCore::MemoryType::HostCached,
        "v2 gpu prep plans");
    created->control = std::make_unique<VideoCore::Buffer>(
        instance, 0, sizeof(Shader::AbiV2::ReadyGpuPrepControl),
        VideoCore::MemoryType::HostCached, "v2 gpu prep verify");
    created->inputs = MakeRing(instance, InputCount, sizeof(ReadyGpuPrepInput),
                               VideoCore::MemoryType::HostCached, "v2 gpu prep inputs");
    created->device_single = MakeRing(instance, DeviceRowsSingle,
                                      sizeof(ReadyGpuDrawRow), VideoCore::MemoryType::DeviceLocal,
                                      "v2 gpu prep rows");
    created->device_multi = MakeRing(instance, DeviceRowsMulti,
                                     sizeof(ReadyGpuMultiDrawRow), VideoCore::MemoryType::DeviceLocal,
                                     "v2 gpu prep multi rows");
    created->host_single = MakeRing(instance, HostRowsSingle, sizeof(ReadyGpuDrawRow),
                                    VideoCore::MemoryType::Stream, "v2 gpu prep host rows");
    created->host_multi = MakeRing(instance, HostRowsMulti, sizeof(ReadyGpuMultiDrawRow),
                                   VideoCore::MemoryType::Stream, "v2 gpu prep multi host rows");
    if (!created->plans->Valid() || !created->control->Valid() || !created->inputs.Valid() ||
        !created->device_single.Valid() || !created->device_multi.Valid() ||
        !created->host_single.Valid() || !created->host_multi.Valid()) {
        std::printf("V2 GPU flat prep: disabled (allocation failed)\n");
        return false;
    }
    std::memset(created->plans->mapped_data.data(), 0,
                created->plans->mapped_data.size());
    std::memset(created->control->mapped_data.data(), 0,
                created->control->mapped_data.size());
    std::memset(created->inputs.buffer->mapped_data.data(), 0,
                created->inputs.buffer->mapped_data.size());

    const vk::Device device = instance.GetDevice();
    const vk::ShaderModule module = CompileSPV(READY_FLAT_PREP_COMP, device);
    if (!module) {
        std::printf("V2 GPU flat prep: disabled (compute shader module failed)\n");
        return false;
    }
    auto [res, pipeline] = device.createComputePipelineUnique(
        {}, vk::ComputePipelineCreateInfo{
                .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                          .module = module,
                          .pName = "main"},
                .layout = V2Ready::PipelineLayout(),
            });
    device.destroyShaderModule(module);
    if (res != vk::Result::eSuccess) {
        std::printf("V2 GPU flat prep: disabled (compute pipeline: %s)\n",
                    vk::to_string(res).c_str());
        return false;
    }
    created->pipeline = std::move(pipeline);
    me = std::move(created);
    V2Ready::SetGpuPrepControl(me->control.get());
    std::printf("V2 GPU flat prep: %u plans, %u inputs, %u+%u device rows, %u+%u host rows\n",
                PlanCount, InputCount, DeviceRowsSingle, DeviceRowsMulti, HostRowsSingle,
                HostRowsMulti);
    return true;
}

void GpuPrepShutdown() noexcept {
    me.reset();
}

bool GpuPrepAvailable() noexcept {
    return me != nullptr && me->pipeline;
}

const VideoCore::Buffer* GpuPrepControlBuffer() noexcept {
    return me != nullptr ? me->control.get() : nullptr;
}

bool GpuPrepPrepare(Rasterizer& rasterizer, const Pipeline& pipeline,
             std::span<const u32> vs_ud, std::span<const u32> ps_ud,
             const std::array<std::array<u32, 16>, 3>& aux_ud, u32 table_epoch,
             u32 table_masks, u32 page_shift, bool verify, GpuPrepDraw& out) {
    out = {};
    if (!GpuPrepAvailable() || !SafeForGpu()) {
        return false;
    }
    u32 plan_id = 0;
    if (!PlanId(pipeline, plan_id)) {
        me->prepare_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    u32 slot = 0;
    if (!Alloc(me->inputs, &rasterizer, *me->scheduler, slot)) {
        me->prepare_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    ReadyGpuPrepInput input{};
    input.plan_id = plan_id;
    // Verify is raised only once the CPU reference row exists and its fingerprint is known to
    // match the dispatch's (GpuPrepSetVerifyReference): the shader must never compare against a
    // row the record phase has not built yet.
    input.flags = 0u;
    input.table_epoch = table_epoch;
    input.table_masks = table_masks;
    input.page_shift = page_shift;
    input.aux_stage_mask = 0;
    std::copy_n(vs_ud.begin(), std::min<size_t>(vs_ud.size(), input.vs_ud.size()),
                input.vs_ud.begin());
    std::copy_n(ps_ud.begin(), std::min<size_t>(ps_ud.size(), input.ps_ud.size()),
                input.ps_ud.begin());
    for (u32 i = 0; i < input.aux_ud.size(); ++i) {
        std::copy_n(aux_ud[i].begin(), input.aux_ud[i].size(), input.aux_ud[i].begin());
    }
    const u64 offset = u64(slot) * sizeof(ReadyGpuPrepInput);
    std::memcpy(me->inputs.buffer->mapped_data.data() + offset, &input, sizeof(input));
    me->inputs.buffer->Flush(offset, sizeof(input));
    out.enabled = true;
    out.verify = verify;
    out.multistage = pipeline.IsMultiStageReady();
    out.plan_id = plan_id;
    out.input = slot;
    out.dispatch_snapshot = 0;
    out.record_snapshot = 0;
    out.dispatch_tick = 0;
    return true;
}

bool GpuPrepNoteRecordState(VideoCore::BufferCache& buffer_cache, GpuPrepDraw& out, u32 epoch,
                            u32 masks) {
    if (!GpuPrepAvailable() || !out.enabled) {
        return false;
    }
    // Host-side only: the comparison happens in GpuPrepSetVerifyReference once the CPU reference
    // row exists, so this must not publish anything into the input record.
    out.record_snapshot = VerifySnapshot(buffer_cache, epoch, masks);
    return true;
}

bool GpuPrepSetVerifyReference(const Pipeline& pipeline, u64 current_tick, GpuPrepDraw& out,
                               u64 reference_bda) {
    (void)pipeline;
    if (!GpuPrepAvailable() || !out.enabled || !out.gpu) {
        return false;
    }
    // The reference row answers the record-time question, the compute row the dispatch-time one.
    // A tick boundary in between means the dispatch may already have been submitted and the
    // tables republished: keep the row out of the comparison instead of reporting a disagreement
    // the CPU path shares.
    if (out.dispatch_tick != current_tick ||
        (out.dispatch_snapshot != 0 && out.record_snapshot != 0 &&
         out.dispatch_snapshot != out.record_snapshot)) {
        me->verify_skipped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const u64 offset = u64(out.input) * sizeof(ReadyGpuPrepInput);
    auto* input = reinterpret_cast<ReadyGpuPrepInput*>(
        me->inputs.buffer->mapped_data.data() + offset);
    input->flags |= Shader::AbiV2::ReadyGpuPrepInputVerify;
    input->verify_row_bda_lo = u32(reference_bda);
    input->verify_row_bda_hi = u32(reference_bda >> 32);
    me->inputs.buffer->Flush(offset, sizeof(*input));
    out.reference_bda = reference_bda;
    return true;
}

bool GpuPrepDispatch(Rasterizer& rasterizer, Scheduler& scheduler, bool multistage, GpuPrepDraw& out) {
    if (!GpuPrepAvailable() || !out.enabled) {
        return false;
    }
    if (!SafeForGpu()) {
        me->dispatch_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    Ring& rows = multistage ? me->device_multi : me->device_single;
    u32 row_id = 0;
    if (!Alloc(rows, &rasterizer, scheduler, row_id)) {
        me->dispatch_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const u64 input_offset = u64(out.input) * sizeof(ReadyGpuPrepInput);
    auto* input = reinterpret_cast<ReadyGpuPrepInput*>(
        me->inputs.buffer->mapped_data.data() + input_offset);
    input->row_id = row_id;
    // The gate wrote the epoch/masks it saw; the pass's prepare step may have published a new
    // epoch or grown a table since. The compute shader must look up under the same epoch the
    // graphics push below carries, or its row would hold an index the module discards.
    const u32 epoch = V2Ready::PublishedEpoch();
    const u32 masks = V2Ready::PublishedTableMasks();
    input->table_epoch = epoch;
    input->table_masks = masks;
    if (out.verify) {
        // Only a verifying draw pays for the fingerprint. In the future reverse order (the CPU
        // reference already recorded) an unequal snapshot leaves the row out of the comparison;
        // in the normal order the record phase decides in GpuPrepSetVerifyReference.
        const u64 snapshot = VerifySnapshot(rasterizer.GetBufferCache(), epoch, masks);
        out.dispatch_snapshot = snapshot;
        out.dispatch_tick = scheduler.CurrentTick();
        if (out.record_snapshot != 0 && out.record_snapshot != snapshot) {
            me->verify_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    me->inputs.buffer->Flush(input_offset, sizeof(*input));

    // The shader adds first_input * InputStride itself (the batch below passes the same base):
    // an offset here made every single dispatch read the record `slot` entries further on.
    const u64 input_bda = me->inputs.BaseBda();
    // The shader adds plan_id * PlanStride itself (the batch below passes the same base): the
    // window used to arrive pre-offset here too, so every plan past the first was read twice as
    // far and the row came out of another plan (or past the buffer).
    const u64 plan_bda = me->plans->BufferDeviceAddress();
    const u64 rows_bda = rows.BaseBda();
    const ReadyGpuPrepDispatchPush push{
        .input_bda_lo = u32(input_bda),
        .input_bda_hi = u32(input_bda >> 32),
        .plan_bda_lo = u32(plan_bda),
        .plan_bda_hi = u32(plan_bda >> 32),
        .rows_bda_lo = u32(rows_bda),
        .rows_bda_hi = u32(rows_bda >> 32),
        .num_draws = 1,
        .first_input = out.input,
    };
    const vk::Pipeline pipeline = *me->pipeline;
    const vk::PipelineLayout layout = V2Ready::PipelineLayout();
    const vk::DescriptorSet set = V2Ready::Set();
    scheduler.Record([pipeline, layout, set, push](vk::CommandBuffer cmd) {
        const vk::MemoryBarrier2 before{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                             vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &before});
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        if (set) {
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout,
                                   Shader::AbiV2::ReadySet, set, {});
        }
        cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmd.dispatch(1, 1, 1);
        const vk::MemoryBarrier2 after{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllGraphics,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                             vk::AccessFlagBits2::eUniformRead,
        };
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after});
    });
    // The dispatch pushes its 32-byte block through the same VkPipelineLayout the graphics push
    // uses: push-constant state is shared per layout, so the cached mask no longer describes what
    // the command buffer holds. Force the next RecordCompactPushes to rewrite the pass block.
    scheduler.GetMultiDrawState().v2_push_mask = 0;
    out.gpu = true;
    out.row_id = row_id;
    out.rows_base = rows_bda;
    me->gpu_draws.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void GpuPrepBatchBegin(GpuPrepBatch& batch, bool multistage) noexcept {
    batch.multistage = multistage;
    batch.active = true;
    batch.count = 0;
    batch.draws.clear();
}

bool GpuPrepBatchAdd(GpuPrepBatch& batch, GpuPrepDraw& draw) noexcept {
    if (!batch.active || !draw.enabled || draw.multistage != batch.multistage) {
        return false;
    }
    batch.draws.push_back(&draw);
    batch.count = u32(batch.draws.size());
    return true;
}

bool GpuPrepBatchDispatch(GpuPrepBatch& batch, Rasterizer& rasterizer, Scheduler& scheduler) {
    if (!GpuPrepAvailable() || !batch.active || batch.draws.empty()) {
        return false;
    }
    batch.active = false;
    if (!SafeForGpu()) {
        me->dispatch_failures.fetch_add(u32(batch.draws.size()), std::memory_order_relaxed);
        return false;
    }
    Ring& rows = batch.multistage ? me->device_multi : me->device_single;
    const u64 rows_bda = rows.BaseBda();
    std::vector<u32> row_ids(batch.draws.size());
    for (size_t i = 0; i < batch.draws.size(); ++i) {
        if (!Alloc(rows, &rasterizer, scheduler, row_ids[i])) {
            me->dispatch_failures.fetch_add(u32(batch.draws.size()), std::memory_order_relaxed);
            return false;
        }
    }
    const u32 epoch = V2Ready::PublishedEpoch();
    const u32 masks = V2Ready::PublishedTableMasks();
    for (size_t i = 0; i < batch.draws.size(); ++i) {
        GpuPrepDraw& draw = *batch.draws[i];
        const u64 offset = u64(draw.input) * sizeof(ReadyGpuPrepInput);
        auto* input = reinterpret_cast<ReadyGpuPrepInput*>(
            me->inputs.buffer->mapped_data.data() + offset);
        input->row_id = row_ids[i];
        input->table_epoch = epoch;
        input->table_masks = masks;
        if (draw.verify) {
            const u64 snapshot = VerifySnapshot(rasterizer.GetBufferCache(), epoch, masks);
            draw.dispatch_snapshot = snapshot;
            draw.dispatch_tick = scheduler.CurrentTick();
            if (draw.record_snapshot != 0 && draw.record_snapshot != snapshot) {
                me->verify_skipped.fetch_add(1, std::memory_order_relaxed);
            }
        }
        me->inputs.buffer->Flush(offset, sizeof(*input));
        draw.row_id = row_ids[i];
        draw.rows_base = rows_bda;
        draw.gpu = true;
    }
    // One dispatch per run of consecutive input slots: the shader scales the slot by
    // first_input + gid, so a wrap of the input ring inside one batch splits it.
    std::vector<ReadyGpuPrepDispatchPush> pushes;
    for (const GpuPrepDraw* draw : batch.draws) {
        if (!pushes.empty() &&
            draw->input == pushes.back().first_input + pushes.back().num_draws) {
            ++pushes.back().num_draws;
        } else {
            ReadyGpuPrepDispatchPush push{};
            push.num_draws = 1;
            push.first_input = draw->input;
            pushes.push_back(push);
        }
    }
    const u64 input_bda = me->inputs.BaseBda();
    const u64 plan_bda = me->plans->BufferDeviceAddress();
    for (auto& push : pushes) {
        push.input_bda_lo = u32(input_bda);
        push.input_bda_hi = u32(input_bda >> 32);
        push.plan_bda_lo = u32(plan_bda);
        push.plan_bda_hi = u32(plan_bda >> 32);
        push.rows_bda_lo = u32(rows_bda);
        push.rows_bda_hi = u32(rows_bda >> 32);
    }
    const vk::Pipeline pipeline = *me->pipeline;
    const vk::PipelineLayout layout = V2Ready::PipelineLayout();
    const vk::DescriptorSet set = V2Ready::Set();
    scheduler.Record([pipeline, layout, set, pushes](vk::CommandBuffer cmd) {
        const vk::MemoryBarrier2 before{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                             vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &before});
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        if (set) {
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout,
                                   Shader::AbiV2::ReadySet, set, {});
        }
        for (const auto& push : pushes) {
            cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
            cmd.dispatch((push.num_draws + 63u) / 64u, 1, 1);
        }
        const vk::MemoryBarrier2 after{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllGraphics,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                             vk::AccessFlagBits2::eUniformRead,
        };
        cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after});
    });
    scheduler.GetMultiDrawState().v2_push_mask = 0;
    me->gpu_draws.fetch_add(u32(batch.draws.size()), std::memory_order_relaxed);
    return true;
}

void GpuPrepBatchReset(GpuPrepBatch& batch) noexcept {
    batch.active = false;
    batch.count = 0;
    batch.draws.clear();
}

bool GpuPrepReserveHostRow(Rasterizer& rasterizer, Scheduler& scheduler, bool multistage,
                           u32& row_id, u64& rows_base) {
    if (!GpuPrepAvailable()) {
        return false;
    }
    Ring& rows = multistage ? me->host_multi : me->host_single;
    if (!Alloc(rows, &rasterizer, scheduler, row_id)) {
        return false;
    }
    rows_base = rows.BaseBda();
    me->host_draws.fetch_add(1, std::memory_order_relaxed);
    return true;
}

u8* GpuPrepHostRowPtr(u32 row_id, bool multistage) {
    if (!GpuPrepAvailable()) {
        return nullptr;
    }
    Ring& rows = multistage ? me->host_multi : me->host_single;
    if (!rows.Valid() || row_id >= rows.count || rows.bytes == 0) {
        return nullptr;
    }
    return rows.buffer->mapped_data.data() + u64(row_id) * rows.bytes;
}

void GpuPrepFlushHostRow(u32 row_id, bool multistage) {
    if (!GpuPrepAvailable()) {
        return;
    }
    Ring& rows = multistage ? me->host_multi : me->host_single;
    if (!rows.Valid() || row_id >= rows.count) {
        return;
    }
    rows.buffer->Flush(u64(row_id) * rows.bytes, rows.bytes);
}

u64 GpuPrepRowBda(u64 rows_base, u32 row_id, bool multistage) noexcept {
    return rows_base + u64(row_id) * ReadyGpuRowBytes(multistage);
}

void GpuPrepNoteImageDeleted() noexcept {
    if (me) {
        me->deleted.fetch_add(1, std::memory_order_release);
    }
}

void GpuPrepNoteTablesPublished() noexcept {
    if (me) {
        me->published.store(me->deleted.load(std::memory_order_acquire),
                            std::memory_order_release);
    }
}

void GpuPrepFrameBoundaryReport() {
    if (!me || !ShaderV2::ReadyGpuFlatPrepVerify()) {
        return;
    }
    static auto next = std::chrono::steady_clock::now();
    static u32 last_mismatch = ~0u;
    const auto now = std::chrono::steady_clock::now();
    const auto* control = reinterpret_cast<const Shader::AbiV2::ReadyGpuPrepControl*>(
        me->control->mapped_data.data());
    me->control->Invalidate(0, sizeof(Shader::AbiV2::ReadyGpuPrepControl));
    if (control->mismatch_count != last_mismatch || now >= next) {
        last_mismatch = control->mismatch_count;
        next = now + std::chrono::seconds(30);
        std::printf("gpu_flat_mismatch = %u (checked %u, seen %u/%u, skipped %u, last row %u "
                    "word %u: %08x vs %08x), gpu rows %u, host rows %u\n",
                    control->mismatch_count, control->checked_count, control->reserved[1],
                    control->reserved[0], me->verify_skipped.load(std::memory_order_relaxed),
                    control->last_row_id, control->last_word, control->expected, control->actual,
                    me->gpu_draws.load(std::memory_order_relaxed),
                    me->host_draws.load(std::memory_order_relaxed));
    }
}

void GpuPrepPrintSummary() {
    if (!me) {
        return;
    }
    const auto* control = reinterpret_cast<const Shader::AbiV2::ReadyGpuPrepControl*>(
        me->control->mapped_data.data());
    me->control->Invalidate(0, sizeof(Shader::AbiV2::ReadyGpuPrepControl));
    std::printf("GPU flat prep: gpu_flat_mismatch = %u (checked %u, seen %u/%u, skipped "
                "(state moved) %u, last row %u word %u: %08x vs %08x), gpu rows %u, host "
                "rows %u, prepare fails %u, dispatch fails %u\n",
                control->mismatch_count, control->checked_count, control->reserved[1],
                control->reserved[0], me->verify_skipped.load(std::memory_order_relaxed),
                control->last_row_id, control->last_word, control->expected, control->actual,
                me->gpu_draws.load(std::memory_order_relaxed),
                me->host_draws.load(std::memory_order_relaxed),
                me->prepare_failures.load(std::memory_order_relaxed),
                me->dispatch_failures.load(std::memory_order_relaxed));
}

} // namespace Vulkan::V2Ready
