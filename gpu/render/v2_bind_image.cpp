// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, runtime binder: one v2 stage's plan descriptors. The old path's
// BindTextures is the reference for every variant: the T# is rebuilt from the flattened user
// data and turned into a view by ImageViewInfo (2D/array/cube/depth), the S# gets the edits
// the shader made plus the gather-LZ clone, and constant tables are copied at bind time (the
// old SRT walker's snapshot) rather than bound as live guest ranges.
#include "render/v2_bind_image.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "bbport_button_prompts.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "render/pipeline.h"
#include "render/bindless.h"
#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "shader/backend/bindings.h"
#include "render/v2_bind_tables.h"
#include "render/v2_cost.h"
#include "render/v2_flat_stats.h"
#include "render/v2_set_skip.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/sampler_edits.h"
#include "shim/bb_env.h"
#include "upscale/upscaler_hints.h"

namespace Vulkan::V2BindImage {

SamplerChoice PrepareSampler(u32 usage, u32 sampler_edits, Gcn::Sampler sharp, bool depth,
                             float extra_lod_bias, bool surface_uv) {
    sharp = GcnV2::Plan::ApplySamplerEdits(sharp, sampler_edits);
    const bool gather_lz = (usage & u32(GcnV2::Plan::UsageGatherLevelZero)) != 0;
    if (gather_lz) {
        // The lowering's four explicit-LOD samples are exact only with point taps at the texel
        // centres and the clone's own min/bias fields at zero (plan/sampler_edits.h).
        sharp = GcnV2::Plan::GatherLevelZeroSampler(sharp);
    }
    // The old path's BindSamplers passes the upscaler's scene bias to plain samplers only; the
    // clone's explicit Lod 0 must not move either.
    const bool keep_bias = !depth && !gather_lz && surface_uv;
    return SamplerChoice{sharp, keep_bias ? extra_lod_bias : 0.0f};
}

} // namespace Vulkan::V2BindImage

namespace Vulkan {

namespace {

/// BB_SHADER_V2=verify2: remember the real image/view/layout of every sampled descriptor, for
/// the first differing draw's dump. Off in every other mode.
bool Verify2RecordViews() {
    static const bool on = [] {
        const char* mode = bb_env("BB_SHADER_V2");
        return mode != nullptr && std::strcmp(mode, "verify2") == 0;
    }();
    return on;
}

/// BB_STREAM_STATS: which part of the v2 binder fills the stream ring (bytes per stage draw).
bool StreamStats() {
    static const bool on = bb_env_on("BB_STREAM_STATS");
    return on;
}

/// A sampled T# that resolved to the same image while nothing over its range changed: the
/// description, the image it found and the view are reused without the image-description cache
/// lookup and FindTexture. The generation and the image's own up-to-date state are rechecked on
/// every hit, so an upload or a new view still goes through the normal path.
struct ImageMemo {
    std::array<u64, 4> sharp{};
    u32 flags = 0;
    VideoCore::TextureCache::ImageDesc desc;
    VideoCore::ImageId raw_image_id{};
    VideoCore::ImageId bound_image_id{};
    VideoCore::TextureCache::ViewMemo view;
    u64 generation = 0;
    bool valid = false;
};

constexpr u32 ImageMemoSlots = 256;

/// The 32 bytes of a T# as the memo keys them.
[[nodiscard]] std::array<u64, 4> SharpKey(const Gcn::Image& sharp) {
    std::array<u64, 4> words;
    std::memcpy(words.data(), &sharp, sizeof(words));
    return words;
}

/// Whether a memo key is `words`. A 32-byte memcmp is a libc call at this size (only small
/// constant compares inline); four loads and compares are not.
[[nodiscard]] bool SameKey(const std::array<u64, 4>& key, const std::array<u64, 4>& words) {
    return key[0] == words[0] && key[1] == words[1] && key[2] == words[2] && key[3] == words[3];
}

ImageMemo& ImageMemoSlot(const std::array<u64, 4>& words, u32 flags) {
    // On the heap: a thread_local array this large counts into static TLS, which is carved out
    // of the top of every guest thread's stack (64 KiB + margin); the audio thread then has no
    // room for its own HLE frames.
    static thread_local std::unique_ptr<std::array<ImageMemo, ImageMemoSlots>> slots;
    if (!slots) {
        slots = std::make_unique<std::array<ImageMemo, ImageMemoSlots>>();
    }
    // The T# address is 256-byte aligned, and images are often allocated on much larger
    // boundaries: (address >> 6) & 255 used only the low six bits of the 38-bit base address
    // (64 slots, four for page-aligned textures), so distinct textures kept evicting each
    // other. Hash the whole T# and the depth/array flags like the descriptor cache does; the
    // memo's own key still decides whether a slot matches.
    u64 hash = u64(flags) * 0x9E3779B97F4A7C15ull;
    for (const u64 word : words) {
        hash = (hash ^ word) * 0xFF51AFD7ED558CCDull;
        hash ^= hash >> 32;
    }
    return (*slots)[hash & (ImageMemoSlots - 1)];
}

/// The flattened user data of a stage repeats from one draw to the next far more often than the
/// draw does (a program's table pointers and constants stay put while objects change). The copy
/// into the stream ring is skipped while the words are identical: an offset mapped in this
/// submission cannot be handed out again before the submission completes (StreamBuffer sections
/// remember the tick), so the descriptor may keep pointing at it.
struct FlatMemo {
    u64 tick = 0;
    u32 stage = ~0u;
    u32 size = 0;
    u64 offset = 0;
    std::vector<u32> words;
};

FlatMemo& FlatMemoSlot(u32 stage_index) {
    static thread_local std::array<FlatMemo, Shader::MaxStageTypes> slots;
    return slots[stage_index];
}

/// A descriptor whose words lie in the flattened user data or in immediate bits: the same reads
/// V2BindTables::Resolve makes for that case, without scanning for a table pointer. Every word of
/// the sharp is written, so the caller does not have to zero the array first.
bool ResolveFlat(const ShaderV2::DescriptorBinding& binding, std::span<const u32> flat,
                 std::array<u32, 8>& dwords) {
    bool readable = true;
    for (u32 i = 0; i < binding.dwords && i < dwords.size(); ++i) {
        if (binding.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
            dwords[i] = binding.immediate[i];
        } else if (binding.source[i] < flat.size()) {
            dwords[i] = flat[binding.source[i]];
        } else {
            dwords[i] = 0;
            readable = false;
        }
    }
    return readable;
}

} // namespace

Rasterizer::V2FlatBinding Rasterizer::PrepareV2Flat(const Shader::Info& stage, u32 stage_index) {
    // The v2 ABI: what is not a packed SGPR (the flattened SRT record) stays in a storage buffer
    // at the stage's own binding, copied per draw into the stream buffer like the old backend's
    // Flatbuf resource. A module whose slots cover every read never names it.
    const auto flat = stage.FlatUserData();
    V2SetSkip::StageBegin(stage_index, stage.pgm_hash, flat);
    V2FlatStats::Report();
    // Stage A already copied the same words into the constant ring for this packet (the flat
    // record of a v2 stage, one copy guest->ring): bind that region, no copy on stage B.
    if (num_ring_stages != 0) {
        if (const RingBinding* ring = FindRingBinding(stage, FlatRingIndex)) {
            if (V2FlatStats::Enabled()) {
                V2FlatStats::ring_hits.fetch_add(1, std::memory_order_relaxed);
            }
            return {RingHandle(ring->ring), ring->offset, ring->size,
                    RingAddress(ring->ring) + ring->offset};
        }
        if (V2FlatStats::Enabled()) {
            V2FlatStats::no_entry.fetch_add(1, std::memory_order_relaxed);
        }
    } else if (V2FlatStats::Enabled()) {
        V2FlatStats::no_ring_stage.fetch_add(1, std::memory_order_relaxed);
    }
    // At least the SGPR word the module may index, zero-filled: a descriptor range of zero
    // bytes is not a valid storage buffer.
    std::array<u32, Shader::NUM_USER_DATA_REGS> padded;
    const u32* data = flat.data();
    size_t words = flat.size();
    if (words < padded.size()) {
        std::ranges::copy(flat, padded.begin());
        // Only the words the stage did not supply need zeros: the full array was cleared on
        // every draw before (the binder's memset).
        std::fill(padded.begin() + words, padded.end(), 0u);
        data = padded.data();
        words = padded.size();
    }
    const u32 size = u32(words * sizeof(u32));
    auto& stream = buffer_cache.GetStreamBuffer();
    auto& flat_memo = FlatMemoSlot(stage_index);
    const u64 tick = scheduler.CurrentTick();
    bool flat_copied = false;
    const u64 offset = [&] {
        BB_SECTION(V2Flat);
        if (flat_memo.tick == tick && flat_memo.stage == stage_index &&
            flat_memo.size == size && flat_memo.words.size() == words &&
            std::memcmp(flat_memo.words.data(), data, size) == 0) {
            return flat_memo.offset;
        }
        const u64 copied = stream.Copy(data, size, instance.StorageMinAlignment());
        flat_memo.tick = tick;
        flat_memo.stage = stage_index;
        flat_memo.size = size;
        flat_memo.offset = copied;
        if (flat_memo.words.size() != words) {
            flat_memo.words.resize(words);
        }
        std::memcpy(flat_memo.words.data(), data, size);
        flat_copied = true;
        return copied;
    }();
    if (StreamStats() && flat_copied) {
        BbStats::v2_flat_bytes.fetch_add(size, std::memory_order_relaxed);
    }
    return {stream.Handle(), offset, size, stream.BufferDeviceAddress() + offset};
}

void Rasterizer::BindV2Descriptors(const Pipeline& pipeline, const Shader::Info& stage, u32 stage_index,
                                   std::span<const ShaderV2::DescriptorBinding> descriptors,
                                   Shader::Backend::Bindings& binding, Shader::PushData& push_data,
                                   bool& uses_dma, u32& write_index, const PreparedStage* prepared,
                                   DrawBindingContext& ctx) {
    auto& set_writes = ctx.set_writes;
    auto& buffer_infos = ctx.buffer_infos;
    auto& image_infos = ctx.image_infos;
    const u32 image_begin = image_infos.size();
    const u32 buffer_begin = buffer_infos.size();
    const u32 write_begin = write_index;
    const auto flat = stage.FlatUserData();
    // Whether this stage pushes its flat record as the stage's first buffer info: the skip
    // pairs the storage-buffer infos from there (a stage without the record starts at 0).
    const bool flat_bound = (pipeline.V2FlatStages() & (1u << stage_index)) != 0;

    // A v2-only pipeline never calls BindTextures, whose slow path clears the overflow list and
    // advances the pin epoch. Left at epoch 0, the cache's default pinned looks pinned: every
    // collision lands in the overflow and the 65th throws (inFAMOUS' load). The old path uses
    // its pins only inside one BindTextures call, so a fresh epoch per v2 bind is safe.
    image_desc_overflow.clear();
    ++bind_epoch;

    // Everything this stage can append, reserved once before the two resize() calls: the flat
    // record, at most one table per user-data register and one write per plan descriptor. A
    // resize that grows the vector moves the writes earlier stages appended (the memmove in the
    // draw cost profile), which the reserve makes impossible. The info arrays are
    // static_vectors: fixed capacity, they never reallocate.
    set_writes.reserve(set_writes.size() + 1 + descriptors.size() + Shader::NUM_USER_DATA_REGS);

    // The SGPR entry values the module reads are packed into PushData::ud_regs with the same
    // slot order its generator used (Info::ud_mask), so the push constant is one uniform load
    // per register instead of a storage-buffer read per invocation.
    stage.PushUd(binding, push_data);
    // A module that never reads a SGPR outside its packed slots declares no flat record: it
    // gets no copy, no descriptor write and (table) an empty flat entry.
    if (flat_bound) {
        // The scope ends here: left at function scope it measured the whole descriptor loop
        // below (and read as a ~1 us "flat record" that was never the copy).
        BB_V2_COST_SCOPE(Flat);
        const V2FlatBinding flat_binding = PrepareV2Flat(stage, stage_index);
        if (pipeline.UsesTable()) {
            // The module reads its flat record (SGPRs outside its packed mask) through the row's
            // flat entry, so set 0 has no per-draw user-data write at all.
            const u32 entry =
                Shader::AbiV2::TableFlatEntry(stage.sw_stage == Shader::SwStage::Vertex);
            ctx.table_address[entry] = flat_binding.address;
            ctx.table_size[entry] = flat_binding.size;
        } else {
            set_writes.resize(set_writes.size() + 1);
            buffer_infos.emplace_back(flat_binding.buffer, flat_binding.offset, flat_binding.size);
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = ShaderV2::UserDataBinding(stage_index),
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .pBufferInfo = &buffer_infos.back(),
            };
        }
    } else {
        // No record: no stage-A copy, no descriptor write, and the table's flat entry stays
        // {0, 0}. The reuse census still needs the stage's program and user-data hash.
        V2SetSkip::StageBegin(stage_index, stage.pgm_hash, flat);
        V2FlatStats::Report();
    }
    uses_dma |= stage.uses_dma;

    // A V# whose words live in a guest constant table is resolved at bind time (v2_bind_tables),
    // but the module also reads its V# word 1 at run time for an indexed access's stride
    // (spirv_memory.cpp BufferStride -> ConstantVar at AbiV2::ConstantTableBinding(root)). Bind
    // that stage's table range as the old SRT walker's flattened copy made the same word available.
    using TableRange = V2SetSkip::TableBindingMemo;
    // Only [0, table_count) is read; the run fills each new slot before it is counted.
    std::array<TableRange, Shader::NUM_USER_DATA_REGS> tables;
    u32 table_count = 0;
    for (const auto& resource : descriptors) {
        if (resource.kind != ShaderV2::DescriptorKind::StorageBuffer ||
            resource.table_mask == 0) {
            continue;
        }
        for (u32 i = 0; i < resource.dwords && i < resource.source.size(); ++i) {
            if ((resource.table_mask & (1u << i)) == 0) {
                continue;
            }
            const u32 root = resource.source[i];
            if (root >= tables.size()) {
                continue;
            }
            const u32 end = resource.table_offset[i] + u32(sizeof(u32));
            u32 slot = 0;
            while (slot < table_count && tables[slot].root != root) {
                ++slot;
            }
            if (slot == table_count) {
                tables[table_count++] = {root, end};
            } else {
                tables[slot].bytes = std::max(tables[slot].bytes, end);
            }
        }
    }

    if (descriptors.empty()) {
        if (V2SetSkip::SkipEnabled()) {
            V2SetSkip::CaptureStage(stage_index, flat_bound,
                                    std::span<const TableRange>(tables.data(), table_count),
                                    image_infos.data(), image_begin,
                                    image_infos.size() - image_begin, buffer_infos.data(),
                                    buffer_begin, buffer_infos.size() - buffer_begin, write_begin,
                                    set_writes.size() - write_begin, stage.uses_dma,
                                    u64(std::bit_cast<u32>(ctx.sampler_lod_bias)),
                                    ForceAnisoWanted(), Regs().ta_bc_base.Address<VAddr>());
        }
        return;
    }
    // The module's own sampled images and samplers: rebuild each sharp from the stage's
    // flattened user data (the same record the SSBO carries) and bind it at its Plan slot.
    image_infos.reserve(image_infos.size() + descriptors.size());
    set_writes.resize(set_writes.size() + descriptors.size() + table_count);
    for (u32 i = 0; i < table_count; ++i) {
        BB_SECTION(V2Table);
        const u32 root = tables[i].root;
        const u32 bytes = (tables[i].bytes + 3u) & ~3u;
        VAddr address = 0;
        if (root + 1 < flat.size()) {
            address = (VAddr(flat[root]) | (VAddr(flat[root + 1]) << 32)) & 0xFFFFFFFFFFFFull;
        }
        // The old path's SRT walker copies the table words the draw saw into the flat buffer;
        // binding the live guest range would let the GPU read a later draw's rewrite. The copy
        // goes straight into the stream ring: Snapshot fills every word, so no intermediate
        // zeroed buffer (two passes over the table) is needed.
        if (StreamStats()) {
            BbStats::v2_table_bytes.fetch_add(bytes, std::memory_order_relaxed);
            BbStats::v2_table_copies.fetch_add(1, std::memory_order_relaxed);
        }
        auto& table_stream = buffer_cache.GetStreamBuffer();
        const auto [mapped, table_stream_offset] =
            table_stream.Map(bytes, instance.StorageMinAlignment());
        ASSERT_MSG(mapped != nullptr, "v2 table: no room in the stream buffer");
        V2BindTables::Snapshot(address, bytes,
                               std::span<u32>{reinterpret_cast<u32*>(mapped),
                                              bytes / sizeof(u32)});
        table_stream.Commit();
        ctx.constant_table_infos.emplace_back(table_stream.Handle(), table_stream_offset, bytes);
        set_writes[write_index++] = vk::WriteDescriptorSet{
            .dstBinding = Shader::AbiV2::ConstantTableBinding(
                stage_index == u32(Shader::SwStage::Vertex), root),
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &ctx.constant_table_infos.back(),
        };
    }
    // BB_V2_BINDLESS: the dense ordinal of each sampled image and sampler in the plan, the same
    // ordinal the module's set-1 array access uses (BindlessOrdinal in spirv_resource.cpp). A
    // storage image or another kind does not count. The pipeline's layout refuses no slot.
    u32 bindless_image = 0;
    u32 bindless_sampler = 0;
    BB_V2_COST_SCOPE(Resources);
    for (const auto& resource : descriptors) {
        if (resource.kind == ShaderV2::DescriptorKind::Constants) {
            BB_V2_COST_SCOPE(Tables);
            if (V2SetSkip::CensusEnabled()) {
                V2SetSkip::NoteOther(stage_index, V2SetSkip::SlotKind::Constants,
                                     resource.binding);
            }
            // The snapshot and the copy per draw were outside every section (the tables of the
            // V# path were not): BB_SECTIONS showed ~1.2 us per draw unaccounted in v2 bind.
            BB_SECTION(V2Table);
            // S_LOAD through a constant table: the pointer is the user-data SGPR pair at
            // `source[0]`, the module reads at the SMRD offsets from it (the plan traced them,
            // so the extent is known). The copy is the old SRT walker's snapshot at draw time;
            // a live guest range would change under a later draw's rewrite.
            const u32 root = resource.source[0];
            VAddr address = 0;
            if (root + 1 < flat.size()) {
                address = VAddr(flat[root]) | (VAddr(flat[root + 1]) << 32);
            }
            // The plan's offsets are dword aligned; the round keeps Copy and the snapshot the
            // same size if a traced offset ever is not.
            const u32 table_size =
                (resource.immediate[0] + u32(resource.dwords) * sizeof(u32) + 3u) & ~3u;
            // The vertex program's camera may be a matrix in this table (motion plan).
            if (address != 0 && stage.sw_stage == Shader::SwStage::Vertex &&
                pipeline.V2MotionPlan(u32(Shader::SwStage::Vertex)) != nullptr) {
                NoteV2Motion(pipeline, stage, resource, address, table_size, 0, true);
            }
            // BB_SHADER_V2_TABLE_LIVE (experiment): bind the range the way the old path reads
            // it, through the buffer cache, so a GPU writer (compute, DMA) in this command buffer
            // is visible, instead of the CPU snapshot taken here.
            static const bool table_live = bb_env_on("BB_SHADER_V2_TABLE_LIVE") != 0;
            if (table_live && address != 0) {
                const u64 alignment = instance.StorageMinAlignment();
                const auto [live_buffer, live_offset] =
                    buffer_cache.ObtainBuffer(address, table_size, false, false);
                if (live_buffer != nullptr && live_offset % alignment == 0) {
                    // The descriptor starts exactly at the table, as the module expects.
                    buffer_infos.emplace_back(
                        live_buffer->Handle(), live_offset,
                        std::min<u64>(table_size, live_buffer->SizeBytes() - live_offset));
                    ctx.bound_buffers.emplace_back(live_buffer, live_offset, table_size, false,
                                                   address);
                    ctx.needs_barrier |=
                        runtime.IsBufferAccessed(live_buffer, live_offset, table_size, false) ||
                        runtime.PagedReadNeedsBarrier(address, table_size);
                    set_writes[write_index++] = vk::WriteDescriptorSet{
                        .dstBinding = resource.binding,
                        .dstArrayElement = 0,
                        .descriptorCount = 1,
                        .descriptorType = vk::DescriptorType::eStorageBuffer,
                        .pBufferInfo = &buffer_infos.back(),
                    };
                    static std::atomic<u32> live_notes{0};
                    if (live_notes.fetch_add(1, std::memory_order_relaxed) < 8) {
                        std::printf("V2 table live: %#llx+%u gpu-mod %d offset %llu\n",
                                    (unsigned long long)address, table_size,
                                    int(buffer_cache.IsRegionGpuModified(address, table_size)),
                                    (unsigned long long)live_offset);
                    }
                    continue;
                }
                if (live_buffer != nullptr) {
                    // The module reads table-relative offsets from the descriptor start, which
                    // must be storage-aligned: copy the live range into the stream buffer in
                    // command order (renaming); the copy carries whatever the GPU wrote before
                    // this draw.
                    auto& live_stream = buffer_cache.GetStreamBuffer();
                    if (const auto dst = live_stream.Reserve(table_size, alignment)) {
                        const vk::BufferCopy copy{.srcOffset = live_offset, .dstOffset = *dst,
                                                  .size = table_size};
                        runtime.CopyBuffer(live_buffer, &live_stream, std::span{&copy, 1});
                        buffer_infos.emplace_back(live_stream.Handle(), *dst, table_size);
                        set_writes[write_index++] = vk::WriteDescriptorSet{
                            .dstBinding = resource.binding,
                            .dstArrayElement = 0,
                            .descriptorCount = 1,
                            .descriptorType = vk::DescriptorType::eStorageBuffer,
                            .pBufferInfo = &buffer_infos.back(),
                        };
                        continue;
                    }
                }
            }
            if (StreamStats()) {
                BbStats::v2_table_bytes.fetch_add(table_size, std::memory_order_relaxed);
                BbStats::v2_table_copies.fetch_add(1, std::memory_order_relaxed);
            }
            auto& stream = buffer_cache.GetStreamBuffer();
            const auto [mapped, stream_offset] =
                stream.Map(table_size, instance.StorageMinAlignment());
            ASSERT_MSG(mapped != nullptr, "v2 table: no room in the stream buffer");
            V2BindTables::Snapshot(address, table_size,
                                   std::span<u32>{reinterpret_cast<u32*>(mapped),
                                                  table_size / sizeof(u32)});
            stream.Commit();
            buffer_infos.emplace_back(stream.Handle(), stream_offset, table_size);
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .pBufferInfo = &buffer_infos.back(),
            };
            continue;
        }
        if (resource.kind == ShaderV2::DescriptorKind::GdsBuffer) {
            if (V2SetSkip::CensusEnabled()) {
                V2SetSkip::NoteOther(stage_index, V2SetSkip::SlotKind::Gds, resource.binding);
            }
            // The 64 KiB GDS window: append/consume index it from M0 without a V# base.
            BindV2GdsBuffer(resource, write_index, ctx);
            continue;
        }
        if (resource.kind == ShaderV2::DescriptorKind::StorageBuffer) {
            if (stage.hw_stage == Shader::HwStage::Compute) {
                // A dispatch's V# may be written; the compute slice tracks it like the old
                // compute path. The draw slice owns the read-only ring/BufferCache choice.
                BindV2ComputeBuffer(stage, flat, resource, write_index, ctx);
            } else {
                BB_SECTION(V2Buffer);
                BB_V2_COST_SCOPE(Buffers);
                BindV2Buffer(pipeline, stage, flat, resource, write_index, prepared, ctx);
            }
            continue;
        }
        BB_SECTION(V2Image);
        BB_V2_COST_SCOPE(Images);
        // Every word of the kind's sharp is written below (the plan fixes dwords at 8 for an
        // image, 4 for a sampler), so the array needs no zero fill on the hot path.
        std::array<u32, 8> dwords;
        // Table words (a V#/T#/S# in guest memory) are read through the user-data pointer as
        // the old SRT walker read them; the other words come from the flattened user data or
        // the immediate bits.
        bool readable = false;
        {
            BB_SECTION(V2Resolve);
            readable = resource.table_mask != 0 ? V2BindTables::Resolve(resource, flat, dwords)
                                                : ResolveFlat(resource, flat, dwords);
        }
        const bool depth = (resource.usage & u32(GcnV2::Plan::UsageCompare)) != 0;
        // The compute gate's store-only image: a storage image whose format comes from the guest
        // T# view (the module declares none). Atomics and sampled uses stay on the other kinds.
        const bool storage = resource.kind == ShaderV2::DescriptorKind::StorageImage;
        if (V2SetSkip::CensusEnabled() || V2SetSkip::SkipEnabled()) {
            const auto kind = resource.kind == ShaderV2::DescriptorKind::Sampler
                                  ? V2SetSkip::SlotKind::Sampler
                                  : storage ? V2SetSkip::SlotKind::StorageImage
                                            : V2SetSkip::SlotKind::Image;
            V2SetSkip::NoteDescriptor(
                stage_index, kind, resource.binding, readable,
                std::span<const u32>{dwords.data(), std::min<u32>(resource.dwords, 8)},
                resource.table_mask != 0, 0);
        }
        const vk::ImageLayout null_layout =
            storage ? vk::ImageLayout::eGeneral : vk::ImageLayout::eShaderReadOnlyOptimal;
        const vk::DescriptorType image_type =
            storage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
        if (resource.kind == ShaderV2::DescriptorKind::Sampler) {
            Gcn::Sampler sharp{};
            std::memcpy(&sharp, dwords.data(),
                        std::min(sizeof(sharp), size_t(resource.dwords) * sizeof(u32)));
            vk::Sampler sampler{};
            if (readable) {
                const bool surface_uv = resource.surface_uv || !UpscalerHints::SmartMipBias();
                const auto choice = V2BindImage::PrepareSampler(
                    resource.usage, resource.sampler_edits, sharp, depth, ctx.sampler_lod_bias,
                    surface_uv);
                if (ctx.sampler_lod_bias != 0.0f) {
                    UpscalerHints::NoteSampler(choice.extra_lod_bias != 0.0f);
                }
                sharp = choice.sharp;
                if (V2SetSkip::SkipEnabled()) {
                    // Before ForceAnisotropy: the replay redoes it, so a runtime BB_ANISO
                    // toggle cannot leave a stale sampler key behind.
                    V2SetSkip::NoteSamplerUse(stage_index, sharp, depth, choice.extra_lod_bias);
                }
                if (ForceAnisoWanted()) {
                    ForceAnisotropy(sharp, depth, ctx);
                }
                sampler = texture_cache.GetSampler(sharp, Regs().ta_bc_base, depth,
                                                   choice.extra_lod_bias);
            }
            image_infos.emplace_back(sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
            if (Verify2RecordViews()) {
                ctx.NoteSampledSampler(sampler, sharp, resource.binding, depth);
            }
            if (resource.bindless) {
                const u32 index = readable
                                      ? Bindless::AcquireSampler(u64(static_cast<VkSampler>(sampler)),
                                                                 sampler)
                                      : 0;
                ctx.bindless_push.sampler[bindless_sampler] =
                    index == Bindless::InvalidIndex ? 0 : index;
                ++bindless_sampler;
                continue;
            }
            ++bindless_sampler;
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eSampler,
                .pImageInfo = &image_infos.back(),
            };
            continue;
        }
        Gcn::Image sharp{};
        std::memcpy(&sharp, dwords.data(), sizeof(sharp));
        if (!readable) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, null_layout);
            if (V2SetSkip::SkipEnabled()) {
                V2SetSkip::NoteImageUse(stage_index, {}, nullptr, 0, 0, 0, {}, false);
            }
            if (Verify2RecordViews()) {
                ctx.NoteSampledView({}, VK_NULL_HANDLE, null_layout,
                                nullptr);
            }
            if (resource.bindless) {
                ctx.bindless_push.image[bindless_image] = 0;
                ++bindless_image;
                continue;
            }
            ++bindless_image;
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = image_type,
                .pImageInfo = &image_infos.back(),
            };
            continue;
        }
        Shader::ImageResource descriptor{};
        descriptor.is_depth = depth && !storage;
        descriptor.is_written = storage;
        descriptor.is_array = (resource.usage & u32(GcnV2::Plan::UsageArray)) != 0;
        // The native image, not a reduced scene proxy: the v2 module's view is the T# itself
        // and has no proxy-aware coordinate path.
        descriptor.needs_native = true;
        // A sharp that names no image (the old BindTextures' null descriptor: address 0, format
        // 0, unknown format or unmapped) is bound as a null view; ImageInfo would assert on the
        // zero format. The draw samples nothing either way.
        if (sharp.Address() == 0 || sharp.GetDataFmt() == Gcn::DataFormat::FormatInvalid ||
            !memory->IsValidGpuMapping(sharp.Address(), 0) ||
            !IsKnownFormat(sharp.GetDataFmt(), sharp.GetNumberFmt())) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, null_layout);
            if (V2SetSkip::SkipEnabled()) {
                // Keep the address: the mapping can appear between two draws without a word
                // change, and then the full path would bind a real image.
                V2SetSkip::NoteImageUse(stage_index, {}, nullptr, sharp.Address(), 0, 0, {}, false);
            }
            if (Verify2RecordViews()) {
                ctx.NoteSampledView({}, VK_NULL_HANDLE, null_layout,
                                nullptr);
            }
            if (resource.bindless) {
                ctx.bindless_push.image[bindless_image] = 0;
                ++bindless_image;
                continue;
            }
            ++bindless_image;
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = image_type,
                .pImageInfo = &image_infos.back(),
            };
            continue;
        }
        if (BbGnmObjects::Enabled()) {
            BbGnmObjects::CountTsharp(sharp.Address(), u32(sharp.GetDataFmt()), u32(sharp.width),
                                      u32(sharp.height), sharp.NumLevels());
        }
        const bool memo_enabled = !BbToggle::Disabled(BbToggle::TextureBindingMemo);
        const u32 image_flags = u32(descriptor.is_depth) | (u32(descriptor.is_array) << 1);
        const std::array<u64, 4> sharp_key = SharpKey(sharp);
        auto& image_memo = ImageMemoSlot(sharp_key, image_flags);
        // The T# words are compared against the memo in place: no 32-byte copy per descriptor,
        // the memo gets its copy only when it is refreshed. The range generation is checked
        // last, so a different T# hashing to the same slot does not pay the granule walk.
        bool from_memo =
            memo_enabled && !storage && image_memo.valid && image_memo.flags == image_flags &&
            SameKey(image_memo.sharp, sharp_key) &&
            image_memo.generation ==
                texture_cache.RangeGeneration(image_memo.desc.info.guest_address,
                                              image_memo.desc.info.guest_size);
        VideoCore::ImageId image_id{};
        const VideoCore::TextureCache::ImageDesc* desc = nullptr;
        bool desc_stable = false;
        VideoCore::TextureCache::ViewMemo* entry_view_memo = nullptr;
        const auto resolve = [&] {
            auto& entry = CachedImageDescEntry(sharp, descriptor);
            // The old path's memo: a T# of this program that resolved to the same image while no
            // image was registered or unregistered skips FindImage and FindView. The v2 binder
            // went straight to the cache on every draw; both memos are keyed by the T# the entry
            // holds.
            const VAddr memo_address = entry.desc.info.guest_address;
            const u64 memo_size = entry.desc.info.guest_size;
            const u64 memo_generation = texture_cache.RangeGeneration(memo_address, memo_size);
            const bool memoized = memo_enabled && entry.found_generation == memo_generation;
            VideoCore::ImageId resolved =
                memoized ? entry.found_id : texture_cache.FindImage(entry.desc);
            // The generation after FindImage: a change in between makes the desc uncacheable.
            const u64 after_generation =
                memoized ? memo_generation
                         : texture_cache.RangeGeneration(memo_address, memo_size);
            desc_stable = memoized || memo_generation == after_generation;
            if (!memoized && desc_stable) {
                entry.found_generation = memo_generation;
                entry.found_id = resolved;
                // The old path's memo reads found_desc, not desc: keep the shared entry's contract.
                entry.found_desc = entry.desc;
                entry.view_memo = {};
            }
            if (memoized) {
                // FindImage's access tick (the LRU stale heuristic) is skipped with the lookup.
                texture_cache.MarkFound(entry.found_id);
                // The entry's view memo is the same kind the old path passes to FindTexture; a
                // miss of this binder's own image memo still reuses the view.
                entry_view_memo = &entry.view_memo;
            }
            // FindImage corrects a desc (a view into a larger image, the texture-quality levels)
            // before it is stored; on a hit the corrected copy must be used, not the raw T# desc.
            desc = &(memoized ? entry.found_desc : entry.desc);
            return resolved;
        };
        if (from_memo) {
            image_id = image_memo.raw_image_id;
            // FindImage's access tick: the memo skips the lookup, not the LRU stake (a texture
            // read every frame must not look idle to the collector/overlap resolver).
            texture_cache.MarkFound(image_id);
            desc = &image_memo.desc;
        } else {
            image_id = resolve();
        }
        // The same bookkeeping as BindTextures: an image sampled by this draw is marked bound,
        // so a color attachment of the same draw picks the feedback-loop layout and a reduced
        // pass leaves the image alone; a stencil image is read through its associated depth
        // image.
        const auto associate = [&](VideoCore::ImageId id) {
            if (const auto depth_image_id =
                    texture_cache.GetAssociatedDepth(texture_cache.GetImage(id))) {
                return depth_image_id;
            }
            return id;
        };
        VideoCore::ImageId raw_image_id = image_id;
        image_id = associate(raw_image_id);
        if (from_memo && image_id != image_memo.bound_image_id) {
            // The stencil's depth partner changed: the remembered view may not fit.
            from_memo = false;
            raw_image_id = resolve();
            image_id = associate(raw_image_id);
        }
        auto& image = texture_cache.GetImage(image_id);
        if (image.binding.is_bound) {
            image.binding.force_general |= descriptor.is_written;
        }
        image.binding.is_bound = 1u;
        ctx.bound_images.emplace_back(image_id);
        VideoCore::TextureCache::ViewMemo view_memo{};
        const bool reuse_view =
            from_memo && !storage && image.resident_level == 0 && image_memo.view.view_id &&
            image_memo.view.image_id == image_id && image_memo.view.backing == image.backing &&
            texture_cache.IsUpToDate(image_id);
        auto* find_memo = entry_view_memo ? entry_view_memo : &view_memo;
        auto& view = reuse_view ? texture_cache.GetImageView(image_memo.view.view_id)
                                : texture_cache.FindTexture(image_id, *desc, find_memo, true);
        if (!reuse_view && find_memo != &view_memo) {
            // The entry keeps its memo for the next miss; the image memo below needs its own
            // copy (the entry can be reused for another T# before this one is bound again).
            view_memo = *find_memo;
        }
        const bool prompts_active = prompts->Active();
        if (image.MaybePromptIcon() && prompts_active) {
            image.prompt_icon = u8(
                BbPrompts::IconOf(reinterpret_cast<const void*>(image.info.guest_address), 1024));
        }
        const auto choice = V2BindImage::ResolveImageSlot<vk::ImageView, vk::ImageLayout>(
            storage, prompts_active, image.prompt_atlas, image.prompt_icon,
            vk::ImageLayout::eShaderReadOnlyOptimal,
            [&] {
                const vk::ImageView atlas = prompts->AtlasView(runtime, image, desc->view_info);
                if (atlas) {
                    image.usage.texture = 1u;
                }
                return atlas;
            },
            [&] {
                const vk::ImageView icon = prompts->View(image.prompt_icon, desc->view_info);
                if (icon) {
                    image.usage.texture = 1u;
                }
                return icon;
            },
            [&] {
                ctx.needs_barrier |= TransitSampled(image, *desc, image.binding, storage);
                image.usage.texture |= !storage;
                image.usage.storage |= storage;
                if (desc_stable && !storage && image.resident_level == 0 && view_memo.view_id) {
                    // After FindTexture: a fresh view or an upload there may bump the range
                    // generation (a full memo hit does not enter this block, its generation was
                    // just checked).
                    const u64 generation = texture_cache.RangeGeneration(desc->info.guest_address,
                                                                         desc->info.guest_size);
                    image_memo = {sharp_key, image_flags, *desc, raw_image_id, image_id, view_memo,
                                  generation, true};
                }
                return std::pair<vk::ImageView, vk::ImageLayout>{*view.image_view,
                                                                 image.GetStateLayout()};
            },
            [&](vk::ImageView& v, vk::ImageLayout& l) {
                return inf_taa_fsr->Enabled() &&
                       inf_taa_fsr->RedirectSampled(image_id, view.info, v, l);
            },
            [&](vk::ImageView& v, vk::ImageLayout& l) {
                return upscaler->Enabled() &&
                       upscaler->RedirectSampled(image_id, view.info, v, l);
            });
        image_infos.emplace_back(VK_NULL_HANDLE, choice.view, choice.layout);
        if (V2SetSkip::SkipEnabled()) {
            // The image memo holds the T# range generation this bind validated (after
            // FindTexture, an upload or a new view would have bumped it). A bind that could not
            // stake the memo, or one redirected to a host prompt/upscaler view, has no value the
            // next draw could check without re-running the binder: no reuse for the stage.
            const bool trackable =
                !choice.overridden && image_memo.valid && image_memo.flags == image_flags &&
                image.resident_level == 0 && SameKey(image_memo.sharp, sharp_key);
            // A stencil T# resolves through its associated depth image; that association can
            // change without the T# words or the raw range generation changing, so such a stage
            // is not reused (the full path re-associates on every draw).
            if (trackable && raw_image_id == image_id) {
                V2SetSkip::NoteImageUse(stage_index, image_id, image.backing,
                                        desc->info.guest_address, desc->info.guest_size,
                                        image_memo.generation, desc->view_info.range, true);
            } else {
                V2SetSkip::MarkStageUnreusable(stage_index);
            }
        }
        if (Verify2RecordViews()) {
            ctx.NoteSampledView(image_id, choice.view, choice.layout, &image);
        }
        if (resource.bindless) {
            // The element names the layout the image is in right now. A layout change takes
            // another element (Bindless::AcquireImage keys on view and layout): the descriptor
            // of an element a recorded command still names is never rewritten.
            const auto kind = Shader::AbiV2::BindlessKind(
                (resource.usage & u32(GcnV2::Plan::UsageArray)) != 0,
                (resource.usage & u32(GcnV2::Plan::UsageCompare)) != 0);
            const VideoCore::ImageViewId bound_view_id =
                reuse_view ? image_memo.view.view_id : view_memo.view_id;
            bool created = false;
            const u32 index =
                choice.overridden
                    ? Bindless::AcquireExternalImage(kind, choice.view, choice.layout, &created)
                    : Bindless::AcquireImage(kind, u64(bound_view_id.index) + 1, choice.view,
                                             choice.layout, &created);
            ctx.bindless_descriptor_written |= created;
            ctx.bindless_push.image[bindless_image] =
                index == Bindless::InvalidIndex ? 0 : index;
            ++bindless_image;
            continue;
        }
        ++bindless_image;
        set_writes[write_index++] = vk::WriteDescriptorSet{
            .dstBinding = resource.binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = image_type,
            .pImageInfo = &image_infos.back(),
        };
    }
    // The vector was sized for one write per descriptor; the bindless ones wrote an index into
    // the push block instead, so the unused tail goes (the record phase would push it as a
    // zero-descriptor write).
    set_writes.resize(write_index);
    if (V2SetSkip::SkipEnabled()) {
        V2SetSkip::CaptureStage(stage_index, flat_bound,
                                std::span<const TableRange>(tables.data(), table_count),
                                image_infos.data(), image_begin,
                                image_infos.size() - image_begin, buffer_infos.data(),
                                buffer_begin, buffer_infos.size() - buffer_begin, write_begin,
                                set_writes.size() - write_begin, stage.uses_dma,
                                u64(std::bit_cast<u32>(ctx.sampler_lod_bias)), ForceAnisoWanted(),
                                Regs().ta_bc_base.Address<VAddr>());
    }
}

} // namespace Vulkan
