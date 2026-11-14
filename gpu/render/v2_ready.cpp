// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: GPU-side "ready" draw state manager (BB_V2_READY).
#include "render/v2_ready.h"
#include "render/v2_ready_ce.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "buffers/buffer.h"
#include "buffers/buffer_cache.h"
#include "common/assert.h"
#include "render/bindless.h"
#include "render/pipeline.h"
#include "render/pass_pool.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "shader/abi_v2/ready.h"
#include "shader/profile.h"
#include "vulkan/instance.h"
#include "vulkan/staging_pool.h"

namespace Vulkan::V2Ready {

namespace {

using namespace Shader::AbiV2;

static_assert((u64{1} << (36 - ReadyCeChunkShift)) == ReadyCeChunkCount);
static_assert((Shader::PageTableSpan >> ReadyCeChunkShift) == ReadyCeChunkCount);

struct State {
    const Instance* instance = nullptr;
    Scheduler* scheduler = nullptr;
    Runtime* runtime = nullptr;
    VideoCore::BufferCache* buffer_cache = nullptr;

    vk::UniqueDescriptorSetLayout empty_set0_layout;
    vk::UniqueDescriptorSetLayout layout;
    vk::UniquePipelineLayout pipeline_layout;
    vk::UniqueDescriptorPool pool;
    vk::DescriptorSet set{};

    std::unique_ptr<VideoCore::Buffer> image_table_buffer;
    std::unique_ptr<VideoCore::Buffer> sampler_table_buffer;
    std::unique_ptr<VideoCore::Buffer> control_buffer;
    vk::DeviceAddress zero_bda = 0;

    std::mutex mutex;
    u32 current_epoch = 1;
    std::atomic<u64> warmup_epoch{1};
    bool dirty_any = false;
    bool epoch_dirty = false;

    std::vector<ReadyImageEntry> shadow_images;
    std::vector<ReadySamplerEntry> shadow_samplers;
    std::vector<VideoCore::ImageId> image_tags;
    std::unordered_map<u32, std::unordered_set<u32>> image_refs;
    std::unordered_set<u64> unready_programs;
    std::vector<u8> dirty_image_buckets;
    std::vector<u8> dirty_sampler_buckets;
    std::array<u8, ReadyImageSets> image_bucket_rr{};
    std::array<u8, ReadySamplerSets> sampler_bucket_rr{};

    // Stage-5 runtime tracking:
    std::atomic<bool> bound_this_pass{false};
    CeTracker ce;
    std::mutex modified_mutex;
    std::unordered_set<u32> written_targets;
    std::unordered_set<u32> modified_images;

    bool ready = false;
};

State* state = nullptr;

std::atomic<u64> stat_selections_ready{0};
std::atomic<u64> stat_selections_fallback{0};
std::atomic<u64> stat_draws_ready{0};
std::atomic<u64> stat_draws_fallback{0};
std::atomic<u64> stat_misses{0};
std::mutex reason_mutex;
std::map<std::string, u64> fallback_reasons;

void EnsureEpochLocked(State& s) {
    const u32 epoch = u32(Bindless::ReleaseEpoch()) + 1u;
    if (epoch == s.current_epoch) {
        return;
    }
    s.current_epoch = epoch;
    s.warmup_epoch.fetch_add(1, std::memory_order_release);
    std::fill(s.shadow_images.begin(), s.shadow_images.end(), ReadyImageEntry{});
    std::fill(s.shadow_samplers.begin(), s.shadow_samplers.end(), ReadySamplerEntry{});
    std::fill(s.image_tags.begin(), s.image_tags.end(), VideoCore::ImageId{});
    s.image_refs.clear();
    std::fill(s.dirty_image_buckets.begin(), s.dirty_image_buckets.end(), u8{1});
    std::fill(s.dirty_sampler_buckets.begin(), s.dirty_sampler_buckets.end(), u8{1});
    s.image_bucket_rr.fill(0);
    s.sampler_bucket_rr.fill(0);
    s.dirty_any = true;
    s.epoch_dirty = true;
}

void TagImageLocked(State& s, u32 slot, VideoCore::ImageId image_id) {
    if (const auto old = s.image_tags[slot]; old) {
        auto it = s.image_refs.find(old.index);
        if (it != s.image_refs.end()) {
            it->second.erase(slot);
            if (it->second.empty()) {
                s.image_refs.erase(it);
            }
        }
    }
    s.image_tags[slot] = image_id;
    if (image_id) {
        s.image_refs[image_id.index].insert(slot);
    }
}

} // namespace

void Initialize(const Instance& instance, Scheduler& scheduler, Runtime& runtime,
                VideoCore::BufferCache& buffer_cache) {
    if (state != nullptr) {
        return;
    }
    if (!ShaderV2::ReadyWanted()) {
        return;
    }
    const char* jitter = bb_env("BB_INF_TAA_JITTER");
    if (jitter && (std::strcmp(jitter, "game") == 0 || std::strtoul(jitter, nullptr, 0) == 5)) {
        // This mode observes camera buffers on stage A; Ready does not enumerate them.
        std::printf("V2 ready: disabled (game jitter requires the camera probe)\n");
        return;
    }
    if (PassPool::WorkerEnabled()) {
        std::printf("V2 ready: disabled (pass workers require global-read admission)\n");
        return;
    }
    if (!instance.SupportsBufferDeviceAddress() || !instance.IsShaderInt64Supported()) {
        std::printf("V2 ready: disabled (buffer device addresses or shader int64 unavailable)\n");
        return;
    }
    if (!VideoCore::BufferCache::LayerPagedActive() ||
        buffer_cache.GetBdaPageTableBuffer() == nullptr) {
        std::printf("V2 ready: disabled (paged BDA page table unavailable)\n");
        return;
    }
    if (instance.MaxPushConstants() < sizeof(ReadyPushData)) {
        std::printf("V2 ready: disabled (maxPushConstantsSize %u < %zu)\n",
                    instance.MaxPushConstants(), sizeof(ReadyPushData));
        return;
    }

    auto created = std::make_unique<State>();
    created->instance = &instance;
    created->scheduler = &scheduler;
    created->runtime = &runtime;
    created->buffer_cache = &buffer_cache;

    VideoCore::Buffer* zero_buf = buffer_cache.GetOrCreateReadyZeroBuffer();
    VideoCore::Buffer* pt_buf = buffer_cache.GetBdaPageTableBuffer();
    if (zero_buf == nullptr || !zero_buf->Valid() || pt_buf == nullptr || !pt_buf->Valid()) {
        std::printf("V2 ready: disabled (page table or zero buffer unavailable)\n");
        return;
    }
    created->zero_bda = zero_buf->BufferDeviceAddress();

    const vk::Device device = instance.GetDevice();
    {
        auto [res, empty] = device.createDescriptorSetLayoutUnique({});
        ASSERT_MSG(res == vk::Result::eSuccess, "V2 ready: empty set 0 layout: {}",
                   vk::to_string(res));
        created->empty_set0_layout = std::move(empty);
    }

    const vk::ShaderStageFlags ready_stages =
        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
    const std::array<vk::DescriptorSetLayoutBinding, 4> bindings{{
        {.binding = ReadyPageTableBinding,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .descriptorCount = 1,
         .stageFlags = ready_stages},
        {.binding = ReadyImageTableBinding,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .descriptorCount = 1,
         .stageFlags = ready_stages},
        {.binding = ReadySamplerTableBinding,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .descriptorCount = 1,
         .stageFlags = ready_stages},
        {.binding = ReadyControlBinding,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .descriptorCount = 1,
         .stageFlags = ready_stages},
    }};
    {
        auto [res, layout] = device.createDescriptorSetLayoutUnique({
            .bindingCount = static_cast<u32>(bindings.size()),
            .pBindings = bindings.data(),
        });
        ASSERT_MSG(res == vk::Result::eSuccess, "V2 ready: set 2 layout: {}", vk::to_string(res));
        created->layout = std::move(layout);
    }

    const std::array<vk::DescriptorSetLayout, 3> set_layouts{
        *created->empty_set0_layout,
        Bindless::Available() ? Bindless::Layout() : *created->empty_set0_layout,
        *created->layout,
    };
    const vk::PushConstantRange push_range{
        .stageFlags = AllGraphicsStageBits,
        .offset = 0,
        .size = static_cast<u32>(sizeof(ReadyPushData)),
    };
    {
        auto [res, pipe_layout] = device.createPipelineLayoutUnique({
            .setLayoutCount = static_cast<u32>(set_layouts.size()),
            .pSetLayouts = set_layouts.data(),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &push_range,
        });
        ASSERT_MSG(res == vk::Result::eSuccess, "V2 ready: pipeline layout: {}",
                   vk::to_string(res));
        created->pipeline_layout = std::move(pipe_layout);
    }

    const vk::DescriptorPoolSize pool_size{
        .type = vk::DescriptorType::eStorageBuffer,
        .descriptorCount = 4,
    };
    {
        auto [res, pool] = device.createDescriptorPoolUnique({
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_size,
        });
        ASSERT_MSG(res == vk::Result::eSuccess, "V2 ready: descriptor pool: {}",
                   vk::to_string(res));
        created->pool = std::move(pool);
    }
    {
        const vk::DescriptorSetLayout set_layout = *created->layout;
        auto [res, sets] = device.allocateDescriptorSets({
            .descriptorPool = *created->pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &set_layout,
        });
        ASSERT_MSG(res == vk::Result::eSuccess && sets.size() == 1,
                   "V2 ready: allocate descriptor set: {}", vk::to_string(res));
        created->set = sets[0];
    }

    const u64 image_bytes = u64(ReadyImageCapacity) * sizeof(ReadyImageEntry);
    const u64 sampler_bytes = u64(ReadySamplerCapacity) * sizeof(ReadySamplerEntry);
    created->image_table_buffer = std::make_unique<VideoCore::Buffer>(
        instance, 0, image_bytes, VideoCore::MemoryType::DeviceLocal, "v2 ready images");
    created->sampler_table_buffer = std::make_unique<VideoCore::Buffer>(
        instance, 0, sampler_bytes, VideoCore::MemoryType::DeviceLocal, "v2 ready samplers");
    created->control_buffer = std::make_unique<VideoCore::Buffer>(
        instance, 0, 256u, VideoCore::MemoryType::HostCached, "v2 ready control");
    if (!created->image_table_buffer->Valid() || !created->sampler_table_buffer->Valid() ||
        !created->control_buffer->Valid()) {
        std::printf("V2 ready: disabled (table buffer allocation failed)\n");
        return;
    }

    const std::array<vk::DescriptorBufferInfo, 4> buf_infos{{
        {.buffer = pt_buf->Handle(), .offset = 0, .range = pt_buf->SizeBytes() / 2},
        {.buffer = created->image_table_buffer->Handle(), .offset = 0, .range = image_bytes},
        {.buffer = created->sampler_table_buffer->Handle(), .offset = 0, .range = sampler_bytes},
        {.buffer = created->control_buffer->Handle(),
         .offset = 0,
         .range = sizeof(ReadyControlBuffer)},
    }};
    std::array<vk::WriteDescriptorSet, 4> writes{};
    for (u32 i = 0; i < 4; ++i) {
        writes[i] = vk::WriteDescriptorSet{
            .dstSet = created->set,
            .dstBinding = i,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &buf_infos[i],
        };
    }
    device.updateDescriptorSets(writes, {});

    // Zero-initialize tables and publish initial control block in GPU stream order.
    runtime.FillBuffer(created->image_table_buffer.get(), 0, image_bytes, 0u);
    runtime.FillBuffer(created->sampler_table_buffer.get(), 0, sampler_bytes, 0u);
    runtime.FillBuffer(created->control_buffer.get(), 0, 256u, 0u);
    ReadyControlBuffer ctrl{};
    ctrl.epoch = u32(Bindless::ReleaseEpoch()) + 1u;
    ctrl.zero_bda_lo = u32(created->zero_bda & 0xFFFFFFFFull);
    ctrl.zero_bda_hi = u32(created->zero_bda >> 32);
    created->current_epoch = ctrl.epoch;
    runtime.UpdateBuffer(created->control_buffer.get(), 0,
                         std::span<const u8>{reinterpret_cast<const u8*>(&ctrl), sizeof(ctrl)});

    created->shadow_images.resize(ReadyImageCapacity);
    created->shadow_samplers.resize(ReadySamplerCapacity);
    created->image_tags.resize(ReadyImageCapacity);
    created->dirty_image_buckets.assign(ReadyImageSets, 0);
    created->dirty_sampler_buckets.assign(ReadySamplerSets, 0);
    created->ready = true;
    state = created.release();

    static const bool atexit_reg = [] {
        std::atexit(PrintSummary);
        return true;
    }();
    (void)atexit_reg;

    std::printf("V2 ready: image table %ux%u (%llu KiB), sampler table %ux%u (%llu KiB), "
                "push %zu B, zero_bda %#llx\n",
                ReadyImageSets, ReadyImageWays, (unsigned long long)(image_bytes >> 10),
                ReadySamplerSets, ReadySamplerWays, (unsigned long long)(sampler_bytes >> 10),
                sizeof(ReadyPushData), (unsigned long long)state->zero_bda);
}

bool Available() noexcept {
    return state != nullptr && state->ready;
}

vk::DescriptorSetLayout Layout() noexcept {
    return Available() ? *state->layout : vk::DescriptorSetLayout{};
}

vk::DescriptorSetLayout EmptySet0Layout() noexcept {
    return Available() ? *state->empty_set0_layout : vk::DescriptorSetLayout{};
}

vk::PipelineLayout PipelineLayout() noexcept {
    return Available() ? *state->pipeline_layout : vk::PipelineLayout{};
}

vk::DescriptorSet Set() noexcept {
    return Available() ? state->set : vk::DescriptorSet{};
}

vk::DeviceAddress ZeroBda() noexcept {
    return Available() ? state->zero_bda : 0;
}

u32 CurrentEpoch() noexcept {
    if (!Available()) {
        return 0;
    }
    return u32(Bindless::ReleaseEpoch()) + 1u;
}

u64 WarmupEpoch() noexcept {
    if (!Available()) {
        return 0;
    }
    return state->warmup_epoch.load(std::memory_order_acquire);
}

void RegisterImage(const std::array<u32, 8>& tsharp, u32 spec_key, u32 bindless_index,
                   VideoCore::ImageId image_id, bool written_target) {
    if (!Available() || bindless_index == 0 ||
        ReadyIsNullTSharp(tsharp[0], tsharp[1], tsharp[3])) {
        return;
    }
    State& s = *state;
    const u32 h = ReadyHashTSharp(tsharp, spec_key);
    const u32 bucket = h & (ReadyImageSets - 1u);
    std::scoped_lock lock{s.mutex};
    EnsureEpochLocked(s);
    const u32 base = bucket * ReadyImageWays;
    u32 free_way = ReadyImageWays;
    for (u32 w = 0; w < ReadyImageWays; ++w) {
        auto& e = s.shadow_images[base + w];
        const bool alive = e.epoch == s.current_epoch && (e.flags & ReadyEntryValid) != 0;
        if (alive && e.spec_key == spec_key && e.tsharp == tsharp) {
            const u32 new_flags = ReadyEntryValid | (written_target ? ReadyEntryWrittenTarget : 0u);
            if (e.bindless_index == bindless_index && e.flags == new_flags &&
                s.image_tags[base + w] == image_id) {
                return;
            }
            e.bindless_index = bindless_index;
            e.flags = new_flags;
            TagImageLocked(s, base + w, image_id);
            s.dirty_image_buckets[bucket] = 1;
            s.dirty_any = true;
            return;
        }
        if (!alive && free_way == ReadyImageWays) {
            free_way = w;
        }
    }
    const u32 way = free_way < ReadyImageWays
                        ? free_way
                        : (u32(s.image_bucket_rr[bucket]++) & (ReadyImageWays - 1u));
    auto& dst = s.shadow_images[base + way];
    dst.tsharp = tsharp;
    dst.spec_key = spec_key;
    dst.bindless_index = bindless_index;
    dst.flags = ReadyEntryValid | (written_target ? ReadyEntryWrittenTarget : 0u);
    dst.epoch = s.current_epoch;
    TagImageLocked(s, base + way, image_id);
    s.dirty_image_buckets[bucket] = 1;
    s.dirty_any = true;
}

void RegisterSampler(const std::array<u32, 4>& ssharp, u32 spec_key, u32 bindless_index) {
    if (!Available() || bindless_index == 0) {
        return;
    }
    State& s = *state;
    const u32 h = ReadyHashSSharp(ssharp, spec_key);
    const u32 bucket = h & (ReadySamplerSets - 1u);
    std::scoped_lock lock{s.mutex};
    EnsureEpochLocked(s);
    const u32 base = bucket * ReadySamplerWays;
    u32 free_way = ReadySamplerWays;
    for (u32 w = 0; w < ReadySamplerWays; ++w) {
        auto& e = s.shadow_samplers[base + w];
        const bool alive = e.epoch == s.current_epoch && (e.flags & ReadyEntryValid) != 0;
        if (alive && e.spec_key == spec_key && e.ssharp == ssharp) {
            if (e.bindless_index == bindless_index) {
                return;
            }
            e.bindless_index = bindless_index;
            s.dirty_sampler_buckets[bucket] = 1;
            s.dirty_any = true;
            return;
        }
        if (!alive && free_way == ReadySamplerWays) {
            free_way = w;
        }
    }
    const u32 way = free_way < ReadySamplerWays
                        ? free_way
                        : (u32(s.sampler_bucket_rr[bucket]++) & (ReadySamplerWays - 1u));
    auto& dst = s.shadow_samplers[base + way];
    dst.ssharp = ssharp;
    dst.spec_key = spec_key;
    dst.bindless_index = bindless_index;
    dst.flags = ReadyEntryValid;
    dst.epoch = s.current_epoch;
    s.dirty_sampler_buckets[bucket] = 1;
    s.dirty_any = true;
}

void FlushDirtyTables(bool inside_pass) {
    if (!Available() || inside_pass) {
        return;
    }
    State& s = *state;
    std::vector<std::pair<u32, u32>> img_runs;
    std::vector<std::pair<u32, u32>> smp_runs;
    u32 upload_epoch = 0;
    bool update_epoch = false;
    u64 total_bytes = 0;

    static constexpr u64 ImgBucketBytes = u64(ReadyImageWays) * sizeof(ReadyImageEntry);
    static constexpr u64 SmpBucketBytes = u64(ReadySamplerWays) * sizeof(ReadySamplerEntry);

    std::vector<ReadyImageEntry> img_staging;
    std::vector<ReadySamplerEntry> smp_staging;
    {
        std::scoped_lock lock{s.mutex};
        EnsureEpochLocked(s);
        if (!s.dirty_any && !s.epoch_dirty) {
            return;
        }
        const auto collect_runs = [](std::vector<u8>& dirty, u32 count,
                                     std::vector<std::pair<u32, u32>>& out) {
            u32 b = 0;
            while (b < count) {
                while (b < count && dirty[b] == 0) {
                    ++b;
                }
                if (b >= count) {
                    break;
                }
                const u32 start = b;
                while (b < count && dirty[b] != 0) {
                    dirty[b] = 0;
                    ++b;
                }
                out.emplace_back(start, b);
            }
        };
        collect_runs(s.dirty_image_buckets, ReadyImageSets, img_runs);
        collect_runs(s.dirty_sampler_buckets, ReadySamplerSets, smp_runs);
        u64 img_count = 0;
        for (const auto& [a, b] : img_runs) {
            img_count += (b - a) * ReadyImageWays;
            total_bytes += (b - a) * ImgBucketBytes;
        }
        u64 smp_count = 0;
        for (const auto& [a, b] : smp_runs) {
            smp_count += (b - a) * ReadySamplerWays;
            total_bytes += (b - a) * SmpBucketBytes;
        }
        img_staging.reserve(img_count);
        for (const auto& [a, b] : img_runs) {
            const auto* ptr = s.shadow_images.data() + a * ReadyImageWays;
            img_staging.insert(img_staging.end(), ptr, ptr + (b - a) * ReadyImageWays);
        }
        smp_staging.reserve(smp_count);
        for (const auto& [a, b] : smp_runs) {
            const auto* ptr = s.shadow_samplers.data() + a * ReadySamplerWays;
            smp_staging.insert(smp_staging.end(), ptr, ptr + (b - a) * ReadySamplerWays);
        }
        s.dirty_any = false;
        upload_epoch = s.current_epoch;
        update_epoch = std::exchange(s.epoch_dirty, false);
    }

    if (total_bytes != 0) {
        const auto staging =
            s.runtime->GetStagingPool().Request(total_bytes, VideoCore::MemoryType::HostUncached);
        u64 off = 0;
        if (!img_runs.empty()) {
            std::vector<vk::BufferCopy> copies;
            copies.reserve(img_runs.size());
            const u64 bytes = img_staging.size() * sizeof(ReadyImageEntry);
            std::memcpy(staging.mapped + off, img_staging.data(), bytes);
            u64 src_cursor = staging.offset + off;
            for (const auto& [a, b] : img_runs) {
                const u64 run_bytes = u64(b - a) * ImgBucketBytes;
                copies.push_back({src_cursor, u64(a) * ImgBucketBytes, run_bytes});
                src_cursor += run_bytes;
            }
            off += bytes;
            staging.Flush();
            s.runtime->CopyBuffer(staging.buffer, s.image_table_buffer.get(), copies);
        }
        if (!smp_runs.empty()) {
            std::vector<vk::BufferCopy> copies;
            copies.reserve(smp_runs.size());
            const u64 bytes = smp_staging.size() * sizeof(ReadySamplerEntry);
            std::memcpy(staging.mapped + off, smp_staging.data(), bytes);
            u64 src_cursor = staging.offset + off;
            for (const auto& [a, b] : smp_runs) {
                const u64 run_bytes = u64(b - a) * SmpBucketBytes;
                copies.push_back({src_cursor, u64(a) * SmpBucketBytes, run_bytes});
                src_cursor += run_bytes;
            }
            staging.Flush();
            s.runtime->CopyBuffer(staging.buffer, s.sampler_table_buffer.get(), copies);
        }
    }
    if (update_epoch) {
        s.runtime->UpdateBuffer(
            s.control_buffer.get(), offsetof(ReadyControlBuffer, epoch),
            std::span<const u8>{reinterpret_cast<const u8*>(&upload_epoch), sizeof(upload_epoch)});
    }
}

void MarkBoundThisPass() noexcept {
    if (state != nullptr) {
        state->bound_this_pass.store(true, std::memory_order_relaxed);
        state->runtime->AccessGlobal(vk::PipelineStageFlagBits2::eAllGraphics,
                                     vk::AccessFlagBits2::eShaderRead);
    }
}

bool NoteCeDump(VAddr dst_va, u64 size) noexcept {
    return Available() && state->ce.Note(dst_va, size);
}

bool StageTouchesCe(u16 root_ptr_mask, std::span<const u32> ud,
                    std::span<const u32> root_read_bytes) noexcept {
    if (!Available() || !state->ce.Any()) {
        return false;
    }
    for (u32 root = 0; root < 16; ++root) {
        if ((root_ptr_mask & (1u << root)) == 0) {
            continue;
        }
        // An unknown span cannot prove independence. Checking only the root's first chunk
        // misses a table crossing a CE chunk boundary.
        if (root + 1 >= ud.size() || root >= root_read_bytes.size() || root_read_bytes[root] == 0) {
            return true;
        }
        const VAddr address = u64(ud[root]) | (u64(ud[root + 1] & 0xFFu) << 32);
        if (state->ce.Touches(address, root_read_bytes[root])) {
            return true;
        }
    }
    return false;
}

void NoteImageDeleted(VideoCore::ImageId image_id) {
    if (!Available() || !image_id) {
        return;
    }
    State& s = *state;
    std::scoped_lock lock{s.mutex};
    const auto found = s.image_refs.find(image_id.index);
    if (found == s.image_refs.end()) {
        return;
    }
    for (const u32 slot : found->second) {
        s.shadow_images[slot] = {};
        s.image_tags[slot] = {};
        s.dirty_image_buckets[slot / ReadyImageWays] = 1;
    }
    s.image_refs.erase(found);
    s.dirty_any = true;
    s.warmup_epoch.fetch_add(1, std::memory_order_release);
}

void MarkProgramUnready(u64 program_hash) {
    if (!Available()) {
        return;
    }
    std::scoped_lock lock{state->mutex};
    if (state->unready_programs.insert(program_hash).second) {
        state->warmup_epoch.fetch_add(1, std::memory_order_release);
    }
}

bool IsProgramUnready(u64 program_hash) {
    if (!Available()) {
        return true;
    }
    std::scoped_lock lock{state->mutex};
    return state->unready_programs.contains(program_hash);
}

void NoteWrittenTarget(VideoCore::ImageId image_id) noexcept {
    if (!Available() || !image_id) {
        return;
    }
    State& s = *state;
    std::scoped_lock lock{s.modified_mutex};
    s.written_targets.insert(image_id.index);
}

void NoteImageModified(VideoCore::ImageId image_id) noexcept {
    if (!Available() || !image_id) {
        return;
    }
    State& s = *state;
    std::scoped_lock lock{s.modified_mutex};
    s.modified_images.insert(image_id.index);
}

bool PreparePass(Rasterizer& /*rasterizer*/) {
    if (!Available()) {
        return false;
    }
    bool updated = false;
    state->buffer_cache->LayerPrepareReadyPageTable(&updated);
    // The live subset has no T#/S#. Their publication belongs to future library admission,
    // not to bindless release epochs of unrelated (legacy) draws.
    const bool barrier = updated || state->runtime->HasPendingWrites();
    if (barrier) state->runtime->FlushBarriers();
    return barrier;
}

void NoteReadySelection(bool ready, std::string_view reason) noexcept {
    if (ready) {
        stat_selections_ready.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    stat_selections_fallback.fetch_add(1, std::memory_order_relaxed);
    if (!reason.empty()) {
        std::scoped_lock lock{reason_mutex};
        ++fallback_reasons[std::string(reason)];
    }
}

void NoteReadyDraw(bool ready) noexcept {
    if (ready) {
        stat_draws_ready.fetch_add(1, std::memory_order_relaxed);
    } else {
        stat_draws_fallback.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteMissHandled() noexcept {
    stat_misses.fetch_add(1, std::memory_order_relaxed);
}

void PrintSummary() {
    if (!ShaderV2::ReadyWanted()) {
        return;
    }
    const u64 rd = stat_draws_ready.load(std::memory_order_relaxed);
    const u64 fb = stat_draws_fallback.load(std::memory_order_relaxed);
    const u64 tot = rd + fb;
    const double pct = tot != 0 ? (100.0 * double(rd) / double(tot)) : 0.0;
    const u64 miss = stat_misses.load(std::memory_order_relaxed);
    std::printf("V2 ready summary: ready_draws=%llu fallback_draws=%llu (%.2f%% ready) "
                "sel_ready=%llu sel_fallback=%llu misses=%llu\n",
                (unsigned long long)rd, (unsigned long long)fb, pct,
                (unsigned long long)stat_selections_ready.load(std::memory_order_relaxed),
                (unsigned long long)stat_selections_fallback.load(std::memory_order_relaxed),
                (unsigned long long)miss);
    if (ShaderV2::ReadyLog()) {
        std::scoped_lock lock{reason_mutex};
        for (const auto& [r, c] : fallback_reasons) {
            std::printf("  V2 ready fallback [%s]: %llu\n", r.c_str(), (unsigned long long)c);
        }
    }
}

} // namespace Vulkan::V2Ready
