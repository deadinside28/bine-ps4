// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/game_vk_prep_arena.h"

#include <cstdio>
#include <cstring>

#include "buffers/buffer.h"
#include "render/game_vk_recorder.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/v2_ready.h"
#include "render/v2_direct_bindless_row.h"
#include "render/v2_ready_ce_ring.h"
#include "render/v2_ready_flat.h"
#include "render/v2_ready_gpu_prep.h"
#include "render/vk_gpu_profiler.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"
#include "vulkan/timeline.h"

namespace Vulkan::GameVkDirect {
namespace {

using Shader::AbiV2::ReadyGpuDrawRow;
using Shader::AbiV2::ReadyGpuMultiDrawRow;
using Shader::AbiV2::ReadyGpuPrepDispatchPush;
using Shader::AbiV2::ReadyGpuPrepInput;

constexpr u32 kCapacity = kPrepCapacity;
constexpr u32 kInvalidMultiRow = ~0u;

struct Me {
    std::unique_ptr<VideoCore::Buffer> inputs;
    std::unique_ptr<VideoCore::Buffer> rows;
    std::unique_ptr<VideoCore::Buffer> host_rows;
    std::unique_ptr<VideoCore::Buffer> verify_rows;
    std::unique_ptr<VideoCore::Buffer> multi_rows;
    std::unique_ptr<VideoCore::Buffer> host_multi_rows;
    std::unique_ptr<VideoCore::Buffer> verify_multi_rows;
    VideoCore::BufferCache* buffer_cache = nullptr;
    bool dgpu_vram_rows = false;
    std::atomic<u64> last_queued_predispatch_tick{0};
    /// The packed slot lists of the compact pre-dispatch waves (host-cached, device addressable).
    std::unique_ptr<VideoCore::Buffer> slot_list;
    /// Guards slot_list writes and the ring's cursor: one GPU thread today, but a second caller
    /// (or a test) must not corrupt the list under a wave that is being recorded.
    std::mutex slot_list_mutex;
    SlotListRing slot_ring;
    PrepChunkPool pool;
    std::mutex multi_pool_mutex;
    std::vector<u64> multi_ticks;
    std::vector<u32> multi_row_for_slot;
    u32 multi_cursor = 0;
    bool available = false;
    std::atomic<u64> stat_chunks_marked{0};
    std::atomic<u64> stat_chunks_skipped{0};
    std::atomic<u64> stat_stale_table_epoch{0};
    std::atomic<u64> stat_stale_inv_epoch{0};
    std::atomic<u64> stat_stale_ready_set{0};
    std::atomic<u64> stat_stale_snapshot{0};
    std::atomic<u64> stat_not_host_prepped{0};
};

std::unique_ptr<Me> me;
PrepTransferTracker g_prep_transfer_tracker;

} // namespace

bool PrepBarrierNarrowEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_PREP_BARRIER_NARROW") != 0;
    return on;
}

bool PreDispatchLookaheadEnabled() noexcept {
    static const bool on = bb_env_on("BB_GAME_VK_DIRECT_PREDISPATCH_LOOKAHEAD") != 0;
    return on;
}

void NotePrepTransferDirty() noexcept {
    g_prep_transfer_tracker.Note();
}

void ClearPrepTransferDirty() noexcept {
    g_prep_transfer_tracker.Clear();
}

bool PrepTransferDirty() noexcept {
    return g_prep_transfer_tracker.IsDirty();
}

bool ConsumePrepTransferDirty() noexcept {
    return g_prep_transfer_tracker.Consume(PrepBarrierNarrowEnabled());
}

bool HostPrepEnabled() noexcept {
    static const bool on = Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_HOST_PREP");
    return on;
}

bool HostPrepV2Enabled() noexcept {
    static const bool on = HostPrepEnabled() && !bb_env_off("BB_GAME_VK_DIRECT_HOST_PREP_V2");
    return on;
}

bool HostPrepMultiEnabled() noexcept {
    static const bool on =
        HostPrepV2Enabled() && !bb_env_off("BB_GAME_VK_DIRECT_HOST_PREP_MULTI");
    return on;
}

bool DgpuHostPrepVramRowsEnabled(bool is_integrated) noexcept {
    (void)is_integrated;
    static std::atomic<u64> cache{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 tag = (u64(ep) << 1) | 1ull;
    const u64 cur = cache.load(std::memory_order_relaxed);
    if ((cur & ~0x8000000000000000ull) == tag) {
        return (cur & 0x8000000000000000ull) != 0;
    }
    const bool on = bb_env_on("BB_DGPU_HOST_PREP_VRAM_ROWS") != 0;
    cache.store(tag | (on ? 0x8000000000000000ull : 0ull), std::memory_order_relaxed);
    return on;
}

bool DgpuHostPrepVramRowsActive() noexcept {
    return PrepArenaAvailable() && me->dgpu_vram_rows;
}

bool TickHadQueuedPreDispatch(u64 tick) noexcept {
    return tick != 0 && PrepArenaAvailable() &&
           me->last_queued_predispatch_tick.load(std::memory_order_acquire) == tick;
}

bool PrepArenaInitialize(const Instance& instance) {
    if (me) {
        return me->available;
    }
    auto created = std::make_unique<Me>();
    const bool host_prep = HostPrepEnabled();
    const bool dgpu_vram_rows =
        host_prep && DgpuHostPrepVramRowsEnabled(instance.IsIntegrated());
    created->dgpu_vram_rows = dgpu_vram_rows;
    const u32 single_row_bytes =
        Shader::AbiV2::ReadyGpuRowBytes(false, ShaderV2::ReadyNestedSrtWanted());
    const u32 multi_row_bytes =
        Shader::AbiV2::ReadyGpuRowBytes(true, ShaderV2::ReadyNestedSrtWanted());
    const VideoCore::MemoryType row_mem =
        (host_prep && !dgpu_vram_rows) ? VideoCore::MemoryType::HostCached
                                       : VideoCore::MemoryType::DeviceLocal;
    created->inputs = std::make_unique<VideoCore::Buffer>(
        instance, 0, u64(kCapacity) * sizeof(ReadyGpuPrepInput), VideoCore::MemoryType::HostCached,
        "game vk direct inputs");
    created->rows = std::make_unique<VideoCore::Buffer>(
        instance, 0, u64(kCapacity) * single_row_bytes, row_mem,
        "game vk direct rows");
    if (dgpu_vram_rows) {
        created->host_rows = std::make_unique<VideoCore::Buffer>(
            instance, 0, u64(kCapacity) * single_row_bytes,
            VideoCore::MemoryType::HostCached, "game vk direct host rows");
    }
    if (host_prep && ShaderV2::ReadyGpuFlatPrepVerify()) {
        created->verify_rows = std::make_unique<VideoCore::Buffer>(
            instance, 0, u64(kCapacity) * single_row_bytes,
            VideoCore::MemoryType::HostCached, "game vk direct verify rows");
    }
    const bool multistage = MultistageEnabled();
    const bool host_prep_multi = HostPrepMultiEnabled();
    if (multistage) {
        const VideoCore::MemoryType multi_mem =
            (host_prep_multi && !dgpu_vram_rows) ? VideoCore::MemoryType::HostCached
                                                 : VideoCore::MemoryType::DeviceLocal;
        created->multi_rows = std::make_unique<VideoCore::Buffer>(
            instance, 0, u64(kMultiPrepCapacity) * multi_row_bytes, multi_mem,
            "game vk direct multi rows");
        if (host_prep_multi && dgpu_vram_rows) {
            created->host_multi_rows = std::make_unique<VideoCore::Buffer>(
                instance, 0, u64(kMultiPrepCapacity) * multi_row_bytes,
                VideoCore::MemoryType::HostCached, "game vk direct host multi rows");
        }
        if (host_prep_multi && ShaderV2::ReadyGpuFlatPrepVerify()) {
            created->verify_multi_rows = std::make_unique<VideoCore::Buffer>(
                instance, 0, u64(kMultiPrepCapacity) * multi_row_bytes,
                VideoCore::MemoryType::HostCached, "game vk direct verify multi rows");
        }
        created->multi_ticks.assign(kMultiPrepCapacity, 0);
        created->multi_row_for_slot.assign(kCapacity, kInvalidMultiRow);
    }
    created->slot_list = std::make_unique<VideoCore::Buffer>(
        instance, 0, u64(kSlotListCapacity) * sizeof(u32), VideoCore::MemoryType::HostCached,
        "game vk direct slot list");
    created->pool.Initialize();
    VideoCore::Buffer* const mapped_rows =
        dgpu_vram_rows ? created->host_rows.get() : created->rows.get();
    VideoCore::Buffer* const mapped_multi_rows =
        (host_prep_multi && dgpu_vram_rows) ? created->host_multi_rows.get()
                                            : created->multi_rows.get();
    created->available = created->inputs->Valid() && created->rows->Valid() &&
                         (!host_prep ||
                          (mapped_rows != nullptr && mapped_rows->Valid() &&
                           mapped_rows->mapped_data.size() >=
                               u64(kCapacity) * single_row_bytes)) &&
                         (!created->verify_rows ||
                          (created->verify_rows->Valid() &&
                           created->verify_rows->mapped_data.size() >=
                               u64(kCapacity) * single_row_bytes)) &&
                         (!multistage ||
                          (created->multi_rows && created->multi_rows->Valid() &&
                           (!host_prep_multi ||
                            (mapped_multi_rows != nullptr && mapped_multi_rows->Valid() &&
                             mapped_multi_rows->mapped_data.size() >=
                                 u64(kMultiPrepCapacity) * multi_row_bytes)) &&
                           (!created->verify_multi_rows ||
                            (created->verify_multi_rows->Valid() &&
                             created->verify_multi_rows->mapped_data.size() >=
                                 u64(kMultiPrepCapacity) * multi_row_bytes)))) &&
                         created->inputs->mapped_data.size() >=
                             u64(kCapacity) * sizeof(ReadyGpuPrepInput);
    if (!created->available) {
        std::printf("Game VK direct: prep arena allocation failed: %llu x %zu B inputs\n",
                    (unsigned long long)kCapacity, sizeof(ReadyGpuPrepInput));
        return false;
    }
    std::memset(created->inputs->mapped_data.data(), 0,
                u64(kCapacity) * sizeof(ReadyGpuPrepInput));
    created->inputs->Flush(0, u64(kCapacity) * sizeof(ReadyGpuPrepInput));
    if (created->slot_list->Valid() &&
        created->slot_list->mapped_data.size() >= u64(kSlotListCapacity) * sizeof(u32)) {
        std::memset(created->slot_list->mapped_data.data(), 0,
                    u64(kSlotListCapacity) * sizeof(u32));
        created->slot_list->Flush(0, u64(kSlotListCapacity) * sizeof(u32));
    }
    me = std::move(created);
    if (multistage) {
        std::printf("Game VK direct: prep arena %u slots (%zu B input, %zu B row) + %u multi "
                    "slots (%zu B row, %.2f MiB), inputs at %p\n",
                    kCapacity, sizeof(ReadyGpuPrepInput), size_t(single_row_bytes),
                    kMultiPrepCapacity, size_t(multi_row_bytes),
                    double(u64(kMultiPrepCapacity) * multi_row_bytes) /
                        (1024.0 * 1024.0),
                    static_cast<void*>(me->inputs->mapped_data.data()));
    } else {
        std::printf("Game VK direct: prep arena %u slots (%zu B input, %zu B row), inputs at %p\n",
                    kCapacity, sizeof(ReadyGpuPrepInput), size_t(single_row_bytes),
                    static_cast<void*>(me->inputs->mapped_data.data()));
    }
    return true;
}

void PrepArenaSetBufferCache(VideoCore::BufferCache* buffer_cache) noexcept {
    if (me) {
        me->buffer_cache = buffer_cache;
    }
}

void PrepArenaShutdown() noexcept {
    me.reset();
}

bool PrepArenaAvailable() noexcept {
    return me != nullptr && me->available;
}

bool ReserveChunk(u32 count, u32& out_first_slot) noexcept {
    if (!PrepArenaAvailable() || count == 0 || count > kPrepChunkSlots) {
        return false;
    }
    return me->pool.Reserve(count, out_first_slot);
}

bool ReserveMultiRow(u32 input_slot, u32& out_row_id) noexcept {
    if (!PrepArenaAvailable() || !me->multi_rows || input_slot >= kCapacity) {
        return false;
    }
    const u64 done = me->pool.completed_tick.load(std::memory_order_acquire);
    std::scoped_lock lk{me->multi_pool_mutex};
    for (u32 probe = 0; probe < kMultiPrepCapacity; ++probe) {
        const u32 r = (me->multi_cursor + probe) % kMultiPrepCapacity;
        const u64 t = me->multi_ticks[r];
        if (t == 0 || (t != kRecordingTick && t <= done)) {
            me->multi_ticks[r] = kRecordingTick;
            me->multi_cursor = (r + 1) % kMultiPrepCapacity;
            me->multi_row_for_slot[input_slot] = r;
            out_row_id = r;
            return true;
        }
    }
    return false;
}

Shader::AbiV2::ReadyGpuPrepInput* InputPtr(u32 slot) noexcept {
    return reinterpret_cast<ReadyGpuPrepInput*>(me->inputs->mapped_data.data() +
                                                u64(slot) * sizeof(ReadyGpuPrepInput));
}

void FlushInputs(u32 first_slot, u32 count) noexcept {
    if (!PrepArenaAvailable() || count == 0) {
        return;
    }
    me->inputs->Flush(u64(first_slot) * sizeof(ReadyGpuPrepInput),
                      u64(count) * sizeof(ReadyGpuPrepInput));
}

ReadyGpuDrawRow* RowPtr(u32 slot) noexcept {
    const u32 stride =
        Shader::AbiV2::ReadyGpuRowBytes(false, ShaderV2::ReadyNestedSrtWanted());
    if (!PrepArenaAvailable() || !HostPrepEnabled() || slot >= kCapacity) {
        return nullptr;
    }
    VideoCore::Buffer* const dst = me->host_rows ? me->host_rows.get() : me->rows.get();
    if (dst == nullptr || dst->mapped_data.size() < u64(slot + 1) * stride) {
        return nullptr;
    }
    return reinterpret_cast<ReadyGpuDrawRow*>(dst->mapped_data.data() + u64(slot) * stride);
}

ReadyGpuDrawRow* VerifyRowPtr(u32 slot) noexcept {
    const u32 stride =
        Shader::AbiV2::ReadyGpuRowBytes(false, ShaderV2::ReadyNestedSrtWanted());
    if (!PrepArenaAvailable() || !me->verify_rows || slot >= kCapacity ||
        me->verify_rows->mapped_data.size() < u64(slot + 1) * stride) {
        return nullptr;
    }
    return reinterpret_cast<ReadyGpuDrawRow*>(me->verify_rows->mapped_data.data() +
                                              u64(slot) * stride);
}

u64 VerifyRowsBaseBda() noexcept {
    return (PrepArenaAvailable() && me->verify_rows) ? me->verify_rows->BufferDeviceAddress() : 0;
}

void FlushRows(u32 first_slot, u32 count) noexcept {
    if (!PrepArenaAvailable() || !HostPrepEnabled() || count == 0) {
        return;
    }
    VideoCore::Buffer* const dst = me->host_rows ? me->host_rows.get() : me->rows.get();
    if (dst == nullptr) {
        return;
    }
    const u32 stride =
        Shader::AbiV2::ReadyGpuRowBytes(false, ShaderV2::ReadyNestedSrtWanted());
    dst->Flush(u64(first_slot) * stride, u64(count) * stride);
}

void FlushVerifyRows(u32 first_slot, u32 count) noexcept {
    if (!PrepArenaAvailable() || !me->verify_rows || count == 0) {
        return;
    }
    const u32 stride =
        Shader::AbiV2::ReadyGpuRowBytes(false, ShaderV2::ReadyNestedSrtWanted());
    me->verify_rows->Flush(u64(first_slot) * stride, u64(count) * stride);
}

ReadyGpuMultiDrawRow* MultiRowPtr(u32 row_id) noexcept {
    const u32 stride =
        Shader::AbiV2::ReadyGpuRowBytes(true, ShaderV2::ReadyNestedSrtWanted());
    if (!PrepArenaAvailable() || !HostPrepMultiEnabled() || row_id >= kMultiPrepCapacity) {
        return nullptr;
    }
    VideoCore::Buffer* const dst =
        me->host_multi_rows ? me->host_multi_rows.get() : me->multi_rows.get();
    if (dst == nullptr || dst->mapped_data.size() < u64(row_id + 1) * stride) {
        return nullptr;
    }
    return reinterpret_cast<ReadyGpuMultiDrawRow*>(dst->mapped_data.data() +
                                                    u64(row_id) * stride);
}

ReadyGpuMultiDrawRow* MultiVerifyRowPtr(u32 row_id) noexcept {
    const u32 stride =
        Shader::AbiV2::ReadyGpuRowBytes(true, ShaderV2::ReadyNestedSrtWanted());
    if (!PrepArenaAvailable() || !me->verify_multi_rows || row_id >= kMultiPrepCapacity ||
        me->verify_multi_rows->mapped_data.size() < u64(row_id + 1) * stride) {
        return nullptr;
    }
    return reinterpret_cast<ReadyGpuMultiDrawRow*>(me->verify_multi_rows->mapped_data.data() +
                                                    u64(row_id) * stride);
}

u64 MultiVerifyRowsBaseBda() noexcept {
    return (PrepArenaAvailable() && me->verify_multi_rows)
               ? me->verify_multi_rows->BufferDeviceAddress()
               : 0;
}

namespace {
void FlushMultiBufferSlots(VideoCore::Buffer* buf, u32 first_slot, u32 count) noexcept {
    if (!PrepArenaAvailable() || buf == nullptr || count == 0 || first_slot >= kCapacity ||
        me->multi_row_for_slot.empty()) {
        return;
    }
    const u32 end = std::min(first_slot + count, kCapacity);
    std::array<u32, kPrepChunkSlots> stack_rows{};
    std::vector<u32> heap_rows;
    u32 n = 0;
    {
        std::scoped_lock lk{me->multi_pool_mutex};
        for (u32 s = first_slot; s < end; ++s) {
            const u32 r = me->multi_row_for_slot[s];
            if (r == kInvalidMultiRow) {
                continue;
            }
            if (n < stack_rows.size()) {
                stack_rows[n++] = r;
            } else {
                if (heap_rows.empty()) {
                    heap_rows.assign(stack_rows.begin(), stack_rows.end());
                }
                heap_rows.push_back(r);
            }
        }
    }
    const u32* rows = heap_rows.empty() ? stack_rows.data() : heap_rows.data();
    const u32 total = heap_rows.empty() ? n : u32(heap_rows.size());
    if (total == 0) {
        return;
    }
    const u32 stride =
        Shader::AbiV2::ReadyGpuRowBytes(true, ShaderV2::ReadyNestedSrtWanted());
    u32 run_start = rows[0];
    u32 run_len = 1;
    for (u32 i = 1; i < total; ++i) {
        if (rows[i] == run_start + run_len) {
            ++run_len;
        } else {
            buf->Flush(u64(run_start) * stride, u64(run_len) * stride);
            run_start = rows[i];
            run_len = 1;
        }
    }
    buf->Flush(u64(run_start) * stride, u64(run_len) * stride);
}
} // namespace

void FlushMultiRows(u32 first_slot, u32 count) noexcept {
    if (!HostPrepMultiEnabled() || !me) {
        return;
    }
    VideoCore::Buffer* const dst =
        me->host_multi_rows ? me->host_multi_rows.get() : me->multi_rows.get();
    FlushMultiBufferSlots(dst, first_slot, count);
}

void FlushMultiVerifyRows(u32 first_slot, u32 count) noexcept {
    FlushMultiBufferSlots(me ? me->verify_multi_rows.get() : nullptr, first_slot, count);
}

void MarkChunkHostPrepped(u32 first_slot, u64 table_epoch, u64 invalidation_epoch,
                          vk::DescriptorSet ready_set, u64 resolve_snapshot,
                          bool inputs_omitted) noexcept {
    if (!PrepArenaAvailable() || !HostPrepEnabled() || first_slot >= kPrepCapacity) {
        return;
    }
    const u32 chunk_base = (first_slot / kPrepChunkSlots) * kPrepChunkSlots;
    FlushRows(chunk_base, kPrepChunkSlots);
    FlushMultiRows(chunk_base, kPrepChunkSlots);
    if (!me->dgpu_vram_rows) {
        V2Ready::NoteHostWrite();
    }
    const u32 c = first_slot / kPrepChunkSlots;
    u32 enq_gen = 0;
    bool enqueue_vram_sync = false;
    {
        std::scoped_lock lk{me->pool.LockFor(c)};
        PrepChunkPool::Chunk& slot = me->pool.chunks[c];
        if (slot.tick.load(std::memory_order_relaxed) != kRecordingTick) {
            return;
        }
        const u32 s = slot.host_prep_seq.load(std::memory_order_relaxed);
        slot.host_prep_seq.store(s + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acq_rel);
        slot.dispatched_table_epoch = table_epoch;
        slot.dispatched_invalidation_epoch = invalidation_epoch;
        slot.dispatched_ready_set = ready_set;
        slot.host_resolve_snapshot = resolve_snapshot;
        slot.vram_synced_seq.store(0, std::memory_order_relaxed);
        slot.host_inputs_omitted.store(inputs_omitted, std::memory_order_relaxed);
        slot.host_prepped.store(true, std::memory_order_relaxed);
        slot.host_prep_seq.store(s + 2, std::memory_order_release);
        if (me->dgpu_vram_rows) {
            enq_gen = slot.gen.load(std::memory_order_relaxed);
            enqueue_vram_sync = true;
        }
        me->stat_chunks_marked.fetch_add(1, std::memory_order_relaxed);
    }
    if (enqueue_vram_sync) {
        std::scoped_lock sync_lk{me->pool.vram_sync_mutex};
        me->pool.pending_vram_sync.emplace_back(c, enq_gen);
        me->pool.pending_vram_sync_count.store(u32(me->pool.pending_vram_sync.size()),
                                               std::memory_order_release);
    }
}

HostPrepStats TakeHostPrepStats() noexcept {
    HostPrepStats out{};
    if (!me) {
        return out;
    }
    out.chunks_marked = me->stat_chunks_marked.exchange(0, std::memory_order_relaxed);
    out.chunks_skipped = me->stat_chunks_skipped.exchange(0, std::memory_order_relaxed);
    out.stale_table_epoch = me->stat_stale_table_epoch.exchange(0, std::memory_order_relaxed);
    out.stale_inv_epoch = me->stat_stale_inv_epoch.exchange(0, std::memory_order_relaxed);
    out.stale_ready_set = me->stat_stale_ready_set.exchange(0, std::memory_order_relaxed);
    out.stale_snapshot = me->stat_stale_snapshot.exchange(0, std::memory_order_relaxed);
    out.not_host_prepped = me->stat_not_host_prepped.exchange(0, std::memory_order_relaxed);
    return out;
}

void WriteInputMotionParam(u32 slot, u32 motion_param) noexcept {
    if (!PrepArenaAvailable() || slot >= kPrepCapacity) {
        return;
    }
    bool multistage = false;
    u32 row_id = slot;
    if (auto* input = InputPtr(slot); input != nullptr) {
        input->motion_param = motion_param;
        multistage = (input->flags & kInputMultistageFlag) != 0u;
        if (multistage) {
            row_id = input->row_id;
        }
        FlushInputs(slot, 1);
    }
    if (multistage) {
        if (auto* mvrow = MultiVerifyRowPtr(row_id); mvrow != nullptr) {
            mvrow->motion_param = motion_param;
            const u32 stride =
                Shader::AbiV2::ReadyGpuRowBytes(true, ShaderV2::ReadyNestedSrtWanted());
            me->verify_multi_rows->Flush(u64(row_id) * stride, stride);
        }
    } else if (auto* vrow = VerifyRowPtr(slot); vrow != nullptr) {
        vrow->motion_param = motion_param;
        FlushVerifyRows(slot, 1);
    }
    const u32 c = slot / kPrepChunkSlots;
    u32 enq_gen = 0;
    bool enqueue_vram_sync = false;
    {
        std::scoped_lock lk{me->pool.LockFor(c)};
        PrepChunkPool::Chunk& chunk_slot = me->pool.chunks[c];
        const bool is_direct_slot = V2DirectBindless::IsSlotDirectReady(slot);
        if (chunk_slot.host_prepped.load(std::memory_order_relaxed) || is_direct_slot) {
            bool wrote = false;
            if (multistage) {
                if (auto* mrow = MultiRowPtr(row_id); mrow != nullptr) {
                    mrow->motion_param = motion_param;
                    const u32 stride =
                        Shader::AbiV2::ReadyGpuRowBytes(true, ShaderV2::ReadyNestedSrtWanted());
                    VideoCore::Buffer* const mdst =
                        me->host_multi_rows ? me->host_multi_rows.get() : me->multi_rows.get();
                    if (mdst != nullptr) {
                        mdst->Flush(u64(row_id) * stride, stride);
                    }
                    wrote = true;
                }
            } else if (auto* row = RowPtr(slot); row != nullptr) {
                row->motion_param = motion_param;
                FlushRows(slot, 1);
                wrote = true;
            }
            if (wrote) {
                if (is_direct_slot) {
                    V2DirectBindless::MarkSlotDirectReady(slot, true);
                }
                if (me->dgpu_vram_rows) {
                    const u32 s = chunk_slot.host_prep_seq.load(std::memory_order_relaxed);
                    chunk_slot.host_prep_seq.store(s + 1, std::memory_order_relaxed);
                    std::atomic_thread_fence(std::memory_order_acq_rel);
                    chunk_slot.vram_synced_seq.store(0, std::memory_order_relaxed);
                    chunk_slot.host_prep_seq.store(s + 2, std::memory_order_release);
                    enq_gen = chunk_slot.gen.load(std::memory_order_relaxed);
                    enqueue_vram_sync = true;
                } else {
                    V2Ready::NoteHostWrite();
                }
            }
        } else {
            chunk_slot.dispatched_tick.store(0, std::memory_order_relaxed);
        }
    }
    if (enqueue_vram_sync) {
        std::scoped_lock sync_lk{me->pool.vram_sync_mutex};
        me->pool.pending_vram_sync.emplace_back(c, enq_gen);
        me->pool.pending_vram_sync_count.store(u32(me->pool.pending_vram_sync.size()),
                                               std::memory_order_release);
    }
}

void WriteInputCeOverride(u32 slot, u64 ce_override_bda) noexcept {
    if (!PrepArenaAvailable() || slot >= kPrepCapacity) {
        return;
    }
    if (auto* input = InputPtr(slot); input != nullptr) {
        input->ce_override_bda_lo = u32(ce_override_bda & 0xFFFFFFFFull);
        input->ce_override_bda_hi = u32(ce_override_bda >> 32);
        input->flags &= ~Shader::AbiV2::ReadyGpuPrepInputVerify;
        FlushInputs(slot, 1);
        V2ReadyCeRing::NotePrepWrite();
    }
    const u32 c = slot / kPrepChunkSlots;
    std::scoped_lock lk{me->pool.LockFor(c)};
    me->pool.chunks[c].vram_synced_seq.store(0, std::memory_order_relaxed);
    me->pool.chunks[c].host_inputs_omitted.store(false, std::memory_order_relaxed);
    me->pool.chunks[c].host_prepped.store(false, std::memory_order_release);
    me->pool.chunks[c].dispatched_tick.store(0, std::memory_order_relaxed);
}

void RefreshInputEnv(std::span<const SlotChunk> chunks) noexcept {
    // ready_flat_prep.comp compares a table entry's epoch with the input record's; a game thread
    // recorded its rows against the last environment it saw, and the flush's PreparePass may
    // have published a new epoch or grown the table since. The chunk is sealed (its generation
    // was checked under the chunk lock), so patching its records here is safe; the shader's
    // lookup then runs against the tables the dispatch binds.
    if (!PrepArenaAvailable() || !V2Ready::Available()) {
        return;
    }
    const u32 live_epoch = u32(V2Ready::PublishedEpoch());
    const u32 live_masks = u32(V2Ready::PublishedTableMasks());
    for (const SlotChunk& chunk : chunks) {
        for (u32 i = 0; i < chunk.count; ++i) {
            if (auto* input = InputPtr(chunk.first_slot + i); input != nullptr) {
                if (input->table_epoch != live_epoch || input->table_masks != live_masks) {
                    input->flags &= ~Shader::AbiV2::ReadyGpuPrepInputVerify;
                }
                input->table_epoch = live_epoch;
                input->table_masks = live_masks;
            }
        }
        FlushInputs(chunk.first_slot, chunk.count);
    }
}

u64 RowsBaseBda() noexcept {
    return PrepArenaAvailable() ? me->rows->BufferDeviceAddress() : 0;
}

u64 MultiRowsBaseBda() noexcept {
    return PrepArenaAvailable() && me->multi_rows ? me->multi_rows->BufferDeviceAddress() : 0;
}

void DiscardChunk(u32 first_slot, u32 count) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    if (me->multi_rows) {
        const u32 end = std::min(first_slot + count, kCapacity);
        std::scoped_lock lk{me->multi_pool_mutex};
        for (u32 s = first_slot; s < end; ++s) {
            const u32 r = me->multi_row_for_slot[s];
            if (r != kInvalidMultiRow) {
                const u64 disp =
                    me->pool.chunks[s / kPrepChunkSlots].dispatched_tick.load(
                        std::memory_order_acquire);
                me->multi_ticks[r] = disp;
                me->multi_row_for_slot[s] = kInvalidMultiRow;
            }
        }
    }
    me->pool.Discard(first_slot, count);
}

void TrackSubmittedRange(u32 first_slot, u32 count, u64 tick) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    if (me->multi_rows) {
        const u32 end = std::min(first_slot + count, kCapacity);
        const u64 mark = tick != 0 ? tick : 1;
        std::scoped_lock lk{me->multi_pool_mutex};
        for (u32 s = first_slot; s < end; ++s) {
            const u32 r = me->multi_row_for_slot[s];
            if (r != kInvalidMultiRow) {
                const u64 disp =
                    me->pool.chunks[s / kPrepChunkSlots].dispatched_tick.load(
                        std::memory_order_acquire);
                const u64 retire = std::max(mark, disp);
                const u64 prev = me->multi_ticks[r];
                me->multi_ticks[r] = prev == kRecordingTick ? retire : std::max(prev, retire);
                me->multi_row_for_slot[s] = kInvalidMultiRow;
            }
        }
    }
    me->pool.TrackSubmitted(first_slot, count, tick);
}

void RetireUpTo(u64 completed_tick) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    me->pool.RetireUpTo(completed_tick);
}

void RetireCompleted(Scheduler& scheduler, bool refresh) noexcept {
    if (!PrepArenaAvailable()) {
        return;
    }
    // The known GPU tick moves only when someone refreshes it; the per-draw call must not ask
    // the driver (an ioctl per draw), so it returns in O(1) while the frontier is unchanged.
    Semaphore* const sem = scheduler.GetWorkSemaphore();
    if (refresh && sem != nullptr) {
        sem->Refresh();
    }
    const u64 completed = sem != nullptr ? sem->KnownGpuTick() : 0;
    if (completed == 0 ||
        completed <= me->pool.completed_tick.load(std::memory_order_acquire)) {
        return;
    }
    me->pool.RetireUpTo(completed);
}

void DispatchChunks(vk::CommandBuffer cmd, vk::DescriptorSet ready_set,
                    std::span<const SlotChunk> chunks, u64 rows_bda,
                    bool need_transfer_barrier) noexcept {
    if (!PrepArenaAvailable() || chunks.empty() || !V2Ready::GpuPrepAvailable()) {
        return;
    }
    if (rows_bda == 0) {
        if (me->multi_rows) {
            std::vector<SlotChunk> single_runs;
            std::vector<SlotChunk> multi_runs;
            for (const SlotChunk& chunk : chunks) {
                for (u32 k = 0; k < chunk.count; ++k) {
                    const u32 slot = chunk.first_slot + k;
                    const auto* rec = InputPtr(slot);
                    auto& dst = (rec != nullptr && (rec->flags & kInputMultistageFlag) != 0u)
                                    ? multi_runs
                                    : single_runs;
                    if (!dst.empty() && dst.back().first_slot + dst.back().count == slot) {
                        ++dst.back().count;
                    } else {
                        dst.push_back(SlotChunk{slot, 1});
                    }
                }
            }
            bool need_transfer = need_transfer_barrier;
            if (!single_runs.empty()) {
                DispatchChunks(cmd, ready_set, single_runs, me->rows->BufferDeviceAddress(),
                               need_transfer);
                need_transfer = false;
            }
            if (!multi_runs.empty()) {
                DispatchChunks(cmd, ready_set, multi_runs, me->multi_rows->BufferDeviceAddress(),
                               need_transfer);
            }
            return;
        }
        rows_bda = me->rows->BufferDeviceAddress();
    }
    const vk::Pipeline pipeline = V2Ready::GpuPrepComputePipeline();
    const vk::PipelineLayout layout = V2Ready::GpuPrepComputeLayout();
    if (!pipeline || !layout) {
        return;
    }
    const u64 input_base = me->inputs->BufferDeviceAddress();
    const u64 plan_bda = V2Ready::GpuPrepPlanBufferBda();
    const bool multi = rows_bda == MultiRowsBaseBda();
    const u32 stride = Shader::AbiV2::ReadyGpuRowBytes(multi, ShaderV2::ReadyNestedSrtWanted());
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
    if (ready_set) {
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout,
                               Shader::AbiV2::ReadySet, ready_set, {});
    }
    // The input records and the plan buffer were written by the host and by earlier compute or
    // (when prep_transfer_dirty is set) transfer work; the shader reads them.
    const vk::MemoryBarrier2 before = MakePrepBeforeBarrier(need_transfer_barrier);
    cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &before});
    for (const SlotChunk& chunk : chunks) {
        if (chunk.count == 0) {
            continue;
        }
        // The recording thread flushed each chunk when it sealed it (ReserveSlot for a full
        // chunk, PublishBuild for the tail), so the compute dispatch reads published data.
        const ReadyGpuPrepDispatchPush push{
            .input_bda_lo = u32(input_base),
            .input_bda_hi = u32(input_base >> 32),
            .plan_bda_lo = u32(plan_bda),
            .plan_bda_hi = u32(plan_bda >> 32),
            .rows_bda_lo = u32(rows_bda),
            .rows_bda_hi = u32(rows_bda >> 32),
            .num_draws = chunk.count,
            .first_input = chunk.first_slot,
            .input_capacity = kCapacity,
            .plan_capacity = V2Ready::GpuPrepPlanCapacity,
            .row_capacity = multi ? kMultiPrepCapacity : kCapacity,
            .row_stride = stride,
        };
        cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmd.dispatch((chunk.count + 63) / 64, 1, 1);
    }
    const vk::MemoryBarrier2 after{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eVertexShader |
                        vk::PipelineStageFlagBits2::eTessellationControlShader |
                        vk::PipelineStageFlagBits2::eTessellationEvaluationShader |
                        vk::PipelineStageFlagBits2::eGeometryShader |
                        vk::PipelineStageFlagBits2::eFragmentShader |
                        vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                         vk::AccessFlagBits2::eUniformRead |
                         vk::AccessFlagBits2::eShaderWrite,
    };
    cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after});
}

namespace {

/// One dispatch over a packed slot list: invocation `i` reads the slot index the host wrote at
/// `slot_list_bda[i]` instead of a contiguous run.
void DispatchSlotListVk(vk::CommandBuffer cmd, vk::DescriptorSet ready_set, u64 slot_list_bda,
                        u32 count, u64 rows_bda, bool need_transfer_barrier = true) noexcept {
    const vk::Pipeline pipeline = V2Ready::GpuPrepComputePipeline();
    const vk::PipelineLayout layout = V2Ready::GpuPrepComputeLayout();
    if (!pipeline || !layout || rows_bda == 0) {
        return;
    }
    const u64 input_base = me->inputs->BufferDeviceAddress();
    const u64 plan_bda = V2Ready::GpuPrepPlanBufferBda();
    const bool multi = rows_bda == MultiRowsBaseBda();
    const u32 stride = Shader::AbiV2::ReadyGpuRowBytes(multi, ShaderV2::ReadyNestedSrtWanted());
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
    if (ready_set) {
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout,
                               Shader::AbiV2::ReadySet, ready_set, {});
    }
    // The slot list and the input records are host/compute/transfer written; see DispatchChunks.
    const vk::MemoryBarrier2 before = MakePrepBeforeBarrier(need_transfer_barrier);
    cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &before});
    const ReadyGpuPrepDispatchPush push{
        .input_bda_lo = u32(input_base),
        .input_bda_hi = u32(input_base >> 32),
        .plan_bda_lo = u32(plan_bda),
        .plan_bda_hi = u32(plan_bda >> 32),
        .rows_bda_lo = u32(rows_bda),
        .rows_bda_hi = u32(rows_bda >> 32),
        .num_draws = count,
        .first_input = 0,
        .slot_list_bda_lo = u32(slot_list_bda),
        .slot_list_bda_hi = u32(slot_list_bda >> 32),
        .input_capacity = kCapacity,
        .plan_capacity = V2Ready::GpuPrepPlanCapacity,
        .row_capacity = multi ? kMultiPrepCapacity : kCapacity,
        .row_stride = stride,
    };
    cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
    cmd.dispatch((count + 63) / 64, 1, 1);
}

void EmitPrepBarrier(vk::CommandBuffer cmd) noexcept {
    const vk::MemoryBarrier2 after{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eVertexShader |
                        vk::PipelineStageFlagBits2::eTessellationControlShader |
                        vk::PipelineStageFlagBits2::eTessellationEvaluationShader |
                        vk::PipelineStageFlagBits2::eGeometryShader |
                        vk::PipelineStageFlagBits2::eFragmentShader |
                        vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                         vk::AccessFlagBits2::eUniformRead |
                         vk::AccessFlagBits2::eShaderWrite,
    };
    cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after});
}

} // namespace

bool PreDispatchCompactEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT");
    return on;
}

void EnqueuePreDispatch(std::span<const SlotChunk> chunks, u64 table_epoch,
                        u64 invalidation_epoch, vk::DescriptorSet ready_set) noexcept {
    if (!PrepArenaAvailable() || chunks.empty()) {
        return;
    }
    // A queued wave is optional work: while the prep module waits for deleted plans to retire
    // or for an epoch sync, queueing it would dispatch rows under a table the module cannot
    // vouch for. The flush below still prepares the batch's own chunks.
    if (!V2Ready::SafeForGpu()) {
        return;
    }
    std::scoped_lock lock{me->pool.predispatch_mutex};
    for (const SlotChunk& chunk : chunks) {
        if (chunk.count == 0 || chunk.first_slot >= kPrepCapacity) {
            continue;
        }
        const u32 c = chunk.first_slot / kPrepChunkSlots;
        me->pool.pending_predispatch.push_back(
            PendingPrepChunk{chunk, me->pool.chunks[c].gen.load(std::memory_order_acquire),
                             table_epoch, invalidation_epoch, ready_set});
    }
    me->pool.pending_predispatch_count.store(u32(me->pool.pending_predispatch.size()),
                                             std::memory_order_release);
}

bool AreChunksPreDispatched(std::span<const SlotChunk> chunks, u64 table_epoch,
                            u64 invalidation_epoch, vk::DescriptorSet ready_set) noexcept {
    if (chunks.empty()) {
        return true;
    }
    if (!PrepArenaAvailable()) {
        return false;
    }
    const u64 resolve_snapshot =
        (HostPrepEnabled() && me->buffer_cache != nullptr)
            ? V2Ready::ResolveSnapshot(*me->buffer_cache)
            : 0;
    const bool require_vram_synced = me->dgpu_vram_rows;
    for (const SlotChunk& chunk : chunks) {
        if (chunk.count == 0) {
            continue;
        }
        if (chunk.first_slot >= kPrepCapacity) {
            return false;
        }
        const u32 c = chunk.first_slot / kPrepChunkSlots;
        if (PrepChunkPool::TryMatchHostPreppedLockFree(me->pool.chunks[c], table_epoch,
                                                       invalidation_epoch, ready_set,
                                                       resolve_snapshot, require_vram_synced)) {
            continue;
        }
        // The dispatch hint is written by PreDispatchReadyChunks under this same lock: reading
        // tick/dispatched_* together cannot see a half-marked or half-cleared chunk.
        std::scoped_lock lk{me->pool.LockFor(c)};
        const PrepChunkPool::Chunk& slot = me->pool.chunks[c];
        // A published span's chunk is still the recording: a submitted tick means this span was
        // already tracked for retirement and no live secondary names the chunk any more.
        if (slot.tick.load(std::memory_order_relaxed) != kRecordingTick ||
            PrepChunkPool::NeedsDispatchLocked(slot, table_epoch, invalidation_epoch, ready_set,
                                               resolve_snapshot) ||
            (require_vram_synced && PrepChunkPool::NeedsVramSyncLocked(slot))) {
            return false;
        }
    }
    return true;
}

PreDispatchResult PreDispatchReadyChunks(Scheduler& scheduler, vk::DescriptorSet ready_set,
                                         u64 table_epoch, u64 invalidation_epoch,
                                         std::span<const SlotChunk> required_chunks) noexcept {
    PreDispatchResult result{};
    if (!PrepArenaAvailable()) {
        return result;
    }
    // The game threads recorded their rows against the pass environment they last saw; the
    // pass's own PreparePass (and any table republication since) may have moved the epoch or the
    // masks the compute lookup compares an entry against (ready_flat_prep.comp: entry_epoch ==
    // epoch). Stage B rewrites the same fields right before its dispatch; a D1 batch would
    // otherwise look up under a stale epoch and turn the draw's T#/S# into misses. The dispatch
    // and its chunk bookkeeping use the live environment too, so a re-dispatch is not skipped as
    // already prepared under an epoch the tables no longer carry.
    if (V2Ready::Available()) {
        table_epoch = V2Ready::PublishedEpoch();
        if (V2Ready::Set()) {
            ready_set = V2Ready::Set();
        }
    }
    const u64 resolve_snapshot =
        (HostPrepEnabled() && me->buffer_cache != nullptr)
            ? V2Ready::ResolveSnapshot(*me->buffer_cache)
            : 0;
    const bool lock_free = bb_cpu_deck_opt() != 0;
    if (lock_free && me->pool.pending_predispatch_count.load(std::memory_order_acquire) == 0) {
        bool all_host_prepped = true;
        u32 host_prepped_chunks = 0;
        for (const SlotChunk& chunk : required_chunks) {
            if (chunk.count == 0) {
                continue;
            }
            if (chunk.first_slot >= kPrepCapacity ||
                !PrepChunkPool::TryMatchHostPreppedLockFree(
                    me->pool.chunks[chunk.first_slot / kPrepChunkSlots], table_epoch,
                    invalidation_epoch, ready_set, resolve_snapshot)) {
                all_host_prepped = false;
                break;
            }
            ++host_prepped_chunks;
        }
        if (all_host_prepped) {
            if (host_prepped_chunks != 0) {
                me->stat_chunks_skipped.fetch_add(host_prepped_chunks, std::memory_order_relaxed);
                if (!me->dgpu_vram_rows && !V2Ready::DefaultFlatOnlyAllowed()) {
                    V2Ready::NoteHostWrite();
                }
            }
            return result;
        }
    }
    std::vector<PendingPrepChunk> queued;
    {
        // The queue is taken under its own lock and the lock is dropped before any chunk stripe
        // is touched: predispatch_mutex and chunk_locks are never held together.
        std::scoped_lock lock{me->pool.predispatch_mutex};
        queued.swap(me->pool.pending_predispatch);
        me->pool.pending_predispatch_count.store(0, std::memory_order_release);
    }
    if (PreDispatchLookaheadEnabled() && V2Ready::SafeForGpu()) {
        CollectPublishedPrepChunks(me->pool, queued);
    }
    struct Target {
        u32 c = 0;
        u32 expect_gen = 0;
        bool is_required = false;
        u32 first_slot = 0;
        u32 count = 0;
    };
    std::vector<Target> targets;
    targets.reserve(queued.size() + required_chunks.size());
    for (const PendingPrepChunk& entry : queued) {
        const SlotChunk& chunk = entry.chunk;
        if (chunk.count == 0 || chunk.first_slot >= kPrepCapacity) {
            continue;
        }
        targets.push_back(Target{chunk.first_slot / kPrepChunkSlots, entry.gen, false,
                                 chunk.first_slot, chunk.count});
    }
    for (const SlotChunk& chunk : required_chunks) {
        if (chunk.count == 0 || chunk.first_slot >= kPrepCapacity) {
            continue;
        }
        // The caller's own live recording: its current generation is the right one, so no
        // unlocked gen snapshot is taken here (it would be stale by the time the lock is held).
        targets.push_back(Target{chunk.first_slot / kPrepChunkSlots, 0, true, chunk.first_slot,
                                 chunk.count});
    }
    if (targets.empty()) {
        return result;
    }
    std::sort(targets.begin(), targets.end(), [](const Target& a, const Target& b) {
        if (a.c != b.c) {
            return a.c < b.c;
        }
        if (a.is_required != b.is_required) {
            return a.is_required < b.is_required;
        }
        if (a.expect_gen != b.expect_gen) {
            return a.expect_gen < b.expect_gen;
        }
        return a.first_slot < b.first_slot;
    });
    std::vector<SlotChunk> exact;
    exact.reserve(targets.size());
    const u64 tick = scheduler.CurrentTick();
    bool dispatched_queued = false;
    for (std::size_t i = 0; i < targets.size();) {
        // One stripe per chunk for the whole group: validate, mark and collect under one lock.
        std::size_t j = i;
        while (j < targets.size() && targets[j].c == targets[i].c) {
            ++j;
        }
        const u32 c = targets[i].c;
        if (PrepChunkPool::TryMatchHostPreppedLockFree(me->pool.chunks[c], table_epoch,
                                                       invalidation_epoch, ready_set,
                                                       resolve_snapshot)) {
            me->stat_chunks_skipped.fetch_add(1, std::memory_order_relaxed);
            if (!me->dgpu_vram_rows && !V2Ready::DefaultFlatOnlyAllowed()) {
                V2Ready::NoteHostWrite();
            }
            i = j;
            continue;
        }
        std::scoped_lock lk{me->pool.LockFor(c)};
        PrepChunkPool::Chunk& slot = me->pool.chunks[c];
        // A chunk recycled for another recording (or submitted since it was queued) makes every
        // entry naming it stale in one go: the tick is the recording's, the epochs and ready set
        // say whether the rows still are.
        if (slot.tick.load(std::memory_order_relaxed) != kRecordingTick ||
            !PrepChunkPool::NeedsDispatchLocked(slot, table_epoch, invalidation_epoch,
                                                ready_set, resolve_snapshot)) {
            if (slot.tick.load(std::memory_order_relaxed) == kRecordingTick &&
                slot.host_prepped.load(std::memory_order_relaxed)) {
                me->stat_chunks_skipped.fetch_add(1, std::memory_order_relaxed);
                if (!me->dgpu_vram_rows && !V2Ready::DefaultFlatOnlyAllowed()) {
                    V2Ready::NoteHostWrite();
                }
            }
            i = j;
            continue;
        }
        if (HostPrepEnabled()) {
            if (!slot.host_prepped.load(std::memory_order_relaxed)) {
                me->stat_not_host_prepped.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (slot.dispatched_table_epoch != table_epoch) {
                    me->stat_stale_table_epoch.fetch_add(1, std::memory_order_relaxed);
                }
                if (slot.dispatched_invalidation_epoch != invalidation_epoch) {
                    me->stat_stale_inv_epoch.fetch_add(1, std::memory_order_relaxed);
                }
                if (slot.dispatched_ready_set != ready_set) {
                    me->stat_stale_ready_set.fetch_add(1, std::memory_order_relaxed);
                }
                if (slot.host_resolve_snapshot != resolve_snapshot) {
                    me->stat_stale_snapshot.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        const u32 current_gen = slot.gen.load(std::memory_order_relaxed);
        bool any = false;
        for (std::size_t k = i; k < j; ++k) {
            const Target& target = targets[k];
            // A queued entry names the recording it saw at enqueue time; a required chunk is
            // the batch's own recording and is identified by the tick, not a gen snapshot.
            if (!target.is_required && target.expect_gen != current_gen) {
                continue;
            }
            any = true;
            dispatched_queued |= !target.is_required;
            exact.push_back(SlotChunk{target.first_slot, target.count});
        }
        if (!any) {
            i = j;
            continue;
        }
        // Mark before recording, under the chunk lock: a Discard racing this wave then parks the
        // chunk on the dispatch tick instead of letting the ring rewrite the inputs under it, and
        // a re-dispatch with a different epoch can no longer be skipped as "already dispatched".
        // The hint never shrinks: an earlier tick of a later wave keeps the older, later tick.
        const bool was_host_prepped = slot.host_prepped.load(std::memory_order_relaxed);
        const bool snapshot_moved = was_host_prepped && slot.host_resolve_snapshot != resolve_snapshot;
        if (snapshot_moved) {
            for (std::size_t k = i; k < j; ++k) {
                const Target& target = targets[k];
                if (!target.is_required && target.expect_gen != current_gen) {
                    continue;
                }
                for (u32 off = 0; off < target.count; ++off) {
                    if (auto* inp = InputPtr(target.first_slot + off); inp != nullptr) {
                        inp->flags &= ~Shader::AbiV2::ReadyGpuPrepInputVerify;
                    }
                }
                FlushInputs(target.first_slot, target.count);
            }
        }
        const u64 mark_tick = tick != 0 ? tick : 1;
        const u64 existing = slot.dispatched_tick.load(std::memory_order_relaxed);
        const u32 s = slot.host_prep_seq.load(std::memory_order_relaxed);
        slot.host_prep_seq.store(s + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acq_rel);
        slot.vram_synced_seq.store(0, std::memory_order_relaxed);
        slot.host_inputs_omitted.store(false, std::memory_order_relaxed);
        slot.host_prepped.store(false, std::memory_order_relaxed);
        slot.host_resolve_snapshot = resolve_snapshot;
        slot.dispatched_table_epoch = table_epoch;
        slot.dispatched_invalidation_epoch = invalidation_epoch;
        slot.dispatched_ready_set = ready_set;
        slot.host_prep_seq.store(s + 2, std::memory_order_release);
        slot.dispatched_tick.store(std::max(mark_tick, existing), std::memory_order_release);
        ++result.chunks;
        i = j;
    }
    if (exact.empty()) {
        return result;
    }
    if (dispatched_queued && tick != 0) {
        me->last_queued_predispatch_tick.store(tick, std::memory_order_release);
    }
    // Merge only what overlaps or touches: a gap is an unwritten slot whose input is garbage,
    // and the prep shader would read it as a draw.
    std::sort(exact.begin(), exact.end(), [](const SlotChunk& a, const SlotChunk& b) {
        return a.first_slot < b.first_slot;
    });
    std::vector<SlotChunk> merged;
    merged.reserve(exact.size());
    for (const SlotChunk& chunk : exact) {
        if (!merged.empty()) {
            const u32 prev_end = merged.back().first_slot + merged.back().count;
            const u32 end = chunk.first_slot + chunk.count;
            if (chunk.first_slot <= prev_end) {
                merged.back().count = std::max(prev_end, end) - merged.back().first_slot;
                continue;
            }
        }
        merged.push_back(chunk);
    }
    // The slots being dispatched carry the epoch/masks the shader's table lookup compares with:
    // patch them to the live values before the dispatch records.
    RefreshInputEnv(merged);
    std::vector<SlotChunk> coalesced;
    CoalesceSlotChunks(merged, coalesced);
    if (coalesced.empty()) {
        return result;
    }
    result.waves = 1;
    const u64 single_rows_bda = me->rows->BufferDeviceAddress();
    const u64 multi_rows_bda = me->multi_rows ? me->multi_rows->BufferDeviceAddress() : 0;
    if (multi_rows_bda != 0) {
        std::vector<u32> single_slots;
        std::vector<u32> multi_slots;
        for (const SlotChunk& chunk : coalesced) {
            for (u32 k = 0; k < chunk.count; ++k) {
                const u32 slot = chunk.first_slot + k;
                const auto* rec = InputPtr(slot);
                if (rec != nullptr && (rec->flags & kInputMultistageFlag) != 0u) {
                    multi_slots.push_back(slot);
                } else {
                    single_slots.push_back(slot);
                }
            }
        }
        if (!multi_slots.empty()) {
            const u32 total = u32(single_slots.size() + multi_slots.size());
            if (total <= kSlotListSegmentCapacity && me->slot_list && me->slot_list->Valid() &&
                me->slot_list->mapped_data.size() >= u64(kSlotListCapacity) * sizeof(u32) &&
                V2Ready::GpuPrepAvailable()) {
                Semaphore* const sem = scheduler.GetWorkSemaphore();
                const u64 done = std::max(me->pool.completed_tick.load(std::memory_order_acquire),
                                          sem != nullptr ? sem->KnownGpuTick() : 0);
                std::scoped_lock lock{me->slot_list_mutex};
                u32 base_index = 0;
                u32 seg = 0;
                if (me->slot_ring.TryAlloc(total, tick, done, base_index, seg)) {
                    u32* const dst =
                        reinterpret_cast<u32*>(me->slot_list->mapped_data.data()) + base_index;
                    const u32 single_count = u32(single_slots.size());
                    const u32 multi_count = u32(multi_slots.size());
                    if (single_count != 0) {
                        std::memcpy(dst, single_slots.data(), single_count * sizeof(u32));
                    }
                    std::memcpy(dst + single_count, multi_slots.data(), multi_count * sizeof(u32));
                    me->slot_list->Flush(u64(base_index) * sizeof(u32),
                                         u64(total) * sizeof(u32));
                    const u64 single_bda =
                        me->slot_list->BufferDeviceAddress() + u64(base_index) * sizeof(u32);
                    const u64 multi_bda = single_bda + u64(single_count) * sizeof(u32);
                    const u32 dispatches = (single_count != 0 ? 1u : 0u) + 1u;
                    const bool need_transfer = ConsumePrepTransferDirty();
                    scheduler.RecordInternal(
                        "internal dispatch: prep arena multistage slot list", 0,
                        (single_count + 63) / 64 + (multi_count + 63) / 64,
                        [single_bda, single_count, single_rows_bda, multi_bda, multi_count,
                         multi_rows_bda, ready_set, need_transfer](vk::CommandBuffer cmdbuf) {
                            bool transfer_pending = need_transfer;
                            if (single_count != 0) {
                                DispatchSlotListVk(cmdbuf, ready_set, single_bda, single_count,
                                                   single_rows_bda, transfer_pending);
                                transfer_pending = false;
                            }
                            DispatchSlotListVk(cmdbuf, ready_set, multi_bda, multi_count,
                                               multi_rows_bda, transfer_pending);
                            EmitPrepBarrier(cmdbuf);
                        });
                    result.dispatches = dispatches;
                    return result;
                }
            }
            // Fallback when slot_list cannot fit the wave: dispatch per-slot chunks by kind.
            auto make_runs = [](const std::vector<u32>& slots) {
                std::vector<SlotChunk> runs;
                for (const u32 s : slots) {
                    if (!runs.empty() && runs.back().first_slot + runs.back().count == s) {
                        ++runs.back().count;
                    } else {
                        runs.push_back(SlotChunk{s, 1});
                    }
                }
                return runs;
            };
            std::vector<SlotChunk> single_runs = make_runs(single_slots);
            std::vector<SlotChunk> multi_runs = make_runs(multi_slots);
            result.dispatches = u32(single_runs.size() + multi_runs.size());
            const bool need_transfer = ConsumePrepTransferDirty();
            scheduler.RecordInternal(
                "internal dispatch: prep arena multistage chunks", 0, 0,
                [s_runs = std::move(single_runs), m_runs = std::move(multi_runs),
                 single_rows_bda, multi_rows_bda, ready_set,
                 need_transfer](vk::CommandBuffer cmdbuf) {
                    bool transfer_pending = need_transfer;
                    if (!s_runs.empty()) {
                        DispatchChunks(cmdbuf, ready_set, s_runs, single_rows_bda,
                                       transfer_pending);
                        transfer_pending = false;
                    }
                    if (!m_runs.empty()) {
                        DispatchChunks(cmdbuf, ready_set, m_runs, multi_rows_bda,
                                       transfer_pending);
                    }
                });
            return result;
        }
    }
    // BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT: the coalesced runs of a wave still leave the gaps
    // their partial tails created; a packed slot list lets one dispatch cover every run.
    u32 total_draws = 0;
    bool compact = PreDispatchCompactEnabled() && coalesced.size() > 1 && me->slot_list &&
                   me->slot_list->Valid() &&
                   me->slot_list->mapped_data.size() >= u64(kSlotListCapacity) * sizeof(u32) &&
                   V2Ready::GpuPrepAvailable();
    for (std::size_t i = 0; compact && i < coalesced.size(); ++i) {
        if (total_draws + coalesced[i].count > kSlotListSegmentCapacity) {
            compact = false; // a wave wider than one segment keeps the per-run dispatches
            break;
        }
        total_draws += coalesced[i].count;
    }
    if (compact && total_draws != 0) {
        // The list is reused once the tick that read it completed: the pool's frontier is
        // refreshed by RetireCompleted, the semaphore is the same source without a driver call.
        Semaphore* const sem = scheduler.GetWorkSemaphore();
        const u64 done = std::max(me->pool.completed_tick.load(std::memory_order_acquire),
                                  sem != nullptr ? sem->KnownGpuTick() : 0);
        std::scoped_lock lock{me->slot_list_mutex};
        u32 base_index = 0;
        u32 seg = 0;
        if (me->slot_ring.TryAlloc(total_draws, tick, done, base_index, seg)) {
            u32* const dst = reinterpret_cast<u32*>(me->slot_list->mapped_data.data()) +
                             base_index;
            u32 at = 0;
            for (const SlotChunk& chunk : coalesced) {
                for (u32 k = 0; k < chunk.count; ++k) {
                    const u32 s = chunk.first_slot + k;
                    dst[at++] = s;
                    if (const auto* r = InputPtr(s);
                        r != nullptr && (r->ce_override_bda_lo != 0 || r->ce_override_bda_hi != 0)) {
                        V2ReadyCeRing::NotePrepDispatch();
                    }
                }
            }
            me->slot_list->Flush(u64(base_index) * sizeof(u32), u64(total_draws) * sizeof(u32));
            const u64 slot_list_bda =
                me->slot_list->BufferDeviceAddress() + u64(base_index) * sizeof(u32);
            const u32 count = total_draws;
            static const bool prep_profile = bb_env_on("BB_GPU_PROFILE_PREP") != 0;
            if (prep_profile) {
                if (auto* profiler = GpuProfiler::Get(); profiler != nullptr && profiler->Current() != 0) {
                    profiler->Mark(0x5B342ull, [] {
                        return std::string{"prep arena slot list (ready_flat_prep.comp + barriers)"};
                    });
                }
            }
            const bool need_transfer = ConsumePrepTransferDirty();
            scheduler.RecordInternal("internal dispatch: prep arena slot list", 0, (count + 63) / 64,
                                    [slot_list_bda, count, single_rows_bda,
                                     ready_set, need_transfer](vk::CommandBuffer cmdbuf) {
                DispatchSlotListVk(cmdbuf, ready_set, slot_list_bda, count, single_rows_bda,
                                   need_transfer);
                EmitPrepBarrier(cmdbuf);
            });
            result.dispatches = 1;
            return result;
        }
    }
    result.dispatches = u32(coalesced.size());
    for (const SlotChunk& chunk : coalesced) {
        for (u32 k = 0; k < chunk.count; ++k) {
            if (const auto* r = InputPtr(chunk.first_slot + k);
                r != nullptr && (r->ce_override_bda_lo != 0 || r->ce_override_bda_hi != 0)) {
                V2ReadyCeRing::NotePrepDispatch();
            }
        }
    }
    static const bool prep_profile = bb_env_on("BB_GPU_PROFILE_PREP") != 0;
    if (prep_profile) {
        if (auto* profiler = GpuProfiler::Get(); profiler != nullptr && profiler->Current() != 0) {
            profiler->Mark(0x5B343ull, [] {
                return std::string{"prep arena chunks (ready_flat_prep.comp + barriers)"};
            });
        }
    }
    const bool need_transfer = ConsumePrepTransferDirty();
    scheduler.RecordInternal("internal dispatch: prep arena chunks", 0, 0,
                            [chunks = std::move(coalesced), single_rows_bda,
                      ready_set, need_transfer](vk::CommandBuffer cmdbuf) {
        DispatchChunks(cmdbuf, ready_set, chunks, single_rows_bda, need_transfer);
    });
    return result;
}

void SyncHostPreppedRows(Scheduler& scheduler,
                         std::span<const SlotChunk> required_chunks) noexcept {
    if (!DgpuHostPrepVramRowsActive() || !me->host_rows) {
        return;
    }
    static const bool per_slot_vram_sync = !bb_env_off("BB_DGPU_DIRECT_ROW_VRAM_SYNC_FIX");
    const bool direct_bindless_dirty =
        V2DirectBindless::FastEnabled() &&
        (per_slot_vram_sync ? V2DirectBindless::HasAnyDirectVramDirty(required_chunks)
                            : V2DirectBindless::HasPendingHostRowWrites());
    if (me->pool.pending_vram_sync_count.load(std::memory_order_acquire) == 0 &&
        !direct_bindless_dirty) {
        bool any_needed = false;
        for (const SlotChunk& chunk : required_chunks) {
            if (chunk.count == 0 || chunk.first_slot >= kPrepCapacity) {
                continue;
            }
            const PrepChunkPool::Chunk& slot =
                me->pool.chunks[chunk.first_slot / kPrepChunkSlots];
            if (slot.host_prepped.load(std::memory_order_acquire) &&
                slot.vram_synced_seq.load(std::memory_order_acquire) !=
                    slot.host_prep_seq.load(std::memory_order_acquire)) {
                any_needed = true;
                break;
            }
        }
        if (!any_needed) {
            return;
        }
    }

    std::vector<std::pair<u32, u32>> queued;
    {
        std::scoped_lock lk{me->pool.vram_sync_mutex};
        queued.swap(me->pool.pending_vram_sync);
        me->pool.pending_vram_sync_count.store(0, std::memory_order_release);
    }

    struct SyncCandidate {
        u32 c = 0;
        u32 expect_gen = 0;
        bool is_required = false;
    };
    std::vector<SyncCandidate> candidates;
    candidates.reserve(queued.size() + required_chunks.size());
    for (const auto& [c, gen] : queued) {
        if (c < kPrepNumChunks) {
            candidates.push_back(SyncCandidate{c, gen, false});
        }
    }
    for (const SlotChunk& chunk : required_chunks) {
        if (chunk.count != 0 && chunk.first_slot < kPrepCapacity) {
            candidates.push_back(SyncCandidate{chunk.first_slot / kPrepChunkSlots, 0u, true});
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const SyncCandidate& a, const SyncCandidate& b) {
                  if (a.c != b.c) {
                      return a.c < b.c;
                  }
                  if (a.is_required != b.is_required) {
                      return a.is_required > b.is_required;
                  }
                  return a.expect_gen > b.expect_gen;
              });

    const u64 tick = scheduler.CurrentTick();
    const u64 mark_tick = tick != 0 ? tick : 1;
    std::vector<SlotChunk> raw_chunks;
    raw_chunks.reserve(candidates.size() + 4);

    for (std::size_t i = 0; i < candidates.size();) {
        const u32 c = candidates[i].c;
        bool has_required = false;
        u32 latest_gen = 0;
        std::size_t j = i;
        while (j < candidates.size() && candidates[j].c == c) {
            has_required |= candidates[j].is_required;
            latest_gen = std::max(latest_gen, candidates[j].expect_gen);
            ++j;
        }
        i = j;

        std::scoped_lock lk{me->pool.LockFor(c)};
        PrepChunkPool::Chunk& slot = me->pool.chunks[c];
        if (slot.tick.load(std::memory_order_relaxed) != kRecordingTick) {
            continue;
        }
        if (!has_required && slot.gen.load(std::memory_order_relaxed) != latest_gen) {
            continue;
        }
        if (!PrepChunkPool::NeedsVramSyncLocked(slot)) {
            continue;
        }
        const u32 live = slot.live_mask.load(std::memory_order_relaxed);
        const u32 count =
            live != 0 ? std::min<u32>(32u - u32(std::countl_zero(live)), kPrepChunkSlots)
                      : kPrepChunkSlots;
        raw_chunks.push_back(SlotChunk{c * kPrepChunkSlots, count});
        slot.vram_synced_seq.store(slot.host_prep_seq.load(std::memory_order_relaxed),
                                   std::memory_order_release);
        const u64 existing = slot.dispatched_tick.load(std::memory_order_relaxed);
        slot.dispatched_tick.store(std::max(mark_tick, existing), std::memory_order_release);
    }

    if (direct_bindless_dirty &&
        (per_slot_vram_sync || V2DirectBindless::ConsumePendingHostRowWritesForBatch(tick))) {
        for (const SlotChunk& chunk : required_chunks) {
            u32 run_start = 0;
            u32 run_len = 0;
            for (u32 k = 0; k < chunk.count; ++k) {
                const u32 s = chunk.first_slot + k;
                const bool need_slot =
                    s < kPrepCapacity &&
                    (per_slot_vram_sync ? V2DirectBindless::ConsumeSlotDirectVramDirty(s)
                                        : V2DirectBindless::IsSlotDirectReady(s));
                if (need_slot) {
                    if (run_len == 0) {
                        run_start = s;
                    }
                    ++run_len;
                } else if (run_len != 0) {
                    raw_chunks.push_back(SlotChunk{run_start, run_len});
                    run_len = 0;
                }
            }
            if (run_len != 0) {
                raw_chunks.push_back(SlotChunk{run_start, run_len});
            }
        }
    }

    if (raw_chunks.empty()) {
        return;
    }

    // Merge overlapping or adjacent slot ranges before issuing vkCmdCopyBuffer.
    std::sort(raw_chunks.begin(), raw_chunks.end(),
              [](const SlotChunk& a, const SlotChunk& b) { return a.first_slot < b.first_slot; });
    std::vector<SlotChunk> coalesced;
    coalesced.reserve(raw_chunks.size());
    for (const SlotChunk& chunk : raw_chunks) {
        if (chunk.count == 0) {
            continue;
        }
        if (!coalesced.empty()) {
            const u32 prev_end = coalesced.back().first_slot + coalesced.back().count;
            const u32 end = chunk.first_slot + chunk.count;
            if (chunk.first_slot <= prev_end) {
                coalesced.back().count = std::max(prev_end, end) - coalesced.back().first_slot;
                continue;
            }
        }
        coalesced.push_back(chunk);
    }
    if (coalesced.empty()) {
        return;
    }

    const u32 single_stride =
        Shader::AbiV2::ReadyGpuRowBytes(false, ShaderV2::ReadyNestedSrtWanted());
    std::vector<vk::BufferCopy> single_copies;
    single_copies.reserve(coalesced.size());
    u64 total_bytes = 0;
    for (const SlotChunk& c : coalesced) {
        const u64 off = u64(c.first_slot) * single_stride;
        const u64 sz = u64(c.count) * single_stride;
        single_copies.push_back(vk::BufferCopy{.srcOffset = off, .dstOffset = off, .size = sz});
        total_bytes += sz;
    }

    std::vector<vk::BufferCopy> multi_copies;
    if (me->host_multi_rows && me->multi_rows && !me->multi_row_for_slot.empty()) {
        std::vector<u32> mrows;
        {
            std::scoped_lock lk{me->multi_pool_mutex};
            for (const SlotChunk& c : coalesced) {
                const u32 end = std::min(c.first_slot + c.count, kCapacity);
                for (u32 s = c.first_slot; s < end; ++s) {
                    const u32 r = me->multi_row_for_slot[s];
                    if (r != kInvalidMultiRow) {
                        mrows.push_back(r);
                    }
                }
            }
        }
        if (!mrows.empty()) {
            std::sort(mrows.begin(), mrows.end());
            mrows.erase(std::unique(mrows.begin(), mrows.end()), mrows.end());
            const u32 multi_stride =
                Shader::AbiV2::ReadyGpuRowBytes(true, ShaderV2::ReadyNestedSrtWanted());
            u32 run_start = mrows[0];
            u32 run_len = 1;
            for (std::size_t i = 1; i < mrows.size(); ++i) {
                if (mrows[i] == run_start + run_len) {
                    ++run_len;
                } else {
                    const u64 off = u64(run_start) * multi_stride;
                    const u64 sz = u64(run_len) * multi_stride;
                    multi_copies.push_back(
                        vk::BufferCopy{.srcOffset = off, .dstOffset = off, .size = sz});
                    total_bytes += sz;
                    run_start = mrows[i];
                    run_len = 1;
                }
            }
            const u64 off = u64(run_start) * multi_stride;
            const u64 sz = u64(run_len) * multi_stride;
            multi_copies.push_back(
                vk::BufferCopy{.srcOffset = off, .dstOffset = off, .size = sz});
            total_bytes += sz;
        }
    }

    const vk::Buffer src_single = me->host_rows->Handle();
    const vk::Buffer dst_single = me->rows->Handle();
    const vk::Buffer src_multi =
        me->host_multi_rows ? me->host_multi_rows->Handle() : vk::Buffer{};
    const vk::Buffer dst_multi = me->multi_rows ? me->multi_rows->Handle() : vk::Buffer{};

    scheduler.RecordInternal(
        "internal copy: prep arena host rows", total_bytes,
        [src_single, dst_single, src_multi, dst_multi,
         s_copies = std::move(single_copies),
         m_copies = std::move(multi_copies)](vk::CommandBuffer cmd) {
            const vk::MemoryBarrier2 before{
                .srcStageMask = vk::PipelineStageFlagBits2::eHost,
                .srcAccessMask = vk::AccessFlagBits2::eHostWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eCopy |
                                vk::PipelineStageFlagBits2::eTransfer,
                .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
            };
            cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &before});
            if (!s_copies.empty()) {
                cmd.copyBuffer(src_single, dst_single, s_copies);
            }
            if (!m_copies.empty() && src_multi && dst_multi) {
                cmd.copyBuffer(src_multi, dst_multi, m_copies);
            }
            const vk::MemoryBarrier2 after{
                .srcStageMask = vk::PipelineStageFlagBits2::eCopy |
                                vk::PipelineStageFlagBits2::eTransfer,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eVertexShader |
                                vk::PipelineStageFlagBits2::eTessellationControlShader |
                                vk::PipelineStageFlagBits2::eTessellationEvaluationShader |
                                vk::PipelineStageFlagBits2::eGeometryShader |
                                vk::PipelineStageFlagBits2::eFragmentShader |
                                vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                                 vk::AccessFlagBits2::eUniformRead,
            };
            cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &after});
        });
}

} // namespace Vulkan::GameVkDirect
