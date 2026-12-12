// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

#include "platforms/ps4/render/game_vk_idle_flush.h"
#include "render/compute_dispatch_cache.h"
#include "render/game_vk_prep_arena.h"
#include "render/scheduler.h"

namespace {

using Vulkan::IsCompatibleUnusedColorDepthState;
using Vulkan::RenderAttachment;
using Vulkan::RenderState;
using Vulkan::ShouldCoalesceDgpuDrainFlush;
using Vulkan::ShouldCoalesceDrainFlush;
using Vulkan::DirectCompute::CompactCopyControlWords;
using Vulkan::DirectCompute::CopyControlWord;
using Vulkan::DirectCompute::CopyRangeList;
using Vulkan::DirectCompute::CopySummaryScratch;
using Vulkan::DirectCompute::ExtractCopyShaderSummaryRaw;
using Vulkan::GameVkDirect::kPrepChunkSlots;
using Vulkan::GameVkDirect::kRecordingTick;
using Vulkan::GameVkDirect::PrepChunkPool;

vk::ImageView FakeView(uintptr_t v) {
    VkImageView raw = reinterpret_cast<VkImageView>(v);
    return vk::ImageView{raw};
}

void TestUnusedColorDepthPassKeepOpen() {
    RenderState gbuf{};
    gbuf.width = 1280;
    gbuf.height = 544;
    gbuf.num_layers = 1;
    gbuf.num_color_attachments = 8;
    for (u32 i = 0; i < 8; ++i) {
        gbuf.color_attachments[i].image_view = FakeView(0x1000 + i);
        gbuf.color_attachments[i].image_layout = vk::ImageLayout::eColorAttachmentOptimal;
    }
    gbuf.depth_stencil_attachment.image_view = FakeView(0x9000);
    gbuf.depth_stencil_attachment.image_layout = vk::ImageLayout::eDepthStencilAttachmentOptimal;
    gbuf.depth_stencil_attachment.has_depth = 1;
    gbuf.depth_stencil_attachment.has_stencil = 1;

    // Case 1: 0-color depth-only draw matches with or without dynamic write mask.
    RenderState d0{};
    d0.width = 1280;
    d0.height = 544;
    d0.num_layers = 1;
    d0.num_color_attachments = 0;
    d0.depth_stencil_attachment = gbuf.depth_stencil_attachment;
    assert(IsCompatibleUnusedColorDepthState(gbuf, d0, false));
    assert(IsCompatibleUnusedColorDepthState(gbuf, d0, true));

    // Case 2: [- ] depth-only draw with 1 null-view color slot (e.g. ps 9837d1c8 mrt_mask=1,
    // CB_COLOR_CONTROL=Disable) keeps the 8-MRT pass open iff dynamic colorWriteMaskEXT is active.
    RenderState d1_null = d0;
    d1_null.num_color_attachments = 1;
    d1_null.color_attachments[0] = RenderAttachment{};
    assert(!IsCompatibleUnusedColorDepthState(gbuf, d1_null, false));
    assert(IsCompatibleUnusedColorDepthState(gbuf, d1_null, true));

    // Case 3: A non-null color view or depth clear or layout mismatch must NOT match.
    RenderState d1_live = d1_null;
    d1_live.color_attachments[0].image_view = FakeView(0x2000);
    assert(!IsCompatibleUnusedColorDepthState(gbuf, d1_live, true));

    RenderState d1_clear = d1_null;
    d1_clear.depth_stencil_attachment.depth_clear = 1;
    assert(!IsCompatibleUnusedColorDepthState(gbuf, d1_clear, true));

    RenderState d1_ro = d1_null;
    d1_ro.depth_stencil_attachment.image_layout = vk::ImageLayout::eDepthStencilReadOnlyOptimal;
    assert(!IsCompatibleUnusedColorDepthState(gbuf, d1_ro, true));
}

void TestHostPrepVramSyncSeqlock() {
    PrepChunkPool pool;
    pool.Initialize();
    u32 first_slot = 0;
    assert(pool.Reserve(16, first_slot));
    const u32 c = first_slot / kPrepChunkSlots;
    PrepChunkPool::Chunk& slot = pool.chunks[c];
    assert(slot.tick.load() == kRecordingTick);
    assert(slot.vram_synced_seq.load() == 0);

    // Simulate MarkChunkHostPrepped:
    slot.host_prep_seq.store(1);
    slot.dispatched_table_epoch = 7;
    slot.dispatched_invalidation_epoch = 3;
    slot.host_resolve_snapshot = 0xABCDull;
    slot.vram_synced_seq.store(0);
    slot.host_prepped.store(true);
    slot.host_prep_seq.store(2);

    // Without require_vram_synced (UMA): ready immediately.
    // With require_vram_synced (dGPU VRAM rows): false until SyncHostPreppedRows uploads seq 2.
    assert(PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 3, vk::DescriptorSet{}, 0xABCDull,
                                                      false));
    assert(!PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 3, vk::DescriptorSet{}, 0xABCDull,
                                                       true));
    assert(PrepChunkPool::NeedsVramSyncLocked(slot));

    // Simulate SyncHostPreppedRows at tick 42:
    slot.vram_synced_seq.store(slot.host_prep_seq.load());
    slot.dispatched_tick.store(42);
    assert(!PrepChunkPool::NeedsVramSyncLocked(slot));
    assert(PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 3, vk::DescriptorSet{}, 0xABCDull,
                                                      true));

    // Simulate WriteInputMotionParam patching host row -> bumps host_prep_seq to 4, invalidating sync:
    slot.host_prep_seq.store(4);
    assert(PrepChunkPool::NeedsVramSyncLocked(slot));
    assert(!PrepChunkPool::TryMatchHostPreppedLockFree(slot, 7, 3, vk::DescriptorSet{}, 0xABCDull,
                                                       true));

    // The table epoch stays fixed while a mirror moves. GPU-prepared rows
    // need a new dispatch, but rows without inputs must stay on the host.
    slot.host_inputs_omitted.store(true);
    assert(!PrepChunkPool::NeedsDispatchLocked(slot, 7, 3, {}, 0xABCEull));
    slot.host_inputs_omitted.store(false);
    slot.host_prepped.store(false);
    assert(!PrepChunkPool::NeedsDispatchLocked(slot, 7, 3, {}, 0xABCDull));
    assert(PrepChunkPool::NeedsDispatchLocked(slot, 7, 3, {}, 0xABCEull));

    // Discard parks the chunk on dispatched_tick=42 until RetireUpTo(42) finishes on GPU.
    pool.Discard(first_slot, 16);
    assert(slot.tick.load() == 42);
    pool.RetireUpTo(41);
    assert(slot.tick.load() == 42);
    pool.RetireUpTo(42);
    assert(slot.tick.load() == 0);
}

void TestCopyShaderControlDedup() {
    // Simulate a 1024-group FD4 copy dispatch with 12 distinct copies and 1012 repeated tail entries.
    std::vector<CopyControlWord> raw(1024);
    for (u32 i = 0; i < 12; ++i) {
        raw[i] = CopyControlWord{.dst_idx = i * 16u, .src_idx = i * 16u, .end = 3u};
    }
    for (u32 i = 12; i < 1024; ++i) {
        raw[i] = raw[11];
    }
    CopyRangeList writes, src_ranges, dst_ranges;
    CopySummaryScratch scratch;
    assert(ExtractCopyShaderSummaryRaw(raw.data(), 1024, 0x100000ull, 16, 0x200000ull, 16, 256,
                                       65536, true, true, writes, src_ranges, dst_ranges, scratch,
                                       true));
    assert(scratch.compacted_ctl.size() == 12);
    assert(writes.size() == 1);
    assert(writes[0].first == 0x200000ull);
    assert(writes[0].second == (11ull * 16ull + 4ull) * 16ull);

    // Distinct entries leave compacted_ctl empty (zero stream-buffer copy overhead).
    std::vector<CopyControlWord> uniq = {
        {0, 0, 3},
        {8, 8, 3},
        {16, 16, 3},
    };
    std::vector<CopyControlWord> out;
    assert(CompactCopyControlWords(uniq.data(), 3, out) == 3);
    assert(out.empty());
}

void TestDgpuDrainCoalescePolicy() {
    assert(ShouldCoalesceDgpuDrainFlush(0, 0));
    assert(ShouldCoalesceDgpuDrainFlush(255, 499));
    assert(!ShouldCoalesceDgpuDrainFlush(256, 100));
    assert(!ShouldCoalesceDgpuDrainFlush(32, 500));
    // Deck policy unchanged:
    assert(ShouldCoalesceDrainFlush(191, 999));
    assert(!ShouldCoalesceDrainFlush(192, 100));
}

} // namespace

int main() {
    TestUnusedColorDepthPassKeepOpen();
    TestHostPrepVramSyncSeqlock();
    TestCopyShaderControlDedup();
    TestDgpuDrainCoalescePolicy();
    std::printf("test_task2_dgpu_120_to_200fps: ALL PASSED\n");
    return 0;
}
