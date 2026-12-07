// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_READY on discrete GPUs: the host-write barrier one-shot state, the device-class
// default for the flat-only arm, the RDNA 3 K$/uniform-read barrier masks, and the USWC
// write-combine drain predicate.
#include <cstdio>

#include "buffers/buffer.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/v2_ready.h"
#include "shim/bb_env.h"

int main() {
    int failures = 0;
    const auto expect = [&failures](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };

    // Device class drives the automatic flat-only arm: UMA may drop the page-table fallback,
    // a discrete GPU must keep it while host-written rows live in system memory.
    Vulkan::V2Ready::SetDefaultFlatOnlyAllowedForTest(-1);
    Vulkan::V2Ready::NoteDeviceIntegrated(true);
    expect(Vulkan::V2Ready::DefaultFlatOnlyAllowed(), "integrated device allows the flat-only arm");
    Vulkan::V2Ready::NoteDeviceIntegrated(false);
    expect(!Vulkan::V2Ready::DefaultFlatOnlyAllowed(),
           "discrete device keeps the page-table fallback");

    // The explicit BB_V2_READY_FLAT_ONLY switch bypasses the device class both ways.
    Vulkan::V2Ready::SetDefaultFlatOnlyAllowedForTest(1);
    expect(Vulkan::V2Ready::DefaultFlatOnlyAllowed(),
           "explicit flat-only override wins on a discrete device");
    Vulkan::V2Ready::SetDefaultFlatOnlyAllowedForTest(0);
    expect(!Vulkan::V2Ready::DefaultFlatOnlyAllowed(),
           "explicit flat-only off wins on an integrated device");
    Vulkan::V2Ready::SetDefaultFlatOnlyAllowedForTest(-1);
    expect(!Vulkan::V2Ready::DefaultFlatOnlyAllowed(), "cleared test override restores the device class");

    // BB_V2_READY_DGPU_FLAT_ONLY: split-range detector starts clear and latches once triggered.
    Vulkan::V2Ready::ResetDgpuSplitFlatForTest();
    expect(!Vulkan::V2Ready::DgpuSplitFlatSeen(), "dGPU split-flat detector starts clear");
    expect(Vulkan::V2Ready::DgpuSplitFlatCount() == 0, "dGPU split-flat count starts at 0");
    Vulkan::V2Ready::NoteDgpuSplitFlat();
    expect(Vulkan::V2Ready::DgpuSplitFlatSeen(), "NoteDgpuSplitFlat latches fallback flag");
    expect(Vulkan::V2Ready::DgpuSplitFlatCount() == 1, "NoteDgpuSplitFlat increments counter");
    Vulkan::V2Ready::ResetDgpuSplitFlatForTest();
    expect(!Vulkan::V2Ready::DgpuSplitFlatSeen(), "ResetDgpuSplitFlatForTest clears fallback flag");

    // A pass on a discrete GPU emits a host barrier only after a host write was noted, exactly
    // once; the integrated path never records one but still consumes the flag.
    expect(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(true), "no host write: no discrete barrier");
    Vulkan::V2Ready::NoteHostWrite();
    expect(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(false),
           "integrated GPU consumes the write without a barrier");
    expect(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(true),
           "integrated consume clears the pending write for the next pass");

    Vulkan::V2Ready::NoteHostWrite();
    expect(Vulkan::V2Ready::ShouldEmitPassHostBarrier(true),
           "pending host write makes the discrete pass emit a barrier");
    expect(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(true),
           "the discrete barrier is emitted only once per write");

    // RDNA 3 reads Ready rows through both LDG and the scalar path: the barrier must cover the
    // uniform read access and all graphics stages, not only eShaderRead.
    const vk::MemoryBarrier2 barrier = Vulkan::V2Ready::MakeReadyHostWriteBarrier();
    expect(barrier.srcStageMask == vk::PipelineStageFlagBits2::eHost, "barrier starts at host");
    expect(barrier.srcAccessMask == vk::AccessFlagBits2::eHostWrite, "barrier waits for host writes");
    expect(barrier.dstStageMask == vk::PipelineStageFlagBits2::eAllGraphics,
           "barrier covers all graphics stages");
    expect(barrier.dstAccessMask == (vk::AccessFlagBits2::eShaderRead |
                                     vk::AccessFlagBits2::eUniformRead),
           "barrier invalidates shader and uniform reads");

    // USWC (mapped, coherent, not host-cached) needs an sfence before a cross-thread submit;
    // host-cached and non-coherent allocations do not.
    expect(VideoCore::NeedsWriteCombineDrain(true, true, false),
           "USWC mapped allocation drains the write-combining buffers");
    expect(!VideoCore::NeedsWriteCombineDrain(true, true, true),
           "host-cached allocation needs no drain");
    expect(!VideoCore::NeedsWriteCombineDrain(true, false, false),
           "non-coherent allocation flushes through VMA instead");
    expect(!VideoCore::NeedsWriteCombineDrain(false, true, false),
           "unmapped allocation has no CPU stores to drain");
    VideoCore::DrainHostWriteCombine();

    // A mirror can retire or move without losing its valid guest blocks. A D1 secondary that
    // captured the old handle must be rejected even when the new mirror contains the same bytes.
    if (bb_env_on("BB_GAME_VK_DIRECT_READ_VB_MIRRORS")) {
        BbLayer::GpuMemory mirror_memory;
        constexpr u64 first_block = 7;
        const u64 block_size = u64{1} << mirror_memory.BlockShift();
        const u64 mirror_address = first_block * block_size;
        mirror_memory.AddMirror(mirror_address, block_size, VK_NULL_HANDLE, 0, nullptr);
        mirror_memory.MarkValid(first_block, first_block + 1);
        const u64 recorded_version = mirror_memory.ValidVersion();
        mirror_memory.RemoveMirror(mirror_address);
        expect(mirror_memory.AllValid(first_block, first_block + 1),
               "removing the mirror preserves the valid-block mask");
        const u64 removed_version = mirror_memory.ValidVersion();
        expect(removed_version != recorded_version, "removing a mirror invalidates recorded handles");
        mirror_memory.AddMirror(mirror_address, block_size, VK_NULL_HANDLE, 0, nullptr);
        expect(mirror_memory.ValidVersion() != removed_version,
               "publishing a replacement mirror advances the version");
    }

    if (failures == 0) {
        std::printf("PASS: v2_ready_dgpu_coherence\n");
    }
    return failures == 0 ? 0 : 1;
}
