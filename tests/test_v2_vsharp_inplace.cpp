// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: verifies that 64-KiB chunk boundaries do not misread, mis-hash, or falsely pass/split
// ranges in BB_V2_VSHARP_INPLACE=verify, MemoryManager::{DirectRead,CopySparseMemory}, and
// BbLayer::GpuMemory::{ResolvePrefix,ResolveInPlace}.
#include "core/memory.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/v2_vsharp_inplace.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <functional>
#include <vector>

extern "C" int (*bb_test_memory_region)(uintptr_t, uintptr_t*, uintptr_t*, int*);
extern "C" uint64_t bb_test_memory_generation;

namespace {

constexpr std::size_t kChunk64K = 65536;
constexpr std::size_t kWindowBytes = 2 * kChunk64K;
constexpr std::size_t kOffsetAcross64K = 0xffe4; // 0x1c (28) bytes below 64 KiB + 20 bytes above
constexpr u64 kVsharpSize = 48;
constexpr u64 kGuestSlabBase = 0x103b430000ull;
constexpr u64 kGuestCrossAddr = kGuestSlabBase + kOffsetAcross64K; // 0x103b43ffe4
constexpr u64 kGuestHeapPhysBase = 0x39400000ull;
constexpr u64 kGuestHeapVaBase = 0x1039400000ull;
constexpr u64 kGuestHeapSize = 152ull * 1024 * 1024;

struct RegionSpec {
    uintptr_t start = 0;
    uintptr_t end = 0;
};

std::vector<RegionSpec> g_regions;

int TestMemoryRegion(uintptr_t addr, uintptr_t* start, uintptr_t* end, int* mapped) {
    for (const RegionSpec& r : g_regions) {
        if (addr >= r.start && addr < r.end) {
            *start = r.start;
            *end = r.end;
            *mapped = 1;
            return 1;
        }
    }
    *start = addr;
    *end = addr + 4096;
    *mapped = 0;
    return 1;
}

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void* AllocAligned64K(std::size_t bytes) {
    void* ptr = nullptr;
    Check(posix_memalign(&ptr, kChunk64K, bytes) == 0 && ptr != nullptr,
          "64-KiB aligned allocation succeeds");
    std::memset(ptr, 0, bytes);
    return ptr;
}

void WriteDcb36With12Tail(u8* dst, u32 tag) {
    const std::array<u32, 12> words = {
        0x00000080u + tag, 0x00000080u, 0x0000000fu, 0x00000000u,
        0x00000060u,       0x00000780u, 0x00000080u, 0x44000000u,
        0x00000000u,       0x00000000u, 0x00000000u, 0x00000000u,
    };
    static_assert(sizeof(words) == kVsharpSize);
    std::memcpy(dst, words.data(), kVsharpSize);
}

bool TranslateSplit64KContiguousPhys(u64 va, u64* phys, u64* end) {
    if (va < kGuestHeapVaBase || va >= kGuestHeapVaBase + kGuestHeapSize) {
        return false;
    }
    *phys = kGuestHeapPhysBase + (va - kGuestHeapVaBase);
    const u64 chunk_end = (va & ~u64{kChunk64K - 1}) + kChunk64K;
    *end = std::min(chunk_end, kGuestHeapVaBase + kGuestHeapSize);
    return true;
}

bool TranslateSplit64KDisjointPhys(u64 va, u64* phys, u64* end) {
    if (va < kGuestSlabBase || va >= kGuestSlabBase + kWindowBytes) {
        return false;
    }
    const u64 chunk = (va - kGuestSlabBase) / kChunk64K;
    const u64 in_chunk = va & u64{kChunk64K - 1};
    // Shift the second 64-KiB chunk physically by an extra 64 KiB so it is non-contiguous.
    *phys = (kGuestSlabBase - 0x1000000000ull) + chunk * (2 * kChunk64K) + in_chunk;
    *end = (va & ~u64{kChunk64K - 1}) + kChunk64K;
    return true;
}

void TestVerifyContiguous64KCrossing(Core::MemoryManager& memory, uintptr_t base) {
    const VAddr target = VAddr(base + kOffsetAcross64K);
    WriteDcb36With12Tail(reinterpret_cast<u8*>(target), 1);

    g_regions = {{base, base + kWindowBytes}};
    bb_test_memory_generation += 2;
    Check(memory.DirectRead(target, kVsharpSize) != nullptr,
          "contiguous 64 KiB straddling range uses DirectRead");

    std::function<void()> pending_check;
    Vulkan::VsharpInPlace::NoteRead(
        memory, target, kVsharpSize, 1,
        [&](std::function<void()> fn) { pending_check = std::move(fn); });
    Check(bool(pending_check), "NoteRead arms callback on tick 1");
    pending_check();
    Check(!Vulkan::VsharpInPlace::IsFallback(target, kVsharpSize),
          "unchanged 64 KiB crossing range stays in place");

    // Simulate guest overwriting only the overhanging EOP label bytes +36..+47 past the 64-KiB
    // boundary (bytes +0..+35 stay untouched), as observed on Bloodborne's 0x103...FFE4+48.
    pending_check = {};
    Vulkan::VsharpInPlace::NoteRead(
        memory, target, kVsharpSize, 2,
        [&](std::function<void()> fn) { pending_check = std::move(fn); });
    Check(bool(pending_check), "NoteRead arms callback on tick 2");
    const u64 one = 1;
    std::memcpy(reinterpret_cast<void*>(target + 36), &one, sizeof(one));
    std::memcpy(reinterpret_cast<void*>(target + 44), &one, 4);
    pending_check();

    Check(Vulkan::VsharpInPlace::IsFallback(target, kVsharpSize),
          "48B tail mutation past 64 KiB boundary triggers verify fallback (DirectRead)");
    Check(Vulkan::VsharpInPlace::IsFallback(VAddr(base + 0xf000), 16),
          "first 4 KiB page before 64 KiB boundary marked unstable");
    Check(Vulkan::VsharpInPlace::IsFallback(VAddr(base + kChunk64K), 16),
          "second 4 KiB page after 64 KiB boundary marked unstable");
}

void TestVerifySplitSparse64KCrossing(Core::MemoryManager& memory, uintptr_t base) {
    const VAddr target = VAddr(base + kOffsetAcross64K);
    WriteDcb36With12Tail(reinterpret_cast<u8*>(target), 2);

    // Report two separate 64-KiB regions so CachedMapped rejects the straddling 48-byte span and
    // forces HashBytes/NoteRead through MemoryManager::CopySparseMemory.
    g_regions = {{base, base + kChunk64K}, {base + kChunk64K, base + kWindowBytes}};
    bb_test_memory_generation += 2;
    Check(memory.DirectRead(target, kVsharpSize) == nullptr,
          "split 64 KiB regions force CopySparseMemory path");

    std::array<u8, kVsharpSize> copy_out{};
    memory.CopySparseMemory(target, copy_out.data(), kVsharpSize);
    Check(std::memcmp(copy_out.data(), reinterpret_cast<const void*>(target), kVsharpSize) == 0,
          "CopySparseMemory copies exact bytes across 64 KiB split");

    std::function<void()> pending_check;
    Vulkan::VsharpInPlace::NoteRead(
        memory, target, kVsharpSize, 3,
        [&](std::function<void()> fn) { pending_check = std::move(fn); });
    Check(bool(pending_check), "NoteRead arms callback on tick 3");
    pending_check();
    Check(!Vulkan::VsharpInPlace::IsFallback(target, kVsharpSize),
          "unchanged split-region 64 KiB crossing range stays in place");

    pending_check = {};
    Vulkan::VsharpInPlace::NoteRead(
        memory, target, kVsharpSize, 4,
        [&](std::function<void()> fn) { pending_check = std::move(fn); });
    Check(bool(pending_check), "NoteRead arms callback on tick 4");
    const u32 marker = 0x12345678u;
    std::memcpy(reinterpret_cast<void*>(target + 44), &marker, sizeof(marker));
    pending_check();

    Check(Vulkan::VsharpInPlace::IsFallback(target, kVsharpSize),
          "48B tail mutation in second 64 KiB region triggers verify fallback (CopySparseMemory)");
}

void TestLayerMemoryResolution64K() {
    auto& layer = BbLayer::GpuMemory::Get();
    const VkBuffer dummy_buf = reinterpret_cast<VkBuffer>(std::uintptr_t{0x10});
    void* const owner1 = reinterpret_cast<void*>(0x2001);
    void* const owner2 = reinterpret_cast<void*>(0x2002);
    void* const owner_heap = reinterpret_cast<void*>(0x2003);

    // Case 1: Two separate 64-KiB guest sources must NOT resolve 48 bytes in place across the cut.
    layer.SetTranslate(TranslateSplit64KContiguousPhys);
    layer.AddGuestSource(kGuestSlabBase - 0x1000000000ull, kChunk64K, dummy_buf, 0, owner1);
    layer.AddGuestSource(kGuestSlabBase - 0x1000000000ull + kChunk64K, kChunk64K, dummy_buf, 0,
                         owner2);

    const auto split_prefix = layer.ResolvePrefix(kGuestCrossAddr, kVsharpSize);
    Check(split_prefix.has_value() && split_prefix->size == 28,
          "ResolvePrefix clips cleanly at 28 bytes when guest sources end at 64 KiB boundary");
    Check(!layer.ResolveInPlace(kGuestCrossAddr, kVsharpSize).has_value(),
          "ResolveInPlace rejects 48B span crossing two separate 64 KiB guest sources");

    layer.RemoveGuestSource(owner1);
    layer.RemoveGuestSource(owner2);

    // Case 2: Single multi-MiB guest source (like Bloodborne's 152 MiB GX heap) with split 64-KiB
    // VMAs that are physically contiguous resolves whole 48 bytes cleanly.
    layer.AddGuestSource(kGuestHeapPhysBase, kGuestHeapSize, dummy_buf, 0, owner_heap);
    const auto whole_span = layer.ResolveInPlace(kGuestCrossAddr, kVsharpSize);
    Check(whole_span.has_value() && whole_span->size == kVsharpSize &&
              whole_span->offset == (kGuestCrossAddr - kGuestHeapVaBase),
          "ResolveInPlace succeeds across 64 KiB VMA boundary inside single contiguous guest chunk");

    // Case 3: Single guest source where physical mapping becomes discontiguous across 64 KiB
    // boundary must clip to 28 bytes and refuse ResolveInPlace.
    layer.SetTranslate(TranslateSplit64KDisjointPhys);
    const auto disjoint_prefix = layer.ResolvePrefix(kGuestCrossAddr, kVsharpSize);
    Check(disjoint_prefix.has_value() && disjoint_prefix->size == 28,
          "ResolvePrefix clips at 28 bytes when physical addresses jump across 64 KiB boundary");
    Check(!layer.ResolveInPlace(kGuestCrossAddr, kVsharpSize).has_value(),
          "ResolveInPlace refuses 48B span when physical mapping jumps across 64 KiB boundary");

    layer.RemoveGuestSource(owner_heap);
    layer.SetTranslate(nullptr);
}

} // namespace

int main() {
    setenv("BB_V2_VSHARP_INPLACE", "verify", 1);
    bb_test_memory_region = TestMemoryRegion;

    void* const arena = AllocAligned64K(2 * kWindowBytes);
    const uintptr_t base1 = reinterpret_cast<uintptr_t>(arena);
    const uintptr_t base2 = base1 + kWindowBytes;

    Core::MemoryManager memory;
    TestVerifyContiguous64KCrossing(memory, base1);
    TestVerifySplitSparse64KCrossing(memory, base2);
    TestLayerMemoryResolution64K();

    bb_test_memory_region = nullptr;
    g_regions.clear();
    std::free(arena);
    std::printf("PASS: v2 V# in-place 64 KiB boundary verify & resolution\n");
    return 0;
}
