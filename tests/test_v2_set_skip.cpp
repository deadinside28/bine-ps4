// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_V2_SET_SKIP's two data dependences, without a GPU:
//  - a descriptor stored in a guest constant table is re-read and compared through
//    V2BindTables::Resolve at check time, so a table rewritten under an unchanged pointer is
//    caught and one whose words cannot be read is refused;
//  - a stage keeps a ring of memos keyed by pipeline, so a pass that alternates pipelines finds
//    each pipeline's previous binding instead of only the immediately previous draw's.
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>

#include "render/v2_bind_tables.h"
#include "render/v2_set_skip.h"
#include "shader/resource.h"
#include "shim/bine_host_bridge.h"

namespace {

// The runtime's guest map: this test's "table" is the static array below.
std::array<u32, 64> guest{};
std::uintptr_t guest_begin = 0;
std::uintptr_t guest_end = 0;

Vulkan::ShaderV2::DescriptorBinding TableDescriptor(u32 dwords, u8 mask,
                                            const std::array<u32, 8>& sources,
                                            const std::array<u32, 8>& offsets) {
    Vulkan::ShaderV2::DescriptorBinding binding{};
    binding.kind = Vulkan::ShaderV2::DescriptorKind::SampledImage;
    binding.dwords = u8(dwords);
    binding.table_mask = mask;
    binding.source = sources;
    binding.table_offset = offsets;
    return binding;
}

std::array<u32, Shader::NUM_USER_DATA_REGS> FlatTablePointer(VAddr table) {
    std::array<u32, Shader::NUM_USER_DATA_REGS> flat{};
    flat[3] = u32(table);
    flat[4] = u32(u64(table) >> 32);
    return flat;
}

struct Memo {
    bool valid = false;
    const void* ctx = nullptr;
    const void* pipeline = nullptr;
    u64 serial = 0;
    u64 pgm = 0;
};

void TestTableWords() {
    for (u32 i = 0; i < guest.size(); ++i) {
        guest[i] = 0x1000u + i;
    }
    const VAddr table = reinterpret_cast<VAddr>(guest.data());
    const auto flat = FlatTablePointer(table);
    std::array<u32, 8> dwords{};

    // A whole sharp contiguous at offset 0: one range read, all eight words.
    {
        auto binding = TableDescriptor(8, 0xFF, std::array<u32, 8>{3, 3, 3, 3, 3, 3, 3, 3},
                                       std::array<u32, 8>{0, 4, 8, 12, 16, 20, 24, 28});
        dwords = {};
        assert(Vulkan::V2BindTables::Resolve(binding, flat, dwords));
        for (u32 i = 0; i < 8; ++i) {
            assert(dwords[i] == guest[i]);
        }
        // Rewriting the table changes the resolved words: the skip's memcmp sees it.
        guest[2] ^= 0xFFFFFFFFu;
        std::array<u32, 8> after{};
        assert(Vulkan::V2BindTables::Resolve(binding, flat, after));
        assert(after[2] != dwords[2]);
        guest[2] ^= 0xFFFFFFFFu;
    }

    // Non-contiguous offsets are read through the same pointer, in descriptor word order.
    {
        auto binding = TableDescriptor(2, 0x3, std::array<u32, 8>{3, 3},
                                       std::array<u32, 8>{12, 0});
        dwords = {};
        assert(Vulkan::V2BindTables::Resolve(binding, flat, dwords));
        assert(dwords[0] == guest[3]);
        assert(dwords[1] == guest[0]);
    }

    // A table word next to an immediate and a flattened-word one.
    {
        auto binding = TableDescriptor(3, 0x1, std::array<u32, 8>{3, 0xFFFFFFFFu, 7},
                                       std::array<u32, 8>{4, 0, 0});
        binding.immediate[1] = 0xABCDEF01u;
        auto mixed = flat;
        mixed[7] = 0x5A5A5A5Au;
        dwords = {};
        assert(Vulkan::V2BindTables::Resolve(binding, mixed, dwords));
        assert(dwords[0] == guest[1]);
        assert(dwords[1] == 0xABCDEF01u);
        assert(dwords[2] == 0x5A5A5A5Au);
    }

    // A null table pointer and an unmapped one supply no descriptor at all.
    {
        auto binding = TableDescriptor(4, 0xF, std::array<u32, 8>{3}, std::array<u32, 8>{});
        auto null = flat;
        null[3] = 0;
        null[4] = 0;
        assert(!Vulkan::V2BindTables::Resolve(binding, null, dwords));

        auto unmapped = FlatTablePointer(table + 4096);
        assert(!Vulkan::V2BindTables::Resolve(binding, unmapped, dwords));
    }
}

void TestMemoRing() {
    using namespace Vulkan::V2SetSkip;
    std::array<Memo, MemoSlots> slots{};
    int ctx_a = 0, ctx_b = 0, pipe_a = 0, pipe_b = 0, pipe_c = 0;

    // A free slot is claimed first.
    assert(MemoSlotFor(slots, &ctx_a, &pipe_a, 7) == 0);
    slots[0] = {true, &ctx_a, &pipe_a, 1, 7};
    assert(MemoSlotFor(slots, &ctx_a, &pipe_b, 8) == 1);
    slots[1] = {true, &ctx_a, &pipe_b, 2, 8};
    // The alternating pipeline finds its own memo instead of a new slot.
    assert(MemoSlotFor(slots, &ctx_a, &pipe_a, 7) == 0);
    assert(MemoSlotFor(slots, &ctx_a, &pipe_b, 8) == 1);
    // Another prepare context and another program are different keys.
    assert(MemoSlotFor(slots, &ctx_b, &pipe_a, 7) == 2);
    assert(MemoSlotFor(slots, &ctx_a, &pipe_a, 9) == 2);
    // A full ring overwrites the least recently captured slot.
    slots[2] = {true, &ctx_b, &pipe_a, 3, 7};
    slots[3] = {true, &ctx_a, &pipe_a, 9, 9};
    for (Memo& memo : slots) {
        memo.valid = true;
    }
    assert(MemoSlotFor(slots, &ctx_a, &pipe_b, 8) == 1);
    assert(MemoSlotFor(slots, &ctx_a, &pipe_c, 1) == 0); // serial 1 is the oldest
    slots[0].serial = 100;
    slots[1].serial = 200;
    slots[2].serial = 50;
    slots[3].serial = 300;
    assert(MemoSlotFor(slots, &ctx_a, &pipe_c, 1) == 2);
}

} // namespace

void RegisterMockGuestMemory() {
    BineGuestMemoryOps ops{};
    bine_guest_memory_ops_init(&ops);
    ops.is_mapped = +[](std::uint64_t address, std::uint64_t size) -> int {
        return address >= guest_begin && address + size <= guest_end;
    };
    ops.memory_generation = +[]() -> const std::uint64_t* {
        static const std::uint64_t generation = 0;
        return &generation;
    };
    BineHost::RegisterGuestMemory(&ops);
}

int main() {
    RegisterMockGuestMemory();
    guest_begin = reinterpret_cast<std::uintptr_t>(guest.data());
    guest_end = guest_begin + guest.size() * sizeof(u32);
    TestTableWords();
    TestMemoRing();
    std::printf("v2 set skip: table words and memo ring ok\n");
    return 0;
}
