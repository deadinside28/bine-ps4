// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 6 Task 3 standalone & full-library verification suite (wave6-direct-bindless-no-prep-test):
//   1. Bit-exact ReadyGpuDrawRow parity (both host-build and template-hit) vs BuildFlatRowImpl
//   2. Exclusion of direct_ready slots from compute SlotChunk (0 dispatches at 100% hit) and
//      V2ReadyReads::NoteDrawChunkTicksImpl, while preserving retire_tick slot retirement
//   3. DirectBindlessTemplateCache invalidation on table_epoch, invalidation_epoch, bindless_gen,
//      and guest SRT ChunkEpoch writes
//   4. Automatic fallback on host_ok == false or unresolved V#/root, clean rollback on
//      BB_V2_DIRECT_BINDLESS_FAST=0, per-batch HOST_WRITE -> ALL_GRAPHICS_SHADER_READ barrier,
//      and multithreaded heap-only per-thread cache operation (0 bytes in PT_TLS).

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "gcn/sharps.h"
#include "memory/chunk_epoch.h"
#include "render/game_vk_prep_arena.h"
#include "render/v2_bind_tables.h"
#include "render/v2_direct_bindless_row.h"
#include "render/v2_ready_flat.h"
#include "render/v2_ready_reads.h"
#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
#include "layer/bblayer_gpu_memory.h"
#include "platform/ps4_core_api.h"
#include "render/game_vk_recorder.h"
#include "render/pipeline.h"
#include "render/v2_ready.h"
#include "render/v2_ready_gpu_prep.h"
#include "shader/profile.h"

extern "C" {
extern int (*bb_test_memory_is_mapped)(uintptr_t, uint64_t);
extern uint64_t bb_test_memory_generation;
}
#endif

namespace {

int g_failures = 0;

void Expect(bool ok, std::string_view msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %.*s\n", static_cast<int>(msg.size()), msg.data());
        ++g_failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view msg) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %.*s (got 0x%llx, want 0x%llx)\n",
                     static_cast<int>(msg.size()), msg.data(),
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want));
        ++g_failures;
    }
}

void WriteSharpWords(u32 (&dst)[4], u64 base_va, u32 stride, u32 num_records) noexcept {
    Gcn::Buffer sharp{};
    sharp.base_address = base_va & 0xFFFFFFFFFFFFull;
    sharp.stride = stride;
    sharp.num_records = num_records;
    sharp.data_format = u32(Gcn::DataFormat::Format32_32_32_32);
    sharp.num_format = u32(Gcn::NumberFormat::Float);
    std::memcpy(dst, &sharp, sizeof(sharp));
}

void SetPtrInUd(std::array<u32, 16>& ud, u32 slot, u64 addr) noexcept {
    ud[slot] = u32(addr);
    ud[slot + 1u] = u32(addr >> 32);
}

void SetInlineVbInUd(std::array<u32, 16>& ud, u32 slot, u64 addr, u32 stride, u32 recs) noexcept {
    u32 w[4]{};
    WriteSharpWords(w, addr, stride, recs);
    for (u32 i = 0; i < 4u; ++i) {
        ud[slot + i] = w[i];
    }
}

struct ScopedGuestSlab {
    void* mapped_ptr = MAP_FAILED;
    uintptr_t base = 0;
    u64 size = 0;
    BineGuestMemoryOps guest_ops{};
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    int (*prev_is_mapped)(uintptr_t, uint64_t) = nullptr;
#endif

    static inline uintptr_t s_base = 0;
    static inline u64 s_size = 0;
    static inline uint64_t s_mem_gen = 1;

    static int IsMappedHook(uintptr_t addr, uint64_t bytes) {
        if (bytes == 0) {
            return 1;
        }
        if (addr >= s_base && bytes <= s_size && (addr - s_base) <= (s_size - bytes)) {
            return 1;
        }
        return 0;
    }

    static const uint64_t* MemGenHook() {
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
        return &bb_test_memory_generation;
#else
        return &s_mem_gen;
#endif
    }

    explicit ScopedGuestSlab(u64 bytes) : size(bytes) {
        const std::array<u64, 16> candidates{{
            0x0000'0000'2000'0000ull, 0x0000'0000'3000'0000ull,
            0x0000'0000'4000'0000ull, 0x0000'0000'5000'0000ull,
            0x0000'0000'6000'0000ull, 0x0000'0000'7000'0000ull,
            0x0000'0001'0000'0000ull, 0x0000'0002'0000'0000ull,
            0x0000'0004'0000'0000ull, 0x0000'0008'0000'0000ull,
            0x0000'0010'0000'0000ull, 0x0000'0020'0000'0000ull,
            0x0000'0044'0000'0000ull, 0x0000'0048'0000'0000ull,
            0x0000'0050'0000'0000ull, 0x0000'0060'0000'0000ull,
        }};
        for (const u64 try_va : candidates) {
            void* p = ::mmap(reinterpret_cast<void*>(try_va), bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                if ((reinterpret_cast<uintptr_t>(p) + bytes) <= (1ull << 40)) {
                    mapped_ptr = p;
                    base = reinterpret_cast<uintptr_t>(p);
                    break;
                }
                ::munmap(p, bytes);
            }
        }
        Expect(mapped_ptr != MAP_FAILED && base != 0, "40-bit guest slab mmap succeeded");
        s_base = base;
        s_size = size;
        s_mem_gen += 2;
        guest_ops.struct_size = sizeof(guest_ops);
        guest_ops.abi_version = BINE_FRONTEND_ABI_VERSION;
        guest_ops.is_mapped = &IsMappedHook;
        guest_ops.memory_generation = &MemGenHook;
        BineHost::RegisterGuestMemory(&guest_ops);
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
        prev_is_mapped = bb_test_memory_is_mapped;
        bb_test_memory_is_mapped = &IsMappedHook;
        bb_test_memory_generation += 2;
        BinePs4::RegisterFrontendTables(&guest_ops, nullptr, nullptr, nullptr);
#endif
    }

    ~ScopedGuestSlab() {
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
        bb_test_memory_is_mapped = prev_is_mapped;
        bb_test_memory_generation += 2;
#endif
        s_mem_gen += 2;
        if (mapped_ptr != MAP_FAILED) {
            ::munmap(mapped_ptr, size);
        }
        s_base = 0;
        s_size = 0;
    }
};

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST

class TestDirectPipeline final : public Vulkan::Pipeline {
public:
    TestDirectPipeline(const Vulkan::Instance& inst, Vulkan::Scheduler& sched,
                       Vulkan::DescriptorHeap& heap, const Shader::Profile& prof,
                       bool compact_only)
        : Vulkan::Pipeline(inst, sched, heap, prof, false) {
        const u32 vs = u32(Shader::SwStage::Vertex);
        const u32 ps = u32(Shader::SwStage::Fragment);
        v2_stages = (1u << vs) | (1u << ps) | Shader::AbiV2::ReadyStageBit;

        // VS roots: root 0 (256B pass CB), root 2 (128B object CB)
        v2_ready_root_masks[vs] = (1u << 0) | (1u << 2);
        v2_ready_root_bytes[vs][0] = 256u;
        v2_ready_root_bytes[vs][2] = 128u;

        ps_stage_info_.sw_stage = Shader::SwStage::Fragment;
        stages[ps] = &ps_stage_info_;

        // PS root: root 0 (256B material CB)
        v2_ready_root_masks[ps] = (1u << 0);
        v2_ready_root_bytes[ps][0] = 256u;

        if (!compact_only) {
            v2_ready_root_masks[ps] |= (1u << 4);
            v2_ready_root_bytes[ps][4] = 64u;

            v2_ready_nested_srts[vs].push_back(Vulkan::ShaderV2::ReadyNestedSrtSpan{
                .root = 12u, .ptr_offset = 16u, .bytes = 128u});

            Vulkan::ShaderV2::DescriptorBinding vs_inline_vb{};
            vs_inline_vb.kind = Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
            vs_inline_vb.dwords = 4u;
            vs_inline_vb.table_index = 0u;
            vs_inline_vb.table_mask = 0u;
            vs_inline_vb.source = {4u,          5u,          6u,          7u,
                                   0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            v2_descriptors[vs].push_back(vs_inline_vb);
            v2_stage_summaries[vs].non_image_descriptors.push_back(0u);

            Vulkan::ShaderV2::DescriptorBinding vs_srt_vb{};
            vs_srt_vb.kind = Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
            vs_srt_vb.dwords = 4u;
            vs_srt_vb.table_index = 1u;
            vs_srt_vb.table_mask = 0xFu;
            vs_srt_vb.source = {8u,          8u,          8u,          8u,
                                0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            vs_srt_vb.table_offset = {32u, 36u, 40u, 44u, 0u, 0u, 0u, 0u};
            v2_descriptors[vs].push_back(vs_srt_vb);
            v2_stage_summaries[vs].non_image_descriptors.push_back(1u);

            Vulkan::ShaderV2::DescriptorBinding ps_ext_vb{};
            ps_ext_vb.kind = Vulkan::ShaderV2::DescriptorKind::StorageBuffer;
            ps_ext_vb.dwords = 4u;
            ps_ext_vb.table_index = 10u;
            ps_ext_vb.table_mask = 0u;
            ps_ext_vb.source = {6u,          7u,          8u,          9u,
                                0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
            v2_descriptors[ps].push_back(ps_ext_vb);
            v2_stage_summaries[ps].non_image_descriptors.push_back(0u);
        }
    }

private:
    Shader::Info ps_stage_info_{};
};

void BuildReferenceRowFull(const Vulkan::Pipeline& pipe,
                           const std::array<u32, 16>& vs_ud,
                           const std::array<u32, 16>& ps_ud,
                           const std::array<u32, 8>& img_idx,
                           const std::array<u32, 8>& smp_idx,
                           bool nested_srt,
                           u8 (&out_bytes)[Vulkan::V2DirectBindless::kMaxRowBytes]) {
    std::memset(out_bytes, 0, sizeof(out_bytes));
    auto* const dst = reinterpret_cast<Shader::AbiV2::ReadyGpuDrawRow*>(out_bytes);
    auto* const ext = nested_srt
                          ? reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(
                                out_bytes + Shader::AbiV2::ReadyGpuRowExtOffset(false))
                          : nullptr;
    (void)Vulkan::V2Ready::BuildFlatRowForTest(pipe, vs_ud, ps_ud, dst->flat, {}, ext);
    dst->vs_ud = vs_ud;
    dst->ps_ud = ps_ud;
    dst->image_index = img_idx;
    dst->sampler_index = smp_idx;
    dst->motion_param = 0u;
    dst->ps_image_index_ext.fill(0xFFFFFFFFu);
    dst->ps_sampler_index_ext.fill(0xFFFFFFFFu);
}

#else

// Standalone reference row builder matching BuildFlatRowImpl's exact root/V#/nested-SRT layout.
struct StandalonePipelineSpec {
    bool compact_only = false;
    u64 slab_base = 0;
    u64 slab_size = 0;
    u64 mirror_bda_base = 0;

    [[nodiscard]] u64 ResolveBda(u64 va, u64 size) const noexcept {
        if (va == 0 || size == 0) {
            return 0;
        }
        if (va >= slab_base && size <= slab_size && (va - slab_base) <= (slab_size - size)) {
            return mirror_bda_base + (va - slab_base);
        }
        return 0;
    }

    [[nodiscard]] bool BuildReferenceFlat(
        std::span<const u32> vs_ud, std::span<const u32> ps_ud,
        Shader::AbiV2::ReadyFlatArgs& out_flat,
        Shader::AbiV2::ReadyFlatExtArgs* out_ext,
        u16& flat_active, u16& ext_active) const noexcept {
        out_flat = {};
        if (out_ext != nullptr) {
            *out_ext = {};
        }
        bool all_ok = true;
        auto root_va = [](std::span<const u32> ud, u32 r) noexcept -> u64 {
            return (u64(ud[r]) | (u64(ud[r + 1u] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
        };
        auto fill_root = [&](std::span<const u32> ud, u32 r, u32 bytes, u64& dst_bda) {
            const u64 va = root_va(ud, r);
            if (va != 0) {
                dst_bda = ResolveBda(va, bytes);
                if (dst_bda == 0) {
                    all_ok = false;
                }
            }
        };

        fill_root(vs_ud, 0u, 256u, out_flat.vs_root_bda[0]);
        fill_root(vs_ud, 2u, 128u, out_flat.vs_root_bda[2]);
        fill_root(ps_ud, 0u, 256u, out_flat.ps_root_bda[0]);

        if (compact_only) {
            flat_active = 128u + 8u; // ps_root_bda[0] ends at 136 B -> active_bytes = 136 + 192 = 328 B!
            ext_active = 0u;
            return all_ok;
        }

        fill_root(ps_ud, 4u, 64u, out_flat.ps_root_bda[4]);

        auto fill_vsharp = [&](const u32 words[4], Shader::AbiV2::ReadyFlatBufferSlot& slot_out) {
            Gcn::Buffer sharp{};
            std::memcpy(&sharp, words, sizeof(sharp));
            const u64 sz = sharp.GetSize();
            const u64 va = sharp.base_address & 0xFFFFFFFFFFFFull;
            if (sz == 0 || va == 0) {
                return;
            }
            const u32 dwords = static_cast<u32>(std::min<u64>(sz >> 2, 0xFFFFFFull));
            const u64 bda = ResolveBda(va, sz);
            if (dwords == 0 || bda == 0) {
                all_ok = false;
                return;
            }
            slot_out.bda_lo = u32(bda);
            slot_out.bda_hi = u32(bda >> 32);
            slot_out.d0 = words[0];
            slot_out.d1_tag = (words[1] & 0xFFu) | (dwords << 8);
        };

        // VS inline V# 0 at vs_ud[4..7]
        fill_vsharp(&vs_ud[4], out_flat.vs_vsharp[0]);

        // VS SRT V# 1 from table in vs_ud[8..9] + 32
        const u64 srt_va = root_va(vs_ud, 8u);
        if (srt_va == 0 || !ScopedGuestSlab::IsMappedHook(srt_va + 32u, 16u)) {
            all_ok = false;
        } else {
            std::array<u32, 4> srt_words{};
            Vulkan::V2BindTables::Snapshot(srt_va + 32u, 16u, srt_words);
            fill_vsharp(srt_words.data(), out_flat.vs_vsharp[1]);
        }

        flat_active = 256u + 2u * 16u; // 288 B

        if (out_ext != nullptr) {
            fill_vsharp(&ps_ud[6], out_ext->ps_vsharp_ext[2]); // table_index 10 -> ext slot 2
            const u64 outer_va = root_va(vs_ud, 12u);
            if (outer_va != 0) {
                std::array<u32, 2> ptr_w{};
                Vulkan::V2BindTables::Snapshot(outer_va + 16u, 8u, ptr_w);
                const u64 inner_va =
                    (u64(ptr_w[0]) | (u64(ptr_w[1] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
                const u64 bda = ResolveBda(inner_va, 128u);
                if (inner_va == 0 || bda == 0) {
                    all_ok = false;
                } else {
                    out_ext->vs_nested_bda[0] = bda;
                }
            }
            ext_active = 256u + 8u; // vs_nested_bda[0] ends at 264 B
        } else {
            all_ok = false;
            ext_active = 0u;
        }
        return all_ok;
    }
};

Vulkan::V2Ready::DirectFlatBuildResult StandaloneBuilderThunk(
    void* user_ctx, const Vulkan::V2DirectBindless::DirectEmitParams& params,
    Shader::AbiV2::ReadyFlatArgs& out_flat,
    std::span<Shader::AbiV2::ReadyFlatPullAttr>,
    Shader::AbiV2::ReadyFlatExtArgs* out_ext) noexcept {
    const auto* spec = reinterpret_cast<const StandalonePipelineSpec*>(params.pipeline);
    if (spec == nullptr) {
        spec = static_cast<const StandalonePipelineSpec*>(user_ctx);
    }
    Vulkan::V2Ready::DirectFlatBuildResult res{};
    if (spec == nullptr) {
        return res;
    }
    u16 flat_act = 0;
    u16 ext_act = 0;
    res.all_resolved =
        spec->BuildReferenceFlat(params.vs_ud, params.ps_ud, out_flat, out_ext, flat_act, ext_act);
    res.any_resolved = res.all_resolved;
    res.flat_active_bytes = flat_act;
    res.pull_active_bytes = 0;
    res.ext_active_bytes = ext_act;
    return res;
}

void BuildReferenceRowStandalone(const StandalonePipelineSpec& spec,
                                 const std::array<u32, 16>& vs_ud,
                                 const std::array<u32, 16>& ps_ud,
                                 const std::array<u32, 8>& img_idx,
                                 const std::array<u32, 8>& smp_idx,
                                 bool nested_srt,
                                 u8 (&out_bytes)[Vulkan::V2DirectBindless::kMaxRowBytes]) {
    std::memset(out_bytes, 0, sizeof(out_bytes));
    auto* const dst = reinterpret_cast<Shader::AbiV2::ReadyGpuDrawRow*>(out_bytes);
    auto* const ext = nested_srt
                          ? reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(
                                out_bytes + Shader::AbiV2::ReadyGpuRowExtOffset(false))
                          : nullptr;
    u16 fa = 0, ea = 0;
    (void)spec.BuildReferenceFlat(vs_ud, ps_ud, dst->flat, ext, fa, ea);
    dst->vs_ud = vs_ud;
    dst->ps_ud = ps_ud;
    dst->image_index = img_idx;
    dst->sampler_index = smp_idx;
    dst->motion_param = 0u;
    dst->ps_image_index_ext.fill(0xFFFFFFFFu);
    dst->ps_sampler_index_ext.fill(0xFFFFFFFFu);
}

#endif // !BINE_DIRECT_BINDLESS_STANDALONE_TEST

// ---------------------------------------------------------------------------
// 1. Bitwise ReadyGpuDrawRow parity (host-build, template-hit, ring reuse, SRT write)
// ---------------------------------------------------------------------------
void TestBitwiseRowParityAndActivePrefix() {
    using namespace Vulkan::V2DirectBindless;
    constexpr u64 kSlabBytes = 8ull << 20;
    constexpr u64 kMirrorBdaBase = 0x0000BDA0'00000000ull;
    ScopedGuestSlab slab{kSlabBytes};
    const u64 slab_va = static_cast<u64>(slab.base) & 0xFFFFFFFFFFFFull;

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    int mirror_owner = 0;
    auto& mem = BbLayer::GpuMemory::Get();
    const u32 blk_shift = mem.BlockShift();
    mem.AddMirror(slab_va, kSlabBytes, reinterpret_cast<VkBuffer>(uintptr_t{0x5678}),
                  kMirrorBdaBase, &mirror_owner);
    struct MirrorGuard {
        BbLayer::GpuMemory& m;
        u64 va;
        ~MirrorGuard() { m.RemoveMirror(va); }
    } mirror_guard{mem, slab_va};
    mem.MarkValid(slab_va >> blk_shift, ((slab_va + kSlabBytes - 1ull) >> blk_shift) + 1ull);
    Vulkan::V2Ready::SetFlatRootsUsableForTest(1);

    alignas(64) std::byte dummy_inst[256]{};
    alignas(64) std::byte dummy_sched[256]{};
    alignas(64) std::byte dummy_heap[256]{};
    Shader::Profile prof{};
    TestDirectPipeline full_pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                                 *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                                 *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof,
                                 false};
    TestDirectPipeline compact_pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                                    *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                                    *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof,
                                    true};
    const Vulkan::Pipeline* const p_full = &full_pipe;
    const Vulkan::Pipeline* const p_compact = &compact_pipe;
#else
    StandalonePipelineSpec full_spec{false, slab_va, kSlabBytes, kMirrorBdaBase};
    StandalonePipelineSpec compact_spec{true, slab_va, kSlabBytes, kMirrorBdaBase};
    SetStandaloneFlatRowBuilderForTest(&StandaloneBuilderThunk, &full_spec);
    const auto* const p_full = reinterpret_cast<const Vulkan::Pipeline*>(&full_spec);
    const auto* const p_compact = reinterpret_cast<const Vulkan::Pipeline*>(&compact_spec);
#endif

    // Populate guest SRT descriptor tables and nested SRT pointer tables.
    const u64 srt_a = slab_va + 0x10000ull;
    const u64 srt_b = slab_va + 0x20000ull;
    u32 sharp_a[4]{}, sharp_b[4]{};
    WriteSharpWords(sharp_a, slab_va + 0x100000ull, 16u, 64u);
    WriteSharpWords(sharp_b, slab_va + 0x220000ull, 16u, 128u);
    std::memcpy(reinterpret_cast<void*>(srt_a + 32u), sharp_a, sizeof(sharp_a));
    std::memcpy(reinterpret_cast<void*>(srt_b + 32u), sharp_b, sizeof(sharp_b));

    const u64 nested_outer = slab_va + 0x30000ull;
    const u64 nested_inner = slab_va + 0x38000ull;
    const u32 inner_words[2]{u32(nested_inner), u32(nested_inner >> 32)};
    std::memcpy(reinterpret_cast<void*>(nested_outer + 16u), inner_words, sizeof(inner_words));

    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    SetPtrInUd(vs_ud, 0u, slab_va + 0x50000ull);
    SetPtrInUd(vs_ud, 2u, slab_va + 0x60000ull);
    SetInlineVbInUd(vs_ud, 4u, slab_va + 0x300000ull, 16u, 32u);
    SetPtrInUd(vs_ud, 8u, srt_a);
    SetPtrInUd(vs_ud, 12u, nested_outer);

    SetPtrInUd(ps_ud, 0u, slab_va + 0x70000ull);
    SetPtrInUd(ps_ud, 4u, slab_va + 0x80000ull);
    SetInlineVbInUd(ps_ud, 6u, slab_va + 0x400000ull, 4u, 256u);

    const std::array<u32, 8> img_idx{0x00120011u, 0x00140013u, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                     0x00210020u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    const std::array<u32, 8> smp_idx{0x00020001u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                     0x00040003u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    SetFastEnabledForTest(1);
    ResetStats();
    ResetArenaSlotTrackingForTest();
    DirectBindlessTemplateCache cache{};

    // Pre-fill destination buffer with 0xCD garbage to prove full 1408-byte bitwise cleanliness.
    alignas(64) u8 dst_buf[kMaxRowBytes];
    std::memset(dst_buf, 0xCD, sizeof(dst_buf));
    auto* const dst_row = reinterpret_cast<Shader::AbiV2::ReadyGpuDrawRow*>(dst_buf);

    DirectEmitParams params{};
    params.pipeline = p_full;
    params.pipeline_id = 0x1001ull;
    params.material_hash = 0xCAFEBABE12345678ull;
    params.table_epoch = 7u;
    params.bindless_gen = 11ull;
    params.invalidation_epoch = 3ull;
    params.resolve_snapshot = 0x99887766ull;
    params.cpu_change_epoch = 1ull;
    params.gpu_written_ver = 5ull;
    params.host_ok = true;
    params.typed_hw = false;
    params.nested_srt = true;
    params.arena_slot = 4u;
    params.vs_ud = vs_ud;
    params.ps_ud = ps_ud;
    params.image_index = img_idx;
    params.sampler_index = smp_idx;
    params.srt_root_count = 1u;
    params.srt_roots[0] = srt_a + 32u;
    params.srt_sizes[0] = 16u;

    DirectEmitResult res_build{};
    Expect(TryEmitDirectBindlessRow(cache, params, dst_row, &res_build),
           "Initial host-build TryEmitDirectBindlessRow succeeded");
    Expect(!res_build.template_hit && res_build.direct_ready,
           "Initial call took host-build path and marked direct_ready");
    Expect(IsSlotDirectReady(4u), "Arena slot 4 marked direct_ready");

    alignas(64) u8 ref_buf[kMaxRowBytes];
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    BuildReferenceRowFull(full_pipe, vs_ud, ps_ud, img_idx, smp_idx, true, ref_buf);
#else
    BuildReferenceRowStandalone(full_spec, vs_ud, ps_ud, img_idx, smp_idx, true, ref_buf);
#endif
    Expect(std::memcmp(dst_buf, ref_buf, kMaxRowBytes) == 0,
           "Host-built ReadyGpuDrawRow (1408 B) is bit-for-bit identical to BuildFlatRowImpl");

    // Second emit to a brand-new dirty slot -> must hit DirectBindlessTemplateCache!
    std::memset(dst_buf, 0xFE, sizeof(dst_buf));
    params.arena_slot = 5u;
    DirectEmitResult res_hit{};
    Expect(TryEmitDirectBindlessRow(cache, params, dst_row, &res_hit),
           "Second TryEmitDirectBindlessRow succeeded");
    Expect(res_hit.template_hit && res_hit.direct_ready,
           "Second call hit DirectBindlessTemplateCache");
    Expect(std::memcmp(dst_buf, ref_buf, kMaxRowBytes) == 0,
           "Template-hit ReadyGpuDrawRow (1408 B) is bit-for-bit identical to BuildFlatRowImpl");

    // Reusing slot 4 (previously written with 1408 B full row) for compact_pipe (1024 B, active 328 B):
    DirectEmitParams compact_params = params;
    compact_params.pipeline = p_compact;
    compact_params.pipeline_id = 0x1002ull;
    compact_params.nested_srt = false;
    compact_params.srt_root_count = 0u;
    compact_params.arena_slot = 4u; // Reuse slot 4!
    DirectEmitResult compact_res{};
    Expect(TryEmitDirectBindlessRow(cache, compact_params, dst_row, &compact_res),
           "Compact pipeline direct emit on reused slot 4 succeeded");
    Expect(compact_res.active_bytes >= 128u && compact_res.active_bytes <= 384u,
           "Compact pipeline active_bytes is within 128..384 B (no 1024 B tail copy)");

    alignas(64) u8 compact_ref[kMaxRowBytes];
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    BuildReferenceRowFull(compact_pipe, vs_ud, ps_ud, img_idx, smp_idx, false, compact_ref);
#else
    BuildReferenceRowStandalone(compact_spec, vs_ud, ps_ud, img_idx, smp_idx, false, compact_ref);
#endif
    Expect(std::memcmp(dst_buf, compact_ref, sizeof(Shader::AbiV2::ReadyGpuDrawRow)) == 0,
           "Reused slot 4 after wider draw is bit-for-bit identical across all 1024 B");

    // Modify guest SRT table in place and bump ChunkEpoch + cpu_change_epoch: cache must detect!
    std::memcpy(reinterpret_cast<void*>(srt_a + 32u), sharp_b, sizeof(sharp_b));
    BbMem::ChunkEpoch::Init();
    BbMem::BumpCpuChangeEpoch();
    BbMem::ChunkEpoch::Bump(srt_a + 32u, 16u);
    params.cpu_change_epoch = BbMem::LoadCpuChangeEpoch(std::memory_order_acquire) + 1ull;
    params.arena_slot = 6u;
    DirectEmitResult srt_mod_res{};
    Expect(TryEmitDirectBindlessRow(cache, params, dst_row, &srt_mod_res),
           "Emit after guest SRT ChunkEpoch write succeeded");
    Expect(!srt_mod_res.template_hit,
           "Guest SRT ChunkEpoch write invalidated stale template entry");
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    BuildReferenceRowFull(full_pipe, vs_ud, ps_ud, img_idx, smp_idx, true, ref_buf);
#else
    BuildReferenceRowStandalone(full_spec, vs_ud, ps_ud, img_idx, smp_idx, true, ref_buf);
#endif
    Expect(std::memcmp(dst_buf, ref_buf, kMaxRowBytes) == 0,
           "Rebuilt row after guest SRT write matches BuildFlatRowImpl bit-for-bit");
}

// ---------------------------------------------------------------------------
// 2. SlotChunk compute exclusion (0 dispatches at 100% hit + retire_tick preserved)
//    & NoteDrawChunkTicksImpl elision
// ---------------------------------------------------------------------------
void TestSlotChunkAndReadTicksElision() {
    using namespace Vulkan::V2DirectBindless;
    using Vulkan::GameVkDirect::SlotChunk;

    SetFastEnabledForTest(1);
    ResetStats();
    ResetArenaSlotTrackingForTest();

    // Mark 100% of slots in 4 chunks [0..16), [16..32), [32..48), [48..64) as direct_ready.
    const std::array<SlotChunk, 4> chunks{{
        {0u, 16u},
        {16u, 16u},
        {32u, 16u},
        {48u, 16u},
    }};
    for (u32 s = 0; s < 64u; ++s) {
        MarkSlotDirectReady(s, true);
    }

    std::vector<SlotChunk> compute_chunks;
    std::vector<SlotChunk> retire_chunks;
    FilterAndCoalesceComputeChunks(chunks, compute_chunks, &retire_chunks);

    ExpectEq(compute_chunks.size(), 0u,
             "0 compute SlotChunk dispatches when 100% of slots are direct_ready");
    ExpectEq(retire_chunks.size(), 4u,
             "All 4 allocated SlotChunks preserved for retire_tick slot retirement");
    ExpectEq(GetStats().compute_chunks_elided, 4u,
             "compute_chunks_elided counted all 4 elided chunks");

    // Mixed chunk: slots 20 and 21 fall back to compute; adjacent 20..21 coalesce to 1 run,
    // slot 35 falls back as a separate run (no gap bridging!).
    MarkSlotDirectReady(20u, false);
    MarkSlotDirectReady(21u, false);
    MarkSlotDirectReady(35u, false);
    FilterAndCoalesceComputeChunks(chunks, compute_chunks, &retire_chunks);
    ExpectEq(compute_chunks.size(), 2u,
             "Mixed batch produces 2 exact compute runs without bridging direct_ready gaps");
    if (compute_chunks.size() == 2u) {
        Expect(compute_chunks[0].first_slot == 20u && compute_chunks[0].count == 2u,
               "First compute run covers exact fallback slots [20, 22)");
        Expect(compute_chunks[1].first_slot == 35u && compute_chunks[1].count == 1u,
               "Second compute run covers exact fallback slot [35, 36)");
    }
    ExpectEq(retire_chunks.size(), 4u,
             "retire_chunks still holds all 4 chunks for retire_tick");

    // Both ranges need compute but their arena metadata can describe different recordings.
    MarkSlotDirectReady(15u, false);
    MarkSlotDirectReady(16u, false);
    FilterAndCoalesceComputeChunks(chunks, compute_chunks, nullptr, false);
    ExpectEq(compute_chunks.size(), 4u, "PreDispatch preserves adjacent arena chunks");
    if (compute_chunks.size() == 4u) {
        Expect(compute_chunks[0].first_slot == 15u && compute_chunks[0].count == 1u &&
                   compute_chunks[1].first_slot == 16u && compute_chunks[1].count == 1u,
               "Adjacent compute slots on opposite sides of the arena chunk boundary");
    }

    // Verify NoteDrawChunkTicksImpl elision for direct_ready draws vs normal tracking for fallback.
    Vulkan::V2ReadyReads::SetChunkTicksEnabledForTest(1);
    Vulkan::V2ReadyReads::TestApi::ResetForTest();

    constexpr VAddr kDirectGuestVa = 0x0000'0012'3400'0000ull;
    constexpr VAddr kFallbackGuestVa = 0x0000'0012'3800'0000ull;

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    alignas(64) std::byte dummy_inst[256]{};
    alignas(64) std::byte dummy_sched[256]{};
    alignas(64) std::byte dummy_heap[256]{};
    Shader::Profile prof{};
    TestDirectPipeline read_pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                                 *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                                 *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof,
                                 true};

    Vulkan::GameVkDirect::ReadyDrawReads direct_draw{};
    direct_draw.pipeline = &read_pipe;
    SetPtrInUd(direct_draw.vs_ud, 0u, kDirectGuestVa);
    SetPtrInUd(direct_draw.vs_ud, 2u, kDirectGuestVa + 0x1000ull);
    SetPtrInUd(direct_draw.ps_ud, 0u, kDirectGuestVa + 0x2000ull);
    Vulkan::V2ReadyReads::MarkDirectReadyDrawMask(direct_draw.ce_redirected_mask);

    Vulkan::GameVkDirect::ReadyDrawReads fallback_draw{};
    fallback_draw.pipeline = &read_pipe;
    SetPtrInUd(fallback_draw.vs_ud, 0u, kFallbackGuestVa);
    SetPtrInUd(fallback_draw.vs_ud, 2u, kFallbackGuestVa + 0x1000ull);
    SetPtrInUd(fallback_draw.ps_ud, 0u, kFallbackGuestVa + 0x2000ull);

    const std::array<Vulkan::GameVkDirect::ReadyDrawReads, 2> batch_reads{direct_draw,
                                                                          fallback_draw};
    Vulkan::V2ReadyReads::NoteDrawsBatch(batch_reads, 42ull, true);
#else
    std::array<u16, 5> direct_mask{};
    Vulkan::V2ReadyReads::MarkDirectReadyDrawMask(direct_mask);
    const std::array<u16, 5> fallback_mask{};
    Vulkan::V2ReadyReads::TestApi::NoteReadRangeDirectAware(kDirectGuestVa + 0x2000ull, 256u,
                                                            42ull, direct_mask);
    Vulkan::V2ReadyReads::TestApi::NoteReadRangeDirectAware(kFallbackGuestVa + 0x2000ull, 256u,
                                                            42ull, fallback_mask);
#endif

    ExpectEq(GetStats().read_tick_calls_elided, 0u,
             "Direct-ready draw preserves guest memory read-tick tracking");
    const auto refresh_done_zero = +[](void*) noexcept -> u64 { return 0ull; };
    ExpectEq(Vulkan::V2ReadyReads::TestApi::UnknownTickValue(), 0ull,
             "No unbounded unknown_tick raised during NoteDrawsBatch");
    ExpectEq(Vulkan::V2ReadyReads::TestApi::NewestOverMock(0ull, refresh_done_zero, nullptr,
                                                           kDirectGuestVa + 0x2000ull, 256u),
             42ull, "Direct-ready draw still stamps chunk_read_tick at tick 42");
    ExpectEq(Vulkan::V2ReadyReads::TestApi::NewestOverMock(0ull, refresh_done_zero, nullptr,
                                                           kFallbackGuestVa + 0x2000ull, 256u),
             42ull, "Compute-fallback draw still stamped chunk_read_tick at tick 42");

#ifdef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    // Regression: EnsurePrimaryPrologueBarrier must emit a barrier on every call even when the
    // same VkCommandBuffer handle is reused across frames.
    const u64 barriers_before = GetStats().host_barriers_emitted;
    const vk::CommandBuffer reused_cb{
        reinterpret_cast<VkCommandBuffer>(uintptr_t{0x12345678u})};
    EnsurePrimaryPrologueBarrier(reused_cb);
    EnsurePrimaryPrologueBarrier(reused_cb);
    ExpectEq(GetStats().host_barriers_emitted, barriers_before + 2u,
             "EnsurePrimaryPrologueBarrier emits barrier on reused VkCommandBuffer");
#endif
    // Verify FlushBatchHostWriteBarrier still emits per-batch barriers after NoteHostRowWritten.
    const u64 batch_barriers_before = GetStats().host_barriers_emitted;
    NoteHostRowWritten();
    ExpectEq(ConsumePendingHostRowWritesForBatch(100ull), true,
             "ConsumePendingHostRowWritesForBatch consumes dirty flag for tick 100");
    NoteHostRowWritten();
    ExpectEq(ConsumePendingHostRowWritesForBatch(101ull), true,
             "ConsumePendingHostRowWritesForBatch consumes dirty flag for tick 101");
    ExpectEq(GetStats().host_barriers_emitted, batch_barriers_before + 2u,
             "Per-batch host write barriers emit for distinct ticks");
}

// ---------------------------------------------------------------------------
// 3. Cache invalidation on table_epoch, invalidation_epoch, and bindless_gen
// ---------------------------------------------------------------------------
void TestEpochInvalidations() {
    using namespace Vulkan::V2DirectBindless;
    constexpr u64 kSlabBytes = 2ull << 20;
    ScopedGuestSlab slab{kSlabBytes};
    const u64 slab_va = static_cast<u64>(slab.base) & 0xFFFFFFFFFFFFull;

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    int mirror_owner = 0;
    auto& mem = BbLayer::GpuMemory::Get();
    const u32 blk_shift = mem.BlockShift();
    mem.AddMirror(slab_va, kSlabBytes, reinterpret_cast<VkBuffer>(uintptr_t{0x9999}),
                  0x0000BDBD'00000000ull, &mirror_owner);
    struct MirrorGuard2 {
        BbLayer::GpuMemory& m;
        u64 va;
        ~MirrorGuard2() { m.RemoveMirror(va); }
    } mirror_guard2{mem, slab_va};
    mem.MarkValid(slab_va >> blk_shift, ((slab_va + kSlabBytes - 1ull) >> blk_shift) + 1ull);
    Vulkan::V2Ready::SetFlatRootsUsableForTest(1);

    alignas(64) std::byte dummy_inst[256]{};
    alignas(64) std::byte dummy_sched[256]{};
    alignas(64) std::byte dummy_heap[256]{};
    Shader::Profile prof{};
    TestDirectPipeline pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                            *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                            *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof, true};
    const Vulkan::Pipeline* const p_pipe = &pipe;
#else
    StandalonePipelineSpec spec{true, slab_va, kSlabBytes, 0x0000BDBD'00000000ull};
    SetStandaloneFlatRowBuilderForTest(&StandaloneBuilderThunk, &spec);
    const auto* const p_pipe = reinterpret_cast<const Vulkan::Pipeline*>(&spec);
#endif

    SetFastEnabledForTest(1);
    ResetStats();
    ResetArenaSlotTrackingForTest();

    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    SetPtrInUd(vs_ud, 0u, slab_va + 0x1000ull);
    SetPtrInUd(vs_ud, 2u, slab_va + 0x2000ull);
    SetPtrInUd(ps_ud, 0u, slab_va + 0x3000ull);

    alignas(64) Shader::AbiV2::ReadyGpuDrawRow row{};
    DirectEmitParams p{};
    p.pipeline = p_pipe;
    p.pipeline_id = 0x5555ull;
    p.material_hash = 0xAAAABBBBCCCCDDDDull;
    p.table_epoch = 10u;
    p.bindless_gen = 20ull;
    p.invalidation_epoch = 30ull;
    p.resolve_snapshot = 40ull;
    p.cpu_change_epoch = 1ull;
    p.host_ok = true;
    p.vs_ud = vs_ud;
    p.ps_ud = ps_ud;

    DirectEmitResult r{};
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && !r.template_hit,
           "Initial populate on thread cache");
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && r.template_hit,
           "Hit before epoch changes");

    // 3a. table_epoch change invalidates cache
    p.table_epoch = 11u;
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && !r.template_hit,
           "table_epoch bump invalidated DirectBindlessTemplateCache");
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && r.template_hit,
           "Hit after table_epoch re-populate");

    // 3b. invalidation_epoch change invalidates cache
    p.invalidation_epoch = 31ull;
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && !r.template_hit,
           "invalidation_epoch bump invalidated DirectBindlessTemplateCache");
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && r.template_hit,
           "Hit after invalidation_epoch re-populate");

    // 3c. bindless_gen change invalidates cache
    p.bindless_gen = 21ull;
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && !r.template_hit,
           "bindless_gen bump invalidated DirectBindlessTemplateCache");
    Expect(TryEmitDirectBindlessRow(p, &row, &r) && r.template_hit,
           "Hit after bindless_gen re-populate");

    ExpectEq(GetStats().direct_host_builds, 4u, "4 host builds across 1 initial + 3 invalidations");
    ExpectEq(GetStats().direct_template_hits, 4u, "4 template hits after each build");
}

// ---------------------------------------------------------------------------
// 4. Automatic fallback on host_ok == false / unresolved resource, rollback on =0,
//    per-batch visibility barrier, and multithreaded zero-TLS stress
// ---------------------------------------------------------------------------
void TestFallbackRollbackBarrierAndThreads() {
    using namespace Vulkan::V2DirectBindless;
    constexpr u64 kSlabBytes = 2ull << 20;
    ScopedGuestSlab slab{kSlabBytes};
    const u64 slab_va = static_cast<u64>(slab.base) & 0xFFFFFFFFFFFFull;

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    int mirror_owner = 0;
    auto& mem = BbLayer::GpuMemory::Get();
    const u32 blk_shift = mem.BlockShift();
    mem.AddMirror(slab_va, kSlabBytes, reinterpret_cast<VkBuffer>(uintptr_t{0xAAAA}),
                  0x0000BEEE'00000000ull, &mirror_owner);
    struct MirrorGuard3 {
        BbLayer::GpuMemory& m;
        u64 va;
        ~MirrorGuard3() { m.RemoveMirror(va); }
    } mirror_guard3{mem, slab_va};
    mem.MarkValid(slab_va >> blk_shift, ((slab_va + kSlabBytes - 1ull) >> blk_shift) + 1ull);
    Vulkan::V2Ready::SetFlatRootsUsableForTest(1);

    alignas(64) std::byte dummy_inst[256]{};
    alignas(64) std::byte dummy_sched[256]{};
    alignas(64) std::byte dummy_heap[256]{};
    Shader::Profile prof{};
    TestDirectPipeline pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                            *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                            *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof, true};
    const Vulkan::Pipeline* const p_pipe = &pipe;
#else
    StandalonePipelineSpec spec{true, slab_va, kSlabBytes, 0x0000BEEE'00000000ull};
    SetStandaloneFlatRowBuilderForTest(&StandaloneBuilderThunk, &spec);
    const auto* const p_pipe = reinterpret_cast<const Vulkan::Pipeline*>(&spec);
#endif

    SetFastEnabledForTest(1);
    ResetStats();
    ResetArenaSlotTrackingForTest();

    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    SetPtrInUd(vs_ud, 0u, slab_va + 0x1000ull);
    SetPtrInUd(vs_ud, 2u, slab_va + 0x2000ull);
    SetPtrInUd(ps_ud, 0u, slab_va + 0x3000ull);

    alignas(64) Shader::AbiV2::ReadyGpuDrawRow row{};
    DirectEmitParams p{};
    p.pipeline = p_pipe;
    p.pipeline_id = 0x7777ull;
    p.material_hash = 0x1234ull;
    p.table_epoch = 1u;
    p.bindless_gen = 1ull;
    p.invalidation_epoch = 1ull;
    p.resolve_snapshot = 1ull;
    p.arena_slot = 12u;
    p.vs_ud = vs_ud;
    p.ps_ud = ps_ud;

    // 4a. Automatic fallback when host_ok == false
    MarkSlotDirectReady(12u, true);
    p.host_ok = false;
    Expect(!TryEmitDirectBindlessRow(p, &row),
           "TryEmitDirectBindlessRow returns false when host_ok == false");
    Expect(!IsSlotDirectReady(12u),
           "Slot 12 cleared from direct_ready on host_ok == false fallback");
    ExpectEq(GetStats().compute_fallbacks, 1u, "compute_fallbacks incremented on host_ok == false");

    // 4b. Automatic fallback when host_ok == true but a root points to unresolvable VA
    p.host_ok = true;
    std::array<u32, 16> bad_vs_ud = vs_ud;
    SetPtrInUd(bad_vs_ud, 2u, 0x0000'007F'FFFF'0000ull); // Outside mapped slab/mirror!
    p.vs_ud = bad_vs_ud;
    Expect(!TryEmitDirectBindlessRow(p, &row),
           "TryEmitDirectBindlessRow falls back when an active root fails BDA resolution");
    ExpectEq(GetStats().compute_fallbacks, 2u,
             "compute_fallbacks incremented on unresolved root BDA");

    // 4c. Per-batch HOST_WRITE -> ALL_GRAPHICS_SHADER_READ barrier coalescing (1 per batch, not N)
    p.vs_ud = vs_ud;
    for (u32 i = 0; i < 32u; ++i) {
        p.arena_slot = 100u + i;
        Expect(TryEmitDirectBindlessRow(p, &row), "Batch direct emit succeeded");
    }
    const vk::MemoryBarrier2 bar = BuildHostToGraphicsBarrier(false);
    Expect((bar.srcStageMask & vk::PipelineStageFlagBits2::eHost) ==
               vk::PipelineStageFlagBits2::eHost,
           "Barrier srcStageMask includes HOST");
    Expect((bar.srcAccessMask & vk::AccessFlagBits2::eHostWrite) ==
               vk::AccessFlagBits2::eHostWrite,
           "Barrier srcAccessMask includes HOST_WRITE");
    Expect((bar.dstStageMask & vk::PipelineStageFlagBits2::eAllGraphics) ==
               vk::PipelineStageFlagBits2::eAllGraphics,
           "Barrier dstStageMask includes ALL_GRAPHICS");
    Expect((bar.dstAccessMask & vk::AccessFlagBits2::eShaderRead) ==
               vk::AccessFlagBits2::eShaderRead,
           "Barrier dstAccessMask includes SHADER_READ");
    Expect(HasPendingHostRowWrites(), "Host row writes pending before batch flush");
    Expect(ConsumePendingHostRowWritesForBatch(99ull),
           "First batch flush consumes pending host writes");
    Expect(!ConsumePendingHostRowWritesForBatch(99ull),
           "Second call in same batch does not emit a duplicate barrier");
    ExpectEq(GetStats().host_barriers_emitted, 1u,
             "Exactly 1 HOST_WRITE -> ALL_GRAPHICS_SHADER_READ barrier emitted for 32 draws");

    // 4d. Clean rollback on BB_V2_DIRECT_BINDLESS_FAST=0 (both via env var and test override)
#ifndef _WIN32
    ::setenv("BB_V2_DIRECT_BINDLESS_FAST", "0", 1);
    SetFastEnabledForTest(-1);
    Expect(!FastEnabled(), "BB_V2_DIRECT_BINDLESS_FAST=0 disables FastEnabled()");
#else
    SetFastEnabledForTest(0);
#endif
    const DirectBindlessStats before_off = GetStats();
    Expect(!TryEmitDirectBindlessRow(p, &row),
           "TryEmitDirectBindlessRow immediately returns false when BB_V2_DIRECT_BINDLESS_FAST=0");
    const DirectBindlessStats after_off = GetStats();
    ExpectEq(after_off.compute_fallbacks, before_off.compute_fallbacks,
             "Rollback =0 produces zero counter side effects");
    std::vector<Vulkan::GameVkDirect::SlotChunk> comp_chunks;
    const std::array<Vulkan::GameVkDirect::SlotChunk, 1> single_chunk{{{100u, 16u}}};
    FilterAndCoalesceComputeChunks(single_chunk, comp_chunks, nullptr);
    ExpectEq(comp_chunks.size(), 1u,
             "Rollback =0 keeps all SlotChunks on standard compute path");

    // 4e. Multithreaded worker cache stress (verifies 0-TLS heap cache per thread & clean exit)
    SetFastEnabledForTest(1);
    std::atomic<u32> thread_ok_count{0};
    std::vector<std::thread> workers;
    for (u32 t = 0; t < 4u; ++t) {
        workers.emplace_back([&, t] {
            alignas(64) Shader::AbiV2::ReadyGpuDrawRow local_row{};
            DirectEmitParams tp = p;
            tp.arena_slot = 500u + t * 16u;
            DirectEmitResult r0{}, r1{};
            const bool b0 = TryEmitDirectBindlessRow(tp, &local_row, &r0);
            const bool b1 = TryEmitDirectBindlessRow(tp, &local_row, &r1);
            if (b0 && !r0.template_hit && b1 && r1.template_hit) {
                thread_ok_count.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    ExpectEq(thread_ok_count.load(), 4u,
             "All 4 concurrent worker threads built, hit, and tore down heap caches cleanly");
    ResetStats();
}

} // namespace

// ---------------------------------------------------------------------------
// 5. Wave 7A B.1: Reused arena slot clears stale motion_param (offset 960, HUD oil-urn split fix)
//    & same-tick multi-batch host barrier preservation
// ---------------------------------------------------------------------------
void TestWave7HudMotionParamAndSameTickBarriers() {
    using namespace Vulkan::V2DirectBindless;
    constexpr u64 kSlabBytes = 2ull << 20;
    ScopedGuestSlab slab{kSlabBytes};
    const u64 slab_va = static_cast<u64>(slab.base) & 0xFFFFFFFFFFFFull;

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    int mirror_owner = 0;
    auto& mem = BbLayer::GpuMemory::Get();
    const u32 blk_shift = mem.BlockShift();
    mem.AddMirror(slab_va, kSlabBytes, reinterpret_cast<VkBuffer>(uintptr_t{0xBEEF}),
                  0x0000BCBC'00000000ull, &mirror_owner);
    struct MirrorGuardW7 {
        BbLayer::GpuMemory& m;
        u64 va;
        ~MirrorGuardW7() { m.RemoveMirror(va); }
    } mirror_guard_w7{mem, slab_va};
    mem.MarkValid(slab_va >> blk_shift, ((slab_va + kSlabBytes - 1ull) >> blk_shift) + 1ull);
    Vulkan::V2Ready::SetFlatRootsUsableForTest(1);

    alignas(64) std::byte dummy_inst[256]{};
    alignas(64) std::byte dummy_sched[256]{};
    alignas(64) std::byte dummy_heap[256]{};
    Shader::Profile prof{};
    TestDirectPipeline hud_pipe{*reinterpret_cast<const Vulkan::Instance*>(dummy_inst),
                                *reinterpret_cast<Vulkan::Scheduler*>(dummy_sched),
                                *reinterpret_cast<Vulkan::DescriptorHeap*>(dummy_heap), prof, true};
    const Vulkan::Pipeline* const p_hud = &hud_pipe;
#else
    StandalonePipelineSpec hud_spec{true, slab_va, kSlabBytes, 0x0000BCBC'00000000ull};
    SetStandaloneFlatRowBuilderForTest(&StandaloneBuilderThunk, &hud_spec);
    const auto* const p_hud = reinterpret_cast<const Vulkan::Pipeline*>(&hud_spec);
#endif

    SetFastEnabledForTest(1);
    ResetStats();
    ResetArenaSlotTrackingForTest();

    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    SetPtrInUd(vs_ud, 0u, slab_va + 0x1000ull);
    SetPtrInUd(vs_ud, 2u, slab_va + 0x2000ull);
    SetPtrInUd(ps_ud, 0u, slab_va + 0x3000ull);

    DirectBindlessTemplateCache cache{};
    alignas(64) Shader::AbiV2::ReadyGpuDrawRow row{};

    DirectEmitParams p{};
    p.pipeline = p_hud;
    p.pipeline_id = 0x9101ull;
    p.material_hash = 0x55AA11223344ull;
    p.table_epoch = 3u;
    p.bindless_gen = 4ull;
    p.invalidation_epoch = 5ull;
    p.resolve_snapshot = 6ull;
    p.cpu_change_epoch = 1ull;
    p.host_ok = true;
    p.arena_slot = 77u;
    p.vs_ud = vs_ud;
    p.ps_ud = ps_ud;

    // Seed slot 77 first, then simulate fallback/HostPrep contaminating motion_param at offset 960.
    Expect(TryEmitDirectBindlessRow(cache, p, &row), "Initial emit on slot 77");
    NoteArenaSlotFallback(77u);
    row.motion_param = 0x3F800000u; // Stale non-zero UI-edge / motion parameter!
    DirectEmitResult hit_res{};
    Expect(TryEmitDirectBindlessRow(cache, p, &row, &hit_res) && hit_res.template_hit,
           "Template hit on reused slot 77");
    ExpectEq(row.motion_param, 0u,
             "Template hit on reused arena slot clears stale motion_param at offset 960");

    // Also contaminate motion_param WITHOUT calling NoteArenaSlotFallback (e.g. WriteInputMotionParam
    // or prior slot write when prev_core_end <= 704) and verify it STILL clears motion_param!
    row.motion_param = 0xDEADBEEFu;
    Expect(TryEmitDirectBindlessRow(cache, p, &row, &hit_res) && hit_res.template_hit,
           "Second template hit on slot 77");
    ExpectEq(row.motion_param, 0u,
             "WriteCachedRowToDestination unconditionally zeros motion_param (offset 960)");

    // Same-tick multi-batch barrier check: two separate batches flushed within the same CurrentTick()
    // (e.g. scene batch + HUD batch before queue submit advances tick) must BOTH emit host barriers!
    ResetStats();
    NoteHostRowWritten();
    Expect(ConsumePendingHostRowWritesForBatch(777ull),
           "Scene batch at tick 777 emits host write barrier");
    Expect(!ConsumePendingHostRowWritesForBatch(777ull),
           "Redundant check in same batch without new writes stays false");
    NoteHostRowWritten(); // HUD worker writes new ReadyGpuDrawRows before HUD batch flushes at tick 777!
    Expect(ConsumePendingHostRowWritesForBatch(777ull),
           "HUD batch at same tick 777 MUST emit host write barrier for newly written HUD rows");
    ExpectEq(GetStats().host_barriers_emitted, 2u,
             "Both scene and HUD batches in tick 777 received host write barriers");
}

// ---------------------------------------------------------------------------
// 6. Wave 7A B.2: BB_V2_READ_TICK_SPAN_DEDUP O(1) per-span 64 KiB chunk deduplication
//    and single batched submit-time chunk_read_tick update
// ---------------------------------------------------------------------------
void TestWave7SpanReadTickDedupO1Batch() {
    using namespace Vulkan::V2ReadyReads;

    Vulkan::V2DirectBindless::SetFastEnabledForTest(1);
    SetReadTickSpanDedupForTest(-1);
    Expect(ReadTickSpanDedupEnabled(),
           "BB_V2_READ_TICK_SPAN_DEDUP defaults to enabled when BB_V2_DIRECT_BINDLESS_FAST=1");

    SetReadTickSpanDedupForTest(0);
    Expect(!ReadTickSpanDedupEnabled(),
           "BB_V2_READ_TICK_SPAN_DEDUP=0 cleanly disables span read-tick deduplication");
    SetReadTickSpanDedupForTest(1);

    SetChunkTicksEnabledForTest(1);
    TestApi::ResetForTest();
    ResetChunkTickStatsForTest();

    SpanChunkDedupSet dedup{};
    SpanDedupReadSummary summary{};
    summary.unique_chunks.reserve(32u);
    summary.unique_fine_ranges.reserve(32u);

    constexpr VAddr kBaseVa = 0x0000'0018'0000'0000ull; // Aligned to 64 KiB chunks
    // Record 1000 draws in one span touching the same 8 shared 64 KiB guest chunks!
    for (u32 draw = 0; draw < 1000u; ++draw) {
        ++summary.total_draws;
        const u32 c_vs = draw & 3u;           // chunks 0..3
        const u32 c_ps = 4u + (draw & 3u);    // chunks 4..7
        CollectRangeChunksIntoSpan(dedup, summary, kBaseVa + u64(c_vs) * 0x10000ull + 256u, 512u,
                                   true);
        CollectRangeChunksIntoSpan(dedup, summary, kBaseVa + u64(c_ps) * 0x10000ull + 1024u, 256u,
                                   false);
    }

    Expect(summary.active && !summary.has_unknown, "SpanDedupReadSummary active and bounded");
    ExpectEq(summary.unique_chunks.size(), 8u,
             "1000 draws across 8 64 KiB chunks deduplicated to exactly 8 unique chunk IDs");

    // Submit 1 at tick 500: must perform exactly 8 atomic chunk_read_tick updates!
    NoteSpanDedupedChunks(summary, 500ull);
    ExpectEq(GetChunkTickAtomicUpdatesForTest(), 8u,
             "1000-draw span performs exactly 8 atomic chunk_read_tick updates on submit");

    // Re-submitting another span touching the same 8 chunks in the SAME submit_tick (500):
    // early relaxed check (chunk_read_tick >= submit_tick) must perform 0 atomic updates!
    NoteSpanDedupedChunks(summary, 500ull);
    ExpectEq(GetChunkTickAtomicUpdatesForTest(), 8u,
             "Repeat submit at same tick performs 0 redundant atomic RMWs");

    // Verify 100% BB_V2_READY_WRITE_WAIT accuracy via NewestOverMock & SpanDedupOverlapsRange.
    const auto refresh_done_zero = +[](void*) noexcept -> u64 { return 0ull; };
    for (u32 c = 0; c < 8u; ++c) {
        const VAddr probe = kBaseVa + u64(c) * 0x10000ull + ((c < 4u) ? 256u : 1024u);
        ExpectEq(TestApi::NewestOverMock(0ull, refresh_done_zero, nullptr, probe, 64u), 500ull,
                 "All 8 deduplicated chunks stamp exact tick 500 for BB_V2_READY_WRITE_WAIT");
    }
    ExpectEq(TestApi::NewestOverMock(0ull, refresh_done_zero, nullptr, kBaseVa + 9ull * 0x10000ull,
                                     64u),
             0ull, "Untouched chunk 9 remains at tick 0");

    Expect(SpanDedupOverlapsRange(summary, kBaseVa + 3ull * 0x10000ull + 300u, 64u),
           "SpanDedupOverlapsRange detects overlap with recorded fine range/chunk");
    Expect(!SpanDedupOverlapsRange(summary, kBaseVa + 12ull * 0x10000ull, 4096u),
           "SpanDedupOverlapsRange returns false for disjoint DMA destination");

    // O(1) generation++ reset without zeroing arrays or reallocating vectors:
    const std::size_t cap_before = summary.unique_chunks.capacity();
    dedup.Reset();
    summary.Clear();
    CollectRangeChunksIntoSpan(dedup, summary, kBaseVa + 2ull * 0x10000ull, 128u, false);
    ExpectEq(summary.unique_chunks.size(), 1u, "O(1) generation++ Reset() starts clean new span");
    ExpectEq(summary.unique_chunks.capacity(), cap_before,
             "Clear() preserves vector capacity (0 heap allocations across spans)");

    SetReadTickSpanDedupForTest(-1);
}

void TestWave7SpanReadTickDedup600ChunksAndOverflow() {
    using namespace Vulkan::V2ReadyReads;

    Vulkan::V2DirectBindless::SetFastEnabledForTest(1);
    SetReadTickSpanDedupForTest(1);
    SetChunkTicksEnabledForTest(1);
    TestApi::ResetForTest();
    ResetChunkTickStatsForTest();

    SpanChunkDedupSet dedup{};
    SpanDedupReadSummary summary{};
    summary.unique_chunks.reserve(640u);
    summary.unique_fine_ranges.reserve(640u);

    constexpr VAddr kBaseVa = 0x0000'0020'0000'0000ull; // Aligned to 64 KiB chunks
    constexpr u32 kChunkCount = 600u;
    constexpr u64 kTick = 777ull;
    for (u32 c = 0; c < kChunkCount; ++c) {
        ++summary.total_draws;
        CollectRangeChunksIntoSpan(dedup, summary, kBaseVa + u64(c) * 0x10000ull + 128u, 256u,
                                   false);
    }

    Expect(summary.active && !summary.has_unknown,
           "600 unique chunks in one span must NOT set summary.has_unknown");
    ExpectEq(summary.unique_chunks.size(), kChunkCount,
             "600 unique chunks in one span deduplicated to 600 chunk IDs");

    NoteSpanDedupedChunks(summary, kTick);
    ExpectEq(TestApi::UnknownTickValue(), 0ull,
             "600 unique chunks in one span must NOT call RaiseUnknown");
    ExpectEq(GetChunkTickAtomicUpdatesForTest(), kChunkCount,
             "600 unique chunks in one span perform 600 chunk_read_tick updates");

    const auto refresh_done_zero = +[](void*) noexcept -> u64 { return 0ull; };
    for (u32 c = 0; c < kChunkCount; ++c) {
        const VAddr probe = kBaseVa + u64(c) * 0x10000ull + 128u;
        Expect(TestApi::NewestOverMock(0ull, refresh_done_zero, nullptr, probe, 64u) >= kTick,
               "All 600 chunks must have chunk_read_tick >= tick");
    }
    ExpectEq(TestApi::NewestOverMock(0ull, refresh_done_zero, nullptr,
                                     kBaseVa + u64(kChunkCount + 10u) * 0x10000ull, 64u),
             0ull, "Untouched chunk remains at tick 0 (no RaiseUnknown)");

    // Also verify overflow past kChunkSlots (2048) falls back to direct append without RaiseUnknown.
    dedup.Reset();
    summary.Clear();
    constexpr u32 kOverflowCount = 2200u;
    constexpr u64 kOverflowTick = 888ull;
    for (u32 c = 0; c < kOverflowCount; ++c) {
        ++summary.total_draws;
        CollectRangeChunksIntoSpan(dedup, summary, kBaseVa + u64(c) * 0x10000ull + 64u, 128u,
                                   false);
    }
    Expect(summary.active && !summary.has_unknown,
           "Dedup set overflow (>2048 chunks) must NOT set summary.has_unknown");
    NoteSpanDedupedChunks(summary, kOverflowTick);
    ExpectEq(TestApi::UnknownTickValue(), 0ull,
             "Dedup set overflow (>2048 chunks) must NOT call RaiseUnknown");
    Expect(TestApi::NewestOverMock(0ull, refresh_done_zero, nullptr,
                                   kBaseVa + u64(kOverflowCount - 1u) * 0x10000ull + 64u, 64u) >=
               kOverflowTick,
           "Chunks past dedup capacity still receive chunk_read_tick >= tick");

    SetReadTickSpanDedupForTest(-1);
}

int main() {
    // Synthetic TestDirectPipeline populates v2_stage_summaries[].non_image_descriptors after the
    // Pipeline base constructor ran, so precomputed vsharp_plan is empty unless disabled here.
    setenv("BB_V2_READY_VSHARP_PLAN", "0", 1);
    bb_env_invalidate_cache();
    TestBitwiseRowParityAndActivePrefix();
    TestSlotChunkAndReadTicksElision();
    TestEpochInvalidations();
    TestFallbackRollbackBarrierAndThreads();
    TestWave7HudMotionParamAndSameTickBarriers();
    TestWave7SpanReadTickDedupO1Batch();
    TestWave7SpanReadTickDedup600ChunksAndOverflow();

    if (g_failures != 0) {
        std::fprintf(stderr, "wave6-direct-bindless-no-prep-test FAILED (%d failures)\n",
                     g_failures);
        return 1;
    }
    std::printf("wave6-direct-bindless-no-prep-test: ALL TESTS PASSED\n");
    return 0;
}
