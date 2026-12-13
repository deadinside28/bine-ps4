// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Step 5 CPU unit tests: DcbDirtyBits register classification, CachedPrepRowTemplate 512-byte
// ReadyGpuPrepInput + packed T#/S# equivalence against reference construction, and
// CanonicalPipelinePrimType dynamic-topology class folding.

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <span>

#include "gcn/sharps.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_prep_arena.h"

namespace {

using namespace Vulkan::GameVkDirect;

void FillRawBytes(Shader::AbiV2::ReadyGpuPrepInput& dst, int byte_val) noexcept {
    std::memset(static_cast<void*>(&dst), byte_val, sizeof(dst));
}

void ReferenceFillPrepInput(const Gcn::Regs& regs, u32 plan_id, u32 slot, u32 table_epoch,
                            u32 table_masks, u32 page_shift, bool zero_input,
                            Shader::AbiV2::ReadyGpuPrepInput& out) noexcept {
    if (zero_input) {
        FillRawBytes(out, 0);
    }
    out.plan_id = plan_id;
    out.table_epoch = table_epoch;
    out.table_masks = table_masks;
    out.page_shift = page_shift;
    out.row_id = slot;
    out.aux_stage_mask = 0;
    out.ce_override_bda_lo = 0;
    out.ce_override_bda_hi = 0;

    const Gcn::ShaderProgram* vertex_prog = &regs.vs_program;
    const Gcn::ShaderProgram* hs_prog = regs.stage_enable.hs_en ? &regs.hs_program : nullptr;
    const Gcn::ShaderProgram* ds_prog = nullptr;
    const Gcn::ShaderProgram* gs_prog = regs.stage_enable.gs_en ? &regs.gs_program : nullptr;
    if (regs.stage_enable.ls_en) {
        vertex_prog = &regs.ls_program;
        ds_prog = &regs.vs_program;
    } else if (regs.stage_enable.es_en) {
        vertex_prog = &regs.es_program;
    }
    const Gcn::ShaderProgram* ps_prog =
        regs.ps_program.Address<u64>() != 0 ? &regs.ps_program : nullptr;

    out.flags = (hs_prog != nullptr || ds_prog != nullptr || gs_prog != nullptr)
                    ? CachedPrepRowTemplate::kInputMultistageBit
                    : 0u;
    const auto copy_ud = [](const Gcn::ShaderProgram* prog, std::array<u32, 16>& dst) {
        if (prog != nullptr) {
            std::copy_n(prog->user_data.begin(),
                        std::min<std::size_t>(prog->user_data.size(), dst.size()), dst.begin());
        } else {
            dst.fill(0);
        }
    };
    copy_ud(vertex_prog, out.vs_ud);
    copy_ud(ps_prog, out.ps_ud);
    copy_ud(hs_prog, out.aux_ud[Shader::AbiV2::ReadyAuxSlotHull]);
    copy_ud(ds_prog, out.aux_ud[Shader::AbiV2::ReadyAuxSlotDomain]);
    copy_ud(gs_prog, out.aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry]);
}

void TestDirtyClassification() {
    constexpr u32 kPsProgWord = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, ps_program) / sizeof(u32)));
    constexpr u32 kPsUdFirst = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, ps_program.user_data) / sizeof(u32)));
    constexpr u32 kVsProgWord = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, vs_program) / sizeof(u32)));
    constexpr u32 kVsUdFirst = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, vs_program.user_data) / sizeof(u32)));
    constexpr u32 kGsUdFirst = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, gs_program.user_data) / sizeof(u32)));
    constexpr u32 kHsProgWord = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, hs_program) / sizeof(u32)));
    constexpr u32 kHsUdFirst = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, hs_program.user_data) / sizeof(u32)));
    constexpr u32 kGsProgWord = Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, gs_program) / sizeof(u32)));

    assert(kRegDirtyInfoTable[kVsProgWord].dirty_flags == DirtyFlags::kPrograms);
    assert(kRegDirtyInfoTable[kPsProgWord].dirty_flags == DirtyFlags::kPrograms);
    assert(kRegDirtyInfoTable[kHsProgWord].dirty_flags == DirtyFlags::kPrograms);
    assert(kRegDirtyInfoTable[kGsProgWord].dirty_flags == DirtyFlags::kPrograms);

    for (u32 i = 0; i < 16; ++i) {
        assert(kRegDirtyInfoTable[kVsUdFirst + i].dirty_flags == DirtyFlags::kVsUd);
        assert(kRegDirtyInfoTable[kVsUdFirst + i].ud_slot == i);
        assert(kRegDirtyInfoTable[kPsUdFirst + i].dirty_flags == DirtyFlags::kPsUd);
        assert(kRegDirtyInfoTable[kPsUdFirst + i].ud_slot == i);
        assert((kRegDirtyInfoTable[kGsUdFirst + i].dirty_flags & DirtyFlags::kAuxUd) != 0);
        assert((kRegDirtyInfoTable[kHsUdFirst + i].dirty_flags & DirtyFlags::kAuxUd) != 0);
    }

    const u32 vp_bits = kRegDirtyInfoTable[0xA10Fu].dirty_flags;
    assert(vp_bits == DirtyFlags::kDynamicRegs);
    assert((vp_bits & DirtyFlags::kMaterialMask) == 0u);

    const u32 depth_bits = kRegDirtyInfoTable[0xA200u].dirty_flags;
    assert(depth_bits == DirtyFlags::kDynamicRegs);
    assert((depth_bits & DirtyFlags::kMaterialMask) == 0u);

    const u32 blend_bits = kRegDirtyInfoTable[0xA1E0u].dirty_flags;
    assert((blend_bits & DirtyFlags::kStaticRegs) != 0u);
    assert((blend_bits & DirtyFlags::kMaterialMask) != 0u);

    const u32 cb_bits = kRegDirtyInfoTable[0xA318u].dirty_flags;
    assert((cb_bits & DirtyFlags::kPassTargets) != 0u);
    assert((cb_bits & DirtyFlags::kStaticRegs) != 0u);

    const u32 idx_bits = kRegDirtyInfoTable[0xA102u].dirty_flags;
    assert(idx_bits == DirtyFlags::kIndexState);
    assert((idx_bits & DirtyFlags::kMaterialMask) == 0u);
    const u32 inst_bits = kRegDirtyInfoTable[0xC24Du].dirty_flags;
    assert(inst_bits == DirtyFlags::kInstances);
    assert((inst_bits & DirtyFlags::kMaterialMask) == 0u);
}

void TestPrepRowTemplateSingleAndMultistage() {
    Gcn::Regs regs{};
    regs.SetDefaults();
    regs.reg_array[Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, vs_program) / sizeof(u32)))] = 0x1000u;
    regs.reg_array[Gcn::CompactWordToPm4(u32(offsetof(Gcn::Regs, ps_program) / sizeof(u32)))] = 0x2000u;
    for (u32 i = 0; i < 16; ++i) {
        regs.vs_program.user_data[i] = 0xA0000000u + i * 17u;
        regs.ps_program.user_data[i] = 0xB0000000u + i * 29u;
        regs.hs_program.user_data[i] = 0xC0000000u + i * 31u;
        regs.ls_program.user_data[i] = 0xD0000000u + i * 37u;
        regs.gs_program.user_data[i] = 0xE0000000u + i * 41u;
    }

    std::array<u16, 16> images{};
    std::array<u16, 16> samplers{};
    for (u32 i = 0; i < 16; ++i) {
        images[i] = u16(0x110u + i * 3u);
        samplers[i] = u16(0x20u + i);
    }
    std::array<std::array<u16, Shader::AbiV2::ReadyAuxStageImages>,
               Shader::AbiV2::ReadyAuxStageCount>
        aux_imgs{};
    std::array<std::array<u16, Shader::AbiV2::ReadyAuxStageSamplers>,
               Shader::AbiV2::ReadyAuxStageCount>
        aux_smps{};
    for (u32 a = 0; a < Shader::AbiV2::ReadyAuxStageCount; ++a) {
        for (u32 i = 0; i < 8; ++i) {
            aux_imgs[a][i] = u16(0x300u + a * 16u + i);
            aux_smps[a][i] = u16(0x50u + a * 8u + i);
        }
    }

    // 1. Single-stage VS+PS (including twin plan selection & dirty scratch buffer).
    CachedPrepRowTemplate single_tpl{};
    single_tpl.Build(42u, 99u, false, images, samplers, aux_imgs, aux_smps);

    Shader::AbiV2::ReadyGpuPrepInput ref_in{};
    Shader::AbiV2::ReadyGpuPrepInput fast_in{};
    FillRawBytes(ref_in, 0xCC);
    FillRawBytes(fast_in, 0xCC);

    ReferenceFillPrepInput(regs, 99u, 777u, 5u, 0x00FF07FFu, 16u, true, ref_in);
    single_tpl.WritePrepInput(fast_in, /*use_pulled_twin=*/true, 777u, 5u, 0x00FF07FFu, 16u,
                              /*zero_unused=*/true, regs.vs_program.user_data,
                              regs.ps_program.user_data);
    assert(std::memcmp(&ref_in, &fast_in, sizeof(ref_in)) == 0);

    // A single-stage MRT fallback carries its export words in the clip payload.
    // The compute dispatch must still select the large single-stage arena.
    using namespace Shader::AbiV2;
    for (bool nested : {false, true}) {
        const u32 stride = ReadyGpuRowBytes(false, nested);
        const u64 multi_bytes = u64(kMultiPrepCapacity) * ReadyGpuRowBytes(true, nested);
        const u32 slot = u32(multi_bytes / stride);
        assert(slot < kPrepCapacity && u64(slot) * stride == multi_bytes);
        single_tpl.WritePrepInput(fast_in, false, slot, 5u, 0x00FF07FFu, 16u, true,
                                  regs.vs_program.user_data, regs.ps_program.user_data);
        fast_in.flags |= ReadyGpuPrepInputClipPlanes;
        const bool routed_multi = (fast_in.flags & kInputMultistageFlag) != 0u;
        const u64 dst_size = routed_multi ? multi_bytes : u64(kPrepCapacity) * stride;
        assert((u64(fast_in.row_id) + 1) * stride <= dst_size);
        assert(!routed_multi);
    }
    assert((CachedPrepRowTemplate::kInputMultistageBit & ReadyGpuPrepInputClipPlanes) == 0u);
    assert(CachedPrepRowTemplate::kInputMultistageBit == kInputMultistageFlag);

    // Pre-zeroed arena mode (BB_GAME_VK_DIRECT_PREP_NO_ZERO=1) must also match bit-for-bit.
    Shader::AbiV2::ReadyGpuPrepInput arena_ref{};
    Shader::AbiV2::ReadyGpuPrepInput arena_fast{};
    FillRawBytes(arena_ref, 0);
    FillRawBytes(arena_fast, 0);
    ReferenceFillPrepInput(regs, 42u, 12u, 3u, 0x007F03FFu, 16u, false, arena_ref);
    single_tpl.WritePrepInput(arena_fast, /*use_pulled_twin=*/false, 12u, 3u, 0x007F03FFu, 16u,
                              /*zero_unused=*/false, regs.vs_program.user_data,
                              regs.ps_program.user_data);
    assert(std::memcmp(&arena_ref, &arena_fast, sizeof(arena_ref)) == 0);

    // Packed host indices must match scalar loop bit-for-bit.
    std::array<u32, 8> ref_packed_img{};
    std::array<u32, 8> ref_packed_smp{};
    for (u32 i = 0; i < 8; ++i) {
        ref_packed_img[i] = u32(images[i * 2]) | (u32(images[i * 2 + 1]) << 16);
        ref_packed_smp[i] = u32(samplers[i * 2]) | (u32(samplers[i * 2 + 1]) << 16);
    }
    std::array<u32, 8> fast_packed_img{};
    std::array<u32, 8> fast_packed_smp{};
    single_tpl.CopyPackedIndicesTo(fast_packed_img, fast_packed_smp);
    assert(ref_packed_img == fast_packed_img);
    assert(ref_packed_smp == fast_packed_smp);

    // 2. Multistage tessellation + GS (LS -> HS -> DS(VS) -> GS -> PS).
    regs.stage_enable.ls_en = 1;
    regs.stage_enable.hs_en = 1;
    regs.stage_enable.gs_en = 1;
    CachedPrepRowTemplate multi_tpl{};
    multi_tpl.Build(101u, 102u, true, images, samplers, aux_imgs, aux_smps);

    FillRawBytes(ref_in, 0xAA);
    FillRawBytes(fast_in, 0x55);
    ReferenceFillPrepInput(regs, 101u, 333u, 9u, 0x01FF0FFFu, 16u, true, ref_in);
    multi_tpl.WritePrepInput(fast_in, false, 333u, 9u, 0x01FF0FFFu, 16u, true,
                             regs.ls_program.user_data, regs.ps_program.user_data,
                             regs.hs_program.user_data, regs.vs_program.user_data,
                             regs.gs_program.user_data);
    assert(std::memcmp(&ref_in, &fast_in, sizeof(ref_in)) == 0);

    for (u32 a = 0; a < Shader::AbiV2::ReadyAuxStageCount; ++a) {
        for (u32 i = 0; i < 4; ++i) {
            const u32 exp_img = u32(aux_imgs[a][i * 2]) | (u32(aux_imgs[a][i * 2 + 1]) << 16);
            const u32 exp_smp = u32(aux_smps[a][i * 2]) | (u32(aux_smps[a][i * 2 + 1]) << 16);
            assert(multi_tpl.packed_aux_image_index[a][i] == exp_img);
            assert(multi_tpl.packed_aux_sampler_index[a][i] == exp_smp);
        }
    }
}

void TestCanonicalPrimitiveTopology() {
    using P = Gcn::PrimitiveType;
    assert(CanonicalPipelinePrimType(P::TriangleStrip, false, false) == P::TriangleStrip);
    assert(CanonicalPipelinePrimType(P::LineStrip, false, false) == P::LineStrip);

    assert(CanonicalPipelinePrimType(P::TriangleList, true, false) == P::TriangleList);
    assert(CanonicalPipelinePrimType(P::TriangleStrip, true, false) == P::TriangleList);
    assert(CanonicalPipelinePrimType(P::TriangleFan, true, false) == P::TriangleList);
    assert(CanonicalPipelinePrimType(P::Polygon, true, false) == P::TriangleList);

    assert(CanonicalPipelinePrimType(P::LineList, true, false) == P::LineList);
    assert(CanonicalPipelinePrimType(P::LineStrip, true, false) == P::LineList);
    assert(CanonicalPipelinePrimType(P::LineLoop, true, false) == P::LineLoop);

    assert(CanonicalPipelinePrimType(P::PointList, true, false) == P::PointList);
    assert(CanonicalPipelinePrimType(P::AdjLineStrip, true, false) == P::AdjLineList);
    assert(CanonicalPipelinePrimType(P::AdjTriangleStrip, true, false) == P::AdjTriangleList);

    assert(CanonicalPipelinePrimType(P::RectList, true, false) == P::RectList);
    assert(CanonicalPipelinePrimType(P::QuadList, true, false) == P::QuadList);
    assert(CanonicalPipelinePrimType(P::PatchPrimitive, true, false) == P::PatchPrimitive);

    assert(CanonicalPipelinePrimType(P::TriangleStrip, true, true) == P::TriangleStrip);
    assert(CanonicalPipelinePrimType(P::LineStrip, true, true) == P::LineStrip);
}

} // namespace

void TestVsharpBufferSizeSaturationAndNumDwords() {
    static_assert(sizeof(Gcn::Buffer) == 16);

    // Unbounded raw/storage V# (`stride = 4, num_records = 0xFFFFFFFF`) must NOT wrap to 0xFFFFFFFC.
    Gcn::Buffer unbounded_dw{};
    unbounded_dw.base_address = 0x100000000ull;
    unbounded_dw.stride = 4u;
    unbounded_dw.num_records = 0xFFFFFFFFu;
    assert(unbounded_dw.GetSizeBytes() == 0x3FFFFFFFCull);
    assert(unbounded_dw.GetSize() == 0xFFFFFFFFu);
    assert(unbounded_dw.NumDwords() == 0xFFFFFFFFu);

    // `stride = 2, num_records = 0xFFFFFFFF` previously wrapped GetSize() to 0xFFFFFFFE and
    // AlignUp(0xFFFFFFFE, 4) to 0 in NumDwords()!
    Gcn::Buffer unbounded_u16{};
    unbounded_u16.base_address = 0x100000000ull;
    unbounded_u16.stride = 2u;
    unbounded_u16.num_records = 0xFFFFFFFFu;
    assert(unbounded_u16.GetSizeBytes() == 0x1FFFFFFFEull);
    assert(unbounded_u16.GetSize() == 0xFFFFFFFFu);
    assert(unbounded_u16.NumDwords() == 0x80000000u);

    // `stride = 0, num_records = 0xFFFFFFFF` (byte-sized buffer) must round up in 64-bit to 0x40000000 dwords, never 0.
    Gcn::Buffer max_bytes{};
    max_bytes.base_address = 0x100000000ull;
    max_bytes.stride = 0u;
    max_bytes.num_records = 0xFFFFFFFFu;
    assert(max_bytes.GetSizeBytes() == 0xFFFFFFFFull);
    assert(max_bytes.GetSize() == 0xFFFFFFFFu);
    assert(max_bytes.NumDwords() == 0x40000000u);

    // Standard constant buffer (`stride = 16, num_records = 6` -> 96 bytes = 24 dwords).
    Gcn::Buffer cbuf{};
    cbuf.base_address = 0x190001000ull;
    cbuf.stride = 16u;
    cbuf.num_records = 6u;
    assert(cbuf.GetSizeBytes() == 96ull);
    assert(cbuf.GetSize() == 96u);
    assert(cbuf.NumDwords() == 24u);
}


void TestStage3ScissorClampBoundsAndClearStateConservation() {
    Gcn::Regs regs{};
    regs.SetDefaults();
    // Hardware CLEAR_STATE default `0x40004000` (`16384x16384`) in Gcn::Regs must remain intact!
    assert(regs.reg_array[0xA00Du] == 0x40004000u);
    assert(regs.reg_array[0xA082u] == 0x40004000u);
    assert(regs.reg_array[0xA091u] == 0x40004000u);
    assert(regs.reg_array[0xA095u] == 0x40004000u);

    const Gcn::Scissor def_sc = CombinedGcnScissor(regs, 0);
    assert(def_sc.GetWidth() == 16384u && def_sc.GetHeight() == 16384u);

    const float scale_1x[2] = {1.0f, 1.0f};
    const float scale_2x[2] = {2.0f, 2.0f};
    const float scale_15x[2] = {1.5f, 1.5f};

    // 1) Device with 8192x8192 maxFramebufferWidth/Height (e.g. Intel Gen9 / mobile GPUs):
    const ScissorRectBounds b8k =
        ComputeClampedScissorBounds(def_sc, scale_1x, 8192u, 8192u, 16384u, 16384u);
    assert(b8k.x == 0 && b8k.y == 0 && b8k.width == 8192u && b8k.height == 8192u);

    // 2) Device with 16383x16383 limit:
    const ScissorRectBounds b16383 =
        ComputeClampedScissorBounds(def_sc, scale_1x, 16383u, 16383u, 16383u, 16383u);
    assert(b16383.x == 0 && b16383.y == 0 && b16383.width == 16383u && b16383.height == 16383u);

    // 3) 16384x16384 GPU (RDNA2/RDNA3) at 2.0x render scale: 16384*2=32768 clamps to 16384!
    const ScissorRectBounds b2x =
        ComputeClampedScissorBounds(def_sc, scale_2x, 16384u, 16384u, 16384u, 16384u);
    assert(b2x.x == 0 && b2x.y == 0 && b2x.width == 16384u && b2x.height == 16384u);

    // 4) Negative top-left offset via window_offset (`VUID-vkCmdSetScissorWithCount-x-03396`):
    regs.window_scissor.window_offset_disable = 0;
    regs.window_offset.window_x_offset = -64;
    regs.window_offset.window_y_offset = -32;
    regs.window_scissor.top_left_x = 0;
    regs.window_scissor.top_left_y = 0;
    regs.window_scissor.bottom_right_x = 1984; // 1984 - 64 = 1920
    regs.window_scissor.bottom_right_y = 1112; // 1112 - 32 = 1080
    const Gcn::Scissor neg_sc = CombinedGcnScissor(regs, 0);
    const ScissorRectBounds bneg =
        ComputeClampedScissorBounds(neg_sc, scale_1x, 16384u, 16384u, 16384u, 16384u);
    assert(bneg.x == 0 && bneg.y == 0 && bneg.width == 1920u && bneg.height == 1080u);

    // 5) Per-viewport scissor at 1.5x upscale within bounds:
    regs.SetDefaults();
    regs.mode_control.vport_scissor_enable = 1;
    regs.viewport_scissors[0].top_left_x = 100;
    regs.viewport_scissors[0].top_left_y = 50;
    regs.viewport_scissors[0].bottom_right_x = 1000;
    regs.viewport_scissors[0].bottom_right_y = 600;
    const Gcn::Scissor vp_sc = CombinedGcnScissor(regs, 0);
    const ScissorRectBounds bvp =
        ComputeClampedScissorBounds(vp_sc, scale_15x, 8192u, 8192u, 8192u, 8192u);
    assert(bvp.x == 150 && bvp.y == 75 && bvp.width == 1350u && bvp.height == 825u);
}

void TestStage5DynamicStateAndColorWriteMask() {
    // 1. Dynamic dirty-bit classification:
    // - DB_DEPTH_BOUNDS_MIN/MAX (0xA008..0xA009) are purely dynamic, never pass-target breakers!
    assert(kRegDirtyInfoTable[0xA008u].dirty_flags == DirtyFlags::kDynamicRegs);
    assert(kRegDirtyInfoTable[0xA009u].dirty_flags == DirtyFlags::kDynamicRegs);
    assert((kRegDirtyInfoTable[0xA008u].dirty_flags & DirtyFlags::kPassTargets) == 0u);

    // - CB_TARGET_MASK (0xA08E) & DB_RENDER_CONTROL (0xA000) have kPassTargets in the base table:
    assert((kRegDirtyInfoTable[0xA08Eu].dirty_flags & DirtyFlags::kPassTargets) != 0u);
    assert((kRegDirtyInfoTable[0xA08Eu].dirty_flags & DirtyFlags::kStaticRegs) != 0u);
    assert((kRegDirtyInfoTable[0xA000u].dirty_flags & DirtyFlags::kPassTargets) != 0u);

    // - Depth write (0xA200), stencil masks (0xA10C..0xA10D), depth bias (0xA2DF..0xA2E3):
    //   zero kStaticRegs / kMaterialMask!
    for (u32 w : {0xA200u, 0xA10Cu, 0xA10Du, 0xA2DFu, 0xA2E0u, 0xA2E1u, 0xA2E2u, 0xA2E3u}) {
        const u32 b = kRegDirtyInfoTable[w].dirty_flags;
        assert(b == DirtyFlags::kDynamicRegs);
        assert((b & DirtyFlags::kMaterialMask) == 0u);
    }

    // 2. Intra-class primitive topology switches:
    using P = Gcn::PrimitiveType;
    assert(IsIntraClassPrimSwitch(P::TriangleList, P::TriangleStrip, true, false));
    assert(IsIntraClassPrimSwitch(P::TriangleStrip, P::TriangleFan, true, false));
    assert(IsIntraClassPrimSwitch(P::TriangleFan, P::Polygon, true, false));
    assert(IsIntraClassPrimSwitch(P::LineList, P::LineStrip, true, false));
    assert(IsIntraClassPrimSwitch(P::AdjLineList, P::AdjLineStrip, true, false));
    assert(IsIntraClassPrimSwitch(P::AdjTriangleList, P::AdjTriangleStrip, true, false));
    assert(!IsIntraClassPrimSwitch(P::TriangleList, P::LineList, true, false));
    assert(!IsIntraClassPrimSwitch(P::TriangleList, P::TriangleStrip, false, false));
    assert(!IsIntraClassPrimSwitch(P::TriangleList, P::TriangleStrip, true, true));

    // 3. Live ComputeDynamicColorWriteMasks (swizzles, CB_TARGET_MASK=0 occlusion, motion MRT7):
    Gcn::Regs regs{};
    regs.SetDefaults();
    // Bind MRT0 (identity RGBA swizzle) and MRT1 (BGRA swizzle: SwapMode::Alternate).
    regs.color_buffers[0].base_address = 0x1000u;
    regs.color_buffers[0].info.format = 10u; // Format8_8_8_8
    regs.color_buffers[0].info.comp_swap = Gcn::ColorBuffer::SwapMode::Standard;

    regs.color_buffers[1].base_address = 0x2000u;
    regs.color_buffers[1].info.format = 10u; // Format8_8_8_8
    regs.color_buffers[1].info.comp_swap = Gcn::ColorBuffer::SwapMode::Alternate; // BGRA

    regs.color_control.mode = Gcn::ColorControl::OperationMode::Normal;
    // MRT0 mask = 0x1 (R only -> 0x1), MRT1 mask = 0x1 (R before BGRA swap -> B = 0x4!).
    regs.color_target_mask.raw = 0x00000011u;
    const auto m_active = ComputeDynamicColorWriteMasks(regs, 0x03u, /*motion=*/true, true);
    assert(m_active[0] == 0x1u);
    assert(m_active[1] == 0x4u);
    assert(m_active[7] == 0x3u); // Motion vectors on MRT7 always write R|G!

    // Occlusion bounding-box draw sets CB_TARGET_MASK = 0 inside the same pass:
    regs.color_target_mask.raw = 0u;
    const auto m_zero = ComputeDynamicColorWriteMasks(regs, 0x03u, /*motion=*/false, true);
    assert(m_zero[0] == 0u && m_zero[1] == 0u && m_zero[7] == 0u);

    // CB_COLOR_CONTROL::Disable zeroes colour MRTs while preserving motion MRT7 if active:
    regs.color_target_mask.raw = 0xFFFFFFFFu;
    regs.color_control.mode = Gcn::ColorControl::OperationMode::Disable;
    const auto m_dis = ComputeDynamicColorWriteMasks(regs, 0x03u, /*motion=*/true, true);
    assert(m_dis[0] == 0u && m_dis[1] == 0u && m_dis[7] == 0x3u);
}

void TestStage5SpanOcclusionCoalescerStateMachine() {
    // 1. Multi-query + multi-draw + nested-query + trailing-open-query simulation in 1 secondary!
    SpanOcclusionCoalescer occ{};
    std::vector<u32> allocated_slots;
    std::vector<SpanOcclusionEventRecord> events;
    struct CmdOp {
        bool is_begin = false;
        u32 slot = 0;
    };
    std::vector<CmdOp> vk_ops;
    bool query_currently_active = false;
    u32 next_pool_slot = 100u;

    auto alloc_slot = [&](u32& out) -> bool {
        out = next_pool_slot++;
        allocated_slots.push_back(out);
        return true;
    };
    auto record_ev = [&](const SpanOcclusionEventRecord& rec) { events.push_back(rec); };
    auto emit_begin = [&](u32 slot) {
        // VUID-vkCmdBeginQuery-queryPool-01922: never 2 active queries in the same pool!
        assert(!query_currently_active);
        query_currently_active = true;
        vk_ops.push_back({true, slot});
    };
    auto emit_end = [&](u32 slot) {
        assert(query_currently_active);
        query_currently_active = false;
        vk_ops.push_back({false, slot});
    };

    constexpr u64 kQ0 = 0x200000ull; // 16-byte aligned begin (+0), end (+8)
    constexpr u64 kQ1 = 0x200100ull;
    constexpr u64 kQ2 = 0x200200ull;
    constexpr u64 kQ3 = 0x200300ull;
    constexpr u64 kQ4 = 0x200400ull;

    // Preamble before Draw 0: ZPASS_DONE(kQ0 + 0)
    occ.QueueEvent(kQ0 + 0);
    assert(occ.PrepareBeforeDraw(0u, alloc_slot, record_ev, emit_begin, emit_end)); // Draw 0 (samples = 11)
    occ.CommitEventAfterDraws(kQ0 + 8, record_ev, emit_end);

    // Query 1 spans 2 consecutive draws (Draw 1: 20 samples, Draw 2: 30 samples -> 50 total)
    occ.CommitEventAfterDraws(kQ1 + 0, record_ev, emit_end);
    assert(occ.PrepareBeforeDraw(1u, alloc_slot, record_ev, emit_begin, emit_end)); // Draw 1
    assert(occ.PrepareBeforeDraw(2u, alloc_slot, record_ev, emit_begin, emit_end)); // Draw 2 (shares slot!)
    occ.CommitEventAfterDraws(kQ1 + 8, record_ev, emit_end);

    // Nested queries kQ2 (Draw 3 + Draw 4 = 7 + 13 = 20) and kQ3 (Draw 3 = 7)
    occ.CommitEventAfterDraws(kQ2 + 0, record_ev, emit_end);
    occ.CommitEventAfterDraws(kQ3 + 0, record_ev, emit_end);
    assert(occ.PrepareBeforeDraw(3u, alloc_slot, record_ev, emit_begin, emit_end)); // Draw 3
    occ.CommitEventAfterDraws(kQ3 + 8, record_ev, emit_end);
    assert(occ.PrepareBeforeDraw(4u, alloc_slot, record_ev, emit_begin, emit_end)); // Draw 4
    occ.CommitEventAfterDraws(kQ2 + 8, record_ev, emit_end);

    // Draw 5 outside any query (unqueried geometry inside the SAME secondary!)
    assert(occ.PrepareBeforeDraw(5u, alloc_slot, record_ev, emit_begin, emit_end));
    assert(!occ.covers_all_draws);

    // Query 4 opens before Draw 6 and stays open across span close!
    occ.QueueEvent(kQ4 + 0);
    assert(occ.PrepareBeforeDraw(6u, alloc_slot, record_ev, emit_begin, emit_end)); // Draw 6 (samples = 99)
    assert(query_currently_active);

    // Close secondary: FinalizeBeforeEnd MUST close the active segment (VUID-vkEndCommandBuffer-None-00061)!
    occ.FinalizeBeforeEnd(emit_end);
    assert(!query_currently_active);
    assert(occ.Counting()); // kQ4 is still open for primary continuation after the span!

    // Exactly 5 query segments allocated for 7 draws (Draw 1+2 shared slot 1; Draw 5 needed no slot!):
    assert(allocated_slots.size() == 5u);
    assert(vk_ops.size() == 10u);

    // Verify exact running-total counter deltas (matching occlusion_resolve.comp):
    const std::array<u64, 5> seg_samples{11ull, 50ull, 7ull, 13ull, 99ull};
    auto resolve_at = [&](u64 target_addr) -> u64 {
        for (const auto& ev : events) {
            if (ev.address == target_addr) {
                u64 sum = 0;
                for (u32 s = 0; s < ev.segments_ended; ++s) {
                    sum += seg_samples[s];
                }
                return sum;
            }
        }
        assert(false && "missing event");
        return 0;
    };
    assert(resolve_at(kQ0 + 8) - resolve_at(kQ0 + 0) == 11ull);
    assert(resolve_at(kQ1 + 8) - resolve_at(kQ1 + 0) == 50ull);
    assert(resolve_at(kQ3 + 8) - resolve_at(kQ3 + 0) == 7ull);
    assert(resolve_at(kQ2 + 8) - resolve_at(kQ2 + 0) == 20ull);
    assert(resolve_at(kQ4 + 0) == 11ull + 50ull + 7ull + 13ull);

    // 2. Span where EVERY draw is inside an occlusion query preserves `covers_all_draws == true`:
    SpanOcclusionCoalescer full_occ{};
    full_occ.QueueEvent(kQ0 + 0);
    assert(full_occ.PrepareBeforeDraw(0u, alloc_slot, record_ev, emit_begin, emit_end));
    full_occ.CommitEventAfterDraws(kQ0 + 8, record_ev, emit_end);
    full_occ.FinalizeBeforeEnd(emit_end);
    assert(full_occ.covers_all_draws);
    assert(!full_occ.Counting());

    // 3. Pool exhaustion returns false cleanly without emitting beginQuery:
    SpanOcclusionCoalescer exhausted{};
    exhausted.QueueEvent(kQ0 + 0);
    auto fail_alloc = [](u32&) -> bool { return false; };
    assert(!exhausted.PrepareBeforeDraw(0u, fail_alloc, record_ev, emit_begin, emit_end));
    assert(!query_currently_active);
}

void TestEffectiveStencilWritesPrecision() {
    Gcn::Regs regs{};
    Gcn::RegTouched touched{};
    Gcn::ResetRegs(regs, touched);
    regs.depth_buffer.stencil_info.format = Gcn::DepthBuffer::StencilFormat::Stencil8;
    regs.depth_buffer.stencil_read_base = 0x1000u;
    regs.depth_control.stencil_enable = 1u;

    // 1. write_mask == 0 -> read-only stencil!
    regs.stencil_ref_front.stencil_write_mask = 0u;
    regs.stencil_control.stencil_zpass_front = Gcn::StencilFunc::ReplaceTest;
    assert(!EffectiveStencilWrites(regs));

    // 2. write_mask != 0, but all front ops are Keep (and backface disabled) -> read-only stencil!
    regs.stencil_ref_front.stencil_write_mask = 0xFFu;
    regs.stencil_control.stencil_fail_front = Gcn::StencilFunc::Keep;
    regs.stencil_control.stencil_zpass_front = Gcn::StencilFunc::Keep;
    regs.stencil_control.stencil_zfail_front = Gcn::StencilFunc::Keep;
    regs.depth_control.backface_enable = 0u;
    regs.stencil_ref_back.stencil_write_mask = 0xFFu;
    regs.stencil_control.stencil_zpass_back = Gcn::StencilFunc::Invert;
    assert(!EffectiveStencilWrites(regs));

    // 3. Enabling backface activates back stencil write:
    regs.depth_control.backface_enable = 1u;
    assert(EffectiveStencilWrites(regs));

    // 4. Stencil clear mode masks dynamic write mask to 0 in EmitDynamicState -> false:
    regs.depth_render_control.stencil_clear_enable = 1u;
    assert(!EffectiveStencilWrites(regs));
    regs.depth_render_control.stencil_clear_enable = 0u;

    // 5. Front face write active:
    regs.depth_control.backface_enable = 0u;
    regs.stencil_ref_front.stencil_write_mask = 0x01u;
    regs.stencil_control.stencil_zpass_front = Gcn::StencilFunc::AddClamp;
    assert(EffectiveStencilWrites(regs));
}

int main() {
    TestDirtyClassification();
    TestPrepRowTemplateSingleAndMultistage();
    TestCanonicalPrimitiveTopology();
    TestVsharpBufferSizeSaturationAndNumDwords();
    TestStage3ScissorClampBoundsAndClearStateConservation();
    TestStage5DynamicStateAndColorWriteMask();
    TestStage5SpanOcclusionCoalescerStateMachine();
    TestEffectiveStencilWritesPrecision();
    std::puts("PASS: dcb-dirty-row-cache-test");
    return 0;
}
