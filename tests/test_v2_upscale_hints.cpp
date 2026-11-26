// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: the upscale hints (plan/upscale_hints.cpp) on hand-built SSA programs,
// and what the upscaler and the sampler binder do with them. No GPU.
#include <cstdio>
#include <string_view>

#include "render/v2_bind_image.h"
#include "shader/core/shader_c_abi.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/upscale_hints.h"
#include "shader/v2/spirv/spirv.h"
#include "upscale/upscaler_hints.h"

namespace {

using namespace GcnV2;
using namespace GcnV2::Ir;
using Plan::PsMaterialClass;
using Plan::UpscaleHints;
using Plan::VsRole;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %.*s\n", int(what.size()), what.data());
        ++failures;
    }
}

constexpr u32 One = 0x3f800000u;

// One block, built by hand: the analysis only reads values, ops and the memory payloads.
struct Builder {
    Program program;
    Plan::Plan plan;

    Builder() : program{&CoreRegModel()} {
        program.blocks.emplace_back();
    }
    static const Ir::RegisterModel& CoreRegModel() noexcept {
        static const Ir::RegisterModel model =
            CoreAbi::ToRegisterModel(GcnAbiRegisterModel());
        return model;
    }
    Block& B() {
        return program.blocks[0];
    }
    u32 Vgpr(u32 index) {
        return program.AddValue(Type::B32, false, ValueKind::Entry,
                                GcnReg::Vgpr(u16(index)));
    }
    u32 Const(u32 bits) {
        return program.AddInst(B(), Op::Const, Type::B32, true, {}, bits);
    }
    u32 Mul(u32 a, u32 b) {
        return program.AddInst(B(), Op::FMul, Type::F32, false, {a, b});
    }
    u32 Copy(u32 a) {
        return program.AddInst(B(), Op::Copy, Type::B32, false, {a});
    }
    u32 Mem(const MemInfo& info) {
        program.mem.push_back(info);
        return u32(program.mem.size() - 1);
    }
    u32 Interp(u32 attr, u32 chan) {
        MemInfo info;
        info.kind = MemKind::Interp;
        info.space = MemSpace::Interp;
        info.attr = u8(attr);
        info.chan = u8(chan);
        return program.AddInst(B(), Op::Interp, Type::B32, false, {Vgpr(8), Const(0)}, Mem(info));
    }
    u32 Exec() {
        return program.AddValue(Type::B64, false, ValueKind::Entry, GcnReg::Exec());
    }
    u32 Mask(Op op, u32 a, u32 b) {
        return program.AddInst(B(), op, Type::B64, false, {a, b});
    }
    // An export with VM: `exec` is the mask the lanes still have there.
    void ExportVm(std::vector<u32> data, u32 exec) {
        MemInfo info;
        info.kind = MemKind::Export;
        info.space = MemSpace::Export;
        info.exp_target = 0;
        info.exp_en = u8((1u << data.size()) - 1);
        info.flags = MemVm;
        info.exec_arg = u8(data.size());
        data.push_back(exec);
        program.AddVoid(B(), Op::Export, std::move(data), Mem(info));
    }
    void Export(u32 target, std::vector<u32> data, u32 flags = 0) {
        MemInfo info;
        info.kind = MemKind::Export;
        info.space = MemSpace::Export;
        info.exp_target = u8(target);
        info.exp_en = u8((1u << data.size()) - 1);
        info.flags = flags;
        program.AddVoid(B(), Op::Export, std::move(data), Mem(info));
    }
    // A 2D sample of `image` through `sampler` at (u, v); slots go into the plan by hand.
    void Sample(u32 image, u32 sampler, u32 u, u32 v, u32 flags = 0,
                MemKind kind = MemKind::ImageSample) {
        MemInfo info;
        info.kind = kind;
        info.space = MemSpace::Image;
        info.address_arg = 0;
        info.address_words = 2;
        info.flags = flags;
        const u32 index = Mem(info);
        program.AddInst(B(), MemOpcode(kind), Type::B32, false, {u, v}, index);
        plan.node_slots.resize(program.mem.size(), Plan::NoSlot);
        plan.node_sampler_slots.resize(program.mem.size(), Plan::NoSlot);
        plan.node_slots[index] = image;
        plan.node_sampler_slots[index] = sampler;
    }
    UpscaleHints Run(Spirv::Stage stage, const Spirv::VertexStageInfo* vertex = nullptr,
                     const Spirv::FragmentStageInfo* fragment = nullptr) {
        plan.node_slots.resize(program.mem.size(), Plan::NoSlot);
        plan.node_sampler_slots.resize(program.mem.size(), Plan::NoSlot);
        auto wrapped = CoreAbi::WrapExternalIr(program);
        const Ps4Abi::IrProgram abi_ir = Ps4Abi::IrProgram::NonOwning(wrapped.get());
        return CoreAbi::ToUpscaleHints(
            Plan::AnalyzeUpscale(abi_ir, plan, stage, vertex, fragment).ToAbi());
    }
};

Spirv::FragmentStageInfo FragCoordPrologue() {
    Spirv::FragmentStageInfo info;
    info.pos_x = true; // v0 = FragCoord.x, v1 = FragCoord.y (no barycentrics before them)
    info.pos_y = true;
    return info;
}

void TestVertexRoles() {
    {
        Builder b; // perspective: w is a product of an attribute
        const u32 pos = b.Vgpr(4);
        const u32 w = b.Mul(pos, b.Const(One));
        b.Export(12, {pos, pos, b.Mul(pos, pos), w});
        Expect(b.Run(Spirv::Stage::Vertex).vs_role == VsRole::Scene3D, "perspective w: Scene3D");
    }
    {
        Builder b; // z = w, as `v_mov z, w` after the projection
        const u32 pos = b.Vgpr(4);
        const u32 w = b.Mul(pos, b.Const(One));
        b.Export(12, {pos, pos, b.Copy(w), w});
        Expect(b.Run(Spirv::Stage::Vertex).vs_role == VsRole::Skybox, "z == w: Skybox");
    }
    {
        Builder b; // only the vertex index (v0) and constants
        const u32 index = b.Vgpr(0);
        const u32 x = b.Mul(index, b.Const(0x40000000u));
        b.Export(12, {x, x, b.Const(0), b.Const(One)});
        b.Export(32, {x, x});
        Expect(b.Run(Spirv::Stage::Vertex).vs_role == VsRole::FullscreenPass,
               "vertex index only, w = 1.0: FullscreenPass");
    }
    {
        Builder b; // the same with a fetch attribute (v4..v7) feeding the position
        const u32 x = b.Mul(b.Vgpr(4), b.Const(0x3a000000u));
        b.Export(12, {x, x, b.Const(0), b.Const(One)});
        Expect(b.Run(Spirv::Stage::Vertex).vs_role == VsRole::Ui2D,
               "orthographic with attributes: Ui2D");
    }
    {
        Builder b; // the prologue says where the attributes are: v4 is not one here
        Spirv::VertexStageInfo vertex;
        vertex.attributes.push_back({.location = 0, .dest_vgpr = 8});
        const u32 x = b.Mul(b.Vgpr(4), b.Const(0x3a000000u));
        b.Export(12, {x, x, b.Const(0), b.Const(One)});
        Expect(b.Run(Spirv::Stage::Vertex, &vertex).vs_role == VsRole::FullscreenPass,
               "attribute range from the vertex prologue");
    }
    {
        Builder b;
        Expect(b.Run(Spirv::Stage::Vertex).vs_role == VsRole::Unknown, "no POS0: Unknown");
    }
}

void TestFragmentUv() {
    const auto fragment = FragCoordPrologue();
    {
        Builder b; // surface texture at interpolated UVs; a LUT at constants; a screen buffer
        const u32 u = b.Interp(0, 0);
        const u32 v = b.Interp(0, 1);
        b.Sample(/*image*/ 0, /*sampler*/ 1, u, v);
        b.Sample(2, 3, b.Const(0x3f000000u), b.Const(0x3f000000u));
        b.Sample(4, 5, b.Mul(b.Vgpr(0), b.Const(0x3a000000u)), b.Mul(b.Vgpr(1), b.Const(0x3a000000u)));
        b.Export(0, {b.Const(One), b.Const(One), b.Const(One), b.Const(One)});
        const auto hints = b.Run(Spirv::Stage::Fragment, nullptr, &fragment);
        Expect(hints.SurfaceImage(0) && hints.SurfaceSampler(1), "varying UV: SurfaceVaryingUv");
        Expect(!hints.SurfaceImage(2) && !hints.SurfaceSampler(3), "constant UV: ScreenOrLutUv");
        Expect(!hints.SurfaceImage(4) && !hints.SurfaceSampler(5), "FragCoord UV: ScreenOrLutUv");
        Expect(hints.screen_sampling == 1, "FragCoord sample is recorded");
    }
    {
        Builder b; // the same S# used for a surface and for a screen buffer: no bias for the S#
        const u32 u = b.Interp(0, 0);
        const u32 v = b.Interp(0, 1);
        b.Sample(0, 1, u, v);
        b.Sample(2, 1, b.Vgpr(0), b.Vgpr(1));
        const auto hints = b.Run(Spirv::Stage::Fragment, nullptr, &fragment);
        Expect(hints.SurfaceImage(0) && !hints.SurfaceImage(2), "image masks stay per image");
        Expect(!hints.SurfaceSampler(1), "a shared sampler with a screen use is not biased");
    }
    {
        Builder b; // FragCoord reaching a varying UV through arithmetic makes it a screen UV
        const u32 u = b.Mul(b.Interp(0, 0), b.Vgpr(0));
        b.Sample(0, 1, u, b.Interp(0, 1));
        const auto hints = b.Run(Spirv::Stage::Fragment, nullptr, &fragment);
        Expect(!hints.SurfaceImage(0), "varying mixed with FragCoord is not a surface");
    }
    {
        Builder b; // a shadow comparison and a gather never count, whatever feeds them
        b.Sample(0, 1, b.Interp(0, 0), b.Interp(0, 1), MemCompare);
        b.Sample(2, 3, b.Interp(1, 0), b.Interp(1, 1), 0, MemKind::ImageGather);
        const auto hints = b.Run(Spirv::Stage::Fragment, nullptr, &fragment);
        Expect(!hints.SurfaceImage(0) && !hints.SurfaceSampler(1), "shadow compare: not a surface");
        Expect(!hints.SurfaceImage(2) && !hints.SurfaceSampler(3), "gather: not a surface");
    }
    {
        Builder b; // slots past the mask keep the old bias
        const auto hints = b.Run(Spirv::Stage::Fragment, nullptr, &fragment);
        Expect(hints.SurfaceSampler(Plan::UpscaleHintSlots + 3), "uncovered sampler slot: biased");
    }
}

void TestMaterialClass() {
    const auto fragment = FragCoordPrologue();
    const auto white = [](Builder& b) {
        return std::vector<u32>{b.Const(One), b.Const(One), b.Const(One), b.Const(One)};
    };
    {
        Builder b;
        b.Export(0, white(b));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class == PsMaterialClass::Opaque,
               "plain colour export: Opaque");
    }
    {
        Builder b; // VM on an export whose EXEC is still the entry mask is not a kill
        b.ExportVm(white(b), b.Exec());
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class == PsMaterialClass::Opaque,
               "VM export with the entry EXEC: Opaque");
    }
    {
        Builder b; // the prologue's s_wqm_b64 exec, exec
        b.ExportVm(white(b),
                   b.program.AddInst(b.B(), Op::QuadMask, Type::B64, false, {b.Exec()}));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class == PsMaterialClass::Opaque,
               "VM export after s_wqm: Opaque");
    }
    {
        Builder b; // wqm for the derivatives, the original mask put back before the export
        const u32 saved = b.Exec();
        const u32 wqm = b.program.AddInst(b.B(), Op::QuadMask, Type::B64, false, {saved});
        b.ExportVm(white(b), b.Mask(Op::And, wqm, saved));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class == PsMaterialClass::Opaque,
               "VM export after wqm and restore: Opaque");
    }
    {
        Builder b; // the mask read as two dwords and joined again
        const u32 saved = b.Exec();
        const u32 lo = b.program.AddInst(b.B(), Op::Lo32, Type::B32, false, {b.Copy(saved)});
        const u32 hi = b.program.AddInst(b.B(), Op::Hi32, Type::B32, false, {b.Copy(saved)});
        b.ExportVm(white(b), b.Mask(Op::Make64, lo, hi));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class == PsMaterialClass::Opaque,
               "VM export after Make64(Lo32, Hi32): Opaque");
    }
    {
        Builder b; // v_cmpx / s_and exec, exec, vcc before the export
        const u32 exec = b.Exec();
        b.ExportVm(white(b), b.Mask(Op::And, exec, b.Mask(Op::And, b.Exec(), b.Exec())));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class ==
                   PsMaterialClass::AlphaTest,
               "VM export after the mask was narrowed: AlphaTest");
    }
    {
        Builder b; // a divergent branch: exec_then = exec & cond, restored with `| saved`
        const u32 saved = b.Exec();
        const u32 then = b.Mask(Op::And, saved, b.Exec());
        b.ExportVm(white(b), b.Mask(Op::Or, then, saved));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class == PsMaterialClass::Opaque,
               "VM export after a restored branch: Opaque");
    }
    {
        Builder b; // `exp null`: target 9
        b.Export(9, {b.Const(0), b.Const(0), b.Const(0), b.Const(0)});
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class ==
                   PsMaterialClass::AlphaTest,
               "exp null: AlphaTest");
    }
    {
        Builder b; // a screen-space sample feeds a colour pass: refraction
        b.Sample(0, 1, b.Vgpr(0), b.Vgpr(1));
        b.Export(0, white(b));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class ==
                   PsMaterialClass::TranslucentOrRefractive,
               "FragCoord sample: TranslucentOrRefractive");
    }
    {
        Builder b; // one colour target, alpha from a varying
        b.Export(0, {b.Const(One), b.Const(One), b.Const(One), b.Interp(1, 3)});
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class ==
                   PsMaterialClass::TranslucentOrRefractive,
               "single target with variable alpha: TranslucentOrRefractive");
    }
    {
        Builder b; // a G-buffer pass: several targets, alpha is a material channel
        b.Export(0, {b.Const(One), b.Const(One), b.Const(One), b.Interp(1, 3)});
        b.Export(1, white(b));
        Expect(b.Run(Spirv::Stage::Fragment, nullptr, &fragment).ps_class == PsMaterialClass::Opaque,
               "G-buffer alpha: Opaque");
    }
}

void TestUsers() {
    // The binder: a screen buffer, LUT or shadow sampler keeps LOD 0 inside a biased G-buffer draw.
    Gcn::Sampler sharp{};
    const auto on = Vulkan::V2BindImage::PrepareSampler(0, 0, sharp, false, -1.0f, true);
    const auto off = Vulkan::V2BindImage::PrepareSampler(0, 0, sharp, false, -1.0f, false);
    Expect(on.extra_lod_bias == -1.0f, "surface sampler keeps the scene bias");
    Expect(off.extra_lod_bias == 0.0f, "screen sampler does not get the scene bias");

    using namespace UpscalerHints;
    UpscaleHints sky, full, scene, ui, translucent;
    sky.vs_role = VsRole::Skybox;
    full.vs_role = VsRole::FullscreenPass;
    scene.vs_role = VsRole::Scene3D;
    ui.vs_role = VsRole::Ui2D;
    translucent.ps_class = PsMaterialClass::TranslucentOrRefractive;
    const DrawState big_blend{.blend = true, .depth_write = false, .small_draw = false};
    const DrawState small_blend{.blend = true, .depth_write = false, .small_draw = true};
    const DrawState small_opaque{.blend = false, .depth_write = true, .small_draw = true};
    Expect(ClassifySceneDraw(nullptr, nullptr, big_blend) == SceneDraw::Blended,
           "old path: a large blended draw is an effect");
    Expect(ClassifySceneDraw(nullptr, nullptr, small_blend) == SceneDraw::Composite,
           "old path: a small draw is a composite");
    Expect(ClassifySceneDraw(&sky, nullptr, small_opaque) == SceneDraw::None, "sky: neither");
    Expect(ClassifySceneDraw(&full, nullptr, big_blend) == SceneDraw::Composite,
           "full-screen role: composite whatever the size");
    Expect(ClassifySceneDraw(&scene, nullptr, small_blend) == SceneDraw::Blended,
           "a blended billboard is an effect, not a composite");
    Expect(ClassifySceneDraw(&scene, &translucent, {.depth_write = true}) == SceneDraw::None,
           "a depth-writing draw is a surface even when translucent");
    Expect(ClassifySceneDraw(&scene, &translucent, {.small_draw = false}) == SceneDraw::Blended,
           "a refractive draw without blending is an effect");
    Expect(ClassifySceneDraw(&scene, nullptr, small_opaque) == SceneDraw::Composite,
           "a small opaque Scene3D draw keeps the size rule");
    Expect(ClassifySceneDraw(&ui, nullptr, small_blend) == SceneDraw::Composite,
           "Ui2D keeps the size rule");
}

} // namespace

int main() {
    TestVertexRoles();
    TestFragmentUv();
    TestMaterialClass();
    TestUsers();
    if (failures == 0) {
        std::printf("PASS: v2 upscale hints\n");
        return 0;
    }
    std::printf("FAIL: %d checks\n", failures);
    return 1;
}
