// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: the motion plan of a vertex program (camera 4x4 / 3x4 + projection, bone
// palette, per-instance world matrix, procedural offset), the camera the V2 tracker builds from
// such a matrix, and the instance history that follows a bush by the hash of its world matrix
// when culling repacks the instances. Synthetic programs and matrices: no GPU, no game.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "render/v2_motion_bind.h"
#include "shader/core/shader_c_abi.h"
#include "shader/v2/decode/isa.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/plan/motion_plan.h"
#include "shader/v2/plan/plan.h"
#include "upscale/camera_matrices.h"
#include "upscale/motion_history.h"
#include "upscale/v2_camera_tracker.h"

namespace {

using namespace GcnV2;
using namespace GcnV2::Ir;
using GcnInst = GcnV2::Inst;
using GcnV2::Plan::CameraLayout;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

void ExpectNear(float got, float want, float tolerance, std::string_view what) {
    if (!(std::abs(got - want) <= tolerance)) {
        std::printf("FAIL: %s: got %g, want %g\n", std::string(what).c_str(), got, want);
        ++failures;
    }
}

// --- synthetic vertex programs ------------------------------------------------------------

GcnInst Make(std::string_view name, Encoding encoding, InstCategory category) {
    GcnInst inst;
    inst.name = name.data();
    inst.encoding = encoding;
    inst.length = 4;
    inst.format.inst_category = category;
    return inst;
}

void Src(GcnInst& inst, u32 index, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.src[index].field = field;
    inst.src[index].code = code;
    inst.src[index].type = type;
    inst.src_count = std::max(inst.src_count, index + 1);
}

void Dst(GcnInst& inst, u32 index, OperandField field, u32 code,
         ScalarType type = ScalarType::Uint32) {
    inst.dst[index].field = field;
    inst.dst[index].code = code;
    inst.dst[index].type = type;
    inst.dst_count = std::max(inst.dst_count, index + 1);
}

/// BUFFER_LOAD_DWORD{,X2,X3,X4} v[data..] from the V# in s[4*sharp .. 4*sharp+3] at a constant
/// byte offset; with `index_vgpr` >= 0 VADDR is also a byte offset (OFFEN) the program computed.
GcnInst BufferLoad(u32 data, u32 sharp, u32 offset, u32 count, int offset_vgpr = -1) {
    static const char* names[] = {"", "BUFFER_LOAD_DWORD", "BUFFER_LOAD_DWORDX2",
                                  "BUFFER_LOAD_DWORDX3", "BUFFER_LOAD_DWORDX4"};
    GcnInst load = Make(names[count], Encoding::MUBUF, InstCategory::VectorMemory);
    load.control.mubuf.offen = offset_vgpr >= 0 ? 1 : 0;
    load.control.mubuf.offset = offset;
    load.control.mubuf.count = count;
    Src(load, 0, OperandField::VectorGPR, offset_vgpr >= 0 ? u32(offset_vgpr) : 0);
    Src(load, 1, OperandField::VectorGPR, data);
    Src(load, 2, OperandField::ScalarGPR, sharp);
    Dst(load, 0, OperandField::VectorGPR, data);
    return load;
}

GcnInst Float(std::string_view name, u32 dst, u32 a, u32 b) {
    GcnInst inst = Make(name, Encoding::VOP2, InstCategory::VectorALU);
    Src(inst, 0, OperandField::VectorGPR, a, ScalarType::Float32);
    Src(inst, 1, OperandField::VectorGPR, b, ScalarType::Float32);
    Dst(inst, 0, OperandField::VectorGPR, dst, ScalarType::Float32);
    return inst;
}

/// dst = a * 48 (or any literal): the index scaled by a record stride.
GcnInst MulLiteral(u32 dst, u32 a, u32 literal) {
    GcnInst inst = Make("V_MUL_U32_U24", Encoding::VOP2, InstCategory::VectorALU);
    Src(inst, 0, OperandField::LiteralConst, literal);
    Src(inst, 1, OperandField::VectorGPR, a);
    Dst(inst, 0, OperandField::VectorGPR, dst);
    return inst;
}

GcnInst Move(u32 dst, u32 src) {
    GcnInst inst = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(inst, 0, OperandField::VectorGPR, src, ScalarType::Float32);
    Dst(inst, 0, OperandField::VectorGPR, dst, ScalarType::Float32);
    return inst;
}

GcnInst ExportPosition(u32 x, u32 y, u32 z, u32 w) {
    GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
    exp.control.exp.target = 12; // POS0
    exp.control.exp.en = 0xF;
    exp.control.exp.done = 1;
    exp.control.exp.vm = 1;
    Src(exp, 0, OperandField::VectorGPR, x);
    Src(exp, 1, OperandField::VectorGPR, y);
    Src(exp, 2, OperandField::VectorGPR, z);
    Src(exp, 3, OperandField::VectorGPR, w);
    return exp;
}

/// out = row . (px, py, pz) + row.w, the row in v[row..row+3], the point in v4..v6.
void Dot4(std::vector<GcnInst>& code, u32 out, u32 row, u32 px, u32 py, u32 pz) {
    code.push_back(Float("V_MUL_F32", out, row, px));
    code.push_back(Float("V_MAC_F32", out, row + 1, py));
    code.push_back(Float("V_MAC_F32", out, row + 2, pz));
    code.push_back(Float("V_ADD_F32", out, out, row + 3));
}

struct Analyzed {
    Plan::Plan plan;
    Plan::MotionPlan motion;
    bool ok = false;
};

Analyzed Analyze(const std::vector<GcnInst>& code) {
    Analyzed result;
    Ps4Abi::IrProgram program;
    BuildError error;
    if (!BuildFromInstructions(code, program, &error)) {
        std::printf("FAIL: build: %s at pc %u\n", error.message.c_str(), error.pc);
        ++failures;
        return result;
    }
    result.plan = Plan::BuildPlan(program);
    const auto raw_motion = Plan::AnalyzeMotionPlan(program, result.plan);
    result.motion = CoreAbi::ToMotionPlan(raw_motion.ToAbi());
    result.ok = true;
    return result;
}

/// pos = ViewProj(s[0:3]; 4x4 at `offset`) * (v4, v5, v6, 1).
std::vector<GcnInst> ViewProjectionProgram(u32 offset) {
    std::vector<GcnInst> code;
    for (u32 row = 0; row < 4; ++row) {
        code.push_back(BufferLoad(8 + row * 4, 0, offset + row * 16, 4));
    }
    for (u32 row = 0; row < 4; ++row) {
        Dot4(code, 24 + row, 8 + row * 4, 4, 5, 6);
    }
    code.push_back(ExportPosition(24, 25, 26, 27));
    return code;
}

/// view (3x4 at s[0:3] + `view_offset`) of (v4..v6), then the projection's elements 0, 5, 10, 11
/// from s[4:7] (clip = (P0 x, P5 y, P10 z + P11, z)). `extra` runs before the view (the world
/// transform: bones or an instance matrix), writing v4..v6.
std::vector<GcnInst> ViewAndProjectionProgram(u32 view_offset, std::vector<GcnInst> extra = {},
                                              bool wind = false) {
    std::vector<GcnInst> code = std::move(extra);
    for (u32 row = 0; row < 3; ++row) {
        code.push_back(BufferLoad(8 + row * 4, 0, view_offset + row * 16, 4));
    }
    if (wind) {
        // x += time, time = a dword of another buffer at a fixed offset: nothing a matrix has.
        code.push_back(BufferLoad(40, 3, 0x20, 1));
        code.push_back(Float("V_ADD_F32", 4, 4, 40));
    }
    Dot4(code, 24, 8, 4, 5, 6);
    Dot4(code, 25, 12, 4, 5, 6);
    Dot4(code, 26, 16, 4, 5, 6);
    code.push_back(BufferLoad(20, 1, 0, 1));
    code.push_back(BufferLoad(21, 1, 20, 1));
    code.push_back(BufferLoad(22, 1, 40, 1));
    code.push_back(BufferLoad(23, 1, 44, 1));
    code.push_back(Float("V_MUL_F32", 27, 20, 24));
    code.push_back(Float("V_MUL_F32", 28, 21, 25));
    code.push_back(Float("V_MUL_F32", 29, 22, 26));
    code.push_back(Float("V_ADD_F32", 29, 29, 23));
    code.push_back(ExportPosition(27, 28, 29, 26));
    return code;
}

/// A world transform: p = M[index] * p, M a 3x4 palette at s[8:11], the byte offset of the
/// record `index_vgpr * stride`. Writes v4..v6.
std::vector<GcnInst> WorldTransform(u32 index_vgpr, u32 stride) {
    std::vector<GcnInst> code;
    code.push_back(MulLiteral(30, index_vgpr, stride));
    for (u32 row = 0; row < 3; ++row) {
        code.push_back(BufferLoad(32 + row * 4, 2, row * 16, 4, 30));
    }
    // v4..v6 = M * p (written through temporaries so the next row still sees the old p).
    Dot4(code, 44, 32, 4, 5, 6);
    Dot4(code, 45, 36, 4, 5, 6);
    Dot4(code, 46, 40, 4, 5, 6);
    code.push_back(Move(4, 44));
    code.push_back(Move(5, 45));
    code.push_back(Move(6, 46));
    return code;
}

void TestPlanCamera4x4() {
    for (const u32 offset : {0u, 0x40u, 0x1A0u}) {
        const Analyzed a = Analyze(ViewProjectionProgram(offset));
        if (!a.ok) {
            return;
        }
        Expect(a.motion.camera_layout == CameraLayout::ViewProjection4x4,
               "a 4x4 view-projection is found at any offset (layout)");
        Expect(a.motion.camera_slot == 0 && a.motion.camera_offset == offset,
               "the 4x4 camera's slot and byte offset are the buffer's, not a fixed 864-byte layout");
        Expect(!a.motion.has_bone_palette && !a.motion.has_instance_matrix,
               "a camera-only program has no palette or instance matrix");
        Expect(!a.motion.has_procedural_vertex_offset, "a camera-only program has no wind");
    }
}

void TestPlanCamera3x4() {
    const Analyzed a = Analyze(ViewAndProjectionProgram(0x20));
    if (!a.ok) {
        return;
    }
    Expect(a.motion.camera_layout == CameraLayout::View3x4Projection4x4,
           "a 3x4 view with a projection block is found (layout)");
    Expect(a.motion.camera_slot != Plan::NoSlot && a.motion.camera_offset == 0x20,
           "the 3x4 view's byte offset");
    Expect(a.motion.projection_slot != Plan::NoSlot && a.motion.projection_slot != a.motion.camera_slot,
           "the projection is in its own buffer");
    Expect(a.motion.projection_offset == 0, "the projection block's byte offset");
    Expect(!a.motion.has_procedural_vertex_offset, "no wind in a plain view+projection program");
}

void TestPlanBonesAndInstances() {
    {
        // The bone index is a vertex attribute (v7) scaled by the 48-byte matrix.
        const Analyzed a = Analyze(ViewAndProjectionProgram(0, WorldTransform(7, 48)));
        if (a.ok) {
            Expect(a.motion.Valid(), "bones: the camera is still found behind a bone transform");
            Expect(a.motion.has_bone_palette, "an attribute index * 48 is a bone palette");
            Expect(a.motion.bone_stride == 48, "bone palette stride 48");
            Expect(!a.motion.has_instance_matrix, "a bone palette is not an instance matrix");
        }
    }
    {
        const Analyzed a = Analyze(ViewAndProjectionProgram(0, WorldTransform(7, 64)));
        if (a.ok) {
            Expect(a.motion.has_bone_palette && a.motion.bone_stride == 64, "bone palette stride 64");
        }
    }
    {
        // v1 is the instance id of the prologue.
        const Analyzed a = Analyze(ViewAndProjectionProgram(0, WorldTransform(1, 48)));
        if (a.ok) {
            Expect(a.motion.Valid(), "instances: the camera is found behind an instance transform");
            Expect(a.motion.has_instance_matrix, "an instance id * 48 indexes a world matrix");
            Expect(a.motion.instance_slot != Plan::NoSlot, "the instance matrix has a slot");
            Expect(!a.motion.has_bone_palette, "an instance matrix is not a bone palette");
            Expect(!a.motion.has_procedural_vertex_offset,
                   "a static instanced program has no procedural offset");
        }
    }
    {
        const Analyzed a = Analyze(ViewAndProjectionProgram(0, WorldTransform(1, 48), true));
        if (a.ok) {
            Expect(a.motion.has_instance_matrix, "wind: the instance matrix is still found");
            Expect(a.motion.has_procedural_vertex_offset,
                   "a time uniform added to the position is a procedural vertex offset");
        }
    }
}

void TestPlanWithoutPosition() {
    const Analyzed a = Analyze({BufferLoad(8, 0, 0, 4)});
    Expect(a.ok && !a.motion.Valid(), "a program without a POS0 export has no motion plan");
}

// --- the tracker's camera -----------------------------------------------------------------

using Matrix4 = Vulkan::CameraMatrices::Matrix4;

/// A rigid world-to-view 3x4 looking along +z from `eye` after a yaw.
std::array<float, 12> MakeView(float yaw, float ex, float ey, float ez) {
    const float c = std::cos(yaw), s = std::sin(yaw);
    // rows of R: x' = (c, 0, -s), y' = (0, 1, 0), z' = (s, 0, c); t = -R * eye
    std::array<float, 12> v = {c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0};
    for (int r = 0; r < 3; ++r) {
        v[r * 4 + 3] = -(v[r * 4] * ex + v[r * 4 + 1] * ey + v[r * 4 + 2] * ez);
    }
    return v;
}

/// Column-vector D3D perspective: row 3 = {0, 0, 1, 0}.
std::array<float, 16> MakeProjection(float xs, float ys, float zs, float zo, bool transposed) {
    std::array<float, 16> p = {xs, 0, 0, 0, 0, ys, 0, 0, 0, 0, zs, zo, 0, 0, 1, 0};
    if (transposed) {
        const auto t = p;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                p[r * 4 + c] = t[c * 4 + r];
            }
        }
    }
    return p;
}

std::array<float, 16> MultiplyRows(const std::array<float, 16>& a, const std::array<float, 16>& b) {
    return Vulkan::CameraMatrices::Multiply(a, b);
}

std::array<float, 16> ViewAs4x4(const std::array<float, 12>& v) {
    return {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], 0, 0, 0, 1};
}

void TestTrackerCamera() {
    using namespace Vulkan::V2Camera;
    const auto view = MakeView(0.4f, 3.0f, 1.5f, -8.0f);
    const auto projection = MakeProjection(1.2f, 2.1f, 1.001f, -0.1001f, false);
    Camera a, b, c;
    Expect(FromViewAndProjection(view.data(), projection.data(), a), "3x4 view + 4x4 projection");
    ExpectNear(a.proj[0], 1.2f, 1e-6f, "x scale");
    ExpectNear(a.proj[1], 2.1f, 1e-6f, "y scale");
    ExpectNear(a.proj[2], 1.001f, 1e-6f, "z scale");
    ExpectNear(a.proj[3], -0.1001f, 1e-6f, "z offset");
    // The same projection, row-vector (transposed) form.
    const auto transposed = MakeProjection(1.2f, 2.1f, 1.001f, -0.1001f, true);
    Expect(FromViewAndProjection(view.data(), transposed.data(), b), "transposed projection");
    ExpectNear(b.proj[3], -0.1001f, 1e-6f, "transposed z offset");
    // The world-to-clip product of the two: the decomposition returns the same camera.
    const auto view_projection = MultiplyRows(MakeProjection(1.2f, 2.1f, 1.001f, -0.1001f, false),
                                              ViewAs4x4(view));
    Expect(FromViewProjection(view_projection.data(), c), "4x4 view-projection decomposes");
    ExpectNear(c.proj[0], 1.2f, 1e-4f, "VP: x scale");
    ExpectNear(c.proj[1], 2.1f, 1e-4f, "VP: y scale");
    ExpectNear(c.proj[2], 1.001f, 1e-4f, "VP: z scale");
    ExpectNear(c.proj[3], -0.1001f, 1e-4f, "VP: z offset");
    for (int i = 0; i < 12; ++i) {
        ExpectNear(c.view[i], view[i], 1e-4f, "VP: view matrix");
    }
    // A camera-relative matrix (the engine subtracts the camera before the view): rotation and
    // projection only, flagged, and compared as such.
    Expect(a.translation_known, "a camera with a position has a translation");
    const auto relative_view = MakeView(0.4f, 0.0f, 0.0f, 0.0f);
    const auto relative_vp = MultiplyRows(MakeProjection(1.2f, 2.1f, 1.001f, -0.1001f, false),
                                          ViewAs4x4(relative_view));
    Camera relative;
    Expect(FromViewProjection(relative_vp.data(), relative), "camera-relative view-projection");
    Expect(!relative.translation_known, "no translation in a camera-relative matrix");
    ExpectNear(MaxReprojectionError(relative, relative, a, a, 1920, 1080), 0.0f, 0.05f,
               "a camera-relative matrix agrees with the full camera on rotation and projection");
    // A matrix that is not a camera.
    std::array<float, 16> junk{};
    for (int i = 0; i < 16; ++i) {
        junk[i] = float(i) * 0.37f - 2.0f;
    }
    Camera rejected;
    Expect(!FromViewProjection(junk.data(), rejected), "junk is not a view-projection");
    Expect(!FromViewAndProjection(view.data(), junk.data(), rejected), "junk is not a projection");

    // Frames: the camera turns and moves; both sources of the same pair agree to far less than
    // the verify threshold, and a wrong projection is caught.
    const auto previous_view = MakeView(0.38f, 2.9f, 1.5f, -8.1f);
    Camera a_previous, c_previous;
    Expect(FromViewAndProjection(previous_view.data(), projection.data(), a_previous), "previous camera");
    const auto previous_vp = MultiplyRows(MakeProjection(1.2f, 2.1f, 1.001f, -0.1001f, false),
                                          ViewAs4x4(previous_view));
    Expect(FromViewProjection(previous_vp.data(), c_previous), "previous VP camera");
    ExpectNear(MaxReprojectionError(a, a_previous, c, c_previous, 1920, 1080), 0.0f, 0.05f,
               "3x4+P and VP of the same cameras reproject within 0.05 px");
    Camera wrong = a;
    wrong.proj[0] *= 1.02f;
    Expect(MaxReprojectionError(a, a_previous, wrong, a_previous, 1920, 1080) > 0.05f,
           "a 2% error in the projection is caught");
}

// --- the instance history -----------------------------------------------------------------

Vulkan::Motion::Draw BushDraw(uint32_t instances) {
    Vulkan::Motion::Draw draw;
    draw.shader = 0xB05;
    draw.geometry = 7;
    draw.indices = 0x1000;
    draw.topology = 3;
    draw.index_count = 36;
    draw.instances = instances;
    draw.first_instance = 0;
    draw.vertices = {0, 12};
    return draw;
}

void TestInstanceHistory() {
    using Vulkan::Motion::History;
    // Frame 0: bushes A..E visible. Frame 1: the camera turned; culling dropped A and C, added
    // F, and the survivors moved to other indices (the buffer also moved: the draw does not know).
    const std::vector<uint64_t> frame0 = {0xA, 0xB, 0xC, 0xD, 0xE};
    const std::vector<uint64_t> frame1 = {0xF, 0xE, 0xB, 0xD};
    std::vector<uint32_t> table;
    {
        // Static bushes: the ones seen last frame are skipped, the new one stores.
        History history(1 << 16);
        auto first = history.PrepareInstanced(BushDraw(5), frame0, true, table);
        Expect(first.store != 0 && first.load == 0, "static: first frame stores, nothing to load");
        for (uint32_t entry : table) {
            Expect(entry == History::InstanceNew, "static: every instance is new in the first frame");
        }
        history.NextFrame();
        auto second = history.PrepareInstanced(BushDraw(4), frame1, true, table);
        Expect(table.size() == 4, "static: one entry per instance");
        Expect(table[0] == History::InstanceNew, "static: the new bush F is stored");
        Expect(table[1] == History::InstanceSkip && table[2] == History::InstanceSkip &&
                   table[3] == History::InstanceSkip,
               "static: bushes seen last frame are skipped whatever their index");
        Expect(second.load == 0, "static: nothing is loaded from the positions buffer");
        history.NextFrame();
        // Frame 2 shows exactly the same bushes: nothing to store, nothing to load.
        auto third = history.PrepareInstanced(BushDraw(4), frame1, true, table);
        Expect(third.store == 0 && third.load == 0, "static: an all-known draw uses no positions");
        for (uint32_t entry : table) {
            Expect(entry == History::InstanceSkip, "static: all skipped when all are known");
        }
    }
    {
        // Swaying bushes: each survivor loads its own slot of last frame.
        History history(1 << 16);
        auto first = history.PrepareInstanced(BushDraw(5), frame0, false, table);
        history.NextFrame();
        auto second = history.PrepareInstanced(BushDraw(4), frame1, false, table);
        Expect(second.store != 0 && second.load == first.store,
               "wind: the draw loads last frame's store of the same draw (instance count changed)");
        // frame1 = {F, E, B, D}; frame0 slots: A0 B1 C2 D3 E4 -> E=4, B=1, D=3 (+1 each).
        Expect(table[0] == History::InstanceNew, "wind: the new bush has no history (valid = 0)");
        Expect(table[1] == 4 + 1, "wind: E finds its own slot");
        Expect(table[2] == 1 + 1, "wind: B finds its own slot");
        Expect(table[3] == 3 + 1, "wind: D finds its own slot");
        // Another draw of the same mesh (the key repeats) keeps its own history.
        History twice(1 << 16);
        twice.PrepareInstanced(BushDraw(2), std::vector<uint64_t>{1, 2}, false, table);
        twice.PrepareInstanced(BushDraw(2), std::vector<uint64_t>{3, 4}, false, table);
        twice.NextFrame();
        twice.PrepareInstanced(BushDraw(2), std::vector<uint64_t>{1, 2}, false, table);
        Expect(table[0] == 1 && table[1] == 2, "wind: the first draw of a mesh finds the first draw");
        twice.PrepareInstanced(BushDraw(2), std::vector<uint64_t>{3, 4}, false, table);
        Expect(table[0] == 1 && table[1] == 2, "wind: the second draw finds the second draw");
    }
    {
        // A wrong instance count for the hashes is refused, not read past.
        History history(1 << 16);
        auto refused = history.PrepareInstanced(BushDraw(3), frame0, true, table);
        Expect(refused.store == 0 && refused.load == 0 && history.stats.invalid == 1,
               "hashes and instance count must agree");
    }
}

// --- the instance matrix identity ---------------------------------------------------------

void TestInstanceMatrixHash() {
    using Vulkan::V2Motion::HashInstanceMatrix;
    // A static 3x4 [R|t] whose components are exact multiples of 1/64: a few ULP of noise cannot
    // cross a quantization step's rounding boundary.
    const std::array<float, 12> base = {
        0.703125f, 0.0f, -0.703125f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.703125f, 0.0f, 0.703125f, 0.0f,
    };
    std::array<float, 12> noisy = base;
    for (float& component : noisy) {
        component += 2e-6f; // the noise the CPU's matrix rebuild adds
    }
    std::array<float, 12> negative_zero = base;
    negative_zero[1] = -0.0f;
    negative_zero[3] = -0.0f;
    Expect(HashInstanceMatrix(base.data(), 48, true) ==
               HashInstanceMatrix(noisy.data(), 48, true),
           "quantized: a few ULP of noise keep the instance's identity");
    Expect(HashInstanceMatrix(base.data(), 48, true) ==
               HashInstanceMatrix(negative_zero.data(), 48, true),
           "quantized: -0.0 and +0.0 are the same matrix");
    std::array<float, 12> moved = base;
    moved[3] = 0.02f;
    Expect(HashInstanceMatrix(base.data(), 48, true) !=
               HashInstanceMatrix(moved.data(), 48, true),
           "quantized: a 2 cm move changes the identity");
    // BB_V2_INSTANCE_QUANTIZE=0: the raw bytes, where the same noise does change the hash.
    Expect(HashInstanceMatrix(base.data(), 48, false) !=
               HashInstanceMatrix(noisy.data(), 48, false),
           "raw fallback: noise changes the hash");
    Expect(HashInstanceMatrix(base.data(), 48, false) !=
               HashInstanceMatrix(negative_zero.data(), 48, false),
           "raw fallback: -0.0 is a different byte pattern");
    // A non-finite or out-of-range component does not reach llround: the quantized hash is the
    // same as the raw one (the fallback), so it cannot overflow or merge distinct matrices.
    std::array<float, 12> nan = base;
    nan[5] = std::numeric_limits<float>::quiet_NaN();
    Expect(HashInstanceMatrix(nan.data(), 48, true) == HashInstanceMatrix(nan.data(), 48, false),
           "quantized: a NaN matrix falls back to the raw hash");
    std::array<float, 12> inf = base;
    inf[7] = std::numeric_limits<float>::infinity();
    Expect(HashInstanceMatrix(inf.data(), 48, true) == HashInstanceMatrix(inf.data(), 48, false),
           "quantized: an infinite matrix falls back to the raw hash");
    std::array<float, 12> huge = base;
    huge[0] = 1e20f;
    Expect(HashInstanceMatrix(huge.data(), 48, true) == HashInstanceMatrix(huge.data(), 48, false),
           "quantized: an out-of-range component falls back to the raw hash");
    // A 4x4 record: the quantized identity is the 3x4 [R|t]; the last row is ignored, while the
    // raw fallback still hashes all 64 bytes.
    std::array<float, 16> affine4 = {};
    std::copy(base.begin(), base.end(), affine4.begin());
    affine4[15] = 1.0f;
    std::array<float, 16> other_row = affine4;
    other_row[12] = 1.0f; // a projective row, not an affine matrix
    Expect(HashInstanceMatrix(affine4.data(), 64, true) ==
               HashInstanceMatrix(other_row.data(), 64, true),
           "quantized: a 64-byte record hashes only its 3x4");
    Expect(HashInstanceMatrix(affine4.data(), 64, false) !=
               HashInstanceMatrix(other_row.data(), 64, false),
           "raw fallback: a 64-byte record hashes all its bytes");
    setenv("BB_V2_INSTANCE_QUANTIZE", "0", 1);
    Expect(!Vulkan::V2Motion::InstanceQuantizeEnabled(), "BB_V2_INSTANCE_QUANTIZE=0 disables");
    setenv("BB_V2_INSTANCE_QUANTIZE", "1", 1);
    Expect(Vulkan::V2Motion::InstanceQuantizeEnabled(), "BB_V2_INSTANCE_QUANTIZE=1 enables");
    unsetenv("BB_V2_INSTANCE_QUANTIZE");
}

} // namespace

int main() {
    TestPlanCamera4x4();
    TestPlanCamera3x4();
    TestPlanBonesAndInstances();
    TestPlanWithoutPosition();
    TestTrackerCamera();
    TestInstanceHistory();
    TestInstanceMatrixHash();
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS: v2 universal motion\n");
    return 0;
}
