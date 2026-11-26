// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 4: typed memory/export/interpolation nodes and the resource plan
// on synthetic programs. The corpus is checked by ir-check and plan-diff.
#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "render/v2_bind_image.h"
#include "shader/core/shader_c_abi.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/decode/isa.h"
#include "shader/v2/decode/mimg_modifiers.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/ir/program.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/sampler_edits.h"

namespace {

using namespace GcnV2;
using namespace GcnV2::Ir;
using GcnInst = GcnV2::Inst;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

void ExpectEq(u64 got, u64 want, std::string_view what) {
    if (got != want) {
        std::printf("FAIL: %s: got 0x%llx, want 0x%llx\n", std::string(what).c_str(),
                    (unsigned long long)got, (unsigned long long)want);
        ++failures;
    }
}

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

bool Build(const std::vector<GcnInst>& insts, Program& program) {
    BuildError error;
    Ps4Abi::IrProgram abi;
    if (!BuildFromInstructions(insts, abi, &error)) {
        std::printf("FAIL: build: %s at pc %u\n", error.message.c_str(), error.pc);
        ++failures;
        return false;
    }
    program = CoreAbi::UnwrapIr(abi.Handle());
    return true;
}

Plan::Plan BuildPlanCompat(Ir::Program& program) {
    auto wrapped = CoreAbi::WrapExternalIr(program);
    const Ps4Abi::IrProgram abi = Ps4Abi::IrProgram::NonOwning(wrapped.get());
    return GcnV2::Plan::BuildPlan(abi);
}

const MemInfo* FirstMemory(const Program& program, MemKind kind) {
    for (const Block& block : program.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!IsMemoryOp(inst.op) || inst.imm >= program.mem.size()) {
                continue;
            }
            const MemInfo& mem = program.mem[inst.imm];
            if (mem.kind == kind) {
                return &mem;
            }
        }
    }
    return nullptr;
}

u32 CountNodes(const Program& program, Op op) {
    u32 count = 0;
    for (const Block& block : program.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (inst.op == op) {
                ++count;
            }
        }
    }
    return count;
}

const Plan::Resource* FindResource(const Plan::Plan& plan, Plan::ResourceKind kind, u32 root,
                                   u32 offset) {
    for (const Plan::Resource& resource : plan.resources) {
        if (resource.kind == kind && resource.root == root && resource.offset == offset) {
            return &resource;
        }
    }
    return nullptr;
}

GcnInst ScalarLoadDwordX4(u32 sbase, u32 dst, bool imm, u32 offset) {
    GcnInst load = Make("S_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    load.control.smrd.imm = imm ? 1 : 0;
    load.control.smrd.offset = offset;
    load.control.smrd.count = 4;
    Src(load, 0, OperandField::ScalarGPR, sbase);
    if (!imm) {
        Src(load, 1, OperandField::ScalarGPR, offset);
    }
    Dst(load, 0, OperandField::ScalarGPR, dst);
    return load;
}

GcnInst ScalarMovImm(u32 dst, u32 value) {
    GcnInst inst = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(inst, 0, OperandField::LiteralConst, value);
    Dst(inst, 0, OperandField::ScalarGPR, dst);
    return inst;
}

GcnInst ScalarMovReg(u32 dst, u32 src) {
    GcnInst inst = Make("S_MOV_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(inst, 0, OperandField::ScalarGPR, src);
    Dst(inst, 0, OperandField::ScalarGPR, dst);
    return inst;
}

GcnInst BufferLoadDwordX2(u32 vaddr, u32 vdata, u32 vsharp, u32 soffset) {
    GcnInst load = Make("BUFFER_LOAD_DWORDX2", Encoding::MUBUF, InstCategory::VectorMemory);
    load.control.mubuf.offen = 1;
    load.control.mubuf.idxen = 1;
    load.control.mubuf.glc = 1;
    load.control.mubuf.slc = 1;
    load.control.mubuf.offset = 0x10;
    load.control.mubuf.count = 2;
    Src(load, 0, OperandField::VectorGPR, vaddr);
    Src(load, 1, OperandField::VectorGPR, vdata);
    Src(load, 2, OperandField::ScalarGPR, vsharp);
    Src(load, 3, OperandField::ScalarGPR, soffset);
    Dst(load, 0, OperandField::VectorGPR, vaddr);
    return load;
}

void TestScalarAndPlan() {
    Program program;
    if (!Build({ScalarLoadDwordX4(0, 8, true, 4)}, program)) {
        return;
    }
    ExpectEq(program.memory_nodes, 1, "SMRD counts one instruction");
    ExpectEq(CountNodes(program, Op::ScalarLoad), 4, "SMRD X4 defines four typed words");
    const MemInfo* mem = FirstMemory(program, MemKind::ScalarLoad);
    Expect(mem != nullptr && mem->resource_arg == NoArg && mem->address_arg == 0,
           "S_LOAD reads a 64-bit pointer, not a V#");
    ExpectEq(mem == nullptr ? 0 : mem->offset, 16, "SMRD immediate offset is in bytes");

    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Constant), 1, "plan: one constant resource");
    const Plan::Resource* resource =
        FindResource(plan, Plan::ResourceKind::Constant, 0, 16);
    Expect(resource != nullptr, "plan: constant traced to user-data root s0");
    if (resource != nullptr) {
        ExpectEq(resource->dwords, 4, "plan: constant load keeps the dword count");
        ExpectEq(resource->uses, 1, "plan: one use");
    }
}

void TestScalarRegisterOffset() {
    // s_mov s2, 0x10; s_load_dwordx4 s[8:11], s[0:1], s2 — the offset register is constant,
    // so the table entry is traceable; an entry-SGPR offset stays dynamic.
    Program program;
    if (!Build({ScalarMovImm(2, 0x10), ScalarLoadDwordX4(0, 8, false, 2)}, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    const Plan::Resource* resource =
        FindResource(plan, Plan::ResourceKind::Constant, 0, 0x10);
    Expect(resource != nullptr, "plan: register offset with constant bits is traced");
    if (resource != nullptr) {
        ExpectEq(resource->dwords, 4, "plan: constant register offset keeps four dwords");
    }
}

void TestBufferAndPlan() {
    Program program;
    if (!Build({ScalarLoadDwordX4(0, 8, true, 4), BufferLoadDwordX2(0, 4, 2, 12)}, program)) {
        return;
    }
    const MemInfo* mem = FirstMemory(program, MemKind::BufferLoad);
    Expect(mem != nullptr, "buffer load payload");
    if (mem != nullptr) {
        ExpectEq(mem->resource_dwords, 4, "buffer V# is four dwords");
        // VADDR is the index with idxen; the vector offset is VADDR+1 (the old frontend's
        // BufferAddress, frontend/translate/vector_memory.cpp).
        ExpectEq(mem->index_arg, 0, "buffer index arg is VADDR");
        ExpectEq(mem->address_arg, 1, "buffer vector offset arg is VADDR+1 with idxen");
        Expect((mem->flags & MemOffen) != 0 && (mem->flags & MemIdxen) != 0,
               "buffer offen/idxen flags");
        Expect((mem->flags & MemGlc) != 0 && (mem->flags & MemSlc) != 0, "buffer glc/slc flags");
        ExpectEq(mem->offset, 0x10, "buffer instruction offset");
        ExpectEq(mem->words, 2, "buffer X2 result words");
    }
    // The other address forms of the old frontend's BufferAddress: only the operands the
    // encoding names are read, and the arg order is index, vector offset, soffset.
    const auto buffer_args = [](bool idxen, bool offen) {
        GcnInst load = BufferLoadDwordX2(0, 4, 2, 12);
        load.control.mubuf.idxen = idxen ? 1 : 0;
        load.control.mubuf.offen = offen ? 1 : 0;
        Program one;
        if (!Build({load}, one)) {
            return std::pair<u8, u8>{NoArg, NoArg};
        }
        const MemInfo* info = FirstMemory(one, MemKind::BufferLoad);
        Expect(info != nullptr, "buffer load payload (address form)");
        return info != nullptr ? std::pair<u8, u8>{info->index_arg, info->address_arg}
                               : std::pair<u8, u8>{NoArg, NoArg};
    };
    Expect(buffer_args(false, false) == std::pair<u8, u8>{NoArg, NoArg},
           "buffer: no idxen/offen reads neither VADDR nor VADDR+1");
    Expect(buffer_args(true, false) == std::pair<u8, u8>{0, NoArg},
           "buffer: idxen alone makes VADDR the index");
    Expect(buffer_args(false, true) == std::pair<u8, u8>{NoArg, 0},
           "buffer: offen alone makes VADDR the vector offset");
    const Plan::Plan plan = BuildPlanCompat(program);
    const Plan::Resource* resource = FindResource(plan, Plan::ResourceKind::Buffer, 0, 16);
    Expect(resource != nullptr, "plan: V# traced through the s_load chain");
    if (resource != nullptr) {
        ExpectEq(resource->dwords, 4, "plan: V# dwords");
        ExpectEq(resource->source_count, 4, "plan: four per-dword sources");
        ExpectEq(resource->sources[1].offset, 20, "plan: dword 1 is the next table dword");
        ExpectEq(resource->uses, 1, "plan: one buffer use");
    }
}

void TestBufferReuse() {
    Program program;
    if (!Build({ScalarLoadDwordX4(0, 8, true, 4), BufferLoadDwordX2(0, 4, 2, 12),
                BufferLoadDwordX2(2, 6, 2, 12)},
               program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Buffer), 1, "plan: the same V# is one resource");
    const Plan::Resource* resource = FindResource(plan, Plan::ResourceKind::Buffer, 0, 16);
    ExpectEq(resource == nullptr ? 0 : resource->uses, 2, "plan: two uses of one V#");
}

void TestImageAndSampler() {
    GcnInst sample = Make("IMAGE_SAMPLE_L_O", Encoding::MIMG, InstCategory::VectorMemory);
    sample.control.mimg.dmask = 0xF;
    sample.control.mimg.mod = (1u << u32(MimgModifier::Lod)) |
                              (1u << u32(MimgModifier::Pcf)) |
                              (1u << u32(MimgModifier::Offset));
    Src(sample, 0, OperandField::VectorGPR, 0);
    Src(sample, 2, OperandField::ScalarGPR, 8);  // T# at s32
    Src(sample, 3, OperandField::ScalarGPR, 10); // S# at s40
    Dst(sample, 0, OperandField::VectorGPR, 4);

    GcnInst store = Make("IMAGE_STORE", Encoding::MIMG, InstCategory::VectorMemory);
    store.control.mimg.dmask = 0x3;
    Src(store, 0, OperandField::VectorGPR, 0);
    Src(store, 2, OperandField::ScalarGPR, 8);
    Dst(store, 0, OperandField::VectorGPR, 4);

    Program program;
    if (!Build({sample, store}, program)) {
        return;
    }
    ExpectEq(program.memory_nodes, 2, "two image instructions");
    const MemInfo* sample_info = FirstMemory(program, MemKind::ImageSample);
    Expect(sample_info != nullptr, "sample payload");
    if (sample_info != nullptr) {
        ExpectEq(sample_info->resource_dwords, 8, "T# eight dwords without R128");
        ExpectEq(sample_info->sampler_dwords, 4, "S# four dwords");
        ExpectEq(sample_info->words, 4, "sample returns DMASK components");
        Expect((sample_info->flags & MemCompare) != 0, "sample compare flag");
    }
    const MemInfo* store_info = FirstMemory(program, MemKind::ImageStore);
    Expect(store_info != nullptr && store_info->data_words == 2, "store takes two DMASK values");

    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Image), 1, "plan: one image");
    ExpectEq(plan.Count(Plan::ResourceKind::Sampler), 1, "plan: one sampler");
    const Plan::Resource* image = FindResource(plan, Plan::ResourceKind::Image, 32, 0);
    Expect(image != nullptr, "plan: T# traced to s32");
    if (image != nullptr) {
        ExpectEq(image->uses, 2, "plan: image used by sample and store");
        Expect((image->usage & Plan::UsageSample) != 0 &&
                   (image->usage & Plan::UsageStore) != 0,
               "plan: sample and store usage");
    }
    const Plan::Resource* sampler = FindResource(plan, Plan::ResourceKind::Sampler, 40, 0);
    Expect(sampler != nullptr, "plan: S# traced to s40");
}

void TestGatherLevelZeroUsage() {
    const auto gather = [](std::string_view name, u32 mod) {
        GcnInst inst = Make(name, Encoding::MIMG, InstCategory::VectorMemory);
        inst.control.mimg.dmask = 1;
        inst.control.mimg.mod = mod;
        Src(inst, 0, OperandField::VectorGPR, 0);
        Src(inst, 2, OperandField::ScalarGPR, 8);  // T# at s32
        Src(inst, 3, OperandField::ScalarGPR, 10); // S# at s40
        Dst(inst, 0, OperandField::VectorGPR, 4);
        return inst;
    };
    const u32 level0 = 1u << u32(MimgModifier::Level0);
    Program program;
    if (!Build({gather("IMAGE_GATHER4_LZ", level0), gather("IMAGE_GATHER4", 0)}, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    const Plan::Resource* image = FindResource(plan, Plan::ResourceKind::Image, 32, 0);
    const Plan::Resource* sampler = FindResource(plan, Plan::ResourceKind::Sampler, 40, 0);
    Expect(image != nullptr && (image->usage & Plan::UsageGatherLevelZero) != 0,
           "plan: LZ gather sets the image usage flag");
    Expect(sampler != nullptr && (sampler->usage & Plan::UsageGatherLevelZero) != 0,
           "plan: LZ gather sets the sampler usage flag");

    // A plain gather and a level-zero sample must not carry the flag: only the emulated gather
    // has the level-zero footprint requirement.
    Program sample;
    if (!Build({gather("IMAGE_GATHER4", 0), gather("IMAGE_SAMPLE_LZ", level0)}, sample)) {
        return;
    }
    const Plan::Plan sample_plan = BuildPlanCompat(sample);
    const Plan::Resource* sample_image =
        FindResource(sample_plan, Plan::ResourceKind::Image, 32, 0);
    const Plan::Resource* sample_sampler =
        FindResource(sample_plan, Plan::ResourceKind::Sampler, 40, 0);
    Expect(sample_image != nullptr && (sample_image->usage & Plan::UsageGatherLevelZero) == 0,
           "plan: plain gather does not set the LZ usage flag");
    Expect(sample_sampler != nullptr &&
               (sample_sampler->usage & Plan::UsageGatherLevelZero) == 0,
           "plan: LZ sample does not set the gather usage flag");

    // One S# used by a level-zero gather and by a plain sample must become two sampler
    // resources: the gather slot needs the point-filtered clone, the other keeps the caller's
    // filters, and one VkSampler cannot serve both.
    Program mixed;
    if (!Build({gather("IMAGE_GATHER4_LZ", level0), gather("IMAGE_SAMPLE", 0)}, mixed)) {
        return;
    }
    const Plan::Plan mixed_plan = BuildPlanCompat(mixed);
    ExpectEq(mixed_plan.Count(Plan::ResourceKind::Sampler), 2,
             "plan: LZ gather and plain sample split the sampler slots");
    u32 lz_slots = 0;
    u32 plain_slots = 0;
    for (const Plan::Resource& resource : mixed_plan.resources) {
        if (resource.kind != Plan::ResourceKind::Sampler) {
            continue;
        }
        if ((resource.usage & Plan::UsageGatherLevelZero) != 0) {
            ++lz_slots;
        } else {
            ++plain_slots;
        }
    }
    ExpectEq(lz_slots, 1, "plan: one sampler slot carries the LZ flag");
    ExpectEq(plain_slots, 1, "plan: the plain sample keeps its own sampler slot");
    // The counts above would also hold if the two instructions swapped slots, so check the
    // per-node mapping the binder actually consumes.
    std::vector<u32> slots;
    for (const Ir::Block& block : mixed.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!IsMemoryOp(inst.op) || inst.imm >= mixed.mem.size()) {
                continue;
            }
            const MemInfo& mem = mixed.mem[inst.imm];
            if (mem.word != 0) {
                // A multi-word result (the emulated LZ gather returns four texels) has one
                // node per result word; the instruction is counted once, on word 0.
                continue;
            }
            if (mem.kind != MemKind::ImageGather && mem.kind != MemKind::ImageSample) {
                continue;
            }
            slots.push_back(mixed_plan.node_sampler_slots[inst.imm]);
        }
    }
    ExpectEq(slots.size(), 2, "plan: two sampled uses in the mixed program");
    if (slots.size() == 2) {
        Expect(slots[0] != Plan::NoSlot && slots[1] != Plan::NoSlot,
               "plan: both mixed uses have a sampler slot");
        Expect(slots[0] != slots[1],
               "plan: LZ gather and plain sample map to different sampler slots");
    }
}

void TestGatherLevelZeroSampler() {
    // The four-sample lowering needs point taps and normalized coordinates; clamp modes, the
    // border colour and the compare function must survive the clone.
    Gcn::Sampler sharp{};
    sharp.clamp_x = Gcn::ClampMode::ClampBorder;
    sharp.clamp_y = Gcn::ClampMode::Wrap;
    sharp.clamp_z = Gcn::ClampMode::Mirror;
    sharp.depth_compare_func = Gcn::DepthCompare::LessEqual;
    sharp.force_unnormalized = 1;
    sharp.max_aniso = Gcn::AnisoRatio::Sixteen;
    sharp.min_lod = 3;
    sharp.lod_bias = 7;
    sharp.lod_bias_sec = 3;
    sharp.xy_mag_filter = Gcn::Filter::Bilinear;
    sharp.xy_min_filter = Gcn::Filter::AnisoLinear;
    const Gcn::Sampler fixed = Plan::GatherLevelZeroSampler(sharp);
    ExpectEq(u64(fixed.force_unnormalized), 0, "gather LZ sampler: force_unnormalized cleared");
    ExpectEq(u64(fixed.min_lod), 0, "gather LZ sampler: minLod zero");
    ExpectEq(u64(fixed.lod_bias), 0, "gather LZ sampler: lod bias cleared");
    ExpectEq(u64(fixed.lod_bias_sec), 0, "gather LZ sampler: second lod bias cleared");
    Expect(fixed.max_aniso == Gcn::AnisoRatio::One, "gather LZ sampler: anisotropy off");
    Expect(fixed.xy_mag_filter == Gcn::Filter::Point &&
               fixed.xy_min_filter == Gcn::Filter::Point,
           "gather LZ sampler: point xy filters");
    Expect(fixed.clamp_x == Gcn::ClampMode::ClampBorder &&
               fixed.clamp_y == Gcn::ClampMode::Wrap &&
               fixed.clamp_z == Gcn::ClampMode::Mirror,
           "gather LZ sampler: clamp modes preserved");
    Expect(fixed.depth_compare_func == Gcn::DepthCompare::LessEqual,
           "gather LZ sampler: compare function preserved");
}

void TestPrepareSampler() {
    Gcn::Sampler sharp{};
    sharp.clamp_x = Gcn::ClampMode::ClampBorder;
    sharp.clamp_y = Gcn::ClampMode::Mirror;
    sharp.min_lod = 3;
    sharp.lod_bias = 7;
    sharp.max_aniso = Gcn::AnisoRatio::Sixteen;

    // A plain sample gets the recognized edits and the upscaler's scene bias.
    const auto plain = Vulkan::V2BindImage::PrepareSampler(
        0, GcnV2::Plan::SamplerEditClampWrap, sharp, false, 1.5f);
    Expect(plain.sharp.clamp_x == Gcn::ClampMode::Wrap &&
               plain.sharp.clamp_y == Gcn::ClampMode::Wrap,
           "prepare sampler: clamp-wrap edit applied");
    ExpectEq(u64(plain.sharp.min_lod), 3, "prepare sampler: edits leave minLod alone");
    Expect(plain.extra_lod_bias == 1.5f, "prepare sampler: plain sample keeps the scene bias");

    // Depth-compare samplers must not move: the old path's BindSamplers adds the bias to
    // non-compare samplers only.
    const auto depth = Vulkan::V2BindImage::PrepareSampler(
        0, 0, sharp, true, 1.5f);
    Expect(depth.extra_lod_bias == 0.0f, "prepare sampler: no bias on compare");

    // The gather-LZ clone is point-filtered at minLod 0 with its own biases cleared, and the
    // scene bias stays off it so the explicit Lod 0 samples are exact.
    const auto gather = Vulkan::V2BindImage::PrepareSampler(
        u32(GcnV2::Plan::UsageGatherLevelZero) | u32(GcnV2::Plan::UsageCompare),
        GcnV2::Plan::SamplerEditClampWrap, sharp, true, 1.5f);
    Expect(gather.sharp.xy_mag_filter == Gcn::Filter::Point &&
               gather.sharp.xy_min_filter == Gcn::Filter::Point,
           "prepare sampler: gather clone is point filtered");
    ExpectEq(u64(gather.sharp.max_aniso), u64(Gcn::AnisoRatio::One),
             "prepare sampler: gather clone anisotropy off");
    ExpectEq(u64(gather.sharp.min_lod), 0, "prepare sampler: gather clone minLod 0");
    ExpectEq(u64(gather.sharp.lod_bias), 0, "prepare sampler: gather clone bias 0");
    Expect(gather.extra_lod_bias == 0.0f,
           "prepare sampler: no scene bias on the gather clone");
    Expect(gather.sharp.clamp_x == Gcn::ClampMode::Wrap,
           "prepare sampler: the edit still runs before the clone");
}

void TestResolveImageSlot() {
    constexpr u32 LayoutShaderRead = 5;
    constexpr u32 LayoutGeneral = 1;
    constexpr u32 LayoutStorage = 2;

    // Scaled upscaler / UI composition (Bloodborne's post-tonemap HUD display pass): the guest T#
    // still names the pre-UI scene target, while the HUD was drawn into the upscaler's output-size
    // ui_image. After transiting the guest image, RedirectSampled swaps in ui_image's view and
    // marks the slot overridden so V2SetSkip will not skip the per-frame UI barrier on replay.
    {
        bool transited = false;
        bool inf_called = false;
        bool upscaler_called = false;
        const auto choice = Vulkan::V2BindImage::ResolveImageSlot<u64, u32>(
            /*storage=*/false, /*prompts_active=*/false, 0, 0, LayoutShaderRead,
            [] { return 0ull; }, [] { return 0ull; },
            [&] {
                transited = true;
                return std::pair<u64, u32>{0x100ull, LayoutShaderRead};
            },
            [&](u64&, u32&) {
                inf_called = true;
                return false;
            },
            [&](u64& view, u32& layout) {
                upscaler_called = true;
                ExpectEq(view, 0x100ull, "resolve image: upscaler sees the guest view");
                ExpectEq(layout, LayoutShaderRead, "resolve image: upscaler sees guest layout");
                view = 0x200ull;
                layout = LayoutGeneral;
                return true;
            });
        Expect(transited && inf_called && upscaler_called,
               "resolve image: guest transit and redirect chain ran");
        ExpectEq(choice.view, 0x200ull, "resolve image: bound view is the upscaler UI image");
        ExpectEq(choice.layout, LayoutGeneral, "resolve image: bound layout is UI General");
        Expect(choice.overridden, "resolve image: redirected UI slot is marked overridden");
        Expect(!Vulkan::V2BindImage::StageImageReusable(true, choice.overridden, false, 0, 0,
                                                        false, false),
               "resolve image: overridden slot is never reusable");
    }

    // inFAMOUS' TAA/FSR redirect wins over the generic upscaler without calling it.
    {
        bool upscaler_called = false;
        const auto choice = Vulkan::V2BindImage::ResolveImageSlot<u64, u32>(
            false, false, 0, 0, LayoutShaderRead, [] { return u64{0}; }, [] { return u64{0}; },
            [&] { return std::pair<u64, u32>{0x100, LayoutShaderRead}; },
            [&](u64& view, u32& layout) {
                view = 0x300;
                layout = LayoutShaderRead;
                return true;
            },
            [&](u64&, u32&) {
                upscaler_called = true;
                return true;
            });
        Expect(!upscaler_called, "resolve image: inf redirect short-circuits generic upscaler");
        ExpectEq(choice.view, 0x300, "resolve image: inf redirect view bound");
        Expect(choice.overridden, "resolve image: inf redirect marks overridden");
    }

    // Button prompt atlas/icon replaces the guest texture before TransitSampled and skips
    // upscaler redirects; an empty atlas falls back to icon, and storage images ignore both.
    {
        bool transited = false;
        bool redirected = false;
        const auto atlas = Vulkan::V2BindImage::ResolveImageSlot<u64, u32>(
            false, true, /*prompt_atlas=*/2, /*prompt_icon=*/3, LayoutShaderRead,
            [] { return u64{0x400}; }, [] { return u64{0x401}; },
            [&] {
                transited = true;
                return std::pair<u64, u32>{0x100, LayoutShaderRead};
            },
            [&](u64&, u32&) {
                redirected = true;
                return true;
            },
            [&](u64&, u32&) {
                redirected = true;
                return true;
            });
        Expect(!transited && !redirected, "resolve image: prompt atlas skips guest transit");
        ExpectEq(atlas.view, 0x400, "resolve image: prompt atlas takes precedence");
        Expect(atlas.overridden, "resolve image: prompt atlas marks overridden");

        const auto icon = Vulkan::V2BindImage::ResolveImageSlot<u64, u32>(
            false, true, /*prompt_atlas=*/2, /*prompt_icon=*/3, LayoutShaderRead,
            [] { return u64{0}; }, [] { return u64{0x401}; },
            [&] { return std::pair<u64, u32>{0x100, LayoutShaderRead}; },
            [](u64&, u32&) { return false; }, [](u64&, u32&) { return false; });
        ExpectEq(icon.view, 0x401, "resolve image: empty atlas falls back to prompt icon");

        const auto storage = Vulkan::V2BindImage::ResolveImageSlot<u64, u32>(
            /*storage=*/true, true, 2, 3, LayoutShaderRead,
            [] { return u64{0x400}; }, [] { return u64{0x401}; },
            [&] { return std::pair<u64, u32>{0x100, LayoutStorage}; },
            [&](u64&, u32&) {
                redirected = true;
                return true;
            },
            [&](u64&, u32&) {
                redirected = true;
                return true;
            });
        Expect(!redirected && !storage.overridden,
               "resolve image: storage slot ignores prompt and upscaler redirects");
        ExpectEq(storage.view, 0x100ull, "resolve image: storage slot keeps guest view");
        ExpectEq(storage.layout, LayoutStorage, "resolve image: storage slot keeps guest layout");
    }

    // A stage memoized before the UI/display redirect turned on must bail out of V2SetSkip as
    // soon as RedirectsSampled or prompts become active on a later draw.
    Expect(Vulkan::V2BindImage::StageImageReusable(true, false, false, 0, 0, false, false),
           "stage image reusable: plain up-to-date guest texture reuses");
    Expect(!Vulkan::V2BindImage::StageImageReusable(true, false, false, 0, 0, true, false),
           "stage image reusable: upscaler UI redirect invalidates reuse");
    Expect(!Vulkan::V2BindImage::StageImageReusable(true, false, false, 0, 0, false, true),
           "stage image reusable: inf TAA redirect invalidates reuse");
    Expect(!Vulkan::V2BindImage::StageImageReusable(true, false, true, 0, 1, false, false),
           "stage image reusable: active prompt icon invalidates reuse");
    Expect(Vulkan::V2BindImage::StageImageReusable(true, false, false, 1, 1, false, false),
           "stage image reusable: inactive prompts leave guest atlas/icon reusable");
}

void TestShared() {
    GcnInst write = Make("DS_WRITE2_B32", Encoding::DS, InstCategory::DataShare);
    write.control.ds.offset0 = 4;
    write.control.ds.offset1 = 8;
    write.control.ds.dual = 1;
    write.control.ds.size = 4;
    Src(write, 0, OperandField::VectorGPR, 0);
    Src(write, 1, OperandField::VectorGPR, 1);
    Src(write, 2, OperandField::VectorGPR, 2);
    Dst(write, 0, OperandField::VectorGPR, 0);

    GcnInst atomic = Make("DS_ADD_RTN_U32", Encoding::DS, InstCategory::DataShare);
    atomic.control.ds.size = 4;
    Src(atomic, 0, OperandField::VectorGPR, 0);
    Src(atomic, 1, OperandField::VectorGPR, 1);
    Dst(atomic, 0, OperandField::VectorGPR, 4);

    Program program;
    if (!Build({write, atomic}, program)) {
        return;
    }
    const MemInfo* write_info = FirstMemory(program, MemKind::SharedStore);
    Expect(write_info != nullptr && write_info->data_words == 2, "DS_WRITE2 has two data words");
    if (write_info != nullptr) {
        ExpectEq(write_info->ds_offset0, 4, "DS offset0");
        ExpectEq(write_info->ds_offset1, 8, "DS offset1");
        Expect((write_info->flags & MemDual) != 0, "DS dual flag");
    }
    const MemInfo* atomic_info = FirstMemory(program, MemKind::SharedAtomic);
    Expect(atomic_info != nullptr && atomic_info->words == 1, "DS_ADD_RTN returns one word");
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Shared), 1, "plan: one shared slot");
    const Plan::Resource* shared =
        FindResource(plan, Plan::ResourceKind::Shared, 0, 0);
    ExpectEq(shared == nullptr ? 0 : shared->uses, 2, "plan: shared uses");
}

void TestExportAndInterp() {
    GcnInst exp = Make("EXP", Encoding::EXP, InstCategory::Export);
    exp.control.exp.target = 12; // position 0
    exp.control.exp.en = 0x3;
    exp.control.exp.compr = 1;
    exp.control.exp.done = 1;
    exp.control.exp.vm = 1;
    for (u32 i = 0; i < 4; ++i) {
        Src(exp, i, OperandField::VectorGPR, i);
    }

    GcnInst interp = Make("V_INTERP_P2_F32", Encoding::VINTRP, InstCategory::VectorInterpolation);
    interp.control.vintrp.attr = 3;
    interp.control.vintrp.chan = 2;
    Src(interp, 0, OperandField::VectorGPR, 2);
    Dst(interp, 0, OperandField::VectorGPR, 4);

    Program program;
    if (!Build({exp, interp}, program)) {
        return;
    }
    const MemInfo* exp_info = FirstMemory(program, MemKind::Export);
    Expect(exp_info != nullptr, "typed export");
    if (exp_info != nullptr) {
        ExpectEq(exp_info->exp_target, 12, "export target");
        ExpectEq(exp_info->exp_en, 3, "export enable mask");
        Expect((exp_info->flags & MemCompr) != 0 && (exp_info->flags & MemDone) != 0 &&
                   (exp_info->flags & MemVm) != 0,
               "export flags");
        ExpectEq(exp_info->data_words, 1, "compressed EXP reads one VGPR for en=0x3");
    }
    {
        GcnInst uncompressed = Make("EXP", Encoding::EXP, InstCategory::Export);
        uncompressed.control.exp.target = 0;
        uncompressed.control.exp.en = 0x5;
        for (u32 i = 0; i < 4; ++i) {
            Src(uncompressed, i, OperandField::VectorGPR, i);
        }
        Program second;
        if (Build({uncompressed}, second)) {
            const MemInfo* info = FirstMemory(second, MemKind::Export);
            ExpectEq(info == nullptr ? 0 : info->data_words, 2,
                     "uncompressed EXP reads only the enabled VGPRs");
        }
    }
    const MemInfo* interp_info = FirstMemory(program, MemKind::Interp);
    Expect(interp_info != nullptr, "typed interpolation");
    if (interp_info != nullptr) {
        ExpectEq(interp_info->attr, 3, "interp attribute");
        ExpectEq(interp_info->chan, 2, "interp channel");
        ExpectEq(interp_info->interp_mode, 1, "interp P2 mode");
    }
    {
        // V_INTERP_MOV_F32 carries the vertex selector in its source: mode 2, and interp_source
        // is the selector the emitter reads ((selector + 1) % 3 is the per-vertex index).
        GcnInst mov = Make("V_INTERP_MOV_F32", Encoding::VINTRP,
                           InstCategory::VectorInterpolation);
        mov.control.vintrp.attr = 5;
        mov.control.vintrp.chan = 1;
        Src(mov, 0, OperandField::VectorGPR, 2);
        Dst(mov, 0, OperandField::VectorGPR, 6);
        Program mov_program;
        if (Build({mov}, mov_program)) {
            const MemInfo* mov_info = FirstMemory(mov_program, MemKind::Interp);
            Expect(mov_info != nullptr, "typed MOV interpolation");
            if (mov_info != nullptr) {
                ExpectEq(mov_info->interp_mode, 2, "interp MOV mode");
                ExpectEq(mov_info->interp_source, 2, "interp MOV selector");
                ExpectEq(mov_info->attr, 5, "interp MOV attribute");
                ExpectEq(mov_info->chan, 1, "interp MOV channel");
            }
        }
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.export_nodes, 1, "plan: one export");
    ExpectEq(plan.interp_nodes, 1, "plan: one interpolation");
    ExpectEq(plan.resources.size(), 0, "plan: export/interp are not resources");
}

void TestDynamic() {
    {
        // A V# read through v_readfirstlane from VGPRs is bindless: dynamic, not user data.
        std::vector<GcnInst> insts;
        for (u32 i = 0; i < 4; ++i) {
            GcnInst lane = Make("V_READFIRSTLANE_B32", Encoding::VOP1, InstCategory::VectorALU);
            Src(lane, 0, OperandField::VectorGPR, i);
            Dst(lane, 0, OperandField::ScalarGPR, 8 + i);
            insts.push_back(lane);
        }
        insts.push_back(BufferLoadDwordX2(0, 4, 2, 12));
        Program program;
        if (Build(insts, program)) {
            const Plan::Plan plan = BuildPlanCompat(program);
            ExpectEq(plan.Count(Plan::ResourceKind::Buffer), 0, "bindless V# is not traced");
            bool saw = false;
            for (const Plan::DynamicUse& use : plan.dynamic) {
                if (use.kind == Plan::ResourceKind::Buffer &&
                    use.reason == Plan::DynamicReason::Vgpr) {
                    saw = true;
                }
            }
            Expect(saw, "bindless V# counted as dynamic/vgpr");
        }
    }
    {
        // A register-relative SMRD offset cannot be resolved statically.
        GcnInst load = Make("S_LOAD_DWORDX2", Encoding::SMRD, InstCategory::ScalarMemory);
        load.control.smrd.imm = 0;
        load.control.smrd.offset = 2;
        load.control.smrd.count = 2;
        Src(load, 0, OperandField::ScalarGPR, 0);
        Src(load, 1, OperandField::ScalarGPR, 2);
        Dst(load, 0, OperandField::ScalarGPR, 8);
        Program program;
        if (Build({load}, program)) {
            const Plan::Plan plan = BuildPlanCompat(program);
            ExpectEq(plan.Count(Plan::ResourceKind::Constant), 0, "dynamic offset is not traced");
            bool saw = false;
            for (const Plan::DynamicUse& use : plan.dynamic) {
                if (use.kind == Plan::ResourceKind::Constant &&
                    use.reason == Plan::DynamicReason::Offset) {
                    saw = true;
                }
            }
            Expect(saw, "register-relative offset counted as dynamic/offset");
        }
    }
}

void TestClock() {
    GcnInst time = Make("S_MEMTIME", Encoding::SMRD, InstCategory::ScalarMemory);
    Dst(time, 0, OperandField::ScalarGPR, 0);
    Program program;
    if (!Build({time}, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.clock_nodes, 1, "plan: S_MEMTIME is a clock node");
    ExpectEq(plan.Count(Plan::ResourceKind::Image), 0, "plan: clock is not an image");
    ExpectEq(plan.dynamic_uses, 0, "plan: clock produces no dynamic use");
}

void TestImmediateDescriptors() {
    std::vector<GcnInst> insts;
    for (u32 i = 0; i < 4; ++i) {
        insts.push_back(ScalarMovImm(8 + i, 0x100 + i));
        insts.push_back(ScalarMovImm(12 + i, 0x200 + i));
    }
    insts.push_back(BufferLoadDwordX2(0, 4, 2, 16));  // V# at s8
    insts.push_back(BufferLoadDwordX2(2, 6, 3, 17));  // V# at s12
    Program program;
    if (!Build(insts, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Buffer), 2,
             "plan: two constant V#s stay two resources");
    bool saw_first = false;
    bool saw_second = false;
    for (const Plan::Resource& resource : plan.resources) {
        if (resource.kind != Plan::ResourceKind::Buffer) {
            continue;
        }
        Expect(resource.ref == Plan::RefKind::Immediate,
               "plan: constant V# is an immediate resource");
        saw_first = saw_first || resource.sources[0].value == 0x100;
        saw_second = saw_second || resource.sources[0].value == 0x200;
    }
    Expect(saw_first && saw_second, "plan: immediate sources keep their bits");
}

void TestMixedPhi() {
    std::vector<GcnInst> insts;
    GcnInst cond = Make("S_CBRANCH_SCC1", Encoding::SOPP, InstCategory::FlowControl);
    cond.control.sopp.simm = 2; // pc 0 -> 12
    insts.push_back(cond);
    insts.push_back(ScalarMovReg(8, 0)); // left: s8 = s0
    GcnInst jump = Make("S_BRANCH", Encoding::SOPP, InstCategory::FlowControl);
    jump.control.sopp.simm = 1; // pc 8 -> 16
    insts.push_back(jump);
    insts.push_back(ScalarMovReg(8, 4)); // right: s8 = s4
    insts.push_back(BufferLoadDwordX2(0, 4, 2, 12)); // V# at s8
    Program program;
    if (!Build(insts, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Buffer), 0,
             "plan: a phi over different roots is not traced");
    bool saw = false;
    for (const Plan::DynamicUse& use : plan.dynamic) {
        if (use.kind == Plan::ResourceKind::Buffer && use.reason == Plan::DynamicReason::Phi) {
            saw = true;
        }
    }
    Expect(saw, "plan: mixed-root phi counted as dynamic/phi");
}

void TestMixedSelect() {
    GcnInst select = Make("S_CSELECT_B32", Encoding::SOP1, InstCategory::ScalarALU);
    Src(select, 0, OperandField::ScalarGPR, 0);
    Src(select, 1, OperandField::ScalarGPR, 4);
    Dst(select, 0, OperandField::ScalarGPR, 8);
    Program program;
    if (!Build({select, BufferLoadDwordX2(0, 4, 2, 12)}, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Buffer), 0,
             "plan: a select over different roots is not traced");
    bool saw = false;
    for (const Plan::DynamicUse& use : plan.dynamic) {
        if (use.kind == Plan::ResourceKind::Buffer && use.reason == Plan::DynamicReason::Phi) {
            saw = true;
        }
    }
    Expect(saw, "plan: mixed-root select counted as dynamic/phi");
}

void TestSamplerDedup() {
    GcnInst sample_a = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
    sample_a.control.mimg.dmask = 0xF;
    Src(sample_a, 0, OperandField::VectorGPR, 0);
    Src(sample_a, 2, OperandField::ScalarGPR, 8);  // T# at s32
    Src(sample_a, 3, OperandField::ScalarGPR, 10); // S# at s40
    Dst(sample_a, 0, OperandField::VectorGPR, 4);

    GcnInst sample_b = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
    sample_b.control.mimg.dmask = 0xF;
    sample_b.control.mimg.r128 = 1;
    sample_b.control.mimg.da = 1;
    Src(sample_b, 0, OperandField::VectorGPR, 8);
    Src(sample_b, 2, OperandField::ScalarGPR, 12); // T# at s48
    Src(sample_b, 3, OperandField::ScalarGPR, 10); // the same S# at s40
    Dst(sample_b, 0, OperandField::VectorGPR, 16);

    Program program;
    if (!Build({sample_a, sample_b}, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Image), 2, "plan: R128 T# is a separate image");
    ExpectEq(plan.Count(Plan::ResourceKind::Sampler), 1,
             "plan: R128/Array do not split the sampler");
}

void TestCompareSamplerDedup() {
    // One S# sampled with a PCF compare and as a plain sample: the binder needs a
    // depth-compare VkSampler for the first and a plain one for the second (the old path's
    // SamplerResource keys on is_depth), so the two uses must not merge into one slot.
    GcnInst plain = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
    plain.control.mimg.dmask = 0xF;
    Src(plain, 0, OperandField::VectorGPR, 0);
    Src(plain, 2, OperandField::ScalarGPR, 8);  // T# at s32
    Src(plain, 3, OperandField::ScalarGPR, 10); // S# at s40
    Dst(plain, 0, OperandField::VectorGPR, 4);

    GcnInst compare = Make("IMAGE_SAMPLE", Encoding::MIMG, InstCategory::VectorMemory);
    compare.control.mimg.dmask = 0xF;
    compare.control.mimg.mod = 1u << u32(MimgModifier::Pcf);
    Src(compare, 0, OperandField::VectorGPR, 8);
    Src(compare, 2, OperandField::ScalarGPR, 12); // a different T#
    Src(compare, 3, OperandField::ScalarGPR, 10); // the same S# at s40
    Dst(compare, 0, OperandField::VectorGPR, 16);

    Program program;
    if (!Build({plain, compare}, program)) {
        Expect(false, "compare dedup: program did not build");
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Sampler), 2,
             "plan: compare and plain samples of one S# split the sampler slots");
    u32 compare_slots = 0;
    u32 plain_slots = 0;
    for (const Plan::Resource& resource : plan.resources) {
        if (resource.kind != Plan::ResourceKind::Sampler) {
            continue;
        }
        if ((resource.usage & Plan::UsageCompare) != 0) {
            ++compare_slots;
        } else {
            ++plain_slots;
        }
    }
    ExpectEq(compare_slots, 1, "plan: one sampler slot carries the compare flag");
    ExpectEq(plain_slots, 1, "plan: the plain sample keeps its own sampler slot");
}

void TestSBufferChain() {
    GcnInst buffer = Make("S_BUFFER_LOAD_DWORDX4", Encoding::SMRD, InstCategory::ScalarMemory);
    buffer.control.smrd.imm = 1;
    buffer.control.smrd.count = 4;
    Src(buffer, 0, OperandField::ScalarGPR, 4); // V# at s8
    Dst(buffer, 0, OperandField::ScalarGPR, 12);
    Program program;
    if (!Build({buffer, BufferLoadDwordX2(0, 4, 3, 16)}, program)) { // V# at s12
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    bool saw_chain = false;
    for (const Plan::DynamicUse& use : plan.dynamic) {
        if (use.kind == Plan::ResourceKind::Buffer &&
            use.reason == Plan::DynamicReason::Chain) {
            saw_chain = true;
        }
    }
    Expect(saw_chain, "plan: a descriptor loaded through S_BUFFER is dynamic/chain");
    Expect(FindResource(plan, Plan::ResourceKind::Buffer, 12, 0) == nullptr,
           "plan: S_BUFFER data is not reported as user data at the result register");
}

void TestSamePhi() {
    std::vector<GcnInst> insts;
    GcnInst cond = Make("S_CBRANCH_SCC1", Encoding::SOPP, InstCategory::FlowControl);
    cond.control.sopp.simm = 2;
    insts.push_back(cond);
    insts.push_back(ScalarMovReg(8, 0)); // both paths produce the same dword
    GcnInst jump = Make("S_BRANCH", Encoding::SOPP, InstCategory::FlowControl);
    jump.control.sopp.simm = 1;
    insts.push_back(jump);
    insts.push_back(ScalarMovReg(8, 0));
    insts.push_back(BufferLoadDwordX2(0, 4, 2, 12));
    Program program;
    if (!Build(insts, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Buffer), 1,
             "plan: a phi over equal sources is still traced");
    ExpectEq(plan.dynamic_uses, 0, "plan: equal-source phi is not dynamic");
}

void TestSwizzle() {
    // The permuted value is VADDR (src[0]); DATA0 (src[1]) is unused. Define both registers so a
    // lowering that reads the wrong field cannot pass by sharing the undefined-register value.
    GcnInst mov_vaddr = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_vaddr, 0, OperandField::LiteralConst, 0x11111111);
    Dst(mov_vaddr, 0, OperandField::VectorGPR, 4);
    GcnInst mov_data = Make("V_MOV_B32", Encoding::VOP1, InstCategory::VectorALU);
    Src(mov_data, 0, OperandField::LiteralConst, 0x22222222);
    Dst(mov_data, 0, OperandField::VectorGPR, 5);
    GcnInst swizzle = Make("DS_SWIZZLE_B32", Encoding::DS, InstCategory::DataShare);
    swizzle.control.ds.size = 4;
    Src(swizzle, 0, OperandField::VectorGPR, 4);
    Src(swizzle, 1, OperandField::VectorGPR, 5);
    Dst(swizzle, 0, OperandField::VectorGPR, 0);
    Program program;
    if (!Build({mov_vaddr, mov_data, swizzle}, program)) {
        return;
    }
    bool saw_swizzle = false;
    for (const Block& block : program.blocks) {
        for (const Ir::Inst& inst : block.insts) {
            if (!IsMemoryOp(inst.op) || inst.imm >= program.mem.size() ||
                program.mem[inst.imm].kind != MemKind::Swizzle) {
                continue;
            }
            saw_swizzle = true;
            const auto args = program.Args(inst);
            Expect(!args.empty(), "swizzle: the permuted value is an argument");
            if (!args.empty()) {
                ExpectEq(program.Value(args[0]).var, GcnReg::Vgpr(4),
                         "swizzle: the permuted value comes from VADDR (src[0])");
            }
        }
    }
    Expect(saw_swizzle, "swizzle: a swizzle node exists");
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.swizzle_nodes, 1, "plan: swizzle is counted separately");
    ExpectEq(plan.Count(Plan::ResourceKind::Shared), 0, "plan: swizzle is not a shared resource");
    ExpectEq(plan.dynamic_uses, 0, "plan: swizzle produces no dynamic image");
}

void TestImmediateSLoad() {
    GcnInst lo = ScalarMovImm(0, 0x1000);
    GcnInst hi = ScalarMovImm(1, 0);
    const auto load = [](u32 offset, u32 dst) {
        GcnInst inst = Make("S_LOAD_DWORD", Encoding::SMRD, InstCategory::ScalarMemory);
        inst.control.smrd.imm = 1;
        inst.control.smrd.offset = offset;
        inst.control.smrd.count = 1;
        Src(inst, 0, OperandField::ScalarGPR, 0);
        Dst(inst, 0, OperandField::ScalarGPR, dst);
        return inst;
    };
    Program program;
    if (!Build({lo, hi, load(0, 8), load(1, 9)}, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Constant), 2,
             "plan: immediate loads with different offsets stay two resources");
    ExpectEq(plan.immediate, 2, "plan: both immediate loads are counted as immediate");

    // The address is 64-bit: two pointers that differ only in the high dword must stay apart.
    Program wide2;
    const auto load_pair = [](u32 pair, u32 dst) {
        GcnInst inst = Make("S_LOAD_DWORD", Encoding::SMRD, InstCategory::ScalarMemory);
        inst.control.smrd.imm = 1;
        inst.control.smrd.offset = 0;
        inst.control.smrd.count = 1;
        Src(inst, 0, OperandField::ScalarGPR, pair);
        Dst(inst, 0, OperandField::ScalarGPR, dst);
        return inst;
    };
    if (Build({ScalarMovImm(0, 0x1000), ScalarMovImm(1, 1), ScalarMovImm(2, 0x1000),
               ScalarMovImm(3, 2), load_pair(0, 8), load_pair(1, 9)},
              wide2)) {
        const Plan::Plan wide_plan = BuildPlanCompat(wide2);
        ExpectEq(wide_plan.Count(Plan::ResourceKind::Constant), 2,
                 "plan: 64-bit immediate pointers differing in the high dword stay apart");
    }
}

void TestPatchedDescriptors() {
    // Two V#s whose only difference is an and-mask on dword 0 with the same operation count.
    // The patch hash must keep them apart (a bare `modified` counter would merge them).
    GcnInst copy_a = ScalarMovReg(12, 8);
    GcnInst copy_b = ScalarMovReg(13, 9);
    GcnInst copy_c = ScalarMovReg(14, 10);
    GcnInst copy_d = ScalarMovReg(15, 11);
    GcnInst copy_e = ScalarMovReg(16, 8);
    GcnInst copy_f = ScalarMovReg(17, 9);
    GcnInst copy_g = ScalarMovReg(18, 10);
    GcnInst copy_h = ScalarMovReg(19, 11);
    const auto mask = [](u32 dst, u32 value) {
        GcnInst inst = Make("S_AND_B32", Encoding::SOP2, InstCategory::ScalarALU);
        Src(inst, 0, OperandField::ScalarGPR, dst);
        Src(inst, 1, OperandField::LiteralConst, value);
        Dst(inst, 0, OperandField::ScalarGPR, dst);
        return inst;
    };
    Program program;
    if (!Build({copy_a, copy_b, copy_c, copy_d, copy_e, copy_f, copy_g, copy_h,
                mask(12, 0xff), mask(16, 0xff00), BufferLoadDwordX2(0, 4, 3, 20),
                BufferLoadDwordX2(2, 6, 4, 21)},
               program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Buffer), 2,
             "plan: different and-masks are different descriptors");
}

void TestZeroDmaskImage() {
    GcnInst load = Make("IMAGE_LOAD", Encoding::MIMG, InstCategory::VectorMemory);
    load.control.mimg.dmask = 0;
    Src(load, 0, OperandField::VectorGPR, 0);
    Src(load, 2, OperandField::ScalarGPR, 8);
    Program program;
    if (!Build({load}, program)) {
        return;
    }
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.memory_instructions, 1, "plan: zero-dmask image still has a typed node");
    ExpectEq(plan.Count(Plan::ResourceKind::Image), 1, "plan: zero-dmask image uses its T#");
}

void TestUnsupportedShared() {
    GcnInst gws = Make("DS_GWS_INIT", Encoding::DS, InstCategory::DataShare);
    GcnInst src2 = Make("DS_ADD_SRC2_U32", Encoding::DS, InstCategory::DataShare);
    src2.control.ds.relative = 1;
    Src(src2, 0, OperandField::VectorGPR, 0);
    Src(src2, 1, OperandField::VectorGPR, 1);
    Src(src2, 2, OperandField::ScalarGPR, 2);
    Program program;
    if (!Build({gws, src2}, program)) {
        return;
    }
    ExpectEq(program.memory_unsupported, 2, "GWS and SRC2 are explicit unsupported memory");
    const Plan::Plan plan = BuildPlanCompat(program);
    ExpectEq(plan.Count(Plan::ResourceKind::Shared), 0, "unsupported DS is not a shared resource");
}

} // namespace

int main() {
    TestScalarAndPlan();
    TestScalarRegisterOffset();
    TestBufferAndPlan();
    TestBufferReuse();
    TestImageAndSampler();
    TestGatherLevelZeroUsage();
    TestGatherLevelZeroSampler();
    TestPrepareSampler();
    TestResolveImageSlot();
    TestShared();
    TestExportAndInterp();
    TestDynamic();
    TestClock();
    TestImmediateDescriptors();
    TestMixedPhi();
    TestMixedSelect();
    TestSamplerDedup();
    TestCompareSamplerDedup();
    TestSBufferChain();
    TestSamePhi();
    TestSwizzle();
    TestImmediateSLoad();
    TestPatchedDescriptors();
    TestZeroDmaskImage();
    TestUnsupportedShared();
    if (failures == 0) {
        std::printf("PASS: typed memory nodes and resource plan\n");
        return 0;
    }
    std::printf("FAIL: %d checks\n", failures);
    return 1;
}
