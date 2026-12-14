// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <cstring>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <spirv/unified1/spirv.hpp11>

#include "platform/ps4_core_api.h"
#include "gcn/formats.h"
#include "shader/abi_v2/bindings.h"
#include "shader/abi_v2/bindless.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ps4_core_proxy.h"
#include "shader/v2/spirv/spirv.h"

namespace GcnV2::Spirv {

using Basic = Ps4Abi::Basic;

namespace Sirit {
using Id = ::GcnV2::Ps4Abi::SpvId;
using Module = ::GcnV2::Ps4Abi::SpvModuleProxy;
} // namespace Sirit

namespace Core {
using NumberConversion = ::GcnV2::Ps4Abi::CoreNumberConversion;
} // namespace Core

namespace Ir {
using namespace ::GcnV2::Ps4Abi;
using ::GcnV2::Ir::GcnReg;
using Program = ::GcnV2::Ps4Abi::IrProgram;
using Inst = ::GcnV2::Ps4Abi::InstInfo;
using Phi = ::GcnV2::Ps4Abi::PhiInfo;
using Block = ::GcnV2::Ps4Abi::IrBlockInfo;
using UseIndex = ::GcnV2::Ps4Abi::IrUses;
using Use = ::GcnV2::Ps4Abi::IrUse;
} // namespace Ir

/// BB_V2_READY_TYPED_SPEC: the translation-time format of one typed or formatted element.
struct ReadyTypedFormat {
    u32 dfmt = 0;
    u32 nfmt = 0;
    u32 dst_sel = 0;
    bool vertex_defaults = false;
    bool dynamic_dst_sel = false;

    [[nodiscard]] u64 Key() const noexcept {
        return u64(dfmt) | (u64(nfmt) << 8) | (u64(dst_sel) << 16) |
               (u64(vertex_defaults) << 28) | (u64(dynamic_dst_sel) << 29);
    }
    bool operator==(const ReadyTypedFormat&) const noexcept = default;
};

[[nodiscard]] constexpr u32 ReadyTypedPackedWidths(u32 dfmt) noexcept {
    switch (dfmt) {
    case 1: return 0x00000008u;  // 8
    case 2: return 0x00000010u;  // 16
    case 3: return 0x00000808u;  // 8_8
    case 4: return 0x00000020u;  // 32
    case 5: return 0x00001010u;  // 16_16
    case 6: return 0x000A0B0Bu;  // 10_11_11
    case 7: return 0x000A0B0Bu;  // 11_11_10
    case 8: return 0x020A0A0Au;  // 10_10_10_2
    case 9: return 0x020A0A0Au;  // 2_10_10_10
    case 10: return 0x08080808u; // 8_8_8_8
    case 11: return 0x00002020u; // 32_32
    case 12: return 0x10101010u; // 16_16_16_16
    case 13: return 0x00202020u; // 32_32_32
    case 14: return 0x20202020u; // 32_32_32_32
    default: return 0;
    }
}

[[nodiscard]] constexpr u32 ReadyTypedWidth(u32 dfmt, u32 component) noexcept {
    return (ReadyTypedPackedWidths(dfmt) >> (component * 8)) & 0xFFu;
}

/// The barycentric attribute a fragment prologue VGPR holds.
enum class BaryKind : u8 {
    Smooth,
    SmoothCentroid,
    SmoothSample,
    NoPersp,
    NoPerspCentroid,
    NoPerspSample,
    PullModel,
    LineStipple,
};

[[nodiscard]] Ps4Abi::CoreNumberConversion ToCoreNumberConversion(
    Gcn::NumberConversion conv) noexcept;

/// PS4/GCN custom memory/stage emitter invoked across `BineSpirvCustomEmitterVtable`.
class Ps4SpirvContext final {
public:
    Ps4SpirvContext(const Ir::Program& program, const Ps4Abi::CfgState& cfg,
                    const Plan::Plan& plan, Stage stage, const VertexExportMap* exports,
                    u32 subgroup_size, const ComputeInfo* compute, const GeometryInfo* geometry,
                    const TessellationInfo* tess, const VertexStageInfo* vertex,
                    const FragmentStageInfo* fragment, const Inject::Program* injection,
                    const BindlessInfo* bindless, bool bindless_all, bool table,
                    bool table_draw_id, const ReadyInfo* ready,
                    const Ps4Abi::UpscaleHints* upscale, u32 sparse_page_shift = 0);

    [[nodiscard]] static BineSpirvCustomEmitterVtable MakeVtable() noexcept;

    [[nodiscard]] bool CheckPreconditions();
    [[nodiscard]] bool RequiresPhysicalStorageBuffer() const noexcept;
    [[nodiscard]] bool RequiresInlineLoopControl() const noexcept;
    [[nodiscard]] bool CheckProgramSupported();
    void PrepareModule();
    void DeclareFunctions();
    void DeclareEntryLocals();
    void EmitEntryPrologue();
    [[nodiscard]] bool EmitStagePrologue();
    [[nodiscard]] bool IsLoweredStageInst(const Ir::Inst& inst,
                                            const Ir::MemInfo& mem) const;
    [[nodiscard]] bool CheckMemorySupported(const Ir::Inst& inst,
                                            const Ir::MemInfo& mem, bool& handled);
    [[nodiscard]] bool TryMaterializeEntryVar(u32 entry_id, u32 var,
                                              Ir::Type type, Sirit::Id& out_id);
    [[nodiscard]] bool TryEmitLazyValue(u32 value_id);
    [[nodiscard]] bool TryEmitScalarLoad(const Ir::Inst& inst,
                                         const Ir::MemInfo& mem, bool& handled);
    [[nodiscard]] bool TryEmitBufferLoad(const Ir::Inst& inst,
                                         const Ir::MemInfo& mem, bool& handled);
    [[nodiscard]] bool TryEmitBufferStore(const Ir::Inst& inst,
                                          const Ir::MemInfo& mem, bool& handled);
    [[nodiscard]] bool TryLoadWord(const Ir::Inst& inst,
                                   const Ir::MemInfo& mem, u32 slot, Sirit::Id byte_address,
                                   Sirit::Id& out_id);
    [[nodiscard]] bool TryEmitPagedBufferStore(u32 slot,
                                               Sirit::Id byte_address, Sirit::Id value,
                                               bool& handled);
    [[nodiscard]] bool TryEmitBufferStride(const Ir::Inst& inst,
                                           const Ir::MemInfo& mem, u32 slot,
                                           Sirit::Id& out_id);
    [[nodiscard]] bool TryEmitShared(const Ir::Inst& inst,
                                     const Ir::MemInfo& mem, bool& handled);
    [[nodiscard]] bool TryEmitDataShareCounter(const Ir::Inst& inst,
                                               const Ir::MemInfo& mem, bool append,
                                               bool& handled);
    [[nodiscard]] bool TryLoadImage(const Ir::Inst& inst,
                                    const Ir::MemInfo& mem, u32 slot, Sirit::Id image_type,
                                    Sirit::Id& out_id);
    [[nodiscard]] bool TryLoadSampler(const Ir::Inst& inst,
                                      const Ir::MemInfo& mem, u32 slot,
                                      Sirit::Id& out_id);
    [[nodiscard]] bool RequiresNonUniformSampledImage(const Ir::Inst& inst,
                                                      const Ir::MemInfo& mem) const;
    [[nodiscard]] Sirit::Id ReadClipPlaneWord(u32 word);
    [[nodiscard]] Sirit::Id ReadSceneJitter();
    Sirit::Id clip_planes_var_{};
    [[nodiscard]] bool TryReadMotionParam(Sirit::Id& out_id);
    [[nodiscard]] bool TryReadFlatUserData(u32 index,
                                           Sirit::Id& out_id);
    [[nodiscard]] bool TryReadPushWord(u32 member,
                                       Sirit::Id& out_id);
    [[nodiscard]] bool TryGetCustomPushBlock(Sirit::Id& out_id);
    [[nodiscard]] bool TryEmitExport(u32 block_order,
                                     const Ir::Inst& inst, const Ir::MemInfo& mem,
                                     bool& handled);
    [[nodiscard]] bool TryEmitImageAtomic(const Ir::Inst& inst,
                                          const Ir::MemInfo& mem, bool& handled);
    [[nodiscard]] bool TryEmitUserDataWord(u32 index,
                                           Sirit::Id& out_id);
    [[nodiscard]] bool TryEmitFlatWord(u32 index,
                                       Sirit::Id& out_id);
    [[nodiscard]] bool ReadyMultiDrawActive() const noexcept {
        return ready_multi_draw_;
    }
    void DeclareReadyMultiDraw();

private:
    void Bind(BineShaderSpvBuilderHandle builder) noexcept {
        b_ = Ps4Abi::SpvBuilderProxy{Ps4Abi::CoreApi(), builder};
        b_.BindModule(module_);
    }

    // ---------------------------------------------------------------------------------------
    // PS4-specific emission & analysis methods (implemented in spirv_ready*, spirv_tess, etc.)
    // ---------------------------------------------------------------------------------------
    [[nodiscard]] bool CheckReady();
    [[nodiscard]] bool IsLoweredStageInstImpl(const Ir::Inst& inst,
                                              const Ir::MemInfo& mem) const;
    [[nodiscard]] int ReadyAuxSlot() const noexcept {
        switch (stage_) {
        case Stage::Hull: return 0;
        case Stage::Domain: return 1;
        case Stage::Geometry: return 2;
        default: return -1;
        }
    }
    [[nodiscard]] bool IsAuxReadyStage() const noexcept { return ReadyAuxSlot() >= 0; }
    [[nodiscard]] const ImageSpecialization* ImageSpec(u32 slot) const noexcept {
        return slot < image_specs_.size() ? image_specs_[slot] : nullptr;
    }
    [[nodiscard]] const SamplerSpecialization* SamplerSpec(u32 slot) const noexcept {
        const std::vector<SamplerSpecialization>* specs =
            vertex_ != nullptr     ? &vertex_->samplers
            : fragment_ != nullptr ? &fragment_->samplers
            : compute_ != nullptr  ? &compute_->samplers
                                   : nullptr;
        return FindSamplerSpecialization(specs, slot);
    }
    [[nodiscard]] bool SamplerAppliesSceneMipBias(u32 slot) const noexcept {
        return ready_ != nullptr && slot < plan_.resources.size() &&
               ResourceAppliesSceneMipBias(plan_.resources[slot], ready_->scene_mip_bias,
                                           stage_ == Stage::Fragment, upscale_,
                                           ready_->smart_mip_bias);
    }

    // Ready core (spirv_ready.cpp)
    Sirit::Id CombineDwords(Sirit::Id low, Sirit::Id high, Sirit::Id shift);
    Sirit::Id ReadyPush();
    Sirit::Id ReadyCompactWord(u32 member);
    Sirit::Id ReadyPushWord(u32 member);
    Sirit::Id ReadyRowBdaInline();
    Sirit::Id ReadyRowWord(u32 byte_offset);
    Sirit::Id ReadyZeroBda();
    Sirit::Id ReadyPointer(Sirit::Id low, Sirit::Id high);
    Sirit::Id ReadyBdaLoad(Sirit::Id type, Sirit::Id address, u32 alignment,
                           bool force_non_writable = false);
    void DeclareReadyReader();
    void DeclareReadyCache();
    void DeclareReadyWide();
    Sirit::Id ReadyPageBase(Sirit::Id address, Sirit::Id page, Sirit::Id cached);
    Sirit::Id ReadyCachedBase(Sirit::Id address, Sirit::Id relative = {});
    Sirit::Id ReadyWordAt(Sirit::Id base, Sirit::Id address, Sirit::Id relative = {});
    Sirit::Id ReadyCachedWord(Sirit::Id address);
    Sirit::Id ReadyRead(Sirit::Id address, u32 bytes = 4, bool uniform = false,
                        bool aligned4 = false);
    Sirit::Id ReadyReadVec(Sirit::Id address, bool uniform = false);
    std::array<Sirit::Id, 4> ReadyReadSharpWords(Sirit::Id table, u32 dword_offset);
    std::array<Sirit::Id, 8> ReadyReadWide(Sirit::Id address, u32 words, bool uniform = false,
                                           bool aligned4 = false);
    std::array<Sirit::Id, 8> ReadySrtWords(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                           Sirit::Id offset, u32 words, bool uniform = false);
    Sirit::Id ReadyLoad(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id byte_address,
                        u32 bytes);
    [[nodiscard]] bool ReadySharpUniform(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                         bool sampler) const;
    Sirit::Id ReadyLoadImage(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot,
                             Sirit::Id image_type);
    Sirit::Id ReadyLoadSampler(const Ir::Inst& inst, const Ir::MemInfo& mem, u32 slot);

    // Ready flat roots (spirv_ready_flat.cpp)
    [[nodiscard]] int ReadyBufferOrdinal(u32 slot) const;
    [[nodiscard]] int ReadyRootIndex(const Ir::Inst& inst, const Ir::MemInfo& mem) const;
    [[nodiscard]] int ReadyNestedSrtIndex(const Ir::Inst& inst, const Ir::MemInfo& mem) const;
    void DeclareReadyFlat();
    void EmitReadyFlatPrologue();
    Sirit::Id ReadyFlatBufferBda(u32 ordinal, Sirit::Id d0, Sirit::Id d1,
                                 Sirit::Id* max_bytes_out = nullptr,
                                 Sirit::Id* nonzero_out = nullptr,
                                 Sirit::Id* flat_lo_out = nullptr,
                                 Sirit::Id* flat_ready_out = nullptr);
    Sirit::Id ReadyBufferSize(Sirit::Id d1, Sirit::Id records);
    Sirit::Id ReadyEffectiveSize32(Sirit::Id size, Sirit::Id flat_max);
    Sirit::Id ReadyEffectiveSize64(Sirit::Id size, Sirit::Id flat_max);
    [[nodiscard]] bool ReadySlimBoundsActive() const noexcept;
    void EnsureReadyFlatCacheEpoch();
    Sirit::Id ReadyFlatBoundsAndOk(Sirit::Id eff, Sirit::Id offset, u32 bytes,
                                   Sirit::Id flat_nonzero, Sirit::Id flat_lo,
                                   Sirit::Id flat_ready);
    Sirit::Id ReadyFlatOffsetAddr(Sirit::Id flat, Sirit::Id offset);
    void ReadyFlatPtrLookup(Sirit::Id bda_var, Sirit::Id& root_bda_out, Sirit::Id& valid_out);
    std::array<Sirit::Id, 8> ReadyRootWords(u32 root, u32 byte_offset, u32 words, Sirit::Id address,
                                            bool uniform);
    Sirit::Id ReadyRootWord(u32 root, u32 byte_offset, Sirit::Id address, bool uniform);
    std::array<Sirit::Id, 8> ReadyNestedWords(u32 slot, u32 byte_offset, u32 words,
                                              Sirit::Id address, bool uniform);
    Sirit::Id ReadyNestedWord(u32 slot, u32 byte_offset, Sirit::Id address, bool uniform);
    std::array<Sirit::Id, 8> ReadyFlatPtrWords(Sirit::Id bda_var, u32 byte_offset, u32 words,
                                               Sirit::Id address, bool uniform);
    Sirit::Id ReadyFlatPtrWord(Sirit::Id bda_var, u32 byte_offset, Sirit::Id address, bool uniform);
    std::array<Sirit::Id, 16> ReadyFlatBufferWords(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                                   Sirit::Id byte_offset, u32 words,
                                                   bool uniform);
    void ReadyFlatMismatch(Sirit::Id cond);

    // Ready index & lazy sharp (spirv_ready_index.cpp)
    void DeclareReadyIndexScratch();
    void PrepareLazySharpLoads();
    void EmitLazySharpValue(u32 id);
    Sirit::Id EmitLazySharpDupValue(u32 id);
    void DeclareReadyIndexPick();
    Sirit::Id ReadyIndexPick(u32 slot, bool sampler, const std::vector<Sirit::Id>& sharp);
    [[nodiscard]] bool ReadyIndexPickLazy() const noexcept {
        return ready_ != nullptr && ready_->lazy_sharp && ready_->tsharp_index && !ready_->verify;
    }
    [[nodiscard]] bool ReadyPsExtIndicesActive() const noexcept {
        return ready_ != nullptr && stage_ == Stage::Fragment && ready_->gpu_flat_prep &&
               ready_->slim_6mrt && ready_->index_only && ready_->index_prologue &&
               ready_->flat_roots && ready_->allow_images && !ready_->verify &&
               !bb_env_off("BB_V2_READY_PS_EXT_INDICES");
    }

    // Ready uniform (spirv_ready_uniform.cpp)
    Sirit::Id ReadyUniform(Sirit::Id value);
    Sirit::Id ReadyBroadcast(Sirit::Id value);
    Sirit::Id ReadyIndexUniform(Sirit::Id index);

    // Ready typed (spirv_ready_typed.cpp)
    [[nodiscard]] bool NeedsReadyTyped() const;
    [[nodiscard]] bool ReadyTypedFormatForMem(u32 mem_index, ReadyTypedFormat& out) const;
    [[nodiscard]] bool ReadyTypedPulledFormat(const PulledVertexAttribute& attr,
                                              ReadyTypedFormat& out) const;
    void DeclareReadyTyped();
    void EmitReadyTypedElement(const ReadyTypedFormat* spec);
    Sirit::Id ReadyTypedLayoutCall(Sirit::Id v3, Sirit::Id override_fmt);
    Sirit::Id ReadyTypedElement(const std::array<Sirit::Id, 4>& sharp, Sirit::Id offset,
                                Sirit::Id readable, Sirit::Id override_fmt, Sirit::Id dst_sel,
                                bool vertex_defaults, Sirit::Id flat_base_bda = {},
                                Sirit::Id buffer_size = {},
                                const ReadyTypedFormat* spec = nullptr);
    Sirit::Id ReadyTypedLoad(const Ir::Inst& inst, const Ir::MemInfo& mem,
                             const Plan::BufferFormat& format, u32 element_bytes);
    Sirit::Id ReadyFormattedLoad(const Ir::Inst& inst, const Ir::MemInfo& mem);

    // Ready vertex pull (spirv_vertex_pull.cpp)
    void DeclareVertexPull();
    void EmitVertexPull(const ReadyTypedFormat* spec);
    [[nodiscard]] Sirit::Id ReadyVertexPullFn(const ReadyTypedFormat* spec) const;
    Sirit::Id PulledVertexComponent(u32 attribute, u32 component);

    // Formatted buffers (spirv_buffer_format.cpp, spirv_compute_format.cpp)
    [[nodiscard]] bool FormatOfMem(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                   Plan::BufferFormat& format, std::string& detail);
    [[nodiscard]] bool EmitReadyFormattedLoad(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitComputeFormattedLoad(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitComputeFormattedStore(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitFormattedBufferLoad(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                               const Plan::BufferFormat& format);
    [[nodiscard]] bool EmitFormattedBufferStore(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                                const Plan::BufferFormat& format);

    // GDS (spirv_gds.cpp)
    [[nodiscard]] bool EmitDataAppend(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitDataConsume(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitDataShareCounter(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                            bool append);

    // Paged buffers (spirv_paged.cpp)
    [[nodiscard]] bool IsDynamicComputeSlot(u32 slot) const noexcept;
    [[nodiscard]] bool IsDynamicBdaLoadSlot(u32 slot) const noexcept;
    Sirit::Id BdaPageTableVar();
    Sirit::Id PagedRecordWord(u32 slot, u32 word);
    Sirit::Id PagedLoadWord(const Ir::Inst& inst, u32 slot, Sirit::Id byte_address);
    void PagedStoreWord(u32 slot, Sirit::Id byte_address, Sirit::Id value, bool guest_write);
    Sirit::Id DynamicComputeLoadWord(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                     Sirit::Id byte_address);
    [[nodiscard]] bool EmitDynamicComputeStore(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitDynamicComputeAtomic(const Ir::Inst& inst, const Ir::MemInfo& mem);

    // Tessellation (spirv_tess.cpp)
    [[nodiscard]] bool TessConstantDword(u32 index, u32& bits) const;
    [[nodiscard]] bool TessFold(u32 value, u32& bits, u32 depth = 0) const;
    [[nodiscard]] bool TessFindConstants(u32 value);
    Sirit::Id TessAddressValue(u32 value);
    [[nodiscard]] bool TessAddress(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id& value,
                                   bool& constant, u32& bits);
    [[nodiscard]] u32 TessNumAttributes() const;
    [[nodiscard]] bool TessPassthrough() const;
    [[nodiscard]] u32 TessPatchSize() const;
    [[nodiscard]] u32 TessInputAttributes() const;
    enum class TessRegion : u8 { Input, Output, Patch };
    [[nodiscard]] TessRegion TessRegionOf(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool TessFoldAddress(u32 value, u32& bits);
    [[nodiscard]] bool TessFactorBuffer(u32 value) const;
    [[nodiscard]] bool TessAccessConstant(u32 offset, TessRegion region, bool store,
                                          Sirit::Id value, Sirit::Id& loaded);
    [[nodiscard]] bool TessAccessDynamic(Sirit::Id address, TessRegion region, bool store,
                                         Sirit::Id value, Sirit::Id& loaded);
    [[nodiscard]] bool TessWriteFactor(u32 index, Sirit::Id value);
    [[nodiscard]] bool EmitHullFactorStore(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitHullCopy();
    [[nodiscard]] bool EmitTessShared(const Ir::Inst& inst, const Ir::MemInfo& mem);

    // Ring / geometry / local / fragment / vertex PS4 helpers (ps4_spirv_emitter.cpp)
    [[nodiscard]] bool EmitRingStore(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitGeometryLoad(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitGeometryStore(const Ir::Inst& inst, const Ir::MemInfo& mem);
    [[nodiscard]] bool EmitLocalStore(const Ir::Inst& inst, const Ir::MemInfo& mem);
    Sirit::Id FragmentBarycentricValue(spv::BuiltIn builtin, u32 component);
    Sirit::Id FragmentBarycentricKhr(BaryKind kind, u32 component);
    Sirit::Id FragmentInputValue(u32 vgpr);
    Sirit::Id VertexInputValuePs4(u32 vgpr);

    // ---------------------------------------------------------------------------------------
    // Builder forwarding helpers (so moved PS4 .cpp files keep their terse call style)
    // ---------------------------------------------------------------------------------------
    [[nodiscard]] Sirit::Module& Module() noexcept { return module_; }
    [[nodiscard]] Sirit::Id CurrentLabel() const { return b_.CurrentLabel(); }
    void AddLabel(Sirit::Id label) { b_.AddLabel(label); }
    void AddInterface(Sirit::Id var) { b_.AddInterface(var); }
    bool Fail(std::string reason, std::string detail = {}) {
        return b_.Fail(std::move(reason), std::move(detail));
    }
    [[nodiscard]] bool HasFailed() const noexcept { return b_.HasFailed(); }
    [[nodiscard]] u32 CurrentBlock() const noexcept { return b_.CurrentBlock(); }
    void SetBlockExitLabel(u32 ir_block, Sirit::Id label) {
        b_.SetBlockExitLabel(ir_block, label);
    }
    void SetEntryLabel(Sirit::Id label) noexcept { b_.SetEntryLabel(label); }
    [[nodiscard]] u64 LabelEpoch() const noexcept { return b_.LabelEpoch(); }
    [[nodiscard]] Sirit::Id PushDataVar() const noexcept { return b_.PushDataVar(); }
    void SetPushDataVar(Sirit::Id id) noexcept { b_.SetPushDataVar(id); }

    Sirit::Id T(Basic basic) { return b_.T(basic); }
    Sirit::Id Vec(Sirit::Id component, u32 count) { return b_.Vec(component, count); }
    Sirit::Id Ptr(spv::StorageClass storage, Sirit::Id type) { return b_.Ptr(storage, type); }
    Sirit::Id TypeOf(Ir::Type type) { return b_.TypeOf(type); }
    Sirit::Id Undef(Sirit::Id type) { return b_.Undef(type); }
    Sirit::Id ConstInt(Sirit::Id type, u64 bits) { return b_.ConstInt(type, bits); }
    Sirit::Id ConstU32(u32 value) { return b_.ConstU32(value); }
    Sirit::Id ConstU64(u64 value) { return b_.ConstU64(value); }
    Sirit::Id ConstBool(bool value) { return b_.ConstBool(value); }
    Sirit::Id ConstF32(float value) { return b_.ConstF32(value); }
    Sirit::Id AddU32(Sirit::Id left, Sirit::Id right) { return b_.AddU32(left, right); }
    Sirit::Id MulU32(Sirit::Id left, Sirit::Id right) { return b_.MulU32(left, right); }
    bool WordConstant(Sirit::Id value, u32& bits) const { return b_.WordConstant(value, bits); }
    bool ConstantOf(Sirit::Id value, u64& bits, u32& width) const {
        return b_.ConstantOf(value, bits, width);
    }
    Sirit::Id As(Sirit::Id value, Sirit::Id type) { return b_.As(value, type); }
    Sirit::Id NoteType(Sirit::Id value, Sirit::Id type) { return b_.NoteType(value, type); }
    Sirit::Id SpvTypeOf(Sirit::Id value) const { return b_.SpvTypeOf(value); }
    Sirit::Id AsU32(Sirit::Id value) { return b_.AsU32(value); }
    Sirit::Id AsI32(Sirit::Id value) { return b_.AsI32(value); }
    Sirit::Id AsU64(Sirit::Id value) { return b_.AsU64(value); }
    Sirit::Id AsF32(Sirit::Id value) { return b_.AsF32(value); }
    Sirit::Id BoolToU32(Sirit::Id value) { return b_.BoolToU32(value); }
    Sirit::Id U32ToBool(Sirit::Id value) { return b_.U32ToBool(value); }
    Sirit::Id Value(u32 id) { return b_.Value(id); }
    Sirit::Id ValueOrUndef(u32 id) { return b_.ValueOrUndef(id); }
    void SetValue(u32 id, Sirit::Id spv, Sirit::Id type) { b_.SetValue(id, spv, type); }
    [[nodiscard]] bool ValueReady(u32 id) const noexcept { return b_.ValueReady(id); }
    [[nodiscard]] Sirit::Id CachedValue(u32 id) const noexcept { return b_.CachedValue(id); }
    [[nodiscard]] bool EntryReachesLiveInst(u32 id) const noexcept {
        return b_.EntryReachesLiveInst(id);
    }
    [[nodiscard]] u32 MemSlot(const Ir::Inst& inst) const noexcept { return b_.MemSlot(inst); }
    std::vector<u32> MemResults(u32 mem_index) { return b_.MemResults(mem_index); }
    [[nodiscard]] bool EmitScalarLoad(const Ir::Inst& inst, const Ir::MemInfo& mem) {
        return b_.EmitScalarLoad(inst, mem);
    }
    Sirit::Id LoadWord(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id byte_address) {
        return b_.LoadWord(inst, mem, byte_address);
    }
    Sirit::Id BufferAddress(const Ir::Inst& inst, const Ir::MemInfo& mem) {
        return b_.BufferAddress(inst, mem);
    }
    Sirit::Id NodeBufferOffset(const Ir::Inst& inst) { return b_.NodeBufferOffset(inst); }
    Sirit::Id LoadSubDword(const Ir::Inst& inst, const Ir::MemInfo& mem, Sirit::Id byte_address,
                           u32 bytes) {
        return b_.LoadSubDword(inst, mem, byte_address, bytes);
    }
    [[nodiscard]] bool StoreBufferDword(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                        Sirit::Id byte_address, Sirit::Id value) {
        return b_.StoreBufferDword(inst, mem, byte_address, value);
    }
    [[nodiscard]] bool StoreSubDword(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                     Sirit::Id byte_address, u32 bytes, Sirit::Id value) {
        return b_.StoreSubDword(inst, mem, byte_address, bytes, value);
    }
    [[nodiscard]] bool BeginExecGuard(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                      Sirit::Id& merge, Sirit::Id* body = nullptr,
                                      Sirit::Id* from = nullptr) {
        return b_.BeginExecGuard(inst, mem, merge, body, from);
    }
    [[nodiscard]] bool BeginStoreGuard(const Ir::Inst& inst, const Ir::MemInfo& mem,
                                       Sirit::Id extra_cond, Sirit::Id& merge,
                                       Sirit::Id* body = nullptr, Sirit::Id* from = nullptr) {
        return b_.BeginStoreGuard(inst, mem, extra_cond, merge, body, from);
    }
    void EndExecGuard(Sirit::Id merge) { b_.EndExecGuard(merge); }
    Sirit::Id EndExecGuardValue(Sirit::Id merge, Sirit::Id body, Sirit::Id from, Sirit::Id value) {
        return b_.EndExecGuardValue(merge, body, from, value);
    }
    Sirit::Id ReadComponentConversion(Sirit::Id value, Gcn::NumberConversion conversion) {
        return b_.ReadComponentConversion(value, ToCoreNumberConversion(conversion));
    }
    Sirit::Id WriteComponentConversion(Sirit::Id value, Gcn::NumberConversion conversion) {
        return b_.WriteComponentConversion(value, ToCoreNumberConversion(conversion));
    }
    Sirit::Id UfloatToF32(u32 mantissa_bits, Sirit::Id bits) {
        return b_.UfloatToF32(mantissa_bits, bits);
    }
    Sirit::Id F32ToUfloat(u32 mantissa_bits, Sirit::Id value) {
        return b_.F32ToUfloat(mantissa_bits, value);
    }
    Sirit::Id BufferStruct() { return b_.BufferStruct(); }
    Sirit::Id BufferVar(u32 slot) { return b_.BufferVar(slot); }
    Sirit::Id ConstantVar(u32 root) { return b_.ConstantVar(root); }
    Sirit::Id UserDataWord(u32 index) { return b_.UserDataWord(index); }
    Sirit::Id FallbackImage(u32 root) { return b_.FallbackImage(root); }
    Sirit::Id FallbackSampler(u32 root) { return b_.FallbackSampler(root); }
    u32 DescriptorRoot(const Ir::Inst& inst, const Ir::MemInfo& mem) {
        return b_.DescriptorRoot(inst, mem);
    }
    Sirit::Id BindlessImageArray(::Shader::AbiV2::BindlessImageKind kind, Sirit::Id element) {
        return b_.BindlessImageArray(u32(kind), element);
    }
    Sirit::Id BindlessSamplerArray(Sirit::Id element) { return b_.BindlessSamplerArray(element); }
    Sirit::Id ImageType(const Plan::Resource& resource) {
        return b_.ResourceImageType(resource.slot);
    }
    Sirit::Id VertexBuiltin(spv::BuiltIn builtin) { return b_.VertexBuiltin(builtin); }
    Sirit::Id FragmentBuiltin(spv::BuiltIn builtin, Sirit::Id type) {
        return b_.FragmentBuiltin(builtin, type);
    }
    Sirit::Id FragCoordComponent(u32 component) { return b_.FragCoordComponent(component); }
    Sirit::Id ComputeBuiltin(spv::BuiltIn builtin, u32 component) {
        return b_.ComputeBuiltin(builtin, component);
    }
    Sirit::Id PositionOutput() { return b_.PositionOutput(); }
    Sirit::Id VertexOutput(u32 location) { return b_.VertexOutput(location); }
    void WriteComponent(Sirit::Id var, u32 component, Sirit::Id value) {
        b_.WriteComponent(var, component, value);
    }
    void WriteScalar(Sirit::Id var, Sirit::Id value) { b_.WriteScalar(var, value); }
    Sirit::Id VertexAttributeComponent(const VertexInputAttribute& attribute, u32 component);
    Sirit::Id TessCoordVar() { return b_.TessCoordVar(); }
    Sirit::Id TessPrimitiveIdVar() { return b_.TessPrimitiveIdVar(); }
    Sirit::Id TessInvocationIdVar() { return b_.TessInvocationIdVar(); }
    Sirit::Id TessInputVar() { return b_.TessInputVar(); }
    Sirit::Id TessOutputVar() { return b_.TessOutputVar(); }
    Sirit::Id TessPatchVar(u32 attribute, bool output) { return b_.TessPatchVar(attribute, output); }
    Sirit::Id TessLevelOuterVar() { return b_.TessLevelOuterVar(); }
    Sirit::Id TessLevelInnerVar() { return b_.TessLevelInnerVar(); }
    Sirit::Id GeometryInputComponent(u32 location, Sirit::Id vertex, u32 component) {
        return b_.GeometryInputComponent(location, vertex, component);
    }
    Sirit::Id GeometryPosition(Sirit::Id vertex, u32 component) {
        return b_.GeometryPosition(vertex, component);
    }
    bool SplitComputeWave() const { return b_.SplitComputeWave(); }
    Sirit::Id SubgroupLane() { return b_.SubgroupLane(); }
    Sirit::Id BallotMask(Sirit::Id predicate) { return b_.BallotMask(predicate); }
    Sirit::Id WaveShuffle(Sirit::Id value, Sirit::Id lane) { return b_.WaveShuffle(value, lane); }
    Sirit::Id WaveBallot(Sirit::Id predicate) { return b_.WaveBallot(predicate); }
    Sirit::Id LaneBit(u32 mask_value) { return b_.LaneBit(mask_value); }

    // ---------------------------------------------------------------------------------------
    // State
    // ---------------------------------------------------------------------------------------
    Ps4Abi::SpvBuilderProxy b_;
    Ps4Abi::SpvModuleProxy module_;

    const Ir::Program& program_;
    const Ps4Abi::CfgState& cfg_;
    const Plan::Plan& plan_;
    Stage stage_;
    const VertexExportMap* exports_ = nullptr;
    u32 subgroup_size_ = 64;
    const ComputeInfo* compute_ = nullptr;
    const GeometryInfo* geometry_ = nullptr;
    const TessellationInfo* tess_ = nullptr;
    const VertexStageInfo* vertex_ = nullptr;
    const FragmentStageInfo* fragment_ = nullptr;
    const Inject::Program* injection_ = nullptr;
    const BindlessInfo* bindless_ = nullptr;
    bool bindless_all_ = false;
    bool table_ = false;
    bool table_draw_id_ = false;
    ReadyInfo effective_ready_{};
    const ReadyInfo* ready_ = nullptr;
    bool ready_multi_draw_ = false;
    Sirit::Id ready_md_row_io_var_{};
    Sirit::Id ready_md_row_fn_{};
    const Ps4Abi::UpscaleHints* upscale_ = nullptr;

    std::vector<const ImageSpecialization*> image_specs_;
    std::vector<u8> paged_slots_;
    std::vector<u8> dynamic_slots_;
    bool has_dynamic_bda_ = false;
    u32 sparse_page_shift_ = 0;
    Sirit::Id bda_pagetable_var_{};
    Sirit::Id dynamic_sampler_var_{};
    Sirit::Id ready_read_fn_{};
    Sirit::Id ready_read_vec_fn_{};
    Sirit::Id ready_page_base_fn_{};
    Sirit::Id ready_typed_layout_fn_{};
    Sirit::Id ready_typed_element_fn_{};
    Sirit::Id vertex_pull_fn_{};
    std::vector<std::pair<u64, Sirit::Id>> ready_typed_spec_fns_;
    std::vector<std::pair<u64, Sirit::Id>> vertex_pull_spec_fns_;
    std::unordered_map<u32, Sirit::Id> pulled_values_;
    Sirit::Id ready_image_table_var_{};
    Sirit::Id ready_sampler_table_var_{};
    Sirit::Id ready_control_var_{};
    Sirit::Id ready_cache_page_var_{};
    Sirit::Id ready_cache_base_var_{};
    Sirit::Id ready_read_result_var_{};
    std::array<Sirit::Id, 4> compute_fmt_raw_vars_{};
    std::array<Sirit::Id, 8> ready_wide_vars_{};
    Sirit::Id ready_flat_bda_var_{};
    Sirit::Id ready_row_bda_var_{};
    Sirit::Id ready_zero_bda_var_{};
    std::array<Sirit::Id, 16> ready_aux_ud_vars_{};
    std::array<Sirit::Id, 15> ready_flat_root_vars_{};
    std::array<Sirit::Id, 16> ready_flat_vsharp_vars_{};
    std::array<Sirit::Id, 8> ready_flat_nested_vars_{};
    std::vector<std::pair<u32, u32>> ready_nested_srt_list_;
    std::array<Sirit::Id, 8> ready_flat_word_vars_{};
    std::array<Sirit::Id, 16> ready_flat_buf_word_vars_{};
    Sirit::Id ready_flat_word_var_{};
    Sirit::Id ready_lookup_image_fn_{};
    Sirit::Id ready_lookup_sampler_fn_{};
    std::unordered_map<u32, Sirit::Id> ready_pick_image_fn_;
    std::unordered_map<u32, Sirit::Id> ready_pick_sampler_fn_;
    std::vector<u8> lazy_sharp_state_;
    std::unordered_map<u32, std::pair<u32, u32>> lazy_sharp_loads_;
    std::vector<u64> lazy_sharp_dup_epoch_;
    Sirit::Id ready_picked_index_var_{};
    Sirit::Id ready_index_epoch_ok_var_{};
    Sirit::Id ready_index_image_vec_var_{};
    Sirit::Id ready_index_sampler_vec_var_{};
    Sirit::Id ready_index_image_ext_vec_var_{};
    Sirit::Id ready_index_sampler_ext_vec_var_{};
    struct ReadyFlatBdaCacheEntry {
        u32 ordinal = 0;
        u32 d0 = 0;
        u32 d1 = 0;
        Sirit::Id flat{};
        Sirit::Id flat_max{};
        Sirit::Id flat_nonzero{};
        Sirit::Id flat_lo{};
        Sirit::Id flat_ready{};
    };
    struct ReadyBufSizeCacheEntry {
        u32 d1 = 0;
        u32 records = 0;
        Sirit::Id size{};
    };
    struct ReadyEffSizeCacheEntry {
        u32 size = 0;
        u32 flat_max = 0;
        Sirit::Id eff_size32{};
        Sirit::Id eff_size64{};
    };
    struct ReadyFlatPtrCacheEntry {
        u32 bda_var = 0;
        Sirit::Id root_bda{};
        Sirit::Id valid{};
    };
    u64 ready_flat_cache_epoch_ = ~u64{0};
    std::vector<ReadyFlatBdaCacheEntry> ready_flat_bda_cache_;
    std::vector<ReadyBufSizeCacheEntry> ready_buf_size_cache_;
    std::vector<ReadyEffSizeCacheEntry> ready_eff_size_cache_;
    std::vector<ReadyFlatPtrCacheEntry> ready_flat_ptr_cache_;
    std::unordered_map<u32, Sirit::Id> bda_block_types_;
    std::unordered_map<u32, Sirit::Id> tess_values_;
    u32 tess_constants_slot_ = Plan::NoSlot;
    bool tess_constants_found_ = false;
};

} // namespace GcnV2::Spirv
