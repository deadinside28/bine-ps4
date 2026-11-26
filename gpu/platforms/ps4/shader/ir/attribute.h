// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator IR: shader inputs and outputs by meaning: export targets (render
// targets, depth, positions, parameters) and system values.
#pragma once

#include <fmt/format.h>
#include <cstddef>
#include <string>

#include "common/assert.h"
#include "common/types.h"

namespace Shader::IR {

enum class Attribute : u64 {
    // Export targets (their GCN export numbers).
    RenderTarget0 = 0u,
    RenderTarget1,
    RenderTarget2,
    RenderTarget3,
    RenderTarget4,
    RenderTarget5,
    RenderTarget6,
    RenderTarget7,
    Depth = RenderTarget7 + 1,
    Null = Depth + 1,
    Position0 = 12,
    Position1 = 13,
    Position2 = 14,
    Position3 = 15,
    Param0 = 32,
    Param31 = Param0 + 31,
    // System values.
    ClipDistance = 64,
    CullDistance,
    RenderTargetIndex,
    ViewportIndex,
    VertexId,
    PrimitiveId,
    InstanceId,
    IsFrontFace,
    SampleIndex,
    GlobalInvocationId,
    WorkgroupId,
    WorkgroupIndex,
    LocalInvocationId,
    LocalInvocationIndex,
    FragCoord,
    BaryCoordNoPersp,
    BaryCoordNoPerspCentroid,
    BaryCoordNoPerspSample,
    BaryCoordSmooth,
    BaryCoordSmoothCentroid,
    BaryCoordSmoothSample,
    BaryCoordPullModel,
    InvocationId, ///< the control point in a patch, or the instance of a geometry shader
    PatchVertices,
    TessellationEvaluationPointU,
    TessellationEvaluationPointV,
    PackedHullInvocationInfo, ///< patch id in the VGT and invocation id
    OffChipLdsBase,
    TessFactorsBufferBase,
    PointSize,
    StencilRef,
    SampleMask,
    PackedAncillary,
    SubgroupLtMask,
    BaseVertex,
    BaseInstance,
    IsHelperInvocation,
    Max,
};
static_assert(u64(Attribute::IsHelperInvocation) == 100);

constexpr size_t NumAttributes = size_t(Attribute::Max);
constexpr size_t NumRenderTargets = 8U;
constexpr size_t NumParams = 32U;

constexpr bool IsPosition(Attribute bine_attribute) noexcept {
    return bine_attribute >= Attribute::Position0 && bine_attribute <= Attribute::Position3;
}
constexpr bool IsTessCoord(Attribute bine_attribute) noexcept {
    return bine_attribute >= Attribute::TessellationEvaluationPointU &&
           bine_attribute <= Attribute::TessellationEvaluationPointV;
}
constexpr bool IsParam(Attribute bine_attribute) noexcept {
    return bine_attribute >= Attribute::Param0 && bine_attribute <= Attribute::Param31;
}
constexpr bool IsMrt(Attribute bine_attribute) noexcept {
    return bine_attribute >= Attribute::RenderTarget0 && bine_attribute <= Attribute::RenderTarget7;
}
constexpr bool IsBarycentricCoord(Attribute bine_attribute) noexcept {
    return bine_attribute >= Attribute::BaryCoordNoPersp &&
           bine_attribute <= Attribute::BaryCoordSmoothSample;
}

[[nodiscard]] std::string NameOf(Attribute bine_attribute);

/// The export target `num` places on (within render targets, positions and parameters).
[[nodiscard]] constexpr Attribute operator+(Attribute bine_attr, int bine_num) {
    const int bine_result = int(bine_attr) + bine_num;
    ASSERT_MSG(bine_result >= int(Attribute::RenderTarget0) && bine_result <= int(Attribute::Param31),
               "attribute {} + {} out of range", int(bine_attr), bine_num);
    return Attribute(bine_result);
}

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::Attribute> : fmt::formatter<std::string> {
    auto format(Shader::IR::Attribute bine_attribute, format_context& bine_ctx) const {
        return fmt::formatter<std::string>::format(Shader::IR::NameOf(bine_attribute), bine_ctx);
    }
};
