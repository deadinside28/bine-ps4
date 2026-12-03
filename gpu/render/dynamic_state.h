// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the pipeline state set by commands rather than baked into pipelines
// (viewports, depth and stencil tests, rasterizer switches, blend constants...). Setters mark
// what changed; CommitWith hands each change to the recorder as a small command holding only
// its own values. A test's parameters wait while the test is off (they are committed when it is
// turned on).
#pragma once

#include <bit>
#include <array>
#include <algorithm>

#include <boost/container/static_vector.hpp>

#include "vulkan/vk_common.h"
#include "gcn/regs_targets.h"
#include "gcn/regs_raster.h"
#include "common/types.h"

namespace Vulkan {

using Scissors = boost::container::static_vector<vk::Rect2D, Gcn::NUM_VIEWPORTS>;
using Viewports = boost::container::static_vector<vk::Viewport, Gcn::NUM_VIEWPORTS>;
using ColorWriteMasks = std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS>;

/// BB_DYNSTATE_CHECK=1 (diagnostics): the scissor each command buffer really has, set by whom;
/// every draw compares it with what the state cache believed when the draw was decoded.
namespace DynCheck {
bool Enabled();
void Begin(vk::CommandBuffer cmd);
void Set(vk::CommandBuffer cmd, const Scissors& scissors, const char* who);
void SetViewports(vk::CommandBuffer cmd, const Viewports& viewports, const char* who);
void Draw(vk::CommandBuffer cmd, const Viewports& viewports, const Scissors& scissors, u64 vs, u64 ps);
} // namespace DynCheck

struct StencilOps {
    vk::StencilOp fail{};
    vk::StencilOp pass{};
    vk::StencilOp zfail{};
    vk::CompareOp compare{};

    friend bool operator==(const StencilOps& lhs, const StencilOps& rhs) noexcept {
        return lhs.fail == rhs.fail && lhs.pass == rhs.pass && lhs.zfail == rhs.zfail &&
               lhs.compare == rhs.compare;
    }
};

class DynamicState {
public:
    /// Marks everything changed (a new command buffer, or commands that set state themselves).
    void Invalidate() {
        dirty = AllBits;
    }

    /// The viewports and scissors only: set again at the start of every render pass.
    void InvalidateViewports() {
        dirty |= ViewportsBit | ScissorsBit;
    }

    /// Whether CommitWith would emit anything.
    [[nodiscard]] bool AnyDirty() const noexcept {
        return (dirty & ~Deferred()) != 0;
    }

    /// Passes each change to `emit` as a closure `void(vk::CommandBuffer)` and clears what it
    /// emitted. Unsupported states are dropped; a disabled test's parameters stay pending.
    template <typename Emit>
    void CommitWith(bool depth_bounds_supported, bool color_write_mask_supported,
                    bool feedback_loop_supported, Emit&& emit) {
        CommitWith(depth_bounds_supported, color_write_mask_supported, feedback_loop_supported,
                   false, false, false, std::forward<Emit>(emit));
    }

    template <typename Emit>
    void CommitWith(bool depth_bounds_supported, bool color_write_mask_supported,
                    bool feedback_loop_supported, bool depth_clip_enable_supported,
                    bool depth_clip_neg_one_to_one_supported, bool depth_clamp_enable_supported,
                    Emit&& emit, bool dynamic_primitive_topology = false) {
        using Face = vk::StencilFaceFlagBits;
        const u32 pending = dirty & ~Deferred();
        if (pending == 0) {
            return;
        }
        const auto changed = [&](Bit bit) { return (pending & bit) != 0; };
        if (changed(ViewportsBit)) {
            emit([v = viewports](vk::CommandBuffer c) {
                c.setViewportWithCount(v);
                if (DynCheck::Enabled()) {
                    DynCheck::SetViewports(c, v, "cache");
                }
            });
        }
        if (changed(ScissorsBit)) {
            emit([v = scissors](vk::CommandBuffer c) {
                c.setScissorWithCount(v);
                if (DynCheck::Enabled()) {
                    DynCheck::Set(c, v, "cache");
                }
            });
        }
        const auto emit_val = [&](Bit bit, const auto& val, auto fn) {
            if (changed(bit)) {
                emit([val, fn](vk::CommandBuffer c) { fn(c, val); });
            }
        };
        emit_val(DepthTestBit, depth_test, [](vk::CommandBuffer c, bool v) {
            c.setDepthTestEnable(v);
        });
        emit_val(DepthWriteBit, depth_write, [](vk::CommandBuffer c, bool v) {
            // Set even with the test off: a command buffer must have it.
            c.setDepthWriteEnable(v);
        });
        emit_val(DepthCompareBit, depth_compare, [](vk::CommandBuffer c, vk::CompareOp v) {
            c.setDepthCompareOp(v);
        });
        if (depth_bounds_supported) {
            emit_val(DepthBoundsTestBit, depth_bounds_test, [](vk::CommandBuffer c, bool v) {
                c.setDepthBoundsTestEnable(v);
            });
            if (changed(DepthBoundsBit)) {
                emit([lo = depth_bounds[0], hi = depth_bounds[1]](vk::CommandBuffer c) {
                    c.setDepthBounds(lo, hi);
                });
            }
        }
        emit_val(DepthBiasEnableBit, depth_bias_enable, [](vk::CommandBuffer c, bool v) {
            c.setDepthBiasEnable(v);
        });
        if (changed(DepthBiasBit)) {
            emit([b = depth_bias](vk::CommandBuffer c) { c.setDepthBias(b[0], b[1], b[2]); });
        }
        emit_val(StencilTestBit, stencil_test, [](vk::CommandBuffer c, bool v) {
            c.setStencilTestEnable(v);
        });
        // Per face, both faces in one command when both changed to the same value.
        auto emit_face_state = [&](Bit fbit, Bit bbit, const auto& fval, const auto& bval,
                                   auto setter) {
            const bool f_dirty = changed(fbit);
            const bool b_dirty = changed(bbit);
            if (f_dirty && b_dirty && fval == bval) {
                emit([val = fval, setter](vk::CommandBuffer cb) {
                    setter(cb, Face::eFrontAndBack, val);
                });
                return;
            }
            if (f_dirty) {
                emit([val = fval, setter](vk::CommandBuffer cb) {
                    setter(cb, Face::eFront, val);
                });
            }
            if (b_dirty) {
                emit([val = bval, setter](vk::CommandBuffer cb) {
                    setter(cb, Face::eBack, val);
                });
            }
        };
        if (changed(StencilFrontOpsBit) || changed(StencilBackOpsBit)) {
            emit_face_state(
                StencilFrontOpsBit, StencilBackOpsBit, stencil_ops[0], stencil_ops[1],
                [](vk::CommandBuffer cb, Face f, const StencilOps& op) {
                    cb.setStencilOp(f, op.fail, op.pass, op.zfail, op.compare);
                });
        }
        emit_face_state(
            StencilFrontRefBit, StencilBackRefBit, stencil_reference[0], stencil_reference[1],
            [](vk::CommandBuffer cb, Face f, u32 ref) { cb.setStencilReference(f, ref); });
        emit_face_state(
            StencilFrontWriteBit, StencilBackWriteBit, stencil_write_mask[0], stencil_write_mask[1],
            [](vk::CommandBuffer cb, Face f, u32 mask) { cb.setStencilWriteMask(f, mask); });
        emit_face_state(
            StencilFrontCompareBit, StencilBackCompareBit, stencil_compare_mask[0],
            stencil_compare_mask[1],
            [](vk::CommandBuffer cb, Face f, u32 mask) { cb.setStencilCompareMask(f, mask); });
        emit_val(PrimitiveRestartBit, primitive_restart, [](vk::CommandBuffer c, bool v) {
            c.setPrimitiveRestartEnable(v);
        });
        emit_val(RasterizerDiscardBit, rasterizer_discard, [](vk::CommandBuffer c, bool v) {
            c.setRasterizerDiscardEnable(v);
        });
        emit_val(CullModeBit, cull_mode, [](vk::CommandBuffer c, vk::CullModeFlags v) {
            c.setCullMode(v);
        });
        emit_val(FrontFaceBit, front_face, [](vk::CommandBuffer c, vk::FrontFace v) {
            c.setFrontFace(v);
        });
        if (changed(BlendConstantsBit)) {
            emit([v = blend_constants](vk::CommandBuffer c) { c.setBlendConstants(v.data()); });
        }
        if (changed(ColorWriteMasksBit) && color_write_mask_supported) {
            emit([v = color_write_masks](vk::CommandBuffer c) { c.setColorWriteMaskEXT(0, v); });
        }
        emit_val(LineWidthBit, line_width, [](vk::CommandBuffer c, float v) { c.setLineWidth(v); });
        if (changed(FeedbackLoopBit) && feedback_loop_supported) {
            emit([v = feedback_loop](vk::CommandBuffer c) {
                c.setAttachmentFeedbackLoopEnableEXT(v ? vk::ImageAspectFlagBits::eColor
                                                       : vk::ImageAspectFlagBits::eNone);
            });
        }
        if (depth_clip_enable_supported) {
            emit_val(DepthClipEnableBit, depth_clip_enable, [](vk::CommandBuffer c, bool v) {
                c.setDepthClipEnableEXT(v);
            });
        }
        if (depth_clip_neg_one_to_one_supported) {
            emit_val(DepthClipNegativeOneToOneBit, depth_clip_negative_one_to_one,
                     [](vk::CommandBuffer c, bool v) { c.setDepthClipNegativeOneToOneEXT(v); });
        }
        if (depth_clamp_enable_supported) {
            emit_val(DepthClampEnableBit, depth_clamp_enable, [](vk::CommandBuffer c, bool v) {
                c.setDepthClampEnableEXT(v);
            });
        }
        if (dynamic_primitive_topology) {
            emit_val(PrimitiveTopologyBit, primitive_topology,
                     [](vk::CommandBuffer c, vk::PrimitiveTopology v) {
                         c.setPrimitiveTopology(v);
                     });
        }
        dirty &= ~pending;
    }

    void SetViewports(const Viewports& v) {
        if (!std::ranges::equal(viewports, v)) {
            viewports = v;
            dirty |= ViewportsBit;
        }
    }
    void SetScissors(const Scissors& v) {
        if (!std::ranges::equal(scissors, v)) {
            scissors = v;
            dirty |= ScissorsBit;
        }
    }
    void SetDepthTestEnabled(bool v) {
        Update(depth_test, v, DepthTestBit);
    }
    void SetDepthWriteEnabled(bool v) {
        Update(depth_write, v, DepthWriteBit);
    }
    void SetDepthCompareOp(vk::CompareOp v) {
        Update(depth_compare, v, DepthCompareBit);
    }
    void SetDepthBoundsTestEnabled(bool v) {
        Update(depth_bounds_test, v, DepthBoundsTestBit);
    }
    void SetDepthBounds(float min, float max) {
        Update(depth_bounds, std::array{min, max}, DepthBoundsBit);
    }
    void SetDepthBiasEnabled(bool v) {
        Update(depth_bias_enable, v, DepthBiasEnableBit);
    }
    void SetDepthBias(float constant, float clamp, float slope) {
        Update(depth_bias, std::array{constant, clamp, slope}, DepthBiasBit);
    }
    void SetStencilTestEnabled(bool v) {
        Update(stencil_test, v, StencilTestBit);
    }
    void SetStencilOps(const StencilOps& front, const StencilOps& back) {
        Update(stencil_ops[0], front, StencilFrontOpsBit);
        Update(stencil_ops[1], back, StencilBackOpsBit);
    }
    void SetStencilReferences(u32 front, u32 back) {
        Update(stencil_reference[0], front, StencilFrontRefBit);
        Update(stencil_reference[1], back, StencilBackRefBit);
    }
    void SetStencilWriteMasks(u32 front, u32 back) {
        Update(stencil_write_mask[0], front, StencilFrontWriteBit);
        Update(stencil_write_mask[1], back, StencilBackWriteBit);
    }
    void SetStencilCompareMasks(u32 front, u32 back) {
        Update(stencil_compare_mask[0], front, StencilFrontCompareBit);
        Update(stencil_compare_mask[1], back, StencilBackCompareBit);
    }
    void SetPrimitiveRestartEnabled(bool v) {
        Update(primitive_restart, v, PrimitiveRestartBit);
    }
    void SetRasterizerDiscardEnabled(bool v) {
        Update(rasterizer_discard, v, RasterizerDiscardBit);
    }
    void SetCullMode(vk::CullModeFlags v) {
        Update(cull_mode, v, CullModeBit);
    }
    void SetFrontFace(vk::FrontFace v) {
        Update(front_face, v, FrontFaceBit);
    }
    void SetBlendConstants(const std::array<float, 4>& v) {
        Update(blend_constants, v, BlendConstantsBit);
    }
    void SetColorWriteMasks(const ColorWriteMasks& v) {
        Update(color_write_masks, v, ColorWriteMasksBit);
    }
    void SetLineWidth(float v) {
        Update(line_width, v, LineWidthBit);
    }
    void SetAttachmentFeedbackLoopEnabled(bool v) {
        Update(feedback_loop, v, FeedbackLoopBit);
    }
    void SetDepthClipEnabled(bool v) {
        Update(depth_clip_enable, v, DepthClipEnableBit);
    }
    void SetDepthClipNegativeOneToOne(bool v) {
        Update(depth_clip_negative_one_to_one, v, DepthClipNegativeOneToOneBit);
    }
    void SetDepthClampEnabled(bool v) {
        Update(depth_clamp_enable, v, DepthClampEnableBit);
    }
    void SetPrimitiveTopology(vk::PrimitiveTopology v) {
        Update(primitive_topology, v, PrimitiveTopologyBit);
    }

private:
    enum Bit : u32 {
        ViewportsBit = 1u << 0,
        ScissorsBit = 1u << 1,
        DepthTestBit = 1u << 2,
        DepthWriteBit = 1u << 3,
        DepthCompareBit = 1u << 4,
        DepthBoundsTestBit = 1u << 5,
        DepthBoundsBit = 1u << 6,
        DepthBiasEnableBit = 1u << 7,
        DepthBiasBit = 1u << 8,
        StencilTestBit = 1u << 9,
        StencilFrontOpsBit = 1u << 10,
        StencilBackOpsBit = 1u << 11,
        StencilFrontRefBit = 1u << 12,
        StencilBackRefBit = 1u << 13,
        StencilFrontWriteBit = 1u << 14,
        StencilBackWriteBit = 1u << 15,
        StencilFrontCompareBit = 1u << 16,
        StencilBackCompareBit = 1u << 17,
        PrimitiveRestartBit = 1u << 18,
        RasterizerDiscardBit = 1u << 19,
        CullModeBit = 1u << 20,
        FrontFaceBit = 1u << 21,
        BlendConstantsBit = 1u << 22,
        ColorWriteMasksBit = 1u << 23,
        LineWidthBit = 1u << 24,
        FeedbackLoopBit = 1u << 25,
        DepthClipEnableBit = 1u << 26,
        DepthClipNegativeOneToOneBit = 1u << 27,
        DepthClampEnableBit = 1u << 28,
        PrimitiveTopologyBit = 1u << 29,
    };
    static constexpr u32 AllBits = (1u << 30) - 1;
    static constexpr u32 StencilParameters = StencilFrontOpsBit | StencilBackOpsBit |
                                             StencilFrontRefBit | StencilBackRefBit |
                                             StencilFrontWriteBit | StencilBackWriteBit |
                                             StencilFrontCompareBit | StencilBackCompareBit;

    /// Parameters of tests that are off: kept pending until the test is on.
    u32 Deferred() const noexcept {
        return (depth_test ? 0u : u32(DepthCompareBit)) |
               (depth_bounds_test ? 0u : u32(DepthBoundsBit)) |
               (depth_bias_enable ? 0u : u32(DepthBiasBit)) |
               (stencil_test ? 0u : u32(StencilParameters));
    }

    template <typename T>
    void Update(T& field, const T& value, Bit bit) {
        if (!(field == value)) {
            field = value;
            dirty |= bit;
        }
    }

public:
    /// BB_V2_SERIES_CENSUS: every value a draw reads from the dynamic state. Two draws with the same
    /// key can share one recorded state; any difference ends a series.
    [[nodiscard]] u64 SeriesKey() const {
        u64 h = 0x9E3779B97F4A7C15ull;
        const auto mix = [&h](u64 v) {
            h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            h *= 0xFF51AFD7ED558CCDull;
        };
        const auto mix_f = [&mix](float v) { mix(u64(std::bit_cast<u32>(v))); };
        for (const auto& v : viewports) {
            mix_f(v.x);
            mix_f(v.y);
            mix_f(v.width);
            mix_f(v.height);
            mix_f(v.minDepth);
            mix_f(v.maxDepth);
        }
        for (const auto& s : scissors) {
            mix(u64(u32(s.offset.x)));
            mix(u64(u32(s.offset.y)));
            mix(u64(s.extent.width));
            mix(u64(s.extent.height));
        }
        mix(u64(depth_test) | (u64(depth_write) << 1) | (u64(depth_bounds_test) << 2) |
            (u64(depth_bias_enable) << 3) | (u64(stencil_test) << 4) |
            (u64(primitive_restart) << 5) | (u64(rasterizer_discard) << 6) |
            (u64(feedback_loop) << 7));
        mix(u64(depth_compare));
        mix_f(depth_bounds[0]);
        mix_f(depth_bounds[1]);
        mix_f(depth_bias[0]);
        mix_f(depth_bias[1]);
        mix_f(depth_bias[2]);
        for (const auto& ops : stencil_ops) {
            mix(u64(ops.fail) | (u64(ops.pass) << 8) | (u64(ops.zfail) << 16) |
                (u64(ops.compare) << 24));
        }
        for (u32 i = 0; i < 2; ++i) {
            mix(stencil_reference[i]);
            mix(stencil_write_mask[i]);
            mix(stencil_compare_mask[i]);
        }
        mix(static_cast<u64>(static_cast<VkCullModeFlags>(cull_mode)));
        mix(u64(front_face));
        for (const float v : blend_constants) {
            mix_f(v);
        }
        for (const auto mask : color_write_masks) {
            mix(static_cast<u64>(static_cast<VkColorComponentFlags>(mask)));
        }
        mix_f(line_width);
        mix(u64(primitive_topology));
        return h;
    }

    const Scissors& CurrentScissors() const {
        return scissors;
    }
    const Viewports& CurrentViewports() const {
        return viewports;
    }

private:
    u32 dirty{0};
    float line_width{0.0f};
    Viewports viewports{};
    Scissors scissors{};
    vk::CompareOp depth_compare{};
    vk::CullModeFlags cull_mode{};
    vk::FrontFace front_face{};
    vk::PrimitiveTopology primitive_topology{vk::PrimitiveTopology::eTriangleList};
    std::array<float, 2> depth_bounds{};
    std::array<float, 3> depth_bias{}; ///< constant, clamp, slope
    std::array<float, 4> blend_constants{};
    ColorWriteMasks color_write_masks{};
    std::array<StencilOps, 2> stencil_ops{}; ///< front, back
    std::array<u32, 2> stencil_reference{};
    std::array<u32, 2> stencil_write_mask{};
    std::array<u32, 2> stencil_compare_mask{};
    bool depth_test{false};
    bool depth_write{false};
    bool depth_bounds_test{false};
    bool depth_bias_enable{false};
    bool stencil_test{false};
    bool primitive_restart{false};
    bool rasterizer_discard{false};
    bool feedback_loop{false};
    bool depth_clip_enable{false};
    bool depth_clip_negative_one_to_one{false};
    bool depth_clamp_enable{false};
};

} // namespace Vulkan
