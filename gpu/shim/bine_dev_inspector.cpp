// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "bine_dev_inspector.h"

#include <cstring>
#include <mutex>
#include <unordered_map>

#include "shader/v2/inject.h"
#include "shader/v2/plan/motion_plan.h"
#include "shader/v2/plan/upscale_hints.h"

namespace BineDev {

namespace {

using GcnV2::Plan::CameraLayout;
using GcnV2::Plan::PsMaterialClass;
using GcnV2::Plan::VsRole;

// The public numbers are the translator's enum values: a reorder there must be a visible break.
static_assert(BINE_VS_ROLE_UNKNOWN == u32(VsRole::Unknown) &&
              BINE_VS_ROLE_SCENE3D == u32(VsRole::Scene3D) &&
              BINE_VS_ROLE_SKYBOX == u32(VsRole::Skybox) &&
              BINE_VS_ROLE_FULLSCREEN == u32(VsRole::FullscreenPass) &&
              BINE_VS_ROLE_UI2D == u32(VsRole::Ui2D));
static_assert(BINE_PS_ROLE_OPAQUE == u32(PsMaterialClass::Opaque) &&
              BINE_PS_ROLE_ALPHA_TEST == u32(PsMaterialClass::AlphaTest) &&
              BINE_PS_ROLE_TRANSLUCENT == u32(PsMaterialClass::TranslucentOrRefractive));
static_assert(BINE_CAMERA_NONE == u32(CameraLayout::None) &&
              BINE_CAMERA_VIEW3X4_PROJECTION4X4 == u32(CameraLayout::View3x4Projection4x4) &&
              BINE_CAMERA_VIEW_PROJECTION4X4 == u32(CameraLayout::ViewProjection4x4));

/// A frame names a few thousand programs at most; a runaway producer must not grow without bound.
constexpr size_t MaxPairs = 1u << 16;

struct PairHash {
    size_t operator()(const std::pair<u64, u64>& key) const noexcept {
        return size_t(key.first * 0x9e3779b97f4a7c15ull ^ (key.second + 0x7f4a7c15ull));
    }
};

std::mutex mutex;
std::unordered_map<std::pair<u64, u64>, BineDrawSemanticInfo, PairHash> pairs;

} // namespace

BineDrawSemanticInfo MakeInfo(const PipelinePlans& plans) {
    BineDrawSemanticInfo info{};
    info.struct_size = static_cast<uint32_t>(sizeof(BineDrawSemanticInfo));
    info.abi_version = BINE_DEV_INSPECTOR_ABI_VERSION;
    info.vs_hash = plans.vs_hash;
    info.ps_hash = plans.ps_hash;
    if (plans.vs_hints != nullptr) {
        info.vs_role = u8(plans.vs_hints->vs_role);
    }
    if (plans.ps_hints != nullptr) {
        info.ps_role = u8(plans.ps_hints->ps_class);
        info.surface_uv_sampler_mask = u32(plans.ps_hints->sampler_surface_mask[0]);
    }
    if (plans.vs_motion != nullptr) {
        info.camera_layout = u8(plans.vs_motion->camera_layout);
        info.has_bone_palette = plans.vs_motion->has_bone_palette ? 1u : 0u;
        info.has_instance_matrix = plans.vs_motion->has_instance_matrix ? 1u : 0u;
        info.has_procedural_vertex_offset =
            plans.vs_motion->has_procedural_vertex_offset ? 1u : 0u;
    }
    info.num_descriptors = plans.num_descriptors;
    return info;
}

void NotePipeline(const PipelinePlans& plans) {
    if (plans.vs_hints == nullptr) {
        return;
    }
    const BineDrawSemanticInfo info = MakeInfo(plans);
    std::lock_guard lock{mutex};
    if (pairs.size() >= MaxPairs && !pairs.contains({plans.vs_hash, plans.ps_hash})) {
        return;
    }
    pairs[{plans.vs_hash, plans.ps_hash}] = info;
}

void Reset() {
    std::lock_guard lock{mutex};
    pairs.clear();
}

std::string Badges(const BineDrawSemanticInfo& info) {
    std::string out;
    const auto add = [&](const char* badge) {
        if (!out.empty()) {
            out += ' ';
        }
        out += badge;
    };
    switch (info.vs_role) {
    case BINE_VS_ROLE_SCENE3D:
        add("[Scene3D]");
        break;
    case BINE_VS_ROLE_SKYBOX:
        add("[Skybox]");
        break;
    case BINE_VS_ROLE_FULLSCREEN:
        add("[Fullscreen]");
        break;
    case BINE_VS_ROLE_UI2D:
        add("[UI2D]");
        break;
    default:
        break;
    }
    if (info.camera_layout == BINE_CAMERA_VIEW_PROJECTION4X4) {
        add("[Camera: VP4x4]");
    } else if (info.camera_layout == BINE_CAMERA_VIEW3X4_PROJECTION4X4) {
        add("[Camera: V3x4+P4x4]");
    }
    if (info.has_bone_palette) {
        add("[Skinned]");
    }
    if (info.has_instance_matrix) {
        add("[Instanced]");
    }
    if (info.has_procedural_vertex_offset) {
        add("[Procedural VS]");
    }
    if (info.ps_role == BINE_PS_ROLE_ALPHA_TEST) {
        add("[AlphaTest]");
    } else if (info.ps_role == BINE_PS_ROLE_TRANSLUCENT) {
        add("[Translucent]");
    }
    if (info.surface_uv_sampler_mask != 0) {
        add("[SurfaceUV]");
    }
    return out;
}

} // namespace BineDev

extern "C" {

bool BineQueryDrawSemantics(uint64_t vs_hash, uint64_t ps_hash, BineDrawSemanticInfo* out) {
    if (out == nullptr) {
        return false;
    }
    {
        std::lock_guard lock{BineDev::mutex};
        const auto it = BineDev::pairs.find({vs_hash, ps_hash});
        if (it != BineDev::pairs.end()) {
            *out = it->second;
            return true;
        }
    }
    *out = {};
    out->struct_size = static_cast<uint32_t>(sizeof(BineDrawSemanticInfo));
    out->abi_version = BINE_DEV_INSPECTOR_ABI_VERSION;
    out->vs_hash = vs_hash;
    out->ps_hash = ps_hash;
    return false;
}

size_t BineFormatDrawBadges(const BineDrawSemanticInfo* info, char* out, size_t cap) {
    const std::string text = info != nullptr ? BineDev::Badges(*info) : std::string{};
    if (out != nullptr && cap != 0) {
        const size_t count = text.size() < cap - 1 ? text.size() : cap - 1;
        std::memcpy(out, text.data(), count);
        out[count] = '\0';
    }
    return text.size();
}

void BineInjectSetParam(uint32_t index, float x, float y, float z, float w) {
    GcnV2::Inject::SetLiveParam(index, {x, y, z, w});
}

void BineInjectClearParams(void) {
    GcnV2::Inject::ClearLiveParams();
}
}
