// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <span>

#include "gnm_lib/bbport_gnm_ready.h"
#include "render/pass_record.h"
#include "render/pipeline_cache.h"
#include "render/ready_draw_pool.h"
#include "render/ready_key_shadow.h"
#include "render/shader_v2.h"
#include "shader/abi_v2/ready.h"

namespace Vulkan {

inline void ResetV2Selection(PipelineSelection& selection) {
    selection.graphics_key.v2_stages = 0;
    selection.v2_descriptors.fill(nullptr);
    selection.v2_motion.fill(nullptr);
    selection.v2_upscale.fill({});
    selection.v2_backing = {};
    selection.v2_mod_push = false;
    selection.v2_table_draw_id = false;
    selection.v2_elided_tcs_factors = 0;
    selection.v2_mod_params = {};
    selection.v2_ready_stage_states.fill(0);
    selection.v2_ready_gate_states.fill(0);
    selection.v2_ready_root_masks.fill(0);
    selection.v2_ready_cpu_root_masks.fill(0);
    selection.v2_ready_const_only_root_masks.fill(0);
    selection.v2_ready_root_bytes = {};
    selection.v2_ready_force_degamma.fill(false);
    selection.v2_ready_has_images = false;
    selection.v2_ready_scene_mip_bias = false;
    selection.ready_refusal = ShaderV2::ReadyRefusal::NotV2;
    selection.ready_refusal_stage = 0xFF;
    selection.ready_refusal_detail = 0;
}

inline void RecordReadyAttemptRefusal(PipelineSelection& selection, bool motion, bool indirect,
                                      bool has_injection) {
    if (motion && !ShaderV2::ReadyMotionWanted()) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::Motion;
    } else if (indirect && !ShaderV2::ReadyIndirectWanted()) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::Indirect;
    } else if (has_injection) {
        selection.ready_refusal = ShaderV2::ReadyRefusal::Injection;
    } else {
        selection.ready_refusal = ShaderV2::ReadyRefusal::RowTessellation;
    }
    selection.ready_refusal_stage = u32(Shader::SwStage::Vertex);
}

inline void RecordReadyModuleRefusal(PipelineSelection& selection, Shader::SwStage stage,
                                     ShaderV2::ReadyRefusal refusal, u64 module_key) {
    selection.ready_refusal = refusal;
    selection.ready_refusal_stage = u32(stage);
    selection.ready_refusal_detail =
        u8(ShaderV2::ReadyResourceDetailOf(ShaderV2::ModuleRefusal(module_key)));
}

inline void BindV2StageModule(PipelineSelection& selection, u32 slot, const V2ProgramModule& mod,
                              u64 mod_key, u64 old_hash, bool ready, bool copy_nested_srts) {
    selection.modules[slot] = mod.module;
    selection.graphics_key.stage_hashes[slot] = mod_key;
    selection.v2_backing[slot] = old_hash;
    selection.v2_descriptors[slot] = &mod.descriptors;
    selection.v2_motion[slot] = &mod.motion;
    selection.v2_upscale[slot] = mod.upscale;
    if (ready) {
        selection.v2_ready_stage_states[slot] = mod.stage_state;
        selection.v2_ready_root_masks[slot] = mod.ready_root_mask;
        selection.v2_ready_cpu_root_masks[slot] = mod.ready_cpu_root_mask;
        selection.v2_ready_const_only_root_masks[slot] = mod.ready_const_only_root_mask;
        selection.v2_ready_root_bytes[slot] = mod.ready_root_bytes;
        if (copy_nested_srts) {
            selection.v2_ready_nested_srts[slot] = mod.ready_nested_srts;
        }
        selection.v2_ready_force_degamma[slot] = mod.ready_force_degamma;
        selection.v2_ready_has_images |= !mod.ready_resources.empty();
    }
}

struct ChosenStagePublishItem {
    u32 stage = 0;
    const V2ProgramModule* mod = nullptr;
    u64 state = 0;
    u64 pgm_addr = 0;
    bool pulled = false;
};

inline void PublishChosenV2Stages(const PipelineSelection& selection, bool has_ps,
                                  u32 extra_conditions,
                                  std::span<const ChosenStagePublishItem> items, bool ready,
                                  bool table_pair, bool mod_push) {
    if (selection.worker != nullptr ||
        (!ReadyKeyShadow::Enabled() && !ReadyDrawPool::Enabled() && !PassRecord::Enabled())) {
        return;
    }
    const auto& chosen = selection.graphics_key;
    const u32 conditions = (u32(chosen.prim_type) & 0x1Fu) |
                           (has_ps ? BbGnmReady::kChosenHasPs : 0u) |
                           (selection.indirect ? BbGnmReady::kChosenIndirect : 0u) |
                           (selection.motion ? BbGnmReady::kChosenMotion : 0u) | extra_conditions;
    for (const auto& item : items) {
        if (chosen.stage_hashes[item.stage] == 0) {
            continue;
        }
        u32 flags = 0;
        u32 bits = 0;
        if (item.mod != nullptr) {
            bits |= 1u << item.stage;
            if (item.mod->ready) {
                flags |= BbGnmReady::kStageReady;
            }
            if (item.mod->table) {
                flags |= BbGnmReady::kStageTable;
            }
            if (item.pulled) {
                flags |= BbGnmReady::kStageVertexPulled;
            }
            if (item.mod->uses_flat_ud) {
                flags |= BbGnmReady::kStageFlatUd;
                bits |= Shader::AbiV2::FlatStageBit(item.stage);
            }
        }
        if (ready) {
            bits |= Shader::AbiV2::ReadyStageBit;
        }
        if (ready && item.pulled) {
            bits |= Shader::AbiV2::VertexPullStageBit;
        }
        if (table_pair) {
            bits |= Shader::AbiV2::TableStageBit;
        }
        if (mod_push) {
            bits |= Shader::AbiV2::ModPushStageBit;
        }
        const Shader::Info* info = selection.infos[item.stage];
        BbGnmReady::ChosenStageInfo stage_info{
            .pgm_addr = item.pgm_addr,
            .pgm_hash = info != nullptr ? info->pgm_hash : 0,
            .stage_state = item.mod != nullptr ? item.mod->stage_state : item.state,
            .stage_hash = u64(chosen.stage_hashes[item.stage]),
            .sw_stage = item.stage,
            .flags = flags,
            .v2_bits = bits,
            .conditions = conditions,
            .valid = true,
        };
        BbGnmReady::PublishChosenStage(stage_info);
    }
}

} // namespace Vulkan
