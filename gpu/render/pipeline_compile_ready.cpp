// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_cache.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include "shim/bb_env.h"
#include "common/game_profile_file.h"
#include "cp/command_processor.h"
#include "gcn/regs.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "bine/frontend.h"
#include "render/pipeline_store.h"
#include "render/v2_float_modes.h"
#include "render/v2_ready.h"
#include "render/v2_ready_census.h"
#include "render/v2_ready_gate.h"
#include "render/v2_vertex_pull.h"
#include "render/shader_v2.h"
#include "common/hash.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/runtime_info.h"
#include "shader/v2/spirv/spirv.h"

namespace Vulkan {
namespace {

[[nodiscard]] u64 DisplayLutProgramHash() noexcept {
    static const u64 hash = [] {
        if (const char* env = bb_env("BB_DISPLAY_LUT_HASH"); env && *env) {
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(env, &end, 0);
            if (end != env) {
                return static_cast<u64>(parsed);
            }
        }
        u64 alias_hash = 0;
        if (BineKnowledge::ResolveShaderAlias("display_lut", "ps", alias_hash)) {
            return alias_hash;
        }
        return u64{0};
    }();
    return hash;
}

[[nodiscard]] BineReadyDescriptorBinding ToBineDescriptor(
    const ShaderV2::DescriptorBinding& d) noexcept {
    BineReadyDescriptorBinding out{};
    out.kind = static_cast<uint8_t>(d.kind);
    out.dwords = d.dwords;
    out.usage = d.usage;
    out.slot = 0;
    out.binding = d.binding;
    out.table_mask = d.table_mask;
    out.nested_mask = d.nested_mask;
    out.sampler_edits = d.sampler_edits;
    for (size_t i = 0; i < 8; ++i) {
        out.source[i] = d.source[i];
        out.table_offset[i] = d.table_offset[i];
        out.ptr_offset[i] = d.ptr_offset[i];
        out.immediate[i] = d.immediate[i];
    }
    out.apply_scene_mip_bias = d.apply_scene_mip_bias ? 1u : 0u;
    return out;
}

[[nodiscard]] BineReadyResourceSlot ToBineResourceSlot(
    const ShaderV2::ReadyResourceSlot& s) noexcept {
    BineReadyResourceSlot out{};
    out.binding = ToBineDescriptor(s.binding);
    out.plan_slot = s.plan_slot;
    out.ordinal = s.ordinal;
    out.expected_spec_key = s.expected_spec_key;
    out.bindless_kind = s.bindless_kind;
    out.is_depth = s.is_depth ? 1u : 0u;
    return out;
}
ShaderV2::ReadyRefusal RefusalFromText(std::string_view text) noexcept {
    if (text.starts_with("ready_mode")) return ShaderV2::ReadyRefusal::ReadyMode;
    if (text.starts_with("ready_resource")) return ShaderV2::ReadyRefusal::ReadyResource;
    if (text.starts_with("ready_memory")) return ShaderV2::ReadyRefusal::ReadyMemory;
    if (text.starts_with("ready_dynamic")) return ShaderV2::ReadyRefusal::ReadyDynamic;
    if (text.starts_with("ready_sharp_source")) return ShaderV2::ReadyRefusal::ReadySharpSource;
    if (text == "invalid" || text.starts_with("invalid:")) return ShaderV2::ReadyRefusal::Invalid;
    if (text.empty()) return ShaderV2::ReadyRefusal::NoModule;
    return ShaderV2::ReadyRefusal::ModuleOther;
}
} // namespace

void PipelineCache::PublishPairReady(bool ready) {
    BbGnmReady::PublishPairReady(ready);
}

const V2ProgramModule* PipelineCache::ReadyModule(const Shader::Info& info,
    std::span<const u32> code, u64 state, const GcnV2::Spirv::VertexStageInfo* vertex,
    const GcnV2::Spirv::FragmentStageInfo* fragment,
    const GcnV2::Spirv::FloatModes& modes, bool worker, u64& key,
    ShaderV2::ReadyRefusal* out_reason, bool pulled,
    const GcnV2::Spirv::TessellationInfo* tess,
    const GcnV2::Spirv::GeometryInfo* geometry, bool multistage) {
    if (out_reason != nullptr) {
        *out_reason = ShaderV2::ReadyRefusal::None;
    }
    const bool multistage_unavailable =
        multistage && (!ShaderV2::ReadyGeomTessWanted() || !V2Ready::FlatRootsUsable());
    const u64 display_lut_hash = DisplayLutProgramHash();
    // The compact layout carries draw data. On a noncompact layout use the ordinary
    // V2 module and its per-draw storage descriptor.
    const bool no_clip_row = vertex != nullptr && vertex->dynamic_user_clip_planes &&
                             !V2Ready::GpuFlatPrepUsable();
    if (no_clip_row || suppress_ready_ || !V2Ready::Available() || multistage_unavailable ||
        !ShaderV2::Allowed(info.pgm_hash) ||
        (display_lut_hash != 0 && info.pgm_hash == display_lut_hash)) {
        if (out_reason != nullptr) {
            *out_reason = (!V2Ready::Available() || multistage_unavailable || no_clip_row)
                            ? ShaderV2::ReadyRefusal::ReadyUnavailable
                        : !ShaderV2::Allowed(info.pgm_hash) ? ShaderV2::ReadyRefusal::NotAllowed
                                                            : ShaderV2::ReadyRefusal::KnownBad;
        }
        if (!worker && !suppress_ready_) {
            V2ReadyCensus::NoteProgram(info.pgm_base, info.pgm_hash, u32(info.sw_stage),
                (!V2Ready::Available() || multistage_unavailable)
                    ? V2ReadyCensus::ProgramStatus::Unavailable
                : !ShaderV2::Allowed(info.pgm_hash) ? V2ReadyCensus::ProgramStatus::NotAllowed
                                                    : V2ReadyCensus::ProgramStatus::KnownBad,
                {});
        }
        return nullptr;
    }
    const u32 eff_mrt =
        u32(info.mrt_mask) |
        (fragment != nullptr && fragment->motion_vectors ? (1u << Shader::MotionVectors::Output)
                                                         : 0u);
    const bool stage_scene_mip_bias =
        info.sw_stage == Shader::SwStage::Fragment && std::popcount(eff_mrt & 0xffu) >= 5 &&
        ShaderV2::ReadyMipBiasWanted() &&
        (ShaderV2::ReadyUnifiedMipBiasWanted() || V2Ready::SceneMipBiasActive());
    // BB_V2_READY_PULL_FLAT_ONLY: the pulled module (the recorder's draws) gets the flat-read
    // form without forcing it on the inline hardware-fetch modules. The bit is module content,
    // so the stage state and the compiled module always agree.
    const bool flat_only =
        ShaderV2::ReadyFlatOnlyWanted() || (pulled && ShaderV2::ReadyPullFlatOnlyWanted());
    state = V2Ready::StageState(state, profile.sparse_page_shift, ShaderV2::ReadyImagesWanted(),
                                ShaderV2::ReadyVerifyWanted(), stage_scene_mip_bias, multistage,
                                flat_only);
    key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(info.pgm_hash, u32(info.sw_stage), state));
    if (!worker) CompileV2Module(info, code, state, vertex, fragment, modes,
        nullptr, false, false, tess, geometry, multistage, true, pulled);
    const auto* module = FindV2ModuleByKey(key);
    if (!module || !module->ready) {
        if (out_reason != nullptr) {
            *out_reason = RefusalFromText(ShaderV2::ModuleRefusal(key));
        }
        if (!worker) {
            V2ReadyCensus::NoteProgram(info.pgm_base, info.pgm_hash, u32(info.sw_stage),
                                       V2ReadyCensus::ProgramStatus::Refused,
                                       ShaderV2::ModuleRefusal(key));
        }
        return nullptr;
    }
    // BB_GNM_READY_CAPTURE_KEY / BB_V2_READY_DRAW_POOL: the admission looks published stages up
    // by the program address of the draw's registers (ReadStageHeader). The pipeline's
    // Shader::Info base can lag the register (the same program reused at another address), so the
    // publication names the register address whenever the program there is this stage's.
    VAddr publish_addr = info.pgm_base;
    if (!worker && liverpool != nullptr) {
        const auto* pgm = liverpool->regs.ProgramForStage(u32(info.hw_stage));
        const u32* code = pgm != nullptr ? pgm->Address<const u32*>() : nullptr;
        if (code != nullptr) {
            const Gcn::BinaryInfo* header = Gcn::DirectBinaryInfo(code);
            if (header != nullptr && header->shader_hash == info.pgm_hash) {
                publish_addr = reinterpret_cast<VAddr>(code);
            }
        }
    }
    const auto gate = [&](ShaderV2::ReadyRefusal reason, std::string_view text) {
        if (out_reason != nullptr) {
            *out_reason = reason;
        }
        if (!worker) {
            V2ReadyCensus::NoteProgram(info.pgm_base, info.pgm_hash, u32(info.sw_stage),
                                       V2ReadyCensus::ProgramStatus::GateRefused, text);
        }
        return nullptr;
    };
    const u16 ce_mask =
        V2Ready::NonReadyAdmitWanted() ? module->ready_cpu_root_mask : module->ready_root_mask;
    if (V2Ready::StageTouchesCe(ce_mask, info.UserData(), module->ready_root_bytes)) {
        if (!worker) V2Ready::NoteReadySelection(false, "ce");
        return gate(ShaderV2::ReadyRefusal::GateCe, "ce_touches");
    }
    if (!V2Ready::StageRootsBacked(module->ready_root_mask, info.UserData(),
                                   module->ready_root_bytes) ||
        !V2Ready::StageInlineBuffersBacked(module->descriptors, info.UserData())) {
        if (!worker) V2Ready::NoteReadySelection(false, "unbacked");
        return gate(ShaderV2::ReadyRefusal::GateUnbacked, "unbacked");
    }
    // The stage passed the module gates: publish this exact variant (the pulled one only when it
    // is the one ReadyVertexModule will take). Before the admission gate below, because the
    // admission of the next submission is what lets an image-bearing module through it; a
    // variant rejected above is never published, so the record cannot name what stage B refuses.
    // The selection runs again for every draw of the module: when the table already holds this
    // exact variant (same address, module hash and state, MRT mask), republishing it would write
    // the same words, so the fetch parse, the resource copy and the publish lock are skipped.
    const bool publish =
        !worker && publish_addr != 0 &&
        !BbGnmReady::ReadyStagePublished(publish_addr, u32(info.sw_stage), info.pgm_hash, state,
                                         eff_mrt);
    if (publish) {
        // What the pipeline key names besides (hash, state): the module flags, the fragment
        // stage's exports, and the vertex fetch attributes the admission resolves into a
        // ReadyFetchSpec. Parsed here, on the GPU thread, from the draw's own Program::info; the
        // record reads only this immutable publication.
        BbGnmReady::FetchSpecDesc fetch{};
        if (info.sw_stage == Shader::SwStage::Vertex) {
            if (const auto* data = Shader::Gcn::ParseFetchShaderRef(info)) {
                fetch.has_fetch = true;
                fetch.size = data->size;
                fetch.vertex_offset_sgpr = data->vertex_offset_sgpr;
                fetch.instance_offset_sgpr = data->instance_offset_sgpr;
                fetch.count =
                    u32(std::min<size_t>(data->attributes.size(), fetch.attributes.size()));
                for (u32 i = 0; i < fetch.count; ++i) {
                    const auto& attr = data->attributes[i];
                    fetch.attributes[i] = {
                        .semantic = attr.semantic,
                        .dest_vgpr = attr.dest_vgpr,
                        .num_elements = attr.num_elements,
                        .sgpr_base = attr.sgpr_base,
                        .dword_offset = attr.dword_offset,
                        .instance_data = attr.instance_data,
                        .inst_offset = attr.inst_offset,
                        .data_format = attr.data_format,
                        .num_format = attr.num_format,
                        .inline_ud = attr.sgpr_base == Shader::IR::NumScalarRegs,
                    };
                }
            }
        }
        // The motion variant of a vertex program names the V#s whose size says whether a draw of
        // it wants object motion (the admission resolves them from the draw's user data).
        const bool motion_variant = vertex != nullptr && vertex->motion_vectors;
        std::vector<BineReadyDescriptorBinding> vertex_sharps;
        if (motion_variant && info.sw_stage == Shader::SwStage::Vertex) {
            for (const auto& descriptor : module->descriptors) {
                if (descriptor.kind == ShaderV2::DescriptorKind::StorageBuffer) {
                    vertex_sharps.push_back(ToBineDescriptor(descriptor));
                }
            }
        }
        std::vector<BineReadyResourceSlot> abi_resources;
        abi_resources.reserve(module->ready_resources.size());
        for (const auto& r : module->ready_resources) {
            abi_resources.push_back(ToBineResourceSlot(r));
        }
        const bool published_new = BbGnmReady::PublishReadyStage({
            .pgm_addr = publish_addr,
            .pgm_hash = info.pgm_hash,
            .sw_stage = u32(info.sw_stage),
            .stage_state = state,
            .root_ptr_mask = module->ready_root_mask,
            .cpu_root_ptr_mask = module->ready_cpu_root_mask,
            .root_read_bytes = module->ready_root_bytes,
            .sharp_ud_mask = module->ready_sharp_ud_mask,
            .force_degamma = module->ready_force_degamma,
            .uses_scene_mip_bias = module->ready_scene_mip_bias,
            .has_images = !module->ready_resources.empty(),
            .ready = true,
            .flags = BbGnmReady::kStageReady |
                     (module->uses_flat_ud ? BbGnmReady::kStageFlatUd : 0u) |
                     (module->table ? BbGnmReady::kStageTable : 0u) |
                     (pulled ? BbGnmReady::kStageVertexPulled : 0u) |
                     (((vertex != nullptr && vertex->motion_vectors) ||
                       (fragment != nullptr && fragment->motion_vectors))
                          ? BbGnmReady::kStageMotion
                          : 0u),
            .mrt_mask = eff_mrt,
            .fetch = fetch,
            .resources = abi_resources,
            .vertex_sharps = vertex_sharps,
            .vertex_sharps_known = motion_variant && info.sw_stage == Shader::SwStage::Vertex,
        });
        // A genuinely new variant (a republish of one the table already holds is not): a plain
        // pipeline remembered before it may now find the admission open (pipeline_plain_upgrade.h).
        if (published_new) {
            NoteReadyStagePublished(info.pgm_hash, u32(info.sw_stage));
        }
    }
    if (!worker) {
        sel.v2_ready_gate_states[u32(info.sw_stage)] = state;
    }
    if (!module->ready_resources.empty() &&
        !BbGnmReady::IsStageAdmitted(u32(info.sw_stage), info.pgm_hash, state)) {
        if (!worker) V2Ready::NoteReadySelection(false, "gnm_unadmitted");
        return gate(ShaderV2::ReadyRefusal::GateGnm, "gnm_unadmitted");
    }
    if (!worker) {
        V2ReadyCensus::NoteProgram(info.pgm_base, info.pgm_hash, u32(info.sw_stage),
            module->ready_resources.empty()
                ? V2ReadyCensus::ProgramStatus::PublishedImageless
                : V2ReadyCensus::ProgramStatus::PublishedWithImages,
            {});
    }
    return module;
}

const V2ProgramModule* PipelineCache::ReadyVertexModule(const Shader::Info& info,
    std::span<const u32> code, u64 state, const GcnV2::Spirv::VertexStageInfo& vertex,
    const GcnV2::Spirv::FloatModes& modes, bool worker, u64& key, bool& pulled,
    ShaderV2::ReadyRefusal* out_reason) {
    pulled = false;
    GcnV2::Spirv::VertexStageInfo pulled_state;
    if (V2VertexPull::MakePulled(info, vertex, pulled_state)) {
        // Keyed under the plain state too unless unified formats are active without typed pull:
        // then the pulled module does not depend on runtime V# formats, so we omit vertex.attributes.
        u64 pulled_hash = 0;
        if (ShaderV2::ReadyUnifiedFormatsActive() && !ShaderV2::ReadyTypedPullWanted() &&
            !ShaderV2::ReadyPullDstSelWanted()) {
            pulled_hash = ShaderV2::VertexStageHash(pulled_state);
            pulled_hash ^= profile.needs_buffer_offsets ? (1ull << 63) : 0ull;
            pulled_hash = HashCombine(pulled_hash, ShaderV2::FloatModesHash(modes));
            pulled_hash = HashCombine(pulled_hash, u64(info.buffers.size()));
            pulled_hash = HashCombine(pulled_hash, 0ull);
            pulled_hash = HashCombine(
                pulled_hash, u64(ShaderV2::EffectiveSubgroupSize(info, code, profile)));
        } else {
            pulled_hash = HashCombine(state, ShaderV2::VertexStageHash(pulled_state));
        }
        ShaderV2::ReadyRefusal pulled_refusal = ShaderV2::ReadyRefusal::Unknown;
        if (const auto* module = ReadyModule(info, code, pulled_hash, &pulled_state, nullptr,
                                             modes, worker, key, &pulled_refusal, true)) {
            if (out_reason != nullptr) {
                *out_reason = pulled_refusal;
            }
            pulled = true;
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 4) {
                std::printf("V2 vertex pull: program %#llx, %zu attributes pulled\n",
                            (unsigned long long)info.pgm_hash, pulled_state.pulled.size());
            }
            return module;
        }
        // The pulled variant passed every module/memory gate and published itself under
        // pulled_hash, only waiting for a submission admission: keep its published gate state for
        // PlainUpgradeAdmissionOpen instead of double-publishing an unpulled variant too.
        if (pulled_refusal == ShaderV2::ReadyRefusal::GateGnm) {
            if (out_reason != nullptr) {
                *out_reason = pulled_refusal;
            }
            return nullptr;
        }
    }
    return ReadyModule(info, code, state, &vertex, nullptr, modes, worker, key, out_reason);
}
} // namespace Vulkan
