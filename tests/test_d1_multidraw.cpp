// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <spirv/unified1/spirv.hpp11>
#if __has_include(<spirv-tools/libspirv.h>)
#include <spirv-tools/libspirv.h>
#define BINE_HAVE_SPIRV_TOOLS_C_API 1
#else
#define BINE_HAVE_SPIRV_TOOLS_C_API 0
#endif

#include "platform/ps4_core_api.h"
#include "render/game_vk_recorder.h"
#include "render/pipeline.h"
#include "render/v2_ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/runtime_info.h"
#include "shader/v2/decode/gcn_cfg_adapter.h"
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/decode/isa.h"
#include "shader/v2/ir/build.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/ps4_core_proxy.h"
#include "shader/v2/spirv/spirv.h"
#include "shim/bb_env.h"

namespace {

using Vulkan::GameVkDirect::MultiDrawCoalescer;
using GcnInst = GcnV2::Inst;

struct RecordedCmd {
    enum class Kind : u8 {
        PushDrawId,
        DrawIndexed,
        Draw,
        DrawMultiIndexed,
        DrawMulti,
        BindPipeline,
        BindIndexBuffer,
        PushPassConstants,
        SetDynamicState,
        BeginQuery,
        EndQuery,
        DrawIndirect,
    };

    Kind kind = Kind::Draw;
    u32 offset = 0;
    u32 row_id = 0;
    u32 draw_count = 0;
    u32 instances = 0;
    u32 first_instance = 0;
    u32 aux_u32 = 0;
    std::vector<vk::MultiDrawIndexedInfoEXT> indexed_infos{};
    std::vector<vk::MultiDrawInfoEXT> direct_infos{};
};

struct MockMultiDrawSink {
    std::vector<RecordedCmd>* log = nullptr;

    void PushDrawId(vk::PipelineLayout, u32 offset, u32 row_id) const {
        RecordedCmd cmd{};
        cmd.kind = RecordedCmd::Kind::PushDrawId;
        cmd.offset = offset;
        cmd.row_id = row_id;
        log->push_back(std::move(cmd));
    }

    void DrawIndexed(u32 index_count, u32 instance_count, u32 first_index, s32 vertex_offset,
                     u32 first_instance) const {
        RecordedCmd cmd{};
        cmd.kind = RecordedCmd::Kind::DrawIndexed;
        cmd.draw_count = 1u;
        cmd.instances = instance_count;
        cmd.first_instance = first_instance;
        vk::MultiDrawIndexedInfoEXT info{};
        info.firstIndex = first_index;
        info.indexCount = index_count;
        info.vertexOffset = vertex_offset;
        cmd.indexed_infos.push_back(info);
        log->push_back(std::move(cmd));
    }

    void Draw(u32 vertex_count, u32 instance_count, u32 first_vertex, u32 first_instance) const {
        RecordedCmd cmd{};
        cmd.kind = RecordedCmd::Kind::Draw;
        cmd.draw_count = 1u;
        cmd.instances = instance_count;
        cmd.first_instance = first_instance;
        vk::MultiDrawInfoEXT info{};
        info.firstVertex = first_vertex;
        info.vertexCount = vertex_count;
        cmd.direct_infos.push_back(info);
        log->push_back(std::move(cmd));
    }

    void DrawMultiIndexed(u32 draw_count, const vk::MultiDrawIndexedInfoEXT* infos,
                          u32 instance_count, u32 first_instance) const {
        RecordedCmd cmd{};
        cmd.kind = RecordedCmd::Kind::DrawMultiIndexed;
        cmd.draw_count = draw_count;
        cmd.instances = instance_count;
        cmd.first_instance = first_instance;
        cmd.indexed_infos.assign(infos, infos + draw_count);
        log->push_back(std::move(cmd));
    }

    void DrawMulti(u32 draw_count, const vk::MultiDrawInfoEXT* infos, u32 instance_count,
                   u32 first_instance) const {
        RecordedCmd cmd{};
        cmd.kind = RecordedCmd::Kind::DrawMulti;
        cmd.draw_count = draw_count;
        cmd.instances = instance_count;
        cmd.first_instance = first_instance;
        cmd.direct_infos.assign(infos, infos + draw_count);
        log->push_back(std::move(cmd));
    }
};

template <typename HandleT>
HandleT FakeVkHandle(uintptr_t raw) noexcept {
    using NativeT = typename HandleT::CType;
    return HandleT{reinterpret_cast<NativeT>(raw)};
}

void ValidateSpirvVulkan13(const std::vector<u32>& words, const char* label) {
    assert(words.size() > 5u);
    assert(words[0] == 0x07230203u);
#if BINE_HAVE_SPIRV_TOOLS_C_API
    spv_context ctx = spvContextCreate(SPV_ENV_VULKAN_1_3);
    assert(ctx != nullptr);
    spv_diagnostic diag = nullptr;
    const spv_result_t res = spvValidateBinary(ctx, words.data(), words.size(), &diag);
    if (res != SPV_SUCCESS) {
        std::fprintf(stderr, "SPIR-V validation failed for %s: %s\n", label,
                     (diag != nullptr && diag->error != nullptr) ? diag->error : "unknown");
    }
    if (diag != nullptr) {
        spvDiagnosticDestroy(diag);
    }
    spvContextDestroy(ctx);
    assert(res == SPV_SUCCESS);
#else
    (void)label;
#endif
}

struct ParsedSpirvModuleInfo {
    u32 color_specs = 0;
    bool has_draw_params_cap = false;
    bool has_draw_index_builtin = false;
    bool has_loc29_in = false;
    bool has_loc29_out = false;
    bool has_flat_on_in29 = false;
    bool has_flat_on_out29 = false;
    bool in29_in_entrypoint = false;
    bool out29_in_entrypoint = false;
    bool has_broadcast_first = false;
    u32 stores_to_out29 = 0;
    u32 loads_from_in29 = 0;
};

ParsedSpirvModuleInfo InspectSpirvModule(const std::vector<u32>& words) {
    ParsedSpirvModuleInfo out{};
    std::vector<u32> ep_vars;
    std::vector<std::pair<u32, u32>> loc_vars;
    std::vector<u32> flat_vars;
    std::vector<std::pair<u32, u32>> var_sc;
    std::vector<u32> stored_ptrs;
    std::vector<u32> loaded_ptrs;

    std::size_t i = 5u;
    while (i < words.size()) {
        const u32 wc = words[i] >> 16;
        const u32 op = words[i] & 0xFFFFu;
        assert(wc >= 1u && i + wc <= words.size());
        if (op == static_cast<u32>(spv::Op::OpCapability) && wc >= 2u) {
            if (words[i + 1u] == static_cast<u32>(spv::Capability::DrawParameters)) {
                out.has_draw_params_cap = true;
            }
        } else if (op == static_cast<u32>(spv::Op::OpEntryPoint)) {
            std::size_t name_idx = i + 3u;
            while (name_idx < i + wc) {
                const u32 w = words[name_idx++];
                if ((w & 0xFFu) == 0u || (w & 0xFF00u) == 0u || (w & 0xFF0000u) == 0u ||
                    (w & 0xFF000000u) == 0u) {
                    break;
                }
            }
            for (std::size_t k = name_idx; k < i + wc; ++k) {
                ep_vars.push_back(words[k]);
            }
        } else if (op == static_cast<u32>(spv::Op::OpDecorate) && wc >= 3u) {
            const u32 target = words[i + 1u];
            const u32 dec = words[i + 2u];
            if (dec == static_cast<u32>(spv::Decoration::SpecId) && wc == 4u &&
                words[i + 3u] < 56u) {
                ++out.color_specs;
            }
            if (dec == static_cast<u32>(spv::Decoration::Location) && wc >= 4u) {
                loc_vars.emplace_back(target, words[i + 3u]);
            } else if (dec == static_cast<u32>(spv::Decoration::Flat)) {
                flat_vars.push_back(target);
            } else if (dec == static_cast<u32>(spv::Decoration::BuiltIn) && wc >= 4u &&
                       words[i + 3u] == static_cast<u32>(spv::BuiltIn::DrawIndex)) {
                out.has_draw_index_builtin = true;
            }
        } else if (op == static_cast<u32>(spv::Op::OpVariable) && wc >= 4u) {
            var_sc.emplace_back(words[i + 2u], words[i + 3u]);
        } else if (op == static_cast<u32>(spv::Op::OpStore) && wc >= 3u) {
            stored_ptrs.push_back(words[i + 1u]);
        } else if (op == static_cast<u32>(spv::Op::OpLoad) && wc >= 4u) {
            loaded_ptrs.push_back(words[i + 3u]);
        } else if (op == static_cast<u32>(spv::Op::OpGroupNonUniformBroadcastFirst)) {
            out.has_broadcast_first = true;
        }
        i += wc;
    }

    const auto has_id = [](const std::vector<u32>& v, u32 id) {
        return std::find(v.begin(), v.end(), id) != v.end();
    };
    const auto count_id = [](const std::vector<u32>& v, u32 id) -> u32 {
        u32 n = 0;
        for (const u32 x : v) {
            if (x == id) {
                ++n;
            }
        }
        return n;
    };
    const auto sc_of = [&](u32 id) -> u32 {
        for (const auto& [vid, sc] : var_sc) {
            if (vid == id) {
                return sc;
            }
        }
        return ~0u;
    };

    for (const auto& [vid, loc] : loc_vars) {
        if (loc != GcnV2::Spirv::ReadyMultiDrawRowLocation) {
            continue;
        }
        const u32 sc = sc_of(vid);
        if (sc == static_cast<u32>(spv::StorageClass::Input)) {
            out.has_loc29_in = true;
            out.in29_in_entrypoint = has_id(ep_vars, vid);
            out.has_flat_on_in29 = has_id(flat_vars, vid);
            out.loads_from_in29 += count_id(loaded_ptrs, vid);
        } else if (sc == static_cast<u32>(spv::StorageClass::Output)) {
            out.has_loc29_out = true;
            out.out29_in_entrypoint = has_id(ep_vars, vid);
            out.has_flat_on_out29 = has_id(flat_vars, vid);
            out.stores_to_out29 += count_id(stored_ptrs, vid);
        }
    }
    return out;
}

GcnInst MakeInst(const char* name, GcnV2::Encoding encoding, GcnV2::InstCategory category) {
    GcnInst inst{};
    inst.name = name;
    inst.encoding = encoding;
    inst.length = 4;
    inst.format.inst_category = category;
    return inst;
}

void SetSrc(GcnInst& inst, u32 index, GcnV2::OperandField field, u32 code,
            GcnV2::ScalarType type = GcnV2::ScalarType::Uint32) {
    inst.src[index].field = field;
    inst.src[index].code = code;
    inst.src[index].type = type;
    inst.src_count = std::max(inst.src_count, index + 1u);
}

void BuildGcnIrAndPlan(std::span<const GcnInst> insts, GcnV2::Ps4Abi::CfgState& cfg,
                       GcnV2::Ps4Abi::IrProgram& ir, GcnV2::Plan::Plan& plan) {
    const auto flow = GcnV2::BuildGcnFlowInsts(insts);
    std::string msg;
    const bool cfg_ok = cfg.Build(flow, &msg);
    assert(cfg_ok);
    cfg.AnalyzeExec(flow);
    const bool struct_ok =
        cfg.ComputeDominators(&msg) && cfg.FindLoops(&msg) && cfg.Structure(&msg);
    assert(struct_ok);
    GcnV2::Ir::BuildError ir_err{};
    const bool ir_ok = GcnV2::Ir::BuildIr(insts, cfg, ir, &ir_err, false);
    assert(ir_ok);
    plan = GcnV2::Plan::BuildPlan(ir);
}

void TestIndexedMultiDrawCoalescing() {
    static_assert(sizeof(vk::MultiDrawIndexedInfoEXT) == 12u);
    static_assert(sizeof(vk::MultiDrawInfoEXT) == 8u);

    std::vector<RecordedCmd> cmds;
    MockMultiDrawSink sink{&cmds};
    MultiDrawCoalescer md{};
    MultiDrawCoalescer::Stats stats{};
    u32 last_draw_id = ~0u;

    const auto pipe = FakeVkHandle<vk::Pipeline>(0x1001u);
    const auto layout = FakeVkHandle<vk::PipelineLayout>(0x2001u);
    const auto ib = FakeVkHandle<vk::Buffer>(0x3001u);

    for (u32 k = 0; k < 4u; ++k) {
        MultiDrawCoalescer::DrawParams d{};
        d.pipeline = pipe;
        d.layout = layout;
        d.draw_id_offset = Shader::AbiV2::ReadyInlineCompactDrawIdOffset;
        d.indexed = true;
        d.index_buffer = ib;
        d.index_offset = 64u;
        d.index_type = vk::IndexType::eUint16;
        d.count = 36u + k * 6u;
        d.instances = 1u;
        d.first_index = k * 100u;
        d.first_vertex = static_cast<u32>(static_cast<s32>(-4 + static_cast<s32>(k) * 3));
        d.first_instance = 0u;
        d.row = 10u + k;
        md.AppendOrFlush(d, 128u, sink, last_draw_id, true, &stats);
    }
    assert(md.HasPending());
    assert(cmds.empty());

    md.Flush(sink, last_draw_id, true, &stats);
    assert(!md.HasPending());
    assert(last_draw_id == 10u);
    assert(stats.batches == 1u);
    assert(stats.draws == 4u);
    assert(stats.saved_cmds == 3u);

    assert(cmds.size() == 2u);
    assert(cmds[0].kind == RecordedCmd::Kind::PushDrawId);
    assert(cmds[0].offset == Shader::AbiV2::ReadyInlineCompactDrawIdOffset);
    assert(cmds[0].row_id == 10u);

    assert(cmds[1].kind == RecordedCmd::Kind::DrawMultiIndexed);
    assert(cmds[1].draw_count == 4u);
    assert(cmds[1].instances == 1u);
    assert(cmds[1].first_instance == 0u);
    assert(cmds[1].indexed_infos.size() == 4u);
    for (u32 k = 0; k < 4u; ++k) {
        assert(cmds[1].indexed_infos[k].firstIndex == k * 100u);
        assert(cmds[1].indexed_infos[k].indexCount == 36u + k * 6u);
        assert(cmds[1].indexed_infos[k].vertexOffset == -4 + static_cast<s32>(k) * 3);
    }
}

void TestDirectMultiDrawAndSingletonFallback() {
    std::vector<RecordedCmd> cmds;
    MockMultiDrawSink sink{&cmds};
    MultiDrawCoalescer md{};
    MultiDrawCoalescer::Stats stats{};
    u32 last_draw_id = ~0u;

    const auto pipe = FakeVkHandle<vk::Pipeline>(0x1010u);
    const auto layout = FakeVkHandle<vk::PipelineLayout>(0x2010u);

    for (u32 k = 0; k < 3u; ++k) {
        MultiDrawCoalescer::DrawParams d{};
        d.pipeline = pipe;
        d.layout = layout;
        d.draw_id_offset = Shader::AbiV2::ReadyCompactDrawIdOffset;
        d.indexed = false;
        d.count = 6u + k * 3u;
        d.instances = 2u;
        d.first_vertex = k * 12u;
        d.first_instance = 5u;
        d.row = 40u + k;
        md.AppendOrFlush(d, 64u, sink, last_draw_id, true, &stats);
    }
    md.Flush(sink, last_draw_id, true, &stats);

    assert(cmds.size() == 2u);
    assert(cmds[0].kind == RecordedCmd::Kind::PushDrawId);
    assert(cmds[0].offset == Shader::AbiV2::ReadyCompactDrawIdOffset);
    assert(cmds[0].row_id == 40u);
    assert(cmds[1].kind == RecordedCmd::Kind::DrawMulti);
    assert(cmds[1].draw_count == 3u);
    assert(cmds[1].instances == 2u);
    assert(cmds[1].first_instance == 5u);
    for (u32 k = 0; k < 3u; ++k) {
        assert(cmds[1].direct_infos[k].firstVertex == k * 12u);
        assert(cmds[1].direct_infos[k].vertexCount == 6u + k * 3u);
    }
    assert(stats.batches == 1u);
    assert(stats.draws == 3u);
    assert(stats.saved_cmds == 2u);

    // Singleton draw must fall back to plain vkCmdDrawIndexed without counting a MultiDraw batch.
    cmds.clear();
    MultiDrawCoalescer::DrawParams single{};
    single.pipeline = pipe;
    single.layout = layout;
    single.draw_id_offset = Shader::AbiV2::ReadyInlineCompactDrawIdOffset;
    single.indexed = true;
    single.index_buffer = FakeVkHandle<vk::Buffer>(0x3010u);
    single.index_type = vk::IndexType::eUint32;
    single.count = 18u;
    single.instances = 1u;
    single.first_index = 9u;
    single.first_vertex = 2u;
    single.first_instance = 0u;
    single.row = 99u;

    md.AppendOrFlush(single, 64u, sink, last_draw_id, true, &stats);
    md.Flush(sink, last_draw_id, true, &stats);
    assert(cmds.size() == 2u);
    assert(cmds[0].kind == RecordedCmd::Kind::PushDrawId);
    assert(cmds[0].row_id == 99u);
    assert(cmds[1].kind == RecordedCmd::Kind::DrawIndexed);
    assert(cmds[1].indexed_infos[0].indexCount == 18u);
    assert(cmds[1].indexed_infos[0].firstIndex == 9u);
    assert(cmds[1].indexed_infos[0].vertexOffset == 2);
    assert(stats.batches == 1u);
}

void TestBreakConditionsFlushOrderingAndBatchCap() {
    std::vector<RecordedCmd> cmds;
    MockMultiDrawSink sink{&cmds};
    MultiDrawCoalescer md{};
    MultiDrawCoalescer::Stats stats{};
    u32 last_draw_id = ~0u;

    const auto pipe_a = FakeVkHandle<vk::Pipeline>(0x1100u);
    const auto layout = FakeVkHandle<vk::PipelineLayout>(0x2100u);
    const auto ib_a = FakeVkHandle<vk::Buffer>(0x3100u);
    const auto ib_b = FakeVkHandle<vk::Buffer>(0x3101u);

    const auto make_draw = [&](vk::Pipeline p, vk::Buffer ib, u32 row, u32 instances = 1u,
                               u32 first_inst = 0u,
                               vk::IndexType idx_ty = vk::IndexType::eUint16) {
        MultiDrawCoalescer::DrawParams d{};
        d.pipeline = p;
        d.layout = layout;
        d.draw_id_offset = 8u;
        d.indexed = true;
        d.index_buffer = ib;
        d.index_offset = 0u;
        d.index_type = idx_ty;
        d.count = 12u;
        d.instances = instances;
        d.first_index = row * 3u;
        d.first_vertex = 0u;
        d.first_instance = first_inst;
        d.row = row;
        return d;
    };

    // 1. maxMultiDrawCount = 3 splits 7 contiguous draws into 3 + 3 + 1.
    for (u32 r = 0; r < 7u; ++r) {
        md.AppendOrFlush(make_draw(pipe_a, ib_a, r), 3u, sink, last_draw_id, true, &stats);
    }
    md.Flush(sink, last_draw_id, true, &stats);

    assert(cmds.size() == 6u);
    assert(cmds[0].kind == RecordedCmd::Kind::PushDrawId && cmds[0].row_id == 0u);
    assert(cmds[1].kind == RecordedCmd::Kind::DrawMultiIndexed && cmds[1].draw_count == 3u);
    assert(cmds[2].kind == RecordedCmd::Kind::PushDrawId && cmds[2].row_id == 3u);
    assert(cmds[3].kind == RecordedCmd::Kind::DrawMultiIndexed && cmds[3].draw_count == 3u);
    assert(cmds[4].kind == RecordedCmd::Kind::PushDrawId && cmds[4].row_id == 6u);
    assert(cmds[5].kind == RecordedCmd::Kind::DrawIndexed && cmds[5].draw_count == 1u);
    assert(stats.batches == 2u && stats.draws == 6u && stats.saved_cmds == 4u);

    // 2. Chunk-boundary non-contiguous row jump (126, 127 -> 256, 257) splits into two batches.
    cmds.clear();
    stats = {};
    last_draw_id = ~0u;
    md.AppendOrFlush(make_draw(pipe_a, ib_a, 126u), 128u, sink, last_draw_id, true, &stats);
    md.AppendOrFlush(make_draw(pipe_a, ib_a, 127u), 128u, sink, last_draw_id, true, &stats);
    md.AppendOrFlush(make_draw(pipe_a, ib_a, 256u), 128u, sink, last_draw_id, true, &stats);
    md.AppendOrFlush(make_draw(pipe_a, ib_a, 257u), 128u, sink, last_draw_id, true, &stats);
    md.Flush(sink, last_draw_id, true, &stats);
    assert(cmds.size() == 4u);
    assert(cmds[0].row_id == 126u && cmds[1].draw_count == 2u);
    assert(cmds[2].row_id == 256u && cmds[3].draw_count == 2u);
    assert(stats.batches == 2u && stats.draws == 4u && stats.saved_cmds == 2u);

    // 3. Flush ordering strictly BEFORE bindIndexBuffer, endQuery, bindPipeline, and indirect draw.
    cmds.clear();
    stats = {};
    last_draw_id = ~0u;
    md.AppendOrFlush(make_draw(pipe_a, ib_a, 10u), 128u, sink, last_draw_id, true, &stats);
    md.AppendOrFlush(make_draw(pipe_a, ib_a, 11u), 128u, sink, last_draw_id, true, &stats);

    md.Flush(sink, last_draw_id, true, &stats);
    cmds.push_back(RecordedCmd{.kind = RecordedCmd::Kind::BindIndexBuffer});
    md.AppendOrFlush(make_draw(pipe_a, ib_b, 12u), 128u, sink, last_draw_id, true, &stats);
    md.AppendOrFlush(make_draw(pipe_a, ib_b, 13u), 128u, sink, last_draw_id, true, &stats);

    md.Flush(sink, last_draw_id, true, &stats);
    cmds.push_back(RecordedCmd{.kind = RecordedCmd::Kind::EndQuery});

    md.Flush(sink, last_draw_id, true, &stats);
    cmds.push_back(RecordedCmd{.kind = RecordedCmd::Kind::BindPipeline});
    const u32 pinned_row = 14u | GcnV2::Spirv::ReadyMultiDrawPinnedRowBit;
    sink.PushDrawId(layout, 8u, pinned_row);
    cmds.push_back(RecordedCmd{.kind = RecordedCmd::Kind::DrawIndirect});

    assert(cmds.size() == 9u);
    assert(cmds[0].kind == RecordedCmd::Kind::PushDrawId && cmds[0].row_id == 10u);
    assert(cmds[1].kind == RecordedCmd::Kind::DrawMultiIndexed && cmds[1].draw_count == 2u);
    assert(cmds[2].kind == RecordedCmd::Kind::BindIndexBuffer);
    assert(cmds[3].kind == RecordedCmd::Kind::PushDrawId && cmds[3].row_id == 12u);
    assert(cmds[4].kind == RecordedCmd::Kind::DrawMultiIndexed && cmds[4].draw_count == 2u);
    assert(cmds[5].kind == RecordedCmd::Kind::EndQuery);
    assert(cmds[6].kind == RecordedCmd::Kind::BindPipeline);
    assert(cmds[7].kind == RecordedCmd::Kind::PushDrawId &&
           cmds[7].row_id == (14u | 0x80000000u));
    assert(cmds[8].kind == RecordedCmd::Kind::DrawIndirect);

    // 4. Instance count / firstInstance / indexType / ReadyCompactNoRow must not coalesce.
    cmds.clear();
    last_draw_id = ~0u;
    md.AppendOrFlush(make_draw(pipe_a, ib_a, 30u, 1u, 0u), 128u, sink, last_draw_id, true);
    assert(!md.CanAppend(make_draw(pipe_a, ib_a, 31u, 2u, 0u), 128u));
    assert(!md.CanAppend(make_draw(pipe_a, ib_a, 31u, 1u, 1u), 128u));
    assert(!md.CanAppend(make_draw(pipe_a, ib_a, 31u, 1u, 0u, vk::IndexType::eUint32), 128u));
    md.Reset();

    md.AppendOrFlush(make_draw(pipe_a, ib_a, Shader::AbiV2::ReadyCompactNoRow), 128u, sink,
                     last_draw_id, true);
    assert(!md.CanAppend(make_draw(pipe_a, ib_a, 0u), 128u));
    md.Reset();
}

void TestCacheKeysAndRuntimeState() {
    GcnV2::Spirv::ResetMultiDrawRuntimeUsable();
    assert(!GcnV2::Spirv::MultiDrawDefaultActive());

    const GcnV2::Spirv::ReadyGpuFlatPrepFlag gpl_off{true, true, false};
    const GcnV2::Spirv::ReadyGpuFlatPrepFlag gpl_on{true, true, true};
    assert(gpl_off.Enabled() && gpl_off.PassParamsBdaActive() && !gpl_off.MultiDrawActive());
    assert(gpl_on.Enabled() && gpl_on.PassParamsBdaActive() && gpl_on.MultiDrawActive());
    assert(u64(gpl_off) == (1ull | (1ull << 10)));
    assert(u64(gpl_on) == (1ull | (1ull << 10) | (1ull << 16)));
    assert(u64(gpl_off) != u64(gpl_on));

    GcnV2::Spirv::SetMultiDrawRuntimeUsable(true);
    assert(GcnV2::Spirv::MultiDrawDefaultActive());
    GcnV2::Spirv::ReadyInfo ready_auto{};
    ready_auto.gpu_flat_prep = true;
    assert(ready_auto.MultiDrawActive());

    const Vulkan::V2Ready::GpuFlatPrepUsableFlag stage_default_on{true, true};
    const u64 key_default_on = u64(stage_default_on);
    GcnV2::Spirv::SetMultiDrawRuntimeUsable(false);
    assert(!GcnV2::Spirv::MultiDrawDefaultActive());
    const Vulkan::V2Ready::GpuFlatPrepUsableFlag stage_default_off{true, true};
    const u64 key_default_off = u64(stage_default_off);
    assert((key_default_on ^ key_default_off) == (1ull << 24));

    const Vulkan::V2Ready::GpuFlatPrepUsableFlag stage_explicit_off{true, true, false, true};
    const Vulkan::V2Ready::GpuFlatPrepUsableFlag stage_explicit_on{true, true, true, true};
    assert(u64(stage_explicit_off) != u64(stage_explicit_on));

    GcnV2::Spirv::ResetMultiDrawRuntimeUsable();
}

void TestVsPsMultiDrawSpirvAndLocation29Guard() {
    using namespace GcnV2;
    Spirv::ResetMultiDrawRuntimeUsable();

    // 1. Pulled Ready VS + Ready PS (reading SGPR user data from ReadyGpuDrawRow).
    auto vs_exp = MakeInst("EXP", Encoding::EXP, InstCategory::Export);
    vs_exp.control.exp.target = 12; // POS0
    vs_exp.control.exp.en = 0xFu;
    vs_exp.control.exp.done = 1;
    SetSrc(vs_exp, 0, OperandField::VectorGPR, 4);
    SetSrc(vs_exp, 1, OperandField::VectorGPR, 5);
    SetSrc(vs_exp, 2, OperandField::VectorGPR, 6);
    SetSrc(vs_exp, 3, OperandField::VectorGPR, 7);
    const auto end_inst = MakeInst("S_ENDPGM", Encoding::SOPP, InstCategory::FlowControl);

    Ps4Abi::CfgState vs_cfg;
    Ps4Abi::IrProgram vs_ir;
    Plan::Plan vs_plan;
    BuildGcnIrAndPlan(std::array<GcnInst, 2>{vs_exp, end_inst}, vs_cfg, vs_ir, vs_plan);

    Spirv::VertexStageInfo vs_pulled{};
    vs_pulled.num_input_vgprs = 1u;
    Spirv::PulledVertexAttribute pattr{};
    pattr.dest_vgpr = 4u;
    pattr.sgpr_base = 2u;
    pattr.dword_offset = 0u;
    pattr.data_format = 14u;
    pattr.num_format = 7u;
    vs_pulled.pulled.push_back(pattr);

    // Procedural VS (zero pulled attrs / zero memory loads): must still write Location 29.
    Spirv::VertexStageInfo vs_proc{};
    vs_proc.num_input_vgprs = 1u;

    // Fragment shader reading FragCoord + SGPR user data s0 (via V_ADD_F32 v0, s0, v0) -> ReadyRowWord.
    auto ps_add = MakeInst("V_ADD_F32", Encoding::VOP2, InstCategory::VectorALU);
    ps_add.dst[0].field = OperandField::VectorGPR;
    ps_add.dst[0].code = 0;
    ps_add.dst[0].type = ScalarType::Float32;
    ps_add.dst_count = 1;
    SetSrc(ps_add, 0, OperandField::ScalarGPR, 0, ScalarType::Float32);
    SetSrc(ps_add, 1, OperandField::VectorGPR, 0, ScalarType::Float32);

    auto ps_exp = MakeInst("EXP", Encoding::EXP, InstCategory::Export);
    ps_exp.control.exp.target = 0; // MRT0
    ps_exp.control.exp.en = 0xFu;
    ps_exp.control.exp.done = 1;
    ps_exp.control.exp.vm = 1;
    SetSrc(ps_exp, 0, OperandField::VectorGPR, 0);
    SetSrc(ps_exp, 1, OperandField::VectorGPR, 1);
    SetSrc(ps_exp, 2, OperandField::VectorGPR, 0);
    SetSrc(ps_exp, 3, OperandField::VectorGPR, 1);

    Ps4Abi::CfgState ps_cfg;
    Ps4Abi::IrProgram ps_ir;
    Plan::Plan ps_plan;
    BuildGcnIrAndPlan(std::array<GcnInst, 3>{ps_add, ps_exp, end_inst}, ps_cfg, ps_ir, ps_plan);

    Spirv::FragmentStageInfo fs_info{};
    fs_info.pos_x = true;
    fs_info.pos_y = true;

    // The full push layout has no compact draw ID. The pipeline must still be able to
    // specialize fragment exports even with dynamic color enabled for compact draws.
    {
        Spirv::ReadyInfo full{};
        full.page_shift = 16u;
        std::vector<u32> words;
        Spirv::Error err{};
        assert(Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, words, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs_info,
                               1u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &full));
        ValidateSpirvVulkan13(words, "PS_ReadyFull");
        assert(InspectSpirvModule(words).color_specs > 0u);
    }

    for (const bool use_bda : {true, false}) {
        Spirv::ReadyInfo ready_default{};
        ready_default.page_shift = 16u;
        ready_default.gpu_flat_prep = true;
        ready_default.SetPassParamsBda(use_bda);
        ready_default.typed_spec = true;
        ready_default.typed_hw = true;
        ready_default.flat_roots = true;
        ready_default.tsharp_index = true;
        ready_default.uniform_flat = true;
        ready_default.uniform_reads = true;
        ready_default.uniform_index = true;

        Spirv::ReadyInfo ready_off = ready_default;
        ready_off.SetMultiDraw(false);
        Spirv::ReadyInfo ready_on = ready_default;
        ready_on.SetMultiDraw(true);

        std::vector<u32> vs_def_spv, vs_off_spv, vs_on_spv, vs_proc_spv;
        Spirv::Error err{};
        assert(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, vs_def_spv, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs_pulled, nullptr,
                               0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &ready_default));
        assert(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, vs_off_spv, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs_pulled, nullptr,
                               0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &ready_off));
        // BB_GAME_VK_DIRECT_MULTI_DRAW=0 must remain bit-for-bit identical to baseline!
        assert(vs_def_spv == vs_off_spv);

        assert(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, vs_on_spv, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs_pulled, nullptr,
                               0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &ready_on));
        assert(vs_on_spv != vs_off_spv);
        ValidateSpirvVulkan13(vs_on_spv, use_bda ? "VS_MultiDraw_BDA1" : "VS_MultiDraw_BDA0");
        const auto vs_meta = InspectSpirvModule(vs_on_spv);
        assert(vs_meta.has_draw_params_cap && vs_meta.has_draw_index_builtin);
        assert(vs_meta.has_loc29_out && vs_meta.out29_in_entrypoint && vs_meta.has_flat_on_out29);
        assert(vs_meta.stores_to_out29 >= 1u);
        assert(!vs_meta.has_broadcast_first);

        assert(Spirv::Generate(vs_ir, vs_cfg, vs_plan, Spirv::Stage::Vertex, vs_proc_spv, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs_proc, nullptr,
                               0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &ready_on));
        ValidateSpirvVulkan13(vs_proc_spv, "VS_Procedural_MultiDraw");
        const auto proc_meta = InspectSpirvModule(vs_proc_spv);
        assert(proc_meta.has_loc29_out && proc_meta.stores_to_out29 >= 1u);

        std::vector<u32> ps_def_spv, ps_off_spv, ps_on_spv;
        assert(Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, ps_def_spv, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs_info,
                               1u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &ready_default));
        assert(Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, ps_off_spv, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs_info,
                               1u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &ready_off));
        assert(ps_def_spv == ps_off_spv);

        assert(Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, ps_on_spv, &err,
                               nullptr, 64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs_info,
                               1u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                               &ready_on));
        assert(ps_on_spv != ps_off_spv);
        ValidateSpirvVulkan13(ps_on_spv, use_bda ? "PS_MultiDraw_BDA1" : "PS_MultiDraw_BDA0");
        const auto ps_meta = InspectSpirvModule(ps_on_spv);
        assert(!ps_meta.has_draw_params_cap && !ps_meta.has_draw_index_builtin);
        assert(ps_meta.has_loc29_in && ps_meta.in29_in_entrypoint && ps_meta.has_flat_on_in29);
        assert(ps_meta.loads_from_in29 >= 1u);
        assert(!ps_meta.has_broadcast_first);
    }

    // 2. Location 29 collision guard in VS (EXP target 32+29=61, and 32+28=60 with clip emulation)
    // and PS (input location 29, and location 28 with clip emulation).
    Spirv::ReadyInfo ready_md{};
    ready_md.page_shift = 16u;
    ready_md.gpu_flat_prep = Spirv::ReadyGpuFlatPrepFlag{true, true, true};

    auto param28_exp = MakeInst("EXP", Encoding::EXP, InstCategory::Export);
    param28_exp.control.exp.target = 32 + 28;
    param28_exp.control.exp.en = 0xFu;
    SetSrc(param28_exp, 0, OperandField::VectorGPR, 4);
    SetSrc(param28_exp, 1, OperandField::VectorGPR, 5);
    SetSrc(param28_exp, 2, OperandField::VectorGPR, 6);
    SetSrc(param28_exp, 3, OperandField::VectorGPR, 7);

    Ps4Abi::CfgState col_cfg;
    Ps4Abi::IrProgram col_ir;
    Plan::Plan col_plan;
    BuildGcnIrAndPlan(std::array<GcnInst, 3>{param28_exp, vs_exp, end_inst}, col_cfg, col_ir,
                      col_plan);

    Spirv::VertexStageInfo vs_clip{};
    vs_clip.num_input_vgprs = 1u;
    vs_clip.clip_distance_emulation = true; // 28 + 1 == 29 -> collision!
    std::vector<u32> col_spv;
    Spirv::Error col_err{};
    assert(!Spirv::Generate(col_ir, col_cfg, col_plan, Spirv::Stage::Vertex, col_spv, &col_err,
                            nullptr, 64u, nullptr, nullptr, nullptr, 65535u, &vs_clip, nullptr,
                            0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                            &ready_md));
    assert(col_err.reason == "ready_row_location");

    Spirv::FragmentStageInfo fs_col{};
    fs_col.num_inputs = 1u;
    fs_col.inputs[0].is_default = false;
    fs_col.inputs[0].location = 28u;
    fs_col.clip_distance_emulation = true; // 28 + 1 == 29 -> collision!
    col_err = {};
    assert(!Spirv::Generate(ps_ir, ps_cfg, ps_plan, Spirv::Stage::Fragment, col_spv, &col_err,
                            nullptr, 64u, nullptr, nullptr, nullptr, 65535u, nullptr, &fs_col,
                            0u, false, false, nullptr, nullptr, nullptr, false, false, 0u,
                            &ready_md));
    assert(col_err.reason == "ready_row_location");
}

void TestAuxTessRowForwardingAndSpirvVal() {
    Shader::HwFragmentRuntimeInfo fs_info{};
    fs_info.num_inputs = 0u;

    for (const auto kind : {GcnV2::Spirv::AuxTessKind::RectListTCS,
                            GcnV2::Spirv::AuxTessKind::QuadListTCS,
                            GcnV2::Spirv::AuxTessKind::PassthroughTES}) {
        const std::vector<u32> plain = GcnV2::Spirv::EmitAuxTessShader(kind, fs_info, false);
        ValidateSpirvVulkan13(plain, "AuxTess(plain)");
        const ParsedSpirvModuleInfo plain_dec = InspectSpirvModule(plain);
        assert(!plain_dec.has_loc29_in && !plain_dec.has_loc29_out);

        const std::vector<u32> forwarded = GcnV2::Spirv::EmitAuxTessShader(kind, fs_info, true);
        ValidateSpirvVulkan13(forwarded, "AuxTess(forward_ready_row)");
        const ParsedSpirvModuleInfo fwd_dec = InspectSpirvModule(forwarded);
        assert(fwd_dec.has_loc29_in && fwd_dec.in29_in_entrypoint);
        assert(fwd_dec.has_loc29_out && fwd_dec.out29_in_entrypoint);
        assert(fwd_dec.has_flat_on_out29);
    }
}

} // namespace

int main() {
    TestIndexedMultiDrawCoalescing();
    TestDirectMultiDrawAndSingletonFallback();
    TestBreakConditionsFlushOrderingAndBatchCap();
    TestCacheKeysAndRuntimeState();
    TestVsPsMultiDrawSpirvAndLocation29Guard();
    TestAuxTessRowForwardingAndSpirvVal();
    std::printf("d1-multidraw-test: ALL TESTS PASSED\n");
    return 0;
}
