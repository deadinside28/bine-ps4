// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the recorded pass and its verdict (plan 2b-2b, slice S2). See pass_record.h. The fold
// publishes every pass it cuts with the draws' keys, the read-only cache lookup and the arguments
// S3's light recorder will need; stage B publishes the pipeline it picked for the same packet and
// submission stamp. A pass is certified when the record alone can replay it; the shadow measures
// how often stage B's own choice agrees on such a pass, and why a draw fell out.
#include "render/clip_planes.h"
#include "render/pass_record.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "common/types.h"
#include "gcn/regs.h"
#include "gcn/sharps.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"
#include "render/dynamic_state_epoch.h"
#include "render/pass_light.h"
#include "render/pass_target_fastpath.h"
#include "render/pipeline_rendering_formats.h"
#include "render/pipeline.h"
#include "render/pipeline_cache.h"
#include "render/rasterizer.h"
#include "render/ready_key_shadow.h"
#include "render/shader_v2.h"
#include "render/v2_jitter_shader.h"
#include "render/v2_ready.h"
#include "render/v2_ready_gpu_prep.h"
#include "render/v2_ready_index_block.h"
#include "render/vk_game_secondaries.h"
#include "render/vk_frame_capture.h"
#include "resources/ready_bindless_index.h"
#include "shader/abi_v2/bindings.h"
#include "shader/info.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "shim/bine_host_bridge.h"
#include "shim/gnm_state.h"

namespace Vulkan::PassRecord {
namespace {

#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__aarch64__)
inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

using BbGnmShadow::PassDraw;
using BbGnmShadow::PassEvent;
using BbGnmShadow::PassPortTask;

constexpr u32 kPassSlots = 512;        ///< closed passes a lane keeps (about 7 Bloodborne frames)
constexpr u32 kPassMask = kPassSlots - 1;
constexpr u32 kDrawSlots = 1u << 16;   ///< joins with stage B (about 36 frames)
constexpr u32 kDrawMask = kDrawSlots - 1;
/// One pass's draws. The average Bloodborne pass is ~23 draws. A certified pass that reaches the
/// bound is closed and continued as a certified subpass (BB_PASS_RECORD_MIXED); a pass the record
/// cannot replay still overflows here, and the count says how often that is.
constexpr u32 kMaxPassDraws = 128;
constexpr u32 kStampSlots = 1024; ///< submissions the join's stamp tables keep (the fold runs a
                                  ///< frame or more ahead of stage B; 64 lost special/late marks)
constexpr u64 kReportGate = 995; ///< the plan's criterion, in tenths of a percent

/// Why a draw is not part of a certified pass; printed by name.
enum Class : u8 {
    ClassOk = 0,
    ClassNoKey,     ///< the admission slot named no key for this draw
    ClassNotReady,  ///< the key names a non-Ready (plain/table) module pair
    ClassRefused,   ///< the record's admission refused the draw
    ClassBusy,      ///< the cache's write lock was held; the lookup did not wait
    ClassMissing,   ///< the key has no pipeline in the cache yet (the fold runs ahead)
    ClassNotReadyPipeline, ///< the key resolved to a pipeline that is not a Ready one
    ClassNoCache,   ///< the cache was not registered yet
    ClassTaskStart, ///< the pass begins after a task (S4's class)
    ClassOverflow,  ///< the pass has more draws than the record holds
    ClassSpecial,   ///< a packet-less (clear/resolve/copy/present) draw sits in the pass
    ClassPortTask,  ///< the port queued an ordered task inside the pass
    ClassNotPlain,  ///< not a direct draw FilterDrawPasses takes (indirect, clear, display)
    ClassPassExcluded, ///< the draw is fine, another draw of its pass is not
    ClassNoSlot,    ///< the admission slot was gone when the fold built the record
    ClassVsharp,    ///< BB_PASS_RECORD_VSHARP: a fetch V# could not be read safely
    ClassCount
};

const char* ClassName(u8 cls) {
    static constexpr const char* Names[] = {
        "certified", "no key", "not Ready", "admission refused", "cache lock busy",
        "pipeline not found", "not a Ready pipeline", "no cache", "pass starts after a task",
        "pass too long", "special draw in pass", "port task in pass", "not a plain draw",
        "another draw of the pass", "admission slot gone", "vertex sharp unreadable",
    };
    static_assert(std::size(Names) == std::size_t(ClassCount));
    return cls < ClassCount ? Names[cls] : "?";
}

struct DrawEntry {
    u64 packet = 0;
    u64 stamp = 0;
    u64 pipeline = 0; ///< PipelineCache::FindGraphicsPipeline of the record's key
    u64 index_addr = 0;
    u64 key_hash = 0;
    u64 vs_pgm = 0; ///< the recorded stage's ProgramBase (the replay's snapshot)
    u64 ps_pgm = 0;
    std::array<u64, 2> aux_pgm{};
    u64 b_pipeline = 0; ///< stage B's choice, once it joined
    u64 b_key_hash = 0;
    u32 op = 0;
    u32 count = 0;
    u32 index_offset = 0;
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    std::array<std::array<u32, 16>, 2> aux_ud{};
    std::array<u32, 8> index_image{};   ///< Ready push members 12..19
    std::array<u32, 8> index_sampler{}; ///< Ready push members 20..27
    u64 ready_req_seq = 0;
    u64 ready_inv_epoch = 0;
    u32 index_epoch = 0;
    u64 index_generation = 0;
    u32 dyn_begin = 0; ///< offset into PassSlot::dyn_words (stage A, S3)
    u32 dyn_end = 0;
    u16 vsharp_begin = 0; ///< offset into PassSlot::vsharps (BB_PASS_RECORD_VSHARP)
    u16 vs_valid = 0;
    u16 ps_valid = 0;
    u16 vs_lib = 0;
    u16 ps_lib = 0;
    u8 draw_class = ClassOk; ///< why the record cannot replay this draw (Class before the pass's)
    bool has_dynamic_clip_planes = false;
    u8 ready = 0;            ///< the fold's admission verdict
    u8 index_valid = 0;
    u8 b_joined = 0;
    u8 b_begins = 0;
    u8 b_ready = 0;
    u8 vsharp_count = 0;   ///< V#s stored for this draw (0: none to bind)
    u8 vsharp_captured = 0; ///< the snapshot is the replay's (never read the SRT again)
};

/// The record's per-stage user data for one draw, in the form
/// Rasterizer::ReplayRecordedDraw installs before a draw. Every CPU-side decision about the draw
/// (the verify reference row of the pre-pass batch included) must read this snapshot, never the
/// live SRT of the packet the command thread decoded last.
u32 BuildDrawUdSnapshots(
    const DrawEntry& entry, const GraphicsPipeline& pipeline,
    std::array<Shader::Info::UdSnapshot, Shader::Info::MaxUdSnapshots>& snapshots) {
    u32 num_stages = 0;
    for (const Shader::Info* const info : pipeline.GetStages()) {
        if (info == nullptr || num_stages >= Shader::Info::MaxUdSnapshots) {
            continue;
        }
        Shader::Info::UdSnapshot& snapshot = snapshots[num_stages++];
        snapshot.info = info;
        switch (info->sw_stage) {
        case Shader::SwStage::Vertex:
            snapshot.user_data = entry.vs_ud.data();
            snapshot.pgm_base = entry.vs_pgm;
            break;
        case Shader::SwStage::Fragment:
            snapshot.user_data = entry.ps_ud.data();
            snapshot.pgm_base = entry.ps_pgm;
            break;
        case Shader::SwStage::TessellationControl:
        case Shader::SwStage::Geometry:
            snapshot.user_data = entry.aux_ud[0].data();
            snapshot.pgm_base = entry.aux_pgm[0];
            break;
        case Shader::SwStage::TessellationEval:
            snapshot.user_data = entry.aux_ud[1].data();
            snapshot.pgm_base = entry.aux_pgm[1];
            break;
        default:
            snapshot.user_data = entry.ps_ud.data();
            snapshot.pgm_base = 0;
            break;
        }
        snapshot.user_data_size = 16;
        snapshot.flat = snapshot.user_data;
        snapshot.flat_size = 0;
    }
    return num_stages;
}

struct PassSlot {
    u64 number = 0;
    u64 signature = 0;
    u64 stamp = 0;
    u64 first_packet = 0;
    u32 num_draws = 0;
    u32 dropped = 0;
    u32 joined = 0;      ///< stage B entries joined for this pass's draws
    u32 equal = 0;       ///< of them, the record's pipeline pointer equals stage B's
    u32 key_equal = 0;   ///< of them, both sides' pipeline keys hash equal
    u32 begins_diff = 0;
    std::atomic<bool> closed{false};    ///< release: the draw array is readable (stage A)
    std::atomic<bool> certified{false}; ///< the record's verdict before the late marks
    bool subpass = false; ///< cut from the same target pass after a draw the record cannot replay
    bool task_start = false;
    bool overflow = false;
    std::atomic<bool> special{false}; ///< a special draw was joined to this pass (stage B side)
    std::atomic<bool> port_task{false};
    std::atomic<bool> has_clear{false}; ///< CLEAR_STATE inside the pass (S3 does not replay it)
    // ---- BB_PASS_RECORD_SKIP: the pin and the stage A per-draw register deltas -----------------
    std::atomic<bool> pinned{false};
    u32 skip_draws = 0;     ///< draws stage A skipped (skip_mutex)
    u32 replay_limit = 0;   ///< min(num_draws, the first port task's position)
    /// Stage A finished this pass (or flushed it at a boundary): the deltas below are final.
    std::atomic<bool> stage_a_done{false};
    std::vector<u16> dyn_blocks; ///< stage A's per-draw block delta (skip_mutex)
    std::vector<u32> dyn_words;
    std::vector<u32> seen_blocks; ///< block -> last words stage A captured
    std::vector<u32> seen_words;
    std::vector<Gcn::Buffer> vsharps; ///< BB_PASS_RECORD_VSHARP: the draws' captured V#s
    std::array<DrawEntry, kMaxPassDraws> draws{};
};

struct DrawSlot {
    u64 packet = 0;
    u64 stamp = 0;
    u64 pass = 0; ///< PassSlot::number
    u32 draw = 0;
    bool has = false;
};

/// The stage A view of (packet, stamp) -> pass/draw. The fold writes it without the ring lock
/// that stage B takes, so every field is atomic and `packet` is the release tag (0 while the
/// other fields are being written).
struct SkipDrawSlot {
    std::atomic<u64> packet{0};
    std::atomic<u64> stamp{0};
    std::atomic<u64> pass{0};
    std::atomic<u32> draw{0};
    /// Set (release) when the fold closes the draw's pass certified: stage A may start the skip
    /// at draw 0. 0 keeps the draw out of the g_passes lookup and the skip mutex.
    std::atomic<u8> candidate{0};
    /// BB_PASS_RECORD_STREAM: this draw's record decision is final (its pass closed, certified or
    /// not). A waiting draw reads it instead of waiting for the whole submission's done signal.
    std::atomic<u8> decided{0};
};

PassSlot* g_passes = nullptr;
DrawSlot* g_draws = nullptr;
SkipDrawSlot* g_skip_draws = nullptr;
std::atomic<PipelineCache*> cache{nullptr};

struct Cut {
    bool open = false;
    bool after_task = false;
    bool blocked = false; ///< the ring slot is pinned by a worker: this pass has no record
    u64 signature = 0;
    u64 stamp = 0;
    u64 number = 0;
    u64 first_packet = 0;
};
Cut cut;

/// The record's draws per (packet, stamp). InsertRecorded owns the slot; stage B and the port
/// tasks only look theirs up, so a consumer can never evict a producer's unjoined record.
size_t DrawSlotIndex(u64 packet, u64 stamp) {
    return size_t(packet ^ (stamp * 0x9E3779B97F4A7C15ull)) & kDrawMask;
}

DrawSlot& InsertDrawSlot(u64 packet, u64 stamp) {
    DrawSlot& slot = g_draws[DrawSlotIndex(packet, stamp)];
    if (!(slot.has && slot.packet == packet && slot.stamp == stamp)) {
        slot = DrawSlot{};
        slot.packet = packet;
        slot.stamp = stamp;
    }
    return slot;
}

const DrawSlot* FindDrawSlot(u64 packet, u64 stamp) {
    const DrawSlot& slot = g_draws[DrawSlotIndex(packet, stamp)];
    return slot.has && slot.packet == packet && slot.stamp == stamp ? &slot : nullptr;
}

/// The passes a stamp reached on both sides: a port task before the submission's first packet
/// belongs to its first pass, a special draw that did not begin a pass to the last one.
struct StampPass {
    u64 stamp = 0;
    u64 first_pass = 0;
    u64 last_pass = 0;
    bool special_pending = false; ///< a special draw began a pass: the next draw marks that pass
};
std::array<StampPass, kStampSlots> stamp_passes{};

StampPass& StampPassFor(u64 stamp) {
    StampPass& entry = stamp_passes[size_t(stamp) & (kStampSlots - 1)];
    if (entry.stamp != stamp) {
        entry = StampPass{};
        entry.stamp = stamp;
    }
    return entry;
}

PassSlot* PassOf(u64 number) {
    if (number == 0) {
        return nullptr;
    }
    PassSlot& slot = g_passes[size_t(number) & kPassMask];
    return slot.number == number ? &slot : nullptr;
}

/// Both stages admitted by the record and the pair is a Ready one: what the pool's future recorder
/// can bind without the per-draw admission. Mirrors ReadyDrawPool's KeyIsReady.
bool KeyReady(const ReadyKeyShadow::RecordKey& key) {
    constexpr u32 kVertexBit = 1u << u32(Shader::SwStage::Vertex);
    constexpr u32 kFragmentBit = 1u << u32(Shader::SwStage::Fragment);
    constexpr u32 kMultiStageBits = (1u << u32(Shader::SwStage::TessellationControl)) |
                                    (1u << u32(Shader::SwStage::TessellationEval)) |
                                    (1u << u32(Shader::SwStage::Geometry));
    const u32 active_v2_stages = key.key.v2_stages & ((1u << MaxShaderStages) - 1u);
    const u32 required_stages =
        (active_v2_stages & kMultiStageBits) != 0 ? kVertexBit : (kVertexBit | kFragmentBit);
    return key.valid && (key.admitted & required_stages) == required_stages &&
           (key.admitted & active_v2_stages) == active_v2_stages &&
           (key.key.v2_stages & Shader::AbiV2::ReadyStageBit) != 0;
}

/// The draw opcodes stage A packs as a direct draw (the only ones the record replays).
bool DirectDrawOp(u32 op) {
    return op == 0x27 || op == 0x2D || op == 0x35;
}

/// Why a draw does not go through the record's light replay (S3). Counted per report window:
/// the census shows which register makes a whole game's draw stream unusable for S3.
enum PlainRefusal : u8 {
    PlainOk = 0,
    PlainOp,        ///< not a direct draw opcode the record's replay can name
    PlainPrimitive, ///< no primitive type in the folded state
    PlainMode,      ///< fast-clear/resolve/fmask colour operation
    PlainDepthCopy, ///< DB_RENDER_OVERRIDE asks for a depth copy (mode Disable)
    PlainStencilCopy,
    PlainDisplay,   ///< the draw targets the display buffer (the frame's last pass)
    PlainMotion,    ///< motion vectors feed the upscaler's history
    PlainStages,    ///< the resolved pipeline has a stage other than VS/PS
    PlainRefusalCount
};

const char* PlainRefusalName(u8 refusal) {
    static constexpr const char* Names[] = {
        "ok", "op", "primitive", "mode", "depth copy", "stencil copy", "display", "motion",
        "stages",
    };
    static_assert(std::size(Names) == std::size_t(PlainRefusalCount));
    return refusal < PlainRefusalCount ? Names[refusal] : "?";
}

/// The first reason PlainDraw refuses the draw (PlainOk: the light recorder takes it).
u8 PlainRefusalOf(const PassDraw& draw, const ReadyKeyShadow::RecordKey& key, bool allow_motion) {
    if (!DirectDrawOp(draw.op)) {
        return PlainOp;
    }
    if (draw.primitive == 0) {
        return PlainPrimitive;
    }
    Gcn::ColorControl control{};
    std::memcpy(&control, &draw.color_control, sizeof(draw.color_control));
    const Gcn::ColorControl::OperationMode mode = control.mode;
    if (mode == Gcn::ColorControl::OperationMode::EliminateFastClear ||
        mode == Gcn::ColorControl::OperationMode::Resolve ||
        mode == Gcn::ColorControl::OperationMode::FmaskDecompress) {
        return PlainMode;
    }
    if (mode == Gcn::ColorControl::OperationMode::Disable) {
        Gcn::DepthRenderOverride force{};
        std::memcpy(&force, &draw.depth_extra[1], sizeof(force));
        const bool depth_copy = force.force_z_dirty && force.force_z_valid &&
                                draw.depth[1] != 0 && draw.depth[4] != 0 &&
                                draw.depth[2] != draw.depth[4];
        if (depth_copy) {
            return PlainDepthCopy;
        }
        const bool stencil_copy = force.force_stencil_dirty && force.force_stencil_valid &&
                                  draw.depth[3] != 0 && draw.depth[5] != 0 &&
                                  draw.depth[3] != draw.depth[5];
        if (stencil_copy) {
            return PlainStencilCopy;
        }
    }
    // The display pass ends the frame (upscaler, frame generation, the jitter phase): stage A
    // never skips it.
    if (draw.color[0] != 0 &&
        FrameCapture::IsDisplayBuffer((u64(draw.color[0]) << 8) & 0xFFFFFFFFFF00ull)) {
        return PlainDisplay;
    }
    // Motion vectors feed the upscaler's history; the pass record's admission does not exclude
    // them, the light recorder does. With BB_PASS_RECORD_MOTION the replay takes them: stage B
    // draws such a draw on the ordinary recorder, which selects the motion attachment itself and
    // binds the pass's jitter buffer, so no stage A state is lost by skipping it.
    // A draw the record cannot tell as motion or plain (motion_unknown) is refused either way:
    // its pipeline key would be a guess.
    return key.key.motion_vectors != 0 && (!allow_motion || key.motion_unknown) ? PlainMotion
                                                                                : PlainOk;
}

/// The replay installs the recorded user data for the vertex, fragment, and (when
/// BB_V2_READY_GEOM_TESS is enabled) tessellation/geometry stages.
bool ReplayableStages(const GraphicsPipeline& pipeline) {
    const bool allow_multistage = ShaderV2::ReadyGeomTessWanted();
    for (const Shader::Info* const stage : pipeline.GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        if (stage->sw_stage == Shader::SwStage::Vertex ||
            stage->sw_stage == Shader::SwStage::Fragment) {
            continue;
        }
        if (allow_multistage &&
            (stage->sw_stage == Shader::SwStage::TessellationControl ||
             stage->sw_stage == Shader::SwStage::TessellationEval ||
             stage->sw_stage == Shader::SwStage::Geometry)) {
            continue;
        }
        return false;
    }
    return true;
}

struct Counters {
    u64 draws = 0;          ///< published to the record (fold)
    u64 producer_cycles = 0;
    u64 search_calls = 0;
    u64 search_cycles = 0;
    u64 join_calls = 0;
    u64 join_cycles = 0;
    u64 passes_closed = 0;
    u64 passes_certified = 0;
    u64 dropped = 0;
    u64 no_ud = 0;          ///< draws the record carries no user data for
    u64 vsharp_draws = 0;   ///< BB_PASS_RECORD_VSHARP: draws whose V#s were snapshotted
    u64 vsharp_values = 0;  ///< of those, the V#s (a pulled vertex module contributes 0)
    u64 vsharp_fail = 0;    ///< draws the snapshot refused (unreadable/stale SRT, no admission)
    u64 r_evicted = 0;
    u64 b_no_record = 0;
    u64 b_stale = 0;
    u64 b_special_unresolved = 0;
    u64 port_unresolved = 0;
    u64 b_pointer_diff = 0;  ///< certified draws whose stage B pipeline differs
    u64 b_double_join = 0;   ///< repeated reports for one (packet, stamp)
};
Counters counters;
/// BB_PASS_RECORD_SKIP (S3): stage A counts under skip_mutex, the worker and the sequencer's
/// fallback count without it, the report reads and resets from the stage-B thread: atomics.
struct SkipCounters {
    std::atomic<u64> passes{0};     ///< certified passes stage A handed to the marker
    std::atomic<u64> draws{0};      ///< stage A draws that produced no packet
    std::atomic<u64> refused{0};    ///< a pass looked skip-ready but the pin refused it
    std::atomic<u64> budget{0};     ///< refused by BB_PASS_RECORD_MAX
    std::atomic<u64> evicted{0};    ///< the ring slot was still pinned by a worker (not overwritten)
    std::atomic<u64> replay_worker{0};
    std::atomic<u64> replay_sequencer{0};
    std::atomic<u64> replay_fail{0}; ///< replay found the slot gone or not pinned
    std::atomic<u64> replay_plain{0}; ///< the recorded Ready epoch moved: drew the plain twin
};
SkipCounters skip_counters;
/// Why the record's draws do not reach the light replay (S3): a per-window census.
std::array<std::atomic<u64>, PlainRefusalCount> plain_refusals{};

/// The two classes that keep most draws off the record, split into their causes (S7-3). Both are
/// per-window: the report prints the structure of what remains after the cuts.
enum NoKeyReason : u8 {
    NoKeyNoVertex = 0,  ///< the fold's state names no vertex program
    NoKeyGeometry,      ///< a geometry/tessellation stage the record does not name
    NoKeyIndirect,      ///< an indirect draw packet
    NoKeyNoAdmission,   ///< no admission slot / chosen variant (ReadyKeyShadow::Build)
    NoKeyReasonCount
};

const char* NoKeyReasonName(u8 reason) {
    static constexpr const char* Names[] = {
        "no vertex program", "geometry/tess", "indirect", "no admission",
    };
    static_assert(std::size(Names) == std::size_t(NoKeyReasonCount));
    return reason < NoKeyReasonCount ? Names[reason] : "?";
}

enum NotReadyReason : u8 {
    NotReadyMotion = 0,  ///< motion vectors: stage B's selection, not in the record
    NotReadyTablePair,   ///< both stages are table modules
    NotReadyNoVertex,    ///< the vertex stage has no admission (an old module)
    NotReadyNoFragment,  ///< the fragment stage has no admission (a v1/plain fragment)
    NotReadyNoReadyPair, ///< both stages admitted, neither pair is Ready
    NotReadyReasonCount
};

const char* NotReadyReasonName(u8 reason) {
    static constexpr const char* Names[] = {
        "motion", "both table", "no vertex admission", "no fragment admission (v1/plain)",
        "no Ready pair",
    };
    static_assert(std::size(Names) == std::size_t(NotReadyReasonCount));
    return reason < NotReadyReasonCount ? Names[reason] : "?";
}

std::array<std::atomic<u64>, NoKeyReasonCount> no_key_reasons{};
std::array<std::atomic<u64>, NotReadyReasonCount> not_ready_reasons{};

u8 NoKeyReasonOf(const BbGnmShadow::PassDraw& draw) {
    if (draw.vs_pgm == 0) {
        return NoKeyNoVertex;
    }
    Gcn::ShaderStageEnable stages{};
    std::memcpy(&stages, &draw.stage_enable, sizeof(stages));
    if (stages.hs_en || stages.gs_en || stages.es_en || stages.ls_en) {
        using Vgt = Gcn::ShaderStageEnable::VgtStages;
        const bool supported =
            ShaderV2::ReadyGeomTessWanted() &&
            (stages.raw == Vgt::LsHs || stages.raw == Vgt::EsGs);
        if (!supported) {
            return NoKeyGeometry;
        }
    }
    if (!DirectDrawOp(draw.op)) {
        return NoKeyIndirect;
    }
    return NoKeyNoAdmission;
}

u8 NotReadyReasonOf(const ReadyKeyShadow::RecordKey& key) {
    constexpr u32 kVertex = 1u << u32(Shader::SwStage::Vertex);
    constexpr u32 kFragment = 1u << u32(Shader::SwStage::Fragment);
    constexpr u32 kMultiStageBits = (1u << u32(Shader::SwStage::TessellationControl)) |
                                    (1u << u32(Shader::SwStage::TessellationEval)) |
                                    (1u << u32(Shader::SwStage::Geometry));
    if (key.key.motion_vectors != 0) {
        return NotReadyMotion;
    }
    if ((key.key.v2_stages & Shader::AbiV2::TableStageBit) != 0) {
        return NotReadyTablePair;
    }
    if ((key.admitted & kVertex) == 0) {
        return NotReadyNoVertex;
    }
    const bool fragment_required =
        (key.key.v2_stages & kFragment) != 0 || (key.key.v2_stages & kMultiStageBits) == 0;
    if (fragment_required && (key.admitted & kFragment) == 0) {
        return NotReadyNoFragment;
    }
    return NotReadyNoReadyPair;
}

std::mutex skip_mutex; ///< the pin and stage A's per-draw deltas (fold/stage B use ring_mutex)
std::condition_variable skip_cv; ///< stage A finished (or flushed) the pass a worker waits for

/// The pass stage A is skipping. The marker pinned it; the worker (or the sequencer's fallback)
/// replays it and releases the pin. `passes_frame` counts the markers of the current frame.
struct SkipState {
    u64 pass = 0;
    u32 next_draw = 0;
    u64 epoch = 0;
    u64 frame = ~0ull;
    u32 passes_frame = 0;
};
SkipState skip_state;
/// `skip_state.pass != 0`, mirrored for the draw path: with it false and the draw's record slot
/// not a closed certified pass's first draw, SkipDraw returns before touching g_passes or the
/// mutex (the S3 path cost +0.3 us/draw on every draw that was not skipped).
std::atomic<bool> skip_active{false};

/// The record still says this pass can be replayed in full and stage A is at the draw the record
/// names. Anything else means the two cuts disagree: the replay must stop at the skipped prefix.
bool PassReplayable(const PassSlot& pass, u64 pass_number, u64 stamp, u32 draw, u64 packet) {
    if (pass.number != pass_number || pass.stamp != stamp || draw >= pass.num_draws ||
        !pass.closed.load(std::memory_order_acquire) ||
        !pass.certified.load(std::memory_order_acquire) ||
        pass.special.load(std::memory_order_acquire) ||
        pass.port_task.load(std::memory_order_acquire) || pass.has_clear || pass.overflow) {
        return false;
    }
    if (pass.task_start && !TasksAllowed()) {
        return false;
    }
    const DrawEntry& entry = pass.draws[draw];
    if (entry.packet != packet || entry.stamp != stamp || entry.draw_class != ClassOk) {
        return false;
    }
    return draw != 0 || pass.first_packet == packet;
}

void FlushOpenSkipLocked() {
    if (skip_state.pass == 0) {
        return;
    }
    if (PassSlot* const pass = PassOf(skip_state.pass)) {
        if (!pass->stage_a_done.load(std::memory_order_relaxed)) {
            // The replay keeps the draws stage A skipped; the rest of the pass takes the ordinary
            // path (its register changes are still in the caller's dirty mask).
            pass->replay_limit = pass->skip_draws;
            pass->stage_a_done.store(true, std::memory_order_release);
            skip_cv.notify_all();
        }
    }
    skip_state.pass = 0;
    skip_state.next_draw = 0;
    skip_state.epoch = 0;
    skip_active.store(false, std::memory_order_release);
}

u32 SeenBlock(const PassSlot& pass, u16 block) {
    for (u32 i = 0; i < pass.seen_blocks.size(); ++i) {
        if (pass.seen_blocks[i] == block) {
            return i;
        }
    }
    return ~0u;
}

/// The marker packet carries these blocks itself: they are the replay's starting state.
void NoteMarkerBlocks(PassSlot& pass, const Gcn::Regs& regs, const Gcn::RegDirty& dirty) {
    pass.seen_blocks.clear();
    pass.seen_words.clear();
    dirty.ForEachBlock([&](size_t block) {
        pass.seen_blocks.push_back(u16(block));
        const u32* const words = regs.reg_array.data() + block * Gcn::RegDirty::BlockWords;
        pass.seen_words.insert(pass.seen_words.end(), words,
                               words + Gcn::RegDirty::BlockWords);
    });
}

/// The blocks this draw changed since the last one stage A captured. The caller's dirty mask is
/// cumulative (stage A must not clear it: the changes still have to reach the next real packet),
/// so the values are compared against the last captured words and only real changes are stored.
void NoteDrawDelta(PassSlot& pass, const Gcn::Regs& regs, const Gcn::RegDirty& dirty,
                   u32& begin, u32& end) {
    begin = u32(pass.dyn_blocks.size());
    dirty.ForEachBlock([&](size_t block) {
        const u32* const words = regs.reg_array.data() + block * Gcn::RegDirty::BlockWords;
        const u32 seen = SeenBlock(pass, u16(block));
        if (seen != ~0u &&
            std::memcmp(pass.seen_words.data() + size_t(seen) * Gcn::RegDirty::BlockWords, words,
                        Gcn::RegDirty::BlockWords * sizeof(u32)) == 0) {
            return;
        }
        pass.dyn_blocks.push_back(u16(block));
        pass.dyn_words.insert(pass.dyn_words.end(), words, words + Gcn::RegDirty::BlockWords);
        if (seen != ~0u) {
            std::memcpy(pass.seen_words.data() + size_t(seen) * Gcn::RegDirty::BlockWords, words,
                        Gcn::RegDirty::BlockWords * sizeof(u32));
        } else {
            pass.seen_blocks.push_back(u16(block));
            pass.seen_words.insert(pass.seen_words.end(), words,
                                   words + Gcn::RegDirty::BlockWords);
        }
    });
    end = u32(pass.dyn_blocks.size());
}

struct PassRecordEnvFlags {
    u8 bits = 0; // bit 0: skip, bit 1: enabled, bit 2: shadow
};

PassRecordEnvFlags GetPassRecordEnvFlags() noexcept {
    static std::atomic<u64> cached{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 tag = u64(ep) ^ 0x80000000ull;
    const u64 cur = cached.load(std::memory_order_acquire);
    if ((cur >> 32) == tag) {
        return PassRecordEnvFlags{static_cast<u8>(cur & 0xFFu)};
    }
    const bool skip = bb_env_on("BB_PASS_RECORD_SKIP") != 0;
    bool enabled = skip;
    bool shadow = false;
    if (!skip) {
        const char* const value = bb_env("BB_PASS_RECORD_DECIDE");
        if (value != nullptr) {
            shadow = std::strcmp(value, "shadow") == 0;
            enabled = shadow || value[0] == '1';
        }
    }
    const u8 bits = u8((skip ? 1u : 0u) | (enabled ? 2u : 0u) | (shadow ? 4u : 0u));
    cached.store((tag << 32) | u64(bits), std::memory_order_release);
    return PassRecordEnvFlags{bits};
}

bool SkipOnce() {
    return (GetPassRecordEnvFlags().bits & 1u) != 0u;
}

bool EnabledOnce() {
    return (GetPassRecordEnvFlags().bits & 2u) != 0u;
}

bool ShadowOnce() {
    return (GetPassRecordEnvFlags().bits & 4u) != 0u;
}

/// Marks one (packet, stamp) slot decided without making it a candidate: its pass is known to be
/// unskippable, so a waiting draw need not wait for the pass to close.
void MarkDrawDecided(u64 packet, u64 stamp) {
    if (g_skip_draws == nullptr || packet == 0) {
        return;
    }
    SkipDrawSlot& slot = g_skip_draws[DrawSlotIndex(packet, stamp)];
    if (slot.packet.load(std::memory_order_acquire) == packet &&
        slot.stamp.load(std::memory_order_relaxed) == stamp) {
        slot.decided.store(1, std::memory_order_release);
    }
}

/// BB_PASS_RECORD_SKIP: publishes the pass's final decision to stage A, once, when its draw array
/// is complete (the close or the cut that starts the next pass). A pass that can still be
/// skipped becomes a candidate at draw 0; every pass's draws become decided, so
/// BB_PASS_RECORD_STREAM's per-draw wait ends at the pass's close, not at the submission's.
void PublishPassDecision(const PassSlot& pass) {
    if (g_skip_draws == nullptr) {
        return;
    }
    const bool candidate = pass.certified.load(std::memory_order_relaxed) &&
                           !(pass.task_start && !TasksAllowed()) && !pass.has_clear &&
                           !pass.overflow;
    for (u32 d = 0; d < pass.num_draws; ++d) {
        const DrawEntry& entry = pass.draws[d];
        if (entry.packet == 0) {
            continue;
        }
        SkipDrawSlot& slot = g_skip_draws[DrawSlotIndex(entry.packet, entry.stamp)];
        if (slot.packet.load(std::memory_order_acquire) == entry.packet &&
            slot.stamp.load(std::memory_order_relaxed) == entry.stamp) {
            if (candidate) {
                slot.candidate.store(1, std::memory_order_release);
            }
            slot.decided.store(1, std::memory_order_release);
        }
    }
}

void StartPass(u64 signature, const PassDraw& draw) {
    if (cut.blocked && signature == cut.signature) {
        return; // still the pass whose slot a worker is replaying
    }
    cut.blocked = false;
    bool subpass = false;
    if (cut.open) {
        // A new signature cuts the pass without a task: the next pass is not a task start.
        cut.open = false;
        if (PassSlot* const previous = PassOf(cut.number)) {
            previous->closed.store(true, std::memory_order_release);
            PublishPassDecision(*previous);
        }
    } else if (cut.number != 0 && signature == cut.signature && !cut.after_task) {
        // BB_PASS_RECORD_MIXED: the closed pass of this signature is the same target pass, cut
        // around a draw the record cannot replay. Stage B sees no pass boundary here.
        subpass = true;
    }
    // BB_PASS_RECORD_SKIP: a pinned slot is never overwritten. The new pass has no record;
    // stage A will not skip it, and the report counts the eviction.
    const u64 next_number = cut.number + 1;
    if (g_passes[size_t(next_number) & kPassMask].pinned.load(std::memory_order_acquire)) {
        skip_counters.evicted.fetch_add(1, std::memory_order_relaxed);
        cut.open = false;
        cut.blocked = true;
        cut.signature = signature;
        cut.number = next_number;
        cut.after_task = false;
        return;
    }
    ++cut.number;
    cut.signature = signature;
    cut.stamp = draw.stamp;
    cut.first_packet = draw.packet;
    cut.open = true;
    PassSlot& pass = g_passes[size_t(cut.number) & kPassMask];
    // Only the header: the draw array is bounded by num_draws (a zeroing of 13 MiB at the pass rate
    // would cost more than the record itself).
    pass.number = cut.number;
    pass.signature = signature;
    pass.stamp = draw.stamp;
    pass.first_packet = draw.packet;
    pass.num_draws = 0;
    pass.dropped = 0;
    pass.joined = 0;
    pass.equal = 0;
    pass.key_equal = 0;
    pass.begins_diff = 0;
    pass.closed = false;
    pass.subpass = subpass;
    pass.task_start = cut.after_task;
    pass.certified = !cut.after_task || TasksAllowed();
    pass.overflow = false;
    pass.special = false;
    pass.port_task = false;
    pass.has_clear = false;
    pass.pinned.store(false, std::memory_order_relaxed);
    pass.skip_draws = 0;
    pass.replay_limit = 0;
    pass.stage_a_done.store(false, std::memory_order_relaxed);
    // The vectors keep their capacity: a pass slot is reused every few frames.
    pass.dyn_blocks.clear();
    pass.dyn_words.clear();
    pass.seen_blocks.clear();
    pass.seen_words.clear();
    pass.vsharps.clear();
    cut.after_task = false;
    StampPass& stamp = StampPassFor(draw.stamp);
    if (stamp.first_pass == 0) {
        stamp.first_pass = cut.number;
    }
    stamp.last_pass = cut.number;
}

void ClosePass(bool after_task);

/// Places a classified draw into the record: the BB_PASS_RECORD_MIXED cut around a draw the
/// record cannot replay, the stage A slot publication and the close of the pass the draw ends.
/// `pass` moves to the subpass the draw landed in. `vsharps` (BB_PASS_RECORD_VSHARP) are the
/// captured V#s of this draw; they are stored in the pass the draw actually landed in. False when
/// no slot could hold the draw.
bool PlaceDraw(PassSlot*& pass, u64 signature, const PassDraw& draw, DrawEntry& entry,
               std::span<const Gcn::Buffer> vsharps) {
    const bool replayable = entry.draw_class == ClassOk;
    if (!replayable && MixedAllowed() && pass->num_draws > 0 && pass->certified) {
        // The certified Ready run before this draw is already replayable; end it here instead of
        // excluding it with the whole target pass. The draw becomes a one-draw uncertified
        // subpass, so the next Ready draw starts a clean certified subpass at draw 0 while stage
        // B still sees one pass (PassSlot::subpass).
        ClosePass(false);
        StartPass(signature, draw);
        pass = PassOf(cut.number);
        if (pass == nullptr) {
            return false;
        }
    }
    // BB_PASS_RECORD_MIXED: a certified run that reached the record's draw bound is a complete
    // pass of its own. Close it (stage A may skip all 128 draws) and continue the same target
    // pass as a certified subpass instead of dropping the whole target pass to overflow. Off, or
    // for a pass that is not certified, the old bound stands: it overflows and is not replayed.
    if (replayable && MixedAllowed() && pass->certified && pass->num_draws >= kMaxPassDraws) {
        ClosePass(false);
        StartPass(signature, draw);
        if (cut.blocked) {
            // The continuation slot is still pinned by a worker: this draw has no record (the
            // next one starts a fresh pass), as after any blocked cut.
            return false;
        }
        pass = PassOf(cut.number);
        if (pass == nullptr) {
            return false;
        }
    }
    const bool was_certified = pass->certified;
    if (pass->num_draws >= kMaxPassDraws) {
        ++pass->dropped;
        ++counters.dropped;
        pass->overflow = true;
        pass->certified = false;
        if (was_certified) {
            // The pass cannot be skipped any more: release stage A's per-draw waiters now, not
            // at the eventual close (the array is final for them).
            PublishPassDecision(*pass);
        }
        return false;
    }
    if (!vsharps.empty()) {
        // u16 offsets: a pass holds at most kMaxPassDraws * 16 V#s, well inside the bound.
        const size_t begin = pass->vsharps.size();
        if (begin + vsharps.size() > 0xFFFFu) {
            return false;
        }
        entry.vsharp_begin = u16(begin);
        entry.vsharp_count = u8(vsharps.size());
        entry.vsharp_captured = 1;
        pass->vsharps.insert(pass->vsharps.end(), vsharps.begin(), vsharps.end());
    }
    pass->draws[pass->num_draws] = entry;
    if (draw.packet != 0) {
        DrawSlot& slot = InsertDrawSlot(draw.packet, draw.stamp);
        if (slot.has && slot.pass != cut.number) {
            ++counters.r_evicted;
        }
        slot.has = true;
        slot.packet = draw.packet;
        slot.stamp = draw.stamp;
        slot.pass = cut.number;
        slot.draw = pass->num_draws;
        if (g_skip_draws != nullptr) {
            SkipDrawSlot& stage_a = g_skip_draws[DrawSlotIndex(draw.packet, draw.stamp)];
            stage_a.packet.store(0, std::memory_order_release);
            stage_a.stamp.store(draw.stamp, std::memory_order_relaxed);
            stage_a.pass.store(cut.number, std::memory_order_relaxed);
            stage_a.draw.store(pass->num_draws, std::memory_order_relaxed);
            stage_a.candidate.store(0, std::memory_order_release);
            stage_a.decided.store(0, std::memory_order_relaxed);
            stage_a.packet.store(draw.packet, std::memory_order_release);
        }
    }
    ++pass->num_draws;
    if (!replayable) {
        pass->certified = false;
    }
    if (!pass->certified) {
        if (was_certified) {
            // Every draw of this pass is known unskippable now (this one is not replayable):
            // stage A's waiters for the earlier draws end here.
            PublishPassDecision(*pass);
        } else {
            // The pass was already unskippable when the draw landed in it.
            MarkDrawDecided(draw.packet, draw.stamp);
        }
    }
    if (!replayable && MixedAllowed()) {
        // A one-draw uncertified subpass still names stage A's target pass; closing it lets
        // the next Ready draw of the same signature start a certified subpass at draw 0.
        ClosePass(false);
        return true;
    }
    if (!DirectDrawOp(draw.op)) {
        // An indirect or other draw packet the record cannot replay: the pass ends after it, so
        // the next direct draw cannot be replayed as if the draw were not there.
        ClosePass(false);
    }
    return true;
}

/// The fold closes the pass on a task or a new signature; the verdict is final except for the
/// late marks stage B adds (a special draw, a port task, a cut that differs).
void ClosePass(bool after_task) {
    cut.blocked = false;
    if (!cut.open) {
        return;
    }
    cut.open = false;
    cut.after_task = after_task;
    PassSlot* const pass = PassOf(cut.number);
    if (pass == nullptr || pass->closed) {
        return;
    }
    pass->closed.store(true, std::memory_order_release);
    ++counters.passes_closed;
    if (pass->certified) {
        ++counters.passes_certified;
    }
    PublishPassDecision(*pass);
}

} // namespace

bool Enabled() {
    static const bool on = [] {
        const bool enabled = EnabledOnce();
        if (enabled) {
            g_passes = new PassSlot[kPassSlots]();
            g_draws = new DrawSlot[kDrawSlots]();
            g_skip_draws = new SkipDrawSlot[kDrawSlots]();
        }
        return enabled;
    }();
    return on;
}

bool MotionAllowed() {
    // Both prerequisites are what make a skipped motion draw safe: Ready motion draws exist only
    // with BB_V2_READY_MOTION, and without the jitter shader stage A still probes the scene camera
    // per draw (the packet carries that state, a skipped draw would not).
    static const bool on = bb_env_on("BB_PASS_RECORD_MOTION") != 0 &&
                           ShaderV2::ReadyMotionWanted() && V2JitterShader::Enabled();
    return on;
}

bool Shadow() {
    static const bool shadow = ShadowOnce();
    return shadow;
}

bool SkipEnabled() {
    static const bool skip = [] {
        if (SkipOnce()) {
            return true;
        }
        const char* const value = bb_env("BB_PASS_RECORD_DECIDE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return skip;
}

u32 MaxPasses() {
    static const u32 max = [] {
        const long long value = bb_env_int("BB_PASS_RECORD_MAX", 0);
        return value > 0 ? u32(value) : 0u;
    }();
    return max;
}

bool TasksAllowed() {
    static const bool tasks = bb_env_on("BB_PASS_RECORD_TASKS") != 0;
    return tasks;
}

bool MixedAllowed() {
    static const bool mixed = bb_env_on("BB_PASS_RECORD_MIXED") != 0;
    return mixed && SkipEnabled();
}

/// BB_PASS_RECORD_VSHARP: only the skip's replay reads the snapshot, so a shadow record pays
/// nothing. Read once.
bool VsharpEnabled() {
    static const bool enabled = [] {
        return SkipEnabled() && bb_env_on("BB_PASS_RECORD_VSHARP") != 0;
    }();
    return enabled;
}

/// BB_PASS_RECORD_STREAM: stage A wakes on the draw's own record decision (published when its
/// pass closes, certified or not) instead of waiting for the whole submission.
struct SkipWaitContext {
    const SkipDrawSlot* slot;
    u64 packet;
    u64 stamp;
};

bool SkipWaitReady(const void* ctx) {
    const SkipWaitContext& wait = *static_cast<const SkipWaitContext*>(ctx);
    return wait.slot->packet.load(std::memory_order_acquire) == wait.packet &&
           wait.slot->stamp.load(std::memory_order_relaxed) == wait.stamp &&
           wait.slot->decided.load(std::memory_order_acquire) != 0;
}

SkipDecision SkipDraw(u64 packet, u64 stamp, const Gcn::Regs& regs, Gcn::RegDirty& dirty,
                      u64 epoch) {
    SkipDecision decision;
    if (!SkipEnabled() || packet == 0 || stamp == 0 || g_skip_draws == nullptr) {
        return decision;
    }
    const SkipDrawSlot& slot = g_skip_draws[DrawSlotIndex(packet, stamp)];
    bool known = slot.packet.load(std::memory_order_acquire) == packet &&
                 slot.stamp.load(std::memory_order_relaxed) == stamp;
    if (!skip_active.load(std::memory_order_acquire) &&
        BbGnmReady::OverlapPendingForStamp(stamp)) {
        if (BbGnmReady::PassStreamWanted()) {
            // The pool publishes the submission's record prefix as its passes close; wait only
            // for this draw's verdict, bounded by the same per-submission budget.
            if (!(known && slot.decided.load(std::memory_order_acquire) != 0)) {
                const SkipWaitContext wait{&slot, packet, stamp};
                (void)BbGnmReady::WaitOverlapUntil(stamp, &SkipWaitReady, &wait);
                known = slot.packet.load(std::memory_order_acquire) == packet &&
                        slot.stamp.load(std::memory_order_relaxed) == stamp;
            }
        } else if (!known) {
            (void)BbGnmReady::WaitOverlapSubmission(stamp);
            known = slot.packet.load(std::memory_order_acquire) == packet &&
                    slot.stamp.load(std::memory_order_relaxed) == stamp;
        }
    }
    // The cheap answer: no skip is open and this draw cannot start one (unknown packet, a pass
    // the fold did not close certified, or not its first draw). No g_passes walk, no mutex.
    if (!skip_active.load(std::memory_order_acquire) &&
        (!known || slot.candidate.load(std::memory_order_acquire) == 0 ||
         slot.draw.load(std::memory_order_relaxed) != 0)) {
        return decision;
    }
    const u64 pass_number = known ? slot.pass.load(std::memory_order_relaxed) : 0;
    const u32 draw = known ? slot.draw.load(std::memory_order_relaxed) : 0;
    PassSlot* const pass = PassOf(pass_number);
    const bool replayable = known && pass != nullptr &&
                            PassReplayable(*pass, pass_number, stamp, draw, packet);

    std::unique_lock lock{skip_mutex};
    const u64 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    if (skip_state.frame != frame) {
        skip_state.frame = frame;
        skip_state.passes_frame = 0;
    }
    if (skip_state.pass != 0) {
        if (replayable && pass_number == skip_state.pass && draw == skip_state.next_draw &&
            epoch == skip_state.epoch && !dirty.reset) {
            // Another draw of the pinned pass: stage A's dirty mask is cumulative (it is never
            // cleared here, the changes still have to reach the next real packet), so only the
            // blocks whose words really moved are stored for the replay.
            u32 begin = 0;
            u32 end = 0;
            NoteDrawDelta(*pass, regs, dirty, begin, end);
            pass->draws[draw].dyn_begin = begin;
            pass->draws[draw].dyn_end = end;
            pass->draws[draw].has_dynamic_clip_planes = HasDynamicClipPlanes(regs);
            pass->skip_draws = draw + 1;
            skip_state.next_draw = draw + 1;
            skip_counters.draws.fetch_add(1, std::memory_order_relaxed);
            if (draw + 1 >= pass->num_draws) {
                pass->replay_limit = pass->num_draws;
                pass->stage_a_done.store(true, std::memory_order_release);
                skip_cv.notify_all();
                skip_state.pass = 0;
                skip_state.next_draw = 0;
                skip_state.epoch = 0;
                skip_active.store(false, std::memory_order_release);
            }
            decision.action = SkipAction::Draw;
            decision.pass = pass_number;
            return decision;
        }
        FlushOpenSkipLocked();
    }
    if (!replayable || draw != 0) {
        return decision;
    }
    if (MaxPasses() != 0 && skip_state.passes_frame >= MaxPasses()) {
        skip_counters.budget.fetch_add(1, std::memory_order_relaxed);
        decision.action = SkipAction::Refused;
        return decision;
    }
    if (pass->pinned.exchange(true, std::memory_order_acquire)) {
        skip_counters.refused.fetch_add(1, std::memory_order_relaxed);
        decision.action = SkipAction::Refused;
        return decision;
    }
    pass->skip_draws = 1;
    pass->draws[0].has_dynamic_clip_planes = HasDynamicClipPlanes(regs);
    pass->dyn_blocks.clear();
    pass->dyn_words.clear();
    pass->seen_blocks.clear();
    pass->seen_words.clear();
    NoteMarkerBlocks(*pass, regs, dirty);
    if (pass->num_draws <= 1) {
        pass->replay_limit = 1;
        pass->stage_a_done.store(true, std::memory_order_release);
        skip_state.pass = 0;
        skip_state.next_draw = 0;
        skip_state.epoch = 0;
        skip_active.store(false, std::memory_order_release);
    } else {
        pass->replay_limit = 0;
        pass->stage_a_done.store(false, std::memory_order_relaxed);
        skip_state.pass = pass_number;
        skip_state.next_draw = 1;
        skip_state.epoch = epoch;
        skip_active.store(true, std::memory_order_release);
    }
    skip_counters.passes.fetch_add(1, std::memory_order_relaxed);
    skip_counters.draws.fetch_add(1, std::memory_order_relaxed);
    ++skip_state.passes_frame;
    decision.action = SkipAction::Marker;
    decision.pass = pass_number;
    return decision;
}

void FlushOpenSkip() {
    // The draw path calls this on every draw that does not go through SkipDraw: the atomic keeps
    // the closed case (no skip open) off the mutex entirely.
    if (!SkipEnabled() || !skip_active.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lock{skip_mutex};
    FlushOpenSkipLocked();
}

/// BB_VK_GAME_SECONDARIES: whether the pass after its opening draw may be recorded into a
/// secondary command buffer (the inheritance formats are taken from the live state later).
struct SecondaryPlan {
    bool ok = false;
};

/// The register words PassTargetFastPath::Matches compares against the pass-opening draw's
/// snapshot: a change to any of them on a tail draw forces TryFastPassTargets and
/// FastPassBeginUsable off the fast path and aborts a secondary capture with PassBegin.
const DynamicStateWordMask& FastPassTargetWords() {
    static const DynamicStateWordMask mask = [] {
        const auto regs = std::make_unique<Gcn::Regs>();
        DynamicStateWordMask words;
        const auto* const base = reinterpret_cast<const u8*>(regs->reg_array.data());
        const auto mark = [&](const auto& field) {
            const size_t first = size_t(reinterpret_cast<const u8*>(&field) - base) / sizeof(u32);
            const size_t count = (sizeof(field) + sizeof(u32) - 1) / sizeof(u32);
            for (size_t word = first; word < first + count; ++word) {
                words.set(word);
            }
        };
        mark(regs->color_buffers);
        mark(regs->color_control);
        mark(regs->color_target_mask);
        mark(regs->depth_render_control);
        mark(regs->depth_control);
        mark(regs->depth_buffer);
        mark(regs->depth_view);
        mark(regs->depth_htile_data_base);
        mark(regs->viewports[0]);
        mark(regs->viewport_control);
        mark(regs->clipper_control);
        return words;
    }();
    return mask;
}

const DynamicStateBlockMask& FastPassTargetBlocks() {
    static const DynamicStateBlockMask mask = [] {
        const DynamicStateWordMask& words = FastPassTargetWords();
        DynamicStateBlockMask blocks;
        for (size_t word = 0; word < Gcn::Regs::NumRegs; ++word) {
            if (words.test(word)) {
                blocks.set(word / Gcn::RegDirty::BlockWords);
            }
        }
        return blocks;
    }();
    return mask;
}

SecondaryPlan PlanSecondaries(const PassSlot& pass, u32 limit, Rasterizer& rasterizer,
                              Scheduler& scheduler, const Gcn::Regs& regs,
                              std::span<const u16> dyn_blocks, std::span<const u32> dyn_words,
                              bool prep_ran, const V2Ready::GpuPrepBatch& prep_batch,
                              std::span<const u32> prep_index) {
    SecondaryPlan plan;
    if (!VkGameSecondaries::Enabled() || scheduler.InStream() || limit < 4 ||
        limit != pass.num_draws) {
        return plan;
    }
    const auto refuse = [&]() {
        VkGameSecondaries::NoteRefused();
        return plan;
    };
    if (!scheduler.IsRendering() || scheduler.PreludeOpen() || scheduler.HasCarriedScope() ||
        scheduler.SecondaryAborted()) {
        return refuse();
    }
    if (V2Ready::HasPendingWork() || V2Ready::NeedsEpochSync()) {
        return refuse();
    }
    auto& buffer_cache = rasterizer.GetBufferCache();
    if (buffer_cache.HasPendingMaintenanceForSecondary()) {
        return refuse();
    }
    const auto* first_pipe = reinterpret_cast<const GraphicsPipeline*>(pass.draws[0].pipeline);
    if (!first_pipe || !first_pipe->UsesReady() || !first_pipe->VertexPulled()) {
        return refuse();
    }
    const auto* first = first_pipe;
    if (!ReplayableStages(*first) || !rasterizer.FastPassBeginUsable(first) ||
        !V2Ready::RecordAllowed(*first, pass.draws[0].ready_inv_epoch,
                                pass.draws[0].ready_req_seq)) {
        return refuse();
    }
    const bool has_cb0 = static_cast<bool>(regs.color_buffers[0]);
    if (has_cb0 && FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
        return refuse();
    }
    if (regs.color_control.degamma_enable || regs.depth_render_control.depth_clear_enable ||
        regs.depth_render_control.stencil_clear_enable) {
        return refuse();
    }
    const u32 published_epoch = V2Ready::PublishedEpoch();
    const u64 index_generation = V2Ready::IndexGeneration();
    const bool gpu_prep_usable = V2Ready::GpuFlatPrepUsable();
    const bool index_usable = V2Ready::IndexUsable();
    const auto* const reg_words = reinterpret_cast<const u8*>(regs.reg_array.data());
    const size_t idx_type_word =
        static_cast<size_t>(reinterpret_cast<const u8*>(&regs.index_buffer_type) - reg_words) /
        sizeof(u32);
    const size_t idx_base_word =
        static_cast<size_t>(reinterpret_cast<const u8*>(&regs.index_base_address) - reg_words) /
        sizeof(u32);
    const size_t index_type_word = idx_type_word;
    const size_t index_base_word = idx_base_word;
    Gcn::IndexBufferType index_buffer_type = regs.index_buffer_type;
    Gcn::IndexBufferBase index_base_address = regs.index_base_address;
    const DynamicStateWordMask& target_words = FastPassTargetWords();
    const DynamicStateBlockMask& target_blocks = FastPassTargetBlocks();

    for (u32 d = 1; d < limit; ++d) {
        const DrawEntry& entry = pass.draws[d];
        const auto* pipeline = reinterpret_cast<const GraphicsPipeline*>(entry.pipeline);
        if (pipeline == nullptr || !pipeline->UsesReady() || !pipeline->VertexPulled() ||
            !ReplayableStages(*pipeline) ||
            !SameRenderingFormats(first->GetGraphicsKey(), pipeline->GetGraphicsKey()) ||
            first->GetGraphicsKey().motion_vectors != pipeline->GetGraphicsKey().motion_vectors ||
            entry.index_epoch != published_epoch ||
            !V2Ready::RecordAllowed(*pipeline, entry.ready_inv_epoch, entry.ready_req_seq)) {
            return refuse();
        }
        const bool has_pre_gpu =
            prep_ran && d < prep_index.size() && prep_index[d] != ~0u &&
            prep_batch.draws[prep_index[d]].enabled && prep_batch.draws[prep_index[d]].gpu &&
            prep_batch.draws[prep_index[d]].table_epoch == published_epoch;
        if (gpu_prep_usable) {
            if (!has_pre_gpu) {
                return refuse();
            }
        } else if (index_usable) {
            if (!entry.index_valid || entry.index_generation != index_generation) {
                return refuse();
            }
        }
        for (u32 b = entry.dyn_begin; b < entry.dyn_end; ++b) {
            if (b >= dyn_blocks.size() ||
                (size_t(b) + 1) * Gcn::RegDirty::BlockWords > dyn_words.size()) {
                return refuse();
            }
            const u16 block = dyn_blocks[b];
            const size_t first_word = size_t(block) * Gcn::RegDirty::BlockWords;
            const u32* const dst = regs.reg_array.data() + first_word;
            const u32* const src = dyn_words.data() + size_t(b) * Gcn::RegDirty::BlockWords;
            if (target_blocks.test(block)) {
                for (u32 w = 0; w < Gcn::RegDirty::BlockWords; ++w) {
                    if (target_words.test(first_word + w) && dst[w] != src[w]) {
                        return refuse();
                    }
                }
            }
            if (index_type_word >= first_word &&
                index_type_word < first_word + Gcn::RegDirty::BlockWords) {
                std::memcpy(&index_buffer_type, &src[index_type_word - first_word],
                            sizeof(index_buffer_type));
            }
            for (size_t w = 0; w < sizeof(index_base_address) / sizeof(u32); ++w) {
                const size_t word = index_base_word + w;
                if (word >= first_word && word < first_word + Gcn::RegDirty::BlockWords) {
                    std::memcpy(reinterpret_cast<u8*>(&index_base_address) + w * sizeof(u32),
                                &src[word - first_word], sizeof(u32));
                }
            }
        }
        if (entry.op == 0x27) {
            index_base_address.base_addr_lo = u32(entry.index_addr);
            index_base_address.base_addr_hi = u8(entry.index_addr >> 32);
        }
        if (entry.op == 0x27 || entry.op == 0x35) {
            const bool index16 = index_buffer_type.index_type == Gcn::IndexType::Index16;
            const u32 index_size = index16 ? sizeof(u16) : sizeof(u32);
            const u32 index_offset = entry.op == 0x35 ? entry.index_offset : 0;
            const VAddr index_addr =
                index_base_address.Address<VAddr>() + u64(index_offset) * index_size;
            const u32 byte_size = entry.count * index_size;
            if (byte_size == 0 || !buffer_cache.TryObtainReadOnly(index_addr, byte_size)) {
                return refuse();
            }
        }
    }
    plan.ok = true;
    return plan;
}

u32 Replay(u64 number, Rasterizer& rasterizer, Gcn::Regs& regs, bool light) {
    if (!Enabled()) {
        return 0;
    }
    PassSlot* const pass = PassOf(number);
    if (pass == nullptr || !pass->pinned.load(std::memory_order_acquire)) {
        skip_counters.replay_fail.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    // The deltas and the per-draw ranges are written under skip_mutex; the wait is bounded
    // because stage A may never reach the record's last draw (a predicated or filtered draw).
    // What it reached is replayed; the rest of the pass takes the ordinary path.
    thread_local std::vector<u16> tls_blocks;
    thread_local std::vector<u32> tls_words;
    u32 limit = 0;
    {
        std::unique_lock lock{skip_mutex};
        if (!pass->stage_a_done.load(std::memory_order_acquire)) {
            skip_cv.wait_for(lock, std::chrono::milliseconds(50), [&] {
                return pass->stage_a_done.load(std::memory_order_acquire);
            });
        }
        const bool done = pass->stage_a_done.load(std::memory_order_acquire);
        limit = pass->replay_limit != 0
                    ? pass->replay_limit
                    : (done ? pass->num_draws : pass->skip_draws);
        limit = std::min(limit, pass->num_draws);
        if (!done && skip_state.pass == number) {
            // The record's last draw never came: stage A's cut is not this pass's. Stop stage A
            // from skipping any more draws here — the draws below are the skipped prefix this
            // replay records, the rest of the pass takes the ordinary path. Under skip_mutex so
            // stage A cannot append a delta after the snapshot.
            pass->replay_limit = limit;
            skip_state.pass = 0;
            skip_state.next_draw = 0;
            skip_state.epoch = 0;
            skip_active.store(false, std::memory_order_release);
        }
        u32 blocks = 0;
        for (u32 d = 0; d < limit; ++d) {
            blocks = std::max(blocks, pass->draws[d].dyn_end);
        }
        const size_t copied = std::min<size_t>(blocks, pass->dyn_blocks.size());
        tls_blocks.assign(pass->dyn_blocks.begin(), pass->dyn_blocks.begin() + copied);
        const size_t words =
            std::min<size_t>(copied * Gcn::RegDirty::BlockWords, pass->dyn_words.size());
        tls_words.assign(pass->dyn_words.begin(), pass->dyn_words.begin() + words);
    }
    if (limit == 0) {
        pass->pinned.store(false, std::memory_order_release);
        skip_counters.replay_fail.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    Scheduler& scheduler = rasterizer.GetScheduler();
    // The register epoch the dynamic-state cache compares: unique per replay, advanced when the
    // replayed deltas touch a word UpdateDynamicState reads (the tracker belongs to stage A).
    static std::atomic<u64> replay_epoch{1ull << 62};
    u64 dyn_epoch = replay_epoch.fetch_add(1, std::memory_order_relaxed);
    u32 replayed = 0;
    // BB_V2_GPU_FLAT_PREP: prepare and dispatch every Ready draw's row of this pass before its
    // opening draw opens the render pass. Each draw then reads its device-local row whether it is
    // replayed inline on the primary or recorded into the BB_VK_GAME_SECONDARIES capture (a
    // secondary cannot hold a compute dispatch or its barriers); without this batch every draw
    // after the opening one would build a host row at the record phase.
    thread_local V2Ready::GpuPrepBatch tls_prep_batch;
    thread_local std::vector<u32> tls_prep_index;
    V2Ready::GpuPrepBatch& prep_batch = tls_prep_batch;
    std::vector<u32>& prep_index = tls_prep_index;
    bool prep_ran = false;
    const bool at_pass_boundary = !scheduler.IsRendering() && !scheduler.PreludeOpen() &&
                                  !scheduler.InSecondary() && !scheduler.InStream() &&
                                  !scheduler.SecondaryAborted();
    const bool prep_wanted = V2Ready::GpuFlatPrepUsable() && limit > 0 && at_pass_boundary;
    const bool secondaries_candidate =
        VkGameSecondaries::Enabled() && limit >= 4 && limit == pass->num_draws && at_pass_boundary;
    if (prep_wanted || secondaries_candidate) {
        // Settle deferred operations, residency housekeeping and the Ready Set 2 tables before
        // any draw of the pass is recorded (no pass is open yet, so dispatches, uploads and
        // barriers land on the primary outside the render pass).
        scheduler.PopPendingOperations();
        rasterizer.GetBufferCache().PrepareBindingLookups();
        (void)V2Ready::PreparePass(rasterizer);
    }
    if (prep_wanted) {
        if (!scheduler.SecondaryAborted() && !V2Ready::HasPendingWork() &&
            !V2Ready::NeedsEpochSync()) {
            V2Ready::GpuPrepBatchBegin(prep_batch);
            prep_index.assign(limit, ~0u);
            const bool verify = ShaderV2::ReadyGpuFlatPrepVerify();
            const u32 page_shift = rasterizer.GetPipelineCache().GetProfile().sparse_page_shift;
            for (u32 d = 0; d < limit; ++d) {
                const DrawEntry& entry = pass->draws[d];
                const auto* pipeline =
                    reinterpret_cast<const GraphicsPipeline*>(entry.pipeline);
                if (pipeline == nullptr || !pipeline->UsesReady() ||
                    entry.has_dynamic_clip_planes || entry.index_epoch != V2Ready::PublishedEpoch() ||
                    !ReplayableStages(*pipeline)) {
                    // Not a draw this path may prepare: it keeps the ordinary record, exactly as
                    // a draw the admission refused at draw time would.
                    continue;
                }
                // The record's user data, not the live stage tables: the replay must not read the
                // game's SRT for a skipped draw (the same rule the V# snapshot follows).
                std::array<u32, 16> vs_ud{};
                std::array<u32, 16> ps_ud{};
                std::array<std::array<u32, 16>, 3> aux_ud{};
                std::copy_n(entry.vs_ud.begin(), vs_ud.size(), vs_ud.begin());
                std::copy_n(entry.ps_ud.begin(), ps_ud.size(), ps_ud.begin());
                // HS and GS never coexist and both live in aux_ud[0] of the record; the hardware
                // VS serving as DS is aux_ud[1]. This is the mapping the replay's ud snapshots
                // use below, keyed by ReadyAuxSlot* for the compute plan.
                aux_ud[Shader::AbiV2::ReadyAuxSlotHull] = entry.aux_ud[0];
                aux_ud[Shader::AbiV2::ReadyAuxSlotDomain] = entry.aux_ud[1];
                aux_ud[Shader::AbiV2::ReadyAuxSlotGeometry] = entry.aux_ud[0];
                if (pipeline->GetGraphicsKey().motion_vectors != 0 &&
                    ShaderV2::ReadyMotionParamFromRowWanted()) {
                    continue;
                }
                V2Ready::GpuPrepDraw prep;
                if (!V2Ready::GpuPrepPrepare(rasterizer, *pipeline, vs_ud, ps_ud, aux_ud,
                                             V2Ready::PublishedEpoch(),
                                             V2Ready::PublishedTableMasks(), page_shift, verify,
                                             prep)) {
                    continue;
                }
                if (verify) {
                    // The compute shader compares each row against the CPU's; the reference row
                    // must exist before the dispatch publishes its input record. The CPU builds
                    // it from the record's user data and V# snapshot, exactly as the replay of
                    // this draw would: the live stage tables belong to another packet by now.
                    std::array<Shader::Info::UdSnapshot, Shader::Info::MaxUdSnapshots> snapshots{};
                    const u32 num_stages = BuildDrawUdSnapshots(entry, *pipeline, snapshots);
                    std::span<const Gcn::Buffer> vsharps{};
                    if (entry.vsharp_count != 0) {
                        const size_t begin = entry.vsharp_begin;
                        if (begin + entry.vsharp_count > pass->vsharps.size()) {
                            continue; // the V# snapshot is gone: the replay cannot use this draw
                        }
                        vsharps = std::span<const Gcn::Buffer>{pass->vsharps.data() + begin,
                                                               entry.vsharp_count};
                    }
                    if (!rasterizer.PrepareVerifyReferenceRowFor(*pipeline, snapshots.data(),
                                                                 num_stages, vsharps, prep)) {
                        // A matched descriptor without a mirror entry, or a row the CPU cannot
                        // build: the ordinary record path takes the draw (and its non-Ready twin
                        // when the index gate refuses it); the batch must not dispatch a row the
                        // shader would verify against nothing.
                        continue;
                    }
                }
                const u32 index = V2Ready::GpuPrepBatchAdd(prep_batch, prep);
                if (index != ~0u) {
                    prep_index[d] = index;
                }
            }
            if (!prep_batch.draws.empty()) {
                // A prefix the row arena cannot hold is dispatched all the same; its tail keeps
                // gpu == false and falls back to a host row at the record phase.
                (void)V2Ready::GpuPrepBatchDispatch(prep_batch, rasterizer, scheduler);
            }
            prep_ran = true;
        }
    }
    // BB_VK_GAME_SECONDARIES: the pass's opening draw resolves the render targets and begins the
    // pass on the primary; every later draw of the pass may be recorded into one native
    // secondary command buffer. Nothing is declared on the primary's opening pass: Vulkan 1.3
    // without VK_KHR_maintenance7 forbids mixing inline draws and executeCommands in one
    // rendering instance, so a successful capture closes that pass and re-begins it for the
    // secondary only (VkGameSecondaries::Execute).
    const auto replay_one = [&](u32 d) -> bool {
        const DrawEntry& entry = pass->draws[d];
        const GraphicsPipeline* pipeline =
            reinterpret_cast<const GraphicsPipeline*>(entry.pipeline);
        Vulkan::V2Ready::IndexBlock index{};
        const Vulkan::V2Ready::IndexBlock* index_ptr = nullptr;
        if (entry.index_valid) {
            std::memcpy(index.image.data(), entry.index_image.data(), sizeof(index.image));
            std::memcpy(index.sampler.data(), entry.index_sampler.data(), sizeof(index.sampler));
            index.epoch = entry.index_epoch;
            index.generation = entry.index_generation;
            index.valid = true;
            index_ptr = &index;
        }
        // A skipped draw is not admitted again: its image/sampler entries exist in the Ready
        // table only at the epoch its admission ran under. After a table-epoch change the
        // shader's lookup at the push epoch cannot find them, and the replay cannot arm them
        // (it has no admission). Take the recorded pipeline's non-Ready twin: it reads the
        // recorded user data through the plain path, as the draw-time gate does for a draw
        // whose admission no longer names it.
        if (pipeline != nullptr && pipeline->UsesReady() &&
            entry.index_epoch != Vulkan::V2Ready::PublishedEpoch()) {
            if (const GraphicsPipeline* fallback = pipeline->NonReadyFallback();
                fallback != nullptr) {
                pipeline = fallback;
                index_ptr = nullptr;
                skip_counters.replay_plain.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (pipeline == nullptr) {
            return false;
        }
        if (!ReplayableStages(*pipeline)) {
            return false;
        }
        if (d != 0) {
            bool watched_changed = false;
            for (u32 b = entry.dyn_begin; b < entry.dyn_end && b < tls_blocks.size(); ++b) {
                if ((size_t(b) + 1) * Gcn::RegDirty::BlockWords > tls_words.size()) {
                    return false;
                }
                const u16 block = tls_blocks[b];
                u32* const dst =
                    regs.reg_array.data() + size_t(block) * Gcn::RegDirty::BlockWords;
                const u32* const src =
                    tls_words.data() + size_t(b) * Gcn::RegDirty::BlockWords;
                if (DynamicStateBlocks().test(block)) {
                    const size_t first = size_t(block) * Gcn::RegDirty::BlockWords;
                    for (u32 w = 0; w < Gcn::RegDirty::BlockWords; ++w) {
                        if (DynamicStateWords().test(first + w) && dst[w] != src[w]) {
                            watched_changed = true;
                            break;
                        }
                    }
                }
                std::memcpy(dst, src, Gcn::RegDirty::BlockWords * sizeof(u32));
            }
            if (watched_changed) {
                ++dyn_epoch;
            }
        }
        regs.num_indices = entry.count;
        if (entry.op == 0x27) {
            regs.index_base_address.base_addr_lo = u32(entry.index_addr);
            regs.index_base_address.base_addr_hi = u8(entry.index_addr >> 32);
        }
        std::array<Shader::Info::UdSnapshot, Shader::Info::MaxUdSnapshots> snapshots{};
        const u32 num_stages = BuildDrawUdSnapshots(entry, *pipeline, snapshots);
        // BB_PASS_RECORD_VSHARP: the draw's V#s were read when the record was built; the worker
        // installs them as the packet's V#s instead of reading the game's SRT (issue #44).
        std::span<const Gcn::Buffer> vsharps{};
        if (entry.vsharp_count != 0) {
            const size_t begin = entry.vsharp_begin;
            if (begin + entry.vsharp_count > pass->vsharps.size()) {
                return false; // the snapshot is gone: the rest of the pass has no record to replay
            }
            vsharps = std::span<const Gcn::Buffer>{pass->vsharps.data() + begin,
                                                   entry.vsharp_count};
        }
        // BB_V2_GPU_FLAT_PREP: the row the pass batch dispatched before the pass opened. A draw
        // outside the batch (or one whose reservation failed) passes null and keeps the old path
        // (an opening draw's own dispatch, or a host row inside an open pass).
        const Vulkan::V2Ready::GpuPrepDraw* pre_dispatched = nullptr;
        if (prep_ran && prep_index[d] != ~0u) {
            pre_dispatched = &prep_batch.draws[prep_index[d]];
        }
        rasterizer.ReplayRecordedDraw(pipeline, snapshots.data(), num_stages, index_ptr,
                                      entry.op == 0x27 || entry.op == 0x35,
                                      entry.op == 0x35 ? entry.index_offset : 0,
                                      entry.ready_inv_epoch, entry.ready_req_seq, dyn_epoch,
                                      light, vsharps, pre_dispatched);
        return true;
    };
    if (limit != 0 && replay_one(0)) {
        ++replayed;
    }
    u32 next = replayed != 0 ? 1u : limit;
    if (next == 1 && secondaries_candidate) {
        // The opening draw bumped the buffer cache's packet epoch; settle it before preflight
        // and the capture's index-buffer lookups check HasPendingMaintenanceForSecondary().
        scheduler.PopPendingOperations();
        rasterizer.GetBufferCache().PrepareBindingLookups();
        const SecondaryPlan secondary_plan =
            PlanSecondaries(*pass, limit, rasterizer, scheduler, regs, tls_blocks, tls_words,
                            prep_ran, prep_batch, prep_index);
        if (secondary_plan.ok) {
            const RenderState primary_state = scheduler.GetRenderState();
            // The inheritance info repeats the pass the opening draw opened, not the pipeline key's
            // idea of it: the live state knows which colour slots have a view and whether the
            // instance has depth/stencil at all (06774/06775).
            const auto* first = reinterpret_cast<const GraphicsPipeline*>(pass->draws[0].pipeline);
            PipelineRenderingFormats formats{};
            const bool formats_fit =
                first != nullptr && Vulkan::FillInheritanceRenderingFormats(
                                        scheduler.GetInstance(), first->GetGraphicsKey(),
                                        primary_state, formats);
            if (!formats_fit) {
                Vulkan::VkGameSecondaries::NoteRefused();
            } else if (Vulkan::VkGameSecondaries::Begin(scheduler, scheduler.GetInstance(),
                                                        formats)) {
                const Gcn::Regs regs_before_capture = regs;
                const u32 replayed_before_capture = replayed;
                u32 d = 1;
                for (; d < limit; ++d) {
                    // A command the secondary cannot hold (a copy, a barrier, a target change) has
                    // already refused the capture: nothing after it may be recorded.
                    if (scheduler.SecondaryAborted()) {
                        break;
                    }
                    const DrawEntry& entry = pass->draws[d];
                    const GraphicsPipeline* pipeline =
                        reinterpret_cast<const GraphicsPipeline*>(entry.pipeline);
                    // PlanSecondaries already verified RecordAllowed and pre-dispatched rows for
                    // every draw of this pass after PreparePass; stage A queuing admissions for
                    // future passes in the background must not abort an active capture unless the
                    // bindless epoch itself moved (NeedsEpochSync).
                    if (pipeline == nullptr || !pipeline->UsesReady() ||
                        !pipeline->VertexPulled() ||
                        entry.index_epoch != Vulkan::V2Ready::PublishedEpoch() ||
                        Vulkan::V2Ready::NeedsEpochSync() || !ReplayableStages(*pipeline) ||
                        !replay_one(d) || scheduler.SecondaryAborted() ||
                        Vulkan::V2Ready::NeedsEpochSync()) {
                        break;
                    }
                    ++replayed;
                }
                if (d == limit && !scheduler.SecondaryAborted() &&
                    !Vulkan::V2Ready::NeedsEpochSync() &&
                    Vulkan::VkGameSecondaries::Execute(scheduler, primary_state, limit - 1)) {
                    next = limit;
                } else {
                    // Nothing was recorded on the primary for these draws: put the registers back
                    // where the opening draw left them and replay the tail inline.
                    Vulkan::VkGameSecondaries::Abort(scheduler, primary_state);
                    regs = regs_before_capture;
                    replayed = replayed_before_capture;
                }
            }
        }
    }
    for (u32 d = next; d < limit; ++d) {
        if (!replay_one(d)) {
            break;
        }
        ++replayed;
    }
    scheduler.SetNextPassSecondaryContents(false);
    Shader::Info::num_ud_snapshots = 0;
    ++Shader::Info::ud_snapshot_epoch;
    pass->pinned.store(false, std::memory_order_release);
    if (replayed == 0) {
        skip_counters.replay_fail.fetch_add(1, std::memory_order_relaxed);
    } else if (light) {
        skip_counters.replay_worker.fetch_add(1, std::memory_order_relaxed);
    } else {
        skip_counters.replay_sequencer.fetch_add(1, std::memory_order_relaxed);
    }
    return replayed;
}

void SetCache(PipelineCache* bine_cache) {
    cache.store(bine_cache, std::memory_order_release);
}

void InsertRecorded(const PassDraw& draw, const ReadyKeyShadow::RecordKey& key, u64 signature) {
    if (!Enabled()) {
        return;
    }
    const u64 t0 = __rdtsc();
    ++counters.draws;
    if (!cut.open || signature != cut.signature || (SkipEnabled() && draw.stamp != cut.stamp)) {
        StartPass(signature, draw);
    }
    PassSlot* pass = PassOf(cut.number);
    if (pass == nullptr) {
        counters.producer_cycles += __rdtsc() - t0;
        return;
    }
    DrawEntry entry;
    entry.packet = draw.packet;
    entry.stamp = draw.stamp;
    entry.op = draw.op;
    entry.count = draw.count;
    entry.index_offset = draw.index_offset;
    entry.index_addr = draw.index_addr;
    entry.ready = draw.ready ? 1 : 0;
    entry.vs_valid = draw.vs_ud_valid;
    entry.ps_valid = draw.ps_ud_valid;
    entry.vs_lib = draw.vs_ud_lib;
    entry.ps_lib = draw.ps_ud_lib;
    entry.vs_ud = draw.vs_ud;
    entry.ps_ud = draw.ps_ud;
    entry.aux_ud = draw.aux_ud;
    entry.vs_pgm = draw.vs_pgm;
    entry.ps_pgm = draw.ps_pgm;
    entry.aux_pgm = draw.aux_pgm;
    if (entry.vs_valid == 0 && entry.ps_valid == 0) {
        ++counters.no_ud;
    }
    entry.ready_inv_epoch = V2Ready::InvalidationEpoch();
    entry.index_epoch = V2Ready::PublishedEpoch();
    // The fold runs on its own thread and holds no admission slot: read the draw's slot under
    // its seqlock by (packet, stamp). The required table sequence is the replay's admission key.
    bool slot_read = false;
    BineReadyIndexBlock index{};
    if (draw.ready && draw.packet != 0) {
        slot_read =
            BbGnmReady::ReadSlotForRecord(draw.packet, draw.stamp, entry.ready_req_seq, index);
    }
    if (slot_read && index.valid != 0) {
        std::memcpy(entry.index_image.data(), index.image, sizeof(entry.index_image));
        std::memcpy(entry.index_sampler.data(), index.sampler, sizeof(entry.index_sampler));
        entry.index_epoch = index.epoch;
        entry.index_generation = index.generation;
        entry.index_valid = 1;
    }
    entry.draw_class = ClassOk;
    if (!key.valid) {
        entry.draw_class = ClassNoKey;
        no_key_reasons[NoKeyReasonOf(draw)].fetch_add(1, std::memory_order_relaxed);
    } else if (!KeyReady(key)) {
        entry.draw_class = ClassNotReady;
        not_ready_reasons[NotReadyReasonOf(key)].fetch_add(1, std::memory_order_relaxed);
    } else if (!draw.ready) {
        // The key names a Ready variant, but the record's admission refused this draw: stage A
        // would not have chosen it, so it cannot be replayed from the record.
        entry.draw_class = ClassRefused;
    } else if (!slot_read) {
        // The admission the draw names is not readable any more (a reused slot): the replay
        // would have no table sequence to admit its draws with.
        entry.draw_class = ClassNoSlot;
    } else if (const u8 refusal = PlainRefusalOf(draw, key, MotionAllowed()); refusal != PlainOk) {
        // Indirect/clear/resolve/display/motion: stage A does not hand it to the light recorder,
        // and the whole pass must stay on the ordinary path.
        plain_refusals[refusal].fetch_add(1, std::memory_order_relaxed);
        entry.draw_class = ClassNotPlain;
    } else {
        entry.key_hash = std::hash<GraphicsPipelineKey>{}(key.key);
        PipelineCache* const pcache = cache.load(std::memory_order_acquire);
        if (!pcache) {
            entry.draw_class = ClassNoCache;
        } else {
            bool busy = false;
            const u64 t_begin = __rdtsc();
            const GraphicsPipeline* const hit = pcache->FindGraphicsPipeline(key.key, &busy);
            counters.search_cycles += __rdtsc() - t_begin;
            ++counters.search_calls;
            if (busy) {
                entry.draw_class = ClassBusy;
            } else if (!hit || !hit->NonReadyFallback()) {
                entry.draw_class = ClassMissing;
            } else if (!hit->UsesReady()) {
                entry.draw_class = ClassNotReadyPipeline;
            } else if (!ReplayableStages(*hit)) {
                plain_refusals[PlainStages].fetch_add(1, std::memory_order_relaxed);
                entry.draw_class = ClassNotPlain;
            } else {
                entry.pipeline = reinterpret_cast<u64>(hit);
            }
        }
    }
    // BB_PASS_RECORD_VSHARP: the V#s are read here, while the draw's admission slot is still the
    // draw's; a pool worker replaying the pass must never read the game's SRT afterwards (issue
    // #44). A snapshot that cannot be read or verified makes the draw not replayable.
    std::array<Gcn::Buffer, 16> vsharp_storage{};
    std::span<const Gcn::Buffer> vsharps{};
    if (entry.draw_class == ClassOk && VsharpEnabled()) {
        const auto* const recorded_pipe =
            reinterpret_cast<const GraphicsPipeline*>(entry.pipeline);
        if (recorded_pipe != nullptr && recorded_pipe->VertexPulled()) {
            ++counters.vsharp_draws;
            entry.vsharp_captured = 1;
        } else {
            u32 vsharp_count = 0;
            const BbGnmReady::VertexSharpState snapshot =
                BbGnmReady::ReadVertexSharpsForRecord(draw, vsharp_storage, vsharp_count);
            if (snapshot == BbGnmReady::VertexSharpState::kMissing) {
                entry.draw_class = ClassVsharp;
                ++counters.vsharp_fail;
            } else {
                ++counters.vsharp_draws;
                counters.vsharp_values += vsharp_count;
                entry.vsharp_captured = 1;
                vsharps = std::span<const Gcn::Buffer>{vsharp_storage.data(), vsharp_count};
            }
        }
    }
    (void)PlaceDraw(pass, signature, draw, entry, vsharps);
    counters.producer_cycles += __rdtsc() - t0;
}

const char* TestPlainRefusal(const PassDraw& draw, const ReadyKeyShadow::RecordKey& key,
                             bool allow_motion) {
    return PlainRefusalName(PlainRefusalOf(draw, key, allow_motion));
}

void TestRecordDraw(u64 packet, u64 stamp, u64 signature, u8 draw_class) {
    if (!Enabled()) {
        return;
    }
    PassDraw draw;
    draw.packet = packet;
    draw.stamp = stamp;
    draw.op = 0x2D; // a direct draw: the record's own cut, without the pipeline lookup
    if (!cut.open || signature != cut.signature || (SkipEnabled() && draw.stamp != cut.stamp)) {
        StartPass(signature, draw);
    }
    PassSlot* pass = PassOf(cut.number);
    if (pass == nullptr) {
        return;
    }
    DrawEntry entry;
    entry.packet = packet;
    entry.stamp = stamp;
    entry.op = draw.op;
    entry.draw_class = draw_class;
    (void)PlaceDraw(pass, signature, draw, entry, {});
}

void NoteRecordedEvent(const PassEvent& event) {
    if (!Enabled()) {
        return;
    }
    switch (event.cls) {
    case BbGnmShadow::PassEventTask:
        ClosePass(true);
        break;
    case BbGnmShadow::PassEventZpass:
        // Only an occlusion event the port translates becomes a task on stage B.
        if (Rasterizer::OcclusionTranslated()) {
            ClosePass(true);
        }
        break;
    case BbGnmShadow::PassEventDispatch:
    case BbGnmShadow::PassEventIndirect:
    case BbGnmShadow::PassEventBarrier:
        // Stage A would close the pool's pass at this packet (a draw, a dispatch or an ordered
        // barrier cannot be replayed from a draw-only record); the next draw starts a new one.
        ClosePass(false);
        break;
    case BbGnmShadow::PassEventClear:
        if (PassSlot* const pass = cut.open ? PassOf(cut.number) : nullptr) {
            const bool was_certified = pass->certified;
            pass->has_clear = true;
            pass->certified = false;
            if (was_certified) {
                // The clear makes the pass unskippable: end stage A's per-draw waits now.
                PublishPassDecision(*pass);
            }
            // Mixed: the clear invalidates only this subpass; the next Ready draw of the same
            // target pass opens a fresh certified one.
            if (MixedAllowed()) {
                ClosePass(false);
            }
        }
        break;
    case BbGnmShadow::PassEventSubmitEnd:
        if (SkipEnabled()) {
            ClosePass(false);
        }
        break;
    default:
        break;
    }
}

void NotePortTask(const PassPortTask& task) {
    if (!Enabled() || task.stamp == 0) {
        return;
    }
    u64 pass_number = 0;
    if (task.packet != 0) {
        if (const DrawSlot* const slot = FindDrawSlot(task.packet, task.stamp)) {
            pass_number = slot->pass;
        }
    } else {
        const StampPass& stamp = StampPassFor(task.stamp);
        if (stamp.stamp == task.stamp) {
            pass_number = stamp.first_pass;
        }
    }
    if (PassSlot* const pass = PassOf(pass_number)) {
        pass->port_task = true;
        pass->certified = false;
    } else {
        ++counters.port_unresolved;
    }
}

void NoteStageBDraw(u64 pipeline, u64 key_hash, bool has_key, bool b_ready, u64 packet, u64 stamp,
                    bool begins, bool special) {
    if (!Enabled()) {
        return;
    }
    const u64 t0 = __rdtsc();
    ++counters.join_calls;
    StampPass& stamp_pass = StampPassFor(stamp);
    if (packet == 0 || special) {
        // A packet-less draw, or one FilterDraw handles itself, picks no pipeline on stage B: the
        // pass it sits in can never be replayed. It either belongs to the pass of the draws
        // before it or begins one; a special that still names a recorded packet marks its pass.
        PassSlot* owner = nullptr;
        if (packet != 0) {
            if (const DrawSlot* const slot = FindDrawSlot(packet, stamp)) {
                PassSlot* const pass = PassOf(slot->pass);
                if (pass != nullptr && slot->draw < pass->num_draws) {
                    const DrawEntry& entry = pass->draws[slot->draw];
                    if (entry.packet == packet && entry.stamp == stamp) {
                        owner = pass;
                    }
                }
            }
        }
        if (owner) {
            owner->certified = false;
            owner->special = true;
            stamp_pass.last_pass = owner->number;
        } else if (begins) {
            stamp_pass.special_pending = true;
        } else if (PassSlot* const prev_pass = PassOf(stamp_pass.last_pass)) {
            prev_pass->certified = false;
            prev_pass->special = true;
        } else {
            ++counters.b_special_unresolved;
        }
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    const DrawSlot* const slot = FindDrawSlot(packet, stamp);
    if (slot == nullptr) {
        ++counters.b_no_record;
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    PassSlot* const pass = PassOf(slot->pass);
    if (pass == nullptr || slot->draw >= pass->num_draws) {
        ++counters.b_stale;
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    DrawEntry& entry = pass->draws[slot->draw];
    if (entry.packet != packet || entry.stamp != stamp) {
        ++counters.b_stale;
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    if (entry.b_joined) {
        ++counters.b_double_join; // never counted twice: the share keeps one join per draw
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    if (stamp_pass.special_pending) {
        stamp_pass.special_pending = false;
        pass->special = true;
        pass->certified = false;
    }
    stamp_pass.last_pass = pass->number;
    entry.b_joined = 1;
    entry.b_pipeline = pipeline;
    entry.b_begins = begins ? 1 : 0;
    entry.b_key_hash = key_hash;
    entry.b_ready = b_ready ? 1 : 0;
    ++pass->joined;
    pass->equal += entry.pipeline == pipeline;
    pass->key_equal += has_key && entry.key_hash == key_hash;
    // A disagreement on a certified draw decides whether S3 may replay the pass: name a few.
    if (entry.pipeline != 0 && entry.pipeline != pipeline) {
        const u64 n = ++counters.b_pointer_diff;
        if (Shadow() && n <= 8) {
            std::printf("Pass record disagreement: draw %#llx stamp %llu pass %llu record %#llx "
                        "key %#llx stage B %#llx key %#llx (ready %u/%u, key hash equal %u)\n",
                        (unsigned long long)packet, (unsigned long long)stamp,
                        (unsigned long long)pass->number, (unsigned long long)entry.pipeline,
                        (unsigned long long)entry.key_hash, (unsigned long long)pipeline,
                        (unsigned long long)key_hash, entry.ready, entry.b_ready,
                        has_key && entry.key_hash == key_hash);
        }
    }
    // A draw's own place in the cut: the first draw of the target pass must begin on both sides,
    // the others must not. A mixed record's continuation subpass starts at draw 0 of its own
    // record without being a pass boundary on stage B.
    const bool record_begins = slot->draw == 0 && !pass->subpass;
    pass->begins_diff += record_begins != begins;
    counters.join_cycles += __rdtsc() - t0;
}

void Report() {
    if (!Enabled()) {
        return;
    }
    const u64 hz = BineHost::TscFrequency();
    const auto pct = [](u64 part, u64 whole) {
        return whole ? 100.0 * double(part) / double(whole) : 0.0;
    };
    struct ReportTotals {
        u64 classes[ClassCount]{};
        u64 passes_seen = 0;
        u64 passes_sound = 0;
        u64 passes_open = 0;
        u64 passes_excluded = 0;
        u64 passes_incomplete = 0;
        u64 passes_late = 0;
        u64 passes_overflow = 0;
        u64 sound_draws = 0;
        u64 sound_joined = 0;
        u64 sound_equal = 0;
        u64 sound_key_equal = 0;
        u64 samples = 0;
    } totals{};
    auto& classes = totals.classes;
    auto& passes_seen = totals.passes_seen;
    auto& passes_sound = totals.passes_sound;
    auto& passes_open = totals.passes_open;
    auto& passes_excluded = totals.passes_excluded;
    auto& passes_incomplete = totals.passes_incomplete;
    auto& passes_late = totals.passes_late;
    auto& passes_overflow = totals.passes_overflow;
    auto& sound_draws = totals.sound_draws;
    auto& sound_joined = totals.sound_joined;
    auto& sound_equal = totals.sound_equal;
    auto& sound_key_equal = totals.sound_key_equal;
    auto& samples = totals.samples;
    const auto sample = [&](const PassSlot& pass, u32 index, u8 cls) {
        if (samples >= 4) {
            return;
        }
        ++samples;
        const DrawEntry& entry = pass.draws[index];
        const bool has_pipe = entry.pipeline != 0;
        const bool is_first = index == 0;
        std::printf("Pass record exception: draw %#llx stamp %llu pass %llu class %s (ready %u, "
                    "found %u, pipeline %#llx, stage B %#llx, begins %u/%u)\n",
                    static_cast<unsigned long long>(entry.packet),
                    static_cast<unsigned long long>(entry.stamp),
                    static_cast<unsigned long long>(pass.number), ClassName(cls), entry.ready,
                    has_pipe, static_cast<unsigned long long>(entry.pipeline),
                    static_cast<unsigned long long>(entry.b_pipeline), is_first, entry.b_begins);
    };
    for (u32 i = 0; i < kPassSlots; ++i) {
        const PassSlot& pass = g_passes[i];
        if (pass.number == 0) {
            continue;
        }
        if (!pass.closed) {
            ++passes_open;
            continue;
        }
        ++passes_seen;
        const bool sound =
            pass.certified && !pass.special && !pass.port_task && pass.begins_diff == 0;
        const bool complete = pass.joined == pass.num_draws && pass.dropped == 0;
        if (pass.overflow) {
            ++passes_overflow;
        }
        if (!sound) {
            ++passes_excluded;
            passes_late += pass.special || pass.port_task;
        } else if (!complete) {
            // Stage B has not joined every draw of the pass yet (it runs behind the fold): the
            // pass is sound but its rate is not taken from a partial join.
            ++passes_incomplete;
        } else {
            ++passes_sound;
            sound_draws += pass.num_draws;
            sound_joined += pass.joined;
            sound_equal += pass.equal;
            sound_key_equal += pass.key_equal;
        }
        for (u32 d = 0; d < pass.num_draws; ++d) {
            const DrawEntry& entry = pass.draws[d];
            u8 cls = entry.draw_class;
            if (cls == ClassOk) {
                if (pass.task_start && !TasksAllowed()) {
                    cls = ClassTaskStart;
                } else if (pass.overflow) {
                    cls = ClassOverflow;
                } else if (pass.special) {
                    cls = ClassSpecial;
                } else if (pass.port_task) {
                    cls = ClassPortTask;
                } else if (!pass.certified) {
                    cls = ClassPassExcluded;
                }
            }
            ++classes[cls];
            if (cls != ClassOk) {
                sample(pass, d, cls);
            }
        }
    }
    const u64 draws = counters.draws;
    const double producer_ns =
        draws && hz ? double(counters.producer_cycles) / double(draws) / double(hz) * 1e9 : 0.0;
    const double search_ns = counters.search_calls && hz
                                 ? double(counters.search_cycles) /
                                       double(counters.search_calls) / double(hz) * 1e9
                                 : 0.0;
    const double join_ns = counters.join_calls && hz
                               ? double(counters.join_cycles) / double(counters.join_calls) /
                                     double(hz) * 1e9
                               : 0.0;
    // A rolling snapshot: the retained slots are scanned again every report, the draw and
    // cost tallies are cumulative, so the rate is not a per-window statistic.
    std::printf("Pass record (%s, retained sample): %llu draws published, %llu passes closed (%llu certified "
                "by the record), %llu draws dropped, %llu too long; retained closed passes %llu, "
                "sound %llu; cost %.1f ns/draw producer, %.1f ns/draw search, %.1f ns/draw join\n",
                Shadow() ? "shadow" : "skip", (unsigned long long)draws,
                (unsigned long long)counters.passes_closed,
                (unsigned long long)counters.passes_certified, (unsigned long long)counters.dropped,
                (unsigned long long)passes_overflow, (unsigned long long)passes_seen,
                (unsigned long long)passes_sound, producer_ns, search_ns, join_ns);
    VkGameSecondaries::Report();
    std::printf("  certified passes: %llu sound (%.1f%% of retained closed), %llu draws; pointer "
                "equal %llu of %llu joined (%.2f%%), key hash equal %llu; gate %.1f%%: %s\n",
                (unsigned long long)passes_sound, pct(passes_sound, passes_seen),
                (unsigned long long)sound_draws, (unsigned long long)sound_equal,
                (unsigned long long)sound_joined, pct(sound_equal, sound_joined),
                (unsigned long long)sound_key_equal, double(kReportGate) / 10.0,
                sound_joined == 0 ? "no data"
                                  : (1000 * sound_equal / sound_joined >= kReportGate ? "PASS"
                                                                                      : "FAIL"));
    std::printf("  not counted: open %llu, incomplete join %llu, late mark %llu; excluded passes "
                "%llu\n",
                (unsigned long long)passes_open, (unsigned long long)passes_incomplete,
                (unsigned long long)passes_late, (unsigned long long)passes_excluded);
    std::printf("  draws by class:");
    for (u32 cls = 0; cls < ClassCount; ++cls) {
        if (classes[cls] != 0) {
            std::printf(" %s %llu;", ClassName(u8(cls)), (unsigned long long)classes[cls]);
        }
    }
    std::printf(" no admission user data %llu; joins: no record %llu, stale %llu; special "
                "without a pass %llu; port task unresolved %llu; pointer differs %llu; joined twice "
                "%llu\n",
                (unsigned long long)counters.no_ud, (unsigned long long)counters.b_no_record,
                (unsigned long long)counters.b_stale,
                (unsigned long long)counters.b_special_unresolved,
                (unsigned long long)counters.port_unresolved,
                (unsigned long long)counters.b_pointer_diff,
                (unsigned long long)counters.b_double_join);
    std::printf("  no key:");
    for (u8 idx = 0; idx < NoKeyReasonCount; ++idx) {
        if (const u64 cnt = no_key_reasons[idx].load(std::memory_order_relaxed); cnt != 0) {
            std::printf(" %s %llu;", NoKeyReasonName(idx), (unsigned long long)cnt);
        }
    }
    std::printf(" not Ready:");
    for (u8 idx = 0; idx < NotReadyReasonCount; ++idx) {
        if (const u64 cnt = not_ready_reasons[idx].load(std::memory_order_relaxed); cnt != 0) {
            std::printf(" %s %llu;", NotReadyReasonName(idx), (unsigned long long)cnt);
        }
    }
    std::printf("\n");
    if (SkipEnabled()) {
        const u64 skip_budget = skip_counters.budget.load(std::memory_order_relaxed);
        const u64 skip_pin = skip_counters.refused.load(std::memory_order_relaxed);
        std::printf("  skip: %llu pass markers, %llu stage A draws skipped, %llu refused (%llu "
                    "budget, %llu pin), %llu ring slots busy; replay %llu worker + %llu "
                    "sequencer, %llu failed, %llu plain twin\n",
                    (unsigned long long)skip_counters.passes.load(std::memory_order_relaxed),
                    (unsigned long long)skip_counters.draws.load(std::memory_order_relaxed),
                    (unsigned long long)(skip_budget + skip_pin),
                    (unsigned long long)skip_budget,
                    (unsigned long long)skip_pin,
                    (unsigned long long)skip_counters.evicted.load(std::memory_order_relaxed),
                    (unsigned long long)skip_counters.replay_worker.load(std::memory_order_relaxed),
                    (unsigned long long)skip_counters.replay_sequencer.load(std::memory_order_relaxed),
                    (unsigned long long)skip_counters.replay_fail.load(std::memory_order_relaxed),
                    (unsigned long long)skip_counters.replay_plain.load(std::memory_order_relaxed));
        std::printf("  plain refused:");
        for (u8 r = PlainOp; r < PlainRefusalCount; ++r) {
            const u64 n = plain_refusals[r].load(std::memory_order_relaxed);
            if (n != 0) {
                std::printf(" %s %llu;", PlainRefusalName(r), (unsigned long long)n);
            }
        }
        std::printf("\n");
        std::printf("  vsharp: %llu draws captured (%llu V#s), %llu refused\n",
                    (unsigned long long)counters.vsharp_draws,
                    (unsigned long long)counters.vsharp_values,
                    (unsigned long long)counters.vsharp_fail);
    }
    std::fflush(stdout);

    // The cumulative cost stays; the window's tallies reset.
    const u64 pd = counters.draws, pc = counters.producer_cycles;
    const u64 sc = counters.search_calls, sy = counters.search_cycles;
    const u64 jc = counters.join_calls, jy = counters.join_cycles;
    counters = Counters{};
    counters.draws = pd;
    counters.producer_cycles = pc;
    counters.search_calls = sc;
    counters.search_cycles = sy;
    counters.join_calls = jc;
    counters.join_cycles = jy;
    for (auto* const n : {&skip_counters.passes, &skip_counters.draws, &skip_counters.refused,
                          &skip_counters.budget, &skip_counters.evicted,
                          &skip_counters.replay_worker, &skip_counters.replay_sequencer,
                          &skip_counters.replay_fail, &skip_counters.replay_plain}) {
        n->store(0, std::memory_order_relaxed);
    }
    for (auto& n : plain_refusals) {
        n.store(0, std::memory_order_relaxed);
    }
    for (auto& n : no_key_reasons) {
        n.store(0, std::memory_order_relaxed);
    }
    for (auto& n : not_ready_reasons) {
        n.store(0, std::memory_order_relaxed);
    }
}

} // namespace Vulkan::PassRecord
