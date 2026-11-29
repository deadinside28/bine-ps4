// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_V2_READY_DRAW_POOL=shadow, stage 2b-2a: the producer of RecordedPass and the dry
// run of the pipeline search.
//
// The fold thread (the libGnm record, BB_GNM_READY_CAPTURE=shadow) publishes every draw with the
// admission slot's stages; ReadyKeyShadow::Build turns that into the GraphicsPipelineKey the draw
// names. This module cuts the recorded stream into passes with the same signature rule as stage B,
// searches each Ready key in the pipeline cache without compiling or waiting, and stores the draw
// with its arguments. Stage B publishes the pipeline it actually picked for the same packet and
// submission stamp; the join checks the signature, the pass boundary, the order, the draw count
// and the pipeline pointer. Nothing here writes commands: a pass is only counted in the class the
// pool will record in 2b-2b when every draw of it is a Ready draw from the record with a found
// pipeline and stage B picked that same pipeline.

#include "render/ready_draw_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "common/types.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "render/pass_pool.h"
#include "render/pipeline.h"
#include "render/pipeline_cache.h"
#include "render/ready_key_shadow.h"
#include "render/shader_v2.h"
#include "shader/abi_v2/bindings.h"
#include "shader/abi_v2/mod_params.h"
#include "shader/info.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "shim/gnm_state.h"

namespace Vulkan::ReadyDrawPool {
namespace {

using BbGnmShadow::PassDraw;
using BbGnmShadow::PassEvent;
using BbGnmShadow::PassPortTask;

#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__aarch64__)
inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

// The ring joins the fold's draws with stage B's; both insert, and Report reads what is left.
// 2^16 slots hold about 36 frames of Bloodborne (1756 draws) even with the fold's lead over
// stage B, enough for a stable per-frame class share; 2^15 kept only half a window and made the
// share a sample of a few frames.
constexpr u32 kRingSlots = 1u << 16;
constexpr u32 kRingMask = kRingSlots - 1;
constexpr u32 kTaskSlots = 1u << 11;
constexpr u32 kSpecialSlots = 1u << 11;

enum FoundState : u8 {
    FoundInvalid = 0,  ///< the record has no key (not Ready, or no admission slot)
    FoundOk = 1,
    FoundMissing = 2,
    FoundBusy = 3,     ///< a writer held the cache lock; not waited for
    FoundNotReady = 4, ///< found, but the pipeline is not a Ready pipeline
    FoundNoCache = 5,  ///< the producer ran before the cache was registered
};

enum Reason : u8 { ReasonNone = 0, ReasonFirst, ReasonTask, ReasonSignature };

struct RecordedDraw {
    std::uint64_t packet = 0;
    std::uint64_t stamp = 0;
    std::uint64_t seq = 0; ///< the fold's draw order
    std::uint64_t signature = 0;
    std::uint64_t found = 0; ///< PipelineCache::FindGraphicsPipeline result
    std::uint64_t key_hash = 0;
    std::uint64_t vs_pgm = 0; ///< program addresses the key's stage hashes were named from
    std::uint64_t ps_pgm = 0;
    std::array<std::uint64_t, 2> aux_pgm{};
    std::uint32_t conditions = 0;   ///< ReadyKeyShadow::ConditionsOfDraw
    std::uint32_t op = 0;           ///< the draw packet's PM4 opcode
    std::uint32_t count = 0;        ///< its index/vertex count
    std::uint32_t index_offset = 0; ///< DRAW_INDEX_OFFSET_2's offset
    std::uint64_t index_addr = 0;   ///< DRAW_INDEX_2's index buffer address
    ReadyKeyShadow::RecordKey key;
    u8 found_state = FoundInvalid;
    u8 begins = 0;
    u8 reason = ReasonNone;
    bool has = false;
};

struct StageBDraw {
    std::uint64_t packet = 0;
    std::uint64_t stamp = 0;
    std::uint64_t seq = 0;
    std::uint64_t pass = 0;
    std::uint64_t signature = 0;
    std::uint64_t pipeline = 0;
    std::uint64_t key_hash = 0;
    GraphicsPipelineKey key;
    u32 refusal = 0; ///< ShaderV2::ReadyRefusal of the final pipeline
    u8 begins = 0;
    u8 reason = ReasonNone;
    u8 oracle = 0;       ///< the pair gate's answer: 0 absent, 1 Ready pair, 2 non-Ready twin
    u8 oracle_match = 0; ///< the record's key with that answer names this draw's key exactly
    bool has = false;
    bool has_key = false;
    bool ready = false;
    bool special = false; ///< a packet-less draw is in this draw's pass
};

struct Slot {
    RecordedDraw r;
    StageBDraw b;
    bool has_r = false;
    bool has_b = false;
};

// Allocated on the first Enabled(), not a static array: the pool is a diagnostic, and 2^16 slots
// are ~54 MiB of BSS whose zero-initialization ran on every start, flag or not.
Slot* g_ring = nullptr;

struct Cut {
    bool open = false;
    bool after_task = false;
    bool special = false; ///< a packet-less draw is in the open pass
    std::uint64_t signature = 0;
    std::uint64_t pass = 0;
    std::uint64_t seq = 0;
};

Cut recorded_cut;
Cut stage_b_cut;

struct PortTask {
    std::uint64_t stamp = 0;
    std::uint64_t packet = 0;
    std::uint64_t kind = 0;
};

std::array<PortTask, kTaskSlots> port_tasks;
std::uint64_t port_tasks_seen = 0;

// Stage B draws without a guest packet key (a Special: clear/resolve/copy, present) have no
// recorded draw to join: the fold only ever sees addresses >= 0x10000. They still belong to a
// stage B pass, and a pass containing one can never be replayed from the record, so its number is
// kept in a ring for the report. The ring spans the process like the slot ring; the pass numbers
// only grow, so a stale entry cannot alias a later pass.
std::array<std::uint64_t, kSpecialSlots> special_passes{};
std::uint64_t special_passes_seen = 0;

struct Counters {
    // Cumulative (cost and the producer's total).
    std::uint64_t producer_draws = 0;
    std::uint64_t producer_cycles = 0;
    std::uint64_t lookup_calls = 0;
    std::uint64_t lookup_cycles = 0;
    // The window (the ring), reset by Report.
    std::uint64_t stage_b_draws = 0;
    std::uint64_t joined = 0;
    std::uint64_t signature_equal = 0;
    std::uint64_t begins_equal = 0;
    std::uint64_t order_inversions = 0;
    std::uint64_t no_record = 0;
    std::uint64_t no_stage_b = 0;
    std::uint64_t record_ready = 0;
    std::uint64_t lookup_hit = 0;
    std::uint64_t lookup_missing = 0;
    std::uint64_t lookup_busy = 0;
    std::uint64_t lookup_not_ready = 0;
    std::uint64_t lookup_no_cache = 0;
    std::uint64_t passes_complete = 0;
    std::uint64_t passes_incomplete_window = 0;
    std::uint64_t candidate_passes = 0;
    std::uint64_t candidate_draws = 0;
    std::uint64_t candidate_oracle_passes = 0; ///< every joined draw's key matched with the oracle
    std::uint64_t candidate_oracle_draws = 0;
    std::uint64_t class_passes = 0;
    std::uint64_t class_draws = 0;
    std::uint64_t fallback_passes = 0;
    std::uint64_t fallback_draws = 0;
    std::uint64_t class_keys_multi = 0;
    std::uint64_t class_multi_draws = 0;
    std::uint64_t class_key_diff = 0;
    std::uint64_t fallback_key_equal = 0; ///< the same key resolved to another pipeline
    std::uint64_t fallback_key_diff = 0;  ///< the record named another key
    std::uint64_t fallback_vs_diff = 0;   ///< ... with another vertex stage state
    std::uint64_t fallback_ps_diff = 0;   ///< ... with another fragment stage state
    std::uint64_t fallback_flags_diff = 0; ///< ... same stage states, other v2 stage flags
    std::uint64_t fallback_formats = 0;    ///< ... stage B's key names vertex formats, the record's not
    std::uint64_t fallback_motion = 0;     ///< ... stage B's key names a motion attachment
    std::uint64_t fallback_other_diff = 0; ///< ... neither of the above (another fixed-function field)
    std::uint64_t miss_same_key = 0;       ///< search missed, but stage B picked the record's key
    std::uint64_t miss_key_diff = 0;       ///< search missed and the record named another key
    std::uint64_t miss_vs_diff = 0;        ///< ... with another vertex stage state
    std::uint64_t miss_ps_diff = 0;        ///< ... with another fragment stage state
    std::uint64_t miss_flags_diff = 0;     ///< ... same stage states, other v2 stage flags
    std::uint64_t miss_formats = 0;        ///< ... stage B's key names vertex formats, the record's not
    std::uint64_t miss_motion = 0;         ///< ... stage B's key names a motion attachment
    std::uint64_t miss_other_diff = 0;     ///< ... another fixed-function field
    std::uint64_t miss_no_b_key = 0;       ///< search missed, stage B has no key to compare
    std::array<std::uint64_t, size_t(ReadyKeyShadow::KfCount)> fallback_field{};
    std::array<std::uint64_t, size_t(ReadyKeyShadow::KfCount)> miss_field{};
    std::uint64_t fallback_unexplained = 0; ///< no field differs, the hashes still do
    std::uint64_t miss_unexplained = 0;
    std::uint64_t fallback_stage_other = 0; ///< a stage hash beyond VS/FS differs
    std::uint64_t miss_stage_other = 0;
    std::uint64_t fallback_v2_modpush = 0; ///< v2_stages differ only in the host injection bit
    std::uint64_t miss_v2_modpush = 0;
    std::uint64_t fallback_v2_other = 0; ///< v2_stages differ in another bit
    std::uint64_t miss_v2_other = 0;
    std::array<std::uint64_t, 32> fallback_v2_bit{}; ///< per differing v2_stages bit
    std::array<std::uint64_t, 32> miss_v2_bit{};
    std::uint64_t fallback_b_ready = 0; ///< key differs and stage B's key is Ready
    std::uint64_t fallback_b_not_ready = 0;
    std::uint64_t miss_b_ready = 0;
    std::uint64_t miss_b_not_ready = 0;
    std::uint64_t ring_keys_multi = 0;    ///< stage B keys naming two pipelines in the window
    std::uint64_t ring_multi_draws = 0;
    std::uint64_t excluded_special = 0;
    std::uint64_t excluded_task = 0;
    std::uint64_t excluded_port_task = 0;
    std::uint64_t excluded_incomplete = 0;
    std::uint64_t excluded_not_ready = 0;
    std::uint64_t excluded_not_found = 0;
    std::uint64_t excluded_begins = 0;
    std::uint64_t port_tasks_unresolved = 0;
    std::uint64_t special_draws = 0; ///< stage B draws without a packet key
    std::uint64_t r_evicted = 0;
    std::uint64_t b_evicted = 0;
    // Stage B's actual pair choice, per draw: which Ready-refusal gate kept it off the Ready
    // pair, and which variant the key names. The refusals are the pipeline's own class
    // (ShaderV2::ReadyRefusal), so a memo/preloaded pipeline still explains itself.
    std::array<std::uint64_t, 40> refusal{};
    std::uint64_t variant_ready = 0;
    std::uint64_t variant_plain = 0;
    std::uint64_t variant_table = 0;
    std::uint64_t variant_pulled = 0;
    std::uint64_t variant_flat = 0;
    std::uint64_t variant_modpush = 0;
    std::uint64_t variant_no_v2 = 0;
    // The record side of the same class: what the record's key names. `ready` is a Ready pair
    // from the admission, `plain` a plain/table variant the pair gate published, `admission_plain`
    // a stage the admission itself named without the Ready flag.
    std::uint64_t record_class_ready = 0;
    std::uint64_t record_class_plain = 0;
    std::uint64_t record_class_admission = 0;
    // Stage B's answer for the same draw (BbGnmReady::PublishedPairReady, the diagnostic oracle)
    // and whether the record's key with that answer names stage B's key exactly. Step 3 replaces
    // the oracle with the admission computed from the record; the residual is what the record
    // still cannot name (the plain variant's state, a stage mode, a resource gate).
    std::uint64_t oracle_allowed = 0;
    std::uint64_t oracle_refused = 0;
    std::uint64_t oracle_from_slot = 0; ///< the draw's admission slot still named it at the join
    std::uint64_t oracle_from_entry = 0; ///< else the stage B entry's own Ready flag
    std::uint64_t oracle_key_equal = 0;
    std::uint64_t oracle_key_differs = 0;
    std::array<std::uint64_t, 40> oracle_residual{}; ///< refuses the key could not name
};

Counters counters;
// Every call into this module is made with ReadyPassShadow's ring_mutex held (the fold inserts,
// the stage B thread inserts, and Report runs under the same lock). pool_mutex is therefore never
// contended between the two sides: it only guards the state should a future caller forget that
// contract, and the counters below are serialized by the outer lock even where an increment comes
// before pool_mutex is taken.
std::mutex pool_mutex;
std::atomic<PipelineCache*> cache{nullptr};
std::atomic<u64> recorded_stamp{0};
std::atomic<u64> stage_b_stamp{0};

bool EnabledOnce() {
    const char* const value = bb_env("BB_V2_READY_DRAW_POOL");
    return value != nullptr && std::strcmp(value, "shadow") == 0;
}

std::uint64_t Mix(std::uint64_t a, std::uint64_t b) {
    return a ^ (b * 0x9E3779B97F4A7C15ull);
}

Slot& SlotFor(std::uint64_t packet, std::uint64_t stamp) {
    Slot& slot = g_ring[size_t(Mix(packet, stamp)) & kRingMask];
    if ((slot.has_r && slot.r.packet == packet && slot.r.stamp == stamp) ||
        (slot.has_b && slot.b.packet == packet && slot.b.stamp == stamp)) {
        return slot;
    }
    // Neither side matched: whatever the slot held is lost. Both sides can be present and belong
    // to other draws; count each one, so a collision that drops both is not invisible.
    counters.r_evicted += slot.has_r ? 1 : 0;
    counters.b_evicted += slot.has_b ? 1 : 0;
    slot = Slot{};
    return slot;
}

bool KeyIsReady(const ReadyKeyShadow::RecordKey& key) {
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

/// The key the record would name if it knew stage B's answer for this draw: the publication names
/// the variant of the answered class (a Ready module with the state the pipeline was built from,
/// or the plain/table one the gate took). Only the stage hashes and `v2_stages` are replaced;
/// every other field is the record's, so an equal key proves the record named the pair, not just
/// the class.
bool OracleKeyEquals(const RecordedDraw& record, const GraphicsPipelineKey& stage_b, u32 conditions,
                     bool ready) {
    if (!record.key.valid) {
        return false;
    }
    GraphicsPipelineKey key = record.key.key;
    u32 bits = 0;
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if ((record.key.admitted & (1u << stage)) == 0) {
            continue;
        }
        BbGnmReady::ChosenStageInfo published;
        u64 address = 0;
        switch (Shader::SwStage(stage)) {
        case Shader::SwStage::Vertex:
            address = record.vs_pgm;
            break;
        case Shader::SwStage::Fragment:
            address = record.ps_pgm;
            break;
        case Shader::SwStage::TessellationControl:
        case Shader::SwStage::Geometry:
            address = record.aux_pgm[0];
            break;
        case Shader::SwStage::TessellationEval:
            address = record.aux_pgm[1];
            break;
        default:
            break;
        }
        if (!BbGnmReady::PublishedChosenStage(address, stage, conditions, ready, published)) {
            // Without a publication for this class the record's own field is the only name: for a
            // Ready answer that is the admission's per-draw variant (the measurement then still
            // says "differs" if stage B drew an older module state); a non-Ready answer has no
            // name at all, which is exactly what the residual counts.
            return ready ? record.key.key == stage_b : false;
        }
        key.stage_hashes[stage] = published.stage_hash;
        bits |= published.v2_bits;
    }
    key.v2_stages = bits;
    return key == stage_b;
}

/// Stage B thread, at the join: the pair gate's answer for this draw is still in its admission
/// slot, and the publication names the plain/table variant it took. The record is not changed —
/// this measures what a record that knew the answer would name.
void ScoreOracle(Slot& slot) {
    if (!slot.has_r || !slot.has_b || !slot.r.key.valid || !slot.b.has_key) {
        return;
    }
    bool ready = false;
    const bool from_slot = BbGnmReady::PublishedPairReady(slot.b.packet, slot.b.stamp, ready);
    if (from_slot) {
        ++counters.oracle_from_slot;
    } else {
        // The admission slot is recycled under the fold's lead (measured in pool_a4: it named the
        // draw in 0 of 34 724 joins), so the pool's own stage B entry — the final pipeline's use
        // of the Ready pair, taken at the draw — carries the same answer. The write-back stays as
        // the architect's oracle marker and is removed with it in step 3.
        ready = slot.b.ready;
        ++counters.oracle_from_entry;
    }
    slot.b.oracle = ready ? 1 : 2;
    ++(ready ? counters.oracle_allowed : counters.oracle_refused);
    const bool equal =
        (slot.r.key_hash == slot.b.key_hash) ||
        (!ready &&
         (OracleKeyEquals(slot.r, slot.b.key, slot.r.conditions, false) ||
          OracleKeyEquals(slot.r, slot.b.key, slot.r.conditions | BbGnmReady::kChosenMotion,
                          false)));
    if (equal) {
        slot.b.oracle_match = 1;
        ++counters.oracle_key_equal;
    } else {
        ++counters.oracle_key_differs;
        ++counters.oracle_residual[std::min<std::uint32_t>(slot.b.refusal, 39u)];
    }
}

/// Without dynamic vertex input the pipeline is specialized on the fetch formats; the record has
/// no V# parse, so it can never name them. Stage B's key does when its pipeline took that path.
bool AnyVertexFormat(const GraphicsPipelineKey& key) {
    return std::any_of(key.vertex_buffer_formats.begin(), key.vertex_buffer_formats.end(),
                       [](vk::Format format) { return format != vk::Format::eUndefined; });
}

template <typename T>
bool BytesDiffer(const T& a, const T& b) {
    return std::memcmp(&a, &b, sizeof(T)) != 0;
}

template <typename T, std::size_t N>
bool ArrayDiffers(const std::array<T, N>& a, const std::array<T, N>& b) {
    return std::memcmp(a.data(), b.data(), sizeof(T) * N) != 0;
}

/// Which bytes of the two keys differ, in ReadyKeyShadow::KeyField bits. Unlike
/// ReadyKeyShadow::DiffFields this masks nothing: it explains the raw hash the search used.
u32 KeyFieldDiff(const GraphicsPipelineKey& a, const GraphicsPipelineKey& b) {
    u32 diff = 0;
    if (ArrayDiffers(a.stage_hashes, b.stage_hashes)) {
        diff |= ReadyKeyShadow::KfStageHashes;
    }
    if (ArrayDiffers(a.vertex_buffer_formats, b.vertex_buffer_formats)) {
        diff |= ReadyKeyShadow::KfVertexFormats;
    }
    if (a.patch_control_points != b.patch_control_points) {
        diff |= ReadyKeyShadow::KfPatchPoints;
    }
    if (a.num_color_attachments != b.num_color_attachments) {
        diff |= ReadyKeyShadow::KfColorAttachments;
    }
    if (ArrayDiffers(a.color_buffers, b.color_buffers)) {
        diff |= ReadyKeyShadow::KfColorTargets;
    }
    if (ArrayDiffers(a.blend_controls, b.blend_controls)) {
        diff |= ReadyKeyShadow::KfBlendControls;
    }
    if (ArrayDiffers(a.write_masks, b.write_masks)) {
        diff |= ReadyKeyShadow::KfWriteMasks;
    }
    if (BytesDiffer(a.cb_shader_mask, b.cb_shader_mask)) {
        diff |= ReadyKeyShadow::KfCbShaderMask;
    }
    if (a.logic_op != b.logic_op) {
        diff |= ReadyKeyShadow::KfLogicOp;
    }
    if (a.num_samples != b.num_samples || a.depth_samples != b.depth_samples ||
        ArrayDiffers(a.color_samples, b.color_samples)) {
        diff |= ReadyKeyShadow::KfSamples;
    }
    if (a.mrt_mask != b.mrt_mask) {
        diff |= ReadyKeyShadow::KfMrtMask;
    }
    if (a.motion_vectors != b.motion_vectors) {
        diff |= ReadyKeyShadow::KfMotionVectors;
    }
    if (a.v2_stages != b.v2_stages) {
        diff |= ReadyKeyShadow::KfV2Stages;
    }
    if (a.z_format != b.z_format) {
        diff |= ReadyKeyShadow::KfZFormat;
    }
    if (a.stencil_format != b.stencil_format) {
        diff |= ReadyKeyShadow::KfStencilFormat;
    }
    if (a.depth_clamp_enable != b.depth_clamp_enable) {
        diff |= ReadyKeyShadow::KfDepthClamp;
    }
    if (a.depth_clip_enable != b.depth_clip_enable) {
        diff |= ReadyKeyShadow::KfDepthClip;
    }
    if (a.clip_space != b.clip_space) {
        diff |= ReadyKeyShadow::KfClipSpace;
    }
    if (a.provoking_vtx_last != b.provoking_vtx_last) {
        diff |= ReadyKeyShadow::KfProvoking;
    }
    if (a.prim_type != b.prim_type) {
        diff |= ReadyKeyShadow::KfPrimType;
    }
    if (a.polygon_mode != b.polygon_mode) {
        diff |= ReadyKeyShadow::KfPolygonMode;
    }
    return diff;
}

/// A stage hash the record could not name at all (beyond the two it admits) differs.
bool OtherStageHashDiffers(const GraphicsPipelineKey& a, const GraphicsPipelineKey& b) {
    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        if (stage == u32(Shader::SwStage::Vertex) || stage == u32(Shader::SwStage::Fragment)) {
            continue;
        }
        if (a.stage_hashes[stage] != b.stage_hashes[stage]) {
            return true;
        }
    }
    return false;
}

/// The v2 bits besides the host-side injection, which the record cannot see.
u32 V2ExtraBits(u32 a, u32 b) {
    return (a ^ b) & ~Shader::AbiV2::ModPushStageBit;
}

/// A v2_stages bit for the report: the low bits name the stage, the flat-user-data bits follow,
/// the top four are the module flags.
const char* V2BitName(u32 bit) {
    static constexpr const char* kStageNames[] = {"stage-fs", "stage-tcs", "stage-tes",
                                                  "stage-vs", "stage-gs",  "stage-cs"};
    if (bit < 6) {
        return kStageNames[bit];
    }
    if (bit >= Shader::AbiV2::FlatStageShift &&
        bit < Shader::AbiV2::FlatStageShift + MaxShaderStages) {
        return "flat";
    }
    switch (bit) {
    case 28:
        return "pulled";
    case 29:
        return "ready";
    case 30:
        return "table";
    case 31:
        return "modpush";
    default:
        return "?";
    }
}

/// The class check per stage B pass.
struct PassTotals {
    std::uint64_t pass = 0;
    std::uint64_t first_seq = 0;
    std::uint64_t last_seq = 0;
    std::uint64_t draws = 0;
    std::uint64_t joined = 0;
    std::uint64_t pointer_equal = 0;
    std::uint64_t begins_equal = 0;
    std::uint64_t key_equal = 0;
    std::uint64_t not_ready = 0;
    std::uint64_t not_found = 0;
    std::uint64_t busy = 0;
    std::uint64_t oracle_ok = 0;
    bool all_ready = true;
    bool all_found = true;
    bool has_special = false;
    bool task_start = false;
    bool port_task = false;
};

} // namespace

bool Enabled() {
    static const bool on = [] {
        const bool enabled = EnabledOnce();
        if (enabled) {
            g_ring = new Slot[kRingSlots]();
        }
        return enabled;
    }();
    return on;
}

void SetCache(PipelineCache* bine_cache) {
    cache.store(bine_cache, std::memory_order_release);
}

void InsertRecorded(const PassDraw& draw, const ReadyKeyShadow::RecordKey& key) {
    if (!Enabled()) {
        return;
    }
    const u64 t0 = __rdtsc();
    const u64 signature = PassPool::TargetSignatureRecorded(draw.color_mask, draw.color.data(), 11,
                                                            draw.depth.data());
    RecordedDraw entry;
    entry.packet = draw.packet;
    entry.stamp = draw.stamp;
    entry.signature = signature;
    entry.op = draw.op;
    entry.count = draw.count;
    entry.index_offset = draw.index_offset;
    entry.index_addr = draw.index_addr;
    entry.key = key;
    entry.key_hash = std::hash<GraphicsPipelineKey>{}(key.key);
    entry.vs_pgm = draw.vs_pgm;
    entry.ps_pgm = draw.ps_pgm;
    entry.aux_pgm = draw.aux_pgm;
    entry.conditions = ReadyKeyShadow::ConditionsOfDraw(draw);
    entry.found_state = FoundInvalid;
    if (key.valid) {
        if (KeyIsReady(key)) {
            ++counters.record_class_ready;
        } else if (key.published != 0) {
            ++counters.record_class_plain;
        } else {
            ++counters.record_class_admission;
        }
    }
    if (KeyIsReady(key)) {
        ++counters.record_ready;
        PipelineCache* const pipeline_cache = cache.load(std::memory_order_acquire);
        if (pipeline_cache == nullptr) {
            entry.found_state = FoundNoCache;
            ++counters.lookup_no_cache;
        } else {
            bool busy = false;
            const u64 t1 = __rdtsc();
            const GraphicsPipeline* const found =
                pipeline_cache->FindGraphicsPipeline(key.key, &busy);
            counters.lookup_cycles += __rdtsc() - t1;
            ++counters.lookup_calls;
            if (busy) {
                entry.found_state = FoundBusy;
                ++counters.lookup_busy;
            } else if (found == nullptr) {
                entry.found_state = FoundMissing;
                ++counters.lookup_missing;
            } else if (!found->UsesReady()) {
                entry.found_state = FoundNotReady;
                ++counters.lookup_not_ready;
            } else {
                entry.found_state = FoundOk;
                entry.found = reinterpret_cast<std::uint64_t>(found);
                ++counters.lookup_hit;
            }
        }
    }

    std::lock_guard lock{pool_mutex};
    Cut& cut = recorded_cut;
    const bool begins = !cut.open || signature != cut.signature;
    const u8 reason = !begins ? u8(ReasonNone)
                     : !cut.open ? (cut.after_task ? u8(ReasonTask) : u8(ReasonFirst))
                                 : u8(ReasonSignature);
    if (begins) {
        ++cut.pass;
    }
    cut.signature = signature;
    cut.open = true;
    cut.after_task = false;
    entry.seq = cut.seq++;
    entry.begins = begins ? 1 : 0;
    entry.reason = reason;
    entry.has = true;
    recorded_stamp.store(draw.stamp, std::memory_order_relaxed);
    ++counters.producer_draws;
    if (draw.packet == 0) {
        // The fold never emits one (its addresses start at 0x10000), but a record without a
        // packet key still cannot be joined; a stage B Special marks its pass in the report.
        counters.producer_cycles += __rdtsc() - t0;
        return;
    }
    Slot& slot = SlotFor(draw.packet, draw.stamp);
    if (slot.has_r) {
        ++counters.r_evicted;
    } else {
        slot.r = entry;
        slot.has_r = true;
    }
    counters.producer_cycles += __rdtsc() - t0;
}

void NoteRecordedEvent(const PassEvent& event) {
    if (!Enabled()) {
        return;
    }
    // The recorded cut closes on a task exactly as the pass shadow's does: the event classes
    // mirror what the command processor turns into task packets.
    if (event.cls != BbGnmShadow::PassEventTask) {
        return;
    }
    std::lock_guard lock{pool_mutex};
    recorded_cut.open = false;
    recorded_cut.after_task = true;
}

void NotePortTask(const PassPortTask& task) {
    if (!Enabled()) {
        return;
    }
    std::lock_guard lock{pool_mutex};
    port_tasks[size_t(port_tasks_seen) % kTaskSlots] = PortTask{task.stamp, task.packet, task.kind};
    ++port_tasks_seen;
}

void NoteStageBDraw(std::uint64_t pipeline, std::uint64_t packet, std::uint64_t stamp,
                    std::uint64_t signature, std::uint64_t key_hash,
                    const GraphicsPipelineKey& key, bool has_key, bool ready, bool begins,
                    std::uint8_t reason, std::uint32_t refusal, std::uint32_t refusal_stage) {
    if (!Enabled()) {
        return;
    }
    if (has_key) {
        constexpr u32 kBothStages = (1u << u32(Shader::SwStage::Vertex)) |
                                    (1u << u32(Shader::SwStage::Fragment));
        if (ready) {
            ++counters.variant_ready;
        } else if ((key.v2_stages & Shader::AbiV2::TableStageBit) != 0) {
            ++counters.variant_table;
        } else {
            ++counters.variant_plain;
        }
        if ((key.v2_stages & Shader::AbiV2::VertexPullStageBit) != 0) {
            ++counters.variant_pulled;
        }
        if ((key.v2_stages & Shader::AbiV2::FlatStageMask) != 0) {
            ++counters.variant_flat;
        }
        if ((key.v2_stages & Shader::AbiV2::ModPushStageBit) != 0) {
            ++counters.variant_modpush;
        }
        if ((key.v2_stages & kBothStages) == 0) {
            ++counters.variant_no_v2;
        }
    }
    StageBDraw entry;
    entry.packet = packet;
    entry.stamp = stamp;
    entry.signature = signature;
    entry.pipeline = pipeline;
    entry.key_hash = key_hash;
    if (has_key) {
        entry.key = key;
    }
    entry.has_key = has_key;
    entry.ready = ready;
    entry.begins = begins ? 1 : 0;
    entry.reason = reason;
    entry.refusal = refusal;
    entry.has = true;
    std::lock_guard lock{pool_mutex};
    // The pass shadow's cut is the authoritative one: it already includes the port tasks it sees
    // as stage B task packets. Here only the numbering and the per-draw fields are kept.
    if (begins) {
        ++stage_b_cut.pass;
        stage_b_cut.open = true;
        stage_b_cut.after_task = false;
        stage_b_cut.special = false;
        stage_b_cut.signature = signature;
    }
    entry.pass = stage_b_cut.pass;
    entry.special = stage_b_cut.special;
    entry.seq = stage_b_cut.seq++;
    stage_b_stamp.store(stamp, std::memory_order_relaxed);
    ++counters.stage_b_draws;
    if (packet == 0) {
        // A Special sits in the pass the cut just named (it may have begun it); the record has no
        // draw for it, so the pass cannot be a pool candidate. The flag carries to the slots
        // inserted after it in the same pass; earlier slots are covered by the pass-number ring.
        stage_b_cut.special = true;
        special_passes[size_t(special_passes_seen) % kSpecialSlots] = entry.pass;
        ++special_passes_seen;
        ++counters.special_draws;
        return;
    }
    // A Special is not a draw: it names no pipeline and its refusal is the placeholder Unknown.
    // Counters below this point are the real draws' classes, the same denominator as the pair
    // choice line above.
    ++counters.refusal[std::min<std::uint32_t>(refusal, 39u)];
    (void)refusal_stage;
    Slot& slot = SlotFor(packet, stamp);
    if (slot.has_b) {
        ++counters.b_evicted;
    } else {
        slot.b = entry;
        slot.has_b = true;
        ScoreOracle(slot);
    }
}

void NoteStageBTask(bool boundary) {
    if (!Enabled()) {
        return;
    }
    (void)boundary;
    std::lock_guard lock{pool_mutex};
    stage_b_cut.open = false;
    stage_b_cut.after_task = true;
}

void NoteStageBDispatch() {
    // A dispatch between draws of the same targets stays inside their pass.
}

void Report() {
    if (!Enabled()) {
        return;
    }
    std::lock_guard lock{pool_mutex};
    const u64 hz = BineHost::TscFrequency();
    const auto pct = [](u64 part, u64 whole) {
        return whole ? 100.0 * double(part) / double(whole) : 0.0;
    };

    std::vector<const Slot*> bs;
    bs.reserve(kRingSlots / 4);
    for (u32 i = 0; i < kRingSlots; ++i) {
        const Slot& slot = g_ring[i];
        if (slot.has_b) {
            bs.push_back(&slot);
        } else if (slot.has_r) {
            ++counters.no_stage_b;
        }
    }
    std::sort(bs.begin(), bs.end(),
              [](const Slot* a, const Slot* b) { return a->b.seq < b->b.seq; });

    u64 joined = 0, sig_equal = 0, begins_equal = 0, inversions = 0;
    u64 last_b_seq = 0, last_r_seq = 0;
    bool have_joined = false;
    for (const Slot* slot : bs) {
        if (!slot->has_r) {
            ++counters.no_record;
            continue;
        }
        ++joined;
        sig_equal += slot->r.signature == slot->b.signature;
        begins_equal += slot->r.begins == slot->b.begins;
        if (have_joined && slot->b.seq > last_b_seq && slot->r.seq <= last_r_seq) {
            ++inversions;
        }
        last_b_seq = slot->b.seq;
        last_r_seq = slot->r.seq;
        have_joined = true;
    }
    counters.joined = joined;
    counters.signature_equal = sig_equal;
    counters.begins_equal = begins_equal;
    counters.order_inversions = inversions;

    struct Pass {
        PassTotals t;
        std::vector<const Slot*> slots;
    };
    const u64 special_count = std::min<u64>(special_passes_seen, kSpecialSlots);
    const u64 special_base =
        special_passes_seen > kSpecialSlots ? special_passes_seen - kSpecialSlots : 0;
    std::unordered_set<u64> special_pass_set;
    special_pass_set.reserve(special_count);
    for (u64 i = special_base; i < special_passes_seen; ++i) {
        special_pass_set.insert(special_passes[size_t(i) % kSpecialSlots]);
    }
    std::vector<Pass> passes;
    std::unordered_map<u64, std::size_t> pass_index;
    for (const Slot* slot : bs) {
        if (passes.empty() || passes.back().t.pass != slot->b.pass) {
            Pass p;
            p.t.pass = slot->b.pass;
            p.t.first_seq = slot->b.seq;
            passes.push_back(std::move(p));
        }
        Pass& p = passes.back();
        p.t.last_seq = slot->b.seq;
        ++p.t.draws;
        p.t.has_special |= slot->b.special || special_pass_set.contains(slot->b.pass);
        p.t.task_start |= slot->b.begins != 0 && slot->b.reason == ReasonTask;
        p.slots.push_back(slot);
        if (slot->has_r) {
            ++p.t.joined;
            const bool ready = KeyIsReady(slot->r.key);
            p.t.all_ready &= ready;
            const bool found = slot->r.found_state == FoundOk;
            p.t.all_found &= found;
            p.t.not_ready += !ready;
            p.t.not_found += !found && slot->r.found_state != FoundBusy;
            p.t.busy += slot->r.found_state == FoundBusy;
            p.t.pointer_equal += found && slot->r.found == slot->b.pipeline;
            p.t.begins_equal += slot->r.begins == slot->b.begins;
            p.t.key_equal += slot->b.has_key && slot->r.key_hash == slot->b.key_hash;
            p.t.oracle_ok += slot->b.oracle_match != 0;
        }
        pass_index[p.t.pass] = passes.size() - 1;
    }

    // A Special marks the pass it sits in, but only passes with a joined slot reach the class
    // checks. The slot ring keeps the last draws of the process, not a window, so a retained
    // special pass is either older than the ring's first pass, or at/after it with no slot in the
    // ring: a special-only pass, or one whose slots collided with another draw's. The counts
    // separate those, and the special draw count below is the window's.
    const u64 slot_first_pass = passes.empty() ? 0 : passes.front().t.pass;
    u64 special_passes_retained = 0;
    u64 special_passes_no_slot = 0;
    u64 special_passes_older = 0;
    for (const u64 pass : special_pass_set) {
        ++special_passes_retained;
        if (!pass_index.contains(pass)) {
            if (pass < slot_first_pass) {
                ++special_passes_older;
            } else {
                ++special_passes_no_slot;
            }
        }
    }

    // The port's ordered tasks: map (stamp, packet) to the stage B draw of that packet; a task
    // before the submission's first draw (packet 0) belongs to the first pass of the stamp.
    std::unordered_map<u64, u64> packet_pass;
    std::unordered_map<u64, u64> first_pass_of_stamp;
    packet_pass.reserve(bs.size() * 2);
    for (const Slot* slot : bs) {
        if (slot->b.packet != 0) {
            packet_pass.emplace(Mix(slot->b.packet, slot->b.stamp), slot->b.pass);
        }
        first_pass_of_stamp.emplace(slot->b.stamp, slot->b.pass);
    }
    const u64 task_count = std::min<u64>(port_tasks_seen, kTaskSlots);
    const u64 task_base = port_tasks_seen > kTaskSlots ? port_tasks_seen - kTaskSlots : 0;
    for (u64 i = task_base; i < port_tasks_seen; ++i) {
        const PortTask& task = port_tasks[size_t(i) % kTaskSlots];
        u64 pass = ~u64(0);
        if (task.packet != 0) {
            const auto it = packet_pass.find(Mix(task.packet, task.stamp));
            if (it != packet_pass.end()) {
                pass = it->second;
            }
        }
        if (pass == ~u64(0)) {
            const auto it = first_pass_of_stamp.find(task.stamp);
            if (it != first_pass_of_stamp.end()) {
                pass = it->second;
            }
        }
        if (pass == ~u64(0)) {
            ++counters.port_tasks_unresolved;
            continue;
        }
        const auto pi = pass_index.find(pass);
        if (pi != pass_index.end()) {
            passes[pi->second].t.port_task = true;
        }
    }
    (void)task_count;

    const u64 min_seq = bs.empty() ? 0 : bs.front()->b.seq;
    const u64 max_seq = bs.empty() ? 0 : bs.back()->b.seq;
    // The key's multiplicity over every stage B draw of the window, not only the class: a key
    // that names two pipelines anywhere is a key the pool could not record in 2b-2b.
    std::unordered_map<u64, u64> ring_key_pipeline;
    std::unordered_set<u64> ring_multi_keys;
    for (const Slot* slot : bs) {
        if (!slot->b.has_key) {
            continue;
        }
        const auto [it, inserted] = ring_key_pipeline.emplace(slot->b.key_hash, slot->b.pipeline);
        if (!inserted && it->second != slot->b.pipeline) {
            ring_multi_keys.insert(slot->b.key_hash);
        }
    }
    u64 ring_multi_draws = 0;
    for (const Slot* slot : bs) {
        ring_multi_draws += slot->b.has_key && ring_multi_keys.contains(slot->b.key_hash);
    }
    // Why the read-only search missed: the pipeline may simply not be compiled yet when the fold
    // runs ahead of stage B (then stage B picks the record's key), or the record's key names
    // another variant. The ring holds the window, so these are the misses still joinable.
    for (const Slot* slot : bs) {
        if (!slot->has_r || slot->r.found_state != FoundMissing) {
            continue;
        }
        if (!slot->has_b || !slot->b.has_key) {
            ++counters.miss_no_b_key;
            continue;
        }
        if (slot->r.key_hash == slot->b.key_hash) {
            ++counters.miss_same_key;
            continue;
        }
        ++counters.miss_key_diff;
        const auto& record_key = slot->r.key.key;
        const u32 field_diff = KeyFieldDiff(record_key, slot->b.key);
        for (u32 field = 0; field < u32(ReadyKeyShadow::KfCount); ++field) {
            if ((field_diff & (1u << field)) != 0) {
                ++counters.miss_field[field];
            }
        }
        counters.miss_unexplained += field_diff == 0;
        counters.miss_stage_other += OtherStageHashDiffers(record_key, slot->b.key);
        if (V2ExtraBits(record_key.v2_stages, slot->b.key.v2_stages) != 0) {
            ++counters.miss_v2_other;
        } else if (record_key.v2_stages != slot->b.key.v2_stages) {
            ++counters.miss_v2_modpush;
        }
        const u32 v2_xor = record_key.v2_stages ^ slot->b.key.v2_stages;
        for (u32 bit = 0; bit < 32; ++bit) {
            if ((v2_xor & (1u << bit)) != 0) {
                ++counters.miss_v2_bit[bit];
            }
        }
        if ((slot->b.key.v2_stages & Shader::AbiV2::ReadyStageBit) != 0) {
            ++counters.miss_b_ready;
        } else {
            ++counters.miss_b_not_ready;
        }
        const bool vs_diff = record_key.stage_hashes[u32(Shader::SwStage::Vertex)] !=
                             slot->b.key.stage_hashes[u32(Shader::SwStage::Vertex)];
        const bool ps_diff = record_key.stage_hashes[u32(Shader::SwStage::Fragment)] !=
                             slot->b.key.stage_hashes[u32(Shader::SwStage::Fragment)];
        const bool flags_diff = record_key.v2_stages != slot->b.key.v2_stages;
        if (vs_diff && ps_diff) {
            ++counters.miss_other_diff;
        } else if (vs_diff) {
            ++counters.miss_vs_diff;
        } else if (ps_diff) {
            ++counters.miss_ps_diff;
        } else if (flags_diff) {
            ++counters.miss_flags_diff;
        } else if (AnyVertexFormat(slot->b.key) && !AnyVertexFormat(record_key)) {
            ++counters.miss_formats;
        } else if (slot->b.key.motion_vectors != 0 && record_key.motion_vectors == 0) {
            ++counters.miss_motion;
        } else {
            ++counters.miss_other_diff;
        }
    }
    std::unordered_set<u64> class_keys;
    std::unordered_map<u64, u64> key_pipeline;
    for (const Pass& p : passes) {
        const PassTotals& t = p.t;
        if (t.first_seq == min_seq || t.last_seq == max_seq) {
            ++counters.passes_incomplete_window;
            continue;
        }
        ++counters.passes_complete;
        if (t.has_special) {
            ++counters.excluded_special;
            continue;
        }
        if (t.task_start) {
            ++counters.excluded_task;
            continue;
        }
        if (t.port_task) {
            ++counters.excluded_port_task;
            continue;
        }
        if (t.joined != t.draws) {
            ++counters.excluded_incomplete;
            continue;
        }
        if (!t.all_ready) {
            ++counters.excluded_not_ready;
            continue;
        }
        if (!t.all_found) {
            ++counters.excluded_not_found;
            continue;
        }
        if (t.begins_equal != t.joined) {
            ++counters.excluded_begins;
            continue;
        }
        ++counters.candidate_passes;
        counters.candidate_draws += t.draws;
        counters.candidate_oracle_draws += t.oracle_ok;
        if (t.oracle_ok == t.joined) {
            ++counters.candidate_oracle_passes;
        }
        if (t.pointer_equal != t.joined) {
            ++counters.fallback_passes;
            counters.fallback_draws += t.draws - t.pointer_equal;
            // Why the pass fell out: the record named another key (the variant problem) or the
            // same key resolved to another pipeline (what the pool must never accept).
            for (const Slot* slot : p.slots) {
                if (!slot->has_r || !slot->has_b || slot->r.found != slot->b.pipeline) {
                    if (slot->has_b && slot->b.has_key && slot->has_r &&
                        slot->r.key_hash == slot->b.key_hash) {
                        ++counters.fallback_key_equal;
                    } else if (slot->has_b && slot->b.has_key && slot->has_r) {
                        ++counters.fallback_key_diff;
                        const auto& record_key = slot->r.key.key;
                        const u32 field_diff = KeyFieldDiff(record_key, slot->b.key);
                        for (u32 field = 0; field < u32(ReadyKeyShadow::KfCount); ++field) {
                            if ((field_diff & (1u << field)) != 0) {
                                ++counters.fallback_field[field];
                            }
                        }
                        counters.fallback_unexplained += field_diff == 0;
                        counters.fallback_stage_other +=
                            OtherStageHashDiffers(record_key, slot->b.key);
                        if (V2ExtraBits(record_key.v2_stages, slot->b.key.v2_stages) != 0) {
                            ++counters.fallback_v2_other;
                        } else if (record_key.v2_stages != slot->b.key.v2_stages) {
                            ++counters.fallback_v2_modpush;
                        }
                        const u32 v2_xor = record_key.v2_stages ^ slot->b.key.v2_stages;
                        for (u32 bit = 0; bit < 32; ++bit) {
                            if ((v2_xor & (1u << bit)) != 0) {
                                ++counters.fallback_v2_bit[bit];
                            }
                        }
                        if ((slot->b.key.v2_stages & Shader::AbiV2::ReadyStageBit) != 0) {
                            ++counters.fallback_b_ready;
                        } else {
                            ++counters.fallback_b_not_ready;
                        }
                        const bool vs_diff =
                            record_key.stage_hashes[u32(Shader::SwStage::Vertex)] !=
                            slot->b.key.stage_hashes[u32(Shader::SwStage::Vertex)];
                        const bool ps_diff =
                            record_key.stage_hashes[u32(Shader::SwStage::Fragment)] !=
                            slot->b.key.stage_hashes[u32(Shader::SwStage::Fragment)];
                        const bool flags_diff = record_key.v2_stages != slot->b.key.v2_stages;
                        if (vs_diff && ps_diff) {
                            ++counters.fallback_other_diff;
                        } else if (vs_diff) {
                            ++counters.fallback_vs_diff;
                        } else if (ps_diff) {
                            ++counters.fallback_ps_diff;
                        } else if (flags_diff) {
                            ++counters.fallback_flags_diff;
                        } else if (AnyVertexFormat(slot->b.key) &&
                                   !AnyVertexFormat(record_key)) {
                            ++counters.fallback_formats;
                        } else if (slot->b.key.motion_vectors != 0 && record_key.motion_vectors == 0) {
                            ++counters.fallback_motion;
                        } else {
                            ++counters.fallback_other_diff;
                        }
                    } else {
                        ++counters.fallback_other_diff;
                    }
                }
            }
            continue;
        }
        ++counters.class_passes;
        counters.class_draws += t.draws;
        for (const Slot* slot : p.slots) {
            if (!slot->has_r || !slot->has_b) {
                continue;
            }
            counters.class_key_diff += slot->b.has_key && slot->r.key_hash != slot->b.key_hash;
            const auto [it, inserted] = key_pipeline.emplace(slot->b.key_hash, slot->b.pipeline);
            if (!inserted && it->second != slot->b.pipeline &&
                class_keys.insert(slot->b.key_hash).second) {
                ++counters.class_keys_multi;
                counters.class_multi_draws += t.draws;
            }
        }
    }

    counters.ring_keys_multi = ring_multi_keys.size();
    counters.ring_multi_draws = ring_multi_draws;
    const double producer_ns = counters.producer_draws && hz
                                   ? double(counters.producer_cycles) /
                                         double(counters.producer_draws) / double(hz) * 1e9
                                   : 0.0;
    const double lookup_ns = counters.lookup_calls && hz
                                 ? double(counters.lookup_cycles) /
                                       double(counters.lookup_calls) / double(hz) * 1e9
                                 : 0.0;
    std::printf("Ready draw pool (shadow window): producer %llu drawings so far, %llu stage B "
                "draws in window; joined %llu (%.1f%%), signature equal %.2f%%, begins equal "
                "%.2f%%, order inversions %llu, no record %llu, no stage B %llu\n",
                (unsigned long long)counters.producer_draws,
                (unsigned long long)counters.stage_b_draws, (unsigned long long)joined,
                pct(joined, counters.stage_b_draws), pct(sig_equal, joined),
                pct(begins_equal, joined), (unsigned long long)inversions,
                (unsigned long long)counters.no_record,
                (unsigned long long)counters.no_stage_b);
    const auto refusal = [&](ShaderV2::ReadyRefusal reason) {
        return counters.refusal[u32(reason)];
    };
    u64 refusal_other = 0;
    for (u32 i = 0; i < u32(ShaderV2::ReadyRefusal::Count); ++i) {
        refusal_other += counters.refusal[i];
    }
    refusal_other -= refusal(ShaderV2::ReadyRefusal::None) +
                     refusal(ShaderV2::ReadyRefusal::Unknown) +
                     refusal(ShaderV2::ReadyRefusal::Motion) +
                     refusal(ShaderV2::ReadyRefusal::Indirect) +
                     refusal(ShaderV2::ReadyRefusal::Injection) +
                     refusal(ShaderV2::ReadyRefusal::RowTessellation) +
                     refusal(ShaderV2::ReadyRefusal::GateCe) +
                     refusal(ShaderV2::ReadyRefusal::GateUnbacked) +
                     refusal(ShaderV2::ReadyRefusal::GateGnm);
    std::printf("  stage B pair choice: Ready %llu, plain %llu, table %llu (pulled %llu, flat "
                "%llu, modpush %llu, no v2 stage %llu); Ready gates: motion %llu, indirect %llu, "
                "injection %llu, rect/quad %llu, ce %llu, unbacked %llu, gnm %llu, none %llu, "
                "unknown %llu, other %llu\n",
                (unsigned long long)counters.variant_ready,
                (unsigned long long)counters.variant_plain,
                (unsigned long long)counters.variant_table,
                (unsigned long long)counters.variant_pulled,
                (unsigned long long)counters.variant_flat,
                (unsigned long long)counters.variant_modpush,
                (unsigned long long)counters.variant_no_v2,
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::Motion),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::Indirect),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::Injection),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::RowTessellation),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::GateCe),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::GateUnbacked),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::GateGnm),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::None),
                (unsigned long long)refusal(ShaderV2::ReadyRefusal::Unknown),
                (unsigned long long)refusal_other);
    // The classes `other` above is made of: the refusals the pair-choice line does not name. A
    // nonzero entry says which gate kept a draw off the Ready pair; an all-zero list would mean
    // the line's other count is a stale enum, not a class.
    struct RefusalName {
        ShaderV2::ReadyRefusal reason;
        const char* name;
    };
    static constexpr RefusalName kOtherRefusals[] = {
        {ShaderV2::ReadyRefusal::NotV2, "not_v2"},
        {ShaderV2::ReadyRefusal::StageMode, "stage_mode"},
        {ShaderV2::ReadyRefusal::MissingStage, "missing_stage"},
        {ShaderV2::ReadyRefusal::VsState, "vs_state"},
        {ShaderV2::ReadyRefusal::FsState, "fs_state"},
        {ShaderV2::ReadyRefusal::Table, "table"},
        {ShaderV2::ReadyRefusal::ReadyUnavailable, "ready_unavailable"},
        {ShaderV2::ReadyRefusal::NotAllowed, "not_allowed"},
        {ShaderV2::ReadyRefusal::KnownBad, "known_bad"},
        {ShaderV2::ReadyRefusal::NoModule, "no_module"},
        {ShaderV2::ReadyRefusal::ReadyMode, "ready_mode"},
        {ShaderV2::ReadyRefusal::ReadyResource, "ready_resource"},
        {ShaderV2::ReadyRefusal::ReadyMemory, "ready_memory"},
        {ShaderV2::ReadyRefusal::ReadyDynamic, "ready_dynamic"},
        {ShaderV2::ReadyRefusal::ReadySharpSource, "ready_sharp_source"},
        {ShaderV2::ReadyRefusal::Invalid, "invalid"},
        {ShaderV2::ReadyRefusal::ModuleOther, "module_other"},
        {ShaderV2::ReadyRefusal::GateImages, "gate_images"},
        {ShaderV2::ReadyRefusal::GateSceneMipBias, "gate_scene_mip_bias"},
        {ShaderV2::ReadyRefusal::GatePending, "gate_pending"},
        {ShaderV2::ReadyRefusal::GateRecordUnready, "gate_record_unready"},
        {ShaderV2::ReadyRefusal::GateContext, "gate_context"},
        {ShaderV2::ReadyRefusal::GateIndex, "gate_index"},
        {ShaderV2::ReadyRefusal::PublishedImageless, "published_imageless"},
        {ShaderV2::ReadyRefusal::NotAttempted, "not_attempted"},
    };
    std::printf("  Ready gates (other):");
    bool any_other = false;
    for (const RefusalName& entry : kOtherRefusals) {
        const u64 value = refusal(entry.reason);
        if (value != 0) {
            std::printf(" %s %llu", entry.name, (unsigned long long)value);
            any_other = true;
        }
    }
    std::printf("%s\n", any_other ? "" : " none");
    std::printf("  record class: %llu draws (Ready pair %llu, published plain/table %llu, "
                "admission plain %llu)\n",
                (unsigned long long)(counters.record_class_ready + counters.record_class_plain +
                                     counters.record_class_admission),
                (unsigned long long)counters.record_class_ready,
                (unsigned long long)counters.record_class_plain,
                (unsigned long long)counters.record_class_admission);
    // The oracle: stage B's own answer for the draw, read when the two sides join. `key equal` is
    // the record's key rebuilt with that answer; the residual is what even the answer cannot name
    // (the plain variant's state when the publication never held it, a stage mode, a resource gate).
    std::printf("  stage B oracle (BB_V2_READY_DRAW_POOL, step 3 replaces it): %llu draws "
                "(Ready pair %llu, non-Ready %llu; answer from the draw slot %llu, from the "
                "stage B entry %llu); record key with the answer equal %llu, differs %llu "
                "(%.2f%% equal)\n",
                (unsigned long long)(counters.oracle_allowed + counters.oracle_refused),
                (unsigned long long)counters.oracle_allowed,
                (unsigned long long)counters.oracle_refused,
                (unsigned long long)counters.oracle_from_slot,
                (unsigned long long)counters.oracle_from_entry,
                (unsigned long long)counters.oracle_key_equal,
                (unsigned long long)counters.oracle_key_differs,
                pct(counters.oracle_key_equal,
                    counters.oracle_key_equal + counters.oracle_key_differs));
    if (counters.oracle_key_differs != 0) {
        std::printf("  oracle residual by ReadyRefusal:");
        bool any = false;
        for (const RefusalName& entry : kOtherRefusals) {
            const u64 value = counters.oracle_residual[u32(entry.reason)];
            if (value != 0) {
                std::printf(" %s %llu", entry.name, (unsigned long long)value);
                any = true;
            }
        }
        const u64 unknown = counters.oracle_residual[u32(ShaderV2::ReadyRefusal::Unknown)];
        if (unknown != 0) {
            std::printf(" unknown %llu", (unsigned long long)unknown);
        }
        std::printf("%s\n", any || unknown != 0 ? "" : " none");
    }
    std::printf("  Ready record %llu draws; pipeline search: hit %llu, missing %llu, lock busy "
                "%llu, not Ready %llu, no cache %llu; cost %.1f ns/draw producer, %.1f ns/draw "
                "search; slot ring evictions %llu record, %llu stage B\n",
                (unsigned long long)counters.record_ready,
                (unsigned long long)counters.lookup_hit,
                (unsigned long long)counters.lookup_missing,
                (unsigned long long)counters.lookup_busy,
                (unsigned long long)counters.lookup_not_ready,
                (unsigned long long)counters.lookup_no_cache, producer_ns, lookup_ns,
                (unsigned long long)counters.r_evicted,
                (unsigned long long)counters.b_evicted);
    std::printf("  passes complete %llu: candidate (whole pass Ready from the record + found) %llu "
                "(%.1f%%), %llu draws; of them whole-pass pointer equal %llu (%.2f%%), %llu "
                "draws; fallback passes %llu, %llu draws\n",
                (unsigned long long)counters.passes_complete,
                (unsigned long long)counters.candidate_passes,
                pct(counters.candidate_passes, counters.passes_complete),
                (unsigned long long)counters.candidate_draws,
                (unsigned long long)counters.class_passes,
                pct(counters.class_passes, counters.candidate_passes),
                (unsigned long long)counters.class_draws,
                (unsigned long long)counters.fallback_passes,
                (unsigned long long)counters.fallback_draws);
    std::printf("  candidate with the stage B oracle: passes %llu (%.1f%% of candidate), %llu "
                "draws (%.2f%% of candidate draws); key named stage B exactly\n",
                (unsigned long long)counters.candidate_oracle_passes,
                pct(counters.candidate_oracle_passes, counters.candidate_passes),
                (unsigned long long)counters.candidate_oracle_draws,
                pct(counters.candidate_oracle_draws, counters.candidate_draws));
    std::printf("  in class: key hash differs %llu draws; keys with two stage B pipelines %llu "
                "(%llu draws)\n",
                (unsigned long long)counters.class_key_diff,
                (unsigned long long)counters.class_keys_multi,
                (unsigned long long)counters.class_multi_draws);
    std::printf("  fallback draws: same key, another pipeline %llu; another key %llu "
                "(vertex state %llu, fragment state %llu, v2 flags %llu, formats/fetch %llu, "
                "motion %llu, both states or other %llu); other-stage hash %llu; v2 bits: host "
                "injection only %llu, other %llu; "
                "window: %llu stage B keys name two pipelines (%llu draws)\n",
                (unsigned long long)counters.fallback_key_equal,
                (unsigned long long)counters.fallback_key_diff,
                (unsigned long long)counters.fallback_vs_diff,
                (unsigned long long)counters.fallback_ps_diff,
                (unsigned long long)counters.fallback_flags_diff,
                (unsigned long long)counters.fallback_formats,
                (unsigned long long)counters.fallback_motion,
                (unsigned long long)counters.fallback_other_diff,
                (unsigned long long)counters.fallback_stage_other,
                (unsigned long long)counters.fallback_v2_modpush,
                (unsigned long long)counters.fallback_v2_other,
                (unsigned long long)counters.ring_keys_multi,
                (unsigned long long)counters.ring_multi_draws);
    std::printf("  search misses still in the ring: same key as stage B %llu; another key %llu "
                "(vertex state %llu, fragment state %llu, v2 flags %llu, formats/fetch %llu, "
                "motion %llu, both states or other %llu); other-stage hash %llu; v2 bits: host "
                "injection only %llu, other %llu; no stage B key %llu\n",
                (unsigned long long)counters.miss_same_key,
                (unsigned long long)counters.miss_key_diff,
                (unsigned long long)counters.miss_vs_diff,
                (unsigned long long)counters.miss_ps_diff,
                (unsigned long long)counters.miss_flags_diff,
                (unsigned long long)counters.miss_formats,
                (unsigned long long)counters.miss_motion,
                (unsigned long long)counters.miss_other_diff,
                (unsigned long long)counters.miss_stage_other,
                (unsigned long long)counters.miss_v2_modpush,
                (unsigned long long)counters.miss_v2_other,
                (unsigned long long)counters.miss_no_b_key);
    const auto print_fields = [](const char* what,
                                 const std::array<std::uint64_t,
                                                  size_t(ReadyKeyShadow::KfCount)>& counts,
                                 std::uint64_t unexplained) {
        std::printf("  %s by raw key field (draws, fields overlap):", what);
        bool any = false;
        for (u32 field = 0; field < u32(ReadyKeyShadow::KfCount); ++field) {
            if (counts[field] != 0) {
                std::printf(" %s %llu", ReadyKeyShadow::FieldName(field),
                            (unsigned long long)counts[field]);
                any = true;
            }
        }
        if (!any) {
            std::printf(" none");
        }
        if (unexplained != 0) {
            std::printf("; all fields equal but the hashes differ %llu",
                        (unsigned long long)unexplained);
        }
        std::printf("\n");
    };
    print_fields("fallback", counters.fallback_field, counters.fallback_unexplained);
    print_fields("search misses", counters.miss_field, counters.miss_unexplained);
    const auto print_v2_bits = [](const char* what,
                                  const std::array<std::uint64_t, 32>& counts) {
        std::printf("  %s by v2_stages bit (draws):", what);
        bool any = false;
        for (u32 bit = 0; bit < 32; ++bit) {
            if (counts[bit] != 0) {
                std::printf(" %s(%u) %llu", V2BitName(bit), bit,
                            (unsigned long long)counts[bit]);
                any = true;
            }
        }
        if (!any) {
            std::printf(" none");
        }
        std::printf("\n");
    };
    print_v2_bits("fallback", counters.fallback_v2_bit);
    print_v2_bits("search misses", counters.miss_v2_bit);
    std::printf("  stage B key in a key mismatch: fallback Ready %llu, not Ready %llu; misses "
                "Ready %llu, not Ready %llu\n",
                (unsigned long long)counters.fallback_b_ready,
                (unsigned long long)counters.fallback_b_not_ready,
                (unsigned long long)counters.miss_b_ready,
                (unsigned long long)counters.miss_b_not_ready);
    std::printf("  excluded passes: special %llu of %llu retained special passes (%llu older "
                "than the slot ring, %llu at or after its first pass without a slot; %llu special "
                "draws in window), task start "
                "%llu, port task "
                "%llu, incomplete "
                "record %llu, not Ready %llu, not found %llu, begins differ %llu; port tasks "
                "unresolved %llu; incomplete at window edges %llu\n",
                (unsigned long long)counters.excluded_special,
                (unsigned long long)special_passes_retained,
                (unsigned long long)special_passes_older,
                (unsigned long long)special_passes_no_slot,
                (unsigned long long)counters.special_draws,
                (unsigned long long)counters.excluded_task,
                (unsigned long long)counters.excluded_port_task,
                (unsigned long long)counters.excluded_incomplete,
                (unsigned long long)counters.excluded_not_ready,
                (unsigned long long)counters.excluded_not_found,
                (unsigned long long)counters.excluded_begins,
                (unsigned long long)counters.port_tasks_unresolved,
                (unsigned long long)counters.passes_incomplete_window);
    std::fflush(stdout);

    // The ring is the window; the cumulative cost and the producer's total stay.
    const u64 pd = counters.producer_draws, pc = counters.producer_cycles;
    const u64 lc = counters.lookup_calls, ly = counters.lookup_cycles;
    counters = Counters{};
    counters.producer_draws = pd;
    counters.producer_cycles = pc;
    counters.lookup_calls = lc;
    counters.lookup_cycles = ly;
}

} // namespace Vulkan::ReadyDrawPool
