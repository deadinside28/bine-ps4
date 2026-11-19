// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_GNM_READY_CAPTURE_KEY=shadow, stage 2b-1. The fold's record of a draw (its tracked
// registers) and the admission slot (the published stages: program hash, draw state, fetch V#s,
// flags, MRT mask) are assembled into the GraphicsPipelineKey the draw names. Stage B copies the
// key of the pipeline it actually picked for the same draw packet, and the two are compared field
// by field. Nothing here runs in the draw path; the record side is the fold thread, the comparison
// the stage B thread under the pass shadow's ring lock.
#pragma once

#include <cstdint>

#include "common/types.h"
#include "render/pipeline.h"
#include "resources/ready_vs_motion.h"
#include "shim/gnm_state.h"

namespace Vulkan::ReadyKeyShadow {

/// BB_GNM_READY_CAPTURE_KEY=shadow (read once).
[[nodiscard]] bool Enabled();

/// The fields the recording can name, one bit each.
enum KeyField : u32 {
    KfStageHashes = 1u << 0,
    KfVertexFormats = 1u << 1,
    KfPatchPoints = 1u << 2,
    KfColorTargets = 1u << 3,
    KfBlendControls = 1u << 4,
    KfWriteMasks = 1u << 5,
    KfCbShaderMask = 1u << 6,
    KfLogicOp = 1u << 7,
    KfSamples = 1u << 8,
    KfMrtMask = 1u << 9,
    KfMotionVectors = 1u << 10,
    KfV2Stages = 1u << 11,
    KfZFormat = 1u << 12,
    KfStencilFormat = 1u << 13,
    KfDepthClamp = 1u << 14,
    KfDepthClip = 1u << 15,
    KfClipSpace = 1u << 16,
    KfProvoking = 1u << 17,
    KfPrimType = 1u << 18,
    KfPolygonMode = 1u << 19,
    KfColorAttachments = 1u << 20,
    KfCount = 21,
};

/// The key the record names, and which of its fields the recording knows (the rest need state it
/// does not carry, e.g. the upscaler's motion selection).
struct RecordKey {
    GraphicsPipelineKey key;
    u32 known = 0;    ///< KeyField bits
    u32 admitted = 0; ///< stages with an admission slot (their hash is in key.stage_hashes)
    /// Stages whose variant came from stage B's publication (not the admission's Ready variant).
    u32 published = 0;
    /// Of those, the stages whose published variant is Ready.
    u32 published_ready = 0;
    /// The admission names both a motion and a plain variant of the vertex program (or only a
    /// motion fragment): the record cannot tell which one the draw used.
    bool motion_unknown = false;
    bool valid = false;
};

/// PipelineCache::MotionPossible evaluated on the record: Unknown when the fold did not track the
/// stage enable (the plain-VS test needs it).
enum class MotionPossibility : u8 { No = 0, Yes = 1, Unknown = 2 };
[[nodiscard]] MotionPossibility MotionPossibleOf(const BbGnmShadow::PassDraw& draw);

/// Whether the draw is a motion draw, from what the admission slot lists: `vs_motion`/`vs_plain`
/// count the vertex entries of each kind, `other_motion` the motion entries of other stages.
/// `unknown` marks the draws the record cannot name (they keep motion_vectors set and stay out
/// of the light replay).
struct MotionResolution {
    bool want = false;
    bool unknown = false;
};
[[nodiscard]] MotionResolution ResolveMotion(MotionPossibility possible, u32 vs_motion,
                                             u32 vs_plain, u32 other_motion,
                                             BbResources::VsMotionBuf vs_motion_buf);

/// The draw conditions a record can name for the pair gate's variant class: the primitive type,
/// the presence of a fragment program, an indirect draw. Motion is stage B's selection (it reads
/// the vertex stage's V# buffers) and has no field in the record, so the publication keeps it
/// apart and a record lookup prefers the non-motion variant.
[[nodiscard]] u32 ConditionsOfDraw(const BbGnmShadow::PassDraw& draw);

/// The host's mixed sample-count support (Instance::IsMixedAnySamplesSupported/DepthSamples): the
/// shadow has no instance, and the key's sample counts depend on it.
void SetSampleCaps(bool mixed_any, bool mixed_depth);

/// Fold thread: assembles the key of a recorded draw. `draw` is the published record, its packet
/// and submission identify the admission slot. Returns an invalid key when the draw has no
/// admission record (stage B may still have picked a pipeline for it).
RecordKey Build(const BbGnmShadow::PassDraw& draw);

/// Which known fields differ (KeyField bits); `known` receives the fields the comparison could
/// cover for this draw (motion/mixed-sample/attribute-format exceptions included).
[[nodiscard]] u32 DiffFields(const RecordKey& record, const GraphicsPipelineKey& stage_b,
                             u32& known);

/// Stage B thread, under the pass shadow's lock: counts the comparison of one joined draw.
void NoteJoin(const RecordKey& record, const GraphicsPipelineKey& stage_b);

/// Prints the per-field counters (from the pass shadow's Report, under the same lock).
void Report();

/// The field names, in KeyField order (KfCount entries).
[[nodiscard]] const char* FieldName(u32 index);

} // namespace Vulkan::ReadyKeyShadow
