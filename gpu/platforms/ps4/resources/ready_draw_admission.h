// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the Ready admission verdict computed from the libGnm record (BB_V2_READY_ADMIT_RECORD
// =shadow, step 3a-2). The same checks the PM4 scan's evaluate_variant runs on the draw's user
// data and the published Ready variants, with no Shader::Info, no pipeline selection and no PM4:
// provenance (valid/lib user-data words), CE, backed SRT roots, table resolve, T#/S# spec keys,
// registration status and the table traps. The module reads the value tables through the same
// PreRegister calls the scan uses; a by-value registry (3a-3) will replace them behind the source.
#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "render/v2_ready_index_block.h"
#include "resources/ready_vs_motion.h"

namespace Vulkan::ShaderV2 {
struct ReadyResourceSlot;
struct DescriptorBinding;
} // namespace Vulkan::ShaderV2

namespace BbResources {

/// The record's view of one draw: the program addresses and both stages' user data with the
/// provenance masks the fold kept (a valid bit: a hooked call on this buffer wrote the word; a
/// lib bit: the packet that wrote it was named by a libGnm set*InUserData call).
struct RecordedDrawState {
    std::uint64_t vs_pgm = 0;
    std::uint64_t ps_pgm = 0;
    std::array<std::uint32_t, 16> vs_ud{};
    std::array<std::uint32_t, 16> ps_ud{};
    std::uint16_t vs_valid = 0;
    std::uint16_t ps_valid = 0;
    std::uint16_t vs_lib = 0;
    std::uint16_t ps_lib = 0;
    /// BB_GNM_LIB_ADMIT_CONTRACTS: the submitted DCB [dcb_lo, dcb_hi) and optional called
    /// INDIRECT_BUFFER [ib_lo, ib_hi) that own this draw, so one-shot in-CB SRT slices are
    /// admitted in O(1) without arming or checking 64 KiB mprotect traps.
    std::uint64_t dcb_lo = 0;
    std::uint64_t dcb_hi = 0;
    std::uint64_t ib_lo = 0;
    std::uint64_t ib_hi = 0;
    /// VGT_SHADER_STAGES_EN (0: plain VS; 0x45: LsHs, vs_* = LS, aux[0] = HS, aux[1] = DS;
    /// 0xB0: EsGs, vs_* = ES, aux[0] = GS).
    std::uint32_t stage_enable = 0;
    std::array<std::uint16_t, 2> aux_valid{};
    std::array<std::uint16_t, 2> aux_lib{};
    bool stage_enable_known = true;
    std::array<std::uint64_t, 2> aux_pgm{};
    std::array<std::array<std::uint32_t, 16>, 2> aux_ud{};
};

/// One published Ready variant of a stage, a view into the admission table owned by the libGnm
/// layer. Only valid inside the visit callback: `resources` points into the table.
struct PublishedStageView {
    std::uint64_t pgm_hash = 0;
    std::uint64_t stage_state = 0;
    std::uint32_t sw_stage = 0;
    std::uint32_t flags = 0;
    std::uint32_t mrt_mask = 0;
    std::uint16_t root_ptr_mask = 0;
    std::uint16_t cpu_root_ptr_mask = 0;
    std::uint16_t sharp_ud_mask = 0;
    bool force_degamma = false;
    bool uses_scene_mip_bias = false;
    std::array<std::uint32_t, 16> root_read_bytes{};
    std::span<const Vulkan::ShaderV2::ReadyResourceSlot> resources{};
    /// A vertex stage's storage-buffer descriptors (the motion-buffer rule's input).
    std::span<const Vulkan::ShaderV2::DescriptorBinding> vertex_sharps{};
    bool vertex_sharps_known = false;
};

/// The rejection class, by the scan's names (a subset: the record does not run the scan's
/// submission-mirror checks, so Early/SeqEarly/SeqLate have no record counterpart).
enum class AdmitReason : std::uint8_t {
    None = 0, ///< admitted
    NoStage,  ///< no stage header for either stage
    NoCandidate, ///< nothing published for either stage program yet
    Resolve,  ///< an SRT root does not resolve or is not backed
    Untrapped, ///< a chunk the SRT words name is not write-trapped
    Ce,       ///< an SRT root reads const-RAM the game has written
    Register, ///< a resource the value tables might admit is not registered
    Prov,     ///< the user-data provenance (valid words, libGnm writes) is incomplete
};

struct AdmittedStageView {
    std::uint64_t pgm_hash = 0;
    std::uint64_t stage_state = 0;
    std::uint32_t sw_stage = 0;
    std::uint32_t flags = 0;
    std::uint32_t mrt_mask = 0;
};

struct AdmissionVerdict {
    AdmitReason reason = AdmitReason::NoStage;
    std::uint8_t admitted_count = 0;
    std::array<AdmittedStageView, 16> admitted{};
    std::uint64_t required_seq = 0;
    /// The 64 KiB chunks the draw's SRT words name, taken by the same collect pass the scan runs
    /// (BB_V2_READY_TRAP_TABLES arms the library-written ones there). `chunk_epoch` is their
    /// per-chunk write epochs summed right after the trap check: the admission slot keeps it, so
    /// a game write between the verdict and the draw refuses the slot (ChunksTrappedAndHold).
    std::array<std::uint32_t, 32> chunks{};
    std::uint32_t chunk_count = 0;
    std::uint64_t chunk_epoch = 0;
    /// BB_GNM_LIB_ADMIT_CONTRACTS: the table ranges the verdict took as one-shot command-buffer
    /// memory instead of chunks. Nothing guards them but this set: whoever publishes the verdict
    /// re-checks it after the reads (BbGnmAdmitContracts::OneShotRangesClean), and again when the
    /// draw is recorded.
    BbGnmAdmitContracts::OneShotRanges oneshot{};
    /// BB_V2_READY_INDEX_ON_WORKERS: the draw push block T#/S# index halves, computed here
    /// because this walk already resolves every resource by value, with the table epoch and the
    /// mirror generation (read before the lookups) that say whether it is still the mirror
    /// answer. `valid` stays false unless the caller asked for it.
    Vulkan::V2Ready::IndexBlock index{};
    /// The vertex stage's motion-buffer answer over the admitted vertex variants.
    VsMotionBuf vs_motion_buf = VsMotionBuf::Unknown;
};

/// Enumerates the admission table's Ready variants of one stage. Implemented by the libGnm layer
/// (bbport_gnm_ready.cpp): the visit runs under the table's lock and must not recurse.
struct StageVariantSource {
    void (*visit)(std::uint64_t pgm_addr, std::uint32_t sw_stage,
                  void (*fn)(void*, const PublishedStageView&), void* fn_ctx) noexcept =
        nullptr;
};

/// The record's admission verdict for one draw. Runs the scan's checks in the scan's order (the
/// first rejecting variant names the class, VS before PS) and returns the admitted stage set.
/// `arm_tables` is the scan's own trap step: BB_V2_READY_TRAP_TABLES arms the 64 KiB chunks the
/// library-written SRT words name before the trap check. Only the fold that publishes the verdict
/// (BB_V2_READY_SCAN_OFF_CAPTURED) asks for it; the shadow only compares and must not change what
/// the scan sees (a shadow that armed chunks would lower its own cp_rej untrap).
AdmissionVerdict Admit(const RecordedDrawState& draw, const StageVariantSource& source,
                       bool arm_tables = false, bool collect_index = false);

} // namespace BbResources
