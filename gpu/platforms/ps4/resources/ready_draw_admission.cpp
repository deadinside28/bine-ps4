// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "resources/ready_draw_admission.h"

#include <algorithm>
#include <array>
#include <bit>
#include <csetjmp>
#include <cstring>
#include <span>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "gcn/regs_geometry.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"
#include "resources/ready_bindless_index.h"
#include "resources/ready_image_values.h"
#include "resources/ready_sampler_values.h"
#include "resources/ready_value_cache.h"
#include "resources/ready_vs_motion_classify.h"
#include "shader/runtime_info.h"
#include "shader/v2/plan/sampler_edits.h"
#include "shim/gnm_fold_profile.h"

namespace BbResources {
namespace {

constexpr u32 kMaxChunks = 32;
constexpr u32 kIndexWords = 8;
constexpr u32 kIndexPerStage = 8;
constexpr u32 kIndexNoEntry = 0xFFFFu;

enum class ReadyRegStatus : u32 {
    Missing = 0,
    Pending = 1,
    PublishedEligible = 2,
    ContextUnavailable = 3,
};

[[nodiscard]] bool ReadyMipBiasWanted() {
    static const bool on = [] {
        return BinePs4::Ready()->ready_wanted() != 0 && !bb_env_off("BB_V2_READY_MIP_BIAS");
    }();
    return on;
}

void ClearIndexEntries(BineReadyIndexBlock& block) noexcept {
    constexpr u32 kNoPair = kIndexNoEntry | (kIndexNoEntry << 16u);
    for (u32& w : block.image) {
        w = kNoPair;
    }
    for (u32& w : block.sampler) {
        w = kNoPair;
    }
}

void PutIndexEntry(u32 (&words)[kIndexWords], u32 entry, u32 index) noexcept {
    if (entry >= 2u * kIndexWords) {
        return;
    }
    const u32 shift = (entry % 2u) * 16u;
    words[entry / 2u] =
        (words[entry / 2u] & ~(0xFFFFu << shift)) | ((index & 0xFFFFu) << shift);
}

/// The scan's evaluate_variant guards V2BindTables::Resolve the same way: a stale SRT pointer
/// must be a rejection, not a fault of the fold thread.
template <typename F>
bool Guarded(F&& body) {
    sigjmp_buf recover;
    sigjmp_buf** const slot = BinePs4::Host::FaultRecoverSlot();
    sigjmp_buf* const saved = *slot;
    if (sigsetjmp(recover, 0) != 0) {
        *slot = saved;
        return false;
    }
    *slot = &recover;
    body();
    *slot = saved;
    return true;
}

[[nodiscard]] u16 ExpandPairMask(u16 root_ptr_mask) {
    u16 out = 0;
    for (u32 i = 0; i < 15; ++i) {
        if ((root_ptr_mask & (1u << i)) != 0) {
            out |= static_cast<u16>(3u << i);
        }
    }
    return out;
}

/// A descriptor whose table words are one contiguous sharp in one root pair: the common T#/S#
/// shape, and the case where collecting a chunk per word is redundant.
[[nodiscard]] bool ContiguousTable(const BineReadyDescriptorBinding& binding, u32 count) {
    for (u32 i = 1; i < count; ++i) {
        if (binding.source[i] != binding.source[0] ||
            u64(binding.table_offset[i]) != u64(binding.table_offset[0]) + u64(i) * 4) {
            return false;
        }
    }
    return true;
}

/// The bytes a published variant may read from the table behind user-data pair `src`: the
/// words it names (up to the end of the one being collected) and the root reads of the shader.
[[nodiscard]] u64 TableSpan(const PublishedStageView& v, u32 src, u64 word_offset, u64 word_bytes) {
    u64 span = word_offset + word_bytes;
    if (src < v.root_read_bytes.size() && (v.root_ptr_mask & (1u << src)) != 0) {
        span = std::max<u64>(span, v.root_read_bytes[src]);
    }
    return span;
}

/// The 64 KiB chunks the draw's SRT words name, over every candidate variant: the same set and
/// limit the scan's collect_chunks builds before its trap check. The library-written chunks are
/// kept apart: BB_V2_READY_TRAP_TABLES arms those (the scan arms them on the draw it walks).
struct ChunkSet {
    u64 dcb_lo = 0;
    u64 dcb_hi = 0;
    u64 ib_lo = 0;
    u64 ib_hi = 0;
    std::array<u32, kMaxChunks> chunks{};
    u32 count = 0;
    std::array<u32, kMaxChunks> lib_chunks{};
    u32 lib_count = 0;
    BbGnmAdmitContracts::OneShotRanges oneshot{};

    /// `table_base`/`table_span` (0: none) name the whole table the word at `address` belongs to
    /// and the bytes the draw may read from its base (the SRT root span): the contracts judge that
    /// span, not the width of the one word being collected.
    bool Add(u64 address, u64 size, bool lib, u64 table_base = 0, u64 table_span = 0) {
        if (size == 0) {
            return true;
        }
        if (BinePs4::ChunkEpoch::Table() == nullptr) {
            return false;
        }
        address &= 0xFFFFFFFFFFFFull;
        if (address >= BinePs4::ChunkEpoch::Limit) {
            return false;
        }
        if (size > BinePs4::ChunkEpoch::Limit - address) {
            size = BinePs4::ChunkEpoch::Limit - address;
        }
        if (BbGnmAdmitContracts::Enabled()) {
            u64 one_base = address;
            u64 one_size = size;
            if (table_base != 0 && table_base <= address) {
                one_base = table_base;
                one_size = std::max<u64>(table_span, address + size - table_base);
            }
            if (BbGnmAdmitContracts::IsOneShotCbRange(dcb_lo, dcb_hi, ib_lo, ib_hi, one_base,
                                                      one_size) &&
                oneshot.Add(one_base, one_size)) {
                BbGnmAdmitContracts::NoteCbArenaHit();
                return true;
            }
            BbGnmAdmitContracts::NoteCbArenaOutside();
        }
        const u32 first = static_cast<u32>(address >> BinePs4::ChunkEpoch::Shift);
        const u32 last = static_cast<u32>((address + size - 1) >> BinePs4::ChunkEpoch::Shift);
        for (u32 c = first; c <= last; ++c) {
            if (!AddChunk(c, lib)) {
                return false;
            }
        }
        return true;
    }

    /// One chunk, deduplicated against the set and the library-written subset.
    bool AddChunk(u32 c, bool lib) {
        bool exists = false;
        for (u32 i = 0; i < count; ++i) {
            if (chunks[i] == c) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            if (count >= kMaxChunks) {
                return false;
            }
            chunks[count++] = c;
        }
        if (!lib) {
            return true;
        }
        for (u32 i = 0; i < lib_count; ++i) {
            if (lib_chunks[i] == c) {
                return true;
            }
        }
        if (lib_count < kMaxChunks) {
            lib_chunks[lib_count++] = c;
        }
        return true;
    }

    void ArmLibraryChunks() const {
        if (BinePs4::Ready()->traps_enabled() == 0) {
            return;
        }
        for (u32 i = 0; i < lib_count; ++i) {
            BinePs4::Ready()->traps_arm(u64(lib_chunks[i]) << BinePs4::ChunkEpoch::Shift,
                                        u64(1) << BinePs4::ChunkEpoch::Shift);
        }
    }

    [[nodiscard]] u64 EpochSum() const {
        const auto* table = BinePs4::ChunkEpoch::Table();
        if (table == nullptr || count == 0) {
            return 0;
        }
        u64 sum = 0;
        for (u32 i = 0; i < count; ++i) {
            sum += __atomic_load_n(&table[chunks[i]], __ATOMIC_ACQUIRE);
        }
        return sum;
    }

    [[nodiscard]] bool AllTrapped() const {
        if (count == 0) {
            return true;
        }
        if (BinePs4::ChunkEpoch::Table() == nullptr) {
            return false;
        }
        for (u32 i = 0; i < count; ++i) {
            if (!BinePs4::ChunkEpoch::Trapped(u64(chunks[i]) << BinePs4::ChunkEpoch::Shift,
                                            u64(1) << BinePs4::ChunkEpoch::Shift)) {
                return false;
            }
        }
        return true;
    }
};

/// The state one Admit call keeps across the stage visits.
struct Pass {
    std::span<const u32> ud;
    u16 valid = 0;
    u16 lib = 0;
    u32 seen = 0;                       ///< published variants of the stage pair
    bool profile = false;               ///< the fold profile is on: count what is walked
    bool fast = false;                  ///< BB_V2_READY_ADMIT_FAST: one Add per contiguous sharp
    AdmitReason primary = AdmitReason::None;
    ChunkSet* chunks = nullptr;         ///< the collect pass; null in the evaluate pass
    AdmissionVerdict* verdict = nullptr; ///< the evaluate pass only
    /// BB_V2_READY_INDEX_ON_WORKERS: where the evaluate pass builds the draw push block T#/S#
    /// indices, and the table epoch its mirror lookups run under. Null in the collect pass.
    BineReadyIndexBlock* index = nullptr;
    u32 index_epoch = 0;
    VsMotionAcc vs_motion; ///< the evaluate pass: the vertex variants' motion-buffer answers
};

void NoteReject(Pass& pass, AdmitReason reason) {
    if (pass.primary == AdmitReason::None) {
        pass.primary = reason;
    }
}

/// Why a registration memo was refused, when the fold profile is on: the dirty-table case is the
/// one no remember-by-value can answer on its own, so it is counted apart. The image epochs are
/// split further: written targets (I1) and a registration are the two that move every frame.
void NoteMemoMiss(bool profile, bool sampler, const ReadyValues::ValueMemo& memo,
                  const ReadyValues::ValueEpoch& epoch) {
    if (!profile) {
        return;
    }
    const u16 mask = ReadyValues::MemoMissMask(memo, epoch);
    BbGnmShadow::AdmitCounter counter = BbGnmShadow::kAdmitImageMissOther;
    if ((mask & ReadyValues::MemoMissTableNotQuiet) != 0) {
        counter = sampler ? BbGnmShadow::kAdmitSamplerMissQuiet : BbGnmShadow::kAdmitImageMissQuiet;
    } else if ((mask & ReadyValues::MemoMissStatus) != 0) {
        counter = sampler ? BbGnmShadow::kAdmitSamplerMissStatus : BbGnmShadow::kAdmitImageMissStatus;
    } else if (sampler) {
        counter = BbGnmShadow::kAdmitSamplerMissOther;
    } else if ((mask & ReadyValues::MemoMissWrittenTargets) != 0) {
        counter = BbGnmShadow::kAdmitImageMissWritten;
    } else if ((mask & ReadyValues::MemoMissRegistrationSeq) != 0) {
        counter = BbGnmShadow::kAdmitImageMissSeq;
    } else if ((mask & (ReadyValues::MemoMissTableEpoch | ReadyValues::MemoMissInvalidation |
                        ReadyValues::MemoMissLocalEpoch |
                        ReadyValues::MemoMissPendingPublished)) != 0) {
        counter = BbGnmShadow::kAdmitImageMissEpoch;
    }
    BbGnmShadow::CountAdmit(counter);
}

/// Times one region of the verdict when the fold profile is on (BB_GNM_READY_CAPTURE_PROFILE).
/// The regions are disjoint, so their sum names the rest of Admit.
struct PartTimer {
    BbGnmShadow::FoldPart part;
    bool on;
    u64 at = 0;

    PartTimer(bool enabled, BbGnmShadow::FoldPart which) noexcept
        : part(which), on(enabled) {
        if (on) {
            at = __rdtsc();
        }
    }
    ~PartTimer() {
        if (on) {
            BbGnmShadow::AddFoldPart(part, __rdtsc() - at);
        }
    }
    PartTimer(const PartTimer&) = delete;
    PartTimer& operator=(const PartTimer&) = delete;
};

/// The Ready table's status named as the registry's own; a switch, so reordering either enum
/// Map the host registration status into the compact ValueStatus stored inside the memo.
[[nodiscard]] ReadyValues::ValueStatus ValueStatusOf(ReadyRegStatus status) noexcept {
    switch (status) {
    case ReadyRegStatus::Missing:
        return ReadyValues::ValueStatus::Missing;
    case ReadyRegStatus::Pending:
        return ReadyValues::ValueStatus::Pending;
    case ReadyRegStatus::PublishedEligible:
        return ReadyValues::ValueStatus::PublishedEligible;
    case ReadyRegStatus::ContextUnavailable:
        return ReadyValues::ValueStatus::ContextUnavailable;
    }
    return ReadyValues::ValueStatus::None;
}

/// The reverse switch, for a memo hit: the answer PreRegister returned when the memo was filled.
[[nodiscard]] ReadyRegStatus RegStatusOf(ReadyValues::ValueStatus status) noexcept {
    switch (status) {
    case ReadyValues::ValueStatus::Missing:
        return ReadyRegStatus::Missing;
    case ReadyValues::ValueStatus::Pending:
        return ReadyRegStatus::Pending;
    case ReadyValues::ValueStatus::PublishedEligible:
        return ReadyRegStatus::PublishedEligible;
    case ReadyValues::ValueStatus::ContextUnavailable:
        return ReadyRegStatus::ContextUnavailable;
    case ReadyValues::ValueStatus::None:
        break;
    }
    return ReadyRegStatus::Missing;
}

/// The scan's collect_chunks body (bbport_gnm_ready.cpp:876-925), without its trap arming and
/// census; the count of published variants rides along so one traversal answers both the
/// scan's NoCandidate check and its chunk collection.
void CollectVariant(void* ctx, const PublishedStageView& v) {
    Pass& pass = *static_cast<Pass*>(ctx);
    ++pass.seen;
    if (pass.profile) {
        BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitVariants);
    }
    const u16 need_ud = v.sharp_ud_mask | ExpandPairMask(v.root_ptr_mask);
    if ((pass.valid & need_ud) != need_ud) {
        return;
    }
    const PartTimer chunk_timer(pass.profile, BbGnmShadow::kFoldAdmitChunk);
    for (const auto& slot : v.resources) {
        if (slot.binding.table_mask == 0) {
            continue;
        }
        // A contiguous T# (8 words) / S# (4) is one address range: the same chunks the word loop
        // below names, with one bound check and one Add. Anything else (an offset split over two
        // root pairs, a partial mask, a range that would leave the memory limit) keeps the loop.
        const u32 dwords = std::min<u32>(slot.binding.dwords, 8);
        if (pass.fast && dwords != 0 &&
            (slot.binding.table_mask & u32((1u << dwords) - 1u)) == u32((1u << dwords) - 1u) &&
            ContiguousTable(slot.binding, dwords)) {
            const u32 src = slot.binding.source[0];
            if (src + 1 < pass.ud.size()) {
                const u64 ptr =
                    (u64(pass.ud[src]) | (u64(pass.ud[src + 1]) << 32)) & 0xFFFFFFFFFFFFull;
                // Add's own mask, and no wrap: a base that the mask would move is not the range
                // the per-word loop would name, so it takes the loop.
                const u64 raw = ptr + slot.binding.table_offset[0];
                const u64 base = raw & 0xFFFFFFFFFFFFull;
                if (ptr != 0 && raw == base && base <= BinePs4::ChunkEpoch::Limit &&
                    u64(dwords) * 4 <= BinePs4::ChunkEpoch::Limit - base) {
                    if (pass.profile) {
                        BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitChunkAdds, dwords);
                    }
                    const bool lib = (pass.lib & (3u << src)) == (3u << src);
                    if (!pass.chunks->Add(base, u64(dwords) * 4, lib, ptr,
                                          TableSpan(v, src, slot.binding.table_offset[0],
                                                    u64(dwords) * 4))) {
                        NoteReject(pass, AdmitReason::Resolve);
                        return;
                    }
                    continue;
                }
            }
        }
        for (u32 i = 0; i < slot.binding.dwords && i < 8; ++i) {
            if ((slot.binding.table_mask & (1u << i)) == 0) {
                continue;
            }
            const u32 src = slot.binding.source[i];
            if (src + 1 >= pass.ud.size()) {
                NoteReject(pass, AdmitReason::Resolve);
                return;
            }
            const u64 ptr =
                (u64(pass.ud[src]) | (u64(pass.ud[src + 1]) << 32)) & 0xFFFFFFFFFFFFull;
            if (ptr == 0) {
                continue;
            }
            if (pass.profile) {
                BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitChunkAdds);
            }
            const bool lib = (pass.lib & (3u << src)) == (3u << src);
            if (!pass.chunks->Add(ptr + slot.binding.table_offset[i], sizeof(u32), lib, ptr,
                                  TableSpan(v, src, slot.binding.table_offset[i], sizeof(u32)))) {
                NoteReject(pass, AdmitReason::Resolve);
                return;
            }
        }
    }
}

/// The scan's evaluate_variant body (bbport_gnm_ready.cpp:1004-1140), minus its trace and its
/// ready_fetch capture, which the verdict does not read.
void EvaluateVariant(void* ctx, const PublishedStageView& v) {
    Pass& pass = *static_cast<Pass*>(ctx);
    ++pass.seen;
    AdmissionVerdict& verdict = *pass.verdict;
    // BB_V2_READY_INDEX_ON_WORKERS: this stage half of the draw push index block, filled as the
    // loop below resolves each T#/S#. It is committed only with the stage: a variant rejected
    // after some entries were packed must not lend them to the one that is admitted.
    BineReadyIndexBlock index{};
    const bool collecting = pass.index != nullptr &&
                            (v.sw_stage == u32(Shader::SwStage::Vertex) ||
                             v.sw_stage == u32(Shader::SwStage::Fragment));
    u32 index_base = 0;
    if (collecting) {
        index = *pass.index;
        index_base = v.sw_stage == u32(Shader::SwStage::Vertex) ? kIndexPerStage : 0;
        constexpr u32 kNoPair = kIndexNoEntry | (kIndexNoEntry << 16u);
        for (u32 w = 0; w < kIndexPerStage / 2u; ++w) {
            index.image[index_base / 2u + w] = kNoPair;
            index.sampler[index_base / 2u + w] = kNoPair;
        }
    }
    if (pass.profile) {
        BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitVariants);
    }
    static const bool unified_mip_bias = !bb_env_off("BB_V2_READY_UNIFIED_MIP_BIAS");
    const bool active_bias = BinePs4::Ready()->scene_mip_bias_active() != 0;
    const bool mip_bias_mismatch =
        active_bias ? !v.uses_scene_mip_bias : (!unified_mip_bias && v.uses_scene_mip_bias);
    if (v.sw_stage == u32(Shader::SwStage::Fragment) &&
        std::popcount(v.mrt_mask & 0xffu) >= 5 &&
        ReadyMipBiasWanted() && mip_bias_mismatch) {
        NoteReject(pass, AdmitReason::Resolve);
        return;
    }
    const u16 need_ud = v.sharp_ud_mask | ExpandPairMask(v.root_ptr_mask);
    if ((pass.valid & need_ud) != need_ud) {
        NoteReject(pass, AdmitReason::Prov);
        return;
    }
    const std::uint16_t ce_mask =
        (BinePs4::Ready()->non_ready_admit_wanted() != 0) ? v.cpu_root_ptr_mask : v.root_ptr_mask;
    if (BinePs4::Ready()->stage_touches_ce(ce_mask, pass.ud.data(), u32(pass.ud.size()),
                                           v.root_read_bytes.data(),
                                           u32(v.root_read_bytes.size())) != 0) {
        NoteReject(pass, AdmitReason::Ce);
        return;
    }
    if (BinePs4::Ready()->stage_roots_backed(v.root_ptr_mask, pass.ud.data(), u32(pass.ud.size()),
                                             v.root_read_bytes.data(),
                                             u32(v.root_read_bytes.size())) == 0) {
        NoteReject(pass, AdmitReason::Resolve);
        return;
    }
    if ((pass.lib & need_ud) != need_ud) {
        NoteReject(pass, AdmitReason::Prov);
        return;
    }

    u64 variant_req_seq = 0;
    for (const auto& slot : v.resources) {
        std::array<u32, 8> dwords{};
        bool resolved = false;
        if (pass.profile) {
            BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitSlots);
            BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitGuarded);
        }
        {
            const PartTimer resolve_timer(pass.profile, BbGnmShadow::kFoldAdmitResolve);
            if (!Guarded([&] {
                    resolved = BinePs4::Ready()->resolve_bind_table_binding(
                                   &slot.binding, pass.ud.data(), u32(pass.ud.size()),
                                   dwords.data()) != 0;
                }) ||
                !resolved) {
                NoteReject(pass, AdmitReason::Resolve);
                return;
            }
        }

        if (slot.binding.kind == 2u /* SampledImage */) {
            const PartTimer image_timer(pass.profile, BbGnmShadow::kFoldAdmitImage);
            // The by-value registry (3a-3) answers both halves the scan asks for: the pure
            // derivation (spec key, bindless kind, null) and, while nothing it was derived from
            // changed, the registration memo. A memo miss runs the scan's own PreRegister and
            // records its answer, so a hit is the same answer without the table lock.
            const ReadyValues::ImageLookup lookup =
                ReadyValues::LookupImage(dwords, slot.binding.usage, v.force_degamma);
            if (pass.profile) {
                BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitImageSlots);
                if (lookup.memo_valid) {
                    BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitImageMemoHits);
                }
            }
            if (!lookup.value.matched) {
                NoteReject(pass, AdmitReason::Resolve);
                return;
            }
            if (lookup.value.is_null) {
                continue;
            }
            if (lookup.value.spec_key != slot.expected_spec_key ||
                lookup.value.bindless_kind != slot.bindless_kind) {
                NoteReject(pass, AdmitReason::Resolve);
                return;
            }
            u32 status = 0; // RegStatus: 3 PublishedEligible, 2 Pending
            u64 required_seq = 0;
            const u32 spec_key = lookup.value.spec_key;
            if (lookup.memo_valid) {
                status = u32(RegStatusOf(lookup.value.memo.status));
                required_seq = lookup.value.memo.required_seq;
            } else {
                // The stamp is captured before the call: a change during it must stale the memo,
                // not mark the old answer fresh (the scan does the same). The detailed snapshot
                // only feeds the miss histogram, so it is taken only when profiling.
                const ReadyValues::ValueEpoch epoch =
                    pass.profile ? ReadyValues::CaptureValueEpoch()
                                 : ReadyValues::CaptureMemoEpoch();
                if (pass.profile) {
                    NoteMemoMiss(pass.profile, false, lookup.value.memo, epoch);
                }
                BineReadyRegisterResult res{};
                BinePs4::Ready()->pre_register_image_slot(dwords.data(), spec_key, &res);
                ReadyValues::MemoFill fill;
                fill.status = ValueStatusOf(static_cast<ReadyRegStatus>(res.status));
                fill.table_slot = res.table_slot;
                fill.required_seq = res.required_seq;
                fill.image_tag = res.image_tag;
                fill.image_gen = res.image_gen;
                fill.epoch = epoch;
                ReadyValues::NoteImageMemo(dwords, slot.binding.usage, v.force_degamma, fill);
                status = u32(res.status);
                required_seq = res.required_seq;
            }
            if (status != u32(ReadyRegStatus::PublishedEligible) &&
                status != u32(ReadyRegStatus::Pending)) {
                NoteReject(pass, AdmitReason::Register);
                return;
            }
            variant_req_seq = std::max(variant_req_seq, required_seq);
            if (collecting && slot.ordinal < kIndexPerStage) {
                u32 bindless = 0;
                if (BinePs4::Ready()->lookup_image_index(dwords.data(), spec_key, pass.index_epoch,
                                                         &bindless) != 0) {
                    PutIndexEntry(index.image, index_base + slot.ordinal, bindless);
                }
            }
        } else if (slot.binding.kind == 4u /* Sampler */) {
            const PartTimer sampler_timer(pass.profile, BbGnmShadow::kFoldAdmitSampler);
            const std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
            const bool apply_mip_bias = ((slot.expected_spec_key >> 8) & 1u) != 0;
            const ReadyValues::SamplerLookup lookup = ReadyValues::LookupSampler(
                raw4, slot.binding.usage, slot.binding.sampler_edits, apply_mip_bias);
            if (pass.profile) {
                BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitSamplerSlots);
                if (lookup.memo_valid) {
                    BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitSamplerMemoHits);
                }
            }
            if (!lookup.value.matched) {
                NoteReject(pass, AdmitReason::Resolve);
                return;
            }
            if (lookup.value.spec_key != slot.expected_spec_key) {
                NoteReject(pass, AdmitReason::Resolve);
                return;
            }
            u32 status = 0;
            u64 required_seq = 0;
            const u32 spec_key = lookup.value.spec_key;
            if (lookup.memo_valid) {
                status = u32(RegStatusOf(lookup.value.memo.status));
                required_seq = lookup.value.memo.required_seq;
            } else {
                const ReadyValues::ValueEpoch epoch =
                    pass.profile ? ReadyValues::CaptureValueEpoch()
                                 : ReadyValues::CaptureMemoEpoch();
                if (pass.profile) {
                    NoteMemoMiss(pass.profile, true, lookup.value.memo, epoch);
                }
                BineReadyRegisterResult res{};
                BinePs4::Ready()->pre_register_sampler_slot(raw4.data(), spec_key, &res);
                ReadyValues::MemoFill fill;
                fill.status = ValueStatusOf(static_cast<ReadyRegStatus>(res.status));
                fill.table_slot = res.table_slot;
                fill.required_seq = res.required_seq;
                fill.epoch = epoch;
                ReadyValues::NoteSamplerMemo(raw4, slot.binding.usage, slot.binding.sampler_edits,
                                             fill, apply_mip_bias);
                status = u32(res.status);
                required_seq = res.required_seq;
            }
            if (status != u32(ReadyRegStatus::PublishedEligible) &&
                status != u32(ReadyRegStatus::Pending)) {
                NoteReject(pass, AdmitReason::Register);
                return;
            }
            variant_req_seq = std::max(variant_req_seq, required_seq);

            if (slot.binding.sampler_edits != 0) {
                const u32 edited0 =
                    GcnV2::Plan::ApplySamplerEdits(raw4[0], slot.binding.sampler_edits);
                if (edited0 != raw4[0]) {
                    const std::array<u32, 4> edited4{edited0, raw4[1], raw4[2], raw4[3]};
                    BineReadyRegisterResult edit_res{};
                    BinePs4::Ready()->pre_register_sampler_slot(edited4.data(), spec_key, &edit_res);
                    if (edit_res.status != u8(ReadyRegStatus::PublishedEligible) &&
                        edit_res.status != u8(ReadyRegStatus::Pending)) {
                        NoteReject(pass, AdmitReason::Register);
                        return;
                    }
                    variant_req_seq = std::max(variant_req_seq, edit_res.required_seq);
                }
            }
            if (collecting && slot.ordinal < kIndexPerStage) {
                u32 bindless = 0;
                if (BinePs4::Ready()->lookup_sampler_index(raw4.data(), spec_key, pass.index_epoch,
                                                           &bindless) != 0) {
                    PutIndexEntry(index.sampler, index_base + slot.ordinal, bindless);
                }
            }
        }
    }

    if (verdict.admitted_count < verdict.admitted.size()) {
        if (collecting) {
            *pass.index = index; // this stage's entries join the draw's block, nothing earlier
        }
        if (v.sw_stage == u32(Shader::SwStage::Vertex) && v.vertex_sharps_known) {
            // Only an admitted variant names the draw's skeleton buffer; the V#s are read from
            // the same user data the resources above were.
            pass.vs_motion.Note(ClassifyVertexSharps(v.vertex_sharps, pass.ud, pass.valid,
                                                     [](auto&& body) { return Guarded(body); }));
        }
        verdict.admitted[verdict.admitted_count++] = AdmittedStageView{
            .pgm_hash = v.pgm_hash,
            .stage_state = v.stage_state,
            .sw_stage = v.sw_stage,
            .flags = v.flags,
            .mrt_mask = v.mrt_mask,
        };
        verdict.required_seq = std::max(verdict.required_seq, variant_req_seq);
    }
}

} // namespace

AdmissionVerdict Admit(const RecordedDrawState& draw, const StageVariantSource& source,
                       bool arm_tables, bool collect_index) {
    AdmissionVerdict verdict;
    verdict.reason = AdmitReason::NoStage;
    if (source.visit == nullptr || !draw.stage_enable_known) {
        return verdict;
    }

    // The scan evaluates active stages in a fixed order (vertex-slot stage, auxiliary stages, then
    // fragment); the first rejecting variant names the class, so the stage order is part of the
    // answer.
    struct Stage {
        u64 pgm = 0;
        u32 sw_stage = 0;
        const std::array<u32, 16>* ud = nullptr;
        u16 valid = 0;
        u16 lib = 0;
    };
    std::array<Stage, 4> stages{};
    u32 stage_count = 0;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    const auto mode = static_cast<Vgt>(draw.stage_enable);
    if (mode == Vgt::Vs) {
        if (draw.ps_pgm == 0 && draw.vs_pgm == 0) {
            return verdict;
        }
        if (draw.vs_pgm != 0) {
            stages[stage_count++] = Stage{draw.vs_pgm, u32(Shader::SwStage::Vertex), &draw.vs_ud,
                                          draw.vs_valid, draw.vs_lib};
        }
        if (draw.ps_pgm != 0) {
            stages[stage_count++] = Stage{draw.ps_pgm, u32(Shader::SwStage::Fragment), &draw.ps_ud,
                                          draw.ps_valid, draw.ps_lib};
        }
    } else if (BinePs4::Ready()->ready_geom_tess_wanted() != 0 && mode == Vgt::LsHs) {
        if (draw.vs_pgm == 0 || draw.aux_pgm[0] == 0 || draw.aux_pgm[1] == 0) {
            return verdict;
        }
        stages[stage_count++] = Stage{draw.vs_pgm, u32(Shader::SwStage::Vertex), &draw.vs_ud,
                                      draw.vs_valid, draw.vs_lib};
        stages[stage_count++] = Stage{draw.aux_pgm[0], u32(Shader::SwStage::TessellationControl),
                                      &draw.aux_ud[0], draw.aux_valid[0], draw.aux_lib[0]};
        stages[stage_count++] = Stage{draw.aux_pgm[1], u32(Shader::SwStage::TessellationEval),
                                      &draw.aux_ud[1], draw.aux_valid[1], draw.aux_lib[1]};
        if (draw.ps_pgm != 0) {
            stages[stage_count++] = Stage{draw.ps_pgm, u32(Shader::SwStage::Fragment), &draw.ps_ud,
                                          draw.ps_valid, draw.ps_lib};
        }
    } else if (BinePs4::Ready()->ready_geom_tess_wanted() != 0 && mode == Vgt::EsGs) {
        if (draw.vs_pgm == 0 || draw.aux_pgm[0] == 0) {
            return verdict;
        }
        stages[stage_count++] = Stage{draw.vs_pgm, u32(Shader::SwStage::Vertex), &draw.vs_ud,
                                      draw.vs_valid, draw.vs_lib};
        stages[stage_count++] = Stage{draw.aux_pgm[0], u32(Shader::SwStage::Geometry),
                                      &draw.aux_ud[0], draw.aux_valid[0], draw.aux_lib[0]};
        if (draw.ps_pgm != 0) {
            stages[stage_count++] = Stage{draw.ps_pgm, u32(Shader::SwStage::Fragment), &draw.ps_ud,
                                          draw.ps_valid, draw.ps_lib};
        }
    } else {
        return verdict;
    }

    // BB_V2_READY_INDEX_ON_WORKERS: the draw push block's index halves are filled from the same
    // Resolve the evaluate pass runs. The mirror generation is read here, before the first
    // lookup of this draw: an entry remembered after a write would carry a stamp older than the
    // write and could be trusted by the draw, so the reader always over-invalidates.
    if (collect_index) {
        verdict.index.valid = 1;
        ClearIndexEntries(verdict.index);
        verdict.index.epoch = BinePs4::Ready()->published_epoch();
        verdict.index.generation = BinePs4::Ready()->index_generation();
    }

    ChunkSet chunks;
    chunks.dcb_lo = draw.dcb_lo;
    chunks.dcb_hi = draw.dcb_hi;
    chunks.ib_lo = draw.ib_lo;
    chunks.ib_hi = draw.ib_hi;
    Pass collect;
    collect.chunks = &chunks;
    collect.profile = BbGnmShadow::FoldProfileOn();
    collect.fast = ReadyValues::AdmitFastPath();
    for (u32 idx = 0; idx < stage_count; ++idx) {
        const Stage& st = stages[idx];
        if (st.pgm != 0) {
            collect.ud = *st.ud;
            collect.valid = st.valid;
            collect.lib = st.lib;
            const PartTimer visit_timer(collect.profile, BbGnmShadow::kFoldAdmitVisit);
            source.visit(st.pgm, st.sw_stage, &CollectVariant, &collect);
        }
    }
    if (collect.seen == 0) {
        verdict.reason = AdmitReason::NoCandidate;
        return verdict;
    }
    if (collect.primary == AdmitReason::Resolve) {
        verdict.reason = AdmitReason::Resolve;
        return verdict;
    }
    // BB_V2_READY_TRAP_TABLES: the chunks named by a library-written user-data pair are armed
    // here, before the trap check, exactly where the scan arms them. The scan did that on the
    // submission thread; with BB_V2_READY_SCAN_OFF_CAPTURED the fold is the only pass that walks
    // the draw, so it is the place that must arm (until the setPointerInUserData hook owns it).
    if (arm_tables) {
        chunks.ArmLibraryChunks();
    }
    if (!chunks.AllTrapped()) {
        verdict.reason = AdmitReason::Untrapped;
        return verdict;
    }
    verdict.chunk_count = chunks.count;
    verdict.chunks = chunks.chunks;
    verdict.oneshot = chunks.oneshot;
    if (collect.profile) {
        BbGnmShadow::CountAdmit(BbGnmShadow::kAdmitChunks, chunks.count);
    }
    // The moment the scan's ChunksTrappedAndHold compares at the draw: the chunk writes seen so
    // far. A game write after this point lifts a chunk and the slot is refused at BeginDraw.
    verdict.chunk_epoch = chunks.EpochSum();

    Pass evaluate;
    evaluate.verdict = &verdict;
    evaluate.profile = collect.profile;
    if (verdict.index.valid) {
        evaluate.index = &verdict.index;
        evaluate.index_epoch = verdict.index.epoch;
    }
    bool stage_failed = false;
    for (const Stage& s : stages) {
        if (s.pgm == 0) {
            continue;
        }
        evaluate.ud = *s.ud;
        evaluate.valid = s.valid;
        evaluate.lib = s.lib;
        const u32 seen_before = evaluate.seen;
        const u32 admitted_before = verdict.admitted_count;
        const PartTimer visit_timer(evaluate.profile, BbGnmShadow::kFoldAdmitVisit);
        source.visit(s.pgm, s.sw_stage, &EvaluateVariant, &evaluate);
        if (evaluate.seen > seen_before && verdict.admitted_count == admitted_before) {
            stage_failed = true;
        }
    }
    if (stage_failed || verdict.admitted_count == 0) {
        verdict.admitted_count = 0;
        verdict.reason = evaluate.primary == AdmitReason::None ? AdmitReason::Prov
                                                               : evaluate.primary;
        return verdict;
    }
    // BB_V2_READY_INDEX_ON_WORKERS: two admitted variants of one stage write the same half of the
    // block, so the last one would win while the draw may be recorded with the other one. Their
    // plans agree in practice, not by construction: such a draw takes the walk instead.
    if (verdict.index.valid) {
        for (u32 i = 0; i < verdict.admitted_count; ++i) {
            for (u32 j = i + 1; j < verdict.admitted_count; ++j) {
                if (verdict.admitted[i].sw_stage == verdict.admitted[j].sw_stage) {
                    verdict.index.valid = false;
                    i = verdict.admitted_count;
                    break;
                }
            }
        }
    }
    verdict.vs_motion_buf = evaluate.vs_motion.Result();
    verdict.reason = AdmitReason::None;
    return verdict;
}

} // namespace BbResources
