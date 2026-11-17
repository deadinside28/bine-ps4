// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/raster_internal.h"
#include <algorithm>
#include <cstring>
#include "bbport_button_prompts.h"
#include "render/bindless.h"
#include "render/gcn_to_vk.h"
#include "render/v2_bind_image.h"
#include "render/v2_ready.h"
#include "render/v2_ready_cpu.h"
#include "render/v2_ready_index_block.h"
#include "render/v2_ready_reads.h"
#include "render/v2_bind_tables.h"
#include "render/shader_v2.h"
#include "resources/ready_bindless_index.h"
#include "resources/ready_index_memo.h"
#include "shader/abi_v2/ready.h"
#include "shader/v2/plan/plan.h"
#include "shim/bbport_toggles.h"

namespace Vulkan {
namespace {
/// BB_V2_READY_TSHARP_INDEX: resolve this draw's sampled images and samplers by value and put
/// the bindless indices publication already registered into the push block. Every entry starts
/// as ReadyNoIndex; a descriptor the admission did not publish (or a spec key that does not
/// match the module's) keeps it, and the shader then runs the old hash lookup.
void FillReadyIndexPush(const Pipeline& pipeline, Shader::AbiV2::ReadyPushData& push,
                        u32 epoch) {
    if (!V2Ready::IndexUsable()) {
        return; // the 168-byte push block has no index members: nothing to fill
    }
    const bool timed = V2Ready::CpuEnabled();
    const u64 setup_start = timed ? __rdtsc() : 0;
    push.image_index.fill(Shader::AbiV2::ReadyNoIndex |
                          (Shader::AbiV2::ReadyNoIndex << 16));
    push.sampler_index.fill(Shader::AbiV2::ReadyNoIndex |
                            (Shader::AbiV2::ReadyNoIndex << 16));
    // BB_SECTIONS=1: the walk's split, published once per draw (the parts are disjoint, their
    // sum plus the fixed setup is the call's own cost).
    const bool memo_on = V2Ready::IndexMemoWanted();
    const bool block_on = memo_on && V2Ready::IndexBlockWanted();
    // Read before the walk: a block is remembered under the mirror state its indices were taken
    // from, so a write that lands mid-walk leaves every later recall a miss (over-invalidation).
    const u64 generation = block_on ? V2Ready::IndexGeneration() : 0;
    std::array<u64, V2Ready::IndexPartCount> parts{};
    u64 entries = 0;
    u64 scanned = 0;
    u64 walk_ticks = 0;
    u64 memo_hits = 0;
    u64 memo_stale = 0;
    u64 block_hits = 0;
    u64 block_misses = 0;
    u64 block_unavailable = 0;
    u64 block_unkeyed = 0;
    u64 block_stale_epoch = 0;
    u64 block_stale_generation = 0;
    u64 local_pushed = 0;
    u64 local_fallback = 0;
    std::array<u64, 3> local_fb{}; ///< resolve, match, no mirror entry
    const auto note_part = [&](u32 part, u64 start) {
        if (timed) {
            parts[part] += __rdtsc() - start;
        }
    };
    const auto note_setup = [&]() {
        if (timed) {
            V2Ready::index_setup_ticks.fetch_add(__rdtsc() - setup_start,
                                                 std::memory_order_relaxed);
        }
    };
    note_setup();
    for (const auto* stage : pipeline.GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        const u32 st = u32(stage->sw_stage);
        if (stage->sw_stage != Shader::SwStage::Vertex &&
            stage->sw_stage != Shader::SwStage::Fragment) {
            continue; // Ready modules are a VS/FS pair; the pickers name only those stages
        }
        const auto descriptors = pipeline.V2Descriptors(st);
        if (descriptors.empty()) {
            continue;
        }
        const auto& summary = pipeline.GetV2StageSummary(st);
        if (summary.image_sampler_descriptors.empty()) {
            continue; // no image or sampler slot: the walk could not fill anything
        }
        const auto ud = stage->UserData();
        const u32 base = stage->sw_stage == Shader::SwStage::Vertex
                             ? Shader::AbiV2::ReadyIndexPerStage
                             : 0;
        const bool force_degamma = pipeline.ReadyForceDegamma(st);
        const u64 walk_start = timed ? __rdtsc() : 0;
        // BB_V2_READY_INDEX_BLOCK: the stage's whole block, before the plan's descriptors are
        // visited. The key is the same identity the material memo uses for the words the
        // image/sampler descriptors name, so a hit cannot disagree with the walk.
        V2Ready::IndexBlockKey block_key{};
        bool block_keyed = false;
        if (block_on) {
            // The plan's bindless flag is false for Ready modules (their translator runs with
            // bindless off), so material_eligible is the wrong gate here: what the key needs is
            // that every image/sampler word is addressable and that no storage image (whose
            // words the material spans do not cover) is walked.
            const bool eligible = summary.material_words_ok && summary.num_img_smp > 0 &&
                                  !summary.has_storage_img;
            const u64 block_start = timed ? __rdtsc() : 0;
            if (!eligible) {
                if (timed) {
                    ++block_unavailable;
                }
            } else {
                block_keyed = V2Ready::ComputeIndexBlockKey(
                    stage->pgm_hash, force_degamma, summary.material_inline_flat_mask,
                    summary.material_table_mask, summary.material_spans, ud, block_key);
                if (!block_keyed) {
                    if (timed) {
                        ++block_unkeyed;
                    }
                }
            }
            if (block_keyed) {
                V2Ready::IndexBlockAnswer block{};
                const V2Ready::IndexBlockResult block_state = V2Ready::RecallIndexBlock(
                    stage->pgm_hash, block_key, epoch, generation, block);
                note_part(V2Ready::IndexBlock, block_start);
                if (block_state == V2Ready::IndexBlockResult::Hit) {
                    std::memcpy(push.image_index.data() + base / 2u, block.image.data(),
                                sizeof(block.image));
                    std::memcpy(push.sampler_index.data() + base / 2u, block.sampler.data(),
                                sizeof(block.sampler));
                    local_pushed += block.pushed;
                    local_fallback += u32(block.entries) - block.pushed;
                    local_fb[0] += block.fb_resolve;
                    local_fb[1] += block.fb_match;
                    local_fb[2] += block.fb_lookup;
                    if (timed) {
                        ++block_hits;
                        entries += block.entries;
                        walk_ticks += __rdtsc() - walk_start;
                    }
                    continue;
                }
                if (timed) {
                    if (block_state == V2Ready::IndexBlockResult::StaleEpoch) {
                        ++block_stale_epoch;
                    } else if (block_state == V2Ready::IndexBlockResult::StaleGeneration) {
                        ++block_stale_generation;
                    } else {
                        ++block_misses;
                    }
                }
            } else {
                note_part(V2Ready::IndexBlock, block_start);
            }
        }
        u32 stage_pushed = 0;
        std::array<u32, 3> stage_fb{};
        u32 stage_entries = 0;
        u32 stage_scanned = 0;
        u32 image_ordinal = 0;
        u32 sampler_ordinal = 0;
        // The precomputed order of the plan's image/sampler slots: the walk no longer reads the
        // plan's other bindings (tables, buffers, GDS), which were the bulk of its scan.
        for (const u16 slot : summary.image_sampler_descriptors) {
            const auto& descriptor = descriptors[slot];
            if (timed) {
                ++stage_scanned;
            }
            using ShaderV2::DescriptorKind;
            const bool image = descriptor.kind == DescriptorKind::SampledImage ||
                               descriptor.kind == DescriptorKind::StorageImage;
            const bool sampler = descriptor.kind == DescriptorKind::Sampler;
            if (!image && !sampler) {
                continue;
            }
            // The picker's dense ordinal counts every plan image (storage-only ones included);
            // this loop sees the same plan order the module was generated from.
            const u32 ordinal = image ? image_ordinal++ : sampler_ordinal++;
            if (ordinal >= Shader::AbiV2::ReadyIndexPerStage) {
                continue;
            }
            std::array<u32, 8> words{};
            u32 index = Shader::AbiV2::ReadyNoIndex;
            u32 reason = 0; // 0 pushed, 1 resolve failed, 2 spec mismatch, 3 no mirror entry
            bool resolved = false;
            bool matched = false;
            ++stage_entries;
            const u64 resolve_start = timed ? __rdtsc() : 0;
            const bool resolved_words = V2BindTables::Resolve(descriptor, ud, words);
            note_part(V2Ready::IndexResolve, resolve_start);
            if (!resolved_words) {
                reason = 1;
            } else {
                // A Ready module reads every sampled image and sampler through the set-1 arrays
                // (its translator runs with bindless off, so DescriptorBinding::bindless says
                // nothing here); the hash lookup it replaces is exactly what this index avoids.
                const std::array<u32, 4> s4{words[0], words[1], words[2], words[3]};
                u32 spec_key = 0;
                // BB_V2_READY_INDEX_MEMO: this thread's answer for the same value, in front of
                // the match and the mirror's lock.
                V2Ready::IndexAnswer memo{};
                V2Ready::IndexMemoResult memo_state = V2Ready::IndexMemoResult::Miss;
                const u64 match_start = timed ? __rdtsc() : 0;
                if (memo_on) {
                    memo_state = image ? V2Ready::RecallImageIndex(words, descriptor.usage,
                                                                   force_degamma, epoch, memo)
                                       : V2Ready::RecallSamplerIndex(
                                             s4, descriptor.usage, descriptor.sampler_edits,
                                             epoch, memo);
                }
                if (memo_state == V2Ready::IndexMemoResult::Miss) {
                    if (image) {
                        u8 bindless_kind = 0;
                        bool is_null = false;
                        matched = ShaderV2::MatchReadyImageSlot(
                            std::span<const u32, 8>{words}, descriptor.usage, force_degamma,
                            spec_key, bindless_kind, is_null);
                    } else {
                        bool is_null = false;
                        matched = ShaderV2::MatchReadySamplerSlot(
                            s4, descriptor.usage, descriptor.sampler_edits, spec_key, is_null);
                    }
                } else {
                    // Hit or IndexStale: the derivation was remembered, and a stale index still
                    // means the value did match (a remembered non-match is always a hit).
                    matched = true;
                    spec_key = memo.spec_key;
                }
                note_part(V2Ready::IndexMatch, match_start);
                if (matched) {
                    const u64 lookup_start = timed ? __rdtsc() : 0;
                    if (memo_state == V2Ready::IndexMemoResult::Hit) {
                        index = memo.index;
                        resolved = index != Shader::AbiV2::ReadyNoIndex;
                    } else {
                        const u64 lookup_generation =
                            memo_on ? V2Ready::IndexGeneration() : 0;
                        if (image) {
                            resolved = V2Ready::LookupImageIndex(words, spec_key, epoch, index);
                        } else {
                            resolved =
                                V2Ready::LookupSamplerIndex(s4, spec_key, epoch, index);
                        }
                        if (memo_on) {
                            const V2Ready::IndexAnswer answer{
                                .matched = matched,
                                .spec_key = spec_key,
                                .index = resolved ? index : Shader::AbiV2::ReadyNoIndex};
                            if (image) {
                                V2Ready::RememberImageIndex(words, descriptor.usage,
                                                            force_degamma, epoch,
                                                            lookup_generation, answer);
                            } else {
                                V2Ready::RememberSamplerIndex(
                                    s4, descriptor.usage, descriptor.sampler_edits, epoch,
                                    lookup_generation, answer);
                            }
                        }
                    }
                    if (timed && memo_on) {
                        if (memo_state == V2Ready::IndexMemoResult::Hit) {
                            memo_hits += 1;
                        } else if (memo_state == V2Ready::IndexMemoResult::IndexStale) {
                            memo_stale += 1;
                        }
                    }
                    note_part(V2Ready::IndexLookup, lookup_start);
                }
                if (!resolved) {
                    reason = matched ? 3 : 2;
                }
            }
            if (!resolved) {
                index = Shader::AbiV2::ReadyNoIndex;
            }
            const u64 stats_start = timed ? __rdtsc() : 0;
            if (memo_on) {
                // One add per draw instead of two per entry: the same counters, published once.
                stage_pushed += resolved ? 1u : 0u;
                if (reason != 0) {
                    ++stage_fb[reason - 1];
                }
            } else {
                switch (reason) {
                case 0: break;
                case 1:
                    BbStats::v2_ready_index_fb_resolve.fetch_add(1u, std::memory_order_relaxed);
                    break;
                case 2:
                    BbStats::v2_ready_index_fb_match.fetch_add(1u, std::memory_order_relaxed);
                    break;
                default:
                    BbStats::v2_ready_index_fb_lookup.fetch_add(1u, std::memory_order_relaxed);
                    break;
                }
                BbStats::v2_ready_index_pushed.fetch_add(resolved ? 1u : 0u,
                                                         std::memory_order_relaxed);
                BbStats::v2_ready_index_fallback.fetch_add(resolved ? 0u : 1u,
                                                           std::memory_order_relaxed);
            }
            note_part(V2Ready::IndexStats, stats_start);
            const u32 entry = base + ordinal;
            u32& word = image ? push.image_index[entry / 2u] : push.sampler_index[entry / 2u];
            const u32 shift = (entry % 2u) * 16u;
            word = (word & ~(0xFFFFu << shift)) | ((index & 0xFFFFu) << shift);
        }
        if (memo_on) {
            local_pushed += stage_pushed;
            local_fallback += stage_entries - stage_pushed;
            local_fb[0] += stage_fb[0];
            local_fb[1] += stage_fb[1];
            local_fb[2] += stage_fb[2];
        }
        entries += stage_entries;
        if (timed) {
            scanned += stage_scanned;
            walk_ticks += __rdtsc() - walk_start;
        }
        if (block_keyed) {
            // The walk's own answer, kept under the mirror state it was resolved at.
            V2Ready::IndexBlockAnswer block{};
            std::memcpy(block.image.data(), push.image_index.data() + base / 2u,
                        sizeof(block.image));
            std::memcpy(block.sampler.data(), push.sampler_index.data() + base / 2u,
                        sizeof(block.sampler));
            block.pushed = u16(stage_pushed);
            block.fb_resolve = u16(stage_fb[0]);
            block.fb_match = u16(stage_fb[1]);
            block.fb_lookup = u16(stage_fb[2]);
            block.entries = u16(stage_entries);
            block.scanned = u16(stage_scanned);
            V2Ready::RememberIndexBlock(stage->pgm_hash, block_key, epoch, generation, block);
        }
    }
    const u64 finish_start = timed ? __rdtsc() : 0;
    if (memo_on && (local_pushed != 0 || local_fallback != 0)) {
        BbStats::v2_ready_index_pushed.fetch_add(local_pushed, std::memory_order_relaxed);
        BbStats::v2_ready_index_fallback.fetch_add(local_fallback, std::memory_order_relaxed);
        BbStats::v2_ready_index_fb_resolve.fetch_add(local_fb[0], std::memory_order_relaxed);
        BbStats::v2_ready_index_fb_match.fetch_add(local_fb[1], std::memory_order_relaxed);
        BbStats::v2_ready_index_fb_lookup.fetch_add(local_fb[2], std::memory_order_relaxed);
    }
    if (timed) {
        for (u32 i = 0; i < u32(V2Ready::IndexPartCount); ++i) {
            V2Ready::index_part_ticks[i].fetch_add(parts[i], std::memory_order_relaxed);
        }
        V2Ready::index_part_entries.fetch_add(entries, std::memory_order_relaxed);
        V2Ready::index_memo_hits.fetch_add(memo_hits, std::memory_order_relaxed);
        V2Ready::index_memo_stale.fetch_add(memo_stale, std::memory_order_relaxed);
        V2Ready::index_walk_ticks.fetch_add(walk_ticks, std::memory_order_relaxed);
        V2Ready::index_scan_entries.fetch_add(scanned, std::memory_order_relaxed);
        V2Ready::index_block_hits.fetch_add(block_hits, std::memory_order_relaxed);
        V2Ready::index_block_misses.fetch_add(block_misses, std::memory_order_relaxed);
        V2Ready::index_block_unavailable.fetch_add(block_unavailable,
                                                   std::memory_order_relaxed);
        V2Ready::index_block_unkeyed.fetch_add(block_unkeyed, std::memory_order_relaxed);
        V2Ready::index_block_stale_epoch.fetch_add(block_stale_epoch,
                                                   std::memory_order_relaxed);
        V2Ready::index_block_stale_generation.fetch_add(block_stale_generation,
                                                        std::memory_order_relaxed);
        V2Ready::index_finish_ticks.fetch_add(__rdtsc() - finish_start,
                                              std::memory_order_relaxed);
    }
}
} // namespace

void Rasterizer::PrepareReadyResources(const Pipeline& pipeline, DrawBindingContext& ctx) {
    ctx.ClearDescriptorWrites();
    ctx.pipeline_is_compute = false;
    // The camera remains a CPU reader; only its two known plan slots are resolved, rather
    // than enumerating and binding every V#. CE roots never reach this path.
    const auto* plan = pipeline.V2MotionPlan(u32(Shader::SwStage::Vertex));
    if (!universal_camera_draw || !V2MotionWanted() || !plan || !plan->Valid()) return;
    const auto& stage = pipeline.GetStage(Shader::SwStage::Vertex);
    const auto descriptors = pipeline.V2Descriptors(u32(stage.sw_stage));
    for (u32 slot : {plan->camera_slot, plan->projection_slot}) {
        if (slot >= descriptors.size()) continue;
        const auto& descriptor = descriptors[slot];
        if (descriptor.kind == ShaderV2::DescriptorKind::Constants) {
            const auto ud = stage.UserData();
            const u32 root = descriptor.source[0];
            if (root + 1 >= ud.size()) continue;
            const VAddr address = u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32);
            NoteV2Motion(pipeline, stage, descriptor, address,
                         descriptor.immediate[0] + descriptor.dwords * 4u, 0, true);
        } else if (descriptor.kind == ShaderV2::DescriptorKind::StorageBuffer) {
            std::array<u32, 8> words{};
            if (!V2BindTables::Resolve(descriptor, stage.UserData(), words)) continue;
            Gcn::Buffer sharp;
            std::memcpy(&sharp, words.data(), sizeof(sharp));
            NoteV2Motion(pipeline, stage, descriptor, sharp.base_address, sharp.GetSize(),
                         sharp.GetStride(), false);
        }
    }
}

void Rasterizer::RecordReadyBindings(const Pipeline& pipeline, DrawBindingContext& ctx) {
    Shader::AbiV2::ReadyPushData push;
    for (const auto* stage : pipeline.GetStages()) {
        if (!stage) continue;
        auto& ud = stage->sw_stage == Shader::SwStage::Vertex ? push.vs_ud : push.ps_ud;
        const auto source = stage->UserData();
        std::copy_n(source.begin(), std::min(ud.size(), source.size()), ud.begin());
    }
    push.xoffset = ctx.push_data.xoffset;
    push.yoffset = ctx.push_data.yoffset;
    push.xscale = ctx.push_data.xscale;
    push.yscale = ctx.push_data.yscale;
    push.motion_param = ctx.push_data.motion_param;
    push.scene_size = ctx.push_data.scene_size;
    const auto zero = V2Ready::ZeroBda();
    push.zero_bda_lo = u32(zero);
    push.zero_bda_hi = u32(zero >> 32);
    push.table_epoch = V2Ready::PublishedEpoch();
    push.table_masks = V2Ready::PublishedTableMasks();
    // The same epoch the push carries: a mirror entry resolved under another one is not used.
    // BB_SECTIONS=1 publishes the block's own cost (the flag is off in ordinary runs).
    if (V2Ready::CpuEnabled() && V2Ready::IndexUsable()) {
        const u64 start = V2Ready::CpuNow();
        FillReadyIndexPush(pipeline, push, push.table_epoch);
        V2Ready::index_push_ticks.fetch_add(V2Ready::CpuNow() - start,
                                            std::memory_order_relaxed);
        V2Ready::index_push_samples.fetch_add(1u, std::memory_order_relaxed);
    } else {
        FillReadyIndexPush(pipeline, push, push.table_epoch);
    }
    if (V2Ready::TraceImageWanted() || V2Ready::TraceSamplerWanted()) {
        // BB_V2_READY_TRACE_*: resolve the same T#/S# the module will look up, from the pushed
        // user data, so a miss can be tied to the recording draw and its program.
        for (const auto* stage : pipeline.GetStages()) {
            if (stage == nullptr) {
                continue;
            }
            const auto ud = stage->UserData();
            u32 index = 0;
            for (const auto& desc : pipeline.V2Descriptors(u32(stage->sw_stage))) {
                std::array<u32, 8> words{};
                if (!V2BindTables::Resolve(desc, ud, words)) {
                    ++index;
                    continue;
                }
                if (desc.kind == ShaderV2::DescriptorKind::SampledImage) {
                    u32 spec_key = 0;
                    u8 bindless_kind = 0;
                    bool is_null = false;
                    if (ShaderV2::MatchReadyImageSlot(std::span<const u32, 8>{words}, desc.usage,
                                                      false, spec_key, bindless_kind, is_null)) {
                        V2Ready::TraceImageKey("record", stage->pgm_hash, u32(stage->sw_stage),
                                               index, words, spec_key, is_null ? -2 : 0);
                    }
                } else if (desc.kind == ShaderV2::DescriptorKind::Sampler) {
                    const std::array<u32, 4> s4{words[0], words[1], words[2], words[3]};
                    u32 spec_key = 0;
                    bool is_null = false;
                    if (ShaderV2::MatchReadySamplerSlot(s4, desc.usage, desc.sampler_edits,
                                                        spec_key, is_null)) {
                        V2Ready::TraceSamplerKey("record", stage->pgm_hash,
                                                 u32(stage->sw_stage), index, s4, spec_key,
                                                 is_null ? -2 : 0);
                    }
                }
                ++index;
            }
        }
    }
    V2Ready::MarkBoundThisPass();
    V2Ready::RecordPushes(scheduler, push);
    V2ReadyReads::NoteDraw(pipeline, push.vs_ud, push.ps_ud, scheduler.CurrentTick());
    BbStats::v2_ready_draws.fetch_add(1, std::memory_order_relaxed);
    V2Ready::NoteReadyDraw(true);
}

void Rasterizer::UpdateReadyMipBias() {
    V2Ready::SetSceneMipBiasActive(!BbToggle::Disabled(BbToggle::SceneMipBias) && upscaler &&
                                   upscaler->SceneMipBias() != 0.0f);
}

u32 Rasterizer::PublishReadyResources() {
    if (!V2Ready::Available()) {
        return 0;
    }
    thread_local std::vector<V2Ready::PendingImageSlot> pending_images;
    thread_local std::vector<V2Ready::PendingSamplerSlot> pending_samplers;
    thread_local std::vector<V2Ready::PendingImageSlot> modified_images;
    pending_images.clear();
    pending_samplers.clear();
    modified_images.clear();

    V2Ready::TakePendingAdmissions(pending_images, pending_samplers);
    V2Ready::CollectModifiedRegisteredImages(modified_images);
    if (pending_images.empty() && pending_samplers.empty() && modified_images.empty()) {
        return 0;
    }

    const auto associate = [&](VideoCore::ImageId id) {
        if (const auto depth_id = texture_cache.GetAssociatedDepth(texture_cache.GetImage(id))) {
            return depth_id;
        }
        return id;
    };
    const bool prompts_active = prompts && prompts->Active();
    const bool force_aniso = ForceAnisoWanted();
    const auto border_base = Regs().ta_bc_base;
    u64 max_reg_seq = 0;

    const auto publish_image = [&](const V2Ready::PendingImageSlot& slot) {
        if (Shader::AbiV2::ReadyIsNullTSharp(slot.tsharp[0], slot.tsharp[1], slot.tsharp[3])) {
            V2Ready::RegisterImage(slot.tsharp, slot.spec_key, 0, {}, false, true);
            return;
        }
        Gcn::Image sharp{};
        std::memcpy(&sharp, slot.tsharp.data(), sizeof(sharp));
        const auto kind = Shader::AbiV2::BindlessImageKind(slot.spec_key & 0x1Fu);
        const bool is_depth = kind == Shader::AbiV2::BindlessImageKind::Depth2D ||
                              kind == Shader::AbiV2::BindlessImageKind::Depth2DArray;
        const bool is_array = ((slot.spec_key >> 7) & 1u) != 0;

        Shader::ImageResource descriptor{};
        descriptor.is_depth = is_depth;
        descriptor.is_written = false;
        descriptor.is_array = is_array;
        descriptor.needs_native = true;

        const bool deterministic_null_sharp =
            sharp.Address() == 0 || sharp.GetDataFmt() == Gcn::DataFormat::FormatInvalid ||
            !IsKnownFormat(sharp.GetDataFmt(), sharp.GetNumberFmt()) ||
            (descriptor.is_depth &&
             !GcnToVk::IsFormatDepthCompatible(
                 GcnToVk::SurfaceFormat(sharp.GetDataFmt(), sharp.GetNumberFmt())));
        if (deterministic_null_sharp || !memory->IsValidGpuMapping(sharp.Address(), 0)) {
            V2Ready::RegisterImage(slot.tsharp, slot.spec_key, 0, {}, false, true);
            return;
        }

        auto& desc_entry = CachedImageDescEntry(sharp, descriptor);
        const auto raw_image_id = texture_cache.FindImage(desc_entry.desc);
        const auto image_id = associate(raw_image_id);
        auto& image = texture_cache.GetImage(image_id);
        if (image.MaybePromptIcon() && prompts_active) {
            image.Content().prompt_icon = u8(
                BbPrompts::IconOf(reinterpret_cast<const void*>(image.info.guest_address), 1024));
        }

        VideoCore::TextureCache::ViewMemo view_memo{};
        auto& view = texture_cache.FindTexture(image_id, desc_entry.desc, &view_memo, true);
        const bool written_target = image.BindingState().is_target != 0;
        const bool depth_or_stencil_write =
            written_target && image.info.props.is_depth &&
            (Regs().depth_control.depth_write_enable ||
             (image.info.props.has_stencil && Regs().depth_control.stencil_enable));
        bool requeue_written_target = false;
        const vk::ImageView resolved_vk_view = *view.image_view;
        const VideoCore::ImageViewInfo* resolved_view_info = &view.info;
        const auto choice = V2BindImage::ResolveImageSlot<vk::ImageView, vk::ImageLayout>(
            false, prompts_active, image.Content().prompt_atlas, image.Content().prompt_icon,
            vk::ImageLayout::eShaderReadOnlyOptimal,
            [&] {
                const vk::ImageView atlas = prompts->AtlasView(runtime, image, *resolved_view_info);
                if (atlas) {
                    image.Content().usage.texture = 1u;
                }
                return atlas;
            },
            [&] {
                const vk::ImageView icon = prompts->View(image.Content().prompt_icon, *resolved_view_info);
                if (icon) {
                    image.Content().usage.texture = 1u;
                }
                return icon;
            },
            [&]() -> std::pair<vk::ImageView, vk::ImageLayout> {
                image.Content().usage.texture = 1u;
                if (written_target) {
                    if (!image.info.props.is_depth) {
                        requeue_written_target = true;
                        return {resolved_vk_view, vk::ImageLayout::eShaderReadOnlyOptimal};
                    }
                    if (depth_or_stencil_write) {
                        requeue_written_target = true;
                        return {resolved_vk_view, vk::ImageLayout::eDepthStencilReadOnlyOptimal};
                    }
                    const auto cur_layout = image.GetStateLayout();
                    if (cur_layout != vk::ImageLayout::eDepthStencilReadOnlyOptimal) {
                        requeue_written_target = true;
                    }
                    return {resolved_vk_view, cur_layout};
                }
                TransitSampled(image, desc_entry.desc, image.BindingState(), false);
                return {resolved_vk_view, image.GetStateLayout()};
            },
            [&](vk::ImageView& v, vk::ImageLayout& l) {
                return inf_taa_fsr && inf_taa_fsr->Enabled() &&
                       inf_taa_fsr->RedirectSampled(image_id, *resolved_view_info, v, l);
            },
            [&](vk::ImageView& v, vk::ImageLayout& l) {
                return upscaler && upscaler->Enabled() &&
                       upscaler->RedirectSampled(image_id, *resolved_view_info, v, l);
            });

        const bool external_view = choice.overridden;
        const VideoCore::ImageViewId bound_view_id = view_memo.view_id;
        if (!choice.view || (!external_view && !bound_view_id)) {
            V2Ready::RegisterImage(slot.tsharp, slot.spec_key, 0, image_id, written_target, true);
            if (requeue_written_target) {
                V2Ready::NoteWrittenTarget(image_id);
            }
            return;
        }
        bool created = false;
        const u32 bindless_index =
            external_view
                ? Bindless::AcquireExternalImage(kind, choice.view, choice.layout, &created)
                : Bindless::AcquireImage(kind, u64(bound_view_id.index) + 1, choice.view,
                                         choice.layout, &created);
        if (bindless_index == Bindless::InvalidIndex) {
            V2Ready::RegisterImage(slot.tsharp, slot.spec_key, 0, image_id, written_target, true);
            if (requeue_written_target) {
                V2Ready::NoteWrittenTarget(image_id);
            }
            return;
        }
        V2Ready::RegisterImage(slot.tsharp, slot.spec_key, bindless_index, image_id, written_target,
                               false);
        if (requeue_written_target) {
            V2Ready::NoteWrittenTarget(image_id);
        }
    };

    const auto publish_sampler = [&](const V2Ready::PendingSamplerSlot& slot) {
        Gcn::Sampler sharp{};
        std::memcpy(&sharp, slot.ssharp.data(), sizeof(sharp));
        const bool gather_lz = ((slot.spec_key >> 2) & 1u) != 0;
        const bool compare = ((slot.spec_key >> 3) & 1u) != 0;
        const u32 sampler_edits = (slot.spec_key >> 4) & 0xFu;
        const bool apply_scene_mip_bias = ((slot.spec_key >> 8) & 1u) != 0;
        const float extra_lod_bias =
            apply_scene_mip_bias && upscaler ? upscaler->SceneMipBias() : 0.0f;

        const auto choice = V2BindImage::PrepareSampler(
            gather_lz ? u32(GcnV2::Plan::UsageGatherLevelZero) : 0u, sampler_edits, sharp, compare,
            extra_lod_bias, apply_scene_mip_bias);
        sharp = choice.sharp;
        if (force_aniso) {
            ForceAnisotropy(sharp, compare, false);
        }
        const vk::Sampler sampler =
            texture_cache.GetSampler(sharp, border_base, compare, choice.extra_lod_bias);
        if (!sampler) {
            V2Ready::RegisterSampler(slot.ssharp, slot.spec_key, 0, true);
            return;
        }
        const u32 bindless_index =
            Bindless::AcquireSampler(u64(static_cast<VkSampler>(sampler)), sampler);
        if (bindless_index == Bindless::InvalidIndex) {
            V2Ready::RegisterSampler(slot.ssharp, slot.spec_key, 0, true);
            return;
        }
        V2Ready::RegisterSampler(slot.ssharp, slot.spec_key, bindless_index, false);
    };

    for (const auto& slot : pending_images) {
        max_reg_seq = std::max(max_reg_seq, slot.reg_seq);
        publish_image(slot);
    }
    for (const auto& slot : pending_samplers) {
        max_reg_seq = std::max(max_reg_seq, slot.reg_seq);
        publish_sampler(slot);
    }
    for (const auto& slot : modified_images) {
        publish_image(slot);
    }
    if (max_reg_seq != 0 && !V2Ready::ContextUnavailable()) {
        V2Ready::StagePublishedSeq(max_reg_seq);
    }
    return u32(pending_images.size() + pending_samplers.size() + modified_images.size());
}

void Rasterizer::PublishReadySubmissionInOrder() {
    if (!V2Ready::HasPendingAdmissions()) {
        return;
    }
    RunInOrder(
        [](Rasterizer& self, const u8*) {
            if (self.scheduler.IsRendering()) {
                self.scheduler.EndRendering();
            }
            self.PublishReadyResources();
            if (V2Ready::Available() && self.runtime.HasPendingWrites()) {
                self.runtime.FlushBarriers();
            }
        },
        nullptr, 0, BbToggle::PipelinedTasks, false);
}
}
