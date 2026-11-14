// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: GPU-side "ready" draw state manager (BB_V2_READY). Owns the Set 2
// descriptor set/layout, shared 160-byte push pipeline layout, open-addressed 8-way T#/S# GPU
// hash tables, host miss/miss-epoch handling, and pass-boundary coherence.
#pragma once

#include <array>
#include <span>
#include <string>
#include <string_view>

#include "common/types.h"
#include "textures/types.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class BufferCache;
}
namespace Shader::AbiV2 { struct ReadyPushData; }

namespace Vulkan {

class Instance;
class Rasterizer;
class Runtime;
class Scheduler;
class Pipeline;

namespace V2Ready {

void Initialize(const Instance& instance, Scheduler& scheduler, Runtime& runtime,
                VideoCore::BufferCache& buffer_cache);

[[nodiscard]] bool Available() noexcept;
[[nodiscard]] bool PipelineAllowed(const Pipeline& pipeline);
[[nodiscard]] vk::DescriptorSetLayout Layout() noexcept;
[[nodiscard]] vk::DescriptorSetLayout EmptySet0Layout() noexcept;
[[nodiscard]] vk::PipelineLayout PipelineLayout() noexcept;
[[nodiscard]] vk::DescriptorSet Set() noexcept;
[[nodiscard]] vk::DeviceAddress ZeroBda() noexcept;
[[nodiscard]] u32 CurrentEpoch() noexcept;
[[nodiscard]] u64 WarmupEpoch() noexcept;

void RegisterImage(const std::array<u32, 8>& tsharp, u32 spec_key, u32 bindless_index,
                   VideoCore::ImageId image_id = {}, bool written_target = false);
void RegisterSampler(const std::array<u32, 4>& ssharp, u32 spec_key, u32 bindless_index);

/// Uploads dirty GPU table buckets and updates control metadata. Must be called outside an
/// active Vulkan render pass; `inside_pass = true` defers the copy to the next pass boundary.
void FlushDirtyTables(bool inside_pass = false);

/// Marks that at least one Ready pipeline draw was recorded in the current pass.
void MarkBoundThisPass() noexcept;

/// Tracks CE DumpConstRam writes to guest virtual ranges (for Ready draw fallback).
[[nodiscard]] bool NoteCeDump(VAddr dst_va, u64 size) noexcept;
[[nodiscard]] bool StageTouchesCe(u16 root_ptr_mask, std::span<const u32> ud,
                                   std::span<const u32> root_read_bytes = {}) noexcept;

void NoteImageDeleted(VideoCore::ImageId image_id);
void MarkProgramUnready(u64 program_hash);
[[nodiscard]] bool IsProgramUnready(u64 program_hash);

/// Records a render-target or depth-target image written by the current draw/pass.
void NoteWrittenTarget(VideoCore::ImageId image_id) noexcept;

/// Records CPU/GPU modifications to an image in TextureCache.
void NoteImageModified(VideoCore::ImageId image_id) noexcept;

/// Coarse pass-boundary coherence before Scheduler::BeginRendering. Returns true if a coarse
/// memory barrier was emitted or tables were updated.
bool PreparePass(Rasterizer& rasterizer);

/// Telemetry counters for BB_V2_READY_LOG / shutdown reports.
void NoteReadySelection(bool ready, std::string_view reason = {}) noexcept;
void NoteReadyDraw(bool ready) noexcept;
void NoteMissHandled() noexcept;
void PrintSummary();
void RecordPushes(Scheduler& scheduler, const Shader::AbiV2::ReadyPushData& push);

} // namespace V2Ready

} // namespace Vulkan
