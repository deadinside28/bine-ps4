// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the game threads' own compute-prep ring. Every slot is one
// ReadyGpuPrepInput (host-cached) and its ReadyGpuDrawRow (device-local) at the same index, so a
// draw's row id is its input slot. Slots are handed out in contiguous chunks by an atomic bump
// allocator; a chunk never wraps, and a slot is only reused after the GPU tick that read it is
// free (retired_tail). Nothing here takes a lock.
#pragma once

#include <atomic>
#include <memory>
#include <span>

#include "common/types.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class Buffer;
}
namespace Vulkan {

class Instance;
class Scheduler;

namespace GameVkDirect {

inline constexpr u32 kPrepCapacity = 65536;
inline constexpr u64 kRecordingTick = ~0ull;

struct SlotChunk {
    u32 first_slot = 0;
    u32 count = 0;
};

/// Creates the input/row buffers. False (the feature stays off) on allocation failure.
[[nodiscard]] bool PrepArenaInitialize(const Instance& instance);
void PrepArenaShutdown() noexcept;
[[nodiscard]] bool PrepArenaAvailable() noexcept;

/// Multi-producer bump allocation of `count` consecutive slots. False when the ring has no room
/// for the whole chunk (the caller closes its span and keeps recording later).
[[nodiscard]] bool ReserveChunk(u32 count, u32& out_first_slot) noexcept;
[[nodiscard]] Shader::AbiV2::ReadyGpuPrepInput* InputPtr(u32 slot) noexcept;
void FlushInputs(u32 first_slot, u32 count) noexcept;
[[nodiscard]] u64 RowsBaseBda() noexcept;

/// A reservation the caller abandoned before it could be submitted: later allocations may reuse
/// it once the retirement frontier reaches it.
void DiscardChunk(u32 first_slot, u32 count) noexcept;

/// GPU thread: the span that names this chunk is in the submission of `tick`; retire it after
/// that tick completed.
void TrackSubmittedRange(u32 first_slot, u32 count, u64 tick) noexcept;
/// GPU thread: advances retired_tail over slots whose tick is 0 (never submitted) or <=
/// `completed_tick`.
void RetireUpTo(u64 completed_tick) noexcept;
/// GPU thread: retires everything the scheduler's timeline already finished.
void RetireCompleted(Scheduler& scheduler) noexcept;

/// GPU thread, before the graphics pass opens: uploads each chunk's input records into the
/// device rows with the shared compute pipeline, in `chunks` order, then emits one compute ->
/// vertex|fragment shader-write/read barrier.
void DispatchChunks(vk::CommandBuffer cmd, vk::DescriptorSet ready_set,
                    std::span<const SlotChunk> chunks) noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
