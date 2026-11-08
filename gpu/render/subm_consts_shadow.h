// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_SUBM_CONSTS — small read-only constants bound in place for the length of a guest
// submission (until its EOP) instead of copied per draw, and its self-check (=shadow).
//
// The game's contract (sceGnmSubmitCommandBuffers): the constant buffers of a submission do not
// change until its EOP label, except for the GPU's own streaming writes (not small read-only
// bindings). =shadow keeps the copy path (the frame does not change) and compares a sample of
// the copied bytes, kept in ordinary memory, against the guest's memory when stage B binds the
// buffer and again when the GPU has run that submission (Rasterizer::SignalAfterGpu: before the
// guest sees its EOP label). A difference is an upper bound ("changed between decode and EOP"),
// not proof of a wrong frame.
#pragma once

#include <functional>

#include "common/types.h"

namespace Core {
class MemoryManager;
}

namespace Vulkan::SubmConsts {

enum class Mode : u8 { Off, Shadow, On };

/// BB_SUBM_CONSTS=0|shadow|1, read once.
[[nodiscard]] Mode GetMode();

/// Stage A (=shadow): every Nth small binding is read from the guest into a heap sample (at most
/// 4096 live; never VRAM or the ring). Returns the sample's id (0: not sampled) and where its
/// bytes are, for the ring copy to take them (so the sample is what was copied).
[[nodiscard]] u64 Capture(Core::MemoryManager& memory, VAddr address, u32 size,
                          const u8** bytes);
/// Stage A: the copy of a sampled binding failed; its sample is not bound.
void Discard(u64 id);

/// Stage B (=shadow): the sampled binding is bound now. Compares the guest's bytes with the
/// sample and hands the sample to a check at the EOP of the tick (`signal_after_gpu` queues a
/// callback for the current tick, in order before the guest's labels).
void OnBind(Core::MemoryManager& memory, u64 id, u64 tick,
            const std::function<void(std::function<void()>)>& signal_after_gpu);

/// A constant RAM dump / CPU WRITE_DATA that waited for the GPU (invariant S3).
void NoteConstRamWait();

} // namespace Vulkan::SubmConsts
