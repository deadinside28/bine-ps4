// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: host shaders that run in place of a captured program, by its GCN program hash
// (games/<game>.cpp declares them; each has its own BB_* switch, off by default). A replacement
// must use the captured program's bindings in order and the same PushData block; the compute
// pipeline keeps the layout the translator made for the captured program, so the replacement is
// only a different shader module.
#pragma once

#include <cstdint>

#include "vulkan/vk_common.h"

namespace Game {
struct ReplacementShader;
}

namespace Vulkan {

class Instance;

namespace ShaderReplace {

/// The replacement registered for a captured program, when its variable is on; else nullptr.
const Game::ReplacementShader* Find(std::uint64_t pgm_hash);

/// Whether the verify variant of that replacement is asked for (its counters in a buffer whose
/// device address travels in the push data).
bool VerifyVariant(const Game::ReplacementShader& entry);

/// A module for the replacement; null when the device cannot take it.
vk::UniqueShaderModule CreateModule(vk::Device device, const Game::ReplacementShader& entry,
                                    bool verify);

/// The buffer the verify variant counts into (host visible): its device address, 0 on failure.
/// Allocated once; reset to zero when created.
vk::DeviceAddress GuardAddress(const Instance& instance);

/// Marks the program whose pipeline got the verify module (the dispatch sets its push data).
void NoteVerifyPipeline(std::uint64_t pgm_hash);

/// Whether that program's dispatches run the verify variant.
bool VerifyFor(std::uint64_t pgm_hash);

/// Marks the program whose pipeline got the replacement module (plain or verify): its guest
/// buffers are bound flat, as the replacement reads them, not through the page table.
void NoteReplaced(std::uint64_t pgm_hash);

/// Whether that program's dispatches run the replacement.
bool Replaced(std::uint64_t pgm_hash);

/// Prints the counters changed since the last call (called at that program's dispatches).
void ReportGuards();

/// At most once a second, when that program's verify variant is the one running.
void ReportIfDue(std::uint64_t pgm_hash);

} // namespace ShaderReplace
} // namespace Vulkan
