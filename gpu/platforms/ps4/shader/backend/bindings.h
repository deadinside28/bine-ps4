// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader backend: the next free binding slots while the stages of a pipeline are laid
// out one after the other.
#pragma once

#include "platform/ps4_core_api.h"
#include "shader/resource.h"

namespace Shader::Backend {

struct Bindings {
    u32 unified = 0;   ///< descriptor binding index (all kinds)
    u32 buffer = 0;    ///< buffer index (push data offsets)
    u32 user_data = 0; ///< user data register slot in the push data

    auto operator<=>(const Bindings&) const = default;
};

/// A push data counter with this bit hands out slots from its value downwards.
inline constexpr u32 CountDown = 0x80000000u;

/// The `i`-th slot after `counter` (in its direction).
[[nodiscard]] inline u32 SlotAt(u32 counter, u32 offset) {
    if ((counter & CountDown) != 0) {
        return (counter & ~CountDown) - offset;
    }
    return counter + offset;
}
/// Hands out the next slot of `counter`.
inline u32 TakeSlot(u32& counter) {
    const u32 slot = SlotAt(counter, 0);
    if ((counter & CountDown) != 0) {
        counter = CountDown | (slot - 1);
    } else {
        counter = counter + 1;
    }
    return slot;
}
/// Skips `n` slots of `counter`.
inline void SkipSlots(u32& counter, u32 count) {
    if ((counter & CountDown) != 0) {
        counter = CountDown | ((counter & ~CountDown) - count);
    } else {
        counter = counter + count;
    }
}

/// bbport: a vertex stage starts at the same places whatever the stages before it bound (the
/// pixel shader, tessellation): descriptors from VertexUnifiedBase, buffer offset and user data
/// slots from the top of the push data down. One translation then serves every pixel shader it
/// is paired with (shadPS4 laid stages out one after the other: 20-55 % of the permutations of
/// three games differed in that alone). The pixel shader and the others still count up from 0:
/// they meet the vertex stage's slots only where the push data was full before too.
inline constexpr u32 VertexUnifiedBase = 192;
[[nodiscard]] inline Bindings VertexStart() {
    Bindings start{};
    start.unified = VertexUnifiedBase;
    start.buffer = CountDown | (NUM_BUFFERS - 1);
    start.user_data = CountDown | (NUM_USER_DATA_REGS - 1);
    return start;
}

/// Where a stage's bindings start: the vertex stage at VertexStart(), the others after `next`.
[[nodiscard]] inline Bindings StageStart(bool vertex, const Bindings& next) {
    if (vertex) {
        return VertexStart();
    }
    return next;
}

} // namespace Shader::Backend
