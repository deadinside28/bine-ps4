// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Plan 2: observe cache decisions before changing commands or publishing deferred uploads.
#pragma once

#include "render/pass_journal_state.h"

namespace Vulkan::PassJournal {
bool Enabled();
void Open(std::uint64_t order);
void Stitch(std::uint64_t order);
void Clear(); // only after every opened pass was stitched (PassRunner::WaitIdle)

extern thread_local std::uint64_t current;
inline void Enter(std::uint64_t order) { current = order; }
inline void Leave() { current = 0; }
void Record(std::uint64_t order, Kind kind, std::uint64_t address, std::uint64_t size,
            std::uintptr_t backing);

// No environment lookup, allocation or journal lock on the ordinary render path.
inline void Note(Kind kind, std::uint64_t address, std::uint64_t size,
                 std::uintptr_t backing = 0) {
    if (current != 0 && size != 0) [[unlikely]] {
        Record(current, kind, address, size, backing);
    }
}
} // namespace Vulkan::PassJournal
