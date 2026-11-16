// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: hooks on the entry points of the eboot's libGnm (sce::Gnm command buffer methods, linked
// statically into the game: it writes its own PM4). They are the game's graphics API, the level a
// translation layer like DXVK sits at. BB_GNM_CENSUS=1 counts the calls per function and prints
// the busiest every 5 s; later steps replace the functions themselves.
#pragma once

#include <cstdint>
#include <source_location>

namespace BbGnmHooks {
/// Patches the image (the loader calls it once, before any game code runs, while the image is
/// still writable). Picks the libGnm build table whose prologues match the image and checks
/// every entry byte for byte.
void PatchImage(unsigned char* image, std::uint64_t size, std::uint32_t sdk);

/// BB_GNM_OBSERVE=1: checks a submitted command buffer against the packets the hooked API calls
/// wrote (the submitting thread; statistics in the census report).
void CheckSubmission(const std::uint32_t* commands, std::uint64_t dwords);
/// BB_GNM_WRITES_TRACE: recent driver/native builders overlapping a bad submitted buffer.
/// BB_GNM_NATIVE_ONLY=1 installs native observers without the checksum/coverage analysis;
/// combine it with BB_GNM_WRITES_TRACE=1 to retain per-thread native write histories.
void ReportDriverWrites(std::uintptr_t begin, std::uint64_t bytes);

/// BB_GNM_OBSERVE: the offset of the API function whose call wrote the packet at `address`
/// (as seen by CheckSubmission). 0 when no hooked call marked it, 0xFFFFFFFF when it was changed
/// after that call (an inline fill); useful to attribute shadow-state mismatches.
std::uint32_t WriterOffset(std::uintptr_t address);

/// The hook table's description of the libGnm function at `offset` (its PM4 effects), or "".
const char* FunctionDesc(std::uint64_t offset);

/// BB_GNM_OBSERVE: packets our GnmDriver writes into space the game reserved ([commands,
/// commands + dwords)), marked when the guard goes out of scope.
struct DriverWrite {
    std::uint32_t* commands;
    std::uint64_t dwords;
    const char* writer;
    DriverWrite(std::uint32_t* commands_, std::uint64_t dwords_,
                std::source_location where = std::source_location::current())
        : commands(commands_), dwords(dwords_), writer(where.function_name()) {}
    ~DriverWrite();
};
} // namespace BbGnmHooks
