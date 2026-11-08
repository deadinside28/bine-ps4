// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: libGnm signature matcher. The table (bbport_gnm_signatures.inc, generated from the
// CUSA03173 1.09 eboot, plus hand-checked variants) is searched in the executable ranges of the
// image being loaded, so the port recognises the statically linked libGnm of any game, not only
// the offsets of one build. The matching rules are the generator's and gnm_coverage.py's:
// 16-byte aligned offsets, a key window lookup first, the masked bytes for confirmation, and an
// anchor (a nearby function with a unique signature and the reference distance) for functions
// whose own bytes occur more than once.
#pragma once

#include <cstddef>
#include <cstdint>

namespace BbGnmSignatures {

struct Range {
    std::uint64_t address;
    std::uint64_t size;
};

struct Match {
    std::uint64_t address;      // where the function is in this image
    std::uint64_t bb_offset;    // the offset the row was recorded at: the reference 1.09 image for
                                // the base table, the variant's own image for a variant row
    const char* name;           // libGnm name from tools/re/gnm_names.txt, may be empty
    std::uint32_t sdk;          // the SDK build the entry was recorded from
    const std::uint8_t* hook;   // a movable prologue (whole instructions, >= 5 bytes)
    std::uint8_t hook_length;
    bool by_context;            // placed by its anchor, not by its own unique bytes
};

struct Stats {
    std::size_t entries;
    std::size_t matched;
    std::size_t unique;
    std::size_t context;
};

/// Fills `matches` with every table entry found in `ranges` (at most `match_capacity`). The
/// caller treats the addresses in `ranges` as offsets into `image`.
Stats Identify(const std::uint8_t* image, std::size_t image_size, const Range* ranges,
               std::size_t range_count, Match* matches, std::size_t match_capacity);

} // namespace BbGnmSignatures
