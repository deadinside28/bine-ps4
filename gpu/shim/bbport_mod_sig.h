// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: byte signatures for the mods' Lua SDK (docs/MODDING.md). A signature is hex bytes
// separated by spaces, `??` for a wildcard byte, and an optional `+0x...` offset added to the
// match. The image is the loaded game executable; scanning happens once at start-up.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace BbModSig {

struct Pattern {
    std::vector<std::uint8_t> bytes; // expected byte where mask is 1
    std::vector<std::uint8_t> mask;  // 1: compare, 0: any byte
    std::size_t offset = 0;          // added to the match before the result is returned
};

/// Parses `text` ("C5 F8 57 C0 83 FE ?? 77 ?? +0x0"). False and a reason on a malformed pattern.
bool Parse(std::string_view text, Pattern& out, std::string& error);

/// Finds exactly one match in [image, image + size), then adds Pattern::offset. False with a
/// reason when the pattern is absent, matches more than once, or the offset leaves the image.
bool Find(const std::uint8_t* image, std::size_t size, const Pattern& pattern, std::size_t& offset,
          std::string& error);

/// Parse and Find in one step; `error` names the signature when parsing fails.
bool Find(std::string_view text, const std::uint8_t* image, std::size_t size, std::size_t& offset,
          std::string& error);

} // namespace BbModSig
