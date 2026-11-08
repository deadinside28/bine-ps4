// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_mod_sig.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <system_error>

namespace BbModSig {
namespace {
bool IsSpace(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}
int Hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
std::string_view Trim(std::string_view text) {
    while (!text.empty() && IsSpace(text.front())) text.remove_prefix(1);
    while (!text.empty() && IsSpace(text.back())) text.remove_suffix(1);
    return text;
}
/// The optional `+offset` suffix: the last '+', followed only by hex digits (0x allowed).
bool SplitOffset(std::string_view text, std::string_view& signature, std::size_t& offset,
                 std::string& error) {
    signature = text;
    offset = 0;
    const std::size_t plus = text.rfind('+');
    if (plus == std::string_view::npos) return true;
    std::string_view tail = text.substr(plus + 1);
    if (tail.empty() || (plus > 0 && !IsSpace(text[plus - 1]))) return true; // part of a token
    std::size_t value = 0;
    const char* begin = tail.data();
    if (tail.size() > 2 && tail[0] == '0' && (tail[1] == 'x' || tail[1] == 'X')) {
        begin += 2;
        tail.remove_prefix(2);
    }
    if (tail.empty()) {
        error = "empty offset after '+'";
        return false;
    }
    const auto result = std::from_chars(begin, begin + tail.size(), value, 16);
    if (result.ec != std::errc() || result.ptr != begin + tail.size()) {
        error = "bad offset after '+': expected hex digits";
        return false;
    }
    if (value > 0xffffffffu) {
        error = "offset is too large";
        return false;
    }
    offset = value;
    signature = Trim(text.substr(0, plus));
    return true;
}
} // namespace

bool Parse(std::string_view text, Pattern& out, std::string& error) {
    out = Pattern{};
    error.clear();
    std::string_view signature;
    if (!SplitOffset(Trim(text), signature, out.offset, error)) return false;
    if (signature.empty()) {
        error = "empty signature";
        return false;
    }
    std::size_t pos = 0;
    while (pos < signature.size()) {
        while (pos < signature.size() && IsSpace(signature[pos])) ++pos;
        if (pos == signature.size()) break;
        std::size_t end = pos;
        while (end < signature.size() && !IsSpace(signature[end])) ++end;
        const std::string_view token = signature.substr(pos, end - pos);
        pos = end;
        if (token == "?" || token == "??") {
            out.bytes.push_back(0);
            out.mask.push_back(0);
            continue;
        }
        if (token.size() % 2 != 0) {
            error = "a byte must be two hex digits or ?? (" + std::string(token) + ")";
            return false;
        }
        for (std::size_t i = 0; i < token.size(); i += 2) {
            const int hi = Hex(token[i]), lo = Hex(token[i + 1]);
            if (hi < 0 || lo < 0) {
                error = "not a hex byte: " + std::string(token.substr(i, 2));
                return false;
            }
            out.bytes.push_back(std::uint8_t(hi << 4 | lo));
            out.mask.push_back(1);
        }
    }
    if (out.bytes.empty()) {
        error = "empty signature";
        return false;
    }
    if (std::none_of(out.mask.begin(), out.mask.end(), [](std::uint8_t m) { return m != 0; })) {
        error = "the signature has no fixed byte";
        return false;
    }
    return true;
}

bool Find(const std::uint8_t* image, std::size_t size, const Pattern& pattern, std::size_t& offset,
          std::string& error) {
    offset = 0;
    error.clear();
    if (!image || pattern.bytes.empty() || pattern.bytes.size() != pattern.mask.size()) {
        error = "empty signature or image";
        return false;
    }
    if (pattern.bytes.size() > size) {
        error = "signature does not fit the image";
        return false;
    }
    const std::size_t length = pattern.bytes.size();
    std::size_t anchor = 0;
    while (anchor < length && pattern.mask[anchor] == 0) ++anchor;
    const std::uint8_t first = pattern.bytes[anchor];
    const std::uint8_t* const begin = image + anchor;
    // The last candidate starts at size - length; its anchor byte is one past that.
    const std::uint8_t* const end = begin + (size - length) + 1;
    std::size_t matches = 0, first_match = 0;
    for (const std::uint8_t* found = begin; found < end;) {
        found = static_cast<const std::uint8_t*>(std::memchr(found, first, std::size_t(end - found)));
        if (!found) break;
        const std::uint8_t* const candidate = found - anchor;
        bool ok = true;
        for (std::size_t i = 0; i < length; ++i) {
            if (pattern.mask[i] && candidate[i] != pattern.bytes[i]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            if (matches == 0) first_match = std::size_t(candidate - image);
            if (++matches > 1) {
                char text[160];
                std::snprintf(text, sizeof(text),
                              "the signature matches more than once (first at +0x%zx, next at "
                              "+0x%zx); make it longer",
                              first_match, std::size_t(candidate - image));
                error = text;
                return false;
            }
        }
        ++found;
    }
    if (!matches) {
        error = "no match in the game image";
        return false;
    }
    if (pattern.offset > size - first_match) {
        error = "the signature's offset leaves the image";
        return false;
    }
    offset = first_match + pattern.offset;
    return true;
}

bool Find(std::string_view text, const std::uint8_t* image, std::size_t size, std::size_t& offset,
          std::string& error) {
    Pattern pattern;
    if (!Parse(text, pattern, error)) {
        if (!error.empty()) error = "signature '" + std::string(text) + "': " + error;
        return false;
    }
    if (!Find(image, size, pattern, offset, error)) {
        if (!error.empty()) error = "signature '" + std::string(text) + "': " + error;
        return false;
    }
    return true;
}

} // namespace BbModSig
