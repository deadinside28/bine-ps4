// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_signatures.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace BbGnmSignatures {
namespace {

struct RawEntry {
    std::uint64_t bb_offset;
    const char* name;
    std::uint32_t sdk;
    std::uint8_t align;
    std::uint8_t flags;
    std::uint8_t delta;
    std::uint8_t key_len;
    std::uint16_t length;
    std::uint8_t hook_length;
    std::uint64_t anchor;
    std::int32_t anchor_delta;
    const char* pattern;
    const char* mask;
    const char* hook;
};

// The same file tools/re/gnm_coverage.py reads: one braced row per function.
constexpr RawEntry kRaw[] = {
#include "gnm_lib/bbport_gnm_signatures.inc"
#include "gnm_lib/bbport_gnm_variants.inc"
};
constexpr std::size_t kRawCount = sizeof(kRaw) / sizeof(kRaw[0]);

std::vector<std::uint8_t> FromHex(const char* text) {
    const std::size_t length = std::strlen(text);
    std::vector<std::uint8_t> bytes;
    bytes.reserve(length / 2);
    const auto nibble = [](char c) -> unsigned {
        return c >= '0' && c <= '9' ? unsigned(c - '0') : unsigned(c - 'a' + 10);
    };
    for (std::size_t i = 0; i + 1 < length; i += 2) {
        bytes.push_back(std::uint8_t(nibble(text[i]) << 4 | nibble(text[i + 1])));
    }
    return bytes;
}

struct Entry {
    std::uint64_t bb_offset;
    const char* name;
    std::uint32_t sdk;
    std::uint8_t delta;
    std::uint8_t key_len;
    std::uint16_t length;
    std::uint8_t hook_length;
    std::uint8_t flags;
    std::uint64_t anchor;
    std::int32_t anchor_delta;
    std::vector<std::uint8_t> pattern;
    std::vector<std::uint8_t> mask;
    std::vector<std::uint8_t> hook;
    // set by Identify (Identify itself is serialised by the loader's single call)
    std::uint32_t hits = 0;
    std::uint64_t first_hit = 0;
    std::uint64_t match = 0;
    bool by_context = false;
};

std::vector<Entry> g_entries;
std::unordered_map<std::uint64_t, std::uint32_t> g_by_offset;
std::once_flag g_init;

std::uint64_t LoadKey(const std::uint8_t* bytes, std::uint32_t key_len) {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes, key_len);
    return value;
}

struct KeyGroup {
    std::uint8_t delta;
    std::uint8_t key_len;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> keys;
};
std::vector<KeyGroup> g_groups;

void Build() {
    g_entries.reserve(kRawCount);
    for (const RawEntry& raw : kRaw) {
        Entry entry{};
        entry.bb_offset = raw.bb_offset;
        entry.name = raw.name;
        entry.sdk = raw.sdk;
        entry.delta = raw.delta;
        entry.key_len = raw.key_len;
        entry.length = raw.length;
        entry.hook_length = raw.hook_length;
        entry.flags = raw.flags;
        entry.anchor = raw.anchor;
        entry.anchor_delta = raw.anchor_delta;
        entry.pattern = FromHex(raw.pattern);
        entry.mask = FromHex(raw.mask);
        entry.hook = FromHex(raw.hook);
        if (entry.pattern.size() != entry.length || entry.mask.size() != entry.length ||
            std::size_t(entry.delta + entry.key_len) > entry.length) {
            continue; // a malformed row is never matched
        }
        // First wins: the base table is included before the variants, and a variant key is an
        // offset in its own image, so it must not shadow a reference offset an anchor names.
        // gnm_coverage.py resolves an anchor the same way (the first entry with that offset).
        g_by_offset.emplace(entry.bb_offset, std::uint32_t(g_entries.size()));
        g_entries.push_back(std::move(entry));
    }
    for (std::uint32_t index = 0; index < g_entries.size(); ++index) {
        const Entry& entry = g_entries[index];
        auto group = std::find_if(g_groups.begin(), g_groups.end(), [&](const KeyGroup& g) {
            return g.delta == entry.delta && g.key_len == entry.key_len;
        });
        if (group == g_groups.end()) {
            g_groups.push_back(KeyGroup{entry.delta, entry.key_len, {}});
            group = std::prev(g_groups.end());
        }
        const std::uint64_t key = LoadKey(entry.pattern.data() + entry.delta, entry.key_len);
        group->keys[key].push_back(index);
    }
}

bool Verify(const Entry& entry, const std::uint8_t* at) {
    for (std::size_t i = 0; i < entry.length; ++i) {
        if (entry.mask[i] && at[i] != entry.pattern[i]) {
            return false;
        }
    }
    return true;
}

} // namespace

Stats Identify(const std::uint8_t* image, std::size_t image_size, const Range* ranges,
               std::size_t range_count, Match* matches, std::size_t match_capacity) {
    std::call_once(g_init, Build);
    for (Entry& entry : g_entries) {
        entry.hits = 0;
        entry.first_hit = 0;
        entry.match = 0;
        entry.by_context = false;
    }

    for (std::size_t r = 0; r < range_count; ++r) {
        std::uint64_t lo = std::min<std::uint64_t>(ranges[r].address, image_size);
        std::uint64_t hi = std::min<std::uint64_t>(ranges[r].address + ranges[r].size, image_size);
        std::uint64_t q = (lo + 15) & ~std::uint64_t(15);
        for (; q + 8 <= hi; q += 16) {
            for (const KeyGroup& group : g_groups) {
                if (q + group.delta + group.key_len > hi) {
                    continue;
                }
                const std::uint64_t key = LoadKey(image + q + group.delta, group.key_len);
                const auto found = group.keys.find(key);
                if (found == group.keys.end()) {
                    continue;
                }
                for (const std::uint32_t index : found->second) {
                    Entry& entry = g_entries[index];
                    if (q + entry.length > hi) {
                        continue;
                    }
                    if (Verify(entry, image + q)) {
                        if (entry.hits++ == 0) {
                            entry.first_hit = q;
                        }
                    }
                }
            }
        }
    }

    std::unordered_map<std::uint64_t, std::uint32_t> unique_at;
    std::size_t unique = 0;
    for (std::uint32_t index = 0; index < g_entries.size(); ++index) {
        Entry& entry = g_entries[index];
        if (entry.hits == 1) {
            entry.match = entry.first_hit;
            unique_at[entry.match] = index;
            ++unique;
        }
    }
    std::size_t context = 0;
    for (Entry& entry : g_entries) {
        if (entry.match || !entry.anchor) {
            continue;
        }
        const auto anchor = g_by_offset.find(entry.anchor);
        if (anchor == g_by_offset.end() || !g_entries[anchor->second].match) {
            continue;
        }
        const std::uint64_t predicted =
            std::uint64_t(std::int64_t(g_entries[anchor->second].match) + entry.anchor_delta);
        // A variant entry from another SDK may cover the same function with unique bytes when
        // this entry's own bytes are ambiguous. Sharing the name proves it is the same function,
        // so the anchor may still place it there; FindMatch then prefers this SDK's bytes.
        const auto occupied = unique_at.find(predicted);
        const bool same_function =
            occupied != unique_at.end() && entry.name && entry.name[0] &&
            g_entries[occupied->second].name && g_entries[occupied->second].name[0] &&
            std::strcmp(entry.name, g_entries[occupied->second].name) == 0;
        if (predicted % 16 || (occupied != unique_at.end() && !same_function)) {
            continue;
        }
        bool in_range = false;
        for (std::size_t r = 0; r < range_count && !in_range; ++r) {
            const std::uint64_t lo = std::min<std::uint64_t>(ranges[r].address, image_size);
            const std::uint64_t hi =
                std::min<std::uint64_t>(ranges[r].address + ranges[r].size, image_size);
            in_range = predicted >= lo && predicted + entry.length <= hi;
        }
        if (in_range && Verify(entry, image + predicted)) {
            entry.match = predicted;
            entry.by_context = true;
            ++context;
        }
    }

    std::size_t written = 0;
    std::size_t matched = 0;
    for (const Entry& entry : g_entries) {
        if (!entry.match) {
            continue;
        }
        ++matched;
        if (written < match_capacity) {
            Match& match = matches[written++];
            match.address = entry.match;
            match.bb_offset = entry.bb_offset;
            match.name = entry.name;
            match.sdk = entry.sdk;
            match.hook = entry.hook.data();
            match.hook_length = entry.hook_length;
            match.by_context = entry.by_context;
        }
    }
    return Stats{g_entries.size(), matched, unique, context};
}

} // namespace BbGnmSignatures
