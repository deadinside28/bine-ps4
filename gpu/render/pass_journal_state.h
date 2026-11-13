// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace Vulkan::PassJournal {
enum class Kind { ImageRead, ImageUpload, ImageWrite, BufferWrite };
enum class Hazard { StaleUpload, UnpublishedUpload, FutureWrite };
struct Example {
    Hazard hazard;
    std::uint64_t pass, other, address, size;
    bool same_backing;
};
struct Summary {
    std::uint64_t passes = 0, reads = 0, uploads = 0, writes = 0;
    std::uint64_t stale_uploads = 0, unpublished_uploads = 0, future_writes = 0, aliases = 0;
    std::vector<Example> examples;
};

// Deterministic model, no Vulkan/guest memory access; the caller serializes it. Open precedes
// packet publication. Retain events until a quiescent boundary: a later pass's upload may still
// be recording while an earlier pass is stitched, or already have hidden the image's Dirty bit.
// A conflict is not proof that a copy can be dropped: backing identity and readers matter.
class History {
public:
    void Open(std::uint64_t order);
    void Note(std::uint64_t order, Kind kind, std::uint64_t address, std::uint64_t size,
              std::uintptr_t backing = 0);
    Summary Stitch(std::uint64_t order);
    void Clear(); // every opened pass must have been stitched

private:
    struct Event {
        std::uint64_t order, address, last, size, first_sequence, last_sequence;
        Kind kind;
        std::uintptr_t backing;
    };
    using Key = std::tuple<Kind, std::uint64_t, std::uint64_t, std::uintptr_t>;
    struct Pass {
        bool stitched = false;
        std::map<Key, std::size_t> events;
    };
    // Coarse pages avoid a quadratic scan. Very large ranges use a separate list rather than
    // allocating billions of page entries when a guest descriptor has an invalid size.
    struct Index {
        std::unordered_map<std::uint64_t, std::vector<std::size_t>> pages;
        std::vector<std::size_t> wide, all;
        void Add(const Event& event, std::size_t id);
        std::vector<std::size_t> Find(const Event& event) const;
    };
    std::map<std::uint64_t, Pass> passes;
    std::deque<Event> events;
    Index uploads, writes;
    std::uint64_t sequence = 0;
};
} // namespace Vulkan::PassJournal
