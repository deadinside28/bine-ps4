// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pass_journal_state.h"

#include <algorithm>
#include <cassert>
#include <limits>

namespace Vulkan::PassJournal {
namespace {
constexpr unsigned PageBits = 21;
constexpr std::uint64_t MaxPages = 64;
std::uint64_t Last(std::uint64_t address, std::uint64_t size) {
    return address + std::min(size - 1, std::numeric_limits<std::uint64_t>::max() - address);
}
} // namespace

void History::Index::Add(const Event& e, std::size_t id) {
    all.push_back(id);
    const auto first = e.address >> PageBits, last = e.last >> PageBits;
    if (last - first >= MaxPages) { wide.push_back(id); return; }
    for (auto page = first; page <= last; ++page) { pages[page].push_back(id); }
}

std::vector<std::size_t> History::Index::Find(const Event& e) const {
    const auto first = e.address >> PageBits, last = e.last >> PageBits;
    if (last - first >= MaxPages) { return all; }
    std::vector<std::size_t> found = wide;
    for (auto page = first; page <= last; ++page) {
        if (const auto it = pages.find(page); it != pages.end()) {
            found.insert(found.end(), it->second.begin(), it->second.end());
        }
    }
    std::ranges::sort(found);
    found.erase(std::unique(found.begin(), found.end()), found.end());
    return found;
}

void History::Open(std::uint64_t order) {
    assert(order != 0 && !passes.contains(order));
    passes.try_emplace(order);
}

void History::Note(std::uint64_t order, Kind kind, std::uint64_t address, std::uint64_t size,
                   std::uintptr_t backing) {
    if (size == 0) { return; }
    auto& pass = passes.at(order);
    assert(!pass.stitched);
    const auto at = ++sequence;
    const auto [it, inserted] = pass.events.try_emplace(Key{kind, address, size, backing}, events.size());
    if (!inserted) { events[it->second].last_sequence = at; return; }
    events.push_back({order, address, Last(address, size), size, at, at, kind, backing});
    if (kind == Kind::ImageUpload) { uploads.Add(events.back(), it->second); }
    else if (kind == Kind::ImageWrite || kind == Kind::BufferWrite) {
        writes.Add(events.back(), it->second);
    }
}

Summary History::Stitch(std::uint64_t order) {
    auto& pass = passes.at(order);
    assert(!pass.stitched);
    for (auto it = passes.begin(); it != passes.find(order); ++it) { assert(it->second.stitched); }
    pass.stitched = true;
    Summary result;
    result.passes = 1;
    const auto note = [&](Hazard hazard, const Event& e, const Event& other) {
        const bool same = e.backing != 0 && e.backing == other.backing;
        if (other.kind != Kind::BufferWrite && !same) { ++result.aliases; }
        // Keep each class visible: a common metadata inversion must not hide the few uploads
        // that actually published their Dirty bit before an earlier reader recorded.
        if (std::ranges::count(result.examples, hazard, &Example::hazard) < 2) {
            result.examples.push_back({hazard, order, other.order, e.address, e.size, same});
        }
    };
    for (const auto& [key, id] : pass.events) {
        (void)key;
        const auto& e = events[id];
        const auto overlaps = [&](const Event& other) {
            return e.address <= other.last && other.address <= e.last;
        };
        if (e.kind == Kind::ImageUpload) {
            ++result.uploads;
            for (const auto other_id : writes.Find(e)) {
                const auto& other = events[other_id];
                if (other.order < order && other.last_sequence > e.first_sequence && overlaps(other)) {
                    ++result.stale_uploads;
                    note(Hazard::StaleUpload, e, other);
                }
            }
        } else if (e.kind == Kind::ImageRead) {
            ++result.reads;
            for (const auto other_id : uploads.Find(e)) {
                const auto& other = events[other_id];
                if (other.order > order && other.first_sequence < e.last_sequence && overlaps(other)) {
                    ++result.unpublished_uploads;
                    note(Hazard::UnpublishedUpload, e, other);
                }
            }
            for (const auto other_id : writes.Find(e)) {
                const auto& other = events[other_id];
                if (other.order > order && other.first_sequence < e.last_sequence && overlaps(other)) {
                    ++result.future_writes;
                    note(Hazard::FutureWrite, e, other);
                }
            }
        } else { ++result.writes; }
    }
    return result;
}

void History::Clear() {
    for (const auto& [order, pass] : passes) { (void)order; assert(pass.stitched); }
    passes.clear();
    events.clear();
    uploads = {};
    writes = {};
    sequence = 0;
}
} // namespace Vulkan::PassJournal
