// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shim/gnm_record_table.h"

#include <atomic>
#include <mutex>
#include <vector>

namespace BbGnmShadow::RecordTable {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

/// 262144 records is ~50 MiB (the plan's window size); a second double covers a decoder that
/// falls a whole scene behind, and the cap keeps the table under the plan's 150 MiB budget.
/// A test replaces both sizes through ResetForTest.
constexpr u32 kInitialSlots = 1u << 18;
constexpr u32 kMaxSlots = 1u << 19;
constexpr u32 kProbes = 32;
constexpr u64 kStampMix = 0x9E3779B97F4A7C15ull;

u32 g_initial_slots = kInitialSlots; ///< init/writer only
u32 g_max_slots = kMaxSlots;         ///< init/writer only

u64 Mix(u64 value) {
    value ^= value >> 33;
    value *= 0xFF51AFD7ED558CCDull;
    value ^= value >> 33;
    return value;
}

u64 Key(u64 packet, u64 stamp) {
    return Mix(packet ^ (stamp * kStampMix));
}

/// One record slot. `seq` is a seqlock: odd while the writer fills the fields. `consumed` is
/// set by the reader after it validated a copy; only then may the writer reuse the slot for
/// another key (the reader never needs the record again).
struct Slot {
    std::atomic<u32> seq{0};
    std::atomic<u32> consumed{0};
    std::atomic<u64> stamp{0};
    std::atomic<u64> packet{0};
    u64 index_addr = 0;
    u32 count = 0;
    u32 op = 0;
    u32 kind = 0;
    BbResources::RecordedDrawState admission;
};

struct Table {
    Slot* slots = nullptr;
    u32 capacity = 0;
};

std::atomic<Table*> g_table{nullptr};
std::mutex g_grow_mutex;
/// BB_V2_READY_ADMIT_WORKERS: the writers are the pool's threads, not one fold thread. The
/// seqlock keeps the readers lock-free; this lock keeps two writers from claiming one slot.
/// Off, the fold is the only writer (the scan runs before the decode), so Publish skips the
/// lock: an uncontended futex CAS on every admitted draw is not what the old path paid.
std::mutex g_publish_mutex;
std::atomic<bool> g_multi_writer{false};
std::vector<Table*> g_retired; ///< old tables keep their memory: a reader may still hold one

std::atomic<u64> g_decode_stamp{0};
std::atomic<u64> g_published{0};
std::atomic<u64> g_consumed{0};
std::atomic<u64> g_overwritten{0};
std::atomic<u64> g_refused{0};
std::atomic<u64> g_grow_dropped{0};
std::atomic<u64> g_grows{0};

void Claim(Slot& slot, const CaptureRecord& record) {
    const u32 seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(seq + 1u, std::memory_order_release);
    slot.packet.store(record.packet, std::memory_order_relaxed);
    slot.stamp.store(record.stamp, std::memory_order_relaxed);
    slot.index_addr = record.index_addr;
    slot.count = record.count;
    slot.op = record.op;
    slot.kind = record.kind;
    slot.admission = record.admission;
    slot.consumed.store(0, std::memory_order_relaxed);
    slot.seq.store(seq + 2u, std::memory_order_release);
}

/// Inserts into a fresh table during growth with the same probe budget the lookup uses: a record
/// placed further out would be invisible to Find. With the new capacity twice the old one
/// (load ≤ 0.5) a failed insert is ~0.5^kProbes per record; it is counted, never silent.
bool ClaimUnchecked(Table& table, const CaptureRecord& record) {
    const u64 hash = Key(record.packet, record.stamp);
    for (u32 probe = 0; probe < kProbes; ++probe) {
        Slot& slot = table.slots[(hash + probe) & (table.capacity - 1)];
        if (slot.stamp.load(std::memory_order_relaxed) == 0) {
            Claim(slot, record);
            return true;
        }
    }
    return false;
}

CaptureRecord Payload(const Slot& slot) {
    CaptureRecord out;
    out.packet = slot.packet.load(std::memory_order_relaxed);
    out.stamp = slot.stamp.load(std::memory_order_relaxed);
    out.index_addr = slot.index_addr;
    out.count = slot.count;
    out.op = slot.op;
    out.kind = slot.kind;
    out.admission = slot.admission;
    return out;
}

Table* MakeTable(u32 capacity) {
    auto* table = new Table;
    table->capacity = capacity;
    table->slots = new Slot[capacity]();
    return table;
}

Table* EnsureTable() {
    Table* table = g_table.load(std::memory_order_acquire);
    if (table != nullptr) {
        return table;
    }
    std::scoped_lock lock{g_grow_mutex};
    table = g_table.load(std::memory_order_relaxed);
    if (table == nullptr) {
        table = MakeTable(g_initial_slots);
        g_table.store(table, std::memory_order_release);
    }
    return table;
}

/// The writer is the only caller inside one publish (`g_publish_mutex` makes that true across
/// the admission pool's threads too). The old table is kept alive: a reader that loaded its
/// pointer just before the swap still reads frozen slots, and every record it could ask for
/// was copied to the new table before the release store.
Table* Grow(Table* old) {
    std::scoped_lock lock{g_grow_mutex};
    Table* current = g_table.load(std::memory_order_relaxed);
    if (current != old) {
        return current;
    }
    if (old->capacity >= g_max_slots) {
        return nullptr;
    }
    Table* next = MakeTable(old->capacity * 2);
    const u64 frontier = g_decode_stamp.load(std::memory_order_relaxed);
    for (u32 i = 0; i < old->capacity; ++i) {
        const Slot& slot = old->slots[i];
        const u32 seq = slot.seq.load(std::memory_order_acquire);
        if (seq & 1) {
            continue;
        }
        const u64 stamp = slot.stamp.load(std::memory_order_relaxed);
        if (stamp == 0 || stamp < frontier) {
            continue; // the decoder is past it: the consumer will never ask
        }
        if (!ClaimUnchecked(*next, Payload(slot))) {
            g_grow_dropped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    g_retired.push_back(old);
    g_table.store(next, std::memory_order_release);
    g_grows.fetch_add(1, std::memory_order_relaxed);
    return next;
}

// ---- draws the fold saw before the scan decided (diagnostics only) --------------------------
//
// A draw without a record is either one whose admission decision did not exist yet at fold time
// (the scan publishes it later, and 3b sends it to the scan) or a draw the fold never walked. A
// fixed insertion-only set names the first case; it may over-evict, which only makes the
// residual bucket larger, never smaller.

constexpr u32 kUnreadySlots = 1u << 17;
constexpr u32 kUnreadyProbes = 4;
std::atomic<u64> g_unready_keys[kUnreadySlots];
std::atomic<u64> g_unready_notes{0};

u64 UnreadyKey(u64 packet, u64 stamp) {
    const u64 key = packet ^ (stamp * kStampMix);
    return key != 0 ? key : 1;
}

// ---- per-submission note ---------------------------------------------------------------------

constexpr u32 kSubmissionSlots = 1u << 12;

struct SubmissionNote {
    std::atomic<u64> stamp{0};
    std::atomic<u32> ready{0};
    std::atomic<u32> records{0};
    std::atomic<u32> captured{0};
};

SubmissionNote g_submissions[kSubmissionSlots];
std::atomic<u64> g_submission_notes{0};
std::atomic<u64> g_uncaptured{0};

} // namespace

void SetMultiWriter(bool on) {
    g_multi_writer.store(on, std::memory_order_relaxed);
}

bool Publish(const CaptureRecord& record) {
    if (record.packet == 0) {
        // Not a draw packet: count it as a refusal so this counter matches the caller's
        // refused-publish counter.
        g_refused.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    std::unique_lock publish_lock{g_publish_mutex, std::defer_lock};
    if (g_multi_writer.load(std::memory_order_relaxed)) {
        publish_lock.lock();
    }
    Table* table = EnsureTable();
    for (;;) {
        const u64 hash = Key(record.packet, record.stamp);
        const u64 frontier = g_decode_stamp.load(std::memory_order_relaxed);
        for (u32 probe = 0; probe < kProbes; ++probe) {
            Slot& slot = table->slots[(hash + probe) & (table->capacity - 1)];
            const u32 seq = slot.seq.load(std::memory_order_acquire);
            if (seq & 1) {
                continue; // the writer is filling this slot; the key, if any, is further on
            }
            const u64 stamp = slot.stamp.load(std::memory_order_relaxed);
            const u64 packet = slot.packet.load(std::memory_order_relaxed);
            const bool empty = stamp == 0 && packet == 0;
            const bool same = stamp == record.stamp && packet == record.packet;
            if (!empty && !same) {
                const bool dead = slot.consumed.load(std::memory_order_relaxed) != 0 ||
                                  stamp < frontier;
                if (!dead) {
                    continue; // a live unread record: never reuse it
                }
                // The guard above is the whole invariant; this counter must stay 0 and exists
                // only to catch a future edit that breaks it.
                if (slot.consumed.load(std::memory_order_relaxed) == 0 && stamp >= frontier) {
                    g_overwritten.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
            }
            Claim(slot, record);
            g_published.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        Table* grown = Grow(table);
        if (grown == nullptr) {
            g_refused.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        table = grown;
    }
}

bool Find(u64 packet, u64 stamp, CaptureRecord& out) {
    Table* table = g_table.load(std::memory_order_acquire);
    if (table == nullptr) {
        return false;
    }
    const u64 hash = Key(packet, stamp);
    for (u32 probe = 0; probe < kProbes; ++probe) {
        Slot& slot = table->slots[(hash + probe) & (table->capacity - 1)];
        const u32 first = slot.seq.load(std::memory_order_acquire);
        if (first & 1) {
            continue;
        }
        if (slot.packet.load(std::memory_order_relaxed) != packet ||
            slot.stamp.load(std::memory_order_relaxed) != stamp) {
            if (slot.stamp.load(std::memory_order_relaxed) == 0) {
                break;
            }
            continue;
        }
        out.packet = packet;
        out.stamp = stamp;
        out.index_addr = slot.index_addr;
        out.count = slot.count;
        out.op = slot.op;
        out.kind = slot.kind;
        out.admission = slot.admission;
        if (slot.seq.load(std::memory_order_acquire) != first) {
            continue;
        }
        slot.consumed.store(1, std::memory_order_release);
        g_consumed.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

void RetireBefore(u64 stamp) {
    u64 current = g_decode_stamp.load(std::memory_order_relaxed);
    while (stamp > current &&
           !g_decode_stamp.compare_exchange_weak(current, stamp, std::memory_order_release,
                                                 std::memory_order_relaxed)) {
    }
}

void NoteUnready(u64 packet, u64 stamp) {
    const u64 key = UnreadyKey(packet, stamp);
    const u64 hash = Mix(key);
    for (u32 probe = 0; probe < kUnreadyProbes; ++probe) {
        std::atomic<u64>& cell = g_unready_keys[(hash + probe) & (kUnreadySlots - 1)];
        if (cell.load(std::memory_order_relaxed) == key) {
            return;
        }
        if (cell.load(std::memory_order_relaxed) == 0) {
            cell.store(key, std::memory_order_release);
            g_unready_notes.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    std::atomic<u64>& cell = g_unready_keys[hash & (kUnreadySlots - 1)];
    cell.store(key, std::memory_order_release); // insertion-only: overwrite a stale key
    g_unready_notes.fetch_add(1, std::memory_order_relaxed);
}

bool WasUnready(u64 packet, u64 stamp) {
    const u64 key = UnreadyKey(packet, stamp);
    const u64 hash = Mix(key);
    for (u32 probe = 0; probe < kUnreadyProbes; ++probe) {
        if (g_unready_keys[(hash + probe) & (kUnreadySlots - 1)].load(std::memory_order_acquire) ==
            key) {
            return true;
        }
    }
    return false;
}

void NoteSubmission(u64 stamp, u32 ready_draws, u32 records, bool refused, bool complete) {
    SubmissionNote& note = g_submissions[stamp & (kSubmissionSlots - 1)];
    const bool captured = !refused && complete && records >= ready_draws;
    note.ready.store(ready_draws, std::memory_order_relaxed);
    note.records.store(records, std::memory_order_relaxed);
    note.captured.store(captured ? 1u : 0u, std::memory_order_relaxed);
    note.stamp.store(stamp, std::memory_order_release);
    g_submission_notes.fetch_add(1, std::memory_order_relaxed);
    if (!captured) {
        g_uncaptured.fetch_add(1, std::memory_order_relaxed);
    }
}

bool SubmissionCaptured(u64 stamp) {
    const SubmissionNote& note = g_submissions[stamp & (kSubmissionSlots - 1)];
    if (note.stamp.load(std::memory_order_acquire) != stamp) {
        return false; // never noted, or the ring slot was reused by a later submission
    }
    return note.captured.load(std::memory_order_relaxed) != 0;
}

bool FindAnyStamp(u64 packet) {
    const Table* table = g_table.load(std::memory_order_acquire);
    if (table == nullptr) {
        return false;
    }
    for (u32 i = 0; i < table->capacity; ++i) {
        const Slot& slot = table->slots[i];
        if ((slot.seq.load(std::memory_order_acquire) & 1u) == 0 &&
            slot.packet.load(std::memory_order_relaxed) == packet) {
            return true;
        }
    }
    return false;
}

Stats TakeStats() {
    Stats stats;
    stats.published = g_published.exchange(0, std::memory_order_relaxed);
    stats.consumed = g_consumed.exchange(0, std::memory_order_relaxed);
    stats.overwritten_unread = g_overwritten.exchange(0, std::memory_order_relaxed);
    stats.refused = g_refused.exchange(0, std::memory_order_relaxed);
    stats.dropped_on_grow = g_grow_dropped.exchange(0, std::memory_order_relaxed);
    stats.submissions = g_submission_notes.exchange(0, std::memory_order_relaxed);
    stats.uncaptured = g_uncaptured.exchange(0, std::memory_order_relaxed);
    stats.unready = g_unready_notes.exchange(0, std::memory_order_relaxed);
    const Table* table = g_table.load(std::memory_order_relaxed);
    stats.slots = table != nullptr ? table->capacity : 0;
    stats.grows = g_grows.load(std::memory_order_relaxed);
    return stats;
}

void Reset() {
    Table* table = g_table.exchange(nullptr, std::memory_order_acq_rel);
    if (table != nullptr) {
        delete[] table->slots;
        delete table;
    }
    for (Table* retired : g_retired) {
        delete[] retired->slots;
        delete retired;
    }
    g_retired.clear();
    g_decode_stamp.store(0, std::memory_order_relaxed);
    g_published.store(0, std::memory_order_relaxed);
    g_consumed.store(0, std::memory_order_relaxed);
    g_overwritten.store(0, std::memory_order_relaxed);
    g_refused.store(0, std::memory_order_relaxed);
    g_grow_dropped.store(0, std::memory_order_relaxed);
    g_grows.store(0, std::memory_order_relaxed);
    g_unready_notes.store(0, std::memory_order_relaxed);
    g_submission_notes.store(0, std::memory_order_relaxed);
    g_uncaptured.store(0, std::memory_order_relaxed);
    g_initial_slots = kInitialSlots;
    g_max_slots = kMaxSlots;
    for (std::atomic<u64>& cell : g_unready_keys) {
        cell.store(0, std::memory_order_relaxed);
    }
    for (SubmissionNote& note : g_submissions) {
        note.stamp.store(0, std::memory_order_relaxed);
    }
}

#if defined(BB_GNM_STATE_TEST)
void ResetForTest(u32 initial_slots) {
    Reset();
    g_initial_slots = initial_slots;
    g_max_slots = initial_slots * 2;
}
#endif

} // namespace BbGnmShadow::RecordTable
