// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the per-thread state a game's own GX threads keep while they walk their
// command buffers. One DCB stream carries its own shadow, watermark and cursor so two DCBs can
// interleave without resetting each other; the table evicts the least recently used stream when
// a thread juggles more than a handful. The span-slot accounting and the packet classification
// live here too, so tests can drive them without a Vulkan device.
#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "common/types.h"
#include "cp/cp_packets.h"
#include "gcn/regs.h"
#include "render/game_vk_prep_arena.h"
#include "render/game_vk_state.h"
#include "vulkan/vk_common.h"

namespace Vulkan::GameVkDirect {

/// The key of the imported driver's own buffers, which have no guest DCB structure.
inline constexpr u64 kImportedStreamKey = ~0ull;
/// Imported streams are keyed above this base: their addresses name no Gnm::CommandBuffer.
inline constexpr u64 kImportedStreamKeyBase = 0xFFFF000000000000ull;
/// How many DCBs one game thread may keep tracked at once before the least recently used one is
/// evicted. Heap-allocated on demand: never a thread_local, the port's TLS is size-checked.
inline constexpr u32 kMaxTrackedDcbs = 16;

/// The words of a RENDER_PASS_CONTINUE secondary that may not change: targets, target masks,
/// depth view/clear controls. The per-draw dynamic state (topology, depth control, shader stage
/// enables) deliberately stays out: it is emitted inside one secondary per draw, so a big span
/// can carry several pipelines, viewports and write masks. Word numbers are the ones the
/// register file uses (gpu/gcn/regs.cpp).
struct WordRange {
    u32 first;
    u32 last; ///< exclusive
};
inline constexpr std::array<WordRange, 6> kPassRanges{{
    {0xA000, 0xA003}, ///< DB_RENDER_CONTROL, DB_COUNT_CONTROL, DB_DEPTH_VIEW
    {0xA005, 0xA006}, ///< DB_HTILE_DATA_BASE
    {0xA010, 0xA019}, ///< DB_Z_INFO..DB_DEPTH_SLICE
    {0xA08E, 0xA090}, ///< CB_TARGET_MASK, CB_SHADER_MASK
    {0xA202, 0xA203}, ///< CB_COLOR_CONTROL
    {0xA318, 0xA390}, ///< CB_COLOR0_BASE..CB_COLOR7_*: targets and their views
}};

inline bool InPassRange(u32 word) noexcept {
    for (const WordRange& range : kPassRanges) {
        if (word >= range.first && word < range.last) {
            return true;
        }
    }
    return false;
}

/// Whether the packet changes state a continuing secondary may not carry. Draw packets and
/// plain register writes outside the pass ranges are the ones a span can contain.
inline bool BreaksSpan(BbCp::Op op, const u32* body, u32 body_words) noexcept {
    switch (op) {
    case BbCp::Op::Nop:
        // A NOP with the patched-flip payload is a frame boundary; plain padding and the other
        // markers are inert. `body_words` may be zero for a bare NOP header.
        return body_words >= 1 && body[0] == BbCp::NopPayload::PatchedFlip;
    case BbCp::Op::DrawIndex2:
    case BbCp::Op::DrawIndexOffset2:
    case BbCp::Op::DrawIndexAuto:
        return false;
    case BbCp::Op::IndexType:
    case BbCp::Op::NumInstances:
    case BbCp::Op::IndexBufferSize:
        return false;
    case BbCp::Op::IndexBase:
        return false;
    case BbCp::Op::SetConfigReg:
    case BbCp::Op::SetContextReg:
    case BbCp::Op::SetShReg:
    case BbCp::Op::SetUconfigReg: {
        const u32 bank = op == BbCp::Op::SetConfigReg   ? BbCp::Bank::Config
                         : op == BbCp::Op::SetContextReg ? BbCp::Bank::Context
                         : op == BbCp::Op::SetShReg     ? BbCp::Bank::Sh
                                                        : BbCp::Bank::Uconfig;
        const u32 index = bank + (body[0] & 0xFFFF);
        const u32 count = body_words - 1;
        for (u32 word = index; word < index + count; ++word) {
            if (InPassRange(word)) {
                return true;
            }
        }
        return false;
    }
    default:
        return true;
    }
}

/// The content digest a published span is validated with: a DCB ring buffer reuses addresses, so
/// the start address alone does not name the packets the recorder walked.
inline u64 HashPacketDwords(const u32* words, u32 count) noexcept {
    if (words == nullptr || count == 0) {
        return 0;
    }
    u64 hash = 0xCBF29CE484222325ull; // FNV-1a
    for (u32 i = 0; i < count; ++i) {
        hash ^= words[i];
        hash *= 0x100000001B3ull;
    }
    hash ^= hash >> 33;
    hash *= 0xFF51AFD7ED558CCDull;
    hash ^= hash >> 33;
    return hash;
}

/// How a walker sees the next word of a DCB.
enum class PacketClass : u8 {
    Filler,   ///< one padding dword (type 2)
    Packet,   ///< a type-3 packet with `body_words` body dwords, fully inside the window
    Register, ///< a type-0 register write: the index and one value dword
    Stop,     ///< unknown type or not written up to `stop` yet
};

/// Classifies the packet at `at` without reading past `stop`: a type-0 write needs its value
/// dword, a type-3 packet its whole body.
inline PacketClass ClassifyPacket(const u32* at, const u32* stop, u32& body_words) noexcept {
    if (at >= stop) {
        return PacketClass::Stop;
    }
    const u32 header = *at;
    const u32 type = header >> 30;
    if (type == 2) {
        return PacketClass::Filler;
    }
    if (type == 3) {
        body_words = BbCp::Header{header}.BodyWords();
        return at + 1 + body_words <= stop ? PacketClass::Packet : PacketClass::Stop;
    }
    if (type == 0) {
        return at + 2 <= stop ? PacketClass::Register : PacketClass::Stop;
    }
    return PacketClass::Stop;
}

/// One guest DCB's walk state: the register shadow it built, the words seen written since, and
/// where its walk stopped. The fields belong to the stream, not to the thread, so a second DCB
/// cannot reset this one's cursor or shadow.
struct DcbStream {
    Gcn::Regs shadow{};
    std::array<u64, (Gcn::Regs::NumRegs + 63) / 64> known{};
    u64 dcb = 0; ///< the DCB address, or an imported buffer's window key
    u64 walk_begin = 0;
    u64 walk_cursor = 0;
    u64 walk_end = 0;
    bool walk_lost = false;
    u64 last_use = 0;
    /// The stream saw a CLEAR_STATE: its shadow is the whole register file (not a guess).
    bool clear_state_seen = false;
    /// Hints for narrowing a sliced draw's template candidates.
    u64 last_formats_hash = 0;
    u64 last_inherited_hash = 0;
    /// Every snapshot-range word this stream has written at least once: a template's snapshot
    /// is seeded with these values instead of its own.
    std::vector<u32> written_snapshot_words{};

    void MarkKnown(u32 word, u32 count, std::vector<u32>* written = nullptr) noexcept {
        if (count == 0 || word >= Gcn::Regs::NumRegs) {
            return;
        }
        const u32 last = std::min(word + count, Gcn::Regs::NumRegs) - 1;
        for (u32 bit = word; bit <= last; ++bit) {
            const bool was_known = Has(bit);
            known[bit / 64] |= u64{1} << (bit % 64);
            if (!was_known && InSnapshotRanges(bit)) {
                written_snapshot_words.push_back(bit);
            }
            if (written != nullptr) {
                written->push_back(bit);
            }
        }
    }
    void MarkAllKnown() noexcept {
        known.fill(~0ull);
    }
    [[nodiscard]] bool Has(u32 word) const noexcept {
        return word < Gcn::Regs::NumRegs && (known[word / 64] & (u64{1} << (word % 64))) != 0;
    }
    [[nodiscard]] bool RangeKnown(u32 first, u32 count) const noexcept {
        for (u32 word = first; word < first + count; ++word) {
            if (!Has(word)) {
                return false;
            }
        }
        return true;
    }
};

/// BreaksSpan with the stream's shadow: a register write inside a pass range only splits the
/// span when it changes a word the stream already knows, so a pass that repeats its targets or
/// masks every draw does not end a span per draw.
inline bool BreaksSpanForStream(const DcbStream& stream, BbCp::Op op, const u32* body,
                                u32 body_words) noexcept {
    switch (op) {
    case BbCp::Op::SetConfigReg:
    case BbCp::Op::SetContextReg:
    case BbCp::Op::SetShReg:
    case BbCp::Op::SetUconfigReg: {
        if (body_words < 1) {
            return false;
        }
        const u32 bank = op == BbCp::Op::SetConfigReg   ? BbCp::Bank::Config
                         : op == BbCp::Op::SetContextReg ? BbCp::Bank::Context
                         : op == BbCp::Op::SetShReg     ? BbCp::Bank::Sh
                                                        : BbCp::Bank::Uconfig;
        const u32 index = bank + (body[0] & 0xFFFF);
        const u32 count = body_words - 1;
        for (u32 k = 0; k < count; ++k) {
            const u32 word = index + k;
            if (InPassRange(word) &&
                (!stream.Has(word) || stream.shadow.reg_array[word] != body[1 + k])) {
                return true;
            }
        }
        return false;
    }
    default:
        return BreaksSpan(op, body, body_words);
    }
}

/// The register writes one open span must replay when the GPU thread skips its packets. Only
/// writes up to the LAST accepted draw are committed: packets after it (or the writes of a
/// rejected draw) are outside the span and the GPU thread walks them itself. Pure, so the
/// accounting is testable without a device.
struct SpanDeltaTracker {
    /// Since the last accepted draw (or before the first one).
    std::vector<std::pair<u32, u32>> pending_writes{};
    bool pending_has_index_base = false;
    u64 pending_index_base = 0;
    bool pending_has_index_type = false;
    u32 pending_index_type = 0;
    bool pending_has_num_instances = false;
    u32 pending_num_instances = 1;

    /// Up to the LAST accepted draw in the open span.
    std::vector<std::pair<u32, u32>> committed_writes{};
    bool committed_has_index_base = false;
    u64 committed_index_base = 0;
    bool committed_has_index_type = false;
    u32 committed_index_type = 0;
    bool committed_has_num_instances = false;
    u32 committed_num_instances = 1;

    void Clear() noexcept {
        pending_writes.clear();
        pending_has_index_base = false;
        pending_index_base = 0;
        pending_has_index_type = false;
        pending_index_type = 0;
        pending_has_num_instances = false;
        pending_num_instances = 1;
        committed_writes.clear();
        committed_has_index_base = false;
        committed_index_base = 0;
        committed_has_index_type = false;
        committed_index_type = 0;
        committed_has_num_instances = false;
        committed_num_instances = 1;
    }
    void RecordWrite(u32 word, u32 value) {
        pending_writes.emplace_back(word, value);
    }
    void NoteIndexBase(u64 value) noexcept {
        pending_has_index_base = true;
        pending_index_base = value;
    }
    void NoteIndexType(u32 value) noexcept {
        pending_has_index_type = true;
        pending_index_type = value;
    }
    void NoteNumInstances(u32 value) noexcept {
        pending_has_num_instances = true;
        pending_num_instances = value;
    }
    /// An accepted draw: everything pending since the previous accepted draw is inside the span.
    void CommitDraw() noexcept {
        committed_writes.insert(committed_writes.end(), pending_writes.begin(),
                                pending_writes.end());
        if (pending_has_index_base) {
            committed_has_index_base = true;
            committed_index_base = pending_index_base;
        }
        if (pending_has_index_type) {
            committed_has_index_type = true;
            committed_index_type = pending_index_type;
        }
        if (pending_has_num_instances) {
            committed_has_num_instances = true;
            committed_num_instances = pending_num_instances;
        }
        pending_writes.clear();
        pending_has_index_base = false;
        pending_has_index_type = false;
        pending_has_num_instances = false;
    }
    /// The span's replay state: committed writes with last-write-wins per word, in ascending
    /// word order (deterministic: a stable sort keeps insertion order within one word).
    void Finalize(std::vector<std::pair<u32, u32>>& out_delta, bool& out_has_index_base,
                  u64& out_index_base, bool& out_has_index_type, u32& out_index_type,
                  bool& out_has_num_instances, u32& out_num_instances) const {
        std::vector<std::pair<u32, u32>> ordered = committed_writes;
        std::stable_sort(ordered.begin(), ordered.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        out_delta.clear();
        out_delta.reserve(ordered.size());
        for (std::size_t i = 0; i < ordered.size();) {
            std::size_t last = i;
            while (last + 1 < ordered.size() && ordered[last + 1].first == ordered[i].first) {
                ++last;
            }
            out_delta.push_back(ordered[last]);
            i = last + 1;
        }
        out_has_index_base = committed_has_index_base;
        if (committed_has_index_base) {
            out_index_base = committed_index_base;
        }
        out_has_index_type = committed_has_index_type;
        if (committed_has_index_type) {
            out_index_type = committed_index_type;
        }
        out_has_num_instances = committed_has_num_instances;
        if (committed_has_num_instances) {
            out_num_instances = committed_num_instances;
        }
    }
};

/// Whether a continuing stream must reset: a fresh stream, a DCB reusing its buffer from a new
/// begin pointer, or a cursor that jumped backward (or was never set).
[[nodiscard]] inline bool StreamCursorNeedsReset(const DcbStream& stream, u64 beginptr,
                                                 u64 cmdptr, bool created) noexcept {
    return created || (beginptr != 0 && stream.walk_begin != beginptr) ||
           cmdptr < stream.walk_cursor || stream.walk_cursor == 0;
}

/// Resets a stream to a self-contained DCB: the shadow is the CLEAR_STATE defaults, but nothing
/// is treated as known until the walk actually sees a write. The cursor starts at the buffer's
/// begin when that is not past the draw.
inline void ResetStreamCursor(DcbStream& stream, u64 beginptr, u64 endptr, u64 cmdptr) noexcept {
    stream.walk_begin = beginptr;
    stream.walk_end = endptr;
    stream.walk_cursor = (beginptr != 0 && beginptr <= cmdptr) ? beginptr : cmdptr;
    stream.walk_lost = false;
    stream.shadow.SetDefaults();
    stream.known.fill(0);
    stream.clear_state_seen = false;
    stream.last_formats_hash = 0;
    stream.last_inherited_hash = 0;
    stream.written_snapshot_words.clear();
}

/// The same reset for a DCB chunk rollover inside one persistent context: the buffer moved to a
/// new range, but the stream keeps the shadow it built (a rollover is not a new context). The
/// format hints described the old chunk's attachments and never carry over. ResetStreamCursor
/// stays the full reset for a fresh stream.
inline void AdvanceStreamChunk(DcbStream& stream, u64 beginptr, u64 endptr, u64 cmdptr) noexcept {
    stream.walk_begin = beginptr;
    stream.walk_end = endptr;
    stream.walk_cursor = (beginptr != 0 && beginptr <= cmdptr) ? beginptr : cmdptr;
    stream.walk_lost = false;
    stream.known.fill(0);
    stream.clear_state_seen = false;
    stream.last_formats_hash = 0;
    stream.last_inherited_hash = 0;
    stream.written_snapshot_words.clear();
}

inline void ExtendStreamEnd(DcbStream& stream, u64 endptr) noexcept {
    if (endptr != 0) {
        stream.walk_end = endptr;
    }
}

/// The streams one game thread tracks. Heap-allocated entries, an LRU eviction at
/// kMaxTrackedDcbs; `active` is never evicted (a span may be open in it).
struct DcbStreamTable {
    std::vector<std::unique_ptr<DcbStream>> streams{};
    DcbStream* active = nullptr;
    u64 use_seq = 0;

    [[nodiscard]] DcbStream* Find(u64 stream_key) const noexcept {
        for (const auto& stream : streams) {
            if (stream->dcb == stream_key) {
                return stream.get();
            }
        }
        return nullptr;
    }

    /// A non-null active stream; creates the imported one when the thread has none yet.
    DcbStream& Active() noexcept {
        if (active == nullptr) {
            active = Select(kImportedStreamKey);
        }
        return *active;
    }

    /// Finds or creates the stream for `stream_key` and makes it active. `created` reports a new
    /// entry (its cursor and shadow still need initializing).
    DcbStream* Select(u64 stream_key, bool* created = nullptr) noexcept {
        if (created != nullptr) {
            *created = false;
        }
        if (DcbStream* stream = Find(stream_key); stream != nullptr) {
            stream->last_use = ++use_seq;
            active = stream;
            return stream;
        }
        MakeRoom();
        active = Create(stream_key);
        if (created != nullptr) {
            *created = true;
        }
        return active;
    }

    /// Finds or creates the stream for `stream_key` without activating it: a compute command
    /// buffer registering its range must not switch a graphics thread away from its open span.
    DcbStream* FindOrCreateNoActivate(u64 stream_key, bool* created = nullptr) noexcept {
        if (created != nullptr) {
            *created = false;
        }
        if (DcbStream* stream = Find(stream_key); stream != nullptr) {
            return stream;
        }
        MakeRoom();
        if (created != nullptr) {
            *created = true;
        }
        return Create(stream_key);
    }

private:
    /// Evicts the least recently used stream that is not active while the table is full.
    void MakeRoom() noexcept {
        if (streams.size() < kMaxTrackedDcbs) {
            return;
        }
        auto victim = streams.end();
        for (auto it = streams.begin(); it != streams.end(); ++it) {
            if (it->get() == active) {
                continue;
            }
            if (victim == streams.end() || (*it)->last_use < (*victim)->last_use) {
                victim = it;
            }
        }
        if (victim != streams.end()) {
            streams.erase(victim);
        }
    }

    DcbStream* Create(u64 stream_key) noexcept {
        auto stream = std::make_unique<DcbStream>();
        stream->dcb = stream_key;
        stream->shadow.SetDefaults();
        stream->last_use = ++use_seq;
        streams.push_back(std::move(stream));
        return streams.back().get();
    }
};

/// The prep-arena slots one open span has reserved. Slots are handed out in chunks of
/// kChunkSlots: a full chunk is completed when the next draw needs room, and only the tail of
/// the last chunk is given back when the span is published.
struct SpanSlots {
    static constexpr u32 kChunkSlots = kPrepChunkSlots;
    u32 first = 0;
    u32 used = 0;
    bool held = false;

    [[nodiscard]] bool NeedsChunk() const noexcept {
        return !held || used >= kChunkSlots;
    }
    /// The unused slots of the current chunk (a full chunk has none left).
    [[nodiscard]] u32 Tail() const noexcept {
        return held ? kChunkSlots - used : 0;
    }
    void Begin(u32 new_first) noexcept {
        first = new_first;
        used = 0;
        held = true;
    }
    [[nodiscard]] u32 Next() const noexcept {
        return first + used;
    }
    void Advance() noexcept {
        ++used;
    }
    /// Moves a full current chunk out (the caller flushes its inputs first).
    [[nodiscard]] SlotChunk CompleteFull() noexcept {
        SlotChunk chunk{first, used};
        held = false;
        used = 0;
        return chunk;
    }
    /// Moves the non-empty tail out at publication; false when there is nothing to publish.
    [[nodiscard]] bool SealTail(SlotChunk& out) noexcept {
        if (!held || used == 0) {
            held = false;
            return false;
        }
        out = SlotChunk{first, used};
        held = false;
        return true;
    }
    void Release() noexcept {
        first = 0;
        used = 0;
        held = false;
    }
};

} // namespace Vulkan::GameVkDirect
