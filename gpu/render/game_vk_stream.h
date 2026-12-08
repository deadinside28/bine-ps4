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
#include <atomic>
#include <bit>
#include <memory>
#include <utility>
#include <vector>

#include "common/types.h"
#include "cp/cp_packets.h"
#include "cp/zero_cp_records.h"
#include "gcn/regs.h"
#include "render/game_vk_prep_arena.h"
#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_state.h"
#include "shim/bb_env.h"
#include "vulkan/vk_common.h"

namespace Vulkan::GameVkDirect {

struct HookDirectStream;
struct HookDirectStreamDeleter {
    void operator()(HookDirectStream* p) const noexcept;
};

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
inline constexpr std::array<WordRange, 7> kPassRanges{{
    {0xA000, 0xA001}, ///< DB_RENDER_CONTROL
    {0xA002, 0xA003}, ///< DB_DEPTH_VIEW
    {0xA005, 0xA006}, ///< DB_HTILE_DATA_BASE
    {0xA010, 0xA019}, ///< DB_Z_INFO..DB_DEPTH_SLICE
    {0xA08E, 0xA090}, ///< CB_TARGET_MASK, CB_SHADER_MASK
    {0xA202, 0xA203}, ///< CB_COLOR_CONTROL
    {0xA318, 0xA390}, ///< CB_COLOR0_BASE..CB_COLOR7_*: targets and their views
}};

inline constexpr u32 kPassBitsBase = 0xA000u;
inline constexpr u32 kPassBitsWords = 15u; // covers [0xA000, 0xA3C0)
inline constexpr u32 kPassBitsEnd = kPassBitsBase + kPassBitsWords * 64u;

consteval std::array<u64, kPassBitsWords> BuildPassRangeBits() {
    std::array<u64, kPassBitsWords> bits{};
    for (const WordRange& range : kPassRanges) {
        if (range.first < kPassBitsBase || range.last > kPassBitsEnd || range.first >= range.last) {
            throw "kPassRanges out of kPassRangeBits bounds";
        }
        for (u32 w = range.first; w < range.last; ++w) {
            const u32 rel = w - kPassBitsBase;
            bits[rel / 64u] |= u64{1} << (rel % 64u);
        }
    }
    return bits;
}
inline constexpr std::array<u64, kPassBitsWords> kPassRangeBits = BuildPassRangeBits();

[[nodiscard]] inline bool SpanFastEnabled() noexcept {
    static const bool on = !::bb_env_off("BB_GAME_VK_DIRECT_SPAN_FAST");
    return on;
}

[[nodiscard]] constexpr bool InPassRangeFast(u32 word) noexcept {
    const u32 rel = word - kPassBitsBase;
    if (rel >= kPassBitsWords * 64u) {
        return false;
    }
    return (kPassRangeBits[rel >> 6] & (u64{1} << (rel & 63u))) != 0u;
}

template <typename F>
[[nodiscard]] inline bool ForEachPassWordInSpan(u32 index, u32 count, F&& fn) noexcept {
    if (count == 0u) {
        return false;
    }
    const u64 start64 = index;
    const u64 end64 = start64 + count;
    if (end64 <= kPassBitsBase || start64 >= kPassBitsEnd) {
        return false;
    }
    const u32 lo = static_cast<u32>(std::max<u64>(start64, kPassBitsBase));
    const u32 hi = static_cast<u32>(std::min<u64>(end64, kPassBitsEnd));
    const u32 rel_lo = lo - kPassBitsBase;
    const u32 rel_hi = hi - kPassBitsBase;
    const u32 w_first = rel_lo >> 6;
    const u32 w_last = (rel_hi - 1u) >> 6;
    for (u32 w = w_first; w <= w_last; ++w) {
        u64 mask = kPassRangeBits[w];
        if (w == w_first) {
            mask &= ~0ull << (rel_lo & 63u);
        }
        if (w == w_last && (rel_hi & 63u) != 0u) {
            mask &= (u64{1} << (rel_hi & 63u)) - 1u;
        }
        while (mask != 0u) {
            const u32 bit = static_cast<u32>(std::countr_zero(mask));
            mask &= mask - 1u;
            const u32 word = kPassBitsBase + (w << 6) + bit;
            if (fn(word, word - index)) {
                return true;
            }
        }
    }
    return false;
}

inline bool InPassRange(u32 word) noexcept {
    if (SpanFastEnabled()) {
        return InPassRangeFast(word);
    }
    for (const WordRange& range : kPassRanges) {
        if (word >= range.first && word < range.last) {
            return true;
        }
    }
    return false;
}

/// The exact number of register words kPassRanges covers, range after range (the same packing a
/// span's pass snapshot uses).
[[nodiscard]] constexpr u32 PassRangeWordCount() noexcept {
    u32 total = 0;
    for (const WordRange& range : kPassRanges) {
        total += range.last - range.first;
    }
    return total;
}
inline constexpr u32 kPassRangeWordCount = PassRangeWordCount();

/// Copies the pass-range words of `regs` into `dst`, range after range (kPassRangeWordCount
/// words). Never hardcode the offsets: kPassRanges is the single list.
inline void CopyPassRangeWords(const Gcn::Regs& regs, u32* dst) noexcept {
    u32 slot = 0;
    for (const WordRange& range : kPassRanges) {
        for (u32 word = range.first; word < range.last; ++word) {
            dst[slot++] = regs.reg_array[word];
        }
    }
}

/// Whether `expected` holds exactly the pass-range words of `regs`.
inline bool MatchesPassRangeWords(const Gcn::Regs& regs, const u32* expected,
                                  bool allow_tmask_in_pass = false,
                                  bool allow_smask_in_pass = false,
                                  bool allow_db_ctl_filter = false) noexcept {
    if (expected == nullptr) {
        return false;
    }
    u32 slot = 0;
    for (const WordRange& range : kPassRanges) {
        for (u32 word = range.first; word < range.last; ++word) {
            const u32 exp = expected[slot++];
            if (word == 0xA08E && allow_tmask_in_pass) {
                continue;
            }
            if (word == 0xA08F && allow_smask_in_pass) {
                continue;
            }
            const u32 live = regs.reg_array[word];
            if (live != exp) {
                if (word == 0xA000 && allow_db_ctl_filter &&
                    ((exp & 0x21Cu) == (live & 0x21Cu)) && ((live & 0x3u & ~exp) == 0u)) {
                    continue;
                }
                return false;
            }
        }
    }
    return true;
}

/// Whether an EVENT_WRITE is one the command processor ignores (cp_graphics.cpp's EVENT_WRITE:
/// a streamout flush, or anything that is not an occlusion ZPASS_DONE / pixel statistics dump).
/// Such a packet changes no state a continuing secondary carries.
inline bool IsNonOcclusionEventWrite(const u32* body, u32 body_words) noexcept {
    if (body == nullptr || body_words < 1) {
        return false;
    }
    const auto event = BbCp::EventWrite::From(body, body_words);
    return event.Type() == BbCp::EventWrite::SoVgtStreamoutFlush ||
           event.Index() != BbCp::EventWrite::IndexZpassDone ||
           (event.Type() != BbCp::EventWrite::PixelPipeStatDump &&
            event.Type() != BbCp::EventWrite::ZpassDone);
}

/// Decodes a ZPASS_DONE / PIXEL_PIPE_STAT_DUMP occlusion EVENT_WRITE and extracts its target VA.
[[nodiscard]] inline bool IsOcclusionEventWrite(const u32* body, u32 body_words,
                                                u64* out_address = nullptr) noexcept {
    if (body == nullptr || body_words < 3 || IsNonOcclusionEventWrite(body, body_words)) {
        return false;
    }
    const auto event = BbCp::EventWrite::From(body, body_words);
    if (event.Address() == 0) {
        return false;
    }
    if (out_address != nullptr) {
        *out_address = event.Address();
    }
    return true;
}

/// DRAW_INDEX_OFFSET_2's index offset: the second body word (VGT_DMA_MAX_SIZE is the first).
/// The draw reads its indices at `index_base + offset * index_size`. A body shorter than two
/// words names no offset of its own (the ordinary path reads body[1] regardless, so the two
/// disagree on a truncated packet); the recorder returns 0 instead of reading past the body it
/// was handed, which no packet of the game's stream has needed.
inline u32 DrawIndexOffset2Offset(const u32* body, u32 body_words) noexcept {
    return body_words >= 2 ? body[1] : 0;
}

/// Whether a DMA_DATA packet targets the dummy register 0x3022C that cp_graphics.cpp,
/// cp_compute.cpp, and gnm_state.cpp ignore (no memory copy, no draw-pipe drain, no state
/// change).
inline bool IsNoOpDmaData(const u32* body, u32 body_words) noexcept {
    if (body == nullptr || body_words < 6) {
        return false;
    }
    return BbCp::DmaData::From(body, body_words).DstLow() == 0x3022C;
}

/// Whether the packet changes state a continuing secondary may not carry. Draw packets and
/// plain register writes outside the pass ranges are the ones a span can contain.
inline bool BreaksSpan(BbCp::Op op, const u32* body, u32 body_words,
                       bool allow_occlusion_in_span = false,
                       bool allow_indirect_in_span = false) noexcept {
    switch (op) {
    case BbCp::Op::Nop:
        // A NOP with the patched-flip payload is a frame boundary; plain padding and the other
        // markers are inert. `body_words` may be zero for a bare NOP header.
        return body_words >= 1 && body[0] == BbCp::NopPayload::PatchedFlip;
    case BbCp::Op::DrawIndex2:
    case BbCp::Op::DrawIndexOffset2:
    case BbCp::Op::DrawIndexAuto:
        return false;
    case BbCp::Op::SetBase:
        return !(allow_indirect_in_span && body != nullptr && body_words >= 3 &&
                 (body[0] & 0xFu) == 1u);
    case BbCp::Op::DrawIndirect:
    case BbCp::Op::DrawIndirectMulti:
    case BbCp::Op::DrawIndexIndirect:
    case BbCp::Op::DrawIndexIndirectMulti:
    case BbCp::Op::DrawIndexIndirectCountMulti:
        return !allow_indirect_in_span;
    case BbCp::Op::IndexType:
    case BbCp::Op::NumInstances:
    case BbCp::Op::IndexBufferSize:
        return false;
    case BbCp::Op::IndexBase:
        return false;
    case BbCp::Op::ContextControl:
    case BbCp::Op::AcquireMem:
    case BbCp::Op::PfpSyncMe:
        // The command processor only applies these to its registers (a cache flush for
        // ACQUIRE_MEM, EOP sync for PFP_SYNC_ME): no work a secondary would have to carry.
        return false;
    case BbCp::Op::EventWrite:
        if (IsNonOcclusionEventWrite(body, body_words)) {
            return false;
        }
        return !(allow_occlusion_in_span && IsOcclusionEventWrite(body, body_words));
    case BbCp::Op::DmaData:
        return !IsNoOpDmaData(body, body_words);
    case BbCp::Op::SetConfigReg:
    case BbCp::Op::SetContextReg:
    case BbCp::Op::SetUconfigReg:
    case BbCp::Op::SetShReg: {
        if (body == nullptr || body_words < 1) {
            return op == BbCp::Op::SetShReg; // an SH write with no offset is a compute bank write
        }
        const u32 sh_off = body[0] & 0xFFFF;
        const u32 count = body_words - 1;
        if (op == BbCp::Op::SetShReg &&
            (sh_off >= 0x200 || sh_off + count > 0x200)) {
            // COMPUTE_* starts at SH offset 0x200 (cp_graphics.cpp's ComputeShOffset): a graphics
            // span cannot inherit it, and a write that starts below the boundary but reaches into
            // the compute bank carries it too.
            return true;
        }
        const u32 bank = op == BbCp::Op::SetConfigReg   ? BbCp::Bank::Config
                         : op == BbCp::Op::SetContextReg ? BbCp::Bank::Context
                         : op == BbCp::Op::SetShReg     ? BbCp::Bank::Sh
                                                        : BbCp::Bank::Uconfig;
        const u32 index = bank + sh_off;
        if (SpanFastEnabled()) {
            return ForEachPassWordInSpan(index, count, [](u32, u32) noexcept { return true; });
        }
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
/// the start address alone does not name the packets the recorder walked. An affine polynomial
/// hash mod 2^64, exposed as a step so the recorder can fold each walked packet in while the
/// guest still owns it: a rollover overwrite after publication must not change what the recorded
/// span hashed. `H' = H * kPacketHashMult + Mix(word)` makes four dwords four independent
/// multiplies (see HashPacketDwordsStep), so a long run does not serialize on one dependency
/// chain like the old FNV-1a loop did.
inline constexpr u64 kPacketHashInit = 0xCBF29CE484222325ull;
inline constexpr u64 kPacketHashMult = 0xBF58476D1CE4E5B9ull;
inline constexpr u64 kPacketHashMult2 = kPacketHashMult * kPacketHashMult;
inline constexpr u64 kPacketHashMult3 = kPacketHashMult2 * kPacketHashMult;
inline constexpr u64 kPacketHashMult4 = kPacketHashMult2 * kPacketHashMult2;

/// The per-dword mixer (a bijective 64-bit sequence mixer of the dword's zero-extended value).
inline u64 MixPacketDword(u32 w) noexcept {
    const u64 x = u64(w) * 0x9E3779B97F4A7C15ull + 0x517CC1B727220A95ull;
    return x ^ (x >> 32);
}

/// Folds `count` dwords into an affine state: stepping word by word and stepping the same words
/// four at a time produce bit-identical results (mod 2^64), but the four-dword step's four
/// mixers are independent, so the ALU pipelines overlap them instead of waiting on one chain.
inline u64 HashPacketDwordsStep(u64 hash, const u32* words, u32 count) noexcept {
    if (count == 0) {
        return hash;
    }
    while (count >= 4) {
        const u64 m0 = MixPacketDword(words[0]);
        const u64 m1 = MixPacketDword(words[1]);
        const u64 m2 = MixPacketDword(words[2]);
        const u64 m3 = MixPacketDword(words[3]);
        hash = hash * kPacketHashMult4 + m0 * kPacketHashMult3 + m1 * kPacketHashMult2 +
               m2 * kPacketHashMult + m3;
        words += 4;
        count -= 4;
    }
    while (count != 0) {
        hash = hash * kPacketHashMult + MixPacketDword(*words++);
        --count;
    }
    return hash;
}

inline u64 HashPacketDwords(const u32* words, u32 count) noexcept {
    if (words == nullptr || count == 0) {
        return 0;
    }
    return HashPacketDwordsStep(kPacketHashInit, words, count);
}

/// Whether a context register write moves a target hint the skipped-span replay must emit even
/// when it does not track the draw-preparation checksum: DB_Z_INFO and the colour-target base /
/// cmask words (cp_graphics.cpp's DbZInfo, CbColor0Base, CbColor0Cmask/stride). constexpr: the
/// command processor's copy of these constants is pinned with static_assert in cp_graphics.cpp.
[[nodiscard]] constexpr bool IsTargetHintReg(u32 word) noexcept {
    if (word == 0xA010) {
        return true;
    }
    if (word >= 0xA318 && word < 0xA390) {
        const u32 offset = word - 0xA318;
        return offset % 0xF == 0 || offset % 0xF == 7;
    }
    return false;
}

/// Captures CB/DB NOP extent hint trailing a `SetContextReg` packet identically to
/// `CommandProcessor::SetContextRegHints` / `ZeroCpAssembler::CaptureContextRegHints`.
inline bool CapturePacketExtentHint(const u32* body, u32 body_words, u32 max_rem_dwords,
                                    BbCp::ZeroCp::SpanZeroCpExtentHint& out) noexcept {
    if (body == nullptr || body_words < 1) {
        return false;
    }
    constexpr u32 kNopHintHeader = 0xC0001000u;
    constexpr u32 kCbColor0BaseReg = 0xA318u;
    constexpr u32 kCbColor0CmaskReg = 0xA31Fu;
    constexpr u32 kCbColorStride = 15u;
    constexpr u32 kDbZInfoReg = 0xA010u;
    const u32 reg = BbCp::Bank::Context + (body[0] & 0xFFFFu);
    const u32* values = body + 1u;
    const u32 count_field = body_words - 1u;
    if (reg >= kCbColor0BaseReg && reg < kCbColor0BaseReg + 8u * kCbColorStride &&
        (reg - kCbColor0BaseReg) % kCbColorStride == 0u) {
        const auto target = static_cast<u8>((reg - kCbColor0BaseReg) / kCbColorStride);
        if (count_field == 0x0Eu || count_field == 0x0Du || count_field == 0x0Bu) {
            if (2u + count_field + 1u < max_rem_dwords && values[count_field] == kNopHintHeader) {
                out = {target, 0u, 0u, values[count_field + 1u]};
                return true;
            }
            return false;
        }
        out = {target, 0u, 0u, 0u};
        return true;
    }
    if (reg >= kCbColor0CmaskReg && reg < kCbColor0CmaskReg + 8u * kCbColorStride &&
        (reg - kCbColor0CmaskReg) % kCbColorStride == 0u) {
        const auto target = static_cast<u8>((reg - kCbColor0CmaskReg) / kCbColorStride);
        if (count_field == 0x04u && 2u + count_field + 1u < max_rem_dwords &&
            values[count_field] == kNopHintHeader) {
            out = {target, 0u, 0u, values[count_field + 1u]};
            return true;
        }
        return false;
    }
    if (reg == kDbZInfoReg) {
        if (count_field == 8u) {
            if (2u + 21u < max_rem_dwords && values[20] == kNopHintHeader) {
                out = {0u, 1u, 0u, values[21]};
                return true;
            }
            return false;
        }
        out = {0u, 1u, 0u, 0u};
        return true;
    }
    return false;
}

/// How a walker sees the next word of a DCB.
enum class PacketClass : u8 {
    Filler,  ///< one padding dword (type 2)
    Packet,  ///< a type-3 packet with `body_words` body dwords, fully inside the window
    Invalid, ///< type 0 or type 1: cp_graphics.cpp executes only type-2 filler and type-3 packets
    Stop,    ///< window exhausted, or a type-3 packet not yet written up to `stop`
};

/// Classifies the packet at `at` without reading past `stop`: a type-3 packet needs its whole
/// body. Type 0/1 words are not registers on the PS4's CIK-era command processor: it knows only
/// type-2 filler and type-3 packets, so a walker that consumed them as writes would drift off
/// the packet boundaries.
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
    return PacketClass::Invalid;
}

/// One guest DCB's walk state: the register shadow it built, the words seen written since, and
/// where its walk stopped. The fields belong to the stream, not to the thread, so a second DCB
/// cannot reset this one's cursor or shadow.
/// Compact 224-byte bitmask (28 x u64) tracking known registers across the 27 active 64-dword
/// PM4 subpages (plus sink page 0, which never retains known bits).
struct CompactKnownMask {
    std::array<u64, Gcn::kCompactNumSubPages> pages{};
    static inline constexpr u64 kZeroPage = 0ull;

    constexpr void fill(u64 val) noexcept {
        pages[0] = 0ull;
        for (size_t i = 1; i < pages.size(); ++i) {
            pages[i] = val;
        }
    }

    /// PM4 subpage index `pm4_word / 64` -> reference to compact page word (sink resets to 0).
    [[gnu::always_inline]] constexpr u64& operator[](size_t pm4_page) noexcept {
        const u32 c_page = pm4_page < Gcn::kNumSubPages
                               ? u32(Gcn::kSubPageBase[pm4_page] >> Gcn::kSubPageShift)
                               : 0u;
        if (c_page == 0u) {
            pages[0] = 0ull;
        }
        return pages[c_page];
    }

    [[gnu::always_inline]] constexpr const u64& operator[](size_t pm4_page) const noexcept {
        const u32 c_page = pm4_page < Gcn::kNumSubPages
                               ? u32(Gcn::kSubPageBase[pm4_page] >> Gcn::kSubPageShift)
                               : 0u;
        return c_page != 0u ? pages[c_page] : kZeroPage;
    }

    [[gnu::always_inline]] [[nodiscard]] constexpr bool Has(u32 pm4_word) const noexcept {
        const u32 c_idx = Gcn::CompactRegIndex(pm4_word);
        return c_idx >= Gcn::kCompactShGfxBase &&
               (pages[c_idx >> 6] & (u64{1} << (c_idx & 63u))) != 0u;
    }

    /// Marks `pm4_word` known if it maps to an active subpage and returns whether it was ALREADY known.
    [[gnu::always_inline]] constexpr bool TestAndSet(u32 pm4_word) noexcept {
        const u32 c_idx = Gcn::CompactRegIndex(pm4_word);
        if (c_idx < Gcn::kCompactShGfxBase) {
            return false;
        }
        const u64 mask = u64{1} << (c_idx & 63u);
        u64& w = pages[c_idx >> 6];
        const bool was = (w & mask) != 0u;
        w |= mask;
        return was;
    }
};

consteval std::array<u64, 15> BuildDynamicStateKnownPages() {
    std::array<u64, 15> m{};
    const auto add_range = [&](u32 first, u32 count) {
        for (u32 w = first; w < first + count; ++w) {
            const u32 rel = w - 0xA000u;
            m[rel >> 6] |= u64{1} << (rel & 63u);
        }
    };
    add_range(0xA000, 1);
    add_range(0xA008, 2);
    add_range(0xA00C, 2);
    add_range(0xA080, 3);
    add_range(0xA090, 2);
    add_range(0xA094, 0x40);
    add_range(0xA105, 4);
    add_range(0xA10B, 3);
    add_range(0xA10F, 0x60);
    add_range(0xA200, 1);
    add_range(0xA202, 5);
    add_range(0xA282, 1);
    add_range(0xA292, 1);
    add_range(0xA2A5, 1);
    add_range(0xA2DF, 5);
    return m;
}
inline constexpr std::array<u64, 15> kDynamicStateKnownPages = BuildDynamicStateKnownPages();

[[nodiscard]] inline bool DynamicStateKnown(const CompactKnownMask& known,
                                            u32 known_words) noexcept {
    if (known_words < 0xA2E4u) {
        return false;
    }
    constexpr u32 kCtxFirstPage = Gcn::kCompactCtxBase >> Gcn::kSubPageShift; // 9
    for (u32 i = 0; i < 12; ++i) {
        const u64 req = kDynamicStateKnownPages[i];
        if ((known.pages[kCtxFirstPage + i] & req) != req) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline bool DrawStateKnown(const CompactKnownMask& known, u32 known_words,
                                         bool indexed) noexcept {
    if (known_words <= 0xC24Du) {
        return false;
    }
    if (!known.Has(0xA102u) || !known.Has(0xC24Du)) {
        return false;
    }
    if (indexed && (!known.Has(0xA1F9u) || !known.Has(0xA1FAu) || !known.Has(0xA29Fu))) {
        return false;
    }
    return true;
}

namespace Detail {
[[nodiscard]] inline std::span<const u64> ExpandCompactKnownForStatics(
    const CompactKnownMask& written) noexcept {
    struct Scratch {
        std::unique_ptr<u64[]> words;
        u64* Get() {
            if (!words) {
                words = std::make_unique<u64[]>(Gcn::kNumSubPages);
            }
            return words.get();
        }
    };
    static thread_local Scratch tls_scratch; // 8 bytes in PT_TLS
    u64* const dst = tls_scratch.Get();
    for (u32 c_page = 1; c_page < Gcn::kCompactNumSubPages; ++c_page) {
        const u32 pm4_page = Gcn::kCompactPageToPm4Base[c_page] >> Gcn::kSubPageShift;
        dst[pm4_page] = written.pages[c_page];
    }
    return std::span<const u64>{dst, Gcn::kNumSubPages};
}
} // namespace Detail

[[nodiscard]] inline bool SnapshotMatchesWrittenStatics(
    const PipelineRegSnapshot& snap, const Gcn::Regs& shadow, const CompactKnownMask& written,
    u32 written_words, bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled()) noexcept {
    if (GameVkHotpathOptEnabled()) [[likely]] {
        return SnapshotMatchesWrittenStaticsCompact(snap, shadow, written.pages, written_words,
                                                    mask_statics, statics_ext);
    }
    return SnapshotMatchesWrittenStatics(snap, shadow, Detail::ExpandCompactKnownForStatics(written),
                                         written_words, mask_statics, statics_ext);
}

[[nodiscard]] inline StaticsMismatchKind DiagnoseSnapshotStaticsMismatch(
    const PipelineRegSnapshot& snap, const Gcn::Regs& shadow, const CompactKnownMask& written,
    u32 written_words, bool mask_statics = StaticsMaskEnabled(),
    bool statics_ext = StaticsExtEnabled()) noexcept {
    if (GameVkHotpathOptEnabled()) [[likely]] {
        return DiagnoseSnapshotStaticsMismatchCompact(snap, shadow, written.pages, written_words,
                                                      mask_statics, statics_ext);
    }
    return DiagnoseSnapshotStaticsMismatch(
        snap, shadow, Detail::ExpandCompactKnownForStatics(written), written_words, mask_statics,
        statics_ext);
}

struct StreamElidedTracker;

struct DcbStream {
    Gcn::Regs shadow{};
    CompactKnownMask known{};
    /// 112-bit dirty mask of 64-byte cache lines modified in `shadow` since defaults.
    std::array<u64, 2> dirty_lines{~0ull, ~0ull};
    bool dirty_lines_tracked = false;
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
    /// Bumped whenever something the template seed and its hashes depend on actually changed:
    /// a snapshot-range word took another value or became known, a program address moved, or
    /// the stream's known/written bookkeeping was reset. A draw that finds it unchanged reuses
    /// the last seeded register file, its pipeline and its hashes instead of re-running Path B.
    u64 seed_version = 0;
    /// Bumped only when a register read by EffectivePassScale (RT/DB targets, CB_TARGET_MASK,
    /// CB_COLOR_CONTROL, PA_CL_CLIP_CNTL, PA_CL_VTE_CNTL, PA_CL_VPORT_0, or ClearState/Reset) changes.
    u64 pass_scale_version = 0;
    /// Granular versions for BB_GAME_VK_DIRECT_DRAW_CACHE:
    /// `static_regs_version` bumps only when a static pipeline register word/bit changes or becomes
    /// newly known (NOT on program switches or purely dynamic state like cull/depth/stencil/scissor).
    /// `non_program_static_version` bumps only on static pipeline register changes outside shader
    /// setters (`setVsShader`/`setPsShader`), so alternating shaders inside a pass keeps it stable.
    /// `dynamic_version` bumps when any snapshot-range dynamic register changes or becomes known.
    u64 static_regs_version = 0;
    u64 non_program_static_version = 0;
    u64 dynamic_version = 0;
    /// Bit 0: VS shader-owned static reg manually overridden outside setVsShader;
    /// Bit 1: PS shader-owned static reg manually overridden outside setPsShader.
    u8 shader_reg_override_mask = 0;
    /// Per-draw dirty bitmasks accumulated since the last draw consumed this stream.
    u32 dirty_flags = DirtyFlags::kAll;
    u16 dirty_vs_ud_slots = 0xFFFFu;
    u16 dirty_ps_ud_slots = 0xFFFFu;
    /// A process-wide unique id: the table may evict a stream and allocate another at the same
    /// address, and a seed cache that only compares pointers would then accept a stale seed.
    u64 serial = 0;
    /// R2 (BB_GAME_VK_DIRECT_HOOK_DIRECT): per-stream direct-hook state; null when off.
    std::unique_ptr<HookDirectStream, HookDirectStreamDeleter> hook_direct{};
    bool predicated = false;
    u32 last_hook_id = 0;
    u64 indirect_args_addr = 0;
    bool has_indirect_args_addr = false;
    u32 ib_declared_indices = 0;
    /// Most recent PA_CL_CLIP_CNTL.clip_space (0xA204 bit 19) written in this stream.
    u8 last_clip_space = 0;
    bool has_clip_space = false;
    /// Bug #2 (`BB_HOOK_DIRECT_DEDUP_DRAW`): range of the last draw observed by `ObserveDcbDraw`
    /// in this DCB so a synchronous/adjacent `ObserveImportedDraw` for the same draw is dropped in O(1).
    u64 last_draw_begin = 0;
    u64 last_draw_pkt_addr = 0;
    u64 last_draw_end_inclusive = 0;
    u32 last_draw_count = 0;
    u8 last_draw_op = 0;
    bool last_draw_valid = false;

    void ClearLastDrawDedup() noexcept { last_draw_valid = false; }

    void MarkDirtyCompactLines(u32 c_idx, u32 count = 1u) noexcept {
        if (count == 0u || c_idx >= Gcn::Regs::CompactNumWords) {
            return;
        }
        const u32 last = std::min(c_idx + count, Gcn::Regs::CompactNumWords) - 1u;
        for (u32 line = c_idx >> 4; line <= (last >> 4); ++line) {
            dirty_lines[line >> 6] |= (1ull << (line & 63u));
        }
    }

    void MarkDirtyPm4Range(u32 pm4_word, u32 count = 1u) noexcept {
        if (count == 0u || pm4_word >= Gcn::Regs::NumRegs) {
            return;
        }
        u32 rem = std::min(count, Gcn::Regs::NumRegs - pm4_word);
        u32 cur = pm4_word;
        while (rem != 0u) {
            const u32 sub_off = cur & Gcn::kSubPageMask;
            const u32 chunk = std::min(rem, Gcn::kSubPageWords - sub_off);
            const u32 c_base = Gcn::kSubPageBase[cur >> Gcn::kSubPageShift];
            if (c_base >= Gcn::kCompactShGfxBase) {
                MarkDirtyCompactLines(c_base + sub_off, chunk);
            }
            cur += chunk;
            rem -= chunk;
        }
    }

    void ResetShadowToDefaults() noexcept {
        if (!dirty_lines_tracked) {
            shadow.SetDefaults();
            dirty_lines = {0ull, 0ull};
            return;
        }
        const u32* const def = Gcn::DefaultRegs().CompactData();
        u32* const dst = shadow.CompactData();
        for (u32 w = 0; w < 2u; ++w) {
            u64 bits = dirty_lines[w];
            if (w == 1u) {
                bits &= (1ull << (Gcn::kCompactNumLines - 64u)) - 1ull;
            }
            while (bits != 0ull) {
                const u32 bit = static_cast<u32>(std::countr_zero(bits));
                bits &= bits - 1ull;
                const u32 line = (w << 6) + bit;
                std::memcpy(dst + line * Gcn::kCompactLineWords,
                            def + line * Gcn::kCompactLineWords,
                            Gcn::kCompactLineWords * sizeof(u32));
            }
        }
        dirty_lines = {0ull, 0ull};
    }

    void CloneShadowFrom(const DcbStream& src) noexcept {
        if (!src.dirty_lines_tracked) {
            shadow = src.shadow;
            dirty_lines = {~0ull, ~0ull};
            dirty_lines_tracked = false;
            return;
        }
        if (!dirty_lines_tracked) {
            shadow.SetDefaults();
            dirty_lines = {0ull, 0ull};
            dirty_lines_tracked = true;
        }
        const u32* const def = Gcn::DefaultRegs().CompactData();
        const u32* const from = src.shadow.CompactData();
        u32* const dst = shadow.CompactData();
        for (u32 w = 0; w < 2u; ++w) {
            const u64 valid_mask =
                (w == 1u) ? ((1ull << (Gcn::kCompactNumLines - 64u)) - 1ull) : ~0ull;
            u64 copy_bits = src.dirty_lines[w] & valid_mask;
            while (copy_bits != 0ull) {
                const u32 bit = static_cast<u32>(std::countr_zero(copy_bits));
                copy_bits &= copy_bits - 1ull;
                const u32 line = (w << 6) + bit;
                std::memcpy(dst + line * Gcn::kCompactLineWords,
                            from + line * Gcn::kCompactLineWords,
                            Gcn::kCompactLineWords * sizeof(u32));
            }
            u64 clear_bits = (dirty_lines[w] & ~src.dirty_lines[w]) & valid_mask;
            while (clear_bits != 0ull) {
                const u32 bit = static_cast<u32>(std::countr_zero(clear_bits));
                clear_bits &= clear_bits - 1ull;
                const u32 line = (w << 6) + bit;
                std::memcpy(dst + line * Gcn::kCompactLineWords,
                            def + line * Gcn::kCompactLineWords,
                            Gcn::kCompactLineWords * sizeof(u32));
            }
        }
        dirty_lines = src.dirty_lines;
    }

    /// BB_GAME_VK_DIRECT_RANGE_SKIP: contiguous non-breaking setup packets seen since the last
    /// span/barrier, ready to be absorbed into the next span's start_addr so bb:GpuComm skips
    /// FastPackets over the preamble too.
    struct Preamble {
        u64 start_addr = 0;
        u64 end_addr = 0;
        u64 hash = 0;
        u32 dwords = 0;
        u32 first_word = 0;
        std::vector<std::pair<u32, u32>> writes{};
        bool has_index_base = false;
        u64 index_base = 0;
        bool has_index_type = false;
        u32 index_type = 0;
        bool has_num_instances = false;
        u32 num_instances = 1;
        bool has_target_hint_reg = false;
        bool explicit_vgt_dma_base_hi = false;
        bool has_strmout_flush = false;
        bool has_indirect_args = false;
        u64 indirect_args = 0;
        std::vector<BbCp::ZeroCp::SpanZeroCpExtentHint> extents{};
        std::vector<u64> occlusion_events{};

        void Clear() noexcept {
            start_addr = 0;
            end_addr = 0;
            hash = 0;
            dwords = 0;
            first_word = 0;
            writes.clear();
            extents.clear();
            occlusion_events.clear();
            has_index_base = false;
            index_base = 0;
            has_index_type = false;
            index_type = 0;
            has_num_instances = false;
            num_instances = 1;
            has_target_hint_reg = false;
            explicit_vgt_dma_base_hi = false;
            has_strmout_flush = false;
            has_indirect_args = false;
            indirect_args = 0;
        }
    } preamble{};

    void ClearDirty() noexcept {
        dirty_flags = DirtyFlags::kNone;
        dirty_vs_ud_slots = 0u;
        dirty_ps_ud_slots = 0u;
    }
    void MarkAllDirty() noexcept {
        dirty_flags = DirtyFlags::kAll;
        dirty_vs_ud_slots = 0xFFFFu;
        dirty_ps_ud_slots = 0xFFFFu;
    }

    void MarkKnown(u32 word, u32 count, std::vector<u32>* written = nullptr,
                   bool caller_tracks_static_dirty = false,
                   bool dynamic_tmask_active = false,
                   bool db_ctl_keeps_pass = false) noexcept {
        if (count == 0 || word >= Gcn::Regs::NumRegs) {
            return;
        }
        const u32 last = std::min(word + count, Gcn::Regs::NumRegs) - 1;
        MarkDirtyPm4Range(word, last - word + 1u);
        if (RegTableFastEnabled()) {
            for (u32 bit = word; bit <= last; ++bit) {
                if (Gcn::CompactRegIndex(bit) < Gcn::kCompactShGfxBase) {
                    continue;
                }
                const bool was_known = known.TestAndSet(bit);
                const RegDirtyInfo info = kRegDirtyInfoTable[bit];
                u32 d = info.dirty_flags;
                if (info.InSnapshot()) {
                    if (info.HasStaticMask() && was_known && caller_tracks_static_dirty) {
                        d = (d & ~DirtyFlags::kStaticRegs) | DirtyFlags::kDynamicRegs;
                    } else if (bit == 0xA08Eu && dynamic_tmask_active) {
                        d = (d & ~(DirtyFlags::kStaticRegs | DirtyFlags::kPassTargets)) |
                            DirtyFlags::kDynamicRegs;
                    } else if (bit == 0xA000u && db_ctl_keeps_pass) {
                        d &= ~DirtyFlags::kPassTargets;
                    }
                }
                dirty_flags |= d;
                if (info.IsVsUd()) {
                    dirty_vs_ud_slots |= u16(1u << info.ud_slot);
                } else if (info.IsPsUd()) {
                    dirty_ps_ud_slots |= u16(1u << info.ud_slot);
                }
                if (!was_known && info.InSnapshot()) {
                    written_snapshot_words.push_back(bit);
                    ++seed_version;
                    ++pass_scale_version;
                    const bool is_static = info.HasStaticMask() && StaticSeedWordMask(bit) != 0 &&
                                           (!dynamic_tmask_active || bit != 0xA08Eu);
                    if (is_static) {
                        ++static_regs_version;
                        ++non_program_static_version;
                    } else {
                        ++dynamic_version;
                    }
                    if (bit == 0xC242u && DynamicTopologyEnabled()) {
                        ++dynamic_version;
                    }
                }
                if (written != nullptr) {
                    written->push_back(bit);
                }
            }
            return;
        }
        for (u32 bit = word; bit <= last; ++bit) {
            if (Gcn::CompactRegIndex(bit) < Gcn::kCompactShGfxBase) {
                continue;
            }
            const bool was_known = known.TestAndSet(bit);
            const RegDirtyInfo info = kRegDirtyInfoTable[bit];
            u32 d = info.dirty_flags;
            if (info.InSnapshot()) {
                if (info.HasStaticMask() && was_known && caller_tracks_static_dirty) {
                    d = (d & ~DirtyFlags::kStaticRegs) | DirtyFlags::kDynamicRegs;
                } else if (bit == 0xA08Eu && dynamic_tmask_active) {
                    d = (d & ~(DirtyFlags::kStaticRegs | DirtyFlags::kPassTargets)) |
                        DirtyFlags::kDynamicRegs;
                } else if (bit == 0xA000u && db_ctl_keeps_pass) {
                    d &= ~DirtyFlags::kPassTargets;
                }
            }
            dirty_flags |= d;
            if (info.IsVsUd()) {
                dirty_vs_ud_slots |= u16(1u << info.ud_slot);
            } else if (info.IsPsUd()) {
                dirty_ps_ud_slots |= u16(1u << info.ud_slot);
            }
            if (!was_known && info.InSnapshot()) {
                written_snapshot_words.push_back(bit);
                // The first write of a word makes SnapshotMatchesWrittenStatics compare it
                // from now on, and it moves the seed from the template's value to the shadow's
                // even when the written value equals the default: invalidate the seed.
                ++seed_version;
                ++pass_scale_version;
                const bool is_static = StaticSeedWordMask(bit) != 0 &&
                                       (!dynamic_tmask_active || bit != 0xA08Eu);
                if (is_static) {
                    ++static_regs_version;
                    ++non_program_static_version;
                } else {
                    ++dynamic_version;
                }
                if (bit == 0xC242u && DynamicTopologyEnabled()) {
                    ++dynamic_version;
                }
            }
            if (written != nullptr) {
                written->push_back(bit);
            }
        }
    }
    void MarkAllKnown() noexcept {
        known.fill(~0ull);
        MarkAllDirty();
    }
    [[nodiscard]] bool Has(u32 word) const noexcept {
        return known.Has(word);
    }
    [[nodiscard]] bool RangeKnown(u32 first, u32 count) const noexcept {
        for (u32 word = first; word < first + count; ++word) {
            if (!Has(word)) {
                return false;
            }
        }
        return true;
    }
    std::unique_ptr<StreamElidedTracker> elided_tracker{};
};

/// DB_RENDER_CONTROL bits 0..3 (depth_clear_enable, stencil_clear_enable, depth_copy,
/// stencil_copy; gpu/gcn/regs_gfx7.inc): the only bits that alter a dynamic-rendering instance's
/// attachments or clear ops. Compress/decompress/resummarize bits do not, so a write that keeps
/// these four bits may stay inside a span.
inline constexpr u32 kDbRenderControlPassMask = 0xFu;

/// BB_PASS_DB_CTL_FILTER: the DB_RENDER_CONTROL bits whose *rise* or change needs a new span.
/// Bits 0..1 clear the depth/stencil when a pass begins; a clear bit falling (1 -> 0) after the
/// clear was consumed changes nothing. Bits 2..4 (copies, resummarize) and 9 (decompress) select
/// another operation entirely, so any change still ends the span. Bits 5..8 (compress-disable,
/// copy_centroid, copy_sample) do not alter the pass instance and the default filter already
/// ignores them; the copy bits 2..3 carry their own options.
inline constexpr u32 kDbRenderControlClearMask = 0x3u;
inline constexpr u32 kDbRenderControlOpMask = 0x21Cu;

/// BB_PASS_DB_CTL_FILTER: whether a DB_RENDER_CONTROL write keeps the pass the open span carries.
/// A clear bit may only fall; the operation bits must be unchanged.
[[nodiscard]] inline bool DbRenderControlKeepsPass(u32 before, u32 after) noexcept {
    if ((before & kDbRenderControlOpMask) != (after & kDbRenderControlOpMask)) {
        return false;
    }
    // `after` may not set a clear bit `before` did not have (0 -> 1 is a new clear).
    return (after & kDbRenderControlClearMask & ~before) == 0;
}

/// The targets a raw CB_TARGET_MASK enables: bit i is set when nibble i (target i's channel
/// mask) is non-zero. A write that only changes which channels are written keeps this mask and
/// is expressible through the dynamic colour write mask inside a continuing secondary.
[[nodiscard]] constexpr u8 NonZeroColorTargetMask(u32 raw) noexcept {
    u8 mask = 0;
    for (u32 i = 0; i < 8; ++i) {
        if (((raw >> (i * 4)) & 0xFu) != 0) {
            mask |= u8(1u << i);
        }
    }
    return mask;
}

/// BreaksSpan with the stream's shadow: a register write inside a pass range only splits the
/// span when it changes a word the stream already knows, so a pass that repeats its targets or
/// masks every draw does not end a span per draw. `allow_dynamic_write_mask`: a CB_TARGET_MASK
/// write that keeps every target's enabled state (its write masks ride the dynamic state) and a
/// DB_RENDER_CONTROL write that keeps bits 0..3 do not split it either.
/// `db_ctl_filter` (BB_PASS_DB_CTL_FILTER): a falling DB_RENDER_CONTROL clear bit and any
/// CB_SHADER_MASK change stay inside; a rising clear bit or a changed copy/resummarize/decompress
/// bit still splits. Both filters keep the span's own per-draw state: the draw records its
/// pipeline and dynamic state into the secondary, never the pass instance.
inline bool BreaksSpanForStream(const DcbStream& stream, BbCp::Op op, const u32* body,
                                u32 body_words, bool allow_dynamic_write_mask = false,
                                bool db_ctl_filter = false,
                                bool allow_tmask_in_pass = false,
                                bool allow_smask_in_pass = false,
                                bool allow_compute_sh_in_pass = (bb_cpu_deck_opt() != 0),
                                bool allow_occlusion_in_span = false,
                                bool allow_indirect_in_span = false) noexcept {
    switch (op) {
    case BbCp::Op::SetConfigReg:
    case BbCp::Op::SetContextReg:
    case BbCp::Op::SetUconfigReg:
    case BbCp::Op::SetShReg: {
        if (body == nullptr || body_words < 1) {
            return op == BbCp::Op::SetShReg;
        }
        const u32 sh_off = body[0] & 0xFFFF;
        const u32 count = body_words - 1;
        if (!allow_compute_sh_in_pass && op == BbCp::Op::SetShReg &&
            (sh_off >= 0x200 || sh_off + count > 0x200)) {
            // COMPUTE_* starts at SH offset 0x200: the graphics registers a span may inherit end
            // there, and a write reaching past the boundary carries compute state.
            return true;
        }
        const u32 bank = op == BbCp::Op::SetConfigReg   ? BbCp::Bank::Config
                         : op == BbCp::Op::SetContextReg ? BbCp::Bank::Context
                         : op == BbCp::Op::SetShReg     ? BbCp::Bank::Sh
                                                        : BbCp::Bank::Uconfig;
        const u32 index = bank + sh_off;
        const auto breaks_word = [&](u32 word, u32 k) noexcept -> bool {
            if (stream.Has(word) && stream.shadow.reg_array[word] == body[1 + k]) {
                return false;
            }
            if (word == 0xA08E && allow_dynamic_write_mask && stream.Has(word) &&
                (allow_tmask_in_pass ||
                 NonZeroColorTargetMask(stream.shadow.reg_array[word]) ==
                     NonZeroColorTargetMask(body[1 + k]))) {
                return false;
            }
            if (word == 0xA000 && stream.Has(word)) {
                const u32 before = stream.shadow.reg_array[word];
                const u32 after = body[1 + k];
                if (db_ctl_filter && DbRenderControlKeepsPass(before, after)) {
                    return false;
                }
                if (!db_ctl_filter && (before & kDbRenderControlPassMask) ==
                                          (after & kDbRenderControlPassMask)) {
                    return false;
                }
            }
            if (word == 0xA08F && (db_ctl_filter || allow_smask_in_pass)) {
                return false;
            }
            return true;
        };
        if (SpanFastEnabled()) {
            return ForEachPassWordInSpan(index, count, breaks_word);
        }
        for (u32 k = 0; k < count; ++k) {
            const u32 word = index + k;
            if (InPassRange(word) && breaks_word(word, k)) {
                return true;
            }
        }
        return false;
    }
    default:
        return BreaksSpan(op, body, body_words, allow_occlusion_in_span, allow_indirect_in_span);
    }
}

/// Which of the kPassRanges sub-groups a breaking SetContextReg write touches (the report names
/// it so a span split can be read without a debugger). -1: not a SetContextReg, or no sub-group
/// word changed. The smart-filter skips apply here too, so the telemetry counts the same breaks
/// BreaksSpanForStream does.
inline s32 BreaksSpanPassRangeBucket(const DcbStream& stream, BbCp::Op op, const u32* body,
                                     u32 body_words, bool allow_dynamic_write_mask = false,
                                     bool db_ctl_filter = false,
                                     bool allow_tmask_in_pass = false,
                                     bool allow_smask_in_pass = false) noexcept {
    if (op != BbCp::Op::SetContextReg || body == nullptr || body_words < 1) {
        return -1;
    }
    const u32 index = BbCp::Bank::Context + (body[0] & 0xFFFF);
    const u32 count = body_words - 1;
    s32 matched_bucket = -1;
    const auto classify_word = [&](u32 word, u32 k) noexcept -> bool {
        if (stream.Has(word) && stream.shadow.reg_array[word] == body[1 + k]) {
            return false;
        }
        if (word == 0xA08E && allow_dynamic_write_mask && stream.Has(word) &&
            (allow_tmask_in_pass ||
             NonZeroColorTargetMask(stream.shadow.reg_array[word]) ==
                 NonZeroColorTargetMask(body[1 + k]))) {
            return false;
        }
        if (word == 0xA000 && stream.Has(word)) {
            const u32 before = stream.shadow.reg_array[word];
            const u32 after = body[1 + k];
            if (db_ctl_filter && DbRenderControlKeepsPass(before, after)) {
                return false;
            }
            if (!db_ctl_filter && (before & kDbRenderControlPassMask) ==
                                      (after & kDbRenderControlPassMask)) {
                return false;
            }
        }
        if (word == 0xA08F && (db_ctl_filter || allow_smask_in_pass)) {
            return false;
        }
        if (word == 0xA000 || word == 0xA002) {
            matched_bucket = 0; // DB_RENDER_CONTROL, DB_DEPTH_VIEW
        } else if (word == 0xA005) {
            matched_bucket = 1; // DB_HTILE_DATA_BASE
        } else if (word >= 0xA010 && word < 0xA019) {
            matched_bucket = 2; // DB_Z_INFO..DB_DEPTH_SLICE
        } else if (word == 0xA08E) {
            matched_bucket = 3; // CB_TARGET_MASK
        } else if (word == 0xA08F) {
            matched_bucket = 4; // CB_SHADER_MASK
        } else if (word == 0xA202) {
            matched_bucket = 5; // CB_COLOR_CONTROL
        } else if (word >= 0xA318 && word < 0xA390) {
            matched_bucket = 6; // CB_COLOR0..7
        } else {
            matched_bucket = -1;
        }
        return true;
    };
    if (SpanFastEnabled()) {
        (void)ForEachPassWordInSpan(index, count, classify_word);
        return matched_bucket;
    }
    for (u32 k = 0; k < count; ++k) {
        const u32 word = index + k;
        if (InPassRange(word) && classify_word(word, k)) {
            return matched_bucket;
        }
    }
    return -1;
}

/// BB_GAME_VK_DIRECT_DELTA_FAST (off by default): finalize a span's register delta with reusable
/// dense stamp arrays instead of a vector copy and std::stable_sort. The replayed state is
/// identical (last write wins per word, ascending word order).
inline bool DeltaFastEnabled() noexcept {
    static const bool on = !bb_env_off("BB_GAME_VK_DIRECT_DELTA_FAST");
    return on;
}

[[nodiscard]] inline std::atomic<int>& SpanDeltaCompactOverride() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void SetSpanDeltaCompactForTest(int mode) noexcept {
    SpanDeltaCompactOverride().store(mode, std::memory_order_relaxed);
}

[[nodiscard]] inline bool SpanDeltaCompactEnabled() noexcept {
    const int ov = SpanDeltaCompactOverride().load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = !bb_env_off("BB_SPAN_DELTA_COMPACT");
    return on;
}

[[nodiscard]] inline bool SpanDeltaBitsetV2Enabled() noexcept {
    static const bool on = !bb_env_off("BB_SPAN_DELTA_BITSET_V2");
    return on;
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
    bool pending_has_target_hint_reg = false;
    bool pending_explicit_vgt_dma_base_hi = false;
    bool pending_strmout_flush = false;
    bool pending_has_indirect_args = false;
    u64 pending_indirect_args = 0;
    std::vector<BbCp::ZeroCp::SpanZeroCpExtentHint> pending_extents{};

    /// Up to the LAST accepted draw in the open span.
    std::vector<std::pair<u32, u32>> committed_writes{};
    bool committed_has_index_base = false;
    u64 committed_index_base = 0;
    bool committed_has_index_type = false;
    u32 committed_index_type = 0;
    bool committed_has_num_instances = false;
    u32 committed_num_instances = 1;
    bool committed_has_target_hint_reg = false;
    bool committed_explicit_vgt_dma_base_hi = false;
    bool committed_strmout_flush = false;
    bool committed_has_indirect_args = false;
    u64 committed_indirect_args = 0;
    std::vector<BbCp::ZeroCp::SpanZeroCpExtentHint> committed_extents{};

    void ClearPendingOnly() noexcept {
        pending_writes.clear();
        pending_extents.clear();
        pending_has_index_base = false;
        pending_index_base = 0;
        pending_has_index_type = false;
        pending_index_type = 0;
        pending_has_num_instances = false;
        pending_num_instances = 1;
        pending_has_target_hint_reg = false;
        pending_explicit_vgt_dma_base_hi = false;
        pending_strmout_flush = false;
        pending_saw_cp_strmout_cntl_ = false;
        pending_has_indirect_args = false;
        pending_indirect_args = 0;
        u32 pmask = pending_active_subpages_;
        while (pmask != 0u) {
            const u32 p = u32(std::countr_zero(pmask));
            pmask &= pmask - 1u;
            pending_bits_[p] = 0u;
        }
        pending_active_subpages_ = 0u;
        pending_compact_list_.clear();
        pending_holes_.clear();
    }
    void Clear() noexcept {
        ClearPendingOnly();
        committed_writes.clear();
        committed_extents.clear();
        committed_has_index_base = false;
        committed_index_base = 0;
        committed_has_index_type = false;
        committed_index_type = 0;
        committed_has_num_instances = false;
        committed_num_instances = 1;
        committed_has_target_hint_reg = false;
        committed_explicit_vgt_dma_base_hi = false;
        committed_strmout_flush = false;
        committed_has_indirect_args = false;
        committed_indirect_args = 0;
        u32 cmask = committed_active_subpages_;
        while (cmask != 0u) {
            const u32 p = u32(std::countr_zero(cmask));
            cmask &= cmask - 1u;
            committed_bits_[p] = 0u;
        }
        committed_active_subpages_ = 0u;
        committed_holes_.clear();
    }
    void RecordWrite(u32 word, u32 value, bool explicit_reg_set = false) {
        // Every writer only names words inside the register file (MarkKnown bounds the packet
        // words); a stray word is dropped here so both finalize paths see the same list.
        if (word >= Gcn::Regs::NumRegs) {
            return;
        }
        if (explicit_reg_set && word == BbCp::Reg::VgtDmaBaseHi) {
            pending_explicit_vgt_dma_base_hi = true;
        }
        if (word == BbCp::Reg::CpStrmoutCntl) {
            pending_strmout_flush = false;
            pending_saw_cp_strmout_cntl_ = true;
        }
        if (!SpanDeltaCompactEnabled()) {
            pending_writes.emplace_back(word, value);
            return;
        }
        const u32 c_idx = Gcn::CompactRegIndex(word);
        if (c_idx >= Gcn::kCompactShGfxBase) {
            if (pending_compact_values_.size() != Gcn::Regs::CompactNumWords) [[unlikely]] {
                pending_compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
                committed_compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
            }
            const u32 page = c_idx >> 6;
            const u64 bit = 1ull << (c_idx & 63u);
            if (SpanDeltaBitsetV2Enabled()) [[likely]] {
                pending_bits_[page] |= bit;
                pending_active_subpages_ |= (1u << page);
            } else if ((pending_bits_[page] & bit) == 0u) {
                pending_bits_[page] |= bit;
                pending_active_subpages_ |= (1u << page);
                pending_compact_list_.push_back(static_cast<u16>(c_idx));
            }
            pending_compact_values_[c_idx] = value;
        } else {
            for (auto& kv : pending_holes_) {
                if (kv.first == word) {
                    kv.second = value;
                    return;
                }
            }
            pending_holes_.emplace_back(word, value);
        }
    }
    /// Fast single-word write when the compact index `c_idx >= kCompactShGfxBase` is already known
    /// (and word is neither VgtDmaBaseHi nor CpStrmoutCntl).
    void RecordCompactSingleFast(u32 c_idx, u32 value) noexcept {
        if (pending_compact_values_.size() != Gcn::Regs::CompactNumWords) [[unlikely]] {
            pending_compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
            committed_compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
        }
        const u32 page = c_idx >> 6;
        pending_bits_[page] |= (1ull << (c_idx & 63u));
        pending_active_subpages_ |= (1u << page);
        pending_compact_values_[c_idx] = value;
    }
    /// Fast contiguous range write inside a single 64-word compact page (never VgtDmaBaseHi or
    /// CpStrmoutCntl — e.g. VS/PS UserData 0x2C0C..0x2C1B / 0x2C4C..0x2C5B).
    void RecordCompactRangeFast(u32 c_first, const u32* values, u32 count) noexcept {
        if (pending_compact_values_.size() != Gcn::Regs::CompactNumWords) [[unlikely]] {
            pending_compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
            committed_compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
        }
        const u32 page = c_first >> 6;
        const u64 mask =
            (count >= 64u ? ~0ull : ((1ull << count) - 1ull)) << (c_first & 63u);
        pending_bits_[page] |= mask;
        pending_active_subpages_ |= (1u << page);
        std::memcpy(pending_compact_values_.data() + c_first, values, count * sizeof(u32));
    }
    void NoteExtentHint(const BbCp::ZeroCp::SpanZeroCpExtentHint& ext) {
        for (auto& e : pending_extents) {
            if (e.is_db == ext.is_db && e.slot == ext.slot) {
                e.raw_extent = ext.raw_extent;
                return;
            }
        }
        pending_extents.push_back(ext);
    }
    void NoteStrmoutFlush() noexcept { pending_strmout_flush = true; }
    void NoteIndirectArgs(u64 value) noexcept {
        pending_has_indirect_args = true;
        pending_indirect_args = value;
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
    void NoteTargetHintReg() noexcept { pending_has_target_hint_reg = true; }
    /// An accepted draw: everything pending since the previous accepted draw is inside the span.
    void CommitDraw() noexcept {
        if (pending_saw_cp_strmout_cntl_) {
            committed_strmout_flush = false;
            pending_saw_cp_strmout_cntl_ = false;
        }
        if (pending_active_subpages_ != 0u || !pending_compact_list_.empty() ||
            !pending_holes_.empty()) {
            if (committed_compact_values_.size() != Gcn::Regs::CompactNumWords) [[unlikely]] {
                committed_compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
            }
            if (SpanDeltaBitsetV2Enabled() && pending_compact_list_.empty()) [[likely]] {
                u32 pmask = pending_active_subpages_;
                pending_active_subpages_ = 0u;
                committed_active_subpages_ |= pmask;
                while (pmask != 0u) {
                    const u32 p = static_cast<u32>(std::countr_zero(pmask));
                    pmask &= pmask - 1u;
                    u64 bits = pending_bits_[p];
                    pending_bits_[p] = 0ull;
                    committed_bits_[p] |= bits;
                    const u32 c_base = p << 6;
                    u32* const dst_p = committed_compact_values_.data() + c_base;
                    const u32* const src_p = pending_compact_values_.data() + c_base;
                    while (bits != 0ull) {
                        const u32 b = static_cast<u32>(std::countr_zero(bits));
                        bits &= bits - 1ull;
                        dst_p[b] = src_p[b];
                    }
                }
            } else {
                for (const u16 c_idx : pending_compact_list_) {
                    const u32 page = u32(c_idx) >> 6;
                    const u64 bit = 1ull << (c_idx & 63u);
                    committed_bits_[page] |= bit;
                    committed_active_subpages_ |= (1u << page);
                    committed_compact_values_[c_idx] = pending_compact_values_[c_idx];
                    pending_bits_[page] &= ~bit;
                }
                pending_compact_list_.clear();
                pending_active_subpages_ = 0u;
            }
            for (const auto& [hw, hv] : pending_holes_) {
                bool found = false;
                for (auto& ckv : committed_holes_) {
                    if (ckv.first == hw) {
                        ckv.second = hv;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    committed_holes_.emplace_back(hw, hv);
                }
            }
            pending_holes_.clear();
        }
        if (!pending_writes.empty()) {
            for (const auto& [w, _] : pending_writes) {
                if (w == BbCp::Reg::CpStrmoutCntl) {
                    committed_strmout_flush = false;
                }
            }
            committed_writes.insert(committed_writes.end(), pending_writes.begin(),
                                    pending_writes.end());
        }
        for (const auto& ext : pending_extents) {
            bool updated = false;
            for (auto& ce : committed_extents) {
                if (ce.is_db == ext.is_db && ce.slot == ext.slot) {
                    ce.raw_extent = ext.raw_extent;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                committed_extents.push_back(ext);
            }
        }
        if (pending_has_index_base) {
            committed_has_index_base = true;
            committed_index_base = pending_index_base;
        }
        if (pending_explicit_vgt_dma_base_hi) {
            committed_explicit_vgt_dma_base_hi = true;
        }
        if (pending_strmout_flush) {
            committed_strmout_flush = true;
        }
        if (pending_has_indirect_args) {
            committed_has_indirect_args = true;
            committed_indirect_args = pending_indirect_args;
        }
        if (pending_has_index_type) {
            committed_has_index_type = true;
            committed_index_type = pending_index_type;
        }
        if (pending_has_num_instances) {
            committed_has_num_instances = true;
            committed_num_instances = pending_num_instances;
        }
        if (pending_has_target_hint_reg) {
            committed_has_target_hint_reg = true;
        }
        pending_writes.clear();
        pending_extents.clear();
        pending_has_index_base = false;
        pending_has_index_type = false;
        pending_has_num_instances = false;
        pending_has_target_hint_reg = false;
        pending_explicit_vgt_dma_base_hi = false;
        pending_strmout_flush = false;
        pending_has_indirect_args = false;
    }
    /// The span's replay state: committed writes with last-write-wins per word, in ascending
    /// word order (deterministic). BB_GAME_VK_DIRECT_DELTA_FAST dedupes through a 28-word compact
    /// dirty bitset + flat value table and scans set bits in ascending compact-page order (zero
    /// `std::sort`, O(writes + unique_regs)); the output is bit-for-bit identical to `stable_sort`.
    void Finalize(std::vector<std::pair<u32, u32>>& out_delta, bool& out_has_index_base,
                  u64& out_index_base, bool& out_has_index_type, u32& out_index_type,
                  bool& out_has_num_instances, u32& out_num_instances,
                  bool& out_has_target_hint_reg, bool fast = false) {
        static_assert(Gcn::kCompactShGfxBase == 64u);
        static_assert(Gcn::kCompactNumWords == Gcn::kCompactNumSubPages * 64u);
        out_delta.clear();
        if ((committed_active_subpages_ != 0u || !committed_holes_.empty()) &&
            committed_writes.empty()) {
            u32 unique_count = u32(committed_holes_.size());
            u32 mask = committed_active_subpages_;
            while (mask != 0u) {
                const u32 p = u32(std::countr_zero(mask));
                mask &= mask - 1u;
                unique_count += u32(std::popcount(committed_bits_[p]));
            }
            out_delta.reserve(unique_count);
            if (committed_holes_.empty()) {
                u32 pmask = committed_active_subpages_;
                while (pmask != 0u) {
                    const u32 p = u32(std::countr_zero(pmask));
                    pmask &= pmask - 1u;
                    u64 bits = committed_bits_[p];
                    const u32 pm4_base = Gcn::kCompactPageToPm4Base[p];
                    const u32 c_base = p << 6;
                    while (bits != 0u) {
                        const u32 b = u32(std::countr_zero(bits));
                        bits &= bits - 1ull;
                        out_delta.emplace_back(pm4_base + b, committed_compact_values_[c_base + b]);
                    }
                }
            } else {
                hole_unique_ = committed_holes_;
                std::sort(hole_unique_.begin(), hole_unique_.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                std::size_t hi = 0;
                u32 pmask = committed_active_subpages_;
                while (pmask != 0u) {
                    const u32 p = u32(std::countr_zero(pmask));
                    pmask &= pmask - 1u;
                    u64 bits = committed_bits_[p];
                    const u32 pm4_base = Gcn::kCompactPageToPm4Base[p];
                    const u32 c_base = p << 6;
                    while (bits != 0u) {
                        const u32 b = u32(std::countr_zero(bits));
                        bits &= bits - 1ull;
                        const u32 pm4 = pm4_base + b;
                        while (hi < hole_unique_.size() && hole_unique_[hi].first < pm4) {
                            out_delta.push_back(hole_unique_[hi++]);
                        }
                        out_delta.emplace_back(pm4, committed_compact_values_[c_base + b]);
                    }
                }
                while (hi < hole_unique_.size()) {
                    out_delta.push_back(hole_unique_[hi++]);
                }
            }
        } else if (fast && !committed_writes.empty()) {
            // Compact 1 792-word value table (~7 KiB) + 28-word dirty bitset (224 B).
            if (compact_values_.size() != Gcn::Regs::CompactNumWords) {
                compact_values_.resize(Gcn::Regs::CompactNumWords, 0u);
            }
            hole_unique_.clear();
            for (const auto& [word, value] : committed_writes) {
                if (word >= Gcn::Regs::NumRegs) {
                    continue;
                }
                const u32 c_idx = Gcn::CompactRegIndex(word);
                if (c_idx >= Gcn::kCompactShGfxBase) {
                    dirty_bits_[c_idx >> 6] |= (1ull << (c_idx & 63u));
                    compact_values_[c_idx] = value;
                } else {
                    // Unmapped PM4 hole word: linear scan among any rare hole writes so two
                    // distinct hole PM4 addresses never alias in `out_delta`.
                    bool found = false;
                    for (auto& kv : hole_unique_) {
                        if (kv.first == word) {
                            kv.second = value;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        hole_unique_.emplace_back(word, value);
                    }
                }
            }
            u32 unique_count = u32(hole_unique_.size());
            for (u32 p = 1u; p < Gcn::kCompactNumSubPages; ++p) {
                unique_count += u32(std::popcount(dirty_bits_[p]));
            }
            out_delta.reserve(unique_count);
            if (hole_unique_.empty()) {
                for (u32 p = 1u; p < Gcn::kCompactNumSubPages; ++p) {
                    u64 bits = dirty_bits_[p];
                    if (bits == 0u) {
                        continue;
                    }
                    dirty_bits_[p] = 0u;
                    const u32 pm4_base = Gcn::kCompactPageToPm4Base[p];
                    const u32 c_base = p << 6;
                    while (bits != 0u) {
                        const u32 b = u32(std::countr_zero(bits));
                        bits &= bits - 1ull;
                        out_delta.emplace_back(pm4_base + b, compact_values_[c_base + b]);
                    }
                }
            } else {
                std::sort(hole_unique_.begin(), hole_unique_.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                std::size_t hi = 0;
                for (u32 p = 1u; p < Gcn::kCompactNumSubPages; ++p) {
                    u64 bits = dirty_bits_[p];
                    if (bits == 0u) {
                        continue;
                    }
                    dirty_bits_[p] = 0u;
                    const u32 pm4_base = Gcn::kCompactPageToPm4Base[p];
                    const u32 c_base = p << 6;
                    while (bits != 0u) {
                        const u32 b = u32(std::countr_zero(bits));
                        bits &= bits - 1ull;
                        const u32 pm4 = pm4_base + b;
                        while (hi < hole_unique_.size() && hole_unique_[hi].first < pm4) {
                            out_delta.push_back(hole_unique_[hi++]);
                        }
                        out_delta.emplace_back(pm4, compact_values_[c_base + b]);
                    }
                }
                while (hi < hole_unique_.size()) {
                    out_delta.push_back(hole_unique_[hi++]);
                }
            }
        } else if (!committed_writes.empty()) {
            std::vector<std::pair<u32, u32>> ordered = committed_writes;
            std::stable_sort(ordered.begin(), ordered.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            out_delta.reserve(ordered.size());
            for (std::size_t i = 0; i < ordered.size();) {
                std::size_t last = i;
                while (last + 1 < ordered.size() && ordered[last + 1].first == ordered[i].first) {
                    ++last;
                }
                out_delta.push_back(ordered[last]);
                i = last + 1;
            }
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
        out_has_target_hint_reg = committed_has_target_hint_reg;
    }

    /// Scratch of the fast finalize: 28-word dirty bitset, compact value table, and rare hole list.
    /// `compact_values_` is heap-allocated on the first non-empty finalize; never freed by Clear().
    std::array<u64, Gcn::kCompactNumSubPages> dirty_bits_{};
    std::vector<u32> compact_values_{};
    std::vector<std::pair<u32, u32>> hole_unique_{};

    /// BB_SPAN_DELTA_COMPACT=1: O(1) per-write compact tables (0 vector growth across draws).
    std::array<u64, Gcn::kCompactNumSubPages> pending_bits_{};
    std::array<u64, Gcn::kCompactNumSubPages> committed_bits_{};
    u32 pending_active_subpages_ = 0u;
    u32 committed_active_subpages_ = 0u;
    bool pending_saw_cp_strmout_cntl_ = false;
    std::vector<u32> pending_compact_values_{};
    std::vector<u32> committed_compact_values_{};
    std::vector<u16> pending_compact_list_{};
    std::vector<std::pair<u32, u32>> pending_holes_{};
    std::vector<std::pair<u32, u32>> committed_holes_{};
};

struct AnchoredElidedSegment {
    u64 start_addr = 0;
    u64 end_addr = 0;
    BbCp::ZeroCp::ZeroCpElidedSegment seg{};
};

/// Captures non-span state-setter mutations on a `DcbStream` under `BB_GNM_DCB_REPLACE=elide`
/// (`BB_ZERO_CP_ELIDE_SEGMENTS=1`). Heap-allocated on `DcbStream` (0 bytes in `PT_TLS`).
struct StreamElidedTracker {
    static constexpr u32 kComputeShBase = 0x2E00u;
    static constexpr u32 kComputeShEnd = 0x2E50u;

    bool active = false;
    u64 start_addr = 0;
    u64 end_addr = 0;
    u64 preamble_anchor = 0;
    bool has_clear_state = false;
    SpanDeltaTracker delta{};
    std::vector<AnchoredElidedSegment> sealed{};

    void ResetGap() noexcept {
        active = false;
        start_addr = 0;
        end_addr = 0;
        preamble_anchor = 0;
        has_clear_state = false;
        delta.Clear();
    }

    void ClearAll() noexcept {
        ResetGap();
        sealed.clear();
    }

    void Seal() {
        if (!active || end_addr <= start_addr || ((end_addr - start_addr) & 3ull) != 0ull) {
            ResetGap();
            return;
        }
        delta.CommitDraw();
        const bool v2_opt = GameVkHotpathV2Enabled();
        std::vector<std::pair<u32, u32>> local_deltas;
        auto& raw_deltas = v2_opt ? scratch_raw_deltas : local_deltas;
        raw_deltas.clear();
        bool has_ib = false;
        u64 final_ib = 0;
        bool has_it = false;
        u32 final_it = 0;
        bool has_ni = false;
        u32 final_ni = 1u;
        bool has_th = false;
        delta.Finalize(raw_deltas, has_ib, final_ib, has_it, final_it, has_ni, final_ni, has_th,
                       true);
        (void)has_th;
        AnchoredElidedSegment out{};
        out.start_addr = start_addr;
        out.end_addr = end_addr;
        out.seg.dwords = static_cast<u32>((end_addr - start_addr) >> 2);
        out.seg.has_clear_state = has_clear_state;
        out.seg.has_index_base = has_ib;
        out.seg.explicit_vgt_dma_base_hi = delta.committed_explicit_vgt_dma_base_hi;
        out.seg.has_index_type = has_it;
        out.seg.has_num_instances = has_ni;
        out.seg.has_strmout_flush = delta.committed_strmout_flush;
        out.seg.has_indirect_args = delta.committed_has_indirect_args;
        out.seg.final_index_base = final_ib;
        out.seg.final_index_type = final_it;
        out.seg.final_num_instances = final_ni;
        out.seg.final_indirect_args = delta.committed_indirect_args;
        if (v2_opt) {
            out.seg.extent_hints = std::move(delta.committed_extents);
            if (!raw_deltas.empty()) {
                out.seg.reg_deltas.reserve(raw_deltas.size());
            }
        } else {
            out.seg.extent_hints = delta.committed_extents;
        }
        for (const auto& [word, val] : raw_deltas) {
            if (word >= kComputeShBase && word < kComputeShEnd) {
                out.seg.cs_deltas.push_back(BbCp::ZeroCp::ZeroCpElidedCsDelta{
                    .cs_word = static_cast<std::uint16_t>(word - kComputeShBase),
                    .reserved = 0u,
                    .value = val,
                });
            } else {
                out.seg.reg_deltas.push_back(BbCp::ZeroCp::SpanZeroCpRegDelta{
                    .word = word,
                    .value = val,
                });
            }
        }
        sealed.push_back(std::move(out));
        ResetGap();
    }

    std::vector<std::pair<u32, u32>> scratch_raw_deltas{};

    SpanDeltaTracker* PreparePacket(u64 pkt_addr, u64 cur_preamble_anchor) {
        if (active && (end_addr != pkt_addr || preamble_anchor != cur_preamble_anchor)) {
            Seal();
        }
        if (!active) {
            active = true;
            start_addr = pkt_addr;
            end_addr = pkt_addr;
            preamble_anchor = cur_preamble_anchor;
            has_clear_state = false;
            delta.Clear();
        }
        return &delta;
    }

    void NoteClearState() noexcept {
        delta.Clear();
        has_clear_state = true;
    }

    void AdvanceEnd(u64 pkt_addr, u32 pkt_bytes) noexcept {
        if (active && end_addr == pkt_addr) {
            end_addr = pkt_addr + pkt_bytes;
        }
    }
};

inline StreamElidedTracker& EnsureElidedTracker(DcbStream& s) {
    if (!s.elided_tracker) {
        s.elided_tracker = std::make_unique<StreamElidedTracker>();
    }
    return *s.elided_tracker;
}

inline void SealStreamElidedTracker(DcbStream& s) {
    if (s.elided_tracker && s.elided_tracker->active) {
        s.elided_tracker->Seal();
    }
}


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
    stream.ResetShadowToDefaults();
    stream.known.fill(0);
    stream.ClearLastDrawDedup();
    stream.clear_state_seen = false;
    stream.ib_declared_indices = 0;
    stream.last_formats_hash = 0;
    stream.last_inherited_hash = 0;
    stream.written_snapshot_words.clear();
    stream.indirect_args_addr = 0;
    stream.has_indirect_args_addr = false;
    stream.preamble.Clear();
    ++stream.seed_version;
    ++stream.pass_scale_version;
    ++stream.static_regs_version;
    ++stream.dynamic_version;
    stream.MarkAllDirty();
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
    stream.ClearLastDrawDedup();
    stream.clear_state_seen = false;
    stream.last_formats_hash = 0;
    stream.last_inherited_hash = 0;
    stream.written_snapshot_words.clear();
    stream.preamble.Clear();
    ++stream.seed_version;
    ++stream.pass_scale_version;
    ++stream.static_regs_version;
    ++stream.dynamic_version;
    stream.MarkAllDirty();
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
        // One process-wide counter: a seed cache held by another thread must never mistake a
        // re-allocated stream for the one whose version it remembers.
        static std::atomic<u64> next_serial{0};
        auto stream = std::make_unique<DcbStream>();
        stream->dcb = stream_key;
        stream->shadow.SetDefaults();
        stream->dirty_lines = {0ull, 0ull};
        stream->serial = next_serial.fetch_add(1, std::memory_order_relaxed) + 1;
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
    bool host_ok = false;
    u64 host_resolve_snapshot = 0;
    u64 host_inv_epoch = 0;
    u32 host_table_epoch = 0;
    vk::DescriptorSet host_ready_set{};

    [[nodiscard]] bool NeedsChunk() const noexcept {
        return !held || used >= kChunkSlots;
    }
    /// BB_GAME_VK_DIRECT_HOST_PREP_V2: true when an open non-empty chunk should be sealed and a
    /// fresh chunk begun so a snapshot/epoch change or an isolated non-host-prep draw does not
    /// roll back already-filled host_ok slots (or drag later host_ok draws onto compute prep).
    [[nodiscard]] bool NeedsHostPrepSplit(bool host_eligible, u64 resolve_snapshot,
                                          u64 inv_epoch, u32 table_epoch,
                                          vk::DescriptorSet ready_set) const noexcept {
        if (!held || used == 0) {
            return false;
        }
        if (host_ok) {
            return !host_eligible || host_resolve_snapshot != resolve_snapshot ||
                   host_inv_epoch != inv_epoch || host_table_epoch != table_epoch ||
                   host_ready_set != ready_set;
        }
        return host_eligible;
    }
    /// The unused slots of the current chunk (a full chunk has none left).
    [[nodiscard]] u32 Tail() const noexcept {
        return held ? kChunkSlots - used : 0;
    }
    void Begin(u32 new_first) noexcept {
        first = new_first;
        used = 0;
        held = true;
        host_ok = false;
        host_resolve_snapshot = 0;
        host_inv_epoch = 0;
        host_table_epoch = 0;
        host_ready_set = vk::DescriptorSet{};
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
