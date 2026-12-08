// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "cp/zero_cp_records.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>

namespace BbCp::ZeroCp {
namespace {

constexpr std::uint32_t kPatchedFlipPayload = 0x68750776u;
constexpr std::uint32_t kSoVgtStreamoutFlush = 31u;
constexpr std::uint32_t kZpassDone = 21u;
constexpr std::uint32_t kPixelPipeStatDump = 57u;
constexpr std::uint32_t kIndexZpassDone = 1u;
constexpr std::uint32_t kMaxVerifyPrints = 24u;
constexpr std::size_t kChunkStripes = 64u;
constexpr std::size_t kMaxActiveChunksPerStripe = 32u;

std::atomic<int> g_mode_override{-1};
std::atomic<std::uint64_t> g_hooks_emitted{0};
std::atomic<std::uint64_t> g_rollover_skips{0};
std::atomic<std::uint64_t> g_submits_harvested{0};
std::atomic<std::uint64_t> g_submits_verified{0};
std::atomic<std::uint64_t> g_records_matched{0};
std::atomic<std::uint64_t> g_missing_hook{0};
std::atomic<std::uint64_t> g_extra_hook{0};
std::atomic<std::uint64_t> g_field_mismatches{0};
std::atomic<std::uint64_t> g_ccb_hooks_emitted{0};
std::atomic<std::uint64_t> g_ccb_submits_harvested{0};
std::atomic<std::uint64_t> g_ccb_records_matched{0};
std::atomic<std::uint64_t> g_ccb_mismatches{0};
std::atomic<std::uint32_t> g_verify_prints{0};

std::mutex g_arena_mutex;
DcbRecordArena g_global_arena;

struct PublishedSpanBatch {
    std::uint64_t dcb_addr = 0;
    std::uint32_t dcb_dwords = 0;
    bool valid = false;
    std::vector<ZeroCpSpanSlice> slices;
    std::vector<SpanZeroCpSummary> summaries;
};

thread_local PublishedSpanBatch g_tls_published_spans{};

struct PublishedElidedBatch {
    std::uint64_t dcb_addr = 0;
    std::uint32_t dcb_dwords = 0;
    bool valid = false;
    std::vector<ZeroCpElidedSegment> segments{};
};

// 8-byte TLS footprint to respect the strict PT_TLS ceiling.
thread_local std::unique_ptr<PublishedElidedBatch> g_tls_published_elided{};
std::atomic<int> g_elide_segments_override{-1};

struct ChunkStream {
    std::uint64_t beginptr = 0;
    std::uint64_t endptr = 0;
    std::uint64_t last_seq = 0;
    DcbRecordSlab* head = nullptr;
    DcbRecordSlab* tail = nullptr;
    std::uint32_t last_off = 0;
    bool sorted = true;
    bool rollover_hazard = false;
};

struct ChunkStripe {
    std::mutex mutex;
    std::uint64_t use_seq = 0;
    std::array<ChunkStream, kMaxActiveChunksPerStripe> chunks{};
};

std::array<ChunkStripe, kChunkStripes> g_stripes{};

struct CcbChunkStream {
    std::uint64_t beginptr = 0;
    std::uint64_t endptr = 0;
    std::uint64_t last_seq = 0;
    std::uint32_t last_off = 0;
    bool sorted = true;
    bool rollover_hazard = false;
    std::vector<CcbHookRecord> items;
};

struct CcbChunkStripe {
    std::mutex mutex;
    std::uint64_t use_seq = 0;
    std::array<CcbChunkStream, kMaxActiveChunksPerStripe> chunks{};
};

std::array<CcbChunkStripe, kChunkStripes> g_ccb_stripes{};

struct PendingAddrRecord {
    std::uint64_t pkt_addr = 0;
    DcbNonDrawRecord rec{};
};

std::mutex g_addr_records_mutex;
std::vector<PendingAddrRecord> g_addr_records;

[[nodiscard]] std::size_t StripeIndex(std::uint64_t beginptr) noexcept {
    const std::uint64_t h = (beginptr >> 12) * 0x9E3779B97F4A7C15ull;
    return static_cast<std::size_t>((h ^ (h >> 32)) & (kChunkStripes - 1u));
}

[[nodiscard]] RecordsMode ParseEnvMode() noexcept {
    const char* v = bb_env("BB_ZERO_CP_RECORDS");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0 ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return RecordsMode::Off;
    }
    if (std::strcmp(v, "verify") == 0 || std::strcmp(v, "VERIFY") == 0) {
        return RecordsMode::Verify;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "true") == 0) {
        return RecordsMode::On;
    }
    return RecordsMode::Off;
}

struct TlsPendingShadowDraws {
    std::vector<std::uint64_t> addrs{};
    ConsumeRecordedDrawFn consume_fn = nullptr;
};

thread_local TlsPendingShadowDraws g_tls_shadow_draws{};

DcbRecordSlab* AcquireGlobalSlab() noexcept {
    std::scoped_lock lk{g_arena_mutex};
    return g_global_arena.AcquireSlab();
}

void ReleaseGlobalChain(DcbRecordSlab* head) noexcept {
    if (head == nullptr) {
        return;
    }
    std::scoped_lock lk{g_arena_mutex};
    g_global_arena.ReleaseChain(head);
}

void ClearChunkStream(ChunkStream& cs) noexcept {
    ReleaseGlobalChain(cs.head);
    cs.beginptr = 0;
    cs.endptr = 0;
    cs.last_seq = 0;
    cs.head = nullptr;
    cs.tail = nullptr;
    cs.last_off = 0;
    cs.sorted = true;
    cs.rollover_hazard = false;
}

bool AppendToChunk(ChunkStream& cs, const DcbNonDrawRecord& rec) noexcept {
    if (cs.tail == nullptr || cs.tail->used >= DcbRecordSlab::kCapacity) {
        DcbRecordSlab* fresh = AcquireGlobalSlab();
        if (fresh == nullptr) {
            cs.rollover_hazard = true;
            return false;
        }
        if (cs.tail != nullptr) {
            cs.tail->next = fresh;
        } else {
            cs.head = fresh;
        }
        cs.tail = fresh;
    }
    if (cs.head != cs.tail || cs.tail->used > 0) {
        if (rec.dcb_off < cs.last_off) {
            cs.sorted = false;
        }
    }
    cs.last_off = rec.dcb_off;
    cs.tail->items[cs.tail->used++] = rec;
    return true;
}

[[nodiscard]] constexpr std::uint64_t ReadAddr64(std::uint32_t lo, std::uint32_t hi,
                                                 std::uint32_t hi_bits = 32,
                                                 std::uint32_t lo_mask = ~0u) noexcept {
    const std::uint64_t high =
        hi_bits == 32 ? std::uint64_t(hi) : (std::uint64_t(hi) & ((1ull << hi_bits) - 1ull));
    return (std::uint64_t(lo) & lo_mask) | (high << 32);
}

} // namespace

DcbRecordArena::~DcbRecordArena() {
    DcbRecordSlab* cur = free_head_;
    while (cur != nullptr) {
        DcbRecordSlab* next = cur->next;
        delete cur;
        cur = next;
    }
    free_head_ = nullptr;
    free_count_ = 0;
}

DcbRecordSlab* DcbRecordArena::AcquireSlab() noexcept {
    if (free_head_ != nullptr) {
        DcbRecordSlab* s = free_head_;
        free_head_ = s->next;
        --free_count_;
        s->used = 0;
        s->next = nullptr;
        ++recycled_hits_;
        return s;
    }
    auto* s = new (std::nothrow) DcbRecordSlab{};
    if (s != nullptr) {
        ++allocated_slabs_;
    }
    return s;
}

void DcbRecordArena::ReleaseChain(DcbRecordSlab* head) noexcept {
    while (head != nullptr) {
        DcbRecordSlab* next = head->next;
        if (free_count_ < kMaxPooledSlabs) {
            head->used = 0;
            head->next = free_head_;
            free_head_ = head;
            ++free_count_;
        } else {
            delete head;
        }
        head = next;
    }
}

std::uint64_t DcbRecordArena::AllocatedSlabs() const noexcept { return allocated_slabs_; }
std::uint64_t DcbRecordArena::RecycledHits() const noexcept { return recycled_hits_; }

RecordsMode GetRecordsMode() noexcept {
    const int ov = g_mode_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return static_cast<RecordsMode>(ov);
    }
    static const RecordsMode mode = ParseEnvMode();
    return mode;
}

bool RecordsEnabled() noexcept { return GetRecordsMode() != RecordsMode::Off; }
bool RecordsVerify() noexcept { return GetRecordsMode() == RecordsMode::Verify; }

bool RecordsCaptureWanted() noexcept {
    return RecordsEnabled();
}

void SetRecordsModeForTest(RecordsMode mode) noexcept {
    g_mode_override.store(static_cast<int>(mode), std::memory_order_relaxed);
}

void PublishSubmitSpanSlices(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                             std::span<const ZeroCpSpanSlice> slices,
                             std::span<const SpanZeroCpSummary> summaries) noexcept {
    g_tls_published_spans.dcb_addr = guest_dcb_addr;
    g_tls_published_spans.dcb_dwords = dcb_dwords;
    g_tls_published_spans.valid = true;
    g_tls_published_spans.slices.assign(slices.begin(), slices.end());
    g_tls_published_spans.summaries.assign(summaries.begin(), summaries.end());
}

bool TakePublishedSubmitSpanSlices(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                                   std::vector<ZeroCpSpanSlice>& out_slices,
                                   std::vector<SpanZeroCpSummary>* out_summaries) noexcept {
    out_slices.clear();
    if (out_summaries != nullptr) {
        out_summaries->clear();
    }
    if (!g_tls_published_spans.valid || g_tls_published_spans.dcb_addr != guest_dcb_addr ||
        g_tls_published_spans.dcb_dwords != dcb_dwords) {
        g_tls_published_spans.valid = false;
        g_tls_published_spans.slices.clear();
        g_tls_published_spans.summaries.clear();
        return false;
    }
    out_slices = std::move(g_tls_published_spans.slices);
    if (out_summaries != nullptr) {
        *out_summaries = std::move(g_tls_published_spans.summaries);
    } else {
        g_tls_published_spans.summaries.clear();
    }
    g_tls_published_spans.valid = false;
    return true;
}

bool ZeroCpElideSegmentsEnabled() noexcept {
    const int ov = g_elide_segments_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool on = !bb_env_off("BB_ZERO_CP_ELIDE_SEGMENTS");
    return on;
}

void SetZeroCpElideSegmentsForTest(int mode) noexcept {
    g_elide_segments_override.store(mode, std::memory_order_relaxed);
}

void PublishSubmitElidedSegments(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                                 std::span<const ZeroCpElidedSegment> segments) noexcept {
    if (!ZeroCpElideSegmentsEnabled() || segments.empty()) {
        if (g_tls_published_elided) {
            g_tls_published_elided->valid = false;
            g_tls_published_elided->segments.clear();
        }
        return;
    }
    if (!g_tls_published_elided) {
        g_tls_published_elided = std::make_unique<PublishedElidedBatch>();
    }
    g_tls_published_elided->dcb_addr = guest_dcb_addr;
    g_tls_published_elided->dcb_dwords = dcb_dwords;
    g_tls_published_elided->valid = true;
    g_tls_published_elided->segments.assign(segments.begin(), segments.end());
}

bool TakePublishedSubmitElidedSegments(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                                       std::vector<ZeroCpElidedSegment>& out_segments) noexcept {
    out_segments.clear();
    if (!ZeroCpElideSegmentsEnabled() || !g_tls_published_elided ||
        !g_tls_published_elided->valid || g_tls_published_elided->dcb_addr != guest_dcb_addr ||
        g_tls_published_elided->dcb_dwords != dcb_dwords) {
        if (g_tls_published_elided) {
            g_tls_published_elided->valid = false;
            g_tls_published_elided->segments.clear();
        }
        return false;
    }
    out_segments = std::move(g_tls_published_elided->segments);
    g_tls_published_elided->valid = false;
    return true;
}

void PublishSubmitShadowDraws(std::span<const std::uint64_t> draw_addrs,
                              ConsumeRecordedDrawFn consume_fn) noexcept {
    g_tls_shadow_draws.addrs.assign(draw_addrs.begin(), draw_addrs.end());
    g_tls_shadow_draws.consume_fn = consume_fn;
}

void SettlePublishedShadowDraws(bool shadow_skipped) noexcept {
    if (shadow_skipped && g_tls_shadow_draws.consume_fn != nullptr) {
        for (const std::uint64_t addr : g_tls_shadow_draws.addrs) {
            (void)g_tls_shadow_draws.consume_fn(addr);
        }
    }
    g_tls_shadow_draws.addrs.clear();
    g_tls_shadow_draws.consume_fn = nullptr;
}

const char* NonDrawKindName(NonDrawKind kind) noexcept {
    switch (kind) {
    case NonDrawKind::None: return "None";
    case NonDrawKind::DispatchDirect: return "DispatchDirect";
    case NonDrawKind::DispatchIndirect: return "DispatchIndirect";
    case NonDrawKind::EventWrite: return "EventWrite";
    case NonDrawKind::EventWriteEop: return "EventWriteEop";
    case NonDrawKind::EventWriteEos: return "EventWriteEos";
    case NonDrawKind::WaitRegMem: return "WaitRegMem";
    case NonDrawKind::DmaData: return "DmaData";
    case NonDrawKind::WriteDataInline: return "WriteDataInline";
    case NonDrawKind::CopyData: return "CopyData";
    case NonDrawKind::MemSemaphore: return "MemSemaphore";
    case NonDrawKind::AcquireMem: return "AcquireMem";
    case NonDrawKind::WaitOnCe: return "WaitOnCe";
    case NonDrawKind::IncrementDe: return "IncrementDe";
    case NonDrawKind::PrepareFlip: return "PrepareFlip";
    case NonDrawKind::SetPredication: return "SetPredication";
    case NonDrawKind::ReleaseMem: return "ReleaseMem";
    case NonDrawKind::IndirectBufferCall: return "IndirectBufferCall";
    }
    return "?";
}

const char* CcbOpKindName(CcbOpKind kind) noexcept {
    switch (kind) {
    case CcbOpKind::None: return "None";
    case CcbOpKind::WriteConstRam: return "WriteConstRam";
    case CcbOpKind::DumpConstRam: return "DumpConstRam";
    case CcbOpKind::DumpConstRamOffset: return "DumpConstRamOffset";
    case CcbOpKind::IncrementCeCounter: return "IncrementCeCounter";
    case CcbOpKind::WaitOnDeCounterDiff: return "WaitOnDeCounterDiff";
    case CcbOpKind::SetCeBase: return "SetCeBase";
    case CcbOpKind::IndirectBufferConst: return "IndirectBufferConst";
    }
    return "?";
}

bool DecodePm4NonDrawPacket(Op op, const std::uint32_t* body, std::uint32_t body_words,
                            std::uint32_t dcb_off, DcbNonDrawRecord& out) noexcept {
    out = {};
    out.dcb_off = dcb_off;
    out.pkt_dwords = static_cast<std::uint8_t>(std::min<std::uint32_t>(1u + body_words, 255u));

    switch (op) {
    case Op::Nop:
        if (body != nullptr && body_words >= 1u && body[0] == kPatchedFlipPayload) {
            out.kind = NonDrawKind::PrepareFlip;
            return true;
        }
        return false;

    case Op::DispatchDirect:
        if (body == nullptr || body_words < 4u) {
            return false;
        }
        out.kind = NonDrawKind::DispatchDirect;
        out.a0 = std::uint64_t(body[0]) | (std::uint64_t(body[1]) << 32);
        out.a1 = std::uint64_t(body[2]) | (std::uint64_t(body[3]) << 32);
        out.a2 = body[2];
        return true;

    case Op::DispatchIndirect:
        if (body == nullptr || body_words < 2u) {
            return false;
        }
        out.kind = NonDrawKind::DispatchIndirect;
        out.a0 = body_words >= 3u ? ReadAddr64(body[0], body[1], 16u, ~0x3u) : 0ull;
        out.a2 = body[0];
        out.a1 = body_words >= 3u ? body[2] : body[1];
        return true;

    case Op::EventWrite: {
        if (body == nullptr || body_words < 1u) {
            return false;
        }
        const std::uint32_t ev_type = body[0] & 0x3Fu;
        const std::uint32_t ev_index = (body[0] >> 8) & 0xFu;
        const bool non_occ =
            ev_type == kSoVgtStreamoutFlush || ev_index != kIndexZpassDone ||
            (ev_type != kPixelPipeStatDump && ev_type != kZpassDone);
        out.kind = NonDrawKind::EventWrite;
        out.flags = RecFlags::PackEvent(ev_type, ev_index, non_occ);
        if (body_words >= 3u) {
            out.a0 = ReadAddr64(body[1], body[2], 16u, ~0x7u);
        }
        return true;
    }

    case Op::EventWriteEop: {
        if (body == nullptr || body_words < 5u) {
            return false;
        }
        const std::uint32_t int_sel = (body[2] >> 24) & 0x3u;
        const std::uint32_t data_sel = (body[2] >> 29) & 0x7u;
        out.kind = NonDrawKind::EventWriteEop;
        out.flags = RecFlags::PackEop(data_sel, int_sel);
        out.a0 = ReadAddr64(body[1], body[2], 16u, ~0x3u);
        out.a1 = data_sel == 1u ? std::uint64_t(body[3])
                                : (std::uint64_t(body[3]) | (std::uint64_t(body[4]) << 32));
        out.a2 = body[0] & 0x3Fu; // eop event type
        return true;
    }

    case Op::EventWriteEos: {
        if (body == nullptr || body_words < 4u) {
            return false;
        }
        out.kind = NonDrawKind::EventWriteEos;
        out.flags = static_cast<std::uint16_t>((body[2] >> 29) & 0x7u);
        out.a0 = ReadAddr64(body[1], body[2], 16u, ~0x3u);
        out.a1 = body[3];
        out.a2 = body[0] & 0x3Fu;
        return true;
    }

    case Op::WaitRegMem: {
        if (body == nullptr || body_words < 6u) {
            return false;
        }
        const std::uint32_t cmp_func = body[0] & 0x7u;
        const bool is_mem = ((body[0] >> 4) & 1u) != 0;
        const bool is_pfp = ((body[0] >> 8) & 1u) != 0;
        out.kind = NonDrawKind::WaitRegMem;
        out.flags = RecFlags::PackWait(cmp_func, is_mem, is_pfp);
        out.a0 = is_mem ? ReadAddr64(body[1], body[2], 32u, ~0x3u)
                        : std::uint64_t(body[1] & 0xFFFFu);
        out.a1 = std::uint64_t(body[3]) | (std::uint64_t(body[4]) << 32);
        out.a2 = body[5];
        return true;
    }

    case Op::DmaData: {
        if (body == nullptr || body_words < 6u) {
            return false;
        }
        const std::uint32_t dst_sel = (body[0] >> 20) & 0x3u;
        const std::uint32_t src_sel = (body[0] >> 29) & 0x3u;
        const bool is_noop = (body[3] == 0x3022Cu);
        out.kind = NonDrawKind::DmaData;
        out.flags = RecFlags::PackDma(dst_sel, src_sel, is_noop);
        out.a0 = ReadAddr64(body[3], body[4]);
        out.a1 = (src_sel == 2u) ? std::uint64_t(body[1]) : ReadAddr64(body[1], body[2]);
        out.a2 = body[5] & 0x1FFFFFu;
        return true;
    }

    case Op::WriteData: {
        if (body == nullptr || body_words < 4u) {
            return false;
        }
        const std::uint32_t data_dwords = body_words - 3u;
        if (data_dwords > 2u) {
            return false; // larger inline writes stay decoded from packet slice
        }
        out.kind = NonDrawKind::WriteDataInline;
        out.flags = static_cast<std::uint16_t>((body[0] >> 8) & 0xFu);
        out.a0 = ReadAddr64(body[1], body[2]);
        out.a1 = std::uint64_t(body[3]) |
                 (data_dwords == 2u ? (std::uint64_t(body[4]) << 32) : 0ull);
        out.a2 = data_dwords * 4u;
        return true;
    }

    case Op::CopyData: {
        if (body == nullptr || body_words < 5u) {
            return false;
        }
        out.kind = NonDrawKind::CopyData;
        out.flags = static_cast<std::uint16_t>((body[0] & 0xFu) | (((body[0] >> 8) & 0xFu) << 4) |
                                               (((body[0] >> 16) & 1u) << 8));
        out.a0 = ReadAddr64(body[3], body[4]);
        out.a1 = ReadAddr64(body[1], body[2]);
        out.a2 = ((body[0] >> 16) & 1u) ? 8u : 4u;
        return true;
    }

    case Op::MemSemaphore: {
        if (body == nullptr || body_words < 2u) {
            return false;
        }
        out.kind = NonDrawKind::MemSemaphore;
        out.flags = static_cast<std::uint16_t>(((body[1] >> 29) & 0x7u) |
                                               (((body[1] >> 20) & 1u) << 4));
        out.a0 = ReadAddr64(body[0], body[1], 8u, ~0x7u);
        return true;
    }

    case Op::AcquireMem: {
        if (body == nullptr || body_words < 6u) {
            return false;
        }
        out.kind = NonDrawKind::AcquireMem;
        out.a0 = (std::uint64_t(body[4] & 0xFFu) << 40) |
                 (std::uint64_t(body[3]) << 8); // CP_COHER_BASE_HI:LO (256B units)
        out.a1 = (std::uint64_t(body[2] & 0xFFu) << 40) |
                 (std::uint64_t(body[1]) << 8); // CP_COHER_SIZE_HI:LO (256B units)
        out.a2 = body[0];                       // CP_COHER_CNTL
        return true;
    }

    case Op::WaitOnCeCounter:
        out.kind = NonDrawKind::WaitOnCe;
        return true;

    case Op::IncrementDeCounter:
        out.kind = NonDrawKind::IncrementDe;
        return true;

    case Op::SetPredication: {
        if (body == nullptr || body_words < 2u) {
            return false;
        }
        out.kind = NonDrawKind::SetPredication;
        out.flags = static_cast<std::uint16_t>(
            ((body[1] >> 16) & 0x7u) | (((body[1] >> 8) & 1u) << 4) |
            (((body[1] >> 12) & 1u) << 5) | (((body[1] >> 31) & 1u) << 6));
        out.a0 = ReadAddr64(body[0], body[1], 8u, ~0x3u);
        return true;
    }

    case Op::ReleaseMem: {
        if (body == nullptr || body_words < 6u) {
            return false;
        }
        const std::uint32_t int_sel = (body[1] >> 24) & 0x7u;
        const std::uint32_t data_sel = (body[1] >> 29) & 0x7u;
        out.kind = NonDrawKind::ReleaseMem;
        out.flags = RecFlags::PackEop(data_sel, int_sel != 0u ? 2u : 0u);
        out.a0 = ReadAddr64(body[2], body[3], 32u, ~0x3u);
        out.a1 = data_sel == 1u ? std::uint64_t(body[4])
                                : (std::uint64_t(body[4]) | (std::uint64_t(body[5]) << 32));
        out.a2 = body[0] & 0x3Fu;
        return true;
    }

    case Op::IndirectBuffer: {
        if (body == nullptr || body_words < 3u) {
            return false;
        }
        out.kind = NonDrawKind::IndirectBufferCall;
        out.flags = static_cast<std::uint16_t>((body[2] >> 20) & 1u); // chain bit
        out.a0 = ReadAddr64(body[0], body[1], 16u, ~0x3u);
        out.a2 = body[2] & 0xFFFFFu;
        return true;
    }

    default:
        return false;
    }
}

bool RecordsMatch(const DcbNonDrawRecord& hook_rec, const DcbNonDrawRecord& pm4_rec) noexcept {
    if (hook_rec.dcb_off != pm4_rec.dcb_off || hook_rec.kind != pm4_rec.kind) {
        return false;
    }
    switch (hook_rec.kind) {
    case NonDrawKind::DispatchDirect:
        if (hook_rec.hook_id == 0u &&
            RecFlags::DispatchIsPredicated(hook_rec.flags) !=
                RecFlags::DispatchIsPredicated(pm4_rec.flags)) {
            return false;
        }
        return hook_rec.a0 == pm4_rec.a0 && hook_rec.a2 == pm4_rec.a2;

    case NonDrawKind::DispatchIndirect:
        if (hook_rec.hook_id == 0u &&
            RecFlags::DispatchIsPredicated(hook_rec.flags) !=
                RecFlags::DispatchIsPredicated(pm4_rec.flags)) {
            return false;
        }
        if (pm4_rec.pkt_dwords >= 4u && hook_rec.a0 != 0ull) {
            return (hook_rec.a0 & ~0x3ull) == (pm4_rec.a0 & ~0x3ull);
        }
        if (hook_rec.hook_id == 0x108A520u && pm4_rec.pkt_dwords >= 4u) {
            return (pm4_rec.a2 & 0x3u) == (hook_rec.a2 & 0x3u);
        }
        return hook_rec.a2 == pm4_rec.a2;

    case NonDrawKind::EventWrite:
        return (hook_rec.flags & 0x3Fu) == (pm4_rec.flags & 0x3Fu);

    case NonDrawKind::EventWriteEop:
        return RecFlags::EopDataSel(hook_rec.flags) == RecFlags::EopDataSel(pm4_rec.flags) &&
               (hook_rec.a0 & ~0x7ull) == (pm4_rec.a0 & ~0x7ull) &&
               (RecFlags::EopDataSel(pm4_rec.flags) == 0u ||
                RecFlags::EopDataSel(pm4_rec.flags) >= 3u || hook_rec.a1 == pm4_rec.a1);

    case NonDrawKind::WaitRegMem:
        return RecFlags::WaitFunc(hook_rec.flags) == RecFlags::WaitFunc(pm4_rec.flags) &&
               RecFlags::WaitIsMemory(hook_rec.flags) == RecFlags::WaitIsMemory(pm4_rec.flags) &&
               hook_rec.a0 == pm4_rec.a0 && hook_rec.a1 == pm4_rec.a1;

    case NonDrawKind::DmaData:
        if (RecFlags::DmaIsNoOp(pm4_rec.flags)) {
            return RecFlags::DmaIsNoOp(hook_rec.flags);
        }
        return RecFlags::DmaDstSel(hook_rec.flags) == RecFlags::DmaDstSel(pm4_rec.flags) &&
               RecFlags::DmaSrcSel(hook_rec.flags) == RecFlags::DmaSrcSel(pm4_rec.flags) &&
               hook_rec.a0 == pm4_rec.a0 && hook_rec.a1 == pm4_rec.a1 &&
               hook_rec.a2 == pm4_rec.a2;

    case NonDrawKind::WriteDataInline:
        return hook_rec.a0 == pm4_rec.a0 && hook_rec.a1 == pm4_rec.a1 &&
               hook_rec.a2 == pm4_rec.a2;

    case NonDrawKind::AcquireMem:
    case NonDrawKind::WaitOnCe:
    case NonDrawKind::IncrementDe:
    case NonDrawKind::PrepareFlip:
        return true;

    case NonDrawKind::SetPredication:
        if (hook_rec.hook_id == 0x1077570u) {
            return (hook_rec.a0 & ~0x3ull) == (pm4_rec.a0 & ~0x3ull);
        }
        return (hook_rec.flags & 0x7u) == (pm4_rec.flags & 0x7u);

    case NonDrawKind::ReleaseMem:
        return RecFlags::EopDataSel(hook_rec.flags) == RecFlags::EopDataSel(pm4_rec.flags) &&
               (RecFlags::EopDataSel(pm4_rec.flags) == 0u ||
                (hook_rec.a0 & ~0x7ull) == (pm4_rec.a0 & ~0x7ull)) &&
               (RecFlags::EopDataSel(pm4_rec.flags) == 0u ||
                RecFlags::EopDataSel(pm4_rec.flags) >= 3u || hook_rec.a1 == pm4_rec.a1);

    case NonDrawKind::IndirectBufferCall:
        return (hook_rec.a0 & ~0x3ull) == (pm4_rec.a0 & ~0x3ull) &&
               hook_rec.a2 == pm4_rec.a2 &&
               (hook_rec.flags & 1u) == (pm4_rec.flags & 1u);

    case NonDrawKind::MemSemaphore:
        return (hook_rec.a0 & ~0x7ull) == (pm4_rec.a0 & ~0x7ull) &&
               ((hook_rec.flags & 0x7u) == 6u) == ((pm4_rec.flags & 0x7u) == 6u);

    case NonDrawKind::EventWriteEos:
        return (hook_rec.flags & 0x7u) == (pm4_rec.flags & 0x7u) &&
               (hook_rec.a0 & ~0x3ull) == (pm4_rec.a0 & ~0x3ull) &&
               ((pm4_rec.flags & 0x7u) != 2u || hook_rec.a1 == pm4_rec.a1);

    default:
        return hook_rec.a0 == pm4_rec.a0 && hook_rec.a1 == pm4_rec.a1 && hook_rec.a2 == pm4_rec.a2;
    }
}

bool EmitChunkRecord(std::uint64_t beginptr, std::uint64_t endptr, std::uint64_t cmdptr,
                     std::uint32_t needed_dwords, DcbNonDrawRecord rec) noexcept {
    if (beginptr == 0 || cmdptr < beginptr || ((cmdptr - beginptr) & 3ull) != 0) {
        return false;
    }
    ChunkStripe& stripe = g_stripes[StripeIndex(beginptr)];
    std::scoped_lock lk{stripe.mutex};

    ChunkStream* target = nullptr;
    ChunkStream* empty_or_lru = &stripe.chunks[0];
    for (ChunkStream& cs : stripe.chunks) {
        if (cs.beginptr == beginptr) {
            target = &cs;
            break;
        }
        if (cs.beginptr == 0) {
            empty_or_lru = &cs;
        } else if (empty_or_lru->beginptr != 0 && cs.last_seq < empty_or_lru->last_seq) {
            empty_or_lru = &cs;
        }
    }
    if (target == nullptr) {
        target = empty_or_lru;
        ClearChunkStream(*target);
        target->beginptr = beginptr;
        target->endptr = endptr;
    } else if (endptr > target->endptr) {
        target->endptr = endptr;
    }
    target->last_seq = ++stripe.use_seq;

    if (endptr != 0 && needed_dwords != 0 &&
        (endptr < cmdptr || (endptr - cmdptr) < std::uint64_t(needed_dwords) * 4u)) {
        // libGnm reserveCallback is about to roll this command onto a fresh DCB chunk.
        target->rollover_hazard = true;
        g_rollover_skips.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    rec.dcb_off = static_cast<std::uint32_t>((cmdptr - beginptr) / 4u);
    if (!AppendToChunk(*target, rec)) {
        return false;
    }
    g_hooks_emitted.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void EmitDcbHookRecord(std::uint64_t dcb_ptr, std::uint32_t needed_dwords,
                       DcbNonDrawRecord rec) noexcept {
    if (!RecordsCaptureWanted() || dcb_ptr == 0 || (dcb_ptr & 0x7u) != 0) {
        return;
    }
    std::uint64_t beginptr = 0;
    std::uint64_t endptr = 0;
    std::uint64_t cmdptr = 0;
    std::memcpy(&beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00), sizeof(std::uint64_t));
    std::memcpy(&endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08), sizeof(std::uint64_t));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10), sizeof(std::uint64_t));
    (void)EmitChunkRecord(beginptr, endptr, cmdptr, needed_dwords, rec);
}

void EmitAddressRecord(std::uint64_t pkt_addr, DcbNonDrawRecord rec) noexcept {
    if (!RecordsCaptureWanted() || pkt_addr == 0 || (pkt_addr & 0x3ull) != 0) {
        return;
    }
    rec.dcb_off = 0;
    {
        std::scoped_lock lk{g_addr_records_mutex};
        if (g_addr_records.size() >= 8192u) {
            g_addr_records.erase(g_addr_records.begin(), g_addr_records.begin() + 4096u);
        }
        g_addr_records.push_back(PendingAddrRecord{pkt_addr, rec});
    }
    g_hooks_emitted.fetch_add(1, std::memory_order_relaxed);
}

void ReplacePatchedFlipRecords(std::uint64_t packet_addr, const std::uint32_t* packet_words,
                               std::uint32_t word_count) noexcept {
    if (!RecordsCaptureWanted() || packet_addr == 0 || packet_words == nullptr || word_count == 0) {
        return;
    }
    const std::uint64_t patch_end = packet_addr + std::uint64_t(word_count) * 4u;

    // 1. Strip any unpatched PrepareFlip reservation in `[packet_addr, patch_end)` from chunk slabs.
    for (ChunkStripe& stripe : g_stripes) {
        std::scoped_lock lk{stripe.mutex};
        for (ChunkStream& cs : stripe.chunks) {
            if (cs.beginptr == 0 || packet_addr < cs.beginptr ||
                (cs.endptr != 0 && packet_addr >= cs.endptr)) {
                continue;
            }
            const auto patch_off_lo = static_cast<std::uint32_t>((packet_addr - cs.beginptr) / 4u);
            const auto patch_off_hi = patch_off_lo + word_count;
            for (DcbRecordSlab* s = cs.head; s != nullptr; s = s->next) {
                std::uint32_t dst = 0;
                for (std::uint32_t k = 0; k < s->used; ++k) {
                    const DcbNonDrawRecord& r = s->items[k];
                    if (r.dcb_off >= patch_off_lo && r.dcb_off < patch_off_hi &&
                        r.kind == NonDrawKind::PrepareFlip) {
                        continue;
                    }
                    if (dst != k) {
                        s->items[dst] = r;
                    }
                    ++dst;
                }
                s->used = dst;
            }
        }
    }

    // 2. Also strip any stale address-keyed records in `[packet_addr, patch_end)` and insert the
    //    decoded patched PM4 sequence (`WriteDataInline`, `PrepareFlip`, `EventWriteEop`, etc.).
    std::vector<PendingAddrRecord> decoded_list;
    decoded_list.reserve(4u);
    std::uint32_t off = 0;
    while (off < word_count) {
        const std::uint32_t hdr = packet_words[off];
        const std::uint32_t type = hdr >> 30;
        if (type == 2u) {
            ++off;
            continue;
        }
        if (type != 3u) {
            break;
        }
        const Header h{hdr};
        const std::uint32_t bw = h.BodyWords();
        if (off + 1u + bw > word_count) {
            break;
        }
        DcbNonDrawRecord rec{};
        if (DecodePm4NonDrawPacket(h.Opcode(), packet_words + off + 1u, bw, 0u, rec)) {
            if (rec.kind == NonDrawKind::DispatchDirect ||
                rec.kind == NonDrawKind::DispatchIndirect) {
                rec.flags |= RecFlags::PackDispatch(h.Predicated());
            }
            rec.hook_id = 0x10784A0u;
            decoded_list.push_back(PendingAddrRecord{
                .pkt_addr = packet_addr + std::uint64_t(off) * 4u,
                .rec = rec,
            });
        }
        off += 1u + bw;
    }

    {
        std::scoped_lock lk{g_addr_records_mutex};
        std::erase_if(g_addr_records, [&](const PendingAddrRecord& ar) {
            return ar.pkt_addr >= packet_addr && ar.pkt_addr < patch_end;
        });
        g_addr_records.insert(g_addr_records.end(), decoded_list.begin(), decoded_list.end());
    }
}

bool TakeSubmittedRecords(std::uint64_t guest_dcb_addr, std::uint32_t dcb_dwords,
                          std::vector<DcbNonDrawRecord>& out_records) noexcept {
    out_records.clear();
    if (guest_dcb_addr == 0 || dcb_dwords == 0) {
        return true;
    }
    const std::uint64_t sub_end = guest_dcb_addr + std::uint64_t(dcb_dwords) * 4u;

    auto try_extract = [&](ChunkStripe& stripe, bool exact_only, bool& found,
                           bool& clean_ok) noexcept {
        std::scoped_lock lk{stripe.mutex};
        for (ChunkStream& cs : stripe.chunks) {
            if (cs.beginptr == 0) {
                continue;
            }
            if (exact_only ? (cs.beginptr != guest_dcb_addr)
                           : !(cs.beginptr <= guest_dcb_addr &&
                               (cs.endptr == 0 || guest_dcb_addr < cs.endptr))) {
                continue;
            }
            found = true;
            clean_ok = !cs.rollover_hazard;
            const std::uint32_t slice_base_off =
                static_cast<std::uint32_t>((guest_dcb_addr - cs.beginptr) / 4u);
            const std::uint32_t slice_end_off = slice_base_off + dcb_dwords;

            std::vector<DcbNonDrawRecord> kept;
            for (DcbRecordSlab* s = cs.head; s != nullptr; s = s->next) {
                for (std::uint32_t i = 0; i < s->used; ++i) {
                    DcbNonDrawRecord r = s->items[i];
                    if (r.dcb_off >= slice_base_off && r.dcb_off < slice_end_off) {
                        r.dcb_off -= slice_base_off;
                        out_records.push_back(r);
                    } else if (r.dcb_off >= slice_end_off) {
                        kept.push_back(r);
                    }
                }
            }
            const bool was_sorted = cs.sorted;
            if (kept.empty()) {
                ClearChunkStream(cs);
            } else {
                const std::uint64_t b = cs.beginptr;
                const std::uint64_t e = cs.endptr;
                const std::uint64_t seq = cs.last_seq;
                ClearChunkStream(cs);
                cs.beginptr = b;
                cs.endptr = e;
                cs.last_seq = seq;
                for (const DcbNonDrawRecord& r : kept) {
                    (void)AppendToChunk(cs, r);
                }
            }
            if (!was_sorted && out_records.size() > 1) {
                std::sort(out_records.begin(), out_records.end(),
                          [](const DcbNonDrawRecord& a, const DcbNonDrawRecord& b) {
                              return a.dcb_off < b.dcb_off;
                          });
            }
            return;
        }
    };

    bool found = false;
    bool clean_ok = true;
    try_extract(g_stripes[StripeIndex(guest_dcb_addr)], true, found, clean_ok);
    if (!found) {
        for (ChunkStripe& stripe : g_stripes) {
            try_extract(stripe, false, found, clean_ok);
            if (found) {
                break;
            }
        }
    }
    {
        std::scoped_lock lk{g_addr_records_mutex};
        if (!g_addr_records.empty()) {
            bool merged_addr = false;
            std::size_t keep_idx = 0;
            for (std::size_t k = 0; k < g_addr_records.size(); ++k) {
                PendingAddrRecord& ar = g_addr_records[k];
                if (ar.pkt_addr >= guest_dcb_addr && ar.pkt_addr < sub_end &&
                    ((ar.pkt_addr - guest_dcb_addr) & 3ull) == 0) {
                    DcbNonDrawRecord r = ar.rec;
                    r.dcb_off = static_cast<std::uint32_t>((ar.pkt_addr - guest_dcb_addr) / 4u);
                    out_records.push_back(r);
                    merged_addr = true;
                } else {
                    if (keep_idx != k) {
                        g_addr_records[keep_idx] = ar;
                    }
                    ++keep_idx;
                }
            }
            g_addr_records.resize(keep_idx);
            if (merged_addr && out_records.size() > 1u) {
                std::sort(out_records.begin(), out_records.end(),
                          [](const DcbNonDrawRecord& a, const DcbNonDrawRecord& b) {
                              return a.dcb_off < b.dcb_off;
                          });
            }
        }
    }
    g_submits_harvested.fetch_add(1, std::memory_order_relaxed);
    return clean_ok;
}

VerifySummary VerifyRecordsAgainstPm4(
    std::span<const std::uint32_t> dcb_words,
    std::span<const DcbNonDrawRecord> hook_records) noexcept {
    VerifySummary sum{};
    sum.hook_records = static_cast<std::uint32_t>(hook_records.size());

    std::vector<DcbNonDrawRecord> pm4_list;
    pm4_list.reserve(hook_records.size() + 8u);

    std::uint32_t i = 0;
    const auto dwords = static_cast<std::uint32_t>(dcb_words.size());
    while (i < dwords) {
        const std::uint32_t hdr = dcb_words[i];
        const std::uint32_t type = hdr >> 30;
        if (type == 2u) {
            ++i;
            continue;
        }
        if (type != 3u) {
            break;
        }
        const Header h{hdr};
        const std::uint32_t body_words = h.BodyWords();
        if (i + 1u + body_words > dwords) {
            break;
        }
        DcbNonDrawRecord decoded{};
        if (DecodePm4NonDrawPacket(h.Opcode(), dcb_words.data() + i + 1u, body_words, i,
                                   decoded)) {
            if (decoded.kind == NonDrawKind::DispatchDirect ||
                decoded.kind == NonDrawKind::DispatchIndirect) {
                decoded.flags |= RecFlags::PackDispatch(h.Predicated());
            }
            pm4_list.push_back(decoded);
        }
        i += 1u + body_words;
    }

    sum.pm4_records = static_cast<std::uint32_t>(pm4_list.size());
    std::size_t hi = 0;
    std::size_t pi = 0;
    while (hi < hook_records.size() && pi < pm4_list.size()) {
        const DcbNonDrawRecord& hr = hook_records[hi];
        const DcbNonDrawRecord& pr = pm4_list[pi];
        if (hr.dcb_off == pr.dcb_off) {
            if (RecordsMatch(hr, pr)) {
                ++sum.matched;
            } else {
                ++sum.field_mismatches;
                sum.exact = false;
                if (g_verify_prints.fetch_add(1, std::memory_order_relaxed) < kMaxVerifyPrints) {
                    std::fprintf(
                        stderr,
                        "ZERO_CP_RECORDS verify mismatch at dcb_off=%u: hook(%s f=0x%x a0=0x%llx "
                        "a1=0x%llx a2=0x%x) vs pm4(%s f=0x%x a0=0x%llx a1=0x%llx a2=0x%x)\n",
                        hr.dcb_off, NonDrawKindName(hr.kind), hr.flags,
                        static_cast<unsigned long long>(hr.a0),
                        static_cast<unsigned long long>(hr.a1), hr.a2,
                        NonDrawKindName(pr.kind), pr.flags,
                        static_cast<unsigned long long>(pr.a0),
                        static_cast<unsigned long long>(pr.a1), pr.a2);
                }
            }
            ++hi;
            ++pi;
        } else if (hr.dcb_off < pr.dcb_off) {
            if (hr.kind != NonDrawKind::PrepareFlip) {
                ++sum.extra_hook;
                sum.exact = false;
                if (g_verify_prints.fetch_add(1, std::memory_order_relaxed) < kMaxVerifyPrints) {
                    std::fprintf(stderr,
                                 "ZERO_CP_RECORDS extra hook record at dcb_off=%u kind=%s\n",
                                 hr.dcb_off, NonDrawKindName(hr.kind));
                }
            }
            ++hi;
        } else {
            ++sum.missing_hook;
            sum.exact = false;
            if (g_verify_prints.fetch_add(1, std::memory_order_relaxed) < kMaxVerifyPrints) {
                std::fprintf(stderr,
                             "ZERO_CP_RECORDS unhooked PM4 non-draw at dcb_off=%u kind=%s\n",
                             pr.dcb_off, NonDrawKindName(pr.kind));
            }
            ++pi;
        }
    }
    while (hi < hook_records.size()) {
        if (hook_records[hi].kind != NonDrawKind::PrepareFlip) {
            ++sum.extra_hook;
            sum.exact = false;
        }
        ++hi;
    }
    while (pi < pm4_list.size()) {
        ++sum.missing_hook;
        sum.exact = false;
        if (g_verify_prints.fetch_add(1, std::memory_order_relaxed) < kMaxVerifyPrints) {
            std::fprintf(stderr, "ZERO_CP_RECORDS unhooked PM4 non-draw at dcb_off=%u kind=%s\n",
                         pm4_list[pi].dcb_off, NonDrawKindName(pm4_list[pi].kind));
        }
        ++pi;
    }

    g_submits_verified.fetch_add(1, std::memory_order_relaxed);
    g_records_matched.fetch_add(sum.matched, std::memory_order_relaxed);
    g_missing_hook.fetch_add(sum.missing_hook, std::memory_order_relaxed);
    g_extra_hook.fetch_add(sum.extra_hook, std::memory_order_relaxed);
    g_field_mismatches.fetch_add(sum.field_mismatches, std::memory_order_relaxed);
    return sum;
}

bool OnSubmitGfxRecords(std::uint64_t guest_dcb_addr, std::span<const std::uint32_t> dcb_words,
                        std::vector<DcbNonDrawRecord>& out_records) noexcept {
    if (!RecordsCaptureWanted()) {
        out_records.clear();
        return false;
    }
    const bool clean = TakeSubmittedRecords(
        guest_dcb_addr, static_cast<std::uint32_t>(dcb_words.size()), out_records);
    if (RecordsVerify() && !dcb_words.empty()) {
        (void)VerifyRecordsAgainstPm4(dcb_words, out_records);
    }
    return clean;
}

bool DecodePm4CcbPacket(Op op, const std::uint32_t* body, std::uint32_t body_words,
                        std::uint32_t ccb_off, CcbHookRecord& out) noexcept {
    out = {};
    out.ccb_off = ccb_off;
    out.pkt_dwords = static_cast<std::uint8_t>(std::min<std::uint32_t>(1u + body_words, 255u));

    switch (op) {
    case Op::WriteConstRam: {
        if (body == nullptr || body_words < 2u) {
            return false;
        }
        const std::uint32_t write_dwords = body_words - 1u;
        out.kind = CcbOpKind::WriteConstRam;
        out.a1 = body[0] & 0xFFFFu;
        out.a2 = write_dwords;
        out.a0 = std::uint64_t(body[1]) |
                 (write_dwords >= 2u ? (std::uint64_t(body[2]) << 32) : 0ull);
        return true;
    }

    case Op::DumpConstRam: {
        if (body == nullptr || body_words < 4u) {
            return false;
        }
        out.kind = CcbOpKind::DumpConstRam;
        out.a0 = ReadAddr64(body[2], body[3], 16u, ~0u);
        out.a1 = body[0] & 0xFFFFu;
        out.a2 = body[1] & 0x7FFFu;
        return true;
    }

    case Op::DumpConstRamOffset: {
        if (body == nullptr || body_words < 3u) {
            return false;
        }
        out.kind = CcbOpKind::DumpConstRamOffset;
        out.a0 = body[2];
        out.a1 = body[0] & 0xFFFFu;
        out.a2 = body[1] & 0x7FFFu;
        return true;
    }

    case Op::IncrementCeCounter:
        if (body == nullptr || body_words < 1u) {
            return false;
        }
        out.kind = CcbOpKind::IncrementCeCounter;
        out.a2 = body[0];
        return true;

    case Op::WaitOnDeCounterDiff:
        if (body == nullptr || body_words < 1u) {
            return false;
        }
        out.kind = CcbOpKind::WaitOnDeCounterDiff;
        out.a2 = body[0];
        return true;

    case Op::SetBase:
        if (body == nullptr || body_words < 3u || (body[0] & 0xFu) != 2u) {
            return false;
        }
        out.kind = CcbOpKind::SetCeBase;
        out.a0 = ReadAddr64(body[1], body[2], 16u, ~0x3u);
        return true;

    case Op::IndirectBufferConst:
        if (body == nullptr || body_words < 3u) {
            return false;
        }
        out.kind = CcbOpKind::IndirectBufferConst;
        out.flags = static_cast<std::uint16_t>((body[2] >> 20) & 1u);
        out.a0 = ReadAddr64(body[0], body[1], 16u, ~0x3u);
        out.a2 = body[2] & 0xFFFFFu;
        return true;

    default:
        return false;
    }
}

bool CcbRecordsMatch(const CcbHookRecord& hook_rec, const CcbHookRecord& pm4_rec) noexcept {
    if (hook_rec.ccb_off != pm4_rec.ccb_off || hook_rec.kind != pm4_rec.kind) {
        return false;
    }
    switch (hook_rec.kind) {
    case CcbOpKind::WriteConstRam:
        if (hook_rec.a1 != pm4_rec.a1 || hook_rec.a2 != pm4_rec.a2) {
            return false;
        }
        if ((hook_rec.flags & 1u) != 0u || hook_rec.a2 == 0u) {
            return true; // allocateCpRamWrite (0x11fd3e0): caller populates payload after hook
        }
        return hook_rec.a2 == 1u ? (static_cast<std::uint32_t>(hook_rec.a0) ==
                                    static_cast<std::uint32_t>(pm4_rec.a0))
                                 : (hook_rec.a0 == pm4_rec.a0);

    case CcbOpKind::DumpConstRam:
        return (hook_rec.a0 & 0xFFFFFFFFFFFFull) == (pm4_rec.a0 & 0xFFFFFFFFFFFFull) &&
               hook_rec.a1 == pm4_rec.a1 && hook_rec.a2 == pm4_rec.a2;

    case CcbOpKind::DumpConstRamOffset:
        return hook_rec.a0 == pm4_rec.a0 && hook_rec.a1 == pm4_rec.a1 &&
               hook_rec.a2 == pm4_rec.a2;

    case CcbOpKind::IncrementCeCounter:
        return hook_rec.a2 == 0u || hook_rec.a2 == pm4_rec.a2;

    case CcbOpKind::WaitOnDeCounterDiff:
        return hook_rec.a2 == pm4_rec.a2;

    case CcbOpKind::SetCeBase:
        return (hook_rec.a0 & ~0x3ull) == (pm4_rec.a0 & ~0x3ull);

    case CcbOpKind::IndirectBufferConst:
        return (hook_rec.a0 & ~0x3ull) == (pm4_rec.a0 & ~0x3ull) &&
               hook_rec.a2 == pm4_rec.a2 &&
               (hook_rec.flags & 1u) == (pm4_rec.flags & 1u);

    case CcbOpKind::None:
        return true;
    }
    return false;
}

bool EmitCcbChunkRecord(std::uint64_t beginptr, std::uint64_t endptr, std::uint64_t cmdptr,
                        std::uint32_t needed_dwords, CcbHookRecord rec) noexcept {
    if (beginptr == 0 || cmdptr < beginptr || ((cmdptr - beginptr) & 3ull) != 0) {
        return false;
    }
    CcbChunkStripe& stripe = g_ccb_stripes[StripeIndex(beginptr)];
    std::scoped_lock lk{stripe.mutex};

    CcbChunkStream* target = nullptr;
    CcbChunkStream* empty_or_lru = &stripe.chunks[0];
    for (CcbChunkStream& cs : stripe.chunks) {
        if (cs.beginptr == beginptr) {
            target = &cs;
            break;
        }
        if (cs.beginptr == 0) {
            empty_or_lru = &cs;
        } else if (empty_or_lru->beginptr != 0 && cs.last_seq < empty_or_lru->last_seq) {
            empty_or_lru = &cs;
        }
    }
    if (target == nullptr) {
        target = empty_or_lru;
        target->items.clear();
        target->beginptr = beginptr;
        target->endptr = endptr;
        target->last_off = 0;
        target->sorted = true;
        target->rollover_hazard = false;
    } else if (endptr > target->endptr) {
        target->endptr = endptr;
    }
    target->last_seq = ++stripe.use_seq;

    if (endptr != 0 && needed_dwords != 0 &&
        (endptr < cmdptr || (endptr - cmdptr) < std::uint64_t(needed_dwords) * 4u)) {
        target->rollover_hazard = true;
        g_rollover_skips.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    rec.ccb_off = static_cast<std::uint32_t>((cmdptr - beginptr) / 4u);
    if (!target->items.empty() && rec.ccb_off < target->last_off) {
        target->sorted = false;
    }
    target->last_off = rec.ccb_off;
    target->items.push_back(rec);
    g_ccb_hooks_emitted.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void EmitCcbHookRecord(std::uint64_t ccb_ptr, std::uint32_t needed_dwords,
                       CcbHookRecord rec) noexcept {
    if (!RecordsCaptureWanted() || ccb_ptr == 0 || (ccb_ptr & 0x7u) != 0) {
        return;
    }
    std::uint64_t beginptr = 0;
    std::uint64_t endptr = 0;
    std::uint64_t cmdptr = 0;
    std::memcpy(&beginptr, reinterpret_cast<const void*>(ccb_ptr + 0x00), sizeof(std::uint64_t));
    std::memcpy(&endptr, reinterpret_cast<const void*>(ccb_ptr + 0x08), sizeof(std::uint64_t));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(ccb_ptr + 0x10), sizeof(std::uint64_t));
    (void)EmitCcbChunkRecord(beginptr, endptr, cmdptr, needed_dwords, rec);
}

bool TakeSubmittedCcbRecords(std::uint64_t guest_ccb_addr, std::uint32_t ccb_dwords,
                             std::vector<CcbHookRecord>& out_records) noexcept {
    out_records.clear();
    if (guest_ccb_addr == 0 || ccb_dwords == 0) {
        return true;
    }

    auto try_extract = [&](CcbChunkStripe& stripe, bool exact_only, bool& found,
                           bool& clean_ok) noexcept {
        std::scoped_lock lk{stripe.mutex};
        for (CcbChunkStream& cs : stripe.chunks) {
            if (cs.beginptr == 0) {
                continue;
            }
            if (exact_only ? (cs.beginptr != guest_ccb_addr)
                           : !(cs.beginptr <= guest_ccb_addr &&
                               (cs.endptr == 0 || guest_ccb_addr < cs.endptr))) {
                continue;
            }
            found = true;
            clean_ok = !cs.rollover_hazard;
            const std::uint32_t slice_base_off =
                static_cast<std::uint32_t>((guest_ccb_addr - cs.beginptr) / 4u);
            const std::uint32_t slice_end_off = slice_base_off + ccb_dwords;

            std::vector<CcbHookRecord> kept;
            for (CcbHookRecord r : cs.items) {
                if (r.ccb_off >= slice_base_off && r.ccb_off < slice_end_off) {
                    r.ccb_off -= slice_base_off;
                    out_records.push_back(r);
                } else if (r.ccb_off >= slice_end_off) {
                    kept.push_back(r);
                }
            }
            const bool was_sorted = cs.sorted;
            if (kept.empty()) {
                cs.items.clear();
                cs.beginptr = 0;
                cs.endptr = 0;
                cs.last_seq = 0;
                cs.last_off = 0;
                cs.sorted = true;
                cs.rollover_hazard = false;
            } else {
                cs.items = std::move(kept);
                cs.last_off = cs.items.back().ccb_off;
            }
            if (!was_sorted && out_records.size() > 1u) {
                std::sort(out_records.begin(), out_records.end(),
                          [](const CcbHookRecord& a, const CcbHookRecord& b) {
                              return a.ccb_off < b.ccb_off;
                          });
            }
            return;
        }
    };

    bool found = false;
    bool clean_ok = true;
    try_extract(g_ccb_stripes[StripeIndex(guest_ccb_addr)], true, found, clean_ok);
    if (!found) {
        for (CcbChunkStripe& stripe : g_ccb_stripes) {
            try_extract(stripe, false, found, clean_ok);
            if (found) {
                break;
            }
        }
    }
    g_ccb_submits_harvested.fetch_add(1, std::memory_order_relaxed);
    return clean_ok;
}

VerifySummary VerifyCcbRecordsAgainstPm4(
    std::span<const std::uint32_t> ccb_words,
    std::span<const CcbHookRecord> hook_records) noexcept {
    VerifySummary sum{};
    sum.hook_records = static_cast<std::uint32_t>(hook_records.size());

    std::vector<CcbHookRecord> pm4_list;
    pm4_list.reserve(hook_records.size() + 8u);

    std::uint32_t i = 0;
    const auto dwords = static_cast<std::uint32_t>(ccb_words.size());
    while (i < dwords) {
        const std::uint32_t hdr = ccb_words[i];
        const std::uint32_t type = hdr >> 30;
        if (type == 2u) {
            ++i;
            continue;
        }
        if (type != 3u) {
            break;
        }
        const Header h{hdr};
        const std::uint32_t body_words = h.BodyWords();
        if (i + 1u + body_words > dwords) {
            break;
        }
        CcbHookRecord decoded{};
        if (DecodePm4CcbPacket(h.Opcode(), ccb_words.data() + i + 1u, body_words, i, decoded)) {
            pm4_list.push_back(decoded);
        }
        i += 1u + body_words;
    }

    sum.pm4_records = static_cast<std::uint32_t>(pm4_list.size());
    std::size_t hi = 0;
    std::size_t pi = 0;
    while (hi < hook_records.size() && pi < pm4_list.size()) {
        const CcbHookRecord& hr = hook_records[hi];
        const CcbHookRecord& pr = pm4_list[pi];
        if (hr.ccb_off == pr.ccb_off) {
            if (CcbRecordsMatch(hr, pr)) {
                ++sum.matched;
            } else {
                ++sum.field_mismatches;
                sum.exact = false;
                if (g_verify_prints.fetch_add(1, std::memory_order_relaxed) < kMaxVerifyPrints) {
                    std::fprintf(
                        stderr,
                        "ZERO_CP_RECORDS CCB mismatch at ccb_off=%u: hook(%s f=0x%x a0=0x%llx "
                        "a1=0x%llx a2=0x%x) vs pm4(%s f=0x%x a0=0x%llx a1=0x%llx a2=0x%x)\n",
                        hr.ccb_off, CcbOpKindName(hr.kind), hr.flags,
                        static_cast<unsigned long long>(hr.a0),
                        static_cast<unsigned long long>(hr.a1), hr.a2,
                        CcbOpKindName(pr.kind), pr.flags,
                        static_cast<unsigned long long>(pr.a0),
                        static_cast<unsigned long long>(pr.a1), pr.a2);
                }
            }
            ++hi;
            ++pi;
        } else if (hr.ccb_off < pr.ccb_off) {
            ++sum.extra_hook;
            sum.exact = false;
            ++hi;
        } else {
            ++sum.missing_hook;
            sum.exact = false;
            ++pi;
        }
    }
    while (hi < hook_records.size()) {
        ++sum.extra_hook;
        sum.exact = false;
        ++hi;
    }
    while (pi < pm4_list.size()) {
        ++sum.missing_hook;
        sum.exact = false;
        ++pi;
    }

    g_ccb_records_matched.fetch_add(sum.matched, std::memory_order_relaxed);
    g_ccb_mismatches.fetch_add(sum.missing_hook + sum.extra_hook + sum.field_mismatches,
                               std::memory_order_relaxed);
    return sum;
}

bool OnSubmitGfxCcbRecords(std::uint64_t guest_ccb_addr, std::span<const std::uint32_t> ccb_words,
                           std::vector<CcbHookRecord>& out_records) noexcept {
    if (!RecordsCaptureWanted() || ccb_words.empty()) {
        out_records.clear();
        return true;
    }
    const bool clean = TakeSubmittedCcbRecords(
        guest_ccb_addr, static_cast<std::uint32_t>(ccb_words.size()), out_records);
    if (RecordsVerify()) {
        (void)VerifyCcbRecordsAgainstPm4(ccb_words, out_records);
    }
    return clean;
}

ZeroCpRecordStats GetRecordStats() noexcept {
    std::uint64_t alloc = 0;
    std::uint64_t recycled = 0;
    {
        std::scoped_lock lk{g_arena_mutex};
        alloc = g_global_arena.AllocatedSlabs();
        recycled = g_global_arena.RecycledHits();
    }
    return {
        .hooks_emitted = g_hooks_emitted.load(std::memory_order_relaxed),
        .rollover_skips = g_rollover_skips.load(std::memory_order_relaxed),
        .submits_harvested = g_submits_harvested.load(std::memory_order_relaxed),
        .submits_verified = g_submits_verified.load(std::memory_order_relaxed),
        .records_matched = g_records_matched.load(std::memory_order_relaxed),
        .missing_hook_records = g_missing_hook.load(std::memory_order_relaxed),
        .extra_hook_records = g_extra_hook.load(std::memory_order_relaxed),
        .field_mismatches = g_field_mismatches.load(std::memory_order_relaxed),
        .slabs_allocated = alloc,
        .slabs_recycled = recycled,
        .ccb_hooks_emitted = g_ccb_hooks_emitted.load(std::memory_order_relaxed),
        .ccb_submits_harvested = g_ccb_submits_harvested.load(std::memory_order_relaxed),
        .ccb_records_matched = g_ccb_records_matched.load(std::memory_order_relaxed),
        .ccb_mismatches = g_ccb_mismatches.load(std::memory_order_relaxed),
    };
}

void ResetRecordStateForTest() noexcept {
    for (ChunkStripe& stripe : g_stripes) {
        std::scoped_lock lk{stripe.mutex};
        for (ChunkStream& cs : stripe.chunks) {
            ClearChunkStream(cs);
        }
        stripe.use_seq = 0;
    }
    for (CcbChunkStripe& stripe : g_ccb_stripes) {
        std::scoped_lock lk{stripe.mutex};
        for (CcbChunkStream& cs : stripe.chunks) {
            cs.items.clear();
            cs.beginptr = 0;
            cs.endptr = 0;
            cs.last_seq = 0;
            cs.last_off = 0;
            cs.sorted = true;
            cs.rollover_hazard = false;
        }
        stripe.use_seq = 0;
    }
    {
        std::scoped_lock lk{g_addr_records_mutex};
        g_addr_records.clear();
    }
    g_tls_published_spans = {};
    g_hooks_emitted.store(0, std::memory_order_relaxed);
    g_rollover_skips.store(0, std::memory_order_relaxed);
    g_submits_harvested.store(0, std::memory_order_relaxed);
    g_submits_verified.store(0, std::memory_order_relaxed);
    g_records_matched.store(0, std::memory_order_relaxed);
    g_missing_hook.store(0, std::memory_order_relaxed);
    g_extra_hook.store(0, std::memory_order_relaxed);
    g_field_mismatches.store(0, std::memory_order_relaxed);
    g_ccb_hooks_emitted.store(0, std::memory_order_relaxed);
    g_ccb_submits_harvested.store(0, std::memory_order_relaxed);
    g_ccb_records_matched.store(0, std::memory_order_relaxed);
    g_ccb_mismatches.store(0, std::memory_order_relaxed);
    g_verify_prints.store(0, std::memory_order_relaxed);
}

void ReportZeroCpRecords() noexcept {
    if (!RecordsCaptureWanted()) {
        return;
    }
    const ZeroCpRecordStats s = GetRecordStats();
    std::printf(
        "Zero-CP records (%s): emitted %llu (rollover skips %llu), submits %llu (verified %llu), "
        "matched %llu, missing %llu, extra %llu, mismatches %llu, "
        "ccb %llu emitted / %llu matched / %llu mism, slabs %llu alloc / %llu recycled\n",
        RecordsVerify() ? "verify" : "on",
        static_cast<unsigned long long>(s.hooks_emitted),
        static_cast<unsigned long long>(s.rollover_skips),
        static_cast<unsigned long long>(s.submits_harvested),
        static_cast<unsigned long long>(s.submits_verified),
        static_cast<unsigned long long>(s.records_matched),
        static_cast<unsigned long long>(s.missing_hook_records),
        static_cast<unsigned long long>(s.extra_hook_records),
        static_cast<unsigned long long>(s.field_mismatches),
        static_cast<unsigned long long>(s.ccb_hooks_emitted),
        static_cast<unsigned long long>(s.ccb_records_matched),
        static_cast<unsigned long long>(s.ccb_mismatches),
        static_cast<unsigned long long>(s.slabs_allocated),
        static_cast<unsigned long long>(s.slabs_recycled));
}

} // namespace BbCp::ZeroCp
