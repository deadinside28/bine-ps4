// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_GNM_READY_CAPTURE=shadow hook-side capture, summaries, record publishing, and pass stream.
#include "gnm_state_internal.h"

namespace BbGnmShadow {
namespace Detail {

std::atomic<bool> capture_enabled{false};
std::atomic<bool> capture_async{false};
std::atomic<u32> capture_version{1};
thread_local CaptureState* capture_sink = nullptr;
std::array<u32, ITracked> capture_defaults{};
State stitched_context;

std::atomic<u64> capture_hook_cycles{0};
std::atomic<u64> capture_hook_calls{0};
static thread_local u64 tls_capture_cycles = 0;
static thread_local u32 tls_capture_calls = 0;
std::atomic<u64> capture_submit_cycles{0};
std::atomic<u64> capture_submissions{0};
std::atomic<u64> capture_queue_cycles{0};
std::atomic<u64> capture_queue_jobs{0};
std::atomic<u64> capture_wait_timeouts{0};
std::atomic<u64> capture_submit_misses{0};
std::atomic<u64> capture_submit_overrun{0};
std::atomic<u64> capture_resubmits{0};
std::atomic<u64> capture_overflow_cbs{0};
std::atomic<u64> capture_ranges_skipped{0};
std::atomic<u64> capture_draws{0};
std::atomic<u64> capture_published{0};
std::atomic<u64> capture_record_cycles{0};
std::atomic<u64> capture_record_calls{0};
std::atomic<u64> capture_nested{0};
std::atomic<u64> capture_nested_draws{0};
std::atomic<u64> capture_lookup_false{0};
std::atomic<u64> capture_no_record_other_stamp{0};
std::atomic<u64> capture_any_stamp_scans{0};
std::atomic<u64> capture_matched_submissions{0};
std::atomic<u64> capture_publish_full{0};
std::atomic<u64> capture_base_bad{0};

std::atomic<PassDrawSink> pass_draw_sink{nullptr};
std::atomic<PassEventSink> pass_event_sink{nullptr};
std::atomic<PassTaskSink> pass_task_sink{nullptr};
std::atomic<bool> pass_extended{false};
std::atomic<bool> pass_admit{false};
std::atomic<bool> fold_admit{false};
std::atomic<const FoldRecordHooks*> fold_record_hooks{nullptr};
std::atomic<u64> pass_draws_published{0};
std::atomic<u64> pass_events_published{0};
static std::atomic<u64> pass_tasks_published{0};
static std::atomic<u64> pass_tasks_unplaced{0};
std::atomic<u64> pass_sink_cycles{0};
static thread_local u64 port_task_stamp = 0;
static thread_local u64 port_task_packet = 0;
std::mutex pass_pending_mutex;
std::vector<PendingPassSubmission> pass_pending;

CaptureStat capture_stat;

std::atomic<u64> capture_gen_serial{0};
std::atomic<u64> capture_v2_new_gens{0};
std::atomic<u64> capture_v2_evicted{0};
std::atomic<u64> capture_v2_markers{0};
std::atomic<u64> capture_v2_marker_miss{0};
std::atomic<u64> capture_v2_no_gen{0};
std::atomic<u64> capture_v2_fold_stops{0};
std::atomic<u64> capture_v2_prefix_skips{0};
std::atomic<u64> capture_v2_extra_folds{0};
std::atomic<u64> capture_v2_ib_folds{0};
std::atomic<u64> capture_v2_draws{0};
std::atomic<u64> capture_v2_nomarker{0};
std::atomic<u64> capture_v2_gen_bad{0};
std::atomic<u64> capture_v2_folds{0};
std::atomic<u64> capture_v2_indirect{0};
std::atomic<u64> capture_summary_calls{0};
std::atomic<u64> capture_summary_ops{0};
std::atomic<u64> capture_summary_bad[kSummaryBadCount];
std::atomic<u64> capture_summary_miss[kSummaryMissCount];
std::atomic<u64> capture_summary_folds{0};
std::atomic<u64> capture_summary_tails{0};
std::atomic<u64> capture_summary_compared{0};
std::atomic<u64> capture_summary_draw_diff[4];
std::atomic<u64> capture_v2_gen_shown{0};
std::atomic<u64> capture_v2_lookup_shown{0};
std::atomic<u64> capture_v2_miss_shown{0};

namespace {

std::array<CaptureMarker, kCaptureMarkerSlots> capture_marker_ring{};
std::array<std::atomic<u32>, kCaptureMarkerSlots> capture_marker_index{};
std::atomic<u32> capture_marker_serial{0};

inline u32 MarkerHash(u64 packet) {
    return u32((packet >> 2) * 0x9E3779B1u >> 16) & (kCaptureMarkerSlots - 1);
}

void MarkDrawPacket(u64 packet, u32 op, u32 kind, u32 count, u64 addr) {
    const u32 slot = capture_marker_serial.fetch_add(1, std::memory_order_relaxed) &
                     (kCaptureMarkerSlots - 1);
    CaptureMarker& marker = capture_marker_ring[slot];
    marker.packet = packet;
    marker.op = u16(op);
    marker.kind = u8(kind);
    marker.count = count;
    marker.addr = addr;
    capture_marker_index[MarkerHash(packet)].store(slot + 1, std::memory_order_release);
}

constexpr u32 kRecordLibBucketsBase = 1 << 15;
constexpr u32 kRecordLibBucketsWide = 1 << 16;
constexpr u32 kRecordLibWaysBase = 4;
constexpr u32 kRecordLibWaysWide = 8;

[[nodiscard]] bool RecordLibWide() noexcept {
#if !defined(BB_GNM_STATE_TEST)
    return BbGnmAdmitContracts::Enabled();
#else
    return false;
#endif
}

template <u32 Ways>
struct RecordLibBucketT {
    std::atomic<u64> addrs[Ways]{};
    std::atomic<u32> next{0};
};

template <u32 Buckets, u32 Ways>
struct RecordLibSet {
    using Bucket = RecordLibBucketT<Ways>;

    static std::atomic<Bucket*>& TablePtr() noexcept {
        static std::atomic<Bucket*> ptr{nullptr};
        return ptr;
    }

    static Bucket* Table() {
        Bucket* cur = TablePtr().load(std::memory_order_acquire);
        if (cur != nullptr) [[likely]] {
            return cur;
        }
        auto* fresh = new Bucket[Buckets]();
        Bucket* expected = nullptr;
        if (TablePtr().compare_exchange_strong(expected, fresh, std::memory_order_acq_rel,
                                               std::memory_order_acquire)) {
            return fresh;
        }
        delete[] fresh;
        return expected;
    }

    [[nodiscard]] static Bucket& At(u64 addr) {
        u64 h = (addr >> 2) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        return Table()[static_cast<u32>(h >> 32) & (Buckets - 1)];
    }

    [[nodiscard]] static bool Noted(u64 addr) {
        Bucket* const tbl = TablePtr().load(std::memory_order_acquire);
        if (tbl == nullptr) {
            return false;
        }
        u64 h = (addr >> 2) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        const Bucket& bucket = tbl[static_cast<u32>(h >> 32) & (Buckets - 1)];
        for (u32 w = 0; w < Ways; ++w) {
            if (bucket.addrs[w].load(std::memory_order_acquire) == addr) {
                return true;
            }
        }
        return false;
    }

    static void Note(u64 addr) {
        Bucket& bucket = At(addr);
        for (u32 w = 0; w < Ways; ++w) {
            if (bucket.addrs[w].load(std::memory_order_relaxed) == addr) {
                return;
            }
        }
        const u32 way = bucket.next.fetch_add(1, std::memory_order_relaxed) % Ways;
        bucket.addrs[way].store(addr, std::memory_order_release);
    }

    static void ClearForTest() noexcept {
        Bucket* const tbl = TablePtr().load(std::memory_order_acquire);
        if (tbl == nullptr) {
            return;
        }
        for (u32 i = 0; i < Buckets; ++i) {
            for (u32 w = 0; w < Ways; ++w) {
                tbl[i].addrs[w].store(0, std::memory_order_relaxed);
            }
            tbl[i].next.store(0, std::memory_order_relaxed);
        }
    }
};

using RecordLibBase = RecordLibSet<kRecordLibBucketsBase, kRecordLibWaysBase>;
using RecordLibWideSet = RecordLibSet<kRecordLibBucketsWide, kRecordLibWaysWide>;

constexpr u32 kShadowTicketSlots = 64u;
constexpr u32 kShadowTicketRingCap = 1024u;
constexpr u32 kShadowTicketRingMask = kShadowTicketRingCap - 1u;

struct alignas(64) ShadowTicketThreadSlot {
    std::atomic<bool> in_use{false};
    alignas(64) std::atomic<u64> write_seq{0};
    alignas(64) std::atomic<u64> read_seq{0};
    std::mutex drain_mutex;
    std::array<std::atomic<u64>, kShadowTicketRingCap> entries{};
};

std::array<std::atomic<ShadowTicketThreadSlot*>, kShadowTicketSlots> g_shadow_ticket_pool{};
std::atomic<u32> g_shadow_ticket_bound{0};
constinit thread_local ShadowTicketThreadSlot* tls_shadow_ticket_slot = nullptr;

[[nodiscard]] inline bool ShadowTicketOptEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GNM_LIB_TICKET_OPT");
    return enabled;
}

inline void InsertShadowTicketGlobal(u64 addr) {
    if (RecordLibWide()) {
        RecordLibWideSet::Note(addr);
    } else {
        RecordLibBase::Note(addr);
    }
}

void DrainShadowTicketSlot(ShadowTicketThreadSlot& slot) noexcept {
    if (slot.read_seq.load(std::memory_order_acquire) ==
        slot.write_seq.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lock{slot.drain_mutex};
    u64 r = slot.read_seq.load(std::memory_order_relaxed);
    const u64 w = slot.write_seq.load(std::memory_order_acquire);
    while (r < w) {
        const u64 addr = slot.entries[r & kShadowTicketRingMask].load(std::memory_order_relaxed);
        InsertShadowTicketGlobal(addr);
        ++r;
    }
    slot.read_seq.store(w, std::memory_order_release);
}

constinit thread_local bool tls_shadow_ticket_slot_destroyed = false;

[[gnu::noinline]] ShadowTicketThreadSlot* AcquireShadowTicketSlotSlow() noexcept {
    if (tls_shadow_ticket_slot_destroyed) [[unlikely]] {
        return nullptr;
    }
    struct SlotExitGuard {
        ShadowTicketThreadSlot* slot = nullptr;
        ~SlotExitGuard() {
            tls_shadow_ticket_slot_destroyed = true;
            if (slot != nullptr) {
                DrainShadowTicketSlot(*slot);
                tls_shadow_ticket_slot = nullptr;
                slot->in_use.store(false, std::memory_order_release);
                slot = nullptr;
            }
        }
    };
    thread_local SlotExitGuard guard;
    for (u32 i = 0; i < kShadowTicketSlots; ++i) {
        ShadowTicketThreadSlot* slot = g_shadow_ticket_pool[i].load(std::memory_order_acquire);
        if (slot == nullptr) {
            auto* fresh = new ShadowTicketThreadSlot{};
            fresh->in_use.store(true, std::memory_order_relaxed);
            ShadowTicketThreadSlot* expected = nullptr;
            if (g_shadow_ticket_pool[i].compare_exchange_strong(
                    expected, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
                u32 prev = g_shadow_ticket_bound.load(std::memory_order_relaxed);
                while (prev < i + 1u &&
                       !g_shadow_ticket_bound.compare_exchange_weak(
                           prev, i + 1u, std::memory_order_release, std::memory_order_relaxed)) {
                }
                tls_shadow_ticket_slot = fresh;
                guard.slot = fresh;
                return fresh;
            }
            delete fresh;
            slot = expected;
        }
        if (!slot->in_use.exchange(true, std::memory_order_acq_rel)) {
            tls_shadow_ticket_slot = slot;
            guard.slot = slot;
            return slot;
        }
    }
    return nullptr;
}

inline void PushShadowTicket(u64 addr) {
    ShadowTicketThreadSlot* slot = tls_shadow_ticket_slot;
    if (slot == nullptr) [[unlikely]] {
        slot = AcquireShadowTicketSlotSlow();
    }
    if (slot == nullptr) [[unlikely]] {
        InsertShadowTicketGlobal(addr);
        return;
    }
    const u64 wseq = slot->write_seq.load(std::memory_order_relaxed);
    u64 rseq = slot->read_seq.load(std::memory_order_acquire);
    if (wseq - rseq >= kShadowTicketRingCap) [[unlikely]] {
        DrainShadowTicketSlot(*slot);
        rseq = slot->read_seq.load(std::memory_order_acquire);
        if (wseq - rseq >= kShadowTicketRingCap) {
            InsertShadowTicketGlobal(addr);
            return;
        }
    }
    slot->entries[wseq & kShadowTicketRingMask].store(addr, std::memory_order_relaxed);
    slot->write_seq.store(wseq + 1u, std::memory_order_release);
}

[[nodiscard]] bool RecordLibNoted(u64 guest_write_addr) {
    const u64 addr = guest_write_addr & 0xFFFFFFFFFFFFull;
    if (addr == 0) {
        return false;
    }
    const bool wide = RecordLibWide();
    if (wide ? RecordLibWideSet::Noted(addr) : RecordLibBase::Noted(addr)) {
        return true;
    }
    if (ShadowTicketOptEnabled() && g_shadow_ticket_bound.load(std::memory_order_acquire) != 0) {
        FlushShadowLibTickets();
        return wide ? RecordLibWideSet::Noted(addr) : RecordLibBase::Noted(addr);
    }
    return false;
}

void NoteRecordedLibWord(State& state, u32 index, bool from_lib) {
    const auto update = [&](u16& mask, u32 base) {
        const u16 bit = static_cast<u16>(1u << (index - base));
        mask = from_lib ? u16(mask | bit) : u16(mask & ~bit);
    };
    if (index >= 0x0C && index < 0x0C + 16) {
        update(state.ps_ud_lib, 0x0C);
    } else if (index >= 0x4C && index < 0x4C + 16) {
        update(state.vs_ud_lib, 0x4C);
    } else if (index >= 0x8C && index < 0x8C + 16) {
        update(state.gs_ud_lib, 0x8C);
    } else if (index >= 0xCC && index < 0xCC + 16) {
        update(state.es_ud_lib, 0xCC);
    } else if (index >= 0x10C && index < 0x10C + 16) {
        update(state.hs_ud_lib, 0x10C);
    } else if (index >= 0x14C && index < 0x14C + 16) {
        update(state.ls_ud_lib, 0x14C);
    }
}

CaptureState* CaptureBegin(DcbState& dcb, u64 cb, u64 before, bool& fresh, u64 offset) {
    fresh = false;
    u64 base = 0;
    std::memcpy(&base, reinterpret_cast<const void*>(cb), sizeof(base));
    if (base == 0 || before < base || before - base > (1u << 26)) {
        if (capture_base_bad.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr, "capture: fn %#07llx cb %#llx begin %#llx cmd %#llx\n",
                         (unsigned long long)offset, (unsigned long long)cb,
                         (unsigned long long)base, (unsigned long long)before);
        }
        return nullptr;
    }
    CaptureState& cap = dcb.capture;
    if (cap.base != base || cap.submitted || before < cap.next) {
        cap.base = base;
        cap.next = before;
        cap.log_count = 0;
        cap.draw_count = 0;
        cap.overflow.store(false, std::memory_order_relaxed);
        cap.submitted = false;
        ++cap.generation;
        dcb.fill_pending = false;
        dcb.last_end = 0;
        fresh = true;
    }
    return &cap;
}

void CopyRecordedStageUd(const State& state, u32 sh_base, u16 lib, std::array<u32, 16>& ud,
                         u16& valid_out, u16& lib_out) {
    valid_out = 0;
    for (u32 i = 0; i < 16; ++i) {
        if (state.Has(sh_base + 4 + i)) {
            ud[i] = state.value[sh_base + 4 + i];
            valid_out |= static_cast<std::uint16_t>(1u << i);
        }
    }
    lib_out = lib;
}

u64 RecordedProgramAddress(const State& state, u32 first) {
    const u64 lo = state.Has(first) ? u64(state.value[first]) : 0;
    const u64 hi = state.Has(first + 1) ? u64(state.value[first + 1] & 0xFFu) : 0;
    return (lo | (hi << 32)) << 8;
}

bool CheckCaptureWord(bool has, u32 recorded, u32 index, const u32* regs, u32 group, bool& ok,
                      bool& strict) {
    const u32 actual = regs[TrackedWord(index)];
    if (!has) {
        if (actual == 0) {
            capture_stat.words_default[group].fetch_add(1, std::memory_order_relaxed);
            strict = false;
            return true;
        }
        capture_stat.words_unknown[group].fetch_add(1, std::memory_order_relaxed);
        capture_stat.word_unknown[index].fetch_add(1, std::memory_order_relaxed);
        ok = false;
        strict = false;
        return false;
    }
    if (recorded != actual) {
        capture_stat.words_mismatch[group].fetch_add(1, std::memory_order_relaxed);
        capture_stat.word_mismatch[index].fetch_add(1, std::memory_order_relaxed);
        ok = false;
        strict = false;
        return false;
    }
    capture_stat.words_ok[group].fetch_add(1, std::memory_order_relaxed);
    return true;
}

u64 ProgramAddressFromRegs(const u32* regs, u32 first) {
    const u64 lo = u64(regs[TrackedWord(first)]);
    const u64 hi = u64(regs[TrackedWord(first + 1)] & 0xFFu);
    return (lo | (hi << 32)) << 8;
}

bool FindCaptureRecordAnyStamp(u64 packet) {
    return RecordTable::FindAnyStamp(packet);
}

void MarkSummaryBad(CaptureGen& gen, SummaryBad why) {
    if (gen.summary != nullptr) {
        gen.summary->bad = true;
    }
    capture_summary_bad[why].fetch_add(1, std::memory_order_relaxed);
}

thread_local bool tls_hook_lib_nop = false;
thread_local u32 tls_hook_lib_nop_dwords = 0;

void RecordCallSummary(CaptureGen& gen, u64 before, u64 after) {
    CaptureSummaryLog* const log = gen.summary;
    if (log == nullptr || log->bad) {
        return;
    }
    if (after <= before || (before & 3) != 0 || after - before > (1u << 16)) {
        MarkSummaryBad(gen, kSummaryBadType);
        return;
    }
    if (log->count != 0 && gen.summary_next_at != before) {
        MarkSummaryBad(gen, kSummaryBadGap);
        return;
    }
    const bool first = log->count == 0;
    u32 pos = log->count + 2;
    if (pos > kSummaryWords) {
        MarkSummaryBad(gen, kSummaryBadOverflow);
        return;
    }
    u32 ops = 0;
    u32 vals[40];
    u64 have = 0;
    u32 written_ud = 0;
    u32 lib_ud = 0;

    const auto flush_sh = [&]() -> bool {
        if (have == 0) {
            return true;
        }
        u32 runs = 0;
        u32 values = 0;
        for (u32 i = 0; i < 40;) {
            if (((have >> i) & 1u) == 0) {
                ++i;
                continue;
            }
            ++runs;
            while (i < 40 && ((have >> i) & 1u) != 0) {
                ++i;
                ++values;
            }
        }
        const u32 payload = 3 + runs + values;
        if (pos + 1 + payload > kSummaryWords || ops >= kSummaryOpCount) {
            MarkSummaryBad(gen, kSummaryBadOverflow);
            return false;
        }
        u32* const w = log->words + pos;
        w[0] = 1u | (payload << 8);
        w[1] = runs;
        w[2] = written_ud;
        w[3] = lib_ud;
        u32 o = 4;
        for (u32 i = 0; i < 40;) {
            if (((have >> i) & 1u) == 0) {
                ++i;
                continue;
            }
            const u32 run_first = i;
            while (i < 40 && ((have >> i) & 1u) != 0) {
                ++i;
            }
            w[o++] = run_first | ((i - run_first) << 8);
            for (u32 k = run_first; k < i; ++k) {
                w[o++] = vals[k];
            }
        }
        pos += 1 + payload;
        ++ops;
        have = 0;
        written_ud = 0;
        lib_ud = 0;
        return true;
    };
    const auto emit_simple = [&](u32 kind) -> bool {
        if (pos + 1 > kSummaryWords || ops >= kSummaryOpCount) {
            MarkSummaryBad(gen, kSummaryBadOverflow);
            return false;
        }
        log->words[pos++] = kind;
        ++ops;
        return true;
    };

    bool ok = true;
    u64 at = before;
    while (at + 8 <= after && ok) {
        const u32 header = *reinterpret_cast<const u32*>(at);
        if ((header >> 30) == 2) {
            at += 4;
            continue;
        }
        if ((header >> 30) != 3) {
            MarkSummaryBad(gen, kSummaryBadType);
            ok = false;
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > after) {
            MarkSummaryBad(gen, kSummaryBadType);
            ok = false;
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (op == 0x3F) {
            MarkSummaryBad(gen, kSummaryBadIndirect);
            ok = false;
            break;
        }
        if (op == 0x10) {
            const u32 dwords = words;
            if (RecordLibNoted(at)) {
                tls_hook_lib_nop = true;
                tls_hook_lib_nop_dwords = dwords;
            } else if (tls_hook_lib_nop) {
                tls_hook_lib_nop_dwords += dwords;
                if (tls_hook_lib_nop_dwords > 16) {
                    tls_hook_lib_nop = false;
                    tls_hook_lib_nop_dwords = 0;
                }
            }
            at += u64(words) * 4;
            continue;
        }
        const bool from_lib = tls_hook_lib_nop || (op == 0x76 && RecordLibNoted(at));
        tls_hook_lib_nop = false;
        tls_hook_lib_nop_dwords = 0;
        if (op == 0x76 && words >= 2) {
            const u32 first_raw = *reinterpret_cast<const u32*>(at + 4) & 0xFFFFu;
            const u32 count = words - 2;
            const u32* const body = reinterpret_cast<const u32*>(at + 8);
            const bool lib_form = first_raw < 0x200;
            for (u32 k = 0; k < count; ++k) {
                const u32 raw = first_raw + k;
                const u32 word = first_raw < 0x2000 ? 0x2C00u + raw : raw;
                const int index = ShIndex(word);
                if (index < 0) {
                    continue;
                }
                if (index >= 40) {
                    if (GeomTessOn()) {
                        MarkSummaryBad(gen, kSummaryBadType);
                        ok = false;
                        break;
                    }
                    continue;
                }
                vals[index] = body[k];
                have |= u64(1) << index;
                if (!lib_form) {
                    continue;
                }
                if (index >= 4 && index < 20) {
                    written_ud |= 1u << (index - 4);
                    if (from_lib) {
                        lib_ud |= 1u << (index - 4);
                    } else {
                        lib_ud &= ~(1u << (index - 4));
                    }
                } else if (index >= 24 && index < 40) {
                    written_ud |= 1u << (16 + index - 24);
                    if (from_lib) {
                        lib_ud |= 1u << (16 + index - 24);
                    } else {
                        lib_ud &= ~(1u << (16 + index - 24));
                    }
                }
            }
        } else if (GeomTessOn() && op == 0x69 && words >= 2) {
            const u32 first_raw = *reinterpret_cast<const u32*>(at + 4) & 0xFFFFu;
            const u32 count = words - 2;
            const u32 first_word = first_raw < 0x2000 ? 0xA000u + first_raw : first_raw;
            if (first_word <= 0xA2D5u && 0xA2D5u < first_word + count) {
                MarkSummaryBad(gen, kSummaryBadType);
                ok = false;
                break;
            }
        } else if (GeomTessOn() && (op == 0x61 || op == 0x73)) {
            MarkSummaryBad(gen, kSummaryBadType);
            ok = false;
            break;
        } else if (op == 0x12) {
            if (!flush_sh() || !emit_simple(3)) {
                ok = false;
                break;
            }
        } else if (op == 0x77 || op == 0x5F) {
            if (!flush_sh() || !emit_simple(4)) {
                ok = false;
                break;
            }
        } else if (IsDraw(op)) {
            if (!flush_sh()) {
                ok = false;
                break;
            }
            if (pos + 4 > kSummaryWords || ops >= kSummaryOpCount) {
                MarkSummaryBad(gen, kSummaryBadOverflow);
                ok = false;
                break;
            }
            log->words[pos++] = 2u | (3u << 8);
            log->words[pos++] = u32(at);
            log->words[pos++] = u32(at >> 32);
            log->words[pos++] = op;
            ++ops;
        }
        at += u64(words) * 4;
    }
    if (!ok) {
        return;
    }
    if (at != after) {
        MarkSummaryBad(gen, kSummaryBadType);
        return;
    }
    if (!flush_sh()) {
        return;
    }
    if (tls_hook_lib_nop) {
        if (pos + 2 > kSummaryWords || ops >= kSummaryOpCount) {
            MarkSummaryBad(gen, kSummaryBadOverflow);
            return;
        }
        log->words[pos++] = 5u | (1u << 8);
        log->words[pos++] = tls_hook_lib_nop_dwords;
        ++ops;
    }
    log->words[log->count] = u32(after - before);
    log->words[log->count + 1] = ops | ((pos - log->count) << 8);
    log->count = pos;
    if (first) {
        gen.summary_at = before;
        gen.summary_pos = 0;
        gen.summary_pos_at = before;
    }
    gen.summary_next_at = after;
    capture_summary_calls.fetch_add(1, std::memory_order_relaxed);
    capture_summary_ops.fetch_add(ops, std::memory_order_relaxed);
}

CaptureGen* FindCaptureGen(DcbState& dcb, u64 before, u64 after, u64 hdr) {
    CaptureGen* best = nullptr;
    for (CaptureGen& gen : dcb.v2) {
        if (!gen.used.load(std::memory_order_acquire)) {
            continue;
        }
        if (before >= gen.lo && before <= gen.hi + (1u << 20)) {
            if (best == nullptr || gen.generation > best->generation) {
                best = &gen;
            }
        }
    }
    if (best != nullptr) {
        const bool moved = hdr != 0 && hdr > best->base && before >= hdr &&
                           hdr - best->base >= (1u << 16);
        if (!moved) {
            return best;
        }
    }
    CaptureGen* gen = nullptr;
    for (CaptureGen& slot : dcb.v2) {
        if (!slot.used.load(std::memory_order_acquire)) {
            gen = &slot;
            break;
        }
    }
    if (gen == nullptr) {
        gen = &dcb.v2[0];
        for (CaptureGen& slot : dcb.v2) {
            if (slot.generation < gen->generation) {
                gen = &slot;
            }
        }
        capture_v2_evicted.fetch_add(1, std::memory_order_relaxed);
    }
    gen->used.store(false, std::memory_order_relaxed);
    gen->extra_count = 0;
    gen->extra_pos = 0;
    gen->started = false;
    gen->state = State{};
    ResetSummary(*gen);
    gen->generation = capture_gen_serial.fetch_add(1, std::memory_order_relaxed) + 1;
    u64 base = 0;
    if (hdr != 0 && hdr <= before && before - hdr <= (1u << 24)) {
        base = hdr;
    } else {
        base = (before & ~u64(0x3FFFF)) | 0x10;
    }
    if (base == 0 || base > before) {
        capture_v2_gen_bad.fetch_add(1, std::memory_order_relaxed);
        base = before & ~u64(3);
    }
    gen->base = base;
    gen->lo = before;
    gen->hi = after;
    gen->cursor = base;
    gen->used.store(true, std::memory_order_release);
    capture_v2_new_gens.fetch_add(1, std::memory_order_relaxed);
    if (capture_v2_gen_shown.fetch_add(1, std::memory_order_relaxed) < 24) {
        std::fprintf(stderr,
                     "capture: v2 gen %llu hdr %#llx before %#llx after %#llx base %#llx "
                     "range %#llx..%#llx evicted %d\n",
                     (unsigned long long)gen->generation, (unsigned long long)hdr,
                     (unsigned long long)before, (unsigned long long)after,
                     (unsigned long long)base, (unsigned long long)gen->lo,
                     (unsigned long long)gen->hi, int(best != nullptr));
    }
    return gen;
}

PendingPassSubmission& PendingPassFor(u64 stamp) {
    for (PendingPassSubmission& submission : pass_pending) {
        if (submission.stamp == stamp) {
            return submission;
        }
    }
    pass_pending.emplace_back();
    pass_pending.back().stamp = stamp;
    return pass_pending.back();
}

void CompareCaptureDraw(const CaptureRecord& record, const u32* words, const u32* regs) {
    capture_stat.compared.fetch_add(1, std::memory_order_relaxed);
    const BbResources::RecordedDrawState& admission = record.admission;
    bool full = true;
    bool strict = true;
    {
        bool ok = true;
        bool ok_strict = true;
        const auto check_pgm = [&](u64 recorded, u32 first) {
            const u64 actual = ProgramAddressFromRegs(regs, first);
            if (recorded == 0) {
                if (actual == 0) {
                    capture_stat.words_default[PGProgram].fetch_add(1, std::memory_order_relaxed);
                    ok_strict = false;
                    return;
                }
                capture_stat.words_unknown[PGProgram].fetch_add(1, std::memory_order_relaxed);
                ok = false;
                ok_strict = false;
                return;
            }
            if (recorded != actual) {
                capture_stat.words_mismatch[PGProgram].fetch_add(1, std::memory_order_relaxed);
                ok = false;
                ok_strict = false;
                return;
            }
            capture_stat.words_ok[PGProgram].fetch_add(1, std::memory_order_relaxed);
        };
        using Vgt = Gcn::ShaderStageEnable::VgtStages;
        const auto mode = static_cast<Vgt>(admission.stage_enable);
        check_pgm(admission.ps_pgm, ISh);
        if (mode == Vgt::LsHs) {
            check_pgm(admission.vs_pgm, IShLs);
            check_pgm(admission.aux_pgm[0], IShHs);
            check_pgm(admission.aux_pgm[1], ISh + kShBlockWords);
        } else if (mode == Vgt::EsGs) {
            check_pgm(admission.vs_pgm, IShEs);
            check_pgm(admission.aux_pgm[0], IShGs);
        } else {
            check_pgm(admission.vs_pgm, ISh + kShBlockWords);
        }
        if (!ok) {
            full = false;
        } else {
            capture_stat.group_complete[PGProgram].fetch_add(1, std::memory_order_relaxed);
        }
        if (!ok_strict) {
            strict = false;
        }
    }
    {
        bool ok = true;
        bool ok_strict = true;
        using Vgt = Gcn::ShaderStageEnable::VgtStages;
        const auto mode = static_cast<Vgt>(admission.stage_enable);
        const u32 vs_sh = mode == Vgt::LsHs   ? IShLs
                          : mode == Vgt::EsGs ? IShEs
                                              : (ISh + kShBlockWords);
        for (u32 i = 0; i < 16; ++i) {
            CheckCaptureWord((admission.ps_valid >> i) & 1u, admission.ps_ud[i], ISh + 4 + i, regs,
                             PGUserData, ok, ok_strict);
            CheckCaptureWord((admission.vs_valid >> i) & 1u, admission.vs_ud[i], vs_sh + 4 + i,
                             regs, PGUserData, ok, ok_strict);
            if (mode == Vgt::LsHs) {
                CheckCaptureWord((admission.aux_valid[0] >> i) & 1u, admission.aux_ud[0][i],
                                 IShHs + 4 + i, regs, PGUserData, ok, ok_strict);
                CheckCaptureWord((admission.aux_valid[1] >> i) & 1u, admission.aux_ud[1][i],
                                 ISh + kShBlockWords + 4 + i, regs, PGUserData, ok, ok_strict);
            } else if (mode == Vgt::EsGs) {
                CheckCaptureWord((admission.aux_valid[0] >> i) & 1u, admission.aux_ud[0][i],
                                 IShGs + 4 + i, regs, PGUserData, ok, ok_strict);
            }
        }
        if (!ok) {
            full = false;
        } else {
            capture_stat.group_complete[PGUserData].fetch_add(1, std::memory_order_relaxed);
        }
        if (!ok_strict) {
            strict = false;
        }
    }
    {
        bool ok = true;
        capture_stat.args_checked.fetch_add(1, std::memory_order_relaxed);
        if (record.kind == 1 && record.op == 0x2D && record.count != words[1]) {
            ok = false;
        }
        if (record.kind == 2 && record.op == 0x27) {
            if (record.count != words[4]) {
                ok = false;
            }
            if ((record.index_addr & ~u64(1)) != (u64(words[2]) | (u64(words[3]) << 32))) {
                ok = false;
            }
        }
        if (record.kind == 3 && record.op == 0x27 && record.count != words[4]) {
            ok = false;
        }
        if (!ok) {
            capture_stat.args_bad.fetch_add(1, std::memory_order_relaxed);
            full = false;
        } else {
            capture_stat.group_complete[PGDrawArgs].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (full) {
        capture_stat.full.fetch_add(1, std::memory_order_relaxed);
    }
    if (strict) {
        capture_stat.full_strict.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace

void ResetCapture(CaptureState& cap) {
    cap.base = 0;
    cap.next = 0;
    cap.generation = 0;
    cap.submitted_stamp = 0;
    cap.log_count = 0;
    cap.draw_count = 0;
    cap.submitted.store(false, std::memory_order_relaxed);
    cap.overflow.store(false, std::memory_order_relaxed);
}

void ResetSummary(CaptureGen& gen) {
    if (gen.summary != nullptr) {
        gen.summary->count = 0;
        gen.summary->bad = false;
    }
    gen.summary_pos = 0;
    gen.summary_pos_at = 0;
    gen.summary_at = 0;
    gen.summary_next_at = 0;
}

u32 SummaryMode() noexcept {
    static const u32 mode = [] {
        const char* value = bb_env("BB_GNM_READY_HOOK_SUMMARY");
        if (value == nullptr || value[0] == '\0') {
            return 0u;
        }
        if (std::strcmp(value, "shadow") == 0) {
            return 1u;
        }
        return bb_env_on("BB_GNM_READY_HOOK_SUMMARY") != 0 ? 2u : 0u;
    }();
    return mode;
}

u32 CaptureDrawKind(u64 offset) {
    switch (offset) {
    case 0x10741b0:
        return 1;
    case 0x1074360:
        return 2;
    case 0x10740a0:
        return 3;
    case 0x1074420:
        return 4;
    default:
        return 0;
    }
}

void CaptureNoteWrite(u32 index, u32 value) {
    CaptureState* const cap = capture_sink;
    if (cap == nullptr || cap->overflow.load(std::memory_order_relaxed)) {
        return;
    }
    if (cap->log_count >= kCaptureLogEntries) {
        cap->overflow.store(true, std::memory_order_relaxed);
        return;
    }
    cap->log[cap->log_count++] = (u64(index) << 32) | value;
}

void CaptureNoteClear() {
    CaptureState* const cap = capture_sink;
    if (cap == nullptr || cap->overflow.load(std::memory_order_relaxed)) {
        return;
    }
    if (cap->log_count >= kCaptureLogEntries) {
        cap->overflow.store(true, std::memory_order_relaxed);
        return;
    }
    cap->log[cap->log_count++] = u64(kCaptureEntryClear) << 32;
}

const CaptureMarker* FindMarker(u64 packet) {
    const u32 base = MarkerHash(packet);
    for (u32 probe = 0; probe < 4; ++probe) {
        const u32 packed = capture_marker_index[(base + probe) &
                                                (kCaptureMarkerSlots - 1)]
                               .load(std::memory_order_acquire);
        if (packed == 0) {
            return nullptr;
        }
        const CaptureMarker& marker = capture_marker_ring[packed - 1];
        if (marker.packet == packet) {
            return &marker;
        }
    }
    return nullptr;
}

void NoteFoldedProvenance(State& state, u64 packet, u32 op, const u32* words, u32 count) {
    if (op == 0x10) {
        const u32 dwords = count + 2;
        if (RecordLibNoted(packet)) {
            tls_fold_lib_nop = true;
            tls_fold_lib_nop_dwords = dwords;
        } else if (tls_fold_lib_nop) {
            tls_fold_lib_nop_dwords += dwords;
            if (tls_fold_lib_nop_dwords > 16) {
                tls_fold_lib_nop = false;
                tls_fold_lib_nop_dwords = 0;
            }
        }
        return;
    }
    if (op == 0x3F) {
        return;
    }
    const bool from_lib = tls_fold_lib_nop || (op == 0x76 && RecordLibNoted(packet));
    tls_fold_lib_nop = false;
    tls_fold_lib_nop_dwords = 0;
    if (op == 0x76 && count != 0) {
        const u32 first = words[1] & 0xFFFFu;
        if (first >= 0x200) {
            return;
        }
        for (u32 i = 0; i < count; ++i) {
            const u32 index = first + i;
            if (index >= 0x200) {
                break;
            }
            NoteRecordedLibWord(state, index, from_lib);
        }
    }
}

void RecordCallCapture(DcbState& dcb, u64 cb, u64 offset, const u64* args, u64 before, u64 after) {
    bool fresh = false;
    CaptureState* const cap = CaptureBegin(dcb, cb, before, fresh, offset);
    capture_sink = cap;
    write_origin = kFoldedWriter;
    write_origin_cb = cb;
    if (fresh && before > cap->base) {
        ApplyPackets(dcb.state, cap->base, before);
    }
    if (dcb.fill_pending) {
        const u64 begin = dcb.fill_begin;
        const u64 end = dcb.fill_end;
        dcb.fill_pending = false;
        ApplyPackets(dcb.state, begin, end);
    }
    if (dcb.last_end != 0 && before >= dcb.last_end && before - dcb.last_end <= (1u << 20)) {
        ApplyPackets(dcb.state, dcb.last_end, before);
    }
    const u32 kind = CaptureDrawKind(offset);
    u32 api_count = 0;
    u64 api_addr = 0;
    if (kind == 1 || kind == 2 || kind == 3) {
        api_count = u32(args[1]);
    }
    if (kind == 2) {
        api_addr = args[2];
    }
    if (after > before && after - before <= (1u << 20) && (before & 3) == 0) {
        for (u64 at = before; at + 8 <= after;) {
            const u32 header = *reinterpret_cast<const u32*>(at);
            if ((header >> 30) != 3) {
                break;
            }
            const u32 words = ((header >> 16) & 0x3FFF) + 2;
            if (words < 2 || at + u64(words) * 4 > after) {
                break;
            }
            const u32 op = (header >> 8) & 0xFF;
            ApplyPacket(dcb.state, reinterpret_cast<const u32*>(at), op, words - 2);
            if (cap != nullptr && kind != 0 && IsDraw(op) && at >= cap->base &&
                at - cap->base <= (1u << 26)) {
                if (cap->draw_count < kCaptureDraws) {
                    CaptureDraw& draw = cap->draws[cap->draw_count++];
                    draw.packet = at;
                    draw.addr = api_addr;
                    draw.count = api_count;
                    draw.log_pos = cap->log_count;
                    draw.op = u16(op);
                    draw.kind = u8(kind);
                } else {
                    cap->overflow.store(true, std::memory_order_relaxed);
                }
            }
            at += u64(words) * 4;
        }
    } else if (after > before) {
        capture_ranges_skipped.fetch_add(1, std::memory_order_relaxed);
    }
    dcb.last_end = after;
    if (cap != nullptr && after > cap->next) {
        cap->next = after;
    }
    capture_sink = nullptr;
}

void RecordCallCaptureV2(DcbState& dcb, u64 cb, u64 offset, const u64* args, u64 before,
                         u64 after) {
    if (before < 0x10000) {
        capture_v2_no_gen.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    u64 hdr = 0;
    if (cb != 0) {
        std::memcpy(&hdr, reinterpret_cast<const void*>(cb), sizeof(hdr));
    }
#if !defined(BB_GNM_STATE_TEST)
    const bool admit_contracts = BbGnmAdmitContracts::Enabled();
    if (admit_contracts && hdr != 0 && after > hdr && after - hdr <= (1u << 18) &&
        (before < hdr || before > after)) {
        before = hdr;
    }
#endif
    CaptureGen* const gen = FindCaptureGen(dcb, before, after, hdr);
    if (gen == nullptr) {
        capture_v2_no_gen.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (before < gen->lo) {
        gen->lo = before;
    }
    if (after > gen->hi) {
        gen->hi = after;
    }
#if !defined(BB_GNM_STATE_TEST)
    if (admit_contracts && offset != 0x10760c0) {
        for (u64 at = before; at + 8 <= after;) {
            const u32 header = *reinterpret_cast<const u32*>(at);
            if ((header >> 30) == 2) {
                at += 4;
                continue;
            }
            if ((header >> 30) != 3) {
                break;
            }
            const u32 words = ((header >> 16) & 0x3FFF) + 2;
            if (words < 2 || at + u64(words) * 4 > after) {
                break;
            }
            const u32 op = (header >> 8) & 0xFF;
            if (op == 0x76) {
                NoteLibSetReg(at);
                BbGnmReady::NoteLibSetReg(at);
            }
            at += u64(words) * 4;
        }
    }
#endif
    if (SummaryMode() != 0) {
        RecordCallSummary(*gen, before, after);
    }
    const u32 kind = CaptureDrawKind(offset);
    u32 api_count = 0;
    u64 api_addr = 0;
    if (kind == 1 || kind == 2 || kind == 3) {
        api_count = u32(args[1]);
    }
    if (kind == 2) {
        api_addr = args[2];
    }
    for (u64 at = before; at + 8 <= after;) {
        const u32 header = *reinterpret_cast<const u32*>(at);
        if ((header >> 30) != 3) {
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > after) {
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (IsDraw(op)) {
            MarkDrawPacket(at, op, kind, api_count, api_addr);
            capture_v2_markers.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        at += u64(words) * 4;
    }
    if (offset == 0x10760c0) {
        const u32 shift = u32(args[2]) & 31;
        const u64 size = (u64(args[1]) + 3) & ~u64(3);
        const u64 align = shift <= 16 ? u64(1) << shift : 0;
        const u64 begin = align != 0 ? (before + 8 + align - 1) & ~(align - 1) : 0;
#if !defined(BB_GNM_STATE_TEST)
        if (admit_contracts && begin >= before + 8 && size != 0 && size <= (1u << 20) &&
            begin + size <= after) {
            BbGnmAdmitContracts::NoteCbAllocSlice(begin, static_cast<u32>(size));
        }
#endif
        if (begin >= before + 8 && size != 0 && size <= (1u << 16) && begin + size <= after &&
            gen->extra_count < kCaptureExtras) {
            CaptureExtra& extra = gen->extras[gen->extra_count++];
            extra.at = after;
            extra.begin = begin;
            extra.end = begin + size;
        }
        if (SummaryMode() != 0) {
            MarkSummaryBad(*gen, kSummaryBadAllocate);
        }
    }
}

void ApplyCaptureEntry(State& state, u64 entry) {
    const u32 index = u32(entry >> 32);
    if (index == kCaptureEntryClear) {
        for (u32 i = 0; i < ITracked; ++i) {
            state.value[i] = capture_defaults[i];
            state.valid[i / 64] |= u64(1) << (i % 64);
            state.origin[i] = 1;
        }
        state.stage_enable_invalidated = false;
        return;
    }
    if (index >= ITracked) {
        return;
    }
    state.Set(index, u32(entry));
}

BbResources::RecordedDrawState RecordedStateOf(const State& state, u64 dcb_lo, u64 dcb_hi,
                                               u64 ib_lo, u64 ib_hi) {
    BbResources::RecordedDrawState admission;
    admission.ps_pgm = RecordedProgramAddress(state, ISh);
    CopyRecordedStageUd(state, ISh, state.ps_ud_lib, admission.ps_ud, admission.ps_valid,
                        admission.ps_lib);
    const bool geom_tess = GeomTessOn();
    admission.stage_enable =
        geom_tess && state.Has(IDepthExtra + 7) ? state.value[IDepthExtra + 7] : 0u;
    admission.stage_enable_known = !geom_tess || !state.stage_enable_invalidated;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    const auto mode = static_cast<Vgt>(admission.stage_enable);
    if (geom_tess && mode == Vgt::LsHs) {
        admission.vs_pgm = RecordedProgramAddress(state, IShLs);
        CopyRecordedStageUd(state, IShLs, state.ls_ud_lib, admission.vs_ud, admission.vs_valid,
                            admission.vs_lib);
        admission.aux_pgm[0] = RecordedProgramAddress(state, IShHs);
        CopyRecordedStageUd(state, IShHs, state.hs_ud_lib, admission.aux_ud[0],
                            admission.aux_valid[0], admission.aux_lib[0]);
        admission.aux_pgm[1] = RecordedProgramAddress(state, ISh + kShBlockWords);
        CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, admission.aux_ud[1],
                            admission.aux_valid[1], admission.aux_lib[1]);
    } else if (geom_tess && mode == Vgt::EsGs) {
        admission.vs_pgm = RecordedProgramAddress(state, IShEs);
        CopyRecordedStageUd(state, IShEs, state.es_ud_lib, admission.vs_ud, admission.vs_valid,
                            admission.vs_lib);
        admission.aux_pgm[0] = RecordedProgramAddress(state, IShGs);
        CopyRecordedStageUd(state, IShGs, state.gs_ud_lib, admission.aux_ud[0],
                            admission.aux_valid[0], admission.aux_lib[0]);
    } else {
        admission.vs_pgm = RecordedProgramAddress(state, ISh + kShBlockWords);
        CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, admission.vs_ud,
                            admission.vs_valid, admission.vs_lib);
    }
#if !defined(BB_GNM_STATE_TEST)
    if (BbGnmAdmitContracts::Enabled()) {
        admission.dcb_lo = dcb_lo;
        admission.dcb_hi = dcb_hi;
        admission.ib_lo = ib_lo;
        admission.ib_hi = ib_hi;
    }
#else
    (void)dcb_lo, (void)dcb_hi, (void)ib_lo, (void)ib_hi;
#endif
    return admission;
}

void PublishCaptureRecord(const CaptureDraw& draw, u64 packet, u64 stamp,
                          const BbResources::RecordedDrawState& admission, bool& refused) {
    const u64 cost0 = __rdtsc();
    CaptureRecord record;
    record.packet = packet;
    record.stamp = stamp;
    record.index_addr = draw.addr;
    record.count = draw.count;
    record.op = draw.op;
    record.kind = draw.kind;
    record.admission = admission;
    const bool published = RecordTable::Publish(record);
    capture_record_cycles.fetch_add(__rdtsc() - cost0, std::memory_order_relaxed);
    capture_record_calls.fetch_add(1, std::memory_order_relaxed);
    if (!published) {
        refused = true;
        capture_publish_full.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    capture_published.fetch_add(1, std::memory_order_relaxed);
}

bool ClassifyPassEvent(const u32* packet, u32 op, u32 count, PassEvent& out) {
    switch (op) {
    case 0x10:
        if (count < 1) {
            return false;
        }
        if (packet[1] == BbCp::NopPayload::PatchedFlip) {
            out.cls = PassEventTask;
            out.boundary = true;
            return true;
        }
        if (packet[1] == BbCp::NopPayload::MarkerPush ||
            packet[1] == BbCp::NopPayload::MarkerPop ||
            packet[1] == BbCp::NopPayload::ColorMarkerPush) {
            out.cls = PassEventLabel;
            return true;
        }
        return false;
    case 0x12:
        out.cls = PassEventClear;
        return true;
    case 0x15:
    case 0x16:
        out.cls = PassEventDispatch;
        return true;
    case 0x24:
    case 0x25:
    case 0x2C:
    case 0x30:
    case 0x38:
    case 0x9D:
        out.cls = PassEventIndirect;
        return true;
    case 0x46: {
        const auto event = BbCp::EventWrite::From(packet + 1, count);
        if (event.Type() == BbCp::EventWrite::SoVgtStreamoutFlush ||
            event.Index() != BbCp::EventWrite::IndexZpassDone ||
            (event.Type() != BbCp::EventWrite::PixelPipeStatDump &&
             event.Type() != BbCp::EventWrite::ZpassDone)) {
            out.cls = PassEventBarrier;
            return true;
        }
        out.cls = PassEventZpass;
        return true;
    }
    case 0x47:
    case 0x48:
        out.cls = PassEventTask;
        out.boundary = true;
        return true;
    case 0x39: {
        const auto semaphore = BbCp::MemSemaphore::From(packet + 1, count);
        if (!semaphore.Signals()) {
            return false;
        }
        out.cls = PassEventTask;
        out.boundary = true;
        return true;
    }
    case 0x50: {
        const auto dma = BbCp::DmaData::From(packet + 1, count);
        if (dma.DstLow() == 0x3022C) {
            return false;
        }
        out.cls = PassEventTask;
        return true;
    }
    case 0x37:
    case 0x40:
        out.cls = PassEventTask;
        return true;
    case 0x49:
    case 0x58:
    case 0x3C:
        out.cls = PassEventBarrier;
        return true;
    default:
        return false;
    }
}

void BuildPassDraw(const State& state, u64 packet, u64 stamp, u32 op, const u32* words,
                   bool ready, PassDraw& draw) {
    draw.packet = packet;
    draw.stamp = stamp;
    draw.ready = ready;
    draw.ps_pgm = RecordedProgramAddress(state, ISh);
    const bool geom_tess = GeomTessOn();
    draw.stage_enable = state.Has(IDepthExtra + 7) ? state.value[IDepthExtra + 7] : 0u;
    draw.ls_hs_config = state.Has(ILsHsConfig) ? state.value[ILsHsConfig] : 0u;
    draw.stage_enable_known = !geom_tess || !state.stage_enable_invalidated;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    const auto mode = static_cast<Vgt>(draw.stage_enable);
    if (geom_tess && mode == Vgt::LsHs) {
        draw.vs_pgm = RecordedProgramAddress(state, IShLs);
        draw.aux_pgm[0] = RecordedProgramAddress(state, IShHs);
        draw.aux_pgm[1] = RecordedProgramAddress(state, ISh + kShBlockWords);
    } else if (geom_tess && mode == Vgt::EsGs) {
        draw.vs_pgm = RecordedProgramAddress(state, IShEs);
        draw.aux_pgm[0] = RecordedProgramAddress(state, IShGs);
        draw.aux_pgm[1] = 0;
    } else {
        draw.vs_pgm = RecordedProgramAddress(state, ISh + kShBlockWords);
        draw.aux_pgm = {};
    }
    draw.color_mask = state.Has(ITargetMask) ? state.value[ITargetMask] : 0;
    for (u32 i = 0; i < 8 * 11; ++i) {
        draw.color[i] = state.Has(IColor + i) ? state.value[IColor + i] : 0;
    }
    for (u32 i = 0; i < 8; ++i) {
        draw.depth[i] = state.Has(IDepth + i) ? state.value[IDepth + i] : 0;
        draw.blend[i] = state.Has(IBlend + i) ? state.value[IBlend + i] : 0;
    }
    draw.color_control = state.Has(IColorControl) ? state.value[IColorControl] : 0;
    draw.shader_mask = state.Has(IShaderMask) ? state.value[IShaderMask] : 0;
    draw.primitive = state.Has(IPrimitive) ? state.value[IPrimitive] : 0;
    for (u32 i = 0; i < 6; ++i) {
        draw.raster[i] = state.Has(IRaster + i) ? state.value[IRaster + i] : 0;
    }
    if (pass_extended.load(std::memory_order_relaxed) && words != nullptr) {
        const auto word = [&](u32 index) { return state.Has(index) ? state.value[index] : 0; };
        draw.color_export_format = word(IPsConfig + 7);
        draw.depth_render_override = word(IDepthExtra + 1);
        draw.stage_enable = word(IDepthExtra + 7);
        draw.ls_hs_config = word(ILsHsConfig);
        for (u32 i = 0; i < 8; ++i) {
            draw.depth_extra[i] = word(IDepthExtra + i);
            draw.ps_config[i] = word(IPsConfig + i);
        }
        for (u32 i = 0; i < 9; ++i) {
            draw.vgt[i] = word(IVgt + i);
        }
        draw.op = op;
        switch (op) {
        case 0x27:
            draw.index_addr = u64(words[2]) | (u64(words[3] & 0xFF) << 32);
            draw.count = words[4];
            break;
        case 0x2D:
            draw.count = words[1];
            break;
        case 0x35:
            draw.index_offset = words[2];
            draw.count = words[3];
            break;
        default:
            break;
        }
    }
    if (pass_admit.load(std::memory_order_relaxed)) {
        CopyRecordedStageUd(state, ISh, state.ps_ud_lib, draw.ps_ud, draw.ps_ud_valid,
                            draw.ps_ud_lib);
        draw.aux_ud_valid = {};
        draw.aux_ud_lib = {};
        if (geom_tess && mode == Vgt::LsHs) {
            CopyRecordedStageUd(state, IShLs, state.ls_ud_lib, draw.vs_ud, draw.vs_ud_valid,
                                draw.vs_ud_lib);
            CopyRecordedStageUd(state, IShHs, state.hs_ud_lib, draw.aux_ud[0], draw.aux_ud_valid[0],
                                draw.aux_ud_lib[0]);
            CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, draw.aux_ud[1],
                                draw.aux_ud_valid[1], draw.aux_ud_lib[1]);
        } else if (geom_tess && mode == Vgt::EsGs) {
            CopyRecordedStageUd(state, IShEs, state.es_ud_lib, draw.vs_ud, draw.vs_ud_valid,
                                draw.vs_ud_lib);
            CopyRecordedStageUd(state, IShGs, state.gs_ud_lib, draw.aux_ud[0], draw.aux_ud_valid[0],
                                draw.aux_ud_lib[0]);
        } else {
            CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, draw.vs_ud,
                                draw.vs_ud_valid, draw.vs_ud_lib);
        }
    }
}

void PublishPassDraw(const State& state, u64 packet, u64 stamp, u32 op, const u32* words,
                     bool ready) {
    PassDrawSink sink = pass_draw_sink.load(std::memory_order_relaxed);
    if (sink == nullptr) {
        return;
    }
    PassDraw draw;
    BuildPassDraw(state, packet, stamp, op, words, ready, draw);
    const u64 t0 = __rdtsc();
    sink(draw);
    pass_sink_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
    pass_draws_published.fetch_add(1, std::memory_order_relaxed);
}

void QueuePassEvent(u64 stamp, const PassEvent& event) {
    std::lock_guard lock{pass_pending_mutex};
    PendingPassSubmission& submission = PendingPassFor(stamp);
    PendingPassEntry entry;
    entry.event = event;
    submission.entries.push_back(entry);
}

u32 QueuePassDraw(u64 stamp, const PassDraw& draw) {
    std::lock_guard lock{pass_pending_mutex};
    PendingPassSubmission& submission = PendingPassFor(stamp);
    const u32 index = submission.draws++;
    PendingPassEntry entry;
    entry.draw = draw;
    entry.draw_index = index;
    entry.is_draw = true;
    submission.entries.push_back(entry);
    return index;
}

void PublishPassEvent(const PassEvent& event) {
    PassEventSink sink = pass_event_sink.load(std::memory_order_relaxed);
    if (sink == nullptr) {
        return;
    }
    sink(event);
    pass_events_published.fetch_add(1, std::memory_order_relaxed);
}

void CompareDrawCapture(u64 packet, const u32* words, const u32* reg_array, bool ready_admitted,
                        u64 submit_stamp) {
    if (!ready_admitted) {
        return;
    }
    capture_stat.ready_draws.fetch_add(1, std::memory_order_relaxed);
    CaptureRecord record;
    if (RecordTable::Find(packet, submit_stamp, record)) {
        CompareCaptureDraw(record, words, reg_array);
    } else {
        capture_stat.no_record.fetch_add(1, std::memory_order_relaxed);
        if (RecordTable::WasUnready(packet, submit_stamp)) {
            capture_stat.no_record_unready.fetch_add(1, std::memory_order_relaxed);
        } else {
            capture_stat.no_record_unfolded.fetch_add(1, std::memory_order_relaxed);
        }
        if (capture_any_stamp_scans.load(std::memory_order_relaxed) < 8) {
            capture_any_stamp_scans.fetch_add(1, std::memory_order_relaxed);
            if (FindCaptureRecordAnyStamp(packet)) {
                capture_no_record_other_stamp.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
}

void NoteNestedCaptureCall(u64 offset) {
    capture_nested.fetch_add(1, std::memory_order_relaxed);
    if (CaptureDrawKind(offset) != 0) {
        capture_nested_draws.fetch_add(1, std::memory_order_relaxed);
    }
}

void FlushShadowLibTickets() noexcept {
    const u32 bound = g_shadow_ticket_bound.load(std::memory_order_acquire);
    for (u32 i = 0; i < bound; ++i) {
        if (ShadowTicketThreadSlot* slot = g_shadow_ticket_pool[i].load(std::memory_order_acquire)) {
            DrainShadowTicketSlot(*slot);
        }
    }
}

void ResetShadowLibTicketsForTest() noexcept {
    FlushShadowLibTickets();
    RecordLibBase::ClearForTest();
    RecordLibWideSet::ClearForTest();
}

void AccountCaptureHookCycles(u64 cycles) {
    tls_capture_cycles += cycles;
    if (++tls_capture_calls >= 256) {
        capture_hook_cycles.fetch_add(tls_capture_cycles, std::memory_order_relaxed);
        capture_hook_calls.fetch_add(tls_capture_calls, std::memory_order_relaxed);
        tls_capture_cycles = 0;
        tls_capture_calls = 0;
    }
}

} // namespace Detail

bool PassWanted() {
    static const bool wanted = [] {
        const char* pass = bb_env("BB_GNM_READY_CAPTURE_PASS");
        const char* key = bb_env("BB_GNM_READY_CAPTURE_KEY");
        const char* pool = bb_env("BB_V2_READY_DRAW_POOL");
        const char* record = bb_env("BB_PASS_RECORD_DECIDE");
        return (pass != nullptr && std::strcmp(pass, "shadow") == 0) ||
               (key != nullptr && std::strcmp(key, "shadow") == 0) ||
               (pool != nullptr && std::strcmp(pool, "shadow") == 0) ||
               bb_env_on("BB_PASS_RECORD_SKIP") != 0 ||
               (record != nullptr &&
                (record[0] == '1' || std::strcmp(record, "shadow") == 0)) ||
               AdmitWanted();
    }();
    return wanted;
}

void SetPassSink(PassDrawSink draw, PassEventSink event, PassTaskSink task, bool extended,
                 bool admit) {
    Detail::pass_extended.store(extended, std::memory_order_relaxed);
    Detail::pass_admit.store(admit, std::memory_order_relaxed);
    Detail::pass_task_sink.store(task, std::memory_order_release);
    Detail::pass_event_sink.store(event, std::memory_order_release);
    Detail::pass_draw_sink.store(draw, std::memory_order_release);
}

void SetFoldRecordHooks(const FoldRecordHooks* hooks) noexcept {
    Detail::fold_record_hooks.store(hooks, std::memory_order_release);
}

bool PublishFoldedDraw(const FoldDrawJob& job, bool admitted) noexcept {
    using namespace Detail;
    if (!job.record) {
        return false;
    }
    capture_draws.fetch_add(1, std::memory_order_relaxed);
    capture_v2_draws.fetch_add(1, std::memory_order_relaxed);
    if (!admitted) {
        RecordTable::NoteUnready(job.packet, job.stamp);
        capture_lookup_false.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    CaptureDraw draw;
    draw.packet = job.packet;
    draw.op = u16(job.op);
    draw.addr = job.index_addr;
    draw.count = job.count;
    draw.kind = job.kind;
    bool refused = false;
    PublishCaptureRecord(draw, job.packet, job.stamp, job.draw, refused);
    return !refused;
}

void FlushPassPrefix(std::uint64_t stamp, const std::uint8_t* draw_states,
                     std::size_t first_draw, std::size_t ready_draws,
                     bool finish_submission) noexcept {
    using namespace Detail;
    std::vector<PendingPassEntry> entries;
    {
        std::lock_guard lock{pass_pending_mutex};
        for (auto it = pass_pending.begin(); it != pass_pending.end(); ++it) {
            if (it->stamp != stamp) {
                continue;
            }
            std::vector<PendingPassEntry>& all = it->entries;
            std::size_t end = all.size();
            if (!finish_submission) {
                end = it->cursor;
                while (end < all.size()) {
                    const PendingPassEntry& entry = all[end];
                    if (entry.is_draw && entry.draw_index >= ready_draws) {
                        break;
                    }
                    ++end;
                }
            }
            entries.reserve(end - it->cursor);
            for (std::size_t i = it->cursor; i < end; ++i) {
                entries.push_back(std::move(all[i]));
            }
            it->cursor = end;
            if (finish_submission) {
                pass_pending.erase(it);
            }
            break;
        }
    }
    if (entries.empty()) {
        return;
    }
    PassEventSink const event_sink = pass_event_sink.load(std::memory_order_relaxed);
    PassDrawSink const draw_sink = pass_draw_sink.load(std::memory_order_relaxed);
    for (PendingPassEntry& entry : entries) {
        if (entry.is_draw) {
            if (draw_sink == nullptr) {
                continue;
            }
            entry.draw.ready = entry.draw_index >= first_draw && entry.draw_index < ready_draws &&
                               draw_states[entry.draw_index - first_draw] == 2;
            const u64 t_sink = __rdtsc();
            draw_sink(entry.draw);
            pass_sink_cycles.fetch_add(__rdtsc() - t_sink, std::memory_order_relaxed);
            pass_draws_published.fetch_add(1, std::memory_order_relaxed);
        } else if (event_sink != nullptr) {
            event_sink(entry.event);
            pass_events_published.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void FlushPassSubmission(std::uint64_t stamp, const std::uint8_t* admitted,
                         std::size_t count) noexcept {
    FlushPassPrefix(stamp, admitted, 0, count, true);
}

void QueuePassEventForTest(std::uint64_t stamp, const PassEvent& event) noexcept {
    Detail::QueuePassEvent(stamp, event);
}

std::uint32_t QueuePassDrawForTest(std::uint64_t stamp, const PassDraw& draw) noexcept {
    return Detail::QueuePassDraw(stamp, draw);
}

const FoldRecordHooks* FoldRecordHooksInstalled() noexcept {
    return Detail::fold_record_hooks.load(std::memory_order_acquire);
}

void SetPortTaskContext(std::uint64_t stamp, std::uint64_t packet) {
    Detail::port_task_stamp = stamp;
    Detail::port_task_packet = packet;
}

void NotePortTaskEnqueued(const void* task, bool boundary) {
    using namespace Detail;
    PassTaskSink sink = pass_task_sink.load(std::memory_order_relaxed);
    if (sink == nullptr) {
        return;
    }
    if (port_task_stamp == 0) {
        pass_tasks_unplaced.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    PassPortTask out;
    out.stamp = port_task_stamp;
    out.packet = port_task_packet;
    out.kind = reinterpret_cast<std::uint64_t>(task);
    out.boundary = boundary;
    sink(out);
    pass_tasks_published.fetch_add(1, std::memory_order_relaxed);
}

bool AdmitWanted() {
    static const bool wanted = [] {
        const char* value = bb_env("BB_V2_READY_ADMIT_RECORD");
        return value != nullptr && (std::strcmp(value, "shadow") == 0 || value[0] == '1');
    }();
    return wanted;
}

void NoteLibSetReg(std::uint64_t guest_write_addr) {
    using namespace Detail;
    const bool ticket_opt = ShadowTicketOptEnabled();
    if (!AdmitWanted() || (ticket_opt && !capture_enabled.load(std::memory_order_relaxed))) {
        return;
    }
    const u64 addr = guest_write_addr & 0xFFFFFFFFFFFFull;
    if (addr == 0) {
        return;
    }
    if (ticket_opt) {
        PushShadowTicket(addr);
        return;
    }
    if (RecordLibWide()) {
        RecordLibWideSet::Note(addr);
    } else {
        RecordLibBase::Note(addr);
    }
}

} // namespace BbGnmShadow
