// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "cp/zero_cp_assembler.h"
#include "shim/bb_env.h"

#if !__has_include(<fmt/format.h>) && !defined(BINE_TASK1_STANDALONE_TEST)
#define BINE_TASK1_STANDALONE_TEST 1
#include "gcn/regs.h"
#undef BINE_TASK1_STANDALONE_TEST
#else
#include "gcn/regs.h"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace BbCp::ZeroCp {
namespace {

constexpr std::uint32_t kPatchedFlipPayload = 0x68750776u;
constexpr std::uint32_t kMarkerPushPayload = 0x68750001u;
constexpr std::uint32_t kMarkerPopPayload = 0x68750002u;
constexpr std::uint32_t kColorMarkerPushPayload = 0x68750005u;
constexpr std::uint32_t kNopHintHeader = 0xC0001000u;
constexpr std::uint32_t kDbZInfoReg = 0xA010u;
constexpr std::uint32_t kCbColor0BaseReg = 0xA318u;
constexpr std::uint32_t kCbColor0CmaskReg = 0xA31Fu;
constexpr std::uint32_t kCbColorStride = 0xFu;
constexpr std::uint32_t kMaxIbConstDepth = 4u;
constexpr std::uint32_t kMaxDcbIbDepth = AssembledSubmissionPlan::kMaxIbDepth; // 4 nested call levels
constexpr std::uint32_t kMaxDcbStackLevels = kMaxDcbIbDepth + 1u;              // level 0 + 4 IBs
constexpr std::uint32_t kMaxDcbPacketSteps = 1u << 18;                         // 262k packet loop guard
constexpr std::uint32_t kMaxIbSnapshotDwords = 1u << 20;                       // 4 MiB IB snapshot cap
constexpr std::uint32_t kMaxWalkSlices = 0x7FFFu;                              // 15-bit slice index cap

std::atomic<int> g_asm_mode_override{-1};
std::atomic<std::uint64_t> g_submits_inspected{0};
std::atomic<std::uint64_t> g_submits_covered{0};
std::atomic<std::uint64_t> g_submits_executed{0};
std::atomic<std::uint64_t> g_submits_fallback{0};
std::atomic<std::uint64_t> g_dry_run_verified{0};
std::atomic<std::uint64_t> g_dry_run_mismatches{0};
std::atomic<std::uint64_t> g_ccb_dumps_staged{0};
std::atomic<std::uint64_t> g_ccb_bytes_staged{0};
std::atomic<std::uint64_t> g_assemble_ns_total{0};
std::atomic<std::uint64_t> g_draw_prep_skipped{0};
std::atomic<std::uint64_t> g_game_async_fast_forwarded{0};
std::atomic<std::uint64_t> g_gnm_ready_fast_forwarded{0};
std::atomic<std::uint64_t> g_spans_summarized{0};
std::atomic<std::uint64_t> g_span_dwords_skipped_zero_pm4{0};
std::atomic<std::uint64_t> g_submitted_copy_skipped{0};
std::atomic<std::uint64_t> g_submitted_copy_bytes_saved{0};
std::atomic<std::uint64_t> g_aux_snapshot_bytes{0};
std::atomic<std::uint64_t> g_predecoded_ccb_commits{0};
std::atomic<std::uint64_t> g_tracker_submit_overflows{0};
std::array<std::atomic<std::uint64_t>, 16> g_fallback_reasons{};

[[nodiscard]] AssemblerMode ParseAssemblerEnvMode() noexcept {
    const char* v = bb_env("BB_ZERO_CP_ASSEMBLER");
    if (v == nullptr || v[0] == '\0') {
        v = bb_env("BB_ZERO_CP");
    }
    if (v == nullptr || v[0] == '\0') {
        return AssemblerMode::On;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return AssemblerMode::Off;
    }
    if (std::strcmp(v, "dry_run") == 0 || std::strcmp(v, "DRY_RUN") == 0 ||
        std::strcmp(v, "verify") == 0 || std::strcmp(v, "VERIFY") == 0) {
        return AssemblerMode::DryRun;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "true") == 0) {
        return AssemblerMode::On;
    }
    return AssemblerMode::Off;
}

[[nodiscard]] constexpr std::uint64_t ReadAddr64(std::uint32_t lo, std::uint32_t hi,
                                                 std::uint32_t hi_bits = 32,
                                                 std::uint32_t lo_mask = ~0u) noexcept {
    const std::uint64_t high =
        hi_bits == 32 ? std::uint64_t(hi) : (std::uint64_t(hi) & ((1ull << hi_bits) - 1ull));
    return (std::uint64_t(lo) & lo_mask) | (high << 32);
}

[[nodiscard]] constexpr std::uint8_t EffectiveVaBits(const AssembleOptions& opts) noexcept {
    return (opts.max_guest_va_bits > 0u && opts.max_guest_va_bits < 64u) ? opts.max_guest_va_bits
                                                                         : 48u;
}

[[nodiscard]] constexpr bool IsMappedGuestRange(std::uint64_t addr, std::uint64_t bytes,
                                                std::uint8_t va_bits,
                                                std::uint64_t min_va) noexcept {
    if (bytes == 0u || addr < min_va) {
        return false;
    }
    const std::uint64_t last = addr + bytes - 1u;
    if (last < addr) {
        return false;
    }
    return (addr >> va_bits) == 0u && (last >> va_bits) == 0u;
}

[[nodiscard]] bool SafeReadGuestBytes(std::uint64_t addr, std::size_t num_bytes, void* out_dst,
                                      std::uint8_t va_bits, std::uint64_t min_va,
                                      const GuestMemoryCallbacks& mem_cb) noexcept {
    if (!IsMappedGuestRange(addr, num_bytes, va_bits, min_va)) {
        return false;
    }
    if (mem_cb.read_bytes != nullptr) {
        return mem_cb.read_bytes(mem_cb.read_ctx, addr, out_dst, num_bytes);
    }
    std::memcpy(out_dst, reinterpret_cast<const void*>(addr), num_bytes);
    return true;
}

[[nodiscard]] bool IsNestedIbProvenReadOnly(std::uint64_t ib_addr, std::size_t ib_bytes,
                                            const GuestMemoryCallbacks& mem_cb) noexcept {
    return mem_cb.is_read_only != nullptr &&
           mem_cb.is_read_only(mem_cb.read_only_ctx, ib_addr, ib_bytes);
}

[[nodiscard]] bool SafeSnapshotGuestDwords(
    std::uint64_t ib_addr, std::uint32_t ib_dw, std::uint8_t va_bits, std::uint64_t min_va,
    const GuestMemoryCallbacks& mem_cb,
    std::vector<std::vector<std::uint32_t>>& ib_storage,
    const std::uint32_t*& out_ptr,
    const ZeroCpInFlightTracker* in_flight_tracker = nullptr,
    bool reject_on_active_compute = false,
    std::uint64_t ignore_unrecorded_stamp = 0) noexcept {
    out_ptr = nullptr;
    if (ib_dw == 0u || ib_dw > kMaxIbSnapshotDwords || (ib_addr & 0x3u) != 0u) {
        return false;
    }
    const std::size_t ib_bytes = std::size_t(ib_dw) * sizeof(std::uint32_t);
    if (!IsMappedGuestRange(ib_addr, ib_bytes, va_bits, min_va)) {
        return false;
    }
    if (mem_cb.is_gpu_modified != nullptr &&
        mem_cb.is_gpu_modified(mem_cb.gpu_modified_ctx, ib_addr, ib_bytes)) {
        return false;
    }
    if (in_flight_tracker != nullptr) {
        if (in_flight_tracker->HasOverlappingWrite(ib_addr, ib_bytes, ignore_unrecorded_stamp)) {
            return false;
        }
        if (reject_on_active_compute &&
            in_flight_tracker->HasUnretiredComputeDispatch(ignore_unrecorded_stamp) &&
            !IsNestedIbProvenReadOnly(ib_addr, ib_bytes, mem_cb)) {
            return false;
        }
    }
    std::vector<std::uint32_t> buf(ib_dw);
    if (!SafeReadGuestBytes(ib_addr, ib_bytes, buf.data(), va_bits, min_va, mem_cb)) {
        return false;
    }
    ib_storage.push_back(std::move(buf));
    out_ptr = ib_storage.back().data();
    return true;
}

[[nodiscard]] constexpr bool EvalWaitCompare(std::uint32_t func, std::uint32_t masked_val,
                                             std::uint32_t masked_ref) noexcept {
    switch (func & 0x7u) {
    case 0u: return false;                   // Never
    case 1u: return masked_val < masked_ref; // Less
    case 2u: return masked_val == masked_ref;// Equal
    case 3u: return masked_val <= masked_ref;// LessEqual
    case 4u: return masked_val > masked_ref; // Greater
    case 5u: return masked_val != masked_ref;// NotEqual
    case 6u: return masked_val >= masked_ref;// GreaterEqual
    case 7u: return true;                    // Always
    }
    return false;
}

/// Reallocation-safe chronological log of intra-submission memory writes (known CPU-visible data
/// from EOP/EOS/ReleaseMem/WriteDataInline/CcbDump vs. GPU-computed writes from DMA/Copy/ZPass).
struct MemWriteEvent {
    enum class Src : std::uint8_t {
        Immediate8 = 0,
        TopDcbWords = 1,
        IbWords = 2,
        CcbStaging = 3,
        UnknownGpu = 4,
        ComputeDispatchBarrier = 5,
    };
    Src src = Src::Immediate8;
    std::uint32_t off = 0;   ///< Word offset (TopDcbWords/IbWords) or byte offset (CcbStaging)
    std::uint32_t bytes = 0;
    std::uint64_t addr = 0;
    std::uint64_t imm = 0;   ///< Used when `src == Src::Immediate8`
};

[[nodiscard]] bool ReadResolvedBytes(std::uint64_t addr, std::size_t num_bytes, void* out_dst,
                                     std::span<const MemWriteEvent> events,
                                     std::span<const std::uint32_t> top_dcb_words,
                                     const AssembledSubmissionPlan& plan,
                                     const ZeroCpInFlightTracker* in_flight_tracker,
                                     std::uint8_t va_bits,
                                     std::uint64_t min_va,
                                     const GuestMemoryCallbacks& mem_cb = {},
                                     bool forbid_unproven_live_read = false,
                                     bool intra_compute_dispatch = false) noexcept {
    if (num_bytes == 0u || num_bytes > 1024u ||
        !IsMappedGuestRange(addr, num_bytes, va_bits, min_va)) {
        return false;
    }
    auto* dst = static_cast<std::uint8_t*>(out_dst);
    std::array<std::uint8_t, 1024> resolved{};
    std::size_t unresolved_count = 0;

    // Tier 1: Intra-submission chronological write log (newest write in current submission wins).
    // When `forbid_unproven_live_read` is true (`COND_EXEC` / `SET_PREDICATION` with strict compute
    // sync), hitting a `ComputeDispatchBarrier` BEFORE finding a newer known write to `cur_va`
    // immediately rejects stale pre-dispatch writes and live CPU RAM, while a newer `WRITE_DATA` /
    // `EOP` / `EOS` / `ReleaseMem` AFTER the dispatch resolves cleanly before reaching the barrier!
    for (std::size_t b = 0; b < num_bytes; ++b) {
        const std::uint64_t cur_va = addr + b;
        for (auto it = events.rbegin(); it != events.rend(); ++it) {
            if (it->src == MemWriteEvent::Src::ComputeDispatchBarrier) {
                if (forbid_unproven_live_read) {
                    return false;
                }
                continue;
            }
            if (cur_va >= it->addr && cur_va < it->addr + it->bytes) {
                if (it->src == MemWriteEvent::Src::UnknownGpu) {
                    return false; // Overwritten by an in-flight GPU op in this submission!
                }
                const std::size_t rel = static_cast<std::size_t>(cur_va - it->addr);
                switch (it->src) {
                case MemWriteEvent::Src::Immediate8:
                    dst[b] = static_cast<std::uint8_t>((it->imm >> (rel * 8u)) & 0xFFu);
                    break;
                case MemWriteEvent::Src::TopDcbWords: {
                    const auto* base =
                        reinterpret_cast<const std::uint8_t*>(top_dcb_words.data() + it->off);
                    dst[b] = base[rel];
                    break;
                }
                case MemWriteEvent::Src::IbWords: {
                    const auto* base =
                        reinterpret_cast<const std::uint8_t*>(plan.ib_words.data() + it->off);
                    dst[b] = base[rel];
                    break;
                }
                case MemWriteEvent::Src::CcbStaging:
                    dst[b] = plan.ccb_staging_bytes[it->off + rel];
                    break;
                case MemWriteEvent::Src::UnknownGpu:
                case MemWriteEvent::Src::ComputeDispatchBarrier:
                    return false;
                }
                resolved[b] = 1u;
                break;
            }
        }
        if (resolved[b] == 0u) {
            ++unresolved_count;
        }
    }

    // Concurrent `AscQueue` hazard gate (§5.2): an unsynchronized async-compute submission runs on
    // an independent queue and is NOT ordered before a local `GfxQueue` `WRITE_DATA`, so even when
    // Tier 1 resolved every byte (`unresolved_count == 0`), `COND_EXEC` / `SET_PREDICATION` must
    // yield to CP while an active `AscQueue` submission could race on guest memory!
    if (forbid_unproven_live_read && in_flight_tracker != nullptr &&
        in_flight_tracker->HasAsyncWriteHazard(addr, num_bytes)) {
        return false;
    }

    // Tier 2: Inter-submission in-flight tracker (single lock acquisition across [addr, +num_bytes)).
    if (unresolved_count != 0u && in_flight_tracker != nullptr) {
        if (!in_flight_tracker->ResolveBytes(addr, num_bytes, dst, resolved.data(),
                                             forbid_unproven_live_read)) {
            return false; // Active inter-submission GPU / compute-clobber write hazard!
        }
        unresolved_count = 0;
        for (std::size_t b = 0; b < num_bytes; ++b) {
            if (resolved[b] == 0u) {
                ++unresolved_count;
            }
        }
    }

    if (unresolved_count == 0u) {
        return true;
    }

    // Tier 3: Live mapped guest memory for any byte untouched by Tiers 1 & 2.
    // Refuse reading live CPU RAM when VRAM mirrors hold newer GPU data, or when evaluating
    // `COND_EXEC` / `SET_PREDICATION` while an unretired compute dispatch may have written UAVs.
    if (mem_cb.is_gpu_modified != nullptr &&
        mem_cb.is_gpu_modified(mem_cb.gpu_modified_ctx, addr, num_bytes)) {
        return false;
    }
    if (forbid_unproven_live_read &&
        (intra_compute_dispatch ||
         (in_flight_tracker != nullptr && in_flight_tracker->HasUnretiredComputeDispatch()))) {
        // Enforced when `strict_compute_cond_sync` passes `forbid_unproven_live_read == true`.
        return false;
    }

    std::array<std::uint8_t, 1024> live_bytes{};
    if (!SafeReadGuestBytes(addr, num_bytes, live_bytes.data(), va_bits, min_va, mem_cb)) {
        return false;
    }
    for (std::size_t b = 0; b < num_bytes; ++b) {
        if (resolved[b] == 0u) {
            dst[b] = live_bytes[b];
        }
    }
    return true;
}

void ExportPlanMemEvents(std::span<const MemWriteEvent> mem_events,
                         std::span<const std::uint32_t> top_dcb_words,
                         AssembledSubmissionPlan& plan) {
    plan.exported_writes.clear();
    plan.exported_write_bytes.clear();
    if (mem_events.empty()) {
        return;
    }
    plan.exported_writes.reserve(mem_events.size());
    for (const MemWriteEvent& ev : mem_events) {
        if (ev.src == MemWriteEvent::Src::ComputeDispatchBarrier) {
            plan.exported_writes.push_back(ExportedMemWrite{
                .kind = ExportedMemWrite::Kind::ComputeDispatchBarrier,
            });
            continue;
        }
        if (ev.bytes == 0u) {
            continue;
        }
        if (ev.src == MemWriteEvent::Src::UnknownGpu ||
            ev.bytes > ZeroCpInFlightTracker::kMaxStagedWriteBytes) {
            plan.exported_writes.push_back(ExportedMemWrite{
                .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                .inline_bytes = 0u,
                .bytes = ev.bytes,
                .addr = ev.addr,
                .imm = 0u,
            });
            continue;
        }
        if (ev.bytes <= 8u) {
            std::uint64_t imm = 0;
            switch (ev.src) {
            case MemWriteEvent::Src::Immediate8:
                imm = ev.imm;
                break;
            case MemWriteEvent::Src::TopDcbWords:
                std::memcpy(&imm, top_dcb_words.data() + ev.off, ev.bytes);
                break;
            case MemWriteEvent::Src::IbWords:
                std::memcpy(&imm, plan.ib_words.data() + ev.off, ev.bytes);
                break;
            case MemWriteEvent::Src::CcbStaging:
                std::memcpy(&imm, plan.ccb_staging_bytes.data() + ev.off, ev.bytes);
                break;
            case MemWriteEvent::Src::UnknownGpu:
            case MemWriteEvent::Src::ComputeDispatchBarrier:
                break;
            }
            plan.exported_writes.push_back(ExportedMemWrite{
                .kind = ExportedMemWrite::Kind::KnownGfxOrdered,
                .inline_bytes = static_cast<std::uint8_t>(ev.bytes),
                .bytes = ev.bytes,
                .addr = ev.addr,
                .imm = imm,
            });
            continue;
        }
        const auto staged_off = static_cast<std::uint64_t>(plan.exported_write_bytes.size());
        const std::uint8_t* src_ptr = nullptr;
        switch (ev.src) {
        case MemWriteEvent::Src::TopDcbWords:
            src_ptr = reinterpret_cast<const std::uint8_t*>(top_dcb_words.data() + ev.off);
            break;
        case MemWriteEvent::Src::IbWords:
            src_ptr = reinterpret_cast<const std::uint8_t*>(plan.ib_words.data() + ev.off);
            break;
        case MemWriteEvent::Src::CcbStaging:
            src_ptr = plan.ccb_staging_bytes.data() + ev.off;
            break;
        default:
            break;
        }
        if (src_ptr == nullptr) {
            plan.exported_writes.push_back(ExportedMemWrite{
                .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                .inline_bytes = 0u,
                .bytes = ev.bytes,
                .addr = ev.addr,
                .imm = 0u,
            });
            continue;
        }
        plan.exported_write_bytes.insert(plan.exported_write_bytes.end(), src_ptr,
                                         src_ptr + ev.bytes);
        plan.exported_writes.push_back(ExportedMemWrite{
            .kind = ExportedMemWrite::Kind::KnownGfxOrdered,
            .inline_bytes = 0u,
            .bytes = ev.bytes,
            .addr = ev.addr,
            .imm = staged_off,
        });
    }
}

enum class PredEval : std::uint8_t {
    KnownDraw = 0,
    KnownSkip = 1,
    Unknown = 2,
};

struct PredicationTracker {
    struct Test {
        std::uint32_t op = 0; // 1=ZPass, 2=PrimCount, 3=Bool64, 4=Bool32
        std::uint64_t address = 0;
    };
    std::vector<Test> tests{};
    bool active = false;
    bool inherited_unknown = false;
    bool evaluated = false;
    PredEval cached_eval = PredEval::KnownDraw;
    bool draw_if_true = true;
    bool hint_no_wait = false;

    void Reset(bool initial_active) noexcept {
        tests.clear();
        active = initial_active;
        inherited_unknown = initial_active;
        evaluated = false;
        cached_eval = PredEval::KnownDraw;
        draw_if_true = true;
        hint_no_wait = false;
    }

    bool OnSetPredication(const std::uint32_t* body, std::uint32_t body_words) noexcept {
        if (body_words < 2u) {
            return false;
        }
        const std::uint32_t op = (body[1] >> 16) & 0x7u;
        if (op == 0u) { // Clear
            active = false;
            inherited_unknown = false;
            evaluated = false;
            tests.clear();
            return true;
        }
        if (op > 4u) {
            return false;
        }
        const bool cont = ((body[1] >> 31) & 1u) != 0u;
        if (!cont || !active) {
            tests.clear();
            inherited_unknown = false;
        } else if (inherited_unknown) {
            // `Continue` appended onto an unknown predicate left active by an earlier submission.
            evaluated = false;
            return true;
        }
        const std::uint64_t addr = ReadAddr64(body[0], body[1], 8u, ~0x3u);
        tests.push_back({op, addr});
        active = true;
        evaluated = false;
        draw_if_true = ((body[1] >> 8) & 1u) != 0u;
        hint_no_wait = ((body[1] >> 12) & 1u) != 0u;
        return true;
    }

    /// Evaluates active predication identically to `CommandProcessor::PredicationSkips`
    /// (`cp_graphics.cpp:2268-2314`), returning `Unknown` whenever a required memory source is
    /// unmapped, written by an in-flight GPU op, or unready with `hint_no_wait == false`.
    [[nodiscard]] PredEval Evaluate(std::span<const MemWriteEvent> mem_events,
                                    std::span<const std::uint32_t> top_dcb_words,
                                    const AssembledSubmissionPlan& plan,
                                    const AssembleOptions& opts,
                                    std::uint8_t va_bits,
                                    bool intra_compute_dispatch = false) noexcept {
        if (!active) {
            return PredEval::KnownDraw;
        }
        if (inherited_unknown) {
            return PredEval::Unknown;
        }
        if (evaluated) {
            return cached_eval;
        }
        bool any = false;
        bool ready = true;
        const std::uint32_t pairs = opts.num_counter_pairs != 0u ? opts.num_counter_pairs : 8u;
        for (const Test& t : tests) {
            switch (t.op) {
            case 1u: { // ZPass
                constexpr std::uint64_t kValid = 0x8000000000000000ull;
                if (pairs > 64u) {
                    return PredEval::Unknown;
                }
                std::array<std::uint64_t, 128> counters{};
                if (!ReadResolvedBytes(t.address, std::size_t(pairs) * 16u, counters.data(),
                                       mem_events, top_dcb_words, plan, opts.in_flight_tracker,
                                       va_bits, opts.min_mapped_guest_va, opts.mem_cb,
                                       opts.strict_compute_cond_sync, intra_compute_dispatch)) {
                    return PredEval::Unknown;
                }
                std::uint64_t samples = 0;
                for (std::uint32_t p = 0; p < pairs; ++p) {
                    const std::uint64_t begin = counters[p * 2u];
                    const std::uint64_t end = counters[p * 2u + 1u];
                    if ((begin & kValid) == 0u || (end & kValid) == 0u) {
                        ready = false;
                        continue;
                    }
                    samples += (end & ~kValid) - (begin & ~kValid);
                }
                any |= (samples != 0u);
                break;
            }
            case 2u: // PrimCount (matches `cp_graphics.cpp:2304`)
                any |= !draw_if_true;
                break;
            case 3u: { // Bool64
                std::uint64_t val64 = 0;
                if (!ReadResolvedBytes(t.address, sizeof(val64), &val64, mem_events, top_dcb_words,
                                       plan, opts.in_flight_tracker, va_bits,
                                       opts.min_mapped_guest_va, opts.mem_cb,
                                       opts.strict_compute_cond_sync, intra_compute_dispatch)) {
                    return PredEval::Unknown;
                }
                any |= (val64 != 0ull);
                break;
            }
            case 4u: { // Bool32
                std::uint32_t val32 = 0;
                if (!ReadResolvedBytes(t.address, sizeof(val32), &val32, mem_events, top_dcb_words,
                                       plan, opts.in_flight_tracker, va_bits,
                                       opts.min_mapped_guest_va, opts.mem_cb,
                                       opts.strict_compute_cond_sync, intra_compute_dispatch)) {
                    return PredEval::Unknown;
                }
                any |= (val32 != 0u);
                break;
            }
            default:
                return PredEval::Unknown;
            }
        }
        if (!ready && !hint_no_wait) {
            return PredEval::Unknown;
        }
        const bool draw = (!ready && hint_no_wait) || (draw_if_true ? any : !any);
        evaluated = true;
        cached_eval = draw ? PredEval::KnownDraw : PredEval::KnownSkip;
        return cached_eval;
    }
};

/// Coroutine stepping state for the Constant Engine (`ccb` + up to 4 nested `IndirectBufferConst`).
struct CcbFrame {
    const std::uint32_t* begin = nullptr;
    const std::uint32_t* at = nullptr;
    const std::uint32_t* end = nullptr;
};

struct CcbStepper {
    std::array<CcbFrame, kMaxIbConstDepth> stack{};
    int top = -1;
    const PredecodedCcb* predecoded = nullptr;
    std::size_t pre_cursor = 0;
    const ZeroCpCeState* base_ce = nullptr;
    std::unique_ptr<AssembledSubmissionPlan::ConstRamArray> modified_ram{};
    std::uint64_t ce_dst_base = 0;
    std::uint32_t ce_count = 0;
    std::uint32_t de_count = 0;
    std::uint8_t va_bits = 48;
    std::uint64_t min_mapped_va = 0x1000ull;
    GuestMemoryCallbacks mem_cb{};
    const ZeroCpInFlightTracker* tracker = nullptr;
    bool strict_compute_sync = true;
    bool use_plan_pool = true;
    std::vector<std::vector<std::uint32_t>> ib_storage{};

    void Init(std::span<const std::uint32_t> ccb, const ZeroCpCeState& initial,
              std::uint8_t max_va_bits = 48,
              std::uint64_t min_guest_va = 0x1000ull,
              const PredecodedCcb* pre = nullptr,
              GuestMemoryCallbacks cb = {},
              const ZeroCpInFlightTracker* in_flight_trk = nullptr,
              bool strict_cs = true,
              bool pool_enabled = true) noexcept {
        base_ce = &initial;
        modified_ram.reset();
        ib_storage.clear();
        use_plan_pool = pool_enabled;
        ce_dst_base = initial.ce_dst_base;
        ce_count = 0;
        de_count = 0;
        va_bits = max_va_bits;
        min_mapped_va = min_guest_va;
        mem_cb = cb;
        tracker = in_flight_trk;
        strict_compute_sync = strict_cs;
        predecoded = pre;
        pre_cursor = 0;
        top = -1;
        if (predecoded == nullptr && !ccb.empty()) {
            top = 0;
            stack[0] = {ccb.data(), ccb.data(), ccb.data() + ccb.size()};
        }
    }

    [[nodiscard]] const std::uint8_t* RamData() const noexcept {
        return modified_ram ? modified_ram->data() : base_ce->constant_ram.data();
    }

    [[nodiscard]] bool Done() const noexcept {
        if (predecoded != nullptr) {
            if (!predecoded->valid) {
                return false;
            }
            return pre_cursor >= predecoded->ops.size();
        }
        return top < 0;
    }

    enum class StepResult : std::uint8_t {
        Done = 0,
        PausedOnDeDiff = 1,
        BadPacket = 2,
    };

    /// Advances the CCB until either all levels finish or `WAIT_ON_DE_COUNTER_DIFF` blocks.
    StepResult RunUntilBlocked(AssembledSubmissionPlan& plan,
                               std::vector<MemWriteEvent>& mem_events,
                               std::uint16_t cur_slice_info) noexcept {
        if (predecoded != nullptr) {
            if (!predecoded->valid) {
                return StepResult::BadPacket;
            }
            while (pre_cursor < predecoded->ops.size()) {
                const PredecodedCcbOp& pop = predecoded->ops[pre_cursor];
                switch (pop.kind) {
                case PredecodedCcbOpKind::SetCeBase:
                    ce_dst_base = pop.dst_or_base;
                    break;
                case PredecodedCcbOpKind::WriteConstRam: {
                    if (std::size_t(pop.ram_off) + pop.bytes_or_arg >
                        ZeroCpCeState::kConstRamBytes) {
                        return StepResult::BadPacket;
                    }
                    if (!modified_ram) {
                        if (use_plan_pool && plan.recycled_ce_ram) {
                            modified_ram = std::move(plan.recycled_ce_ram);
                            *modified_ram = base_ce->constant_ram;
                        } else {
                            modified_ram = std::make_unique<AssembledSubmissionPlan::ConstRamArray>(
                                base_ce->constant_ram);
                        }
                    }
                    std::memcpy(modified_ram->data() + pop.ram_off,
                                predecoded->write_bytes.data() + pop.payload_off,
                                pop.bytes_or_arg);
                    break;
                }
                case PredecodedCcbOpKind::DumpConstRam: {
                    const std::uint32_t bytes = pop.bytes_or_arg;
                    if (std::size_t(pop.ram_off) + bytes > ZeroCpCeState::kConstRamBytes) {
                        return StepResult::BadPacket;
                    }
                    if (bytes != 0u) {
                        const std::uint8_t* ram_ptr = RamData();
                        const auto staging_off =
                            static_cast<std::uint32_t>(plan.ccb_staging_bytes.size());
                        plan.ccb_staging_bytes.insert(plan.ccb_staging_bytes.end(),
                                                      ram_ptr + pop.ram_off,
                                                      ram_ptr + pop.ram_off + bytes);
                        mem_events.push_back(MemWriteEvent{
                            .src = MemWriteEvent::Src::CcbStaging,
                            .off = staging_off,
                            .bytes = bytes,
                            .addr = pop.dst_or_base,
                            .imm = 0,
                        });
                        plan.ops.push_back(PlanOp{
                            .kind = PlanOpKind::CcbDump,
                            .slice_info = cur_slice_info,
                            .dcb_off = 0,
                            .a0 = pop.dst_or_base,
                            .a1 = pop.ram_off,
                            .aux0 = staging_off,
                            .aux1 = bytes,
                        });
                        plan.op_aux_offs.push_back(~0u);
                        ++plan.ccb_dumps;
                    }
                    break;
                }
                case PredecodedCcbOpKind::IncrementCeCounter:
                    ++ce_count;
                    break;
                case PredecodedCcbOpKind::WaitOnDeCounterDiff: {
                    const std::uint32_t ahead = ce_count - de_count;
                    if (static_cast<std::int32_t>(ahead) >= 0 && ahead >= pop.bytes_or_arg) {
                        return StepResult::PausedOnDeDiff;
                    }
                    break;
                }
                }
                ++pre_cursor;
            }
            return StepResult::Done;
        }
        std::uint32_t safety_steps = 0;
        constexpr std::uint32_t kMaxCcbPackets = 1u << 18;
        while (top >= 0) {
            if (++safety_steps > kMaxCcbPackets) {
                return StepResult::BadPacket;
            }
            CcbFrame& f = stack[static_cast<std::size_t>(top)];
            if (f.at >= f.end) {
                --top;
                continue;
            }
            const std::uint32_t hdr = *f.at;
            const std::uint32_t type = hdr >> 30;
            if (type == 2u) {
                ++f.at;
                continue;
            }
            if (type != 3u) {
                return StepResult::BadPacket;
            }
            const Header h{hdr};
            const std::uint32_t body_words = h.BodyWords();
            if (f.at + 1u + body_words > f.end) {
                return StepResult::BadPacket;
            }
            const std::uint32_t* body = f.at + 1u;
            switch (h.Opcode()) {
            case Op::Nop:
                break;

            case Op::SetBase: {
                if (body_words < 3u) {
                    return StepResult::BadPacket;
                }
                const std::uint32_t idx = body[0] & 0xFu;
                if (idx == 2u) {
                    ce_dst_base = ReadAddr64(body[1], body[2], 16u, ~0x3u);
                }
                break;
            }

            case Op::WriteConstRam: {
                if (body_words < 2u) {
                    return StepResult::BadPacket;
                }
                const std::uint32_t byte_off = body[0] & 0xFFFFu;
                const std::uint32_t write_bytes = (body_words - 1u) * 4u;
                if (std::size_t(byte_off) + write_bytes > ZeroCpCeState::kConstRamBytes) {
                    return StepResult::BadPacket;
                }
                if (!modified_ram) {
                    if (use_plan_pool && plan.recycled_ce_ram) {
                        modified_ram = std::move(plan.recycled_ce_ram);
                        *modified_ram = base_ce->constant_ram;
                    } else {
                        modified_ram = std::make_unique<AssembledSubmissionPlan::ConstRamArray>(
                            base_ce->constant_ram);
                    }
                }
                std::memcpy(modified_ram->data() + byte_off, body + 1u, write_bytes);
                break;
            }

            case Op::DumpConstRam:
            case Op::DumpConstRamOffset: {
                const bool by_offset = (h.Opcode() == Op::DumpConstRamOffset);
                if (body_words < (by_offset ? 3u : 4u)) {
                    return StepResult::BadPacket;
                }
                const std::uint32_t ram_off = body[0] & 0xFFFFu;
                const std::uint32_t num_dw = body[1] & 0x7FFFu;
                const std::uint32_t bytes = num_dw * 4u;
                if (std::size_t(ram_off) + bytes > ZeroCpCeState::kConstRamBytes) {
                    return StepResult::BadPacket;
                }
                const std::uint64_t dst_addr =
                    by_offset ? (ce_dst_base + std::uint64_t(body[2]))
                              : ReadAddr64(body[2], body[3], 16u, ~0u);
                if (bytes != 0u) {
                    const std::uint8_t* ram_ptr = RamData();
                    const auto staging_off =
                        static_cast<std::uint32_t>(plan.ccb_staging_bytes.size());
                    plan.ccb_staging_bytes.insert(plan.ccb_staging_bytes.end(),
                                                  ram_ptr + ram_off,
                                                  ram_ptr + ram_off + bytes);
                    mem_events.push_back(MemWriteEvent{
                        .src = MemWriteEvent::Src::CcbStaging,
                        .off = staging_off,
                        .bytes = bytes,
                        .addr = dst_addr,
                        .imm = 0,
                    });
                    plan.ops.push_back(PlanOp{
                        .kind = PlanOpKind::CcbDump,
                        .slice_info = cur_slice_info,
                        .dcb_off = 0,
                        .a0 = dst_addr,
                        .a1 = ram_off,
                        .aux0 = staging_off,
                        .aux1 = bytes,
                    });
                    plan.op_aux_offs.push_back(~0u);
                    ++plan.ccb_dumps;
                }
                break;
            }

            case Op::IncrementCeCounter:
                ++ce_count;
                break;

            case Op::WaitOnDeCounterDiff: {
                if (body_words < 1u) {
                    return StepResult::BadPacket;
                }
                const std::uint32_t ahead = ce_count - de_count;
                if (static_cast<std::int32_t>(ahead) >= 0 && ahead >= body[0]) {
                    return StepResult::PausedOnDeDiff;
                }
                break;
            }

            case Op::IndirectBufferConst: {
                if (body_words < 3u) {
                    return StepResult::BadPacket;
                }
                if ((body[0] & 0x3u) != 0u) {
                    return StepResult::BadPacket;
                }
                const std::uint64_t ib_addr = ReadAddr64(body[0], body[1], 16u, ~0x3u);
                const std::uint32_t ib_dwords = body[2] & 0xFFFFFu;
                const std::size_t ib_bytes = std::size_t(ib_dwords) * sizeof(std::uint32_t);
                for (const MemWriteEvent& ev : mem_events) {
                    if (ev.bytes != 0u && ib_addr < ev.addr + ev.bytes &&
                        ev.addr < ib_addr + ib_bytes) {
                        // A prior `DumpConstRam` / `DumpConstRamOffset` (or DCB write) in the same
                        // submission modifies the nested CCB before CE fetches it (#32).
                        return StepResult::BadPacket;
                    }
                }
                const bool chain = ((body[2] >> 20) & 1u) != 0u;
                const std::uint32_t* ib_ptr = nullptr;
                if (!SafeSnapshotGuestDwords(ib_addr, ib_dwords, va_bits, min_mapped_va, mem_cb,
                                             ib_storage, ib_ptr, tracker, strict_compute_sync)) {
                    return StepResult::BadPacket;
                }
                if (chain) {
                    f = {ib_ptr, ib_ptr, ib_ptr + ib_dwords};
                    continue;
                }
                if (static_cast<std::uint32_t>(top + 1) >= kMaxIbConstDepth) {
                    return StepResult::BadPacket;
                }
                f.at += 1u + body_words;
                ++top;
                stack[static_cast<std::size_t>(top)] = {ib_ptr, ib_ptr, ib_ptr + ib_dwords};
                continue;
            }

            default:
                return StepResult::BadPacket;
            }
            f.at += 1u + body_words;
        }
        return StepResult::Done;
    }
};

static_assert(CompactRegShadow::kCompactWords == Gcn::kCompactNumWords);
static_assert(CompactRegShadow::kCompactSubPages == Gcn::kCompactNumSubPages);
static_assert(CompactRegShadow::kCompactLineWords == Gcn::kCompactLineWords);
static_assert(CompactRegShadow::kCompactLines == Gcn::kCompactNumLines);
static_assert(sizeof(SegmentAccumulator::known) == 224u);
static_assert(sizeof(SegmentAccumulator::dirty_lines) == 16u);

consteval bool VerifyCompactRegSubPageBijection() {
    for (std::uint32_t page = 0; page < Gcn::kNumSubPages; ++page) {
        const std::uint32_t c_base = Gcn::kSubPageBase[page];
        if (c_base >= Gcn::kCompactShGfxBase) {
            const std::uint32_t pm4_base = page << Gcn::kSubPageShift;
            if (Gcn::CompactWordToPm4(c_base) != pm4_base) {
                return false;
            }
            if (Gcn::CompactWordToPm4(c_base + 63u) != pm4_base + 63u) {
                return false;
            }
        }
    }
    return true;
}
static_assert(VerifyCompactRegSubPageBijection());

/// Single-pass algebraic tracker (`P2-1`) of cross-submission `BbGameAsync` + `BbGnmReady` mirror
/// state (`sh[0..511]`, `step_rate_0/1`, `stage_enable`, 6-stage `*_ud_lib_mask` provenance, and
/// `cp_rollover_pending` transfer) with non-destructive `g_lib_regs` ticket deduplication.
struct MirrorTracker {
    static constexpr std::uint64_t kAddr48Mask = 0xFFFFFFFFFFFFull;
    static constexpr std::uint32_t kMaxNopRunDwords = 16u;
    static constexpr std::uint32_t kStepRate0CtxOff = 0x02A8u;
    static constexpr std::uint32_t kStepRate1CtxOff = 0x02A9u;
    static constexpr std::uint32_t kStageEnableCtxOff = 0x02D5u;

    PeekLibSetRegFn peek_fn = nullptr;
    void* peek_ctx = nullptr;

    std::array<std::uint64_t, MirrorSummary::kShMaskWords> sh_written{};
    std::array<std::uint32_t, MirrorSummary::kShWords> sh_values{};
    MirrorSummary summary{};
    std::vector<std::uint64_t> tickets{};

    /// Starts in the symbolic "initial rollover" window (`ScanBuffer` `depth == 0` entry).
    bool nop_pending = true;
    bool nop_from_initial_rollover = true;
    std::uint32_t nop_dwords = 0u;
    bool top_level_chained = false;

    void Init(const AssembleOptions& opts) noexcept {
        peek_fn = opts.peek_lib_set_reg;
        peek_ctx = opts.peek_lib_set_reg_ctx;
        sh_written.fill(0ull);
        summary.ResetKeepCapacity();
        tickets.clear();
        nop_pending = true;
        nop_from_initial_rollover = true;
        nop_dwords = 0u;
        top_level_chained = false;
    }

    void ClearNop() noexcept {
        nop_pending = false;
        nop_from_initial_rollover = false;
        nop_dwords = 0u;
    }

    [[nodiscard]] bool TakeLibTicket(std::uint64_t guest_va) {
        if (peek_fn == nullptr) {
            return false;
        }
        const std::uint64_t addr = guest_va & kAddr48Mask;
        if (addr == 0u) {
            return false;
        }
        if (!tickets.empty() && addr <= tickets.back()) {
            if (std::find(tickets.begin(), tickets.end(), addr) != tickets.end()) {
                return false; // Already consumed earlier in this same submission (e.g. repeated IB).
            }
        }
        if (!peek_fn(peek_ctx, addr)) {
            return false;
        }
        tickets.push_back(addr);
        return true;
    }

    void OnNop(std::uint64_t guest_va, std::uint32_t pkt_dwords) {
        if (TakeLibTicket(guest_va)) {
            nop_pending = true;
            nop_from_initial_rollover = false;
            nop_dwords = pkt_dwords;
        } else if (nop_pending) {
            nop_dwords += pkt_dwords;
            if (nop_dwords > kMaxNopRunDwords) {
                ClearNop();
            }
        }
    }

    void OnSetShReg(std::uint64_t guest_va, const std::uint32_t* body, std::uint32_t body_words) {
        const bool direct_lib = TakeLibTicket(guest_va);
        const bool own_lib = direct_lib || (nop_pending && !nop_from_initial_rollover);
        const bool from_init_roll = !own_lib && nop_pending && nop_from_initial_rollover;
        if (!direct_lib && nop_pending && nop_from_initial_rollover) {
            summary.used_initial_rollover = 1u;
        }
        ClearNop();
        if (body_words < 1u) {
            return;
        }
        const std::uint32_t first = body[0] & 0xFFFFu;
        if (first >= MirrorSummary::kShWords) {
            return;
        }
        const std::uint32_t count = body_words - 1u;
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::uint32_t idx = first + k;
            if (idx >= MirrorSummary::kShWords) {
                break;
            }
            sh_values[idx] = body[1u + k];
            sh_written[idx >> 6] |= (1ull << (idx & 63u));
            // Six 64-word stage stride blocks starting at `kPsBlock = 0x08`:
            // PS=0x08, VS=0x48, GS=0x88, ES=0xC8, HS=0x108, LS=0x148; UD words sit at `+4..+19`.
            if (idx >= 0x08u && idx < 0x188u) {
                const std::uint32_t rel = idx - 0x08u;
                const std::uint32_t stage = rel >> 6;
                const std::uint32_t off = rel & 0x3Fu;
                if (off >= 4u && off < 20u) {
                    const auto bit = static_cast<std::uint16_t>(1u << (off - 4u));
                    summary.ud_written[stage] |= bit;
                    if (own_lib) {
                        summary.ud_lib_set[stage] |= bit;
                        summary.ud_from_initial_rollover[stage] &= static_cast<std::uint16_t>(~bit);
                    } else if (from_init_roll) {
                        summary.ud_lib_set[stage] &= static_cast<std::uint16_t>(~bit);
                        summary.ud_from_initial_rollover[stage] |= bit;
                    } else {
                        summary.ud_lib_set[stage] &= static_cast<std::uint16_t>(~bit);
                        summary.ud_from_initial_rollover[stage] &= static_cast<std::uint16_t>(~bit);
                    }
                }
            }
        }
    }

    void OnClearState() noexcept {
        ClearNop();
        summary.had_clear_state = true;
        sh_written.fill(0);
        sh_values.fill(0);
        summary.step_written_mask = 0u;
        summary.step_rate_0 = 1u;
        summary.step_rate_1 = 1u;
        summary.has_stage_enable = 0u;
        summary.stage_enable = 0u;
        summary.ud_written.fill(0);
        summary.ud_lib_set.fill(0);
        summary.ud_from_initial_rollover.fill(0);
    }

    void OnSetContextReg(const std::uint32_t* body, std::uint32_t body_words) noexcept {
        ClearNop();
        if (body_words < 1u) {
            return;
        }
        const std::uint32_t first = body[0] & 0xFFFFu;
        const std::uint32_t count = body_words - 1u;
        if (first <= kStepRate0CtxOff && kStepRate0CtxOff < first + count) {
            summary.step_rate_0 = body[1u + (kStepRate0CtxOff - first)];
            summary.step_written_mask |= 1u;
        }
        if (first <= kStepRate1CtxOff && kStepRate1CtxOff < first + count) {
            summary.step_rate_1 = body[1u + (kStepRate1CtxOff - first)];
            summary.step_written_mask |= 2u;
        }
        if (first <= kStageEnableCtxOff && kStageEnableCtxOff < first + count) {
            summary.stage_enable = body[1u + (kStageEnableCtxOff - first)];
            summary.has_stage_enable = 1u;
        }
    }

    void OnOtherPacket() noexcept {
        ClearNop();
    }

    void ApplySpanSummary(const SpanZeroCpSummary& sum) noexcept {
        ClearNop();
        for (const SpanZeroCpRegDelta& d : sum.reg_deltas) {
            if (d.word >= Bank::Sh && d.word < Bank::Sh + MirrorSummary::kShWords) {
                const std::uint32_t idx = d.word - Bank::Sh;
                sh_values[idx] = d.value;
                sh_written[idx >> 6] |= (1ull << (idx & 63u));
                if (idx >= 0x08u && idx < 0x188u) {
                    const std::uint32_t rel = idx - 0x08u;
                    const std::uint32_t stage = rel >> 6;
                    const std::uint32_t off = rel & 0x3Fu;
                    if (off >= 4u && off < 20u) {
                        const auto bit = static_cast<std::uint16_t>(1u << (off - 4u));
                        summary.ud_written[stage] |= bit;
                        summary.ud_lib_set[stage] &= static_cast<std::uint16_t>(~bit);
                        summary.ud_from_initial_rollover[stage] &= static_cast<std::uint16_t>(~bit);
                    }
                }
            } else if (d.word == Bank::Context + kStepRate0CtxOff) {
                summary.step_rate_0 = d.value;
                summary.step_written_mask |= 1u;
            } else if (d.word == Bank::Context + kStepRate1CtxOff) {
                summary.step_rate_1 = d.value;
                summary.step_written_mask |= 2u;
            } else if (d.word == Bank::Context + kStageEnableCtxOff) {
                summary.stage_enable = d.value;
                summary.has_stage_enable = 1u;
            }
        }
    }

    void Finalize(std::uint64_t guest_dcb_addr, std::uint32_t top_dcb_dwords,
                  AssembledSubmissionPlan& out_plan) {
        if (!top_level_chained) {
            const std::uint64_t guest_end =
                (guest_dcb_addr & kAddr48Mask) + std::uint64_t(top_dcb_dwords) * sizeof(std::uint32_t);
            if (nop_pending) {
                if (nop_from_initial_rollover) {
                    summary.initial_rollover_reaches_end = 1u;
                } else {
                    summary.end_nop_pending = 1u;
                }
            } else if (TakeLibTicket(guest_end)) {
                summary.end_boundary_lib_ticket = 1u;
            }
        }
        summary.sh_written = sh_written;
        std::size_t total_sh = 0;
        for (std::uint64_t mask : sh_written) {
            total_sh += static_cast<std::size_t>(std::popcount(mask));
        }
        summary.sh_deltas.reserve(total_sh);
        for (std::uint32_t w = 0; w < MirrorSummary::kShMaskWords; ++w) {
            std::uint64_t bits = sh_written[w];
            while (bits != 0u) {
                const auto b = static_cast<std::uint32_t>(std::countr_zero(bits));
                bits &= (bits - 1ull);
                const std::uint32_t idx = w * 64u + b;
                summary.sh_deltas.push_back(RegWordDelta{idx, sh_values[idx]});
            }
        }
        summary.valid = true;
        auto& dst = out_plan.mirror_summary;
        dst.valid = true;
        dst.had_clear_state = summary.had_clear_state;
        dst.sh_written = summary.sh_written;
        dst.sh_deltas.assign(summary.sh_deltas.begin(), summary.sh_deltas.end());
        dst.step_written_mask = summary.step_written_mask;
        dst.has_stage_enable = summary.has_stage_enable;
        dst.used_initial_rollover = summary.used_initial_rollover;
        dst.initial_rollover_reaches_end = summary.initial_rollover_reaches_end;
        dst.end_nop_pending = summary.end_nop_pending;
        dst.end_boundary_lib_ticket = summary.end_boundary_lib_ticket;
        dst.reserved = 0u;
        dst.step_rate_0 = summary.step_rate_0;
        dst.step_rate_1 = summary.step_rate_1;
        dst.stage_enable = summary.stage_enable;
        dst.ud_written = summary.ud_written;
        dst.ud_lib_set = summary.ud_lib_set;
        dst.ud_from_initial_rollover = summary.ud_from_initial_rollover;
        out_plan.lib_set_reg_tickets.assign(tickets.begin(), tickets.end());
    }
};

void CaptureContextRegHints(const std::uint32_t* body, std::uint32_t body_words,
                            std::uint32_t max_rem_dwords, SegmentAccumulator& seg) {
    if (body_words < 1u) {
        return;
    }
    const std::uint32_t reg = Bank::Context + (body[0] & 0xFFFFu);
    const std::uint32_t* values = body + 1u;
    const std::uint32_t count_field = body_words - 1u;
    if (reg >= kCbColor0BaseReg && reg < kCbColor0BaseReg + 8u * kCbColorStride &&
        (reg - kCbColor0BaseReg) % kCbColorStride == 0u) {
        const auto target = static_cast<std::uint8_t>((reg - kCbColor0BaseReg) / kCbColorStride);
        if (count_field == 0x0Eu || count_field == 0x0Du || count_field == 0x0Bu) {
            if (2u + count_field + 1u < max_rem_dwords && values[count_field] == kNopHintHeader) {
                seg.WriteExtent(target, false, values[count_field + 1u]);
            }
        } else {
            seg.WriteExtent(target, false, 0u);
        }
    } else if (reg >= kCbColor0CmaskReg && reg < kCbColor0CmaskReg + 8u * kCbColorStride &&
               (reg - kCbColor0CmaskReg) % kCbColorStride == 0u) {
        const auto target = static_cast<std::uint8_t>((reg - kCbColor0CmaskReg) / kCbColorStride);
        if (count_field == 0x04u && 2u + count_field + 1u < max_rem_dwords &&
            values[count_field] == kNopHintHeader) {
            seg.WriteExtent(target, false, values[count_field + 1u]);
        }
    } else if (reg == kDbZInfoReg) {
        if (count_field == 8u) {
            if (2u + 21u < max_rem_dwords && values[20] == kNopHintHeader) {
                seg.WriteExtent(0u, true, values[21]);
            }
        } else {
            seg.WriteExtent(0u, true, 0u);
        }
    }
}

bool ApplyPacketRegsToSegment(Op op, const std::uint32_t* body, std::uint32_t body_words,
                              std::uint32_t max_rem_dwords, SegmentAccumulator& seg,
                              AssembledSubmissionPlan& plan, std::uint32_t dcb_off,
                              std::uint16_t slice_info = 0) {
    switch (op) {
    case Op::ClearState:
        seg.OnClearState();
        plan.had_clear_state = true;
        plan.ops.push_back(PlanOp{
            .kind = PlanOpKind::ClearState,
            .slice_info = slice_info,
            .dcb_off = dcb_off,
        });
        plan.op_aux_offs.push_back(~0u);
        return true;

    case Op::SetConfigReg:
    case Op::SetContextReg:
    case Op::SetShReg:
    case Op::SetUconfigReg: {
        if (body_words < 1u) {
            return false;
        }
        const std::uint32_t off = body[0] & 0xFFFFu;
        const std::uint32_t count = body_words - 1u;
        if (op == Op::SetShReg &&
            off >= AssembledSubmissionPlan::kComputeShOffset &&
            off <= AssembledSubmissionPlan::kComputeShOffset +
                       AssembledSubmissionPlan::kComputeWords) {
            const std::uint32_t cs_off = off - AssembledSubmissionPlan::kComputeShOffset;
            if (cs_off + count > AssembledSubmissionPlan::kComputeWords) {
                return false;
            }
            for (std::uint32_t k = 0; k < count; ++k) {
                seg.WriteCs(static_cast<std::uint16_t>(cs_off + k), body[1u + k]);
            }
            return true;
        }
        const std::uint32_t bank = op == Op::SetConfigReg    ? Bank::Config
                                   : op == Op::SetContextReg ? Bank::Context
                                   : op == Op::SetShReg      ? Bank::Sh
                                                             : Bank::Uconfig;
        const std::uint32_t idx = bank + off;
        if (count != 0u && idx + count > AssembledSubmissionPlan::kNumGfxRegs) {
            return false;
        }
        seg.WriteRegRange(idx, body + 1u, count);
        if (op == Op::SetContextReg) {
            CaptureContextRegHints(body, body_words, max_rem_dwords, seg);
        }
        return true;
    }

    case Op::IndexType:
        if (body_words < 1u) return false;
        seg.WriteReg(Reg::VgtDmaIndexType, body[0]);
        return true;

    case Op::NumInstances:
        if (body_words < 1u) return false;
        seg.WriteReg(Reg::VgtNumInstances, body[0]);
        return true;

    case Op::IndexBase:
        if (body_words < 2u) return false;
        seg.WriteReg(Reg::VgtDmaBase, body[0]);
        seg.WriteReg(Reg::VgtDmaBaseHi, (seg.cur_vgt_dma_base_hi & ~0xFFu) | (body[1] & 0xFFu));
        return true;

    case Op::IndexBufferSize:
        if (body_words < 1u) return false;
        seg.WriteReg(Reg::VgtNumIndices, body[0]);
        return true;

    case Op::DrawIndex2:
        if (body_words < 5u) return false;
        seg.WriteReg(Reg::VgtDmaMaxSize, body[0]);
        seg.WriteReg(Reg::VgtDmaBase, body[1]);
        seg.WriteReg(Reg::VgtDmaBaseHi, (seg.cur_vgt_dma_base_hi & ~0xFFu) | (body[2] & 0xFFu));
        seg.WriteReg(Reg::VgtNumIndices, body[3]);
        seg.WriteReg(Reg::VgtDrawInitiator, body[4]);
        return true;

    case Op::DrawIndexOffset2:
        if (body_words < 4u) return false;
        seg.WriteReg(Reg::VgtDmaMaxSize, body[0]);
        seg.WriteReg(Reg::VgtNumIndices, body[2]);
        seg.WriteReg(Reg::VgtDrawInitiator, body[3]);
        return true;

    case Op::DrawIndexAuto:
        if (body_words < 2u) return false;
        seg.WriteReg(Reg::VgtNumIndices, body[0]);
        seg.WriteReg(Reg::VgtDrawInitiator, body[1]);
        return true;

    default:
        return true;
    }
}

[[nodiscard]] bool RequiresHookRecord(NonDrawKind kind) noexcept {
    switch (kind) {
    case NonDrawKind::DispatchDirect:
    case NonDrawKind::DispatchIndirect:
    case NonDrawKind::EventWriteEop:
    case NonDrawKind::WaitRegMem:
    case NonDrawKind::DmaData:
    case NonDrawKind::WaitOnCe:
    case NonDrawKind::IncrementDe:
    case NonDrawKind::ReleaseMem:
        return true;
    default:
        return false;
    }
}

struct DcbWalkFrame {
    bool from_ib = false;
    std::uint8_t depth = 0;
    std::uint32_t base_off = 0; ///< Offset in `dcb_words` (`!from_ib`) or `plan.ib_words` (`from_ib`)
    std::uint32_t dwords = 0;
    std::uint32_t at = 0;       ///< Local dword cursor `[0 .. dwords]`
    std::uint64_t guest_va = 0;
    std::uint32_t active_slice = 0;
    std::size_t span_begin = 0; ///< Range `[span_begin .. span_end)` inside `plan.spans`
    std::size_t span_end = 0;
    std::size_t span_cursor = 0;
    std::size_t elided_cursor = 0;
};

struct AssemblerThreadScratch {
    bool in_use = false;
    std::vector<MemWriteEvent> mem_events{};
    std::vector<const SpanZeroCpSummary*> summary_ptrs{};
    CcbStepper ccb_stepper{};
    SegmentAccumulator seg{};
    CompactRegShadow compact_shadow{};
    std::unique_ptr<SubmissionRegShadow> legacy_reg_shadow{};
    PredicationTracker pred{};
    MirrorTracker mirror{};

    AssemblerThreadScratch() {
        mem_events.reserve(32u);
        summary_ptrs.reserve(32u);
        seg.pending_cs.reserve(32u);
        seg.pending_extents.reserve(16u);
        pred.tests.reserve(8u);
        mirror.summary.sh_deltas.reserve(64u);
        mirror.tickets.reserve(32u);
    }
};

std::mutex g_plan_pool_mutex;
std::vector<std::unique_ptr<AssembledSubmissionPlan>> g_plan_pool;

void ReservePlanBuffers(AssembledSubmissionPlan& p) {
    p.spans.reserve(32u);
    p.ops.reserve(128u);
    p.op_aux_offs.reserve(128u);
    p.aux_words.reserve(256u);
    p.reg_deltas.reserve(256u);
    p.cs_deltas.reserve(32u);
    p.extent_hints.reserve(16u);
    p.walk_slices.reserve(8u);
    p.exported_writes.reserve(16u);
    p.mirror_summary.sh_deltas.reserve(64u);
    p.lib_set_reg_tickets.reserve(32u);
    p.ccb_staging_bytes.reserve(512u);
}

} // namespace

AssemblerMode GetAssemblerMode() noexcept {
    const int ov = g_asm_mode_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return static_cast<AssemblerMode>(ov);
    }
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<AssemblerMode>(cache, []() noexcept {
        return ParseAssemblerEnvMode();
    });
}

AssemblerMode ParseAssemblerEnvModeForTest() noexcept {
    return ParseAssemblerEnvMode();
}

bool AssemblerEnabled() noexcept { return GetAssemblerMode() != AssemblerMode::Off; }
bool AssemblerDryRun() noexcept { return GetAssemblerMode() == AssemblerMode::DryRun; }
bool AssemblerSwitchOn() noexcept { return GetAssemblerMode() == AssemblerMode::On; }

void SetAssemblerModeForTest(AssemblerMode mode) noexcept {
    g_asm_mode_override.store(static_cast<int>(mode), std::memory_order_relaxed);
}

std::atomic<int> g_allow_unmet_wait_override{-1};

bool AllowUnmetWaitEnabled() noexcept {
    const int ov = g_allow_unmet_wait_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<uint64_t> cache{0};
    return bb_env_detail::cached_epoch_value<bool>(cache, []() noexcept {
        return !bb_env_off("BB_ZERO_CP_ALLOW_UNMET_WAIT");
    });
}

void SetAllowUnmetWaitForTest(bool enabled) noexcept {
    g_allow_unmet_wait_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

std::atomic<int> g_tracker_ring_override{-1};
std::atomic<int> g_plan_pool_override{-1};

bool TrackerRingEnabled() noexcept {
    const int ov = g_tracker_ring_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<std::uint64_t> cached_state{0};
    const std::uint32_t ep = bb_env_cache_epoch();
    const std::uint64_t cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<std::uint32_t>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_ZERO_CP_TRACKER_RING");
    cached_state.store((static_cast<std::uint64_t>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetTrackerRingEnabledForTest(bool enabled) noexcept {
    g_tracker_ring_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool PlanPoolEnabled() noexcept {
    const int ov = g_plan_pool_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<std::uint64_t> cached_state{0};
    const std::uint32_t ep = bb_env_cache_epoch();
    const std::uint64_t cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<std::uint32_t>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_ZERO_CP_PLAN_POOL");
    cached_state.store((static_cast<std::uint64_t>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetPlanPoolEnabledForTest(bool enabled) noexcept {
    g_plan_pool_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

std::atomic<int> g_compact_accum_override{-1};

bool CompactAccumEnabled() noexcept {
    const int ov = g_compact_accum_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static std::atomic<std::uint64_t> cached_state{0};
    const std::uint32_t ep = bb_env_cache_epoch();
    const std::uint64_t cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<std::uint32_t>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_ZCP_COMPACT_ACCUM");
    cached_state.store((static_cast<std::uint64_t>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void SetCompactAccumEnabledForTest(int mode) noexcept {
    g_compact_accum_override.store(mode, std::memory_order_relaxed);
}

void CompactRegShadow::Clear() noexcept {
    for (std::uint32_t dw = 0; dw < kDirtyLineWords; ++dw) {
        std::uint64_t lines = dirty_lines[dw];
        if (lines == 0ull) {
            continue;
        }
        dirty_lines[dw] = 0ull;
        while (lines != 0ull) {
            const auto bit = static_cast<std::uint32_t>(std::countr_zero(lines));
            lines &= (lines - 1ull);
            const std::uint32_t line = dw * 64u + bit;
            known[line >> 2] &= ~(0xFFFFull << ((line & 3u) * 16u));
        }
    }
    if (!overflow_regs.empty()) {
        overflow_regs.clear();
    }
}

void CompactRegShadow::ResetSubmission() noexcept {
    Clear();
    had_clear_state = false;
}

void CompactRegShadow::OnClearState() noexcept {
    Clear();
    had_clear_state = true;
}

void CompactRegShadow::WriteOverflowReg(std::uint32_t word, std::uint32_t value) {
    for (RegWordDelta& d : overflow_regs) {
        if (d.word == word) {
            d.value = value;
            return;
        }
    }
    overflow_regs.push_back(RegWordDelta{word, value});
}

bool CompactRegShadow::TryLookup(std::uint32_t reg_idx, std::uint32_t& out_val) const noexcept {
    if (reg_idx >= AssembledSubmissionPlan::kNumGfxRegs) {
        return false;
    }
    const std::uint32_t c_idx = Gcn::CompactRegIndex(reg_idx);
    if (c_idx >= Gcn::kCompactShGfxBase) {
        if ((known[c_idx >> 6] & (1ull << (c_idx & 63u))) != 0ull) {
            out_val = compact_words[c_idx];
            return true;
        }
        return false;
    }
    for (auto it = overflow_regs.rbegin(); it != overflow_regs.rend(); ++it) {
        if (it->word == reg_idx) {
            out_val = it->value;
            return true;
        }
    }
    return false;
}

void SegmentAccumulator::Clear() noexcept {
    for (std::uint32_t dw = 0; dw < kDirtyLineWords; ++dw) {
        std::uint64_t lines = dirty_lines[dw];
        if (lines == 0ull) {
            continue;
        }
        dirty_lines[dw] = 0ull;
        while (lines != 0ull) {
            const auto bit = static_cast<std::uint32_t>(std::countr_zero(lines));
            lines &= (lines - 1ull);
            const std::uint32_t line = dw * 64u + bit;
            known[line >> 2] &= ~(0xFFFFull << ((line & 3u) * 16u));
        }
    }
    if (!overflow_regs.empty()) {
        overflow_regs.clear();
    }
    if (!pending_regs.empty()) {
        pending_regs.clear();
        if (++reg_cur_gen == 0u) {
            reg_hash_gen.fill(0u);
            reg_cur_gen = 1u;
        }
    }
}

void SegmentAccumulator::ResetMode(std::uint32_t vgt_hi, std::uint32_t strmout,
                                   CompactRegShadow* c_shadow,
                                   SubmissionRegShadow* legacy_shadow,
                                   bool enable_compact) noexcept {
    Clear();
    pending_cs.clear();
    pending_extents.clear();
    cur_vgt_dma_base_hi = vgt_hi;
    cur_cp_strmout_cntl = strmout;
    compact_mode = enable_compact;
    compact_shadow = enable_compact ? c_shadow : nullptr;
    reg_shadow = enable_compact ? nullptr : legacy_shadow;
    if (compact_shadow != nullptr) {
        compact_shadow->ResetSubmission();
    }
    if (reg_shadow != nullptr) {
        reg_shadow->ResetSubmission();
    }
    if (!enable_compact && pending_regs.capacity() < 256u) {
        pending_regs.reserve(256u);
    }
}

void SegmentAccumulator::OnClearState() noexcept {
    Clear();
    if (compact_shadow != nullptr) {
        compact_shadow->OnClearState();
    }
    if (reg_shadow != nullptr) {
        reg_shadow->OnClearState();
    }
    cur_vgt_dma_base_hi = 0;
    cur_cp_strmout_cntl = 0;
}

bool SegmentAccumulator::HasPendingRegs() const noexcept {
    if (!compact_mode) {
        return !pending_regs.empty();
    }
    return (dirty_lines[0] | dirty_lines[1]) != 0ull || !overflow_regs.empty();
}

bool SegmentAccumulator::TryLookup(std::uint32_t reg_idx, std::uint32_t& out_val) const noexcept {
    if (!compact_mode) {
        for (auto it = pending_regs.rbegin(); it != pending_regs.rend(); ++it) {
            if (it->word == reg_idx) {
                out_val = it->value;
                return true;
            }
        }
        return false;
    }
    if (reg_idx >= AssembledSubmissionPlan::kNumGfxRegs) {
        return false;
    }
    const std::uint32_t c_idx = Gcn::CompactRegIndex(reg_idx);
    if (c_idx >= Gcn::kCompactShGfxBase) {
        if ((known[c_idx >> 6] & (1ull << (c_idx & 63u))) != 0ull) {
            out_val = compact_words[c_idx];
            return true;
        }
        return false;
    }
    for (auto it = overflow_regs.rbegin(); it != overflow_regs.rend(); ++it) {
        if (it->word == reg_idx) {
            out_val = it->value;
            return true;
        }
    }
    return false;
}

void SegmentAccumulator::WriteOverflowReg(std::uint32_t word, std::uint32_t value) {
    for (RegWordDelta& d : overflow_regs) {
        if (d.word == word) {
            d.value = value;
            return;
        }
    }
    overflow_regs.push_back(RegWordDelta{word, value});
}

void SegmentAccumulator::WriteReg(std::uint32_t word, std::uint32_t value) {
    if (word >= AssembledSubmissionPlan::kNumGfxRegs) {
        return;
    }
    if (word == Reg::VgtDmaBaseHi) {
        cur_vgt_dma_base_hi = value;
    } else if (word == Reg::CpStrmoutCntl) {
        cur_cp_strmout_cntl = value;
    }

    if (compact_mode) {
        const std::uint32_t c_idx = Gcn::CompactRegIndex(word);
        if (c_idx >= Gcn::kCompactShGfxBase) {
            compact_words[c_idx] = value;
            known[c_idx >> 6] |= (1ull << (c_idx & 63u));
            const std::uint32_t line = c_idx >> 4;
            dirty_lines[line >> 6] |= (1ull << (line & 63u));
        } else {
            WriteOverflowReg(word, value);
        }
        return;
    }

    if (reg_shadow != nullptr) {
        reg_shadow->Write(word, value);
    }
    if (pending_regs.size() < 0xFFFFu) {
        const std::size_t base_slot =
            static_cast<std::size_t>((word * 0x9E3779B1u) >> 21) & (kRegIndexCap - 1u);
        for (std::size_t p = 0; p < kRegMaxProbes; ++p) {
            const std::size_t slot = (base_slot + p) & (kRegIndexCap - 1u);
            if (reg_hash_gen[slot] != reg_cur_gen) {
                reg_hash_gen[slot] = reg_cur_gen;
                reg_hash_words[slot] = static_cast<std::uint16_t>(word);
                reg_hash_pos[slot] = static_cast<std::uint16_t>(pending_regs.size());
                pending_regs.push_back({word, value});
                return;
            }
            if (reg_hash_words[slot] == word) {
                pending_regs[reg_hash_pos[slot]].value = value;
                return;
            }
        }
    }
    for (RegWordDelta& d : pending_regs) {
        if (d.word == word) {
            d.value = value;
            return;
        }
    }
    pending_regs.push_back({word, value});
}

void SegmentAccumulator::WriteRegRange(std::uint32_t first_word, const std::uint32_t* vals,
                                       std::uint32_t count) {
    if (count == 0u || vals == nullptr || first_word >= AssembledSubmissionPlan::kNumGfxRegs) {
        return;
    }
    const std::uint32_t clamped =
        std::min<std::uint32_t>(count, AssembledSubmissionPlan::kNumGfxRegs - first_word);
    if (!compact_mode) {
        for (std::uint32_t i = 0; i < clamped; ++i) {
            WriteReg(first_word + i, vals[i]);
        }
        return;
    }

    if (first_word <= Reg::VgtDmaBaseHi && Reg::VgtDmaBaseHi < first_word + clamped) {
        cur_vgt_dma_base_hi = vals[Reg::VgtDmaBaseHi - first_word];
    }
    if (first_word <= Reg::CpStrmoutCntl && Reg::CpStrmoutCntl < first_word + clamped) {
        cur_cp_strmout_cntl = vals[Reg::CpStrmoutCntl - first_word];
    }

    std::uint32_t cur = first_word;
    std::uint32_t off = 0;
    std::uint32_t rem = clamped;
    while (rem != 0u) {
        const std::uint32_t sub_off = cur & Gcn::kSubPageMask;
        const std::uint32_t chunk = std::min<std::uint32_t>(rem, Gcn::kSubPageWords - sub_off);
        const std::uint32_t c_base = Gcn::kSubPageBase[cur >> Gcn::kSubPageShift];
        if (c_base >= Gcn::kCompactShGfxBase) {
            const std::uint32_t c_first = c_base + sub_off;
            std::memcpy(compact_words.data() + c_first, vals + off,
                        std::size_t(chunk) * sizeof(std::uint32_t));
            const std::uint64_t sub_mask =
                (chunk == 64u) ? ~0ull : (((1ull << chunk) - 1ull) << sub_off);
            known[c_base >> Gcn::kSubPageShift] |= sub_mask;
            const std::uint32_t first_line = c_first >> 4;
            const std::uint32_t last_line = (c_first + chunk - 1u) >> 4;
            for (std::uint32_t ln = first_line; ln <= last_line; ++ln) {
                dirty_lines[ln >> 6] |= (1ull << (ln & 63u));
            }
        } else {
            for (std::uint32_t j = 0; j < chunk; ++j) {
                WriteOverflowReg(cur + j, vals[off + j]);
            }
        }
        cur += chunk;
        off += chunk;
        rem -= chunk;
    }
}

void SegmentAccumulator::WriteCs(std::uint16_t cs_word, std::uint32_t value) {
    if (cs_word >= AssembledSubmissionPlan::kComputeWords) {
        return;
    }
    for (CsWordDelta& d : pending_cs) {
        if (d.cs_word == cs_word) {
            d.value = value;
            return;
        }
    }
    pending_cs.push_back({cs_word, 0, value});
}

void SegmentAccumulator::WriteExtent(std::uint8_t slot, bool is_db, std::uint32_t raw_extent) {
    const std::uint8_t db_flag = is_db ? 1u : 0u;
    for (CbExtentHint& h : pending_extents) {
        if (h.is_db == db_flag && h.slot == slot) {
            h.raw_extent = raw_extent;
            return;
        }
    }
    pending_extents.push_back({slot, db_flag, 0, raw_extent});
}

void SegmentAccumulator::FlushRegsAndExtents(AssembledSubmissionPlan& plan, std::uint32_t dcb_off,
                                             std::uint16_t slice_info) {
    if (compact_mode) {
        if ((dirty_lines[0] | dirty_lines[1]) != 0ull || !overflow_regs.empty()) {
            const auto begin_idx = static_cast<std::uint32_t>(plan.reg_deltas.size());
            for (std::uint32_t dw = 0; dw < kDirtyLineWords; ++dw) {
                std::uint64_t lines = dirty_lines[dw];
                if (lines == 0ull) {
                    continue;
                }
                dirty_lines[dw] = 0ull;
                while (lines != 0ull) {
                    const auto bit = static_cast<std::uint32_t>(std::countr_zero(lines));
                    lines &= (lines - 1ull);
                    const std::uint32_t line = dw * 64u + bit;
                    const std::uint32_t sp = line >> 2;
                    const std::uint32_t q_shift = (line & 3u) * 16u;
                    const std::uint64_t q_mask = 0xFFFFull << q_shift;
                    std::uint64_t w_bits = (known[sp] >> q_shift) & 0xFFFFull;
                    known[sp] &= ~q_mask;
                    if (w_bits == 0ull) {
                        continue;
                    }
                    if (compact_shadow != nullptr) {
                        compact_shadow->known[sp] |= (w_bits << q_shift);
                        compact_shadow->dirty_lines[dw] |= (1ull << bit);
                    }
                    const std::uint32_t line_c_base = line * kCompactLineWords;
                    const std::uint32_t line_pm4_base =
                        static_cast<std::uint32_t>(Gcn::kCompactPageToPm4Base[sp]) + q_shift;
                    while (w_bits != 0ull) {
                        const auto w_off = static_cast<std::uint32_t>(std::countr_zero(w_bits));
                        w_bits &= (w_bits - 1ull);
                        const std::uint32_t c_idx = line_c_base + w_off;
                        const std::uint32_t val = compact_words[c_idx];
                        if (compact_shadow != nullptr) {
                            compact_shadow->compact_words[c_idx] = val;
                        }
                        plan.reg_deltas.push_back(RegWordDelta{line_pm4_base + w_off, val});
                    }
                }
            }
            if (!overflow_regs.empty()) {
                plan.reg_deltas.insert(plan.reg_deltas.end(), overflow_regs.begin(),
                                       overflow_regs.end());
                if (compact_shadow != nullptr) {
                    for (const RegWordDelta& d : overflow_regs) {
                        compact_shadow->WriteOverflowReg(d.word, d.value);
                    }
                }
                overflow_regs.clear();
            }
            const auto count = static_cast<std::uint32_t>(plan.reg_deltas.size()) - begin_idx;
            if (count != 0u) {
                plan.ops.push_back(PlanOp{
                    .kind = PlanOpKind::ApplyRegSegment,
                    .slice_info = slice_info,
                    .dcb_off = dcb_off,
                    .aux0 = begin_idx,
                    .aux1 = count,
                });
                plan.op_aux_offs.push_back(~0u);
            }
        }
    } else if (!pending_regs.empty()) {
        const auto begin_idx = static_cast<std::uint32_t>(plan.reg_deltas.size());
        const auto count = static_cast<std::uint32_t>(pending_regs.size());
        plan.reg_deltas.insert(plan.reg_deltas.end(), pending_regs.begin(), pending_regs.end());
        Clear();
        plan.ops.push_back(PlanOp{
            .kind = PlanOpKind::ApplyRegSegment,
            .slice_info = slice_info,
            .dcb_off = dcb_off,
            .aux0 = begin_idx,
            .aux1 = count,
        });
        plan.op_aux_offs.push_back(~0u);
    }

    if (!pending_extents.empty()) {
        const auto begin_idx = static_cast<std::uint32_t>(plan.extent_hints.size());
        const auto count = static_cast<std::uint32_t>(pending_extents.size());
        plan.extent_hints.insert(plan.extent_hints.end(), pending_extents.begin(),
                                 pending_extents.end());
        pending_extents.clear();
        plan.ops.push_back(PlanOp{
            .kind = PlanOpKind::ApplyExtentSegment,
            .slice_info = slice_info,
            .dcb_off = dcb_off,
            .aux0 = begin_idx,
            .aux1 = count,
        });
        plan.op_aux_offs.push_back(~0u);
    }
}

void SegmentAccumulator::FlushCs(AssembledSubmissionPlan& plan, std::uint32_t dcb_off,
                                 std::uint16_t slice_info) {
    if (!pending_cs.empty()) {
        const auto begin_idx = static_cast<std::uint32_t>(plan.cs_deltas.size());
        const auto count = static_cast<std::uint32_t>(pending_cs.size());
        plan.cs_deltas.insert(plan.cs_deltas.end(), pending_cs.begin(), pending_cs.end());
        pending_cs.clear();
        plan.ops.push_back(PlanOp{
            .kind = PlanOpKind::ApplyCsSegment,
            .slice_info = slice_info,
            .dcb_off = dcb_off,
            .aux0 = begin_idx,
            .aux1 = count,
        });
        plan.op_aux_offs.push_back(~0u);
    }
}

void SegmentAccumulator::FlushAll(AssembledSubmissionPlan& plan, std::uint32_t dcb_off,
                                  std::uint16_t slice_info) {
    FlushRegsAndExtents(plan, dcb_off, slice_info);
    FlushCs(plan, dcb_off, slice_info);
}

bool LookupCurrentRegValue(std::uint32_t reg_idx, const SegmentAccumulator& seg,
                           const AssembledSubmissionPlan& plan,
                           const AssembleOptions& opts,
                           std::uint32_t& out_val) noexcept {
    if (seg.compact_mode) {
        if (seg.TryLookup(reg_idx, out_val)) {
            return true;
        }
        if (seg.compact_shadow != nullptr) {
            if (seg.compact_shadow->TryLookup(reg_idx, out_val)) {
                return true;
            }
            if (seg.compact_shadow->had_clear_state) {
                return false;
            }
            if (opts.initial_regs != nullptr && reg_idx < opts.initial_regs_count) {
                out_val = opts.initial_regs[reg_idx];
                return true;
            }
            return false;
        }
        for (auto it = plan.ops.rbegin(); it != plan.ops.rend(); ++it) {
            if (it->kind == PlanOpKind::ClearState) {
                return false;
            }
            if (it->kind == PlanOpKind::ApplyRegSegment) {
                const std::size_t begin = it->aux0;
                const std::size_t end = begin + it->aux1;
                for (std::size_t k = end; k > begin; --k) {
                    const RegWordDelta& d = plan.reg_deltas[k - 1u];
                    if (d.word == reg_idx) {
                        out_val = d.value;
                        return true;
                    }
                }
            }
        }
        if (opts.initial_regs != nullptr && reg_idx < opts.initial_regs_count) {
            out_val = opts.initial_regs[reg_idx];
            return true;
        }
        return false;
    }

    if (seg.reg_shadow != nullptr) {
        if (reg_idx < AssembledSubmissionPlan::kNumGfxRegs &&
            seg.reg_shadow->gen[reg_idx] == seg.reg_shadow->cur_gen) {
            out_val = seg.reg_shadow->values[reg_idx];
            return true;
        }
        if (seg.reg_shadow->had_clear_state) {
            return false;
        }
        if (opts.initial_regs != nullptr && reg_idx < opts.initial_regs_count) {
            out_val = opts.initial_regs[reg_idx];
            return true;
        }
        return false;
    }
    for (auto it = seg.pending_regs.rbegin(); it != seg.pending_regs.rend(); ++it) {
        if (it->word == reg_idx) {
            out_val = it->value;
            return true;
        }
    }
    for (auto it = plan.ops.rbegin(); it != plan.ops.rend(); ++it) {
        if (it->kind == PlanOpKind::ClearState) {
            return false;
        }
        if (it->kind == PlanOpKind::ApplyRegSegment) {
            const std::size_t begin = it->aux0;
            const std::size_t end = begin + it->aux1;
            for (std::size_t k = end; k > begin; --k) {
                const RegWordDelta& d = plan.reg_deltas[k - 1u];
                if (d.word == reg_idx) {
                    out_val = d.value;
                    return true;
                }
            }
        }
    }
    if (opts.initial_regs != nullptr && reg_idx < opts.initial_regs_count) {
        out_val = opts.initial_regs[reg_idx];
        return true;
    }
    return false;
}

std::unique_ptr<AssembledSubmissionPlan> AcquireSubmissionPlan() noexcept {
    if (!PlanPoolEnabled()) {
        return std::make_unique<AssembledSubmissionPlan>();
    }
    {
        std::scoped_lock lk{g_plan_pool_mutex};
        if (!g_plan_pool.empty()) {
            auto plan = std::move(g_plan_pool.back());
            g_plan_pool.pop_back();
            plan->ResetKeepCapacity();
            return plan;
        }
    }
    auto plan = std::make_unique<AssembledSubmissionPlan>();
    ReservePlanBuffers(*plan);
    return plan;
}

void ReleaseSubmissionPlan(std::unique_ptr<AssembledSubmissionPlan>&& plan) noexcept {
    if (!plan) {
        return;
    }
    if (!PlanPoolEnabled()) {
        plan.reset();
        return;
    }
    plan->ResetKeepCapacity();
    std::scoped_lock lk{g_plan_pool_mutex};
    if (g_plan_pool.size() < kSubmissionPlanPoolCapacity) {
        g_plan_pool.push_back(std::move(plan));
    }
}

void ClearSubmissionPlanPoolForTest() noexcept {
    std::scoped_lock lk{g_plan_pool_mutex};
    g_plan_pool.clear();
}

std::size_t SubmissionPlanPoolSizeForTest() noexcept {
    std::scoped_lock lk{g_plan_pool_mutex};
    return g_plan_pool.size();
}

const char* UncoveredReasonName(UncoveredReason r) noexcept {
    switch (r) {
    case UncoveredReason::None: return "None";
    case UncoveredReason::UncoveredDraw: return "UncoveredDraw";
    case UncoveredReason::IndirectDraw: return "IndirectDraw";
    case UncoveredReason::IndirectBuffer: return "IndirectBuffer";
    case UncoveredReason::CondExec: return "CondExec";
    case UncoveredReason::PredicationActive: return "PredicationActive";
    case UncoveredReason::UncoveredNonDraw: return "UncoveredNonDraw";
    case UncoveredReason::UnmetWaitLabel: return "UnmetWaitLabel";
    case UncoveredReason::CcbUnsupported: return "CcbUnsupported";
    case UncoveredReason::CcbCounterDeadlock: return "CcbCounterDeadlock";
    case UncoveredReason::RolloverHazard: return "RolloverHazard";
    case UncoveredReason::InvalidPm4: return "InvalidPm4";
    case UncoveredReason::QueueFull: return "QueueFull";
    case UncoveredReason::RepairedBuffer: return "RepairedBuffer";
    }
    return "?";
}

void AssembleSubmissionPlan(std::uint64_t guest_dcb_addr,
                            std::span<const std::uint32_t> dcb_words,
                            std::span<const std::uint32_t> ccb_words,
                            std::span<const ZeroCpSpanSlice> span_slices,
                            std::span<const DcbNonDrawRecord> hook_records,
                            const ZeroCpCeState& initial_ce,
                            const AssembleOptions& opts,
                            AssembledSubmissionPlan& out_plan) noexcept {
    const bool use_plan_pool = PlanPoolEnabled();
    const bool want_timing = opts.measure_timing || !use_plan_pool;
    const auto t0 = want_timing ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};

    if (use_plan_pool) {
        out_plan.ResetKeepCapacity();
    } else {
        out_plan.ClearForReuse();
    }
    out_plan.guest_dcb_addr = guest_dcb_addr;
    out_plan.dcb_dwords = static_cast<std::uint32_t>(dcb_words.size());
    out_plan.ccb_dwords = static_cast<std::uint32_t>(ccb_words.size());
    out_plan.spans.assign(span_slices.begin(), span_slices.end());
    if (!std::is_sorted(out_plan.spans.begin(), out_plan.spans.end(),
                        [](const ZeroCpSpanSlice& a, const ZeroCpSpanSlice& b) {
                            return a.dcb_off < b.dcb_off;
                        })) {
        std::sort(out_plan.spans.begin(), out_plan.spans.end(),
                  [](const ZeroCpSpanSlice& a, const ZeroCpSpanSlice& b) {
                      return a.dcb_off < b.dcb_off;
                  });
    }

    const auto finish = [&](UncoveredReason reason, std::uint32_t off = 0,
                            std::uint32_t op = 0) noexcept {
        out_plan.uncovered = reason;
        out_plan.uncovered_dcb_off = off;
        out_plan.uncovered_opcode = op;
        out_plan.assemble_ns =
            want_timing ? static_cast<std::uint64_t>(
                              std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count())
                        : 0ull;
    };

    // Validate non-overlapping sorted top-level spans within [0, dcb_dwords].
    for (std::size_t si = 0; si < out_plan.spans.size(); ++si) {
        const ZeroCpSpanSlice& sp = out_plan.spans[si];
        if (sp.dwords == 0u || sp.dcb_off + sp.dwords > out_plan.dcb_dwords) {
            finish(UncoveredReason::InvalidPm4, sp.dcb_off);
            return;
        }
        if (si > 0u && sp.dcb_off < out_plan.spans[si - 1u].dcb_off +
                                        out_plan.spans[si - 1u].dwords) {
            finish(UncoveredReason::InvalidPm4, sp.dcb_off);
            return;
        }
    }
    const std::size_t top_span_count = out_plan.spans.size();

    if (opts.require_ccb_records && !ccb_words.empty()) {
        const VerifySummary ccb_ver = VerifyCcbRecordsAgainstPm4(ccb_words, opts.ccb_records);
        if (!ccb_ver.exact) {
            finish(UncoveredReason::CcbUnsupported, 0, u32(Op::WriteConstRam));
            return;
        }
    }

    const std::uint8_t va_bits = EffectiveVaBits(opts);
    static thread_local std::unique_ptr<AssemblerThreadScratch> tls_scratch;
    if (!tls_scratch) {
        tls_scratch = std::make_unique<AssemblerThreadScratch>();
    }
    std::unique_ptr<AssemblerThreadScratch> fallback_scratch;
    AssemblerThreadScratch* scratch_ptr = tls_scratch.get();
    if (!use_plan_pool || scratch_ptr->in_use) {
        fallback_scratch = std::make_unique<AssemblerThreadScratch>();
        scratch_ptr = fallback_scratch.get();
    }
    struct ScratchLease {
        AssemblerThreadScratch* s;
        explicit ScratchLease(AssemblerThreadScratch* p) noexcept : s(p) { s->in_use = true; }
        ~ScratchLease() { s->in_use = false; }
    } scratch_lease{scratch_ptr};

    auto& mem_events = scratch_ptr->mem_events;
    mem_events.clear();

    // Open initial WalkSlice 0 for the top-level primary DCB.
    out_plan.walk_slices.push_back(WalkSlice{
        .word_off = 0u,
        .dwords = 0u,
        .guest_va = guest_dcb_addr,
        .ib_frame_off = 0u,
        .ib_frame_dwords = out_plan.dcb_dwords,
        .ib_frame_guest_va = guest_dcb_addr,
        .from_ib = 0u,
        .depth = 0u,
    });

    if (opts.predecoded_ccb != nullptr && !opts.predecoded_ccb->valid) {
        finish(UncoveredReason::CcbUnsupported, 0);
        return;
    }

    auto& summary_ptrs = scratch_ptr->summary_ptrs;
    summary_ptrs.clear();
    summary_ptrs.reserve(opts.span_summaries.size());
    for (const SpanZeroCpSummary& s : opts.span_summaries) {
        summary_ptrs.push_back(&s);
    }

    const auto push_plan_op = [&](const PlanOp& pop, const std::uint32_t* pkt_words = nullptr,
                                  std::uint32_t pkt_word_count = 0u) {
        out_plan.ops.push_back(pop);
        if (pkt_words != nullptr && pkt_word_count != 0u) {
            const auto aux_off = static_cast<std::uint32_t>(out_plan.aux_words.size());
            out_plan.aux_words.insert(out_plan.aux_words.end(), pkt_words,
                                      pkt_words + pkt_word_count);
            out_plan.op_aux_offs.push_back(aux_off);
        } else {
            out_plan.op_aux_offs.push_back(~0u);
        }
    };

    CcbStepper& ccb_stepper = scratch_ptr->ccb_stepper;
    ccb_stepper.Init(ccb_words, initial_ce, va_bits, opts.min_mapped_guest_va, opts.predecoded_ccb,
                     opts.mem_cb, opts.in_flight_tracker, opts.strict_compute_cond_sync,
                     use_plan_pool);
    if (!ccb_stepper.Done()) {
        const auto st = ccb_stepper.RunUntilBlocked(out_plan, mem_events, PackPlanSliceInfo(false, 0u));
        if (st == CcbStepper::StepResult::BadPacket) {
            finish(UncoveredReason::CcbUnsupported, 0);
            return;
        }
    }

    const bool use_compact_accum = CompactAccumEnabled();
    SegmentAccumulator& seg = scratch_ptr->seg;
    if (use_compact_accum) {
        seg.ResetMode(opts.initial_vgt_dma_base_hi, opts.initial_cp_strmout_cntl,
                      &scratch_ptr->compact_shadow, nullptr, true);
    } else {
        SubmissionRegShadow* legacy_shadow = nullptr;
        if (use_plan_pool) {
            if (!scratch_ptr->legacy_reg_shadow) {
                scratch_ptr->legacy_reg_shadow = std::make_unique<SubmissionRegShadow>();
            }
            legacy_shadow = scratch_ptr->legacy_reg_shadow.get();
        }
        seg.ResetMode(opts.initial_vgt_dma_base_hi, opts.initial_cp_strmout_cntl,
                      nullptr, legacy_shadow, false);
    }

    PredicationTracker& pred = scratch_ptr->pred;
    pred.Reset(opts.initial_predication_active);

    MirrorTracker& mirror = scratch_ptr->mirror;
    mirror.Init(opts);

    std::size_t rec_cursor = 0;
    std::uint64_t cur_indirect_args_addr = 0;
    std::uint32_t cur_dispatch_initiator = 1u;
    if (opts.initial_regs != nullptr &&
        (Bank::Sh + AssembledSubmissionPlan::kComputeShOffset) < opts.initial_regs_count) {
        cur_dispatch_initiator =
            opts.initial_regs[Bank::Sh + AssembledSubmissionPlan::kComputeShOffset];
    }

    const auto find_hook_rec = [&](std::uint32_t dcb_off) -> const DcbNonDrawRecord* {
        while (rec_cursor < hook_records.size() && hook_records[rec_cursor].dcb_off < dcb_off) {
            ++rec_cursor;
        }
        if (rec_cursor < hook_records.size() && hook_records[rec_cursor].dcb_off == dcb_off) {
            return &hook_records[rec_cursor];
        }
        return nullptr;
    };

    const auto close_slice_at = [&](const DcbWalkFrame& f, std::uint32_t local_end) noexcept {
        WalkSlice& ws = out_plan.walk_slices[f.active_slice];
        const std::uint32_t end_word = f.base_off + local_end;
        ws.dwords = (end_word >= ws.word_off) ? (end_word - ws.word_off) : 0u;
    };

    const auto open_slice_for = [&](DcbWalkFrame& f, std::uint32_t local_start) -> bool {
        if (out_plan.walk_slices.size() >= kMaxWalkSlices) {
            return false;
        }
        f.active_slice = static_cast<std::uint32_t>(out_plan.walk_slices.size());
        out_plan.walk_slices.push_back(WalkSlice{
            .word_off = f.base_off + local_start,
            .dwords = 0u,
            .guest_va = f.guest_va + std::uint64_t(local_start) * 4u,
            .ib_frame_off = f.base_off,
            .ib_frame_dwords = f.dwords,
            .ib_frame_guest_va = f.guest_va,
            .from_ib = static_cast<std::uint8_t>(f.from_ib ? 1u : 0u),
            .depth = f.depth,
        });
        return true;
    };

    bool saw_compute_dispatch = false;
    bool has_unmet_wait = false;

    const auto build_ib_frame = [&](std::uint64_t ib_addr, std::uint32_t ib_dwords,
                                    std::uint8_t new_depth, DcbWalkFrame& out_frame) -> bool {
        if (ib_dwords == 0u || (ib_addr & 0x3u) != 0u ||
            out_plan.ib_words.size() + ib_dwords > kMaxIbSnapshotDwords) {
            return false;
        }
        const std::size_t ib_bytes = std::size_t(ib_dwords) * sizeof(std::uint32_t);
        if (!IsMappedGuestRange(ib_addr, ib_bytes, va_bits, opts.min_mapped_guest_va)) {
            return false;
        }
        if (opts.mem_cb.is_gpu_modified != nullptr &&
            opts.mem_cb.is_gpu_modified(opts.mem_cb.gpu_modified_ctx, ib_addr, ib_bytes)) {
            return false;
        }
        for (const MemWriteEvent& ev : mem_events) {
            if (ev.bytes != 0u && ib_addr < ev.addr + ev.bytes && ev.addr < ib_addr + ib_bytes) {
                return false;
            }
        }
        if (opts.predecoded_ccb != nullptr && opts.predecoded_ccb->valid) {
            for (const PredecodedCcbDump& d : opts.predecoded_ccb->dumps) {
                if (d.bytes != 0u && ib_addr < d.dst_addr + d.bytes &&
                    d.dst_addr < ib_addr + ib_bytes) {
                    return false;
                }
            }
        }
        if (opts.in_flight_tracker != nullptr &&
            opts.in_flight_tracker->HasOverlappingWrite(ib_addr, ib_bytes)) {
            return false;
        }
        if (opts.strict_compute_cond_sync &&
            (saw_compute_dispatch ||
             (opts.in_flight_tracker != nullptr &&
              opts.in_flight_tracker->HasUnretiredComputeDispatch())) &&
            !IsNestedIbProvenReadOnly(ib_addr, ib_bytes, opts.mem_cb)) {
            // An unretired compute shader may write generated PM4 commands to arbitrary writable
            // UAV memory before `IndirectBuffer` fetches them (§5.4 / #28).
            return false;
        }
        const auto ib_base = static_cast<std::uint32_t>(out_plan.ib_words.size());
        out_plan.ib_words.resize(out_plan.ib_words.size() + ib_dwords);
        if (!SafeReadGuestBytes(ib_addr, ib_bytes,
                                out_plan.ib_words.data() + ib_base, va_bits,
                                opts.min_mapped_guest_va, opts.mem_cb)) {
            out_plan.ib_words.resize(ib_base);
            return false;
        }

        std::size_t sp_begin = out_plan.spans.size();
        std::size_t sp_end = sp_begin;
        for (const ZeroCpIbSpanSet& set : opts.ib_span_sets) {
            if (set.ib_guest_addr == ib_addr && !set.spans.empty()) {
                const auto sum_base = static_cast<std::uint32_t>(summary_ptrs.size());
                for (const SpanZeroCpSummary& ib_sum : set.summaries) {
                    summary_ptrs.push_back(&ib_sum);
                }
                sp_begin = out_plan.spans.size();
                for (const ZeroCpSpanSlice& s : set.spans) {
                    if (s.dwords == 0u || s.dcb_off + s.dwords > ib_dwords) {
                        return false;
                    }
                    const std::uint32_t local_sum_p1 = SpanSliceFlags::SummaryPlusOne(s.flags);
                    const std::uint32_t remapped_p1 =
                        (local_sum_p1 != 0u && (local_sum_p1 - 1u) < set.summaries.size())
                            ? (sum_base + local_sum_p1)
                            : 0u;
                    out_plan.spans.push_back(ZeroCpSpanSlice{
                        .dcb_off = ib_base + s.dcb_off,
                        .dwords = s.dwords,
                        .draws = s.draws,
                        .flags = SpanSliceFlags::Pack(SpanSliceFlags::HasTargetHintReg(s.flags),
                                                      remapped_p1),
                    });
                }
                sp_end = out_plan.spans.size();
                std::sort(out_plan.spans.begin() + static_cast<std::ptrdiff_t>(sp_begin),
                          out_plan.spans.begin() + static_cast<std::ptrdiff_t>(sp_end),
                          [](const ZeroCpSpanSlice& a, const ZeroCpSpanSlice& b) {
                              return a.dcb_off < b.dcb_off;
                          });
                for (std::size_t k = sp_begin + 1u; k < sp_end; ++k) {
                    if (out_plan.spans[k].dcb_off <
                        out_plan.spans[k - 1u].dcb_off + out_plan.spans[k - 1u].dwords) {
                        return false;
                    }
                }
                break;
            }
        }

        out_frame = DcbWalkFrame{
            .from_ib = true,
            .depth = new_depth,
            .base_off = ib_base,
            .dwords = ib_dwords,
            .at = 0u,
            .guest_va = ib_addr,
            .active_slice = 0u,
            .span_begin = sp_begin,
            .span_end = sp_end,
            .span_cursor = sp_begin,
        };
        return open_slice_for(out_frame, 0u);
    };

    std::array<DcbWalkFrame, kMaxDcbStackLevels> stack{};
    int top = 0;
    stack[0] = DcbWalkFrame{
        .from_ib = false,
        .depth = 0u,
        .base_off = 0u,
        .dwords = out_plan.dcb_dwords,
        .at = 0u,
        .guest_va = guest_dcb_addr,
        .active_slice = 0u,
        .span_begin = 0u,
        .span_end = top_span_count,
        .span_cursor = 0u,
    };

    std::uint32_t packet_steps = 0;
    std::uint16_t last_slice_info = PackPlanSliceInfo(false, 0u);
    std::uint32_t last_word_end = out_plan.dcb_dwords;

    while (top >= 0) {
        DcbWalkFrame& f = stack[static_cast<std::size_t>(top)];
        if (f.at >= f.dwords) {
            close_slice_at(f, f.dwords);
            last_slice_info = PackPlanSliceInfo(f.from_ib, f.active_slice);
            last_word_end = f.base_off + f.dwords;
            --top;
            if (top >= 0) {
                DcbWalkFrame& caller = stack[static_cast<std::size_t>(top)];
                if (!open_slice_for(caller, caller.at)) {
                    finish(UncoveredReason::IndirectBuffer, caller.at, u32(Op::IndirectBuffer));
                    return;
                }
            }
            continue;
        }

        if (++packet_steps > kMaxDcbPacketSteps) {
            finish(UncoveredReason::IndirectBuffer, f.at, u32(Op::IndirectBuffer));
            return;
        }

        // IMPORTANT: Resolve `frame_words` fresh each iteration because `out_plan.ib_words` can
        // grow and reallocate when entering a nested/chained `Op::IndirectBuffer`!
        const std::uint32_t* const frame_words =
            (f.from_ib ? out_plan.ib_words.data() : dcb_words.data()) + f.base_off;
        const std::uint32_t i = f.at;
        const std::uint32_t word_off = f.base_off + i;
        const std::uint32_t dwords = f.dwords;
        const std::uint16_t cur_slice_info = PackPlanSliceInfo(f.from_ib, f.active_slice);
        const bool check_top_hooks = opts.require_hook_records && !f.from_ib;

        while (f.span_cursor < f.span_end && out_plan.spans[f.span_cursor].dcb_off < word_off) {
            ++f.span_cursor;
        }
        if (f.span_cursor < f.span_end && out_plan.spans[f.span_cursor].dcb_off == word_off) {
            const std::size_t span_idx = f.span_cursor;
            const ZeroCpSpanSlice sp = out_plan.spans[span_idx];
            const std::uint32_t local_sp_end = i + sp.dwords;

            // Flush pre-span graphics registers & CB/DB extent hints so `TryExecuteSpan` sees the
            // exact pre-span `cp.regs` snapshot at `sp.dcb_off`.
            seg.FlushRegsAndExtents(out_plan, word_off, cur_slice_info);

            const std::uint32_t sum_p1 = SpanSliceFlags::SummaryPlusOne(sp.flags);
            const SpanZeroCpSummary* const span_sum =
                (sum_p1 != 0u && (sum_p1 - 1u) < summary_ptrs.size())
                    ? summary_ptrs[sum_p1 - 1u]
                    : nullptr;
            if (span_sum != nullptr && span_sum->valid && opts.peek_lib_set_reg == nullptr) {
                if (!opts.allow_span_occlusion && !span_sum->occlusion_event_addrs.empty()) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(Op::EventWrite));
                    return;
                }
                mirror.ApplySpanSummary(*span_sum);
                bool wrote_cp_strmout_cntl = false;
                bool wrote_vgt_dma_index_type = false;
                bool wrote_vgt_num_instances = false;
                for (const SpanZeroCpRegDelta& rd : span_sum->reg_deltas) {
                    if (rd.word >= Bank::Sh + AssembledSubmissionPlan::kComputeShOffset &&
                        rd.word < Bank::Sh + AssembledSubmissionPlan::kComputeShOffset +
                                      AssembledSubmissionPlan::kComputeWords) {
                        const std::uint32_t cs_off =
                            rd.word - (Bank::Sh + AssembledSubmissionPlan::kComputeShOffset);
                        if (cs_off == 0u) {
                            cur_dispatch_initiator = rd.value;
                        }
                        seg.WriteCs(static_cast<std::uint16_t>(cs_off), rd.value);
                    } else if (rd.word == Reg::VgtDmaBaseHi && span_sum->has_index_base &&
                               !span_sum->explicit_vgt_dma_base_hi) {
                        continue;
                    } else if (rd.word == Reg::VgtDmaBase && span_sum->has_index_base) {
                        continue;
                    } else {
                        if (rd.word == Reg::CpStrmoutCntl) {
                            wrote_cp_strmout_cntl = true;
                        } else if (rd.word == Reg::VgtDmaIndexType) {
                            wrote_vgt_dma_index_type = true;
                        } else if (rd.word == Reg::VgtNumInstances) {
                            wrote_vgt_num_instances = true;
                        }
                        seg.WriteReg(rd.word, rd.value);
                    }
                }
                if (span_sum->has_index_base) {
                    seg.WriteReg(Reg::VgtDmaBase,
                                 static_cast<std::uint32_t>(span_sum->final_index_base));
                    if (!span_sum->explicit_vgt_dma_base_hi) {
                        seg.WriteReg(
                            Reg::VgtDmaBaseHi,
                            (seg.cur_vgt_dma_base_hi & ~0xFFu) |
                                (static_cast<std::uint32_t>(span_sum->final_index_base >> 32) &
                                 0xFFu));
                    }
                }
                if (span_sum->has_index_type && !wrote_vgt_dma_index_type) {
                    seg.WriteReg(Reg::VgtDmaIndexType, span_sum->final_index_type);
                }
                if (span_sum->has_num_instances && !wrote_vgt_num_instances) {
                    seg.WriteReg(Reg::VgtNumInstances, span_sum->final_num_instances);
                }
                if (span_sum->has_strmout_flush && !wrote_cp_strmout_cntl) {
                    seg.WriteReg(Reg::CpStrmoutCntl, seg.cur_cp_strmout_cntl | 1u);
                }
                if (span_sum->has_indirect_args) {
                    cur_indirect_args_addr = span_sum->final_indirect_args;
                    out_plan.has_final_indirect_args = true;
                    out_plan.final_indirect_args_addr = span_sum->final_indirect_args;
                }
                for (const SpanZeroCpExtentHint& ext : span_sum->extent_hints) {
                    seg.WriteExtent(ext.slot, ext.is_db != 0u, ext.raw_extent);
                }
                if (!span_sum->occlusion_event_addrs.empty()) {
                    const std::uint32_t pairs =
                        opts.num_counter_pairs != 0u ? opts.num_counter_pairs : 8u;
                    for (const std::uint64_t occ_va : span_sum->occlusion_event_addrs) {
                        mem_events.push_back(MemWriteEvent{
                            .src = MemWriteEvent::Src::UnknownGpu,
                            .off = 0u,
                            .bytes = pairs * 16u,
                            .addr = occ_va,
                            .imm = 0u,
                        });
                    }
                }
                out_plan.total_draws += sp.draws;
                out_plan.span_draws += sp.draws;
                ++out_plan.summarized_spans;
                out_plan.summarized_dwords += sp.dwords;
                const bool snap_top_span = !f.from_ib && opts.snapshot_top_spans;
                const std::uint32_t snap_span_dw =
                    snap_top_span ? std::min<std::uint32_t>(sp.dwords + 24u, dwords - i) : 0u;
                push_plan_op(
                    PlanOp{
                        .kind = PlanOpKind::ExecuteSpan,
                        .slice_info = cur_slice_info,
                        .dcb_off = sp.dcb_off,
                        .a0 = f.guest_va + std::uint64_t(i) * 4u,
                        .aux0 = static_cast<std::uint32_t>(span_idx),
                        .aux1 = sp.draws,
                    },
                    snap_top_span ? (frame_words + i) : nullptr,
                    snap_span_dw);
                seg.FlushRegsAndExtents(out_plan, f.base_off + local_sp_end, cur_slice_info);
                if (span_sum->has_indirect_args) {
                    push_plan_op(PlanOp{
                        .kind = PlanOpKind::SetIndirectArgsBase,
                        .slice_info = cur_slice_info,
                        .dcb_off = f.base_off + local_sp_end,
                        .a0 = span_sum->final_indirect_args,
                    });
                }
                f.at = local_sp_end;
                ++f.span_cursor;
                continue;
            }

            std::uint32_t sp_local = i;
            std::uint32_t draws_in_span = 0;
            std::uint32_t skipped_draws_in_span = 0;
            bool saw_occlusion_in_span = false;
            while (sp_local < local_sp_end) {
                const std::uint32_t shdr = frame_words[sp_local];
                const std::uint32_t stype = shdr >> 30;
                if (stype == 2u) {
                    ++sp_local;
                    continue;
                }
                if (stype != 3u) {
                    finish(UncoveredReason::InvalidPm4, sp_local, shdr);
                    return;
                }
                const Header sh{shdr};
                const std::uint32_t sbw = sh.BodyWords();
                if (sp_local + 1u + sbw > local_sp_end) {
                    finish(UncoveredReason::InvalidPm4, sp_local, shdr);
                    return;
                }
                const Op sop = sh.Opcode();
                const std::uint32_t* sbody = frame_words + sp_local + 1u;
                const std::uint64_t sp_pkt_va = f.guest_va + std::uint64_t(sp_local) * 4u;
                if (sop == Op::Nop) {
                    mirror.OnNop(sp_pkt_va, 1u + sbw);
                } else if (sop == Op::SetShReg) {
                    mirror.OnSetShReg(sp_pkt_va, sbody, sbw);
                } else if (sop == Op::SetContextReg) {
                    mirror.OnSetContextReg(sbody, sbw);
                } else if (sop != Op::IndirectBuffer) {
                    mirror.OnOtherPacket();
                }
                switch (sop) {
                case Op::SetBase: {
                    if (sbw < 3u || (sbody[0] & 0xFu) != 1u) {
                        finish(UncoveredReason::UncoveredNonDraw, sp_local, u32(sop));
                        return;
                    }
                    const std::uint64_t addr = ReadAddr64(sbody[1], sbody[2], 16u, ~0x3u);
                    cur_indirect_args_addr = addr;
                    out_plan.has_final_indirect_args = true;
                    out_plan.final_indirect_args_addr = addr;
                    push_plan_op(PlanOp{
                        .kind = PlanOpKind::SetIndirectArgsBase,
                        .slice_info = cur_slice_info,
                        .dcb_off = f.base_off + sp_local,
                        .a0 = addr,
                    });
                    break;
                }

                case Op::DrawIndirect:
                case Op::DrawIndirectMulti:
                case Op::DrawIndexIndirect:
                case Op::DrawIndexIndirectMulti:
                case Op::DrawIndexIndirectCountMulti: {
                    ++draws_in_span;
                    ++out_plan.total_draws;
                    if (sh.Predicated() && pred.active) {
                        finish(UncoveredReason::PredicationActive, sp_local, u32(sop));
                        return;
                    }
                    break;
                }

                case Op::DrawIndex2:
                case Op::DrawIndexOffset2:
                case Op::DrawIndexAuto: {
                    if (sh.Predicated() && pred.active) {
                        if (!opts.allow_predication) {
                            finish(UncoveredReason::PredicationActive, sp_local, u32(sop));
                            return;
                        }
                        const PredEval pe =
                            pred.Evaluate(mem_events, dcb_words, out_plan, opts, va_bits, saw_compute_dispatch);
                        if (pe == PredEval::Unknown) {
                            finish(UncoveredReason::PredicationActive, sp_local, u32(sop));
                            return;
                        }
                        if (pe == PredEval::KnownSkip) {
                            ++skipped_draws_in_span;
                        }
                    }
                    ++draws_in_span;
                    ++out_plan.total_draws;
                    if (!ApplyPacketRegsToSegment(sop, sbody, sbw, dwords - sp_local, seg,
                                                  out_plan, f.base_off + sp_local,
                                                  cur_slice_info)) {
                        finish(UncoveredReason::InvalidPm4, sp_local, u32(sop));
                        return;
                    }
                    break;
                }

                case Op::Nop:
                    if (sbw >= 1u && sbody[0] == kReplacedPm4Magic) {
                        ++out_plan.replaced_nop_packets;
                    }
                    break;
                case Op::ContextControl:
                case Op::AcquireMem:
                case Op::PfpSyncMe:
                    break;

                case Op::SetConfigReg:
                case Op::SetContextReg:
                case Op::SetShReg:
                case Op::SetUconfigReg:
                case Op::IndexType:
                case Op::NumInstances:
                case Op::IndexBase:
                case Op::IndexBufferSize:
                    if (!ApplyPacketRegsToSegment(sop, sbody, sbw, dwords - sp_local, seg,
                                                  out_plan, f.base_off + sp_local,
                                                  cur_slice_info)) {
                        finish(UncoveredReason::InvalidPm4, sp_local, u32(sop));
                        return;
                    }
                    break;

                case Op::EventWrite: {
                    DcbNonDrawRecord ev_rec{};
                    if (!DecodePm4NonDrawPacket(sop, sbody, sbw, sp_local, ev_rec)) {
                        finish(UncoveredReason::InvalidPm4, sp_local, u32(sop));
                        return;
                    }
                    if ((sbody[0] & 0x3Fu) == Event::SoVgtStreamoutFlush) {
                        seg.WriteReg(Reg::CpStrmoutCntl, seg.cur_cp_strmout_cntl | 1u);
                    }
                    if (!RecFlags::EventIsNonOcclusion(ev_rec.flags)) {
                        if (!opts.allow_span_occlusion) {
                            finish(UncoveredReason::UncoveredNonDraw, sp_local, u32(sop));
                            return;
                        }
                        saw_occlusion_in_span = true;
                        const std::uint32_t pairs =
                            opts.num_counter_pairs != 0u ? opts.num_counter_pairs : 8u;
                        mem_events.push_back(MemWriteEvent{
                            .src = MemWriteEvent::Src::UnknownGpu,
                            .off = 0u,
                            .bytes = pairs * 16u,
                            .addr = ev_rec.a0,
                            .imm = 0u,
                        });
                    }
                    break;
                }

                case Op::DmaData: {
                    DcbNonDrawRecord dma_rec{};
                    if (!DecodePm4NonDrawPacket(sop, sbody, sbw, sp_local, dma_rec) ||
                        !RecFlags::DmaIsNoOp(dma_rec.flags)) {
                        finish(UncoveredReason::UncoveredNonDraw, sp_local, u32(sop));
                        return;
                    }
                    break;
                }

                case Op::IndirectBuffer:
                    finish(UncoveredReason::IndirectBuffer, sp_local, u32(sop));
                    return;
                case Op::CondExec:
                    finish(UncoveredReason::CondExec, sp_local, u32(sop));
                    return;
                default:
                    finish(UncoveredReason::UncoveredNonDraw, sp_local, u32(sop));
                    return;
                }
                sp_local += 1u + sbw;
            }

            if (skipped_draws_in_span != 0u) {
                if (skipped_draws_in_span != draws_in_span || saw_occlusion_in_span) {
                    // Mixed skip + execute inside one baked multi-draw secondary command buffer.
                    finish(UncoveredReason::PredicationActive, i, u32(Op::DrawIndex2));
                    return;
                }
                out_plan.predicated_skipped += skipped_draws_in_span;
                push_plan_op(PlanOp{
                    .kind = PlanOpKind::PredicatedDrawSkipped,
                    .slice_info = cur_slice_info,
                    .dcb_off = f.base_off + local_sp_end,
                    .aux0 = skipped_draws_in_span,
                    .aux1 = f.from_ib ? 0u : skipped_draws_in_span,
                });
            } else {
                out_plan.span_draws += draws_in_span;
                const bool snap_top_span = !f.from_ib && opts.snapshot_top_spans;
                const std::uint32_t snap_span_dw =
                    snap_top_span ? std::min<std::uint32_t>(sp.dwords + 24u, dwords - i) : 0u;
                push_plan_op(
                    PlanOp{
                        .kind = PlanOpKind::ExecuteSpan,
                        .slice_info = cur_slice_info,
                        .dcb_off = sp.dcb_off,
                        .a0 = f.guest_va + std::uint64_t(i) * 4u,
                        .aux0 = static_cast<std::uint32_t>(span_idx),
                        .aux1 = draws_in_span,
                    },
                    snap_top_span ? (frame_words + i) : nullptr,
                    snap_span_dw);
            }
            seg.FlushRegsAndExtents(out_plan, f.base_off + local_sp_end, cur_slice_info);

            f.at = local_sp_end;
            ++f.span_cursor;
            continue;
        }

        if (!f.from_ib && ZeroCpElideSegmentsEnabled() && !opts.elided_segments.empty()) {
            while (f.elided_cursor < opts.elided_segments.size() &&
                   opts.elided_segments[f.elided_cursor].dcb_off < i) {
                ++f.elided_cursor;
            }
            if (f.elided_cursor < opts.elided_segments.size() &&
                opts.elided_segments[f.elided_cursor].dcb_off == i) {
                const ZeroCpElidedSegment& el = opts.elided_segments[f.elided_cursor];
                if (el.dwords > 0u && i + el.dwords <= dwords) {
                    bool has_inner_non_draw = false;
                    for (const DcbNonDrawRecord& hr : hook_records) {
                        if (hr.dcb_off >= i + el.dwords) {
                            break;
                        }
                        if (hr.dcb_off >= i) {
                            has_inner_non_draw = true;
                            break;
                        }
                    }
                    if (!has_inner_non_draw) {
                        const std::uint64_t el_pkt_va = f.guest_va + std::uint64_t(i) * 4u;
                        if (el.has_clear_state) {
                            mirror.OnClearState();
                            std::uint32_t dummy_cs = 0u;
                            (void)ApplyPacketRegsToSegment(Op::ClearState, &dummy_cs, 1u, 2u, seg,
                                                           out_plan, word_off, cur_slice_info);
                        }
                        bool wrote_cp_strmout_cntl = false;
                        bool wrote_vgt_dma_index_type = false;
                        bool wrote_vgt_num_instances = false;
                        for (const SpanZeroCpRegDelta& rd : el.reg_deltas) {
                            if (rd.word >= Bank::Sh && rd.word < Bank::Sh + 0x400u) {
                                const std::uint32_t sh_body[2] = {rd.word - Bank::Sh, rd.value};
                                mirror.OnSetShReg(el_pkt_va, sh_body, 2u);
                            } else if (rd.word >= Bank::Context && rd.word < Bank::Context + 0x400u) {
                                const std::uint32_t ctx_body[2] = {rd.word - Bank::Context, rd.value};
                                mirror.OnSetContextReg(ctx_body, 2u);
                            }
                            if (rd.word >= Bank::Sh + AssembledSubmissionPlan::kComputeShOffset &&
                                rd.word < Bank::Sh + AssembledSubmissionPlan::kComputeShOffset +
                                              AssembledSubmissionPlan::kComputeWords) {
                                const std::uint32_t cs_off =
                                    rd.word - (Bank::Sh + AssembledSubmissionPlan::kComputeShOffset);
                                if (cs_off == 0u) {
                                    cur_dispatch_initiator = rd.value;
                                }
                                seg.WriteCs(static_cast<std::uint16_t>(cs_off), rd.value);
                            } else if (rd.word == Reg::VgtDmaBaseHi && el.has_index_base &&
                                       !el.explicit_vgt_dma_base_hi) {
                                continue;
                            } else if (rd.word == Reg::VgtDmaBase && el.has_index_base) {
                                continue;
                            } else {
                                if (rd.word == Reg::CpStrmoutCntl) {
                                    wrote_cp_strmout_cntl = true;
                                } else if (rd.word == Reg::VgtDmaIndexType) {
                                    wrote_vgt_dma_index_type = true;
                                } else if (rd.word == Reg::VgtNumInstances) {
                                    wrote_vgt_num_instances = true;
                                }
                                seg.WriteReg(rd.word, rd.value);
                            }
                        }
                        for (const ZeroCpElidedCsDelta& cd : el.cs_deltas) {
                            if (cd.cs_word < AssembledSubmissionPlan::kComputeWords) {
                                if (cd.cs_word == 0u) {
                                    cur_dispatch_initiator = cd.value;
                                }
                                seg.WriteCs(cd.cs_word, cd.value);
                            }
                        }
                        if (el.has_index_base) {
                            seg.WriteReg(Reg::VgtDmaBase,
                                         static_cast<std::uint32_t>(el.final_index_base));
                            if (!el.explicit_vgt_dma_base_hi) {
                                seg.WriteReg(
                                    Reg::VgtDmaBaseHi,
                                    (seg.cur_vgt_dma_base_hi & ~0xFFu) |
                                        (static_cast<std::uint32_t>(el.final_index_base >> 32) &
                                         0xFFu));
                            }
                        }
                        if (el.has_index_type && !wrote_vgt_dma_index_type) {
                            seg.WriteReg(Reg::VgtDmaIndexType, el.final_index_type);
                        }
                        if (el.has_num_instances && !wrote_vgt_num_instances) {
                            seg.WriteReg(Reg::VgtNumInstances, el.final_num_instances);
                        }
                        if (el.has_strmout_flush && !wrote_cp_strmout_cntl) {
                            seg.WriteReg(Reg::CpStrmoutCntl, seg.cur_cp_strmout_cntl | 1u);
                        }
                        for (const SpanZeroCpExtentHint& ext : el.extent_hints) {
                            seg.WriteExtent(ext.slot, ext.is_db != 0u, ext.raw_extent);
                        }
                        if (el.has_indirect_args) {
                            cur_indirect_args_addr = el.final_indirect_args;
                            out_plan.has_final_indirect_args = true;
                            out_plan.final_indirect_args_addr = el.final_indirect_args;
                            seg.FlushRegsAndExtents(out_plan, f.base_off + i + el.dwords, cur_slice_info);
                            push_plan_op(PlanOp{
                                .kind = PlanOpKind::SetIndirectArgsBase,
                                .slice_info = cur_slice_info,
                                .dcb_off = f.base_off + i + el.dwords,
                                .a0 = el.final_indirect_args,
                            });
                        }
                        out_plan.replaced_nop_packets += 1u;
                        f.at = i + el.dwords;
                        ++f.elided_cursor;
                        continue;
                    }
                }
            }
        }

        const std::uint32_t hdr = frame_words[i];
        const std::uint32_t type = hdr >> 30;
        if (type == 2u) {
            ++f.at;
            continue;
        }
        if (type != 3u) {
            finish(UncoveredReason::InvalidPm4, i, hdr);
            return;
        }
        const Header h{hdr};
        const std::uint32_t body_words = h.BodyWords();
        if (i + 1u + body_words > dwords) {
            finish(UncoveredReason::InvalidPm4, i, hdr);
            return;
        }
        const Op op = h.Opcode();
        const std::uint32_t* body = frame_words + i + 1u;
        const std::uint64_t pkt_guest_va = f.guest_va + std::uint64_t(i) * 4u;
        if (op == Op::Nop) {
            mirror.OnNop(pkt_guest_va, 1u + body_words);
        } else if (op == Op::SetShReg) {
            mirror.OnSetShReg(pkt_guest_va, body, body_words);
        } else if (op == Op::ClearState) {
            mirror.OnClearState();
        } else if (op == Op::SetContextReg) {
            mirror.OnSetContextReg(body, body_words);
        } else if (op != Op::IndirectBuffer) {
            mirror.OnOtherPacket();
        }

        switch (op) {
        case Op::Nop: {
            if (body_words >= 1u && body[0] == kReplacedPm4Magic) {
                ++out_plan.replaced_nop_packets;
                break;
            }
            if (body_words >= 2u) {
                const std::uint32_t payload = body[0];
                if (payload == kPatchedFlipPayload) {
                    seg.FlushAll(out_plan, word_off, cur_slice_info);
                    push_plan_op(
                        PlanOp{
                            .kind = PlanOpKind::PrepareFlip,
                            .slice_info = cur_slice_info,
                            .dcb_off = word_off,
                            .aux0 = 1u + body_words,
                        },
                        frame_words + i, 1u + body_words);
                } else if (opts.guest_markers_enabled &&
                           (payload == kMarkerPushPayload || payload == kColorMarkerPushPayload ||
                            payload == kMarkerPopPayload)) {
                    push_plan_op(
                        PlanOp{
                            .kind = PlanOpKind::MarkerOp,
                            .slice_info = cur_slice_info,
                            .dcb_off = word_off,
                            .aux0 = 1u + body_words,
                            .aux1 = payload,
                        },
                        frame_words + i, 1u + body_words);
                }
            }
            break;
        }

        case Op::ContextControl:
        case Op::PfpSyncMe:
            break;

        case Op::AcquireMem: {
            if (check_top_hooks) {
                DcbNonDrawRecord pm4_rec{};
                if (DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                    const DcbNonDrawRecord* hr = find_hook_rec(i);
                    if (hr != nullptr && !RecordsMatch(*hr, pm4_rec)) {
                        finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                        return;
                    }
                }
            }
            if (saw_compute_dispatch && body_words >= 5u && body[1] != 0xFFFFFFFFu) {
                const std::uint64_t coher_base =
                    (std::uint64_t(body[4] & 0xFFu) << 40) | (std::uint64_t(body[3]) << 8);
                const std::uint64_t coher_size =
                    (std::uint64_t(body[2] & 0xFFu) << 40) | (std::uint64_t(body[1]) << 8);
                if (coher_base >= opts.min_mapped_guest_va && coher_size != 0u &&
                    coher_size <= (1ull << 30)) {
                    mem_events.push_back(MemWriteEvent{
                        .src = MemWriteEvent::Src::UnknownGpu,
                        .off = 0u,
                        .bytes = static_cast<std::uint32_t>(coher_size),
                        .addr = coher_base,
                        .imm = 0u,
                    });
                }
            }
            break;
        }

        case Op::ClearState:
        case Op::SetConfigReg:
        case Op::SetContextReg:
        case Op::SetShReg:
        case Op::SetUconfigReg:
        case Op::IndexType:
        case Op::NumInstances:
        case Op::IndexBase:
        case Op::IndexBufferSize: {
            if (op == Op::SetShReg && body_words >= 2u &&
                (body[0] & 0xFFFFu) == AssembledSubmissionPlan::kComputeShOffset) {
                cur_dispatch_initiator = body[1];
            }
            if (!ApplyPacketRegsToSegment(op, body, body_words, dwords - i, seg, out_plan,
                                          word_off, cur_slice_info)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            break;
        }

        case Op::SetBase: {
            if (body_words < 3u) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            const std::uint32_t base_idx = body[0] & 0xFu;
            if (base_idx != 1u) {
                finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                return;
            }
            const std::uint64_t addr = ReadAddr64(body[1], body[2], 16u, ~0x3u);
            cur_indirect_args_addr = addr;
            out_plan.has_final_indirect_args = true;
            out_plan.final_indirect_args_addr = addr;
            push_plan_op(PlanOp{
                .kind = PlanOpKind::SetIndirectArgsBase,
                .slice_info = cur_slice_info,
                .dcb_off = word_off,
                .a0 = addr,
            });
            break;
        }

        case Op::SetPredication: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (!pred.OnSetPredication(body, body_words)) {
                finish(UncoveredReason::PredicationActive, i, u32(op));
                return;
            }
            if (pred.active && !opts.allow_predication) {
                finish(UncoveredReason::PredicationActive, i, u32(op));
                return;
            }
            if (pred.active && has_unmet_wait && opts.reject_unmet_waits) {
                finish(UncoveredReason::UnmetWaitLabel, i, u32(op));
                return;
            }
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::SetPredication,
                    .flags = static_cast<std::uint8_t>(pm4_rec.flags & 0xFFu),
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .aux0 = pm4_rec.flags,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::DrawIndex2:
        case Op::DrawIndexOffset2:
        case Op::DrawIndexAuto: {
            ++out_plan.total_draws;
            if (h.Predicated() && pred.active && opts.allow_predication) {
                const PredEval pe = pred.Evaluate(mem_events, dcb_words, out_plan, opts, va_bits, saw_compute_dispatch);
                if (pe == PredEval::Unknown) {
                    finish(UncoveredReason::PredicationActive, i, u32(op));
                    return;
                }
                if (pe == PredEval::KnownSkip) {
                    // Hardware / `cp_graphics.cpp:1398` updates `Vgt*` regs BEFORE `PredicationSkips`!
                    if (!ApplyPacketRegsToSegment(op, body, body_words, dwords - i, seg, out_plan,
                                                  word_off, cur_slice_info)) {
                        finish(UncoveredReason::InvalidPm4, i, u32(op));
                        return;
                    }
                    ++out_plan.predicated_skipped;
                    push_plan_op(PlanOp{
                        .kind = PlanOpKind::PredicatedDrawSkipped,
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off + 1u + body_words,
                        .aux0 = 1u,
                        .aux1 = f.from_ib ? 0u : 1u,
                    });
                    break;
                }
                // `KnownDraw`: `GameVkDirect` intentionally closes spans around predicated draws
                // (`game_vk_recorder.cpp:113`), so execute this single draw inline and continue!
                if (!ApplyPacketRegsToSegment(op, body, body_words, dwords - i, seg, out_plan,
                                              word_off, cur_slice_info)) {
                    finish(UncoveredReason::InvalidPm4, i, u32(op));
                    return;
                }
                seg.FlushRegsAndExtents(out_plan, word_off, cur_slice_info);
                ++out_plan.inline_predicated_draws;
                push_plan_op(
                    PlanOp{
                        .kind = PlanOpKind::InlinePredicatedDraw,
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off,
                        .a0 = f.guest_va + std::uint64_t(i) * 4u,
                        .aux0 = u32(op),
                        .aux1 = 1u + body_words,
                    },
                    frame_words + i, 1u + body_words);
                break;
            }
            if (opts.allow_inline_draws) {
                if (!ApplyPacketRegsToSegment(op, body, body_words, dwords - i, seg, out_plan,
                                              word_off, cur_slice_info)) {
                    finish(UncoveredReason::InvalidPm4, i, u32(op));
                    return;
                }
                seg.FlushRegsAndExtents(out_plan, word_off, cur_slice_info);
                ++out_plan.inline_uncovered_draws;
                push_plan_op(
                    PlanOp{
                        .kind = PlanOpKind::InlineDraw,
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off,
                        .a0 = f.guest_va + std::uint64_t(i) * 4u,
                        .aux0 = u32(op),
                        .aux1 = 1u + body_words,
                    },
                    frame_words + i, 1u + body_words);
                break;
            }
            finish(UncoveredReason::UncoveredDraw, i, u32(op));
            return;
        }

        case Op::DrawIndirect:
        case Op::DrawIndirectMulti:
        case Op::DrawIndexIndirect:
        case Op::DrawIndexIndirectMulti:
        case Op::DrawIndexIndirectCountMulti: {
            const std::uint32_t min_bw =
                (op == Op::DrawIndexIndirectCountMulti)
                    ? 8u
                    : ((op == Op::DrawIndirectMulti || op == Op::DrawIndexIndirectMulti) ? 5u : 4u);
            if (body_words < min_bw) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            ++out_plan.total_draws;
            if (h.Predicated() && pred.active) {
                if (!opts.allow_predication) {
                    finish(UncoveredReason::PredicationActive, i, u32(op));
                    return;
                }
                const PredEval pe = pred.Evaluate(mem_events, dcb_words, out_plan, opts, va_bits, saw_compute_dispatch);
                if (pe == PredEval::Unknown) {
                    finish(UncoveredReason::PredicationActive, i, u32(op));
                    return;
                }
                if (pe == PredEval::KnownSkip) {
                    ++out_plan.predicated_skipped;
                    push_plan_op(PlanOp{
                        .kind = PlanOpKind::PredicatedDrawSkipped,
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off + 1u + body_words,
                        .aux0 = 1u,
                        .aux1 = 0u,
                    });
                    break;
                }
            }
            if (!opts.allow_indirect_draws) {
                finish(UncoveredReason::IndirectDraw, i, u32(op));
                return;
            }
            // Flush graphics regs + CB/DB extent hints so `Rasterizer::DrawIndirect` sees exact
            // `cp.regs` and `last_cb_extent`/`last_db_extent` at this packet!
            seg.FlushRegsAndExtents(out_plan, word_off, cur_slice_info);
            const std::uint32_t data_offset = body[0];
            std::uint32_t max_count = 1u;
            std::uint64_t count_va = 0u;
            if (op == Op::DrawIndirectMulti || op == Op::DrawIndexIndirectMulti) {
                max_count = body[3];
            } else if (op == Op::DrawIndexIndirectCountMulti) {
                max_count = body[4];
                if (((body[3] >> 30) & 1u) != 0u) {
                    count_va = ReadAddr64(body[5], body[6]);
                }
            }
            ++out_plan.indirect_draws;
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::DrawIndirect,
                    .flags = static_cast<std::uint8_t>(op),
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = cur_indirect_args_addr + data_offset,
                    .a1 = count_va,
                    .aux0 = data_offset,
                    .aux1 = max_count,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::IndirectBuffer: {
            if (body_words < 3u) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (!opts.allow_indirect_buffers) {
                finish(UncoveredReason::IndirectBuffer, i, u32(op));
                return;
            }
            const std::uint64_t ib_addr = ReadAddr64(body[0], body[1], 16u, ~0x3u);
            const std::uint32_t ib_dwords = body[2] & 0xFFFFFu;
            const std::size_t ib_bytes =
                static_cast<std::size_t>(ib_dwords) * sizeof(std::uint32_t);
            if (has_unmet_wait && opts.reject_unmet_waits &&
                !IsNestedIbProvenReadOnly(ib_addr, ib_bytes, opts.mem_cb)) {
                finish(UncoveredReason::UnmetWaitLabel, i, u32(op));
                return;
            }
            const bool chain = ((body[2] >> 20) & 1u) != 0u;
            if (chain) {
                if (f.depth == 0u) {
                    mirror.top_level_chained = true;
                }
                close_slice_at(f, i);
                DcbWalkFrame chained{};
                if (!build_ib_frame(ib_addr, ib_dwords, f.depth, chained)) {
                    finish(UncoveredReason::IndirectBuffer, i, u32(op));
                    return;
                }
                ++out_plan.ib_chains;
                f = chained;
                continue;
            }
            if (static_cast<std::uint32_t>(top + 1) >= kMaxDcbStackLevels) {
                finish(UncoveredReason::IndirectBuffer, i, u32(op));
                return;
            }
            close_slice_at(f, i);
            f.at = i + 1u + body_words;
            DcbWalkFrame callee{};
            if (!build_ib_frame(ib_addr, ib_dwords, static_cast<std::uint8_t>(f.depth + 1u),
                                callee)) {
                finish(UncoveredReason::IndirectBuffer, i, u32(op));
                return;
            }
            // Match `cp_graphics.cpp:1035`: entering a non-chained IB resets `cblock` counters!
            ccb_stepper.ce_count = 0u;
            ccb_stepper.de_count = 0u;
            ++out_plan.ib_calls;
            ++top;
            stack[static_cast<std::size_t>(top)] = callee;
            continue;
        }

        case Op::CondExec: {
            if (body_words < 3u) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (!opts.allow_cond_exec) {
                finish(UncoveredReason::CondExec, i, u32(op));
                return;
            }
            if (has_unmet_wait && opts.reject_unmet_waits) {
                finish(UncoveredReason::UnmetWaitLabel, i, u32(op));
                return;
            }
            const std::uint64_t cond_addr = ReadAddr64(body[0], body[1], 16u, ~0x3u);
            const std::uint32_t layout_words =
                opts.cond_exec_legacy ? 3u : std::min<std::uint32_t>(body_words, 4u);
            const std::uint32_t exec_dwords = body[layout_words >= 4u ? 3u : 2u] & 0x3FFFu;
            if ((cond_addr & 0x3u) != 0u) {
                finish(UncoveredReason::CondExec, i, u32(op));
                return;
            }
            std::uint32_t cond_val = 0;
            if (!ReadResolvedBytes(cond_addr, sizeof(cond_val), &cond_val, mem_events, dcb_words,
                                   out_plan, opts.in_flight_tracker, va_bits,
                                   opts.min_mapped_guest_va, opts.mem_cb,
                                   opts.strict_compute_cond_sync, saw_compute_dispatch)) {
                finish(UncoveredReason::CondExec, i, u32(op));
                return;
            }
            ++out_plan.cond_exec_evaluated;
            if (cond_val == 0u) {
                const std::size_t rem = dwords - i;
                std::size_t jump_off = std::size_t(1u + body_words) + exec_dwords;
                if (jump_off > rem) {
                    jump_off = rem;
                }
                const auto target_i = static_cast<std::uint32_t>(i + jump_off);
                const bool target_is_packet =
                    (target_i == dwords) || ((frame_words[target_i] >> 30) == 2u) ||
                    ((frame_words[target_i] >> 30) == 3u);
                if (!opts.cond_exec_legacy && !target_is_packet) {
                    finish(UncoveredReason::InvalidPm4, i, u32(op));
                    return;
                }
                ++out_plan.cond_exec_skipped;
                close_slice_at(f, i + 1u + body_words);
                f.at = target_i;
                if (target_i < dwords && !open_slice_for(f, target_i)) {
                    finish(UncoveredReason::CondExec, i, u32(op));
                    return;
                }
                continue;
            }
            break;
        }

        case Op::DispatchDirect: {
            if (h.Predicated() && pred.active) {
                if (!opts.allow_predication) {
                    finish(UncoveredReason::PredicationActive, i, u32(op));
                    return;
                }
                const PredEval pe = pred.Evaluate(mem_events, dcb_words, out_plan, opts, va_bits, saw_compute_dispatch);
                if (pe == PredEval::Unknown) {
                    finish(UncoveredReason::PredicationActive, i, u32(op));
                    return;
                }
                if (pe == PredEval::KnownSkip) {
                    // `cp_graphics.cpp:1540`: `PredicationSkips` skips BEFORE writing `cs.dim_*`!
                    ++out_plan.predicated_skipped;
                    push_plan_op(PlanOp{
                        .kind = PlanOpKind::PredicatedDrawSkipped,
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off + 1u + body_words,
                        .aux0 = 1u,
                        .aux1 = 0u,
                    });
                    break;
                }
            }
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (check_top_hooks && RequiresHookRecord(pm4_rec.kind)) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || !RecordsMatch(*hr, pm4_rec)) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            seg.WriteCs(1u, body[0]);
            seg.WriteCs(2u, body[1]);
            seg.WriteCs(3u, body[2]);
            seg.WriteCs(0u, body[3]);
            cur_dispatch_initiator = body[3];
            if ((body[3] & 1u) != 0u) {
                saw_compute_dispatch = true;
                out_plan.has_compute_dispatch = true;
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::ComputeDispatchBarrier,
                });
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::DispatchDirect,
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .aux0 = body[2],
                    .aux1 = body[3],
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::DispatchIndirect: {
            if (h.Predicated() && pred.active) {
                if (!opts.allow_predication) {
                    finish(UncoveredReason::PredicationActive, i, u32(op));
                    return;
                }
                const PredEval pe = pred.Evaluate(mem_events, dcb_words, out_plan, opts, va_bits, saw_compute_dispatch);
                if (pe == PredEval::Unknown) {
                    finish(UncoveredReason::PredicationActive, i, u32(op));
                    return;
                }
                if (pe == PredEval::KnownSkip) {
                    ++out_plan.predicated_skipped;
                    push_plan_op(PlanOp{
                        .kind = PlanOpKind::PredicatedDrawSkipped,
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off + 1u + body_words,
                        .aux0 = 1u,
                        .aux1 = 0u,
                    });
                    break;
                }
            }
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (check_top_hooks && RequiresHookRecord(pm4_rec.kind)) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || !RecordsMatch(*hr, pm4_rec)) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            if ((cur_dispatch_initiator & 1u) != 0u) {
                saw_compute_dispatch = true;
                out_plan.has_compute_dispatch = true;
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::ComputeDispatchBarrier,
                });
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::DispatchIndirect,
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .aux0 = pm4_rec.a2,
                    .aux1 = cur_dispatch_initiator,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::EventWrite: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if ((body[0] & 0x3Fu) == Event::SoVgtStreamoutFlush) {
                seg.WriteReg(Reg::CpStrmoutCntl, seg.cur_cp_strmout_cntl | 1u);
                break;
            }
            if (!RecFlags::EventIsNonOcclusion(pm4_rec.flags)) {
                const std::uint32_t pairs = opts.num_counter_pairs != 0u ? opts.num_counter_pairs : 8u;
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::UnknownGpu,
                    .off = 0u,
                    .bytes = pairs * 16u,
                    .addr = pm4_rec.a0,
                    .imm = 0u,
                });
                seg.FlushRegsAndExtents(out_plan, word_off, cur_slice_info);
                push_plan_op(
                    PlanOp{
                        .kind = PlanOpKind::EventWriteOcclusion,
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off,
                        .a0 = pm4_rec.a0,
                        .aux0 = pm4_rec.flags & 0x3Fu,
                    },
                    frame_words + i, 1u + body_words);
            }
            break;
        }

        case Op::EventWriteEop: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (check_top_hooks && RequiresHookRecord(pm4_rec.kind)) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || !RecordsMatch(*hr, pm4_rec)) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            const std::uint32_t data_sel = RecFlags::EopDataSel(pm4_rec.flags);
            if (data_sel == 1u || data_sel == 2u) {
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::Immediate8,
                    .off = 0u,
                    .bytes = data_sel == 1u ? 4u : 8u,
                    .addr = pm4_rec.a0,
                    .imm = pm4_rec.a1,
                });
            } else if (data_sel != 0u) {
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::UnknownGpu,
                    .off = 0u,
                    .bytes = 8u,
                    .addr = pm4_rec.a0,
                    .imm = 0u,
                });
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::EventWriteEop,
                    .flags = static_cast<std::uint8_t>(pm4_rec.flags & 0xFFu),
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .a1 = pm4_rec.a1,
                    .aux0 = pm4_rec.a2,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::ReleaseMem: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (check_top_hooks && RequiresHookRecord(pm4_rec.kind)) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || !RecordsMatch(*hr, pm4_rec)) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            const std::uint32_t data_sel = RecFlags::EopDataSel(pm4_rec.flags);
            if (data_sel == 1u || data_sel == 2u) {
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::Immediate8,
                    .off = 0u,
                    .bytes = data_sel == 1u ? 4u : 8u,
                    .addr = pm4_rec.a0,
                    .imm = pm4_rec.a1,
                });
            } else if (data_sel != 0u) {
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::UnknownGpu,
                    .off = 0u,
                    .bytes = 8u,
                    .addr = pm4_rec.a0,
                    .imm = 0u,
                });
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::ReleaseMem,
                    .flags = static_cast<std::uint8_t>(pm4_rec.flags & 0xFFu),
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .a1 = pm4_rec.a1,
                    .aux0 = pm4_rec.a2,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::EventWriteEos: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if ((pm4_rec.flags & 0x7u) == 2u) { // SignalFence
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::Immediate8,
                    .off = 0u,
                    .bytes = 4u,
                    .addr = pm4_rec.a0,
                    .imm = pm4_rec.a1,
                });
            } else {
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::UnknownGpu,
                    .off = 0u,
                    .bytes = 16u,
                    .addr = pm4_rec.a0,
                    .imm = 0u,
                });
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::EventWriteEos,
                    .flags = static_cast<std::uint8_t>(pm4_rec.flags & 0xFFu),
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .a1 = pm4_rec.a1,
                    .aux0 = pm4_rec.a2,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::DmaData: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (check_top_hooks && RequiresHookRecord(pm4_rec.kind)) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || !RecordsMatch(*hr, pm4_rec)) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            if (!RecFlags::DmaIsNoOp(pm4_rec.flags)) {
                const std::uint32_t dst_sel = pm4_rec.flags & 0xFu;
                const bool dst_is_mem = (dst_sel == 0u || dst_sel == 3u || dst_sel == 5u);
                if (dst_is_mem && pm4_rec.a2 != 0u) {
                    mem_events.push_back(MemWriteEvent{
                        .src = MemWriteEvent::Src::UnknownGpu,
                        .off = 0u,
                        .bytes = pm4_rec.a2,
                        .addr = pm4_rec.a0,
                        .imm = 0u,
                    });
                }
                seg.FlushAll(out_plan, word_off, cur_slice_info);
                push_plan_op(
                    PlanOp{
                        .kind = PlanOpKind::DmaData,
                        .flags = static_cast<std::uint8_t>(pm4_rec.flags & 0xFFu),
                        .slice_info = cur_slice_info,
                        .dcb_off = word_off,
                        .a0 = pm4_rec.a0,
                        .a1 = pm4_rec.a1,
                        .aux0 = pm4_rec.a2,
                    },
                    frame_words + i, 1u + body_words);
            }
            break;
        }

        case Op::WriteData: {
            if (body_words < 4u) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            const std::uint32_t dst_sel = (body[0] >> 8) & 0xFu;
            const bool one_addr = ((body[0] >> 16) & 1u) != 0u;
            if ((dst_sel != 2u && dst_sel != 5u) || one_addr) {
                finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                return;
            }
            const std::uint64_t addr = ReadAddr64(body[1], body[2]);
            const std::uint32_t bytes = (body_words - 3u) * 4u;
            std::uint64_t imm64 = body[3];
            if (bytes >= 8u) {
                imm64 |= std::uint64_t(body[4]) << 32;
            }
            if (bytes <= 8u) {
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::Immediate8,
                    .off = 0u,
                    .bytes = bytes,
                    .addr = addr,
                    .imm = imm64,
                });
            } else {
                const auto staging_off =
                    static_cast<std::uint32_t>(out_plan.ccb_staging_bytes.size());
                const auto* payload_bytes = reinterpret_cast<const std::uint8_t*>(body + 3u);
                out_plan.ccb_staging_bytes.insert(out_plan.ccb_staging_bytes.end(),
                                                  payload_bytes, payload_bytes + bytes);
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::CcbStaging,
                    .off = staging_off,
                    .bytes = bytes,
                    .addr = addr,
                    .imm = 0u,
                });
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::WriteDataInline,
                    .flags = static_cast<std::uint8_t>(dst_sel),
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = addr,
                    .a1 = imm64,
                    .aux0 = bytes,
                    .aux1 = 1u + body_words,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::CopyData: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            const std::uint32_t dst_sel = (pm4_rec.flags >> 8) & 0xFu;
            const bool to_mem = (dst_sel == 1u || dst_sel == 2u || dst_sel == 5u);
            if (to_mem && pm4_rec.a2 != 0u) {
                mem_events.push_back(MemWriteEvent{
                    .src = MemWriteEvent::Src::UnknownGpu,
                    .off = 0u,
                    .bytes = pm4_rec.a2,
                    .addr = pm4_rec.a0,
                    .imm = 0u,
                });
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::CopyData,
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .a1 = pm4_rec.a1,
                    .aux0 = pm4_rec.a2,
                    .aux1 = pm4_rec.flags,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::MemSemaphore: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            const bool is_signal = ((pm4_rec.flags & 0x7u) == 6u);
            if (!is_signal) {
                finish(UncoveredReason::UnmetWaitLabel, i, u32(op));
                return;
            }
            mem_events.push_back(MemWriteEvent{
                .src = MemWriteEvent::Src::UnknownGpu,
                .off = 0u,
                .bytes = 8u,
                .addr = pm4_rec.a0,
                .imm = 0u,
            });
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::MemSemaphoreSignal,
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .aux0 = pm4_rec.flags,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::WaitRegMem: {
            DcbNonDrawRecord pm4_rec{};
            if (!DecodePm4NonDrawPacket(op, body, body_words, i, pm4_rec)) {
                finish(UncoveredReason::InvalidPm4, i, u32(op));
                return;
            }
            if (check_top_hooks && RequiresHookRecord(pm4_rec.kind)) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || !RecordsMatch(*hr, pm4_rec)) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            const std::uint32_t cmp_func = RecFlags::WaitFunc(pm4_rec.flags);
            const bool is_mem = RecFlags::WaitIsMemory(pm4_rec.flags);
            const auto ref_val = static_cast<std::uint32_t>(pm4_rec.a1);
            const auto mask_val = static_cast<std::uint32_t>(pm4_rec.a1 >> 32);

            if (opts.reject_unmet_waits && cmp_func != 7u) {
                std::uint32_t cur_val = 0;
                bool have_val = false;
                const bool high_guest_addr = is_mem && ((pm4_rec.a0 >> va_bits) != 0u);
                if (is_mem) {
                    if (high_guest_addr) {
                        have_val = true; // malformed >=1 TiB (>40-bit) guest addr passes per CP rule
                    } else if (pm4_rec.a0 != 0u) {
                        have_val = ReadResolvedBytes(pm4_rec.a0, sizeof(cur_val), &cur_val,
                                                     mem_events, dcb_words, out_plan,
                                                     opts.in_flight_tracker, va_bits, 4u,
                                                     opts.mem_cb, false, false);
                    }
                } else {
                    have_val = LookupCurrentRegValue(static_cast<std::uint32_t>(pm4_rec.a0), seg,
                                                     out_plan, opts, cur_val);
                }
                if (!have_val ||
                    (!high_guest_addr &&
                     !EvalWaitCompare(cmp_func, cur_val & mask_val, ref_val & mask_val))) {
                    if (AllowUnmetWaitEnabled()) {
                        // RunZeroCpPlan natively handles Status::Wait on PlanOpKind::WaitRegMem.
                        // Only reject if a subsequent CondExec or active SetPredication in this
                        // submission attempts host-side memory evaluation after this wait.
                        has_unmet_wait = true;
                    } else {
                        finish(UncoveredReason::UnmetWaitLabel, i, u32(op));
                        return;
                    }
                }
            }
            seg.FlushAll(out_plan, word_off, cur_slice_info);
            push_plan_op(
                PlanOp{
                    .kind = PlanOpKind::WaitRegMem,
                    .flags = static_cast<std::uint8_t>(pm4_rec.flags & 0xFFu),
                    .slice_info = cur_slice_info,
                    .dcb_off = word_off,
                    .a0 = pm4_rec.a0,
                    .a1 = pm4_rec.a1,
                    .aux0 = pm4_rec.a2,
                },
                frame_words + i, 1u + body_words);
            break;
        }

        case Op::IncrementDeCounter: {
            if (check_top_hooks) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || hr->kind != NonDrawKind::IncrementDe) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            ++ccb_stepper.de_count;
            break;
        }

        case Op::WaitOnCeCounter: {
            if (check_top_hooks) {
                const DcbNonDrawRecord* hr = find_hook_rec(i);
                if (hr == nullptr || hr->kind != NonDrawKind::WaitOnCe) {
                    finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
                    return;
                }
            }
            while (ccb_stepper.ce_count <= ccb_stepper.de_count && !ccb_stepper.Done()) {
                const auto st = ccb_stepper.RunUntilBlocked(out_plan, mem_events, cur_slice_info);
                if (st == CcbStepper::StepResult::BadPacket) {
                    finish(UncoveredReason::CcbUnsupported, i, u32(op));
                    return;
                }
                if (st == CcbStepper::StepResult::PausedOnDeDiff &&
                    ccb_stepper.ce_count <= ccb_stepper.de_count) {
                    finish(UncoveredReason::CcbCounterDeadlock, i, u32(op));
                    return;
                }
            }
            break;
        }

        default:
            finish(UncoveredReason::UncoveredNonDraw, i, u32(op));
            return;
        }

        f.at = i + 1u + body_words;
    }

    // Flush any trailing register / CS / extent writes after the last action/span.
    seg.FlushAll(out_plan, last_word_end, last_slice_info);

    // Match `CommandProcessor::EndGraphics` (`cp_graphics.cpp:336`): drain remaining CCB packets.
    if (!ccb_stepper.Done()) {
        const auto st = ccb_stepper.RunUntilBlocked(out_plan, mem_events, last_slice_info);
        if (st == CcbStepper::StepResult::BadPacket) {
            finish(UncoveredReason::CcbUnsupported, out_plan.dcb_dwords);
            return;
        }
        if (st == CcbStepper::StepResult::PausedOnDeDiff) {
            finish(UncoveredReason::CcbCounterDeadlock, out_plan.dcb_dwords);
            return;
        }
    }

    mirror.Finalize(guest_dcb_addr, out_plan.dcb_dwords, out_plan);
    ExportPlanMemEvents(mem_events, dcb_words, out_plan);
    out_plan.final_vgt_dma_base_hi = seg.cur_vgt_dma_base_hi;
    out_plan.final_cp_strmout_cntl = seg.cur_cp_strmout_cntl;
    out_plan.final_predication_active = pred.active;
    out_plan.final_ce_ram = std::move(ccb_stepper.modified_ram);
    out_plan.final_ce_dst_base = ccb_stepper.ce_dst_base;
    out_plan.final_ce_count = ccb_stepper.ce_count;
    out_plan.final_de_count = ccb_stepper.de_count;
    finish(UncoveredReason::None);
}

bool PredecodeCcb(std::span<const std::uint32_t> ccb_words,
                  std::uint64_t initial_ce_dst_base,
                  bool initial_base_known,
                  std::uint8_t max_guest_va_bits,
                  std::uint64_t min_mapped_guest_va,
                  PredecodedCcb& out_ccb,
                  GuestMemoryCallbacks mem_cb,
                  const ZeroCpInFlightTracker* in_flight_tracker) noexcept {
    out_ccb.valid = false;
    out_ccb.base_known_for_contracts = initial_base_known;
    out_ccb.final_ce_dst_base = initial_ce_dst_base;
    out_ccb.dumps.clear();
    out_ccb.ops.clear();
    out_ccb.write_bytes.clear();
    if (ccb_words.empty()) {
        out_ccb.valid = true;
        return true;
    }
    if (ccb_words.size() <= 4u) {
        bool all_type2_nop = true;
        for (const std::uint32_t w : ccb_words) {
            if ((w >> 30) != 2u) {
                all_type2_nop = false;
                break;
            }
        }
        if (all_type2_nop) {
            out_ccb.valid = true;
            return true;
        }
    }
    const std::uint8_t va_bits =
        (max_guest_va_bits > 0u && max_guest_va_bits < 64u) ? max_guest_va_bits : 48u;
    std::vector<std::vector<std::uint32_t>> ib_storage;
    std::array<CcbFrame, kMaxIbConstDepth> stack{};
    int top = 0;
    stack[0] = {ccb_words.data(), ccb_words.data(), ccb_words.data() + ccb_words.size()};
    std::uint64_t cur_base = initial_ce_dst_base;
    bool cur_base_known = initial_base_known;
    bool contracts_ok = true;
    bool saw_unknown_base_dump = false;
    std::uint32_t steps = 0;
    constexpr std::uint32_t kMaxSteps = 1u << 18;
    while (top >= 0) {
        if (++steps > kMaxSteps) {
            return false;
        }
        CcbFrame& f = stack[static_cast<std::size_t>(top)];
        if (f.at >= f.end) {
            --top;
            continue;
        }
        const std::uint32_t hdr = *f.at;
        const std::uint32_t type = hdr >> 30;
        if (type == 2u) {
            ++f.at;
            continue;
        }
        if (type != 3u) {
            return false;
        }
        const Header h{hdr};
        const std::uint32_t bw = h.BodyWords();
        if (f.at + 1u + bw > f.end) {
            return false;
        }
        const std::uint32_t* b = f.at + 1u;
        switch (h.Opcode()) {
        case Op::Nop:
            break;
        case Op::SetBase: {
            if (bw < 3u) {
                return false;
            }
            if ((b[0] & 0xFu) == 2u) {
                cur_base = ReadAddr64(b[1], b[2], 16u, ~0x3u);
                cur_base_known = true;
                out_ccb.ops.push_back(PredecodedCcbOp{
                    .kind = PredecodedCcbOpKind::SetCeBase,
                    .dst_or_base = cur_base,
                });
            }
            break;
        }
        case Op::WriteConstRam: {
            if (bw < 2u) {
                return false;
            }
            const std::uint32_t off = b[0] & 0xFFFFu;
            const std::uint32_t bytes = (bw - 1u) * 4u;
            if (std::size_t(off) + bytes > ZeroCpCeState::kConstRamBytes) {
                return false;
            }
            const auto payload_off = static_cast<std::uint32_t>(out_ccb.write_bytes.size());
            const auto* src_bytes = reinterpret_cast<const std::uint8_t*>(b + 1u);
            out_ccb.write_bytes.insert(out_ccb.write_bytes.end(), src_bytes, src_bytes + bytes);
            out_ccb.ops.push_back(PredecodedCcbOp{
                .kind = PredecodedCcbOpKind::WriteConstRam,
                .ram_off = static_cast<std::uint16_t>(off),
                .bytes_or_arg = bytes,
                .payload_off = payload_off,
            });
            break;
        }
        case Op::DumpConstRam:
        case Op::DumpConstRamOffset: {
            const bool by_offset = (h.Opcode() == Op::DumpConstRamOffset);
            if (bw < (by_offset ? 3u : 4u)) {
                return false;
            }
            const std::uint32_t ram_off = b[0] & 0xFFFFu;
            const std::uint32_t bytes = (b[1] & 0x7FFFu) * 4u;
            if (by_offset && !cur_base_known) {
                contracts_ok = false;
                if (bytes != 0u) {
                    saw_unknown_base_dump = true;
                }
            }
            if (std::size_t(ram_off) + bytes > ZeroCpCeState::kConstRamBytes) {
                return false;
            }
            const std::uint64_t dst_addr =
                by_offset ? (cur_base + std::uint64_t(b[2])) : ReadAddr64(b[2], b[3], 16u, ~0u);
            out_ccb.ops.push_back(PredecodedCcbOp{
                .kind = PredecodedCcbOpKind::DumpConstRam,
                .ram_off = static_cast<std::uint16_t>(ram_off),
                .bytes_or_arg = bytes,
                .dst_or_base = dst_addr,
            });
            if (bytes != 0u) {
                out_ccb.dumps.push_back(PredecodedCcbDump{dst_addr, bytes});
            }
            break;
        }
        case Op::IncrementCeCounter:
            out_ccb.ops.push_back(PredecodedCcbOp{
                .kind = PredecodedCcbOpKind::IncrementCeCounter,
            });
            break;
        case Op::WaitOnDeCounterDiff:
            if (bw < 1u) {
                return false;
            }
            out_ccb.ops.push_back(PredecodedCcbOp{
                .kind = PredecodedCcbOpKind::WaitOnDeCounterDiff,
                .bytes_or_arg = b[0],
            });
            break;
        case Op::IndirectBufferConst: {
            if (bw < 3u || (b[0] & 0x3u) != 0u || saw_unknown_base_dump) {
                return false;
            }
            const std::uint64_t ib_addr = ReadAddr64(b[0], b[1], 16u, ~0x3u);
            const std::uint32_t ib_dw = b[2] & 0xFFFFFu;
            const std::size_t ib_bytes = std::size_t(ib_dw) * sizeof(std::uint32_t);
            for (const PredecodedCcbDump& d : out_ccb.dumps) {
                if (d.bytes != 0u && ib_addr < d.dst_addr + d.bytes &&
                    d.dst_addr < ib_addr + ib_bytes) {
                    return false;
                }
            }
            const bool chain = ((b[2] >> 20) & 1u) != 0u;
            const std::uint32_t* ptr = nullptr;
            if (!SafeSnapshotGuestDwords(ib_addr, ib_dw, va_bits, min_mapped_guest_va, mem_cb,
                                         ib_storage, ptr, in_flight_tracker, true)) {
                return false;
            }
            if (chain) {
                f = {ptr, ptr, ptr + ib_dw};
                continue;
            }
            if (static_cast<std::uint32_t>(top + 1) >= kMaxIbConstDepth) {
                return false;
            }
            f.at += 1u + bw;
            ++top;
            stack[static_cast<std::size_t>(top)] = {ptr, ptr, ptr + ib_dw};
            continue;
        }
        default:
            return false;
        }
        f.at += 1u + bw;
    }
    out_ccb.final_ce_dst_base = cur_base;
    out_ccb.base_known_for_contracts = contracts_ok && cur_base_known;
    out_ccb.valid = true;
    return true;
}

void ApplyPredecodedCcbToShadow(ZeroCpCeState& inout_ce,
                                const PredecodedCcb& predecoded) noexcept {
    if (!predecoded.valid) {
        return;
    }
    for (const PredecodedCcbOp& op : predecoded.ops) {
        if (op.kind == PredecodedCcbOpKind::SetCeBase) {
            inout_ce.ce_dst_base = op.dst_or_base;
        } else if (op.kind == PredecodedCcbOpKind::WriteConstRam &&
                   std::size_t(op.ram_off) + op.bytes_or_arg <= ZeroCpCeState::kConstRamBytes) {
            std::memcpy(inout_ce.constant_ram.data() + op.ram_off,
                        predecoded.write_bytes.data() + op.payload_off, op.bytes_or_arg);
        }
    }
    inout_ce.ce_dst_base = predecoded.final_ce_dst_base;
}

bool AdvanceCeShadowFromCcb(ZeroCpCeState& inout_ce,
                            std::span<const std::uint32_t> ccb_words,
                            std::uint8_t max_guest_va_bits,
                            std::uint64_t min_mapped_guest_va,
                            GuestMemoryCallbacks mem_cb,
                            const ZeroCpInFlightTracker* in_flight_tracker) noexcept {
    if (ccb_words.empty()) {
        return true;
    }
    const std::uint8_t va_bits =
        (max_guest_va_bits > 0u && max_guest_va_bits < 64u) ? max_guest_va_bits : 48u;
    std::vector<std::vector<std::uint32_t>> ib_storage;
    std::vector<PredecodedCcbDump> local_dumps;
    std::array<CcbFrame, kMaxIbConstDepth> stack{};
    int top = 0;
    stack[0] = {ccb_words.data(), ccb_words.data(), ccb_words.data() + ccb_words.size()};
    std::uint32_t steps = 0;
    constexpr std::uint32_t kMaxSteps = 1u << 18;
    while (top >= 0) {
        if (++steps > kMaxSteps) {
            return false;
        }
        CcbFrame& f = stack[static_cast<std::size_t>(top)];
        if (f.at >= f.end) {
            --top;
            continue;
        }
        const std::uint32_t hdr = *f.at;
        const std::uint32_t type = hdr >> 30;
        if (type == 2u) {
            ++f.at;
            continue;
        }
        if (type != 3u) {
            return false;
        }
        const Header h{hdr};
        const std::uint32_t bw = h.BodyWords();
        if (f.at + 1u + bw > f.end) {
            return false;
        }
        const std::uint32_t* b = f.at + 1u;
        switch (h.Opcode()) {
        case Op::SetBase:
            if (bw >= 3u && (b[0] & 0xFu) == 2u) {
                inout_ce.ce_dst_base = ReadAddr64(b[1], b[2], 16u, ~0x3u);
            }
            break;
        case Op::WriteConstRam: {
            if (bw < 2u) return false;
            const std::uint32_t off = b[0] & 0xFFFFu;
            const std::uint32_t bytes = (bw - 1u) * 4u;
            if (std::size_t(off) + bytes > ZeroCpCeState::kConstRamBytes) return false;
            std::memcpy(inout_ce.constant_ram.data() + off, b + 1u, bytes);
            break;
        }
        case Op::DumpConstRam:
        case Op::DumpConstRamOffset: {
            const bool by_off = (h.Opcode() == Op::DumpConstRamOffset);
            if (bw < (by_off ? 3u : 4u)) return false;
            const std::uint32_t ram_off = b[0] & 0xFFFFu;
            const std::uint32_t bytes = (b[1] & 0x7FFFu) * 4u;
            if (std::size_t(ram_off) + bytes > ZeroCpCeState::kConstRamBytes) return false;
            const std::uint64_t dst =
                by_off ? (inout_ce.ce_dst_base + std::uint64_t(b[2]))
                       : ReadAddr64(b[2], b[3], 16u, ~0u);
            if (bytes != 0u) {
                local_dumps.push_back(PredecodedCcbDump{dst, bytes});
            }
            break;
        }
        case Op::IndirectBufferConst: {
            if (bw < 3u || (b[0] & 0x3u) != 0u) return false;
            const std::uint64_t ib_addr = ReadAddr64(b[0], b[1], 16u, ~0x3u);
            const std::uint32_t ib_dw = b[2] & 0xFFFFFu;
            const std::size_t ib_bytes = std::size_t(ib_dw) * sizeof(std::uint32_t);
            for (const PredecodedCcbDump& d : local_dumps) {
                if (d.bytes != 0u && ib_addr < d.dst_addr + d.bytes &&
                    d.dst_addr < ib_addr + ib_bytes) {
                    return false;
                }
            }
            const bool chain = ((b[2] >> 20) & 1u) != 0u;
            const std::uint32_t* ptr = nullptr;
            if (!SafeSnapshotGuestDwords(ib_addr, ib_dw, va_bits, min_mapped_guest_va, mem_cb,
                                         ib_storage, ptr, in_flight_tracker, true)) {
                return false;
            }
            if (chain) {
                f = {ptr, ptr, ptr + ib_dw};
                continue;
            }
            if (static_cast<std::uint32_t>(top + 1) >= kMaxIbConstDepth) return false;
            f.at += 1u + bw;
            ++top;
            stack[static_cast<std::size_t>(top)] = {ptr, ptr, ptr + ib_dw};
            continue;
        }
        default:
            break;
        }
        f.at += 1u + bw;
    }
    return true;
}

namespace {

struct FallbackWalkFrame {
    const std::uint32_t* begin = nullptr;
    const std::uint32_t* at = nullptr;
    const std::uint32_t* end = nullptr;
    const std::uint32_t* uncertain_until = nullptr;
    bool inherited_uncertain = false;
};

struct FallbackMemWrite {
    ExportedMemWrite::Kind kind = ExportedMemWrite::Kind::KnownGfxOrdered;
    std::uint8_t inline_bytes = 0;
    std::uint32_t bytes = 0;
    std::uint64_t addr = 0;
    std::uint64_t imm = 0;
    std::vector<std::uint8_t> staged{};
};

[[nodiscard]] bool ResolveFallbackCondExecWord(
    std::uint64_t cond_addr,
    std::span<const FallbackMemWrite> local_writes,
    const ZeroCpInFlightTracker* tracker,
    std::uint8_t va_bits,
    std::uint64_t min_va,
    const GuestMemoryCallbacks& mem_cb,
    std::uint32_t& out_val) noexcept {
    if ((cond_addr & 0x3u) != 0u ||
        !IsMappedGuestRange(cond_addr, sizeof(std::uint32_t), va_bits, min_va)) {
        return false;
    }
    std::array<std::uint8_t, 4> bytes{};
    std::array<std::uint8_t, 4> resolved{};
    std::size_t unresolved = 0;

    for (std::size_t b = 0; b < 4u; ++b) {
        const std::uint64_t cur_va = cond_addr + b;
        for (auto it = local_writes.rbegin(); it != local_writes.rend(); ++it) {
            if (it->kind == ExportedMemWrite::Kind::ComputeDispatchBarrier) {
                return false;
            }
            if (cur_va >= it->addr && cur_va < it->addr + it->bytes) {
                if (it->kind != ExportedMemWrite::Kind::KnownGfxOrdered) {
                    return false;
                }
                const std::size_t rel = static_cast<std::size_t>(cur_va - it->addr);
                if (it->inline_bytes != 0u) {
                    bytes[b] = static_cast<std::uint8_t>((it->imm >> (rel * 8u)) & 0xFFu);
                } else if (rel < it->staged.size()) {
                    bytes[b] = it->staged[rel];
                } else {
                    return false;
                }
                resolved[b] = 1u;
                break;
            }
        }
        if (resolved[b] == 0u) {
            ++unresolved;
        }
    }

    if (tracker != nullptr && tracker->HasAsyncWriteHazard(cond_addr, 4u)) {
        return false;
    }

    if (unresolved != 0u && tracker != nullptr) {
        if (!tracker->ResolveBytes(cond_addr, 4u, bytes.data(), resolved.data(), true)) {
            return false;
        }
        unresolved = 0;
        for (std::size_t b = 0; b < 4u; ++b) {
            if (resolved[b] == 0u) {
                ++unresolved;
            }
        }
    }

    if (unresolved != 0u) {
        if (mem_cb.is_gpu_modified != nullptr &&
            mem_cb.is_gpu_modified(mem_cb.gpu_modified_ctx, cond_addr, 4u)) {
            return false;
        }
        if (tracker != nullptr && tracker->HasUnretiredComputeDispatch()) {
            return false;
        }
        std::array<std::uint8_t, 4> live{};
        if (!SafeReadGuestBytes(cond_addr, 4u, live.data(), va_bits, min_va, mem_cb)) {
            return false;
        }
        for (std::size_t b = 0; b < 4u; ++b) {
            if (resolved[b] == 0u) {
                bytes[b] = live[b];
            }
        }
    }

    std::memcpy(&out_val, bytes.data(), sizeof(out_val));
    return true;
}

bool WalkFallbackDcbImpl(std::span<const std::uint32_t> dcb_words,
                         const ZeroCpInFlightTracker* tracker,
                         std::uint32_t& inout_vgt_dma_base_hi,
                         std::uint32_t& inout_cp_strmout_cntl,
                         bool& inout_predication_active,
                         std::uint32_t pairs,
                         std::uint8_t va_bits,
                         std::uint64_t min_mapped_guest_va,
                         bool cond_exec_legacy,
                         const GuestMemoryCallbacks& mem_cb,
                         std::vector<FallbackMemWrite>& io_writes,
                         bool& out_saw_compute_dispatch) noexcept {
    out_saw_compute_dispatch = false;
    if (dcb_words.empty()) {
        return true;
    }
    std::vector<std::vector<std::uint32_t>> ib_storage;
    std::array<FallbackWalkFrame, kMaxDcbStackLevels> stack{};
    int top = 0;
    stack[0] = {dcb_words.data(), dcb_words.data(), dcb_words.data() + dcb_words.size(), nullptr,
                false};
    std::uint32_t steps = 0;
    bool vgt_hi_exact = true;
    bool strmout_exact = true;
    bool pred_exact = true;

    while (top >= 0) {
        if (++steps > kMaxDcbPacketSteps) {
            return false;
        }
        FallbackWalkFrame& f = stack[static_cast<std::size_t>(top)];
        if (f.at >= f.end) {
            --top;
            continue;
        }
        if (f.uncertain_until != nullptr && f.at >= f.uncertain_until) {
            f.uncertain_until = nullptr;
        }
        const bool in_uncertain = f.inherited_uncertain || (f.uncertain_until != nullptr);
        const std::uint32_t wh = *f.at;
        if ((wh >> 30) == 2u) {
            ++f.at;
            continue;
        }
        if ((wh >> 30) != 3u) {
            return false;
        }
        const Header h{wh};
        const std::uint32_t wbw = h.BodyWords();
        if (f.at + 1u + wbw > f.end) {
            return false;
        }
        const std::uint32_t* wb = f.at + 1u;
        const Op op = h.Opcode();
        switch (op) {
        case Op::ClearState:
            if (in_uncertain) {
                vgt_hi_exact = false;
                strmout_exact = false;
            } else {
                inout_vgt_dma_base_hi = 0u;
                inout_cp_strmout_cntl = 0u;
                vgt_hi_exact = true;
                strmout_exact = true;
            }
            break;

        case Op::SetContextReg:
            if (wbw >= 1u) {
                const std::uint32_t first = Bank::Context + (wb[0] & 0xFFFFu);
                const std::uint32_t cnt = wbw - 1u;
                if (Reg::VgtDmaBaseHi >= first && Reg::VgtDmaBaseHi < first + cnt) {
                    if (in_uncertain) {
                        vgt_hi_exact = false;
                    } else {
                        inout_vgt_dma_base_hi = wb[1u + (Reg::VgtDmaBaseHi - first)];
                        vgt_hi_exact = true;
                    }
                }
            }
            break;

        case Op::SetUconfigReg:
            if (wbw >= 1u) {
                const std::uint32_t first = Bank::Uconfig + (wb[0] & 0xFFFFu);
                const std::uint32_t cnt = wbw - 1u;
                if (Reg::CpStrmoutCntl >= first && Reg::CpStrmoutCntl < first + cnt) {
                    if (in_uncertain) {
                        strmout_exact = false;
                    } else {
                        inout_cp_strmout_cntl = wb[1u + (Reg::CpStrmoutCntl - first)];
                        strmout_exact = true;
                    }
                }
            }
            break;

        case Op::IndexBase:
            if (wbw >= 2u) {
                if (in_uncertain) {
                    vgt_hi_exact = false;
                } else {
                    inout_vgt_dma_base_hi = (inout_vgt_dma_base_hi & ~0xFFu) | (wb[1] & 0xFFu);
                }
            }
            break;

        case Op::DrawIndex2:
            if (wbw >= 5u) {
                if (in_uncertain) {
                    vgt_hi_exact = false;
                } else {
                    inout_vgt_dma_base_hi = (inout_vgt_dma_base_hi & ~0xFFu) | (wb[2] & 0xFFu);
                }
            }
            break;

        case Op::SetPredication:
            if (wbw >= 2u) {
                if (in_uncertain) {
                    pred_exact = false;
                } else {
                    inout_predication_active = (((wb[1] >> 16) & 0x7u) != 0u);
                    pred_exact = true;
                }
            }
            break;

        case Op::CondExec: {
            if (wbw < 3u) {
                return false;
            }
            const std::uint64_t cond_addr = ReadAddr64(wb[0], wb[1], 16u, ~0x3u);
            const std::uint32_t layout_words =
                cond_exec_legacy ? 3u : std::min<std::uint32_t>(wbw, 4u);
            const std::uint32_t exec_dwords = wb[layout_words >= 4u ? 3u : 2u] & 0x3FFFu;
            const std::size_t rem = static_cast<std::size_t>(f.end - f.at);
            const std::size_t jump_off =
                std::min<std::size_t>(rem, std::size_t(1u + wbw) + exec_dwords);
            const std::uint32_t* const jump_target = f.at + jump_off;

            std::uint32_t cond_val = 0;
            if (!in_uncertain &&
                ResolveFallbackCondExecWord(cond_addr, io_writes, tracker,
                                            va_bits, min_mapped_guest_va, mem_cb, cond_val)) {
                if (cond_val == 0u) {
                    const bool target_is_packet =
                        (jump_target == f.end) || ((*jump_target >> 30) == 2u) ||
                        ((*jump_target >> 30) == 3u);
                    if (!cond_exec_legacy && !target_is_packet) {
                        return false;
                    }
                    f.at = jump_target;
                    continue;
                }
            } else {
                if (f.uncertain_until == nullptr || jump_target > f.uncertain_until) {
                    f.uncertain_until = jump_target;
                }
            }
            break;
        }

        case Op::DispatchDirect:
            if (wbw >= 4u && (wb[3] & 1u) != 0u) {
                out_saw_compute_dispatch = true;
                io_writes.push_back(FallbackMemWrite{
                    .kind = ExportedMemWrite::Kind::ComputeDispatchBarrier,
                });
            }
            break;
        case Op::DispatchIndirect:
            if (wbw >= 2u && (wb[1] & 1u) != 0u) {
                out_saw_compute_dispatch = true;
                io_writes.push_back(FallbackMemWrite{
                    .kind = ExportedMemWrite::Kind::ComputeDispatchBarrier,
                });
            }
            break;

        case Op::AcquireMem:
            if (out_saw_compute_dispatch && wbw >= 5u && wb[1] != 0xFFFFFFFFu) {
                const std::uint64_t coher_base =
                    (std::uint64_t(wb[4] & 0xFFu) << 40) | (std::uint64_t(wb[3]) << 8);
                const std::uint64_t coher_size =
                    (std::uint64_t(wb[2] & 0xFFu) << 40) | (std::uint64_t(wb[1]) << 8);
                if (coher_base >= min_mapped_guest_va && coher_size != 0u &&
                    coher_size <= (1ull << 30)) {
                    io_writes.push_back(FallbackMemWrite{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = static_cast<std::uint32_t>(coher_size),
                        .addr = coher_base,
                    });
                }
            }
            break;

        case Op::EventWrite: {
            if (wbw >= 1u && (wb[0] & 0x3Fu) == Event::SoVgtStreamoutFlush) {
                if (in_uncertain) {
                    strmout_exact = false;
                } else {
                    inout_cp_strmout_cntl |= 1u;
                }
                break;
            }
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, wb, wbw, 0u, rec) &&
                !RecFlags::EventIsNonOcclusion(rec.flags)) {
                io_writes.push_back(FallbackMemWrite{
                    .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                    .bytes = pairs * 16u,
                    .addr = rec.a0,
                });
            }
            break;
        }

        case Op::EventWriteEop:
        case Op::ReleaseMem: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, wb, wbw, 0u, rec)) {
                const std::uint32_t dsel = RecFlags::EopDataSel(rec.flags);
                if ((dsel == 1u || dsel == 2u) && !in_uncertain) {
                    const std::uint32_t bcnt = dsel == 1u ? 4u : 8u;
                    io_writes.push_back(FallbackMemWrite{
                        .kind = ExportedMemWrite::Kind::KnownGfxOrdered,
                        .inline_bytes = static_cast<std::uint8_t>(bcnt),
                        .bytes = bcnt,
                        .addr = rec.a0,
                        .imm = rec.a1,
                    });
                } else if (dsel != 0u) {
                    io_writes.push_back(FallbackMemWrite{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = 8u,
                        .addr = rec.a0,
                    });
                }
            }
            break;
        }

        case Op::EventWriteEos: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, wb, wbw, 0u, rec)) {
                if ((rec.flags & 0x7u) == 2u && !in_uncertain) {
                    io_writes.push_back(FallbackMemWrite{
                        .kind = ExportedMemWrite::Kind::KnownGfxOrdered,
                        .inline_bytes = 4u,
                        .bytes = 4u,
                        .addr = rec.a0,
                        .imm = rec.a1,
                    });
                } else {
                    io_writes.push_back(FallbackMemWrite{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = 16u,
                        .addr = rec.a0,
                    });
                }
            }
            break;
        }

        case Op::WriteData: {
            if (wbw >= 4u) {
                const std::uint32_t dst_sel = (wb[0] >> 8) & 0xFu;
                const bool one_addr = ((wb[0] >> 16) & 1u) != 0u;
                if ((dst_sel == 2u || dst_sel == 5u) && !one_addr) {
                    const std::uint64_t addr = ReadAddr64(wb[1], wb[2]);
                    const std::uint32_t bytes = (wbw - 3u) * 4u;
                    if (!in_uncertain && bytes <= 8u) {
                        std::uint64_t imm64 = wb[3];
                        if (bytes >= 8u) {
                            imm64 |= std::uint64_t(wb[4]) << 32;
                        }
                        io_writes.push_back(FallbackMemWrite{
                            .kind = ExportedMemWrite::Kind::KnownGfxOrdered,
                            .inline_bytes = static_cast<std::uint8_t>(bytes),
                            .bytes = bytes,
                            .addr = addr,
                            .imm = imm64,
                        });
                    } else if (!in_uncertain &&
                               bytes <= ZeroCpInFlightTracker::kMaxStagedWriteBytes) {
                        const auto* raw = reinterpret_cast<const std::uint8_t*>(wb + 3u);
                        FallbackMemWrite w{
                            .kind = ExportedMemWrite::Kind::KnownGfxOrdered,
                            .inline_bytes = 0u,
                            .bytes = bytes,
                            .addr = addr,
                        };
                        w.staged.assign(raw, raw + bytes);
                        io_writes.push_back(std::move(w));
                    } else {
                        io_writes.push_back(FallbackMemWrite{
                            .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                            .bytes = bytes,
                            .addr = addr,
                        });
                    }
                }
            }
            break;
        }

        case Op::DmaData: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, wb, wbw, 0u, rec) &&
                !RecFlags::DmaIsNoOp(rec.flags)) {
                const std::uint32_t dsel = rec.flags & 0xFu;
                if ((dsel == 0u || dsel == 3u || dsel == 5u) && rec.a2 != 0u) {
                    io_writes.push_back(FallbackMemWrite{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = rec.a2,
                        .addr = rec.a0,
                    });
                }
            }
            break;
        }

        case Op::CopyData: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, wb, wbw, 0u, rec)) {
                const std::uint32_t dsel = (rec.flags >> 8) & 0xFu;
                if ((dsel == 1u || dsel == 2u || dsel == 5u) && rec.a2 != 0u) {
                    io_writes.push_back(FallbackMemWrite{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = rec.a2,
                        .addr = rec.a0,
                    });
                }
            }
            break;
        }

        case Op::MemSemaphore: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, wb, wbw, 0u, rec) && (rec.flags & 0x7u) == 6u) {
                io_writes.push_back(FallbackMemWrite{
                    .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                    .bytes = 8u,
                    .addr = rec.a0,
                });
            }
            break;
        }

        case Op::IndirectBuffer:
            if (wbw >= 3u) {
                const std::uint64_t ib_addr = ReadAddr64(wb[0], wb[1], 16u, ~0x3u);
                const std::uint32_t ib_dw = wb[2] & 0xFFFFFu;
                const std::size_t ib_bytes = std::size_t(ib_dw) * sizeof(std::uint32_t);
                const bool chain = ((wb[2] >> 20) & 1u) != 0u;
                bool local_ib_hazard =
                    (tracker != nullptr && tracker->HasOverlappingWrite(ib_addr, ib_bytes));
                if (!local_ib_hazard) {
                    for (const FallbackMemWrite& fw : io_writes) {
                        if (fw.bytes != 0u && ib_addr < fw.addr + fw.bytes &&
                            fw.addr < ib_addr + ib_bytes) {
                            local_ib_hazard = true;
                            break;
                        }
                    }
                }
                if (!local_ib_hazard && out_saw_compute_dispatch &&
                    !IsNestedIbProvenReadOnly(ib_addr, ib_bytes, mem_cb)) {
                    local_ib_hazard = true;
                }
                const std::uint32_t* ptr = nullptr;
                if (local_ib_hazard ||
                    !SafeSnapshotGuestDwords(ib_addr, ib_dw, va_bits, min_mapped_guest_va, mem_cb,
                                             ib_storage, ptr, tracker, true)) {
                    vgt_hi_exact = false;
                    strmout_exact = false;
                    pred_exact = false;
                    break;
                }
                if (chain) {
                    f = {ptr, ptr, ptr + ib_dw, nullptr, in_uncertain};
                    continue;
                }
                if (static_cast<std::uint32_t>(top + 1) < kMaxDcbStackLevels) {
                    f.at += 1u + wbw;
                    ++top;
                    stack[static_cast<std::size_t>(top)] = {ptr, ptr, ptr + ib_dw, nullptr,
                                                            in_uncertain};
                    continue;
                }
                vgt_hi_exact = false;
                strmout_exact = false;
                pred_exact = false;
            }
            break;

        default:
            break;
        }
        f.at += 1u + wbw;
    }

    return vgt_hi_exact && strmout_exact && pred_exact;
}

} // namespace

bool AdvanceRmwShadowFromDcb(std::uint32_t& inout_vgt_dma_base_hi,
                             std::uint32_t& inout_cp_strmout_cntl,
                             bool& inout_predication_active,
                             std::span<const std::uint32_t> dcb_words,
                             std::uint8_t max_guest_va_bits,
                             std::uint64_t min_mapped_guest_va,
                             bool cond_exec_legacy,
                             GuestMemoryCallbacks mem_cb) noexcept {
    if (dcb_words.empty()) {
        return true;
    }
    const std::uint8_t va_bits =
        (max_guest_va_bits > 0u && max_guest_va_bits < 64u) ? max_guest_va_bits : 48u;
    std::vector<FallbackMemWrite> local_writes;
    bool saw_dispatch = false;
    return WalkFallbackDcbImpl(dcb_words, nullptr, inout_vgt_dma_base_hi, inout_cp_strmout_cntl,
                               inout_predication_active, 8u, va_bits, min_mapped_guest_va,
                               cond_exec_legacy, mem_cb, local_writes, saw_dispatch);
}

void ReplayPlanState(const AssembledSubmissionPlan& plan,
                     std::uint32_t* inout_regs, std::size_t reg_count,
                     std::uint32_t* inout_cs_words, std::size_t cs_word_count,
                     std::uint32_t* inout_cb_extents8, std::uint32_t* inout_db_extent,
                     std::uint64_t* inout_indirect_args_addr,
                     ZeroCpCeState* inout_ce,
                     ClearStateResetFn clear_reset_fn,
                     void* clear_user_ctx) noexcept {
    if (!plan.Covered()) {
        return;
    }
    for (const PlanOp& op : plan.ops) {
        switch (op.kind) {
        case PlanOpKind::ClearState:
            if (inout_regs != nullptr && reg_count != 0u) {
                if (clear_reset_fn != nullptr) {
                    clear_reset_fn(inout_regs, reg_count, clear_user_ctx);
                } else {
                    std::memset(inout_regs, 0, reg_count * sizeof(std::uint32_t));
                    if (reg_count >= AssembledSubmissionPlan::kNumGfxRegs) {
                        constexpr std::uint32_t kScissorTl = 0x80000000u;
                        constexpr std::uint32_t kScissorBr = 0x40004000u;
                        constexpr std::uint32_t kOneF32 = 0x3F800000u;
                        inout_regs[0xA00Du] = kScissorBr;
                        inout_regs[0xA081u] = kScissorTl;
                        inout_regs[0xA082u] = kScissorBr;
                        inout_regs[0xA083u] = 0xDEADBEEFu;
                        for (std::uint32_t rect = 0; rect < 4u; ++rect) {
                            inout_regs[0xA085u + rect * 2u] = kScissorBr;
                        }
                        inout_regs[0xA08Cu] = 0xAA99AAAAu;
                        inout_regs[0xA08Eu] = 0xDEADBEEFu;
                        inout_regs[0xA08Fu] = 0xDEADBEEFu;
                        inout_regs[0xA090u] = kScissorTl;
                        inout_regs[0xA091u] = kScissorBr;
                        for (std::uint32_t vp = 0; vp < 16u; ++vp) {
                            inout_regs[0xA094u + vp * 2u] = kScissorTl;
                            inout_regs[0xA095u + vp * 2u] = kScissorBr;
                            inout_regs[0xA0B5u + vp * 2u] = kOneF32;
                        }
                        inout_regs[0xA0D4u] = 0x2A00161Au;
                        inout_regs[0xA1B6u] = 0x00000002u;
                        inout_regs[0xA204u] = 0x00090000u;
                        inout_regs[0xA205u] = 0x00000004u;
                        inout_regs[0xA295u] = 0x00000100u;
                        inout_regs[0xA296u] = 0x00000080u;
                        inout_regs[0xA297u] = 0x00000002u;
                        inout_regs[0xA2AAu] = 0x00001000u;
                        inout_regs[0xA2F7u] = 0x00001000u;
                        inout_regs[0xA2F9u] = 0x00000005u;
                        for (std::uint32_t adj = 0; adj < 4u; ++adj) {
                            inout_regs[0xA2FAu + adj] = kOneF32;
                        }
                        inout_regs[0xA316u] = 0x0000000Eu;
                        inout_regs[0xA317u] = 0x00000010u;
                    }
                }
            }
            break;

        case PlanOpKind::ApplyRegSegment:
            if (inout_regs != nullptr) {
                const std::size_t end = std::size_t(op.aux0) + op.aux1;
                for (std::size_t k = op.aux0; k < end && k < plan.reg_deltas.size(); ++k) {
                    const RegWordDelta& d = plan.reg_deltas[k];
                    if (d.word < reg_count) {
                        inout_regs[d.word] = d.value;
                    }
                }
            }
            break;

        case PlanOpKind::ApplyCsSegment:
            if (inout_cs_words != nullptr) {
                const std::size_t end = std::size_t(op.aux0) + op.aux1;
                for (std::size_t k = op.aux0; k < end && k < plan.cs_deltas.size(); ++k) {
                    const CsWordDelta& d = plan.cs_deltas[k];
                    if (d.cs_word < cs_word_count) {
                        inout_cs_words[d.cs_word] = d.value;
                    }
                }
            }
            break;

        case PlanOpKind::ApplyExtentSegment: {
            const std::size_t end = std::size_t(op.aux0) + op.aux1;
            for (std::size_t k = op.aux0; k < end && k < plan.extent_hints.size(); ++k) {
                const CbExtentHint& h = plan.extent_hints[k];
                if (h.is_db != 0u) {
                    if (inout_db_extent != nullptr) {
                        *inout_db_extent = h.raw_extent;
                    }
                } else if (inout_cb_extents8 != nullptr && h.slot < 8u) {
                    inout_cb_extents8[h.slot] = h.raw_extent;
                }
            }
            break;
        }

        case PlanOpKind::SetIndirectArgsBase:
            if (inout_indirect_args_addr != nullptr) {
                *inout_indirect_args_addr = op.a0;
            }
            break;

        default:
            break;
        }
    }
    if (inout_ce != nullptr) {
        if (plan.final_ce_ram) {
            inout_ce->constant_ram = *plan.final_ce_ram;
        }
        inout_ce->ce_dst_base = plan.final_ce_dst_base;
        inout_ce->ce_count = plan.final_ce_count;
        inout_ce->de_count = plan.final_de_count;
    }
}

ZeroCpInFlightTracker::ZeroCpInFlightTracker(std::size_t max_entries) noexcept
    : use_ring_(TrackerRingEnabled()),
      max_entries_(std::max<std::size_t>(16u, max_entries)) {
    if (use_ring_) {
        InitRingLocked();
    }
}

void ZeroCpInFlightTracker::InitRingLocked() noexcept {
    const std::size_t sub_cap =
        std::bit_ceil(std::max<std::size_t>(16u, max_active_submits_ * 2u));
    submit_ring_.assign(sub_cap, SubmitSlot{});
    submit_ring_mask_ = static_cast<std::uint32_t>(sub_cap - 1u);
    active_submit_count_ = 0u;
    oldest_slot_ = kNullIdx;
    newest_slot_ = kNullIdx;
    decoded_head_ = kNullIdx;
    decoded_tail_ = kNullIdx;
    ring_compute_submits_ = 0u;
    ring_asc_unrecorded_ = 0u;
    ring_asc_compute_or_evicted_ = 0u;
    ring_evicted_write_submits_ = 0u;

    const std::size_t ent_cap = std::bit_ceil(std::max<std::size_t>(32u, max_entries_ * 2u));
    entry_ring_.assign(ent_cap, Entry{});
    entry_ring_mask_ = static_cast<std::uint32_t>(ent_cap - 1u);
    entry_tail_ = 0ull;
    entry_head_ = 0ull;
    live_entry_count_ = 0u;
    ring_asc_live_entries_ = 0u;
    has_orphaned_entries_ = false;
}

void ZeroCpInFlightTracker::NoteSlotStateDeltaLocked(const SubmitSlot& s, int sign) noexcept {
    if (!s.occupied) {
        return;
    }
    const auto adj = [sign](std::size_t& cnt) noexcept {
        if (sign > 0) {
            ++cnt;
        } else if (cnt > 0u) {
            --cnt;
        }
    };
    if (s.has_compute) {
        adj(ring_compute_submits_);
    }
    if (s.is_asc && !s.recorded) {
        adj(ring_asc_unrecorded_);
    }
    if (s.is_asc && (s.has_compute || s.evicted_writes)) {
        adj(ring_asc_compute_or_evicted_);
    }
    if (s.evicted_writes) {
        adj(ring_evicted_write_submits_);
    }
}

std::uint32_t ZeroCpInFlightTracker::FindSlotIdxLocked(std::uint64_t submit_stamp) const noexcept {
    if (active_submit_count_ == 0u || submit_ring_.empty()) {
        return kNullIdx;
    }
    std::uint32_t idx = static_cast<std::uint32_t>(submit_stamp) & submit_ring_mask_;
    for (std::size_t step = 0u; step < submit_ring_.size(); ++step) {
        const SubmitSlot& slot = submit_ring_[idx];
        if (!slot.occupied) {
            return kNullIdx;
        }
        if (slot.submit_stamp == submit_stamp) {
            return idx;
        }
        idx = (idx + 1u) & submit_ring_mask_;
    }
    return kNullIdx;
}

void ZeroCpInFlightTracker::MoveSubmitSlotLocked(std::uint32_t from_idx,
                                                 std::uint32_t to_idx) noexcept {
    SubmitSlot& dst = submit_ring_[to_idx];
    dst = submit_ring_[from_idx];
    if (dst.order_prev != kNullIdx) {
        submit_ring_[dst.order_prev].order_next = to_idx;
    } else if (oldest_slot_ == from_idx) {
        oldest_slot_ = to_idx;
    }
    if (dst.order_next != kNullIdx) {
        submit_ring_[dst.order_next].order_prev = to_idx;
    } else if (newest_slot_ == from_idx) {
        newest_slot_ = to_idx;
    }
    if (dst.in_decoded_list) {
        if (dst.decoded_prev != kNullIdx) {
            submit_ring_[dst.decoded_prev].decoded_next = to_idx;
        } else if (decoded_head_ == from_idx) {
            decoded_head_ = to_idx;
        }
        if (dst.decoded_next != kNullIdx) {
            submit_ring_[dst.decoded_next].decoded_prev = to_idx;
        } else if (decoded_tail_ == from_idx) {
            decoded_tail_ = to_idx;
        }
    }
}

void ZeroCpInFlightTracker::UnlinkSlotOrderLocked(std::uint32_t slot_idx) noexcept {
    SubmitSlot& s = submit_ring_[slot_idx];
    if (s.order_prev != kNullIdx) {
        submit_ring_[s.order_prev].order_next = s.order_next;
    } else if (oldest_slot_ == slot_idx) {
        oldest_slot_ = s.order_next;
    }
    if (s.order_next != kNullIdx) {
        submit_ring_[s.order_next].order_prev = s.order_prev;
    } else if (newest_slot_ == slot_idx) {
        newest_slot_ = s.order_prev;
    }
    s.order_prev = kNullIdx;
    s.order_next = kNullIdx;
}

void ZeroCpInFlightTracker::UnlinkSlotDecodedLocked(std::uint32_t slot_idx) noexcept {
    SubmitSlot& s = submit_ring_[slot_idx];
    if (!s.in_decoded_list) {
        return;
    }
    if (s.decoded_prev != kNullIdx) {
        submit_ring_[s.decoded_prev].decoded_next = s.decoded_next;
    } else if (decoded_head_ == slot_idx) {
        decoded_head_ = s.decoded_next;
    }
    if (s.decoded_next != kNullIdx) {
        submit_ring_[s.decoded_next].decoded_prev = s.decoded_prev;
    } else if (decoded_tail_ == slot_idx) {
        decoded_tail_ = s.decoded_prev;
    }
    s.decoded_prev = kNullIdx;
    s.decoded_next = kNullIdx;
    s.in_decoded_list = false;
}

void ZeroCpInFlightTracker::LinkSlotDecodedTailLocked(std::uint32_t slot_idx) noexcept {
    SubmitSlot& s = submit_ring_[slot_idx];
    if (s.in_decoded_list) {
        return;
    }
    s.in_decoded_list = true;
    s.decoded_prev = decoded_tail_;
    s.decoded_next = kNullIdx;
    if (decoded_tail_ != kNullIdx) {
        submit_ring_[decoded_tail_].decoded_next = slot_idx;
    } else {
        decoded_head_ = slot_idx;
    }
    decoded_tail_ = slot_idx;
}

void ZeroCpInFlightTracker::EraseSlotTableEntryLocked(std::uint32_t slot_idx) noexcept {
    SubmitSlot& target = submit_ring_[slot_idx];
    NoteSlotStateDeltaLocked(target, -1);
    UnlinkSlotDecodedLocked(slot_idx);
    UnlinkSlotOrderLocked(slot_idx);
    target = SubmitSlot{};
    if (active_submit_count_ > 0u) {
        --active_submit_count_;
    }

    // Knuth Algorithm R backward-shift deletion (zero tombstones, O(1)):
    std::uint32_t i = slot_idx;
    std::uint32_t j = i;
    for (;;) {
        j = (j + 1u) & submit_ring_mask_;
        if (!submit_ring_[j].occupied) {
            break;
        }
        const std::uint32_t k =
            static_cast<std::uint32_t>(submit_ring_[j].submit_stamp) & submit_ring_mask_;
        const bool should_move = (i <= j) ? (k <= i || k > j) : (k <= i && k > j);
        if (should_move) {
            MoveSubmitSlotLocked(j, i);
            i = j;
            submit_ring_[i] = SubmitSlot{};
        }
    }
}

void ZeroCpInFlightTracker::RetireSlotEntriesLocked(SubmitSlot& s) noexcept {
    std::uint32_t cur = s.first_entry;
    while (cur != kNullIdx) {
        Entry& e = entry_ring_[cur];
        const std::uint32_t next = e.next_in_submit;
        e.next_in_submit = kNullIdx;
        if (e.live) {
            e.live = false;
            e.staged.clear();
            if (e.is_asc && ring_asc_live_entries_ > 0u) {
                --ring_asc_live_entries_;
            }
            if (live_entry_count_ > 0u) {
                --live_entry_count_;
            }
        }
        cur = next;
    }
    s.first_entry = kNullIdx;
    s.last_entry = kNullIdx;
}

void ZeroCpInFlightTracker::AdvanceEntryTailLocked() noexcept {
    while (entry_tail_ < entry_head_) {
        Entry& front = entry_ring_[static_cast<std::uint32_t>(entry_tail_) & entry_ring_mask_];
        if (front.live) {
            break;
        }
        front.staged.clear();
        ++entry_tail_;
    }
}

void ZeroCpInFlightTracker::CompactEntryRingLocked() noexcept {
    std::size_t new_cap = entry_ring_.size();
    const std::size_t needed = std::bit_ceil(std::max<std::size_t>(32u, std::max(max_entries_, live_entry_count_) * 2u));
    if (new_cap < needed) {
        new_cap = needed;
    }
    std::vector<Entry> compacted(new_cap);
    std::uint32_t cur_slot = oldest_slot_;
    while (cur_slot != kNullIdx) {
        submit_ring_[cur_slot].first_entry = kNullIdx;
        submit_ring_[cur_slot].last_entry = kNullIdx;
        cur_slot = submit_ring_[cur_slot].order_next;
    }
    std::uint64_t new_head = 0ull;
    std::size_t new_asc = 0u;
    for (std::uint64_t pos = entry_tail_; pos < entry_head_; ++pos) {
        Entry& old_e = entry_ring_[static_cast<std::uint32_t>(pos) & entry_ring_mask_];
        if (!old_e.live) {
            continue;
        }
        const auto dst_idx = static_cast<std::uint32_t>(new_head);
        old_e.next_in_submit = kNullIdx;
        if (old_e.is_asc) {
            ++new_asc;
        }
        const std::uint32_t owner_idx = FindSlotIdxLocked(old_e.submit_stamp);
        if (owner_idx != kNullIdx) {
            SubmitSlot& sub = submit_ring_[owner_idx];
            if (sub.last_entry != kNullIdx) {
                compacted[sub.last_entry].next_in_submit = dst_idx;
            } else {
                sub.first_entry = dst_idx;
            }
            sub.last_entry = dst_idx;
        } else {
            has_orphaned_entries_ = true;
        }
        compacted[dst_idx] = std::move(old_e);
        ++new_head;
    }
    entry_ring_.swap(compacted);
    entry_ring_mask_ = static_cast<std::uint32_t>(new_cap - 1u);
    entry_tail_ = 0ull;
    entry_head_ = new_head;
    live_entry_count_ = static_cast<std::size_t>(new_head);
    ring_asc_live_entries_ = new_asc;
}

void ZeroCpInFlightTracker::PruneOrphanedRingEntriesLocked() noexcept {
    if (!has_orphaned_entries_) {
        return;
    }
    bool still_orphaned = false;
    for (std::uint64_t pos = entry_tail_; pos < entry_head_; ++pos) {
        Entry& e = entry_ring_[static_cast<std::uint32_t>(pos) & entry_ring_mask_];
        if (!e.live) {
            continue;
        }
        if (FindSlotIdxLocked(e.submit_stamp) != kNullIdx) {
            continue;
        }
        if (e.submit_stamp <= retired_stamp_ ||
            (e.decode_seq != ~0ull && e.decode_seq <= retired_decode_seq_)) {
            e.live = false;
            e.staged.clear();
            if (e.is_asc && ring_asc_live_entries_ > 0u) {
                --ring_asc_live_entries_;
            }
            if (live_entry_count_ > 0u) {
                --live_entry_count_;
            }
        } else {
            still_orphaned = true;
        }
    }
    has_orphaned_entries_ = still_orphaned;
    AdvanceEntryTailLocked();
}

ZeroCpInFlightTracker::SubmitSlot* ZeroCpInFlightTracker::GetOrCreateSlotLocked(
    std::uint64_t submit_stamp, bool is_asc, std::uint32_t* out_idx) noexcept {
    if (submit_ring_.empty()) {
        InitRingLocked();
    }
    const std::uint32_t existing_idx = FindSlotIdxLocked(submit_stamp);
    if (existing_idx != kNullIdx) {
        SubmitSlot& s = submit_ring_[existing_idx];
        if (is_asc && !s.is_asc) {
            NoteSlotStateDeltaLocked(s, -1);
            s.is_asc = true;
            NoteSlotStateDeltaLocked(s, +1);
        }
        if (out_idx != nullptr) {
            *out_idx = existing_idx;
        }
        return &s;
    }

    if (IsStampEvictedUndecodedLocked(submit_stamp)) {
        if (out_idx != nullptr) {
            *out_idx = kNullIdx;
        }
        return nullptr;
    }

    if (active_submit_count_ >= max_active_submits_) {
        if (oldest_slot_ != kNullIdx &&
            submit_stamp < submit_ring_[oldest_slot_].submit_stamp) {
            ++submit_overflow_events_;
            g_tracker_submit_overflows.fetch_add(1, std::memory_order_relaxed);
            MarkStampEvictedUndecodedLocked(submit_stamp);
            if (out_idx != nullptr) {
                *out_idx = kNullIdx;
            }
            return nullptr;
        }
        if (oldest_slot_ != kNullIdx) {
            ++submit_overflow_events_;
            g_tracker_submit_overflows.fetch_add(1, std::memory_order_relaxed);
            const std::uint32_t victim_idx = oldest_slot_;
            SubmitSlot& victim = submit_ring_[victim_idx];
            if (victim.first_entry != kNullIdx) {
                has_orphaned_entries_ = true;
                if (victim.decode_seq != ~0ull) {
                    std::uint32_t cur = victim.first_entry;
                    while (cur != kNullIdx) {
                        entry_ring_[cur].decode_seq = victim.decode_seq;
                        cur = entry_ring_[cur].next_in_submit;
                    }
                }
            }
            if (victim.decode_seq == ~0ull) {
                MarkStampEvictedUndecodedLocked(victim.submit_stamp);
            } else if (victim.decode_seq > retired_decode_seq_) {
                max_evicted_decode_seq_ = std::max(max_evicted_decode_seq_, victim.decode_seq);
                max_evicted_decoded_stamp_ =
                    std::max(max_evicted_decoded_stamp_, victim.submit_stamp);
            }
            EraseSlotTableEntryLocked(victim_idx);
        }
    }

    std::uint32_t ins_idx = static_cast<std::uint32_t>(submit_stamp) & submit_ring_mask_;
    while (submit_ring_[ins_idx].occupied) {
        ins_idx = (ins_idx + 1u) & submit_ring_mask_;
    }

    SubmitSlot& slot = submit_ring_[ins_idx];
    slot = SubmitSlot{};
    slot.submit_stamp = submit_stamp;
    slot.occupied = true;
    slot.is_asc = is_asc;
    ++active_submit_count_;

    // Link into stamp-ascending doubly linked list (99.999% O(1) tail append):
    if (newest_slot_ == kNullIdx) {
        oldest_slot_ = ins_idx;
        newest_slot_ = ins_idx;
    } else if (submit_stamp > submit_ring_[newest_slot_].submit_stamp) {
        slot.order_prev = newest_slot_;
        submit_ring_[newest_slot_].order_next = ins_idx;
        newest_slot_ = ins_idx;
    } else {
        std::uint32_t cur = newest_slot_;
        while (cur != kNullIdx && submit_ring_[cur].submit_stamp > submit_stamp) {
            cur = submit_ring_[cur].order_prev;
        }
        if (cur == kNullIdx) {
            slot.order_next = oldest_slot_;
            submit_ring_[oldest_slot_].order_prev = ins_idx;
            oldest_slot_ = ins_idx;
        } else {
            const std::uint32_t nxt = submit_ring_[cur].order_next;
            slot.order_prev = cur;
            slot.order_next = nxt;
            submit_ring_[cur].order_next = ins_idx;
            if (nxt != kNullIdx) {
                submit_ring_[nxt].order_prev = ins_idx;
            } else {
                newest_slot_ = ins_idx;
            }
        }
    }

    NoteSlotStateDeltaLocked(slot, +1);
    if (out_idx != nullptr) {
        *out_idx = ins_idx;
    }
    return &slot;
}

void ZeroCpInFlightTracker::AppendRingEntryLocked(Entry&& e, bool is_asc) noexcept {
    if (e.bytes == 0u || e.submit_stamp <= retired_stamp_) {
        return;
    }
    e.is_asc = is_asc;
    e.live = true;
    e.next_in_submit = kNullIdx;

    std::uint32_t sub_idx = kNullIdx;
    SubmitSlot* sub = GetOrCreateSlotLocked(e.submit_stamp, is_asc, &sub_idx);
    if (sub != nullptr) {
        sub->has_writes = true;
    }

    AdvanceEntryTailLocked();
    if (live_entry_count_ >= max_entries_ && entry_tail_ < entry_head_) {
        const auto ev_phys = static_cast<std::uint32_t>(entry_tail_) & entry_ring_mask_;
        const std::uint64_t oldest_stamp = entry_ring_[ev_phys].submit_stamp;
        std::uint32_t old_sub_idx = kNullIdx;
        (void)GetOrCreateSlotLocked(oldest_stamp, false, &old_sub_idx);
        sub_idx = FindSlotIdxLocked(e.submit_stamp);
        if (old_sub_idx != kNullIdx) {
            SubmitSlot& os = submit_ring_[old_sub_idx];
            if (os.first_entry == ev_phys) {
                os.first_entry = entry_ring_[ev_phys].next_in_submit;
                if (os.first_entry == kNullIdx) {
                    os.last_entry = kNullIdx;
                }
            }
            if (!os.evicted_writes) {
                NoteSlotStateDeltaLocked(os, -1);
                os.evicted_writes = true;
                NoteSlotStateDeltaLocked(os, +1);
            }
        } else {
            evicted_entries_until_drain_ = true;
        }
        Entry& victim = entry_ring_[ev_phys];
        if (victim.live) {
            victim.live = false;
            victim.next_in_submit = kNullIdx;
            victim.staged.clear();
            if (victim.is_asc && ring_asc_live_entries_ > 0u) {
                --ring_asc_live_entries_;
            }
            if (live_entry_count_ > 0u) {
                --live_entry_count_;
            }
        }
        ++entry_tail_;
        AdvanceEntryTailLocked();
    }

    if ((entry_head_ - entry_tail_) >= entry_ring_.size()) {
        CompactEntryRingLocked();
        sub_idx = FindSlotIdxLocked(e.submit_stamp);
    }

    e.order_seq = ++next_order_seq_;
    const auto dst_phys = static_cast<std::uint32_t>(entry_head_) & entry_ring_mask_;
    if (sub_idx != kNullIdx) {
        SubmitSlot& s = submit_ring_[sub_idx];
        if (s.last_entry != kNullIdx) {
            entry_ring_[s.last_entry].next_in_submit = dst_phys;
        } else {
            s.first_entry = dst_phys;
        }
        s.last_entry = dst_phys;
    } else {
        has_orphaned_entries_ = true;
    }
    if (e.is_asc) {
        ++ring_asc_live_entries_;
    }
    entry_ring_[dst_phys] = std::move(e);
    ++entry_head_;
    ++live_entry_count_;
}

void ZeroCpInFlightTracker::SetMaxEntries(std::size_t max_entries) noexcept {
    std::scoped_lock lk{mutex_};
    max_entries_ = std::max<std::size_t>(16u, max_entries);
    if (use_ring_) {
        if (live_entry_count_ == 0u) {
            const std::size_t ent_cap =
                std::bit_ceil(std::max<std::size_t>(32u, max_entries_ * 2u));
            entry_ring_.assign(ent_cap, Entry{});
            entry_ring_mask_ = static_cast<std::uint32_t>(ent_cap - 1u);
            entry_tail_ = 0ull;
            entry_head_ = 0ull;
            ring_asc_live_entries_ = 0u;
        } else {
            CompactEntryRingLocked();
        }
    }
}

void ZeroCpInFlightTracker::SetMaxActiveSubmitsForTest(std::size_t max_active_submits) noexcept {
    std::scoped_lock lk{mutex_};
    max_active_submits_ = max_active_submits > 0u ? max_active_submits : 1u;
    if (use_ring_ && active_submit_count_ == 0u && live_entry_count_ == 0u) {
        InitRingLocked();
    }
}

std::size_t ZeroCpInFlightTracker::PendingCount() const noexcept {
    std::scoped_lock lk{mutex_};
    return use_ring_ ? live_entry_count_ : entries_.size();
}

std::uint64_t ZeroCpInFlightTracker::RetiredStamp() const noexcept {
    std::scoped_lock lk{mutex_};
    return retired_stamp_;
}

std::uint64_t ZeroCpInFlightTracker::SubmitOverflowCount() const noexcept {
    std::scoped_lock lk{mutex_};
    return submit_overflow_events_;
}

void ZeroCpInFlightTracker::Clear() noexcept {
    std::scoped_lock lk{mutex_};
    use_ring_ = TrackerRingEnabled();
    entries_.clear();
    active_submits_.clear();
    evicted_undecoded_bits_.clear();
    retired_stamp_ = 0;
    max_decoded_retired_stamp_ = 0;
    next_decode_seq_ = 0;
    retired_decode_seq_ = 0;
    next_order_seq_ = 0;
    evicted_undecoded_submits_ = 0;
    evicted_bitmap_base_stamp_ = 0;
    max_evicted_stamp_ = 0;
    max_evicted_decode_seq_ = 0;
    max_evicted_decoded_stamp_ = 0;
    submit_overflow_events_ = 0;
    evicted_entries_until_drain_ = false;
    sticky_unbounded_eviction_ = false;
    has_orphaned_entries_ = false;
    if (use_ring_) {
        InitRingLocked();
    } else {
        submit_ring_.clear();
        entry_ring_.clear();
        active_submit_count_ = 0u;
        live_entry_count_ = 0u;
    }
}

std::uint64_t ZeroCpInFlightTracker::AllocateAndReserveStamp(
    std::atomic<std::uint64_t>& stamp_counter, bool is_asc) noexcept {
    std::scoped_lock lk{mutex_};
    const std::uint64_t stamp = stamp_counter.fetch_add(1, std::memory_order_acq_rel) + 1u;
    if (stamp > retired_stamp_) {
        if (use_ring_) {
            (void)GetOrCreateSlotLocked(stamp, is_asc);
        } else {
            (void)GetOrCreateSubmitLocked(stamp, is_asc);
        }
    }
    return stamp;
}

void ZeroCpInFlightTracker::ReserveSubmission(std::uint64_t submit_stamp, bool is_asc) noexcept {
    std::scoped_lock lk{mutex_};
    if (submit_stamp > retired_stamp_) {
        if (use_ring_) {
            (void)GetOrCreateSlotLocked(submit_stamp, is_asc);
        } else {
            (void)GetOrCreateSubmitLocked(submit_stamp, is_asc);
        }
    }
}

void ZeroCpInFlightTracker::MarkExistingRecordedLocked(std::uint64_t submit_stamp) noexcept {
    if (use_ring_) {
        const std::uint32_t idx = FindSlotIdxLocked(submit_stamp);
        if (idx != kNullIdx) {
            SubmitSlot& sub = submit_ring_[idx];
            if (!sub.recorded) {
                NoteSlotStateDeltaLocked(sub, -1);
                sub.recorded = true;
                NoteSlotStateDeltaLocked(sub, +1);
            }
        }
        return;
    }
    for (ActiveSubmit& sub : active_submits_) {
        if (sub.submit_stamp == submit_stamp) {
            sub.recorded = true;
            break;
        }
    }
}

void ZeroCpInFlightTracker::MarkStampEvictedUndecodedLocked(std::uint64_t stamp) noexcept {
    if (stamp <= retired_stamp_) {
        return;
    }
    if (evicted_undecoded_submits_ == 0u && evicted_undecoded_bits_.empty()) {
        evicted_bitmap_base_stamp_ = std::min(retired_stamp_ + 1u, stamp);
    } else if (stamp < evicted_bitmap_base_stamp_) {
        const std::uint64_t shift_bits = evicted_bitmap_base_stamp_ - stamp;
        if (shift_bits >= kMaxEvictedBitmapBits ||
            (evicted_undecoded_bits_.size() * 64u + shift_bits) > kMaxEvictedBitmapBits) {
            sticky_unbounded_eviction_ = true;
            return;
        }
        const std::size_t word_shift = static_cast<std::size_t>(shift_bits >> 6);
        const std::uint32_t bit_shift = static_cast<std::uint32_t>(shift_bits & 63u);
        const std::size_t old_words = evicted_undecoded_bits_.size();
        evicted_undecoded_bits_.resize(old_words + word_shift + (bit_shift != 0u ? 1u : 0u), 0ull);
        for (std::size_t i = old_words; i-- > 0u;) {
            const std::uint64_t v = evicted_undecoded_bits_[i];
            evicted_undecoded_bits_[i] = 0ull;
            evicted_undecoded_bits_[i + word_shift] |= (v << bit_shift);
            if (bit_shift != 0u) {
                evicted_undecoded_bits_[i + word_shift + 1u] |= (v >> (64u - bit_shift));
            }
        }
        evicted_bitmap_base_stamp_ = stamp;
    }
    const std::uint64_t bit_idx = stamp - evicted_bitmap_base_stamp_;
    if (bit_idx >= kMaxEvictedBitmapBits) {
        sticky_unbounded_eviction_ = true;
        return;
    }
    const std::size_t word_idx = static_cast<std::size_t>(bit_idx >> 6);
    const std::uint64_t mask = 1ull << (bit_idx & 63u);
    if (word_idx >= evicted_undecoded_bits_.size()) {
        evicted_undecoded_bits_.resize(word_idx + 1u, 0ull);
    }
    if ((evicted_undecoded_bits_[word_idx] & mask) == 0ull) {
        evicted_undecoded_bits_[word_idx] |= mask;
        ++evicted_undecoded_submits_;
        max_evicted_stamp_ = std::max(max_evicted_stamp_, stamp);
    }
}

bool ZeroCpInFlightTracker::IsStampEvictedUndecodedLocked(std::uint64_t stamp) const noexcept {
    if (evicted_undecoded_submits_ == 0u || stamp < evicted_bitmap_base_stamp_) {
        return false;
    }
    const std::uint64_t bit_idx = stamp - evicted_bitmap_base_stamp_;
    const std::size_t word_idx = static_cast<std::size_t>(bit_idx >> 6);
    if (word_idx >= evicted_undecoded_bits_.size()) {
        return false;
    }
    return (evicted_undecoded_bits_[word_idx] & (1ull << (bit_idx & 63u))) != 0ull;
}

bool ZeroCpInFlightTracker::ClearStampEvictedUndecodedLocked(std::uint64_t stamp) noexcept {
    if (!IsStampEvictedUndecodedLocked(stamp)) {
        return false;
    }
    const std::uint64_t bit_idx = stamp - evicted_bitmap_base_stamp_;
    evicted_undecoded_bits_[static_cast<std::size_t>(bit_idx >> 6)] &=
        ~(1ull << (bit_idx & 63u));
    --evicted_undecoded_submits_;
    return true;
}

ZeroCpInFlightTracker::ActiveSubmit* ZeroCpInFlightTracker::GetOrCreateSubmitLocked(
    std::uint64_t submit_stamp, bool is_asc) noexcept {
    const auto evict_oldest_if_full = [&]() noexcept {
        if (active_submits_.size() >= max_active_submits_) {
            ++submit_overflow_events_;
            g_tracker_submit_overflows.fetch_add(1, std::memory_order_relaxed);
            const ActiveSubmit& victim = active_submits_.front();
            if (victim.decode_seq == ~0ull) {
                MarkStampEvictedUndecodedLocked(victim.submit_stamp);
            } else if (victim.decode_seq > retired_decode_seq_) {
                max_evicted_decode_seq_ = std::max(max_evicted_decode_seq_, victim.decode_seq);
                max_evicted_decoded_stamp_ =
                    std::max(max_evicted_decoded_stamp_, victim.submit_stamp);
            }
            active_submits_.pop_front();
        }
    };
    for (auto it = active_submits_.rbegin(); it != active_submits_.rend(); ++it) {
        if (it->submit_stamp == submit_stamp) {
            if (is_asc) {
                it->is_asc = true;
            }
            return &(*it);
        }
        if (it->submit_stamp < submit_stamp) {
            if (IsStampEvictedUndecodedLocked(submit_stamp)) {
                return nullptr;
            }
            const std::size_t idx =
                static_cast<std::size_t>(std::distance(active_submits_.begin(), it.base()));
            bool popped_front = false;
            if (active_submits_.size() >= max_active_submits_) {
                evict_oldest_if_full();
                popped_front = true;
            }
            const std::size_t ins_idx = (popped_front && idx > 0u) ? (idx - 1u) : idx;
            auto inserted = active_submits_.insert(
                active_submits_.begin() + static_cast<std::ptrdiff_t>(ins_idx),
                ActiveSubmit{
                    .submit_stamp = submit_stamp,
                    .is_asc = is_asc,
                });
            return &(*inserted);
        }
    }
    if (IsStampEvictedUndecodedLocked(submit_stamp)) {
        return nullptr;
    }
    if (active_submits_.size() >= max_active_submits_) {
        ++submit_overflow_events_;
        g_tracker_submit_overflows.fetch_add(1, std::memory_order_relaxed);
        MarkStampEvictedUndecodedLocked(submit_stamp);
        return nullptr;
    }
    active_submits_.push_front(ActiveSubmit{
        .submit_stamp = submit_stamp,
        .is_asc = is_asc,
    });
    return &active_submits_.front();
}

bool ZeroCpInFlightTracker::HasUnretiredEvictedSubmitsLocked() const noexcept {
    return sticky_unbounded_eviction_ || evicted_undecoded_submits_ != 0u ||
           retired_decode_seq_ < max_evicted_decode_seq_;
}

bool ZeroCpInFlightTracker::HasEvictedUnretiredLocked() const noexcept {
    if (HasUnretiredEvictedSubmitsLocked() || evicted_entries_until_drain_) {
        return true;
    }
    if (use_ring_) {
        return ring_evicted_write_submits_ != 0u;
    }
    for (const ActiveSubmit& sub : active_submits_) {
        if (sub.evicted_writes) {
            return true;
        }
    }
    return false;
}

void ZeroCpInFlightTracker::AppendEntryLocked(Entry&& e, bool is_asc) noexcept {
    if (use_ring_) {
        AppendRingEntryLocked(std::move(e), is_asc);
        return;
    }
    if (e.bytes == 0u || e.submit_stamp <= retired_stamp_) {
        return;
    }
    e.is_asc = is_asc;
    if (ActiveSubmit* sub = GetOrCreateSubmitLocked(e.submit_stamp, is_asc)) {
        sub->has_writes = true;
    }
    if (entries_.size() >= max_entries_) {
        const Entry& oldest = entries_.front();
        if (ActiveSubmit* old_sub = GetOrCreateSubmitLocked(oldest.submit_stamp)) {
            old_sub->evicted_writes = true;
        } else {
            evicted_entries_until_drain_ = true;
        }
        entries_.pop_front();
    }
    e.order_seq = ++next_order_seq_;
    entries_.push_back(std::move(e));
}

void ZeroCpInFlightTracker::CommitPlanWrites(std::uint64_t submit_stamp,
                                             const AssembledSubmissionPlan& plan) noexcept {
    if (plan.exported_writes.empty() && !plan.has_compute_dispatch) {
        std::scoped_lock lk{mutex_};
        MarkExistingRecordedLocked(submit_stamp);
        return;
    }
    std::scoped_lock lk{mutex_};
    if (submit_stamp <= retired_stamp_) {
        return;
    }
    if (use_ring_) {
        std::uint32_t sub_idx = kNullIdx;
        SubmitSlot* sub = GetOrCreateSlotLocked(submit_stamp, false, &sub_idx);
        if (sub != nullptr && !sub->recorded) {
            NoteSlotStateDeltaLocked(*sub, -1);
            sub->recorded = true;
            NoteSlotStateDeltaLocked(*sub, +1);
        }
        bool noted_compute_barrier = false;
        for (const ExportedMemWrite& ew : plan.exported_writes) {
            if (ew.kind == ExportedMemWrite::Kind::ComputeDispatchBarrier) {
                sub_idx = FindSlotIdxLocked(submit_stamp);
                if (sub_idx != kNullIdx) {
                    SubmitSlot& s = submit_ring_[sub_idx];
                    NoteSlotStateDeltaLocked(s, -1);
                    s.has_compute = true;
                    s.last_compute_order_seq = ++next_order_seq_;
                    NoteSlotStateDeltaLocked(s, +1);
                }
                noted_compute_barrier = true;
                continue;
            }
            Entry e{
                .kind = ew.kind,
                .inline_bytes = ew.inline_bytes,
                .bytes = ew.bytes,
                .submit_stamp = submit_stamp,
                .addr = ew.addr,
                .imm = ew.imm,
            };
            if (ew.kind == ExportedMemWrite::Kind::KnownGfxOrdered && ew.inline_bytes == 0u) {
                const auto off = static_cast<std::size_t>(ew.imm);
                if (off + ew.bytes <= plan.exported_write_bytes.size()) {
                    e.staged.assign(
                        plan.exported_write_bytes.begin() + static_cast<std::ptrdiff_t>(off),
                        plan.exported_write_bytes.begin() +
                            static_cast<std::ptrdiff_t>(off + ew.bytes));
                } else {
                    e.kind = ExportedMemWrite::Kind::UnknownGpuWrite;
                }
            }
            AppendRingEntryLocked(std::move(e), false);
        }
        if (plan.has_compute_dispatch && !noted_compute_barrier) {
            sub_idx = FindSlotIdxLocked(submit_stamp);
            if (sub_idx != kNullIdx) {
                SubmitSlot& s = submit_ring_[sub_idx];
                NoteSlotStateDeltaLocked(s, -1);
                s.has_compute = true;
                s.last_compute_order_seq = ++next_order_seq_;
                NoteSlotStateDeltaLocked(s, +1);
            }
        }
        return;
    }

    ActiveSubmit* const sub = GetOrCreateSubmitLocked(submit_stamp, false);
    if (sub != nullptr) {
        sub->recorded = true;
    }
    bool noted_compute_barrier = false;
    for (const ExportedMemWrite& ew : plan.exported_writes) {
        if (ew.kind == ExportedMemWrite::Kind::ComputeDispatchBarrier) {
            if (sub != nullptr) {
                sub->has_compute = true;
                sub->last_compute_order_seq = ++next_order_seq_;
            }
            noted_compute_barrier = true;
            continue;
        }
        Entry e{
            .kind = ew.kind,
            .inline_bytes = ew.inline_bytes,
            .bytes = ew.bytes,
            .submit_stamp = submit_stamp,
            .addr = ew.addr,
            .imm = ew.imm,
        };
        if (ew.kind == ExportedMemWrite::Kind::KnownGfxOrdered && ew.inline_bytes == 0u) {
            const auto off = static_cast<std::size_t>(ew.imm);
            if (off + ew.bytes <= plan.exported_write_bytes.size()) {
                e.staged.assign(plan.exported_write_bytes.begin() + static_cast<std::ptrdiff_t>(off),
                                plan.exported_write_bytes.begin() +
                                    static_cast<std::ptrdiff_t>(off + ew.bytes));
            } else {
                e.kind = ExportedMemWrite::Kind::UnknownGpuWrite;
            }
        }
        AppendEntryLocked(std::move(e), false);
    }
    if (plan.has_compute_dispatch && !noted_compute_barrier && sub != nullptr) {
        sub->has_compute = true;
        sub->last_compute_order_seq = ++next_order_seq_;
    }
}

bool ZeroCpInFlightTracker::RecordFallbackGfxSubmission(
    std::uint64_t submit_stamp,
    std::span<const std::uint32_t> dcb_words,
    std::span<const std::uint32_t> ccb_words,
    ZeroCpCeState& inout_ce,
    std::uint32_t& inout_vgt_dma_base_hi,
    std::uint32_t& inout_cp_strmout_cntl,
    bool& inout_predication_active,
    std::uint32_t num_counter_pairs,
    std::uint8_t max_guest_va_bits,
    std::uint64_t min_mapped_guest_va,
    bool cond_exec_legacy,
    GuestMemoryCallbacks mem_cb) noexcept {
    const std::uint8_t va_bits =
        (max_guest_va_bits > 0u && max_guest_va_bits < 64u) ? max_guest_va_bits : 48u;
    const std::uint32_t pairs = num_counter_pairs != 0u ? num_counter_pairs : 8u;
    std::vector<FallbackMemWrite> collected;

    bool ccb_exact = true;
    if (!ccb_words.empty()) {
        std::vector<std::vector<std::uint32_t>> ccb_ib_storage;
        std::array<CcbFrame, kMaxIbConstDepth> cstack{};
        int ctop = 0;
        cstack[0] = {ccb_words.data(), ccb_words.data(), ccb_words.data() + ccb_words.size()};
        std::uint32_t csteps = 0;
        constexpr std::uint32_t kMaxSteps = 1u << 18;
        while (ctop >= 0 && ++csteps <= kMaxSteps) {
            CcbFrame& f = cstack[static_cast<std::size_t>(ctop)];
            if (f.at >= f.end) {
                --ctop;
                continue;
            }
            const std::uint32_t hdr = *f.at;
            if ((hdr >> 30) == 2u) {
                ++f.at;
                continue;
            }
            if ((hdr >> 30) != 3u) {
                ccb_exact = false;
                break;
            }
            const Header h{hdr};
            const std::uint32_t bw = h.BodyWords();
            if (f.at + 1u + bw > f.end) {
                ccb_exact = false;
                break;
            }
            const std::uint32_t* b = f.at + 1u;
            switch (h.Opcode()) {
            case Op::SetBase:
                if (bw >= 3u && (b[0] & 0xFu) == 2u) {
                    inout_ce.ce_dst_base = ReadAddr64(b[1], b[2], 16u, ~0x3u);
                }
                break;
            case Op::WriteConstRam:
                if (bw >= 2u) {
                    const std::uint32_t off = b[0] & 0xFFFFu;
                    const std::uint32_t bytes = (bw - 1u) * 4u;
                    if (std::size_t(off) + bytes <= ZeroCpCeState::kConstRamBytes) {
                        std::memcpy(inout_ce.constant_ram.data() + off, b + 1u, bytes);
                    }
                }
                break;
            case Op::DumpConstRam:
            case Op::DumpConstRamOffset: {
                const bool by_off = (h.Opcode() == Op::DumpConstRamOffset);
                if (bw >= (by_off ? 3u : 4u)) {
                    const std::uint32_t bytes = (b[1] & 0x7FFFu) * 4u;
                    const std::uint64_t dst =
                        by_off ? (inout_ce.ce_dst_base + std::uint64_t(b[2]))
                               : ReadAddr64(b[2], b[3], 16u, ~0u);
                    if (bytes != 0u) {
                        collected.push_back(FallbackMemWrite{
                            .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                            .bytes = bytes,
                            .addr = dst,
                        });
                    }
                }
                break;
            }
            case Op::IndirectBufferConst:
                if (bw >= 3u && (b[0] & 0x3u) == 0u) {
                    const std::uint64_t ib_addr = ReadAddr64(b[0], b[1], 16u, ~0x3u);
                    const std::uint32_t ib_dw = b[2] & 0xFFFFFu;
                    const std::size_t ib_bytes = std::size_t(ib_dw) * sizeof(std::uint32_t);
                    bool local_ccb_overlap = false;
                    for (const FallbackMemWrite& fw : collected) {
                        if (fw.bytes != 0u && ib_addr < fw.addr + fw.bytes &&
                            fw.addr < ib_addr + ib_bytes) {
                            local_ccb_overlap = true;
                            break;
                        }
                    }
                    const bool chain = ((b[2] >> 20) & 1u) != 0u;
                    const std::uint32_t* ptr = nullptr;
                    if (!local_ccb_overlap &&
                        SafeSnapshotGuestDwords(ib_addr, ib_dw, va_bits, min_mapped_guest_va,
                                                mem_cb, ccb_ib_storage, ptr, this, true)) {
                        if (chain) {
                            f = {ptr, ptr, ptr + ib_dw};
                            continue;
                        }
                        if (static_cast<std::uint32_t>(ctop + 1) < kMaxIbConstDepth) {
                            f.at += 1u + bw;
                            ++ctop;
                            cstack[static_cast<std::size_t>(ctop)] = {ptr, ptr, ptr + ib_dw};
                            continue;
                        }
                    }
                }
                ccb_exact = false;
                break;
            default:
                break;
            }
            f.at += 1u + bw;
        }
    }

    bool saw_compute_dispatch = false;
    const bool rmw_exact = WalkFallbackDcbImpl(
        dcb_words, this, inout_vgt_dma_base_hi, inout_cp_strmout_cntl, inout_predication_active,
        pairs, va_bits, min_mapped_guest_va, cond_exec_legacy, mem_cb, collected,
        saw_compute_dispatch);

    const bool all_exact = rmw_exact && ccb_exact;
    if (collected.empty() && !saw_compute_dispatch && all_exact) {
        std::scoped_lock lk{mutex_};
        MarkExistingRecordedLocked(submit_stamp);
        return true;
    }
    std::scoped_lock lk{mutex_};
    if (submit_stamp <= retired_stamp_) {
        return all_exact;
    }
    if (use_ring_) {
        std::uint32_t sub_idx = kNullIdx;
        SubmitSlot* sub = GetOrCreateSlotLocked(submit_stamp, false, &sub_idx);
        if (sub != nullptr) {
            NoteSlotStateDeltaLocked(*sub, -1);
            sub->recorded = true;
            if (!ccb_exact) {
                sub->evicted_writes = true;
            }
            NoteSlotStateDeltaLocked(*sub, +1);
        }
        bool noted_compute_barrier = false;
        for (FallbackMemWrite& fw : collected) {
            if (fw.kind == ExportedMemWrite::Kind::ComputeDispatchBarrier) {
                sub_idx = FindSlotIdxLocked(submit_stamp);
                if (sub_idx != kNullIdx) {
                    SubmitSlot& s = submit_ring_[sub_idx];
                    NoteSlotStateDeltaLocked(s, -1);
                    s.has_compute = true;
                    s.last_compute_order_seq = ++next_order_seq_;
                    NoteSlotStateDeltaLocked(s, +1);
                }
                noted_compute_barrier = true;
                continue;
            }
            Entry e{
                .kind = fw.kind,
                .inline_bytes = fw.inline_bytes,
                .bytes = fw.bytes,
                .submit_stamp = submit_stamp,
                .addr = fw.addr,
                .imm = fw.imm,
                .staged = std::move(fw.staged),
            };
            AppendRingEntryLocked(std::move(e), false);
        }
        if (saw_compute_dispatch && !noted_compute_barrier) {
            sub_idx = FindSlotIdxLocked(submit_stamp);
            if (sub_idx != kNullIdx) {
                SubmitSlot& s = submit_ring_[sub_idx];
                NoteSlotStateDeltaLocked(s, -1);
                s.has_compute = true;
                s.last_compute_order_seq = ++next_order_seq_;
                NoteSlotStateDeltaLocked(s, +1);
            }
        }
        return all_exact;
    }

    ActiveSubmit* const sub = GetOrCreateSubmitLocked(submit_stamp, false);
    if (sub != nullptr) {
        sub->recorded = true;
        if (!ccb_exact) {
            sub->evicted_writes = true;
        }
    }
    bool noted_compute_barrier = false;
    for (FallbackMemWrite& fw : collected) {
        if (fw.kind == ExportedMemWrite::Kind::ComputeDispatchBarrier) {
            if (sub != nullptr) {
                sub->has_compute = true;
                sub->last_compute_order_seq = ++next_order_seq_;
            }
            noted_compute_barrier = true;
            continue;
        }
        Entry e{
            .kind = fw.kind,
            .inline_bytes = fw.inline_bytes,
            .bytes = fw.bytes,
            .submit_stamp = submit_stamp,
            .addr = fw.addr,
            .imm = fw.imm,
            .staged = std::move(fw.staged),
        };
        AppendEntryLocked(std::move(e), false);
    }
    if (saw_compute_dispatch && !noted_compute_barrier && sub != nullptr) {
        sub->has_compute = true;
        sub->last_compute_order_seq = ++next_order_seq_;
    }
    return all_exact;
}

void ZeroCpInFlightTracker::RecordComputeSubmission(std::uint64_t submit_stamp,
                                                    std::span<const std::uint32_t> acb_words,
                                                    std::uint8_t max_guest_va_bits,
                                                    std::uint64_t min_mapped_guest_va,
                                                    GuestMemoryCallbacks mem_cb) noexcept {
    if (acb_words.empty()) {
        std::scoped_lock lk{mutex_};
        MarkExistingRecordedLocked(submit_stamp);
        return;
    }
    const std::uint8_t va_bits =
        (max_guest_va_bits > 0u && max_guest_va_bits < 64u) ? max_guest_va_bits : 48u;
    std::vector<Entry> collected;
    std::vector<std::vector<std::uint32_t>> ib_storage;
    std::array<CcbFrame, kMaxDcbStackLevels> stack{};
    int top = 0;
    stack[0] = {acb_words.data(), acb_words.data(), acb_words.data() + acb_words.size()};
    std::uint32_t steps = 0;
    bool saw_acb_dispatch = false;
    while (top >= 0 && ++steps <= kMaxDcbPacketSteps) {
        CcbFrame& f = stack[static_cast<std::size_t>(top)];
        if (f.at >= f.end) {
            --top;
            continue;
        }
        const std::uint32_t wh = *f.at;
        if ((wh >> 30) == 2u) {
            ++f.at;
            continue;
        }
        if ((wh >> 30) != 3u) {
            break;
        }
        const Header h{wh};
        const std::uint32_t bw = h.BodyWords();
        if (f.at + 1u + bw > f.end) {
            break;
        }
        const std::uint32_t* b = f.at + 1u;
        const Op op = h.Opcode();
        switch (op) {
        case Op::ReleaseMem: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, b, bw, 0u, rec)) {
                const std::uint32_t dsel = RecFlags::EopDataSel(rec.flags);
                if (dsel != 0u) {
                    const std::uint32_t bytes =
                        dsel == 1u ? 4u : (dsel == 5u ? ((b[1] >> 16) & 0xFFu) * 4u : 8u);
                    if (bytes != 0u) {
                        collected.push_back(Entry{
                            .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                            .bytes = bytes,
                            .submit_stamp = submit_stamp,
                            .addr = rec.a0,
                        });
                    }
                }
            }
            break;
        }
        case Op::EventWriteEos: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, b, bw, 0u, rec)) {
                collected.push_back(Entry{
                    .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                    .bytes = 16u,
                    .submit_stamp = submit_stamp,
                    .addr = rec.a0,
                });
            }
            break;
        }
        case Op::WriteData:
            if (bw >= 4u) {
                const std::uint32_t dst_sel = (b[0] >> 8) & 0xFu;
                if (dst_sel == 2u || dst_sel == 5u) {
                    collected.push_back(Entry{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = (bw - 3u) * 4u,
                        .submit_stamp = submit_stamp,
                        .addr = ReadAddr64(b[1], b[2]),
                    });
                }
            }
            break;
        case Op::DmaData: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, b, bw, 0u, rec) && !RecFlags::DmaIsNoOp(rec.flags)) {
                const std::uint32_t dsel = rec.flags & 0xFu;
                if ((dsel == 0u || dsel == 3u || dsel == 5u) && rec.a2 != 0u) {
                    collected.push_back(Entry{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = rec.a2,
                        .submit_stamp = submit_stamp,
                        .addr = rec.a0,
                    });
                }
            }
            break;
        }
        case Op::CopyData: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, b, bw, 0u, rec)) {
                const std::uint32_t dsel = (rec.flags >> 8) & 0xFu;
                if ((dsel == 1u || dsel == 2u || dsel == 5u) && rec.a2 != 0u) {
                    collected.push_back(Entry{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = rec.a2,
                        .submit_stamp = submit_stamp,
                        .addr = rec.a0,
                    });
                }
            }
            break;
        }
        case Op::AcquireMem:
            if (bw >= 5u && b[1] != 0xFFFFFFFFu) {
                const std::uint64_t coher_base =
                    (std::uint64_t(b[4] & 0xFFu) << 40) | (std::uint64_t(b[3]) << 8);
                const std::uint64_t coher_size =
                    (std::uint64_t(b[2] & 0xFFu) << 40) | (std::uint64_t(b[1]) << 8);
                if (coher_base >= min_mapped_guest_va && coher_size != 0u &&
                    coher_size <= (1ull << 30)) {
                    collected.push_back(Entry{
                        .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                        .bytes = static_cast<std::uint32_t>(coher_size),
                        .submit_stamp = submit_stamp,
                        .addr = coher_base,
                    });
                }
            }
            break;
        case Op::MemSemaphore: {
            DcbNonDrawRecord rec{};
            if (DecodePm4NonDrawPacket(op, b, bw, 0u, rec) && (rec.flags & 0x7u) == 6u) {
                collected.push_back(Entry{
                    .kind = ExportedMemWrite::Kind::UnknownGpuWrite,
                    .bytes = 8u,
                    .submit_stamp = submit_stamp,
                    .addr = rec.a0,
                });
            }
            break;
        }
        case Op::DispatchDirect:
            if (bw >= 4u && (b[3] & 1u) != 0u) {
                saw_acb_dispatch = true;
            }
            break;
        case Op::DispatchIndirect:
            if (bw >= 2u) {
                saw_acb_dispatch = true;
            }
            break;
        case Op::IndirectBuffer:
            if (bw >= 3u) {
                const std::uint64_t ib_addr = ReadAddr64(b[0], b[1], 16u, ~0x3u);
                const std::uint32_t ib_dw = b[2] & 0xFFFFFu;
                const std::size_t ib_bytes = std::size_t(ib_dw) * sizeof(std::uint32_t);
                const bool chain = ((b[2] >> 20) & 1u) != 0u;
                bool local_acb_hazard = saw_acb_dispatch &&
                                        !IsNestedIbProvenReadOnly(ib_addr, ib_bytes, mem_cb);
                if (!local_acb_hazard && ib_bytes != 0u) {
                    for (const Entry& le : collected) {
                        if (le.bytes != 0u && ib_addr < le.addr + le.bytes &&
                            le.addr < ib_addr + ib_bytes) {
                            local_acb_hazard = true;
                            break;
                        }
                    }
                }
                const std::uint32_t* ptr = nullptr;
                if (!local_acb_hazard &&
                    SafeSnapshotGuestDwords(ib_addr, ib_dw, va_bits, min_mapped_guest_va, mem_cb,
                                            ib_storage, ptr, this, true, submit_stamp)) {
                    if (chain && top > 0) {
                        f = {ptr, ptr, ptr + ib_dw};
                        continue;
                    }
                    if (!chain && static_cast<std::uint32_t>(top + 1) < kMaxDcbStackLevels) {
                        f.at += 1u + bw;
                        ++top;
                        stack[static_cast<std::size_t>(top)] = {ptr, ptr, ptr + ib_dw};
                        continue;
                    }
                }
                saw_acb_dispatch = true;
            }
            break;
        default:
            break;
        }
        f.at += 1u + bw;
    }
    std::scoped_lock lk{mutex_};
    if (submit_stamp <= retired_stamp_) {
        return;
    }
    if (use_ring_) {
        std::uint32_t sub_idx = kNullIdx;
        SubmitSlot* sub = GetOrCreateSlotLocked(submit_stamp, true, &sub_idx);
        if (sub != nullptr && !sub->recorded) {
            NoteSlotStateDeltaLocked(*sub, -1);
            sub->recorded = true;
            NoteSlotStateDeltaLocked(*sub, +1);
        }
        for (Entry& e : collected) {
            AppendRingEntryLocked(std::move(e), true);
        }
        if (saw_acb_dispatch) {
            sub_idx = FindSlotIdxLocked(submit_stamp);
            if (sub_idx != kNullIdx) {
                SubmitSlot& s = submit_ring_[sub_idx];
                NoteSlotStateDeltaLocked(s, -1);
                s.has_compute = true;
                s.last_compute_order_seq = ++next_order_seq_;
                NoteSlotStateDeltaLocked(s, +1);
            }
        }
        return;
    }

    ActiveSubmit* const sub = GetOrCreateSubmitLocked(submit_stamp, true);
    if (sub != nullptr) {
        sub->recorded = true;
    }
    for (Entry& e : collected) {
        AppendEntryLocked(std::move(e), true);
    }
    if (saw_acb_dispatch && sub != nullptr) {
        sub->has_compute = true;
        sub->last_compute_order_seq = ++next_order_seq_;
    }
}

std::uint64_t ZeroCpInFlightTracker::MarkDecoded(std::uint64_t submit_stamp) noexcept {
    std::scoped_lock lk{mutex_};
    const std::uint64_t seq = ++next_decode_seq_;
    if (use_ring_) {
        if (submit_stamp <= retired_stamp_) {
            return seq;
        }
        const std::uint32_t slot_idx = FindSlotIdxLocked(submit_stamp);
        if (slot_idx != kNullIdx) {
            SubmitSlot& sub = submit_ring_[slot_idx];
            if (sub.decode_seq == ~0ull) {
                sub.decode_seq = seq;
                LinkSlotDecodedTailLocked(slot_idx);
            }
            return seq;
        }
        if (ClearStampEvictedUndecodedLocked(submit_stamp)) {
            max_evicted_decode_seq_ = std::max(max_evicted_decode_seq_, seq);
            max_evicted_decoded_stamp_ = std::max(max_evicted_decoded_stamp_, submit_stamp);
            if (has_orphaned_entries_) {
                for (std::uint64_t pos = entry_tail_; pos < entry_head_; ++pos) {
                    Entry& e = entry_ring_[static_cast<std::uint32_t>(pos) & entry_ring_mask_];
                    if (e.live && e.submit_stamp == submit_stamp && e.decode_seq == ~0ull) {
                        e.decode_seq = seq;
                    }
                }
            }
        } else if (active_submit_count_ < max_active_submits_) {
            std::uint32_t new_idx = kNullIdx;
            if (SubmitSlot* sub = GetOrCreateSlotLocked(submit_stamp, false, &new_idx)) {
                sub->decode_seq = seq;
                LinkSlotDecodedTailLocked(new_idx);
            }
        } else {
            max_evicted_decode_seq_ = std::max(max_evicted_decode_seq_, seq);
            max_evicted_decoded_stamp_ = std::max(max_evicted_decoded_stamp_, submit_stamp);
        }
        return seq;
    }

    for (Entry& e : entries_) {
        if (e.submit_stamp == submit_stamp && e.decode_seq == ~0ull) {
            e.decode_seq = seq;
        }
    }
    if (submit_stamp > retired_stamp_) {
        bool found_existing = false;
        for (ActiveSubmit& sub : active_submits_) {
            if (sub.submit_stamp == submit_stamp) {
                found_existing = true;
                if (sub.decode_seq == ~0ull) {
                    sub.decode_seq = seq;
                }
                break;
            }
        }
        if (!found_existing) {
            if (ClearStampEvictedUndecodedLocked(submit_stamp)) {
                max_evicted_decode_seq_ = std::max(max_evicted_decode_seq_, seq);
                max_evicted_decoded_stamp_ = std::max(max_evicted_decoded_stamp_, submit_stamp);
            } else if (active_submits_.size() < max_active_submits_) {
                if (ActiveSubmit* sub = GetOrCreateSubmitLocked(submit_stamp)) {
                    sub->decode_seq = seq;
                }
            } else {
                max_evicted_decode_seq_ = std::max(max_evicted_decode_seq_, seq);
                max_evicted_decoded_stamp_ = std::max(max_evicted_decoded_stamp_, submit_stamp);
            }
        }
    }
    return seq;
}

std::uint64_t ZeroCpInFlightTracker::CurrentDecodeSeq() const noexcept {
    std::scoped_lock lk{mutex_};
    return next_decode_seq_;
}

void ZeroCpInFlightTracker::RetireDecodedUpTo(std::uint64_t completed_decode_seq) noexcept {
    std::scoped_lock lk{mutex_};
    if (completed_decode_seq <= retired_decode_seq_) {
        return;
    }
    retired_decode_seq_ = completed_decode_seq;
    if (max_evicted_decode_seq_ != 0u && retired_decode_seq_ >= max_evicted_decode_seq_) {
        max_decoded_retired_stamp_ =
            std::max(max_decoded_retired_stamp_, max_evicted_decoded_stamp_);
        if (evicted_undecoded_submits_ == 0u) {
            evicted_undecoded_bits_.clear();
            evicted_bitmap_base_stamp_ = 0u;
            max_evicted_stamp_ = 0u;
            max_evicted_decode_seq_ = 0u;
            max_evicted_decoded_stamp_ = 0u;
        }
    }

    if (use_ring_) {
        while (decoded_head_ != kNullIdx) {
            const std::uint32_t idx = decoded_head_;
            SubmitSlot& sub = submit_ring_[idx];
            if (sub.decode_seq > retired_decode_seq_) {
                break;
            }
            max_decoded_retired_stamp_ = std::max(max_decoded_retired_stamp_, sub.submit_stamp);
            RetireSlotEntriesLocked(sub);
            EraseSlotTableEntryLocked(idx);
        }
        const bool has_evicted = HasUnretiredEvictedSubmitsLocked();
        if (active_submit_count_ == 0u && !has_evicted) {
            evicted_entries_until_drain_ = false;
            retired_stamp_ = std::max(retired_stamp_, max_decoded_retired_stamp_);
        } else if (active_submit_count_ != 0u && !has_evicted && oldest_slot_ != kNullIdx) {
            const std::uint64_t min_unretired = submit_ring_[oldest_slot_].submit_stamp;
            if (min_unretired > 0u && min_unretired - 1u > retired_stamp_) {
                retired_stamp_ = std::max(
                    retired_stamp_, std::min(max_decoded_retired_stamp_, min_unretired - 1u));
            }
        }
        PruneOrphanedRingEntriesLocked();
        AdvanceEntryTailLocked();
        return;
    }

    for (const ActiveSubmit& sub : active_submits_) {
        if (sub.decode_seq != ~0ull && sub.decode_seq <= retired_decode_seq_) {
            max_decoded_retired_stamp_ = std::max(max_decoded_retired_stamp_, sub.submit_stamp);
        }
    }
    for (const Entry& e : entries_) {
        if (e.decode_seq != ~0ull && e.decode_seq <= retired_decode_seq_) {
            max_decoded_retired_stamp_ = std::max(max_decoded_retired_stamp_, e.submit_stamp);
        }
    }
    std::erase_if(entries_, [&](const Entry& e) {
        return e.decode_seq != ~0ull && e.decode_seq <= retired_decode_seq_;
    });
    std::erase_if(active_submits_, [&](const ActiveSubmit& sub) {
        return sub.decode_seq != ~0ull && sub.decode_seq <= retired_decode_seq_;
    });
    const bool has_evicted = HasUnretiredEvictedSubmitsLocked();
    if (active_submits_.empty() && !has_evicted) {
        evicted_entries_until_drain_ = false;
        retired_stamp_ = std::max(retired_stamp_, max_decoded_retired_stamp_);
    } else if (!active_submits_.empty() && !has_evicted) {
        const std::uint64_t min_unretired = active_submits_.front().submit_stamp;
        if (min_unretired > 0u && min_unretired - 1u > retired_stamp_) {
            retired_stamp_ = std::max(retired_stamp_,
                                      std::min(max_decoded_retired_stamp_, min_unretired - 1u));
        }
    }
}

void ZeroCpInFlightTracker::RetireUpTo(std::uint64_t completed_submit_stamp) noexcept {
    std::scoped_lock lk{mutex_};
    if (completed_submit_stamp <= retired_stamp_) {
        return;
    }
    retired_stamp_ = completed_submit_stamp;
    max_decoded_retired_stamp_ = std::max(max_decoded_retired_stamp_, completed_submit_stamp);
    if (use_ring_) {
        while (oldest_slot_ != kNullIdx) {
            const std::uint32_t idx = oldest_slot_;
            SubmitSlot& sub = submit_ring_[idx];
            if (sub.submit_stamp > retired_stamp_) {
                break;
            }
            RetireSlotEntriesLocked(sub);
            EraseSlotTableEntryLocked(idx);
        }
        PruneOrphanedRingEntriesLocked();
        AdvanceEntryTailLocked();
        if (evicted_undecoded_submits_ != 0u) {
            for (std::uint64_t s = evicted_bitmap_base_stamp_;
                 s <= std::min(completed_submit_stamp, max_evicted_stamp_); ++s) {
                (void)ClearStampEvictedUndecodedLocked(s);
            }
        }
        if (completed_submit_stamp >= max_evicted_stamp_ && active_submit_count_ == 0u) {
            evicted_undecoded_bits_.clear();
            evicted_bitmap_base_stamp_ = 0u;
            evicted_undecoded_submits_ = 0u;
            max_evicted_stamp_ = 0u;
            max_evicted_decode_seq_ = 0u;
            max_evicted_decoded_stamp_ = 0u;
            evicted_entries_until_drain_ = false;
            sticky_unbounded_eviction_ = false;
        }
        return;
    }

    std::erase_if(entries_, [&](const Entry& e) {
        return e.submit_stamp <= retired_stamp_;
    });
    std::erase_if(active_submits_, [&](const ActiveSubmit& sub) {
        return sub.submit_stamp <= retired_stamp_;
    });
    if (evicted_undecoded_submits_ != 0u) {
        for (std::uint64_t s = evicted_bitmap_base_stamp_;
             s <= std::min(completed_submit_stamp, max_evicted_stamp_); ++s) {
            (void)ClearStampEvictedUndecodedLocked(s);
        }
    }
    if (completed_submit_stamp >= max_evicted_stamp_ && active_submits_.empty()) {
        evicted_undecoded_bits_.clear();
        evicted_bitmap_base_stamp_ = 0u;
        evicted_undecoded_submits_ = 0u;
        max_evicted_stamp_ = 0u;
        max_evicted_decode_seq_ = 0u;
        max_evicted_decoded_stamp_ = 0u;
        evicted_entries_until_drain_ = false;
        sticky_unbounded_eviction_ = false;
    }
}

bool ZeroCpInFlightTracker::HasUnretiredComputeDispatch(
    std::uint64_t ignore_unrecorded_stamp) const noexcept {
    std::scoped_lock lk{mutex_};
    if (HasUnretiredEvictedSubmitsLocked()) {
        return true;
    }
    if (use_ring_) {
        if (ring_compute_submits_ != 0u) {
            return true;
        }
        if (ring_asc_unrecorded_ == 0u) {
            return false;
        }
        if (ignore_unrecorded_stamp == 0u || ring_asc_unrecorded_ > 1u) {
            return true;
        }
        const std::uint32_t ig_idx = FindSlotIdxLocked(ignore_unrecorded_stamp);
        return ig_idx == kNullIdx ||
               !(submit_ring_[ig_idx].is_asc && !submit_ring_[ig_idx].recorded);
    }
    for (const ActiveSubmit& sub : active_submits_) {
        if (sub.has_compute ||
            (sub.is_asc && !sub.recorded && sub.submit_stamp != ignore_unrecorded_stamp)) {
            return true;
        }
    }
    return false;
}

bool ZeroCpInFlightTracker::HasUnretiredAsyncCompute() const noexcept {
    std::scoped_lock lk{mutex_};
    if (HasUnretiredEvictedSubmitsLocked()) {
        return true;
    }
    if (use_ring_) {
        return ring_asc_unrecorded_ != 0u || ring_asc_compute_or_evicted_ != 0u;
    }
    for (const ActiveSubmit& sub : active_submits_) {
        if (sub.is_asc && (!sub.recorded || sub.has_compute || sub.evicted_writes)) {
            return true;
        }
    }
    return false;
}

bool ZeroCpInFlightTracker::HasAsyncWriteHazard(std::uint64_t addr,
                                                std::size_t num_bytes) const noexcept {
    std::scoped_lock lk{mutex_};
    if (HasUnretiredEvictedSubmitsLocked()) {
        return true;
    }
    if (use_ring_) {
        if (ring_asc_unrecorded_ != 0u || ring_asc_compute_or_evicted_ != 0u) {
            return true;
        }
        if (num_bytes == 0u) {
            return false;
        }
        const std::uint64_t end = addr + num_bytes;
        if (end < addr) {
            return true;
        }
        if (ring_asc_live_entries_ == 0u) {
            return false;
        }
        for (std::uint64_t pos = entry_tail_; pos < entry_head_; ++pos) {
            const Entry& e = entry_ring_[static_cast<std::uint32_t>(pos) & entry_ring_mask_];
            if (e.live && e.is_asc && e.bytes != 0u && addr < e.addr + e.bytes && e.addr < end) {
                return true;
            }
        }
        return false;
    }

    for (const ActiveSubmit& sub : active_submits_) {
        if (sub.is_asc && (!sub.recorded || sub.has_compute || sub.evicted_writes)) {
            return true;
        }
    }
    if (num_bytes == 0u) {
        return false;
    }
    const std::uint64_t end = addr + num_bytes;
    if (end < addr) {
        return true;
    }
    for (const Entry& e : entries_) {
        if (e.is_asc && e.bytes != 0u && addr < e.addr + e.bytes && e.addr < end) {
            return true;
        }
    }
    return false;
}

bool ZeroCpInFlightTracker::HasOverlappingWrite(
    std::uint64_t addr, std::size_t num_bytes,
    std::uint64_t ignore_unrecorded_stamp) const noexcept {
    if (num_bytes == 0u) {
        return false;
    }
    std::scoped_lock lk{mutex_};
    if (HasEvictedUnretiredLocked()) {
        return true;
    }
    if (use_ring_) {
        if (ring_asc_unrecorded_ != 0u) {
            if (ignore_unrecorded_stamp == 0u || ring_asc_unrecorded_ > 1u) {
                return true;
            }
            const std::uint32_t ig_idx = FindSlotIdxLocked(ignore_unrecorded_stamp);
            if (ig_idx == kNullIdx ||
                !(submit_ring_[ig_idx].is_asc && !submit_ring_[ig_idx].recorded)) {
                return true;
            }
        }
        const std::uint64_t end = addr + num_bytes;
        if (end < addr) {
            return true;
        }
        if (live_entry_count_ == 0u) {
            return false;
        }
        for (std::uint64_t pos = entry_tail_; pos < entry_head_; ++pos) {
            const Entry& e = entry_ring_[static_cast<std::uint32_t>(pos) & entry_ring_mask_];
            if (e.live && e.bytes != 0u && addr < e.addr + e.bytes && e.addr < end) {
                return true;
            }
        }
        return false;
    }

    for (const ActiveSubmit& sub : active_submits_) {
        if (sub.is_asc && !sub.recorded && sub.submit_stamp != ignore_unrecorded_stamp) {
            return true;
        }
    }
    const std::uint64_t end = addr + num_bytes;
    if (end < addr) {
        return true;
    }
    for (const Entry& e : entries_) {
        if (e.bytes != 0u && addr < e.addr + e.bytes && e.addr < end) {
            return true;
        }
    }
    return false;
}

bool ZeroCpInFlightTracker::ResolveBytes(std::uint64_t addr, std::size_t num_bytes,
                                         std::uint8_t* inout_dst,
                                         std::uint8_t* inout_resolved_flags,
                                         bool forbid_compute_clobber) const noexcept {
    std::scoped_lock lk{mutex_};
    const bool has_overflow_hazard = HasEvictedUnretiredLocked();
    std::uint64_t max_gfx_compute_order = 0;
    bool has_async_compute_hazard = HasUnretiredEvictedSubmitsLocked();

    if (use_ring_) {
        if (forbid_compute_clobber) {
            if (ring_asc_unrecorded_ != 0u || ring_asc_compute_or_evicted_ != 0u) {
                has_async_compute_hazard = true;
            }
            if (ring_compute_submits_ != 0u) {
                std::uint32_t cur = oldest_slot_;
                while (cur != kNullIdx) {
                    const SubmitSlot& sub = submit_ring_[cur];
                    if (sub.has_compute) {
                        max_gfx_compute_order =
                            std::max(max_gfx_compute_order, sub.last_compute_order_seq);
                    }
                    cur = sub.order_next;
                }
            }
        }
        if (live_entry_count_ == 0u && !has_overflow_hazard && !has_async_compute_hazard &&
            max_gfx_compute_order == 0u) {
            return true;
        }
        for (std::size_t b = 0; b < num_bytes; ++b) {
            if (inout_resolved_flags[b] != 0u) {
                continue;
            }
            const std::uint64_t cur_va = addr + b;
            if (ring_asc_live_entries_ != 0u) {
                for (std::uint64_t pos = entry_tail_; pos < entry_head_; ++pos) {
                    const Entry& ae =
                        entry_ring_[static_cast<std::uint32_t>(pos) & entry_ring_mask_];
                    if (ae.live && ae.is_asc && ae.bytes != 0u && cur_va >= ae.addr &&
                        cur_va < ae.addr + ae.bytes) {
                        return false;
                    }
                }
            }
            bool matched = false;
            for (std::uint64_t pos = entry_head_; pos > entry_tail_; --pos) {
                const Entry& e =
                    entry_ring_[static_cast<std::uint32_t>(pos - 1ull) & entry_ring_mask_];
                if (!e.live || e.bytes == 0u) {
                    continue;
                }
                if (cur_va >= e.addr && cur_va < e.addr + e.bytes) {
                    if (e.kind != ExportedMemWrite::Kind::KnownGfxOrdered) {
                        return false;
                    }
                    if (forbid_compute_clobber &&
                        (has_async_compute_hazard || max_gfx_compute_order > e.order_seq)) {
                        return false;
                    }
                    const std::size_t rel = static_cast<std::size_t>(cur_va - e.addr);
                    if (e.inline_bytes != 0u) {
                        inout_dst[b] = static_cast<std::uint8_t>((e.imm >> (rel * 8u)) & 0xFFu);
                    } else if (rel < e.staged.size()) {
                        inout_dst[b] = e.staged[rel];
                    } else {
                        return false;
                    }
                    inout_resolved_flags[b] = 1u;
                    matched = true;
                    break;
                }
            }
            if (!matched && has_overflow_hazard) {
                return false;
            }
        }
        return true;
    }

    if (forbid_compute_clobber) {
        for (const ActiveSubmit& sub : active_submits_) {
            if (sub.is_asc && (!sub.recorded || sub.has_compute || sub.evicted_writes)) {
                has_async_compute_hazard = true;
            }
            if (sub.has_compute) {
                max_gfx_compute_order =
                    std::max(max_gfx_compute_order, sub.last_compute_order_seq);
            }
        }
    }
    if (entries_.empty() && !has_overflow_hazard && !has_async_compute_hazard &&
        max_gfx_compute_order == 0u) {
        return true;
    }
    for (std::size_t b = 0; b < num_bytes; ++b) {
        if (inout_resolved_flags[b] != 0u) {
            continue;
        }
        const std::uint64_t cur_va = addr + b;
        for (const Entry& ae : entries_) {
            if (ae.is_asc && ae.bytes != 0u && cur_va >= ae.addr && cur_va < ae.addr + ae.bytes) {
                return false;
            }
        }
        bool matched = false;
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
            if (it->bytes == 0u) {
                continue;
            }
            if (cur_va >= it->addr && cur_va < it->addr + it->bytes) {
                if (it->kind != ExportedMemWrite::Kind::KnownGfxOrdered) {
                    return false;
                }
                if (forbid_compute_clobber &&
                    (has_async_compute_hazard || max_gfx_compute_order > it->order_seq)) {
                    return false;
                }
                const std::size_t rel = static_cast<std::size_t>(cur_va - it->addr);
                if (it->inline_bytes != 0u) {
                    inout_dst[b] = static_cast<std::uint8_t>((it->imm >> (rel * 8u)) & 0xFFu);
                } else if (rel < it->staged.size()) {
                    inout_dst[b] = it->staged[rel];
                } else {
                    return false;
                }
                inout_resolved_flags[b] = 1u;
                matched = true;
                break;
            }
        }
        if (!matched && has_overflow_hazard) {
            return false;
        }
    }
    return true;
}

void ZeroCpSubmitQueue::SetMaxDepth(std::size_t max_depth) noexcept {
    std::scoped_lock lk{mutex_};
    max_depth_ = max_depth;
}

std::size_t ZeroCpSubmitQueue::MaxDepth() const noexcept {
    std::scoped_lock lk{mutex_};
    return max_depth_;
}

std::size_t ZeroCpSubmitQueue::Pending() const noexcept {
    std::scoped_lock lk{mutex_};
    return queue_.size();
}

bool ZeroCpSubmitQueue::TryEnqueue(AssembledSubmissionPlan&& plan) noexcept {
    std::unique_lock lk{mutex_, std::try_to_lock};
    if (!lk.owns_lock() || queue_.size() >= max_depth_) {
        return false;
    }
    queue_.push_back(std::move(plan));
    return true;
}

bool ZeroCpSubmitQueue::TryDequeue(AssembledSubmissionPlan& out_plan) noexcept {
    std::scoped_lock lk{mutex_};
    if (queue_.empty()) {
        return false;
    }
    out_plan = std::move(queue_.front());
    queue_.pop_front();
    return true;
}

void ZeroCpSubmitQueue::Clear() noexcept {
    std::scoped_lock lk{mutex_};
    queue_.clear();
}

void NoteAssemblerSubmissionResult(const AssembledSubmissionPlan& plan, bool executed) noexcept {
    g_submits_inspected.fetch_add(1, std::memory_order_relaxed);
    g_assemble_ns_total.fetch_add(plan.assemble_ns, std::memory_order_relaxed);
    if (plan.Covered()) {
        g_submits_covered.fetch_add(1, std::memory_order_relaxed);
        g_ccb_dumps_staged.fetch_add(plan.ccb_dumps, std::memory_order_relaxed);
        g_ccb_bytes_staged.fetch_add(plan.ccb_staging_bytes.size(), std::memory_order_relaxed);
        if (plan.summarized_spans != 0u) {
            g_spans_summarized.fetch_add(plan.summarized_spans, std::memory_order_relaxed);
            g_span_dwords_skipped_zero_pm4.fetch_add(plan.summarized_dwords,
                                                     std::memory_order_relaxed);
        }
        if (executed) {
            g_submits_executed.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        g_submits_fallback.fetch_add(1, std::memory_order_relaxed);
        const auto idx = static_cast<std::size_t>(plan.uncovered);
        if (idx < g_fallback_reasons.size()) {
            g_fallback_reasons[idx].fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void NoteAssemblerDryRunVerify(bool matched) noexcept {
    g_dry_run_verified.fetch_add(1, std::memory_order_relaxed);
    if (!matched) {
        g_dry_run_mismatches.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteZeroCpBypassedScans(bool skipped_draw_prep, bool fast_forwarded_async,
                             bool fast_forwarded_ready) noexcept {
    if (skipped_draw_prep) {
        g_draw_prep_skipped.fetch_add(1, std::memory_order_relaxed);
    }
    if (fast_forwarded_async) {
        g_game_async_fast_forwarded.fetch_add(1, std::memory_order_relaxed);
    }
    if (fast_forwarded_ready) {
        g_gnm_ready_fast_forwarded.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteZeroCpCopyAndCcbSavings(bool skipped_copy, std::uint64_t bytes_saved,
                                 bool predecoded_ccb,
                                 std::uint64_t aux_snapshot_bytes) noexcept {
    if (aux_snapshot_bytes != 0ull) {
        g_aux_snapshot_bytes.fetch_add(aux_snapshot_bytes, std::memory_order_relaxed);
    }
    if (skipped_copy) {
        g_submitted_copy_skipped.fetch_add(1, std::memory_order_relaxed);
        g_submitted_copy_bytes_saved.fetch_add(bytes_saved, std::memory_order_relaxed);
    }
    if (predecoded_ccb) {
        g_predecoded_ccb_commits.fetch_add(1, std::memory_order_relaxed);
    }
}

ZeroCpAssemblerStats GetAssemblerStats() noexcept {
    ZeroCpAssemblerStats s{};
    s.submits_inspected = g_submits_inspected.load(std::memory_order_relaxed);
    s.submits_covered = g_submits_covered.load(std::memory_order_relaxed);
    s.submits_executed = g_submits_executed.load(std::memory_order_relaxed);
    s.submits_fallback = g_submits_fallback.load(std::memory_order_relaxed);
    s.dry_run_verified = g_dry_run_verified.load(std::memory_order_relaxed);
    s.dry_run_mismatches = g_dry_run_mismatches.load(std::memory_order_relaxed);
    s.ccb_dumps_staged = g_ccb_dumps_staged.load(std::memory_order_relaxed);
    s.ccb_bytes_staged = g_ccb_bytes_staged.load(std::memory_order_relaxed);
    s.assemble_ns_total = g_assemble_ns_total.load(std::memory_order_relaxed);
    s.draw_prep_skipped = g_draw_prep_skipped.load(std::memory_order_relaxed);
    s.game_async_fast_forwarded = g_game_async_fast_forwarded.load(std::memory_order_relaxed);
    s.gnm_ready_fast_forwarded = g_gnm_ready_fast_forwarded.load(std::memory_order_relaxed);
    s.spans_summarized = g_spans_summarized.load(std::memory_order_relaxed);
    s.span_dwords_skipped_zero_pm4 =
        g_span_dwords_skipped_zero_pm4.load(std::memory_order_relaxed);
    s.submitted_copy_skipped = g_submitted_copy_skipped.load(std::memory_order_relaxed);
    s.submitted_copy_bytes_saved = g_submitted_copy_bytes_saved.load(std::memory_order_relaxed);
    s.aux_snapshot_bytes = g_aux_snapshot_bytes.load(std::memory_order_relaxed);
    s.predecoded_ccb_commits = g_predecoded_ccb_commits.load(std::memory_order_relaxed);
    s.tracker_submit_overflows = g_tracker_submit_overflows.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < s.fallback_by_reason.size(); ++i) {
        s.fallback_by_reason[i] = g_fallback_reasons[i].load(std::memory_order_relaxed);
    }
    return s;
}

void ResetAssemblerStatsForTest() noexcept {
    g_submits_inspected.store(0, std::memory_order_relaxed);
    g_submits_covered.store(0, std::memory_order_relaxed);
    g_submits_executed.store(0, std::memory_order_relaxed);
    g_submits_fallback.store(0, std::memory_order_relaxed);
    g_dry_run_verified.store(0, std::memory_order_relaxed);
    g_dry_run_mismatches.store(0, std::memory_order_relaxed);
    g_ccb_dumps_staged.store(0, std::memory_order_relaxed);
    g_ccb_bytes_staged.store(0, std::memory_order_relaxed);
    g_assemble_ns_total.store(0, std::memory_order_relaxed);
    g_draw_prep_skipped.store(0, std::memory_order_relaxed);
    g_game_async_fast_forwarded.store(0, std::memory_order_relaxed);
    g_gnm_ready_fast_forwarded.store(0, std::memory_order_relaxed);
    g_spans_summarized.store(0, std::memory_order_relaxed);
    g_span_dwords_skipped_zero_pm4.store(0, std::memory_order_relaxed);
    g_submitted_copy_skipped.store(0, std::memory_order_relaxed);
    g_submitted_copy_bytes_saved.store(0, std::memory_order_relaxed);
    g_aux_snapshot_bytes.store(0, std::memory_order_relaxed);
    g_predecoded_ccb_commits.store(0, std::memory_order_relaxed);
    g_tracker_submit_overflows.store(0, std::memory_order_relaxed);
    for (auto& c : g_fallback_reasons) {
        c.store(0, std::memory_order_relaxed);
    }
}

void ReportZeroCpAssembler() noexcept {
    if (!AssemblerEnabled()) {
        return;
    }
    const ZeroCpAssemblerStats s = GetAssemblerStats();
    const double avg_us =
        s.submits_inspected ? (double(s.assemble_ns_total) / 1000.0) / double(s.submits_inspected)
                            : 0.0;
    std::printf(
        "Zero-CP assembler (%s): submits %llu (covered %llu, executed %llu, fallback %llu), "
        "bypassed scans [prep %llu, async %llu, ready %llu], "
        "summarized spans %llu (%llu dw undecoded), skipped copies %llu (net %llu B, snap %llu B), "
        "merged CCB %llu, tracker overflows %llu, dry_run verified %llu (mismatches %llu), "
        "CE dumps %llu (%llu B), avg %.2f us/submit\n",
        AssemblerDryRun() ? "dry_run" : "on",
        static_cast<unsigned long long>(s.submits_inspected),
        static_cast<unsigned long long>(s.submits_covered),
        static_cast<unsigned long long>(s.submits_executed),
        static_cast<unsigned long long>(s.submits_fallback),
        static_cast<unsigned long long>(s.draw_prep_skipped),
        static_cast<unsigned long long>(s.game_async_fast_forwarded),
        static_cast<unsigned long long>(s.gnm_ready_fast_forwarded),
        static_cast<unsigned long long>(s.spans_summarized),
        static_cast<unsigned long long>(s.span_dwords_skipped_zero_pm4),
        static_cast<unsigned long long>(s.submitted_copy_skipped),
        static_cast<unsigned long long>(s.submitted_copy_bytes_saved),
        static_cast<unsigned long long>(s.aux_snapshot_bytes),
        static_cast<unsigned long long>(s.predecoded_ccb_commits),
        static_cast<unsigned long long>(s.tracker_submit_overflows),
        static_cast<unsigned long long>(s.dry_run_verified),
        static_cast<unsigned long long>(s.dry_run_mismatches),
        static_cast<unsigned long long>(s.ccb_dumps_staged),
        static_cast<unsigned long long>(s.ccb_bytes_staged),
        avg_us);
}

void ReportZeroCpPeriodic() noexcept {
    if (!AssemblerEnabled()) {
        return;
    }
    const ZeroCpAssemblerStats s = GetAssemblerStats();
    ResetAssemblerStatsForTest();
    const double avg_us =
        s.submits_inspected ? (double(s.assemble_ns_total) / 1000.0) / double(s.submits_inspected)
                            : 0.0;
    const double cov_pct = s.submits_inspected
                               ? (100.0 * double(s.submits_covered) / double(s.submits_inspected))
                               : 0.0;
    std::printf(
        "Zero-CP periodic (%s): submits %llu/%llu (%.1f%% covered, exec %llu, fallback %llu), "
        "bypassed [prep %llu, async %llu, ready %llu], skipped copies %llu (net %llu B, snap %llu B), "
        "avg %.2f us/submit",
        AssemblerDryRun() ? "dry_run" : "on",
        static_cast<unsigned long long>(s.submits_covered),
        static_cast<unsigned long long>(s.submits_inspected),
        cov_pct,
        static_cast<unsigned long long>(s.submits_executed),
        static_cast<unsigned long long>(s.submits_fallback),
        static_cast<unsigned long long>(s.draw_prep_skipped),
        static_cast<unsigned long long>(s.game_async_fast_forwarded),
        static_cast<unsigned long long>(s.gnm_ready_fast_forwarded),
        static_cast<unsigned long long>(s.submitted_copy_skipped),
        static_cast<unsigned long long>(s.submitted_copy_bytes_saved),
        static_cast<unsigned long long>(s.aux_snapshot_bytes),
        avg_us);
    bool printed_reason = false;
    for (std::size_t idx = 0; idx < s.fallback_by_reason.size(); ++idx) {
        if (s.fallback_by_reason[idx] == 0) {
            continue;
        }
        std::printf("%s%s=%llu",
                    printed_reason ? ", " : " | reasons: ",
                    UncoveredReasonName(static_cast<UncoveredReason>(idx)),
                    static_cast<unsigned long long>(s.fallback_by_reason[idx]));
        printed_reason = true;
    }
    std::printf("\n");
}

} // namespace BbCp::ZeroCp
