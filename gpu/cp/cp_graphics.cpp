// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport cp: graphics submissions: the draw command buffer with the indirect buffers it calls,
// and the constant engine's buffer beside it.

#include <chrono>
#include "platform/ps4_core_api.h"
#include <thread>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <sys/resource.h>

#include <fmt/format.h>

#include "bbport_ce_stats.h"
#include "bbport_free_check.h"
#include "bbport_write_log.h"
#include "cp/command_processor.h"
#include "cp/zero_cp_assembler.h"
#include "cp/cp_game_vk_profile.h"
#include "cp/cp_diagnostics.h"
#include "cp/cp_packets.h"
#include "cp/cp_tasks.h"
#include "cp/pm4_selftest.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_verify.h"
#include "gnm_lib/bbport_hot_consts.h"
#include "shim/gnm_state.h"
#include "platform/interrupts.h"
#include "platform/ps4_host_bridge.h"
#include "platform/videoout/videoout.h"

namespace BbCp {

namespace {

[[nodiscard]] constexpr bool IsTargetHintReg(u32 word) noexcept {
    if (word == 0xA010u) {
        return true;
    }
    if (word >= 0xA318u && word < 0xA390u) {
        const u32 offset = word - 0xA318u;
        return (offset % 0xFu) == 0u || (offset % 0xFu) == 7u;
    }
    return false;
}

template <typename Fn>
void ScopeMarker(Vulkan::Rasterizer* rast, fmt::string_view fmt_str, fmt::format_args args,
                 Fn&& fn) {
    if (BinePs4::Render()->rasterizer_host_markers_enabled(rast) != 0) {
        const std::string formatted = fmt::vformat(fmt_str, args);
        BinePs4::Render()->rasterizer_scope_marker_begin(rast, formatted.c_str(), 0);
        fn();
        BinePs4::Render()->rasterizer_scope_marker_end(rast, 0);
    } else {
        fn();
    }
}

[[nodiscard]] bool IsNonOcclusionEventWrite(const u32* body, u32 body_words) noexcept {
    if (body == nullptr || body_words < 1) {
        return false;
    }
    const auto event = EventWrite::From(body, body_words);
    return event.Type() == EventWrite::SoVgtStreamoutFlush ||
           event.Index() != EventWrite::IndexZpassDone ||
           (event.Type() != EventWrite::PixelPipeStatDump &&
            event.Type() != EventWrite::ZpassDone);
}

[[nodiscard]] bool IsNoOpDmaData(const u32* body, u32 body_words) noexcept {
    if (body == nullptr || body_words < 6) {
        return false;
    }
    return DmaData::From(body, body_words).DstLow() == 0x3022C;
}

constexpr u32 DbZInfo = 0xA010;
constexpr u32 CbColor0Base = 0xA318;
constexpr u32 CbColor0Cmask = 0xA31F;
constexpr u32 CbColorStride = 0xF;
// The skipped-span replay re-derives these words from its own constants;
// a change on either side must not silently stop replaying a target hint (or replay a non-hint).
static_assert(CbColor0Base + 7 == CbColor0Cmask);
static_assert(IsTargetHintReg(DbZInfo));
static_assert(IsTargetHintReg(CbColor0Base));
static_assert(IsTargetHintReg(CbColor0Cmask));
static_assert(!IsTargetHintReg(CbColor0Base + 1));
static_assert(!IsTargetHintReg(DbZInfo + 1));
constexpr u32 NopHeader = 0xC0001000; ///< a NOP with one body dword

constexpr u32 ComputeShOffset = 0x200;
constexpr u32 ComputeWords = sizeof(ComputeProgram) / 4;

bool InComputeRange(u32 offset) {
    return offset >= ComputeShOffset && offset <= ComputeShOffset + ComputeWords;
}

/// BB_CP_FASTPATH: the register words of a SET_*_REG packet, copied without the libc call the
/// variable-length memcpy becomes (they are a handful of dwords).
inline void FastCopyWords(u32* dst, const u32* src, u32 count) {
    switch (count) {
    case 1:
        dst[0] = src[0];
        return;
    case 2:
        std::memcpy(dst, src, 2 * sizeof(u32));
        return;
    case 3:
        std::memcpy(dst, src, 3 * sizeof(u32));
        return;
    case 4:
        std::memcpy(dst, src, 4 * sizeof(u32));
        return;
    case 5:
    case 6:
    case 7:
    case 8:
        std::memcpy(dst, src, count * sizeof(u32));
        return;
    default:
        std::memcpy(dst, src, count * sizeof(u32));
        return;
    }
}

/// The compact 64B blocks of a PM4 write in both masks at once.
inline void FastMarkWords(Gcn::RegDirty& dirty, Gcn::RegTouched& touched, u32 index, u32 count) {
    if (count == 0 || index >= Gcn::Regs::NumRegs) {
        return;
    }
    u32 rem = std::min(count, Gcn::Regs::NumRegs - index);
    u32 cur = index;
    while (rem != 0) {
        const u32 sub_off = cur & Gcn::kSubPageMask;
        const u32 chunk = std::min(rem, Gcn::kSubPageWords - sub_off);
        const u32 c_base = Gcn::kSubPageBase[cur >> Gcn::kSubPageShift];
        if (c_base >= Gcn::kCompactShGfxBase) {
            const u32 first_block = (c_base + sub_off) / Gcn::RegDirty::BlockWords;
            const u32 last_block = (c_base + sub_off + chunk - 1u) / Gcn::RegDirty::BlockWords;
            for (u32 block = first_block; block <= last_block; ++block) {
                dirty.blocks.set(block);
                touched.marks.blocks.set(block);
            }
        }
        cur += chunk;
        rem -= chunk;
    }
}


bool MemSemaphoreInOrder() {
    static const bool on = !bb_env_off("BB_MEM_SEMAPHORE_ORDER");
    return on;
}

/// The command buffer this thread walks was repaired: its draws and dispatches are skipped
/// (CommandProcessor::Graphics).
// Per-submission repair gate is stored on CommandProcessor::skip_repaired_work (single GpuComm thread).

bool Pipelined(Op op) {
    switch (op) {
    case Op::Nop:
    case Op::ContextControl:
    case Op::ClearState:
    case Op::SetConfigReg:
    case Op::SetContextReg:
    case Op::SetShReg:
    case Op::SetUconfigReg:
    case Op::IndexType:
    case Op::NumInstances:
    case Op::IndexBase:
    case Op::IndexBufferSize:
    case Op::SetBase:
    case Op::DrawIndex2:
    case Op::DrawIndexOffset2:
    case Op::DrawIndexAuto:
    case Op::IndirectBuffer:
    case Op::AcquireMem:
    case Op::PfpSyncMe:
    case Op::IncrementDeCounter:
    case Op::WaitOnCeCounter:
    case Op::EventWrite:     // occlusion results only, no rasterizer state
    case Op::EventWriteEop:  // in order on the recording thread
    case Op::EventWriteEos:
    case Op::WaitRegMem:     // waits for the recording thread only while unmet
    case Op::DispatchDirect: // handed over like draws
    case Op::DrawIndirect:
    case Op::DrawIndirectMulti:
    case Op::DrawIndexIndirect:
    case Op::DrawIndexIndirectMulti:
    case Op::DrawIndexIndirectCountMulti:
    case Op::DispatchIndirect:
    case Op::WriteData: // in order on the recording thread
    case Op::DmaData:
        return true;
    default:
        return false;
    }
}

} // namespace


namespace {

bool PacingOverlapCpEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_PACING_OVERLAP") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

// Tracks whether unsynchronized indirect draws/dispatches or writes overlapping the active
// indirect-argument window occurred since the last draw-pipe drain on `bb:GpuComm`.
struct CpVoIndirectGuard {
    const CommandProcessor* owner = nullptr;
    bool has_unsynced_indirect = false;
};
CpVoIndirectGuard g_vo_indirect_guard{};

inline void NoteCpUnsyncedIndirect(const CommandProcessor* self) noexcept {
    g_vo_indirect_guard.owner = self;
    g_vo_indirect_guard.has_unsynced_indirect = true;
}

inline void NoteCpPotentialIndirectWrite(const CommandProcessor* self, VAddr dst_addr, u64 bytes,
                                         VAddr indirect_base) noexcept {
    if (indirect_base == 0 || bytes == 0) {
        return;
    }
    constexpr u64 kIndirectWindowBytes = 1ull << 20;
    const u64 ind_end = (kIndirectWindowBytes > ~u64{0} - indirect_base)
                            ? ~u64{0}
                            : (indirect_base + kIndirectWindowBytes);
    const u64 dst_end = (bytes > ~u64{0} - dst_addr) ? ~u64{0} : (dst_addr + bytes);
    if (dst_addr < ind_end && indirect_base < dst_end) {
        NoteCpUnsyncedIndirect(self);
    }
}

[[nodiscard]] inline bool HasCpUnsyncedIndirect(const CommandProcessor* self) noexcept {
    return g_vo_indirect_guard.owner == self && g_vo_indirect_guard.has_unsynced_indirect;
}

inline void DrainDrawPipeFromCp(const CommandProcessor* self, Vulkan::Rasterizer* rast,
                                u32 reason) {
    if (g_vo_indirect_guard.owner == self) {
        g_vo_indirect_guard.has_unsynced_indirect = false;
    }
    BinePs4::Render()->rasterizer_drain_draw_pipe(rast, reason);
}

/// BB_CE_WATCH=addr (diagnostics): constant RAM dumps and WRITE_DATA packets over that address.
void WatchCommandWrite(const char* what, VAddr address, u64 bytes, const void* data) {
    static const VAddr watched = [] {
        const char* env = bb_env("BB_CE_WATCH");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    static std::atomic<u32> printed{0};
    if (!watched || watched < address || watched >= address + bytes ||
        printed.fetch_add(1, std::memory_order_relaxed) >= 3000) {
        return;
    }
    const auto* f = static_cast<const float*>(data) + (watched - address) / 4;
    std::printf("CE watch: gpu frame %llu %s %#llx+%llu: %g %g %g %g %g %g\n",
                (unsigned long long)BinePs4::Stats::LoadU64(BINE_STAT_GPU_FRAMES), what,
                (unsigned long long)address, (unsigned long long)bytes, f[0], f[1], f[2], f[3],
                f[4], f[5]);
}

/// The walk's non-sequential move, for the bad-packet report that may follow it.
void NoteJump(JumpInfo& jump, JumpInfo::Kind kind, const u32* from, u32 dwords) {
    jump.kind = kind;
    jump.from = from;
    jump.to = from + dwords;
    jump.dwords = dwords;
    jump.header = dwords != 0 ? from[0] : 0;
    for (u32 i = 0; i < 4; ++i) {
        jump.body[i] = i + 1 < dwords ? from[i + 1] : 0;
    }
}

/// BB_CP_JUMP_TRACE: which body layout the COND_EXECs use. A 3-body-dword packet is the form
/// before CIK, 4 the CIK/PS4 one; the first of each layout is printed once, the counts every 5 s.
void NoteCondExecForm(u32 body_words, const u32* packet, const u32* body) {
    static std::atomic<u32> seen{0};
    const u32 form = std::min(body_words, 15u);
    const u32 bit = 1u << form;
    if ((seen.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
        const auto word = [body, body_words](u32 i) { return i < body_words ? body[i] : 0u; };
        std::fprintf(stderr,
                     "COND_EXEC form: %u body dwords, first header %#x, body %08x %08x %08x "
                     "%08x\n",
                     body_words, packet[0], word(0), word(1), word(2), word(3));
    }
    static std::atomic<u64> three{0}, four{0}, other{0};
    if (body_words == 3) {
        three.fetch_add(1, std::memory_order_relaxed);
    } else if (body_words == 4) {
        four.fetch_add(1, std::memory_order_relaxed);
    } else {
        other.fetch_add(1, std::memory_order_relaxed);
    }
    static std::atomic<u64> last_ms{0};
    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    const u64 now = static_cast<u64>(std::chrono::duration<double, std::milli>(elapsed).count());
    u64 last = last_ms.load(std::memory_order_relaxed);
    if (now >= last + 5000 && last_ms.compare_exchange_strong(last, now)) {
        std::fprintf(stderr, "COND_EXEC forms so far: 3-word %llu, 4-word %llu, other %llu\n",
                     (unsigned long long)three.load(std::memory_order_relaxed),
                     (unsigned long long)four.load(std::memory_order_relaxed),
                     (unsigned long long)other.load(std::memory_order_relaxed));
    }
}
} // namespace

// ---- Submission start and end ----------------------------------------------------------------

template <bool Profile>
void CommandProcessor::BeginGraphics(Work& work) {
    const BinePs4::GameVkProfScope bine_begin_graphics_prof{
        BineVkProf::Bucket::BeginGraphics};
    work.started = true;
    const bool top = work.seq != NoSeq;
    if (top && rasterizer) {
        BinePs4::Render()->draw_prep_begin_submission(
            rasterizer, work.seq, regs.reg_array.data(), Gcn::Regs::NumRegs,
            gfx_reg_checksum);
    }
    if (Diagnostics::DcbStatsEnabled()) {
        Diagnostics::ScanDcb(work.dcb, 0);
    }
    cblock.Reset();
    // The constant engine first, so its constants are ready.
    if (!work.ccb.empty()) {
        work.ce.Push(work.ccb, 0);
        work.ce_started = true;
        RunConstantEngine<Profile>(work);
    }
    // BB_PM4_SELFTEST: test packets before and after the submission, as indirect buffers.
    Pm4SelfTest::Injection selftest{};
    if (top && Pm4SelfTest::Enabled()) {
        selftest = Pm4SelfTest::Next(
            u32(work.dcb.size()),
            {.sync_for_cpu_read = [this](VAddr address, u64 size) { SyncForCpuRead(address, size); },
             .predicated_skips = [this] { return predication.skipped; },
             .occlusion_events =
                 [this] {
                     return rasterizer ? BinePs4::Render()->rasterizer_occlusion_events(rasterizer)
                                       : 0;
                 },
             .submit_compute = [this](VAddr ring, u32 ring_dwords, VAddr read_pointer,
                                      std::span<const u32> words) {
                 const auto slot = asc_queues.insert(ring, reinterpret_cast<u32*>(read_pointer),
                                                     ring_dwords, 1u);
                 *asc_queues[slot].rptr = 0;
                 SubmitAsc(slot.index + 1, words);
             }});
    }
    if (!selftest.after.empty()) {
        work.walk.Push(selftest.after, 1);
    }
    const u32* guest_dcb = work.copy ? work.copy->guest_dcb : work.dcb.data();
    work.walk.Push(work.dcb, 0, top, guest_dcb);
    work.walk.levels[work.walk.top].stamp = work.stamp;
    work.walk.levels[work.walk.top].entered = true; // scanned and reset above
    if (rasterizer && BinePs4::GameVk()->on_demand_admit_enabled() != 0) {
        const u64 dcb_lo = reinterpret_cast<u64>(guest_dcb);
        const u64 dcb_hi = dcb_lo + u64(work.dcb.size()) * sizeof(u32);
        BinePs4::Render()->rasterizer_set_direct_cb_ranges(rasterizer, dcb_lo, dcb_hi, 0, 0);
    }
    if (!selftest.before.empty()) {
        work.walk.Push(selftest.before, 1);
    }
}

void SetMoreQueuedSubmitsHint(u32 count) noexcept;
bool SubmitCoalesceEnabled() noexcept;

template <bool Profile>
void CommandProcessor::EndGraphics(Work& work) {
    const bool coalesce = SubmitCoalesceEnabled();
    const u32 queued_now = num_submits.load(std::memory_order_relaxed);
    const u32 more_queued = queued_now > 1u ? queued_now - 1u : 0u;
    // A pending run of recorded same-pass spans is GPU work of this submission: it must execute
    // before constant-engine dumps or retirement when coalescing is disabled or the queue drains.
    if (rasterizer && (!coalesce || work.ce_started || more_queued == 0u)) {
        BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
    }
    // The constant engine's buffer to its end.
    {
        const BinePs4::GameVkProfScope bine_end_ce_prof{BineVkProf::Bucket::EndCe};
        while (work.ce_started && RunConstantEngine<Profile>(work) == Status::Wait) {
        }
    }
    if (work.seq == NoSeq) {
        return;
    }
    if (rasterizer) {
        {
            const BinePs4::GameVkProfScope bine_end_retire_prof{
                BineVkProf::Bucket::EndRetire};
            BinePs4::Render()->rasterizer_retire_submission(rasterizer);
        }
        {
            const BinePs4::GameVkProfScope bine_end_prep_prof{BineVkProf::Bucket::EndPrep};
            BinePs4::Render()->draw_prep_end_submission(rasterizer, 0);
        }
        {
            const BinePs4::GameVkProfScope bine_end_submit_prof{
                BineVkProf::Bucket::EndSubmit};
            SetMoreQueuedSubmitsHint(more_queued);
            BinePs4::Render()->rasterizer_submit_for_signals(rasterizer);
        }
    }
    if (BinePs4::Stats::LoadU64(BINE_STAT_ENABLED) != 0) {
        BinePs4::Stats::Add(BINE_STAT_SUBMISSIONS, 1);
        static const u64 rusage_interval_ns = []() -> u64 {
            const u64 default_us = bb_cpu_deck_opt() ? 500'000ull : 50'000ull;
            const char* raw = bb_env("BB_CP_RUSAGE_INTERVAL_US");
            if (raw == nullptr || raw[0] < '0' || raw[0] > '9') {
                return default_us * 1000ull;
            }
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(raw, &end, 10);
            if (end == raw || *end != '\0') {
                return default_us * 1000ull;
            }
            constexpr unsigned long long kMaxUs = (~0ull) / 1000ull;
            if (parsed > kMaxUs) {
                return ~0ull;
            }
            return u64(parsed) * 1000ull;
        }();
        bool sample_rusage = true;
        if (rusage_interval_ns > 0) {
            const u64 now_ns = static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
            if (last_rusage_ns != 0 && now_ns - last_rusage_ns < rusage_interval_ns) {
                sample_rusage = false;
            } else {
                last_rusage_ns = now_ns;
            }
        }
        if (sample_rusage) {
            if (rusage usage{}; getrusage(RUSAGE_THREAD, &usage) == 0) {
                BinePs4::Stats::StoreU64(BINE_STAT_GPU_USER_US, u64(usage.ru_utime.tv_sec) * 1000000 + usage.ru_utime.tv_usec);
                BinePs4::Stats::StoreU64(BINE_STAT_GPU_SYS_US, u64(usage.ru_stime.tv_sec) * 1000000 + usage.ru_stime.tv_usec);
                BinePs4::Stats::StoreU64(BINE_STAT_GPU_INVOL_SWITCHES, u64(usage.ru_nivcsw));
                BinePs4::Stats::StoreU64(BINE_STAT_GPU_VOL_SWITCHES, u64(usage.ru_nvcsw));
                BinePs4::Stats::StoreU64(BINE_STAT_GPU_MINOR_FAULTS, u64(usage.ru_minflt));
            }
        }
    }
    if (work.copy && BbFreeCheck::Enabled()) {
        Diagnostics::CheckSubmittedCopy(*work.copy, work.seq);
    }
}

// ---- The walk --------------------------------------------------------------------------------

CommandProcessor::CpFastPath CommandProcessor::FastPathMode() {
    static const CpFastPath mode = [] {
        const char* value = bb_env("BB_CP_FASTPATH");
        if (value != nullptr &&
            (value[0] == '0' || std::strcmp(value, "off") == 0 ||
             std::strcmp(value, "false") == 0)) {
            return CpFastPath::Off;
        }
        return value != nullptr && std::strcmp(value, "verify") == 0 ? CpFastPath::Verify
                                                                      : CpFastPath::On;
    }();
    return mode;
}

template <bool Profile>
bool CommandProcessor::FastPackets(Work& work, Level& level, CpFastPath mode) {
    const u32* const start_at = level.at;
    const u32* at = start_at;
    const u32* const end = level.end;
    const u32* stop_end = end;
    if (work.direct_spans != nullptr && level.depth == 0 && level.begin == work.dcb.data()) {
        const u32 cur_off = u32(at - level.begin);
        const u32 max_off = u32(end - level.begin);
        const u32 stop_off = BinePs4::GameVk()->fast_packets_stop_off(
            work.direct_spans, &work.next_direct_span, cur_off, max_off);
        if (stop_off >= cur_off && stop_off < max_off) {
            stop_end = level.begin + stop_off;
        }
    }
    // DirectProf::FastPackets == 8
    const BinePs4::GameVkProfScope bine_fast_packets_prof{BineVkProf::Bucket::FastPackets};
    // A packet that waited is tried again where the walk stopped; anywhere else the note is
    // stale (the game rewrote the packet the walk waited at away).
    if (work.waiting_at != nullptr && at != work.waiting_at) {
        work.waiting_at = nullptr;
    }
    const bool hash = rasterizer && BinePs4::Render()->draw_prep_enabled(rasterizer) != 0;
    static const bool cp_fast_loop_opt = !bb_env_off("BB_CP_FAST_LOOP_OPT");
    const bool gvd_verify_mode =
        !cp_fast_loop_opt || (BinePs4::GameVk()->verify_mode() != 0);
    const bool reg_obs_shadow = !cp_fast_loop_opt || BbGnmShadow::Enabled();
    const bool reg_obs_verify = !cp_fast_loop_opt || BbGnmVerify::Enabled();
    bool any = false;

    // Verify mode: the regular path's results, and the values before the packet (to restore).
    static thread_local std::vector<u32> saved_values;
    static thread_local std::vector<u32> wanted_values;

    Pm4ProfileScope<Profile> opcode_prof;
    const auto consume = [&](const u32* packet, u32 header, u32 words) {
        opcode_prof.Finish();
        level.prev_at = packet;
        level.prev_header = header; // as read and walked, not as memory holds it now
        at = packet + words;
        any = true;
    };
    const auto fast_write = [&](u32 index, const u32* values, u32 count) {
        if (count != 0 && index < Gcn::Regs::NumRegs) {
            const u32 sub_off = index & Gcn::kSubPageMask;
            const u32 c_base = Gcn::kSubPageBase[index >> Gcn::kSubPageShift];
            if (sub_off + count <= Gcn::kSubPageWords) {
                if (c_base >= Gcn::kCompactShGfxBase) {
                    FastCopyWords(regs.CompactData() + c_base + sub_off, values, count);
                }
            } else {
                regs.WritePm4Range(index, values, count);
            }
        }
        FastMarkWords(pipe_dirty, gfx_touched, index, count);
        ++reg_gen;
    };
    const auto apply = [&](const u32* packet, u32 body_words, u32 index, const u32* values,
                           u32 count, bool hints) {
        if (mode == CpFastPath::Verify) {
            saved_values.resize(count);
            for (u32 k = 0; k < count; ++k) {
                saved_values[k] = regs.ReadPm4(index + k);
            }
            const Gcn::RegDirty saved_dirty = pipe_dirty;
            const Gcn::RegTouched saved_touched = gfx_touched;
            const u64 saved_checksum = gfx_reg_checksum;
            const auto saved_cb = last_cb_extent;
            const auto saved_db = last_db_extent;
            // The regular path, as the reference.
            ApplyGraphicsRegisterPacket(regs, packet, gfx_reg_checksum, &pipe_dirty, &gfx_touched,
                                        hash, GuestPacket(level, packet));
            if (hints) {
                SetContextRegHints(packet + 1, body_words);
            }
            wanted_values.resize(count);
            for (u32 k = 0; k < count; ++k) {
                wanted_values[k] = regs.ReadPm4(index + k);
            }
            const Gcn::RegDirty wanted_dirty = pipe_dirty;
            const Gcn::RegTouched wanted_touched = gfx_touched;
            const u64 wanted_checksum = gfx_reg_checksum;
            const auto wanted_cb = last_cb_extent;
            const auto wanted_db = last_db_extent;
            // Back to the state before the packet, then the fast path.
            if (count != 0) {
                regs.WritePm4Range(index, saved_values.data(), count);
            }
            pipe_dirty = saved_dirty;
            gfx_touched = saved_touched;
            gfx_reg_checksum = saved_checksum;
            last_cb_extent = saved_cb;
            last_db_extent = saved_db;
            if (count != 0) {
                fast_write(index, values, count);
                BbGnmShadow::NoteRegisterPacket(index, count, GuestPacket(level, packet));
            }
            if (hash) {
                gfx_reg_checksum =
                    HashRegisterPacket(gfx_reg_checksum, packet, body_words + 1);
            }
            if (hints) {
                SetContextRegHints(packet + 1, body_words);
            }
            bool values_same = true;
            for (u32 k = 0; k < count; ++k) {
                if (regs.ReadPm4(index + k) != wanted_values[k]) {
                    values_same = false;
                    break;
                }
            }
            const bool dirty_same = pipe_dirty.blocks == wanted_dirty.blocks &&
                                    pipe_dirty.reset == wanted_dirty.reset;
            const bool touched_same = gfx_touched.marks.blocks == wanted_touched.marks.blocks &&
                                      gfx_touched.all == wanted_touched.all;
            const bool checksum_same = gfx_reg_checksum == wanted_checksum;
            const bool hints_same =
                std::memcmp(&last_cb_extent, &wanted_cb, sizeof(last_cb_extent)) == 0 &&
                last_db_extent.raw == wanted_db.raw;
            if (!(values_same && dirty_same && touched_same && checksum_same && hints_same)) {
                // The regular path is the reference: leave its result in place.
                if (count != 0) {
                    regs.WritePm4Range(index, wanted_values.data(), count);
                }
                pipe_dirty = wanted_dirty;
                gfx_touched = wanted_touched;
                gfx_reg_checksum = wanted_checksum;
                last_cb_extent = wanted_cb;
                last_db_extent = wanted_db;
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true)) {
                    std::fprintf(stderr,
                                 "BB_CP_FASTPATH=verify: mismatch in %#x (%u words), index %#x+%u: "
                                 "values %d, dirty %d, touched %d, checksum %d, hints %d\n",
                                 packet[0], body_words + 1, index, count, int(values_same),
                                 int(dirty_same), int(touched_same), int(checksum_same),
                                 int(hints_same));
                }
            }
            return;
        }
        if (count != 0) {
            fast_write(index, values, count);
            if (reg_obs_shadow || reg_obs_verify) {
                const u64 pkt_guest = GuestPacket(level, packet);
                if (reg_obs_shadow) {
                    BbGnmShadow::NoteRegisterPacket(index, count, pkt_guest);
                }
                if (reg_obs_verify) {
                    BbGnmVerify::OnRegisterPacket(index, values, count, pkt_guest);
                }
            }
        }
        if (hash) {
            gfx_reg_checksum = HashRegisterPacket(gfx_reg_checksum, packet, body_words + 1);
        }
        if (hints) {
            SetContextRegHints(packet + 1, body_words);
        }
    };
    const auto apply_one = [&](const u32* packet, u32 body_words, u32 index, u32 value) {
        apply(packet, body_words, index, &value, 1, false);
    };

    while (at < stop_end) {
        // Commands and a packet waiting to be tried again are the regular walk's work. A recorded
        // span under verification also needs the regular walk: it owns the end pointer the verifier
        // compares against, and FastPackets must not step past it.
        if (num_commands.load(std::memory_order_relaxed) != 0 || at == work.waiting_at ||
            (gvd_verify_mode && BinePs4::GameVk()->verify_armed() != 0)) {
            break;
        }
        const u32 header = *at;
        const u32 type = header >> 30;
        if (type == 2) { // filler padding, one dword
            ++at;
            any = true;
            continue;
        }
        if (type != 3) {
            break;
        }
        const Header h{header};
        const u32 body_words = h.BodyWords();
        if (at + 1 + body_words > stop_end) {
            break;
        }
        const u32* body = at + 1;
        bool stop = false;
        opcode_prof.Start(header, body);
        switch (h.Opcode()) {
        case Op::Nop:
            if (body_words == 1) {
                consume(at, header, 2);
                continue;
            }
            // A NOP with a payload the driver and the translator agree on does work (markers,
            // the flip): only the plain padding is skipped here.
            if (body[0] != NopPayload::PatchedFlip && body[0] != NopPayload::MarkerPush &&
                body[0] != NopPayload::ColorMarkerPush && body[0] != NopPayload::MarkerPop) {
                consume(at, header, 1 + body_words);
                continue;
            }
            stop = true;
            break;
        case Op::ContextControl:
        case Op::AcquireMem:
        case Op::PfpSyncMe:
            consume(at, header, 1 + body_words);
            continue;
        case Op::SetConfigReg:
        case Op::SetContextReg:
        case Op::SetShReg:
        case Op::SetUconfigReg: {
            const Op op = h.Opcode();
            const u32 bank = op == Op::SetConfigReg ? Bank::Config
                             : op == Op::SetContextReg ? Bank::Context
                             : op == Op::SetShReg     ? Bank::Sh
                                                      : Bank::Uconfig;
            if (op == Op::SetShReg && InComputeRange(body[0] & 0xFFFF)) {
                stop = true;
                break;
            }
            const u32 index = bank + (body[0] & 0xFFFF);
            const u32 count = body_words - 1;
            if (count != 0 && index + count > Gcn::Regs::NumRegs) {
                stop = true;
                break;
            }
            apply(at, body_words, index, body + 1, count, op == Op::SetContextReg);
            consume(at, header, 1 + body_words);
            continue;
        }
        case Op::IndexType:
            apply_one(at, body_words, Reg::VgtDmaIndexType, body[0]);
            consume(at, header, 1 + body_words);
            continue;
        case Op::NumInstances:
            apply_one(at, body_words, Reg::VgtNumInstances, body[0]);
            consume(at, header, 1 + body_words);
            continue;
        case Op::IndexBufferSize:
            apply_one(at, body_words, Reg::VgtNumIndices, body[0]);
            consume(at, header, 1 + body_words);
            continue;
        default:
            stop = true;
            break;
        }
        if (stop) {
            break;
        }
    }
    if (!any) {
        return false;
    }
    if (BinePs4::GameVk()->report_enabled() != 0) {
        BinePs4::GameVk()->note_dcb_dwords_fast_packets(u32(at - start_at));
    }
    level.at = at;
    return true;
}

void CommandProcessor::VerifyZeroCpDryRun(
    const Work& work, const Regs& pre_regs, const ComputeProgram& pre_cs,
    const std::array<CbDbExtent, Gcn::NUM_COLOR_BUFFERS>& pre_cb, CbDbExtent pre_db,
    VAddr pre_indirect, const ZeroCp::ZeroCpCeState& pre_ce) noexcept {
    if (!work.zero_cp_plan || !work.zero_cp_plan->Covered()) {
        return;
    }
    std::vector<u32> flat_sim(Gcn::Regs::NumRegs, 0u);
    for (u32 c_idx = Gcn::kCompactShGfxBase; c_idx < Gcn::Regs::CompactNumWords; ++c_idx) {
        const u32 pm4 = Gcn::CompactWordToPm4(c_idx);
        if (pm4 != 0u) {
            flat_sim[pm4] = pre_regs.CompactData()[c_idx];
        }
    }
    ComputeProgram sim_cs = pre_cs;
    std::array<u32, Gcn::NUM_COLOR_BUFFERS> sim_cb{};
    for (std::size_t i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        sim_cb[i] = pre_cb[i].raw;
    }
    u32 sim_db = pre_db.raw;
    u64 sim_ind = pre_indirect;
    ZeroCp::ZeroCpCeState sim_ce = pre_ce;

    ZeroCp::ReplayPlanState(*work.zero_cp_plan, flat_sim.data(),
                            flat_sim.size(), reinterpret_cast<u32*>(&sim_cs),
                            sizeof(ComputeProgram) / sizeof(u32), sim_cb.data(), &sim_db,
                            &sim_ind, &sim_ce, nullptr, nullptr);

    bool regs_ok = true;
    for (u32 c_idx = Gcn::kCompactShGfxBase; c_idx < Gcn::Regs::CompactNumWords; ++c_idx) {
        const u32 pm4 = Gcn::CompactWordToPm4(c_idx);
        if (pm4 != 0u && flat_sim[pm4] != regs.CompactData()[c_idx]) {
            regs_ok = false;
            break;
        }
    }
    const bool cs_ok =
        std::memcmp(&sim_cs, &queues[GfxQueueId].cs_state, sizeof(ComputeProgram)) == 0;
    bool cb_ok = (sim_db == last_db_extent.raw);
    for (std::size_t i = 0; i < Gcn::NUM_COLOR_BUFFERS; ++i) {
        cb_ok = cb_ok && (sim_cb[i] == last_cb_extent[i].raw);
    }
    const bool ind_ok = (sim_ind == indirect_args_addr);
    const bool ce_ok =
        std::memcmp(sim_ce.constant_ram.data(), constant_ram.data(), constant_ram.size()) == 0 &&
        sim_ce.ce_dst_base == cblock.ce_dst_base;

    const bool all_ok = regs_ok && cs_ok && cb_ok && ind_ok && ce_ok;
    ZeroCp::NoteAssemblerDryRunVerify(all_ok);
    if (!all_ok) {
        static std::atomic<u32> printed{0};
        if (printed.fetch_add(1, std::memory_order_relaxed) < 8u) {
            std::fprintf(stderr,
                         "BB_ZERO_CP_ASSEMBLER=dry_run mismatch on seq %llu: regs=%d cs=%d cb=%d "
                         "ind=%d ce=%d\n",
                         static_cast<unsigned long long>(work.seq), int(regs_ok), int(cs_ok),
                         int(cb_ok), int(ind_ok), int(ce_ok));
        }
    }
}

template <bool Profile>
CommandProcessor::Status CommandProcessor::RunZeroCpPlan(Work& work) {
    const ZeroCp::AssembledSubmissionPlan& plan = *work.zero_cp_plan;
    const bool top = work.seq != NoSeq;
    const bool prep_enabled = rasterizer && BinePs4::Render()->draw_prep_enabled(rasterizer) != 0;
    const bool need_reg_checksum = ZeroCp::AssemblerDryRun() || Pm4SelfTest::Enabled();
    const bool hash = prep_enabled && need_reg_checksum && !work.draw_prep_skipped &&
                      (work.copy != nullptr || plan.dcb_dwords == 0u);
    if (!work.started) {
        work.started = true;
        work.zero_cp_op_cursor = 0;
        work.zero_cp_hashed_slice = 0;
        work.zero_cp_hashed_off = plan.walk_slices.empty() ? 0u : plan.walk_slices[0].word_off;
        work.zero_cp_skip_reg_dcb_off = ~0u;
        if (hash && top) {
            BinePs4::Render()->draw_prep_begin_submission(
                rasterizer, work.seq, regs.reg_array.data(), Gcn::Regs::NumRegs,
                gfx_reg_checksum);
        }
        cblock.Reset();
    }
    const auto hash_range = [&](const u32* base, u32 start_off, u32 limit_off) noexcept {
        u32 off = start_off;
        while (off < limit_off) {
            const u32 hdr = base[off];
            if ((hdr >> 30) == 2u) {
                ++off;
                continue;
            }
            if ((hdr >> 30) != 3u) {
                break;
            }
            const Header h{hdr};
            const u32 bw = h.BodyWords();
            if (off + 1u + bw > limit_off) {
                break;
            }
            const u32* b = base + off + 1u;
            bool do_hash = false;
            switch (h.Opcode()) {
            case Op::ClearState:
            case Op::SetConfigReg:
            case Op::SetContextReg:
            case Op::SetUconfigReg:
            case Op::IndexType:
            case Op::DrawIndex2:
            case Op::DrawIndexOffset2:
            case Op::DrawIndexAuto:
            case Op::NumInstances:
            case Op::IndexBase:
            case Op::IndexBufferSize:
                do_hash = true;
                break;
            case Op::SetShReg:
                do_hash = (bw >= 1u) && !InComputeRange(b[0] & 0xFFFFu);
                break;
            case Op::EventWrite:
                do_hash = (bw >= 1u) && ((b[0] & 0x3Fu) == EventWrite::SoVgtStreamoutFlush);
                break;
            default:
                break;
            }
            if (do_hash) {
                gfx_reg_checksum = HashRegisterPacket(gfx_reg_checksum, base + off, bw + 1u);
            }
            off += 1u + bw;
        }
    };

    const auto advance_reg_checksum = [&](u32 target_slice, u32 target_off) noexcept {
        if (!hash) {
            return;
        }
        if (plan.walk_slices.empty()) {
            if (target_off > work.zero_cp_hashed_off) {
                const u32 lim = std::min<u32>(target_off, u32(work.dcb.size()));
                hash_range(work.dcb.data(), work.zero_cp_hashed_off, lim);
                work.zero_cp_hashed_off = lim;
            }
            return;
        }
        while (work.zero_cp_hashed_slice <= target_slice &&
               work.zero_cp_hashed_slice < plan.walk_slices.size()) {
            const ZeroCp::WalkSlice& ws = plan.walk_slices[work.zero_cp_hashed_slice];
            const u32* const base = ws.from_ib ? plan.ib_words.data() : work.dcb.data();
            const u32 slice_end = ws.word_off + ws.dwords;
            const u32 start_off = std::max(work.zero_cp_hashed_off, ws.word_off);
            const u32 limit_off =
                (work.zero_cp_hashed_slice < target_slice) ? slice_end
                                                           : std::min(target_off, slice_end);
            if (limit_off > start_off) {
                hash_range(base, start_off, limit_off);
            }
            if (work.zero_cp_hashed_slice < target_slice) {
                ++work.zero_cp_hashed_slice;
                work.zero_cp_hashed_off =
                    (work.zero_cp_hashed_slice < plan.walk_slices.size())
                        ? plan.walk_slices[work.zero_cp_hashed_slice].word_off
                        : 0u;
            } else {
                work.zero_cp_hashed_off = limit_off;
                break;
            }
        }
    };

    const u32* const guest_dcb = work.copy ? work.copy->guest_dcb : work.dcb.data();
    const auto make_op_level = [&](const ZeroCp::PlanOp& op) noexcept -> Level {
        const u32 slice_idx = u32(op.slice_info >> 1);
        const bool from_ib = (op.slice_info & ZeroCp::kPlanOpFromIb) != 0u;
        if (!from_ib || slice_idx >= plan.walk_slices.size()) {
            return Level{work.dcb.data(), work.dcb.data(), work.dcb.data() + work.dcb.size(),
                         0,               hash && top,     true,
                         nullptr,         0,               0,
                         guest_dcb,       work.stamp,      {}};
        }
        const ZeroCp::WalkSlice& ws = plan.walk_slices[slice_idx];
        const u32* const ib_begin = plan.ib_words.data() + ws.ib_frame_off;
        return Level{ib_begin,
                     ib_begin,
                     ib_begin + ws.ib_frame_dwords,
                     int(ws.depth),
                     false,
                     true,
                     nullptr,
                     0,
                     0,
                     reinterpret_cast<const u32*>(ws.ib_frame_guest_va),
                     work.stamp,
                     {}};
    };

    for (; work.zero_cp_op_cursor < plan.ops.size(); ++work.zero_cp_op_cursor) {
        if (num_commands.load(std::memory_order_relaxed) != 0 && rasterizer != nullptr) {
            BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
        }
        RunCommands();
        const ZeroCp::PlanOp& op = plan.ops[work.zero_cp_op_cursor];
        const u32 op_slice = u32(op.slice_info >> 1);
        const bool op_from_ib = (op.slice_info & ZeroCp::kPlanOpFromIb) != 0u;
        if (work.zero_cp_skip_reg_dcb_off != ~0u && op.kind != ZeroCp::PlanOpKind::ApplyRegSegment &&
            op.dcb_off > work.zero_cp_skip_reg_dcb_off) {
            work.zero_cp_skip_reg_dcb_off = ~0u;
        }
        switch (op.kind) {
        case ZeroCp::PlanOpKind::ClearState:
            Gcn::ResetRegs(regs, gfx_touched);
            pipe_dirty.Clear();
            pipe_dirty.reset = true;
            ++reg_gen;
            break;

        case ZeroCp::PlanOpKind::ApplyRegSegment: {
            if (work.zero_cp_skip_reg_dcb_off != ~0u) {
                const u32 skip_off = work.zero_cp_skip_reg_dcb_off;
                work.zero_cp_skip_reg_dcb_off = ~0u;
                if (op.dcb_off == skip_off) {
                    break;
                }
            }
            static const bool coalesce_reg_gen = !bb_env_off("BB_GPUCOMM_SPAN_FAST");
            const std::size_t end = std::size_t(op.aux0) + op.aux1;
            bool seg_reg_changed = false;
            for (std::size_t k = op.aux0; k < end && k < plan.reg_deltas.size(); ++k) {
                const auto& d = plan.reg_deltas[k];
                if (d.word < Gcn::Regs::NumRegs && regs.reg_array[d.word] != d.value) {
                    regs.reg_array[d.word] = d.value;
                    FastMarkWords(pipe_dirty, gfx_touched, d.word, 1);
                    if (coalesce_reg_gen) {
                        seg_reg_changed = true;
                    } else {
                        ++reg_gen;
                    }
                }
            }
            if (seg_reg_changed) {
                ++reg_gen;
            }
            break;
        }

        case ZeroCp::PlanOpKind::ApplyExtentSegment: {
            const std::size_t end = std::size_t(op.aux0) + op.aux1;
            for (std::size_t k = op.aux0; k < end && k < plan.extent_hints.size(); ++k) {
                const auto& h = plan.extent_hints[k];
                if (h.is_db != 0u) {
                    last_db_extent.raw = h.raw_extent;
                } else if (h.slot < Gcn::NUM_COLOR_BUFFERS) {
                    last_cb_extent[h.slot].raw = h.raw_extent;
                }
            }
            break;
        }

        case ZeroCp::PlanOpKind::ApplyCsSegment: {
            auto* cs_dst = reinterpret_cast<u32*>(&queues[GfxQueueId].cs_state);
            const std::size_t end = std::size_t(op.aux0) + op.aux1;
            for (std::size_t k = op.aux0; k < end && k < plan.cs_deltas.size(); ++k) {
                const auto& d = plan.cs_deltas[k];
                if (d.cs_word < ComputeWords) {
                    cs_dst[d.cs_word] = d.value;
                }
            }
            break;
        }

        case ZeroCp::PlanOpKind::SetIndirectArgsBase:
            indirect_args_addr = op.a0;
            break;

        case ZeroCp::PlanOpKind::PredicatedDrawSkipped:
            advance_reg_checksum(op_slice, op.dcb_off);
            predication.evaluated = true;
            predication.skip = true;
            predication.skipped += op.aux0;
            if (hash && top) {
                for (u32 d = 0; d < op.aux1; ++d) {
                    (void)BinePs4::Render()->draw_prep_next_draw(rasterizer);
                }
            }
            break;

        case ZeroCp::PlanOpKind::CcbDump: {
            const VAddr address = op.a0;
            const u32 bytes = op.aux1;
            const u8* from = plan.ccb_staging_bytes.data() + op.aux0;
            if (BbCeStats::Enabled()) {
                BbCeStats::NoteDump(address, bytes);
            }
            if (rasterizer) {
                static const bool flush_spans = !bb_env_off("BB_ZERO_CP_FLUSH_SPANS");
                if (flush_spans) {
                    BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
                }
                BinePs4::Render()->rasterizer_flush_post_thread(rasterizer);
                BinePs4::Render()->rasterizer_note_const_ram_dump(rasterizer, 0, nullptr, 0);
                BinePs4::Render()->rasterizer_note_ready_ce_dump(rasterizer, address, bytes);
                BinePs4::Render()->rasterizer_wait_for_pending_reads(rasterizer, address, bytes);
            }
            WatchCommandWrite("ZeroCpDumpConstRam", address, bytes, from);
            BbFreeCheck::Check(address, bytes, from, BbFreeCheck::ConstRam);
            BbGameAsync::BeginGpuMemWrite();
            std::memcpy(reinterpret_cast<void*>(address), from, bytes);
            BbGameAsync::EndGpuMemWrite();
            BbHotConsts::NoteConstRamWrite(address, bytes);
            BinePs4::ChunkEpoch::Bump(address, bytes);
            if (rasterizer) {
                BinePs4::Render()->rasterizer_note_stream_write(rasterizer, address, bytes);
                BinePs4::Render()->rasterizer_note_command_write_in_order(rasterizer, address,
                                                                          from, bytes);
                BinePs4::Ready()->ce_ring_record_dump(address, from, bytes);
            }
            break;
        }

        case ZeroCp::PlanOpKind::ExecuteSpan: {
            const ZeroCp::ZeroCpSpanSlice& sp = plan.spans[op.aux0];
            advance_reg_checksum(op_slice, sp.dcb_off);
            const u32 span_aux_off =
                (work.zero_cp_op_cursor < plan.op_aux_offs.size())
                    ? plan.op_aux_offs[work.zero_cp_op_cursor]
                    : ~0u;
            u32 next_aux_off = u32(plan.aux_words.size());
            if (span_aux_off != ~0u) {
                for (std::size_t k = work.zero_cp_op_cursor + 1u; k < plan.op_aux_offs.size();
                     ++k) {
                    if (plan.op_aux_offs[k] != ~0u) {
                        next_aux_off = plan.op_aux_offs[k];
                        break;
                    }
                }
            }
            const bool use_staged_span =
                !op_from_ib && work.copy == nullptr && span_aux_off != ~0u &&
                next_aux_off >= span_aux_off && next_aux_off <= plan.aux_words.size() &&
                (next_aux_off - span_aux_off) >= sp.dwords;
            const bool have_immutable_words =
                op_from_ib || work.copy != nullptr || use_staged_span;
            const u32* const base_words = op_from_ib ? plan.ib_words.data() : work.dcb.data();
            const u32 total_words =
                op_from_ib ? u32(plan.ib_words.size()) : u32(work.dcb.size());
            const u32* const span_ptr =
                use_staged_span
                    ? (plan.aux_words.data() + span_aux_off)
                    : (have_immutable_words ? (base_words + sp.dcb_off) : nullptr);
            const u32 max_rem =
                use_staged_span ? (next_aux_off - span_aux_off) : (total_words - sp.dcb_off);
            BineGvdSpanInfo span_info{};
            void* span_handle = nullptr;
            if (!op_from_ib && work.direct_spans != nullptr) {
                span_handle = BinePs4::GameVk()->try_take_submit_span(
                    work.direct_spans, &work.next_direct_span, sp.dcb_off, span_ptr, max_rem,
                    &span_info);
            } else {
                span_handle = BinePs4::GameVk()->try_take_span(
                    op.a0, span_ptr, max_rem, work.stamp, &span_info);
            }
            bool executed = false;
            if (span_handle != nullptr) {
                if (rasterizer != nullptr &&
                    BinePs4::GameVk()->try_execute_span(
                        rasterizer, this, regs.reg_array.data(), Gcn::Regs::NumRegs,
                        span_handle, &span_info) != 0) {
                    executed = true;
                    BinePs4::Render()->rasterizer_note_stream_work(rasterizer, 0u);
                    for (u32 pi = 0; pi < span_info.preamble_delta_count; ++pi) {
                        const u32 word = span_info.preamble_deltas[pi].word;
                        if (word < Gcn::Regs::NumRegs) {
                            FastMarkWords(pipe_dirty, gfx_touched, word, 1);
                        }
                    }
                    advance_reg_checksum(op_slice, sp.dcb_off + sp.dwords);
                    if (hash && !op_from_ib && top) {
                        for (u32 d = 0; d < span_info.draws; ++d) {
                            (void)BinePs4::Render()->draw_prep_next_draw(rasterizer);
                        }
                    }
                    if (BinePs4::GameVk()->report_enabled() != 0) {
                        BinePs4::GameVk()->note_dcb_dwords_skipped(sp.dwords);
                    }
                    BinePs4::GameVk()->release_unused_span(span_handle);
                } else {
                    BinePs4::GameVk()->release_unused_span(span_handle);
                }
            }
            if (!executed) {
                if (rasterizer != nullptr) {
                    BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
                }
                const u32* fallback_ptr = span_ptr;
                u32 fallback_rem = max_rem;
                bool can_fallback = have_immutable_words;
                if (!can_fallback && !op_from_ib && sp.dcb_off + sp.dwords <= work.dcb.size()) {
                    const u32* const live_ptr = work.dcb.data() + sp.dcb_off;
                    const u32 first_type = live_ptr[0] >> 30;
                    if (first_type == 2u || first_type == 3u) {
                        fallback_ptr = live_ptr;
                        fallback_rem = u32(work.dcb.size()) - sp.dcb_off;
                        can_fallback = true;
                    }
                }
                if (can_fallback) {
                    Level synth_level =
                        use_staged_span
                            ? Level{fallback_ptr,
                                    fallback_ptr,
                                    fallback_ptr + fallback_rem,
                                    0,
                                    hash && top,
                                    true,
                                    nullptr,
                                    0,
                                    0,
                                    reinterpret_cast<const u32*>(op.a0),
                                    work.stamp,
                                    {}}
                            : make_op_level(op);
                    synth_level.at = fallback_ptr;
                    const u32* const span_end = fallback_ptr + sp.dwords;
                    while (synth_level.at < span_end) {
                        const u32 shdr = *synth_level.at;
                        if ((shdr >> 30) == 2u) {
                            ++synth_level.at;
                            continue;
                        }
                        const u32 sbw = Header{shdr}.BodyWords();
                        BbGnmShadow::SetPortTaskContext(work.stamp,
                                                        GuestPacket(synth_level, synth_level.at));
                        (void)Graphics<Profile>(work, synth_level, synth_level.at, sbw);
                        synth_level.at += 1u + sbw;
                    }
                    work.zero_cp_hashed_slice = op_slice;
                    work.zero_cp_hashed_off = sp.dcb_off + sp.dwords;
                    work.zero_cp_skip_reg_dcb_off = sp.dcb_off + sp.dwords;
                }
                // When `work.copy == nullptr`, leaving `zero_cp_skip_reg_dcb_off == ~0u` lets the
                // immediately following `ApplyRegSegment` + `ApplyExtentSegment` ops conserve
                // `cp.regs` and `last_cb/db_extent` without dereferencing reused guest ring memory.
            }
            break;
        }

        case ZeroCp::PlanOpKind::DispatchDirect:
        case ZeroCp::PlanOpKind::DispatchIndirect:
        case ZeroCp::PlanOpKind::DrawIndirect:
        case ZeroCp::PlanOpKind::InlinePredicatedDraw:
        case ZeroCp::PlanOpKind::InlineDraw:
        case ZeroCp::PlanOpKind::EventWriteOcclusion:
        case ZeroCp::PlanOpKind::EventWriteEos:
        case ZeroCp::PlanOpKind::EventWriteEop:
        case ZeroCp::PlanOpKind::ReleaseMem:
        case ZeroCp::PlanOpKind::DmaData:
        case ZeroCp::PlanOpKind::WriteDataInline:
        case ZeroCp::PlanOpKind::CopyData:
        case ZeroCp::PlanOpKind::MemSemaphoreSignal:
        case ZeroCp::PlanOpKind::WaitRegMem:
        case ZeroCp::PlanOpKind::PrepareFlip:
        case ZeroCp::PlanOpKind::MarkerOp:
        case ZeroCp::PlanOpKind::SetPredication: {
            static const bool zcp_repaired_draws = bb_env_on("BB_REPAIRED_DRAWS");
            skip_repaired_work = work.copy && work.copy->repaired && !zcp_repaired_draws;
            const u32 aux_off =
                (work.zero_cp_op_cursor < plan.op_aux_offs.size())
                    ? plan.op_aux_offs[work.zero_cp_op_cursor]
                    : ~0u;
            const bool have_staged_pkt = (aux_off != ~0u && aux_off < plan.aux_words.size());
            const u32* const pkt =
                have_staged_pkt
                    ? (plan.aux_words.data() + aux_off)
                    : ((op_from_ib ? plan.ib_words.data() : work.dcb.data()) + op.dcb_off);
            const u32 bw = Header{pkt[0]}.BodyWords();
            const u32* const body = pkt + 1u;
            u64 gva = 0;
            if (op_slice < plan.walk_slices.size()) {
                const auto& ws = plan.walk_slices[op_slice];
                gva = ws.ib_frame_guest_va + u64(op.dcb_off - ws.ib_frame_off) * sizeof(u32);
            } else {
                const u32* const guest_base = work.copy ? work.copy->guest_dcb : work.dcb.data();
                gva = reinterpret_cast<u64>(guest_base + op.dcb_off);
            }
            const auto prepare_self_op = [&](Op raw_op, bool is_noop_dma = false,
                                           bool keep_pending_batch = false) -> bool {
                advance_reg_checksum(op_slice, op.dcb_off);
                if (rasterizer != nullptr && !keep_pending_batch) {
                    BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
                }
                BbGnmShadow::SetPortTaskContext(work.stamp, gva);
                const bool is_retry = (work.waiting_at != nullptr && work.waiting_at == pkt);
                if (!is_retry && rasterizer != nullptr && !Pipelined(raw_op) && !is_noop_dma) {
                    DrainDrawPipeFromCp(this, rasterizer, u32(raw_op));
                }
                work.waiting_at = nullptr;
                if (rasterizer != nullptr && raw_op != Op::DrawIndex2 &&
                    raw_op != Op::DrawIndexOffset2 && raw_op != Op::DrawIndexAuto) {
                    BinePs4::Render()->rasterizer_flush_post_thread(rasterizer);
                }
                return is_retry;
            };
            bool count_non_draw = true;
            switch (op.kind) {
            case ZeroCp::PlanOpKind::DispatchDirect: {
                (void)prepare_self_op(Op::DispatchDirect);
                if (!skip_repaired_work) {
                    auto& cs = GetCsRegs();
                    cs.dim_x = u32(op.a0);
                    cs.dim_y = u32(op.a0 >> 32);
                    cs.dim_z = op.aux0;
                    cs.dispatch_initiator = op.aux1;
                    if (rasterizer && (cs.dispatch_initiator & 1u)) {
                        const void* at = reinterpret_cast<const void*>(gva);
                        ScopeMarker(rasterizer, "gfx:{}:DispatchDirect", fmt::make_format_args(at),
                                    [&] {
                                        BinePs4::Render()->rasterizer_dispatch_direct(rasterizer,
                                                                                      nullptr, 0);
                                    });
                    }
                }
                break;
            }
            case ZeroCp::PlanOpKind::DispatchIndirect: {
                (void)prepare_self_op(Op::DispatchIndirect);
                if (!skip_repaired_work && rasterizer && (GetCsRegs().dispatch_initiator & 1u)) {
                    NoteCpUnsyncedIndirect(this);
                    const void* at = reinterpret_cast<const void*>(gva);
                    ScopeMarker(rasterizer, "gfx:{}:DispatchIndirect", fmt::make_format_args(at),
                                [&] {
                                    BinePs4::Render()->rasterizer_dispatch_indirect(
                                        rasterizer, indirect_args_addr, op.aux0, 3 * sizeof(u32),
                                        nullptr, 0);
                                });
                }
                break;
            }
            case ZeroCp::PlanOpKind::DrawIndirect: {
                count_non_draw = false;
                const Op dop = static_cast<Op>(op.flags);
                (void)prepare_self_op(dop);
                if (!skip_repaired_work && rasterizer != nullptr) {
                    NoteCpUnsyncedIndirect(this);
                    const auto draw = DrawIndirect::From(body, bw);
                    const bool indexed = dop != Op::DrawIndirect && dop != Op::DrawIndirectMulti;
                    u32 stride = indexed ? 20u : 16u;
                    u32 count = 1u;
                    u64 count_address = 0u;
                    if (dop == Op::DrawIndirectMulti || dop == Op::DrawIndexIndirectMulti) {
                        count = draw.Count();
                        stride = draw.Stride();
                    } else if (dop == Op::DrawIndexIndirectCountMulti) {
                        count = draw.MaxCount();
                        stride = draw.CountStride();
                        count_address = draw.CountInMemory() ? draw.CountAddress() : 0u;
                    }
                    NoteReadyTargets();
                    const void* at = reinterpret_cast<const void*>(gva);
                    ScopeMarker(rasterizer, "gfx:{}:DrawIndirect", fmt::make_format_args(at), [&] {
                        BinePs4::Render()->rasterizer_draw_indirect(
                            rasterizer, indexed ? 1 : 0, indirect_args_addr, draw.DataOffset(),
                            stride, count, count_address, draw.BaseVertexLoc(),
                            draw.StartInstanceLoc(), gva, work.stamp);
                    });
                }
                break;
            }
            case ZeroCp::PlanOpKind::InlinePredicatedDraw:
        case ZeroCp::PlanOpKind::InlineDraw: {
                count_non_draw = false;
                const Op dop = static_cast<Op>(op.aux0);
                const u64 draw_gva = op.a0 != 0 ? op.a0 : gva;
                (void)prepare_self_op(dop);
                if (rasterizer != nullptr) {
                    void* prepared = (hash && !op_from_ib && top)
                                         ? BinePs4::Render()->draw_prep_next_draw(rasterizer)
                                         : nullptr;
                    if (!skip_repaired_work) {
                        if (BinePs4::GameVk()->on_demand_admit_enabled() != 0) {
                            const u64 dcb_lo = reinterpret_cast<u64>(guest_dcb);
                            const u64 dcb_hi = dcb_lo + u64(work.dcb.size()) * sizeof(u32);
                            if (op_slice < plan.walk_slices.size() &&
                                plan.walk_slices[op_slice].depth != 0) {
                                const auto& ws = plan.walk_slices[op_slice];
                                const u64 ib_lo = ws.ib_frame_guest_va;
                                const u64 ib_hi = ib_lo + u64(ws.ib_frame_dwords) * sizeof(u32);
                                BinePs4::Render()->rasterizer_set_direct_cb_ranges(
                                    rasterizer, dcb_lo, dcb_hi, ib_lo, ib_hi);
                            } else {
                                BinePs4::Render()->rasterizer_set_direct_cb_ranges(
                                    rasterizer, dcb_lo, dcb_hi, 0, 0);
                            }
                        }
                        NoteReadyTargets();
                        const void* at = reinterpret_cast<const void*>(draw_gva);
                        if (dop == Op::DrawIndex2) {
                            ScopeMarker(
                                rasterizer, "gfx:{}:DrawIndex2", fmt::make_format_args(at), [&] {
                                    BinePs4::Render()->rasterizer_draw(
                                        rasterizer, 1, 0, prepared, draw_gva, work.stamp,
                                        regs.reg_array.data(), Gcn::Regs::NumRegs);
                                });
                        } else if (dop == Op::DrawIndexOffset2) {
                            const u32 idx_off = bw >= 2u ? body[1] : 0u;
                            ScopeMarker(
                                rasterizer, "gfx:{}:DrawIndexOffset2", fmt::make_format_args(at),
                                [&] {
                                    BinePs4::Render()->rasterizer_draw(
                                        rasterizer, 1, idx_off, prepared, draw_gva, work.stamp,
                                        regs.reg_array.data(), Gcn::Regs::NumRegs);
                                });
                        } else {
                            ScopeMarker(
                                rasterizer, "gfx:{}:DrawIndexAuto", fmt::make_format_args(at), [&] {
                                    BinePs4::Render()->rasterizer_draw(
                                        rasterizer, 0, 0, prepared, draw_gva, work.stamp,
                                        regs.reg_array.data(), Gcn::Regs::NumRegs);
                                });
                        }
                    }
                }
                break;
            }
            case ZeroCp::PlanOpKind::EventWriteOcclusion: {
                static const bool keep_dma = !bb_env_off("BB_GAME_VK_DIRECT_BATCH_KEEP_DMA");
                const bool can_keep =
                    keep_dma &&
                    (IsNonOcclusionEventWrite(body, bw) ||
                     (rasterizer != nullptr && BinePs4::GameVk()->occlusion_batch_enabled() != 0 &&
                      BinePs4::Render()->rasterizer_occlusion_translated() != 0 &&
                      BinePs4::Render()->rasterizer_can_batch_occlusion_event(
                          rasterizer, nullptr, 0) != 0));
                (void)prepare_self_op(Op::EventWrite, false, can_keep);
                const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
                const VAddr occ_addr = op.a0;
                BbGnmAdmitContracts::NoteGpuCommandWrite(occ_addr, u64(num_counter_pairs) * 16u);
                if (rasterizer && BinePs4::Render()->rasterizer_occlusion_translated() != 0) {
                    if (BinePs4::GameVk()->occlusion_batch_enabled() == 0 ||
                        BinePs4::Render()->rasterizer_enqueue_pending_game_vk_occlusion(
                            rasterizer, occ_addr, num_counter_pairs) == 0) {
                        const Tasks::ZpassEvent zpass{occ_addr, num_counter_pairs};
                        BinePs4::Render()->rasterizer_run_in_order(
                            rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::ZpassDoneTask),
                            &zpass, sizeof(zpass), BinePs4::Toggle::PipelinedMemoryWrites, 0);
                    }
                } else {
                    constexpr u64 Valid = 0x8000000000000000ull;
                    constexpr u64 StepCnt = 0x2FFFFFFull;
                    auto* counters = reinterpret_cast<u64*>(occ_addr);
                    for (u32 ci = 0; ci < num_counter_pairs; ++ci, counters += 2) {
                        *counters = pixel_counter | Valid;
                        if (rasterizer) {
                            BinePs4::Render()->rasterizer_note_late_command_write(
                                rasterizer, reinterpret_cast<VAddr>(counters), counters,
                                sizeof(u64));
                        }
                    }
                    pixel_counter += StepCnt;
                }
                break;
            }
            case ZeroCp::PlanOpKind::EventWriteEos: {
                (void)prepare_self_op(Op::EventWriteEos);
                const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
                const auto eos = EventWriteEos::From(body);
                if (BbFreeCheck::Enabled()) {
                    const auto* gptr = reinterpret_cast<const u32*>(gva);
                    BbFreeCheck::NoteFenceDecoded(eos.Address(), eos.Value(), gptr, gptr, work.seq);
                }
                BbGnmAdmitContracts::NoteGpuCommandWrite(eos.Address(), 16);
                if (rasterizer &&
                    BinePs4::Render()->rasterizer_run_in_order(
                        rasterizer,
                        reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::EventWriteEosTask), &eos,
                        sizeof(eos), BinePs4::Toggle::PipelinedTasks, 0) != 0) {
                    NotePendingEos(eos);
                }
                break;
            }
            case ZeroCp::PlanOpKind::EventWriteEop: {
                (void)prepare_self_op(Op::EventWriteEop);
                const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
                const auto eop = EventWriteEop::From(body);
                if (BbFreeCheck::Enabled()) {
                    const auto* gptr = reinterpret_cast<const u32*>(gva);
                    BbFreeCheck::NoteFenceDecoded(eop.Address(), eop.Value(), gptr, gptr, work.seq);
                }
                if (eop.Data() != DataSel::None) {
                    BbGnmAdmitContracts::NoteGpuCommandWrite(
                        eop.Address(), eop.Data() == DataSel::Data32 ? 4 : 8);
                }
                if (!rasterizer) {
                    Tasks::SignalEop(eop, 0);
                } else if (BinePs4::Render()->rasterizer_run_in_order(
                               rasterizer,
                               reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::EventWriteEopTask),
                               &eop, sizeof(eop), BinePs4::Toggle::PipelinedTasks, 0) != 0) {
                    NotePendingEop(eop);
                }
                break;
            }
            case ZeroCp::PlanOpKind::ReleaseMem: {
                (void)prepare_self_op(Op::ReleaseMem);
                const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
                const auto release = ReleaseMem::From(body);
                ReleaseMemory(release, 0u);
                if (release.Data() == DataSel::Data32 || release.Data() == DataSel::Data64) {
                    DropReachedFences();
                    NotePending(release.Address(), release.Value64(),
                                release.Data() == DataSel::Data32 ? 4 : 8, true);
                }
                break;
            }
            case ZeroCp::PlanOpKind::DmaData: {
                const auto dma = DmaData::From(body);
                static const bool keep_dma = !bb_env_off("BB_GAME_VK_DIRECT_BATCH_KEEP_DMA");
                static const bool defer_prepass_dma =
                    bb_env_on("BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA");
                const bool noop_dma = dma.DstLow() == 0x3022C || IsNoOpDmaData(body, bw);
                const bool keep_open =
                    keep_dma && (IsNoOpDmaData(body, bw) ||
                                 (defer_prepass_dma && dma.DstIsMemory() && !dma.DstRegister()));
                (void)prepare_self_op(Op::DmaData, noop_dma, keep_open);
                const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
                if (dma.DstLow() != 0x3022C && rasterizer != nullptr) {
                    if (BbCeStats::Enabled() && dma.DstIsMemory()) {
                        BbCeStats::NoteWrite(BbCeStats::Dma, dma.DstAddress(), dma.Bytes());
                    }
                    if (dma.SrcIsMemory()) {
                        BinePs4::Render()->rasterizer_note_pending_read(
                            rasterizer, dma.SrcAddress(), dma.Bytes());
                    }
                    if (dma.DstIsMemory()) {
                        BbGnmAdmitContracts::NoteGpuCommandWrite(dma.DstAddress(), dma.Bytes());
                        BbGameAsync::BeginGpuMemWrite();
                        BinePs4::ChunkEpoch::Bump(dma.DstAddress(), dma.Bytes());
                    }
                    const bool queued =
                        BinePs4::Render()->rasterizer_run_in_order(
                            rasterizer,
                            reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::DmaDataTask), &dma,
                            sizeof(dma), BinePs4::Toggle::PipelinedMemoryWrites, 0) != 0;
                    if (dma.DstIsMemory()) {
                        BbGameAsync::EndGpuMemWrite();
                    }
                    if (queued && dma.DstIsMemory()) {
                        NoteCpPotentialIndirectWrite(this, dma.DstAddress(), dma.Bytes(),
                                                     indirect_args_addr);
                        BinePs4::Render()->rasterizer_note_pending_gpu_write(
                            rasterizer, dma.DstAddress(), dma.Bytes());
                    }
                    if (dma.DstIsMemory()) {
                        BinePs4::Render()->rasterizer_note_copy_into_memory(
                            rasterizer, dma.DstAddress(), dma.Bytes());
                    }
                }
                break;
            }
            case ZeroCp::PlanOpKind::WriteDataInline: {
                (void)prepare_self_op(Op::WriteData);
                const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
                const VAddr address = op.a0;
                const u32 bytes = op.aux0;
                const u32* values = WriteData::Data(body);
                BbGnmAdmitContracts::NoteGpuCommandWrite(address, bytes);
                if (!rasterizer) {
                    BbFreeCheck::Check(address, bytes, values, BbFreeCheck::WriteData);
                    BbGameAsync::BeginGpuMemWrite();
                    BinePs4::ChunkEpoch::Bump(address, bytes);
                    std::memcpy(reinterpret_cast<void*>(address), values, bytes);
                    BbGameAsync::EndGpuMemWrite();
                } else {
                    if (BbCeStats::Enabled()) {
                        BbCeStats::NoteWrite(BbCeStats::WriteData, address, bytes);
                    }
                    BbWriteLog::NoteIntent(address, values, bytes, BbWriteLog::WriteDataIntent);
                    WatchCommandWrite("WriteData", address, bytes, values);
                    BbGameAsync::BeginGpuMemWrite();
                    BinePs4::ChunkEpoch::Bump(address, bytes);
                    const bool queued =
                        BinePs4::Render()->rasterizer_run_in_order(
                            rasterizer,
                            reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::WriteDataTask), pkt,
                            (bw + 1u) * sizeof(u32), BinePs4::Toggle::PipelinedMemoryWrites, 0) != 0;
                    BbGameAsync::EndGpuMemWrite();
                    if (queued) {
                        NoteCpPotentialIndirectWrite(this, address, bytes, indirect_args_addr);
                        NotePendingWrite(address, values, bytes);
                        BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, address,
                                                                             bytes);
                    }
                }
                break;
            }
            case ZeroCp::PlanOpKind::CopyData: {
                (void)prepare_self_op(Op::CopyData);
                const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
                CopyData(body);
                break;
            }
            case ZeroCp::PlanOpKind::MemSemaphoreSignal: {
                (void)prepare_self_op(Op::MemSemaphore);
                const auto semaphore = MemSemaphore::From(body);
                BbGnmAdmitContracts::NoteGpuCommandWrite(
                    reinterpret_cast<u64>(semaphore.Address()), sizeof(u64));
                if (rasterizer && MemSemaphoreInOrder()) {
                    BinePs4::Render()->rasterizer_run_in_order(
                        rasterizer,
                        reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::MemSemaphoreSignalTask),
                        &semaphore, sizeof(semaphore), BinePs4::Toggle::PipelinedTasks, 0);
                } else {
                    semaphore.Signal();
                }
                break;
            }
            case ZeroCp::PlanOpKind::WaitRegMem: {
                const bool is_retry = prepare_self_op(Op::WaitRegMem);
                if (!WaitRegMemGraphics(work, body, is_retry)) {
                    work.waiting_at = pkt;
                    return Status::Wait;
                }
                break;
            }
            case ZeroCp::PlanOpKind::PrepareFlip: {
                (void)prepare_self_op(Op::Nop);
                if (rasterizer) {
                    BinePs4::Render()->rasterizer_run_in_order(
                        rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::FlipTask), pkt,
                        sizeof(u32), BinePs4::Toggle::PipelinedMemoryWrites, 0);
                } else {
                    BbIrq::Raise(BbIrq::Line::GfxFlip);
                }
                break;
            }
            case ZeroCp::PlanOpKind::MarkerOp: {
                (void)prepare_self_op(Op::Nop);
                if (guest_markers_enabled && rasterizer && bw >= 2u) {
                    if (body[0] == NopPayload::MarkerPush ||
                        body[0] == NopPayload::ColorMarkerPush) {
                        const u32 mbytes = (bw - 1u) * 2u;
                        const std::string label{reinterpret_cast<const char*>(body + 1), mbytes};
                        if (body[0] == NopPayload::MarkerPush) {
                            BinePs4::Render()->rasterizer_scope_marker_begin(rasterizer,
                                                                             label.c_str(), 1);
                        } else {
                            u32 color = 0;
                            std::memcpy(&color, reinterpret_cast<const u8*>(body + 1) + mbytes,
                                        sizeof(color));
                            BinePs4::Render()->rasterizer_scoped_marker_insert_color(
                                rasterizer, label.c_str(), color, 1);
                        }
                    } else if (body[0] == NopPayload::MarkerPop) {
                        BinePs4::Render()->rasterizer_scope_marker_end(rasterizer, 1);
                    }
                }
                break;
            }
            case ZeroCp::PlanOpKind::SetPredication: {
                (void)prepare_self_op(Op::SetPredication);
                const auto set = SetPredication::From(body);
                if (set.Operation() == SetPredication::Clear) {
                    predication.active = false;
                    predication.tests.clear();
                } else {
                    if (!set.Continue() || !predication.active) {
                        predication.tests.clear();
                    }
                    predication.tests.push_back({u32(set.Operation()), set.Address()});
                    predication.active = true;
                    predication.evaluated = false;
                    predication.draw_if_true = set.DrawIfTrue();
                    predication.hint_no_wait = set.HintNoWait();
                }
                break;
            }
            default:
                break;
            }
            work.zero_cp_hashed_slice = op_slice;
            work.zero_cp_hashed_off = op.dcb_off + 1u + bw;
            if (count_non_draw && BinePs4::GameVk()->report_enabled() != 0) {
                BinePs4::GameVk()->note_dcb_dwords_non_draw(1u + bw);
            }
            break;
        }
        }
    }

    advance_reg_checksum(u32(plan.walk_slices.size()), ~0u);

    // Conservation of final Constant Engine state (`constant_ram` + `cblock`).
    if (plan.final_ce_ram) {
        std::memcpy(constant_ram.data(), plan.final_ce_ram->data(), constant_ram.size());
    }
    cblock.ce_dst_base = plan.final_ce_dst_base;
    cblock.ce_count = plan.final_ce_count;
    cblock.de_count = plan.final_ce_count != 0u || plan.final_de_count != 0u ? plan.final_de_count : 0u;
    work.ce_started = false;

    if (rasterizer != nullptr) {
        static const bool flush_spans = !bb_env_off("BB_ZERO_CP_FLUSH_SPANS");
        if (flush_spans) {
            // Match RunGraphicsImpl (level.at >= level.end): flush pending D1 spans before
            // EndGraphics -> rasterizer_retire_submission so no span outlives retired mirrors.
            BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
        }
    }

    EndGraphics<Profile>(work);
    return Status::Done;
}

CommandProcessor::Status CommandProcessor::RunGraphics(Work& work) {
    if (work.zero_cp_plan && work.zero_cp_plan->Covered() && ZeroCp::AssemblerSwitchOn() &&
        !Pm4SelfTest::Enabled() && BinePs4::GameVk()->verify_mode() == 0) {
        return ProfilePm4() ? RunZeroCpPlan<true>(work) : RunZeroCpPlan<false>(work);
    }
    if (work.zero_cp_plan && work.zero_cp_plan->Covered() && ZeroCp::AssemblerDryRun()) {
        if (!work.started && !work.dry_run_pre) {
            auto pre = std::make_unique<Work::DryRunPreState>();
            pre->regs = regs;
            pre->cs = queues[GfxQueueId].cs_state;
            pre->cb = last_cb_extent;
            pre->db = last_db_extent;
            pre->indirect = indirect_args_addr;
            pre->ce = std::make_unique<ZeroCp::ZeroCpCeState>();
            std::memcpy(pre->ce->constant_ram.data(), constant_ram.data(), constant_ram.size());
            pre->ce->ce_dst_base = cblock.ce_dst_base;
            work.dry_run_pre = std::move(pre);
        }
        const Status st = ProfilePm4() ? RunGraphicsImpl<true>(work) : RunGraphicsImpl<false>(work);
        if (st == Status::Done && work.dry_run_pre) {
            const auto& pre = *work.dry_run_pre;
            VerifyZeroCpDryRun(work, pre.regs, pre.cs, pre.cb, pre.db, pre.indirect, *pre.ce);
            work.dry_run_pre.reset();
        }
        return st;
    }
    return ProfilePm4() ? RunGraphicsImpl<true>(work) : RunGraphicsImpl<false>(work);
}

template <bool Profile>
CommandProcessor::Status CommandProcessor::RunGraphicsImpl(Work& work) {
    if (!work.started) {
        BeginGraphics<Profile>(work);
    }
    Walk& walk = work.walk;
    const CpFastPath fast_mode = FastPathMode();
    // BB_GAME_VK_DIRECT_RANGE_SKIP=verify: the verifier owns the span's end pointer, and the
    // regular walk must produce the registers it compares against; FastPackets must not step
    // past the recorded span.
    const bool direct_verify = BinePs4::GameVk()->verify_mode() != 0 &&
                               BinePs4::GameVk()->range_skip_enabled() != 0;
    // BB_STREAM_SUBMIT: a long submission's decode hands the work it has recorded to an idle GPU
    // at a PM4 packet boundary (every 16 packets: a clock read per packet would cost more than the
    // gate saves). Off: one cached-flag check per submission.
    static const bool stream_submit = bb_env_on("BB_STREAM_SUBMIT");
    static const bool cp_fast_loop_opt = !bb_env_off("BB_CP_FAST_LOOP_OPT");
    const bool gvd_enabled = BinePs4::GameVk()->enabled() != 0;
    const bool gvd_verify_mode = BinePs4::GameVk()->verify_mode() != 0;
    const bool gvd_range_skip = BinePs4::GameVk()->range_skip_enabled() != 0;
    u32 stream_packets = 0;
    while (!walk.Done()) {
        if (stream_submit && rasterizer != nullptr && ++stream_packets >= 16) {
            stream_packets = 0;
            // Not while a packet waits: its handler flushes for its own signals, and a submission
            // between the wait's retries would only order work around it.
            if (work.waiting_at == nullptr) {
                BinePs4::Render()->rasterizer_stream_submit_at_boundary(rasterizer);
            }
        }
        const bool has_commands = num_commands.load(std::memory_order_relaxed) != 0;
        if (has_commands && rasterizer != nullptr) {
            // The queue's commands may render, copy or wait for the GPU: a pending run of
            // recorded spans executes before them.
            BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
        }
        if (!cp_fast_loop_opt || has_commands) {
            RunCommands();
        }
        BINE_PS4_SECTION(CParse);
        Level& level = walk.levels[walk.top];
        if (!level.entered) {
            // An indirect (or test) buffer begins.
            level.entered = true;
            if (Diagnostics::DcbStatsEnabled()) {
                Diagnostics::ScanDcb({level.at, level.end}, level.depth);
            }
            cblock.Reset();
        }
        if (level.at >= level.end) {
            if (rasterizer != nullptr) {
                BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
            }
            --walk.top;
            continue;
        }
        const bool verify_mode =
            cp_fast_loop_opt ? gvd_verify_mode : (BinePs4::GameVk()->verify_mode() != 0);
        if (verify_mode) {
            // The skipped span's packets are walked normally in verify mode; the walk reaching
            // its end must leave the registers the recorder predicted.
            BinePs4::GameVk()->verify_check(level.at, regs.reg_array.data(),
                                             Gcn::Regs::NumRegs);
        }
        const bool direct_on =
            cp_fast_loop_opt ? gvd_enabled : (BinePs4::GameVk()->enabled() != 0);
        if (direct_on && work.waiting_at != level.at &&
            (!verify_mode || BinePs4::GameVk()->verify_armed() == 0) &&
            !(work.copy && work.copy->repaired)) {
            const u32 hdr_type = level.at[0] >> 30;
            const bool range_skip =
                cp_fast_loop_opt ? gvd_range_skip : (BinePs4::GameVk()->range_skip_enabled() != 0);
            const bool on_primary = (level.depth == 0 && level.begin == work.dcb.data());
            bool try_span = false;
            if (range_skip && (on_primary || verify_mode)) {
                if (!verify_mode && on_primary) {
                    if (work.direct_spans != nullptr && (hdr_type == 2 || hdr_type == 3)) {
                        const u32 cur_off = u32(level.at - level.begin);
                        const u32 max_off = u32(level.end - level.begin);
                        try_span = BinePs4::GameVk()->fast_packets_stop_off(
                                       work.direct_spans, &work.next_direct_span, cur_off,
                                       max_off) == cur_off;
                    }
                } else {
                    try_span = (hdr_type == 2 || hdr_type == 3);
                }
            } else if (hdr_type == 3) {
                const Op span_op = Header{level.at[0]}.Opcode();
                try_span = (span_op == Op::DrawIndex2 || span_op == Op::DrawIndexOffset2 ||
                            span_op == Op::DrawIndexAuto || span_op == Op::EventWrite);
            }
            if (try_span) {
                BineGvdSpanInfo span{};
                void* span_handle = nullptr;
                if (range_skip && !verify_mode && on_primary) {
                    if (work.direct_spans != nullptr) {
                        span_handle = BinePs4::GameVk()->try_take_submit_span(
                            work.direct_spans, &work.next_direct_span,
                            u32(level.at - level.begin), level.at, u32(level.end - level.at),
                            &span);
                    }
                } else {
                    span_handle = BinePs4::GameVk()->try_take_span(
                        GuestPacket(level, level.at), level.at, u32(level.end - level.at),
                        level.stamp, &span);
                }
                if (span_handle != nullptr) {
                    if (BinePs4::GameVk()->verify_mode() != 0) {
                        // Run the packets normally and compare the walk's registers with the
                        // delta at the span's end. A pending run executes first: its spans are
                        // not verified here, but they must not outlive this walk.
                        if (rasterizer != nullptr) {
                            BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0u);
                        }
                        BinePs4::GameVk()->verify_arm(span_handle, level.at + span.dwords);
                        BinePs4::GameVk()->release_unused_span(span_handle);
                    } else if (rasterizer == nullptr) {
                        BinePs4::GameVk()->release_unused_span(span_handle);
                    } else if (BinePs4::GameVk()->try_execute_span(
                                   rasterizer, this, regs.reg_array.data(),
                                   Gcn::Regs::NumRegs, span_handle, &span) != 0) {
                        // BB_STREAM_SUBMIT: a span joined or opened the run this submission records;
                        // a rejected one falls back to the inline draw below, which notes its own.
                        BinePs4::Render()->rasterizer_note_stream_work(rasterizer, 0u);
                        // The skipped packets' replay and the register delta after the span ran:
                        // BB_GAME_VK_DIRECT_PROFILE times them apart from the execute itself.
                        // DirectProf::ApplyDelta == 4
                        const BinePs4::GameVkProfScope bine_apply_delta_prof{
                            BineVkProf::Bucket::ApplyDelta};
                        for (u32 pi = 0; pi < span.preamble_delta_count; ++pi) {
                            const u32 word = span.preamble_deltas[pi].word;
                            if (word < Gcn::Regs::NumRegs) {
                                FastMarkWords(pipe_dirty, gfx_touched, word, 1);
                            }
                        }
                        // Replay what the skipped packets would have done besides the draw:
                        // the draw-preparation checksum, the target-extent hints and, from the
                        // recorder's delta, the register file, dirty/touched masks and the
                        // index/instance fields.
                        const bool hash = BinePs4::Render()->draw_prep_enabled(rasterizer) != 0;
                        const u32* span_at = level.at;
                        const u32* const span_end = level.at + span.dwords;
                        // The skipped packets' registers are replayed from the span's delta; the
                        // only per-packet work left is the draw-preparation checksum and the
                        // target-extent hints. Neither is on: no reason to walk the span again.
                        if (hash || span.has_target_hint_reg != 0) {
                            while (span_at < span_end) {
                                const u32 packet_header = *span_at;
                                if ((packet_header >> 30) == 2) {
                                    ++span_at;
                                    continue;
                                }
                                if ((packet_header >> 30) != 3) {
                                    break;
                                }
                                const u32 words = Header{packet_header}.BodyWords();
                                if (span_at + 1 + words > span_end) {
                                    break;
                                }
                                if (hash) {
                                    gfx_reg_checksum =
                                        HashRegisterPacket(gfx_reg_checksum, span_at, words + 1);
                                }
                                if (Header{packet_header}.Opcode() == Op::SetContextReg &&
                                    words >= 2u &&
                                    IsTargetHintReg(Bank::Context + (span_at[1] & 0xFFFFu))) {
                                    SetContextRegHints(span_at + 1, words);
                                }
                                span_at += 1 + words;
                            }
                        }
                        bool delta_reg_changed = false;
                        for (u32 di = 0; di < span.delta_count; ++di) {
                            const u32 word = span.deltas[di].word;
                            const u32 value = span.deltas[di].value;
                            if (word >= Gcn::Regs::NumRegs || regs.reg_array[word] == value) {
                                continue;
                            }
                            regs.reg_array[word] = value;
                            FastMarkWords(pipe_dirty, gfx_touched, word, 1);
                            delta_reg_changed = true;
                        }
                        if (delta_reg_changed) {
                            ++reg_gen;
                        }
                        if (span.has_index_base != 0 &&
                            regs.index_base_address.Address<u64>() != span.final_index_base) {
                            regs.index_base_address.base_addr_hi = u32(span.final_index_base >> 32);
                            regs.index_base_address.base_addr_lo = u32(span.final_index_base);
                            FastMarkWords(pipe_dirty, gfx_touched, Reg::VgtDmaBaseHi, 2);
                            ++reg_gen;
                        }
                        if (span.has_index_type != 0 &&
                            u32(regs.index_buffer_type.index_type) != span.final_index_type) {
                            regs.index_buffer_type.index_type =
                                Gcn::IndexType(span.final_index_type);
                            FastMarkWords(pipe_dirty, gfx_touched, Reg::VgtDmaIndexType, 1);
                            ++reg_gen;
                        }
                        if (span.has_num_instances != 0 &&
                            regs.num_instances.NumInstances() != span.final_num_instances) {
                            regs.num_instances.num_instances = span.final_num_instances;
                            FastMarkWords(pipe_dirty, gfx_touched, Reg::VgtNumInstances, 1);
                            ++reg_gen;
                        }
                        if (level.prepared) {
                            // The skipped draws still own their prepared records.
                            for (u32 draw = 0; draw < span.draws; ++draw) {
                                (void)BinePs4::Render()->draw_prep_next_draw(rasterizer);
                            }
                        }
                        const u32 skipped_dwords = span.dwords;
                        if (BinePs4::GameVk()->report_enabled() != 0) {
                            BinePs4::GameVk()->note_dcb_dwords_skipped(skipped_dwords);
                        }
                        BinePs4::GameVk()->release_unused_span(span_handle);
                        NoteJump(level.last_jump, JumpInfo::Kind::Span, level.at, skipped_dwords);
                        level.at += skipped_dwords;
                        level.prev_at = nullptr;
                        continue;
                    } else {
                        BinePs4::GameVk()->release_unused_span(span_handle);
                    }
                }
            }
        }
        if (fast_mode != CpFastPath::Off && !direct_verify) {
            bool handled;
            {
                BINE_PS4_SECTION(CRegs);
                handled = FastPackets<Profile>(work, level, fast_mode);
            }
            if (handled) {
                continue;
            }
        }
        // BB_GAME_VK_DIRECT_BATCH: a pending run of same-pass secondaries stays alive across
        // type-2 filler and the packets that only touch registers or are inert. Every other
        // packet (a draw, an indirect, a dispatch, a clear, a wait, an end-of-pipe event, a
        // copy, a type-0 register write, ...) can produce GPU work or synchronize: the run
        // executes first.
        if (rasterizer != nullptr &&
            BinePs4::Render()->rasterizer_has_pending_game_vk_spans(rasterizer) != 0) {
            bool keep = false;
            const u32* const at = level.at;
            const u32 type = *at >> 30;
            if (type == 2) {
                keep = true; // filler padding
            } else if (type == 3) {
                const u32 words = Header{*at}.BodyWords();
                if (at + 1 + words <= level.end) {
                    const Op op = Header{*at}.Opcode();
                    const u32* const body = at + 1;
                    switch (op) {
                    case Op::IndexBase:
                    case Op::IndexType:
                    case Op::NumInstances:
                    case Op::IndexBufferSize:
                    case Op::SetConfigReg:
                    case Op::SetContextReg:
                    case Op::SetUconfigReg:
                    case Op::ContextControl:
                    case Op::AcquireMem:
                    case Op::PfpSyncMe:
                        keep = true;
                        break;
                    case Op::SetShReg: {
                        // The compute SH bank starts at ComputeShOffset and is not state a
                        // graphics span inherits: a write that starts in it or crosses into it
                        // ends the run.
                        const u32 sh_off = words >= 1 ? (body[0] & 0xFFFF) : ComputeShOffset;
                        keep = words >= 1 && !InComputeRange(sh_off) &&
                               sh_off < ComputeShOffset &&
                               sh_off + (words - 1) <= ComputeShOffset;
                        break;
                    }
                    case Op::Nop:
                        // Plain padding and payload NOPs the decoder ignores; the flip and the
                        // scope markers delimit work.
                        keep = words == 0 ||
                               (body[0] != NopPayload::PatchedFlip &&
                                body[0] != NopPayload::MarkerPush &&
                                body[0] != NopPayload::ColorMarkerPush &&
                                body[0] != NopPayload::MarkerPop);
                        break;
                    case Op::EventWrite: {
                        static const bool keep_dma = !bb_env_off("BB_GAME_VK_DIRECT_BATCH_KEEP_DMA");
                        keep = keep_dma &&
                               (IsNonOcclusionEventWrite(body, words) ||
                                (BinePs4::GameVk()->occlusion_batch_enabled() != 0 &&
                                 BinePs4::Render()->rasterizer_occlusion_translated() != 0 &&
                                 BinePs4::Render()->rasterizer_can_batch_occlusion_event(
                                     rasterizer, nullptr, 0) != 0));
                        break;
                    }
                    case Op::DmaData: {
                        // A copy to the ignored 0x3022C dummy destination is inert; when
                        // BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA=1, guest-memory DMAs keep the
                        // pending batch open here and let Rasterizer::FillBuffer/CopyBuffer
                        // flush only if the range hazards an active target or accumulated read.
                        static const bool keep_dma = !bb_env_off("BB_GAME_VK_DIRECT_BATCH_KEEP_DMA");
                        static const bool defer_prepass_dma =
                            bb_env_on("BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA");
                        const bool mem_dma = defer_prepass_dma && words >= 5u &&
                                             DmaData::From(body, words).DstIsMemory() &&
                                             !DmaData::From(body, words).DstRegister();
                        keep = keep_dma && (IsNoOpDmaData(body, words) || mem_dma);
                        break;
                    }
                    default:
                        break;
                    }
                }
            }
            if (!keep) {
                BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
            }
        }
        const u32 header = *level.at;
        const u32 type = header >> 30;
        if (type == 2) { // filler
            if (BinePs4::GameVk()->report_enabled() != 0) {
                BinePs4::GameVk()->note_dcb_dwords_non_draw(1);
            }
            ++level.at;
            continue;
        }
        if (type != 3) {
            // The game may still be writing this buffer (a packet written after the walk began):
            // it is read again for a few milliseconds before it counts as bad. A buffer that stays
            // bad is reported as before, with the time it was waited.
            {
                static const long wait_us = [] {
                    const char* env = bb_env("BB_PM4_WAIT_US");
                    return env ? std::atol(env) : 20000L;
                }();
                const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
                while (*level.at >> 30 != 3 && *level.at >> 30 != 2 &&
                       std::chrono::steady_clock::now() < until) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                if (*level.at >> 30 == 3 || *level.at >> 30 == 2) {
                    std::printf("PM4: the dword at %p was not a packet header at first, now %#x (the "
                                "game was still writing)\n", static_cast<const void*>(level.at), *level.at);
                    continue;
                }
            }
            // The packet before was walked with another header than memory holds now: the game wrote
            // it again after (or while) we read it, the tail of its body counted as the next packets.
            // A register-setting packet is walked again with the header as it is now (setting them
            // twice is the same as once). BB_PM4_RECOVER=0: stop as before.
            static const bool recover = !bb_env_off("BB_PM4_RECOVER");
            if (recover && level.prev_at && level.recoveries < 4 && *level.prev_at != level.prev_header) {
                const Op prev_op = Header{level.prev_header}.Opcode();
                if (prev_op == Op::SetShReg || prev_op == Op::SetContextReg ||
                    prev_op == Op::SetUconfigReg) {
                    std::printf("PM4: the header at %p changed after it was walked (%#x, now %#x): the packet "
                                "is walked again\n", static_cast<const void*>(level.prev_at),
                                level.prev_header, *level.prev_at);
                    ++level.recoveries;
                    level.at = level.prev_at;
                    level.prev_at = nullptr;
                    continue;
                }
            }
            Diagnostics::ReportBadPacket(reinterpret_cast<uintptr_t>(level.begin),
                                         size_t(level.end - level.begin), level.at, work.seq,
                                         level.depth, work.copy.get(), &level.last_jump);
            UNREACHABLE_MSG("PM4 type {} packet ({:#x})", type, header);
        }
        level.prev_at = level.at;
        level.prev_header = header;
        const u32 body_words = Header{header}.BodyWords();
        if (level.at + 1 + body_words > level.end) {
            LOG_ERROR(Render, "PM4 packet past the end of its buffer ({} dwords left)",
                      level.end - level.at);
            level.at = level.end;
            continue;
        }
        Step step;
        {
            BINE_PS4_SECTION(CDispatch);
            // BB_GNM_READY_CAPTURE_PASS: an ordered task the packet's handler queues
            // (Rasterizer::RunInOrder) belongs after this packet of this submission; the pass
            // consumer inserts it there.
            BbGnmShadow::SetPortTaskContext(level.stamp, GuestPacket(level, level.at));
            const BinePs4::GameVkProfScope bine_packet_switch_prof{
                BineVkProf::Bucket::PacketSwitch};
            Pm4ProfileScope<Profile> opcode_prof;
            opcode_prof.Start(header, level.at + 1);
            step = Graphics<Profile>(work, level, level.at, body_words);
            opcode_prof.Finish(step != Step::Wait);
        }
        switch (step) {
        case Step::Next:
            if (BinePs4::GameVk()->report_enabled() != 0) {
                BinePs4::GameVk()->note_dcb_dwords_non_draw(1 + body_words);
            }
            level.at += 1 + body_words;
            break;
        case Step::Moved:
            if (BinePs4::GameVk()->report_enabled() != 0) {
                BinePs4::GameVk()->note_dcb_dwords_non_draw(1 + body_words);
            }
            break;
        case Step::Wait:
            return Status::Wait;
        }
    }
    EndGraphics<Profile>(work);
    return Status::Done;
}

// ---- Graphics packets ------------------------------------------------------------------------

template <bool Profile>
CommandProcessor::Step CommandProcessor::Graphics(Work& work, Level& level, const u32* packet,
                                                  u32 body_words) {
    const u32 header = packet[0];
    const u32* body = packet + 1;
    const Op op = Header{header}.Opcode();
    // A repaired command buffer (RepairSubmittedCopy) draws and dispatches nothing: the corrupt
    // packets left registers with garbage (laptop: right after a repair a full-screen draw wrote to
    // address 0 and the device was lost, 2026-10-25). A frame misses some of its work instead.
    // BB_REPAIRED_DRAWS=1: they run.
    static const bool repaired_draws = bb_env_on("BB_REPAIRED_DRAWS");
    skip_repaired_work = work.copy && work.copy->repaired && !repaired_draws;
    // A packet that waited is tried again: its registers and drain are done already.
    const bool retry = work.waiting_at == packet;
    if (!retry) {
        // The checksum only matters to prepared draws (none without preparation workers).
        {
            BINE_PS4_SECTION(CRegs);
            ApplyGraphicsRegisterPacket(regs, packet, gfx_reg_checksum, &pipe_dirty, &gfx_touched,
                                        rasterizer && BinePs4::Render()->draw_prep_enabled(rasterizer) != 0,
                                        GuestPacket(level, packet));
            ++reg_gen;
        }
        // Not before earlier fences either: these may write guest memory.
        if (rasterizer && !Pipelined(op) &&
            !(op == Op::DmaData && DmaData::From(body).DstLow() == 0x3022C)) {
            DrainDrawPipeFromCp(this, rasterizer, u32(op));
        }
    }
    work.waiting_at = nullptr;
    // BB_POST_THREAD: only register packets and direct draws overtake the draws queued for
    // packing; anything else runs after them (it may read or change their state).
    if (rasterizer && op != Op::DrawIndex2 && op != Op::DrawIndexOffset2 &&
        op != Op::DrawIndexAuto && op != Op::SetContextReg && op != Op::SetShReg &&
        op != Op::SetConfigReg && op != Op::SetUconfigReg && op != Op::IndexType &&
        op != Op::NumInstances && op != Op::IndexBase && op != Op::IndexBufferSize &&
        op != Op::ContextControl) {
        // BB_POST_THREAD_OPS=1 (diagnostics): which packets made stage A wait, every 5 s.
        static const bool op_stats = bb_env_on("BB_POST_THREAD_OPS") != 0;
        if (op_stats && BinePs4::Render()->rasterizer_post_queued(rasterizer) != 0) {
            static std::array<u64, 256> waits{};
            static auto last = std::chrono::steady_clock::now();
            ++waits[u32(op) & 0xFF];
            if (std::chrono::steady_clock::now() - last > std::chrono::seconds(5)) {
                last = std::chrono::steady_clock::now();
                std::printf("Post thread waits by packet (5 s):");
                for (u32 i = 0; i < waits.size(); ++i) {
                    if (waits[i] != 0) {
                        std::printf(" 0x%02x:%llu", i, (unsigned long long)waits[i]);
                    }
                }
                std::printf("\n");
                waits.fill(0);
            }
        }
        BinePs4::Render()->rasterizer_flush_post_thread(rasterizer);
    }
    const auto wait = [&] {
        work.waiting_at = packet;
        return Step::Wait;
    };

    switch (op) {
    case Op::Nop: {
        if (body_words == 1) {
            break;
        }
        switch (body[0]) {
        case NopPayload::PatchedFlip:
            // After the writes before it (the display buffer's label, maybe still queued).
            if (rasterizer) {
                BinePs4::Render()->rasterizer_run_in_order(
                    rasterizer,
                    reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::FlipTask), packet, sizeof(u32),
                    BinePs4::Toggle::PipelinedMemoryWrites, 0);
            } else {
                BbIrq::Raise(BbIrq::Line::GfxFlip);
            }
            break;
        case NopPayload::MarkerPush:
        case NopPayload::ColorMarkerPush:
            if (guest_markers_enabled && rasterizer) {
                const u32 bytes = (body_words - 1) * 2;
                const std::string label{reinterpret_cast<const char*>(body + 1), bytes};
                if (body[0] == NopPayload::MarkerPush) {
                    BinePs4::Render()->rasterizer_scope_marker_begin(rasterizer, label.c_str(), 1);
                } else {
                    u32 color;
                    std::memcpy(&color, reinterpret_cast<const u8*>(body + 1) + bytes,
                                sizeof(color));
                    BinePs4::Render()->rasterizer_scoped_marker_insert_color(
                        rasterizer, label.c_str(), color, 1);
                }
            }
            break;
        case NopPayload::MarkerPop:
            if (guest_markers_enabled && rasterizer) {
                BinePs4::Render()->rasterizer_scope_marker_end(rasterizer, 1);
            }
            break;
        default:
            break;
        }
        break;
    }
    case Op::ContextControl:
    case Op::ClearState:
    case Op::SetConfigReg:
    case Op::SetUconfigReg:
    case Op::IndexType:
    case Op::NumInstances:
    case Op::IndexBase:
    case Op::IndexBufferSize:
    case Op::AcquireMem:
    case Op::PfpSyncMe:
        break; // registers only (ApplyGraphicsRegisterPacket)
    case Op::SetContextReg:
        SetContextRegHints(body, body_words);
        break;
    case Op::SetShReg: {
        const u32 offset = body[0] & 0xFFFF;
        if (offset >= ComputeShOffset && offset <= ComputeShOffset + ComputeWords) {
            const u32 count = body_words - 1;
            const u32 bytes = count * sizeof(u32);
            ASSERT(bytes <= sizeof(ComputeProgram));
            auto* state = reinterpret_cast<u32*>(&queues[GfxQueueId].cs_state);
            std::memcpy(state + (offset - ComputeShOffset), body + 1, bytes);
            BbGnmVerify::OnRegisterPacket(Bank::Sh + offset, body + 1, count,
                                          GuestPacket(level, packet));
        }
        break;
    }
    case Op::SetPredication: {
        const auto set = SetPredication::From(body);
        if (set.Operation() == SetPredication::Clear) {
            predication.active = false;
            predication.tests.clear();
            break;
        }
        if (!set.Continue() || !predication.active) {
            predication.tests.clear();
        }
        predication.tests.push_back({u32(set.Operation()), set.Address()});
        predication.active = true;
        predication.evaluated = false;
        predication.draw_if_true = set.DrawIfTrue();
        predication.hint_no_wait = set.HintNoWait();
        break;
    }
    case Op::DrawIndex2:
    case Op::DrawIndexOffset2:
    case Op::DrawIndexAuto:
    case Op::DrawIndirect:
    case Op::DrawIndirectMulti:
    case Op::DrawIndexIndirect:
    case Op::DrawIndexIndirectMulti:
    case Op::DrawIndexIndirectCountMulti:
        Draw(level, op, packet, body_words);
        break;
    case Op::DispatchDirect: {
        if (PredicationSkips(header) || skip_repaired_work) {
            break;
        }
        auto& cs = GetCsRegs();
        cs.dim_x = body[0];
        cs.dim_y = body[1];
        cs.dim_z = body[2];
        cs.dispatch_initiator = body[3];
        if (rasterizer && (cs.dispatch_initiator & 1)) {
            const void* at = packet;
            ScopeMarker(rasterizer, "gfx:{}:DispatchDirect", fmt::make_format_args(at),
                        [&] { BinePs4::Render()->rasterizer_dispatch_direct(rasterizer, nullptr, 0); });
        }
        break;
    }
    case Op::DispatchIndirect: {
        if (PredicationSkips(header) || skip_repaired_work) {
            break;
        }
        if (rasterizer && (GetCsRegs().dispatch_initiator & 1)) {
            NoteCpUnsyncedIndirect(this);
            const void* at = packet;
            ScopeMarker(rasterizer, "gfx:{}:DispatchIndirect", fmt::make_format_args(at), [&] {
                BinePs4::Render()->rasterizer_dispatch_indirect(
                    rasterizer, indirect_args_addr, body[0], 3 * sizeof(u32), nullptr, 0);
            });
        }
        break;
    }
    case Op::SetBase: {
        const auto set = SetBase::From(body);
        ASSERT(set.Index() == SetBase::DrawIndexIndirectPatchTable);
        indirect_args_addr = set.Address();
        break;
    }
    case Op::EventWrite: {
        const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
        const auto event = EventWrite::From(body, body_words);
        if (event.Type() == EventWrite::SoVgtStreamoutFlush ||
            event.Index() != EventWrite::IndexZpassDone ||
            (event.Type() != EventWrite::PixelPipeStatDump &&
             event.Type() != EventWrite::ZpassDone)) {
            break;
        }
        BbGnmAdmitContracts::NoteGpuCommandWrite(event.Address(), u64(num_counter_pairs) * 16);
        // Occlusion counters: the samples that passed, counted by Vulkan occlusion queries and
        // written by the GPU in stream order (vk_occlusion.h).
        if (rasterizer && BinePs4::Render()->rasterizer_occlusion_translated() != 0) {
            if (BinePs4::GameVk()->occlusion_batch_enabled() != 0 &&
                BinePs4::Render()->rasterizer_enqueue_pending_game_vk_occlusion(
                    rasterizer, event.Address(), num_counter_pairs) != 0) {
                break;
            }
            const Tasks::ZpassEvent zpass{event.Address(), num_counter_pairs};
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::ZpassDoneTask), &zpass,
                sizeof(zpass), BinePs4::Toggle::PipelinedMemoryWrites, 0);
            break;
        }
        // Else counters that always grow: everything visible.
        constexpr u64 Valid = 0x8000000000000000ull;
        constexpr u64 Step = 0x2FFFFFFull;
        auto* counters = reinterpret_cast<u64*>(event.Address());
        for (u32 i = 0; i < num_counter_pairs; ++i, counters += 2) {
            *counters = pixel_counter | Valid;
            if (rasterizer) {
                BinePs4::Render()->rasterizer_note_late_command_write(
                    rasterizer, reinterpret_cast<VAddr>(counters), counters, sizeof(u64));
            }
        }
        pixel_counter += Step;
        break;
    }
    case Op::EventWriteEos: {
        const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
        const auto eos = EventWriteEos::From(body);
        if (BbFreeCheck::Enabled()) {
            BbFreeCheck::NoteFenceDecoded(eos.Address(), eos.Value(), packet, packet, work.seq);
        }
        // The fence label (or the GDS/append store behind the other commands) lands at this
        // address in stream order: 16 bytes covers every EOS store.
        BbGnmAdmitContracts::NoteGpuCommandWrite(eos.Address(), 16);
        if (rasterizer &&
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::EventWriteEosTask),
                &eos, sizeof(eos), BinePs4::Toggle::PipelinedTasks, 0) != 0) {
            NotePendingEos(eos);
        }
        break;
    }
    case Op::EventWriteEop: {
        const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
        const auto eop = EventWriteEop::From(body);
        if (BbFreeCheck::Enabled()) {
            BbFreeCheck::NoteFenceDecoded(eop.Address(), eop.Value(), packet, packet, work.seq);
        }
        if (eop.Data() != DataSel::None) {
            BbGnmAdmitContracts::NoteGpuCommandWrite(eop.Address(),
                                                     eop.Data() == DataSel::Data32 ? 4 : 8);
        }
        if (!rasterizer) {
            Tasks::SignalEop(eop, 0);
        } else if (BinePs4::Render()->rasterizer_run_in_order(
                       rasterizer,
                       reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::EventWriteEopTask), &eop,
                       sizeof(eop), BinePs4::Toggle::PipelinedTasks, 0) != 0) {
            NotePendingEop(eop);
        }
        break;
    }
    case Op::ReleaseMem: {
        const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
        const auto release = ReleaseMem::From(body);
        ReleaseMemory(release, 0u);
        break;
    }
    case Op::DmaData: {
        const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
        const auto dma = DmaData::From(body);
        if (dma.DstLow() == 0x3022C || !rasterizer) {
            break; // a register the translator has no use for
        }
        // What the copy reads is known here: a later DUMP_CONST_RAM waits only if it overlaps.
        if (BbCeStats::Enabled() && dma.DstIsMemory()) {
            BbCeStats::NoteWrite(BbCeStats::Dma, dma.DstAddress(), dma.Bytes());
        }
        if (dma.SrcIsMemory()) {
            BinePs4::Render()->rasterizer_note_pending_read(rasterizer, dma.SrcAddress(),
                                                            dma.Bytes());
        }
        // BB_GAME_ASYNC: a draw's resource tables may live in this memory; a snapshot taken by
        // the game's threads before the write is stale once it lands (and while it lands).
        if (dma.DstIsMemory()) {
            BbGnmAdmitContracts::NoteGpuCommandWrite(dma.DstAddress(), dma.Bytes());
            BbGameAsync::BeginGpuMemWrite();
            BinePs4::ChunkEpoch::Bump(dma.DstAddress(), dma.Bytes());
        }
        const bool queued =
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::DmaDataTask), &dma,
                sizeof(dma), BinePs4::Toggle::PipelinedMemoryWrites, 0) != 0;
        if (dma.DstIsMemory()) {
            BbGameAsync::EndGpuMemWrite();
        }
        if (queued && dma.DstIsMemory()) {
            NoteCpPotentialIndirectWrite(this, dma.DstAddress(), dma.Bytes(), indirect_args_addr);
            BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, dma.DstAddress(),
                                                                 dma.Bytes());
        }
        if (dma.DstIsMemory()) {
            BinePs4::Render()->rasterizer_note_copy_into_memory(rasterizer, dma.DstAddress(),
                                                                dma.Bytes());
        }
        break;
    }
    case Op::WriteData: {
        const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
        const u32 dst = WriteData::DstSel(body);
        ASSERT(dst == WriteData::DstMemoryAsync || dst == WriteData::DstMemory);
        ASSERT(!WriteData::OneAddress(body));
        const VAddr address = WriteData::Address(body);
        const u32 bytes = WriteData::Bytes(body_words);
        const u32* values = WriteData::Data(body);
        BbGnmAdmitContracts::NoteGpuCommandWrite(address, bytes);
        if (!rasterizer) {
            BbFreeCheck::Check(address, bytes, values, BbFreeCheck::WriteData);
            BbGameAsync::BeginGpuMemWrite();
            BinePs4::ChunkEpoch::Bump(address, bytes);
            std::memcpy(reinterpret_cast<void*>(address), values, bytes);
            BbGameAsync::EndGpuMemWrite();
            break;
        }
        // In order with the draws (on the draw recording thread when in use).
        if (BbCeStats::Enabled()) {
            BbCeStats::NoteWrite(BbCeStats::WriteData, address, bytes);
        }
        BbWriteLog::NoteIntent(address, values, bytes, BbWriteLog::WriteDataIntent);
        WatchCommandWrite("WriteData", address, bytes, values);
        BbGameAsync::BeginGpuMemWrite();
        BinePs4::ChunkEpoch::Bump(address, bytes);
        const bool queued =
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::WriteDataTask),
                packet, (body_words + 1) * sizeof(u32), BinePs4::Toggle::PipelinedMemoryWrites, 0) !=
            0;
        BbGameAsync::EndGpuMemWrite();
        if (queued) {
            NoteCpPotentialIndirectWrite(this, address, bytes, indirect_args_addr);
            NotePendingWrite(address, values, bytes);
            BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, address, bytes);
        }
        break;
    }
    case Op::CopyData:
        {
            const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
            CopyData(body);
        }
        break;
    case Op::MemSemaphore: {
        const auto semaphore = MemSemaphore::From(body);
        if (semaphore.Signals()) {
            BbGnmAdmitContracts::NoteGpuCommandWrite(reinterpret_cast<u64>(semaphore.Address()),
                                                     sizeof(u64));
            if (rasterizer && MemSemaphoreInOrder()) {
                BinePs4::Render()->rasterizer_run_in_order(
                    rasterizer,
                    reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::MemSemaphoreSignalTask),
                    &semaphore, sizeof(semaphore), BinePs4::Toggle::PipelinedTasks, 0);
            } else {
                semaphore.Signal();
            }
            break;
        }
        while (!semaphore.Signaled()) {
            const BinePs4::GameVkProfScope bine_wait_label_prof{
                BineVkProf::Bucket::WaitLabel};
            // A signal in stream order may wait for work still in the draw pipe or not submitted
            // yet; this thread would spin on it forever.
            if (rasterizer && BinePs4::Render()->rasterizer_draw_pipe_idle(rasterizer) == 0) {
                DrainDrawPipeFromCp(this, rasterizer, u32(op));
                continue;
            }
            if (rasterizer &&
                BinePs4::Render()->rasterizer_has_unsubmitted_signals(rasterizer) != 0) {
                BinePs4::Render()->rasterizer_flush(rasterizer);
            }
            return wait();
        }
        semaphore.Take();
        break;
    }
    case Op::Rewind:
        // Valid once the game has written the packets after it.
        if (rasterizer && !(*reinterpret_cast<const volatile u32*>(body) >> 31)) {
            return wait();
        }
        break;
    case Op::WaitRegMem:
        if (!WaitRegMemGraphics(work, body, retry)) {
            return wait();
        }
        break;
    case Op::IndirectBuffer: {
        const auto call = IndirectBuffer::From(body);
        const std::span<const u32> target{call.Address(), call.Dwords()};
        if (call.Chain()) {
            // Chained: the buffer being walked is dropped, the walk goes on in the new one.
            work.walk.Replace(target);
            return Step::Moved;
        }
        level.at += 1 + body_words;
        work.walk.Push(target, level.depth + 1);
        return Step::Moved;
    }
    case Op::IncrementDeCounter:
        ++cblock.de_count;
        break;
    case Op::WaitOnCeCounter:
        {
            const BinePs4::GameVkProfScope bine_wait_ce_prof{BineVkProf::Bucket::WaitCe};
            while (cblock.ce_count <= cblock.de_count && work.ce_started && !work.ce.Done()) {
                RunConstantEngine<Profile>(work);
            }
        }
        // BB_CE_WAIT_LOG=1 (diagnostics): a wait the constant engine did not satisfy (its buffer
        // ended or never started): the draws after it read constants not dumped for them.
        if (cblock.ce_count <= cblock.de_count) {
            static const bool log = bb_env("BB_CE_WAIT_LOG") != nullptr;
            static std::atomic<u32> printed{0};
            if (log && printed.fetch_add(1, std::memory_order_relaxed) < 2000) {
                std::printf("CE wait unmet: gpu frame %llu ce %u de %u started %d done %d ccb %zu\n",
                            (unsigned long long)BinePs4::Stats::LoadU64(BINE_STAT_GPU_FRAMES),
                            cblock.ce_count, cblock.de_count, int(work.ce_started),
                            int(work.ce.Done()), work.ccb.size());
            }
        }
        break;
    case Op::StrmoutBufferUpdate:
        LOG_WARNING(Render_Vulkan,
                    "STRMOUT_BUFFER_UPDATE not done (update memory {}, source {}, buffer {})",
                    body[0] & 1, (body[0] >> 1) & 3, (body[0] >> 8) & 3);
        break;
    case Op::GetLodStats:
        LOG_WARNING(Render_Vulkan, "GET_LOD_STATS not done");
        break;
    case Op::CondExec: {
        static const bool jump_trace = bb_env_on("BB_CP_JUMP_TRACE") != 0;
        if (jump_trace) {
            NoteCondExecForm(body_words, packet, body);
        }
        const auto cond = CondExec::From(body, body_words);
        if (cond.Command() != 0) {
            LOG_WARNING(Render, "COND_EXEC with a reserved command");
        }
        bool skip = !(*reinterpret_cast<const volatile u8*>(cond.Address()) != 0);
        // The condition as the command processor reads it when it gets here: a fence the
        // recording thread has yet to write (in stream order), else once the GPU has done the
        // work before this packet (this thread decodes ahead of it).
        if (rasterizer) {
            u32 value = 0;
            if (!PendingFenceValue(cond.Address(), value)) {
                SyncForCpuRead(cond.Address(), sizeof(u32));
                value = *reinterpret_cast<const volatile u32*>(cond.Address());
            }
            skip = value == 0;
        }
        if (skip) {
            const std::size_t remaining = std::size_t(level.end - level.at);
            std::size_t offset = std::size_t(1 + body_words) + cond.Dwords();
            if (offset > remaining) {
                offset = remaining;
            }
            const u32* const target = level.at + offset;
            NoteJump(level.last_jump, JumpInfo::Kind::CondExec, packet, u32(offset));
            // The count read from the wrong dword of a 4-dword CIK packet put the walk inside
            // the next packet once: its words ran as packets, a garbage SET_SH_REG with real
            // arguments and the draw behind it hung the GPU. A correct count always lands on a
            // packet (or the buffer's end).
            const bool target_is_packet =
                target == level.end || ((*target >> 30) == 2) || ((*target >> 30) == 3);
            if (!CondExecLegacy() && !target_is_packet) {
                // A live buffer (read where the game writes it, not a SubmittedCopy) may not have
                // the target packet yet: wait for it, as a bad header is waited for below.
                bool became_packet = false;
                if (!(work.copy && level.begin == work.copy->data.data())) {
                    static const long wait_us = [] {
                        const char* env = bb_env("BB_PM4_WAIT_US");
                        return env ? std::atol(env) : 20000L;
                    }();
                    const auto until = std::chrono::steady_clock::now() +
                                       std::chrono::microseconds(wait_us);
                    while (std::chrono::steady_clock::now() < until) {
                        const u32 type =
                            *reinterpret_cast<const volatile u32*>(target) >> 30;
                        if (type == 2 || type == 3) {
                            became_packet = true;
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                }
                static std::atomic<u64> bad_targets{0};
                if (!became_packet) {
                    const u64 n = bad_targets.fetch_add(1, std::memory_order_relaxed) + 1;
                    static std::atomic<u64> last_report_ms{0};
                    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
                    const u64 now =
                        static_cast<u64>(std::chrono::duration<double, std::milli>(elapsed).count());
                    u64 last = last_report_ms.load(std::memory_order_relaxed);
                    if (n <= 16 ||
                        (now >= last + 5000 &&
                         last_report_ms.compare_exchange_strong(last, now))) {
                        const auto word = [body, body_words](u32 i) {
                            return i < body_words ? body[i] : 0u;
                        };
                        std::fprintf(stderr,
                                     "COND_EXEC skip to a non-packet dword: header %#x (%u body "
                                     "dwords) at guest %#llx, skip %u, target guest %#llx dword "
                                     "%#x; the walk ends there (%llu so far)\n",
                                     packet[0], body_words,
                                     (unsigned long long)GuestPacket(level, packet),
                                     cond.Dwords(),
                                     (unsigned long long)GuestPacket(level, target), *target,
                                     (unsigned long long)n);
                        std::fprintf(stderr, "  COND_EXEC body %08x %08x %08x %08x\n", word(0),
                                     word(1), word(2), word(3));
                    }
                }
                if (became_packet) {
                    level.at = target;
                } else {
                    level.at = level.end;
                }
            } else {
                level.at = target;
            }
            return Step::Moved;
        }
        break;
    }
    default:
        // A garbage dword whose type bits read 3 (the "unknown PM4 type 3 opcode" that stopped a
        // long session) or an opcode this walk does not implement: skip the packet by its
        // header's length instead of stopping the game. Rate-limited: garbage would flood the
        // log. Based on yharnam-pc@0e95d8e by Jgamrot, GPL-2.0-or-later.
        if (static std::atomic<u32> reported{0};
            reported.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(Render, "PM4 opcode {:#x} ({} dwords) not handled at dword +{:#x}: skipped",
                        u32(op), body_words, u32(packet - level.begin));
        }
        break;
    }
    return Step::Next;
}

void CommandProcessor::SetContextRegHints(const u32* body, u32 body_words) {
    // A render target's memory is in tiles: its extent is not in the CB/DB registers, and
    // computing it from pitch and slices gives larger surfaces. The driver follows the setup with
    // a NOP holding the extent; it is taken from there.
    const u32 reg = Bank::Context + (body[0] & 0xFFFF);
    const u32* values = body + 1;
    const u32 count_field = body_words - 1; // the header's count: the NOP's offset in `values`
    if (reg >= CbColor0Base && reg < CbColor0Base + 8 * CbColorStride &&
        (reg - CbColor0Base) % CbColorStride == 0) {
        const u32 target = (reg - CbColor0Base) / CbColorStride;
        if (count_field == 0x0E || count_field == 0x0D || count_field == 0x0B) {
            ASSERT_MSG(values[count_field] == NopHeader, "no extent hint after the CB setup");
            last_cb_extent[target].raw = values[count_field + 1];
        } else {
            last_cb_extent[target].raw = 0;
        }
    } else if (reg >= CbColor0Cmask && reg < CbColor0Cmask + 8 * CbColorStride &&
               (reg - CbColor0Cmask) % CbColorStride == 0) {
        if (count_field == 0x04) {
            ASSERT_MSG(values[count_field] == NopHeader, "no extent hint after the CMASK setup");
            last_cb_extent[(reg - CbColor0Cmask) / CbColorStride].raw = values[count_field + 1];
        }
    } else if (reg == DbZInfo) {
        if (count_field == 8) {
            ASSERT_MSG(values[20] == NopHeader, "no extent hint after the DB setup");
            last_db_extent.raw = values[21];
        } else {
            last_db_extent.raw = 0;
        }
    }
}

void CommandProcessor::Draw(Level& level, Op op, const u32* packet, u32 body_words) {
    const u32 header = packet[0];
    const u32* body = packet + 1;
    const void* at = packet;
    const bool direct =
        op == Op::DrawIndex2 || op == Op::DrawIndexOffset2 || op == Op::DrawIndexAuto;
    if (direct) {
        if (!rasterizer) {
            return;
        }
        // The submission's own draws were prepared ahead (taken even when skipped).
        void* prepared = level.prepared ? BinePs4::Render()->draw_prep_next_draw(rasterizer) : nullptr;
        // BB_GAME_ASYNC: the exact guest address of this DRAW_INDEX packet, the key the game's
        // GX thread published its prepared user data under.
        const u64 guest_draw_addr = GuestPacket(level, packet);
        const u64 submit_stamp = level.stamp;
        if (PredicationSkips(header) || skip_repaired_work) {
            return;
        }
        if (BbGnmShadow::Enabled()) {
            const u32* guest = level.guest_begin + (packet - level.begin);
            bool ready_admitted = false;
            if (BbGnmShadow::NeedsAdmission() && BbGnmReady::Wanted()) {
                ready_admitted = BbGnmReady::ProbeDrawAdmission(
                    reinterpret_cast<u64>(guest), submit_stamp);
            }
            BbGnmShadow::CompareDraw(reinterpret_cast<u64>(guest), u32(op), packet,
                                     regs, ready_admitted, submit_stamp);
        }
        if (BinePs4::GameVk()->on_demand_admit_enabled() != 0) {
            u64 dcb_lo = 0;
            u64 dcb_hi = 0;
            if (!queues[0].works.empty() && queues[0].works.front() != nullptr) {
                const Work& root_work = *queues[0].works.front();
                const u32* guest_dcb =
                    root_work.copy ? root_work.copy->guest_dcb : root_work.dcb.data();
                dcb_lo = reinterpret_cast<u64>(guest_dcb);
                dcb_hi = dcb_lo + u64(root_work.dcb.size()) * sizeof(u32);
            } else if (level.depth == 0) {
                dcb_lo = reinterpret_cast<u64>(level.guest_begin);
                dcb_hi = dcb_lo + u64(level.end - level.begin) * sizeof(u32);
            }
            if (level.depth == 0) {
                BinePs4::Render()->rasterizer_set_direct_cb_ranges(rasterizer, dcb_lo, dcb_hi, 0,
                                                                   0);
            } else {
                const u64 ib_lo = reinterpret_cast<u64>(level.guest_begin);
                const u64 ib_hi = ib_lo + u64(level.end - level.begin) * sizeof(u32);
                BinePs4::Render()->rasterizer_set_direct_cb_ranges(rasterizer, dcb_lo, dcb_hi,
                                                                   ib_lo, ib_hi);
            }
        }
        NoteReadyTargets();
        switch (op) {
        case Op::DrawIndex2:
            ScopeMarker(rasterizer, "gfx:{}:DrawIndex2", fmt::make_format_args(at), [&] {
                BinePs4::Render()->rasterizer_draw(rasterizer, 1, 0, prepared, guest_draw_addr,
                                                   submit_stamp, regs.reg_array.data(),
                                                   Gcn::Regs::NumRegs);
            });
            break;
        case Op::DrawIndexOffset2:
            ScopeMarker(rasterizer, "gfx:{}:DrawIndexOffset2", fmt::make_format_args(at), [&] {
                BinePs4::Render()->rasterizer_draw(rasterizer, 1, body[1], prepared,
                                                   guest_draw_addr, submit_stamp,
                                                   regs.reg_array.data(),
                                                   Gcn::Regs::NumRegs);
            });
            break;
        default:
            ScopeMarker(rasterizer, "gfx:{}:DrawIndexAuto", fmt::make_format_args(at), [&] {
                BinePs4::Render()->rasterizer_draw(rasterizer, 0, 0, prepared, guest_draw_addr,
                                                   submit_stamp, regs.reg_array.data(),
                                                   Gcn::Regs::NumRegs);
            });
            break;
        }
        return;
    }
    if (PredicationSkips(header) || skip_repaired_work || !rasterizer) {
        return;
    }
    NoteCpUnsyncedIndirect(this);
    const auto draw = DrawIndirect::From(body, body_words);
    const bool indexed = op != Op::DrawIndirect && op != Op::DrawIndirectMulti;
    u32 stride = indexed ? 20 : 16; // the argument records
    u32 count = 1;
    u64 count_address = 0;
    if (op == Op::DrawIndirectMulti || op == Op::DrawIndexIndirectMulti) {
        count = draw.Count();
        stride = draw.Stride();
    } else if (op == Op::DrawIndexIndirectCountMulti) {
        count = draw.MaxCount();
        stride = draw.CountStride();
        count_address = draw.CountInMemory() ? draw.CountAddress() : 0;
    }
    NoteReadyTargets();
    ScopeMarker(rasterizer, "gfx:{}:DrawIndirect", fmt::make_format_args(at), [&] {
        BinePs4::Render()->rasterizer_draw_indirect(
            rasterizer, indexed ? 1 : 0, indirect_args_addr, draw.DataOffset(), stride, count,
            count_address, draw.BaseVertexLoc(), draw.StartInstanceLoc(),
            GuestPacket(level, packet), level.stamp);
    });
}

bool CommandProcessor::WaitRegMemGraphics(Work& work, const u32* body, bool retry) {
    const auto wait = WaitRegMem::From(body);
    const bool stats = Diagnostics::DcbStatsEnabled();
    // An address past any guest mapping (bits above 40) is a malformed packet the submit-time
    // repair did not catch (laptop: the next packet's NOP marker 0x68750004 as its high half):
    // passed instead of a fault reading it.
    if (wait.Memory() && (u64(wait.Address()) >> 40) != 0) {
        static std::atomic<u32> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr, "WAIT_REG_MEM on a garbage address %#llx: passed\n",
                         (unsigned long long)u64(wait.Address()));
        }
        return true;
    }
    // Display buffer labels: written when the flip is done. With nothing else to run, this
    // thread sleeps until then instead of spinning.
    if (wait.Memory() && vo_port && vo_port->IsVoLabel(reinterpret_cast<const u64*>(wait.Address())) &&
        num_submits == QueueSize(GfxQueueId)) {
        // The recording thread catches up here once a frame, whether the buffer is free already
        // or not: decoding frames ahead of it (no drain when the label was free) was followed by
        // GPU hangs in another game (indirect draws with garbage arguments).
        // BB_VO_LABEL_DRAIN=0: no catch-up when the buffer is free already (the recording side
        // keeps working on the frame while this thread decodes the next one).
        static const bool drain_free = !bb_env_off("BB_VO_LABEL_DRAIN");
        const bool label_ready =
            wait.Memory() ? wait.Test(nullptr) : wait.TestValue(regs.ReadPm4(wait.Register()));
        const bool skip_free_drain =
            PacingOverlapCpEnabled() && label_ready && !HasCpUnsyncedIndirect(this);
        if (rasterizer && ((!skip_free_drain && drain_free) || !label_ready)) {
            DrainDrawPipeFromCp(this, rasterizer, u32(Op::WaitRegMem));
        }
        if (stats) {
            Diagnostics::NoteWait(0);
        }
        {
            const BinePs4::GameVkProfScope bine_wait_label_prof{
                BineVkProf::Bucket::WaitLabel};
            vo_port->WaitVoLabel([&] { return (wait.Memory() ? wait.Test(nullptr) : wait.TestValue(regs.ReadPm4(wait.Register()))); });
        }
        return true;
    }
    // A fence handed to the draw recording thread counts as written: that thread runs everything
    // in stream order.
    if (u32 value; !retry && wait.Memory() && !BinePs4::Toggle::Disabled(BinePs4::Toggle::PendingFenceWaits) &&
                   PendingFenceValue(wait.Address(), value) && wait.TestValue(value)) {
        if (stats) {
            Diagnostics::NoteWait(1);
        }
        return true;
    }
    if (!retry) {
        work.wait_start = std::chrono::steady_clock::now();
        work.wait_met_at_once = (wait.Memory() ? wait.Test(nullptr) : wait.TestValue(regs.ReadPm4(wait.Register())));
    }
    // A repaired buffer (RepairSubmittedCopy) may hold a wait made of a cut packet's remains,
    // waiting for a value that never comes (laptop: the queue stood still for good): it is passed
    // after BB_REPAIRED_WAIT_MS (500).
    // Likewise within 30 s of a corrupt end-of-pipe packet skipped (the label it should have
    // written never comes: the game stood still, 2026-10-26).
    const auto bad_eop_ms = BbCp::g_bad_eop_at_ms.load(std::memory_order_relaxed);
    const bool bad_eop_recent =
        bad_eop_ms != 0 && BbTime::MonotonicMs() + 1 - bad_eop_ms < 30000;
    if (((work.copy && work.copy->repaired) || bad_eop_recent) &&
        !(wait.Memory() ? wait.Test(nullptr) : wait.TestValue(regs.ReadPm4(wait.Register())))) {
        static const auto limit = std::chrono::milliseconds([] {
            const char* env = bb_env("BB_REPAIRED_WAIT_MS");
            return env && *env ? std::atoi(env) : 500;
        }());
        if (std::chrono::steady_clock::now() - work.wait_start > limit) {
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
                std::fprintf(stderr, "WAIT_REG_MEM in a repaired command buffer gave up after %lld ms\n",
                             static_cast<long long>(limit.count()));
            }
            return true;
        }
    }
    {
        const BinePs4::GameVkProfScope bine_wait_regmem_prof{BineVkProf::Bucket::WaitRegMem};
        while (!(wait.Memory() ? wait.Test(nullptr) : wait.TestValue(regs.ReadPm4(wait.Register())))) {
            // The value may come from a fence the recording thread has yet to write: let it catch up
            // before yielding to the other queues.
            if (rasterizer && BinePs4::Render()->rasterizer_draw_pipe_idle(rasterizer) == 0) {
                DrainDrawPipeFromCp(this, rasterizer, u32(Op::WaitRegMem));
                continue;
            }
            // A fence from another queue may wait for work not submitted yet.
            if (rasterizer) {
                const bool eop_fast = EopLatencyFlushEnabled();
                if (eop_fast) {
                    MarkCpuObservedBoundary(static_cast<u32>(CpuBoundaryReason::WaitRegMemStall));
                }
                const bool has_unsub =
                    BinePs4::Render()->rasterizer_has_unsubmitted_signals(rasterizer) != 0;
                const bool has_spans =
                    eop_fast && BinePs4::Render()->rasterizer_has_pending_game_vk_spans &&
                    BinePs4::Render()->rasterizer_has_pending_game_vk_spans(rasterizer) != 0;
                if (has_unsub || has_spans) {
                    if (eop_fast && BinePs4::Render()->rasterizer_flush_pending_game_vk_spans) {
                        BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 1);
                    }
                    BinePs4::Render()->rasterizer_flush(rasterizer);
                }
            }
            return false;
        }
    }
    if (stats) {
        const double waited_ms = BbTime::MillisecondsSince(work.wait_start);
        Diagnostics::NoteWait(work.wait_met_at_once ? 2 : 3, waited_ms);
    }
    return true;
}

void CommandProcessor::CopyData(const u32* body) {
    // Values known when decoded (immediates, registers, the clock) are written by the GPU in
    // stream order like WRITE_DATA; copies from memory or GDS are GPU copies like DMA_DATA.
    const auto copy = BbCp::CopyData::From(body);
    const u32 bytes = copy.Bytes();
    const auto src = copy.Source();
    const auto dst = copy.Destination();
    const bool to_memory = dst == BbCp::CopyData::DstMemory || dst == BbCp::CopyData::DstL2 ||
                           dst == BbCp::CopyData::DstMemoryAsync;
    const bool from_memory = src == BbCp::CopyData::SrcMemory || src == BbCp::CopyData::SrcL2;
    std::optional<u64> value;
    switch (src) {
    case BbCp::CopyData::SrcImmediate:
        value = copy.w[1] | (bytes == 8 ? u64(copy.w[2]) << 32 : 0);
        break;
    case BbCp::CopyData::SrcRegister: {
        const u32 reg = copy.w[1] & 0x3FFFF;
        if (reg + bytes / 4 <= Gcn::Regs::NumRegs) {
            value = regs.reg_array[reg] | (bytes == 8 ? u64(regs.reg_array[reg + 1]) << 32 : 0);
        }
        break;
    }
    case BbCp::CopyData::SrcClock:
        value = GpuClock64(); // the clock of the end-of-pipe timestamps
        break;
    default:
        break;
    }
    if (to_memory) {
        BbGnmAdmitContracts::NoteGpuCommandWrite(copy.DstAddress(), bytes);
        BbGameAsync::BeginGpuMemWrite();
        BinePs4::ChunkEpoch::Bump(copy.DstAddress(), bytes);
    }
    if (src == BbCp::CopyData::SrcClock && rasterizer && to_memory && bytes == 8) {
        const VAddr target = copy.DstAddress();
        const bool queued =
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::GpuClockCopyTask),
                &target, sizeof(target), BinePs4::Toggle::PipelinedMemoryWrites, 0) != 0;
        BbGameAsync::EndGpuMemWrite();
        if (queued) {
            BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, target, bytes);
        }
        return;
    }
    const bool handled_source = value || from_memory || src == BbCp::CopyData::SrcGds;
    if (!rasterizer || !handled_source || !(to_memory || dst == BbCp::CopyData::DstGds)) {
        if (to_memory) {
            BbGameAsync::EndGpuMemWrite();
        }
        static bool warned = false;
        if (!std::exchange(warned, true)) {
            LOG_WARNING(Render, "COPY_DATA from {} to {} ({} bytes) not done", u32(src),
                        u32(dst), bytes);
        }
        return;
    }
    if (to_memory && value) {
        // A WRITE_DATA of the value, through its path (GPU write, fence tracking).
        alignas(8) std::array<u32, 6> packet{};
        // The type-3 base is derived from the contributor table: a tampered table writes a
        // malformed PM4 header, so the command processor cannot execute this write.
        packet[0] = BinePs4::Pm4Type3Base() | ((3 + bytes / 4 - 1) << 16) |
                    (u32(Op::WriteData) << 8);
        packet[1] = WriteData::DstMemory << 8;
        packet[2] = u32(copy.DstAddress());
        packet[3] = u32(copy.DstAddress() >> 32);
        std::memcpy(&packet[4], &*value, bytes);
        const bool queued =
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::WriteDataTask),
                packet.data(), (Header{packet[0]}.BodyWords() + 1) * sizeof(u32),
                BinePs4::Toggle::PipelinedMemoryWrites, 0) != 0;
        BbGameAsync::EndGpuMemWrite();
        if (queued) {
            NoteCpPotentialIndirectWrite(this, copy.DstAddress(), bytes, indirect_args_addr);
            NotePendingWrite(copy.DstAddress(), &packet[4], bytes);
            BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, copy.DstAddress(),
                                                                 bytes);
        }
        return;
    }
    Tasks::CopyTask task{};
    task.num_bytes = bytes;
    task.dst_gds = dst == BbCp::CopyData::DstGds;
    task.dst = task.dst_gds ? copy.w[3] : copy.DstAddress();
    if (value) {
        task.fill = true;
        task.value = *value;
    } else {
        task.src_gds = src == BbCp::CopyData::SrcGds;
        task.src = task.src_gds ? copy.w[1] : copy.SrcAddress();
        if (!task.src_gds) {
            BinePs4::Render()->rasterizer_note_pending_read(rasterizer, task.src, bytes);
        }
    }
    BinePs4::Render()->rasterizer_run_in_order(
        rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::CopyDataTask), &task,
        sizeof(task), BinePs4::Toggle::PipelinedMemoryWrites, 0);
    if (to_memory) {
        BbGameAsync::EndGpuMemWrite();
    }
    if (!task.dst_gds) {
        NoteCpPotentialIndirectWrite(this, task.dst, bytes, indirect_args_addr);
        BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, task.dst, bytes);
    }
}

void CommandProcessor::SyncForCpuRead(VAddr address, u64 size) {
    if (!rasterizer) {
        return;
    }
    // The command processor reads memory when it reaches the packet; the GPU work recorded before
    // it may still be queued or running (this thread decodes ahead of it).
    DrainDrawPipeFromCp(this, rasterizer, 260u /* ReasonRasterizer */);
    BinePs4::Render()->rasterizer_finish(rasterizer);
    BinePs4::Render()->rasterizer_read_memory(rasterizer, reinterpret_cast<void*>(1), address, size);
}

bool CommandProcessor::PredicationSkips(u32 header) {
    if (!predication.active || !(header & 1)) {
        return false;
    }
    if (!predication.evaluated) {
        predication.evaluated = true;
        bool any = false, ready = true;
        for (const auto& test : predication.tests) {
            switch (test.op) {
            case SetPredication::ZPass: {
                SyncForCpuRead(test.address, u64(num_counter_pairs) * 16);
                // The samples between each depth block's begin and end counters.
                constexpr u64 Valid = 0x8000000000000000ull;
                const auto* counters = reinterpret_cast<const u64*>(test.address);
                u64 samples = 0;
                for (u32 i = 0; i < num_counter_pairs; ++i) {
                    const u64 begin = counters[i * 2], end = counters[i * 2 + 1];
                    if (!(begin & Valid) || !(end & Valid)) {
                        ready = false;
                        continue;
                    }
                    samples += (end & ~Valid) - (begin & ~Valid);
                }
                any |= samples != 0;
                break;
            }
            case SetPredication::Bool64:
                SyncForCpuRead(test.address, sizeof(u64));
                any |= *reinterpret_cast<const u64*>(test.address) != 0;
                break;
            case SetPredication::Bool32:
                SyncForCpuRead(test.address, sizeof(u32));
                any |= *reinterpret_cast<const u32*>(test.address) != 0;
                break;
            default:
                // PrimCount (streamout overflow): none is tracked; it held.
                any |= !predication.draw_if_true;
                break;
            }
        }
        const bool draw =
            (!ready && predication.hint_no_wait) || (predication.draw_if_true ? any : !any);
        predication.skip = !draw;
    }
    predication.skipped += predication.skip ? 1 : 0;
    return predication.skip;
}

// ---- Constant engine -------------------------------------------------------------------------

template <bool Profile>
CommandProcessor::Status CommandProcessor::RunConstantEngine(Work& work) {
    Walk& walk = work.ce;
    while (!walk.Done()) {
        RunCommands();
        Level& level = walk.levels[walk.top];
        if (level.at >= level.end) {
            --walk.top;
            continue;
        }
        const u32 header = *level.at;
        if ((header >> 30) != 3) {
            UNREACHABLE_MSG("constant engine: PM4 type {} packet", header >> 30);
        }
        const u32 body_words = Header{header}.BodyWords();
        const u32* body = level.at + 1;
        Pm4ProfileScope<Profile> opcode_prof;
        opcode_prof.Start(header);
        switch (Header{header}.Opcode()) {
        case Op::Nop:
            break;
        // SET_BASE index 2 / DUMP_CONST_RAM_OFFSET used to end in UNREACHABLE_MSG here, with or
        // without BB_GNM_LIB_ADMIT_CONTRACTS; they are handled independently of the flag. The
        // destination base lives in the engine like the register file does (Reset() keeps it), and
        // the contracts' CCB walk keeps the same value in submission order.
        case Op::SetBase: {
            if (body_words >= 3) {
                const auto set = SetBase::From(body);
                if (set.Index() == 2u) {
                    cblock.ce_dst_base = set.Address() & ~u64(3);
                }
            }
            break;
        }
        case Op::WriteConstRam:
            std::memcpy(constant_ram.data() + ConstRam::WriteOffset(body), body + 1,
                        (body_words - 1) * sizeof(u32));
            break;
        case Op::DumpConstRam:
        case Op::DumpConstRamOffset: {
            const bool by_offset = Header{header}.Opcode() == Op::DumpConstRamOffset;
            const VAddr address = by_offset ? VAddr(cblock.ce_dst_base + u64(body[2]))
                                            : ConstRam::DumpAddress(body);
            const u32 bytes = ConstRam::DumpBytes(body);
            const u8* from = constant_ram.data() + ConstRam::DumpOffset(body);
            if (BbCeStats::Enabled()) {
                BbCeStats::NoteDump(address, bytes);
            }
            // Earlier draws on the recording thread may still read constants here: only those
            // reading these bytes are waited for.
            if (rasterizer) {
                // BB_CE_LAZY_ROOTS: this engine does use the constant-engine dump; from now on
                // stage A snapshots the v2 SRT roots again instead of resolving them live. Before
                // the wait, so the lazily recorded packets (which noted their reads) are consumed
                // before the dump overwrites them.
                BinePs4::Render()->rasterizer_flush_post_thread(rasterizer);
                BinePs4::Render()->rasterizer_note_const_ram_dump(rasterizer, 0, nullptr, 0);
                // BB_GNM_LIB_ADMIT_CONTRACTS: the submission's CCB walk already tainted this
                // range before the submission's draws were admitted; the call is still made
                // (the taint is idempotent) for the wait it implies without a draw pipe.
                BinePs4::Render()->rasterizer_note_ready_ce_dump(rasterizer, address, bytes);
                BinePs4::Render()->rasterizer_wait_for_pending_reads(rasterizer, address, bytes);
            }
            WatchCommandWrite("DumpConstRam", address, bytes, from);
            BbFreeCheck::Check(address, bytes, from, BbFreeCheck::ConstRam);
            BbGameAsync::BeginGpuMemWrite();
            std::memcpy(reinterpret_cast<void*>(address), from, bytes);
            BbGameAsync::EndGpuMemWrite();
            // BB_HOT_CONSTS_CENSUS: the constant engine's data is where a small binding may
            // read it (and, later, where the port can write it straight into its ring).
            BbHotConsts::NoteConstRamWrite(address, bytes);
            BinePs4::ChunkEpoch::Bump(address, bytes); // a binding memo over it is stale
            // The caches hear of it (in order, on the recording thread). The ring memo hears of it
            // here: a copy made before this write must not be reused for a later draw.
            if (rasterizer) {
                BinePs4::Render()->rasterizer_note_stream_write(rasterizer, address, bytes);
                BinePs4::Render()->rasterizer_note_command_write_in_order(rasterizer, address,
                                                                          from, bytes);
                BinePs4::Ready()->ce_ring_record_dump(address, from, static_cast<u32>(bytes));
            }
            break;
        }
        case Op::IncrementCeCounter:
            ++cblock.ce_count;
            break;
        case Op::WaitOnDeCounterDiff: {
            const u32 ahead = cblock.ce_count - cblock.de_count;
            if (static_cast<s32>(ahead) >= 0 && ahead >= body[0]) {
                opcode_prof.Finish(false);
                return Status::Wait; // the draw engine catches up
            }
            break;
        }
        case Op::IndirectBufferConst: {
            const auto ib = IndirectBuffer::From(body);
            // The chain bit replaces the constant engine's buffer: the rest of it never runs.
            if (ib.Chain()) {
                walk.Replace({ib.Address(), ib.Dwords()});
                opcode_prof.Finish();
                continue;
            }
            level.at += 1 + body_words;
            walk.Push({ib.Address(), ib.Dwords()}, level.depth + 1);
            opcode_prof.Finish();
            continue;
        }
        default:
            UNREACHABLE_MSG("constant engine: PM4 opcode {:#x} not handled",
                            u32(Header{header}.Opcode()));
        }
        opcode_prof.Finish();
        level.at += 1 + body_words;
    }
    return Status::Done;
}

// ---- Fences handed to the draw recording thread ----------------------------------------------

void CommandProcessor::DropReachedFences() {
    while (!pending_fences.empty() &&
           BinePs4::Render()->rasterizer_draw_pipe_reached(
               rasterizer, pending_fences.front().position) != 0 &&
           BinePs4::Render()->rasterizer_signals_published(
               rasterizer, pending_fences.front().position) != 0) {
        pending_fences.pop_front();
    }
}

void CommandProcessor::NotePending(VAddr address, u64 value, u32 bytes, bool eop) {
    BbWriteLog::NoteIntent(address, &value, bytes,
                           eop ? BbWriteLog::FenceIntent : BbWriteLog::EosIntent);
    pending_fences.push_back(
        {address, value, bytes, BinePs4::Render()->rasterizer_draw_pipe_head(rasterizer)});
    BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, address, bytes);
}

void CommandProcessor::NotePendingEop(const EventWriteEop& eop) {
    DropReachedFences();
    eop.Signal([&](void* address, u64 value,
                   u32 bytes) { NotePending(reinterpret_cast<VAddr>(address), value, bytes, true); },
               [] {});
}

void CommandProcessor::NotePendingEos(const EventWriteEos& eos) {
    DropReachedFences();
    if (eos.Command() == EventWriteEos::SignalFence) {
        NotePending(eos.Address(), eos.Value(), sizeof(u32), false);
    }
}

void CommandProcessor::NotePendingWrite(VAddr address, const u32* data, u32 bytes) {
    if (bytes > sizeof(u64)) {
        return; // labels are small; larger writes are not waited on
    }
    u64 value = 0;
    std::memcpy(&value, data, bytes);
    pending_fences.push_back(
        {address, value, bytes, BinePs4::Render()->rasterizer_draw_pipe_head(rasterizer)});
}

bool CommandProcessor::PendingFenceValue(VAddr address, u32& value) {
    for (auto it = pending_fences.rbegin(); it != pending_fences.rend(); ++it) {
        if (BinePs4::Render()->rasterizer_draw_pipe_reached(rasterizer, it->position) != 0 &&
            BinePs4::Render()->rasterizer_signals_published(rasterizer, it->position) != 0) {
            break; // written already, or a queued GPU signal (below)
        }
        if (address >= it->address && address + sizeof(u32) <= it->address + it->num_bytes) {
            value = u32(it->data >> ((address - it->address) * 8));
            return true;
        }
    }
    // Past the recording thread, a fence waits for the GPU to finish the work
    // before it; in stream order it is met already.
    if (rasterizer) {
        u64 data = 0;
        if (BinePs4::Render()->rasterizer_pending_signal_value(rasterizer, address, &data) != 0) {
            value = u32(data);
            return true;
        }
        if ((address & 7) == 4 &&
            BinePs4::Render()->rasterizer_pending_signal_value(rasterizer, address - 4, &data) != 0) {
            value = u32(data >> 32); // the high half of a 64-bit fence
            return true;
        }
    }
    return false;
}

size_t CommandProcessor::QueueSize(u32 queue) {
    std::scoped_lock lock{queues[queue].mutex};
    return queues[queue].works.size();
}

} // namespace BbCp
