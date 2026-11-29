// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <algorithm>
#include "platform/ps4_core_api.h"
#include <chrono>
#include <filesystem>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <pthread.h>
#include <sys/resource.h>
#ifndef _WIN32
#include <sys/syscall.h>
#endif
#include <csignal>
#include <dlfcn.h>
#include <sys/uio.h>
#include <unistd.h>

#include <fmt/format.h>

#include "bbport_ce_stats.h"
#include "bbport_free_check.h"
#include "cp_submit_profile.h"
#include "bbport_write_log.h"
#include "platform/ps4_common.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_queue.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"
#include "gnm_lib/bbport_gnm_verify.h"
#include "cp/command_processor.h"
#include "cp/zero_cp_assembler.h"
#include "cp/zero_cp_records.h"
#include "cp/cp_diagnostics.h"
#include "cp/cp_packets.h"
#include "shim/gnm_fold_record.h"
#include "shim/gnm_fold_overlap.h"
#include "shim/gnm_state.h"
#include "cp/cp_tasks.h"
#include "cp/pm4_selftest.h"
#include "platform/interrupts.h"
#include "platform/ps4_host_bridge.h"
#include "platform/videoout/videoout.h"

namespace BbCp {

std::array<u8, 48 * 1024> CommandProcessor::constant_ram;


namespace {

std::atomic<u64> g_guest_submit_seq{0};
std::atomic<CommandProcessor*> g_active_cp{nullptr};
std::atomic<void*> g_active_rasterizer{nullptr};
std::atomic<u32> g_more_queued_submits{0};
std::atomic<bool> g_guest_wait_flush_pending{false};
std::atomic<u32> g_cpu_observed_boundary{0};

constexpr u32 kReasonSubmissionEnd = 259u;

bool PeekReadyLibSetRegBridge(void* /*ctx*/, std::uint64_t guest_pkt_va) noexcept {
    return BbGnmReady::IsLibSetReg(guest_pkt_va);
}

bool SafeReadGuestBytesBridge(void* /*ctx*/, std::uint64_t guest_va, void* out_dst,
                              std::size_t num_bytes) noexcept {
    if (num_bytes == 0u) {
        return true;
    }
    const BineGuestMemoryOps* const gm = BinePs4::HostGuestMemory();
    if (gm == nullptr || gm->is_mapped == nullptr || !gm->is_mapped(guest_va, num_bytes)) {
        return false;
    }
    if (gm->read_backing != nullptr) {
        gm->read_backing(guest_va, out_dst, num_bytes);
        return true;
    }
    if (gm->read_guest != nullptr) {
        return gm->read_guest(guest_va, out_dst, num_bytes) != 0;
    }
    return false;
}

bool IsGuestRangeGpuModifiedBridge(void* /*ctx*/, std::uint64_t guest_va,
                                   std::size_t num_bytes) noexcept {
    if (num_bytes == 0u) {
        return false;
    }
    const BineCoherenceOps* const coh =
        BinePs4::g_coherence_ops.load(std::memory_order_acquire);
    if (coh == nullptr || coh->layer_lookup_in_place == nullptr) {
        return false;
    }
    BineLayerSourceSpan span{};
    coh->layer_lookup_in_place(guest_va, num_bytes, &span);
    if (span.kind == 1u) { // InPlace: entire range resolves to unmodified CPU-backed source
        return false;
    }
    if (span.kind == 2u) { // Mirror: entire range resides in GPU-written VRAM mirror
        return true;
    }
    if (span.kind == 3u) {
        // Mixed: either part of `[guest_va, +num_bytes)` has valid VRAM mirror blocks
        // (`AnyValidLocked && !AllValidLocked`), OR the range straddles two adjacent CPU
        // `InPlace` allocations. Probe 4 KiB pages so genuine partial VRAM mirrors are rejected
        // while clean multi-chunk CPU `InPlace` ranges succeed without `bine-sdk` ABI changes.
        const std::uint64_t end_va = guest_va + num_bytes;
        if (end_va < guest_va) {
            return true;
        }
        std::uint64_t cur = guest_va;
        while (cur < end_va) {
            const std::uint64_t next_page = (cur & ~0xFFFull) + 0x1000ull;
            const std::uint64_t step_end =
                (next_page > cur && next_page < end_va) ? next_page : end_va;
            BineLayerSourceSpan page_span{};
            coh->layer_lookup_in_place(cur, step_end - cur, &page_span);
            if (page_span.kind != 1u) {
                return true;
            }
            cur = step_end;
        }
    }
    return false;
}

bool QueryHostVmaBridge(void* ctx, std::uint64_t guest_va, std::int32_t* out_prot,
                        std::int32_t* out_type, std::uint64_t* out_end) noexcept {
    const auto* gm = static_cast<const BineGuestMemoryOps*>(ctx);
    return gm != nullptr && gm->vma_info != nullptr &&
           gm->vma_info(guest_va, out_prot, out_type, out_end);
}

bool IsGuestRangeReadOnlyBridge(void* /*ctx*/, std::uint64_t guest_va,
                                std::size_t num_bytes) noexcept {
    const BineGuestMemoryOps* const gm = BinePs4::HostGuestMemory();
    return ZeroCp::IsVmaRangeUnaliasedReadOnly(
        &QueryHostVmaBridge, const_cast<BineGuestMemoryOps*>(gm), guest_va, num_bytes);
}

[[nodiscard]] ZeroCp::GuestMemoryCallbacks MakeZeroCpMemCallbacks() noexcept {
    return ZeroCp::GuestMemoryCallbacks{
        .read_bytes = &SafeReadGuestBytesBridge,
        .read_ctx = nullptr,
        .is_gpu_modified = &IsGuestRangeGpuModifiedBridge,
        .gpu_modified_ctx = nullptr,
        .is_read_only = &IsGuestRangeReadOnlyBridge,
        .read_only_ctx = nullptr,
    };
}

bool ConsumeRecordedDrawShadowBridge(std::uint64_t packet_addr) noexcept {
    const auto* gvd = BinePs4::GameVk();
    return gvd && gvd->consume_recorded_draw_for_shadow &&
           gvd->consume_recorded_draw_for_shadow(0, 0, packet_addr, nullptr, 0) != 0;
}

template <typename Fn>
void SignalAfterGpuBridge(Vulkan::Rasterizer* rast, Fn&& fn) {
    if (!rast) return;
    using Decayed = std::decay_t<Fn>;
    auto* heap = new Decayed(std::forward<Fn>(fn));
    BinePs4::Render()->rasterizer_signal_after_gpu(
        rast,
        +[](void* ctx) { (*static_cast<Decayed*>(ctx))(); },
        heap,
        +[](void* ctx) { delete static_cast<Decayed*>(ctx); },
        0, 0, 0);
}

constexpr u32 ComputeShOffset = 0x200; ///< COMPUTE_* in the SH bank
constexpr u32 ComputeWords = sizeof(ComputeProgram) / 4;

bool InComputeRange(u32 sh_offset) {
    return sh_offset >= ComputeShOffset && sh_offset <= ComputeShOffset + ComputeWords;
}

u32 BodyWords(u32 header) {
    return ((header >> 16) & 0x3FFF) + 1;
}

} // namespace

// ---- Registers -------------------------------------------------------------------------------

u64 CommandProcessor::HashRegisterPacket(u64 checksum, const u32* words, u32 count) {
    for (u32 i = 0; i < count; ++i) {
        checksum = (checksum ^ words[i]) * 0x9E3779B97F4A7C15ull;
        checksum ^= checksum >> 29;
    }
    return checksum;
}

void CommandProcessor::ApplyGraphicsRegisterPacket(Regs& regs, const u32* packet, u64& checksum,
                                                   RegDirty* dirty, Gcn::RegTouched* touched,
                                                   bool hash, u64 packet_guest) {
    const u32 header = packet[0];
    const u32 body_words = BodyWords(header);
    const u32* body = packet + 1;
    const auto mark = [&](u32 index, u32 count) {
        if (dirty) {
            dirty->Mark(index, count);
        }
        if (touched) {
            touched->Mark(index, count);
        }
    };
    const auto set = [&](u32 bank) {
        const u32 index = bank + (body[0] & 0xFFFF);
        const u32 count = body_words - 1;
        regs.WritePm4Range(index, body + 1, count);
        mark(index, count);
        if (packet_guest != 0) {
            BbGnmShadow::NoteRegisterPacket(index, count, packet_guest);
            BbGnmVerify::OnRegisterPacket(index, body + 1, count, packet_guest);
        }
    };
    const auto write = [&](u32 index, u32 value) {
        regs.reg_array[index] = value;
        mark(index, 1);
        if (packet_guest != 0) {
            BbGnmShadow::NoteRegisterPacket(index, 1, packet_guest);
        }
    };
    switch (Header{header}.Opcode()) {
    case Op::ClearState:
        if (touched) {
            Gcn::ResetRegs(regs, *touched);
        } else {
            regs.SetDefaults();
        }
        if (dirty) {
            dirty->Clear();
            dirty->reset = true;
        }
        break;
    case Op::SetConfigReg:
        set(Bank::Config);
        break;
    case Op::SetContextReg:
        set(Bank::Context);
        break;
    case Op::SetShReg:
        // The compute program goes to the queue's compute state, not the file.
        if (InComputeRange(body[0] & 0xFFFF)) {
            return;
        }
        set(Bank::Sh);
        break;
    case Op::SetUconfigReg:
        set(Bank::Uconfig);
        break;
    case Op::IndexType:
        write(Reg::VgtDmaIndexType, body[0]);
        break;
    case Op::DrawIndex2:
        // max size, base low, base high, index count, draw initiator
        write(Reg::VgtDmaMaxSize, body[0]);
        write(Reg::VgtDmaBase, body[1]);
        write(Reg::VgtDmaBaseHi, (regs.reg_array[Reg::VgtDmaBaseHi] & ~0xFFu) | (body[2] & 0xFF));
        write(Reg::VgtNumIndices, body[3]);
        write(Reg::VgtDrawInitiator, body[4]);
        break;
    case Op::DrawIndexOffset2:
        // max size, index offset, index count, draw initiator
        write(Reg::VgtDmaMaxSize, body[0]);
        write(Reg::VgtNumIndices, body[2]);
        write(Reg::VgtDrawInitiator, body[3]);
        break;
    case Op::DrawIndexAuto:
        write(Reg::VgtNumIndices, body[0]);
        write(Reg::VgtDrawInitiator, body[1]);
        break;
    case Op::NumInstances:
        write(Reg::VgtNumInstances, body[0]);
        break;
    case Op::IndexBase:
        write(Reg::VgtDmaBase, body[0]);
        write(Reg::VgtDmaBaseHi, (regs.reg_array[Reg::VgtDmaBaseHi] & ~0xFFu) | (body[1] & 0xFF));
        break;
    case Op::IndexBufferSize:
        write(Reg::VgtNumIndices, body[0]);
        break;
    case Op::EventWrite:
        // A streamout flush: the offsets are updated at once (no streamout here).
        if ((body[0] & 0x3F) != EventWrite::SoVgtStreamoutFlush) {
            return;
        }
        write(Reg::CpStrmoutCntl, regs.reg_array[Reg::CpStrmoutCntl] | 1);
        break;
    default:
        return;
    }
    if (hash) {
        checksum = HashRegisterPacket(checksum, packet, body_words + 1);
    }
}

// ---- Thread ----------------------------------------------------------------------------------

bool SubmitCoalesceEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_SUBMIT_COALESCE");
    return enabled;
}

u64 SubmitCoalesceMaxUs() noexcept {
    static const u64 max_us = [] {
        const long long v = bb_env_int("BB_SUBMIT_COALESCE_MAX_US", 6000ll);
        return static_cast<u64>(std::clamp(v, 0ll, 1'000'000ll));
    }();
    return max_us;
}

bool EopLatencyFlushEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if ((cur & 2ull) != 0ull && static_cast<u32>(cur >> 32) == ep) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = bb_env_on("BB_EOP_LATENCY_FLUSH") != 0;
    cached_state.store((static_cast<u64>(ep) << 32) | 2ull | (on ? 1ull : 0ull),
                       std::memory_order_relaxed);
    return on;
}

void MarkCpuObservedBoundary(u32 reason_mask) noexcept {
    if (reason_mask != 0u) {
        g_cpu_observed_boundary.fetch_or(reason_mask, std::memory_order_release);
    }
}

u32 PeekCpuObservedBoundary() noexcept {
    return g_cpu_observed_boundary.load(std::memory_order_acquire);
}

u32 ConsumeCpuObservedBoundary() noexcept {
    return g_cpu_observed_boundary.exchange(0u, std::memory_order_acq_rel);
}

void* ActiveRasterizer() noexcept {
    return g_active_rasterizer.load(std::memory_order_acquire);
}

void SetMoreQueuedSubmitsHint(u32 count) noexcept {
    g_more_queued_submits.store(count, std::memory_order_relaxed);
}

u32 MoreQueuedSubmitsHint() noexcept {
    return g_more_queued_submits.load(std::memory_order_relaxed);
}

void RequestGuestWaitFlush() noexcept {
    const bool coalesce = SubmitCoalesceEnabled();
    const bool eop_fast = EopLatencyFlushEnabled();
    if (!coalesce && !eop_fast) {
        return;
    }
    if (eop_fast) {
        MarkCpuObservedBoundary(static_cast<u32>(CpuBoundaryReason::GuestWait));
    }
    CommandProcessor* const cp = g_active_cp.load(std::memory_order_acquire);
    void* const rast = g_active_rasterizer.load(std::memory_order_acquire);
    const auto* const render = BinePs4::Render();
    if (!cp || !rast || !render) {
        return;
    }
    const bool has_unsub = render->rasterizer_has_unsubmitted_signals &&
                           render->rasterizer_has_unsubmitted_signals(rast) != 0;
    const bool has_spans = eop_fast && render->rasterizer_has_pending_game_vk_spans &&
                           render->rasterizer_has_pending_game_vk_spans(rast) != 0;
    if (!has_unsub && !has_spans) {
        return;
    }
    if (g_guest_wait_flush_pending.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    cp->SendLightCommand([] {
        g_guest_wait_flush_pending.store(false, std::memory_order_release);
        void* const r = g_active_rasterizer.load(std::memory_order_acquire);
        const auto* const ops = BinePs4::Render();
        if (!r || !ops) {
            return;
        }
        const bool unsub = ops->rasterizer_has_unsubmitted_signals &&
                           ops->rasterizer_has_unsubmitted_signals(r) != 0;
        const bool spans = EopLatencyFlushEnabled() && ops->rasterizer_has_pending_game_vk_spans &&
                           ops->rasterizer_has_pending_game_vk_spans(r) != 0;
        if (!unsub && !spans) {
            return;
        }
        if (ops->rasterizer_pipe_signals && ops->rasterizer_pipe_signals(r) != 0) {
            ops->rasterizer_request_signal_flush(r);
        } else {
            if (ops->rasterizer_flush_pending_game_vk_spans) {
                ops->rasterizer_flush_pending_game_vk_spans(r, 1);
            }
            if (ops->rasterizer_flush) {
                ops->rasterizer_flush(r);
            }
        }
    });
}

CommandProcessor::CommandProcessor()
    : guest_markers_enabled{BinePs4::IsVkGuestMarkersEnabled()},
      submit_in_flight_tracker{std::make_unique<ZeroCp::ZeroCpInFlightTracker>()} {
    g_active_cp.store(this, std::memory_order_release);
    thread = std::jthread{[this](std::stop_token stop) { Run(stop); }};
    if (!bb_env_off("BB_STALL_REPORT")) {
        stall_watch = std::jthread{[this](std::stop_token stop) { StallWatch(stop); }};
    }
}

CommandProcessor::Work::~Work() {
    if (direct_spans != nullptr) {
        BinePs4::GameVk()->release_span_list(direct_spans);
        direct_spans = nullptr;
    }
    if (zero_cp_plan && ZeroCp::PlanPoolEnabled()) {
        ZeroCp::ReleaseSubmissionPlan(std::move(zero_cp_plan));
    }
}

CommandProcessor::~CommandProcessor() {
    g_active_cp.store(nullptr, std::memory_order_release);
    g_active_rasterizer.store(nullptr, std::memory_order_release);
    if (stall_watch.joinable()) {
        stall_watch.request_stop();
        stall_watch.join();
    }
    thread.request_stop();
    {
        std::scoped_lock lock{submit_mutex};
        submit_cv.notify_all();
    }
    thread.join();
    ZeroCp::ReportZeroCpRecords();
    ZeroCp::ReportZeroCpAssembler();
}

void CommandProcessor::SubmitDone(u64 frame) noexcept {
    if (frame != 0 && (frame % 120u) == 0u && ZeroCp::AssemblerEnabled() &&
        BinePs4::GameVk() != nullptr && BinePs4::GameVk()->report_enabled() != 0) {
        ZeroCp::ReportZeroCpPeriodic();
    }
    std::scoped_lock lock{submit_mutex};
    if (frame != 0) {
        frame_ends.emplace_back(submissions_total, frame);
    }
    submit_done = true;
    submit_cv.notify_one();
}

void CommandProcessor::WaitGpuIdle() noexcept {
    std::unique_lock lock{submit_mutex};
    submit_cv.wait(lock, [this] { return num_submits == 0; });
}

bool CommandProcessor::IsGpuIdle() const {
    static const bool use_retired = !bb_env_off("BB_WORK_RETIRED");
    // BB_SUBMIT_LOCK=decode with honest labels: decoded is enough.
    return num_submits == 0 && (work_retired || !use_retired || BbGnm::SubmitLockOnDecode());
}

void CommandProcessor::RunCommands() {
    const BinePs4::GameVkProfScope bine_run_commands_prof{BineVkProf::Bucket::RunCommands};
    while (num_commands) {
        BinePs4::UniqueFunction<void()> command;
        {
            // Light commands (SendLightCommand) only queue ordered work: no drain.
            std::scoped_lock lock{submit_mutex};
            if (!light_commands.empty()) {
                command = std::move(light_commands.front());
                light_commands.pop_front();
                --num_commands;
            }
        }
        if (command) {
            // A light command (SendLightCommand) may render or wait for the GPU: a pending run of
            // recorded same-pass spans is GPU work ordered before it, so it executes first. The
            // call is a single bool check when nothing is pending.
            if (rasterizer) {
                BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 0);
            }
            command();
            continue;
        }
        // Commands touch the caches and record into the scheduler: the draw recording thread
        // must be idle, for each one (one arriving between two checks ran beside it before).
        if (rasterizer) {
            BinePs4::Render()->rasterizer_drain_draw_pipe(rasterizer, 257u /* ReasonCommands */);
        }
        {
            std::scoped_lock lock{submit_mutex};
            if (commands.empty()) {
                continue;
            }
            command = std::move(commands.front());
            commands.pop_front();
            --num_commands;
        }
        command();
    }
}

void CommandProcessor::WaitForWork(std::stop_token stop) {
    const auto has_work = [this] { return num_commands || num_submits || submit_done; };
    // Fences and GPU-written labels wait for work not submitted yet; flush once the coalescing
    // deadline expires (anti-spin-wait safeguard for guest user-space polling loops).
    const bool eop_fast = EopLatencyFlushEnabled();
    if (rasterizer && (BinePs4::Render()->rasterizer_has_unsubmitted_signals(rasterizer) != 0 ||
                       BinePs4::Render()->rasterizer_draw_pipe_idle(rasterizer) == 0 ||
                       (eop_fast && BinePs4::Render()->rasterizer_has_pending_game_vk_spans &&
                        BinePs4::Render()->rasterizer_has_pending_game_vk_spans(rasterizer) != 0))) {
        static const auto legacy_idle_wait = std::chrono::microseconds([] {
            const char* env = bb_env("BB_HONEST_IDLE_US");
            return env ? std::strtoll(env, nullptr, 10) : 200ll;
        }());
        constexpr auto kEopFastPauseWindow = std::chrono::microseconds(50);
        const bool immediate_boundary = eop_fast && PeekCpuObservedBoundary() != 0u;
        const auto wait_window =
            immediate_boundary
                ? std::chrono::microseconds(0)
                : (eop_fast
                       ? std::min(kEopFastPauseWindow,
                                  SubmitCoalesceEnabled()
                                      ? std::chrono::microseconds(SubmitCoalesceMaxUs())
                                      : legacy_idle_wait)
                       : (SubmitCoalesceEnabled()
                              ? std::chrono::microseconds(SubmitCoalesceMaxUs())
                              : legacy_idle_wait));
        bool woke = false;
        if (wait_window.count() > 0) {
            std::unique_lock lock{submit_mutex};
            woke = BinePs4::WaitFor(submit_cv, lock, wait_window,
                                    [&] { return has_work() || stop.stop_requested(); });
        } else {
            std::scoped_lock lock{submit_mutex};
            woke = has_work() || stop.stop_requested();
        }
        if (!woke && !stop.stop_requested()) {
            if (eop_fast) {
                MarkCpuObservedBoundary(static_cast<u32>(CpuBoundaryReason::CpPause));
            }
            if (BinePs4::Render()->rasterizer_pipe_signals(rasterizer) != 0) {
                // The recording thread submits once it gets there (waiting for it to run dry,
                // tens of ms in heavy scenes, held up the guest's next submission).
                BinePs4::Render()->rasterizer_request_signal_flush(rasterizer);
            } else {
                static const bool submit_gaps_cut = bb_env_on("BB_SUBMIT_GAPS_CUT") != 0;
                const bool need_flush =
                    !submit_gaps_cut || SubmitCoalesceEnabled() || eop_fast ||
                    BinePs4::Render()->rasterizer_has_unsubmitted_signals(rasterizer) != 0;
                if (need_flush) {
                    if (SubmitCoalesceEnabled() || eop_fast) {
                        BinePs4::Render()->rasterizer_flush_pending_game_vk_spans(rasterizer, 1);
                    }
                    BinePs4::Render()->rasterizer_flush(rasterizer);
                }
            }
        }
    }
    const auto idle_start = std::chrono::steady_clock::now();
    BinePs4::Timeline::Note(BinePs4::Timeline::DecoderIdleBegin);
    // A frame comes in ~20 submissions: waking from the condition variable for each took tens of
    // microseconds. Spin first, with cores to spare (BB_GPU_SPIN_US, default 200 with 12+
    // hardware threads, else 0).
    static const auto spin_time = std::chrono::microseconds([] {
        if (const char* env = bb_env("BB_GPU_SPIN_US")) {
            return std::max(0, std::atoi(env));
        }
        return (BinePs4::Telemetry() && BinePs4::Telemetry()->threads_available ? BinePs4::Telemetry()->threads_available() : 8u) >= 12 ? 200 : 0;
    }());
    static const bool zero_cp_idle_sleep = !bb_env_off("BB_ZERO_CP_IDLE_SLEEP");
    const bool allow_spin = !(ZeroCp::AssemblerSwitchOn() && zero_cp_idle_sleep);
    if (allow_spin && spin_time.count() > 0) {
        const auto spin_until = idle_start + spin_time;
        for (u32 spins = 1; !has_work() && !stop.stop_requested(); ++spins) {
            _mm_pause();
            if (!(spins & 255) && std::chrono::steady_clock::now() >= spin_until) {
                break;
            }
        }
    }
    {
        std::unique_lock lock{submit_mutex};
        BinePs4::CondvarWait(submit_cv, lock, stop, has_work);
    }
    BinePs4::Stats::Add(
        BINE_STAT_GPU_IDLE_NS,
        u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - idle_start)
                .count()));
    BinePs4::Timeline::Note(BinePs4::Timeline::DecoderIdleEnd);
}

void CommandProcessor::StallWatch(std::stop_token stop) {
    BinePs4::SetCurrentThreadName("bb:StallWatch");
    using Clock = std::chrono::steady_clock;
    constexpr auto Limit = std::chrono::seconds(5);
    u64 last_submitted = ~0ull, last_decoded = ~0ull;
    auto submitted_at = Clock::now(), decoded_at = Clock::now();
    bool reported = false;
    while (!stop.stop_requested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        u64 submitted, decoded, pending;
        {
            std::scoped_lock lock{submit_mutex};
            submitted = submissions_total;
            decoded = decoded_total;
            pending = num_submits;
        }
        const auto now = Clock::now();
        if (submitted != last_submitted) {
            last_submitted = submitted;
            submitted_at = now;
            reported = false;
        }
        if (decoded != last_decoded || pending == 0) {
            last_decoded = decoded;
            decoded_at = now;
        }
        if (reported || submitted == 0) {
            continue;
        }
        if (now - decoded_at >= Limit) {
            reported = true;
            ReportStall("the queues have made no progress for 5 s");
        } else if (now - submitted_at >= Limit) {
            reported = true;
            ReportStall("the guest has submitted nothing for 5 s");
        }
    }
}

void CommandProcessor::ReportStall(const char* why) {
    std::string out;
    {
        std::scoped_lock lock{submit_mutex};
        out = fmt::format("GPU stall report: {} (submitted {}, decoded {}, waiting {}, commands "
                          "{})\n",
                          why, submissions_total, decoded_total, num_submits.load(),
                          num_commands.load());
    }
    // What each queue is at (read beside the command thread: a snapshot, maybe torn).
    for (u32 q = 0; q < num_mapped_queues && q < NumTotalQueues; ++q) {
        Queue& queue = queues[q];
        std::scoped_lock lock{queue.mutex};
        if (q != GfxQueueId && asc_queues.is_allocated(BinePs4::SlotId{q - 1})) {
            const auto& ring = asc_queues[BinePs4::SlotId{q - 1}];
            u32 read = 0;
            const bool readable = Diagnostics::ReadGuest(ring.rptr, &read, sizeof(read));
            out += fmt::format("  compute queue {} (pipe {}): ring {:#x}, {} dwords, read pointer "
                               "{}{}, {} submissions queued\n",
                               q, ring.pipe, ring.ring_base, ring.ring_dwords,
                               readable ? fmt::format("{}", read) : std::string("?"),
                               ring.split_dwords ? fmt::format(" ({} dwords of a split packet)",
                                                             ring.split_dwords)
                                               : std::string{},
                               queue.works.size());
        } else if (!queue.works.empty()) {
            out += fmt::format("  queue {}: {} submissions queued\n", q, queue.works.size());
        }
        if (queue.works.empty()) {
            continue;
        }
        const Work& work = *queue.works.front();
        if (!work.started || work.walk.top < 0) {
            out += "    first one not started\n";
            continue;
        }
        const Level& level = work.walk.levels[work.walk.top];
        u32 header = 0;
        const bool readable =
            level.at < level.end && Diagnostics::ReadGuest(level.at, &header, sizeof(header));
        out += fmt::format("    first one at depth {}: {:#x}, dword {} of {}, packet {}{}\n",
                           work.walk.top, reinterpret_cast<uintptr_t>(level.at),
                           level.at - level.begin, level.end - level.begin,
                           readable && (header >> 30) == 3
                               ? Diagnostics::OpName(u32(Header{header}.Opcode()))
                               : fmt::format("{:#x}", header),
                           work.waiting_at ? " (waiting)" : "");
    }
    if (rasterizer) {
        char buf[2048];
        buf[0] = '\0';
        BinePs4::Render()->rasterizer_describe_signals(rasterizer, buf, sizeof(buf));
        out += buf;
    }
    out += "  last labels written for the guest (oldest first):\n";
    out += Diagnostics::RecentLabels(40);
    // The command thread's frames (the runtime's SIGUSR2 handler prints its frame-pointer chain
    // to stderr; addresses minus this library's base give the source lines).
    Dl_info self{};
    if (dladdr(reinterpret_cast<void*>(&BodyWords), &self)) {
        out += fmt::format("  command thread {} stack follows ({} at {:#x}):\n", thread_tid,
                           self.dli_fname ? self.dli_fname : "?",
                           reinterpret_cast<uintptr_t>(self.dli_fbase));
    }
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
    // BB_SUBMIT_SYNC_LOG: the queue's waits and the signals submitted for them.
    BinePs4::Render()->submit_sync_report(why);
    if (bb_env_on("BB_BREADCRUMBS_STALL")) {
        // The stall may be the guest's own (loading, a lock); this shows the last recorded command
        // the GPU marker has not finished (which may not be submitted yet).
        BinePs4::Render()->breadcrumbs_report_unfinished();
    }
    Diagnostics::DumpRolledBackLabels(40);
    std::fflush(stderr);
// Linux: the threads by their thread ids (tgkill, /proc/self/task); macOS has neither.
#if !defined(_WIN32) && !defined(__APPLE__)
    if (thread_tid != 0) {
        syscall(SYS_tgkill, getpid(), thread_tid, SIGUSR2);
    }
#endif
#if !defined(_WIN32) && !defined(__APPLE__)
    // Every thread of the process prints its frames and registers (the runtime's SIGUSR2 handler):
    // when the guest itself stops (its job system, a lock), they say what each one waits for.
    // BB_STALL_THREADS=0: the command thread only.
    static const bool all_threads = !bb_env_off("BB_STALL_THREADS");
    if (all_threads && !bb_env("BB_STALL_THREADS_DONE")) {
        setenv("BB_STALL_THREADS_DONE", "1", 1); // once per run
        std::fputs("  all threads follow (frames: image-relative, then registers and stack):\n", stdout);
        std::fflush(stdout);
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task", ec)) {
            const long tid = std::strtol(entry.path().filename().c_str(), nullptr, 10);
            if (tid > 0 && tid != long(thread_tid)) {
                syscall(SYS_tgkill, getpid(), tid, SIGUSR2);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        }
    }
#endif
}

void CommandProcessor::Run(std::stop_token stop) {
    BinePs4::SetCurrentThreadName("bb:GpuComm");
    if (const auto* t = BinePs4::Telemetry(); t && t->threads_make_critical) t->threads_make_critical();
    if (const auto* t = BinePs4::Telemetry(); t && t->sections_set_command_thread) t->sections_set_command_thread(1);
#if !defined(__APPLE__) // no per-thread CPU clock id on macOS
    if (clockid_t clock; pthread_getcpuclockid(pthread_self(), &clock) == 0) {
        BinePs4::Stats::StoreI32(BINE_STAT_GPU_THREAD_CLOCK, int(clock));
    }
#endif
    thread_id = std::this_thread::get_id();
    thread_tid = u32(gettid());

    // BB_V2_READY_ADMIT_RECORD=1 + BB_V2_READY_SCAN_OFF_CAPTURED=1: the fold publishes the
    // admission and the wait must come before the Ready publication. Pure env (no capture state):
    // with the capture off the wait is a no-op, so the order is unchanged for every other run.
    const bool record_admission =
        BbGnmReady::RecordAdmissionWanted() &&
        (BinePs4::GameVk()->on_demand_admit_enabled() == 0);

    while (!stop.stop_requested()) {
        if (rasterizer && g_active_rasterizer.load(std::memory_order_relaxed) != rasterizer) {
            g_active_rasterizer.store(rasterizer, std::memory_order_release);
        }
        WaitForWork(stop);
        if (stop.stop_requested()) {
            break;
        }
        // The queues in turn: each one's front submission runs until it is done or waits.
        static const bool smart_wait = !bb_env_off("BB_GPU_WAIT_SMART_SPIN");
        constexpr auto SmartSpinWindow = std::chrono::microseconds(40);
        constexpr auto SmartSleepStep = std::chrono::microseconds(75);
        const auto smart_sleep = [&](u32 expected_submits) {
            std::unique_lock lock{submit_mutex};
            submit_cv.wait_for(lock, stop, SmartSleepStep, [&] {
                return stop.stop_requested() ||
                       num_commands.load(std::memory_order_relaxed) != 0 ||
                       num_submits.load(std::memory_order_relaxed) != expected_submits;
            });
        };
        current_queue = -1;
        u32 waits_in_round = 0;
        u32 round_spin = 0;
        bool round_slept = false;
        std::chrono::steady_clock::time_point round_wait_since{};
        while ((num_submits || num_commands) && !stop.stop_requested()) {
            RunCommands();
            current_queue = int((current_queue + 1) % num_mapped_queues);
            Queue& queue = queues[current_queue];
            Work* work;
            {
                std::scoped_lock lock{queue.mutex};
                if (queue.works.empty()) {
                    continue;
                }
                work = queue.works.front().get();
            }
            if (current_queue == GfxQueueId && record_admission) {
                // BB_V2_READY_SCAN_OFF_CAPTURED: the fold publishes this submission's admission
                // verdicts and PreRegisters the values they name, so the wait comes before the
                // Ready publication (which drains them) and before the submission's first packet.
                // The scanned path does its PreRegister on the submitter, i.e. before this block.
                //
                // BB_V2_READY_STITCH_OVERLAP: the decode does not wait for the whole fold. The
                // submission is retired as before, and stage A's BeginDraw waits for each draw's
                // own decision (bounded) instead; the Ready publication below therefore drains
                // only the fold's work of earlier submissions, and this submission's remaining
                // pre-registrations are published by the next pass or submission boundary.
                // BB_V2_READY_ADMIT_WORKERS: the fold's jobs can outlive the fold itself, so
                // the submission is pending while either the fold or the pool still owes it a
                // verdict.
                if (BbGnmReady::StitchOverlapWanted()) {
                    BbGnmReady::BeginOverlapSubmission(
                        work->stamp, (!work->shadow_skipped &&
                                      BbGnmShadow::BeginSubmissionOverlap(work->stamp)) ||
                                         BbGnmReady::AdmitPending(work->stamp));
                } else if (!work->shadow_skipped) {
                    BbGnmShadow::WaitSubmission(work->stamp);
                }
            }
            if (!work->started) {
                // Tasks the port queues before this submission (dead images, new guest work,
                // Ready publication) come before its first packet in the recorded stream.
                BbGnmShadow::SetPortTaskContext(work->stamp, 0);
                if (rasterizer) {
                    BinePs4::Render()->rasterizer_process_dead_images_in_order(rasterizer); // freed before this was submitted
                    BinePs4::Render()->rasterizer_new_guest_work_in_order(rasterizer);
                    BinePs4::Render()->rasterizer_publish_ready_submission_in_order(rasterizer);
                }
                if (work->stamp > BinePs4::Stats::LoadU64(BINE_STAT_STARTED_SUBMIT_STAMP)) {
                    BinePs4::Stats::StoreU64(BINE_STAT_STARTED_SUBMIT_STAMP, work->stamp);
                }
            }
            if (work != last_decoded) {
                last_decoded = work;
                BinePs4::Timeline::Note(BinePs4::Timeline::DecodeBegin, u64(current_queue), decoded_total);
            }
            if (current_queue == GfxQueueId && !record_admission && !work->shadow_skipped) {
                // The capture's records are published by the fold; the decode reads them at the
                // draws. Waiting here keeps the queue worker off the game thread.
                BbGnmShadow::WaitSubmission(work->stamp);
            }
            Status status;
            std::chrono::steady_clock::time_point wait_since{};
            u32 spin_iters = 0;
            bool slept = false;
            do {
                {
                    BINE_PS4_SECTION(ADecode);
                    status = current_queue == GfxQueueId ? RunGraphics(*work) : RunCompute(*work);
                }
                if (status != Status::Wait) {
                    break;
                }
                if (smart_wait) {
                    if (!slept) {
                        if (spin_iters == 0) {
                            wait_since = std::chrono::steady_clock::now();
                        }
                        ++spin_iters;
                        if ((spin_iters & 31u) != 0 ||
                            std::chrono::steady_clock::now() - wait_since < SmartSpinWindow) {
                            _mm_pause();
                            continue;
                        }
                        slept = true;
                    }
                    smart_sleep(1);
                } else {
                    _mm_pause(); // the other queues' turn
                }
            } while ((smart_wait || bb_cpu_deck_opt()) &&
                     num_submits.load(std::memory_order_acquire) == 1 &&
                     num_commands.load(std::memory_order_acquire) == 0 && !stop.stop_requested());
            if (status == Status::Wait) {
                if (smart_wait) {
                    const u32 cur_submits = num_submits.load(std::memory_order_acquire);
                    if (++waits_in_round >= cur_submits) {
                        if (!round_slept) {
                            if (round_spin == 0) {
                                round_wait_since = std::chrono::steady_clock::now();
                            }
                            ++round_spin;
                            if ((round_spin & 31u) != 0 ||
                                std::chrono::steady_clock::now() - round_wait_since <
                                    SmartSpinWindow) {
                                _mm_pause();
                                continue;
                            }
                            round_slept = true;
                        }
                        smart_sleep(cur_submits);
                        waits_in_round = 0;
                        if (num_submits.load(std::memory_order_acquire) != cur_submits) {
                            round_spin = 0;
                            round_slept = false;
                        }
                    }
                }
                continue;
            }
            waits_in_round = 0;
            round_spin = 0;
            round_slept = false;
            BinePs4::Timeline::Note(BinePs4::Timeline::DecodeEnd, u64(current_queue), decoded_total + 1);
            // pop_front frees the Work below: read the stamp for the context that follows this
            // submission before that (reading it after was a use-after-free host fault).
            const u64 done_stamp = work->stamp;
            const u64 after_stamp = done_stamp + 1;
            const bool track_zero_cp =
                ZeroCp::AssemblerEnabled() || ce_pub_wanted.load(std::memory_order_relaxed);
            if (current_queue == GfxQueueId && track_zero_cp) {
                std::scoped_lock rmw_lk{rmw_pub_mutex};
                published_rmw_shadow.gfx_stamp = done_stamp;
                published_rmw_shadow.vgt_dma_base_hi = regs.reg_array[Reg::VgtDmaBaseHi];
                published_rmw_shadow.cp_strmout_cntl = regs.reg_array[Reg::CpStrmoutCntl];
                published_rmw_shadow.predication_active = predication.active;
                if (ce_pub_wanted.load(std::memory_order_acquire)) {
                    if (!published_rmw_shadow.ce_ram) {
                        published_rmw_shadow.ce_ram =
                            std::make_unique<std::array<u8, 48 * 1024>>();
                    }
                    *published_rmw_shadow.ce_ram = constant_ram;
                    published_rmw_shadow.ce_dst_base = cblock.ce_dst_base;
                    published_rmw_shadow.ce_stamp = done_stamp;
                }
            }
            if (submit_in_flight_tracker && track_zero_cp) {
                (void)submit_in_flight_tracker->MarkDecoded(done_stamp);
            }
            std::unique_ptr<ZeroCp::AssembledSubmissionPlan> recycled_plan;
            bool frame_end;
            {
                std::scoped_lock lock{queue.mutex};
                recycled_plan = std::move(work->zero_cp_plan);
                queue.works.pop_front();
                last_decoded = nullptr;
                --num_submits;
                std::scoped_lock submit_lock{submit_mutex};
                ++decoded_total;
                max_decoded_stamp = std::max(max_decoded_stamp, done_stamp);
                frame_end = !frame_ends.empty() && frame_ends.front().first <= decoded_total;
                submit_cv.notify_all();
            }
            if (recycled_plan) {
                if (ZeroCp::PlanPoolEnabled()) {
                    ZeroCp::ReleaseSubmissionPlan(std::move(recycled_plan));
                } else {
                    std::scoped_lock pool_lk{zero_cp_plan_pool_mutex};
                    if (zero_cp_plan_pool.size() < 32u) {
                        zero_cp_plan_pool.push_back(std::move(recycled_plan));
                    }
                }
            }
            // Tasks queued between submissions (the batch's cache work, frame-end signals) come
            // after this work's draws and before the next submission's.
            BbGnmShadow::SetPortTaskContext(after_stamp, 0);
            if (frame_end) {
                SignalDecodedFrames(); // BB_SUBMIT_LOCK=frame: a frame's last submission decoded
            }
        }
        AfterBatch();
    }
}

void CommandProcessor::AfterBatch() {
    static const bool submit_gaps_cut = bb_env_on("BB_SUBMIT_GAPS_CUT") != 0;
    const bool was_submit_done = submit_done.load(std::memory_order_acquire);
    if (was_submit_done) {
        if (submit_gaps_cut && rasterizer &&
            BinePs4::Render()->rasterizer_pipe_signals(rasterizer) == 0) {
            // Queue NoteFramesRetired onto the same SubmitDone flush instead of issuing a
            // second empty Vulkan submission immediately afterwards.
            SignalDecodedFrames(/*skip_flush=*/true);
        }
        if (rasterizer && BinePs4::Render()->rasterizer_pipe_signals(rasterizer) != 0) {
            // BB_PIPE_SIGNALS: the frame's cache work runs on the recording thread after the
            // frame (this thread decodes the next one meanwhile).
            const u64 started = BinePs4::Stats::LoadU64(BINE_STAT_STARTED_SUBMIT_STAMP);
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer,
                +[](void* r, const uint8_t* data) {
                    u64 started_stamp;
                    std::memcpy(&started_stamp, data, sizeof(started_stamp));
                    (void)started_stamp;
                    BinePs4::Render()->rasterizer_on_submit(r);
                    BinePs4::Render()->rasterizer_flush(r);
                    // BB_EXP_FINISH_FRAMES=1 (experiment): the GPU finishes each frame before the next.
                    static const bool finish = bb_env("BB_EXP_FINISH_FRAMES") != nullptr;
                    if (finish) {
                        BinePs4::Render()->rasterizer_finish(r);
                    }
                },
                &started, sizeof(started), 0, 0);
        } else if (rasterizer) {
            BinePs4::Render()->rasterizer_on_submit(rasterizer);
            BinePs4::Render()->rasterizer_flush(rasterizer);
        }
        submit_done = false;
    }
    SignalDecodedFrames();

    // The guest takes GPU idle (sceGnmSubmitDone) as its work being done and frees the objects
    // that hold its fence labels: they must be written before, by the draw recording thread and
    // the fences it deferred. (BB_PIPE_SIGNALS: that thread does both in order, below.)
    const bool pipe_signals =
        rasterizer && BinePs4::Render()->rasterizer_pipe_signals(rasterizer) != 0;
    if (rasterizer && !pipe_signals) {
        BinePs4::Render()->rasterizer_drain_draw_pipe(rasterizer, kReasonSubmissionEnd);
    }
    // GPU idle only if nothing was submitted meanwhile: the drain and the deferred fences take
    // milliseconds, and a submission plus sceGnmSubmitDone in that time would release the lock for
    // work not even decoded (late fences in the guest's heap, command buffers reused as garbage).
    if (rasterizer) {
        u64 generation;
        bool decoded;
        {
            std::scoped_lock lock{submit_mutex};
            generation = submissions_total;
            decoded = num_submits == 0;
        }
        const u64 batch_decode_seq =
            (submit_in_flight_tracker && ZeroCp::AssemblerEnabled())
                ? submit_in_flight_tracker->CurrentDecodeSeq()
                : 0;
        // BB_SUBMIT_LOCK=decode: everything is decoded; the next submission need not wait for
        // the GPU (the idle interrupt still does).
        if (BbGnm::SubmitLockOnDecode() && decoded) {
            BbGnm::ReleaseSubmissionLock();
        }
        SetMoreQueuedSubmitsHint(num_submits.load(std::memory_order_relaxed));
        if (SubmitCoalesceEnabled() && !was_submit_done && BbGnm::SubmitLockOnDecode()) {
            // Intermediate micro-batch boundary: avoid queuing a spurious SignalGpuIdle CPU
            // callback on bb:GpuSignals and let SubmitCoalescer decide whether to flush now or
            // arm the anti-spin-wait deadline in WaitForWork.
            BinePs4::Render()->rasterizer_submit_for_signals(rasterizer);
            return;
        }
        if (pipe_signals) {
            struct IdleSignal {
                CommandProcessor* self;
                u64 generation;
                u64 batch_decode_seq;
            } const signal{this, generation, batch_decode_seq};
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer,
                +[](void* r, const uint8_t* data) {
                    IdleSignal idle;
                    std::memcpy(&idle, data, sizeof(idle));
                    SignalAfterGpuBridge(
                        static_cast<Vulkan::Rasterizer*>(r),
                        [idle] { idle.self->SignalGpuIdle(idle.generation, idle.batch_decode_seq); });
                    BinePs4::Render()->rasterizer_submit_for_signals(r);
                },
                &signal, sizeof(signal), BinePs4::Toggle::PipelinedTasks, 0);
            return;
        }
        SignalAfterGpuBridge(rasterizer, [this, generation, batch_decode_seq] {
            SignalGpuIdle(generation, batch_decode_seq);
        });
        if ((BinePs4::GameVk()->idle_flush_enabled() != 0 && BinePs4::GameVk()->enabled() != 0) ||
            EopLatencyFlushEnabled()) {
            BinePs4::Render()->rasterizer_submit_for_signals(rasterizer);
        }
        return;
    }
    bool idle;
    {
        std::scoped_lock lock{submit_mutex};
        idle = num_submits == 0;
        if (idle) {
            work_retired = true;
        }
    }
    if (submit_in_flight_tracker && ZeroCp::AssemblerEnabled()) {
        const u64 batch_decode_seq = submit_in_flight_tracker->CurrentDecodeSeq();
        if (batch_decode_seq != 0) {
            submit_in_flight_tracker->RetireDecodedUpTo(batch_decode_seq);
        }
    }
    if (idle) {
        BbIrq::Raise(BbIrq::Line::GpuIdle);
    }
}

void CommandProcessor::SignalDecodedFrames(bool skip_flush) {
    u64 frame = 0;
    {
        std::scoped_lock lock{submit_mutex};
        while (!frame_ends.empty() && frame_ends.front().first <= decoded_total) {
            frame = frame_ends.front().second;
            frame_ends.pop_front();
        }
    }
    if (frame == 0) {
        return;
    }
    const u64 frame_decode_seq =
        submit_in_flight_tracker ? submit_in_flight_tracker->CurrentDecodeSeq() : 0;
    if (!rasterizer) {
        if (frame_decode_seq != 0 && submit_in_flight_tracker) {
            submit_in_flight_tracker->RetireDecodedUpTo(frame_decode_seq);
        }
        BbGnm::NoteFramesRetired(frame);
        return;
    }
    if (BinePs4::Render()->rasterizer_pipe_signals(rasterizer) != 0) {
        struct FrameEndSignal {
            CommandProcessor* self;
            u64 frame;
            u64 decode_seq;
        } const fsig{this, frame, frame_decode_seq};
        BinePs4::Render()->rasterizer_run_in_order(
            rasterizer,
            +[](void* r, const uint8_t* data) {
                FrameEndSignal sig;
                std::memcpy(&sig, data, sizeof(sig));
                BinePs4::Timeline::Note(BinePs4::Timeline::PipeTask, 7,
                                        BinePs4::Render()->rasterizer_current_tick(r));
                BinePs4::Render()->rasterizer_note_frame_end_task(r, sig.frame);
                SignalAfterGpuBridge(static_cast<Vulkan::Rasterizer*>(r), [sig] {
                    if (sig.decode_seq != 0 && sig.self->submit_in_flight_tracker) {
                        sig.self->submit_in_flight_tracker->RetireDecodedUpTo(sig.decode_seq);
                    }
                    BbGnm::NoteFramesRetired(sig.frame);
                });
                BinePs4::Render()->rasterizer_flush(r);
            },
            &fsig, sizeof(fsig), BinePs4::Toggle::PipelinedTasks, 0);
        return;
    }
    BinePs4::Render()->rasterizer_drain_draw_pipe(rasterizer, kReasonSubmissionEnd);
    BinePs4::Render()->rasterizer_note_frame_end_task(rasterizer, frame);
    SignalAfterGpuBridge(rasterizer, [this, frame, frame_decode_seq] {
        if (frame_decode_seq != 0 && submit_in_flight_tracker) {
            submit_in_flight_tracker->RetireDecodedUpTo(frame_decode_seq);
        }
        BbGnm::NoteFramesRetired(frame);
    });
    if (!skip_flush) {
        BinePs4::Render()->rasterizer_flush(rasterizer);
    }
}

void CommandProcessor::SignalGpuIdle(u64 generation, u64 retired_decode_seq) {
    if (retired_decode_seq != 0 && submit_in_flight_tracker) {
        submit_in_flight_tracker->RetireDecodedUpTo(retired_decode_seq);
    }
    bool idle;
    {
        std::scoped_lock lock{submit_mutex};
        idle = num_submits == 0 && submissions_total == generation;
        if (idle) {
            work_retired = true;
        }
    }
    if (idle) {
        BbIrq::Raise(BbIrq::Line::GpuIdle);
    }
}

// ---- Submissions -----------------------------------------------------------------------------

void CommandProcessor::SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb, bool force_copy) {
    BbCpSubmitProfile::Scope prof_total{BbCpSubmitProfile::Total};
    Queue& queue = queues[GfxQueueId];
    auto work = std::make_unique<Work>();
    work->queue = GfxQueueId;
    std::unique_lock<std::mutex> order_lock{submission_order, std::defer_lock};
    const bool contracts = BbGnmAdmitContracts::Enabled();
    const bool gvd_enabled = BinePs4::GameVk()->enabled() != 0;
    const int gvd_verify_mode = BinePs4::GameVk()->verify_mode();

    static const bool skip_copy_cfg = !bb_env_off("BB_ZERO_CP_SKIP_COPY");
    static const bool writes_trace = bb_env_on("BB_GNM_WRITES_TRACE") != 0;
    static const bool check_copy_env = bb_env_on("BB_FREE_CHECK") != 0;
    const bool want_eager_copy =
        force_copy || !skip_copy_cfg || !ZeroCp::AssemblerSwitchOn() || Pm4SelfTest::Enabled() ||
        gvd_verify_mode != 0 || ZeroCp::RecordsVerify() || writes_trace || check_copy_env ||
        Diagnostics::DcbStatsEnabled();

    const std::span<const u32> guest_dcb_span = dcb;
    const std::span<const u32> guest_ccb_span = ccb;
    const auto materialize_submitted_copy = [&](std::uint64_t repair_stamp) {
        if (work->copy || !(force_copy || BinePs4::IsCopyGpuBuffers())) {
            return;
        }
        const BbCpSubmitProfile::Scope prof_copy{BbCpSubmitProfile::Copy};
        auto copy = std::make_shared<SubmittedCopy>();
        copy->data.resize(guest_dcb_span.size() + guest_ccb_span.size());
        std::memcpy(copy->data.data(), guest_dcb_span.data(), guest_dcb_span.size_bytes());
        std::memcpy(copy->data.data() + guest_dcb_span.size(), guest_ccb_span.data(),
                    guest_ccb_span.size_bytes());
        copy->guest_dcb = force_copy ? copy->data.data() : guest_dcb_span.data();
        copy->dcb_dwords = guest_dcb_span.size();
        copy->guest_ccb =
            force_copy ? copy->data.data() + guest_dcb_span.size() : guest_ccb_span.data();
        copy->ccb_dwords = guest_ccb_span.size();
        copy->submitted = std::chrono::steady_clock::now();
        Diagnostics::InspectSubmittedCopy(*copy);
        Diagnostics::RepairSubmittedCopy(*copy, repair_stamp);
        Diagnostics::RememberSubmittedCopy(copy);
        dcb = {copy->data.data(), copy->dcb_dwords};
        ccb = {copy->data.data() + copy->dcb_dwords, copy->ccb_dwords};
        work->copy = std::move(copy);
        work->dcb = dcb;
        work->ccb = ccb;
    };

    if (want_eager_copy) {
        materialize_submitted_copy(g_guest_submit_seq.load(std::memory_order_relaxed) + 1);
    }
    work->dcb = dcb;
    work->ccb = ccb;
    void* prepared = nullptr;
    {
        // Numbering, merged CCB predecode, `GameVkDirect::on_submit_gfx`, and `ZeroCpAssembler`
        // share `submission_order` OUTSIDE `queue.mutex`, so none of them stalls `bb:GpuComm`.
        order_lock.lock();
        const bool zero_cp_asm = ZeroCp::AssemblerEnabled();
        work->stamp = (zero_cp_asm && submit_in_flight_tracker)
                          ? submit_in_flight_tracker->AllocateAndReserveStamp(g_guest_submit_seq,
                                                                              false)
                          : (g_guest_submit_seq.fetch_add(1, std::memory_order_acq_rel) + 1);
        BinePs4::Stats::StoreU64(BINE_STAT_GUEST_SUBMIT_STAMP, work->stamp);

        static thread_local ZeroCp::PredecodedCcb tls_predecoded_ccb;
        ZeroCp::PredecodedCcb& predecoded_ccb = tls_predecoded_ccb;
        predecoded_ccb.valid = false;
        predecoded_ccb.dumps.clear();
        predecoded_ccb.ops.clear();
        predecoded_ccb.write_bytes.clear();
        bool has_predecoded_ccb = false;
        bool merged_ccb_commit = false;
        if (zero_cp_asm) {
            if (!submit_ce_shadow) {
                submit_ce_shadow = std::make_unique<ZeroCp::ZeroCpCeState>();
            }
            if (!submit_rmw_shadow_known) {
                std::scoped_lock rmw_lk{rmw_pub_mutex};
                if (published_rmw_shadow.gfx_stamp >= submit_rmw_unknown_until_stamp &&
                    (!ce_pub_wanted.load(std::memory_order_relaxed) ||
                     published_rmw_shadow.ce_stamp >= submit_rmw_unknown_until_stamp)) {
                    submit_vgt_dma_base_hi = published_rmw_shadow.vgt_dma_base_hi;
                    submit_cp_strmout_cntl = published_rmw_shadow.cp_strmout_cntl;
                    submit_predication_active = published_rmw_shadow.predication_active;
                    if (ce_pub_wanted.load(std::memory_order_relaxed) &&
                        published_rmw_shadow.ce_ram) {
                        submit_ce_shadow->ce_dst_base = published_rmw_shadow.ce_dst_base;
                        submit_ce_shadow->constant_ram = *published_rmw_shadow.ce_ram;
                        ce_pub_wanted.store(false, std::memory_order_release);
                    }
                    submit_rmw_shadow_known = true;
                }
            }
            if (!ccb.empty()) {
                const bool ce_resync_pending = ce_pub_wanted.load(std::memory_order_relaxed);
                const bool init_base_known =
                    (!contracts || BbGnmAdmitContracts::IsCcbBaseKnown()) && !ce_resync_pending;
                (void)ZeroCp::PredecodeCcb(ccb, submit_ce_shadow->ce_dst_base, init_base_known,
                                           40u, 0x100000ull, predecoded_ccb,
                                           MakeZeroCpMemCallbacks(),
                                           submit_in_flight_tracker.get());
                has_predecoded_ccb = predecoded_ccb.valid && !ce_resync_pending;
                if (contracts) {
                    if (predecoded_ccb.valid && predecoded_ccb.base_known_for_contracts) {
                        static thread_local std::vector<BbGnmAdmitContracts::CeDumpRange> ranges;
                        ranges.clear();
                        ranges.reserve(predecoded_ccb.dumps.size());
                        for (const auto& d : predecoded_ccb.dumps) {
                            ranges.push_back({d.dst_addr, d.bytes});
                        }
                        work->ccb_prescanned = BbGnmAdmitContracts::CommitPredecodedCcb(
                            predecoded_ccb.final_ce_dst_base, ranges);
                        merged_ccb_commit = work->ccb_prescanned;
                    } else {
                        BbGnmAdmitContracts::NoteIncompletePairedCcb();
                        work->ccb_prescanned = false;
                    }
                }
            }
        } else if (contracts && !ccb.empty()) {
            work->ccb_prescanned = BbGnmAdmitContracts::ObservePairedCcb(ccb);
        }

        const bool on_demand_admit = BinePs4::GameVk()->on_demand_admit_enabled() != 0;
        static const bool fold_installed = [on_demand_admit] {
            if (!on_demand_admit) {
                BbGnmShadow::InstallFoldRecordHooks();
            }
            return true;
        }();
        (void)fold_installed;
        const u64 guest_dcb_addr =
            reinterpret_cast<u64>(work->copy ? work->copy->guest_dcb : guest_dcb_span.data());
        bool gvd_all_covered = false;
        if (gvd_enabled) {
            const BbCpSubmitProfile::Scope prof_direct{BbCpSubmitProfile::Direct};
            gvd_all_covered =
                BinePs4::GameVk()->on_submit_gfx(guest_dcb_addr, dcb.data(),
                                                 static_cast<u32>(dcb.size()), work->stamp,
                                                 &work->direct_spans) != 0;
        }
        const bool gvd_shadow_skip = gvd_enabled &&
                                     BinePs4::GameVk()->shadow_skip_enabled() != 0 &&
                                     gvd_verify_mode == 0;
        bool zero_cp_will_exec = false;
        static thread_local std::unique_ptr<ZeroCp::AssembledSubmissionPlan> tls_reusable_plan;
        std::unique_ptr<ZeroCp::AssembledSubmissionPlan> pending_plan;
        bool pending_plan_walk_valid = false;
        bool pending_result_noted = false;
        const ZeroCp::GuestMemoryCallbacks zcp_mem_cb = MakeZeroCpMemCallbacks();

        if (ZeroCp::RecordsCaptureWanted() || zero_cp_asm) {
            struct SubmitHookScratch {
                std::vector<ZeroCp::DcbNonDrawRecord> hook_records;
                std::vector<ZeroCp::CcbHookRecord> ccb_records;
                std::vector<ZeroCp::ZeroCpElidedSegment> elided_segments;
            };
            static thread_local std::unique_ptr<SubmitHookScratch> tls_hook_scratch;
            if (!tls_hook_scratch) {
                tls_hook_scratch = std::make_unique<SubmitHookScratch>();
            }
            auto& hook_records = tls_hook_scratch->hook_records;
            auto& ccb_records = tls_hook_scratch->ccb_records;
            hook_records.clear();
            ccb_records.clear();
            const bool clean_records =
                ZeroCp::RecordsCaptureWanted()
                    ? ZeroCp::OnSubmitGfxRecords(guest_dcb_addr, dcb, hook_records)
                    : true;
            const u64 guest_ccb_addr =
                reinterpret_cast<u64>(work->copy ? work->copy->guest_ccb : guest_ccb_span.data());
            const bool clean_ccb_records =
                ZeroCp::RecordsCaptureWanted()
                    ? ZeroCp::OnSubmitGfxCcbRecords(guest_ccb_addr, ccb, ccb_records)
                    : true;
            if (zero_cp_asm) {
                static thread_local std::vector<ZeroCp::ZeroCpSpanSlice> span_slices;
                static thread_local std::vector<ZeroCp::SpanZeroCpSummary> span_summaries;
                span_slices.clear();
                span_summaries.clear();
                (void)ZeroCp::TakePublishedSubmitSpanSlices(
                    guest_dcb_addr, static_cast<u32>(dcb.size()), span_slices, &span_summaries);
                auto& elided_segments = tls_hook_scratch->elided_segments;
                elided_segments.clear();
                (void)ZeroCp::TakePublishedSubmitElidedSegments(
                    guest_dcb_addr, static_cast<u32>(dcb.size()), elided_segments);
                // Shadow resync already ran before `PredecodeCcb` so both CE and RMW shadows
                // recover together once CP retires `submit_rmw_unknown_until_stamp`.
                const bool use_plan_pool = ZeroCp::PlanPoolEnabled();
                if (tls_reusable_plan) {
                    pending_plan = std::move(tls_reusable_plan);
                    if (use_plan_pool) {
                        pending_plan->ResetKeepCapacity();
                    } else {
                        pending_plan->ClearForReuse();
                    }
                } else if (use_plan_pool) {
                    pending_plan = ZeroCp::AcquireSubmissionPlan();
                } else {
                    {
                        std::scoped_lock pool_lk{zero_cp_plan_pool_mutex};
                        if (!zero_cp_plan_pool.empty()) {
                            pending_plan = std::move(zero_cp_plan_pool.back());
                            zero_cp_plan_pool.pop_back();
                        }
                    }
                    if (!pending_plan) {
                        pending_plan = std::make_unique<ZeroCp::AssembledSubmissionPlan>();
                    }
                    pending_plan->ClearForReuse();
                }
                if (!clean_records || !clean_ccb_records) {
                    pending_plan->uncovered = ZeroCp::UncoveredReason::RolloverHazard;
                    ZeroCp::NoteAssemblerSubmissionResult(*pending_plan, false);
                    pending_result_noted = true;
                } else if (work->copy && work->copy->repaired) {
                    pending_plan->uncovered = ZeroCp::UncoveredReason::RepairedBuffer;
                    ZeroCp::NoteAssemblerSubmissionResult(*pending_plan, false);
                    pending_result_noted = true;
                } else if (!submit_rmw_shadow_known) {
                    pending_plan->uncovered = ZeroCp::UncoveredReason::CondExec;
                    ZeroCp::NoteAssemblerSubmissionResult(*pending_plan, false);
                    pending_result_noted = true;
                } else {
                    static const std::size_t max_zero_cp_q = [] {
                        const char* env = bb_env("BB_ZERO_CP_MAX_QUEUE");
                        return env && *env ? static_cast<std::size_t>(std::max(1, std::atoi(env)))
                                           : 64u;
                    }();
                    if (ZeroCp::AssemblerSwitchOn() &&
                        num_submits.load(std::memory_order_relaxed) >= max_zero_cp_q) {
                        pending_plan->uncovered = ZeroCp::UncoveredReason::QueueFull;
                        ZeroCp::NoteAssemblerSubmissionResult(*pending_plan, false);
                        pending_result_noted = true;
                    } else {
                    static const bool strict_compute_sync =
                        !bb_env_off("BB_ZERO_CP_STRICT_COMPUTE_SYNC");
                    const bool want_ready_prov = !on_demand_admit && BbGnmReady::Wanted();
                    ZeroCp::AssembleOptions asm_opts{};
                    asm_opts.require_hook_records = false;
                    asm_opts.reject_unmet_waits = true;
                    asm_opts.guest_markers_enabled = guest_markers_enabled;
                    asm_opts.allow_indirect_buffers = true;
                    asm_opts.allow_cond_exec = true;
                    asm_opts.allow_predication = true;
                    asm_opts.allow_indirect_draws = true;
                    asm_opts.allow_inline_draws = true;
                    asm_opts.allow_span_occlusion = true;
                    asm_opts.snapshot_top_spans = false;
                    asm_opts.strict_compute_cond_sync = strict_compute_sync;
                    asm_opts.cond_exec_legacy = CondExecLegacy();
                    asm_opts.initial_predication_active = submit_predication_active;
                    asm_opts.max_guest_va_bits = 40;
                    asm_opts.num_counter_pairs = num_counter_pairs;
                    asm_opts.min_mapped_guest_va = 0x100000ull;
                    asm_opts.initial_vgt_dma_base_hi = submit_vgt_dma_base_hi;
                    asm_opts.initial_cp_strmout_cntl = submit_cp_strmout_cntl;
                    asm_opts.initial_regs = nullptr;
                    asm_opts.initial_regs_count = 0;
                    asm_opts.span_summaries = span_summaries;
                    asm_opts.elided_segments = elided_segments;
                    asm_opts.predecoded_ccb = has_predecoded_ccb ? &predecoded_ccb : nullptr;
                    asm_opts.in_flight_tracker = submit_in_flight_tracker.get();
                    asm_opts.peek_lib_set_reg =
                        want_ready_prov ? &PeekReadyLibSetRegBridge : nullptr;
                    asm_opts.mem_cb = zcp_mem_cb;
                    asm_opts.measure_timing =
                        (BinePs4::GameVk() != nullptr &&
                         BinePs4::GameVk()->report_enabled() != 0) ||
                        ZeroCp::AssemblerDryRun();
                    {
                        const BbGnmReady::ScopedTicketScan ticket_scan{want_ready_prov};
                        ZeroCp::AssembleSubmissionPlan(guest_dcb_addr, dcb, ccb, span_slices,
                                                       hook_records, *submit_ce_shadow, asm_opts,
                                                       *pending_plan);
                    }
                    pending_plan_walk_valid = pending_plan->Covered();
                    if (pending_plan->Covered() && ZeroCp::AssemblerSwitchOn() &&
                        num_submits.load(std::memory_order_relaxed) >= max_zero_cp_q) {
                        pending_plan->uncovered = ZeroCp::UncoveredReason::QueueFull;
                    }
                    if (pending_plan->Covered()) {
                        zero_cp_will_exec = ZeroCp::AssemblerSwitchOn() &&
                                            !Pm4SelfTest::Enabled() && gvd_verify_mode == 0;
                    }
                    }
                }
            }
        }

        const bool provisional_gvd_all_covered =
            gvd_all_covered ||
            (zero_cp_will_exec && pending_plan != nullptr &&
             pending_plan->indirect_draws == 0u &&
             pending_plan->inline_predicated_draws == 0u &&
             pending_plan->inline_uncovered_draws == 0u);
        const bool provisional_direct_covered =
            zero_cp_will_exec && pending_plan != nullptr &&
            pending_plan->inline_predicated_draws == 0u &&
            pending_plan->inline_uncovered_draws == 0u &&
            pending_plan->mirror_summary.valid;
        const bool provisional_skip_shadow =
            on_demand_admit || (gvd_shadow_skip && provisional_gvd_all_covered);
        const bool provisional_ready_needs_copy =
            !on_demand_admit &&
            (!provisional_direct_covered ||
             BbGnmReadyQueue::Wanted() == BbGnmReadyQueue::Mode::Verify ||
             (!provisional_skip_shadow && BbGnmShadow::NeedsAdmission()));

        // Materialize `SubmittedCopy` BEFORE committing `pending_plan` to submit shadows or
        // `submit_in_flight_tracker` so a lazy `RepairSubmittedCopy` never leaks pre-repair writes
        // or leaves a dangling `zero_cp_direct_covered == true` with `work->zero_cp_plan == nullptr`.
        const std::uint64_t plan_aux_bytes =
            (pending_plan != nullptr && pending_plan->Covered())
                ? (static_cast<std::uint64_t>(pending_plan->aux_words.size()) * sizeof(u32))
                : 0ull;
        if (!work->copy) {
            if (zero_cp_will_exec && provisional_direct_covered && provisional_skip_shadow &&
                !provisional_ready_needs_copy) {
                if (BinePs4::IsCopyGpuBuffers() || merged_ccb_commit || plan_aux_bytes != 0ull) {
                    const std::uint64_t gross_copy_bytes =
                        BinePs4::IsCopyGpuBuffers()
                            ? (guest_dcb_span.size_bytes() + guest_ccb_span.size_bytes())
                            : 0ull;
                    const std::uint64_t net_saved =
                        gross_copy_bytes > plan_aux_bytes ? (gross_copy_bytes - plan_aux_bytes)
                                                          : 0ull;
                    ZeroCp::NoteZeroCpCopyAndCcbSavings(
                        BinePs4::IsCopyGpuBuffers(), net_saved, merged_ccb_commit, plan_aux_bytes);
                }
            } else {
                materialize_submitted_copy(work->stamp);
                if (work->copy && work->copy->repaired) {
                    // Drop any pre-repair `GameVkDirect` span list recorded before the lazy repair
                    // so `RunGraphicsImpl` falls back to inline packet decoding with `skip_repaired`!
                    if (work->direct_spans != nullptr) {
                        BinePs4::GameVk()->release_span_list(work->direct_spans);
                        work->direct_spans = nullptr;
                    }
                    gvd_all_covered = false;
                    if (pending_plan != nullptr) {
                        pending_plan->uncovered = ZeroCp::UncoveredReason::RepairedBuffer;
                        pending_plan_walk_valid = false;
                        zero_cp_will_exec = false;
                    }
                }
                const std::uint64_t kept_aux_bytes =
                    (pending_plan != nullptr && pending_plan->Covered()) ? plan_aux_bytes : 0ull;
                if (merged_ccb_commit || kept_aux_bytes != 0ull) {
                    ZeroCp::NoteZeroCpCopyAndCcbSavings(
                        false, 0ull, merged_ccb_commit, kept_aux_bytes);
                }
            }
        } else if (merged_ccb_commit) {
            ZeroCp::NoteZeroCpCopyAndCcbSavings(false, 0ull, true, 0ull);
        }

        if (zero_cp_asm && pending_plan != nullptr) {
            if (!pending_result_noted) {
                const bool will_exec = pending_plan->Covered() && ZeroCp::AssemblerSwitchOn();
                ZeroCp::NoteAssemblerSubmissionResult(*pending_plan, will_exec);
            }
            if (pending_plan_walk_valid) {
                submit_vgt_dma_base_hi = pending_plan->final_vgt_dma_base_hi;
                submit_cp_strmout_cntl = pending_plan->final_cp_strmout_cntl;
                submit_predication_active = pending_plan->final_predication_active;
                submit_ce_shadow->ce_dst_base = pending_plan->final_ce_dst_base;
                if (pending_plan->final_ce_ram) {
                    submit_ce_shadow->constant_ram = *pending_plan->final_ce_ram;
                }
                if (submit_in_flight_tracker) {
                    submit_in_flight_tracker->CommitPlanWrites(work->stamp, *pending_plan);
                }
            } else {
                bool rmw_exact = false;
                if (submit_in_flight_tracker) {
                    rmw_exact = submit_in_flight_tracker->RecordFallbackGfxSubmission(
                        work->stamp, dcb, ccb, *submit_ce_shadow, submit_vgt_dma_base_hi,
                        submit_cp_strmout_cntl, submit_predication_active, num_counter_pairs, 40u,
                        0x100000ull, CondExecLegacy(), zcp_mem_cb);
                } else {
                    rmw_exact = ZeroCp::AdvanceRmwShadowFromDcb(
                        submit_vgt_dma_base_hi, submit_cp_strmout_cntl, submit_predication_active,
                        dcb, 40u, 0x100000ull, CondExecLegacy(), zcp_mem_cb);
                    bool ccb_exact = true;
                    if (has_predecoded_ccb && predecoded_ccb.valid &&
                        !(work->copy && work->copy->repaired)) {
                        ZeroCp::ApplyPredecodedCcbToShadow(*submit_ce_shadow, predecoded_ccb);
                    } else {
                        ccb_exact = ZeroCp::AdvanceCeShadowFromCcb(
                            *submit_ce_shadow, ccb, 40u, 0x100000ull, zcp_mem_cb,
                            submit_in_flight_tracker.get());
                    }
                    rmw_exact = rmw_exact && ccb_exact;
                }
                if (!rmw_exact || !submit_rmw_shadow_known ||
                    (work->copy && work->copy->repaired)) {
                    submit_rmw_shadow_known = false;
                    submit_rmw_unknown_until_stamp = work->stamp;
                    ce_pub_wanted.store(true, std::memory_order_release);
                }
            }
            if (pending_plan->Covered()) {
                if (zero_cp_will_exec && pending_plan->indirect_draws == 0u &&
                    pending_plan->inline_predicated_draws == 0u &&
                    pending_plan->inline_uncovered_draws == 0u) {
                    gvd_all_covered = true;
                }
                work->zero_cp_plan = std::move(pending_plan);
            } else {
                tls_reusable_plan = std::move(pending_plan);
            }
        }

        const bool zero_cp_direct_covered =
            zero_cp_will_exec && work->zero_cp_plan != nullptr &&
            work->zero_cp_plan->inline_predicated_draws == 0u &&
            work->zero_cp_plan->inline_uncovered_draws == 0u &&
            work->zero_cp_plan->mirror_summary.valid;
        const bool skip_shadow = on_demand_admit || (gvd_shadow_skip && gvd_all_covered);

        bool skipped_draw_prep = false;
        bool fast_forwarded_async = false;
        bool fast_forwarded_ready = false;

        if (zero_cp_direct_covered) {
            skipped_draw_prep = true;
        } else if (rasterizer != nullptr &&
                   BinePs4::Render()->draw_prep_enabled(rasterizer) != 0) {
            BbCpSubmitProfile::Scope prof_prep{BbCpSubmitProfile::DrawPrep};
            prepared = BinePs4::Render()->draw_prep_build(rasterizer, dcb.data(),
                                                          static_cast<u32>(dcb.size()));
        }

        {
            const BbCpSubmitProfile::Scope prof_async{BbCpSubmitProfile::Async};
            if (zero_cp_direct_covered &&
                BbGameAsync::GetMode() != BbGameAsync::Mode::Verify) {
                BbGameAsync::FastForwardFromZeroCp(work->zero_cp_plan->mirror_summary);
                fast_forwarded_async = true;
            } else {
                BbGameAsync::ObserveSubmission(
                    dcb.data(), dcb.size(), guest_dcb_addr, work->stamp);
            }
        }

        if (!on_demand_admit) {
            const BbCpSubmitProfile::Scope prof_ready{BbCpSubmitProfile::Ready};
            const bool ready_verify =
                BbGnmReadyQueue::Wanted() == BbGnmReadyQueue::Mode::Verify;
            const bool shadow_needs_slots = !skip_shadow && BbGnmShadow::NeedsAdmission();
            if (zero_cp_direct_covered && !ready_verify && !shadow_needs_slots) {
                BbGnmReady::FastForwardFromZeroCp(
                    work->zero_cp_plan->mirror_summary,
                    work->zero_cp_plan->lib_set_reg_tickets, work->stamp, skip_shadow);
                fast_forwarded_ready = true;
            } else {
                BbGnmReady::ObserveSubmission(
                    dcb.data(), dcb.size(), guest_dcb_addr, work->stamp, work->copy);
            }
        }

        if (skipped_draw_prep || fast_forwarded_async || fast_forwarded_ready) {
            ZeroCp::NoteZeroCpBypassedScans(
                skipped_draw_prep, fast_forwarded_async, fast_forwarded_ready);
        }
        ZeroCp::SettlePublishedShadowDraws(skip_shadow);
        work->shadow_skipped = skip_shadow;
        work->draw_prep_skipped = skipped_draw_prep;
        if (BinePs4::GameVk()->report_enabled() != 0) {
            BinePs4::GameVk()->note_shadow_submit(skip_shadow ? 1ull : 0ull, 0ull);
        }
        if (!skip_shadow) {
            const BbCpSubmitProfile::Scope prof_shadow{BbCpSubmitProfile::Shadow};
            const BbGnmShadow::SkipDrawFn skip_fn =
                gvd_shadow_skip ? &ConsumeRecordedDrawShadowBridge : nullptr;
            BbGnmShadow::ObserveSubmission(
                dcb.data(), static_cast<std::uint32_t>(dcb.size()),
                guest_dcb_addr, work->stamp, &BbGnmReady::HasPublishedDraw, work->copy, skip_fn);
        }
        std::scoped_lock lock{queue.mutex};
        {
            const BbCpSubmitProfile::Scope prof_queue{BbCpSubmitProfile::Queue};
            if (rasterizer != nullptr) {
                work->seq = gfx_submit_seq++;
                if (prepared != nullptr) {
                    BinePs4::Render()->draw_prep_enqueue(rasterizer, work->seq, prepared);
                }
            }
            BbFreeCheck::NoteSubmit(work->seq, work->copy ? work->copy->guest_dcb : dcb.data(),
                                    dcb.size_bytes());
            queue.works.push_back(std::move(work));
        }
    }
    order_lock.unlock();
    {
        std::scoped_lock lock{submit_mutex};
        ++num_submits;
        ++submissions_total;
        BinePs4::Timeline::Note(BinePs4::Timeline::GuestSubmit, 0, submissions_total);
        work_retired = false;
        submit_cv.notify_one();
        prof_total.End(); // the window's Total includes the queue push and the notify above
    }
    // Outside submit_mutex: the diagnostic's stdout write must not hold the submitters' lock.
    BbCpSubmitProfile::MaybeReport();
}

void CommandProcessor::SubmitAsc(u32 gnm_vqid, std::span<const u32> acb) {
    static_assert(NumTotalQueues <= 64);
    ASSERT_MSG(gnm_vqid > 0 && gnm_vqid < NumTotalQueues, "bad compute queue {}", gnm_vqid);
    BinePs4::Stats::Add(BINE_STAT_ASC_SUBMITS, 1);
    static const bool census = bb_env_on("BB_CP_CENSUS");
    if (census && gnm_vqid < 64) {
        BinePs4::Stats::Add(BINE_STAT_ASC_QUEUE_SUBMITS, 1, gnm_vqid);
    }
    Queue& queue = queues[gnm_vqid];
    if (ZeroCp::RecordsCaptureWanted() && !acb.empty()) {
        std::vector<ZeroCp::DcbNonDrawRecord> acb_records;
        (void)ZeroCp::OnSubmitGfxRecords(reinterpret_cast<u64>(acb.data()), acb, acb_records);
    }
    auto work = std::make_unique<Work>();
    work->queue = gnm_vqid;
    work->dcb = acb;
    {
        std::scoped_lock lock{queue.mutex};
        const bool track_asc = ZeroCp::AssemblerEnabled() && submit_in_flight_tracker != nullptr;
        work->stamp = track_asc
                          ? submit_in_flight_tracker->AllocateAndReserveStamp(g_guest_submit_seq,
                                                                              true)
                          : (g_guest_submit_seq.fetch_add(1, std::memory_order_acq_rel) + 1);
        BinePs4::Stats::StoreU64(BINE_STAT_GUEST_SUBMIT_STAMP, work->stamp);
        if (track_asc) {
            submit_in_flight_tracker->RecordComputeSubmission(work->stamp, acb, 40u, 0x100000ull,
                                                              MakeZeroCpMemCallbacks());
        }
        queue.works.push_back(std::move(work));
    }
    std::scoped_lock lock{submit_mutex};
    num_mapped_queues = std::max(num_mapped_queues, gnm_vqid + 1);
    ++num_submits;
    ++submissions_total;
    work_retired = false;
    submit_cv.notify_one();
}

} // namespace BbCp
