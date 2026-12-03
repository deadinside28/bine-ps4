// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport cp: compute queues. A submission is the part of a ring the game wrote since the last
// one (sceGnmDingDong); the read pointer moves as packets are done. A packet the ring's end cut in
// two waits in the queue for the rest, which the next submission brings.

#include <algorithm>
#include "platform/ps4_core_api.h"
#include <cstring>

#include <fmt/format.h>

#include "bbport_free_check.h"
#include "cp/command_processor.h"
#include "cp/cp_game_vk_profile.h"
#include "cp/cp_diagnostics.h"
#include "cp/cp_packets.h"
#include "cp/cp_tasks.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_verify.h"
#include "platform/interrupts.h"
#include "platform/ps4_host_bridge.h"
#include "render/compute_dispatch_cache.h"

namespace BbCp {

namespace {

constexpr u32 ComputeShOffset = 0x200;
constexpr u32 ComputeWords = sizeof(ComputeProgram) / 4;
constexpr u32 DispatchDimsBytes = 3 * sizeof(u32);

bool MemSemaphoreInOrder() {
    static const bool on = !bb_env_off("BB_MEM_SEMAPHORE_ORDER");
    return on;
}

/// BB_CP_CENSUS: the compute queues' packets, per virtual queue (diagnostics only).
bool CpCensus() {
    static const bool on = bb_env_on("BB_CP_CENSUS");
    return on;
}

template <typename Fn>
void SignalAfterGpuBridge(Vulkan::Rasterizer* rast, Fn&& fn, u64 waddr = 0, u64 wval = 0,
                          u32 wbytes = 0) {
    if (!rast) return;
    using Decayed = std::decay_t<Fn>;
    auto* heap = new Decayed(std::forward<Fn>(fn));
    BinePs4::Render()->rasterizer_signal_after_gpu(
        rast,
        +[](void* ctx) { (*static_cast<Decayed*>(ctx))(); },
        heap,
        +[](void* ctx) { delete static_cast<Decayed*>(ctx); },
        waddr, wval, wbytes);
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

void NoteAsc(u32 queue, u32 total_id, u32 queue_id) {
    BinePs4::Stats::Add(total_id, 1);
    if (queue < 64) {
        BinePs4::Stats::Add(queue_id, 1, queue);
    }
}

/// RELEASE_MEM's write and interrupt (`rasterizer` copies GDS words; null on the GPU's signal).
void WriteRelease(const ReleaseMem& release, const auto& irq, Vulkan::Rasterizer* rasterizer) {
    const VAddr address = release.Address();
    switch (release.Data()) {
    case DataSel::None:
        break;
    case DataSel::Data32:
        *reinterpret_cast<u32*>(address) = release.Value32();
        Diagnostics::NoteLabel(Diagnostics::LabelStep::ComputeWritten, address, release.Value32(),
                               4);
        break;
    case DataSel::Data64:
        *reinterpret_cast<u64*>(address) = release.Value64();
        Diagnostics::NoteLabel(Diagnostics::LabelStep::ComputeWritten, address, release.Value64(),
                               8);
        break;
    case DataSel::GpuClock64:
        *reinterpret_cast<u64*>(address) = GpuClock64();
        break;
    case DataSel::PerfCounter:
        *reinterpret_cast<u64*>(address) = GpuPerfCounter();
        break;
    case DataSel::GdsStore:
        ASSERT_MSG(rasterizer, "RELEASE_MEM of GDS words without the renderer");
        BinePs4::Render()->rasterizer_copy_buffer(
            rasterizer, address, release.GdsIndex(),
            static_cast<u32>(release.GdsDwords() * sizeof(u32)), 0, 1);
        break;
    }
    if (release.Int() != IntSel::None) {
        irq();
    }
}

/// A RELEASE_MEM handed to the draw recording thread: its body and the queue's pipe.
struct ReleaseTask {
    ReleaseMem release;
    u32 pipe_id;
};

/// The release in stream order on the recording thread, as graphics
/// end-of-pipe events: a timestamp or a label without an interrupt written by the GPU itself, the
/// rest once the GPU has finished the work before it.
void ReleaseMemTask(Vulkan::Rasterizer& rasterizer, const u8* data) {
    ReleaseTask task;
    std::memcpy(&task, data, sizeof(task));
    const auto& release = task.release;
    const u32 pipe_id = task.pipe_id;
    const auto irq = [pipe_id] { BbIrq::Raise(static_cast<BbIrq::Line>(pipe_id)); };
    const bool interrupts = release.Int() != IntSel::None;
    BinePs4::Render()->rasterizer_process_download_images(&rasterizer);
    if (release.Data() == DataSel::GpuClock64 && !interrupts &&
        BinePs4::Render()->rasterizer_write_timestamp_on_gpu(&rasterizer, release.Address(), 1) !=
            0) {
        return;
    }
    if ((release.Data() == DataSel::Data32 || release.Data() == DataSel::Data64) && !interrupts &&
        BinePs4::Render()->rasterizer_write_label_on_gpu(
            &rasterizer, release.Address(),
            release.Data() == DataSel::Data32 ? release.Value32() : release.Value64(),
            release.Data() == DataSel::Data32 ? 4 : 8) != 0) {
        Diagnostics::NoteLabel(Diagnostics::LabelStep::ComputeOnGpu, release.Address(),
                               release.Value64(), release.Data() == DataSel::Data32 ? 4 : 8);
        return;
    }
    const bool writes = release.Data() != DataSel::None;
    SignalAfterGpuBridge(&rasterizer, [release, irq] { WriteRelease(release, irq, nullptr); },
                         writes ? release.Address() : 0, release.Value64());
}

/// Packets that run in stream order without the draw recording thread being idle: they only
/// change this thread's state, are handed to that thread (dispatches, writes, fences), or wait
/// for it themselves. The others use the caches here and wait for it to finish first.
bool Pipelined(Op op, const u32* body) {
    switch (op) {
    case Op::ReleaseMem:
        return ReleaseMem::From(body).Data() != DataSel::GdsStore;
    case Op::Nop:
    case Op::AcquireMem:
    case Op::EventWrite:
    case Op::IndirectBuffer:
    case Op::SetShReg:
    case Op::SetQueueReg:
    case Op::Rewind:
    case Op::DispatchDirect:
    case Op::DispatchIndirect:
    case Op::WriteData:
    case Op::DmaData:
    case Op::MemSemaphore:
    case Op::WaitRegMem:
        return true;
    default:
        return false;
    }
}

} // namespace

CommandProcessor::Status CommandProcessor::RunCompute(Work& work) {
    return ProfilePm4() ? RunComputeImpl<true>(work) : RunComputeImpl<false>(work);
}

template <bool Profile>
CommandProcessor::Status CommandProcessor::RunComputeImpl(Work& work) {
    auto& ring = asc_queues[BinePs4::SlotId{work.queue - 1}];
    Walk& walk = work.walk;
    if (!work.started) {
        work.started = true;
        walk.Push(work.dcb, 0);
    }
    const auto advance_ring = [&](u32 dwords) {
        *ring.rptr = (*ring.rptr + dwords) % ring.ring_dwords;
    };
    while (!walk.Done()) {
        RunCommands();
        Level& level = walk.levels[walk.top];
        if (level.at >= level.end) {
            --walk.top;
            continue;
        }
        const bool on_ring = walk.top == 0;
        const u32* packet = level.at;
        u32 used = 0; ///< dwords of the level the packet takes
        if (on_ring && work.assembled_used != 0) {
            packet = work.assembled.data(); // the split packet, completed earlier (a retry)
            used = work.assembled_used;
        } else if (on_ring && ring.split_dwords > 0) {
            // The rest of a packet the last submission cut at the ring's end.
            const u32 words = Header{ring.split_packet[0]}.BodyWords() + 1;
            used = words - ring.split_dwords;
            std::memcpy(ring.split_packet.data() + ring.split_dwords, level.at, used * sizeof(u32));
            ring.split_dwords = 0;
            work.assembled.assign(ring.split_packet.begin(), ring.split_packet.begin() + words);
            work.assembled_used = used;
            packet = work.assembled.data();
        } else {
            const u32 header = *level.at;
            used = (header >> 30) == 3 ? Header{header}.BodyWords() + 1 : 1;
            if (on_ring && used > u32(level.end - level.at)) {
                // Cut by the ring's end: kept until the rest comes.
                const u32 have = u32(level.end - level.at);
                ASSERT_MSG(have <= ring.split_packet.size(), "split compute packet too large");
                std::memcpy(ring.split_packet.data(), level.at, have * sizeof(u32));
                ring.split_dwords = have;
                advance_ring(have);
                walk.top = -1;
                break;
            }
        }
        const u32 header = packet[0];
        if ((header >> 30) == 2) { // filler
            level.at += 1;
            if (on_ring) {
                advance_ring(1);
            }
            continue;
        }
        if ((header >> 30) != 3) {
            UNREACHABLE_MSG("compute: PM4 type {} packet ({:#x})", header >> 30, header);
        }
        const u32 body_words = Header{header}.BodyWords();
        Pm4ProfileScope<Profile> opcode_prof;
        opcode_prof.Start(header);
        const Step step = Compute(work, level, packet, body_words);
        opcode_prof.Finish(step != Step::Wait);
        switch (step) {
        case Step::Wait:
            return Status::Wait;
        case Step::Moved: // an indirect buffer pushed (the level advanced)
            if (on_ring) {
                advance_ring(used);
            }
            work.assembled_used = 0;
            continue;
        case Step::Next:
            break;
        }
        level.at += used;
        if (on_ring) {
            advance_ring(used);
        }
        work.assembled_used = 0;
    }
    return Status::Done;
}

CommandProcessor::Step CommandProcessor::Compute(Work& work, Level& level, const u32* packet,
                                                 u32 body_words) {
    const u32* body = packet + 1;
    const Op op = Header{packet[0]}.Opcode();
    auto& ring = asc_queues[BinePs4::SlotId{work.queue - 1}];
    // BB_CP_CENSUS: a packet that returned Wait is tried again; count it once.
    const bool census = CpCensus();
    const bool retry = census && work.waiting_at == packet;
    if (census && !retry) {
        work.waiting_at = nullptr;
    }
    // BB_POST_THREAD: compute packets run after the graphics draws queued for packing.
    if (rasterizer) {
        BinePs4::Render()->rasterizer_flush_post_thread(rasterizer);
    }
    // The graphics queue's draws go on being recorded while compute packets are decoded (a game
    // with compute queues interleaves them every frame); only the rest waits for them.
    if (rasterizer && !Pipelined(op, body)) {
        BinePs4::Render()->rasterizer_drain_draw_pipe(rasterizer, 258u /* ReasonCompute */);
    }
    switch (op) {
    case Op::Nop:
    case Op::EventWrite:
        break;
    case Op::AcquireMem:
        if (CpCensus()) {
            BinePs4::Stats::Add(BINE_STAT_ASC_ACQUIRES, 1);
        }
        break;
    case Op::IndirectBuffer: {
        const auto ib = IndirectBuffer::From(body);
        // A chained buffer replaces the called one; the queue's own ring (level 0) is not a
        // called buffer, so its read pointer keeps its meaning and the chain nests as before.
        if (ib.Chain() && level.depth > 0) {
            work.walk.Replace({ib.Address(), ib.Dwords()});
            return Step::Moved;
        }
        level.at += 1 + body_words;
        work.walk.Push({ib.Address(), ib.Dwords()}, level.depth + 1);
        return Step::Moved;
    }
    case Op::DmaData: {
        const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
        const auto dma = DmaData::From(body);
        if (dma.DstLow() == 0x3022C || !rasterizer) {
            break;
        }
        ASSERT(!dma.DstRegister());
        // Dispatch dimensions copied into a DISPATCH_DIRECT of this very buffer: that dispatch
        // becomes indirect (its arguments may still be written by the GPU).
        if (dma.SrcIsMemory() && dma.DstIsMemory()) {
            const VAddr dst = dma.DstAddress();
            const auto* target = reinterpret_cast<const u32*>(dst) - 1;
            if (dst >= VAddr(level.begin) && dst < VAddr(level.end) &&
                dma.Bytes() == DispatchDimsBytes && (target[0] >> 30) == 3 &&
                Header{target[0]}.Opcode() == Op::DispatchDirect) {
                work.patches.push_back({target, dma.SrcAddress()});
                break;
            }
        }
        if (dma.DstIsMemory()) {
            // Before the write is queued: BB_GNM_LIB_ADMIT_CONTRACTS never admits a table over it.
            BbGnmAdmitContracts::NoteGpuCommandWrite(dma.DstAddress(), dma.Bytes());
        }
        if (dma.SrcIsMemory()) {
            BinePs4::Render()->rasterizer_note_pending_read(rasterizer, dma.SrcAddress(),
                                                            dma.Bytes());
        }
        if (BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::DmaDataTask), &dma,
                sizeof(dma), BinePs4::Toggle::PipelinedMemoryWrites, 0) != 0 &&
            dma.DstIsMemory()) {
            BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, dma.DstAddress(),
                                                                 dma.Bytes());
        }
        if (dma.DstIsMemory()) {
            BinePs4::Render()->rasterizer_note_copy_into_memory(rasterizer, dma.DstAddress(),
                                                                  dma.Bytes());
        }
        break;
    }
    case Op::Rewind:
        if (rasterizer && !(*reinterpret_cast<const volatile u32*>(body) >> 31)) {
            return Step::Wait;
        }
        break;
    case Op::SetShReg: {
        const u32 offset = body[0] & 0xFFFF;
        const u32 count = body_words - 1;
        const u32 bytes = count * sizeof(u32);
        const u64 guest_pkt =
            (packet >= level.begin && packet < level.end) ? GuestPacket(level, packet) : 0;
        BbGnmVerify::OnRegisterPacket(Bank::Sh + offset, body + 1, count, guest_pkt);
        if (offset >= ComputeShOffset && offset <= ComputeShOffset + ComputeWords) {
            ASSERT(bytes <= sizeof(ComputeProgram));
            auto* state = reinterpret_cast<u32*>(&queues[work.queue].cs_state);
            const u32 rel_word = offset - ComputeShOffset;
            std::memcpy(state + rel_word, body + 1, bytes);
            Vulkan::DirectCompute::QueueDirtyTracker(work.queue)
                .NoteComputeShRegWrite(rel_word, count);
        } else {
            regs.WritePm4Range(Bank::Sh + offset, body + 1, bytes / sizeof(u32));
            pipe_dirty.Mark(Bank::Sh + offset, bytes / sizeof(u32)); // the recording thread's copy
            gfx_touched.Mark(Bank::Sh + offset, bytes / sizeof(u32));
            // It interleaves with the graphics stream at an unpredictable point, so the draw
            // preparation workers cannot reproduce it: their checksums must differ.
            gfx_reg_checksum = HashRegisterPacket(gfx_reg_checksum ^ 0xA5C0A5C0A5C0ull, packet,
                                                  body_words + 1);
        }
        break;
    }
    case Op::SetQueueReg:
        LOG_WARNING(Render, "compute SET_QUEUE_REG ignored (queue {}, register {:#x})",
                    (body[0] >> 26) & 0x3F, body[0] & 0xFFFF);
        break;
    case Op::DispatchDirect: {
        if (const auto it = std::ranges::find(work.patches, packet, &Work::IndirectPatch::packet);
            it != work.patches.end()) {
            BinePs4::Render()->rasterizer_dispatch_indirect(rasterizer, it->args, 0,
                                                            DispatchDimsBytes, nullptr, 0);
            if (CpCensus()) {
                NoteAsc(work.queue, BINE_STAT_ASC_DISPATCHES, BINE_STAT_ASC_QUEUE_DISPATCHES);
            }
            break;
        }
        auto& cs = GetCsRegs();
        cs.dim_x = body[0];
        cs.dim_y = body[1];
        cs.dim_z = body[2];
        cs.dispatch_initiator = body[3];
        if (rasterizer && (cs.dispatch_initiator & 1)) {
            if (CpCensus()) {
                NoteAsc(work.queue, BINE_STAT_ASC_DISPATCHES, BINE_STAT_ASC_QUEUE_DISPATCHES);
            }
            const void* at = packet;
            const u32 vqid = work.queue - 1;
            ScopeMarker(rasterizer, "asc[{}]:{}:DispatchDirect", fmt::make_format_args(vqid, at),
                        [&] {
                            BinePs4::Render()->rasterizer_dispatch_direct(rasterizer, nullptr, 0);
                        });
        }
        break;
    }
    case Op::DispatchIndirect: {
        // The compute rings' form: the arguments' address in the packet.
        const VAddr args = body[0] | u64(body[1] & 0xFFFF) << 32;
        if (rasterizer && (GetCsRegs().dispatch_initiator & 1)) {
            if (CpCensus()) {
                NoteAsc(work.queue, BINE_STAT_ASC_DISPATCHES, BINE_STAT_ASC_QUEUE_DISPATCHES);
            }
            const void* at = packet;
            const u32 vqid = work.queue - 1;
            ScopeMarker(
                rasterizer, "asc[{}]:{}:DispatchIndirect", fmt::make_format_args(vqid, at), [&] {
                    BinePs4::Render()->rasterizer_dispatch_indirect(rasterizer, args, 0,
                                                                    DispatchDimsBytes, nullptr, 0);
                });
        }
        break;
    }
    case Op::WriteData: {
        const BinePs4::GameVkProfScope bine_dma_prof{BineVkProf::Bucket::DmaCopy};
        const u32 dst = WriteData::DstSel(body);
        ASSERT(dst == WriteData::DstMemoryAsync || dst == WriteData::DstMemory);
        ASSERT_MSG(!WriteData::OneAddress(body), "compute WRITE_DATA to one address");
        const VAddr address = WriteData::Address(body);
        const u32 bytes = WriteData::Bytes(body_words);
        const u32* values = WriteData::Data(body);
        BbGnmAdmitContracts::NoteGpuCommandWrite(address, bytes);
        if (!rasterizer) {
            BbFreeCheck::Check(address, bytes, values, BbFreeCheck::ComputeWriteData);
            // The same write as the graphics queue's: a BB_GAME_ASYNC snapshot over the range is
            // stale once it lands, and a publisher reading across it must not keep torn tables.
            BbGameAsync::BeginGpuMemWrite();
            BinePs4::ChunkEpoch::Bump(address, bytes);
            std::memcpy(reinterpret_cast<void*>(address), values, bytes);
            BbGameAsync::EndGpuMemWrite();
            break;
        }
        // In order with the draws and dispatches (on the recording thread when in use).
        BbGameAsync::BeginGpuMemWrite();
        BinePs4::ChunkEpoch::Bump(address, bytes);
        const bool queued =
            BinePs4::Render()->rasterizer_run_in_order(
                rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&Tasks::WriteDataTask),
                packet, (body_words + 1) * sizeof(u32), BinePs4::Toggle::PipelinedMemoryWrites,
                0) != 0;
        BbGameAsync::EndGpuMemWrite();
        if (queued) {
            NotePendingWrite(address, values, bytes);
            BinePs4::Render()->rasterizer_note_pending_gpu_write(rasterizer, address, bytes);
        }
        break;
    }
    case Op::MemSemaphore: {
        const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
        const auto semaphore = MemSemaphore::From(body);
        if (semaphore.Signals()) {
            BbGnmAdmitContracts::NoteGpuCommandWrite(reinterpret_cast<u64>(semaphore.Address()),
                                                     sizeof(u64));
            if (census) {
                NoteAsc(work.queue, BINE_STAT_ASC_SEM_SIGNALS, BINE_STAT_ASC_QUEUE_SEM_SIGNALS);
            }
            // In stream order: after the dispatches recorded before it.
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
        if (census && !retry) {
            NoteAsc(work.queue, BINE_STAT_ASC_SEM_WAITS, BINE_STAT_ASC_QUEUE_SEM_WAITS);
        }
        while (!semaphore.Signaled()) {
            const BinePs4::GameVkProfScope bine_wait_label_prof{
                BineVkProf::Bucket::WaitLabel};
            // A signal still on the recording thread (or waiting for unsubmitted work).
            if (rasterizer && BinePs4::Render()->rasterizer_draw_pipe_idle(rasterizer) == 0) {
                BinePs4::Render()->rasterizer_drain_draw_pipe(rasterizer,
                                                              258u /* ReasonCompute */);
                continue;
            }
            if (rasterizer &&
                BinePs4::Render()->rasterizer_has_unsubmitted_signals(rasterizer) != 0) {
                BinePs4::Render()->rasterizer_flush(rasterizer);
            }
            if (census) {
                work.waiting_at = packet;
            }
            return Step::Wait;
        }
        if (census) {
            work.waiting_at = nullptr;
        }
        semaphore.Take();
        break;
    }
    case Op::WaitRegMem: {
        const BinePs4::GameVkProfScope bine_wait_regmem_prof{BineVkProf::Bucket::WaitRegMem};
        const auto wait = WaitRegMem::From(body);
        ASSERT_MSG(!wait.Pfp(), "compute WAIT_REG_MEM on the PFP");
        // A fence handed to the recording thread counts as written (stream order).
        if (u32 value; wait.Memory() && !BinePs4::Toggle::Disabled(BinePs4::Toggle::PendingFenceWaits) &&
                       PendingFenceValue(wait.Address(), value) && wait.TestValue(value)) {
            if (census && !retry) {
                NoteAsc(work.queue, BINE_STAT_ASC_WAITS, BINE_STAT_ASC_QUEUE_WAITS);
            }
            if (census) {
                work.waiting_at = nullptr;
            }
            break;
        }
        if (census && !retry) {
            NoteAsc(work.queue, BINE_STAT_ASC_WAITS, BINE_STAT_ASC_QUEUE_WAITS);
        }
        while (!(wait.Memory() ? wait.Test(nullptr) : wait.TestValue(regs.ReadPm4(wait.Register())))) {
            if (rasterizer && BinePs4::Render()->rasterizer_draw_pipe_idle(rasterizer) == 0) {
                BinePs4::Render()->rasterizer_drain_draw_pipe(rasterizer,
                                                              258u /* ReasonCompute */);
                continue;
            }
            // The value may come from a fence waiting for work not submitted.
            if (rasterizer &&
                BinePs4::Render()->rasterizer_has_unsubmitted_signals(rasterizer) != 0) {
                BinePs4::Render()->rasterizer_flush(rasterizer);
            }
            if (census) {
                work.waiting_at = packet;
                if (!retry) {
                    NoteAsc(work.queue, BINE_STAT_ASC_WAIT_BLOCKS, BINE_STAT_ASC_QUEUE_WAIT_BLOCKS);
                }
            }
            return Step::Wait;
        }
        if (census) {
            work.waiting_at = nullptr;
        }
        break;
    }
    case Op::ReleaseMem: {
        const BinePs4::GameVkProfScope bine_event_prof{BineVkProf::Bucket::EventBarrier};
        const auto release = ReleaseMem::From(body);
        if (census) {
            NoteAsc(work.queue, BINE_STAT_ASC_RELEASES, BINE_STAT_ASC_QUEUE_RELEASES);
        }
        if (release.Data() != DataSel::None && release.Data() != DataSel::GdsStore) {
            // The pipelined path below never reaches ReleaseMemory().
            BbGnmAdmitContracts::NoteGpuCommandWrite(release.Address(),
                                                     release.Data() == DataSel::Data32 ? 4 : 8);
        }
        if (release.Data() == DataSel::Data32 || release.Data() == DataSel::Data64) {
            Diagnostics::NoteLabel(Diagnostics::LabelStep::ComputeDecoded, release.Address(),
                                   release.Value64(), release.Data() == DataSel::Data32 ? 4 : 8);
        }
        if (rasterizer && Pipelined(op, body)) {
            const ReleaseTask task{release, ring.pipe};
            if (BinePs4::Render()->rasterizer_run_in_order(
                    rasterizer, reinterpret_cast<BineRastInOrderTaskFn>(&ReleaseMemTask), &task,
                    sizeof(task), BinePs4::Toggle::PipelinedTasks, 0) != 0 &&
                (release.Data() == DataSel::Data32 || release.Data() == DataSel::Data64)) {
                DropReachedFences();
                NotePending(release.Address(), release.Value64(),
                            release.Data() == DataSel::Data32 ? 4 : 8, true);
            }
            // The game polls these from the CPU (another game: its main thread spun 56% of the time
            // on a compute context's counter). The work before it goes to the GPU now instead of
            // with the rest of the frame (BB_COMPUTE_RELEASE_FLUSH=0: as before).
            static const bool flush = !bb_env_off("BB_COMPUTE_RELEASE_FLUSH");
            if (flush && release.Data() != DataSel::None &&
                BinePs4::Render()->rasterizer_pipe_signals(rasterizer) != 0) {
                BinePs4::Render()->rasterizer_request_signal_flush(rasterizer);
            }
            break;
        }
        ReleaseMemory(release, ring.pipe);
        break;
    }
    default:
        UNREACHABLE_MSG("compute: PM4 opcode {:#x} ({} dwords) not handled", u32(op), body_words);
    }
    return Step::Next;
}

void CommandProcessor::ReleaseMemory(const ReleaseMem& release, u32 pipe_id) {
    if (release.Data() != DataSel::None && release.Data() != DataSel::GdsStore) {
        // A label, a clock or a counter lands at this address, by whichever path below.
        BbGnmAdmitContracts::NoteGpuCommandWrite(release.Address(),
                                                 release.Data() == DataSel::Data32 ? 4 : 8);
    }
    const auto irq = [pipe_id] { BbIrq::Raise(static_cast<BbIrq::Line>(pipe_id)); };
    const bool interrupts = release.Int() != IntSel::None;
    // Written once the GPU has finished the work before it (a GDS store needs
    // the GPU copy recorded here instead).
    if (rasterizer && release.Data() != DataSel::GdsStore) {
        BinePs4::Render()->rasterizer_process_download_images(rasterizer);
        if (release.Data() == DataSel::GpuClock64 && !interrupts &&
            BinePs4::Render()->rasterizer_write_timestamp_on_gpu(rasterizer, release.Address(),
                                                                 1) != 0) {
            return;
        }
        // A label without an interrupt is written by the GPU (end of pipe).
        if ((release.Data() == DataSel::Data32 || release.Data() == DataSel::Data64) &&
            !interrupts &&
            BinePs4::Render()->rasterizer_write_label_on_gpu(
                rasterizer, release.Address(),
                release.Data() == DataSel::Data32 ? release.Value32() : release.Value64(),
                release.Data() == DataSel::Data32 ? 4 : 8) != 0) {
            Diagnostics::NoteLabel(Diagnostics::LabelStep::ComputeOnGpu, release.Address(),
                                   release.Value64(), release.Data() == DataSel::Data32 ? 4 : 8);
            return;
        }
        const bool writes = release.Data() != DataSel::None;
        SignalAfterGpuBridge(rasterizer, [release, irq] { WriteRelease(release, irq, nullptr); },
                             writes ? release.Address() : 0, release.Value64());
        return;
    }
    // Copies and graphics fences deferred to the recording thread precede writes the guest sees.
    if (rasterizer) {
        BinePs4::Render()->rasterizer_wait_host_copies(rasterizer);
    }
    if (release.Data() != DataSel::None && release.Data() != DataSel::GdsStore) {
        const u64 value = release.Value64();
        BbFreeCheck::Check(release.Address(), release.Data() == DataSel::Data32 ? 4 : 8, &value,
                           BbFreeCheck::ReleaseMem);
    }
    if (rasterizer) {
        BinePs4::Render()->rasterizer_process_download_images(rasterizer);
    }
    WriteRelease(release, irq, rasterizer);
}


} // namespace BbCp
