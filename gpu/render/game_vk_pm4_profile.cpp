// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "platform/game_vk_pm4_profile.h"

#include <array>
#include <atomic>
#include <cstdio>

#include "cp/cp_pm4.h"

namespace BineVkProf {
namespace {

struct Sample {
    std::atomic<std::uint64_t> ns{0};
    std::atomic<std::uint64_t> completed{0};
};
std::array<Sample, Pm4OpcodeCount> samples;

using BbCp::Op;
struct OpcodeInfo {
    const char* name = nullptr;
    const char* group = "other";
};

constexpr auto OpcodeTable() {
    std::array<OpcodeInfo, Pm4OpcodeCount> info{};
    const auto set = [&](Op op, const char* name, const char* group) {
        info[std::uint32_t(op)] = {name, group};
    };
        set(Op::Nop, "IT_NOP", "other");
        set(Op::SetBase, "IT_SET_BASE", "other");
        set(Op::ClearState, "IT_CLEAR_STATE", "other");
        set(Op::IndexBufferSize, "IT_INDEX_BUFFER_SIZE", "other");
        set(Op::DispatchDirect, "IT_DISPATCH_DIRECT", "dispatch");
        set(Op::DispatchIndirect, "IT_DISPATCH_INDIRECT", "dispatch");
        set(Op::AtomicGds, "IT_ATOMIC_GDS", "other");
        set(Op::Atomic, "IT_ATOMIC", "other");
        set(Op::OcclusionQuery, "IT_OCCLUSION_QUERY", "other");
        set(Op::SetPredication, "IT_SET_PREDICATION", "other");
        set(Op::RegRmw, "IT_REG_RMW", "other");
        set(Op::CondExec, "IT_COND_EXEC", "other");
        set(Op::PredExec, "IT_PRED_EXEC", "other");
        set(Op::DrawIndirect, "IT_DRAW_INDIRECT", "draw");
        set(Op::DrawIndexIndirect, "IT_DRAW_INDEX_INDIRECT", "draw");
        set(Op::IndexBase, "IT_INDEX_BASE", "other");
        set(Op::DrawIndex2, "IT_DRAW_INDEX_2", "draw");
        set(Op::ContextControl, "IT_CONTEXT_CONTROL", "other");
        set(Op::IndexType, "IT_INDEX_TYPE", "other");
        set(Op::DrawIndirectMulti, "IT_DRAW_INDIRECT_MULTI", "draw");
        set(Op::DrawIndexAuto, "IT_DRAW_INDEX_AUTO", "draw");
        set(Op::NumInstances, "IT_NUM_INSTANCES", "other");
        set(Op::DrawIndexMultiAuto, "IT_DRAW_INDEX_MULTI_AUTO", "draw");
        set(Op::IndirectBufferConst, "IT_INDIRECT_BUFFER_CNST", "indirect_buffer");
        set(Op::StrmoutBufferUpdate, "IT_STRMOUT_BUFFER_UPDATE", "other");
        set(Op::DrawIndexOffset2, "IT_DRAW_INDEX_OFFSET_2", "draw");
        set(Op::WriteData, "IT_WRITE_DATA", "other");
        set(Op::DrawIndexIndirectMulti, "IT_DRAW_INDEX_INDIRECT_MULTI", "draw");
        set(Op::MemSemaphore, "IT_MEM_SEMAPHORE", "release_mem_labels");
        set(Op::WaitRegMem, "IT_WAIT_REG_MEM", "wait_reg_mem");
        set(Op::IndirectBuffer, "IT_INDIRECT_BUFFER", "indirect_buffer");
        set(Op::CopyData, "IT_COPY_DATA", "other");
        set(Op::CpDma, "IT_CP_DMA", "dma_data");
        set(Op::PfpSyncMe, "IT_PFP_SYNC_ME", "other");
        set(Op::SurfaceSync, "IT_SURFACE_SYNC", "other");
        set(Op::CondWrite, "IT_COND_WRITE", "other");
        set(Op::EventWrite, "IT_EVENT_WRITE", "event_write");
        set(Op::EventWriteEop, "IT_EVENT_WRITE_EOP", "event_write");
        set(Op::EventWriteEos, "IT_EVENT_WRITE_EOS", "event_write");
        set(Op::ReleaseMem, "IT_RELEASE_MEM", "release_mem_labels");
        set(Op::PreambleCntl, "IT_PREAMBLE_CNTL", "other");
        set(Op::DmaData, "IT_DMA_DATA", "dma_data");
        set(Op::ContextRegRmw, "IT_CONTEXT_REG_RMW", "other");
        set(Op::AcquireMem, "IT_ACQUIRE_MEM", "other");
        set(Op::Rewind, "IT_REWIND", "other");
        set(Op::LoadShReg, "IT_LOAD_SH_REG", "other");
        set(Op::LoadConfigReg, "IT_LOAD_CONFIG_REG", "other");
        set(Op::LoadContextReg, "IT_LOAD_CONTEXT_REG", "other");
        set(Op::SetConfigReg, "IT_SET_CONFIG_REG", "set_reg");
        set(Op::SetContextReg, "IT_SET_CONTEXT_REG", "set_reg");
        set(Op::SetContextRegIndirect, "IT_SET_CONTEXT_REG_INDIRECT", "set_reg");
        set(Op::SetShReg, "IT_SET_SH_REG", "set_reg");
        set(Op::SetShRegOffset, "IT_SET_SH_REG_OFFSET", "set_reg");
        set(Op::SetQueueReg, "IT_SET_QUEUE_REG", "set_reg");
        set(Op::SetUconfigReg, "IT_SET_UCONFIG_REG", "set_reg");
        set(Op::LoadConstRam, "IT_LOAD_CONST_RAM", "ce");
        set(Op::WriteConstRam, "IT_WRITE_CONST_RAM", "ce");
        set(Op::DumpConstRam, "IT_DUMP_CONST_RAM", "ce");
        set(Op::IncrementCeCounter, "IT_INCREMENT_CE_COUNTER", "ce");
        set(Op::IncrementDeCounter, "IT_INCREMENT_DE_COUNTER", "ce");
        set(Op::WaitOnCeCounter, "IT_WAIT_ON_CE_COUNTER", "ce");
        set(Op::WaitOnDeCounterDiff, "IT_WAIT_ON_DE_COUNTER_DIFF", "ce");
        set(Op::GetLodStats, "IT_GET_LOD_STATS", "other");
        set(Op::DrawIndexIndirectCountMulti, "IT_DRAW_INDEX_INDIRECT_COUNT_MULTI", "draw");
        set(Op::DumpConstRamOffset, "IT_DUMP_CONST_RAM_OFFSET", "ce");
    info[Pm4MarkerNop] = {"IT_NOP", "nop_marker"};
    return info;
}

} // namespace

bool NotePm4Sample(std::uint32_t id, std::uint64_t ns) noexcept {
    if (id < Pm4Base) {
        return false;
    }
    const auto flags = id - Pm4Base;
    const auto opcode = flags & ~Pm4Retry;
    if (opcode >= samples.size()) {
        return false;
    }
    Sample& sample = samples[opcode];
    sample.ns.fetch_add(ns, std::memory_order_relaxed);
    if ((flags & Pm4Retry) == 0) {
        sample.completed.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

void ReportPm4(std::uint64_t frames) noexcept {
    if (frames == 0) {
        return;
    }
    static constexpr auto info = OpcodeTable();
    std::printf("Game VK direct CP opcode census: %llu frames, inclusive handler time\n",
                static_cast<unsigned long long>(frames));
    for (std::uint32_t opcode = 0; opcode < samples.size(); ++opcode) {
        Sample& sample = samples[opcode];
        const auto ns = sample.ns.exchange(0, std::memory_order_relaxed);
        const auto count = sample.completed.exchange(0, std::memory_order_relaxed);
        if (ns != 0 || count != 0) {
            const auto& row = info[opcode];
            const auto code = opcode == Pm4MarkerNop ? std::uint32_t(Op::Nop) : opcode;
            std::printf("Game VK direct CP opcode: %s 0x%02x %s %.3f packets/frame "
                        "%.6f ms/frame\n",
                        row.group, code, row.name ? row.name : "IT_UNKNOWN",
                        double(count) / double(frames), double(ns) / double(frames) / 1.0e6);
        }
    }
}

} // namespace BineVkProf
