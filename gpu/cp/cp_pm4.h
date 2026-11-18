// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport cp: the PM4 packet format of the PS4's command processor (GCN, CIK generation), as the
// translator's own code: headers, opcodes, register banks. Only hardware facts live here; what a
// packet does to the translator is the decoder's (cp_decoder.h).
#pragma once

#include <cstdint>

namespace BbCp {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

/// Type-3 opcodes (the IT_* numbers of the CIK command processor).
enum class Op : std::uint8_t {
    Nop = 0x10u,
    SetBase = 0x11u,
    ClearState = 0x12u,
    IndexBufferSize = 0x13u,
    DispatchDirect = 0x15u,
    DispatchIndirect = 0x16u,
    AtomicGds = 0x1Du,
    Atomic = 0x1Eu,
    OcclusionQuery = 0x1Fu,
    SetPredication = 0x20u,
    RegRmw = 0x21u,
    CondExec = 0x22u,
    PredExec = 0x23u,
    DrawIndirect = 0x24u,
    DrawIndexIndirect = 0x25u,
    IndexBase = 0x26u,
    DrawIndex2 = 0x27u,
    ContextControl = 0x28u,
    IndexType = 0x2Au,
    DrawIndirectMulti = 0x2Cu,
    DrawIndexAuto = 0x2Du,
    NumInstances = 0x2Fu,
    DrawIndexMultiAuto = 0x30u,
    IndirectBufferConst = 0x33u,
    StrmoutBufferUpdate = 0x34u,
    DrawIndexOffset2 = 0x35u,
    WriteData = 0x37u,
    DrawIndexIndirectMulti = 0x38u,
    MemSemaphore = 0x39u,
    WaitRegMem = 0x3Cu,
    IndirectBuffer = 0x3Fu,
    CopyData = 0x40u,
    CpDma = 0x41u,
    PfpSyncMe = 0x42u,
    SurfaceSync = 0x43u,
    CondWrite = 0x45u,
    EventWrite = 0x46u,
    EventWriteEop = 0x47u,
    EventWriteEos = 0x48u,
    ReleaseMem = 0x49u,
    PreambleCntl = 0x4Au,
    DmaData = 0x50u,
    ContextRegRmw = 0x51u,
    AcquireMem = 0x58u,
    Rewind = 0x59u,
    LoadShReg = 0x5Fu,
    LoadConfigReg = 0x60u,
    LoadContextReg = 0x61u,
    SetConfigReg = 0x68u,
    SetContextReg = 0x69u,
    SetContextRegIndirect = 0x73u,
    SetShReg = 0x76u,
    SetShRegOffset = 0x77u,
    SetQueueReg = 0x78u,
    SetUconfigReg = 0x79u,
    LoadConstRam = 0x80u,
    WriteConstRam = 0x81u,
    DumpConstRam = 0x83u,
    IncrementCeCounter = 0x84u,
    IncrementDeCounter = 0x85u,
    WaitOnCeCounter = 0x86u,
    WaitOnDeCounterDiff = 0x88u,
    GetLodStats = 0x8Eu,
    DrawIndexIndirectCountMulti = 0x9Du,
    DumpConstRamOffset = 0x9Eu,
};

/// The first dword of a packet.
struct Header {
    u32 raw;

    constexpr u32 Type() const {
        return raw >> 30;
    }
    /// Type 3: dwords after the header.
    constexpr u32 BodyWords() const {
        return ((raw >> 16) & 0x3FFF) + 1;
    }
    constexpr Op Opcode() const {
        return static_cast<Op>((raw >> 8) & 0xFF);
    }
    /// Type 3: runs only while the predicate holds (SET_PREDICATION).
    constexpr bool Predicated() const {
        return raw & 1;
    }
    /// Type 3: for the compute pipe (1) or graphics (0).
    constexpr bool ComputeShaderType() const {
        return (raw >> 1) & 1;
    }
    /// Type 0: the first register written, and how many.
    constexpr u32 Type0Base() const {
        return raw & 0xFFFF;
    }
};

/// Register banks: word indices of the register file (register byte address / 4).
namespace Bank {
inline constexpr u32 Config = 0x2000;
inline constexpr u32 Sh = 0x2C00;
inline constexpr u32 Context = 0xA000;
inline constexpr u32 Uconfig = 0xC000;
inline constexpr u32 End = 0xD000; ///< words in the register file
} // namespace Bank

/// Registers the draw packets write besides their own payload (word indices).
namespace Reg {
inline constexpr u32 CpStrmoutCntl = 0xC03F;  ///< CP_STRMOUT_CNTL (uconfig on CIK)
inline constexpr u32 VgtDmaBaseHi = 0xA1F9;   ///< VGT_DMA_BASE_HI (context)
inline constexpr u32 VgtDmaBase = 0xA1FA;     ///< VGT_DMA_BASE
inline constexpr u32 VgtDrawInitiator = 0xA1FC;
inline constexpr u32 VgtDmaMaxSize = 0xA29E;
inline constexpr u32 VgtDmaIndexType = 0xA29F;
inline constexpr u32 VgtNumIndices = 0xC24C;   ///< VGT_NUM_INDICES (uconfig)
inline constexpr u32 VgtNumInstances = 0xC24D; ///< VGT_NUM_INSTANCES (uconfig)
} // namespace Reg

/// EVENT_WRITE event types the decoder looks at.
namespace Event {
inline constexpr u32 SoVgtStreamoutFlush = 0x1F;
} // namespace Event

} // namespace BbCp
