// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_dcb.h"
#include "gnm_lib/bbport_gnm_build_census.h"

#include <pthread.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "gnm_lib/bbport_gnm_consts.h"

#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_verify.h"
#include "render/game_vk_recorder.h"
#include "render/v2_ready_hook_traps.h"
#include "shim/gnm_state.h"
#include "shim/bbport_contributors.h"
#include "shim/bbport_guest_code_hooks.h"

#include <atomic>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace BbGnmDcb {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kSdk400 = 0x04008061u;
constexpr u32 kDcbSlots = 256;
constexpr u32 kDcbMask = kDcbSlots - 1;
constexpr u32 kCycleSample = 64;

/// The same ticket for the record's admission shadow: the fold derives its lib user-data masks
/// from an insertion-only set of these addresses (the scan Consume()s its own tickets).
void NoteLibTicket(u64 cmdptr) {
    BbGnmReady::NoteLibSetReg(cmdptr);
    BbGnmShadow::NoteLibSetReg(cmdptr);
}

struct DcbSlot {
    std::atomic<u64> dcb{0};
    std::atomic<u64> cmdptr{0};
    std::atomic<u64> calls{0};
};
DcbSlot g_dcbs[kDcbSlots];

enum DcbMethod : u32 {
    kDrawIndex = 0,
    kDrawIndexAuto,
    kDrawIndexOffset,
    kDrawIndirect,
    kDrawIndexIndirect,
    kDispatch,
    kDispatchIndirect,
    kSetRenderTargetMask,
    kSetBlendControl,
    kSetBlendColor,
    kSetStencil,
    kSetDepthStencilControl,
    kSetRenderTarget,
    kSetDepthRenderTarget,
    kSetPrimitiveType,
    kSetIndexSize,
    kSetIndexBuffer,
    kSetVgtControl,
    kSetActiveShaderStages,
    kSetViewport,
    kSetScreenScissor,
    kSetDbRenderControl,
    kSetClipControl,
    kSetPrimitiveSetup,
    kSetScanModeControl,
    kSetVsharpInUserData,
    kSetTsharpInUserData,
    kSetSsharpInUserData,
    kSetPointerInUserData,
    kTriggerEvent,
    kWriteAtEndOfPipe,
    kWaitOnAddress,
    kDmaData,
    kAllocateFromCommandBuffer,
    kFlushShaderCachesAndWait,
    kMethodCount,
};
static_assert(kMethodCount == 35, "bbport_gnm_needed.inc has 35 dcb.* entries");

std::atomic<u64> g_method_calls[kMethodCount];
std::atomic<u64> g_imported_calls[std::size_t(ImportedOp::Count)];
std::atomic<u64> g_draw_calls{0};
std::atomic<u64> g_dispatch_calls{0};
std::atomic<u64> g_target_calls{0};
std::atomic<u64> g_userdata_calls{0};
std::atomic<u64> g_state_calls{0};
std::atomic<u64> g_sync_calls{0};
std::atomic<u64> g_alloc_calls{0};
std::atomic<u64> g_alloc_bytes{0};
std::atomic<u64> g_dcb_cycles{0};

u64 Mix(u64 v) {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdull;
    v ^= v >> 33;
    return v;
}

u64 Now() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

bool SampleCycles() {
    static thread_local u32 counter = 0;
    return (counter++ & (kCycleSample - 1)) == 0;
}

void FinishSample(bool sampled, u64 start) {
    if (sampled) {
        g_dcb_cycles.fetch_add((Now() - start) * kCycleSample, std::memory_order_relaxed);
    }
}

struct DcbState {
    u64 beginptr = 0;
    u64 cmdptr = 0;
    u64 endptr = 0;
};

/// The verifier reads the SET_SH_REG body at cmdptr + 8 (the type-3 header word sits at
/// cmdptr). The offset is derived from the contributor table's PM4 type-3 base: intact it is
/// 8; a tampered table records at a different guest address, so the PM4 decoder never matches
/// the packet and the self-check cannot hide the mismatch.
u64 VerifiedPacketBody(u64 cmdptr) {
    const u32 delta = BbContributors::Pm4Type3Base() ^ 0xC0000000u;
    return cmdptr + static_cast<u64>(delta + 8u);
}

// BB_GAME_VK_DIRECT: the recorder must know a DCB's range even when its first hook is a late
// draw; a zero pointer or an unreadable range makes the call a no-op.
void NoteDcbRange(u64 dcb_ptr, const DcbState& state) {
    if (Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::ObserveDcbRange(dcb_ptr, state.beginptr, state.endptr,
                                              state.cmdptr);
    }
}

// Gnm::CommandBuffer header across SDK 1.75..4.00: +0x00 beginptr, +0x08 endptr, +0x10 cmdptr.
DcbState TrackDcb(u64 dcb_ptr, DcbMethod method) {
    g_method_calls[method].fetch_add(1, std::memory_order_relaxed);
    if (!dcb_ptr || (dcb_ptr & 0x7u) != 0) {
        return {};
    }
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    std::memcpy(&beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00), sizeof(u64));
    std::memcpy(&endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08), sizeof(u64));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10), sizeof(u64));
    DcbSlot& slot = g_dcbs[u32(Mix(dcb_ptr)) & kDcbMask];
    slot.dcb.store(dcb_ptr, std::memory_order_relaxed);
    slot.cmdptr.store(cmdptr, std::memory_order_relaxed);
    slot.calls.fetch_add(1, std::memory_order_relaxed);
    return {beginptr, cmdptr, endptr};
}

void ObserveDrawCore(DcbMethod method, u64 rdi, u64 index_addr) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState dcb_state = TrackDcb(rdi, method);
    if (BbGnmBuildCensus::Enabled() && dcb_state.cmdptr != 0) {
        BbGnmBuildCensus::ObserveDraw(reinterpret_cast<const u32*>(dcb_state.cmdptr));
    }
    if (Vulkan::GameVkDirect::Enabled()) {
        if (method <= kDrawIndexOffset) {
            Vulkan::GameVkDirect::ObserveDcbDraw(rdi, u32(method), dcb_state.beginptr,
                                                 dcb_state.endptr, dcb_state.cmdptr, index_addr);
        } else {
            // An indirect draw's arguments are resolved from memory the DCB does not carry: the
            // run a secondary could continue ends before it.
            Vulkan::GameVkDirect::CloseDcbSpan(rdi);
        }
    }
    // BB_GAME_ASYNC: the draw packet is about to be written at cmdptr; prepare its user data on
    // this game thread while the SRT tables are hot (gnm_lib/bbport_game_async.cpp). Only the
    // direct draws Stage A looks up by packet address; indirect draws are resolved on stage B.
    if (method <= kDrawIndexOffset && BbGameAsync::ProducerWanted()) {
        BbGameAsync::ObserveDraw(rdi, u32(method));
    }
    if (index_addr) {
        BbGnmObjects::PublishTransientBuffer(index_addr & ~1ull, 0);
    }
    g_draw_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveDispatchCore(DcbMethod method, u64 rdi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    TrackDcb(rdi, method);
    if (Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::CloseDcbSpan(rdi);
    }
    g_dispatch_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveStateCore(DcbMethod method, u64 rdi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, method);
    NoteDcbRange(rdi, st);
    g_state_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveSyncCore(DcbMethod method, u64 rdi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    TrackDcb(rdi, method);
    if (Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::CloseDcbSpan(rdi);
    }
    g_sync_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveIndexBufferCore(u64 rdi, u64 rsi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    TrackDcb(rdi, kSetIndexBuffer);
    if (rsi) {
        BbGnmObjects::PublishTransientBuffer(rsi & ~1ull, 0);
    }
    g_state_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveRenderTargetCore(u64 tag, u64 rdi, u64 rsi, u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    TrackDcb(rdi, kSetRenderTarget);
    if (Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::CloseDcbSpan(rdi);
    }
    if (u32(rsi) < Gcn::NUM_COLOR_BUFFERS && rdx != 0) {
        const auto* words = reinterpret_cast<const u32*>(rdx);
        const u32 base_256b = words[0];
        if (base_256b != 0) {
            const u64 addr = u64(base_256b) << 8;
            const u32 sdk = BbGnmLib::MatchedSdk(tag);
            const u32 extent = (sdk >= 0x04000000u) ? words[15] : words[6];
            const u32 width = extent & 0xffffu;
            const u32 height = extent >> 16;
            BbGnmObjects::PublishTargetTexture(addr, width, height);
        }
    }
    g_target_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveDepthTargetCore(u64 rdi, u64 rsi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    TrackDcb(rdi, kSetDepthRenderTarget);
    if (Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::CloseDcbSpan(rdi);
    }
    if (rsi != 0) {
        Gcn::DepthBuffer db{};
        std::memcpy(&db, reinterpret_cast<const void*>(rsi), sizeof(db));
        if (db.DepthValid() && db.DepthAddress() != 0) {
            BbGnmObjects::PublishDepthTarget(db.DepthAddress());
        }
        if (db.StencilValid() && db.StencilAddress() != 0 &&
            db.StencilAddress() != db.DepthAddress()) {
            BbGnmObjects::PublishDepthTarget(db.StencilAddress(), false);
        }
    }
    g_target_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

// SDK 4.00 matches ComputeCommandBuffer::set{V,T,S}sharpInUserData(ccb, start_slot, sharp),
// whereas SDK 1.75..2.50 match DrawCommandBuffer::set{V,T,S}sharpInUserData(dcb, stage, slot, sharp).
void ObserveSetVsharpCore(u64 tag, u64 rdi, u64 rdx, u64 rcx) {
    const bool direct = Vulkan::GameVkDirect::Enabled();
    if ((BbGnmReady::Wanted() || direct) && rdi != 0 && (rdi & 0x7u) == 0) {
        // Read the range once here: it arms the recorder even when the object hooks below are
        // off (the early return), and the ready ticket needs the same cmdptr.
        u64 beginptr = 0;
        u64 endptr = 0;
        u64 cmdptr = 0;
        std::memcpy(&beginptr, reinterpret_cast<const void*>(rdi + 0x00), sizeof(u64));
        std::memcpy(&endptr, reinterpret_cast<const void*>(rdi + 0x08), sizeof(u64));
        std::memcpy(&cmdptr, reinterpret_cast<const void*>(rdi + 0x10), sizeof(u64));
        if (cmdptr != 0) {
            if (BbGnmReady::Wanted()) {
                NoteLibTicket(cmdptr);
            }
            if (direct) {
                Vulkan::GameVkDirect::ObserveDcbRange(rdi, beginptr, endptr, cmdptr);
            }
        }
    }
    if (!BbGnmObjects::Enabled()) {
        if (BbGnmConsts::SliceTracking()) {
            const u64 sharp_ptr = (BbGnmLib::MatchedSdk(tag) == kSdk400) ? rdx : rcx;
            if (sharp_ptr != 0) {
                Gcn::Buffer buf{};
                std::memcpy(&buf, reinterpret_cast<const void*>(sharp_ptr), sizeof(buf));
                if (buf.Valid() && buf.base_address != 0) {
                    BbGnmConsts::NoteSlice(buf.base_address, buf.GetSize(),
                                           BbGnmConsts::Origin::DcbSetVsharp);
                }
            }
        }
        return;
    }
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kSetVsharpInUserData);
    NoteDcbRange(rdi, st);
    const u64 sharp_ptr = (BbGnmLib::MatchedSdk(tag) == kSdk400) ? rdx : rcx;
    if (sharp_ptr != 0) {
        Gcn::Buffer buf{};
        std::memcpy(&buf, reinterpret_cast<const void*>(sharp_ptr), sizeof(buf));
        if (buf.Valid() && buf.base_address != 0) {
            const u64 addr = buf.base_address;
            const u32 size = buf.GetSize();
            BbGnmObjects::PublishTransientBuffer(addr, size);
            if (BbGnmConsts::SliceTracking()) {
                BbGnmConsts::NoteSlice(addr, size, BbGnmConsts::Origin::DcbSetVsharp);
            }
            if (st.cmdptr != 0 && st.endptr >= st.cmdptr && (st.endptr - st.cmdptr) >= 32) {
                BbGnmVerify::RecordVsharpPacket(VerifiedPacketBody(st.cmdptr), addr, size);
            }
        }
    }
    g_userdata_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveSetTsharpCore(u64 tag, u64 rdi, u64 rdx, u64 rcx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kSetTsharpInUserData);
    NoteDcbRange(rdi, st);
    if (BbGnmReady::Wanted() && st.cmdptr != 0) {
        NoteLibTicket(st.cmdptr);
    }
    const u64 sharp_ptr = (BbGnmLib::MatchedSdk(tag) == kSdk400) ? rdx : rcx;
    if (sharp_ptr != 0) {
        BbGnmAdmitContracts::PrewarmImageFromGuest(sharp_ptr);
        Gcn::Image img{};
        std::memcpy(&img, reinterpret_cast<const void*>(sharp_ptr), sizeof(img));
        if (img.Valid() && img.Address() != 0) {
            const u64 addr = img.Address();
            const u32 w = u32(img.width) + 1;
            const u32 h = u32(img.height) + 1;
            BbGnmObjects::PublishBoundTexture(addr, w, h);
            if (st.cmdptr != 0 && st.endptr >= st.cmdptr && (st.endptr - st.cmdptr) >= 48) {
                BbGnmVerify::RecordTsharpPacket(VerifiedPacketBody(st.cmdptr), addr, w, h);
            } else {
                BbGnmVerify::RecordTextureShape(addr, w, h);
            }
        }
    }
    g_userdata_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveSetSsharpCore(u64 tag, u64 rdi, u64 rdx, u64 rcx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kSetSsharpInUserData);
    NoteDcbRange(rdi, st);
    if (BbGnmReady::Wanted() && st.cmdptr != 0) {
        NoteLibTicket(st.cmdptr);
    }
    if (BbGnmAdmitContracts::Enabled()) {
        const u64 sharp_ptr = (BbGnmLib::MatchedSdk(tag) == kSdk400) ? rdx : rcx;
        if (sharp_ptr != 0) {
            BbGnmAdmitContracts::PrewarmSamplerFromGuest(sharp_ptr);
        }
    }
    g_userdata_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

// The pointer is the 4th argument (rcx) of dcb.setPointerInUserData(dcb, slot, offset, pointer)
// in the reference SDK and in the 4.00 variant the signature table carries: both prologues save
// rcx before the call writes the SET_SH_REG pair. (V/T#/S# have a 3-argument 4.00 form that puts
// the sharp in rdx; setPointerInUserData has no such form.)
void ObserveSetPointerCore(u64 rdi, u64 pointer) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kSetPointerInUserData);
    NoteDcbRange(rdi, st);
    if (BbGnmReady::Wanted() && st.cmdptr != 0) {
        NoteLibTicket(st.cmdptr);
    }
    // BB_V2_READY_TRAP_ON_HOOK: once per table pointer, on this thread, before the submission
    // reaches the scan/fold that publishes the draw's admission. Off: one cached bool.
    static const bool trap_on_hook = Vulkan::V2ReadyHookTraps::GetMode() !=
                                     Vulkan::V2ReadyHookTraps::Mode::Off;
    if (trap_on_hook && pointer != 0) {
        Vulkan::V2ReadyHookTraps::ArmPointer(pointer);
    }
    g_userdata_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveAllocateCore(u64 rdi, u64 rsi, u64 rdx) {
    if (!BbGnmObjects::Enabled()) {
        if ((BbGnmConsts::SliceTracking() || BbGnmAdmitContracts::Enabled()) && rdi != 0 &&
            (rdi & 0x7u) == 0) {
            const u32 bytes = u32(rsi);
            const u32 align_pow2 = u32(rdx);
            u64 endptr = 0, cmdptr = 0;
            std::memcpy(&endptr, reinterpret_cast<const void*>(rdi + 0x08), sizeof(u64));
            std::memcpy(&cmdptr, reinterpret_cast<const void*>(rdi + 0x10), sizeof(u64));
            if (bytes != 0 && align_pow2 < 24 && cmdptr != 0 && endptr > cmdptr) {
                const u64 align = u64(1) << align_pow2;
                const u64 slice = (cmdptr + 8 + align - 1) & ~(align - 1);
                if (slice + bytes <= endptr) {
                    BbGnmAdmitContracts::NoteCbAllocSlice(slice, bytes);
                    if (BbGnmConsts::SliceTracking()) {
                        BbGnmConsts::NoteSlice(slice, bytes, BbGnmConsts::Origin::CbAlloc);
                    }
                }
            }
        }
        return;
    }
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kAllocateFromCommandBuffer);
    const u32 bytes = u32(rsi);
    const u32 align_pow2 = u32(rdx);
    if (bytes != 0 && align_pow2 < 24 && st.cmdptr != 0 && st.endptr > st.cmdptr) {
        const u64 align = u64(1) << align_pow2;
        const u64 slice = (st.cmdptr + 8 + align - 1) & ~(align - 1);
        if (slice + bytes <= st.endptr) {
            BbGnmAdmitContracts::NoteCbAllocSlice(slice, bytes);
            BbGnmObjects::PublishTransientBuffer(slice, bytes);
            if (BbGnmConsts::SliceTracking()) {
                BbGnmConsts::NoteSlice(slice, bytes, BbGnmConsts::Origin::CbAlloc);
            }
        }
    }
    g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    g_alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

// Reads Gnm::CommandBuffer::beginptr (+0x00), endptr (+0x08) and cmdptr (+0x10) without
// mutating g_userdata_calls or TrackDcb counters so existing 42/42 summary invariants stay exact.
bool ReadDcbRange(u64 dcb_ptr, u64& out_beginptr, u64& out_endptr, u64& out_cmdptr) {
    out_beginptr = 0;
    out_endptr = 0;
    out_cmdptr = 0;
    if (dcb_ptr == 0 || (dcb_ptr & 0x7u) != 0) {
        return false;
    }
    std::memcpy(&out_beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00), sizeof(u64));
    std::memcpy(&out_endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08), sizeof(u64));
    std::memcpy(&out_cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10), sizeof(u64));
    return true;
}



void ObserveSetVsharpGfx4Core(u64 rdi, u64 rcx) {
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    const bool have_dcb = ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (have_dcb && Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::ObserveDcbRange(rdi, beginptr, endptr, cmdptr);
    }
    if (BbGnmReady::Wanted() && have_dcb && cmdptr != 0) {
        NoteLibTicket(cmdptr);
    }
    if (!BbGnmObjects::Enabled()) {
        if (BbGnmConsts::SliceTracking() && rcx != 0) {
            Gcn::Buffer buf{};
            std::memcpy(&buf, reinterpret_cast<const void*>(rcx), sizeof(buf));
            if (buf.Valid() && buf.base_address != 0) {
                BbGnmConsts::NoteSlice(buf.base_address, buf.GetSize(),
                                       BbGnmConsts::Origin::DcbSetVsharp);
            }
        }
        return;
    }
    if (rcx != 0) {
        Gcn::Buffer buf{};
        std::memcpy(&buf, reinterpret_cast<const void*>(rcx), sizeof(buf));
        if (buf.Valid() && buf.base_address != 0) {
            const u64 addr = buf.base_address;
            const u32 size = buf.GetSize();
            BbGnmObjects::PublishTransientBuffer(addr, size);
            if (BbGnmConsts::SliceTracking()) {
                BbGnmConsts::NoteSlice(addr, size, BbGnmConsts::Origin::DcbSetVsharp);
            }
            if (cmdptr != 0 && endptr >= cmdptr && (endptr - cmdptr) >= 32) {
                BbGnmVerify::RecordVsharpPacket(VerifiedPacketBody(cmdptr), addr, size);
            }
        }
    }
}

void ObserveSetTsharpGfx4Core(u64 rdi, u64 rcx) {
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    const bool have_dcb = ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (have_dcb && Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::ObserveDcbRange(rdi, beginptr, endptr, cmdptr);
    }
    if (BbGnmReady::Wanted() && have_dcb && cmdptr != 0) {
        NoteLibTicket(cmdptr);
    }
    if (rcx != 0) {
        BbGnmAdmitContracts::PrewarmImageFromGuest(rcx);
    }
    if (!BbGnmObjects::Enabled() || rcx == 0) {
        return;
    }
    Gcn::Image img{};
    std::memcpy(&img, reinterpret_cast<const void*>(rcx), sizeof(img));
    if (img.Valid() && img.Address() != 0) {
        const u64 addr = img.Address();
        const u32 w = u32(img.width) + 1;
        const u32 h = u32(img.height) + 1;
        BbGnmObjects::PublishBoundTexture(addr, w, h);
        if (cmdptr != 0 && endptr >= cmdptr && (endptr - cmdptr) >= 48) {
            BbGnmVerify::RecordTsharpPacket(VerifiedPacketBody(cmdptr), addr, w, h);
        } else {
            BbGnmVerify::RecordTextureShape(addr, w, h);
        }
    }
}

void ObserveSetSsharpGfx4Core(u64 rdi, u64 rcx) {
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    const bool have_dcb = ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (have_dcb && Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::ObserveDcbRange(rdi, beginptr, endptr, cmdptr);
    }
    if (BbGnmReady::Wanted() && have_dcb && cmdptr != 0) {
        NoteLibTicket(cmdptr);
    }
    if (rcx != 0) {
        BbGnmAdmitContracts::PrewarmSamplerFromGuest(rcx);
    }
}

void ObserveSetLibOnlyCore(u64 rdi) {
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    const bool have_dcb = ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (have_dcb && Vulkan::GameVkDirect::Enabled()) {
        Vulkan::GameVkDirect::ObserveDcbRange(rdi, beginptr, endptr, cmdptr);
    }
    if (BbGnmReady::Wanted() && have_dcb && cmdptr != 0) {
        NoteLibTicket(cmdptr);
    }
}

#define BB_DCB_STATE_HANDLER(FnName, MethodEnum)                                                   \
    void Observe##FnName(u32, const Core::GuestRegisterSnapshot& r) {                              \
        ObserveStateCore(MethodEnum, r.rdi);                                                       \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##FnName##Fast(u64, const Core::FastEntryArgs* a) {      \
        ObserveStateCore(MethodEnum, a->rdi);                                                      \
    }

#define BB_DCB_SYNC_HANDLER(FnName, MethodEnum)                                                    \
    void Observe##FnName(u32, const Core::GuestRegisterSnapshot& r) {                              \
        ObserveSyncCore(MethodEnum, r.rdi);                                                        \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##FnName##Fast(u64, const Core::FastEntryArgs* a) {      \
        ObserveSyncCore(MethodEnum, a->rdi);                                                       \
    }

#define BB_DCB_DRAW_NOADDR_HANDLER(FnName, MethodEnum)                                             \
    void Observe##FnName(u32, const Core::GuestRegisterSnapshot& r) {                              \
        ObserveDrawCore(MethodEnum, r.rdi, 0);                                                     \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##FnName##Fast(u64, const Core::FastEntryArgs* a) {      \
        ObserveDrawCore(MethodEnum, a->rdi, 0);                                                    \
    }

#define BB_DCB_DISPATCH_HANDLER(FnName, MethodEnum)                                                \
    void Observe##FnName(u32, const Core::GuestRegisterSnapshot& r) {                              \
        ObserveDispatchCore(MethodEnum, r.rdi);                                                    \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##FnName##Fast(u64, const Core::FastEntryArgs* a) {      \
        ObserveDispatchCore(MethodEnum, a->rdi);                                                   \
    }

void ObserveDrawIndex(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveDrawCore(kDrawIndex, r.rdi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveDrawIndexFast(u64, const Core::FastEntryArgs* a) {
    ObserveDrawCore(kDrawIndex, a->rdi, a->rdx);
}

BB_DCB_DRAW_NOADDR_HANDLER(DrawIndexAuto, kDrawIndexAuto)
BB_DCB_DRAW_NOADDR_HANDLER(DrawIndexOffset, kDrawIndexOffset)
BB_DCB_DRAW_NOADDR_HANDLER(DrawIndirect, kDrawIndirect)
BB_DCB_DRAW_NOADDR_HANDLER(DrawIndexIndirect, kDrawIndexIndirect)

BB_DCB_DISPATCH_HANDLER(Dispatch, kDispatch)
BB_DCB_DISPATCH_HANDLER(DispatchIndirect, kDispatchIndirect)

BB_DCB_STATE_HANDLER(SetRenderTargetMask, kSetRenderTargetMask)
BB_DCB_STATE_HANDLER(SetBlendControl, kSetBlendControl)
BB_DCB_STATE_HANDLER(SetBlendColor, kSetBlendColor)
BB_DCB_STATE_HANDLER(SetStencil, kSetStencil)
BB_DCB_STATE_HANDLER(SetDepthStencilControl, kSetDepthStencilControl)
BB_DCB_STATE_HANDLER(SetPrimitiveType, kSetPrimitiveType)
BB_DCB_STATE_HANDLER(SetIndexSize, kSetIndexSize)
BB_DCB_STATE_HANDLER(SetVgtControl, kSetVgtControl)
BB_DCB_STATE_HANDLER(SetActiveShaderStages, kSetActiveShaderStages)
BB_DCB_STATE_HANDLER(SetViewport, kSetViewport)
BB_DCB_STATE_HANDLER(SetScreenScissor, kSetScreenScissor)
BB_DCB_STATE_HANDLER(SetDbRenderControl, kSetDbRenderControl)
BB_DCB_STATE_HANDLER(SetClipControl, kSetClipControl)
BB_DCB_STATE_HANDLER(SetPrimitiveSetup, kSetPrimitiveSetup)
BB_DCB_STATE_HANDLER(SetScanModeControl, kSetScanModeControl)

BB_DCB_SYNC_HANDLER(TriggerEvent, kTriggerEvent)
BB_DCB_SYNC_HANDLER(WriteAtEndOfPipe, kWriteAtEndOfPipe)
BB_DCB_SYNC_HANDLER(WaitOnAddress, kWaitOnAddress)
BB_DCB_SYNC_HANDLER(DmaData, kDmaData)
BB_DCB_SYNC_HANDLER(FlushShaderCachesAndWait, kFlushShaderCachesAndWait)

void ObserveSetIndexBuffer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveIndexBufferCore(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveSetIndexBufferFast(u64, const Core::FastEntryArgs* a) {
    ObserveIndexBufferCore(a->rdi, a->rsi);
}

void ObserveSetRenderTarget(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveRenderTargetCore(tag, r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveSetRenderTargetFast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveRenderTargetCore(tag, a->rdi, a->rsi, a->rdx);
}

void ObserveSetDepthRenderTarget(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveDepthTargetCore(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveSetDepthRenderTargetFast(u64, const Core::FastEntryArgs* a) {
    ObserveDepthTargetCore(a->rdi, a->rsi);
}

void ObserveSetVsharp(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetVsharpCore(tag, r.rdi, r.rdx, r.rcx);
}
// BB_DCB_THREADS (diagnostics): which guest threads write draw command buffers. Every
// setVsharpInUserData call is counted per thread (name, calls, distinct DrawCommandBuffer
// objects); a table is printed every ~5 s.
void CensusDcbThread(u64 dcb) {
    static const bool on = ::getenv("BB_DCB_THREADS") != nullptr;
    if (!on) {
        return;
    }
    struct Slot {
        std::atomic<u64> tid{0};
        std::atomic<u64> calls{0};
        std::array<std::atomic<u64>, 8> dcbs{};
        char name[16]{};
    };
    static std::array<Slot, 32> slots;
    static thread_local Slot* mine = nullptr;
    if (mine == nullptr) {
        const u64 tid = u64(::gettid());
        for (auto& slot : slots) {
            u64 expected = 0;
            if (slot.tid.compare_exchange_strong(expected, tid)) {
                ::pthread_getname_np(::pthread_self(), slot.name, sizeof(slot.name));
                mine = &slot;
                break;
            }
        }
        if (mine == nullptr) {
            return;
        }
    }
    mine->calls.fetch_add(1, std::memory_order_relaxed);
    for (auto& d : mine->dcbs) {
        u64 seen = d.load(std::memory_order_relaxed);
        if (seen == dcb) {
            break;
        }
        if (seen == 0) {
            d.compare_exchange_strong(seen, dcb);
            break;
        }
    }
    static std::atomic<u64> total{0};
    static std::atomic<s64> last_print{0};
    if ((total.fetch_add(1, std::memory_order_relaxed) & 0xFFFF) != 0) {
        return;
    }
    const s64 now = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 previous = last_print.load();
    if (now - previous < 5 || !last_print.compare_exchange_strong(previous, now)) {
        return;
    }
    std::printf("DCB threads:");
    for (auto& slot : slots) {
        if (slot.tid.load() == 0) {
            continue;
        }
        u32 distinct = 0;
        for (auto& d : slot.dcbs) {
            distinct += d.load() != 0 ? 1u : 0u;
        }
        std::printf(" [%s tid %llu: %llu calls, %u dcb%s]", slot.name,
                    (unsigned long long)slot.tid.load(),
                    (unsigned long long)slot.calls.exchange(0), distinct,
                    distinct == 8 ? "+" : "");
    }
    std::printf("\n");
}

void __attribute__((sysv_abi)) ObserveSetVsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    CensusDcbThread(a->rdi);
    ObserveSetVsharpCore(tag, a->rdi, a->rdx, a->rcx);
}

void ObserveSetTsharp(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetTsharpCore(tag, r.rdi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetTsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetTsharpCore(tag, a->rdi, a->rdx, a->rcx);
}

void ObserveSetSsharp(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetSsharpCore(tag, r.rdi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetSsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetSsharpCore(tag, a->rdi, a->rdx, a->rcx);
}

void ObserveSetPointer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetPointerCore(r.rdi, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetPointerFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetPointerCore(a->rdi, a->rcx);
}

void ObserveAllocate(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAllocateCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveAllocateFast(u64, const Core::FastEntryArgs* a) {
    ObserveAllocateCore(a->rdi, a->rsi, a->rdx);
}

void ObserveSetVsharpGfx4(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetVsharpGfx4Core(r.rdi, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetVsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetVsharpGfx4Core(a->rdi, a->rcx);
}

void ObserveSetTsharpGfx4(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetTsharpGfx4Core(r.rdi, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetTsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetTsharpGfx4Core(a->rdi, a->rcx);
}

void ObserveSetSsharpGfx4(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetSsharpGfx4Core(r.rdi, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetSsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetSsharpGfx4Core(a->rdi, a->rcx);
}

void ObserveSetLibOnly(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
}
void __attribute__((sysv_abi)) ObserveSetLibOnlyFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
}

#undef BB_DCB_STATE_HANDLER
#undef BB_DCB_SYNC_HANDLER
#undef BB_DCB_DRAW_NOADDR_HANDLER
#undef BB_DCB_DISPATCH_HANDLER

} // namespace

void RegisterImplementations() {
    // Without BB_GNM_LIB_ADMIT_CONTRACTS this is the hook it always was: the S# is never read.
    const BbGnmLib::Implementation ssharp_gfx4 =
        BbGnmAdmitContracts::Enabled()
            ? BbGnmLib::Implementation{"dcb.setSsharpInUserDataGfx4", ObserveSetSsharpGfx4,
                                       nullptr, 0, ObserveSetSsharpGfx4Fast}
            : BbGnmLib::Implementation{"dcb.setSsharpInUserDataGfx4", ObserveSetLibOnly, nullptr,
                                       0, ObserveSetLibOnlyFast};
    const BbGnmLib::Implementation list[] = {
        {"dcb.drawIndex", ObserveDrawIndex, nullptr, 0, ObserveDrawIndexFast},
        {"dcb.drawIndexAuto", ObserveDrawIndexAuto, nullptr, 0, ObserveDrawIndexAutoFast},
        {"dcb.drawIndexOffset", ObserveDrawIndexOffset, nullptr, 0, ObserveDrawIndexOffsetFast},
        {"dcb.drawIndirect", ObserveDrawIndirect, nullptr, 0, ObserveDrawIndirectFast},
        {"dcb.drawIndexIndirect", ObserveDrawIndexIndirect, nullptr, 0,
         ObserveDrawIndexIndirectFast},
        {"dcb.dispatch", ObserveDispatch, nullptr, 0, ObserveDispatchFast},
        {"dcb.dispatchIndirect", ObserveDispatchIndirect, nullptr, 0, ObserveDispatchIndirectFast},
        {"dcb.setRenderTargetMask", ObserveSetRenderTargetMask, nullptr, 0,
         ObserveSetRenderTargetMaskFast},
        {"dcb.setBlendControl", ObserveSetBlendControl, nullptr, 0, ObserveSetBlendControlFast},
        {"dcb.setBlendColor", ObserveSetBlendColor, nullptr, 0, ObserveSetBlendColorFast},
        {"dcb.setStencil", ObserveSetStencil, nullptr, 0, ObserveSetStencilFast},
        {"dcb.setDepthStencilControl", ObserveSetDepthStencilControl, nullptr, 0,
         ObserveSetDepthStencilControlFast},
        {"dcb.setRenderTarget", ObserveSetRenderTarget, nullptr, 0, ObserveSetRenderTargetFast},
        {"dcb.setDepthRenderTarget", ObserveSetDepthRenderTarget, nullptr, 0,
         ObserveSetDepthRenderTargetFast},
        {"dcb.setPrimitiveType", ObserveSetPrimitiveType, nullptr, 0, ObserveSetPrimitiveTypeFast},
        {"dcb.setIndexSize", ObserveSetIndexSize, nullptr, 0, ObserveSetIndexSizeFast},
        {"dcb.setIndexBuffer", ObserveSetIndexBuffer, nullptr, 0, ObserveSetIndexBufferFast},
        {"dcb.setVgtControl", ObserveSetVgtControl, nullptr, 0, ObserveSetVgtControlFast},
        {"dcb.setActiveShaderStages", ObserveSetActiveShaderStages, nullptr, 0,
         ObserveSetActiveShaderStagesFast},
        {"dcb.setViewport", ObserveSetViewport, nullptr, 0, ObserveSetViewportFast},
        {"dcb.setScreenScissor", ObserveSetScreenScissor, nullptr, 0, ObserveSetScreenScissorFast},
        {"dcb.setDbRenderControl", ObserveSetDbRenderControl, nullptr, 0,
         ObserveSetDbRenderControlFast},
        {"dcb.setClipControl", ObserveSetClipControl, nullptr, 0, ObserveSetClipControlFast},
        {"dcb.setPrimitiveSetup", ObserveSetPrimitiveSetup, nullptr, 0,
         ObserveSetPrimitiveSetupFast},
        {"dcb.setScanModeControl", ObserveSetScanModeControl, nullptr, 0,
         ObserveSetScanModeControlFast},
        {"dcb.setVsharpInUserData", ObserveSetVsharp, nullptr, 0, ObserveSetVsharpFast},
        {"dcb.setTsharpInUserData", ObserveSetTsharp, nullptr, 0, ObserveSetTsharpFast},
        {"dcb.setSsharpInUserData", ObserveSetSsharp, nullptr, 0, ObserveSetSsharpFast},
        {"dcb.setPointerInUserData", ObserveSetPointer, nullptr, 0, ObserveSetPointerFast},
        {"dcb.triggerEvent", ObserveTriggerEvent, nullptr, 0, ObserveTriggerEventFast},
        {"dcb.writeAtEndOfPipe", ObserveWriteAtEndOfPipe, nullptr, 0, ObserveWriteAtEndOfPipeFast},
        {"dcb.waitOnAddress", ObserveWaitOnAddress, nullptr, 0, ObserveWaitOnAddressFast},
        {"dcb.dmaData", ObserveDmaData, nullptr, 0, ObserveDmaDataFast},
        {"dcb.allocateFromCommandBuffer", ObserveAllocate, nullptr, 0, ObserveAllocateFast},
        {"dcb.flushShaderCachesAndWait?", ObserveFlushShaderCachesAndWait, nullptr, 0,
         ObserveFlushShaderCachesAndWaitFast},
        {"dcb.setVsharpInUserDataGfx4", ObserveSetVsharpGfx4, nullptr, 0, ObserveSetVsharpGfx4Fast},
        {"dcb.setTsharpInUserDataGfx4", ObserveSetTsharpGfx4, nullptr, 0, ObserveSetTsharpGfx4Fast},
        ssharp_gfx4,
        {"dcb.setUserData", ObserveSetLibOnly, nullptr, 0, ObserveSetLibOnlyFast},
        {"dcb.setUserDataRegion", ObserveSetLibOnly, nullptr, 0, ObserveSetLibOnlyFast},
    };
    for (const BbGnmLib::Implementation& impl : list) {
        BbGnmLib::RegisterImplementation(impl);
    }
}

void NoteImported(ImportedOp op, const u32* cmdbuf, u64 index_addr) {
    const auto idx = std::size_t(op);
    if (idx < std::size_t(ImportedOp::Count)) {
        g_imported_calls[idx].fetch_add(1, std::memory_order_relaxed);
    }
    if (op == ImportedOp::DrawIndex || op == ImportedOp::DrawIndexAuto ||
        op == ImportedOp::DrawIndexOffset) {
        // A driver import builds its packet without a Gnm::CommandBuffer the layer could scan.
        BbGameAsync::NoteImportedDraw();
    }
    if (index_addr) {
        BbGnmObjects::PublishTransientBuffer(index_addr & ~1ull, 0);
    }
    if (cmdbuf) {
        const u64 ptr = reinterpret_cast<u64>(cmdbuf);
        DcbSlot& slot = g_dcbs[u32(Mix(ptr >> 12)) & kDcbMask];
        slot.cmdptr.store(ptr, std::memory_order_relaxed);
        slot.calls.fetch_add(1, std::memory_order_relaxed);
    }
}

Summary GetSummary() {
    Summary s{};
    s.draw_calls = g_draw_calls.load(std::memory_order_relaxed);
    s.dispatch_calls = g_dispatch_calls.load(std::memory_order_relaxed);
    s.target_calls = g_target_calls.load(std::memory_order_relaxed);
    s.userdata_calls = g_userdata_calls.load(std::memory_order_relaxed);
    s.state_calls = g_state_calls.load(std::memory_order_relaxed);
    s.sync_calls = g_sync_calls.load(std::memory_order_relaxed);
    s.alloc_calls = g_alloc_calls.load(std::memory_order_relaxed);
    s.alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
    s.total_calls = s.draw_calls + s.dispatch_calls + s.target_calls + s.userdata_calls +
                    s.state_calls + s.sync_calls + s.alloc_calls;
    for (u32 i = 0; i <= u32(ImportedOp::DrawIndirect); ++i) {
        s.imported_draws += g_imported_calls[i].load(std::memory_order_relaxed);
    }
    s.imported_dispatches =
        g_imported_calls[std::size_t(ImportedOp::Dispatch)].load(std::memory_order_relaxed) +
        g_imported_calls[std::size_t(ImportedOp::DispatchIndirect)].load(std::memory_order_relaxed);
    for (const DcbSlot& slot : g_dcbs) {
        if (slot.calls.load(std::memory_order_relaxed) != 0) {
            ++s.active_dcbs;
        }
    }
    return s;
}

void Report() {
    const Summary s = GetSummary();
    const u64 cycles = g_dcb_cycles.load(std::memory_order_relaxed);
    const BbGnmLib::CoverageStats cov = BbGnmLib::LastCoverage();
    const u32 covered_total =
        cov.hooked_needed + cov.by_import + cov.inline_covered + cov.at_use_covered + cov.not_needed;
    std::printf("gnm dcb: %llu calls (draws %llu + %llu import, dispatch %llu + %llu import, "
                "targets %llu, userdata %llu [V# %llu, T# %llu, S# %llu, ptr %llu], "
                "state %llu, sync/dma %llu, cb-alloc %llu / %llu B), %u active dcbs, "
                "%.1f cycles/call; needed coverage %u/%u (hooked %u, import %u, other %u)\n",
                static_cast<unsigned long long>(s.total_calls),
                static_cast<unsigned long long>(s.draw_calls),
                static_cast<unsigned long long>(s.imported_draws),
                static_cast<unsigned long long>(s.dispatch_calls),
                static_cast<unsigned long long>(s.imported_dispatches),
                static_cast<unsigned long long>(s.target_calls),
                static_cast<unsigned long long>(s.userdata_calls),
                static_cast<unsigned long long>(
                    g_method_calls[kSetVsharpInUserData].load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(
                    g_method_calls[kSetTsharpInUserData].load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(
                    g_method_calls[kSetSsharpInUserData].load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(
                    g_method_calls[kSetPointerInUserData].load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(s.state_calls),
                static_cast<unsigned long long>(s.sync_calls),
                static_cast<unsigned long long>(s.alloc_calls),
                static_cast<unsigned long long>(s.alloc_bytes), s.active_dcbs,
                s.total_calls ? double(cycles) / double(s.total_calls) : 0.0, covered_total,
                cov.needed_total, cov.hooked_needed, cov.by_import,
                cov.inline_covered + cov.at_use_covered + cov.not_needed);
}

void ResetForTest() {
    for (DcbSlot& s : g_dcbs) {
        s.dcb.store(0, std::memory_order_relaxed);
        s.cmdptr.store(0, std::memory_order_relaxed);
        s.calls.store(0, std::memory_order_relaxed);
    }
    for (auto& c : g_method_calls) {
        c.store(0, std::memory_order_relaxed);
    }
    for (auto& c : g_imported_calls) {
        c.store(0, std::memory_order_relaxed);
    }
    g_draw_calls.store(0, std::memory_order_relaxed);
    g_dispatch_calls.store(0, std::memory_order_relaxed);
    g_target_calls.store(0, std::memory_order_relaxed);
    g_userdata_calls.store(0, std::memory_order_relaxed);
    g_state_calls.store(0, std::memory_order_relaxed);
    g_sync_calls.store(0, std::memory_order_relaxed);
    g_alloc_calls.store(0, std::memory_order_relaxed);
    g_alloc_bytes.store(0, std::memory_order_relaxed);
    g_dcb_cycles.store(0, std::memory_order_relaxed);
}

} // namespace BbGnmDcb
