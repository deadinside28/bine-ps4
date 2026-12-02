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
#include "render/v2_ready_hook_traps.h"
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"
#include "shim/gnm_state.h"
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
    const u32 delta = BinePs4::Pm4Type3Base() ^ 0xC0000000u;
    return cmdptr + static_cast<u64>(delta + 8u);
}

// BB_GAME_VK_DIRECT: the recorder must know a DCB's range even when its first hook is a late
// draw; a zero pointer or an unreadable range makes the call a no-op.
void NoteDcbRange(u64 dcb_ptr, const DcbState& state) {
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->observe_dcb_range(dcb_ptr, state.beginptr, state.endptr,
                                              state.cmdptr);
    }
}

// Gnm::CommandBuffer header across SDK 1.75..4.00: +0x00 beginptr, +0x08 endptr, +0x10 cmdptr.
DcbState ReadDcbState(u64 dcb_ptr) noexcept {
    if (!dcb_ptr || (dcb_ptr & 0x7u) != 0) {
        return {};
    }
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    std::memcpy(&beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00), sizeof(u64));
    std::memcpy(&endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08), sizeof(u64));
    std::memcpy(&cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10), sizeof(u64));
    return {beginptr, cmdptr, endptr};
}

void RecordDcbTrack(u64 dcb_ptr, DcbMethod method, const DcbState& st) noexcept {
    g_method_calls[method].fetch_add(1, std::memory_order_relaxed);
    if (!dcb_ptr || (dcb_ptr & 0x7u) != 0) {
        return;
    }
    DcbSlot& slot = g_dcbs[u32(Mix(dcb_ptr)) & kDcbMask];
    slot.dcb.store(dcb_ptr, std::memory_order_relaxed);
    slot.cmdptr.store(st.cmdptr, std::memory_order_relaxed);
    slot.calls.fetch_add(1, std::memory_order_relaxed);
}

DcbState TrackDcb(u64 dcb_ptr, DcbMethod method) {
    const DcbState st = ReadDcbState(dcb_ptr);
    RecordDcbTrack(dcb_ptr, method, st);
    return st;
}

void ObserveDrawCore(DcbMethod method, u64 rdi, u64 index_addr, u32 index_count = 0,
                     u32 index_offset = 0) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState dcb_state = TrackDcb(rdi, method);
    if (BbGnmBuildCensus::Enabled() && dcb_state.cmdptr != 0) {
        BbGnmBuildCensus::ObserveDraw(reinterpret_cast<const u32*>(dcb_state.cmdptr));
    }
    if ((BinePs4::GameVk()->enabled() != 0)) {
        if (method <= kDrawIndexOffset) {
            BinePs4::GameVk()->observe_dcb_draw(rdi, u32(method), dcb_state.beginptr,
                                                 dcb_state.endptr, dcb_state.cmdptr, index_addr,
                                                 index_count, index_offset);
        } else {
            // An indirect draw's arguments are resolved from memory the DCB does not carry: the
            // run a secondary could continue ends before it.
            BinePs4::GameVk()->close_dcb_span(rdi, 0u, 0u);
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
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->close_dcb_span(rdi, 0u, 0u);
    }
    g_dispatch_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveStateCore(DcbMethod method, u64 rdi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, method);
    if (!(BinePs4::GameVk()->hook_direct_on() != 0)) {
        NoteDcbRange(rdi, st);
    }
    g_state_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveSyncCore(DcbMethod method, u64 rdi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    TrackDcb(rdi, method);
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->close_dcb_span(rdi, 0u, 0u);
    }
    g_sync_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveIndexBufferCore(u64 rdi, u64 rsi) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    TrackDcb(rdi, kSetIndexBuffer);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_index_buffer(rdi, rsi);
    }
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
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->close_dcb_span(rdi, 0u, 0u);
    }
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_render_target(rdi, u32(rsi),
                                                         reinterpret_cast<const u32*>(rdx),
                                                         BbGnmLib::MatchedSdk(tag));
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
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->close_dcb_span(rdi, 0u, 0u);
    }
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_depth_render_target(rdi,
                                                              reinterpret_cast<const u32*>(rsi));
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
void ObserveSetVsharpCore(u64 tag, u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    const auto* const gvk = BinePs4::GameVk();
    const bool direct = (gvk->enabled() != 0);
    const bool hook_direct = (gvk->hook_direct_enabled() != 0);
    const bool hook_direct_on = (gvk->hook_direct_on() != 0);
    const bool is_sdk400 = (BbGnmLib::MatchedSdk(tag) == kSdk400);
    if (hook_direct && !is_sdk400) {
        gvk->observe_hook_set_user_data(
            rdi, 32u, u32(rsi), u32(rdx), 4u, reinterpret_cast<const u32*>(rcx), 0x10761A0u);
    }
    const bool objects_on = BbGnmObjects::Enabled();
    const bool ready_wanted = BbGnmReady::Wanted();
    const bool need_dcb_range = direct && !(hook_direct_on && !is_sdk400);
    DcbState st{};
    if (ready_wanted || need_dcb_range || objects_on) {
        // Read the DCB header once and reuse across ticket publication, range observation, and
        // object tracking.
        st = ReadDcbState(rdi);
        if (st.cmdptr != 0) {
            if (ready_wanted) {
                NoteLibTicket(st.cmdptr);
            }
            if (need_dcb_range) {
                gvk->observe_dcb_range(rdi, st.beginptr, st.endptr, st.cmdptr);
            }
        }
    }
    if (!objects_on) {
        if (BbGnmConsts::SliceTracking()) {
            const u64 sharp_ptr = is_sdk400 ? rdx : rcx;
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
    RecordDcbTrack(rdi, kSetVsharpInUserData, st);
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

void ObserveSetTsharpCore(u64 tag, u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kSetTsharpInUserData);
    const auto* const gvk = BinePs4::GameVk();
    const bool is_sdk400 = (BbGnmLib::MatchedSdk(tag) == kSdk400);
    if (!(gvk->hook_direct_on() != 0 && !is_sdk400)) {
        NoteDcbRange(rdi, st);
    }
    if ((gvk->hook_direct_enabled() != 0) && !is_sdk400) {
        gvk->observe_hook_set_user_data(
            rdi, 48u, u32(rsi), u32(rdx), 8u, reinterpret_cast<const u32*>(rcx), 0x1076240u);
    }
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

void ObserveSetSsharpCore(u64 tag, u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kSetSsharpInUserData);
    const auto* const gvk = BinePs4::GameVk();
    const bool is_sdk400 = (BbGnmLib::MatchedSdk(tag) == kSdk400);
    if (!(gvk->hook_direct_on() != 0 && !is_sdk400)) {
        NoteDcbRange(rdi, st);
    }
    if ((gvk->hook_direct_enabled() != 0) && !is_sdk400) {
        gvk->observe_hook_set_user_data(
            rdi, 32u, u32(rsi), u32(rdx), 4u, reinterpret_cast<const u32*>(rcx), 0x10762F0u);
    }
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
void ObserveSetPointerCore(u64 rdi, u64 rsi, u64 rdx, u64 pointer) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kSetPointerInUserData);
    const auto* const gvk = BinePs4::GameVk();
    if (!(gvk->hook_direct_on() != 0)) {
        NoteDcbRange(rdi, st);
    }
    if (gvk->hook_direct_enabled() != 0) {
        gvk->observe_hook_set_pointer_in_user_data(rdi, u32(rsi), u32(rdx), pointer);
    }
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
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_allocate(rdi, u32(rsi), u32(rdx));
    }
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
    if (have_dcb && (BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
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
    if (have_dcb && (BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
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
    if (have_dcb && (BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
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
    if (have_dcb && (BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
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
    ObserveDrawCore(kDrawIndex, r.rdi, r.rdx, u32(r.rsi), 0);
}
void __attribute__((sysv_abi)) ObserveDrawIndexFast(u64, const Core::FastEntryArgs* a) {
    ObserveDrawCore(kDrawIndex, a->rdi, a->rdx, u32(a->rsi), 0);
}

void ObserveDrawIndexAuto(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveDrawCore(kDrawIndexAuto, r.rdi, 0, u32(r.rsi), 0);
}
void __attribute__((sysv_abi)) ObserveDrawIndexAutoFast(u64, const Core::FastEntryArgs* a) {
    ObserveDrawCore(kDrawIndexAuto, a->rdi, 0, u32(a->rsi), 0);
}

void ObserveDrawIndexOffset(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveDrawCore(kDrawIndexOffset, r.rdi, 0, u32(r.rdx), u32(r.rsi));
}
void __attribute__((sysv_abi)) ObserveDrawIndexOffsetFast(u64, const Core::FastEntryArgs* a) {
    ObserveDrawCore(kDrawIndexOffset, a->rdi, 0, u32(a->rdx), u32(a->rsi));
}

BB_DCB_DRAW_NOADDR_HANDLER(DrawIndirect, kDrawIndirect)
BB_DCB_DRAW_NOADDR_HANDLER(DrawIndexIndirect, kDrawIndexIndirect)

BB_DCB_DISPATCH_HANDLER(Dispatch, kDispatch)
BB_DCB_DISPATCH_HANDLER(DispatchIndirect, kDispatchIndirect)

u32 XmmU32(const Core::GuestRegisterSnapshot& r, u32 idx) {
    u32 v = 0;
    std::memcpy(&v, r.ymm[idx].data(), sizeof(v));
    return v;
}

void ObserveSetRenderTargetMask(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetRenderTargetMask, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA08Eu, u32(r.rsi), 0x1072FD0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetRenderTargetMaskFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetRenderTargetMask, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA08Eu, u32(a->rsi), 0x1072FD0u);
    }
}

void ObserveSetBlendControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetBlendControl, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA1E0u + (u32(r.rsi) & 7u),
                                                u32(r.rdx) & 0xFFFF1FFFu, 0x1073090u);
    }
}
void __attribute__((sysv_abi)) ObserveSetBlendControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetBlendControl, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA1E0u + (u32(a->rsi) & 7u),
                                                u32(a->rdx) & 0xFFFF1FFFu, 0x1073090u);
    }
}

u32 FastXmmU32(const Core::FastEntryArgs* a, u32 idx) {
    u32 v = 0;
    // InstallFastGuestEntryHook places xmm0..xmm7 (16 bytes each) directly below FastEntryArgs.
    const auto* base = reinterpret_cast<const u8*>(a) - 8 * 16;
    std::memcpy(&v, base + idx * 16, sizeof(v));
    return v;
}

void ObserveSetBlendColor(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetBlendColor, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_blend_color(r.rdi, XmmU32(r, 0), XmmU32(r, 1),
                                                       XmmU32(r, 2), XmmU32(r, 3));
    }
}
void __attribute__((sysv_abi)) ObserveSetBlendColorFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetBlendColor, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_blend_color(a->rdi, FastXmmU32(a, 0), FastXmmU32(a, 1),
                                                       FastXmmU32(a, 2), FastXmmU32(a, 3));
    }
}

void ObserveSetStencil(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetStencil, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 v = u32(r.rsi);
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA10Cu, v, v, 0x1073190u);
    }
}
void __attribute__((sysv_abi)) ObserveSetStencilFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetStencil, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 v = u32(a->rsi);
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA10Cu, v, v, 0x1073190u);
    }
}

void ObserveSetDepthStencilControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetDepthStencilControl, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA200u, u32(r.rsi) & 0xC07007FFu,
                                                0x10733A0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthStencilControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetDepthStencilControl, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA200u, u32(a->rsi) & 0xC07007FFu,
                                                0x10733A0u);
    }
}

void ObserveSetPrimitiveType(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetPrimitiveType, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xC242u, u32(r.rsi) & 0x3Fu,
                                                0x1073FE0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPrimitiveTypeFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetPrimitiveType, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xC242u, u32(a->rsi) & 0x3Fu,
                                                0x1073FE0u);
    }
}

void ObserveSetIndexSize(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetIndexSize, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_index_size(r.rdi, u32(r.rsi));
    }
}
void __attribute__((sysv_abi)) ObserveSetIndexSizeFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetIndexSize, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_index_size(a->rdi, u32(a->rsi));
    }
}

void ObserveSetVgtControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetVgtControl, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = (u32(r.rsi) & 0xFFFFu) | ((u32(r.rdx) & 1u) << 16) |
                        ((u32(r.rcx) & 1u) << 20);
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2AAu, val, 0x1075960u);
    }
}
void __attribute__((sysv_abi)) ObserveSetVgtControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetVgtControl, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = (u32(a->rsi) & 0xFFFFu) | ((u32(a->rdx) & 1u) << 16) |
                        ((u32(a->rcx) & 1u) << 20);
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2AAu, val, 0x1075960u);
    }
}

void ObserveSetActiveShaderStages(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetActiveShaderStages, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2D5u, u32(r.rsi), 0x1076030u);
    }
}
void __attribute__((sysv_abi))
ObserveSetActiveShaderStagesFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetActiveShaderStages, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2D5u, u32(a->rsi), 0x1076030u);
    }
}

void ObserveSetViewport(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetViewport, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_viewport(
            r.rdi, u32(r.rsi), XmmU32(r, 0), XmmU32(r, 1),
            reinterpret_cast<const u32*>(r.rdx), reinterpret_cast<const u32*>(r.rcx));
    }
}
void __attribute__((sysv_abi)) ObserveSetViewportFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetViewport, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_viewport(
            a->rdi, u32(a->rsi), FastXmmU32(a, 0), FastXmmU32(a, 1),
            reinterpret_cast<const u32*>(a->rdx), reinterpret_cast<const u32*>(a->rcx));
    }
}

void ObserveSetScreenScissor(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetScreenScissor, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 tl = (u32(r.rsi) & 0xFFFFu) | ((u32(r.rdx) & 0xFFFFu) << 16);
        const u32 br = (u32(r.rcx) & 0xFFFFu) | ((u32(r.r8) & 0xFFFFu) << 16);
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA00Cu, tl, br, 0x1076790u);
    }
}
void __attribute__((sysv_abi)) ObserveSetScreenScissorFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetScreenScissor, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 tl = (u32(a->rsi) & 0xFFFFu) | ((u32(a->rdx) & 0xFFFFu) << 16);
        const u32 br = (u32(a->rcx) & 0xFFFFu) | ((u32(a->r8) & 0xFFFFu) << 16);
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA00Cu, tl, br, 0x1076790u);
    }
}

void ObserveSetDbRenderControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetDbRenderControl, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA000u, u32(r.rsi), 0x10769E0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetDbRenderControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetDbRenderControl, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA000u, u32(a->rsi), 0x10769E0u);
    }
}

void ObserveSetClipControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetClipControl, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA204u, u32(r.rsi), 0x1076B30u);
    }
}
void __attribute__((sysv_abi)) ObserveSetClipControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetClipControl, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA204u, u32(a->rsi), 0x1076B30u);
    }
}

void ObserveSetPrimitiveSetup(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetPrimitiveSetup, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA205u, u32(r.rsi), 0x1076E00u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPrimitiveSetupFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetPrimitiveSetup, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA205u, u32(a->rsi), 0x1076E00u);
    }
}

void ObserveSetScanModeControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetScanModeControl, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = (u32(r.rsi) & 1u) | ((u32(r.rdx) & 1u) << 1);
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA292u, val, 0x1077150u);
    }
}
void __attribute__((sysv_abi)) ObserveSetScanModeControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetScanModeControl, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = (u32(a->rsi) & 1u) | ((u32(a->rdx) & 1u) << 1);
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA292u, val, 0x1077150u);
    }
}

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
    ObserveSetVsharpCore(tag, r.rdi, r.rsi, r.rdx, r.rcx);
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
    ObserveSetVsharpCore(tag, a->rdi, a->rsi, a->rdx, a->rcx);
}

void ObserveSetTsharp(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetTsharpCore(tag, r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetTsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetTsharpCore(tag, a->rdi, a->rsi, a->rdx, a->rcx);
}

void ObserveSetSsharp(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetSsharpCore(tag, r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetSsharpFast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetSsharpCore(tag, a->rdi, a->rsi, a->rdx, a->rcx);
}

void ObserveSetPointer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetPointerCore(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetPointerFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetPointerCore(a->rdi, a->rsi, a->rdx, a->rcx);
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

// ---- R2.1: Additional libGnm DCB hooks (generic API, no game-specific logic) ----------------

void ObserveSetUserData(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = u32(r.rcx);
        BinePs4::GameVk()->observe_hook_set_user_data(r.rdi, 12u, u32(r.rsi), u32(r.rdx), 1u, &val,
                                                     0x1076420u);
    }
}
void __attribute__((sysv_abi)) ObserveSetUserDataFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = u32(a->rcx);
        BinePs4::GameVk()->observe_hook_set_user_data(a->rdi, 12u, u32(a->rsi), u32(a->rdx), 1u,
                                                     &val, 0x1076420u);
    }
}

void ObserveSetUserDataRegion(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 count = u32(r.r8);
        BinePs4::GameVk()->observe_hook_set_user_data(
            r.rdi, 0u, u32(r.rsi), u32(r.rdx), count,
            reinterpret_cast<const u32*>(r.rcx), 0x10764A0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetUserDataRegionFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 count = u32(a->r8);
        BinePs4::GameVk()->observe_hook_set_user_data(
            a->rdi, 0u, u32(a->rsi), u32(a->rdx), count,
            reinterpret_cast<const u32*>(a->rcx), 0x10764A0u);
    }
}

void ObserveSetCbControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = ((u32(r.rdx) << 16) & 0xFF0000u) | ((u32(r.rsi) << 4) & 0x70u);
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA202u, val, 0x1073320u);
    }
}
void __attribute__((sysv_abi)) ObserveSetCbControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = ((u32(a->rdx) << 16) & 0xFF0000u) | ((u32(a->rsi) << 4) & 0x70u);
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA202u, val, 0x1073320u);
    }
}

void ObserveSetStencilOpControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA10Bu, u32(r.rsi) & 0x00FFFFFFu,
                                                0x1073400u);
    }
}
void __attribute__((sysv_abi)) ObserveSetStencilOpControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA10Bu, u32(a->rsi) & 0x00FFFFFFu,
                                                0x1073400u);
    }
}

void ObserveSetDepthStencilDisable(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA200u, 0u, 0x10734C0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthStencilDisableFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA200u, 0u, 0x10734C0u);
    }
}

void ObserveSetDepthBoundsRange(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA008u, XmmU32(r, 0),
                                                    XmmU32(r, 1), 0x1073520u);
    }
}

void ObserveSetViewportScissor(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x1073840u);
    }
}
void __attribute__((sysv_abi)) ObserveSetViewportScissorFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x1073840u);
    }
}

void ObserveSetIndexOffset(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA102u, u32(r.rsi), 0x1074040u);
    }
}
void __attribute__((sysv_abi)) ObserveSetIndexOffsetFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA102u, u32(a->rsi), 0x1074040u);
    }
}

void ObserveSetNumInstances(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_num_instances(r.rdi, u32(r.rsi));
    }
}
void __attribute__((sysv_abi)) ObserveSetNumInstancesFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_num_instances(a->rdi, u32(a->rsi));
    }
}

void ObserveSetVertexQuantization(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = (u32(r.rsi) & 3u) | ((u32(r.rdx) & 7u) << 2) | ((u32(r.rcx) & 3u) << 5);
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2F9u, val, 0x1076560u);
    }
}
void __attribute__((sysv_abi))
ObserveSetVertexQuantizationFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 val = (u32(a->rsi) & 3u) | ((u32(a->rdx) & 7u) << 2) | ((u32(a->rcx) & 3u) << 5);
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2F9u, val, 0x1076560u);
    }
}

void ObserveSetViewportTransformControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA206u, u32(r.rsi) & 0xF3Fu,
                                                0x1076980u);
    }
}
void __attribute__((sysv_abi))
ObserveSetViewportTransformControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA206u, u32(a->rsi) & 0xF3Fu,
                                                0x1076980u);
    }
}

void ObserveSetDbCountControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x1076AB0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetDbCountControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x1076AB0u);
    }
}

void ObserveSetLineWidth(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA282u, u32(r.rsi) & 0xFFFFu,
                                                0x1076E60u);
    }
}
void __attribute__((sysv_abi)) ObserveSetLineWidthFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA282u, u32(a->rsi) & 0xFFFFu,
                                                0x1076E60u);
    }
}

void ObserveSetPolygonOffsetClamp(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2DFu, XmmU32(r, 0), 0x1076FA0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetPolygonOffsetClampFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2DFu, FastXmmU32(a, 0),
                                                0x1076FA0u);
    }
}

void ObserveSetPolygonOffsetZFormat(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2DEu, u32(r.rsi), 0x1077000u);
    }
}
void __attribute__((sysv_abi))
ObserveSetPolygonOffsetZFormatFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2DEu, u32(a->rsi), 0x1077000u);
    }
}

void ObserveSetPolygonOffsetFront(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA2E0u, XmmU32(r, 0),
                                                    XmmU32(r, 1), 0x1077070u);
    }
}

void ObserveSetPolygonOffsetBack(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA2E2u, XmmU32(r, 0),
                                                    XmmU32(r, 1), 0x10770E0u);
    }
}

void ObserveSetAaSampleCount(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x10771C0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetAaSampleCountFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x10771C0u);
    }
}

void ObserveSetVsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), false);
    }
}
void __attribute__((sysv_abi)) ObserveSetVsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), false);
    }
}

void ObserveUpdateVsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), true);
    }
}
void __attribute__((sysv_abi)) ObserveUpdateVsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), true);
    }
}

void ObserveSetPsShader350(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), false, sdk350, 160u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPsShader350Fast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), false, sdk350, 160u);
    }
}

void ObserveUpdatePsShader350(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), true, sdk350, 160u);
    }
}
void __attribute__((sysv_abi))
ObserveUpdatePsShader350Fast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), true, sdk350, 160u);
    }
}

void ObserveSetEsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_es_shader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                      u32(r.rdx), 0);
    }
}
void __attribute__((sysv_abi)) ObserveSetEsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_es_shader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                      u32(a->rdx), 0);
    }
}

void ObserveSetHsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), false);
    }
}
void __attribute__((sysv_abi)) ObserveSetHsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), false);
    }
}

void ObserveUpdateHsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), true);
    }
}
void __attribute__((sysv_abi)) ObserveUpdateHsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), true);
    }
}

void ObserveSetLsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_ls_shader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                      u32(r.rdx), 0);
    }
}
void __attribute__((sysv_abi)) ObserveSetLsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_ls_shader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                      u32(a->rdx), 0);
    }
}

void ObserveSetCsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 100u, 0x1075840u);
    }
}
void __attribute__((sysv_abi)) ObserveSetCsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 100u, 0x1075840u);
    }
}

void ObserveSetPredication(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_predication(r.rdi, u32(r.rsi));
    }
}
void __attribute__((sysv_abi)) ObserveSetPredicationFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_predication(a->rdi, u32(a->rsi));
    }
}

void ObserveWaitForGraphicsWrites(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 28u, 0x1077F40u);
    }
}
void __attribute__((sysv_abi))
ObserveWaitForGraphicsWritesFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 28u, 0x1077F40u);
    }
}

void ObserveInitDefaultHwState(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSyncCore(kTriggerEvent, r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x10728D0u);
    }
}
void __attribute__((sysv_abi)) ObserveInitDefaultHwStateFast(u64, const Core::FastEntryArgs* a) {
    ObserveSyncCore(kTriggerEvent, a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x10728D0u);
    }
}

void ObserveSyncCloseOnly(u32, const Core::GuestRegisterSnapshot& r) {
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->close_dcb_span(r.rdi, 0u, 0u);
    }
}
void __attribute__((sysv_abi)) ObserveSyncCloseOnlyFast(u64, const Core::FastEntryArgs* a) {
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->close_dcb_span(a->rdi, 0u, 0u);
    }
}

#define BB_DCB_SYNC_CLOSE_ADVANCE(Name, Bytes, HookId)                                             \
    void Observe##Name(u32, const Core::GuestRegisterSnapshot& r) {                                \
        if ((BinePs4::GameVk()->enabled() != 0)) {                                                     \
            BinePs4::GameVk()->close_dcb_span(r.rdi, 0u, 0u);                                             \
        }                                                                                          \
        if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {                                           \
            BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, Bytes, HookId);                     \
        }                                                                                          \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##Name##Fast(u64, const Core::FastEntryArgs* a) {        \
        if ((BinePs4::GameVk()->enabled() != 0)) {                                                     \
            BinePs4::GameVk()->close_dcb_span(a->rdi, 0u, 0u);                                            \
        }                                                                                          \
        if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {                                           \
            BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, Bytes, HookId);                    \
        }                                                                                          \
    }

BB_DCB_SYNC_CLOSE_ADVANCE(WaitOnCe, 8u, 0x10781D0u)
BB_DCB_SYNC_CLOSE_ADVANCE(IncrementDeCounter, 8u, 0x1078220u)
BB_DCB_SYNC_CLOSE_ADVANCE(PrepareFlip, 256u, 0x10784A0u)
#undef BB_DCB_SYNC_CLOSE_ADVANCE

#define BB_DCB_ADVANCE_ONLY_HANDLER(Name, Bytes, HookId)                                           \
    void Observe##Name(u32, const Core::GuestRegisterSnapshot& r) {                                \
        ObserveSetLibOnlyCore(r.rdi);                                                              \
        if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {                                           \
            BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, Bytes, HookId);                     \
        }                                                                                          \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##Name##Fast(u64, const Core::FastEntryArgs* a) {        \
        ObserveSetLibOnlyCore(a->rdi);                                                             \
        if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {                                           \
            BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, Bytes, HookId);                    \
        }                                                                                          \
    }

BB_DCB_ADVANCE_ONLY_HANDLER(SetScratchSize, 12u, 0x1072ED0u)
BB_DCB_ADVANCE_ONLY_HANDLER(PrefetchIntoL2, 28u, 0x1073F50u)
BB_DCB_ADVANCE_ONLY_HANDLER(SetHardwareScreenOffset, 12u, 0x1073650u)
BB_DCB_ADVANCE_ONLY_HANDLER(SetGuardBandClip, 24u, 0x10736D0u)
BB_DCB_ADVANCE_ONLY_HANDLER(SetGuardBandDiscard, 24u, 0x1073750u)
void ObserveSetVertexReuseEnable(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA2A8u, u32(r.rsi), u32(r.rdx),
                                                    0x1074F90u);
    }
}
void __attribute__((sysv_abi))
ObserveSetVertexReuseEnableFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA2A8u, u32(a->rsi), u32(a->rdx),
                                                    0x1074F90u);
    }
}

BB_DCB_ADVANCE_ONLY_HANDLER(SetCentroidPriority, 16u, 0x1077350u)
BB_DCB_ADVANCE_ONLY_HANDLER(SetCentroidPriorityInternal, 88u, 0x10773B0u)
#undef BB_DCB_ADVANCE_ONLY_HANDLER

void ObserveSetPsShaderUsage(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 count = u32(r.rdx);
        const u32 packet_bytes = (count != 0 && count <= 32u) ? (2u + count) * 4u : 0u;
        BinePs4::GameVk()->observe_hook_set_user_data(
            r.rdi, packet_bytes, 0u, 0u, count, reinterpret_cast<const u32*>(r.rsi), 0x1075000u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPsShaderUsageFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        const u32 count = u32(a->rdx);
        const u32 packet_bytes = (count != 0 && count <= 32u) ? (2u + count) * 4u : 0u;
        BinePs4::GameVk()->observe_hook_set_user_data(
            a->rdi, packet_bytes, 0u, 0u, count, reinterpret_cast<const u32*>(a->rsi), 0x1075000u);
    }
}

void ObserveSetAlphaToMaskControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2DCu, u32(r.rsi), 0x1073030u);
    }
}
void __attribute__((sysv_abi))
ObserveSetAlphaToMaskControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2DCu, u32(a->rsi), 0x1073030u);
    }
}

void ObserveSetDepthEqaaControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA201u, u32(r.rsi) & 0x0F3F7777u,
                                                0x1073460u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthEqaaControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA201u, u32(a->rsi) & 0x0F3F7777u,
                                                0x1073460u);
    }
}

void ObserveSetDepthClearValue(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA00Bu, XmmU32(r, 0), 0x1073590u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthClearValueFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA00Bu, FastXmmU32(a, 0),
                                                0x1073590u);
    }
}

void ObserveSetStencilClearValue(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA00Au, u32(r.rsi) & 0xFFu,
                                                0x10735F0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetStencilClearValueFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if ((BinePs4::GameVk()->hook_direct_enabled() != 0)) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA00Au, u32(a->rsi) & 0xFFu,
                                                0x10735F0u);
    }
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
        {"dcb.setUserData", ObserveSetUserData, nullptr, 0, ObserveSetUserDataFast},
        {"dcb.setUserDataRegion", ObserveSetUserDataRegion, nullptr, 0,
         ObserveSetUserDataRegionFast},
        // R2.1 additional generic libGnm DCB hooks:
        {"dcb.setCbControl", ObserveSetCbControl, nullptr, 0, ObserveSetCbControlFast},
        {"dcb.setStencilOpControl", ObserveSetStencilOpControl, nullptr, 0,
         ObserveSetStencilOpControlFast},
        {"dcb.setDepthStencilDisable", ObserveSetDepthStencilDisable, nullptr, 0,
         ObserveSetDepthStencilDisableFast},
        {"dcb.setDepthBoundsRange", ObserveSetDepthBoundsRange, nullptr, 0, nullptr},
        {"dcb.setViewportScissor?", ObserveSetViewportScissor, nullptr, 0,
         ObserveSetViewportScissorFast},
        {"dcb.setIndexOffset", ObserveSetIndexOffset, nullptr, 0, ObserveSetIndexOffsetFast},
        {"dcb.setNumInstances", ObserveSetNumInstances, nullptr, 0, ObserveSetNumInstancesFast},
        {"dcb.setVertexQuantization", ObserveSetVertexQuantization, nullptr, 0,
         ObserveSetVertexQuantizationFast},
        {"dcb.setViewportTransformControl", ObserveSetViewportTransformControl, nullptr, 0,
         ObserveSetViewportTransformControlFast},
        {"dcb.setDbCountControl", ObserveSetDbCountControl, nullptr, 0,
         ObserveSetDbCountControlFast},
        {"dcb.setLineWidth", ObserveSetLineWidth, nullptr, 0, ObserveSetLineWidthFast},
        {"dcb.setPolygonOffsetClamp", ObserveSetPolygonOffsetClamp, nullptr, 0,
         ObserveSetPolygonOffsetClampFast},
        {"dcb.setPolygonOffsetZFormat", ObserveSetPolygonOffsetZFormat, nullptr, 0,
         ObserveSetPolygonOffsetZFormatFast},
        {"dcb.setPolygonOffsetFront", ObserveSetPolygonOffsetFront, nullptr, 0, nullptr},
        {"dcb.setPolygonOffsetBack", ObserveSetPolygonOffsetBack, nullptr, 0, nullptr},
        {"dcb.setAaSampleCount", ObserveSetAaSampleCount, nullptr, 0, ObserveSetAaSampleCountFast},
        {"dcb.setAaSampleCount(internal)", ObserveSetAaSampleCount, nullptr, 0,
         ObserveSetAaSampleCountFast},
        {"dcb.waitForGraphicsWrites?", ObserveWaitForGraphicsWrites, nullptr, 0,
         ObserveWaitForGraphicsWritesFast},
        {"dcb.waitOnCe", ObserveWaitOnCe, nullptr, 0, ObserveWaitOnCeFast},
        {"dcb.incrementDeCounter", ObserveIncrementDeCounter, nullptr, 0,
         ObserveIncrementDeCounterFast},
        {"dcb.prepareFlip", ObservePrepareFlip, nullptr, 0, ObservePrepareFlipFast},
        {"dcb.setScratchSize", ObserveSetScratchSize, nullptr, 0, ObserveSetScratchSizeFast},
        {"dcb.prefetchIntoL2", ObservePrefetchIntoL2, nullptr, 0, ObservePrefetchIntoL2Fast},
        {"dcb.setAlphaToMaskControl", ObserveSetAlphaToMaskControl, nullptr, 0,
         ObserveSetAlphaToMaskControlFast},
        {"dcb.setDepthEqaaControl", ObserveSetDepthEqaaControl, nullptr, 0,
         ObserveSetDepthEqaaControlFast},
        {"dcb.setDepthClearValue", ObserveSetDepthClearValue, nullptr, 0,
         ObserveSetDepthClearValueFast},
        {"dcb.setStencilClearValue", ObserveSetStencilClearValue, nullptr, 0,
         ObserveSetStencilClearValueFast},
        {"dcb.setHardwareScreenOffset", ObserveSetHardwareScreenOffset, nullptr, 0,
         ObserveSetHardwareScreenOffsetFast},
        {"dcb.setGuardBandClip?", ObserveSetGuardBandClip, nullptr, 0, ObserveSetGuardBandClipFast},
        {"dcb.setGuardBandDiscard?", ObserveSetGuardBandDiscard, nullptr, 0,
         ObserveSetGuardBandDiscardFast},
        {"dcb.setVertexReuseEnable", ObserveSetVertexReuseEnable, nullptr, 0,
         ObserveSetVertexReuseEnableFast},
        {"dcb.setCentroidPriority", ObserveSetCentroidPriority, nullptr, 0,
         ObserveSetCentroidPriorityFast},
        {"dcb.setCentroidPriority(internal)", ObserveSetCentroidPriorityInternal, nullptr, 0,
         ObserveSetCentroidPriorityInternalFast},
        {"dcb.setPsShaderUsage", ObserveSetPsShaderUsage, nullptr, 0x1075000u,
         ObserveSetPsShaderUsageFast},
        {"dcb.setPsShader350", ObserveSetPsShader350, nullptr, 0x10753C0u,
         ObserveSetPsShader350Fast},
        {"dcb.updatePsShader350", ObserveUpdatePsShader350, nullptr, 0x1075420u,
         ObserveUpdatePsShader350Fast},
        {"dcb.setVsShader", ObserveSetVsShader, nullptr, 0x1075480u, ObserveSetVsShaderFast},
        {"dcb.updateVsShader", ObserveUpdateVsShader, nullptr, 0x10754F0u,
         ObserveUpdateVsShaderFast},
        {"dcb.setEsShader", ObserveSetEsShader, nullptr, 0x1075560u, ObserveSetEsShaderFast},
        {"dcb.setHsShader", ObserveSetHsShader, nullptr, 0x10755D0u, ObserveSetHsShaderFast},
        {"dcb.updateHsShader", ObserveUpdateHsShader, nullptr, 0x1075640u,
         ObserveUpdateHsShaderFast},
        {"dcb.setLsShader", ObserveSetLsShader, nullptr, 0x10757D0u, ObserveSetLsShaderFast},
        {"dcb.setCsShader", ObserveSetCsShader, nullptr, 0x1075840u, ObserveSetCsShaderFast},
        {"dcb.setPredication", ObserveSetPredication, nullptr, 0x1077570u,
         ObserveSetPredicationFast},
        {"dcb.initializeDefaultHardwareState", ObserveInitDefaultHwState, nullptr, 0x10728D0u,
         ObserveInitDefaultHwStateFast},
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
