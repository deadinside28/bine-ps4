// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_dcb.h"
#include "gnm_lib/bbport_gnm_dcb_replace.h"
#include "gnm_lib/bbport_gnm_build_census.h"

#include <pthread.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "cp/zero_cp_records.h"
#include "gnm_lib/bbport_gnm_consts.h"

#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/gnm_hle_direct_state.h"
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
    if (cmdptr == 0 || !BbGnmReady::LibTicketsNeeded()) [[likely]] {
        return;
    }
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

[[nodiscard]] inline bool HookDirectEnabledFast(const BineGameVkDirectOps* gvk) noexcept {
    if (!gvk) {
        return false;
    }
    if (gvk->hook_direct_enabled_ptr != nullptr) [[likely]] {
        return *gvk->hook_direct_enabled_ptr != 0;
    }
    return gvk->hook_direct_enabled != nullptr && gvk->hook_direct_enabled() != 0;
}

[[nodiscard]] inline bool GameVkEnabledFast(const BineGameVkDirectOps* gvk) noexcept {
    if (!gvk) {
        return false;
    }
    if (gvk->enabled_ptr != nullptr) [[likely]] {
        return *gvk->enabled_ptr != 0;
    }
    return gvk->enabled != nullptr && gvk->enabled() != 0;
}

// BB_GAME_VK_DIRECT: the recorder must know a DCB's range even when its first hook is a late
// draw; a zero pointer or an unreadable range makes the call a no-op.
[[nodiscard]] inline bool ShouldNotifyHookDirectObserver() noexcept {
    const auto* const gvk = BinePs4::GameVk();
    if (!HookDirectEnabledFast(gvk)) {
        return false;
    }
    if (BbGnmHle::GnmHleDirectRegsEnabled() && gvk->hook_direct_on() != 0) [[unlikely]] {
        return false;
    }
    return true;
}

void NoteDcbRange(u64 dcb_ptr, const DcbState& state) {
    const auto* const gvk = BinePs4::GameVk();
    if (GameVkEnabledFast(gvk)) {
        gvk->observe_dcb_range(dcb_ptr, state.beginptr, state.endptr, state.cmdptr);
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetIndexBuffer(rdi, rsi, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetRenderTarget(
            rdi, u32(rsi), reinterpret_cast<const u32*>(rdx), BbGnmLib::MatchedSdk(tag));
    }
    if (ShouldNotifyHookDirectObserver()) {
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetDepthRenderTarget(rdi,
                                                            reinterpret_cast<const u32*>(rsi));
    }
    if (ShouldNotifyHookDirectObserver()) {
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
    const bool hook_direct = HookDirectEnabledFast(gvk);
    const bool hook_direct_on = (gvk->hook_direct_on() != 0);
    const bool is_sdk400 = (BbGnmLib::MatchedSdk(tag) == kSdk400);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (!is_sdk400) {
            BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
                rdi, u32(rsi), u32(rdx), reinterpret_cast<const u32*>(rcx), 4u, 32u);
        }
    }
    if (hook_direct && !is_sdk400 && !(BbGnmHle::GnmHleDirectRegsEnabled() && hook_direct_on)) {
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (!is_sdk400) {
            BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
                rdi, u32(rsi), u32(rdx), reinterpret_cast<const u32*>(rcx), 8u, 48u);
        }
    }
    if (ShouldNotifyHookDirectObserver() && !is_sdk400) {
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (!is_sdk400) {
            BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
                rdi, u32(rsi), u32(rdx), reinterpret_cast<const u32*>(rcx), 4u, 32u);
        }
    }
    if (ShouldNotifyHookDirectObserver() && !is_sdk400) {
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPointerInUserData(rdi, u32(rsi), u32(rdx), pointer, 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        const u32 bytes = u32(rsi);
        const u32 align_pow2 = u32(rdx);
        if (rdi != 0u && (rdi & 0x7u) == 0u && bytes != 0u && align_pow2 < 24u) {
            u64 endptr = 0, cmdptr = 0;
            std::memcpy(&endptr, reinterpret_cast<const void*>(rdi + 0x08u), sizeof(u64));
            std::memcpy(&cmdptr, reinterpret_cast<const void*>(rdi + 0x10u), sizeof(u64));
            if (cmdptr != 0u && endptr > cmdptr) {
                const u64 align = u64(1) << align_pow2;
                const u64 slice = (cmdptr + 8ull + align - 1ull) & ~(align - 1ull);
                const u64 aligned_bytes = (u64(bytes) + 3ull) & ~3ull;
                if (slice + aligned_bytes <= endptr) {
                    BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(
                        rdi, static_cast<u32>(slice + aligned_bytes - cmdptr));
                }
            }
        }
    }
    if (ShouldNotifyHookDirectObserver()) {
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



void ObserveSetVsharpGfx4Core(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
            rdi, u32(rsi), u32(rdx), reinterpret_cast<const u32*>(rcx), 4u, 32u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            rdi, 32u, u32(rsi), u32(rdx), 4u, reinterpret_cast<const u32*>(rcx), 0x626220u);
    }
    const bool need_range =
        !(BinePs4::GameVk()->hook_direct_on() != 0) && (BinePs4::GameVk()->enabled() != 0);
    const bool need_ticket = BbGnmReady::Wanted();
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    const bool have_dcb = (need_range || need_ticket || BbGnmObjects::Enabled()) &&
                          ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (have_dcb && need_range) {
        BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
    }
    if (need_ticket && have_dcb && cmdptr != 0) {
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

void ObserveSetTsharpGfx4Core(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
            rdi, u32(rsi), u32(rdx), reinterpret_cast<const u32*>(rcx), 8u, 48u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            rdi, 48u, u32(rsi), u32(rdx), 8u, reinterpret_cast<const u32*>(rcx), 0x6262C0u);
    }
    const bool need_range =
        !(BinePs4::GameVk()->hook_direct_on() != 0) && (BinePs4::GameVk()->enabled() != 0);
    const bool need_ticket = BbGnmReady::Wanted();
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    const bool have_dcb = (need_range || need_ticket || BbGnmObjects::Enabled()) &&
                          ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (have_dcb && need_range) {
        BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
    }
    if (need_ticket && have_dcb && cmdptr != 0) {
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

void ObserveSetSsharpGfx4Core(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
            rdi, u32(rsi), u32(rdx), reinterpret_cast<const u32*>(rcx), 4u, 32u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            rdi, 32u, u32(rsi), u32(rdx), 4u, reinterpret_cast<const u32*>(rcx), 0x626360u);
    }
    const bool need_range =
        !(BinePs4::GameVk()->hook_direct_on() != 0) && (BinePs4::GameVk()->enabled() != 0);
    const bool need_ticket = BbGnmReady::Wanted();
    if (need_range || need_ticket) {
        u64 beginptr = 0;
        u64 endptr = 0;
        u64 cmdptr = 0;
        if (ReadDcbRange(rdi, beginptr, endptr, cmdptr)) {
            if (need_range) {
                BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
            }
            if (need_ticket && cmdptr != 0) {
                NoteLibTicket(cmdptr);
            }
        }
    }
    if (BbGnmAdmitContracts::Enabled() && rcx != 0) {
        BbGnmAdmitContracts::PrewarmSamplerFromGuest(rcx);
    }
}

void ObserveSetLibOnlyCore(u64 rdi) {
    const bool need_range =
        !(BinePs4::GameVk()->hook_direct_on() != 0) && (BinePs4::GameVk()->enabled() != 0);
    const bool need_ticket = BbGnmReady::Wanted();
    if (!need_range && !need_ticket) {
        return;
    }
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    if (ReadDcbRange(rdi, beginptr, endptr, cmdptr)) {
        if (need_range) {
            BinePs4::GameVk()->observe_dcb_range(rdi, beginptr, endptr, cmdptr);
        }
        if (need_ticket && cmdptr != 0) {
            NoteLibTicket(cmdptr);
        }
    }
}

#define BB_DCB_STATE_HANDLER(FnName, MethodEnum)                                                   \
    void Observe##FnName(u32, const Core::GuestRegisterSnapshot& r) {                              \
        ObserveStateCore(MethodEnum, r.rdi);                                                       \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##FnName##Fast(u64, const Core::FastEntryArgs* a) {      \
        ObserveStateCore(MethodEnum, a->rdi);                                                      \
    }

#define BB_DCB_DRAW_NOADDR_HANDLER(FnName, MethodEnum)                                             \
    void Observe##FnName(u32, const Core::GuestRegisterSnapshot& r) {                              \
        ObserveDrawCore(MethodEnum, r.rdi, 0);                                                     \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##FnName##Fast(u64, const Core::FastEntryArgs* a) {      \
        ObserveDrawCore(MethodEnum, a->rdi, 0);                                                    \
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

void EmitDispatchRecord(u64 tag, u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    const u32 sdk = BbGnmLib::MatchedSdk(tag);
    if (sdk == 0x01750061u) {
        // CUSA00606 (`0x21ff80`) matched `dispatchIndirect` (`0xc0011602`, 5 dwords reserved).
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 5u,
            BbCp::ZeroCp::DcbNonDrawRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::DispatchIndirect,
                .pkt_dwords = 3u,
                .a1 = 1u,
                .a2 = u32(rsi),
                .hook_id = 0x21FF80u,
            });
        return;
    }
    const u32 needed_dwords = (sdk != 0u && sdk < 0x02000000u) ? 5u : 7u;
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, needed_dwords,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::DispatchDirect,
            .pkt_dwords = 5u,
            .a0 = u64(u32(rsi)) | (u64(u32(rdx)) << 32),
            .a1 = u64(u32(rcx)) | (1ull << 32),
            .a2 = u32(rcx),
            .hook_id = 0x1074C50u,
        });
}

void EmitDispatchIndirectRecord(u64 rdi, u64 rsi) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 5u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::DispatchIndirect,
            .pkt_dwords = 3u,
            .a1 = 1u,
            .a2 = u32(rsi),
            .hook_id = 0x1074DE0u,
        });
}

[[nodiscard]] inline bool HookDirectSyncAdvanceEnabled() noexcept {
    static const bool on = !bb_env_off("BB_HOOK_DIRECT_SYNC_ADVANCE");
    return on;
}

inline void AdvanceHookDirectSyncRaw(u64 rdi, u32 bytes, u32 hook_id) noexcept {
    if (HookDirectSyncAdvanceEnabled() && ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(rdi, bytes, hook_id);
    }
}

void ObserveDispatch(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveDispatchCore(kDispatch, r.rdi);
    AdvanceHookDirectSyncRaw(r.rdi, 28u, 0x1076390u);
    EmitDispatchRecord(tag, r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveDispatchFast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveDispatchCore(kDispatch, a->rdi);
    AdvanceHookDirectSyncRaw(a->rdi, 28u, 0x1076390u);
    EmitDispatchRecord(tag, a->rdi, a->rsi, a->rdx, a->rcx);
}

void ObserveDispatchIndirect(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveDispatchCore(kDispatchIndirect, r.rdi);
    EmitDispatchIndirectRecord(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveDispatchIndirectFast(u64, const Core::FastEntryArgs* a) {
    ObserveDispatchCore(kDispatchIndirect, a->rdi);
    EmitDispatchIndirectRecord(a->rdi, a->rsi);
}

u32 XmmU32(const Core::GuestRegisterSnapshot& r, u32 idx) {
    u32 v = 0;
    std::memcpy(&v, r.ymm[idx].data(), sizeof(v));
    return v;
}

void ObserveSetRenderTargetMask(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetRenderTargetMask, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA08Eu, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA08Eu, u32(r.rsi), 0x1072FD0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetRenderTargetMaskFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetRenderTargetMask, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA08Eu, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA08Eu, u32(a->rsi), 0x1072FD0u);
    }
}

void ObserveSetBlendControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetBlendControl, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA1E0u + (u32(r.rsi) & 7u),
                                                     u32(r.rdx) & 0xFFFF1FFFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA1E0u + (u32(r.rsi) & 7u),
                                                u32(r.rdx) & 0xFFFF1FFFu, 0x1073090u);
    }
}
void __attribute__((sysv_abi)) ObserveSetBlendControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetBlendControl, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA1E0u + (u32(a->rsi) & 7u),
                                                     u32(a->rdx) & 0xFFFF1FFFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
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
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        const u32 c[4] = {XmmU32(r, 0), XmmU32(r, 1), XmmU32(r, 2), XmmU32(r, 3)};
        BbGnmHle::GnmHleDirectState::OnSetContextRegRange(r.rdi, 0xA105u, c, 4u, 24u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_blend_color(r.rdi, XmmU32(r, 0), XmmU32(r, 1),
                                                       XmmU32(r, 2), XmmU32(r, 3));
    }
}
void __attribute__((sysv_abi)) ObserveSetBlendColorFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetBlendColor, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        const u32 c[4] = {FastXmmU32(a, 0), FastXmmU32(a, 1), FastXmmU32(a, 2), FastXmmU32(a, 3)};
        BbGnmHle::GnmHleDirectState::OnSetContextRegRange(a->rdi, 0xA105u, c, 4u, 24u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_blend_color(a->rdi, FastXmmU32(a, 0), FastXmmU32(a, 1),
                                                       FastXmmU32(a, 2), FastXmmU32(a, 3));
    }
}

void ObserveSetStencil(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetStencil, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        const u32 v = u32(r.rsi);
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(r.rdi, 0xA10Cu, v, v, 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        const u32 v = u32(r.rsi);
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA10Cu, v, v, 0x1073190u);
    }
}
void __attribute__((sysv_abi)) ObserveSetStencilFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetStencil, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        const u32 v = u32(a->rsi);
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(a->rdi, 0xA10Cu, v, v, 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        const u32 v = u32(a->rsi);
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA10Cu, v, v, 0x1073190u);
    }
}

void ObserveSetDepthStencilControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetDepthStencilControl, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA200u, u32(r.rsi) & 0xC07007FFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA200u, u32(r.rsi) & 0xC07007FFu,
                                                0x10733A0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthStencilControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetDepthStencilControl, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA200u, u32(a->rsi) & 0xC07007FFu,
                                                     12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA200u, u32(a->rsi) & 0xC07007FFu,
                                                0x10733A0u);
    }
}

void ObserveSetPrimitiveType(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetPrimitiveType, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPrimitiveType(r.rdi, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xC242u, u32(r.rsi) & 0x3Fu,
                                                0x1073FE0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPrimitiveTypeFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetPrimitiveType, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPrimitiveType(a->rdi, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xC242u, u32(a->rsi) & 0x3Fu,
                                                0x1073FE0u);
    }
}

void ObserveSetIndexSize(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetIndexSize, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetIndexSize(r.rdi, u32(r.rsi), 8u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_index_size(r.rdi, u32(r.rsi));
    }
}
void __attribute__((sysv_abi)) ObserveSetIndexSizeFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetIndexSize, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetIndexSize(a->rdi, u32(a->rsi), 8u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_index_size(a->rdi, u32(a->rsi));
    }
}

void ObserveSetVgtControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetVgtControl, r.rdi);
    const u32 val =
        (u32(r.rsi) & 0xFFFFu) | ((u32(r.rdx) & 1u) << 16) | ((u32(r.rcx) & 1u) << 20);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA2AAu, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2AAu, val, 0x1075960u);
    }
}
void __attribute__((sysv_abi)) ObserveSetVgtControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetVgtControl, a->rdi);
    const u32 val =
        (u32(a->rsi) & 0xFFFFu) | ((u32(a->rdx) & 1u) << 16) | ((u32(a->rcx) & 1u) << 20);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA2AAu, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2AAu, val, 0x1075960u);
    }
}

void ObserveSetActiveShaderStages(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetActiveShaderStages, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA2D5u, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2D5u, u32(r.rsi), 0x1076030u);
    }
}
void __attribute__((sysv_abi))
ObserveSetActiveShaderStagesFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetActiveShaderStages, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA2D5u, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2D5u, u32(a->rsi), 0x1076030u);
    }
}

void ObserveSetViewport(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetViewport, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetViewport(
            r.rdi, u32(r.rsi), XmmU32(r, 0), XmmU32(r, 1), reinterpret_cast<const u32*>(r.rdx),
            reinterpret_cast<const u32*>(r.rcx), 48u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_viewport(
            r.rdi, u32(r.rsi), XmmU32(r, 0), XmmU32(r, 1),
            reinterpret_cast<const u32*>(r.rdx), reinterpret_cast<const u32*>(r.rcx));
    }
}
void __attribute__((sysv_abi)) ObserveSetViewportFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetViewport, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetViewport(
            a->rdi, u32(a->rsi), FastXmmU32(a, 0), FastXmmU32(a, 1),
            reinterpret_cast<const u32*>(a->rdx), reinterpret_cast<const u32*>(a->rcx), 48u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_viewport(
            a->rdi, u32(a->rsi), FastXmmU32(a, 0), FastXmmU32(a, 1),
            reinterpret_cast<const u32*>(a->rdx), reinterpret_cast<const u32*>(a->rcx));
    }
}

void ObserveSetScreenScissor(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetScreenScissor, r.rdi);
    const u32 tl = (u32(r.rsi) & 0xFFFFu) | ((u32(r.rdx) & 0xFFFFu) << 16);
    const u32 br = (u32(r.rcx) & 0xFFFFu) | ((u32(r.r8) & 0xFFFFu) << 16);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetScreenScissorPacked(r.rdi, tl, br, 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA00Cu, tl, br, 0x1076790u);
    }
}
void __attribute__((sysv_abi)) ObserveSetScreenScissorFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetScreenScissor, a->rdi);
    const u32 tl = (u32(a->rsi) & 0xFFFFu) | ((u32(a->rdx) & 0xFFFFu) << 16);
    const u32 br = (u32(a->rcx) & 0xFFFFu) | ((u32(a->r8) & 0xFFFFu) << 16);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetScreenScissorPacked(a->rdi, tl, br, 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA00Cu, tl, br, 0x1076790u);
    }
}

void ObserveSetDbRenderControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetDbRenderControl, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA000u, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA000u, u32(r.rsi), 0x10769E0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetDbRenderControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetDbRenderControl, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA000u, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA000u, u32(a->rsi), 0x10769E0u);
    }
}

void ObserveSetClipControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetClipControl, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA204u, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA204u, u32(r.rsi), 0x1076B30u);
    }
}
void __attribute__((sysv_abi)) ObserveSetClipControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetClipControl, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA204u, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA204u, u32(a->rsi), 0x1076B30u);
    }
}

void ObserveSetPrimitiveSetup(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetPrimitiveSetup, r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA205u, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA205u, u32(r.rsi), 0x1076E00u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPrimitiveSetupFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetPrimitiveSetup, a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA205u, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA205u, u32(a->rsi), 0x1076E00u);
    }
}

void ObserveSetScanModeControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveStateCore(kSetScanModeControl, r.rdi);
    const u32 val = (u32(r.rsi) & 1u) | ((u32(r.rdx) & 1u) << 1);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA292u, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA292u, val, 0x1077150u);
    }
}
void __attribute__((sysv_abi)) ObserveSetScanModeControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveStateCore(kSetScanModeControl, a->rdi);
    const u32 val = (u32(a->rsi) & 1u) | ((u32(a->rdx) & 1u) << 1);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA292u, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA292u, val, 0x1077150u);
    }
}

void EmitTriggerEventRecord(u64 rdi, u64 rsi) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 2u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::EventWrite,
            .pkt_dwords = 2u,
            .flags = BbCp::ZeroCp::RecFlags::PackEvent(u32(rsi) & 0x3Fu, 0u, true),
            .hook_id = 0x1075DA0u,
        });
}

void EmitWriteAtEndOfPipeRecord(u64 rdi, u64 rsi, u64 rcx, u64 r8, u64 r9) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    const u32 data_sel = u32(r8) & 0x7u;
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 6u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::EventWriteEop,
            .pkt_dwords = 6u,
            .flags = BbCp::ZeroCp::RecFlags::PackEop(data_sel, 0u),
            .a0 = rcx & ~0x7ull,
            .a1 = (data_sel == 1u) ? u64(u32(r9)) : r9,
            .a2 = u32(rsi) & 0x3Fu,
            .hook_id = 0x10778F0u,
        });
}

void EmitWaitOnAddressRecord(u64 rdi, u64 rsi, u64 rdx, u64 rcx, u64 r8) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    const bool is_mem = (rsi > 0xFFFFull);
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 7u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::WaitRegMem,
            .pkt_dwords = 7u,
            .flags = BbCp::ZeroCp::RecFlags::PackWait(u32(rcx) & 0x7u, is_mem, false),
            .a0 = is_mem ? (rsi & 0xFFFFFFFFFFFCull) : (rsi & 0xFFFFull),
            .a1 = u64(u32(r8)) | (u64(u32(rdx)) << 32),
            .a2 = 10u,
            .hook_id = 0x1077B30u,
        });
}

void EmitDmaDataRecord(u64 rdi, u64 rsi, u64 rdx, u64 rcx, u64 r8, u64 r9) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    const u32 dst_sel = u32(rsi) & 0x3u;
    const u32 src_sel = u32(rcx) & 0x3u;
    const bool is_noop = (u32(rdx) == 0x3022Cu);
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 7u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::DmaData,
            .pkt_dwords = 7u,
            .flags = BbCp::ZeroCp::RecFlags::PackDma(dst_sel, src_sel, is_noop),
            .a0 = rdx,
            .a1 = (src_sel == 2u) ? u64(u32(r8)) : r8,
            .a2 = u32(r9) & 0x1FFFFFu,
            .hook_id = 0x1073E60u,
        });
}

void EmitAcquireMemRecord(u64 rdi, u32 hook_id) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 7u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::AcquireMem,
            .pkt_dwords = 7u,
            .hook_id = hook_id,
        });
}

void ObserveTriggerEventCore(u64 rdi, u64 rsi) {
    const u32 ev_type = u32(rsi) & 0x3Fu;
    if (ev_type == 0x1Fu /* SoVgtStreamoutFlush */) {
        ObserveSetLibOnlyCore(rdi);
        if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
            BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(rdi, 8u, true);
        }
        if (ShouldNotifyHookDirectObserver()) {
            BinePs4::GameVk()->observe_hook_advance_raw(rdi, 8u, 0x1075DA0u);
        }
    } else {
        ObserveSyncCore(kTriggerEvent, rdi);
        AdvanceHookDirectSyncRaw(rdi, 8u, 0x1075DA0u);
    }
    EmitTriggerEventRecord(rdi, rsi);
}
void ObserveTriggerEvent(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveTriggerEventCore(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveTriggerEventFast(u64, const Core::FastEntryArgs* a) {
    ObserveTriggerEventCore(a->rdi, a->rsi);
}

void ObserveWriteAtEndOfPipe(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSyncCore(kWriteAtEndOfPipe, r.rdi);
    AdvanceHookDirectSyncRaw(r.rdi, 24u, 0x1075E90u);
    EmitWriteAtEndOfPipeRecord(r.rdi, r.rsi, r.rcx, r.r8, r.r9);
}
void __attribute__((sysv_abi)) ObserveWriteAtEndOfPipeFast(u64, const Core::FastEntryArgs* a) {
    ObserveSyncCore(kWriteAtEndOfPipe, a->rdi);
    AdvanceHookDirectSyncRaw(a->rdi, 24u, 0x1075E90u);
    EmitWriteAtEndOfPipeRecord(a->rdi, a->rsi, a->rcx, a->r8, a->r9);
}

void ObserveWaitOnAddress(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSyncCore(kWaitOnAddress, r.rdi);
    AdvanceHookDirectSyncRaw(r.rdi, 28u, 0x1076030u);
    EmitWaitOnAddressRecord(r.rdi, r.rsi, r.rdx, r.rcx, r.r8);
}
void __attribute__((sysv_abi)) ObserveWaitOnAddressFast(u64, const Core::FastEntryArgs* a) {
    ObserveSyncCore(kWaitOnAddress, a->rdi);
    AdvanceHookDirectSyncRaw(a->rdi, 28u, 0x1076030u);
    EmitWaitOnAddressRecord(a->rdi, a->rsi, a->rdx, a->rcx, a->r8);
}

void ObserveDmaData(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSyncCore(kDmaData, r.rdi);
    AdvanceHookDirectSyncRaw(r.rdi, 28u, 0x1076250u);
    EmitDmaDataRecord(r.rdi, r.rsi, r.rdx, r.rcx, r.r8, r.r9);
}
void __attribute__((sysv_abi)) ObserveDmaDataFast(u64, const Core::FastEntryArgs* a) {
    ObserveSyncCore(kDmaData, a->rdi);
    AdvanceHookDirectSyncRaw(a->rdi, 28u, 0x1076250u);
    EmitDmaDataRecord(a->rdi, a->rsi, a->rdx, a->rcx, a->r8, a->r9);
}

void ObserveFlushShaderCachesAndWait(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSyncCore(kFlushShaderCachesAndWait, r.rdi);
    AdvanceHookDirectSyncRaw(r.rdi, 28u, 0x1075E10u);
    EmitAcquireMemRecord(r.rdi, 0x1075E10u);
}
void __attribute__((sysv_abi))
ObserveFlushShaderCachesAndWaitFast(u64, const Core::FastEntryArgs* a) {
    ObserveSyncCore(kFlushShaderCachesAndWait, a->rdi);
    AdvanceHookDirectSyncRaw(a->rdi, 28u, 0x1075E10u);
    EmitAcquireMemRecord(a->rdi, 0x1075E10u);
}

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
    ObserveSetVsharpGfx4Core(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetVsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetVsharpGfx4Core(a->rdi, a->rsi, a->rdx, a->rcx);
}

void ObserveSetTsharpGfx4(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetTsharpGfx4Core(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetTsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetTsharpGfx4Core(a->rdi, a->rsi, a->rdx, a->rcx);
}

void ObserveSetSsharpGfx4(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetSsharpGfx4Core(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveSetSsharpGfx4Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetSsharpGfx4Core(a->rdi, a->rsi, a->rdx, a->rcx);
}

// ---- R2.1: Additional libGnm DCB hooks (generic API, no game-specific logic) ----------------

void ObserveSetUserData(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    const u32 val = u32(r.rcx);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(r.rdi, u32(r.rsi), u32(r.rdx), &val, 1u,
                                                         12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(r.rdi, 12u, u32(r.rsi), u32(r.rdx), 1u, &val,
                                                     0x1076420u);
    }
}
void __attribute__((sysv_abi)) ObserveSetUserDataFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    const u32 val = u32(a->rcx);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(a->rdi, u32(a->rsi), u32(a->rdx), &val, 1u,
                                                         12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(a->rdi, 12u, u32(a->rsi), u32(a->rdx), 1u,
                                                     &val, 0x1076420u);
    }
}

void ObserveSetUserDataRegion(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    const u32 start_slot = u32(r.rdx);
    const u32 count = u32(r.r8);
    const u32 packet_bytes =
        (r.rcx != 0u && count != 0u && start_slot < 16u && start_slot + count <= 16u)
            ? (4u + count) * 4u
            : 0u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (packet_bytes != 0u) {
            BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
                r.rdi, u32(r.rsi), start_slot, reinterpret_cast<const u32*>(r.rcx), count,
                packet_bytes);
        }
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            r.rdi, packet_bytes, u32(r.rsi), start_slot, count,
            reinterpret_cast<const u32*>(r.rcx), 0x10764A0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetUserDataRegionFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    const u32 start_slot = u32(a->rdx);
    const u32 count = u32(a->r8);
    const u32 packet_bytes =
        (a->rcx != 0u && count != 0u && start_slot < 16u && start_slot + count <= 16u)
            ? (4u + count) * 4u
            : 0u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (packet_bytes != 0u) {
            BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
                a->rdi, u32(a->rsi), start_slot, reinterpret_cast<const u32*>(a->rcx), count,
                packet_bytes);
        }
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            a->rdi, packet_bytes, u32(a->rsi), start_slot, count,
            reinterpret_cast<const u32*>(a->rcx), 0x10764A0u);
    }
}

void ObserveSetCbControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    const u32 val = ((u32(r.rdx) << 16) & 0xFF0000u) | ((u32(r.rsi) << 4) & 0x70u);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA202u, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA202u, val, 0x1073320u);
    }
}
void __attribute__((sysv_abi)) ObserveSetCbControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    const u32 val = ((u32(a->rdx) << 16) & 0xFF0000u) | ((u32(a->rsi) << 4) & 0x70u);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA202u, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA202u, val, 0x1073320u);
    }
}

void ObserveSetStencilOpControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA10Bu, u32(r.rsi) & 0x00FFFFFFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA10Bu, u32(r.rsi) & 0x00FFFFFFu,
                                                0x1073400u);
    }
}
void __attribute__((sysv_abi)) ObserveSetStencilOpControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA10Bu, u32(a->rsi) & 0x00FFFFFFu,
                                                     12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA10Bu, u32(a->rsi) & 0x00FFFFFFu,
                                                0x1073400u);
    }
}

void ObserveSetDepthStencilDisable(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA200u, 0u, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA200u, 0u, 0x10734C0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthStencilDisableFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA200u, 0u, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA200u, 0u, 0x10734C0u);
    }
}

void ObserveSetDepthBoundsRange(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(r.rdi, 0xA008u, XmmU32(r, 0), XmmU32(r, 1),
                                                         16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA008u, XmmU32(r, 0),
                                                    XmmU32(r, 1), 0x1073520u);
    }
}
void __attribute__((sysv_abi)) ObserveSetDepthBoundsRangeFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(a->rdi, 0xA008u, FastXmmU32(a, 0),
                                                         FastXmmU32(a, 1), 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA008u, FastXmmU32(a, 0),
                                                    FastXmmU32(a, 1), 0x1073520u);
    }
}

void ObserveSetViewportScissor(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x1073840u);
    }
}
void __attribute__((sysv_abi)) ObserveSetViewportScissorFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x1073840u);
    }
}

void ObserveSetIndexOffset(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA102u, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA102u, u32(r.rsi), 0x1074040u);
    }
}
void __attribute__((sysv_abi)) ObserveSetIndexOffsetFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA102u, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA102u, u32(a->rsi), 0x1074040u);
    }
}

void ObserveSetNumInstances(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetNumInstances(r.rdi, u32(r.rsi), 8u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_num_instances(r.rdi, u32(r.rsi));
    }
}
void __attribute__((sysv_abi)) ObserveSetNumInstancesFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetNumInstances(a->rdi, u32(a->rsi), 8u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_num_instances(a->rdi, u32(a->rsi));
    }
}

void ObserveSetVertexQuantization(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    const u32 val = (u32(r.rsi) & 3u) | ((u32(r.rdx) & 7u) << 2) | ((u32(r.rcx) & 3u) << 5);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA2F9u, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2F9u, val, 0x1076560u);
    }
}
void __attribute__((sysv_abi))
ObserveSetVertexQuantizationFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    const u32 val = (u32(a->rsi) & 3u) | ((u32(a->rdx) & 7u) << 2) | ((u32(a->rcx) & 3u) << 5);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA2F9u, val, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2F9u, val, 0x1076560u);
    }
}

void ObserveSetViewportTransformControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA206u, u32(r.rsi) & 0xF3Fu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA206u, u32(r.rsi) & 0xF3Fu,
                                                0x1076980u);
    }
}
void __attribute__((sysv_abi))
ObserveSetViewportTransformControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA206u, u32(a->rsi) & 0xF3Fu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA206u, u32(a->rsi) & 0xF3Fu,
                                                0x1076980u);
    }
}

void ObserveSetDbCountControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x1076AB0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetDbCountControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x1076AB0u);
    }
}

void ObserveSetLineWidth(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA282u, u32(r.rsi) & 0xFFFFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA282u, u32(r.rsi) & 0xFFFFu,
                                                0x1076E60u);
    }
}
void __attribute__((sysv_abi)) ObserveSetLineWidthFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA282u, u32(a->rsi) & 0xFFFFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA282u, u32(a->rsi) & 0xFFFFu,
                                                0x1076E60u);
    }
}

void ObserveSetPolygonOffsetClamp(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA2DFu, XmmU32(r, 0), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2DFu, XmmU32(r, 0), 0x1076FA0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetPolygonOffsetClampFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA2DFu, FastXmmU32(a, 0), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2DFu, FastXmmU32(a, 0),
                                                0x1076FA0u);
    }
}

void ObserveSetPolygonOffsetZFormat(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA2DEu, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2DEu, u32(r.rsi), 0x1077000u);
    }
}
void __attribute__((sysv_abi))
ObserveSetPolygonOffsetZFormatFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA2DEu, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2DEu, u32(a->rsi), 0x1077000u);
    }
}

void ObserveSetPolygonOffsetFront(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(r.rdi, 0xA2E0u, XmmU32(r, 0), XmmU32(r, 1),
                                                         16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA2E0u, XmmU32(r, 0),
                                                    XmmU32(r, 1), 0x1077070u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPolygonOffsetFrontFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(a->rdi, 0xA2E0u, FastXmmU32(a, 0),
                                                         FastXmmU32(a, 1), 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA2E0u, FastXmmU32(a, 0),
                                                    FastXmmU32(a, 1), 0x1077070u);
    }
}

void ObserveSetPolygonOffsetBack(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(r.rdi, 0xA2E2u, XmmU32(r, 0), XmmU32(r, 1),
                                                         16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA2E2u, XmmU32(r, 0),
                                                    XmmU32(r, 1), 0x10770E0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPolygonOffsetBackFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(a->rdi, 0xA2E2u, FastXmmU32(a, 0),
                                                         FastXmmU32(a, 1), 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA2E2u, FastXmmU32(a, 0),
                                                    FastXmmU32(a, 1), 0x10770E0u);
    }
}

void ObserveSetAaSampleCount(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x10771C0u);
    }
}
void __attribute__((sysv_abi)) ObserveSetAaSampleCountFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x10771C0u);
    }
}

void ObserveSetVsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetVsShader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                   u32(r.rdx), false, 116u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), false);
    }
}
void __attribute__((sysv_abi)) ObserveSetVsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetVsShader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                   u32(a->rdx), false, 116u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), false);
    }
}

void ObserveUpdateVsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetVsShader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                   u32(r.rdx), true, 116u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), true);
    }
}
void __attribute__((sysv_abi)) ObserveUpdateVsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetVsShader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                   u32(a->rdx), true, 116u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_vs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), true);
    }
}

void ObserveSetPsShader350(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPsShader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                   false, sdk350, 160u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), false, sdk350, 160u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPsShader350Fast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPsShader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                   false, sdk350, 160u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), false, sdk350, 160u);
    }
}

void ObserveUpdatePsShader350(u32 tag, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPsShader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                   true, sdk350, 160u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), true, sdk350, 160u);
    }
}
void __attribute__((sysv_abi))
ObserveUpdatePsShader350Fast(u64 tag, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    const bool sdk350 = BbGnmLib::MatchedSdk(tag) >= 0x03500000u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPsShader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                   true, sdk350, 160u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_ps_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), true, sdk350, 160u);
    }
}

void ObserveSetEsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetEsShader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                   u32(r.rdx), 80u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_es_shader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                      u32(r.rdx), 0);
    }
}
void __attribute__((sysv_abi)) ObserveSetEsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetEsShader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                   u32(a->rdx), 80u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_es_shader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                      u32(a->rdx), 0);
    }
}

void ObserveSetHsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), false);
    }
}
void __attribute__((sysv_abi)) ObserveSetHsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), false);
    }
}

void ObserveUpdateHsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            r.rdi, reinterpret_cast<const u32*>(r.rsi), u32(r.rdx), true);
    }
}
void __attribute__((sysv_abi)) ObserveUpdateHsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_hs_shader(
            a->rdi, reinterpret_cast<const u32*>(a->rsi), u32(a->rdx), true);
    }
}

void ObserveSetLsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetLsShader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                   u32(r.rdx), 92u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_ls_shader(r.rdi, reinterpret_cast<const u32*>(r.rsi),
                                                      u32(r.rdx), 0);
    }
}
void __attribute__((sysv_abi)) ObserveSetLsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetLsShader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                   u32(a->rdx), 92u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_ls_shader(a->rdi, reinterpret_cast<const u32*>(a->rsi),
                                                      u32(a->rdx), 0);
    }
}

void ObserveSetCsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetCsShader(r.rdi, reinterpret_cast<const u32*>(r.rsi), 0u,
                                                   100u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 100u, 0x1075840u);
    }
}
void __attribute__((sysv_abi)) ObserveSetCsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetCsShader(a->rdi, reinterpret_cast<const u32*>(a->rsi), 0u,
                                                   100u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 100u, 0x1075840u);
    }
}

void EmitSetPredicationRecord(u64 rdi, u64 rsi) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 3u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::SetPredication,
            .pkt_dwords = 3u,
            .a0 = rsi & ~0x3ull,
            .hook_id = 0x1077570u,
        });
}

void ObserveSetPredication(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPredication(r.rdi, r.rsi != 0 ? 1u : 0u, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_predication(r.rdi, r.rsi != 0 ? 1u : 0u);
    }
    EmitSetPredicationRecord(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveSetPredicationFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPredication(a->rdi, a->rsi != 0 ? 1u : 0u, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_predication(a->rdi, a->rsi != 0 ? 1u : 0u);
    }
    EmitSetPredicationRecord(a->rdi, a->rsi);
}

void ObserveWaitForGraphicsWrites(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(r.rdi, 28u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 28u, 0x1077F40u);
    }
    EmitAcquireMemRecord(r.rdi, 0x1077F40u);
}
void __attribute__((sysv_abi))
ObserveWaitForGraphicsWritesFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(a->rdi, 28u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 28u, 0x1077F40u);
    }
    EmitAcquireMemRecord(a->rdi, 0x1077F40u);
}

void ObserveInitDefaultHwState(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSyncCore(kTriggerEvent, r.rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 0u, 0x10728D0u);
    }
}
void __attribute__((sysv_abi)) ObserveInitDefaultHwStateFast(u64, const Core::FastEntryArgs* a) {
    ObserveSyncCore(kTriggerEvent, a->rdi);
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 0u, 0x10728D0u);
    }
}

#define BB_DCB_SYNC_CLOSE_ADVANCE(Name, Bytes, HookId, RecKind)                                    \
    void Observe##Name(u32, const Core::GuestRegisterSnapshot& r) {                                \
        if ((BinePs4::GameVk()->enabled() != 0)) {                                                 \
            BinePs4::GameVk()->close_dcb_span(r.rdi, 0u, 0u);                                      \
        }                                                                                          \
        if (ShouldNotifyHookDirectObserver()) {                                                    \
            BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, Bytes, HookId);                     \
        }                                                                                          \
        if (BbCp::ZeroCp::RecordsCaptureWanted()) {                                                \
            BbCp::ZeroCp::EmitDcbHookRecord(                                                       \
                r.rdi, (Bytes) / 4u,                                                               \
                BbCp::ZeroCp::DcbNonDrawRecord{                                                    \
                    .kind = BbCp::ZeroCp::NonDrawKind::RecKind,                                    \
                    .pkt_dwords = static_cast<u8>((Bytes) / 4u),                                   \
                    .hook_id = HookId,                                                             \
                });                                                                                \
        }                                                                                          \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##Name##Fast(u64, const Core::FastEntryArgs* a) {        \
        if ((BinePs4::GameVk()->enabled() != 0)) {                                                 \
            BinePs4::GameVk()->close_dcb_span(a->rdi, 0u, 0u);                                     \
        }                                                                                          \
        if (ShouldNotifyHookDirectObserver()) {                                                    \
            BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, Bytes, HookId);                    \
        }                                                                                          \
        if (BbCp::ZeroCp::RecordsCaptureWanted()) {                                                \
            BbCp::ZeroCp::EmitDcbHookRecord(                                                       \
                a->rdi, (Bytes) / 4u,                                                              \
                BbCp::ZeroCp::DcbNonDrawRecord{                                                    \
                    .kind = BbCp::ZeroCp::NonDrawKind::RecKind,                                    \
                    .pkt_dwords = static_cast<u8>((Bytes) / 4u),                                   \
                    .hook_id = HookId,                                                             \
                });                                                                                \
        }                                                                                          \
    }

BB_DCB_SYNC_CLOSE_ADVANCE(WaitOnCe, 8u, 0x10781D0u, WaitOnCe)
BB_DCB_SYNC_CLOSE_ADVANCE(IncrementDeCounter, 8u, 0x1078220u, IncrementDe)
BB_DCB_SYNC_CLOSE_ADVANCE(PrepareFlip, 256u, 0x10784A0u, PrepareFlip)
#undef BB_DCB_SYNC_CLOSE_ADVANCE

#define BB_DCB_ADVANCE_ONLY_HANDLER(Name, Bytes, HookId)                                           \
    void Observe##Name(u32, const Core::GuestRegisterSnapshot& r) {                                \
        ObserveSetLibOnlyCore(r.rdi);                                                              \
        if (ShouldNotifyHookDirectObserver()) {                                                    \
            BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, Bytes, HookId);                     \
        }                                                                                          \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##Name##Fast(u64, const Core::FastEntryArgs* a) {        \
        ObserveSetLibOnlyCore(a->rdi);                                                             \
        if (ShouldNotifyHookDirectObserver()) {                                                    \
            BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, Bytes, HookId);                    \
        }                                                                                          \
    }

BB_DCB_ADVANCE_ONLY_HANDLER(SetScratchSize, 12u, 0x1072ED0u)

void EmitPrefetchIntoL2Record(u64 rdi) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    BbCp::ZeroCp::EmitDcbHookRecord(
        rdi, 7u,
        BbCp::ZeroCp::DcbNonDrawRecord{
            .kind = BbCp::ZeroCp::NonDrawKind::DmaData,
            .pkt_dwords = 7u,
            .flags = BbCp::ZeroCp::RecFlags::PackDma(0u, 3u, true),
            .a0 = 0x3022Cu,
            .hook_id = 0x1073F50u,
        });
}
void ObservePrefetchIntoL2(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(r.rdi, 28u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 28u, 0x1073F50u);
    }
    EmitPrefetchIntoL2Record(r.rdi);
}
void __attribute__((sysv_abi)) ObservePrefetchIntoL2Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnAdvanceNoReg(a->rdi, 28u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 28u, 0x1073F50u);
    }
    EmitPrefetchIntoL2Record(a->rdi);
}
BB_DCB_ADVANCE_ONLY_HANDLER(SetHardwareScreenOffset, 12u, 0x1073650u)
BB_DCB_ADVANCE_ONLY_HANDLER(SetGuardBandClip, 24u, 0x10736D0u)
BB_DCB_ADVANCE_ONLY_HANDLER(SetGuardBandDiscard, 24u, 0x1073750u)
void ObserveSetVertexReuseEnable(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(r.rdi, 0xA2A8u, u32(r.rsi), u32(r.rdx),
                                                         16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(r.rdi, 16u, 0xA2A8u, u32(r.rsi), u32(r.rdx),
                                                    0x1074F90u);
    }
}
void __attribute__((sysv_abi))
ObserveSetVertexReuseEnableFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextRegPair(a->rdi, 0xA2A8u, u32(a->rsi), u32(a->rdx),
                                                         16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg_pair(a->rdi, 16u, 0xA2A8u, u32(a->rsi), u32(a->rdx),
                                                    0x1074F90u);
    }
}

BB_DCB_ADVANCE_ONLY_HANDLER(SetCentroidPriority, 16u, 0x1077350u)
BB_DCB_ADVANCE_ONLY_HANDLER(SetCentroidPriorityInternal, 88u, 0x10773B0u)
#undef BB_DCB_ADVANCE_ONLY_HANDLER

void ObserveSetPsShaderUsage(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    const u32 count = u32(r.rdx);
    const u32 packet_bytes = (count != 0 && count <= 32u) ? (2u + count) * 4u : 0u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (packet_bytes != 0u) {
            BbGnmHle::GnmHleDirectState::OnSetPsShaderUsage(
                r.rdi, reinterpret_cast<const u32*>(r.rsi), count, packet_bytes);
        }
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            r.rdi, packet_bytes, 0u, 0u, count, reinterpret_cast<const u32*>(r.rsi), 0x1075000u);
    }
}
void __attribute__((sysv_abi)) ObserveSetPsShaderUsageFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    const u32 count = u32(a->rdx);
    const u32 packet_bytes = (count != 0 && count <= 32u) ? (2u + count) * 4u : 0u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (packet_bytes != 0u) {
            BbGnmHle::GnmHleDirectState::OnSetPsShaderUsage(
                a->rdi, reinterpret_cast<const u32*>(a->rsi), count, packet_bytes);
        }
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            a->rdi, packet_bytes, 0u, 0u, count, reinterpret_cast<const u32*>(a->rsi), 0x1075000u);
    }
}

void ObserveSetAlphaToMaskControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA2DCu, u32(r.rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA2DCu, u32(r.rsi), 0x1073030u);
    }
}
void __attribute__((sysv_abi))
ObserveSetAlphaToMaskControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA2DCu, u32(a->rsi), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA2DCu, u32(a->rsi), 0x1073030u);
    }
}

void ObserveSetDepthEqaaControl(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA201u, u32(r.rsi) & 0x0F3F7777u, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA201u, u32(r.rsi) & 0x0F3F7777u,
                                                0x1073460u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthEqaaControlFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA201u, u32(a->rsi) & 0x0F3F7777u,
                                                     12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA201u, u32(a->rsi) & 0x0F3F7777u,
                                                0x1073460u);
    }
}

void ObserveSetDepthClearValue(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA00Bu, XmmU32(r, 0), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA00Bu, XmmU32(r, 0), 0x1073590u);
    }
}
void __attribute__((sysv_abi))
ObserveSetDepthClearValueFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA00Bu, FastXmmU32(a, 0), 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA00Bu, FastXmmU32(a, 0),
                                                0x1073590u);
    }
}

void ObserveSetStencilClearValue(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(r.rdi, 0xA00Au, u32(r.rsi) & 0xFFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(r.rdi, 12u, 0xA00Au, u32(r.rsi) & 0xFFu,
                                                0x10735F0u);
    }
}
void __attribute__((sysv_abi))
ObserveSetStencilClearValueFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetContextReg(a->rdi, 0xA00Au, u32(a->rsi) & 0xFFu, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_reg(a->rdi, 12u, 0xA00Au, u32(a->rsi) & 0xFFu,
                                                0x10735F0u);
    }
}

// ---- Stage 2 (Patch v3): `dcb.drawIndex(inline)?`, `ccb.*`, and `dispatch.*` hooks ----------

// 0x10740a0: DrawCommandBuffer::drawIndexInline(void* inlineIndices [rdx], u32 indicesSizeInBytes [ecx], u32 indexCount [esi])
// Disassembled System V ABI: rdi=dcb, esi=indexCount, rdx=inlineIndices, ecx=indicesSizeInBytes.
// Reserves `((indicesSizeInBytes + 3) >> 2) + 10` dwords: `(2 + inline_dwords)`-dword NOP with
// payload `0x68750000` and inline index buffer at `cmdptr + 8`, followed by 6-dword `DRAW_INDEX_2`
// at `draw_cmdptr = cmdptr + (2 + inline_dwords) * 4`.
void ObserveDrawIndexInlineCore(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const DcbState st = TrackDcb(rdi, kDrawIndex);
    const u32 index_count = u32(rsi);
    const u32 indices_bytes = u32(rcx);
    if (rdx == 0 || indices_bytes == 0 || indices_bytes > 65536u) {
        if ((BinePs4::GameVk()->enabled() != 0)) {
            BinePs4::GameVk()->observe_dcb_range(rdi, st.beginptr, st.endptr, st.cmdptr);
        }
        if (ShouldNotifyHookDirectObserver()) {
            BinePs4::GameVk()->observe_hook_advance_raw(rdi, 0u, 0x10740A0u);
        }
        g_draw_calls.fetch_add(1, std::memory_order_relaxed);
        FinishSample(sampled, start);
        return;
    }
    const u32 inline_dwords = (indices_bytes + 3u) >> 2;
    const u32 inline_nop_dwords = 2u + inline_dwords;
    const u64 reserve_bytes = u64(inline_nop_dwords + 8u) * 4ull;
    const bool fits = st.cmdptr != 0 && st.endptr >= st.cmdptr &&
                      (st.endptr - st.cmdptr) >= reserve_bytes;
    const u64 inline_ib_addr = fits ? (st.cmdptr + 8ull) : 0ull;
    const u64 draw_pkt_addr = st.cmdptr + u64(inline_nop_dwords) * 4ull;

    if (BbGnmBuildCensus::Enabled() && fits) {
        BbGnmBuildCensus::ObserveDraw(reinterpret_cast<const u32*>(draw_pkt_addr));
    }
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->observe_dcb_draw(rdi, 3u /*drawIndexInline*/, st.beginptr, st.endptr,
                                             st.cmdptr, inline_ib_addr, index_count,
                                             inline_nop_dwords);
    }
    if (fits && BbGameAsync::ProducerWanted()) {
        BbGameAsync::ObserveDrawAt(rdi, draw_pkt_addr);
    }
    if (fits && inline_ib_addr != 0) {
        BbGnmAdmitContracts::NoteCbAllocSlice(inline_ib_addr, indices_bytes);
        BbGnmObjects::PublishTransientBuffer(inline_ib_addr & ~1ull, indices_bytes);
        if (BbGnmConsts::SliceTracking()) {
            BbGnmConsts::NoteSlice(inline_ib_addr, indices_bytes, BbGnmConsts::Origin::CbAlloc);
        }
    }
    g_draw_calls.fetch_add(1, std::memory_order_relaxed);
    FinishSample(sampled, start);
}

void ObserveDrawIndexInline(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveDrawIndexInlineCore(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveDrawIndexInlineFast(u64, const Core::FastEntryArgs* a) {
    ObserveDrawIndexInlineCore(a->rdi, a->rsi, a->rdx, a->rcx);
}

// 0x1078670 / 0x108b330 / 0x108b3b0: callCommandBuffer / chainCommandBuffer (4 dwords: INDIRECT_BUFFER)
void ObserveIndirectBufferCallCore(u64 rdi, u64 rsi, u64 rdx, bool chain, u32 hook_id) {
    if ((BinePs4::GameVk()->enabled() != 0)) {
        BinePs4::GameVk()->close_dcb_span(rdi, 0u, 0u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        // Leave expected_next_cmdptr at cmdptr (0 bytes) so WalkPm4Gap sees Op::IndirectBuffer and marks shadow_lost.
        BinePs4::GameVk()->observe_hook_advance_raw(rdi, 0u, hook_id);
    }
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 4u,
            BbCp::ZeroCp::GnmHookRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::IndirectBufferCall,
                .pkt_dwords = 4u,
                .flags = static_cast<std::uint16_t>(chain ? 1u : 0u),
                .a0 = rsi & ~0x3ull,
                .a2 = u32(rdx) & 0xFFFFFu,
                .hook_id = hook_id,
            });
    }
}

void ObserveDcbCallCommandBuffer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveIndirectBufferCallCore(r.rdi, r.rsi, r.rdx, false, 0x1078670u);
}
void __attribute__((sysv_abi)) ObserveDcbCallCommandBufferFast(u64, const Core::FastEntryArgs* a) {
    ObserveIndirectBufferCallCore(a->rdi, a->rsi, a->rdx, false, 0x1078670u);
}

// ---- ConstantCommandBuffer (`ccb.*`, `0x11fd190..0x11fd850`) ---------------------------------

// 0x11fd190: ccb.incrementCeCounter (2 dwords: Op::IncrementCeCounter, body=1)
void ObserveCcbIncrementCeCore(u64 rdi, u32 inc_val, u32 hook_id) {
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            rdi, 2u,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::IncrementCeCounter,
                .pkt_dwords = 2u,
                .a2 = inc_val,
                .hook_id = hook_id,
            });
    }
}
void ObserveCcbIncrementCe(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveCcbIncrementCeCore(r.rdi, 1u, 0x11FD190u);
}
void __attribute__((sysv_abi)) ObserveCcbIncrementCeFast(u64, const Core::FastEntryArgs* a) {
    ObserveCcbIncrementCeCore(a->rdi, 1u, 0x11FD190u);
}

// 0x11fd1e0: ccb.incrementCeCounterForDispatchDraw? (2 dwords: Op::IncrementCeCounter, body=3)
void ObserveCcbIncrementCeDispatchDraw(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveCcbIncrementCeCore(r.rdi, 3u, 0x11FD1E0u);
}
void __attribute__((sysv_abi))
ObserveCcbIncrementCeDispatchDrawFast(u64, const Core::FastEntryArgs* a) {
    ObserveCcbIncrementCeCore(a->rdi, 3u, 0x11FD1E0u);
}

// 0x11fd230: ccb.waitOnDeCounterDiff(u32 diff [esi]) (2 dwords: Op::WaitOnDeCounterDiff)
void ObserveCcbWaitOnDeCounterDiffCore(u64 rdi, u64 rsi) {
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            rdi, 2u,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::WaitOnDeCounterDiff,
                .pkt_dwords = 2u,
                .a2 = u32(rsi),
                .hook_id = 0x11FD230u,
            });
    }
}
void ObserveCcbWaitOnDeCounterDiff(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveCcbWaitOnDeCounterDiffCore(r.rdi, r.rsi);
}
void __attribute__((sysv_abi))
ObserveCcbWaitOnDeCounterDiffFast(u64, const Core::FastEntryArgs* a) {
    ObserveCcbWaitOnDeCounterDiffCore(a->rdi, a->rsi);
}

// 0x11fd280 (labeled "ccb.writeToCpRam?" in gnm_names.txt; disassembly + DUMP_CONST_RAM/3 prove
// actual `ConstantCommandBuffer::cpRamDump(void* dstGpuAddr [rsi], u32 srcByteOff [edx], u32 dwSize [ecx])`):
// Bounds check: if `u16(edx) > 0xBFFF || (u64(u32(ecx)) << 2) > 0xC000 || u16(edx) + (u64(u32(ecx)) << 2) > 0xC000`,
// zeroes `dwSize = 0` and still emits the 5-dword `Op::DumpConstRam` packet.
void ObserveCcbDumpConstRamCore(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    const u32 ram_off = u32(rdx) & 0xFFFFu;
    u32 dw_size = u32(rcx);
    if (ram_off > 0xBFFFu || (u64(dw_size) << 2) > 0xC000ull ||
        u64(ram_off) + (u64(dw_size) << 2) > 0xC000ull) {
        dw_size = 0u;
    }
    if (dw_size != 0u && rsi != 0ull) {
        BbGnmObjects::PublishTransientBuffer(rsi & ~0x3ull, dw_size * 4u);
    }
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            rdi, 5u,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::DumpConstRam,
                .pkt_dwords = 5u,
                .a0 = rsi & 0xFFFFFFFFFFFFull,
                .a1 = ram_off,
                .a2 = dw_size & 0x7FFFu,
                .hook_id = 0x11FD280u,
            });
    }
}
void ObserveCcbDumpConstRam(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveCcbDumpConstRamCore(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveCcbDumpConstRamFast(u64, const Core::FastEntryArgs* a) {
    ObserveCcbDumpConstRamCore(a->rdi, a->rsi, a->rdx, a->rcx);
}

// 0x11fd320 (labeled "ccb.cpRamDump?" in gnm_names.txt; disassembly proves actual
// `ConstantCommandBuffer::writeToCpRam(u32 dstByteOff [esi], const void* src [rdx], u32 dwSize [ecx])`):
// Bounds check: `u16(esi) <= 0xBFFF && dwSize > 0 && (u64(dwSize) << 2) <= 0xC000 && u16(esi) + (u64(dwSize) << 2) <= 0xC000`.
// Emits `(2 + dwSize)`-dword `Op::WriteConstRam` packet (or early-outs if `dwSize == 0` / out of bounds).
void ObserveCcbWriteConstRamCore(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    const u32 byte_off = u32(rsi) & 0xFFFFu;
    const u32 dw_size = u32(rcx);
    if (dw_size == 0u || rdx == 0ull || byte_off > 0xBFFFu || (u64(dw_size) << 2) > 0xC000ull ||
        u64(byte_off) + (u64(dw_size) << 2) > 0xC000ull) {
        return;
    }
    u32 w0 = 0;
    u32 w1 = 0;
    std::memcpy(&w0, reinterpret_cast<const void*>(rdx), sizeof(u32));
    if (dw_size >= 2u) {
        std::memcpy(&w1, reinterpret_cast<const void*>(rdx + 4u), sizeof(u32));
    }
    const u32 needed = 2u + dw_size;
    BbCp::ZeroCp::EmitCcbHookRecord(
        rdi, needed,
        BbCp::ZeroCp::CcbHookRecord{
            .kind = BbCp::ZeroCp::CcbOpKind::WriteConstRam,
            .pkt_dwords = static_cast<u8>(needed > 255u ? 255u : needed),
            .flags = 0u,
            .a0 = u64(w0) | (u64(w1) << 32),
            .a1 = byte_off,
            .a2 = dw_size,
            .hook_id = 0x11FD320u,
        });
}
void ObserveCcbWriteConstRam(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveCcbWriteConstRamCore(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveCcbWriteConstRamFast(u64, const Core::FastEntryArgs* a) {
    ObserveCcbWriteConstRamCore(a->rdi, a->rsi, a->rdx, a->rcx);
}

// 0x11fd3e0 (26 call sites in Bloodborne): `ConstantCommandBuffer::allocateCpRamWrite(u32 dstByteOff [esi], u32 dwSize [edx])`
// Checks `(esi & ~0xFFFCu) == 0 && u16(esi) <= 0xBFFF && edx > 0 && edx <= 0x3000 && u16(esi) + edx*4 <= 0xC000`.
// Emits `(2 + dwSize)`-dword `Op::WriteConstRam` header and returns `cmdptr + 8` for inline caller fill.
void ObserveCcbAllocateCpRamWriteCore(u64 rdi, u64 rsi, u64 rdx) {
    if (!BbCp::ZeroCp::RecordsCaptureWanted()) {
        return;
    }
    const u32 byte_off = u32(rsi);
    const u32 dw_size = u32(rdx);
    if ((byte_off & ~0xFFFCu) != 0u || byte_off > 0xBFFFu || dw_size == 0u || dw_size > 0x3000u ||
        u64(byte_off) + u64(dw_size) * 4ull > 0xC000ull) {
        return;
    }
    const u32 needed = 2u + dw_size;
    BbCp::ZeroCp::EmitCcbHookRecord(
        rdi, needed,
        BbCp::ZeroCp::CcbHookRecord{
            .kind = BbCp::ZeroCp::CcbOpKind::WriteConstRam,
            .pkt_dwords = static_cast<u8>(needed > 255u ? 255u : needed),
            .flags = 1u, // payload written inline by caller after allocateCpRamWrite returns
            .a0 = 0ull,
            .a1 = byte_off,
            .a2 = dw_size,
            .hook_id = 0x11FD3E0u,
        });
}
void ObserveCcbAllocateCpRamWrite(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveCcbAllocateCpRamWriteCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi))
ObserveCcbAllocateCpRamWriteFast(u64, const Core::FastEntryArgs* a) {
    ObserveCcbAllocateCpRamWriteCore(a->rdi, a->rsi, a->rdx);
}

// 0x11fd4a0: ccb.insertNop(u32 numDwords [esi]) & 0x11fd750: ccb.embedData(u32 dwords [esi])
// Pure NOPs in CCB (ignored by DecodePm4CcbPacket, tracked for rollover hazard only if needed).
void ObserveCcbNoop(u32, const Core::GuestRegisterSnapshot&) {}
void __attribute__((sysv_abi)) ObserveCcbNoopFast(u64, const Core::FastEntryArgs*) {}

// 0x11fd850: ccb.callCommandBuffer(void* cbBaseAddr [rsi], u64 cbSizeInDwords [rdx]) -> INDIRECT_BUFFER_CONST (4 dw)
void ObserveCcbCallCommandBufferCore(u64 rdi, u64 rsi, u64 rdx) {
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitCcbHookRecord(
            rdi, 4u,
            BbCp::ZeroCp::CcbHookRecord{
                .kind = BbCp::ZeroCp::CcbOpKind::IndirectBufferConst,
                .pkt_dwords = 4u,
                .flags = 0u,
                .a0 = rsi & ~0x3ull,
                .a2 = u32(rdx) & 0xFFFFFu,
                .hook_id = 0x11FD850u,
            });
    }
}
void ObserveCcbCallCommandBuffer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveCcbCallCommandBufferCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveCcbCallCommandBufferFast(u64, const Core::FastEntryArgs* a) {
    ObserveCcbCallCommandBufferCore(a->rdi, a->rsi, a->rdx);
}

// ---- DispatchCommandBuffer (`dispatch.*`, `0x108a150..0x108ba70`) ----------------------------

void CloseAndAdvanceAcb(u64 rdi, u32 bytes, u32 hook_id) {
    const auto* const gvk = BinePs4::GameVk();
    if (GameVkEnabledFast(gvk)) {
        gvk->close_dcb_span(rdi, 0u, 0u);
    }
    if (HookDirectEnabledFast(gvk)) {
        gvk->observe_hook_advance_raw(rdi, bytes, hook_id);
    }
}

// 0x108a350: dispatch.dispatch(u32 x [esi], u32 y [edx], u32 z [ecx]) -> 5-dw DISPATCH_DIRECT + 2-dw NOP (28B)
void ObserveAcbDispatchCore(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    CloseAndAdvanceAcb(rdi, 28u, 0x108A350u);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 7u,
            BbCp::ZeroCp::GnmHookRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::DispatchDirect,
                .pkt_dwords = 5u,
                .a0 = u64(u32(rsi)) | (u64(u32(rdx)) << 32),
                .a1 = u64(u32(rcx)) | (1ull << 32),
                .a2 = u32(rcx),
                .hook_id = 0x108A350u,
            });
    }
}
void ObserveAcbDispatch(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbDispatchCore(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveAcbDispatchFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbDispatchCore(a->rdi, a->rsi, a->rdx, a->rcx);
}

// 0x108a520: dispatch.dispatchIndirect(u32 dataOffset [esi]) -> 5 dwords (20B)
void ObserveAcbDispatchIndirectCore(u64 rdi, u64 rsi) {
    CloseAndAdvanceAcb(rdi, 20u, 0x108A520u);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 5u,
            BbCp::ZeroCp::GnmHookRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::DispatchIndirect,
                .pkt_dwords = 3u,
                .a1 = 1u,
                .a2 = u32(rsi),
                .hook_id = 0x108A520u,
            });
    }
}
void ObserveAcbDispatchIndirect(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbDispatchIndirectCore(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveAcbDispatchIndirectFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbDispatchIndirectCore(a->rdi, a->rsi);
}

// 0x108a150: dispatch.dmaData (7 dwords = 28B; identical ABI to dcb.dmaData)
void ObserveAcbDmaDataCore(u64 rdi, u64 rsi, u64 rdx, u64 rcx, u64 r8, u64 r9) {
    CloseAndAdvanceAcb(rdi, 28u, 0x108A150u);
    EmitDmaDataRecord(rdi, rsi, rdx, rcx, r8, r9);
}
void ObserveAcbDmaData(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbDmaDataCore(r.rdi, r.rsi, r.rdx, r.rcx, r.r8, r.r9);
}
void __attribute__((sysv_abi)) ObserveAcbDmaDataFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbDmaDataCore(a->rdi, a->rsi, a->rdx, a->rcx, a->r8, a->r9);
}

// 0x108a240: dispatch.prefetchIntoL2 (7 dwords = 28B; noop DmaData to 0x3022C)
void ObserveAcbPrefetchIntoL2(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (HookDirectEnabledFast(BinePs4::GameVk())) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 28u, 0x108A240u);
    }
    EmitPrefetchIntoL2Record(r.rdi);
}
void __attribute__((sysv_abi)) ObserveAcbPrefetchIntoL2Fast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (HookDirectEnabledFast(BinePs4::GameVk())) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 28u, 0x108A240u);
    }
    EmitPrefetchIntoL2Record(a->rdi);
}

// 0x108a870 / 0x108a8d0: dispatch.setCsShader* (25 dwords = 100B)
void ObserveAcbSetCsShader(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveSetLibOnlyCore(r.rdi);
    if (HookDirectEnabledFast(BinePs4::GameVk())) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, 100u, 0x108A870u);
    }
}
void __attribute__((sysv_abi)) ObserveAcbSetCsShaderFast(u64, const Core::FastEntryArgs* a) {
    ObserveSetLibOnlyCore(a->rdi);
    if (HookDirectEnabledFast(BinePs4::GameVk())) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, 100u, 0x108A870u);
    }
}

// 0x108aad0: dispatch.setVsharpInUserData?(u32 startSlot [esi], const Buffer* [rdx]) -> 8 dwords (32B)
void ObserveAcbSetVsharpCore(u64 rdi, u64 rsi, u64 rdx) {
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
            rdi, 0u /*Cs*/, u32(rsi), reinterpret_cast<const u32*>(rdx), 4u, 32u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            rdi, 32u, 0u /*Cs*/, u32(rsi), 4u, reinterpret_cast<const u32*>(rdx), 0x108AAD0u);
    }
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    const bool have_cb = ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (BbGnmReady::Wanted() && have_cb && cmdptr != 0) {
        NoteLibTicket(cmdptr);
    }
    if (rdx == 0) {
        return;
    }
    Gcn::Buffer buf{};
    std::memcpy(&buf, reinterpret_cast<const void*>(rdx), sizeof(buf));
    if (buf.Valid() && buf.base_address != 0) {
        const u64 addr = buf.base_address;
        const u32 size = buf.GetSize();
        if (BbGnmObjects::Enabled()) {
            BbGnmObjects::PublishTransientBuffer(addr, size);
            if (have_cb && cmdptr != 0 && endptr >= cmdptr && (endptr - cmdptr) >= 32) {
                BbGnmVerify::RecordVsharpPacket(VerifiedPacketBody(cmdptr), addr, size);
            }
        }
        if (BbGnmConsts::SliceTracking()) {
            BbGnmConsts::NoteSlice(addr, size, BbGnmConsts::Origin::DcbSetVsharp);
        }
    }
}
void ObserveAcbSetVsharp(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSetVsharpCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveAcbSetVsharpFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSetVsharpCore(a->rdi, a->rsi, a->rdx);
}

// 0x108ab60: dispatch.setTsharpInUserData?(u32 startSlot [esi], const Texture* [rdx]) -> 12 dwords (48B)
void ObserveAcbSetTsharpCore(u64 rdi, u64 rsi, u64 rdx) {
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
            rdi, 0u /*Cs*/, u32(rsi), reinterpret_cast<const u32*>(rdx), 8u, 48u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            rdi, 48u, 0u /*Cs*/, u32(rsi), 8u, reinterpret_cast<const u32*>(rdx), 0x108AB60u);
    }
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    const bool have_cb = ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (BbGnmReady::Wanted() && have_cb && cmdptr != 0) {
        NoteLibTicket(cmdptr);
    }
    if (rdx == 0) {
        return;
    }
    BbGnmAdmitContracts::PrewarmImageFromGuest(rdx);
    if (!BbGnmObjects::Enabled()) {
        return;
    }
    Gcn::Image img{};
    std::memcpy(&img, reinterpret_cast<const void*>(rdx), sizeof(img));
    if (img.Valid() && img.Address() != 0) {
        const u64 addr = img.Address();
        const u32 w = u32(img.width) + 1u;
        const u32 h = u32(img.height) + 1u;
        BbGnmObjects::PublishBoundTexture(addr, w, h);
        if (have_cb && cmdptr != 0 && endptr >= cmdptr && (endptr - cmdptr) >= 48) {
            BbGnmVerify::RecordTsharpPacket(VerifiedPacketBody(cmdptr), addr, w, h);
        } else {
            BbGnmVerify::RecordTextureShape(addr, w, h);
        }
    }
}
void ObserveAcbSetTsharp(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSetTsharpCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveAcbSetTsharpFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSetTsharpCore(a->rdi, a->rsi, a->rdx);
}

// 0x108ac00: dispatch.setSsharpInUserData(u32 startSlot [esi], const Sampler* [rdx]) -> 8 dwords (32B)
void ObserveAcbSetSsharpCore(u64 rdi, u64 rsi, u64 rdx) {
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
            rdi, 0u /*Cs*/, u32(rsi), reinterpret_cast<const u32*>(rdx), 4u, 32u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            rdi, 32u, 0u /*Cs*/, u32(rsi), 4u, reinterpret_cast<const u32*>(rdx), 0x108AC00u);
    }
    u64 beginptr = 0, endptr = 0, cmdptr = 0;
    const bool have_cb = ReadDcbRange(rdi, beginptr, endptr, cmdptr);
    if (BbGnmReady::Wanted() && have_cb && cmdptr != 0) {
        NoteLibTicket(cmdptr);
    }
    if (BbGnmAdmitContracts::Enabled() && rdx != 0) {
        BbGnmAdmitContracts::PrewarmSamplerFromGuest(rdx);
    }
}
void ObserveAcbSetSsharp(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSetSsharpCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveAcbSetSsharpFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSetSsharpCore(a->rdi, a->rsi, a->rdx);
}

// 0x108ac90: dispatch.setPointerInUserData?(u32 startSlot [esi], void* gpuAddr [rdx]) -> 4 dwords (16B)
void ObserveAcbSetPointerCore(u64 rdi, u64 rsi, u64 pointer) {
    ObserveSetLibOnlyCore(rdi);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetPointerInUserData(rdi, 0u /*Cs*/, u32(rsi), pointer, 16u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_pointer_in_user_data(rdi, 0u /*Cs*/, u32(rsi), pointer);
    }
    static const bool trap_on_hook = Vulkan::V2ReadyHookTraps::GetMode() !=
                                     Vulkan::V2ReadyHookTraps::Mode::Off;
    if (trap_on_hook && pointer != 0) {
        Vulkan::V2ReadyHookTraps::ArmPointer(pointer);
    }
}
void ObserveAcbSetPointer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSetPointerCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveAcbSetPointerFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSetPointerCore(a->rdi, a->rsi, a->rdx);
}

// 0x108ad00: dispatch.setUserDataRegion(u32 startSlot [esi], const u32* data [rdx], u32 numDwords [ecx])
void ObserveAcbSetUserDataRegionCore(u64 rdi, u64 rsi, u64 rdx, u64 rcx) {
    ObserveSetLibOnlyCore(rdi);
    const u32 start_slot = u32(rsi);
    const u32 count = u32(rcx);
    const u32 pkt_bytes =
        (rdx != 0u && count != 0u && start_slot < 16u && start_slot + count <= 16u)
            ? (4u + count) * 4u
            : 0u;
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        if (pkt_bytes != 0u) {
            BbGnmHle::GnmHleDirectState::OnSetShaderUserData(
                rdi, 0u /*Cs*/, start_slot, reinterpret_cast<const u32*>(rdx), count, pkt_bytes);
        }
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(
            rdi, pkt_bytes, 0u /*Cs*/, start_slot, count, reinterpret_cast<const u32*>(rdx),
            0x108AD00u);
    }
}
void ObserveAcbSetUserDataRegion(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSetUserDataRegionCore(r.rdi, r.rsi, r.rdx, r.rcx);
}
void __attribute__((sysv_abi)) ObserveAcbSetUserDataRegionFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSetUserDataRegionCore(a->rdi, a->rsi, a->rdx, a->rcx);
}

// 0x108ada0: dispatch.setUserData(u32 slot [esi], u32 value [edx]) -> 3 dwords (12B)
void ObserveAcbSetUserDataCore(u64 rdi, u64 rsi, u64 rdx) {
    ObserveSetLibOnlyCore(rdi);
    const u32 val = u32(rdx);
    if (BbGnmHle::GnmHleDirectRegsEnabled()) [[unlikely]] {
        BbGnmHle::GnmHleDirectState::OnSetShaderUserData(rdi, 0u /*Cs*/, u32(rsi), &val, 1u, 12u);
    }
    if (ShouldNotifyHookDirectObserver()) {
        BinePs4::GameVk()->observe_hook_set_user_data(rdi, 12u, 0u /*Cs*/, u32(rsi), 1u, &val,
                                                     0x108ADA0u);
    }
}
void ObserveAcbSetUserData(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSetUserDataCore(r.rdi, r.rsi, r.rdx);
}
void __attribute__((sysv_abi)) ObserveAcbSetUserDataFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSetUserDataCore(a->rdi, a->rsi, a->rdx);
}

// 0x108af10: dispatch.triggerEvent(u32 eventType [esi]) -> 2 dwords (8B)
void ObserveAcbTriggerEvent(u32, const Core::GuestRegisterSnapshot& r) {
    CloseAndAdvanceAcb(r.rdi, 8u, 0x108AF10u);
    EmitTriggerEventRecord(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveAcbTriggerEventFast(u64, const Core::FastEntryArgs* a) {
    CloseAndAdvanceAcb(a->rdi, 8u, 0x108AF10u);
    EmitTriggerEventRecord(a->rdi, a->rsi);
}

// 0x108af70: dispatch.writeReleaseMemEventSimple(u32 eventType [esi], u32 cacheAction [edx]) -> 7 dwords (28B)
void ObserveAcbReleaseMemSimpleCore(u64 rdi, u64 rsi) {
    CloseAndAdvanceAcb(rdi, 28u, 0x108AF70u);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 7u,
            BbCp::ZeroCp::GnmHookRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::ReleaseMem,
                .pkt_dwords = 7u,
                .flags = BbCp::ZeroCp::RecFlags::PackEop(0u, 0u),
                .a0 = 0ull,
                .a1 = 0ull,
                .a2 = u32(rsi) & 0x3Fu,
                .hook_id = 0x108AF70u,
            });
    }
}
void ObserveAcbReleaseMemSimple(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbReleaseMemSimpleCore(r.rdi, r.rsi);
}
void __attribute__((sysv_abi)) ObserveAcbReleaseMemSimpleFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbReleaseMemSimpleCore(a->rdi, a->rsi);
}

// 0x108b000 (with interrupt) & 0x108b0f0 (no interrupt):
// dispatch.writeReleaseMemEvent*(u32 eventType [esi], u32 dstSel [edx], void* dstGpuAddr [rcx], u32 dataSel [r8d], u64 imm [r9]) -> 7 dw (28B)
void ObserveAcbReleaseMemCore(u64 rdi, u64 rsi, u64 rcx, u64 r8, u64 r9, u32 int_sel, u32 hook_id) {
    CloseAndAdvanceAcb(rdi, 28u, hook_id);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        const u32 data_sel = u32(r8) & 0x7u;
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 7u,
            BbCp::ZeroCp::GnmHookRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::ReleaseMem,
                .pkt_dwords = 7u,
                .flags = BbCp::ZeroCp::RecFlags::PackEop(data_sel, int_sel),
                .a0 = rcx & ~0x3ull,
                .a1 = (data_sel == 1u) ? u64(u32(r9)) : r9,
                .a2 = u32(rsi) & 0x3Fu,
                .hook_id = hook_id,
            });
    }
}
void ObserveAcbReleaseMemWithIrq(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbReleaseMemCore(r.rdi, r.rsi, r.rcx, r.r8, r.r9, 2u, 0x108B000u);
}
void __attribute__((sysv_abi)) ObserveAcbReleaseMemWithIrqFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbReleaseMemCore(a->rdi, a->rsi, a->rcx, a->r8, a->r9, 2u, 0x108B000u);
}
void ObserveAcbReleaseMem(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbReleaseMemCore(r.rdi, r.rsi, r.rcx, r.r8, r.r9, 0u, 0x108B0F0u);
}
void __attribute__((sysv_abi)) ObserveAcbReleaseMemFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbReleaseMemCore(a->rdi, a->rsi, a->rcx, a->r8, a->r9, 0u, 0x108B0F0u);
}

// 0x108b330: dispatch.callCommandBuffer? & 0x108b3b0: dispatch.chainCommandBuffer
void ObserveAcbCallCommandBuffer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveIndirectBufferCallCore(r.rdi, r.rsi, r.rdx, false, 0x108B330u);
}
void __attribute__((sysv_abi)) ObserveAcbCallCommandBufferFast(u64, const Core::FastEntryArgs* a) {
    ObserveIndirectBufferCallCore(a->rdi, a->rsi, a->rdx, false, 0x108B330u);
}
void ObserveAcbChainCommandBuffer(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveIndirectBufferCallCore(r.rdi, r.rsi, r.rdx, true, 0x108B3B0u);
}
void __attribute__((sysv_abi))
ObserveAcbChainCommandBufferFast(u64, const Core::FastEntryArgs* a) {
    ObserveIndirectBufferCallCore(a->rdi, a->rsi, a->rdx, true, 0x108B3B0u);
}

// 0x108b430: dispatch.waitOnAddress (7 dwords = 28B; identical ABI to dcb.waitOnAddress)
void ObserveAcbWaitOnAddress(u32, const Core::GuestRegisterSnapshot& r) {
    CloseAndAdvanceAcb(r.rdi, 28u, 0x108B430u);
    EmitWaitOnAddressRecord(r.rdi, r.rsi, r.rdx, r.rcx, r.r8);
}
void __attribute__((sysv_abi)) ObserveAcbWaitOnAddressFast(u64, const Core::FastEntryArgs* a) {
    CloseAndAdvanceAcb(a->rdi, 28u, 0x108B430u);
    EmitWaitOnAddressRecord(a->rdi, a->rsi, a->rdx, a->rcx, a->r8);
}

// 0x108b550 / 0x108b610: dispatch.flushShaderCachesAndWait / waitForGraphicsWrites (7 dwords = 28B)
void ObserveAcbAcquireMem(u32, const Core::GuestRegisterSnapshot& r) {
    CloseAndAdvanceAcb(r.rdi, 28u, 0x108B550u);
    EmitAcquireMemRecord(r.rdi, 0x108B550u);
}
void __attribute__((sysv_abi)) ObserveAcbAcquireMemFast(u64, const Core::FastEntryArgs* a) {
    CloseAndAdvanceAcb(a->rdi, 28u, 0x108B550u);
    EmitAcquireMemRecord(a->rdi, 0x108B550u);
}

// 0x108b8d0: dispatch.writeEventStats / EOS (5 dwords = 20B: EVENT_WRITE_EOS)
void ObserveAcbEventWriteEosCore(u64 rdi, u64 rsi, u64 rdx, u64 rcx, u64 r8) {
    CloseAndAdvanceAcb(rdi, 20u, 0x108B8D0u);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 5u,
            BbCp::ZeroCp::GnmHookRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::EventWriteEos,
                .pkt_dwords = 5u,
                .flags = static_cast<std::uint16_t>(u32(rcx) & 0x7u),
                .a0 = rdx & ~0x3ull,
                .a1 = u32(r8),
                .a2 = u32(rsi) & 0x3Fu,
                .hook_id = 0x108B8D0u,
            });
    }
}
void ObserveAcbEventWriteEos(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbEventWriteEosCore(r.rdi, r.rsi, r.rdx, r.rcx, r.r8);
}
void __attribute__((sysv_abi)) ObserveAcbEventWriteEosFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbEventWriteEosCore(a->rdi, a->rsi, a->rdx, a->rcx, a->r8);
}

// 0x108b970: dispatch.insertNop(u32 numDwords [esi])
void ObserveAcbInsertNop(u32, const Core::GuestRegisterSnapshot& r) {
    if (HookDirectEnabledFast(BinePs4::GameVk())) {
        BinePs4::GameVk()->observe_hook_advance_raw(r.rdi, u32(r.rsi) * 4u, 0x108B970u);
    }
}
void __attribute__((sysv_abi)) ObserveAcbInsertNopFast(u64, const Core::FastEntryArgs* a) {
    if (HookDirectEnabledFast(BinePs4::GameVk())) {
        BinePs4::GameVk()->observe_hook_advance_raw(a->rdi, u32(a->rsi) * 4u, 0x108B970u);
    }
}

// 0x108b9f0: dispatch.signalSemaphore & 0x108ba70: dispatch.waitSemaphore (3 dwords = 12B: MEM_SEMAPHORE)
void ObserveAcbSemaphoreCore(u64 rdi, u64 rsi, u64 rdx, bool is_signal, u32 hook_id) {
    CloseAndAdvanceAcb(rdi, 12u, hook_id);
    if (BbCp::ZeroCp::RecordsCaptureWanted()) {
        const u32 sel = is_signal ? 6u : 7u;
        const u32 write_one = (is_signal && (u32(rdx) & 1u) != 0u) ? (1u << 4) : 0u;
        BbCp::ZeroCp::EmitDcbHookRecord(
            rdi, 3u,
            BbCp::ZeroCp::GnmHookRecord{
                .kind = BbCp::ZeroCp::NonDrawKind::MemSemaphore,
                .pkt_dwords = 3u,
                .flags = static_cast<std::uint16_t>(sel | write_one),
                .a0 = rsi & ~0x7ull,
                .hook_id = hook_id,
            });
    }
}
void ObserveAcbSignalSemaphore(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSemaphoreCore(r.rdi, r.rsi, r.rdx, true, 0x108B9F0u);
}
void __attribute__((sysv_abi)) ObserveAcbSignalSemaphoreFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSemaphoreCore(a->rdi, a->rsi, a->rdx, true, 0x108B9F0u);
}
void ObserveAcbWaitSemaphore(u32, const Core::GuestRegisterSnapshot& r) {
    ObserveAcbSemaphoreCore(r.rdi, r.rsi, r.rdx, false, 0x108BA70u);
}
void __attribute__((sysv_abi)) ObserveAcbWaitSemaphoreFast(u64, const Core::FastEntryArgs* a) {
    ObserveAcbSemaphoreCore(a->rdi, a->rsi, a->rdx, false, 0x108BA70u);
}

#undef BB_DCB_STATE_HANDLER
#undef BB_DCB_DRAW_NOADDR_HANDLER

} // namespace

void RegisterImplementations() {
    const BbGnmLib::Implementation ssharp_gfx4{"dcb.setSsharpInUserDataGfx4",
                                               ObserveSetSsharpGfx4, nullptr, 0,
                                               ObserveSetSsharpGfx4Fast, BbGnmDcbReplace::ReplaceSetSsharpGfx4Fast};
    const BbGnmLib::Implementation list[] = {
        {"dcb.drawIndex", ObserveDrawIndex, nullptr, 0, ObserveDrawIndexFast, BbGnmDcbReplace::ReplaceDrawIndexFast},
        {"dcb.drawIndexAuto", ObserveDrawIndexAuto, nullptr, 0, ObserveDrawIndexAutoFast, BbGnmDcbReplace::ReplaceDrawIndexAutoFast},
        {"dcb.drawIndexOffset", ObserveDrawIndexOffset, nullptr, 0, ObserveDrawIndexOffsetFast, BbGnmDcbReplace::ReplaceDrawIndexOffsetFast},
        {"dcb.drawIndirect", ObserveDrawIndirect, nullptr, 0, ObserveDrawIndirectFast},
        {"dcb.drawIndexIndirect", ObserveDrawIndexIndirect, nullptr, 0,
         ObserveDrawIndexIndirectFast},
        {"dcb.dispatch", ObserveDispatch, nullptr, 0, ObserveDispatchFast},
        {"dcb.dispatchIndirect", ObserveDispatchIndirect, nullptr, 0, ObserveDispatchIndirectFast},
        {"dcb.setRenderTargetMask", ObserveSetRenderTargetMask, nullptr, 0,
         ObserveSetRenderTargetMaskFast, BbGnmDcbReplace::ReplaceSetRenderTargetMaskFast},
        {"dcb.setBlendControl", ObserveSetBlendControl, nullptr, 0, ObserveSetBlendControlFast, BbGnmDcbReplace::ReplaceSetBlendControlFast},
        {"dcb.setBlendColor", ObserveSetBlendColor, nullptr, 0, ObserveSetBlendColorFast, BbGnmDcbReplace::ReplaceSetBlendColorFast},
        {"dcb.setStencil", ObserveSetStencil, nullptr, 0, ObserveSetStencilFast, BbGnmDcbReplace::ReplaceSetStencilFast},
        {"dcb.setDepthStencilControl", ObserveSetDepthStencilControl, nullptr, 0,
         ObserveSetDepthStencilControlFast, BbGnmDcbReplace::ReplaceSetDepthStencilControlFast},
        {"dcb.setRenderTarget", ObserveSetRenderTarget, nullptr, 0, ObserveSetRenderTargetFast, BbGnmDcbReplace::ReplaceSetRenderTargetFast},
        {"dcb.setDepthRenderTarget", ObserveSetDepthRenderTarget, nullptr, 0,
         ObserveSetDepthRenderTargetFast, BbGnmDcbReplace::ReplaceSetDepthRenderTargetFast},
        {"dcb.setPrimitiveType", ObserveSetPrimitiveType, nullptr, 0, ObserveSetPrimitiveTypeFast, BbGnmDcbReplace::ReplaceSetPrimitiveTypeFast},
        {"dcb.setIndexSize", ObserveSetIndexSize, nullptr, 0, ObserveSetIndexSizeFast, BbGnmDcbReplace::ReplaceSetIndexSizeFast},
        {"dcb.setIndexBuffer", ObserveSetIndexBuffer, nullptr, 0, ObserveSetIndexBufferFast, BbGnmDcbReplace::ReplaceSetIndexBufferFast},
        {"dcb.setVgtControl", ObserveSetVgtControl, nullptr, 0, ObserveSetVgtControlFast, BbGnmDcbReplace::ReplaceSetVgtControlFast},
        {"dcb.setActiveShaderStages", ObserveSetActiveShaderStages, nullptr, 0,
         ObserveSetActiveShaderStagesFast, BbGnmDcbReplace::ReplaceSetActiveShaderStagesFast},
        {"dcb.setViewport", ObserveSetViewport, nullptr, 0, ObserveSetViewportFast, BbGnmDcbReplace::ReplaceSetViewportFast},
        {"dcb.setScreenScissor", ObserveSetScreenScissor, nullptr, 0, ObserveSetScreenScissorFast, BbGnmDcbReplace::ReplaceSetScreenScissorFast},
        {"dcb.setDbRenderControl", ObserveSetDbRenderControl, nullptr, 0,
         ObserveSetDbRenderControlFast, BbGnmDcbReplace::ReplaceSetDbRenderControlFast},
        {"dcb.setClipControl", ObserveSetClipControl, nullptr, 0, ObserveSetClipControlFast, BbGnmDcbReplace::ReplaceSetClipControlFast},
        {"dcb.setPrimitiveSetup", ObserveSetPrimitiveSetup, nullptr, 0,
         ObserveSetPrimitiveSetupFast, BbGnmDcbReplace::ReplaceSetPrimitiveSetupFast},
        {"dcb.setScanModeControl", ObserveSetScanModeControl, nullptr, 0,
         ObserveSetScanModeControlFast, BbGnmDcbReplace::ReplaceSetScanModeControlFast},
        {"dcb.setVsharpInUserData", ObserveSetVsharp, nullptr, 0, ObserveSetVsharpFast, BbGnmDcbReplace::ReplaceSetVsharpFast},
        {"dcb.setTsharpInUserData", ObserveSetTsharp, nullptr, 0, ObserveSetTsharpFast, BbGnmDcbReplace::ReplaceSetTsharpFast},
        {"dcb.setSsharpInUserData", ObserveSetSsharp, nullptr, 0, ObserveSetSsharpFast, BbGnmDcbReplace::ReplaceSetSsharpFast},
        {"dcb.setPointerInUserData", ObserveSetPointer, nullptr, 0, ObserveSetPointerFast, BbGnmDcbReplace::ReplaceSetPointerFast},
        {"dcb.triggerEvent", ObserveTriggerEvent, nullptr, 0, ObserveTriggerEventFast},
        {"dcb.writeAtEndOfPipe", ObserveWriteAtEndOfPipe, nullptr, 0, ObserveWriteAtEndOfPipeFast},
        {"dcb.waitOnAddress", ObserveWaitOnAddress, nullptr, 0, ObserveWaitOnAddressFast},
        {"dcb.dmaData", ObserveDmaData, nullptr, 0, ObserveDmaDataFast},
        {"dcb.allocateFromCommandBuffer", ObserveAllocate, nullptr, 0, ObserveAllocateFast, BbGnmDcbReplace::ReplaceAllocateFast},
        {"dcb.flushShaderCachesAndWait?", ObserveFlushShaderCachesAndWait, nullptr, 0,
         ObserveFlushShaderCachesAndWaitFast},
        {"dcb.setVsharpInUserDataGfx4", ObserveSetVsharpGfx4, nullptr, 0, ObserveSetVsharpGfx4Fast, BbGnmDcbReplace::ReplaceSetVsharpGfx4Fast},
        {"dcb.setTsharpInUserDataGfx4", ObserveSetTsharpGfx4, nullptr, 0, ObserveSetTsharpGfx4Fast, BbGnmDcbReplace::ReplaceSetTsharpGfx4Fast},
        ssharp_gfx4,
        {"dcb.setUserData", ObserveSetUserData, nullptr, 0, ObserveSetUserDataFast, BbGnmDcbReplace::ReplaceSetUserDataFast},
        {"dcb.setUserDataRegion", ObserveSetUserDataRegion, nullptr, 0,
         ObserveSetUserDataRegionFast, BbGnmDcbReplace::ReplaceSetUserDataRegionFast},
        // R2.1 additional generic libGnm DCB hooks:
        {"dcb.setCbControl", ObserveSetCbControl, nullptr, 0, ObserveSetCbControlFast, BbGnmDcbReplace::ReplaceSetCbControlFast},
        {"dcb.setStencilOpControl", ObserveSetStencilOpControl, nullptr, 0,
         ObserveSetStencilOpControlFast, BbGnmDcbReplace::ReplaceSetStencilOpControlFast},
        {"dcb.setDepthStencilDisable", ObserveSetDepthStencilDisable, nullptr, 0,
         ObserveSetDepthStencilDisableFast, BbGnmDcbReplace::ReplaceSetDepthStencilDisableFast},
        {"dcb.setDepthBoundsRange", ObserveSetDepthBoundsRange, nullptr, 0,
         ObserveSetDepthBoundsRangeFast, BbGnmDcbReplace::ReplaceSetDepthBoundsRangeFast},
        {"dcb.setViewportScissor?", ObserveSetViewportScissor, nullptr, 0,
         ObserveSetViewportScissorFast},
        {"dcb.setIndexOffset", ObserveSetIndexOffset, nullptr, 0, ObserveSetIndexOffsetFast, BbGnmDcbReplace::ReplaceSetIndexOffsetFast},
        {"dcb.setNumInstances", ObserveSetNumInstances, nullptr, 0, ObserveSetNumInstancesFast, BbGnmDcbReplace::ReplaceSetNumInstancesFast},
        {"dcb.setVertexQuantization", ObserveSetVertexQuantization, nullptr, 0,
         ObserveSetVertexQuantizationFast, BbGnmDcbReplace::ReplaceSetVertexQuantizationFast},
        {"dcb.setViewportTransformControl", ObserveSetViewportTransformControl, nullptr, 0,
         ObserveSetViewportTransformControlFast, BbGnmDcbReplace::ReplaceSetViewportTransformControlFast},
        {"dcb.setDbCountControl", ObserveSetDbCountControl, nullptr, 0,
         ObserveSetDbCountControlFast},
        {"dcb.setLineWidth", ObserveSetLineWidth, nullptr, 0, ObserveSetLineWidthFast, BbGnmDcbReplace::ReplaceSetLineWidthFast},
        {"dcb.setPolygonOffsetClamp", ObserveSetPolygonOffsetClamp, nullptr, 0,
         ObserveSetPolygonOffsetClampFast, BbGnmDcbReplace::ReplaceSetPolygonOffsetClampFast},
        {"dcb.setPolygonOffsetZFormat", ObserveSetPolygonOffsetZFormat, nullptr, 0,
         ObserveSetPolygonOffsetZFormatFast, BbGnmDcbReplace::ReplaceSetPolygonOffsetZFormatFast},
        {"dcb.setPolygonOffsetFront", ObserveSetPolygonOffsetFront, nullptr, 0,
         ObserveSetPolygonOffsetFrontFast, BbGnmDcbReplace::ReplaceSetPolygonOffsetFrontFast},
        {"dcb.setPolygonOffsetBack", ObserveSetPolygonOffsetBack, nullptr, 0,
         ObserveSetPolygonOffsetBackFast, BbGnmDcbReplace::ReplaceSetPolygonOffsetBackFast},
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
         ObserveSetVertexReuseEnableFast, BbGnmDcbReplace::ReplaceSetVertexReuseEnableFast},
        {"dcb.setCentroidPriority", ObserveSetCentroidPriority, nullptr, 0,
         ObserveSetCentroidPriorityFast},
        {"dcb.setCentroidPriority(internal)", ObserveSetCentroidPriorityInternal, nullptr, 0,
         ObserveSetCentroidPriorityInternalFast},
        {"dcb.setPsShaderUsage", ObserveSetPsShaderUsage, nullptr, 0x1075000u,
         ObserveSetPsShaderUsageFast, BbGnmDcbReplace::ReplaceSetPsShaderUsageFast},
        {"dcb.setPsShader350", ObserveSetPsShader350, nullptr, 0x10753C0u,
         ObserveSetPsShader350Fast, BbGnmDcbReplace::ReplaceSetPsShader350Fast},
        {"dcb.updatePsShader350", ObserveUpdatePsShader350, nullptr, 0x1075420u,
         ObserveUpdatePsShader350Fast, BbGnmDcbReplace::ReplaceUpdatePsShader350Fast},
        {"dcb.setVsShader", ObserveSetVsShader, nullptr, 0x1075480u, ObserveSetVsShaderFast, BbGnmDcbReplace::ReplaceSetVsShaderFast},
        {"dcb.updateVsShader", ObserveUpdateVsShader, nullptr, 0x10754F0u,
         ObserveUpdateVsShaderFast, BbGnmDcbReplace::ReplaceUpdateVsShaderFast},
        {"dcb.setEsShader", ObserveSetEsShader, nullptr, 0x1075560u, ObserveSetEsShaderFast, BbGnmDcbReplace::ReplaceSetEsShaderFast},
        {"dcb.setHsShader", ObserveSetHsShader, nullptr, 0x10755D0u, ObserveSetHsShaderFast},
        {"dcb.updateHsShader", ObserveUpdateHsShader, nullptr, 0x1075640u,
         ObserveUpdateHsShaderFast},
        {"dcb.setLsShader", ObserveSetLsShader, nullptr, 0x10757D0u, ObserveSetLsShaderFast, BbGnmDcbReplace::ReplaceSetLsShaderFast},
        {"dcb.setCsShader", ObserveSetCsShader, nullptr, 0x1075840u, ObserveSetCsShaderFast},
        {"dcb.setPredication", ObserveSetPredication, nullptr, 0x1077570u,
         ObserveSetPredicationFast},
        {"dcb.initializeDefaultHardwareState", ObserveInitDefaultHwState, nullptr, 0x10728D0u,
         ObserveInitDefaultHwStateFast},
        // Stage 2 (Patch v3): inline draw, indirect call, ConstantCommandBuffer (`ccb.*`), and DispatchCommandBuffer (`dispatch.*`)
        {"dcb.drawIndex(inline)?", ObserveDrawIndexInline, nullptr, 0, ObserveDrawIndexInlineFast},
        {"dcb.callCommandBuffer", ObserveDcbCallCommandBuffer, nullptr, 0x1078670u,
         ObserveDcbCallCommandBufferFast},
        {"ccb.incrementCeCounter", ObserveCcbIncrementCe, nullptr, 0, ObserveCcbIncrementCeFast, BbGnmDcbReplace::ReplaceCcbIncrementCeFast},
        {"ccb.incrementCeCounterForDispatchDraw?", ObserveCcbIncrementCeDispatchDraw, nullptr, 0,
         ObserveCcbIncrementCeDispatchDrawFast, BbGnmDcbReplace::ReplaceCcbIncrementCeDispatchDrawFast},
        {"ccb.waitOnDeCounterDiff", ObserveCcbWaitOnDeCounterDiff, nullptr, 0,
         ObserveCcbWaitOnDeCounterDiffFast, BbGnmDcbReplace::ReplaceCcbWaitOnDeCounterDiffFast},
        {"ccb.writeToCpRam?", ObserveCcbDumpConstRam, nullptr, 0, ObserveCcbDumpConstRamFast, BbGnmDcbReplace::ReplaceCcbDumpConstRamFast},
        {"ccb.cpRamDump?", ObserveCcbWriteConstRam, nullptr, 0, ObserveCcbWriteConstRamFast, BbGnmDcbReplace::ReplaceCcbWriteConstRamFast},
        {"ccb.allocateCpRamWrite", ObserveCcbAllocateCpRamWrite, nullptr, 0x11FD3E0u,
         ObserveCcbAllocateCpRamWriteFast, BbGnmDcbReplace::ReplaceCcbAllocateCpRamWriteFast},
        {"ccb.insertNop", ObserveCcbNoop, nullptr, 0x11FD4A0u, ObserveCcbNoopFast},
        {"ccb.embedData", ObserveCcbNoop, nullptr, 0x11FD750u, ObserveCcbNoopFast},
        {"ccb.callCommandBuffer", ObserveCcbCallCommandBuffer, nullptr, 0x11FD850u,
         ObserveCcbCallCommandBufferFast},
        {"dispatch.dmaData", ObserveAcbDmaData, nullptr, 0x108A150u, ObserveAcbDmaDataFast},
        {"dispatch.prefetchIntoL2", ObserveAcbPrefetchIntoL2, nullptr, 0x108A240u,
         ObserveAcbPrefetchIntoL2Fast},
        {"dispatch.dispatch", ObserveAcbDispatch, nullptr, 0, ObserveAcbDispatchFast},
        {"dispatch.dispatchIndirect", ObserveAcbDispatchIndirect, nullptr, 0x108A520u,
         ObserveAcbDispatchIndirectFast},
        {"dispatch.setCsShader", ObserveAcbSetCsShader, nullptr, 0x108A870u,
         ObserveAcbSetCsShaderFast},
        {"dispatch.setCsShaderWithModifier", ObserveAcbSetCsShader, nullptr, 0x108A8D0u,
         ObserveAcbSetCsShaderFast},
        {"dispatch.allocateFromCommandBuffer", ObserveAllocate, nullptr, 0x108A9F0u,
         ObserveAllocateFast, BbGnmDcbReplace::ReplaceAllocateFast},
        {"dispatch.setVsharpInUserData?", ObserveAcbSetVsharp, nullptr, 0,
         ObserveAcbSetVsharpFast, BbGnmDcbReplace::ReplaceAcbSetVsharpFast},
        {"dispatch.setTsharpInUserData?", ObserveAcbSetTsharp, nullptr, 0,
         ObserveAcbSetTsharpFast, BbGnmDcbReplace::ReplaceAcbSetTsharpFast},
        {"dispatch.setSsharpInUserData", ObserveAcbSetSsharp, nullptr, 0x108AC00u,
         ObserveAcbSetSsharpFast, BbGnmDcbReplace::ReplaceAcbSetSsharpFast},
        {"dispatch.setPointerInUserData?", ObserveAcbSetPointer, nullptr, 0,
         ObserveAcbSetPointerFast, BbGnmDcbReplace::ReplaceAcbSetPointerFast},
        {"dispatch.setUserDataRegion", ObserveAcbSetUserDataRegion, nullptr, 0x108AD00u,
         ObserveAcbSetUserDataRegionFast, BbGnmDcbReplace::ReplaceAcbSetUserDataRegionFast},
        {"dispatch.setUserData", ObserveAcbSetUserData, nullptr, 0x108ADA0u,
         ObserveAcbSetUserDataFast, BbGnmDcbReplace::ReplaceAcbSetUserDataFast},
        {"dispatch.triggerEvent", ObserveAcbTriggerEvent, nullptr, 0x108AF10u,
         ObserveAcbTriggerEventFast},
        {"dispatch.writeReleaseMemEventSimple", ObserveAcbReleaseMemSimple, nullptr, 0x108AF70u,
         ObserveAcbReleaseMemSimpleFast},
        {"dispatch.writeReleaseMemEventWithInterrupt", ObserveAcbReleaseMemWithIrq, nullptr,
         0x108B000u, ObserveAcbReleaseMemWithIrqFast},
        {"dispatch.writeReleaseMemEvent?", ObserveAcbReleaseMem, nullptr, 0,
         ObserveAcbReleaseMemFast},
        {"dispatch.callCommandBuffer?", ObserveAcbCallCommandBuffer, nullptr, 0,
         ObserveAcbCallCommandBufferFast},
        {"dispatch.chainCommandBuffer", ObserveAcbChainCommandBuffer, nullptr, 0x108B3B0u,
         ObserveAcbChainCommandBufferFast},
        {"dispatch.waitOnAddress", ObserveAcbWaitOnAddress, nullptr, 0x108B430u,
         ObserveAcbWaitOnAddressFast},
        {"dispatch.flushShaderCachesAndWait", ObserveAcbAcquireMem, nullptr, 0x108B550u,
         ObserveAcbAcquireMemFast},
        {"dispatch.waitForGraphicsWrites", ObserveAcbAcquireMem, nullptr, 0x108B610u,
         ObserveAcbAcquireMemFast},
        {"dispatch.writeEventStats", ObserveAcbEventWriteEos, nullptr, 0x108B8D0u,
         ObserveAcbEventWriteEosFast},
        {"dispatch.insertNop", ObserveAcbInsertNop, nullptr, 0x108B970u, ObserveAcbInsertNopFast},
        {"dispatch.signalSemaphore", ObserveAcbSignalSemaphore, nullptr, 0x108B9F0u,
         ObserveAcbSignalSemaphoreFast},
        {"dispatch.waitSemaphore", ObserveAcbWaitSemaphore, nullptr, 0x108BA70u,
         ObserveAcbWaitSemaphoreFast},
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
    BbGnmDcbReplace::Report();
    BbGnmHle::GnmHleDirectState::Report();
    BbCp::ZeroCp::ReportZeroCpRecords();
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
