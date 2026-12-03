// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: unit test for 42/42 libGnm frame-path coverage (bbport_gnm_needed.inc), FastEntryArgs
// decoding across SDK 2.00 and SDK 4.00 ABIs, BB_GNM_LIB_VERIFY self-checks, and PT_TLS budget.

#include "gcn/formats.h"
#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "cp/zero_cp_records.h"
#include "gnm_lib/bbport_gnm_dcb.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_verify.h"
#include "platform/gnm/gnm.h"
#include "shader/abi_v2/bindings.h"
#include "shim/fast_entry_hook.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <link.h>
#endif

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

struct FakeDcb {
    u64 begin = 0;
    u64 end = 0;
    u64 cmdptr = 0;
    u64 callback = 0;
    u64 userdata = 0;
};

#if defined(__linux__)
struct TlsCheckState {
    bool found_bbgpu = false;
    std::size_t bbgpu_tls_bytes = 0;
};

int InspectPhdr(dl_phdr_info* info, std::size_t, void* data) {
    auto* st = static_cast<TlsCheckState*>(data);
    if (!info->dlpi_name || !std::strstr(info->dlpi_name, "libbbgpu")) {
        return 0;
    }
    st->found_bbgpu = true;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type == PT_TLS) {
            st->bbgpu_tls_bytes = info->dlpi_phdr[i].p_memsz;
        }
    }
    return 0;
}
#endif

} // namespace

int main() {
    Check(BbGnmLib::NeededCount() == 42, "bbport_gnm_needed.inc has 42 entries");
    Check(BbGnmLib::MaxImplementations() >= BbGnmLib::NeededCount(),
          "kMaxImplementations >= kNeededCount");

    BbGnmLib::EnsureRegistered();
    Check(BbGnmLib::ImplementationCount() <= BbGnmLib::MaxImplementations(),
          "no implementation table overflow");
    Check(BbGnmLib::ImplementationCount() >= 42, "all 42 needed functions + extras registered");

    for (std::size_t i = 0; i < BbGnmLib::NeededCount(); ++i) {
        const char* name = BbGnmLib::NeededName(i);
        Check(name != nullptr, "needed name non-null");
        const BbGnmLib::Implementation* impl = BbGnmLib::FindImplementation(name);
        if (!impl) {
            std::fprintf(stderr, "Missing implementation for needed[%zu] = %s\n", i, name);
        }
        Check(impl != nullptr, "every bbport_gnm_needed.inc entry is registered");
        Check(impl->observe != nullptr, "full observer present");
        Check(impl->observe_fast != nullptr, "fast observer present");
    }

    BbGnmDcb::ResetForTest();
    BbGnmVerify::ResetForTest(true);

    // 1. Resource object initializers (Texture.*, Buffer.*).
    const auto call_fast = [](const char* name, u64 rdi, u64 rsi = 0, u64 rdx = 0, u64 rcx = 0,
                              u64 r8 = 0, u64 r9 = 0) {
        const u32 tag = BbGnmLib::FindImplementationTag(name);
        Check(tag != ~0u, name);
        const BbGnmLib::Implementation* impl = BbGnmLib::GetImplementation(tag);
        Check(impl != nullptr && impl->observe_fast != nullptr, name);
        const Core::FastEntryArgs args{rdi, rsi, rdx, rcx, r8, r9};
        impl->observe_fast(tag, &args);
    };

    alignas(16) Gcn::Image tex_obj{};
    const u64 tex_addr = 0x123456000ull;
    call_fast("Texture.initAs2d", reinterpret_cast<u64>(&tex_obj), 1280, 720);
    call_fast("Texture.setMipLevels?", reinterpret_cast<u64>(&tex_obj), 0, 3);
    call_fast("Texture.setBaseAddress?", reinterpret_cast<u64>(&tex_obj), tex_addr >> 8);
    Check(BbGnmObjects::IsKnownAddressForTest(tex_addr), "Texture.setBaseAddress? published addr");
    BbGnmObjects::CountTsharp(tex_addr, u32(Gcn::DataFormat::Format8_8_8_8), 1279, 719, 4);
    Check(BbGnmVerify::GetStats().mismatches == 0, "Texture.initAs2d + CountTsharp match");
    Check(BbGnmVerify::GetStats().tsharp_draws_checked == 1, "T# draw check recorded");

    // 0x1088d90 Texture.init(resource)? (initFromRenderTarget): ensure pitch at +4 does not leak
    // into base_address_256b and width/height at +0x18 are captured.
    alignas(16) std::array<u32, 16> rt_src{};
    const u64 rt_tex_addr = 0x180040000ull;
    rt_src[0] = u32(rt_tex_addr >> 8);
    rt_src[1] = 0x003f00efu; // non-zero pitch bits right after word 0
    rt_src[6] = 1920u | (1080u << 16);
    alignas(16) Gcn::Image rt_tex_obj{};
    call_fast("Texture.init(resource)?", reinterpret_cast<u64>(&rt_tex_obj),
              reinterpret_cast<u64>(rt_src.data()), 0);
    Check(BbGnmObjects::IsKnownAddressForTest(rt_tex_addr),
          "0x1088d90 published clean 32-bit base_256b << 8");
    BbGnmObjects::CountTsharp(rt_tex_addr, u32(Gcn::DataFormat::Format16_16_16_16), 1919, 1079, 1);
    Check(BbGnmVerify::GetStats().mismatches == 0, "0x1088d90 width/height match");

    // Buffer.initAsConstantBuffer rounds non-16B sizes up to 16B (84 -> 96).
    alignas(16) Gcn::Buffer cbuf_obj{};
    const u64 cbuf_addr = 0x190001000ull;
    call_fast("Buffer.initAsConstantBuffer", reinterpret_cast<u64>(&cbuf_obj), cbuf_addr, 84);
    Check(BbGnmObjects::IsKnownAddressForTest(cbuf_addr), "constant buffer in recent cache");
    BbGnmObjects::CountVsharp(cbuf_addr, u32(Gcn::DataFormat::Format32_32_32_32), 16, 6);
    Check(BbGnmVerify::GetStats().mismatches == 0, "aligned constant buffer V# size match");
    Check(BbGnmVerify::GetStats().vsharp_draws_checked == 1, "V# draw check recorded");

    alignas(16) Gcn::Buffer vbuf_obj{};
    call_fast("Buffer.init?", reinterpret_cast<u64>(&vbuf_obj), 0x190002000ull, 4, 64);
    call_fast("Buffer.setStride", reinterpret_cast<u64>(&vbuf_obj), 32);
    call_fast("Buffer.setBaseAddress", reinterpret_cast<u64>(&vbuf_obj), 0x190003000ull);
    Check(BbGnmObjects::IsKnownAddressForTest(0x190003000ull), "Buffer.setBaseAddress published");

    // 2. DCB observers: SDK 2.00 (4-arg user-data sharps) & SDK 4.00 (3-arg user-data sharps).
    alignas(64) std::array<u32, 1024> cmd_words{};
    FakeDcb dcb{};
    dcb.begin = reinterpret_cast<u64>(cmd_words.data());
    dcb.end = reinterpret_cast<u64>(cmd_words.data() + cmd_words.size());
    dcb.cmdptr = dcb.begin;
    const u64 dcb_ptr = reinterpret_cast<u64>(&dcb);

    // SDK 2.00 setTsharpInUserData (rcx = &tsharp).
    Gcn::Image tsharp = Gcn::Image::Null(false);
    tsharp.base_address = 0x1a0005000ull >> 8;
    tsharp.width = 511;
    tsharp.height = 255;
    u32 tsharp_words[8]{};
    std::memcpy(tsharp_words, &tsharp, sizeof(tsharp_words));
    const u64 tsharp_pkt = dcb.cmdptr + 8;
    call_fast("dcb.setTsharpInUserData", dcb_ptr, 0, 4, reinterpret_cast<u64>(&tsharp));
    std::memcpy(reinterpret_cast<void*>(tsharp_pkt + 8), tsharp_words, sizeof(tsharp_words));
    BbGnmVerify::OnRegisterPacket(0x2C04, tsharp_words, 8, tsharp_pkt);
    Check(BbGnmVerify::GetStats().tsharp_packets_checked == 1, "SDK 2.00 PM4 T# verified");
    Check(BbGnmVerify::GetStats().mismatches == 0, "SDK 2.00 PM4 T# zero mismatches");

    // SDK 4.00 setTsharpInUserData (3-arg: rdx = &tsharp, rcx = caller garbage).
    dcb.cmdptr += 64;
    const u32 tsharp_tag = BbGnmLib::FindImplementationTag("dcb.setTsharpInUserData");
    BbGnmLib::SetMatchedSdkForTest(tsharp_tag, 0x04008061u);
    Gcn::Image tsharp4 = Gcn::Image::Null(false);
    tsharp4.base_address = 0x1a0009000ull >> 8;
    tsharp4.width = 1023;
    tsharp4.height = 1023;
    u32 tsharp4_words[8]{};
    std::memcpy(tsharp4_words, &tsharp4, sizeof(tsharp4_words));
    const u64 tsharp4_pkt = dcb.cmdptr + 8;
    call_fast("dcb.setTsharpInUserData", dcb_ptr, 4, reinterpret_cast<u64>(&tsharp4),
              0xdeadbeefcafebabeull);
    std::memcpy(reinterpret_cast<void*>(tsharp4_pkt + 8), tsharp4_words, sizeof(tsharp4_words));
    BbGnmVerify::OnRegisterPacket(0x244, tsharp4_words, 8, tsharp4_pkt);
    BbGnmLib::SetMatchedSdkForTest(tsharp_tag, 0);
    Check(BbGnmVerify::GetStats().tsharp_packets_checked == 2, "SDK 4.00 PM4 T# verified");
    Check(BbGnmVerify::GetStats().mismatches == 0, "SDK 4.00 PM4 T# zero mismatches");

    // SDK 2.00 & SDK 4.00 setVsharpInUserData.
    dcb.cmdptr += 64;
    Gcn::Buffer vsharp{};
    vsharp.base_address = 0x1b0004000ull;
    vsharp.stride = 16;
    vsharp.num_records = 8;
    u32 vsharp_words[4]{};
    std::memcpy(vsharp_words, &vsharp, sizeof(vsharp_words));
    const u64 vsharp_pkt = dcb.cmdptr + 8;
    call_fast("dcb.setVsharpInUserData", dcb_ptr, 0, 8, reinterpret_cast<u64>(&vsharp));
    std::memcpy(reinterpret_cast<void*>(vsharp_pkt + 8), vsharp_words, sizeof(vsharp_words));
    BbGnmVerify::OnRegisterPacket(0x2C08, vsharp_words, 4, vsharp_pkt);
    Check(BbGnmVerify::GetStats().vsharp_packets_checked == 1, "SDK 2.00 PM4 V# verified");

    dcb.cmdptr += 64;
    const u32 vsharp_tag = BbGnmLib::FindImplementationTag("dcb.setVsharpInUserData");
    BbGnmLib::SetMatchedSdkForTest(vsharp_tag, 0x04008061u);
    const u64 vsharp4_pkt = dcb.cmdptr + 8;
    call_fast("dcb.setVsharpInUserData", dcb_ptr, 8, reinterpret_cast<u64>(&vsharp),
              0xbadc0ffee0ddf00dull);
    std::memcpy(reinterpret_cast<void*>(vsharp4_pkt + 8), vsharp_words, sizeof(vsharp_words));
    // Simulate BB_COPY_GPU_BUFFERS=1 ring wrap: an older copied snapshot at `vsharp4_pkt` must
    // not consume or mismatch the newer live ring packet in `cmd_words`.
    Gcn::Buffer old_copied_vsharp = vsharp;
    old_copied_vsharp.base_address = 0x1b0000100ull;
    u32 old_copied_words[4]{};
    std::memcpy(old_copied_words, &old_copied_vsharp, sizeof(old_copied_words));
    BbGnmVerify::OnRegisterPacket(0x248, old_copied_words, 4, vsharp4_pkt);
    Check(BbGnmVerify::GetStats().mismatches == 0, "BB_COPY_GPU_BUFFERS ring wrap ignored");
    BbGnmVerify::OnRegisterPacket(0x248, vsharp_words, 4, vsharp4_pkt);
    BbGnmLib::SetMatchedSdkForTest(vsharp_tag, 0);
    Check(BbGnmVerify::GetStats().vsharp_packets_checked == 2, "SDK 4.00 PM4 V# verified");
    Check(BbGnmVerify::GetStats().mismatches == 0, "PM4 V# zero mismatches");

    // RenderTarget & DepthRenderTarget.
    std::array<u32, 16> color_rt{};
    const u64 color_addr = 0x1c0010000ull;
    color_rt[0] = u32(color_addr >> 8);
    color_rt[6] = 1920u | (1080u << 16);
    call_fast("dcb.setRenderTarget", dcb_ptr, 0, reinterpret_cast<u64>(color_rt.data()));
    BbGnmVerify::OnRegisterPacket(0xA318, color_rt.data(), 6, dcb.cmdptr + 8);
    BbGnmObjects::NoteColorTarget(color_addr);
    Check(BbGnmVerify::GetStats().rt_checked == 2, "PM4 + Draw ColorTarget verified");

    Gcn::DepthBuffer depth_rt{};
    depth_rt.z_info.format = Gcn::DepthBuffer::ZFormat::Z32Float;
    depth_rt.z_read_base = u32(0x1c0800000ull >> 8);
    depth_rt.z_write_base = depth_rt.z_read_base;
    u32 depth_words[8]{};
    std::memcpy(depth_words, &depth_rt, sizeof(depth_words));
    call_fast("dcb.setDepthRenderTarget", dcb_ptr, reinterpret_cast<u64>(depth_words));
    BbGnmVerify::OnRegisterPacket(0xA010, depth_words, 8, dcb.cmdptr + 8);
    BbGnmObjects::NoteDepthTarget(depth_rt.DepthAddress());
    Check(BbGnmVerify::GetStats().db_checked == 2, "PM4 + Draw DepthTarget verified");
    Check(BbGnmVerify::GetStats().mismatches == 0, "RenderTarget + DepthTarget zero mismatches");

    // allocateFromCommandBuffer + remaining 30 dcb.* methods + NID imports.
    dcb.cmdptr = dcb.begin + 256;
    call_fast("dcb.allocateFromCommandBuffer", dcb_ptr, 128, 4); // 16B aligned
    const u64 expected_slice = (dcb.cmdptr + 8 + 15ull) & ~15ull;
    Check(BbGnmObjects::IsKnownAddressForTest(expected_slice),
          "allocateFromCommandBuffer slice published");

    const char* other_dcb_methods[] = {
        "dcb.drawIndex",
        "dcb.drawIndexAuto",
        "dcb.drawIndexOffset",
        "dcb.drawIndirect",
        "dcb.drawIndexIndirect",
        "dcb.dispatch",
        "dcb.dispatchIndirect",
        "dcb.setRenderTargetMask",
        "dcb.setBlendControl",
        "dcb.setBlendColor",
        "dcb.setStencil",
        "dcb.setDepthStencilControl",
        "dcb.setPrimitiveType",
        "dcb.setIndexSize",
        "dcb.setIndexBuffer",
        "dcb.setVgtControl",
        "dcb.setActiveShaderStages",
        "dcb.setViewport",
        "dcb.setScreenScissor",
        "dcb.setDbRenderControl",
        "dcb.setClipControl",
        "dcb.setPrimitiveSetup",
        "dcb.setScanModeControl",
        "dcb.setSsharpInUserData",
        "dcb.setPointerInUserData",
        "dcb.triggerEvent",
        "dcb.writeAtEndOfPipe",
        "dcb.waitOnAddress",
        "dcb.dmaData",
        "dcb.flushShaderCachesAndWait?",
    };
    for (const char* m : other_dcb_methods) {
        call_fast(m, dcb_ptr, 0x1d0001000ull, 0x1d0002000ull, 0x1d0003000ull);
    }

    // Driver NID-imported draw/dispatch accounting (when BB_GNM_LIB=1).
    std::array<u32, 16> driver_cb{};
    Check(BbGnm::sceGnmDrawIndex(driver_cb.data(), 10, 36, 0x1e0004000ull, 0, 1) == 0,
          "sceGnmDrawIndex ok");
    Check(BbGnm::sceGnmDispatchDirect(driver_cb.data(), 9, 8, 8, 1, 0) == 0,
          "sceGnmDispatchDirect ok");

    const BbGnmDcb::Summary dcb_sum = BbGnmDcb::GetSummary();
    Check(dcb_sum.draw_calls == 5, "all 5 dcb.draw* methods counted");
    Check(dcb_sum.dispatch_calls == 2, "all 2 dcb.dispatch* methods counted");
    Check(dcb_sum.target_calls == 2, "both target methods counted");
    Check(dcb_sum.userdata_calls == 6, "user-data methods counted");
    Check(dcb_sum.state_calls == 16, "all 16 state/index-buffer methods counted");
    Check(dcb_sum.sync_calls == 5, "all 5 sync/dma methods counted");
    Check(dcb_sum.alloc_calls == 1 && dcb_sum.alloc_bytes == 128, "cb-alloc counted");
    Check(dcb_sum.active_dcbs >= 1, "active DCB tracked");
    if (BbGnmLib::Enabled()) {
        Check(dcb_sum.imported_draws == 1 && dcb_sum.imported_dispatches == 1,
              "NID-imported draw/dispatch counted when BB_GNM_LIB=1");
        Check(BbGnmObjects::IsKnownAddressForTest(0x1e0004000ull),
              "sceGnmDrawIndex index buffer published");
    }

    // Uniform GCN BC 4x4 block / mip-level sub-view (e.g. 1280x720 -> 320x180) is valid.
    BbGnmObjects::CountTsharp(tex_addr, u32(Gcn::DataFormat::Format32_32_32_32), 319, 179, 1);
    Check(BbGnmVerify::GetStats().mismatches == 0, "zero mismatches across all valid calls");

    // 3. Negative checks: verify that corrupted T# width, V# size, and RT address are caught.
    BbGnmObjects::CountTsharp(tex_addr, u32(Gcn::DataFormat::Format8_8_8_8), 639, 719, 4);
    BbGnmObjects::CountVsharp(cbuf_addr, u32(Gcn::DataFormat::Format32_32_32_32), 16, 10);
    BbGnmObjects::NoteColorTarget(0x1ff000000ull);
    Check(BbGnmVerify::GetStats().mismatches == 3, "corrupted T#/V#/RT metadata detected");

    // 4. SDK 4.00 Gfx4 sharp hooks and generic setUserData / setUserDataRegion provenance tickets.
    BbGnmReady::ResetForTest();
    BbGnmReady::SetWantedForTest(1);

    dcb.cmdptr = dcb.begin + 512;
    Gcn::Buffer vsharp4_gfx4{};
    vsharp4_gfx4.base_address = 0x1f0004000ull;
    vsharp4_gfx4.stride = 16;
    vsharp4_gfx4.num_records = 4;
    call_fast("dcb.setVsharpInUserDataGfx4", dcb_ptr, 0, 8,
              reinterpret_cast<u64>(&vsharp4_gfx4));
    Check(BbGnmObjects::IsKnownAddressForTest(0x1f0004000ull),
          "dcb.setVsharpInUserDataGfx4 V# published from rcx");
    Check(BbGnmReady::ConsumeLibSetReg(dcb.cmdptr),
          "dcb.setVsharpInUserDataGfx4 recorded provenance ticket");
    Check(!BbGnmReady::ConsumeLibSetReg(dcb.cmdptr),
          "ConsumeLibSetReg ticket was not one-shot");

    dcb.cmdptr += 64;
    Gcn::Image tsharp4_gfx4 = Gcn::Image::Null(false);
    tsharp4_gfx4.base_address = 0x1f0008000ull >> 8;
    tsharp4_gfx4.width = 127;
    tsharp4_gfx4.height = 127;
    call_fast("dcb.setTsharpInUserDataGfx4", dcb_ptr, 0, 4,
              reinterpret_cast<u64>(&tsharp4_gfx4));
    Check(BbGnmObjects::IsKnownAddressForTest(0x1f0008000ull),
          "dcb.setTsharpInUserDataGfx4 T# published from rcx");
    Check(BbGnmReady::ConsumeLibSetReg(dcb.cmdptr) && !BbGnmReady::ConsumeLibSetReg(dcb.cmdptr),
          "dcb.setTsharpInUserDataGfx4 one-shot ticket failed");

    for (const char* ud_hook :
         {"dcb.setSsharpInUserDataGfx4", "dcb.setUserData", "dcb.setUserDataRegion"}) {
        dcb.cmdptr += 64;
        call_fast(ud_hook, dcb_ptr, 0, 2, 0x12345678ull);
        Check(BbGnmReady::ConsumeLibSetReg(dcb.cmdptr) &&
                  !BbGnmReady::ConsumeLibSetReg(dcb.cmdptr),
              "setUserData/Gfx4S# one-shot provenance ticket failed");
    }
    BbGnmReady::ResetForTest();

    // 5. The pair gate's chosen-variant publication (BB_GNM_READY_CAPTURE_KEY / draw pool): the
    // record looks it up by (program address, stage, draw conditions, class); the Ready and the
    // non-Ready variant of the same conditions are kept apart (the oracle picks one), a repeated
    // choice of a class replaces that class only, and motion stays apart from the record's lookup.
    {
        constexpr u64 kAddr = 0x1e0010000ull;
        constexpr u32 kVs = 3; // Shader::SwStage::Vertex (runtime_info.h's table)
        const u32 cond = 0x01u | BbGnmReady::kChosenHasPs;
        BbGnmReady::ChosenStageInfo plain{};
        plain.pgm_addr = kAddr;
        plain.pgm_hash = 0x1111;
        plain.stage_state = 0x22;
        plain.stage_hash = 0x33;
        plain.sw_stage = kVs;
        plain.v2_bits = 1u << kVs;
        plain.conditions = cond;
        BbGnmReady::PublishChosenStage(plain);
        BbGnmReady::ChosenStageInfo out{};
        Check(BbGnmReady::PublishedChosenStage(kAddr, kVs, cond, false, out) &&
                  out.stage_hash == 0x33 && out.flags == 0,
              "the plain variant is published for its conditions and class");
        BbGnmReady::ChosenStageInfo other_conditions{};
        Check(!BbGnmReady::PublishedChosenStage(kAddr, kVs, 0x02u, false, other_conditions),
              "the variant is not published for another primitive");
        Check(!BbGnmReady::PublishedChosenStage(kAddr, kVs, cond, true, other_conditions),
              "the plain variant is not published as the Ready class");
        BbGnmReady::ChosenStageInfo ready = plain;
        ready.stage_hash = 0x44;
        ready.v2_bits = (1u << kVs) | Shader::AbiV2::ReadyStageBit;
        ready.flags = BbGnmReady::kStageReady;
        ready.stage_state = 0x55;
        BbGnmReady::PublishChosenStage(ready);
        Check(BbGnmReady::PublishedChosenStage(kAddr, kVs, cond, true, out) &&
                  out.stage_hash == 0x44 &&
                  (out.v2_bits & Shader::AbiV2::ReadyStageBit) != 0 && out.stage_state == 0x55,
              "the Ready variant of the same conditions is published beside the plain one");
        Check(BbGnmReady::PublishedChosenStage(kAddr, kVs, cond, false, out) &&
                  out.stage_hash == 0x33,
              "publishing the Ready class leaves the plain class in place");
        ready.stage_hash = 0x47;
        BbGnmReady::PublishChosenStage(ready);
        Check(BbGnmReady::PublishedChosenStage(kAddr, kVs, cond, true, out) &&
                  out.stage_hash == 0x47,
              "a repeated choice of the same class replaces that class");
        BbGnmReady::ChosenStageInfo motion = ready;
        motion.stage_hash = 0x66;
        motion.stage_state = 0x77;
        motion.v2_bits = 1u << kVs;
        motion.flags = 0;
        motion.conditions = cond | BbGnmReady::kChosenMotion;
        BbGnmReady::PublishChosenStage(motion);
        Check(BbGnmReady::PublishedChosenStage(kAddr, kVs, cond, true, out) &&
                  out.stage_hash == 0x47,
              "the record's non-motion lookup keeps the non-motion variant");
        Check(BbGnmReady::PublishedChosenStage(kAddr, kVs, cond | BbGnmReady::kChosenMotion, false,
                                               out) &&
                  out.stage_hash == 0x66,
              "the motion variant is published under its own conditions and class");
        BbGnmReady::ResetForTest();
        Check(!BbGnmReady::PublishedChosenStage(kAddr, kVs, cond, false, out),
              "ResetForTest clears the chosen-variant table");
    }

#if defined(__linux__)
    TlsCheckState tls{};
    dl_iterate_phdr(&InspectPhdr, &tls);
    if (tls.found_bbgpu) {
        Check(tls.bbgpu_tls_bytes < 100 * 1024, "libbbgpu.so PT_TLS MemSiz < 100 KiB");
    }
#endif

    for (const char* fast_name : {
             "dcb.setDepthBoundsRange",
             "dcb.setPolygonOffsetFront",
             "dcb.setPolygonOffsetBack",
             "dcb.setVsharpInUserDataGfx4",
             "dcb.setTsharpInUserDataGfx4",
             "dcb.setSsharpInUserDataGfx4",
             "dcb.drawIndex(inline)?",
             "dcb.callCommandBuffer",
             "ccb.incrementCeCounter",
             "ccb.incrementCeCounterForDispatchDraw?",
             "ccb.waitOnDeCounterDiff",
             "ccb.writeToCpRam?",
             "ccb.cpRamDump?",
             "ccb.allocateCpRamWrite",
             "ccb.callCommandBuffer",
             "dispatch.dmaData",
             "dispatch.prefetchIntoL2",
             "dispatch.dispatch",
             "dispatch.dispatchIndirect",
             "dispatch.setCsShader",
             "dispatch.setCsShaderWithModifier",
             "dispatch.allocateFromCommandBuffer",
             "dispatch.setVsharpInUserData?",
             "dispatch.setTsharpInUserData?",
             "dispatch.setSsharpInUserData",
             "dispatch.setPointerInUserData?",
             "dispatch.setUserDataRegion",
             "dispatch.setUserData",
             "dispatch.triggerEvent",
             "dispatch.writeReleaseMemEventSimple",
             "dispatch.writeReleaseMemEventWithInterrupt",
             "dispatch.writeReleaseMemEvent?",
             "dispatch.callCommandBuffer?",
             "dispatch.chainCommandBuffer",
             "dispatch.waitOnAddress",
             "dispatch.flushShaderCachesAndWait",
             "dispatch.waitForGraphicsWrites",
             "dispatch.writeEventStats",
             "dispatch.insertNop",
             "dispatch.signalSemaphore",
             "dispatch.waitSemaphore",
         }) {
        const BbGnmLib::Implementation* fimpl = BbGnmLib::FindImplementation(fast_name);
        Check(fimpl != nullptr && fimpl->observe != nullptr && fimpl->observe_fast != nullptr,
              fast_name);
    }

    // 6. Stage 2 ABI & 1-to-1 PM4 verification for `dcb.drawIndex(inline)?`, `ccb.*`, and `dispatch.*`.
    {
        BbCp::ZeroCp::SetRecordsModeForTest(BbCp::ZeroCp::RecordsMode::Verify);
        BbCp::ZeroCp::ResetRecordStateForTest();

        // 6a. `dcb.drawIndex(inline)?` (`0x10740a0`): rdi=dcb, esi=indexCount, rdx=inlineIndices, ecx=bytes
        alignas(16) std::array<u32, 64> inline_dcb_words{};
        FakeDcb inline_dcb{};
        inline_dcb.begin = reinterpret_cast<u64>(inline_dcb_words.data());
        inline_dcb.end = inline_dcb.begin + inline_dcb_words.size() * 4u;
        inline_dcb.cmdptr = inline_dcb.begin + 16u;
        const std::array<std::uint16_t, 6> tri_indices{0, 1, 2, 2, 1, 3};
        const u64 pre_draws = BbGnmDcb::GetSummary().draw_calls;
        call_fast("dcb.drawIndex(inline)?", reinterpret_cast<u64>(&inline_dcb), 6u,
                  reinterpret_cast<u64>(tri_indices.data()), sizeof(tri_indices));
        Check(BbGnmDcb::GetSummary().draw_calls == pre_draws + 1u,
              "dcb.drawIndex(inline)? incremented draw_calls");
        Check(BbGnmObjects::IsKnownAddressForTest((inline_dcb.cmdptr + 8u) & ~1ull),
              "dcb.drawIndex(inline)? published inline index slice at cmdptr + 8");

        // 6b. `ccb.*` hooks including swapped `0x11fd280` (DumpConstRam) & `0x11fd320` (WriteConstRam)
        alignas(16) std::array<u32, 64> ccb_words{};
        ccb_words.fill(2u << 30);
        FakeDcb ccb_hdr{};
        ccb_hdr.begin = reinterpret_cast<u64>(ccb_words.data());
        ccb_hdr.end = ccb_hdr.begin + ccb_words.size() * 4u;
        const u64 ccb_ptr = reinterpret_cast<u64>(&ccb_hdr);
        u32 coff = 0;

        // `0x11fd320` ("ccb.cpRamDump?" -> actual `writeToCpRam(dstOff=0x40, src, dwSize=2)`)
        const std::array<u32, 2> src_consts{0x13579BDFu, 0x2468ACE0u};
        ccb_hdr.cmdptr = ccb_hdr.begin + coff * 4u;
        call_fast("ccb.cpRamDump?", ccb_ptr, 0x40u, reinterpret_cast<u64>(src_consts.data()), 2u);
        ccb_words[coff + 0] = (3u << 30) | (2u << 16) | (u32(BbCp::Op::WriteConstRam) << 8);
        ccb_words[coff + 1] = 0x40u;
        ccb_words[coff + 2] = src_consts[0];
        ccb_words[coff + 3] = src_consts[1];
        coff += 4;

        // `0x11fd3e0` ("ccb.allocateCpRamWrite(dstOff=0x80, dwSize=2)")
        ccb_hdr.cmdptr = ccb_hdr.begin + coff * 4u;
        call_fast("ccb.allocateCpRamWrite", ccb_ptr, 0x80u, 2u);
        ccb_words[coff + 0] = (3u << 30) | (2u << 16) | (u32(BbCp::Op::WriteConstRam) << 8);
        ccb_words[coff + 1] = 0x80u;
        ccb_words[coff + 2] = 0xCAFE0001u;
        ccb_words[coff + 3] = 0xCAFE0002u;
        coff += 4;

        // `0x11fd280` ("ccb.writeToCpRam?" -> actual `cpRamDump(dstGpuAddr, srcOff=0x40, dwSize=4)`)
        const u64 ce_dump_dst = 0x1f0020000ull;
        ccb_hdr.cmdptr = ccb_hdr.begin + coff * 4u;
        call_fast("ccb.writeToCpRam?", ccb_ptr, ce_dump_dst, 0x40u, 4u);
        Check(BbGnmObjects::IsKnownAddressForTest(ce_dump_dst),
              "ccb.writeToCpRam? (cpRamDump) published destination GPU buffer");
        ccb_words[coff + 0] = (3u << 30) | (3u << 16) | (u32(BbCp::Op::DumpConstRam) << 8);
        ccb_words[coff + 1] = 0x40u;
        ccb_words[coff + 2] = 4u;
        ccb_words[coff + 3] = u32(ce_dump_dst);
        ccb_words[coff + 4] = u32(ce_dump_dst >> 32);
        coff += 5;

        // Out-of-bounds `0x11fd280` (`srcOff=0xBFF8, dwSize=4` -> `0xBFF8 + 16 > 0xC000` -> clamps `dwSize = 0`)
        ccb_hdr.cmdptr = ccb_hdr.begin + coff * 4u;
        call_fast("ccb.writeToCpRam?", ccb_ptr, ce_dump_dst, 0xBFF8u, 4u);
        ccb_words[coff + 0] = (3u << 30) | (3u << 16) | (u32(BbCp::Op::DumpConstRam) << 8);
        ccb_words[coff + 1] = 0xBFF8u;
        ccb_words[coff + 2] = 0u;
        ccb_words[coff + 3] = u32(ce_dump_dst);
        ccb_words[coff + 4] = u32(ce_dump_dst >> 32);
        coff += 5;

        // `0x11fd190` + `0x11fd230`
        ccb_hdr.cmdptr = ccb_hdr.begin + coff * 4u;
        call_fast("ccb.incrementCeCounter", ccb_ptr);
        ccb_words[coff + 0] = (3u << 30) | (0u << 16) | (u32(BbCp::Op::IncrementCeCounter) << 8);
        ccb_words[coff + 1] = 1u;
        coff += 2;

        ccb_hdr.cmdptr = ccb_hdr.begin + coff * 4u;
        call_fast("ccb.waitOnDeCounterDiff", ccb_ptr, 2u);
        ccb_words[coff + 0] = (3u << 30) | (0u << 16) | (u32(BbCp::Op::WaitOnDeCounterDiff) << 8);
        ccb_words[coff + 1] = 2u;
        coff += 2;

        std::vector<BbCp::ZeroCp::CcbHookRecord> ccb_recs;
        Check(BbCp::ZeroCp::OnSubmitGfxCcbRecords(
                  ccb_hdr.begin, std::span<const u32>(ccb_words.data(), coff), ccb_recs),
              "Stage 2 CCB hook records clean");
        Check(ccb_recs.size() == 6u && BbCp::ZeroCp::GetRecordStats().ccb_mismatches == 0u,
              "Stage 2 CCB hook records verified 6/6 against PM4 with 0 mismatches");

        // 6c. `dispatch.*` hooks on ACB verified 1-to-1 against PM4
        alignas(16) std::array<u32, 64> acb_words{};
        acb_words.fill(2u << 30);
        FakeDcb acb_hdr{};
        acb_hdr.begin = reinterpret_cast<u64>(acb_words.data());
        acb_hdr.end = acb_hdr.begin + acb_words.size() * 4u;
        const u64 acb_ptr = reinterpret_cast<u64>(&acb_hdr);
        u32 aoff = 0;

        // `dispatch.setVsharpInUserData?` (`0x108aad0`: rdi=acb, esi=slot, rdx=vsharp)
        Gcn::Buffer cs_vsharp{};
        cs_vsharp.base_address = 0x1f0030000ull;
        cs_vsharp.stride = 16;
        cs_vsharp.num_records = 8;
        acb_hdr.cmdptr = acb_hdr.begin;
        call_fast("dispatch.setVsharpInUserData?", acb_ptr, 2u, reinterpret_cast<u64>(&cs_vsharp));
        Check(BbGnmObjects::IsKnownAddressForTest(0x1f0030000ull),
              "dispatch.setVsharpInUserData? published compute V# from rdx");

        // `dispatch.dispatch` (`0x108a350`)
        acb_hdr.cmdptr = acb_hdr.begin + aoff * 4u;
        call_fast("dispatch.dispatch", acb_ptr, 4u, 2u, 1u);
        acb_words[aoff + 0] = (3u << 30) | (3u << 16) | (u32(BbCp::Op::DispatchDirect) << 8);
        acb_words[aoff + 1] = 4u;
        acb_words[aoff + 2] = 2u;
        acb_words[aoff + 3] = 1u;
        acb_words[aoff + 4] = 1u;
        aoff += 7;

        // `dispatch.writeReleaseMemEvent?` (`0x108b0f0`: rdi, esi=event, edx=dstSel, rcx=addr, r8=dataSel, r9=imm)
        const u64 rel_addr = 0x1f0040000ull;
        acb_hdr.cmdptr = acb_hdr.begin + aoff * 4u;
        call_fast("dispatch.writeReleaseMemEvent?", acb_ptr, 0x14u, 0u, rel_addr, 2u,
                  0x1122334455667788ull);
        acb_words[aoff + 0] = (3u << 30) | (5u << 16) | (u32(BbCp::Op::ReleaseMem) << 8);
        acb_words[aoff + 1] = 0x14u;
        acb_words[aoff + 2] = (2u << 29);
        acb_words[aoff + 3] = u32(rel_addr);
        acb_words[aoff + 4] = u32(rel_addr >> 32);
        acb_words[aoff + 5] = 0x55667788u;
        acb_words[aoff + 6] = 0x11223344u;
        aoff += 7;

        // `dispatch.callCommandBuffer?` (`0x108b330`)
        const u64 sub_acb = 0x1f0050000ull;
        acb_hdr.cmdptr = acb_hdr.begin + aoff * 4u;
        call_fast("dispatch.callCommandBuffer?", acb_ptr, sub_acb, 24u);
        acb_words[aoff + 0] = (3u << 30) | (2u << 16) | (u32(BbCp::Op::IndirectBuffer) << 8);
        acb_words[aoff + 1] = u32(sub_acb);
        acb_words[aoff + 2] = u32(sub_acb >> 32);
        acb_words[aoff + 3] = 24u;
        aoff += 4;

        std::vector<BbCp::ZeroCp::DcbNonDrawRecord> acb_recs;
        Check(BbCp::ZeroCp::OnSubmitGfxRecords(
                  acb_hdr.begin, std::span<const u32>(acb_words.data(), aoff), acb_recs),
              "Stage 2 ACB hook records clean");
        const auto rec_st = BbCp::ZeroCp::GetRecordStats();
        Check(acb_recs.size() == 3u && rec_st.missing_hook_records == 0u &&
                  rec_st.extra_hook_records == 0u && rec_st.field_mismatches == 0u,
              "Stage 2 ACB hook records verified 3/3 against PM4 with 0 mismatches");

        BbCp::ZeroCp::SetRecordsModeForTest(BbCp::ZeroCp::RecordsMode::Off);
        BbCp::ZeroCp::ResetRecordStateForTest();
    }

    std::printf("PASS: test_gnm_lib_42 (42/42 needed + Stage 2 inline/ccb/dispatch hooks verified)\n");
    return 0;
}
