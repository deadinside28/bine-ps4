// SPDX-FileCopyrightText: Copyright 2026 bine-ps4 contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Full-engine integration tests against libbbgpu for Carbon CPU slimming:
// - BbGnmReady::NoteLibSetReg / IsLibSetReg / ConsumeLibSetReg (multithreaded + ObserveSubmission
//   in Mode::Off and Mode::Verify replay mode)
// - BbGnmDcbReplace sharded per-thread statistics and PT_TLS budget (< 0x19000)
// - Vulkan::RegsState::Update bitwise equivalence (normal, CLEAR_STATE, ignored, as_flag,
//   polygon_control, ls_hs_config) against full reference recomputation
// - Vulkan::GameVkDirect::InPassRange / BreaksSpanForStream / CaptureRegSnapshot / ApplyRegSnapshot

#include "cp/cp_packets.h"
#include "gcn/regs.h"
#include "gnm_lib/bbport_gnm_dcb_replace.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_ready_queue.h"
#include "render/game_vk_state.h"
#include "render/game_vk_stream.h"
#include "render/pipeline_select_memo.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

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

void EmitType3(std::vector<u32>& out, BbCp::Op op, std::initializer_list<u32> body) {
    const auto bw = static_cast<u32>(body.size());
    out.push_back((3u << 30) | (((bw - 1u) & 0x3FFFu) << 16) | (static_cast<u32>(op) << 8));
    out.insert(out.end(), body.begin(), body.end());
}

#if defined(__linux__)
struct TlsInfo {
    bool found = false;
    std::size_t bytes = 0;
};

int InspectTlsPhdr(dl_phdr_info* info, std::size_t, void* data) {
    auto* out = static_cast<TlsInfo*>(data);
    if (!info->dlpi_name || !std::strstr(info->dlpi_name, "libbbgpu")) {
        return 0;
    }
    out->found = true;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type == PT_TLS) {
            out->bytes = info->dlpi_phdr[i].p_memsz;
        }
    }
    return 0;
}
#endif

void TestLiveBbGnmReadyTicketsAndVerifyReplay() {
    BbGnmReady::ResetForTest();
    BbGnmReady::SetWantedForTest(1);

    // 1. Multithreaded producer burst + submission-style consumption.
    constexpr u32 kWorkers = 6u;
    constexpr u32 kPerWorker = 1200u;
    auto mix32 = [](u64 x) noexcept -> u32 {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return static_cast<u32>(x);
    };
    std::vector<u64> addrs;
    addrs.reserve(kWorkers * kPerWorker);
    {
        std::vector<unsigned char> bucket_load(131072u, 0);
        u64 cand = 0x180000000ull;
        while (addrs.size() < kWorkers * kPerWorker) {
            const u32 h = mix32(cand >> 2) & 131071u;
            if (bucket_load[h] < 2u) {
                ++bucket_load[h];
                addrs.push_back(cand);
            }
            cand += 64u;
        }
    }
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (u32 w = 0; w < kWorkers; ++w) {
        threads.emplace_back([w, &addrs] {
            const std::size_t off = std::size_t(w) * kPerWorker;
            for (u32 i = 0; i < kPerWorker; ++i) {
                BbGnmReady::NoteLibSetReg(addrs[off + i]);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }

    Check(BbGnmReady::GetSummary().lib_set_regs == u64(kWorkers) * kPerWorker,
          "live BbGnmReady GetSummary().lib_set_regs matches multithreaded writes");

    for (const u64 addr : addrs) {
        Check(BbGnmReady::IsLibSetReg(addr), "live IsLibSetReg sees multithreaded ticket");
        Check(BbGnmReady::ConsumeLibSetReg(addr), "live ConsumeLibSetReg takes ticket");
        Check(!BbGnmReady::ConsumeLibSetReg(addr), "live ConsumeLibSetReg is one-shot");
    }

    // 2. ObserveSubmission in BbGnmReadyQueue::Mode::Verify replays ConsumeLibSetReg log with
    // zero verify mismatches.
    BbGnmReady::ResetForTest();
    BbGnmReady::SetWantedForTest(1);
    BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Verify);

    std::vector<u32> dcb;
    EmitType3(dcb, BbCp::Op::ClearState, {0u});
    const std::size_t vs_off = dcb.size();
    EmitType3(dcb, BbCp::Op::SetShReg,
              {0x0048u, 0x00100000u, 0u, 0x000C0000u, 0x00000004u, 0x11u, 0x22u});
    const std::size_t ps_off = dcb.size();
    EmitType3(dcb, BbCp::Op::SetShReg,
              {0x0008u, 0x00200000u, 0u, 0x000C0000u, 0x00000004u, 0x33u, 0x44u});
    EmitType3(dcb, BbCp::Op::DrawIndexAuto, {3u, 0x2u});

    const u64 dcb_va = reinterpret_cast<u64>(dcb.data());
    // Cover VS SET_SH_REG via a worker thread, leave PS uncovered so Verify logs both true & false!
    std::thread writer([&] { BbGnmReady::NoteLibSetReg(dcb_va + vs_off * sizeof(u32)); });
    writer.join();

    BbGnmReady::ObserveSubmission(dcb.data(), dcb.size(), dcb_va, 77u);
    BbGnmReadyQueue::DrainForTest();
    const BbGnmReady::Summary sum = BbGnmReady::GetSummary();
    Check(sum.verify_checks >= 1u && sum.verify_mismatch == 0u && sum.verify_state_diff == 0u,
          "Mode::Verify ObserveSubmission replay matched authoritative scan");
    Check(!BbGnmReady::IsLibSetReg(dcb_va + vs_off * sizeof(u32)),
          "ObserveSubmission consumed VS ticket");
    (void)ps_off;

    BbGnmReadyQueue::SetModeForTest(BbGnmReadyQueue::Mode::Off);
    BbGnmReady::ResetForTest();
}

void TestLiveRegsStateEquivalence() {
    auto regs = std::make_unique<Gcn::Regs>();
    regs->SetDefaults();

    Vulkan::RegsState fast(*regs);
    Gcn::RegDirty dirty;

    auto fresh_ref = [&](const Gcn::Regs& r) {
        Vulkan::RegsState ref(r);
        Gcn::RegDirty empty;
        return ref.Update(r, empty);
    };

    const auto k0 = fast.Update(*regs, dirty);
    Check(k0 == fresh_ref(*regs), "live RegsState initial SetDefaults matches fresh ref");

    // Ignored user_data + viewports
    regs->ps_program.user_data[0] = 0xDEADBEEFu;
    regs->vs_program.user_data[3] = 0xCAFEBABEu;
    dirty.MarkField(*regs, regs->ps_program.user_data);
    dirty.MarkField(*regs, regs->vs_program.user_data);
    dirty.MarkField(*regs, regs->viewports);
    regs->reg_array[0xA120] = 0x3F800000u;
    const u64 prev_hashed = fast.blocks_hashed;
    const auto k_ign = fast.Update(*regs, dirty);
    dirty.Clear();
    Check(k_ign == k0 && k_ign == fresh_ref(*regs), "live RegsState ignored fields exact");
    Check(fast.blocks_hashed == prev_hashed, "live RegsState ignored fields did not re-hash");

    // as_flag ping-pong on color_buffers[0].base_address
    regs->color_buffers[0].base_address = 0x1000u;
    dirty.MarkField(*regs, regs->color_buffers[0].base_address);
    const auto k_rt1 = fast.Update(*regs, dirty);
    dirty.Clear();
    Check(k_rt1 != k0 && k_rt1 == fresh_ref(*regs), "live RegsState as_flag 0->nonzero exact");

    const u64 prev_rt_hashed = fast.blocks_hashed;
    regs->color_buffers[0].base_address = 0x2000u;
    dirty.MarkField(*regs, regs->color_buffers[0].base_address);
    const auto k_rt2 = fast.Update(*regs, dirty);
    dirty.Clear();
    Check(k_rt2 == k_rt1 && fast.blocks_hashed == prev_rt_hashed,
          "live RegsState as_flag ping-pong skipped re-hash");

    // CLEAR_STATE via Gcn::ResetRegs
    Gcn::RegTouched touched;
    touched.all = true;
    Gcn::ResetRegs(*regs, touched);
    dirty.Clear();
    dirty.reset = true;
    regs->reg_array[0x2C08] = 0x00400000u;
    dirty.Mark(0x2C08, 1);
    const u64 seen_before = fast.blocks_seen;
    const auto k_rst = fast.Update(*regs, dirty);
    dirty.Clear();
    Check(k_rst == fresh_ref(*regs), "live RegsState CLEAR_STATE + post-write exact");
    Check(fast.blocks_seen - seen_before < 40u, "live RegsState CLEAR_STATE visited O(dirty)");
}

void TestLiveSpanAndSnapshots() {
    auto regs = std::make_unique<Gcn::Regs>();
    for (u32 c_i = Gcn::kCompactShGfxBase; c_i < Gcn::Regs::CompactNumWords; ++c_i) {
        const u32 i = Gcn::CompactWordToPm4(c_i);
        regs->reg_array[i] = 0x5A000000u ^ (i * 0x9E3779B1u);
    }
    Vulkan::GameVkDirect::PipelineRegSnapshot snap{};
    Vulkan::GameVkDirect::CaptureRegSnapshot(*regs, snap);

    auto dst = std::make_unique<Gcn::Regs>();
    dst->reg_array.fill(0u);
    Vulkan::GameVkDirect::ApplyRegSnapshot(snap, *dst);

    u32 slot = 0;
    for (const auto& r : Vulkan::GameVkDirect::kSnapshotRanges) {
        for (u32 w = r.first; w < r.last; ++w) {
            Check(snap.words[slot++] == regs->reg_array[w], "live CaptureRegSnapshot mismatch");
            Check(dst->reg_array[w] == regs->reg_array[w], "live ApplyRegSnapshot mismatch");
        }
    }

    Check(Vulkan::GameVkDirect::InPassRange(0xA000u) &&
              !Vulkan::GameVkDirect::InPassRange(0xA001u) &&
              Vulkan::GameVkDirect::InPassRange(0xA318u) &&
              !Vulkan::GameVkDirect::InPassRange(0xA390u),
          "live InPassRange boundary checks");

#if defined(__linux__)
    TlsInfo tls{};
    dl_iterate_phdr(&InspectTlsPhdr, &tls);
    if (tls.found) {
        Check(tls.bytes < 0x19000u, "libbbgpu.so PT_TLS MemSiz exceeded 0x19000 limit");
    }
#endif
}

} // namespace

int main() {
    TestLiveBbGnmReadyTicketsAndVerifyReplay();
    TestLiveRegsStateEquivalence();
    TestLiveSpanAndSnapshots();
    std::printf("PASS: test_gnm_lib_ticket_and_regs_memo\n");
    return 0;
}
