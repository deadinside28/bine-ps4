// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: lock-free self-verification of libGnm fast observers (BB_GNM_LIB=1 BB_GNM_LIB_VERIFY=1).
// Compares T# (base/width/height), V# (base/size) and RenderTarget/DepthRenderTarget addresses
// recorded by observe_fast against what the PM4 decoder and draw path read on the frame.
#pragma once

#include <cstdint>

namespace BbGnmVerify {

struct Stats {
    std::uint64_t tsharp_packets_checked;
    std::uint64_t vsharp_packets_checked;
    std::uint64_t tsharp_draws_checked;
    std::uint64_t vsharp_draws_checked;
    std::uint64_t rt_checked;
    std::uint64_t db_checked;
    std::uint64_t mismatches;
};

/// True when both BB_GNM_LIB=1 and BB_GNM_LIB_VERIFY=1 are active.
bool Enabled();

/// Observer producers (guest threads, lock-free).
void RecordTsharpPacket(std::uint64_t packet_guest, std::uint64_t base_addr, std::uint32_t width,
                        std::uint32_t height);
void RecordVsharpPacket(std::uint64_t packet_guest, std::uint64_t base_addr,
                        std::uint32_t size_bytes);
void RecordTextureShape(std::uint64_t base_addr, std::uint32_t width, std::uint32_t height);
void RecordConstantBuffer(std::uint64_t base_addr, std::uint32_t aligned_size);
void InvalidateConstantBuffer(std::uint64_t base_addr);
void RecordColorTarget(std::uint64_t base_addr, std::uint32_t width, std::uint32_t height);
void RecordDepthTarget(std::uint64_t base_addr);

/// PM4 decoder & draw-path consumers (GPU thread, lock-free).
void OnRegisterPacket(std::uint32_t index, const std::uint32_t* values, std::uint32_t count,
                      std::uint64_t packet_guest);
void VerifyTsharpBind(std::uint64_t base_addr, std::uint32_t pixel_width,
                      std::uint32_t pixel_height);
void VerifyVsharpBind(std::uint64_t base_addr, std::uint32_t format, std::uint32_t stride,
                      std::uint64_t size_bytes);
void VerifyColorTargetBind(std::uint64_t base_addr);
void VerifyDepthTargetBind(std::uint64_t base_addr);

/// Snapshot of counters and periodic log line.
Stats GetStats();
void Report();

/// Unit-test helpers.
void ResetForTest(bool force_enable);

} // namespace BbGnmVerify
