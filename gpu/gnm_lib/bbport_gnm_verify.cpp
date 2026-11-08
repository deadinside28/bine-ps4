// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_verify.h"

#include "gcn/formats.h"
#include "gcn/regs_targets.h"
#include "gcn/sharps.h"
#include "gnm_lib/bbport_gnm_lib.h"

#include <atomic>
#include <cstdio>
#include <cstring>

namespace BbGnmVerify {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u64 kAddr44Mask = (u64(1) << 44) - 1;
constexpr u64 kAddr40Mask = (u64(1) << 40) - 1;
constexpr u32 kDbZInfoReg = 0xA010;
constexpr u32 kCbColor0BaseReg = 0xA318;
constexpr u32 kCbColorStride = 15;
constexpr u32 kNumColorTargets = 8;

enum PacketKind : u8 {
    kPacketNone = 0,
    kPacketTsharp = 1,
    kPacketVsharp = 2,
};

// Direct-mapped seqlock table of expected SET_SH_REG descriptors keyed by guest packet address.
constexpr u32 kPacketSlots = 1u << 16;
constexpr u32 kPacketMask = kPacketSlots - 1;

struct PacketSlot {
    std::atomic<u32> seq{0};
    std::atomic<u64> key{0};
    std::atomic<u64> addr{0};
    std::atomic<u64> shape{0};
};
PacketSlot g_packets[kPacketSlots];

// 4-way shape cache keyed by 256B-aligned texture address.
// Single-word packing: bits 0..35 = (addr >> 8), bits 36..49 = (w - 1), bits 50..63 = (h - 1).
constexpr u32 kTexBuckets = 1u << 12;
constexpr u32 kTexMask = kTexBuckets - 1;
constexpr u32 kTexWays = 4;

struct TexBucket {
    std::atomic<u64> ways[kTexWays]{};
};
TexBucket g_tex_buckets[kTexBuckets];

// 2-way recent constant-buffer slice cache.
// Single-word packing: bits 0..39 = base_addr, bits 40..63 = (aligned_size >> 4).
constexpr u32 kCbufBuckets = 1u << 12;
constexpr u32 kCbufMask = kCbufBuckets - 1;

struct CbufBucket {
    std::atomic<u64> entry0{0};
    std::atomic<u64> entry1{0};
};
CbufBucket g_cbuf_buckets[kCbufBuckets];

// Open-addressed lock-free sets of known color and depth render-target base addresses.
constexpr u32 kTargetSlots = 1u << 12;
constexpr u32 kTargetMask = kTargetSlots - 1;
constexpr u32 kTargetProbe = 64;

std::atomic<u64> g_color_targets[kTargetSlots];
std::atomic<u64> g_depth_targets[kTargetSlots];
std::atomic<u64> g_color_recorded{0};
std::atomic<u64> g_depth_recorded{0};

std::atomic<u64> g_tsharp_pkt_checked{0};
std::atomic<u64> g_vsharp_pkt_checked{0};
std::atomic<u64> g_tsharp_draw_checked{0};
std::atomic<u64> g_vsharp_draw_checked{0};
std::atomic<u64> g_rt_checked{0};
std::atomic<u64> g_db_checked{0};
std::atomic<u64> g_mismatches{0};
std::atomic<u32> g_logged_mismatches{0};
std::atomic<int> g_test_override{-1};

u64 Mix(u64 value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    return value ^ (value >> 33);
}

void NoteMismatch(const char* what, u64 addr, u64 expected_a, u64 expected_b, u64 got_a,
                  u64 got_b) {
    g_mismatches.fetch_add(1, std::memory_order_relaxed);
    const u32 seen = g_logged_mismatches.fetch_add(1, std::memory_order_relaxed);
    if (seen < 8) {
        std::printf("gnm verify MISMATCH (%s) at 0x%llx: expected (%llu, %llu), got (%llu, %llu)\n",
                    what, static_cast<unsigned long long>(addr),
                    static_cast<unsigned long long>(expected_a),
                    static_cast<unsigned long long>(expected_b),
                    static_cast<unsigned long long>(got_a),
                    static_cast<unsigned long long>(got_b));
    }
}

void PublishPacket(u64 packet_guest, PacketKind kind, u64 base_addr, u64 shape) {
    if (!packet_guest) {
        return;
    }
    const u64 guest_low = packet_guest & kAddr44Mask;
    PacketSlot& slot = g_packets[u32(Mix(guest_low)) & kPacketMask];
    u32 s = slot.seq.load(std::memory_order_relaxed);
    while ((s & 1u) != 0 ||
           !slot.seq.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
        s = slot.seq.load(std::memory_order_relaxed);
    }
    slot.addr.store(base_addr & kAddr44Mask, std::memory_order_relaxed);
    slot.shape.store(shape, std::memory_order_relaxed);
    slot.key.store(guest_low | (u64(kind) << 56), std::memory_order_relaxed);
    slot.seq.store(s + 2u, std::memory_order_release);
}

void InsertTarget(std::atomic<u64>* table, u64 addr) {
    addr &= kAddr44Mask;
    if (!addr) {
        return;
    }
    u32 idx = u32(Mix(addr)) & kTargetMask;
    for (u32 probe = 0; probe < kTargetProbe; ++probe, idx = (idx + 1) & kTargetMask) {
        u64 seen = table[idx].load(std::memory_order_relaxed);
        if (seen == addr) {
            return;
        }
        if (seen == 0 &&
            table[idx].compare_exchange_strong(seen, addr, std::memory_order_relaxed,
                                               std::memory_order_relaxed)) {
            return;
        }
        if (seen == addr) {
            return;
        }
    }
}

bool ContainsTarget(const std::atomic<u64>* table, u64 addr) {
    addr &= kAddr44Mask;
    if (!addr) {
        return true;
    }
    u32 idx = u32(Mix(addr)) & kTargetMask;
    for (u32 probe = 0; probe < kTargetProbe; ++probe, idx = (idx + 1) & kTargetMask) {
        const u64 seen = table[idx].load(std::memory_order_relaxed);
        if (seen == addr) {
            return true;
        }
        if (seen == 0) {
            return false;
        }
    }
    return true; // probe cap saturated: do not report a false mismatch
}

} // namespace

bool Enabled() {
    const int override_state = g_test_override.load(std::memory_order_relaxed);
    if (override_state >= 0) {
        return override_state != 0;
    }
    return BbGnmLib::VerifyEnabled();
}

void RecordTsharpPacket(u64 packet_guest, u64 base_addr, u32 width, u32 height) {
    if (!Enabled() || !packet_guest) {
        return;
    }
    PublishPacket(packet_guest, kPacketTsharp, base_addr, u64(width) | (u64(height) << 32));
    RecordTextureShape(base_addr, width, height);
}

void RecordVsharpPacket(u64 packet_guest, u64 base_addr, u32 size_bytes) {
    if (!Enabled() || !packet_guest) {
        return;
    }
    PublishPacket(packet_guest, kPacketVsharp, base_addr, size_bytes);
}

void RecordTextureShape(u64 base_addr, u32 width, u32 height) {
    if (!Enabled() || !base_addr || width == 0 || height == 0 || width > 16384 || height > 16384) {
        return;
    }
    const u64 base_256b = (base_addr & kAddr44Mask) >> 8;
    const u64 packed = (base_256b & ((u64(1) << 36) - 1)) | (u64(width - 1) << 36) |
                       (u64(height - 1) << 50);
    TexBucket& bucket = g_tex_buckets[u32(Mix(base_256b)) & kTexMask];
    for (u32 i = 0; i < kTexWays; ++i) {
        const u64 cur = bucket.ways[i].load(std::memory_order_relaxed);
        if (cur == packed) {
            return;
        }
        if (cur == 0) {
            bucket.ways[i].store(packed, std::memory_order_relaxed);
            return;
        }
    }
    // Shift ways to keep the 4 newest shapes at this bucket.
    for (u32 i = kTexWays - 1; i > 0; --i) {
        bucket.ways[i].store(bucket.ways[i - 1].load(std::memory_order_relaxed),
                             std::memory_order_relaxed);
    }
    bucket.ways[0].store(packed, std::memory_order_relaxed);
}

void RecordConstantBuffer(u64 base_addr, u32 aligned_size) {
    if (!Enabled() || !base_addr || aligned_size == 0) {
        return;
    }
    const u64 addr40 = base_addr & kAddr40Mask;
    const u64 size_units = (aligned_size >> 4) & 0xffffffu;
    if (size_units == 0) {
        return;
    }
    const u64 packed = addr40 | (size_units << 40);
    CbufBucket& bucket = g_cbuf_buckets[u32(Mix(addr40)) & kCbufMask];
    const u64 prev0 = bucket.entry0.load(std::memory_order_relaxed);
    if (prev0 == packed) {
        return;
    }
    if ((prev0 & kAddr40Mask) == addr40) {
        bucket.entry1.store(prev0, std::memory_order_relaxed);
    } else {
        bucket.entry1.store(0, std::memory_order_relaxed);
    }
    bucket.entry0.store(packed, std::memory_order_relaxed);
}

void InvalidateConstantBuffer(u64 base_addr) {
    if (!Enabled() || !base_addr) {
        return;
    }
    const u64 addr40 = base_addr & kAddr40Mask;
    CbufBucket& bucket = g_cbuf_buckets[u32(Mix(addr40)) & kCbufMask];
    if ((bucket.entry0.load(std::memory_order_relaxed) & kAddr40Mask) == addr40) {
        bucket.entry0.store(0, std::memory_order_relaxed);
        bucket.entry1.store(0, std::memory_order_relaxed);
    }
}

void RecordColorTarget(u64 base_addr, u32 width, u32 height) {
    if (!Enabled() || !base_addr) {
        return;
    }
    InsertTarget(g_color_targets, base_addr);
    g_color_recorded.fetch_add(1, std::memory_order_relaxed);
    if (width != 0 && height != 0) {
        RecordTextureShape(base_addr, width, height);
    }
}

void RecordDepthTarget(u64 base_addr) {
    if (!Enabled() || !base_addr) {
        return;
    }
    InsertTarget(g_depth_targets, base_addr);
    g_depth_recorded.fetch_add(1, std::memory_order_relaxed);
}

void OnRegisterPacket(u32 index, const u32* values, u32 count, u64 packet_guest) {
    if (!Enabled() || !values || count == 0) {
        return;
    }
    if (packet_guest != 0 && (count == 4 || count == 8)) {
        const u64 guest_low = packet_guest & kAddr44Mask;
        PacketSlot& slot = g_packets[u32(Mix(guest_low)) & kPacketMask];
        const u32 s1 = slot.seq.load(std::memory_order_acquire);
        if ((s1 & 1u) == 0) {
            u64 seen = slot.key.load(std::memory_order_relaxed);
            const u64 expected_addr = slot.addr.load(std::memory_order_relaxed);
            const u64 expected_shape = slot.shape.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seen != 0 && (seen & kAddr44Mask) == guest_low &&
                slot.seq.load(std::memory_order_relaxed) == s1) {
                // Under BB_COPY_GPU_BUFFERS=1, `values` comes from an earlier frame's copied DCB
                // while `packet_guest + 8` in live guest memory may already hold a later frame's
                // wrapped ring packet; only consume `slot` when live guest memory matches `values`.
                const auto* live_values = reinterpret_cast<const u32*>(packet_guest + 8);
                const bool ring_same =
                    (live_values == values) ||
                    (std::memcmp(live_values, values, count * sizeof(u32)) == 0);
                const PacketKind kind = PacketKind(seen >> 56);
                if (ring_same &&
                    slot.key.compare_exchange_strong(seen, 0, std::memory_order_acq_rel,
                                                     std::memory_order_relaxed) &&
                    slot.seq.load(std::memory_order_acquire) == s1) {
                    if (kind == kPacketTsharp && count == 8) {
                        Gcn::Image img{};
                        std::memcpy(&img, values, sizeof(img));
                        const u64 got_addr = img.Address() & kAddr44Mask;
                        const u32 got_w = u32(img.width) + 1;
                        const u32 got_h = u32(img.height) + 1;
                        const u32 exp_w = u32(expected_shape & 0xffffffffu);
                        const u32 exp_h = u32(expected_shape >> 32);
                        g_tsharp_pkt_checked.fetch_add(1, std::memory_order_relaxed);
                        if (got_addr != expected_addr || got_w != exp_w || got_h != exp_h) {
                            NoteMismatch("PM4 T#", expected_addr, exp_w, exp_h,
                                         got_addr == expected_addr ? got_w : got_addr, got_h);
                        }
                    } else if (kind == kPacketVsharp && count == 4) {
                        Gcn::Buffer buf{};
                        std::memcpy(&buf, values, sizeof(buf));
                        const u64 got_addr = u64(buf.base_address) & kAddr44Mask;
                        const u32 got_size = buf.GetSize();
                        const u32 exp_size = u32(expected_shape);
                        g_vsharp_pkt_checked.fetch_add(1, std::memory_order_relaxed);
                        if (got_addr != expected_addr || got_size != exp_size) {
                            NoteMismatch("PM4 V#", expected_addr, expected_addr, exp_size, got_addr,
                                         got_size);
                        }
                    }
                }
            }
        }
    }

    // Color target SET_CONTEXT_REG (CB_COLOR0_BASE + slot * 15).
    if (index >= kCbColor0BaseReg &&
        index < kCbColor0BaseReg + kNumColorTargets * kCbColorStride &&
        ((index - kCbColor0BaseReg) % kCbColorStride) == 0) {
        const u64 rt_addr = (u64(values[0]) << 8) & kAddr44Mask;
        if (rt_addr != 0 && g_color_recorded.load(std::memory_order_relaxed) != 0) {
            g_rt_checked.fetch_add(1, std::memory_order_relaxed);
            if (!ContainsTarget(g_color_targets, rt_addr)) {
                NoteMismatch("PM4 ColorTarget", rt_addr, rt_addr, 1, rt_addr, 0);
            }
        }
    } else if (index == kDbZInfoReg && count >= 8) {
        Gcn::DepthBuffer db{};
        std::memcpy(&db, values, sizeof(db));
        if (db.DepthValid() && g_depth_recorded.load(std::memory_order_relaxed) != 0) {
            const u64 db_addr = db.DepthAddress() & kAddr44Mask;
            if (db_addr != 0) {
                g_db_checked.fetch_add(1, std::memory_order_relaxed);
                if (!ContainsTarget(g_depth_targets, db_addr)) {
                    NoteMismatch("PM4 DepthTarget", db_addr, db_addr, 1, db_addr, 0);
                }
            }
        }
    }
}

bool ShapesCompatible(u32 w1, u32 h1, u32 w2, u32 h2) {
    if (w1 == w2 && h1 == h2) {
        return true;
    }
    // GCN mip-view RenderTargets/UAVs and BC 4x4 block-alias UAVs share mip0 base_address while
    // scaling both width and height by the exact same power-of-two shift.
    for (u32 s = 1; s <= 8; ++s) {
        const u32 mask = (1u << s) - 1u;
        if ((w1 >> s) >= 1 && (h1 >> s) >= 1 && (w1 >> s) == w2 && (h1 >> s) == h2 &&
            (w1 & mask) == 0 && (h1 & mask) == 0) {
            return true;
        }
        if ((w2 >> s) >= 1 && (h2 >> s) >= 1 && (w2 >> s) == w1 && (h2 >> s) == h1 &&
            (w2 & mask) == 0 && (h2 & mask) == 0) {
            return true;
        }
    }
    return false;
}

void VerifyTsharpBind(u64 base_addr, u32 pixel_width, u32 pixel_height) {
    if (!Enabled() || !base_addr || pixel_width == 0 || pixel_height == 0 ||
        pixel_width > 16384 || pixel_height > 16384) {
        return;
    }
    const u64 base_256b = (base_addr & kAddr44Mask) >> 8;
    const u64 base_key = base_256b & ((u64(1) << 36) - 1);
    const TexBucket& bucket = g_tex_buckets[u32(Mix(base_256b)) & kTexMask];
    bool any_for_addr = false;
    u32 first_w = 0;
    u32 first_h = 0;
    for (u32 i = 0; i < kTexWays; ++i) {
        const u64 cur = bucket.ways[i].load(std::memory_order_relaxed);
        if (cur == 0 || (cur & ((u64(1) << 36) - 1)) != base_key) {
            continue;
        }
        const u32 w = u32((cur >> 36) & 0x3fffu) + 1;
        const u32 h = u32((cur >> 50) & 0x3fffu) + 1;
        if (!any_for_addr) {
            any_for_addr = true;
            first_w = w;
            first_h = h;
        }
        if (ShapesCompatible(w, h, pixel_width, pixel_height)) {
            g_tsharp_draw_checked.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    if (any_for_addr) {
        g_tsharp_draw_checked.fetch_add(1, std::memory_order_relaxed);
        NoteMismatch("Draw T#", base_addr, first_w, first_h, pixel_width, pixel_height);
    }
}

void VerifyVsharpBind(u64 base_addr, u32 format, u32 stride, u64 size_bytes) {
    if (!Enabled() || !base_addr || stride != 16 ||
        format != u32(Gcn::DataFormat::Format32_32_32_32)) {
        return;
    }
    const u64 addr40 = base_addr & kAddr40Mask;
    const CbufBucket& bucket = g_cbuf_buckets[u32(Mix(addr40)) & kCbufMask];
    const u64 e0 = bucket.entry0.load(std::memory_order_relaxed);
    if (e0 == 0 || (e0 & kAddr40Mask) != addr40) {
        return;
    }
    const u64 s0 = ((e0 >> 40) & 0xffffffu) << 4;
    if (size_bytes == s0) {
        g_vsharp_draw_checked.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 e1 = bucket.entry1.load(std::memory_order_relaxed);
    if (e1 != 0 && (e1 & kAddr40Mask) == addr40) {
        const u64 s1 = ((e1 >> 40) & 0xffffffu) << 4;
        if (size_bytes == s1) {
            g_vsharp_draw_checked.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    g_vsharp_draw_checked.fetch_add(1, std::memory_order_relaxed);
    NoteMismatch("Draw V#", base_addr, addr40, s0, addr40, size_bytes);
}

void VerifyColorTargetBind(u64 base_addr) {
    if (!Enabled() || !base_addr || g_color_recorded.load(std::memory_order_relaxed) == 0) {
        return;
    }
    g_rt_checked.fetch_add(1, std::memory_order_relaxed);
    if (!ContainsTarget(g_color_targets, base_addr)) {
        NoteMismatch("Draw ColorTarget", base_addr, base_addr, 1, base_addr, 0);
    }
}

void VerifyDepthTargetBind(u64 base_addr) {
    if (!Enabled() || !base_addr || g_depth_recorded.load(std::memory_order_relaxed) == 0) {
        return;
    }
    g_db_checked.fetch_add(1, std::memory_order_relaxed);
    if (!ContainsTarget(g_depth_targets, base_addr)) {
        NoteMismatch("Draw DepthTarget", base_addr, base_addr, 1, base_addr, 0);
    }
}

Stats GetStats() {
    return {
        g_tsharp_pkt_checked.load(std::memory_order_relaxed),
        g_vsharp_pkt_checked.load(std::memory_order_relaxed),
        g_tsharp_draw_checked.load(std::memory_order_relaxed),
        g_vsharp_draw_checked.load(std::memory_order_relaxed),
        g_rt_checked.load(std::memory_order_relaxed),
        g_db_checked.load(std::memory_order_relaxed),
        g_mismatches.load(std::memory_order_relaxed),
    };
}

void Report() {
    if (!Enabled()) {
        return;
    }
    const Stats s = GetStats();
    const u64 total = s.tsharp_packets_checked + s.vsharp_packets_checked +
                      s.tsharp_draws_checked + s.vsharp_draws_checked + s.rt_checked +
                      s.db_checked;
    std::printf("gnm verify: checked %llu (T# pm4 %llu + draw %llu, V# pm4 %llu + draw %llu, "
                "RT %llu, DB %llu), mismatches = %llu\n",
                static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(s.tsharp_packets_checked),
                static_cast<unsigned long long>(s.tsharp_draws_checked),
                static_cast<unsigned long long>(s.vsharp_packets_checked),
                static_cast<unsigned long long>(s.vsharp_draws_checked),
                static_cast<unsigned long long>(s.rt_checked),
                static_cast<unsigned long long>(s.db_checked),
                static_cast<unsigned long long>(s.mismatches));
}

void ResetForTest(bool force_enable) {
    g_test_override.store(force_enable ? 1 : 0, std::memory_order_relaxed);
    for (PacketSlot& s : g_packets) {
        s.seq.store(0, std::memory_order_relaxed);
        s.key.store(0, std::memory_order_relaxed);
        s.addr.store(0, std::memory_order_relaxed);
        s.shape.store(0, std::memory_order_relaxed);
    }
    for (TexBucket& b : g_tex_buckets) {
        for (auto& w : b.ways) {
            w.store(0, std::memory_order_relaxed);
        }
    }
    for (CbufBucket& b : g_cbuf_buckets) {
        b.entry0.store(0, std::memory_order_relaxed);
        b.entry1.store(0, std::memory_order_relaxed);
    }
    for (auto& t : g_color_targets) {
        t.store(0, std::memory_order_relaxed);
    }
    for (auto& t : g_depth_targets) {
        t.store(0, std::memory_order_relaxed);
    }
    g_color_recorded.store(0, std::memory_order_relaxed);
    g_depth_recorded.store(0, std::memory_order_relaxed);
    g_tsharp_pkt_checked.store(0, std::memory_order_relaxed);
    g_vsharp_pkt_checked.store(0, std::memory_order_relaxed);
    g_tsharp_draw_checked.store(0, std::memory_order_relaxed);
    g_vsharp_draw_checked.store(0, std::memory_order_relaxed);
    g_rt_checked.store(0, std::memory_order_relaxed);
    g_db_checked.store(0, std::memory_order_relaxed);
    g_mismatches.store(0, std::memory_order_relaxed);
    g_logged_mismatches.store(0, std::memory_order_relaxed);
}

} // namespace BbGnmVerify
