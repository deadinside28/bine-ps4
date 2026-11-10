// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_objects.h"

#include "gcn/sharps.h"
#include "gnm_lib/bbport_gnm_census.h"
#include "gnm_lib/bbport_gnm_consts.h"
#include "gnm_lib/bbport_hot_consts.h"
#include "gnm_lib/bbport_gnm_dcb.h"
#include "gnm_lib/bbport_gnm_lib.h"
#include "gnm_lib/bbport_gnm_verify.h"
#include "memory/writer_census.h"
#include "shim/bb_env.h"
#include "shim/bbport_guest_code_hooks.h"

#include <atomic>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace BbGnmObjects {
namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kSlots = 1u << 17;
constexpr u32 kMask = kSlots - 1;
constexpr u32 kMaxProbe = 128;
constexpr u8 kTexture = 1;
constexpr u8 kBuffer = 2;
constexpr u64 kValueMask = 0xffffffffu;

struct Slot {
    Slot() : key(0), value(0) {}
    std::atomic<u64> key;
    std::atomic<u64> value;
};

Slot g_objects[kSlots];
Slot g_data[kSlots];

constexpr u32 kRecentSlots = 1u << 13;
constexpr u32 kRecentMask = kRecentSlots - 1;
constexpr u64 kAddressMask = (u64(1) << 44) - 1;
constexpr u32 kDataInserts = kSlots / 2;
std::atomic<u64> g_recent[kRecentSlots];
std::atomic<u32> g_data_entries{0};

struct Payload {
    u64 data;
    u64 size;
    u32 width;
    u32 height;
    u32 stride;
    u8 levels;
    u8 kind;
};
Payload g_payloads[kSlots]{};
std::atomic<u32> g_payload_next{1};

std::atomic<u64> g_textures;
std::atomic<u64> g_buffers;
std::atomic<u64> g_texture_found;
std::atomic<u64> g_buffer_found;
std::atomic<u64> g_texture_calls;
std::atomic<u64> g_buffer_calls;
std::atomic<u64> g_texture_init_calls;
std::atomic<u64> g_texture_base_calls;
std::atomic<u64> g_texture_mip_calls;
std::atomic<u64> g_texture_resource_calls;
std::atomic<u64> g_texture_learned;
std::atomic<u64> g_buffer_learned;
std::atomic<u64> g_buffer_init_calls;
std::atomic<u64> g_buffer_base_calls;
std::atomic<u64> g_buffer_stride_calls;
std::atomic<u64> g_buffer_vsharp_calls;
std::atomic<u64> g_hook_cycles;
std::atomic<u64> g_data_overflow;
std::atomic<u64> g_payload_overflow;
std::atomic<u64> g_buffer_transient;

u64 Mix(u64 value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    return value ^ (value >> 33);
}

u64 Now() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

constexpr u32 kCycleSample = 64;

bool SampleCycles() {
    static thread_local u32 counter = 0;
    return (counter++ & (kCycleSample - 1)) == 0;
}

void AddCycles(bool sampled, u64 start) {
    if (sampled) {
        g_hook_cycles.fetch_add((Now() - start) * kCycleSample, std::memory_order_relaxed);
    }
}

void PublishRecent(u64 address, u8 kind) {
    if (!address) {
        return;
    }
    g_recent[u32(Mix(address & kAddressMask)) & kRecentMask].store(
        (address & kAddressMask) | (u64(kind) << 56), std::memory_order_relaxed);
}

u32 PayloadFor(u64 key, u8 kind) {
    u32 index = u32(Mix(key)) & kMask;
    for (u32 probe = 0; probe < kMaxProbe; ++probe, index = (index + 1) & kMask) {
        const u64 seen = g_objects[index].key.load(std::memory_order_acquire);
        if (!seen) {
            const u32 payload = g_payload_next.fetch_add(1, std::memory_order_relaxed);
            if (payload >= kSlots) {
                g_payload_overflow.fetch_add(1, std::memory_order_relaxed);
                return 0;
            }
            Payload created{};
            created.kind = kind;
            g_payloads[payload] = created;
            g_objects[index].value.store((u64(payload) + 1) | (u64(kind) << 56),
                                         std::memory_order_relaxed);
            u64 expected = 0;
            if (g_objects[index].key.compare_exchange_strong(expected, key,
                                                             std::memory_order_release,
                                                             std::memory_order_acquire)) {
                return payload;
            }
            return u32((g_objects[index].value.load(std::memory_order_relaxed) & kValueMask) - 1);
        }
        if (seen == key) {
            return u32((g_objects[index].value.load(std::memory_order_relaxed) & kValueMask) - 1);
        }
    }
    return 0;
}

u32 FindPayload(u64 key) {
    u32 index = u32(Mix(key)) & kMask;
    for (u32 probe = 0; probe < kMaxProbe; ++probe, index = (index + 1) & kMask) {
        const u64 seen = g_objects[index].key.load(std::memory_order_acquire);
        if (!seen) {
            return 0;
        }
        if (seen == key) {
            return u32((g_objects[index].value.load(std::memory_order_relaxed) & kValueMask) - 1);
        }
    }
    return 0;
}

void PublishData(u64 address, u32 payload, u8 kind) {
    if (!address) {
        return;
    }
    address &= kAddressMask;
    PublishRecent(address, kind);
    if (kind == kTexture) {
        const Payload& created = g_payloads[payload];
        const u32 levels = created.levels ? created.levels : 1u;
        BbGnmCensus::NoteTextureObject(address, 0, created.width, created.height, levels);
        BbMem::WriterCensus::NoteObject(address, 0);
    }
    if (g_data_entries.load(std::memory_order_relaxed) >= kDataInserts) {
        return;
    }
    const u64 value = (u64(payload) + 1) | (u64(kind) << 56);
    u32 index = u32(Mix(address)) & kMask;
    for (u32 probe = 0; probe < kMaxProbe; ++probe, index = (index + 1) & kMask) {
        const u64 seen = g_data[index].key.load(std::memory_order_acquire);
        if (!seen) {
            g_data[index].value.store(value, std::memory_order_relaxed);
            u64 expected = 0;
            if (g_data[index].key.compare_exchange_strong(expected, address,
                                                          std::memory_order_release,
                                                          std::memory_order_acquire)) {
                g_data_entries.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (expected != address) {
                continue;
            }
            return;
        }
        if (seen == address) {
            g_data[index].value.store(value, std::memory_order_relaxed);
            return;
        }
    }
    g_data_overflow.fetch_add(1, std::memory_order_relaxed);
}

bool FindData(u64 address, u8& kind) {
    address &= kAddressMask;
    const u64 recent = g_recent[u32(Mix(address)) & kRecentMask].load(std::memory_order_relaxed);
    if ((recent & kAddressMask) == address) {
        kind = u8(recent >> 56);
        return true;
    }
    u32 index = u32(Mix(address)) & kMask;
    for (u32 probe = 0; probe < kMaxProbe; ++probe, index = (index + 1) & kMask) {
        const u64 seen = g_data[index].key.load(std::memory_order_acquire);
        if (!seen) {
            return false;
        }
        if (seen == address) {
            kind = u8(g_data[index].value.load(std::memory_order_relaxed) >> 56);
            return true;
        }
    }
    return false;
}

u64 TextureAddress(u64 low) {
    return u64(u32(low)) << 8;
}

void ObserveTextureInitCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                            [[maybe_unused]] u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    if (const u32 payload = PayloadFor(rdi, kTexture)) {
        g_payloads[payload] = {0, 0, u32(rsi), u32(rdx), 0, 0x80u, kTexture};
    }
    g_texture_calls.fetch_add(1, std::memory_order_relaxed);
    g_texture_init_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

void ObserveTextureSetBaseCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                               [[maybe_unused]] u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    if (const u32 payload = PayloadFor(rdi, kTexture)) {
        const u64 address = TextureAddress(rsi);
        if ((g_payloads[payload].levels & 0x80u) != 0) {
            g_payloads[payload].levels &= 0x7fu;
        } else if (rdi) {
            Gcn::Image img{};
            std::memcpy(&img, reinterpret_cast<const void*>(rdi), sizeof(img));
            if (img.Valid() && img.data_format != 0) {
                g_payloads[payload].width = u32(img.width) + 1;
                g_payloads[payload].height = u32(img.height) + 1;
            }
        }
        g_payloads[payload].data = address;
        PublishData(address, payload, kTexture);
        BbGnmVerify::RecordTextureShape(address, g_payloads[payload].width,
                                        g_payloads[payload].height);
    }
    g_texture_calls.fetch_add(1, std::memory_order_relaxed);
    g_texture_base_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

// Texture::setMipLevels (0x1088510): rdi = Texture*, esi = base_level, edx = last_level.
void ObserveTextureSetMipLevelsCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                                    [[maybe_unused]] u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    if (const u32 payload = BbGnmLib::FastHooks() ? FindPayload(rdi) : PayloadFor(rdi, kTexture)) {
        g_payloads[payload].levels =
            u8((g_payloads[payload].levels & 0x80u) | ((u32(rdx) & 0xfu) + 1u));
    }
    g_texture_calls.fetch_add(1, std::memory_order_relaxed);
    g_texture_mip_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

// Texture::initFromRenderTarget at 0x1088d90 (SDK 2.00): rsi is const Gnm::RenderTarget*, whose
// dword 0 is base_address_256b (32-bit, shifted << 8) and +0x18 holds u16 width, u16 height.
void ObserveTextureFromResourceCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                                    [[maybe_unused]] u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const u32 payload = PayloadFor(rdi, kTexture);
    if (payload && rsi) {
        u32 base_256b = 0;
        u32 extent = 0;
        std::memcpy(&base_256b, reinterpret_cast<const void*>(rsi), sizeof(base_256b));
        std::memcpy(&extent, reinterpret_cast<const void*>(rsi + 0x18), sizeof(extent));
        const u64 address = u64(base_256b) << 8;
        const u32 width = extent & 0xffffu;
        const u32 height = extent >> 16;
        g_payloads[payload].data = address;
        g_payloads[payload].size = 0;
        g_payloads[payload].width = width;
        g_payloads[payload].height = height;
        PublishData(address, payload, kTexture);
        BbGnmVerify::RecordTextureShape(address, width, height);
    }
    g_texture_calls.fetch_add(1, std::memory_order_relaxed);
    g_texture_resource_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

void ObserveBufferInitCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                           [[maybe_unused]] u64 rdx) {
    const u64 address = rsi & kAddressMask;
    if (!Enabled()) {
        BbHotConsts::NoteEngineConstant(address, u32(rdx));
        if (BbGnmConsts::SliceTracking()) {
            BbGnmConsts::NoteSlice(address, u32(rdx), BbGnmConsts::Origin::BufferInitConst);
        }
        return;
    }
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const u32 aligned_size = (u32(rdx) + 15u) & ~15u;
    if (BbGnmLib::FastHooks()) {
        PublishRecent(address, kBuffer);
        BbGnmCensus::NoteBufferObject(address, u32(rdx));
        BbMem::WriterCensus::NoteObject(address, rdx);
        g_buffer_transient.fetch_add(1, std::memory_order_relaxed);
    } else if (const u32 payload = PayloadFor(rdi, kBuffer)) {
        g_payloads[payload].data = address;
        g_payloads[payload].size = u32(rdx);
        g_payloads[payload].width = 0;
        g_payloads[payload].height = 0;
        PublishRecent(address, kBuffer);
        BbGnmCensus::NoteBufferObject(address, u32(rdx));
        BbMem::WriterCensus::NoteObject(address, rdx);
    }
    BbGnmVerify::RecordConstantBuffer(address, aligned_size);
    // The engine's constant ring passes through here every draw: the census' class 3, and the
    // only place a lap (the address back at the ring's start) can be seen before the draw.
    BbHotConsts::NoteEngineConstant(address, u32(rdx));
    if (BbGnmConsts::SliceTracking()) {
        BbGnmConsts::NoteSlice(address, u32(rdx), BbGnmConsts::Origin::BufferInitConst);
    }
    g_buffer_calls.fetch_add(1, std::memory_order_relaxed);
    g_buffer_init_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

void ObserveBufferSetBaseCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                              [[maybe_unused]] u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const u64 address = rsi & kAddressMask;
    if (BbGnmLib::FastHooks()) {
        const u32 payload = FindPayload(rdi);
        u64 size = 0;
        if (payload) {
            g_payloads[payload].data = address;
            size = g_payloads[payload].size;
        }
        PublishRecent(address, kBuffer);
        BbGnmCensus::NoteBufferObject(address, size);
        BbMem::WriterCensus::NoteObject(address, size);
    } else if (const u32 payload = PayloadFor(rdi, kBuffer)) {
        g_payloads[payload].data = address;
        PublishRecent(address, kBuffer);
        BbGnmCensus::NoteBufferObject(address, g_payloads[payload].size);
        BbMem::WriterCensus::NoteObject(address, g_payloads[payload].size);
    }
    BbGnmVerify::InvalidateConstantBuffer(address);
    // The size comes from the object registry (the full-hook path); a fast hook that never made
    // an entry leaves it to dcb.setVsharpInUserData, which carries the exact bound size.
    if (const u32 payload = BbGnmLib::FastHooks() ? FindPayload(rdi) : PayloadFor(rdi, kBuffer)) {
        if (BbGnmConsts::SliceTracking()) {
            BbGnmConsts::NoteSlice(address, u32(g_payloads[payload].size),
                                   BbGnmConsts::Origin::BufferSetBase);
        }
    }
    g_buffer_calls.fetch_add(1, std::memory_order_relaxed);
    g_buffer_base_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

void ObserveBufferSetStrideCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                                [[maybe_unused]] u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const u32 payload = BbGnmLib::FastHooks() ? FindPayload(rdi) : PayloadFor(rdi, kBuffer);
    if (payload) {
        g_payloads[payload].stride = u32(rsi);
    }
    g_buffer_calls.fetch_add(1, std::memory_order_relaxed);
    g_buffer_stride_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

void ObserveBufferInitVsharpCore([[maybe_unused]] u64 rdi, [[maybe_unused]] u64 rsi,
                                 [[maybe_unused]] u64 rdx) {
    const bool sampled = SampleCycles();
    const u64 start = sampled ? Now() : 0;
    const u64 address = rsi & kAddressMask;
    const u32 payload = PayloadFor(rdi, kBuffer);
    if (payload) {
        g_payloads[payload].data = address;
        PublishRecent(address, kBuffer);
        BbGnmCensus::NoteBufferObject(address, 0);
    }
    BbGnmVerify::InvalidateConstantBuffer(address);
    g_buffer_calls.fetch_add(1, std::memory_order_relaxed);
    g_buffer_vsharp_calls.fetch_add(1, std::memory_order_relaxed);
    AddCycles(sampled, start);
}

#define BB_GNM_OBSERVER(Name)                                                                      \
    void Observe##Name(u32, const Core::GuestRegisterSnapshot& registers) {                        \
        Observe##Name##Core(registers.rdi, registers.rsi, registers.rdx);                          \
    }                                                                                              \
    void __attribute__((sysv_abi)) Observe##Name##Fast(u64, const Core::FastEntryArgs* args) {     \
        Observe##Name##Core(args->rdi, args->rsi, args->rdx);                                      \
    }
BB_GNM_OBSERVER(TextureInit)
BB_GNM_OBSERVER(TextureSetBase)
BB_GNM_OBSERVER(TextureSetMipLevels)
BB_GNM_OBSERVER(TextureFromResource)
BB_GNM_OBSERVER(BufferInit)
BB_GNM_OBSERVER(BufferSetBase)
BB_GNM_OBSERVER(BufferSetStride)
BB_GNM_OBSERVER(BufferInitVsharp)
#undef BB_GNM_OBSERVER

void LearnTexture(u64 address, u32 width, u32 height) {
    const u32 payload = PayloadFor(address, kTexture);
    if (!payload || g_payloads[payload].kind != kTexture) {
        return;
    }
    const bool fresh = g_payloads[payload].data == 0;
    g_payloads[payload].data = address;
    g_payloads[payload].size = 0;
    g_payloads[payload].width = width;
    g_payloads[payload].height = height;
    PublishData(address, payload, kTexture);
    if (fresh) {
        g_texture_learned.fetch_add(1, std::memory_order_relaxed);
    }
}

void LearnBuffer(u64 address, u64 size) {
    PublishRecent(address, kBuffer);
    BbGnmCensus::NoteBufferObject(address, size);
    BbMem::WriterCensus::NoteObject(address, size);
    g_buffer_learned.fetch_add(1, std::memory_order_relaxed);
}

void NoteTextureAtBind(u64 address, u32 width, u32 height) {
    if (!address) return;
    g_textures.fetch_add(1, std::memory_order_relaxed);
    u8 kind = 0;
    if (FindData(address, kind) && kind == kTexture) {
        g_texture_found.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    LearnTexture(address, width, height);
}

void NoteBufferAtBind(u64 address, u64 size) {
    if (!address) return;
    g_buffers.fetch_add(1, std::memory_order_relaxed);
    u8 kind = 0;
    if (FindData(address, kind) && kind == kBuffer) {
        g_buffer_found.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    LearnBuffer(address, size);
}

void Percent(u64 found, u64 total, char* out, std::size_t size) {
    if (total) {
        std::snprintf(out, size, "%.1f%%", 100.0 * double(found) / total);
    } else {
        std::snprintf(out, size, "n/a");
    }
}

} // namespace

void RegisterImplementations() {
    BbGnmLib::RegisterImplementation(
        {"Texture.initAs2d", ObserveTextureInit, nullptr, 0, ObserveTextureInitFast});
    BbGnmLib::RegisterImplementation({"Texture.setBaseAddress?", ObserveTextureSetBase, nullptr, 0,
                                      ObserveTextureSetBaseFast});
    BbGnmLib::RegisterImplementation({"Texture.setMipLevels?", ObserveTextureSetMipLevels, nullptr,
                                      0, ObserveTextureSetMipLevelsFast});
    BbGnmLib::RegisterImplementation({"Texture.init(resource)?", ObserveTextureFromResource,
                                      nullptr, 0x1088d90, ObserveTextureFromResourceFast});
    BbGnmLib::RegisterImplementation(
        {"Buffer.initAsConstantBuffer", ObserveBufferInit, nullptr, 0, ObserveBufferInitFast});
    BbGnmLib::RegisterImplementation(
        {"Buffer.setBaseAddress", ObserveBufferSetBase, nullptr, 0, ObserveBufferSetBaseFast});
    BbGnmLib::RegisterImplementation(
        {"Buffer.setStride", ObserveBufferSetStride, nullptr, 0, ObserveBufferSetStrideFast});
    BbGnmLib::RegisterImplementation(
        {"Buffer.init?", ObserveBufferInitVsharp, nullptr, 0, ObserveBufferInitVsharpFast});
}

bool Enabled() {
    static const bool env_on =
        BbGnmLib::Enabled() && (BbGnmLib::VerifyEnabled() || BbGnmCensus::Enabled() ||
                                bb_env_int("BB_GNM_LIB_REPORT", 0) > 0);
    return env_on || BbGnmVerify::Enabled();
}

void PublishTransientBuffer(u64 address, u64 size) {
    if ((address &= kAddressMask) == 0) return;
    PublishRecent(address, kBuffer);
    BbGnmCensus::NoteBufferObject(address, size);
    BbMem::WriterCensus::NoteObject(address, size);
    g_buffer_transient.fetch_add(1, std::memory_order_relaxed);
}

void PublishBoundTexture(u64 address, u32 width, u32 height) {
    if ((address &= kAddressMask) == 0) return;
    PublishRecent(address, kTexture);
    BbGnmCensus::NoteTextureObject(address, 0, width, height, 1);
}

void PublishTargetTexture(u64 address, u32 width, u32 height) {
    if ((address &= kAddressMask) == 0) return;
    PublishRecent(address, kTexture);
    BbGnmCensus::NoteGpuTarget(address, 0);
    BbGnmVerify::RecordColorTarget(address, width, height);
}

void PublishDepthTarget(u64 address, bool verify_depth) {
    if ((address &= kAddressMask) == 0) return;
    PublishRecent(address, kTexture);
    BbGnmCensus::NoteGpuTarget(address, 0);
    if (verify_depth) BbGnmVerify::RecordDepthTarget(address);
}

void NoteTexture(u64 address) { NoteTextureAtBind(address, 0, 0); }
void NoteBuffer(u64 address, u64 size) { NoteBufferAtBind(address, size); }
void NoteColorTarget(u64 address) { BbGnmVerify::VerifyColorTargetBind(address); }
void NoteDepthTarget(u64 address) { BbGnmVerify::VerifyDepthTargetBind(address); }

void CountTsharp(u64 address, u32 format, u32 width, u32 height, u32 levels) {
    const u32 pixel_w = width + 1;
    const u32 pixel_h = height + 1;
    BbGnmCensus::NoteTextureBinding(address, format, pixel_w, pixel_h, levels);
    NoteTextureAtBind(address, pixel_w, pixel_h);
    if (address) {
        BbGnmVerify::VerifyTsharpBind(address, pixel_w, pixel_h);
    }
}

void CountVsharp(u64 address, u32 format, u32 stride, u32 num_records) {
    const u64 size = stride == 0 ? u64(num_records) : u64(stride) * u64(num_records);
    BbGnmCensus::NoteBufferBinding(address, size);
    NoteBufferAtBind(address, size);
    if (address) {
        BbGnmVerify::VerifyVsharpBind(address, format, stride, size);
    }
}

bool IsKnownAddressForTest(u64 address) {
    u8 kind = 0;
    return address != 0 && FindData(address, kind);
}

void Report() {
    const auto ull = [](const std::atomic<u64>& a) {
        return static_cast<unsigned long long>(a.load(std::memory_order_relaxed));
    };
    const u32 payload_count = g_payload_next.load(std::memory_order_relaxed);
    u32 objects = 0, with_data = 0, textures = 0, buffers = 0;
    for (u32 i = 1; i < payload_count && i < kSlots; ++i) {
        const Payload& p = g_payloads[i];
        ++objects;
        textures += (p.kind == kTexture);
        buffers += (p.kind == kBuffer);
        with_data += (p.data != 0);
    }
    char tex[16], buf[16];
    const u64 texture_total = g_textures.load(std::memory_order_relaxed);
    const u64 texture_found = g_texture_found.load(std::memory_order_relaxed);
    const u64 buffer_total = g_buffers.load(std::memory_order_relaxed);
    const u64 buffer_found = g_buffer_found.load(std::memory_order_relaxed);
    const u64 calls = g_texture_calls.load(std::memory_order_relaxed) +
                      g_buffer_calls.load(std::memory_order_relaxed);
    const u64 cycles = g_hook_cycles.load(std::memory_order_relaxed);
    Percent(texture_found, texture_total, tex, sizeof(tex));
    Percent(buffer_found, buffer_total, buf, sizeof(buf));
    std::printf("gnm objects: %u created (%u textures, %u buffers, %u with a data address), "
                "%u data entries (insert cap %u, table %u slots), %llu overflow; "
                "T# %llu/%llu in registry (%s, %llu learned at bind), "
                "V# %llu/%llu (%s, %llu misses learned); "
                "%llu creation hooks, %llu tsc sampled x%u (%.1f cycles/call); "
                "payload overflow %llu, transient slices %llu, fast hooks %d\n",
                objects, textures, buffers, with_data,
                g_data_entries.load(std::memory_order_relaxed), kDataInserts, kSlots,
                ull(g_data_overflow), static_cast<unsigned long long>(texture_found),
                static_cast<unsigned long long>(texture_total), tex, ull(g_texture_learned),
                static_cast<unsigned long long>(buffer_found),
                static_cast<unsigned long long>(buffer_total), buf, ull(g_buffer_learned),
                static_cast<unsigned long long>(calls), static_cast<unsigned long long>(cycles),
                kCycleSample, calls ? double(cycles) / double(calls) : 0.0,
                ull(g_payload_overflow), ull(g_buffer_transient), BbGnmLib::FastHooks() ? 1 : 0);
    std::printf("gnm hooks: texture init %llu, setBaseAddress %llu, setMipLevels %llu, "
                "init(resource) %llu; buffer init %llu, setBaseAddress %llu, setStride %llu, "
                "init? %llu\n",
                ull(g_texture_init_calls), ull(g_texture_base_calls), ull(g_texture_mip_calls),
                ull(g_texture_resource_calls), ull(g_buffer_init_calls), ull(g_buffer_base_calls),
                ull(g_buffer_stride_calls), ull(g_buffer_vsharp_calls));
    BbGnmDcb::Report();
    BbGnmConsts::Report();
    BbHotConsts::Report();
    BbGnmVerify::Report();
    BbGnmCensus::Report();
    BbMem::WriterCensus::Report();
}

} // namespace BbGnmObjects
