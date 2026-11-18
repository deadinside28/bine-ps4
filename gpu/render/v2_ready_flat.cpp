// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_flat.h"

#include <cstring>
#include <memory>

#include "buffers/buffer_cache.h"
#include "gcn/sharps.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/pipeline.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "shader/abi_v2/ready.h"
#include "shim/bbport_toggles.h"

namespace Vulkan::V2Ready {
namespace {
using Shader::AbiV2::ReadyFlatArgs;
using Shader::AbiV2::ReadyFlatBufferSlot;

constexpr u32 RowBytes = sizeof(ReadyFlatArgs);
constexpr u32 RowAlign = 64;
constexpr u32 SlabRows = 128;
constexpr u32 SlabBytes = RowBytes * SlabRows;
constexpr u32 MemoSlots = 128;
static_assert(sizeof(ReadyFlatArgs) == 512);
static_assert((SlabBytes % RowAlign) == 0);

/// A guest range's device address while nothing moved. The key carries every counter the layer
/// bumps when a resolution may change: a promotion/demotion (BufferCache::LayerGeneration), a
/// mirror block made valid or invalid (GpuMemory::ValidVersion), a source added or removed
/// (SourceVersion) and a Ready invalidation (unmap, table drop).
struct MemoEntry {
    u64 va = 0;
    u64 size = 0;
    u64 layer = 0;
    u64 valid = 0;
    u64 source = 0;
    u64 inv = 0;
    u64 bda = 0;
};

/// One thread's bump allocation of rows out of a 64 KiB stream-ring slab. A row is never handed
/// out twice: a draw recorded now may run long after the next one is recorded, so reusing its row
/// would let a later write change what the queued draw reads. The slab is dropped when it is full
/// and the next draw carves a new one; the ring's section holds the old one until the GPU is done
/// with the draws that read it.
struct ThreadState {
    u8* data = nullptr;
    u64 offset = 0;
    u64 base_bda = 0;
    /// The ring lap the slab was carved in and the submission tick of its rows' newest user.
    /// Touch extends the slab's section hold when a later draw of the same slab lands in a
    /// newer tick, so a lap wrap cannot reuse memory a queued draw still reads.
    u64 lap = 0;
    u64 tick = 0;
    u32 rows = 0;
    std::unique_ptr<MemoEntry[]> memo;
};

thread_local std::unique_ptr<ThreadState> thread_state;

u64 MemoKey(VAddr va, u64 size) noexcept {
    return (va * 0x9E3779B97F4A7C15ull) ^ (size * 0xC2B2AE3D27D4EB4Full);
}

struct ResolveKey {
    u64 layer = 0;
    u64 valid = 0;
    u64 source = 0;
    u64 inv = 0;
};

ResolveKey CurrentKey(VideoCore::BufferCache& buffer_cache) noexcept {
    const auto& memory = BbLayer::GpuMemory::Get();
    return ResolveKey{
        .layer = buffer_cache.LayerGeneration(),
        .valid = memory.ValidVersion(),
        .source = memory.SourceVersion(),
        .inv = V2Ready::InvalidationEpoch(),
    };
}

/// The device address of [va, va + size) when one source holds it whole; 0 otherwise.
u64 ResolveBda(VideoCore::BufferCache& buffer_cache, VAddr va, u64 size) noexcept {
    if (va == 0 || size == 0) {
        return 0;
    }
    ThreadState& t = *thread_state;
    if (!t.memo) {
        t.memo = std::make_unique<MemoEntry[]>(MemoSlots);
    }
    const ResolveKey key = CurrentKey(buffer_cache);
    MemoEntry& entry = t.memo[(MemoKey(va, size) >> 57) & (MemoSlots - 1)];
    if (entry.va == va && entry.size == size && entry.layer == key.layer &&
        entry.valid == key.valid && entry.source == key.source && entry.inv == key.inv) {
        BbStats::v2_ready_flat_memo_hits.fetch_add(1u, std::memory_order_relaxed);
        return entry.bda;
    }
    const BbLayer::Resolution resolution = BbLayer::GpuMemory::Get().Resolve(va, size);
    u64 bda = 0;
    if (resolution.kind == BbLayer::Resolution::Kind::Mirror) {
        // Resolve's span points into the layer's mirror map; another thread may merge or drop
        // that mirror before the pointer is read. MirrorAt returns a copy under the layer's lock;
        // a mirror that no longer covers the range leaves the page-table reader (0).
        const auto mirror = BbLayer::GpuMemory::Get().MirrorAt(va);
        if (mirror && va >= mirror->base && va + size <= mirror->base + mirror->size &&
            mirror->device_address != 0) {
            bda = mirror->device_address + (va - mirror->base);
        }
    } else if (resolution.kind == BbLayer::Resolution::Kind::InPlace) {
        // A guest source stays allocated when its owner goes (RemoveGuestSource keeps the record),
        // so its device address is safe to read from the span.
        if (resolution.span.source != nullptr && resolution.span.source->device_address != 0) {
            bda = resolution.span.source->device_address + resolution.span.offset;
        }
    }
    entry = MemoEntry{.va = va, .size = size, .layer = key.layer, .valid = key.valid,
                      .source = key.source, .inv = key.inv, .bda = bda};
    return bda;
}

/// The guest pointer a user-data root pair names, as a 40-bit address (the module's mask).
VAddr RootAddress(std::span<const u32> ud, u32 root) noexcept {
    if (root + 1 >= ud.size()) {
        return 0;
    }
    return (u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
}

void FillRoots(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline, u32 stage,
               std::span<const u32> ud, std::span<u64> out) noexcept {
    const u16 mask = pipeline.ReadyRootMask(stage);
    const auto bytes = pipeline.ReadyRootBytes(stage);
    if (mask == 0 || bytes.empty()) {
        return;
    }
    for (u32 root = 0; root < out.size() && root < bytes.size(); ++root) {
        if ((mask & (1u << root)) == 0 || bytes[root] == 0) {
            continue;
        }
        out[root] = ResolveBda(buffer_cache, RootAddress(ud, root), bytes[root]);
        if (out[root] != 0) {
            BbStats::v2_ready_flat_roots.fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

void FillVSharp(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline, u32 stage,
                std::span<const u32> ud, std::span<ReadyFlatBufferSlot> out) noexcept {
    for (const auto& descriptor : pipeline.V2Descriptors(stage)) {
        if (descriptor.kind != ShaderV2::DescriptorKind::StorageBuffer) {
            continue;
        }
        const u32 slot = descriptor.table_index;
        if (slot >= out.size()) {
            continue;
        }
        std::array<u32, 8> words{};
        if (!V2BindTables::Resolve(descriptor, ud, words)) {
            continue;
        }
        Gcn::Buffer sharp;
        std::memcpy(&sharp, words.data(), sizeof(sharp));
        const u64 size = sharp.GetSize();
        if (size == 0 || size > BbLayer::WholeLimit) {
            continue;
        }
        const u32 resolved_dwords = static_cast<u32>(std::min<u64>(size >> 2, 0xFFFFFFull));
        if (resolved_dwords == 0) {
            continue;
        }
        const u64 bda = ResolveBda(buffer_cache, sharp.base_address & 0xFFFFFFFFFFFFull, size);
        if (bda == 0) {
            continue;
        }
        ReadyFlatBufferSlot& slot_out = out[slot];
        slot_out.bda_lo = u32(bda);
        slot_out.bda_hi = u32(bda >> 32);
        slot_out.d0 = words[0];
        // Low 8 address bits in 0..7; resolved dword count (non-zero = filled) in 8..31.
        slot_out.d1_tag = (words[1] & 0xFFu) | (resolved_dwords << 8);
        BbStats::v2_ready_flat_vsharp.fetch_add(1u, std::memory_order_relaxed);
    }
}

/// A row of this thread's slab, or null when the ring has no room (the draw then keeps the
/// page-table reader). `offset` is the row's byte offset in the stream buffer.
u8* CarveRow(VideoCore::BufferCache& buffer_cache, u64 current_tick, u64& offset) noexcept {
    if (!thread_state) {
        thread_state = std::make_unique<ThreadState>();
    }
    ThreadState& t = *thread_state;
    VideoCore::StreamBuffer& stream = buffer_cache.GetStreamBuffer();
    if (t.data != nullptr && t.rows < SlabRows && t.tick != current_tick) {
        // The rows carved before this tick were committed in an older submission. If the ring
        // wrapped since, the slab may already belong to another allocation and Touch refuses.
        if (!stream.Touch(t.offset, SlabBytes, t.lap, current_tick)) {
            t.data = nullptr;
        } else {
            t.tick = current_tick;
        }
    }
    if (t.data == nullptr || t.rows == SlabRows) {
        // A full ring waits for the GPU here (once per 128 draws); a refused wait would silently
        // turn the flat path off for the rest of the session, so the wait is allowed.
        const auto [data, slab_offset] = stream.Map(SlabBytes, RowAlign, true);
        if (data == nullptr) {
            return nullptr;
        }
        // Commit closes the Map's thread-local range at once; the per-row Flush below publishes
        // the bytes actually written (a no-op on coherent memory).
        stream.Commit();
        t.data = data;
        t.offset = slab_offset;
        t.base_bda = stream.BufferDeviceAddress() + slab_offset;
        t.lap = stream.Lap();
        t.tick = current_tick;
        t.rows = 0;
    }
    const u32 row = t.rows++;
    offset = t.offset + u64(row) * RowBytes;
    return t.data + u64(row) * RowBytes;
}
} // namespace

u64 RecordFlatArgs(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                   std::span<const u32> vs_ud, std::span<const u32> ps_ud, u64 current_tick) {
    if (!FlatRootsUsable()) {
        return 0;
    }
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);
    const bool has_roots = pipeline.ReadyRootMask(vertex) != 0 ||
                           pipeline.ReadyRootMask(fragment) != 0;
    bool has_buffers = false;
    if (!has_roots) {
        for (const u32 stage : {vertex, fragment}) {
            for (const auto& descriptor : pipeline.V2Descriptors(stage)) {
                has_buffers |= descriptor.kind == ShaderV2::DescriptorKind::StorageBuffer;
            }
        }
        if (!has_buffers) {
            BbStats::v2_ready_flat_empty.fetch_add(1u, std::memory_order_relaxed);
            return 0;
        }
    }
    u64 offset = 0;
    u8* row = CarveRow(buffer_cache, current_tick, offset);
    if (row == nullptr) {
        return 0;
    }
    auto* args = reinterpret_cast<ReadyFlatArgs*>(row);
    std::memset(args, 0, sizeof(*args));
    FillRoots(buffer_cache, pipeline, vertex, vs_ud, args->vs_root_bda);
    FillRoots(buffer_cache, pipeline, fragment, ps_ud, args->ps_root_bda);
    FillVSharp(buffer_cache, pipeline, vertex, vs_ud, args->vs_vsharp);
    FillVSharp(buffer_cache, pipeline, fragment, ps_ud, args->ps_vsharp);
    VideoCore::StreamBuffer& stream = buffer_cache.GetStreamBuffer();
    stream.Flush(offset, RowBytes);
    BbStats::v2_ready_flat_rows.fetch_add(1u, std::memory_order_relaxed);
    return stream.BufferDeviceAddress() + offset;
}
} // namespace Vulkan::V2Ready
