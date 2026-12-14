// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_ready_flat.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <utility>

#include "buffers/buffer_cache.h"
#include "gcn/sharps.h"
#include "layer/bblayer_gpu_memory.h"
#include "render/pipeline.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_ready.h"
#include "render/v2_ready_ce_ring.h"
#include "render/v2_ready_reads.h"
#include "render/worker_command_stream.h"
#include "shader/abi_v2/ready.h"
#include "shader/abi_v2/ready_gpu_prep.h"
#include "shader/frontend/fetch_shader.h"
#include "shim/bbport_toggles.h"

namespace Vulkan::V2Ready {
namespace {
using Shader::AbiV2::ReadyFlatArgs;
using Shader::AbiV2::ReadyFlatBufferSlot;

constexpr u32 RowBytesPlain = sizeof(ReadyFlatArgs);
/// BB_V2_READY_TYPED_HW: the row carries the pulled-attribute array at
/// ReadyFlatPullAttrRowOffset; the bytes between the flat block and the array stay zero.
constexpr u32 RowBytesTypedHw =
    Shader::AbiV2::ReadyFlatPullAttrRowOffsetSingle +
    Shader::AbiV2::ReadyFlatPullAttrCount * u32(sizeof(Shader::AbiV2::ReadyFlatPullAttr));
constexpr u32 RowBytesNestedSrt = RowBytesTypedHw + u32(sizeof(Shader::AbiV2::ReadyFlatExtArgs));
constexpr u32 RowAlign = 64;
constexpr u32 SlabRows = 128;
static_assert(RowBytesPlain == 512);
static_assert(RowBytesTypedHw == 960);
static_assert(RowBytesNestedSrt == 1344);
static_assert(((RowBytesPlain * SlabRows) % RowAlign) == 0);
static_assert(((RowBytesTypedHw * SlabRows) % RowAlign) == 0);
static_assert(((RowBytesNestedSrt * SlabRows) % RowAlign) == 0);
/// The window a small range is resolved in. Root SRTs and constant buffers are bump allocations
/// of a few dozen bytes in one large source; resolving their whole 1 MiB window once turns
/// thousands of per-allocation resolutions into one per window.
constexpr u64 WindowBytes = u64{1} << 20;
constexpr u32 WindowSets = 256; ///< two-way: 512 windows
constexpr u32 LargeSets = 128;  ///< two-way: 256 exact ranges for V# buffers above a window

/// The row stride this process allocates: the typed-hw row only when the switch is on, so the
/// default layout and stream-ring use stay byte for byte what they were.
u32 RowBytes() noexcept {
    static const u32 bytes = ShaderV2::ReadyNestedSrtWanted()
                                 ? RowBytesNestedSrt
                                 : (ShaderV2::ReadyTypedHwWanted() ? RowBytesTypedHw
                                                                   : RowBytesPlain);
    return bytes;
}
u32 SlabBytes() noexcept { return RowBytes() * SlabRows; }

/// The layer counters that change what a resolution answers: a promotion/demotion
/// (BufferCache::LayerGeneration), a mirror block made valid or invalid
/// (GpuMemory::ValidVersion), a source added or removed (SourceVersion) and a Ready invalidation
/// (unmap, table drop).
struct ResolveKey {
    u64 layer = 0;
    u64 valid = 0;
    u64 source = 0;
    u64 inv = 0;
};

/// One cached answer for a guest range while nothing moved. A non-zero `bda` covers
/// [base, end) contiguously, so a request inside it is `bda + (va - base)`; a zero `bda` is an
/// exact range the layer could not resolve whole (any request inside it stays on the page-table
/// reader, which is always correct).
struct RangeEntry {
    u64 base = 0; ///< 0: empty (a resolved guest range never starts at 0)
    u64 end = 0;
    u64 bda = 0;
    u64 layer = 0;
    u64 valid = 0;
    u64 source = 0;
    u64 inv = 0;

    [[nodiscard]] bool Live(const ResolveKey& key) const noexcept {
        return base != 0 && layer == key.layer && valid == key.valid &&
               source == key.source && inv == key.inv;
    }
    [[nodiscard]] bool Holds(u64 va, u64 size, const ResolveKey& key) const noexcept {
        return Live(key) && va >= base && va <= end && size <= end - va;
    }
};

/// One 2-way cache. Windows and exact large ranges have their own instance so the bump
/// allocations of a frame cannot evict the static V# buffers (and the other way around).
struct RangeSet {
    std::array<RangeEntry, 2 * WindowSets> entries;
    std::array<RangeEntry*, 2> mru{};
};

void Promote(RangeSet& set, RangeEntry* entry) noexcept {
    if (set.mru[0] == entry) {
        return;
    }
    if (set.mru[1] == entry) {
        std::swap(set.mru[0], set.mru[1]);
        return;
    }
    set.mru[1] = set.mru[0];
    set.mru[0] = entry;
}

RangeSet& CacheOf(std::unique_ptr<RangeSet>& cache) {
    if (!cache) {
        cache = std::make_unique<RangeSet>();
    }
    return *cache;
}

bool CacheLookup(RangeSet& set, u32 index, u64 va, u64 size, const ResolveKey& key,
                 u64& bda) noexcept {
    for (RangeEntry* entry : set.mru) {
        if (entry != nullptr && entry->Holds(va, size, key)) {
            bda = entry->bda != 0 ? entry->bda + (va - entry->base) : 0;
            Promote(set, entry);
            return true;
        }
    }
    RangeEntry* ways = &set.entries[2 * index];
    for (u32 way = 0; way < 2; ++way) {
        if (ways[way].Holds(va, size, key)) {
            bda = ways[way].bda != 0 ? ways[way].bda + (va - ways[way].base) : 0;
            Promote(set, &ways[way]);
            return true;
        }
    }
    return false;
}

void CacheStore(RangeSet& set, u32 index, const ResolveKey& key, u64 base, u64 end,
                u64 bda) noexcept {
    RangeEntry* ways = &set.entries[2 * index];
    RangeEntry* victim = &ways[0];
    if (!ways[0].Live(key)) {
        victim = &ways[0];
    } else if (!ways[1].Live(key)) {
        victim = &ways[1];
    } else if (set.mru[0] == &ways[0]) {
        victim = &ways[1];
    }
    *victim = RangeEntry{.base = base,
                         .end = end,
                         .bda = bda,
                         .layer = key.layer,
                         .valid = key.valid,
                         .source = key.source,
                         .inv = key.inv};
    Promote(set, victim);
}

/// One thread's bump allocation of rows out of a 64 KiB stream-ring slab. A row is never handed
/// out twice: a draw recorded now may run long after the next one is recorded, so reusing its row
/// would let a later write change what the queued draw reads. The slab is dropped when it is full
/// and the next draw carves a new one; the ring's section holds the old one until the GPU is done
/// with the draws that read it.
[[nodiscard]] inline bool FlatVsharpFastEnabled() noexcept {
    static const bool on = !bb_env_off("BB_V2_READY_FLAT_VSHARP_FAST");
    return on;
}

std::atomic<int> g_vsharp_plan_override{-1};

[[nodiscard]] inline bool VSharpPlanEnabled() noexcept {
    const int ov = g_vsharp_plan_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    return BB_ENV_CACHED_BOOL("BB_V2_READY_VSHARP_PLAN", true);
}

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
    u32 stat_batches = 0;
    u64 pending_hits = 0;
    u64 pending_roots = 0;
    u64 pending_vsharp = 0;
    std::unique_ptr<RangeSet> windows;
    std::unique_ptr<RangeSet> large;

    void FlushStats() noexcept {
        if (pending_hits != 0) {
            BbStats::v2_ready_flat_memo_hits.fetch_add(pending_hits, std::memory_order_relaxed);
            pending_hits = 0;
        }
        if (pending_roots != 0) {
            BbStats::v2_ready_flat_roots.fetch_add(pending_roots, std::memory_order_relaxed);
            pending_roots = 0;
        }
        if (pending_vsharp != 0) {
            BbStats::v2_ready_flat_vsharp.fetch_add(pending_vsharp, std::memory_order_relaxed);
            pending_vsharp = 0;
        }
        stat_batches = 0;
    }

    ~ThreadState() {
        FlushStats();
    }
};

thread_local std::unique_ptr<ThreadState> thread_state;

u64 RangeKey(VAddr va, u64 size) noexcept {
    return (va * 0x9E3779B97F4A7C15ull) ^ (size * 0xC2B2AE3D27D4EB4Full);
}

ResolveKey CurrentKeyPtr(const VideoCore::BufferCache* buffer_cache) noexcept {
    const auto& memory = BbLayer::GpuMemory::Get();
    return ResolveKey{
        .layer = buffer_cache != nullptr ? buffer_cache->LayerGeneration() : 0ull,
        .valid = memory.ValidVersion(),
        .source = memory.SourceVersion(),
        .inv = V2Ready::InvalidationEpoch(),
    };
}

ResolveKey CurrentKey(VideoCore::BufferCache& buffer_cache) noexcept {
    return CurrentKeyPtr(&buffer_cache);
}

/// The device address of [va, va + size) when one source holds it whole; 0 otherwise.
u64 ResolveExact(VAddr va, u64 size, bool is_exact_request = false) noexcept {
    const BbLayer::Resolution resolution = BbLayer::GpuMemory::Get().Resolve(va, size);
    if (resolution.kind == BbLayer::Resolution::Kind::Mirror) {
        // Resolve's span points into the layer's mirror map; another thread may merge or drop
        // that mirror before the pointer is read. MirrorAt returns a copy under the layer's lock;
        // a mirror that no longer covers the range leaves the page-table reader (0).
        const auto mirror = BbLayer::GpuMemory::Get().MirrorAt(va);
        if (mirror && va >= mirror->base && va + size <= mirror->base + mirror->size &&
            mirror->device_address != 0) {
            static const bool safe_promote = !bb_env_off("BB_DGPU_SAFE_PROMOTE");
            if (safe_promote && mirror->ready_tick != 0 &&
                !V2Ready::IsMirrorSettledOrGpuModified(va, size, mirror->ready_tick)) {
                BbLayer::InPlaceBinding in_place{};
                if (BbLayer::GpuMemory::Get().ResolveInPlaceNoPopulate(va, size, in_place)) {
                    const auto span = BbLayer::GpuMemory::Get().ResolveInPlace(va, size);
                    if (span && span->source != nullptr && span->source->device_address != 0) {
                        return span->source->device_address + span->offset;
                    }
                }
            }
            return mirror->device_address + (va - mirror->base);
        }
        if (is_exact_request && !V2Ready::DefaultFlatOnlyAllowed()) {
            V2Ready::NoteDgpuSplitFlat();
        }
        return 0;
    }
    if (resolution.kind == BbLayer::Resolution::Kind::InPlace &&
        resolution.span.source != nullptr && resolution.span.source->device_address != 0) {
        // A guest source stays allocated when its owner goes (RemoveGuestSource keeps the record),
        // so its device address is safe to read from the span.
        return resolution.span.source->device_address + resolution.span.offset;
    }
    if (is_exact_request && resolution.kind == BbLayer::Resolution::Kind::Mixed &&
        !V2Ready::DefaultFlatOnlyAllowed()) {
        V2Ready::NoteDgpuSplitFlat();
    }
    return 0;
}

/// This draw's resolution state: the layer version read once, and the counters bumped once at
/// the end (the recording thread is hot; a per-rich-resolution atomic would cost more than the
/// lookup).
struct RowContext {
    ResolveKey key;
    VideoCore::BufferCache* buffer_cache = nullptr;
    V2ReadyReads::FlatChunkSink* chunk_sink = nullptr;
    u32 roots = 0;
    u32 vsharp = 0;
    u32 hits = 0;
};

[[nodiscard]] inline bool PromoteFlatReadsEnabled() noexcept {
    static const bool on = bb_env_on("BB_DGPU_PROMOTE_V2_FLAT_READS") != 0;
    return on;
}

inline void MaybePromoteFlatRead(const RowContext& ctx, VAddr va, u64 size) noexcept {
    if (ctx.buffer_cache != nullptr && size >= 64u && PromoteFlatReadsEnabled()) {
        ctx.buffer_cache->QueueD1ReadPromotion(va, size);
    }
}

/// The device address of [va, va + size): a window one source holds whole (any request inside it
/// is the window's BDA plus the offset), an exact answer for a larger V#, or 0 when nothing holds
/// it whole (the read keeps the page-table reader).
u64 ResolveBda(RowContext& ctx, VAddr va, u64 size) noexcept {
    if (va == 0 || size == 0) {
        return 0;
    }
    ThreadState& t = *thread_state;
    const bool large = size > WindowBytes;
    RangeSet& cache = CacheOf(large ? t.large : t.windows);
    const u32 index = large ? u32((RangeKey(va, size) >> 57) & (LargeSets - 1))
                            : u32((va >> 20) & (WindowSets - 1));
    u64 bda = 0;
    if (CacheLookup(cache, index, va, size, ctx.key, bda)) {
        ++ctx.hits;
        return bda;
    }
    if (!large) {
        const u64 window = va & ~(WindowBytes - 1);
        // A request that crosses the window edge is rare (an allocation on a 1 MiB boundary);
        // resolve it exactly instead of splitting it.
        if (va + size <= window + WindowBytes) {
            const u64 window_bda = ResolveExact(window, WindowBytes);
            if (window_bda != 0) {
                CacheStore(cache, index, ctx.key, window, window + WindowBytes, window_bda);
                return window_bda + (va - window);
            }
            // A 1 MiB window that straddles a partial mirror or chunk still holds whole 64 KiB
            // blocks: caching the block covers the bump allocations inside it without re-probing
            // the 1 MiB window on every draw.
            constexpr u64 BlockBytes = u64{64} << 10;
            const u64 block = va & ~(BlockBytes - 1);
            if (va + size <= block + BlockBytes) {
                const u64 block_bda = ResolveExact(block, BlockBytes);
                if (block_bda != 0) {
                    CacheStore(cache, index, ctx.key, block, block + BlockBytes, block_bda);
                    return block_bda + (va - block);
                }
            }
        }
    }
    bda = ResolveExact(va, size, /*is_exact_request=*/true);
    CacheStore(cache, index, ctx.key, va, va + size, bda);
    return bda;
}

/// The guest pointer a user-data root pair names, as a 40-bit address (the module's mask).
VAddr RootAddress(std::span<const u32> ud, u32 root) noexcept {
    if (root + 1 >= ud.size()) {
        return 0;
    }
    return (u64(ud[root]) | (u64(ud[root + 1] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
}

inline void RecordRowStats(const RowContext& ctx) noexcept {
    if (FlatVsharpFastEnabled() && thread_state) {
        ThreadState& t = *thread_state;
        t.pending_hits += ctx.hits;
        t.pending_roots += ctx.roots;
        t.pending_vsharp += ctx.vsharp;
        if (++t.stat_batches >= 256u) {
            t.FlushStats();
        }
        return;
    }
    if (ctx.hits != 0) {
        BbStats::v2_ready_flat_memo_hits.fetch_add(ctx.hits, std::memory_order_relaxed);
    }
    if (ctx.roots != 0) {
        BbStats::v2_ready_flat_roots.fetch_add(ctx.roots, std::memory_order_relaxed);
    }
    if (ctx.vsharp != 0) {
        BbStats::v2_ready_flat_vsharp.fetch_add(ctx.vsharp, std::memory_order_relaxed);
    }
}

void FillRoots(RowContext& ctx, const Pipeline& pipeline, u32 stage, std::span<const u32> ud,
               std::span<u64> out, u32& ce_redirects, bool allow_ce_ring = true) noexcept {
    const u16 mask = pipeline.ReadyRootMask(stage);
    const u16 ce_const_mask = pipeline.ReadyConstOnlyRootMask(stage);
    const auto bytes = pipeline.ReadyRootBytes(stage);
    if (mask == 0 || bytes.empty()) {
        return;
    }
    const bool ce_enabled = allow_ce_ring && V2ReadyCeRing::Enabled();
    if (FlatVsharpFastEnabled()) {
        const u32 limit = static_cast<u32>(std::min(out.size(), bytes.size()));
        u32 bits = mask;
        if (limit < 16u) {
            bits &= (1u << limit) - 1u;
        }
        while (bits != 0u) {
            const u32 root = static_cast<u32>(std::countr_zero(bits));
            bits &= bits - 1u;
            if (bytes[root] == 0) {
                continue;
            }
            const VAddr addr = RootAddress(ud, root);
            if (ctx.chunk_sink != nullptr && addr != 0) {
                ctx.chunk_sink->Record(addr, bytes[root], false);
            }
            u64 bda = 0;
            if (ce_enabled && ce_redirects < 6 && (ce_const_mask & (1u << root)) != 0) {
                bda = V2ReadyCeRing::Lookup(addr, bytes[root], 0);
                if (bda != 0) {
                    ++ce_redirects;
                }
            }
            if (bda == 0) {
                bda = ResolveBda(ctx, addr, bytes[root]);
            }
            out[root] = bda;
            if (bda != 0) {
                ++ctx.roots;
            }
        }
        return;
    }
    for (u32 root = 0; root < out.size() && root < bytes.size(); ++root) {
        if ((mask & (1u << root)) == 0 || bytes[root] == 0) {
            continue;
        }
        const VAddr addr = RootAddress(ud, root);
        if (ctx.chunk_sink != nullptr && addr != 0) {
            ctx.chunk_sink->Record(addr, bytes[root], false);
        }
        u64 bda = 0;
        if (ce_enabled && ce_redirects < 6 && (ce_const_mask & (1u << root)) != 0) {
            bda = V2ReadyCeRing::Lookup(addr, bytes[root], 0);
            if (bda != 0) {
                ++ce_redirects;
            }
        }
        if (bda == 0) {
            bda = ResolveBda(ctx, addr, bytes[root]);
        }
        out[root] = bda;
        if (out[root] != 0) {
            ++ctx.roots;
        }
    }
}

[[nodiscard]] ReadyFlatBufferSlot* SelectVSharpDstSlot(u32 slot,
                                                 std::span<ReadyFlatBufferSlot> out,
                                                 std::span<ReadyFlatBufferSlot> out_ext) noexcept {
    if (slot < out.size()) {
        return &out[slot];
    }
    if (slot < out.size() + out_ext.size()) {
        return &out_ext[slot - out.size()];
    }
    return nullptr;
}

void FinishFillVSharpSlot(RowContext& ctx, ReadyFlatBufferSlot& slot_out,
                          const std::array<u32, 8>& words) noexcept {
    Gcn::Buffer sharp;
    std::memcpy(&sharp, words.data(), sizeof(sharp));
    const u64 size = sharp.GetSize();
    const VAddr base_va = sharp.base_address & 0xFFFFFFFFFFFFull;
    if (ctx.chunk_sink != nullptr && base_va != 0 && words[2] != 0 && size != 0) {
        ctx.chunk_sink->Record(base_va, size, true);
    }
    if (size == 0 || size > BbLayer::WholeLimit) {
        return;
    }
    const u32 resolved_dwords = static_cast<u32>(std::min<u64>(size >> 2, 0xFFFFFFull));
    if (resolved_dwords == 0) {
        return;
    }
    const u64 bda = ResolveBda(ctx, base_va, size);
    if (bda == 0) {
        return;
    }
    MaybePromoteFlatRead(ctx, base_va, size);
    slot_out.bda_lo = u32(bda);
    slot_out.bda_hi = u32(bda >> 32);
    slot_out.d0 = words[0];
    // Low 8 address bits in 0..7; resolved dword count (non-zero = filled) in 8..31.
    slot_out.d1_tag = (words[1] & 0xFFu) | (resolved_dwords << 8);
    ++ctx.vsharp;
}

void FillVSharpOne(RowContext& ctx, const ShaderV2::DescriptorBinding& descriptor,
                   std::span<const u32> ud, std::span<ReadyFlatBufferSlot> out,
                   std::span<ReadyFlatBufferSlot> out_ext,
                   std::span<const V2BindTables::StagedTable> staged = {}) noexcept {
    if (descriptor.kind != ShaderV2::DescriptorKind::StorageBuffer) {
        return;
    }
    ReadyFlatBufferSlot* const dst_slot = SelectVSharpDstSlot(descriptor.table_index, out, out_ext);
    if (dst_slot == nullptr) {
        return;
    }
    std::array<u32, 8> words{};
    if (!V2BindTables::Resolve(descriptor, ud, words, staged)) {
        if (ctx.chunk_sink != nullptr) {
            ctx.chunk_sink->MarkUnknown(3u); // Unbounded::Resolve
        }
        return;
    }
    FinishFillVSharpSlot(ctx, *dst_slot, words);
}

void FillVSharpPlanned(RowContext& ctx, const ShaderV2::DescriptorBinding& descriptor,
                       const V2BindTables::VSharpPlan& plan, std::span<const u32> ud,
                       std::span<ReadyFlatBufferSlot> out, std::span<ReadyFlatBufferSlot> out_ext,
                       std::span<const V2BindTables::StagedTable> staged = {}) noexcept {
    ReadyFlatBufferSlot* const dst_slot = SelectVSharpDstSlot(plan.table_index, out, out_ext);
    if (dst_slot == nullptr) {
        return;
    }
    std::array<u32, 8> words{};
    if (!V2BindTables::ResolveVSharpPlan(plan, descriptor, ud, words, staged)) {
        if (ctx.chunk_sink != nullptr) {
            ctx.chunk_sink->MarkUnknown(3u); // Unbounded::Resolve
        }
        return;
    }
    FinishFillVSharpSlot(ctx, *dst_slot, words);
}

void FillVSharp(RowContext& ctx, const Pipeline& pipeline, u32 stage, std::span<const u32> ud,
                std::span<ReadyFlatBufferSlot> out,
                std::span<ReadyFlatBufferSlot> out_ext = {}) noexcept {
    const auto descriptors = pipeline.V2Descriptors(stage);
    if (descriptors.empty()) {
        return;
    }
    if (VSharpPlanEnabled()) {
        const auto& summary = pipeline.GetV2StageSummary(stage);
        if (!summary.vsharp_plans.empty() || summary.non_image_descriptors.empty()) {
            for (const auto& plan : summary.vsharp_plans) {
                if (plan.descriptor_idx < descriptors.size()) {
                    FillVSharpPlanned(ctx, descriptors[plan.descriptor_idx], plan, ud, out, out_ext);
                }
            }
            return;
        }
    }
    if (FlatVsharpFastEnabled()) {
        const auto& non_image = pipeline.GetV2StageSummary(stage).non_image_descriptors;
        for (const u16 idx : non_image) {
            if (idx < descriptors.size()) {
                FillVSharpOne(ctx, descriptors[idx], ud, out, out_ext);
            }
        }
        return;
    }
    for (const auto& descriptor : descriptors) {
        FillVSharpOne(ctx, descriptor, ud, out, out_ext);
    }
}

void FillNestedSrts(RowContext& ctx, const Pipeline& pipeline, u32 stage, std::span<const u32> ud,
                    std::span<u64> out) noexcept {
    const auto nested = pipeline.ReadyNestedSrts(stage);
    const size_t count = std::min(nested.size(), out.size());
    for (size_t i = 0; i < count; ++i) {
        const auto& ns = nested[i];
        if (ns.bytes == 0 || ns.root >= 15) {
            continue;
        }
        const VAddr srt1 = RootAddress(ud, ns.root);
        if (srt1 == 0) {
            continue;
        }
        std::array<u32, 2> ptr_words{};
        V2BindTables::Snapshot(srt1 + ns.ptr_offset, sizeof(ptr_words), ptr_words);
        const VAddr srt2 =
            (u64(ptr_words[0]) | (u64(ptr_words[1] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
        if (srt2 == 0) {
            continue;
        }
        const u64 bda = ResolveBda(ctx, srt2, ns.bytes);
        if (bda != 0) {
            out[i] = bda;
            ++ctx.roots;
        }
    }
}

/// BB_V2_READY_TYPED_HW: one pulled vertex attribute of the draw. The V# words are read from
/// the same user-data table the module would read; `valid` marks them (a later guest write is
/// covered by the Ready table trap, and the words are what the admission hashed). The element's
/// base resolves only when one source holds its contiguous prefix whole; the module reads that
/// prefix directly and keeps the page-table reader past it.
void FillPullAttrs(RowContext& ctx, const Pipeline& pipeline, std::span<const u32> vs_ud,
                   std::span<Shader::AbiV2::ReadyFlatPullAttr> out) noexcept {
    if (!ShaderV2::ReadyTypedHwWanted() || out.empty() || pipeline.IsCompute() ||
        !pipeline.VertexPulled()) {
        return;
    }
    const auto& fetch = static_cast<const GraphicsPipeline&>(pipeline).GetFetchShader();
    if (!fetch.has_value()) {
        return;
    }
    const size_t count = std::min(fetch->attributes.size(), out.size());
    for (size_t i = 0; i < count; ++i) {
        const Shader::Gcn::VertexAttribute& attrib = fetch->attributes[i];
        if (attrib.sgpr_base >= 15u || u32(attrib.sgpr_base) + 1u >= vs_ud.size()) {
            // The plan stops at the same attribute (BuildPlan), so the row's entries stay the
            // fetch-shader indices and the module's fallback covers the rest.
            break;
        }
        // The fetch shader's V# load: the draw's user-data pair -> guest table -> four sharp
        // dwords, through the same safe snapshot the pull gate uses (never a raw host read).
        const VAddr table = u64(vs_ud[attrib.sgpr_base]) |
                            (u64(vs_ud[attrib.sgpr_base + 1] & 0xFFFFu) << 32);
        std::array<u32, 4> words{};
        if (table != 0) {
            V2BindTables::Snapshot(table + u64(attrib.dword_offset) * 4, sizeof(words),
                                   words);
        }
        Gcn::Buffer sharp;
        std::memcpy(&sharp, words.data(), sizeof(sharp));
        Shader::AbiV2::ReadyFlatPullAttr& entry = out[i];
        entry.d0 = words[0];
        entry.d1 = words[1];
        entry.d2 = words[2];
        entry.d3 = words[3];
        // A null table reads as the zero page in the module's old path; valid 0 keeps the same
        // zero values through the page-table fallback instead of pretending the V# was read.
        entry.valid = table != 0 ? 1u : 0u;
        const u64 size = sharp.GetSize();
        const VAddr base_va = sharp.base_address & 0xFFFFFFFFFFFFull;
        if (ctx.chunk_sink != nullptr && base_va != 0 && words[2] != 0) {
            const u64 read_span = u64(attrib.inst_offset) + size + 16ull;
            ctx.chunk_sink->Record(base_va, read_span, false);
        }
        if (size == 0 || size > BbLayer::WholeLimit) {
            continue;
        }
        const u64 span = std::min<u64>(size, Shader::AbiV2::ReadyGpuPrepTypedHwPrefixBytes);
        if (span < 4) {
            continue;
        }
        const u64 bda = ResolveBda(ctx, base_va, span);
        if (bda == 0) {
            continue;
        }
        MaybePromoteFlatRead(ctx, base_va, size);
        entry.bda_lo = u32(bda);
        entry.bda_hi = u32(bda >> 32);
        entry.resolved_dwords = static_cast<u32>(std::min<u64>(span >> 2, 0xFFFFFFull));
    }
}

/// `row_count` consecutive rows of this thread's slab, or null when the ring has no room (the
/// draw then keeps the page-table reader). `offset` is the byte offset in the stream buffer.
u8* CarveRows(VideoCore::BufferCache& buffer_cache, u64 current_tick, u64& offset,
              u32 row_count = 1) noexcept {
    if (row_count == 0 || row_count > SlabRows) {
        return nullptr;
    }
    if (!thread_state) {
        thread_state = std::make_unique<ThreadState>();
    }
    ThreadState& t = *thread_state;
    const u32 row_bytes = RowBytes();
    const u32 slab_bytes = SlabBytes();
    VideoCore::StreamBuffer& stream = buffer_cache.GetStreamBuffer();
    if (t.data != nullptr && t.rows + row_count <= SlabRows && t.tick != current_tick) {
        // The rows carved before this tick were committed in an older submission. If the ring
        // wrapped since, the slab may already belong to another allocation and Touch refuses.
        if (!stream.Touch(t.offset, slab_bytes, t.lap, current_tick)) {
            t.data = nullptr;
        } else {
            t.tick = current_tick;
        }
    }
    if (t.data == nullptr || t.rows + row_count > SlabRows) {
        // A full ring waits for the GPU here (once per SlabRows draws); a refused wait would
        // silently turn the flat path off for the rest of the session, so the wait is allowed.
        const auto [data, slab_offset] = stream.Map(slab_bytes, RowAlign, true);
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
    const u32 row = t.rows;
    t.rows += row_count;
    offset = t.offset + u64(row) * row_bytes;
    return t.data + u64(row) * row_bytes;
}
} // namespace

u64 ResolveSnapshot(VideoCore::BufferCache& buffer_cache) noexcept {
    const ResolveKey key = CurrentKey(buffer_cache);
    // One mixed value: only equality is read, and a collision can only keep a moved row in the
    // comparison (the mismatch class it exists to exclude), never hide a still one.
    u64 h = key.layer * 0x9E3779B97F4A7C15ull;
    h ^= key.valid * 0xC2B2AE3D27D4EB4Full;
    h ^= key.source * 0xBF58476D1CE4E5B9ull;
    h ^= key.inv * 0x94D049BB133111EBull;
    if (PartialTexFixEnabled() || BarrierFixEnabled() ||
        GameVkDirect::ReadyStableSampledLayoutEnabled() ||
        !bb_env_off("BB_GAME_VK_DIRECT_HOST_PREP")) {
        h ^= ImageRebindGeneration() * 0xD6E8FEB86659FD93ull;
    }
    return h ^ (h >> 31);
}

void BuildFlatRowDepMap(const Pipeline& pipeline, bool want_pull, bool want_ext,
                        FlatRowDepMap& out) noexcept {
    out = {};
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);

    const auto map_roots = [&](u32 stage, std::array<u16, 16>& sgpr_roots, u16& used_mask) {
        const u16 rmask = pipeline.ReadyRootMask(stage);
        const auto bytes = pipeline.ReadyRootBytes(stage);
        const u32 limit = static_cast<u32>(
            std::min<std::size_t>(Shader::AbiV2::ReadyFlatRootsPerStage, bytes.size()));
        for (u32 r = 0; r < limit && r < 15u; ++r) {
            if ((rmask & (1u << r)) == 0 || bytes[r] == 0) {
                continue;
            }
            sgpr_roots[r] |= u16(1u << r);
            sgpr_roots[r + 1u] |= u16(1u << r);
            used_mask |= u16(3u << r);
        }
    };
    map_roots(vertex, out.vs_sgpr_roots, out.used_vs_mask);
    map_roots(fragment, out.ps_sgpr_roots, out.used_ps_mask);

    if (want_ext) {
        const auto map_nested = [&](u32 stage, std::array<u8, 16>& sgpr_nested, u16& used_mask) {
            const auto nested = pipeline.ReadyNestedSrts(stage);
            const std::size_t count =
                std::min<std::size_t>(nested.size(), Shader::AbiV2::ReadyFlatNestedSrtSlots);
            for (std::size_t i = 0; i < count; ++i) {
                const auto& ns = nested[i];
                if (ns.bytes == 0 || ns.root >= 15u) {
                    continue;
                }
                sgpr_nested[ns.root] |= u8(1u << i);
                sgpr_nested[ns.root + 1u] |= u8(1u << i);
                used_mask |= u16(3u << ns.root);
            }
        };
        map_nested(vertex, out.vs_sgpr_nested, out.used_vs_mask);
        map_nested(fragment, out.ps_sgpr_nested, out.used_ps_mask);
    }

    const u32 max_vsharp_slots =
        Shader::AbiV2::ReadyFlatVSharpSlots +
        (want_ext ? Shader::AbiV2::ReadyFlatVSharpExtSlots : 0u);
    const auto map_vsharp = [&](u32 stage, std::array<u16, 16>& sgpr_vsharp_ord,
                                std::array<u16, 16>& desc_indices, u8& desc_count,
                                u16& used_mask) {
        const auto descriptors = pipeline.V2Descriptors(stage);
        u32 seen_table_mask = 0;
        for (u32 idx = 0; idx < descriptors.size(); ++idx) {
            const auto& d = descriptors[idx];
            if (d.kind != ShaderV2::DescriptorKind::StorageBuffer ||
                d.table_index >= max_vsharp_slots) {
                continue;
            }
            if (desc_count >= desc_indices.size() ||
                (seen_table_mask & (1u << d.table_index)) != 0u) {
                out.has_nested_vsharp = true;
                return;
            }
            seen_table_mask |= (1u << d.table_index);
            const u8 ord = desc_count++;
            desc_indices[ord] = u16(idx);
            const u32 words = std::min<u32>(d.dwords, u32(d.source.size()));
            for (u32 w = 0; w < words; ++w) {
                const u32 src = d.source[w];
                if (src == 0xFFFFFFFFu) {
                    continue;
                }
                if ((d.table_mask & (1u << w)) != 0) {
                    if (src < 15u) {
                        sgpr_vsharp_ord[src] |= u16(1u << ord);
                        sgpr_vsharp_ord[src + 1u] |= u16(1u << ord);
                        used_mask |= u16(3u << src);
                    } else {
                        for (u32 s = 0; s < 16u; ++s) {
                            sgpr_vsharp_ord[s] |= u16(1u << ord);
                        }
                        used_mask = 0xFFFFu;
                    }
                } else if (src < 16u) {
                    sgpr_vsharp_ord[src] |= u16(1u << ord);
                    used_mask |= u16(1u << src);
                }
            }
        }
    };
    map_vsharp(vertex, out.vs_sgpr_vsharp_ord, out.vs_vsharp_desc_idx, out.vs_vsharp_count,
               out.used_vs_mask);
    map_vsharp(fragment, out.ps_sgpr_vsharp_ord, out.ps_vsharp_desc_idx, out.ps_vsharp_count,
               out.used_ps_mask);

    if (want_pull && ShaderV2::ReadyTypedHwWanted() && !pipeline.IsCompute() &&
        pipeline.VertexPulled()) {
        const auto& fetch = static_cast<const GraphicsPipeline&>(pipeline).GetFetchShader();
        if (fetch.has_value()) {
            const std::size_t count = std::min<std::size_t>(
                fetch->attributes.size(), Shader::AbiV2::ReadyFlatPullAttrCount);
            for (std::size_t i = 0; i < count; ++i) {
                const u32 b = fetch->attributes[i].sgpr_base;
                if (b >= 15u) {
                    break;
                }
                out.vs_sgpr_pull[b] |= u16(1u << i);
                out.vs_sgpr_pull[b + 1u] |= u16(1u << i);
                out.used_vs_mask |= u16(3u << b);
            }
        }
    }

    out.valid = !out.has_nested_vsharp;
}

const FlatRowDepMap& GetCachedFlatRowDepMap(const Pipeline& pipeline, bool want_pull,
                                            bool want_ext) noexcept {
    return pipeline.GetFlatRowDepMap(want_pull, want_ext);
}

namespace {

bool BuildFlatRowImpl(const VideoCore::BufferCache* buffer_cache, const Pipeline& pipeline,
                      std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                      Shader::AbiV2::ReadyFlatArgs& out,
                      std::span<Shader::AbiV2::ReadyFlatPullAttr> pull,
                      bool allow_ce_ring, Shader::AbiV2::ReadyFlatExtArgs* ext,
                      V2ReadyReads::FlatChunkSink* chunk_sink = nullptr) noexcept {
    if (!FlatRootsUsable()) {
        return false;
    }
    if (!thread_state) {
        thread_state = std::make_unique<ThreadState>();
    }
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);
    out = {};
    RowContext ctx{.key = CurrentKeyPtr(buffer_cache),
                   .buffer_cache = const_cast<VideoCore::BufferCache*>(buffer_cache),
                   .chunk_sink = chunk_sink};
    u32 ce_redirects = 0;
    FillRoots(ctx, pipeline, vertex, vs_ud, out.vs_root_bda, ce_redirects, allow_ce_ring);
    FillRoots(ctx, pipeline, fragment, ps_ud, out.ps_root_bda, ce_redirects, allow_ce_ring);
    std::span<ReadyFlatBufferSlot> vs_ext;
    std::span<ReadyFlatBufferSlot> ps_ext;
    if (ext != nullptr) {
        vs_ext = ext->vs_vsharp_ext;
        ps_ext = ext->ps_vsharp_ext;
        FillNestedSrts(ctx, pipeline, vertex, vs_ud, ext->vs_nested_bda);
        FillNestedSrts(ctx, pipeline, fragment, ps_ud, ext->ps_nested_bda);
    }
    FillVSharp(ctx, pipeline, vertex, vs_ud, out.vs_vsharp, vs_ext);
    FillVSharp(ctx, pipeline, fragment, ps_ud, out.ps_vsharp, ps_ext);
    FillPullAttrs(ctx, pipeline, vs_ud, pull);
    RecordRowStats(ctx);
    bool pull_ok = false;
    for (const auto& entry : pull) {
        pull_ok = pull_ok || entry.valid != 0;
    }
    return ctx.roots != 0 || ctx.vsharp != 0 || pull_ok;
}

bool UpdateFlatRowDeltaImpl(const VideoCore::BufferCache* buffer_cache, const Pipeline& pipeline,
                            const FlatRowDepMap& dep, u16 changed_vs_mask, u16 changed_ps_mask,
                            std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                            Shader::AbiV2::ReadyFlatArgs& inout_flat,
                            std::span<Shader::AbiV2::ReadyFlatPullAttr> inout_pull,
                            bool allow_ce_ring,
                            Shader::AbiV2::ReadyFlatExtArgs* inout_ext,
                            V2ReadyReads::FlatChunkSink* chunk_sink = nullptr) noexcept {
    if (!FlatRootsUsable()) {
        return false;
    }
    if (!dep.valid || (allow_ce_ring && V2ReadyCeRing::Enabled())) {
        if (!inout_pull.empty()) {
            std::fill(inout_pull.begin(), inout_pull.end(), Shader::AbiV2::ReadyFlatPullAttr{});
        }
        if (inout_ext != nullptr) {
            *inout_ext = {};
        }
        return BuildFlatRowImpl(buffer_cache, pipeline, vs_ud, ps_ud, inout_flat, inout_pull,
                                allow_ce_ring, inout_ext, chunk_sink);
    }
    const auto row_has_any_resolved = [&]() noexcept -> bool {
        for (const u64 b : inout_flat.vs_root_bda) if (b != 0) return true;
        for (const u64 b : inout_flat.ps_root_bda) if (b != 0) return true;
        for (const auto& s : inout_flat.vs_vsharp) if (s.d1_tag != 0) return true;
        for (const auto& s : inout_flat.ps_vsharp) if (s.d1_tag != 0) return true;
        if (inout_ext != nullptr) {
            for (const u64 b : inout_ext->vs_nested_bda) if (b != 0) return true;
            for (const u64 b : inout_ext->ps_nested_bda) if (b != 0) return true;
            for (const auto& s : inout_ext->vs_vsharp_ext) if (s.d1_tag != 0) return true;
            for (const auto& s : inout_ext->ps_vsharp_ext) if (s.d1_tag != 0) return true;
        }
        for (const auto& p : inout_pull) if (p.valid != 0) return true;
        return false;
    };
    const u16 eff_vs = changed_vs_mask & dep.used_vs_mask;
    const u16 eff_ps = changed_ps_mask & dep.used_ps_mask;
    if (eff_vs == 0 && eff_ps == 0) {
        return row_has_any_resolved();
    }
    if (!thread_state) {
        thread_state = std::make_unique<ThreadState>();
    }
    RowContext ctx{.key = CurrentKeyPtr(buffer_cache),
                   .buffer_cache = const_cast<VideoCore::BufferCache*>(buffer_cache),
                   .chunk_sink = chunk_sink};
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);

    u16 vs_roots_dirty = 0;
    u16 vs_vsharp_dirty = 0;
    u8 vs_nested_dirty = 0;
    u16 vs_pull_dirty = 0;
    for (u32 bits = eff_vs; bits != 0u; bits &= bits - 1u) {
        const u32 s = static_cast<u32>(std::countr_zero(bits));
        vs_roots_dirty |= dep.vs_sgpr_roots[s];
        vs_vsharp_dirty |= dep.vs_sgpr_vsharp_ord[s];
        vs_nested_dirty |= dep.vs_sgpr_nested[s];
        vs_pull_dirty |= dep.vs_sgpr_pull[s];
    }

    u16 ps_roots_dirty = 0;
    u16 ps_vsharp_dirty = 0;
    u8 ps_nested_dirty = 0;
    for (u32 bits = eff_ps; bits != 0u; bits &= bits - 1u) {
        const u32 s = static_cast<u32>(std::countr_zero(bits));
        ps_roots_dirty |= dep.ps_sgpr_roots[s];
        ps_vsharp_dirty |= dep.ps_sgpr_vsharp_ord[s];
        ps_nested_dirty |= dep.ps_sgpr_nested[s];
    }

    const auto update_stage_roots = [&](u32 stage, u16 dirty_roots, std::span<const u32> ud,
                                        std::span<u64> dst_roots) {
        if (dirty_roots == 0) {
            return;
        }
        const auto bytes = pipeline.ReadyRootBytes(stage);
        for (u32 bits = dirty_roots; bits != 0u; bits &= bits - 1u) {
            const u32 r = static_cast<u32>(std::countr_zero(bits));
            if (r >= dst_roots.size() || r >= bytes.size() || bytes[r] == 0) {
                continue;
            }
            const VAddr addr = RootAddress(ud, r);
            if (ctx.chunk_sink != nullptr && addr != 0) {
                ctx.chunk_sink->Record(addr, bytes[r], false);
            }
            const u64 bda = ResolveBda(ctx, addr, bytes[r]);
            dst_roots[r] = bda;
            if (bda != 0) {
                ++ctx.roots;
            }
        }
    };
    update_stage_roots(vertex, vs_roots_dirty, vs_ud, inout_flat.vs_root_bda);
    update_stage_roots(fragment, ps_roots_dirty, ps_ud, inout_flat.ps_root_bda);

    std::span<ReadyFlatBufferSlot> vs_ext_span;
    std::span<ReadyFlatBufferSlot> ps_ext_span;
    if (inout_ext != nullptr) {
        vs_ext_span = inout_ext->vs_vsharp_ext;
        ps_ext_span = inout_ext->ps_vsharp_ext;
        const auto update_stage_nested = [&](u32 stage, u8 dirty_nested, std::span<const u32> ud,
                                             std::span<u64> dst_nested) {
            if (dirty_nested == 0) {
                return;
            }
            const auto nested = pipeline.ReadyNestedSrts(stage);
            for (u32 bits = dirty_nested; bits != 0u; bits &= bits - 1u) {
                const u32 i = static_cast<u32>(std::countr_zero(bits));
                if (i >= dst_nested.size() || i >= nested.size()) {
                    continue;
                }
                dst_nested[i] = 0;
                const auto& ns = nested[i];
                if (ns.bytes == 0 || ns.root >= 15u) {
                    continue;
                }
                const VAddr srt1 = RootAddress(ud, ns.root);
                if (srt1 == 0) {
                    continue;
                }
                std::array<u32, 2> ptr_words{};
                V2BindTables::Snapshot(srt1 + ns.ptr_offset, sizeof(ptr_words), ptr_words);
                const VAddr srt2 =
                    (u64(ptr_words[0]) | (u64(ptr_words[1] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
                if (srt2 == 0) {
                    continue;
                }
                const u64 bda = ResolveBda(ctx, srt2, ns.bytes);
                if (bda != 0) {
                    dst_nested[i] = bda;
                    ++ctx.roots;
                }
            }
        };
        update_stage_nested(vertex, vs_nested_dirty, vs_ud, inout_ext->vs_nested_bda);
        update_stage_nested(fragment, ps_nested_dirty, ps_ud, inout_ext->ps_nested_bda);
    }

    const auto update_stage_vsharp = [&](u32 stage, u16 dirty_ord, const std::array<u16, 16>& idx_map,
                                         u8 count, std::span<const u32> ud,
                                         std::span<ReadyFlatBufferSlot> dst_base,
                                         std::span<ReadyFlatBufferSlot> dst_ext) {
        if (dirty_ord == 0) {
            return;
        }
        const auto descriptors = pipeline.V2Descriptors(stage);
        for (u32 bits = dirty_ord; bits != 0u; bits &= bits - 1u) {
            const u32 ord = static_cast<u32>(std::countr_zero(bits));
            if (ord >= count) {
                continue;
            }
            const u16 idx = idx_map[ord];
            if (idx >= descriptors.size()) {
                continue;
            }
            const auto& d = descriptors[idx];
            if (d.table_index < dst_base.size()) {
                dst_base[d.table_index] = {};
            } else if (d.table_index < dst_base.size() + dst_ext.size()) {
                dst_ext[d.table_index - dst_base.size()] = {};
            }
            FillVSharpOne(ctx, d, ud, dst_base, dst_ext);
        }
    };
    update_stage_vsharp(vertex, vs_vsharp_dirty, dep.vs_vsharp_desc_idx, dep.vs_vsharp_count,
                        vs_ud, inout_flat.vs_vsharp, vs_ext_span);
    update_stage_vsharp(fragment, ps_vsharp_dirty, dep.ps_vsharp_desc_idx, dep.ps_vsharp_count,
                        ps_ud, inout_flat.ps_vsharp, ps_ext_span);

    if (vs_pull_dirty != 0 && ShaderV2::ReadyTypedHwWanted() && !inout_pull.empty() &&
        !pipeline.IsCompute() && pipeline.VertexPulled()) {
        const auto& fetch = static_cast<const GraphicsPipeline&>(pipeline).GetFetchShader();
        if (fetch.has_value()) {
            const std::size_t count = std::min(fetch->attributes.size(), inout_pull.size());
            for (u32 bits = vs_pull_dirty; bits != 0u; bits &= bits - 1u) {
                const u32 i = static_cast<u32>(std::countr_zero(bits));
                if (i >= count) {
                    continue;
                }
                inout_pull[i] = {};
                const Shader::Gcn::VertexAttribute& attrib = fetch->attributes[i];
                if (attrib.sgpr_base >= 15u || attrib.sgpr_base + 1u >= vs_ud.size()) {
                    continue;
                }
                const VAddr table = u64(vs_ud[attrib.sgpr_base]) |
                                    (u64(vs_ud[attrib.sgpr_base + 1u] & 0xFFFFu) << 32);
                std::array<u32, 4> words{};
                if (table != 0) {
                    V2BindTables::Snapshot(table + u64(attrib.dword_offset) * 4u, sizeof(words),
                                           words);
                }
                Gcn::Buffer sharp;
                std::memcpy(&sharp, words.data(), sizeof(sharp));
                Shader::AbiV2::ReadyFlatPullAttr& entry = inout_pull[i];
                entry.d0 = words[0];
                entry.d1 = words[1];
                entry.d2 = words[2];
                entry.d3 = words[3];
                entry.valid = table != 0 ? 1u : 0u;
                const u64 size = sharp.GetSize();
                const VAddr base_va = sharp.base_address & 0xFFFFFFFFFFFFull;
                if (ctx.chunk_sink != nullptr && base_va != 0 && words[2] != 0) {
                    const u64 read_span = u64(attrib.inst_offset) + size + 16ull;
                    ctx.chunk_sink->Record(base_va, read_span, false);
                }
                if (size == 0 || size > BbLayer::WholeLimit) {
                    continue;
                }
                const u64 span =
                    std::min<u64>(size, Shader::AbiV2::ReadyGpuPrepTypedHwPrefixBytes);
                if (span < 4u) {
                    continue;
                }
                const u64 bda = ResolveBda(ctx, base_va, span);
                if (bda == 0) {
                    continue;
                }
                MaybePromoteFlatRead(ctx, base_va, size);
                entry.bda_lo = u32(bda);
                entry.bda_hi = u32(bda >> 32);
                entry.resolved_dwords = static_cast<u32>(std::min<u64>(span >> 2, 0xFFFFFFull));
            }
        }
    }

    RecordRowStats(ctx);
    return row_has_any_resolved();
}

} // namespace

bool UpdateFlatRowDelta(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                        const FlatRowDepMap& dep, u16 changed_vs_mask, u16 changed_ps_mask,
                        std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                        Shader::AbiV2::ReadyFlatArgs& inout_flat,
                        std::span<Shader::AbiV2::ReadyFlatPullAttr> inout_pull,
                        bool allow_ce_ring,
                        Shader::AbiV2::ReadyFlatExtArgs* inout_ext,
                        V2ReadyReads::FlatChunkSink* chunk_sink) noexcept {
    return UpdateFlatRowDeltaImpl(&buffer_cache, pipeline, dep, changed_vs_mask, changed_ps_mask,
                                  vs_ud, ps_ud, inout_flat, inout_pull, allow_ce_ring, inout_ext,
                                  chunk_sink);
}

bool BuildFlatRow(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                  std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                  Shader::AbiV2::ReadyFlatArgs& out,
                  std::span<Shader::AbiV2::ReadyFlatPullAttr> pull,
                  bool allow_ce_ring, Shader::AbiV2::ReadyFlatExtArgs* ext,
                  V2ReadyReads::FlatChunkSink* chunk_sink) noexcept {
    return BuildFlatRowImpl(&buffer_cache, pipeline, vs_ud, ps_ud, out, pull, allow_ce_ring, ext,
                            chunk_sink);
}

bool BuildFlatRowForTest(const Pipeline& pipeline,
                         std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                         Shader::AbiV2::ReadyFlatArgs& out,
                         std::span<Shader::AbiV2::ReadyFlatPullAttr> pull,
                         Shader::AbiV2::ReadyFlatExtArgs* ext) noexcept {
    return BuildFlatRowImpl(nullptr, pipeline, vs_ud, ps_ud, out, pull, false, ext);
}

bool UpdateFlatRowDeltaForTest(const Pipeline& pipeline, const FlatRowDepMap& dep,
                               u16 changed_vs_mask, u16 changed_ps_mask,
                               std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                               Shader::AbiV2::ReadyFlatArgs& inout_flat,
                               std::span<Shader::AbiV2::ReadyFlatPullAttr> inout_pull,
                               Shader::AbiV2::ReadyFlatExtArgs* inout_ext) noexcept {
    return UpdateFlatRowDeltaImpl(nullptr, pipeline, dep, changed_vs_mask, changed_ps_mask, vs_ud,
                                  ps_ud, inout_flat, inout_pull, false, inout_ext);
}

void ComputeDirectFlatLayout(const Pipeline& pipeline, bool want_pull, bool want_ext,
                             DirectFlatLayout& out) noexcept {
    out = {};
    if (pipeline.IsCompute() || pipeline.IsMultiStageReady()) {
        out.unsupported = true;
        return;
    }
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);

    const auto scan_roots = [&](u32 stage, u16 base_off) {
        const u16 mask = pipeline.ReadyRootMask(stage);
        const auto bytes = pipeline.ReadyRootBytes(stage);
        const u32 limit = static_cast<u32>(
            std::min<std::size_t>(Shader::AbiV2::ReadyFlatRootsPerStage, bytes.size()));
        for (u32 r = 0; r < limit; ++r) {
            if ((mask & (1u << r)) != 0u && bytes[r] != 0u) {
                if (r >= 15u) {
                    out.unsupported = true;
                    return;
                }
                out.flat_active_bytes =
                    std::max<u16>(out.flat_active_bytes, static_cast<u16>(base_off + (r + 1u) * 8u));
            }
        }
    };
    scan_roots(vertex, 0u);
    scan_roots(fragment, 128u);
    if (out.unsupported) {
        return;
    }

    const auto scan_vsharp = [&](u32 stage, u16 base_off, u16 ext_base_off) {
        for (const auto& d : pipeline.V2Descriptors(stage)) {
            if (d.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                continue;
            }
            if (d.table_index < Shader::AbiV2::ReadyFlatVSharpSlots) {
                out.flat_active_bytes = std::max<u16>(
                    out.flat_active_bytes, static_cast<u16>(base_off + (d.table_index + 1u) * 16u));
            } else if (want_ext &&
                       d.table_index < Shader::AbiV2::ReadyFlatVSharpSlots +
                                           Shader::AbiV2::ReadyFlatVSharpExtSlots) {
                const u32 ext_slot = d.table_index - Shader::AbiV2::ReadyFlatVSharpSlots;
                out.ext_active_bytes = std::max<u16>(
                    out.ext_active_bytes, static_cast<u16>(ext_base_off + (ext_slot + 1u) * 16u));
            } else {
                out.unsupported = true;
                return;
            }
        }
    };
    scan_vsharp(vertex, 256u, 0u);
    scan_vsharp(fragment, 384u, 128u);
    if (out.unsupported) {
        return;
    }

    const auto scan_nested = [&](u32 stage, u16 ext_base_off) {
        const auto nested = pipeline.ReadyNestedSrts(stage);
        for (std::size_t i = 0; i < nested.size(); ++i) {
            if (nested[i].bytes == 0u) {
                continue;
            }
            if (!want_ext || i >= Shader::AbiV2::ReadyFlatNestedSrtSlots ||
                nested[i].root >= 15u) {
                out.unsupported = true;
                return;
            }
            out.ext_active_bytes = std::max<u16>(
                out.ext_active_bytes, static_cast<u16>(ext_base_off + (i + 1u) * 8u));
        }
    };
    scan_nested(vertex, 256u);
    scan_nested(fragment, 320u);
    if (out.unsupported) {
        return;
    }

    if (pipeline.VertexPulled()) {
        if (!want_pull || !ShaderV2::ReadyTypedHwWanted()) {
            out.unsupported = true;
            return;
        }
        const auto& fetch = static_cast<const GraphicsPipeline&>(pipeline).GetFetchShader();
        if (fetch.has_value()) {
            if (fetch->attributes.size() > Shader::AbiV2::ReadyFlatPullAttrCount) {
                out.unsupported = true;
                return;
            }
            for (std::size_t i = 0; i < fetch->attributes.size(); ++i) {
                if (fetch->attributes[i].sgpr_base >= 15u) {
                    out.unsupported = true;
                    return;
                }
                out.pull_active_bytes = static_cast<u16>(
                    (i + 1u) * sizeof(Shader::AbiV2::ReadyFlatPullAttr));
            }
        }
    }
}

namespace {

[[nodiscard]] bool VerifyDirectRowAllResolved(
    const Pipeline& pipeline, std::span<const u32> vs_ud, std::span<const u32> ps_ud,
    const Shader::AbiV2::ReadyFlatArgs& flat,
    std::span<const Shader::AbiV2::ReadyFlatPullAttr> pull,
    const Shader::AbiV2::ReadyFlatExtArgs* ext) noexcept {
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);

    const auto check_roots = [&](u32 stage, std::span<const u32> ud,
                                 std::span<const u64> root_bdas) noexcept -> bool {
        const u16 mask = pipeline.ReadyRootMask(stage);
        const auto bytes = pipeline.ReadyRootBytes(stage);
        const u32 limit = static_cast<u32>(std::min(root_bdas.size(), bytes.size()));
        for (u32 r = 0; r < limit; ++r) {
            if ((mask & (1u << r)) == 0u || bytes[r] == 0u) {
                continue;
            }
            const VAddr addr = RootAddress(ud, r);
            if (addr != 0u && root_bdas[r] == 0u) {
                return false;
            }
        }
        return true;
    };
    if (!check_roots(vertex, vs_ud, flat.vs_root_bda) ||
        !check_roots(fragment, ps_ud, flat.ps_root_bda)) {
        return false;
    }

    const auto check_vsharp = [&](u32 stage, std::span<const u32> ud,
                                  std::span<const ReadyFlatBufferSlot> slots,
                                  std::span<const ReadyFlatBufferSlot> ext_slots) noexcept -> bool {
        for (const auto& d : pipeline.V2Descriptors(stage)) {
            if (d.kind != ShaderV2::DescriptorKind::StorageBuffer) {
                continue;
            }
            const ReadyFlatBufferSlot* dst = nullptr;
            if (d.table_index < slots.size()) {
                dst = &slots[d.table_index];
            } else if (d.table_index < slots.size() + ext_slots.size()) {
                dst = &ext_slots[d.table_index - slots.size()];
            } else {
                return false;
            }
            if (dst->d1_tag != 0u) {
                continue;
            }
            std::array<u32, 8> words{};
            if (!V2BindTables::Resolve(d, ud, words)) {
                return false;
            }
            Gcn::Buffer sharp;
            std::memcpy(&sharp, words.data(), sizeof(sharp));
            const u64 size = sharp.GetSize();
            const VAddr base = sharp.base_address & 0xFFFFFFFFFFFFull;
            if (size != 0u && base != 0u) {
                return false;
            }
        }
        return true;
    };
    const std::span<const ReadyFlatBufferSlot> vs_ext =
        ext != nullptr ? std::span<const ReadyFlatBufferSlot>{ext->vs_vsharp_ext}
                       : std::span<const ReadyFlatBufferSlot>{};
    const std::span<const ReadyFlatBufferSlot> ps_ext =
        ext != nullptr ? std::span<const ReadyFlatBufferSlot>{ext->ps_vsharp_ext}
                       : std::span<const ReadyFlatBufferSlot>{};
    if (!check_vsharp(vertex, vs_ud, flat.vs_vsharp, vs_ext) ||
        !check_vsharp(fragment, ps_ud, flat.ps_vsharp, ps_ext)) {
        return false;
    }

    const auto check_nested = [&](u32 stage, std::span<const u32> ud,
                                  std::span<const u64> nested_bdas) noexcept -> bool {
        const auto nested = pipeline.ReadyNestedSrts(stage);
        for (std::size_t i = 0; i < nested.size(); ++i) {
            const auto& ns = nested[i];
            if (ns.bytes == 0u) {
                continue;
            }
            if (i >= nested_bdas.size() || ns.root >= 15u) {
                return false;
            }
            const VAddr srt1 = RootAddress(ud, ns.root);
            if (srt1 != 0u && nested_bdas[i] == 0u) {
                std::array<u32, 2> ptr_words{};
                V2BindTables::Snapshot(srt1 + ns.ptr_offset, sizeof(ptr_words), ptr_words);
                const VAddr srt2 =
                    (u64(ptr_words[0]) | (u64(ptr_words[1] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
                if (srt2 != 0u) {
                    return false;
                }
            }
        }
        return true;
    };
    const std::span<const u64> vs_nested =
        ext != nullptr ? std::span<const u64>{ext->vs_nested_bda} : std::span<const u64>{};
    const std::span<const u64> ps_nested =
        ext != nullptr ? std::span<const u64>{ext->ps_nested_bda} : std::span<const u64>{};
    if (!check_nested(vertex, vs_ud, vs_nested) ||
        !check_nested(fragment, ps_ud, ps_nested)) {
        return false;
    }

    if (pipeline.VertexPulled()) {
        const auto& fetch = static_cast<const GraphicsPipeline&>(pipeline).GetFetchShader();
        if (fetch.has_value()) {
            if (fetch->attributes.size() > pull.size()) {
                return false;
            }
            for (std::size_t i = 0; i < fetch->attributes.size(); ++i) {
                const auto& entry = pull[i];
                if (entry.valid == 0u) {
                    continue;
                }
                const std::array<u32, 4> words{entry.d0, entry.d1, entry.d2, entry.d3};
                Gcn::Buffer sharp;
                std::memcpy(&sharp, words.data(), sizeof(sharp));
                const u64 size = sharp.GetSize();
                const VAddr base = sharp.base_address & 0xFFFFFFFFFFFFull;
                if (size != 0u && base != 0u) {
                    if (entry.resolved_dwords == 0u ||
                        u64(entry.resolved_dwords) * 4ull < size) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

DirectFlatBuildResult BuildDirectFlatRow(
    const VideoCore::BufferCache* buffer_cache, const Pipeline& pipeline,
    std::span<const u32> vs_ud, std::span<const u32> ps_ud,
    Shader::AbiV2::ReadyFlatArgs& out_flat,
    std::span<Shader::AbiV2::ReadyFlatPullAttr> out_pull,
    Shader::AbiV2::ReadyFlatExtArgs* out_ext) noexcept {
    DirectFlatBuildResult res{};
    if (!FlatRootsUsable()) {
        return res;
    }
    DirectFlatLayout layout{};
    ComputeDirectFlatLayout(pipeline, !out_pull.empty(), out_ext != nullptr, layout);
    if (layout.unsupported) {
        return res;
    }
    if (!out_pull.empty()) {
        std::fill(out_pull.begin(), out_pull.end(), Shader::AbiV2::ReadyFlatPullAttr{});
    }
    if (out_ext != nullptr) {
        *out_ext = {};
    }
    res.any_resolved =
        BuildFlatRowImpl(buffer_cache, pipeline, vs_ud, ps_ud, out_flat, out_pull, false, out_ext);
    res.flat_active_bytes = layout.flat_active_bytes;
    res.pull_active_bytes = layout.pull_active_bytes;
    res.ext_active_bytes = layout.ext_active_bytes;
    res.all_resolved =
        VerifyDirectRowAllResolved(pipeline, vs_ud, ps_ud, out_flat, out_pull, out_ext);
    return res;
}

DirectFlatBuildResult UpdateDirectFlatRowDelta(
    const VideoCore::BufferCache* buffer_cache, const Pipeline& pipeline,
    const FlatRowDepMap& dep, u16 changed_vs_mask, u16 changed_ps_mask,
    std::span<const u32> vs_ud, std::span<const u32> ps_ud,
    Shader::AbiV2::ReadyFlatArgs& inout_flat,
    std::span<Shader::AbiV2::ReadyFlatPullAttr> inout_pull,
    Shader::AbiV2::ReadyFlatExtArgs* inout_ext) noexcept {
    DirectFlatBuildResult res{};
    if (!FlatRootsUsable()) {
        return res;
    }
    DirectFlatLayout layout{};
    ComputeDirectFlatLayout(pipeline, !inout_pull.empty(), inout_ext != nullptr, layout);
    if (layout.unsupported) {
        return res;
    }
    res.any_resolved = UpdateFlatRowDeltaImpl(buffer_cache, pipeline, dep, changed_vs_mask,
                                              changed_ps_mask, vs_ud, ps_ud, inout_flat,
                                              inout_pull, false, inout_ext);
    res.flat_active_bytes = layout.flat_active_bytes;
    res.pull_active_bytes = layout.pull_active_bytes;
    res.ext_active_bytes = layout.ext_active_bytes;
    res.all_resolved =
        VerifyDirectRowAllResolved(pipeline, vs_ud, ps_ud, inout_flat, inout_pull, inout_ext);
    return res;
}

bool BuildFlatArgs(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                   std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                   Shader::AbiV2::ReadyFlatArgs& out) noexcept {
    return BuildFlatRow(buffer_cache, pipeline, vs_ud, ps_ud, out,
                        std::span<Shader::AbiV2::ReadyFlatPullAttr>{});
}

u64 RecordFlatArgs(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                   std::span<const u32> vs_ud, std::span<const u32> ps_ud, u64 current_tick) {
    if (!FlatRootsUsable()) {
        return 0;
    }
    // The row is built on the stack and copied to the stream ring in one go: the ring is WC
    // memory, where a field-by-field write would flush partial cache lines per root and V#.
    // BB_V2_READY_TYPED_HW grows the row by the pulled-attribute array; a plain row keeps the
    // exact 512-byte record it had.
    alignas(16) std::array<u8, RowBytesNestedSrt> local{};
    auto& flat = *reinterpret_cast<ReadyFlatArgs*>(local.data());
    std::span<Shader::AbiV2::ReadyFlatPullAttr> pull;
    if (RowBytes() >= RowBytesTypedHw) {
        pull = std::span<Shader::AbiV2::ReadyFlatPullAttr>(
            reinterpret_cast<Shader::AbiV2::ReadyFlatPullAttr*>(
                local.data() + Shader::AbiV2::ReadyFlatPullAttrRowOffsetSingle),
            Shader::AbiV2::ReadyFlatPullAttrCount);
    }
    Shader::AbiV2::ReadyFlatExtArgs* ext = nullptr;
    if (RowBytes() == RowBytesNestedSrt) {
        ext = reinterpret_cast<Shader::AbiV2::ReadyFlatExtArgs*>(local.data() + RowBytesTypedHw);
    }
    if (!BuildFlatRow(buffer_cache, pipeline, vs_ud, ps_ud, flat, pull, true, ext)) {
        // Nothing to read flat: a zero row BDA leaves every root and V# on the page-table reader,
        // exactly like a row of zeros would, so the carve and the push block can be skipped.
        BbStats::v2_ready_flat_empty.fetch_add(1u, std::memory_order_relaxed);
        return 0;
    }
    u64 offset = 0;
    u8* row = CarveRows(buffer_cache, current_tick, offset, 1u);
    if (row == nullptr) {
        return 0;
    }
    std::memcpy(row, local.data(), RowBytes());
    VideoCore::StreamBuffer& stream = buffer_cache.GetStreamBuffer();
    stream.Flush(offset, RowBytes());
    NoteHostWrite();
    BbStats::v2_ready_flat_rows.fetch_add(1u, std::memory_order_relaxed);
    return stream.BufferDeviceAddress() + offset;
}

bool ReserveMultiStageFlatRow(VideoCore::BufferCache& buffer_cache, u64 current_tick,
                                ReservedFlatRow& out) noexcept {
    out = {};
    if (!FlatRootsUsable()) {
        return false;
    }
    if (!thread_state) {
        thread_state = std::make_unique<ThreadState>();
    }
    const u32 row_bytes = RowBytes();
    const u32 kMultiStageRows = std::max<u32>(
        1u, (u32(sizeof(Shader::AbiV2::ReadyMultiStageFlatArgs)) + row_bytes - 1u) / row_bytes);
    u64 offset = 0;
    u8* row = CarveRows(buffer_cache, current_tick, offset, kMultiStageRows);
    if (row == nullptr) {
        return false;
    }
    out = ReservedFlatRow{
        .data = row,
        .bda = buffer_cache.GetStreamBuffer().BufferDeviceAddress() + offset,
        .offset = offset,
        .rows = kMultiStageRows,
    };
    return true;
}

bool BuildMultiStageFlatArgs(
    VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline, std::span<const u32> vs_ud,
    std::span<const u32> ps_ud, const AuxIndexBlock& aux_index, Shader::AbiV2::ReadyFlatArgs& out_base,
    std::span<Shader::AbiV2::ReadyAuxStageArgs, Shader::AbiV2::ReadyAuxStageCount> out_aux) noexcept {
    if (!FlatRootsUsable()) {
        return false;
    }
    if (!thread_state) {
        thread_state = std::make_unique<ThreadState>();
    }
    out_base = {};
    for (u32 s = 0; s < out_aux.size(); ++s) {
        out_aux[s] = {};
        out_aux[s].image_index = aux_index.aux[s].image;
        out_aux[s].sampler_index = aux_index.aux[s].sampler;
    }
    RowContext ctx{.key = CurrentKey(buffer_cache), .buffer_cache = &buffer_cache};
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);
    u32 ce_redirects = 0;
    FillRoots(ctx, pipeline, vertex, vs_ud, out_base.vs_root_bda, ce_redirects);
    FillRoots(ctx, pipeline, fragment, ps_ud, out_base.ps_root_bda, ce_redirects);
    FillVSharp(ctx, pipeline, vertex, vs_ud, out_base.vs_vsharp);
    FillVSharp(ctx, pipeline, fragment, ps_ud, out_base.ps_vsharp);

    constexpr std::array<std::pair<Shader::SwStage, u32>, 3> kAuxMap{{
        {Shader::SwStage::TessellationControl, Shader::AbiV2::ReadyAuxSlotHull},
        {Shader::SwStage::TessellationEval, Shader::AbiV2::ReadyAuxSlotDomain},
        {Shader::SwStage::Geometry, Shader::AbiV2::ReadyAuxSlotGeometry},
    }};
    for (const auto& [sw, aux_slot] : kAuxMap) {
        const Shader::Info* stage = pipeline.GetStages()[u32(sw)];
        if (stage == nullptr) {
            continue;
        }
        auto& dst = out_aux[aux_slot];
        const auto src_ud = stage->UserData();
        std::copy_n(src_ud.begin(), std::min(dst.ud.size(), src_ud.size()), dst.ud.begin());
        FillRoots(ctx, pipeline, u32(sw), dst.ud, dst.root_bda, ce_redirects);
        FillVSharp(ctx, pipeline, u32(sw), dst.ud, dst.vsharp);
    }
    RecordRowStats(ctx);
    return true;
}

bool BuildMultiStageFlatRow(
    VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline, std::span<const u32> vs_ud,
    std::span<const u32> ps_ud, std::span<const u32> hs_ud, std::span<const u32> ds_ud,
    std::span<const u32> gs_ud, const AuxIndexBlock& aux_index,
    Shader::AbiV2::ReadyFlatArgs& out_base,
    std::span<Shader::AbiV2::ReadyAuxStageArgs, Shader::AbiV2::ReadyAuxStageCount> out_aux,
    std::span<Shader::AbiV2::ReadyFlatPullAttr> pull, bool allow_ce_ring,
    Shader::AbiV2::ReadyFlatExtArgs* ext) noexcept {
    if (!FlatRootsUsable()) {
        return false;
    }
    if (!thread_state) {
        thread_state = std::make_unique<ThreadState>();
    }
    out_base = {};
    for (u32 s = 0; s < out_aux.size(); ++s) {
        out_aux[s] = {};
        out_aux[s].image_index = aux_index.aux[s].image;
        out_aux[s].sampler_index = aux_index.aux[s].sampler;
    }
    RowContext ctx{.key = CurrentKey(buffer_cache), .buffer_cache = &buffer_cache};
    const u32 vertex = u32(Shader::SwStage::Vertex);
    const u32 fragment = u32(Shader::SwStage::Fragment);
    u32 ce_redirects = 0;
    FillRoots(ctx, pipeline, vertex, vs_ud, out_base.vs_root_bda, ce_redirects, allow_ce_ring);
    FillRoots(ctx, pipeline, fragment, ps_ud, out_base.ps_root_bda, ce_redirects, allow_ce_ring);
    std::span<ReadyFlatBufferSlot> vs_ext;
    std::span<ReadyFlatBufferSlot> ps_ext;
    if (ext != nullptr) {
        vs_ext = ext->vs_vsharp_ext;
        ps_ext = ext->ps_vsharp_ext;
        FillNestedSrts(ctx, pipeline, vertex, vs_ud, ext->vs_nested_bda);
        FillNestedSrts(ctx, pipeline, fragment, ps_ud, ext->ps_nested_bda);
    }
    FillVSharp(ctx, pipeline, vertex, vs_ud, out_base.vs_vsharp, vs_ext);
    FillVSharp(ctx, pipeline, fragment, ps_ud, out_base.ps_vsharp, ps_ext);

    constexpr std::array<std::pair<Shader::SwStage, u32>, 3> kAuxMap{{
        {Shader::SwStage::TessellationControl, Shader::AbiV2::ReadyAuxSlotHull},
        {Shader::SwStage::TessellationEval, Shader::AbiV2::ReadyAuxSlotDomain},
        {Shader::SwStage::Geometry, Shader::AbiV2::ReadyAuxSlotGeometry},
    }};
    const std::array<std::span<const u32>, 3> aux_uds{hs_ud, ds_ud, gs_ud};
    for (const auto& [sw, aux_slot] : kAuxMap) {
        const Shader::Info* stage = pipeline.GetStages()[u32(sw)];
        if (stage == nullptr) {
            continue;
        }
        auto& dst = out_aux[aux_slot];
        const std::span<const u32> src_ud = aux_uds[aux_slot];
        std::copy_n(src_ud.begin(), std::min(dst.ud.size(), src_ud.size()), dst.ud.begin());
        FillRoots(ctx, pipeline, u32(sw), dst.ud, dst.root_bda, ce_redirects, allow_ce_ring);
        FillVSharp(ctx, pipeline, u32(sw), dst.ud, dst.vsharp);
    }
    FillPullAttrs(ctx, pipeline, vs_ud, pull);
    RecordRowStats(ctx);
    return true;
}

u64 CommitMultiStageFlatRow(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                              std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                              const AuxIndexBlock& aux_index,
                              const ReservedFlatRow& reserved) noexcept {
    if (reserved.data == nullptr || reserved.bda == 0 || reserved.rows == 0) {
        return 0;
    }
    using Shader::AbiV2::ReadyMultiStageFlatArgs;
    ReadyMultiStageFlatArgs local{};
    if (!BuildMultiStageFlatArgs(buffer_cache, pipeline, vs_ud, ps_ud, aux_index, local.base,
                                 local.aux)) {
        return 0;
    }
    std::memcpy(reserved.data, &local, sizeof(local));
    VideoCore::StreamBuffer& stream = buffer_cache.GetStreamBuffer();
    stream.Flush(reserved.offset, reserved.rows * RowBytes());
    NoteHostWrite();
    BbStats::v2_ready_flat_rows.fetch_add(reserved.rows, std::memory_order_relaxed);
    return reserved.bda;
}

u64 RecordMultiStageFlatArgs(VideoCore::BufferCache& buffer_cache, const Pipeline& pipeline,
                             std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                             const AuxIndexBlock& aux_index, u64 current_tick) {
    ReservedFlatRow reserved;
    if (!ReserveMultiStageFlatRow(buffer_cache, current_tick, reserved)) {
        return 0;
    }
    return CommitMultiStageFlatRow(buffer_cache, pipeline, vs_ud, ps_ud, aux_index, reserved);
}

void SetVSharpPlanForTest(int override_mode) noexcept {
    g_vsharp_plan_override.store(override_mode, std::memory_order_relaxed);
}

void FillVSharpDescriptorForTest(VideoCore::BufferCache* buffer_cache,
                                 V2ReadyReads::FlatChunkSink* chunk_sink,
                                 const ShaderV2::DescriptorBinding& descriptor,
                                 std::span<const u32> ud, std::span<ReadyFlatBufferSlot> out,
                                 std::span<ReadyFlatBufferSlot> out_ext,
                                 std::span<const V2BindTables::StagedTable> staged) noexcept {
    RowContext ctx{};
    ctx.buffer_cache = buffer_cache;
    ctx.chunk_sink = chunk_sink;
    const V2BindTables::VSharpPlan plan = V2BindTables::BuildVSharpPlan(descriptor, 0u);
    if (buffer_cache != nullptr) {
        if (VSharpPlanEnabled()) {
            FillVSharpPlanned(ctx, descriptor, plan, ud, out, out_ext, staged);
        } else {
            FillVSharpOne(ctx, descriptor, ud, out, out_ext, staged);
        }
        return;
    }
    if (descriptor.kind != ShaderV2::DescriptorKind::StorageBuffer) {
        return;
    }
    ReadyFlatBufferSlot* const dst_slot = SelectVSharpDstSlot(
        VSharpPlanEnabled() ? plan.table_index : descriptor.table_index, out, out_ext);
    if (dst_slot == nullptr) {
        return;
    }
    std::array<u32, 8> words{};
    const bool ok = VSharpPlanEnabled()
                        ? V2BindTables::ResolveVSharpPlan(plan, descriptor, ud, words, staged)
                        : V2BindTables::Resolve(descriptor, ud, words, staged);
    if (!ok) {
        if (ctx.chunk_sink != nullptr) {
            ctx.chunk_sink->MarkUnknown(3u);
        }
        return;
    }
    Gcn::Buffer sharp;
    std::memcpy(&sharp, words.data(), sizeof(sharp));
    const u64 size = sharp.GetSize();
    const VAddr base_va = sharp.base_address & 0xFFFFFFFFFFFFull;
    if (ctx.chunk_sink != nullptr && base_va != 0 && words[2] != 0 && size != 0) {
        ctx.chunk_sink->Record(base_va, size, true);
    }
    if (size == 0 || size > BbLayer::WholeLimit) {
        return;
    }
    const u32 resolved_dwords = static_cast<u32>(std::min<u64>(size >> 2, 0xFFFFFFull));
    if (resolved_dwords == 0) {
        return;
    }
    dst_slot->bda_lo = u32(base_va);
    dst_slot->bda_hi = u32(base_va >> 32);
    dst_slot->d0 = words[0];
    dst_slot->d1_tag = (words[1] & 0xFFu) | (resolved_dwords << 8);
}
} // namespace Vulkan::V2Ready

namespace Vulkan {

const V2Ready::FlatRowDepMap& Pipeline::GetFlatRowDepMap(bool want_pull,
                                                         bool want_ext) const noexcept {
    const bool eff_pull = want_pull && ShaderV2::ReadyTypedHwWanted();
    const u32 slot = (eff_pull ? 1u : 0u) | (want_ext ? 2u : 0u);
    std::call_once(flat_row_dep_once[slot], [this, slot, eff_pull, want_ext] {
        auto dep = std::make_unique<V2Ready::FlatRowDepMap>();
        V2Ready::BuildFlatRowDepMap(*this, eff_pull, want_ext, *dep);
        flat_row_dep_cache[slot] = std::move(dep);
    });
    return *flat_row_dep_cache[slot];
}

} // namespace Vulkan
