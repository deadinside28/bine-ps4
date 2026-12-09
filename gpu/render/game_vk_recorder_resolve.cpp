// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "memory/chunk_epoch.h"
#include "render/game_vk_recorder_internal.h"

namespace Vulkan::GameVkDirect::Detail {

bool ResolveIndexRange(const Gcn::Regs& regs, u32 index_offset, IndexRange& out,
                       u32 override_count) noexcept {
    out = {};
    out.index16 = regs.index_buffer_type.index_type == Gcn::IndexType::Index16;
    out.size = out.index16 ? 2u : 4u;
    out.base = regs.index_base_address.Address<u64>() + u64(index_offset) * out.size;
    out.count = override_count != 0u ? override_count : regs.num_indices;
    if (out.base == 0 || out.count == 0) {
        return false;
    }
    out.byte_size = u64(out.count) * out.size;
    // The in-place binding may not wrap the top of the address space.
    return out.byte_size - 1 <= ~u64{0} - out.base;
}

namespace {

[[nodiscard]] bool MirrorCacheEnabled() noexcept {
    static std::atomic<u64> cached_epoch{0};
    static std::atomic<bool> cached_val{true};
    const u64 ep = bb_env_cache_epoch();
    if (cached_epoch.load(std::memory_order_relaxed) != ep) {
        const bool val = !bb_env_off("BB_GAME_VK_MIRROR_CACHE");
        cached_val.store(val, std::memory_order_relaxed);
        cached_epoch.store(ep, std::memory_order_release);
        return val;
    }
    return cached_val.load(std::memory_order_relaxed);
}

[[nodiscard]] bool MirrorCacheExtEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_MIRROR_CACHE_EXT");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

struct MirrorResolveCacheEntry {
    const BbLayer::GpuMemory* memory = nullptr;
    u64 valid_version = 0;
    u64 mirror_tick_version = 0;
    u64 verified_start = 0;
    u64 verified_end = 0;
    u64 mirror_base = 0;
    vk::Buffer buffer{};
    bool is_miss = false;
};

struct MirrorResolveThreadCache {
    static constexpr size_t kSlots = 256;
    MirrorResolveCacheEntry mru{};
    std::array<MirrorResolveCacheEntry, kSlots> slots{};
};

MirrorResolveThreadCache& GetMirrorResolveCache() noexcept {
    static thread_local std::unique_ptr<MirrorResolveThreadCache> tls_cache;
    if (!tls_cache) {
        tls_cache = std::make_unique<MirrorResolveThreadCache>();
    }
    return *tls_cache;
}

} // namespace

/// Resolves `[va, va + size)` to a valid GpuMemory VRAM mirror buffer if the entire range is
/// covered by a single mirror and all spanned blocks are valid. Uses a single shared_lock lookup
/// and a per-thread cache for settled mirrors (and negative misses when BB_MIRROR_CACHE_EXT=1)
/// keyed on `ValidVersion()`.
bool TryResolveMirrorBufferFrom(const BbLayer::GpuMemory* memory, u64 va, u64 size,
                                vk::Buffer& out_buffer, vk::DeviceSize& out_offset,
                                u64& out_valid_version,
                                bool allow_unsettled) noexcept {
    if (memory == nullptr || va == 0 || size == 0 || size > ~u64{0} - va) {
        return false;
    }
    const u64 cur_ver = memory->ValidVersion();
    const u64 cur_tick_ver = memory->MirrorTickVersion();
    const bool use_cache = MirrorCacheEnabled();
    const bool ext_cache = use_cache && MirrorCacheExtEnabled();
    const bool hotpath_opt = GameVkHotpathOptEnabled();
    const size_t slot_mask = ext_cache ? (MirrorResolveThreadCache::kSlots - 1u) : 15u;
    const size_t slot_idx =
        hotpath_opt ? static_cast<size_t>(((va >> 16) ^ (va >> 24)) & slot_mask)
                    : static_cast<size_t>(((va >> 12) ^ (va >> 20)) & slot_mask);
    if (use_cache) {
        auto& cache = GetMirrorResolveCache();
        if (hotpath_opt) {
            const auto& m = cache.mru;
            if (m.memory == memory && m.valid_version == cur_ver &&
                va >= m.verified_start && va + size <= m.verified_end) {
                if (ext_cache && m.is_miss) {
                    return false;
                }
                if (!m.is_miss && m.mirror_tick_version == cur_tick_ver && m.buffer) {
                    out_buffer = m.buffer;
                    out_offset = va - m.mirror_base;
                    out_valid_version = cur_ver;
                    return true;
                }
            }
        }
        const auto& e = cache.slots[slot_idx];
        if (e.memory == memory && e.valid_version == cur_ver &&
            va >= e.verified_start && va + size <= e.verified_end) {
            if (ext_cache && e.is_miss) {
                if (hotpath_opt) {
                    cache.mru = e;
                }
                return false;
            }
            if (!e.is_miss && e.mirror_tick_version == cur_tick_ver && e.buffer) {
                if (hotpath_opt) {
                    cache.mru = e;
                }
                out_buffer = e.buffer;
                out_offset = va - e.mirror_base;
                out_valid_version = cur_ver;
                return true;
            }
        }
    }
    BbLayer::MemorySource mirror{};
    u64 valid_version = 0;
    u64 miss_start = va;
    u64 miss_end = va + size;
    const bool found =
        hotpath_opt
            ? memory->ResolveValidMirrorOrMissRange(va, size, mirror, valid_version, miss_start,
                                                    miss_end)
            : memory->ResolveValidMirror(va, size, mirror, valid_version);
    if (!found) {
        if (ext_cache && memory->ValidVersion() == cur_ver &&
            (!hotpath_opt || valid_version == cur_ver)) {
            auto& cache = GetMirrorResolveCache();
            auto& e = cache.slots[slot_idx];
            e.memory = memory;
            e.valid_version = cur_ver;
            e.mirror_tick_version = cur_tick_ver;
            e.verified_start = miss_start;
            e.verified_end = miss_end;
            e.mirror_base = 0;
            e.buffer = VK_NULL_HANDLE;
            e.is_miss = true;
            if (hotpath_opt) {
                cache.mru = e;
            }
        }
        return false;
    }
    const bool settled =
        mirror.ready_tick == 0 || (g_scheduler != nullptr && g_scheduler->IsFree(mirror.ready_tick));
    if (!allow_unsettled && !settled) {
        return false;
    }
    out_buffer = vk::Buffer(mirror.buffer);
    out_offset = va - mirror.base;
    out_valid_version = valid_version;
    if (use_cache && (mirror.ready_tick == 0 || (ext_cache && settled))) {
        const u32 block_shift = memory->BlockShift();
        const u64 first_block = va >> block_shift;
        const u64 end_block = ((va + size - 1) >> block_shift) + 1;
        auto& cache = GetMirrorResolveCache();
        auto& e = cache.slots[slot_idx];
        e.memory = memory;
        e.valid_version = valid_version;
        e.mirror_tick_version = memory->MirrorTickVersion();
        e.verified_start = std::max(mirror.base, first_block << block_shift);
        e.verified_end = std::min(mirror.base + mirror.size, end_block << block_shift);
        e.mirror_base = mirror.base;
        e.buffer = out_buffer;
        e.is_miss = false;
        if (hotpath_opt) {
            cache.mru = e;
        }
    }
    return true;
}

bool TryResolveMirrorBuffer(u64 va, u64 size, vk::Buffer& out_buffer, vk::DeviceSize& out_offset,
                            u64& out_valid_version, bool allow_unsettled) noexcept {
    return TryResolveMirrorBufferFrom(g_gpu_memory, va, size, out_buffer, out_offset,
                                      out_valid_version, allow_unsettled);
}

bool ResolveIndex(const Gcn::Regs& regs, BbCp::Op /*op*/, u32 index_offset,
                  IndexSource& out, u32 override_count) noexcept {
    if (g_gpu_memory == nullptr) {
        return false;
    }
    IndexRange range{};
    if (!ResolveIndexRange(regs, index_offset, range, override_count)) {
        return false;
    }
    const bool gpu_ib = GpuVbIbEnabled() && IsGpuWrittenIbRange(range.base, range.byte_size);
    const bool read_ib_mirrors = !gpu_ib && ReadIbMirrorsEnabled();
    if (gpu_ib || read_ib_mirrors) {
        static const bool safe_promote = !bb_env_off("BB_DGPU_SAFE_PROMOTE");
        vk::Buffer mirror_buf{};
        vk::DeviceSize mirror_off = 0;
        u64 valid_version = 0;
        if (TryResolveMirrorBuffer(range.base, range.byte_size, mirror_buf, mirror_off,
                                   valid_version, gpu_ib || !safe_promote)) {
            out.buffer = mirror_buf;
            out.offset = mirror_off;
            out.type = range.index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
            out.count = range.count;
            out.first_index = 0;
            out.va = range.base;
            out.byte_size = range.byte_size;
            out.is_mirror = true;
            out.needs_barrier = gpu_ib;
            out.valid_version = valid_version;
            return true;
        }
    }
    BbLayer::InPlaceBinding binding{};
    if (!g_gpu_memory->ResolveInPlaceNoPopulate(range.base, range.byte_size, binding)) {
        return false;
    }
    if (read_ib_mirrors && g_buffer_cache != nullptr) {
        g_buffer_cache->QueueD1ReadPromotion(range.base, range.byte_size);
    }
    // A read-only mirror keeps the identical bytes in guest RAM, so the in-place binding stays
    // valid; a GPU write into the index range is checked by the executor (HasGpuWrittenInRange)
    // before the span's in-place binding is used. Such a draw stays inline.
    out.buffer = vk::Buffer(binding.buffer);
    out.offset = binding.offset;
    out.type = range.index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    out.count = range.count;
    out.first_index = 0;
    out.va = range.base;
    out.byte_size = range.byte_size;
    out.is_mirror = false;
    out.needs_barrier = false;
    out.valid_version = 0;
    return static_cast<bool>(out.buffer);
}

/// BB_GAME_VK_DIRECT_PREP_REUSE: a repeated index draw (same range, no source or mirror change)
/// reuses the previous in-place binding instead of translating and searching the source list
/// again. The answer carries the versions it was derived under, exactly like InPlaceBinding.
bool ResolveIndexCached(GameThreadCtx& ctx, const Gcn::Regs& regs, BbCp::Op op,
                        u32 index_offset, IndexSource& out, u32 override_count) noexcept {
    if (!PrepReuseEnabled() || g_gpu_memory == nullptr) {
        return ResolveIndex(regs, op, index_offset, out, override_count);
    }
    IndexRange range{};
    if (!ResolveIndexRange(regs, index_offset, range, override_count)) {
        return false;
    }
    const bool vbib_fast = VbIbFastEnabled();
    if (GpuVbIbEnabled() && (!vbib_fast || (g_gpu_ib_table.Version() & 1ull) != 0) &&
        IsGpuWrittenIbRange(range.base, range.byte_size)) {
        return ResolveIndex(regs, op, index_offset, out, override_count);
    }
    GameThreadCtx::IndexCache& cache = ctx.index_cache;
    const u64 source_version = g_gpu_memory->SourceVersion();
    const u64 valid_version = g_gpu_memory->ValidVersion();
    // The type is part of the key: 16-bit indices with twice the count and 32-bit indices with
    // half the count name the same base and byte size, and only the type (and count) tell them
    // apart. With equal type and byte size the count follows.
    const vk::IndexType range_type =
        range.index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    const bool cover_on = IbCoverCacheEnabled();
    if (cache.buffer && cache.type == range_type && cache.source_version == source_version &&
        cache.valid_version == valid_version) {
        if (cache.va == range.base && cache.size == range.byte_size) {
            out.buffer = cache.buffer;
            out.offset = cache.offset;
            out.type = cache.type;
            out.count = range.count;
            out.first_index = 0;
            out.va = range.base;
            out.byte_size = range.byte_size;
            out.is_mirror = cache.is_mirror;
            out.needs_barrier = false;
            out.valid_version = cache.is_mirror ? valid_version : 0;
            return true;
        }
        const u64 range_end = range.base + range.byte_size;
        if (cover_on && range.base >= cache.cover_va && range_end <= cache.cover_end) {
            out.buffer = cache.buffer;
            out.offset = cache.cover_offset + (range.base - cache.cover_va);
            out.type = cache.type;
            out.count = range.count;
            out.first_index = 0;
            out.va = range.base;
            out.byte_size = range.byte_size;
            out.is_mirror = cache.is_mirror;
            out.needs_barrier = false;
            out.valid_version = cache.is_mirror ? valid_version : 0;
            return true;
        }
    }
    if (!ResolveIndex(regs, op, index_offset, out, override_count)) {
        return false;
    }
    if (!out.needs_barrier && (!out.is_mirror || out.valid_version == valid_version)) {
        const u64 out_end = out.va + out.byte_size;
        bool grew_cover = false;
        if (cover_on && cache.buffer == out.buffer && cache.source_version == source_version &&
            cache.valid_version == valid_version && cache.cover_end > cache.cover_va &&
            out.va <= cache.cover_end && out_end >= cache.cover_va &&
            (out.offset - out.va) == (cache.cover_offset - cache.cover_va)) {
            if (out.va < cache.cover_va) {
                cache.cover_va = out.va;
                cache.cover_offset = out.offset;
            }
            if (out_end > cache.cover_end) {
                cache.cover_end = out_end;
            }
            grew_cover = true;
        }
        if (!grew_cover) {
            cache.cover_va = out.va;
            cache.cover_end = out_end;
            cache.cover_offset = out.offset;
            // Probe the full bounded IB range once when VGT_DMA_MAX_SIZE describes a larger
            // backing IB so subsequent sub-mesh draws hit in O(1).
            if (cover_on) {
                const u64 ib_base = regs.index_base_address.Address<u64>();
                const u64 max_bytes = u64(regs.max_index_size) * range.size;
                constexpr u64 kMaxCoverProbeBytes = 16ull << 20;
                if (ib_base != 0 && max_bytes > out.byte_size && max_bytes <= kMaxCoverProbeBytes &&
                    ib_base <= out.va && out_end <= ib_base + max_bytes) {
                    BbLayer::InPlaceBinding cover_binding{};
                    if (g_gpu_memory->ResolveInPlaceNoPopulate(ib_base, max_bytes, cover_binding) &&
                        vk::Buffer(cover_binding.buffer) == out.buffer &&
                        (cover_binding.offset - ib_base) == (out.offset - out.va)) {
                        cache.cover_va = ib_base;
                        cache.cover_end = ib_base + max_bytes;
                        cache.cover_offset = cover_binding.offset;
                    }
                }
            }
        }
        cache.va = out.va;
        cache.size = out.byte_size;
        cache.source_version = source_version;
        cache.valid_version = valid_version;
        cache.offset = out.offset;
        cache.buffer = out.buffer;
        cache.type = out.type;
        cache.is_mirror = out.is_mirror;
    }
    return true;
}

/// BB_GAME_VK_DIRECT_REPORT: remembers the distinct (vs, ps) pairs a no_candidate reject named,
/// so the report can print the hot pairs from the level instead of the boot budget's samples.
/// Open-addressed with a bounded probe; a full table drops the new pair (counters only).

u64 WitnessMix(u64 hash, u64 value) noexcept {
    hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
    hash *= 0xFF51AFD7ED558CCDull;
    hash ^= hash >> 32;
    return hash;
}

/// The V# word 3 a fetch attribute reads from `ud`: the table pointer in the attribute's SGPR
/// pair, the V# at its dword offset, then the instruction's typed-format override, exactly as
/// VertexAttribute::GetSharp builds it. Only word 3 (dst_sel/num_format/data_format/type) names
/// the format; the base address and stride are per-draw data the module reads at run time.
bool WitnessFetchSharp(const WitnessAttribute& attr, std::span<const u32> ud,
                       Gcn::Buffer& out_sharp) noexcept {
    if (u32(attr.sgpr_base) + 1 >= ud.size()) {
        return false;
    }
    const u64 table = (u64(ud[attr.sgpr_base]) | (u64(ud[u32(attr.sgpr_base) + 1]) << 32)) &
                      kFetchAddressMask;
    std::array<u32, 4> words{};
    if (table != 0) {
        V2BindTables::Snapshot(table + u64(attr.dword_offset) * 4, 16, words);
    }
    std::memcpy(&out_sharp, words.data(), sizeof(out_sharp));
    out_sharp.base_address += attr.inst_offset;
    if (attr.data_format != 0) {
        out_sharp.data_format = attr.data_format;
        out_sharp.num_format = attr.num_format;
    }
    return true;
}

bool WitnessFetchWord3(const WitnessAttribute& attr, std::span<const u32> ud,
                       u32& word3) noexcept {
    Gcn::Buffer sharp;
    if (!WitnessFetchSharp(attr, ud, sharp)) {
        return false;
    }
    std::memcpy(&word3, reinterpret_cast<const u8*>(&sharp) + 12, sizeof(word3));
    return true;
}


bool ResolveHwVertexBuffers(
    HwVbCache& vb_cache, const PublishedPipeline& pub, const Gcn::Regs& effective,
    const DynamicDeviceCaps& caps, HwVertexInputDesc& out_vi,
    std::array<vk::Buffer, kMaxHwVertexAttributes>& out_buffers,
    std::array<vk::DeviceSize, kMaxHwVertexAttributes>& out_offsets,
    std::array<vk::DeviceSize, kMaxHwVertexAttributes>& out_sizes, u64& out_source_version,
    bool vbib_fast, std::span<const u32> pre_vs_ud,
    std::array<VbMergedRange, kMaxHwVertexAttributes>* out_merged_ranges,
    u32* out_merged_count) noexcept {
    out_source_version = 0;
    if (out_merged_count != nullptr) {
        *out_merged_count = 0;
    }
    const u32 count = u32(pub.fetch_attributes.size());
    if (count > kMaxHwVertexAttributes) {
        return false;
    }
    std::array<Gcn::Buffer, kMaxHwVertexAttributes> sharps{};
    std::span<const u32> vs_ud = pre_vs_ud;
    if (!vbib_fast) {
        const StagePrograms progs = ResolveStagePrograms(effective);
        vs_ud = progs.vertex_prog != nullptr ? std::span<const u32>{progs.vertex_prog->user_data}
                                             : std::span<const u32>{};
    }
    for (u32 i = 0; i < count; ++i) {
        if (!WitnessFetchSharp(pub.fetch_attributes[i], vs_ud, sharps[i])) {
            return false;
        }
    }
    const bool vb_desc_cache = VbDescCacheEnabled();
    const u64 cur_source_version = g_gpu_memory != nullptr ? g_gpu_memory->SourceVersion() : 0;
    if (vb_desc_cache && count > 0 && vb_cache.last_resolved.valid &&
        vb_cache.last_resolved.pub == &pub && vb_cache.last_resolved.count == count &&
        vb_cache.last_resolved.step_rate_0 == effective.vgt_instance_step_rate_0 &&
        vb_cache.last_resolved.step_rate_1 == effective.vgt_instance_step_rate_1 &&
        vb_cache.last_resolved.source_version == cur_source_version &&
        std::memcmp(vb_cache.last_resolved.sharps.data(), sharps.data(),
                    count * sizeof(Gcn::Buffer)) == 0) {
        out_vi = vb_cache.last_resolved.vi;
        out_source_version = cur_source_version;
        for (u32 i = 0; i < count; ++i) {
            out_buffers[i] = vb_cache.last_resolved.buffers[i];
            out_offsets[i] = vb_cache.last_resolved.offsets[i];
            out_sizes[i] = vb_cache.last_resolved.sizes[i];
        }
        if (out_merged_ranges != nullptr && out_merged_count != nullptr) {
            *out_merged_count = vb_cache.last_resolved.merged_count;
            for (u32 m = 0; m < vb_cache.last_resolved.merged_count; ++m) {
                (*out_merged_ranges)[m] = vb_cache.last_resolved.merged_ranges[m];
            }
        }
        return true;
    }
    if (!BuildHwVertexInput(pub.fetch_attributes, {sharps.data(), count},
                            effective.vgt_instance_step_rate_0,
                            effective.vgt_instance_step_rate_1, caps.max_vertex_stride, out_vi)) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    if (g_gpu_memory == nullptr) {
        for (u32 i = 0; i < count; ++i) {
            if (out_vi.vas[i] != 0) {
                return false;
            }
            out_buffers[i] = VK_NULL_HANDLE;
            out_offsets[i] = 0;
            out_sizes[i] = 0;
        }
        return true;
    }
    struct Range {
        u64 begin = 0;
        u64 end = 0;
        u32 members = 0;
        BbLayer::InPlaceBinding binding{};
        bool resolved = false;
    };
    std::array<Range, kMaxHwVertexAttributes> ranges{};
    u32 range_count = 0;
    for (u32 i = 0; i < count; ++i) {
        if (out_vi.vas[i] == 0 || out_vi.sizes[i] == 0) {
            out_buffers[i] = VK_NULL_HANDLE;
            out_offsets[i] = 0;
            out_sizes[i] = 0;
            continue;
        }
        const u64 va = out_vi.vas[i];
        const u64 end = va + out_vi.sizes[i];
        if (vbib_fast && range_count == 1 && ranges[0].begin == va && ranges[0].end == end) {
            ++ranges[0].members;
            continue;
        }
        ranges[range_count++] = Range{
            .begin = va,
            .end = end,
            .members = 1,
        };
    }
    if (range_count == 0) {
        return true;
    }
    u32 merged_count = 0;
    if (vbib_fast && range_count == 1) {
        merged_count = 1;
    } else {
        std::sort(ranges.begin(), ranges.begin() + range_count,
                  [](const Range& a, const Range& b) { return a.begin < b.begin; });
        for (u32 i = 0; i < range_count; ++i) {
            if (merged_count == 0 || ranges[merged_count - 1].end < ranges[i].begin) {
                ranges[merged_count++] = ranges[i];
            } else {
                ranges[merged_count - 1].end =
                    std::max(ranges[merged_count - 1].end, ranges[i].end);
                ranges[merged_count - 1].members += ranges[i].members;
            }
        }
    }
    if (out_merged_ranges != nullptr && out_merged_count != nullptr) {
        *out_merged_count = merged_count;
        for (u32 m = 0; m < merged_count; ++m) {
            (*out_merged_ranges)[m] = {ranges[m].begin, ranges[m].end};
        }
    }
    const u64 source_version = g_gpu_memory->SourceVersion();
    out_source_version = source_version;
    bool need_individual = false;
    for (u32 m = 0; m < merged_count; ++m) {
        const u64 range_size = ranges[m].end - ranges[m].begin;
        vk::Buffer cached_buf{};
        u64 cached_off = 0;
        if (vb_cache.Lookup(ranges[m].begin, range_size, source_version, cached_buf, cached_off)) {
            ranges[m].binding.buffer = cached_buf;
            ranges[m].binding.offset = cached_off;
            ranges[m].resolved = true;
            continue;
        }
        ranges[m].resolved = g_gpu_memory->ResolveInPlaceNoPopulate(ranges[m].begin, range_size,
                                                                    ranges[m].binding);
        if (ranges[m].resolved) {
            if (g_gpu_memory->SourceVersion() == source_version) {
                vb_cache.Insert(ranges[m].begin, range_size, source_version,
                                vk::Buffer(ranges[m].binding.buffer), ranges[m].binding.offset);
            }
        } else {
            if (ranges[m].members == 1) {
                return false;
            }
            need_individual = true;
        }
    }
    for (u32 i = 0; i < count; ++i) {
        const u64 va = out_vi.vas[i];
        const u64 size = out_vi.sizes[i];
        if (va == 0 || size == 0) {
            continue;
        }
        bool bound = false;
        for (u32 m = 0; m < merged_count; ++m) {
            if (ranges[m].resolved && va >= ranges[m].begin && va + size <= ranges[m].end) {
                out_buffers[i] = vk::Buffer(ranges[m].binding.buffer);
                out_offsets[i] = ranges[m].binding.offset + (va - ranges[m].begin);
                out_sizes[i] = size;
                bound = true;
                break;
            }
        }
        if (!bound) {
            if (!need_individual) {
                return false;
            }
            vk::Buffer cached_buf{};
            u64 cached_off = 0;
            if (vb_cache.Lookup(va, size, source_version, cached_buf, cached_off)) {
                out_buffers[i] = cached_buf;
                out_offsets[i] = cached_off;
                out_sizes[i] = size;
            } else {
                BbLayer::InPlaceBinding binding{};
                if (!g_gpu_memory->ResolveInPlaceNoPopulate(va, size, binding) ||
                    binding.buffer == VK_NULL_HANDLE) {
                    return false;
                }
                if (g_gpu_memory->SourceVersion() == source_version) {
                    vb_cache.Insert(va, size, source_version, vk::Buffer(binding.buffer),
                                    binding.offset);
                }
                out_buffers[i] = vk::Buffer(binding.buffer);
                out_offsets[i] = binding.offset;
                out_sizes[i] = size;
            }
        }
        if (!out_buffers[i]) {
            return false;
        }
    }
    if (vb_desc_cache && g_gpu_memory != nullptr &&
        g_gpu_memory->SourceVersion() == source_version) {
        auto& lr = vb_cache.last_resolved;
        lr.pub = &pub;
        lr.count = count;
        lr.step_rate_0 = effective.vgt_instance_step_rate_0;
        lr.step_rate_1 = effective.vgt_instance_step_rate_1;
        lr.source_version = source_version;
        std::memcpy(lr.sharps.data(), sharps.data(), count * sizeof(Gcn::Buffer));
        lr.vi = out_vi;
        for (u32 i = 0; i < count; ++i) {
            lr.buffers[i] = out_buffers[i];
            lr.offsets[i] = out_offsets[i];
            lr.sizes[i] = out_sizes[i];
        }
        lr.merged_count = merged_count;
        for (u32 m = 0; m < merged_count; ++m) {
            lr.merged_ranges[m] = {ranges[m].begin, ranges[m].end};
        }
        lr.valid = true;
    }
    return true;
}

u64 HashHwVertexInput(const HwVertexInputDesc& desc) noexcept {
    u64 h = WitnessMix(0x485756494E505554ull, desc.count); // "HWVINPUT"
    for (u32 i = 0; i < desc.count; ++i) {
        const auto& b = desc.bindings[i];
        const auto& a = desc.attrs[i];
        h = WitnessMix(h, u64(b.binding) | (u64(b.stride) << 8) | (u64(b.inputRate) << 40));
        h = WitnessMix(h, u64(b.divisor) | (u64(a.location) << 32) | (u64(a.binding) << 40) |
                              (u64(a.format) << 48));
        h = WitnessMix(h, a.offset);
    }
    return h;
}

/// Word 3 of one plan V# as the draw's own user data resolves it. A table V# is read through the
/// guest page table (V2BindTables::Resolve, the binder's read); false when it cannot be read, so
/// the draw is not recorded rather than recorded against a witness the draw does not share.
bool WitnessBufferWord3(const WitnessBuffer& buffer, std::span<const u32> ud,
                        u32& word3) noexcept {
    ShaderV2::DescriptorBinding binding{};
    binding.kind = ShaderV2::DescriptorKind(buffer.kind);
    binding.dwords = buffer.dwords;
    binding.usage = buffer.usage;
    binding.table_mask = buffer.table_mask;
    binding.source = buffer.source;
    binding.table_offset = buffer.table_offset;
    binding.immediate = buffer.immediate;
    std::array<u32, 8> dwords{};
    if (!V2BindTables::Resolve(binding, ud, dwords)) {
        return false;
    }
    word3 = dwords[3];
    return true;
}

/// How D1 may record a motion-vector draw. `Static`: the mip/POS0 history the ordinary path
/// prepares for this draw is the constant slot (`motion_param` 0): no Skeleton V# and no
/// per-instance world matrix. `Dynamic`: a bone palette or an instanced matrix feed the draw's
/// history slot, so the secondary would need the per-draw motion parameter; the draw falls back
/// to the ordinary path. `Unknown`: a plan V# could not be read.

MotionClass ClassifyMotion(const ProgramWitness& witness, std::span<const u32> ud,
                           u32 instances) noexcept {
    // BB_OBJECT_MOTION_ALL=1: the old broad selection clears `gated` for every draw, so the
    // ordinary path asks PrepareDraw/PrepareInstancedDraw for a history slot even without a
    // palette. D1 cannot name that parameter here: keep every draw on the ordinary path.
    static const bool all_motion = bb_env_on("BB_OBJECT_MOTION_ALL");
    if (all_motion) {
        return MotionClass::Dynamic;
    }
    bool wanted = false;
    for (const WitnessBuffer& buffer : witness.storage_buffers) {
        ShaderV2::DescriptorBinding binding{};
        binding.kind = ShaderV2::DescriptorKind(buffer.kind);
        binding.dwords = buffer.dwords;
        binding.usage = buffer.usage;
        binding.table_mask = buffer.table_mask;
        binding.source = buffer.source;
        binding.table_offset = buffer.table_offset;
        binding.immediate = buffer.immediate;
        std::array<u32, 8> dwords{};
        if (!V2BindTables::Resolve(binding, ud, dwords)) {
            return MotionClass::Unknown;
        }
        Gcn::Buffer sharp{};
        std::memcpy(&sharp, dwords.data(), sizeof(sharp));
        if (!sharp.Valid() || sharp.GetStride() != 16) {
            continue;
        }
        const Motion::BufferRole role = Motion::ClassifyBuffer(sharp.GetSize());
        if (role == Motion::BufferRole::Other) {
            continue;
        }
        if (role == Motion::BufferRole::Skeleton) {
            return MotionClass::Dynamic;
        }
        wanted = true;
    }
    if (!wanted) {
        return MotionClass::Plain;
    }
    if (instances > 1 && witness.motion_instance_matrix) {
        return MotionClass::Dynamic;
    }
    return MotionClass::Static;
}


bool ComputeStageResourceWitness(const ProgramWitness& witness, std::span<const u32> ud,
                                 ResCache* res_cache, bool use_expected_spec,
                                 u64& hash) noexcept {
    const ResCache::Epoch res_epoch =
        res_cache != nullptr ? CaptureResEpoch() : ResCache::Epoch{};
    for (const WitnessResource& resource : witness.ready_resources) {
        std::array<u32, 8> dwords{};
        if (!WitnessResourceWords(resource, ud, dwords)) {
            return false;
        }
        if (resource.kind == u8(ShaderV2::DescriptorKind::SampledImage)) {
            ResCache::ImageKey cache_key{dwords, 0, resource.usage, 0, resource.force_degamma};
            if (res_cache != nullptr) {
                u32 cached_spec = 0;
                u8 cached_kind = 0;
                bool cached_null = false;
                if (res_cache->LookupImageSpec(cache_key, res_epoch, cached_spec, cached_kind,
                                               cached_null)) {
                    const u64 val = cached_null
                                        ? 0x4E554C4C00000000ull
                                        : (use_expected_spec
                                               ? (u64(resource.expected_spec_key) |
                                                  (u64(resource.bindless_kind) << 32))
                                               : (u64(cached_spec) | (u64(cached_kind) << 32)));
                    hash = WitnessMix(hash, val);
                    continue;
                }
            }
            const BbResources::ReadyValues::ImageLookup lookup =
                BbResources::ReadyValues::LookupImage(dwords, resource.usage,
                                                      resource.force_degamma);
            if (!lookup.value.matched) {
                return false;
            }
            if (lookup.value.is_null) {
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch, 0, 0, 0, true);
                }
                hash = WitnessMix(hash, 0x4E554C4C00000000ull);
                continue;
            }
            if (res_cache != nullptr && lookup.memo_valid &&
                (lookup.value.memo.status ==
                     BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                cache_key.spec_key = lookup.value.spec_key;
                cache_key.bindless_kind = lookup.value.bindless_kind;
                res_cache->StoreImage(cache_key, res_epoch, lookup.value.memo.image_tag,
                                      lookup.value.memo.image_gen,
                                      lookup.value.memo.required_seq, false);
            }
            const u32 spec = use_expected_spec ? resource.expected_spec_key : lookup.value.spec_key;
            const u8 kind =
                use_expected_spec ? resource.bindless_kind : lookup.value.bindless_kind;
            hash = WitnessMix(hash, u64(spec) | (u64(kind) << 32));
        } else if (resource.kind == u8(ShaderV2::DescriptorKind::Sampler)) {
            const std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
            ResCache::SamplerKey cache_key{raw4, 0, resource.sampler_edits, resource.usage,
                                           resource.apply_scene_mip_bias};
            if (res_cache != nullptr) {
                u32 cached_spec = 0;
                if (res_cache->LookupSamplerSpec(cache_key, res_epoch, cached_spec)) {
                    const u32 spec = use_expected_spec ? resource.expected_spec_key : cached_spec;
                    hash = WitnessMix(hash, u64(spec) | (u64(resource.sampler_edits) << 32));
                    continue;
                }
            }
            const BbResources::ReadyValues::SamplerLookup lookup =
                BbResources::ReadyValues::LookupSampler(raw4, resource.usage,
                                                        resource.sampler_edits,
                                                        resource.apply_scene_mip_bias);
            if (!lookup.value.matched) {
                return false;
            }
            if (res_cache != nullptr && resource.sampler_edits == 0 && lookup.memo_valid &&
                (lookup.value.memo.status ==
                     BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                cache_key.spec_key = lookup.value.spec_key;
                res_cache->StoreSampler(cache_key, res_epoch, lookup.value.memo.required_seq);
            }
            const u32 spec = use_expected_spec ? resource.expected_spec_key : lookup.value.spec_key;
            hash = WitnessMix(hash, u64(spec) | (u64(resource.sampler_edits) << 32));
        }
    }
    return true;
}

bool ComputeDrawWitness(u64 fetch_spec_hash, std::span<const WitnessAttribute> fetch_attrs,
                        const ProgramWitness& vs_witness, const ProgramWitness* ps_witness,
                        const ProgramWitness* hs_witness, const ProgramWitness* ds_witness,
                        const ProgramWitness* gs_witness, std::span<const u32> vs_ud,
                        std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                        std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                        ResCache* res_cache, u64& out, bool use_expected_spec) noexcept {
    u64 hash = WitnessMix(0x5749544E45535331ull, fetch_spec_hash); // "WITNESS1"
    for (const WitnessAttribute& attr : fetch_attrs) {
        u32 word3 = 0;
        if (!WitnessFetchWord3(attr, vs_ud, word3)) {
            return false;
        }
        hash = WitnessMix(hash, word3);
    }
    const auto hash_stage = [&](const ProgramWitness* witness, std::span<const u32> ud) -> bool {
        if (witness == nullptr) {
            return true;
        }
        for (const WitnessBuffer& buffer : witness->formatted_buffers) {
            u32 word3 = 0;
            if (!WitnessBufferWord3(buffer, ud, word3)) {
                return false;
            }
            hash = WitnessMix(hash, word3);
        }
        return true;
    };
    if (!hash_stage(&vs_witness, vs_ud) || !hash_stage(ps_witness, ps_ud) ||
        !hash_stage(hs_witness, hs_ud) || !hash_stage(ds_witness, ds_ud) ||
        !hash_stage(gs_witness, gs_ud)) {
        return false;
    }
    if (WitnessKeyEnabled()) {
        const auto res_stage = [&](const ProgramWitness* witness,
                                   std::span<const u32> ud) -> bool {
            if (witness == nullptr) {
                return true;
            }
            return ComputeStageResourceWitness(*witness, ud, res_cache, use_expected_spec, hash);
        };
        if (!res_stage(&vs_witness, vs_ud) || !res_stage(ps_witness, ps_ud) ||
            !res_stage(hs_witness, hs_ud) || !res_stage(ds_witness, ds_ud) ||
            !res_stage(gs_witness, gs_ud)) {
            return false;
        }
    }
    out = hash;
    return true;
}

/// The witness of one draw against its entry: the fetch shader's static layout plus every
/// format-bearing V# word 3, in the entry's publication order.
bool DrawWitness(const PublishedPipeline& entry, const ProgramWitness& vs_witness,
                 const ProgramWitness* ps_witness, const ProgramWitness* hs_witness,
                 const ProgramWitness* ds_witness, const ProgramWitness* gs_witness,
                 std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                 std::span<const u32> hs_ud, std::span<const u32> ds_ud,
                 std::span<const u32> gs_ud, u64& out) noexcept {
    return ComputeDrawWitness(entry.fetch_spec_hash, entry.fetch_attributes, vs_witness,
                              ps_witness, hs_witness, ds_witness, gs_witness, vs_ud, ps_ud, hs_ud,
                              ds_ud, gs_ud, nullptr, out);
}


bool WitnessResourceWords(const WitnessResource& resource, std::span<const u32> ud,
                          std::array<u32, 8>& dwords) noexcept {
    ShaderV2::DescriptorBinding binding{};
    binding.kind = ShaderV2::DescriptorKind(resource.kind);
    binding.dwords = resource.dwords;
    binding.usage = resource.usage;
    binding.sampler_edits = resource.sampler_edits;
    binding.table_mask = resource.table_mask;
    binding.source = resource.source;
    binding.table_offset = resource.table_offset;
    binding.immediate = resource.immediate;
    return V2BindTables::Resolve(binding, ud, dwords);
}

/// The module's compile-time specialization must name this draw's T#/S# before its secondary can
/// be recorded: otherwise the bound resource is read by code baked for another dimension/format/
/// sample class, and the Ready prep lookup would miss its table entry (NoIndex: null descriptors).
/// A null T# is skipped like the admission scan skips it; a null S# is compared like any other.
ResCache::Epoch CaptureResEpoch() noexcept {
    static const bool surgical_release = !bb_env_off("BB_V2_READY_SURGICAL_RELEASE");
    return ResCache::Epoch{
        .table_epoch = V2Ready::CurrentEpoch(),
        .invalidation_epoch = V2Ready::InvalidationEpoch(),
        .release_epoch =
            surgical_release ? Bindless::TableResetEpoch() : Bindless::ReleaseEpoch(),
    };
}

namespace {
std::atomic<int> g_stage_res_reuse_override{-1};

[[nodiscard]] bool StageResReuseEnabled() noexcept {
    const int ov = g_stage_res_reuse_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    return BB_ENV_CACHED_BOOL("BB_GAME_VK_STAGE_RES_REUSE", true);
}

void ApplyStageHostSlots(const StageResCache::Entry& e, u32 stage_image_base,
                         HostRowIndices& dst) noexcept {
    if (e.has_storage_image) {
        dst.has_storage_image = true;
    }
    if (e.ordinal_overflow) {
        dst.ordinal_overflow = true;
    }
    u32 im = e.host_image_mask;
    while (im != 0u) {
        const u32 ord = u32(std::countr_zero(im));
        im &= im - 1u;
        if (stage_image_base == 8u) {
            if (ord < 8u) {
                dst.images[8u + ord] = e.host_images[ord];
            }
        } else if (ord < 8u) {
            dst.images[ord] = e.host_images[ord];
        } else {
            dst.ps_images_ext[ord - 8u] = e.host_images[ord];
        }
    }
    u32 sm = e.host_sampler_mask;
    while (sm != 0u) {
        const u32 ord = u32(std::countr_zero(sm));
        sm &= sm - 1u;
        if (stage_image_base == 8u) {
            if (ord < 8u) {
                dst.samplers[8u + ord] = e.host_samplers[ord];
            }
        } else if (ord < 8u) {
            dst.samplers[ord] = e.host_samplers[ord];
        } else {
            dst.ps_samplers_ext[ord - 8u] = e.host_samplers[ord];
        }
    }
}

void CaptureStageHostSlots(const HostRowIndices& src, u32 stage_image_base,
                           StageResCache::Entry& dst) noexcept {
    dst.host_image_mask = 0;
    dst.host_sampler_mask = 0;
    dst.has_storage_image = src.has_storage_image;
    dst.ordinal_overflow = src.ordinal_overflow;
    if (stage_image_base == 8u) {
        for (u32 ord = 0; ord < 8u; ++ord) {
            if (src.images[8u + ord] != 0xFFFFu) {
                dst.host_images[ord] = src.images[8u + ord];
                dst.host_image_mask |= u16(1u << ord);
            }
            if (src.samplers[8u + ord] != 0xFFFFu) {
                dst.host_samplers[ord] = src.samplers[8u + ord];
                dst.host_sampler_mask |= u16(1u << ord);
            }
        }
        return;
    }
    for (u32 ord = 0; ord < 8u; ++ord) {
        if (src.images[ord] != 0xFFFFu) {
            dst.host_images[ord] = src.images[ord];
            dst.host_image_mask |= u16(1u << ord);
        }
        if (src.samplers[ord] != 0xFFFFu) {
            dst.host_samplers[ord] = src.samplers[ord];
            dst.host_sampler_mask |= u16(1u << ord);
        }
        if (src.ps_images_ext[ord] != 0xFFFFu) {
            dst.host_images[8u + ord] = src.ps_images_ext[ord];
            dst.host_image_mask |= u16(1u << (8u + ord));
        }
        if (src.ps_samplers_ext[ord] != 0xFFFFu) {
            dst.host_samplers[8u + ord] = src.ps_samplers_ext[ord];
            dst.host_sampler_mask |= u16(1u << (8u + ord));
        }
    }
}

WitnessCheck RegisterStageWithReuse(const ProgramWitness& witness,
                                   std::span<const u32> expected_spec_keys,
                                   std::span<const u32> ud, u64& required_seq, u32& images,
                                   u32& samplers, u64& res_key_hash, ResCache* res_cache,
                                   DrawResTags* out_tags, HostRowIndices* host_indices,
                                   u32 stage_image_base, u32 aux_slot,
                                   const ResCache::Epoch* pre_epoch = nullptr) noexcept {
    if (!StageResReuseEnabled() || res_cache == nullptr || !witness.ready_res_cacheable ||
        aux_slot != ~0u || (stage_image_base != 8u && stage_image_base != 0u) ||
        expected_spec_keys.size() > StageResCache::kMaxSpecKeys) {
        return RegisterOneStageResources(witness, expected_spec_keys, ud, required_seq, images,
                                         samplers, res_key_hash, res_cache, out_tags, host_indices,
                                         stage_image_base, aux_slot);
    }
    if (!res_cache->stage_res_cache) {
        res_cache->stage_res_cache = std::make_unique<StageResCache>();
    }
    StageResCache& src = *res_cache->stage_res_cache;
    const u32 stage_idx = (stage_image_base == 8u) ? 0u : 1u;
    const ResCache::Epoch live_epoch =
        pre_epoch != nullptr ? *pre_epoch : CaptureResEpoch();
    const u16 ud_mask = witness.ready_res_ud_mask;
    const u32 set_idx = StageResCache::SetIndex(&witness, ud_mask, ud, expected_spec_keys);
    auto& set = src.stages[stage_idx][set_idx];
    const bool want_host = host_indices != nullptr;

    for (u32 w = 0; w < StageResCache::kWays; ++w) {
        auto& e = set[w];
        if (!e.valid || e.witness != &witness || e.ud_mask != ud_mask ||
            !(e.epoch == live_epoch) || (want_host && !e.has_host_indices) ||
            !StageResCache::SpecKeysEqual(e.spec_key_count, e.spec_keys, expected_spec_keys) ||
            !DrawResCache::MaskedUdEqual(ud_mask, e.ud_vals, ud)) {
            continue;
        }
        if (!e.res_tags.StillValid()) {
            e.valid = false;
            continue;
        }
        bool stamps_ok = true;
        for (u8 k = 0; k < e.srt_count; ++k) {
            if (!BbMem::ChunkEpoch::StampHolds(e.srt_stamp[k], e.srt_va[k], e.srt_size[k])) {
                stamps_ok = false;
                break;
            }
        }
        if (!stamps_ok) {
            e.valid = false;
            continue;
        }
        e.lru = 1;
        set[1u - w].lru = 0;
        required_seq = std::max(required_seq, e.required_seq);
        images += e.images;
        samplers += e.samplers;
        static const bool gc_fix = !bb_env_off("BB_V2_READY_GC_FIX");
        if (gc_fix) {
            for (u8 i = 0; i < e.res_tags.count; ++i) {
                V2Ready::NoteImageTagUsed(e.res_tags.tags[i]);
            }
        }
        if (out_tags != nullptr) {
            for (u8 i = 0; i < e.res_tags.count; ++i) {
                out_tags->Add(e.res_tags.tags[i], e.res_tags.gens[i]);
            }
        }
        if (host_indices != nullptr) {
            ApplyStageHostSlots(e, stage_image_base, *host_indices);
        }
        return WitnessCheck::Match;
    }

    // Capture external SRT chunk epochs BEFORE reading T#/S# descriptors.
    u8 srt_count = 0;
    std::array<u64, 8> srt_va{};
    std::array<u32, 8> srt_size{};
    std::array<u64, 8> srt_stamp{};
    bool srt_ok = true;
    const u64 addr_mask = kFetchAddressMask;
    for (u8 r = 0; r < witness.ready_res_table_root_count; ++r) {
        const u32 root = witness.ready_res_table_roots[r];
        if (root + 1u >= ud.size() || srt_count >= srt_va.size()) {
            srt_ok = false;
            break;
        }
        const u64 base = (u64(ud[root]) | (u64(ud[root + 1u]) << 32)) & addr_mask;
        if (base == 0) {
            continue;
        }
        const u32 min_off = witness.ready_res_table_min_off[r];
        const u32 end_off = witness.ready_res_table_end_off[r];
        const u32 sz = end_off > min_off ? (end_off - min_off) : 0u;
        if (sz == 0u) {
            continue;
        }
        const u64 va = base + u64(min_off);
        srt_va[srt_count] = va;
        srt_size[srt_count] = sz;
        srt_stamp[srt_count] = BbMem::ChunkEpoch::StampNow(va, sz);
        ++srt_count;
    }

    DrawResTags local_tags{};
    HostRowIndices local_host{};
    u64 local_req_seq = 0;
    u32 local_images = 0;
    u32 local_samplers = 0;
    const WitnessCheck res = RegisterOneStageResources(
        witness, expected_spec_keys, ud, local_req_seq, local_images, local_samplers, res_key_hash,
        res_cache, &local_tags, host_indices != nullptr ? &local_host : nullptr, stage_image_base,
        aux_slot);
    if (res != WitnessCheck::Match) {
        return res;
    }

    required_seq = std::max(required_seq, local_req_seq);
    images += local_images;
    samplers += local_samplers;
    if (out_tags != nullptr) {
        if (local_tags.overflow) {
            out_tags->overflow = true;
        } else {
            for (u8 i = 0; i < local_tags.count; ++i) {
                out_tags->Add(local_tags.tags[i], local_tags.gens[i]);
            }
        }
    }
    if (host_indices != nullptr) {
        if (local_host.has_pending) {
            host_indices->has_pending = true;
        }
        StageResCache::Entry tmp{};
        CaptureStageHostSlots(local_host, stage_image_base, tmp);
        ApplyStageHostSlots(tmp, stage_image_base, *host_indices);
    }

    const bool host_ok = host_indices == nullptr || !local_host.has_pending;
    if (srt_ok && host_ok && !local_tags.overflow) {
        const u32 victim = (!set[0].valid || set[0].lru == 0) ? 0u : 1u;
        auto& dst = set[victim];
        dst.witness = &witness;
        dst.ud_mask = ud_mask;
        u32 m = ud_mask;
        while (m != 0u) {
            const u32 slot = u32(std::countr_zero(m));
            m &= m - 1u;
            dst.ud_vals[slot] = slot < ud.size() ? ud[slot] : 0u;
        }
        dst.spec_key_count = static_cast<u8>(expected_spec_keys.size());
        for (u8 i = 0; i < dst.spec_key_count; ++i) {
            dst.spec_keys[i] = expected_spec_keys[i];
        }
        dst.srt_count = srt_count;
        dst.srt_va = srt_va;
        dst.srt_size = srt_size;
        dst.srt_stamp = srt_stamp;
        dst.epoch = live_epoch;
        dst.res_tags = local_tags;
        if (host_indices != nullptr) {
            CaptureStageHostSlots(local_host, stage_image_base, dst);
            dst.has_host_indices = true;
        } else {
            dst.host_image_mask = 0;
            dst.host_sampler_mask = 0;
            dst.has_storage_image = false;
            dst.ordinal_overflow = false;
            dst.has_host_indices = false;
        }
        dst.required_seq = local_req_seq;
        dst.images = local_images;
        dst.samplers = local_samplers;
        dst.lru = 1;
        set[1u - victim].lru = 0;
        dst.valid = true;
    }
    return WitnessCheck::Match;
}
} // namespace

WitnessCheck CheckOneStageResources(const ProgramWitness& witness,
                                    std::span<const u32> expected_spec_keys,
                                    std::span<const u32> ud,
                                    ResCache* res_cache) noexcept {
    const ResCache::Epoch res_epoch = res_cache != nullptr ? CaptureResEpoch() : ResCache::Epoch{};
    for (std::size_t idx = 0; idx < witness.ready_resources.size(); ++idx) {
        const WitnessResource& resource = witness.ready_resources[idx];
        const u32 expected_spec_key =
            idx < expected_spec_keys.size() ? expected_spec_keys[idx] : resource.expected_spec_key;
        std::array<u32, 8> dwords{};
        if (!WitnessResourceWords(resource, ud, dwords)) {
            return WitnessCheck::Unresolved;
        }
        if (resource.kind == u8(ShaderV2::DescriptorKind::SampledImage)) {
            ResCache::ImageKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {dwords, expected_spec_key, resource.usage,
                             resource.bindless_kind, resource.force_degamma};
                u64 dummy_seq = 0;
                bool dummy_null = false;
                if (res_cache->LookupImage(cache_key, res_epoch, dummy_seq, dummy_null)) {
                    continue;
                }
            }
            const BbResources::ReadyValues::ImageLookup lookup = BbResources::ReadyValues::LookupImage(
                dwords, resource.usage, resource.force_degamma);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            if (lookup.value.is_null) {
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch, 0, 0, 0, true);
                }
                continue;
            }
            if (lookup.value.spec_key != expected_spec_key ||
                lookup.value.bindless_kind != resource.bindless_kind) {
                return WitnessCheck::Mismatch;
            }
            if (res_cache != nullptr && lookup.memo_valid &&
                (lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                res_cache->StoreImage(cache_key, res_epoch,
                                      lookup.value.memo.image_tag, lookup.value.memo.image_gen,
                                      lookup.value.memo.required_seq, false,
                                      lookup.value.memo.table_slot);
            }
        } else if (resource.kind == u8(ShaderV2::DescriptorKind::Sampler)) {
            const std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
            ResCache::SamplerKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {raw4, expected_spec_key, resource.sampler_edits,
                             resource.usage, resource.apply_scene_mip_bias};
                u64 dummy_seq = 0;
                if (res_cache->LookupSampler(cache_key, res_epoch, dummy_seq)) {
                    continue;
                }
            }
            const BbResources::ReadyValues::SamplerLookup lookup =
                BbResources::ReadyValues::LookupSampler(raw4, resource.usage,
                                                        resource.sampler_edits,
                                                        resource.apply_scene_mip_bias);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            if (lookup.value.spec_key != expected_spec_key) {
                return WitnessCheck::Mismatch;
            }
            if (res_cache != nullptr && resource.sampler_edits == 0 && lookup.memo_valid &&
                (lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::PublishedEligible ||
                 lookup.value.memo.status == BbResources::ReadyValues::ValueStatus::Pending)) {
                res_cache->StoreSampler(cache_key, res_epoch,
                                        lookup.value.memo.required_seq,
                                        lookup.value.memo.table_slot);
            }
        }
    }
    return WitnessCheck::Match;
}

bool CheckSceneMipBias(const PublishedPipeline& entry, bool scene_mip_bias_active) noexcept {
    // RecordAllowed's scene-mip-bias rule: a G-buffer Ready draw may only run when the module
    // baked the bias the upscaler is using now (the bias changes the sampled level, so a module
    // compiled for another state reads the wrong mip).
    if (entry.pipeline != nullptr && entry.pipeline->UsesReadyImages() &&
        std::popcount(entry.pipeline->GetGraphicsKey().mrt_mask & 0xffu) >= 5) {
        const bool mismatch =
            scene_mip_bias_active
                ? (!ShaderV2::ReadyMipBiasWanted() ||
                   !entry.pipeline->UsesReadySceneMipBias() ||
                   entry.pipeline->StageHasReadyResources(u32(Shader::SwStage::Vertex)))
                : entry.pipeline->UsesReadySceneMipBias();
        if (mismatch) {
            return false;
        }
    }
    return true;
}

WitnessCheck CheckReadyResources(const PublishedPipeline& entry,
                                 const ProgramWitness& vs_witness,
                                 const ProgramWitness* ps_witness,
                                 const ProgramWitness* hs_witness,
                                 const ProgramWitness* ds_witness,
                                 const ProgramWitness* gs_witness,
                                 std::span<const u32> vs_ud,
                                 std::span<const u32> ps_ud,
                                 std::span<const u32> hs_ud,
                                 std::span<const u32> ds_ud,
                                 std::span<const u32> gs_ud,
                                 bool scene_mip_bias_active,
                                 ResCache* res_cache) noexcept {
    const auto check_stage = [&](const ProgramWitness* witness,
                                 std::span<const u32> expected_spec_keys,
                                 std::span<const u32> ud) -> WitnessCheck {
        if (witness == nullptr) {
            return WitnessCheck::Match;
        }
        return CheckOneStageResources(*witness, expected_spec_keys, ud, res_cache);
    };
    if (const WitnessCheck vs = check_stage(&vs_witness, entry.vs_ready_spec_keys, vs_ud);
        vs != WitnessCheck::Match) {
        return vs;
    }
    if (const WitnessCheck ps = check_stage(ps_witness, entry.ps_ready_spec_keys, ps_ud);
        ps != WitnessCheck::Match) {
        return ps;
    }
    if (const WitnessCheck hs = check_stage(hs_witness, {}, hs_ud); hs != WitnessCheck::Match) {
        return hs;
    }
    if (const WitnessCheck ds = check_stage(ds_witness, {}, ds_ud); ds != WitnessCheck::Match) {
        return ds;
    }
    if (const WitnessCheck gs = check_stage(gs_witness, {}, gs_ud); gs != WitnessCheck::Match) {
        return gs;
    }
    return CheckSceneMipBias(entry, scene_mip_bias_active) ? WitnessCheck::Match
                                                           : WitnessCheck::Mismatch;
}

/// Register the chosen draw's own T#/S# and return the sequence the GPU thread must publish
/// before the secondary runs. The by-value memo answers most draws without the table lock; a miss
/// reads.
WitnessCheck RegisterOneStageResources(const ProgramWitness& witness,
                                       std::span<const u32> expected_spec_keys,
                                       std::span<const u32> ud,
                                       u64& required_seq, u32& images, u32& samplers,
                                       u64& res_key_hash,
                                       ResCache* res_cache,
                                       DrawResTags* out_tags,
                                       HostRowIndices* host_indices,
                                       u32 image_base,
                                       u32 aux_slot) noexcept {
    const auto set_host_slot = [host_indices, image_base, aux_slot](bool is_sampler, u32 ordinal,
                                                                     u16 val) noexcept {
        if (host_indices == nullptr) {
            return;
        }
        if (aux_slot < Shader::AbiV2::ReadyAuxStageCount) {
            const u32 limit = is_sampler ? Shader::AbiV2::ReadyAuxStageSamplers
                                         : Shader::AbiV2::ReadyAuxStageImages;
            if (ordinal < limit) {
                if (is_sampler) {
                    host_indices->aux_samplers[aux_slot][ordinal] = val;
                } else {
                    host_indices->aux_images[aux_slot][ordinal] = val;
                }
            } else {
                host_indices->ordinal_overflow = true;
            }
            return;
        }
        if (ordinal < 8u && image_base + ordinal < 16u) {
            if (is_sampler) {
                host_indices->samplers[image_base + ordinal] = val;
            } else {
                host_indices->images[image_base + ordinal] = val;
            }
        } else if (image_base == 0u && ordinal >= 8u && ordinal < 16u) {
            if (is_sampler) {
                host_indices->ps_samplers_ext[ordinal - 8u] = val;
            } else {
                host_indices->ps_images_ext[ordinal - 8u] = val;
            }
        } else {
            host_indices->ordinal_overflow = true;
        }
    };
    if (host_indices != nullptr && witness.has_storage_image) {
        host_indices->has_storage_image = true;
    }
    const ResCache::Epoch res_epoch = res_cache != nullptr ? CaptureResEpoch() : ResCache::Epoch{};
    for (std::size_t idx = 0; idx < witness.ready_resources.size(); ++idx) {
        const WitnessResource& resource = witness.ready_resources[idx];
        const u32 expected_spec_key =
            idx < expected_spec_keys.size() ? expected_spec_keys[idx] : resource.expected_spec_key;
        std::array<u32, 8> dwords{};
        if (!WitnessResourceWords(resource, ud, dwords)) {
            return WitnessCheck::Unresolved;
        }
        if (resource.kind == u8(ShaderV2::DescriptorKind::SampledImage)) {
            static const bool gc_fix = !bb_env_off("BB_V2_READY_GC_FIX");
            ResCache::ImageKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {dwords, expected_spec_key, resource.usage,
                             resource.bindless_kind, resource.force_degamma};
                u64 cached_seq = 0;
                bool cached_null = false;
                u32 cached_tag = 0;
                u64 cached_gen = 0;
                u16 cached_slot = Shader::AbiV2::ReadyNoIndex;
                if (res_cache->LookupImage(cache_key, res_epoch, cached_seq, cached_null,
                                           &cached_tag,
                                           out_tags != nullptr ? &cached_gen : nullptr,
                                           host_indices != nullptr ? &cached_slot : nullptr) &&
                    (host_indices == nullptr || cached_null ||
                     cached_slot != Shader::AbiV2::ReadyNoIndex)) {
                    if (!cached_null) {
                        if (gc_fix && cached_tag != 0) {
                            V2Ready::NoteImageTagUsed(cached_tag);
                        }
                        if (out_tags != nullptr && cached_tag != 0) {
                            out_tags->Add(cached_tag, cached_gen);
                        }
                        required_seq = std::max(required_seq, cached_seq);
                        ++images;
                        res_key_hash = WitnessMix(res_key_hash,
                                                  u64(expected_spec_key) |
                                                      (u64(resource.bindless_kind) << 32));
                    }
                    if (host_indices != nullptr) {
                        if (!cached_null && cached_slot == Shader::AbiV2::ReadyNoIndex) {
                            host_indices->has_pending = true;
                        }
                        set_host_slot(false, resource.ordinal,
                                      cached_null ? Shader::AbiV2::ReadyNoIndex : cached_slot);
                    }
                    continue;
                }
            }
            const BbResources::ReadyValues::ImageLookup lookup = BbResources::ReadyValues::LookupImage(
                dwords, resource.usage, resource.force_degamma);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            if (lookup.value.is_null) {
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch, 0, 0, 0, true,
                                          Shader::AbiV2::ReadyNoIndex);
                }
                if (host_indices != nullptr) {
                    set_host_slot(false, resource.ordinal, Shader::AbiV2::ReadyNoIndex);
                }
                continue;
            }
            const u32 spec_key = lookup.value.spec_key;
            if (spec_key != expected_spec_key ||
                lookup.value.bindless_kind != resource.bindless_kind) {
                return WitnessCheck::Mismatch;
            }
            if (lookup.memo_valid &&
                lookup.value.memo.status != BbResources::ReadyValues::ValueStatus::Pending &&
                (host_indices == nullptr ||
                 lookup.value.memo.table_slot != Shader::AbiV2::ReadyNoIndex)) {
                const BbResources::ReadyValues::ValueStatus status = lookup.value.memo.status;
                if (status != BbResources::ReadyValues::ValueStatus::PublishedEligible &&
                    status != BbResources::ReadyValues::ValueStatus::Pending) {
                    return WitnessCheck::Mismatch;
                }
                const u16 memo_slot = lookup.value.memo.table_slot;
                if (res_cache != nullptr) {
                    res_cache->StoreImage(cache_key, res_epoch,
                                          lookup.value.memo.image_tag, lookup.value.memo.image_gen,
                                          lookup.value.memo.required_seq, false, memo_slot);
                }
                if (host_indices != nullptr) {
                    if (memo_slot == Shader::AbiV2::ReadyNoIndex) {
                        host_indices->has_pending = true;
                    }
                    set_host_slot(false, resource.ordinal, memo_slot);
                }
                if (gc_fix && lookup.value.memo.image_tag != 0) {
                    V2Ready::NoteImageTagUsed(lookup.value.memo.image_tag);
                }
                if (out_tags != nullptr && lookup.value.memo.image_tag != 0) {
                    out_tags->Add(lookup.value.memo.image_tag, lookup.value.memo.image_gen);
                }
                required_seq = std::max(required_seq, lookup.value.memo.required_seq);
                ++images;
                res_key_hash = WitnessMix(res_key_hash, u64(spec_key) |
                                                          (u64(lookup.value.bindless_kind) << 32));
                continue;
            }
            const BbResources::ReadyValues::ValueEpoch epoch =
                BbResources::ReadyValues::CaptureMemoEpoch();
            const V2Ready::ReadyRegisterResult result =
                V2Ready::PreRegisterImageSlot(dwords, spec_key);
            if (result.status != V2Ready::RegStatus::Pending &&
                result.table_slot != Shader::AbiV2::ReadyNoIndex) {
                BbResources::ReadyValues::MemoFill fill;
                fill.status = result.status == V2Ready::RegStatus::PublishedEligible
                                  ? BbResources::ReadyValues::ValueStatus::PublishedEligible
                              : result.status == V2Ready::RegStatus::ContextUnavailable
                                  ? BbResources::ReadyValues::ValueStatus::ContextUnavailable
                                  : BbResources::ReadyValues::ValueStatus::Missing;
                fill.table_slot = result.table_slot;
                fill.required_seq = result.required_seq;
                fill.image_tag = result.image_tag;
                fill.image_gen = result.image_gen;
                fill.epoch = epoch;
                (void)BbResources::ReadyValues::NoteImageMemo(dwords, resource.usage,
                                                              resource.force_degamma, fill);
            }
            if (result.status != V2Ready::RegStatus::PublishedEligible &&
                result.status != V2Ready::RegStatus::Pending) {
                return WitnessCheck::Mismatch;
            }
            if (res_cache != nullptr) {
                res_cache->StoreImage(cache_key, res_epoch, result.image_tag, result.image_gen,
                                      result.required_seq, false, result.table_slot);
            }
            if (host_indices != nullptr) {
                if (result.table_slot == Shader::AbiV2::ReadyNoIndex) {
                    host_indices->has_pending = true;
                }
                set_host_slot(false, resource.ordinal, result.table_slot);
            }
            if (out_tags != nullptr && result.image_tag != 0) {
                out_tags->Add(result.image_tag, result.image_gen);
            }
            required_seq = std::max(required_seq, result.required_seq);
            ++images;
            res_key_hash = WitnessMix(res_key_hash, u64(spec_key) |
                                                      (u64(lookup.value.bindless_kind) << 32));
        } else if (resource.kind == u8(ShaderV2::DescriptorKind::Sampler)) {
            const std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
            ResCache::SamplerKey cache_key{};
            if (res_cache != nullptr) {
                cache_key = {raw4, expected_spec_key, resource.sampler_edits,
                             resource.usage, resource.apply_scene_mip_bias};
                u64 cached_seq = 0;
                u16 cached_slot = Shader::AbiV2::ReadyNoIndex;
                if (res_cache->LookupSampler(cache_key, res_epoch, cached_seq,
                                             host_indices != nullptr ? &cached_slot : nullptr) &&
                    (host_indices == nullptr || cached_slot != Shader::AbiV2::ReadyNoIndex)) {
                    required_seq = std::max(required_seq, cached_seq);
                    ++samplers;
                    res_key_hash = WitnessMix(res_key_hash,
                                              u64(expected_spec_key) |
                                                  (u64(resource.sampler_edits) << 32));
                    if (host_indices != nullptr) {
                        if (cached_slot == Shader::AbiV2::ReadyNoIndex) {
                            host_indices->has_pending = true;
                        }
                        set_host_slot(true, resource.ordinal, cached_slot);
                    }
                    continue;
                }
            }
            const BbResources::ReadyValues::SamplerLookup lookup =
                BbResources::ReadyValues::LookupSampler(raw4, resource.usage,
                                                        resource.sampler_edits,
                                                        resource.apply_scene_mip_bias);
            if (!lookup.value.matched) {
                return WitnessCheck::Unresolved;
            }
            const u32 spec_key = lookup.value.spec_key;
            if (spec_key != expected_spec_key) {
                return WitnessCheck::Mismatch;
            }
            u64 sampler_req_seq = 0;
            u16 sampler_slot = Shader::AbiV2::ReadyNoIndex;
            bool sampler_published = false;
            if (lookup.memo_valid &&
                lookup.value.memo.status != BbResources::ReadyValues::ValueStatus::Pending &&
                (host_indices == nullptr ||
                 lookup.value.memo.table_slot != Shader::AbiV2::ReadyNoIndex)) {
                const BbResources::ReadyValues::ValueStatus status = lookup.value.memo.status;
                if (status != BbResources::ReadyValues::ValueStatus::PublishedEligible &&
                    status != BbResources::ReadyValues::ValueStatus::Pending) {
                    return WitnessCheck::Mismatch;
                }
                sampler_req_seq = lookup.value.memo.required_seq;
                sampler_slot = lookup.value.memo.table_slot;
                sampler_published = sampler_slot != Shader::AbiV2::ReadyNoIndex;
            } else {
                const BbResources::ReadyValues::ValueEpoch epoch =
                    BbResources::ReadyValues::CaptureMemoEpoch();
                const V2Ready::ReadyRegisterResult result =
                    V2Ready::PreRegisterSamplerSlot(raw4, spec_key);
                if (result.status != V2Ready::RegStatus::Pending &&
                    result.table_slot != Shader::AbiV2::ReadyNoIndex) {
                    BbResources::ReadyValues::MemoFill fill;
                    fill.status = result.status == V2Ready::RegStatus::PublishedEligible
                                      ? BbResources::ReadyValues::ValueStatus::PublishedEligible
                                  : result.status == V2Ready::RegStatus::ContextUnavailable
                                      ? BbResources::ReadyValues::ValueStatus::ContextUnavailable
                                      : BbResources::ReadyValues::ValueStatus::Missing;
                    fill.table_slot = result.table_slot;
                    fill.required_seq = result.required_seq;
                    fill.epoch = epoch;
                    (void)BbResources::ReadyValues::NoteSamplerMemo(
                        raw4, resource.usage, resource.sampler_edits, fill,
                        resource.apply_scene_mip_bias);
                }
                if (result.status != V2Ready::RegStatus::PublishedEligible &&
                    result.status != V2Ready::RegStatus::Pending) {
                    return WitnessCheck::Mismatch;
                }
                sampler_req_seq = result.required_seq;
                sampler_slot = result.table_slot;
                sampler_published = sampler_slot != Shader::AbiV2::ReadyNoIndex;
            }
            // The module's S# chain may bake the edit masks into the sharp it looks up; the
            // ordinary admission registers that edited sharp as well (bbport_gnm_ready.cpp).
            // Without it the prep lookup misses by the edited dword 0 and the module reads
            // NoIndex (a default sampler: wrong wrap/clamp, the HUD's clamp-last-texel cases).
            if (resource.sampler_edits != 0) {
                const u32 patched0 =
                    GcnV2::Plan::ApplySamplerEdits(raw4[0], resource.sampler_edits);
                if (patched0 != raw4[0]) {
                    const std::array<u32, 4> patched4{patched0, raw4[1], raw4[2], raw4[3]};
                    const auto edit_res = V2Ready::PreRegisterSamplerSlot(patched4, spec_key);
                    if (edit_res.status != V2Ready::RegStatus::PublishedEligible &&
                        edit_res.status != V2Ready::RegStatus::Pending) {
                        return WitnessCheck::Mismatch;
                    }
                    sampler_req_seq = std::max(sampler_req_seq, edit_res.required_seq);
                }
            }
            required_seq = std::max(required_seq, sampler_req_seq);
            if (res_cache) {
                const u16 slot_val =
                    sampler_published ? sampler_slot : Shader::AbiV2::ReadyNoIndex;
                res_cache->StoreSampler(cache_key, res_epoch, sampler_req_seq, slot_val);
            }
            if (host_indices != nullptr) {
                if (!sampler_published) {
                    host_indices->has_pending = true;
                }
                set_host_slot(true, resource.ordinal, sampler_slot);
            }
            ++samplers;
            res_key_hash = WitnessMix(res_key_hash, u64(spec_key) |
                                                      (u64(resource.sampler_edits) << 32));
        }
    }
    return WitnessCheck::Match;
}

WitnessCheck RegisterDrawReadyResources(const PublishedPipeline& entry,
                                        std::span<const u32> vs_ud,
                                        std::span<const u32> ps_ud,
                                        std::span<const u32> hs_ud,
                                        std::span<const u32> ds_ud,
                                        std::span<const u32> gs_ud,
                                        u64& required_seq, VerifyDraw* detail,
                                        ResCache* res_cache,
                                        DrawResTags* out_tags,
                                        HostRowIndices* host_indices) noexcept {
    if (!WitnessEnabled() || entry.pipeline == nullptr) {
        if (host_indices != nullptr && !WitnessEnabled()) {
            host_indices->has_pending = true;
        }
        return WitnessCheck::Match;
    }
    static const bool mat_res_cache_on = !bb_env_off("BB_GAME_VK_MAT_RES_CACHE");
    const bool plain_vs_ps =
        entry.hs_pgm_addr == 0 && entry.ds_pgm_addr == 0 && entry.gs_pgm_addr == 0;
    const bool can_use_mat_cache =
        mat_res_cache_on && detail == nullptr && res_cache != nullptr && plain_vs_ps;

    const auto find_stage_witness = [](u64 pgm_addr, const ProgramWitness*& out) -> bool {
        if (pgm_addr == 0) {
            out = nullptr;
            return true;
        }
        out = FindProgramWitness(pgm_addr);
        return out != nullptr && out->valid;
    };
    const ProgramWitness* vs_witness = nullptr;
    const ProgramWitness* ps_witness = nullptr;
    const ProgramWitness* hs_witness = nullptr;
    const ProgramWitness* ds_witness = nullptr;
    const ProgramWitness* gs_witness = nullptr;

    DrawResCache* drc = nullptr;
    if (can_use_mat_cache) {
        if (!res_cache->draw_res_cache) {
            res_cache->draw_res_cache = std::make_unique<DrawResCache>();
        }
        drc = res_cache->draw_res_cache.get();
        if (!drc->LookupWitnessPtrs(&entry, vs_witness, ps_witness)) {
            if (!find_stage_witness(entry.vs_pgm_addr, vs_witness) || vs_witness == nullptr ||
                !find_stage_witness(entry.ps_pgm_addr, ps_witness)) {
                return WitnessCheck::Unresolved;
            }
            drc->StoreWitnessPtrs(&entry, vs_witness, ps_witness);
        }
    } else {
        if (!find_stage_witness(entry.vs_pgm_addr, vs_witness) || vs_witness == nullptr ||
            !find_stage_witness(entry.ps_pgm_addr, ps_witness) ||
            !find_stage_witness(entry.hs_pgm_addr, hs_witness) ||
            !find_stage_witness(entry.ds_pgm_addr, ds_witness) ||
            !find_stage_witness(entry.gs_pgm_addr, gs_witness)) {
            return WitnessCheck::Unresolved;
        }
    }

    const bool stage_cacheable =
        drc != nullptr && vs_witness->ready_res_cacheable &&
        (ps_witness == nullptr || ps_witness->ready_res_cacheable);
    ResCache::Epoch live_epoch{};
    u16 vs_mask = 0;
    u16 ps_mask = 0;
    u32 drc_set = 0;
    u8 srt_count = 0;
    std::array<u64, 8> srt_va{};
    std::array<u32, 8> srt_size{};
    std::array<u64, 8> srt_stamp{};
    bool srt_ok = true;

    if (stage_cacheable) {
        live_epoch = CaptureResEpoch();
        vs_mask = vs_witness->ready_res_ud_mask;
        ps_mask = ps_witness != nullptr ? ps_witness->ready_res_ud_mask : u16{0};
        drc_set = DrawResCache::SetIndex(&entry, vs_mask, ps_mask, vs_ud, ps_ud);
        auto& set = drc->sets[drc_set];
        const bool want_host = host_indices != nullptr;
        for (u32 w = 0; w < DrawResCache::kWays; ++w) {
            auto& e = set[w];
            if (!e.valid || e.entry != &entry || !(e.epoch == live_epoch) ||
                (want_host && !e.has_host_indices) ||
                !DrawResCache::MaskedUdEqual(vs_mask, e.vs_ud_vals, vs_ud) ||
                !DrawResCache::MaskedUdEqual(ps_mask, e.ps_ud_vals, ps_ud)) {
                continue;
            }
            if (!e.res_tags.StillValid()) {
                e.valid = false;
                continue;
            }
            bool stamps_ok = true;
            for (u8 k = 0; k < e.srt_count; ++k) {
                if (!BbMem::ChunkEpoch::StampHolds(e.srt_stamp[k], e.srt_va[k], e.srt_size[k])) {
                    stamps_ok = false;
                    break;
                }
            }
            if (!stamps_ok) {
                e.valid = false;
                continue;
            }
            e.lru = 3;
            for (u32 o = 0; o < DrawResCache::kWays; ++o) {
                if (o != w && set[o].lru > 0) {
                    --set[o].lru;
                }
            }
            required_seq = std::max(required_seq, e.required_seq);
            if (host_indices != nullptr) {
                *host_indices = e.host_indices;
            }
            static const bool gc_fix = !bb_env_off("BB_V2_READY_GC_FIX");
            if (gc_fix) {
                for (u8 i = 0; i < e.res_tags.count; ++i) {
                    V2Ready::NoteImageTagUsed(e.res_tags.tags[i]);
                }
            }
            if (out_tags != nullptr) {
                *out_tags = e.res_tags;
            }
            return WitnessCheck::Match;
        }

        // Capture external SRT chunk epochs BEFORE reading T#/S# descriptors so any concurrent
        // guest write invalidates the cached entry on the very next draw.
        const u64 addr_mask = kFetchAddressMask;
        const auto capture_stage_srts = [&](const ProgramWitness* wit,
                                            std::span<const u32> ud) noexcept {
            if (wit == nullptr) {
                return;
            }
            for (u8 r = 0; r < wit->ready_res_table_root_count; ++r) {
                const u32 root = wit->ready_res_table_roots[r];
                if (root + 1u >= ud.size() || srt_count >= srt_va.size()) {
                    srt_ok = false;
                    return;
                }
                const u64 base =
                    (u64(ud[root]) | (u64(ud[root + 1u]) << 32)) & addr_mask;
                if (base == 0) {
                    continue;
                }
                const u32 min_off = wit->ready_res_table_min_off[r];
                const u32 end_off = wit->ready_res_table_end_off[r];
                const u32 sz = end_off > min_off ? (end_off - min_off) : 0u;
                if (sz == 0u) {
                    continue;
                }
                const u64 va = base + u64(min_off);
                srt_va[srt_count] = va;
                srt_size[srt_count] = sz;
                srt_stamp[srt_count] = BbMem::ChunkEpoch::StampNow(va, sz);
                ++srt_count;
            }
        };
        capture_stage_srts(vs_witness, vs_ud);
        capture_stage_srts(ps_witness, ps_ud);
    }

    DrawResTags local_tags{};
    DrawResTags* const effective_tags =
        stage_cacheable ? (out_tags != nullptr ? out_tags : &local_tags) : out_tags;
    u64 local_req_seq = 0;
    u64& stage_req_seq = stage_cacheable ? local_req_seq : required_seq;

    u32 images = 0;
    u32 samplers = 0;
    u64 res_key_hash = 0xcbf29ce484222325ull;
    const auto reg_stage = [&](const ProgramWitness* witness,
                               std::span<const u32> expected_spec_keys,
                               std::span<const u32> ud,
                               HostRowIndices* stage_host_indices,
                               u32 stage_image_base,
                               u32 aux_slot = ~0u) -> WitnessCheck {
        if (witness == nullptr) {
            return WitnessCheck::Match;
        }
        if (detail == nullptr) {
            return RegisterStageWithReuse(*witness, expected_spec_keys, ud, stage_req_seq, images,
                                          samplers, res_key_hash, res_cache, effective_tags,
                                          stage_host_indices, stage_image_base, aux_slot,
                                          stage_cacheable ? &live_epoch : nullptr);
        }
        return RegisterOneStageResources(*witness, expected_spec_keys, ud, stage_req_seq, images,
                                         samplers, res_key_hash, res_cache, effective_tags,
                                         stage_host_indices, stage_image_base, aux_slot);
    };
    if (const WitnessCheck vs =
            reg_stage(vs_witness, entry.vs_ready_spec_keys, vs_ud, host_indices, 8u);
        vs != WitnessCheck::Match) {
        return vs;
    }
    if (const WitnessCheck ps =
            reg_stage(ps_witness, entry.ps_ready_spec_keys, ps_ud, host_indices, 0u);
        ps != WitnessCheck::Match) {
        return ps;
    }
    HostRowIndices* const aux_host_indices =
        (host_indices != nullptr && HostPrepMultiEnabled()) ? host_indices : nullptr;
    if (const WitnessCheck hs =
            reg_stage(hs_witness, {}, hs_ud, aux_host_indices, 0u, Shader::AbiV2::ReadyAuxSlotHull);
        hs != WitnessCheck::Match) {
        return hs;
    }
    if (const WitnessCheck ds = reg_stage(ds_witness, {}, ds_ud, aux_host_indices, 0u,
                                          Shader::AbiV2::ReadyAuxSlotDomain);
        ds != WitnessCheck::Match) {
        return ds;
    }
    if (const WitnessCheck gs = reg_stage(gs_witness, {}, gs_ud, aux_host_indices, 0u,
                                          Shader::AbiV2::ReadyAuxSlotGeometry);
        gs != WitnessCheck::Match) {
        return gs;
    }
    if (stage_cacheable) {
        required_seq = std::max(required_seq, local_req_seq);
        const bool host_ok = host_indices == nullptr || !host_indices->has_pending;
        if (srt_ok && host_ok && effective_tags != nullptr && !effective_tags->overflow) {
            auto& set = drc->sets[drc_set];
            u32 victim = 0;
            u8 min_lru = 255;
            for (u32 w = 0; w < DrawResCache::kWays; ++w) {
                if (!set[w].valid) {
                    victim = w;
                    break;
                }
                if (set[w].lru < min_lru) {
                    min_lru = set[w].lru;
                    victim = w;
                }
            }
            auto& dst = set[victim];
            dst.entry = &entry;
            dst.vs_ud_mask = vs_mask;
            dst.ps_ud_mask = ps_mask;
            {
                u32 vm = vs_mask;
                while (vm != 0u) {
                    const u32 slot = u32(std::countr_zero(vm));
                    vm &= vm - 1u;
                    dst.vs_ud_vals[slot] = slot < vs_ud.size() ? vs_ud[slot] : 0u;
                }
                u32 pm = ps_mask;
                while (pm != 0u) {
                    const u32 slot = u32(std::countr_zero(pm));
                    pm &= pm - 1u;
                    dst.ps_ud_vals[slot] = slot < ps_ud.size() ? ps_ud[slot] : 0u;
                }
            }
            dst.srt_count = srt_count;
            dst.srt_va = srt_va;
            dst.srt_size = srt_size;
            dst.srt_stamp = srt_stamp;
            dst.epoch = live_epoch;
            dst.res_tags = *effective_tags;
            if (host_indices != nullptr) {
                dst.host_indices = *host_indices;
                dst.has_host_indices = true;
            } else {
                dst.host_indices = {};
                dst.has_host_indices = false;
            }
            dst.required_seq = local_req_seq;
            dst.valid = true;
            dst.lru = 3;
            for (u32 o = 0; o < DrawResCache::kWays; ++o) {
                if (o != victim && set[o].lru > 0) {
                    --set[o].lru;
                }
            }
        }
    }
    if (detail != nullptr) {
        detail->images = images;
        detail->samplers = samplers;
        detail->res_key_hash = res_key_hash;
    }
    return WitnessCheck::Match;
}

/// Computes a 64-bit hash of all material/format descriptors read by WitnessCheck and
/// RegisterDrawReadyResources (fetch V# word3, formatted buffer V# word3, and Ready T#/S# dwords)
/// using pre-resolved witness pointers, ignoring per-object CB/VB pointers in user data.
void ComputeMotionUdMask(const ProgramWitness* vs_witness, u16& out_vs_mask,
                         bool& out_has_external_table) noexcept {
    out_vs_mask = 0u;
    out_has_external_table = false;
    if (vs_witness == nullptr) {
        return;
    }
    for (const WitnessBuffer& buf : vs_witness->storage_buffers) {
        for (u32 i = 0; i < buf.dwords && i < 8u; ++i) {
            if ((buf.table_mask & (1u << i)) != 0u) {
                out_has_external_table = true;
                if (buf.source[i] < 15u) {
                    out_vs_mask |= u16(3u << buf.source[i]);
                }
            } else if (buf.source[i] != ShaderV2::DescriptorBinding::FlatNone &&
                       buf.source[i] < 16u) {
                out_vs_mask |= u16(1u << buf.source[i]);
            }
        }
    }
}

UdDependencyMasks ComputeUdDependencyMasks(
    const FetchWitness* fetch_witness, const ProgramWitness* vs_witness,
    const ProgramWitness* ps_witness, const ProgramWitness* hs_witness,
    const ProgramWitness* ds_witness, const ProgramWitness* gs_witness,
    s32 fetch_sgpr_base, bool motion_possible) noexcept {
    UdDependencyMasks masks{};
    masks.vs_material_mask = 0u;
    masks.ps_material_mask = 0u;
    masks.vs_vb_mask = 0u;
    masks.vs_row_mask = 0xFFFFu;
    masks.ps_row_mask = 0xFFFFu;
    masks.has_aux_stage = (hs_witness != nullptr || ds_witness != nullptr || gs_witness != nullptr);
    masks.has_external_table = false;

    if (fetch_sgpr_base >= 0 && u32(fetch_sgpr_base) + 1u < 16u) {
        masks.vs_material_mask |= u16(3u << u32(fetch_sgpr_base));
    }
    if (fetch_witness != nullptr) {
        for (const WitnessAttribute& attr : fetch_witness->attributes) {
            if (u32(attr.sgpr_base) + 1u < 16u) {
                const u16 pair = u16(3u << u32(attr.sgpr_base));
                masks.vs_material_mask |= pair;
                masks.vs_vb_mask |= pair;
            }
            masks.has_external_table = true;
        }
    }
    const auto collect_stage = [&](const ProgramWitness* witness, u16& mat_mask,
                                   bool include_motion) {
        if (witness == nullptr) {
            return;
        }
        // Formatted buffers: only word 3 (index 3) enters material_hash.
        for (const WitnessBuffer& buf : witness->formatted_buffers) {
            if (buf.dwords > 3u) {
                if ((buf.table_mask & (1u << 3u)) != 0u) {
                    masks.has_external_table = true;
                    if (buf.source[3] < 15u) {
                        mat_mask |= u16(3u << buf.source[3]);
                    }
                } else if (buf.source[3] != ShaderV2::DescriptorBinding::FlatNone &&
                           buf.source[3] < 16u) {
                    mat_mask |= u16(1u << buf.source[3]);
                }
            }
        }
        // Ready T#/S# resources: all descriptor dwords enter material_hash.
        for (const WitnessResource& res : witness->ready_resources) {
            const u32 n = std::min<u32>(res.dwords, 8u);
            for (u32 i = 0; i < n; ++i) {
                if ((res.table_mask & (1u << i)) != 0u) {
                    masks.has_external_table = true;
                    if (res.source[i] < 15u) {
                        mat_mask |= u16(3u << res.source[i]);
                    }
                } else if (res.source[i] != ShaderV2::DescriptorBinding::FlatNone &&
                           res.source[i] < 16u) {
                    mat_mask |= u16(1u << res.source[i]);
                }
            }
        }
        if (include_motion) {
            u16 motion_mask = 0u;
            bool motion_ext = false;
            ComputeMotionUdMask(witness, motion_mask, motion_ext);
            mat_mask |= motion_mask;
            masks.has_external_table = masks.has_external_table || motion_ext;
        }
    };
    collect_stage(vs_witness, masks.vs_material_mask, motion_possible);
    collect_stage(ps_witness, masks.ps_material_mask, false);
    return masks;
}

bool ComputeMaterialDescriptorHash(const FetchWitness* fetch_witness,
                                   const ProgramWitness* vs_witness,
                                   const ProgramWitness* ps_witness,
                                   const ProgramWitness* hs_witness,
                                   const ProgramWitness* ds_witness,
                                   const ProgramWitness* gs_witness,
                                   std::span<const u32> vs_ud,
                                   std::span<const u32> ps_ud,
                                   std::span<const u32> hs_ud,
                                   std::span<const u32> ds_ud,
                                   std::span<const u32> gs_ud,
                                   u64& out_hash) noexcept {
    u64 h = 0x4D4154455249414Cull; // "MATERIAL"
    if (fetch_witness != nullptr) {
        for (const WitnessAttribute& attr : fetch_witness->attributes) {
            u32 word3 = 0;
            if (!WitnessFetchWord3(attr, vs_ud, word3)) {
                return false;
            }
            h = WitnessMix(h, word3);
        }
    }
    const auto hash_stage = [&](const ProgramWitness* witness, std::span<const u32> ud) -> bool {
        if (witness == nullptr) {
            return true;
        }
        for (const WitnessBuffer& buffer : witness->formatted_buffers) {
            u32 word3 = 0;
            if (!WitnessBufferWord3(buffer, ud, word3)) {
                return false;
            }
            h = WitnessMix(h, word3);
        }
        for (const WitnessResource& resource : witness->ready_resources) {
            std::array<u32, 8> dwords{};
            if (!WitnessResourceWords(resource, ud, dwords)) {
                return false;
            }
            const u32 n = resource.kind == u8(ShaderV2::DescriptorKind::Sampler) ? 4u : 8u;
            for (u32 i = 0; i < n; ++i) {
                h = WitnessMix(h, dwords[i]);
            }
        }
        return true;
    };
    if (!hash_stage(vs_witness, vs_ud) || !hash_stage(ps_witness, ps_ud) ||
        !hash_stage(hs_witness, hs_ud) || !hash_stage(ds_witness, ds_ud) ||
        !hash_stage(gs_witness, gs_ud)) {
        return false;
    }
    out_hash = h;
    return true;
}

/// Whether the draw's live formats and T#/S# specializations select `entry`. With the switch off
/// every entry matches (the old behaviour; the entry still carries its witness for a later run).
WitnessCheck CheckDrawWitness(const PublishedPipeline& entry, std::span<const u32> vs_ud,
                              std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                              std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                              bool scene_mip_bias_active,
                              ResCache* res_cache) noexcept {
    // The gate diagnostic is independent of the witness switch; DrawGatesAllow is one cached
    // flag check when BB_GAME_VK_DIRECT_GATE_CHECK is off.
    if (!DrawGatesAllow(entry, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud) && GateFilterEnabled()) {
        return WitnessCheck::Mismatch;
    }
    if (!WitnessEnabled()) {
        return WitnessCheck::Match;
    }
    if (!entry.witness_valid) {
        return WitnessCheck::Mismatch;
    }
    const auto find_stage_witness = [](u64 pgm_addr, const ProgramWitness*& out) -> bool {
        if (pgm_addr == 0) {
            out = nullptr;
            return true;
        }
        out = FindProgramWitness(pgm_addr);
        return out != nullptr && out->valid;
    };
    const ProgramWitness* vs_witness = nullptr;
    const ProgramWitness* ps_witness = nullptr;
    const ProgramWitness* hs_witness = nullptr;
    const ProgramWitness* ds_witness = nullptr;
    const ProgramWitness* gs_witness = nullptr;
    if (!find_stage_witness(entry.vs_pgm_addr, vs_witness) || vs_witness == nullptr ||
        !find_stage_witness(entry.ps_pgm_addr, ps_witness) ||
        !find_stage_witness(entry.hs_pgm_addr, hs_witness) ||
        !find_stage_witness(entry.ds_pgm_addr, ds_witness) ||
        !find_stage_witness(entry.gs_pgm_addr, gs_witness)) {
        return WitnessCheck::Unresolved;
    }
    u64 witness = 0;
    if (!DrawWitness(entry, *vs_witness, ps_witness, hs_witness, ds_witness, gs_witness,
                     vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, witness)) {
        return WitnessCheck::Unresolved;
    }
    if (witness != entry.witness) {
        return WitnessCheck::Mismatch;
    }
    return CheckReadyResources(entry, *vs_witness, ps_witness, hs_witness, ds_witness, gs_witness,
                               vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, scene_mip_bias_active,
                               res_cache);
}

WitnessCheck TryComputeDrawWitness(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 hs_pgm_addr,
                                   u64 ds_pgm_addr, u64 gs_pgm_addr, u64 fetch_addr,
                                   std::span<const u32> vs_ud, std::span<const u32> ps_ud,
                                   std::span<const u32> hs_ud, std::span<const u32> ds_ud,
                                   std::span<const u32> gs_ud, ResCache* res_cache,
                                   u64& out_witness) noexcept {
    const auto find_stage = [](u64 pgm_addr, const ProgramWitness*& out) -> bool {
        if (pgm_addr == 0) {
            out = nullptr;
            return true;
        }
        out = FindProgramWitness(pgm_addr);
        return out != nullptr && out->valid;
    };
    const ProgramWitness* vs_witness = nullptr;
    const ProgramWitness* ps_witness = nullptr;
    const ProgramWitness* hs_witness = nullptr;
    const ProgramWitness* ds_witness = nullptr;
    const ProgramWitness* gs_witness = nullptr;
    if (!find_stage(vs_pgm_addr, vs_witness) || vs_witness == nullptr ||
        !find_stage(ps_pgm_addr, ps_witness) || !find_stage(hs_pgm_addr, hs_witness) ||
        !find_stage(ds_pgm_addr, ds_witness) || !find_stage(gs_pgm_addr, gs_witness)) {
        return WitnessCheck::Unresolved;
    }
    // NotePublishPipeline hashes FetchWitnessSpec(nullptr) into entry->witness when a pipeline
    // has no fetch shader; match that seed when fetch_addr == 0 under WITNESS_EXT.
    u64 fetch_spec_hash = WitnessExtEnabledImpl() ? FetchWitnessSpec(nullptr) : 0;
    std::span<const WitnessAttribute> fetch_attrs{};
    if (fetch_addr != 0) {
        const FetchWitness* const fetch_witness = FindFetchWitness(fetch_addr);
        if (fetch_witness == nullptr || !fetch_witness->valid) {
            return WitnessCheck::Unresolved;
        }
        fetch_spec_hash = fetch_witness->fetch_spec_hash;
        fetch_attrs = fetch_witness->attributes;
    }
    if (!ComputeDrawWitness(fetch_spec_hash, fetch_attrs, *vs_witness, ps_witness, hs_witness,
                            ds_witness, gs_witness, vs_ud, ps_ud, hs_ud, ds_ud, gs_ud, res_cache,
                            out_witness)) {
        return WitnessCheck::Unresolved;
    }
    return WitnessCheck::Match;
}

/// BB_GAME_VK_DIRECT_GATE_CHECK (off): the per-draw Ready gates (V2Ready::PipelineAllowed) are
/// asked by the old path before it draws a Ready pipeline; D1 records from the publication's
/// static state and never asks them. Count the draws the gates would refuse: a stage root or V#
/// in CE RAM, or a range the page table cannot back. BB_GAME_VK_DIRECT_GATE_FILTER sends such a
/// draw to the old path instead of recording it and implies the gate evaluation GATE_CHECK=1
/// asks for. It stays off by default: on the 2026-11-23 Deck D1 scene the gate refused 112k of
/// 183k draws (101.8k more than without the filter) and coverage fell 64.1 % -> 7.9 %, because
/// the admission gate refuses most catalog entries the old path still draws through its non-Ready
/// twins.

bool DrawGatesAllow(const PublishedPipeline& entry, std::span<const u32> vs_ud,
                    std::span<const u32> ps_ud, std::span<const u32> hs_ud,
                    std::span<const u32> ds_ud, std::span<const u32> gs_ud,
                    bool* out_ce) noexcept {
    // One cached flag check when neither the diagnostic nor the filter is on.
    if (!(GateCheckEnabled() || GateFilterEnabled()) || entry.pipeline == nullptr) {
        return true;
    }
    const Pipeline& pipeline = *entry.pipeline;
    bool allowed = true;
    for (const Shader::Info* const stage : pipeline.GetStages()) {
        if (stage == nullptr) {
            continue;
        }
        const u32 st = u32(stage->sw_stage);
        std::span<const u32> ud;
        switch (stage->sw_stage) {
        case Shader::SwStage::Vertex: ud = vs_ud; break;
        case Shader::SwStage::Fragment: ud = ps_ud; break;
        case Shader::SwStage::TessellationControl: ud = hs_ud; break;
        case Shader::SwStage::TessellationEval: ud = ds_ud; break;
        case Shader::SwStage::Geometry: ud = gs_ud; break;
        default: ud = ps_ud; break;
        }
        if (V2Ready::IsProgramUnready(stage->pgm_hash)) {
            g_count.gate_unready.fetch_add(1, std::memory_order_relaxed);
            allowed = false;
            continue;
        }
        const auto& summary = pipeline.GetV2StageSummary(st);
        const bool ce_touches =
            V2Ready::NonReadyAdmitWanted()
                ? V2Ready::StageTouchesCe(pipeline.ReadyCpuRootMask(st), ud,
                                          pipeline.ReadyRootBytes(st))
                : (V2Ready::StageTouchesCe(u16(summary.pending_read_mask), ud,
                                           summary.pending_read_bytes) ||
                   V2Ready::StageTouchesCe(pipeline.ReadyRootMask(st), ud,
                                           pipeline.ReadyRootBytes(st)));
        if (ce_touches) {
            g_count.gate_ce.fetch_add(1, std::memory_order_relaxed);
            if (out_ce != nullptr) {
                *out_ce = true;
            }
            allowed = false;
            continue;
        }
        if (!V2Ready::StageRootsBacked(u16(summary.pending_read_mask), ud,
                                       summary.pending_read_bytes) ||
            !V2Ready::StageRootsBacked(pipeline.ReadyRootMask(st), ud,
                                       pipeline.ReadyRootBytes(st)) ||
            !V2Ready::StageInlineBuffersBacked(pipeline.V2Descriptors(st), ud) ||
            (stage->sw_stage == Shader::SwStage::Vertex &&
             !V2VertexPull::DataBacked(pipeline, ud))) {
            g_count.gate_unbacked.fetch_add(1, std::memory_order_relaxed);
            allowed = false;
        }
        if (pipeline.StageHasReadyResources(st) &&
            !BbGnmReady::IsStageAdmitted(st, stage->pgm_hash, pipeline.ReadyStageState(st))) {
            // The ordinary path's last per-draw gate: the Ready pipeline's stage state was not
            // admitted for this draw's resources, so GateReadySelection hands it the non-Ready
            // twin. D1's catalog entry was published for the admitted one.
            g_count.gate_admit.fetch_add(1, std::memory_order_relaxed);
            allowed = false;
        }
    }
    return allowed;
}


} // namespace Vulkan::GameVkDirect::Detail

namespace Vulkan::GameVkDirect {

void SetStageResReuseForTest(int override_mode) noexcept {
    Detail::g_stage_res_reuse_override.store(override_mode, std::memory_order_relaxed);
}

int RegisterStageResReuseForTest(const ProgramWitness& witness,
                                 std::span<const u32> expected_spec_keys,
                                 std::span<const u32> ud, u32 stage_image_base,
                                 ResCache& res_cache, u64& required_seq, u32& images,
                                 u32& samplers, DrawResTags* out_tags,
                                 HostRowIndices* host_indices) noexcept {
    u64 res_key_hash = 0xcbf29ce484222325ull;
    const Detail::WitnessCheck res = Detail::RegisterStageWithReuse(
        witness, expected_spec_keys, ud, required_seq, images, samplers, res_key_hash, &res_cache,
        out_tags, host_indices, stage_image_base, ~0u, nullptr);
    return static_cast<int>(res);
}

} // namespace Vulkan::GameVkDirect
