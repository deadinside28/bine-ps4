// SPDX-License-Identifier: MPL-2.0
// ComputeDispatchCache / DirectCompute implementation.

#include "render/compute_dispatch_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "shim/bb_env.h"
#ifndef BINE_COMPUTE_CACHE_STANDALONE_TEST
#include "memory/chunk_epoch.h"
#endif

namespace Vulkan::DirectCompute {

namespace {

[[nodiscard]] inline u64 Mix64(u64 h, u64 v) noexcept {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h;
}

[[nodiscard]] inline bool ComputeMergeRadixEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_COMPUTE_MERGE_RADIX");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

void RadixSortIntervalsByFirst(CopyRangeList& raw) noexcept {
    const std::size_t n = raw.size();
    if (n <= 1) {
        return;
    }
    bool sorted = true;
    u64 min_b = raw[0].first;
    u64 max_b = raw[0].first;
    for (std::size_t i = 1; i < n; ++i) {
        const u64 b = raw[i].first;
        if (b < raw[i - 1].first) {
            sorted = false;
        }
        if (b < min_b) {
            min_b = b;
        }
        if (b > max_b) {
            max_b = b;
        }
    }
    if (sorted) {
        return;
    }
    const u64 span = max_b - min_b;
    if (span == 0) {
        return;
    }
    using Item = CopyRangeList::value_type;
    if (n < 64) {
        std::sort(raw.begin(), raw.end(),
                  [](const Item& a, const Item& b) noexcept { return a.first < b.first; });
        return;
    }
    static thread_local std::unique_ptr<CopyRangeList> tls_scratch;
    if (!tls_scratch) {
        tls_scratch = std::make_unique<CopyRangeList>();
    }
    CopyRangeList& tmp = *tls_scratch;
    tmp.resize(n);
    Item* src = raw.data();
    Item* dst = tmp.data();
    u32 passes = 0;
    for (u32 shift = 0; shift < 64u && (span >> shift) != 0ull; shift += 8u) {
        std::array<u32, 256> counts{};
        for (std::size_t i = 0; i < n; ++i) {
            ++counts[((src[i].first - min_b) >> shift) & 0xFFu];
        }
        // Skip trivial pass where all keys share the same byte.
        bool trivial = false;
        for (u32 c : counts) {
            if (c == n) {
                trivial = true;
                break;
            }
        }
        if (trivial) {
            continue;
        }
        u32 off = 0;
        for (u32 b = 0; b < 256u; ++b) {
            const u32 c = counts[b];
            counts[b] = off;
            off += c;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const u32 bucket = static_cast<u32>(((src[i].first - min_b) >> shift) & 0xFFu);
            dst[counts[bucket]++] = src[i];
        }
        std::swap(src, dst);
        ++passes;
    }
    if ((passes & 1u) != 0u) {
        std::copy_n(tmp.data(), n, raw.data());
    }
}

void MergeIntervalsToAddrSize(CopyRangeList& raw, u64 gap, bool already_sorted,
                              CopyRangeList& out) noexcept {
    out.clear();
    if (raw.empty()) {
        return;
    }
    if (!already_sorted) {
        if (ComputeMergeRadixEnabled()) {
            RadixSortIntervalsByFirst(raw);
        } else {
            std::sort(raw.begin(), raw.end());
        }
    }
    u64 cur_begin = raw[0].first;
    u64 cur_end = raw[0].second;
    for (std::size_t i = 1; i < raw.size(); ++i) {
        const u64 b = raw[i].first;
        const u64 e = raw[i].second;
        if (b <= cur_end + gap) {
            if (e > cur_end) {
                cur_end = e;
            }
        } else {
            out.emplace_back(cur_begin, cur_end - cur_begin);
            cur_begin = b;
            cur_end = e;
        }
    }
    out.emplace_back(cur_begin, cur_end - cur_begin);
}

void CoarsenMergedAddrSize(const CopyRangeList& fine_addr_size, u64 coarse_gap,
                           CopyRangeList& out) noexcept {
    out.clear();
    if (fine_addr_size.empty()) {
        return;
    }
    u64 cur_begin = fine_addr_size[0].first;
    u64 cur_end = cur_begin + fine_addr_size[0].second;
    for (std::size_t i = 1; i < fine_addr_size.size(); ++i) {
        const u64 b = fine_addr_size[i].first;
        const u64 e = b + fine_addr_size[i].second;
        if (b <= cur_end + coarse_gap) {
            if (e > cur_end) {
                cur_end = e;
            }
        } else {
            out.emplace_back(cur_begin, cur_end - cur_begin);
            cur_begin = b;
            cur_end = e;
        }
    }
    out.emplace_back(cur_begin, cur_end - cur_begin);
}

} // namespace

bool ComputeFastpathEnabled() noexcept {
#ifdef BINE_COMPUTE_CACHE_STANDALONE_TEST
    const char* v = std::getenv("BB_COMPUTE_FASTPATH");
    return !(v && v[0] == '0');
#else
    static const bool enabled = !bb_env_off("BB_COMPUTE_FASTPATH");
    return enabled;
#endif
}

bool DirectComputeEnabled() noexcept {
#ifdef BINE_COMPUTE_CACHE_STANDALONE_TEST
    const char* v = std::getenv("BB_DIRECT_COMPUTE");
    if (v && v[0] == '0') return false;
    return ComputeFastpathEnabled() ? true : (v && v[0] == '1');
#else
    static const bool enabled = ComputeFastpathEnabled() ? !bb_env_off("BB_DIRECT_COMPUTE")
                                                         : bb_env_on("BB_DIRECT_COMPUTE");
    return enabled;
#endif
}

bool DirectComputeFastEnabled() noexcept {
#ifdef BINE_COMPUTE_CACHE_STANDALONE_TEST
    const char* v = std::getenv("BB_DIRECT_COMPUTE_FAST");
    if (v && v[0] == '0') return false;
    return ComputeFastpathEnabled() ? true : (v && v[0] == '1');
#else
    static const bool enabled = ComputeFastpathEnabled() ? !bb_env_off("BB_DIRECT_COMPUTE_FAST")
                                                         : bb_env_on("BB_DIRECT_COMPUTE_FAST");
    return enabled;
#endif
}

bool DirectComputeV2CacheEnabled() noexcept {
#ifdef BINE_COMPUTE_CACHE_STANDALONE_TEST
    const char* v = std::getenv("BB_DIRECT_COMPUTE_V2_CACHE");
    if (v && v[0] == '0') return false;
    return ComputeFastpathEnabled() ? true : (v && v[0] == '1');
#else
    static const bool enabled = ComputeFastpathEnabled() ? !bb_env_off("BB_DIRECT_COMPUTE_V2_CACHE")
                                                         : bb_env_on("BB_DIRECT_COMPUTE_V2_CACHE");
    return enabled;
#endif
}

bool ComputeMemoAllEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_COMPUTE_MEMO_ALL");
    return enabled;
}

bool CopyRangesSinglePassEnabled() noexcept {
    static const bool enabled = bb_env_on("BB_COPY_RANGES_SINGLE_PASS");
    return enabled;
}

CodeEpochStamp ComputeCodeEpochStamp(VAddr pgm_addr, u64 code_bytes,
                                     const std::atomic<u32>* epoch_table, u64 epoch_table_slots,
                                     u32 chunk_shift) noexcept {
    if (pgm_addr == 0 || code_bytes == 0) {
        return {};
    }
    if (epoch_table != nullptr) {
        if (chunk_shift >= 64) {
            return {};
        }
        const u64 first = u64(pgm_addr) >> chunk_shift;
        const u64 last = (u64(pgm_addr) + code_bytes - 1u) >> chunk_shift;
        if (last < first || (epoch_table_slots != 0 && last >= epoch_table_slots)) {
            return {};
        }
        if (last - first >= 64u) {
            return {};
        }
        u64 sum = 0;
        for (u64 c = first; c <= last; ++c) {
            sum += epoch_table[c].load(std::memory_order_acquire);
        }
        return CodeEpochStamp{sum, true};
    }
#ifndef BINE_COMPUTE_CACHE_STANDALONE_TEST
    if (BbMem::ChunkEpoch::GetMode() == BbMem::ChunkEpoch::Mode::On &&
        BbMem::ChunkEpoch::Covers(pgm_addr, code_bytes) &&
        BbMem::ChunkEpoch::Trapped(pgm_addr, code_bytes)) {
        return CodeEpochStamp{BbMem::ChunkEpoch::Digest(pgm_addr, code_bytes), true};
    }
#endif
    return {};
}

bool EvaluateComputeSpecWitness(const ComputeSpecWitnessDesc& desc, std::span<const u32> user_data,
                                u64 pgm_hash, bool paged_active, u64& out_hash,
                                IsMappedFn is_mapped, IsPagedFn is_paged) noexcept {
    if (!desc.supported) {
        return false;
    }
    u64 h = 0x517CC1B727220A95ull;
    for (u8 i = 0; i < desc.count; ++i) {
        const SpecWitnessEntry& e = desc.entries[i];
        u32 word = 0;
        if (e.is_table == 0) {
            if (e.ud_slot >= user_data.size()) {
                return false;
            }
            word = user_data[e.ud_slot];
        } else {
            if (u32(e.ud_slot) + 1u >= user_data.size()) {
                return false;
            }
            const VAddr base =
                (VAddr(user_data[e.ud_slot]) | (VAddr(user_data[e.ud_slot + 1u]) << 32)) &
                0xFFFFFFFFFFFFull;
            if (base == 0) {
                return false;
            }
            const VAddr addr = base + VAddr(e.table_dword_offset) * sizeof(u32);
            if (is_mapped != nullptr && !is_mapped(addr, sizeof(u32))) {
                return false;
            }
            std::memcpy(&word, reinterpret_cast<const void*>(addr), sizeof(u32));
        }
        h = Mix64(h, u64(word & e.word_mask));
    }

    u64 paged_mask = 0;
    if (paged_active && desc.paged_count > 0) {
        if (is_paged == nullptr) {
            return false;
        }
        for (u8 i = 0; i < desc.paged_count; ++i) {
            const PagedWitnessBuffer& pb = desc.paged_buffers[i];
            std::array<u32, 4> dwords{};
            for (u32 d = 0; d < 4; ++d) {
                if ((pb.immediate_mask & (1u << d)) != 0) {
                    dwords[d] = pb.immediate[d];
                } else if ((pb.table_mask & (1u << d)) != 0) {
                    const u8 slot = pb.ud_slot[d];
                    if (u32(slot) + 1u >= user_data.size()) {
                        return false;
                    }
                    const VAddr base =
                        (VAddr(user_data[slot]) | (VAddr(user_data[slot + 1u]) << 32)) &
                        0xFFFFFFFFFFFFull;
                    if (base == 0) {
                        return false;
                    }
                    const VAddr addr = base + VAddr(pb.table_dword_offset[d]) * sizeof(u32);
                    if (is_mapped != nullptr && !is_mapped(addr, sizeof(u32))) {
                        return false;
                    }
                    std::memcpy(&dwords[d], reinterpret_cast<const void*>(addr), sizeof(u32));
                } else {
                    const u8 slot = pb.ud_slot[d];
                    if (slot >= user_data.size()) {
                        return false;
                    }
                    dwords[d] = user_data[slot];
                }
            }
            if (is_paged(dwords, pgm_hash)) {
                paged_mask |= (u64{1} << i);
            }
        }
    }
    h = Mix64(h, paged_mask);
    out_hash = h;
    return true;
}

u32 CompactCopyControlWords(const CopyControlWord* ctl, u32 groups,
                            std::vector<CopyControlWord>& out_compacted) noexcept {
    out_compacted.clear();
    if (ctl == nullptr || groups <= 1) {
        return groups;
    }
    static constexpr u32 kTableSize = 128;
    static constexpr u32 kTableMask = kTableSize - 1u;
    static constexpr u32 kMaxProbe = 4;
    std::array<u32, kTableSize> table_idx{};
    std::array<u8, kTableSize> table_occ{};

    auto word_eq = [](const CopyControlWord& a, const CopyControlWord& b) noexcept {
        return a.dst_idx == b.dst_idx && a.src_idx == b.src_idx && a.end == b.end;
    };
    auto word_hash = [](const CopyControlWord& w) noexcept -> u32 {
        u64 h = (u64(w.dst_idx) << 32) | u64(w.src_idx);
        h ^= u64(w.end) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDull;
        return static_cast<u32>(h >> 32);
    };

    u32 first_dup = groups;
    for (u32 i = 0; i < groups; ++i) {
        const CopyControlWord w = ctl[i];
        if (i > 0 && word_eq(w, ctl[i - 1])) {
            first_dup = i;
            break;
        }
        const u32 base = word_hash(w) & kTableMask;
        bool dup = false;
        u32 ins = ~0u;
        for (u32 p = 0; p < kMaxProbe; ++p) {
            const u32 slot = (base + p) & kTableMask;
            if (!table_occ[slot]) {
                if (ins == ~0u) {
                    ins = slot;
                }
                break;
            }
            if (word_eq(w, ctl[table_idx[slot]])) {
                dup = true;
                break;
            }
        }
        if (dup) {
            first_dup = i;
            break;
        }
        const u32 target = ins != ~0u ? ins : base;
        table_occ[target] = 1u;
        table_idx[target] = i;
    }

    if (first_dup >= groups) {
        return groups;
    }

    out_compacted.reserve(groups);
    out_compacted.insert(out_compacted.end(), ctl, ctl + first_dup);
    for (u32 i = first_dup + 1; i < groups; ++i) {
        const CopyControlWord w = ctl[i];
        if (word_eq(w, out_compacted.back())) {
            continue;
        }
        const u32 base = word_hash(w) & kTableMask;
        bool dup = false;
        u32 ins = ~0u;
        for (u32 p = 0; p < kMaxProbe; ++p) {
            const u32 slot = (base + p) & kTableMask;
            if (!table_occ[slot]) {
                if (ins == ~0u) {
                    ins = slot;
                }
                break;
            }
            if (word_eq(w, ctl[table_idx[slot]])) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }
        const u32 target = ins != ~0u ? ins : base;
        table_occ[target] = 1u;
        table_idx[target] = i;
        out_compacted.push_back(w);
    }
    if (out_compacted.size() >= groups) {
        out_compacted.clear();
        return groups;
    }
    return static_cast<u32>(out_compacted.size());
}

bool ExtractCopyShaderSummaryRaw(const CopyControlWord* ctl, u32 groups, u64 src_base,
                                 u64 src_stride, u64 dst_base, u64 dst_stride, u64 dest_gap,
                                 u64 paged_gap, bool want_writes, bool want_paged,
                                 CopyRangeList& out_writes, CopyRangeList& out_src_ranges,
                                 CopyRangeList& out_dst_ranges,
                                 CopySummaryScratch& scratch, bool dedup_ctl) noexcept {
    if (ctl == nullptr || groups == 0) {
        return false;
    }
    const bool need_src = want_paged;
    const bool need_dst = want_writes || want_paged;
    if ((need_src && src_stride == 0) || (need_dst && dst_stride == 0)) {
        return false;
    }
    scratch.raw_src.clear();
    scratch.raw_dst.clear();
    scratch.compacted_ctl.clear();
    if (dedup_ctl) {
        const u32 kept = CompactCopyControlWords(ctl, groups, scratch.compacted_ctl);
        if (!scratch.compacted_ctl.empty()) {
            ctl = scratch.compacted_ctl.data();
            groups = kept;
        }
    }
    out_writes.clear();
    out_src_ranges.clear();
    out_dst_ranges.clear();

    bool src_mono = true;
    bool dst_mono = true;
    u64 prev_src_begin = 0;
    u64 prev_dst_begin = 0;

    u64 src_cur_b = 0, src_cur_e = 0;
    bool src_has_cur = false;
    const u64 dst_merge_gap = want_writes ? dest_gap : paged_gap;
    CopyRangeList& dst_mono_out = want_writes ? out_writes : out_dst_ranges;
    u64 dst_cur_b = 0, dst_cur_e = 0;
    bool dst_has_cur = false;

    auto demote_mono_to_raw = [](CopyRangeList& mono_out, bool& has_cur, u64 cur_b, u64 cur_e,
                                 CopyRangeList& raw_out, u32 remaining) {
        raw_out.reserve(mono_out.size() + 1u + remaining);
        for (const auto& r : mono_out) {
            raw_out.emplace_back(r.first, r.first + r.second);
        }
        mono_out.clear();
        if (has_cur) {
            raw_out.emplace_back(cur_b, cur_e);
            has_cur = false;
        }
    };

    // Single linear scan over the guest control buffer, merging monotonic runs on-the-fly.
    for (u32 i = 0; i < groups; ++i) {
        const CopyControlWord w = ctl[i];
        const u64 count = u64(w.end) + 1ull;
        if (need_src) {
            const u64 b = src_base + u64(w.src_idx) * src_stride;
            const u64 e = b + count * src_stride;
            if (src_mono) {
                if (i > 0 && b < prev_src_begin) {
                    src_mono = false;
                    demote_mono_to_raw(out_src_ranges, src_has_cur, src_cur_b, src_cur_e,
                                       scratch.raw_src, groups - i);
                    scratch.raw_src.emplace_back(b, e);
                } else if (!src_has_cur) {
                    src_cur_b = b;
                    src_cur_e = e;
                    src_has_cur = true;
                } else if (b <= src_cur_e + paged_gap) {
                    if (e > src_cur_e) {
                        src_cur_e = e;
                    }
                } else {
                    out_src_ranges.emplace_back(src_cur_b, src_cur_e - src_cur_b);
                    src_cur_b = b;
                    src_cur_e = e;
                }
            } else {
                scratch.raw_src.emplace_back(b, e);
            }
            prev_src_begin = b;
        }
        if (need_dst) {
            const u64 b = dst_base + u64(w.dst_idx) * dst_stride;
            const u64 e = b + count * dst_stride;
            if (dst_mono) {
                if (i > 0 && b < prev_dst_begin) {
                    dst_mono = false;
                    demote_mono_to_raw(dst_mono_out, dst_has_cur, dst_cur_b, dst_cur_e,
                                       scratch.raw_dst, groups - i);
                    scratch.raw_dst.emplace_back(b, e);
                } else if (!dst_has_cur) {
                    dst_cur_b = b;
                    dst_cur_e = e;
                    dst_has_cur = true;
                } else if (b <= dst_cur_e + dst_merge_gap) {
                    if (e > dst_cur_e) {
                        dst_cur_e = e;
                    }
                } else {
                    dst_mono_out.emplace_back(dst_cur_b, dst_cur_e - dst_cur_b);
                    dst_cur_b = b;
                    dst_cur_e = e;
                }
            } else {
                scratch.raw_dst.emplace_back(b, e);
            }
            prev_dst_begin = b;
        }
    }

    if (src_mono && src_has_cur) {
        out_src_ranges.emplace_back(src_cur_b, src_cur_e - src_cur_b);
    }
    if (dst_mono && dst_has_cur) {
        dst_mono_out.emplace_back(dst_cur_b, dst_cur_e - dst_cur_b);
    }

    scratch.last_src_monotonic = src_mono;
    scratch.last_dst_monotonic = dst_mono;

    if (need_src && !src_mono) {
        MergeIntervalsToAddrSize(scratch.raw_src, paged_gap, false, out_src_ranges);
    }

    if (want_writes && want_paged) {
        if (!dst_mono) {
            MergeIntervalsToAddrSize(scratch.raw_dst, dest_gap, false, out_writes);
        }
        if (dest_gap <= paged_gap) {
            // out_writes is already sorted and merged with dest_gap <= paged_gap.
            CoarsenMergedAddrSize(out_writes, paged_gap, out_dst_ranges);
        } else if (!dst_mono) {
            MergeIntervalsToAddrSize(scratch.raw_dst, paged_gap, true, out_dst_ranges);
        } else {
            CoarsenMergedAddrSize(out_writes, paged_gap, out_dst_ranges);
        }
    } else if (want_writes) {
        if (!dst_mono) {
            MergeIntervalsToAddrSize(scratch.raw_dst, dest_gap, false, out_writes);
        }
    } else if (want_paged) {
        if (!dst_mono) {
            MergeIntervalsToAddrSize(scratch.raw_dst, paged_gap, false, out_dst_ranges);
        }
    }
    return true;
}

ComputeDispatchCache& ComputeDispatchCache::For(const Rasterizer* owner) {
    // Heap-allocated per-Rasterizer cache (no large thread_local storage in PT_TLS).
    static std::mutex registry_mutex;
    static std::unordered_map<const Rasterizer*, std::unique_ptr<ComputeDispatchCache>> registry;
    static std::atomic<const Rasterizer*> fast_owner{nullptr};
    static std::atomic<ComputeDispatchCache*> fast_cache{nullptr};

    if (fast_owner.load(std::memory_order_acquire) == owner) {
        if (auto* c = fast_cache.load(std::memory_order_relaxed); c != nullptr) {
            return *c;
        }
    }
    std::scoped_lock lock{registry_mutex};
    auto& ptr = registry[owner];
    if (!ptr) {
        ptr = std::make_unique<ComputeDispatchCache>();
    }
    fast_cache.store(ptr.get(), std::memory_order_relaxed);
    fast_owner.store(owner, std::memory_order_release);
    return *ptr;
}

u64 ComputeDispatchCache::HashMaskedUserData(const std::array<u32, 16>& user_data,
                                             u16 ud_mask) noexcept {
    u64 h = 0x243F6A8885A308D3ull ^ u64(ud_mask);
    u32 pending = ud_mask;
    while (pending != 0) {
        const u32 slot = static_cast<u32>(__builtin_ctz(pending));
        pending &= pending - 1u;
        h = Mix64(h, (u64(slot) << 32) | u64(user_data[slot]));
    }
    return h;
}

u64 ComputeDispatchCache::HashSet0Descriptors(
    u64 layout_handle, std::span<const CachedWriteDesc> writes,
    std::span<const CachedBufferInfo> buf_infos,
    std::span<const CachedImageInfo> img_infos) noexcept {
    u64 h = Mix64(0x9E3779B97F4A7C15ull, layout_handle);
    h = Mix64(h, writes.size());
    for (const auto& w : writes) {
        h = Mix64(h, u64(w.dst_binding) | (u64(w.dst_array_element) << 16) |
                         (u64(w.descriptor_count) << 32) | (u64(w.vk_descriptor_type) << 48));
        if (w.is_image != 0) {
            if (w.info_index < img_infos.size()) {
                const auto& ii = img_infos[w.info_index];
                h = Mix64(h, ii.vk_sampler);
                h = Mix64(h, ii.vk_image_view);
                h = Mix64(h, ii.vk_image_layout);
            }
        } else {
            if (w.info_index < buf_infos.size()) {
                const auto& bi = buf_infos[w.info_index];
                h = Mix64(h, bi.vk_buffer);
                h = Mix64(h, bi.offset);
                h = Mix64(h, bi.range);
            }
        }
    }
    return h;
}

ComputeDispatchCache::Entry* ComputeDispatchCache::Lookup(
    const void* pipeline_key, const std::array<u32, 16>& user_data, u64 buffer_binding_gen,
    u64 texture_registry_gen, u64 texture_sampler_epoch) noexcept {
    if (pipeline_key == nullptr) {
        return nullptr;
    }
    if (DirectComputeFastEnabled()) {
        const auto& mslot = pipeline_masks[MaskSlot(pipeline_key)];
        if (mslot.valid && mslot.pipeline_key == pipeline_key) {
            const u16 cached_mask = mslot.descriptor_ud_mask;
            const u64 h = HashMaskedUserData(user_data, cached_mask);
            const u32 s = SetIndex(pipeline_key, h);
            for (auto& e : (*sets_storage)[s]) {
                if (!e.valid || e.pipeline_key != pipeline_key) {
                    continue;
                }
                if (e.buffer_binding_gen != buffer_binding_gen) {
                    continue;
                }
                if (e.bound_image_count > 0 &&
                    (e.texture_registry_gen != texture_registry_gen ||
                     e.texture_sampler_epoch != texture_sampler_epoch)) {
                    continue;
                }
                const u64 eh = (e.descriptor_ud_mask == cached_mask)
                                   ? h
                                   : HashMaskedUserData(user_data, e.descriptor_ud_mask);
                if (eh == e.relevant_ud_hash) {
                    e.last_use = ++lru_clock;
                    return &e;
                }
            }
            return nullptr;
        }
    }
    // Fallback path (or first lookup before pipeline_masks is populated):
    const u64 full_hash = HashMaskedUserData(user_data, 0xFFFFu);
    const u32 primary_set = SetIndex(pipeline_key, full_hash);
    auto check_set = [&](u32 s) -> Entry* {
        for (auto& e : (*sets_storage)[s]) {
            if (!e.valid || e.pipeline_key != pipeline_key) {
                continue;
            }
            if (e.buffer_binding_gen != buffer_binding_gen) {
                continue;
            }
            if (e.bound_image_count > 0 &&
                (e.texture_registry_gen != texture_registry_gen ||
                 e.texture_sampler_epoch != texture_sampler_epoch)) {
                continue;
            }
            const u64 h = (e.descriptor_ud_mask == 0xFFFFu)
                              ? full_hash
                              : HashMaskedUserData(user_data, e.descriptor_ud_mask);
            if (h == e.relevant_ud_hash) {
                e.last_use = ++lru_clock;
                return &e;
            }
        }
        return nullptr;
    };

    if (Entry* hit = check_set(primary_set)) {
        return hit;
    }
    const u32 pipe_home_set =
        static_cast<u32>((reinterpret_cast<std::uintptr_t>(pipeline_key) >> 4) & (kSets - 1u));
    if (pipe_home_set != primary_set) {
        if (Entry* hit = check_set(pipe_home_set)) {
            return hit;
        }
    }
    return nullptr;
}

bool ComputeDispatchCache::ShouldBypassCache(const void* pipeline_key) noexcept {
    if (!ComputeFastpathEnabled() || pipeline_key == nullptr) {
        return false;
    }
    auto& mslot = pipeline_masks[MaskSlot(pipeline_key)];
    if (!mslot.valid || mslot.pipeline_key != pipeline_key || mslot.miss_streak < 64u) {
        return false;
    }
    ++mslot.probe_tick;
    return (mslot.probe_tick & 255u) != 0u;
}

void ComputeDispatchCache::NoteCacheHit(const void* pipeline_key) noexcept {
    if (pipeline_key == nullptr) {
        return;
    }
    auto& mslot = pipeline_masks[MaskSlot(pipeline_key)];
    if (mslot.valid && mslot.pipeline_key == pipeline_key) {
        mslot.miss_streak = 0;
    }
}

void ComputeDispatchCache::NoteCacheMiss(const void* pipeline_key) noexcept {
    if (pipeline_key == nullptr) {
        return;
    }
    auto& mslot = pipeline_masks[MaskSlot(pipeline_key)];
    if (!mslot.valid || mslot.pipeline_key != pipeline_key) {
        mslot.pipeline_key = pipeline_key;
        mslot.descriptor_ud_mask = 0xFFFFu;
        mslot.valid = true;
        mslot.miss_streak = 1;
        mslot.probe_tick = 0;
        return;
    }
    if (mslot.miss_streak < 0xFFFFu) {
        ++mslot.miss_streak;
    }
}

void ComputeDispatchCache::ApplyScalarPushUpdates(Entry& entry, const std::array<u32, 16>& cur_ud,
                                                  u16 changed_ud_mask) noexcept {
    (void)changed_ud_mask;
    // Update all scalar push-constant slots of `entry`: `DirtyTracker` tracks the last dispatched
    // UD vector globally across entries, so A -> B -> A can arrive with `changed_ud_mask == 0`
    // while `entry.push_bytes` still holds A's older scalar values.
    u32 to_update = u32(entry.scalar_ud_mask);
    while (to_update != 0) {
        const u32 slot = static_cast<u32>(__builtin_ctz(to_update));
        to_update &= to_update - 1u;
        const u8 byte_off = entry.scalar_ud_byte_offset[slot];
        if (byte_off != 0xFFu && u32(byte_off) + sizeof(u32) <= entry.push_size &&
            u32(byte_off) + sizeof(u32) <= kPushDataMaxBytes) {
            std::memcpy(entry.push_bytes.data() + byte_off, &cur_ud[slot], sizeof(u32));
        }
    }
}

ComputeDispatchCache::Entry& ComputeDispatchCache::Allocate(const void* pipeline_key,
                                                            u64 relevant_ud_hash,
                                                            u16 descriptor_ud_mask) noexcept {
    const bool fast = DirectComputeFastEnabled();
    if (fast) {
        auto& mslot = pipeline_masks[MaskSlot(pipeline_key)];
        const u16 prev_streak =
            (mslot.valid && mslot.pipeline_key == pipeline_key) ? mslot.miss_streak : 0u;
        const u16 prev_probe =
            (mslot.valid && mslot.pipeline_key == pipeline_key) ? mslot.probe_tick : 0u;
        mslot = PipelineMaskSlot{pipeline_key, descriptor_ud_mask, true, prev_streak, prev_probe};
    }
    // With DirectComputeFastEnabled(), pipeline_masks lets Lookup compute the exact set index
    // for partial-mask pipelines so entries spread across all kSets instead of colliding in one.
    const u32 s =
        (fast || descriptor_ud_mask == 0xFFFFu)
            ? SetIndex(pipeline_key, relevant_ud_hash)
            : static_cast<u32>((reinterpret_cast<std::uintptr_t>(pipeline_key) >> 4) &
                               (kSets - 1u));
    auto& ways = (*sets_storage)[s];
    Entry* victim = &ways[0];
    for (auto& e : ways) {
        if (!e.valid) {
            victim = &e;
            break;
        }
        if (e.pipeline_key == pipeline_key && e.relevant_ud_hash == relevant_ud_hash) {
            victim = &e;
            break;
        }
        if (e.last_use < victim->last_use) {
            victim = &e;
        }
    }
    *victim = Entry{};
    victim->pipeline_key = pipeline_key;
    victim->relevant_ud_hash = relevant_ud_hash;
    victim->scalar_ud_byte_offset.fill(0xFFu);
    victim->last_use = ++lru_clock;
    return *victim;
}

bool ComputeDispatchCache::LookupSnapshot(const void* pipeline_key,
                                          const std::array<u32, 16>& user_data,
                                          u64 buffer_binding_gen, u64 texture_registry_gen,
                                          u64 texture_sampler_epoch, Entry& out_entry) noexcept {
    std::scoped_lock lk{cache_mutex_};
    if (Entry* hit = Lookup(pipeline_key, user_data, buffer_binding_gen, texture_registry_gen,
                            texture_sampler_epoch)) {
        out_entry = *hit;
        return true;
    }
    return false;
}

void ComputeDispatchCache::PublishComputeProgram(const PublishedComputeProgram& prog) noexcept {
    if (prog.cs_pgm_addr == 0 || prog.pipeline_key == nullptr || prog.vk_pipeline == 0 ||
        prog.vk_layout == 0) {
        return;
    }
    std::scoped_lock lk{cache_mutex_};
    const u32 idx = static_cast<u32>(((prog.cs_pgm_addr >> 8) ^ (prog.relevant_ud_hash >> 16)) &
                                     (kPublishedPrograms - 1u));
    published_programs_[idx] = prog;
    published_programs_[idx].valid = true;
}

bool ComputeDispatchCache::LookupPublishedProgram(
    VAddr cs_pgm_addr, const std::array<u32, 16>& user_data,
    PublishedComputeProgram& out_prog) const noexcept {
    if (cs_pgm_addr == 0) {
        return false;
    }
    PublishedComputeProgram snap{};
    {
        std::scoped_lock lk{cache_mutex_};
        bool found = false;
        for (const auto& cand : published_programs_) {
            if (!cand.valid || cand.cs_pgm_addr != cs_pgm_addr) {
                continue;
            }
            const u64 ud_h = HashMaskedUserData(user_data, cand.descriptor_ud_mask);
            if (ud_h == cand.relevant_ud_hash) {
                snap = cand;
                found = true;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    if (snap.code_stamp.valid) {
        const CodeEpochStamp live = ComputeCodeEpochStamp(snap.cs_pgm_addr, snap.code_bytes);
        if (!live.valid || live.stamp != snap.code_stamp.stamp) {
            return false;
        }
    }
#ifndef BINE_COMPUTE_CACHE_STANDALONE_TEST
    else if (snap.has_fallback_chunk_stamp) {
        if (snap.code_bytes == 0 ||
            !BbMem::ChunkEpoch::StampHolds(snap.fallback_chunk_stamp, snap.cs_pgm_addr,
                                           snap.code_bytes)) {
            return false;
        }
    }
#endif
    out_prog = snap;
    return true;
}

void ComputeDispatchCache::ClearEntries() noexcept {
    std::scoped_lock lk{cache_mutex_};
    for (auto& s : *sets_storage) {
        for (auto& e : s) {
            e.valid = false;
        }
    }
    for (auto& m : pipeline_masks) {
        m.valid = false;
    }
    for (auto& p : published_programs_) {
        p.valid = false;
    }
}

ComputeStreamRecordPlan ComputeDispatchCache::PlanStreamRecord(
    u64 scheduler_tick, u64 render_pass_serial, u64 cmd_buffer_epoch, u64 record_serial,
    u64 pipeline_token, u64 layout_token, u64 set0_hash) noexcept {
    ComputeStreamRecordPlan plan{};
    const bool same_stream = (scheduler_tick == bound_scheduler_tick) &&
                             (render_pass_serial == bound_render_pass_serial) &&
                             (cmd_buffer_epoch == bound_cmd_buffer_epoch) &&
                             (record_serial == last_record_serial);
    if (same_stream) {
        plan.need_bind_pipeline = (pipeline_token != last_pipeline_token);
        plan.need_push_descriptors =
            (layout_token != last_layout_token) || (set0_hash != last_set0_hash);
    } else {
        plan.need_bind_pipeline = true;
        plan.need_push_descriptors = true;
    }
    bound_scheduler_tick = scheduler_tick;
    bound_render_pass_serial = render_pass_serial;
    bound_cmd_buffer_epoch = cmd_buffer_epoch;
    last_record_serial = record_serial;
    last_pipeline_token = pipeline_token;
    last_layout_token = layout_token;
    last_set0_hash = set0_hash;
    return plan;
}

} // namespace Vulkan::DirectCompute
