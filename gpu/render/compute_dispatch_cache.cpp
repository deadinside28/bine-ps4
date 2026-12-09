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

bool ComputeFastBindEnabled() noexcept {
#ifdef BINE_COMPUTE_CACHE_STANDALONE_TEST
    const char* v = std::getenv("BB_COMPUTE_FAST_BIND");
    return !(v && v[0] == '0');
#else
    return BB_ENV_CACHED_BOOL("BB_COMPUTE_FAST_BIND", true);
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
#ifdef BINE_COMPUTE_CACHE_STANDALONE_TEST
    const char* v = std::getenv("BB_COMPUTE_MEMO_ALL");
    if (v && v[0] == '0') return false;
    return (ComputeFastpathEnabled() || ComputeFastBindEnabled()) ? true : (v && v[0] == '1');
#else
    if (bb_env_off("BB_COMPUTE_MEMO_ALL")) {
        return false;
    }
    return ComputeFastpathEnabled() || ComputeFastBindEnabled() || bb_env_on("BB_COMPUTE_MEMO_ALL");
#endif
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

    // Coalesce `is_mapped` checks per 1-level SRT root SGPR pair so a 13-descriptor shader
    // reading 52 dwords from one SRT root validates mapping once instead of 52 times.
    std::array<VAddr, 16> root_bases{};
    std::array<u32, 16> root_max_bytes{};
    std::array<u8, 16> root_state{}; // 0 = unused, 1 = used/unverified, 2 = full span mapped
    if (is_mapped != nullptr) {
        for (u8 i = 0; i < desc.count; ++i) {
            const SpecWitnessEntry& e = desc.entries[i];
            if (e.is_table != 0 && e.ud_slot < 15u) {
                const u32 end_b = (u32(e.table_dword_offset) + 1u) * sizeof(u32);
                root_max_bytes[e.ud_slot] = std::max(root_max_bytes[e.ud_slot], end_b);
                root_state[e.ud_slot] = 1u;
            }
        }
        if (paged_active && desc.paged_count > 0) {
            for (u8 i = 0; i < desc.paged_count; ++i) {
                const PagedWitnessBuffer& pb = desc.paged_buffers[i];
                if (pb.table_mask == 0) {
                    continue;
                }
                for (u32 d = 0; d < 4; ++d) {
                    if ((pb.immediate_mask & (1u << d)) == 0 && (pb.table_mask & (1u << d)) != 0) {
                        const u8 slot = pb.ud_slot[d];
                        if (slot < 15u) {
                            const u32 end_b = (u32(pb.table_dword_offset[d]) + 1u) * sizeof(u32);
                            root_max_bytes[slot] = std::max(root_max_bytes[slot], end_b);
                            root_state[slot] = 1u;
                        }
                    }
                }
            }
        }
        for (u32 s = 0; s < 15u; ++s) {
            if (root_state[s] == 0u || s + 1u >= user_data.size()) {
                continue;
            }
            const VAddr base =
                (VAddr(user_data[s]) | (VAddr(user_data[s + 1u]) << 32)) & 0xFFFFFFFFFFFFull;
            root_bases[s] = base;
            if (base != 0 && root_max_bytes[s] != 0 && is_mapped(base, root_max_bytes[s])) {
                root_state[s] = 2u;
            }
        }
    }

    auto read_table_word = [&](u8 slot, u16 dword_off, u32& out_word) noexcept -> bool {
        if (u32(slot) + 1u >= user_data.size()) {
            return false;
        }
        const VAddr base = (slot < 15u && root_state[slot] != 0u)
                               ? root_bases[slot]
                               : ((VAddr(user_data[slot]) | (VAddr(user_data[slot + 1u]) << 32)) &
                                  0xFFFFFFFFFFFFull);
        if (base == 0) {
            return false;
        }
        const VAddr addr = base + VAddr(dword_off) * sizeof(u32);
        const bool pre_verified = (slot < 15u && root_state[slot] == 2u);
        if (!pre_verified && is_mapped != nullptr && !is_mapped(addr, sizeof(u32))) {
            return false;
        }
        std::memcpy(&out_word, reinterpret_cast<const void*>(addr), sizeof(u32));
        return true;
    };

    u64 h = 0x517CC1B727220A95ull;
    for (u8 i = 0; i < desc.count; ++i) {
        const SpecWitnessEntry& e = desc.entries[i];
        u32 word = 0;
        if (e.is_table == 0) {
            if (e.ud_slot >= user_data.size()) {
                return false;
            }
            word = user_data[e.ud_slot];
        } else if (!read_table_word(e.ud_slot, e.table_dword_offset, word)) {
            return false;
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
            if (pb.immediate_mask == 0 && pb.table_mask == 0x0Fu &&
                pb.ud_slot[0] < 15u && root_state[pb.ud_slot[0]] == 2u &&
                pb.ud_slot[1] == pb.ud_slot[0] && pb.ud_slot[2] == pb.ud_slot[0] &&
                pb.ud_slot[3] == pb.ud_slot[0] &&
                pb.table_dword_offset[1] == pb.table_dword_offset[0] + 1u &&
                pb.table_dword_offset[2] == pb.table_dword_offset[0] + 2u &&
                pb.table_dword_offset[3] == pb.table_dword_offset[0] + 3u) {
                const VAddr addr =
                    root_bases[pb.ud_slot[0]] + VAddr(pb.table_dword_offset[0]) * sizeof(u32);
                std::memcpy(dwords.data(), reinterpret_cast<const void*>(addr), sizeof(dwords));
            } else {
                for (u32 d = 0; d < 4; ++d) {
                    if ((pb.immediate_mask & (1u << d)) != 0) {
                        dwords[d] = pb.immediate[d];
                    } else if ((pb.table_mask & (1u << d)) != 0) {
                        if (!read_table_word(pb.ud_slot[d], pb.table_dword_offset[d], dwords[d])) {
                            return false;
                        }
                    } else {
                        const u8 slot = pb.ud_slot[d];
                        if (slot >= user_data.size()) {
                            return false;
                        }
                        dwords[d] = user_data[slot];
                    }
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

// ---------------------------------------------------------------------------
// Pipeline-Level V2 Compute Binding Plan
// ---------------------------------------------------------------------------

bool BuildComputeBindingPlan(const void* pipeline_key, bool has_flat_ssbo, u32 flat_ssbo_binding,
                             bool packs_ud, u32 ud_mask, bool stage_uses_dma,
                             u32 constant_table_binding_base,
                             std::span<const ComputePlanInputTable> stage_tables,
                             std::span<const u32> root_max_bytes,
                             std::span<const ComputePlanInputDesc> descriptors,
                             ComputeBindingPlan& out_plan, const char** out_reason) noexcept {
    auto set_reason = [&](const char* r) noexcept {
        if (out_reason != nullptr) {
            *out_reason = r;
        }
    };
    set_reason("ok");
    out_plan = ComputeBindingPlan{};
    out_plan.pipeline_key = pipeline_key;
    out_plan.has_flat_ssbo = has_flat_ssbo;
    out_plan.flat_ssbo_binding = flat_ssbo_binding;
    out_plan.uses_dma = stage_uses_dma;

    if (packs_ud) {
        u32 pending = ud_mask;
        while (pending != 0 && out_plan.packed_ud_count < 16u) {
            const u32 reg = static_cast<u32>(__builtin_ctz(pending));
            pending &= pending - 1u;
            if (reg < 16u) {
                out_plan.packed_ud_regs[out_plan.packed_ud_count++] = static_cast<u8>(reg);
            }
        }
    }

    auto find_or_add_srt_root = [&](u8 root_sgpr, u32 end_byte) noexcept -> u8 {
        for (u32 i = 0; i < out_plan.srt_root_count; ++i) {
            if (out_plan.srt_roots[i].root_sgpr == root_sgpr) {
                out_plan.srt_roots[i].max_end_byte =
                    std::max(out_plan.srt_roots[i].max_end_byte, end_byte);
                return static_cast<u8>(i);
            }
        }
        if (out_plan.srt_root_count >= ComputeBindingPlan::kMaxPlanSrtRoots) {
            return 0xFFu;
        }
        const u8 idx = static_cast<u8>(out_plan.srt_root_count++);
        out_plan.srt_roots[idx] = ComputeSrtRootPlan{root_sgpr, end_byte};
        return idx;
    };

    auto push_slot = [&](const ComputePlanSlot& slot) noexcept -> bool {
        if (out_plan.slot_count >= ComputeBindingPlan::kMaxPlanSlots) {
            return false;
        }
        out_plan.slots[out_plan.slot_count++] = slot;
        return true;
    };

    if (has_flat_ssbo) {
        ComputePlanSlot flat_slot{};
        flat_slot.kind = ComputePlanSlotKind::FlatUserData;
        flat_slot.dst_binding = flat_ssbo_binding;
        flat_slot.vk_descriptor_type = 7u;
        if (!push_slot(flat_slot)) {
            set_reason("slot_overflow_flat");
            return false;
        }
    }

    u16 desc_ud_mask = 0;
    for (const auto& tbl : stage_tables) {
        const u32 aligned_bytes = (tbl.bytes + 3u) & ~3u;
        const u32 hint = tbl.root < root_max_bytes.size()
                             ? std::max(aligned_bytes, root_max_bytes[tbl.root])
                             : aligned_bytes;
        if (tbl.root < 15u) {
            desc_ud_mask |= static_cast<u16>(3u << tbl.root);
        }
        ComputePlanSlot s{};
        s.kind = ComputePlanSlotKind::StageConstantTable;
        s.dst_binding = constant_table_binding_base + tbl.root;
        s.vk_descriptor_type = 7u;
        s.const_root_sgpr = static_cast<u8>(tbl.root);
        s.const_bytes = aligned_bytes;
        s.const_hint_bytes = hint;
        if (!push_slot(s)) {
            set_reason("slot_overflow_stage_tbl");
            return false;
        }
    }

    for (u32 idx = 0; idx < descriptors.size(); ++idx) {
        const auto& d = descriptors[idx];
        if (d.kind == ComputePlanDescKind::Constants) {
            const u32 root = d.source[0];
            if (root < 15u) {
                desc_ud_mask |= static_cast<u16>(3u << root);
            }
            const u32 tbl_bytes = (d.immediate[0] + u32(d.dwords) * sizeof(u32) + 3u) & ~3u;
            const u32 hint = root < root_max_bytes.size()
                                 ? std::max(tbl_bytes, root_max_bytes[root])
                                 : tbl_bytes;
            ComputePlanSlot s{};
            s.kind = ComputePlanSlotKind::InlineConstantTable;
            s.dst_binding = d.binding;
            s.vk_descriptor_type = 7u;
            s.desc_index = static_cast<u16>(idx);
            s.const_root_sgpr = static_cast<u8>(root);
            s.const_bytes = tbl_bytes;
            s.const_hint_bytes = hint;
            if (!push_slot(s)) {
                set_reason("slot_overflow_inline_const");
                return false;
            }
            continue;
        }

        for (u32 w = 0; w < d.dwords && w < 8u; ++w) {
            if (d.source[w] == ComputePlanInputDesc::kFlatNone) {
                continue;
            }
            if ((d.table_mask & (1u << w)) != 0) {
                if (d.source[w] < 15u) {
                    desc_ud_mask |= static_cast<u16>(3u << d.source[w]);
                }
            } else if (d.source[w] < 16u) {
                desc_ud_mask |= static_cast<u16>(1u << d.source[w]);
            }
        }

        if (d.kind == ComputePlanDescKind::SampledImage ||
            d.kind == ComputePlanDescKind::StorageImage ||
            d.kind == ComputePlanDescKind::Sampler) {
            out_plan.has_images_or_samplers = true;
            continue;
        }

        if (d.kind == ComputePlanDescKind::BdaPageTable) {
            ComputePlanSlot s{};
            s.kind = ComputePlanSlotKind::BdaPageTable;
            s.dst_binding = d.binding;
            s.vk_descriptor_type = 7u;
            s.desc_index = static_cast<u16>(idx);
            s.has_bda_usage = d.has_bda_usage;
            s.bda_writes = d.bda_writes;
            if (d.has_bda_usage) {
                out_plan.uses_dma = true;
            }
            if (!push_slot(s)) {
                set_reason("slot_overflow_bda");
                return false;
            }
            continue;
        }

        if (d.kind == ComputePlanDescKind::GdsBuffer) {
            ComputePlanSlot s{};
            s.kind = ComputePlanSlotKind::GdsBuffer;
            s.dst_binding = d.binding;
            s.vk_descriptor_type = 7u;
            s.desc_index = static_cast<u16>(idx);
            if (!push_slot(s)) {
                set_reason("slot_overflow_gds");
                return false;
            }
            continue;
        }

        // StorageBuffer (V#):
        ComputePlanSlot s{};
        s.kind = ComputePlanSlotKind::StorageBuffer;
        s.dst_binding = d.binding;
        s.vk_descriptor_type = 7u;
        s.offset_index = d.offset_index;
        s.desc_index = static_cast<u16>(idx);
        s.is_written_base = d.is_written_base;
        s.is_store = d.is_store;
        s.is_texel = d.is_formatted;
        s.is_paged = d.paged;
        s.dwords = d.dwords;
        s.table_mask = d.table_mask & 0x0Fu;
        s.nested_mask = d.nested_mask & 0x0Fu;
        for (u32 w = 0; w < 4u; ++w) {
            s.source[w] = d.source[w];
            s.immediate[w] = d.immediate[w];
            s.table_offset[w] = d.table_offset[w];
        }

        if (d.dwords == 4u && s.nested_mask == 0u) {
            if (s.table_mask == 0u) {
                if (s.source[0] != ComputePlanInputDesc::kFlatNone &&
                    s.source[1] == s.source[0] + 1u &&
                    s.source[2] == s.source[0] + 2u &&
                    s.source[3] == s.source[0] + 3u) {
                    s.sharp_source = ComputeSharpSourceKind::DirectUdContig4;
                } else {
                    s.sharp_source = ComputeSharpSourceKind::DirectUdMix4;
                }
            } else {
                u32 common_root = ~0u;
                u32 max_end = 0;
                bool single_root = true;
                for (u32 w = 0; w < 4u; ++w) {
                    if ((s.table_mask & (1u << w)) == 0) {
                        continue;
                    }
                    if (s.source[w] == ComputePlanInputDesc::kFlatNone || s.source[w] >= 15u) {
                        single_root = false;
                        break;
                    }
                    if (common_root == ~0u) {
                        common_root = s.source[w];
                    } else if (common_root != s.source[w]) {
                        single_root = false;
                        break;
                    }
                    max_end = std::max(max_end, s.table_offset[w] + static_cast<u32>(sizeof(u32)));
                }
                if (single_root && common_root != ~0u) {
                    const u8 srt_idx =
                        find_or_add_srt_root(static_cast<u8>(common_root), max_end);
                    if (srt_idx != 0xFFu) {
                        s.srt_root_idx = srt_idx;
                        if (s.table_mask == 0x0Fu &&
                            s.table_offset[1] == s.table_offset[0] + 4u &&
                            s.table_offset[2] == s.table_offset[0] + 8u &&
                            s.table_offset[3] == s.table_offset[0] + 12u) {
                            s.sharp_source = ComputeSharpSourceKind::OneLevelSrtContig4;
                        } else {
                            s.sharp_source = ComputeSharpSourceKind::OneLevelSrtMix4;
                        }
                    }
                }
            }
        }

        if (!push_slot(s)) {
            set_reason("slot_overflow_ssbo");
            return false;
        }
    }

    out_plan.descriptor_ud_mask = desc_ud_mask;
    out_plan.supported = !out_plan.has_images_or_samplers;
    if (out_plan.has_images_or_samplers) {
        set_reason("has_images_or_samplers");
    }
    return out_plan.supported;
}

void PrepareComputeSrtRoots(
    const ComputeBindingPlan& plan, std::span<const u32> flat_ud,
    std::span<const ComputeStagedSrt> staged_srts,
    std::array<const u8*, ComputeBindingPlan::kMaxPlanSrtRoots>& out_root_ptrs,
    std::array<u32, ComputeBindingPlan::kMaxPlanSrtRoots>& out_root_verified_bytes,
    IsMappedFn is_mapped) noexcept {
    for (u32 i = 0; i < plan.srt_root_count; ++i) {
        out_root_ptrs[i] = nullptr;
        out_root_verified_bytes[i] = 0;
        const ComputeSrtRootPlan& r = plan.srt_roots[i];
        bool from_staged = false;
        for (const auto& st : staged_srts) {
            if (st.root == r.root_sgpr && st.data != nullptr) {
                out_root_ptrs[i] = st.data;
                out_root_verified_bytes[i] = st.size;
                from_staged = true;
                break;
            }
        }
        if (from_staged) {
            continue;
        }
        if (u32(r.root_sgpr) + 1u >= flat_ud.size()) {
            continue;
        }
        const VAddr base =
            (VAddr(flat_ud[r.root_sgpr]) | (VAddr(flat_ud[r.root_sgpr + 1u]) << 32)) &
            0xFFFFFFFFFFFFull;
        if (base == 0) {
            continue;
        }
        out_root_ptrs[i] = reinterpret_cast<const u8*>(base);
        if (r.max_end_byte != 0 && (is_mapped == nullptr || is_mapped(base, r.max_end_byte))) {
            out_root_verified_bytes[i] = r.max_end_byte;
        }
    }
}

bool ResolveComputeSlotSharp4(
    const ComputePlanSlot& slot, std::span<const u32> flat_ud,
    std::span<const ComputeStagedSrt> staged_srts,
    const std::array<const u8*, ComputeBindingPlan::kMaxPlanSrtRoots>& srt_root_ptrs,
    const std::array<u32, ComputeBindingPlan::kMaxPlanSrtRoots>& srt_root_verified_bytes,
    std::array<u32, 4>& out_dwords, IsMappedFn is_mapped) noexcept {
    switch (slot.sharp_source) {
    case ComputeSharpSourceKind::DirectUdContig4: {
        const u32 s0 = slot.source[0];
        if (s0 + 3u >= flat_ud.size()) {
            out_dwords = {};
            return false;
        }
        std::memcpy(out_dwords.data(), &flat_ud[s0], sizeof(out_dwords));
        return true;
    }
    case ComputeSharpSourceKind::DirectUdMix4: {
        for (u32 w = 0; w < 4u; ++w) {
            if (slot.source[w] == ComputePlanInputDesc::kFlatNone) {
                out_dwords[w] = slot.immediate[w];
            } else if (slot.source[w] < flat_ud.size()) {
                out_dwords[w] = flat_ud[slot.source[w]];
            } else {
                out_dwords = {};
                return false;
            }
        }
        return true;
    }
    case ComputeSharpSourceKind::OneLevelSrtContig4: {
        if (slot.srt_root_idx >= ComputeBindingPlan::kMaxPlanSrtRoots) {
            out_dwords = {};
            return false;
        }
        const u8* const base_ptr = srt_root_ptrs[slot.srt_root_idx];
        if (base_ptr == nullptr) {
            out_dwords = {};
            return false;
        }
        const u32 off = slot.table_offset[0];
        if (off + 16u <= srt_root_verified_bytes[slot.srt_root_idx]) {
            std::memcpy(out_dwords.data(), base_ptr + off, sizeof(out_dwords));
            return true;
        }
        // If `base_ptr` came from a staged table shorter than `off + 16`, fall back to live guest.
        const u32 root_sgpr = slot.source[0];
        bool was_staged = false;
        for (const auto& st : staged_srts) {
            if (st.root == root_sgpr && st.data == base_ptr) {
                was_staged = true;
                break;
            }
        }
        VAddr live_base = was_staged
                              ? ((root_sgpr + 1u < flat_ud.size())
                                     ? ((VAddr(flat_ud[root_sgpr]) |
                                         (VAddr(flat_ud[root_sgpr + 1u]) << 32)) &
                                        0xFFFFFFFFFFFFull)
                                     : VAddr{0})
                              : reinterpret_cast<VAddr>(base_ptr);
        if (live_base == 0 || (is_mapped != nullptr && !is_mapped(live_base + off, 16u))) {
            out_dwords = {};
            return false;
        }
        std::memcpy(out_dwords.data(), reinterpret_cast<const void*>(live_base + off),
                    sizeof(out_dwords));
        return true;
    }
    case ComputeSharpSourceKind::OneLevelSrtMix4: {
        if (slot.srt_root_idx >= ComputeBindingPlan::kMaxPlanSrtRoots) {
            out_dwords = {};
            return false;
        }
        const u8* const base_ptr = srt_root_ptrs[slot.srt_root_idx];
        const u32 verified = srt_root_verified_bytes[slot.srt_root_idx];
        for (u32 w = 0; w < 4u; ++w) {
            if ((slot.table_mask & (1u << w)) == 0) {
                if (slot.source[w] == ComputePlanInputDesc::kFlatNone) {
                    out_dwords[w] = slot.immediate[w];
                } else if (slot.source[w] < flat_ud.size()) {
                    out_dwords[w] = flat_ud[slot.source[w]];
                } else {
                    out_dwords = {};
                    return false;
                }
                continue;
            }
            if (base_ptr == nullptr) {
                out_dwords = {};
                return false;
            }
            const u32 off = slot.table_offset[w];
            if (off + sizeof(u32) <= verified) {
                std::memcpy(&out_dwords[w], base_ptr + off, sizeof(u32));
                continue;
            }
            const u32 root_sgpr = slot.source[w];
            VAddr live_base = (root_sgpr + 1u < flat_ud.size())
                                  ? ((VAddr(flat_ud[root_sgpr]) |
                                      (VAddr(flat_ud[root_sgpr + 1u]) << 32)) &
                                     0xFFFFFFFFFFFFull)
                                  : VAddr{0};
            if (live_base == 0 ||
                (is_mapped != nullptr && !is_mapped(live_base + off, sizeof(u32)))) {
                out_dwords = {};
                return false;
            }
            std::memcpy(&out_dwords[w], reinterpret_cast<const void*>(live_base + off),
                        sizeof(u32));
        }
        return true;
    }
    case ComputeSharpSourceKind::GenericFallback:
    default:
        out_dwords = {};
        return false;
    }
}

// ---------------------------------------------------------------------------
// Epoch-Gated Buffer Resolution & BDA Memo (ComputeBufferMemo)
// ---------------------------------------------------------------------------

const ComputeBufferMemoEntry* ComputeBufferMemo::Lookup(
    VAddr guest_addr, u64 guest_size, bool is_written, bool writable_on, u64 cur_binding_gen,
    u64 cur_tick, u32 cur_second, const ComputeBufferMemoPredicates& preds) noexcept {
    if (guest_addr == 0 || guest_size == 0) {
        return nullptr;
    }
    auto& set = sets_[SetIndex(guest_addr, guest_size)];
    for (u32 w = 0; w < kWays; ++w) {
        auto& e = set.ways[w];
        if (!e.valid || e.guest_addr != guest_addr || e.guest_size != guest_size) {
            continue;
        }
        if (e.binding_gen != cur_binding_gen || e.coarse_second != cur_second) {
            continue;
        }
        if (is_written) {
            // CRITICAL SOUNDNESS INVARIANT (RO -> RW upgrade):
            // An entry populated by a read-only lookup (`!e.write_ready`) MUST MISS when bound
            // with `is_written == true` so the full writable binder demotes any VRAM mirror,
            // arms write-tracking, and transitions blocks in-place.
            if (!writable_on || !e.write_ready || !e.is_in_place || e.is_stream) {
                return nullptr;
            }
            if (preds.is_mirrored != nullptr &&
                preds.is_mirrored(preds.user, guest_addr, guest_size)) {
                e.valid = false;
                return nullptr;
            }
            if (preds.has_mirror_gpu_modified != nullptr &&
                preds.has_mirror_gpu_modified(preds.user, guest_addr, guest_size)) {
                e.valid = false;
                return nullptr;
            }
            e.tick = cur_tick;
            set.rr = static_cast<u8>((w + 1u) & (kWays - 1u));
            return &e;
        }

        // Read-only lookup (`!is_written`):
        if (e.write_ready) {
            if (!preds.allow_write_ready_ro_reuse || !e.is_in_place || e.is_stream) {
                return nullptr;
            }
            if (preds.is_mirrored != nullptr &&
                preds.is_mirrored(preds.user, guest_addr, guest_size)) {
                e.valid = false;
                return nullptr;
            }
            if (preds.has_mirror_gpu_modified != nullptr &&
                preds.has_mirror_gpu_modified(preds.user, guest_addr, guest_size)) {
                e.valid = false;
                return nullptr;
            }
            e.tick = cur_tick;
            set.rr = static_cast<u8>((w + 1u) & (kWays - 1u));
            return &e;
        }

        if (e.epoch_uses_global && e.tick != cur_tick) {
            return nullptr;
        }
        if (preds.stamp_holds != nullptr &&
            !preds.stamp_holds(preds.user, e.epoch_stamp, guest_addr, guest_size)) {
            return nullptr;
        }
        if (preds.is_gpu_modified != nullptr &&
            preds.is_gpu_modified(preds.user, guest_addr, guest_size)) {
            return nullptr;
        }
        if (e.is_in_place && preds.is_mirrored != nullptr &&
            preds.is_mirrored(preds.user, guest_addr, guest_size)) {
            e.valid = false;
            return nullptr;
        }
        if (e.is_stream) {
            if (preds.touch_stream == nullptr ||
                !preds.touch_stream(preds.user, e.raw_offset, static_cast<u32>(guest_size),
                                    e.stream_lap, cur_tick)) {
                return nullptr;
            }
        }
        e.tick = cur_tick;
        set.rr = static_cast<u8>((w + 1u) & (kWays - 1u));
        return &e;
    }
    return nullptr;
}

void ComputeBufferMemo::Store(const ComputeBufferMemoEntry& entry) noexcept {
    if (!entry.valid || entry.guest_addr == 0 || entry.guest_size == 0 ||
        entry.buffer_ptr == nullptr) {
        return;
    }
    auto& set = sets_[SetIndex(entry.guest_addr, entry.guest_size)];
    for (u32 w = 0; w < kWays; ++w) {
        auto& e = set.ways[w];
        if (e.valid && e.guest_addr == entry.guest_addr && e.guest_size == entry.guest_size) {
            const bool keep_write_ready =
                entry.write_ready ||
                (e.write_ready && e.binding_gen == entry.binding_gen &&
                 e.buffer_ptr == entry.buffer_ptr && e.raw_offset == entry.raw_offset &&
                 entry.is_in_place && !entry.is_stream);
            e = entry;
            e.write_ready = keep_write_ready;
            set.rr = static_cast<u8>((w + 1u) & (kWays - 1u));
            return;
        }
    }
    for (u32 w = 0; w < kWays; ++w) {
        auto& e = set.ways[w];
        if (!e.valid || e.binding_gen != entry.binding_gen ||
            e.coarse_second != entry.coarse_second) {
            e = entry;
            set.rr = static_cast<u8>((w + 1u) & (kWays - 1u));
            return;
        }
    }
    const u32 victim = static_cast<u32>((set.rr++) & (kWays - 1u));
    set.ways[victim] = entry;
}

void ComputeBufferMemo::InvalidateRange(VAddr guest_addr, u64 guest_size) noexcept {
    if (guest_addr == 0 || guest_size == 0) {
        return;
    }
    auto& set = sets_[SetIndex(guest_addr, guest_size)];
    for (auto& e : set.ways) {
        if (e.valid && e.guest_addr == guest_addr && e.guest_size == guest_size) {
            e.valid = false;
        }
    }
}

void ComputeBufferMemo::Clear() noexcept {
    for (auto& s : sets_) {
        for (auto& e : s.ways) {
            e.valid = false;
        }
    }
}

// ---------------------------------------------------------------------------
// Repeat-Program GetComputePipeline Memo (RepeatComputeProgramMemo)
// ---------------------------------------------------------------------------

const RepeatComputeProgramEntry* RepeatComputeProgramMemo::Lookup(
    const RepeatComputeProgramKey& key, std::span<const u32> user_data,
    const RepeatComputeProgramCallbacks& cb, RepeatMemoMissReason* out_miss_reason) noexcept {
    auto set_miss = [&](RepeatMemoMissReason r) noexcept {
        if (out_miss_reason != nullptr) {
            *out_miss_reason = r;
        }
    };
    if (key.pgm_addr == 0) {
        set_miss(RepeatMemoMissReason::InvalidAddr);
        return nullptr;
    }

    RepeatMemoMissReason slot_miss = RepeatMemoMissReason::EmptyOrEvicted;
    auto check_slot = [&](u32 idx) noexcept -> const RepeatComputeProgramEntry* {
        RepeatComputeProgramEntry& e = entries_[idx];
        if (!e.valid || e.pipeline_ptr == nullptr || e.code_dwords == 0) {
            return nullptr;
        }
        if (!(e.key == key)) {
            if (e.key.pgm_addr == key.pgm_addr) {
                if (e.key.pipeline_cache_epoch != key.pipeline_cache_epoch) {
                    slot_miss = RepeatMemoMissReason::KeyEpoch;
                } else if (e.key.paged_active != key.paged_active) {
                    slot_miss = RepeatMemoMissReason::KeyPaged;
                } else if (e.key.num_thread_x != key.num_thread_x ||
                           e.key.num_thread_y != key.num_thread_y ||
                           e.key.num_thread_z != key.num_thread_z) {
                    slot_miss = RepeatMemoMissReason::KeyThreads;
                } else if (e.key.settings_words != key.settings_words) {
                    slot_miss = RepeatMemoMissReason::KeySettings;
                } else if (e.key.resource_limits != key.resource_limits) {
                    slot_miss = RepeatMemoMissReason::KeyRsrc;
                } else {
                    slot_miss = RepeatMemoMissReason::KeyV2;
                }
            }
            return nullptr;
        }
        const u64 code_bytes = u64(e.code_dwords) * sizeof(u32);
        if (cb.sync_and_is_mapped != nullptr &&
            !cb.sync_and_is_mapped(cb.user, key.pgm_addr, code_bytes)) {
            e.valid = false;
            slot_miss = RepeatMemoMissReason::Unmapped;
            return nullptr;
        }
        bool code_ok = false;
        if (e.code_stamp.valid) {
            const CodeEpochStamp live = ComputeCodeEpochStamp(
                key.pgm_addr, code_bytes, cb.test_epoch_table, cb.test_epoch_slots, 16);
            if (live.valid && live.stamp == e.code_stamp.stamp) {
                code_ok = true;
            }
        }
        if (!code_ok) {
            if (cb.verify_code_hash == nullptr ||
                !cb.verify_code_hash(cb.user, key.pgm_addr, code_bytes, e.code_hash)) {
                e.valid = false;
                slot_miss = RepeatMemoMissReason::CodeHash;
                return nullptr;
            }
            e.code_stamp = ComputeCodeEpochStamp(key.pgm_addr, code_bytes, cb.test_epoch_table,
                                                 cb.test_epoch_slots, 16);
        }
        if (e.has_spec_witness) {
            u64 live_witness = 0;
            if (!EvaluateComputeSpecWitness(e.spec_witness, user_data, e.pgm_hash,
                                            key.paged_active, live_witness, cb.is_mapped,
                                            cb.is_paged)) {
                slot_miss = RepeatMemoMissReason::WitnessEval;
                return nullptr;
            }
            if (live_witness != e.spec_witness_hash) {
                slot_miss = RepeatMemoMissReason::WitnessHash;
                return nullptr;
            }
        }
        last_hit_idx_ = idx;
        e.last_use = ++clock_;
        set_miss(RepeatMemoMissReason::None);
        return &e;
    };

    if (last_hit_idx_ < kSlots) {
        if (const auto* hit = check_slot(last_hit_idx_)) {
            return hit;
        }
    }
    for (u32 i = 0; i < kSlots; ++i) {
        if (i == last_hit_idx_) {
            continue;
        }
        if (const auto* hit = check_slot(i)) {
            return hit;
        }
    }
    set_miss(slot_miss);
    return nullptr;
}

void RepeatComputeProgramMemo::Store(const RepeatComputeProgramEntry& entry) noexcept {
    if (!entry.valid || entry.key.pgm_addr == 0 || entry.pipeline_ptr == nullptr ||
        entry.code_dwords == 0) {
        return;
    }
    u32 target = 0;
    for (u32 i = 0; i < kSlots; ++i) {
        const auto& e = entries_[i];
        if (e.valid && e.key == entry.key && e.has_spec_witness == entry.has_spec_witness &&
            (!e.has_spec_witness || e.spec_witness_hash == entry.spec_witness_hash)) {
            entries_[i] = entry;
            entries_[i].last_use = ++clock_;
            last_hit_idx_ = i;
            return;
        }
    }
    for (u32 i = 0; i < kSlots; ++i) {
        if (!entries_[i].valid) {
            target = i;
            entries_[target] = entry;
            entries_[target].last_use = ++clock_;
            last_hit_idx_ = target;
            return;
        }
        if (entries_[i].last_use < entries_[target].last_use) {
            target = i;
        }
    }
    entries_[target] = entry;
    entries_[target].last_use = ++clock_;
    last_hit_idx_ = target;
}

void RepeatComputeProgramMemo::Clear() noexcept {
    for (auto& e : entries_) {
        e.valid = false;
    }
    last_hit_idx_ = 0;
}

// ---------------------------------------------------------------------------
// Zero-Allocation ComputeFastBindScratch Coalescing
// ---------------------------------------------------------------------------

void ComputeFastBindScratch::AddBoundBuffer(const void* buffer_ptr, u64 offset, u32 size,
                                            bool is_written, VAddr guest) noexcept {
    if (raw_bound_count < kMaxBoundBuffers) {
        raw_bound_buffers[raw_bound_count++] =
            FastBoundBuffer{buffer_ptr, offset, size, is_written, guest};
    }

    if (buffer_ptr == nullptr) {
        // Paged binding: coalesce duplicate paged markers keeping write |= is_written.
        for (u32 i = 0; i < coalesced_bound_count; ++i) {
            if (coalesced_bound_buffers[i].buffer_ptr == nullptr) {
                coalesced_bound_buffers[i].is_written |= is_written;
                return;
            }
        }
        if (coalesced_bound_count < kMaxBoundBuffers) {
            coalesced_bound_buffers[coalesced_bound_count++] =
                FastBoundBuffer{nullptr, 0, 0, is_written, 0};
        }
        return;
    }

    // Check recent entries (up to last 4) for exact-range duplicates or contiguous merges.
    const u32 scan_from = coalesced_bound_count > 4u ? coalesced_bound_count - 4u : 0u;
    for (u32 i = coalesced_bound_count; i > scan_from; --i) {
        FastBoundBuffer& prev = coalesced_bound_buffers[i - 1u];
        if (prev.buffer_ptr != buffer_ptr) {
            continue;
        }
        if (prev.offset == offset && prev.size == size && prev.guest == guest) {
            prev.is_written |= is_written;
            return;
        }
        if (prev.is_written == is_written) {
            const u64 prev_end = prev.offset + prev.size;
            const u64 cur_end = offset + size;
            const bool overlaps_or_touches = (offset <= prev_end) && (prev.offset <= cur_end);
            const bool compatible_guest =
                (prev.guest == 0 && guest == 0) ||
                (prev.guest != 0 && guest != 0 &&
                 (prev.guest + (offset - prev.offset) == guest ||
                  guest + (prev.offset - offset) == prev.guest));
            if (overlaps_or_touches && compatible_guest) {
                const u64 new_off = std::min(prev.offset, offset);
                const u64 new_end = std::max(prev_end, cur_end);
                if (new_end - new_off <= 0xFFFFFFFFull) {
                    if (prev.guest != 0 && new_off < prev.offset) {
                        prev.guest -= (prev.offset - new_off);
                    }
                    prev.offset = new_off;
                    prev.size = static_cast<u32>(new_end - new_off);
                    return;
                }
            }
        }
    }

    if (coalesced_bound_count < kMaxBoundBuffers) {
        coalesced_bound_buffers[coalesced_bound_count++] =
            FastBoundBuffer{buffer_ptr, offset, size, is_written, guest};
    }
}

// ---------------------------------------------------------------------------
// ComputeDispatchCache
// ---------------------------------------------------------------------------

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

const ComputeBindingPlan* ComputeDispatchCache::FindBindingPlan(
    const void* pipeline_key, u64 pipeline_cache_epoch) const noexcept {
    if (pipeline_key == nullptr) {
        return nullptr;
    }
    const auto& slot = (*binding_plans_)[PlanSlot(pipeline_key)];
    if (slot.valid && slot.plan.pipeline_key == pipeline_key &&
        slot.pipeline_cache_epoch == pipeline_cache_epoch) {
        return &slot.plan;
    }
    return nullptr;
}

const ComputeBindingPlan& ComputeDispatchCache::StoreBindingPlan(
    const ComputeBindingPlan& plan, u64 pipeline_cache_epoch) noexcept {
    auto& slot = (*binding_plans_)[PlanSlot(plan.pipeline_key)];
    slot.pipeline_cache_epoch = pipeline_cache_epoch;
    slot.plan = plan;
    slot.valid = (plan.pipeline_key != nullptr);
    return slot.plan;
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
    for (auto& bp : *binding_plans_) {
        bp.valid = false;
    }
    buffer_memo_->Clear();
    repeat_program_memo_->Clear();
    fast_bind_scratch_->ResetActivePrefix();
    for (auto& sm : fast_bind_scratch_->stream_memos) {
        sm.valid = false;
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
        plan.need_bind_pipeline = (pipeline_token == 0) || (pipeline_token != last_pipeline_token);
        plan.need_push_descriptors = (set0_hash == 0) || (last_set0_hash == 0) ||
                                     (layout_token != last_layout_token) ||
                                     (set0_hash != last_set0_hash);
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
