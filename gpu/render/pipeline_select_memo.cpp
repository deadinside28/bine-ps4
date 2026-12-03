// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/pipeline_select_memo.h"

#include <algorithm>
#include <bit>
#include <array>
#include <cstdio>
#include <unordered_set>
#include <vector>

#include "shim/bbport_toggles.h"
#include <cstring>
#include <xxhash.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "render/game_vk_dirty_cache.h"
#include "render/game_vk_state.h"
#include "render/pipeline_motion.h"
#include "shim/bb_env.h"

namespace Vulkan {

int RegsState::Mode() {
    static const int mode = [] {
        const char* env = bb_env("BB_PIPELINE_MEMO");
        return env && *env ? std::atoi(env) : 1;
    }();
    return mode;
}

RegsState::RegsState(const Gcn::Regs& regs) : blocks{std::make_unique<Key[]>(Gcn::RegDirty::NumBlocks)} {
    const auto ignore = [&](const auto& field) {
        const auto first = size_t(reinterpret_cast<const u8*>(&field) -
                                  reinterpret_cast<const u8*>(regs.CompactData())) / sizeof(u32);
        const size_t words = (sizeof(field) + sizeof(u32) - 1) / sizeof(u32);
        for (size_t w = first; w < first + words && w < ignored.size(); ++w) {
            ignored.set(w);
        }
    };
    // User data: the specialization check reads the resources it points to, and every stage's
    // info takes it anew (PipelineCache::TryRememberedSelection).
    for (const auto* program : {&regs.ps_program, &regs.vs_program, &regs.gs_program,
                                &regs.es_program, &regs.hs_program, &regs.ls_program}) {
        ignore(program->user_data);
    }
    // Compute: a graphics selection does not read it.
    ignore(regs.cs_program);
    // Dynamic state and draw parameters.
    ignore(regs.viewports);
    ignore(regs.viewport_scissors);
    ignore(regs.viewport_depths);
    ignore(regs.screen_scissor);
    ignore(regs.window_scissor);
    ignore(regs.generic_scissor);
    ignore(regs.blend_constants);
    ignore(regs.stencil_ref_front);
    ignore(regs.stencil_ref_back);
    ignore(regs.stencil_control);
    ignore(regs.stencil_clear);
    ignore(regs.depth_control);
    ignore(regs.depth_render_control);
    ignore(regs.depth_view);
    ignore(regs.depth_bounds_min);
    ignore(regs.depth_bounds_max);
    ignore(regs.depth_clear);
    ignore(regs.depth_buffer.depth_slice);
    ignore(regs.poly_offset);
    ignore(regs.line_control);
    ignore(regs.viewport_control);
    ignore(regs.mode_control);
    ignore(regs.window_offset);
    ignore(regs.enable_primitive_restart);
    ignore(regs.primitive_restart_index);
    ignore(regs.index_offset);
    ignore(regs.index_base_address);
    ignore(regs.index_size);
    ignore(regs.max_index_size);
    ignore(regs.num_indices);
    ignore(regs.num_instances);
    // Target addresses: selection only asks whether a target is bound (the formats decide the
    // rest). Render targets move every frame (a ring, double buffers): with their addresses in the
    // key a frame found few of its states again.
    const auto flag = [&](const auto& field) {
        const auto word = size_t(reinterpret_cast<const u8*>(&field) -
                                 reinterpret_cast<const u8*>(regs.CompactData())) / sizeof(u32);
        as_flag.set(word);
    };
    for (const auto& cb : regs.color_buffers) {
        flag(cb.base_address);
        flag(cb.cmask_base_address);
        flag(cb.fmask_base_address);
        ignore(cb.clear_word0);
        ignore(cb.clear_word1);
    }
    flag(regs.depth_buffer.z_read_base);
    flag(regs.depth_buffer.stencil_read_base);
    flag(regs.depth_buffer.z_write_base);
    flag(regs.depth_buffer.stencil_write_base);
    flag(regs.depth_htile_data_base);
    // The hull stage's configuration counts only with that stage enabled (games leave another
    // draw's patch counts there: Bloodborne's states differed in nothing else from frame to frame).
    const auto word_of = [&](const auto& field) {
        return size_t(reinterpret_cast<const u8*>(&field) -
                      reinterpret_cast<const u8*>(regs.CompactData())) / sizeof(u32);
    };
    stage_enable_word = word_of(regs.stage_enable);
    ls_hs_config_word = word_of(regs.ls_hs_config);
    polygon_ctl_word = word_of(regs.polygon_control);
    prim_type_word = word_of(regs.primitive_type);
    target_mask_word = word_of(regs.color_target_mask);
    stage_enable_block = stage_enable_word / Gcn::RegDirty::BlockWords;
    ls_hs_config_block = ls_hs_config_word / Gcn::RegDirty::BlockWords;
    polygon_ctl_block = polygon_ctl_word / Gcn::RegDirty::BlockWords;
    prim_type_block = prim_type_word / Gcn::RegDirty::BlockWords;
    target_mask_block = target_mask_word / Gcn::RegDirty::BlockWords;
    hashed = std::make_unique<u32[]>(Gcn::Regs::CompactNumWords);
    ignore_masks = std::make_unique<u32[]>(Gcn::RegDirty::NumBlocks);
    flag_masks = std::make_unique<u32[]>(Gcn::RegDirty::NumBlocks);
    for (size_t s = 0; s < Gcn::kCompactShGfxBase; ++s) {
        ignored.set(s);
    }
    for (size_t w = 0; w < Gcn::Regs::CompactNumWords; ++w) {
        const u32 bit = 1u << (w % Gcn::RegDirty::BlockWords);
        ignore_masks[w / Gcn::RegDirty::BlockWords] |= ignored.test(w) ? bit : 0;
        flag_masks[w / Gcn::RegDirty::BlockWords] |= as_flag.test(w) ? bit : 0;
    }

    special_block_idx = std::make_unique<s16[]>(Gcn::RegDirty::NumBlocks);
    special_masks.reserve(32);
    for (size_t b = 0; b < Gcn::RegDirty::NumBlocks; ++b) {
        constexpr u32 kBlockBitMask = (1u << Gcn::RegDirty::BlockWords) - 1u;
        if ((~ignore_masks[b] & kBlockBitMask) != 0u) {
            significant_mask[b / 64] |= u64{1} << (b % 64);
        }
        const bool is_special = ignore_masks[b] != 0u || flag_masks[b] != 0u ||
                                b == ls_hs_config_block || b == polygon_ctl_block ||
                                b == prim_type_block || b == target_mask_block;
        if (!is_special) {
            special_block_idx[b] = -1;
            continue;
        }
        special_block_idx[b] = static_cast<s16>(special_masks.size());
        SpecialBlockMask sm{};
        for (u32 w = 0; w < Gcn::RegDirty::BlockWords; ++w) {
            const u32 bit = 1u << w;
            const size_t reg_w = b * Gcn::RegDirty::BlockWords + w;
            if ((ignore_masks[b] & bit) != 0u) {
                sm.keep[w] = 0u;
                sm.flag[w] = 0u;
            } else if ((flag_masks[b] & bit) != 0u) {
                sm.keep[w] = 0u;
                sm.flag[w] = 1u;
            } else if (reg_w == polygon_ctl_word) {
                sm.keep[w] = 0x000800F8u;
                sm.flag[w] = 0u;
            } else {
                sm.keep[w] = 0xFFFFFFFFu;
                sm.flag[w] = 0u;
            }
        }
        special_masks.push_back(sm);
    }

    const Gcn::Regs& defaults = Gcn::DefaultRegs();
    default_canon = std::make_unique<u32[]>(Gcn::Regs::CompactNumWords);
    default_blocks = std::make_unique<Key[]>(Gcn::RegDirty::NumBlocks);
    default_sum = {};
    for (size_t b = 0; b < Gcn::RegDirty::NumBlocks; ++b) {
        u32* dst = default_canon.get() + b * Gcn::RegDirty::BlockWords;
        CanonicalizeBlock(defaults, b, dst);
        const XXH128_hash_t hash = XXH3_128bits_withSeed(
            dst, Gcn::RegDirty::BlockWords * sizeof(u32), b + 1);
        default_blocks[b] = {hash.low64, hash.high64};
        default_sum.low += hash.low64;
        default_sum.high += hash.high64;
        for (u32 w = 0; w < Gcn::RegDirty::BlockWords; ++w) {
            if (dst[w] != 0u) {
                reset_always_mask[b / 64] |= u64{1} << (b % 64);
                break;
            }
        }
    }
    reset_always_mask[ls_hs_config_block / 64] |= u64{1} << (ls_hs_config_block % 64);
    reset_always_mask[prim_type_block / 64] |= u64{1} << (prim_type_block % 64);
    reset_always_mask[target_mask_block / 64] |= u64{1} << (target_mask_block % 64);
}

namespace {
template <size_t Words>
[[nodiscard]] inline std::array<u64, Words> ExtractDirtyBlockWords(
    const Gcn::RegDirty& dirty) noexcept {
    std::array<u64, Words> out{};
    dirty.ForEachBlock([&](size_t b) noexcept { out[b / 64] |= u64{1} << (b % 64); });
    return out;
}
} // namespace

void RegsState::Accumulate(const Gcn::RegDirty& dirty) {
    static const bool fast = !bb_env_off("BB_PIPELINE_MEMO_FAST");
    const BlockMask bits = ExtractDirtyBlockWords<BitWords>(dirty);
    if (fast && dirty.reset) {
        changed_words = bits;
        reset_seen = true;
        return;
    }
    for (size_t w = 0; w < BitWords; ++w) {
        changed_words[w] |= bits[w];
    }
    reset_seen |= dirty.reset;
}

RegsState::Key RegsState::BlockKey(const Gcn::Regs& regs, size_t block) const {
    const size_t first = block * Gcn::RegDirty::BlockWords;
    static_assert(Gcn::RegDirty::BlockWords == 16);
    std::array<u32, Gcn::RegDirty::BlockWords> words;
    std::memcpy(words.data(), regs.CompactData() + first, sizeof(words));
    if (const u32 ignore = ignore_masks[block], flag = flag_masks[block]; ignore | flag) {
        for (u32 w = 0; w < Gcn::RegDirty::BlockWords; ++w) {
            const u32 bit = 1u << w;
            words[w] = (ignore & bit) ? 0u : (flag & bit) ? u32(words[w] != 0) : words[w];
        }
    }
    const auto stages = std::bit_cast<Gcn::ShaderStageEnable>(regs.CompactData()[stage_enable_word]);
    if (ls_hs_config_word / Gcn::RegDirty::BlockWords == block && !stages.hs_en) {
        words[ls_hs_config_word - first] = 0;
    }
    // PA_SU_SC_MODE_CNTL: only PolyMode (bits 3..7) and provoking_vtx_last (bit 19) are baked into
    // GraphicsPipelineKey; cull mode, front face, and polygon-offset enables are dynamic state.
    if (polygon_ctl_word / Gcn::RegDirty::BlockWords == block) {
        words[polygon_ctl_word - first] &= 0x000800F8u;
    }
    if (prim_type_word / Gcn::RegDirty::BlockWords == block &&
        GameVkDirect::DynamicTopologyEnabled()) {
        const bool aux_stages = stages.hs_en || stages.gs_en || stages.es_en || stages.ls_en;
        words[prim_type_word - first] = u32(GameVkDirect::CanonicalPipelinePrimType(
            Gcn::PrimitiveType(words[prim_type_word - first]), true, aux_stages));
    }
    if (target_mask_word / Gcn::RegDirty::BlockWords == block &&
        GameVkDirect::TmaskInPassActive()) {
        words[target_mask_word - first] = PipelineStore::MotionPossibleFromRegs(regs) ? 1u : 0u;
    }
    const XXH128_hash_t hash = XXH3_128bits_withSeed(words.data(), sizeof(words), block + 1);
    return {hash.low64, hash.high64};
}

void RegsState::CanonicalizeBlock(const Gcn::Regs& regs, size_t block,
                                  u32* out_words) const noexcept {
    const size_t first = block * Gcn::RegDirty::BlockWords;
    const u32* const src = regs.CompactData() + first;
    const s16 sidx = special_block_idx[block];
    if (sidx < 0) {
        std::memcpy(out_words, src, Gcn::RegDirty::BlockWords * sizeof(u32));
        return;
    }
    const SpecialBlockMask& sm = special_masks[static_cast<size_t>(sidx)];
#if defined(__SSE2__)
    const __m128i zero = _mm_setzero_si128();
    for (u32 i = 0; i < Gcn::RegDirty::BlockWords / 4; ++i) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 4));
        const __m128i k = _mm_load_si128(reinterpret_cast<const __m128i*>(sm.keep.data() + i * 4));
        const __m128i f = _mm_load_si128(reinterpret_cast<const __m128i*>(sm.flag.data() + i * 4));
        const __m128i nz = _mm_andnot_si128(_mm_cmpeq_epi32(x, zero), f);
        const __m128i c = _mm_or_si128(_mm_and_si128(x, k), nz);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_words + i * 4), c);
    }
#else
    for (u32 w = 0; w < Gcn::RegDirty::BlockWords; ++w) {
        const u32 v = src[w];
        out_words[w] = (v & sm.keep[w]) | (v != 0u ? sm.flag[w] : 0u);
    }
#endif
    if (block == ls_hs_config_block) {
        const auto stages =
            std::bit_cast<Gcn::ShaderStageEnable>(regs.CompactData()[stage_enable_word]);
        if (!stages.hs_en) {
            out_words[ls_hs_config_word - first] = 0u;
        }
    }
    if (block == prim_type_block && GameVkDirect::DynamicTopologyEnabled()) {
        const auto stages =
            std::bit_cast<Gcn::ShaderStageEnable>(regs.CompactData()[stage_enable_word]);
        const bool aux_stages = stages.hs_en || stages.gs_en || stages.es_en || stages.ls_en;
        const size_t off = prim_type_word - first;
        out_words[off] = u32(GameVkDirect::CanonicalPipelinePrimType(
            Gcn::PrimitiveType(out_words[off]), true, aux_stages));
    }
    if (block == target_mask_block && GameVkDirect::TmaskInPassActive()) {
        out_words[target_mask_word - first] =
            PipelineStore::MotionPossibleFromRegs(regs) ? 1u : 0u;
    }
}

namespace {
[[nodiscard]] inline bool BlocksEqual32(const u32* a, const u32* b) noexcept {
#if defined(__SSE2__)
    __m128i acc = _mm_setzero_si128();
    for (u32 i = 0; i < Gcn::RegDirty::BlockWords / 4; ++i) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * 4));
        const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i * 4));
        acc = _mm_or_si128(acc, _mm_xor_si128(x, y));
    }
    return _mm_movemask_epi8(_mm_cmpeq_epi32(acc, _mm_setzero_si128())) == 0xFFFF;
#else
    return std::memcmp(a, b, Gcn::RegDirty::BlockWords * sizeof(u32)) == 0;
#endif
}

/// Bit w set: word w of the two 32-word blocks differs.
u32 DifferingWords(const u32* a, const u32* b) {
#if defined(__SSE2__)
    u32 same = 0;
    for (u32 i = 0; i < Gcn::RegDirty::BlockWords / 4; ++i) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * 4));
        const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i * 4));
        same |= u32(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(x, y)))) << (i * 4);
    }
    return (~same) & ((1u << Gcn::RegDirty::BlockWords) - 1u);
#else
    u32 differ = 0;
    for (u32 w = 0; w < Gcn::RegDirty::BlockWords; ++w) {
        differ |= u32(a[w] != b[w]) << w;
    }
    return differ;
#endif
}

/// BB_PIPELINE_MEMO_WHY=1 (diagnostics): the register words selection reads that change most
/// often between draws, every 2^16 updates.
struct WhyStats {
    std::unique_ptr<u32[]> last = std::make_unique<u32[]>(Gcn::Regs::CompactNumWords);
    std::unique_ptr<u32[]> counts = std::make_unique<u32[]>(Gcn::Regs::CompactNumWords);
    u64 updates = 0;
};
} // namespace

RegsState::Key RegsState::Update(const Gcn::Regs& regs, const Gcn::RegDirty& pending) {
    static const bool fast = !bb_env_off("BB_PIPELINE_MEMO_FAST");
    static const bool why = bb_env_on("BB_PIPELINE_MEMO_WHY");
    if (fast && !why) {
        static_assert(sizeof(std::bitset<Gcn::RegDirty::NumBlocks>) == sizeof(BlockMask));
        const auto visit_block = [&](size_t block) {
            ++blocks_seen;
            const size_t first = block * Gcn::RegDirty::BlockWords;
            u32* const last = hashed.get() + first;
            const s16 sidx = special_block_idx[block];
            alignas(16) std::array<u32, Gcn::RegDirty::BlockWords> canon_buf;
            const u32* canon = nullptr;
            if (sidx < 0) {
                canon = regs.CompactData() + first;
                if (BlocksEqual32(canon, last)) {
                    return;
                }
            } else {
                CanonicalizeBlock(regs, block, canon_buf.data());
                canon = canon_buf.data();
                if (BlocksEqual32(canon, last)) {
                    return;
                }
            }
            std::memcpy(last, canon, Gcn::RegDirty::BlockWords * sizeof(u32));
            const u32* const def_canon = default_canon.get() + first;
            const u64 bit = u64{1} << (block % 64);
            if (BlocksEqual32(canon, def_canon)) {
                non_default_mask[block / 64] &= ~bit;
                const Key now = default_blocks[block];
                sum.low += now.low - blocks[block].low;
                sum.high += now.high - blocks[block].high;
                blocks[block] = now;
                return;
            }
            non_default_mask[block / 64] |= bit;
            ++blocks_hashed;
            const XXH128_hash_t hash = XXH3_128bits_withSeed(
                canon, Gcn::RegDirty::BlockWords * sizeof(u32), block + 1);
            const Key now{hash.low64, hash.high64};
            sum.low += now.low - blocks[block].low;
            sum.high += now.high - blocks[block].high;
            blocks[block] = now;
        };

        if (!valid) {
            std::memcpy(hashed.get(), default_canon.get(), Gcn::Regs::CompactNumWords * sizeof(u32));
            std::memcpy(blocks.get(), default_blocks.get(),
                        Gcn::RegDirty::NumBlocks * sizeof(Key));
            sum = default_sum;
            non_default_mask = {};
            for (size_t w = 0; w < BitWords; ++w) {
                for (u64 bits = significant_mask[w]; bits != 0; bits &= bits - 1) {
                    visit_block(w * 64 + static_cast<size_t>(std::countr_zero(bits)));
                }
            }
            valid = true;
            changed_words.fill(0);
            reset_seen = false;
            return sum;
        }

        const BlockMask pend_bits = ExtractDirtyBlockWords<BitWords>(pending);
        if (pending.reset || reset_seen) {
            ++resets;
            BlockMask post_reset = pend_bits;
            if (!pending.reset) {
                for (size_t w = 0; w < BitWords; ++w) {
                    post_reset[w] |= changed_words[w];
                }
            }
            for (size_t w = 0; w < BitWords; ++w) {
                u64 bits = (non_default_mask[w] | post_reset[w] | reset_always_mask[w]) &
                           significant_mask[w];
                while (bits != 0) {
                    visit_block(w * 64 + static_cast<size_t>(std::countr_zero(bits)));
                    bits &= bits - 1;
                }
            }
            changed_words.fill(0);
            reset_seen = false;
            return sum;
        }

        BlockMask to_visit{};
        bool any = false;
        for (size_t w = 0; w < BitWords; ++w) {
            const u64 m = (changed_words[w] | pend_bits[w]) & significant_mask[w];
            to_visit[w] = m;
            any |= (m != 0);
        }

        const auto stages =
            std::bit_cast<Gcn::ShaderStageEnable>(regs.CompactData()[stage_enable_word]);
        const u32 want_ls_hs = [&]() -> u32 {
            if (!stages.hs_en) {
                return 0u;
            }
            const size_t first = ls_hs_config_block * Gcn::RegDirty::BlockWords;
            const size_t off = ls_hs_config_word - first;
            const s16 sidx = special_block_idx[ls_hs_config_block];
            const u32 raw = regs.CompactData()[ls_hs_config_word];
            if (sidx < 0) {
                return raw;
            }
            const SpecialBlockMask& sm = special_masks[static_cast<size_t>(sidx)];
            return (raw & sm.keep[off]) | (raw != 0u ? sm.flag[off] : 0u);
        }();
        if (hashed[ls_hs_config_word] != want_ls_hs) {
            to_visit[ls_hs_config_block / 64] |= u64{1} << (ls_hs_config_block % 64);
            any = true;
        }

        const u32 want_prim = [&]() -> u32 {
            const u32 raw = regs.CompactData()[prim_type_word];
            if (!GameVkDirect::DynamicTopologyEnabled()) {
                return raw;
            }
            const bool aux_stages =
                stages.hs_en || stages.gs_en || stages.es_en || stages.ls_en;
            return u32(GameVkDirect::CanonicalPipelinePrimType(Gcn::PrimitiveType(raw), true,
                                                               aux_stages));
        }();
        if (hashed[prim_type_word] != want_prim) {
            to_visit[prim_type_block / 64] |= u64{1} << (prim_type_block % 64);
            any = true;
        }

        const u32 want_tmask = GameVkDirect::TmaskInPassActive()
                                   ? (PipelineStore::MotionPossibleFromRegs(regs) ? 1u : 0u)
                                   : regs.CompactData()[target_mask_word];
        if (hashed[target_mask_word] != want_tmask) {
            to_visit[target_mask_block / 64] |= u64{1} << (target_mask_block % 64);
            any = true;
        }

        if (any) {
            for (size_t w = 0; w < BitWords; ++w) {
                for (u64 bits = to_visit[w]; bits != 0; bits &= bits - 1) {
                    visit_block(w * 64 + static_cast<size_t>(std::countr_zero(bits)));
                }
            }
        }
        changed_words.fill(0);
        reset_seen = false;
        return sum;
    }

    static WhyStats stats;
    if (why) {
        for (size_t w = 0; w < Gcn::Regs::CompactNumWords; ++w) {
            if (!ignored.test(w) && !as_flag.test(w) && regs.CompactData()[w] != stats.last[w]) {
                ++stats.counts[w];
                stats.last[w] = regs.CompactData()[w];
            }
        }
        if ((++stats.updates & 0xFFFF) == 0) {
            std::vector<std::pair<u32, u32>> top;
            for (u32 w = 0; w < Gcn::Regs::CompactNumWords; ++w) {
                if (stats.counts[w]) {
                    top.emplace_back(stats.counts[w], w);
                }
            }
            std::sort(top.rbegin(), top.rend());
            std::printf("Pipeline memo why (%llu updates):", (unsigned long long)stats.updates);
            for (size_t i = 0; i < std::min<size_t>(24, top.size()); ++i) {
                std::printf(" %#x:%u", Gcn::CompactWordToPm4(top[i].second), top[i].first);
            }
            std::printf("\n");
            std::fill_n(stats.counts.get(), Gcn::Regs::CompactNumWords, 0u);
        }
    }
    const auto apply = [&](size_t block) {
        ++blocks_seen;
        u32* last = hashed.get() + block * Gcn::RegDirty::BlockWords;
        const u32* now_words = regs.CompactData() + block * Gcn::RegDirty::BlockWords;
        if (valid) {
            // Rewritten with the same words where selection looks (user data changes every draw).
            if ((DifferingWords(now_words, last) & ~ignore_masks[block]) == 0) {
                return;
            }
        }
        std::memcpy(last, now_words, Gcn::RegDirty::BlockWords * sizeof(u32));
        ++blocks_hashed;
        const Key now = BlockKey(regs, block);
        sum.low += now.low - blocks[block].low;
        sum.high += now.high - blocks[block].high;
        blocks[block] = now;
    };
    if (!valid) {
        sum = {};
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            blocks[block] = {};
            apply(block);
        }
        valid = true;
    } else if (pending.reset || reset_seen) {
        // CLEAR_STATE: any block may have changed; the unchanged ones are skipped by their words.
        ++resets;
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            apply(block);
        }
    } else {
        const BlockMask pend_bits = ExtractDirtyBlockWords<BitWords>(pending);
        for (size_t w = 0; w < BitWords; ++w) {
            for (u64 bits = changed_words[w] | pend_bits[w]; bits != 0; bits &= bits - 1) {
                const size_t block = w * 64 + static_cast<size_t>(std::countr_zero(bits));
                if (block < Gcn::RegDirty::NumBlocks) {
                    apply(block);
                }
            }
        }
    }
    changed_words.fill(0);
    reset_seen = false;
    if (why && (stats.updates & 63) == 0) {
        // The incremental key against a full one: blocks written without a dirty mark.
        Key full{};
        u32 stale = 0, first_stale = ~0u;
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            const Key k = BlockKey(regs, block);
            full.low += k.low;
            full.high += k.high;
            if (!(k == blocks[block])) {
                ++stale;
                first_stale = std::min<u32>(first_stale, u32(block));
                blocks[block] = k;
            }
        }
        if (stale) {
            static u32 told = 0;
            if (told++ < 20) {
                std::printf("Pipeline memo why: %u blocks changed without a mark (first %#x)\n",
                            stale, Gcn::CompactWordToPm4(first_stale * Gcn::RegDirty::BlockWords));
            }
            sum = full;
        }
        // Blocks whose content the previous frame never had.
        static std::unordered_set<u64> seen_now, seen_before;
        static u64 frame = 0;
        static std::vector<u32> novel(Gcn::RegDirty::NumBlocks);
        const u64 now_frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
        if (now_frame != frame) {
            frame = now_frame;
            seen_before.swap(seen_now);
            seen_now.clear();
            (void)0;
            if ((frame % 120) == 0) {
                std::vector<std::pair<u32, u32>> top;
                for (u32 b = 0; b < novel.size(); ++b) {
                    if (novel[b]) top.emplace_back(novel[b], b);
                }
                std::sort(top.rbegin(), top.rend());
                std::printf("Pipeline memo why: blocks new to the frame:");
                for (size_t i = 0; i < std::min<size_t>(12, top.size()); ++i) {
                    std::printf(" %#x:%u", Gcn::CompactWordToPm4(top[i].second * Gcn::RegDirty::BlockWords), top[i].first);
                }
                std::printf("\n");
                std::fill(novel.begin(), novel.end(), 0u);
            }
        }
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            const u64 tag = blocks[block].low ^ (u64(block) << 50);
            seen_now.insert(tag);
            if (!seen_before.empty() && !seen_before.contains(tag)) {
                ++novel[block];
            }
        }
    }
    return sum;
}

} // namespace Vulkan
