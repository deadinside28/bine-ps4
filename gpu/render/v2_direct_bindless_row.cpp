// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_direct_bindless_row.h"
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
#include "render/worker_command_stream.h"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#else
#include <windows.h>
#endif

#include "memory/chunk_epoch.h"
#include "shim/bb_env.h"

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
#include "render/bindless.h"
#include "render/pipeline.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#include "render/v2_ready_gpu_prep.h"
#endif

namespace Vulkan::V2DirectBindless {

namespace {

std::atomic<int> g_fast_override{-1};
std::atomic<bool> g_env_cached_ready{false};
std::atomic<bool> g_env_cached_value{false};

std::atomic<bool> g_bindless_gen_override_active{false};
std::atomic<u64> g_bindless_gen_override{0};

std::atomic<u64> g_global_invalidation_seq{1};
std::atomic<u32> g_obs_table_epoch{0};
std::atomic<u64> g_obs_inv_epoch{0};
std::atomic<u64> g_obs_bindless_gen{0};
std::atomic<bool> g_obs_seeded{false};

struct AtomicStats {
    std::atomic<u64> direct_template_hits{0};
    std::atomic<u64> direct_host_builds{0};
    std::atomic<u64> compute_fallbacks{0};
    std::atomic<u64> prep_bytes_saved{0};
    std::atomic<u64> compute_chunks_elided{0};
    std::atomic<u64> read_tick_calls_elided{0};
    std::atomic<u64> host_barriers_emitted{0};
};

AtomicStats g_stats{};

std::atomic<bool> g_host_rows_dirty{false};
std::atomic<u64> g_last_barrier_tick{0};

#ifdef BINE_DIRECT_BINDLESS_STANDALONE_TEST
std::atomic<StandaloneFlatRowBuilderFn> g_standalone_builder{nullptr};
std::atomic<void*> g_standalone_builder_ctx{nullptr};
#endif

// Heap-allocated slot state table: 0 bytes in PT_TLS!
struct ArenaSlotMeta {
    std::atomic<u64> packed_bounds{0};
};

struct ArenaSlotTable {
    static constexpr u32 kBitWords = GameVkDirect::kPrepCapacity / 64u;
    std::array<std::atomic<u64>, kBitWords> direct_ready_bits{};
    std::array<std::atomic<u64>, kBitWords> vram_dirty_bits{};
    std::unique_ptr<ArenaSlotMeta[]> slot_meta{
        std::make_unique<ArenaSlotMeta[]>(GameVkDirect::kPrepCapacity)};

    static constexpr u64 PackBounds(bool initialized, u16 flat_end, u16 core_end,
                                    u16 ext_end) noexcept {
        return (initialized ? (1ull << 63) : 0ull) | (u64(flat_end) << 32) |
               (u64(core_end) << 16) | u64(ext_end);
    }

    static constexpr void UnpackBounds(u64 packed, bool& initialized, u16& flat_end,
                                       u16& core_end, u16& ext_end) noexcept {
        initialized = (packed >> 63) != 0u;
        flat_end = static_cast<u16>((packed >> 32) & 0xFFFFu);
        core_end = static_cast<u16>((packed >> 16) & 0xFFFFu);
        ext_end = static_cast<u16>(packed & 0xFFFFu);
    }
};

ArenaSlotTable& GetArenaSlotTable() noexcept {
    static ArenaSlotTable* const table = new ArenaSlotTable();
    return *table;
}

// Per-thread heap cache registry using OS thread-specific key: literally 0 bytes in PT_TLS!
struct ThreadCacheRegistry {
    std::mutex mutex;
    std::vector<DirectBindlessTemplateCache*> caches;
#ifndef _WIN32
    pthread_key_t key{};
#else
    DWORD fls_index = FLS_OUT_OF_INDEXES;
#endif
};

ThreadCacheRegistry& GetRegistry() noexcept;

void DestroyThreadCacheCallback(void* ptr) noexcept {
    auto* const cache = static_cast<DirectBindlessTemplateCache*>(ptr);
    if (cache == nullptr) {
        return;
    }
    ThreadCacheRegistry& reg = GetRegistry();
    {
        std::scoped_lock lk{reg.mutex};
        auto it = std::find(reg.caches.begin(), reg.caches.end(), cache);
        if (it != reg.caches.end()) {
            reg.caches.erase(it);
        }
    }
    delete cache;
}

ThreadCacheRegistry& GetRegistry() noexcept {
    static ThreadCacheRegistry* const reg = [] {
        auto* r = new ThreadCacheRegistry();
#ifndef _WIN32
        (void)pthread_key_create(&r->key, &DestroyThreadCacheCallback);
#else
        r->fls_index = ::FlsAlloc(&DestroyThreadCacheCallback);
#endif
        return r;
    }();
    return *reg;
}

[[nodiscard]] inline u64 Mix64(u64 a, u64 b) noexcept {
    u64 x = a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2));
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

[[nodiscard]] u64 HashRowInputsFast(u64 material_hash,
                                    const std::array<u32, 16>& vs_ud,
                                    const std::array<u32, 16>& ps_ud,
                                    const std::array<u32, 8>& image_index,
                                    const std::array<u32, 8>& sampler_index,
                                    const std::array<u32, 4>& ps_image_index_ext,
                                    const std::array<u32, 4>& ps_sampler_index_ext,
                                    bool typed_hw, bool nested_srt) noexcept {
    u64 h = Mix64(0x44424C524F575636ull, material_hash);
    h ^= (typed_hw ? 0x100ull : 0ull) | (nested_srt ? 0x200ull : 0ull);
    for (std::size_t i = 0; i < 16; i += 2) {
        const u64 vw = u64(vs_ud[i]) | (u64(vs_ud[i + 1]) << 32);
        const u64 pw = u64(ps_ud[i]) | (u64(ps_ud[i + 1]) << 32);
        h = (h ^ vw) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ pw) * 0x94D049BB133111EBull;
    }
    for (std::size_t i = 0; i < 8; i += 2) {
        const u64 iw = u64(image_index[i]) | (u64(image_index[i + 1]) << 32);
        const u64 sw = u64(sampler_index[i]) | (u64(sampler_index[i + 1]) << 32);
        h = (h ^ iw) * 0xD6E8FEB86659FD93ull;
        h = (h ^ sw) * 0xA5A35625AA3F8129ull;
    }
    for (std::size_t i = 0; i < 4; i += 2) {
        const u64 iw = u64(ps_image_index_ext[i]) | (u64(ps_image_index_ext[i + 1]) << 32);
        const u64 sw = u64(ps_sampler_index_ext[i]) | (u64(ps_sampler_index_ext[i + 1]) << 32);
        h = (h ^ iw) * 0xD6E8FEB86659FD93ull;
        h = (h ^ sw) * 0xA5A35625AA3F8129ull;
    }
    h ^= h >> 31;
    return h;
}

#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
[[nodiscard]] u16 DiffUdMask(const std::array<u32, 16>& live,
                             const std::array<u32, 16>& ref, u16 used_mask) noexcept {
    u16 diff = 0;
    u32 m = used_mask;
    while (m != 0u) {
        const u32 s = static_cast<u32>(std::countr_zero(m));
        m &= m - 1u;
        if (live[s] != ref[s]) {
            diff |= static_cast<u16>(1u << s);
        }
    }
    return diff;
}

void ExtractPipelineSrtRanges(const Pipeline& pipeline,
                              const std::array<u32, 16>& vs_ud,
                              const std::array<u32, 16>& ps_ud,
                              u8& out_count,
                              bool& out_has_guest_roots,
                              std::array<u64, 8>& out_roots,
                              std::array<u32, 8>& out_sizes,
                              std::array<u64, 8>& out_epochs,
                              bool append_mode = false) noexcept {
    if (!append_mode) {
        out_count = 0;
        out_has_guest_roots = false;
    }
    const auto add_span = [&](u64 va, u32 bytes) noexcept {
        if (va == 0 || bytes == 0) {
            return;
        }
        out_has_guest_roots = true;
        const u64 end = va + bytes;
        if (end < va) {
            return;
        }
        const u64 chunk = va >> 16;
        if (((end - 1u) >> 16) == chunk) {
            for (u8 i = 0; i < out_count; ++i) {
                const u64 cur_end = out_roots[i] + out_sizes[i];
                if ((out_roots[i] >> 16) == chunk && ((cur_end - 1u) >> 16) == chunk) {
                    const u64 nb = std::min(out_roots[i], va);
                    const u64 ne = std::max(cur_end, end);
                    out_roots[i] = nb;
                    out_sizes[i] = static_cast<u32>(ne - nb);
                    return;
                }
            }
        }
        if (out_count < out_roots.size()) {
            out_roots[out_count] = va;
            out_sizes[out_count] = bytes;
            ++out_count;
        }
    };

    const auto scan_stage = [&](u32 stage, const std::array<u32, 16>& ud) noexcept {
        const u16 root_mask = pipeline.ReadyRootMask(stage);
        const auto root_bytes = pipeline.ReadyRootBytes(stage);
        const u32 rlim = static_cast<u32>(std::min<std::size_t>(15u, root_bytes.size()));
        for (u32 r = 0; r < rlim; ++r) {
            if ((root_mask & (1u << r)) != 0u && root_bytes[r] != 0u) {
                const u64 root_va =
                    (u64(ud[r]) | (u64(ud[r + 1u] & 0xFFFFu) << 32)) & 0xFFFFFFFFFFFFull;
                if (root_va != 0) {
                    add_span(root_va, root_bytes[r]);
                }
            }
        }
        for (const auto& d : pipeline.V2Descriptors(stage)) {
            if (d.kind != ShaderV2::DescriptorKind::StorageBuffer || d.table_mask == 0u) {
                continue;
            }
            const u32 words = std::min<u32>(d.dwords, 8u);
            for (u32 w = 0; w < words; ++w) {
                if ((d.table_mask & (1u << w)) != 0u && d.source[w] < 15u) {
                    const u64 tbl =
                        (u64(ud[d.source[w]]) | (u64(ud[d.source[w] + 1u] & 0xFFFFu) << 32)) &
                        0xFFFFFFFFFFFFull;
                    if (tbl != 0) {
                        add_span(tbl + d.table_offset[w], 4u);
                    }
                }
            }
        }
        for (const auto& ns : pipeline.ReadyNestedSrts(stage)) {
            if (ns.bytes != 0 && ns.root < 15u) {
                const u64 srt1 =
                    (u64(ud[ns.root]) | (u64(ud[ns.root + 1u] & 0xFFFFu) << 32)) &
                    0xFFFFFFFFFFFFull;
                if (srt1 != 0) {
                    add_span(srt1 + ns.ptr_offset, 8u);
                }
            }
        }
    };

    scan_stage(u32(Shader::SwStage::Vertex), vs_ud);
    scan_stage(u32(Shader::SwStage::Fragment), ps_ud);
    if (!pipeline.IsCompute() && pipeline.VertexPulled()) {
        const auto& fetch = static_cast<const GraphicsPipeline&>(pipeline).GetFetchShader();
        if (fetch.has_value()) {
            for (const auto& attr : fetch->attributes) {
                if (attr.sgpr_base < 15u) {
                    const u64 tbl =
                        (u64(vs_ud[attr.sgpr_base]) |
                         (u64(vs_ud[attr.sgpr_base + 1u] & 0xFFFFu) << 32)) &
                        0xFFFFFFFFFFFFull;
                    if (tbl != 0) {
                        add_span(tbl + u64(attr.dword_offset) * 4u, 16u);
                    }
                }
            }
        }
    }

    for (u8 i = 0; i < out_count; ++i) {
        out_epochs[i] = BbMem::ChunkEpoch::StampNow(out_roots[i], out_sizes[i]);
    }
}
#endif

void WriteCachedRowToDestination(const CachedDirectRow& entry, u32 arena_slot,
                                 Shader::AbiV2::ReadyGpuDrawRow* dst_ready_row) noexcept {
    u8* const dst = reinterpret_cast<u8*>(dst_ready_row);
    const u32 row_bytes = Shader::AbiV2::ReadyGpuRowBytes(false, entry.nested_srt);

    bool prev_init = false;
    u16 prev_flat_end = 512u;
    constexpr u16 core_bytes = sizeof(Shader::AbiV2::ReadyGpuDrawRow);
    u16 prev_core_end = core_bytes;
    u16 prev_ext_end = entry.nested_srt ? 384u : 0u;

    ArenaSlotMeta* meta = nullptr;
    if (arena_slot < GameVkDirect::kPrepCapacity) {
        ArenaSlotTable& tbl = GetArenaSlotTable();
        meta = &tbl.slot_meta[arena_slot];
        ArenaSlotTable::UnpackBounds(meta->packed_bounds.load(std::memory_order_acquire),
                                     prev_init, prev_flat_end, prev_core_end, prev_ext_end);
        if (!prev_init) {
            prev_flat_end = 512u;
            prev_core_end = core_bytes;
            prev_ext_end = entry.nested_srt ? 384u : 0u;
        }
    }

    // 1. Copy active prefix of ReadyFlatArgs [0 .. flat_active_bytes).
    if (entry.flat_active_bytes != 0u) {
        std::memcpy(dst, entry.data.data(), entry.flat_active_bytes);
    }
    if (prev_flat_end > entry.flat_active_bytes) {
        const u16 zero_end = std::min<u16>(prev_flat_end, 512u);
        std::memset(dst + entry.flat_active_bytes, 0, zero_end - entry.flat_active_bytes);
    }

    // 2. Copy active core tail [512 .. core_end_bytes) (vs_ud, ps_ud, image_index, sampler_index, pull).
    const u16 core_len = entry.core_end_bytes - 512u;
    std::memcpy(dst + 512u, entry.data.data() + 512u, core_len);
    const u16 core_limit = static_cast<u16>(
        std::min<u32>(Shader::AbiV2::ReadyGpuRowExtOffset(false), row_bytes));
    if (!prev_init || prev_core_end > entry.core_end_bytes) {
        const u16 zero_end = !prev_init ? core_limit : std::min<u16>(prev_core_end, core_limit);
        if (zero_end > entry.core_end_bytes) {
            std::memset(dst + entry.core_end_bytes, 0, zero_end - entry.core_end_bytes);
        }
    }
    // Always clear motion_param (offset 960, above pull[16]): for UI/non-motion shaders this word
    // carries the UI-edge parameter, and a reused arena slot written earlier by WriteInputMotionParam
    // or HostPrep would otherwise retain stale non-zero bytes and clip HUD quads in half.
    dst_ready_row->motion_param = 0u;
    dst_ready_row->ps_image_index_ext = entry.ps_image_index_ext;
    dst_ready_row->ps_sampler_index_ext = entry.ps_sampler_index_ext;

    // 3. Copy the active prefix of ReadyFlatExtArgs after the aligned core row.
    if (entry.nested_srt && row_bytes > core_bytes) {
        if (entry.ext_active_bytes != 0u) {
            std::memcpy(dst + core_bytes, entry.data.data() + core_bytes, entry.ext_active_bytes);
        }
        const u16 max_ext = prev_init ? std::min<u16>(prev_ext_end, 384u) : 384u;
        if (max_ext > entry.ext_active_bytes) {
            std::memset(dst + core_bytes + entry.ext_active_bytes, 0,
                        max_ext - entry.ext_active_bytes);
        }
    }

    if (meta != nullptr) {
        meta->packed_bounds.store(
            ArenaSlotTable::PackBounds(true, entry.flat_active_bytes, entry.core_end_bytes,
                                       entry.nested_srt ? entry.ext_active_bytes : 0u),
            std::memory_order_release);
    }
}

struct ShutdownReporter {
    ~ShutdownReporter() {
        const DirectBindlessStats st = GetStats();
        const bool any_non_zero =
            st.direct_template_hits != 0 || st.direct_host_builds != 0 ||
            st.compute_fallbacks != 0 || st.prep_bytes_saved != 0 ||
            st.compute_chunks_elided != 0 || st.read_tick_calls_elided != 0;
        if (any_non_zero || bb_env_on("BB_GAME_VK_DIRECT_REPORT") != 0) {
            PrintReport(true);
        }
    }
};

ShutdownReporter g_shutdown_reporter{};

} // namespace

bool FastEnabled() noexcept {
    const int ov = g_fast_override.load(std::memory_order_acquire);
    if (ov >= 0) {
        return ov != 0;
    }
    if (g_env_cached_ready.load(std::memory_order_acquire)) {
        return g_env_cached_value.load(std::memory_order_relaxed);
    }
    const bool val = bb_env_on("BB_V2_DIRECT_BINDLESS_FAST") != 0;
    g_env_cached_value.store(val, std::memory_order_relaxed);
    g_env_cached_ready.store(true, std::memory_order_release);
    return val;
}

void SetFastEnabledForTest(int mode_override) noexcept {
    if (mode_override < 0) {
        g_env_cached_ready.store(false, std::memory_order_release);
        g_fast_override.store(-1, std::memory_order_release);
        (void)FastEnabled();
    } else {
        g_fast_override.store(mode_override != 0 ? 1 : 0, std::memory_order_release);
    }
}

u64 CurrentBindlessGen() noexcept {
    if (g_bindless_gen_override_active.load(std::memory_order_acquire)) {
        return g_bindless_gen_override.load(std::memory_order_acquire);
    }
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    const u64 rel = Bindless::ReleaseEpoch();
    const u64 del = V2Ready::GpuPrepDeletedSnapshot();
    return Mix64(rel + 1ull, del + 1ull);
#else
    return g_bindless_gen_override.load(std::memory_order_acquire);
#endif
}

void SetBindlessGenForTest(u64 gen_override, bool active) noexcept {
    g_bindless_gen_override.store(gen_override, std::memory_order_release);
    g_bindless_gen_override_active.store(active, std::memory_order_release);
}

u32 DirectBindlessTemplateCache::SetIndex(const DirectBindlessTemplateKey& key,
                                          u64 effective_ud_hash) noexcept {
    u64 h = Mix64(key.pipeline_id, effective_ud_hash);
    h = Mix64(h, (u64(key.table_epoch) << 32) ^ key.bindless_gen);
    return static_cast<u32>((h ^ (h >> 16)) & (kNumSets - 1u));
}

const CachedDirectRow* DirectBindlessTemplateCache::Lookup(
    const DirectBindlessTemplateKey& key, u64 effective_ud_hash, u64 invalidation_epoch,
    u64 resolve_snapshot, u64 cpu_change_epoch, u64 gpu_written_ver, bool typed_hw,
    bool nested_srt, const std::array<u32, 16>& vs_ud, const std::array<u32, 16>& ps_ud,
    const std::array<u32, 8>& image_index,
    const std::array<u32, 8>& sampler_index,
    const std::array<u32, 4>& ps_image_index_ext,
    const std::array<u32, 4>& ps_sampler_index_ext) noexcept {
    const u32 set_idx = SetIndex(key, effective_ud_hash);
    auto& ways = entries_[set_idx];
    const u8 first_way = mru_way_[set_idx] & 1u;
    for (u32 probe = 0; probe < kNumWays; ++probe) {
        const u8 w = static_cast<u8>((first_way + probe) & 1u);
        CachedDirectRow& e = ways[w];
        if (e.stamp != current_stamp_ || e.effective_ud_hash != effective_ud_hash ||
            !(e.key == key) || e.invalidation_epoch != invalidation_epoch ||
            e.resolve_snapshot != resolve_snapshot || e.gpu_written_ver != gpu_written_ver ||
            e.typed_hw != typed_hw || e.nested_srt != nested_srt || e.vs_ud != vs_ud ||
            e.ps_ud != ps_ud || e.image_index != image_index || e.sampler_index != sampler_index ||
            e.ps_image_index_ext != ps_image_index_ext ||
            e.ps_sampler_index_ext != ps_sampler_index_ext) {
            continue;
        }
        if (e.cpu_change_epoch != cpu_change_epoch) {
            if (e.srt_root_count == 0u && e.has_guest_roots) {
                e.stamp = 0u;
                continue;
            }
            bool srt_ok = true;
            for (u8 k = 0; k < e.srt_root_count; ++k) {
                if (e.srt_roots[k] != 0 &&
                    !BbMem::ChunkEpoch::StampHolds(e.srt_epochs[k], e.srt_roots[k],
                                                   e.srt_sizes[k])) {
                    srt_ok = false;
                    break;
                }
            }
            if (!srt_ok) {
                e.stamp = 0u;
                continue;
            }
            e.cpu_change_epoch = cpu_change_epoch;
        }
        mru_way_[set_idx] = w;
        return &e;
    }
    return nullptr;
}

CachedDirectRow& DirectBindlessTemplateCache::AllocateSlot(
    const DirectBindlessTemplateKey& key, u64 effective_ud_hash) noexcept {
    const u32 set_idx = SetIndex(key, effective_ud_hash);
    auto& ways = entries_[set_idx];
    u8 victim = 0u;
    if (ways[0].stamp != current_stamp_) {
        victim = 0u;
    } else if (ways[1].stamp != current_stamp_) {
        victim = 1u;
    } else {
        victim = static_cast<u8>((mru_way_[set_idx] ^ 1u) & 1u);
    }
    mru_way_[set_idx] = victim;
    return ways[victim];
}

DirectBindlessTemplateCache::PipelineBaseMemo* DirectBindlessTemplateCache::FindBaseMemo(
    const Pipeline* pipeline, u64 pipeline_id, bool typed_hw, bool nested_srt, u32 table_epoch,
    u64 invalidation_epoch, u64 resolve_snapshot, u64 cpu_change_epoch,
    u64 gpu_written_ver) noexcept {
    for (auto& m : base_memos_) {
        if (m.valid && m.pipeline == pipeline && m.pipeline_id == pipeline_id &&
            m.typed_hw == typed_hw && m.nested_srt == nested_srt &&
            m.table_epoch == table_epoch && m.invalidation_epoch == invalidation_epoch &&
            m.resolve_snapshot == resolve_snapshot && m.cpu_change_epoch == cpu_change_epoch &&
            m.gpu_written_ver == gpu_written_ver) {
            return &m;
        }
    }
    return nullptr;
}

DirectBindlessTemplateCache::PipelineBaseMemo& DirectBindlessTemplateCache::AcquireBaseMemoSlot(
    const Pipeline* pipeline, u64 pipeline_id) noexcept {
    for (auto& m : base_memos_) {
        if (m.valid && m.pipeline == pipeline && m.pipeline_id == pipeline_id) {
            return m;
        }
    }
    for (auto& m : base_memos_) {
        if (!m.valid) {
            return m;
        }
    }
    PipelineBaseMemo& slot = base_memos_[next_base_memo_ & (kBaseMemoSlots - 1u)];
    ++next_base_memo_;
    return slot;
}

DirectBindlessTemplateCache& GetThreadTemplateCache() noexcept {
    ThreadCacheRegistry& reg = GetRegistry();
#ifndef _WIN32
    if (auto* existing =
            static_cast<DirectBindlessTemplateCache*>(pthread_getspecific(reg.key))) {
        return *existing;
    }
    auto* created = new DirectBindlessTemplateCache();
    (void)pthread_setspecific(reg.key, created);
#else
    if (auto* existing =
            static_cast<DirectBindlessTemplateCache*>(::FlsGetValue(reg.fls_index))) {
        return *existing;
    }
    auto* created = new DirectBindlessTemplateCache();
    (void)::FlsSetValue(reg.fls_index, created);
#endif
    {
        std::scoped_lock lk{reg.mutex};
        reg.caches.push_back(created);
    }
    return *created;
}

void InvalidateAllTemplateCaches() noexcept {
    g_global_invalidation_seq.fetch_add(1ull, std::memory_order_acq_rel);
}

void SyncObservedEpochs(u32 table_epoch, u64 invalidation_epoch, u64 bindless_gen) noexcept {
    if (!g_obs_seeded.load(std::memory_order_acquire)) {
        g_obs_table_epoch.store(table_epoch, std::memory_order_relaxed);
        g_obs_inv_epoch.store(invalidation_epoch, std::memory_order_relaxed);
        g_obs_bindless_gen.store(bindless_gen, std::memory_order_relaxed);
        g_obs_seeded.store(true, std::memory_order_release);
        return;
    }
    const u32 prev_te = g_obs_table_epoch.load(std::memory_order_relaxed);
    const u64 prev_ie = g_obs_inv_epoch.load(std::memory_order_relaxed);
    const u64 prev_bg = g_obs_bindless_gen.load(std::memory_order_relaxed);
    if (prev_te != table_epoch || prev_ie != invalidation_epoch || prev_bg != bindless_gen) {
        g_obs_table_epoch.store(table_epoch, std::memory_order_relaxed);
        g_obs_inv_epoch.store(invalidation_epoch, std::memory_order_relaxed);
        g_obs_bindless_gen.store(bindless_gen, std::memory_order_relaxed);
        InvalidateAllTemplateCaches();
    }
}

#ifdef BINE_DIRECT_BINDLESS_STANDALONE_TEST
void SetStandaloneFlatRowBuilderForTest(StandaloneFlatRowBuilderFn fn, void* user_ctx) noexcept {
    g_standalone_builder_ctx.store(user_ctx, std::memory_order_release);
    g_standalone_builder.store(fn, std::memory_order_release);
}
#endif

bool TryEmitDirectBindlessRow(DirectBindlessTemplateCache& cache,
                              const DirectEmitParams& params,
                              Shader::AbiV2::ReadyGpuDrawRow* dst_ready_row,
                              DirectEmitResult* out_result) noexcept {
    if (out_result != nullptr) {
        *out_result = {};
    }
    if (!FastEnabled()) {
        return false;
    }

    SyncObservedEpochs(params.table_epoch, params.invalidation_epoch, params.bindless_gen);
    const u64 global_inv_seq = g_global_invalidation_seq.load(std::memory_order_acquire);
    cache.SyncEpochs(params.table_epoch, params.invalidation_epoch, params.bindless_gen,
                     global_inv_seq);

#ifdef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    const bool has_builder =
        params.pipeline != nullptr ||
        g_standalone_builder.load(std::memory_order_acquire) != nullptr;
#else
    const bool has_builder = params.pipeline != nullptr;
#endif

    if (!params.host_ok || dst_ready_row == nullptr || !has_builder) {
        g_stats.compute_fallbacks.fetch_add(1ull, std::memory_order_relaxed);
        if (params.arena_slot != kNoArenaSlot) {
            MarkSlotDirectReady(params.arena_slot, false);
            NoteArenaSlotFallback(params.arena_slot);
        }
        return false;
    }

    std::array<u32, 16> vs_ud_full{};
    std::array<u32, 16> ps_ud_full{};
    std::copy_n(params.vs_ud.begin(), std::min(params.vs_ud.size(), vs_ud_full.size()),
                vs_ud_full.begin());
    std::copy_n(params.ps_ud.begin(), std::min(params.ps_ud.size(), ps_ud_full.size()),
                ps_ud_full.begin());

    const u64 eff_pid = params.pipeline_id != 0
                            ? params.pipeline_id
                            : static_cast<u64>(reinterpret_cast<uintptr_t>(params.pipeline));
    const DirectBindlessTemplateKey key{
        .pipeline_id = eff_pid,
        .material_hash = params.material_hash,
        .table_epoch = params.table_epoch,
        .bindless_gen = params.bindless_gen,
    };
    const u64 eff_ud_hash = HashRowInputsFast(params.material_hash, vs_ud_full, ps_ud_full,
                                              params.image_index, params.sampler_index,
                                              params.ps_image_index_ext,
                                              params.ps_sampler_index_ext,
                                              params.typed_hw, params.nested_srt);

    if (const CachedDirectRow* hit = cache.Lookup(
            key, eff_ud_hash, params.invalidation_epoch, params.resolve_snapshot,
            params.cpu_change_epoch, params.gpu_written_ver, params.typed_hw, params.nested_srt,
            vs_ud_full, ps_ud_full, params.image_index, params.sampler_index,
            params.ps_image_index_ext, params.ps_sampler_index_ext)) {
        WriteCachedRowToDestination(*hit, params.arena_slot, dst_ready_row);
        if (params.arena_slot != kNoArenaSlot) {
            MarkSlotDirectReady(params.arena_slot, true);
        }
        NoteHostRowWritten();
        g_stats.direct_template_hits.fetch_add(1ull, std::memory_order_relaxed);
        g_stats.prep_bytes_saved.fetch_add(sizeof(Shader::AbiV2::ReadyGpuPrepInput),
                                           std::memory_order_relaxed);
        if (out_result != nullptr) {
            *out_result = DirectEmitResult{
                .emitted = true,
                .template_hit = true,
                .direct_ready = true,
                .active_bytes = hit->active_bytes,
            };
        }
        return true;
    }

    // Template miss with host_ok == true: assemble ReadyFlatArgs (+ pull + ext) once on host.
    Shader::AbiV2::ReadyFlatArgs built_flat{};
    std::array<Shader::AbiV2::ReadyFlatPullAttr, Shader::AbiV2::ReadyFlatPullAttrCount>
        built_pull{};
    Shader::AbiV2::ReadyFlatExtArgs built_ext{};
    std::span<Shader::AbiV2::ReadyFlatPullAttr> pull_span =
        params.typed_hw ? std::span<Shader::AbiV2::ReadyFlatPullAttr>{built_pull}
                        : std::span<Shader::AbiV2::ReadyFlatPullAttr>{};
    Shader::AbiV2::ReadyFlatExtArgs* const ext_ptr = params.nested_srt ? &built_ext : nullptr;

    V2Ready::DirectFlatBuildResult build_res{};
#ifdef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    if (const auto fn = g_standalone_builder.load(std::memory_order_acquire)) {
        build_res = fn(g_standalone_builder_ctx.load(std::memory_order_acquire), params,
                       built_flat, pull_span, ext_ptr);
    }
#else
    bool used_delta = false;
    if (params.allow_row_delta && params.pipeline != nullptr) {
        if (auto* base = cache.FindBaseMemo(
                params.pipeline, eff_pid, params.typed_hw, params.nested_srt, params.table_epoch,
                params.invalidation_epoch, params.resolve_snapshot, params.cpu_change_epoch,
                params.gpu_written_ver)) {
            if (base->dep_map != nullptr && base->dep_map->valid) {
                const u16 diff_vs =
                    DiffUdMask(vs_ud_full, base->vs_ud, base->dep_map->used_vs_mask);
                const u16 diff_ps =
                    DiffUdMask(ps_ud_full, base->ps_ud, base->dep_map->used_ps_mask);
                std::span<Shader::AbiV2::ReadyFlatPullAttr> base_pull_span =
                    params.typed_hw ? std::span<Shader::AbiV2::ReadyFlatPullAttr>{base->pull}
                                    : std::span<Shader::AbiV2::ReadyFlatPullAttr>{};
                Shader::AbiV2::ReadyFlatExtArgs* const base_ext_ptr =
                    params.nested_srt ? &base->ext : nullptr;
                build_res = V2Ready::UpdateDirectFlatRowDelta(
                    params.buffer_cache, *params.pipeline, *base->dep_map, diff_vs, diff_ps,
                    vs_ud_full, ps_ud_full, base->flat, base_pull_span, base_ext_ptr);
                base->vs_ud = vs_ud_full;
                base->ps_ud = ps_ud_full;
                if (build_res.all_resolved) {
                    built_flat = base->flat;
                    if (params.typed_hw) {
                        built_pull = base->pull;
                    }
                    if (params.nested_srt) {
                        built_ext = base->ext;
                    }
                    used_delta = true;
                } else {
                    base->valid = false;
                }
            }
        }
    }
    if (!used_delta) {
        build_res = V2Ready::BuildDirectFlatRow(params.buffer_cache, *params.pipeline, vs_ud_full,
                                                ps_ud_full, built_flat, pull_span, ext_ptr);
        if (build_res.all_resolved && params.allow_row_delta && params.pipeline != nullptr) {
            auto& base = cache.AcquireBaseMemoSlot(params.pipeline, eff_pid);
            if (!base.valid || base.dep_map == nullptr || base.pipeline != params.pipeline ||
                base.typed_hw != params.typed_hw || base.nested_srt != params.nested_srt) {
                base.dep_map = &V2Ready::GetCachedFlatRowDepMap(*params.pipeline, params.typed_hw,
                                                                params.nested_srt);
            }
            base.valid = base.dep_map->valid;
            base.pipeline = params.pipeline;
            base.pipeline_id = eff_pid;
            base.typed_hw = params.typed_hw;
            base.nested_srt = params.nested_srt;
            base.table_epoch = params.table_epoch;
            base.invalidation_epoch = params.invalidation_epoch;
            base.resolve_snapshot = params.resolve_snapshot;
            base.cpu_change_epoch = params.cpu_change_epoch;
            base.gpu_written_ver = params.gpu_written_ver;
            base.flat_active_bytes = build_res.flat_active_bytes;
            base.pull_active_bytes = build_res.pull_active_bytes;
            base.ext_active_bytes = build_res.ext_active_bytes;
            base.vs_ud = vs_ud_full;
            base.ps_ud = ps_ud_full;
            base.flat = built_flat;
            base.pull = built_pull;
            base.ext = built_ext;
        }
    }
#endif

    if (!build_res.all_resolved) {
        g_stats.compute_fallbacks.fetch_add(1ull, std::memory_order_relaxed);
        if (params.arena_slot != kNoArenaSlot) {
            MarkSlotDirectReady(params.arena_slot, false);
            NoteArenaSlotFallback(params.arena_slot);
        }
        return false;
    }

    CachedDirectRow& stored = cache.AllocateSlot(key, eff_ud_hash);
    stored.stamp = cache.CurrentStamp();
    stored.key = key;
    stored.effective_ud_hash = eff_ud_hash;
    stored.invalidation_epoch = params.invalidation_epoch;
    stored.resolve_snapshot = params.resolve_snapshot;
    stored.cpu_change_epoch = params.cpu_change_epoch;
    stored.gpu_written_ver = params.gpu_written_ver;
    stored.typed_hw = params.typed_hw;
    stored.nested_srt = params.nested_srt;
    stored.flat_active_bytes = std::min<u16>(build_res.flat_active_bytes, 512u);
    const u16 eff_pull_bytes =
        params.typed_hw ? std::min<u16>(build_res.pull_active_bytes, 256u) : 0u;
    stored.core_end_bytes = static_cast<u16>(704u + eff_pull_bytes);
    stored.ext_active_bytes =
        params.nested_srt ? std::min<u16>(build_res.ext_active_bytes, 384u) : 0u;
    stored.active_bytes = static_cast<u16>(
        stored.flat_active_bytes + (stored.core_end_bytes - 512u) + stored.ext_active_bytes);
    stored.vs_ud = vs_ud_full;
    stored.ps_ud = ps_ud_full;
    stored.image_index = params.image_index;
    stored.sampler_index = params.sampler_index;
    stored.ps_image_index_ext = params.ps_image_index_ext;
    stored.ps_sampler_index_ext = params.ps_sampler_index_ext;

    stored.has_guest_roots = (params.srt_root_count != 0u);
    if (params.srt_root_count != 0u) {
        stored.srt_root_count = std::min<u8>(params.srt_root_count, u8(stored.srt_roots.size()));
        stored.srt_roots = params.srt_roots;
        stored.srt_sizes = params.srt_sizes;
        if (params.srt_epochs_precomputed) {
            stored.srt_epochs = params.srt_epochs;
        } else {
            for (u8 k = 0; k < stored.srt_root_count; ++k) {
                stored.srt_epochs[k] =
                    stored.srt_roots[k] != 0
                        ? BbMem::ChunkEpoch::StampNow(stored.srt_roots[k], stored.srt_sizes[k])
                        : 0ull;
            }
        }
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
        if (params.pipeline != nullptr) {
            ExtractPipelineSrtRanges(*params.pipeline, vs_ud_full, ps_ud_full,
                                     stored.srt_root_count, stored.has_guest_roots,
                                     stored.srt_roots, stored.srt_sizes, stored.srt_epochs, true);
        }
#endif
    } else {
        stored.srt_root_count = 0u;
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
        if (params.pipeline != nullptr) {
            ExtractPipelineSrtRanges(*params.pipeline, vs_ud_full, ps_ud_full,
                                     stored.srt_root_count, stored.has_guest_roots,
                                     stored.srt_roots, stored.srt_sizes, stored.srt_epochs, false);
        }
#endif
    }

    // Materialize natural binary ReadyGpuDrawRow image into stored.data.
    std::memset(stored.data.data(), 0,
                Shader::AbiV2::ReadyGpuRowBytes(false, params.nested_srt));
    auto* const row_img = reinterpret_cast<Shader::AbiV2::ReadyGpuDrawRow*>(stored.data.data());
    row_img->flat = built_flat;
    row_img->vs_ud = vs_ud_full;
    row_img->ps_ud = ps_ud_full;
    row_img->image_index = params.image_index;
    row_img->sampler_index = params.sampler_index;
    if (params.typed_hw && eff_pull_bytes != 0u) {
        std::memcpy(row_img->pull.data(), built_pull.data(), eff_pull_bytes);
    }
    row_img->motion_param = 0u;
    row_img->ps_image_index_ext = params.ps_image_index_ext;
    row_img->ps_sampler_index_ext = params.ps_sampler_index_ext;
    if (params.nested_srt && stored.ext_active_bytes != 0u) {
        std::memcpy(stored.data.data() + Shader::AbiV2::ReadyGpuRowExtOffset(false), &built_ext,
                    stored.ext_active_bytes);
    }

    WriteCachedRowToDestination(stored, params.arena_slot, dst_ready_row);
    if (params.arena_slot != kNoArenaSlot) {
        MarkSlotDirectReady(params.arena_slot, true);
    }
    NoteHostRowWritten();
    g_stats.direct_host_builds.fetch_add(1ull, std::memory_order_relaxed);
    g_stats.prep_bytes_saved.fetch_add(sizeof(Shader::AbiV2::ReadyGpuPrepInput),
                                       std::memory_order_relaxed);
    if (out_result != nullptr) {
        *out_result = DirectEmitResult{
            .emitted = true,
            .template_hit = false,
            .direct_ready = true,
            .active_bytes = stored.active_bytes,
        };
    }
    return true;
}

bool TryEmitDirectBindlessRow(const DirectEmitParams& params,
                              Shader::AbiV2::ReadyGpuDrawRow* dst_ready_row,
                              DirectEmitResult* out_result) noexcept {
    return TryEmitDirectBindlessRow(GetThreadTemplateCache(), params, dst_ready_row, out_result);
}

void MarkSlotDirectReady(u32 slot, bool direct_ready) noexcept {
    if (slot >= GameVkDirect::kPrepCapacity) {
        return;
    }
    ArenaSlotTable& tbl = GetArenaSlotTable();
    const u32 word = slot >> 6u;
    const u64 bit = 1ull << (slot & 63u);
    if (direct_ready) {
        tbl.vram_dirty_bits[word].fetch_or(bit, std::memory_order_release);
        tbl.direct_ready_bits[word].fetch_or(bit, std::memory_order_release);
    } else {
        tbl.direct_ready_bits[word].fetch_and(~bit, std::memory_order_release);
        tbl.vram_dirty_bits[word].fetch_and(~bit, std::memory_order_release);
    }
}

bool IsSlotDirectReady(u32 slot) noexcept {
    if (slot >= GameVkDirect::kPrepCapacity) {
        return false;
    }
    const ArenaSlotTable& tbl = GetArenaSlotTable();
    return (tbl.direct_ready_bits[slot >> 6u].load(std::memory_order_acquire) &
            (1ull << (slot & 63u))) != 0ull;
}

bool ConsumeSlotDirectVramDirty(u32 slot) noexcept {
    if (slot >= GameVkDirect::kPrepCapacity) {
        return false;
    }
    ArenaSlotTable& tbl = GetArenaSlotTable();
    const u32 word = slot >> 6u;
    const u64 bit = 1ull << (slot & 63u);
    if ((tbl.vram_dirty_bits[word].load(std::memory_order_acquire) & bit) == 0ull) {
        return false;
    }
    return (tbl.vram_dirty_bits[word].fetch_and(~bit, std::memory_order_acq_rel) & bit) != 0ull;
}

bool HasAnyDirectVramDirty(std::span<const GameVkDirect::SlotChunk> chunks) noexcept {
    const ArenaSlotTable& tbl = GetArenaSlotTable();
    for (const GameVkDirect::SlotChunk& chunk : chunks) {
        for (u32 k = 0; k < chunk.count; ++k) {
            const u32 s = chunk.first_slot + k;
            if (s < GameVkDirect::kPrepCapacity &&
                (tbl.vram_dirty_bits[s >> 6u].load(std::memory_order_acquire) &
                 (1ull << (s & 63u))) != 0ull) {
                return true;
            }
        }
    }
    return false;
}

void NoteArenaSlotFallback(u32 slot) noexcept {
    if (slot >= GameVkDirect::kPrepCapacity) {
        return;
    }
    ArenaSlotTable& tbl = GetArenaSlotTable();
    tbl.slot_meta[slot].packed_bounds.store(
        ArenaSlotTable::PackBounds(true, 512u, sizeof(Shader::AbiV2::ReadyGpuDrawRow), 384u), std::memory_order_release);
}

void ResetArenaSlotTrackingForTest() noexcept {
    ArenaSlotTable& tbl = GetArenaSlotTable();
    for (auto& w : tbl.direct_ready_bits) {
        w.store(0ull, std::memory_order_relaxed);
    }
    for (auto& w : tbl.vram_dirty_bits) {
        w.store(0ull, std::memory_order_relaxed);
    }
    for (u32 i = 0; i < GameVkDirect::kPrepCapacity; ++i) {
        tbl.slot_meta[i].packed_bounds.store(0ull, std::memory_order_relaxed);
    }
    g_host_rows_dirty.store(false, std::memory_order_relaxed);
    g_last_barrier_tick.store(0ull, std::memory_order_relaxed);
    g_obs_seeded.store(false, std::memory_order_relaxed);
}

void FilterAndCoalesceComputeChunks(
    std::span<const GameVkDirect::SlotChunk> input_chunks,
    std::vector<GameVkDirect::SlotChunk>& out_compute_chunks,
    std::vector<GameVkDirect::SlotChunk>* out_retire_chunks, bool coalesce) noexcept {
    out_compute_chunks.clear();
    if (out_retire_chunks != nullptr) {
        out_retire_chunks->clear();
        out_retire_chunks->reserve(input_chunks.size());
    }
    if (input_chunks.empty()) {
        return;
    }

    const bool fast_on = FastEnabled();
    std::vector<GameVkDirect::SlotChunk> coalesce_input;
    auto& remaining = coalesce ? coalesce_input : out_compute_chunks;
    remaining.reserve(input_chunks.size());
    u64 elided_chunks = 0;

    for (const GameVkDirect::SlotChunk& chunk : input_chunks) {
        if (chunk.count == 0u) {
            continue;
        }
        if (out_retire_chunks != nullptr) {
            // Preserve the full chunk range so TrackSubmittedRange / DeferSpanRetire retires every
            // allocated slot cleanly when its GPU retire_tick completes.
            out_retire_chunks->push_back(chunk);
        }
        if (!fast_on) {
            remaining.push_back(chunk);
            continue;
        }
        u32 run_start = 0u;
        u32 run_len = 0u;
        bool any_compute_slot = false;
        for (u32 k = 0; k < chunk.count; ++k) {
            const u32 s = chunk.first_slot + k;
            if (IsSlotDirectReady(s)) {
                if (run_len != 0u) {
                    remaining.push_back(GameVkDirect::SlotChunk{run_start, run_len});
                    run_len = 0u;
                }
            } else {
                any_compute_slot = true;
                if (run_len == 0u) {
                    run_start = s;
                }
                ++run_len;
            }
        }
        if (run_len != 0u) {
            remaining.push_back(GameVkDirect::SlotChunk{run_start, run_len});
        }
        if (!any_compute_slot) {
            ++elided_chunks;
        }
    }

    if (elided_chunks != 0u) {
        g_stats.compute_chunks_elided.fetch_add(elided_chunks, std::memory_order_relaxed);
    }
    if (coalesce) {
        GameVkDirect::CoalesceSlotChunks(remaining, out_compute_chunks);
    }
}

vk::MemoryBarrier2 BuildHostToGraphicsBarrier(bool include_transfer) noexcept {
    vk::PipelineStageFlags2 src_stage = vk::PipelineStageFlagBits2::eHost;
    vk::AccessFlags2 src_access = vk::AccessFlagBits2::eHostWrite;
    if (include_transfer) {
        src_stage |= vk::PipelineStageFlagBits2::eTransfer;
        src_access |= vk::AccessFlagBits2::eTransferWrite;
    }
    return vk::MemoryBarrier2{
        .srcStageMask = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllGraphics,
        .dstAccessMask =
            vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eUniformRead,
    };
}

void NoteHostRowWritten() noexcept {
    if (!g_host_rows_dirty.load(std::memory_order_relaxed)) {
        g_host_rows_dirty.store(true, std::memory_order_release);
    }
}

bool HasPendingHostRowWrites() noexcept {
    return g_host_rows_dirty.load(std::memory_order_acquire);
}

bool ConsumePendingHostRowWritesForBatch(u64 batch_tick) noexcept {
    if (!g_host_rows_dirty.load(std::memory_order_acquire)) {
        return false;
    }
    if (!g_host_rows_dirty.exchange(false, std::memory_order_acq_rel)) {
        return false;
    }
    if (batch_tick != 0u) {
        g_last_barrier_tick.store(batch_tick, std::memory_order_release);
    }
    g_stats.host_barriers_emitted.fetch_add(1ull, std::memory_order_relaxed);
    return true;
}

void EmitHostWriteBarrier(vk::CommandBuffer cmd, bool include_transfer) noexcept {
    if (!cmd) {
        return;
    }
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    const vk::MemoryBarrier2 barrier = BuildHostToGraphicsBarrier(include_transfer);
    cmd.pipelineBarrier2({.memoryBarrierCount = 1u, .pMemoryBarriers = &barrier});
#else
    (void)include_transfer;
#endif
}

void EnsurePrimaryPrologueBarrier(vk::CommandBuffer prologue_cmd) noexcept {
    if (!prologue_cmd) {
        return;
    }
    EmitHostWriteBarrier(prologue_cmd, false);
    g_stats.host_barriers_emitted.fetch_add(1ull, std::memory_order_relaxed);
}

bool EnsurePrimaryPrologueBarrier(GameVkDirect::WorkerCommandStream& stream) noexcept {
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    if (!GameVkDirect::EnsurePrimaryStreamHostBarrier(stream)) {
        return false;
    }
    g_stats.host_barriers_emitted.fetch_add(1ull, std::memory_order_relaxed);
    return true;
#else
    (void)stream;
    return false;
#endif
}

void FlushBatchHostWriteBarrier(Scheduler* scheduler, u64 tick) noexcept {
#ifndef BINE_DIRECT_BINDLESS_STANDALONE_TEST
    if (!FastEnabled() || scheduler == nullptr) {
        return;
    }
    if (scheduler->IsRendering()) {
        return;
    }
    if (!ConsumePendingHostRowWritesForBatch(tick)) {
        return;
    }
    scheduler->Record([](vk::CommandBuffer cmd) { EmitHostWriteBarrier(cmd, false); });
#else
    (void)scheduler;
    if (FastEnabled()) {
        (void)ConsumePendingHostRowWritesForBatch(tick);
    }
#endif
}

void NoteComputeChunkElided(u64 count) noexcept {
    if (count != 0u) {
        g_stats.compute_chunks_elided.fetch_add(count, std::memory_order_relaxed);
    }
}

void NoteReadTickCallElided(u64 count) noexcept {
    if (count != 0u) {
        g_stats.read_tick_calls_elided.fetch_add(count, std::memory_order_relaxed);
    }
}

DirectBindlessStats GetStats() noexcept {
    return DirectBindlessStats{
        .direct_template_hits = g_stats.direct_template_hits.load(std::memory_order_relaxed),
        .direct_host_builds = g_stats.direct_host_builds.load(std::memory_order_relaxed),
        .compute_fallbacks = g_stats.compute_fallbacks.load(std::memory_order_relaxed),
        .prep_bytes_saved = g_stats.prep_bytes_saved.load(std::memory_order_relaxed),
        .compute_chunks_elided = g_stats.compute_chunks_elided.load(std::memory_order_relaxed),
        .read_tick_calls_elided = g_stats.read_tick_calls_elided.load(std::memory_order_relaxed),
        .host_barriers_emitted = g_stats.host_barriers_emitted.load(std::memory_order_relaxed),
    };
}

void ResetStats() noexcept {
    g_stats.direct_template_hits.store(0ull, std::memory_order_relaxed);
    g_stats.direct_host_builds.store(0ull, std::memory_order_relaxed);
    g_stats.compute_fallbacks.store(0ull, std::memory_order_relaxed);
    g_stats.prep_bytes_saved.store(0ull, std::memory_order_relaxed);
    g_stats.compute_chunks_elided.store(0ull, std::memory_order_relaxed);
    g_stats.read_tick_calls_elided.store(0ull, std::memory_order_relaxed);
    g_stats.host_barriers_emitted.store(0ull, std::memory_order_relaxed);
}

void PrintReport(bool force) noexcept {
    if (!force && bb_env_on("BB_GAME_VK_DIRECT_REPORT") == 0) {
        return;
    }
    const DirectBindlessStats st = GetStats();
    std::fprintf(stderr,
                 "[V2DirectBindless] direct_template_hits=%llu direct_host_builds=%llu "
                 "compute_fallbacks=%llu prep_bytes_saved=%llu compute_chunks_elided=%llu "
                 "read_tick_calls_elided=%llu host_barriers=%llu\n",
                 static_cast<unsigned long long>(st.direct_template_hits),
                 static_cast<unsigned long long>(st.direct_host_builds),
                 static_cast<unsigned long long>(st.compute_fallbacks),
                 static_cast<unsigned long long>(st.prep_bytes_saved),
                 static_cast<unsigned long long>(st.compute_chunks_elided),
                 static_cast<unsigned long long>(st.read_tick_calls_elided),
                 static_cast<unsigned long long>(st.host_barriers_emitted));
}

} // namespace Vulkan::V2DirectBindless
