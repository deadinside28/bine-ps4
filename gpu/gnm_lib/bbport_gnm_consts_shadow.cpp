// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_consts.h"
#include "gnm_lib/bbport_gnm_consts_internal.h"

#include "core/memory.h"
#include "shim/bb_env.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace BbGnmConsts {

namespace Detail {
std::atomic<std::uint64_t> g_shadow_checked{0};
std::atomic<std::uint64_t> g_shadow_changed_bind{0};
std::atomic<std::uint64_t> g_shadow_changed_eop{0};
std::atomic<std::uint64_t> g_shadow_rejected_changed_eop{0};
} // namespace Detail

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u32 kMaxConstBytes = 16384u;
constexpr std::size_t kMaxShadowLive = 4096;

struct ShadowSample {
    u64 address = 0;
    bool direct_approved = false;
    bool changed_at_bind = false;
    std::vector<u8> bytes;
};

struct ShadowBatch {
    std::mutex mutex;
    std::vector<ShadowSample> samples;
};

std::mutex g_shadow_mutex;
std::map<u64, std::unique_ptr<ShadowSample>> g_shadow_live;
u64 g_shadow_next_id = 1;
std::shared_ptr<ShadowBatch> g_shadow_batch;
u64 g_shadow_batch_tick = ~0ull;
std::atomic<u32> g_shadow_sample_seq{0};
std::atomic<std::chrono::steady_clock::rep> g_shadow_last_report{0};

void MaybeReportShadow() {
    using clock = std::chrono::steady_clock;
    const auto now = clock::now().time_since_epoch().count();
    auto last = g_shadow_last_report.load(std::memory_order_relaxed);
    if (last == 0) {
        g_shadow_last_report.compare_exchange_strong(last, now);
        return;
    }
    if (now - last < std::chrono::duration_cast<clock::duration>(std::chrono::seconds(5)).count() ||
        !g_shadow_last_report.compare_exchange_strong(last, now)) {
        return;
    }
    Report();
}

} // namespace

u64 CaptureShadow(Core::MemoryManager& memory, u64 address, u32 size, bool direct_approved,
                  const u8** out_bytes) {
    static const u32 every = [] {
        const char* env = bb_env("BB_SUBM_CONSTS_SAMPLE");
        const int n = env ? std::atoi(env) : 8;
        return u32(n < 1 ? 1 : n);
    }();
    if (size == 0 || size > kMaxConstBytes ||
        (g_shadow_sample_seq.fetch_add(1, std::memory_order_relaxed) % every) != 0) {
        return 0;
    }
    auto sample = std::make_unique<ShadowSample>();
    sample->address = address;
    sample->direct_approved = direct_approved;
    sample->bytes.resize(size);
    memory.CopySparseMemory(address, sample->bytes.data(), size);
    *out_bytes = sample->bytes.data();

    std::scoped_lock lk{g_shadow_mutex};
    while (g_shadow_live.size() >= kMaxShadowLive) {
        g_shadow_live.erase(g_shadow_live.begin());
    }
    const u64 raw_id = g_shadow_next_id++;
    g_shadow_live.emplace_hint(g_shadow_live.end(), raw_id, std::move(sample));
    return raw_id | ShadowIdBit;
}

void DiscardShadow(u64 id) {
    std::scoped_lock lk{g_shadow_mutex};
    g_shadow_live.erase(id & ~ShadowIdBit);
}

void OnShadowBind(Core::MemoryManager& memory, u64 id, u64 tick,
                  const std::function<void(std::function<void()>)>& signal_after_gpu) {
    ShadowSample sample;
    bool new_batch = false;
    std::shared_ptr<ShadowBatch> batch;
    {
        std::scoped_lock lk{g_shadow_mutex};
        const auto it = g_shadow_live.find(id & ~ShadowIdBit);
        if (it == g_shadow_live.end()) {
            return;
        }
        sample = std::move(*it->second);
        g_shadow_live.erase(it);
        if (!g_shadow_batch || g_shadow_batch_tick != tick) {
            g_shadow_batch = std::make_shared<ShadowBatch>();
            g_shadow_batch_tick = tick;
            new_batch = true;
        }
        batch = g_shadow_batch;
    }

    std::array<u8, kMaxConstBytes> now_buf{};
    memory.CopySparseMemory(sample.address, now_buf.data(), sample.bytes.size());
    if (sample.direct_approved) {
        Detail::g_shadow_checked.fetch_add(1, std::memory_order_relaxed);
        if (std::memcmp(now_buf.data(), sample.bytes.data(), sample.bytes.size()) != 0) {
            Detail::g_shadow_changed_bind.fetch_add(1, std::memory_order_relaxed);
            sample.changed_at_bind = true;
        }
    }

    {
        std::scoped_lock lk{batch->mutex};
        batch->samples.push_back(std::move(sample));
    }
    if (new_batch) {
        signal_after_gpu([batch, &memory] {
            std::scoped_lock lk{batch->mutex};
            std::array<u8, kMaxConstBytes> eop_buf{};
            for (const ShadowSample& s : batch->samples) {
                memory.CopySparseMemory(s.address, eop_buf.data(), s.bytes.size());
                if (std::memcmp(eop_buf.data(), s.bytes.data(), s.bytes.size()) != 0) {
                    if (s.direct_approved) {
                        Detail::g_shadow_changed_eop.fetch_add(1, std::memory_order_relaxed);
                        // A direct binding would have read these bytes: name the first few sites
                        // (bounded: a load-time burst otherwise fills the log).
                        static std::atomic<u32> told{0};
                        if (told.fetch_add(1, std::memory_order_relaxed) < 16) {
                            std::size_t at = 0;
                            while (at < s.bytes.size() && eop_buf[at] == s.bytes[at]) {
                                ++at;
                            }
                            std::printf("gnm consts shadow: approved %#llx+%u differs at +%zu\n",
                                        (unsigned long long)s.address,
                                        unsigned(s.bytes.size()), at);
                        }
                    } else {
                        Detail::g_shadow_rejected_changed_eop.fetch_add(
                            1, std::memory_order_relaxed);
                    }
                }
            }
            batch->samples.clear();
            MaybeReportShadow();
        });
    }
    MaybeReportShadow();
}

Summary GetSummary() {
    return {
        .hook_notes = Detail::g_hook_notes.load(std::memory_order_relaxed),
        .hook_arena_direct = Detail::g_hook_arena_direct.load(std::memory_order_relaxed),
        .inline_arena_direct = Detail::g_inline_arena_direct.load(std::memory_order_relaxed),
        .trapped_direct = Detail::g_trapped_direct.load(std::memory_order_relaxed),
        .warmup_copy = Detail::g_warmup_copy.load(std::memory_order_relaxed),
        .wrap_hazard_copy = Detail::g_wrap_hazard_copy.load(std::memory_order_relaxed),
        .sub_eop_copy = Detail::g_sub_eop_copy.load(std::memory_order_relaxed),
        .unaligned_copy = Detail::g_unaligned_copy.load(std::memory_order_relaxed),
        .no_source_copy = Detail::g_no_source_copy.load(std::memory_order_relaxed),
        .other_copy = Detail::g_other_copy.load(std::memory_order_relaxed),
        .gpu_hazard_copy = Detail::g_gpu_hazard_copy.load(std::memory_order_relaxed),
        .chunk_cache_hits = Detail::g_chunk_cache_hits.load(std::memory_order_relaxed),
        .chunk_cache_misses = Detail::g_chunk_cache_misses.load(std::memory_order_relaxed),
        .wraps_detected = Detail::g_wraps_detected.load(std::memory_order_relaxed),
        .hot_wraps_detected = Detail::g_hot_wraps_detected.load(std::memory_order_relaxed),
        .shadow_checked = Detail::g_shadow_checked.load(std::memory_order_relaxed),
        .shadow_changed_bind = Detail::g_shadow_changed_bind.load(std::memory_order_relaxed),
        .shadow_changed_eop = Detail::g_shadow_changed_eop.load(std::memory_order_relaxed),
        .shadow_rejected_changed_eop =
            Detail::g_shadow_rejected_changed_eop.load(std::memory_order_relaxed),
    };
}

void Report() {
    const Summary s = GetSummary();
    const u64 direct_total = s.hook_arena_direct + s.inline_arena_direct + s.trapped_direct;
    const u64 copy_total = s.warmup_copy + s.wrap_hazard_copy + s.sub_eop_copy + s.unaligned_copy +
                           s.no_source_copy + s.other_copy + s.gpu_hazard_copy;
    const u64 eval_total = direct_total + copy_total;
    if (s.hook_notes == 0 && eval_total == 0) {
        return;
    }
    const double pct = eval_total ? (100.0 * double(direct_total) / double(eval_total)) : 0.0;
    std::printf(
        "gnm consts: mode %u, direct %llu/%llu (%.1f%%: hook-ring %llu, inline-ring %llu, "
        "trapped-asset %llu), copied %llu (warmup %llu, wrap-hazard %llu, sub-eop %llu, "
        "gpu-hazard %llu, unaligned %llu, no-src %llu, other %llu); hooks %llu "
        "(init %llu, setBase %llu, cbAlloc %llu, setVsharp %llu), wraps %llu (hot %llu), "
        "chunk-cache %llu/%llu\n",
        unsigned(GetMode()), static_cast<unsigned long long>(direct_total),
        static_cast<unsigned long long>(eval_total), pct,
        static_cast<unsigned long long>(s.hook_arena_direct),
        static_cast<unsigned long long>(s.inline_arena_direct),
        static_cast<unsigned long long>(s.trapped_direct),
        static_cast<unsigned long long>(copy_total),
        static_cast<unsigned long long>(s.warmup_copy),
        static_cast<unsigned long long>(s.wrap_hazard_copy),
        static_cast<unsigned long long>(s.sub_eop_copy),
        static_cast<unsigned long long>(s.gpu_hazard_copy),
        static_cast<unsigned long long>(s.unaligned_copy),
        static_cast<unsigned long long>(s.no_source_copy),
        static_cast<unsigned long long>(s.other_copy),
        static_cast<unsigned long long>(s.hook_notes),
        static_cast<unsigned long long>(Detail::g_hook_origins[0].load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(Detail::g_hook_origins[1].load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(Detail::g_hook_origins[2].load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(Detail::g_hook_origins[3].load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(s.wraps_detected),
        static_cast<unsigned long long>(s.hot_wraps_detected),
        static_cast<unsigned long long>(s.chunk_cache_hits),
        static_cast<unsigned long long>(s.chunk_cache_hits + s.chunk_cache_misses));
    if (const u64 recovered = Detail::g_subeop_recovered.load(std::memory_order_relaxed)) {
        std::printf("gnm consts: %llu sub-EOP slabs learned again (BB_GNM_SUBEOP_RECOVER)\n",
                    (unsigned long long)recovered);
    }
    if (GetMode() == Mode::Shadow) {
        std::printf(
            "gnm consts shadow: approved checked %llu, changed_before_bind %llu, "
            "changed_before_eop %llu (rejected changed_before_eop %llu)\n",
            static_cast<unsigned long long>(s.shadow_checked),
            static_cast<unsigned long long>(s.shadow_changed_bind),
            static_cast<unsigned long long>(s.shadow_changed_eop),
            static_cast<unsigned long long>(s.shadow_rejected_changed_eop));
    }
    std::fflush(stdout);
}

namespace Detail {
void ResetShadowForTest() {
    g_shadow_checked.store(0, std::memory_order_relaxed);
    g_shadow_changed_bind.store(0, std::memory_order_relaxed);
    g_shadow_changed_eop.store(0, std::memory_order_relaxed);
    g_shadow_rejected_changed_eop.store(0, std::memory_order_relaxed);
    g_shadow_sample_seq.store(0, std::memory_order_relaxed);
    std::scoped_lock lk{g_shadow_mutex};
    g_shadow_live.clear();
    g_shadow_batch.reset();
    g_shadow_batch_tick = ~0ull;
}
} // namespace Detail

} // namespace BbGnmConsts
