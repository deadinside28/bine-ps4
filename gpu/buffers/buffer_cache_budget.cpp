// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport buffers: the buffer cache's statistics (BB_BUFFER_STATS, BB_FRAME_STATS) and the VRAM
// mirror budget helpers (BB_LAYER_MIRROR_*, BB_VRAM_PROMOTE_PERCENT): how much of the driver's
// VRAM the game's mirrors and copies may take before promotions wait.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "vulkan/vk_common.h"

#include "bblayer_gpu_memory.h"
#include "bbport_sections.h"
#include "bbport_toggles.h"
#include "buffers/buffer_cache.h"
#include "buffers/buffer_cache_budget.h"
#include "buffers/buffer_cache_internal.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace VideoCore {

void NoteHotUse(VAddr address, u32 size) {
    if ((address >> 28) != 0x104) {
        return;
    }
    auto& st = Stats();
    const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    for (u64 block = address >> 16; block <= (address + size - 1) >> 16; ++block) {
        auto [it, inserted] = st.last_use.try_emplace(block, frame);
        if (!inserted && it->second != frame) {
            const u64 d = frame - it->second;
            ++st.reuse[d <= 4 ? d - 1 : d <= 8 ? 4 : d <= 16 ? 5 : 6];
            it->second = frame;
        }
    }
}
/// 256 MiB regions; 1 MiB inside the hot 0x104xxxxxxx window (the engine's frame data).
u64 RegionKey(VAddr address) {
    return (address >> 28) == 0x104 ? (address >> 20) | (1ull << 40) : address >> 28;
}
bool BufferStatsEnabled() {
    static const bool enabled = bb_env_on("BB_BUFFER_STATS");
    return enabled;
}
BufferStats& Stats() {
    static BufferStats stats;
    return stats;
}
void PrintBufferStats() {
    auto& st = Stats();
    if ((++st.calls & 4095) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - st.window).count();
    if (seconds < 5.0) {
        return;
    }
    std::printf("Buffer stats (%.1f s, per second): region, stream copies/bytes, arena bindings, "
                "re-uploaded bytes\n", seconds);
    std::printf("  hot window reuse distance in frames (1,2,3,4,5-8,9-16,17+): %llu %llu %llu %llu "
                "%llu %llu %llu\n",
                (unsigned long long)st.reuse[0], (unsigned long long)st.reuse[1],
                (unsigned long long)st.reuse[2], (unsigned long long)st.reuse[3],
                (unsigned long long)st.reuse[4], (unsigned long long)st.reuse[5],
                (unsigned long long)st.reuse[6]);
    st.reuse = {};
    for (const auto& [region, r] : st.regions) {
        const u64 base = (region >> 40) ? (region & ((1ull << 40) - 1)) << 20 : region << 28;
        if ((region >> 40) && r.stream_bytes + r.upload_bytes < 1e6 * seconds) {
            continue; // quiet MiB of the hot window
        }
        std::printf("  %#012llx: %8.0f copies %8.2f MB, %8.0f arena %8.2f MB bound, %8.2f MB uploads\n",
                    static_cast<unsigned long long>(base), r.stream_count / seconds,
                    r.stream_bytes / seconds / 1e6, r.arena_count / seconds,
                    r.arena_bytes / seconds / 1e6,
                    r.upload_bytes / seconds / 1e6);
    }
    st.regions.clear();
    st.window = now;
}
} // namespace VideoCore

namespace VideoCore {
void BufferCache::NoteWriteTick(VAddr address, u64 size) {
    // BB_TICK_LOG=1 (diagnostics): the ranges marked written by the GPU most often, per 5 s.
    static const bool tick_log = bb_env("BB_TICK_LOG") != nullptr;
    if (tick_log) {
        static std::mutex mutex;
        static std::unordered_map<u64, u64> counts;
        static auto last = std::chrono::steady_clock::now();
        std::scoped_lock lk{mutex};
        ++counts[address << 8 ^ std::min<u64>(size, 0xff)];
        if (std::chrono::steady_clock::now() - last > std::chrono::seconds(5)) {
            last = std::chrono::steady_clock::now();
            std::vector<std::pair<u64, u64>> top(counts.begin(), counts.end());
            std::ranges::sort(top, std::greater{}, [](const auto& e) { return e.second; });
            std::string text;
            for (size_t i = 0; i < std::min<size_t>(top.size(), 12); ++i) {
                text += fmt::format(" {:#x}(sz~{}):{}", top[i].first >> 8, top[i].first & 0xff, top[i].second);
            }
            std::printf("GPU write ticks (5 s, %zu ranges):%s\n", counts.size(), text.c_str());
            counts.clear();
        }
    }
    // The same range again in the same submission changes nothing: the copy shader's paged
    // bindings over nearly all memory (~60 a frame, ~10 a submission) were a store per MiB each.
    thread_local VAddr last_address = 0;
    thread_local u64 last_size = 0, last_tick = 0;
    const u64 tick = scheduler.CurrentTick();
    if (address == last_address && size == last_size && tick == last_tick) {
        return;
    }
    last_address = address;
    last_size = size;
    last_tick = tick;
    WatchGpuWrite(address, size, __LINE__), WriteTicks().Note(address, size, tick);
}
} // namespace VideoCore

namespace VideoCore {
bool BufferCache::GarlicInVramForLayer() {
    return GarlicInVram();
}
} // namespace VideoCore

namespace VideoCore {
u64 BufferCache::LayerMirrorFloor(u64 budget) {
    // BB_LAYER_MIRROR_FLOOR_PERCENT of the driver's VRAM budget: the mirrors' share that the
    // texture collector's mark does not take from them. Past it they yield to images; under it
    // images yield (the collector evicts more), up to the budget's BB_VRAM_PROMOTE_PERCENT. Reading
    // the game's memory over the bus costs far more on NVIDIA. 25 %; 40 % on cards of 4 GB or
    // less (GTX 1050, 2 GB: the G-buffer read its vertices over PCIe with 25 %).
    static const u64 forced = [] {
        const char* v = bb_env("BB_LAYER_MIRROR_FLOOR_PERCENT");
        return v && *v ? std::min<u64>(std::strtoull(v, nullptr, 10), 90ull) : 0ull;
    }();
    const u64 percent = forced ? forced : budget <= (u64{4} << 30) ? 40 : 25;
    return budget / 100 * percent;
}

u64 BufferCache::LayerMirrorHeadroom(u64 budget) {
    // What the texture collector keeps free for the mirrors under their floor: room for an
    // area's copies to come at once, not the whole floor. The mirrors seldom fill it (only known
    // data moves): on the 2 GB laptop 180-300 MiB of a 658 MiB floor, so the collector held the
    // images at 670-920 MiB and evicted 50-200 every 5 s with ~600 MiB of VRAM unused.
    // BB_LAYER_MIRROR_HEADROOM_MB=N; 0 = the whole floor (as before).
    static const s64 forced = [] {
        const char* v = bb_env("BB_LAYER_MIRROR_HEADROOM_MB");
        return v && *v ? s64(std::strtoull(v, nullptr, 10)) : s64(-1);
    }();
    if (forced == 0) {
        return ~0ull;
    }
    return forced > 0 ? u64(forced) << 20 : budget / 8;
}

u64 BufferCache::PromoteCriticalMargin() const {
    return std::min<u64>(384_MB, instance.GetTotalMemoryBudget() / 12);
}

u64 BufferCache::StaleHeadroom() const {
    return std::min<u64>(256_MB, instance.GetTotalMemoryBudget() / 16);
}

bool BufferCache::VramPromotionsPaused() {
    // VRAM nearly full (past BB_VRAM_PROMOTE_PERCENT of the driver's budget, default 90): no new
    // copies; the candidates wait, read in place meanwhile (#32: a card with 8 GB). Checked at
    // most once a second (the query goes to the driver).
    if (!instance.CanReportMemoryUsage()) {
        return false;
    }
    static const u64 percent = [] {
        const char* v = bb_env("BB_VRAM_PROMOTE_PERCENT");
        return v && *v ? std::strtoull(v, nullptr, 10) : 90ull;
    }();
    static s64 checked_second = -1;
    static bool full = false;
    const s64 second = BbStats::coarse_second.load(std::memory_order_relaxed);
    if (second != checked_second) {
        checked_second = second;
        const u64 usage = instance.GetDeviceMemoryUsage();
        const u64 budget = instance.GetDeviceMemoryBudgetNow();
        // Other programs taking video memory shrink the budget (laptop: 1.83 GB with nothing else
        // open, 1.52 GB with a browser: VRAM past it, Windows paging it out, 8 s frames, 2026-10-26).
        static u64 most_budget = 0;
        static u32 lost_printed = 0;
        most_budget = std::max(most_budget, budget);
        const u64 lost = most_budget > budget ? most_budget - budget : 0;
        BbStats::vram_budget_lost_mb.store(u32(lost >> 20), std::memory_order_relaxed);
        if (lost >= (u64{150} << 20) && second - lost_printed >= 30) {
            lost_printed = u32(second);
            std::printf("Guest memory: the VRAM budget is %llu MiB, %llu MiB less than earlier in this "
                        "session: other programs use video memory (browsers with hardware "
                        "acceleration, video players, overlays)\n",
                        (unsigned long long)(budget >> 20), (unsigned long long)(lost >> 20));
        }
        // Also short of the texture collector's critical mark: the collector compares all of our
        // VRAM and can only free images, so copies past it had it evict textures in use (6 GB
        // GTX 1660 Ti: mark 3927 MiB, 1.8 GiB of copies, 200-1250 images evicted per 5 s).
        // Not below the mirrors' own share (LayerMirrorFloor), though: on a 4 GB card images and
        // the rest already held the usage past that point, no copy was made again once the old
        // ones went idle, and everything was read over the bus (5 FPS after 4 minutes).
        const u64 critical = BbStats::gc_critical_bytes.load(std::memory_order_relaxed);
        const bool under_floor = LayerMode() && BbLayer::GpuMemory::Get().ValidBytes() <
                                                    LayerMirrorFloor(budget);
        const bool near_critical =
            critical != 0 && usage + PromoteCriticalMargin() >= critical && !under_floor;
        // Under their share the copies go on up to 95 % (the collector makes room for them).
        const u64 limit = under_floor ? std::max<u64>(percent, 95) : percent;
        const bool now_full = (budget != 0 && usage * 100 > budget * limit) || near_critical;
        if (now_full != full) {
            std::printf("Guest memory: VRAM %llu of %llu MiB in use (texture collector critical at "
                        "%llu): copies of loaded blocks %s\n",
                        (unsigned long long)(usage >> 20), (unsigned long long)(budget >> 20),
                        (unsigned long long)(critical >> 20),
                        now_full ? "wait (read in place meanwhile)" : "resume");
        }
        full = now_full;
    }
    return full;
}
} // namespace VideoCore

namespace VideoCore {
namespace {

[[nodiscard]] bool BindingWriteDedupEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_BINDING_WRITE_DEDUP");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

struct BindingWriteDedupState {
    struct PageSlot {
        u64 page = ~0ull;
        u64 tick = 0;
    };
    const void* last_ranges_ptr = nullptr;
    size_t last_ranges_len = 0;
    u64 last_first_begin = ~0ull;
    u64 last_first_size = 0;
    VAddr last_addr = ~VAddr{0};
    u64 last_size = 0;
    u64 last_tick = 0;
    std::array<PageSlot, 16> fine_pages{};
};

BindingWriteDedupState& GetBindingWriteDedupState() {
    static thread_local std::unique_ptr<BindingWriteDedupState> tls_state;
    if (!tls_state) {
        tls_state = std::make_unique<BindingWriteDedupState>();
    }
    return *tls_state;
}

} // namespace

void BufferCache::NoteBindingWriteTick(VAddr address, u64 size) {
    if (!precise_writes || !force_writes_in_place) {
        static const bool write_tick_diag =
            bb_env("BB_TICK_LOG") != nullptr || bb_env("BB_GPU_WRITE_WATCH") != nullptr;
        if (LayerChunkTableEnabled() && !write_tick_diag &&
            TrySkipBindingWriteChunk(address, size, scheduler.CurrentTick(),
                                     last_binding_write_chunk, last_binding_write_tick)) {
            return;
        }
        NoteWriteTick(address, size);
        return;
    }
    if (size == 0) {
        return;
    }
    const VAddr end = address + size;
    const auto& ranges = *precise_writes;
    if (ranges.empty()) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    if (!BindingWriteDedupEnabled()) {
        auto it = std::lower_bound(ranges.begin(), ranges.end(), address,
                                   [](const auto& r, VAddr a) { return r.first + r.second <= a; });
        for (; it != ranges.end() && it->first < end; ++it) {
            const VAddr from = std::max<VAddr>(it->first, address);
            const VAddr to = std::min<VAddr>(it->first + it->second, end);
            if (from < to) {
                WatchGpuWrite(from, to - from, __LINE__), PreciseTicks().Note(from, to - from, tick);
            }
        }
        return;
    }

    BindingWriteDedupState& dedup = GetBindingWriteDedupState();
    if (dedup.last_tick == tick && dedup.last_ranges_ptr == &ranges &&
        dedup.last_ranges_len == ranges.size() &&
        dedup.last_first_begin == ranges.front().first &&
        dedup.last_first_size == ranges.front().second && dedup.last_addr == address &&
        dedup.last_size == size) {
        return;
    }
    dedup.last_tick = tick;
    dedup.last_ranges_ptr = &ranges;
    dedup.last_ranges_len = ranges.size();
    dedup.last_first_begin = ranges.front().first;
    dedup.last_first_size = ranges.front().second;
    dedup.last_addr = address;
    dedup.last_size = size;

    auto& pt = PreciseTicks();
    u64 last_granule = ~0ull;
    bool any_granule_raised = false;
    bool called_pages_note = false;

    auto it = std::lower_bound(ranges.begin(), ranges.end(), address,
                               [](const auto& r, VAddr a) { return r.first + r.second <= a; });
    for (; it != ranges.end() && it->first < end; ++it) {
        const VAddr from = std::max<VAddr>(it->first, address);
        const VAddr to = std::min<VAddr>(it->first + it->second, end);
        if (from >= to) {
            continue;
        }
        const u64 sub_size = to - from;
        WatchGpuWrite(from, sub_size, __LINE__);

        const u64 g0 = from >> PreciseWriteTicks::Shift;
        const u64 g1 = (to - 1u) >> PreciseWriteTicks::Shift;
        for (u64 g = g0; g <= g1; ++g) {
            if (g == last_granule) {
                continue;
            }
            last_granule = g;
            auto& slot = pt.granules[PreciseWriteTicks::Slot(g)];
            if (slot.load(std::memory_order_relaxed) < tick) {
                slot.store(tick, std::memory_order_release);
                any_granule_raised = true;
            }
        }

        if (sub_size > GpuWriteTicks::FineLimit) {
            pt.pages.Note(from, sub_size, tick);
            called_pages_note = true;
            continue;
        }

        const u64 p0 = from >> GpuWriteTicks::FineShift;
        const u64 p1 = (to - 1u) >> GpuWriteTicks::FineShift;
        bool all_pages_noted = true;
        for (u64 p = p0; p <= p1; ++p) {
            const auto& ps = dedup.fine_pages[static_cast<size_t>((p ^ (p >> 4)) & 15ull)];
            if (ps.page != p || ps.tick != tick) {
                all_pages_noted = false;
                break;
            }
        }
        if (!all_pages_noted) {
            pt.pages.Note(from, sub_size, tick);
            called_pages_note = true;
            for (u64 p = p0; p <= p1; ++p) {
                dedup.fine_pages[static_cast<size_t>((p ^ (p >> 4)) & 15ull)] = {p, tick};
            }
        }
    }

    if (any_granule_raised && !called_pages_note) {
        BbGpuWriteEpoch::Bump();
    }
}

bool BufferCache::IsReadBindingReusable(const Buffer* buffer, VAddr address, u64 size) const {
    const auto pool_lock = PoolLock(); // the pool's cache lock (BB_PASS_POOL_LOCK=calls)
    if (!buffer || size == 0) {
        return false;
    }
    if (buffer == &stream_buffer) {
        return true;
    }
    if (!LayerMode() || buffer == shadow_buffer.get()) {
        return false;
    }
    if (buffer->is_arena) {
        return false;
    }
    const u64 first = address >> block_shift;
    const u64 end = ((address + size - 1) >> block_shift) + 1;
    if (layer_volatile.Overlaps(first, end)) {
        return false;
    }
    if (buffer->is_chunk_buffer) {
        return !LayerMirrored(address, size);
    }
    return true;
}
} // namespace VideoCore
