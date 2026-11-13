// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: BB_STAGE_MEMO (stage_memo.h).

#include "render/stage_memo.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>

#include <xxhash.h>

#include "buffers/gpu_write_epoch.h"
#include "core/memory.h"
#include "gnm_lib/bbport_gnm_consts.h"
#include "layer/bblayer_gpu_memory.h"
#include "shim/bb_env.h"

namespace Vulkan {

namespace StageMemo {

Mode GetMode() {
    static const Mode mode = [] {
        const char* env = bb_env("BB_STAGE_MEMO");
        if (env == nullptr || env[0] == '\0' || env[0] == '0') {
            return Mode::Off;
        }
        if (std::strcmp(env, "census") == 0) {
            return Mode::Census;
        }
        if (std::strcmp(env, "verify") == 0) {
            return Mode::Verify;
        }
        return Mode::On;
    }();
    return mode;
}

namespace {

// Stage A is one thread: the table and the counters are its own.
constexpr u32 SlotBits = 12;

struct Counters {
    u64 stages = 0, found = 0, valid = 0, replayed = 0, eligible = 0, mismatches = 0;
    u64 mismatches_ineligible = 0; ///< differs and the full path would not be captured now
    std::array<u64, 9> why{}; ///< by StageMemoRun::~StageMemoRun reason
    u64 stale_tick = 0, stale_epoch = 0, stale_other = 0;
};
thread_local Counters counters;

void Report() {
    thread_local u64 printed = 0;
    const u64 now = u64(std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
    if (now - printed < 5) {
        return;
    }
    auto& c = counters;
    if (printed != 0 && c.stages != 0) {
        const auto pct = [&](u64 n) { return 100.0 * double(n) / double(c.stages); };
        std::printf("Stage memo (5 s): %llu stages; same program+user data %.1f%%, of them valid "
                    "%.1f%% (stale: tick %llu, GPU writes %llu, generations %llu); replayed "
                    "%.1f%%; captured eligible %.1f%%; mismatches %llu (%llu of them no longer eligible)\n",
                    (unsigned long long)c.stages, pct(c.found),
                    c.found ? 100.0 * double(c.valid) / double(c.found) : 0.0,
                    (unsigned long long)c.stale_tick, (unsigned long long)c.stale_epoch,
                    (unsigned long long)c.stale_other, pct(c.replayed), pct(c.eligible),
                    (unsigned long long)c.mismatches, (unsigned long long)c.mismatches_ineligible);
        std::printf("Stage memo (5 s) not captured: GPU write %llu, root blob %llu, no binding %llu, too many %llu, flat record copy %llu, root copy %llu, buffer copy %llu, state changed %llu\n",
                    (unsigned long long)c.why[1], (unsigned long long)c.why[2],
                    (unsigned long long)c.why[3], (unsigned long long)c.why[4],
                    (unsigned long long)c.why[5], (unsigned long long)c.why[6],
                    (unsigned long long)c.why[7], (unsigned long long)c.why[8]);
    }
    printed = now;
    c = {};
}

} // namespace

} // namespace StageMemo

Rasterizer::StageMemoRun::State Rasterizer::StageMemoRun::Now() const {
    auto& cache = rasterizer.buffer_cache;
    const auto& layer = BbLayer::GpuMemory::Get();
    return State{
        .tick = rasterizer.scheduler.CurrentTick(),
        .binding_generation = cache.BindingGeneration(),
        .chunk_generation = BbGnmConsts::MakeChunkCacheGeneration(
            cache.UnmapsQueued(), cache.LayerGeneration(), layer.SourceVersion()),
        .layer_valid = layer.ValidVersion(),
        .write_epoch = BbGpuWriteEpoch::Now(),
    };
}

Rasterizer::StageMemoRun::StageMemoRun(
    Rasterizer& rasterizer_, const Shader::Info& stage_, const void* plan_,
    boost::container::static_vector<RingBinding, MaxRingBindings>& out_,
    std::vector<u8>& v2_roots_, bool* v2_desc_indexed_)
    : rasterizer{rasterizer_}, stage{stage_}, plan{plan_}, out{out_}, v2_roots{v2_roots_},
      v2_desc_indexed{v2_desc_indexed_}, out_begin{out_.size()}, roots_begin{v2_roots_.size()} {
    using namespace StageMemo;
    thread_local auto table = std::make_unique<std::array<Entry, 1u << SlotBits>>();
    const auto flat = stage.FlatUserData();
    user_data = XXH3_64bits(flat.data(), flat.size_bytes());
    state = Now();
    const u64 key = stage.pgm_hash * 0x9E3779B97F4A7C15ull;
    slot = &(*table)[key >> (64 - SlotBits)];
    ++counters.stages;
    if (slot->program == stage.pgm_hash && slot->plan == plan && slot->user_data == user_data &&
        slot->count != 0) {
        ++counters.found;
        if (slot->state == state) {
            ++counters.valid;
            hit = true;
        } else if (slot->state.tick != state.tick) {
            ++counters.stale_tick;
        } else if (slot->state.write_epoch != state.write_epoch) {
            ++counters.stale_epoch;
        } else {
            ++counters.stale_other;
        }
    }
    if (hit && GetMode() == Mode::On && out.size() + slot->count <= out.capacity()) {
        for (u32 i = 0; i < slot->count; ++i) {
            RingBinding binding = slot->bindings[i];
            if (binding.offset == RingCpuOnlyRoot) {
                // The table's bytes now, as the full path copies them (the address is the same:
                // it comes from the same user data).
                const u32 root = binding.index - V2RootRingBase;
                const VAddr addr = (VAddr(flat[root]) | (VAddr(flat[root + 1u]) << 32)) &
                                   0xFFFFFFFFFFFFull;
                const size_t blob_offset = v2_roots.size();
                v2_roots.resize(blob_offset + binding.size);
                u8* const dst = v2_roots.data() + blob_offset;
                if (const u8* source = rasterizer.memory->DirectRead(addr, binding.size)) {
                    std::memcpy(dst, source, binding.size);
                } else {
                    rasterizer.memory->CopySparseMemory(addr, dst, binding.size);
                }
                binding.address = blob_offset - roots_begin;
            }
            out.push_back(binding);
        }
        for (u32 i = 0; i < slot->notes_count; ++i) {
            rasterizer.NotePendingRead(slot->notes[i].first, slot->notes[i].second);
        }
        if (v2_desc_indexed != nullptr) {
            *v2_desc_indexed = slot->desc_indexed;
        }
        ++counters.replayed;
        replayed = true;
        Report();
        return;
    }
    if (hit && GetMode() == Mode::Census) {
        ++counters.replayed; // would be
    }
    saved_notes = tls_read_notes;
    saved_gpu_write = tls_gpu_write_noted;
    tls_read_notes = &notes;
    tls_gpu_write_noted = false;
}

Rasterizer::StageMemoRun::~StageMemoRun() {
    using namespace StageMemo;
    if (replayed) {
        return;
    }
    const bool gpu_write = tls_gpu_write_noted;
    tls_read_notes = saved_notes;
    tls_gpu_write_noted = saved_gpu_write || gpu_write;
    const u32 count = u32(out.size() - out_begin);
    u32 why = 0; // 0 eligible; else the first reason (Report)
    u64 blob_bytes = 0;
    if (gpu_write) {
        why = 1;
    } else if (count == 0) {
        why = 3;
    } else if (count > MaxBindings || notes.size() > MaxNotes) {
        why = 4;
    }
    for (u32 i = 0; why == 0 && i < count; ++i) {
        const RingBinding& b = out[out_begin + i];
        if (b.offset == RingCpuOnlyRoot && b.index >= V2RootRingBase &&
            b.index - V2RootRingBase + 1u < stage.FlatUserData().size()) {
            blob_bytes += b.size;
            continue;
        }
        if (!(b.offset == RingDirect || b.offset == RingInPlaceDirect) ||
            b.address == RingRootRingOnly || b.shadow != 0) {
            why = b.index == FlatRingIndex ? 5 : b.index >= V2RootRingBase ? 6 : 7;
        }
    }
    if (why == 0 && v2_roots.size() - roots_begin != blob_bytes) {
        why = 2; // a root snapshot the memo does not know how to take again
    }
    // The answers must still be the ones the draw started with: nothing it noted changed them.
    if (why == 0 && !(Now() == state)) {
        why = 8;
    }
    ++counters.why[why];
    const bool eligible = why == 0;
    if (hit && GetMode() == Mode::Verify) {
        bool same = count == slot->count && notes.size() == slot->notes_count &&
                    (v2_desc_indexed == nullptr || *v2_desc_indexed == slot->desc_indexed);
        u32 differ_at = ~0u;
        for (u32 i = 0; same && i < count; ++i) {
            const RingBinding& a = out[out_begin + i];
            const RingBinding& b = slot->bindings[i];
            same = a.index == b.index && a.size == b.size && a.offset == b.offset &&
                   a.address == b.address && a.direct == b.direct &&
                   a.direct_offset == b.direct_offset && a.always_note == b.always_note;
            if (!same) {
                differ_at = i;
            }
        }
        for (u32 i = 0; same && i < notes.size(); ++i) {
            same = notes[i] == slot->notes[i];
        }
        if (!same) {
            ++counters.mismatches;
            static u32 told = 0;
            if (!eligible) {
                ++counters.mismatches_ineligible;
            }
            if (told++ < 8) {
                std::printf("Stage memo verify: program %016llx differs (eligible %d, bindings "
                            "%u vs %u, notes %zu vs %u, binding %d: off %#llx vs %#llx addr %#llx vs %#llx)\n",
                            (unsigned long long)stage.pgm_hash, int(eligible), count,
                            slot->count, notes.size(), slot->notes_count, int(differ_at),
                            differ_at < count ? (unsigned long long)out[out_begin + differ_at].offset : 0ull,
                            differ_at < count ? (unsigned long long)slot->bindings[differ_at].offset : 0ull,
                            differ_at < count ? (unsigned long long)out[out_begin + differ_at].address : 0ull,
                            differ_at < count ? (unsigned long long)slot->bindings[differ_at].address : 0ull);
            }
        }
    }
    if (eligible) {
        ++counters.eligible;
        Entry& e = *slot;
        e.program = stage.pgm_hash;
        e.plan = plan;
        e.user_data = user_data;
        e.state = state;
        e.count = count;
        e.notes_count = u32(notes.size());
        e.desc_indexed = v2_desc_indexed != nullptr && *v2_desc_indexed;
        for (u32 i = 0; i < count; ++i) {
            e.bindings[i] = out[out_begin + i];
        }
        for (u32 i = 0; i < notes.size(); ++i) {
            e.notes[i] = notes[i];
        }
    } else {
        slot->count = 0;
    }
    Report();
}

} // namespace Vulkan
