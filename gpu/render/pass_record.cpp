// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the recorded pass and its verdict (plan 2b-2b, slice S2). See pass_record.h. The fold
// publishes every pass it cuts with the draws' keys, the read-only cache lookup and the arguments
// S3's light recorder will need; stage B publishes the pipeline it picked for the same packet and
// submission stamp. A pass is certified when the record alone can replay it; the shadow measures
// how often stage B's own choice agrees on such a pass, and why a draw fell out.
#include "render/pass_record.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <functional>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "common/types.h"
#include "render/pipeline.h"
#include "render/pipeline_cache.h"
#include "render/rasterizer.h"
#include "render/ready_key_shadow.h"
#include "render/shader_v2.h"
#include "shader/abi_v2/bindings.h"
#include "shader/info.h"
#include "shim/bb_env.h"
#include "shim/gnm_state.h"

extern "C" uint64_t runtime_tsc_frequency(void);

namespace Vulkan::PassRecord {
namespace {

#if !defined(__x86_64__) && !defined(_M_X64)
inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

using BbGnmShadow::PassDraw;
using BbGnmShadow::PassEvent;
using BbGnmShadow::PassPortTask;

constexpr u32 kPassSlots = 512;        ///< closed passes a lane keeps (about 7 Bloodborne frames)
constexpr u32 kPassMask = kPassSlots - 1;
constexpr u32 kDrawSlots = 1u << 16;   ///< joins with stage B (about 36 frames)
constexpr u32 kDrawMask = kDrawSlots - 1;
/// One pass's draws. The average Bloodborne pass is ~23 draws; a longer one is not certified
/// (the light recorder would need a bounded hand-over), and the count says how often that is.
constexpr u32 kMaxPassDraws = 128;
constexpr u32 kStampSlots = 1024; ///< submissions the join's stamp tables keep (the fold runs a
                                  ///< frame or more ahead of stage B; 64 lost special/late marks)
constexpr u64 kReportGate = 995; ///< the plan's criterion, in tenths of a percent

/// Why a draw is not part of a certified pass; printed by name.
enum Class : u8 {
    ClassOk = 0,
    ClassNoKey,     ///< the admission slot named no key for this draw
    ClassNotReady,  ///< the key names a non-Ready (plain/table) module pair
    ClassRefused,   ///< the record's admission refused the draw
    ClassBusy,      ///< the cache's write lock was held; the lookup did not wait
    ClassMissing,   ///< the key has no pipeline in the cache yet (the fold runs ahead)
    ClassNotReadyPipeline, ///< the key resolved to a pipeline that is not a Ready one
    ClassNoCache,   ///< the cache was not registered yet
    ClassTaskStart, ///< the pass begins after a task (S4's class)
    ClassOverflow,  ///< the pass has more draws than the record holds
    ClassSpecial,   ///< a packet-less (clear/resolve/copy/present) draw sits in the pass
    ClassPortTask,  ///< the port queued an ordered task inside the pass
    ClassPassExcluded, ///< the draw is fine, another draw of its pass is not
    ClassCount
};

const char* ClassName(u8 cls) {
    static constexpr const char* Names[] = {
        "certified", "no key", "not Ready", "admission refused", "cache lock busy",
        "pipeline not found", "not a Ready pipeline", "no cache", "pass starts after a task",
        "pass too long", "special draw in pass", "port task in pass", "another draw of the pass",
    };
    static_assert(std::size(Names) == std::size_t(ClassCount));
    return cls < ClassCount ? Names[cls] : "?";
}

struct DrawEntry {
    u64 packet = 0;
    u64 stamp = 0;
    u64 pipeline = 0; ///< PipelineCache::FindGraphicsPipeline of the record's key
    u64 index_addr = 0;
    u64 key_hash = 0;
    u64 b_pipeline = 0; ///< stage B's choice, once it joined
    u64 b_key_hash = 0;
    u32 op = 0;
    u32 count = 0;
    u32 index_offset = 0;
    std::array<u32, 16> vs_ud{};
    std::array<u32, 16> ps_ud{};
    u16 vs_valid = 0;
    u16 ps_valid = 0;
    u16 vs_lib = 0;
    u16 ps_lib = 0;
    u8 draw_class = ClassOk; ///< why the record cannot replay this draw (Class before the pass's)
    u8 ready = 0;            ///< the fold's admission verdict
    u8 b_joined = 0;
    u8 b_begins = 0;
    u8 b_ready = 0;
};

struct PassSlot {
    u64 number = 0;
    u64 signature = 0;
    u64 stamp = 0;
    u64 first_packet = 0;
    u32 num_draws = 0;
    u32 dropped = 0;
    u32 joined = 0;      ///< stage B entries joined for this pass's draws
    u32 equal = 0;       ///< of them, the record's pipeline pointer equals stage B's
    u32 key_equal = 0;   ///< of them, both sides' pipeline keys hash equal
    u32 begins_diff = 0;
    bool closed = false;
    bool certified = false; ///< the record's verdict before the late marks
    bool task_start = false;
    bool overflow = false;
    bool special = false; ///< a special draw was joined to this pass (stage B side)
    bool port_task = false;
    std::array<DrawEntry, kMaxPassDraws> draws{};
};

struct DrawSlot {
    u64 packet = 0;
    u64 stamp = 0;
    u64 pass = 0; ///< PassSlot::number
    u32 draw = 0;
    bool has = false;
};

PassSlot* g_passes = nullptr;
DrawSlot* g_draws = nullptr;
std::atomic<PipelineCache*> cache{nullptr};

struct Cut {
    bool open = false;
    bool after_task = false;
    u64 signature = 0;
    u64 stamp = 0;
    u64 number = 0;
    u64 first_packet = 0;
};
Cut cut;

/// The record's draws per (packet, stamp). InsertRecorded owns the slot; stage B and the port
/// tasks only look theirs up, so a consumer can never evict a producer's unjoined record.
DrawSlot& InsertDrawSlot(u64 packet, u64 stamp) {
    DrawSlot& slot = g_draws[size_t(packet ^ (stamp * 0x9E3779B97F4A7C15ull)) & kDrawMask];
    if (!(slot.has && slot.packet == packet && slot.stamp == stamp)) {
        slot = DrawSlot{};
        slot.packet = packet;
        slot.stamp = stamp;
    }
    return slot;
}

const DrawSlot* FindDrawSlot(u64 packet, u64 stamp) {
    const DrawSlot& slot = g_draws[size_t(packet ^ (stamp * 0x9E3779B97F4A7C15ull)) & kDrawMask];
    return slot.has && slot.packet == packet && slot.stamp == stamp ? &slot : nullptr;
}

/// The passes a stamp reached on both sides: a port task before the submission's first packet
/// belongs to its first pass, a special draw that did not begin a pass to the last one.
struct StampPass {
    u64 stamp = 0;
    u64 first_pass = 0;
    u64 last_pass = 0;
    bool special_pending = false; ///< a special draw began a pass: the next draw marks that pass
};
std::array<StampPass, kStampSlots> stamp_passes{};

StampPass& StampPassFor(u64 stamp) {
    StampPass& entry = stamp_passes[size_t(stamp) & (kStampSlots - 1)];
    if (entry.stamp != stamp) {
        entry = StampPass{};
        entry.stamp = stamp;
    }
    return entry;
}

PassSlot* PassOf(u64 number) {
    if (number == 0) {
        return nullptr;
    }
    PassSlot& slot = g_passes[size_t(number) & kPassMask];
    return slot.number == number ? &slot : nullptr;
}

/// Both stages admitted by the record and the pair is a Ready one: what the pool's future recorder
/// can bind without the per-draw admission. Mirrors ReadyDrawPool's KeyIsReady.
bool KeyReady(const ReadyKeyShadow::RecordKey& key) {
    constexpr u32 kBothStages = (1u << u32(Shader::SwStage::Vertex)) |
                                (1u << u32(Shader::SwStage::Fragment));
    return key.valid && (key.admitted & kBothStages) == kBothStages &&
           (key.key.v2_stages & Shader::AbiV2::ReadyStageBit) != 0;
}

struct Counters {
    u64 draws = 0;          ///< published to the record (fold)
    u64 producer_cycles = 0;
    u64 search_calls = 0;
    u64 search_cycles = 0;
    u64 join_calls = 0;
    u64 join_cycles = 0;
    u64 passes_closed = 0;
    u64 passes_certified = 0;
    u64 dropped = 0;
    u64 no_ud = 0;          ///< draws the record carries no user data for
    u64 r_evicted = 0;
    u64 b_no_record = 0;
    u64 b_stale = 0;
    u64 b_special_unresolved = 0;
    u64 port_unresolved = 0;
    u64 b_pointer_diff = 0;  ///< certified draws whose stage B pipeline differs
    u64 b_double_join = 0;   ///< repeated reports for one (packet, stamp)
};
Counters counters;

bool EnabledOnce() {
    const char* const value = bb_env("BB_PASS_RECORD_DECIDE");
    return value != nullptr && (std::strcmp(value, "shadow") == 0 || value[0] == '1');
}

bool ShadowOnce() {
    const char* const value = bb_env("BB_PASS_RECORD_DECIDE");
    return value != nullptr && std::strcmp(value, "shadow") == 0;
}

void StartPass(u64 signature, const PassDraw& draw) {
    if (cut.open) {
        // A new signature cuts the pass without a task: the next pass is not a task start.
        cut.open = false;
        if (PassSlot* const previous = PassOf(cut.number)) {
            previous->closed = true;
        }
    }
    ++cut.number;
    cut.signature = signature;
    cut.stamp = draw.stamp;
    cut.first_packet = draw.packet;
    cut.open = true;
    PassSlot& pass = g_passes[size_t(cut.number) & kPassMask];
    // Only the header: the draw array is bounded by num_draws (a zeroing of 13 MiB at the pass rate
    // would cost more than the record itself).
    pass.number = cut.number;
    pass.signature = signature;
    pass.stamp = draw.stamp;
    pass.first_packet = draw.packet;
    pass.num_draws = 0;
    pass.dropped = 0;
    pass.joined = 0;
    pass.equal = 0;
    pass.key_equal = 0;
    pass.begins_diff = 0;
    pass.closed = false;
    pass.task_start = cut.after_task;
    pass.certified = !cut.after_task;
    pass.overflow = false;
    pass.special = false;
    pass.port_task = false;
    cut.after_task = false;
    StampPass& stamp = StampPassFor(draw.stamp);
    if (stamp.first_pass == 0) {
        stamp.first_pass = cut.number;
    }
    stamp.last_pass = cut.number;
}

/// The fold closes the pass on a task or a new signature; the verdict is final except for the
/// late marks stage B adds (a special draw, a port task, a cut that differs).
void ClosePass(bool after_task) {
    if (!cut.open) {
        return;
    }
    cut.open = false;
    cut.after_task = after_task;
    PassSlot* const pass = PassOf(cut.number);
    if (pass == nullptr || pass->closed) {
        return;
    }
    pass->closed = true;
    ++counters.passes_closed;
    if (pass->certified) {
        ++counters.passes_certified;
    }
}

} // namespace

bool Enabled() {
    static const bool on = [] {
        const bool enabled = EnabledOnce();
        if (enabled) {
            g_passes = new PassSlot[kPassSlots]();
            g_draws = new DrawSlot[kDrawSlots]();
        }
        return enabled;
    }();
    return on;
}

bool Shadow() {
    static const bool shadow = ShadowOnce();
    return shadow;
}

void SetCache(PipelineCache* bine_cache) {
    cache.store(bine_cache, std::memory_order_release);
}

void InsertRecorded(const PassDraw& draw, const ReadyKeyShadow::RecordKey& key, u64 signature) {
    if (!Enabled()) {
        return;
    }
    const u64 t0 = __rdtsc();
    ++counters.draws;
    if (!cut.open || signature != cut.signature) {
        StartPass(signature, draw);
    }
    PassSlot* const pass = PassOf(cut.number);
    if (pass == nullptr) {
        counters.producer_cycles += __rdtsc() - t0;
        return;
    }
    if (pass->num_draws >= kMaxPassDraws) {
        ++pass->dropped;
        ++counters.dropped;
        pass->overflow = true;
        pass->certified = false;
        counters.producer_cycles += __rdtsc() - t0;
        return;
    }
    DrawEntry& entry = pass->draws[pass->num_draws];
    entry = DrawEntry{};
    entry.packet = draw.packet;
    entry.stamp = draw.stamp;
    entry.op = draw.op;
    entry.count = draw.count;
    entry.index_offset = draw.index_offset;
    entry.index_addr = draw.index_addr;
    entry.ready = draw.ready ? 1 : 0;
    entry.vs_valid = draw.vs_ud_valid;
    entry.ps_valid = draw.ps_ud_valid;
    entry.vs_lib = draw.vs_ud_lib;
    entry.ps_lib = draw.ps_ud_lib;
    entry.vs_ud = draw.vs_ud;
    entry.ps_ud = draw.ps_ud;
    if (entry.vs_valid == 0 && entry.ps_valid == 0) {
        ++counters.no_ud;
    }
    entry.draw_class = ClassOk;
    if (!key.valid) {
        entry.draw_class = ClassNoKey;
    } else if (!KeyReady(key)) {
        entry.draw_class = ClassNotReady;
    } else if (!draw.ready) {
        // The key names a Ready variant, but the record's admission refused this draw: stage A
        // would not have chosen it, so it cannot be replayed from the record.
        entry.draw_class = ClassRefused;
    } else {
        entry.key_hash = std::hash<GraphicsPipelineKey>{}(key.key);
        PipelineCache* const pipeline_cache = cache.load(std::memory_order_acquire);
        if (pipeline_cache == nullptr) {
            entry.draw_class = ClassNoCache;
        } else {
            bool busy = false;
            const u64 t1 = __rdtsc();
            const GraphicsPipeline* const found =
                pipeline_cache->FindGraphicsPipeline(key.key, &busy);
            counters.search_cycles += __rdtsc() - t1;
            ++counters.search_calls;
            if (busy) {
                entry.draw_class = ClassBusy;
            } else if (found == nullptr) {
                entry.draw_class = ClassMissing;
            } else if (!found->UsesReady()) {
                entry.draw_class = ClassNotReadyPipeline;
            } else {
                entry.pipeline = reinterpret_cast<u64>(found);
            }
        }
    }
    if (entry.draw_class != ClassOk) {
        pass->certified = false;
    }
    if (draw.packet != 0) {
        DrawSlot& slot = InsertDrawSlot(draw.packet, draw.stamp);
        if (slot.has && slot.pass != cut.number) {
            ++counters.r_evicted;
        }
        slot.has = true;
        slot.packet = draw.packet;
        slot.stamp = draw.stamp;
        slot.pass = cut.number;
        slot.draw = pass->num_draws;
    }
    ++pass->num_draws;
    counters.producer_cycles += __rdtsc() - t0;
}

void NoteRecordedEvent(const PassEvent& event) {
    if (!Enabled()) {
        return;
    }
    switch (event.cls) {
    case BbGnmShadow::PassEventTask:
        ClosePass(true);
        break;
    case BbGnmShadow::PassEventZpass:
        // Only an occlusion event the port translates becomes a task on stage B.
        if (Rasterizer::OcclusionTranslated()) {
            ClosePass(true);
        }
        break;
    default:
        break;
    }
}

void NotePortTask(const PassPortTask& task) {
    if (!Enabled() || task.stamp == 0) {
        return;
    }
    u64 pass_number = 0;
    if (task.packet != 0) {
        if (const DrawSlot* const slot = FindDrawSlot(task.packet, task.stamp)) {
            pass_number = slot->pass;
        }
    } else {
        const StampPass& stamp = StampPassFor(task.stamp);
        if (stamp.stamp == task.stamp) {
            pass_number = stamp.first_pass;
        }
    }
    if (PassSlot* const pass = PassOf(pass_number)) {
        pass->port_task = true;
        pass->certified = false;
    } else {
        ++counters.port_unresolved;
    }
}

void NoteStageBDraw(u64 pipeline, u64 key_hash, bool has_key, bool b_ready, u64 packet, u64 stamp,
                    bool begins, bool special) {
    if (!Enabled()) {
        return;
    }
    const u64 t0 = __rdtsc();
    ++counters.join_calls;
    StampPass& stamp_pass = StampPassFor(stamp);
    if (packet == 0 || special) {
        // A packet-less draw, or one FilterDraw handles itself, picks no pipeline on stage B: the
        // pass it sits in can never be replayed. It either belongs to the pass of the draws
        // before it or begins one; a special that still names a recorded packet marks its pass.
        PassSlot* owner = nullptr;
        if (packet != 0) {
            if (const DrawSlot* const slot = FindDrawSlot(packet, stamp)) {
                PassSlot* const pass = PassOf(slot->pass);
                if (pass != nullptr && slot->draw < pass->num_draws) {
                    const DrawEntry& entry = pass->draws[slot->draw];
                    if (entry.packet == packet && entry.stamp == stamp) {
                        owner = pass;
                    }
                }
            }
        }
        if (owner != nullptr) {
            owner->special = true;
            owner->certified = false;
            stamp_pass.last_pass = owner->number;
        } else if (begins) {
            stamp_pass.special_pending = true;
        } else if (PassSlot* const pass = PassOf(stamp_pass.last_pass)) {
            pass->special = true;
            pass->certified = false;
        } else {
            ++counters.b_special_unresolved;
        }
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    const DrawSlot* const slot = FindDrawSlot(packet, stamp);
    if (slot == nullptr) {
        ++counters.b_no_record;
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    PassSlot* const pass = PassOf(slot->pass);
    if (pass == nullptr || slot->draw >= pass->num_draws) {
        ++counters.b_stale;
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    DrawEntry& entry = pass->draws[slot->draw];
    if (entry.packet != packet || entry.stamp != stamp) {
        ++counters.b_stale;
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    if (entry.b_joined) {
        ++counters.b_double_join; // never counted twice: the share keeps one join per draw
        counters.join_cycles += __rdtsc() - t0;
        return;
    }
    if (stamp_pass.special_pending) {
        stamp_pass.special_pending = false;
        pass->special = true;
        pass->certified = false;
    }
    stamp_pass.last_pass = pass->number;
    entry.b_joined = 1;
    entry.b_pipeline = pipeline;
    entry.b_begins = begins ? 1 : 0;
    entry.b_key_hash = key_hash;
    entry.b_ready = b_ready ? 1 : 0;
    ++pass->joined;
    pass->equal += entry.pipeline == pipeline;
    pass->key_equal += has_key && entry.key_hash == key_hash;
    // A disagreement on a certified draw decides whether S3 may replay the pass: name a few.
    if (entry.pipeline != 0 && entry.pipeline != pipeline) {
        const u64 n = ++counters.b_pointer_diff;
        if (Shadow() && n <= 8) {
            std::printf("Pass record disagreement: draw %#llx stamp %llu pass %llu record %#llx "
                        "key %#llx stage B %#llx key %#llx (ready %u/%u, key hash equal %u)\n",
                        (unsigned long long)packet, (unsigned long long)stamp,
                        (unsigned long long)pass->number, (unsigned long long)entry.pipeline,
                        (unsigned long long)entry.key_hash, (unsigned long long)pipeline,
                        (unsigned long long)key_hash, entry.ready, entry.b_ready,
                        has_key && entry.key_hash == key_hash);
        }
    }
    // A draw's own place in the cut: the first draw must begin on both sides, the others must not.
    const bool record_begins = slot->draw == 0;
    pass->begins_diff += record_begins != begins;
    counters.join_cycles += __rdtsc() - t0;
}

void Report() {
    if (!Enabled()) {
        return;
    }
    const u64 hz = runtime_tsc_frequency();
    const auto pct = [](u64 part, u64 whole) {
        return whole ? 100.0 * double(part) / double(whole) : 0.0;
    };
    u64 classes[ClassCount]{};
    u64 passes_seen = 0, passes_sound = 0, passes_open = 0, passes_excluded = 0;
    u64 passes_incomplete = 0, passes_late = 0, passes_overflow = 0;
    u64 sound_draws = 0, sound_joined = 0, sound_equal = 0, sound_key_equal = 0;
    u64 samples = 0;
    const auto sample = [&](const PassSlot& pass, u32 index, u8 cls) {
        if (samples >= 4) {
            return;
        }
        ++samples;
        const DrawEntry& entry = pass.draws[index];
        std::printf("Pass record exception: draw %#llx stamp %llu pass %llu class %s (ready %u, "
                    "found %u, pipeline %#llx, stage B %#llx, begins %u/%u)\n",
                    (unsigned long long)entry.packet, (unsigned long long)entry.stamp,
                    (unsigned long long)pass.number, ClassName(cls), entry.ready,
                    entry.pipeline != 0, (unsigned long long)entry.pipeline,
                    (unsigned long long)entry.b_pipeline, index == 0, entry.b_begins);
    };
    for (u32 i = 0; i < kPassSlots; ++i) {
        const PassSlot& pass = g_passes[i];
        if (pass.number == 0) {
            continue;
        }
        if (!pass.closed) {
            ++passes_open;
            continue;
        }
        ++passes_seen;
        const bool sound =
            pass.certified && !pass.special && !pass.port_task && pass.begins_diff == 0;
        const bool complete = pass.joined == pass.num_draws && pass.dropped == 0;
        if (pass.overflow) {
            ++passes_overflow;
        }
        if (!sound) {
            ++passes_excluded;
            passes_late += pass.special || pass.port_task;
        } else if (!complete) {
            // Stage B has not joined every draw of the pass yet (it runs behind the fold): the
            // pass is sound but its rate is not taken from a partial join.
            ++passes_incomplete;
        } else {
            ++passes_sound;
            sound_draws += pass.num_draws;
            sound_joined += pass.joined;
            sound_equal += pass.equal;
            sound_key_equal += pass.key_equal;
        }
        for (u32 d = 0; d < pass.num_draws; ++d) {
            const DrawEntry& entry = pass.draws[d];
            u8 cls = entry.draw_class;
            if (cls == ClassOk) {
                if (pass.task_start) {
                    cls = ClassTaskStart;
                } else if (pass.overflow) {
                    cls = ClassOverflow;
                } else if (pass.special) {
                    cls = ClassSpecial;
                } else if (pass.port_task) {
                    cls = ClassPortTask;
                } else if (!pass.certified) {
                    cls = ClassPassExcluded;
                }
            }
            ++classes[cls];
            if (cls != ClassOk) {
                sample(pass, d, cls);
            }
        }
    }
    const u64 draws = counters.draws;
    const double producer_ns =
        draws && hz ? double(counters.producer_cycles) / double(draws) / double(hz) * 1e9 : 0.0;
    const double search_ns = counters.search_calls && hz
                                 ? double(counters.search_cycles) /
                                       double(counters.search_calls) / double(hz) * 1e9
                                 : 0.0;
    const double join_ns = counters.join_calls && hz
                               ? double(counters.join_cycles) / double(counters.join_calls) /
                                     double(hz) * 1e9
                               : 0.0;
    // A rolling snapshot: the retained slots are scanned again every report, the draw and
    // cost tallies are cumulative, so the rate is not a per-window statistic.
    std::printf("Pass record (%s, retained sample): %llu draws published, %llu passes closed (%llu certified "
                "by the record), %llu draws dropped, %llu too long; retained closed passes %llu, "
                "sound %llu; cost %.1f ns/draw producer, %.1f ns/draw search, %.1f ns/draw join\n",
                Shadow() ? "shadow" : "skip", (unsigned long long)draws,
                (unsigned long long)counters.passes_closed,
                (unsigned long long)counters.passes_certified, (unsigned long long)counters.dropped,
                (unsigned long long)passes_overflow, (unsigned long long)passes_seen,
                (unsigned long long)passes_sound, producer_ns, search_ns, join_ns);
    std::printf("  certified passes: %llu sound (%.1f%% of retained closed), %llu draws; pointer "
                "equal %llu of %llu joined (%.2f%%), key hash equal %llu; gate %.1f%%: %s\n",
                (unsigned long long)passes_sound, pct(passes_sound, passes_seen),
                (unsigned long long)sound_draws, (unsigned long long)sound_equal,
                (unsigned long long)sound_joined, pct(sound_equal, sound_joined),
                (unsigned long long)sound_key_equal, double(kReportGate) / 10.0,
                sound_joined == 0 ? "no data"
                                  : (1000 * sound_equal / sound_joined >= kReportGate ? "PASS"
                                                                                      : "FAIL"));
    std::printf("  not counted: open %llu, incomplete join %llu, late mark %llu; excluded passes "
                "%llu\n",
                (unsigned long long)passes_open, (unsigned long long)passes_incomplete,
                (unsigned long long)passes_late, (unsigned long long)passes_excluded);
    std::printf("  draws by class:");
    for (u32 cls = 0; cls < ClassCount; ++cls) {
        if (classes[cls] != 0) {
            std::printf(" %s %llu;", ClassName(u8(cls)), (unsigned long long)classes[cls]);
        }
    }
    std::printf(" no admission user data %llu; joins: no record %llu, stale %llu; special "
                "without a pass %llu; port task unresolved %llu; pointer differs %llu; joined twice "
                "%llu\n",
                (unsigned long long)counters.no_ud, (unsigned long long)counters.b_no_record,
                (unsigned long long)counters.b_stale,
                (unsigned long long)counters.b_special_unresolved,
                (unsigned long long)counters.port_unresolved,
                (unsigned long long)counters.b_pointer_diff,
                (unsigned long long)counters.b_double_join);
    std::fflush(stdout);

    // The cumulative cost stays; the window's tallies reset.
    const u64 pd = counters.draws, pc = counters.producer_cycles;
    const u64 sc = counters.search_calls, sy = counters.search_cycles;
    const u64 jc = counters.join_calls, jy = counters.join_cycles;
    counters = Counters{};
    counters.draws = pd;
    counters.producer_cycles = pc;
    counters.search_calls = sc;
    counters.search_cycles = sy;
    counters.join_calls = jc;
    counters.join_cycles = jy;
}

} // namespace Vulkan::PassRecord
