// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/ready_pass_shadow.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <xxhash.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "common/hash.h"
#include "cp/cp_tasks.h"
#include "gcn/regs.h"
#include "render/pass_pool.h"
#include "render/pass_record.h"
#include "render/pipeline.h"
#include "render/rasterizer.h"
#include "render/ready_admission_shadow.h"
#include "render/ready_draw_pool.h"
#include "render/ready_key_shadow.h"
#include "shader/info.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "shim/gnm_state.h"

namespace Vulkan::ReadyPassShadow {
namespace {

using BbGnmShadow::PassDraw;
using BbGnmShadow::PassEvent;

#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__aarch64__)
inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

constexpr u32 kRingSlots = 1u << 16;
constexpr u32 kRingMask = kRingSlots - 1;
constexpr u32 kPipelineKeys = 1u << 14;
constexpr u32 kTaskKinds = 8;
constexpr u64 kReportEvery = 1u << 18;

/// The fields of a draw the pipeline analysis uses: what the record holds about the draw.
struct DrawFields {
    u64 vs = 0;
    u64 ps = 0;
    u32 color_mask = 0;
    std::array<u32, 8 * 11> color{};
    std::array<u32, 8> depth{};
    std::array<u32, 8> blend{};
    u32 color_control = 0;
    u32 shader_mask = 0;
    u32 primitive = 0;
    std::array<u32, 6> raster{};
};

enum Reason : u8 { ReasonNone = 0, ReasonFirst, ReasonTask, ReasonSignature };

enum Class : u8 {
    ClassNone = 0,
    ClassTask = 1,
    ClassClear = 2,
    ClassBarrier = 3,
    ClassLabel = 4,
    ClassDispatch = 5,
    ClassZpass = 6,
};

Class EventClass(u32 cls) {
    switch (cls) {
    case BbGnmShadow::PassEventTask: return ClassTask;
    case BbGnmShadow::PassEventClear: return ClassClear;
    case BbGnmShadow::PassEventBarrier: return ClassBarrier;
    case BbGnmShadow::PassEventLabel: return ClassLabel;
    case BbGnmShadow::PassEventDispatch: return ClassDispatch;
    case BbGnmShadow::PassEventZpass: return ClassZpass;
    default: return ClassNone;
    }
}

struct RecordedDraw {
    u64 sig = 0;
    u64 seq = 0;
    u64 pass = 0;
    u64 pass_start = 0;
    u64 vs = 0;
    u64 ps = 0;
    u64 key_prog = 0;
    u64 key_format = 0;
    u64 key_full = 0;
    ReadyKeyShadow::RecordKey key; ///< BB_GNM_READY_CAPTURE_KEY: the key the record names
    u8 begins = 0;
    u8 reason = 0;
    u8 ready = 0;
    u8 last_task_op = 0;
};

struct StageBDraw {
    u64 sig = 0;
    u64 full = 0;
    u64 seq = 0;
    u64 pass = 0;
    u64 pass_start = 0;
    u64 vs = 0;
    u64 ps = 0;
    u64 vs_reg = 0; ///< the program address in the draw's registers (the pipeline may cache another)
    u64 ps_reg = 0;
    u64 vs_hash = 0;
    u64 ps_hash = 0;
    u64 vs_state = 0;
    u64 ps_state = 0;
    u64 pipeline = 0;
    GraphicsPipelineKey key; ///< BB_GNM_READY_CAPTURE_KEY: the key of the pipeline picked
    u8 begins = 0;
    u8 full_begins = 0;
    u8 reason = 0;
    u8 ready = 0;
    u8 task_kind = 0xFF;
    u8 has_key = 0;
    u8 flags = 0; ///< 1 VertexPulled, 2 UsesTable, 4 UsesReadyImages, 8 the VS stage is absent
};

struct Slot {
    u64 packet = 0;
    u64 stamp = 0;
    bool has_r = false;
    bool has_b = false;
    RecordedDraw r;
    StageBDraw b;
};

struct CutState {
    u64 sig = 0;
    u64 full = 0;
    u64 seq = 0;
    u64 pass = 0;
    u64 pass_start = 0;
    bool open = false;
    bool full_open = false;
    bool after_task = false;
    u8 last_task_op = 0;
};

struct Counters {
    u64 r_draws = 0;
    u64 b_draws = 0;
    u64 joined = 0;
    u64 sig_equal = 0;
    u64 sig_diff = 0;
    u64 begin_both = 0;
    u64 begin_r_only = 0;
    u64 begin_b_only = 0;
    u64 r_task_missing = 0;
    u64 r_sig_missing = 0;
    u64 b_task_extra = 0;
    u64 b_sig_extra = 0;
    u64 full_split_only = 0;
    u64 order_inversions = 0;
    u64 ready_both = 0;
    u64 ready_r_only = 0;
    u64 ready_b_only = 0;
    u64 ready_neither = 0;
    u64 pgm_vs_equal = 0;
    u64 pgm_ps_equal = 0;
    u64 pgm_vs_diff = 0;
    u64 pgm_ps_diff = 0;
    u64 pgm_vs_reg_equal = 0;
    u64 pgm_ps_reg_equal = 0;
    u64 pgm_vs_reg_diff = 0;
    u64 pgm_ps_reg_diff = 0;
    u64 pass_r_starts = 0;
    u64 pass_b_starts = 0;
    u64 pass_len_equal = 0;
    u64 pass_len_diff = 0;
    u64 pass_len_diff_max = 0;
    u64 r_orphans = 0;
    u64 b_orphans = 0;
    u64 r_evicted = 0;
    u64 b_evicted = 0;
    u64 r_only_no_key = 0;
    u64 b_only_no_key = 0;
    u64 r_cycles = 0;
    u64 b_cycles = 0;
    u64 samples = 0;
    u64 pgm_samples = 0;
    u64 addr_conflicts = 0;
    std::array<u64, 256> r_task_ops{};
    std::array<u64, kTaskKinds> b_task_counts{};
};

struct PipelineVariant {
    u64 pipeline = 0;
    u64 vs_hash = 0;
    u64 ps_hash = 0;
    u64 vs_state = 0;
    u64 ps_state = 0;
};

struct PipelineStat {
    u64 draws = 0;
    u8 num_variants = 0;
    std::array<PipelineVariant, 4> variants{};
};

struct PipelineTotals {
    u64 lookups = 0;
    u64 keys_multi = 0;
    u64 draws_multi = 0;
    u64 hash_diff = 0;
    u64 state_diff = 0;
    u64 other_diff = 0;
    u64 overflow = 0;
    u32 max_variants = 0;
};

std::mutex ring_mutex;
// Allocated on the first Enabled(): the ring is ~59 MiB, and as a static array it paid its BSS
// and zero-initialization on every run, flag or not.
Slot* g_ring = nullptr;
Counters counters;

/// BB_GNM_READY_CAPTURE_KEY: the ordered tasks the port queued itself, with the position of the
/// packet that queued them. They arrive after the fold has published their submission (the fold
/// runs ahead), so they cannot close the recorded cut as they arrive; the report merges them by
/// position instead. A ring: only the joins still in `ring` are checked.
constexpr u32 kPortTaskSlots = 2048;
std::array<BbGnmShadow::PassPortTask, kPortTaskSlots> port_tasks{};
u64 port_tasks_seen = 0;

// Both sides' cut state; only touched under ring_mutex (the fold and stage B threads insert).
CutState recorded_cut;
CutState stage_b_cut;

// The last joined draw, for the order check.
u64 last_joined_b_seq = 0;
u64 last_joined_r_seq = 0;
bool have_joined = false;

// The newest submission each side has reached: an entry older than the other side's watermark
// can no longer be joined (the recording runs ahead of stage B by design).
u64 recorded_stamp = 0;
u64 stage_b_stamp = 0;

// Per-recorded-key pipeline sufficiency, keyed by (vs,ps), (vs,ps,formats) and the full state.
std::unordered_map<u64, PipelineStat> prog_keys;
std::unordered_map<u64, PipelineStat> format_keys;
std::unordered_map<u64, PipelineStat> full_keys;
PipelineTotals prog_totals;
PipelineTotals format_totals;
PipelineTotals full_totals;

// Stage B's program address -> hash, to notice a program rewritten at the same address.
std::unordered_map<u64, u64> pgm_hashes;

// Tasks stage B ran; the pointers stay between report windows, the counts do not.
std::array<const void*, kTaskKinds> task_ptrs{};
u32 num_task_ptrs = 0;

std::atomic<u64> b_draws_total{0};
std::atomic<bool> registered{false};

bool EnabledOnce() {
    const char* value = bb_env("BB_GNM_READY_CAPTURE_PASS");
    const bool pass = value != nullptr && std::strcmp(value, "shadow") == 0;
    // BB_GNM_READY_CAPTURE_KEY=shadow compares the pipeline key of the record with stage B's,
    // BB_V2_READY_DRAW_POOL=shadow builds the pool's RecordedPass from the same stream,
    // BB_PASS_RECORD_DECIDE builds the pass record S3 consumes, and
    // BB_V2_READY_ADMIT_RECORD=shadow joins the record's admission verdict with the scan's
    // decision: all need the same pass record and join, so they turn it on as well.
    return pass || ReadyKeyShadow::Enabled() || ReadyDrawPool::Enabled() ||
           PassRecord::Enabled() || ReadyAdmissionShadow::Enabled();
}

PipelineVariant VariantOf(const StageBDraw& b) {
    return {b.pipeline, b.vs_hash, b.ps_hash, b.vs_state, b.ps_state};
}

void AddPipelineKey(std::unordered_map<u64, PipelineStat>& map, PipelineTotals& totals, u64 key,
                    const StageBDraw& b) {
    ++totals.lookups;
    const auto found = map.find(key);
    if (found == map.end() && map.size() >= kPipelineKeys) {
        ++totals.overflow;
        return;
    }
    PipelineStat& stat = found == map.end() ? map[key] : found->second;
    ++stat.draws;
    const PipelineVariant variant = VariantOf(b);
    if (stat.num_variants == 0) {
        stat.variants[0] = variant;
        stat.num_variants = 1;
        return;
    }
    for (u8 i = 0; i < stat.num_variants; ++i) {
        if (stat.variants[i].pipeline == variant.pipeline) {
            if (stat.num_variants > 1) {
                ++totals.draws_multi;
            }
            return;
        }
    }
    // Another pipeline for the same recorded key: what the key does not name.
    const PipelineVariant& first = stat.variants[0];
    if (stat.num_variants == 1) {
        ++totals.keys_multi;
        if (variant.vs_hash != first.vs_hash || variant.ps_hash != first.ps_hash) {
            ++totals.hash_diff;
        } else if (variant.vs_state != first.vs_state || variant.ps_state != first.ps_state) {
            ++totals.state_diff;
        } else {
            ++totals.other_diff;
        }
    }
    if (stat.num_variants < stat.variants.size()) {
        stat.variants[stat.num_variants++] = variant;
    }
    totals.max_variants = std::max<u32>(totals.max_variants, stat.num_variants);
    ++totals.draws_multi;
}

/// The form of a draw the key models: `formats` leaves out the target addresses, `full` keeps
/// every word the recording has.
u64 DrawKey(const DrawFields& f, bool formats) {
    u8 bytes[8 + 8 + 4 + 8 * 11 * 4 + 8 * 4 + 8 * 4 + 4 * 4 + 6 * 4];
    size_t size = 0;
    const auto put = [&](const void* data, size_t length) {
        std::memcpy(bytes + size, data, length);
        size += length;
    };
    put(&f.vs, sizeof(f.vs));
    put(&f.ps, sizeof(f.ps));
    put(&f.color_mask, sizeof(f.color_mask));
    put(f.blend.data(), sizeof(f.blend));
    put(&f.color_control, sizeof(f.color_control));
    put(&f.shader_mask, sizeof(f.shader_mask));
    put(&f.primitive, sizeof(f.primitive));
    put(f.raster.data(), sizeof(f.raster));
    static constexpr u32 AddressWords[] = {0, 7, 9}; // CB_COLORn_BASE, CMASK_BASE, FMASK_BASE
    for (u32 cb = 0; cb < 8; ++cb) {
        if (((f.color_mask >> (cb * 4)) & 0xFu) == 0) {
            continue;
        }
        for (u32 word = 0; word < 11; ++word) {
            bool address = false;
            for (const u32 skip : AddressWords) {
                address |= formats && skip == word;
            }
            if (address) {
                const u32 zero = 0;
                put(&zero, sizeof(zero));
            } else {
                put(&f.color[size_t(cb) * 11 + word], sizeof(u32));
            }
        }
    }
    for (u32 word = 0; word < 8; ++word) {
        // DB_Z_READ_BASE, DB_STENCIL_READ_BASE, DB_Z_WRITE_BASE, DB_STENCIL_WRITE_BASE name the
        // surfaces a pass runs on, not the form of its draws.
        const bool address = formats && word >= 2 && word <= 5;
        if (address) {
            const u32 zero = 0;
            put(&zero, sizeof(zero));
        } else {
            put(&f.depth[word], sizeof(u32));
        }
    }
    return XXH3_64bits(bytes, size);
}

void AddPipelineKeys(const RecordedDraw& r, const StageBDraw& b) {
    AddPipelineKey(prog_keys, prog_totals, r.key_prog, b);
    AddPipelineKey(format_keys, format_totals, r.key_format, b);
    AddPipelineKey(full_keys, full_totals, r.key_full, b);
}

void SampleDrawMismatch(const Slot& slot) {
    if (counters.samples >= 8) {
        return;
    }
    ++counters.samples;
    std::printf("Ready pass shadow sample: draw %#llx stamp %llu sig recorded %016llx stage B "
                "%016llx (begins %u/%u), pgm %#llx/%#llx vs %#llx/%#llx, ready %u/%u\n",
                (unsigned long long)slot.packet, (unsigned long long)slot.stamp,
                (unsigned long long)slot.r.sig, (unsigned long long)slot.b.sig, slot.r.begins,
                slot.b.begins, (unsigned long long)slot.r.vs, (unsigned long long)slot.r.ps,
                (unsigned long long)slot.b.vs, (unsigned long long)slot.b.ps, slot.r.ready,
                slot.b.ready);
}

void SampleProgramMismatch(const Slot& slot) {
    if (counters.pgm_samples >= 8) {
        return;
    }
    ++counters.pgm_samples;
    std::printf("Ready pass shadow program sample: draw %#llx stamp %llu, pgm %#llx/%#llx vs "
                "%#llx/%#llx (registers %#llx/%#llx, hash %016llx/%016llx), ready %u/%u, "
                "pipeline %#llx flags %#x\n",
                (unsigned long long)slot.packet, (unsigned long long)slot.stamp,
                (unsigned long long)slot.r.vs, (unsigned long long)slot.r.ps,
                (unsigned long long)slot.b.vs, (unsigned long long)slot.b.ps,
                (unsigned long long)slot.b.vs_reg, (unsigned long long)slot.b.ps_reg,
                (unsigned long long)slot.b.vs_hash, (unsigned long long)slot.b.ps_hash,
                slot.r.ready, slot.b.ready, (unsigned long long)slot.b.pipeline, slot.b.flags);
}

u32 TaskIndex(const void* task) {
    for (u32 i = 0; i < num_task_ptrs; ++i) {
        if (task_ptrs[i] == task) {
            return i;
        }
    }
    if (num_task_ptrs >= kTaskKinds) {
        return 0xFF;
    }
    task_ptrs[num_task_ptrs] = task;
    return num_task_ptrs++;
}

void CompareLocked(Slot& slot) {
    const RecordedDraw& r = slot.r;
    const StageBDraw& b = slot.b;
    ++counters.joined;

    if (r.sig == b.sig) {
        ++counters.sig_equal;
    } else {
        ++counters.sig_diff;
        SampleDrawMismatch(slot);
    }
    if (r.vs == b.vs) {
        ++counters.pgm_vs_equal;
    } else {
        ++counters.pgm_vs_diff;
    }
    if (r.ps == b.ps) {
        ++counters.pgm_ps_equal;
    } else {
        ++counters.pgm_ps_diff;
    }
    if (r.vs != b.vs || r.ps != b.ps) {
        SampleProgramMismatch(slot);
    }
    if (r.vs == b.vs_reg) {
        ++counters.pgm_vs_reg_equal;
    } else {
        ++counters.pgm_vs_reg_diff;
    }
    if (r.ps == b.ps_reg) {
        ++counters.pgm_ps_reg_equal;
    } else {
        ++counters.pgm_ps_reg_diff;
    }
    if (r.ready && b.ready) {
        ++counters.ready_both;
    } else if (r.ready) {
        ++counters.ready_r_only;
    } else if (b.ready) {
        ++counters.ready_b_only;
    } else {
        ++counters.ready_neither;
    }

    if (r.begins && b.begins) {
        ++counters.begin_both;
        const u64 r_len = r.seq - r.pass_start;
        const u64 b_len = b.seq - b.pass_start;
        if (r_len == b_len) {
            ++counters.pass_len_equal;
        } else {
            ++counters.pass_len_diff;
            counters.pass_len_diff_max = std::max(counters.pass_len_diff_max,
                                                  r_len > b_len ? r_len - b_len : b_len - r_len);
        }
    } else if (r.begins) {
        ++counters.begin_r_only;
        if (r.reason == ReasonTask) {
            ++counters.r_task_missing;
            ++counters.r_task_ops[r.last_task_op];
        } else {
            ++counters.r_sig_missing;
        }
    } else if (b.begins) {
        ++counters.begin_b_only;
        if (b.reason == ReasonTask) {
            ++counters.b_task_extra;
            if (b.task_kind < num_task_ptrs) {
                ++counters.b_task_counts[b.task_kind];
            }
        } else {
            ++counters.b_sig_extra;
        }
    } else if (b.full_begins) {
        // The full target signature would cut here (the clear words changed) where the recorded
        // signature does not: the class of mismatches stage 2b has to carry.
        ++counters.full_split_only;
    }

    if (have_joined && b.seq > last_joined_b_seq && r.seq <= last_joined_r_seq) {
        ++counters.order_inversions;
    }
    last_joined_b_seq = b.seq;
    last_joined_r_seq = r.seq;
    have_joined = true;

    // Program address -> hash: a changed hash at one address means the record's address alone
    // does not name the program.
    for (const auto& [address, hash] : std::initializer_list<std::pair<u64, u64>>{
             {b.vs, b.vs_hash}, {b.ps, b.ps_hash}}) {
        if (address == 0) {
            continue;
        }
        auto [it, inserted] = pgm_hashes.emplace(address, hash);
        if (!inserted && it->second != hash) {
            ++counters.addr_conflicts;
            it->second = hash;
        }
    }

    AddPipelineKeys(r, b);
    // Every joined draw whose stage B key is known is compared, with or without a record: a
    // missing record is a miss of the key capture, not a draw to hide from the denominator.
    // Only the key comparison needs it: with the pool alone the record key is assembled for the
    // pool, and a full field comparison here would be work whose result is never printed.
    if (b.has_key != 0 && ReadyKeyShadow::Enabled()) {
        ReadyKeyShadow::NoteJoin(r.key, b.key);
    }
}

Slot& SlotFor(u64 packet, u64 stamp) {
    const u64 key = packet ^ (stamp * 0x9E3779B97F4A7C15ull);
    Slot& slot = g_ring[size_t(key) & kRingMask];
    if (slot.packet == packet && slot.stamp == stamp) {
        return slot;
    }
    if (slot.has_r && !slot.has_b) {
        ++counters.r_evicted;
    } else if (slot.has_b && !slot.has_r) {
        ++counters.b_evicted;
    }
    slot = Slot{};
    slot.packet = packet;
    slot.stamp = stamp;
    return slot;
}

void InsertRecorded(const PassDraw& draw) {
    const u64 t0 = __rdtsc();
    // Before the ring lock: the admission verdict walks the publication table and must not
    // delay stage B's joins behind the fold's own work.
    ReadyAdmissionShadow::NoteRecorded(draw);
    DrawFields fields;
    fields.vs = draw.vs_pgm;
    fields.ps = draw.ps_pgm;
    fields.color_mask = draw.color_mask;
    fields.color = draw.color;
    fields.depth = draw.depth;
    fields.blend = draw.blend;
    fields.color_control = draw.color_control;
    fields.shader_mask = draw.shader_mask;
    fields.primitive = draw.primitive;
    fields.raster = draw.raster;
    const u64 sig = PassPool::TargetSignatureRecorded(draw.color_mask, draw.color.data(), 11,
                                                      draw.depth.data());
    const u64 key_prog = HashCombine(draw.vs_pgm, draw.ps_pgm * 0x9E3779B97F4A7C15ull);
    const u64 key_format = DrawKey(fields, true);
    const u64 key_full = DrawKey(fields, false);

    std::lock_guard lock{ring_mutex};
    CutState& cut = recorded_cut;
    const bool begins = !cut.open || sig != cut.sig;
    const u8 reason = !begins ? ReasonNone
                     : !cut.open ? (cut.after_task ? ReasonTask : ReasonFirst)
                                 : ReasonSignature;
    if (begins) {
        ++cut.pass;
        cut.pass_start = cut.seq;
        ++counters.pass_r_starts;
    }
    cut.sig = sig;
    cut.open = true;
    cut.after_task = false;
    RecordedDraw entry;
    entry.sig = sig;
    entry.seq = cut.seq++;
    entry.pass = cut.pass;
    entry.pass_start = cut.pass_start;
    entry.vs = draw.vs_pgm;
    entry.ps = draw.ps_pgm;
    entry.key_prog = key_prog;
    entry.key_format = key_format;
    entry.key_full = key_full;
    entry.begins = begins ? 1 : 0;
    entry.reason = reason;
    entry.ready = draw.ready ? 1 : 0;
    entry.last_task_op = cut.last_task_op;
    if (ReadyKeyShadow::Enabled() || ReadyDrawPool::Enabled() || PassRecord::Enabled()) {
        // Assembled here, on the fold thread, from the draw's own words and its admission slot:
        // stage B later compares it with the key of the pipeline it picked (key shadow), the draw
        // pool searches that key read-only (2b-2a), and the pass record publishes it for S3.
        entry.key = ReadyKeyShadow::Build(draw);
    }
    cut.last_task_op = 0;
    ++counters.r_draws;
    recorded_stamp = std::max(recorded_stamp, draw.stamp);

    if (draw.packet == 0) {
        ++counters.r_only_no_key;
    } else {
        Slot& slot = SlotFor(draw.packet, draw.stamp);
        if (slot.has_r) {
            ++counters.r_evicted;
        } else {
            slot.r = entry;
            slot.has_r = true;
            if (slot.has_b) {
                CompareLocked(slot);
            }
        }
    }
    if (ReadyDrawPool::Enabled()) {
        // The pool has its own cut and ring; the key was just assembled from the same admission
        // slot, so it is handed over instead of being rebuilt.
        ReadyDrawPool::InsertRecorded(draw, entry.key);
    }
    if (PassRecord::Enabled()) {
        PassRecord::InsertRecorded(draw, entry.key, sig);
    }
    counters.r_cycles += __rdtsc() - t0;
}

void NoteRecordedEvent(const PassEvent& event) {
    std::lock_guard lock{ring_mutex};
    CutState& cut = recorded_cut;
    switch (EventClass(event.cls)) {
    case ClassTask:
        cut.open = false;
        cut.full_open = false;
        cut.after_task = true;
        cut.last_task_op = u8(event.op);
        break;
    case ClassZpass:
        // Only an occlusion event the port translates becomes an ordered task on stage B.
        if (Rasterizer::OcclusionTranslated()) {
            cut.open = false;
            cut.full_open = false;
            cut.after_task = true;
            cut.last_task_op = u8(event.op);
        }
        break;
    default:
        break;
    }
    if (ReadyDrawPool::Enabled()) {
        ReadyDrawPool::NoteRecordedEvent(event);
    }
    if (PassRecord::Enabled()) {
        PassRecord::NoteRecordedEvent(event);
    }
}

/// BB_GNM_READY_CAPTURE_KEY: an ordered task the port queued itself. It has no packet in the
/// folded stream and arrives after the fold published its submission, so it does not touch the
/// incremental cut; the report places it by (stamp, packet).
std::atomic<u64> port_task_calls{0};
std::atomic<u64> port_task_cycles{0};

void InsertPortTask(const BbGnmShadow::PassPortTask& task) {
    if (!Enabled() || task.stamp == 0) {
        return;
    }
    const u64 t0 = __rdtsc();
    {
        std::lock_guard lock{ring_mutex};
        port_tasks[size_t(port_tasks_seen) % kPortTaskSlots] = task;
        ++port_tasks_seen;
        if (ReadyDrawPool::Enabled()) {
            ReadyDrawPool::NotePortTask(task);
        }
        if (PassRecord::Enabled()) {
            PassRecord::NotePortTask(task);
        }
    }
    port_task_calls.fetch_add(1, std::memory_order_relaxed);
    port_task_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

const char* TaskName(const void* task) {
    namespace Tasks = BbCp::Tasks;
    if (task == reinterpret_cast<const void*>(&Tasks::EventWriteEopTask)) return "EOP";
    if (task == reinterpret_cast<const void*>(&Tasks::EventWriteEosTask)) return "EOS";
    if (task == reinterpret_cast<const void*>(&Tasks::WriteDataTask)) return "WRITE_DATA";
    if (task == reinterpret_cast<const void*>(&Tasks::DmaDataTask)) return "DMA_DATA";
    if (task == reinterpret_cast<const void*>(&Tasks::ZpassDoneTask)) return "ZPASS";
    if (task == reinterpret_cast<const void*>(&Tasks::CopyDataTask)) return "COPY_DATA";
    if (task == reinterpret_cast<const void*>(&Tasks::FlipTask)) return "FLIP";
    if (task == reinterpret_cast<const void*>(&Tasks::GpuClockCopyTask)) return "GPU_CLOCK";
    if (task == reinterpret_cast<const void*>(&Tasks::MemSemaphoreSignalTask)) return "SEMAPHORE";
    return nullptr;
}

/// The deferred check of the port's ordered tasks: stage B's cut includes every task packet it
/// runs, the folded stream has no packet for the tasks the port queues itself. Their side channel
/// carries (stamp, packet); this replays the joined draws in stage B order and cuts the recorded
/// pass as if each task sat right after the draw of its packet (or before its submission's first
/// draw when the packet is 0), then compares that with stage B's cut.
void ReportPortBoundariesLocked() {
    const u64 count = std::min<u64>(port_tasks_seen, kPortTaskSlots);
    if (count == 0) {
        std::printf("  port tasks: none queued inside a submission (the record has no task to "
                    "place)\n");
        return;
    }
    const u64 base = port_tasks_seen > kPortTaskSlots ? port_tasks_seen - kPortTaskSlots : 0;
    std::unordered_set<u64> after_packet;
    std::unordered_map<u64, std::vector<u64>> stamp_packets;
    std::vector<u64> before_stamp;
    after_packet.reserve(size_t(count) * 2);
    for (u64 i = base; i < port_tasks_seen; ++i) {
        const BbGnmShadow::PassPortTask& task = port_tasks[size_t(i) % kPortTaskSlots];
        if (task.packet == 0) {
            before_stamp.push_back(task.stamp);
        } else {
            after_packet.insert(task.stamp ^ (task.packet * 0x9E3779B97F4A7C15ull));
            stamp_packets[task.stamp].push_back(task.packet);
        }
    }
    std::sort(before_stamp.begin(), before_stamp.end());
    before_stamp.erase(std::unique(before_stamp.begin(), before_stamp.end()), before_stamp.end());

    std::vector<const Slot*> joined;
    for (u32 i = 0; i < kRingSlots; ++i) {
        const Slot& slot = g_ring[i];
        if (slot.has_r && slot.has_b) {
            joined.push_back(&slot);
        }
    }
    std::sort(joined.begin(), joined.end(),
              [](const Slot* a, const Slot* b) { return a->b.seq < b->b.seq; });

    u64 pairs = 0, equal = 0, closures = 0, missing = 0, extra = 0;
    u64 window_stamp = ~u64(0);
    std::unordered_set<u64> stamp_draw_packets;
    const Slot* prev = nullptr;
    for (const Slot* slot : joined) {
        const StageBDraw& b = slot->b;
        const RecordedDraw& r = slot->r;
        const u64 stamp = slot->stamp;
        if (stamp != window_stamp) {
            window_stamp = stamp;
            stamp_draw_packets.clear();
        }
        if (prev != nullptr) {
            ++pairs;
            bool closure = after_packet.contains(prev->stamp ^
                                                 (prev->packet * 0x9E3779B97F4A7C15ull));
            if (!closure && !before_stamp.empty()) {
                const auto it =
                    std::upper_bound(before_stamp.begin(), before_stamp.end(), prev->stamp);
                closure = it != before_stamp.end() && *it < stamp;
                closure |= it != before_stamp.end() && *it == stamp && stamp > prev->stamp;
            }
            if (!closure) {
                const auto tasks = stamp_packets.find(stamp);
                if (tasks != stamp_packets.end()) {
                    for (const u64 packet : tasks->second) {
                        if (stamp_draw_packets.contains(packet)) {
                            closure = true;
                            break;
                        }
                    }
                }
            }
            const bool final_begins = r.begins != 0 || closure;
            if (final_begins == (b.begins != 0)) {
                ++equal;
            } else if (b.begins) {
                ++missing;
            } else {
                ++extra;
            }
            if (closure && r.begins == 0) {
                ++closures;
            }
        }
        stamp_draw_packets.insert(slot->packet);
        prev = slot;
    }
    const auto pct = [](u64 part, u64 whole) {
        return whole ? 100.0 * double(part) / double(whole) : 0.0;
    };
    const double hz = double(BineHost::TscFrequency());
    const u64 calls = port_task_calls.load(std::memory_order_relaxed);
    const double task_ns =
        calls != 0 && hz > 0.0
            ? double(port_task_cycles.load(std::memory_order_relaxed)) / double(calls) / hz * 1e9
            : 0.0;
    std::printf("  port tasks: %llu queued inside a submission (side channel %.1f ns/task); "
                "cut including them over %llu joined pairs: agree %.2f%% (needed a task closure "
                "%llu, stage B only %llu, record only %llu)\n",
                (unsigned long long)count, task_ns, (unsigned long long)pairs, pct(equal, pairs),
                (unsigned long long)closures, (unsigned long long)missing,
                (unsigned long long)extra);
}

void SweepOrphansLocked() {
    for (u32 i = 0; i < kRingSlots; ++i) {
        Slot& slot = g_ring[i];
        if (slot.has_r && !slot.has_b && slot.stamp < stage_b_stamp) {
            ++counters.r_orphans;
            slot = Slot{};
        } else if (!slot.has_r && slot.has_b && slot.stamp < recorded_stamp) {
            ++counters.b_orphans;
            slot = Slot{};
        }
    }
}

void ReportPipeline(const char* what, const PipelineTotals& totals, std::size_t keys) {
    std::printf("  %s: %llu draws over %zu keys, %llu keys with more than one pipeline (%.2f%% "
                "of the draws used one); first second variant differs by program hash %llu, "
                "ready state %llu, other %llu; max %u variants%s\n",
                what, (unsigned long long)totals.lookups, keys,
                (unsigned long long)totals.keys_multi,
                totals.lookups ? 100.0 * double(totals.draws_multi) / double(totals.lookups) : 0.0,
                (unsigned long long)totals.hash_diff, (unsigned long long)totals.state_diff,
                (unsigned long long)totals.other_diff, totals.max_variants,
                totals.overflow ? " (key table overflow; shares are a sample)" : "");
}

} // namespace

bool Enabled() {
    static const bool on = [] {
        const bool enabled = EnabledOnce();
        if (enabled) {
            g_ring = new Slot[kRingSlots]();
        }
        return enabled;
    }();
    return on;
}

void Register() {
    if (!Enabled() || registered.exchange(true)) {
        return;
    }
    const bool key = ReadyKeyShadow::Enabled();
    const bool pool = ReadyDrawPool::Enabled();
    const bool admit_shadow = ReadyAdmissionShadow::Enabled();
    const bool record = PassRecord::Enabled();
    // The record admission (both its shadow and its authority mode) fills the draws' user data;
    // the pass record publishes them for S3.
    const bool admit = admit_shadow || BbGnmShadow::AdmitWanted() || record;
    // The port task channel exists for the key comparison and the pool's pass class; the
    // pass-only mode keeps its old stream and does not take the ring lock on the command
    // processor's thread. The admission needs the extended stage state (stage_mode) as well.
    const bool extended = key || pool || admit || record;
    BbGnmShadow::SetPassSink(&InsertRecorded, &NoteRecordedEvent,
                             extended ? &InsertPortTask : nullptr, extended, admit);
    std::printf("Ready pass shadow: recording passes from the libGnm fold and stage B "
                "(BB_GNM_READY_CAPTURE_PASS=shadow); pipeline key comparison %s; draw pool %s; "
                "pass record %s; record admission %s\n",
                key ? "on (BB_GNM_READY_CAPTURE_KEY=shadow)" : "off",
                pool ? "shadow (BB_V2_READY_DRAW_POOL)" : "off",
                record ? (PassRecord::Shadow() ? "shadow (BB_PASS_RECORD_DECIDE)"
                                               : "skip (BB_PASS_RECORD_DECIDE)")
                       : "off",
                admit_shadow ? "shadow (BB_V2_READY_ADMIT_RECORD)"
                             : (admit ? "on (the record admission or the pass record)" : "off"));
}

void NoteStageBDraw(const Pipeline* pipeline, u64 packet, u64 stamp, const Gcn::Regs& regs,
                    bool special) {
    if (!Enabled()) {
        return;
    }
    const u64 t0 = __rdtsc();
    StageBDraw entry;
    entry.sig = PassPool::TargetSignatureRecorded(regs);
    entry.full = PassPool::TargetSignature(regs);
    const auto* graphics = pipeline != nullptr && !pipeline->IsCompute()
                               ? static_cast<const GraphicsPipeline*>(pipeline)
                               : nullptr;
    if (graphics != nullptr) {
        const auto stages = graphics->GetStages();
        const Shader::Info* vs = stages[u32(Shader::SwStage::Vertex)];
        const Shader::Info* ps = stages[u32(Shader::SwStage::Fragment)];
        entry.vs = vs != nullptr ? vs->pgm_base : 0;
        entry.ps = ps != nullptr ? ps->pgm_base : 0;
        entry.vs_reg = reinterpret_cast<u64>(regs.vs_program.Address());
        entry.ps_reg = reinterpret_cast<u64>(regs.ps_program.Address());
        entry.vs_hash = vs != nullptr ? vs->pgm_hash : 0;
        entry.ps_hash = ps != nullptr ? ps->pgm_hash : 0;
        entry.vs_state = graphics->ReadyStageState(u32(Shader::SwStage::Vertex));
        entry.ps_state = graphics->ReadyStageState(u32(Shader::SwStage::Fragment));
        entry.pipeline = reinterpret_cast<u64>(graphics);
        entry.ready = graphics->UsesReady() ? 1 : 0;
        entry.flags = (graphics->VertexPulled() ? 1 : 0) | (graphics->UsesTable() ? 2 : 0) |
                      (graphics->UsesReadyImages() ? 4 : 0) | (vs == nullptr ? 8 : 0);
        if (ReadyKeyShadow::Enabled() || ReadyDrawPool::Enabled() || PassRecord::Enabled()) {
            // The key of the pipeline stage B actually picked: the oracle of the comparison.
            entry.key = graphics->GetGraphicsKey();
            entry.has_key = 1;
        }
    } else {
        entry.pipeline = reinterpret_cast<u64>(pipeline);
        entry.ready = 0;
    }
    bool report_due = false;
    {
        std::lock_guard lock{ring_mutex};
        CutState& cut = stage_b_cut;
        const bool begins = !cut.open || entry.sig != cut.sig;
        const bool full_begins = !cut.full_open || entry.full != cut.full;
        entry.begins = begins ? 1 : 0;
        entry.full_begins = full_begins ? 1 : 0;
        entry.reason = !begins ? ReasonNone
                       : !cut.open ? (cut.after_task ? ReasonTask : ReasonFirst)
                                   : ReasonSignature;
        entry.task_kind = cut.after_task ? cut.last_task_op : 0xFF;
        if (begins) {
            ++cut.pass;
            cut.pass_start = cut.seq;
            ++counters.pass_b_starts;
        }
        cut.sig = entry.sig;
        cut.full = entry.full;
        cut.open = true;
        cut.full_open = true;
        cut.after_task = false;
        cut.last_task_op = 0;
        entry.seq = cut.seq++;
        entry.pass = cut.pass;
        entry.pass_start = cut.pass_start;
        stage_b_stamp = std::max(stage_b_stamp, stamp);

        ++counters.b_draws;
        if (packet == 0) {
            ++counters.b_only_no_key;
        } else {
            Slot& slot = SlotFor(packet, stamp);
            if (slot.has_b) {
                ++counters.b_evicted;
            } else {
                slot.b = entry;
                slot.has_b = true;
                if (slot.has_r) {
                    CompareLocked(slot);
                }
            }
        }
        if (ReadyDrawPool::Enabled()) {
            const u64 key_hash =
                entry.has_key != 0 ? std::hash<GraphicsPipelineKey>{}(entry.key) : 0;
            ReadyDrawPool::NoteStageBDraw(
                entry.pipeline, packet, stamp, entry.sig, key_hash, entry.key,
                entry.has_key != 0, entry.ready != 0, begins, u8(entry.reason),
                graphics != nullptr ? u32(graphics->ReadyRefusal())
                                    : u32(ShaderV2::ReadyRefusal::Unknown),
                graphics != nullptr ? graphics->ReadyRefusalStage() : 0xFFu);
        }
        if (PassRecord::Enabled()) {
            const u64 key_hash =
                entry.has_key != 0 ? std::hash<GraphicsPipelineKey>{}(entry.key) : 0;
            PassRecord::NoteStageBDraw(entry.pipeline, key_hash, entry.has_key != 0,
                                       entry.ready != 0, packet, stamp, begins, special);
        }
        counters.b_cycles += __rdtsc() - t0;
        const u64 total = b_draws_total.fetch_add(1, std::memory_order_relaxed) + 1;
        report_due = total % kReportEvery == 0;
    }
    // Outside the ring lock: the join reads the scan's decision ring and this draw's record
    // verdict, and never calls back into the pass shadow.
    ReadyAdmissionShadow::NoteStageBDraw(
        packet, stamp, graphics != nullptr ? u32(graphics->ReadyRefusal())
                                           : u32(ShaderV2::ReadyRefusal::Unknown));
    if (report_due) {
        Report();
    }
}

void NoteStageBTask(const void* task, bool boundary) {
    if (!Enabled()) {
        return;
    }
    std::lock_guard lock{ring_mutex};
    // Every task packet closes the open draw pass (PassPool::NoteTask); boundary only says
    // whether it also ended the pool's segment.
    stage_b_cut.open = false;
    stage_b_cut.full_open = false;
    stage_b_cut.after_task = true;
    stage_b_cut.last_task_op = u8(TaskIndex(task));
    (void)boundary;
    if (ReadyDrawPool::Enabled()) {
        ReadyDrawPool::NoteStageBTask(boundary);
    }
}

void NoteStageBDispatch() {
    if (!Enabled()) {
        return;
    }
    std::lock_guard lock{ring_mutex};
    // A dispatch between draws of the same targets stays inside their pass (PassPool::NoteDispatch).
    if (ReadyDrawPool::Enabled()) {
        ReadyDrawPool::NoteStageBDispatch();
    }
}

void Report() {
    if (!Enabled()) {
        return;
    }
    static u64 start_cycles = 0;
    static bool started = false;
    std::lock_guard lock{ring_mutex};
    SweepOrphansLocked();
    const u64 now = __rdtsc();
    const double hz = double(BineHost::TscFrequency());
    if (!started) {
        start_cycles = now;
        started = true;
    }
    const double seconds = hz > 0.0 ? double(now - start_cycles) / hz : 0.0;
    const u64 joined = counters.joined;
    const auto pct = [](u64 part, u64 whole) {
        return whole ? 100.0 * double(part) / double(whole) : 0.0;
    };
    const u64 joined_starts =
        counters.begin_both + counters.begin_r_only + counters.begin_b_only;
    std::printf("Ready pass shadow (%.1f s since start): recorded %llu draws, stage B %llu, "
                "joined %llu (%.1f%% of stage B); signatures equal %.2f%%, pass starts agree "
                "%.2f%% of joined starts, order inversions %llu\n",
                seconds, (unsigned long long)counters.r_draws,
                (unsigned long long)counters.b_draws, (unsigned long long)joined,
                pct(joined, counters.b_draws), pct(counters.sig_equal, joined),
                pct(counters.begin_both, joined_starts),
                (unsigned long long)counters.order_inversions);
    std::printf("  boundaries: both %llu, recorded only %llu (task %llu, signature %llu), stage B "
                "only %llu (task %llu, signature %llu); full signature splits only %llu; passes "
                "recorded %llu, stage B %llu; equal length %llu, differ %llu (max %llu)\n",
                (unsigned long long)counters.begin_both,
                (unsigned long long)counters.begin_r_only,
                (unsigned long long)counters.r_task_missing,
                (unsigned long long)counters.r_sig_missing,
                (unsigned long long)counters.begin_b_only,
                (unsigned long long)counters.b_task_extra,
                (unsigned long long)counters.b_sig_extra,
                (unsigned long long)counters.full_split_only,
                (unsigned long long)counters.pass_r_starts,
                (unsigned long long)counters.pass_b_starts,
                (unsigned long long)counters.pass_len_equal,
                (unsigned long long)counters.pass_len_diff,
                (unsigned long long)counters.pass_len_diff_max);
    std::printf("  unmatched: recorded only %llu, stage B only %llu (no packet key: %llu / %llu); "
                "evicted before a join: %llu recorded, %llu stage B\n",
                (unsigned long long)counters.r_orphans, (unsigned long long)counters.b_orphans,
                (unsigned long long)counters.r_only_no_key,
                (unsigned long long)counters.b_only_no_key, (unsigned long long)counters.r_evicted,
                (unsigned long long)counters.b_evicted);
    std::printf("  programs: pipeline base vertex %.2f%%, pixel %.2f%%; registers vertex %.2f%%, "
                "pixel %.2f%%; Ready flag agree %.2f%% (both %llu, recorded only %llu, stage B only "
                "%llu, neither %llu); address with two hashes: %llu\n",
                pct(counters.pgm_vs_equal, joined), pct(counters.pgm_ps_equal, joined),
                pct(counters.pgm_vs_reg_equal, joined), pct(counters.pgm_ps_reg_equal, joined),
                pct(counters.ready_both + counters.ready_neither, joined),
                (unsigned long long)counters.ready_both, (unsigned long long)counters.ready_r_only,
                (unsigned long long)counters.ready_b_only, (unsigned long long)counters.ready_neither,
                (unsigned long long)counters.addr_conflicts);
    ReportPipeline("recorded programs", prog_totals, prog_keys.size());
    ReportPipeline("programs and fixed-function state", format_totals, format_keys.size());
    ReportPipeline("the whole recording", full_totals, full_keys.size());
    std::printf("  stage B tasks (which closed a pass) by pointer:");
    for (u32 i = 0; i < num_task_ptrs; ++i) {
        const char* name = TaskName(task_ptrs[i]);
        if (name != nullptr) {
            std::printf(" %s %llu", name, (unsigned long long)counters.b_task_counts[i]);
        } else {
            std::printf(" %p %llu", task_ptrs[i],
                        (unsigned long long)counters.b_task_counts[i]);
        }
    }
    std::printf("\n  recorded tasks without a stage B task by PM4 opcode:");
    bool any_task = false;
    for (u32 op = 0; op < counters.r_task_ops.size(); ++op) {
        if (counters.r_task_ops[op] != 0) {
            std::printf(" %#x:%llu", op, (unsigned long long)counters.r_task_ops[op]);
            any_task = true;
        }
    }
    if (!any_task) {
        std::printf(" none");
    }
    std::printf("\n  cost: recorded side %.1f ns/draw (fold thread), stage B side %.1f ns/draw\n",
                counters.r_draws && hz > 0.0
                    ? double(counters.r_cycles) / double(counters.r_draws) / hz * 1e9
                    : 0.0,
                counters.b_draws && hz > 0.0
                    ? double(counters.b_cycles) / double(counters.b_draws) / hz * 1e9
                    : 0.0);
    ReportPortBoundariesLocked();
    ReadyKeyShadow::Report();
    if (ReadyDrawPool::Enabled()) {
        ReadyDrawPool::Report();
    }
    if (PassRecord::Enabled()) {
        PassRecord::Report();
    }
    ReadyAdmissionShadow::Report();
    std::fflush(stdout);
}

} // namespace Vulkan::ReadyPassShadow
