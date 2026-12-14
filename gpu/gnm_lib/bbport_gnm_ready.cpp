// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "gnm_lib/bbport_gnm_ready.h"
#include "cp/zero_cp_assembler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

#include "cp/cp_packets.h"
#include "cp/cp_pm4.h"
#include "platform/ps4_common.h"
#include "gcn/regs.h"
#include "gcn/regs_shader.h"
#include "gcn/sharps.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_ready_overlap.h"
#include "gnm_lib/bbport_gnm_ready_queue.h"
#include "gnm_lib/bbport_gnm_ready_workers.h"
#include "render/v2_ready_hook_traps.h"
#include "resources/ready_value_epoch.h"
#include "resources/ready_vs_motion_classify.h"
#include "resources/ready_value_registry.h"
#include "resources/ready_value_shadow.h"
#include "shader/abi_v2/bindings.h"
#include "shader/runtime_info.h"
#include "shader/v2/plan/sampler_edits.h"
#include "platform/ps4_core_api.h"
#include "shim/gnm_fold_profile.h"
#include "shim/gnm_state.h"

// runtime_memory.c: the guest mapping table's clamped length (gpu_traps.c). The record's V#
// snapshot reads an SRT the game may have unmapped since the submission, so it checks the
// mapping first and still guards the copy against a page the GPU thread has read-protected.

namespace BbGnmReady {

/// Names the V2Ready status as the registry's own; a switch, so reordering either enum fails the
/// build instead of silently remapping the memo.
inline BbResources::ReadyValues::ValueStatus ValueStatusOf(u8 status) noexcept {
    using BbResources::ReadyValues::ValueStatus;
    switch (status) {
    case 0: // Missing
        return ValueStatus::Missing;
    case 1: // Pending
        return ValueStatus::Pending;
    case 2: // PublishedEligible
        return ValueStatus::PublishedEligible;
    case 3: // ContextUnavailable
        return ValueStatus::ContextUnavailable;
    default:
        break;
    }
    return ValueStatus::None;
}

namespace {

constexpr u64 kAddressMask = 0xFFFFFFFFFFFFull;
constexpr u32 kShWords = 0x200;
constexpr u32 kShBitsetWords = kShWords / 64;
constexpr u32 kPsBlock = 0x08;
constexpr u32 kVsBlock = 0x48;
constexpr u32 kGsBlock = 0x88;
constexpr u32 kEsBlock = 0xC8;
constexpr u32 kHsBlock = 0x108;
constexpr u32 kLsBlock = 0x148;
constexpr u32 kStageHeaderWords = 4;
constexpr u32 kUserDataDwords = 16;
constexpr u32 kComputeShOffset = 0x200;
constexpr u32 kStageEnableContextOffset = 0x02D5;

constexpr u32 kMaxIndirectDepth = 4;
constexpr u32 kMaxNopRunDwords = 16;
constexpr u32 kMaxReadyChunks = 32;
constexpr u32 kMaxAdmittedPerDraw = 32;
constexpr u32 kMaxPublishedVariants = 24;

constexpr u32 kRingSlots = 32768;
constexpr u32 kIndexSlots = 131072;
constexpr u32 kLibSets = 131072;
constexpr u32 kLibWays = 4;

/// The scan's publication stamp, so the shadow can tell whether the record verdict was computed
/// after the scan's own moment (the fold lags the submission thread).
u64 ReadTsc() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

enum class ReadyRegStatus : u8 {
    Missing = 0,
    Pending = 1,
    PublishedEligible = 2,
    ContextUnavailable = 3,
};

struct PublishedVariant {
    u64 pgm_addr = 0;
    u64 pgm_hash = 0;
    u32 sw_stage = 0;
    u64 stage_state = 0;
    u16 root_ptr_mask = 0;
    u16 cpu_root_ptr_mask = 0;
    std::array<u32, 16> root_read_bytes{};
    u16 sharp_ud_mask = 0;
    u32 flags = kStageReady;
    u32 mrt_mask = 0;
    FetchSpecDesc fetch{};
    bool force_degamma = false;
    bool uses_scene_mip_bias = false;
    bool has_images = false;
    std::vector<BineReadyResourceSlot> resources;
    /// A motion vertex variant's storage-buffer descriptors (the motion-buffer rule's input).
    std::vector<BineReadyDescriptorBinding> vertex_sharps;
    bool vertex_sharps_known = false;
};

struct StageKey {
    u64 pgm_addr = 0;
    u32 sw_stage = 0;

    bool operator==(const StageKey&) const = default;
};

struct StageKeyHash {
    std::size_t operator()(const StageKey& k) const noexcept {
        u64 h = k.pgm_addr * 0x9E3779B97F4A7C15ull;
        h ^= u64(k.sw_stage) * 0xBF58476D1CE4E5B9ull;
        return std::size_t(h ^ (h >> 30));
    }
};

struct AdmittedStage {
    u64 pgm_hash = 0;
    u64 stage_state = 0;
    u64 ready_fetch = 0;
    u32 sw_stage = 0;
    u32 flags = kStageReady;
    u32 mrt_mask = 0;
    u32 pad = 0;
};

struct DrawSlot {
    std::atomic<u64> seq{0};
    u64 cmdptr = 0;
    u64 stamp = 0;
    u64 invalidation_epoch = 0;
    u64 gpu_write_seq = 0;
    u64 required_seq = 0;
    u64 chunk_epoch = 0;
    u32 chunk_count = 0;
    u32 admitted_count = 0;
    /// BB_GNM_LIB_ADMIT_CONTRACTS: the one-shot command-buffer ranges the admission relied on
    /// instead of chunks; BeginDraw asks again whether any of them was written meanwhile.
    BbGnmAdmitContracts::OneShotRanges oneshot{};
    /// The pair gate's answer for this draw: 0 unknown (the selection did not publish), 1 the
    /// Ready pair drew it, 2 the non-Ready twin did. Written after the admission slot, from the
    /// same thread that holds it (PublishPairReady), and read by the record with the slot.
    std::atomic<u32> pair_ready{0};
    /// The admission's answer for the vertex stage's skeleton V# (BbResources::VsMotionBuf).
    BbResources::VsMotionBuf vs_motion_buf = BbResources::VsMotionBuf::Unknown;
    u32 chunks[kMaxReadyChunks]{};
    AdmittedStage admitted[kMaxAdmittedPerDraw]{};
    /// BB_V2_READY_INDEX_ON_WORKERS: the push block T#/S# index halves the worker built while
    /// it resolved this draw, with the mirror stamps that say they are still its answer. Plain
    /// members: the seqlock already orders them, and a draw reads them after checking `seq`.
    BineReadyIndexBlock index{};
};

/// BB_V2_READY_ADMIT_RECORD: the scan's decision for one draw. Kept out of DrawSlot on purpose:
/// a refused draw has no admission slot, and HasPublishedDraw/BeginDraw/PublishPairReady keep
/// their "the slot is an admitted draw" meaning (audit I4 of the plan).
struct DrawDecisionSlot {
    std::atomic<u64> seq{0};
    u64 cmdptr = 0;
    u64 stamp = 0;
    u64 stage_digest = 0;
    u64 tsc = 0;
    u8 reason = 0;
    u8 admitted_count = 0;
    bool seq_rejected = false;
};

struct LibSetBucket {
    std::atomic<u64> addrs[kLibWays]{};
    std::atomic<u32> next_way{0};
};

struct CpMirror {
    std::array<u32, kShWords> sh{};
    std::array<u64, kShBitsetWords> valid{};
    u16 ps_ud_lib_mask = 0;
    u16 vs_ud_lib_mask = 0;
    u16 gs_ud_lib_mask = 0;
    u16 es_ud_lib_mask = 0;
    u16 hs_ud_lib_mask = 0;
    u16 ls_ud_lib_mask = 0;
    u32 stage_enable = 0;
    bool stage_enable_known = true;
    bool lib_nop_pending = false;
    bool from_rollover = false;
    bool cp_rollover_pending = false;
    u32 nop_dwords = 0;
};

std::atomic<int> g_test_wanted{-1};
std::atomic<int> g_test_scan_off{-1};
std::atomic<u32> g_sharp_hooks_mask{0};
// The mode the last observed submission actually scanned in (BbGnmReadyQueue::Mode): the env's
// mode can be Async while the scan falls back to the synchronous path, and the consumer's wait
// must follow what the submission did, not what the env asked for. The queue mode and the table
// traps are latched for the process, so one value covers every submission; only the unit test's
// SetModeForTest changes the mode after a submission.
std::atomic<int> g_scan_mode{int(BbGnmReadyQueue::Mode::Off)};

std::mutex g_publish_mutex;
std::unordered_map<StageKey, std::vector<PublishedVariant>, StageKeyHash> g_published_stages;

struct HashStageKey {
    u64 pgm_hash = 0;
    u32 sw_stage = 0;
    bool operator==(const HashStageKey&) const = default;
};

struct HashStageKeyHash {
    std::size_t operator()(const HashStageKey& k) const noexcept {
        u64 h = k.pgm_hash * 0x9E3779B97F4A7C15ull;
        h ^= u64(k.sw_stage) * 0xBF58476D1CE4E5B9ull;
        return std::size_t(h ^ (h >> 30));
    }
};

std::unordered_map<HashStageKey, std::vector<PublishedVariant>, HashStageKeyHash>
    g_precompiled_stages;

/// Moves on every write to `g_published_stages` (a new variant, a replacement, a clear). A
/// published variant's fetch description is immutable for its (pgm_hash, stage_state) key, so a
/// reader that saw the same generation can take it without `g_publish_mutex`; the counter
/// over-invalidates, like the Ready index mirror's generation.
std::atomic<u64> g_publish_generation{0};

/// The record producer's fetch-spec L1: (guest program, pgm_hash, stage_state) -> the variant's
/// fetch description and flags. The producer walks a submission's draws in order, so consecutive
/// draws share programs; the lock is then taken once per program change, not once per draw.
constexpr u32 kFetchSpecL1 = 6;
struct FetchSpecL1Entry {
    u64 generation = 0;
    u64 vs_pgm = 0;
    u64 pgm_hash = 0;
    u64 stage_state = 0;
    u32 flags = 0;
    FetchSpecDesc fetch{};
};
thread_local std::array<FetchSpecL1Entry, kFetchSpecL1> tls_fetch_spec_l1{};
thread_local u32 tls_fetch_spec_clock = 0;
static_assert(sizeof(tls_fetch_spec_l1) < 2048,
              "PT_TLS: the producer's fetch-spec L1 must stay small");

// The last variant written at each (address, stage). PublishReadyStage is idempotent: the same
// StagePublishInfo writes the same words, so the selection can skip the fetch parse and the
// resource copy when this memo already names the variant the table holds. The memo is read and
// written under g_publish_mutex, the lock that orders the table itself: were it a lock of its
// own, a second publisher could replace the table between its write and the memo's, and a
// selection in that window would skip a publish the table never saw. A collision (two addresses
// to one slot) only costs a publish. The MRT mask is here because it is the one field the
// admission copies that the module key (hash, state) does not name. The fetch spec is not in the
// key: it is parsed from guest memory behind the program's user data, so two fetch shaders can
// share (hash, state). The record's `ready_fetch` is captured for a future consumer and nothing
// reads it yet; when something does, this memo must learn the fetch source first.
struct LastPublished {
    u64 pgm_addr = 0;
    u64 pgm_hash = 0;
    u64 stage_state = 0;
    u32 sw_stage = 0;
    u32 mrt_mask = 0;
    u32 valid = 0;
};

constexpr u32 kLastPublishedSlots = 512;
std::array<LastPublished, kLastPublishedSlots> g_last_published;

// The pair gate's actual choice (PublishChosenStage): one entry per (address, stage, conditions),
// with the same role as LastPublished above but a separate table and lock, because this one is
// written on the draw thread by the selection and read on the fold thread, while the admission's
// table must keep naming only Ready variants.
struct ChosenStageEntry {
    u64 pgm_hash = 0;
    u64 stage_state = 0;
    u64 stage_hash = 0;
    u32 sw_stage = 0;
    u32 flags = 0;
    u32 v2_bits = 0;
    u32 conditions = 0;
};

std::mutex g_chosen_mutex;
std::unordered_map<StageKey, std::vector<ChosenStageEntry>, StageKeyHash> g_chosen_stages;

struct ChosenMemo {
    u64 pgm_addr = 0;
    u64 pgm_hash = 0;
    u64 stage_state = 0;
    u64 stage_hash = 0;
    u32 sw_stage = 0;
    u32 flags = 0;
    u32 v2_bits = 0;
    u32 conditions = 0;
    u32 valid = 0;
};

constexpr u32 kChosenMemoSlots = 1024;
std::array<ChosenMemo, kChosenMemoSlots> g_chosen_memo;

std::size_t ChosenMemoIndex(u64 pgm_addr, u32 sw_stage, u32 conditions,
                            bool ready) noexcept {
    u64 h = (pgm_addr >> 2) * 0x9E3779B97F4A7C15ull ^ u64(sw_stage) * 0xBF58476D1CE4E5B9ull ^
            u64(conditions) * 0x94D049BB133111EBull ^ (ready ? 0xC2B2AE3D27D4EB4Full : 0ull);
    return std::size_t(h >> 40) & (kChosenMemoSlots - 1);
}

std::size_t LastPublishedIndex(u64 pgm_addr, u32 sw_stage) noexcept {
    const u64 h = (pgm_addr >> 2) * 0x9E3779B97F4A7C15ull ^
                  u64(sw_stage) * 0xBF58476D1CE4E5B9ull;
    return std::size_t(h >> 40) & (kLastPublishedSlots - 1);
}

/// g_publish_mutex is held: the memo and the table move in one critical section.
void NoteLastPublished(u64 pgm_addr, u32 sw_stage, u64 pgm_hash, u64 stage_state,
                       u32 mrt_mask) noexcept {
    LastPublished& last = g_last_published[LastPublishedIndex(pgm_addr, sw_stage)];
    last.pgm_addr = pgm_addr;
    last.pgm_hash = pgm_hash;
    last.stage_state = stage_state;
    last.sw_stage = sw_stage;
    last.mrt_mask = mrt_mask;
    last.valid = 1;
}

std::mutex g_sub_mutex;
CpMirror g_mirror;

DrawSlot g_slots[kRingSlots];
std::atomic<u32> g_next_slot{0};
std::atomic<u32> g_index[kIndexSlots]{};
std::array<DrawDecisionSlot, kRingSlots> g_decisions;
std::atomic<u32> g_decision_index[kIndexSlots]{};
std::atomic<u32> g_decision_next{0};
std::atomic<int> g_test_admit_record{-1};
LibSetBucket g_lib_regs[kLibSets]{};

std::atomic<u64> g_submissions{0};
std::atomic<u64> g_draws_seen{0};
std::atomic<u64> g_draws_admitted{0};
std::atomic<u64> g_draws_rejected_no_slot{0};
std::atomic<u64> g_draws_rejected_mismatch{0};
std::atomic<u64> g_draws_rejected_stage{0};
std::atomic<u64> g_draws_rejected_unready{0};
std::atomic<u64> g_lib_set_regs{0};
std::atomic<u64> g_rollover_set_regs{0};
std::atomic<u64> g_cp_draws_admitted{0};
std::atomic<u64> g_cp_draws_rejected_ce{0};
std::atomic<u64> g_cp_draws_rejected_hooks{0};
std::atomic<u64> g_cp_draws_rejected_prov{0};
std::atomic<u64> g_cp_draws_rejected_resolve{0};
std::atomic<u64> g_cp_draws_rejected_register{0};
std::atomic<u64> g_cp_draws_rejected_seq{0};
std::atomic<u64> g_cp_draws_rejected_untrapped{0};
std::atomic<u64> g_images_preregistered{0};
std::atomic<u64> g_samplers_preregistered{0};
std::atomic<u64> g_stages_published{0};
// BB_V2_READY_ADMIT_RECORD=1 + BB_V2_READY_SCAN_OFF_CAPTURED=1 (see RecordAdmissionWanted).
std::atomic<u64> g_scan_skipped{0};
std::atomic<u64> g_scan_fallback{0};
std::atomic<u64> g_record_draws_admitted{0};
std::atomic<u64> g_record_draws_refused{0};
std::atomic<u64> g_record_refused_hooks{0};
std::atomic<u64> g_record_refused_seq{0};
std::atomic<u64> g_record_refused_untrapped{0};
std::atomic<u64> g_record_refused_ce{0};
std::atomic<u64> g_record_refused_resolve{0};
std::atomic<u64> g_record_refused_register{0};
std::atomic<u64> g_record_refused_prov{0};
std::atomic<u64> g_record_refused_nostage{0};
std::atomic<u64> g_record_refused_nocandidate{0};
std::atomic<u64> g_record_captured_submissions{0};
std::atomic<u64> g_record_uncaptured_submissions{0};
std::atomic<u64> g_record_mirror_updates{0};
// BB_GNM_READY_CAPTURE_KEY: which stages the draw's register header and the admission cover.
std::atomic<u64> g_cp_have_vs_header{0};
std::atomic<u64> g_cp_have_ps_header{0};
std::atomic<u64> g_cp_vs_candidates{0};
std::atomic<u64> g_cp_ps_candidates{0};
std::atomic<u64> g_cp_admitted_vs{0};
std::atomic<u64> g_cp_admitted_ps{0};
std::atomic<u64> g_verify_checks{0};
std::atomic<u64> g_verify_mismatch{0};
std::atomic<u64> g_verify_state_diff{0};
std::atomic<u64> g_verify_unsafe{0};
std::atomic<u64> g_verify_conservative{0};

thread_local const DrawSlot* tls_slot = nullptr;
thread_local u64 tls_seq = 0;
thread_local u64 tls_req_seq = 0;
/// The ring index of tls_slot (test hooks hold their slots outside the ring, so the pointer
/// difference cannot name it). AdmittedSlotSeq combines it with tls_seq.
thread_local u32 tls_slot_index = 0;
/// BB_V2_READY_TRACE_UNADMITTED: why the current BeginDraw found no usable slot.
thread_local SlotRefusal tls_slot_refusal = SlotRefusal::None;

/// Read once. The diagnostic pays a cached bool on BeginDraw and one publication per folded draw.
bool TraceSlotWanted() {
    static const bool on = bb_env_on("BB_V2_READY_TRACE_UNADMITTED");
    return on;
}

template <typename F>
bool Guarded(F&& body) noexcept {
    sigjmp_buf recover;
    BinePs4::Host::ScopedFaultRecover fault_guard(&recover);
    if (sigsetjmp(recover, 0) != 0) {
        return false;
    }
    body();
    return true;
}

[[nodiscard]] u32 Mix32(u64 x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<u32>(x);
}

[[nodiscard]] u32 IndexHash(u64 addr) noexcept {
    return Mix32(addr >> 2) & (kIndexSlots - 1);
}

[[nodiscard]] u32 LibHash(u64 addr) noexcept {
    return Mix32(addr >> 2) & (kLibSets - 1);
}

constexpr u32 kLibTicketSlots = 64u;
constexpr u32 kLibTicketRingCap = 1024u;
constexpr u32 kLibTicketRingMask = kLibTicketRingCap - 1u;

struct alignas(64) LibTicketThreadSlot {
    std::atomic<bool> in_use{false};
    alignas(64) std::atomic<u64> write_seq{0};
    std::atomic<u64> producer_calls{0};
    alignas(64) std::atomic<u64> read_seq{0};
    std::mutex drain_mutex;
    std::array<std::atomic<u64>, kLibTicketRingCap> entries{};
};

std::array<std::atomic<LibTicketThreadSlot*>, kLibTicketSlots> g_lib_ticket_pool{};
std::atomic<u32> g_lib_ticket_slot_bound{0};
constinit thread_local LibTicketThreadSlot* tls_lib_ticket_slot = nullptr;
constinit thread_local bool tls_in_lib_ticket_scan = false;

[[nodiscard]] inline bool LibTicketOptEnabled() noexcept {
    static const bool enabled = !bb_env_off("BB_GNM_LIB_TICKET_OPT");
    return enabled;
}

inline void InsertLibTicketGlobal(u64 addr, bool count_stat) noexcept {
    LibSetBucket& bucket = g_lib_regs[LibHash(addr)];
    for (u32 w = 0; w < kLibWays; ++w) {
        if (bucket.addrs[w].load(std::memory_order_relaxed) == addr) {
            if (count_stat) {
                g_lib_set_regs.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
    }
    const u32 way = bucket.next_way.fetch_add(1, std::memory_order_relaxed) % kLibWays;
    bucket.addrs[way].store(addr, std::memory_order_release);
    if (count_stat) {
        g_lib_set_regs.fetch_add(1, std::memory_order_relaxed);
    }
}

void DrainLibTicketSlot(LibTicketThreadSlot& slot) noexcept {
    if (slot.read_seq.load(std::memory_order_acquire) ==
        slot.write_seq.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lock{slot.drain_mutex};
    u64 r = slot.read_seq.load(std::memory_order_relaxed);
    const u64 w = slot.write_seq.load(std::memory_order_acquire);
    while (r < w) {
        const u64 addr = slot.entries[r & kLibTicketRingMask].load(std::memory_order_relaxed);
        InsertLibTicketGlobal(addr, false);
        ++r;
    }
    slot.read_seq.store(w, std::memory_order_release);
}

void FlushAllLibTicketSlots() noexcept {
    const u32 bound = g_lib_ticket_slot_bound.load(std::memory_order_acquire);
    for (u32 i = 0; i < bound; ++i) {
        if (LibTicketThreadSlot* slot = g_lib_ticket_pool[i].load(std::memory_order_acquire)) {
            DrainLibTicketSlot(*slot);
        }
    }
}

constinit thread_local bool tls_lib_ticket_slot_destroyed = false;

[[gnu::noinline]] LibTicketThreadSlot* AcquireLibTicketSlotSlow() noexcept {
    if (tls_lib_ticket_slot_destroyed) [[unlikely]] {
        return nullptr;
    }
    struct SlotExitGuard {
        LibTicketThreadSlot* slot = nullptr;
        ~SlotExitGuard() {
            tls_lib_ticket_slot_destroyed = true;
            if (slot != nullptr) {
                DrainLibTicketSlot(*slot);
                const u64 calls = slot->producer_calls.load(std::memory_order_relaxed);
                if (calls != 0) {
                    g_lib_set_regs.fetch_add(calls, std::memory_order_relaxed);
                    slot->producer_calls.store(0, std::memory_order_relaxed);
                }
                tls_lib_ticket_slot = nullptr;
                slot->in_use.store(false, std::memory_order_release);
                slot = nullptr;
            }
        }
    };
    thread_local SlotExitGuard guard;
    for (u32 i = 0; i < kLibTicketSlots; ++i) {
        LibTicketThreadSlot* slot = g_lib_ticket_pool[i].load(std::memory_order_acquire);
        if (slot == nullptr) {
            auto* fresh = new LibTicketThreadSlot{};
            fresh->in_use.store(true, std::memory_order_relaxed);
            LibTicketThreadSlot* expected = nullptr;
            if (g_lib_ticket_pool[i].compare_exchange_strong(
                    expected, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
                u32 prev = g_lib_ticket_slot_bound.load(std::memory_order_relaxed);
                while (prev < i + 1u &&
                       !g_lib_ticket_slot_bound.compare_exchange_weak(
                           prev, i + 1u, std::memory_order_release, std::memory_order_relaxed)) {
                }
                tls_lib_ticket_slot = fresh;
                guard.slot = fresh;
                return fresh;
            }
            delete fresh;
            slot = expected;
        }
        if (!slot->in_use.exchange(true, std::memory_order_acq_rel)) {
            tls_lib_ticket_slot = slot;
            guard.slot = slot;
            return slot;
        }
    }
    return nullptr;
}

struct ScopedLibTicketScan {
    bool prev = false;
    explicit ScopedLibTicketScan(bool active) noexcept : prev{tls_in_lib_ticket_scan} {
        if (active) {
            if (LibTicketOptEnabled()) {
                FlushAllLibTicketSlots();
            }
            tls_in_lib_ticket_scan = true;
        }
    }
    ~ScopedLibTicketScan() {
        tls_in_lib_ticket_scan = prev;
    }
};

struct ChunkList {
    std::array<u32, kMaxReadyChunks> chunks{};
    u32 count = 0;

    bool Add(u64 address, u64 size) noexcept {
        if (size == 0) {
            return true;
        }
        if (BinePs4::ChunkEpoch::Table() == nullptr) {
            return false;
        }
        address &= kAddressMask;
        if (address >= BinePs4::ChunkEpoch::Limit) {
            return false;
        }
        if (size > BinePs4::ChunkEpoch::Limit - address) {
            size = BinePs4::ChunkEpoch::Limit - address;
        }
        const u32 first = static_cast<u32>(address >> BinePs4::ChunkEpoch::Shift);
        const u32 last = static_cast<u32>((address + size - 1) >> BinePs4::ChunkEpoch::Shift);
        for (u32 c = first; c <= last; ++c) {
            bool exists = false;
            for (u32 i = 0; i < count; ++i) {
                if (chunks[i] == c) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                if (count >= kMaxReadyChunks) {
                    return false;
                }
                chunks[count++] = c;
            }
        }
        return true;
    }
};

[[nodiscard]] u64 SumChunks(const u32* chunks, u32 count) noexcept {
    const auto* table = BinePs4::ChunkEpoch::Table();
    if (table == nullptr || count == 0) {
        return 0;
    }
    u64 sum = 0;
    for (u32 i = 0; i < count; ++i) {
        sum += __atomic_load_n(&table[chunks[i]], __ATOMIC_ACQUIRE);
    }
    return sum;
}

[[nodiscard]] bool ChunksAllTrapped(const u32* chunks, u32 count) noexcept {
    if (count == 0) {
        return true;
    }
    if (BinePs4::ChunkEpoch::Table() == nullptr) {
        return false;
    }
    for (u32 i = 0; i < count; ++i) {
        if (!BinePs4::ChunkEpoch::Trapped(u64(chunks[i]) << BinePs4::ChunkEpoch::Shift,
                                        u64(1) << BinePs4::ChunkEpoch::Shift)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool ChunksTrappedAndHold(const u32* chunks, u32 count,
                                        u64 expected_sum) noexcept {
    if (!ChunksAllTrapped(chunks, count)) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    return SumChunks(chunks, count) == expected_sum;
}

void ClearMirror(CpMirror& m) noexcept {
    m.sh.fill(0);
    m.valid.fill(0);
    m.ps_ud_lib_mask = 0;
    m.vs_ud_lib_mask = 0;
    m.gs_ud_lib_mask = 0;
    m.es_ud_lib_mask = 0;
    m.hs_ud_lib_mask = 0;
    m.ls_ud_lib_mask = 0;
    m.stage_enable = 0;
    m.stage_enable_known = false;
    m.lib_nop_pending = false;
    m.from_rollover = false;
    m.cp_rollover_pending = false;
    m.nop_dwords = 0;
}

void ApplyClearState(CpMirror& m) noexcept {
    m.sh.fill(0);
    m.valid.fill(~u64{0});
    m.ps_ud_lib_mask = 0xFFFFu;
    m.vs_ud_lib_mask = 0xFFFFu;
    m.gs_ud_lib_mask = 0xFFFFu;
    m.es_ud_lib_mask = 0xFFFFu;
    m.hs_ud_lib_mask = 0xFFFFu;
    m.ls_ud_lib_mask = 0xFFFFu;
    m.stage_enable = 0;
    m.stage_enable_known = true;
    m.lib_nop_pending = false;
    m.from_rollover = false;
    m.cp_rollover_pending = false;
    m.nop_dwords = 0;
}

const bool g_mirror_initialized = [] {
    ApplyClearState(g_mirror);
    return true;
}();

void InvalidateSh(CpMirror& m) noexcept {
    m.valid.fill(0);
    m.ps_ud_lib_mask = 0;
    m.vs_ud_lib_mask = 0;
    m.gs_ud_lib_mask = 0;
    m.es_ud_lib_mask = 0;
    m.hs_ud_lib_mask = 0;
    m.ls_ud_lib_mask = 0;
}

void SetValid(CpMirror& m, u32 index) noexcept {
    if (index < kShWords) {
        m.valid[index >> 6] |= (u64{1} << (index & 63u));
    }
}

[[nodiscard]] bool IsValid(const CpMirror& m, u32 index) noexcept {
    return index < kShWords && (m.valid[index >> 6] & (u64{1} << (index & 63u))) != 0;
}

[[nodiscard]] bool RangeValid(const CpMirror& m, u32 first, u32 count) noexcept {
    if (first + count > kShWords) {
        return false;
    }
    for (u32 i = 0; i < count; ++i) {
        if (!IsValid(m, first + i)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] u16 ValidUdMask(const CpMirror& m, u32 ud_base) noexcept {
    u16 mask = 0;
    for (u32 i = 0; i < kUserDataDwords; ++i) {
        if (IsValid(m, ud_base + i)) {
            mask |= static_cast<u16>(1u << i);
        }
    }
    return mask;
}

[[nodiscard]] u16 ExpandPairMask(u16 root_ptr_mask) noexcept {
    u16 out = 0;
    for (u32 i = 0; i < 15; ++i) {
        if ((root_ptr_mask & (1u << i)) != 0) {
            out |= static_cast<u16>(3u << i);
        }
    }
    return out;
}

[[nodiscard]] bool ReadStageHeader(const CpMirror& m, u32 block, u64& out_pgm_addr,
                                   std::array<u32, kUserDataDwords>& out_ud) noexcept {
    out_pgm_addr = 0;
    if (!RangeValid(m, block, 2)) {
        return false;
    }
    Gcn::ShaderProgram program{};
    std::memcpy(&program, &m.sh[block], 2 * sizeof(u32));
    out_pgm_addr = reinterpret_cast<u64>(program.Address<const u32*>()) & kAddressMask;
    if (out_pgm_addr == 0 || (out_pgm_addr & 3u) != 0) {
        return false;
    }
    std::memcpy(out_ud.data(), &m.sh[block + kStageHeaderWords],
                kUserDataDwords * sizeof(u32));
    return true;
}

/// Forget the slot an earlier submission published for this packet address, so a refused draw
/// leaves no stale admission behind. With BB_V2_READY_ADMIT_WORKERS the verdicts of two
/// submissions run concurrently: a slot that names a *newer* submission than the one forgetting
/// is that submission's answer and must survive (otherwise the newer draw loses its admission to
/// an older, refused one).
void ForgetSlot(u64 cmdptr, u64 stamp) noexcept {
    std::atomic<u32>& bucket = g_index[IndexHash(cmdptr)];
    const u32 packed = bucket.load(std::memory_order_acquire);
    if (packed == 0) {
        return;
    }
    const DrawSlot& slot = g_slots[packed - 1];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1u) == 0 && slot.cmdptr == cmdptr && slot.stamp <= stamp) {
        bucket.store(0, std::memory_order_release);
    }
}

void PublishDrawSlot(u64 cmdptr, u64 stamp, u64 invalidation_epoch, u64 gpu_write_seq,
                     u64 required_seq, const ChunkList& chunks, u64 chunk_epoch,
                     std::span<const AdmittedStage> admitted,
                     const BineReadyIndexBlock* index = nullptr,
                     const BbGnmAdmitContracts::OneShotRanges* oneshot = nullptr,
                     BbResources::VsMotionBuf vs_motion_buf =
                         BbResources::VsMotionBuf::Unknown) noexcept {
    const u32 id = g_next_slot.fetch_add(1, std::memory_order_relaxed) & (kRingSlots - 1);
    DrawSlot& slot = g_slots[id];
    const u64 seq = slot.seq.load(std::memory_order_relaxed);
    const u64 odd_seq = (seq + 1u) | 1u;
    slot.seq.store(odd_seq, std::memory_order_release);

    slot.cmdptr = cmdptr;
    slot.stamp = stamp;
    slot.invalidation_epoch = invalidation_epoch;
    slot.gpu_write_seq = gpu_write_seq;
    slot.required_seq = required_seq;
    slot.chunk_epoch = chunk_epoch;
    slot.chunk_count = chunks.count;
    for (u32 i = 0; i < chunks.count; ++i) {
        slot.chunks[i] = chunks.chunks[i];
    }
    slot.oneshot = oneshot != nullptr ? *oneshot : BbGnmAdmitContracts::OneShotRanges{};
    const u32 count = static_cast<u32>(std::min<std::size_t>(admitted.size(), kMaxAdmittedPerDraw));
    slot.admitted_count = count;
    for (u32 i = 0; i < count; ++i) {
        slot.admitted[i] = admitted[i];
    }
    slot.index = index != nullptr ? *index : BineReadyIndexBlock{};
    slot.pair_ready.store(0, std::memory_order_relaxed);
    slot.vs_motion_buf = vs_motion_buf;

    slot.seq.store(odd_seq + 1u, std::memory_order_release);
    std::atomic<u32>& bucket = g_index[IndexHash(cmdptr)];
    // BB_V2_READY_ADMIT_WORKERS: verdicts of two submissions may publish this address
    // concurrently. An older submission finishing last must not take the index from the newer
    // slot (its BeginDraw would read a stamp mismatch and fall back to plain): keep the newer.
    // The check-then-store is best effort (two racing publishers can still lose one): the cost
    // of a lost race is that draw's admission, never a wrong admission.
    const u32 existing = bucket.load(std::memory_order_acquire);
    if (existing != 0) {
        const DrawSlot& prev = g_slots[existing - 1];
        const u64 prev_seq = prev.seq.load(std::memory_order_acquire);
        if ((prev_seq & 1u) == 0 && prev.cmdptr == cmdptr && prev.stamp > stamp) {
            return;
        }
    }
    bucket.store(id + 1u, std::memory_order_release);
}

/// BB_V2_READY_ADMIT_RECORD=shadow. The unit test forces it through g_test_admit_record; the
/// process reads the env once.
[[nodiscard]] bool AdmitRecordWanted() noexcept {
    const int forced = g_test_admit_record.load(std::memory_order_acquire);
    if (forced >= 0) {
        return forced != 0;
    }
    static const bool wanted = [] {
        const char* value = bb_env("BB_V2_READY_ADMIT_RECORD");
        return value != nullptr && std::strcmp(value, "shadow") == 0;
    }();
    return wanted;
}

enum class RejectReason : u8 {
    None = 0,
    Ce,
    Resolve,
    Register,
    Prov,
};

struct DrawCandidates {
    std::array<PublishedVariant, kMaxPublishedVariants> vs_variants;
    std::array<PublishedVariant, kMaxPublishedVariants> ps_variants;
    u32 vs_count = 0;
    u32 ps_count = 0;
};

[[nodiscard]] u64 TryReadProgramHashAt(u64 pgm_addr) noexcept {
    if (pgm_addr == 0 || (pgm_addr & 3u) != 0) {
        return 0;
    }
    static const bool host_header = !bb_env_off("BB_GPL_READY_HOST_HEADER");
    if (host_header) {
        // This is a CPU read of the executable. It need not be resident in the shader BDA window.
        u64 hash = 0;
        if (BinePs4::Host::IsMapped(pgm_addr, 8)) {
            Guarded([&] {
                const auto* code = reinterpret_cast<const u32*>(pgm_addr);
                const u64 offset = (u64(code[1]) + 1u) * 8u;
                if (code[0] != 0xBEEB03FFu || offset > 0x400000u ||
                    !BinePs4::Host::IsMapped(pgm_addr + offset, sizeof(Gcn::BinaryInfo))) {
                    return;
                }
                const auto* header = reinterpret_cast<const Gcn::BinaryInfo*>(pgm_addr + offset);
                if (header->Valid()) hash = header->shader_hash;
            });
        }
        if (hash != 0) return hash;
    }
    const auto* ops = BinePs4::Ready();
    if (ops == nullptr || ops->stage_roots_backed == nullptr) {
        return 0;
    }
    std::array<u32, 16> ud{};
    ud[0] = static_cast<u32>(pgm_addr & 0xFFFFFFFFull);
    ud[1] = static_cast<u32>(pgm_addr >> 32);
    std::array<u32, 16> bytes{};
    bytes[0] = 8u;
    if (ops->stage_roots_backed(1u, ud.data(), u32(ud.size()), bytes.data(), u32(bytes.size())) ==
        0) {
        return 0;
    }
    const auto* code = reinterpret_cast<const u32*>(pgm_addr);
    constexpr u32 kMovVccHi = 0xBEEB03FFu;
    if (code[0] != kMovVccHi) {
        return 0;
    }
    const u32 at_dword = (code[1] + 1u) * 2u;
    if (at_dword > 0x100000u) {
        return 0;
    }
    bytes[0] = at_dword * 4u + static_cast<u32>(sizeof(Gcn::BinaryInfo));
    if (ops->stage_roots_backed(1u, ud.data(), u32(ud.size()), bytes.data(), u32(bytes.size())) ==
        0) {
        return 0;
    }
    const Gcn::BinaryInfo* info = Gcn::DirectBinaryInfo(code);
    return info != nullptr ? info->shader_hash : 0ull;
}

auto MaterializePrecompiledLocked(u64 pgm_addr, u32 sw_stage) noexcept {
    if (g_precompiled_stages.empty() || bb_env_off("BB_GPL_PREPUBLISH_READY") != 0) {
        return g_published_stages.end();
    }
    const u64 pgm_hash = TryReadProgramHashAt(pgm_addr);
    if (pgm_hash == 0) {
        return g_published_stages.end();
    }
    const auto pre_it = g_precompiled_stages.find(HashStageKey{pgm_hash, sw_stage});
    if (pre_it == g_precompiled_stages.end() || pre_it->second.empty()) {
        return g_published_stages.end();
    }
    g_publish_generation.fetch_add(1, std::memory_order_release);
    auto& dst = g_published_stages[StageKey{pgm_addr, sw_stage}];
    dst.reserve(pre_it->second.size());
    for (const auto& src : pre_it->second) {
        if (dst.size() >= kMaxPublishedVariants) {
            break;
        }
        PublishedVariant v = src;
        v.pgm_addr = pgm_addr;
        dst.push_back(std::move(v));
    }
    g_stages_published.fetch_add(dst.size(), std::memory_order_relaxed);
    return g_published_stages.find(StageKey{pgm_addr, sw_stage});
}

void LookupPublishedCandidates(u64 pgm_addr, u32 sw_stage, bool include_imageless,
                               std::array<PublishedVariant, kMaxPublishedVariants>& out,
                               u32& out_count) noexcept {
    out_count = 0;
    if (pgm_addr == 0) {
        return;
    }
    std::scoped_lock lock{g_publish_mutex};
    auto it = g_published_stages.find(StageKey{pgm_addr, sw_stage});
    if (it == g_published_stages.end()) {
        it = MaterializePrecompiledLocked(pgm_addr, sw_stage);
        if (it == g_published_stages.end()) {
            return;
        }
    }
    std::array<PublishedVariant, kMaxPublishedVariants> imageless{};
    u32 imageless_count = 0;
    for (const auto& v : it->second) {
        if (v.has_images) {
            if (out_count < out.size()) {
                out[out_count++] = v;
            }
            continue;
        }
        // BB_V2_READY_IMAGELESS_CP: kept apart and used only when the stage published no image
        // variant for this lookup: mixing both would put an image-less variant's SRT roots into
        // the chunk set of a draw that already has an admitted image candidate.
        if (include_imageless && imageless_count < imageless.size()) {
            imageless[imageless_count++] = v;
        }
    }
    if (out_count == 0 && include_imageless) {
        for (u32 i = 0; i < imageless_count && out_count < out.size(); ++i) {
            out[out_count++] = imageless[i];
        }
    }
}

/// BB_GNM_READY_CAPTURE_KEY=shadow (read once): the admission resolves the vertex fetch V#s into
/// the hash the pipeline selection compares, so a consumer can name the fetch variant of a draw.
bool CaptureKeyOnce() noexcept {
    static const bool wanted = [] {
        const char* value = bb_env("BB_GNM_READY_CAPTURE_KEY");
        if (value != nullptr && std::strcmp(value, "shadow") == 0) {
            return true;
        }
        // BB_V2_READY_DRAW_POOL=shadow and the pass record (BB_PASS_RECORD_DECIDE / SKIP) read the
        // same admission slot (the key and the exact admitted variant): the record needs the
        // vertex stage's image-less variants and the fetch spec exactly as the key capture does.
        const char* pool = bb_env("BB_V2_READY_DRAW_POOL");
        if (pool != nullptr && std::strcmp(pool, "shadow") == 0) {
            return true;
        }
        if (bb_env_on("BB_PASS_RECORD_SKIP") != 0) {
            return true;
        }
        const char* record = bb_env("BB_PASS_RECORD_DECIDE");
        return record != nullptr && (std::strcmp(record, "shadow") == 0 || record[0] == '1');
    }();
    return wanted;
}

/// PipelineCache::ReadyFetchSpec's hash from the published attribute list and the draw's user
/// data: FetchDrawSpec's mix of the parsed attributes, then each attribute's V# word3
/// (num_records and type) and number format/conversion. Must stay equal to the selection's
/// formula (pipeline_select_ready.cpp); reimplemented here because the admission has the user
/// data, not the shared Shader::Info. The V# half also names a snapshot the pass record read
/// later: the admission's `ready_fetch` and the snapshot's hash must agree.
u64 ReadyFetchSpecSharpHash(const FetchSpecDesc& f,
                            std::span<const Gcn::Buffer> sharps) noexcept {
    u64 hash = 0x4645544348444154ull; // "FETCHDAT"
    if (!f.has_fetch) {
        return BinePs4::HashCombine(hash, 0x4E4F4E45ull); // "NONE"
    }
    hash = BinePs4::HashCombine(hash, u64(f.size));
    hash = BinePs4::HashCombine(
        hash, u64(u8(f.vertex_offset_sgpr)) | (u64(u8(f.instance_offset_sgpr)) << 8));
    const u32 count = std::min<u32>(f.count, u32(f.attributes.size()));
    for (u32 i = 0; i < count; ++i) {
        const auto& a = f.attributes[i];
        hash = BinePs4::HashCombine(hash, u64(a.semantic) | (u64(a.dest_vgpr) << 8) |
                                              (u64(a.num_elements) << 16) | (u64(a.sgpr_base) << 24) |
                                              (u64(a.dword_offset) << 32) |
                                              (u64(a.instance_data) << 40) |
                                              (u64(a.inst_offset) << 48) |
                                              (u64(a.data_format) << 56));
        hash = BinePs4::HashCombine(hash, u64(a.num_format));
    }
    for (u32 i = 0; i < count; ++i) {
        Gcn::Buffer sharp{};
        if (i < sharps.size()) {
            sharp = sharps[i];
        }
        u32 word3 = 0;
        std::memcpy(&word3, reinterpret_cast<const u8*>(&sharp) + 12, 4);
        hash = BinePs4::HashCombine(hash, u64(word3));
        hash = BinePs4::HashCombine(
            hash, u64(sharp.GetNumberFmt()) | (u64(sharp.GetNumberConversion()) << 32));
    }
    return hash;
}

u64 ReadyFetchSpecHash(const FetchSpecDesc& f, const std::array<u32, kUserDataDwords>& ud) noexcept {
    if (!f.has_fetch) {
        return ReadyFetchSpecSharpHash(f, {});
    }
    const u32 count = std::min<u32>(f.count, u32(f.attributes.size()));
    std::array<Gcn::Buffer, 16> sharps{};
    for (u32 i = 0; i < count; ++i) {
        const auto& a = f.attributes[i];
        Gcn::Buffer sharp{};
        (void)Guarded([&] {
            const u32* table = ud.data();
            if (!a.inline_ud) {
                if (u64(a.sgpr_base) + 1 >= kUserDataDwords) {
                    return;
                }
                const u64 ptr =
                    (u64(ud[a.sgpr_base]) | (u64(ud[a.sgpr_base + 1]) << 32)) & kAddressMask;
                if (ptr == 0) {
                    return;
                }
                table = reinterpret_cast<const u32*>(ptr);
            } else if (u64(a.dword_offset) + sizeof(sharp) / sizeof(u32) > kUserDataDwords) {
                return;
            }
            std::memcpy(&sharp, table + a.dword_offset, sizeof(sharp));
        });
        sharp.base_address += a.inst_offset;
        if (a.data_format != 0) {
            sharp.data_format = a.data_format;
            sharp.num_format = a.num_format;
        }
        sharps[i] = sharp;
    }
    return ReadyFetchSpecSharpHash(f, sharps);
}

/// The scan's classes live in the header (DrawDecisionReason): the record's shadow joins them
/// with its own verdict and the unit test names them, so the order is a published fact.
using Decision = DrawDecisionReason;

struct DrawDecision {
    u64 cmdptr = 0;
    // The state the synchronous run saw at this draw; the record-only run uses it for the same
    // draw so the comparison measures the scan's decisions, not how much later it ran.
    u64 gpu_seq0 = 0;
    u64 inv_epoch0 = 0;
    bool context0 = false;
    u8 reason = u8(Decision::Early);
    u8 admitted_count = 0;
    bool seq_rejected = false;
    // Moment checks of the authoritative run (traps and the GPU write sequence are shared state
    // that changes between the two runs); the copy replays them instead of re-reading.
    bool chunks_trapped0 = false;
    bool chunks_held0 = false;
    AdmittedStage admitted[kMaxAdmittedPerDraw]{};
};

struct LibCall {
    u64 addr = 0;
    bool taken = false;
};

/// One scan's per-draw decisions, used only in the verify mode of BB_V2_READY_SCAN_ASYNC: the
/// synchronous run's record is compared with a second, record-only run on the worker.
struct ScanRecord {
    std::vector<DrawDecision> draws;
    std::vector<LibCall> lib_calls; ///< every ConsumeLibSetReg call with its result, in call order
};

struct ScanExecution {
    ScanRecord* record = nullptr;    ///< where this run writes its decisions (nullptr: no record)
    ScanRecord* snapshot = nullptr;  ///< the synchronous run's record the copy replays from
    std::size_t draw_index = 0;
    std::size_t lib_index = 0;
    bool replay = false;
    bool publish = true;
};

/// The record admission shadow's oracle, written for every draw the scan looks at (admitted or
/// not) while the flag is on. A second seqlock ring, so the draw path's slot lookups cannot see a
/// refusal as an admission.
void PublishDrawDecision(const DrawDecision& decision, u64 submit_stamp) noexcept {
    if (!AdmitRecordWanted()) {
        return;
    }
    u64 digest = 0;
    if (decision.reason == u8(Decision::Admitted)) {
        for (u32 i = 0; i < decision.admitted_count && i < kMaxAdmittedPerDraw; ++i) {
            const AdmittedStage& stage = decision.admitted[i];
            digest ^= BinePs4::HashCombine(
                BinePs4::HashCombine(stage.pgm_hash, stage.stage_state), u64(stage.sw_stage));
        }
    }
    const u32 id = g_decision_next.fetch_add(1, std::memory_order_relaxed) & (kRingSlots - 1);
    DrawDecisionSlot& slot = g_decisions[id];
    const u64 seq = slot.seq.load(std::memory_order_relaxed);
    const u64 odd_seq = (seq + 1u) | 1u;
    slot.seq.store(odd_seq, std::memory_order_release);
    slot.cmdptr = decision.cmdptr;
    slot.stamp = submit_stamp;
    slot.stage_digest = digest;
    slot.reason = decision.reason;
    slot.admitted_count = decision.admitted_count;
    slot.seq_rejected = decision.seq_rejected;
    slot.tsc = ReadTsc();
    slot.seq.store(odd_seq + 1u, std::memory_order_release);
    g_decision_index[IndexHash(decision.cmdptr)].store(id + 1u, std::memory_order_release);
}

thread_local ScanRecord* tls_consume_log = nullptr;
thread_local ScanExecution* tls_consume_replay = nullptr;

/// BB_V2_READY_TRACE_UNADMITTED: the fold's verdict for one draw, for BeginDraw to name why the
/// draw it is recording has no slot. Same ring as the shadow above (the two modes are mutually
/// exclusive: RecordAdmissionActive excludes =shadow), written for every outcome.
void PublishRecordVerdictDiag(u64 cmdptr, u64 stamp, SlotRefusal verdict) noexcept {
    if (!TraceSlotWanted() || cmdptr == 0) {
        return;
    }
    const u32 id = g_decision_next.fetch_add(1, std::memory_order_relaxed) & (kRingSlots - 1);
    DrawDecisionSlot& slot = g_decisions[id];
    const u64 seq = slot.seq.load(std::memory_order_relaxed);
    const u64 odd_seq = (seq + 1u) | 1u;
    slot.seq.store(odd_seq, std::memory_order_release);
    slot.cmdptr = cmdptr;
    slot.stamp = stamp;
    slot.stage_digest = 0;
    slot.reason = u8(verdict);
    slot.admitted_count = 0;
    slot.seq_rejected = false;
    slot.tsc = 0;
    slot.seq.store(odd_seq + 1u, std::memory_order_release);
    g_decision_index[IndexHash(cmdptr)].store(id + 1u, std::memory_order_release);
}

SlotRefusal PublishedRecordVerdictDiag(u64 cmdptr, u64 stamp) noexcept {
    if (!TraceSlotWanted() || cmdptr == 0) {
        return SlotRefusal::RecordNoVerdict;
    }
    const u32 packed = g_decision_index[IndexHash(cmdptr)].load(std::memory_order_acquire);
    if (packed == 0) {
        return SlotRefusal::RecordNoVerdict;
    }
    const DrawDecisionSlot& slot = g_decisions[packed - 1];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1u) != 0) {
        return SlotRefusal::RecordNoVerdict;
    }
    const u64 seen_cmdptr = slot.cmdptr;
    const u64 seen_stamp = slot.stamp;
    const u8 reason = slot.reason;
    if (slot.seq.load(std::memory_order_acquire) != seq || seen_cmdptr != cmdptr ||
        seen_stamp != stamp) {
        return SlotRefusal::RecordNoVerdict;
    }
    const auto reason_class = SlotRefusal(reason);
    if (reason_class < SlotRefusal::RecordHooks || reason_class > SlotRefusal::RecordAdmitted) {
        return SlotRefusal::RecordNoVerdict;
    }
    return reason_class;
}

void HandleDrawPacket(const CpMirror& m, u64 guest_draw_addr, u64 submit_stamp, u64 buf_start,
                      u64 buf_end, u64 dcb_lo, u64 dcb_hi, ScanExecution* exec) noexcept {
    guest_draw_addr &= kAddressMask;
    if (guest_draw_addr == 0) {
        return;
    }
    ScanRecord* const record = exec != nullptr ? exec->record : nullptr;
    const DrawDecision* snap = nullptr;
    if (exec != nullptr) {
        if (exec->replay && exec->snapshot != nullptr &&
            exec->draw_index < exec->snapshot->draws.size() &&
            exec->snapshot->draws[exec->draw_index].cmdptr == guest_draw_addr) {
            snap = &exec->snapshot->draws[exec->draw_index];
        }
        ++exec->draw_index;
    }
    DrawDecision decision;
    decision.cmdptr = guest_draw_addr;
    if (snap != nullptr) {
        decision.gpu_seq0 = snap->gpu_seq0;
        decision.inv_epoch0 = snap->inv_epoch0;
        decision.context0 = snap->context0;
    }
    struct Recorder {
        ScanRecord* record;
        DrawDecision& decision;
        ScanExecution* exec;
        u64 stamp;
        ~Recorder() {
            if (record != nullptr) {
                record->draws.push_back(decision);
            }
            // BB_V2_READY_ADMIT_RECORD: the decision is final here, on every path (an early
            // refusal used to leave nothing behind for the verdict's comparison). Only the
            // authoritative run publishes: the verify mode's record-only copy would write the
            // same stamp twice and double the ring's turnover.
            if (exec == nullptr || exec->publish) {
                PublishDrawDecision(decision, stamp);
            }
        }
    } recorder{record, decision, exec, submit_stamp};
    const bool count = exec == nullptr || exec->publish;
    if (count) {
        ForgetSlot(guest_draw_addr, submit_stamp);
    }

    const bool geom_tess = BinePs4::Ready()->ready_geom_tess_wanted() != 0;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    if (geom_tess && !m.stage_enable_known) {
        decision.reason = u8(Decision::NoStageHeader);
        return;
    }
    const auto mode = static_cast<Vgt>(geom_tess ? m.stage_enable : 0u);
    if (geom_tess && mode != Vgt::Vs && mode != Vgt::LsHs && mode != Vgt::EsGs) {
        decision.reason = u8(Decision::NoStageHeader);
        return;
    }

    struct ActiveStage {
        u32 sw_stage = 0;
        u32 block = 0;
        u16 ud_lib_mask = 0;
        bool required_header = false;
        u64 pgm = 0;
        std::array<u32, kUserDataDwords> ud{};
        u16 valid_ud = 0;
        bool have_header = false;
        std::array<PublishedVariant, kMaxPublishedVariants> variants{};
        u32 variant_count = 0;
    };
    std::array<ActiveStage, 4> active{};
    u32 active_count = 0;
    if (mode == Vgt::LsHs) {
        active[active_count++] = {u32(Shader::SwStage::Vertex), kLsBlock, m.ls_ud_lib_mask, true};
        active[active_count++] = {u32(Shader::SwStage::TessellationControl), kHsBlock,
                                  m.hs_ud_lib_mask, true};
        active[active_count++] = {u32(Shader::SwStage::TessellationEval), kVsBlock,
                                  m.vs_ud_lib_mask, true};
        active[active_count++] = {u32(Shader::SwStage::Fragment), kPsBlock, m.ps_ud_lib_mask,
                                  false};
    } else if (mode == Vgt::EsGs) {
        active[active_count++] = {u32(Shader::SwStage::Vertex), kEsBlock, m.es_ud_lib_mask, true};
        active[active_count++] = {u32(Shader::SwStage::Geometry), kGsBlock, m.gs_ud_lib_mask,
                                  true};
        active[active_count++] = {u32(Shader::SwStage::Fragment), kPsBlock, m.ps_ud_lib_mask,
                                  false};
    } else {
        active[active_count++] = {u32(Shader::SwStage::Vertex), kVsBlock, m.vs_ud_lib_mask, false};
        active[active_count++] = {u32(Shader::SwStage::Fragment), kPsBlock, m.ps_ud_lib_mask,
                                  false};
    }

    bool any_header = false;
    bool missing_required_header = false;
    for (u32 i = 0; i < active_count; ++i) {
        ActiveStage& st = active[i];
        st.have_header = ReadStageHeader(m, st.block, st.pgm, st.ud);
        st.valid_ud = st.have_header ? ValidUdMask(m, st.block + kStageHeaderWords) : 0;
        any_header = any_header || st.have_header;
        if (st.required_header && !st.have_header) {
            missing_required_header = true;
        }
    }
    const u64 vs_pgm = active[0].pgm;
    const u64 ps_pgm = active[active_count - 1].pgm;
    const auto& vs_ud = active[0].ud;
    const bool have_vs = active[0].have_header;
    const bool have_ps = active[active_count - 1].have_header;
    const bool capture_key = count && CaptureKeyOnce();
    if (capture_key) {
        if (have_vs) g_cp_have_vs_header.fetch_add(1, std::memory_order_relaxed);
        if (have_ps) g_cp_have_ps_header.fetch_add(1, std::memory_order_relaxed);
    }
    if (!any_header || missing_required_header) {
        if (count) {
            BinePs4::Ready()->census_note_no_stage_header(vs_pgm, ps_pgm);
        }
        decision.reason = u8(Decision::NoStageHeader);
        return;
    }

    // BB_V2_READY_IMAGELESS_CP (default 0): image-less Ready variants are candidates too. The
    // CP then publishes a slot for a draw the Ready selection can already take on its own, so
    // the draw-time retry heuristics and the admission record agree instead of missing it.
    static const bool imageless_cp = bb_env_on("BB_V2_READY_IMAGELESS_CP");
    // BB_GNM_READY_CAPTURE_KEY: the key names both stages. A vertex stage has no sampled images,
    // so its published variants are all image-less and the default candidate lookup would drop
    // them; the record would name only the fragment stage. The capture mode asks for them the
    // same way BB_V2_READY_IMAGELESS_CP does (the modules stay image-less: no image slot is
    // registered for them).
    const bool want_imageless = imageless_cp || capture_key;
    u32 total_candidates = 0;
    for (u32 i = 0; i < active_count; ++i) {
        ActiveStage& st = active[i];
        if (st.have_header) {
            LookupPublishedCandidates(st.pgm, st.sw_stage, want_imageless, st.variants,
                                      st.variant_count);
            total_candidates += st.variant_count;
        }
    }
    if (capture_key) {
        if (active[0].variant_count != 0) {
            g_cp_vs_candidates.fetch_add(1, std::memory_order_relaxed);
        }
        if (active[active_count - 1].variant_count != 0) {
            g_cp_ps_candidates.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (total_candidates == 0) {
        if (count && BinePs4::Ready()->census_enabled() != 0) {
            BinePs4::Ready()->census_note_no_candidate(vs_pgm, 0u, ps_pgm);
        }
        decision.reason = u8(Decision::NoCandidate);
        return;
    }

    if ((SharpHooksInstalled() & kHookAllCovered) == 0) {
        if (count) {
            g_cp_draws_rejected_hooks.fetch_add(1, std::memory_order_relaxed);
        }
        decision.reason = u8(Decision::Hooks);
        return;
    }

    const u64 inv_epoch0 =
        snap != nullptr ? snap->inv_epoch0 : BinePs4::Ready()->invalidation_epoch();
    const u64 gpu_seq0 = snap != nullptr ? snap->gpu_seq0 : BbGameAsync::GpuWriteSeq();
    const bool context0 =
        snap != nullptr ? snap->context0 : (BinePs4::Ready()->context_unavailable() != 0);
    decision.inv_epoch0 = inv_epoch0;
    decision.gpu_seq0 = gpu_seq0;
    decision.context0 = context0;
    // BB_GNM_LIB_ADMIT_CONTRACTS: the global GPU-write counter only matters to a draw that names
    // chunks; that is known once its tables are collected (below).
    const bool admit_contracts = BbGnmAdmitContracts::Enabled();
    if ((!admit_contracts && (gpu_seq0 & 0xFFFFull) != 0) || context0) {
        if (count) {
            g_cp_draws_rejected_seq.fetch_add(1, std::memory_order_relaxed);
        }
        decision.reason = u8(Decision::SeqEarly);
        return;
    }
    // The called buffer this draw sits in, when it is not the submitted DCB itself.
    const bool in_called_ib = buf_start != dcb_lo || buf_end != dcb_hi;
    const u64 ib_lo = in_called_ib ? buf_start : 0;
    const u64 ib_hi = in_called_ib ? buf_end : 0;
    BbGnmAdmitContracts::OneShotRanges draw_oneshot;

    ChunkList draw_chunks;
    // BB_V2_READY_TRAP_TABLES: the chunks named by an intercepted UD pair (the draw's SRT words
    // that came through libGnm); arm them before the admission test, so a write of the game's
    // own into the table contents faults instead of landing unseen.
    ChunkList lib_chunks;
    static const bool trap_tables = BinePs4::Ready()->traps_enabled() != 0;
    const bool census = BinePs4::Ready()->census_enabled() != 0;
    constexpr u32 kMaxCensusEntries = 64;
    std::array<BineReadyUntrappedEntry, kMaxCensusEntries> census_entries{};
    u32 census_count = 0;

    const auto collect_chunks = [&](const PublishedVariant& v,
                                    const std::array<u32, kUserDataDwords>& ud,
                                    u16 valid_ud_mask, u16 lib_mask) -> bool {
        const u16 need_ud = v.sharp_ud_mask | ExpandPairMask(v.root_ptr_mask);
        if ((valid_ud_mask & need_ud) != need_ud) {
            return true;
        }
        for (const auto& slot : v.resources) {
            if (slot.binding.table_mask == 0) {
                continue;
            }
            for (u32 i = 0; i < slot.binding.dwords && i < 8; ++i) {
                if ((slot.binding.table_mask & (1u << i)) == 0) {
                    continue;
                }
                const u32 src = slot.binding.source[i];
                if (src + 1 >= kUserDataDwords) {
                    return false;
                }
                const u64 ptr =
                    (u64(ud[src]) | (u64(ud[src + 1]) << 32)) & kAddressMask;
                if (ptr != 0) {
                    const u64 table = ptr + slot.binding.table_offset[i];
                    if (admit_contracts) {
                        // The span the draw may read from this table: the word and the shader's
                        // root reads (the hook traps use the same bound).
                        u64 span = u64(slot.binding.table_offset[i]) + sizeof(u32);
                        if (src < v.root_read_bytes.size() && (v.root_ptr_mask & (1u << src)) != 0) {
                            span = std::max<u64>(span, v.root_read_bytes[src]);
                        }
                        if (BbGnmAdmitContracts::IsOneShotCbRange(dcb_lo, dcb_hi, ib_lo, ib_hi, ptr,
                                                                  span) &&
                            draw_oneshot.Add(ptr, span)) {
                            BbGnmAdmitContracts::NoteCbArenaHit();
                            continue;
                        }
                        BbGnmAdmitContracts::NoteCbArenaOutside();
                    }
                    if (!draw_chunks.Add(table, sizeof(u32))) {
                        return false;
                    }
                    const bool lib = (lib_mask & (3u << src)) == (3u << src);
                    if (trap_tables && lib) {
                        // Best-effort: a full list must not refuse a draw.
                        (void)lib_chunks.Add(table, sizeof(u32));
                    }
                    // BB_V2_READY_CENSUS: which SRT word each 64 KiB chunk comes from, and
                    // whether the UD pair naming it was written by an intercepted libGnm call.
                    if (census && census_count < kMaxCensusEntries) {
                        census_entries[census_count++] = BineReadyUntrappedEntry{
                            .table_addr = table,
                            .chunk_addr = table & ~u64{0xFFFF},
                            .pgm_hash = v.pgm_hash,
                            .pgm_addr = u32(v.pgm_addr),
                            .sw_stage = v.sw_stage,
                            .ud_source = src,
                            .from_lib = lib ? u8(1) : u8(0),
                            .in_buffer = (table >= buf_start && table < buf_end) ? u8(1) : u8(0),
                        };
                    }
                }
            }
        }
        return true;
    };

    for (u32 s = 0; s < active_count; ++s) {
        const ActiveStage& st = active[s];
        for (u32 i = 0; i < st.variant_count; ++i) {
            if (!collect_chunks(st.variants[i], st.ud, st.valid_ud, st.ud_lib_mask)) {
                if (count) {
                    g_cp_draws_rejected_resolve.fetch_add(1, std::memory_order_relaxed);
                }
                decision.reason = u8(Decision::Resolve);
                return;
            }
        }
    }

    // BB_V2_READY_TRAP_ON_HOOK is fixed for the process: two cached bools keep the per-draw cost
    // of an off hook to their loads (the mode itself is read once).
    static const bool hook_scan_arms = Vulkan::V2ReadyHookTraps::ScanArms();
    static const bool hook_compares = Vulkan::V2ReadyHookTraps::ScanCompares();
    if (trap_tables && count && hook_scan_arms) {
        const bool compare_hook = hook_compares;
        for (u32 i = 0; i < lib_chunks.count; ++i) {
            const u64 chunk = u64(lib_chunks.chunks[i]) << BinePs4::ChunkEpoch::Shift;
            BinePs4::Ready()->traps_arm(chunk, u64{1} << BinePs4::ChunkEpoch::Shift);
            if (compare_hook) {
                Vulkan::V2ReadyHookTraps::NoteScanArm(chunk,
                                                      u64{1} << BinePs4::ChunkEpoch::Shift);
            }
        }
    }

    if (admit_contracts && draw_chunks.count != 0 && (gpu_seq0 & 0xFFFFull) != 0) {
        if (count) {
            g_cp_draws_rejected_seq.fetch_add(1, std::memory_order_relaxed);
        }
        decision.reason = u8(Decision::SeqEarly);
        return;
    }
    const bool chunks_all_trapped =
        snap != nullptr ? snap->chunks_trapped0
                        : ChunksAllTrapped(draw_chunks.chunks.data(), draw_chunks.count);
    decision.chunks_trapped0 = chunks_all_trapped;
    if (!chunks_all_trapped) {
        if (count) {
            g_cp_draws_rejected_untrapped.fetch_add(1, std::memory_order_relaxed);
        }
        if (census && count) {
            std::array<BineReadyUntrappedEntry, kMaxCensusEntries> failing{};
            u32 failing_count = 0;
            for (u32 i = 0; i < census_count && failing_count < kMaxCensusEntries; ++i) {
                const auto& e = census_entries[i];
                if (!BinePs4::ChunkEpoch::Trapped(e.chunk_addr, u64{1} << BinePs4::ChunkEpoch::Shift)) {
                    failing[failing_count++] = e;
                }
            }
            for (u32 i = 0; i < draw_chunks.count && failing_count < kMaxCensusEntries; ++i) {
                const u64 chunk = u64(draw_chunks.chunks[i]) << BinePs4::ChunkEpoch::Shift;
                if (BinePs4::ChunkEpoch::Trapped(chunk, u64{1} << BinePs4::ChunkEpoch::Shift)) {
                    continue;
                }
                bool covered = false;
                for (u32 j = 0; j < failing_count; ++j) {
                    if (failing[j].chunk_addr == chunk) {
                        covered = true;
                        break;
                    }
                }
                if (!covered) {
                    // The 4-byte SRT word crossed into this chunk; no ref names it exactly.
                    failing[failing_count++] = BineReadyUntrappedEntry{
                        .table_addr = 0, .chunk_addr = chunk};
                }
            }
            BinePs4::Ready()->census_note_untrapped(
                static_cast<u64>(reinterpret_cast<std::uintptr_t>(failing.data())), failing_count,
                nullptr);
        }
        decision.reason = u8(Decision::Untrapped);
        return;
    }

    const u64 pre_chunk_epoch = SumChunks(draw_chunks.chunks.data(), draw_chunks.count);

    std::array<AdmittedStage, kMaxAdmittedPerDraw> admitted{};
    u32 admitted_count = 0;
    u64 max_required_seq = 0;
    RejectReason primary_reject = RejectReason::None;
    const auto note_reject = [&](RejectReason r) {
        if (primary_reject == RejectReason::None) {
            primary_reject = r;
        }
    };

    BbResources::VsMotionAcc vs_motion_acc;
    const auto evaluate_variant = [&](const PublishedVariant& v,
                                      std::span<const u32> ud_span,
                                      u16 ud_lib_mask, u16 valid_ud_mask) {
        static const bool mip_bias_wanted = !bb_env_off("BB_V2_READY_MIP_BIAS");
        static const bool unified_mip_bias =
            mip_bias_wanted && !bb_env_off("BB_V2_READY_UNIFIED_MIP_BIAS");
        const bool active_bias = BinePs4::Ready()->scene_mip_bias_active() != 0;
        const bool mip_bias_mismatch =
            active_bias ? !v.uses_scene_mip_bias : (!unified_mip_bias && v.uses_scene_mip_bias);
        if (v.sw_stage == u32(Shader::SwStage::Fragment) &&
            std::popcount(v.mrt_mask & 0xffu) >= 5 &&
            mip_bias_wanted && mip_bias_mismatch) {
            note_reject(RejectReason::Resolve);
            return;
        }
        const u16 need_ud = v.sharp_ud_mask | ExpandPairMask(v.root_ptr_mask);
        if ((valid_ud_mask & need_ud) != need_ud) {
            note_reject(RejectReason::Prov);
            return;
        }
        const u16 ce_mask =
            (BinePs4::Ready()->non_ready_admit_wanted() != 0) ? v.cpu_root_ptr_mask : v.root_ptr_mask;
        if (BinePs4::Ready()->stage_touches_ce(ce_mask, ud_span.data(), u32(ud_span.size()),
                                               v.root_read_bytes.data(),
                                               u32(v.root_read_bytes.size())) != 0) {
            note_reject(RejectReason::Ce);
            return;
        }
        if (BinePs4::Ready()->stage_roots_backed(v.root_ptr_mask, ud_span.data(),
                                                 u32(ud_span.size()), v.root_read_bytes.data(),
                                                 u32(v.root_read_bytes.size())) == 0) {
            note_reject(RejectReason::Resolve);
            return;
        }
        if ((ud_lib_mask & need_ud) != need_ud) {
            note_reject(RejectReason::Prov);
            return;
        }

        u64 variant_req_seq = 0;
        for (const auto& slot : v.resources) {
            std::array<u32, 8> dwords{};
            bool resolved = false;
            if (!Guarded([&] {
                    resolved = BinePs4::Ready()->resolve_bind_table_binding(
                                   &slot.binding, ud_span.data(), u32(ud_span.size()),
                                   dwords.data()) != 0;
                }) ||
                !resolved) {
                note_reject(RejectReason::Resolve);
                return;
            }

            if (slot.binding.kind == 2u /* SampledImage */) {
                u32 spec_key = 0;
                u8 bindless_kind = 0;
                int32_t null_i = 0;
                const bool direct_ok =
                    BinePs4::Ready()->match_ready_image_slot(
                        dwords.data(), slot.binding.usage, v.force_degamma ? 1 : 0, &spec_key,
                        &bindless_kind, &null_i, nullptr, 0) != 0;
                const bool is_null = (null_i != 0);
                BbResources::ReadyValues::ShadowImageDerived(
                    dwords, slot.binding.usage, v.force_degamma, direct_ok, spec_key,
                    bindless_kind, is_null);
                if (!direct_ok) {
                    note_reject(RejectReason::Resolve);
                    return;
                }
                BinePs4::Ready()->trace_image_key("cp", v.pgm_hash, v.sw_stage, slot.plan_slot,
                                                  dwords.data(), spec_key,
                                                  is_null ? -2 : int(slot.expected_spec_key));
                if (is_null) {
                    continue;
                }
                if (spec_key != slot.expected_spec_key || bindless_kind != slot.bindless_kind) {
                    note_reject(RejectReason::Resolve);
                    return;
                }
                // The memo's epoch is captured before the registration call: an epoch change
                // during PreRegister must stale the memo, not refresh it.
                const BbResources::ReadyValues::ValueEpoch memo_epoch =
                    BbResources::ReadyValues::ShadowEnabled()
                        ? BbResources::ReadyValues::CaptureValueEpoch()
                        : BbResources::ReadyValues::ValueEpoch{};
                BineReadyRegisterResult res{};
                BinePs4::Ready()->pre_register_image_slot(dwords.data(), spec_key, &res);
                BbResources::ReadyValues::MemoFill fill;
                fill.status = ValueStatusOf(res.status);
                fill.table_slot = res.table_slot;
                fill.required_seq = res.required_seq;
                fill.image_tag = res.image_tag;
                fill.image_gen = res.image_gen;
                fill.epoch = memo_epoch;
                BbResources::ReadyValues::ShadowImageMemo(dwords, slot.binding.usage,
                                                          v.force_degamma, fill);
                if (res.status != u8(ReadyRegStatus::PublishedEligible) &&
                    res.status != u8(ReadyRegStatus::Pending)) {
                    note_reject(RejectReason::Register);
                    return;
                }
                variant_req_seq = std::max(variant_req_seq, res.required_seq);
                if (count) {
                    g_images_preregistered.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (slot.binding.kind == 4u /* Sampler */) {
                std::array<u32, 4> raw4{dwords[0], dwords[1], dwords[2], dwords[3]};
                const bool apply_mip_bias = ((slot.expected_spec_key >> 8) & 1u) != 0;
                u32 spec_key = 0;
                int32_t null_i = 0;
                const bool direct_ok =
                    BinePs4::Ready()->match_ready_sampler_slot(
                        raw4.data(), slot.binding.usage, slot.binding.sampler_edits, &spec_key,
                        &null_i, apply_mip_bias ? 1 : 0) != 0;
                const bool is_null = (null_i != 0);
                BbResources::ReadyValues::ShadowSamplerDerived(
                    raw4, slot.binding.usage, slot.binding.sampler_edits, direct_ok, spec_key,
                    is_null, apply_mip_bias);
                if (!direct_ok) {
                    note_reject(RejectReason::Resolve);
                    return;
                }
                BinePs4::Ready()->trace_sampler_key("cp", v.pgm_hash, v.sw_stage, slot.plan_slot,
                                                    raw4.data(), spec_key,
                                                    is_null ? -2 : int(slot.expected_spec_key));
                if (spec_key != slot.expected_spec_key) {
                    note_reject(RejectReason::Resolve);
                    return;
                }
                const BbResources::ReadyValues::ValueEpoch sampler_epoch =
                    BbResources::ReadyValues::ShadowEnabled()
                        ? BbResources::ReadyValues::CaptureValueEpoch()
                        : BbResources::ReadyValues::ValueEpoch{};
                BineReadyRegisterResult res{};
                BinePs4::Ready()->pre_register_sampler_slot(raw4.data(), spec_key, &res);
                BbResources::ReadyValues::MemoFill sampler_fill;
                sampler_fill.status = ValueStatusOf(res.status);
                sampler_fill.table_slot = res.table_slot;
                sampler_fill.required_seq = res.required_seq;
                sampler_fill.epoch = sampler_epoch;
                BbResources::ReadyValues::ShadowSamplerMemo(
                    raw4, slot.binding.usage, slot.binding.sampler_edits, sampler_fill,
                    apply_mip_bias);
                if (res.status != u8(ReadyRegStatus::PublishedEligible) &&
                    res.status != u8(ReadyRegStatus::Pending)) {
                    note_reject(RejectReason::Register);
                    return;
                }
                variant_req_seq = std::max(variant_req_seq, res.required_seq);
                if (count) {
                    g_samplers_preregistered.fetch_add(1, std::memory_order_relaxed);
                }

                if (slot.binding.sampler_edits != 0) {
                    const u32 edited0 =
                        GcnV2::Plan::ApplySamplerEdits(raw4[0], slot.binding.sampler_edits);
                    if (edited0 != raw4[0]) {
                        std::array<u32, 4> edited4{edited0, raw4[1], raw4[2], raw4[3]};
                        BineReadyRegisterResult edit_res{};
                        BinePs4::Ready()->pre_register_sampler_slot(edited4.data(), spec_key,
                                                                    &edit_res);
                        // No memo for the edited sharp: the scan never derives/looks it up, so
                        // the registry has no value to attach the answer to, and updating a raw
                        // S# that happens to share the words would attach a foreign spec key.
                        if (edit_res.status != u8(ReadyRegStatus::PublishedEligible) &&
                            edit_res.status != u8(ReadyRegStatus::Pending)) {
                            note_reject(RejectReason::Register);
                            return;
                        }
                        variant_req_seq = std::max(variant_req_seq, edit_res.required_seq);
                        if (count) {
                            g_samplers_preregistered.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }

        if (admitted_count < kMaxAdmittedPerDraw) {
            if (v.sw_stage == u32(Shader::SwStage::Vertex) && v.vertex_sharps_known) {
                vs_motion_acc.Note(BbResources::ClassifyVertexSharps(
                    v.vertex_sharps, ud_span, valid_ud_mask,
                    [](auto&& body) { return Guarded(body); }));
            }
            const u64 ready_fetch =
                CaptureKeyOnce() && v.sw_stage == u32(Shader::SwStage::Vertex)
                    ? ReadyFetchSpecHash(v.fetch, vs_ud)
                    : 0;
            admitted[admitted_count++] = AdmittedStage{
                .pgm_hash = v.pgm_hash,
                .stage_state = v.stage_state,
                .ready_fetch = ready_fetch,
                .sw_stage = v.sw_stage,
                .flags = v.flags,
                .mrt_mask = v.mrt_mask,
                .pad = 0,
            };
            max_required_seq = std::max(max_required_seq, variant_req_seq);
        }
    };

    bool stage_failed = false;
    for (u32 s = 0; s < active_count; ++s) {
        const ActiveStage& st = active[s];
        const u32 admitted_before = admitted_count;
        for (u32 i = 0; i < st.variant_count; ++i) {
            evaluate_variant(st.variants[i], st.ud, st.ud_lib_mask, st.valid_ud);
        }
        if (st.variant_count > 0 && admitted_count == admitted_before) {
            stage_failed = true;
        }
    }
    if (stage_failed) {
        admitted_count = 0;
    }

    if (admitted_count == 0) {
        // The counters describe the admission decisions of the authoritative run only: the
        // verify copy (publish = false) must not add its identical rejects a second time.
        if (count) {
            switch (primary_reject) {
            case RejectReason::Ce:
                g_cp_draws_rejected_ce.fetch_add(1, std::memory_order_relaxed);
                break;
            case RejectReason::Resolve:
                g_cp_draws_rejected_resolve.fetch_add(1, std::memory_order_relaxed);
                break;
            case RejectReason::Register:
                g_cp_draws_rejected_register.fetch_add(1, std::memory_order_relaxed);
                break;
            case RejectReason::Prov:
                g_cp_draws_rejected_prov.fetch_add(1, std::memory_order_relaxed);
                break;
            case RejectReason::None:
                break;
            }
        }
        decision.reason = u8(primary_reject == RejectReason::Ce       ? Decision::Ce
                             : primary_reject == RejectReason::Resolve ? Decision::Resolve
                             : primary_reject == RejectReason::Register ? Decision::Register
                                                                        : Decision::Prov);
        return;
    }

    decision.reason = u8(Decision::Admitted);
    decision.admitted_count = u8(admitted_count);
    for (u32 i = 0; i < admitted_count; ++i) {
        decision.admitted[i] = admitted[i];
    }

    bool seq_late = false;
    if (snap != nullptr) {
        // The trap/sequence checks are the authoritative run's moment: the copy replays them.
        decision.chunks_held0 = snap->chunks_held0;
        seq_late = snap->seq_rejected;
    } else {
        const bool chunks_held =
            ChunksTrappedAndHold(draw_chunks.chunks.data(), draw_chunks.count, pre_chunk_epoch);
        decision.chunks_held0 = chunks_held;
        const bool gpu_seq_moved = (draw_chunks.count != 0 || !admit_contracts) &&
                                   BbGameAsync::GpuWriteSeq() != gpu_seq0;
        seq_late = !chunks_held || gpu_seq_moved ||
                   BinePs4::Ready()->invalidation_epoch() != inv_epoch0 ||
                   BinePs4::Ready()->context_unavailable() != 0;
    }
    // The one-shot ranges are asked again now that the tables were read, in the replay too.
    if (!seq_late && draw_oneshot.count != 0 &&
        !BbGnmAdmitContracts::OneShotRangesClean(draw_oneshot)) {
        seq_late = true;
    }
    if (seq_late) {
        decision.seq_rejected = true;
        if (count) {
            g_cp_draws_rejected_seq.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    if (count) {
        if (capture_key) {
            bool has_vs = false, has_ps = false;
            for (u32 i = 0; i < admitted_count; ++i) {
                has_vs |= admitted[i].sw_stage == u32(Shader::SwStage::Vertex);
                has_ps |= admitted[i].sw_stage == u32(Shader::SwStage::Fragment);
            }
            if (has_vs) g_cp_admitted_vs.fetch_add(1, std::memory_order_relaxed);
            if (has_ps) g_cp_admitted_ps.fetch_add(1, std::memory_order_relaxed);
        }
        PublishDrawSlot(guest_draw_addr, submit_stamp, inv_epoch0, gpu_seq0, max_required_seq,
                        draw_chunks, pre_chunk_epoch,
                        std::span<const AdmittedStage>{admitted.data(), admitted_count}, nullptr,
                        draw_oneshot.count != 0 ? &draw_oneshot : nullptr,
                        vs_motion_acc.Result());
        g_cp_draws_admitted.fetch_add(1, std::memory_order_relaxed);
    }
}

bool ScanBuffer(CpMirror& m, const u32* dwords, std::size_t dword_count, u64 guest_dcb,
                u32 depth, u64 submit_stamp, ScanExecution* exec, u64 dcb_lo = 0,
                u64 dcb_hi = 0) noexcept {
    using BbCp::Header;
    using BbCp::Op;

    const ScopedLibTicketScan ticket_scan_guard{depth == 0 && tls_consume_replay == nullptr};
    if (depth == 0) {
        // The submitted DCB's own bounds ride down into the buffers it calls: a draw in a called
        // buffer still belongs to this submission's command-buffer memory.
        dcb_lo = guest_dcb & kAddressMask;
        dcb_hi = dcb_lo + u64(dword_count) * sizeof(u32);
    }

    if (depth == 0) {
        m.lib_nop_pending = m.cp_rollover_pending;
        m.from_rollover = m.cp_rollover_pending;
        m.cp_rollover_pending = false;
        m.nop_dwords = 0;
    }

    const auto clear_nop = [&]() {
        m.lib_nop_pending = false;
        m.from_rollover = false;
        m.nop_dwords = 0;
    };

    std::size_t at = 0;
    while (at < dword_count) {
        const u32 raw = dwords[at];
        const Header header{raw};
        const u64 pkt_guest = (guest_dcb & kAddressMask) + u64(at) * sizeof(u32);

        if (header.Type() == 2) {
            ++at;
            continue;
        }
        if (header.Type() != 3) {
            return false;
        }
        const u32 body_words = header.BodyWords();
        if (at + 1 + body_words > dword_count) {
            return false;
        }
        const u32* const body = dwords + at + 1;
        const Op op = header.Opcode();

        if (op == Op::Nop) {
            const u32 pkt_dwords = 1u + body_words;
            if (ConsumeLibSetReg(pkt_guest)) {
                m.lib_nop_pending = true;
                m.from_rollover = false;
                m.nop_dwords = pkt_dwords;
            } else if (m.lib_nop_pending) {
                m.nop_dwords += pkt_dwords;
                if (m.nop_dwords > kMaxNopRunDwords) {
                    clear_nop();
                }
            }
            at += pkt_dwords;
            continue;
        }

        if (op == Op::SetShReg) {
            const bool direct_lib = ConsumeLibSetReg(pkt_guest);
            const bool from_lib = direct_lib || m.lib_nop_pending;
            if (!direct_lib && m.lib_nop_pending && m.from_rollover) {
                if (exec == nullptr || exec->publish) {
                    g_rollover_set_regs.fetch_add(1, std::memory_order_relaxed);
                }
            }
            clear_nop();

            if (body_words >= 1) {
                const u32 first = body[0] & 0xFFFFu;
                if (first < kComputeShOffset) {
                    const u32 count = body_words - 1;
                    for (u32 i = 0; i < count; ++i) {
                        const u32 idx = first + i;
                        if (idx >= kShWords) {
                            break;
                        }
                        m.sh[idx] = body[1 + i];
                        SetValid(m, idx);
                        const auto update_ud_lib = [from_lib](u32 idx, u32 block, u16& mask) {
                            if (idx >= block + kStageHeaderWords &&
                                idx < block + kStageHeaderWords + kUserDataDwords) {
                                const u16 bit =
                                    static_cast<u16>(1u << (idx - (block + kStageHeaderWords)));
                                if (from_lib) {
                                    mask |= bit;
                                } else {
                                    mask &= static_cast<u16>(~bit);
                                }
                            }
                        };
                        update_ud_lib(idx, kPsBlock, m.ps_ud_lib_mask);
                        update_ud_lib(idx, kVsBlock, m.vs_ud_lib_mask);
                        update_ud_lib(idx, kGsBlock, m.gs_ud_lib_mask);
                        update_ud_lib(idx, kEsBlock, m.es_ud_lib_mask);
                        update_ud_lib(idx, kHsBlock, m.hs_ud_lib_mask);
                        update_ud_lib(idx, kLsBlock, m.ls_ud_lib_mask);
                    }
                }
            }
            at += 1 + body_words;
            continue;
        }

        if (op == Op::IndirectBuffer) {
            if (depth >= kMaxIndirectDepth || body_words < 3) {
                clear_nop();
                return false;
            }
            const auto ib = BbCp::IndirectBuffer::From(body, body_words);
            const u32* const address = ib.Address();
            const u32 ib_dwords = ib.Dwords();
            if (address != nullptr && ib_dwords != 0) {
                bool ok = false;
                if (!Guarded([&] {
                        ok = ScanBuffer(m, address, ib_dwords,
                                        reinterpret_cast<u64>(address), depth + 1, submit_stamp,
                                        exec, dcb_lo, dcb_hi);
                    }) ||
                    !ok) {
                    return false;
                }
            }
            if (ib.Chain()) {
                return true;
            }
            at += 1 + body_words;
            continue;
        }

        // Any other packet terminates a libGnm leading-NOP provenance window.
        clear_nop();

        if (op == Op::ClearState) {
            ApplyClearState(m);
            at += 1 + body_words;
            continue;
        }
        if (op == Op::SetShRegOffset || op == Op::LoadShReg) {
            InvalidateSh(m);
            at += 1 + body_words;
            continue;
        }
        if (BinePs4::Ready()->ready_geom_tess_wanted() != 0) {
            if (op == Op::SetContextReg && body_words >= 1) {
                const u32 first = body[0] & 0xFFFFu;
                const u32 count = body_words - 1;
                if (first <= kStageEnableContextOffset &&
                    kStageEnableContextOffset < first + count) {
                    m.stage_enable = body[1 + (kStageEnableContextOffset - first)];
                    m.stage_enable_known = true;
                }
            } else if (op == Op::LoadContextReg || op == Op::SetContextRegIndirect) {
                m.stage_enable_known = false;
            }
        }
        if (op == Op::CondExec) {
            if (body_words < 3) {
                return false;
            }
            const auto cond = BbCp::CondExec::From(body, body_words);
            u32 value = 0;
            if (!Guarded([&] {
                    value = *reinterpret_cast<const volatile u32*>(cond.Address());
                })) {
                return false;
            }
            std::size_t skip = value == 0 ? cond.Dwords() : 0;
            at += 1 + body_words;
            if (skip > dword_count - at) {
                return false;
            }
            at += skip;
            // A correct count lands on a packet: the mirror cannot follow a malformed skip.
            if (!BbCp::CondExecLegacy() && at < dword_count &&
                (dwords[at] >> 30) != 2 && (dwords[at] >> 30) != 3) {
                return false;
            }
            continue;
        }

        if (op == Op::DrawIndex2 || op == Op::DrawIndexAuto || op == Op::DrawIndexOffset2) {
            const u64 bine_buf_start = guest_dcb & kAddressMask;
            HandleDrawPacket(m, pkt_guest, submit_stamp, bine_buf_start,
                             bine_buf_start + u64(dword_count) * sizeof(u32), dcb_lo, dcb_hi,
                             exec);
        }

        at += 1 + body_words;
    }

    if (depth == 0) {
        const u64 guest_end = (guest_dcb & kAddressMask) + u64(dword_count) * sizeof(u32);
        if (m.lib_nop_pending || ConsumeLibSetReg(guest_end)) {
            m.cp_rollover_pending = true;
            m.lib_nop_pending = false;
            m.from_rollover = false;
            m.nop_dwords = 0;
        }
    }
    return true;
}

const DrawSlot* LookupSlot(u64 addr, u64 stamp, u64* out_seq, bool* out_mismatch) noexcept {
    if (out_mismatch != nullptr) {
        *out_mismatch = false;
    }
    const u32 packed = g_index[IndexHash(addr)].load(std::memory_order_acquire);
    if (packed == 0) {
        return nullptr;
    }
    const DrawSlot& slot = g_slots[packed - 1];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1u) != 0 || slot.cmdptr != addr) {
        return nullptr;
    }
    if (stamp != 0 && slot.stamp != stamp) {
        if (out_mismatch != nullptr) {
            *out_mismatch = true;
        }
        return nullptr;
    }
    if (slot.seq.load(std::memory_order_acquire) != seq) {
        return nullptr;
    }
    if (out_seq != nullptr) {
        *out_seq = seq;
    }
    return &slot;
}

/// Whether the slot a submission published is still safe to record (the checks BeginDraw does).
SlotRefusal CheckSlotStillAdmissible(const DrawSlot& slot, u64 seq) noexcept {
    // Under BB_GNM_LIB_ADMIT_CONTRACTS a draw whose tables are all one-shot command-buffer ranges
    // does not wait for the global "a GPU write is in flight" counter: what it depends on is the
    // ranges themselves, asked again here (a GPU write or a CE dump over one of them taints it
    // before the bytes change).
    const bool need_gpu_seq = slot.chunk_count != 0 || !BbGnmAdmitContracts::Enabled();
    if (need_gpu_seq && (BbGameAsync::GpuWriteSeq() & 0xFFFFull) != 0) {
        return SlotRefusal::GpuWrite;
    }
    if (!ChunksTrappedAndHold(slot.chunks, slot.chunk_count, slot.chunk_epoch)) {
        return SlotRefusal::Chunks;
    }
    if (slot.oneshot.count != 0 && !BbGnmAdmitContracts::OneShotRangesClean(slot.oneshot)) {
        return SlotRefusal::OneShot;
    }
    if (slot.invalidation_epoch != BinePs4::Ready()->invalidation_epoch()) {
        return SlotRefusal::Epoch;
    }
    if (BinePs4::Ready()->context_unavailable() != 0) {
        return SlotRefusal::Context;
    }
    if (BinePs4::Ready()->is_published_seq_covered(slot.required_seq) == 0) {
        return SlotRefusal::SeqNotCovered;
    }
    if (slot.seq.load(std::memory_order_acquire) != seq) {
        return SlotRefusal::Seqlock;
    }
    return SlotRefusal::None;
}

/// BB_V2_READY_SCAN_ASYNC: one queued submission scan. `dwords`/`count` are the port's submitted
/// command-buffer copy (CommandProcessor keeps it alive through `keepalive`), or a private copy
/// made here when the port decodes from guest memory (BB_COPY_GPU_BUFFERS=0).
struct ScanTask {
    const u32* dwords = nullptr;
    std::size_t count = 0;
    u64 guest_dcb = 0;
    u64 stamp = 0;
    std::shared_ptr<const void> keepalive;
    CpMirror mirror{};
    bool use_global_mirror = true;
    bool publish = true;
    bool replay = false;
    std::shared_ptr<ScanRecord> sync_record;
    std::shared_ptr<ScanRecord> replay_record;

    void Run() noexcept {
        ScanExecution exec;
        exec.record = replay_record.get();
        exec.snapshot = sync_record.get();
        exec.replay = replay;
        exec.publish = publish;
        tls_consume_log = nullptr;
        tls_consume_replay = replay ? &exec : nullptr;
        if (use_global_mirror) {
            std::scoped_lock lock{g_sub_mutex};
            if (!ScanBuffer(g_mirror, dwords, count, guest_dcb, 0, stamp, &exec)) {
                ClearMirror(g_mirror);
            }
        } else if (!ScanBuffer(mirror, dwords, count, guest_dcb, 0, stamp, &exec)) {
            ClearMirror(mirror);
        }
        tls_consume_replay = nullptr;
        if (sync_record != nullptr && replay_record != nullptr) {
            CompareVerify(*sync_record, *replay_record);
        }
    }

    static void CompareVerify(const ScanRecord& sync, const ScanRecord& replay) noexcept;
};

void ScanTask::CompareVerify(const ScanRecord& sync, const ScanRecord& replay) noexcept {
    g_verify_checks.fetch_add(1, std::memory_order_relaxed);
    bool mismatch = sync.draws.size() != replay.draws.size();
    bool state_diff = false;
    bool unsafe = false;
    bool conservative = false;
    const std::size_t count = std::min(sync.draws.size(), replay.draws.size());
    std::size_t bad = 0;
    bool have_bad = mismatch;
    for (std::size_t i = 0; i < count; ++i) {
        const DrawDecision& a = sync.draws[i];
        const DrawDecision& b = replay.draws[i];
        const bool a_admitted = a.reason == u8(Decision::Admitted) && !a.seq_rejected;
        const bool b_admitted = b.reason == u8(Decision::Admitted) && !b.seq_rejected;
        const bool stages_same = [&] {
            if (a.admitted_count != b.admitted_count) {
                return false;
            }
            for (u32 s = 0; s < a.admitted_count; ++s) {
                if (a.admitted[s].pgm_hash != b.admitted[s].pgm_hash ||
                    a.admitted[s].stage_state != b.admitted[s].stage_state ||
                    a.admitted[s].sw_stage != b.admitted[s].sw_stage) {
                    return false;
                }
            }
            return true;
        }();
        // The moment checks (traps, GPU write sequence) are replayed from the authoritative run;
        // everything left depends on the input words and the scan code, so it must match.
        const bool same = a.cmdptr == b.cmdptr && a.reason == b.reason &&
                          a.seq_rejected == b.seq_rejected && stages_same;
        if (!same) {
            if (!have_bad) {
                bad = i;
                have_bad = true;
            }
            mismatch = true;
            // A draw the authoritative run rejected but the copy admitted is the direction that
            // can change the picture; the other one only falls back to the normal path.
            if (b_admitted && !a_admitted) {
                unsafe = true;
            } else if (a_admitted && !b_admitted) {
                conservative = true;
            } else if (a_admitted && b_admitted) {
                unsafe = true;
            }
        }
        if (a.seq_rejected != b.seq_rejected) {
            state_diff = true;
        }
    }
    if (mismatch) {
        g_verify_mismatch.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<u32> printed{0};
        if (printed.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::printf("V2 ready verify: draw #%zu sync %zu draws, replay %zu draws",
                        bad, sync.draws.size(), replay.draws.size());
            if (bad < sync.draws.size() && bad < replay.draws.size()) {
                const DrawDecision& a = sync.draws[bad];
                const DrawDecision& b = replay.draws[bad];
                std::printf(", cmdptr %#llx..%#llx reason %u..%u stages %u..%u seq %d..%d",
                            static_cast<unsigned long long>(a.cmdptr),
                            static_cast<unsigned long long>(b.cmdptr), u32(a.reason),
                            u32(b.reason), u32(a.admitted_count), u32(b.admitted_count),
                            int(a.seq_rejected), int(b.seq_rejected));
            }
            std::printf("\n");
        }
    }
    if (state_diff) {
        g_verify_state_diff.fetch_add(1, std::memory_order_relaxed);
    }
    if (unsafe) {
        g_verify_unsafe.fetch_add(1, std::memory_order_relaxed);
    }
    if (conservative) {
        g_verify_conservative.fetch_add(1, std::memory_order_relaxed);
    }
}

void RunScanTask(void* context) noexcept {
    static_cast<ScanTask*>(context)->Run();
}

void ApplyZeroCpMirrorSummaryLocked(CpMirror& m, const BbCp::ZeroCp::MirrorSummary& summary,
                                    std::span<const u64> lib_tickets) noexcept {
    const ScopedLibTicketScan ticket_scan_guard{tls_consume_replay == nullptr};
    for (const u64 ticket : lib_tickets) {
        (void)ConsumeLibSetReg(ticket);
    }
    const bool rollover_in = m.cp_rollover_pending;
    m.cp_rollover_pending = false;
    m.lib_nop_pending = false;
    m.from_rollover = false;
    m.nop_dwords = 0;

    if (rollover_in && summary.used_initial_rollover != 0u) {
        g_rollover_set_regs.fetch_add(1, std::memory_order_relaxed);
    }
    if (summary.had_clear_state) {
        ApplyClearState(m);
    }
    for (const auto& d : summary.sh_deltas) {
        if (d.word < kShWords) {
            m.sh[d.word] = d.value;
            SetValid(m, d.word);
        }
    }
    u16* const stage_masks[6] = {
        &m.ps_ud_lib_mask, &m.vs_ud_lib_mask, &m.gs_ud_lib_mask,
        &m.es_ud_lib_mask, &m.hs_ud_lib_mask, &m.ls_ud_lib_mask,
    };
    for (std::size_t s = 0; s < 6u; ++s) {
        const u16 written = summary.ud_written[s];
        if (written == 0u) {
            continue;
        }
        const u16 lib_bits = static_cast<u16>(
            summary.ud_lib_set[s] | (rollover_in ? summary.ud_from_initial_rollover[s] : 0u));
        *stage_masks[s] =
            static_cast<u16>((*stage_masks[s] & ~written) | (lib_bits & written));
    }
    if (BinePs4::Ready()->ready_geom_tess_wanted() != 0 && summary.has_stage_enable != 0u) {
        m.stage_enable = summary.stage_enable;
        m.stage_enable_known = true;
    }
    if (summary.end_nop_pending != 0u || summary.end_boundary_lib_ticket != 0u ||
        (rollover_in && summary.initial_rollover_reaches_end != 0u)) {
        m.cp_rollover_pending = true;
    }
}

struct FastForwardMirrorTask {
    BbCp::ZeroCp::MirrorSummary summary{};
    std::vector<u64> lib_tickets{};

    void Run() noexcept {
        std::scoped_lock lock{g_sub_mutex};
        ApplyZeroCpMirrorSummaryLocked(g_mirror, summary, lib_tickets);
    }
};

void RunFastForwardMirrorTask(void* context) noexcept {
    static_cast<FastForwardMirrorTask*>(context)->Run();
}

} // namespace

const char* SlotRefusalName(SlotRefusal reason) noexcept {
    switch (reason) {
    case SlotRefusal::None: return "none";
    case SlotRefusal::NoSlot: return "no-slot";
    case SlotRefusal::StampMismatch: return "stamp";
    case SlotRefusal::Seqlock: return "seqlock";
    case SlotRefusal::GpuWrite: return "gpu-write";
    case SlotRefusal::Chunks: return "chunks";
    case SlotRefusal::OneShot: return "one-shot";
    case SlotRefusal::Epoch: return "epoch";
    case SlotRefusal::Context: return "context";
    case SlotRefusal::SeqNotCovered: return "seq";
    case SlotRefusal::RecordHooks: return "record-hooks";
    case SlotRefusal::RecordSeq: return "record-seq";
    case SlotRefusal::RecordNoStage: return "record-no-stage";
    case SlotRefusal::RecordNoCandidate: return "record-no-candidate";
    case SlotRefusal::RecordResolve: return "record-resolve";
    case SlotRefusal::RecordUntrapped: return "record-untrapped";
    case SlotRefusal::RecordCe: return "record-ce";
    case SlotRefusal::RecordRegister: return "record-register";
    case SlotRefusal::RecordProv: return "record-prov";
    case SlotRefusal::RecordAdmitted: return "record-admitted";
    case SlotRefusal::RecordNoVerdict: return "record-no-verdict";
    default: return "?";
    }
}

SlotRefusal LastSlotRefusal() noexcept {
    return tls_slot_refusal;
}

namespace Detail {

std::atomic<int8_t> g_wanted_fast{-1};
std::atomic<int8_t> g_lib_tickets_fast{-1};

bool WantedSlow() noexcept {
    const int forced = g_test_wanted.load(std::memory_order_acquire);
    if (forced >= 0) {
        return forced != 0;
    }
    const auto* ready = BinePs4::Ready();
    if (ready == nullptr) {
        return false;
    }
    const bool wanted = ready->ready_wanted() != 0 && ready->ready_images_wanted() != 0;
    g_wanted_fast.store(wanted ? int8_t{1} : int8_t{0}, std::memory_order_relaxed);
    return wanted;
}

bool LibTicketsNeededSlow() noexcept {
    const int forced = g_test_wanted.load(std::memory_order_acquire);
    if (forced >= 0) {
        return forced != 0;
    }
    const auto* ready = BinePs4::Ready();
    if (ready == nullptr) {
        return true;
    }
    if (ready->ready_wanted() == 0 || ready->ready_images_wanted() == 0) {
        g_lib_tickets_fast.store(0, std::memory_order_relaxed);
        return false;
    }
    const auto* gvk = BinePs4::GameVk();
    const bool on_demand =
        gvk != nullptr && gvk->on_demand_admit_enabled != nullptr &&
        gvk->on_demand_admit_enabled() != 0;
    const int scan_off = g_test_scan_off.load(std::memory_order_relaxed);
    const bool shadow_active =
        BbGnmShadow::CaptureFoldsWords() || BbGnmShadow::CaptureEnabled();
    const bool needed = !(on_demand && !shadow_active && scan_off <= 0);
    if (gvk != nullptr && scan_off < 0) {
        g_lib_tickets_fast.store(needed ? int8_t{1} : int8_t{0}, std::memory_order_relaxed);
    }
    return needed;
}

} // namespace Detail

void NoteSharpHooksInstalled(u32 sharp_hook_mask) noexcept {
    g_sharp_hooks_mask.store(sharp_hook_mask, std::memory_order_release);
}

u32 SharpHooksInstalled() noexcept {
    return g_sharp_hooks_mask.load(std::memory_order_acquire);
}

void NoteLibSetReg(u64 guest_write_addr) noexcept {
    const u64 addr = guest_write_addr & kAddressMask;
    if (addr == 0) {
        return;
    }
    if (LibTicketOptEnabled()) {
        if (!LibTicketsNeeded()) {
            return;
        }
        LibTicketThreadSlot* slot = tls_lib_ticket_slot;
        if (slot == nullptr) [[unlikely]] {
            slot = AcquireLibTicketSlotSlow();
        }
        if (slot != nullptr) [[likely]] {
            slot->producer_calls.store(
                slot->producer_calls.load(std::memory_order_relaxed) + 1u,
                std::memory_order_relaxed);
            const u64 wseq = slot->write_seq.load(std::memory_order_relaxed);
            u64 rseq = slot->read_seq.load(std::memory_order_acquire);
            if (wseq - rseq >= kLibTicketRingCap) [[unlikely]] {
                DrainLibTicketSlot(*slot);
                rseq = slot->read_seq.load(std::memory_order_acquire);
                if (wseq - rseq >= kLibTicketRingCap) {
                    InsertLibTicketGlobal(addr, false);
                    return;
                }
            }
            slot->entries[wseq & kLibTicketRingMask].store(addr, std::memory_order_relaxed);
            slot->write_seq.store(wseq + 1u, std::memory_order_release);
            return;
        }
        InsertLibTicketGlobal(addr, true);
        return;
    }

    static const bool fast_ticket = !bb_env_off("BB_GNM_READY_LIB_TICKET_FAST");
    static thread_local u32 tls_lib_set_reg_pending = 0;
    constexpr u32 kLibTicketBatch = 256u;

    LibSetBucket& bucket = g_lib_regs[LibHash(addr)];
    for (u32 w = 0; w < kLibWays; ++w) {
        if (bucket.addrs[w].load(std::memory_order_relaxed) == addr) {
            if (fast_ticket) {
                if (++tls_lib_set_reg_pending >= kLibTicketBatch) {
                    g_lib_set_regs.fetch_add(tls_lib_set_reg_pending, std::memory_order_relaxed);
                    tls_lib_set_reg_pending = 0;
                }
            } else {
                g_lib_set_regs.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
    }
    const u32 way = bucket.next_way.fetch_add(1, std::memory_order_relaxed) % kLibWays;
    bucket.addrs[way].store(addr, std::memory_order_release);
    if (fast_ticket) {
        const u32 total = tls_lib_set_reg_pending + 1u;
        tls_lib_set_reg_pending = 0;
        g_lib_set_regs.fetch_add(total, std::memory_order_relaxed);
    } else {
        g_lib_set_regs.fetch_add(1, std::memory_order_relaxed);
    }
}

ScopedTicketScan::ScopedTicketScan(bool active) noexcept : prev{tls_in_lib_ticket_scan} {
    if (active) {
        if (LibTicketOptEnabled() && g_lib_ticket_slot_bound.load(std::memory_order_acquire) != 0) {
            FlushAllLibTicketSlots();
        }
        tls_in_lib_ticket_scan = true;
    }
}

ScopedTicketScan::~ScopedTicketScan() {
    tls_in_lib_ticket_scan = prev;
}

bool IsLibSetReg(u64 guest_write_addr) noexcept {
    const u64 addr = guest_write_addr & kAddressMask;
    if (addr == 0) {
        return false;
    }
    const LibSetBucket& bucket = g_lib_regs[LibHash(addr)];
    for (u32 w = 0; w < kLibWays; ++w) {
        if (bucket.addrs[w].load(std::memory_order_acquire) == addr) {
            return true;
        }
    }
    if (!tls_in_lib_ticket_scan && LibTicketOptEnabled() &&
        g_lib_ticket_slot_bound.load(std::memory_order_acquire) != 0) {
        FlushAllLibTicketSlots();
        for (u32 w = 0; w < kLibWays; ++w) {
            if (bucket.addrs[w].load(std::memory_order_acquire) == addr) {
                return true;
            }
        }
    }
    return false;
}

bool ConsumeLibSetReg(u64 guest_write_addr) noexcept {
    const u64 addr = guest_write_addr & kAddressMask;
    if (addr == 0) {
        return false;
    }
    // BB_V2_READY_SCAN_ASYNC=verify: the record-only run on the worker replays the authoritative
    // run's calls with their results, in call order. A peek at the live tracker would turn a
    // call that failed at submission time into a success after a later NoteLibSetReg.
    if (tls_consume_replay != nullptr) {
        ScanExecution& replay = *tls_consume_replay;
        const ScanRecord* const sync = replay.snapshot;
        if (sync != nullptr && replay.lib_index < sync->lib_calls.size()) {
            const LibCall& call = sync->lib_calls[replay.lib_index++];
            if (call.addr == addr) {
                return call.taken;
            }
        }
        return false; // the copy diverged from the authoritative run's call order
    }
    if (!tls_in_lib_ticket_scan && LibTicketOptEnabled() &&
        g_lib_ticket_slot_bound.load(std::memory_order_acquire) != 0) {
        FlushAllLibTicketSlots();
    }
    LibSetBucket& bucket = g_lib_regs[LibHash(addr)];
    bool taken = false;
    for (u32 w = 0; w < kLibWays; ++w) {
        // One consumer at a time (the scan under g_sub_mutex): a relaxed look at the way is enough
        // to know the compare-exchange will take it. The miss path is then four plain loads
        // instead of four locked read-modify-writes, which dominated the scan at a high Ready
        // share.
        if (bucket.addrs[w].load(std::memory_order_acquire) != addr) {
            continue;
        }
        u64 expected = addr;
        if (bucket.addrs[w].compare_exchange_strong(expected, 0, std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
            taken = true;
            break;
        }
    }
    if (tls_consume_log != nullptr) {
        tls_consume_log->lib_calls.push_back(LibCall{addr, taken});
    }
    return taken;
}

bool PublishReadyStage(const StagePublishInfo& info) noexcept {
    if (!info.ready || info.pgm_addr == 0) {
        return false;
    }
    // BB_V2_READY_TRAP_ON_HOOK: the hook arms a table pointer with this span, so it must cover
    // every table word or root read the published variants name. Computed here, on the publisher,
    // once per variant; off is a cached mode check and no walk.
    if (Vulkan::V2ReadyHookTraps::GetMode() != Vulkan::V2ReadyHookTraps::Mode::Off) {
        u64 span = 0;
        for (u32 root = 0; root < 16; ++root) {
            if ((info.root_ptr_mask & (1u << root)) != 0) {
                span = std::max<u64>(span, info.root_read_bytes[root]);
            }
        }
        for (const BineReadyResourceSlot& slot : info.resources) {
            const BineReadyDescriptorBinding& binding = slot.binding;
            for (u32 i = 0; i < binding.dwords && i < 8; ++i) {
                if ((binding.table_mask & (1u << i)) != 0) {
                    span = std::max<u64>(span, u64(binding.table_offset[i]) + sizeof(u32));
                }
            }
        }
        Vulkan::V2ReadyHookTraps::NotePublishedRange(span);
    }
    const u64 pgm_addr = info.pgm_addr & kAddressMask;
    PublishedVariant var;
    var.pgm_addr = pgm_addr;
    var.pgm_hash = info.pgm_hash;
    var.sw_stage = info.sw_stage;
    var.stage_state = info.stage_state;
    var.root_ptr_mask = info.root_ptr_mask;
    var.cpu_root_ptr_mask = info.cpu_root_ptr_mask;
    var.root_read_bytes = info.root_read_bytes;
    var.sharp_ud_mask = info.sharp_ud_mask;
    var.force_degamma = info.force_degamma;
    var.uses_scene_mip_bias = info.uses_scene_mip_bias;
    var.flags = info.flags;
    var.mrt_mask = info.mrt_mask;
    var.fetch = info.fetch;
    var.has_images = info.has_images && !info.resources.empty();
    var.resources.assign(info.resources.begin(), info.resources.end());
    var.vertex_sharps_known = info.vertex_sharps_known;
    var.vertex_sharps.assign(info.vertex_sharps.begin(), info.vertex_sharps.end());

    std::scoped_lock lock{g_publish_mutex};
    // The L1 below reads variants without the lock; move the generation before this write (a
    // reader that saw the old value must not believe its cached fetch after the table changed).
    g_publish_generation.fetch_add(1, std::memory_order_release);
    auto& vec = g_published_stages[StageKey{pgm_addr, info.sw_stage}];
    // If a program hash at the same guest address changed, replace stale variants for the old hash.
    if (!vec.empty() && vec[0].pgm_hash != info.pgm_hash) {
        vec.clear();
    }
    for (auto& existing : vec) {
        if (existing.pgm_hash == var.pgm_hash && existing.stage_state == var.stage_state) {
            existing = std::move(var);
            NoteLastPublished(pgm_addr, info.sw_stage, info.pgm_hash, info.stage_state,
                              info.mrt_mask);
            return false;
        }
    }
    if (vec.size() >= kMaxPublishedVariants) {
        vec.erase(vec.begin());
    }
    vec.push_back(std::move(var));
    NoteLastPublished(pgm_addr, info.sw_stage, info.pgm_hash, info.stage_state, info.mrt_mask);
    g_stages_published.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PublishPrecompiledReadyStage(const StagePublishInfo& info) noexcept {
    if (!info.ready || info.pgm_hash == 0 || !info.has_images || info.resources.empty() ||
        bb_env_off("BB_GPL_PREPUBLISH_READY") != 0) {
        return false;
    }
    PublishedVariant var;
    var.pgm_addr = 0;
    var.pgm_hash = info.pgm_hash;
    var.sw_stage = info.sw_stage;
    var.stage_state = info.stage_state;
    var.root_ptr_mask = info.root_ptr_mask;
    var.cpu_root_ptr_mask = info.cpu_root_ptr_mask;
    var.root_read_bytes = info.root_read_bytes;
    var.sharp_ud_mask = info.sharp_ud_mask;
    var.force_degamma = info.force_degamma;
    var.uses_scene_mip_bias = info.uses_scene_mip_bias;
    var.flags = info.flags;
    var.mrt_mask = info.mrt_mask;
    var.fetch = info.fetch;
    var.has_images = true;
    var.resources.assign(info.resources.begin(), info.resources.end());
    var.vertex_sharps_known = info.vertex_sharps_known;
    var.vertex_sharps.assign(info.vertex_sharps.begin(), info.vertex_sharps.end());

    std::scoped_lock lock{g_publish_mutex};
    auto& vec = g_precompiled_stages[HashStageKey{info.pgm_hash, info.sw_stage}];
    for (auto& existing : vec) {
        if (existing.stage_state == var.stage_state) {
            existing = std::move(var);
            return false;
        }
    }
    if (vec.size() >= kMaxPublishedVariants) {
        return false;
    }
    vec.push_back(std::move(var));
    return true;
}

namespace {

struct PrecompiledMetaHeader {
    u32 magic = 0x4D524742u; // "BGRM"
    u32 version = 1u;
    u32 v2_module_version = 0;
    u32 variant_count = 0;
    u64 translator_hash = 0;
    u64 ready_flags = 0;
    u64 game_scan_fingerprint = 0;
};

struct PrecompiledVariantDisk {
    u64 pgm_hash = 0;
    u64 stage_state = 0;
    u32 sw_stage = 0;
    u32 flags = 0;
    u32 mrt_mask = 0;
    u32 resource_count = 0;
    u16 root_ptr_mask = 0;
    u16 cpu_root_ptr_mask = 0;
    u16 sharp_ud_mask = 0;
    u8 force_degamma = 0;
    u8 uses_scene_mip_bias = 0;
    std::array<u32, 16> root_read_bytes{};
};

} // namespace

bool SavePrecompiledReadyStages(const char* path, u32 v2_module_version, u64 translator_hash,
                                u64 ready_flags, u64 game_scan_fingerprint) noexcept {
    if (path == nullptr || path[0] == '\0' || bb_env_off("BB_GPL_PREPUBLISH_READY") != 0) {
        return false;
    }
    std::vector<PublishedVariant> snapshot;
    {
        std::scoped_lock lock{g_publish_mutex};
        if (g_precompiled_stages.empty()) {
            return false;
        }
        snapshot.reserve(g_precompiled_stages.size() * 2);
        for (const auto& [key, vec] : g_precompiled_stages) {
            for (const auto& v : vec) {
                if (v.has_images && !v.resources.empty()) {
                    snapshot.push_back(v);
                }
            }
        }
    }
    if (snapshot.empty()) {
        return false;
    }
    const std::string tmp_path = std::string{path} + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    PrecompiledMetaHeader hdr{};
    hdr.v2_module_version = v2_module_version;
    hdr.variant_count = static_cast<u32>(snapshot.size());
    hdr.translator_hash = translator_hash;
    hdr.ready_flags = ready_flags;
    hdr.game_scan_fingerprint = game_scan_fingerprint;
    bool ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1;
    for (const auto& v : snapshot) {
        if (!ok) {
            break;
        }
        PrecompiledVariantDisk rec{};
        rec.pgm_hash = v.pgm_hash;
        rec.stage_state = v.stage_state;
        rec.sw_stage = v.sw_stage;
        rec.flags = v.flags;
        rec.mrt_mask = v.mrt_mask;
        rec.resource_count = static_cast<u32>(v.resources.size());
        rec.root_ptr_mask = v.root_ptr_mask;
        rec.cpu_root_ptr_mask = v.cpu_root_ptr_mask;
        rec.sharp_ud_mask = v.sharp_ud_mask;
        rec.force_degamma = v.force_degamma ? 1u : 0u;
        rec.uses_scene_mip_bias = v.uses_scene_mip_bias ? 1u : 0u;
        rec.root_read_bytes = v.root_read_bytes;
        ok = std::fwrite(&rec, sizeof(rec), 1, f) == 1 &&
             std::fwrite(v.resources.data(), sizeof(BineReadyResourceSlot), v.resources.size(), f) ==
                 v.resources.size();
    }
    if (std::fclose(f) != 0) {
        ok = false;
    }
    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

u64 LoadPrecompiledReadyStages(const char* path, u32 v2_module_version, u64 translator_hash,
                               u64 ready_flags, u64 game_scan_fingerprint) noexcept {
    if (path == nullptr || path[0] == '\0' || bb_env_off("BB_GPL_PREPUBLISH_READY") != 0) {
        return 0;
    }
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr) {
        return 0;
    }
    PrecompiledMetaHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != 0x4D524742u || hdr.version != 1u ||
        hdr.v2_module_version != v2_module_version || hdr.translator_hash != translator_hash ||
        hdr.ready_flags != ready_flags || hdr.game_scan_fingerprint != game_scan_fingerprint ||
        hdr.variant_count == 0 || hdr.variant_count > 262144u) {
        std::fclose(f);
        return 0;
    }
    std::vector<PublishedVariant> loaded;
    loaded.reserve(hdr.variant_count);
    for (u32 i = 0; i < hdr.variant_count; ++i) {
        PrecompiledVariantDisk rec{};
        if (std::fread(&rec, sizeof(rec), 1, f) != 1 || rec.resource_count == 0 ||
            rec.resource_count > 256u) {
            std::fclose(f);
            return 0;
        }
        PublishedVariant v;
        v.pgm_hash = rec.pgm_hash;
        v.stage_state = rec.stage_state;
        v.sw_stage = rec.sw_stage;
        v.flags = rec.flags;
        v.mrt_mask = rec.mrt_mask;
        v.root_ptr_mask = rec.root_ptr_mask;
        v.cpu_root_ptr_mask = rec.cpu_root_ptr_mask;
        v.sharp_ud_mask = rec.sharp_ud_mask;
        v.force_degamma = rec.force_degamma != 0;
        v.uses_scene_mip_bias = rec.uses_scene_mip_bias != 0;
        v.root_read_bytes = rec.root_read_bytes;
        v.has_images = true;
        v.resources.resize(rec.resource_count);
        if (std::fread(v.resources.data(), sizeof(BineReadyResourceSlot), rec.resource_count, f) !=
            rec.resource_count) {
            std::fclose(f);
            return 0;
        }
        loaded.push_back(std::move(v));
    }
    std::fclose(f);
    std::scoped_lock lock{g_publish_mutex};
    u64 added = 0;
    for (auto& v : loaded) {
        auto& vec = g_precompiled_stages[HashStageKey{v.pgm_hash, v.sw_stage}];
        bool dup = false;
        for (auto& existing : vec) {
            if (existing.stage_state == v.stage_state) {
                existing = std::move(v);
                dup = true;
                break;
            }
        }
        if (!dup && vec.size() < kMaxPublishedVariants) {
            vec.push_back(std::move(v));
            ++added;
        }
    }
    return added;
}

void VisitRecordedStages(u64 pgm_addr, u32 sw_stage, RecordedStageVisitor visit,
                         void* ctx) noexcept {
    if (visit == nullptr || pgm_addr == 0) {
        return;
    }
    static const bool imageless_cp = bb_env_on("BB_V2_READY_IMAGELESS_CP");
    const bool want_imageless = imageless_cp || CaptureKeyOnce();
    const u64 addr = pgm_addr & kAddressMask;
    std::scoped_lock lock{g_publish_mutex};
    const auto it = [&] {
        auto found = g_published_stages.find(StageKey{addr, sw_stage});
        if (found == g_published_stages.end()) {
            found = MaterializePrecompiledLocked(addr, sw_stage);
        }
        return found;
    }();
    if (it == g_published_stages.end()) {
        return;
    }
    bool has_image_variant = false;
    for (const PublishedVariant& v : it->second) {
        has_image_variant = has_image_variant || v.has_images;
    }
    for (const PublishedVariant& v : it->second) {
        if (!v.has_images && !(want_imageless && !has_image_variant)) {
            continue;
        }
        BbResources::PublishedStageView view;
        view.pgm_hash = v.pgm_hash;
        view.stage_state = v.stage_state;
        view.sw_stage = v.sw_stage;
        view.flags = v.flags;
        view.mrt_mask = v.mrt_mask;
        view.root_ptr_mask = v.root_ptr_mask;
        view.cpu_root_ptr_mask = v.cpu_root_ptr_mask;
        view.sharp_ud_mask = v.sharp_ud_mask;
        view.force_degamma = v.force_degamma;
        view.uses_scene_mip_bias = v.uses_scene_mip_bias;
        view.root_read_bytes = v.root_read_bytes;
        view.resources = v.resources;
        view.vertex_sharps = v.vertex_sharps;
        view.vertex_sharps_known = v.vertex_sharps_known;
        visit(ctx, view);
    }
}

void PublishChosenStage(const ChosenStageInfo& info) noexcept {
    if (info.pgm_addr == 0) {
        return;
    }
    const u64 addr = info.pgm_addr & kAddressMask;
    const bool ready = (info.v2_bits & Shader::AbiV2::ReadyStageBit) != 0;
    std::scoped_lock lock{g_chosen_mutex};
    ChosenMemo& memo =
        g_chosen_memo[ChosenMemoIndex(addr, info.sw_stage, info.conditions, ready)];
    if (memo.valid != 0 && memo.pgm_addr == addr && memo.sw_stage == info.sw_stage &&
        memo.conditions == info.conditions && memo.pgm_hash == info.pgm_hash &&
        memo.stage_state == info.stage_state && memo.stage_hash == info.stage_hash &&
        memo.flags == info.flags && memo.v2_bits == info.v2_bits) {
        return;
    }
    auto& vec = g_chosen_stages[StageKey{addr, info.sw_stage}];
    // The same address can name another program after a reload: the old variants are not this
    // draw's and would make the record's stage hash name a pipeline it never picked.
    if (!vec.empty() && vec.front().pgm_hash != info.pgm_hash) {
        vec.clear();
    }
    ChosenStageEntry entry{
        .pgm_hash = info.pgm_hash,
        .stage_state = info.stage_state,
        .stage_hash = info.stage_hash,
        .sw_stage = info.sw_stage,
        .flags = info.flags,
        .v2_bits = info.v2_bits,
        .conditions = info.conditions,
    };
    bool replaced = false;
    for (auto& existing : vec) {
        // The same conditions keep the last Ready and the last non-Ready variant apart: the
        // record's oracle decides which class this draw took, and a single slot per conditions
        // would have dropped the other class whenever the gate flipped.
        if (existing.conditions == entry.conditions &&
            ((existing.v2_bits ^ entry.v2_bits) & Shader::AbiV2::ReadyStageBit) == 0) {
            existing = entry;
            replaced = true;
            break;
        }
    }
    if (!replaced) {
        if (vec.size() >= 8) {
            vec.erase(vec.begin());
        }
        vec.push_back(entry);
    }
    memo.pgm_addr = addr;
    memo.pgm_hash = info.pgm_hash;
    memo.stage_state = info.stage_state;
    memo.stage_hash = info.stage_hash;
    memo.sw_stage = info.sw_stage;
    memo.flags = info.flags;
    memo.v2_bits = info.v2_bits;
    memo.conditions = info.conditions;
    memo.valid = 1;
}

bool PublishedChosenStage(u64 pgm_addr, u32 sw_stage, u32 conditions, bool want_ready,
                          ChosenStageInfo& out) noexcept {
    out = {};
    const u64 addr = pgm_addr & kAddressMask;
    if (addr == 0) {
        return false;
    }
    const auto of_class = [want_ready](const ChosenStageEntry& entry) {
        return ((entry.v2_bits & Shader::AbiV2::ReadyStageBit) != 0) == want_ready;
    };
    std::scoped_lock lock{g_chosen_mutex};
    const auto it = g_chosen_stages.find(StageKey{addr, sw_stage});
    if (it == g_chosen_stages.end()) {
        return false;
    }
    const ChosenStageEntry* pick = nullptr;
    for (const auto& entry : it->second) {
        if (entry.conditions == conditions && of_class(entry)) {
            pick = &entry;
            break;
        }
    }
    if (pick == nullptr) {
        for (const auto& entry : it->second) {
            if (entry.conditions == (conditions | kChosenMotion) && of_class(entry)) {
                pick = &entry;
                break;
            }
        }
    }
    if (pick == nullptr) {
        constexpr u32 kKnown =
            0x1Fu | kChosenHasPs | kChosenIndirect | kChosenLsHs | kChosenEsGs;
        for (const auto& entry : it->second) {
            if ((entry.conditions & kKnown) == (conditions & kKnown) && of_class(entry)) {
                pick = &entry;
                break;
            }
        }
    }
    if (pick == nullptr) {
        return false;
    }
    out = ChosenStageInfo{
        .pgm_addr = addr,
        .pgm_hash = pick->pgm_hash,
        .stage_state = pick->stage_state,
        .stage_hash = pick->stage_hash,
        .sw_stage = pick->sw_stage,
        .flags = pick->flags,
        .v2_bits = pick->v2_bits,
        .conditions = pick->conditions,
        .valid = true,
    };
    return true;
}

bool ReadyStagePublished(u64 pgm_addr, u32 sw_stage, u64 pgm_hash, u64 stage_state,
                         u32 mrt_mask) noexcept {
    const u64 addr = pgm_addr & kAddressMask;
    if (addr == 0) {
        return false;
    }
    std::scoped_lock lock{g_publish_mutex};
    const LastPublished& last = g_last_published[LastPublishedIndex(addr, sw_stage)];
    return last.valid != 0 && last.pgm_addr == addr && last.sw_stage == sw_stage &&
           last.pgm_hash == pgm_hash && last.stage_state == stage_state &&
           last.mrt_mask == mrt_mask;
}

namespace {

/// The mode a submission's scan actually takes. BB_V2_READY_TRAP_TABLES: the scan arms a table
/// chunk just before it reads the chunk's contents, and the trap only helps before the submission
/// returns: the scan is also what registers the queued draw's reads, so a write between the submit
/// and the scan would find no trapped chunk and no recorded reader to wait for. Arming the chunks
/// on the submit thread is not a cheaper fix: the chunk list needs the same packet decode and the
/// global register mirror the scan maintains (and consuming the lib-set tickets there would blind
/// the scan's provenance checks). Queued scans therefore stay off for this configuration, and the
/// consumer must not wait for a queue stamp that was never queued.
BbGnmReadyQueue::Mode EffectiveScanMode(BbGnmReadyQueue::Mode mode) noexcept {
    if (mode != BbGnmReadyQueue::Mode::Async || BinePs4::Ready()->traps_enabled() == 0 ||
        bb_env_on("BB_V2_READY_SCAN_ASYNC_TRAP_UNSAFE")) {
        return mode;
    }
    static std::atomic<u32> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) == 0) {
        std::printf("V2 ready scan: BB_V2_READY_SCAN_ASYNC=1 is off with "
                    "BB_V2_READY_TRAP_TABLES: the traps are armed at scan time and must be "
                    "armed before the submission returns; the scan runs synchronously. "
                    "BB_V2_READY_SCAN_ASYNC_TRAP_UNSAFE=1 keeps the worker for profiling "
                    "(a table write in the submit-to-scan window is then untrapped)\n");
    }
    return BbGnmReadyQueue::Mode::Off;
}

} // namespace

bool RecordAdmissionWanted() noexcept {
    const int forced = g_test_scan_off.load(std::memory_order_acquire);
    if (forced >= 0) {
        return forced != 0;
    }
    // Read once: the two flags are a pair. "shadow" alone stays the 3a-2 dry run.
    static const bool wanted = [] {
        const char* admit = bb_env("BB_V2_READY_ADMIT_RECORD");
        const bool publishes = admit != nullptr && admit[0] == '1';
        return publishes && bb_env_on("BB_V2_READY_SCAN_OFF_CAPTURED");
    }();
    return wanted;
}

bool RecordAdmissionActive() noexcept {
    if (g_test_scan_off.load(std::memory_order_acquire) > 0) {
        return true;
    }
    // Without the libGnm capture's v2 fold there is no record to publish the verdict from: the
    // scan must stay (CaptureFoldsWords, not CaptureEnabled: "shadow1" folds no submission).
    return RecordAdmissionWanted() && BbGnmShadow::CaptureFoldsWords();
}

namespace {

/// The folded context -> the skipped scan's register mirror. The fold tracks the two stage blocks
/// (program header + 16 user-data words each) and the libGnm provenance of the user data, i.e.
/// everything the scan reads from the mirror. A leading-NOP provenance window that straddles two
/// submissions is not carried over: the fold models its own provenance, and the fallback path only
/// loses an admission (a conservative refusal), never admits on it.
void NoteFoldContext(const BbGnmShadow::FoldContext& context) noexcept {
    g_mirror.sh.fill(0);
    g_mirror.valid.fill(0);
    for (u32 i = 0; i < 20; ++i) {
        if ((context.ps_valid & (1u << i)) != 0) {
            g_mirror.sh[kPsBlock + i] = context.ps_words[i];
            SetValid(g_mirror, kPsBlock + i);
        }
        if ((context.vs_valid & (1u << i)) != 0) {
            g_mirror.sh[kVsBlock + i] = context.vs_words[i];
            SetValid(g_mirror, kVsBlock + i);
        }
        if ((context.gs_valid & (1u << i)) != 0) {
            g_mirror.sh[kGsBlock + i] = context.gs_words[i];
            SetValid(g_mirror, kGsBlock + i);
        }
        if ((context.es_valid & (1u << i)) != 0) {
            g_mirror.sh[kEsBlock + i] = context.es_words[i];
            SetValid(g_mirror, kEsBlock + i);
        }
        if ((context.hs_valid & (1u << i)) != 0) {
            g_mirror.sh[kHsBlock + i] = context.hs_words[i];
            SetValid(g_mirror, kHsBlock + i);
        }
        if ((context.ls_valid & (1u << i)) != 0) {
            g_mirror.sh[kLsBlock + i] = context.ls_words[i];
            SetValid(g_mirror, kLsBlock + i);
        }
    }
    g_mirror.ps_ud_lib_mask = context.ps_lib;
    g_mirror.vs_ud_lib_mask = context.vs_lib;
    g_mirror.gs_ud_lib_mask = context.gs_lib;
    g_mirror.es_ud_lib_mask = context.es_lib;
    g_mirror.hs_ud_lib_mask = context.hs_lib;
    g_mirror.ls_ud_lib_mask = context.ls_lib;
    g_mirror.stage_enable = context.stage_enable;
    g_mirror.stage_enable_known = context.stage_enable_known;
    g_mirror.lib_nop_pending = false;
    g_mirror.from_rollover = false;
    g_mirror.cp_rollover_pending = false;
    g_mirror.nop_dwords = 0;
    g_record_mirror_updates.fetch_add(1, std::memory_order_relaxed);
}

} // namespace

bool PublishAdmissionForDraw(const BbResources::RecordedDrawState& draw, u64 guest_draw_addr,
                             u64 submit_stamp) noexcept {
    if (guest_draw_addr == 0) {
        return false;
    }
    const bool prof = BbGnmShadow::FoldProfileOn();
    u64 mark_at = prof ? __rdtsc() : 0;
    const auto mark = [&](BbGnmShadow::FoldPart part) {
        if (!prof) {
            return;
        }
        const u64 now = __rdtsc();
        BbGnmShadow::AddFoldPart(part, now - mark_at);
        mark_at = now;
    };
    if (prof) {
        // The whole admission input, as a per-input verdict memo would key it.
        u64 hash = 0xCBF29CE484222325ull;
        for (const u32 word : draw.ps_ud) {
            hash = (hash ^ word) * 0x100000001B3ull;
        }
        for (const u32 word : draw.vs_ud) {
            hash = (hash ^ word) * 0x100000001B3ull;
        }
        hash = (hash ^ draw.ps_pgm) * 0x100000001B3ull;
        hash = (hash ^ draw.vs_pgm) * 0x100000001B3ull;
        hash = (hash ^ (u64(draw.ps_valid) << 32 | draw.ps_lib)) * 0x100000001B3ull;
        hash = (hash ^ (u64(draw.vs_valid) << 32 | draw.vs_lib)) * 0x100000001B3ull;
        if (draw.stage_enable != 0) {
            hash = (hash ^ draw.stage_enable) * 0x100000001B3ull;
            for (u32 i = 0; i < draw.aux_pgm.size(); ++i) {
                hash = (hash ^ draw.aux_pgm[i]) * 0x100000001B3ull;
                hash = (hash ^ (u64(draw.aux_valid[i]) << 32 | draw.aux_lib[i])) *
                       0x100000001B3ull;
                for (const u32 word : draw.aux_ud[i]) {
                    hash = (hash ^ word) * 0x100000001B3ull;
                }
            }
        }
        BbGnmShadow::NoteFoldVerdictInput(hash);
        mark_at = __rdtsc(); // the hash is the profiler's own cost, not the verdict's
    }
    const u64 addr = guest_draw_addr & kAddressMask;
    // The scan forgets the address before deciding again: a refused draw must not leave the slot
    // an earlier submission published for the same packet address in the index.
    ForgetSlot(addr, submit_stamp);
    if ((SharpHooksInstalled() & kHookAllCovered) == 0) {
        g_record_draws_refused.fetch_add(1, std::memory_order_relaxed);
        g_record_refused_hooks.fetch_add(1, std::memory_order_relaxed);
        PublishRecordVerdictDiag(addr, submit_stamp, SlotRefusal::RecordHooks);
        return false;
    }
    const bool admit_contracts = BbGnmAdmitContracts::Enabled();
    const u64 inv_epoch = BinePs4::Ready()->invalidation_epoch();
    const u64 gpu_seq = BbGameAsync::GpuWriteSeq();
    if (BinePs4::Ready()->context_unavailable() != 0 ||
        (!admit_contracts && (gpu_seq & 0xFFFFull) != 0)) {
        g_record_draws_refused.fetch_add(1, std::memory_order_relaxed);
        g_record_refused_seq.fetch_add(1, std::memory_order_relaxed);
        PublishRecordVerdictDiag(addr, submit_stamp, SlotRefusal::RecordSeq);
        return false;
    }

    const BbResources::StageVariantSource source{&VisitRecordedStages};
    // This is the fold that replaces the scan, so it arms the table chunks as the scan did.
    // BB_V2_READY_INDEX_ON_WORKERS: only a pool worker collects the index block; the fold on the
    // submission thread would pay for lookups whose draw records just as cheaply itself.
    mark(BbGnmShadow::kFoldVerdictPre);
    const bool collect_index =
        BinePs4::Ready()->index_on_workers_wanted() != 0 && AdmitWorkersActive();
    const BbResources::AdmissionVerdict verdict =
        BbResources::Admit(draw, source, true, collect_index);
    mark(BbGnmShadow::kFoldVerdictAdmit);
    if (verdict.admitted_count == 0) {
        g_record_draws_refused.fetch_add(1, std::memory_order_relaxed);
        // No cause from the fold is reported as "no verdict", not as a moved sequence.
        SlotRefusal why = SlotRefusal::RecordNoVerdict;
        switch (verdict.reason) {
        case BbResources::AdmitReason::NoStage:
            g_record_refused_nostage.fetch_add(1, std::memory_order_relaxed);
            why = SlotRefusal::RecordNoStage;
            break;
        case BbResources::AdmitReason::NoCandidate:
            g_record_refused_nocandidate.fetch_add(1, std::memory_order_relaxed);
            why = SlotRefusal::RecordNoCandidate;
            break;
        case BbResources::AdmitReason::Resolve:
            g_record_refused_resolve.fetch_add(1, std::memory_order_relaxed);
            why = SlotRefusal::RecordResolve;
            break;
        case BbResources::AdmitReason::Untrapped:
            g_record_refused_untrapped.fetch_add(1, std::memory_order_relaxed);
            why = SlotRefusal::RecordUntrapped;
            break;
        case BbResources::AdmitReason::Ce:
            g_record_refused_ce.fetch_add(1, std::memory_order_relaxed);
            why = SlotRefusal::RecordCe;
            break;
        case BbResources::AdmitReason::Register:
            g_record_refused_register.fetch_add(1, std::memory_order_relaxed);
            why = SlotRefusal::RecordRegister;
            break;
        case BbResources::AdmitReason::Prov:
            g_record_refused_prov.fetch_add(1, std::memory_order_relaxed);
            why = SlotRefusal::RecordProv;
            break;
        case BbResources::AdmitReason::None:
            break;
        }
        PublishRecordVerdictDiag(addr, submit_stamp, why);
        return false;
    }

    ChunkList chunks;
    chunks.count = std::min<u32>(verdict.chunk_count, kMaxReadyChunks);
    for (u32 i = 0; i < chunks.count; ++i) {
        chunks.chunks[i] = verdict.chunks[i];
    }
    const bool need_gpu_seq = chunks.count != 0 || !admit_contracts;
    // The scan's late check, at the fold's own moment: the trap set and the two counters may have
    // moved while the verdict ran. Draws whose tables are all one-shot command-buffer ranges
    // (`chunks.count == 0` under BB_GNM_LIB_ADMIT_CONTRACTS=1) do not depend on the global GPU
    // write counter: their ranges are asked again now that the verdict has read them.
    if (!ChunksTrappedAndHold(chunks.chunks.data(), chunks.count, verdict.chunk_epoch) ||
        (verdict.oneshot.count != 0 &&
         !BbGnmAdmitContracts::OneShotRangesClean(verdict.oneshot)) ||
        BinePs4::Ready()->invalidation_epoch() != inv_epoch ||
        (need_gpu_seq && ((gpu_seq & 0xFFFFull) != 0 || BbGameAsync::GpuWriteSeq() != gpu_seq)) ||
        BinePs4::Ready()->context_unavailable() != 0) {
        mark(BbGnmShadow::kFoldVerdictLate);
        g_record_draws_refused.fetch_add(1, std::memory_order_relaxed);
        g_record_refused_seq.fetch_add(1, std::memory_order_relaxed);
        PublishRecordVerdictDiag(addr, submit_stamp, SlotRefusal::RecordSeq);
        return false;
    }
    mark(BbGnmShadow::kFoldVerdictLate);

    std::array<AdmittedStage, kMaxAdmittedPerDraw> stages{};
    const u32 count = std::min<u32>(verdict.admitted_count, kMaxAdmittedPerDraw);
    for (u32 i = 0; i < count; ++i) {
        // BB_PASS_RECORD_VSHARP: the Ready fetch hash is the key capture's field
        // (BB_GNM_READY_CAPTURE_KEY) and the scan path derives it from the draw's user data.
        // The record admission replaces the scan, so it must derive it too: the pass record's V#
        // snapshot refuses a draw whose admitted stage names no hash, which would leave
        // BB_PASS_RECORD_VSHARP certifying nothing in the BB_V2_READY_ADMIT_RECORD=1 setup. The
        // published variant is the one this verdict chose (same pgm hash and stage state, unique
        // in the map), so the formula stays the scan's.
        u64 ready_fetch = 0;
        if (verdict.admitted[i].sw_stage == u32(Shader::SwStage::Vertex) &&
            (verdict.admitted[i].flags & kStageVertexPulled) == 0 && CaptureKeyOnce()) {
            FetchSpecDesc fetch{};
            bool found = false;
            {
                std::scoped_lock lock{g_publish_mutex};
                const auto it = g_published_stages.find(
                    StageKey{draw.vs_pgm & kAddressMask, u32(Shader::SwStage::Vertex)});
                if (it != g_published_stages.end()) {
                    for (const PublishedVariant& variant : it->second) {
                        if (variant.pgm_hash == verdict.admitted[i].pgm_hash &&
                            variant.stage_state == verdict.admitted[i].stage_state) {
                            fetch = variant.fetch;
                            found = true;
                            break;
                        }
                    }
                }
            }
            if (found) {
                ready_fetch = ReadyFetchSpecHash(fetch, draw.vs_ud);
            }
        }
        stages[i] = AdmittedStage{
            .pgm_hash = verdict.admitted[i].pgm_hash,
            .stage_state = verdict.admitted[i].stage_state,
            .ready_fetch = ready_fetch,
            .sw_stage = verdict.admitted[i].sw_stage,
            .flags = verdict.admitted[i].flags,
            .mrt_mask = verdict.admitted[i].mrt_mask,
            .pad = 0,
        };
    }
    PublishDrawSlot(addr, submit_stamp, inv_epoch, gpu_seq, verdict.required_seq, chunks,
                    verdict.chunk_epoch, std::span<const AdmittedStage>{stages.data(), count},
                    verdict.index.valid ? &verdict.index : nullptr,
                    verdict.oneshot.count != 0 ? &verdict.oneshot : nullptr,
                    verdict.vs_motion_buf);
    mark(BbGnmShadow::kFoldVerdictSlot);
    g_record_draws_admitted.fetch_add(1, std::memory_order_relaxed);
    PublishRecordVerdictDiag(addr, submit_stamp, SlotRefusal::RecordAdmitted);
    return true;
}

bool PublishRecordedAdmission(const BbResources::RecordedDrawState& draw, u64 guest_draw_addr,
                              u64 submit_stamp) noexcept {
    if (!RecordAdmissionActive()) {
        return false;
    }
    return PublishAdmissionForDraw(draw, guest_draw_addr, submit_stamp);
}

bool BeginDrawOnDemand(const Gcn::Regs& regs, u64 guest_draw_addr, u64 submit_stamp,
                       u64 dcb_lo, u64 dcb_hi, u64 ib_lo, u64 ib_hi) noexcept {
    if (!Wanted() || guest_draw_addr == 0) {
        return false;
    }
    BbResources::RecordedDrawState draw{};
    draw.stage_enable = regs.stage_enable.raw;
    draw.ps_pgm = regs.ps_program.Address<u64>();
    std::copy_n(regs.ps_program.user_data.begin(), 16, draw.ps_ud.begin());
    draw.ps_valid = 0xFFFFu;
    draw.ps_lib = 0xFFFFu;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    switch (static_cast<Vgt>(regs.stage_enable.raw)) {
    case Vgt::Vs:
        draw.vs_pgm = regs.vs_program.Address<u64>();
        std::copy_n(regs.vs_program.user_data.begin(), 16, draw.vs_ud.begin());
        draw.vs_valid = 0xFFFFu;
        draw.vs_lib = 0xFFFFu;
        break;
    case Vgt::LsHs:
        draw.vs_pgm = regs.ls_program.Address<u64>();
        std::copy_n(regs.ls_program.user_data.begin(), 16, draw.vs_ud.begin());
        draw.vs_valid = 0xFFFFu;
        draw.vs_lib = 0xFFFFu;
        draw.aux_pgm[0] = regs.hs_program.Address<u64>();
        std::copy_n(regs.hs_program.user_data.begin(), 16, draw.aux_ud[0].begin());
        draw.aux_valid[0] = 0xFFFFu;
        draw.aux_lib[0] = 0xFFFFu;
        draw.aux_pgm[1] = regs.vs_program.Address<u64>();
        std::copy_n(regs.vs_program.user_data.begin(), 16, draw.aux_ud[1].begin());
        draw.aux_valid[1] = 0xFFFFu;
        draw.aux_lib[1] = 0xFFFFu;
        break;
    case Vgt::EsGs:
        draw.vs_pgm = regs.es_program.Address<u64>();
        std::copy_n(regs.es_program.user_data.begin(), 16, draw.vs_ud.begin());
        draw.vs_valid = 0xFFFFu;
        draw.vs_lib = 0xFFFFu;
        draw.aux_pgm[0] = regs.gs_program.Address<u64>();
        std::copy_n(regs.gs_program.user_data.begin(), 16, draw.aux_ud[0].begin());
        draw.aux_valid[0] = 0xFFFFu;
        draw.aux_lib[0] = 0xFFFFu;
        break;
    default:
        draw.stage_enable_known = false;
        break;
    }
    draw.dcb_lo = dcb_lo;
    draw.dcb_hi = dcb_hi;
    draw.ib_lo = ib_lo;
    draw.ib_hi = ib_hi;
    (void)PublishAdmissionForDraw(draw, guest_draw_addr, submit_stamp);
    return BeginDraw(guest_draw_addr, submit_stamp);
}

void NoteFoldedSubmission(bool captured, bool workers, const BbGnmShadow::FoldContext& mirror,
                          const u32* words, std::size_t dword_count, u64 guest_dcb,
                          u64 submit_stamp) noexcept {
    if (!RecordAdmissionActive()) {
        return;
    }
    // BB_V2_READY_ADMIT_WORKERS: the submission's record note and its done signal are the
    // pool's (it settles them in order); the fold still owns the mirror and the fallback scan.
    // `workers` is the fold's answer (AdmitWorkersOn also refuses the pool when a pass sink is
    // installed), so the synchronous fold in that combination still signals its own done.
    if (captured) {
        if (!workers) {
            // With the pool the submission's capture is the note's settle (CountSettledSubmission):
            // `captured` here is only the fold's completeness, not the record's answer.
            g_record_captured_submissions.fetch_add(1, std::memory_order_relaxed);
        }
        std::scoped_lock lock{g_sub_mutex};
        NoteFoldContext(mirror);
        // BB_V2_READY_STITCH_OVERLAP: every draw's decision was published before this point; a
        // decode that overlapped this submission may look up its slots now.
        if (!workers) {
            NoteOverlapSubmissionDone(submit_stamp);
        }
        return;
    }
    // The fold could not publish a record for every draw it admitted (a refused publish, a
    // partial walk): the submission's slots come from the scan, which starts from the mirror the
    // previous submission left. It runs here, on the fold thread, before the command processor
    // waits for this submission and decodes it.
    if (!workers) {
        // Once per submission: the pool's settle counts this one (CountSettledSubmission).
        g_record_uncaptured_submissions.fetch_add(1, std::memory_order_relaxed);
    }
    if (words == nullptr || dword_count == 0) {
        if (!workers) {
            NoteOverlapSubmissionDone(submit_stamp);
        }
        return;
    }
    g_scan_fallback.fetch_add(1, std::memory_order_relaxed);
    g_scan_mode.store(int(BbGnmReadyQueue::Mode::Off), std::memory_order_release);
    std::scoped_lock lock{g_sub_mutex};
    if (!ScanBuffer(g_mirror, words, dword_count, guest_dcb, 0, submit_stamp, nullptr)) {
        ClearMirror(g_mirror);
    }
    // Only now: a draw of this submission that waits sees the fallback scan's slots, as it did
    // before the overlap mode. The scanned stamps are rare (the measurement counts 0).
    if (!workers) {
        NoteOverlapSubmissionDone(submit_stamp);
    }
}

void CountSettledSubmission(bool captured) noexcept {
    if (!RecordAdmissionActive()) {
        return;
    }
    if (captured) {
        g_record_captured_submissions.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_record_uncaptured_submissions.fetch_add(1, std::memory_order_relaxed);
    }
}

void ObserveSubmission(const u32* dwords, std::size_t dword_count, u64 guest_dcb,
                       u64 submit_stamp, std::shared_ptr<const void> keepalive) noexcept {
    if (!Wanted() || dwords == nullptr || dword_count == 0 ||
        BinePs4::GameVk()->on_demand_admit_enabled() != 0) {
        return;
    }
    g_submissions.fetch_add(1, std::memory_order_relaxed);
    if (RecordAdmissionActive()) {
        // BB_V2_READY_ADMIT_RECORD=1 + BB_V2_READY_SCAN_OFF_CAPTURED=1: the fold publishes this
        // submission's admission from the record (gpu/shim/gnm_fold_record.h). Walking the words
        // here would duplicate that verdict and arm nothing the fold does not arm, so the scan is
        // skipped for captured submissions; ObserveSubmission just keeps BeginDraw from waiting on
        // a job that was never queued.
        g_scan_skipped.fetch_add(1, std::memory_order_relaxed);
        g_scan_mode.store(int(BbGnmReadyQueue::Mode::Off), std::memory_order_release);
        return;
    }
    const BbGnmReadyQueue::Mode mode = EffectiveScanMode(BbGnmReadyQueue::Wanted());
    // BeginDraw reads this instead of asking the env: in the TRAP_TABLES fallback the submission
    // was scanned synchronously and its slots are already published, so there is no stamp to wait
    // for (the earlier look at the env made every draw wait on a job that was never queued).
    g_scan_mode.store(int(mode), std::memory_order_release);
    if (mode == BbGnmReadyQueue::Mode::Off) {
        std::scoped_lock lock{g_sub_mutex};
        if (!ScanBuffer(g_mirror, dwords, dword_count, guest_dcb, 0, submit_stamp, nullptr)) {
            ClearMirror(g_mirror);
        }
        return;
    }
    auto task = std::make_shared<ScanTask>();
    task->dwords = dwords;
    task->count = dword_count;
    task->guest_dcb = guest_dcb;
    task->stamp = submit_stamp;
    task->keepalive = std::move(keepalive);
    if (task->keepalive == nullptr) {
        // BB_COPY_GPU_BUFFERS=0: the command processor decodes the guest's buffer directly and
        // the game may reuse it as soon as the submission returns. The async scan needs its own
        // words then; the default configuration already keeps a per-submission copy, which the
        // keepalive above extends to the scan thread without another copy.
        auto owned = std::make_shared<std::vector<u32>>(dwords, dwords + dword_count);
        task->dwords = owned->data();
        task->keepalive = std::move(owned);
    }
    if (mode == BbGnmReadyQueue::Mode::Verify) {
        // The old synchronous scan stays the authoritative one. A second, record-only scan of the
        // same words on the worker starts from the same register mirror and replays the
        // authoritative run's lib-set calls; the submitter waits for it, so the comparison
        // measures the copy's decisions rather than how much later it ran.
        auto sync = std::make_shared<ScanRecord>();
        sync->draws.reserve(256);
        sync->lib_calls.reserve(512);
        task->sync_record = sync;
        task->replay_record = std::make_shared<ScanRecord>();
        task->use_global_mirror = false;
        task->publish = false;
        task->replay = true;
        ScanExecution exec;
        exec.record = sync.get();
        exec.publish = true;
        std::scoped_lock lock{g_sub_mutex};
        task->mirror = g_mirror;
        tls_consume_log = sync.get();
        const bool ok =
            ScanBuffer(g_mirror, task->dwords, dword_count, guest_dcb, 0, submit_stamp, &exec);
        tls_consume_log = nullptr;
        if (!ok) {
            ClearMirror(g_mirror);
        }
    }
    BbGnmReadyQueue::Job job;
    job.stamp = submit_stamp;
    job.run = &RunScanTask;
    job.context = std::move(task);
    BbGnmReadyQueue::Enqueue(std::move(job));
    if (mode == BbGnmReadyQueue::Mode::Verify) {
        // Correctness runs pay for the handoff: the submitter waits for the copy's comparison.
        (void)BbGnmReadyQueue::WaitForStamp(submit_stamp);
    }
}

void FastForwardFromZeroCp(const BbCp::ZeroCp::MirrorSummary& summary,
                           std::span<const u64> lib_tickets, u64 submit_stamp,
                           bool force_mirror_when_record_admit) noexcept {
    if (!Wanted() || !summary.valid || BinePs4::GameVk()->on_demand_admit_enabled() != 0) {
        return;
    }
    g_submissions.fetch_add(1, std::memory_order_relaxed);
    if (RecordAdmissionActive()) {
        g_scan_skipped.fetch_add(1, std::memory_order_relaxed);
        g_scan_mode.store(int(BbGnmReadyQueue::Mode::Off), std::memory_order_release);
        if (force_mirror_when_record_admit) {
            std::scoped_lock lock{g_sub_mutex};
            ApplyZeroCpMirrorSummaryLocked(g_mirror, summary, lib_tickets);
            g_record_mirror_updates.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    const BbGnmReadyQueue::Mode mode = EffectiveScanMode(BbGnmReadyQueue::Wanted());
    g_scan_mode.store(int(mode), std::memory_order_release);
    g_scan_skipped.fetch_add(1, std::memory_order_relaxed);
    if (mode == BbGnmReadyQueue::Mode::Off) {
        std::scoped_lock lock{g_sub_mutex};
        ApplyZeroCpMirrorSummaryLocked(g_mirror, summary, lib_tickets);
        return;
    }
    // `Mode::Async`: serialize the O(delta) mirror update + `ConsumeLibSetReg` behind any earlier
    // queued `ScanTask` and advance `BbGnmReadyQueue`'s completed stamp to `submit_stamp` with
    // zero DCB copy or PM4 decode!
    auto task = std::make_shared<FastForwardMirrorTask>();
    task->summary = summary;
    task->lib_tickets.assign(lib_tickets.begin(), lib_tickets.end());
    BbGnmReadyQueue::Job job;
    job.stamp = submit_stamp;
    job.run = &RunFastForwardMirrorTask;
    job.context = std::move(task);
    BbGnmReadyQueue::Enqueue(std::move(job));
}

bool BeginDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept {
    // BB_V2_READY_TRACE_UNADMITTED: the refusal is thread-local and only read by the census when
    // the flag is on, so the writes below are behind this cached check (off: no TLS write).
    const bool trace_slot = TraceSlotWanted();
    tls_slot = nullptr;
    tls_seq = 0;
    tls_req_seq = 0;
    tls_slot_index = 0;
    if (trace_slot) {
        tls_slot_refusal = SlotRefusal::None;
    }
    if (!Wanted() || guest_draw_addr == 0) {
        return false;
    }
    const u64 addr = guest_draw_addr & kAddressMask;
    g_draws_seen.fetch_add(1, std::memory_order_relaxed);

    // BB_V2_READY_SCAN_ASYNC: the submission's scan may still be on its worker. The wait is by
    // submission number, on stage A (the draw pipe's decode thread), never on the game's
    // GXRenderThread; in verify mode, and in the TRAP_TABLES fallback to the synchronous scan,
    // the scan already published the slots and queued no stamp.
    if (g_scan_mode.load(std::memory_order_acquire) == int(BbGnmReadyQueue::Mode::Async) &&
        !BbGnmReadyQueue::WaitForStamp(submit_stamp)) {
        g_draws_rejected_no_slot.fetch_add(1, std::memory_order_relaxed);
        if (trace_slot) {
            tls_slot_refusal = SlotRefusal::NoSlot;
        }
        return false;
    }

    // BB_V2_READY_STITCH_OVERLAP: the submission's fold may still be stitching it. Wait for this
    // draw's own decision (published per draw, not per submission), bounded; the lookup above the
    // wait is the common case once the fold is ahead.
    const bool overlap_pending = OverlapPendingForStamp(submit_stamp);
    u64 seq = 0;
    bool mismatch = false;
    const DrawSlot* slot = LookupSlot(addr, submit_stamp, &seq, &mismatch);
    if (overlap_pending && (slot == nullptr || CheckSlotStillAdmissible(*slot, seq) != SlotRefusal::None)) {
        (void)WaitOverlapDraw(addr, submit_stamp);
        seq = 0;
        mismatch = false;
        slot = LookupSlot(addr, submit_stamp, &seq, &mismatch);
    }
    if (slot == nullptr) {
        if (overlap_pending) {
            NoteOverlapPlain();
        }
        if (mismatch) {
            g_draws_rejected_mismatch.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_draws_rejected_no_slot.fetch_add(1, std::memory_order_relaxed);
        }
        if (trace_slot) {
            tls_slot_refusal = mismatch ? SlotRefusal::StampMismatch : SlotRefusal::NoSlot;
            // The fold's own answer for this draw names the refusal when the slot never existed.
            // Only the record-admission mode writes that ring; in =shadow it holds the scan's
            // DrawDecisionReason values, whose 10/11 alias RecordHooks/RecordSeq.
            if (RecordAdmissionActive()) {
                const SlotRefusal recorded = PublishedRecordVerdictDiag(addr, submit_stamp);
                if (recorded != SlotRefusal::RecordNoVerdict) {
                    tls_slot_refusal = recorded;
                }
            }
        }
        return false;
    }

    const SlotRefusal stale = CheckSlotStillAdmissible(*slot, seq);
    if (stale != SlotRefusal::None) {
        if (overlap_pending) {
            NoteOverlapPlain();
        }
        g_draws_rejected_unready.fetch_add(1, std::memory_order_relaxed);
        if (trace_slot) {
            tls_slot_refusal = stale;
        }
        return false;
    }

    tls_slot = slot;
    tls_seq = seq;
    tls_req_seq = slot->required_seq;
    tls_slot_index = static_cast<u32>(slot - g_slots);
    g_draws_admitted.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ProbeDrawAdmission(u64 guest_draw_addr, u64 submit_stamp) noexcept {
    if (!Wanted() || guest_draw_addr == 0) {
        return false;
    }
    u64 seq = 0;
    bool mismatch = false;
    const DrawSlot* const slot =
        LookupSlot(guest_draw_addr & kAddressMask, submit_stamp, &seq, &mismatch);
    return slot != nullptr && CheckSlotStillAdmissible(*slot, seq) == SlotRefusal::None;
}

bool HasPublishedDraw(u64 guest_draw_addr, u64 submit_stamp) noexcept {
    if (!Wanted() || guest_draw_addr == 0) {
        return false;
    }
    u64 seq = 0;
    bool mismatch = false;
    return LookupSlot(guest_draw_addr & kAddressMask, submit_stamp, &seq, &mismatch) != nullptr;
}

bool CaptureKeyWanted() noexcept {
    return CaptureKeyOnce();
}

bool PublishedDrawStages(u64 guest_draw_addr, u64 submit_stamp,
                         std::span<AdmittedStageInfo> out, u32& count,
                         BbResources::VsMotionBuf* vs_motion_buf) noexcept {
    count = 0;
    if (vs_motion_buf != nullptr) {
        *vs_motion_buf = BbResources::VsMotionBuf::Unknown;
    }
    if (!Wanted() || guest_draw_addr == 0) {
        return false;
    }
    u64 seq = 0;
    bool mismatch = false;
    const DrawSlot* const slot =
        LookupSlot(guest_draw_addr & kAddressMask, submit_stamp, &seq, &mismatch);
    if (slot == nullptr) {
        return false;
    }
    const u32 n = std::min<u32>(slot->admitted_count, kMaxAdmittedPerDraw);
    u32 copied = 0;
    for (u32 i = 0; i < n && copied < out.size(); ++i) {
        const AdmittedStage& stage = slot->admitted[i];
        out[copied++] = AdmittedStageInfo{
            .pgm_hash = stage.pgm_hash,
            .stage_state = stage.stage_state,
            .ready_fetch = stage.ready_fetch,
            .sw_stage = stage.sw_stage,
            .flags = stage.flags,
            .mrt_mask = stage.mrt_mask,
        };
    }
    const BbResources::VsMotionBuf motion_buf = slot->vs_motion_buf;
    // The seqlock: a slot reused while it was read is not this draw's record.
    if (slot->seq.load(std::memory_order_acquire) != seq) {
        return false;
    }
    count = copied;
    if (vs_motion_buf != nullptr) {
        *vs_motion_buf = motion_buf;
    }
    return true;
}

VertexSharpState ReadVertexSharpsForRecord(const BbGnmShadow::PassDraw& draw,
                                           std::span<Gcn::Buffer> out, u32& count) noexcept {
    count = 0;
    if (draw.packet == 0 || draw.vs_pgm == 0) {
        return VertexSharpState::kMissing;
    }
    std::array<AdmittedStageInfo, kMaxAdmittedPerDraw> stages{};
    u32 stage_count = 0;
    if (!PublishedDrawStages(draw.packet, draw.stamp, stages, stage_count)) {
        return VertexSharpState::kMissing;
    }
    const AdmittedStageInfo* vertex = nullptr;
    for (u32 i = 0; i < stage_count; ++i) {
        if (stages[i].sw_stage != u32(Shader::SwStage::Vertex)) {
            continue;
        }
        // The record takes the pulled variant when the admission names both (ReadyKeyShadow).
        if ((stages[i].flags & kStageVertexPulled) != 0) {
            return VertexSharpState::kPulled;
        }
        vertex = &stages[i];
    }
    if (vertex == nullptr) {
        return VertexSharpState::kMissing;
    }
    FetchSpecDesc fetch{};
    u32 variant_flags = 0;
    // The L1 hit takes the published variant's immutable (pgm_hash, stage_state) answer without
    // g_publish_mutex: the producer walks the submission's draws in order and consecutive draws
    // share programs, so the lock is paid per program change, not per draw (S8a: the streaming
    // pool publishes admissions on the same lock).
    const u64 generation = g_publish_generation.load(std::memory_order_acquire);
    bool cached = false;
    for (const FetchSpecL1Entry& entry : tls_fetch_spec_l1) {
        if (entry.generation == generation && entry.vs_pgm == (draw.vs_pgm & kAddressMask) &&
            entry.pgm_hash == vertex->pgm_hash && entry.stage_state == vertex->stage_state) {
            fetch = entry.fetch;
            variant_flags = entry.flags;
            cached = true;
            break;
        }
    }
    if (!cached) {
        const u64 store_generation = g_publish_generation.load(std::memory_order_acquire);
        std::scoped_lock lock{g_publish_mutex};
        const auto it = g_published_stages.find(
            StageKey{draw.vs_pgm & kAddressMask, u32(Shader::SwStage::Vertex)});
        if (it == g_published_stages.end()) {
            return VertexSharpState::kMissing;
        }
        const PublishedVariant* variant = nullptr;
        for (const PublishedVariant& v : it->second) {
            if (v.pgm_hash == vertex->pgm_hash && v.stage_state == vertex->stage_state) {
                variant = &v;
                break;
            }
        }
        if (variant == nullptr) {
            return VertexSharpState::kMissing;
        }
        fetch = variant->fetch;
        variant_flags = variant->flags;
        // Round-robin: the key is what a hit compares, the slot choice only picks the victim.
        FetchSpecL1Entry& slot = tls_fetch_spec_l1[tls_fetch_spec_clock % kFetchSpecL1];
        ++tls_fetch_spec_clock;
        slot.generation = store_generation;
        slot.vs_pgm = draw.vs_pgm & kAddressMask;
        slot.pgm_hash = vertex->pgm_hash;
        slot.stage_state = vertex->stage_state;
        slot.flags = variant->flags;
        slot.fetch = variant->fetch;
    }
    if ((variant_flags & kStageVertexPulled) != 0) {
        return VertexSharpState::kPulled;
    }
    const u32 total = std::min<u32>(fetch.count, u32(fetch.attributes.size()));
    if (total > out.size() || total > kUserDataDwords) {
        return VertexSharpState::kMissing; // never a partial snapshot the replay would misread
    }
    if (total == 0) {
        return VertexSharpState::kReady; // nothing to bind
    }
    for (u32 i = 0; i < total; ++i) {
        const FetchAttrDesc& a = fetch.attributes[i];
        Gcn::Buffer sharp{};
        if (a.inline_ud) {
            if (u64(a.dword_offset) + sizeof(sharp) / sizeof(u32) > kUserDataDwords) {
                return VertexSharpState::kMissing;
            }
            const u16 words = u16(0xFu << a.dword_offset);
            if ((draw.vs_ud_valid & words) != words) {
                return VertexSharpState::kMissing;
            }
            std::memcpy(&sharp, draw.vs_ud.data() + a.dword_offset, sizeof(sharp));
        } else {
            if (u64(a.sgpr_base) + 1 >= kUserDataDwords) {
                return VertexSharpState::kMissing;
            }
            const u16 words = u16((1u << a.sgpr_base) | (1u << (a.sgpr_base + 1)));
            if ((draw.vs_ud_valid & words) != words) {
                return VertexSharpState::kMissing;
            }
            const u64 table = (u64(draw.vs_ud[a.sgpr_base]) |
                               (u64(draw.vs_ud[a.sgpr_base + 1]) << 32)) & kAddressMask;
            if (table != 0) {
                const u64 at = table + u64(a.dword_offset) * sizeof(u32);
                if (at < table ||
                    BinePs4::Host::ClampRange(uintptr_t(at), sizeof(sharp)) != sizeof(sharp) ||
                    !Guarded([&] {
                        std::memcpy(&sharp, reinterpret_cast<const void*>(at), sizeof(sharp));
                    })) {
                    return VertexSharpState::kMissing;
                }
            }
            // A null table supplies an empty descriptor, as Shader::Info::ReadUdReg does.
        }
        sharp.base_address += a.inst_offset;
        if (a.data_format != 0) {
            sharp.data_format = a.data_format;
            sharp.num_format = a.num_format;
        }
        out[i] = sharp;
    }
    // The admission hashed these V#s at the submission. A different hash means the game rewrote
    // the SRT in the meantime: the replay must not bind bytes this draw never used.
    if (vertex->ready_fetch == 0 ||
        ReadyFetchSpecSharpHash(fetch, out.first(total)) != vertex->ready_fetch) {
        return VertexSharpState::kMissing;
    }
    count = total;
    return VertexSharpState::kReady;
}

bool CurrentIndexBlock(BineReadyIndexBlock& out) noexcept {
    out = BineReadyIndexBlock{};
    if (!HasAdmittedDraw()) {
        return false;
    }
    const DrawSlot* const slot = tls_slot;
    const BineReadyIndexBlock block = slot->index;
    // The seqlock: a slot reused while it was read is not this draw's block.
    if (slot->seq.load(std::memory_order_acquire) != tls_seq) {
        return false;
    }
    out = block;
    return block.valid != 0;
}

void PublishPairReady(bool ready) noexcept {
    if (!HasAdmittedDraw()) {
        return;
    }
    // The slot is published as const to the draw path; this write is the diagnostic answer for
    // this very draw, under the same thread-local slot and seqlock.
    DrawSlot* const slot = const_cast<DrawSlot*>(tls_slot);
    if (slot->seq.load(std::memory_order_acquire) != tls_seq) {
        return;
    }
    slot->pair_ready.store(ready ? 1u : 2u, std::memory_order_release);
}

bool PublishedPairReady(u64 guest_draw_addr, u64 submit_stamp, bool& ready) noexcept {
    ready = false;
    if (!Wanted() || guest_draw_addr == 0) {
        return false;
    }
    u64 seq = 0;
    bool mismatch = false;
    const DrawSlot* const slot =
        LookupSlot(guest_draw_addr & kAddressMask, submit_stamp, &seq, &mismatch);
    if (slot == nullptr) {
        return false;
    }
    const u32 value = slot->pair_ready.load(std::memory_order_acquire);
    if (slot->seq.load(std::memory_order_acquire) != seq) {
        return false;
    }
    if (value != 1 && value != 2) {
        return false;
    }
    ready = value == 1;
    return true;
}

bool PublishedDrawDecision(u64 guest_draw_addr, u64 submit_stamp, DrawDecisionInfo& out) noexcept {
    out = DrawDecisionInfo{};
    if (!AdmitRecordWanted() || guest_draw_addr == 0) {
        return false;
    }
    const u64 addr = guest_draw_addr & kAddressMask;
    const u32 packed = g_decision_index[IndexHash(addr)].load(std::memory_order_acquire);
    if (packed == 0) {
        return false;
    }
    const DrawDecisionSlot& slot = g_decisions[packed - 1];
    const u64 seq = slot.seq.load(std::memory_order_acquire);
    if ((seq & 1u) != 0) {
        return false;
    }
    // Read the payload between the two sequence loads; the writer may reuse this slot.
    const u64 cmdptr = slot.cmdptr;
    const u64 stamp = slot.stamp;
    const u8 reason = slot.reason;
    const u8 admitted_count = slot.admitted_count;
    const u64 digest = slot.stage_digest;
    const bool seq_rejected = slot.seq_rejected;
    const u64 tsc = slot.tsc;
    if (slot.seq.load(std::memory_order_acquire) != seq || cmdptr != addr) {
        return false;
    }
    if (submit_stamp != 0 && stamp != submit_stamp) {
        return false;
    }
    out.reason = static_cast<DrawDecisionReason>(reason);
    out.admitted_count = admitted_count;
    out.stage_digest = digest;
    out.seq_rejected = seq_rejected;
    out.tsc = tsc;
    return true;
}

void EndDraw() noexcept {
    tls_slot = nullptr;
    tls_seq = 0;
    tls_req_seq = 0;
    tls_slot_index = 0;
}

bool HasAdmittedDraw() noexcept {
    return tls_slot != nullptr && tls_slot->seq.load(std::memory_order_acquire) == tls_seq;
}

u64 CurrentRequiredSeq() noexcept {
    return HasAdmittedDraw() ? tls_req_seq : 0;
}

bool ReadSlotForRecord(u64 guest_draw_addr, u64 submit_stamp, u64& req_seq,
                       BineReadyIndexBlock& out) noexcept {
    req_seq = 0;
    out = BineReadyIndexBlock{};
    if (!Wanted() || guest_draw_addr == 0) {
        return false;
    }
    u64 seq = 0;
    bool mismatch = false;
    const DrawSlot* const slot =
        LookupSlot(guest_draw_addr & kAddressMask, submit_stamp, &seq, &mismatch);
    if (slot == nullptr) {
        return false;
    }
    const u64 required = slot->required_seq;
    const BineReadyIndexBlock block = slot->index;
    // The seqlock: a slot reused while it was read is not this draw's record.
    if (slot->seq.load(std::memory_order_acquire) != seq) {
        return false;
    }
    req_seq = required;
    out = block;
    return true;
}

bool IsStageAdmitted(u32 sw_stage, u64 pgm_hash, u64 stage_state) noexcept {
    if (!HasAdmittedDraw()) {
        return false;
    }
    const DrawSlot* const slot = tls_slot;
    const u32 count = slot->admitted_count;
    bool matched = false;
    for (u32 i = 0; i < count && i < kMaxAdmittedPerDraw; ++i) {
        const auto& entry = slot->admitted[i];
        if (entry.sw_stage == sw_stage && entry.pgm_hash == pgm_hash &&
            entry.stage_state == stage_state) {
            matched = true;
            break;
        }
    }
    if (slot->seq.load(std::memory_order_acquire) != tls_seq) {
        return false;
    }
    if (!matched) {
        g_draws_rejected_stage.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

bool ProbeStageAdmitted(u32 sw_stage, u64 pgm_hash, u64 stage_state) noexcept {
    if (!HasAdmittedDraw()) {
        return false;
    }
    const DrawSlot* const slot = tls_slot;
    const u32 count = slot->admitted_count;
    bool matched = false;
    for (u32 i = 0; i < count && i < kMaxAdmittedPerDraw; ++i) {
        const auto& entry = slot->admitted[i];
        if (entry.sw_stage == sw_stage && entry.pgm_hash == pgm_hash &&
            entry.stage_state == stage_state) {
            matched = true;
            break;
        }
    }
    if (slot->seq.load(std::memory_order_acquire) != tls_seq) {
        return false;
    }
    return matched;
}

u64 AdmittedSlotSeq() noexcept {
    if (!HasAdmittedDraw()) {
        return 0;
    }
    // The seqlock value alone names a publication, not the slot: every ring slot starts at 0 and
    // its first publication gives the same 2, so two different slots would collide and the
    // upgrade memo would skip one of them. The index names the slot (BeginDraw and the test
    // hook keep it), the seqlock value names the publication in it; kRingSlots is 2^15, so the
    // low 16 bits never overflow into the value.
    return (tls_seq << 16) | u64(tls_slot_index);
}

Summary GetSummary() noexcept {
    const BbGnmReadyQueue::Stats queue = BbGnmReadyQueue::GetStats();
    u64 lib_set_regs = g_lib_set_regs.load(std::memory_order_relaxed);
    const u32 ticket_bound = g_lib_ticket_slot_bound.load(std::memory_order_acquire);
    for (u32 i = 0; i < ticket_bound; ++i) {
        if (const LibTicketThreadSlot* slot =
                g_lib_ticket_pool[i].load(std::memory_order_acquire)) {
            lib_set_regs += slot->producer_calls.load(std::memory_order_relaxed);
        }
    }
    return Summary{
        .submissions = g_submissions.load(std::memory_order_relaxed),
        .draws_seen = g_draws_seen.load(std::memory_order_relaxed),
        .draws_admitted = g_draws_admitted.load(std::memory_order_relaxed),
        .draws_rejected_no_slot = g_draws_rejected_no_slot.load(std::memory_order_relaxed),
        .draws_rejected_mismatch = g_draws_rejected_mismatch.load(std::memory_order_relaxed),
        .draws_rejected_stage = g_draws_rejected_stage.load(std::memory_order_relaxed),
        .draws_rejected_unready = g_draws_rejected_unready.load(std::memory_order_relaxed),
        .lib_set_regs = lib_set_regs,
        .rollover_set_regs = g_rollover_set_regs.load(std::memory_order_relaxed),
        .cp_draws_admitted = g_cp_draws_admitted.load(std::memory_order_relaxed),
        .cp_draws_rejected_ce = g_cp_draws_rejected_ce.load(std::memory_order_relaxed),
        .cp_draws_rejected_hooks = g_cp_draws_rejected_hooks.load(std::memory_order_relaxed),
        .cp_draws_rejected_prov = g_cp_draws_rejected_prov.load(std::memory_order_relaxed),
        .cp_draws_rejected_resolve = g_cp_draws_rejected_resolve.load(std::memory_order_relaxed),
        .cp_draws_rejected_register = g_cp_draws_rejected_register.load(std::memory_order_relaxed),
        .cp_draws_rejected_seq = g_cp_draws_rejected_seq.load(std::memory_order_relaxed),
        .cp_draws_rejected_untrapped =
            g_cp_draws_rejected_untrapped.load(std::memory_order_relaxed),
        .images_preregistered = g_images_preregistered.load(std::memory_order_relaxed),
        .samplers_preregistered = g_samplers_preregistered.load(std::memory_order_relaxed),
        .stages_published = g_stages_published.load(std::memory_order_relaxed),
        .scan_jobs = queue.jobs,
        .scan_waits = queue.waits,
        .scan_wait_cycles = queue.wait_cycles,
        .scan_backpressure = queue.backpressure,
        .verify_checks = g_verify_checks.load(std::memory_order_relaxed),
        .verify_mismatch = g_verify_mismatch.load(std::memory_order_relaxed),
        .verify_state_diff = g_verify_state_diff.load(std::memory_order_relaxed),
        .verify_unsafe = g_verify_unsafe.load(std::memory_order_relaxed),
        .verify_conservative = g_verify_conservative.load(std::memory_order_relaxed),
        .scan_skipped = g_scan_skipped.load(std::memory_order_relaxed),
        .scan_fallback = g_scan_fallback.load(std::memory_order_relaxed),
        .record_draws_admitted = g_record_draws_admitted.load(std::memory_order_relaxed),
        .record_draws_refused = g_record_draws_refused.load(std::memory_order_relaxed),
        .record_refused_hooks = g_record_refused_hooks.load(std::memory_order_relaxed),
        .record_refused_seq = g_record_refused_seq.load(std::memory_order_relaxed),
        .record_refused_untrapped = g_record_refused_untrapped.load(std::memory_order_relaxed),
        .record_refused_ce = g_record_refused_ce.load(std::memory_order_relaxed),
        .record_refused_resolve = g_record_refused_resolve.load(std::memory_order_relaxed),
        .record_refused_register = g_record_refused_register.load(std::memory_order_relaxed),
        .record_refused_prov = g_record_refused_prov.load(std::memory_order_relaxed),
        .record_refused_nostage = g_record_refused_nostage.load(std::memory_order_relaxed),
        .record_refused_nocandidate =
            g_record_refused_nocandidate.load(std::memory_order_relaxed),
        .record_captured_submissions =
            g_record_captured_submissions.load(std::memory_order_relaxed),
        .record_uncaptured_submissions =
            g_record_uncaptured_submissions.load(std::memory_order_relaxed),
        .record_mirror_updates = g_record_mirror_updates.load(std::memory_order_relaxed),
        .cb_arena_hits = BbGnmAdmitContracts::CbArenaHits(),
        .cb_arena_outside = BbGnmAdmitContracts::CbArenaOutside(),
        .ccb_dumps_noted = BbGnmAdmitContracts::CcbDumpsNoted(),
        .ccb_walks_incomplete = BbGnmAdmitContracts::CcbWalksIncomplete(),
        .prewarm_image_hits = BbGnmAdmitContracts::PrewarmImageHits(),
        .prewarm_sampler_hits = BbGnmAdmitContracts::PrewarmSamplerHits(),
        .sharp_hooks_mask = g_sharp_hooks_mask.load(std::memory_order_relaxed),
    };
}

void Report() noexcept {
    if (!Wanted() && g_submissions.load(std::memory_order_relaxed) == 0) {
        return;
    }
    const Summary s = GetSummary();
    std::printf(
        "BbGnmReady: hooks=0x%x subs=%llu lib_sets=%llu rollover=%llu stages=%llu "
        "cp_admit=%llu cp_rej(ce=%llu hooks=%llu prov=%llu res=%llu reg=%llu seq=%llu untrap=%llu) "
        "prereg(img=%llu smp=%llu) draws=%llu admit=%llu rej(slot=%llu mis=%llu stg=%llu unr=%llu)\n",
        s.sharp_hooks_mask, static_cast<unsigned long long>(s.submissions),
        static_cast<unsigned long long>(s.lib_set_regs),
        static_cast<unsigned long long>(s.rollover_set_regs),
        static_cast<unsigned long long>(s.stages_published),
        static_cast<unsigned long long>(s.cp_draws_admitted),
        static_cast<unsigned long long>(s.cp_draws_rejected_ce),
        static_cast<unsigned long long>(s.cp_draws_rejected_hooks),
        static_cast<unsigned long long>(s.cp_draws_rejected_prov),
        static_cast<unsigned long long>(s.cp_draws_rejected_resolve),
        static_cast<unsigned long long>(s.cp_draws_rejected_register),
        static_cast<unsigned long long>(s.cp_draws_rejected_seq),
        static_cast<unsigned long long>(s.cp_draws_rejected_untrapped),
        static_cast<unsigned long long>(s.images_preregistered),
        static_cast<unsigned long long>(s.samplers_preregistered),
        static_cast<unsigned long long>(s.draws_seen),
        static_cast<unsigned long long>(s.draws_admitted),
        static_cast<unsigned long long>(s.draws_rejected_no_slot),
        static_cast<unsigned long long>(s.draws_rejected_mismatch),
        static_cast<unsigned long long>(s.draws_rejected_stage),
        static_cast<unsigned long long>(s.draws_rejected_unready));
    if (CaptureKeyOnce()) {
        // BB_GNM_READY_CAPTURE_KEY: the stages the admission record can name, and the ones the
        // pipeline key compares. A vertex stage missing here is the record's coverage hole.
        std::printf("BbGnmReady stages: draws with vs header %llu, ps header %llu; candidates vs "
                    "%llu, ps %llu; admitted draws vs %llu, ps %llu\n",
                    static_cast<unsigned long long>(
                        g_cp_have_vs_header.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(
                        g_cp_have_ps_header.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(
                        g_cp_vs_candidates.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(
                        g_cp_ps_candidates.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(
                        g_cp_admitted_vs.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(
                        g_cp_admitted_ps.load(std::memory_order_relaxed)));
    }
    if (BbGnmReadyQueue::Wanted() != BbGnmReadyQueue::Mode::Off) {
        std::printf("BbGnmReady scan: jobs=%llu waits=%llu wait_cycles=%llu backpressure=%llu "
                    "verify(checks=%llu mismatch=%llu state=%llu unsafe=%llu conservative=%llu)\n",
                    static_cast<unsigned long long>(s.scan_jobs),
                    static_cast<unsigned long long>(s.scan_waits),
                    static_cast<unsigned long long>(s.scan_wait_cycles),
                    static_cast<unsigned long long>(s.scan_backpressure),
                    static_cast<unsigned long long>(s.verify_checks),
                    static_cast<unsigned long long>(s.verify_mismatch),
                    static_cast<unsigned long long>(s.verify_state_diff),
                    static_cast<unsigned long long>(s.verify_unsafe),
                    static_cast<unsigned long long>(s.verify_conservative));
    }
    if (RecordAdmissionActive()) {
        // BB_V2_READY_SCAN_OFF_CAPTURED: the scan's own work is zero for captured submissions;
        // the verdicts and the mirror come from the fold.
        std::printf(
            "BbGnmReady record: scan off, submissions skipped %llu (captured %llu, uncaptured "
            "%llu, fallback scans %llu); record draws admitted %llu refused %llu "
            "(hooks %llu seq %llu untrapped %llu ce %llu resolve %llu register %llu prov %llu "
            "no-stage %llu no-candidate %llu); mirror updates %llu\n",
            static_cast<unsigned long long>(s.scan_skipped),
            static_cast<unsigned long long>(s.record_captured_submissions),
            static_cast<unsigned long long>(s.record_uncaptured_submissions),
            static_cast<unsigned long long>(s.scan_fallback),
            static_cast<unsigned long long>(s.record_draws_admitted),
            static_cast<unsigned long long>(s.record_draws_refused),
            static_cast<unsigned long long>(s.record_refused_hooks),
            static_cast<unsigned long long>(s.record_refused_seq),
            static_cast<unsigned long long>(s.record_refused_untrapped),
            static_cast<unsigned long long>(s.record_refused_ce),
            static_cast<unsigned long long>(s.record_refused_resolve),
            static_cast<unsigned long long>(s.record_refused_register),
            static_cast<unsigned long long>(s.record_refused_prov),
            static_cast<unsigned long long>(s.record_refused_nostage),
            static_cast<unsigned long long>(s.record_refused_nocandidate),
            static_cast<unsigned long long>(s.record_mirror_updates));
    }
    if (BbGnmAdmitContracts::Enabled() || s.cb_arena_hits != 0 || s.cb_arena_outside != 0) {
        std::printf(
            "BbGnmReady contracts: cb_arena_hits=%llu cb_arena_Outside=%llu "
            "ccb(dumps_noted=%llu walks_incomplete=%llu) prewarm(img=%llu smp=%llu)\n",
            static_cast<unsigned long long>(s.cb_arena_hits),
            static_cast<unsigned long long>(s.cb_arena_outside),
            static_cast<unsigned long long>(s.ccb_dumps_noted),
            static_cast<unsigned long long>(s.ccb_walks_incomplete),
            static_cast<unsigned long long>(s.prewarm_image_hits),
            static_cast<unsigned long long>(s.prewarm_sampler_hits));
    }
    BinePs4::Ready()->census_report();
    BinePs4::Ready()->traps_report();
    Vulkan::V2ReadyHookTraps::Report();
    ReportOverlap();
}

void SetAdmittedStagesForTest(std::span<const AdmittedStageInfo> stages, u32 slot_index,
                              BbResources::VsMotionBuf vs_motion_buf) noexcept {
    // Two slots so a test can tell the slot identity from the seqlock value: both publish the
    // same seq and only the index differs (AdmittedSlotSeq names the slot too).
    static thread_local DrawSlot slots[2];
    DrawSlot& slot = slots[slot_index & 1u];
    slot.seq.store(1, std::memory_order_relaxed);
    slot.cmdptr = 0;
    slot.stamp = 0;
    slot.invalidation_epoch = 0;
    slot.gpu_write_seq = 0;
    slot.required_seq = 0;
    slot.chunk_epoch = 0;
    slot.chunk_count = 0;
    slot.index = {};
    slot.vs_motion_buf = vs_motion_buf;
    const u32 count = static_cast<u32>(std::min<std::size_t>(stages.size(), kMaxAdmittedPerDraw));
    slot.admitted_count = count;
    for (u32 i = 0; i < count; ++i) {
        slot.admitted[i] = AdmittedStage{
            .pgm_hash = stages[i].pgm_hash,
            .stage_state = stages[i].stage_state,
            .ready_fetch = stages[i].ready_fetch,
            .sw_stage = stages[i].sw_stage,
            .flags = stages[i].flags,
            .mrt_mask = stages[i].mrt_mask,
        };
    }
    slot.seq.store(2, std::memory_order_release);
    tls_slot = &slot;
    tls_seq = 2;
    tls_slot_index = slot_index & 1u;
}

void PublishDrawStagesForTest(u64 guest_draw_addr, u64 submit_stamp,
                              std::span<const AdmittedStageInfo> stages,
                              BbResources::VsMotionBuf vs_motion_buf) noexcept {
    std::array<AdmittedStage, kMaxAdmittedPerDraw> admitted{};
    const u32 count = static_cast<u32>(std::min<std::size_t>(stages.size(), kMaxAdmittedPerDraw));
    for (u32 i = 0; i < count; ++i) {
        admitted[i] = AdmittedStage{
            .pgm_hash = stages[i].pgm_hash,
            .stage_state = stages[i].stage_state,
            .ready_fetch = stages[i].ready_fetch,
            .sw_stage = stages[i].sw_stage,
            .flags = stages[i].flags,
            .mrt_mask = stages[i].mrt_mask,
        };
    }
    PublishDrawSlot(guest_draw_addr & kAddressMask, submit_stamp, 0, 0, 0, ChunkList{}, 0,
                    std::span<const AdmittedStage>{admitted.data(), count}, nullptr, nullptr,
                    vs_motion_buf);
}

void ClearAdmittedStagesForTest() noexcept {
    EndDraw();
}

void ResetForTest() noexcept {
    BbGnmReadyQueue::DrainForTest();
    EndDraw();
    {
        std::scoped_lock lock{g_publish_mutex};
        g_published_stages.clear();
        g_precompiled_stages.clear();
        g_publish_generation.fetch_add(1, std::memory_order_release);
        g_last_published = {};
    }
    for (auto& slot : g_decisions) {
        // DrawDecisionSlot holds an atomic sequence word, so it is not assignable.
        slot.seq.store(0, std::memory_order_relaxed);
        slot.cmdptr = 0;
        slot.stamp = 0;
        slot.stage_digest = 0;
        slot.reason = 0;
        slot.admitted_count = 0;
        slot.seq_rejected = false;
    }
    for (auto& index : g_decision_index) {
        index.store(0, std::memory_order_relaxed);
    }
    g_decision_next.store(0, std::memory_order_relaxed);
    g_test_admit_record.store(-1, std::memory_order_release);
    {
        std::scoped_lock lock{g_chosen_mutex};
        g_chosen_stages.clear();
        g_chosen_memo = {};
    }
    {
        std::scoped_lock lock{g_sub_mutex};
        ApplyClearState(g_mirror);
    }
    g_next_slot.store(0, std::memory_order_relaxed);
    for (auto& slot : g_slots) {
        slot.seq.store(0, std::memory_order_relaxed);
        slot.cmdptr = 0;
        slot.stamp = 0;
        slot.invalidation_epoch = 0;
        slot.gpu_write_seq = 0;
        slot.required_seq = 0;
        slot.chunk_epoch = 0;
        slot.chunk_count = 0;
        slot.admitted_count = 0;
        slot.pair_ready.store(0, std::memory_order_relaxed);
    }
    for (auto& idx : g_index) {
        idx.store(0, std::memory_order_relaxed);
    }
    FlushAllLibTicketSlots();
    {
        const u32 ticket_bound = g_lib_ticket_slot_bound.load(std::memory_order_acquire);
        for (u32 i = 0; i < ticket_bound; ++i) {
            if (LibTicketThreadSlot* slot = g_lib_ticket_pool[i].load(std::memory_order_acquire)) {
                slot->producer_calls.store(0, std::memory_order_relaxed);
            }
        }
    }
    for (auto& b : g_lib_regs) {
        for (auto& a : b.addrs) {
            a.store(0, std::memory_order_relaxed);
        }
        b.next_way.store(0, std::memory_order_relaxed);
    }
    g_submissions.store(0);
    g_scan_mode.store(int(BbGnmReadyQueue::Mode::Off));
    g_draws_seen.store(0);
    g_draws_admitted.store(0);
    g_draws_rejected_no_slot.store(0);
    g_draws_rejected_mismatch.store(0);
    g_draws_rejected_stage.store(0);
    g_draws_rejected_unready.store(0);
    g_lib_set_regs.store(0);
    g_rollover_set_regs.store(0);
    g_cp_draws_admitted.store(0);
    g_cp_have_vs_header.store(0);
    g_cp_have_ps_header.store(0);
    g_cp_vs_candidates.store(0);
    g_cp_ps_candidates.store(0);
    g_cp_admitted_vs.store(0);
    g_cp_admitted_ps.store(0);
    g_cp_draws_rejected_ce.store(0);
    g_cp_draws_rejected_hooks.store(0);
    g_cp_draws_rejected_prov.store(0);
    g_cp_draws_rejected_resolve.store(0);
    g_cp_draws_rejected_register.store(0);
    g_cp_draws_rejected_seq.store(0);
    g_cp_draws_rejected_untrapped.store(0);
    g_images_preregistered.store(0);
    g_samplers_preregistered.store(0);
    g_stages_published.store(0);
    g_verify_checks.store(0);
    g_verify_mismatch.store(0);
    g_verify_state_diff.store(0);
    g_verify_unsafe.store(0);
    g_verify_conservative.store(0);
    g_scan_skipped.store(0);
    g_scan_fallback.store(0);
    g_record_draws_admitted.store(0);
    g_record_draws_refused.store(0);
    g_record_refused_hooks.store(0);
    g_record_refused_seq.store(0);
    g_record_refused_untrapped.store(0);
    g_record_refused_ce.store(0);
    g_record_refused_resolve.store(0);
    g_record_refused_register.store(0);
    g_record_refused_prov.store(0);
    g_record_refused_nostage.store(0);
    g_record_refused_nocandidate.store(0);
    g_record_captured_submissions.store(0);
    g_record_uncaptured_submissions.store(0);
    g_record_mirror_updates.store(0);
    g_sharp_hooks_mask.store(0);
    g_test_wanted.store(-1);
    g_test_scan_off.store(-1);
    Detail::g_wanted_fast.store(-1, std::memory_order_release);
    Detail::g_lib_tickets_fast.store(-1, std::memory_order_release);
}

void SetWantedForTest(int wanted) noexcept {
    g_test_wanted.store(wanted, std::memory_order_release);
    Detail::g_wanted_fast.store(-1, std::memory_order_release);
    Detail::g_lib_tickets_fast.store(-1, std::memory_order_release);
}

void SetAdmitRecordForTest(int wanted) noexcept {
    g_test_admit_record.store(wanted, std::memory_order_release);
}

void SetScanOffCapturedForTest(int wanted) noexcept {
    g_test_scan_off.store(wanted, std::memory_order_release);
    Detail::g_lib_tickets_fast.store(-1, std::memory_order_release);
}

void SetSharpHooksInstalledForTest(u32 sharp_hook_mask) noexcept {
    g_sharp_hooks_mask.store(sharp_hook_mask, std::memory_order_release);
}

bool GetMirrorStateForTest(u32 sh_idx, u32& out_val, u16& out_ps_lib, u16& out_vs_lib,
                           u32& out_stage_en, bool& out_stage_en_known,
                           bool& out_rollover) noexcept {
    std::scoped_lock lock{g_sub_mutex};
    out_ps_lib = g_mirror.ps_ud_lib_mask;
    out_vs_lib = g_mirror.vs_ud_lib_mask;
    out_stage_en = g_mirror.stage_enable;
    out_stage_en_known = g_mirror.stage_enable_known;
    out_rollover = g_mirror.cp_rollover_pending;
    if (!IsValid(g_mirror, sh_idx)) {
        out_val = 0;
        return false;
    }
    out_val = g_mirror.sh[sh_idx];
    return true;
}

} // namespace BbGnmReady
