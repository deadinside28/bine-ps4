// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "gnm_state.h"

#include "bbport_gnm_hooks.h"
#include "cp/cp_packets.h"
#include "gcn/regs.h"
#include "platform/ps4_core_api.h"
#include "shim/gnm_fold_profile.h"
#include "shim/gnm_fold_record.h"
#include "shim/gnm_record_table.h"
#if !defined(BB_GNM_STATE_TEST)
#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "gnm_lib/bbport_gnm_ready.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#elif !defined(__aarch64__) // arm64: gpu/platform/macos/include/bine_arm64.h
static inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

namespace BbGnmShadow::Detail {

constexpr u32 kShProgramPs = 0x2C08;
constexpr u32 kShProgramVs = 0x2C48;
constexpr u32 kShProgramGs = 0x2C88;
constexpr u32 kShProgramEs = 0x2CC8;
constexpr u32 kShProgramHs = 0x2D08;
constexpr u32 kShProgramLs = 0x2D48;
constexpr u32 kShBlockWords = 20; // SPI_SHADER_PGM_LO_xS..USER_DATA_xS_15
constexpr u32 kShTracked = kShBlockWords * 2;
constexpr u32 kShAuxTracked = kShBlockWords * 4; // GS, ES, HS, LS

constexpr u32 kColorBase = 0xA318;
constexpr u32 kColorStride = 0xF;
constexpr u32 kColorRegs = 11; // CB_COLORn_BASE..CB_COLORn_FMASK_SLICE
constexpr u32 kColorTracked = 8 * kColorRegs;

constexpr u32 kDepthTracked = 12;
constexpr u32 kBlendTracked = 8;
constexpr u32 kScissorTracked = 2;
constexpr u32 kViewportTracked = 6;

constexpr u32 kBlendConstTracked = 4;   // CB_BLEND_RED..ALPHA
constexpr u32 kShaderMaskTracked = 1;   // CB_SHADER_MASK
constexpr u32 kDepthExtraTracked = 8;   // DB_RENDER_CONTROL..VGT_SHADER_STAGES_EN
constexpr u32 kRasterTracked = 6;       // PA_CL_CLIP_CNTL..PA_SC_MODE_CNTL_0
constexpr u32 kPsConfigTracked = 8;     // SPI_VS_OUT_CONFIG..SPI_SHADER_COL_FORMAT
constexpr u32 kPsInputTracked = 32;     // SPI_PS_INPUT_CNTL_0..31
constexpr u32 kVgtTracked = 9;          // VGT_INDX_OFFSET..VGT_INSTANCE_STEP_RATE_1
constexpr u32 kScissorExtraTracked = 9; // viewport scissor 0, viewport Z, window/generic scissor

// Compact tracked-register indices: the state block stays small enough to copy per draw.
enum Index : u32 {
    ISh = 0,                                           // 40
    IColor = ISh + kShTracked,                         // 88
    IDepth = IColor + kColorTracked,                   // 12
    IBlend = IDepth + kDepthTracked,                   // 8
    IDepthControl = IBlend + kBlendTracked,            // 1
    IColorControl = IDepthControl + 1,                 // 1
    IScissor = IColorControl + 1,                      // 2
    ITargetMask = IScissor + kScissorTracked,          // 1
    IPrimitive = ITargetMask + 1,                      // 1
    IInstances = IPrimitive + 1,                       // 1
    IViewport = IInstances + 1,                        // 6
    IBlendConst = IViewport + kViewportTracked,        // 4
    IShaderMask = IBlendConst + kBlendConstTracked,    // 1
    IDepthExtra = IShaderMask + kShaderMaskTracked,    // 8
    IRaster = IDepthExtra + kDepthExtraTracked,        // 6
    IPsConfig = IRaster + kRasterTracked,              // 8
    IPsInputs = IPsConfig + kPsConfigTracked,          // 32
    IVgt = IPsInputs + kPsInputTracked,                // 9
    IScissorExtra = IVgt + kVgtTracked,                // 9
    IShGs = IScissorExtra + kScissorExtraTracked,      // 20
    IShEs = IShGs + kShBlockWords,                     // 20
    IShHs = IShEs + kShBlockWords,                     // 20
    IShLs = IShHs + kShBlockWords,                     // 20
    ILsHsConfig = IShLs + kShBlockWords,               // 1 (VGT_LS_HS_CONFIG, 0xA2D6)
    ITracked = ILsHsConfig + 1,
};
constexpr u32 kValidWords = (ITracked + 63) / 64;

enum Group : u32 {
    GProgram,
    GUserData,
    GColor,
    GDepth,
    GBlend,
    GDepthControl,
    GColorControl,
    GScissor,
    GTargetMask,
    GPrimitive,
    GInstances,
    GViewport,
    GDrawArgs,
    GCount,
};

inline constexpr const char* GroupName[GCount] = {
    "shader program", "user data", "color targets", "depth target", "blend",
    "depth control",  "color control", "screen scissor", "target mask", "primitive type",
    "num instances",  "viewport",      "draw arguments",
};

// The Ready probe's field groups: what a Ready draw's recording has to know.
enum ProbeGroup : u32 {
    PGProgram,
    PGUserData,
    PGBlend,
    PGDepth,
    PGRaster,
    PGPsInterface,
    PGVertex,
    PGColorTargets,
    PGDepthTarget,
    PGViewportScissor,
    PGDrawArgs,
    PGCount,
};

inline constexpr const char* ProbeGroupName[PGCount] = {
    "shader programs",   "user data",        "blend/logic",      "depth/stencil",
    "raster/primitive",  "PS interface",     "vertex/index",     "color targets/MRT",
    "depth target",      "viewport/scissor", "draw args",
};

struct State {
    std::array<u32, ITracked> value{};
    std::array<u64, kValidWords> valid{};
    std::array<u8, ITracked> origin{};
    u16 ps_ud_lib = 0xFFFF;
    u16 vs_ud_lib = 0xFFFF;
    u16 gs_ud_lib = 0xFFFF;
    u16 es_ud_lib = 0xFFFF;
    u16 hs_ud_lib = 0xFFFF;
    u16 ls_ud_lib = 0xFFFF;
    bool stage_enable_invalidated = false;
    bool cleared{};

    void Clear() {
        value.fill(0);
        valid.fill(0);
        origin.fill(0);
        for (u16* lib :
             {&ps_ud_lib, &vs_ud_lib, &gs_ud_lib, &es_ud_lib, &hs_ud_lib, &ls_ud_lib}) {
            *lib = 0xFFFF;
        }
        stage_enable_invalidated = false;
        cleared = true;
    }
    bool Has(u32 index) const {
        return (valid[index / 64] >> (index % 64)) & 1;
    }
    void Set(u32 index, u32 v) {
        value[index] = v;
        valid[index / 64] |= u64(1) << (index % 64);
        origin[index] = 1;
        if (index == IDepthExtra + 7) {
            stage_enable_invalidated = false;
        }
    }
};

constexpr u32 kCaptureLogEntries = 12288;
constexpr u32 kCaptureDraws = 1024;
constexpr u32 kCaptureEntryWrite = 0xFFFFu;
constexpr u32 kCaptureEntryClear = 0xFFFEu;

struct CaptureDraw {
    u64 packet = 0;
    u64 addr = 0;
    u32 count = 0;
    u32 log_pos = 0;
    u16 op = 0;
    u8 kind = 0;
    u8 pad = 0;
};

struct CaptureState {
    u64 base = 0;
    u64 next = 0;
    u64 generation = 0;
    u64 submitted_stamp = 0;
    u32 log_count = 0;
    u32 draw_count = 0;
    std::atomic<bool> submitted{false};
    std::atomic<bool> overflow{false};
    std::array<u64, kCaptureLogEntries> log{};
    std::array<CaptureDraw, kCaptureDraws> draws{};
};

constexpr u32 kCaptureGens = 8;
constexpr u32 kCaptureMarkerSlots = 1u << 16;
constexpr u32 kCaptureExtras = 16;

struct CaptureMarker {
    u64 packet = 0;
    u64 addr = 0;
    u32 count = 0;
    u16 op = 0;
    u8 kind = 0;
};

struct CaptureExtra {
    u64 at = 0;
    u64 begin = 0;
    u64 end = 0;
};

constexpr u32 kSummaryWords = 32768;
constexpr u32 kSummaryOpCount = 255;

enum SummaryBad : u32 {
    kSummaryBadOverflow = 0,
    kSummaryBadIndirect,
    kSummaryBadAllocate,
    kSummaryBadGap,
    kSummaryBadType,
    kSummaryBadCount,
};

enum SummaryMiss : u32 {
    kSummaryMissAsync = 0,
    kSummaryMissNoGen,
    kSummaryMissStart,
    kSummaryMissBad,
    kSummaryMissNotAdmitOnly,
    kSummaryMissCount,
};

struct CaptureSummaryLog {
    u32 count = 0;
    bool bad = false;
    u32 words[kSummaryWords];
};

struct CaptureGen {
    u64 base = 0;
    u64 lo = 0;
    u64 hi = 0;
    u64 cursor = 0;
    u64 generation = 0;
    u32 extra_count = 0;
    u32 extra_pos = 0;
    std::atomic<bool> used{false};
    bool started = false;
    State state;
    CaptureExtra extras[kCaptureExtras];
    CaptureSummaryLog* summary = nullptr;
    u32 summary_pos = 0;
    u64 summary_pos_at = 0;
    u64 summary_at = 0;
    u64 summary_next_at = 0;
};

struct DcbState {
    std::atomic<u32> used{0};
    u64 cb{};
    u64 last_end{};
    u64 fill_begin{};
    u64 fill_end{};
    bool fill_pending{};
    State state;
    CaptureState capture;
    CaptureGen v2[kCaptureGens];
    std::unique_ptr<CaptureSummaryLog[]> summaries;
};

constexpr u32 kSnapshotCountShadow = 1 << 17;
constexpr u32 kSnapshotCountProbe = 1 << 16;
constexpr u32 kProbes = 8;

struct Snapshot {
    std::atomic<u32> seq{0};
    u64 packet{};
    u64 hash{};
    u64 api_addr{};
    u64 cb{};
    u32 api_count{};
    u32 op{};
    u32 kind{};
    u32 consumed{};
    State state;
};

constexpr u32 kFoldedWriter = 0xFFFFFFFEu;
constexpr u32 kCauseSlots = 128;
constexpr u32 kProbeCauseInline = 1;
constexpr u32 kProbeCauseChanged = 2;
constexpr u32 kProbeCauseWriter = 4;
constexpr u32 kWriterChanged = 0xFFFFFFFFu;

struct SubmissionPublish {
    std::uint64_t ready = 0;
    std::uint64_t records = 0;
    bool refused = false;
};

struct PendingPassEntry {
    PassEvent event;
    PassDraw draw;
    std::uint32_t draw_index = 0;
    bool is_draw = false;
};

struct PendingPassSubmission {
    u64 stamp = 0;
    std::uint32_t draws = 0;
    std::size_t cursor = 0;
    std::vector<PendingPassEntry> entries;
};

struct CaptureStat {
    std::atomic<u64> ready_draws{0};
    std::atomic<u64> compared{0};
    std::atomic<u64> no_record{0};
    std::atomic<u64> no_record_unready{0};
    std::atomic<u64> no_record_unfolded{0};
    std::atomic<u64> no_record_other_stamp{0};
    std::atomic<u64> full{0};
    std::atomic<u64> full_strict{0};
    std::atomic<u64> group_complete[PGCount];
    std::atomic<u64> words_ok[PGCount];
    std::atomic<u64> words_default[PGCount];
    std::atomic<u64> words_unknown[PGCount];
    std::atomic<u64> words_mismatch[PGCount];
    std::atomic<u64> word_unknown[ITracked];
    std::atomic<u64> word_mismatch[ITracked];
    std::atomic<u64> args_checked{0};
    std::atomic<u64> args_bad{0};
};

// ---- Shared globals across translation units --------------------------------------------------
extern std::atomic<bool> enabled;
extern std::atomic<bool> ready_probe;
extern bool probe_ready_hooks;
extern bool record_admission_masks;

extern std::atomic<bool> capture_enabled;
extern std::atomic<bool> capture_async;
extern std::atomic<u32> capture_version;
extern thread_local CaptureState* capture_sink;
extern std::array<u32, ITracked> capture_defaults;
extern State stitched_context;
extern DcbState dcbs[64];

extern std::atomic<u32> api_writer[ITracked];
extern std::atomic<u64> api_cb[ITracked];
extern thread_local u32 write_origin;
extern thread_local u64 write_origin_cb;

extern std::atomic<u64> fold_packets;
extern std::atomic<u64> fold_stops;
extern std::atomic<u64> fold_stop_kind[3][256];

extern std::atomic<u64> api_draws;
extern std::atomic<u64> api_draws_no_packet;
extern std::atomic<u64> api_draws_never_compared;
extern std::atomic<u64> hook_cycles;
extern std::atomic<u64> hook_samples;
extern std::atomic<u64> user_data_applied;
extern std::atomic<u64> user_data_rejected;
extern std::atomic<u64> probe_calls;
extern std::atomic<u64> probe_fold_skipped;
extern std::atomic<u64> probe_dcb_miss;
extern std::atomic<u64> pm4_draws;
extern std::atomic<u64> compared;
extern std::atomic<u64> full_match;
extern std::atomic<u64> unmatched_pm4;
extern std::atomic<u64> unmatched_by_op[256];

extern std::atomic<PassDrawSink> pass_draw_sink;
extern std::atomic<PassEventSink> pass_event_sink;
extern std::atomic<PassTaskSink> pass_task_sink;
extern std::atomic<bool> pass_extended;
extern std::atomic<bool> pass_admit;
extern std::atomic<bool> fold_admit;
extern std::atomic<const FoldRecordHooks*> fold_record_hooks;
extern std::atomic<u64> pass_draws_published;
extern std::atomic<u64> pass_events_published;
extern std::atomic<u64> pass_sink_cycles;
extern std::mutex pass_pending_mutex;
extern std::vector<PendingPassSubmission> pass_pending;

extern std::atomic<u64> capture_draws;
extern std::atomic<u64> capture_submissions;
extern std::atomic<u64> capture_matched_submissions;
extern std::atomic<u64> capture_submit_misses;
extern std::atomic<u64> capture_submit_cycles;
extern std::atomic<u64> capture_lookup_false;
extern std::atomic<u64> capture_any_stamp_scans;
extern thread_local bool tls_fold_lib_nop;
extern thread_local u32 tls_fold_lib_nop_dwords;
extern CaptureStat capture_stat;
extern std::atomic<u64> capture_v2_draws;
extern std::atomic<u64> capture_v2_nomarker;
extern std::atomic<u64> capture_v2_folds;
extern std::atomic<u64> capture_v2_fold_stops;
extern std::atomic<u64> capture_v2_prefix_skips;
extern std::atomic<u64> capture_v2_extra_folds;
extern std::atomic<u64> capture_v2_gen_bad;
extern std::atomic<u64> capture_v2_indirect;
extern std::atomic<u64> capture_v2_lookup_shown;
extern std::atomic<u64> capture_v2_miss_shown;
extern std::atomic<u64> capture_summary_miss[kSummaryMissCount];
extern std::atomic<u64> capture_summary_folds;
extern std::atomic<u64> capture_summary_tails;
extern std::atomic<u64> capture_summary_compared;
extern std::atomic<u64> capture_summary_draw_diff[4];

// ---- Core functions (gnm_state.cpp) ----------------------------------------------------------
u32 TrackedWord(u32 index);
int ShIndex(u32 word);
int ContextIndex(u32 word);
int TrackedIndex(u32 word);
bool IsDraw(u32 op);
bool GeomTessOn() noexcept;
bool AdmitOnlyApply() noexcept;
bool SummaryFoldReady() noexcept;
void ApplyPacket(State& state, const u32* words, u32 op, u32 count, bool defaults_on_clear = false);
void ApplyPackets(State& state, u64 begin, u64 end);

// ---- Capture functions (gnm_state_capture.cpp) -----------------------------------------------
void ResetCapture(CaptureState& cap);
void ResetSummary(CaptureGen& gen);
u32 SummaryMode() noexcept;
u32 CaptureDrawKind(u64 offset);
void CaptureNoteWrite(u32 index, u32 value);
void CaptureNoteClear();
void NoteFoldedProvenance(State& state, u64 packet, u32 op, const u32* words, u32 count);
void RecordCallCapture(DcbState& dcb, u64 cb, u64 offset, const u64* args, u64 before, u64 after);
void RecordCallCaptureV2(DcbState& dcb, u64 cb, u64 offset, const u64* args, u64 before, u64 after);
const CaptureMarker* FindMarker(u64 packet);
BbResources::RecordedDrawState RecordedStateOf(const State& state, u64 dcb_lo = 0, u64 dcb_hi = 0,
                                               u64 ib_lo = 0, u64 ib_hi = 0);
void PublishCaptureRecord(const CaptureDraw& draw, u64 packet, u64 stamp,
                          const BbResources::RecordedDrawState& admission, bool& refused);
void ApplyCaptureEntry(State& state, u64 entry);
bool ClassifyPassEvent(const u32* packet, u32 op, u32 count, PassEvent& out);
void BuildPassDraw(const State& state, u64 packet, u64 stamp, u32 op, const u32* words, bool ready,
                   PassDraw& draw);
void PublishPassDraw(const State& state, u64 packet, u64 stamp, u32 op, const u32* words,
                     bool ready);
void QueuePassEvent(u64 stamp, const PassEvent& event);
u32 QueuePassDraw(u64 stamp, const PassDraw& draw);
void PublishPassEvent(const PassEvent& event);
struct RegReader {
    const u32* flat = nullptr;
    const Gcn::Regs* compact = nullptr;

    [[gnu::always_inline]] u32 operator[](u32 pm4_word) const noexcept {
        return compact != nullptr ? compact->ReadPm4(pm4_word) : flat[pm4_word];
    }
};

void CompareDrawCapture(u64 packet, const u32* words, RegReader regs, bool ready_admitted,
                        u64 submit_stamp);
void ReportCapture(double tsc_hz);
void SetCaptureFoldsState(bool value);
void NoteNestedCaptureCall(u64 offset);
void AccountCaptureHookCycles(u64 cycles);
void FlushShadowLibTickets() noexcept;
void ResetShadowLibTicketsForTest() noexcept;

// ---- Capture fold functions (gnm_state_capture_fold.cpp) -------------------------------------
void CaptureObserveSubmission(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                              ReadyLookup ready_lookup, std::shared_ptr<const void> keepalive,
                              SkipDrawFn skip_draw = nullptr);
void WaitForFoldedSubmission(u64 stamp);
bool FoldPendingImpl(u64 stamp);
bool CaptureAsyncImpl();

// ---- Probe & shadow functions (gnm_state_probe.cpp) ------------------------------------------
void CompareReadyProbe(const Snapshot& snapshot, const u32* words, RegReader regs);
void CompareShadowDraw(const Snapshot& snapshot, u64 packet, u32 op, const u32* words,
                       RegReader reg_array);
void NoteRegisterPacketImpl(u32 first_reg, u32 count, u64 packet);
void ReportShadow(double tsc_hz);
void NoteProbeUnmatchedReady();
#if defined(BB_GNM_STATE_TEST)
void ResetProbeForTest();
std::uint64_t TestMismatches(unsigned group);
#endif

} // namespace BbGnmShadow::Detail

namespace BbGnmShadow {
void ReportReadyProbe(double tsc_hz);
} // namespace BbGnmShadow
