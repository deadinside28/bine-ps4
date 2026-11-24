// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the libGnm shadow state (BB_GNM_SHADOW). The hooks copy the arguments of the busiest
// setters, and of every direct draw, into a per-command-buffer block of the registers a draw
// depends on. The command processor compares that block with the state it rebuilt by walking the
// submitted PM4; the report says which fields agree, which do not, and what the hooks cost.
#include "gnm_state.h"

#include "bbport_gnm_hooks.h"
#include "cp/cp_packets.h"
#include "gcn/regs.h"
#include "shim/bb_env.h"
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
#else
static inline std::uint64_t __rdtsc() {
    return 0;
}
#endif

namespace BbGnmShadow {
namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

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

// The rest of the state a Ready draw's recording reads (BB_GNM_READY_PROBE): blend constants,
// MRT write masks, depth/stencil control, raster/primitive setup, the PS input interface,
// vertex/index setup and the second viewport-scissor sources.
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

constexpr const char* GroupName[GCount] = {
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

constexpr const char* ProbeGroupName[PGCount] = {
    "shader programs",   "user data",        "blend/logic",      "depth/stencil",
    "raster/primitive",  "PS interface",     "vertex/index",     "color targets/MRT",
    "depth target",      "viewport/scissor", "draw args",
};

u32 TrackedWord(u32 index) {
    if (index < 20) {
        return kShProgramPs + index;
    }
    if (index < ISh + kShTracked) {
        return kShProgramVs + (index - 20);
    }
    if (index < IDepth) {
        const u32 at = index - IColor;
        return kColorBase + (at / kColorRegs) * kColorStride + at % kColorRegs;
    }
    if (index < IBlend) {
        static constexpr u32 Words[kDepthTracked] = {
            0xA010, 0xA011, 0xA012, 0xA013, 0xA014, 0xA015, 0xA016, 0xA017,
            0xA00F, 0xA002, 0xA005, 0xA2AF,
        };
        return Words[index - IDepth];
    }
    if (index < IDepthControl) {
        return 0xA1E0 + index - IBlend;
    }
    if (index == IDepthControl) {
        return 0xA200;
    }
    if (index == IColorControl) {
        return 0xA202;
    }
    if (index < ITargetMask) {
        return 0xA00C + index - IScissor;
    }
    if (index == ITargetMask) {
        return 0xA08E;
    }
    if (index == IPrimitive) {
        return 0xC242;
    }
    if (index == IInstances) {
        return 0xC24D;
    }
    if (index < IBlendConst) {
        return 0xA10F + index - IViewport;
    }
    if (index < IShaderMask) {
        return 0xA105 + index - IBlendConst;
    }
    if (index == IShaderMask) {
        return 0xA08F;
    }
    if (index < IRaster) {
        static constexpr u32 Words[kDepthExtraTracked] = {
            0xA000, 0xA003, 0xA203, 0xA10B, 0xA10C, 0xA10D, 0xA2F8, 0xA2D5,
        };
        return Words[index - IDepthExtra];
    }
    if (index < IPsConfig) {
        static constexpr u32 Words[kRasterTracked] = {
            0xA204, 0xA205, 0xA206, 0xA207, 0xA282, 0xA292,
        };
        return Words[index - IRaster];
    }
    if (index < IPsInputs) {
        static constexpr u32 Words[kPsConfigTracked] = {
            0xA1B1, 0xA1B3, 0xA1B4, 0xA1B6, 0xA1B8, 0xA1C3, 0xA1C4, 0xA1C5,
        };
        return Words[index - IPsConfig];
    }
    if (index < IVgt) {
        return 0xA191 + index - IPsInputs;
    }
    if (index < IScissorExtra) {
        static constexpr u32 Words[kVgtTracked] = {
            0xA102, 0xA103, 0xA1F9, 0xA1FA, 0xA29F, 0xC24C, 0xA2A5, 0xA2A8, 0xA2A9,
        };
        return Words[index - IVgt];
    }
    if (index < IShGs) {
        static constexpr u32 Words[kScissorExtraTracked] = {
            0xA094, 0xA095, 0xA0B4, 0xA0B5, 0xA080, 0xA081, 0xA082, 0xA090, 0xA091,
        };
        return Words[index - IScissorExtra];
    }
    if (index < IShEs) {
        return kShProgramGs + (index - IShGs);
    }
    if (index < IShHs) {
        return kShProgramEs + (index - IShEs);
    }
    if (index < IShLs) {
        return kShProgramHs + (index - IShHs);
    }
    if (index < ILsHsConfig) {
        return kShProgramLs + (index - IShLs);
    }
    return 0xA2D6;
}

int ShIndex(u32 word) {
    if (word >= kShProgramPs && word < kShProgramPs + kShBlockWords) {
        return int(word - kShProgramPs);
    }
    if (word >= kShProgramVs && word < kShProgramVs + kShBlockWords) {
        return int(kShBlockWords + word - kShProgramVs);
    }
    if (word >= kShProgramGs && word < kShProgramGs + kShBlockWords) {
        return int(IShGs + word - kShProgramGs);
    }
    if (word >= kShProgramEs && word < kShProgramEs + kShBlockWords) {
        return int(IShEs + word - kShProgramEs);
    }
    if (word >= kShProgramHs && word < kShProgramHs + kShBlockWords) {
        return int(IShHs + word - kShProgramHs);
    }
    if (word >= kShProgramLs && word < kShProgramLs + kShBlockWords) {
        return int(IShLs + word - kShProgramLs);
    }
    return -1;
}

int ContextIndex(u32 word) {
    if (word >= kColorBase && word < kColorBase + 8 * kColorStride) {
        const u32 at = word - kColorBase;
        if (at % kColorStride < kColorRegs) {
            return int(IColor + (at / kColorStride) * kColorRegs + at % kColorStride);
        }
        return -1;
    }
    if (word >= 0xA010 && word < 0xA018) {
        return int(IDepth + word - 0xA010);
    }
    switch (word) {
    case 0xA00F:
        return int(IDepth + 8);
    case 0xA002:
        return int(IDepth + 9);
    case 0xA005:
        return int(IDepth + 10);
    case 0xA2AF:
        return int(IDepth + 11);
    case 0xA200:
        return int(IDepthControl);
    case 0xA202:
        return int(IColorControl);
    case 0xA08E:
        return int(ITargetMask);
    case 0xA08F:
        return int(IShaderMask);
    default:
        break;
    }
    if (word >= 0xA1E0 && word < 0xA1E8) {
        return int(IBlend + word - 0xA1E0);
    }
    if (word >= 0xA105 && word < 0xA109) {
        return int(IBlendConst + word - 0xA105);
    }
    if (word >= 0xA00C && word < 0xA00E) {
        return int(IScissor + word - 0xA00C);
    }
    if (word >= 0xA10F && word < 0xA10F + kViewportTracked) {
        return int(IViewport + word - 0xA10F);
    }
    if (word >= 0xA191 && word < 0xA191 + kPsInputTracked) {
        return int(IPsInputs + word - 0xA191);
    }
    switch (word) {
    case 0xA000:
        return int(IDepthExtra + 0);
    case 0xA003:
        return int(IDepthExtra + 1);
    case 0xA203:
        return int(IDepthExtra + 2);
    case 0xA10B:
        return int(IDepthExtra + 3);
    case 0xA10C:
        return int(IDepthExtra + 4);
    case 0xA10D:
        return int(IDepthExtra + 5);
    case 0xA2F8:
        return int(IDepthExtra + 6);
    case 0xA2D5:
        return int(IDepthExtra + 7);
    case 0xA2D6:
        return int(ILsHsConfig);
    case 0xA204:
        return int(IRaster + 0);
    case 0xA205:
        return int(IRaster + 1);
    case 0xA206:
        return int(IRaster + 2);
    case 0xA207:
        return int(IRaster + 3);
    case 0xA282:
        return int(IRaster + 4);
    case 0xA292:
        return int(IRaster + 5);
    case 0xA1B1:
        return int(IPsConfig + 0);
    case 0xA1B3:
        return int(IPsConfig + 1);
    case 0xA1B4:
        return int(IPsConfig + 2);
    case 0xA1B6:
        return int(IPsConfig + 3);
    case 0xA1B8:
        return int(IPsConfig + 4);
    case 0xA1C3:
        return int(IPsConfig + 5);
    case 0xA1C4:
        return int(IPsConfig + 6);
    case 0xA1C5:
        return int(IPsConfig + 7);
    case 0xA102:
        return int(IVgt + 0);
    case 0xA103:
        return int(IVgt + 1);
    case 0xA1F9:
        return int(IVgt + 2);
    case 0xA1FA:
        return int(IVgt + 3);
    case 0xA29F:
        return int(IVgt + 4);
    case 0xA2A5:
        return int(IVgt + 6);
    case 0xA2A8:
        return int(IVgt + 7);
    case 0xA2A9:
        return int(IVgt + 8);
    case 0xA094:
        return int(IScissorExtra + 0);
    case 0xA095:
        return int(IScissorExtra + 1);
    case 0xA0B4:
        return int(IScissorExtra + 2);
    case 0xA0B5:
        return int(IScissorExtra + 3);
    case 0xA080:
        return int(IScissorExtra + 4);
    case 0xA081:
        return int(IScissorExtra + 5);
    case 0xA082:
        return int(IScissorExtra + 6);
    case 0xA090:
        return int(IScissorExtra + 7);
    case 0xA091:
        return int(IScissorExtra + 8);
    default:
        return -1;
    }
}

/// The tracked word of an absolute register index (the reverse of TrackedWord).
int TrackedIndex(u32 word) {
    if (const int index = ShIndex(word); index >= 0) {
        return index;
    }
    if (const int index = ContextIndex(word); index >= 0) {
        return index;
    }
    if (word == 0xC242) {
        return int(IPrimitive);
    }
    if (word == 0xC24D) {
        return int(IInstances);
    }
    return -1;
}

std::atomic<bool> ready_probe{false};

struct State {
    std::array<u32, ITracked> value{};
    std::array<u64, kValidWords> valid{};
    /// Where the value came from: 0 unknown, 1 an API call on this command buffer, 2 the last
    /// API value of another command buffer (inheritance). Only the Ready probe fills 2.
    std::array<u8, ITracked> origin{};
    /// BB_V2_READY_ADMIT_RECORD: which user-data words of each stage the libGnm set*InUserData
    /// hooks named (the scan's lib mask, kept without its one-shot Consume).
    u16 ps_ud_lib = 0xFFFF;
    u16 vs_ud_lib = 0xFFFF;
    u16 gs_ud_lib = 0xFFFF;
    u16 es_ud_lib = 0xFFFF;
    u16 hs_ud_lib = 0xFFFF;
    u16 ls_ud_lib = 0xFFFF;
    bool stage_enable_invalidated = false;
    /// A CLEAR_STATE packet reset the context on this buffer: the hardware now has zeros the
    /// API never saw, so an API-only recorder must not inherit values from another buffer.
    bool cleared{};

    void Clear() {
        value.fill(0);
        valid.fill(0);
        origin.fill(0);
        // The scan's ApplyClearState marks all masks as lib: the words are valid again only
        // when something writes them, and a CLEAR_STATE'd word counts as library-written there.
        ps_ud_lib = 0xFFFF;
        vs_ud_lib = 0xFFFF;
        gs_ud_lib = 0xFFFF;
        es_ud_lib = 0xFFFF;
        hs_ud_lib = 0xFFFF;
        ls_ud_lib = 0xFFFF;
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

/// The last value each tracked register got from a hooked API call, across command buffers: a
/// draw may legally inherit state the game set in an earlier buffer. Updated only for writes
/// attributed to a hooked call (kFoldedWriter writes are stream-only).
std::array<std::atomic<u32>, ITracked> global_value{};
std::array<std::atomic<u8>, ITracked> global_valid{};
bool probe_ready_hooks = false; // set once by Init
/// BB_V2_READY_ADMIT_RECORD: the fold reproduces the scan's InvalidateSh for the two packets
/// that write shader registers through a pointer. Off: the pass/key capture keeps its old bits.
bool record_admission_masks = false;

void NoteGlobal(u32 index, u32 value) {
    global_value[index].store(value, std::memory_order_relaxed);
    global_valid[index].store(1, std::memory_order_release);
}

/// Fills the words this command buffer did not set from the last API value, so the comparison
/// can tell "inherited" (usable if the recorder keeps a context state) from "never seen".
State EffectiveState(const State& in) {
    State out = in;
    if (out.cleared) {
        // After CLEAR_STATE the hardware holds zeros; the API value of another buffer is not
        // what the draw sees, so leave the words unknown and let the zero rule decide.
        return out;
    }
    for (u32 i = 0; i < ITracked; ++i) {
        if (out.origin[i] == 0 && global_valid[i].load(std::memory_order_acquire) != 0) {
            out.value[i] = global_value[i].load(std::memory_order_relaxed);
            out.origin[i] = 2;
        }
    }
    return out;
}

// ---- BB_GNM_READY_CAPTURE=shadow: Ready-draw recording from the libGnm calls -----------------
//
// The hook side appends every tracked register write (API call or stream packet folded in stream
// order) to a per-command-buffer delta log, and marks the log position of every draw packet a
// draw call wrote. Nothing is resolved on the game's thread: no register state is copied per
// draw. On submission the deltas are applied to the context the previous submitted buffer left
// (not to "the last value the API wrote") and a compact admission record (program addresses,
// user data, masks, draw arguments) is published for each draw Ready admitted. The GPU thread
// compares that record with its own register file at the draw.

std::atomic<bool> capture_enabled{false};
/// BB_GNM_READY_CAPTURE_ASYNC=1: the submission thread only queues the buffer; a worker folds
/// the queued submissions in order (the game thread's frame path stays free of the stitch).
std::atomic<bool> capture_async{false};
/// 1: value deltas logged per call (the first implementation); 2: written ranges and draw
/// markers on the game thread, the stream folded on submission.
std::atomic<u32> capture_version{1};

constexpr u32 kCaptureLogEntries = 12288;
constexpr u32 kCaptureDraws = 1024;
constexpr u32 kCaptureEntryWrite = 0xFFFFu; ///< log entry: the low 32 bits are the value
constexpr u32 kCaptureEntryClear = 0xFFFEu; ///< log entry: CLEAR_STATE (the hardware defaults)

struct CaptureDraw {
    u64 packet = 0;  ///< guest address of the draw packet the call wrote
    u64 addr = 0;    ///< the call's index address argument (drawIndex), else 0
    u32 count = 0;   ///< the call's index count argument (0 where the call has none)
    u32 log_pos = 0; ///< log entries applied before this draw
    u16 op = 0;
    u8 kind = 0; ///< 1 drawIndexAuto, 2 drawIndex, 3 drawIndex (copied), 4 drawIndexOffset
    u8 pad = 0;
};

struct CaptureState {
    u64 base = 0;  ///< the command buffer's begin pointer (Dcb::beginptr)
    u64 next = 0;  ///< the write pointer after the latest folded call
    u64 generation = 0;
    u64 submitted_stamp = 0;
    u32 log_count = 0;
    u32 draw_count = 0;
    std::atomic<bool> submitted{false}; ///< read by the game thread when the buffer is reused
    std::atomic<bool> overflow{false};
    std::array<u64, kCaptureLogEntries> log{};
    std::array<CaptureDraw, kCaptureDraws> draws{};
};

/// A fresh generation of a capture slot, without clearing the (large) log buffers.
void ResetCapture(CaptureState& cap) {
    cap.base = 0;
    cap.next = 0;
    cap.generation = 0;
    cap.submitted_stamp = 0;
    cap.log_count = 0;
    cap.draw_count = 0;
    cap.submitted.store(false, std::memory_order_relaxed);
    cap.overflow.store(false, std::memory_order_relaxed);
}

// ---- v2: ranges and draw markers on the game thread, the stream folded on submission --------
//
// The hook must stay O(1): it only learns which block of guest memory the call wrote and marks
// the draw packet the call emitted. The register deltas are the packets themselves, so the
// submission folds the call-written ranges in stream order (the command processor's order) and
// materializes a record only where Ready admitted the draw.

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

/// Draw packets the hooked calls wrote, keyed by their guest address. A generation can be
/// evicted long before its block is submitted; the arguments of a draw must survive that, and
/// a global table also serves the fallback fold of a submission no generation covers.
std::array<CaptureMarker, kCaptureMarkerSlots> capture_marker_ring{};
std::array<std::atomic<u32>, kCaptureMarkerSlots> capture_marker_index{};
std::atomic<u32> capture_marker_serial{0};

inline u32 MarkerHash(u64 packet) {
    return u32((packet >> 2) * 0x9E3779B1u >> 16) & (kCaptureMarkerSlots - 1);
}

void MarkDrawPacket(u64 packet, u32 op, u32 kind, u32 count, u64 addr) {
    const u32 slot = capture_marker_serial.fetch_add(1, std::memory_order_relaxed) &
                     (kCaptureMarkerSlots - 1);
    CaptureMarker& marker = capture_marker_ring[slot];
    marker.packet = packet;
    marker.op = u16(op);
    marker.kind = u8(kind);
    marker.count = count;
    marker.addr = addr;
    capture_marker_index[MarkerHash(packet)].store(slot + 1, std::memory_order_release);
}

const CaptureMarker* FindMarker(u64 packet) {
    const u32 base = MarkerHash(packet);
    for (u32 probe = 0; probe < 4; ++probe) {
        const u32 packed = capture_marker_index[(base + probe) &
                                                (kCaptureMarkerSlots - 1)]
                               .load(std::memory_order_acquire);
        if (packed == 0) {
            return nullptr;
        }
        const CaptureMarker& marker = capture_marker_ring[packed - 1];
        if (marker.packet == packet) {
            return &marker;
        }
    }
    return nullptr;
}

struct CaptureExtra {
    u64 at = 0; ///< fold this block when the stream reaches this address (allocateFromCommandBuffer)
    u64 begin = 0;
    u64 end = 0;
};

// ---- BB_GNM_READY_HOOK_SUMMARY: per-call summaries, folded without reading the stream ---------
//
// The hook already learns the exact range a libGnm call wrote. With this flag it also parses
// that range once, while its bytes are hot, and appends a compact summary of the call: the
// tracked SPI_SHADER_PGM/USER_DATA words it set (runs of indices + values + their libGnm
// provenance), the draw packets it emitted (address and opcode), and CLEAR_STATE/SET_SH_REG_OFFSET
// effects. At submission the fold then replays summaries instead of walking the submitted words;
// a range the summaries do not cover (an unhooked call, an indirect buffer, an allocate-fill-later
// block, a generation that was evicted) falls back to the word walk for the tail.
//
// Layout of one call (u32 words, appended to the generation's log):
//   w0: span = after - before, in bytes
//   w1: op count (8 bits) | reserved
//   then, in stream order, one op per packet group:
//     op0: kind (bits 0..7) | payload words (bits 8..31)
//     SH   (1): payload = lib mask (PS UD bits 0..15, VS UD bits 16..31), run count (8),
//               then per run: first (8 bits) | count (8 bits), then count values
//     DRAW (2): payload = guest address (u64, two words) and packet opcode (one word)
//     CLEAR (3): no payload (the hardware defaults, exactly the word walk's defaults_on_clear)
//     INVALIDATE (4): no payload (SET_SH_REG_OFFSET/LOAD_SH_REG)
// The first summary of a generation starts at the first hooked call's `before`; each next call
// must start where the previous one ended, otherwise the generation is marked bad (a gap the
// summary cannot describe).
constexpr u32 kSummaryWords = 32768; // 128 KiB per generation, lazily allocated per command buffer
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
    u32 count = 0;   ///< words written to `words`
    bool bad = false; ///< the call stream could not be described; the words path owns this gen
    u32 words[kSummaryWords];
};

struct CaptureGen {
    u64 base = 0;   ///< first stream address of the block (the command buffer header's begin)
    u64 lo = 0;     ///< first address a hooked call wrote
    u64 hi = 0;     ///< end of the last address a hooked call wrote
    u64 cursor = 0; ///< folded up to here
    u64 generation = 0;
    u32 extra_count = 0;
    u32 extra_pos = 0;
    std::atomic<bool> used{false}; ///< release after the fields are initialized; acquire to read
    bool started = false;
    State state;
    CaptureExtra extras[kCaptureExtras];
    /// BB_GNM_READY_HOOK_SUMMARY: this generation's call summaries and the fold cursor.
    CaptureSummaryLog* summary = nullptr;
    u32 summary_pos = 0;     ///< word offset of the next call not folded
    u64 summary_pos_at = 0;  ///< guest address of the call at summary_pos
    u64 summary_at = 0;      ///< first call's `before` (only meaningful when count != 0)
    u64 summary_next_at = 0; ///< `after` of the last recorded call (continuity check)
};

/// The command buffer whose writes the current hook thread is folding (null outside a call).
thread_local CaptureState* capture_sink = nullptr;
/// The tracked words' CLEAR_STATE values, from the command processor's own defaults.
std::array<u32, ITracked> capture_defaults{};

std::atomic<u64> capture_hook_cycles{0};
std::atomic<u64> capture_hook_calls{0};
thread_local u64 tls_capture_cycles = 0;
thread_local u32 tls_capture_calls = 0;
std::atomic<u64> capture_submit_cycles{0};
std::atomic<u64> capture_submissions{0};
std::atomic<u64> capture_queue_cycles{0};
std::atomic<u64> capture_queue_jobs{0};
std::atomic<u64> capture_wait_timeouts{0};
std::atomic<u64> capture_submit_misses{0};
std::atomic<u64> capture_submit_overrun{0};
std::atomic<u64> capture_resubmits{0};
std::atomic<u64> capture_overflow_cbs{0};
std::atomic<u64> capture_ranges_skipped{0};
std::atomic<u64> capture_draws{0};
std::atomic<u64> capture_published{0};
std::atomic<u64> capture_record_cycles{0}; ///< rdtsc of one compact-record publish
std::atomic<u64> capture_record_calls{0};
std::atomic<u64> capture_nested{0};
std::atomic<u64> capture_nested_draws{0};
std::atomic<u64> capture_lookup_false{0};
std::atomic<u64> capture_no_record_other_stamp{0};
std::atomic<u64> capture_any_stamp_scans{0}; ///< caps the diagnostic full-table scan
std::atomic<u64> capture_matched_submissions{0};
std::atomic<u64> capture_publish_full{0};
// Diagnostics: do the submissions without a capture buffer carry Ready draws at all, and do
// the matched ones carry Ready draws the call log has no marker for?
std::atomic<u64> diag_unmatched_draws{0};
std::atomic<u64> diag_unmatched_ready{0};
std::atomic<u64> diag_matched_ready_in_buffer{0};
std::atomic<u64> diag_matched_ready_marked{0};
std::atomic<u64> diag_unmatched_shown{0};
std::atomic<u64> diag_matched_shown{0};

// ---- BB_GNM_READY_CAPTURE_PASS: the recorded pass stream (gpu/render/ready_pass_shadow.cpp) ----
std::atomic<PassDrawSink> pass_draw_sink{nullptr};
std::atomic<PassEventSink> pass_event_sink{nullptr};
std::atomic<PassTaskSink> pass_task_sink{nullptr};
std::atomic<bool> pass_extended{false};
std::atomic<bool> pass_admit{false};
// BB_V2_READY_ADMIT_RECORD=1: the fold fills the admission's user data and provenance even when
// no pass consumer asked for them (the record admission publishes its own verdict; the pass
// shadow may be off).
std::atomic<bool> fold_admit{false};
std::atomic<const FoldRecordHooks*> fold_record_hooks{nullptr};
std::atomic<u64> pass_draws_published{0};
std::atomic<u64> pass_events_published{0};
std::atomic<u64> pass_tasks_published{0};
std::atomic<u64> pass_tasks_unplaced{0};
std::atomic<u64> pass_sink_cycles{0};
thread_local u64 port_task_stamp = 0;
thread_local u64 port_task_packet = 0;

inline void CaptureNoteWrite(u32 index, u32 value) {
    CaptureState* const cap = capture_sink;
    if (cap == nullptr || cap->overflow.load(std::memory_order_relaxed)) {
        return;
    }
    if (cap->log_count >= kCaptureLogEntries) {
        cap->overflow.store(true, std::memory_order_relaxed);
        return;
    }
    cap->log[cap->log_count++] = (u64(index) << 32) | value;
}

inline void CaptureNoteClear() {
    CaptureState* const cap = capture_sink;
    if (cap == nullptr || cap->overflow.load(std::memory_order_relaxed)) {
        return;
    }
    if (cap->log_count >= kCaptureLogEntries) {
        cap->overflow.store(true, std::memory_order_relaxed);
        return;
    }
    cap->log[cap->log_count++] = u64(kCaptureEntryClear) << 32;
}

/// The draw-call kind for a hooked function offset (0: not a direct draw call).
u32 CaptureDrawKind(u64 offset) {
    switch (offset) {
    case 0x10741b0:
        return 1; // drawIndexAuto
    case 0x1074360:
        return 2; // drawIndex
    case 0x10740a0:
        return 3; // drawIndex (indices copied into the command buffer)
    case 0x1074420:
        return 4; // drawIndexOffset
    default:
        return 0;
    }
}

/// Who last wrote each tracked register on the API side (BB_GNM_SHADOW diagnostics): the hooked
/// call offset, or kFoldedWriter for packets folded from the stream, and the command buffer.
constexpr u32 kFoldedWriter = 0xFFFFFFFEu;
std::atomic<u32> api_writer[ITracked]{};
std::atomic<u64> api_cb[ITracked]{};
thread_local u32 write_origin = 0;
thread_local u64 write_origin_cb = 0;

/// The probe's per-word writer map. The capture does not use it (the task's price budget: no
/// per-write stores on the game thread).
inline void NoteApiWriter(u32 index) {
    if (capture_enabled.load(std::memory_order_relaxed)) {
        return;
    }
    api_writer[index].store(write_origin, std::memory_order_relaxed);
    api_cb[index].store(write_origin_cb, std::memory_order_relaxed);
}

void WriteSh(State& state, u32 word, u32 value) {
    if (const int index = ShIndex(word); index >= 0) {
        state.Set(u32(index), value);
        CaptureNoteWrite(u32(index), value);
        NoteApiWriter(u32(index));
        if (probe_ready_hooks && write_origin != kFoldedWriter) {
            NoteGlobal(u32(index), value);
        }
    }
}

void WriteContext(State& state, u32 word, u32 value) {
    if (const int index = ContextIndex(word); index >= 0) {
        state.Set(u32(index), value);
        CaptureNoteWrite(u32(index), value);
        NoteApiWriter(u32(index));
        if (probe_ready_hooks && write_origin != kFoldedWriter) {
            NoteGlobal(u32(index), value);
        }
    }
}

/// A read-modify-write of the low bits of one tracked word (VGT_DMA_BASE_HI).
void WriteContextBits(State& state, u32 word, u32 value, u32 mask) {
    const int index = ContextIndex(word);
    if (index < 0) {
        return;
    }
    const u32 merged = (state.value[index] & ~mask) | (value & mask);
    WriteContext(state, word, merged);
}

void WriteUconfig(State& state, u32 word, u32 value) {
    if (word == 0xC242) {
        state.Set(IPrimitive, value);
        CaptureNoteWrite(IPrimitive, value);
        NoteApiWriter(IPrimitive);
        if (probe_ready_hooks && write_origin != kFoldedWriter) {
            NoteGlobal(IPrimitive, value);
        }
    } else if (word == 0xC24D) {
        state.Set(IInstances, value);
        CaptureNoteWrite(IInstances, value);
        NoteApiWriter(IInstances);
        if (probe_ready_hooks && write_origin != kFoldedWriter) {
            NoteGlobal(IInstances, value);
        }
    } else if (word == 0xC24C) {
        // VGT_NUM_INDICES: the probe's source of the index count for drawIndexOffset.
        state.Set(IVgt + 5, value);
        CaptureNoteWrite(IVgt + 5, value);
        NoteApiWriter(IVgt + 5);
        if (probe_ready_hooks && write_origin != kFoldedWriter) {
            NoteGlobal(IVgt + 5, value);
        }
    }
}

/// One register of a packet in the command stream. PM4 offsets are bank-relative; a prebuilt API
/// block may carry absolute indices, so both are accepted.
void WriteBanked(State& state, u32 bank, u32 offset, u32 value) {
    if (bank == 0x2C00) {
        const u32 word = offset < 0x2000 ? bank + offset : offset;
        WriteSh(state, word, value);
    } else if (bank == 0xA000) {
        const u32 word = offset < 0x8000 ? bank + offset : offset;
        WriteContext(state, word, value);
    } else if (bank == 0xC000) {
        WriteUconfig(state, offset < 0x8000 ? bank + offset : offset, value);
    }
}

/// setVsShader/updateVsShader: the wrapper at 0x1075480/0x10754f0 passes the Gnm::VsShader
/// register block (PGM_LO, PGM_HI, RSRC1, RSRC2, out config, pos format, VS out cntl) and a
/// modifier. sceGnmSetVsShader writes PGM_LO/HI verbatim and folds the modifier into RSRC1's
/// VGPR/SGPR counts (`(rsrc1 & 0xFCFFFC3F) | modifier`) before the packet reaches the stream.
void RecordVsShader(State& state, const u32* regs, u32 modifier) {
    if (regs == nullptr) {
        return;
    }
    const u32 rsrc1 = modifier == 0 ? regs[2] : (regs[2] & 0xFCFFFC3Fu) | modifier;
    WriteSh(state, 0x2C48, regs[0]);
    WriteSh(state, 0x2C49, regs[1]);
    WriteSh(state, 0x2C4A, rsrc1);
    WriteSh(state, 0x2C4B, regs[3]);
}

/// Applies the register packets of a raw PM4 range the game wrote outside the hooked calls
/// (a "fill later" block, an inline setter). Parsing stops at the first packet that does not fit.
std::atomic<u64> fold_packets{0};
std::atomic<u64> fold_stops{0};
/// Why a gap scan stopped: [0] empty/unaligned range, [1] not a type-3 header, [2] packet past
/// the end; the index of each row is the opcode of the packet that stopped it (0xFF: no packet).
std::atomic<u64> fold_stop_kind[3][256];

void NoteFoldStop(u32 reason, u32 header) {
    const u32 op = (header >> 30) == 3 ? ((header >> 8) & 0xFF) : 0xFFu;
    fold_stop_kind[reason][op].fetch_add(1, std::memory_order_relaxed);
}

/// BB_GNM_READY_HOOK_SUMMARY=off|shadow|1 (latch; defined with the v2 capture below).
u32 SummaryMode() noexcept;

/// BB_V2_READY_ADMIT_FAST: the fold feeds only what the record admission reads. It is on only
/// where that is the whole consumer: the record verdict is installed, and no pass consumer reads
/// the rest of the state (color/depth/blend, index and uconfig writes). The sink is installed
/// once, before the fold runs; a sink installed later would have to reset the folded context,
/// which this flag does not allow for. Off is byte-for-byte the old application order.
bool AdmitOnlyApply() noexcept {
    static const bool fast = bb_env_on("BB_V2_READY_ADMIT_FAST") != 0;
    return fast && fold_admit.load(std::memory_order_relaxed) &&
           fold_record_hooks.load(std::memory_order_relaxed) != nullptr &&
           pass_draw_sink.load(std::memory_order_relaxed) == nullptr;
}

/// BB_GNM_READY_HOOK_SUMMARY may replace the word walk only where the word walk's whole state
/// effect is the one the summaries carry: the record-admission-only fold, on the submission
/// thread (the generation fields are the hook thread's), with no pass consumer, no probe shadow,
/// and the v2 capture. Anything else keeps the words.
bool SummaryFoldReady() noexcept {
    static const bool ready =
        SummaryMode() != 0 && capture_version.load(std::memory_order_relaxed) == 2 &&
        !capture_async.load(std::memory_order_relaxed) && AdmitOnlyApply() && !probe_ready_hooks &&
        pass_draw_sink.load(std::memory_order_relaxed) == nullptr &&
        pass_event_sink.load(std::memory_order_relaxed) == nullptr &&
        pass_task_sink.load(std::memory_order_relaxed) == nullptr;
    return ready;
}

bool GeomTessOn() noexcept {
    static const bool on = bb_env_on("BB_V2_READY_GEOM_TESS") != 0;
    return on;
}

/// The register effects of one PM4 packet. The command processor applies a register packet
/// whether or not the header is predicated.
void ApplyPacket(State& state, const u32* words, u32 op, u32 count, bool defaults_on_clear = false) {
    const bool admit_only = AdmitOnlyApply();
    const bool geom_tess = GeomTessOn();
    if (op == 0x12) { // CLEAR_STATE: the command processor resets every register.
        if (defaults_on_clear) {
            for (u32 i = 0; i < ITracked; ++i) {
                state.value[i] = capture_defaults[i];
                state.valid[i / 64] |= u64(1) << (i % 64);
                state.origin[i] = 1;
            }
            state.ps_ud_lib = 0xFFFF;
            state.vs_ud_lib = 0xFFFF;
            state.gs_ud_lib = 0xFFFF;
            state.es_ud_lib = 0xFFFF;
            state.hs_ud_lib = 0xFFFF;
            state.ls_ud_lib = 0xFFFF;
            state.stage_enable_invalidated = false;
            return;
        }
        CaptureNoteClear();
        state.Clear();
    } else if (record_admission_masks && (op == 0x77 || op == 0x5F)) {
        // SET_SH_REG_OFFSET / LOAD_SH_REG: only the record-admission shadow needs the scan's
        // InvalidateSh here. With the flag off the capture keeps its previous valid bits (the
        // pass/key consumers did not ask for the scan's mask semantics).
        state.valid.fill(0);
        state.ps_ud_lib = 0;
        state.vs_ud_lib = 0;
        state.gs_ud_lib = 0;
        state.es_ud_lib = 0;
        state.hs_ud_lib = 0;
        state.ls_ud_lib = 0;
    } else if (record_admission_masks && geom_tess && (op == 0x61 || op == 0x73)) {
        // LOAD_CONTEXT_REG / SET_CONTEXT_REG_INDIRECT: VGT_SHADER_STAGES_EN may have changed.
        state.stage_enable_invalidated = true;
    } else if (op == 0x76 || op == 0x69 || op == 0x79) {
        const u32 bank = op == 0x76 ? 0x2C00 : op == 0x69 ? 0xA000 : 0xC000;
        if (admit_only && bank != 0x2C00 && !(geom_tess && bank == 0xA000)) {
            return; // context/uconfig writes outside VGT_SHADER_STAGES_EN do not reach admission
        }
        for (u32 k = 0; k < count; ++k) {
            const u32 offset = words[1] + k;
            if (admit_only) {
                const u32 word = offset < 0x2000 ? bank + offset : offset;
                if (bank == 0x2C00 ? ShIndex(word) < 0 : word != 0xA2D5) {
                    continue; // outside SPI_SHADER_PGM/USER_DATA_xS and VGT_SHADER_STAGES_EN
                }
            }
            WriteBanked(state, bank, offset, words[2 + k]);
        }
    } else if (admit_only) {
        return; // draw/index writes feed only the pass record, which has no consumer here
    } else if (op == 0x2A) { // INDEX_TYPE: one value, the count field is zero
        WriteContext(state, 0xA29F, words[1]);
    } else if (op == 0x26 && count >= 1) { // INDEX_BASE: base low/high
        WriteContext(state, 0xA1FA, words[1]);
        WriteContextBits(state, 0xA1F9, words[2], 0xFFu);
    } else if (op == 0x2F) { // NUM_INSTANCES: one value
        WriteUconfig(state, 0xC24D, words[1]);
    } else if (op == 0x13) { // INDEX_BUFFER_SIZE: one value
        WriteUconfig(state, 0xC24C, words[1]);
    } else if (op == 0x27 && count >= 4) { // DRAW_INDEX_2: max size, base lo/hi, count, initiator
        WriteContext(state, 0xA1FA, words[2]);
        WriteContextBits(state, 0xA1F9, words[3], 0xFFu);
        WriteUconfig(state, 0xC24C, words[4]);
    } else if (op == 0x2D && count >= 1) { // DRAW_INDEX_AUTO
        WriteUconfig(state, 0xC24C, words[1]);
    } else if (op == 0x35 && count >= 3) { // DRAW_INDEX_OFFSET_2
        WriteUconfig(state, 0xC24C, words[3]);
    }
}

// ---- BB_V2_READY_ADMIT_RECORD: the record's libGnm provenance -------------------------------
//
// The scan marks a user-data word as library-written when the packet address (or a leading NOP
// run) was named by a set*InUserData hook; it Consume()s the ticket, so the admission shadow
// cannot peek at that table. Here the same hook calls insert into a separate, insertion-only set
// and the fold applies the same direct/NOP-run rule to its recorded user data. The set is only
// consulted while the flag is on.

constexpr u32 kRecordLibBucketsBase = 1 << 15;
constexpr u32 kRecordLibBucketsWide = 1 << 16;
constexpr u32 kRecordLibWaysBase = 4;
constexpr u32 kRecordLibWaysWide = 8;

/// BB_GNM_LIB_ADMIT_CONTRACTS records more lib-written packets per draw (one more stage of table
/// pointers each), so it gets a wider set. The default keeps the table it always had: the wide one
/// is only ever allocated, or touched, when the flag is on.
[[nodiscard]] bool RecordLibWide() noexcept {
#if !defined(BB_GNM_STATE_TEST)
    return BbGnmAdmitContracts::Enabled();
#else
    return false;
#endif
}

template <u32 Ways>
struct RecordLibBucketT {
    std::atomic<u64> addrs[Ways]{};
    std::atomic<u32> next{0};
};

template <u32 Buckets, u32 Ways>
struct RecordLibSet {
    using Bucket = RecordLibBucketT<Ways>;

    static Bucket* Table() {
        static Bucket* table = new Bucket[Buckets]();
        return table;
    }

    [[nodiscard]] static Bucket& At(u64 addr) {
        u64 h = (addr >> 2) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        return Table()[static_cast<u32>(h >> 32) & (Buckets - 1)];
    }

    [[nodiscard]] static bool Noted(u64 addr) {
        const Bucket& bucket = At(addr);
        for (u32 w = 0; w < Ways; ++w) {
            if (bucket.addrs[w].load(std::memory_order_acquire) == addr) {
                return true;
            }
        }
        return false;
    }

    static void Note(u64 addr) {
        Bucket& bucket = At(addr);
        for (u32 w = 0; w < Ways; ++w) {
            if (bucket.addrs[w].load(std::memory_order_relaxed) == addr) {
                return;
            }
        }
        const u32 way = bucket.next.fetch_add(1, std::memory_order_relaxed) % Ways;
        bucket.addrs[way].store(addr, std::memory_order_release);
    }
};

using RecordLibBase = RecordLibSet<kRecordLibBucketsBase, kRecordLibWaysBase>;
using RecordLibWideSet = RecordLibSet<kRecordLibBucketsWide, kRecordLibWaysWide>;

[[nodiscard]] bool RecordLibNoted(u64 guest_write_addr) {
    const u64 addr = guest_write_addr & 0xFFFFFFFFFFFFull;
    if (addr == 0) {
        return false;
    }
    return RecordLibWide() ? RecordLibWideSet::Noted(addr) : RecordLibBase::Noted(addr);
}

thread_local bool tls_fold_lib_nop = false;
thread_local u32 tls_fold_lib_nop_dwords = 0;

/// The bank-relative location of a SET_SH_REG word in the Ready scan's 0x200-word mirror: the
/// two 16-word user-data blocks after each stage's four-word program header.
void NoteRecordedLibWord(State& state, u32 index, bool from_lib) {
    const auto update = [&](u16& mask, u32 base) {
        const u16 bit = static_cast<u16>(1u << (index - base));
        mask = from_lib ? u16(mask | bit) : u16(mask & ~bit);
    };
    if (index >= 0x0C && index < 0x0C + 16) {
        update(state.ps_ud_lib, 0x0C);
    } else if (index >= 0x4C && index < 0x4C + 16) {
        update(state.vs_ud_lib, 0x4C);
    } else if (index >= 0x8C && index < 0x8C + 16) {
        update(state.gs_ud_lib, 0x8C);
    } else if (index >= 0xCC && index < 0xCC + 16) {
        update(state.es_ud_lib, 0xCC);
    } else if (index >= 0x10C && index < 0x10C + 16) {
        update(state.hs_ud_lib, 0x10C);
    } else if (index >= 0x14C && index < 0x14C + 16) {
        update(state.ls_ud_lib, 0x14C);
    }
}

void NoteFoldedProvenance(State& state, u64 packet, u32 op, const u32* words, u32 count) {
    if (op == 0x10) { // NOP: the scan's leading-NOP provenance window
        const u32 dwords = count + 2;
        if (RecordLibNoted(packet)) {
            tls_fold_lib_nop = true;
            tls_fold_lib_nop_dwords = dwords;
        } else if (tls_fold_lib_nop) {
            tls_fold_lib_nop_dwords += dwords;
            if (tls_fold_lib_nop_dwords > 16) {
                tls_fold_lib_nop = false;
                tls_fold_lib_nop_dwords = 0;
            }
        }
        return;
    }
    if (op == 0x3F) {
        // INDIRECT_BUFFER: the scan scans the called buffer with the NOP window still open and
        // does not close it over the caller's packet; the fold followed the same buffer already.
        return;
    }
    const bool from_lib = tls_fold_lib_nop || (op == 0x76 && RecordLibNoted(packet));
    tls_fold_lib_nop = false;
    tls_fold_lib_nop_dwords = 0;
    if (op == 0x76 && count != 0) { // SET_SH_REG
        const u32 first = words[1] & 0xFFFFu;
        if (first >= 0x200) {
            return;
        }
        for (u32 i = 0; i < count; ++i) {
            const u32 index = first + i;
            if (index >= 0x200) {
                break;
            }
            NoteRecordedLibWord(state, index, from_lib);
        }
    }
}

void ApplyPackets(State& state, u64 begin, u64 end) {
    if ((begin & 3) != 0 || end <= begin) {
        fold_stops.fetch_add(1, std::memory_order_relaxed);
        NoteFoldStop(0, 0);
        return;
    }
    for (u64 at = begin; at + 4 <= end;) {
        const auto* words = reinterpret_cast<const u32*>(at);
        const u32 header = words[0];
        if ((header >> 30) == 2) { // filler: the command processor skips one dword
            at += 4;
            continue;
        }
        if ((header >> 30) != 3 || at + 8 > end) {
            fold_stops.fetch_add(1, std::memory_order_relaxed);
            NoteFoldStop(1, header);
            return;
        }
        const u32 count = (header >> 16) & 0x3FFF;
        const u32 dwords = count + 2;
        if (at + u64(dwords) * 4 > end) {
            fold_stops.fetch_add(1, std::memory_order_relaxed);
            NoteFoldStop(2, header);
            return;
        }
        fold_packets.fetch_add(1, std::memory_order_relaxed);
        ApplyPacket(state, words, (header >> 8) & 0xFF, count);
        at += u64(dwords) * 4;
    }
}

constexpr u32 kSnapshotCountShadow = 1 << 17;
constexpr u32 kSnapshotCountProbe = 1 << 16;
u32 snapshot_count = kSnapshotCountShadow;
u32 snapshot_mask = kSnapshotCountShadow - 1;
constexpr u32 kProbes = 8;

struct Example {
    std::atomic<u32> has{0};
    std::atomic<u64> packet{0};
    std::atomic<u32> op{0};
    std::atomic<u32> index{0};
    std::atomic<u32> expected{0};
    std::atomic<u32> actual{0};
    std::atomic<u32> api_writer{0};
    std::atomic<u64> api_cb{0};
    std::atomic<u64> draw_cb{0};
};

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

struct GroupStat {
    std::atomic<u64> checks{0};
    std::atomic<u64> mismatches{0};
    std::atomic<u64> other_cb{0};
};

std::atomic<bool> enabled{false};
std::atomic<u64> compare_cb{0}; // the command buffer of the draw being compared (GPU thread)
std::unique_ptr<Snapshot[]> snapshots;
u16 user_data_base[16]{};
bool user_data_valid = false;

std::atomic<u64> api_draws{0};
std::atomic<u64> api_draws_no_packet{0};
std::atomic<u64> api_draws_never_compared{0};
std::atomic<u64> hook_cycles{0};
std::atomic<u64> hook_samples{0};
std::atomic<u64> user_data_applied{0};
std::atomic<u64> user_data_rejected{0};
std::atomic<u64> probe_calls{0};
std::atomic<u64> probe_fold_skipped{0};
std::atomic<u64> probe_dcb_miss{0};

std::atomic<u64> pm4_draws{0};
std::atomic<u64> compared{0};
std::atomic<u64> full_match{0};
std::atomic<u64> unmatched_pm4{0};
std::atomic<u64> unmatched_by_op[256];

GroupStat group_stats[GCount];
Example examples[GCount];

// ---- BB_GNM_READY_PROBE: field coverage of the draws BbGnmReady admitted -----------------------
struct ProbeStat {
    std::atomic<u64> draws{0};          ///< Ready draws with an API snapshot
    std::atomic<u64> full{0};           ///< every group known and equal (inheritance allowed)
    std::atomic<u64> full_strict{0};    ///< every group written on this command buffer
    std::atomic<u64> inherited{0};      ///< draws that needed a word from another command buffer
    std::atomic<u64> unmatched{0};      ///< Ready draws with no API snapshot (draw call not hooked)
    std::atomic<u64> group_complete[PGCount];
    std::atomic<u64> words_ok[PGCount];
    std::atomic<u64> words_inherited[PGCount];
    std::atomic<u64> words_default[PGCount]; ///< never written; PM4 has the reset value 0
    std::atomic<u64> words_unknown[PGCount];
    std::atomic<u64> words_mismatch[PGCount];
    std::atomic<u64> cause_inline[PGCount];  ///< draws with a word no API call wrote
    std::atomic<u64> cause_changed[PGCount]; ///< draws with a packet changed after the call
    std::atomic<u64> cause_writer[PGCount];  ///< draws with a known hooked writer that disagrees
    std::atomic<u64> full_without[PGCount];  ///< draws complete except for this one group
    /// Differing words by where the API value came from: hooked call on this buffer, another
    /// buffer (inheritance), a stream packet folded between calls.
    std::atomic<u64> mismatch_api[PGCount];
    std::atomic<u64> mismatch_inherited[PGCount];
    std::atomic<u64> mismatch_stream[PGCount];
    /// Differing words by who wrote the final PM4 value: no hooked writer (inline packet) or one.
    std::atomic<u64> mismatch_pm4_inline[PGCount];
    std::atomic<u64> mismatch_pm4_fn[PGCount];
    std::atomic<u64> mismatch_pm4_changed[PGCount];
    std::atomic<u64> word_unknown[ITracked];  ///< occurrences per tracked register
    std::atomic<u64> word_mismatch[ITracked];
    std::atomic<u64> word_unknown_pm4[ITracked][3]; ///< [inline, hooked, changed after the call]
    std::atomic<u64> word_mismatch_origin[ITracked][3]; ///< [API call, inherited, stream]
    std::atomic<u64> word_mismatch_pm4[ITracked][3];    ///< [inline, hooked, changed after the call]
};
ProbeStat probe_stat;

/// Per group, the tracked words that belong to it (ranges; program and user data interleave).
struct ProbeRange {
    u32 first;
    u32 count;
};
constexpr ProbeRange kProbeRanges[PGCount][4] = {
    {{0, 4}, {20, 4}, {0, 0}, {0, 0}},                     // PGProgram
    {{4, 16}, {24, 16}, {0, 0}, {0, 0}},                   // PGUserData
    {{IBlend, 8}, {IColorControl, 1}, {IBlendConst, 4}, {0, 0}}, // PGBlend
    {{IDepthControl, 1}, {IDepthExtra, 6}, {0, 0}, {0, 0}},      // PGDepth
    {{IDepthExtra + 6, 2}, {IRaster, 6}, {0, 0}, {0, 0}},        // PGRaster
    {{IPsConfig, int(kPsConfigTracked)}, {IPsInputs, int(kPsInputTracked)}, {0, 0}, {0, 0}}, // PGPsInterface
    {{IPrimitive, 1}, {IInstances, 1}, {IVgt, 5}, {IVgt + 6, 3}}, // PGVertex
    {{IColor, int(kColorTracked)}, {ITargetMask, 1}, {IShaderMask, 1}, {0, 0}}, // PGColorTargets
    {{IDepth, int(kDepthTracked)}, {0, 0}, {0, 0}, {0, 0}},      // PGDepthTarget
    {{IViewport, 6}, {IScissor, 2}, {IScissorExtra, 9}, {0, 0}}, // PGViewportScissor
    {{0, 0}, {0, 0}, {0, 0}, {0, 0}},                            // PGDrawArgs (special)
};

/// The probe group a tracked index belongs to (-1 for none).
int ProbeGroupOf(u32 index) {
    for (u32 group = 0; group < PGCount; ++group) {
        for (const ProbeRange& range : kProbeRanges[group]) {
            if (range.count != 0 && index >= range.first && index < range.first + range.count) {
                return int(group);
            }
        }
    }
    return -1;
}

/// The top API writers behind probe words that were missing or wrong (per draw, not per word).
/// (Defined after CauseStat below.)

constexpr u32 kProbeCauseInline = 1;
constexpr u32 kProbeCauseChanged = 2;
constexpr u32 kProbeCauseWriter = 4;
constexpr u32 kWriterChanged = 0xFFFFFFFFu;

/// The PM4 writer of a tracked word: 0 inline (no hooked writer), 1 a hooked function, 2 a
/// hooked function whose packet the game changed after the call.
u32 WriterClass(u32 writer) {
    return writer == 0 ? 0u : writer == kWriterChanged ? 2u : 1u;
}

void NoteProbeWriter(u32 writer, u32& seen_mask, u32* seen_writers, u32& seen_count,
                     u32& group_mask) {
    if (writer == 0) {
        seen_mask |= kProbeCauseInline;
        group_mask |= kProbeCauseInline;
        return;
    }
    if (writer == kWriterChanged) {
        seen_mask |= kProbeCauseChanged;
        group_mask |= kProbeCauseChanged;
        return;
    }
    seen_mask |= kProbeCauseWriter;
    group_mask |= kProbeCauseWriter;
    for (u32 i = 0; i < seen_count; ++i) {
        if (seen_writers[i] == writer) {
            return;
        }
    }
    if (seen_count < 8) {
        seen_writers[seen_count++] = writer;
    }
}

/// The draw packet's own arguments (the hook sees the packet the call wrote): validates the
/// API arguments where the call carries them, and counts what the call does not expose.
struct DrawArgStat {
    std::atomic<u64> count_checked{0};
    std::atomic<u64> count_bad{0};
    std::atomic<u64> addr_checked{0};
    std::atomic<u64> addr_bad{0};
    std::atomic<u64> offset_calls{0}; ///< drawIndexOffset: the count/offset live in the packet
};
DrawArgStat draw_args;

void CheckReadyDrawArgs(const Snapshot& snapshot, const u32* words) {
    const u32 op = snapshot.op;
    if (op == 0x2D) { // DRAW_INDEX_AUTO: header, count, initiator
        if (snapshot.kind == 1) {
            draw_args.count_checked.fetch_add(1, std::memory_order_relaxed);
            if (words[1] != snapshot.api_count) {
                draw_args.count_bad.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return;
    }
    if (op == 0x27) { // DRAW_INDEX_2: header, max size, base, address hi, count, initiator
        draw_args.count_checked.fetch_add(1, std::memory_order_relaxed);
        if (words[4] != snapshot.api_count) {
            draw_args.count_bad.fetch_add(1, std::memory_order_relaxed);
        }
        if (snapshot.kind == 2) {
            draw_args.addr_checked.fetch_add(1, std::memory_order_relaxed);
            const u64 addr = u64(words[2]) | (u64(words[3]) << 32);
            if ((snapshot.api_addr & ~u64(1)) != addr) {
                draw_args.addr_bad.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return;
    }
    if (op == 0x35) { // DRAW_INDEX_OFFSET_2: header, max size, offset, count, initiator
        draw_args.offset_calls.fetch_add(1, std::memory_order_relaxed);
    }
}


/// The PM4 packet that wrote each tracked register, and the API function behind it (0 when no
/// hooked call wrote that packet, 0xFFFFFFFF when it was changed after the call).
std::atomic<u32> reg_writer[ITracked];

constexpr u32 kCauseSlots = 128;
struct CauseStat {
    std::atomic<u32> writer{0};
    std::atomic<u64> count{0};
};
CauseStat causes[GCount][kCauseSlots];
CauseStat probe_causes[kCauseSlots];
std::atomic<u64> why[GCount][3]; // 0 not hooked, 1 hooked but the rule differs, 2 inline/CE

void StoreProbeWriter(u32 writer) {
    u32 slot = (writer * 2654435761u >> 19) & (kCauseSlots - 1);
    for (u32 probe = 0; probe < 4; ++probe, slot = (slot + 1) & (kCauseSlots - 1)) {
        CauseStat& cause = probe_causes[slot];
        u32 known = cause.writer.load(std::memory_order_relaxed);
        if (known == writer) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (known == 0 && cause.writer.compare_exchange_strong(known, writer)) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (probe == 3) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

u64 Mix(u64 value) {
    value ^= value >> 33;
    value *= 0xFF51AFD7ED558CCDull;
    value ^= value >> 33;
    return value;
}

u32 PacketHash(const u32* words, u32 count) {
    u32 hash = 2166136261u;
    for (u32 i = 0; i < count; ++i) {
        hash = (hash ^ words[i]) * 16777619u;
    }
    return hash;
}

bool IsDraw(u32 op) {
    switch (op) {
    case 0x24: // DRAW_INDIRECT
    case 0x25: // DRAW_INDEX_INDIRECT
    case 0x27: // DRAW_INDEX_2
    case 0x2C: // DRAW_INDIRECT_MULTI
    case 0x2D: // DRAW_INDEX_AUTO
    case 0x30: // DRAW_INDEX_MULTI_AUTO
    case 0x35: // DRAW_INDEX_OFFSET_2
    case 0x38: // DRAW_INDEX_INDIRECT_MULTI
    case 0x9D: // DRAW_INDEX_INDIRECT_COUNT_MULTI
        return true;
    default:
        return false;
    }
}

void RecordCause(Group group, u32 index) {
    const u32 writer = reg_writer[index].load(std::memory_order_relaxed);
    u32 slot = (writer * 2654435761u >> 19) & (kCauseSlots - 1);
    for (u32 probe = 0; probe < 4; ++probe, slot = (slot + 1) & (kCauseSlots - 1)) {
        CauseStat& cause = causes[group][slot];
        u32 known = cause.writer.load(std::memory_order_relaxed);
        if (known == writer) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (known == 0 && cause.writer.compare_exchange_strong(known, writer)) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (probe == 3) {
            cause.count.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const u32 category =
        writer == 0 || writer == kWriterChanged ? 2 : (WantsOffset(writer) ? 1 : 0);
    why[group][category].fetch_add(1, std::memory_order_relaxed);
}

void NoteExample(Group group, u64 packet, u32 op, u32 index, u32 expected, u32 actual) {
    Example& example = examples[group];
    if (example.has.exchange(1, std::memory_order_relaxed) == 0) {
        example.packet.store(packet, std::memory_order_relaxed);
        example.op.store(op, std::memory_order_relaxed);
        example.index.store(index, std::memory_order_relaxed);
        example.expected.store(expected, std::memory_order_relaxed);
        example.actual.store(actual, std::memory_order_relaxed);
        if (index < ITracked) {
            example.api_writer.store(api_writer[index].load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
            example.api_cb.store(api_cb[index].load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
        }
        example.draw_cb.store(compare_cb.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
    }
}

void StoreSnapshot(u64 packet, u64 hash, u32 op, u32 kind, u32 api_count, u64 api_addr, u64 cb,
                   const State& state) {
    u32 slot = u32(Mix(packet)) & snapshot_mask;
    for (u32 probe = 0; probe < kProbes; ++probe) {
        Snapshot& snapshot = snapshots[slot];
        const u32 seq = snapshot.seq.load(std::memory_order_relaxed);
        if (seq & 1) {
            slot = (slot + 1) & snapshot_mask;
            continue;
        }
        if (snapshot.packet != 0 && !snapshot.consumed) {
            api_draws_never_compared.fetch_add(1, std::memory_order_relaxed);
        }
        snapshot.seq.store(seq + 1, std::memory_order_relaxed);
        snapshot.packet = packet;
        snapshot.hash = hash;
        snapshot.api_addr = api_addr;
        snapshot.cb = cb;
        snapshot.api_count = api_count;
        snapshot.op = op;
        snapshot.kind = kind;
        snapshot.consumed = 0;
        snapshot.state = state;
        snapshot.seq.store(seq + 2, std::memory_order_release);
        api_draws.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    api_draws_no_packet.fetch_add(1, std::memory_order_relaxed);
}

bool FindSnapshot(u64 packet, u64 hash, Snapshot& out) {
    u32 slot = u32(Mix(packet)) & snapshot_mask;
    for (u32 probe = 0; probe < kProbes; ++probe) {
        Snapshot& snapshot = snapshots[slot];
        const u32 first = snapshot.seq.load(std::memory_order_acquire);
        if (first & 1) {
            slot = (slot + 1) & snapshot_mask;
            continue;
        }
        if (snapshot.packet == packet && snapshot.hash == hash) {
            out.packet = snapshot.packet;
            out.hash = snapshot.hash;
            out.api_addr = snapshot.api_addr;
            out.cb = snapshot.cb;
            out.api_count = snapshot.api_count;
            out.op = snapshot.op;
            out.kind = snapshot.kind;
            out.state = snapshot.state;
            if (snapshot.seq.load(std::memory_order_acquire) == first) {
                snapshot.consumed = 1;
                return true;
            }
        }
        slot = (slot + 1) & snapshot_mask;
    }
    return false;
}

struct DcbState {
    std::atomic<u32> used{0};
    u64 cb{};
    u64 last_end{};     // write pointer after the previous hooked call
    u64 fill_begin{};   // allocateFromCommandBuffer block, filled by the game afterwards
    u64 fill_end{};
    bool fill_pending{};
    State state;
    CaptureState capture; ///< BB_GNM_READY_CAPTURE: the buffer's delta log and draw markers
    CaptureGen v2[kCaptureGens]; ///< BB_GNM_READY_CAPTURE=shadow: call-written blocks and markers
    /// BB_GNM_READY_HOOK_SUMMARY: one summary log per generation, allocated on first use (the
    /// logs are large and most command buffers never ask for them).
    std::unique_ptr<CaptureSummaryLog[]> summaries;
};

void ResetSummary(CaptureGen& gen);

DcbState dcbs[64];

/// The hook thread's last command buffer: the 64-slot scan is the per-call cost the capture
/// path must not pay.
thread_local DcbState* tls_dcb = nullptr;
thread_local u64 tls_dcb_cb = 0;

DcbState* FindDcb(u64 cb) {
    if (tls_dcb != nullptr && tls_dcb_cb == cb && tls_dcb->used.load(std::memory_order_relaxed) != 0 &&
        tls_dcb->cb == cb) {
        return tls_dcb;
    }
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) != 0 && dcb.cb == cb) {
            tls_dcb = &dcb;
            tls_dcb_cb = cb;
            return &dcb;
        }
    }
    for (DcbState& dcb : dcbs) {
        u32 expected = 0;
        if (dcb.used.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            dcb.cb = cb;
            dcb.last_end = 0;
            dcb.fill_pending = false;
            dcb.state = State{}; // a fresh buffer may inherit the previous one's state
            ResetCapture(dcb.capture);
            if (dcb.summaries == nullptr) {
                dcb.summaries = std::make_unique<CaptureSummaryLog[]>(kCaptureGens);
            }
            for (CaptureGen& gen : dcb.v2) {
                gen.used.store(false, std::memory_order_relaxed);
                gen.extra_count = 0;
                gen.extra_pos = 0;
                gen.started = false;
                gen.state = State{};
                gen.summary = nullptr;
                ResetSummary(gen);
            }
            for (u32 g = 0; g < kCaptureGens; ++g) {
                dcb.v2[g].summary = &dcb.summaries[g];
                ResetSummary(dcb.v2[g]);
            }
            tls_dcb = &dcb;
            tls_dcb_cb = cb;
            return &dcb;
        }
    }
    return nullptr;
}

void ScanForDraw(DcbState& dcb, u64 before, u64 after, u32 kind, u32 api_count, u64 api_addr,
                 u32 writer) {
    if (after <= before || (after - before) < 8 || (after - before) > (1u << 14) ||
        (before & 3) != 0) {
        api_draws_no_packet.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // The range is what the function wrote: a draw call may put INDEX_TYPE/INDEX_BASE beside the
    // draw packet, and the draw packet itself carries the index base and count. The command
    // processor applies them in stream order, so the probe folds the whole range and takes the
    // snapshot at the draw packet (packets after it in the same call are rare and are not part of
    // the state the draw sees).
    write_origin = writer;
    write_origin_cb = dcb.cb;
    State snap_state;
    u64 snap_at = 0;
    u32 snap_hash = 0;
    u32 snap_op = 0;
    bool snap = false;
    for (u64 at = before; at + 8 <= after;) {
        const u32 header = *reinterpret_cast<const u32*>(at);
        if ((header >> 30) != 3) {
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > after) {
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        ApplyPacket(dcb.state, reinterpret_cast<const u32*>(at), op, words - 2);
        if (!snap && IsDraw(op)) {
            snap = true;
            snap_at = at;
            snap_op = op;
            snap_hash = PacketHash(reinterpret_cast<const u32*>(at), words);
            snap_state = dcb.state;
        }
        at += u64(words) * 4;
    }
    if (!snap) {
        api_draws_no_packet.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    StoreSnapshot(snap_at, snap_hash, snap_op, kind, api_count, api_addr, dcb.cb,
                  probe_ready_hooks ? EffectiveState(snap_state) : snap_state);
}

/// The register a setPointerInUserData/setVsharp.../setTsharp.../setSsharp... call writes.
/// The game's own 16-entry table maps its user-data slot to an SPI_SHADER_USER_DATA base.
bool UserDataRegister(u32 slot, u32 offset, u32& word) {
    if (!user_data_valid || slot >= 16) {
        return false;
    }
    const u32 reg = u32(user_data_base[slot]) + offset;
    if (ShIndex(reg) < 0) {
        return false;
    }
    word = reg;
    return true;
}

void RecordUserData(DcbState& dcb, u32 slot, u32 offset, const u32* values, u32 count) {
    u32 word = 0;
    if (!UserDataRegister(slot, offset, word)) {
        user_data_rejected.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    user_data_applied.fetch_add(1, std::memory_order_relaxed);
    for (u32 i = 0; i < count; ++i) {
        WriteSh(dcb.state, word + i, values[i]);
    }
}

std::atomic<u64> capture_base_bad{0};

/// Starts (or continues) the delta log of the buffer this hooked call writes to. `fresh` means
/// the call is the first of a new generation: its command buffer preamble has to be folded first.
CaptureState* CaptureBegin(DcbState& dcb, u64 cb, u64 before, bool& fresh, u64 offset) {
    fresh = false;
    u64 base = 0;
    // Gnm::CommandBuffer: +0x00 beginptr, +0x08 endptr, +0x10 cmdptr (SDK 1.75..4.00).
    std::memcpy(&base, reinterpret_cast<const void*>(cb), sizeof(base));
    if (base == 0 || before < base || before - base > (1u << 26)) {
        if (capture_base_bad.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr, "capture: fn %#07llx cb %#llx begin %#llx cmd %#llx\n",
                         (unsigned long long)offset, (unsigned long long)cb,
                         (unsigned long long)base, (unsigned long long)before);
        }
        return nullptr;
    }
    CaptureState& cap = dcb.capture;
    if (cap.base != base || cap.submitted || before < cap.next) {
        // A new generation: the buffer was reset or is now written again after its submission.
        cap.base = base;
        cap.next = before;
        cap.log_count = 0;
        cap.draw_count = 0;
        cap.overflow.store(false, std::memory_order_relaxed);
        cap.submitted = false;
        ++cap.generation;
        dcb.fill_pending = false; // a block of the previous generation is not this buffer's
        dcb.last_end = 0;         // the preamble is folded explicitly, not as a gap
        fresh = true;
    }
    return &cap;
}

/// Folds a hooked call's own written range and marks the draw packets it wrote. Capture mode
/// folds every call, so the API setters need no hand-written cases: their packets are the state.
void RecordCallCapture(DcbState& dcb, u64 cb, u64 offset, const u64* args, u64 before, u64 after) {
    bool fresh = false;
    CaptureState* const cap = CaptureBegin(dcb, cb, before, fresh, offset);
    capture_sink = cap;
    write_origin = kFoldedWriter;
    write_origin_cb = cb;
    if (fresh && before > cap->base) {
        // The packets the game wrote before its first hooked call: scissor and window setup live
        // in the preamble, and no call reports them.
        ApplyPackets(dcb.state, cap->base, before);
    }
    if (dcb.fill_pending) {
        const u64 begin = dcb.fill_begin;
        const u64 end = dcb.fill_end;
        dcb.fill_pending = false;
        ApplyPackets(dcb.state, begin, end);
    }
    if (dcb.last_end != 0 && before >= dcb.last_end && before - dcb.last_end <= (1u << 20)) {
        // Packets between two hooked calls (an inline setter, a prebuilt block): the stream is
        // the authority, so fold them in stream order before the call's own packets.
        ApplyPackets(dcb.state, dcb.last_end, before);
    }
    const u32 kind = CaptureDrawKind(offset);
    u32 api_count = 0;
    u64 api_addr = 0;
    if (kind == 1 || kind == 2 || kind == 3) {
        api_count = u32(args[1]);
    }
    if (kind == 2) {
        api_addr = args[2];
    }
    if (after > before && after - before <= (1u << 20) && (before & 3) == 0) {
        for (u64 at = before; at + 8 <= after;) {
            const u32 header = *reinterpret_cast<const u32*>(at);
            if ((header >> 30) != 3) {
                break;
            }
            const u32 words = ((header >> 16) & 0x3FFF) + 2;
            if (words < 2 || at + u64(words) * 4 > after) {
                break;
            }
            const u32 op = (header >> 8) & 0xFF;
            ApplyPacket(dcb.state, reinterpret_cast<const u32*>(at), op, words - 2);
            if (cap != nullptr && kind != 0 && IsDraw(op) && at >= cap->base &&
                at - cap->base <= (1u << 26)) {
                if (cap->draw_count < kCaptureDraws) {
                    CaptureDraw& draw = cap->draws[cap->draw_count++];
                    draw.packet = at;
                    draw.addr = api_addr;
                    draw.count = api_count;
                    draw.log_pos = cap->log_count; // the packet's own writes are included
                    draw.op = u16(op);
                    draw.kind = u8(kind);
                } else {
                    cap->overflow.store(true, std::memory_order_relaxed);
                }
            }
            at += u64(words) * 4;
        }
    } else if (after > before) {
        capture_ranges_skipped.fetch_add(1, std::memory_order_relaxed);
    }
    dcb.last_end = after;
    if (cap != nullptr && after > cap->next) {
        cap->next = after;
    }
    capture_sink = nullptr;
}

void RecordCallCaptureV2(DcbState& dcb, u64 cb, u64 offset, const u64* args, u64 before,
                         u64 after);

void RecordCallImpl(u64 offset, u64 cb, const u64* args, u64 before, u64 after) {
    DcbState* dcb = FindDcb(cb);
    if (dcb == nullptr) {
        if (probe_ready_hooks) {
            probe_dcb_miss.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    if (capture_enabled.load(std::memory_order_relaxed)) {
        if (capture_version.load(std::memory_order_relaxed) == 1) {
            RecordCallCapture(*dcb, cb, offset, args, before, after);
        } else {
            RecordCallCaptureV2(*dcb, cb, offset, args, before, after);
        }
        return;
    }
    // A block the game reserved and filled after the call is complete by now.
    if (dcb->fill_pending) {
        const u64 begin = dcb->fill_begin;
        const u64 end = dcb->fill_end;
        dcb->fill_pending = false;
        write_origin = kFoldedWriter;
        write_origin_cb = cb;
        ApplyPackets(dcb->state, begin, end);
    }
    // Packets written between two hooked calls (a setter that is not hooked, an inline fill):
    // the command stream is the authority, so fold them into the state in stream order.
    if (dcb->last_end != 0 && before >= dcb->last_end && before - dcb->last_end <= (1u << 20)) {
        write_origin = kFoldedWriter;
        write_origin_cb = cb;
        ApplyPackets(dcb->state, dcb->last_end, before);
    }
    if (probe_ready_hooks) {
        // BB_GNM_READY_PROBE: every hooked command buffer method is a capture point; the packets
        // the call wrote are the API's own state writes, so fold them verbatim. Draw calls only
        // publish the snapshot (the draw packet itself is not state a recorder has to replay).
        write_origin = u32(offset);
        write_origin_cb = cb;
        probe_calls.fetch_add(1, std::memory_order_relaxed);
        switch (offset) {
        case 0x10760c0: { // allocateFromCommandBuffer: the caller fills the block later
            const u32 shift = u32(args[2]) & 31;
            const u64 size = (u64(args[1]) + 3) & ~u64(3);
            const u64 align = shift <= 16 ? u64(1) << shift : 0;
            const u64 begin = align != 0 ? (before + 8 + align - 1) & ~(align - 1) : 0;
            if (begin >= before + 8 && size != 0 && size <= (1u << 16) && begin + size <= after) {
                dcb->fill_begin = begin;
                dcb->fill_end = begin + size;
                dcb->fill_pending = true;
            }
            dcb->last_end = after;
            return;
        }
        case 0x10740a0: // drawIndex (indices copied into the command buffer)
            ScanForDraw(*dcb, before, after, 3, u32(args[1]), 0, u32(offset));
            dcb->last_end = after;
            return;
        case 0x10741b0: // drawIndexAuto
            ScanForDraw(*dcb, before, after, 1, u32(args[1]), 0, u32(offset));
            dcb->last_end = after;
            return;
        case 0x1074360: // drawIndex
            ScanForDraw(*dcb, before, after, 2, u32(args[1]), args[2], u32(offset));
            dcb->last_end = after;
            return;
        case 0x1074420: // drawIndexOffset
            ScanForDraw(*dcb, before, after, 4, 0, 0, u32(offset));
            dcb->last_end = after;
            return;
        default:
            if (after > before && after - before <= (1u << 20) && (before & 3) == 0) {
                ApplyPackets(dcb->state, before, after);
            } else if (after > before) {
                probe_fold_skipped.fetch_add(1, std::memory_order_relaxed);
            }
            dcb->last_end = after;
            return;
        }
    }
    write_origin = u32(offset);
    write_origin_cb = cb;
    [&] {
    switch (offset) {
    case 0x10760c0: { // allocateFromCommandBuffer: the caller fills the returned block later
        const u32 shift = u32(args[2]) & 31;
        const u64 size = (u64(args[1]) + 3) & ~u64(3);
        const u64 align = shift <= 16 ? u64(1) << shift : 0;
        const u64 begin = align != 0 ? (before + 8 + align - 1) & ~(align - 1) : 0;
        if (begin >= before + 8 && size != 0 && size <= (1u << 16) && begin + size <= after) {
            dcb->fill_begin = begin;
            dcb->fill_end = begin + size;
            dcb->fill_pending = true;
        }
        return;
    }
    case 0x1076420: { // setUserData(slot, offset, value): one dword
        const u32 value = u32(args[3]);
        RecordUserData(*dcb, u32(args[1]), u32(args[2]), &value, 1);
        return;
    }
    // Direct draws: store the state snapshot under the draw packet's guest address.
    case 0x10740a0: // drawIndex (indices copied into the command buffer)
        ScanForDraw(*dcb, before, after, 3, u32(args[1]), 0, u32(offset));
        return;
    case 0x10741b0: // drawIndexAuto
        ScanForDraw(*dcb, before, after, 1, u32(args[1]), 0, u32(offset));
        return;
    case 0x1074360: // drawIndex
        ScanForDraw(*dcb, before, after, 2, u32(args[1]), args[2], u32(offset));
        return;
    case 0x1074420: // drawIndexOffset
        ScanForDraw(*dcb, before, after, 4, 0, 0, u32(offset));
        return;

    // setVsShader/updateVsShader(dcb, vs_regs, modifier): the driver's PGM_LO/HI/RSRC1/RSRC2.
    case 0x1075480:
    case 0x10754f0:
        RecordVsShader(dcb->state, reinterpret_cast<const u32*>(args[1]), u32(args[2]));
        return;

    // User data: pointer (the 64-bit value itself), V# (4 dwords), T# (8), S# (4).
    case 0x1076390: {
        const u32 values[2] = {u32(args[3]), u32(args[3] >> 32)};
        RecordUserData(*dcb, u32(args[1]), u32(args[2]), values, 2);
        return;
    }
    case 0x10761a0:
        RecordUserData(*dcb, u32(args[1]), u32(args[2]),
                       reinterpret_cast<const u32*>(args[3]), 4);
        return;
    case 0x1076240:
        RecordUserData(*dcb, u32(args[1]), u32(args[2]),
                       reinterpret_cast<const u32*>(args[3]), 8);
        return;
    case 0x10762f0:
        RecordUserData(*dcb, u32(args[1]), u32(args[2]),
                       reinterpret_cast<const u32*>(args[3]), 4);
        return;

    case 0x10738b0: { // setRenderTarget(slot, target)
        const u32 slot = u32(args[1]);
        if (slot >= 8) {
            return;
        }
        const auto* target = reinterpret_cast<const u32*>(args[2]);
        if (target != nullptr && target[0] != 0) {
            for (u32 i = 0; i < kColorRegs; ++i) {
                WriteContext(dcb->state, kColorBase + slot * kColorStride + i, target[i]);
            }
        } else {
            // The API only clears CB_COLORn_CMASK for an empty target; the other words stay.
            WriteContext(dcb->state, kColorBase + slot * kColorStride + 4, 0);
        }
        return;
    }
    case 0x10739b0: { // setDepthRenderTarget(target)
        const auto* target = reinterpret_cast<const u32*>(args[1]);
        const bool present = target != nullptr &&
                             (target[3] != 0 || ((target[6] >> 11) & 0x7FF) != 0);
        if (!present) {
            WriteContext(dcb->state, 0xA010, 0);
            WriteContext(dcb->state, 0xA011, 0);
            return;
        }
        for (u32 i = 0; i < 8; ++i) {
            WriteContext(dcb->state, 0xA010 + i, target[i]);
        }
        WriteContext(dcb->state, 0xA00F, target[11]);
        WriteContext(dcb->state, 0xA002, target[8]);
        WriteContext(dcb->state, 0xA005, target[9]);
        WriteContext(dcb->state, 0xA2AF, target[10]);
        return;
    }

    case 0x1073090: // setBlendControl(slot, value)
        WriteContext(dcb->state, 0xA1E0 + (u32(args[1]) & 7), u32(args[2]) & 0xFFFF1FFFu);
        return;
    case 0x1073320: { // setCbControl(mode, value)
        const u32 value = ((u32(args[2]) << 16) & 0xFF0000u) | ((u32(args[1]) << 4) & 0x70u);
        WriteContext(dcb->state, 0xA202, value);
        return;
    }
    case 0x10733a0: // setDepthStencilControl(value)
        WriteContext(dcb->state, 0xA200, u32(args[1]) & 0xC07007FFu);
        return;
    case 0x10734c0: // setDepthStencilDisable()
        WriteContext(dcb->state, 0xA200, 0);
        return;
    case 0x1072fd0: // setRenderTargetMask(mask)
        WriteContext(dcb->state, 0xA08E, u32(args[1]));
        return;
    case 0x1073fe0: // setPrimitiveType(type)
        WriteUconfig(dcb->state, 0xC242, u32(args[1]) & 0x3Fu);
        return;
    case 0x1075370: // setNumInstances(count)
        WriteUconfig(dcb->state, 0xC24D, u32(args[1]));
        return;
    case 0x1076790: { // setScreenScissor(left, top, right, bottom)
        const u32 tl = (u32(args[1]) & 0xFFFFu) | ((u32(args[2]) & 0xFFFFu) << 16);
        const u32 br = (u32(args[3]) & 0xFFFFu) | ((u32(args[4]) & 0xFFFFu) << 16);
        WriteContext(dcb->state, 0xA00C, tl);
        WriteContext(dcb->state, 0xA00D, br);
        return;
    }
    case 0x10765e0: { // setViewport(index, scale/offset, z range)
        if (u32(args[1]) != 0 || args[2] == 0 || args[3] == 0) {
            return;
        }
        const auto* first = reinterpret_cast<const u32*>(args[2]);
        const auto* second = reinterpret_cast<const u32*>(args[3]);
        WriteContext(dcb->state, 0xA10F, first[0]);
        WriteContext(dcb->state, 0xA110, second[0]);
        WriteContext(dcb->state, 0xA111, first[1]);
        WriteContext(dcb->state, 0xA112, second[1]);
        WriteContext(dcb->state, 0xA113, first[2]);
        WriteContext(dcb->state, 0xA114, second[2]);
        return;
    }
    default:
        return;
    }
    }();
    dcb->last_end = after;
}

// ---- capture: submission stitching, the compact record table and the comparison --------------

/// The state the previous submitted command buffer left (submission order, not API order).
State stitched_context;

struct CaptureStat {
    std::atomic<u64> ready_draws{0}; ///< Ready-admitted draws that reached the GPU thread
    std::atomic<u64> compared{0};    ///< ... with a compact capture record
    std::atomic<u64> no_record{0};   ///< ... without one
    std::atomic<u64> no_record_unready{0}; ///< ... the fold saw before the scan decided
    std::atomic<u64> no_record_unfolded{0}; ///< ... the fold never walked
    std::atomic<u64> no_record_other_stamp{0}; ///< ... the packet has a record under another stamp
    std::atomic<u64> full{0};        ///< every admission field equal
    std::atomic<u64> full_strict{0}; ///< every field equal and known (no default-0 assumption)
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
CaptureStat capture_stat;

u64 RecordedProgramAddress(const State& state, u32 first);

void ApplyCaptureEntry(State& state, u64 entry) {
    const u32 index = u32(entry >> 32);
    if (index == kCaptureEntryClear) {
        // CLEAR_STATE: the command processor reloads its own defaults, not zeros.
        for (u32 i = 0; i < ITracked; ++i) {
            state.value[i] = capture_defaults[i];
            state.valid[i / 64] |= u64(1) << (i % 64);
            state.origin[i] = 1;
        }
        state.stage_enable_invalidated = false;
        return;
    }
    if (index >= ITracked) {
        return;
    }
    state.Set(index, u32(entry));
}

void CopyRecordedStageUd(const State& state, u32 sh_base, u16 lib, std::array<u32, 16>& ud,
                         u16& valid_out, u16& lib_out) {
    valid_out = 0;
    for (u32 i = 0; i < 16; ++i) {
        if (state.Has(sh_base + 4 + i)) {
            ud[i] = state.value[sh_base + 4 + i];
            valid_out |= static_cast<std::uint16_t>(1u << i);
        }
    }
    lib_out = lib;
}

/// The admission verdict's inputs of one draw: active stages' program addresses and user data with
/// the fold's valid bits and the libGnm provenance mask. Shared by the compact record and the
/// record admission (BB_V2_READY_SCAN_OFF_CAPTURED), so both read the same words.
BbResources::RecordedDrawState RecordedStateOf(const State& state, u64 dcb_lo = 0, u64 dcb_hi = 0,
                                               u64 ib_lo = 0, u64 ib_hi = 0) {
    BbResources::RecordedDrawState admission;
    admission.ps_pgm = RecordedProgramAddress(state, ISh);
    CopyRecordedStageUd(state, ISh, state.ps_ud_lib, admission.ps_ud, admission.ps_valid,
                        admission.ps_lib);
    const bool geom_tess = GeomTessOn();
    admission.stage_enable =
        geom_tess && state.Has(IDepthExtra + 7) ? state.value[IDepthExtra + 7] : 0u;
    admission.stage_enable_known = !geom_tess || !state.stage_enable_invalidated;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    const auto mode = static_cast<Vgt>(admission.stage_enable);
    if (geom_tess && mode == Vgt::LsHs) {
        admission.vs_pgm = RecordedProgramAddress(state, IShLs);
        CopyRecordedStageUd(state, IShLs, state.ls_ud_lib, admission.vs_ud, admission.vs_valid,
                            admission.vs_lib);
        admission.aux_pgm[0] = RecordedProgramAddress(state, IShHs);
        CopyRecordedStageUd(state, IShHs, state.hs_ud_lib, admission.aux_ud[0],
                            admission.aux_valid[0], admission.aux_lib[0]);
        admission.aux_pgm[1] = RecordedProgramAddress(state, ISh + kShBlockWords);
        CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, admission.aux_ud[1],
                            admission.aux_valid[1], admission.aux_lib[1]);
    } else if (geom_tess && mode == Vgt::EsGs) {
        admission.vs_pgm = RecordedProgramAddress(state, IShEs);
        CopyRecordedStageUd(state, IShEs, state.es_ud_lib, admission.vs_ud, admission.vs_valid,
                            admission.vs_lib);
        admission.aux_pgm[0] = RecordedProgramAddress(state, IShGs);
        CopyRecordedStageUd(state, IShGs, state.gs_ud_lib, admission.aux_ud[0],
                            admission.aux_valid[0], admission.aux_lib[0]);
    } else {
        admission.vs_pgm = RecordedProgramAddress(state, ISh + kShBlockWords);
        CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, admission.vs_ud,
                            admission.vs_valid, admission.vs_lib);
    }
#if !defined(BB_GNM_STATE_TEST)
    if (BbGnmAdmitContracts::Enabled()) {
        admission.dcb_lo = dcb_lo;
        admission.dcb_hi = dcb_hi;
        admission.ib_lo = ib_lo;
        admission.ib_hi = ib_hi;
    }
#else
    (void)dcb_lo, (void)dcb_hi, (void)ib_lo, (void)ib_hi;
#endif
    return admission;
}

/// One compact record per Ready-admitted draw: the admission verdict's inputs and the draw's
/// own arguments. The full State is not copied (the table holds 262144 slots instead of 4096).
void PublishCaptureRecord(const CaptureDraw& draw, u64 packet, u64 stamp,
                          const BbResources::RecordedDrawState& admission, bool& refused) {
    const u64 cost0 = __rdtsc();
    CaptureRecord record;
    record.packet = packet;
    record.stamp = stamp;
    record.index_addr = draw.addr;
    record.count = draw.count;
    record.op = draw.op;
    record.kind = draw.kind;
    record.admission = admission;
    const bool published = RecordTable::Publish(record);
    capture_record_cycles.fetch_add(__rdtsc() - cost0, std::memory_order_relaxed);
    capture_record_calls.fetch_add(1, std::memory_order_relaxed);
    if (!published) {
        refused = true;
        capture_publish_full.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    capture_published.fetch_add(1, std::memory_order_relaxed);
}

/// One admission word of a compact record against the command processor's register file. A
/// word no submission ever wrote is unknown: it counts as a match only where the hardware also
/// has the reset value 0 (`strict` stays false), the same default rule the probe used.
bool CheckCaptureWord(bool has, u32 recorded, u32 index, const u32* regs, u32 group, bool& ok,
                      bool& strict) {
    const u32 actual = regs[TrackedWord(index)];
    if (!has) {
        if (actual == 0) {
            capture_stat.words_default[group].fetch_add(1, std::memory_order_relaxed);
            strict = false;
            return true;
        }
        capture_stat.words_unknown[group].fetch_add(1, std::memory_order_relaxed);
        capture_stat.word_unknown[index].fetch_add(1, std::memory_order_relaxed);
        ok = false;
        strict = false;
        return false;
    }
    if (recorded != actual) {
        capture_stat.words_mismatch[group].fetch_add(1, std::memory_order_relaxed);
        capture_stat.word_mismatch[index].fetch_add(1, std::memory_order_relaxed);
        ok = false;
        strict = false;
        return false;
    }
    capture_stat.words_ok[group].fetch_add(1, std::memory_order_relaxed);
    return true;
}

u64 ProgramAddressFromRegs(const u32* regs, u32 first) {
    const u64 lo = u64(regs[TrackedWord(first)]);
    const u64 hi = u64(regs[TrackedWord(first + 1)] & 0xFFu);
    return (lo | (hi << 32)) << 8;
}

/// Diagnostics only: a record with this packet address under any stamp (a key or a re-use
/// mismatch rather than a missing draw call). Scans the table; call for a few misses.
bool FindCaptureRecordAnyStamp(u64 packet) {
    return RecordTable::FindAnyStamp(packet);
}


// ---- v2 capture: the hook learns the written block and the draw calls' packets -----------------
std::atomic<u64> capture_gen_serial{0};
std::atomic<u64> capture_v2_new_gens{0};
std::atomic<u64> capture_v2_evicted{0};
std::atomic<u64> capture_v2_markers{0};
std::atomic<u64> capture_v2_marker_miss{0};
std::atomic<u64> capture_v2_no_gen{0};
std::atomic<u64> capture_v2_fold_stops{0};
std::atomic<u64> capture_v2_prefix_skips{0};
std::atomic<u64> capture_v2_extra_folds{0};
std::atomic<u64> capture_v2_ib_folds{0};
std::atomic<u64> capture_v2_draws{0};
std::atomic<u64> capture_v2_nomarker{0};
std::atomic<u64> capture_v2_gen_bad{0};
std::atomic<u64> capture_v2_folds{0};
std::atomic<u64> capture_v2_indirect{0};
// BB_GNM_READY_HOOK_SUMMARY: the hook's recording and the fold's use of the summaries.
std::atomic<u64> capture_summary_calls{0};
std::atomic<u64> capture_summary_ops{0};
std::atomic<u64> capture_summary_bad[kSummaryBadCount];
std::atomic<u64> capture_summary_miss[kSummaryMissCount];
std::atomic<u64> capture_summary_folds{0};
std::atomic<u64> capture_summary_tails{0};
std::atomic<u64> capture_summary_compared{0};
std::atomic<u64> capture_summary_draw_diff[4]; // missing / extra / state / opcode
// Diagnostics while the v2 path is being brought up: a few bounded samples of the decisions.
std::atomic<u64> capture_v2_gen_shown{0};
std::atomic<u64> capture_v2_lookup_shown{0};
std::atomic<u64> capture_v2_miss_shown{0};

/// BB_GNM_READY_HOOK_SUMMARY=shadow|1 (latch): shadow compares the summaries with the word walk
/// and publishes nothing; 1 folds the summaries instead of the words (the words remain the
/// fallback for a range no summary covers). Off: no hook cost, the word path byte for byte.
u32 SummaryMode() noexcept {
    static const u32 mode = [] {
        const char* value = bb_env("BB_GNM_READY_HOOK_SUMMARY");
        if (value == nullptr || value[0] == '\0') {
            return 0u;
        }
        if (std::strcmp(value, "shadow") == 0) {
            return 1u;
        }
        return bb_env_on("BB_GNM_READY_HOOK_SUMMARY") != 0 ? 2u : 0u;
    }();
    return mode;
}

void ResetSummary(CaptureGen& gen) {
    if (gen.summary != nullptr) {
        gen.summary->count = 0;
        gen.summary->bad = false;
    }
    gen.summary_pos = 0;
    gen.summary_pos_at = 0;
    gen.summary_at = 0;
    gen.summary_next_at = 0;
}

void MarkSummaryBad(CaptureGen& gen, SummaryBad why) {
    if (gen.summary != nullptr) {
        gen.summary->bad = true;
    }
    capture_summary_bad[why].fetch_add(1, std::memory_order_relaxed);
}

// The hook-side provenance window, the same rule NoteFoldedProvenance applies on the fold: a NOP
// packet named by a set*InUserData ticket leaves the window open for up to 16 dwords, any other
// packet closes it. Kept on the recording thread, which sees the calls in stream order.
thread_local bool tls_hook_lib_nop = false;
thread_local u32 tls_hook_lib_nop_dwords = 0;

/// Parses one hooked call's range (still in L1/L2: the hook just wrote it) and appends its summary.
/// Only KEEP_IN_SYNC: SummaryApply in the fold must apply exactly what this describes.
void RecordCallSummary(CaptureGen& gen, u64 before, u64 after) {
    CaptureSummaryLog* const log = gen.summary;
    if (log == nullptr || log->bad) {
        return;
    }
    if (after <= before || (before & 3) != 0 || after - before > (1u << 16)) {
        MarkSummaryBad(gen, kSummaryBadType);
        return;
    }
    if (log->count != 0 && gen.summary_next_at != before) {
        // An address the hook never saw between two calls (an unhooked method, a filled-later
        // block): the summary would silently skip its writes.
        MarkSummaryBad(gen, kSummaryBadGap);
        return;
    }
    const bool first = log->count == 0;
    u32 pos = log->count + 2; // w0 span, w1 op count, written last
    if (pos > kSummaryWords) {
        MarkSummaryBad(gen, kSummaryBadOverflow);
        return;
    }
    u32 ops = 0;
    // The pending SH group: index -> value, the UD indices it wrote, and their lib bits.
    u32 vals[40];
    u64 have = 0;
    u32 written_ud = 0;
    u32 lib_ud = 0;

    const auto flush_sh = [&]() -> bool {
        if (have == 0) {
            return true;
        }
        u32 runs = 0;
        u32 values = 0;
        for (u32 i = 0; i < 40;) {
            if (((have >> i) & 1u) == 0) {
                ++i;
                continue;
            }
            ++runs;
            while (i < 40 && ((have >> i) & 1u) != 0) {
                ++i;
                ++values;
            }
        }
        const u32 payload = 3 + runs + values;
        if (pos + 1 + payload > kSummaryWords || ops >= kSummaryOpCount) {
            MarkSummaryBad(gen, kSummaryBadOverflow);
            return false;
        }
        u32* const w = log->words + pos;
        w[0] = 1u | (payload << 8);
        w[1] = runs;
        w[2] = written_ud;
        w[3] = lib_ud;
        u32 o = 4;
        for (u32 i = 0; i < 40;) {
            if (((have >> i) & 1u) == 0) {
                ++i;
                continue;
            }
            const u32 run_first = i;
            while (i < 40 && ((have >> i) & 1u) != 0) {
                ++i;
            }
            w[o++] = run_first | ((i - run_first) << 8);
            for (u32 k = run_first; k < i; ++k) {
                w[o++] = vals[k];
            }
        }
        pos += 1 + payload;
        ++ops;
        have = 0;
        written_ud = 0;
        lib_ud = 0;
        return true;
    };
    const auto emit_simple = [&](u32 kind) -> bool {
        if (pos + 1 > kSummaryWords || ops >= kSummaryOpCount) {
            MarkSummaryBad(gen, kSummaryBadOverflow);
            return false;
        }
        log->words[pos++] = kind;
        ++ops;
        return true;
    };

    bool ok = true;
    u64 at = before;
    while (at + 8 <= after && ok) {
        const u32 header = *reinterpret_cast<const u32*>(at);
        if ((header >> 30) == 2) { // filler dword: no state effect and no provenance
            at += 4;
            continue;
        }
        if ((header >> 30) != 3) {
            MarkSummaryBad(gen, kSummaryBadType);
            ok = false;
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > after) {
            MarkSummaryBad(gen, kSummaryBadType);
            ok = false;
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (op == 0x3F) { // INDIRECT_BUFFER: the word walk follows the called buffer
            MarkSummaryBad(gen, kSummaryBadIndirect);
            ok = false;
            break;
        }
        if (op == 0x10) { // NOP: the scan's leading-NOP provenance window
            const u32 dwords = words;
            if (RecordLibNoted(at)) {
                tls_hook_lib_nop = true;
                tls_hook_lib_nop_dwords = dwords;
            } else if (tls_hook_lib_nop) {
                tls_hook_lib_nop_dwords += dwords;
                if (tls_hook_lib_nop_dwords > 16) {
                    tls_hook_lib_nop = false;
                    tls_hook_lib_nop_dwords = 0;
                }
            }
            at += u64(words) * 4;
            continue;
        }
        const bool from_lib = tls_hook_lib_nop || (op == 0x76 && RecordLibNoted(at));
        tls_hook_lib_nop = false;
        tls_hook_lib_nop_dwords = 0;
        if (op == 0x76 && words >= 2) { // SET_SH_REG: the words the admission reads
            const u32 first_raw = *reinterpret_cast<const u32*>(at + 4) & 0xFFFFu;
            const u32 count = words - 2;
            const u32* const body = reinterpret_cast<const u32*>(at + 8);
            // The word path (NoteFoldedProvenance) assigns no provenance to a packet whose
            // address is absolute (first >= 0x200): the scan's InvalidateSh does not name it.
            // The values still land; the lib bits must stay as they were.
            const bool lib_form = first_raw < 0x200;
            for (u32 k = 0; k < count; ++k) {
                const u32 raw = first_raw + k;
                const u32 word = first_raw < 0x2000 ? 0x2C00u + raw : raw;
                const int index = ShIndex(word);
                if (index < 0) {
                    continue; // a SH register outside the recorded blocks
                }
                if (index >= 40) {
                    if (GeomTessOn()) {
                        MarkSummaryBad(gen, kSummaryBadType);
                        ok = false;
                        break;
                    }
                    continue;
                }
                vals[index] = body[k];
                have |= u64(1) << index;
                if (!lib_form) {
                    continue;
                }
                if (index >= 4 && index < 20) {
                    written_ud |= 1u << (index - 4);
                    if (from_lib) {
                        lib_ud |= 1u << (index - 4);
                    } else {
                        lib_ud &= ~(1u << (index - 4));
                    }
                } else if (index >= 24 && index < 40) {
                    written_ud |= 1u << (16 + index - 24);
                    if (from_lib) {
                        lib_ud |= 1u << (16 + index - 24);
                    } else {
                        lib_ud &= ~(1u << (16 + index - 24));
                    }
                }
            }
        } else if (GeomTessOn() && op == 0x69 && words >= 2) { // SET_CONTEXT_REG: check 0xA2D5
            const u32 first_raw = *reinterpret_cast<const u32*>(at + 4) & 0xFFFFu;
            const u32 count = words - 2;
            const u32 first_word = first_raw < 0x2000 ? 0xA000u + first_raw : first_raw;
            if (first_word <= 0xA2D5u && 0xA2D5u < first_word + count) {
                MarkSummaryBad(gen, kSummaryBadType);
                ok = false;
                break;
            }
        } else if (GeomTessOn() && (op == 0x61 || op == 0x73)) {
            MarkSummaryBad(gen, kSummaryBadType);
            ok = false;
            break;
        } else if (op == 0x12) { // CLEAR_STATE
            if (!flush_sh() || !emit_simple(3)) {
                ok = false;
                break;
            }
        } else if (op == 0x77 || op == 0x5F) { // SET_SH_REG_OFFSET / LOAD_SH_REG
            if (!flush_sh() || !emit_simple(4)) {
                ok = false;
                break;
            }
        } else if (IsDraw(op)) {
            if (!flush_sh()) {
                ok = false;
                break;
            }
            if (pos + 4 > kSummaryWords || ops >= kSummaryOpCount) {
                MarkSummaryBad(gen, kSummaryBadOverflow);
                ok = false;
                break;
            }
            log->words[pos++] = 2u | (3u << 8);
            log->words[pos++] = u32(at);
            log->words[pos++] = u32(at >> 32);
            log->words[pos++] = op;
            ++ops;
        }
        at += u64(words) * 4;
    }
    if (!ok) {
        return;
    }
    if (at != after) {
        MarkSummaryBad(gen, kSummaryBadType);
        return;
    }
    if (!flush_sh()) {
        return;
    }
    // The word path's NOP window (16 dwords after a NOP the scan named) lives on the fold
    // thread and spans submissions. A summary replayed instead of the words must hand the
    // window over: one op carries it when the call ends with the window open; a call without
    // the op closes it, exactly as its last non-NOP packet would have.
    if (tls_hook_lib_nop) {
        if (pos + 2 > kSummaryWords || ops >= kSummaryOpCount) {
            MarkSummaryBad(gen, kSummaryBadOverflow);
            return;
        }
        log->words[pos++] = 5u | (1u << 8);
        log->words[pos++] = tls_hook_lib_nop_dwords;
        ++ops;
    }
    log->words[log->count] = u32(after - before);
    log->words[log->count + 1] = ops | ((pos - log->count) << 8);
    log->count = pos;
    if (first) {
        gen.summary_at = before;
        gen.summary_pos = 0;
        gen.summary_pos_at = before;
    }
    gen.summary_next_at = after;
    capture_summary_calls.fetch_add(1, std::memory_order_relaxed);
    capture_summary_ops.fetch_add(ops, std::memory_order_relaxed);
}

/// The block a call wrote. The header's begin (+0x00) is the block start while it is current;
/// when the engine has already reserved the next 256-KiB block it points ahead of the write
/// pointer, and the write still belongs to the previous generation.
CaptureGen* FindCaptureGen(DcbState& dcb, u64 before, u64 after, u64 hdr) {
    CaptureGen* best = nullptr;
    for (CaptureGen& gen : dcb.v2) {
        if (!gen.used.load(std::memory_order_acquire)) {
            continue;
        }
        if (before >= gen.lo && before <= gen.hi + (1u << 20)) {
            if (best == nullptr || gen.generation > best->generation) {
                best = &gen;
            }
        }
    }
    if (best != nullptr) {
        const bool moved = hdr != 0 && hdr > best->base && before >= hdr &&
                           hdr - best->base >= (1u << 16);
        if (!moved) {
            return best;
        }
    }
    CaptureGen* gen = nullptr;
    for (CaptureGen& slot : dcb.v2) {
        if (!slot.used.load(std::memory_order_acquire)) {
            gen = &slot;
            break;
        }
    }
    if (gen == nullptr) {
        gen = &dcb.v2[0];
        for (CaptureGen& slot : dcb.v2) {
            if (slot.generation < gen->generation) {
                gen = &slot;
            }
        }
        capture_v2_evicted.fetch_add(1, std::memory_order_relaxed);
    }
    gen->used.store(false, std::memory_order_relaxed);
    gen->extra_count = 0;
    gen->extra_pos = 0;
    gen->started = false;
    gen->state = State{};
    ResetSummary(*gen);
    gen->generation = capture_gen_serial.fetch_add(1, std::memory_order_relaxed) + 1;
    u64 base = 0;
    if (hdr != 0 && hdr <= before && before - hdr <= (1u << 24)) {
        base = hdr;
    } else {
        // The header is ahead: the calls write the block below it. The engine's blocks start on
        // the 256-KiB grid, 0x10 bytes in (observed on every block of this SDK).
        base = (before & ~u64(0x3FFFF)) | 0x10;
    }
    if (base == 0 || base > before) {
        capture_v2_gen_bad.fetch_add(1, std::memory_order_relaxed);
        base = before & ~u64(3);
    }
    gen->base = base;
    gen->lo = before;
    gen->hi = after;
    gen->cursor = base;
    gen->used.store(true, std::memory_order_release);
    capture_v2_new_gens.fetch_add(1, std::memory_order_relaxed);
    if (capture_v2_gen_shown.fetch_add(1, std::memory_order_relaxed) < 24) {
        std::fprintf(stderr,
                     "capture: v2 gen %llu hdr %#llx before %#llx after %#llx base %#llx "
                     "range %#llx..%#llx evicted %d\n",
                     (unsigned long long)gen->generation, (unsigned long long)hdr,
                     (unsigned long long)before, (unsigned long long)after,
                     (unsigned long long)base, (unsigned long long)gen->lo,
                     (unsigned long long)gen->hi, int(best != nullptr));
    }
    return gen;
}

void RecordCallCaptureV2(DcbState& dcb, u64 cb, u64 offset, const u64* args, u64 before,
                         u64 after) {
    if (before < 0x10000) {
        // The call initialised the command buffer (its cmdptr was unset) or the read failed:
        // there is no written stream to fold, and a block starting at zero would make the
        // submission fold read address zero. The next call starts the block.
        capture_v2_no_gen.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    u64 hdr = 0;
    if (cb != 0) {
        std::memcpy(&hdr, reinterpret_cast<const void*>(cb), sizeof(hdr));
    }
#if !defined(BB_GNM_STATE_TEST)
    const bool admit_contracts = BbGnmAdmitContracts::Enabled();
    if (admit_contracts && hdr != 0 && after > hdr && after - hdr <= (1u << 18) &&
        (before < hdr || before > after)) {
        // libGnm rolled over to a new 256 KiB DCB block inside this method call: the packets
        // written by the call start at `hdr` (+0x00 beginptr), not at the pre-rollover `before`.
        before = hdr;
    }
#endif
    CaptureGen* const gen = FindCaptureGen(dcb, before, after, hdr);
    if (gen == nullptr) {
        capture_v2_no_gen.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (before < gen->lo) {
        gen->lo = before;
    }
    if (after > gen->hi) {
        gen->hi = after;
    }
#if !defined(BB_GNM_STATE_TEST)
    if (admit_contracts && offset != 0x10760c0) {
        // Every SET_SH_REG packet emitted by a hooked libGnm CommandBuffer method (including
        // setVsShader/setPsShader/setUserData/setUserDataRegion and post-rollover packets) is
        // authored by libGnm, so mark its exact packet address before summary/fold runs.
        for (u64 at = before; at + 8 <= after;) {
            const u32 header = *reinterpret_cast<const u32*>(at);
            if ((header >> 30) == 2) {
                at += 4;
                continue;
            }
            if ((header >> 30) != 3) {
                break;
            }
            const u32 words = ((header >> 16) & 0x3FFF) + 2;
            if (words < 2 || at + u64(words) * 4 > after) {
                break;
            }
            const u32 op = (header >> 8) & 0xFF;
            if (op == 0x76) {
                NoteLibSetReg(at);
                BbGnmReady::NoteLibSetReg(at);
            }
            at += u64(words) * 4;
        }
    }
#endif
    if (SummaryMode() != 0) {
        RecordCallSummary(*gen, before, after);
    }
    // Every hooked call may have written a draw packet: the game emits draws from methods the
    // probe's offset list does not know, and a state setter can carry one inside its range. The
    // call's own offset only supplies the arguments of the four draws the SDK names.
    const u32 kind = CaptureDrawKind(offset);
    u32 api_count = 0;
    u64 api_addr = 0;
    if (kind == 1 || kind == 2 || kind == 3) {
        api_count = u32(args[1]);
    }
    if (kind == 2) {
        api_addr = args[2];
    }
    for (u64 at = before; at + 8 <= after;) {
        const u32 header = *reinterpret_cast<const u32*>(at);
        if ((header >> 30) != 3) {
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > after) {
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (IsDraw(op)) {
            // The marker is global: the generation may be evicted before its block is submitted.
            MarkDrawPacket(at, op, kind, api_count, api_addr);
            capture_v2_markers.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        at += u64(words) * 4;
    }
    if (offset == 0x10760c0) { // allocateFromCommandBuffer: the caller fills the block later
        const u32 shift = u32(args[2]) & 31;
        const u64 size = (u64(args[1]) + 3) & ~u64(3);
        const u64 align = shift <= 16 ? u64(1) << shift : 0;
        const u64 begin = align != 0 ? (before + 8 + align - 1) & ~(align - 1) : 0;
#if !defined(BB_GNM_STATE_TEST)
        if (admit_contracts && begin >= before + 8 && size != 0 && size <= (1u << 20) &&
            begin + size <= after) {
            BbGnmAdmitContracts::NoteCbAllocSlice(begin, static_cast<u32>(size));
        }
#endif
        if (begin >= before + 8 && size != 0 && size <= (1u << 16) && begin + size <= after &&
            gen->extra_count < kCaptureExtras) {
            CaptureExtra& extra = gen->extras[gen->extra_count++];
            extra.at = after;
            extra.begin = begin;
            extra.end = begin + size;
        }
        // The block is filled by the game after the call: its writes never reach the hook, so a
        // summary of this generation would silently miss them.
        if (SummaryMode() != 0) {
            MarkSummaryBad(*gen, kSummaryBadAllocate);
        }
    }
}

// ---- v2 capture: the submission folds the call-written stream ---------------------------------

struct SubmissionPublish;

/// Folds one submitted range. False when part of it was not walked (a fold stop, a bad block
/// start): the caller then marks the submission uncaptured. A chain end and the submission's end
/// are normal stops, not failures.
bool FoldCaptureRange(CaptureGen& gen, u64 begin, u64 end, u64 publish_lo, u64 publish_hi,
                      u64 stamp, ReadyLookup ready_lookup, bool move_cursor, int depth,
                      bool executed, const u8* read_base, u64 guest_base,
                      SubmissionPublish* published = nullptr, bool prof = false,
                      SkipDrawFn skip_draw = nullptr);

/// BB_GNM_READY_HOOK_SUMMARY=shadow: the word walk reports each draw to the summary shadow.
void ShadowCompareDraw(u64 at, u32 op, const BbResources::RecordedDrawState& draw);

/// The register the program address of a stage is built from: SPI_SHADER_PGM_LO/HI, 40 bits of
/// 256-byte units (the same encoding as Gcn::ShaderProgram::Address).
u64 RecordedProgramAddress(const State& state, u32 first) {
    const u64 lo = state.Has(first) ? u64(state.value[first]) : 0;
    const u64 hi = state.Has(first + 1) ? u64(state.value[first + 1] & 0xFFu) : 0;
    return (lo | (hi << 32)) << 8;
}

/// A non-draw packet's part in the recorded pass stream. The task classes mirror what the command
/// processor turns into task packets (raster_pipe.cpp hands those to the pool's NoteTask): the
/// fold can only name the raw packet, so the consumer and stage B are compared per draw.
bool ClassifyPassEvent(const u32* packet, u32 op, u32 count, PassEvent& out) {
    switch (op) {
    case 0x10: // NOP: the driver's flip and marker payloads
        if (count < 1) {
            return false;
        }
        if (packet[1] == BbCp::NopPayload::PatchedFlip) {
            out.cls = PassEventTask;
            out.boundary = true;
            return true;
        }
        if (packet[1] == BbCp::NopPayload::MarkerPush ||
            packet[1] == BbCp::NopPayload::MarkerPop ||
            packet[1] == BbCp::NopPayload::ColorMarkerPush) {
            out.cls = PassEventLabel;
            return true;
        }
        return false;
    case 0x12: // CLEAR_STATE: the hardware defaults, which usually move the target registers
        out.cls = PassEventClear;
        return true;
    case 0x15: // DISPATCH_DIRECT
    case 0x16: // DISPATCH_INDIRECT
        out.cls = PassEventDispatch;
        return true;
    case 0x24: // DRAW_INDIRECT
    case 0x25: // DRAW_INDEX_INDIRECT
    case 0x2C: // DRAW_INDIRECT_MULTI
    case 0x30: // DRAW_INDEX_MULTI_AUTO
    case 0x38: // DRAW_INDEX_INDIRECT_MULTI
    case 0x9D: // DRAW_INDEX_INDIRECT_COUNT_MULTI
        // Not a direct draw the record replays; the pass ends here on stage B too.
        out.cls = PassEventIndirect;
        return true;
    case 0x46: { // EVENT_WRITE: cp_graphics only queues a task for the occlusion events
        const auto event = BbCp::EventWrite::From(packet + 1, count);
        if (event.Type() == BbCp::EventWrite::SoVgtStreamoutFlush ||
            event.Index() != BbCp::EventWrite::IndexZpassDone ||
            (event.Type() != BbCp::EventWrite::PixelPipeStatDump &&
             event.Type() != BbCp::EventWrite::ZpassDone)) {
            out.cls = PassEventBarrier;
            return true;
        }
        // The task exists only while the port translates occlusion queries; otherwise the
        // counters are written on the command processor's thread and no packet reaches the
        // draw pipe. The consumer knows the mode and decides.
        out.cls = PassEventZpass;
        return true;
    }
    case 0x47: // EVENT_WRITE_EOP
    case 0x48: // EVENT_WRITE_EOS
        out.cls = PassEventTask;
        out.boundary = true;
        return true;
    case 0x39: { // MEM_SEMAPHORE: only a signal becomes a task; a wait spins on the CPU
        const auto semaphore = BbCp::MemSemaphore::From(packet + 1, count);
        if (!semaphore.Signals()) {
            return false;
        }
        out.cls = PassEventTask;
        out.boundary = true;
        return true;
    }
    case 0x50: { // DMA_DATA: cp_graphics skips one register destination
        const auto dma = BbCp::DmaData::From(packet + 1, count);
        if (dma.DstLow() == 0x3022C) {
            return false;
        }
        out.cls = PassEventTask;
        return true;
    }
    case 0x37: // WRITE_DATA
    case 0x40: // COPY_DATA
        out.cls = PassEventTask;
        return true;
    case 0x49: // RELEASE_MEM
    case 0x58: // ACQUIRE_MEM
    case 0x3C: // WAIT_REG_MEM
        out.cls = PassEventBarrier;
        return true;
    default:
        return false;
    }
}

/// Fills the consumer's draw record from the folded state. Split from the sink call so the
/// BB_PASS_RECORD_WORKERS queue can build the draw on the fold thread and install its verdict
/// (the pool's admitted bit) when the submission settles.
void BuildPassDraw(const State& state, u64 packet, u64 stamp, u32 op, const u32* words,
                   bool ready, PassDraw& draw) {
    draw.packet = packet;
    draw.stamp = stamp;
    draw.ready = ready;
    draw.ps_pgm = RecordedProgramAddress(state, ISh);
    const bool geom_tess = GeomTessOn();
    draw.stage_enable = state.Has(IDepthExtra + 7) ? state.value[IDepthExtra + 7] : 0u;
    draw.ls_hs_config = state.Has(ILsHsConfig) ? state.value[ILsHsConfig] : 0u;
    draw.stage_enable_known = !geom_tess || !state.stage_enable_invalidated;
    using Vgt = Gcn::ShaderStageEnable::VgtStages;
    const auto mode = static_cast<Vgt>(draw.stage_enable);
    if (geom_tess && mode == Vgt::LsHs) {
        draw.vs_pgm = RecordedProgramAddress(state, IShLs);
        draw.aux_pgm[0] = RecordedProgramAddress(state, IShHs);
        draw.aux_pgm[1] = RecordedProgramAddress(state, ISh + kShBlockWords);
    } else if (geom_tess && mode == Vgt::EsGs) {
        draw.vs_pgm = RecordedProgramAddress(state, IShEs);
        draw.aux_pgm[0] = RecordedProgramAddress(state, IShGs);
        draw.aux_pgm[1] = 0;
    } else {
        draw.vs_pgm = RecordedProgramAddress(state, ISh + kShBlockWords);
        draw.aux_pgm = {};
    }
    draw.color_mask = state.Has(ITargetMask) ? state.value[ITargetMask] : 0;
    for (u32 i = 0; i < 8 * 11; ++i) {
        draw.color[i] = state.Has(IColor + i) ? state.value[IColor + i] : 0;
    }
    for (u32 i = 0; i < 8; ++i) {
        draw.depth[i] = state.Has(IDepth + i) ? state.value[IDepth + i] : 0;
        draw.blend[i] = state.Has(IBlend + i) ? state.value[IBlend + i] : 0;
    }
    draw.color_control = state.Has(IColorControl) ? state.value[IColorControl] : 0;
    draw.shader_mask = state.Has(IShaderMask) ? state.value[IShaderMask] : 0;
    draw.primitive = state.Has(IPrimitive) ? state.value[IPrimitive] : 0;
    for (u32 i = 0; i < 6; ++i) {
        draw.raster[i] = state.Has(IRaster + i) ? state.value[IRaster + i] : 0;
    }
    if (pass_extended.load(std::memory_order_relaxed) && words != nullptr) {
        // BB_GNM_READY_CAPTURE_KEY: the registers the graphics pipeline key names that the pass
        // cut did not need, and the draw's own arguments from the packet.
        const auto word = [&](u32 index) { return state.Has(index) ? state.value[index] : 0; };
        draw.color_export_format = word(IPsConfig + 7); // SPI_SHADER_COL_FORMAT
        draw.depth_render_override = word(IDepthExtra + 1); // DB_RENDER_OVERRIDE
        draw.stage_enable = word(IDepthExtra + 7);          // VGT_SHADER_STAGES_EN
        draw.ls_hs_config = word(ILsHsConfig);              // VGT_LS_HS_CONFIG
        for (u32 i = 0; i < 8; ++i) {
            draw.depth_extra[i] = word(IDepthExtra + i);
            draw.ps_config[i] = word(IPsConfig + i);
        }
        for (u32 i = 0; i < 9; ++i) {
            draw.vgt[i] = word(IVgt + i);
        }
        draw.op = op;
        switch (op) {
        case 0x27: // DRAW_INDEX_2: max size, base lo, base hi (8 bits), count, initiator
            draw.index_addr = u64(words[2]) | (u64(words[3] & 0xFF) << 32);
            draw.count = words[4];
            break;
        case 0x2D: // DRAW_INDEX_AUTO: count, initiator
            draw.count = words[1];
            break;
        case 0x35: // DRAW_INDEX_OFFSET_2: max size, index offset, count, initiator
            draw.index_offset = words[2];
            draw.count = words[3];
            break;
        default:
            break;
        }
    }
    if (pass_admit.load(std::memory_order_relaxed)) {
        // BB_V2_READY_ADMIT_RECORD: the verdict reads active stages' user data and provenance.
        CopyRecordedStageUd(state, ISh, state.ps_ud_lib, draw.ps_ud, draw.ps_ud_valid,
                            draw.ps_ud_lib);
        draw.aux_ud_valid = {};
        draw.aux_ud_lib = {};
        if (geom_tess && mode == Vgt::LsHs) {
            CopyRecordedStageUd(state, IShLs, state.ls_ud_lib, draw.vs_ud, draw.vs_ud_valid,
                                draw.vs_ud_lib);
            CopyRecordedStageUd(state, IShHs, state.hs_ud_lib, draw.aux_ud[0], draw.aux_ud_valid[0],
                                draw.aux_ud_lib[0]);
            CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, draw.aux_ud[1],
                                draw.aux_ud_valid[1], draw.aux_ud_lib[1]);
        } else if (geom_tess && mode == Vgt::EsGs) {
            CopyRecordedStageUd(state, IShEs, state.es_ud_lib, draw.vs_ud, draw.vs_ud_valid,
                                draw.vs_ud_lib);
            CopyRecordedStageUd(state, IShGs, state.gs_ud_lib, draw.aux_ud[0], draw.aux_ud_valid[0],
                                draw.aux_ud_lib[0]);
        } else {
            CopyRecordedStageUd(state, ISh + kShBlockWords, state.vs_ud_lib, draw.vs_ud,
                                draw.vs_ud_valid, draw.vs_ud_lib);
        }
    }
}

void PublishPassDraw(const State& state, u64 packet, u64 stamp, u32 op, const u32* words,
                     bool ready) {
    PassDrawSink sink = pass_draw_sink.load(std::memory_order_relaxed);
    if (sink == nullptr) {
        return;
    }
    PassDraw draw;
    BuildPassDraw(state, packet, stamp, op, words, ready, draw);
    const u64 t0 = __rdtsc();
    sink(draw);
    pass_sink_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
    pass_draws_published.fetch_add(1, std::memory_order_relaxed);
}

/// BB_PASS_RECORD_WORKERS: the submission's pass events and draws, in the fold's order. The
/// verdict is a hole here (`ready` is filled from the pool's admitted bit at the settle): a pass
/// draw carries the verdict's `ready`, so the fold cannot publish before the workers answer.
struct PendingPassEntry {
    PassEvent event;
    PassDraw draw;
    std::uint32_t draw_index = 0;
    bool is_draw = false;
};
struct PendingPassSubmission {
    u64 stamp = 0;
    std::uint32_t draws = 0;
    /// BB_PASS_RECORD_STREAM: the entries before `cursor` are already published; a prefix flush
    /// moves the next run and advances the cursor instead of erasing from the vector's head.
    std::size_t cursor = 0;
    std::vector<PendingPassEntry> entries;
};
std::mutex pass_pending_mutex;
std::vector<PendingPassSubmission> pass_pending;

PendingPassSubmission& PendingPassFor(u64 stamp) {
    for (PendingPassSubmission& submission : pass_pending) {
        if (submission.stamp == stamp) {
            return submission;
        }
    }
    pass_pending.emplace_back();
    pass_pending.back().stamp = stamp;
    return pass_pending.back();
}

void QueuePassEvent(u64 stamp, const PassEvent& event) {
    std::lock_guard lock{pass_pending_mutex};
    PendingPassSubmission& submission = PendingPassFor(stamp);
    PendingPassEntry entry;
    entry.event = event;
    submission.entries.push_back(entry);
}

u32 QueuePassDraw(u64 stamp, const PassDraw& draw) {
    std::lock_guard lock{pass_pending_mutex};
    PendingPassSubmission& submission = PendingPassFor(stamp);
    const u32 index = submission.draws++;
    PendingPassEntry entry;
    entry.draw = draw;
    entry.draw_index = index;
    entry.is_draw = true;
    submission.entries.push_back(entry);
    return index;
}

void PublishPassEvent(const PassEvent& event) {
    PassEventSink sink = pass_event_sink.load(std::memory_order_relaxed);
    if (sink == nullptr) {
        return;
    }
    sink(event);
    pass_events_published.fetch_add(1, std::memory_order_relaxed);
}

void CompareCaptureDraw(const CaptureRecord& record, const u32* words, const u32* regs) {
    capture_stat.compared.fetch_add(1, std::memory_order_relaxed);
    const BbResources::RecordedDrawState& admission = record.admission;
    bool full = true;
    bool strict = true;
    { // The two program addresses the admission derives the stage hashes from.
        bool ok = true;
        bool ok_strict = true;
        const auto check_pgm = [&](u64 recorded, u32 first) {
            const u64 actual = ProgramAddressFromRegs(regs, first);
            if (recorded == 0) {
                if (actual == 0) {
                    capture_stat.words_default[PGProgram].fetch_add(1, std::memory_order_relaxed);
                    ok_strict = false;
                    return;
                }
                capture_stat.words_unknown[PGProgram].fetch_add(1, std::memory_order_relaxed);
                ok = false;
                ok_strict = false;
                return;
            }
            if (recorded != actual) {
                capture_stat.words_mismatch[PGProgram].fetch_add(1, std::memory_order_relaxed);
                ok = false;
                ok_strict = false;
                return;
            }
            capture_stat.words_ok[PGProgram].fetch_add(1, std::memory_order_relaxed);
        };
        using Vgt = Gcn::ShaderStageEnable::VgtStages;
        const auto mode = static_cast<Vgt>(admission.stage_enable);
        check_pgm(admission.ps_pgm, ISh);
        if (mode == Vgt::LsHs) {
            check_pgm(admission.vs_pgm, IShLs);
            check_pgm(admission.aux_pgm[0], IShHs);
            check_pgm(admission.aux_pgm[1], ISh + kShBlockWords);
        } else if (mode == Vgt::EsGs) {
            check_pgm(admission.vs_pgm, IShEs);
            check_pgm(admission.aux_pgm[0], IShGs);
        } else {
            check_pgm(admission.vs_pgm, ISh + kShBlockWords);
        }
        if (!ok) {
            full = false;
        } else {
            capture_stat.group_complete[PGProgram].fetch_add(1, std::memory_order_relaxed);
        }
        if (!ok_strict) {
            strict = false;
        }
    }
    { // Active stages' user data: the words the verdict resolves T#/S# and roots from.
        bool ok = true;
        bool ok_strict = true;
        using Vgt = Gcn::ShaderStageEnable::VgtStages;
        const auto mode = static_cast<Vgt>(admission.stage_enable);
        const u32 vs_sh = mode == Vgt::LsHs   ? IShLs
                          : mode == Vgt::EsGs ? IShEs
                                              : (ISh + kShBlockWords);
        for (u32 i = 0; i < 16; ++i) {
            CheckCaptureWord((admission.ps_valid >> i) & 1u, admission.ps_ud[i], ISh + 4 + i, regs,
                             PGUserData, ok, ok_strict);
            CheckCaptureWord((admission.vs_valid >> i) & 1u, admission.vs_ud[i], vs_sh + 4 + i,
                             regs, PGUserData, ok, ok_strict);
            if (mode == Vgt::LsHs) {
                CheckCaptureWord((admission.aux_valid[0] >> i) & 1u, admission.aux_ud[0][i],
                                 IShHs + 4 + i, regs, PGUserData, ok, ok_strict);
                CheckCaptureWord((admission.aux_valid[1] >> i) & 1u, admission.aux_ud[1][i],
                                 ISh + kShBlockWords + 4 + i, regs, PGUserData, ok, ok_strict);
            } else if (mode == Vgt::EsGs) {
                CheckCaptureWord((admission.aux_valid[0] >> i) & 1u, admission.aux_ud[0][i],
                                 IShGs + 4 + i, regs, PGUserData, ok, ok_strict);
            }
        }
        if (!ok) {
            full = false;
        } else {
            capture_stat.group_complete[PGUserData].fetch_add(1, std::memory_order_relaxed);
        }
        if (!ok_strict) {
            strict = false;
        }
    }
    { // The draw's own arguments the libGnm call passed against the submitted packet.
        bool ok = true;
        capture_stat.args_checked.fetch_add(1, std::memory_order_relaxed);
        if (record.kind == 1 && record.op == 0x2D &&
            record.count != words[1]) { // DRAW_INDEX_AUTO: count
            ok = false;
        }
        if (record.kind == 2 && record.op == 0x27) { // drawIndex: count and address
            if (record.count != words[4]) {
                ok = false;
            }
            if ((record.index_addr & ~u64(1)) != (u64(words[2]) | (u64(words[3]) << 32))) {
                ok = false;
            }
        }
        if (record.kind == 3 && record.op == 0x27 && record.count != words[4]) {
            ok = false; // drawIndex with copied indices: the count the call passed
        }
        if (!ok) {
            capture_stat.args_bad.fetch_add(1, std::memory_order_relaxed);
            full = false;
        } else {
            capture_stat.group_complete[PGDrawArgs].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (full) {
        capture_stat.full.fetch_add(1, std::memory_order_relaxed);
    }
    if (strict) {
        capture_stat.full_strict.fetch_add(1, std::memory_order_relaxed);
    }
}

struct SubmissionPublish {
    std::uint64_t ready = 0;   ///< draws Ready at fold: each must get a record
    std::uint64_t records = 0; ///< records published
    bool refused = false;
};

void PublishCaptureAt(CaptureGen& gen, u64 packet, u32 op, u64 stamp, bool ready,
                      ReadyLookup ready_lookup, SubmissionPublish* published) {
    CaptureDraw draw;
    draw.packet = packet;
    draw.op = u16(op);
    if (const CaptureMarker* marker = FindMarker(packet)) {
        draw.addr = marker->addr;
        draw.count = marker->count;
        draw.kind = marker->kind;
    } else {
        capture_v2_nomarker.fetch_add(1, std::memory_order_relaxed);
    }
    capture_draws.fetch_add(1, std::memory_order_relaxed);
    capture_v2_draws.fetch_add(1, std::memory_order_relaxed);
    if (ready) {
        if (published != nullptr) {
            ++published->ready;
        }
        bool refused = false;
        PublishCaptureRecord(draw, packet, stamp, RecordedStateOf(gen.state), refused);
        if (published != nullptr) {
            if (refused) {
                published->refused = true;
            } else {
                ++published->records;
            }
        }
    } else {
        RecordTable::NoteUnready(packet, stamp);
        capture_lookup_false.fetch_add(1, std::memory_order_relaxed);
        const u64 lshown = capture_v2_lookup_shown.fetch_add(1, std::memory_order_relaxed);
        if (lshown < 8 || (lshown >= 20000 && lshown < 20008)) {
            std::fprintf(stderr,
                         "capture: v2 lookup false at %#llx op %#x stamp %llu no-stamp %d marker "
                         "%d gen %llu range %#llx..%#llx cursor %#llx\n",
                         (unsigned long long)packet, (unsigned)op, (unsigned long long)stamp,
                         ready_lookup != nullptr ? int(ready_lookup(packet, 0)) : -1,
                         int(FindMarker(packet) != nullptr),
                         (unsigned long long)gen.generation, (unsigned long long)gen.lo,
                         (unsigned long long)gen.hi, (unsigned long long)gen.cursor);
        }
    }
}

/// BB_PASS_RECORD_WORKERS: the fold queues its pass events and draws per submission instead of
/// publishing them; the admission pool publishes them in submission order, each draw with its
/// verdict, right before the done signal (see FlushPassPrefix).
bool PassRecordWorkersOn() noexcept {
    static const bool on = bb_env_on("BB_PASS_RECORD_WORKERS") != 0;
    return on;
}

/// BB_V2_READY_ADMIT_WORKERS: the verdicts of this fold go to the worker pool, so the fold only
/// snapshots each draw. A pass sink would make the record's `ready` wait for the pool, so it
/// keeps the synchronous path unless BB_PASS_RECORD_WORKERS queues the pass stream with it.
bool AdmitWorkersOn(const FoldRecordHooks* hooks) noexcept {
    return hooks != nullptr && hooks->admit_workers != nullptr &&
           hooks->enqueue_draw != nullptr && hooks->end_submission != nullptr &&
           hooks->admit_workers(hooks->ctx) &&
           (pass_draw_sink.load(std::memory_order_relaxed) == nullptr || PassRecordWorkersOn());
}

bool FoldCaptureRange(CaptureGen& gen, u64 begin, u64 end, u64 publish_lo, u64 publish_hi,
                      u64 stamp, ReadyLookup ready_lookup, bool move_cursor, int depth,
                      bool executed, const u8* read_base, u64 guest_base,
                      SubmissionPublish* published, bool prof,
                      SkipDrawFn skip_draw) {
    // The words of the submitted buffer may live in the command processor's copy: packet
    // addresses stay guest addresses, the bytes are read at read_base + (address - guest_base).
    const auto read_at = [&](u64 at) {
        return read_base != nullptr ? read_base + (at - guest_base)
                                    : reinterpret_cast<const u8*>(at);
    };
    const FoldRecordHooks* const hooks = FoldRecordHooksInstalled();
    const bool admit_workers = AdmitWorkersOn(hooks);
    // BB_PASS_RECORD_WORKERS: with a pass consumer, the fold queues its events and draws; the
    // pool publishes them (with the verdicts) in submission order at the settle.
    const bool pass_workers =
        admit_workers && pass_draw_sink.load(std::memory_order_relaxed) != nullptr;
    bool complete = true;
    u64 at = begin;
    while (at + 8 <= end) {
        if (at < 0x10000) { // a zero/near-zero block start: the generation never had one
            capture_v2_gen_bad.fetch_add(1, std::memory_order_relaxed);
            complete = false;
            break;
        }
        if (depth < 2) {
            // A block the game reserved with allocateFromCommandBuffer and filled later is part
            // of the stream at the call that reserved it, not at its own address.
            while (gen.extra_pos < gen.extra_count && gen.extras[gen.extra_pos].at <= at) {
                const CaptureExtra extra = gen.extras[gen.extra_pos++];
                if (!FoldCaptureRange(gen, extra.begin, extra.end, publish_lo, publish_hi, stamp,
                                      ready_lookup, false, depth + 1, false, read_base, guest_base,
                                      published, prof)) {
                    complete = false;
                }
                capture_v2_extra_folds.fetch_add(1, std::memory_order_relaxed);
            }
        }
        const u32 header = *reinterpret_cast<const u32*>(read_at(at));
        if ((header >> 30) == 2) { // filler dword
            at += 4;
            continue;
        }
        if ((header >> 30) != 3) {
            if (move_cursor && at < publish_lo) {
                // The block prefix was not written by hooked calls; the submitted bytes are the
                // authority from here.
                at = publish_lo & ~u64(3);
                capture_v2_prefix_skips.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            capture_v2_fold_stops.fetch_add(1, std::memory_order_relaxed);
            complete = false;
            break;
        }
        const u32 words = ((header >> 16) & 0x3FFF) + 2;
        if (words < 2 || at + u64(words) * 4 > end) {
            capture_v2_fold_stops.fetch_add(1, std::memory_order_relaxed);
            complete = false;
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (op == 0x3F && depth < 6 && words >= 4) {
            // INDIRECT_BUFFER: the command processor executes the called buffer at this stream
            // position. The engine builds its state blocks on worker command buffers this way;
            // without following them the folded context keeps the previous pass's registers.
            const u32* const packet = reinterpret_cast<const u32*>(read_at(at));
            // The called buffer is a separate guest allocation, not part of the command
            // processor's copy the job holds: it is read from guest memory at fold time.
            const u64 called = (u64(packet[1]) & ~u64(3)) | (u64(packet[2] & 0xFFFF) << 32);
            const u32 called_dwords = packet[3] & 0xFFFFFu;
            if (called >= 0x10000 && called_dwords >= 2 && called_dwords <= (1u << 20)) {
                const u64 called_end = called + u64(called_dwords) * 4;
                if (!FoldCaptureRange(gen, called, called_end, called, called_end, stamp,
                                      ready_lookup, false, depth + 1, executed, nullptr, 0,
                                      published, prof)) {
                    complete = false;
                }
                capture_v2_indirect.fetch_add(1, std::memory_order_relaxed);
            }
            if ((packet[3] & (1u << 20)) != 0) { // chain: the rest of this buffer never runs
                break;
            }
            at += u64(words) * 4;
            continue;
        }
        PassEvent pass_event;
        // The classification parses the packet; a capture-only run (no pass consumer) must not
        // pay it. The draw sink needs no such guard: PublishPassDraw returns before filling.
        if (executed && pass_event_sink.load(std::memory_order_relaxed) != nullptr &&
            ClassifyPassEvent(reinterpret_cast<const u32*>(read_at(at)), op, words - 2,
                              pass_event)) {
            pass_event.packet = at;
            pass_event.stamp = stamp;
            pass_event.op = op;
            if (pass_workers) {
                QueuePassEvent(stamp, pass_event);
            } else {
                PublishPassEvent(pass_event);
            }
        }
        if (prof) {
            CountFoldPackets();
        }
        const u64 t_apply = prof ? __rdtsc() : 0;
        if (pass_admit.load(std::memory_order_relaxed) ||
            fold_admit.load(std::memory_order_relaxed)) {
            NoteFoldedProvenance(gen.state, at, op, reinterpret_cast<const u32*>(read_at(at)),
                                 words - 2);
        }
        ApplyPacket(gen.state, reinterpret_cast<const u32*>(read_at(at)), op, words - 2, true);
        if (prof) {
            AddFoldPart(kFoldApply, __rdtsc() - t_apply);
        }
        if (IsDraw(op)) {
            if (skip_draw != nullptr && skip_draw(at)) {
                at += u64(words) * 4;
                continue;
            }
            // BB_V2_READY_SCAN_OFF_CAPTURED: the record is the authority, not the scan this fold
            // used to ask. The verdict is published before the draw's pass record, so the draw's
            // `ready` and the admission slot BeginDraw reads name the same answer.
            const u64 t_verdict = prof ? __rdtsc() : 0;
            const u64 ib_lo = (publish_lo != gen.lo || publish_hi != gen.hi) ? publish_lo : 0;
            const u64 ib_hi = (publish_lo != gen.lo || publish_hi != gen.hi) ? publish_hi : 0;
            const BbResources::RecordedDrawState draw_state =
                RecordedStateOf(gen.state, gen.lo, gen.hi, ib_lo, ib_hi);
            if (admit_workers) {
                // BB_V2_READY_ADMIT_WORKERS: snapshot the draw's admission inputs and hand them
                // off. The verdict, the slot and the compact record are the pool's; the fold
                // keeps walking, and the submission's waiters are woken by the pool (in order).
                FoldDrawJob job;
                job.packet = at;
                job.stamp = stamp;
                job.op = op;
                job.record = at >= publish_lo && at < publish_hi;
                if (const CaptureMarker* marker = FindMarker(at)) {
                    job.index_addr = marker->addr;
                    job.count = marker->count;
                    job.kind = marker->kind;
                } else if (job.record) {
                    // The old path counts a record draw without a marker inside PublishCaptureAt;
                    // the worker publishes it outside this scope, so the count stays here.
                    capture_v2_nomarker.fetch_add(1, std::memory_order_relaxed);
                }
                job.draw = draw_state;
                ShadowCompareDraw(at, op, job.draw);
                if (pass_workers && executed) {
                    // The pass draw itself, in the fold's stream order. Its `ready` stays false
                    // until the pool settles the submission; the fold's state is gone by then.
                    PassDraw pass_draw;
                    BuildPassDraw(gen.state, at, stamp, op,
                                  reinterpret_cast<const u32*>(read_at(at)), false, pass_draw);
                    job.pass_draw_index = QueuePassDraw(stamp, pass_draw);
                }
                hooks->enqueue_draw(hooks->ctx, job);
            } else {
                const bool ready = hooks != nullptr && hooks->publish != nullptr
                                       ? hooks->publish(hooks->ctx, at, stamp, draw_state)
                                       : ready_lookup != nullptr && ready_lookup(at, stamp);
                ShadowCompareDraw(at, op, draw_state);
                if (prof) {
                    AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
                }
                if (at >= publish_lo && at < publish_hi) {
                    const u64 t_record = prof ? __rdtsc() : 0;
                    PublishCaptureAt(gen, at, op, stamp, ready, ready_lookup, published);
                    if (prof) {
                        AddFoldPart(kFoldRecord, __rdtsc() - t_record);
                    }
                }
                if (executed) {
                    const u64 t_pass = prof ? __rdtsc() : 0;
                    PublishPassDraw(gen.state, at, stamp, op,
                                    reinterpret_cast<const u32*>(read_at(at)), ready);
                    if (prof) {
                        AddFoldPart(kFoldPass, __rdtsc() - t_pass);
                    }
                }
            }
            if (admit_workers && prof) {
                AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
            }
        }
        at += u64(words) * 4;
    }
    if (move_cursor) {
        gen.cursor = at;
    }
    return complete;
}

/// Why a submission found no capture generation. `NoUsedBuffer` means no command buffer of the
/// submission ever reached a hooked call (the initial load or a buffer the game filled without
/// libGnm); `NoOverlap` a live generation that does not cover the submitted range (the hook
/// wrote a different buffer); `AlreadyFolded` a generation whose cursor is past this start (the
/// same generation was submitted twice). None of these loses a record: the fold walks the
/// submitted words and publishes records anyway; only markers and deferred blocks are missing.
enum class SubmitMiss : u32 {
    None = 0,
    NoUsedBuffer,
    NoOverlap,
    AlreadyFolded,
};

std::atomic<u64> capture_submit_miss_reason[4];

CaptureGen* FindCaptureGenForSubmit(u64 lo, u64 hi, SubmitMiss* miss = nullptr) {
    CaptureGen* best = nullptr;
    bool saw_overlap = false;
    bool saw_folded = false;
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) == 0) {
            continue;
        }
        for (CaptureGen& gen : dcb.v2) {
            if (!gen.used || gen.hi < lo || gen.lo > hi) {
                continue;
            }
            saw_overlap = true;
            if (gen.started && gen.cursor > lo + 8) { // already folded past this buffer's start
                saw_folded = true;
                continue;
            }
            if (best == nullptr || gen.generation > best->generation) {
                best = &gen;
            }
        }
    }
    if (miss != nullptr) {
        *miss = best != nullptr ? SubmitMiss::None
                : saw_folded      ? SubmitMiss::AlreadyFolded
                : saw_overlap     ? SubmitMiss::NoOverlap
                                  : SubmitMiss::NoUsedBuffer;
    }
    return best;
}

struct SubmissionDraws {
    u64 draws = 0;
    u64 ready = 0;
};

/// Diagnostics only: direct draw packets of a submitted buffer against the Ready admission.
SubmissionDraws ScanSubmissionDraws(u64 guest_dcb, u32 dwords, u64 stamp, ReadyLookup ready_lookup) {
    SubmissionDraws out;
    if (guest_dcb == 0 || dwords == 0 || ready_lookup == nullptr) {
        return out;
    }
    const auto* words = reinterpret_cast<const u32*>(guest_dcb);
    for (u32 at = 0; at + 2 <= dwords;) {
        const u32 header = words[at];
        if ((header >> 30) == 2) {
            ++at;
            continue;
        }
        if ((header >> 30) != 3) {
            break;
        }
        const u32 n = ((header >> 16) & 0x3FFF) + 2;
        if (at + n > dwords) {
            break;
        }
        const u32 op = (header >> 8) & 0xFF;
        if (op == 0x27 || op == 0x2D || op == 0x35) {
            ++out.draws;
            if (ready_lookup(guest_dcb + u64(at) * 4, stamp)) {
                ++out.ready;
            }
        }
        at += n;
    }
    return out;
}

/// The two stage blocks (and their library masks) of the folded context, in the form the skipped
/// scan's mirror would have kept: 20 words per stage, a valid bit per word.
FoldContext FoldContextOf(const State& state) {
    FoldContext out;
    const auto copy_sh = [&](u32 sh_base, std::array<u32, 20>& words, u32& valid) {
        for (u32 i = 0; i < kShBlockWords; ++i) {
            if (state.Has(sh_base + i)) {
                words[i] = state.value[sh_base + i];
                valid |= 1u << i;
            }
        }
    };
    copy_sh(ISh, out.ps_words, out.ps_valid);
    copy_sh(ISh + kShBlockWords, out.vs_words, out.vs_valid);
    copy_sh(IShGs, out.gs_words, out.gs_valid);
    copy_sh(IShEs, out.es_words, out.es_valid);
    copy_sh(IShHs, out.hs_words, out.hs_valid);
    copy_sh(IShLs, out.ls_words, out.ls_valid);
    out.ps_lib = state.ps_ud_lib;
    out.vs_lib = state.vs_ud_lib;
    out.gs_lib = state.gs_ud_lib;
    out.es_lib = state.es_ud_lib;
    out.hs_lib = state.hs_ud_lib;
    out.ls_lib = state.ls_ud_lib;
    out.stage_enable =
        GeomTessOn() && state.Has(IDepthExtra + 7) ? state.value[IDepthExtra + 7] : 0u;
    out.stage_enable_known = (!GeomTessOn() || !state.stage_enable_invalidated) ? 1u : 0u;
    return out;
}

// ---- BB_GNM_READY_HOOK_SUMMARY: the fold replays the hook's summaries --------------------------
//
// The summary walk covers exactly the packets the hook parsed. Under BB_V2_READY_ADMIT_FAST the
// word walk's whole state effect is: the two SPI_SHADER_PGM/USER_DATA blocks (values + lib bits),
// CLEAR_STATE's defaults, SET_SH_REG_OFFSET/LOAD_SH_REG's invalidation, and the draws. The summary
// keeps those and nothing else; every other packet's body is not even stored.

void ApplySummaryClear(State& state) {
    // The word walk calls ApplyPacket(..., defaults_on_clear=true): the command processor's own
    // defaults, a valid bit per word, and all user-data masks set to "library wrote it".
    for (u32 i = 0; i < ITracked; ++i) {
        state.value[i] = capture_defaults[i];
        state.valid[i / 64] |= u64(1) << (i % 64);
        state.origin[i] = 1;
    }
    state.ps_ud_lib = 0xFFFF;
    state.vs_ud_lib = 0xFFFF;
    state.gs_ud_lib = 0xFFFF;
    state.es_ud_lib = 0xFFFF;
    state.hs_ud_lib = 0xFFFF;
    state.ls_ud_lib = 0xFFFF;
    state.stage_enable_invalidated = false;
}

void ApplySummaryLib(State& state, u32 written, u32 lib) {
    for (u32 i = 0; i < 16; ++i) {
        const u32 bit = 1u << i;
        if ((written & bit) == 0) {
            continue;
        }
        state.ps_ud_lib = (lib & bit) != 0 ? u16(state.ps_ud_lib | bit)
                                           : u16(state.ps_ud_lib & ~u16(bit));
    }
    for (u32 i = 0; i < 16; ++i) {
        const u32 bit = 1u << (16 + i);
        if ((written & bit) == 0) {
            continue;
        }
        state.vs_ud_lib = (lib & bit) != 0 ? u16(state.vs_ud_lib | (1u << i))
                                           : u16(state.vs_ud_lib & ~u16(1u << i));
    }
}

/// One draw of a shadow summary walk, kept for the comparison with the word walk.
struct SummaryShadowDraw {
    u64 at = 0;
    u32 op = 0;
    BbResources::RecordedDrawState draw;
};

constexpr u32 kSummaryShadowDraws = 2048;

struct SummaryShadow {
    SummaryShadowDraw draws[kSummaryShadowDraws];
    u32 count = 0;
    u32 compared = 0;
    u32 extra = 0; ///< the summaries produced draws the words did not
    bool active = false;
    bool has_final = false;
    FoldContext final_context;
};

thread_local std::unique_ptr<SummaryShadow> tls_summary_shadow;

/// The words path's draw branch calls this when a shadow walk is active: the summaries' draw
/// i must name the same packet and the same admission inputs as the words walk's.
void ShadowCompareDraw(u64 at, u32 op, const BbResources::RecordedDrawState& draw) {
    SummaryShadow* const shadow = tls_summary_shadow.get();
    if (shadow == nullptr || !shadow->active) {
        return;
    }
    capture_summary_compared.fetch_add(1, std::memory_order_relaxed);
    const u32 i = shadow->compared++;
    if (i >= shadow->count || shadow->draws[i].at != at) {
        capture_summary_draw_diff[0].fetch_add(1, std::memory_order_relaxed); // missing/order
        return;
    }
    const SummaryShadowDraw& expected = shadow->draws[i];
    if (expected.op != op) {
        capture_summary_draw_diff[3].fetch_add(1, std::memory_order_relaxed);
    }
    const auto& a = expected.draw;
    if (a.vs_pgm != draw.vs_pgm || a.ps_pgm != draw.ps_pgm || a.aux_pgm != draw.aux_pgm ||
        a.stage_enable != draw.stage_enable || a.stage_enable_known != draw.stage_enable_known) {
        capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
    }
    bool ud = a.aux_ud != draw.aux_ud;
    for (u32 k = 0; k < 16; ++k) {
        ud |= a.vs_ud[k] != draw.vs_ud[k] || a.ps_ud[k] != draw.ps_ud[k];
    }
    if (ud) {
        capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
    }
    if (a.vs_valid != draw.vs_valid || a.ps_valid != draw.ps_valid ||
        a.vs_lib != draw.vs_lib || a.ps_lib != draw.ps_lib || a.aux_valid != draw.aux_valid ||
        a.aux_lib != draw.aux_lib) {
        capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
    }
}

/// Walks one generation's summaries from (`pos`, `at`) while they start before `end`. `publish`:
/// the draws get their verdict/record (or worker job) as the word walk's would; false is the
/// shadow walk (the snapshots land in `shadow`). Returns true when the summaries covered the
/// whole [begin, end) range; `pos`/`at` then stand at `end`, otherwise at the first address the
/// summaries could not describe.
bool FoldSummaryRange(CaptureGen& fold, const CaptureSummaryLog& log, u32& pos, u64& at, u64 end,
                      u64 publish_lo, u64 publish_hi, u64 stamp, ReadyLookup ready_lookup,
                      SubmissionPublish* published, bool prof, bool publish,
                      SummaryShadow* shadow) {
    const FoldRecordHooks* const hooks = FoldRecordHooksInstalled();
    const bool admit_workers = AdmitWorkersOn(hooks);
    const bool provenance = pass_admit.load(std::memory_order_relaxed) ||
                            fold_admit.load(std::memory_order_relaxed);
    while (at < end) {
        if (pos + 2 > log.count) {
            return false; // out of summaries: the tail is the word walk's
        }
        const u32 span = log.words[pos];
        const u32 ops = log.words[pos + 1] & 0xFFu;
        const u32 entry_words = log.words[pos + 1] >> 8;
        if (span == 0 || (span & 3) != 0 || entry_words < 2 || pos + entry_words > log.count ||
            at + span > end) {
            return false;
        }
        u32 p = pos + 2;
        bool window_seen = false;
        for (u32 op_index = 0; op_index < ops; ++op_index) {
            if (p >= log.count) {
                return false;
            }
            const u32 opw = log.words[p++];
            const u32 kind = opw & 0xFFu;
            const u32 payload = opw >> 8;
            if (p + payload > log.count || p + payload > pos + entry_words) {
                return false;
            }
            if (kind == 1) { // the SH group: runs of tracked indices, values, provenance bits
                const u64 t_apply = prof ? __rdtsc() : 0;
                if (payload < 3) {
                    return false;
                }
                const u32 runs = log.words[p];
                const u32 written = log.words[p + 1];
                const u32 lib = log.words[p + 2];
                u32 v = p + 3;
                for (u32 run = 0; run < runs; ++run) {
                    const u32 head = log.words[v++];
                    const u32 first = head & 0xFFu;
                    const u32 count = head >> 8;
                    if (v + count > p + payload || first + count > ITracked) {
                        return false;
                    }
                    for (u32 k = 0; k < count; ++k) {
                        fold.state.Set(first + k, log.words[v++]);
                    }
                }
                if (provenance) {
                    ApplySummaryLib(fold.state, written, lib);
                }
                if (prof) {
                    AddFoldPart(kFoldApply, __rdtsc() - t_apply);
                }
                p += payload;
            } else if (kind == 2) { // one draw packet
                if (payload != 3) {
                    return false;
                }
                const u64 draw_at = u64(log.words[p]) | (u64(log.words[p + 1]) << 32);
                const u32 draw_op = log.words[p + 2];
                p += payload;
                const BbResources::RecordedDrawState draw_state =
                    RecordedStateOf(fold.state, fold.lo, fold.hi, 0, 0);
                if (!publish) {
                    if (shadow != nullptr && shadow->count < kSummaryShadowDraws) {
                        SummaryShadowDraw& out = shadow->draws[shadow->count++];
                        out.at = draw_at;
                        out.op = draw_op;
                        out.draw = draw_state;
                    }
                    continue;
                }
                const u64 t_verdict = prof ? __rdtsc() : 0;
                if (admit_workers) {
                    FoldDrawJob job;
                    job.packet = draw_at;
                    job.stamp = stamp;
                    job.op = draw_op;
                    job.record = draw_at >= publish_lo && draw_at < publish_hi;
                    if (const CaptureMarker* marker = FindMarker(draw_at)) {
                        job.index_addr = marker->addr;
                        job.count = marker->count;
                        job.kind = marker->kind;
                    } else if (job.record) {
                        capture_v2_nomarker.fetch_add(1, std::memory_order_relaxed);
                    }
                    job.draw = draw_state;
                    hooks->enqueue_draw(hooks->ctx, job);
                } else {
                    const bool ready = hooks != nullptr && hooks->publish != nullptr
                                           ? hooks->publish(hooks->ctx, draw_at, stamp, draw_state)
                                           : ready_lookup != nullptr &&
                                                 ready_lookup(draw_at, stamp);
                    if (prof) {
                        AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
                    }
                    if (draw_at >= publish_lo && draw_at < publish_hi) {
                        PublishCaptureAt(fold, draw_at, draw_op, stamp, ready, ready_lookup,
                                         published);
                    }
                }
                if (prof) {
                    AddFoldPart(kFoldVerdict, __rdtsc() - t_verdict);
                }
            } else if (kind == 3) { // CLEAR_STATE
                if (payload != 0) {
                    return false;
                }
                const u64 t_apply = prof ? __rdtsc() : 0;
                ApplySummaryClear(fold.state);
                if (prof) {
                    AddFoldPart(kFoldApply, __rdtsc() - t_apply);
                }
                p += payload;
            } else if (kind == 4) { // SET_SH_REG_OFFSET / LOAD_SH_REG
                if (payload != 0) {
                    return false;
                }
                const u64 t_apply = prof ? __rdtsc() : 0;
                if (record_admission_masks) {
                    fold.state.valid.fill(0);
                    fold.state.ps_ud_lib = 0;
                    fold.state.vs_ud_lib = 0;
                    fold.state.gs_ud_lib = 0;
                    fold.state.es_ud_lib = 0;
                    fold.state.hs_ud_lib = 0;
                    fold.state.ls_ud_lib = 0;
                }
                if (prof) {
                    AddFoldPart(kFoldApply, __rdtsc() - t_apply);
                }
                p += payload;
            } else if (kind == 5) { // the word path's NOP window at the end of the call
                if (payload != 1) {
                    return false;
                }
                tls_fold_lib_nop = true;
                tls_fold_lib_nop_dwords = log.words[p];
                p += payload;
                window_seen = true;
            } else {
                return false;
            }
        }
        if (!window_seen) {
            // No packet of this call kept the window open: the all-words path would have
            // closed it at the call's last non-NOP packet.
            tls_fold_lib_nop = false;
            tls_fold_lib_nop_dwords = 0;
        }
        at += span;
        pos += entry_words;
    }
    return at == end;
}

/// Moves a generation's summary cursor past every call that starts before `end` (a submission
/// the word walk folded, or the tail of a summary walk that ran out of summaries).
void AdvanceSummaryCursor(CaptureGen& gen, u64 end) {
    if (gen.summary == nullptr || gen.summary->bad) {
        return;
    }
    const CaptureSummaryLog& log = *gen.summary;
    u32 pos = gen.summary_pos;
    u64 at = gen.summary_pos_at != 0 ? gen.summary_pos_at : gen.summary_at;
    if (at == 0) {
        return;
    }
    while (pos + 2 <= log.count && at < end) {
        const u32 span = log.words[pos];
        const u32 entry_words = log.words[pos + 1] >> 8;
        if (span == 0 || entry_words < 2 || pos + entry_words > log.count) {
            gen.summary->bad = true;
            return;
        }
        at += span;
        pos += entry_words;
    }
    gen.summary_pos = pos;
    gen.summary_pos_at = at;
}

// The submitted words are the stream: each submission executes on top of the command
// processor's context, exactly as the command processor walks it. Generations bound the hook's
// marker scan but are not consulted for state: a range can be evicted before its submission,
// and its older state is not the base (see the double-buffered frame note below).
void FoldSubmissionWords(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                         ReadyLookup ready_lookup, SkipDrawFn skip_draw = nullptr) {
    const u64 t0 = __rdtsc();
    capture_submissions.fetch_add(1, std::memory_order_relaxed);
    const u64 lo = guest_dcb;
    const u64 hi = lo + u64(dwords) * 4;
    const bool prof = FoldProfileOn();
    const u64 t_gen = prof ? __rdtsc() : 0;
    CaptureGen* found = nullptr;
    if (capture_async.load(std::memory_order_relaxed)) {
        // Diagnostic only: the generation fields are written by the hooks, not read across
        // threads by the worker. Every queued submission counts here, so "matched" equals
        // "submissions" in the report; the fold itself is the submitted words.
        capture_matched_submissions.fetch_add(1, std::memory_order_relaxed);
    } else {
        SubmitMiss miss = SubmitMiss::None;
        found = FindCaptureGenForSubmit(lo, hi, &miss);
        if (found != nullptr) {
            capture_matched_submissions.fetch_add(1, std::memory_order_relaxed);
        } else {
            capture_submit_misses.fetch_add(1, std::memory_order_relaxed);
            capture_submit_miss_reason[u32(miss)].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (prof) {
        AddFoldPart(kFoldGenLookup, __rdtsc() - t_gen);
    }
    CaptureGen fold;
    fold.base = lo;
    fold.lo = lo;
    fold.hi = hi;
    fold.cursor = lo;
    fold.started = true;
    const u64 t_state_in = prof ? __rdtsc() : 0;
    fold.state = stitched_context;
    if (prof) {
        AddFoldPart(kFoldStateIn, __rdtsc() - t_state_in);
    }
    SubmissionPublish published;
    u64 walk_begin = lo;
    bool complete = false;
    bool summary_done = false;
    // BB_GNM_READY_HOOK_SUMMARY: the summaries of the generation that covers this submission.
    // `shadow` compares their draws with the word walk's and publishes nothing; `1` publishes
    // from them and keeps the words for a tail no summary covers.
    if (SummaryMode() != 0) {
        if (!SummaryFoldReady()) {
            capture_summary_miss[capture_async.load(std::memory_order_relaxed) ? kSummaryMissAsync
                                                                              : kSummaryMissNotAdmitOnly]
                .fetch_add(1, std::memory_order_relaxed);
        } else if (found == nullptr || found->summary == nullptr) {
            capture_summary_miss[kSummaryMissNoGen].fetch_add(1, std::memory_order_relaxed);
        } else {
            CaptureSummaryLog& log = *found->summary;
            if (log.bad || log.count == 0) {
                capture_summary_miss[kSummaryMissBad].fetch_add(1, std::memory_order_relaxed);
            } else {
                u32 pos = found->summary_pos;
                u64 at = found->summary_pos_at != 0 ? found->summary_pos_at : found->summary_at;
                while (pos + 2 <= log.count && at < lo) {
                    const u32 span = log.words[pos];
                    const u32 entry_words = log.words[pos + 1] >> 8;
                    if (span == 0 || entry_words < 2 || pos + entry_words > log.count) {
                        // A corrupt entry cannot be skipped safely: the address would have to
                        // come from the entry itself, which is what is broken. Keep the words
                        // for this generation from now on.
                        log.bad = true;
                        at = 0;
                        break;
                    }
                    at += span;
                    pos += entry_words;
                }
                if (at != lo) {
                    // A prefix before the first hooked call, a gap, or a cursor another
                    // submission already advanced: the words own this range.
                    capture_summary_miss[kSummaryMissStart].fetch_add(1, std::memory_order_relaxed);
                    found->summary_pos = pos;
                    found->summary_pos_at = at;
                    AdvanceSummaryCursor(*found, hi);
                } else if (SummaryMode() == 1) {
                    if (!tls_summary_shadow) {
                        tls_summary_shadow = std::make_unique<SummaryShadow>();
                    }
                    SummaryShadow& shadow = *tls_summary_shadow;
                    shadow.count = 0;
                    shadow.compared = 0;
                    shadow.extra = 0;
                    shadow.has_final = false;
                    shadow.active = false;
                    CaptureGen shadow_fold;
                    shadow_fold.base = lo;
                    shadow_fold.lo = lo;
                    shadow_fold.hi = hi;
                    shadow_fold.state = fold.state;
                    u32 shadow_pos = pos;
                    u64 shadow_at = at;
                    // The shadow walk applies the summaries to a copy, but the NOP window is a
                    // thread local the word walk must start from: the summary's end state is
                    // not this submission's starting point.
                    const bool saved_lib_nop = tls_fold_lib_nop;
                    const u32 saved_lib_nop_dwords = tls_fold_lib_nop_dwords;
                    const bool covered =
                        FoldSummaryRange(shadow_fold, log, shadow_pos, shadow_at, hi, lo, hi, stamp,
                                         ready_lookup, nullptr, prof, false, &shadow);
                    tls_fold_lib_nop = saved_lib_nop;
                    tls_fold_lib_nop_dwords = saved_lib_nop_dwords;
                    if (!covered) {
                        capture_summary_tails.fetch_add(1, std::memory_order_relaxed);
                    }
                    shadow.final_context = FoldContextOf(shadow_fold.state);
                    shadow.has_final = true;
                    shadow.active = true;
                    found->summary_pos = shadow_pos;
                    found->summary_pos_at = shadow_at;
                    AdvanceSummaryCursor(*found, hi);
                } else {
                    u32 summary_pos = pos;
                    u64 summary_at = at;
                    summary_done = FoldSummaryRange(fold, log, summary_pos, summary_at, hi, lo, hi,
                                                    stamp, ready_lookup, &published, prof, true,
                                                    nullptr);
                    found->summary_pos = summary_pos;
                    found->summary_pos_at = summary_at;
                    if (!summary_done) {
                        capture_summary_tails.fetch_add(1, std::memory_order_relaxed);
                        walk_begin = summary_at;
                    }
                    AdvanceSummaryCursor(*found, hi);
                }
            }
        }
    }
    const u64 t_walk = prof ? __rdtsc() : 0;
    if (!summary_done) {
        complete = FoldCaptureRange(fold, walk_begin, hi, lo, hi, stamp, ready_lookup, false, 0,
                                    true, reinterpret_cast<const u8*>(words), lo, &published,
                                    prof, skip_draw);
    } else {
        complete = true;
        capture_summary_folds.fetch_add(1, std::memory_order_relaxed);
    }
    if (tls_summary_shadow) {
        SummaryShadow& shadow = *tls_summary_shadow;
        if (shadow.active) {
            if (shadow.has_final) {
                const FoldContext words_context = FoldContextOf(fold.state);
                if (std::memcmp(&words_context, &shadow.final_context, sizeof(FoldContext)) != 0) {
                    capture_summary_draw_diff[2].fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (shadow.count > shadow.compared) {
                shadow.extra += shadow.count - shadow.compared;
                capture_summary_draw_diff[1].fetch_add(shadow.extra, std::memory_order_relaxed);
            }
            shadow.active = false;
        }
    }
    if (prof) {
        AddFoldPart(kFoldWalk, __rdtsc() - t_walk);
    }
    const u64 t_state_out = prof ? __rdtsc() : 0;
    stitched_context = fold.state;
    if (prof) {
        AddFoldPart(kFoldStateOut, __rdtsc() - t_state_out);
    }
    const u64 t_note = prof ? __rdtsc() : 0;
    // BB_V2_READY_ADMIT_WORKERS: the draws' verdicts (and with them the per-submission record
    // note) are the pool's; the fold only closes the submission so the pool can settle it in
    // order, and it closes it *after* the fallback scan of an incomplete walk: a done signal that
    // overtook the scan would release waiters whose draws the scan had not published yet. Nothing
    // here waits for a verdict.
    const FoldRecordHooks* const hooks = FoldRecordHooksInstalled();
    const bool admit_workers = AdmitWorkersOn(hooks);
    if (PassEventSink const event_sink = pass_event_sink.load(std::memory_order_relaxed);
        event_sink != nullptr) {
        PassEvent submit_end{};
        submit_end.stamp = stamp;
        submit_end.cls = PassEventSubmitEnd;
        if (admit_workers && pass_draw_sink.load(std::memory_order_relaxed) != nullptr) {
            QueuePassEvent(stamp, submit_end);
        } else {
            event_sink(submit_end);
            pass_events_published.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!admit_workers) {
        RecordTable::NoteSubmission(stamp, u32(std::min<u64>(published.ready, 0xFFFFFFFFu)),
                                    u32(std::min<u64>(published.records, 0xFFFFFFFFu)),
                                    published.refused, complete);
    }
    if (prof) {
        AddFoldPart(kFoldNote, __rdtsc() - t_note);
    }
    // BB_V2_READY_SCAN_OFF_CAPTURED: the fold knows now whether every draw the record admitted
    // got a record. Captured: the skipped scan's mirror learns the folded context. Not captured
    // (a refused record, a partial walk): the fallback scan walks the same words and publishes
    // the slots, on this thread, before the command processor decodes the submission. With the
    // pool the walk's completeness is the fold's answer: a draw whose record publish fails still
    // has its slot (the worker publishes the slot before the record), so only an unwalked range
    // needs the scan.
    if (hooks != nullptr && hooks->note_submission != nullptr) {
        const u64 t_mirror = prof ? __rdtsc() : 0;
        hooks->note_submission(hooks->ctx,
                               admit_workers ? complete : RecordTable::SubmissionCaptured(stamp),
                               admit_workers, FoldContextOf(stitched_context), words, dwords,
                               guest_dcb, stamp);
        if (prof) {
            AddFoldPart(kFoldMirror, __rdtsc() - t_mirror);
        }
    }
    if (admit_workers) {
        hooks->end_submission(hooks->ctx, stamp, complete);
    }
    capture_v2_folds.fetch_add(1, std::memory_order_relaxed);
    capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

// ---- BB_GNM_READY_CAPTURE_ASYNC: the submission thread only queues the buffer -----------------
//
// The game thread's GXRenderThread is the frame's serial path (the Ready-scan measurements): the
// stitch moves to one FIFO worker, so the submission side pays the enqueue only. Jobs carry the
// command processor's copy (BB_COPY_GPU_BUFFERS, the default) as a keepalive; without it the
// words are snapshotted. The GPU thread waits for a submission's fold before decoding it,
// because CompareDraw reads the record the fold publishes.

struct FoldJob {
    std::shared_ptr<const void> keepalive;
    const u32* words = nullptr;
    u32 dwords = 0;
    u64 guest_dcb = 0;
    u64 stamp = 0;
    ReadyLookup ready_lookup = nullptr;
};

struct FoldQueue {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable idle;
    std::deque<FoldJob> jobs;
    u64 finished = 0; ///< the last stamp folded (guarded by mutex)
    u64 enqueued = 0; ///< the last stamp queued (guarded by mutex)
};

std::atomic<FoldQueue*> fold_queue{nullptr};

void FoldWorker() {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), "bb:GnmFold");
#endif
    std::fprintf(stderr, "capture: async fold worker started (bb:GnmFold)\n");
    FoldQueue& queue = *fold_queue.load(std::memory_order_relaxed);
    for (;;) {
        FoldJob job;
        {
            std::unique_lock lock{queue.mutex};
            queue.wake.wait(lock, [&] { return !queue.jobs.empty(); });
            job = std::move(queue.jobs.front());
            queue.jobs.pop_front();
        }
        FoldSubmissionWords(job.words, job.dwords, job.guest_dcb, job.stamp, job.ready_lookup);
        {
            std::scoped_lock lock{queue.mutex};
            queue.finished = std::max(queue.finished, job.stamp);
            queue.idle.notify_all();
        }
    }
}

FoldQueue* CaptureFoldQueue() {
    FoldQueue* queue = fold_queue.load(std::memory_order_acquire);
    if (queue != nullptr) {
        return queue;
    }
    static std::mutex create_mutex;
    std::scoped_lock lock{create_mutex};
    queue = fold_queue.load(std::memory_order_relaxed);
    if (queue == nullptr) {
        queue = new FoldQueue; // the worker lives until the process exits
        fold_queue.store(queue, std::memory_order_release);
        new std::thread(FoldWorker); // never joined: it has no shutdown path by design
    }
    return queue;
}

void EnqueueFold(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                 ReadyLookup ready_lookup, std::shared_ptr<const void> keepalive) {
    const u64 t0 = __rdtsc();
    if (!keepalive) {
        // No command processor copy to hold (BB_COPY_GPU_BUFFERS=0): the game may rewrite the
        // buffer after SubmitGfx returns, so the job owns a snapshot.
        auto snapshot = std::make_shared<std::vector<u32>>(words, words + dwords);
        words = snapshot->data();
        keepalive = std::move(snapshot);
    }
    FoldQueue* const queue = CaptureFoldQueue();
    {
        std::scoped_lock lock{queue->mutex};
        queue->jobs.push_back(
            FoldJob{std::move(keepalive), words, dwords, guest_dcb, stamp, ready_lookup});
        queue->enqueued = std::max(queue->enqueued, stamp);
    }
    queue->wake.notify_one();
    capture_queue_jobs.fetch_add(1, std::memory_order_relaxed);
    capture_queue_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

void WaitForFoldedSubmission(u64 stamp) {
    if (!capture_enabled.load(std::memory_order_relaxed) ||
        !capture_async.load(std::memory_order_relaxed)) {
        return;
    }
    FoldQueue* const queue = fold_queue.load(std::memory_order_acquire);
    if (queue == nullptr) {
        return;
    }
    std::unique_lock lock{queue->mutex};
    if (stamp > queue->enqueued) {
        return; // submitted before the queue existed: nothing will fold it
    }
    if (!queue->idle.wait_for(lock, std::chrono::seconds(2),
                              [&] { return queue->finished >= stamp; })) {
        // A diagnostic feature must not park the command processor on a lost job.
        capture_wait_timeouts.fetch_add(1, std::memory_order_relaxed);
    }
}

void CaptureObserveSubmissionV2(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                                ReadyLookup ready_lookup, std::shared_ptr<const void> keepalive,
                                SkipDrawFn skip_draw = nullptr) {
    const u64 lo = guest_dcb;
    const u64 hi = lo + u64(dwords) * 4;
    if (capture_async.load(std::memory_order_relaxed)) {
        EnqueueFold(words, dwords, guest_dcb, stamp, ready_lookup, std::move(keepalive));
        return;
    }
    if (FindCaptureGenForSubmit(lo, hi) == nullptr) {
        const u64 mshown = capture_v2_miss_shown.fetch_add(1, std::memory_order_relaxed);
        if ((mshown < 8 || (mshown >= 8000 && mshown < 8008)) && ready_lookup != nullptr) {
            const SubmissionDraws sd = ScanSubmissionDraws(lo, dwords, stamp, ready_lookup);
            std::fprintf(stderr,
                         "capture: v2 unmatched %#llx +%u dwords: %llu draws, %llu Ready\n",
                         (unsigned long long)lo, dwords, (unsigned long long)sd.draws,
                         (unsigned long long)sd.ready);
        }
    }
    FoldSubmissionWords(words, dwords, guest_dcb, stamp, ready_lookup, skip_draw);
}

void ReportCapture(double tsc_hz) {
    const u64 ready = capture_stat.ready_draws.exchange(0);
    const u64 compared = capture_stat.compared.exchange(0);
    const u64 no_record = capture_stat.no_record.exchange(0);
    const u64 full = capture_stat.full.exchange(0);
    const u64 full_strict = capture_stat.full_strict.exchange(0);
    const u64 draws = capture_draws.exchange(0);
    const u64 submissions = capture_submissions.exchange(0);
    const u64 hook_calls = capture_hook_calls.exchange(0);
    const u64 hook_cycles = capture_hook_cycles.exchange(0);
    const u64 submit_cycles = capture_submit_cycles.exchange(0);
    const u64 misses = capture_submit_misses.exchange(0);
    const u64 overrun = capture_submit_overrun.exchange(0);
    const u64 resubmits = capture_resubmits.exchange(0);
    const u64 overflow = capture_overflow_cbs.exchange(0);
    const u64 base_bad = capture_base_bad.exchange(0);
    const u64 publish_full = capture_publish_full.exchange(0);
    const RecordTable::Stats records = RecordTable::TakeStats();
    const u64 no_record_unready = capture_stat.no_record_unready.exchange(0);
    const u64 no_record_unfolded = capture_stat.no_record_unfolded.exchange(0);
    const u64 no_record_other_stamp = capture_no_record_other_stamp.exchange(0);
    const u64 any_stamp_scans = capture_any_stamp_scans.exchange(0);
    const auto pct = [&](u64 n) { return ready ? 100.0 * double(n) / double(ready) : 0.0; };
    std::printf("Gnm Ready capture: %llu submissions (%llu matched), %llu draws recorded, %llu "
                "published, %llu Ready draws at the GPU thread: %llu compared (%.2f%% with a "
                "record), %llu admission fields equal (%.2f%%), %llu all known (%.2f%%), %llu "
                "without a capture record (%llu sampled had one under another stamp)\n",
                (unsigned long long)submissions,
                (unsigned long long)capture_matched_submissions.exchange(0),
                (unsigned long long)draws, (unsigned long long)capture_published.exchange(0),
                (unsigned long long)ready, (unsigned long long)compared, pct(compared),
                (unsigned long long)full, pct(full), (unsigned long long)full_strict,
                pct(full_strict), (unsigned long long)no_record,
                (unsigned long long)no_record_other_stamp);
    std::printf("  record table: %llu slots (%llu grows), published %llu, consumed %llu, "
                "OVERWRITTEN UNREAD %llu, grow drops %llu, refused %llu; submissions noted %llu, "
                "uncaptured %llu; fold-before-decision notes %llu\n",
                (unsigned long long)records.slots, (unsigned long long)records.grows,
                (unsigned long long)records.published, (unsigned long long)records.consumed,
                (unsigned long long)records.overwritten_unread,
                (unsigned long long)records.dropped_on_grow, (unsigned long long)records.refused,
                (unsigned long long)records.submissions, (unsigned long long)records.uncaptured,
                (unsigned long long)records.unready);
    std::printf("  no record by reason: not Ready at fold %llu (set, may over-evict), never folded "
                "%llu; another stamp %llu (sampled: %llu misses scanned); refused publishes %llu\n",
                (unsigned long long)no_record_unready, (unsigned long long)no_record_unfolded,
                (unsigned long long)no_record_other_stamp, (unsigned long long)any_stamp_scans,
                (unsigned long long)publish_full);
    std::printf("  hook calls: %llu nested skipped (%llu of them draws); submit-time Ready lookup "
                "false for %llu draws\n",
                (unsigned long long)capture_nested.exchange(0),
                (unsigned long long)capture_nested_draws.exchange(0),
                (unsigned long long)capture_lookup_false.exchange(0));
    if (capture_version.load(std::memory_order_relaxed) == 2) {
        std::printf("  v2: %llu markers, %llu draws without a marker, %llu blocks (%llu evicted, "
                    "%llu bad base), %llu fold stops, %llu prefix skips, %llu extra folds, %llu "
                    "submission folds, %llu indirect buffers\n",
                    (unsigned long long)capture_v2_markers.exchange(0),
                    (unsigned long long)capture_v2_nomarker.exchange(0),
                    (unsigned long long)capture_v2_new_gens.exchange(0),
                    (unsigned long long)capture_v2_evicted.exchange(0),
                    (unsigned long long)capture_v2_gen_bad.exchange(0),
                    (unsigned long long)capture_v2_fold_stops.exchange(0),
                    (unsigned long long)capture_v2_prefix_skips.exchange(0),
                    (unsigned long long)capture_v2_extra_folds.exchange(0),
                    (unsigned long long)capture_v2_folds.exchange(0),
                    (unsigned long long)capture_v2_indirect.exchange(0));
    }
    if (SummaryMode() != 0) {
        std::printf("  hook summaries (%s): %llu calls, %llu ops; bad overflow %llu indirect %llu "
                    "allocate %llu gap %llu type %llu; folds %llu, tails %llu, miss async %llu "
                    "gen %llu start %llu bad %llu admit %llu; shadow compared %llu, diff "
                    "missing %llu extra %llu state %llu op %llu\n",
                    SummaryMode() == 1 ? "shadow" : "1",
                    (unsigned long long)capture_summary_calls.exchange(0),
                    (unsigned long long)capture_summary_ops.exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadOverflow].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadIndirect].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadAllocate].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadGap].exchange(0),
                    (unsigned long long)capture_summary_bad[kSummaryBadType].exchange(0),
                    (unsigned long long)capture_summary_folds.exchange(0),
                    (unsigned long long)capture_summary_tails.exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissAsync].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissNoGen].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissStart].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissBad].exchange(0),
                    (unsigned long long)capture_summary_miss[kSummaryMissNotAdmitOnly].exchange(0),
                    (unsigned long long)capture_summary_compared.exchange(0),
                    (unsigned long long)capture_summary_draw_diff[0].exchange(0),
                    (unsigned long long)capture_summary_draw_diff[1].exchange(0),
                    (unsigned long long)capture_summary_draw_diff[2].exchange(0),
                    (unsigned long long)capture_summary_draw_diff[3].exchange(0));
    } else {
        std::printf("  diag: unmatched submits carried %llu draws (%llu Ready); matched buffers "
                    "had %llu Ready draws in the stream, %llu published from markers\n",
                    (unsigned long long)diag_unmatched_draws.exchange(0),
                    (unsigned long long)diag_unmatched_ready.exchange(0),
                    (unsigned long long)diag_matched_ready_in_buffer.exchange(0),
                    (unsigned long long)diag_matched_ready_marked.exchange(0));
    }
    if (tsc_hz > 0.0) {
        const double ns_call = hook_calls ? double(hook_cycles) / double(hook_calls) / tsc_hz * 1e9
                                          : 0.0;
        const double hook_us = draws ? double(hook_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        const double submit_us = draws ? double(submit_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        const u64 queue_jobs = capture_queue_jobs.exchange(0);
        const u64 queue_cycles = capture_queue_cycles.exchange(0);
        const double queue_ns = queue_jobs ? double(queue_cycles) / double(queue_jobs) / tsc_hz * 1e9
                                           : 0.0;
        const double queue_us = draws ? double(queue_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        std::printf("  cost: %.1f ns per hooked call (%llu calls), game thread %.3f us/draw, "
                    "queue %llu jobs %.1f ns/job (%.3f us/draw), stitch %.3f us/draw, total on the "
                    "game threads %.3f us/draw, wait timeouts %llu\n",
                    ns_call, (unsigned long long)hook_calls, hook_us, (unsigned long long)queue_jobs,
                    queue_ns, queue_us, submit_us, hook_us + queue_us + (queue_jobs ? 0.0 : submit_us),
                    (unsigned long long)capture_wait_timeouts.load(std::memory_order_relaxed));
        const u64 record_calls = capture_record_calls.exchange(0);
        const u64 record_cycles = capture_record_cycles.exchange(0);
        const double record_ns =
            record_calls ? double(record_cycles) / double(record_calls) / tsc_hz * 1e9 : 0.0;
        const double record_us = draws ? double(record_cycles) / double(draws) / tsc_hz * 1e6 : 0.0;
        std::printf("  record publish: %.1f ns per record (%llu records), fold thread %.3f us/draw\n",
                    record_ns, (unsigned long long)record_calls, record_us);
        if (FoldProfileOn()) {
            ReportFoldProfile(draws, submissions, tsc_hz);
        }
    } else {
        std::printf("  cost: not measured yet\n");
    }
    const u64 miss_nobuf =
        capture_submit_miss_reason[u32(SubmitMiss::NoUsedBuffer)].exchange(0);
    const u64 miss_nooverlap =
        capture_submit_miss_reason[u32(SubmitMiss::NoOverlap)].exchange(0);
    const u64 miss_folded =
        capture_submit_miss_reason[u32(SubmitMiss::AlreadyFolded)].exchange(0);
    std::printf("  chain: %llu submissions without a capture generation (no live generation "
                "%llu, no overlap %llu, already folded %llu; records are still folded from the "
                "submitted words), %llu resubmitted, %llu records past "
                "the buffer end, %llu overflowed buffers, %llu begin-pointer reads failed, "
                "%llu records published past the table, %llu call ranges "
                "not folded\n",
                (unsigned long long)misses, (unsigned long long)miss_nobuf,
                (unsigned long long)miss_nooverlap, (unsigned long long)miss_folded,
                (unsigned long long)resubmits,
                (unsigned long long)overrun, (unsigned long long)overflow,
                (unsigned long long)base_bad, (unsigned long long)publish_full,
                (unsigned long long)capture_ranges_skipped.exchange(0));
    const u64 args_checked = capture_stat.args_checked.exchange(0);
    const u64 args_bad = capture_stat.args_bad.exchange(0);
    std::printf("  draw args: %llu draws checked against the packet, %llu differ\n",
                (unsigned long long)args_checked, (unsigned long long)args_bad);
    for (ProbeGroup group : {PGProgram, PGUserData, PGDrawArgs}) {
        const u64 complete = capture_stat.group_complete[group].exchange(0);
        const u64 ok = capture_stat.words_ok[group].exchange(0);
        const u64 def = capture_stat.words_default[group].exchange(0);
        const u64 unknown = capture_stat.words_unknown[group].exchange(0);
        const u64 mismatch = capture_stat.words_mismatch[group].exchange(0);
        std::printf("  %-20s complete %llu of %llu (%5.1f%%); words ok %llu, default 0 %llu, "
                    "unknown %llu, differ %llu\n",
                    ProbeGroupName[group], (unsigned long long)complete,
                    (unsigned long long)ready, pct(complete), (unsigned long long)ok,
                    (unsigned long long)def, (unsigned long long)unknown,
                    (unsigned long long)mismatch);
    }
    struct WordRow {
        u32 index;
        u64 unknown;
        u64 differ;
    };
    const auto words = std::make_unique<WordRow[]>(ITracked);
    u32 word_count = 0;
    for (u32 i = 0; i < ITracked; ++i) {
        const u64 unknown = capture_stat.word_unknown[i].exchange(0);
        const u64 differ = capture_stat.word_mismatch[i].exchange(0);
        if (unknown != 0 || differ != 0) {
            words[word_count++] = {i, unknown, differ};
        }
    }
    std::sort(words.get(), words.get() + word_count, [](const WordRow& a, const WordRow& b) {
        return a.unknown + a.differ > b.unknown + b.differ;
    });
    for (u32 i = 0; i < word_count && i < 10; ++i) {
        std::printf("    reg 0x%03x unknown %llu, differ %llu\n", TrackedWord(words[i].index),
                    (unsigned long long)words[i].unknown, (unsigned long long)words[i].differ);
    }
    if (pass_draw_sink.load(std::memory_order_relaxed) != nullptr) {
        const u64 published = pass_draws_published.exchange(0);
        const u64 events = pass_events_published.exchange(0);
        const u64 cycles = pass_sink_cycles.exchange(0);
        const double ns = published != 0 && tsc_hz > 0.0
                              ? double(cycles) / double(published) / tsc_hz * 1e9
                              : 0.0;
        std::printf("  pass shadow: %llu draws and %llu events published to the consumer; "
                    "sink %.1f ns/draw on the fold thread\n",
                    (unsigned long long)published, (unsigned long long)events, ns);
    }
    std::fflush(stdout);
}

bool AnyCaptureMarker(u64 packet) {
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) == 0) {
            continue;
        }
        const CaptureState& cap = dcb.capture;
        for (u32 d = 0; d < cap.draw_count; ++d) {
            if (cap.draws[d].packet == packet) {
                return true;
            }
        }
    }
    return false;
}

void CaptureObserveSubmission(const u32* words, u32 dwords, u64 guest_dcb, u64 stamp,
                              ReadyLookup ready_lookup, std::shared_ptr<const void> keepalive,
                              SkipDrawFn skip_draw = nullptr) {
    if (!capture_enabled.load(std::memory_order_relaxed) || guest_dcb == 0 || dwords == 0 ||
        words == nullptr) {
        return;
    }
    if (capture_version.load(std::memory_order_relaxed) == 2) {
        CaptureObserveSubmissionV2(words, dwords, guest_dcb, stamp, ready_lookup,
                                   std::move(keepalive), skip_draw);
        return;
    }
    const u64 t0 = __rdtsc();
    capture_submissions.fetch_add(1, std::memory_order_relaxed);
    const u64 bytes = u64(dwords) * 4;
    CaptureState* found = nullptr;
    u64 best_generation = 0;
    for (DcbState& dcb : dcbs) {
        if (dcb.used.load(std::memory_order_acquire) == 0) {
            continue;
        }
        CaptureState& cap = dcb.capture;
        if (cap.base != guest_dcb || (cap.log_count == 0 && cap.draw_count == 0)) {
            continue;
        }
        if (found == nullptr || cap.generation > best_generation) {
            found = &cap;
            best_generation = cap.generation;
        }
    }
    if (found == nullptr) {
        if (ready_lookup != nullptr) {
            const SubmissionDraws sd = ScanSubmissionDraws(guest_dcb, dwords, stamp, ready_lookup);
            diag_unmatched_draws.fetch_add(sd.draws, std::memory_order_relaxed);
            diag_unmatched_ready.fetch_add(sd.ready, std::memory_order_relaxed);
            if (diag_unmatched_shown.fetch_add(1, std::memory_order_relaxed) < 8) {
                std::fprintf(stderr,
                             "capture: unmatched %#llx +%u dwords, %llu draws, %llu Ready; packets:",
                             (unsigned long long)guest_dcb, dwords, (unsigned long long)sd.draws,
                             (unsigned long long)sd.ready);
                const auto* words = reinterpret_cast<const u32*>(guest_dcb);
                u32 shown = 0;
                for (u32 at = 0; at + 2 <= dwords && shown < 6;) {
                    const u32 header = words[at];
                    if ((header >> 30) == 2) {
                        ++at;
                        continue;
                    }
                    if ((header >> 30) != 3) {
                        break;
                    }
                    const u32 n = ((header >> 16) & 0x3FFF) + 2;
                    if (at + n > dwords) {
                        break;
                    }
                    const u32 op = (header >> 8) & 0xFF;
                    if (op == 0x27 || op == 0x2D || op == 0x35) {
                        const u64 packet = guest_dcb + u64(at) * 4;
                        std::fprintf(stderr, " %#llx%s%s", (unsigned long long)packet,
                                     ready_lookup(packet, stamp) ? "R" : "-",
                                     AnyCaptureMarker(packet) ? "M" : "-");
                        ++shown;
                    }
                    at += n;
                }
                std::fprintf(stderr, "\n");
            }
        }
        if (capture_submit_misses.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr, "capture: submit %#llx +%u dwords matched no buffer\n",
                         (unsigned long long)guest_dcb, dwords);
            u32 shown = 0;
            for (DcbState& dcb : dcbs) {
                if (dcb.used.load(std::memory_order_acquire) == 0 ||
                    (dcb.capture.log_count == 0 && dcb.capture.draw_count == 0)) {
                    continue;
                }
                std::fprintf(stderr, "  slot cb %#llx base %#llx next %#llx draws %u log %u gen %llu\n",
                             (unsigned long long)dcb.cb,
                             (unsigned long long)dcb.capture.base,
                             (unsigned long long)dcb.capture.next, dcb.capture.draw_count,
                             dcb.capture.log_count,
                             (unsigned long long)dcb.capture.generation);
                if (++shown == 4) {
                    break;
                }
            }
        }
        capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        return;
    }
    capture_matched_submissions.fetch_add(1, std::memory_order_relaxed);
    if (found->submitted) {
        capture_resubmits.fetch_add(1, std::memory_order_relaxed);
    }
    if (found->overflow) {
        capture_overflow_cbs.fetch_add(1, std::memory_order_relaxed);
        found->submitted = true;
        found->submitted_stamp = stamp;
        capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
        return;
    }
    if (found->next > guest_dcb + bytes) {
        capture_submit_overrun.fetch_add(1, std::memory_order_relaxed);
    }
    const u32 log_count = found->log_count;
    const u32 draw_count = found->draw_count;
    const u64 submitted_end = guest_dcb + bytes;
    State ctx = stitched_context;
    u32 pos = 0;
    u64 local_published = 0;
    u64 local_false = 0;
    bool local_refused = false;
    bool local_complete = true;
    for (u32 d = 0; d < draw_count; ++d) {
        const CaptureDraw& draw = found->draws[d];
        const u32 upto = draw.log_pos <= log_count ? draw.log_pos : log_count;
        if (draw.log_pos > log_count) {
            local_complete = false; // the draw's writes were not all logged: its record is stale
        }
        for (; pos < upto; ++pos) {
            ApplyCaptureEntry(ctx, found->log[pos]);
        }
        // The hook sees the packet at its guest address. A submitted copy has another range;
        // then the record's own base (the Dcb begin field) translates it.
        const u64 packet = (draw.packet >= guest_dcb && draw.packet < submitted_end)
                               ? draw.packet
                               : guest_dcb + (draw.packet - found->base);
        capture_draws.fetch_add(1, std::memory_order_relaxed);
        // Only draws the Ready admission published can ever be compared; materializing the
        // others would copy a full state per draw for nothing.
        if (ready_lookup != nullptr && ready_lookup(packet, stamp)) {
            bool refused = false;
            PublishCaptureRecord(draw, packet, stamp, RecordedStateOf(ctx), refused);
            if (refused) {
                local_refused = true;
            } else {
                ++local_published;
            }
        } else {
            ++local_false;
            const u64 failed = capture_lookup_false.fetch_add(1, std::memory_order_relaxed);
            if (failed < 6) {
                const u64 translated = guest_dcb + (draw.packet - found->base);
                std::fprintf(stderr,
                             "capture: lookup false packet %#llx (raw %#llx, translated %#llx: %d, "
                             "in range %d) stamp %llu; stamp-1 %d, +1 %d; range %#llx..%#llx base "
                             "%#llx\n",
                             (unsigned long long)packet, (unsigned long long)draw.packet,
                             (unsigned long long)translated,
                             ready_lookup != nullptr ? int(ready_lookup(translated, stamp)) : -1,
                             int(draw.packet >= guest_dcb && draw.packet < submitted_end),
                             (unsigned long long)stamp,
                             ready_lookup != nullptr ? int(ready_lookup(packet, stamp - 1)) : -1,
                             ready_lookup != nullptr ? int(ready_lookup(packet, stamp + 1)) : -1,
                             (unsigned long long)guest_dcb,
                             (unsigned long long)submitted_end,
                             (unsigned long long)found->base);
            }
        }
    }
    RecordTable::NoteSubmission(
        stamp, u32(std::min<u64>(u64(draw_count) - local_false, 0xFFFFFFFFu)),
        u32(std::min<u64>(local_published, 0xFFFFFFFFu)), local_refused, local_complete);
    if (ready_lookup != nullptr) {
        const SubmissionDraws sd = ScanSubmissionDraws(guest_dcb, dwords, stamp, ready_lookup);
        diag_matched_ready_in_buffer.fetch_add(sd.ready, std::memory_order_relaxed);
        diag_matched_ready_marked.fetch_add(local_published, std::memory_order_relaxed);
        if (diag_matched_shown.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr,
                         "capture: matched %#llx +%u dwords base %#llx: buffer %llu draws, %llu "
                         "Ready; capture %u draws, %llu published, %llu not Ready; range "
                         "%#llx..%#llx\n",
                         (unsigned long long)guest_dcb, dwords,
                         (unsigned long long)found->base, (unsigned long long)sd.draws,
                         (unsigned long long)sd.ready, draw_count,
                         (unsigned long long)local_published, (unsigned long long)local_false,
                         (unsigned long long)guest_dcb, (unsigned long long)submitted_end);
        }
    }
    for (; pos < log_count; ++pos) {
        ApplyCaptureEntry(ctx, found->log[pos]);
    }
    // The packets after the last hooked call: no draw follows them, but the next submission
    // inherits the state they leave. Folding them into the stitched context only.
    const u64 end = submitted_end;
    if (found->base == guest_dcb && found->next < end && !found->overflow.load(
            std::memory_order_relaxed)) {
        capture_sink = found;
        write_origin = kFoldedWriter;
        write_origin_cb = guest_dcb;
        for (u64 at = found->next; at + 8 <= end;) {
            const u32 header = *reinterpret_cast<const u32*>(at);
            if ((header >> 30) != 3) {
                break;
            }
            const u32 words = ((header >> 16) & 0x3FFF) + 2;
            if (words < 2 || at + u64(words) * 4 > end) {
                break;
            }
            ApplyPacket(ctx, reinterpret_cast<const u32*>(at), (header >> 8) & 0xFF, words - 2);
            at += u64(words) * 4;
        }
        capture_sink = nullptr;
        found->next = end;
    }
    stitched_context = ctx;
    found->submitted = true;
    found->submitted_stamp = stamp;
    capture_submit_cycles.fetch_add(__rdtsc() - t0, std::memory_order_relaxed);
}

void CheckIndex(Group group, const State& state, u32 index, const u32* regs, u64 packet, u32 op,
                bool& all) {
    if (!state.Has(index)) {
        return;
    }
    const u32 expected = state.value[index];
    const u32 actual = regs[TrackedWord(index)];
    group_stats[group].checks.fetch_add(1, std::memory_order_relaxed);
    if (expected != actual) {
        group_stats[group].mismatches.fetch_add(1, std::memory_order_relaxed);
        if (api_cb[index].load(std::memory_order_relaxed) !=
            compare_cb.load(std::memory_order_relaxed)) {
            group_stats[group].other_cb.fetch_add(1, std::memory_order_relaxed);
        }
        RecordCause(group, index);
        NoteExample(group, packet, op, index, expected, actual);
        all = false;
    }
}

void CheckRange(Group group, const State& state, u32 first, u32 last, const u32* regs, u64 packet,
                u32 op, bool& all) {
    for (u32 index = first; index < last; ++index) {
        CheckIndex(group, state, index, regs, packet, op, all);
    }
}

void CheckDrawArgs(const Snapshot& snapshot, const u32* words, u64 packet, bool& all) {
    const u32 op = snapshot.op;
    if (snapshot.kind == 1 && op == 0x2D) { // drawIndexAuto: body[0] is the index count
        const u32 expected = snapshot.api_count;
        const u32 actual = words[1];
        group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
        if (expected != actual) {
            group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
            NoteExample(GDrawArgs, packet, op, 0xFFFFFFFFu, expected, actual);
            all = false;
        }
        return;
    }
    if ((snapshot.kind == 2 || snapshot.kind == 3) && op == 0x27) { // DRAW_INDEX_2
        const u32 expected_count = snapshot.api_count;
        // DRAW_INDEX_2: max size, base low, base high, index count, draw initiator.
        const u32 actual_count = words[4];
        group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
        if (expected_count != actual_count) {
            group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
            NoteExample(GDrawArgs, packet, op, 0xFFFFFFFEu, expected_count, actual_count);
            all = false;
        }
        if (snapshot.kind == 2) {
            const u64 expected_addr = snapshot.api_addr & ~u64(1);
            const u64 actual_addr = u64(words[2]) | (u64(words[3]) << 32);
            group_stats[GDrawArgs].checks.fetch_add(1, std::memory_order_relaxed);
            if (expected_addr != actual_addr) {
                group_stats[GDrawArgs].mismatches.fetch_add(1, std::memory_order_relaxed);
                NoteExample(GDrawArgs, packet, op, 0xFFFFFFFDu, u32(expected_addr),
                            u32(actual_addr));
                all = false;
            }
        }
    }
}

/// BB_GNM_READY_PROBE: one Ready-admitted draw against its API-time snapshot. Counts per group
/// how many draws have every word known (this command buffer or inherited) and equal to PM4,
/// and attributes every unknown or differing word to the last writer of the PM4 packet.
void CompareReadyProbe(const Snapshot& snapshot, const u32* words, const u32* regs) {
    const State& state = snapshot.state;
    probe_stat.draws.fetch_add(1, std::memory_order_relaxed);
    bool full = true;
    bool full_strict = true;
    bool used_inherited = false;
    u32 failed_mask = 0;
    const u32 color_target_mask = regs[TrackedWord(ITargetMask)];
    u32 seen_mask = 0;
    u32 seen_writers[8]{};
    u32 seen_count = 0;
    for (u32 group = 0; group < PGCount; ++group) {
        if (group == PGDrawArgs) {
            // The hook sees the packet the draw call wrote: its arguments are available by
            // construction. The API-vs-packet agreement is reported separately.
            probe_stat.group_complete[PGDrawArgs].fetch_add(1, std::memory_order_relaxed);
            CheckReadyDrawArgs(snapshot, words);
            continue;
        }
        bool ok = true;
        bool ok_strict = true;
        u32 group_cause = 0;
        for (const ProbeRange& range : kProbeRanges[group]) {
            for (u32 i = 0; i < range.count; ++i) {
                const u32 index = range.first + i;
                if (group == PGColorTargets && index >= IColor && index < IColor + kColorTracked) {
                    // Only render targets enabled by the draw's target mask affect recording.
                    const u32 slot = (index - IColor) / kColorRegs;
                    if (((color_target_mask >> slot) & 1u) == 0) {
                        continue;
                    }
                }
                const u8 origin = state.origin[index];
                if (origin == 0) {
                    if (regs[TrackedWord(index)] == 0) {
                        // Never written by the API or the stream, and the command processor also
                        // has the reset value: a recorder can make the same default assumption.
                        probe_stat.words_default[group].fetch_add(1, std::memory_order_relaxed);
                        ok_strict = false;
                        continue;
                    }
                    probe_stat.words_unknown[group].fetch_add(1, std::memory_order_relaxed);
                    probe_stat.word_unknown[index].fetch_add(1, std::memory_order_relaxed);
                    const u32 unknown_writer = reg_writer[index].load(std::memory_order_relaxed);
                    probe_stat.word_unknown_pm4[index][WriterClass(unknown_writer)].fetch_add(
                        1, std::memory_order_relaxed);
                    NoteProbeWriter(unknown_writer, seen_mask,
                                    seen_writers, seen_count, group_cause);
                    ok = false;
                    ok_strict = false;
                    continue;
                }
                if (state.value[index] != regs[TrackedWord(index)]) {
                    probe_stat.words_mismatch[group].fetch_add(1, std::memory_order_relaxed);
                    probe_stat.word_mismatch[index].fetch_add(1, std::memory_order_relaxed);
                    // Split the loss by knowledge source: a recorder keeps per-context state (so
                    // an inherited value is usable), while a stream-folded one is not an API
                    // answer at all. The PM4 writer says whether the final value came from a
                    // hooked function or an inline packet.
                    const u32 api_w = api_writer[index].load(std::memory_order_relaxed);
                    const u32 pm4_w = reg_writer[index].load(std::memory_order_relaxed);
                    const u32 api_class = origin == 2 ? 1u : api_w == kFoldedWriter ? 2u : 0u;
                    probe_stat.word_mismatch_origin[index][api_class].fetch_add(
                        1, std::memory_order_relaxed);
                    std::atomic<u64>& by_origin =
                        api_class == 1 ? probe_stat.mismatch_inherited[group]
                                       : api_class == 2 ? probe_stat.mismatch_stream[group]
                                                        : probe_stat.mismatch_api[group];
                    by_origin.fetch_add(1, std::memory_order_relaxed);
                    const u32 pm4_class = WriterClass(pm4_w);
                    probe_stat.word_mismatch_pm4[index][pm4_class].fetch_add(
                        1, std::memory_order_relaxed);
                    std::atomic<u64>& by_pm4 =
                        pm4_class == 0 ? probe_stat.mismatch_pm4_inline[group]
                                       : pm4_class == 2 ? probe_stat.mismatch_pm4_changed[group]
                                                        : probe_stat.mismatch_pm4_fn[group];
                    by_pm4.fetch_add(1, std::memory_order_relaxed);
                    ok = false;
                    ok_strict = false;
                    continue;
                }
                probe_stat.words_ok[group].fetch_add(1, std::memory_order_relaxed);
                if (origin == 2) {
                    probe_stat.words_inherited[group].fetch_add(1, std::memory_order_relaxed);
                    used_inherited = true;
                    ok_strict = false;
                }
            }
        }
        if (ok) {
            probe_stat.group_complete[group].fetch_add(1, std::memory_order_relaxed);
        } else {
            full = false;
            failed_mask |= u32(1) << group;
        }
        if (!ok_strict) {
            full_strict = false;
        }
        if ((group_cause & kProbeCauseInline) != 0) {
            probe_stat.cause_inline[group].fetch_add(1, std::memory_order_relaxed);
        }
        if ((group_cause & kProbeCauseChanged) != 0) {
            probe_stat.cause_changed[group].fetch_add(1, std::memory_order_relaxed);
        }
        if ((group_cause & kProbeCauseWriter) != 0) {
            probe_stat.cause_writer[group].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (full) {
        probe_stat.full.fetch_add(1, std::memory_order_relaxed);
    } else if ((failed_mask & (failed_mask - 1)) == 0) {
        // Exactly one group is missing: how much a single new hook or rule would buy.
        const u32 group = u32(__builtin_ctz(failed_mask));
        if (group < PGCount) {
            probe_stat.full_without[group].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (full_strict) {
        probe_stat.full_strict.fetch_add(1, std::memory_order_relaxed);
    }
    if (used_inherited) {
        probe_stat.inherited.fetch_add(1, std::memory_order_relaxed);
    }
    for (u32 i = 0; i < seen_count; ++i) {
        StoreProbeWriter(seen_writers[i]);
    }
}

} // namespace

bool Enabled() {
    return enabled.load(std::memory_order_relaxed);
}

bool ReadyProbeEnabled() {
    return ready_probe.load(std::memory_order_relaxed);
}

bool CaptureEnabled() {
    return capture_enabled.load(std::memory_order_relaxed);
}

bool CaptureFoldsWords() {
    return capture_enabled.load(std::memory_order_relaxed) &&
           capture_version.load(std::memory_order_relaxed) == 2;
}

bool PassWanted() {
    static const bool wanted = [] {
        const char* pass = bb_env("BB_GNM_READY_CAPTURE_PASS");
        const char* key = bb_env("BB_GNM_READY_CAPTURE_KEY");
        const char* pool = bb_env("BB_V2_READY_DRAW_POOL");
        const char* record = bb_env("BB_PASS_RECORD_DECIDE");
        return (pass != nullptr && std::strcmp(pass, "shadow") == 0) ||
               (key != nullptr && std::strcmp(key, "shadow") == 0) || // the key needs the same record
               (pool != nullptr && std::strcmp(pool, "shadow") == 0) || // the draw pool cuts them
               bb_env_on("BB_PASS_RECORD_SKIP") != 0 ||
               (record != nullptr &&
                (record[0] == '1' || std::strcmp(record, "shadow") == 0)) || // S2/S3's record
               AdmitWanted(); // the record admission shadow reads the same pass record
    }();
    return wanted;
}

/// BB_GNM_READY_CAPTURE_KEY=shadow: the ready-record extension (the record is only published
/// together with the pass consumer, so the key alone also turns the capture on).
static const bool key_wanted = [] {
    const char* value = bb_env("BB_GNM_READY_CAPTURE_KEY");
    return value != nullptr && std::strcmp(value, "shadow") == 0;
}();

void SetPassSink(PassDrawSink draw, PassEventSink event, PassTaskSink task, bool extended,
                 bool admit) {
    pass_extended.store(extended, std::memory_order_relaxed);
    pass_admit.store(admit, std::memory_order_relaxed);
    pass_task_sink.store(task, std::memory_order_release);
    pass_event_sink.store(event, std::memory_order_release);
    pass_draw_sink.store(draw, std::memory_order_release);
}

void SetFoldRecordHooks(const FoldRecordHooks* hooks) noexcept {
    fold_record_hooks.store(hooks, std::memory_order_release);
}

bool PublishFoldedDraw(const FoldDrawJob& job, bool admitted) noexcept {
    // BB_V2_READY_ADMIT_WORKERS, worker thread: the fold handed this draw's inputs off, so the
    // compact record (or the unready note) is published here instead. The slot was published
    // before this call, so a failed record costs the record, never the admission.
    if (!job.record) {
        // A draw outside the submission's publish range (no record is owed for it; the verdict
        // and its slot are already published).
        return false;
    }
    capture_draws.fetch_add(1, std::memory_order_relaxed);
    capture_v2_draws.fetch_add(1, std::memory_order_relaxed);
    if (!admitted) {
        RecordTable::NoteUnready(job.packet, job.stamp);
        capture_lookup_false.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    CaptureDraw draw;
    draw.packet = job.packet;
    draw.op = u16(job.op);
    draw.addr = job.index_addr;
    draw.count = job.count;
    draw.kind = job.kind;
    bool refused = false;
    PublishCaptureRecord(draw, job.packet, job.stamp, job.draw, refused);
    return !refused;
}

void FlushPassPrefix(std::uint64_t stamp, const std::uint8_t* draw_states,
                     std::size_t first_draw, std::size_t ready_draws,
                     bool finish_submission) noexcept {
    std::vector<PendingPassEntry> entries;
    {
        std::lock_guard lock{pass_pending_mutex};
        for (auto it = pass_pending.begin(); it != pass_pending.end(); ++it) {
            if (it->stamp != stamp) {
                continue;
            }
            std::vector<PendingPassEntry>& all = it->entries;
            std::size_t end = all.size();
            if (!finish_submission) {
                // The stream is in fold order and the draw indices only grow: the first draw the
                // pool has not decided yet ends the ready prefix.
                end = it->cursor;
                while (end < all.size()) {
                    const PendingPassEntry& entry = all[end];
                    if (entry.is_draw && entry.draw_index >= ready_draws) {
                        break;
                    }
                    ++end;
                }
            }
            entries.reserve(end - it->cursor);
            for (std::size_t i = it->cursor; i < end; ++i) {
                entries.push_back(std::move(all[i]));
            }
            it->cursor = end;
            if (finish_submission) {
                pass_pending.erase(it);
            }
            break;
        }
    }
    if (entries.empty()) {
        return;
    }
    // The sinks are installed once, before the fold runs, and never change.
    PassEventSink const event_sink = pass_event_sink.load(std::memory_order_relaxed);
    PassDrawSink const draw_sink = pass_draw_sink.load(std::memory_order_relaxed);
    for (PendingPassEntry& entry : entries) {
        if (entry.is_draw) {
            if (draw_sink == nullptr) {
                continue;
            }
            // The verdict the pool published for this draw; the record's class and the pass's
            // cut read it as if the fold had computed it (1 rejected, 2 admitted).
            entry.draw.ready = entry.draw_index >= first_draw && entry.draw_index < ready_draws &&
                               draw_states[entry.draw_index - first_draw] == 2;
            const u64 t_sink = __rdtsc();
            draw_sink(entry.draw);
            pass_sink_cycles.fetch_add(__rdtsc() - t_sink, std::memory_order_relaxed);
            pass_draws_published.fetch_add(1, std::memory_order_relaxed);
        } else if (event_sink != nullptr) {
            event_sink(entry.event);
            pass_events_published.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void FlushPassSubmission(std::uint64_t stamp, const std::uint8_t* admitted,
                         std::size_t count) noexcept {
    FlushPassPrefix(stamp, admitted, 0, count, true);
}

void QueuePassEventForTest(std::uint64_t stamp, const PassEvent& event) noexcept {
    QueuePassEvent(stamp, event);
}

std::uint32_t QueuePassDrawForTest(std::uint64_t stamp, const PassDraw& draw) noexcept {
    return QueuePassDraw(stamp, draw);
}

const FoldRecordHooks* FoldRecordHooksInstalled() noexcept {
    return fold_record_hooks.load(std::memory_order_acquire);
}

void SetPortTaskContext(std::uint64_t stamp, std::uint64_t packet) {    port_task_stamp = stamp;
    port_task_packet = packet;
}

void NotePortTaskEnqueued(const void* task, bool boundary) {
    PassTaskSink sink = pass_task_sink.load(std::memory_order_relaxed);
    if (sink == nullptr) {
        return;
    }
    if (port_task_stamp == 0) {
        // Outside a submission (the cache work threads also queue ordered tasks): the recorded
        // stream has no stamp to place it in.
        pass_tasks_unplaced.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    PassPortTask out;
    out.stamp = port_task_stamp;
    out.packet = port_task_packet;
    out.kind = reinterpret_cast<std::uint64_t>(task);
    out.boundary = boundary;
    sink(out);
    pass_tasks_published.fetch_add(1, std::memory_order_relaxed);
}

bool NeedsAdmission() {
    return ready_probe.load(std::memory_order_relaxed) ||
           capture_enabled.load(std::memory_order_relaxed);
}

bool AdmitWanted() {
    static const bool wanted = [] {
        const char* value = bb_env("BB_V2_READY_ADMIT_RECORD");
        // "shadow" keeps the 3a-2 dry run; "1" (bb_env_on) makes the verdict itself publish the
        // admission slot when BB_V2_READY_SCAN_OFF_CAPTURED is set. Both need the same record
        // fields and provenance hooks, so both turn them on.
        return value != nullptr && (std::strcmp(value, "shadow") == 0 || value[0] == '1');
    }();
    return wanted;
}

void NoteLibSetReg(std::uint64_t guest_write_addr) {
    if (!AdmitWanted()) {
        return;
    }
    const u64 addr = guest_write_addr & 0xFFFFFFFFFFFFull;
    if (addr == 0) {
        return;
    }
    if (RecordLibWide()) {
        RecordLibWideSet::Note(addr);
    } else {
        RecordLibBase::Note(addr);
    }
}

void Init(unsigned char* image, std::uint64_t size) {
    const bool shadow_on = bb_env_on("BB_GNM_SHADOW");
    const bool probe_on = bb_env_on("BB_GNM_READY_PROBE");
    const char* capture_value = bb_env("BB_GNM_READY_CAPTURE");
    const bool capture_v1 = capture_value != nullptr && std::strcmp(capture_value, "shadow1") == 0;
    const bool pass_on = PassWanted();
    const bool capture_on = (capture_value != nullptr &&
                             (capture_v1 || std::strcmp(capture_value, "shadow") == 0 ||
                              std::strcmp(capture_value, "shadow2") == 0)) ||
                            pass_on || key_wanted;
    if (!shadow_on && !probe_on && !capture_on) {
        return;
    }
    if (capture_on) {
        // The pass consumer reads the stitched records: it needs the v2 fold, never the v1 log.
        capture_version.store(capture_v1 ? 1 : 2, std::memory_order_relaxed);
        capture_enabled.store(true, std::memory_order_relaxed);
        capture_async.store(bb_env_on("BB_GNM_READY_CAPTURE_ASYNC"), std::memory_order_relaxed);
        RecordTable::Reset();
        // The words CLEAR_STATE restores come from the command processor's own defaults, not
        // from a second hand-written table.
        const auto defaults = std::make_unique<Gcn::Regs>();
        defaults->SetDefaults();
        for (u32 i = 0; i < ITracked; ++i) {
            capture_defaults[i] = defaults->reg_array[TrackedWord(i)];
        }
    }
    ready_probe.store(probe_on, std::memory_order_relaxed);
    probe_ready_hooks = probe_on;
    record_admission_masks = AdmitWanted();
    fold_admit.store(AdmitWanted(), std::memory_order_relaxed);
    snapshot_count = probe_on ? kSnapshotCountProbe : kSnapshotCountShadow;
    snapshot_mask = snapshot_count - 1;
    snapshots = std::make_unique<Snapshot[]>(snapshot_count);
    user_data_valid = false;
    // setPointerInUserData reads a 16-entry u16 table of SPI_SHADER_USER_DATA bases. It is an
    // argument of the API call, not PM4: read its address once from the wrapper's own code.
    if (image != nullptr && size > 0x1076390 + 0x60) {
        const u8* fn = image + 0x1076390;
        for (u32 i = 0; i + 7 <= 0x60; ++i) {
            if (fn[i] == 0x48 && fn[i + 1] == 0x8D && fn[i + 2] == 0x35) {
                std::int32_t displacement = 0;
                std::memcpy(&displacement, fn + i + 3, sizeof(displacement));
                const auto* table = fn + i + 7 + displacement;
                if (table >= image && table + sizeof(user_data_base) <= image + size) {
                    std::memcpy(user_data_base, table, sizeof(user_data_base));
                    user_data_valid = true;
                }
                break;
            }
        }
    }
    enabled.store(true, std::memory_order_release);
}

bool WantsOffset(std::uint64_t offset) {
    switch (offset) {
    case 0x10740a0:
    case 0x10741b0:
    case 0x1074360:
    case 0x1074420:
    case 0x1075480:
    case 0x10754f0:
    case 0x10760c0:
    case 0x1076420:
    case 0x1076390:
    case 0x10761a0:
    case 0x1076240:
    case 0x10762f0:
    case 0x10738b0:
    case 0x10739b0:
    case 0x1073090:
    case 0x1073320:
    case 0x10733a0:
    case 0x10734c0:
    case 0x1072fd0:
    case 0x1073fe0:
    case 0x1075370:
    case 0x1076790:
    case 0x10765e0:
        return true;
    default:
        return false;
    }
}

void RecordCall(std::uint64_t offset, std::uint64_t cb, const std::uint64_t* args,
                std::uint64_t before, std::uint64_t after, bool nested) {
    if (!enabled.load(std::memory_order_relaxed)) {
        return;
    }
    if (capture_enabled.load(std::memory_order_relaxed)) {
        if (nested) {
            // The enclosing call's [before, after) covers everything a nested call wrote; folding
            // it here would duplicate the log and its write pointer would look like a rewind.
            capture_nested.fetch_add(1, std::memory_order_relaxed);
            if (CaptureDrawKind(offset) != 0) {
                capture_nested_draws.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        // The capture's own price, measured on every call: TLS accumulation, one atomic flush
        // per thread every 256 calls (a contended fetch_add per call would pollute the number).
        const u64 t0 = __rdtsc();
        RecordCallImpl(offset, cb, args, before, after);
        tls_capture_cycles += __rdtsc() - t0;
        if (++tls_capture_calls >= 256) {
            capture_hook_cycles.fetch_add(tls_capture_cycles, std::memory_order_relaxed);
            capture_hook_calls.fetch_add(tls_capture_calls, std::memory_order_relaxed);
            tls_capture_cycles = 0;
            tls_capture_calls = 0;
        }
        return;
    }
    RecordCallImpl(offset, cb, args, before, after);
}

void ObserveSubmission(const void* words, std::uint32_t dwords, std::uint64_t guest_dcb,
                       std::uint64_t stamp, ReadyLookup ready_lookup,
                       std::shared_ptr<const void> keepalive, SkipDrawFn skip_draw) {
    if (!enabled.load(std::memory_order_relaxed)) {
        return;
    }
    CaptureObserveSubmission(static_cast<const std::uint32_t*>(words), dwords, guest_dcb, stamp,
                             ready_lookup, std::move(keepalive), skip_draw);
}

void WaitSubmission(std::uint64_t stamp) {
    if (!capture_enabled.load(std::memory_order_relaxed)) {
        return; // no table when the capture is off: nothing to retire or wait for
    }
    // Everything of a lower stamp was decoded: its records can never be asked for again, so
    // their slots are reusable (bounded table, the decoder may lag several submissions).
    if (stamp != 0) {
        RecordTable::RetireBefore(stamp);
    }
    WaitForFoldedSubmission(stamp);
}

bool FoldPending(std::uint64_t stamp) {
    if (!capture_enabled.load(std::memory_order_relaxed) ||
        !capture_async.load(std::memory_order_relaxed) || stamp == 0) {
        return false;
    }
    FoldQueue* const queue = fold_queue.load(std::memory_order_acquire);
    if (queue == nullptr) {
        return false;
    }
    std::scoped_lock lock{queue->mutex};
    if (stamp > queue->enqueued) {
        return false; // never queued (the capture was off when it was submitted)
    }
    return queue->finished < stamp;
}

bool CaptureAsync() {
    return capture_enabled.load(std::memory_order_relaxed) &&
           capture_async.load(std::memory_order_relaxed);
}

void CompareDraw(std::uint64_t packet, std::uint32_t op, const std::uint32_t* words,
                 const std::uint32_t* reg_array, bool ready_admitted, std::uint64_t submit_stamp) {
    if (!enabled.load(std::memory_order_relaxed) || words == nullptr) {
        return;
    }
    const u32 header = words[0];
    if ((header >> 30) != 3) {
        return;
    }
    const u32 count = ((header >> 16) & 0x3FFF) + 2;
    pm4_draws.fetch_add(1, std::memory_order_relaxed);
    if (capture_enabled.load(std::memory_order_relaxed)) {
        if (!ready_admitted) {
            return;
        }
        capture_stat.ready_draws.fetch_add(1, std::memory_order_relaxed);
        CaptureRecord record;
        if (RecordTable::Find(packet, submit_stamp, record)) {
            CompareCaptureDraw(record, words, reg_array);
        } else {
            capture_stat.no_record.fetch_add(1, std::memory_order_relaxed);
            if (RecordTable::WasUnready(packet, submit_stamp)) {
                capture_stat.no_record_unready.fetch_add(1, std::memory_order_relaxed);
            } else {
                capture_stat.no_record_unfolded.fetch_add(1, std::memory_order_relaxed);
            }
            if (capture_any_stamp_scans.load(std::memory_order_relaxed) < 8) {
                capture_any_stamp_scans.fetch_add(1, std::memory_order_relaxed);
                if (FindCaptureRecordAnyStamp(packet)) {
                    capture_no_record_other_stamp.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        return;
    }
    Snapshot snapshot;
    if (!FindSnapshot(packet, PacketHash(words, count), snapshot)) {
        unmatched_pm4.fetch_add(1, std::memory_order_relaxed);
        unmatched_by_op[op & 0xFF].fetch_add(1, std::memory_order_relaxed);
        if (ready_probe.load(std::memory_order_relaxed) && ready_admitted) {
            probe_stat.unmatched.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    if (probe_ready_hooks) {
        if (ready_admitted) {
            CompareReadyProbe(snapshot, words, reg_array);
        }
        return;
    }
    compared.fetch_add(1, std::memory_order_relaxed);
    compare_cb.store(snapshot.cb, std::memory_order_relaxed);
    bool all = true;
    const State& state = snapshot.state;
    // The shader block: SPI_SHADER_PGM_LO/HI/RSRC1/2 and USER_DATA_0..15 of each stage.
    for (u32 index : {0u, 1u, 2u, 3u, 20u, 21u, 22u, 23u}) {
        CheckIndex(GProgram, state, index, reg_array, packet, op, all);
    }
    for (u32 index = 4; index < 20; ++index) {
        CheckIndex(GUserData, state, index, reg_array, packet, op, all);
    }
    for (u32 index = 24; index < 40; ++index) {
        CheckIndex(GUserData, state, index, reg_array, packet, op, all);
    }
    CheckRange(GColor, state, IColor, IDepth, reg_array, packet, op, all);
    CheckRange(GDepth, state, IDepth, IBlend, reg_array, packet, op, all);
    CheckRange(GBlend, state, IBlend, IDepthControl, reg_array, packet, op, all);
    CheckRange(GDepthControl, state, IDepthControl, IColorControl, reg_array, packet, op, all);
    CheckRange(GColorControl, state, IColorControl, IScissor, reg_array, packet, op, all);
    CheckRange(GScissor, state, IScissor, ITargetMask, reg_array, packet, op, all);
    CheckRange(GTargetMask, state, ITargetMask, IPrimitive, reg_array, packet, op, all);
    CheckRange(GPrimitive, state, IPrimitive, IInstances, reg_array, packet, op, all);
    CheckRange(GInstances, state, IInstances, IViewport, reg_array, packet, op, all);
    CheckRange(GViewport, state, IViewport, IViewport + kViewportTracked, reg_array, packet, op, all);
    CheckDrawArgs(snapshot, words, packet, all);
    if (all) {
        full_match.fetch_add(1, std::memory_order_relaxed);
    }
}

void NoteRegisterPacket(std::uint32_t first_reg, std::uint32_t count, std::uint64_t packet) {
    if (!enabled.load(std::memory_order_relaxed) ||
        capture_enabled.load(std::memory_order_relaxed)) {
        // The capture does not attribute PM4 packets to API calls; its own log is the record.
        return;
    }
    const u32 writer = BbGnmHooks::WriterOffset(packet);
    for (u32 k = 0; k < count; ++k) {
        const int index = TrackedIndex(first_reg + k);
        if (index >= 0) {
            reg_writer[index].store(writer, std::memory_order_relaxed);
        }
    }
}

void NoteHookCost(std::uint64_t cycles) {
    hook_cycles.fetch_add(cycles, std::memory_order_relaxed);
    hook_samples.fetch_add(1, std::memory_order_relaxed);
}

void ReportReadyProbe(double tsc_hz) {
    const u64 draws = probe_stat.draws.exchange(0);
    const u64 full = probe_stat.full.exchange(0);
    const u64 full_strict = probe_stat.full_strict.exchange(0);
    const u64 inherited = probe_stat.inherited.exchange(0);
    const u64 unmatched = probe_stat.unmatched.exchange(0);
    const u64 calls = probe_calls.exchange(0);
    const u64 cycles = hook_cycles.exchange(0);
    const u64 samples = hook_samples.exchange(0);
    const u64 skipped = probe_fold_skipped.exchange(0);
    const u64 api_stored = api_draws.exchange(0);
    const u64 api_no_packet = api_draws_no_packet.exchange(0);
    const u64 api_overwritten = api_draws_never_compared.exchange(0);
    const u64 pm4 = pm4_draws.exchange(0);
    const auto pct = [&](u64 n) { return draws ? 100.0 * double(n) / double(draws) : 0.0; };
    std::printf("Gnm ready probe: %llu Ready-admitted draws with an API snapshot, %llu full API "
                "state (%.2f%%), %llu without inheritance (%.2f%%), %llu used inheritance; "
                "%llu Ready draws had no API snapshot; %llu hooked calls, %llu ranges not folded\n",
                (unsigned long long)draws, (unsigned long long)full, pct(full),
                (unsigned long long)full_strict, pct(full_strict), (unsigned long long)inherited,
                (unsigned long long)unmatched, (unsigned long long)calls,
                (unsigned long long)skipped);
    std::printf("  snapshots: %llu API draw packets stored, %llu calls without a draw packet, "
                "%llu overwritten before the GPU thread; %llu direct PM4 draws compared against; "
                "%llu calls had no command-buffer slot\n",
                (unsigned long long)api_stored, (unsigned long long)api_no_packet,
                (unsigned long long)api_overwritten, (unsigned long long)pm4,
                (unsigned long long)probe_dcb_miss.exchange(0));
    if (samples != 0 && tsc_hz > 0.0) {
        const double ns = double(cycles) / double(samples) / tsc_hz * 1.0e9;
        const double per_ready = draws ? double(cycles) * 16.0 / double(draws) / tsc_hz * 1.0e6
                                       : 0.0;
        std::printf("  hook cost: %.1f ns per sampled call (1 in 16; %llu samples), "
                    "%.3f us per Ready would-be draw\n",
                    ns, (unsigned long long)samples, per_ready);
    }
    for (u32 group = 0; group < PGCount; ++group) {
        const u64 complete = probe_stat.group_complete[group].exchange(0);
        const u64 ok = probe_stat.words_ok[group].exchange(0);
        const u64 inh = probe_stat.words_inherited[group].exchange(0);
        const u64 def = probe_stat.words_default[group].exchange(0);
        const u64 unknown = probe_stat.words_unknown[group].exchange(0);
        const u64 mismatch = probe_stat.words_mismatch[group].exchange(0);
        const u64 c_inline = probe_stat.cause_inline[group].exchange(0);
        const u64 c_changed = probe_stat.cause_changed[group].exchange(0);
        const u64 c_writer = probe_stat.cause_writer[group].exchange(0);
        std::printf("  %-20s complete %llu of %llu (%5.1f%%); words ok %llu, inherited %llu, "
                    "default 0 %llu, unknown %llu, differ %llu; draws cut: no API writer %llu, "
                    "changed after the call %llu, hooked writer differs %llu\n",
                    ProbeGroupName[group], (unsigned long long)complete,
                    (unsigned long long)draws, pct(complete), (unsigned long long)ok,
                    (unsigned long long)inh, (unsigned long long)def,
                    (unsigned long long)unknown, (unsigned long long)mismatch,
                    (unsigned long long)c_inline, (unsigned long long)c_changed,
                    (unsigned long long)c_writer);
    }
    for (u32 group = 0; group < PGCount; ++group) {
        if (const u64 n = probe_stat.full_without[group].exchange(0)) {
            std::printf("  full state if only %s were missing: %llu (%.1f%%)\n",
                        ProbeGroupName[group], (unsigned long long)n, pct(n));
        }
    }
    struct CauseRow {
        u32 writer;
        u64 count;
    };
    CauseRow rows[kCauseSlots];
    u32 row_count = 0;
    for (u32 slot = 0; slot < kCauseSlots; ++slot) {
        const u64 count = probe_causes[slot].count.exchange(0, std::memory_order_relaxed);
        if (count != 0) {
            rows[row_count++] = {probe_causes[slot].writer.load(std::memory_order_relaxed), count};
        }
    }
    std::sort(rows, rows + row_count,
              [](const CauseRow& a, const CauseRow& b) { return a.count > b.count; });
    if (row_count != 0) {
        std::printf("  top writers of words that are missing or differ (draws):\n");
    }
    for (u32 i = 0; i < row_count && i < 8; ++i) {
        const char* desc = BbGnmHooks::FunctionDesc(rows[i].writer);
        std::printf("    %#07x %-58s %llu draws\n", rows[i].writer, desc ? desc : "",
                    (unsigned long long)rows[i].count);
    }
    struct WordRow {
        u32 index;
        u64 unknown;
        u64 differ;
        u64 unknown_pm4[3]; ///< the PM4 writer of a never-written word: inline, hooked, changed
        u64 origin[3];      ///< the API value's source: hooked call, inherited, stream fold
        u64 pm4[3];         ///< the final PM4 writer of a differing word: inline, hooked, changed
    };
    const auto words = std::make_unique<WordRow[]>(ITracked);
    const auto order = std::make_unique<u32[]>(ITracked);
    u32 word_count = 0;
    for (u32 i = 0; i < ITracked; ++i) {
        WordRow& row = words[word_count];
        row = WordRow{};
        row.index = i;
        row.unknown = probe_stat.word_unknown[i].exchange(0);
        row.differ = probe_stat.word_mismatch[i].exchange(0);
        if (row.unknown == 0 && row.differ == 0) {
            continue;
        }
        for (u32 k = 0; k < 3; ++k) {
            row.unknown_pm4[k] = probe_stat.word_unknown_pm4[i][k].exchange(0);
            row.pm4[k] = probe_stat.word_mismatch_pm4[i][k].exchange(0);
        }
        for (u32 k = 0; k < 3; ++k) {
            row.origin[k] = probe_stat.word_mismatch_origin[i][k].exchange(0);
        }
        order[word_count] = word_count;
        ++word_count;
    }
    // "User data 7" is what the dispatcher places in SPI_SHADER_USER_DATA_xS_7.
    const auto label = [](u32 word) -> const char* {
        static char text[32];
        if (word >= 0x2C0C && word <= 0x2C1B) {
            std::snprintf(text, sizeof(text), " (PS user data %u)", word - 0x2C0C);
            return text;
        }
        if (word >= 0x2C4C && word <= 0x2C5B) {
            std::snprintf(text, sizeof(text), " (VS user data %u)", word - 0x2C4C);
            return text;
        }
        return "";
    };
    const auto print_word = [&](u32 at, bool extended) {
        const WordRow& row = words[at];
        std::printf("    reg 0x%03x%s unknown %llu", TrackedWord(row.index), label(TrackedWord(row.index)),
                    (unsigned long long)row.unknown);
        if (extended) {
            std::printf(" (PM4 inline %llu, hooked %llu, changed %llu)",
                        (unsigned long long)row.unknown_pm4[0],
                        (unsigned long long)row.unknown_pm4[1],
                        (unsigned long long)row.unknown_pm4[2]);
        }
        std::printf(" differ %llu", (unsigned long long)row.differ);
        if (extended) {
            std::printf(" (API %llu, inherited %llu, stream %llu; PM4 inline %llu, hooked %llu, "
                        "changed %llu)",
                        (unsigned long long)row.origin[0], (unsigned long long)row.origin[1],
                        (unsigned long long)row.origin[2], (unsigned long long)row.pm4[0],
                        (unsigned long long)row.pm4[1], (unsigned long long)row.pm4[2]);
        }
        std::printf("\n");
    };
    std::sort(order.get(), order.get() + word_count, [&](u32 a, u32 b) {
        return words[a].unknown > words[b].unknown;
    });
    const u32 unknown_count = u32(std::count_if(order.get(), order.get() + word_count,
                                               [&](u32 at) { return words[at].unknown != 0; }));
    if (unknown_count != 0) {
        std::printf("  top words never written by libGnm (occurrences):\n");
        for (u32 i = 0; i < unknown_count && i < 20; ++i) {
            print_word(order[i], true);
        }
    }
    std::sort(order.get(), order.get() + word_count, [&](u32 a, u32 b) {
        return words[a].differ > words[b].differ;
    });
    const u32 differ_count = u32(std::count_if(order.get(), order.get() + word_count,
                                               [&](u32 at) { return words[at].differ != 0; }));
    if (differ_count != 0) {
        std::printf("  top words where the API value differs from PM4 (occurrences):\n");
        for (u32 i = 0; i < differ_count && i < 20; ++i) {
            print_word(order[i], true);
        }
    }
    // The groups that decide whether a Ready draw can be recorded from the API alone.
    for (const u32 detail_group :
         {PGUserData, PGPsInterface, PGColorTargets, PGVertex, PGViewportScissor}) {
        u32 detail_count = 0;
        for (u32 i = 0; i < word_count; ++i) {
            if (ProbeGroupOf(words[i].index) == int(detail_group)) {
                order[detail_count++] = i;
            }
        }
        if (detail_count == 0) {
            continue;
        }
        std::sort(order.get(), order.get() + detail_count, [&](u32 a, u32 b) {
            return words[a].unknown + words[a].differ > words[b].unknown + words[b].differ;
        });
        std::printf("  %s: top words (occurrences; never written / differs from PM4):\n",
                    ProbeGroupName[detail_group]);
        for (u32 i = 0; i < detail_count && i < 8; ++i) {
            print_word(order[i], true);
        }
    }
    std::printf("  draw args from the call's own packet: count checked %llu, differs %llu; "
                "address checked %llu, differs %llu; drawIndexOffset calls %llu (count/offset in "
                "the packet)\n",
                (unsigned long long)draw_args.count_checked.exchange(0),
                (unsigned long long)draw_args.count_bad.exchange(0),
                (unsigned long long)draw_args.addr_checked.exchange(0),
                (unsigned long long)draw_args.addr_bad.exchange(0),
                (unsigned long long)draw_args.offset_calls.exchange(0));
    std::fflush(stdout);
}

void Report(double tsc_hz) {
    if (!enabled.load(std::memory_order_relaxed)) {
        return;
    }
    if (capture_enabled.load(std::memory_order_relaxed)) {
        ReportCapture(tsc_hz);
        return;
    }
    if (probe_ready_hooks) {
        ReportReadyProbe(tsc_hz);
        return;
    }
    const u64 draws = api_draws.exchange(0);
    const u64 no_packet = api_draws_no_packet.exchange(0);
    const u64 never = api_draws_never_compared.exchange(0);
    const u64 cycles = hook_cycles.exchange(0);
    const u64 samples = hook_samples.exchange(0);
    const u64 pm4 = pm4_draws.exchange(0);
    const u64 cmp = compared.exchange(0);
    const u64 full = full_match.exchange(0);
    const u64 unmatched = unmatched_pm4.exchange(0);
    const u64 ud_ok = user_data_applied.exchange(0);
    const u64 ud_bad = user_data_rejected.exchange(0);

    const double percent = cmp ? 100.0 * double(full) / double(cmp) : 0.0;
    std::printf("Gnm shadow: %llu direct draws from the API, %llu PM4 direct draws, "
                "%llu compared, %.2f%% full match; %llu PM4 draws without a snapshot\n",
                (unsigned long long)draws, (unsigned long long)pm4, (unsigned long long)cmp,
                percent, (unsigned long long)unmatched);
    if (no_packet || never) {
        std::printf("  API draws without a draw packet in the call: %llu; snapshots overwritten "
                    "before the GPU thread saw them: %llu\n",
                    (unsigned long long)no_packet, (unsigned long long)never);
    }
    if (samples != 0 && tsc_hz > 0.0) {
        const double ns = double(cycles) / double(samples) / tsc_hz * 1.0e9;
        const double per_draw = draws ? double(cycles) * 16.0 / double(draws) / tsc_hz * 1.0e6
                                      : 0.0;
        std::printf("  hook cost: %.1f ns per sampled call (1 in 16; %llu samples), "
                    "%.3f us per API draw\n",
                    ns, (unsigned long long)samples, per_draw);
    } else {
        std::printf("  hook cost: not measured yet\n");
    }
    if (ud_ok || ud_bad) {
        std::printf("  user data by slot: %llu applied, %llu with an unknown register\n",
                    (unsigned long long)ud_ok, (unsigned long long)ud_bad);
    }

    struct Row {
        Group group;
        u64 mismatches;
        u64 checks;
    };
    // On the heap: GCC 16 folds std::sort's insertion-sort threshold into a 16-element
    // subscript on a 13-element stack array, which -Werror turns into a false positive.
    const auto rows = std::make_unique<Row[]>(GCount);
    u32 row_count = 0;
    for (u32 group = 0; group < GCount; ++group) {
        const u64 checks = group_stats[group].checks.exchange(0);
        const u64 mismatches = group_stats[group].mismatches.exchange(0);
        if (mismatches != 0) {
            rows[row_count++] = {Group(group), mismatches, checks};
        }
    }
    std::sort(rows.get(), rows.get() + row_count,
              [](const Row& a, const Row& b) { return a.mismatches > b.mismatches; });
    for (u32 i = 0; i < row_count && i < 5; ++i) {
        const Row& row = rows[i];
        const double bad = row.checks ? 100.0 * double(row.mismatches) / double(row.checks) : 0.0;
        Example& example = examples[row.group];
        std::printf("  %s: %llu of %llu words differ (%.1f%%)", GroupName[row.group],
                    (unsigned long long)row.mismatches, (unsigned long long)row.checks, bad);
        if (example.has.exchange(0) != 0) {
            std::printf("; e.g. draw %#llx op 0x%02x index 0x%x: state %#x, PM4 %#x, "
                        "API %#x on cb %#llx (draw cb %#llx)",
                        (unsigned long long)example.packet.load(), example.op.load(),
                        example.index.load(), example.expected.load(), example.actual.load(),
                        example.api_writer.load(), (unsigned long long)example.api_cb.load(),
                        (unsigned long long)example.draw_cb.load());
        }
        std::printf("\n");
        if (const u64 other = group_stats[row.group].other_cb.exchange(0)) {
            std::printf("    %llu mismatches last written on another command buffer\n",
                        (unsigned long long)other);
        }
        // Which writer of the register in the submitted stream explains the difference.
        struct CauseRow {
            u32 writer;
            u64 count;
        };
        CauseRow cause_rows[kCauseSlots];
        u32 cause_count = 0;
        for (u32 slot = 0; slot < kCauseSlots; ++slot) {
            const u64 count = causes[row.group][slot].count.exchange(0, std::memory_order_relaxed);
            if (count != 0) {
                cause_rows[cause_count++] = {
                    causes[row.group][slot].writer.load(std::memory_order_relaxed), count};
            }
        }
        std::sort(cause_rows, cause_rows + cause_count,
                  [](const CauseRow& a, const CauseRow& b) { return a.count > b.count; });
        for (u32 k = 0; k < cause_count && k < 3; ++k) {
            const u32 writer = cause_rows[k].writer;
            const double share = row.mismatches
                                     ? 100.0 * double(cause_rows[k].count) / double(row.mismatches)
                                     : 0.0;
            std::printf("    %5.1f%% ", share);
            if (writer == 0) {
                std::printf("inline/CE/no API packet\n");
            } else if (writer == kWriterChanged) {
                std::printf("packet changed after the call\n");
            } else {
                std::printf("0x%07x %s\n", writer, WantsOffset(writer) ? "(hooked)" : "(not hooked)");
            }
        }
        const u64 not_hooked = why[row.group][0].exchange(0, std::memory_order_relaxed);
        const u64 hooked = why[row.group][1].exchange(0, std::memory_order_relaxed);
        const u64 inline_ce = why[row.group][2].exchange(0, std::memory_order_relaxed);
        if (not_hooked || hooked || inline_ce) {
            std::printf("    by cause: hooked rule %llu, not hooked %llu, inline/CE %llu\n",
                        (unsigned long long)hooked, (unsigned long long)not_hooked,
                        (unsigned long long)inline_ce);
        }
    }
    if (const u64 folds = fold_packets.exchange(0); folds != 0) {
        std::printf("  stream fold: %llu packets applied, %llu ranges stopped early\n",
                    (unsigned long long)folds,
                    (unsigned long long)fold_stops.exchange(0));
        for (u32 reason = 0; reason < 3; ++reason) {
            struct OpRow {
                u32 op;
                u64 count;
            };
            OpRow ops[256];
            u32 op_count = 0;
            for (u32 op = 0; op < 256; ++op) {
                const u64 count = fold_stop_kind[reason][op].exchange(0);
                if (count != 0) {
                    ops[op_count++] = {op, count};
                }
            }
            std::sort(ops, ops + op_count,
                      [](const OpRow& a, const OpRow& b) { return a.count > b.count; });
            for (u32 k = 0; k < op_count && k < 3; ++k) {
                std::printf("    stopped (%u) at %s 0x%02x: %llu\n", reason,
                            reason == 1 && ops[k].op == 0xFF ? "not type 3" : "op", ops[k].op,
                            (unsigned long long)ops[k].count);
            }
        }
    }
    for (u32 group = 0; group < GCount; ++group) {
        examples[group].has.store(0, std::memory_order_relaxed);
        group_stats[group].other_cb.store(0, std::memory_order_relaxed);
        for (u32 slot = 0; slot < kCauseSlots; ++slot) {
            causes[group][slot].count.store(0, std::memory_order_relaxed);
        }
        why[group][0].store(0, std::memory_order_relaxed);
        why[group][1].store(0, std::memory_order_relaxed);
        why[group][2].store(0, std::memory_order_relaxed);
    }
    if (unmatched != 0) {
        struct OpRow {
            u32 op;
            u64 count;
        };
        OpRow ops[256];
        u32 op_count = 0;
        for (u32 op = 0; op < 256; ++op) {
            if (const u64 count = unmatched_by_op[op].exchange(0)) {
                ops[op_count++] = {op, count};
            }
        }
        std::sort(ops, ops + op_count,
                  [](const OpRow& a, const OpRow& b) { return a.count > b.count; });
        for (u32 i = 0; i < op_count && i < 5; ++i) {
            std::printf("  no API snapshot: opcode 0x%02x, %llu draws\n", ops[i].op,
                        (unsigned long long)ops[i].count);
        }
    }
    std::fflush(stdout);
}

#if defined(BB_GNM_STATE_TEST)
namespace Test {
void Reset() {
    snapshot_count = kSnapshotCountShadow;
    snapshot_mask = snapshot_count - 1;
    ready_probe.store(false);
    probe_ready_hooks = false;
    snapshots = std::make_unique<Snapshot[]>(snapshot_count);
    capture_enabled.store(false, std::memory_order_relaxed);
    RecordTable::Reset(); // tests never start the async worker
    stitched_context = State{};
    for (DcbState& dcb : dcbs) {
        dcb.used.store(0, std::memory_order_relaxed);
        dcb.cb = 0;
        dcb.last_end = 0;
        dcb.fill_pending = false;
        dcb.state.Clear();
        ResetCapture(dcb.capture);
    }
    for (u32 i = 0; i < 16; ++i) {
        user_data_base[i] = 0x2C08;
    }
    user_data_valid = true;
    api_draws.store(0);
    api_draws_no_packet.store(0);
    api_draws_never_compared.store(0);
    pm4_draws.store(0);
    compared.store(0);
    full_match.store(0);
    unmatched_pm4.store(0);
    user_data_applied.store(0);
    user_data_rejected.store(0);
    for (auto& count : unmatched_by_op) {
        count.store(0);
    }
    for (GroupStat& stat : group_stats) {
        stat.checks.store(0);
        stat.mismatches.store(0);
    }
    for (Example& example : examples) {
        example.has.store(0);
    }
    for (auto& writer : reg_writer) {
        writer.store(0);
    }
    for (auto& group : causes) {
        for (CauseStat& cause : group) {
            cause.writer.store(0);
            cause.count.store(0);
        }
    }
    for (auto& group : why) {
        for (auto& count : group) {
            count.store(0);
        }
    }
    for (auto& value : global_valid) {
        value.store(0);
    }
    for (auto& slot : probe_causes) {
        slot.writer.store(0);
        slot.count.store(0);
    }
    probe_calls.store(0);
    probe_fold_skipped.store(0);
    probe_dcb_miss.store(0);
    probe_stat.draws.store(0);
    probe_stat.full.store(0);
    probe_stat.full_strict.store(0);
    probe_stat.inherited.store(0);
    probe_stat.unmatched.store(0);
    for (u32 i = 0; i < PGCount; ++i) {
        probe_stat.group_complete[i].store(0);
        probe_stat.words_ok[i].store(0);
        probe_stat.words_inherited[i].store(0);
        probe_stat.words_default[i].store(0);
        probe_stat.words_unknown[i].store(0);
        probe_stat.words_mismatch[i].store(0);
        probe_stat.cause_inline[i].store(0);
        probe_stat.cause_changed[i].store(0);
        probe_stat.cause_writer[i].store(0);
        probe_stat.full_without[i].store(0);
        probe_stat.mismatch_api[i].store(0);
        probe_stat.mismatch_inherited[i].store(0);
        probe_stat.mismatch_stream[i].store(0);
        probe_stat.mismatch_pm4_inline[i].store(0);
        probe_stat.mismatch_pm4_fn[i].store(0);
        probe_stat.mismatch_pm4_changed[i].store(0);
    }
    for (u32 i = 0; i < ITracked; ++i) {
        probe_stat.word_unknown[i].store(0);
        probe_stat.word_mismatch[i].store(0);
        for (u32 k = 0; k < 3; ++k) {
            probe_stat.word_unknown_pm4[i][k].store(0);
            probe_stat.word_mismatch_pm4[i][k].store(0);
        }
        for (u32 k = 0; k < 3; ++k) {
            probe_stat.word_mismatch_origin[i][k].store(0);
        }
    }
    draw_args.count_checked.store(0);
    draw_args.count_bad.store(0);
    draw_args.addr_checked.store(0);
    draw_args.addr_bad.store(0);
    draw_args.offset_calls.store(0);
}
void SetEnabled(bool value) {
    enabled.store(value);
}
std::uint64_t Compared() {
    return compared.load();
}
std::uint64_t FullMatch() {
    return full_match.load();
}
std::uint64_t Mismatches(unsigned group) {
    return group < GCount ? group_stats[group].mismatches.load() : 0;
}
} // namespace Test
#endif

} // namespace BbGnmShadow
