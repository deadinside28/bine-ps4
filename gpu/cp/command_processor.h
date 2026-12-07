// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport cp: the command processor. Games submit command buffers (graphics: draw and constant
// engine buffers; compute: ring buffers per queue); one thread (bb:GpuComm) decodes them in order,
// keeps the register state, hands draws and dispatches to the renderer and does what the other
// packets ask (fences, memory writes, waits, predication, the constant RAM).
//
// Each submission is a walk over its buffer and the indirect buffers it calls, kept as a stack
// of positions: a packet that has to wait (WAIT_REG_MEM, MEM_SEMAPHORE, REWIND, the constant
// engine) leaves the walk where it is, and the thread goes on with the other queues' work, as the
// hardware's queues run side by side. Commands from other threads (SendCommand) run between
// packets.
#pragma once

#include <array>
#include <span>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <chrono>
#include <memory>
#include <optional>
#include <semaphore>
#include <thread>
#include <vector>

#include "platform/ps4_common.h"
#include "cp/cp_packets.h"
#include "platform/gnm/gnm.h"
#include "gcn/regs_targets.h"
#include "gcn/regs.h"

namespace Vulkan {
class Rasterizer;
class DrawPreparation;
} // namespace Vulkan

namespace BbVideoOut {
struct Port;
}

namespace BbCp::Diagnostics {
struct SubmittedCopy;
}

namespace BbCp {
namespace ZeroCp {
struct AssembledSubmissionPlan;
struct ZeroCpCeState;
class ZeroCpInFlightTracker;
} // namespace ZeroCp

using Gcn::CbDbExtent;
using Gcn::ComputeProgram;
using Gcn::RegDirty;
using Gcn::Regs;

class CommandProcessor {
public:
    [[nodiscard]] u32 NumCounterPairs() const noexcept { return num_counter_pairs; }
    void SetIndirectArgsAddr(std::uint64_t addr) noexcept { indirect_args_addr = addr; }
public:
    static constexpr u32 GfxQueueId = 0;
    static constexpr u32 NumGfxRings = 1;     ///< the high-priority ring is the system's
    static constexpr u32 NumComputePipes = 7; ///< the eighth is the system's
    static constexpr u32 NumQueuesPerPipe = 8;
    static constexpr u32 NumComputeRings = NumComputePipes * NumQueuesPerPipe;
    static constexpr u32 NumTotalQueues = NumGfxRings + NumComputeRings;
    /// Top-level graphics submissions are numbered for the draw preparation workers.
    static constexpr u64 NoSeq = ~0ull;

    CommandProcessor();
    ~CommandProcessor();

    /// force_copy owns transient internal commands even when guest buffer copying is disabled.
    void SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb, bool force_copy = false);
    void SubmitAsc(u32 gnm_vqid, std::span<const u32> acb);
    /// sceGnmSubmitDone. `frame`: the guest's frame number, reported finished
    /// (BbGnm::NoteFramesRetired) once the GPU has done everything submitted so far.
    void SubmitDone(u64 frame = 0) noexcept;
    void WaitGpuIdle() noexcept;
    /// Nothing to decode, and (BB_WORK_RETIRED, default) the draw recording thread and the fences
    /// it deferred are done too. sceGnmSubmitDone does not block the guest when this is true.
    bool IsGpuIdle() const;

    void SetVoPort(BbVideoOut::Port* port) {
        vo_port = port;
    }
    /// The renderer the draws and dispatches of every queue go to.
    void BindRasterizer(Vulkan::Rasterizer* renderer) {
        rasterizer = renderer;
    }

    /// Runs `command` on the command processor's thread, between packets.
    /// `sync`: the caller waits until it has run (a flush that the caller must see finished).
    template <bool sync = false>
    void SendCommand(auto&& command) {
        if constexpr (!sync) {
            Enqueue(std::move(command));
            return;
        }
        std::binary_semaphore ran{0};
        Enqueue([&] {
            command();
            ran.release();
        });
        ran.acquire();
    }

    /// Like SendCommand, for work that only queues an ordered task into the draw pipe (it needs no
    /// idle recording thread): run without draining the draw pipe first. With pass workers a drain
    /// waits for every open pass (~3.5 ms; 50 a second for the signal thread's flush requests).
    void SendLightCommand(auto&& func) {
        std::scoped_lock lock{submit_mutex};
        light_commands.emplace_back(std::move(func));
        ++num_commands;
        submit_cv.notify_one();
    }

    /// The compute program of the queue being decoded.
    ComputeProgram& GetCsRegs() {
        return queues[current_queue < 0 ? 0 : current_queue].cs_state;
    }

    std::thread::id GetGpuCommandProcessorThread() const {
        return thread_id;
    }

    /// A compute ring the game mapped (sceGnmMapComputeQueue).
    struct AscQueueInfo {
        static constexpr size_t SplitBufferDwords = 1024;
        VAddr ring_base;
        u32* rptr;
        u32 ring_dwords;
        u32 pipe;
        std::array<u32, SplitBufferDwords> split_packet; ///< a packet split by the ring's end
        u32 split_dwords;
    };
    BinePs4::SlotVector<AscQueueInfo> asc_queues{};

    /// The register-writing packets' effect on `regs` (shared with the draw preparation workers,
    /// which replay the stream): the blocks written go to `dirty`, the packet into `checksum`
    /// (equal checksums at a draw mean equal register files).
    /// `touched`: also marks the blocks there (the reset of a CLEAR_STATE then restores only them).
    /// `packet_guest`: where the packet is in guest memory (the walk may see a copy); 0 when the
    /// caller only replays a copy and must not feed the BB_GNM_SHADOW writer attribution.
    static void ApplyGraphicsRegisterPacket(Regs& regs, const u32* packet, u64& checksum,
                                            RegDirty* dirty = nullptr,
                                            Gcn::RegTouched* touched = nullptr, bool hash = true,
                                            u64 packet_guest = 0);
    static u64 HashRegisterPacket(u64 checksum, const u32* words, u32 count);

    Regs regs{};
    /// Render target extents from the driver's NOP hints after CB/DB setup.
    std::array<CbDbExtent, Gcn::NUM_COLOR_BUFFERS> last_cb_extent{};
    CbDbExtent last_db_extent{};
    /// BB_READY_VALUE_REGISTRY: the last CB/DB register signature handed to the target registry.
    u64 ready_targets_signature = ~0ull;
    /// Register blocks written since the last draw handed to the draw recording thread.
    RegDirty pipe_dirty;
    /// Monotonically incremented whenever graphics registers in `regs` / `pipe_dirty` are
    /// modified on the command processor thread, so TryExecuteSpan can skip redundant hashing.
    u64 reg_gen = 0;
    /// Last steady_clock timestamp (ns) when getrusage(RUSAGE_THREAD) was sampled in EndGraphics.
    u64 last_rusage_ns = 0;
    /// `regs`' blocks written since the last CLEAR_STATE (Gcn::ResetRegs).
    Gcn::RegTouched gfx_touched;
    /// Running checksum of graphics-register packets (ApplyGraphicsRegisterPacket).
    u64 gfx_reg_checksum{};

private:
    struct Level {
        const u32* begin;
        const u32* at;
        const u32* end;
        int depth;
        bool prepared; ///< the submission's own buffer: its direct draws were prepared ahead
        bool entered;  ///< its start seen (statistics scan, constant engine counters reset)
        const u32* prev_at = nullptr; ///< the packet walked before this one, and the header it was walked with
        u32 prev_header = 0;
        int recoveries = 0;
        const u32* guest_begin = nullptr; ///< `begin` in guest memory (the buffer may be a copy)
        u64 stamp = 0; ///< the submission's BbStats::guest_submit_stamp (BB_GAME_ASYNC)
        /// The last move that was not a step over the packet just walked (a recorded span or a
        /// COND_EXEC skip): a bad packet that follows is reported with it.
        JumpInfo last_jump{};
    };
    /// Guest address of a packet in a level (the walk may see a copy of the buffer).
    static u64 GuestPacket(const Level& level, const u32* packet) {
        return reinterpret_cast<u64>(level.guest_begin) +
               u64(packet - level.begin) * sizeof(u32);
    }
    /// A command buffer and the indirect buffers it called, as a stack.
    struct Walk {
        std::array<Level, 10> levels;
        int top = -1;
        void Push(std::span<const u32> buffer, int depth, bool prepared = false,
                  const u32* guest = nullptr) {
            ASSERT_MSG(top + 1 < int(levels.size()), "indirect buffers nested too deep");
            const u32* begin = buffer.data();
            levels[++top] = {begin, begin, begin + buffer.size(), depth, prepared, false, nullptr, 0, 0,
                             guest ? guest : begin};
            // An indirect buffer runs inside its caller's submission.
            levels[top].stamp = top > 0 ? levels[top - 1].stamp : 0;
        }
        /// A chained INDIRECT_BUFFER replaces the buffer being walked at the same level: the
        /// command processor does not return to the dwords after the chain packet.
        void Replace(std::span<const u32> buffer, const u32* guest = nullptr) {
            ASSERT(top >= 0);
            Level& level = levels[top];
            level.begin = buffer.data();
            level.at = level.begin;
            level.end = level.begin + buffer.size();
            level.prev_at = nullptr;
            level.prev_header = 0;
            level.guest_begin = guest ? guest : level.begin;
            level.last_jump = {};
        }
        bool Done() const {
            return top < 0;
        }
    };
    /// The constant engine's counters (shared by the CCB and DCB of a submission).
    struct ConstantEngine {
        u32 ce_count = 0;
        u32 de_count = 0;
        u64 ce_dst_base = 0;
        void Reset() {
            ce_count = de_count = 0;
        }
    };
    using SubmittedCopy = Diagnostics::SubmittedCopy;
    /// One submission of any queue.
    struct Work {
        std::span<const u32> dcb; ///< graphics: the draw buffer; compute: the ring part
        std::span<const u32> ccb; ///< the constant engine's buffer
        Walk walk;
        Walk ce;
        u32 queue = 0;
        u64 seq = NoSeq;
        u64 stamp = 0; ///< BbStats::guest_submit_stamp when made
        bool started = false;
        bool ce_started = false;
        bool ccb_prescanned = false;
        bool shadow_skipped = false;
        bool draw_prep_skipped = false;
        std::shared_ptr<SubmittedCopy> copy;
        /// The packet that waited, tried again next time (its registers are applied already).
        const u32* waiting_at = nullptr;
        std::chrono::steady_clock::time_point wait_start{};
        bool wait_met_at_once = false;
        /// Compute: a packet completed from the ring's end and start, and the dwords of the
        /// level it takes.
        std::vector<u32> assembled;
        u32 assembled_used = 0;
        /// Compute: DMA_DATA that patch a later DISPATCH_DIRECT's dimensions (an indirect
        /// dispatch).
        struct IndirectPatch {
            const u32* packet;
            VAddr args;
        };
        std::vector<IndirectPatch> patches;
        void* direct_spans = nullptr;
        u32 next_direct_span = 0;
        std::size_t zero_cp_op_cursor = 0;
        u32 zero_cp_hashed_slice = 0;
        u32 zero_cp_hashed_off = 0;
        u32 zero_cp_skip_reg_dcb_off = ~0u;
        std::unique_ptr<ZeroCp::AssembledSubmissionPlan> zero_cp_plan;
        struct DryRunPreState {
            Regs regs{};
            ComputeProgram cs{};
            std::array<CbDbExtent, Gcn::NUM_COLOR_BUFFERS> cb{};
            CbDbExtent db{};
            VAddr indirect = 0;
            std::unique_ptr<ZeroCp::ZeroCpCeState> ce{};
        };
        std::unique_ptr<DryRunPreState> dry_run_pre;

        ~Work();
    };
    enum class Status { Done, Wait };
    enum class Step { Next, Moved, Wait };

public:
    /// BB_CP_FASTPATH: Off (the regular walk), On (batched register packets and padding),
    /// Verify (On, every packet also applied the regular way and the results compared).
    enum class CpFastPath : u8 { Off, On, Verify };
    static CpFastPath FastPathMode();

private:

    struct Queue {
        std::mutex mutex;
        std::deque<std::unique_ptr<Work>> works;
        ComputeProgram cs_state{};
    };

    // Thread.
    void Run(std::stop_token stop);
    /// BB_STALL_REPORT (default on, =0 off): when the queues make no progress, or the guest
    /// submits nothing, for 5 s, prints once what each queue is at, the fences waiting for the
    /// GPU and the last labels written (a guest waiting for a label that never comes).
    void StallWatch(std::stop_token stop);
    void ReportStall(const char* why);
    void WaitForWork(std::stop_token stop);
    void RunCommands();
    void AfterBatch();
    void SignalDecodedFrames(bool skip_flush = false);
    void SignalGpuIdle(u64 generation, u64 retired_decode_seq = 0);
    size_t QueueSize(u32 queue);
    /// Hands `command` to the GPU thread (submit_mutex; wakes it when it sleeps).
    void Enqueue(BinePs4::UniqueFunction<void()>&& command) {
        std::scoped_lock guard{submit_mutex};
        commands.emplace_back(std::move(command));
        ++num_commands;
        submit_cv.notify_one();
    }

    // Graphics.
    Status RunGraphics(Work& work);
    template <bool Profile>
    Status RunGraphicsImpl(Work& work);
    template <bool Profile>
    Status RunZeroCpPlan(Work& work);
    void VerifyZeroCpDryRun(const Work& work, const Regs& pre_regs,
                            const ComputeProgram& pre_cs,
                            const std::array<CbDbExtent, Gcn::NUM_COLOR_BUFFERS>& pre_cb,
                            CbDbExtent pre_db, VAddr pre_indirect,
                            const ZeroCp::ZeroCpCeState& pre_ce) noexcept;
    template <bool Profile>
    void BeginGraphics(Work& work);
    template <bool Profile>
    void EndGraphics(Work& work);
    template <bool Profile>
    Step Graphics(Work& work, Level& level, const u32* packet, u32 body_words);
    /// BB_CP_FASTPATH: consumes the run of filler, NOP and register-only packets at
    /// `level.at`; false when the packet there needs the regular walk (it is left untouched).
    template <bool Profile>
    bool FastPackets(Work& work, Level& level, CpFastPath mode);
    template <bool Profile>
    Status RunConstantEngine(Work& work);
    void SetContextRegHints(const u32* body, u32 body_words);
    /// BB_READY_VALUE_REGISTRY: registers the draw's CB/DB targets in the by-value registry once
    /// per changed register signature (not per draw).
    void NoteReadyTargets();
    void Draw(Level& level, Op op, const u32* packet, u32 body_words);
    bool WaitRegMemGraphics(Work& work, const u32* body, bool retry);
    void CopyData(const u32* body);
    bool PredicationSkips(u32 header);
    void SyncForCpuRead(VAddr address, u64 size);

    // Compute.
    Status RunCompute(Work& work);
    template <bool Profile>
    Status RunComputeImpl(Work& work);
    Step Compute(Work& work, Level& level, const u32* packet, u32 body_words);
    void ReleaseMemory(const ReleaseMem& release, u32 pipe_id);

    // Fences handed to the draw recording thread: met in stream order for WAIT_REG_MEM.
    void NotePending(VAddr address, u64 value, u32 bytes, bool eop);
    void NotePendingEop(const EventWriteEop& eop);
    void NotePendingEos(const EventWriteEos& eos);
    void NotePendingWrite(VAddr address, const u32* data, u32 bytes);
    bool PendingFenceValue(VAddr address, u32& value);
    void DropReachedFences();

    Vulkan::Rasterizer* rasterizer{};
    BbVideoOut::Port* vo_port{};
    const bool guest_markers_enabled;

    std::array<Queue, NumTotalQueues> queues{};
    u32 num_mapped_queues{1}; ///< graphics, and compute up to the highest queue used
    int current_queue = -1;

    VAddr indirect_args_addr{};
    u32 num_counter_pairs = 8; ///< occlusion counter pairs (depth blocks) of a base PS4
    u64 pixel_counter{};
    ConstantEngine cblock;
    static std::array<u8, 48 * 1024> constant_ram;

    /// SET_PREDICATION: evaluated at the first predicated draw or dispatch after it, once the GPU
    /// has done the work before (the results are GPU-written).
    struct Predication {
        struct Test {
            u32 op;
            VAddr address;
        };
        std::vector<Test> tests; ///< ORed (continued predicates)
        bool active = false;
        bool evaluated = false;
        bool skip = false;
        bool draw_if_true = true;
        bool hint_no_wait = false;
        u64 skipped = 0;
    } predication;

    struct PendingFence {
        VAddr address;
        u64 data;
        u32 num_bytes;
        u64 position;
    };
    std::deque<PendingFence> pending_fences;

    std::jthread thread;
    std::jthread stall_watch;
    std::thread::id thread_id;
    u32 thread_tid = 0;
    /// The game's submission order: stamping and BB_GAME_ASYNC's scan of the buffer. Held across
    /// the queue enqueue, never by the GPU thread, so the scan does not wait for it either.
    std::mutex submission_order;
    std::mutex submit_mutex;
    std::condition_variable_any submit_cv;
    std::deque<BinePs4::UniqueFunction<void()>> commands;
    std::deque<BinePs4::UniqueFunction<void()>> light_commands; ///< SendLightCommand (submit_mutex)
    std::atomic<u32> num_commands{0};
    std::atomic<u32> num_submits{0};
    std::atomic<bool> submit_done{false};
    std::atomic<bool> work_retired{true};
    // Under submit_mutex.
    u64 submissions_total = 0;
    u64 decoded_total = 0;
    u64 max_decoded_stamp = 0;
    std::deque<std::pair<u64, u64>> frame_ends; ///< (submissions, frame) per sceGnmSubmitDone
    u64 gfx_submit_seq = 0;
    bool skip_repaired_work = false;
    Work* last_decoded = nullptr; ///< BB_TIMELINE
    struct PublishedRmwShadow {
        u64 gfx_stamp = 0;
        u32 vgt_dma_base_hi = 0;
        u32 cp_strmout_cntl = 0;
        bool predication_active = false;
        u64 ce_stamp = 0;
        u64 ce_dst_base = 0;
        std::unique_ptr<std::array<u8, 48 * 1024>> ce_ram;
    };
    mutable std::mutex rmw_pub_mutex;
    std::atomic<bool> ce_pub_wanted{false};
    PublishedRmwShadow published_rmw_shadow{};
    std::unique_ptr<ZeroCp::ZeroCpCeState> submit_ce_shadow;
    std::unique_ptr<ZeroCp::ZeroCpInFlightTracker> submit_in_flight_tracker;
    u32 submit_vgt_dma_base_hi = 0;
    u32 submit_cp_strmout_cntl = 0;
    bool submit_predication_active = false;
    bool submit_rmw_shadow_known = true;
    u64 submit_rmw_unknown_until_stamp = 0;
    std::mutex zero_cp_plan_pool_mutex;
    std::vector<std::unique_ptr<ZeroCp::AssembledSubmissionPlan>> zero_cp_plan_pool;
};

enum class CpuBoundaryReason : u32 {
    None = 0u,
    PendingIrq = 1u << 0,
    GuestWait = 1u << 1,
    SubmitDone = 1u << 2,
    WaitRegMemStall = 1u << 3,
    CpPause = 1u << 4,
};

[[nodiscard]] bool EopLatencyFlushEnabled() noexcept;
void MarkCpuObservedBoundary(u32 reason_mask) noexcept;
[[nodiscard]] u32 PeekCpuObservedBoundary() noexcept;
[[nodiscard]] u32 ConsumeCpuObservedBoundary() noexcept;
[[nodiscard]] void* ActiveRasterizer() noexcept;
void RequestGuestWaitFlush() noexcept;

} // namespace BbCp
