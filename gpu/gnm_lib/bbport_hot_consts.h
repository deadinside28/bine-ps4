// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_HOT_CONSTS_CENSUS=1 diagnostics. The small (<= 16 KiB) read-only guest buffers
// bound through a snapshot are classified by where the address comes from: a block the game
// allocated inside a command buffer (dcb.allocateFromCommandBuffer), a DumpConstRam target (the
// constant engine's data), the engine's constant ring (a Buffer.initAsConstantBuffer address),
// or a registry object / anything else. Per class: bindings, bytes, snapshot time, and the
// busiest 64 KiB regions; the "other" class is split by the guest mapping that backs it (low
// image/static, flexible memory, direct memory of each PS4 type, unmapped). Buffer.initAsConstantBuffer
// calls also track the engine ring's laps: a region's wrap epoch grows when the address returns
// to the start of the range after a lap. Nothing here changes the render; every entry point
// returns at once when the switch is off. The counts are the input for a later no-snapshot
// binding path.
#pragma once

#include <atomic>
#include <cstdint>

namespace BbHotConsts {

enum Origin : std::uint32_t {
    CommandBuffer = 0, ///< dcb.allocateFromCommandBuffer block, filled once before submission
    ConstRam,          ///< a DumpConstRam target written by the command processor
    EngineRing,        ///< a Buffer.initAsConstantBuffer data address (the engine's ring)
    Other,             ///< a registry object or an address the registry does not know
    OriginCount,
};

/// The mapping behind a class-Other binding (runtime_memory_vma_info; cached per 64 KiB chunk).
enum OtherKind : std::uint32_t {
    LowStatic = 0, ///< below the guest user range: the image's data, stacks, trampolines
    Flexible,      ///< sceKernelMapFlexibleMemory (the game's flexible heap)
    DirectOnion,   ///< direct memory type 0 (WB) or 3 (WC): onion
    DirectGarlic,  ///< direct memory type 1 (WC) or 2 (WB): garlic
    DirectOther,   ///< direct memory type 4..10 (the runtime keeps the number)
    Unmapped,      ///< no live guest mapping (freed, or a host address)
    OtherKindCount,
};

enum Path : std::uint32_t {
    RingStageA = 0, ///< the command thread copied it into its constant ring
    RingResolver,   ///< a resolve worker completed the copy
    Stream,         ///< BufferCache's stream buffer (queued here, copied on a copy thread)
    PathCount,
};

/// Reads BB_HOT_CONSTS_CENSUS once (bbgpu_init), before any hook or binding runs.
void Init();

/// Set once by Init(); an inline load keeps the draw path free while the switch is off.
extern std::atomic<bool> g_census_enabled;
inline bool CensusEnabled() {
    return g_census_enabled.load(std::memory_order_relaxed);
}

/// Starts the census' own report thread when BB_GNM_LIB is off (with it, the registry's reporter
/// prints the census too). Called once from the image patch.
void StartReporter();

/// Hook exit, game thread: dcb.allocateFromCommandBuffer wrote its block into command buffer
/// `cb`; `before`/`after` are the buffer's write pointer at entry and exit, `requested`/`shift`
/// its size and alignment arguments. The game fills the block before submitting the buffer.
void NoteCommandBufferRange(std::uint64_t cb, std::uint64_t before, std::uint64_t after,
                            std::uint64_t requested, std::uint32_t shift);

/// Command processor: a DumpConstRam wrote [address, address + size) in guest memory.
void NoteConstRamWrite(std::uint64_t address, std::uint64_t size);

/// Registry: a Buffer.initAsConstantBuffer data range (the engine rewrites the ring itself).
/// Tracks the ring's laps per discovered region and publishes the range for the class map.
void NoteEngineConstant(std::uint64_t address, std::uint64_t size);

/// One binding that takes a snapshot. The destructor classifies the address and adds the time
/// and bytes; construct it only after the census switch has been checked (off: one load).
class Snapshot {
public:
    Snapshot(std::uint64_t address, std::uint64_t size, Path path);
    ~Snapshot();
    Snapshot(const Snapshot&) = delete;
    Snapshot& operator=(const Snapshot&) = delete;

    /// The bytes this snapshot actually copied (0: a memo/dedup reuse or a failed allocation).
    void Copied(std::uint64_t bytes);
    /// The path gave up (a full ring): this is not a binding, drop it from the totals.
    void Cancel();

private:
    std::uint64_t start_ = 0;
    std::uint64_t address_ = 0;
    std::uint64_t size_ = 0;
    std::uint64_t copied_ = 0;
    std::uint32_t path_ = 0;
};

/// Cumulative report, from the registry's reporter (BB_GNM_LIB_REPORT seconds).
void Report();

} // namespace BbHotConsts
