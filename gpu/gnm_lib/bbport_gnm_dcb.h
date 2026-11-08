// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: lock-free fast observers for all 35 DrawCommandBuffer / ComputeCommandBuffer methods in
// bbport_gnm_needed.inc, plus accounting for the 7 NID-imported draw/dispatch driver entries.
#pragma once

#include <cstdint>

namespace BbGnmDcb {

enum class ImportedOp : std::uint8_t {
    DrawIndex = 0,
    DrawIndexAuto = 1,
    DrawIndexOffset = 2,
    DrawIndexIndirect = 3,
    DrawIndirect = 4,
    Dispatch = 5,
    DispatchIndirect = 6,
    Count = 7,
};

struct Summary {
    std::uint64_t total_calls;
    std::uint64_t draw_calls;
    std::uint64_t dispatch_calls;
    std::uint64_t target_calls;
    std::uint64_t userdata_calls;
    std::uint64_t state_calls;
    std::uint64_t sync_calls;
    std::uint64_t alloc_calls;
    std::uint64_t alloc_bytes;
    std::uint64_t imported_draws;
    std::uint64_t imported_dispatches;
    std::uint32_t active_dcbs;
};

/// Registers all 35 dcb.* implementations from bbport_gnm_needed.inc.
void RegisterImplementations();

/// Records a draw/dispatch that entered through libSceGnmDriver NID imports (gnm_commands.cpp).
void NoteImported(ImportedOp op, const std::uint32_t* cmdbuf, std::uint64_t index_addr = 0);

/// Snapshot of DCB and imported counters, and periodic report line.
Summary GetSummary();
void Report();

/// Unit-test helper.
void ResetForTest();

} // namespace BbGnmDcb
