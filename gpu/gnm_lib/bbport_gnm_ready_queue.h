// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: one serial worker for the Ready command-processor scan (BB_V2_READY_SCAN_ASYNC). The
// game's submission thread only queues the submission; the worker runs the scan in submission
// order, and stage A waits for the submission's number before it looks a draw slot up.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace BbGnmReadyQueue {

enum class Mode { Off, Async, Verify };

/// BB_V2_READY_SCAN_ASYNC: unset/0 off, 1 async, verify the old synchronous path too (latched).
[[nodiscard]] Mode Wanted();

struct Job {
    std::uint64_t stamp = 0;
    void (*run)(void* context) noexcept = nullptr;
    /// Keeps the task (and the command buffer copy its input points into) alive.
    std::shared_ptr<void> context;
};

/// Queues a scan; the worker starts on the first job. Backpressure blocks the caller only when
/// hundreds of submissions are already queued (the worker is then not keeping up).
void Enqueue(Job job) noexcept;

/// False when `stamp` was never queued; otherwise waits until that submission's scan is done.
[[nodiscard]] bool WaitForStamp(std::uint64_t stamp) noexcept;

/// Test helper: overrides the latched BB_V2_READY_SCAN_ASYNC mode (Mode::Off restores the env).
void SetModeForTest(Mode mode) noexcept;

/// Test helper: waits until every queued job has run (no reset of the counters).
void DrainForTest() noexcept;

struct Stats {
    std::uint64_t jobs = 0;
    std::uint64_t waits = 0;
    std::uint64_t wait_cycles = 0;
    std::uint64_t backpressure = 0;
    std::uint64_t failures = 0;
};
Stats GetStats() noexcept;

} // namespace BbGnmReadyQueue
