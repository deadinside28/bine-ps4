// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: every thread's stack on a GPU watchdog, through the loader's SIGUSR2 handler.
#pragma once

namespace Vulkan {

/// Asks every thread of the process to print its frame-pointer chain and registers (the SIGUSR2
/// handler in src/probe.c runs in the target thread; a watchdog cannot backtrace other threads
/// itself). The kernel stack of each thread follows the handle, so it says what it waits on.
/// No-op on Windows (the handler is the runtime's).
void DumpAllThreadStacks(const char* bine_reason);

} // namespace Vulkan
