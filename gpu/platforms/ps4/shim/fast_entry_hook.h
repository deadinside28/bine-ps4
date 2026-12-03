// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: a cheap observer at the entry of a game's function. The full guest hook
// (bbport_guest_code_hooks.h) saves every register, the flags, MXCSR and 16 YMM registers because
// it may sit anywhere; at a function's first instruction the System V ABI makes most of that
// dead: [rsp] is the return address, the flags and r10/r11 are not live, MXCSR and the callee-saved
// registers survive any C++ callee, and the upper YMM halves and xmm8-15 are caller-saved. This
// trampoline keeps only what an entry can still hold: the six integer argument registers, rax (the
// vector-register count of a variadic call) and xmm0-7 (the float arguments).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace Core {

/// The integer argument registers of the System V ABI, nothing else of the game's state.
struct FastEntryArgs {
    std::uint64_t rdi;
    std::uint64_t rsi;
    std::uint64_t rdx;
    std::uint64_t rcx;
    std::uint64_t r8;
    std::uint64_t r9;
};

/// Called on the game's thread, on its stack, before the function runs; it cannot change anything.
using FastEntryObserver = void(__attribute__((sysv_abi)) *)(std::uint64_t tag,
                                                              const FastEntryArgs* args);

/// Outcome of a fast replace hook at a guest function's entry.
/// Under the System V x86-64 ABI, a two-u64 struct is returned in (RAX = ret_rax, RDX = skip_orig).
struct FastReplaceOutcome {
    std::uint64_t ret_rax;   ///< Value returned to the guest in RAX when skip_orig != 0.
    std::uint64_t skip_orig; ///< Non-zero: immediate `ret` to guest; 0: execute original prologue.
};

static_assert(sizeof(FastReplaceOutcome) == 16, "FastReplaceOutcome must fit in RAX:RDX");

/// Called on the game's thread, on its stack, at function entry. May return skip_orig != 0 to
/// replace the call and return ret_rax immediately, or skip_orig == 0 to fall through into the
/// original guest function prologue with all entry arguments and xmm0-7 restored.
using FastEntryReplacer = FastReplaceOutcome(__attribute__((sysv_abi)) *)(
    std::uint64_t tag, const FastEntryArgs* args);

/// True when the first instructions at `code` (the `span` bytes and a few after) read neither the
/// flags nor r10/r11 before writing them, so the fast trampoline may clobber them.
bool FastEntryPrologueSafe(const std::uint8_t* code, std::size_t span);

/// Installs `observer` at the entry of the function at `address`, over `expected_instructions`
/// (checked byte for byte, whole position-independent instructions, at least 5 bytes). False: the
/// check of FastEntryPrologueSafe failed or the install of InstallGuestCodeHook would fail; the
/// caller falls back to InstallGuestCodeHook then. Only for a function's first instruction.
bool InstallFastGuestEntryHook(void* address, std::span<const std::uint8_t> expected_instructions,
                               std::uint64_t tag, FastEntryObserver observer);

/// Installs `replacer` at the entry of the function at `address`, over `expected_instructions`.
/// On each call, if `replacer` returns `skip_orig != 0`, the trampoline restores `xmm0-7` and
/// returns `ret_rax` directly to the guest caller via `ret` without touching the original function.
/// If `replacer` returns `skip_orig == 0`, the trampoline restores `rdi..r9`, `rax`, and `xmm0-7`
/// and transparently falls through into the relocated original prologue and function body.
bool InstallFastGuestReplaceHook(void* address, std::span<const std::uint8_t> expected_instructions,
                                 std::uint64_t tag, FastEntryReplacer replacer);

} // namespace Core
