// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the replacement layer for the game's statically linked libGnm. An implementation names a
// libGnm function (from the signature base), an observer that runs before the game's function, and
// optionally a replacement. At image load the signature matcher finds the function in this game's
// eboot and installs the same trampoline the port's other guest hooks use. BB_GNM_LIB=1 turns the
// layer on; per function BB_GNM_LIB_MODE=name=replace chooses replacement instead of observation.
// A replacement returns true when it handled the call and emulated the moved prologue.
#pragma once

#include <cstddef>
#include <cstdint>

#include "shim/fast_entry_hook.h"

namespace Core {
struct GuestRegisterSnapshot;
}

namespace BbGnmLib {

struct ImageRange {
    std::uint64_t address;
    std::uint64_t size;
};

struct Implementation {
    const char* name; // libGnm name as in tools/re/gnm_names.txt (a trailing '?' marks a guess)
    void (*observe)(std::uint32_t tag, const Core::GuestRegisterSnapshot& registers);
    bool (*replace)(std::uint32_t tag, Core::GuestRegisterSnapshot& registers);
    // An entry still unnamed in gnm_names.txt is found by its reference offset (the signature
    // entry is matched by bytes, so it is still version-independent). 0: match by name.
    std::uint64_t bb_offset = 0;
    // The same observer for BB_GNM_FAST_HOOKS=1: it sees the six argument registers only and runs
    // behind the cheap entry trampoline (shim/fast_entry_hook.h). Null: the full observer.
    Core::FastEntryObserver observe_fast = nullptr;
    // Fast replace hook for BB_GNM_DCB_REPLACE: runs behind Core::InstallFastGuestReplaceHook and
    // either returns directly to the guest (`skip_orig != 0`) or falls through (`skip_orig == 0`).
    Core::FastEntryReplacer replace_fast = nullptr;
};

struct CoverageStats {
    std::uint32_t sdk = 0;
    std::uint32_t needed_total = 0;
    std::uint32_t hooked_needed = 0;
    std::uint32_t by_import = 0;
    std::uint32_t inline_covered = 0;
    std::uint32_t at_use_covered = 0;
    std::uint32_t not_needed = 0;
    std::uint32_t missing = 0;
};

/// Before PatchImage. Up to kMaxImplementations (64).
void RegisterImplementation(const Implementation& implementation);
void EnsureRegistered();

/// Before PatchImage: the loader's imported symbols, `stride` bytes each ("NID#lib#mod"), so the
/// coverage line can count the draw commands the game calls as driver imports (inFAMOUS) instead
/// of statically linked libGnm code. Without this call nothing is counted as imported.
void SetImportedNames(const char* names, std::uint64_t stride, std::uint64_t count);

/// BB_GNM_LIB (default on; =0 disables the replacement layer; read once).
bool Enabled();

/// BB_GNM_LIB=1, or BB_GAME_ASYNC wants its draw producers: the implementations must be
/// registered and the image patched. The layer's own consumers (gnm_consts, the object census)
/// stay gated by Enabled() alone.
bool AnyHooksWanted();

/// BB_GNM_LIB=1 and BB_GNM_LIB_VERIFY=1 (read once).
bool VerifyEnabled();

/// BB_GNM_FAST_HOOKS (default 1 with BB_GNM_LIB): observers run behind the fast entry trampoline.
bool FastHooks();

/// SDK version of the signature entry matched for `tag` (0 if unset).
std::uint32_t MatchedSdk(std::uint64_t tag);
void SetMatchedSdkForTest(std::uint64_t tag, std::uint32_t sdk);

/// Introspection for reports and unit tests.
std::uint32_t MaxImplementations();
std::uint32_t ImplementationCount();
const Implementation* GetImplementation(std::uint32_t index);
const Implementation* FindImplementation(const char* name);
std::uint32_t FindImplementationTag(const char* name);
std::size_t NeededCount();
const char* NeededName(std::size_t index);
CoverageStats LastCoverage();
void ReportGameVkHooks();

/// Finds the registered implementations in the image and hooks them. The caller has already
/// checked the image bytes against the first 1.09 build where applicable; this scans only the
/// given executable ranges. `sdk` is the game's procparam SDK version.
void PatchImage(unsigned char* image, std::uint64_t size, std::uint32_t sdk,
                const ImageRange* ranges, std::uint64_t range_count);

} // namespace BbGnmLib
