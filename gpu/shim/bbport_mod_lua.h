// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: Lua mods that hook functions of the game by byte signature (docs/MODDING.md). The
// scripts live in <mod>/scripts/*.lua and are loaded once, while the game image is still
// writable; the hooks then run before the game's functions on the game's threads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace BbModLua {

/// Loads the applied mods' scripts and installs their hooks. `image` is the loaded game image
/// (probe.c's buffer), `size` its length; called from bbgpu_patch_image before any game code runs.
/// Never fails the game: a bad script or an unmatched signature is logged and skipped.
void PatchImage(unsigned char* image, std::uint64_t size);

// Test seams (no mods root in a test). They use the same loader as PatchImage.
bool LoadScriptForTest(const char* mod, const char* source_path, const char* text,
                       unsigned char* image, std::uint64_t size);
/// Compiles one script without running it (the SDK examples' syntax check; no game image).
bool CompileScriptForTest(const char* name, const char* text, std::size_t length,
                          std::string& error);
/// A callback seeing every `log()` line (also written to the journal when it is open).
using LogSink = void (*)(void* context, const char* mod, const char* text);
void SetLogSinkForTest(LogSink sink, void* context);
/// How often a script file is checked for changes (0: every hook call; default 1 s).
void SetReloadCheckForTest(std::int64_t nanoseconds);
void ShutdownForTest();

} // namespace BbModLua
