// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: inFAMOUS's camera log (BB_INF_CAM_LOG), the eyes of scripted navigation: every ~0.5 s
// the camera position (words 48-50 of the game's 240-byte camera constant buffer) and where it
// looks (the w row of the column-major 4x4 matrix in words 0-15), with the draws and frames of
// that interval. The game binds several copies of the buffer per frame (depth prepass, G-buffer,
// ...); they share the camera and differ in the words after it.
//
// Off by default: with BB_INF_CAM_LOG unset no file is opened and no camera bytes are read; the
// hot path only compares a binding's size and checks a cached flag.
// BB_INF_CAM_LOG=1 writes <user>/log/inf_cam.log; any other value is the file's path.
#pragma once

#include "common/types.h"

namespace Vulkan::InfCamLog {

/// Whether the log is on (BB_INF_CAM_LOG set and not 0).
[[nodiscard]] bool Enabled();

/// A guest constant buffer of `size` bytes about to be bound: when it is the game's camera and
/// the interval since the last line passed, appends the camera and the interval's statistics.
/// Called on the recording thread; safe from several threads at once.
void OnConstant(const void* data, u64 size);

} // namespace Vulkan::InfCamLog
