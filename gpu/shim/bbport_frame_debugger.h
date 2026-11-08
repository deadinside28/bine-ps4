// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the in-game frame debugger window (F8): capture the next frame, list its passes and
// draws, highlight or hide one draw, copy its shader hashes and export a mod template. Off by
// default; no capture and no filter means the draw path pays two relaxed atomic loads.
#pragma once

namespace BbOverlay::FrameDebugger {

enum class SelectionFilter { Off, Hide, Isolate };

bool Open();
void SetOpen(bool open);
bool Toggle();
/// True while the window is open: the game gets no mouse or keyboard input.
bool CapturesInput();
/// Scripted tests (BB_MENU_KEYS_FILE): capture the next frame / filter the selected draw.
void CaptureNextFrame();
/// Scripted tests: arm the pick (the next capture also records draw IDs) and wait for a click.
void ArmPick();
void ApplySelectionFilter(SelectionFilter filter);
/// Present thread, under the overlay's ImGui lock.
void Render();

} // namespace BbOverlay::FrameDebugger
