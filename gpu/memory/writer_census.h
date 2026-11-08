// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport BB_WRITER_CENSUS=1 diagnostics: who writes the memory the GPU sees. The libGnm object
// registry feeds candidate pages, a fraction of them is protected read-only every N frames (the
// fault names the writing instruction), and the writes the layer already traps are recorded too.
// Declared copies (guest libc, file reads, DMA) are recorded with their guest caller. Nothing
// changes the render; each entry point returns at once when the switch is off.
#pragma once

#include <cstdint>

namespace BbMem::WriterCensus {

/// BB_WRITER_CENSUS=1 (read once).
bool Enabled();

/// A registry object (texture or buffer) whose pages the GPU may read: a sampling candidate.
void NoteObject(std::uint64_t address, std::uint64_t size);

/// A copy made by a known path (the runtime's libc, a file read, a DMA fill/copy) at `caller`
/// (the guest return address when it is game code, otherwise the host site).
void NoteWrite(std::uint64_t address, std::uint64_t size, int source, std::uint64_t caller);

/// A write caught by the layer's VRAM-copy traps: its instruction and the faulting address.
void NoteLayerFault(std::uint64_t rip, std::uint64_t address);

/// A fault on a page the census protected: records the instruction and lifts the sample trap.
/// Returns true when the fault was the census's own (the write runs again).
bool OnFault(void* context, std::uint64_t address);

/// Frame boundary: arms the next sample of pages every BB_WRITER_CENSUS_PERIOD frames.
void OnFrame(std::uint64_t frame);

/// Cumulative report, from the registry's reporter (BB_GNM_LIB_REPORT seconds).
void Report();

} // namespace BbMem::WriterCensus
