// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_COHERENCE_CENSUS=1 diagnostics. Classifies the objects the libGnm registry knows
// (static, GPU-only, per-frame, other), attributes the writes into their memory to the paths that
// made them (guest libc, file reads, loader/DMA, GPU, direct guest code) and times the current
// write tracking per class. Nothing here changes the render; the census is read-only state under
// the switch, and every entry point returns immediately when it is off.
#pragma once

#include <cstdint>

namespace BbGnmCensus {

enum Source : std::uint32_t {
    Libc = 0,    ///< guest memcpy/memset/memmove through the runtime's libc
    File,        ///< reads into guest memory (runtime_file.c)
    Loader,      ///< resource loaders / the note-write hook
    Dma,         ///< CPU-side fills and copies the GPU library performs
    Gpu,         ///< GPU writes the buffer cache hears of (render targets, UAVs)
    Direct,      ///< the game's own stores caught by page tracking
    Command,     ///< command-processor writes into guest memory
    SourceCount,
};

enum Class : std::uint32_t {
    Unknown = 0,
    Static,   ///< created/filled and unchanged for kStaticFrames
    GpuOnly,  ///< written by the GPU (render targets, compute outputs), not by the CPU recently
    PerFrame, ///< written on most frames (constants, dynamic vertices)
    Other,
    ClassCount,
};

bool Enabled();

/// Registry events. The *Object calls register/update an object, the *Binding calls also count a
/// draw reference (T#/V#) against the object's current class.
void NoteTextureObject(std::uint64_t address, std::uint32_t format, std::uint32_t width,
                       std::uint32_t height, std::uint32_t levels);
void NoteBufferObject(std::uint64_t address, std::uint64_t size);
void NoteTextureBinding(std::uint64_t address, std::uint32_t format, std::uint32_t width,
                        std::uint32_t height, std::uint32_t levels);
void NoteBufferBinding(std::uint64_t address, std::uint64_t size);

/// A texture bound as a render/depth target or a storage image (GPU writes it).
void NoteGpuTarget(std::uint64_t address, std::uint64_t size);

/// A write into guest memory, by path.
void NoteWrite(std::uint64_t address, std::uint64_t size, Source source);

/// Current write-tracking cost around a call: start at entry, end with the range it handled.
std::uint64_t BeginAccounting();
void EndAccounting(std::uint64_t start, std::uint64_t address, std::uint64_t size);

/// Cumulative report, from the registry's reporter (BB_GNM_LIB_REPORT seconds).
void Report();

} // namespace BbGnmCensus

extern "C" {
/// Set once when libbbgpu is loaded (BB_COHERENCE_CENSUS=1): the C runtime checks it before
/// calling the counter, so an ordinary run pays one load and branch per guest libc copy.
extern int bbgpu_coherence_census;
void bbgpu_coherence_note_write(std::uintptr_t address, std::uint64_t size, int source);
}
