// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the shader programs in a game's own files, found without the game running
// (bb-probe --scan-shaders). A PS4 program ends in an "OrbShdr" block: the code length, its
// GCN type and the shader hash the recompiler keys programs by (Gcn::BinaryInfo). The scanner
// reads every file (and inflates DCX), finds the blocks whose leading "s_mov_b32 vcc_hi, length"
// points at them, and lists the programs. Shared with the shader recipe exporter
// (shader_rebuild_internal.h), so both compute the same hashes as the caches.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "platform/ps4_core_api.h"

namespace BbShaderScan {

inline constexpr char Signature[] = "OrbShdr";
inline constexpr u32 MovVccHi = 0xBEEB03FFu;
inline constexpr u32 BlockSize = 28;

struct VsInputSemanticMeta {
    u8 semantic = 0;
    u8 vgpr = 0;
    u8 size_in_elements = 0;
    u8 reserved = 0;
};

struct VsExportSemanticMeta {
    u8 semantic = 0;
    u8 out_index = 0;
};

struct PsInputSemanticMeta {
    u8 semantic = 0;
    u8 default_value = 0;
    bool is_flat = false;
    bool is_custom = false;
};

struct VsShaderMeta {
    u32 spi_shader_pgm_rsrc1_vs = 0;
    u32 spi_shader_pgm_rsrc2_vs = 0;
    u32 spi_vs_out_config = 0;
    u32 spi_shader_pos_format = 0;
    u32 pa_cl_vs_out_cntl = 0;
    u8 num_input_semantics = 0;
    u8 num_export_semantics = 0;
    std::array<VsInputSemanticMeta, 32> input_semantics{};
    std::array<VsExportSemanticMeta, 32> export_semantics{};
};

struct PsShaderMeta {
    u32 spi_shader_pgm_rsrc1_ps = 0;
    u32 spi_shader_pgm_rsrc2_ps = 0;
    u32 spi_shader_z_format = 0;
    u32 spi_shader_col_format = 0;
    u32 spi_ps_input_ena = 0;
    u32 spi_ps_input_addr = 0;
    u32 spi_ps_in_control = 0;
    u32 spi_baryc_cntl = 0;
    u32 db_shader_control = 0;
    u32 cb_shader_mask = 0;
    u8 num_input_semantics = 0;
    std::array<PsInputSemanticMeta, 32> input_semantics{};
};

struct CsShaderMeta {
    u32 compute_pgm_rsrc1 = 0;
    u32 compute_pgm_rsrc2 = 0;
    std::array<u32, 3> num_thread{64u, 1u, 1u};
};

/// One program in a buffer: where its block and code are, and what the block says.
struct Program {
    u64 hash = 0;
    u32 type = 0;          ///< the OrbShdr type: 0 PS, 1 VS, 2 ES, 3 LS, 4 CS, 5 GS, 7 HS, 8 DS
    u32 length = 0;        ///< code bytes
    u64 header_offset = 0; ///< "OrbShdr" in the scanned buffer
    u64 code_offset = 0;   ///< its first instruction in the scanned buffer
    std::array<u32, 3> compute_num_thread{64u, 1u, 1u};
    bool has_compute_num_thread = false;
    bool has_cs_meta = false;
    bool has_vs_meta = false;
    bool has_ps_meta = false;
    CsShaderMeta cs_meta{};
    VsShaderMeta vs_meta{};
    PsShaderMeta ps_meta{};
};

/// The PS4 stage of an OrbShdr type (the mapping the caches' HwStage/SwStage agree with):
/// "ps", "vs", "es", "ls", "cs", "gs", "hs", "ds"; "unknown" for the others.
[[nodiscard]] const char* StageName(u32 type);

/// Parses the block at `at`; nullopt when it is not one, or no code start precedes it.
[[nodiscard]] std::optional<Program> ParseProgram(std::span<const u8> data, size_t at);

/// Every program in `data`, in the order of their blocks.
void ScanBuffer(std::span<const u8> data, std::vector<Program>& out);

/// DCX (zlib): the game's compressed files, shader bundles among them (Bloodborne). False when
/// the file is not a DCX or its stream does not inflate; `out` is then empty. `max_size` stops a
/// damaged header from allocating an arbitrary buffer (0: no limit).
[[nodiscard]] bool InflateDcx(std::span<const u8> dcx, std::vector<u8>& out,
                              size_t max_size = 512u << 20);

/// Called once for every unique program (one per hash) with its code, from several scanner
/// worker threads: a visitor with shared state has to serialize itself. The span is only valid
/// during the call.
using ProgramVisitor = void (*)(void* context, const Program& program, std::span<const u8> code);

/// The game's files: `out_csv` may be null. Returns 0 when the scan ran. `visitor` (optional)
/// receives each unique program's code, for --decode-check.
int ScanGame(const char* game_dir, const char* out_csv, ProgramVisitor visitor = nullptr,
             void* context = nullptr);


} // namespace BbShaderScan
