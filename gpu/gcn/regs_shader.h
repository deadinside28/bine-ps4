// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport gcn: the shader stages' registers (SPI_SHADER_*, COMPUTE_*, the pixel shader's inputs
// and exports) and the header the PS4 shader compiler appends to each program.
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <span>

#include "common/assert.h"
#include "common/types.h"
#include "gcn/regs_gfx7.inc"
#include "gcn/xmacro.h"
#include "shader/params.h"

namespace Gcn {

inline constexpr u32 NUM_USER_DATA = 16;

/// The "OrbShdr" block after a program's code: its length and hash.
struct BinaryInfo {
    static constexpr std::array<u8, 7> signature_ref{{'O', 'r', 'b', 'S', 'h', 'd', 'r'}};

    std::array<u8, sizeof(signature_ref)> signature;
    BB_X_PLAIN(u8, version)
    BB_X_FIELD(u32, pssl_or_cg, 1)
    BB_X_FIELD(u32, cached, 1)
    BB_X_FIELD(u32, type, 4)
    BB_X_FIELD(u32, source_type, 2)
    BB_X_FIELD(u32, length, 24) ///< bytes of code
    BB_X_PLAIN(u8, chunk_usage_base_offset_in_dw)
    BB_X_PLAIN(u8, num_input_usage_slots)
    BB_X_FIELD(u8, is_srt, 1)
    BB_X_FIELD(u8, is_srt_used_info_valid, 1)
    BB_X_FIELD(u8, is_extended_usage_info, 1)
    u8 : 5;
    BB_X_PLAIN(u8, reserved3)
    BB_X_PLAIN(u64, shader_hash)
    BB_X_PLAIN(u32, crc32)

    bool Valid() const {
        for (size_t i = 0; i < signature.size(); ++i) {
            if (signature[i] != signature_ref[i]) {
                return false;
            }
        }
        return true;
    }
};

#define BB_SPI_FP_ROUNDS(X) X(NearestEven, 0) X(PlusInf, 1) X(MinInf, 2) X(ToZero, 3)
#define BB_SPI_FP_DENORMS(X)                                                                      \
    X(InOutFlush, 0) X(InAllowOutFlush, 1) X(InFlushOutAllow, 2) X(InOutAllow, 3)
enum class FpRoundMode : u32 {
    BB_SPI_FP_ROUNDS(BB_X_VALUE)
};
enum class FpDenormMode : u32 {
    BB_SPI_FP_DENORMS(BB_X_VALUE)
};
#undef BB_SPI_FP_ROUNDS
#undef BB_SPI_FP_DENORMS

/// The per-stage user data registers (SPI_*_USER_DATA).
using UserData = std::array<u32, NUM_USER_DATA>;

/// SPI_SHADER_PGM_LO_xS..USER_DATA_xS_15 of one graphics stage.
struct ShaderProgram {
    BB_X_FIELD(u64, address, 40) ///< 256-byte units
    struct {
        GCN_FIELDS_ShaderProgram_settings
    } settings;
    UserData user_data;

    template <typename T = u8*>
    T Address() const {
        const u64 byte_address = static_cast<u64>(address) << 8;
        return std::bit_cast<T>(byte_address);
    }
    /// VGPRs come in blocks of four.
    [[nodiscard]] u32 NumVgprs() const {
        return (settings.num_vgprs + 1u) * 4u;
    }
};

/// SPI_VS_OUT_CONFIG.
struct VsOutputConfig {
    GCN_FIELDS_VsOutputConfig

    u32 NumExports() const {
        return export_count_min_one + 1u;
    }
};

/// SPI_PS_INPUT_CNTL_n.
struct PsInputControl {
    GCN_FIELDS_PsInputControl
};

/// SPI_PS_INPUT_ENA / SPI_PS_INPUT_ADDR.
struct PsInput {
    GCN_FIELDS_PsInput

    bool operator==(const PsInput&) const = default;
};

/// SPI_BARYC_CNTL.
struct BarycentricControl {
    GCN_FIELDS_BarycentricControl
};
static_assert(sizeof(BarycentricControl) == sizeof(u32));

#define BB_SPI_EXPORT_COMPS(X)                                                                    \
    X(None, 0) X(OneComp, 1) X(TwoComp, 2) X(FourCompCompressed, 3) X(FourComp, 4)
enum class ShaderExportComp : u32 {
    BB_SPI_EXPORT_COMPS(BB_X_VALUE)
};
#undef BB_SPI_EXPORT_COMPS

/// SPI_SHADER_POS_FORMAT.
struct ShaderPosFormat {
    GCN_FIELDS_ShaderPosFormat
};

#define BB_SPI_EXPORT_FORMATS(X)                                                                  \
    X(Zero, 0)                                                                                    \
    X(R_32, 1)                                                                                    \
    X(GR_32, 2)                                                                                   \
    X(AR_32, 3)                                                                                   \
    X(ABGR_FP16, 4)                                                                               \
    X(ABGR_UNORM16, 5)                                                                            \
    X(ABGR_SNORM16, 6)                                                                            \
    X(ABGR_UINT16, 7)                                                                             \
    X(ABGR_SINT16, 8)                                                                             \
    X(ABGR_32, 9)
enum class ShaderExportFormat : u32 {
    BB_SPI_EXPORT_FORMATS(BB_X_VALUE)
};
#undef BB_SPI_EXPORT_FORMATS

/// SPI_SHADER_COL_FORMAT: four bits per color target.
struct ColorExportFormat {
    BB_X_PLAIN(u32, raw)

    [[nodiscard]] ShaderExportFormat GetFormat(u32 buf_idx) const {
        const u32 shift = buf_idx * 4;
        const u32 field = (raw >> shift) & 0xfu;
        return static_cast<ShaderExportFormat>(field);
    }
};

/// COMPUTE_DISPATCH_INITIATOR..COMPUTE_USER_DATA_15.
struct ComputeProgram {
    BB_X_PLAIN(u32, dispatch_initiator)
    BB_X_PLAIN(u32, dim_x)
    BB_X_PLAIN(u32, dim_y)
    BB_X_PLAIN(u32, dim_z)
    BB_X_PLAIN(u32, start_x)
    BB_X_PLAIN(u32, start_y)
    BB_X_PLAIN(u32, start_z)
    struct {
        BB_X_PLAIN(u16, full)
        BB_X_PLAIN(u16, partial)
    } num_thread_x, num_thread_y, num_thread_z;
    BB_X_PLAIN(u32, pad0)
    BB_X_FIELD(u32, max_wave_id, 12)
    BB_X_FIELD(u64, address, 40) ///< 256-byte units
    std::array<u32, 4> pad1;
    struct {
        GCN_FIELDS_ComputeProgram_settings
    } settings;
    BB_X_PLAIN(u32, pad2)
    BB_X_PLAIN(u32, resource_limits)
    std::array<u32, 42> pad3;
    UserData user_data;

    template <typename T = u8*>
    T Address() const {
        return std::bit_cast<T>(static_cast<u64>(address) << 8);
    }
    /// Bytes.
    u32 SharedMemSize() const noexcept {
        return settings.lds_dwords * 128u * 4u;
    }
    u32 NumWorkgroups() const noexcept {
        return (dim_x * dim_y) * dim_z;
    }
    bool IsTgidEnabled(u32 i) const noexcept {
        return ((settings.tgid_enable >> i) & 1u) != 0;
    }
};

/// The header of the program at `code`: after a leading "s_mov_b32 vcc_hi, length" where it
/// says, else searched for in the next 64 KiB; null when there is none (not a program yet).
inline const BinaryInfo* FindBinaryInfo(const u32* code) {
    constexpr u32 kMovVccHi{0xBEEB03FF};
    if (code[0] == kMovVccHi) {
        const u32 at_dword = (code[1] + 1) * 2;
        const auto* info = reinterpret_cast<const BinaryInfo*>(code + at_dword);
        if (info->Valid()) {
            return info;
        }
    }
    constexpr u32 kScanDwords{0x4000};
    for (u32 i = 0; i < kScanDwords; ++i) {
        const auto* candidate = reinterpret_cast<const BinaryInfo*>(code + i);
        if (candidate->Valid()) {
            return candidate;
        }
    }
    return nullptr;
}

/// The header exactly where the leading "s_mov_b32 vcc_hi, length" puts it (null otherwise).
inline const BinaryInfo* DirectBinaryInfo(const u32* code) {
    constexpr u32 kMovVccHi{0xBEEB03FF};
    if (code[0] != kMovVccHi) {
        return nullptr;
    }
    const u32 at_dword = (code[1] + 1) * 2;
    const auto* info = reinterpret_cast<const BinaryInfo*>(code + at_dword);
    return info->Valid() ? info : nullptr;
}

inline const BinaryInfo& SearchBinaryInfo(const u32* code) {
    const BinaryInfo* info = FindBinaryInfo(code);
    if (info != nullptr) {
        return *info;
    }
    UNREACHABLE_MSG("no shader binary header after {}", fmt::ptr(code));
}

/// A stage's program for the recompiler: its user data, code and hash.
inline Shader::ShaderParams GetParams(const auto& program) {
    const auto* words = program.template Address<u32*>();
    const BinaryInfo& header = SearchBinaryInfo(words);
    return Shader::ShaderParams{
        .user_data = program.user_data,
        .code = std::span{words, header.length / sizeof(u32)},
        .hash = header.shader_hash,
    };
}

} // namespace Gcn
