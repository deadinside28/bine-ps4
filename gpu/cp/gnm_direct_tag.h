// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Tagging & subkind constants for direct HLE state/shader/init updates from `libSceGnmDriver`
// (`gpu/platform/gnm/gnm_commands.cpp`) into `GameVkDirect` over the frozen C99
// `BineGameVkDirectOps` vtable (`sizeof == 472`).
#pragma once

#include "common/types.h"

namespace BbCp::GnmDirect {

/// Canonical x86-64 user-space virtual addresses (40-bit Orbis, 48-bit host) always keep bit 63
/// clear, so setting bit 63 on a `uint64_t` handle unambiguously distinguishes a raw `u32* cmdbuf`
/// write cursor (`libSceGnmDriver`) from a `Gnm::DrawCommandBuffer*` object pointer (`libSceGnm`).
inline constexpr u64 kRawCmdbufTag = 1ull << 63;

[[nodiscard]] inline u64 PackRawCmdbuf(const u32* cmdbuf) noexcept {
    return cmdbuf != nullptr ? (kRawCmdbufTag | reinterpret_cast<u64>(cmdbuf)) : 0ull;
}

[[nodiscard]] constexpr bool IsRawCmdbuf(u64 handle) noexcept {
    return (handle & kRawCmdbufTag) != 0ull;
}

[[nodiscard]] constexpr u64 UnpackRawCmdbuf(u64 handle) noexcept {
    return handle & ~kRawCmdbufTag;
}

/// `is_update` values for `observe_hook_set_vs_shader` / `observe_hook_set_ps_shader`.
namespace ShaderMode {
inline constexpr s32 kSet = 0;
inline constexpr s32 kUpdate = 1;
inline constexpr s32 kEmbedded = 2; ///< Host `.rodata` shader (48-bit VA, `pgm_hi` in `0x00..0xFF`)
} // namespace ShaderMode

/// 4th parameter (`subkind`) of `observe_hook_set_es_shader` (`0` = ES shader in `bbport_gnm_dcb`).
enum class EsHookSubkind : s32 {
    EsShader = 0,
    SetGsShader = 1,
    UpdateGsShader = 2,
};

/// `hook_id` tags passed to `observe_hook_set_reg` / `observe_hook_advance_raw` from `gnm_commands`.
enum class RawHookId : u32 {
    Marker = 0x7F000001u,
    CsShader = 0x7F000002u,
    VgtControl = 0x7F000003u,
    InitHwBase = 0x7F000010u,
    InitHw175 = 0x7F000011u,
    InitHw200 = 0x7F000012u,
    InitHw350 = 0x7F000013u,
    InitCtx = 0x7F000014u,
    InitCtx400 = 0x7F000015u,
};

/// Default hardware/context initialization variants matching `BbGnm::InitState`.
enum class InitStateKind : u8 {
    HwBase = 0,
    Hw175 = 1,
    Hw200 = 2,
    Hw350 = 3,
    Context = 4,
    Context400 = 5,
};

[[nodiscard]] constexpr bool DecodeRawInitStateKind(u32 hook_id, InitStateKind& out) noexcept {
    switch (RawHookId(hook_id)) {
    case RawHookId::InitHwBase:
        out = InitStateKind::HwBase;
        return true;
    case RawHookId::InitHw175:
        out = InitStateKind::Hw175;
        return true;
    case RawHookId::InitHw200:
        out = InitStateKind::Hw200;
        return true;
    case RawHookId::InitHw350:
        out = InitStateKind::Hw350;
        return true;
    case RawHookId::InitCtx:
        out = InitStateKind::Context;
        return true;
    case RawHookId::InitCtx400:
        out = InitStateKind::Context400;
        return true;
    default:
        return false;
    }
}

} // namespace BbCp::GnmDirect
