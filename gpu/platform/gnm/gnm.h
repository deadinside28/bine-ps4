// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: libSceGnmDriver, the PS4's graphics driver library as games call it. It writes PM4
// packets into the game's command buffers (draws, dispatches, shader state, markers: the console
// driver's exact layouts, which the game's own code sizes buffers for) and takes the finished
// buffers to the command processor (submissions, compute queues, flips, end-of-frame pacing).
#pragma once

#include "platform/ps4_core_api.h"

namespace Core::Loader {
class SymbolsResolver;
}

namespace BbGnm {

/// Creates the command processor and presenter and registers the library's functions.
void RegisterLib(Core::Loader::SymbolsResolver* bine_sym);
/// Initialize a small FX target without changing a guest graphics context's cursor or state.
bool SubmitFxInitZero(u64 bine_address, u32 bine_bytes);

/// The submission lock is released when the command processor has decoded a frame (instead of
/// when the GPU went idle): only with honest labels.
bool SubmitLockOnDecode();
void ReleaseSubmissionLock();
/// Frames (sceGnmSubmitDone calls) the GPU has finished.
void NoteFramesRetired(u64 bine_frames);

/// The GPU's core clock (what sceGnmGetGpuCoreClockFrequency reports).
inline constexpr u64 GpuCoreClock = 800'000'000;

// ---- Command writers (gnm_commands.cpp) ------------------------------------------------------
// Each returns 0 (or the dwords written) and fills exactly `size` dwords; the checks on sizes and
// arguments are the console driver's.

s32 PS4_SYSV_ABI sceGnmComputeWaitOnAddress(u32* bine_cmdbuf, u32 bine_size, uintptr_t bine_addr, u32 bine_mask,
                                            u32 bine_cmpFunc, u32 bine_ref);
s32 PS4_SYSV_ABI sceGnmDispatchDirect(u32* bine_cmdbuf, u32 bine_size, u32 bine_threadsX, u32 bine_threadsY,
                                      u32 bine_threadsZ, u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDispatchIndirect(u32* bine_cmdbuf, u32 bine_size, u32 bine_dataOffset, u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDispatchIndirectOnMec(u32* bine_cmdbuf, u32 bine_size, u64 bine_args, u32 bine_modifier);
u32 PS4_SYSV_ABI sceGnmDispatchInitDefaultHardwareState(u32* bine_cmdbuf, u32 bine_size);
s32 PS4_SYSV_ABI sceGnmDrawIndex(u32* bine_cmdbuf, u32 bine_size, u32 bine_indexCount, uintptr_t bine_indexAddr,
                                 u32 bine_flags, u32 bine_type);
s32 PS4_SYSV_ABI sceGnmDrawIndexAuto(u32* bine_cmdbuf, u32 bine_size, u32 bine_indexCount, u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDrawIndexIndirect(u32* bine_cmdbuf, u32 bine_size, u32 bine_dataOffset, u32 bine_shaderStage,
                                         u32 bine_vertexSgprOffset, u32 bine_instanceSgprOffset,
                                         u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDrawIndexIndirectCountMulti(u32* bine_cmdbuf, u32 bine_size, u32 bine_dataOffset,
                                                   u32 bine_maxCount, u64 bine_countAddr, u32 bine_shaderStage,
                                                   u32 bine_vertexSgprOffset, u32 bine_instanceSgprOffset,
                                                   u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDrawIndexIndirectMulti(u32* bine_cmdbuf, u32 bine_size, u32 bine_dataOffset, u32 bine_maxCount,
                                              u32 bine_shaderStage, u32 bine_vertexSgprOffset,
                                              u32 bine_instanceSgprOffset, u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDrawIndexOffset(u32* bine_cmdbuf, u32 bine_size, u32 bine_indexOffset, u32 bine_indexCount,
                                       u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDrawIndirect(u32* bine_cmdbuf, u32 bine_size, u32 bine_dataOffset, u32 bine_shaderStage,
                                    u32 bine_vertexSgprOffset, u32 bine_instanceSgprOffset, u32 bine_flags);
s32 PS4_SYSV_ABI sceGnmDrawIndirectMulti(u32* bine_cmdbuf, u32 bine_size, u32 bine_dataOffset, u32 bine_maxCount,
                                         u32 bine_shaderStage, u32 bine_vertexSgprOffset,
                                         u32 bine_instanceSgprOffset, u32 bine_flags);
u32 PS4_SYSV_ABI sceGnmDrawInitDefaultHardwareState(u32* bine_cmdbuf, u32 bine_size);
u32 PS4_SYSV_ABI sceGnmDrawInitDefaultHardwareState175(u32* bine_cmdbuf, u32 bine_size);
u32 PS4_SYSV_ABI sceGnmDrawInitDefaultHardwareState200(u32* bine_cmdbuf, u32 bine_size);
u32 PS4_SYSV_ABI sceGnmDrawInitDefaultHardwareState350(u32* bine_cmdbuf, u32 bine_size);
u32 PS4_SYSV_ABI sceGnmDrawInitToDefaultContextState(u32* bine_cmdbuf, u32 bine_size);
u32 PS4_SYSV_ABI sceGnmDrawInitToDefaultContextState400(u32* bine_cmdbuf, u32 bine_size);
s32 PS4_SYSV_ABI sceGnmInsertDingDongMarker(u32* bine_cmdbuf, u32 bine_size);
s32 PS4_SYSV_ABI sceGnmInsertPopMarker(u32* bine_cmdbuf, u32 bine_size);
s32 PS4_SYSV_ABI sceGnmInsertPushColorMarker(u32* bine_cmdbuf, u32 bine_size, const char* bine_marker, u32 bine_color);
s32 PS4_SYSV_ABI sceGnmInsertPushMarker(u32* bine_cmdbuf, u32 bine_size, const char* bine_marker);
s32 PS4_SYSV_ABI sceGnmInsertSetMarker(u32* bine_cmdbuf, u32 bine_size, const char* bine_marker);
s32 PS4_SYSV_ABI sceGnmInsertWaitFlipDone(u32* bine_cmdbuf, u32 bine_size, s32 bine_voHandle, u32 bine_bufIdx);
s32 PS4_SYSV_ABI sceGnmResetVgtControl(u32* bine_cmdbuf, u32 bine_size);
s32 PS4_SYSV_ABI sceGnmSetCsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_csRegs);
s32 PS4_SYSV_ABI sceGnmSetCsShaderWithModifier(u32* bine_cmdbuf, u32 bine_size, const u32* bine_csRegs,
                                               u32 bine_modifier);
s32 PS4_SYSV_ABI sceGnmSetEmbeddedPsShader(u32* bine_cmdbuf, u32 bine_size, u32 bine_shaderId, u32 bine_modifier);
s32 PS4_SYSV_ABI sceGnmSetEmbeddedVsShader(u32* bine_cmdbuf, u32 bine_size, u32 bine_shaderId, u32 bine_modifier);
s32 PS4_SYSV_ABI sceGnmSetEsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_esRegs, u32 bine_modifier);
s32 PS4_SYSV_ABI sceGnmSetGsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_gsRegs);
s32 PS4_SYSV_ABI sceGnmSetHsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_hsRegs, u32 bine_lsHsConfig);
s32 PS4_SYSV_ABI sceGnmSetLsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_lsRegs, u32 bine_modifier);
s32 PS4_SYSV_ABI sceGnmSetPsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_psRegs);
s32 PS4_SYSV_ABI sceGnmSetPsShader350(u32* bine_cmdbuf, u32 bine_size, const u32* bine_psRegs);
s32 PS4_SYSV_ABI sceGnmSetVgtControl(u32* bine_cmdbuf, u32 bine_size, u32 bine_primGroupSzMinusOne,
                                     u32 bine_partialVsWaveMode, u32 bine_wdSwitchOnlyOnEopMode);
s32 PS4_SYSV_ABI sceGnmSetVsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_vsRegs, u32 bine_modifier);
s32 PS4_SYSV_ABI sceGnmUpdateGsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_gsRegs);
s32 PS4_SYSV_ABI sceGnmUpdateHsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_hsRegs, u32 bine_lsHsConfig);
s32 PS4_SYSV_ABI sceGnmUpdatePsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_psRegs);
s32 PS4_SYSV_ABI sceGnmUpdatePsShader350(u32* bine_cmdbuf, u32 bine_size, const u32* bine_psRegs);
s32 PS4_SYSV_ABI sceGnmUpdateVsShader(u32* bine_cmdbuf, u32 bine_size, const u32* bine_vsRegs, u32 bine_modifier);
/// The context reset of the game's SDK generation, and its size.
s32 PS4_SYSV_ABI sceGnmDrawInitToDefaultContextStateInternalCommand(u32* bine_cmdbuf, u32 bine_size);
s32 PS4_SYSV_ABI sceGnmDrawInitToDefaultContextStateInternalSize();

/// The game's compiled SDK version (sceKernelGetCompiledSdkVersion), read at registration.
u32 SdkVersion();

} // namespace BbGnm
