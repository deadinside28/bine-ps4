// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: log classes (the part of the GPU library a message comes from).
#pragma once

namespace Common {
namespace Log {
namespace Class {

#define BINE_LOG_CLASS(name, text) constexpr auto name = text

BINE_LOG_CLASS(Common, "Common");
BINE_LOG_CLASS(Common_Filesystem, "Common.Filesystem");
BINE_LOG_CLASS(Common_Memory, "Common.Memory");
BINE_LOG_CLASS(Config, "Config");
BINE_LOG_CLASS(Core, "Core");
BINE_LOG_CLASS(Debug, "Debug");
BINE_LOG_CLASS(Frontend, "Frontend");
BINE_LOG_CLASS(ImGui, "ImGui");
BINE_LOG_CLASS(Input, "Input");
BINE_LOG_CLASS(Kernel, "Kernel");
BINE_LOG_CLASS(Kernel_Event, "Kernel.Event");
BINE_LOG_CLASS(KeyManager, "KeyManager");
BINE_LOG_CLASS(Lib, "Lib");
BINE_LOG_CLASS(Lib_AvPlayer, "Lib.AvPlayer");
BINE_LOG_CLASS(Lib_GnmDriver, "Lib.GnmDriver");
BINE_LOG_CLASS(Lib_Kernel, "Lib.Kernel");
BINE_LOG_CLASS(Lib_VideoOut, "Lib.VideoOut");
BINE_LOG_CLASS(Lib_Videodec, "Lib.Videodec");
BINE_LOG_CLASS(Loader, "Loader");
BINE_LOG_CLASS(Log, "Log");
BINE_LOG_CLASS(Render, "Render");
BINE_LOG_CLASS(Render_Recompiler, "Render.Recompiler");
BINE_LOG_CLASS(Render_Vulkan, "Render.Vulkan");
BINE_LOG_CLASS(Tty, "Tty");

// The online module (gpu/bbnet).
BINE_LOG_CLASS(Lib_Http, "Lib.Http");
BINE_LOG_CLASS(Lib_Http2, "Lib.Http2");
BINE_LOG_CLASS(Lib_Net, "Lib.Net");
BINE_LOG_CLASS(Lib_NetCtl, "Lib.NetCtl");
BINE_LOG_CLASS(Lib_NpAuth, "Lib.NpAuth");
BINE_LOG_CLASS(Lib_NpCommerce, "Lib.NpCommerce");
BINE_LOG_CLASS(Lib_NpCommon, "Lib.NpCommon");
BINE_LOG_CLASS(Lib_NpManager, "Lib.NpManager");
BINE_LOG_CLASS(Lib_NpMatching, "Lib.NpMatching");
BINE_LOG_CLASS(Lib_NpMatching2, "Lib.NpMatching2");
BINE_LOG_CLASS(Lib_NpPartner, "Lib.NpPartner");
BINE_LOG_CLASS(Lib_NpParty, "Lib.NpParty");
BINE_LOG_CLASS(Lib_NpProfileDialog, "Lib.NpProfileDialog");
BINE_LOG_CLASS(Lib_NpScore, "Lib.NpScore");
BINE_LOG_CLASS(Lib_NpSignaling, "Lib.NpSignaling");
BINE_LOG_CLASS(Lib_NpSnsFacebookDialog, "Lib.NpSnsFacebookDialog");
BINE_LOG_CLASS(Lib_NpTrophy, "Lib.NpTrophy");
BINE_LOG_CLASS(Lib_NpTus, "Lib.NpTus");
BINE_LOG_CLASS(Lib_NpWebApi, "Lib.NpWebApi");
BINE_LOG_CLASS(Lib_NpWebApi2, "Lib.NpWebApi2");
BINE_LOG_CLASS(Lib_Ssl, "Lib.Ssl");
BINE_LOG_CLASS(Lib_Ssl2, "Lib.Ssl2");
BINE_LOG_CLASS(NpHandler, "NpHandler");
BINE_LOG_CLASS(ShadNet, "ShadNet");

// More of shadPS4 0.20's classes.
BINE_LOG_CLASS(Core_Devices, "Core.Devices");
BINE_LOG_CLASS(Core_Linker, "Core.Linker");
BINE_LOG_CLASS(IPC, "IPC");
BINE_LOG_CLASS(Kernel_Fs, "Kernel.Fs");
BINE_LOG_CLASS(Kernel_Pthread, "Kernel.Pthread");
BINE_LOG_CLASS(Kernel_Sce, "Kernel.Sce");
BINE_LOG_CLASS(Kernel_Vmm, "Kernel.Vmm");
BINE_LOG_CLASS(Lib_Ajm, "Lib.Ajm");
BINE_LOG_CLASS(Lib_AppContent, "Lib.AppContent");
BINE_LOG_CLASS(Lib_Audio3d, "Lib.Audio3d");
BINE_LOG_CLASS(Lib_AudioIn, "Lib.AudioIn");
BINE_LOG_CLASS(Lib_AudioOut, "Lib.AudioOut");
BINE_LOG_CLASS(Lib_Camera, "Lib.Camera");
BINE_LOG_CLASS(Lib_CommonDlg, "Lib.CommonDlg");
BINE_LOG_CLASS(Lib_CompanionHttpd, "Lib.CompanionHttpd");
BINE_LOG_CLASS(Lib_CompanionUtil, "Lib.CompanionUtil");
BINE_LOG_CLASS(Lib_ContentExport, "Lib.ContentExport");
BINE_LOG_CLASS(Lib_DiscMap, "Lib.DiscMap");
BINE_LOG_CLASS(Lib_ErrorDialog, "Lib.ErrorDialog");
BINE_LOG_CLASS(Lib_Fiber, "Lib.Fiber");
BINE_LOG_CLASS(Lib_Font, "Lib.Font");
BINE_LOG_CLASS(Lib_FontFt, "Lib.FontFt");
BINE_LOG_CLASS(Lib_GameLiveStreaming, "Lib.GameLiveStreaming");
BINE_LOG_CLASS(Lib_Hmd, "Lib.Hmd");
BINE_LOG_CLASS(Lib_HmdSetupDialog, "Lib.HmdSetupDialog");
BINE_LOG_CLASS(Lib_Ime, "Lib.Ime");
BINE_LOG_CLASS(Lib_ImeDialog, "Lib.ImeDialog");
constexpr auto Lib_InvitationDialog="Lib.InvitationDialog";
BINE_LOG_CLASS(Lib_Jpeg, "Lib.Jpeg");
BINE_LOG_CLASS(Lib_LibcInternal, "Lib.LibcInternal");
BINE_LOG_CLASS(Lib_Mouse, "Lib.Mouse");
BINE_LOG_CLASS(Lib_Move, "Lib.Move");
BINE_LOG_CLASS(Lib_MsgDlg, "Lib.MsgDlg");
BINE_LOG_CLASS(Lib_Ngs2, "Lib.Ngs2");
BINE_LOG_CLASS(Lib_NpUtility, "Lib.NpUtility");
BINE_LOG_CLASS(Lib_Pad, "Lib.Pad");
BINE_LOG_CLASS(Lib_PlayGo, "Lib.PlayGo");
BINE_LOG_CLASS(Lib_PlayGoDialog, "Lib.PlayGoDialog");
BINE_LOG_CLASS(Lib_Png, "Lib.Png");
BINE_LOG_CLASS(Lib_Random, "Lib.Random");
BINE_LOG_CLASS(Lib_RazorCpu, "Lib.RazorCpu");
BINE_LOG_CLASS(Lib_Remoteplay, "Lib.Remoteplay");
BINE_LOG_CLASS(Lib_Rtc, "Lib.Rtc");
BINE_LOG_CLASS(Lib_Rudp, "Lib.Rudp");
BINE_LOG_CLASS(Lib_SaveData, "Lib.SaveData");
BINE_LOG_CLASS(Lib_SaveDataDialog, "Lib.SaveDataDialog");
BINE_LOG_CLASS(Lib_Screenshot, "Lib.Screenshot");
BINE_LOG_CLASS(Lib_SharePlay, "Lib.SharePlay");
BINE_LOG_CLASS(Lib_SigninDialog, "Lib.SigninDialog");
BINE_LOG_CLASS(Lib_SysModule, "Lib.SysModule");
BINE_LOG_CLASS(Lib_SystemGesture, "Lib.SystemGesture");
BINE_LOG_CLASS(Lib_SystemService, "Lib.SystemService");
BINE_LOG_CLASS(Lib_Usbd, "Lib.Usbd");
BINE_LOG_CLASS(Lib_UserService, "Lib.UserService");
BINE_LOG_CLASS(Lib_Vdec2, "Lib.Vdec2");
BINE_LOG_CLASS(Lib_Vdecsw, "Lib.Vdecsw");
BINE_LOG_CLASS(Lib_VideoRecording, "Lib.VideoRecording");
BINE_LOG_CLASS(Lib_Voice, "Lib.Voice");
BINE_LOG_CLASS(Lib_VrTracker, "Lib.VrTracker");
BINE_LOG_CLASS(Lib_WebBrowserDialog, "Lib.WebBrowserDialog");
BINE_LOG_CLASS(Lib_Zlib, "Lib.Zlib");

#undef BINE_LOG_CLASS

} // namespace Class
} // namespace Log
} // namespace Common
