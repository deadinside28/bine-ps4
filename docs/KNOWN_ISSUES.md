# Known issues

This page lists problems that are confirmed in the repository's documentation or code, not guesses.
Each entry has the same shape: **symptom → cause → workaround**, followed by the source files.
If a workaround does not help, collect logs with [tools/collect-logs.sh](../tools/collect-logs.sh)
and open an issue as described in [SUPPORT.md](../SUPPORT.md).

The current release is 0.7 ([VERSION](../VERSION)). Some entries are limits of a particular GPU or
driver rather than bugs; they are marked as such.

## Bloodborne 1.00 crashes at start

**Symptom:** the base game (no update) stops at start with a guest fault near `0x20348b8`, before
the first playable frame.

**Cause:** the port supports the 1.09 executable. The launch check rejects a 1.00 `eboot.bin`.

**Workaround:** install the 1.09 update over the base dump (the update is a separate folder; copy
it over the base game, replacing files). Do not use `BB_SKIP_GAME_CHECK=1` to bypass the check;
the game still crashes. See [bloodborne/README.md:176](bloodborne/README.md#L176).

## A baked-in 60 fps patch crashes the gestures menu

**Symptom:** the game crashes when the gestures menu opens.

**Cause:** the dump's `eboot.bin` already contains Lance McDonald's 60 fps patch. The port has its
own frame-rate handling and asks for a clean executable.

**Workaround:** use a clean 1.09 `eboot.bin`; remove the pre-patched executable. See
[bloodborne/README.md:180](bloodborne/README.md#L180).

## NVIDIA on Linux: no NVIDIA device or a crash before the first frame

**Symptom:** on some NVIDIA hosts (X11, Wayland or XWayland), `--vulkan-info` shows the NVIDIA ICD
but `vkCreateInstance` does not reach it, so the port picks another GPU or stops before presenting
a frame. This has been reported with the AppImage; on NixOS the bundled `/nix/store` can hide the
host's NVIDIA userspace libraries.

**Cause:** the bundled loader/EGL vendor setup does not expose the host NVIDIA EGL/vendor files
on every host. The investigation in
[NVIDIA_startup_2026-10-17.ru.md](NVIDIA_startup_2026-10-17.ru.md) traced a zero call into
`libnvidia-eglcore`, but the root cause was not confirmed; this is a packaging/loader problem, not
a game bug.

**Workaround:** the launcher passes the host's EGL vendor files and exposes the host NVIDIA ICD
([bloodborne/README.md:367](bloodborne/README.md#L367)); `BB_NVIDIA_EGL=0` disables passing those
EGL vendor files (the host ICD/library setup is still used). If the AppImage cannot see the host
libraries, point it at them with
`BB_NVIDIA_LIB_DIR=/path/to/libraries` (the NVIDIA manifest must be readable too). Diagnose with
`./Bloodborne-bbport-x86_64.AppImage --vulkan-info 2>&1 | tee bbport-vulkan.log`. A source build
avoids the bundle. This is a documented mitigation, not a confirmed fix for every host; attach
`bbport-vulkan.log` and the collector archive if it still fails.

## GTX 10xx: resolution and preset changes apply at the next start

**Symptom:** on Pascal cards (for example GTX 1060/1050), changing the output resolution, preset
or aspect ratio while playing does not take effect immediately.

**Cause:** these GPUs do not provide the game's depth proxy (no D32S8 blits and no shader stencil
export), so live resolution changes cannot rebuild the targets in place.

**Workaround:** set the resolution/preset and restart the game; the new size applies at start.
The 0.7 release fixed the related FPS drop when changing resolution live, but the next-start rule
remains for these GPUs. See [bloodborne/README.md:212](bloodborne/README.md#L212) and
[CHANGES_0.7.md:125](CHANGES_0.7.md#L125).

## FSR 4 on a GTX 1060 (one report): black window

**Symptom:** a GTX 1060 starts with FSR 3, but selecting FSR 4 shows a black window.

**Cause:** FSR 4/4.1.1 require shader Float16, Int8/Int16, integer dot products, linear compute
derivatives and extended storage image formats; FSR 4.1.1 additionally needs
`VK_VALVE_shader_mixed_float_dot_product`. The GTX 1060 report is consistent with a missing
feature, but the report does not say which requirement failed.

**Workaround:** use FSR 3.1 (or TAA) on this GPU. Unsupported upscaler choices normally fall back
to FSR 3.1 before the first frame and are disabled in the in-game menu, but an explicitly selected
unsupported path can still fail. See [bloodborne/README.md:168](bloodborne/README.md#L168) and
[bloodborne/README.md:382](bloodborne/README.md#L382).

## Polaris/Vega under RADV: black halos or missing geometry

**Symptom:** on GCN 3–5 AMD GPUs (Polaris RX 400/500, Vega and their APUs) under RADV, depth
compression can show black halos and disappearing geometry.

**Cause:** a RADV HiZ/depth-compression interaction (issues #54, #99). The port works around it by
setting `RADV_DEBUG=nohiz` automatically when the Vulkan device name contains RADV and a GCN 3–5
chip name.

**Workaround:** let `run.sh` set `RADV_DEBUG=nohiz`; do not override `RADV_DEBUG` yourself unless
you need another RADV option. `BB_AUTO_NOHIZ=0` disables the automatic setting. Polaris support is
still marked **unverified** in 0.7: report the exact card, driver and log. See
[run.sh:199](../run.sh#L199), [CHANGES_0.5.md:65](CHANGES_0.5.md#L65) and
[CHANGES_0.7.md:153](CHANGES_0.7.md#L153).

## 4 GB VRAM: tight memory, allocation failures and crashes

**Symptom:** on a 4 GB card, stutter or a crash after changing areas or playing for a long time.
Older builds stopped with `Failed to allocate 64 MiB for guest memory copies:
ErrorOutOfDeviceMemory`. A reported crash at 2.2/4 GB VRAM had code 23; the repository's
issue-review note says it was not only an out-of-memory condition.

**Cause:** the scene, VRAM mirrors and texture cache compete for a small budget. The current
memory model frees unused copies and, on cards up to 4 GiB, promotes at most 32 MiB per frame by
default (`BB_PROMOTE_MB_PER_FRAME`). This addresses the reported allocation failure and the
old-model accumulation, but 4 GB remains tight. The old model could accumulate copies until VRAM
was full after an hour or two; it is removed in 0.7 ([CHANGES_0.7.md:146](CHANGES_0.7.md#L146)).

**Workaround:** lower the output/render resolution and texture quality; close other GPU-heavy
applications. Turn on `BB_FRAME_STATS=1` and read the `Memory:` line (VRAM, GTT, RSS, images and
guest blocks) to see whether VRAM is actually exhausted. `BB_VRAM_LIMIT_MB=N` caps the budget the
port uses (a diagnostic for small-VRAM behaviour), and `BB_GC_BUDGET_MB=N` caps the texture cache.
If allocation still fails, attach the log: do not assume every code-23 crash is an OOM. See
[CHANGES_0.51.md:34](CHANGES_0.51.md#L34), [CHANGES_0.6.md:129](CHANGES_0.6.md#L129),
[CHANGES_after_0.5.md:42](CHANGES_after_0.5.md#L42),
[GitHub_review_2026-10-18.ru.md:52](GitHub_review_2026-10-18.ru.md#L52) and
[ENVIRONMENT.md:327](ENVIRONMENT.md#L327).

## Texture packs and large mods: crash or flicker at load

**Symptom:** with upscaled map textures (a texture pack, or a mod that replaces map textures),
textures flicker and the game can crash at load, for example at Iosefka's Clinic (issue #240).

**Cause:** the retail game's graphics heaps are sized for the original textures; a larger pack
needs larger heaps and more direct memory.

**Workaround:** the launcher/`run.sh` detects a map texture larger than the retail game's and
enables larger heaps and `BB_DMEM_MB=9152` automatically. Force it with `BB_LARGE_HEAPS=1`; use
`BB_LARGE_HEAPS=0` to compare with the game's own sizes. Disable mods with `BB_MODS_ENABLED=0` to
confirm the pack is the trigger. See [run.sh:174](../run.sh#L174) and
[bloodborne/README.md:227](bloodborne/README.md#L227).

## NVIDIA on Windows: low FPS in heavy scenes on some RTX cards

**Symptom:** on Windows with NVIDIA, some heavy views run at roughly half the expected frame rate
(players reported RTX 3080/5060 systems). This is a known limit, improved in 0.7 but still open
for more reports.

**Cause:** the Windows NVIDIA path and heavy scenes still expose driver/presentation limits; the
root cause is not stated in the release notes.

**Workaround:** lower the preset/resolution, keep the driver current, and report the scene with
the collector archive. The port already sets a *prefer maximum performance* profile for
`bb-probe.exe` unless you chose a mode in NVIDIA's Control Panel (`BB_NV_POWER=0` leaves it
alone). See [CHANGES_0.7.md:153](CHANGES_0.7.md#L153) and
[bloodborne/README.md:462](bloodborne/README.md#L462).

## Rare guest fault at `0x263b8e7` (bug #32)

**Symptom:** a rare guest fault at offset `0x263b8e7`, with no stable reproduction.

**Cause:** unknown; the issue is still open in 0.7.

**Workaround:** none. Keep the log and the save/route that led to it; a reproducible scene is the
only way to move this forward. See [CHANGES_0.7.md:155](CHANGES_0.7.md#L155).

## Windows package in `Program Files`: settings, logs or saves are not written

**Symptom:** the package starts but cannot write `bbport.ini`, `out\`, `user\` or `logs\`.

**Cause:** the package is portable and writes next to `Bloodborne.exe`; `Program Files` is not
writable for a normal user.

**Workaround:** unpack the package into a writable folder (for example `Documents\bine` or a
games folder) and run it from there. See [bloodborne/README.md:443](bloodborne/README.md#L443).

## Not a bug: first visits stutter while shaders compile

**Symptom:** the first minutes in a new area, or the first launch after a shader-cache change,
stutter while pipelines are compiled.

**Cause:** the game's shaders are translated to SPIR-V and pipelines are created on first use.
The port compiles them in the background and caches the result, so a repeat visit is normally
smooth.

**Workaround:** let the shader cache build (do not delete `user/` between sessions); avoid
`BB_ASYNC_PIPELINES=0`, which makes new pipelines compile synchronously and the game wait. Report
it only if the stutter persists in the same area after a warm cache. See
[bloodborne/README.md:117](bloodborne/README.md#L117) and
[ENVIRONMENT.md:17](ENVIRONMENT.md#L17).
