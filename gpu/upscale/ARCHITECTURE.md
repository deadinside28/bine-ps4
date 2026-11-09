# Upscaling and frame generation — module map

This directory reconstructs a modern presentation chain around the game's own rendering. The
game keeps its guest targets and post/tonemap/UI passes; the port replaces the scene resolution,
reconstructs the scene color temporally and may insert generated frames before the display.

The file headers are the authority when they disagree with this page.

## Orchestration

`TemporalUpscaler` (`vk_temporal_upscaler.*`) is the entry point. It owns the chosen backend,
the scene targets' lifetime and the per-frame inputs (HDR scene color, depth, motion vectors,
jitter). Guest targets stay at the game's size (1920x1080 unless the startup `BB_RENDER_RES`
patch changed it); host scene targets use the output/preset dimensions and are resized at frame
boundaries. At 1080p output the reconstruction precedes the game's post; other outputs
reconstruct tonemapped scene proxies before output-size UI/display composition.

```text
game scene draws -> SceneTargets (proxies)  vk_scene_resolution.*, scene_resolution.h
  -> camera/object motion                   vk_camera_motion.*, vk_object_motion.*, motion_history.h
  -> scene color copy at the upscaler hook  vk_temporal_upscaler.*, upscaler_passes.cpp
  -> backend: FSR 3.1 | FSR 4 | FSR 4.1.1 | DLSS | TAA/FSR1
  -> game post / UI                         ui_composition.h, present path
  -> frame generation (optional)            vk_frame_generation.*
  -> presenter                              gpu/render/presenter.cpp
```

`SceneTargets` (`vk_scene_resolution.*`) keeps reduced raster targets plus native-size images
for unmodified guest compute, integer texture loads, copies and CPU readbacks. Every native
access goes through `Runtime::Transit`. `SceneResolution::Size` is the single source of the
proxy/native dimensions; shaders convert `FragCoord` with `ShaderSceneSize()`.

## Backends

| Backend | Files | Notes |
|---|---|---|
| FSR 3.1 | `vk_temporal_upscaler.*`, `upscaler_*`, third_party FSR-Vulkan | native Vulkan, scene color before the combine pass, Native AA preset |
| FSR 4 (v07) | `vk_fsr4.*`, `ffx_shaders.*`, `fsr411/` | INT8/DOT4 model; per preset and output tier; model graph built on a background thread and swapped in when ready |
| FSR 4.1.1 replay | `fsr411/fsr411.*` | AMD 4.1.1 DLL replayed on Vulkan: 29 dispatches, SPD, prepass, model passes + border clears, postpass, RCAS; FP8 (RDNA4) and INT8 variants |
| DLSS | `vk_dlss.*` | optional bridge (`gpu/dlss_bridge`), loaded at run time; no NVIDIA code in the port |
| DLSS Frame Generation | `vk_dlss.*`, `vk_frame_generation.*` | RTX 40 one frame, RTX 50 up to three |
| AMD FG | `vk_fsr_amd.*` | FSR 4.0.2 DLL on RDNA4, Windows |
| TAA / inFAMOUS FSR1 | `inf_taa_fsr.*`, `inf_display_fsr1.*` | native-resolution temporal AA and the inFAMOUS display pass replacement |

The FSR 4.1.1 asset sets are produced by `tools/fsr4cap` (recorded D3D12 frames) and its
`extract.py`, which applies the bit-exact SPIR-V rewrites that make the DLL's passes valid and
equivalent on Vulkan. The rewrites and the model variant are selected per device and preset.
The `int8` model runs on any GPU with the mixed float dot product extension; `int8_lite` is the
integrated-GPU default; `int8_rdna2` and `fp8` are the other asset sets. A preset change
rebuilds the model graph.

## Motion vectors

`CameraMotion` (`vk_camera_motion.*`) derives the camera of each frame from the scene constants
and keeps the previous one; `v2_camera_tracker.*` tracks the v2 translator's camera reads.
`ObjectMotion` (`vk_object_motion.*`, `motion_history.h`) matches a draw's indexed range,
vertex streams and base offsets across frames and renders object motion into a render-target
sized attachment. `BB_V2_INSTANCE_MOTION` extends this to instanced draws whose instances are
identified by the hash of their per-instance matrices (foliage repacked by culling). A missing
match falls back to camera motion. The CPU bookkeeping in `motion_history.h` has its own
regression test; the renderer feeds it from `Rasterizer::PrepareMotion`
(`gpu/render/raster_indirect.cpp`).

## Frame generation

`FrameGeneration` (`vk_frame_generation.*`) inserts generated frames between the game's, evenly
spaced, for FSR 3.1, DLSS FG and AMD FG. All inputs are captured in the draw stream on the
recording thread:

- `CaptureScene` at the end of the upscaler's scaled run copies the frame's depth (the game
  reuses its depth buffer before the display pass) and keeps motion vectors and camera;
- `CaptureHudless` at the first UI draw copies the frame without UI; `Interpolate` at the
  display pass records the generation before the next frame's work;
- the presenter encodes generated frames like real ones and shows them first.

With `BB_FG_ASYNC=1` (FSR 3.1, second compute queue) the interpolation runs on a worker while
the next frame's graphics work proceeds; inputs are double-buffered and the presenter waits on
the CPU for the generated frame. `BB_FG_EARLY_RETIRE` (default 1) lets the game's frame count as
finished once the GPU ran its display pass, before the interpolation, so the game starts its
next frame instead of waiting.

## Other passes

- `vk_vbao.*`: GT-VBAO replaces the game's SSAO target after its last AO pass; the game's
  lighting then uses it as its own.
- `vk_smaa.*`: SMAA on the presented image; `ui_composition.h`: output-size UI/display
  composition when the scene is reconstructed off 1080p.
- `upscaler_redirect.*`: host-owned replacement views (UI, prompts) for the bindless/upscaler
  paths.
- `upscaler_hints.*`: the translator's per-program role hints (scene, UI, post) that decide
  where the hook runs.
- `upscaler_debug.cpp`: `BB_DUMP_TRIGGER` raw dumps for offline temporal-stability checks.

## Invariants

- The upscaler records into the draw stream's command buffer on the recording thread; it does
  not submit its own work except the documented async FG path.
- A backend's images stay in `General`; a frame recorded `kFramesInFlight` frames earlier must
  have completed before its constant ring slot is reused (`fsr411.h`).
- A backend that cannot run leaves the game's own path untouched and reports why once; it must
  never make the frame invalid.
- Proxy and native images are two views of one guest target: guest compute, integer loads,
  copies and CPU readbacks always see native data after `Runtime::Transit`.
- Frame generation must not change the game-visible frame count or the fences it observes;
  early retire only changes when the port reports the frame as finished.

## Environment toggles

| Toggle | Default | Effect |
|---|---|---|
| `BB_UPSCALER` | settings | `none`, `fsr3`, `fsr4`, `fsr411`, `dlss`, `taa` |
| `BB_UPSCALE_PRESET` | settings | quality/balanced/performance/ultra performance |
| `BB_RENDER_RES` | unset | startup guest-resolution patch (older path) |
| `BB_FSR411_DIR`, `BB_FSR411_VARIANT` | auto | FSR 4.1.1 assets and model variant |
| `BB_FSR4_DIR`, `BB_FSR4_OPT` | auto | FSR 4 model assets / optimized shaders |
| `BB_DLSS` | on if present | DLSS bridge |
| `BB_FG_EARLY_RETIRE` | 1 | retire the game frame before interpolation |
| `BB_FRAME_GEN`, `BB_FRAME_GEN_MULTIPLIER` | settings | provider and 2x..4x |
| `BB_FG_ASYNC` | 0 | asynchronous FSR 3.1 interpolation |
| `BB_V2_INSTANCE_MOTION` | on | instanced object history by matrix hash |
