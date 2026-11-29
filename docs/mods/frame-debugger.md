# Frame debugger (F8)

The frame debugger is the tool for finding the numbers a mod needs: shader program hashes, draw
keys, pass order and sampled textures. It records one full frame and lists what the game drew.

## Opening it

- **F8** opens or closes the frame debugger window.
- **Insert** (or hold **L3+R3**) opens the settings menu, which has the **Mods** page.
- **Escape** closes the frame debugger first, then the menu.
- While the frame debugger or the menu is open, the game does not get mouse or keyboard input.

## Capturing a frame

1. Press **Capture frame** (or use the scripted test hook). The port records the **next** full
   frame once; the button shows `capturing...` while it waits.
2. When the capture is done, choose a **Pass** from the combo box. A compute pass shows its
   dispatch count; a graphics pass shows its draw count and, for the display pass, `(display)`.
3. For a graphics pass, the window lists its color and depth targets and every draw:

   ```text
   #0    vs c77a0097... ps e21e283a... idx 12345 inst 1 tex 8
   ```

4. Select a draw. The details show the pipeline, `vs`, `ps`, the index/instance counts, the first
   vertex/instance and the sampled textures (address, size, format, content hash).

### Buttons

| Button | What it does |
|---|---|
| **Copy VS hash** | copies `0x%016llx` of the vertex program hash — the name for an injection file |
| **Copy PS hash** | copies the pixel program hash |
| **Copy key** | copies the draw key (the identity used by hide/isolate) |
| **Export mod template** | writes a capture folder under `out/frame_debugger_export/` (see below) |
| **Highlight (isolate this draw)** | draws only the selected draw for the rest of the session |
| **Hide this draw** | hides the selected draw |
| **Show all** | clears the filter |
| **Pick** | arms the next capture with a draw-ID target; after the capture, click the game picture to select the draw under the cursor |

Hide/isolate uses the draw key, so it is not a mod: it changes only the current session and is
cleared by **Show all** or a restart. It is meant for finding which draw produces a visual
artifact.

The **Pick** mode waits up to 60 seconds for a click. A click on a clear/background pixel reports
`No draw at this pixel`. The ID readback may land a few frames after the click; the window keeps
the click until it can resolve it.

## What the numbers are for

| Number | Use it in |
|---|---|
| VS program hash | `shaders/<hash>.vs.inject.glsl` ([Injections](injections.md)) |
| PS program hash | reference only; passes are full-screen post effects |
| draw key | hide/isolate and diagnostics |
| program hash / draw | `[render]` and `[character]` entries in a game profile ([Profiles](profiles.md)) |
| pass list | understanding the frame; the profile's `[render.pass]` notes a G-buffer pass |

**Texture hashes are not replacement file names.** The sampled-texture `Content hash` column is
for identifying a texture, not the key used by `textures/<key>.dds`. For a texture replacement,
dump the guest texture with `BB_TEX_DUMP=1` and use the dumped file name
([Textures](textures.md)).

## Export mod template

**Export mod template** writes:

```text
out/frame_debugger_export/draw_<vs-hash>_<ps-hash>/
  mod.toml
  draw.txt
  shaders/vs_<hash>.txt
  shaders/ps_<hash>.txt
  textures/<address>_<width>x<height>_<format>.bin
  README.md
```

It is a **draft capture**, not a ready-to-install mod:

- `draw.txt` has the pass targets, counts, pipeline and shader hashes, and the sampled textures;
- `shaders/*.txt` only record the program hashes (run with `BB_DUMP_SHADERS=1` for translated
  shader dumps);
- `textures/*.bin` are the guest bytes of the sampled images at capture time (up to a 256 MiB
  total budget; the rest are skipped). They are not `.dds`/`.png` replacements; convert them or,
  better, use `BB_TEX_DUMP=1`;
- `mod.toml` uses the export's older draft keys and is not a package manifest. Copy the hashes
  and paths from it; do not ship it as a mod.

The export is a convenience for starting an investigation. The ready examples under
[`examples/mods/`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/) show the current formats.

## Log lines

The debugger prints what it did to the game log, which is useful for scripted captures:

```text
Frame capture: armed (frame debugger)
Frame debugger: pixel 640,360 id 17: pass 2 draw 5 vs c77a0097... ps e21e283a... key ...
Frame debugger: exported out/frame_debugger_export/draw_...
```

`BB_MENU_KEYS_FILE` drives the scripted tests (capture the next frame, pick, filter); it is not
needed for normal modding.

## Semantic badges

With `BB_SHADER_V2=on` a selected draw also shows what the v2 translator knows about its programs,
for example `[Scene3D] [Camera: VP4x4] [Skinned] [AlphaTest] [SurfaceUV]` (the vertex role, the
camera matrix layout, a bone palette or instance matrix, the pixel material class, and samplers
that only read material textures). They help choosing which draw to hide or replace. The same
data is available to tools as `BineQueryDrawSemantics()`: [DEV_SDK.md](https://github.com/deadinside28/bine-sdk/blob/main/docs/DEV_SDK.md).
