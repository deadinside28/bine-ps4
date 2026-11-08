# Games other than Bloodborne

Each folder here is one game: `games/run.sh <folder>` prepares its image and starts it.
In the AppImage: `bine-x86_64.AppImage --game <folder>` (data in
`$BB_DATA_DIR/games/<folder>`, `~/.local/share/bine` by default).

| File | What |
|---|---|
| `game.env` | `TITLE_ID`, `APP_VER` (from `sce_sys/param.sfo`) and the game's `BB_*` settings (sourced by run.sh) |
| `bbport.ini` | default settings, copied to `data/` on the first start |
| `patches.xml` | the game's eboot patches, shadPS4 format, every patch of `APP_VER` applied |
| `shader_recipes.bin` (+ `.where`) | shaders and pipelines prepared at start (see below) |
| `data/` | saves, caches, prepared image, logs — not in git |

The game's folder (with `eboot.bin`): `BB_GAME_DIR`, else `../game_files/<TITLE_ID>` next to the
checkout.

## Adding a game

1. Folder with `game.env` (`TITLE_ID=CUSAxxxxx`, `APP_VER=xx.xx`), run `games/run.sh <folder>`.
2. Missing system functions stop the game with their names: add them to `src/runtime_*.c`
   (stubs that do nothing go to `src/runtime_compat.c`).
3. Busy waits, wrong frame rate and the like: patches in `patches.xml` (addresses = eboot base
   0x400000 + offset in `data/out/eboot.elf`).

## Tools

- `games/shot.sh <folder> out.png` — the next presented frame (no screen capture).
  `KIND=final` — after upscaling.
- `games/pad.sh <folder> "ly=0 cross" 2` — holds pad buttons/sticks for 2 s (BB_PAD_FILE tokens).
- Stage timing: `BB_SECTIONS=1`; GPU passes: `BB_GPU_PROFILE=1`; compiles: `BB_COMPILE_TRACE=1`.

## Shader recipes (shaders compiled before the game needs them)

After playing a while (the cache in `data/user/cache/<TITLE_ID>` has `.in` inputs):

```sh
out/bb-probe --export-shader-recipes games/<folder>/data/user/cache/<TITLE_ID> \
    ../game_files/<TITLE_ID> games/<folder>/shader_recipes.bin
```

It scans every file of the game once and writes `shader_recipes.bin.where` (where each program
is); no game code goes into either file. At start the recipes are translated in the background
and their pipelines compiled, so the game does not stop for them.

## State (2026-10-29)

- **LEGO Dimensions** (CUSA01176, 1.24): runs at 60 FPS (vsync), Toy Pad in the menu, DLC
  packs; Steam Deck 44-60 FPS in the intro. Recipes: 63 of 168 programs (the rest are in compressed TT `.DAT` archives).
- **inFAMOUS Second Son** (CUSA00004, 1.07): PC 60 FPS in the tunnel (3600 draws a frame, stage B
  ~78 % busy); Steam Deck 28-30 FPS with the game rendering at 1280x720 (patch "Render at 1280x720",
  on by itself on Valve hardware; 20 FPS at 1080p, the GPU at 1040 MHz was the limit).
  Patch: the game's usleep spun on rdtsc (a whole core).
