# bine — player's guide

**English** · this is the player-facing README and the guide that ships in the release package.
Developer and source-tree notes are in the project's repository, not in this package.

bine runs PS4 games on an x86-64 PC without emulating the CPU. The game's own x86-64 code runs
directly; a compatibility layer replaces the PS4 system libraries and translates the graphics
command stream to Vulkan. It is the same project as bbport 0.7, generalised to more games; the
internal names (`bb-probe`, `BB_*`, `bbport.ini`) are kept for compatibility.

**No game files are included.** You need a dump made from your own copy of the game. bine is not
affiliated with Sony Interactive Entertainment, FromSoftware or AMD.

## Status and supported games

| Game | Title id | State |
|---|---|---|
| Bloodborne 1.09 | CUSA03173 (other regions use the same executable) | Playable; the main target. A full play-through has not been verified. |
| inFAMOUS Second Son 1.07 | CUSA00004 | Runs; tested up to 2026-10-15. |

Other games may start or may stop with a missing-function message; bine is a research project,
not a general-purpose PS4 emulator.

## Requirements

- Linux x86-64 (the AppImage is built for SteamOS and desktop distributions) or Windows 10/11
  (a separate Windows package). A GPU with Vulkan 1.3 and a recent driver.
- Vulkan 1.3-capable AMD, NVIDIA or Intel GPU. The project's own testing is on an AMD RX 7800 XT
  with Mesa/RADV and on the Steam Deck; NVIDIA and Intel results come from players.
- 8 GB of RAM or more for Bloodborne (16 GB recommended for high resolutions).
- A gamepad is optional; keyboard and mouse work. A PlayStation pad gives the matching button
  prompts.
- Your own game dump. For Bloodborne: the `CUSA03173` folder (contains `eboot.bin`,
  `sce_module/`, ...), version 1.09. A dumped update is a separate folder: copy it over the base
  game and replace files. The base 1.00 game crashes at start.

## Install and start (AppImage)

1. Make the file executable and run it:

   ```bash
   chmod +x bine-x86_64.AppImage
   ./bine-x86_64.AppImage
   ```

2. In the launcher, choose the game folder (the one with `eboot.bin`), check the output
   resolution and upscaler, and press **Play**. The choice is saved; later starts only need
   `--play`:

   ```bash
   ./bine-x86_64.AppImage --play
   ```

3. In Bloodborne, **Insert** (or hold **L3+R3**) opens bine's overlay menu. The game's own
   **System → Display / Effects** pages contain the same settings.

The launcher is not needed to play: `BB_GAME_DIR=/path/to/CUSA03173 bine-game` (inside the
package) starts Bloodborne with the settings already in `bbport.ini`; the launcher's game folder
lives only in its own settings, so set `BB_GAME_DIR` for this path.

### Steam and Steam Deck

Add the AppImage to Steam with **Add a Non-Steam Game**. The compatibility tool does not matter.
Set the launch options to `--play` if you want to skip the launcher window.

On systems where the AppImage cannot mount itself (Steam's FHS sandbox on NixOS, some Steam Deck
setups), use:

```bash
APPIMAGE_EXTRACT_AND_RUN=1 TMPDIR=$HOME/.cache ./bine-x86_64.AppImage --play
```

On the Steam Deck choose the 1280×720 output (the screen is 1280×800; a 16:9 picture gets thin
bars). The first start with `APPIMAGE_EXTRACT_AND_RUN=1` unpacks the AppImage and takes longer;
later starts reuse the unpacked copy.

## Where the files go

The AppImage keeps everything writable in `~/.local/share/bine` (`BB_DATA_DIR` overrides it):

| Path | Contents |
|---|---|
| `~/.local/share/bine/bbport.ini` | bine settings (also editable in the launcher and the in-game menu) |
| `~/.local/share/bine/user/savedata/` | game saves |
| `~/.local/share/bine/user/cache/` | shader/pipeline cache |
| `~/.local/share/bine/mods/` | loose-file mods |
| `~/.local/share/bine/mods.json`, `patches.json` | enabled mods/patches and load order |
| `~/.local/share/bine/logs/` | logs written when **Save the log and statistics to a file** is on (`BB_SAVE_LOG=1`) |
| `~/.local/share/bine/out/` | prepared game image and patch files |
| `~/.local/share/bine/games/<name>/` | saves and prepared image for the other games |
| `~/.config/bbport-launcher/settings.json` | launcher window settings (game path, chosen GPU) |

`bbport.ini` keeps its old name; it is bine's settings file, not a separate program.

## Other games

The release carries the game profiles. From a terminal:

```bash
./bine-x86_64.AppImage --game infamous-second-son
```

Each game's writable data goes to `~/.local/share/bine/games/<name>/`. The game's folder
(`eboot.bin`) is taken from `BB_GAME_DIR`; set it to your dump for each launch.

## Mods and patches

- Open the launcher's **Mods and patches** page. Each mod is a folder in
  `~/.local/share/bine/mods/`, with `dvdroot_ps4/`, an extra wrapper folder, or the game's own
  folders (`chr/`, ...) directly. File-name case does not matter.
- Enable mods, choose their order, and disable a mod that breaks a scene; the original game files
  are never modified.
- shadPS4-format XML patches go to `~/.local/share/bine/patches/` and are switched on the same
  page. Bloodborne's community patches are already in the package.
- A sibling `<game>-mods/` folder next to the game also works.
- The launcher's **Mods and patches** page lists what it found and reports a mod it could not read.

Texture packs with upscaled map textures are detected automatically and get larger graphics
heaps; `BB_LARGE_HEAPS=1` or `BB_LARGE_HEAPS=0` forces the choice.

## Logs and support

bine can write a support archive with one command:

```bash
./bine-x86_64.AppImage --collect-logs
# or, inside the package:
bine-collect-logs
```

The archive is written to the current directory by default; `--out DIR` chooses another place.
It contains the newest logs, version/commit, the OS and CPU/GPU/Vulkan information, and
`bbport.ini`, `mods.json`, `mods.last`, `mods-enabled.toml` and `patches.json`. Home paths are
replaced with `~`; values of common secret keys (password, token, secret, `npid`, `online_id`,
`trophy_key`, `extra_env`) are redacted. Saves, the user folder, game files, shader caches and the
launcher's `settings.json` are **not** collected.

Review the archive before posting it. The collector cannot know about a secret you put into a
custom `BB_*` variable.

Report bugs with the archive attached on the project's Discord
(https://discord.gg/KYZRKk9CB). Before reporting, check the known problems below for a workaround.

## Known problems

- Bloodborne **1.00** crashes at start. Install the 1.09 update; all retail regions with the 1.09
  executable are accepted.
- A dump with **Lance McDonald's 60 fps patch** baked into `eboot.bin` crashes when the gestures
  menu opens. Use a clean 1.09 executable; bine has its own frame-rate handling.
- **NVIDIA in the AppImage:** bine uses the host's NVIDIA userspace driver (it must match the
  kernel module) and its own AMD/Intel drivers. If the AppImage cannot find the host libraries,
  set `BB_NVIDIA_LIB_DIR=/path/to/libraries`; diagnose with
  `./bine-x86_64.AppImage --vulkan-info`.
- **GTX 10xx and live resolution changes:** these GPUs cannot rebuild the game's depth targets
  in place, so a resolution or preset change applies at the next start.
- **FSR 4 / FSR 4.1.1** need shader Float16, Int8/Int16, integer dot products and extended
  storage image formats; FSR 4.1.1 additionally needs
  `VK_VALVE_shader_mixed_float_dot_product`. Unsupported choices fall back to FSR 3.1.
- **FSR 4.1.1 model data is not shipped.** Public builds may not carry it; the launcher can
  build the model files from a compatible AMD DLL you own, and they stay in your data directory.
- **Online play is not included.** bine has no network/NP module; the game runs offline.

## FAQ

**Do I need the game's disc or a PS4?** You need game files from your own copy. bine contains no
game data, keys or decryption tools and cannot help you obtain them.

**Where do I point bine?** At the folder containing `eboot.bin` (for Bloodborne normally
`CUSA03173`), not at the folder above it. The launcher remembers the choice; `BB_GAME_DIR`
overrides it.

**Why is the first start slow?** Shaders are translated and pipelines are compiled at start.
Later starts reuse the cache in `~/.local/share/bine/user/cache/` and are much faster.

**The image is black or the game picks the wrong GPU.** Run
`./bine-x86_64.AppImage --vulkan-info` and check which ICD was loaded. `BB_GPU_ID=N` selects a
GPU by Vulkan index; `BB_DISPLAY=N` selects a monitor.

**Can I move my saves?** Yes. Copy the whole data directory, or set `BB_DATA_DIR` to another
location before starting. Do not copy another player's `user/` over yours while the game runs.

**Does it run on SteamOS?** Yes; use the AppImage. `APPIMAGE_EXTRACT_AND_RUN=1` is the reliable
fallback when the FUSE mount is unavailable.

**Is there a Windows build?** A Windows package exists in the project (`packaging/windows`); this
README describes the Linux AppImage. The launcher and data layout are the same in spirit, but the
Windows save/settings paths differ.

**How can I help?** Try a scene, attach the support archive with exact steps and the scene name,
and report whether the problem also happens with `BB_MODS_ENABLED=0` and a default `bbport.ini`.
One run is not an FPS measurement: repeat the run and report the spread.
