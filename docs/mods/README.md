# bine mods — modder's guide

This is the documentation for making mods for **bine** (the Bloodborne PC port and the other
games it runs). A mod is a folder with a small `mod.toml` manifest. It can replace game files,
replace textures, add a shader effect, run a full-screen pass, or run a Lua script that observes
a game function.

You do not need to read the C++ source. Every feature below has a page with a ready example in
[`examples/mods/`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/).

> The short version: copy an example to your mods folder, start the game, and read the log.
> The full reference is split by feature; `docs/MODDING.md` is now only an index.

## Quick start

1. **Find the mods folder.**
   - Installed game / launcher: the launcher's **Mods** page shows the folder.
   - From a checkout: `run.sh` uses `<data>/mods` (the `data` folder next to the checkout), and
     `BB_MODS_DIR` overrides it.
   - Directly: `bb-probe` uses `<user>/mods` unless `BB_MODS_DIR` is set.

2. **Put one mod folder there.** A mod folder must contain `mod.toml` at its top level:

   ```text
   mods/
     My First Mod/
       mod.toml
       dvdroot_ps4/
         chr/c0000.chrbnd.dcx
   ```

   You can also install a package (a ZIP/tar with `mod.toml` at its root):

   ```sh
   tools/mod-install.sh my-mod.zip --check              # validate only, write nothing
   tools/mod-install.sh my-mod.zip --mods-dir ~/.local/share/bine/mods
   ```

   A package is installed as `mods/<id>/`, so its folder name is its `id`.

3. **Start the game.** The log (the console or `out/session.log` for `run.sh`) prints the mods
   folder and one line per mod:

   ```text
   Mods: folder /path/to/mods
   Mods: applied "My First Mod" (My First Mod): 12 files, priority 0
   Mods: 1 of 1 mods applied, 12 files, 0 conflicts
   ```

4. **Turn mods on or off in the game.** Open the menu with **Insert** (or hold **L3+R3**), go to
   **Mods**, change the checkboxes or order. The choice is written to `enabled.toml` and applies
   after the next start. **F8** opens the frame debugger, not the mods page.

5. **If something does not load**, read the log line for that mod. It names the reason
   (`disabled`, `needs mods API 3`, `for CUSA00004, not for this game`, a manifest error, ...).
   The [FAQ](faq.md) lists the common cases.

## What a mod can do

| You want to... | Put this in the mod | Page |
|---|---|---|
| Replace or add game files | `dvdroot_ps4/...` (or the game's folders directly) | [Files and archives](files.md) |
| Replace one file inside a BND archive | a folder named after the archive | [Files and archives](files.md) |
| Replace single HKS script functions | `<target>.hks.override` next to a plain-text base | [Files and archives](files.md) |
| Replace a texture | `textures/<key>.dds` or `.png` | [Textures](textures.md) |
| Move vertices of one vertex program | `shaders/<hash>.vs.inject.glsl` | [Shader injections](injections.md) |
| Run a full-screen shader on the finished frame | `passes/<name>.frag` + `[[pass]]` | [Post-processing passes](passes.md) |
| Run Lua before a game function | `scripts/*.lua` | [Lua hooks](lua.md) |
| Name a game's programs, bones, functions | `profiles/<TITLE_ID>.toml` | [Game profiles](profiles.md) |
| Ship a signed package | `mod.toml` + `mod.sig` | [Packages](packages.md) |
| Find a shader hash or a draw | F8 frame debugger | [Frame debugger](frame-debugger.md) |

## The manifest in one screen

```toml
id = "me.first-mod"          # package identity; required for a package, optional for a folder
name = "My First Mod"
version = "1.0.0"
authors = ["me"]
license = "MIT"
api = 1                      # the mods API the mod is written against (absent = 1)
games = ["CUSA03173"]        # optional: only run for these title ids
description = "What it does."
priority = 0                 # higher is applied later and wins a shared file
order = 0                    # tie-breaker when priorities are equal
enabled = true               # the default before the player changes it in the Mods page
```

All keys are optional. The full list and the exact `enabled.toml` rules are on the
[Manifest](manifest.md) page.

## Ready examples

| Example | What it shows | Works in |
|---|---|---|
| [`01-texture-replace`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/01-texture-replace) | a `textures/` file and its key | any game with a matching texture |
| [`02-injection-sway`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/02-injection-sway) | a vertex sway by a profile name | Bloodborne, v2 translator |
| [`03-pass-vignette`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/03-pass-vignette) | a full-screen vignette | any game |
| [`04-lua-hook`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/04-lua-hook) | a Lua hook with a profile name | Bloodborne |
| [`05-package-signed`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/05-package-signed) | a package with `mod.sig` | any game |

Every example is a valid package. Check one without installing it:

```sh
tools/mod-install.sh examples/mods/03-pass-vignette --check
```

To try only one example, copy it to an empty folder and point the game at that folder:

```sh
mkdir -p /tmp/bine-mods
cp -r examples/mods/03-pass-vignette /tmp/bine-mods/vignette
BB_MODS_DIR=/tmp/bine-mods bash run.sh
```

## Rules that apply everywhere

- The game's own files are never written. A mod's files are an overlay on `/app0`; remove the
  mod folder and the original file is back.
- Paths are matched **without case**. `DVDROOT_PS4/Chr/C0000.chrbnd.dcx` replaces
  `dvdroot_ps4/chr/c0000.chrbnd.dcx`.
- ZIP and 7z archives are not read: extract them first. (A package installs from ZIP/tar, but the
  files inside the mod folder must be plain files and folders.)
- Symbolic links inside a mod are refused. Replacements of `eboot.bin`, `sce_module` and `sce_sys`
  are refused; code patches belong to `patches/`.
- A broken `mod.toml` rejects only that mod. The game and the other mods keep loading.
- Up to 64 mods are read from one mods folder. Names/ids are limited to 160 characters, package
  ids to 96.
- The build implements mods API version 2 and supports `1..2`; a manifest without `api` is
  version 1. A newer build keeps old mods working; see
  [API versioning](manifest.md#api-versioning).

## Where the files are

| Path | Meaning |
|---|---|
| `<mods>/<folder>/mod.toml` | the manifest; every direct sub-folder of the mods root is one mod |
| `<mods>/enabled.toml` | on/off and order written by the Mods page (names are folder names) |
| `<mods>/conflicts.txt` | the last run's file conflicts |
| `<mods>/lua.log` | the Lua journal |
| `<user>/modcache/` | rebuilt archives and merged HKS scripts (safe to delete) |
| `<user>/texture_dump/` | textures written by `BB_TEX_DUMP=1` |

## Environment variables

The ones a modder uses most (all are in [ENVIRONMENT.md](https://github.com/deadinside28/bine/blob/main/docs/ENVIRONMENT.md)):

| Variable | Effect |
|---|---|
| `BB_MODS_DIR` | the mods folder |
| `BB_MODS_ENABLED=0` | no mods at all |
| `BB_MOD_LUA=0` | no Lua scripts |
| `BB_MOD_PASSES=0` | no full-screen passes |
| `BB_MOD_SCRIPTS=0` | no HKS function merging |
| `BB_MOD_ARCHIVES=0` | no archive rebuilding |
| `BB_TEX_REPLACE=0` | no texture replacement |
| `BB_TEX_DUMP=1` | dump textures for making a replacement |
| `BB_SHADER_V2=on` | enables shader injections (otherwise they are skipped) |
| `BB_GAME_PROFILES_DIR` | try a profile file without installing it |
| `BB_MOD_REQUIRE_SIGNED=1` | apply only mods that have `mod.sig` |

## Documentation map

- [Manifest and enabled.toml](manifest.md)
- [Files, archives, HKS](files.md)
- [Textures](textures.md)
- [Shader injections](injections.md)
- [Post-processing passes](passes.md)
- [Lua hooks](lua.md)
- [Game profiles](profiles.md) and [adding a game profile](adding-a-game-profile.md)
- [Packages and signatures](packages.md)
- [Frame debugger (F8)](frame-debugger.md)
- [FAQ](faq.md)
- [All `BB_*` variables](https://github.com/deadinside28/bine/blob/main/docs/ENVIRONMENT.md)
