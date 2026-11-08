# Game profiles

A mod is written against the port's words: "the player", "the grass", "the camera", "this
function". A game profile says what those words mean in one game, so the same mod can work in
another game when its profile has the same names. Profiles are data, not code: a TOML file with
program hashes, draw names, bone names, function signatures and container names.

The port has two kinds of profile:

- the **code profile** (`gpu/games/<game>.cpp`) keeps the port's hooks and memory fixes; it is
  not part of the mods SDK;
- the **knowledge profile** (`profiles/<TITLE_ID>.toml`) is the part a mod may ask for by name
  with `profile.get()` or use in a file name such as `@grass`.

## Files and search order

```text
profiles/
  bloodborne.toml          # nine Bloodborne releases
  CUSA00004.toml           # inFAMOUS Second Son
  CUSA01176.toml           # LEGO Dimensions
```

The game is selected by its `TITLE_ID` (the serial in `param.sfo`). The port looks for a file in
this order:

1. `BB_GAME_PROFILES_DIR` — one folder, used **instead of** the default folders (set it to try a
   profile without installing it);
2. `<BB_DATA_DIR>/profiles` (the game's data folder);
3. `<BB_GPU_USER_DIR>/profiles` (the player's user folder; `run.sh` points `BB_GPU_USER_DIR` at
   `BB_USER_DIR`);
4. `profiles` in the working folder (the checkout, or the package root `run.sh` starts in).

In each folder it takes the first file that matches:

1. `<TITLE_ID>.toml` exactly (case-insensitive);
2. otherwise a file whose `[profile].serials` (or `[profile].serial`) lists the serial;
3. otherwise `<slug of the code profile's name>.toml` (`Bloodborne` → `bloodborne.toml`), or
   `<slug of the file's own [profile].name>.toml`.

The chosen file is named in the log:

```text
Game profiles: Bloodborne (CUSA03173) from .../profiles/bloodborne.toml
```

A broken file is reported with its line and the game runs without it. `BB_GAME_PROFILES=0`
turns the knowledge files off. `BB_GAME_PROFILE=none` runs the game as an unknown one (no code
profile, no hooks).

## Format

Every key is optional. `""`, an empty array and an empty table mean "not known yet": the port
and `profile.get()` return nil for them, so a profile can be added in steps. Program hashes are
the 32-bit GCN program hash the [frame debugger](frame-debugger.md) shows, written as text so a
leading zero is kept. An integer in hex (`0xc77a0097`) works too.

```toml
[profile]
name = "Bloodborne"
version = "1.09"
serials = ["CUSA00900", "CUSA00207", "CUSA03173"]

[render]
# program name = GCN program hash
# <name>_vs / <name>_ps is what @<name>.vs.inject.glsl asks for
player_vs = "c77a0097"
player_ps = "e21e283a"
grass_vs = "9da6aacb"
grass_ps = "bb10e440"
sky_vs = ""
ui_vs = ""

[render.pass]
# the frame debugger's pass that writes the scene's G-buffer
gbuffer = ""

[render.camera]
# where the camera is: what a mod would read (a constant buffer, an object's offset).
view = ""
projection = ""
position = ""

[character]
# the draw that is the player character (its vertex program hash)
player_draw = ""
# the standard skeleton this game's rig is mapped to
skeleton = ""

[character.bones]
# game bone = standard skeleton bone (a quoted key may contain spaces)
"Hip" = "hips"
"Left Arm" = "left_arm"

[logic]
# function name = byte signature, exactly as hook() takes it
analog_getter = "C5 F8 57 C0 83 FE ?? 77 ?? 48 63 C6 C5 FA 10 84 87 E4 01 00 00 C3"

[formats]
archive = "BND4"
compression = "DCX (DFLT/zlib)"
script = "HKS (compiled byte code)"
```

The sections are conventions, not a closed list: a profile may add tables of its own, and a mod
may read them with `profile.get("my_section.key")`. Do not put executable addresses in a profile:
functions are found by signature, graphics by content hash. A profile is data for the port, not
a place for PS4 API concepts.

Bloodborne's profile also has `[render.camera] state` (a human-readable note) and a `texture`
line under `[formats]`; these are free-form strings for readers. Only the documented lookups are
used by the port.

## Reading a profile from Lua

The Lua SDK has one global, `profile`:

```lua
local grass = profile.get("render.grass_vs")        -- "9da6aacb", or nil
local hip = profile.get("character.bones.Hip")      -- "hips"
local sig = profile.get("logic.analog_getter")      -- the byte signature
local render = profile.get("render")                -- a table of the section's keys
if grass then log("grass program", grass) end
```

`profile.get` takes a dotted key. A string, number or boolean comes back as a Lua value; array
elements are a Lua table (`1`..`n`); a section is a table whose keys are the TOML keys. A missing
or empty value is `nil`, so `if profile.get(...)` is the "does this game know it" check.

`[logic]` names also work in `hook()`: `hook("analog_getter", f)` is the same as spelling the
signature. The code profile's names (for example `bloodborne.analog_getter`) stay valid.

## Shader aliases

An injection file named `@grass.vs.inject.glsl` asks the profile for `render.grass_vs`. The
lookup also accepts:

- `render.grass` (no stage suffix);
- a file named `@grass_vs.vs.inject.glsl`, which resolves through the same stage-suffix rule.

If the profile has no such hash, only that injection file is skipped and the log says so. This
is what makes a mod portable: the mod names the effect, the profile names the program.

## Adding or fixing a profile

See [Adding a game profile](adding-a-game-profile.md). The short version: copy the closest file
in `profiles/`, fill only what you verified, try it with `BB_GAME_PROFILES_DIR=$PWD/profiles`,
and open a PR. A profile contains no game data, no addresses and no keys, so it can be shared.
