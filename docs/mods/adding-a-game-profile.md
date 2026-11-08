# Adding a game profile

A knowledge profile is a small TOML file in `profiles/`. It does not contain executable code,
addresses, keys or game data, so it is safe to share. This page walks through adding one for a
game the port already runs (the code profile exists) or improving an empty one.

## 1. Find the title id and the file name

The title id is the serial in the game's `param.sfo` (for example `CUSA03173`). The log prints
the game profile line at startup:

```text
Game profile: Bloodborne (CUSA03173)
```

Use:

- `profiles/<TITLE_ID>.toml` when the game has one serial;
- `profiles/<game>.toml` when several regional serials share the file, with
  `[profile].serials = ["CUSA...", "CUSA..."]`.

A file whose `[profile].serials` lists the running serial is found even when its name is
different, so the name is a convention, not a requirement.

## 2. Start from the closest existing file

```sh
cp profiles/CUSA00004.toml profiles/CUSA12345.toml
```

Keep the sections you can fill and leave the rest as `""` or empty tables. Empty means "not
known yet"; `profile.get()` returns `nil` and the port ignores it. Do not guess a hash or a
signature: a wrong value is worse than an empty one.

## 3. Fill the fields you can verify

### Program hashes (`[render]`)

1. Run the game and press **F8**.
2. **Capture frame**, then select the pass and draw that interest you.
3. Use **Copy VS hash** and **Copy PS hash** (or read `vs`/`ps` in the details).
4. Put the hash in the profile under a name mods can use:

   ```toml
   [render]
   player_vs = "c77a0097"
   player_ps = "e21e283a"
   grass_vs = "9da6aacb"
   ```

The name is what `@<name>.vs.inject.glsl` asks for. `player`, `grass`, `sky`, `ui` are
conventions; a mod may use any name the profile defines.

For a compute program (a particle sort, for example), a `<name>_cs` key is a useful convention;
it is informational unless a tool asks for it by that name. The v2 log and
`BB_SHADER_V2_SPIRV_DUMP` name programs too.

### Functions (`[logic]`)

A signature is exactly the string `hook()` accepts: hex bytes, `??` wildcards, an optional
` +0xNN` offset. The profile's own `[logic].analog_getter` is a good example. A function name is
only useful when the signature is unique in the game's executable; test it by hooking it from a
temporary Lua mod and reading the journal.

### Draws, bones, camera, formats

- `[character].player_draw` is the vertex program hash of the draw that is the player.
- `[character.bones]` maps the game's bone names to your standard skeleton names. Quote keys
  that contain spaces.
- `[render.camera]` records where a mod can read the camera (a constant buffer, an object's
  offset). Labels are free-form strings for humans and mods; the port does not interpret them.
- `[formats]` records the game's archive/compression/script formats. This is documentation for
  modders, not a switch.

### Pass names

`[render.pass].gbuffer` names the frame debugger pass that writes the scene's G-buffer, when it
is known. It is informational today; passes in mods run on the final frame only.

## 4. Try it without installing

```sh
BB_GAME_PROFILES_DIR=$PWD/profiles bash run.sh
```

The log must name your file:

```text
Game profiles: My Game (CUSA12345) from /.../profiles/CUSA12345.toml
```

A broken file is reported with its line and the game runs without it. A good smoke test is a Lua
mod that logs a value:

```lua
log("grass", profile.get("render.grass_vs"))
```

The value is `nil` when the key is absent or empty, so the test also confirms the empty-means-
unknown rule.

## 5. Check the mod-facing names

If a mod uses `@grass.vs.inject.glsl`, the profile must have `render.grass_vs` (or
`render.grass`). If the name is missing, only that injection file is skipped; the rest of the
game and the other mods keep working. Do not rename an existing key that other mods may already
use. Add a new name instead.

## 6. Open a PR

Add the file to `profiles/` and mention it in the pull request:

- title id(s) and game version you tested;
- which values you verified with the frame debugger or a hook;
- which values are still empty.

Do not add executable addresses, decrypted game files, keys or a dump of the game. The profile
is a list of names, hashes and signatures, which are facts about the game's content, not the
content itself.

## Format reference

The full key list and the search order are on [Game profiles](profiles.md). A minimal file:

```toml
[profile]
name = "My Game"
version = "1.00"
serials = ["CUSA12345"]

[render]
player_vs = "0123abcd"

[logic]
analog_getter = "C5 F8 57 C0 83 FE ?? 77 ??"
```
