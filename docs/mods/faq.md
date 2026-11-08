# FAQ

## General

**Where is the mods folder?**
The launcher's **Mods** page shows it. From a checkout, `run.sh` uses `<data>/mods`. A direct
`bb-probe` start uses `<user>/mods`. `BB_MODS_DIR` overrides all of them. Every direct sub-folder
is one mod; a folder with `mod.toml` at its root is also accepted as a single mod.

**How do I know a mod loaded?**
Read the log at startup:

```text
Mods: folder /path/to/mods
Mods: applied "My Mod" (My Mod): 12 files, priority 0
Mods: 1 of 1 mods applied, 12 files, 0 conflicts
```

A mod that did not load has a line with the reason (`disabled`, `needs mods API 2`, `for ...,
not for this game`, `duplicate id`, a manifest error). The Mods page shows the same status.

**Why does a pass/Lua/texture mod show `0 files`?**
The `files` count is game files and HKS overrides. `scripts/`, `shaders/`, `passes/` and
`textures/` are not game files; a mod with only those is valid and shows `0 files`.

**Do changes apply immediately?**
Game files and the enabled set need a restart. Lua scripts reload when their size/time changes;
passes and injection files are polled (500/400 ms); texture files reload on their next bind if
their shape did not change. The Mods page says "restart the game to apply".

**Can a mod patch the executable?**
No. `eboot.bin`, `sce_module` and `sce_sys` replacements are refused. Use `patches/` for code
patches. Lua hooks observe functions at run time without changing the file.

**Can I use ZIP/7z directly as a mod?**
No, a mod folder must contain plain files. A ZIP/tar **package** is installed by
`tools/mod-install.sh`, which extracts it. `.7z` must be extracted by hand.

**Two mods replace the same file. Which wins?**
The later mod in the load order (`priority`, then `order`, then folder name; an explicit
`enabled.toml` order can move mods). The conflict is printed and written to `conflicts.txt`.
Split the file-level replacement into different files where possible.

## Install and manifest

**`tools/mod-install.sh --check` fails.**
The message names the field. The common causes: missing `id`/`name`/`version`/`api` (a package
requires them), a non-semver version, an `api` outside `1..1`, an id that starts with `.` or `_`,
an id reserved for a state file, a path with `..`, a symlink, an `eboot.bin` replacement, a
single-quoted string or a `0x` integer that the runtime cannot read.

**`--force` did not replace the mod.**
`--force` replaces the installed folder with the same `id` only. A package with a different id
installs next to it. Check `mod.toml`.

**Why is the installed folder named after the id, not the mod name?**
`mods/<id>/` is the stable identity: `enabled.toml`, dependencies and `--force` use it. The
`name` is what the Mods page displays.

**`enabled.toml` uses a name I do not see.**
Its keys are folder names. For a package that is the `id`; for a hand-copied mod it is the folder
name. `name` in `mod.toml` is display-only. See [Manifest](manifest.md#enabledtoml).

**A mod is installed but disabled.**
Check its manifest `enabled = false`, then `enabled.toml`'s `disabled` list. A name in both
`enabled` and `disabled` is disabled. The Mods page writes the file; you can edit it while the
game is closed.

**`requires` / `conflicts` skipped only one mod.**
That is intended: a missing, disabled or too-old dependency, a duplicate id or an enabled
conflict skips the mod that declares it. The game and the other mods keep running. The log line
names the id and version it found.

**The mod is for another game.**
`games` / `game` restricts it by title id. Remove the key or add the running serial
(`CUSA03173` for Bloodborne). An empty or absent list means every game.

## Textures

**The texture is not replaced.**
Check, in order:

1. the log has `Texture replace: found <key>` (not just `enabled`);
2. the file name is exactly a key from `BB_TEX_DUMP=1`, including width, height, tag and format;
3. the image is a color 2D texture that the game samples; render targets, depth, volumes,
   multisampling and reduced-quality mip chains are skipped;
4. `BB_TEX_REPLACE` is not `0`;
5. the mod was not refused by the manifest (textures of a refused mod are not scanned).

**`Texture replace: rejected ... could not be loaded`.**
The DDS uses an unsupported format or the PNG is not 8-bit non-interlaced RGB/RGBA. Start from
a dump, or export the PNG as 8-bit RGB/RGBA.

**I changed the size or mip count and nothing happened.**
A running image keeps its shape; the log says `changed size/format/mips ... restart to apply it`.
Restart the game.

**Where is the texture key from?**
Not the frame debugger's texture content hash. Use `BB_TEX_DUMP=1`; the dumped file name is the
key. See [Textures](textures.md).

## Injections

**The log says injections need `BB_SHADER_V2=on`.**
Start with `BB_SHADER_V2=on`. `off`, `verify` and `shadow` do not run injections.

**The injection file is ignored.**
The name must end with `.vs.inject.glsl` and be a program hash (1–16 hex digits, optional `0x`)
or `@name` known to the game profile. An unknown `@name` is skipped; use a hash from **Copy VS
hash** or add `render.<name>_vs` to the profile.

**The parse error names a line.**
The DSL has no control flow and no user functions. Check the type of a declaration, the number
of constructor components, `params[0..3]`, and that every statement ends with `;`.

**The effect is invisible or geometry breaks.**
`clip` is the final clip-space position. Scale movement by `p.w` and use small amplitudes. The
injection runs for every draw of that program, not only the one you looked at in F8.

## Passes

**Nothing happens.**
Check that `BB_MOD_PASSES` is not `0`, the log has `Mod pass: loaded ...`, and the pass is not
reported with a compiler error. `point` must be `final`; a file path must be relative and inside
the mod. A build without glslang has `Mod passes: off`.

**The shader compiles but the screen is black.**
The output must be written to `layout(location = 0) out vec4 color;`. Sampling uses
`layout(binding = 0) uniform sampler2D source;` and `uv` is `0..1`. Other bindings are not
available. Remember the sRGB view: `texture()` returns linear values and the target encodes them.

**The pass affects the UI.**
That is intended: the pass runs on the finished frame, after the game's UI and the port's display
encoding.

**Editing params does nothing.**
A `[[pass]]` table belongs to one pass. If there are several, the matching `name`/`file` is the
one whose `params` matter. The manifest is polled every 500 ms.

## Lua

**The hook never fires.**
- `hook()` must be called while the script loads. Calling it later is an error.
- The target name must exist in the active profile, or the byte signature must match exactly one
  executable location. Read `lua.log`; a missing/ambiguous signature names the reason.
- A function whose first instructions are relative or cannot be decoded is skipped; choose a
  different signature or function.
- `BB_MOD_LUA=0` turns the loader off.

**`script error N/8`.**
The callback raised a Lua error. It is caught and the game function still runs. After eight
errors the mod is disabled until its scripts change or the game restarts. Check `lua.log` for the
message.

**Can a callback change the game?**
No. `args` is read-only; `read_u32`/`read_f32` only read. Use a hook to observe and log. Changing
game memory or code is outside this SDK step.

**The journal is missing.**
It is `<mods root>/lua.log`. A mod without scripts does not create it. The game log also has
`Mods: lua: [...]` lines.

**Why are my scripts not reloaded?**
The check compares size and modification time, at most every `BB_MOD_LUA_RELOAD_MS` (default
1000 ms). A failed load leaves the previous state running and logs the error.

## Profiles

**My profile is not used.**
Check the log line `Game profiles: ... from ...`. `BB_GAME_PROFILES_DIR` is used **instead of**
the default folders. `BB_GAME_PROFILES=0` turns profiles off. The file must be `<TITLE_ID>.toml`,
list the serial in `[profile].serials`/`serial`, or be named after the game's slug.

**`profile.get` returns nil for a key I see in the file.**
An empty string, array or table counts as unknown. Check spelling and that the file was the one
loaded (the log names it). A section table omits empty fields.

**Can a profile contain an address?**
No. Functions are found by byte signature, graphics by program hash. Addresses differ between
game builds and would make the profile wrong.

## Packages and signatures

**Is `mod.sig` required?**
No, unless the installer runs with `--require-signed` or the runtime with
`BB_MOD_REQUIRE_SIGNED=1`. It is an integrity check, not an author identity check; see
[Packages](packages.md#signature-mod-sig).

**`mod.sig: the file list does not match the package`.**
Every file except the root `mod.sig` must be listed with its SHA-256, and no extra path may be
listed. Re-sign after any edit.

**The installer says the package is too large.**
Limits: 20000 files, 2 GiB per file, 4 GiB total. A mod that big is unusual; split assets or
ship a texture pack differently.

## Logs and diagnostics

- Game log / console: `Mods:`, `Texture replace:`, `Mod pass:`, `Mod shader inject:`,
  `Mods: lua:`.
- `<mods>/conflicts.txt`: shared paths/functions and the winner.
- `<mods>/lua.log`: Lua journal.
- `BB_MOD_TRACE=1`: first reads of replaced files.
- `BB_FILE_TRACE=1`: every guest path the game opens or checks.
- `BB_SECTIONS=1`: frame timing sections (not a mod feature, but useful when a mod costs frame
  time).
