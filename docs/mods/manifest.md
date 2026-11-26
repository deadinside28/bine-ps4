# Manifest (`mod.toml`)

Every mod is a folder with a `mod.toml` manifest at its top. The manifest is data only: it
never runs code. The runtime reads a small TOML subset:

- `key = "string"` with the escapes `\n`, `\t`, `\\`, `\"`;
- `key = 123` (a decimal integer, optionally negative);
- `key = ["one", "two"]` (quoted strings only, at most 8 entries for the list keys);
- `#` comments, blank lines, and arrays continued over several lines;
- table headers like `[shader_inject]`, `[[pass]]` are accepted; the runtime itself only uses
  `[[pass]]` and `[shader_inject]` (see [Passes](passes.md) and [Injections](injections.md)).

Single-quoted strings, `0x` integers and `\u` escapes are **not** in this subset. The installer
checks the raw text with the same rules, so a package that passes `--check` will load.

## Keys

All keys are optional for a folder mod. Unknown keys are ignored, so a newer manifest still
loads in an older build.

| Key | Type | Meaning |
|---|---|---|
| `id` | string | Package identity, unique among the enabled mods. The installer requires it and installs the package as `mods/<id>/`. |
| `name` | string | Shown in the Mods page and the log. Defaults to the folder name. |
| `version` | string | Shown in the Mods page. A package requires a semver such as `1.2.0`; a plain folder may use `1.0`. |
| `authors` | array | Shown in the tooltip. |
| `author` | string | The older single-author spelling; used when `authors` is absent. |
| `license` | string | An SPDX expression or `NOASSERTION`. |
| `api` | integer | The mods API the mod is written against. Absent means `1`. |
| `games` | array | Title ids this mod supports, for example `["CUSA03173"]`. Empty or absent: every game. |
| `game` | string | The older single-title-id key; `games` wins when both are present. |
| `requires` | array | Package dependencies; see [Packages](packages.md#dependencies-and-conflicts). |
| `conflicts` | array | Package conflicts; see [Packages](packages.md#dependencies-and-conflicts). |
| `description` | string | Shown in the Mods page tooltip. |
| `priority` | integer | Load order: a **higher** priority is applied later and wins a shared file. Default `0`. |
| `order` | integer | Tie-breaker when priorities are equal: a **lower** order is applied first. Default `0`. |
| `enabled` | boolean | The default before the player changes it in the Mods page. Default `true`. |
| `mod.sig` | file | Optional package signature. It is not a manifest key; see [Packages](packages.md#signature-mod-sig). |

A folder mod may omit `id`; the folder name is then its identity in `enabled.toml` and its name
in the log. Two **enabled** mods with the same non-empty `id` are refused: only the first one in
the load order is applied, the other is skipped with a log message.

## Load order

The starting order is:

1. mods whose `mod.toml` was rejected come last;
2. ascending `priority`;
3. ascending `order`;
4. folder name, compared without case.

The last mod in this order wins a file that several mods provide. The Mods page's Up/Down buttons
write an explicit `order` list to `enabled.toml`; every name in that list is moved to the front in
the written order, and the remaining mods keep the manifest order after them. The page always
writes all movable mods, so after one change the order is exactly what the page shows.

## `enabled.toml`

The Mods page writes `<mods>/enabled.toml`; it is read at the next start. Its keys are **folder
names**, not manifest `name` values:

- for a folder copied by hand, the folder name (`My First Mod`);
- for a package installed by `tools/mod-install.sh`, the package `id` (the folder is
  `mods/<id>/`).

```toml
order = ["bine.post-vignette", "My First Mod"]
enabled = ["bine.post-vignette"]
disabled = ["My First Mod"]
```

- `order` names the mods; listed names come first in that order.
- `enabled` turns a mod on even if its manifest says `enabled = false`.
- `disabled` turns a mod off. A name in both lists is disabled.
- A mod that is not named in either list uses its manifest default.
- Changes are saved immediately and apply after the game restarts. Live reloading of game files
  is not implemented; Lua scripts, passes and texture files have their own reload (see their
  pages).

The launcher's legacy loose mods (folders without `mod.toml`) are merged by `run.sh` before the
game starts. They appear in the Mods page as `(launcher)` and cannot be reordered there; the
runtime does not apply their files twice.

## Conflicts

When two mods provide the same path, the later mod in the load order wins. The run log prints:

```text
Mods: conflict: dvdroot_ps4/chr/c0000.chrbnd.dcx: Better Textures -> No HUD (winner No HUD)
Mods: conflict: dvdroot_ps4/action/script/c0000.hks (function Act_Move): A -> B (winner B)
```

The same list is written to `<mods>/conflicts.txt` and shown by the Mods page. A file/directory
mismatch (one mod has a file where another has a folder) is reported too; the later one wins. A
mod keeps its other files after a conflict. The first line is a whole game file, the second is one
function merged into a plain-text HKS base ([Files](files.md#hks-script-functions)).

## API versioning

The mods API only grows. A newer build may add manifest keys, Lua functions and pass inputs; it
will not change or remove the behavior of a version that is already released. A change that would
break an old mod needs a new API version, and the old version keeps working.

```toml
api = 1
```

The build implements version `2` and supports `1..2` (`include/bine/mod_api.h`). Version 2 added
`bine.set_inject_param()`/`bine.clear_inject_params()` and
`bine.camera_position()`/`bine.camera_forward()` ([lua.md](lua.md)). A manifest without `api` is
version 1, so mods written before the field keep loading. A mod that asks for a newer API is not
applied; only that mod is skipped, the game starts:

```text
Mods: "New Mod": needs mods API 3, this build supports 2 (update bine)
```

Lua scripts have the same contract: `bine.api_version` is the build's version, and
`require_api(N)` refuses to load the script with a readable error when `N` is newer:

```lua
require_api(1)
log("mods API", bine.api_version)
```

`enabled.toml` is the only state the runtime writes into the mods folder, besides
`conflicts.txt`, `lua.log` and the Mods page's `mods.json` (launcher); an `id` may not name one
of those files.

## A minimal folder mod

```text
mods/My First Mod/
  mod.toml
  dvdroot_ps4/
    chr/c0000.chrbnd.dcx
```

```toml
name = "My First Mod"
version = "1.0"
author = "me"
description = "Replaces one character archive."
```

That is enough: the manifest is valid, the file is applied over `/app0/dvdroot_ps4/...`, and the
log says `Mods: applied "My First Mod" (My First Mod): 1 files, priority 0`.

Next: [Files and archives](files.md).
