# Files, archives, HKS

A file mod puts game paths into its folder. The runtime builds an overlay on top of the game's
`/app0` (and `/hostapp`) tree; the game's own files are never modified. A file that exists in
the game is replaced, and a file the game does not have is added.

## Folder layouts

These layouts are accepted inside a mod folder (the top level of `mods/<mod>/`):

```text
mods/My Mod/
  mod.toml
  dvdroot_ps4/chr/c0000.chrbnd.dcx       # the game's tree
```

```text
mods/My Mod/
  mod.toml
  app0/dvdroot_ps4/chr/c0000.chrbnd.dcx  # an app0 wrapper
```

```text
mods/My Mod/
  mod.toml
  CUSA03173/dvdroot_ps4/...              # a serial wrapper (any CUSA… serial is accepted)
```

```text
mods/My Mod/
  mod.toml
  My Mod v1.2/dvdroot_ps4/...            # one extra folder around it (an unpacked archive)
```

```text
mods/My Mod/
  mod.toml
  chr/c0000.chrbnd.dcx                   # the game's folders directly: dvdroot_ps4 is implied
```

The game's folders recognized at the top of a bare layout are: `action`, `adhoc`, `chr`, `event`,
`facegen`, `font`, `map`, `menu`, `movie`, `msg`, `mtd`, `obj`, `other`, `param`, `paramdef`,
`parts`, `remo`, `script`, `sfx`, `shader`, `sound`. A mod may also contain only the SDK folders
`scripts/`, `shaders/`, `passes/`, `textures/` and no game files at all; that is a valid effect
mod ([Passes](passes.md), [Injections](injections.md), [Lua](lua.md), [Textures](textures.md)).

Files beside `dvdroot_ps4` (a README, screenshots, `mod.toml`, `mod.sig`) are metadata and are
not applied to the game. In a bare layout, root-level files are metadata too.

### Matching rules

- Paths are matched without case: `DVDROOT_PS4/Chr/C0000.chrbnd.dcx` replaces
  `dvdroot_ps4/chr/c0000.chrbnd.dcx`.
- One wrapper folder is unwrapped; two are not. A wrapper folder may contain README/images
  beside the game folder.
- Symbolic links anywhere inside a mod are refused (the whole mod is rejected).
- A replacement of `eboot.bin`, `sce_module` or `sce_sys` rejects the whole mod. Use `patches/`
  for executable code changes.
- ZIP and 7z files are not read from a mod folder. Extract them. A **package** is a ZIP/tar
  archive, but it is installed by `tools/mod-install.sh`, not read in place
  ([Packages](packages.md)).

## Files inside archives

A mod can replace one entry of a BND4 archive without shipping the whole archive. Put the
replacement in a folder named after the archive, including `.dcx`:

```text
mods/Better Menu/
  mod.toml
  dvdroot_ps4/
    msg/engus/menu.msgbnd.dcx/
      SP_メニューテキスト.fmg
```

The extracted spelling (the archive name without `.dcx`) works too:

```text
mods/Better Animations/
  mod.toml
  unpacked/
    chr/c0000.anibnd/
      tae/a00.tae
```

The path under the archive folder is matched without case against:

- the entry's full name inside the archive;
- any suffix after a folder separator;
- the entry's bare file name, when it is unique in the archive.

Use a longer path when a bare name is ambiguous. Only existing entries can be replaced; new
entries cannot be added this way. When both `archive.dcx/` and `archive/` provide the same inner
path, the `.dcx` spelling wins. For the same inner path, the later mod in the load order wins.

When the game opens the archive, bine reads the game's own file (or a whole-file replacement),
unpacks it if it is DCX, replaces the entries and packs the result again. The rebuilt archive is
cached under `<user>/modcache`; the cache name is a hash of the source, every replacement path
and content, and the compression level. Editing a replacement or the game's file makes a new
cache entry. Deleting the cache folder is safe.

Environment:

| Variable | Meaning |
|---|---|
| `BB_MOD_ARCHIVES=0` | turn the whole archive layer off (the game's own file is used) |
| `BB_MOD_CACHE_DIR` | move the cache folder |
| `BB_MOD_DCX_LEVEL=0..9` | zlib level of a rebuilt `.dcx` (default 6; 0 stores without compression) |

The archive layer supports BND4 inside DCX with the DFLT (zlib) method, which is what the retail
Bloodborne 1.09 data uses. Other DCX methods (KRAK/Oodle, ZSTD), BND3, and BND4 entries with
per-entry compression are not rebuilt: the reason is logged and the game's own file is used.
Limits: a rebuilt source archive up to 512 MiB, one replacement up to 256 MiB, up to 4096
replacement files. With no mod files inside archives this layer does no file I/O.

The log names what happened, for example:

```text
Mods: rebuilt dvdroot_ps4/chr/c0000.anibnd.dcx: 2 of 2 file(s) replaced (1234 -> 2345 bytes) -> <user>/modcache/...
Mods: dvdroot_ps4/chr/c0000.anibnd.dcx: BND3 is not rebuilt (the game's own file is used)
```

## HKS script functions

The game's `action/script/c0000.hks` in Bloodborne is compiled byte code. bine never edits it.
To replace single script functions you must supply a **plain-text** base file in one mod, then
put the functions in `<target>.override` (or `<target>.patch.hks`) files in other mods:

```text
mods/Night Movement/
  mod.toml
  dvdroot_ps4/action/script/c0000.hks          # the full plain-text base (once)

mods/My Hooks/
  mod.toml                                     # maybe priority = 10
  dvdroot_ps4/action/script/c0000.hks.override # one or more functions
```

An override file contains top-level definitions only:

```lua
function Act_Move(args)
    -- the replacement body
end
```

Nothing is executed by bine. A small lexer skips strings, `--` line comments and `--[[ ]]` block
comments, and counts nested `function` / `if` / `for` / `while` / `repeat ... until` blocks, so an
`end` inside a string or a comment does not end a function. Any other top-level statement is
rejected with its line number.

The last definition of a name in the base is the one the script engine uses and the one replaced;
a function the base does not have is appended. Overrides are applied in the mod load order
(`priority`, then `order`, then folder name). If two mods define the same function, the later one
wins and the conflict is reported:

```text
Mods: conflict: dvdroot_ps4/action/script/c0000.hks (function Act_Move): A -> B (winner B)
```

If several mods ship the whole file, the later one is the base and the full-file conflict is
reported as for any other path; the override files are merged into that base. Without a plain-text
base the overrides are not applied and the log says so.

The merged text is cached under `<user>/modcache`; its name is a hash of the final text. Editing
the base or an override makes a new entry. `BB_MOD_CACHE_DIR` moves the cache and
`BB_MOD_SCRIPTS=0` turns the merge off. In Bloodborne the game opens
`/app0/dvdroot_ps4/action/script/c0000.hks` as a loose file, so this layer replaces that file and
does not rebuild an archive. Overrides are scanned only for mods the runtime applies; loose mods
merged by the launcher before the game starts are not scanned for them.

## Diagnostics

- `BB_MOD_TRACE=1`: log the first reads of files that a mod actually replaced.
- `BB_FILE_TRACE=1`: log every guest path the game opens or checks.
- `conflicts.txt` in the mods folder: every path/function two applied mods shared, with the
  winner.
