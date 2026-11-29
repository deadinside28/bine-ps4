# Packages and signatures

A package is one ZIP or tar archive, or a folder, with `mod.toml` at its root. The installer
validates it and writes it to `<mods>/<id>/`, the layout the runtime already reads. A package
manifest is stricter than a loose folder mod: `id`, `name`, `version` (semver) and `api` are
required.

```text
someone.cinematic-1.0.0.zip
  mod.toml
  mod.sig            # optional
  passes/cinematic.frag
```

```toml
id = "someone.cinematic"
name = "Cinematic"
version = "1.0.0"
authors = ["someone"]
license = "MIT"
api = 1
games = ["CUSA03173"]
requires = ["someone.base >= 1.0.0"]
conflicts = ["other.old-menu"]
description = "Soft vignette and grain."
```

## Installing

```sh
tools/mod-install.sh someone.cinematic-1.0.0.zip --mods-dir ~/.local/share/bine/mods
tools/mod-install.sh package.zip --check          # validate, write nothing
tools/mod-install.sh package.zip --force          # replace an installed id
tools/mod-install.sh package.zip --require-signed # require a valid mod.sig
```

- `--mods-dir` defaults to `BB_MODS_DIR`, then `BB_USER_DIR/mods`, then `user/mods`.
- The installer extracts into a temporary folder, checks the manifest, the API range and the
  paths, then swaps the result in. A crash between the two renames can leave the old copy as a
  hidden `.<id>.old-<pid>` folder, never a half-written mod.
- Files are written `0644`.
- After installing it warns about `requires` / `conflicts` it can see in the mods folder; the
  runtime is the authority at load time.
- The script is `scripts/mod_install.py`, standard library only, and needs Python 3.11+.

## Validation rules

| Rule | Value |
|---|---|
| `id` | 1–96 characters: letters, digits, `.`, `_`, `-`; starts with a letter or digit. |
| Reserved ids | a package id may not be `enabled.toml`, `conflicts.txt`, `lua.log` or `mods.json`; those are files the runtime/launcher writes. |
| `version` | semver: `MAJOR.MINOR.PATCH`, optional `-pre` and `+build`. |
| `api` | an integer inside the build's supported range (today `1..1`). |
| `games` entries | 1–24 characters of letters, digits, `.`, `_`, `-`. |
| Arrays | at most 8 entries for `authors`, `games`, `requires` and `conflicts`. |
| Paths | relative POSIX paths; no absolute path, `..`, drive letter, backslash or symbolic link. `eboot.bin`, `sce_module` and `sce_sys` are refused. |
| Limits | 20000 files, 2 GiB per file, 4 GiB total. |
| Archives | ZIP and tar (including `.tar.gz`); a `.7z` must be extracted by hand. |
| Manifest syntax | the runtime's subset ([Manifest](manifest.md)); single quotes, `\u` escapes and `0x` integers are refused. |

Two enabled mods with the same `id` are refused by the runtime; the first in load order is
applied. A missing, disabled or too-old dependency, or an enabled conflict, skips only the mod
that declares it. The game and the other mods keep loading.

## Dependencies and conflicts

Each entry is one line in the array:

```toml
requires = ["someone.base >= 1.0.0", "someone.assets"]
conflicts = ["other.old-menu < 2.0"]
```

Accepted spellings: `"id"`, `"id >= 1.2.0"`, `"id > 1.2"`, `"id <= 1.2.0"`, `"id < 2.0"`,
`"id 1.2.0"` (exact). Versions are compared as 1–3 numeric components; a pre-release sorts before
its release. A dependency must be installed **and enabled**, and its version must satisfy the
requirement; a skipped mod cannot satisfy either a dependency or a conflict.

The runtime recomputes these verdicts when the Mods page changes the enabled set, so turning a
dependency on can enable its dependents without a restart. Mod files, passes, injections and
textures are read later, but the relationship checks are live.

## Signature (`mod.sig`)

`mod.sig` is JSON at the package root:

```json
{
  "format": 1,
  "algorithm": "ed25519",
  "public_key": "base64 of 32 bytes",
  "signature": "base64 of 64 bytes",
  "manifest_sha256": "hex sha256 of mod.toml",
  "files": {
    "passes/cinematic.frag": "hex sha256"
  }
}
```

The signature covers these bytes:

```text
bine-mod-signature-v1\n
<manifest_sha256>\n
<path>\0<sha256>\n      (each file, sorted by path)
```

`mod.sig` itself is not signed and must not appear in `files`. The file list must match the
package exactly: every file except the root `mod.sig` is listed, and no extra path is. The
installer verifies the manifest hash, every file hash and the Ed25519 signature with a small RFC
8032 implementation (no new dependency). Any Ed25519 tool can produce it; the `signature_message`
in `scripts/mod_install.py` is the exact input.

The runtime itself only checks that `mod.sig` exists when `BB_MOD_REQUIRE_SIGNED=1`; full
verification belongs to the installer (and to a future store). A loose mod folder without
`mod.sig` is refused by that variable when the runtime loads it itself. Folders that `run.sh` or
`run.py` already merged as legacy mods are only listed, so they are not checked twice.

This is an integrity check, not an identity check: the key travels inside `mod.sig`, so any
package can be signed with its own key, and an attacker who can rewrite the package can replace
both the files and the signature. It catches corrupted or edited downloads, not a hostile author.
A trusted-key list (a store or a pinned release key) is planned; `--require-signed` and
`BB_MOD_REQUIRE_SIGNED` are named for the file, not for a verified author.

## API versioning

`api` is the version of the mods API the package is written against. A newer build accepts older
packages; a package that asks for a newer API is refused with a readable error and the game still
starts. The full rule is on [Manifest](manifest.md#api-versioning).

## Ready example

[`examples/mods/05-package-signed`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/05-package-signed) is a small signed
package (a Lua script that writes one line at load). Its `mod.sig` was made with an example key
that is not a secret and is not trusted by anyone; it exists to show the format and to exercise
`--require-signed`:

```sh
tools/mod-install.sh examples/mods/05-package-signed --check
tools/mod-install.sh examples/mods/05-package-signed --check --require-signed
```

To sign your own package, compute the hashes and the message above with any Ed25519 library and
write the same JSON. Omitting `mod.sig` is fine for a normal mod; the signature matters only when
a distribution channel requires it.
