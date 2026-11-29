---
name: Mod / SDK question
about: Ask about mod packages, the mod SDK, patches or texture replacement
title: ''
labels: mods
assignees: ''
---

> **Official builds only.** The first log line says `bine <version> (<commit>) official build` or
> `... unofficial build (fork/self-built)`. For an unofficial build ask its author; the mod SDK
> here is supported on official builds. Read the [mod SDK documentation](https://github.com/deadinside28/bine-sdk/blob/main/docs/MODDING.md) and the
> [examples](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods) of bine-sdk first. Do not attach game files, the leaked SDK,
> keys or saves.

## What you are trying to do

<!-- A texture pack, a game patch, a Lua mod, a package the launcher installs, or an API call. -->

## What happens

<!-- The error text, the log line, or a screenshot. Say whether the mod is enabled in the launcher
     and whether it also fails with only that mod installed. -->

## Package or code

- Mod id, version and format (`mod.toml` and, if signed, `mod.sig`):
- Does tools/mod-install.sh --check accept it? Paste its message:
- The SDK API version the mod declares:

## Build and game

- Build type (official or unofficial, from the first log line):
- bine version and commit:
- Game and title id:
- Mods and patches enabled (`mods.json`, `enabled.toml`; remove account names and secrets):

## Logs

<!-- Run tools/collect-logs.sh and attach the .tar.gz it prints. It includes mods.json,
     enabled.toml and patches.json; it never copies mod content, saves or game files.
     For a runtime error, also keep the "mod" lines of the log. -->

## Additional context
