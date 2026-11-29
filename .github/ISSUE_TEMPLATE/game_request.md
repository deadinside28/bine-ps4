---
name: Game request
about: Ask for another PS4 game to run, or report how far it gets
title: ''
labels: enhancement
assignees: ''
---

> **Official builds only.** Check the first log line:
> `bine <version> (<commit>) official build` or `... unofficial build (fork/self-built)`.
> A request tested only on an unofficial build is not a supported report; reproduce it on an
> official build first. Read [docs/KNOWN_ISSUES.md](../../docs/KNOWN_ISSUES.md) and the games
> list in [games/](../../games) before opening this.
## Game

- Name and region:
- Title id and version (for example `CUSA03173` 1.09; the base game or an update):
- Does the game need the PS4 system software version or a specific SDK? (do not attach SDK files)
- Your dump is complete (eboot.bin, sce_module, sce_sys, the data files):

## Where it stops

<!-- The first screen, the main menu, a level, or a crash. A screenshot or a short video helps.
     Say whether the window opens, the runtime loads the eboot, or the process exits early. -->

## Logs (required)

<!-- Run tools/collect-logs.sh and attach the .tar.gz it prints. Include the report from
     tools/debug_attach.sh when the process stays alive (docs/DEBUGGING.md). Never attach game
     files, saves, keys or a whole multi-megabyte log. -->

## Hardware and settings

- Build type (official or unofficial, from the first log line):
- bine version and commit:
- OS, CPU, GPU, driver and Vulkan version:
- Resolution, upscaler and any non-default `BB_*` values:

## What would make this useful

<!-- Which path matters first: boot, menus, a playable level, rendering, audio? -->

## Additional context
