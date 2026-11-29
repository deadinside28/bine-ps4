---
name: Bug report
about: Something crashes, renders incorrectly, or is much slower than it should be
title: ''
labels: bug
assignees: ''
---

> **Official builds only.** The first line of the log says either
> `bine <version> (<commit>) official build` or `bine <version> (<commit>) unofficial build
> (fork/self-built)`. Problems in an unofficial build are the fork author's to fix: report them
> there, not here. Before opening an issue, read [docs/KNOWN_ISSUES.md](../../docs/KNOWN_ISSUES.md).

## What happens

<!-- A short description and, if possible, a screenshot or a short video. -->

## What you expected

## Steps to reproduce

1.
2.
3.

<!-- Include the menu/level, the save or profile, and whether it also happens with mods off
     (BB_MODS_ENABLED=0) and with a clean cache. -->

## Build

- Build type (official or unofficial, copied from the first log line):
- bine version, commit and the full first log line:
- OS and version:
- CPU:
- GPU, driver and Vulkan version:
- Display resolution, window mode:
- Upscaler / frame generation:
- Relevant `BB_*` variables and `bbport.ini` values (remove account names, tokens and keys):
- Game and title id (for example Bloodborne CUSA03173 1.09):

## Logs (required)

<!-- An issue without the archive is usually closed as needs-logs. From a source checkout, run
     tools/collect-logs.sh; from the AppImage, run ./bine-x86_64.AppImage --collect-logs. Attach
     the .tar.gz it prints (its summary.txt has the build line); see SUPPORT.md for what it
     collects and where the logs are. For frame-time
     problems also start with BB_FRAME_STATS=1 and BB_SECTIONS=1 and keep the "Frame stats" /
     stage lines. Do not paste game files, keys, saves, the launcher's settings.json or a whole
     multi-megabyte log into the issue. -->

## Regression

- Last build or release where it worked:
- Does it reproduce with a correctness build (`BB_LTO=OFF BB_PGO=off`)?
- Does it reproduce with the default `bbport.ini` (back up yours first)?

## Additional context
