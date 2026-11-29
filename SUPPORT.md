# Support

This page is for players running bine (the port still uses the bbport names in logs and files).
It covers where to report a problem, what to attach, and what the project cannot support.

Before opening a report, read [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md). It lists confirmed
problems and the documented workarounds; several common failures already have an answer there.

## Where to go

- **Bugs, crashes, rendering errors, performance regressions:** use the **Issues** tab of the
  project tracker, `https://github.com/deadinside28/bloodborne_pc/issues`. Attach a log archive
  (see below); a report without logs usually cannot be diagnosed. The issue template is
  [.github/ISSUE_TEMPLATE/bug_report.md](.github/ISSUE_TEMPLATE/bug_report.md).
- **Questions, setup help, “is this expected?”, sharing a working configuration:** use the
  tracker's **Discussions** tab when it is enabled on the project page, or the project's Discord,
  `https://discord.gg/KYZRKk9CB`. The Discord is not the shadPS4 server.
- **Feature ideas:** open a feature request with the same template family; include the game,
  title id and the scene/workflow that needs it.

The tracker links above point to the project's current public home (the bbport repository from
which this build grew). If the build you received names a different tracker or Discord invite,
use that link instead.

## Official and unofficial builds

Every log starts with the build's identity:

```
bine 0.7 (9526773) official build
bine 0.7 (9526773) unofficial build (fork/self-built)
```

The short hash is the git commit of the build. Only a package made by the project's release
script is `official`: the release build sets `BINE_OFFICIAL_BUILD=1` and points
`BINE_SIGNING_KEY` at an Ed25519 private key that is not in the repository, and the script signs
the manifest (`build-id` next to `run.sh`). The collector puts that manifest in the archive as
`config/build-id`; `python3 scripts/build_identity.py verify build-id` checks it against the
public key inside it, and `--key <published key>` checks it against the project's published key.
A fork can sign with its own key; the signature proves which key signed the manifest, so pass the
project's published key to `verify --key` when the origin matters.

Reports from an unofficial build go to the fork's author: this tracker only supports official
builds. A missing or damaged signature is shown as an unofficial build, never as official.

## What to include in a bug report

| Item | Details |
|---|---|
| Log archive | From a source checkout, run `tools/collect-logs.sh`; from the AppImage, run `./bine-x86_64.AppImage --collect-logs`. Attach the `.tar.gz` it prints (see below). |
| bine version and commit | The first log line, for example `bine 0.7 (9526773) official build` or `bine 0.7 (9526773) unofficial build (fork/self-built)`, and the full commit from the archive summary. |
| Game and version | Bloodborne title id and version, for example `CUSA03173` 1.09; for other games the name and title id. |
| Hardware | CPU, GPU model, VRAM, and the driver/Vulkan version; the archive collects `vulkaninfo --summary` when available. |
| System | Distribution and version, kernel, desktop session (X11, Wayland or XWayland), and whether the AppImage or a source build is used. |
| Settings | Output resolution, upscaler/preset, frame cap, and any non-default `bbport.ini` or `BB_*` values. The archive includes `bbport.ini` with secrets redacted. |
| Mods and patches | Which mods/patches are enabled. Check whether the problem also happens with `BB_MODS_ENABLED=0` and with a default `bbport.ini` (back up yours first). |
| Reproduction | Menu/level, save or profile (do not attach the save itself), steps, expected result, actual result, and a screenshot or short video if the problem is visual. |
| Regression | The last build or release where it worked, and whether the same thing happens in a correctness build (`BB_LTO=OFF BB_PGO=off`). |
| Crash details | If the process stays alive with a debugger, attach the report from `tools/debug_attach.sh` (see [docs/DEBUGGING.md](docs/DEBUGGING.md)). |

For a frame-time or FPS problem, start with `BB_FRAME_STATS=1` and `BB_SECTIONS=1`, and say which
scene, save, resolution, upscaler, frame cap and flags were used. One run is not a measurement:
alternate the changed flag, keep the scene and flags fixed, and compare several pairs rather than
one run.

## Collect logs with one command

On Linux (including Steam Deck), from the source checkout:

```bash
tools/collect-logs.sh
```

The script prints the path of the archive, for example
`~/bine-support-20261107-164600-AbCdEf.tar.gz`. Attach that file to the issue. It does not
start the game.

The AppImage and folder package ship the collector. In a packaged build run
`./bine-x86_64.AppImage --collect-logs` (or `bine-collect-logs` inside the package); it writes the
same archive and sets the data directory itself (`~/.local/share/bine` by default). The launcher's
*Export log…* only saves the visible log window and is not a substitute for the archive.

Useful options:

```bash
tools/collect-logs.sh --data-dir /path/to/data     # when BB_DATA_DIR is not the checkout/package
tools/collect-logs.sh --out ~/Desktop              # where to put the archive
tools/collect-logs.sh --log-dir /path/to/logs      # add a directory with logs
tools/collect-logs.sh --max-logs 12                # keep more than the default 8 logs
```

If the launcher uses a custom mods folder, also set `BB_MODS_DIR` (and `BB_MODS_CONFIG` for a
non-standard `mods.json`) when running the collector, so the enabled-mod state is included.

The archive contains:

- `summary.txt` — the build line, bine version, git commit (when the checkout has `.git`), date,
  data directory, the log directories searched and the number of logs kept;
- `system/` — distribution, kernel, CPU, memory, GPU/PCI information, `vulkaninfo --summary` and
  `nvidia-smi` when those tools exist, and the display session type;
- `logs/` — the newest log files from `<data>/logs`, `<data>/out`, `logs/` and `out/` (a single
  file larger than 20 MiB keeps its last 20 MiB, with a note);
- `config/` — `bbport.ini`, `mods.json`, `mods.last`, `mods-enabled.toml`, `patches.json` and the
  signed `build-id` manifest when present, with account names, passwords, tokens and `extra_env`
  values redacted.

Personal home paths in the collected text files are replaced with `~`. Saves, the user data
directory, game files, launcher `settings.json` and shader caches are never collected.

### Where the logs are written

- **Linux from source:** `BB_SAVE_LOG=1 ./run.sh` writes `<data>/logs/<time>.log` plus
  `<time>.frames.csv` and `<time>.readbacks.csv`; the path is printed at start. The data directory
  is the checkout unless `BB_DATA_DIR` is set.
- **Launcher:** *Logs and diagnostics → Save the log and statistics to a file* turns
  `BB_SAVE_LOG` on. The Log page can copy or export the running log.
- **Windows:** every run writes `logs\<time>.log` next to `Bloodborne.exe`; attach the newest
  one. The package also has `logs\` after the first run.
- **Benchmark tools:** `tools/bench.sh NAME` writes `out/bench_NAME_<time>.log` and
  `out/bench_NAME_<time>.frames.csv`; these are picked up from `out/`.

If there is no log at all, run the game once with `BB_SAVE_LOG=1`, reproduce the problem, then run
the collector again. A log that ends abruptly is still useful: it shows the last completed step.

## Privacy and safety

- Do not attach the game dump, `eboot.bin`, keys, saves, `user/`, or the launcher's
  `settings.json`. The launcher settings file can contain the player's account and diagnostic data.
- The collector redacts common secret keys and replaces your home directory with `~`, but it
  cannot know about a secret you put into a custom `BB_*` variable. Review `summary.txt` and
  `config/` before posting.
- If a token or password was posted by accident, change/revoke it first; editing the post is not
  enough.
- Logs and issue reports are public. Do not include another person's data.

## What is not supported

- **Pirated or unlicensed copies.** Support assumes a dump made from your own copy. The project
  does not provide game files, keys, decryption tools or links to them.
- **Bloodborne versions other than 1.09.** The base 1.00 game crashes at start (guest offset
  `0x20348b8`); install the 1.09 update. All retail regions are accepted when the executable is
  1.09.
- **A modified `eboot.bin` with a baked-in 60 fps patch.** It crashes when the gestures menu
  opens. Use a clean 1.09 executable; the port has its own frame-rate handling.
- **Games not listed in [README.md](README.md).** Bloodborne is the main target; one secondary
  title and inFAMOUS Second Son also run but are not the main target. Other titles may run, but
  they are not supported.
- **Problems that only happen with mods or patches.** Reproduce with `BB_MODS_ENABLED=0` and a
  default `bbport.ini` first. Mods that change game data can break the game in ways the port
  cannot fix.
- **Hardware below the documented requirements.** A Vulkan 1.3 GPU and driver are required.
  FSR 4/4.1.1 has additional shader requirements; unsupported choices fall back to FSR 3.1.
- **Online account, server or ban disputes.** bine ships no online module and plays offline only,
  so the project cannot help with accounts, server policy or bans.

## What to expect

Reports with a complete archive and a reproducible scene are acted on first. “It crashes” without
a log, title id, version or steps cannot be reproduced. If a report needs more data, a maintainer
adds the `needs-logs` label and says what is missing.

The issue labels are defined in [.github/labels.yml](.github/labels.yml): `needs-logs`, `nvidia`,
`amd`, `intel`, `deck`, `mods`, `good first issue` and `regression`.
