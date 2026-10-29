#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# bine: games/pad.sh <game> "<tokens>" [seconds]: holds pad tokens (BB_PAD_FILE: cross, r2, lx=0..255,
# ...) for that long (default 0.3 s), then releases everything.
set -u
f=$(cd -- "$(dirname -- "$0")" && pwd)/${1:?usage: games/pad.sh <game> "<tokens>" [seconds]}/data/pad
echo "${2:-}" > "$f"; sleep "${3:-0.3}"; : > "$f"
