#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# bine: games/shot.sh <game> OUT.png: the game's next presented frame as a PNG (no screen capture).
# KIND=final: the frame after upscaling and post processing.
set -u
data=$(cd -- "$(dirname -- "$0")" && pwd)/${1:?usage: games/shot.sh <game> OUT.png}/data
out=${2:?usage: games/shot.sh <game> OUT.png}
kind=${KIND:-present}
mkdir -p "$data/present"
before=$(ls "$data/present" | wc -l)
touch "$data/${kind}_trigger"
for _ in $(seq 1 50); do
    sleep 0.1
    [[ $(ls "$data/present" | wc -l) -gt $before ]] && break
done
sleep 0.3
raw=$(ls -t "$data"/present/*_${kind}_*.raw 2>/dev/null | head -1)
[[ -n $raw ]] || { echo "no frame"; exit 1; }
size=$(basename "$raw" | sed -E "s/.*_${kind}_([0-9]+x[0-9]+)_.*/\\1/")
fmt=$(basename "$raw" | sed -E 's/.*_(rgba|bgra)\.raw/\1/')
magick -size "$size" -depth 8 "$fmt:$raw" -alpha off "$out" && rm -f "$raw" && echo "$out ($size)"
