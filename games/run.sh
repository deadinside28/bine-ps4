#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# bine: runs a game other than Bloodborne (Bloodborne: ../run.sh).
#   games/run.sh <game> [bb-probe arguments]
# <game> is a folder here with game.env (the title id, the game's settings). Per game, kept out of git:
#   games/<game>/data/user  - saves, caches, logs (addcont/<title id> may link the DLC folder)
#   games/<game>/data/out   - the prepared image (boot-linked.bin, content.bin, patches.bin)
# The game's folder (eboot.bin, sce_module): BB_GAME_DIR, else ../game_files/<title id> beside bine.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$here")
name=${1:?usage: games/run.sh <game> [bb-probe arguments]}; shift
profile=$here/$name
[[ -f $profile/game.env ]] || { echo "No games/$name/game.env" >&2; exit 1; }
# shellcheck source=/dev/null
source "$profile/game.env" # TITLE_ID and the game's BB_* settings
# Writable data: next to the profile, or BB_GAMES_DATA/<game> (the AppImage's profiles are read-only).
data=${BB_GAMES_DATA:+$BB_GAMES_DATA/$name}
data=${data:-$profile/data}
out=$data/out
user=$data/user
game=${BB_GAME_DIR:-$root/../game_files/$TITLE_ID}
[[ -f $game/eboot.bin ]] || { echo "No eboot.bin in $game (set BB_GAME_DIR)." >&2; exit 1; }
mkdir -p "$out" "$user"
[[ -f $data/bbport.ini || ! -f $profile/bbport.ini ]] || cp "$profile/bbport.ini" "$data/bbport.ini"
if [[ -z ${PYTHON:-} ]]; then
    PYTHON=$(command -v python3 || true)
    for candidate in /nix/store/*-python3-*/bin/python3; do
        [[ -n $PYTHON ]] && break
        [[ -x $candidate ]] && PYTHON=$candidate
    done
fi
[[ -n ${PYTHON:-} ]] || { echo 'Install Python 3 or set PYTHON.' >&2; exit 1; }
cd "$root"
# The game check (scripts/game_check.py) knows Bloodborne only.
export BB_SKIP_GAME_CHECK=1
"$PYTHON" scripts/prepare.py "$game" --out "$out"
"$PYTHON" scripts/link_libc.py "$game" --out "$out"
"$PYTHON" scripts/link_modules.py "$game" --out "$out"
"$PYTHON" scripts/content_profile.py "$game" --out "$out" --sku "${BB_CONTENT_SKU:-full}"
# The game's own patches (games/<game>/patches.xml, shadPS4 format, APP_VER in game.env); without
# one an empty list (patches/Bloodborne.xml is Bloodborne's).
if [[ -f $profile/patches.xml ]]; then
    "$PYTHON" scripts/patches.py --out "$out" --game-xml "$profile/patches.xml" --app-version "${APP_VER:-01.00}"
else
    printf 'BBPATCH2\0\0\x40\0\0\0\0\0\0\0\0\0\0\0\0\0' > "$out/patches.bin"
fi
export BB_USER_DIR=$user BB_GPU_USER_DIR=$user BB_CONFIG=$data/bbport.ini
# The game's shader recipes (bb-probe --export-shader-recipes from a played cache): its shaders and
# pipelines prepared in the background at start, before the game needs them.
if [[ -z ${BB_SHADER_RECIPES+set} && -f $profile/shader_recipes.bin ]]; then
    export BB_SHADER_RECIPES=$profile/shader_recipes.bin BB_SHADER_GAME_DIR=$(realpath "$game")
fi
export BB_PAD_FILE=${BB_PAD_FILE:-$data/pad} BB_DUMP_DIR=${BB_DUMP_DIR:-$data/present}
# games/shot.sh and games/pad.sh drive these (frames without a screen capture, scripted input).
export BB_PRESENT_DUMP_TRIGGER=$data/present_trigger BB_FINAL_DUMP_TRIGGER=$data/final_trigger
export BB_TOGGLE_FILE=${BB_TOGGLE_FILE:-$data/toggles}
# Bloodborne's frame-rate hooks patch its code: other games run at their own rate (BB_FLIP_RATE in
# game.env lifts a flip-rate cap instead) and without the Bloodborne menu.
export BB_FPS=30 BB_GAME_MENU=0 BB_FRAME_STATS=${BB_FRAME_STATS:-1}
if [[ -z ${BB_PROBE:-} ]]; then
    BB_PROBE=out/bb-probe
    [[ -n ${BB_PREBUILT:-} ]] && BB_PROBE=bin/bb-probe # the package's copy
fi
# output_res=auto (or none): the monitor's resolution, as run.sh finds it (BB_DISPLAY picks one).
output_setting=auto
if [[ -f $BB_CONFIG ]]; then
    while IFS= read -r line || [[ -n $line ]]; do
        [[ $line =~ ^output_res=(.*)$ ]] && output_setting=${BASH_REMATCH[1]}
    done < "$BB_CONFIG"
fi
if [[ $output_setting == auto && -z ${BB_MONITOR_SIZE:-} ]]; then
    number=0
    while IFS=$'\t' read -r name size primary; do
        number=$((number + 1))
        if [[ -n ${BB_DISPLAY:-} ]]; then
            [[ $name == "$BB_DISPLAY" || $number == "$BB_DISPLAY" ]] && BB_MONITOR_SIZE=$size
        elif [[ $primary == 1 ]]; then
            BB_MONITOR_SIZE=$size
        fi
    done < <("$(dirname -- "$BB_PROBE")/bb-gpu-capabilities" --displays 2> /dev/null)
    [[ ${BB_MONITOR_SIZE:-} =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] && export BB_MONITOR_SIZE &&
        echo "Output: the monitor's resolution, ${BB_MONITOR_SIZE} (output_res=auto)"
fi
exec "$BB_PROBE" "$out/boot-linked.bin" --content-profile "$out/content.bin" \
    --patches "$out/patches.bin" --app0 "$game" --user "$user" --timeout "${BB_TIMEOUT:-0}" "$@"
