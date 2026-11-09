#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# Builds dist/bine-<version>-linux-x86_64.tar.zst: the AppImage's content as a folder
# (run packaging/appimage.sh first), for players who want the files open:
#   bine.sh               opens the launcher (arguments go through: --play starts the game)
#   app/                  the AppImage unpacked (its AppRun mounts the bundled /nix/store); the
#                         support collector (tools/collect-logs.sh) and the bine-sdk headers
#                         (include/bine/*.h) are inside it, under nix/store/*/share/bine/
# Data (saves, settings, the shader cache) stay in ~/.local/share/bine, as with the AppImage.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
appimage=dist/bine-x86_64.AppImage
[[ -f $appimage ]] || { echo "Build the AppImage first: bash packaging/appimage.sh" >&2; exit 1; }
version=$(tr -d '[:space:]' < VERSION)
name=bine-$version-linux-x86_64
work=$(mktemp -d)
trap 'chmod -R u+w "$work" 2>/dev/null; rm -rf "$work"' EXIT
(cd "$work" && "$OLDPWD/$appimage" --appimage-extract > /dev/null)
folder=$work/$name
mv "$work/squashfs-root" "$folder/app"
cat > "$folder/bine.sh" <<'SH'
#!/bin/sh
# bine: opens the launcher; "bine.sh --play" starts the game with its settings.
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec "$here/app/AppRun" "$@"
SH
chmod 755 "$folder/bine.sh"
cat > "$folder/README.txt" <<'TXT'
bine for Linux, as a folder

You need your own dump of the game and a GPU with Vulkan 1.3. No game files are included.

1. Unpack this archive anywhere: tar -xf bine-*-linux-x86_64.tar.zst
2. Start bine.sh (double-click it, or ./bine.sh in a terminal), choose the game folder (the one
   with eboot.bin), press Play. ./bine.sh --play starts the game at once.
3. In Bloodborne: Insert (or L3+R3) opens the port's settings menu.

Saves, settings and the shader cache are in ~/.local/share/bine (the same as the AppImage's).
Other games: ./bine.sh --game <name> (the profiles are in the package).

Support: run ./bine.sh --collect-logs, review the archive, and attach it to an issue. It leaves
out saves, game files, the user folder and shader caches; home paths and common secret keys are
redacted.

Developers: the bine-sdk headers (<bine/sdk.h>) are in app/nix/store/*/share/bine/include; see
docs/DEV_SDK.md in the source tree.
TXT
mkdir -p dist
rm -f "dist/$name.tar.zst"
tar -C "$work" -I 'zstd -19 -T0' -cf "dist/$name.tar.zst" "$name"
ls -lh "dist/$name.tar.zst"
