#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Install a bine mod package (docs/MODDING.md, "Mod packages"): tools/mod-install.sh pkg.zip
# --mods-dir <user>/mods. --check validates only; --require-signed demands a valid mod.sig.
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
exec python3 "$here/scripts/mod_install.py" "$@"
