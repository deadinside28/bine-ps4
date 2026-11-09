# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The launcher's "Collect logs" button: runs tools/collect-logs.sh and finds the archive it made.

No GTK here, so the command line and the output parsing can be tested without a display.
"""
import os
from pathlib import Path

MARKER = "Log archive: "


def collect_script(port_dir):
    """tools/collect-logs.sh of the checkout or the package, or None."""
    script = Path(port_dir) / "tools" / "collect-logs.sh"
    return script if script.is_file() else None


def default_out_dir():
    """Where the archive goes: the player's home folder (the game's folder may be read-only)."""
    home = Path(os.environ.get("HOME") or Path.home())
    return home if home.is_dir() and os.access(home, os.W_OK) else Path.cwd()


def collect_command(port_dir, data_dir, out_dir=None):
    """The collector's argument list, or None without the script."""
    script = collect_script(port_dir)
    if script is None:
        return None
    return ["bash", str(script), "--data-dir", str(data_dir),
            "--out", str(out_dir if out_dir is not None else default_out_dir())]


def archive_from_output(text):
    """The path on the collector's last "Log archive: <path>" line, or None."""
    for line in reversed(text.splitlines()):
        if line.startswith(MARKER):
            path = line[len(MARKER):].strip()
            return path or None
    return None
