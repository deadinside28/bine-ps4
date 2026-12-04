#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass GCC the same source paths when generating and consuming a profile."""

import os
import subprocess
import sys


def relative_path(arg: str, base: str) -> str:
    prefix = next((flag for flag in ("-I", "-isystem", "-iquote") if arg.startswith(flag)), "")
    path = arg[len(prefix):]
    if path.startswith(base + os.sep):
        return prefix + os.path.relpath(path)
    return arg


if __name__ == "__main__":
    _, base, compiler, *arguments = sys.argv
    base = os.path.abspath(base)
    relative = [relative_path(arg, base) for arg in arguments]
    using_profile = any(arg.startswith("-fprofile-use=") for arg in arguments)
    if not using_profile or relative == arguments:
        os.execvp(compiler, [compiler, *relative])

    result = subprocess.run([compiler, *relative], stderr=subprocess.PIPE, check=False)
    # Older training builds used ccache, which sometimes passed absolute paths
    # through unchanged. Let GCC validate the profile with those paths as well.
    if result.returncode and b"error: source locations for function" in result.stderr:
        original = subprocess.run([compiler, *arguments], stderr=subprocess.PIPE, check=False)
        if original.returncode == 0:
            print(f"PGO: matched original compiler paths for {arguments[-1]}", file=sys.stderr)
            result = original
    sys.stderr.buffer.write(result.stderr)
    sys.exit(result.returncode)
