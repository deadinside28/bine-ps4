# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The launcher's "Collect logs" button: the command it runs and the archive it reports."""
from paths import ROOT
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(ROOT / "launcher"))
import bbport_launcher_support as support  # noqa: E402


class CollectCommand(unittest.TestCase):
    def test_checkout_has_the_script(self):
        command = support.collect_command(ROOT, ROOT / "data", "/tmp/out")
        self.assertEqual(command[0], "bash")
        self.assertTrue(command[1].endswith("tools/collect-logs.sh"))
        self.assertEqual(command[2:], ["--data-dir", str(ROOT / "data"), "--out", "/tmp/out"])

    def test_no_script_no_command(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertIsNone(support.collect_command(empty, empty))

    def test_archive_is_the_last_marker_line(self):
        text = "collect-logs: note\nLog archive: /old/a.tar.gz\nmore\nLog archive: /home/u/bine-support-1.tar.gz\n"
        self.assertEqual(support.archive_from_output(text), "/home/u/bine-support-1.tar.gz")
        self.assertIsNone(support.archive_from_output("collect-logs: no logs\n"))
        self.assertIsNone(support.archive_from_output("Log archive: \n"))

    def test_real_collector_reports_a_readable_archive(self):
        # The same command the launcher spawns, on an empty data folder, without hardware probes.
        with tempfile.TemporaryDirectory() as work:
            data, out = Path(work) / "data", Path(work) / "out"
            data.mkdir()
            command = support.collect_command(ROOT, data, out) + ["--no-hardware"]
            done = subprocess.run(command, capture_output=True, text=True, timeout=120,
                                  env={**os.environ, "TMPDIR": work})
            self.assertEqual(done.returncode, 0, done.stderr)
            archive = support.archive_from_output(done.stdout)
            self.assertIsNotNone(archive, done.stdout)
            self.assertTrue(Path(archive).is_file())
            self.assertEqual(Path(archive).parent, out)
            self.assertTrue(stat.S_IMODE(Path(archive).stat().st_mode) & stat.S_IRUSR)


if __name__ == "__main__":
    unittest.main()
