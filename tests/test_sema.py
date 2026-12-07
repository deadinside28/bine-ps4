# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
from paths import ROOT
import os
import subprocess
import unittest

EXE=ROOT/'out/sema-test'

@unittest.skipUnless(EXE.exists(),'run bash build.sh --test first')
class SemaphoreTests(unittest.TestCase):
    def run_case(self,*args,fast_sync=None):
        env=os.environ.copy()
        if fast_sync is not None:
            env['BB_RUNTIME_FAST_SYNC']=str(fast_sync)
        return subprocess.run([str(EXE.resolve()),*args],capture_output=True,text=True,timeout=20,env=env)

    def test_counts_errors_timeout_and_stale_ids(self):
        for mode in (1, 0):
            r=self.run_case(fast_sync=mode)
            self.assertEqual(r.returncode,0,f'mode={mode}: {r.stdout+r.stderr}')

    def test_fifo_wakeup_and_token_reservation(self):
        for mode in (1, 0):
            r=self.run_case('--concurrency',fast_sync=mode)
            self.assertEqual(r.returncode,0,f'mode={mode}: {r.stdout+r.stderr}')

    def test_cancel_and_delete_wake_all_waiters(self):
        for mode in (1, 0):
            r=self.run_case('--cancel-delete',fast_sync=mode)
            self.assertEqual(r.returncode,0,f'mode={mode}: {r.stdout+r.stderr}')

    def test_priority_wait_blocks_until_signal(self):
        for mode in (1, 0):
            r=self.run_case('--priority',fast_sync=mode)
            self.assertEqual(r.returncode,0,f'mode={mode}: {r.stdout+r.stderr}')

    def test_multithreaded_stress_delete_race_and_overflow(self):
        for mode in (1, 0):
            r=self.run_case('--stress',fast_sync=mode)
            self.assertEqual(r.returncode,0,f'mode={mode}: {r.stdout+r.stderr}')
