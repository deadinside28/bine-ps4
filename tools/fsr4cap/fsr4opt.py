#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
# bbport: bit-exact SPIR-V rewrites of the extracted FSR 4 assets.
#
# The rewrite scripts themselves are from zgauthier2000/fsr4-shader-performance-overrides
# (https://github.com/zgauthier2000/fsr4-shader-performance-overrides), GPL-2.0-or-later; see
# NOTICE. They work on spirv-dis text and either rewrite the structure they know or exit with an
# error. A failed or inapplicable pass keeps the previous text, so extraction never fails because
# a DLL build has another shader: the asset keeps AMD's code.
#
# BB_FSR4CAP_OPT=0 turns every rewrite off (the assets then match the captures exactly).
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = getattr(sys, 'frozen', False)
# bbport-run.exe (Windows, PyInstaller) runs the package's Python scripts: --run-script.
PYTHON = [sys.executable] + (['--run-script'] if FROZEN else [])


def enabled():
    value = os.environ.get('BB_FSR4CAP_OPT')
    return not value or value[0] != '0'


def _script(name):
    return os.path.join(HERE, name)


def _last_line(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ''


def run(name, text, args=()):
    """Runs one rewrite script on SPIR-V assembly; (output, None) or (None, why it was kept)."""
    result = subprocess.run([*PYTHON, _script(name), *args], input=text, capture_output=True,
                            text=True)
    if result.returncode != 0:
        return None, f'{name}: {_last_line(result.stderr) or "exit " + str(result.returncode)}'
    if not result.stdout.strip():
        return None, f'{name}: no output'
    return result.stdout, None


def _apply_steps(text, steps, log):
    for name, args in steps:
        out, error = run(name, text, args)
        if out is None:
            if log:
                log(error)
            continue
        text = out
    return text


def _postpass_sharetaps(text, log):
    """postpass_sharetaps.py reads two file names (it inserts code in place of definitions and
    writes the module to the second); on a structure it does not know, the LDS version stays."""
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, 'in.spvasm')
        target = os.path.join(tmp, 'out.spvasm')
        with open(source, 'w', encoding='utf-8') as f:
            f.write(text)
        result = subprocess.run([*PYTHON, _script('postpass_sharetaps.py'), source, target],
                                capture_output=True, text=True)
        if result.returncode != 0 or not os.path.exists(target):
            if log:
                log(f'postpass_sharetaps.py: '
                    f'{_last_line(result.stderr) or "exit " + str(result.returncode)}')
            return text
        with open(target, encoding='utf-8') as f:
            return f.read()


def apply(name, text, log=None):
    """The rewrites for one pass in spirv-dis text; `name` is the asset name (prepass, postpass,
    pass1 ... pass12). Returns `text` unchanged where no rewrite applies."""
    if name == 'prepass':
        return _apply_steps(text, [('prepass_route.py', ())], log)
    if name == 'postpass':
        text = _apply_steps(text, [('postpass_lds.py', ())], log)
        return _postpass_sharetaps(text, log)
    if name.startswith('pass') and name[4:].isdigit():
        steps = []
        if name == 'pass11':
            # The z coordinate is always 0 (the DLL dispatches z=1): constant, so the loops unroll.
            steps += [('zconst.py', ()), ('pass11_stores.py', ())]
        steps += [('model_clamp.py', ()), ('model_tail.py', ())]
        return _apply_steps(text, steps, log)
    return text
