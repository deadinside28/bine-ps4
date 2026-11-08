#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The build's identity: its version, git commit and whether it is an official, signed build.

Every log starts with the line this file makes:

    bine 0.7 (9526773) official build
    bine 0.7 (9526773) unofficial build (fork/self-built)

A release script makes an official identity only with BINE_OFFICIAL_BUILD=1 and a private
Ed25519 key (BINE_SIGNING_KEY, never in the repository).  The key signs the manifest lines; the
log line is printed from the signed file, and `verify` checks it against the public key in that
file or a separately published one.  A build without them is unofficial.

    python3 scripts/build_identity.py create --root . --out out/build-id
    python3 scripts/build_identity.py line --root .
    python3 scripts/build_identity.py verify out/build-id [--key build-id.pub]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
from pathlib import Path
import subprocess
import sys

FORMAT = 1
FORMAT_LINE = f'bine-build-id {FORMAT}'
OFFICIAL = 'official build'
UNOFFICIAL = 'unofficial build (fork/self-built)'
IDENTITY_FILES = ('build-id', 'out/build-id')


class BuildIdentityError(Exception):
    pass


# --- Ed25519 (RFC 8032) -------------------------------------------------------------------------
# The build identity needs both halves: the release script signs, the launcher verifies.  Kept
# here so the tool has no dependency outside the standard library; tests pin it to OpenSSL.

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _inv(x: int) -> int:
    return pow(x, _P - 2, _P)


def _xrecover(y: int):
    xx = (y * y - 1) * _inv(_D * y * y + 1) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P:
        x = x * _I % _P
    if (x * x - xx) % _P:
        return None
    if x % 2:
        x = _P - x
    return x


_BY = 4 * _inv(5) % _P
_BX = _xrecover(_BY)
_B = (_BX, _BY)


def _edwards_add(p, q):
    x1, y1 = p
    x2, y2 = q
    denom = _D * x1 * x2 * y1 * y2 % _P
    return ((x1 * y2 + x2 * y1) * _inv(1 + denom) % _P,
            (y1 * y2 + x1 * x2) * _inv(1 - denom) % _P)


def _scalarmult(p, e: int):
    if e == 0:
        return (0, 1)
    q = _scalarmult(p, e // 2)
    q = _edwards_add(q, q)
    return _edwards_add(q, p) if e & 1 else q


def _decode_point(encoded: bytes):
    if len(encoded) != 32:
        return None
    value = int.from_bytes(encoded, 'little')
    sign = value >> 255
    y = value & ((1 << 255) - 1)
    if y >= _P:
        return None
    x = _xrecover(y)
    if x is None:
        return None
    if (x & 1) != sign:
        x = _P - x
    return (x, y)


def _encode_point(point) -> bytes:
    x, y = point
    return (y | ((x & 1) << 255)).to_bytes(32, 'little')


def _expand_seed(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise BuildIdentityError('an Ed25519 private key is 32 bytes')
    digest = hashlib.sha512(seed).digest()
    scalar = int.from_bytes(digest[:32], 'little')
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    return scalar, digest[32:]


def public_key(seed: bytes) -> bytes:
    scalar, _ = _expand_seed(seed)
    return _encode_point(_scalarmult(_B, scalar))


def sign(seed: bytes, message: bytes) -> bytes:
    scalar, prefix = _expand_seed(seed)
    public = _encode_point(_scalarmult(_B, scalar))
    nonce = int.from_bytes(hashlib.sha512(prefix + message).digest(), 'little') % _L
    r = _encode_point(_scalarmult(_B, nonce))
    challenge = int.from_bytes(hashlib.sha512(r + public + message).digest(), 'little') % _L
    s = (nonce + challenge * scalar) % _L
    return r + s.to_bytes(32, 'little')


def verify(public: bytes, message: bytes, signature: bytes) -> bool:
    """True when `signature` is a valid Ed25519 signature of `message` by `public`."""
    if len(public) != 32 or len(signature) != 64:
        return False
    a = _decode_point(public)
    r = _decode_point(signature[:32])
    if a is None or r is None:
        return False
    s = int.from_bytes(signature[32:], 'little')
    if s >= _L:
        return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public + message).digest(),
                       'little') % _L
    return _encode_point(_scalarmult(_B, s)) == _encode_point(_edwards_add(r, _scalarmult(a, h)))


# --- identity -----------------------------------------------------------------------------------

class Identity:
    """A parsed build-id file: its log line, manifests fields and (for official) the signature."""

    def __init__(self, line: str, version: str, commit: str, tree: str, mode: str,
                 public: bytes | None, signature: bytes | None, signed: bytes):
        self.line = line
        self.version = version
        self.commit = commit
        self.tree = tree
        self.mode = mode
        self.public = public
        self.signature = signature
        self.signed = signed


def _short_commit(commit: str) -> str:
    if commit in ('', 'unknown'):
        return 'unknown'
    return commit[:7]


def _known_commit(commit: str) -> bool:
    """True when the logged short hash is a commit, not the "unknown" placeholder."""
    return _short_commit(commit) != 'unknown'


def log_line(version: str, commit: str, tree: str, mode: str) -> str:
    """The first log line; mode is 'official' or 'unofficial'."""
    short = _short_commit(commit)
    if tree == 'dirty' and short != 'unknown':
        short += '-dirty'
    return f'bine {version} ({short}) {OFFICIAL if mode == "official" else UNOFFICIAL}'


def _manifest(version: str, commit: str, tree: str, mode: str) -> list[str]:
    return [log_line(version, commit, tree, mode), FORMAT_LINE, f'version {version}',
            f'commit {commit}', f'tree {tree}', f'mode {mode}']


def create_text(*, version: str, commit: str, tree: str, official: bool,
                seed: bytes | None = None) -> str:
    """The build-id file's text.  Official adds the public key and a signature over the manifest."""
    if not version or not commit or tree not in ('clean', 'dirty', 'unknown'):
        raise BuildIdentityError('version, commit and a clean/dirty/unknown tree are required')
    mode = 'official' if official else 'unofficial'
    lines = _manifest(version, commit, tree, mode)
    if official:
        if seed is None:
            raise BuildIdentityError('an official build needs the Ed25519 private key')
        if not _known_commit(commit):
            raise BuildIdentityError('an official build needs the git commit (or BINE_BUILD_COMMIT)')
        public = public_key(seed)
        lines.append(f'public-key {base64.b64encode(public).decode("ascii")}')
        message = ('\n'.join(lines) + '\n').encode()
        signature = sign(seed, message)
        if not verify(public, message, signature):
            raise BuildIdentityError('the signature does not verify')
        lines.append(f'signature {base64.b64encode(signature).decode("ascii")}')
    return '\n'.join(lines) + '\n'


def parse(text: str) -> Identity:
    lines = text.splitlines()
    if not lines or not lines[0].startswith('bine '):
        raise BuildIdentityError('not a build-id: the first line is not the build line')
    fields: dict[str, str] = {}
    public = signature = None
    signed_count = 0
    for number, line in enumerate(lines[1:], start=2):
        key, sep, value = line.partition(' ')
        if not sep or not key or not value:
            raise BuildIdentityError(f'build-id line {number} is not "key value"')
        if key == 'public-key':
            public = base64.b64decode(value, validate=True)
            signed_count = number
        elif key == 'signature':
            signature = base64.b64decode(value, validate=True)
        elif key in fields:
            raise BuildIdentityError(f'build-id: repeated "{key}"')
        else:
            fields[key] = value
    if fields.pop('bine-build-id', None) != '1':
        raise BuildIdentityError('build-id: unknown format')
    for key in ('version', 'commit', 'tree', 'mode'):
        if not fields.get(key):
            raise BuildIdentityError(f'build-id: "{key}" is missing')
    if fields['mode'] not in ('official', 'unofficial'):
        raise BuildIdentityError('build-id: mode is neither official nor unofficial')
    if fields['mode'] == 'official' and (public is None or signature is None):
        raise BuildIdentityError('build-id: an official build has no signature')
    # A release script refuses this (create_text); a hand-made or old manifest must not print an
    # official line without a commit either.  resolve_line() then falls back to the checkout.
    if fields['mode'] == 'official' and not _known_commit(fields['commit']):
        raise BuildIdentityError('build-id: an official build has no known commit')
    # The first line is what every log shows: it must describe exactly these fields, so that
    # editing "mode" or the line itself cannot turn an unsigned file into an official one.
    if lines[0] != log_line(fields['version'], fields['commit'], fields['tree'], fields['mode']):
        raise BuildIdentityError('build-id: the build line does not match the manifest')
    signed = ('\n'.join(lines[:signed_count]) + '\n').encode() if signed_count else b''
    return Identity(lines[0], fields['version'], fields['commit'], fields['tree'],
                    fields['mode'], public, signature, signed)


def verify_identity(identity: Identity, trusted: bytes | None = None) -> bool:
    """True for a well-formed official identity signed by its key (and by `trusted`, if given)."""
    if identity.mode != 'official' or identity.public is None or identity.signature is None:
        return False
    if not _known_commit(identity.commit) or identity.line != log_line(
            identity.version, identity.commit, identity.tree, identity.mode):
        return False
    if trusted is not None and identity.public != trusted:
        return False
    return verify(identity.public, identity.signed, identity.signature)


# --- git and files ------------------------------------------------------------------------------

def _run_git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True,
                                timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def checkout_state(root: Path) -> tuple[str, str]:
    """(full commit, clean/dirty/unknown) of the checkout; ("unknown", "unknown") without git."""
    commit = os.environ.get('BINE_BUILD_COMMIT') or _run_git(root, 'rev-parse', 'HEAD')
    if not commit:
        return 'unknown', 'unknown'
    status = _run_git(root, 'status', '--porcelain', '--untracked-files=no')
    if status is None:
        return commit, 'unknown'
    return commit, 'dirty' if status else 'clean'


def version_of(root: Path) -> str:
    try:
        version = (root / 'VERSION').read_text(encoding='utf-8').strip().splitlines()[0]
    except (OSError, IndexError):
        return 'unknown'
    return version or 'unknown'


def read_seed(path: Path) -> bytes:
    """A raw 32-byte Ed25519 seed, or an OpenSSL PKCS#8 PEM/DER private key."""
    data = path.read_bytes()
    if data.startswith(b'-----BEGIN PRIVATE KEY-----'):
        body = ''.join(line for line in data.decode('ascii').splitlines()
                       if line and not line.startswith('-----'))
        data = base64.b64decode(body, validate=True)
    prefix = bytes.fromhex('302e020100300506032b657004220420')
    if len(data) == 48 and data.startswith(prefix):
        data = data[16:]
    if len(data) != 32:
        raise BuildIdentityError(f'{path}: not an Ed25519 private key (32-byte seed or PKCS#8 PEM)')
    return data


def read_public_key(path: Path) -> bytes:
    data = path.read_bytes()
    if data.startswith(b'-----BEGIN PUBLIC KEY-----'):
        body = ''.join(line for line in data.decode('ascii').splitlines()
                       if line and not line.startswith('-----'))
        data = base64.b64decode(body, validate=True)
    prefix = bytes.fromhex('302a300506032b6570032100')
    if len(data) == 44 and data.startswith(prefix):
        data = data[12:]
    if len(data) != 32:
        try:
            data = base64.b64decode(data.strip(), validate=True)
        except Exception as error:
            raise BuildIdentityError(f'{path}: not an Ed25519 public key') from error
    if len(data) != 32:
        raise BuildIdentityError(f'{path}: not an Ed25519 public key')
    return data


def create_file(root: Path, out: Path, *, official: bool, seed: bytes | None) -> str:
    version = version_of(root)
    commit, tree = checkout_state(root)
    text = create_text(version=version, commit=commit, tree=tree, official=official, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding='utf-8')
    return text.splitlines()[0]


def find_identity(root: Path) -> Path | None:
    for name in IDENTITY_FILES:
        path = root / name
        if path.is_file():
            return path
    return None


def identity_line(path: Path) -> str | None:
    """The line a build-id file displays, or None when it is not a valid identity.

    A damaged or edited official mark is shown as unofficial, never as official.
    """
    try:
        identity = parse(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, BuildIdentityError):
        return None
    if identity.mode == 'official' and not verify_identity(identity):
        return log_line(identity.version, identity.commit, identity.tree, 'unofficial')
    return identity.line


def resolve_line(root: Path, *, checkout: bool = False) -> str:
    """The line for the log: the signed build-id when there is one, else the checkout's state.

    checkout=True ignores the manifest: a source run builds just after this line, so the manifest
    on disk still describes the previous build while the checkout describes the next one.
    """
    path = None if checkout else find_identity(root)
    if path is not None:
        line = identity_line(path)
        if line is not None:
            return line
    commit, tree = checkout_state(root)
    return log_line(version_of(root), commit, tree, 'unofficial')


# --- command line -------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Make, print or verify the build identity.')
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('create', help='write the build-id file')
    create.add_argument('--root', type=Path, default=Path('.'))
    create.add_argument('--out', type=Path, default=Path('out/build-id'))
    create.add_argument('--official', action='store_true',
                        help='sign as official (also BINE_OFFICIAL_BUILD=1)')
    create.add_argument('--key', type=Path, help='Ed25519 private key (also BINE_SIGNING_KEY)')
    show = sub.add_parser('line', help='print the first log line')
    show.add_argument('--root', type=Path, default=Path('.'))
    show.add_argument('--checkout', action='store_true',
                      help='ignore build-id (a source run builds after this line)')
    show.add_argument('--file', type=Path, help='resolve this build-id instead of --root')
    check = sub.add_parser('verify', help='check an official build-id signature')
    check.add_argument('file', type=Path)
    check.add_argument('--key', type=Path, help='a separately published public key')
    args = parser.parse_args(argv)

    try:
        if args.command == 'create':
            official = args.official or os.environ.get('BINE_OFFICIAL_BUILD') == '1'
            key = args.key or (Path(os.environ['BINE_SIGNING_KEY'])
                               if os.environ.get('BINE_SIGNING_KEY') else None)
            if official and key is None:
                raise BuildIdentityError('official builds need BINE_SIGNING_KEY (or --key)')
            seed = read_seed(key) if official else None
            line = create_file(args.root, args.out, official=official, seed=seed)
            print(line)
        elif args.command == 'line':
            line = identity_line(args.file) if args.file is not None else None
            print(line or resolve_line(args.root, checkout=args.checkout))
        else:
            identity = parse(args.file.read_text(encoding='utf-8'))
            if identity.mode != 'official':
                print(f'{args.file}: not an official build', file=sys.stderr)
                return 1
            trusted = read_public_key(args.key) if args.key else None
            if not verify_identity(identity, trusted):
                print(f'{args.file}: the official signature is not valid', file=sys.stderr)
                return 1
            print(f'{args.file}: {identity.line}')
    except (OSError, ValueError, BuildIdentityError) as error:
        print(f'build-identity: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
