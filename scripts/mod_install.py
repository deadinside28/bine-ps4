#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Install a bine mod package (docs/MODDING.md, "Mod packages").

A package is a ZIP or tar archive (or a folder) with mod.toml at its root.  The installer checks
the manifest, the paths, the API version, the optional Ed25519 signature and writes the package to
<mods>/<id>/ -- the folder the runtime reads.  Dependency and conflict problems are reported after
the install (the runtime enforces them at load time, when the whole set is known).

    tools/mod-install.sh package.zip --mods-dir /path/to/mods
    tools/mod-install.sh package.zip --check
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import tomllib
import zipfile

# Keep in step with include/bine/mod_api.h.
API_VERSION = 2
API_MIN = 1

MAX_FILES = 20000
MAX_FILE_BYTES = 2 * 1024**3
MAX_TOTAL_BYTES = 4 * 1024**3

ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$')
SEMVER_RE = re.compile(r'^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$')
# The runtime reads 1..3 components and accepts `id 1.2.0` as an exact version.
REQ_VERSION = r'[0-9]+(?:\.[0-9]+){0,2}(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?'
REQUIREMENT_RE = re.compile(
    r'^\s*([A-Za-z0-9][A-Za-z0-9._-]{0,95})'
    rf'\s*(?:(>=|<=|==|>|<|=)?\s*({REQ_VERSION}))?\s*$')
# Names the runtime writes into the mods root; an id must not become a folder over them.
RESERVED_IDS = {'enabled.toml', 'conflicts.txt', 'lua.log', 'mods.json'}
FORBIDDEN = {'eboot.bin', 'sce_module', 'sce_sys'}
SIGNATURE_FORMAT = 1
SIGNATURE_PREFIX = b'bine-mod-signature-v1\n'


class PackageError(Exception):
    pass


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- Ed25519 (RFC 8032) -------------------------------------------------------------------------
# Verification only: no private key ever comes near the installer.  The reference formulas are
# short enough to keep here without a new dependency (Ed25519 is not in Python's stdlib).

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


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """True when `signature` is a valid Ed25519 signature of `message` by `public_key`."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a = _decode_point(public_key)
    r = _decode_point(signature[:32])
    if a is None or r is None:
        return False
    s = int.from_bytes(signature[32:], 'little')
    if s >= _L:
        return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(),
                       'little') % _L
    return _encode_point(_scalarmult(_B, s)) == _encode_point(
        _edwards_add(r, _scalarmult(a, h)))


# --- manifest -----------------------------------------------------------------------------------

def _string(value, key: str, *, required=False, default='') -> str:
    if value is None:
        if required:
            raise PackageError(f'mod.toml: `{key}` is required')
        return default
    if not isinstance(value, str) or not value.strip():
        raise PackageError(f'mod.toml: `{key}` must be a non-empty string')
    return value.strip()


def _string_list(value, key: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip()
                                               for item in value):
        raise PackageError(f'mod.toml: `{key}` must be an array of non-empty strings')
    return [item.strip() for item in value]


def parse_requirement(text: str):
    match = REQUIREMENT_RE.match(text)
    if not match:
        raise PackageError(f'mod.toml: `{text}` is not "id", "id >= 1.2.3", "id < 2.0" or '
                           '"id 1.2.0"')
    ident, op, version = match.groups()
    if version and not op:
        op = '='  # `id 1.2.0`: the runtime treats a bare version as exact
    return ident, op or '', version or ''


# The runtime parses mod.toml with its own small reader: double-quoted strings only, the escapes
# \n \t \\ \", decimal integers and arrays of up to 8 quoted strings.  tomllib is stricter in some
# ways and looser in others, so check the raw text too: an installed package must load.
_STRING_KEYS = {'name', 'version', 'author', 'description', 'game', 'id', 'license'}
_INT_KEYS = {'priority', 'order', 'api'}
_ARRAY_KEYS = {'authors', 'games', 'requires', 'conflicts'}
_RUNTIME_ESCAPES = {'n', 't', '\\', '"'}


def _strip_comment(line: str) -> str:
    quoted = False
    index = 0
    while index < len(line):
        char = line[index]
        if char == '\\' and quoted and index + 1 < len(line):
            index += 2
            continue
        if char == '"':
            quoted = not quoted
        elif char == '#' and not quoted:
            return line[:index]
        index += 1
    return line


def _array_closed(text: str) -> bool:
    quoted = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == '\\' and quoted and index + 1 < len(text):
            index += 2
            continue
        if char == '"':
            quoted = not quoted
        elif char == ']' and not quoted:
            return True
        index += 1
    return False


def _check_string(value: str, key: str, line: int) -> None:
    if not value.startswith('"'):
        raise PackageError(f'mod.toml line {line}: `{key}` must use a double-quoted string '
                           '(the runtime does not read TOML single quotes)')
    index = 1
    while index < len(value):
        char = value[index]
        if char == '\\':
            if index + 1 >= len(value) or value[index + 1] not in _RUNTIME_ESCAPES:
                raise PackageError(f'mod.toml line {line}: `{key}` has an escape the runtime does '
                                   'not read (only \\n, \\t, \\\\ and \\")')
            index += 2
            continue
        if char == '"':
            return
        index += 1
    raise PackageError(f'mod.toml line {line}: unclosed string in `{key}`')


def _check_array(value: str, key: str, line: int) -> None:
    if not value.startswith('[') or not _array_closed(value):
        raise PackageError(f'mod.toml line {line}: `{key}` must be an array of double-quoted '
                           'strings')
    index = value.index('[') + 1
    count = end = 0
    while index < len(value):
        char = value[index]
        if char in ' \t\r\n,':
            index += 1
            continue
        if char == ']':
            end = index
            break
        if char != '"':
            raise PackageError(f'mod.toml line {line}: `{key}` must be an array of double-quoted '
                               'strings')
        count += 1
        start = index + 1
        index = start
        while index < len(value) and value[index] != '"':
            if value[index] == '\\':
                if index + 1 >= len(value) or value[index + 1] not in _RUNTIME_ESCAPES:
                    raise PackageError(f'mod.toml line {line}: `{key}` has an escape the runtime '
                                       'does not read')
                index += 2
                continue
            index += 1
        if index >= len(value):
            raise PackageError(f'mod.toml line {line}: unclosed string in `{key}`')
        if len(value[start:index].encode('utf-8')) >= 160:
            raise PackageError(f'mod.toml line {line}: an entry of `{key}` is longer than the '
                               'runtime keeps (159 bytes)')
        index += 1
    if not end:
        raise PackageError(f'mod.toml line {line}: unclosed array in `{key}`')
    if value[end + 1:].strip():
        raise PackageError(f'mod.toml line {line}: unexpected text after the `{key}` array')
    if count > 8:
        raise PackageError(f'mod.toml line {line}: `{key}` has more than 8 entries')


def check_runtime_syntax(text: str) -> None:
    """Refuse a manifest the runtime's reader would reject or read differently."""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = _strip_comment(lines[index])
        index += 1
        stripped = line.strip()
        if not stripped or stripped.startswith('['):
            continue
        if '=' not in stripped:
            raise PackageError(f'mod.toml line {index}: expected key = value')
        key, value = stripped.split('=', 1)
        key, value = key.strip(), value.strip()
        # The runtime joins a `[` array over its following lines for *every* key, including
        # unknown ones such as `[[pass]].params`. Mirror that before validating known keys.
        if value.startswith('['):
            while not _array_closed(value):
                if index >= len(lines):
                    raise PackageError(f'mod.toml line {index}: unclosed array in `{key}`')
                value += ' ' + _strip_comment(lines[index]).strip()
                index += 1
        if key in _ARRAY_KEYS:
            _check_array(value, key, index)
        elif key in _STRING_KEYS:
            _check_string(value, key, index)
        elif key in _INT_KEYS:
            if not re.fullmatch(r'[+-]?[0-9]+', value):
                raise PackageError(f'mod.toml line {index}: `{key}` must be a decimal integer '
                                   '(the runtime does not read 0x or _)')
        elif key == 'enabled' and value.lower() not in ('true', 'false'):
            raise PackageError(f'mod.toml line {index}: `enabled` must be true or false')


def read_manifest(root: Path) -> dict:
    path = root / 'mod.toml'
    if not path.is_file():
        raise PackageError('mod.toml is not at the package root')
    try:
        text = path.read_text(encoding='utf-8')
        data = tomllib.loads(text)
        check_runtime_syntax(text)
    except (OSError, UnicodeDecodeError) as error:
        raise PackageError(f'cannot read mod.toml: {error}') from None
    except tomllib.TOMLDecodeError as error:
        raise PackageError(f'mod.toml is not valid TOML: {error}') from None

    ident = _string(data.get('id'), 'id', required=True)
    if not ID_RE.match(ident):
        raise PackageError('mod.toml: `id` must be 1..96 letters, digits, ".", "_" or "-" '
                           'and start with a letter or digit')
    if ident.casefold() in RESERVED_IDS:
        raise PackageError(f'mod.toml: `id` "{ident}" is a file the runtime writes in the mods '
                           'folder')
    name = _string(data.get('name'), 'name', required=True)
    version = _string(data.get('version'), 'version', required=True)
    if not SEMVER_RE.match(version):
        raise PackageError(f'mod.toml: `version` "{version}" is not semver (MAJOR.MINOR.PATCH)')
    api = data.get('api')
    if isinstance(api, bool) or not isinstance(api, int):
        raise PackageError('mod.toml: `api` is required and must be an integer')
    if api < API_MIN or api > API_VERSION:
        raise PackageError(f'mod.toml: this mod needs API {api}, this build supports '
                           f'{API_MIN}..{API_VERSION}')
    authors = _string_list(data.get('authors'), 'authors')
    license_text = _string(data.get('license'), 'license', default='NOASSERTION')
    games = _string_list(data.get('games'), 'games')
    for serial in games:
        if not re.match(r'^[A-Za-z0-9._-]{1,24}$', serial):
            raise PackageError(f'mod.toml: `games` entry "{serial}" is not a title id')
    requires = _string_list(data.get('requires'), 'requires')
    conflicts = _string_list(data.get('conflicts'), 'conflicts')
    for key, values in (('authors', authors), ('games', games), ('requires', requires),
                        ('conflicts', conflicts)):
        if len(values) > 8:
            raise PackageError(f'mod.toml: `{key}` has more than 8 entries (the runtime keeps 8)')
    for item in requires + conflicts:
        parse_requirement(item)
    description = _string(data.get('description'), 'description')
    return {
        'id': ident,
        'name': name,
        'version': version,
        'authors': authors,
        'license': license_text,
        'api': api,
        'games': games,
        'requires': requires,
        'conflicts': conflicts,
        'description': description,
        'raw': data,
    }


# --- paths, archives ----------------------------------------------------------------------------

def _check_path(name: str) -> str:
    if not name or name.startswith('/') or '\\' in name or ':' in name:
        raise PackageError(f'package entry "{name}" is not a relative POSIX path')
    parts = name.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise PackageError(f'package entry "{name}" escapes the package')
    for part in parts:
        if part.casefold() in FORBIDDEN:
            raise PackageError(f'package entry "{name}" replaces the executable or system files '
                               '(eboot.bin, sce_module, sce_sys)')
    return '/'.join(parts)


def _write_member(destination: Path, name: str, stream, size: int) -> None:
    if size > MAX_FILE_BYTES:
        raise PackageError(f'package entry "{name}" is larger than {MAX_FILE_BYTES} bytes')
    path = destination.joinpath(*name.split('/'))
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(path, 'wb') as out:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_FILE_BYTES:
                raise PackageError(f'package entry "{name}" is larger than {MAX_FILE_BYTES} bytes')
            out.write(chunk)
    if written != size:
        raise PackageError(f'package entry "{name}" is truncated')
    os.chmod(path, 0o644)


def _extract_zip(source: Path, destination: Path) -> None:
    with zipfile.ZipFile(source) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        if len(members) > MAX_FILES:
            raise PackageError(f'the package has more than {MAX_FILES} files')
        total = 0
        seen = set()
        for info in members:
            name = info.filename
            while name.startswith('./'):
                name = name[2:]
            name = _check_path(name)
            if name in seen:
                raise PackageError(f'package entry "{name}" appears twice')
            seen.add(name)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise PackageError(f'package entry "{name}" is a symbolic link')
            total += info.file_size
            if total > MAX_TOTAL_BYTES:
                raise PackageError('the package is larger than the size limit')
            with archive.open(info) as stream:
                _write_member(destination, name, stream, info.file_size)


def _extract_tar(source: Path, destination: Path) -> None:
    with tarfile.open(source) as archive:
        members = archive.getmembers()
        files = [member for member in members if member.isfile()]
        if len(files) > MAX_FILES:
            raise PackageError(f'the package has more than {MAX_FILES} files')
        total = 0
        seen = set()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise PackageError(f'package entry "{member.name}" is a link or a special file')
            name = member.name
            while name.startswith('./'):
                name = name[2:]
            if member.isdir():
                if name not in ('', '.'):
                    _check_path(name.rstrip('/'))
                continue
            name = _check_path(name)
            if name in seen:
                raise PackageError(f'package entry "{name}" appears twice')
            seen.add(name)
            total += member.size
            if total > MAX_TOTAL_BYTES:
                raise PackageError('the package is larger than the size limit')
            stream = archive.extractfile(member)
            if stream is None:
                raise PackageError(f'cannot read package entry "{name}"')
            _write_member(destination, name, stream, member.size)


def _copy_folder(source: Path, destination: Path) -> None:
    total = 0
    count = 0
    for path in sorted(source.rglob('*')):
        relative = path.relative_to(source).as_posix()
        _check_path(relative)
        if path.is_symlink():
            raise PackageError(f'package entry "{relative}" is a symbolic link')
        if not path.is_file():
            continue
        count += 1
        if count > MAX_FILES:
            raise PackageError(f'the package has more than {MAX_FILES} files')
        total += path.stat().st_size
        if path.stat().st_size > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            raise PackageError('the package is larger than the size limit')
        target = destination.joinpath(*relative.split('/'))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        os.chmod(target, 0o644)


def extract_package(source: Path, destination: Path) -> None:
    if source.is_dir():
        _copy_folder(source, destination)
    elif zipfile.is_zipfile(source):
        _extract_zip(source, destination)
    elif tarfile.is_tarfile(source):
        _extract_tar(source, destination)
    else:
        raise PackageError(f'{source}: not a ZIP or tar archive (extract .7z by hand)')


# --- signature ----------------------------------------------------------------------------------

def package_files(root: Path) -> list[str]:
    # The root mod.sig signs the other files; it cannot include itself.  A nested file with the
    # same name is ordinary content and stays signed.
    return sorted(path.relative_to(root).as_posix() for path in root.rglob('*')
                  if path.is_file() and not path.is_symlink() and
                  not (path.parent == root and path.name == 'mod.sig'))


def signature_message(root: Path, files: dict[str, str], manifest_hash: str) -> bytes:
    message = bytearray(SIGNATURE_PREFIX)
    message += manifest_hash.encode('ascii') + b'\n'
    for name in sorted(files):
        path = root.joinpath(*name.split('/'))
        message += name.encode('utf-8') + b'\0'
        message += _hash_bytes(path.read_bytes()).encode('ascii') + b'\n'
    return bytes(message)


def verify_signature(root: Path, *, required: bool) -> str | None:
    """Checks mod.sig when it is there.  Returns the public key's base64, or None."""
    sig_path = root / 'mod.sig'
    if not sig_path.is_file():
        if required:
            raise PackageError('this package has no mod.sig signature (BB_MOD_REQUIRE_SIGNED=1)')
        return None
    try:
        data = json.loads(sig_path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PackageError(f'mod.sig is not valid JSON: {error}') from None
    if data.get('format') != SIGNATURE_FORMAT or data.get('algorithm') != 'ed25519':
        raise PackageError(f'mod.sig: unsupported format/algorithm (expected format '
                           f'{SIGNATURE_FORMAT} and ed25519)')
    try:
        public_key = base64.b64decode(data['public_key'], validate=True)
        signature = base64.b64decode(data['signature'], validate=True)
        files = data['files']
        manifest_hash = data['manifest_sha256']
    except (KeyError, ValueError, TypeError) as error:
        raise PackageError(f'mod.sig: missing or malformed field ({error})') from None
    if not isinstance(files, dict) or not all(
            isinstance(name, str) and isinstance(value, str) for name, value in files.items()):
        raise PackageError('mod.sig: `files` must map paths to SHA-256 hex strings')
    manifest = (root / 'mod.toml').read_bytes()
    if _hash_bytes(manifest) != manifest_hash:
        raise PackageError('mod.sig: mod.toml does not match its signed hash')
    actual = package_files(root)
    expected = sorted(files)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        detail = f' (missing: {missing[:3]}, unsigned: {extra[:3]})' if missing or extra else ''
        raise PackageError(f'mod.sig: the file list does not match the package{detail}')
    for name in expected:
        path = root.joinpath(*name.split('/'))
        digest = _hash_bytes(path.read_bytes())
        if digest != files[name].lower():
            raise PackageError(f'mod.sig: "{name}" does not match its signed hash')
    message = signature_message(root, files, manifest_hash)
    if not ed25519_verify(public_key, message, signature):
        raise PackageError('mod.sig: the Ed25519 signature is invalid')
    return data['public_key']


# --- installed packages -------------------------------------------------------------------------

def _version_tuple(version: str) -> tuple[int, int, int]:
    core = version.split('-', 1)[0].split('+', 1)[0]
    parts = [int(part) for part in core.split('.')] + [0, 0]
    return parts[0], parts[1], parts[2]


def _satisfies(found: str, op: str, wanted: str) -> bool:
    if not op:
        return True
    left, right = _version_tuple(found), _version_tuple(wanted)
    return {'>=': left >= right, '>': left > right, '<=': left <= right,
            '<': left < right, '=': left == right, '==': left == right}[op]


def installed_mods(mods_dir: Path) -> dict[str, dict]:
    found = {}
    for entry in sorted(mods_dir.iterdir()) if mods_dir.is_dir() else []:
        if not entry.is_dir() or entry.name.startswith('.'):
            continue
        try:
            data = tomllib.loads((entry / 'mod.toml').read_text(encoding='utf-8'))
            ident = data.get('id')
            version = data.get('version')
            if isinstance(ident, str) and isinstance(version, str):
                found[ident] = {'version': version, 'folder': entry.name}
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            continue
    return found


def report_relationships(manifest: dict, mods_dir: Path) -> None:
    installed = installed_mods(mods_dir)
    for text in manifest['requires']:
        ident, op, version = parse_requirement(text)
        found = installed.get(ident)
        if found is None:
            print(f'warning: needs "{text}", which is not installed: the mod will stay disabled '
                  'until it is', file=sys.stderr)
        elif not _satisfies(found['version'], op, version):
            print(f'warning: needs "{text}", but "{found["folder"]}" is '
                  f'{found["version"]}', file=sys.stderr)
    for text in manifest['conflicts']:
        ident, op, version = parse_requirement(text)
        found = installed.get(ident)
        if found is not None and _satisfies(found['version'], op, version):
            print(f'warning: conflicts with "{ident}", which is installed as '
                  f'"{found["folder"]}"', file=sys.stderr)


# --- install ------------------------------------------------------------------------------------

def install_package(source: Path, mods_dir: Path, *, force: bool = False,
                    require_signed: bool = False, check_only: bool = False) -> Path:
    source = Path(source)
    mods_dir = Path(mods_dir)
    if not source.exists():
        raise PackageError(f'{source}: no such file or folder')
    with tempfile.TemporaryDirectory(prefix='bine-mod-') as temporary:
        root = Path(temporary)
        extract_package(source, root)
        manifest = read_manifest(root)
        public_key = verify_signature(root, required=require_signed)
        target = mods_dir / manifest['id']
        if not check_only:
            mods_dir.mkdir(parents=True, exist_ok=True)
            if target.exists() and not force:
                raise PackageError(f'{manifest["id"]} is already installed at {target} '
                                   '(use --force to replace it)')
            staging = mods_dir / f'.{manifest["id"]}.tmp-{os.getpid()}'
            shutil.rmtree(staging, ignore_errors=True)
            shutil.copytree(root, staging, symlinks=True)
            old = None
            if target.exists():
                old = mods_dir / f'.{manifest["id"]}.old-{os.getpid()}'
                os.replace(target, old)
            try:
                os.replace(staging, target)
            except OSError:
                if old is not None:
                    os.replace(old, target)
                raise
            if old is not None:
                shutil.rmtree(old, ignore_errors=True)
        status = 'verified' if public_key else 'unsigned'
        print(f'{manifest["id"]} {manifest["version"]} API {manifest["api"]} '
              f'({status}): {target if not check_only else "check OK"}')
        report_relationships(manifest, mods_dir)
        return target


def default_mods_dir() -> Path:
    if value := os.environ.get('BB_MODS_DIR'):
        return Path(value)
    if value := os.environ.get('BB_USER_DIR'):
        return Path(value) / 'mods'
    return Path('user') / 'mods'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Install a bine mod package.')
    parser.add_argument('package', type=Path, help='a ZIP/tar archive or a folder with mod.toml')
    parser.add_argument('--mods-dir', type=Path, default=None,
                        help='the runtime mods folder (default: BB_MODS_DIR, BB_USER_DIR/mods '
                             'or user/mods)')
    parser.add_argument('--force', action='store_true', help='replace an installed mod with the '
                                                            'same id')
    parser.add_argument('--check', action='store_true', help='validate only, write nothing')
    parser.add_argument('--require-signed', action='store_true',
                        help='refuse a package without a valid mod.sig (also '
                             'BB_MOD_REQUIRE_SIGNED=1)')
    args = parser.parse_args(argv)
    require_signed = args.require_signed or os.environ.get('BB_MOD_REQUIRE_SIGNED', '') == '1'
    try:
        install_package(args.package, args.mods_dir or default_mods_dir(), force=args.force,
                        require_signed=require_signed, check_only=args.check)
    except PackageError as error:
        print(f'mod-install: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
