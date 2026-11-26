# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""tools/mod-install.sh: the package format of docs/MODDING.md, "Mod packages"."""
from paths import ROOT
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('mod_install', ROOT / 'scripts/mod_install.py')
mod_install = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod_install)

# An Ed25519 signature made by OpenSSL for SIGNED_MESSAGE; it pins the verifier to an
# implementation other than the one in scripts/mod_install.py.
KNOWN_PUBLIC_KEY = bytes.fromhex(
    '0a2a9c2973090786ffa69ef7e3949cb3e4475e16017075bd666de24202d546ea')
KNOWN_SIGNATURE = bytes.fromhex(
    '8a72d5cd94ddfc3dc28311b19ddb66f9feaa50e480355b40ab34b33c5e7f95a49'
    'f30bc141d83c9f8a5c527f904795439ce761dc8d994821754622e2d33f6d002')
SIGNED_MESSAGE = b'bine-mod-signature-v1\n'

MANIFEST = """\
id = "{id}"
name = "Example"
version = "1.2.3"
authors = ["someone"]
license = "MIT"
api = 1
games = ["CUSA03173"]
description = "An example package."
{extra}
"""


def sign(seed: bytes, message: bytes) -> tuple[bytes, bytes]:
    """Ed25519 from RFC 8032; tests need a signer, the installer only verifies."""
    digest = hashlib.sha512(seed).digest()
    scalar = int.from_bytes(digest[:32], 'little')
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    public = mod_install._encode_point(mod_install._scalarmult(mod_install._B, scalar))
    nonce = int.from_bytes(hashlib.sha512(digest[32:] + message).digest(), 'little')
    nonce %= mod_install._L
    r = mod_install._encode_point(mod_install._scalarmult(mod_install._B, nonce))
    challenge = int.from_bytes(hashlib.sha512(r + public + message).digest(), 'little')
    s = (nonce + challenge % mod_install._L * scalar) % mod_install._L
    return public, r + s.to_bytes(32, 'little')


def add_signature(root: Path, seed: bytes = b'\x07' * 32) -> bytes:
    files = {name: hashlib.sha256(root.joinpath(*name.split('/')).read_bytes()).hexdigest()
             for name in mod_install.package_files(root)}
    manifest_hash = hashlib.sha256((root / 'mod.toml').read_bytes()).hexdigest()
    message = mod_install.signature_message(root, files, manifest_hash)
    public, signature = sign(seed, message)
    (root / 'mod.sig').write_text(json.dumps({
        'format': 1,
        'algorithm': 'ed25519',
        'public_key': base64.b64encode(public).decode('ascii'),
        'signature': base64.b64encode(signature).decode('ascii'),
        'manifest_sha256': manifest_hash,
        'files': files,
    }, sort_keys=True), encoding='utf-8')
    return public


class ModInstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mods = self.root / 'mods'

    def package(self, name='mod', ident='example.mod', extra=''):
        root = self.root / name
        (root / 'dvdroot_ps4').mkdir(parents=True)
        (root / 'dvdroot_ps4' / 'a.dcx').write_bytes(b'content')
        (root / 'mod.toml').write_text(MANIFEST.format(id=ident, extra=extra), encoding='utf-8')
        return root

    def zip(self, root: Path, name='package.zip') -> Path:
        path = self.root / name
        with zipfile.ZipFile(path, 'w') as archive:
            for file in sorted(root.rglob('*')):
                if file.is_file():
                    archive.write(file, file.relative_to(root).as_posix())
        return path

    def tar(self, root: Path, name='package.tar.gz') -> Path:
        path = self.root / name
        with tarfile.open(path, 'w:gz') as archive:
            archive.add(root, arcname='.')
        return path

    def install(self, source, **kwargs):
        return mod_install.install_package(source, self.mods, **kwargs)

    def test_ed25519_matches_an_openssl_signature(self):
        self.assertTrue(mod_install.ed25519_verify(KNOWN_PUBLIC_KEY, SIGNED_MESSAGE,
                                                   KNOWN_SIGNATURE))
        self.assertFalse(mod_install.ed25519_verify(KNOWN_PUBLIC_KEY, SIGNED_MESSAGE + b'!',
                                                    KNOWN_SIGNATURE))

    def test_installs_zip_tar_and_folder(self):
        sources = [self.zip(self.package(), 'a.zip'),
                   self.tar(self.package('tarred'), 'b.tar.gz'),
                   self.package('plain')]
        for source in sources:
            target = self.install(source, force=True)
            self.assertEqual(target, self.mods / 'example.mod')
            self.assertEqual((target / 'mod.toml').read_bytes(),
                             (self.root / 'mod' / 'mod.toml').read_bytes())
            self.assertEqual((target / 'dvdroot_ps4' / 'a.dcx').read_bytes(), b'content')

    def test_check_writes_nothing_and_relations_are_reported(self):
        package = self.zip(self.package(extra='requires = ["base >= 1.0.0"]\n'
                                        'conflicts = ["other"]'))
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            target = self.install(package, check_only=True)
        self.assertFalse(target.exists())
        self.assertIn('needs "base >= 1.0.0"', errors.getvalue())

        base = self.package('base', 'base')
        self.install(base)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.install(package)
        self.assertNotIn('needs "base', errors.getvalue())

    def test_rejects_api_paths_and_forbidden_files(self):
        newer = self.package(name='newer')
        (newer / 'mod.toml').write_text(
            MANIFEST.format(id='example.mod', extra='').replace('api = 1', 'api = 3'),
            encoding='utf-8')
        with self.assertRaisesRegex(mod_install.PackageError, 'supports 1..2'):
            self.install(self.zip(newer))

        traversal = self.root / 'traversal.zip'
        with zipfile.ZipFile(traversal, 'w') as archive:
            archive.writestr('mod.toml', MANIFEST.format(id='x', extra=''))
            archive.writestr('../escape', 'x')
        with self.assertRaisesRegex(mod_install.PackageError, 'escapes'):
            self.install(traversal)

        forbidden = self.root / 'forbidden'
        (forbidden / 'dvdroot_ps4').mkdir(parents=True)
        (forbidden / 'mod.toml').write_text(MANIFEST.format(id='x', extra=''), encoding='utf-8')
        (forbidden / 'eboot.bin').write_bytes(b'x')
        with self.assertRaisesRegex(mod_install.PackageError, 'eboot'):
            self.install(forbidden)

    def test_rejects_symlink_packages(self):
        path = self.root / 'link.tar'
        with tarfile.open(path, 'w') as archive:
            data = MANIFEST.format(id='x', extra='').encode('utf-8')
            entry = tarfile.TarInfo('mod.toml')
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
            link = tarfile.TarInfo('dvdroot_ps4')
            link.type = tarfile.SYMTYPE
            link.linkname = '/etc'
            archive.addfile(link)
        with self.assertRaisesRegex(mod_install.PackageError, 'link'):
            self.install(path)

    def test_signature_is_optional_checked_and_tamper_evident(self):
        unsigned = self.zip(self.package(), 'unsigned.zip')
        with self.assertRaisesRegex(mod_install.PackageError, 'no mod.sig'):
            self.install(unsigned, check_only=True, require_signed=True)

        signed = self.package('signed')
        add_signature(signed)
        target = self.install(signed)
        self.assertTrue((target / 'mod.sig').is_file())
        self.install(signed, force=True, require_signed=True)

        (signed / 'dvdroot_ps4' / 'a.dcx').write_bytes(b'tampered')
        with self.assertRaisesRegex(mod_install.PackageError, 'does not match'):
            self.install(signed, force=True, require_signed=True)

    def test_requirement_forms_and_runtime_compatible_syntax(self):
        # The runtime accepts a bare id, an operator with 1..3 components and "id 1.2.0" (exact).
        package = self.package(extra='requires = ["base", "base >= 1.0.0", "base < 2.0", '
                                    '"base 1.2.0"]\nconflicts = ["other 1.0"]')
        self.install(package, check_only=True)

        for number, (old, new, message) in enumerate((
                ('name = "Example"', "name = 'Example'", 'double-quoted'),
                ('api = 1', 'api = 0x1', 'decimal integer'),
                ('description = "An example package."', r'description = "caf\u00e9"', 'escape'))):
            root = self.package(f'syntax{number}', 'syntax.mod')
            text = (root / 'mod.toml').read_text(encoding='utf-8')
            (root / 'mod.toml').write_text(text.replace(old, new), encoding='utf-8')
            with self.assertRaisesRegex(mod_install.PackageError, message):
                self.install(root, check_only=True)

    def test_runtime_array_continuation_inside_a_pass_table(self):
        # The runtime joins any `[` array over the following lines, including an unknown key
        # such as a `[[pass]]` params list; the installer must accept the same text.
        root = self.package('pass', 'pass.mod')
        text = (root / 'mod.toml').read_text(encoding='utf-8')
        (root / 'mod.toml').write_text(
            text + '\n[[pass]]\nname = "v"\nparams = [1.0, 2.0,\n          3.0]\n',
            encoding='utf-8')
        self.install(root, check_only=True)

    def test_reserved_id_and_api_constants(self):
        with self.assertRaisesRegex(mod_install.PackageError, 'writes in the mods folder'):
            self.install(self.package('reserved', 'enabled.toml'), check_only=True)
        header = (ROOT / 'include/bine/mod_api.h').read_text(encoding='utf-8')
        version = int(re.search(r'BINE_MOD_API_VERSION (\d+)', header).group(1))
        minimum = int(re.search(r'BINE_MOD_API_MIN (\d+)', header).group(1))
        self.assertEqual((mod_install.API_VERSION, mod_install.API_MIN), (version, minimum))

    def test_force_replaces_and_keeps_the_other_mods(self):
        self.install(self.package('one', 'one.mod'))
        package = self.package('two', 'two.mod')
        self.install(package)
        with self.assertRaisesRegex(mod_install.PackageError, 'already installed'):
            self.install(package)
        (package / 'dvdroot_ps4' / 'a.dcx').write_bytes(b'v2')
        self.install(package, force=True)
        self.assertEqual((self.mods / 'two.mod' / 'dvdroot_ps4' / 'a.dcx').read_bytes(), b'v2')
        self.assertTrue((self.mods / 'one.mod').is_dir())
        self.assertEqual([entry.name for entry in self.mods.iterdir() if entry.name.startswith('.')],
                         [])


if __name__ == '__main__':
    unittest.main()
