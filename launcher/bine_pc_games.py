# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Pure-Python backend for bine's universal PC Vulkan layer (~/.config/bine/games/*.conf).

No GUI dependencies: safe to import and test on both Linux and Windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shlex
from typing import Iterable, Optional


UPSCALER_BACKENDS = (
    ("FSR 3.1", "fsr31"),
    ("FSR 4.1.2 Lite", "fsr4_lite"),
    ("FSR 4.1.2 Lite Exact", "fsr4_lite_exact"),
    ("FSR 4.1.2 Lite Lossy", "fsr4_lite_lossy"),
    ("DLSS", "dlss"),
)

UPSCALER_ROLES = (
    ("Synthesized", "synthesized"),
    ("Replace", "replace"),
    ("TAA", "taa"),
)

FRAME_GEN_MODES = (
    ("Выключена", "off"),
    ("FSR 3", "fsr3"),
    ("DLSS", "dlss"),
)

SCALE_MODES = (
    ("DRS Viewport", "drs_viewport"),
    ("Swapchain Upscale", "swapchain_upscale"),
    ("Выключен", "off"),
)

JITTER_MODES = (
    ("Viewport", "viewport"),
    ("None", "none"),
)

KNOWN_PLUGINS = ("libbine_upscaler.so", "libbine_rt_denoiser.so")


def default_profiles_dir() -> Path:
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return config_home / "bine" / "games"


def default_layers_dir() -> Path:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return data_home / "bine" / "layers"


def default_implicit_layer_dir() -> Path:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return data_home / "vulkan" / "implicit_layer.d"


def default_steam_dirs() -> list[Path]:
    home = Path.home()
    return [
        home / ".local" / "share" / "Steam",
        home / ".steam" / "steam",
        home / ".var" / "app" / "com.valvesoftware.Steam" / ".local" / "share" / "Steam",
    ]


def _parse_bool(value: str, default: bool = False) -> bool:
    norm = value.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return default


def _parse_float(value: str, default: float) -> float:
    try:
        return float(value.strip())
    except ValueError:
        return default


def _clamp_render_scale(value: float) -> float:
    return max(0.50, min(1.00, value))


@dataclass
class PcGameProfile:
    """Per-game configuration for VkLayer_bine_shader_mods."""

    name: str = ""
    steam_id: str = ""
    exe: str = ""
    enabled: bool = True
    plugins: list[str] = field(default_factory=list)
    intercept_roles: str = "upscaler"
    upscaler_role: str = "synthesized"
    upscaler_backend: str = "fsr31"
    frame_gen: str = "off"
    scale_mode: str = "drs_viewport"
    render_scale: float = 0.67
    jitter_mode: str = "viewport"
    ui_bypass: bool = True
    overlay: bool = True
    overlay_key: str = "Insert"
    diagnostics: bool = False
    sharpness: float = 0.0
    path: Optional[Path] = None
    extra: dict[str, str] = field(default_factory=dict)
    _raw_lines: list[str] = field(default_factory=list, repr=False, compare=False)

    def has_plugin(self, plugin_name: str) -> bool:
        return any(Path(p).name == plugin_name or p == plugin_name for p in self.plugins)

    def set_plugin(self, plugin_name: str, active: bool, layers_dir: Optional[Path] = None) -> None:
        filtered = [p for p in self.plugins if Path(p).name != plugin_name and p != plugin_name]
        if active:
            base = layers_dir or default_layers_dir()
            filtered.append(str(base / plugin_name))
        self.plugins = filtered

    def sync_intercept_roles(self) -> None:
        roles = []
        if self.has_plugin("libbine_upscaler.so"):
            roles.append("upscaler")
        if self.has_plugin("libbine_rt_denoiser.so"):
            roles.append("rt_denoiser")
        if roles:
            self.intercept_roles = ",".join(roles)


_SERIALIZED_KEYS = (
    "name",
    "steam_id",
    "exe",
    "enabled",
    "intercept_roles",
    "upscaler_role",
    "upscaler_backend",
    "frame_gen",
    "scale_mode",
    "render_scale",
    "jitter_mode",
    "ui_bypass",
    "overlay",
    "overlay_key",
    "diagnostics",
    "sharpness",
)


def _profile_to_kv(profile: PcGameProfile) -> dict[str, str]:
    scale = _clamp_render_scale(profile.render_scale)
    return {
        "name": profile.name,
        "steam_id": profile.steam_id,
        "exe": profile.exe,
        "enabled": "1" if profile.enabled else "0",
        "intercept_roles": profile.intercept_roles,
        "upscaler_role": profile.upscaler_role,
        "upscaler_backend": profile.upscaler_backend,
        "frame_gen": profile.frame_gen,
        "scale_mode": profile.scale_mode,
        "render_scale": f"{scale:.2f}",
        "jitter_mode": profile.jitter_mode,
        "ui_bypass": "1" if profile.ui_bypass else "0",
        "overlay": "1" if profile.overlay else "0",
        "overlay_key": profile.overlay_key,
        "diagnostics": "1" if profile.diagnostics else "0",
        "sharpness": f"{profile.sharpness:.2f}",
    }


def parse_profile_text(text: str, path: Optional[Path] = None) -> PcGameProfile:
    """Parse a .conf file, preserving raw lines for round-trip safe saving."""
    raw_lines = text.splitlines()
    profile = PcGameProfile(path=path, _raw_lines=raw_lines)
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key == "name":
            profile.name = value
        elif key == "steam_id":
            profile.steam_id = value
        elif key == "exe":
            profile.exe = value
        elif key == "enabled":
            profile.enabled = _parse_bool(value, True)
        elif key in ("plugin", "plugins"):
            for part in value.split(","):
                item = part.strip()
                if item and item not in profile.plugins:
                    profile.plugins.append(item)
        elif key == "intercept_roles":
            profile.intercept_roles = value
        elif key == "upscaler_role":
            profile.upscaler_role = value
        elif key == "upscaler_backend":
            profile.upscaler_backend = value
        elif key == "frame_gen":
            profile.frame_gen = value
        elif key == "scale_mode":
            profile.scale_mode = value
        elif key == "render_scale":
            profile.render_scale = _clamp_render_scale(_parse_float(value, 0.67))
        elif key == "jitter_mode":
            profile.jitter_mode = value
        elif key == "ui_bypass":
            profile.ui_bypass = _parse_bool(value, True)
        elif key == "overlay":
            profile.overlay = _parse_bool(value, True)
        elif key == "overlay_key":
            profile.overlay_key = value
        elif key == "diagnostics":
            profile.diagnostics = _parse_bool(value, False)
        elif key == "sharpness":
            profile.sharpness = _parse_float(value, 0.0)
        else:
            profile.extra[key] = value
    return profile


def format_profile(profile: PcGameProfile) -> str:
    """Serialize a PcGameProfile back to .conf text, preserving comments and unknown keys."""
    kv = _profile_to_kv(profile)
    written_keys: set[str] = set()
    written_plugins = False
    out_lines: list[str] = []

    if profile._raw_lines:
        for line in profile._raw_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", ";")) or "=" not in line:
                out_lines.append(line)
                continue
            key, _value = line.split("=", 1)
            key = key.strip()
            if key in ("plugin", "plugins"):
                if not written_plugins:
                    for plugin in profile.plugins:
                        out_lines.append(f"plugin={plugin}")
                    written_plugins = True
                continue
            if key in kv:
                if key not in written_keys:
                    out_lines.append(f"{key}={kv[key]}")
                    written_keys.add(key)
                continue
            if key in profile.extra and key not in written_keys:
                out_lines.append(f"{key}={profile.extra[key]}")
                written_keys.add(key)

    for key in _SERIALIZED_KEYS:
        if key not in written_keys:
            # Skip empty optional identifiers when creating from scratch unless set.
            if key in ("steam_id", "exe", "name") and not kv[key]:
                continue
            out_lines.append(f"{key}={kv[key]}")
            written_keys.add(key)
            if key == "enabled" and not written_plugins and profile.plugins:
                for plugin in profile.plugins:
                    out_lines.append(f"plugin={plugin}")
                written_plugins = True

    if not written_plugins and profile.plugins:
        for plugin in profile.plugins:
            out_lines.append(f"plugin={plugin}")

    for key, value in profile.extra.items():
        if key not in written_keys:
            out_lines.append(f"{key}={value}")
            written_keys.add(key)

    return "\n".join(out_lines) + "\n"


def load_profile(path: Path | str) -> PcGameProfile:
    p = Path(path)
    return parse_profile_text(p.read_text(encoding="utf-8"), path=p)


def profile_filename(name: str, steam_id: str = "") -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    if not slug:
        slug = f"steam_{steam_id.strip()}" if steam_id.strip() else "game"
    return f"{slug}.conf"


def save_profile(profile: PcGameProfile, path: Optional[Path | str] = None,
                 profiles_dir: Optional[Path] = None) -> Path:
    target = Path(path) if path is not None else profile.path
    if target is None:
        folder = profiles_dir or default_profiles_dir()
        target = folder / profile_filename(profile.name, profile.steam_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = format_profile(profile)
    target.write_text(text, encoding="utf-8")
    profile.path = target
    profile._raw_lines = text.splitlines()
    return target


def list_profiles(profiles_dir: Optional[Path] = None) -> list[PcGameProfile]:
    folder = profiles_dir or default_profiles_dir()
    if not folder.is_dir():
        return []
    profiles: list[PcGameProfile] = []
    for path in sorted(folder.glob("*.conf")):
        try:
            profiles.append(load_profile(path))
        except OSError:
            continue
    return profiles


# --- Steam library discovery -----------------------------------------------------------------

_VDF_KV_RE = re.compile(r'^\s*"([^"]+)"\s+"((?:\\.|[^"\\])*)"\s*$')


def _parse_vdf_flat_kvs(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in text.splitlines():
        match = _VDF_KV_RE.match(line)
        if match:
            key = match.group(1)
            val = match.group(2).replace("\\\\", "\\").replace('\\"', '"')
            pairs.append((key, val))
    return pairs


def _parse_acf_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key, val in _parse_vdf_flat_kvs(text):
        lower = key.lower()
        if lower in ("appid", "name", "installdir") and lower not in fields:
            fields[lower] = val
    return fields


def discover_steam_games(
    steam_dirs: Optional[Iterable[Path | str]] = None,
) -> list[tuple[str, str, Path]]:
    """Scan Steam libraryfolders.vdf and appmanifest_*.acf -> [(app_id, name, install_dir)]."""
    roots = [Path(p) for p in steam_dirs] if steam_dirs is not None else default_steam_dirs()
    library_roots: list[Path] = []
    seen_libs: set[str] = set()

    def add_lib(candidate: Path) -> None:
        if not candidate.is_dir():
            return
        try:
            key = os.path.realpath(candidate)
        except OSError:
            key = str(candidate)
        if key not in seen_libs:
            seen_libs.add(key)
            library_roots.append(candidate)

    for root in roots:
        if not root.is_dir():
            continue
        add_lib(root)
        vdf = root / "steamapps" / "libraryfolders.vdf"
        if vdf.is_file():
            try:
                text = vdf.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for key, val in _parse_vdf_flat_kvs(text):
                if key.lower() == "path" and val:
                    add_lib(Path(val))

    games: list[tuple[str, str, Path]] = []
    seen_app_ids: set[str] = set()
    for lib in library_roots:
        steamapps = lib / "steamapps"
        if not steamapps.is_dir():
            continue
        for manifest in sorted(steamapps.glob("appmanifest_*.acf")):
            try:
                fields = _parse_acf_fields(manifest.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            app_id = fields.get("appid", "").strip()
            name = fields.get("name", "").strip()
            installdir = fields.get("installdir", "").strip()
            if not app_id or not name or app_id in seen_app_ids:
                continue
            seen_app_ids.add(app_id)
            install_path = steamapps / "common" / installdir if installdir else steamapps / "common"
            games.append((app_id, name, install_path))

    games.sort(key=lambda item: item[1].lower())
    return games


# --- Layer & plugins status ------------------------------------------------------------------


@dataclass
class LayerStatus:
    layer_so: bool
    upscaler_so: bool
    rt_denoiser_so: bool
    implicit_json: bool
    layers_dir: Path
    implicit_layer_dir: Path

    @property
    def ready(self) -> bool:
        return self.layer_so and self.implicit_json


def detect_layer_status(
    layers_dir: Optional[Path | str] = None,
    implicit_layer_dir: Optional[Path | str] = None,
) -> LayerStatus:
    layers = Path(layers_dir) if layers_dir is not None else default_layers_dir()
    implicit = Path(implicit_layer_dir) if implicit_layer_dir is not None else default_implicit_layer_dir()
    return LayerStatus(
        layer_so=(layers / "libbine_shader_mods.so").is_file(),
        upscaler_so=(layers / "libbine_upscaler.so").is_file(),
        rt_denoiser_so=(layers / "libbine_rt_denoiser.so").is_file(),
        implicit_json=(implicit / "VkLayer_bine_implicit.json").is_file(),
        layers_dir=layers,
        implicit_layer_dir=implicit,
    )


# --- Steam launch options --------------------------------------------------------------------


def build_steam_launch_options(
    profile: PcGameProfile,
    log_path: Optional[Path | str] = None,
    diagnostics: bool = False,
) -> str:
    """Build Steam launch options string with all env vars strictly BEFORE %command%."""
    envs: list[str] = []
    if not profile.enabled:
        envs.append("DISABLE_BINE_MODS=1")
    else:
        if diagnostics or profile.diagnostics:
            envs.append("BINE_UPSCALER_DIAGNOSTICS=1")
        if log_path is not None and str(log_path).strip():
            envs.append(f"BINE_LOG_FILE={shlex.quote(str(log_path))}")
    envs.append("%command%")
    return " ".join(envs)
