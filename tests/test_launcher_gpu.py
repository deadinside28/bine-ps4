# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Headless tests for the launcher, including the GPU choice passed as BB_GPU_ID."""
from paths import ROOT
import ast
import inspect
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

# The launcher's window needs GTK; these tests use its functions only.
gi = types.ModuleType("gi")
gi.require_version = lambda *_args: None
gi.repository = mock.MagicMock()
# Real classes for the window's bases: LauncherWindow also inherits the page mixins
# (bbport_launcher_*.py), and a mock base next to them is a metaclass conflict.
gi.repository.Adw.ApplicationWindow = type("ApplicationWindow", (), {})
gi.repository.Adw.Application = type("Application", (), {})
sys.modules.setdefault("gi", gi)
sys.modules.setdefault("gi.repository", gi.repository)
sys.path.insert(0, str(ROOT / "launcher"))
import bbport_launcher as launcher  # noqa: E402

GPUS = ("0\t0x8086\tintegrated\tIntel(R) UHD Graphics 630\t0\n"
        "1\t0x10de\tdiscrete\tNVIDIA GeForce RTX 4060 Laptop GPU\t1\n"
        "2\t0x10005\tcpu\tllvmpipe (LLVM 21.1.8, 256 bits)\t0\n")


class LauncherGpuTests(unittest.TestCase):
    def setUp(self):
        run = mock.patch.object(launcher.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 0, stdout=GPUS, stderr=""))
        self.run = run.start()
        self.addCleanup(run.stop)
        self.settings = dict(launcher.DEFAULTS, game_dir="/games/CUSA03173", user_dir="")

    def test_gpus_listed_in_vulkans_order(self):
        gpus = launcher.connected_gpus()
        self.assertEqual([(index, name, best) for index, _vendor, _kind, name, best in gpus],
                         [(0, "Intel(R) UHD Graphics 630", False),
                          (1, "NVIDIA GeForce RTX 4060 Laptop GPU", True),
                          (2, "llvmpipe (LLVM 21.1.8, 256 bits)", False)])
        self.assertEqual(self.run.call_args.args[0][1:], ["--gpus"])

    def test_chosen_gpu_passed_by_index(self):
        self.settings["gpu"] = "Intel(R) UHD Graphics 630"
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BB_GPU_ID", None)
            self.assertEqual(launcher.game_environment(self.settings).get("BB_GPU_ID"), "0")

    def test_auto_and_missing_gpu_leave_the_choice_to_the_port(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BB_GPU_ID", None)
            self.assertNotIn("BB_GPU_ID", launcher.game_environment(self.settings))
            self.settings["gpu"] = "AMD Radeon RX 580"
            self.assertNotIn("BB_GPU_ID", launcher.game_environment(self.settings))

    def test_shell_gpu_id_wins(self):
        self.settings["gpu"] = "Intel(R) UHD Graphics 630"
        with mock.patch.dict(os.environ, {"BB_GPU_ID": "1"}):
            self.assertEqual(launcher.game_environment(self.settings)["BB_GPU_ID"], "1")

    def test_shell_draw_pipe_wins(self):
        # The stored setting is the default, not a command: BB_DRAW_PIPE from the shell (a D1
        # run, an A/B) must survive the launcher.
        self.settings["draw_pipe"] = "1"
        with mock.patch.dict(os.environ, {"BB_DRAW_PIPE": "0"}):
            self.assertEqual(launcher.game_environment(self.settings)["BB_DRAW_PIPE"], "0")

    def test_draw_pipe_setting_dropped_under_game_vk_direct(self):
        self.settings["draw_pipe"] = "1"
        for mode in ("1", "on", "true", "verify"):
            with mock.patch.dict(os.environ, {"BB_GAME_VK_DIRECT": mode}, clear=False):
                os.environ.pop("BB_DRAW_PIPE", None)
                self.assertNotIn("BB_DRAW_PIPE", launcher.game_environment(self.settings))

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BB_DRAW_PIPE", None)
            os.environ.pop("BB_GAME_VK_DIRECT", None)
            self.settings["extra_env"] = "BB_GAME_VK_DIRECT=1"
            self.assertNotIn("BB_DRAW_PIPE", launcher.game_environment(self.settings))

    def test_explicit_draw_pipe_respected_under_game_vk_direct(self):
        self.settings["draw_pipe"] = "1"
        with mock.patch.dict(os.environ, {"BB_GAME_VK_DIRECT": "1", "BB_DRAW_PIPE": "1"}):
            self.assertEqual(launcher.game_environment(self.settings)["BB_DRAW_PIPE"], "1")

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BB_DRAW_PIPE", None)
            os.environ.pop("BB_GAME_VK_DIRECT", None)
            self.settings["extra_env"] = "BB_GAME_VK_DIRECT=1 BB_DRAW_PIPE=1"
            self.assertEqual(launcher.game_environment(self.settings)["BB_DRAW_PIPE"], "1")

    def test_draw_pipe_setting_kept_without_game_vk_direct(self):
        self.settings["draw_pipe"] = "1"
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BB_DRAW_PIPE", None)
            os.environ.pop("BB_GAME_VK_DIRECT", None)
            env_default = launcher.game_environment(self.settings)
            self.assertEqual(env_default.get("BB_GAME_VK_DIRECT"), "1")
            self.assertIsNone(env_default.get("BB_DRAW_PIPE"))
            self.settings["game_vk_direct"] = False
            self.assertEqual(launcher.game_environment(self.settings).get("BB_DRAW_PIPE"), "1")
        self.settings["game_vk_direct"] = True
        with mock.patch.dict(os.environ, {"BB_GAME_VK_DIRECT": "0"}, clear=False):
            os.environ.pop("BB_DRAW_PIPE", None)
            self.assertEqual(launcher.game_environment(self.settings).get("BB_DRAW_PIPE"), "1")

    def test_shader_precompile_gpl_env_mapping(self):
        cases = {
            "sync": ("1", "1"),
            "async": ("1", "0"),
            "auto": ("1", "1"),
            "off": ("0", None),
        }
        for mode, (expected_gpl, expected_sync) in cases.items():
            with self.subTest(mode=mode):
                self.settings["shader_precompile_gpl"] = mode
                self.settings["game_vk_direct"] = True
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("BB_SHADER_PRECOMPILE_GPL", None)
                    os.environ.pop("BB_SHADER_PRECOMPILE_SYNC", None)
                    os.environ.pop("BB_GAME_VK_DIRECT", None)
                    env = launcher.game_environment(self.settings)
                    self.assertEqual(env.get("BB_SHADER_PRECOMPILE_GPL"), expected_gpl)
                    self.assertEqual(env.get("BB_SHADER_PRECOMPILE_SYNC"), expected_sync)

    def test_shader_precompile_gpl_schema_and_choices(self):
        perf = next(s for s in launcher.SETTINGS_SCHEMA["sections"] if s["id"] == "performance")
        item = next(i for i in perf["items"] if i["key"] == "shader_precompile_gpl")
        self.assertEqual(item["type"], "choice")
        self.assertEqual(item["default"], "sync")
        self.assertEqual(item["platforms"], ["linux", "windows"])
        self.assertEqual([c["value"] for c in item["choices"]], ["sync", "async", "auto", "off"])
        for c in item["choices"]:
            for lang in ("ru", "en", "pt_BR", "zh_CN", "fr_FR"):
                self.assertTrue(c.get(lang), f"missing {lang} label for {c['value']}")
                self.assertTrue(c.get("description", {}).get(lang), f"missing {lang} description for {c['value']}")
        self.assertEqual(
            [v for _, v, *_ in launcher.SHADER_PRECOMPILE_GPL],
            ["sync", "async", "auto", "off"],
        )
        import bbport_i18n
        for lang_code, mapping in (
            ("en", bbport_i18n.EN),
            ("pt_BR", bbport_i18n.PT_BR),
            ("zh_CN", bbport_i18n.ZH_CN),
            ("fr_FR", bbport_i18n.FR_FR),
        ):
            self.assertIn("Прекомпиляция шейдеров (GPL)", mapping, lang_code)
            self.assertIn("Шейдеры", mapping, lang_code)
            for label, _val, note in launcher.SHADER_PRECOMPILE_GPL:
                self.assertIn(label, mapping, f"{lang_code} missing {label}")
                self.assertIn(note, mapping, f"{lang_code} missing {note}")


class LauncherIntegrityTests(unittest.TestCase):
    def test_all_launcher_python_compiles(self):
        source_dir = ROOT / "launcher"
        with tempfile.TemporaryDirectory() as work:
            for path in sorted(source_dir.rglob("*.py")):
                with self.subTest(path=path.relative_to(ROOT)):
                    compiled = Path(work) / path.relative_to(source_dir).with_suffix(".pyc")
                    py_compile.compile(str(path), str(compiled), doraise=True)

    def test_window_and_mixins_have_no_dangling_self_references(self):
        window = launcher.LauncherWindow
        # Methods supplied by Adw.ApplicationWindow and its GTK/GObject bases.
        defined = {"add_breakpoint", "connect", "get_clipboard", "get_current_breakpoint",
                   "set_content", "set_default_size"}
        # Widgets and startup state assigned by helpers called while building the window.
        initializers = {"fill_displays", "game_problem", "on_section_selected"}
        # This flag belongs to the asynchronous build lifecycle and is read with a default.
        initializers.add("stop_fsr411_build")
        references = []
        for cls in window.__mro__[:window.__mro__.index(gi.repository.Adw.ApplicationWindow)]:
            path = Path(inspect.getsourcefile(cls))
            tree = ast.parse(path.read_text(encoding="utf-8"))
            class_node = next(node for node in tree.body
                              if isinstance(node, ast.ClassDef) and node.name == cls.__name__)
            defined.update(vars(cls))
            for method in class_node.body:
                if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                initializes = (method.name == "__init__" or method.name.startswith("build")
                               or method.name in initializers)
                for node in ast.walk(method):
                    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                            and node.value.id == "self"):
                        if isinstance(node.ctx, ast.Store) and initializes:
                            defined.add(node.attr)
                        elif not isinstance(node.ctx, ast.Store):
                            references.append((node.attr, path.name, node.lineno))
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                            and node.func.id in {"getattr", "hasattr"} and len(node.args) >= 2
                            and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
                            and isinstance(node.args[1], ast.Constant)
                            and isinstance(node.args[1].value, str)):
                        references.append((node.args[1].value, path.name, node.lineno))
        missing = [f"{file}:{line} self.{name}" for name, file, line in references
                   if name not in defined]
        self.assertFalse(missing, "\n".join(sorted(missing)))

    def test_about_page_shows_version(self):
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        window = launcher.LauncherWindow.__new__(launcher.LauncherWindow)
        with (mock.patch.object(launcher, "Adw") as adw,
              mock.patch.object(launcher, "Gtk"),
              mock.patch.object(launcher, "tr", side_effect=lambda text: text)):
            window.build_about_page()
        adw.ActionRow.assert_any_call(title="Версия", subtitle=version)

    def test_trophy_summary_and_rows_for_all_grades(self):
        grades = {"P": "Платиновый", "G": "Золотой", "S": "Серебряный", "B": "Бронзовый"}
        self.assertEqual(launcher.LauncherWindow.TROPHY_GRADES, grades)
        trophies = [
            dict(id=index, grade=grade, hidden=grade == "B", unlocked=grade == "P",
                 name=f"Trophy {grade}", detail=f"Detail {grade}", icon=None, time=None)
            for index, grade in enumerate(grades)
        ]
        content = dict(total=4, unlocked=1, named=True, trophies=trophies,
                       grades={grade: (int(grade == "P"), 1) for grade in grades})
        window = launcher.LauncherWindow.__new__(launcher.LauncherWindow)
        window.settings = {"user_dir": "/test/user", "language": "1"}
        window.trophy_page = mock.Mock()
        window.trophy_groups = []
        page = sys.modules[launcher.TrophiesPage.__module__]
        summary_row = mock.Mock()
        rows = [mock.Mock() for _ in trophies]
        with (mock.patch.object(page.trophy_list, "load", return_value=content) as load,
              mock.patch.object(page, "tr", side_effect=lambda text: text),
              mock.patch.object(page, "Adw") as adw,
              mock.patch.object(page, "Gtk") as gtk,
              mock.patch.object(page, "GLib") as glib):
            adw.ActionRow.side_effect = [summary_row, *rows]
            glib.markup_escape_text.side_effect = lambda text: text
            window.refresh_trophies()

        load.assert_called_once_with(Path("/test/user"), "1")
        summary_row.set_subtitle.assert_called_once_with(
            "Платиновый: 1/1, Золотой: 0/1, Серебряный: 0/1, Бронзовый: 0/1")
        self.assertEqual(len(window.trophy_groups), 2)
        self.assertEqual(adw.ActionRow.call_args_list[1:], [
            mock.call(title="Trophy P", subtitle="Detail P"),
            mock.call(title="Trophy G", subtitle="Detail G"),
            mock.call(title="Trophy S", subtitle="Detail S"),
            mock.call(title="Скрытый трофей", subtitle="Откроется, когда будет получен"),
        ])
        self.assertEqual([call.kwargs["label"] for call in gtk.Label.call_args_list],
                         ["Платиновый\nПолучен", "Золотой", "Серебряный", "Бронзовый"])
        rows[-1].set_opacity.assert_called_once_with(0.55)


if __name__ == "__main__":
    unittest.main()
