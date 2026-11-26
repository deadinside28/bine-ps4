# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The launcher's PC Games tab: universal Vulkan layer profiles (~/.config/bine/games/*.conf)."""

from bbport_launcher_common import *  # noqa: F401,F403
from bine_pc_games import (
    FRAME_GEN_MODES,
    SCALE_MODES,
    UPSCALER_BACKENDS,
    UPSCALER_ROLES,
    PcGameProfile,
    build_steam_launch_options,
    default_profiles_dir,
    detect_layer_status,
    discover_steam_games,
    list_profiles,
    profile_filename,
    save_profile,
)


class PcGamesPage:
    """Part of LauncherWindow (bbport_launcher.py)."""

    def build_pc_games_page(self):
        self._pc_loading = False
        self.pc_profiles = []
        self.pc_current_profile = None

        page = Adw.PreferencesPage()

        # 1. Layer & plugins status
        status_group = Adw.PreferencesGroup(title=tr("Статус слоя и плагинов"))
        self.pc_layer_status_row = Adw.ActionRow(title="VkLayer_bine_shader_mods")
        self.pc_layer_status_row.add_suffix(
            flat_button("view-refresh-symbolic", tr("Обновить"), lambda _b: self.refresh_pc_layer_status())
        )
        status_group.add(self.pc_layer_status_row)

        self.pc_plugins_status_row = Adw.ActionRow(title=tr("Доступные плагины"))
        status_group.add(self.pc_plugins_status_row)
        page.add(status_group)

        # 2. Profiles list & discovery
        profiles_group = Adw.PreferencesGroup(title=tr("Профили игр"))
        self.pc_profile_row = combo_row(tr("Профиль игры"), None, [(tr("Нет профилей"), "")], "")
        self.pc_profile_row.connect("notify::selected", self.on_pc_profile_selected)
        profiles_group.add(self.pc_profile_row)

        actions_row = Adw.ActionRow(
            title=tr("Добавить игру"),
            subtitle=str(default_profiles_dir()),
        )
        scan_btn = Gtk.Button(label=tr("Сканировать Steam"), valign=Gtk.Align.CENTER)
        scan_btn.connect("clicked", self.on_pc_scan_steam)
        actions_row.add_suffix(scan_btn)

        add_exe_btn = Gtk.Button(label=tr("Добавить .exe игры"), valign=Gtk.Align.CENTER)
        add_exe_btn.connect("clicked", self.on_pc_add_exe)
        actions_row.add_suffix(add_exe_btn)
        profiles_group.add(actions_row)
        page.add(profiles_group)

        # 3. Selected game settings
        settings_group = Adw.PreferencesGroup(title=tr("Настройки игры"))
        self.pc_enabled_row = Adw.SwitchRow(title=tr("Включён"))
        self.pc_name_row = Adw.EntryRow(title=tr("Название игры"))
        self.pc_exe_row = Adw.EntryRow(title=tr("Исполняемый файл (.exe)"))
        self.pc_steam_id_row = Adw.EntryRow(title="Steam AppID")
        self.pc_plugin_upscaler_row = Adw.SwitchRow(
            title=tr("Плагин апскейлера"), subtitle="libbine_upscaler.so"
        )
        self.pc_plugin_denoiser_row = Adw.SwitchRow(
            title=tr("Плагин RT-денойзера"), subtitle="libbine_rt_denoiser.so"
        )
        self.pc_upscaler_backend_row = combo_row(
            tr("Апскейлер и модель"), None, UPSCALER_BACKENDS, "fsr31"
        )
        self.pc_upscaler_role_row = combo_row(
            tr("Режим перехвата апскейлера"), None, UPSCALER_ROLES, "synthesized"
        )
        self.pc_frame_gen_row = combo_row(
            tr("Генерация кадров"), None, FRAME_GEN_MODES, "off"
        )
        self.pc_scale_mode_row = combo_row(
            tr("Режим масштабирования"), None, SCALE_MODES, "drs_viewport"
        )
        self.pc_render_scale_row = Adw.SpinRow.new_with_range(0.50, 1.00, 0.01)
        self.pc_render_scale_row.set_title(tr("Масштаб рендера"))
        self.pc_render_scale_row.set_digits(2)
        self.pc_render_scale_row.set_value(0.67)

        self.pc_ui_bypass_row = Adw.SwitchRow(title=tr("Обход UI (UI Bypass)"))
        self.pc_overlay_row = Adw.SwitchRow(title=tr("Оверлей (Insert)"))
        self.pc_diag_row = Adw.SwitchRow(title=tr("Диагностика"))

        for row in (
            self.pc_enabled_row,
            self.pc_name_row,
            self.pc_exe_row,
            self.pc_steam_id_row,
            self.pc_plugin_upscaler_row,
            self.pc_plugin_denoiser_row,
            self.pc_upscaler_backend_row,
            self.pc_upscaler_role_row,
            self.pc_frame_gen_row,
            self.pc_scale_mode_row,
            self.pc_render_scale_row,
            self.pc_ui_bypass_row,
            self.pc_overlay_row,
            self.pc_diag_row,
        ):
            settings_group.add(row)

        for switch in (
            self.pc_enabled_row,
            self.pc_plugin_upscaler_row,
            self.pc_plugin_denoiser_row,
            self.pc_ui_bypass_row,
            self.pc_overlay_row,
            self.pc_diag_row,
        ):
            switch.connect("notify::active", self.on_pc_setting_changed)
        for entry in (self.pc_name_row, self.pc_exe_row, self.pc_steam_id_row):
            entry.connect("changed", self.on_pc_setting_changed)
        for combo in (
            self.pc_upscaler_backend_row,
            self.pc_upscaler_role_row,
            self.pc_frame_gen_row,
            self.pc_scale_mode_row,
        ):
            combo.connect("notify::selected", self.on_pc_setting_changed)
        self.pc_render_scale_row.connect("notify::value", self.on_pc_setting_changed)

        page.add(settings_group)

        # 4. Steam Launch Options & Save
        launch_group = Adw.PreferencesGroup(title=tr("Параметры запуска Steam"))
        self.pc_launch_opts_row = Adw.EntryRow(
            title=tr("Параметры запуска Steam"), editable=False
        )
        copy_btn = Gtk.Button(label=tr("Копировать параметры запуска"), valign=Gtk.Align.CENTER)
        copy_btn.connect("clicked", self.on_pc_copy_launch_options)
        self.pc_launch_opts_row.add_suffix(copy_btn)
        launch_group.add(self.pc_launch_opts_row)

        self.pc_save_row = Adw.ActionRow(title=tr("Конфигурация профиля"))
        save_btn = Gtk.Button(label=tr("Сохранить профиль"), valign=Gtk.Align.CENTER)
        save_btn.add_css_class("suggested-action")
        save_btn.connect("clicked", self.on_pc_save_profile)
        self.pc_save_row.add_suffix(save_btn)
        launch_group.add(self.pc_save_row)
        page.add(launch_group)

        self.refresh_pc_layer_status()
        self.refresh_pc_profiles()
        return page

    def refresh_pc_layer_status(self):
        status = detect_layer_status()
        if status.ready:
            layer_text = tr("Установлен ({})").format(status.layers_dir / "libbine_shader_mods.so")
        else:
            missing = []
            if not status.layer_so:
                missing.append("libbine_shader_mods.so")
            if not status.implicit_json:
                missing.append("VkLayer_bine_implicit.json")
            layer_text = tr("Не найден: {}").format(", ".join(missing))
        self.pc_layer_status_row.set_subtitle(layer_text)

        upscaler_state = tr("установлен") if status.upscaler_so else tr("отсутствует")
        denoiser_state = tr("установлен") if status.rt_denoiser_so else tr("отсутствует")
        self.pc_plugins_status_row.set_subtitle(
            f"libbine_upscaler.so: {upscaler_state} · libbine_rt_denoiser.so: {denoiser_state}"
        )

    def refresh_pc_profiles(self, select_path=None):
        self._pc_loading = True
        try:
            self.pc_profiles = list_profiles()
            if not self.pc_profiles:
                choices = [(tr("Новый профиль"), "__new__")]
                self.pc_profile_row.set_model(Gtk.StringList.new([c[0] for c in choices]))
                self.pc_profile_row.values = [c[1] for c in choices]
                self.pc_profile_row.set_selected(0)
                self._load_pc_profile_into_ui(PcGameProfile())
                return

            choices = []
            for idx, prof in enumerate(self.pc_profiles):
                label = prof.name or (prof.path.stem if prof.path else f"Profile {idx + 1}")
                if prof.exe:
                    label = f"{label} ({prof.exe})"
                choices.append((label, str(idx)))

            self.pc_profile_row.set_model(Gtk.StringList.new([c[0] for c in choices]))
            self.pc_profile_row.values = [c[1] for c in choices]

            target_idx = 0
            if select_path is not None:
                for idx, prof in enumerate(self.pc_profiles):
                    if prof.path == Path(select_path):
                        target_idx = idx
                        break
            self.pc_profile_row.set_selected(target_idx)
            self._load_pc_profile_into_ui(self.pc_profiles[target_idx])
        finally:
            self._pc_loading = False

    def on_pc_profile_selected(self, *_args):
        if self._pc_loading:
            return
        val = combo_value(self.pc_profile_row)
        if val == "__new__" or not val.isdigit():
            return
        idx = int(val)
        if 0 <= idx < len(self.pc_profiles):
            self._load_pc_profile_into_ui(self.pc_profiles[idx])

    def _load_pc_profile_into_ui(self, profile):
        self._pc_loading = True
        try:
            self.pc_current_profile = profile
            self.pc_enabled_row.set_active(profile.enabled)
            self.pc_name_row.set_text(profile.name)
            self.pc_exe_row.set_text(profile.exe)
            self.pc_steam_id_row.set_text(profile.steam_id)
            self.pc_plugin_upscaler_row.set_active(profile.has_plugin("libbine_upscaler.so"))
            self.pc_plugin_denoiser_row.set_active(profile.has_plugin("libbine_rt_denoiser.so"))
            self._set_combo_value(self.pc_upscaler_backend_row, profile.upscaler_backend)
            self._set_combo_value(self.pc_upscaler_role_row, profile.upscaler_role)
            self._set_combo_value(self.pc_frame_gen_row, profile.frame_gen)
            self._set_combo_value(self.pc_scale_mode_row, profile.scale_mode)
            self.pc_render_scale_row.set_value(profile.render_scale)
            self.pc_ui_bypass_row.set_active(profile.ui_bypass)
            self.pc_overlay_row.set_active(profile.overlay)
            self.pc_diag_row.set_active(profile.diagnostics)
            self._update_pc_launch_options_preview()
        finally:
            self._pc_loading = False

    @staticmethod
    def _set_combo_value(row, value):
        if value in row.values:
            row.set_selected(row.values.index(value))
        else:
            row.set_selected(0)

    def _collect_pc_profile_from_ui(self):
        profile = self.pc_current_profile or PcGameProfile()
        profile.enabled = self.pc_enabled_row.get_active()
        profile.name = self.pc_name_row.get_text().strip()
        profile.exe = self.pc_exe_row.get_text().strip()
        profile.steam_id = self.pc_steam_id_row.get_text().strip()
        profile.set_plugin("libbine_upscaler.so", self.pc_plugin_upscaler_row.get_active())
        profile.set_plugin("libbine_rt_denoiser.so", self.pc_plugin_denoiser_row.get_active())
        profile.sync_intercept_roles()
        profile.upscaler_backend = combo_value(self.pc_upscaler_backend_row)
        profile.upscaler_role = combo_value(self.pc_upscaler_role_row)
        profile.frame_gen = combo_value(self.pc_frame_gen_row)
        profile.scale_mode = combo_value(self.pc_scale_mode_row)
        profile.render_scale = round(self.pc_render_scale_row.get_value(), 2)
        profile.ui_bypass = self.pc_ui_bypass_row.get_active()
        profile.overlay = self.pc_overlay_row.get_active()
        profile.diagnostics = self.pc_diag_row.get_active()
        return profile

    def on_pc_setting_changed(self, *_args):
        if self._pc_loading:
            return
        self._update_pc_launch_options_preview()

    def _update_pc_launch_options_preview(self):
        profile = self._collect_pc_profile_from_ui()
        opts = build_steam_launch_options(profile, diagnostics=profile.diagnostics)
        self.pc_launch_opts_row.set_text(opts)
        target = profile.path or (default_profiles_dir() / profile_filename(profile.name, profile.steam_id))
        self.pc_save_row.set_subtitle(str(target))

    def on_pc_copy_launch_options(self, _button):
        text = self.pc_launch_opts_row.get_text()
        self.get_clipboard().set(text)
        self.toasts.add_toast(Adw.Toast(title=tr("Параметры запуска скопированы")))

    def on_pc_save_profile(self, _button):
        profile = self._collect_pc_profile_from_ui()
        if not profile.name and not profile.exe and not profile.steam_id:
            self.toasts.add_toast(Adw.Toast(title=tr("Укажите название игры или .exe")))
            return
        try:
            saved_path = save_profile(profile)
        except OSError as error:
            self.toasts.add_toast(Adw.Toast(title=tr("Не удалось сохранить профиль: {}").format(error)))
            return
        self.refresh_pc_profiles(select_path=saved_path)
        self.toasts.add_toast(Adw.Toast(title=tr("Профиль сохранён: {}").format(saved_path.name)))

    def on_pc_add_exe(self, _button):
        dialog = Gtk.FileDialog(title=tr("Выбрать .exe игры"))
        exe_filter = Gtk.FileFilter()
        exe_filter.set_name("Windows executables (*.exe)")
        exe_filter.add_pattern("*.exe")
        exe_filter.add_pattern("*.EXE")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(exe_filter)
        dialog.set_filters(filters)
        dialog.set_default_filter(exe_filter)

        def finish(dlg, result):
            try:
                chosen = dlg.open_finish(result)
            except GLib.Error:
                return
            if not chosen or not chosen.get_path():
                return
            exe_path = Path(chosen.get_path())
            profile = PcGameProfile(
                name=exe_path.stem,
                exe=exe_path.name,
                plugins=[],
            )
            profile.set_plugin("libbine_upscaler.so", True)
            self._load_pc_profile_into_ui(profile)

        dialog.open(self, None, finish)

    def on_pc_scan_steam(self, _button):
        games = discover_steam_games()
        if not games:
            self.toasts.add_toast(Adw.Toast(title=tr("Игры Steam не найдены")))
            return

        picker = Gtk.Window(
            transient_for=self,
            modal=True,
            title=tr("Игры Steam"),
            default_width=480,
            default_height=520,
        )
        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8,
                       margin_top=12, margin_bottom=12, margin_start=12, margin_end=12)
        search = Gtk.SearchEntry(placeholder_text=tr("Поиск игры…"))
        vbox.append(search)

        listbox = Gtk.ListBox(css_classes=["boxed-list"])
        listbox.set_selection_mode(Gtk.SelectionMode.NONE)
        rows = []
        for app_id, name, install_dir in games:
            row = Adw.ActionRow(title=GLib.markup_escape_text(name),
                                subtitle=f"AppID {app_id} · {install_dir}")
            row.set_activatable(True)
            row._steam_game = (app_id, name, install_dir)
            row.connect("activated", lambda r: self._pick_steam_game(r._steam_game, picker))
            listbox.append(row)
            rows.append(row)

        def on_search_changed(entry):
            query = entry.get_text().strip().lower()
            for r in rows:
                _aid, gname, _idir = r._steam_game
                r.set_visible(not query or query in gname.lower() or query in _aid)

        search.connect("search-changed", on_search_changed)
        scroller = Gtk.ScrolledWindow(vexpand=True, child=listbox)
        vbox.append(scroller)
        picker.set_child(vbox)
        picker.present()

    def _pick_steam_game(self, game_tuple, picker):
        app_id, name, install_dir = game_tuple
        picker.close()
        for existing in self.pc_profiles:
            if existing.steam_id == app_id:
                idx = self.pc_profiles.index(existing)
                self.pc_profile_row.set_selected(idx)
                return
        exe_name = ""
        if install_dir.is_dir():
            exes = sorted(install_dir.glob("*.exe"))
            if exes:
                exe_name = exes[0].name
        profile = PcGameProfile(name=name, steam_id=app_id, exe=exe_name)
        profile.set_plugin("libbine_upscaler.so", True)
        self._load_pc_profile_into_ui(profile)
