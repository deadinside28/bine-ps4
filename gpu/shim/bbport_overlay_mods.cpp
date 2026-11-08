// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the overlay's Mods section (src/runtime_mods.c): the folders under the mods root,
// their load order and conflicts.  Turning a mod on or off only writes enabled.toml; the files
// are read when the game starts, so the page says that a restart is needed.
#include "bbport_overlay_internal.h"

#include <cstdio>
#include <string>

#include "imgui.h"

// bb-probe exports the runtime (src/runtime_mods.c) as a shared library does; weak so the GPU
// tools and tests that link libbbgpu without the runtime still load.
extern "C" {
__attribute__((weak)) int runtime_mods_count(void);
__attribute__((weak)) const char* runtime_mods_root(void);
__attribute__((weak)) const char* runtime_mods_name(int index);
__attribute__((weak)) const char* runtime_mods_version(int index);
__attribute__((weak)) const char* runtime_mods_author(int index);
__attribute__((weak)) const char* runtime_mods_description(int index);
__attribute__((weak)) const char* runtime_mods_status(int index);
__attribute__((weak)) int runtime_mods_enabled(int index);
__attribute__((weak)) int runtime_mods_priority(int index);
__attribute__((weak)) int runtime_mods_files(int index);
__attribute__((weak)) int runtime_mods_locked(int index);
__attribute__((weak)) int runtime_mods_movable(int index);
__attribute__((weak)) int runtime_mods_conflict_count(void);
__attribute__((weak)) int runtime_mods_conflict(int index, char* path, size_t path_size,
                                                char* loser, size_t loser_size, char* winner,
                                                size_t winner_size);
__attribute__((weak)) int runtime_mods_set_enabled(int index, int enabled);
__attribute__((weak)) int runtime_mods_move(int index, int delta);
__attribute__((weak)) int runtime_mods_changed(void);
}

namespace BbOverlay::detail {

void ModsSection() {
    if (!runtime_mods_count) return;
    ImGui::SeparatorText(BbSettings::MenuText("Mods", "Моды"));
    ImGui::TextDisabled("%s", runtime_mods_root ? runtime_mods_root() : "");
    ImGui::TextWrapped("%s", BbSettings::MenuText(
        "Changes are saved to enabled.toml and apply after the game restarts.",
        "Изменения сохраняются в enabled.toml и применяются после перезапуска игры."));
    if (runtime_mods_changed && runtime_mods_changed()) {
        ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.2f, 1.0f), "%s",
                           BbSettings::MenuText("Restart the game to apply the changes.",
                                                "Перезапустите игру, чтобы применить изменения."));
    }
    const int count = runtime_mods_count();
    if (!count) {
        ImGui::TextDisabled("%s", BbSettings::MenuText(
            "No mods. Put a folder with mod.toml into the mods folder (docs/MODDING.md).",
            "Модов нет. Положите папку с mod.toml в каталог модов (docs/MODDING.md)."));
        return;
    }
    if (ImGui::BeginTable("##mods", 5,
                          ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn(BbSettings::MenuText("On", "Вкл"), ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn(BbSettings::MenuText("Mod", "Мод"), ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn(BbSettings::MenuText("Priority", "Приоритет"),
                                ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn(BbSettings::MenuText("Files", "Файлы"), ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn(BbSettings::MenuText("Order", "Порядок"), ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();
        for (int i = 0; i < count; ++i) {
            ImGui::PushID(i);
            const bool locked = runtime_mods_locked && runtime_mods_locked(i);
            const bool movable = runtime_mods_movable ? runtime_mods_movable(i) != 0 : false;
            const char* status = runtime_mods_status ? runtime_mods_status(i) : "";
            bool enabled = runtime_mods_enabled && runtime_mods_enabled(i);
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::BeginDisabled(!movable || !runtime_mods_set_enabled);
            if (ImGui::Checkbox("##enabled", &enabled) && runtime_mods_set_enabled)
                runtime_mods_set_enabled(i, enabled ? 1 : 0);
            ImGui::EndDisabled();
            ImGui::TableSetColumnIndex(1);
            const char* name = runtime_mods_name ? runtime_mods_name(i) : "";
            ImGui::TextUnformatted(name[0] ? name : "?");
            if (locked) {
                ImGui::SameLine();
                ImGui::TextDisabled("(%s)", BbSettings::MenuText("launcher", "лаунчер"));
            } else if (!enabled || (status && *status && std::string(status) != "applied")) {
                ImGui::SameLine();
                ImGui::TextDisabled("(%s)", status);
            }
            const char* version = runtime_mods_version ? runtime_mods_version(i) : "";
            const char* author = runtime_mods_author ? runtime_mods_author(i) : "";
            const char* description = runtime_mods_description ? runtime_mods_description(i) : "";
            if (version[0] || author[0] || description[0]) {
                if (ImGui::BeginItemTooltip()) {
                    if (version[0]) ImGui::Text("v%s", version);
                    if (author[0]) ImGui::TextDisabled("%s", author);
                    if (description[0]) {
                        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 35.0f);
                        ImGui::TextUnformatted(description);
                        ImGui::PopTextWrapPos();
                    }
                    ImGui::EndTooltip();
                }
            }
            ImGui::TableSetColumnIndex(2);
            ImGui::Text("%d", runtime_mods_priority ? runtime_mods_priority(i) : 0);
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%d", runtime_mods_files ? runtime_mods_files(i) : 0);
            ImGui::TableSetColumnIndex(4);
            const bool can_up = movable && i > 0 &&
                                (!runtime_mods_movable || runtime_mods_movable(i - 1));
            const bool can_down = movable && i + 1 < count &&
                                  (!runtime_mods_movable || runtime_mods_movable(i + 1));
            ImGui::BeginDisabled(!can_up || !runtime_mods_move);
            if (ImGui::SmallButton(BbSettings::MenuText("Up", "Выше")) && runtime_mods_move)
                runtime_mods_move(i, -1);
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(!can_down || !runtime_mods_move);
            if (ImGui::SmallButton(BbSettings::MenuText("Down", "Ниже")) && runtime_mods_move)
                runtime_mods_move(i, 1);
            ImGui::EndDisabled();
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    const int conflicts = runtime_mods_conflict_count ? runtime_mods_conflict_count() : 0;
    char label[64];
    std::snprintf(label, sizeof(label), BbSettings::MenuText("Conflicts (%d)", "Конфликты (%d)"),
                  conflicts);
    if (!ImGui::CollapsingHeader(label)) return;
    if (!conflicts) {
        ImGui::TextDisabled("%s", BbSettings::MenuText("No two mods provide the same file.",
                                                       "Нет файлов, которые дают два мода."));
        return;
    }
    if (ImGui::BeginTable("##mod_conflicts", 3,
                          ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn(BbSettings::MenuText("File", "Файл"), ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn(BbSettings::MenuText("Overridden", "Перекрыт"),
                                ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn(BbSettings::MenuText("Winner", "Победитель"),
                                ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();
        for (int i = 0; i < conflicts; ++i) {
            char path[512], loser[160], winner[160];
            if (!runtime_mods_conflict || !runtime_mods_conflict(i, path, sizeof(path), loser,
                                                                 sizeof(loser), winner, sizeof(winner)))
                continue;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(path);
            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(loser);
            ImGui::TableSetColumnIndex(2);
            ImGui::TextUnformatted(winner);
        }
        ImGui::EndTable();
    }
}

} // namespace BbOverlay::detail
