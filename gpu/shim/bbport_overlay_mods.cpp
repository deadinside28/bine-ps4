// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the overlay's Mods section (src/runtime_mods.c): the folders under the mods root,
// their load order and conflicts.  Turning a mod on or off only writes enabled.toml; the files
// are read when the game starts, so the page says that a restart is needed.
#include "bbport_overlay_internal.h"

#include <cstdio>
#include <string>

#include "imgui.h"
#include "shim/bine_host_bridge.h"

namespace BbOverlay::detail {

void ModsSection() {
    if (!BineHost::HasModHost()) return;
    ImGui::SeparatorText(BbSettings::MenuText("Mods", "Моды"));
    ImGui::TextDisabled("%s", BineHost::ModsRoot());
    ImGui::TextWrapped("%s", BbSettings::MenuText(
        "Changes are saved to enabled.toml and apply after the game restarts.",
        "Изменения сохраняются в enabled.toml и применяются после перезапуска игры."));
    if (BineHost::ModsChanged()) {
        ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.2f, 1.0f), "%s",
                           BbSettings::MenuText("Restart the game to apply the changes.",
                                                "Перезапустите игру, чтобы применить изменения."));
    }
    const int count = BineHost::ModsCount();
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
            const bool locked = BineHost::ModsLocked(i) != 0;
            const bool movable = BineHost::ModsMovable(i) != 0;
            const char* status = BineHost::ModsStatus(i);
            bool enabled = BineHost::ModsEnabled(i) != 0;
            const bool can_toggle = BineHost::CanSetModEnabled();
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::BeginDisabled(!movable || !can_toggle);
            if (ImGui::Checkbox("##enabled", &enabled) && can_toggle)
                BineHost::ModsSetEnabled(i, enabled ? 1 : 0);
            ImGui::EndDisabled();
            ImGui::TableSetColumnIndex(1);
            const char* name = BineHost::ModsName(i);
            ImGui::TextUnformatted(name[0] ? name : "?");
            if (locked) {
                ImGui::SameLine();
                ImGui::TextDisabled("(%s)", BbSettings::MenuText("launcher", "лаунчер"));
            } else if (!enabled || (status && *status && std::string(status) != "applied")) {
                ImGui::SameLine();
                ImGui::TextDisabled("(%s)", status);
            }
            const char* version = BineHost::ModsVersion(i);
            const char* author = BineHost::ModsAuthor(i);
            const char* description = BineHost::ModsDescription(i);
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
            ImGui::Text("%d", BineHost::ModsPriority(i));
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%d", BineHost::ModsFiles(i));
            ImGui::TableSetColumnIndex(4);
            const bool can_move = BineHost::CanMoveMod();
            const bool can_up = movable && i > 0 && BineHost::ModsMovable(i - 1);
            const bool can_down = movable && i + 1 < count && BineHost::ModsMovable(i + 1);
            ImGui::BeginDisabled(!can_up || !can_move);
            if (ImGui::SmallButton(BbSettings::MenuText("Up", "Выше")) && can_move)
                BineHost::ModsMove(i, -1);
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(!can_down || !can_move);
            if (ImGui::SmallButton(BbSettings::MenuText("Down", "Ниже")) && can_move)
                BineHost::ModsMove(i, 1);
            ImGui::EndDisabled();
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    const int conflicts = BineHost::ModsConflictCount();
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
            if (!BineHost::ModsConflict(i, path, sizeof(path), loser, sizeof(loser), winner,
                                        sizeof(winner)))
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
