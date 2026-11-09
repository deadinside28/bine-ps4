// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the overlay's "Collect logs" button. It runs tools/collect-logs.sh on a worker thread
// (the script asks lspci/vulkaninfo and takes seconds; the render thread must not wait for it)
// and shows the path of the archive it prints, so a player can attach it to an issue at once.
#include "bbport_overlay_internal.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "imgui.h"

namespace BbOverlay::detail {

namespace {

enum class State { Idle, Running, Done, Failed };

std::mutex support_mutex;
State support_state = State::Idle;
std::string support_text; // the archive path, or why there is none

std::string Quote(const std::string& text) {
    std::string out = "'";
    for (const char c : text) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    return out + "'";
}

/// The script next to the game: the working directory (run.sh runs from the package root), then
/// the folders above the executable (out/ in a checkout, bin/ in a package).
std::string FindScript() {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates{fs::path("tools") / "collect-logs.sh"};
    std::error_code error;
    const fs::path exe = fs::read_symlink("/proc/self/exe", error);
    if (!error) {
        candidates.push_back(exe.parent_path() / ".." / "tools" / "collect-logs.sh");
        candidates.push_back(exe.parent_path() / ".." / ".." / "tools" / "collect-logs.sh");
    }
    for (const auto& candidate : candidates) {
        if (fs::is_regular_file(candidate, error)) {
            return fs::absolute(candidate, error).lexically_normal().string();
        }
    }
    return {};
}

/// "Log archive: /path" is the script's last line; anything else is the error to show.
std::string ArchiveFromOutput(const std::string& output) {
    constexpr std::string_view marker = "Log archive: ";
    const size_t at = output.rfind(marker);
    if (at == std::string::npos) {
        return {};
    }
    std::string path = output.substr(at + marker.size());
    path = path.substr(0, path.find('\n'));
    while (!path.empty() && (path.back() == '\r' || path.back() == ' ')) {
        path.pop_back();
    }
    return path;
}

void RunCollector() {
    const auto finish = [](State state, std::string text) {
        std::lock_guard lock{support_mutex};
        support_state = state;
        support_text = std::move(text);
    };
#ifdef _WIN32
    finish(State::Failed, "tools/collect-logs.sh needs a POSIX shell: run it from the launcher");
#else
    const std::string script = FindScript();
    if (script.empty()) {
        finish(State::Failed, "tools/collect-logs.sh was not found next to the game");
        return;
    }
    const char* data = std::getenv("BB_DATA_DIR");
    const char* home = std::getenv("HOME");
    const std::string out_dir = home != nullptr && home[0] != '\0' ? home : ".";
    std::string command = "bash " + Quote(script);
    if (data != nullptr && data[0] != '\0') {
        command += " --data-dir " + Quote(data);
    }
    command += " --out " + Quote(out_dir) + " 2>&1";
    std::FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        finish(State::Failed, "could not start tools/collect-logs.sh");
        return;
    }
    std::string output;
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        if (output.size() < (64u << 10)) {
            output += buffer;
        }
    }
    const int status = pclose(pipe);
    const std::string archive = ArchiveFromOutput(output);
    if (status == 0 && !archive.empty()) {
        std::printf("Collect logs: %s\n", archive.c_str());
        finish(State::Done, archive);
        return;
    }
    const size_t tail = output.size() > 400 ? output.size() - 400 : 0;
    finish(State::Failed, output.substr(tail));
#endif
}

} // namespace

void SupportSection() {
    ImGui::SeparatorText(BbSettings::MenuText("Support", "Поддержка"));
    State state;
    std::string text;
    {
        std::lock_guard lock{support_mutex};
        state = support_state;
        text = support_text;
    }
    ImGui::BeginDisabled(state == State::Running);
    if (ImGui::Button(BbSettings::MenuText("Collect logs", "Собрать логи"))) {
        {
            std::lock_guard lock{support_mutex};
            support_state = State::Running;
            support_text.clear();
        }
        std::thread(RunCollector).detach();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    Hint(BbSettings::MenuText(
        "Packs the newest logs, version and hardware into one .tar.gz for an issue. Saves, game "
        "files and shader caches are not included; home paths and secret keys are redacted.",
        "Собирает свежие логи, версию и железо в один .tar.gz для обращения. Сохранения, файлы "
        "игры и кэши шейдеров не включаются; домашние пути и секретные ключи скрываются."));
    switch (state) {
    case State::Running:
        ImGui::TextDisabled("%s", BbSettings::MenuText("Collecting...", "Собираю..."));
        break;
    case State::Done:
        ImGui::TextWrapped("%s %s",
                           BbSettings::MenuText("Archive:", "Архив:"), text.c_str());
        if (ImGui::Button(BbSettings::MenuText("Copy path", "Копировать путь"))) {
            ImGui::SetClipboardText(text.c_str());
        }
        break;
    case State::Failed:
        ProblemText(text.c_str());
        break;
    case State::Idle:
        break;
    }
}

} // namespace BbOverlay::detail
