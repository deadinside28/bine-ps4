// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_frame_debugger.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <fmt/format.h>
#include "imgui.h"
#include "bbport_overlay_internal.h"
#include "bine_dev_inspector.h"
#include "bbport_settings.h"
#include "render/vk_frame_capture.h"

namespace BbOverlay::FrameDebugger {

namespace {

using Vulkan::FrameCapture;

std::atomic<bool> open{false};
std::shared_ptr<const FrameCapture::Frame> shown;
u64 shown_epoch = 0;
int pass_index = 0;
int draw_index = 0;
char status[512] = {};
// The pick: while waiting, the window is click-through and the next left click selects a draw.
bool pick_waiting = false;
bool click_pending = false;
ImVec2 click_at{};
std::chrono::steady_clock::time_point pick_deadline{};

const char* Label(const char* english, const char* russian) {
    return BbSettings::MenuText(english, russian);
}

std::string FormatName(vk::Format format) {
    std::string name = vk::to_string(format);
    for (char& c : name) {
        if (!std::isalnum(static_cast<unsigned char>(c))) {
            c = '_';
        }
    }
    return name;
}

std::string TargetText(const FrameCapture::Target& target) {
    if (target.address == 0) {
        return "-";
    }
    return fmt::format("{:#x} {} {}x{}", target.address, vk::to_string(target.format),
                       target.width, target.height);
}

void Copy(const char* text) {
    ImGui::SetClipboardText(text);
    std::snprintf(status, sizeof(status), "%s", text);
}

/// A draft of the mod-folder export: mod.toml, README and the draw's textures/shaders. The
/// mods-manifest format is still being merged; the README says what to change.
std::string ExportTemplate(const FrameCapture::Frame& frame, const FrameCapture::Pass& pass,
                           const FrameCapture::DrawInfo& draw) {
    namespace fs = std::filesystem;
    const fs::path dir =
        fs::path("out") / "frame_debugger_export" / fmt::format("draw_{:016x}_{:016x}", draw.vs_hash,
                                                                 draw.ps_hash);
    std::error_code ec;
    fs::create_directories(dir / "shaders", ec);
    fs::create_directories(dir / "textures", ec);
    if (ec) {
        return fmt::format("cannot create {}: {}", dir.string(), ec.message());
    }
    const auto entry = [](const char* name) { return (fs::path(name)); };
    {
        std::ofstream out(dir / "mod.toml");
        out << "# Draft for bine's mod folders (docs/MODDING_PLAN.ru.md).\n"
               "# The mods-manifest task is not merged yet: check the final mod.toml schema.\n"
               "name = \""
            << fmt::format("draw_{:016x}_{:016x}", draw.vs_hash, draw.ps_hash) << "\"\n"
            << "version = \"0.1.0\"\n"
               "author = \"\"\n"
               "description = \"Exported from the bine frame debugger\"\n"
               "game = \"\" # set the PS4 title id of the game\n"
               "priority = 100\n"
               "enabled = false\n\n"
               "[[shader]]\n"
               "stage = \"vs\"\n"
            << fmt::format("hash = \"0x{:016x}\"\n", draw.vs_hash)
            << "source = \""
            << (entry("shaders") / fmt::format("vs_{:016x}.txt", draw.vs_hash)).generic_string()
            << "\"\n\n"
               "[[shader]]\n"
               "stage = \"ps\"\n"
            << fmt::format("hash = \"0x{:016x}\"\n", draw.ps_hash)
            << "source = \""
            << (entry("shaders") / fmt::format("ps_{:016x}.txt", draw.ps_hash)).generic_string()
            << "\"\n";
        for (const auto& texture : draw.textures) {
            if (texture.address == 0) {
                continue;
            }
            out << "\n[[texture]]\n"
                << fmt::format("hash = \"0x{:016x}\"\n", texture.content_hash)
                << "file = \""
                << (entry("textures") /
                    fmt::format("{:x}_{}x{}_{}.bin", texture.address, texture.width,
                                texture.height, FormatName(texture.format)))
                       .generic_string()
                << "\"\n";
        }
    }
    {
        std::ofstream out(dir / "draw.txt");
        out << fmt::format("capture epoch: {}\n", frame.epoch);
        out << fmt::format("pass: {}\n", pass.compute ? "compute" : "graphics");
        for (size_t i = 0; i < pass.colors.size(); ++i) {
            out << fmt::format("color{} {}\n", i, TargetText(pass.colors[i]));
        }
        if (!pass.compute) {
            out << fmt::format("depth  {}\n", TargetText(pass.depth));
        }
        out << fmt::format("pipeline {:#x}\nvs {:#x}\nps {:#x}\nkey {:#x}\nindices {}\n"
                           "instances {}\nfirst_vertex {}\nfirst_instance {}\n",
                           draw.pipeline, draw.vs_hash, draw.ps_hash, draw.key, draw.num_indices,
                           draw.num_instances, draw.first_vertex, draw.first_instance);
        for (const auto& texture : draw.textures) {
            out << fmt::format("texture {} size {} hash {:016x}\n", TargetText(texture),
                               texture.size, texture.content_hash);
        }
    }
    for (const auto& shader : {std::pair<const char*, u64>{"vs", draw.vs_hash},
                               std::pair<const char*, u64>{"ps", draw.ps_hash}}) {
        std::ofstream out(dir / "shaders" /
                          fmt::format("{}_{:016x}.txt", shader.first, shader.second));
        out << fmt::format("{} program hash 0x{:016x}\n", shader.first, shader.second)
            << "A real shader dump needs BB_DUMP_SHADERS=1; this export records the hash the\n"
               "replacement will be keyed by.\n";
    }
    u32 written = 0, skipped = 0;
    u64 budget = 256ull << 20;
    for (const auto& texture : draw.textures) {
        if (texture.address == 0 || texture.size == 0 || texture.size > (64u << 20) ||
            texture.size > budget) {
            ++skipped;
            continue;
        }
        budget -= texture.size;
        std::ofstream out(dir / "textures" /
                              fmt::format("{:x}_{}x{}_{}.bin", texture.address, texture.width,
                                          texture.height, FormatName(texture.format)),
                          std::ios::binary);
        out.write(reinterpret_cast<const char*>(texture.address), texture.size);
        if (out) {
            ++written;
        }
    }
    {
        std::ofstream out(dir / "README.md");
        out << "# Frame debugger export\n\n"
               "A draft of a bine mod folder for one draw. The mods-manifest task (mod.toml\n"
               "schema, priority/conflicts) is still being merged; treat this as a starting\n"
               "point and check `docs/MODDING.md` when it lands.\n\n"
               "- `mod.toml` names the shader hashes and the texture files; `game` is empty.\n"
               "- `shaders/*.txt` hold the GCN program hashes (enable `BB_DUMP_SHADERS=1`\n"
               "  for translated shader dumps).\n"
               "- `textures/*.bin` are the guest bytes of the sampled images at capture time;\n"
               "  a GPU-written render target may hold older bytes. A 256 MiB total budget skips\n"
               "  the rest.\n"
               "- `draw.txt` has the pass targets, counts and content hashes.\n";
    }
    return fmt::format("exported {} ({} textures{})", dir.string(), written,
                       skipped ? fmt::format(", {} skipped", skipped) : "");
}

void DrawList(const FrameCapture::Pass& pass) {
    ImGui::BeginChild("##draws", ImVec2(0.0f, 250.0f * detail::base_scale), true);
    for (int i = 0; i < static_cast<int>(pass.draws.size()); ++i) {
        const auto& draw = pass.draws[static_cast<size_t>(i)];
        ImGui::PushID(i);
        char label[256];
        std::snprintf(label, sizeof(label), "#%-4d vs %016llx ps %016llx idx %u inst %u tex %zu",
                      i, static_cast<unsigned long long>(draw.vs_hash),
                      static_cast<unsigned long long>(draw.ps_hash), draw.num_indices,
                      draw.num_instances, draw.textures.size());
        if (ImGui::Selectable(label, draw_index == i)) {
            draw_index = i;
        }
        ImGui::PopID();
    }
    ImGui::EndChild();
}

/// Applies a filter to the draw selected in the list (the buttons below and the scripted tests).
void ApplyFilterImpl(SelectionFilter filter) {
    if (!shown || shown->passes.empty() || pass_index < 0 ||
        pass_index >= static_cast<int>(shown->passes.size())) {
        std::snprintf(status, sizeof(status), "%s", Label("No draw selected", "Draw не выбран"));
        return;
    }
    const auto& pass = shown->passes[static_cast<size_t>(pass_index)];
    if (pass.compute || pass.draws.empty() || draw_index < 0 ||
        draw_index >= static_cast<int>(pass.draws.size())) {
        std::snprintf(status, sizeof(status), "%s", Label("No draw selected", "Draw не выбран"));
        return;
    }
    const u64 key = pass.draws[static_cast<size_t>(draw_index)].key;
    const auto mode = filter == SelectionFilter::Hide      ? FrameCapture::Filter::Hide
                      : filter == SelectionFilter::Isolate ? FrameCapture::Filter::Isolate
                                                           : FrameCapture::Filter::Off;
    FrameCapture::SetFilter(mode, filter == SelectionFilter::Off ? 0 : key);
    std::snprintf(status, sizeof(status), "%s %016llx", Label("Filter", "Фильтр"),
                  static_cast<unsigned long long>(filter == SelectionFilter::Off ? 0 : key));
}

void DrawDetails(const FrameCapture::Frame& frame, const FrameCapture::Pass& pass,
                 const FrameCapture::DrawInfo& draw) {
    ImGui::SeparatorText(fmt::format("draw #{}  key {:016x}", draw_index,
                                     static_cast<unsigned long long>(draw.key))
                             .c_str());
    ImGui::Text("pipeline %016llx  vs %016llx  ps %016llx",
                static_cast<unsigned long long>(draw.pipeline),
                static_cast<unsigned long long>(draw.vs_hash),
                static_cast<unsigned long long>(draw.ps_hash));
    ImGui::Text("indices %u  instances %u  first vertex %u  first instance %u", draw.num_indices,
                draw.num_instances, draw.first_vertex, draw.first_instance);
    // What the v2 translator knows about this program pair (bine-dev-sdk, docs/DEV_SDK.md).
    BineDrawSemanticInfo semantics;
    if (BineQueryDrawSemantics(draw.vs_hash, draw.ps_hash, &semantics)) {
        const std::string badges = BineDev::Badges(semantics);
        ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "%s",
                           badges.empty() ? "[no semantic badges]" : badges.c_str());
        ImGui::TextDisabled("%s %u  %s %08x", Label("descriptors", "ресурсов"),
                            semantics.num_descriptors,
                            Label("surface-UV samplers", "сэмплеры поверхности"),
                            semantics.surface_uv_sampler_mask);
    } else {
        ImGui::TextDisabled("%s", Label("semantics: unknown (needs BB_SHADER_V2=on)",
                                        "семантика неизвестна (нужен BB_SHADER_V2=on)"));
    }
    if (ImGui::Button(Label("Copy VS hash", "Копировать хеш VS"))) {
        char text[32];
        std::snprintf(text, sizeof(text), "0x%016llx", static_cast<unsigned long long>(draw.vs_hash));
        Copy(text);
    }
    ImGui::SameLine();
    if (ImGui::Button(Label("Copy PS hash", "Копировать хеш PS"))) {
        char text[32];
        std::snprintf(text, sizeof(text), "0x%016llx", static_cast<unsigned long long>(draw.ps_hash));
        Copy(text);
    }
    ImGui::SameLine();
    if (ImGui::Button(Label("Copy key", "Копировать ключ"))) {
        char text[32];
        std::snprintf(text, sizeof(text), "0x%016llx", static_cast<unsigned long long>(draw.key));
        Copy(text);
    }
    ImGui::SameLine();
    if (ImGui::Button(Label("Export mod template", "Экспорт шаблона мода"))) {
        std::snprintf(status, sizeof(status), "%s",
                      ExportTemplate(frame, pass, draw).c_str());
        std::printf("Frame debugger: %s\n", status);
    }

    ImGui::Spacing();
    if (ImGui::Button(Label("Highlight (isolate this draw)",
                            "Подсветить (только этот draw)"))) {
        ApplyFilterImpl(SelectionFilter::Isolate);
    }
    ImGui::SameLine();
    if (ImGui::Button(Label("Hide this draw", "Скрыть этот draw"))) {
        ApplyFilterImpl(SelectionFilter::Hide);
    }
    ImGui::SameLine();
    if (ImGui::Button(Label("Show all", "Показать всё"))) {
        ApplyFilterImpl(SelectionFilter::Off);
    }
    u64 filter_key = 0;
    const auto filter = FrameCapture::GetFilter(filter_key);
    ImGui::TextDisabled("%s: %s", Label("Filter", "Фильтр"),
                        filter == FrameCapture::Filter::Hide     ? "hide"
                        : filter == FrameCapture::Filter::Isolate ? "isolate"
                                                                  : "off");
    if (filter != FrameCapture::Filter::Off) {
        ImGui::SameLine();
        ImGui::TextDisabled("%016llx", static_cast<unsigned long long>(filter_key));
    }

    if (draw.textures.empty()) {
        ImGui::TextDisabled("%s", Label("No sampled textures", "Нет сэмплируемых текстур"));
        return;
    }
    ImGui::SeparatorText(Label("Sampled textures", "Сэмплируемые текстуры"));
    if (ImGui::BeginTable("##textures", 4,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn(Label("Address", "Адрес"));
        ImGui::TableSetupColumn(Label("Size", "Размер"));
        ImGui::TableSetupColumn(Label("Format", "Формат"));
        ImGui::TableSetupColumn(Label("Content hash", "Хеш содержимого"));
        ImGui::TableHeadersRow();
        for (const auto& texture : draw.textures) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%#llx", static_cast<unsigned long long>(texture.address));
            ImGui::TableNextColumn();
            ImGui::Text("%ux%u (%u B)", texture.width, texture.height, texture.size);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(vk::to_string(texture.format).c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%016llx", static_cast<unsigned long long>(texture.content_hash));
        }
        ImGui::EndTable();
    }
}

void CancelPickWaiting(const char* text) {
    FrameCapture::CancelPick();
    pick_waiting = false;
    click_pending = false;
    if (text) {
        std::snprintf(status, sizeof(status), "%s", text);
    }
}

/// The click → pixel → draw selection. The ID readback may land a few frames after the click:
/// the click is kept until the copy of the captured frame is on the CPU.
bool TryPick() {
    if (!click_pending) {
        return false;
    }
    const u32 width = FrameCapture::PickWidth(), height = FrameCapture::PickHeight();
    if (width == 0 || height == 0 || !shown ||
        FrameCapture::PickEpoch() != shown_epoch) {
        return false;
    }
    // The game picture is fitted into the window keeping its aspect (the presenter's Fit).
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 target = io.DisplaySize;
    float fit_width = target.x, fit_height = target.y;
    const float aspect = FrameCapture::FrameAspect();
    if (target.x > 0.0f && target.y > 0.0f && aspect > 0.0f) {
        if (aspect > target.x / target.y) {
            fit_height = target.x / aspect;
        } else {
            fit_width = target.y * aspect;
        }
    }
    const float x0 = (target.x - fit_width) * 0.5f, y0 = (target.y - fit_height) * 0.5f;
    const float nx = (click_at.x - x0) / fit_width, ny = (click_at.y - y0) / fit_height;
    if (nx < 0.0f || nx >= 1.0f || ny < 0.0f || ny >= 1.0f) {
        click_pending = false;
        std::snprintf(status, sizeof(status), "%s",
                      Label("The click is outside the game picture", "Клик вне изображения игры"));
        return false;
    }
    const u32 px = std::min(u32(nx * float(width)), width - 1);
    const u32 py = std::min(u32(ny * float(height)), height - 1);
    u32 id = 0;
    if (!FrameCapture::PickPixel(px, py, id)) {
        return false;
    }
    click_pending = false;
    pick_waiting = false;
    if (id == 0) {
        std::snprintf(status, sizeof(status), "%s",
                      Label("No draw at this pixel (a clear or the background)",
                            "В пикселе нет draw (clear или фон)"));
        std::printf("Frame debugger: pick %u,%u: no draw\n", px, py);
        return false;
    }
    for (int i = 0; i < static_cast<int>(shown->passes.size()); ++i) {
        const auto& pass = shown->passes[static_cast<size_t>(i)];
        for (int j = 0; j < static_cast<int>(pass.draws.size()); ++j) {
            const auto& draw = pass.draws[static_cast<size_t>(j)];
            if (draw.pick_id != id) {
                continue;
            }
            pass_index = i;
            draw_index = j;
            std::snprintf(status, sizeof(status),
                          "picked draw #%d in pass #%d: vs %016llx ps %016llx", j, i,
                          static_cast<unsigned long long>(draw.vs_hash),
                          static_cast<unsigned long long>(draw.ps_hash));
            std::printf("Frame debugger: pixel %u,%u id %u: pass %d draw %d vs %016llx ps "
                        "%016llx key %016llx\n",
                        px, py, id, i, j, static_cast<unsigned long long>(draw.vs_hash),
                        static_cast<unsigned long long>(draw.ps_hash),
                        static_cast<unsigned long long>(draw.key));
            return true;
        }
    }
    std::snprintf(status, sizeof(status), "%s %u",
                  Label("The picked ID is not in this frame:", "ID нет в этом кадре:"), id);
    return false;
}

} // namespace

bool Open() {
    return open.load(std::memory_order_relaxed);
}

void SetOpen(bool value) {
    if (!value) {
        CancelPickWaiting(nullptr);
    }
    open.store(value, std::memory_order_relaxed);
}

bool Toggle() {
    const bool value = !open.load(std::memory_order_relaxed);
    if (!value) {
        CancelPickWaiting(nullptr);
    }
    open.store(value, std::memory_order_relaxed);
    return value;
}

bool CapturesInput() {
    return Open();
}

void CaptureNextFrame() {
    FrameCapture::Arm();
    std::snprintf(status, sizeof(status), "%s",
                  Label("Recording the next frame...", "Запись следующего кадра..."));
}

void ArmPick() {
    if (FrameCapture::IsArmed()) {
        std::snprintf(status, sizeof(status), "%s",
                      Label("A capture is already running: pick after it",
                            "Захват уже идёт: выберите после него"));
        return;
    }
    FrameCapture::ArmPick();
    FrameCapture::Arm();
    pick_waiting = true;
    click_pending = false;
    pick_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    std::snprintf(status, sizeof(status), "%s",
                  Label("Recording the next frame with draw IDs... click the game picture once "
                        "it is captured",
                        "Запись следующего кадра с ID draw... кликните по картинке, когда кадр "
                        "захвачен"));
}

void ApplySelectionFilter(SelectionFilter filter) {
    ApplyFilterImpl(filter);
}

void Render() {
    if (!Open()) {
        return;
    }
    const auto frame = FrameCapture::Snapshot();
    if (frame && frame->epoch != shown_epoch) {
        shown_epoch = frame->epoch;
        shown = frame;
        pass_index = 0;
        draw_index = 0;
        for (int i = 0; i < static_cast<int>(frame->passes.size()); ++i) {
            const auto& pass = frame->passes[static_cast<size_t>(i)];
            if (!pass.compute && !pass.display && !pass.draws.empty()) {
                pass_index = i;
                break;
            }
        }
        std::snprintf(status, sizeof(status), "%s", Label("Frame captured", "Кадр захвачен"));
    }
    bool keep_open = true;
    ImGui::SetNextWindowSize(ImVec2(980.0f * detail::base_scale, 720.0f * detail::base_scale),
                             ImGuiCond_Appearing);
    const ImGuiWindowFlags window_flags =
        ImGuiWindowFlags_NoCollapse | (pick_waiting ? ImGuiWindowFlags_NoInputs : 0);
    if (!ImGui::Begin("Frame debugger###bb_frame_debugger", &keep_open, window_flags)) {
        ImGui::End();
        return;
    }
    // While the pick waits for its click, the window does not take input: the click belongs to
    // the game picture underneath (the overlay already keeps it from the game).
    if (pick_waiting) {
        const ImGuiIO& io = ImGui::GetIO();
        if (io.MouseClicked[0]) {
            click_at = io.MousePos;
            click_pending = true;
        }
        if (std::chrono::steady_clock::now() > pick_deadline && !click_pending) {
            CancelPickWaiting(Label("Pick timed out", "Выбор по клику истёк"));
        }
        TryPick();
    }
    if (ImGui::Button(Label("Capture frame", "Захватить кадр"))) {
        FrameCapture::Arm();
        std::snprintf(status, sizeof(status), "%s",
                      Label("Recording the next frame...", "Запись следующего кадра..."));
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(pick_waiting);
    if (ImGui::Button(Label("Pick", "Выбрать"))) {
        ArmPick();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextDisabled("%s", Label("records the next full frame, one-off",
                                    "записывает следующий полный кадр, однократно"));
    if (FrameCapture::IsArmed()) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "%s",
                           Label("capturing...", "захват..."));
    }
    if (pick_waiting) {
        ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "%s",
                           Label("pick: click the game picture", "выбор: кликните по картинке"));
    }
    if (status[0]) {
        ImGui::TextDisabled("%s", status);
    }
    if (!shown) {
        ImGui::Separator();
        ImGui::TextUnformatted(
            Label("No frame yet. Capture one, then pick a draw from the list.",
                  "Кадра пока нет. Захватите кадр и выберите draw в списке."));
        ImGui::TextDisabled("%s",
                            Label("Pick records draw IDs only during a capture: click a pixel "
                                  "to select its draw.",
                                  "Pick записывает ID draw только во время захвата: кликните по "
                                  "пикселю, чтобы выбрать его draw."));
        ImGui::End();
        if (!keep_open) {
            SetOpen(false);
        }
        return;
    }
    const auto& frame_ref = *shown;
    if (frame_ref.passes.empty()) {
        ImGui::TextUnformatted(Label("The captured frame has no passes.",
                                     "В захваченном кадре нет проходов."));
        ImGui::End();
        if (!keep_open) {
            SetOpen(false);
        }
        return;
    }
    pass_index = std::clamp(pass_index, 0, static_cast<int>(frame_ref.passes.size()) - 1);
    const auto label_for = [&](int i) {
        const auto& pass = frame_ref.passes[static_cast<size_t>(i)];
        return fmt::format("#{} {} {}{}", i, pass.compute ? "compute" : "graphics",
                           pass.compute ? pass.dispatch_count : pass.draws.size(),
                           pass.display ? " (display)" : "");
    };
    std::string current = label_for(pass_index);
    if (ImGui::BeginCombo(Label("Pass", "Проход"), current.c_str())) {
        for (int i = 0; i < static_cast<int>(frame_ref.passes.size()); ++i) {
            const std::string label = label_for(i);
            if (ImGui::Selectable(label.c_str(), pass_index == i)) {
                pass_index = i;
                draw_index = 0;
            }
        }
        ImGui::EndCombo();
    }
    const auto& pass = frame_ref.passes[static_cast<size_t>(pass_index)];
    if (pass.compute) {
        ImGui::Text("compute pass: %u dispatches", pass.dispatch_count);
        ImGui::End();
        if (!keep_open) {
            SetOpen(false);
        }
        return;
    }
    ImGui::TextDisabled("%s", Label("Targets:", "Цели:"));
    for (size_t i = 0; i < pass.colors.size(); ++i) {
        ImGui::BulletText("color%zu %s", i, TargetText(pass.colors[i]).c_str());
    }
    ImGui::BulletText("depth  %s", TargetText(pass.depth).c_str());
    if (pass.draws.empty()) {
        ImGui::TextDisabled("%s", Label("No draws in this pass", "В этом проходе нет draw"));
    } else {
        draw_index = std::clamp(draw_index, 0, static_cast<int>(pass.draws.size()) - 1);
        DrawList(pass);
        DrawDetails(frame_ref, pass, pass.draws[static_cast<size_t>(draw_index)]);
    }
    ImGui::Separator();
    ImGui::TextDisabled("%s",
                        Label("Pick: the next capture also records a draw-ID target (R32_UINT) "
                              "and the click selects the draw whose ID is read back.",
                              "Pick: следующий захват дополнительно пишет ID draw (R32_UINT), а "
                              "клик выбирает draw, чей ID прочитан."));
    ImGui::End();
    if (!keep_open) {
        SetOpen(false);
    }
}

} // namespace BbOverlay::FrameDebugger
