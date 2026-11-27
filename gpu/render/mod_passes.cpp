// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/mod_passes.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <set>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cctype>
#include <atomic>
#include <mutex>
#include <chrono>

#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"
#include "vulkan/platform.h"
#include "vulkan/shader_module.h"

#include "bbgpu/shaders/fullscreen_vert.h"

#if BB_HAVE_MOD_PASSES
#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>
#endif

namespace Vulkan {
namespace {

constexpr vk::ImageSubresourceRange ColorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
constexpr size_t MaxSourceBytes = 256 * 1024;
constexpr auto PollInterval = std::chrono::milliseconds(500);
/// The push constants of every mod pass (docs/MODDING.md): the four vec4 parameters, then the
/// source size in pixels, the port's clock and a spare lane.
struct PassPush {
    float params[16];
    float width;
    float height;
    float time;
    float reserved;
};
static_assert(sizeof(PassPush) == 80);

bool ReadFile(const std::filesystem::path& path, std::string& out) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return false;
    }
    std::ostringstream stream;
    stream << file.rdbuf();
    out = stream.str();
    return true;
}

std::string Trim(std::string_view text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return std::string{text.substr(begin, end - begin)};
}

/// The manifest's `#` comment, outside quotes.
std::string StripComment(std::string_view line) {
    bool quoted = false;
    char quote = '\0';
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == quote && (i == 0 || line[i - 1] != '\\')) {
                quoted = false;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            quoted = true;
            quote = c;
        } else if (c == '#') {
            return std::string{line.substr(0, i)};
        }
    }
    return std::string{line};
}

std::string Unquote(std::string_view value) {
    std::string text = Trim(value);
    if (text.size() >= 2 && (text.front() == '"' || text.front() == '\'') &&
        text.back() == text.front()) {
        text = text.substr(1, text.size() - 2);
    }
    return text;
}

bool ParseParams(std::string_view value, std::array<float, 16>& params) {
    params.fill(0.0f);
    const size_t open = value.find('[');
    const size_t close = value.find(']', open == std::string_view::npos ? 0 : open);
    if (open == std::string_view::npos || close == std::string_view::npos || close < open) {
        return false;
    }
    const char* cursor = value.data() + open + 1;
    const char* limit = value.data() + close;
    size_t index = 0;
    while (cursor < limit && index < params.size()) {
        while (cursor < limit &&
               (std::isspace(static_cast<unsigned char>(*cursor)) || *cursor == ',')) {
            ++cursor;
        }
        if (cursor >= limit) {
            break;
        }
        char* next = nullptr;
        const float number = std::strtof(cursor, &next);
        if (next == cursor) {
            return false;
        }
        params[index++] = number;
        cursor = next;
    }
    return true;
}

/// True for a path a mod may name: relative and inside the mod's folder.
bool SafeRelative(const std::string& path) {
    if (path.empty() || path.front() == '/') {
        return false;
    }
    const std::filesystem::path parsed{path};
    // A drive, a UNC root or a bare root directory makes `folder / path` leave the mod on Windows.
    if (parsed.is_absolute() || parsed.has_root_name() || parsed.has_root_directory()) {
        return false;
    }
    for (const auto& part : parsed) {
        if (part == "..") {
            return false;
        }
    }
    return true;
}

struct ParsedPass {
    std::string name;
    std::string file;
    std::string point = "final";
    int order = 0;
    std::array<float, 16> params{};
    bool has_params = false;
    bool params_ok = true;
};

/// `[[pass]]` tables: name, file (default `passes/<name>.frag`), order, point and 16 params.
std::vector<ParsedPass> ParseManifest(std::string_view manifest) {
    std::vector<ParsedPass> passes;
    ParsedPass* current = nullptr;
    std::istringstream stream{std::string{manifest}};
    std::string line;
    while (std::getline(stream, line)) {
        const std::string text = Trim(StripComment(line));
        if (text.empty()) {
            continue;
        }
        if (text == "[[pass]]") {
            passes.emplace_back();
            current = &passes.back();
            continue;
        }
        if (text.front() == '[') {
            current = nullptr;
            continue;
        }
        if (current == nullptr) {
            continue;
        }
        const size_t equal = text.find('=');
        if (equal == std::string::npos) {
            continue;
        }
        const std::string key = Trim(std::string_view{text}.substr(0, equal));
        const std::string_view value = std::string_view{text}.substr(equal + 1);
        if (key == "name") {
            current->name = Unquote(value);
        } else if (key == "file") {
            current->file = Unquote(value);
        } else if (key == "point") {
            current->point = Unquote(value);
        } else if (key == "order") {
            current->order = std::atoi(Trim(value).c_str());
        } else if (key == "params") {
            // TOML arrays may span lines; keep reading until the closing bracket. Comments and
            // blank lines inside the array are dropped.
            std::string array{value};
            while (array.find(']') == std::string::npos) {
                std::string more;
                if (!std::getline(stream, more)) {
                    break;
                }
                array += ' ';
                array += Trim(StripComment(more));
            }
            current->has_params = true;
            current->params_ok = ParseParams(array, current->params);
        }
    }
    for (auto& pass : passes) {
        if (pass.file.empty() && !pass.name.empty()) {
            pass.file = "passes/" + pass.name + ".frag";
        }
    }
    return passes;
}

std::vector<std::filesystem::path> ModFolders() {
    std::vector<std::filesystem::path> folders;
    if (BineHost::HasModHost()) {
        const int count = BineHost::ModsCount();
        const char* mod_root = BineHost::ModsRoot();
        for (int i = 0; i < count; ++i) {
            if (!BineHost::ModsUsable(i)) {
                continue;
            }
            const char* folder = BineHost::ModsFolder(i);
            if (folder != nullptr && folder[0] != '\0' && mod_root != nullptr) {
                folders.emplace_back(std::filesystem::path{mod_root} / folder);
            }
        }
        return folders;
    }
    const char* root = bb_env("BB_MODS_DIR");
    if (root == nullptr || root[0] == '\0') {
        return folders;
    }
    const std::filesystem::path base{root};
    std::error_code error;
    if (std::filesystem::is_directory(base / "passes", error)) {
        folders.push_back(base);
        return folders;
    }
    if (!std::filesystem::is_directory(base, error)) {
        return folders;
    }
    for (const auto& entry : std::filesystem::directory_iterator{base, error}) {
        if (error) {
            break;
        }
        // A missing passes/ in one mod must not stop the scan of the following mods.
        std::error_code entry_error;
        if (entry.is_directory(entry_error) &&
            std::filesystem::is_directory(entry.path() / "passes", entry_error)) {
            folders.push_back(entry.path());
        }
    }
    return folders;
}

#if BB_HAVE_MOD_PASSES
void InitializeGlslang() {
    static std::once_flag once;
    std::call_once(once, [] { glslang::InitializeProcess(); });
}

bool CompileGlsl(std::string_view source, std::vector<u32>& spirv, std::string& error) {
    InitializeGlslang();
    const char* text = source.data();
    const int length = static_cast<int>(source.size());
    glslang::TShader shader{EShLangFragment};
    shader.setStringsWithLengths(&text, &length, 1);
    shader.setEnvInput(glslang::EShSourceGlsl, EShLangFragment, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_1);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_3);
    shader.setEntryPoint("main");
    shader.setSourceEntryPoint("main");
    const EShMessages messages = EShMessages(EShMsgVulkanRules | EShMsgSpvRules);
    if (!shader.parse(GetDefaultResources(), 450, false, messages)) {
        error = shader.getInfoLog() != nullptr ? shader.getInfoLog() : "parse failed";
        return false;
    }
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(messages)) {
        error = program.getInfoLog() != nullptr ? program.getInfoLog() : "link failed";
        return false;
    }
    if (!program.mapIO()) {
        error = "input/output mapping failed";
        return false;
    }
    const glslang::TIntermediate* intermediate = program.getIntermediate(EShLangFragment);
    if (intermediate == nullptr) {
        error = "no fragment intermediate";
        return false;
    }
    spirv.clear();
    glslang::GlslangToSpv(*intermediate, spirv);
    if (spirv.empty()) {
        error = "the compiler produced no SPIR-V";
        return false;
    }
    return true;
}
#endif

u64 SteadyNowNs() {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

/// The clock the passes see: seconds since the first pass frame (steady_clock's epoch is the
/// boot, not the port's start).
float PassSeconds() {
    static const auto start = std::chrono::steady_clock::now();
    return float(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

} // namespace

struct ModPasses::Entry {
    std::string key;
    std::string path;
    std::string name;
    std::string error;
    int order = 0;
    int mod_index = 0;
    bool valid = false;
    bool checked = false;
    std::array<float, 16> params{};
    std::filesystem::file_time_type frag_mtime{};
    std::filesystem::file_time_type manifest_mtime{};
    std::uintmax_t frag_size = 0;
    std::uintmax_t manifest_size = 0;
    std::vector<u32> spirv;
    std::shared_ptr<const Pass> pass;
    vk::Format pass_format = vk::Format::eUndefined;
};

struct ModPasses::State {
    std::mutex mutex;
    EntryList entries;
    std::vector<std::shared_ptr<const Pass>> retired;
    std::vector<vk::Pipeline> pipelines;
    std::chrono::steady_clock::time_point last_poll{};
    std::atomic<bool> empty{true};
    std::atomic<u64> next_poll_ns{0};
    bool scanned = false;
};

ModPasses::ModPasses(vk::Device device_)
    : state{std::make_unique<State>()}, device{device_} {
    vk::SamplerCreateInfo samp_ci{};
    samp_ci.magFilter = vk::Filter::eLinear;
    samp_ci.minFilter = vk::Filter::eLinear;
    samp_ci.mipmapMode = vk::SamplerMipmapMode::eNearest;
    samp_ci.addressModeU = vk::SamplerAddressMode::eClampToEdge;
    samp_ci.addressModeV = vk::SamplerAddressMode::eClampToEdge;
    samp_ci.addressModeW = vk::SamplerAddressMode::eClampToEdge;
    samp_ci.maxAnisotropy = 1.0f;
    samp_ci.minLod = -1000.0f;
    samp_ci.maxLod = 1000.0f;
    sampler = Check<"create mod pass sampler">(device.createSamplerUnique(samp_ci));

    vk::DescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorCount = 1;
    binding.descriptorType = vk::DescriptorType::eCombinedImageSampler;
    binding.stageFlags = vk::ShaderStageFlagBits::eFragment;

    vk::DescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
    dsl_ci.bindingCount = 1;
    dsl_ci.pBindings = &binding;
    set_layout = Check<"create mod pass set layout">(device.createDescriptorSetLayoutUnique(dsl_ci));
    set_layout_handle = *set_layout;

    vk::PushConstantRange pc_range{};
    pc_range.size = sizeof(PassPush);
    pc_range.stageFlags = vk::ShaderStageFlagBits::eFragment;

    vk::PipelineLayoutCreateInfo pl_ci{};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &set_layout_handle;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pc_range;
    layout = Check<"create mod pass layout">(device.createPipelineLayoutUnique(pl_ci));
    layout_handle = *layout;
}

ModPasses::~ModPasses() {
    for (const vk::Pipeline pipeline : state->pipelines) {
        device.destroyPipeline(pipeline);
    }
}

bool ModPasses::Enabled() {
    const char* value = bb_env("BB_MOD_PASSES");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

bool ModPasses::CompileSourceForTest(std::string_view source, std::string& error) {
#if BB_HAVE_MOD_PASSES
    std::vector<u32> spirv;
    return CompileGlsl(source, spirv, error);
#else
    (void)source;
    error = "this build has no glslang";
    return false;
#endif
}

void ModPasses::Poll() {
    State& s = *state;
    s.last_poll = std::chrono::steady_clock::now();
    std::map<std::string, std::unique_ptr<Entry>> previous;
    for (auto& entry : s.entries) {
        previous.emplace(entry->key, std::move(entry));
    }
    EntryList next;
    const auto folders = ModFolders();
    int mod_index = 0;
    for (const auto& folder : folders) {
        std::error_code error;
        const std::filesystem::path manifest_path = folder / "mod.toml";
        std::string manifest;
        if (!ReadFile(manifest_path, manifest)) {
            ++mod_index;
            continue;
        }
        const auto manifest_mtime = std::filesystem::last_write_time(manifest_path, error);
        const std::uintmax_t manifest_size =
            error ? 0 : std::filesystem::file_size(manifest_path, error);
        if (error) {
            ++mod_index;
            continue;
        }
        for (const ParsedPass& parsed : ParseManifest(manifest)) {
            if (parsed.point != "final") {
                std::printf("Mod pass: %s: point \"%s\" is not supported (only \"final\")\n",
                            folder.c_str(), parsed.point.c_str());
                continue;
            }
            if (parsed.has_params && !parsed.params_ok) {
                std::printf("Mod pass: %s: params is not a list of numbers\n", folder.c_str());
                continue;
            }
            if (!SafeRelative(parsed.file)) {
                std::printf("Mod pass: %s: the file path \"%s\" is not inside the mod\n",
                            folder.c_str(), parsed.file.c_str());
                continue;
            }
            const std::filesystem::path path = folder / parsed.file;
            const std::string key = path.string() + "|" + parsed.name + "|" +
                                    std::to_string(parsed.order);
            auto old = previous.find(key);
            std::unique_ptr<Entry> entry;
            if (old != previous.end()) {
                entry = std::move(old->second);
                previous.erase(old);
            } else {
                entry = std::make_unique<Entry>();
            }
            const auto frag_mtime = std::filesystem::last_write_time(path, error);
            const std::uintmax_t frag_size = error ? 0 : std::filesystem::file_size(path, error);
            const bool unchanged =
                entry->checked && entry->frag_mtime == frag_mtime &&
                entry->frag_size == frag_size && entry->manifest_mtime == manifest_mtime &&
                entry->manifest_size == manifest_size && entry->params == parsed.params &&
                entry->order == parsed.order && entry->name == parsed.name;
            if (unchanged) {
                next.push_back(std::move(entry));
                continue;
            }
            entry->key = key;
            entry->path = path.string();
            entry->name = parsed.name.empty() ? path.stem().string() : parsed.name;
            entry->order = parsed.order;
            entry->mod_index = mod_index;
            entry->params = parsed.params;
            entry->frag_mtime = frag_mtime;
            entry->manifest_mtime = manifest_mtime;
            entry->frag_size = frag_size;
            entry->manifest_size = manifest_size;
            if (entry->pass) {
                s.retired.push_back(entry->pass);
            }
            entry->spirv.clear();
            entry->pass.reset();
            entry->pass_format = vk::Format::eUndefined;
            entry->error.clear();
            entry->valid = false;
            std::string source;
            if (error || !std::filesystem::is_regular_file(path, error)) {
                entry->error = "the file does not exist";
            } else if (!ReadFile(path, source)) {
                entry->error = "cannot read the file";
            } else if (source.size() > MaxSourceBytes) {
                entry->error = "the source is larger than " + std::to_string(MaxSourceBytes) +
                               " bytes";
#if BB_HAVE_MOD_PASSES
            } else if (!CompileGlsl(source, entry->spirv, entry->error)) {
                // The error is printed below; the pass stays disabled until the file changes.
#endif
            } else {
#if BB_HAVE_MOD_PASSES
                entry->valid = true;
#else
                entry->error = "this build has no glslang";
#endif
            }
            entry->checked = true;
            if (entry->valid) {
                std::printf("Mod pass: loaded %s (%s, order %d; params %.3g %.3g %.3g %.3g)\n",
                            entry->path.c_str(), entry->name.c_str(), entry->order,
                            entry->params[0], entry->params[1], entry->params[2],
                            entry->params[3]);
            } else {
                std::printf("Mod pass: %s: %s\n", entry->path.c_str(), entry->error.c_str());
            }
            next.push_back(std::move(entry));
        }
        ++mod_index;
    }
    for (auto& [key, entry] : previous) {
        if (entry->pass) {
            s.retired.push_back(entry->pass);
        }
    }
    std::stable_sort(next.begin(), next.end(), [](const auto& a, const auto& b) {
        if (a->order != b->order) {
            return a->order < b->order;
        }
        if (a->mod_index != b->mod_index) {
            return a->mod_index < b->mod_index;
        }
        return a->name < b->name;
    });
    s.entries = std::move(next);
    s.empty.store(s.entries.empty(), std::memory_order_relaxed);
    s.next_poll_ns.store(SteadyNowNs() + u64(PollInterval.count()) * 1'000'000ull,
                         std::memory_order_relaxed);
    s.scanned = true;
}

bool ModPasses::Build(Entry& entry, vk::Format format) {
    if (!entry.valid || entry.spirv.empty()) {
        return false;
    }
    if (entry.pass && entry.pass_format == format) {
        return true;
    }
    const vk::ShaderModule vs_mod = CompileSPV(FULLSCREEN_VERT, device);
    vk::ShaderModuleCreateInfo sm_info{};
    sm_info.codeSize = entry.spirv.size() * sizeof(u32);
    sm_info.pCode = entry.spirv.data();
    const auto [mod_rc, fs_mod] = device.createShaderModule(sm_info);
    if (mod_rc != vk::Result::eSuccess) {
        device.destroyShaderModule(vs_mod);
        entry.valid = false;
        entry.error = "the SPIR-V module was refused: " + vk::to_string(mod_rc);
        std::printf("Mod pass: %s: %s\n", entry.path.c_str(), entry.error.c_str());
        return false;
    }
    std::array<vk::PipelineShaderStageCreateInfo, 2> stages{};
    stages[0].stage = vk::ShaderStageFlagBits::eVertex;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].stage = vk::ShaderStageFlagBits::eFragment;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    vk::PipelineRenderingCreateInfo rendering_ci{};
    rendering_ci.colorAttachmentCount = 1;
    rendering_ci.pColorAttachmentFormats = &format;

    vk::PipelineVertexInputStateCreateInfo vi_ci{};
    vk::PipelineInputAssemblyStateCreateInfo ia_ci{};
    ia_ci.topology = vk::PrimitiveTopology::eTriangleList;
    vk::PipelineViewportStateCreateInfo vp_ci{};
    vp_ci.viewportCount = 1;
    vp_ci.scissorCount = 1;
    vk::PipelineRasterizationStateCreateInfo rs_ci{};
    rs_ci.lineWidth = 1.0f;
    vk::PipelineMultisampleStateCreateInfo ms_ci{};
    ms_ci.rasterizationSamples = vk::SampleCountFlagBits::e1;

    vk::PipelineColorBlendAttachmentState cb_att{};
    cb_att.colorWriteMask = vk::ColorComponentFlagBits::eA | vk::ColorComponentFlagBits::eB |
                            vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eR;
    vk::PipelineColorBlendStateCreateInfo cb_ci{};
    cb_ci.pAttachments = &cb_att;
    cb_ci.attachmentCount = 1;

    const std::array<vk::DynamicState, 2> dyn_states{
        vk::DynamicState::eScissor,
        vk::DynamicState::eViewport,
    };
    vk::PipelineDynamicStateCreateInfo dyn_ci{};
    dyn_ci.pDynamicStates = dyn_states.data();
    dyn_ci.dynamicStateCount = static_cast<u32>(dyn_states.size());

    vk::GraphicsPipelineCreateInfo gp_info{};
    gp_info.pNext = &rendering_ci;
    gp_info.stageCount = u32(stages.size());
    gp_info.pStages = stages.data();
    gp_info.pVertexInputState = &vi_ci;
    gp_info.pInputAssemblyState = &ia_ci;
    gp_info.pViewportState = &vp_ci;
    gp_info.pRasterizationState = &rs_ci;
    gp_info.pMultisampleState = &ms_ci;
    gp_info.pColorBlendState = &cb_ci;
    gp_info.pDynamicState = &dyn_ci;
    gp_info.layout = layout_handle;
    const auto result = device.createGraphicsPipeline(nullptr, gp_info);
    device.destroyShaderModule(vs_mod);
    device.destroyShaderModule(fs_mod);
    if (result.result != vk::Result::eSuccess) {
        entry.valid = false;
        entry.error = "the pipeline was refused: " + vk::to_string(result.result);
        std::printf("Mod pass: %s: %s\n", entry.path.c_str(), entry.error.c_str());
        return false;
    }
    auto pass = std::make_shared<Pass>();
    pass->name = entry.name;
    pass->path = entry.path;
    pass->params = entry.params;
    pass->pipeline = result.value;
    state->pipelines.push_back(result.value);
    if (entry.pass) {
        state->retired.push_back(entry.pass);
    }
    entry.pass = std::move(pass);
    entry.pass_format = format;
    SetObjectName(device, result.value, "mod pass {}", entry.name);
    return true;
}

ModPasses::PassList ModPasses::BeginFrame(vk::Format format) {
    PassList list;
    if (!Enabled()) {
        return list;
    }
    State& s = *state;
    if (s.empty.load(std::memory_order_relaxed) && SteadyNowNs() < s.next_poll_ns.load(
                                                             std::memory_order_relaxed)) {
        return list;
    }
    std::scoped_lock lock{s.mutex};
    const auto now = std::chrono::steady_clock::now();
    if (!s.scanned || now - s.last_poll >= PollInterval) {
        Poll();
    }
    for (auto& entry : s.entries) {
        if (Build(*entry, format)) {
            list.push_back(entry->pass);
        }
    }
    return list;
}

void ModPasses::Render(vk::CommandBuffer cmdbuf, const Pass& pass, vk::Image input_image,
                       vk::ImageView input_view, vk::ImageLayout input_layout,
                       vk::Image output_image, vk::ImageView output_view,
                       vk::ImageLayout output_layout, vk::Extent2D size) const {
    auto emit_barrier = [&](vk::Image img, vk::PipelineStageFlags2 src_st,
                            vk::AccessFlags2 src_ac, vk::PipelineStageFlags2 dst_st,
                            vk::AccessFlags2 dst_ac, vk::ImageLayout old_l,
                            vk::ImageLayout new_l) {
        vk::ImageMemoryBarrier2 barrier{};
        barrier.srcStageMask = src_st;
        barrier.srcAccessMask = src_ac;
        barrier.dstStageMask = dst_st;
        barrier.dstAccessMask = dst_ac;
        barrier.oldLayout = old_l;
        barrier.newLayout = new_l;
        barrier.image = img;
        barrier.subresourceRange = ColorRange;
        vk::DependencyInfo dep{};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        cmdbuf.pipelineBarrier2(dep);
    };
    if (input_layout != vk::ImageLayout::eShaderReadOnlyOptimal) {
        emit_barrier(input_image, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                     vk::AccessFlagBits2::eColorAttachmentWrite,
                     vk::PipelineStageFlagBits2::eFragmentShader,
                     vk::AccessFlagBits2::eShaderRead, input_layout,
                     vk::ImageLayout::eShaderReadOnlyOptimal);
    }
    if (output_layout != vk::ImageLayout::eColorAttachmentOptimal) {
        const bool from_undef = output_layout == vk::ImageLayout::eUndefined;
        emit_barrier(output_image,
                     from_undef ? vk::PipelineStageFlagBits2::eNone
                                : vk::PipelineStageFlagBits2::eFragmentShader,
                     from_undef ? vk::AccessFlagBits2::eNone : vk::AccessFlagBits2::eShaderRead,
                     vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                     vk::AccessFlagBits2::eColorAttachmentWrite, output_layout,
                     vk::ImageLayout::eColorAttachmentOptimal);
    }
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pass.pipeline);
    cmdbuf.setViewport(0, vk::Viewport{0.0f, 0.0f, static_cast<float>(size.width),
                                       static_cast<float>(size.height), 0.0f, 1.0f});
    cmdbuf.setScissor(0, vk::Rect2D{{0, 0}, size});

    vk::DescriptorImageInfo img_info{};
    img_info.sampler = *sampler;
    img_info.imageView = input_view;
    img_info.imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
    vk::WriteDescriptorSet desc_write{};
    desc_write.dstBinding = 0;
    desc_write.descriptorCount = 1;
    desc_write.descriptorType = vk::DescriptorType::eCombinedImageSampler;
    desc_write.pImageInfo = &img_info;
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eGraphics, layout_handle, 0, desc_write);

    PassPush push{};
    std::memcpy(push.params, pass.params.data(), sizeof(push.params));
    push.width = static_cast<float>(size.width);
    push.height = static_cast<float>(size.height);
    push.time = PassSeconds();
    cmdbuf.pushConstants(layout_handle, vk::ShaderStageFlagBits::eFragment, 0, sizeof(push), &push);

    vk::RenderingAttachmentInfo color_att{};
    color_att.imageView = output_view;
    color_att.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
    color_att.loadOp = vk::AttachmentLoadOp::eDontCare;
    color_att.storeOp = vk::AttachmentStoreOp::eStore;
    vk::RenderingInfo render_info{};
    render_info.renderArea = vk::Rect2D{{0, 0}, size};
    render_info.layerCount = 1;
    render_info.colorAttachmentCount = 1;
    render_info.pColorAttachments = &color_att;
    cmdbuf.beginRendering(render_info);
    cmdbuf.draw(3, 1, 0, 0);
    cmdbuf.endRendering();
}

} // namespace Vulkan
