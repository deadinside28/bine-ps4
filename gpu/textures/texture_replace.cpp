// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The texture replacement list: keys, .dds/.png loading, the mod roots and the hot reload poll.
// The upload/dump side is texture_replace_apply.cpp; the cache hook is texture_cache_replace.cpp.
#include "textures/texture_replace.h"
#include "shim/bb_env.h"
#include "textures/image_info.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>
#include <miniz.h>
#include <xxhash.h>

extern "C" {
#if defined(__GNUC__)
// The mods layer (src/runtime_mods.c) is in the game binary, not in a GPU-only tool.
__attribute__((weak)) int runtime_mods_count(void);
__attribute__((weak)) int runtime_mods_locked(int index);
__attribute__((weak)) int runtime_mods_usable(int index);
__attribute__((weak)) const char* runtime_mods_folder(int index);
#endif
}

namespace VideoCore::TextureReplace {

namespace {

/// The file-name part of a key: a short format name, a number for a format not named here.
const char* FormatTag(vk::Format format) {
    switch (format) {
    case vk::Format::eBc1RgbaUnormBlock:
    case vk::Format::eBc1RgbaSrgbBlock:
        return "bc1";
    case vk::Format::eBc2UnormBlock:
    case vk::Format::eBc2SrgbBlock:
        return "bc2";
    case vk::Format::eBc3UnormBlock:
    case vk::Format::eBc3SrgbBlock:
        return "bc3";
    case vk::Format::eBc4UnormBlock:
    case vk::Format::eBc4SnormBlock:
        return "bc4";
    case vk::Format::eBc5UnormBlock:
    case vk::Format::eBc5SnormBlock:
        return "bc5";
    case vk::Format::eBc6HUfloatBlock:
    case vk::Format::eBc6HSfloatBlock:
        return "bc6h";
    case vk::Format::eBc7UnormBlock:
    case vk::Format::eBc7SrgbBlock:
        return "bc7";
    case vk::Format::eR8G8B8A8Unorm:
    case vk::Format::eR8G8B8A8Srgb:
        return "rgba8";
    case vk::Format::eB8G8R8A8Unorm:
    case vk::Format::eB8G8R8A8Srgb:
        return "bgra8";
    case vk::Format::eR8Unorm:
    case vk::Format::eR8Srgb:
        return "r8";
    default:
        return nullptr;
    }
}

bool IsSrgbFormat(vk::Format format) {
    switch (format) {
    case vk::Format::eBc1RgbaSrgbBlock:
    case vk::Format::eBc2SrgbBlock:
    case vk::Format::eBc3SrgbBlock:
    case vk::Format::eBc7SrgbBlock:
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eB8G8R8A8Srgb:
    case vk::Format::eR8Srgb:
        return true;
    default:
        return false;
    }
}

vk::Format RgbaFormatFor(vk::Format guest) {
    return IsSrgbFormat(guest) ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm;
}

bool ReadFile(const std::filesystem::path& path, std::vector<u8>& out) {
    std::ifstream file{path, std::ios::binary | std::ios::ate};
    if (!file) {
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0 || size > (64ll << 20)) {
        return false;
    }
    out.resize(size_t(size));
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char*>(out.data()), size));
}

u32 ReadLe32(const u8* p) {
    return u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16 | u32(p[3]) << 24;
}

u32 ReadBe32(const u8* p) {
    return u32(p[3]) | u32(p[2]) << 8 | u32(p[1]) << 16 | u32(p[0]) << 24;
}

struct DdsFormat {
    vk::Format format = vk::Format::eUndefined;
    u32 block_bytes = 0; ///< 0: uncompressed, texel bytes in `texel_bytes`
    u32 texel_bytes = 0;
};

DdsFormat FromDxgi(u32 dxgi) {
    switch (dxgi) {
    case 71: return {vk::Format::eBc1RgbaUnormBlock, 8, 0};
    case 72: return {vk::Format::eBc1RgbaSrgbBlock, 8, 0};
    case 74: return {vk::Format::eBc2UnormBlock, 16, 0};
    case 75: return {vk::Format::eBc2SrgbBlock, 16, 0};
    case 77: return {vk::Format::eBc3UnormBlock, 16, 0};
    case 78: return {vk::Format::eBc3SrgbBlock, 16, 0};
    case 80: return {vk::Format::eBc4UnormBlock, 8, 0};
    case 81: return {vk::Format::eBc4SnormBlock, 8, 0};
    case 83: return {vk::Format::eBc5UnormBlock, 16, 0};
    case 84: return {vk::Format::eBc5SnormBlock, 16, 0};
    case 95: return {vk::Format::eBc6HUfloatBlock, 16, 0};
    case 96: return {vk::Format::eBc6HSfloatBlock, 16, 0};
    case 98: return {vk::Format::eBc7UnormBlock, 16, 0};
    case 99: return {vk::Format::eBc7SrgbBlock, 16, 0};
    case 28: return {vk::Format::eR8G8B8A8Unorm, 0, 4};
    case 29: return {vk::Format::eR8G8B8A8Srgb, 0, 4};
    case 87: return {vk::Format::eB8G8R8A8Unorm, 0, 4};
    case 91: return {vk::Format::eB8G8R8A8Srgb, 0, 4};
    case 61: return {vk::Format::eR8Unorm, 0, 1};
    default: return {};
    }
}

DdsFormat FromFourCC(u32 fourcc) {
    switch (fourcc) {
    case 0x31545844: return {vk::Format::eBc1RgbaUnormBlock, 8, 0};  // DXT1
    case 0x33545844: return {vk::Format::eBc2UnormBlock, 16, 0};     // DXT3
    case 0x35545844: return {vk::Format::eBc3UnormBlock, 16, 0};     // DXT5
    case 0x31495441: return {vk::Format::eBc4UnormBlock, 8, 0};      // ATI1
    case 0x32495441: return {vk::Format::eBc5UnormBlock, 16, 0};     // ATI2
    case 0x55344342: return {vk::Format::eBc4UnormBlock, 8, 0};      // BC4U
    case 0x53344342: return {vk::Format::eBc4SnormBlock, 8, 0};      // BC4S
    case 0x55354342: return {vk::Format::eBc5UnormBlock, 16, 0};     // BC5U
    case 0x53354342: return {vk::Format::eBc5SnormBlock, 16, 0};     // BC5S
    default: return {};
    }
}

u32 LevelBytes(u32 width, u32 height, const DdsFormat& format) {
    if (format.block_bytes != 0) {
        const u32 blocks_w = std::max(1u, (width + 3) / 4);
        const u32 blocks_h = std::max(1u, (height + 3) / 4);
        return blocks_w * blocks_h * format.block_bytes;
    }
    return std::max(1u, width) * std::max(1u, height) * format.texel_bytes;
}

std::shared_ptr<ReplacedTexture> LoadDds(const std::vector<u8>& file,
                                         const std::filesystem::path& path) {
    if (file.size() < 128 || std::memcmp(file.data(), "DDS ", 4) != 0 ||
        ReadLe32(file.data() + 4) != 124) {
        return {};
    }
    const u8* header = file.data() + 4;
    const u32 height = ReadLe32(header + 8);
    const u32 width = ReadLe32(header + 12);
    u32 mips = std::max(1u, ReadLe32(header + 24));
    size_t offset = 4 + 124;
    const u32 pf_flags = ReadLe32(header + 76);
    const u32 fourcc = ReadLe32(header + 80);
    DdsFormat format;
    if (fourcc == 0x30315844) { // "DX10"
        if (file.size() < offset + 20) {
            return {};
        }
        const u32 dxgi = ReadLe32(file.data() + offset);
        format = FromDxgi(dxgi);
        offset += 20;
    } else if (fourcc != 0) {
        format = FromFourCC(fourcc);
    } else if (pf_flags & 0x40 && ReadLe32(header + 84) == 32) { // RGB | 32 bpp
        const u32 r = ReadLe32(header + 88), g = ReadLe32(header + 92);
        const u32 b = ReadLe32(header + 96), a = ReadLe32(header + 100);
        if (r == 0xff && g == 0xff00 && b == 0xff0000 && a == 0xff000000) {
            format = {vk::Format::eR8G8B8A8Unorm, 0, 4};
        } else if (r == 0xff0000 && g == 0xff00 && b == 0xff && a == 0xff000000) {
            format = {vk::Format::eB8G8R8A8Unorm, 0, 4};
        }
    } else if (pf_flags & 0x40 && ReadLe32(header + 84) == 8) {
        format = {vk::Format::eR8Unorm, 0, 1};
    }
    if (format.format == vk::Format::eUndefined || width == 0 || height == 0) {
        std::printf("Texture replace: rejected %s: unsupported DDS format (fourCC %#x)\n",
                    path.filename().string().c_str(), fourcc);
        return {};
    }
    auto texture = std::make_shared<ReplacedTexture>();
    texture->format = format.format;
    texture->width = width;
    texture->height = height;
    texture->path = path.string();
    u32 w = width, h = height;
    for (u32 level = 0; level < mips; ++level) {
        const u32 bytes = LevelBytes(w, h, format);
        if (offset + bytes > file.size()) {
            break;
        }
        texture->mips.emplace_back(file.begin() + offset, file.begin() + offset + bytes);
        texture->bytes += bytes;
        offset += bytes;
        w = std::max(1u, w / 2);
        h = std::max(1u, h / 2);
        if (w == 1 && h == 1) {
            break;
        }
    }
    if (texture->mips.empty()) {
        std::printf("Texture replace: rejected %s: DDS has no levels\n", path.string().c_str());
        return {};
    }
    texture->levels = u32(texture->mips.size());
    return texture;
}

std::shared_ptr<ReplacedTexture> LoadPng(const std::vector<u8>& file,
                                         const std::filesystem::path& path) {
    static constexpr u8 Signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    if (file.size() < 8 || std::memcmp(file.data(), Signature, 8) != 0) {
        return {};
    }
    u32 width = 0, height = 0;
    u8 channels = 0;
    std::vector<u8> idat;
    size_t offset = 8;
    while (offset + 12 <= file.size()) {
        const u32 length = ReadBe32(file.data() + offset);
        const char* type = reinterpret_cast<const char*>(file.data() + offset + 4);
        if (offset + 12 + length > file.size()) {
            return {};
        }
        const u8* data = file.data() + offset + 8;
        if (std::memcmp(type, "IHDR", 4) == 0 && length == 13) {
            width = ReadBe32(data);
            height = ReadBe32(data + 4);
            const u8 depth = data[8], color = data[9], compression = data[10];
            const u8 filter = data[11], interlace = data[12];
            if (depth != 8 || (color != 2 && color != 6) || compression != 0 || filter != 0 ||
                interlace != 0) {
                std::printf("Texture replace: rejected %s: PNG is not 8-bit RGB/RGBA\n",
                            path.string().c_str());
                return {};
            }
            channels = color == 6 ? 4 : 3;
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), data, data + length);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        offset += 12 + length;
    }
    if (width == 0 || height == 0 || channels == 0 || idat.empty() ||
        u64(width) * height > (64u << 20) / 4) {
        return {};
    }
    // A decompressed scanline is its filter byte and width * channels bytes.
    const size_t row = 1 + size_t(width) * channels;
    if (u64(row) * height > (256u << 20)) {
        return {};
    }
    std::vector<u8> raw(size_t(row) * height);
    mz_ulong raw_size = mz_ulong(raw.size());
    if (mz_uncompress(raw.data(), &raw_size, idat.data(), mz_ulong(idat.size())) != MZ_OK ||
        raw_size != raw.size()) {
        std::printf("Texture replace: rejected %s: PNG data does not inflate\n",
                    path.string().c_str());
        return {};
    }
    std::vector<u8> rgba(size_t(width) * height * 4);
    for (u32 y = 0; y < height; ++y) {
        const u8* line = raw.data() + size_t(y) * row;
        const u8 filter = line[0];
        const u8* src = line + 1;
        u8* out = rgba.data() + size_t(y) * width * 4;
        // The neighbours are the already reconstructed bytes: a PNG filter works on the decoded
        // scanline, not on the filtered bytes still in the file.
        for (u32 x = 0; x < width * channels; ++x) {
            const u32 px = x / channels, channel = x % channels;
            const u8 left = px >= 1 ? out[(px - 1) * 4 + channel] : 0;
            const u8 upper =
                y ? rgba[(size_t(y - 1) * width + px) * 4 + channel] : 0;
            const u8 upper_left =
                (y && px >= 1) ? rgba[(size_t(y - 1) * width + px - 1) * 4 + channel] : 0;
            u8 value = src[x];
            switch (filter) {
            case 0: break;
            case 1: value = u8(value + left); break;
            case 2: value = u8(value + upper); break;
            case 3: value = u8(value + ((u32(left) + upper) >> 1)); break;
            case 4: {
                const int p = int(left) + upper - upper_left;
                const int pa = std::abs(p - left), pb = std::abs(p - upper);
                const int pc = std::abs(p - upper_left);
                value = u8(value + (pa <= pb && pa <= pc ? left : pb <= pc ? upper : upper_left));
                break;
            }
            default:
                std::printf("Texture replace: rejected %s: PNG filter %u\n",
                            path.string().c_str(), filter);
                return {};
            }
            out[size_t(x / channels) * 4 + x % channels] = value;
        }
        if (channels == 3) {
            for (u32 x = 0; x < width; ++x) {
                out[x * 4 + 3] = 255;
            }
        }
    }
    auto texture = std::make_shared<ReplacedTexture>();
    texture->format = vk::Format::eR8G8B8A8Unorm; // adjusted to the guest's sRGB use by Lookup
    texture->width = width;
    texture->height = height;
    texture->path = path.string();
    texture->from_png = true;
    // Levels down to 1x1, a 2x2 box filter (PNG has no mip chain of its own).
    std::vector<u8> level = std::move(rgba);
    u32 w = width, h = height;
    for (;;) {
        texture->bytes += level.size();
        texture->mips.push_back(level);
        if (w == 1 && h == 1) {
            break;
        }
        const u32 nw = std::max(1u, w / 2), nh = std::max(1u, h / 2);
        std::vector<u8> next(size_t(nw) * nh * 4);
        for (u32 y = 0; y < nh; ++y) {
            for (u32 x = 0; x < nw; ++x) {
                for (u32 c = 0; c < 4; ++c) {
                    u32 sum = 0, count = 0;
                    for (u32 dy = 0; dy < 2; ++dy) {
                        for (u32 dx = 0; dx < 2; ++dx) {
                            const u32 sx = std::min(w - 1, x * 2 + dx);
                            const u32 sy = std::min(h - 1, y * 2 + dy);
                            sum += level[(size_t(sy) * w + sx) * 4 + c];
                            ++count;
                        }
                    }
                    next[(size_t(y) * nw + x) * 4 + c] = u8(sum / count);
                }
            }
        }
        level = std::move(next);
        w = nw;
        h = nh;
    }
    texture->levels = u32(texture->mips.size());
    return texture;
}

struct Signature {
    s64 mtime = 0;
    u64 size = 0;

    bool operator==(const Signature&) const = default;
};

struct State {
    std::once_flag once;
    bool enabled = false;
    bool replace = false;
    bool dump = false;
    /// Whether mod files are sampled (BB_TEX_REPLACE=1 or a root, and not =0).
    bool apply = false;
    std::vector<std::filesystem::path> roots;
    /// The winning file of each key stem, its last known signature, and the files changed since
    /// their last load.
    std::unordered_map<std::string, std::filesystem::path> files;
    std::unordered_map<std::string, Signature> signatures;
    std::unordered_set<std::string> dirty;
    std::unordered_map<std::string, std::shared_ptr<const ReplacedTexture>> loaded;
    std::unordered_set<std::string> dumped;
    std::unordered_set<std::string> rejected;
    std::atomic<u64> generation{0};
    double last_poll = 0.0;
    std::mutex mutex;
};

State& GetState() {
    static State state;
    return state;
}

std::filesystem::path ModsDir() {
    if (const char* dir = bb_env("BB_MODS_DIR"); dir && *dir) {
        return dir;
    }
    return UserDir() / "mods";
}

/// A manifest mod the mods layer refused (API range, dependencies, conflicts) must not replace
/// textures either; a folder that layer does not know (a loose overlay) keeps the old rule.
bool ModTexturesAllowed(const std::filesystem::path& folder) {
    if (runtime_mods_count == nullptr || runtime_mods_folder == nullptr ||
        runtime_mods_usable == nullptr) {
        return true;
    }
    const std::string name = folder.filename().string();
    for (int i = 0; i < runtime_mods_count(); ++i) {
        if (name != runtime_mods_folder(i)) continue;
        return runtime_mods_usable(i) != 0 ||
               (runtime_mods_locked != nullptr && runtime_mods_locked(i) != 0);
    }
    return true;
}

std::vector<std::filesystem::path> BuildRoots() {
    std::vector<std::filesystem::path> roots;
    if (const char* dir = bb_env("BB_TEX_REPLACE_DIR"); dir && *dir) {
        roots.emplace_back(dir);
        return roots;
    }
    const std::filesystem::path mods = ModsDir();
    std::error_code ec;
    std::vector<std::filesystem::path> mod_dirs;
    for (std::filesystem::directory_iterator it{mods, ec}, end; !ec && it != end; it.increment(ec)) {
        if (it->is_directory(ec) && std::filesystem::is_directory(it->path() / "textures", ec) &&
            ModTexturesAllowed(it->path())) {
            mod_dirs.push_back(it->path() / "textures");
        }
    }
    std::sort(mod_dirs.begin(), mod_dirs.end());
    roots.insert(roots.end(), mod_dirs.begin(), mod_dirs.end());
    // A mods root that is one overlay itself.
    if (std::filesystem::is_directory(mods / "textures", ec)) {
        roots.push_back(mods / "textures");
    }
    return roots;
}

s64 MtimeOf(const std::filesystem::path& path) {
    std::error_code ec;
    const auto time = std::filesystem::last_write_time(path, ec);
    return ec ? 0 : s64(time.time_since_epoch().count());
}

u64 SizeOf(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return ec ? 0 : size;
}

bool IsTextureFile(const std::filesystem::path& path) {
    const std::string ext = path.extension().string();
    return ext == ".dds" || ext == ".png" || ext == ".DDS" || ext == ".PNG";
}

/// Scans the roots; changed files become dirty and move the generation. The last root (the last
/// mod in load order) wins a key. `.dds` wins over `.png` for the same key.
void Scan(State& state, bool initial) {
    std::unordered_map<std::string, std::filesystem::path> files;
    std::unordered_map<std::string, Signature> signatures;
    std::error_code ec;
    for (const auto& root : state.roots) {
        std::filesystem::directory_iterator it{root, ec}, end;
        for (; !ec && it != end; it.increment(ec)) {
            const auto& path = it->path();
            if (!it->is_regular_file(ec) || !IsTextureFile(path)) {
                continue;
            }
            const std::string stem = path.stem().string();
            const bool dds = path.extension().string() == ".dds" || path.extension().string() == ".DDS";
            const auto found = files.find(stem);
            // A later root replaces a file (as an .dds replaces a .png of the same key).
            if (found != files.end()) {
                const auto old_ext = found->second.extension().string();
                const bool old_dds = old_ext == ".dds" || old_ext == ".DDS";
                if (old_dds && !dds) {
                    continue;
                }
            }
            files[stem] = path;
            signatures[stem] = {MtimeOf(path), SizeOf(path)};
        }
    }
    if (!initial) {
        for (const auto& [stem, signature] : signatures) {
            const auto old = state.signatures.find(stem);
            if (old == state.signatures.end() || old->second != signature) {
                state.dirty.insert(stem);
                state.generation.fetch_add(1, std::memory_order_release);
            }
        }
        for (const auto& [stem, file] : state.files) {
            (void)file;
            if (!files.contains(stem)) {
                state.dirty.insert(stem);
                state.generation.fetch_add(1, std::memory_order_release);
            }
        }
    }
    state.files = std::move(files);
    state.signatures = std::move(signatures);
}

void Init(State& state) {
    std::call_once(state.once, [&] {
        state.dump = bb_env_on("BB_TEX_DUMP");
        const char* replace = bb_env("BB_TEX_REPLACE");
        state.replace = replace && *replace && bb_env_on("BB_TEX_REPLACE");
        state.roots = BuildRoots();
        const bool dir = !state.roots.empty();
        const bool explicitly_off = replace && *replace && !bb_env_on("BB_TEX_REPLACE");
        state.apply = state.replace || (dir && !explicitly_off);
        state.enabled = state.dump || state.apply;
        Scan(state, true);
        if (state.enabled) {
            std::printf("Texture replace: %s; %zu texture root%s%s\n",
                        state.apply ? "enabled" : "dumping only",
                        state.roots.size(), state.roots.size() == 1 ? "" : "s",
                        state.roots.empty() ? "" : ":");
            for (const auto& root : state.roots) {
                std::printf("Texture replace:   %s\n", root.string().c_str());
            }
        }
    });
}

} // namespace

std::filesystem::path UserDir() {
    if (const char* dir = bb_env("BB_GPU_USER_DIR"); dir && *dir) {
        return dir;
    }
    if (const char* dir = bb_env("BB_USER_DIR"); dir && *dir) {
        return dir;
    }
    return "user";
}

std::vector<std::filesystem::path> TextureRoots() {
    State& state = GetState();
    Init(state);
    std::scoped_lock lock{state.mutex};
    return state.roots;
}

bool Enabled() {
    State& state = GetState();
    Init(state);
    return state.enabled;
}

bool DumpEnabled() {
    State& state = GetState();
    Init(state);
    return state.dump;
}

u64 Generation() {
    State& state = GetState();
    Init(state);
    return state.generation.load(std::memory_order_acquire);
}

std::string Key::Stem() const {
    // The format number too: sRGB/UNORM (and BC4/BC5 signed) share a tag, and one stem is one file.
    if (const char* tag = FormatTag(vk::Format(format)); tag) {
        return fmt::format("{:016x}_{}x{}_{}_f{}", hash, width, height, tag, format);
    }
    return fmt::format("{:016x}_{}x{}_f{}", hash, width, height, format);
}

Key MakeKey(const ImageInfo& info, const u8* guest) {
    Key key{};
    key.format = u64(info.pixel_format);
    key.width = info.size.width;
    key.height = info.size.height;
    const auto& level = info.mips_layout[0];
    if (guest && level.size != 0) {
        key.hash = XXH3_64bits(guest + level.offset, level.size);
    }
    return key;
}

std::shared_ptr<const ReplacedTexture> Lookup(const Key& key) {
    State& state = GetState();
    Init(state);
    if (!state.enabled || !state.apply) {
        return {};
    }
    const std::string stem = key.Stem();
    std::scoped_lock lock{state.mutex};
    if (state.dirty.erase(stem) != 0) {
        state.loaded.erase(stem);
    }
    if (const auto it = state.loaded.find(stem); it != state.loaded.end()) {
        return it->second;
    }
    const auto file = state.files.find(stem);
    if (file == state.files.end()) {
        return {};
    }
    std::vector<u8> bytes;
    if (!ReadFile(file->second, bytes)) {
        if (state.rejected.insert(stem).second) {
            std::printf("Texture replace: rejected %s: cannot read %s\n", stem.c_str(),
                        file->second.string().c_str());
        }
        return {};
    }
    auto texture = file->second.extension() == ".png" || file->second.extension() == ".PNG"
                       ? LoadPng(bytes, file->second)
                       : LoadDds(bytes, file->second);
    if (!texture) {
        if (state.rejected.insert(stem).second) {
            std::printf("Texture replace: rejected %s: %s could not be loaded\n", stem.c_str(),
                        file->second.string().c_str());
        }
        return {};
    }
    if (texture->from_png) {
        texture->format = RgbaFormatFor(vk::Format(key.format));
    }
    state.loaded[stem] = texture;
    std::printf("Texture replace: found %s: %s %ux%u, %u level%s, %.1f MiB\n", stem.c_str(),
                file->second.filename().string().c_str(), texture->width, texture->height,
                texture->levels, texture->levels == 1 ? "" : "s", texture->bytes / 1048576.0);
    return texture;
}

void Poll(double now) {
    State& state = GetState();
    Init(state);
    if (!state.apply || state.roots.empty()) {
        return;
    }
    std::scoped_lock lock{state.mutex};
    if (now - state.last_poll < 0.5) {
        return;
    }
    state.last_poll = now;
    Scan(state, false);
}

bool ShouldDump(const std::string& stem) {
    State& state = GetState();
    Init(state);
    if (!state.dump) {
        return false;
    }
    std::scoped_lock lock{state.mutex};
    return state.dumped.insert(stem).second;
}

void NoteRejected(const Key& key, const char* why) {
    State& state = GetState();
    Init(state);
    const std::string stem = key.Stem();
    std::scoped_lock lock{state.mutex};
    if (state.rejected.size() >= 64 || !state.rejected.insert(stem).second) {
        return;
    }
    std::printf("Texture replace: rejected %s: %s\n", stem.c_str(), why);
}

std::shared_ptr<const ReplacedTexture> LoadTextureFile(const std::filesystem::path& path) {
    std::vector<u8> bytes;
    if (!ReadFile(path, bytes)) {
        return {};
    }
    return path.extension() == ".png" || path.extension() == ".PNG" ? LoadPng(bytes, path)
                                                                   : LoadDds(bytes, path);
}

} // namespace VideoCore::TextureReplace
