// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: host-side texture replacement by the content of the guest's texture. The key
// is the hash of the guest's first mip level plus its format and size; a mod provides
// <mods>/<mod>/textures/<key>.dds or .png, and the cache samples that host image instead of the
// uploaded guest copy (the guest's memory is not touched). Hashing happens only while replacement
// or dumping is on.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "common/types.h"
#include "vulkan/vk_common.h"

// The global Vulkan namespace (the project's render layer), not one nested in VideoCore: that
// would shadow `Vulkan::Instance` and the rest in every header included after this one.
namespace Vulkan {
class Runtime;
class Scheduler;
} // namespace Vulkan

namespace VideoCore {

struct ImageInfo;
class Image;

namespace TextureReplace {

/// One texture a mod replaces: levels tightly packed, format as the file gives it.
struct ReplacedTexture {
    vk::Format format = vk::Format::eUndefined;
    u32 width = 0;
    u32 height = 0;
    u32 levels = 0;
    u64 bytes = 0;
    std::vector<std::vector<u8>> mips;
    std::string path;
    bool from_png = false;
};

/// The content hash of the guest's level 0 plus the format and the size (and level 0 only).
struct Key {
    u64 hash = 0;
    u64 format = 0;
    u32 width = 0;
    u32 height = 0;

    bool operator==(const Key&) const = default;
    /// The file name stem: "<hash>_<width>x<height>_<format>".
    std::string Stem() const;
};

/// Whether hashing is wanted: BB_TEX_REPLACE=1, BB_TEX_DUMP=1, BB_TEX_REPLACE_DIR, or a mod's
/// textures/ folder. Read once; callers branch on a bool before hashing, so an off run pays a
/// predictable branch per upload and nothing per draw.
bool Enabled();
/// BB_TEX_DUMP=1: write the guest images once per key into <user>/texture_dump.
bool DumpEnabled();
/// Changes when a mod texture file is added, removed or edited (the hot reload poll).
u64 Generation();
/// Hashes the guest's level 0 and adds the format and size; `guest` is the image's memory.
Key MakeKey(const ImageInfo& bine_info, const u8* bine_guest);
/// The replacement for `key` from the mod roots (the last root wins), reloaded when changed.
std::shared_ptr<const ReplacedTexture> Lookup(const Key& bine_key);
/// Stats the mod textures every 0.5 s; changed files reload on their next bind. `now`: seconds.
void Poll(double bine_now);
/// The user folder (BB_GPU_USER_DIR, BB_USER_DIR, else "user").
std::filesystem::path UserDir();
/// Marks a key as dumped (false when it already was): one file per key, no repeats.
bool ShouldDump(const std::string& bine_stem);
/// The texture roots of the mods (a stub until the manifest selects mods): every
/// <mods>/<mod>/textures and <mods>/textures, later in load order winning; BB_TEX_REPLACE_DIR
/// (one root, holding the files themselves) wins over both.
std::vector<std::filesystem::path> TextureRoots();
/// Logs a key once as rejected, with the reason.
void NoteRejected(const Key& bine_key, const char* bine_why);
/// Loads a .dds or .png replacement (unit tests and Lookup).
std::shared_ptr<const ReplacedTexture> LoadTextureFile(const std::filesystem::path& bine_path);
/// The DDS the GPU copy of `image` is written as; marks the key dumped. Called after the guest
/// upload, before a replacement of the image is installed.
void ScheduleDump(Image& bine_image, const Key& bine_key, Vulkan::Runtime& bine_runtime,
                  Vulkan::Scheduler& bine_scheduler);

} // namespace TextureReplace
} // namespace VideoCore
