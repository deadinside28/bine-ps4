// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <filesystem>
#include <vector>
#include "platform/ps4_core_api.h"

namespace BbShaderRebuild {
// Only the envelope has a global version. Input, metadata and pipeline schemas are independent;
// a new translator's outputs are never stored here.
struct RecipeEntry {
    enum Kind : u32 { Input = 1, Meta = 2, Pipeline = 3 };
    u32 kind = 0;
    u32 version = 0;
    u64 id = 0;
    std::vector<u8> bytes;
};
bool ReadRecipeEntries(const std::filesystem::path& path, std::vector<RecipeEntry>& entries);
size_t WriteRecipeEntries(const std::filesystem::path& path,
                          const std::vector<RecipeEntry>& entries);
} // namespace BbShaderRebuild
