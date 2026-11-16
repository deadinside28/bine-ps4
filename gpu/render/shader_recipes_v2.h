// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <filesystem>
#include "common/types.h"
namespace Shader { struct Profile; }
namespace BbShaderRebuild {
// BB_SHADER_RECIPES_V2=1 opts into both the exporter and importer. -1 means legacy path.
int ExportRecipesV2(const char* cache, const char* game, const char* path);
int PrepareRecipesV2(const char* pack, const char* game, const std::filesystem::path& dir,
                     const Shader::Profile& profile);
}
