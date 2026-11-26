// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <string>

#include "bine/frontend.h"

namespace BineHost {

struct LoadedFrontendModule {
    void* library = nullptr;
    const BineFrontendModule* module = nullptr;
    std::string error;
};

/// Dynamically loads a frontend shared library (`.so` / `.dll`), resolves
/// `BINE_FRONTEND_ENTRY_SYMBOL` (`BineFrontendGetModule`), validates the ABI header,
/// and invokes `module->init(core_api)`.
bool LoadFrontendModule(const char* path, const BineCoreApi* core_api,
                        LoadedFrontendModule& out);

/// Invokes `module->shutdown()` (if initialized) and unloads the shared library.
void UnloadFrontendModule(LoadedFrontendModule& loaded);

} // namespace BineHost
