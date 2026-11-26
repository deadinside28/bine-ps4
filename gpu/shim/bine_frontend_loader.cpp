// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/bine_frontend_loader.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace BineHost {

bool LoadFrontendModule(const char* path, const BineCoreApi* core_api,
                        LoadedFrontendModule& out) {
    out = {};
    if (!path || !*path) {
        out.error = "empty frontend module path";
        return false;
    }

#ifdef _WIN32
    HMODULE lib = LoadLibraryA(path);
    if (!lib) {
        out.error = "LoadLibraryA failed for " + std::string(path) + " (error " +
                    std::to_string(GetLastError()) + ")";
        return false;
    }
    FARPROC raw = GetProcAddress(lib, BINE_FRONTEND_ENTRY_SYMBOL);
    auto close_lib = [lib]() { FreeLibrary(lib); };
#else
    void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        const char* err = dlerror();
        out.error = "dlopen failed for " + std::string(path) + ": " + (err ? err : "unknown error");
        return false;
    }
    dlerror();
    void* raw = dlsym(lib, BINE_FRONTEND_ENTRY_SYMBOL);
    const char* sym_err = dlerror();
    auto close_lib = [lib]() { dlclose(lib); };
    if (sym_err != nullptr) {
        out.error = std::string("dlsym(" BINE_FRONTEND_ENTRY_SYMBOL ") failed: ") + sym_err;
        close_lib();
        return false;
    }
#endif

    if (!raw) {
        out.error = "missing entry symbol " BINE_FRONTEND_ENTRY_SYMBOL;
        close_lib();
        return false;
    }

    auto entry = reinterpret_cast<BineFrontendGetModuleFn>(raw);
    const BineFrontendModule* mod = entry(BINE_FRONTEND_ABI_VERSION);
    if (!mod || mod->struct_size < sizeof(BineFrontendModule) ||
        mod->abi_version != BINE_FRONTEND_ABI_VERSION || !mod->init || !mod->shutdown) {
        out.error = "incompatible BineFrontendModule descriptor";
        close_lib();
        return false;
    }

    if (mod->init(core_api) != 0) {
        out.error = "frontend init() returned non-zero";
        close_lib();
        return false;
    }

    out.library = reinterpret_cast<void*>(lib);
    out.module = mod;
    return true;
}

void UnloadFrontendModule(LoadedFrontendModule& loaded) {
    if (loaded.module && loaded.module->shutdown) {
        loaded.module->shutdown();
    }
    if (loaded.library) {
#ifdef _WIN32
        FreeLibrary(reinterpret_cast<HMODULE>(loaded.library));
#else
        dlclose(loaded.library);
#endif
    }
    loaded.library = nullptr;
    loaded.module = nullptr;
    loaded.error.clear();
}

} // namespace BineHost
