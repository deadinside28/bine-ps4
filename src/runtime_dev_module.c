// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* bine-dev-sdk: exports registered by external modules (include/bine/dev_module.h).
 *
 * A module's constructor calls bine_dev_register_export(); the loader then asks
 * runtime_dev_module_resolve() before the built-in tables, so a contributor adds or replaces one
 * import without editing them.  BB_DEV_MODULES=a.so:b.so loads shared libraries the first time
 * an import is resolved (the constructors run inside dlopen).  Registration happens at load,
 * before the guest runs, so the table is guarded only against two loaders, not hot paths. */
#define _GNU_SOURCE
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bine/dev_module.h"
#include "runtime.h"

#define DEV_MAX_EXPORTS 512
#define DEV_STUB_LOG_FIRST 4
#define DEV_STUB_LOG_EVERY 1000

typedef struct {
    char module[48];
    char symbol[96];
    void *function;
    unsigned long calls; /* BINE_STUB_LOG */
} DevExport;

static pthread_mutex_t dev_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t dev_loaded = PTHREAD_ONCE_INIT;
static DevExport dev_exports[DEV_MAX_EXPORTS];
static size_t dev_count;

BINE_DEV_MODULE_EXPORT void bine_dev_register_module(const char *name, uint32_t version) {
    printf("Dev module: %s (version %u) registered\n", name, (unsigned)version);
}

BINE_DEV_MODULE_EXPORT void bine_dev_register_export(const char *module, const char *symbol, void *function) {
    if (!module || !symbol || !function) return;
    pthread_mutex_lock(&dev_lock);
    size_t at = dev_count;
    for (size_t i = 0; i < dev_count; ++i)
        if (!strcmp(dev_exports[i].symbol, symbol)) { at = i; break; } /* the later one wins */
    if (at == DEV_MAX_EXPORTS) {
        pthread_mutex_unlock(&dev_lock);
        printf("Dev module: %s::%s not registered (limit %d)\n", module, symbol, DEV_MAX_EXPORTS);
        return;
    }
    snprintf(dev_exports[at].module, sizeof(dev_exports[at].module), "%s", module);
    snprintf(dev_exports[at].symbol, sizeof(dev_exports[at].symbol), "%s", symbol);
    dev_exports[at].function = function;
    if (at == dev_count) ++dev_count;
    pthread_mutex_unlock(&dev_lock);
}

BINE_DEV_MODULE_EXPORT void bine_dev_log_stub(const char *module, const char *symbol) {
    pthread_mutex_lock(&dev_lock);
    for (size_t i = 0; i < dev_count; ++i) {
        if (strcmp(dev_exports[i].symbol, symbol)) continue;
        unsigned long call = ++dev_exports[i].calls;
        pthread_mutex_unlock(&dev_lock);
        if (call <= DEV_STUB_LOG_FIRST || call % DEV_STUB_LOG_EVERY == 0)
            printf("Dev stub: %s::%s called (%lu)\n", module, symbol, call);
        return;
    }
    pthread_mutex_unlock(&dev_lock);
    printf("Dev stub: %s::%s called\n", module, symbol);
}

static void dev_call_entry(void *handle, const char *path) {
    union {
        void *obj;
        BineDevModuleEntryFn fn;
    } entry;
#ifdef _WIN32
    entry.fn = (BineDevModuleEntryFn)GetProcAddress((HMODULE)handle, BINE_DEV_MODULE_ENTRY_SYMBOL);
#else
    entry.obj = dlsym(handle, BINE_DEV_MODULE_ENTRY_SYMBOL);
#endif
    if (!entry.fn) return;
    BineDevHostApi host = {
        (uint32_t)sizeof(BineDevHostApi),
        BINE_DEV_MODULE_ABI_VERSION,
        bine_dev_register_module,
        bine_dev_register_export,
        bine_dev_log_stub,
    };
    int rc = entry.fn(&host);
    if (rc != 0)
        printf("Dev module: %s: %s returned %d\n", path, BINE_DEV_MODULE_ENTRY_SYMBOL, rc);
}

static void dev_load_modules(void) {
    const char *list = getenv("BB_DEV_MODULES");
    if (!list || !*list) return;
    char *copy = strdup(list);
    if (!copy) return;
    char *save = NULL;
#ifdef _WIN32
    for (char *path = strtok_r(copy, ";", &save); path; path = strtok_r(NULL, ";", &save)) {
        HMODULE mod = LoadLibraryA(path);
        if (mod) {
            printf("Dev module: loaded %s\n", path);
            dev_call_entry((void *)mod, path);
        } else {
            printf("Dev module: %s: error %lu\n", path, (unsigned long)GetLastError());
        }
    }
#else
    for (char *path = strtok_r(copy, ":", &save); path; path = strtok_r(NULL, ":", &save)) {
        void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (handle) {
            printf("Dev module: loaded %s\n", path);
            dev_call_entry(handle, path);
        } else {
            printf("Dev module: %s: %s\n", path, dlerror());
        }
    }
#endif
    free(copy);
}

uintptr_t runtime_dev_module_resolve(const char *name) {
    pthread_once(&dev_loaded, dev_load_modules);
    if (dev_count == 0) return 0;
    const char *symbol = runtime_symbol(name);
    const size_t nid_length = strcspn(name, "#");
    uintptr_t found = 0;
    pthread_mutex_lock(&dev_lock);
    for (size_t i = 0; i < dev_count && !found; ++i) {
        const char *want = dev_exports[i].symbol;
        if ((symbol && !strcmp(symbol, want)) ||
            (strlen(want) == nid_length && !strncmp(name, want, nid_length))) {
            found = (uintptr_t)dev_exports[i].function;
            printf("Dev module: %s::%s resolved for import %.*s\n", dev_exports[i].module, want,
                   (int)nid_length, name);
        }
    }
    pthread_mutex_unlock(&dev_lock);
    return found;
}
