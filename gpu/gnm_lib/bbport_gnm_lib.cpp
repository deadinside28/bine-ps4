// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/bbport_gnm_lib.h"

#include "gnm_lib/bbport_gnm_dcb.h"
#include "gnm_lib/bbport_gnm_dcb_replace.h"
#include "gnm_lib/bbport_game_async.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "gnm_lib/bbport_gnm_ready.h"
#include "gnm_lib/bbport_gnm_signatures.h"
#include "platform/ps4_core_api.h"
#include "platform/ps4_host_bridge.h"
#include "shim/bbport_guest_code_hooks.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

// libGnm's fast observers feed the PM4 path; contributor digests live in BineTelemetryOps.

namespace BbGnmLib {
namespace {

// The subset of libGnm the draw path calls, from the Bloodborne census: a signature table entry
// is "needed" when the game calls it per frame. The community report at load counts these, not
// all 515 functions (a variant that only exists for an unused helper does not help a game).
struct NeededEntry {
    std::uint64_t bb_offset;
    const char* name;
};
constexpr NeededEntry kNeeded[] = {
#include "gnm_lib/bbport_gnm_needed.inc"
};
constexpr std::size_t kNeededCount = sizeof(kNeeded) / sizeof(kNeeded[0]);

// Needed methods a game may call through the driver instead of its own libGnm copy. The NIDs are
// the entries of gpu/platform/gnm/gnm_driver.cpp's export table.
struct ImportedNeeded {
    const char* name;
    const char* nid;
};
constexpr ImportedNeeded kImportedNeeded[] = {
    {"dcb.drawIndex", "HlTPoZ-oY7Y"},
    {"dcb.drawIndexAuto", "GGsn7jMTxw4"},
    {"dcb.drawIndexOffset", "oYM+YzfCm2Y"},
    {"dcb.drawIndexIndirect", "ED9-Fjr8Ta4"},
    {"dcb.drawIndirect", "4v+otIIdjqg"},
    {"dcb.dispatch", "0BzLGljcwBo"},
    {"dcb.dispatchIndirect", "Z43vKp5k7r0"},
    {"sceGnmDispatchIndirectOnMec", "wED4ZXCFJT0"},
    {"sceGnmComputeWaitOnAddress", "ffrNQOshows"},
    {"sceGnmSetCsShader", "KXltnCwEJHQ"},
    {"sceGnmSetCsShaderWithModifier", "Kx-h-nWQJ8A"},
    {"sceGnmInsertDingDongMarker", "NfvOrNzy6sk"},
    {"sceGnmInsertPopMarker", "7qZVNgEu+SY"},
    {"sceGnmInsertPushColorMarker", "aPIZJTXC+cU"},
    {"sceGnmInsertPushMarker", "W1Etj-jlW7Y"},
    {"sceGnmInsertSetMarker", "jiItzS6+22g"},
    {"sceGnmSubmitAndFlipCommandBuffers", "xbxNatawohc"},
    {"sceGnmSubmitAndFlipCommandBuffersForWorkload", "Ga6r7H6Y0RI"},
    {"sceGnmSubmitCommandBuffers", "zwY0YV91TTI"},
    {"sceGnmSubmitCommandBuffersForWorkload", "jRcI8VcgTz4"},
    {"sceGnmSubmitDone", "yvZ73uQUqrk"},
};
constexpr std::uint32_t kImportedNeededCount =
    sizeof(kImportedNeeded) / sizeof(kImportedNeeded[0]);
std::uint32_t g_imported_mask = 0;

// Needed functions whose code is not a separate hook in one SDK build. The rows are the same
// as in bbport_gnm_coverage.inc; see that file for how each reason was established.
enum CoveredReason : std::uint8_t { kCoveredInline, kCoveredAtUse, kNotNeeded };
struct CoveredElsewhere {
    std::uint32_t sdk;
    const char* name;
    std::uint8_t reason;
};
constexpr CoveredElsewhere kCoveredElsewhere[] = {
#include "gnm_lib/bbport_gnm_coverage.inc"
};
constexpr std::uint32_t kCoveredElsewhereCount =
    sizeof(kCoveredElsewhere) / sizeof(kCoveredElsewhere[0]);

// bbport_gnm_needed.inc has 42 entries; plus R2 hook-direct dcb.* entries.
constexpr std::uint32_t kMaxImplementations = 256;
static_assert(kMaxImplementations >= kNeededCount,
              "kMaxImplementations must hold all entries of bbport_gnm_needed.inc");
Implementation g_implementations[kMaxImplementations];
std::uint32_t g_implementation_count = 0;
bool g_replace[kMaxImplementations]{};
bool g_hooked[kMaxImplementations]{};
std::uint32_t g_matched_sdk[kMaxImplementations]{};
CoverageStats g_last_coverage{0, std::uint32_t(kNeededCount), 0, 0, 0, 0, 0, 0};
struct HookReportRow {
    std::uint32_t sdk;
    const char* name;
    const char* status;
};
std::mutex g_hook_report_mutex;
std::vector<HookReportRow> g_hook_report;

void __attribute__((sysv_abi)) Dispatch(std::uint64_t tag, const Core::GuestRegisterSnapshot* registers) {
    if (tag >= g_implementation_count) {
        return;
    }
    const Implementation& implementation = g_implementations[tag];
    if (g_replace[tag] && implementation.replace &&
        implementation.replace(std::uint32_t(tag),
                               *const_cast<Core::GuestRegisterSnapshot*>(registers))) {
        // Per call, in the trampoline's frame: a global byte per function raced between threads.
        const_cast<Core::GuestRegisterSnapshot*>(registers)->skip_original = 1;
        return;
    }
    if (implementation.observe) {
        implementation.observe(std::uint32_t(tag), *registers);
    }
}

/// "name,name2": a function not named keeps the observe mode.
bool NameInList(const char* list, const char* name) {
    if (!list) {
        return false;
    }
    const std::size_t name_length = std::strlen(name);
    for (const char* token = list; token && *token;) {
        const char* end = std::strchr(token, ',');
        const std::size_t length = end ? std::size_t(end - token) : std::strlen(token);
        if (length == name_length && std::memcmp(token, name, name_length) == 0) {
            return true;
        }
        token = end ? end + 1 : nullptr;
    }
    return false;
}

/// BB_GNM_LIB_REPLACE names the functions to replace; BB_GNM_LIB_MODE=replace replaces every one
/// that has a replacement, and name=replace in BB_GNM_LIB_MODE names them one by one.
bool ReplacementRequested(const char* name) {
    if (const char* names = bb_env("BB_GNM_LIB_REPLACE")) {
        return NameInList(names, name);
    }
    const char* list = bb_env("BB_GNM_LIB_MODE");
    if (!list) {
        return false;
    }
    if (std::strcmp(list, "replace") == 0) {
        return true;
    }
    const std::size_t name_length = std::strlen(name);
    for (const char* token = list; token && *token;) {
        const char* end = std::strchr(token, ',');
        const std::size_t length = end ? std::size_t(end - token) : std::strlen(token);
        const char* equals = static_cast<const char*>(std::memchr(token, '=', length));
        if (equals && std::size_t(equals - token) == name_length &&
            std::memcmp(token, name, name_length) == 0) {
            const char* mode = equals + 1;
            const std::size_t mode_length = std::size_t(token + length - mode);
            return mode_length == 7 && std::memcmp(mode, "replace", 7) == 0;
        }
        token = end ? end + 1 : nullptr;
    }
    return false;
}

const BbGnmSignatures::Match* FindMatch(const std::vector<BbGnmSignatures::Match>& matches,
                                        const Implementation& implementation, std::uint32_t sdk) {
    if (implementation.bb_offset) {
        for (const BbGnmSignatures::Match& match : matches) {
            if (match.bb_offset == implementation.bb_offset) {
                return &match;
            }
        }
        return nullptr;
    }
    const BbGnmSignatures::Match* best = nullptr;
    for (const BbGnmSignatures::Match& match : matches) {
        if (!match.name || std::strcmp(match.name, implementation.name) != 0) {
            continue;
        }
        // The same name exists in the 2.00 base and in a hand-checked variant; the entry
        // recorded for this game's SDK wins when both match (identical bytes across versions).
        if (!best || (match.sdk == sdk && best->sdk != sdk)) {
            best = &match;
        }
    }
    return best;
}

bool CoveredByImport(const char* name) {
    for (std::uint32_t i = 0; i < kImportedNeededCount; ++i) {
        if (std::strcmp(kImportedNeeded[i].name, name) == 0) {
            return (g_imported_mask & (1u << i)) != 0;
        }
    }
    return false;
}

const CoveredElsewhere* FindCoveredElsewhere(const char* name, std::uint32_t sdk) {
    for (std::uint32_t i = 0; i < kCoveredElsewhereCount; ++i) {
        if (kCoveredElsewhere[i].sdk == sdk && std::strcmp(kCoveredElsewhere[i].name, name) == 0) {
            return &kCoveredElsewhere[i];
        }
    }
    return nullptr;
}

bool IsHookedByName(const char* name) {
    for (std::uint32_t i = 0; i < g_implementation_count; ++i) {
        if (g_hooked[i] && g_implementations[i].name &&
            std::strcmp(g_implementations[i].name, name) == 0) {
            return true;
        }
    }
    return false;
}

void UpdateActiveCoverage(std::uint32_t sdk) {
    CoverageStats stats{};
    stats.sdk = sdk;
    stats.needed_total = std::uint32_t(kNeededCount);
    for (const NeededEntry& needed : kNeeded) {
        if (IsHookedByName(needed.name)) {
            ++stats.hooked_needed;
            continue;
        }
        if (CoveredByImport(needed.name)) {
            ++stats.by_import;
            continue;
        }
        const CoveredElsewhere* elsewhere = FindCoveredElsewhere(needed.name, sdk);
        if (!elsewhere) {
            ++stats.missing;
            continue;
        }
        switch (elsewhere->reason) {
        case kCoveredInline: ++stats.inline_covered; break;
        case kCoveredAtUse: ++stats.at_use_covered; break;
        case kNotNeeded: ++stats.not_needed; break;
        }
    }
    g_last_coverage = stats;
}

void ReportCoverage(const std::vector<BbGnmSignatures::Match>& matches, std::uint32_t sdk) {
    std::size_t found = 0;
    std::size_t unique = 0;
    std::size_t context = 0;
    std::size_t by_import = 0;
    std::size_t inline_covered = 0;
    std::size_t at_use_covered = 0;
    std::size_t not_needed = 0;
    std::vector<const char*> missing;
    for (const NeededEntry& needed : kNeeded) {
        const BbGnmSignatures::Match* best = nullptr;
        for (const BbGnmSignatures::Match& match : matches) {
            if (!match.name || std::strcmp(match.name, needed.name) != 0) {
                continue;
            }
            if (!best || (match.sdk == sdk && best->sdk != sdk)) {
                best = &match;
            }
        }
        if (!best) {
            if (CoveredByImport(needed.name)) {
                ++by_import;
                continue;
            }
            const CoveredElsewhere* elsewhere = FindCoveredElsewhere(needed.name, sdk);
            if (!elsewhere) {
                missing.push_back(needed.name);
                continue;
            }
            switch (elsewhere->reason) {
            case kCoveredInline: ++inline_covered; break;
            case kCoveredAtUse: ++at_use_covered; break;
            case kNotNeeded: ++not_needed; break;
            }
            continue;
        }
        ++found;
        if (best->by_context) {
            ++context;
        } else {
            ++unique;
        }
    }
    std::printf("libGnm coverage: SDK 0x%08x, %zu of %zu needed functions found "
                "(%zu unique, %zu by anchor), %zu covered by import, %zu inline, "
                "%zu at first use, %zu not needed by this game",
                sdk, found, kNeededCount, unique, context, by_import, inline_covered,
                at_use_covered, not_needed);
    if (missing.empty()) {
        std::printf(", missing: none\n");
        return;
    }
    std::printf(", missing %zu:", missing.size());
    for (const char* name : missing) {
        std::printf(" %s", name);
    }
    std::printf("\n");
}

void StartReporter() {
    const long long seconds = bb_env_int("BB_GNM_LIB_REPORT", 0);
    if (seconds <= 0) {
        return;
    }
    std::thread([seconds] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(seconds));
            if (!Enabled()) {
                return;
            }
            BbGnmObjects::Report();
        }
    }).detach();
}

} // namespace

void SetImportedNames(const char* names, std::uint64_t stride, std::uint64_t count) {
    g_imported_mask = 0;
    for (std::uint64_t index = 0; index < count; ++index) {
        const char* name = names + index * stride;
        const char* hash = std::strchr(name, '#');
        const std::size_t length = hash ? std::size_t(hash - name) : std::strlen(name);
        for (std::uint32_t needed = 0; needed < kImportedNeededCount; ++needed) {
            if (length == std::strlen(kImportedNeeded[needed].nid) &&
                std::memcmp(name, kImportedNeeded[needed].nid, length) == 0) {
                g_imported_mask |= 1u << needed;
            }
        }
    }
}

void RegisterImplementation(const Implementation& implementation) {
    if (g_implementation_count < kMaxImplementations) {
        g_implementations[g_implementation_count++] = implementation;
    } else {
        std::printf("libGnm: %s dropped, more than %u implementations\n", implementation.name,
                    kMaxImplementations);
    }
}

void EnsureRegistered() {
    static bool registered = false;
    if (!registered) {
        registered = true;
        BbGnmObjects::RegisterImplementations();
        BbGnmDcb::RegisterImplementations();
    }
}

bool Enabled() {
    static const bool enabled = !bb_env_off("BB_GNM_LIB");
    return enabled;
}

bool AnyHooksWanted() {
    static const bool wanted = Enabled() || BbGameAsync::ProducerWanted() || BbGnmReady::Wanted() ||
                               (BinePs4::GameVk()->enabled() != 0);
    return wanted;
}

bool VerifyEnabled() {
    static const bool verify = Enabled() && bb_env_on("BB_GNM_LIB_VERIFY");
    return verify;
}

bool FastHooks() {
    static const bool fast = AnyHooksWanted() && bb_env_int("BB_GNM_FAST_HOOKS", 1) != 0;
    return fast;
}

std::uint32_t MatchedSdk(std::uint64_t tag) {
    return tag < kMaxImplementations ? g_matched_sdk[tag] : 0u;
}

void SetMatchedSdkForTest(std::uint64_t tag, std::uint32_t sdk) {
    if (tag < kMaxImplementations) {
        g_matched_sdk[tag] = sdk;
    }
}

std::uint32_t MaxImplementations() {
    return kMaxImplementations;
}

std::uint32_t ImplementationCount() {
    return g_implementation_count;
}

const Implementation* GetImplementation(std::uint32_t index) {
    return index < g_implementation_count ? &g_implementations[index] : nullptr;
}

const Implementation* FindImplementation(const char* name) {
    if (!name) {
        return nullptr;
    }
    for (std::uint32_t i = 0; i < g_implementation_count; ++i) {
        if (g_implementations[i].name && std::strcmp(g_implementations[i].name, name) == 0) {
            return &g_implementations[i];
        }
    }
    return nullptr;
}

std::uint32_t FindImplementationTag(const char* name) {
    if (!name) {
        return ~0u;
    }
    for (std::uint32_t i = 0; i < g_implementation_count; ++i) {
        if (g_implementations[i].name && std::strcmp(g_implementations[i].name, name) == 0) {
            return i;
        }
    }
    return ~0u;
}

std::size_t NeededCount() {
    return kNeededCount;
}

const char* NeededName(std::size_t index) {
    return index < kNeededCount ? kNeeded[index].name : nullptr;
}

CoverageStats LastCoverage() {
    return g_last_coverage;
}

void ReportGameVkHooks() {
    std::vector<HookReportRow> rows;
    {
        std::scoped_lock lock{g_hook_report_mutex};
        rows.swap(g_hook_report);
    }
    for (const auto& row : rows) {
        std::printf("Game VK direct libGnm hook: SDK 0x%08x %s %s\n",
                    row.sdk, row.name, row.status);
    }
}

void PatchImage(unsigned char* image, std::uint64_t size, std::uint32_t sdk,
                const ImageRange* ranges, std::uint64_t range_count) {
    std::vector<BbGnmSignatures::Range> executable;
    if (ranges && range_count) {
        executable.reserve(range_count);
        for (std::uint64_t i = 0; i < range_count; ++i) {
            executable.push_back({ranges[i].address, ranges[i].size});
        }
    } else {
        executable.push_back({0, size});
    }
    std::vector<BbGnmSignatures::Match> matches(1024);
    const BbGnmSignatures::Stats stats = BbGnmSignatures::Identify(
        image, size, executable.data(), executable.size(), matches.data(), matches.size());
    matches.resize(stats.matched < matches.size() ? stats.matched : matches.size());
    ReportCoverage(matches, sdk);
    if (!AnyHooksWanted()) {
        return;
    }
    EnsureRegistered();
    std::printf("libGnm: %zu signatures, SDK 0x%08x: %zu matched in the executable image "
                "(%zu unique, %zu by anchor context)\n",
                stats.entries, sdk, stats.matched, stats.unique, stats.context);

    std::uint32_t installed = 0;
    std::uint32_t sharp_hooks_mask = 0;
    const auto* game_vk = BinePs4::GameVk();
    const bool report_hooks = game_vk && game_vk->profile_enabled && game_vk->report_enabled &&
                              game_vk->profile_enabled() && game_vk->report_enabled();
    std::vector<HookReportRow> hook_report;
    const auto report_hook = [&](const char* name, const char* status) {
        if (report_hooks) {
            hook_report.push_back({sdk, name, status});
        }
    };
    const auto sharp_bit_for = [](const char* name) -> std::uint32_t {
        if (!name) {
            return 0;
        }
        if (std::strcmp(name, "dcb.setVsharpInUserData") == 0) {
            return BbGnmReady::kHookVsharp;
        }
        if (std::strcmp(name, "dcb.setTsharpInUserData") == 0) {
            return BbGnmReady::kHookTsharp;
        }
        if (std::strcmp(name, "dcb.setSsharpInUserData") == 0) {
            return BbGnmReady::kHookSsharp;
        }
        if (std::strcmp(name, "dcb.setPointerInUserData") == 0) {
            return BbGnmReady::kHookPointer;
        }
        if (std::strcmp(name, "dcb.setUserData") == 0) {
            return BbGnmReady::kHookUserData;
        }
        if (std::strcmp(name, "dcb.setUserDataRegion") == 0) {
            return BbGnmReady::kHookUserDataRegion;
        }
        if (std::strcmp(name, "dcb.setVsharpInUserDataGfx4") == 0) {
            return BbGnmReady::kHookVsharpGfx4;
        }
        if (std::strcmp(name, "dcb.setTsharpInUserDataGfx4") == 0) {
            return BbGnmReady::kHookTsharpGfx4;
        }
        if (std::strcmp(name, "dcb.setSsharpInUserDataGfx4") == 0) {
            return BbGnmReady::kHookSsharpGfx4;
        }
        return 0;
    };
    for (std::uint32_t index = 0; index < g_implementation_count; ++index) {
        g_hooked[index] = false;
        g_matched_sdk[index] = 0;
        const Implementation& implementation = g_implementations[index];
        const BbGnmSignatures::Match* match = FindMatch(matches, implementation, sdk);
        if (!match) {
            std::printf("libGnm: %s not found in this image\n", implementation.name);
            report_hook(implementation.name, "not_found");
            continue;
        }
        g_matched_sdk[index] = match->sdk;
        const bool requested = ReplacementRequested(implementation.name);
        const bool fast_replace_wanted =
            FastHooks() && implementation.replace_fast != nullptr &&
            (BbGnmDcbReplace::ShouldReplaceMethod(implementation.name) ||
             (requested && !implementation.replace));
        const bool replace = requested && implementation.replace && !fast_replace_wanted;
        g_replace[index] = replace;
        if (requested && !implementation.replace && !fast_replace_wanted) {
            std::printf("libGnm: %s has no replacement, observing it\n", implementation.name);
        }
        const bool const_producer =
            implementation.name &&
            (std::strcmp(implementation.name, "dcb.allocateFromCommandBuffer") == 0 ||
             std::strcmp(implementation.name, "dcb.setVsharpInUserData") == 0 ||
             std::strcmp(implementation.name, "dcb.setVsharpInUserDataGfx4") == 0 ||
             std::strcmp(implementation.name, "Buffer.initAsConstantBuffer") == 0);
        // BB_GAME_ASYNC only needs the three direct draw entries; the rest stay unhooked unless
        // the libGnm layer's own consumers ask for them.
        const bool draw_producer =
            BbGameAsync::ProducerWanted() && implementation.name &&
            (std::strcmp(implementation.name, "dcb.drawIndex") == 0 ||
             std::strcmp(implementation.name, "dcb.drawIndexAuto") == 0 ||
             std::strcmp(implementation.name, "dcb.drawIndexOffset") == 0);
        const std::uint32_t sharp_bit = sharp_bit_for(implementation.name);
        const bool sharp_ready = BbGnmReady::Wanted() && sharp_bit != 0;
        const bool hook_direct_dcb =
            (BinePs4::GameVk()->hook_direct_enabled() != 0) && implementation.name &&
            std::strncmp(implementation.name, "dcb.", 4) == 0;
        if (!replace && !fast_replace_wanted && !BbGnmObjects::Enabled() && !const_producer &&
            !draw_producer && !sharp_ready && !hook_direct_dcb) {
            g_hooked[index] = true;
            report_hook(implementation.name, "matched_only");
            continue;
        }
        const std::span<const std::uint8_t> prologue(match->hook, match->hook_length);
        std::uint8_t* const site = image + match->address;
        bool fast_replaced = false;
        if (fast_replace_wanted) {
            fast_replaced = Core::InstallFastGuestReplaceHook(
                site, prologue, index, implementation.replace_fast);
            if (!fast_replaced) {
                std::printf("libGnm: %s: the fast replace hook was refused, falling back\n",
                            implementation.name);
            }
        }
        const bool fast_wanted =
            !fast_replaced && FastHooks() && implementation.observe_fast && !g_replace[index];
        bool fast = false;
        if (fast_wanted) {
            fast =
                Core::InstallFastGuestEntryHook(site, prologue, index, implementation.observe_fast);
            if (!fast) {
                std::printf("libGnm: %s: the fast entry hook was refused, using the full one\n",
                            implementation.name);
            }
        }
        if (fast_replaced || fast ||
            Core::InstallGuestCodeHook(site, prologue, index, &Dispatch, nullptr,
                                       g_replace[index] ? match->hook_length : 0,
                                       g_replace[index])) {
            ++installed;
            g_hooked[index] = true;
            sharp_hooks_mask |= sharp_bit;
            const char* report_mode =
                fast_replaced ? "replace_fast"
                              : (replace ? "replace" : (fast ? "observe_fast" : "observe"));
            const char* log_mode =
                fast_replaced ? "replace, fast"
                              : (g_replace[index] ? "replace" : (fast ? "observe, fast" : "observe"));
            report_hook(implementation.name, report_mode);
            std::printf("libGnm: %s at 0x%llx (%s)\n", implementation.name,
                        static_cast<unsigned long long>(match->address), log_mode);
        } else {
            report_hook(implementation.name, "install_failed");
            std::printf("libGnm: hook for %s at 0x%llx failed\n", implementation.name,
                        static_cast<unsigned long long>(match->address));
        }
    }
    if (report_hooks) {
        for (const auto& entry : kImportedNeeded) {
            report_hook(entry.name, CoveredByImport(entry.name) ? "driver_import" : "not_imported");
        }
        for (const auto& entry : kNeeded) {
            if (FindImplementation(entry.name) || CoveredByImport(entry.name)) {
                continue;
            }
            const auto* elsewhere = FindCoveredElsewhere(entry.name, sdk);
            if (!elsewhere) {
                report_hook(entry.name, "no_implementation");
                continue;
            }
            switch (elsewhere->reason) {
            case kCoveredInline: report_hook(entry.name, "inline"); break;
            case kCoveredAtUse: report_hook(entry.name, "at_use"); break;
            case kNotNeeded: report_hook(entry.name, "unused"); break;
            }
        }
        std::scoped_lock lock{g_hook_report_mutex};
        g_hook_report.insert(g_hook_report.end(), hook_report.begin(), hook_report.end());
    }
    const auto sharp_covered = [&](const char* name, std::uint32_t bit) {
        if ((sharp_hooks_mask & bit) != 0 || CoveredByImport(name)) {
            return true;
        }
        const CoveredElsewhere* elsewhere = FindCoveredElsewhere(name, sdk);
        return elsewhere != nullptr && elsewhere->reason == kNotNeeded;
    };
    if (sharp_covered("dcb.setVsharpInUserData", BbGnmReady::kHookVsharp) &&
        sharp_covered("dcb.setTsharpInUserData", BbGnmReady::kHookTsharp) &&
        sharp_covered("dcb.setSsharpInUserData", BbGnmReady::kHookSsharp) &&
        sharp_covered("dcb.setPointerInUserData", BbGnmReady::kHookPointer) &&
        sharp_covered("dcb.setUserData", BbGnmReady::kHookUserData) &&
        sharp_covered("dcb.setUserDataRegion", BbGnmReady::kHookUserDataRegion) &&
        (sdk < 0x04000000u ||
         (sharp_covered("dcb.setVsharpInUserDataGfx4", BbGnmReady::kHookVsharpGfx4) &&
          sharp_covered("dcb.setTsharpInUserDataGfx4", BbGnmReady::kHookTsharpGfx4) &&
          sharp_covered("dcb.setSsharpInUserDataGfx4", BbGnmReady::kHookSsharpGfx4)))) {
        sharp_hooks_mask |= BbGnmReady::kHookAllCovered;
    }
    BbGnmReady::NoteSharpHooksInstalled(sharp_hooks_mask);
    UpdateActiveCoverage(sdk);
    const CoverageStats& cov = g_last_coverage;
    const std::uint32_t covered =
        cov.hooked_needed + cov.by_import + cov.inline_covered + cov.at_use_covered + cov.not_needed;
    std::printf("libGnm: %u of %u implementations hooked; active frame-path coverage %u/%u "
                "(hooked %u, import %u, inline %u, at-use %u, unused %u, missing %u)\n",
                installed, g_implementation_count, covered, cov.needed_total, cov.hooked_needed,
                cov.by_import, cov.inline_covered, cov.at_use_covered, cov.not_needed, cov.missing);
    StartReporter();
}

} // namespace BbGnmLib
