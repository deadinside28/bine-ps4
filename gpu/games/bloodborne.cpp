// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Bloodborne (update 1.09): what the translator knows about its code. Addresses are those of the
// 1.09 executable (game_check.py makes sure that is the one running); every retail release runs
// the same one.
#include "game_profile.h"
#include "bbport_guest_hooks.h"
#include "bloodborne_kit_restore.h"
#include "bloodborne_menu_pointer.h"

namespace Game {
namespace {
constexpr std::uint64_t ImageBase = 0x800000000ull;

/// The retail releases (scripts/game_check.py SUPPORTED_TITLES): Bloodborne in the US, EU, UK, JP
/// and Asia, then the editions with The Old Hunters (US, EU, JP, Asia). Without its serial here a
/// region ran on the generic paths alone, and the new memory model crashed on entering the world
/// (issue #119, the US release: a null read in the allocator, 0x2085xxx). Its bookkeeping is in
/// GPU-mapped pages; DynamicWriters below keeps them in place from the first write (the hooks
/// alone do not matter for it: BB_GUEST_HOOKS=0 runs; BB_GAME_PROFILE=none crashes).
constexpr const char* Serials[] = {"CUSA00900", "CUSA00207", "CUSA00208", "CUSA00299", "CUSA01363",
                                   "CUSA03179", "CUSA03173", "CUSA03014", "CUSA03023"};

/// Reverse engineering: 0x2ab7350 computes vertices on the CPU (cloth) into a ~128 MiB ring, each
/// block written now and then; 0x20858a0 is the game's allocator, its bookkeeping in GPU-mapped
/// pages.
constexpr CodeRange DynamicWriters[] = {
    {ImageBase + 0x2ab7350, ImageBase + 0x2aba310},
    {ImageBase + 0x20858a0, ImageBase + 0x2085e20},
};

/// The pad device's analog getter (0x26917d0: rdi the device, esi the axis; the prologue does not
/// touch memory and is safe to call from any thread). A mod hooking it sees the first six integer
/// arguments; the example mod counts its calls (tests/mods/example-sdk-lua).
constexpr NamedCode ModFunctions[] = {
    {"bloodborne.analog_getter",
     "C5 F8 57 C0 83 FE ?? 77 ?? 48 63 C6 C5 FA 10 84 87 E4 01 00 00 C3"},
};

/// Safe production defaults for Bloodborne 1.09:
/// - `BB_V2_READY=full` + `BB_GAME_VK_DIRECT=1`; Stage 1/2 (`BB_GAME_VK_DIRECT_HOOK_DIRECT`,
///   `BB_ZERO_CP_ASSEMBLER`) remain safe opt-in `"0"` until full hardware sign-off.
/// - DCC RT (`BB_IMAGE_DCC_RT`): RDNA2 DCC metadata cache thrashing across the 6-MRT G-buffer
///   regresses 1024x640 (`28.65 -> 25.70 FPS`), whereas 640x400 gains ~2 FPS with DCC on;
///   `dcc_rt_allowed` disables DCC only for 1024x640 RTs while keeping it on elsewhere
///   (still explicitly overridable via `BB_IMAGE_DCC_RT=0|1`).
constexpr EnvDefault BloodborneEnvDefaults[] = {
    {"BB_V2_READY", "full"},
    {"BB_GAME_VK_DIRECT", "1"},
    {"BB_GAME_VK_DIRECT_HOOK_DIRECT", "0"},
    {"BB_ZERO_CP_ASSEMBLER", "0"},
};

void InstallHooks(const CoreServices& services) {
    // The resource loaders' copies, the GPU memory range allocator and the heap (bbport_guest_hooks).
    BbGuestHooks::Install(services.fresh_range, services.dead_range, services.live_range);
    // The mouse as a pointer in the game's menus (bloodborne_menu_pointer).
    BbMenuPointer::Install();
    // BBSC's kit back to the vanilla bells when BBSC is off (bloodborne_kit_restore).
    BbKitRestore::Install();
}
} // namespace

extern const Profile BloodborneProfile = {
    .name = "Bloodborne",
    .serials = Serials,
    .install_hooks = InstallHooks,
    .dynamic_writers = DynamicWriters,
    // The game's buffer-copy compute shader (not the export-stage copy shader).
    .buffer_copy_shader = 0xfefebf9f,
    // The camera's projection stores and the HUD's markers (BbGuestHooks::SetDisplayAspect).
    .camera_aspect = true,
    // No GPU binding seen in them (CPU-only prot=0x3 heaps; 1251 MiB less GPU memory): 0 the memory
    // system's own 116 MiB, 1 MAIN, 2 GFX, 6-8 and 11 small heaps, 12 HAVOK. Used by the GPU
    // (prot=0x33): 3 SystemShared, 4 GraphicsPrivate, 5 GraphicsPrivateB, 9 (5 MiB Scaleform/UI,
    // read in place through the BDA page table), 10 (8 MiB, its type 3).
    .host_only_allocations = (1ull << 0) | (1ull << 1) | (1ull << 2) | (1ull << 6) | (1ull << 7) |
                             (1ull << 8) | (1ull << 11) | (1ull << 12),
    // Indirect draws stay inside continuing render passes / GameVkDirect spans (unlike inFAMOUS,
    // Bloodborne's indirect draw argument buffers do not emit uninitialized ~1e9 instance counts).
    .indirect_draw_guard = false,
    .dcc_rt_allowed = [](std::uint32_t width, std::uint32_t height) {
        return !(width == 1024u && height == 640u);
    },
    // Both v2 switches are on for every game; they stay explicit here as the measured case: its
    // heavy fragment programs (the 8.7-a-frame light pass, ps 71c96598) are cheaper with both
    // (Steam Deck 32.8 -> 35.7-36.5 FPS, the GPU at ~1380 MHz instead of 1600; frame right).
    .v2_defer_lane_select = true,
    .v2_lane_regions = true,
    .mod_functions = ModFunctions,
    .env_defaults = BloodborneEnvDefaults,
};

} // namespace Game
