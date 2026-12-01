// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* C interface of the GPU library (gpu/): the command processor and Vulkan renderer,
 * GnmDriver, VideoOut and kernel event queues, adapted to the native loader. */
#ifndef BBGPU_H
#define BBGPU_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const char *title;          /* window title */
    const char *serial;         /* CUSA id, names the pipeline cache */
    const char *user_dir;       /* pipeline cache/logs directory */
    uint32_t sdk_version;       /* from the eboot's procparam */
    uint32_t psf_attributes;    /* param.sfo ATTRIBUTE */
    int32_t width, height;      /* initial window size */
} BbGpuConfig;
/* BB_COHERENCE_CENSUS=1: the write paths the C runtime knows (guest libc copies, file reads) are
 * attributed in the census (gpu/gnm_lib/bbport_gnm_census.cpp). 0 otherwise: the runtime checks the
 * flag before calling. */
enum {
    BBGPU_COHERENCE_LIBC = 0,
    BBGPU_COHERENCE_FILE = 1,
};
extern int bbgpu_coherence_census;
/* The window's events until it closes, then exit (bbgpu.cpp; macOS: bb-probe's main thread). */
void bbgpu_window_loop(void);
void bbgpu_coherence_note_write(uint64_t address, uint64_t size, int source);
/* BB_WRITER_CENSUS=1: who writes the GPU-visible memory (memory/writer_census.cpp). Declared
 * copies pass their source and the guest caller; 0 otherwise: the runtime checks the flag. */
enum {
    BBGPU_WRITE_LIBC = 0,
    BBGPU_WRITE_FILE = 1,
    BBGPU_WRITE_DMA = 2,
    BBGPU_WRITE_DIRECT = 3,
};
extern int bbgpu_writer_census;
void bbgpu_writer_note_write(uint64_t address, uint64_t size, int source, uint64_t caller);
/* Registers kernel event queues (needed with or without graphics). */
void bbgpu_register_kernel(void);
/* Creates window, Vulkan device, presenter and GPU command processor. */
int bbgpu_init(const BbGpuConfig *config);
/* Function for an imported NID ("NID#lib#mod"), or 0 when the GPU library does not provide it. */
uintptr_t bbgpu_resolve(const char *scoped_nid);
/* Called first by the loader's SIGSEGV handler: 1 when a GPU page-tracking fault was handled. */
int bbgpu_handle_fault(void *ucontext, void *address);
/* BB_WRITE_LOG=1: prints the logged GPU-side writes to guest memory near the fault. */
void bbgpu_dump_guest_writes(void *ucontext);
/* Keyboard text entry through the game window (IME dialog). begin returns 0 when
 * no window exists; poll returns 0 typing, 1 confirmed, 2 cancelled (UTF-8 text). */
int bbgpu_text_input_begin(const char *initial_utf8, const char *prompt_utf8);
int bbgpu_text_input_poll(char *out_utf8, uint64_t size);
/* 1 while the in-game settings menu is open: the game's pad input is held neutral. */
int bbgpu_overlay_captures_input(void);
/* Mouse look (runtime_pad.c): the window takes the mouse when it is clicked (relative mode) and
 * lets it go on F1, losing focus or the menu opening. take: motion (pixels) and wheel notches
 * since the last call, reset; captured: 1 while the window holds it; enable: mouse_look=0 in
 * bbport.ini keeps the window from taking it. */
void bbgpu_mouse_take(double *dx, double *dy, int *wheel_up, int *wheel_down);
int bbgpu_mouse_captured(void);
/* Asks the window to take the mouse (relative mode, as a click in the game does); the window
 * thread does it. */
void bbgpu_mouse_capture(void);
void bbgpu_mouse_look_enable(int enabled);
/* A module's look at the window's events first (an SDL_Event and the SDL_Window, on the window
 * thread): nonzero takes the event (the port and the game do not see it). Up to 4. */
typedef int (*BbGpuEventFilter)(const void *sdl_event, void *sdl_window);
void bbgpu_add_event_filter(BbGpuEventFilter filter);
/* A module's menu pointer: nonzero while the game shows a menu the mouse points into. The window
 * then lets the mouse go and shows the cursor, and takes the mouse back after (as it had it).
 * Up to 4; pointer_wanted: any of them says so. */
/* A video (AvPlayer) playing now; bbgpu_video_skip stops it (1 when one was stopped). */
int bbgpu_video_active(void);
/* The game shows its world (not a loading screen): the clock of pad recordings runs. */
int bbgpu_world_active(void);
/* Microseconds the world has been shown (the pad recording clock). */
unsigned long long bbgpu_world_us(void);
int bbgpu_video_skip(void);
typedef int (*BbGpuPointerQuery)(void);
void bbgpu_add_pointer_query(BbGpuPointerQuery query);
int bbgpu_pointer_wanted(void);
/* A module's changes to the pad state the game reads (runtime_pad.c, after the host's input and
 * the scripted one): the buttons (PS4 bits); the sticks (lx ly rx ry) as they are. Up to 4. */
typedef void (*BbGpuPadFilter)(uint32_t *buttons, const uint8_t *sticks);
void bbgpu_add_pad_filter(BbGpuPadFilter filter);
void bbgpu_filter_pad(uint32_t *buttons, const uint8_t *sticks);
/* The shown frame's width / height (the display buffer's; the window letterboxes it). */
float bbgpu_frame_aspect(void);
/* A line of text over the game, near the bottom, until called with NULL (any thread). */
void bbgpu_overlay_banner(const char *utf8);
/* Trophies (gpu/shim/bbport_trophies.cpp): setup takes the game's sce_sys folder and the user
 * folder (once); unlock keeps the trophy and announces it over the frame the first time, and
 * returns the platinum unlocked along with it, else -1. */
void bbgpu_trophy_setup(const char *sce_sys_host_dir, const char *user_dir);
int bbgpu_trophy_unlock(int id);
/* Native mouse look: turns the game's camera (radians, applied at its next update); 0 when the
 * camera hook is not in (another game version, BB_NATIVE_MOUSE=0) or the camera does not take the
 * turns now (lock-on, menus): drive the right stick then. */
int bbgpu_camera_look(float yaw, float pitch);
/* The pipeline caches written by an earlier build, translated again for this one; called before
 * the runtime reserves the guest's memory (render/shader_rebuild.h). */
int bbgpu_rebuild_shader_caches(void);
/* One cache directory (RebuildCaches' child where there is no fork: bb-probe --rebuild-shader-cache). */
int bbgpu_rebuild_shader_cache(const char *dir);
int bbgpu_predict_shaders_test(const char *cache_dir, const char *pack, const char *game_dir,
                               const char *out_dir, int jobs);
int bbgpu_merge_shader_metas(const char *cache_dir, const char *pack, const char *game_dir,
                             const char *meta_dir, const char *out_pack, const char *work_dir, int jobs);
int bbgpu_meta_reconstruct_test(const char *cache_dir, const char *pack, const char *game_dir);
/* bb-probe --spec-census CACHE_DIR: what makes shader permutations differ. */
int bbgpu_spec_census(const char *cache_dir);
/* bb-probe --scan-shaders GAME_DIR [--out CSV]: the shader programs in the game's files (render/
 * shader_scan.h): "OrbShdr" blocks, DCX inflated, no game running. */
int bbgpu_scan_shaders(const char *game_dir, const char *out_csv);
/* bb-probe --precompile GAME_DIR [CACHE_DIR]: translate the shader recipes and every cache
 * input without SPIR-V (no game running; the cache profile.bin selects the GPU). */
int bbgpu_precompile(const char *cache_dir, const char *pack, const char *game_dir);
/* bb-probe --shader-stats CACHE_DIR OUT_CSV: the driver's per-stage statistics of the cache's
 * pipelines (a temporary copy; BB_SHADER_OPT=1 rebuilds it with SPIRV-Tools -O first). */
int bbgpu_shader_stats(const char *cache_dir, const char *out_csv);
int bbgpu_merge_shader_packs(const char *cache_dir, const char *pack_a, const char *pack_b,
                             const char *game_dir, const char *out_pack, const char *work_dir, int jobs);
/* Shader recipes (render/shader_rebuild.h): bb-probe --export-shader-recipes CACHE_DIR GAME_DIR OUT
 * and --import-shaders CACHE_DIR PACK GAME_DIR MOTION_PARAMS MOTION_POSITIONS (run by the GPU
 * library itself, before the guest's memory exists in that process). */
int bbgpu_export_shader_recipes(const char *cache_dir, const char *game_dir, const char *out_path);
int bbgpu_import_shader_recipes(const char *cache_dir, const char *pack, const char *game_dir,
                                unsigned long long motion_params, unsigned long long motion_positions);
/* bb-probe --filter-shader-recipes PACK KEEP_FILE OUT: the pack cut down to the programs
 * KEEP_FILE names (their permutations and the pipeline keys that use only them). */
int bbgpu_filter_shader_recipes(const char *pack, const char *keep_file, const char *out_pack);
/* Contributor attribution (gpu/shim/bbport_contributors.h): print the canonical table and check
 * its runtime .rodata digest against the four digests compiled into the build. Returns 0 when the
 * table is intact. `bb_contributors_table_anchor` is the link-time proof that the table is in the
 * library, referenced by bb-probe --credits. */
uint64_t bb_verify_contributors_table(int print_table);
extern const void *const bb_contributors_table_anchor;
/* 1 while the free camera (the community patch) is on: the mouse drives it through the right stick. */
int bbgpu_free_camera(void);
/* The game's current camera state (its projection parameters at +0x50), 0 until known. */
uint64_t bbgpu_camera_state(void);
/* The loader's imported symbols ("NID#lib#mod", `stride` bytes each), read before patching so the
 * libGnm coverage line counts draw commands called through the driver (inFAMOUS) as covered. */
void bbgpu_gnm_imports(const char *names, uint64_t stride, uint64_t count);
/* Patches the loaded image before the game runs (image still writable): libGnm entry hooks. */
void bbgpu_patch_image(unsigned char *image, uint64_t size);
/* The same, with the image's executable ranges (segment flags & 1) and the SDK version from
 * procparam: the libGnm signature matcher scans only those, for any game, not just 1.09. */
typedef struct {
    uint64_t address, size;
} BbGpuImageRange;
void bbgpu_patch_image_ranges(unsigned char *image, uint64_t size,
                              const BbGpuImageRange *ranges, uint64_t range_count,
                              uint32_t sdk_version);

/* CPU without SSE4a: the loader's SIGILL handler emulates EXTRQ/INSERTQ/MOVNTSS/MOVNTSD for the
 * sites the fast trampolines could not take. 1 when the faulting instruction was emulated. */
int bbgpu_handle_illegal_instruction(void *ucontext);
/* CPU without SSE4a (or BB_FORCE_SSE4A_EMU=1): replaces EXTRQ/INSERTQ in an executable segment
 * with trampolines that emulate them; sites that cannot be hooked fall back to the SIGILL handler
 * (with BB_FORCE_SSE4A_EMU=1 they become UD2 and keep their original bytes). */
void bbgpu_patch_sse4a(unsigned char *code, uint64_t size);
/* CPU without F16C (or BB_FORCE_F16C_EMU=1): every VCVTPH2PS/VCVTPS2PH in an executable segment
 * becomes a trampoline. Returns the number of F16C instructions found; *installed and *unhookable
 * (either may be NULL) say how many were replaced and how many must stay native. */
uint64_t bbgpu_patch_f16c(unsigned char *code, uint64_t size, uint64_t *installed,
                          uint64_t *unhookable);
/* Execution counts of the installed F16C trampolines (stderr). */
void bbgpu_f16c_report(void);
/* Execution counts of bbgpu_handle_illegal_instruction (stderr). */
void bbgpu_sse4a_report(void);
/* Number of symbols registered by the vendored libraries (diagnostics). */
unsigned bbgpu_symbol_count(void);
/* Expands BB_V2_READY=full into process environment switches before runtime reads. */
void bbgpu_apply_ready_preset(void);
/* Returns BineEnvVarKind (-1 if unknown) for a BB_* name of length `name_len`. */
int bbgpu_env_var_kind(const char *name, size_t name_len);
#ifdef __cplusplus
}
#endif
#endif
