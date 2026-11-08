// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* bine: folder mods with a mod.toml manifest (src/runtime_mods.c).
 *
 * The game's /app0 and /hostapp are overlaid with the enabled mods' files: a file opened
 * through the runtime comes from the last enabled mod in the load order that ships it, and
 * directory listings show the game's entries and the mods' additions.  Everything is decided
 * at start-up; enabled.toml is the state for the next start (the overlay's Mods page writes it).
 *
 * This is a host-only header: the C++ overlay declares these functions itself so libbbgpu does
 * not include the runtime's private headers. */
#ifndef BB_RUNTIME_MODS_H
#define BB_RUNTIME_MODS_H

#include <stddef.h>

/* Reads <user>/mods (or BB_MODS_DIR), applies the game's title id filter and loads
 * <root>/enabled.toml.  +title_id+ may be NULL.  Never fails the game: a broken mod.toml or
 * unreadable folder is logged and skipped.  Returns the number of mods applied. */
int runtime_mods_configure(const char *user, const char *title_id);

/* 1 and the mod's host file in +out+ when the guest path under /app0 or /hostapp is provided
 * by a mod; 0 when the game's own file is used. */
int runtime_mods_translate(const char *guest, char *out, size_t size);

/* Calls +visit+ for every direct entry a mod adds under the guest directory (the game's
 * listing is merged by runtime_file.c).  Returns the number of entries offered. */
typedef void (*RuntimeModsEntry)(void *context, const char *name, int is_dir);
int runtime_mods_list_dir(const char *guest, void *context, RuntimeModsEntry visit);

/* A host directory standing for a guest directory that exists only in mods (a mod adds a
 * folder the game package does not have).  1 when found. */
int runtime_mods_host_dir(const char *guest, char *out, size_t size);

/* 1 when some mod provides a path *below* this guest path (the game's own file of the same
 * name must give way to that folder). */
int runtime_mods_dir_implied(const char *guest);

/* Files a mod places *inside* a guest archive: <mod>/chr/c0000.anibnd.dcx/a00.tae or
 * <mod>/unpacked/chr/c0000.anibnd/tae/a00.tae.  The .dcx spelling wins over the one without it. */
typedef void (*RuntimeModsArchiveEntry)(void *context, const char *inner, const char *source);
int runtime_mods_archive_entries(const char *guest, void *context, RuntimeModsArchiveEntry visit);
/* 1 when such files exist (no file I/O). */
int runtime_mods_archive_implied(const char *guest);

/* Script patches for src/runtime_hks.c: a mod file <target>.override or <target>.patch.hks
 * carries top-level functions merged into the plain-text target file. */
int runtime_mods_script_patch_count(void);
/* One patch in the load order: the target guest path below /app0, its host file and the mod's
 * name.  Any output may be NULL with a zero size. */
int runtime_mods_script_patch(int index, char *target, size_t target_size, char *source,
                              size_t source_size, char *mod, size_t mod_size);
/* The file the load order provides for +target+ (the plain-text base) and its mod; 1 when there
 * is one.  +conflict+ is set when more than one mod provides the file. */
int runtime_mods_script_base(const char *target, char *source, size_t source_size, char *mod,
                             size_t mod_size, int *conflict);
/* Points the file map's +target+ entry at the merged text (a cache file). */
int runtime_mods_set_generated_source(const char *target, const char *source);
/* A conflict that is not a file replacement: two mods define one script function. */
void runtime_mods_add_function_conflict(const char *target, const char *function,
                                        const char *loser, const char *winner);

/* The Mods page (gpu/shim/bbport_overlay_mods.cpp).  Indices follow the load order. */
int runtime_mods_count(void);
const char *runtime_mods_root(void);
const char *runtime_mods_name(int index);
const char *runtime_mods_folder(int index);
/* The folder the mod's dvdroot_ps4 stands in (its scripts/ and metadata are there), and whether it
 * was applied (enabled, not rejected or locked). The Lua mods SDK (gpu/shim/bbport_mod_lua.cpp)
 * reads the .lua files of <content root>/scripts. */
const char *runtime_mods_content_root(int index);
int runtime_mods_applied(int index);
/* Enabled and accepted by this build's API range, the game filter, the package dependencies and
 * conflicts.  The other mod layers (Lua, passes, injections, textures) check this, not just
 * `enabled`, so a mod the manifest layer refused cannot still contribute. */
int runtime_mods_usable(int index);
int runtime_mods_api_version(void);
int runtime_mods_api_min(void);
const char *runtime_mods_version(int index);
const char *runtime_mods_author(int index);
const char *runtime_mods_description(int index);
const char *runtime_mods_status(int index);
int runtime_mods_enabled(int index);
int runtime_mods_priority(int index);
int runtime_mods_files(int index);
int runtime_mods_locked(int index); /* merged by the launcher before the game started */
int runtime_mods_movable(int index); /* not locked/rejected/skipped: the page may toggle or move it */
int runtime_mods_conflict_count(void);
/* One conflict: the guest path, the mod that lost and the mod that won. */
int runtime_mods_conflict(int index, char *path, size_t path_size, char *loser, size_t loser_size,
                          char *winner, size_t winner_size);
/* Writes enabled.toml for the next start; returns 1 when it was saved. */
int runtime_mods_set_enabled(int index, int enabled);
int runtime_mods_move(int index, int delta);
int runtime_mods_changed(void);
int runtime_mods_save_state(void);

#endif
