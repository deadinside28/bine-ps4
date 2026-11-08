// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Mods that replace single functions of a plain-text HKS file.  src/runtime_hks.c.
 *
 * A mod ships the full plain-text file (the base); <target>.override and <target>.patch.hks
 * files carry top-level function definitions merged into it by name.  Called by
 * runtime_mods_configure() after the load order and the file map are known. */
#ifndef BB_RUNTIME_HKS_H
#define BB_RUNTIME_HKS_H

/* Builds and caches the merged text for every target with override files, then points the mods'
 * file map at the cache.  Prints the reason and leaves the base file when merging is impossible;
 * never fails the game.  +user+ chooses <user>/modcache unless BB_MOD_CACHE_DIR is set. */
void runtime_hks_build(const char *user);

#endif
