// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* The mods SDK's API version (docs/MODDING.md, "API versioning").
 *
 * The rule is one-way: the API only grows, and a behavior change or a removal waits for a new
 * version while the old one keeps working.  A manifest without `api` is version 1, so every mod
 * written before the field existed keeps loading.  The runtime and the Lua loader share this
 * header so they cannot disagree about the number. */
#ifndef BINE_MOD_API_H
#define BINE_MOD_API_H

/* 2: bine.set_inject_param/clear_inject_params and bine.camera_position/camera_forward. */
#define BINE_MOD_API_VERSION 2
#define BINE_MOD_API_MIN 1

#endif
