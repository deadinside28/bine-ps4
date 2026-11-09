/* SPDX-FileCopyrightText: Copyright 2026 bbport contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * bine-sdk: one include for contributors and mod authors.
 *
 *   mod_api.h        the mods SDK's API version (BINE_MOD_API_VERSION, docs/MODDING.md)
 *   dev_module.h     bine-dev-sdk: export PS4 HLE functions from a module in a few lines
 *   dev_inspector.h  bine-dev-sdk: what the v2 translator knows about a draw call
 *
 * See docs/DEV_SDK.md. */
#ifndef BINE_SDK_H
#define BINE_SDK_H

/* In a checkout the version header lives in src/; a packaged SDK ships a copy next to this file. */
#if defined(__has_include)
#if __has_include("mod_api.h")
#include "mod_api.h"
#else
#include "../../src/mod_api.h"
#endif
#else
#include "../../src/mod_api.h"
#endif

#include "dev_inspector.h"
#include "dev_module.h"

#endif
