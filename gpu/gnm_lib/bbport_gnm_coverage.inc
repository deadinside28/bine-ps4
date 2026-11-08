// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Needed draw-path functions that no signature row matches in one SDK build, with the reason
// established by disassembling that build's eboot (task/gnm-missing, tools/re/gnm_coverage.py
// reports the same rows). Format: {sdk, "name", reason}.
//   kCoveredInline  the function's stores are emitted inside another function (the creation or
//                   init path); the object registry sees the write there or at first bind.
//   kCoveredAtUse   the function is not linked; the resource is registered when its descriptor
//                   is first bound (the registry learns it at use).
//   kNotNeeded      the game does not use this function (no trace of its packet/register code).
// A game built with the same SDK shares this classification; a different build of that SDK may
// not, which is why the reason is recorded with the SDK value from procparam.
{0x04008061, "dcb.setVgtControl", kNotNeeded},
{0x04008061, "Buffer.setBaseAddress", kCoveredInline},
{0x04008061, "Buffer.setStride", kCoveredInline},
{0x04008061, "Texture.initAs2d", kCoveredAtUse},
{0x04008061, "Texture.setBaseAddress?", kCoveredAtUse},
{0x02508051, "Buffer.setBaseAddress", kCoveredInline},
{0x02508051, "Buffer.setStride", kCoveredInline},
{0x02508051, "Texture.setBaseAddress?", kCoveredAtUse},
{0x01750061, "Buffer.setStride", kCoveredInline},
{0x01750061, "dcb.setRenderTarget", kNotNeeded},
{0x01750061, "dcb.setClipControl", kNotNeeded},
{0x01750061, "dcb.setVsharpInUserData", kNotNeeded},
{0x01750061, "dcb.setTsharpInUserData", kNotNeeded},
{0x01750061, "dcb.setSsharpInUserData", kNotNeeded},
{0x01750061, "dcb.dmaData", kNotNeeded},
