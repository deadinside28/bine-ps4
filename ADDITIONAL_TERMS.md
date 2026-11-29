# Additional terms for bine-ps4

bine-ps4 is free software: you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version (**GPL-3.0-or-later**). The full text is in
[LICENSE](LICENSE).

This file contains additional terms under section 7 of the GNU GPL version 3, and one
additional permission. They apply to all material whose copyright is held by the bine-ps4
contributors: every file whose `SPDX-FileCopyrightText` notice names `bine contributors`,
`bbport contributors` or `deadinside28` (in any year), and any other file of this project that
is not listed as third-party material in [NOTICE](NOTICE).

Individual files keep the license named by their `SPDX-License-Identifier` header. In
particular, files marked `GPL-2.0-or-later` are compatible with GPLv3 and may be used under
GPL-3.0-or-later; files marked `MPL-2.0` remain under MPL-2.0 and are combined into this
GPL-3.0-or-later distribution under section 3.3 of MPL-2.0. Their notices are kept.

Third-party material keeps its own copyright and license, as stated in [NOTICE](NOTICE). If a
file says something else, that file's notice controls for that file.

If a provision below is found unenforceable, it does not affect the rest. The remaining terms
and GPL-3.0-or-later apply; section 7 of GPLv3 governs how additional terms are read and what
happens when one of them cannot be enforced.

## 1. Attribution (GPLv3 section 7(b))

When you convey bine-ps4 or a work based on bine-ps4, keep the following attribution and make
it visible in the places listed below:

> Based on bine-ps4 by deadinside28 — https://github.com/deadinside28/bine-ps4

- **Source distributions:** the attribution must appear in the README (or the main
  documentation file) and in the NOTICE file.
- **Programs with an About, Credits or Legal notices window:** it must appear in that window,
  together with the other Appropriate Legal Notices.
- **Programs without such a window:** it must appear in a README, NOTICE or credits file
  shipped with the program, or on the documentation page that serves as the program's legal
  notices.

You may translate the words around the attribution, but the name `bine-ps4`, the name
`deadinside28` and the URL must stay. You may add your own copyright and attribution above it.
Do not remove the copyright and license notices from the source files.

This attribution is not required for a Mod covered by section 3, and it does not apply to
third-party components.

## 2. Name (GPLv3 section 7(e))

The bine-ps4 copyright holders do not grant any rights under trademark, trade name or service
mark law to use the name `bine-ps4`, the bine-ps4 logo, or a name confusingly similar to them,
for a modified version of bine-ps4 or for a fork. Because no such permission is granted, a
modified version must be distributed under a different name and must not be presented as
bine-ps4 or as endorsed by the bine-ps4 authors.

This does not prevent:

- truthful statements that a work is based on bine-ps4, including the attribution above;
- referring to bine-ps4 in documentation, reviews, package descriptions, news and
  compatibility lists;
- keeping the name in unmodified source code, in the NOTICE file, and in the name of an
  unmodified copy.

No trademark registration is claimed by this section. It declines rights that the copyright
holders may have, as section 7(e) of GPLv3 allows.

## 3. Mods (additional permission)

As a special exception, the bine-ps4 copyright holders give permission to combine bine-ps4
with a Mod and to distribute that combination, and do not require the Mod itself to be licensed
under the GPL, if the Mod interacts with the bine runtime only through the Mod API and does not
link, wrap or embed bine-ps4 code.

Distributing a Mod together with bine-ps4 does not by itself make the Mod a covered work under
the GPL. The Mod may be distributed under any license its author chooses, including a
proprietary license. This exception does not change the license of bine-ps4 itself, and it does
not make the Mod part of bine-ps4.

**A Mod** is content or code that adds to or changes a game's files, assets, scripts, shaders,
interface, parameters or presentation when the game runs on bine, and that is loaded through
the Mod API. A Mod may be a texture or file pack, a script, a shader injection, a
post-processing pass, a game profile, or a combination of these.

**The Mod API** is the set of mod interfaces documented for the bine version the Mod targets,
primarily in [bine-sdk/docs/MODDING.md](https://github.com/deadinside28/bine-sdk/blob/main/docs/MODDING.md). It includes, as of this draft:

- `mod.toml`, the mods directory layout, load order, dependencies and conflicts;
- replacing or adding game files, and replacing files inside BND/DCX archives;
- texture replacement by content hash (DDS and PNG);
- HKS function overrides and the script merge;
- Lua scripts and the Lua mod SDK (`bine.api_version`, `profile`, and the documented globals);
- shader injections and post-processing passes;
- game profiles (TOML data files) and the names they define;
- documented hooks, events and pass inputs that the modding documentation exposes to mods;
- native plugin modules (shared libraries such as `.so` or `.dll`) that bine loads and that
  interact with bine solely through the documented mod C API (its function table and the
  headers published for it), when such an API is documented in the modding documentation.

The list describes the interface, not a promise that every interface exists in every build. A
new documented mod interface is covered by this exception when it is added.

This exception does **not** cover, and does not change the license of:

- a modified bine-ps4 binary, library, runtime or launcher;
- a fork of bine-ps4, or a work that includes bine-ps4 source code;
- a mod that patches, wraps or links bine-ps4's binaries, or embeds bine-ps4 code, instead of
  using the Mod API;
- a distribution that includes bine-ps4 itself: that distribution, including bine-ps4, remains
  under GPL-3.0-or-later and these terms.

This is a permission under the GPL, not a statement that a Mod is not a derivative work under
copyright law. It means that, as far as the bine-ps4 copyright holders are concerned, a Mod
that uses only the Mod API does not need a GPL license to be combined with bine-ps4. It does
not grant any rights in the game, its assets, or third-party components; a mod author remains
responsible for the rights in the mod's own content and for the game's terms.

## 4. Third-party components and compatibility

These additional terms are added only by the bine-ps4 copyright holders. They cannot and do not
change the license of code owned by others. Third-party components keep their own licenses
and notices, as listed in [NOTICE](NOTICE).

- Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, 0BSD, MPL-2.0, ISC, Zlib, and similar compatible
  licenses retain their own notices and terms.
- `GPL-2.0-or-later` files are compatible with GPLv3 and may be used under GPL-3.0-or-later.
- `MPL-2.0` files remain under MPL-2.0 and are combined into this GPL-3.0-or-later distribution
  under section 3.3 of MPL-2.0; their notices are kept.
- No GPL-2.0-only code is knowingly included; GPL-2.0-only is not compatible with GPLv3.

## 5. How to apply these terms to your own work

If you modify bine-ps4 and distribute the result, keep `LICENSE`,
`ADDITIONAL_TERMS.md`, and `NOTICE` with it, keep the source available as the GPL requires,
state the changes, and add the attribution from section 1. Give your modified version a
different name, as section 2 requires.

If you only write a Mod that uses the Mod API, you do not need to use the GPL for the Mod. You
may still want to keep a copy of this file so that your users know why the Mod works with
bine-ps4.
