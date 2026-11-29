# Textures

bine can sample a host image instead of the texture the game uploaded. The game's memory and its
image are not changed: only the sampling view switches to the replacement. This works for color
textures that the game samples (not for render targets, depth surfaces, volumes or multisampled
images).

A mod puts replacement files in a `textures/` folder:

```text
mods/Upscaled Map/
  mod.toml
  textures/
    0123456789abcdef_2048x2048_bc7_f145.dds
```

## The file name is the key

The file name must be the texture's key, which bine computes from the game's own texture:

- the XXH3 hash of **mip level 0** of the guest image;
- its width and height;
- its Vulkan format number.

The name is:

```text
<hash>_<width>x<height>_<format-tag>_f<format-number>.dds
```

`<format-tag>` is a short name when the format is known (`bc1`, `bc2`, `bc3`, `bc4`, `bc5`,
`bc6h`, `bc7`, `rgba8`, `bgra8`, `r8`); otherwise only `_f<format-number>` is used:

```text
0123456789abcdef_2048x2048_f131.dds
```

You do not need to compute this by hand. Run once with `BB_TEX_DUMP=1`; the game writes each
guest texture it can replace to `<user>/texture_dump/<key>.dds`. Copy one of those files, edit
it, and keep its name. The dump is one mip level (level 0), in a DDS format bine can read back.

## DDS and PNG

- **DDS** is used as it is: the file's own format, size and mip chain. It may be compressed
  (BC1–BC7, BC6H) or uncompressed RGBA8/BGRA8/R8. A DDS exported by `BB_TEX_DUMP=1` is the safe
  starting point. If you add mips, they are uploaded level by level.
- **PNG** must be 8-bit RGB or RGBA, non-interlaced. bine converts it to the guest texture's
  color space and generates the mip chain down to 1x1 with a 2x2 box filter. A PNG is handy for
  a quick edit; a DDS keeps the original compressed format and size.

For the same key, `.dds` wins over `.png`. If two mods provide the same key, the folder whose
path sorts last wins: the roots are sorted by path, not by `priority` or `order`, so give each
key to one mod. The replacement's own width/height/format are used; if a file changes its
size/format/mip count while the game is running, bine asks for a restart to apply the new shape.
A removed file keeps its last host image until restart.

## Turning it on and off

Texture replacement starts automatically when at least one applied mod has a `textures/` folder.
The explicit switches are:

| Variable | Effect |
|---|---|
| `BB_TEX_REPLACE=1` | force replacement on; the files still come from the mods `textures/` roots (or `BB_TEX_REPLACE_DIR`) |
| `BB_TEX_REPLACE=0` | never sample host textures |
| `BB_TEX_REPLACE_DIR=/path` | one folder that holds key-named files itself (tests, one pack) |
| `BB_TEX_DUMP=1` | write each guest texture once per key to `<user>/texture_dump` |

A mod that the manifest layer refused (API, dependency, conflict, wrong game) does not replace
textures either. A loose folder that the manifest layer does not know keeps the old rule and is
scanned.

## Reload and restrictions

The `textures/` folders are scanned at start and then every 0.5 seconds. A changed file reloads
on its next bind if its size, format and mip count are unchanged; otherwise the old image stays
until the game restarts. The log says what happened:

```text
Texture replace: enabled; 1 texture root: /.../mods/Upscaled Map/textures
Texture replace: found 0123456789abcdef_2048x2048_bc7_f145: map.dds 2048x2048, 12 levels, 85.3 MiB
Texture replace: rejected <key>: a depth or volume image
Texture replace: rejected <key>: the texture-quality levels of the image are reduced
```

Replacement is skipped for:

- depth and volume images, multisampled images, arrays and 3D textures;
- images bound as a render target, depth target or storage image;
- images whose mip levels were reduced by the game's texture-quality setting (`skip_levels`).

Only the sampled view is replaced. The game still owns and can read its own texture memory.

## Making a replacement

1. Start the game with `BB_TEX_DUMP=1` and reach the scene with the texture.
2. Find the newest files in `<user>/texture_dump/`; the log prints each `Texture dump: <path>`.
3. Open the `.dds`, edit it in an image editor that keeps the DDS format, and save it under the
   same name in `mods/<your mod>/textures/`.
4. Start again without `BB_TEX_DUMP` (or leave it on; dumping and replacing are independent) and
   look for `Texture replace: found ...` in the log.

## Ready example

[`examples/mods/01-texture-replace`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/01-texture-replace) shows the folder and
a placeholder key. It is a valid mod; it simply does not match a real game texture until you
rename its file to a key from your own dump. Validate it with:

```sh
tools/mod-install.sh examples/mods/01-texture-replace --check
```
