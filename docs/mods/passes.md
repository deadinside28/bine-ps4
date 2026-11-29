# Post-processing passes

A pass is a full-screen fragment shader that runs on the finished frame. It works in any game:
no game profile is needed, because every game presents a final image. The shader is compiled at
run time by the same glslang that compiles the port's built-in shaders, so editing it does not
rebuild the port.

A pass runs after the game's own UI (it is part of the display buffer), after the port's display
encoding (the sRGB curve with the player's gamma and optional sharpening), and immediately before
the frame is presented. With HDR the source is the HDR frame as encoded for the display. Effects
therefore work on display-referred color: an sRGB frame is sampled through an sRGB view (the
shader sees linear values) and the sRGB target encodes the result.

## Files and manifest

```text
mods/Cinematic/
  mod.toml
  passes/
    vignette.frag
```

```toml
[[pass]]
name = "vignette"
file = "passes/vignette.frag"   # optional: passes/<name>.frag is the default
order = 10                      # all enabled mods' passes run in ascending order
point = "final"                 # the only point for now
params = [0.3, 0.5, 1.0, 0.01,   # vec4 params[0]
          1.0, 1.0, 0.0, 1.0,    # vec4 params[1]
          0.0, 0.0, 0.0, 0.0,    # vec4 params[2]
          0.0, 0.0, 0.0, 0.0]    # vec4 params[3]
```

Several `[[pass]]` tables may follow each other. A `point` other than `final`, an absolute or
`..` file path, or a file outside the mod is reported and that pass is skipped. A mod with only a
`passes/` folder and no game files is valid.

Passes of all enabled mods are ordered by `order`, then by the mod load order, then by name.
`params` may span lines; missing numbers are zero. A malformed `params` list skips that pass.

## Shader interface

The fragment shader is ordinary Vulkan GLSL. Start it with `#version 450` and declare:

```glsl
layout(location = 0) in vec2 uv;              // 0..1 over the frame
layout(location = 0) out vec4 color;
layout(binding = 0) uniform sampler2D source; // the finished frame

layout(push_constant) uniform Pass {
    vec4 params[4];   // the 16 numbers from mod.toml
    vec4 size_time;   // xy: frame size in pixels, z: the port's monotonic clock in seconds
} pc;

void main() {
    vec4 src = texture(source, uv);
    color = vec4(src.rgb * (1.0 - 0.3 * length(uv - 0.5)), src.a);
}
```

The vertex stage is the port's full-screen triangle; a shader only needs `main()`. `size_time.w`
is reserved. The source and target have the presentation format (BGRA8 sRGB or the HDR format),
so `texture()` and `color` see that format's values. The sampler uses linear filtering with
clamped edges. Bindings other than `binding = 0`, storage images and compute are not available.

The shader must compile for Vulkan 1.1 / SPIR-V 1.3. The port names its entry point `main`.

## Reload, errors, cost

The pass files and the manifests are polled every 500 ms. Editing a `.frag` file or the `params`
of its `[[pass]]` takes effect on the next frame, without restarting the game. A shader that does
not compile, or a pipeline the driver refuses, is logged as:

```text
Mod pass: <path>: <compiler output>
```

That pass stays disabled until the file changes; the game keeps rendering. A deleted pass stops
being applied. The old pipeline stays alive until the port exits so an in-flight frame can finish
using it.

With no pass files no GPU work and no descriptors are made: the presenter keeps its plain encode
path. Each pass costs one full-screen draw; a reload may compile on the render thread for a few
milliseconds. The shader source is limited to 256 KiB.

| Variable | Effect |
|---|---|
| `BB_MOD_PASSES=0` | turn the whole pass layer off |

If the build has no glslang development files, the layer is compiled out (`Mod passes: off` in
CMake's output) and mods with passes are ignored.

## Ready example

[`examples/mods/03-pass-vignette`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/03-pass-vignette) is a soft vignette with a
gentle color grade. It works in Bloodborne and the other games:

```sh
BB_MODS_DIR=$PWD/examples/mods bash run.sh
```

The log shows:

```text
Mod pass: loaded /.../passes/vignette.frag (vignette, order 10; params 0.35 0.55 1 0)
```
