# Shader injections

An injection adds a small program to the end of one **vertex** shader. It sees the final
clip-space position of the vertex, the vertex's model-space position and the mod's parameters, and
may change the clip position. This is enough for effects like swaying
grass, a breathing overlay, or a subtle wobble; it is not a full shader language and cannot
replace the game's shaders.

Injections are only used by the v2 shader translator. Start the game with
`BB_SHADER_V2=on`; without it the log says the injection is skipped. They are not part of the
release default; they are for modding.

## Files

```text
mods/Shader Sway/
  mod.toml
  shaders/
    000000000b0acf50.vs.inject.glsl
```

The file name before `.vs.inject.glsl` is either:

- the vertex program hash (the frame debugger's **Copy VS hash** button; 1–16 hex digits, a
  leading `0x` is accepted); or
- `@name`, where the active game profile supplies `render.<name>_vs` (or `render.<name>`). For
  example `@grass.vs.inject.glsl` asks Bloodborne's profile for `render.grass_vs`, so the mod
  carries no game hash and can work in another game whose profile uses the same name.

One file per program. If two enabled mods name the same program, only the last scanned
injection runs, so enable one mod per program at a time. A name that is neither a hash nor a
known alias is ignored with a message.
The code runs after the program's epilogue, so `clip` is the position the game wrote after the
port's depth-range and clip-space conversions. The injection cannot read varyings, textures or
the game's memory.

## The language

The file is a sequence of semicolon-terminated statements. There is no control flow, no loops and
no functions of your own.

Values and inputs:

| Name | Type | Meaning |
|---|---|---|
| `clip` | `vec4` | the final clip-space position; assign to it to move the vertex |
| `params[0]`..`params[3]` | `vec4` | the 16 numbers from `[shader_inject]` |
| `vertex_pos` | `vec3` | the vertex's model-space position: xyz of the first float fetch attribute, before the program's matrices (zero when the program has none) |
| `mod_params` | `vec4[4]` | the same four vectors as `params`, under a name that says what they are |
| `time` | `float` | seconds since the port started |
| `float`, `vec2`, `vec3`, `vec4` | types | declared locals: `vec4 p = clip;` |

Operators: `+ - * /`, unary `-`, swizzles (`p.xy`, `clip.xyz`), compound assignments
(`p.x += 1.0;`, `clip.xy = ...;`). A declaration must match its initializer's type exactly.
Constructors: `vec2(...)`, `vec3(...)`, `vec4(...)`; their arguments must add up to the target's
number of components. `float(x)` is accepted.

Functions: `sin`, `cos`, `abs`, `sqrt`, `floor`, `fract` (one argument, same type back),
`dot` (two vectors of the same size), `length` (vector to float), `normalize` (vector to a vector),
`mix` (two equal values and a float or the same vector), `min`, `max` (two equal types), `clamp`
(three equal types).

Comments are `// ...` and `/* ... */`. A source is limited to 64 KiB and an expression to 64
levels of nesting. An empty file is an error.

```glsl
// A sine sway of this vertex program. params[0] = (x amplitude, y amplitude,
// spatial frequency, time frequency).
vec4 p = clip;
float phase = time * params[0].w + p.x * params[0].z;
p.x += sin(phase) * params[0].x * p.w;
p.y += cos(phase * 0.7) * params[0].y * p.w;
clip = p;
```

`p.w` is the clip-space `w`; multiplying by it makes the on-screen movement independent of
distance. Keep amplitudes small (a few percent) or the geometry will visibly break.

## Parameters

The manifest's `[shader_inject]` table supplies up to 16 numbers, four per `params[i]`:

```toml
[shader_inject]
params = [0.06, 0.04, 3.0, 1.5]
```

Missing numbers are zero. The parameters and the source text are part of the program's identity:
editing either one rebuilds that program's module and pipeline on the next frame. The file is
polled at most every 400 ms. The injected pipeline itself is not written to the pipeline cache
(its parameters come from the manifest at run time); the generated module is cached by content.

## Following the player

`vertex_pos` and a parameter that carries the player's position let a mod move vertices away from
the footsteps (a trampled grass blade) in addition to a wind sway:

```glsl
// params[0] = (player x, y, z, trample radius), in the game's model/world units.
vec3 away = vertex_pos - mod_params[0].xyz;
float push = clamp(1.0 - length(away) / mod_params[0].w, 0.0, 1.0);
clip.xyz += normalize(away + 0.0001) * push * clip.w * 0.25;
```

`vertex_pos` is read through the program's fetch shader (swizzle and number conversion applied).
Which attribute is the position is a convention, not something the GPU says: it is the attribute
with the lowest input location that converts to float, and it is model space only when the engine
streams the position first. Check in the frame debugger with `clip.x += vertex_pos.x * 0.01;`.

The manifest gives `params` their start values. A host module (the bine-dev-sdk,
[DEV_SDK.md](https://github.com/deadinside28/bine-sdk/blob/main/docs/DEV_SDK.md)) can replace a vector every frame with `BineInjectSetParam(index, x, y,
z, w)` without rebuilding any pipeline; `BineInjectClearParams()` returns to the manifest. A Lua
script has the same calls as `bine.set_inject_param(index, x, y, z, w)`/`bine.clear_inject_params()`
([lua.md](lua.md#bineset_inject_paramindex-x-y-z-w-and-bineclear_inject_params)), and
`bine.camera_position()`/`bine.camera_forward()` give it the scene camera to follow without a
game-specific address.

The smooth falloff needs no `smoothstep` function (the language has none); its Hermite form is
three multiplications:

```glsl
float t = clamp((radius - length(d)) / (radius * 0.65), 0.0, 1.0);
float weight = t * t * (3.0 - 2.0 * t);
```

## The `grass-trample` example (Step 2)

[`tests/mods/grass-trample`](https://github.com/deadinside28/bine/tree/main/tests/mods/grass-trample) combines a wind sway by `time` and
`vertex_pos` with a trampled ring around the scene camera:

- `mod_params[0]` is `(x, y, z, radius)`, the live centre (the Lua script keeps it a few metres
  in front of the camera);
- `mod_params[1..3]` are the last three steps, `(x, y, z, weight)`, with the weight fading from 1
  to 0 over four seconds, so pressed grass stands up again after the player moves on;
- the bend is a manual `smoothstep` in the XZ plane, away from the point and down, weighted by
  `clamp(vertex_pos.y, 0.0, 1.0)`: a root (`vertex_pos.y == 0`) never moves, so blades stay
  rooted.

The shader is enough for a static ring. The Lua script
(`scripts/trample.lua`) feeds the live vectors from `bine.camera_position()` and
`bine.camera_forward()`; without a camera (a menu, a 2D game) it leaves the manifest's fallback
values, and on a game whose profile has no `logic.analog_getter` it loads without a per-frame hook.
Run only this example at a time with `BB_SHADER_V2=on BB_MODS_DIR=$PWD/tests/mods/grass-trample`
(a folder with `shaders/` is a mod root). Two enabled mods that inject the same program collide:
only the last scanned one runs. The camera position is the render
camera, so tune `LOOK` in the script to put the ring under the character.

## Cost and requirements

A program with an injection costs one extra push-constant block per draw: 80 bytes (four `vec4`
parameters and the clock) after the port's own 128-byte block. A program without an injection
pays nothing. The Vulkan device must report at least 208 bytes of push constants.

The translator must be v2 (`BB_SHADER_V2=on`). The port logs what it did:

```text
Mod shader inject: loaded /.../shaders/@grass.vs.inject.glsl (program 9da6aacb)
Mod shader inject: /.../shaders/@unknown.vs.inject.glsl: the game profile has no render.unknown_vs or render.unknown hash
Mod shader inject: /.../shaders/bad.vs.inject.glsl: line 2: unknown name 'foo'
Mod shader inject: 1 injection(s) loaded, but injections need BB_SHADER_V2=on
```

## Ready example

[`examples/mods/02-injection-sway`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/02-injection-sway) is a complete sway
with `@grass` and four parameters. In Bloodborne:

```sh
BB_SHADER_V2=on BB_MODS_DIR=$PWD/examples/mods bash run.sh
```

The other examples in that folder are applied too; copy only this folder to an empty mods folder
if you want to isolate it ([README](README.md#ready-examples)).
