# Lua hooks

A mod can run a small Lua script before a function of the game, without patching the executable
on disk. The interpreter is Lua 5.4.7, built into the GPU library. This is the first step of the
SDK: a callback can read the arguments and the game's memory, but cannot change either. The game
function always runs unchanged after the callback returns.

## Scripts and the journal

Put `.lua` files directly in `<mod>/scripts/`:

```text
mods/Count Calls/
  mod.toml
  scripts/count.lua
```

Only top-level `*.lua` files are read (not subfolders), sorted by file name. A mod with no game
files may consist of `scripts/` and `mod.toml` alone. The scripts of all applied mods load once,
at startup, before any game code runs. `hook()` may only be called while a script loads.

Everything a script logs goes to the game log and to `<mods root>/lua.log`:

```text
Mods: lua: journal /.../mods/lua.log
Mods: lua: [Count Calls] loaded 1 script(s), 1 hook(s)
Mods: lua: [Count Calls] analog_getter calls in 5000 ms: 412
```

`BB_MOD_LUA=0` turns the loader off. `BB_MOD_LUA_RELOAD_MS=N` sets the script check interval
(default 1000 ms; `0` checks on every hook call).

## What a script can call

### `hook(target, function(args) ... end)`

Run the callback before the game function at `target`. `target` is either:

- a name from the active game profile. Both the code profile's long name
  (`bloodborne.analog_getter`) and a `[logic]` name (`analog_getter`) work. A `[logic]` name is
  the same string a profile uses in `profiles/<TITLE_ID>.toml`;
- a byte signature: hex bytes and `??` wildcards, optionally followed by ` +0xNN` (an offset
  added to the match). A run of hex digits without spaces is split into bytes:

  ```lua
  hook("C5 F8 57 C0 83 FE ?? 77 ?? 48 63 C6 C5 FA 10 84 87 E4 01 00 00 C3", on_call)
  hook("C5 F8 57 C0 83 FE ?? 77 +0x2", on_call)
  ```

  The address is searched once at startup in the game's executable segments. No match, more
  than one match, a match outside the executable segments, or a function whose first
  instructions cannot be moved is reported in the journal and fails the script load: none of
  that mod's hooks run, including the ones already declared. The game and the other mods keep
  running. The same signature hooked by two mods shares one installed hook.

The callback gets one table, `args`. `args[1]`..`args[6]` are the first six integer arguments
(`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`) of the game function. They are read-only. Lua sees them
as 64-bit integers, so pointers are usable as numbers. The arguments table is reused between
calls; do not keep a reference to it after the callback returns.

### `log(...)` and `print(...)`

Write one line to the journal (values are converted as Lua does). `print` is the same function
as `log`.

### `read_u32(address)`, `read_f32(address)`

Read 4 bytes of the game's memory. An unmapped address raises a Lua error instead of crashing the
game. The values are read from the game's memory, not from a GPU copy.

### `now_ms()`

The port's monotonic clock in milliseconds.

### `bine.set_inject_param(index, x, y, z, w)` and `bine.clear_inject_params()`

Replace one `vec4` of every loaded shader injection's `params`/`mod_params` without rebuilding a
pipeline: `index` is 0..3 and the four numbers are the vector. A value set here wins over the
mod's `[shader_inject] params` for every injected draw; `clear_inject_params()` returns to the
manifest. The call only writes push-constant values, so it is cheap enough for a per-frame hook.
An index outside 0..3 is a Lua error (`set_inject_param: index must be 0..3`). This is the Lua
side of `BineInjectSetParam` ([DEV_SDK.md](https://github.com/deadinside28/bine-sdk/blob/main/docs/DEV_SDK.md)).

### `bine.camera_position()` and `bine.camera_forward()`

The last committed scene camera in the world, as three numbers: the render camera's position and
the direction it looks. Both return `nil` before the first scene camera (a menu, a 2D game, or a
build without camera motion tracking). This is the camera the motion vectors use, not the player
character; in a third-person game a point in front of it is a usable approximation (see the
`grass-trample` example). The values are published once per frame, so a hook sees the previous
frame's camera at worst.

```lua
require_api(2)                 -- these four calls were added in mods API 2
local x, y, z = bine.camera_position()
local fx, fy, fz = bine.camera_forward()
if x then
    bine.set_inject_param(0, x + fx * 2.5, y, z + fz * 2.5, 1.5) -- x, y, z, radius
end
```

The full Step 2 trail (a ring of the last three steps that fades over four seconds) is
[`tests/mods/grass-trample`](https://github.com/deadinside28/bine/tree/main/tests/mods/grass-trample).

### `profile.get(dotted_key)`

A value from the game's knowledge profile (`profiles/<TITLE_ID>.toml`, see
[Game profiles](profiles.md)). A missing or empty value is `nil`. Strings, numbers and booleans
come back as Lua values; an array is a table `1..n`; a section is a table of its keys. The call
reads the already loaded file and allocates only for a value it returns.

### `require_api(N)` and `bine.api_version`

`require_api(N)` refuses to load the script with a readable error when `N` is newer than the
build. `bine.api_version` is the build's mods API version (the current build implements `2` and
supports `1..2`). Put the call at the top:

```lua
require_api(1)
log("mods API", bine.api_version)
```

### Not available

`io`, `os`, `package` and `debug` are absent. `dofile`, `loadfile`, `require` and
`collectgarbage` are removed. `table`, `string`, `math`, `utf8` and the base library are
available.

## Errors, threads and reload

A Lua error in a callback is caught, logged as `script error N/8: ...`, and the game function
still runs. After eight errors the mod is disabled until its scripts change or the game restarts.

Hooks run on whatever thread calls the game function. Each mod has one Lua state and one mutex,
so its callbacks are serialized. Callbacks must be cheap: they run inside the game's function
call, and an allocation or a lock on every call costs frame time. Avoid doing work on every call;
count and log every few seconds, as the example does.

When a script file's size or modification time changes, the mod's state is recreated and all of
its hooks are rebound; the installed jump sites stay in place. A script that fails to load leaves
the previous state running. The same check is rate-limited by `BB_MOD_LUA_RELOAD_MS`.

## Limits and hook site requirements

- At most 64 Lua mods and 2048 hook sites.
- A script is at most 4 MiB.
- To install a hook, the function's first whole instructions (at least 5 bytes) must be movable:
  no RIP-relative memory operand and no relative branch before the fifth byte. Decoding stops
  once 64 bytes are covered, and the instruction that crosses that point is moved whole (at most
  78 bytes). A relative instruction after the fifth byte ends the moved prefix. A signature matching data, or
  a prologue that cannot be moved, is reported and skipped.
- An address may be claimed by only one site; scripts that name the same function share it.

## Example

[`examples/mods/04-lua-hook`](https://github.com/deadinside28/bine-sdk/tree/main/examples/mods/04-lua-hook) counts calls of a Bloodborne
function and logs every five seconds:

```lua
local calls, last = 0, now_ms()
hook("analog_getter", function(args)
    calls = calls + 1
    local now = now_ms()
    if now - last >= 5000 then
        log("analog_getter calls in", now - last, "ms:", calls)
        calls, last = 0, now
    end
end)
```

Start Bloodborne with:

```sh
BB_MODS_DIR=$PWD/examples/mods bash run.sh
```

The journal line `[Lua hook example] loaded 1 script(s), 1 hook(s)` and the periodic counts
confirm that the hook works. If the profile is disabled (`BB_GAME_PROFILES=0`), use the byte
signature from `profiles/bloodborne.toml` instead of the name.
