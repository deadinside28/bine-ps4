# libGnm replacement layer — module map

The game's statically linked `libGnm` is replaced at function granularity. The layer does not
reimplement the library; it finds the game's own libGnm functions in the loaded image, installs
an entry hook, and either observes the call (the default) or replaces it (`BB_GNM_LIB_MODE`).
Everything above the hook — the PM4 decoder, the command processor, the draw path — keeps seeing
the same guest command stream.

The file headers are the authority when they disagree with this page.

## Entry points

| Function | Where | Purpose |
|---|---|---|
| `RegisterImplementation` / `EnsureRegistered` | `bbport_gnm_lib.cpp` | add an implementation before `PatchImage`; up to 64 |
| `PatchImage` | `bbport_gnm_lib.cpp:402` | match signatures in the image and install hooks |
| `SetImportedNames` | `bbport_gnm_lib.cpp` | let coverage count NID-imported driver entries |
| `MatchedSdk`, `LastCoverage` | `bbport_gnm_lib.cpp` | reporting and tests |
| `Enabled`, `FastHooks` | `bbport_gnm_lib.cpp` | switches, read once |

`BB_GNM_LIB=1` turns the layer on. `Implementations` name a libGnm function from the signature
base (`bbport_gnm_signatures.*`), may give a reference offset for a function not yet named, and
carry an observer and optionally a replacement. An observer runs before the game's function; a
replacement returns true when it handled the call and emulated the moved prologue.

## 42/42 needed functions

`bbport_gnm_needed.inc` lists the 42 libGnm functions the draw path calls (draw/dispatch,
target and state setters, user-data sharp setters, buffer/texture creation). They are the
functions whose per-frame cost matters; a variant that only exists for an unused helper does not
help a game. `bbport_gnm_coverage.inc` records the needed functions no signature row matches in
a given SDK build, with `kCoveredInline`, `kCoveredAtUse` or `kNotNeeded` as the reason. The
loader reports how many of the 42 this image has, including the 7 draw/dispatch entries a game
may call through `libSceGnmDriver` NIDs rather than its own libGnm copy (`bbport_gnm_dcb.h`).

## Fast entry trampoline

A full guest hook saves every register and the vector state because it may sit anywhere. At a
function's first instruction most of that is dead under the System V ABI: `[rsp]` is the return
address, flags and r10/r11 are not live, MXCSR and callee-saved registers survive a C++ callee,
and the upper YMM halves and xmm8-15 are caller-saved. `shim/fast_entry_hook.h` installs a
trampoline that keeps only the six integer argument registers, rax and xmm0-7, checks that the
prologue does not read the clobbered state (`FastEntryPrologueSafe`), and is otherwise byte
for byte the same instruction sequence. `BB_GNM_FAST_HOOKS` (default 1 with `BB_GNM_LIB`) makes
observers use it; a function whose prologue is unsafe falls back to the full hook. The cost of
an observed call is measured at 4.4 ns; the hooks are lock-free and use no TLS.

## BbGnmObjects registry

`bbport_gnm_objects.*` is the first consumer of the layer. The game creates textures, buffers
and render targets through libGnm; observers publish the object and its data address into a
registry. A `T#`/`V#` that reaches a draw is looked up by its data address, which is the lookup
a replacement path would use instead of guessing from the descriptor. Guest threads publish
lock-free; the draw path only notes the addresses it binds. The registry is diagnostic and
additive: nothing there changes the render. `BB_GNM_LIB_REPORT` prints its state periodically.

## Constants: direct bind and classification

`bbport_gnm_consts.*` implements zero-copy small constants (`BB_GNM_DIRECT_CONSTS`) on top of
the 42/42 knowledge:

- a lock-free 16-KiB constant-ring slab with wraparound tracking;
- O(1) 64-KiB chunk resolution in `BbLayer::GpuMemory`;
- collision-free 64-KiB chunk packet tracking for `DumpConstRam`/`WRITE_DATA`.

`DirectSlice` records where a direct binding came from: `BufferInitConst`, `BufferSetBase`,
`CbAlloc` or `DcbSetVsharp`. A slice is rejected for a warm-up lap, a ring wrap whose previous
lap is unfinished by the GPU, a slab that wraps faster than the EOP window, an address that
neither a monotonic ring nor a write-trapped static asset confirms, an unaligned offset, or a
range not wholly inside one guest memory source. Each rejection has a counter in `Summary`.

`bbport_hot_consts.*` (`BB_HOT_CONSTS_CENSUS=1`) is the read-only census behind that path. It
classifies small (<= 16 KiB) read-only bindings by origin: a block allocated in a command
buffer, a `DumpConstRam` target, the engine's constant ring (`Buffer.initAsConstantBuffer`), or
a registry object/other. "Other" is split by backing mapping: low image/static, flexible heap,
direct memory onion/garlic/other, unmapped. Per class it counts bindings, bytes, snapshot time
and the busiest 64-KiB regions. Nothing changes the render; every entry point returns at once
when the switch is off.

## Other modules

| File | Purpose |
|---|---|
| `bbport_gnm_dcb.*` | lock-free observers for the 35 DrawCommandBuffer/ComputeCommandBuffer methods, plus the 7 imported draw/dispatch NIDs |
| `bbport_gnm_census.*` | `BB_COHERENCE_CENSUS=1`: object classes and write attribution |
| `bbport_gnm_verify.*` | `BB_GNM_LIB_VERIFY=1`: compares fast-observer records against what PM4/draw-path read |
| `bbport_gnm_signatures.*` | the signature base and per-SDK matching |
| `bbport_gnm_consts_shadow.cpp` | shadow copies for the direct-const path |

## Invariants

- An observer must not change guest state or Vulkan state; it runs on the game's thread, on its
  stack, before the original function. A replacement must emulate the moved prologue exactly and
  return true only when it handled the call.
- Publishers are lock-free: guest threads must never take the renderer's locks.
- A hook is only installed at a function's first instruction, after a byte-for-byte check of the
  instructions it overwrites; failure leaves the function untouched.
- The consts path may only bypass a copy when the source cannot move under the GPU; every
  unproven case is rejected and read through the normal path.

## Environment toggles

| Toggle | Default | Effect |
|---|---|---|
| `BB_GNM_LIB` | off | the whole layer |
| `BB_GNM_LIB_MODE` | observe | `name=replace` for one function |
| `BB_GNM_FAST_HOOKS` | 1 | fast entry trampoline for observers |
| `BB_GNM_LIB_VERIFY` | off | self-verification against PM4/draw path |
| `BB_GNM_DIRECT_CONSTS` | off | zero-copy small constants |
| `BB_HOT_CONSTS_CENSUS` | off | constant origin census |
| `BB_COHERENCE_CENSUS` | off | object/write census |
| `BB_GNM_LIB_REPORT` | 0 | periodic report interval |
