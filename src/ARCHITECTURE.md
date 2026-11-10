# Runtime and loader — module map

`src/` is the host side of the port: it loads a prepared PS4 image, starts the game's own x86-64
code, and replaces the PS4 system libraries with C implementations. The CPU is not emulated. The
GPU library (`gpu/`, `libbbgpu.so`) is initialized through the shim and owns the Vulkan device.

The file headers are the authority when they disagree with this page.

## Startup

1. `scripts/prepare.py` parses the game's SELF/ELF (with `scripts/game_check.py`), maps its
   loadable segments, resolves relocations against the linked libc/libSceFios2, and writes a
   flat `boot.bin` (`BBPROBE1`..`BBPROBE5`) with segments, relocations, import names and
   capabilities. `scripts/link_*.py`, `scripts/patches.py`, `scripts/mods.py` run offline.
2. `src/probe.c:main` opens `boot.bin`, validates the header, maps the image at the guest
   addresses, applies patch writes and relocations, and installs import traps.
3. `runtime_start()` builds the HLE tables (`runtime_*.c`) and the runtime's own state.
4. `enter_on_stack` switches to a guest stack and jumps to the entry point; from then on the
   game's code runs natively. `runtime_restart()` unwinds and re-enters for in-game restarts.

An import the runtime does not implement lands on `unresolved` (`probe.c:190`), which prints the
first missing symbol and stops instead of executing garbage.

## Modules

| Path | Purpose |
|---|---|
| `probe.c` | loader, segment mapping, patches, import trampolines, fault/watchdog handlers, entry |
| `runtime.c`, `runtime.h` | HLE dispatch tables, `runtime_resolve`, ABI helpers, finalization |
| `runtime_memory.c`, `runtime_memory/` | guest address space, VMAs, backing, write traps, kernel memory calls |
| `runtime_thread.c`, `runtime_mutex.c`, `runtime_rwlock.c`, `runtime_sema.c`, `runtime_time.c` | threads and synchronization with PS4 semantics |
| `runtime_file.c`, `runtime_archive.c`, `runtime_bnd.c`, `runtime_dcx.c` | file I/O, archive readers, BND4 rebuilds, DCX |
| `runtime_audio.c`, `runtime_ngs2.c` | audio output and NGS2 |
| `runtime_pad.c`, `runtime_pad/`, `runtime_toypad.c` | pad, touchpad, keyboard/mouse, prompts |
| `runtime_savedata.c`, `runtime_trophy.c`, `runtime_content.c` | savedata, trophies, content profile |
| `runtime_hks.c`, `runtime_mods.c` | HKS script merging and the mod VFS |
| `runtime_dev_module.c` | the `bine-dev-sdk` export registry |
| `runtime_services.c`, `runtime_compat.c`, `runtime_remote.c`, `runtime_kernel.c` | service stubs and compatibility |
| `runtime_rewatch.c`, `runtime_rtc.c`, `runtime_ajm.c` | rewind, RTC, AJM audio |

## ABI

PS4 guest code uses the System V AMD64 ABI. Guest-to-host calls therefore pass arguments in the
same registers the host uses; `runtime.h` defines `ABI` as `__attribute__((sysv_abi))` so the
runtime still links correctly into a build whose default convention differs (MinGW), and every
function pointer the guest may call carries it. Host-to-guest callbacks use `GuestCallback`.
The loader's import trampolines (`mov edi, index; movabs rax, handler; jmp rax`) preserve the
guest's argument registers and never fake a return value.

The guest's floating-point state is set per thread by `runtime_orbis_fpu()` (MXCSR 0x9fc0,
x87 control word 0x037f). A speculative guest read may fault; the fault handler resumes the
`runtime_fault_recover` jump buffer instead of terminating (`probe.c:266`).

## Direct memory and write traps

Guest memory is mapped directly, not copied per access. `runtime_memory/` owns the VMA table,
the direct-memory pool and the backing view. The GPU side may ask the runtime to write-protect
pages (`runtime_memory_trap_covered`, `gpu_traps.c`): a CPU store then faults, the GPU side is
told first, the trap is lifted, and the store is retried. Ordering is fixed: arming publishes
the trap reason before `mprotect` and bumps the chunk epoch after it; lifting publishes zero
before the chunk bump and the `mprotect`, so a memo stored in between cannot miss a change.
Writes made outside guest code (file reads, DMA) call `runtime_memory_note_write` /
`runtime_memory_prepare_cpu_write` before landing. The game's libc copies call
`bb_gpu_pre_write_range` (`BB_LIBC_PREWRITE_TRAP=0` turns it off): a lock-free zero-word scan of
the trap reasons, and one call to the GPU side for the whole copy when any page is trapped, so
its owners lift a multi-page run in one `mprotect` instead of the copy faulting through the
kernel (and the handler's draw-pipe wait).

## HLE modules and the dev SDK

`runtime_resolve(name, is_data)` maps an import NID to a host function or data symbol. The
signed-in `bine-dev-sdk` (`include/bine/dev_module.h`) lets an external shared library export a
PS4 stub without editing the loader tables:

```c
BINE_DECLARE_MODULE(libSceFoo, 1)
static BINE_SYSV int64_t foo_init(uint64_t a, uint64_t b) { return 0; }
BINE_EXPORT_SYSV(libSceFoo, sceFooInit, foo_init)
```

`BINE_EXPORT_SYSV` registers through a constructor into `runtime_dev_module.c`; resolution asks
these exports before the built-in tables, so a module can also replace a built-in stub. A module
is loaded with `BB_DEV_MODULES=/path/libfoo.so`. The API version (`mod_api.h`) only grows.

## Mods

The mod VFS overlays `/app0` and `/hostapp` with the files of enabled mods (`runtime_mods.c`):
a guest open returns the last enabled mod's file, directory listings merge the game's entries
with the mods' additions, and a mod may place files inside guest archives. Everything is decided
at start-up from `<user>/mods` and `enabled.toml`; a broken manifest is logged and skipped, never
failing the game. `runtime_bnd.c` rebuilds BND4 archives with replacement entries;
`runtime_hks.c` merges plain-text HKS function overrides into a cached copy; the Lua mods SDK
lives on the GPU side (`gpu/shim/bbport_mod_lua.cpp`) and reads `<content root>/scripts`.

## Invariants

- Guest addresses below 1 TiB stay valid host addresses; host objects handed to the guest must
  not move above that (the loader keeps the heap non-PIE).
- A host function callable from guest code must use the SysV convention and must not throw
  across the boundary.
- The fault handler resolves GPU write traps before guest speculative-read recovery and only
  then reports a fatal fault.
- File writes and DMA into guest memory notify the GPU side before the bytes land.
- A mod, a missing import or a damaged cache entry is reported and skipped; it must not abort
  startup unless the game itself cannot run.

## Environment toggles

`docs/ENVIRONMENT.md` is the complete list. The ones most used here: `BB_USER_DIR`,
`BB_GAMES_DATA`, `BB_MODS_DIR`, `BB_DEV_MODULES`, `BB_GUEST_FPU`, `BB_CHUNK_COHERENCE`,
`BB_FAULT_WAIT`, `BB_SKIP_NETWORK_CHOICE`, `BB_TIMEOUT`.
