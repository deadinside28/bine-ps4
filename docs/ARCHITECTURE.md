# `bine-ps4` System Architecture

> **Russian version:** [ARCHITECTURE.ru.md](ARCHITECTURE.ru.md) | **Related docs:** [SHADER_TRANSLATOR_V2.md](SHADER_TRANSLATOR_V2.md) · [ZERO_CP_PLAN.md](ZERO_CP_PLAN.md) · [GAMES_INFAMOUS.md](GAMES_INFAMOUS.md)

`bine-ps4` (`2b544cb`, `GPL-3.0-or-later`) is the PlayStation 4 frontend of the `bine` translation layer. It executes x86-64 Orbis (`eboot.bin` / `.sprx`) binaries natively on the host CPU and translates Orbis kernel/system services, `libGnm` graphics calls, AMD PM4 command streams, and GFX7 (Sea Islands / Bonaire-class GCN) shaders into platform-neutral Vulkan operations executed by `bine` (`0ded8b0`, `LGPL-3.0-or-later`) across the pure C99 `bine-sdk` (`ccb63cf`, `0BSD`) ABI boundary.

---

## 1. Three-Repository Boundary & Licensing

The stack is split into three independent repositories with strict compile-time, link-time, and symbol-visibility isolation:

```mermaid
flowchart LR
    subgraph SDK["bine-sdk (ccb63cf · 0BSD)"]
        H["include/bine/*.h\n14 pure C99 ABI headers\nZero C++ / STL types"]
    end

    subgraph PS4["bine-ps4 (2b544cb · GPL-3.0-or-later)"]
        FE["libbine_ps4.so\ncmake/bine_ps4.map\n4 exported C symbols\nZero _Z* mangled exports\nPT_TLS < 0x19000"]
    end

    subgraph CORE["bine (0ded8b0 · LGPL-3.0-or-later)"]
        BC["libbine_core.so\ncmake/bine_core.map\n15 exported C symbols\nZero _Z* mangled exports\nVulkan / Upscale / Shader Core"]
    end

    FE -->|"#include <bine/*.h> only"| H
    BC -->|"#include <bine/*.h>"| H
    FE <-->|"Versioned C99 vtables\n(dlopen / C function pointers)"| BC
```

### Repository & Symbol Isolation Rules

| Repository | Baseline & License | Artifact & Linker Map | Exported Symbols & Invariants |
|---|---|---|---|
| **`bine-sdk`** | `ccb63cf` (`0BSD`) | Header-only C99 SDK (`include/bine/`) | **14 pure C99 headers**: `base.h`, `dev_inspector.h`, `dev_module.h`, `frame_pipeline_sdk.h`, `frame_plugin.h`, `frontend.h`, `gpu_render_abi.h`, `gpu_resources_abi.h`, `gpu_upscale_abi.h`, `gpu_vulkan_abi.h`, `mod_api.h`, `sdk.h`, `shader_frontend_abi.h`, `upscaler_backend_abi.h`. Every table carries `abi_version` and `struct_size`. |
| **`bine`** | `0ded8b0` (`LGPL-3.0-or-later`) | `libbine_core.so` (`cmake/bine_core.map`) | **Exactly 15 C symbols** (`local: *;`, zero mangled `_Z*` exports): `bine_gpu_vulkan_get_api`, `bine_gpu_resources_get_api`, `bine_gpu_upscale_get_api`, `bine_gpu_render_get_api`, `bine_shader_core_get_api`, `bine_core_host_register_guest_memory`, `bine_core_host_register_mod_host`, `bine_core_host_register_game_hints`, `bine_core_host_register_runtime_services`, `bine_core_host_ensure_standalone_core_api`, plus 5 VMA C functions (`vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation`). |
| **`bine-ps4`** | `2b544cb` (`GPL-3.0-or-later`) | `libbine_ps4.so` (`cmake/bine_ps4.map`) | **Exactly 4 C symbols** (`local: *;`, zero mangled `_Z*` exports): `BineFrontendGetModule`, `bine_dev_register_module`, `bine_dev_register_export`, `bine_dev_log_stub`. Zero `#include` of `bine` C++ headers; builds standalone via `-DBINE_PS4_BUILD_FULL_ENGINE=OFF`. |

### The `PT_TLS < 0x19000` (100 KiB) Invariant

On Linux/glibc, static thread-local storage (`PT_TLS`) of dynamically loaded libraries (`libbine_ps4.so` / `libbbgpu.so`) is carved directly out of every thread's fixed stack allocation—including guest Orbis threads created with tight PS4 stack budgets. Exceeding `0x19000` bytes (100 KiB) of `PT_TLS` causes guest stack overflows on worker threads (`GXWorker`, `JobWorker`). Consequently:
- Hot per-thread caches (`DirectBindlessTemplateCache`, `GnmHleDirectState`, `ReadyIndexMemo`, `GameThreadCtx`, `ZeroCpRecords`) allocate their working sets on the heap behind an 8-byte pointer or OS TLS key (`0` bytes in `PT_TLS`).
- Unit tests (`tests/test_gnm_lib_42.cpp`, `tests/test_gnm_lib_ticket_and_regs_memo.cpp`) inspect `dl_iterate_phdr` at runtime and fail CI if `PT_TLS` `p_memsz >= 0x19000`.

---

## 2. Strict C99 ABI Bridge (`include/bine/`)

`bine-ps4` never links against C++ classes from `bine`. Instead, `bine-ps4` adapters bind opaque C99 handles and versioned function-pointer tables defined in `include/bine/`:

| `bine-sdk` Header | C99 Vtable / Entrypoint | `bine` Implementation (`libbine_core.so`) | `bine-ps4` Consumer / Adapter | Responsibilities |
|---|---|---|---|---|
| `include/bine/gpu_vulkan_abi.h` | `BineGpuVulkanApi` via `bine_gpu_vulkan_get_api()` | `gpu/vulkan/gpu_vulkan_c_abi.cpp` | `gpu/vulkan/vulkan_abi_adapter.cpp`, `gpu/vulkan/nv_emulation.h` | `VkInstance` / `VkDevice` / swapchain setup, command & staging pools, descriptor heaps, timeline semaphores, `BineGpuVmaAllocator` (+ 5 exported `vma*` C calls), and `BB_EMULATE_NV_LIMITS` limit clamping. |
| `include/bine/gpu_resources_abi.h` | `BineGpuResourcesApi` via `bine_gpu_resources_get_api()` | `gpu/resources/gpu_resources_c_abi.cpp` | `gpu/buffers/`, `gpu/memory/`, `gpu/textures/` | `BineGpuBuffer_T`, `BineGpuStreamBuffer_T`, `BineGpuFaultBuffer_T`, `BineGpuHostImage_T`, `BineGpuPageWatch_T`, `BineGpuDirtyTracker_T`, and lock-free `BineGpuChunkEpochSharedState` shared state. |
| `include/bine/gpu_upscale_abi.h` | `BineGpuUpscaleApi` via `bine_gpu_upscale_get_api()` | `gpu/upscale/gpu_upscale_c_abi.cpp`, `gpu/capture/binecap.cpp` | `gpu/upscale/upscale_abi_adapter.cpp`, `gpu/capture/capture_abi_adapter.cpp` | FSR 3, FSR 4 / FSR 4.1.1, DLSS, SMAA, VBAO, frame generation, camera/object motion estimation, `.binecap` frame capture, `btrace`, and image diffing. |
| `include/bine/gpu_render_abi.h` | `BineGpuRenderApi` via `bine_gpu_render_get_api()` | `gpu/render/gpu_render_c_abi.cpp` | `gpu/render/render_abi_loader.h`, `gpu/render/pipeline_gpl.cpp` | Bindless index pools, `BineGpuSubmitMutexOpaque`, `BineGpuSubmitOrderOpaque`, `BineGpuSubmitCoalescerOpaque`, `BineGpuDirectSubmitPoolOpaque`, GPU breadcrumbs, low-latency pacing, `BineGpuGplManagerOpaque` (`GplManager`), and disk SPIR-V/pipeline blob stores. |
| `include/bine/shader_frontend_abi.h` | `BineShaderFrontendVtable` (`BineShaderFrontendGetVtable`) ↔ `BineShaderCoreApi` (`bine_shader_core_get_api`) | `gpu/shader/core/shader_c_abi.cpp` | `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h`, `gpu/platforms/ps4/shader/v2/pipeline.cpp`, `gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp` | Bi-directional C99 bridge between the PS4 GCN frontend and neutral `bine_shader_core` CFG/SSA/SPIR-V compiler (`BineSpirvCustomEmitterVtable`). |
| `include/bine/frontend.h` | `BineFrontendModule` (`BineFrontendGetModule`), `BineCoreApi`, `BineGpuHostApi` (`BineGetGpuHostApi`) | `gpu/shim/bine_frontend_loader.cpp`, `gpu/shim/bine_host_bridge.cpp` | `gpu/platform/ps4_frontend_module.cpp`, `gpu/shim/bine_core_api_populate.cpp`, `gpu/shim/bine_host_bridge.cpp` | Module bootstrap, ELF/SELF launch lifecycle, `BineGuestMemoryOps`, `BineGameHints`, `BineModHostOps`, `BineRuntimeServices`, and host command sink wiring. |

### Module Handshake & Call Flow

```text
bine-host / libbine_core.so                         libbine_ps4.so
───────────────────────────                         ──────────────
1. dlopen("libbine_ps4.so")
2. dlsym("BineFrontendGetModule") ───────────────►  gpu/platform/ps4_frontend_module.cpp
                                                      returns const BineFrontendModule*
3. BineCoreApi populated via                        gpu/shim/bine_core_api_populate.cpp
   bine_core_host_ensure_standalone_core_api() /      (BineGetGpuHostApi + host callbacks)
   bine_core_host_register_{guest_memory,mod_host,
   game_hints,runtime_services}()
4. module->init(&core_api) ──────────────────────►  Binds BineGpu{Vulkan,Resources,Upscale,Render}Api
                                                    & BineShaderCoreApi C99 function tables
5. module->boot_executable(argc, argv) ──────────►  src/probe.c : bb_probe_main()
```

---

## 3. Complete PS4 Game Execution Path

### 3.1 Offline ELF/SELF Preparation & `src/probe.c` Loader

Before first launch, Python tooling in `scripts/` prepares decrypted Orbis executables and firmware/game `.sprx` modules into a single flat boot image:
1. **`scripts/game_check.py` & `scripts/prepare.py`**: Inspect Orbis ELF/SELF headers, segment layouts, dynamic tables, and SDK versions, generating `boot.bin` (`BBPROBE1`..`BBPROBE4`).
2. **`scripts/link_modules.py` & `scripts/link_libc.py`**: Multi-module linker producing `out/boot-linked.bin` (`BBPROBE5`), embedding `procparam`, main-module TLS templates, module tables, cross-module NID bindings, and pre-linked Orbis `libc` hooks.
3. **Runtime Loader (`src/probe.c`)**:
   - `bb_probe_main` validates the `BBPROBE1`..`BBPROBE5` header, reserves low virtual address space so all guest segments map at `< 1 TiB` (preserving 32-bit/40-bit pointer assumptions in PS4 titles and GCN descriptors), and maps `PT_LOAD` segments via `mmap`.
   - `apply_patches` applies XML/TOML byte patches (`games/`, `patches/`), while `patch_guest_tls` rewrites guest `%fs:0x0` TLS accesses to switch cleanly between host glibc TLS and guest Orbis TLS blocks.
   - Import table slots are initialized to Xbyak/assembly trampolines targeting `unresolved`; on first call (or eagerly during startup), imports resolve through `runtime_resolve`.
   - `enter_on_stack` pivots `%rsp` onto the guest main stack (`MAIN_STACK`) and jumps to the Orbis entrypoint with `&params` and `guest_exit`. Soft title restarts invoke `runtime_restart` to tear down and re-enter `bb_probe_main` cleanly.

### 3.2 Dynamic NID Linking, ABI Bridging & Orbis HLE Services

- **NID Resolution (`src/runtime.c`)**: `runtime_start` initializes the Orbis process environment, VFS (`/app0`, `/data`, `/temp0`, `/download0`), pthreads/fibers, mutexes, semaphores, and event flags. `runtime_resolve` maps 64-bit Base64-encoded SHA-1 Orbis NIDs via `src/import_names.inc` and `src/import_names_extra.inc` to host HLE functions.
- **Calling Convention (`__attribute__((sysv_abi))`)**: PS4 uses the System V AMD64 ABI (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`). Every HLE entrypoint and guest callback carries `ABI` (`__attribute__((sysv_abi))`), allowing native execution on both Linux x86-64 and Windows x64 hosts without binary translation of CPU instructions.
- **External Dev Modules (`src/runtime_dev_module.c`)**: Shared objects listed in `BB_DEV_MODULES` include `include/bine/dev_module.h` and register custom HLE modules/NID overrides via `bine_dev_register_module`, `bine_dev_register_export`, and `bine_dev_log_stub`.
- **Orbis System HLE (`gpu/platform/`)**:
  - `gpu/platform/kernel/`: Virtual memory queries, `sceKernel*` queues (`equeue`), timers, filesystem, and thread scheduling.
  - `gpu/platform/videoout/`: Display flip queues, VBlank event delivery, and frame presentation handoff.
  - `gpu/platform/avplayer/` & `third_party/LibAtrac9/`: Media decoding and ATRAC9 audio support.
  - `gpu/platform/gnm/`: `sceGnmSubmitCommandBuffers`, `sceGnmSubmitAndFlipCommandBuffers`, `sceGnmSubmitDone`, compute queue management, and EOP/flip labels.
  - `gpu/platform/f16c_emulation.cpp` & `gpu/platform/sse4a_emulation.cpp`: Signal-handler instruction decoding for hosts lacking native `F16C` or AMD `SSE4a` (`extrq`/`insertq`/`movntsd`/`movntss`) instructions.

### 3.3 Guest Virtual Memory & Lock-Free GPU Write-Traps

PS4 exposes unified physical/virtual memory split into CPU-coherent `Onion` and GPU-optimized `Garlic` pools, plus flexible mappings. `src/runtime_memory.c` and its modular subcomponents (`src/runtime_memory/low.c`, `src/runtime_memory/backing.c`, `src/runtime_memory/vma.c`, `src/runtime_memory/heap_commit.c`, `src/runtime_memory/kernel_api.c`, `src/runtime_memory/gpu_traps.c`, `src/runtime_memory/gpu_interface.c`) implement unified guest memory backed by `memfd` file descriptors:

```text
Guest CPU Write (e.g. vertex ring / constant buffer / aliased render target)
  │
  ├─► [Path A: Hooked guest libc memcpy/memset/memmove] (BB_LIBC_PREWRITE_TRAP=1)
  │     └─► bb_gpu_pre_write_range(dst, len)
  │           Batch-scans 1-byte-per-4KiB trap_reasons[] -> single mprotect(PROT_READ|PROT_WRITE)
  │           + atomic chunk-epoch bump (zero SIGSEGV kernel transitions!)
  │
  └─► [Path B: Direct guest store to write-protected 4 KiB page]
        └─► SIGSEGV -> fault() in src/probe.c -> runtime_write_trap_fault()
              └─► gpu->handle_fault(ctx, si_addr) via BineGuestMemoryOps
                    Atomically bumps BineGpuChunkEpochSharedState (release/acq_rel)
                    + unprotects page & invalidates dirty GPU buffer/texture ranges
```

- **1-Byte-per-4KiB `trap_reasons` Table**: Tracks separate CPU-write trap bits for buffer caches, texture caches, and `V2Ready` descriptor pages across the guest address space.
- **Lock-Free Coherence (`BineGpuChunkEpochSharedState`)**: Defined across `include/bine/gpu_resources_abi.h` and `gpu/memory/chunk_epoch.h`, 64 KiB memory chunks maintain monotonically increasing atomic epochs with release/acquire-release (`acq_rel`) memory ordering so `GXWorker` D1 threads validate `DrawCache` and `HostPrep` rows without taking page locks.
- **Pre-Write Trap Batching (`bb_gpu_pre_write_range`, `BB_LIBC_PREWRITE_TRAP`)**: Intercepts bulk guest `libc` memory writes before touching `PROT_READ` pages, coalescing multi-page unprotects and GPU dirty notifications into a single syscall instead of one `SIGSEGV` per 4 KiB page.

### 3.4 HLE `libGnm` (42/42) & PM4 Command Processor

Because PS4 games statically link Sony's `libGnm` into `eboot.bin`, `gpu/gnm_lib/` identifies and hooks `libGnm` functions directly in guest code:
- **Signature Matching (`42/42` draw-path coverage)**: `gpu/gnm_lib/bbport_gnm_signatures.h`, `gpu/gnm_lib/bbport_gnm_signatures.cpp`, `gpu/gnm_lib/bbport_gnm_signatures.inc`, and `gpu/gnm_lib/bbport_gnm_variants.inc` match all 42 draw/dispatch/state `libGnm` functions across Orbis SDK 1.70–4.50+ variants.
- **4.4 ns Entry Hooks & DCB Replacement**:
  - `FastEntryPrologueSafe` (`gpu/platforms/ps4/shim/fast_entry_hook.h`, `BB_GNM_FAST_HOOKS=1`) installs low-overhead (~4.4 ns) prologue hooks without register spilling.
  - `BbGnmDcb` (`gpu/gnm_lib/bbport_gnm_dcb.cpp`) tracks guest `DrawCommandBuffer` cursors, while `BbGnmDcbReplace` (`gpu/gnm_lib/bbport_gnm_dcb_replace.cpp`, `BB_GNM_DCB_REPLACE=1`) uses Xbyak trampolines to replace guest PM4 packet serialization on covered calls.
  - `BbGnmObjects` tracks live `T#`/`V#`/`S#` sharp descriptors; `BbGnmConsts::DirectSlice` (`gpu/gnm_lib/bbport_gnm_consts.h`, `BB_GNM_DIRECT_CONSTS=1`) passes `<= 16 KiB` constant updates zero-copy from guest memory; `BbGnmReady` (`gpu/gnm_lib/bbport_gnm_ready.cpp`) pre-publishes shader/descriptor readiness ahead of submit.
- **PM4 Command Processor (`gpu/cp/`)**: `BbCp::CommandProcessor` (`gpu/cp/command_processor.h`), `gpu/cp/cp_decoder.h`, `gpu/cp/cp_decoder.cpp`, `gpu/cp/cp_graphics.cpp`, `gpu/cp/cp_compute.cpp`, and `gpu/cp/cp_cond_exec.cpp` decode AMD PM4 Type-3 command streams (DCB/CCB), maintain `Gcn::Regs` (`gpu/gcn/regs.h`), execute `CondExec`, `IndirectBuffer`, `DmaData`, `EventWriteEop`, and CE/DE counter synchronization, and serve as both the automatic fallback executor and bit-exact verifier for Zero-CP.

---

## 4. D1 / R2 / Zero-CP Direct Vulkan Pipeline

```mermaid
flowchart TB
    subgraph LEGACY["Legacy Stage A / Stage B Path"]
        L1["Guest GXWorker\nlibGnm writes PM4 to DCB"] --> L2["SubmitGfx\nmemcpy SubmittedCopy"]
        L2 --> L3["Stage A (bb:GpuComm)\nFull PM4 walk + draw_prep_build"]
        L3 --> L4["Stage B / Rasterizer\nPer-draw state resolve + VkCmd"]
    end

    subgraph MODERN["D1 + R2 + Zero-CP Direct Path"]
        M1["Guest GXWorker\nFastEntryPrologueSafe (4.4 ns)"] --> M2["R2: GnmHleDirectState\nShadow Regs (no PM4 walk_to)"]
        M2 --> M3["D1 Recorder (DcbStream)\nSecondary VkCommandBuffer Spans\n+ 1024 B ReadyGpuDrawRow (HostPrep v2)"]
        M2 --> M4["Zero-CP Non-Draw Stream\n32 B DcbNonDrawRecord + CcbHookRecord"]
        M3 --> M5["SubmitGfx: AssembleSubmissionPlan\n+ O(delta) MirrorSummary"]
        M4 --> M5
        M5 -->|"pending_plan->Covered()"| M6["CommandProcessor::RunZeroCpPlan\nPREDISPATCH + PreparePass + keep_open"]
        M5 -->|"UncoveredReason != None"| M7["Lazy SubmittedCopy\nCommandProcessor::RunGraphicsImpl"]
    end
```

### 4.1 D1 Direct Recording (`BB_GAME_VK_DIRECT=1`)

Implemented across `gpu/render/game_vk_recorder.cpp`, `gpu/render/game_vk_recorder_caches.cpp`, `gpu/render/game_vk_recorder_emit.cpp`, `gpu/render/game_vk_recorder_resolve.cpp`, and `gpu/render/game_vk_execute.cpp`, **D1** records Vulkan commands directly on the game's `GXWorker` threads during `libGnm` draw calls, bypassing Stage A/B for **>91–93%** of draws:
- **Per-Thread Spans (`DcbStream`)**: Each active DCB (`gpu/render/game_vk_stream.h`) records draws into secondary `VkCommandBuffer` spans tagged with DCB dword offsets and state deltas.
- **Lock-Free Pipeline & Draw Caches (`gpu/render/game_vk_caches.h`)**:
  - `PublishedPipeline`: Immutable snapshot of compiled `V2Ready` pipelines seeded across DCBs.
  - `PipeMemo` & `ResCache`: Thread-local/heap-backed memoization of pipeline selection and resolved resource bindings.
  - `DrawCache`: Caches validated draw packets and 1024-byte flat-argument rows across frames when guest chunk epochs (`BineGpuChunkEpochSharedState`) are clean.
  - `MultiDraw` (`gpu/render/multi_draw.cpp`): Coalesces back-to-back compatible indexed/direct draws sharing pipeline and render state.
- **1024-Byte `ReadyGpuDrawRow` & `HostPrep v2` (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`)**: Each D1 draw writes or reuses a 1024-byte `ReadyGpuDrawRow` (`gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`) addressed via 64-bit Buffer Device Address (BDA), eliminating per-draw `vkCmdBindDescriptorSets`. `HostPrep v2` resolves 16-slot chunks and `ordinal >= 8` descriptors directly on the CPU, cutting GPU `gpu/render/shaders/ready_flat_prep.comp` work by 52%–83%.

### 4.2 `PREDISPATCH`, `keep_open` & `V2Ready::PreparePass`

- **`PREDISPATCH` (`BB_GAME_VK_DIRECT_PREDISPATCH=1`, `BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT=1`)**: Managed by `gpu/render/game_vk_prep_arena.cpp`, dispatches all pending GPU flat-prep compute waves *before* opening the Vulkan dynamic rendering pass, avoiding mid-pass compute barriers that would force render-pass splits.
- **`keep_open` Dynamic Rendering Coalescing**: In `gpu/render/rasterizer.cpp` and `gpu/cp/cp_graphics.cpp`, `keep_open` leaves the current `vkCmdBeginRendering` pass open across consecutive secondary command buffer spans whenever `CanAppendPreRecordedSecondaries` (`gpu/render/scheduler.h`) confirms identical color/depth/stencil targets, formats, sample counts, and render area.
- **Unified Pre-Pass Barrier & Table Sync (`V2Ready::PreparePass`)**: `V2Ready::PreparePass(Rasterizer&, bool republish_active_targets)` (`gpu/render/v2_ready.h`, `gpu/render/v2_ready.cpp`) centralizes active render-target publication, Set 2 BDA page-table synchronization, `T#`/`S#` GPU hash-table flushes, and image layout / DCC barriers prior to secondary span execution.

### 4.3 R2 (`BB_GAME_VK_DIRECT_HOOK_DIRECT=1`) & Zero-CP (`BB_ZERO_CP_ASSEMBLER=1` / `BB_ZERO_CP=1`)

- **R2 Shadow State (`gpu/render/game_vk_hook_direct.h`, `gpu/render/game_vk_hook_direct.cpp`)**: With `BbGnmHle::GnmHleDirectState` (`gpu/gnm_lib/gnm_hle_direct_state.h`), `libGnm` state-setter hooks update a heap-backed shadow of `Gcn::Regs` and user-data SGPRs directly from C++ arguments instead of re-parsing the PM4 dwords (`walk_to`) that `libGnm` just wrote into the DCB.
- **Zero-CP Record Stream & Submission Assembler (`gpu/cp/zero_cp_records.h`, `gpu/cp/zero_cp_records.cpp`, `gpu/cp/zero_cp_assembler.h`, `gpu/cp/zero_cp_assembler.cpp`)**:
  - Non-draw `libGnm` hooks (`dispatch*`, `writeAtEndOfPipe`, `waitOnAddress`, `dmaData`, `waitOnCe`, `incrementDeCounter`, markers) append compact **32-byte POD `DcbNonDrawRecord`** entries sorted by DCB offset alongside `CcbHookRecord` constant-engine records and `ZeroCpElidedSegment` ranges.
  - At `SubmitGfx`, `AssembleSubmissionPlan` linearly merges D1 secondary `VkCommandBuffer` spans with `DcbNonDrawRecord` / `CcbHookRecord` operations and validates cross-submission/async-compute label dependencies via `ZeroCpInFlightTracker`.
  - When covered, `SubmitGfx` skips the `SubmittedCopy` DCB/CCB `memcpy` and bypasses full-DCB Stage A PM4 scans via **O(delta) `MirrorSummary`** fast-forwarding, executing the merged plan directly in `CommandProcessor::RunZeroCpPlan`.

### 4.4 Automatic Fallback to PM4 & Dual-Execution Verifier

Correctness is preserved unconditionally via two automatic fallback layers:
1. **R2 Health Monitor**: `HookDirectAutoFallbackEnabled` / `TriggerHookDirectAutoFallback` (`gpu/render/game_vk_hook_direct.h`) monitors every DCB gap walk; if an invalid PM4 packet header is encountered or unhooked PM4-gap draws/bytes exceed 50%, R2 automatically disables direct shadow assumption and falls back to full PM4 `walk_to`.
2. **Per-Submission Zero-CP Coverage Verdict (`pending_plan->Covered()`)**: `AssembleSubmissionPlan` inspects the entire submission and sets `UncoveredReason` (`gpu/cp/zero_cp_assembler.h`: `UncoveredDraw`, `IndirectDraw`, `IndirectBuffer`, `CondExec`, `PredicationActive` for unresolvable `PlanOpKind::SetPredication`, `UncoveredNonDraw`, `UnmetWaitLabel`, `CcbUnsupported`, `CcbCounterDeadlock`, `RolloverHazard`, `InvalidPm4`, `QueueFull`, `RepairedBuffer`). Whenever `!pending_plan->Covered()`, `bine-ps4` lazily materializes `SubmittedCopy` and executes the submission through `CommandProcessor::RunGraphicsImpl`. Setting `BB_ZERO_CP_ASSEMBLER=dry_run` runs dual-execution bit-exact verification comparing `AssembleSubmissionPlan` against `CommandProcessor::RunGraphicsImpl`.

---

## 5. Pipeline Cache, Memory Management & Live Upscaler Sync

### 5.1 Fossilize-Style GPL Precompilation & `mmap` SPIR-V Index

- **Warm-and-Destroy Driver Cache (`BB_GPL_FOSSILIZE_CACHE=1` default)**: On cold/unwarmed start, `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) calls `GplManager::WarmPreRasterAndDestroy` and `GplManager::WarmFragmentShaderAndDestroy` (`gpu/render/pipeline_gpl.cpp`) to compile stage libraries into `DriverPcache` and immediately destroy their `VkPipeline` handles instead of retaining 11k+ pipelines in `GplManager`. Once complete, `gpl_driver_warmed.bin` is written; on subsequent warm starts (valid `gpl_spirv_cache.bin` + `gpl_driver_warmed.bin`), startup skips stage-library creation and builds missing stage libraries on demand from `DriverPcache`.
- **Read-Only `mmap` SPIR-V Index (`BB_GPL_SPIRV_MMAP=1` default)**: `GplSpirvIndexedCache` (`gpu/platforms/ps4/render/gpl_spirv_indexed_cache.cpp`) opens `gpl_spirv_cache.bin` via read-only `mmap` with a compact offset index rather than loading all SPIR-V payloads into heap RAM (~0.4 s warm shader index load, ~3.5 GB RSS in 3D).
- **LTO Off by Default & Heap Trimming**: `BB_GPL_LTO=0` (opt-in `LINK_TIME_OPTIMIZATION_BIT_EXT`) avoids retaining LTO metadata in GPL libraries, and `malloc_trim(0)` (`gpu/platforms/ps4/render/shader_scanner.cpp`) returns freed precompilation heap pages to the OS.

### 5.2 VRAM & Guest Mirror Memory Management

- **Static VRAM Trimming (`BB_VRAM_TRIM=1` default)**: Trims oversized static VRAM allocations (`StagingBufferPool` keep/initial segments 128/32 MiB, `ObjectMotion` 1 Mi vertices / 32 MiB, `MirrorPoolCap` 64 MiB in `gpu/layer/buffer_cache_layer.cpp`).
- **Idle Demotion of Unused Guest Blocks (`BB_LAYER_IDLE_DIRECT_USE=1` default)**: `LayerProcessIdle` (`gpu/layer/buffer_cache_layer.cpp`) tracks idle guest VRAM mirrors using direct bindings (`layer_group_use`) instead of broad paged bindings (`group_use`), allowing unused guest blocks to be demoted from VRAM cleanly.

### 5.3 Live Upscaler Proxy Sync

- **Hybrid Live Presets (`BB_LIVE_HYBRID=1`) & `SceneTargets`**: `SceneTargets` (`gpu/upscale/upscale_abi_adapter.cpp`) manages reduced-resolution scene target proxies alongside `BB_LIVE_HYBRID=1`, allowing live switching across `FSR 4`, `FSR 3.1`, `FSR 1`, `DLSS` (on RTX), and `TAA` without restarts.
- **Read-Only Depth Proxy Fix (`BB_PROXY_RO_DEPTH_FIX=1` default)**: Binds read-only `SceneTargets` depth proxies via `SampleProxy` in `eDepthStencilReadOnlyOptimal` instead of forcing `eDepthStencilAttachmentOptimal` (`gpu/render/raster_targets.cpp`).
- **Scene-Pass Scale Invalidation**: `InvalidateScenePassEnv(bool reset_last_scale)` (`gpu/render/game_vk_recorder_caches.cpp`) resets cached scene-pass scale state on live preset changes, eliminating flashes and FPS drops.

---

## 6. Verified Performance Metrics (December 2026, LTO & LTO+PGO)

All measurements below were collected with zero steady-state visual regressions:

| Platform & Build | Title & Scene | Steady-State Throughput | Startup (Cold → Warm GPL Cache) | Key Pipeline Telemetry |
|---|---|---|---|---|
| **Desktop PC**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Native `2560×1080`, **LTO** | ***Bloodborne*** | **86.4–87.9 FPS**<br>(`1% low`: **65.9 FPS**) | **~0.4 s** warm shader index | **93.1% D1** direct coverage; **0** shader or pipeline compilations in steady state; ~3.5 GB RSS in 3D |
| **Desktop PC**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Native `2560×1080`, **LTO** | ***inFAMOUS: Second Son***<br>(Bridge scene, **12.3k draws/frame**) | Launches & renders cleanly | **+73 s → +26 s** (~2.8× faster) | `PA_CL_UCP_0` compile storm eliminated via `BB_V2_DYNAMIC_USER_CLIP_PLANES=1`; clean 8/8 burst frames |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO** | ***Bloodborne*** | **40.7 FPS** | Cached GPL warm start | Full 15 W APU budget prior to PGO |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO+PGO** | ***Bloodborne*** | **42.8 FPS**<br>(peak **43.0 FPS**) | Cached GPL warm start | **91.7 µs/draw** (**−37.4% CPU/draw** vs. pre-Zero-CP/PGO baseline) |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO / LTO+PGO** | ***inFAMOUS: Second Son***<br>(Bridge scene, **12.3k draws/frame**) | **5.2 FPS** (pre-UCP fix baseline) | Cached GPL warm start | Clean image and full HUD, **0** GPU faults or GPU resets |

---

## 7. Contributor Guide & Engineering Invariants

### High-Impact Areas for Contributors

1. **D1 Direct Compute & `DrawIndexIndirect`**: Extending D1 / Zero-CP coverage to high-frequency compute dispatches (~920/frame on the *inFAMOUS: Second Son* bridge) and indirect draw packets (`gpu/render/game_vk_recorder.cpp`, `gpu/cp/zero_cp_assembler.cpp`).
2. **R2 Gap-Sync for Non-`OnGnmDraw` Titles**: Synchronizing `walk_cursor` and `DcbStream` shadow state when titles mix inline PM4 packets with hooked `libGnm` calls (`gpu/render/game_vk_hook_direct.cpp`).
3. **Shader Translator V2 Coverage**: Lowering remaining `plan_dynamic` cases and divergent vertex-shader `sampler:vgpr` indexing via Set 1/Set 2 bindless arrays (see [SHADER_TRANSLATOR_V2.md](SHADER_TRANSLATOR_V2.md)).

### Mandatory Engineering Invariants

- **Strict Translation-Layer Architecture & `gpu/games/` Isolation**: Core subsystems (`src/`, `gpu/cp/`, `gpu/gnm_lib/`, `gpu/render/`, `gpu/platforms/ps4/shader/v2/`) must remain 100% game-agnostic. Title-specific hooks, memory patches, or `BineGameHints` overrides belong exclusively in `gpu/games/` (`gpu/games/bloodborne.cpp`, `gpu/games/infamous.cpp`), `games/`, `profiles/`, or `patches/`.
- **Centralized Environment Variable Registry**: Every `BB_*` runtime toggle must be declared in `gpu/shim/bb_env_vars.def` and validated with:
  ```bash
  python3 scripts/env_vars.py --check
  ```
- **`PT_TLS < 0x19000`**: Never add large `thread_local` arrays or structs (`std::array`, fixed buffers) to files linked into `libbine_ps4.so` or `libbbgpu.so`; allocate per-thread state on the heap and verify with `ctest` (`test_gnm_lib_42`, `test_gnm_lib_ticket_and_regs_memo`).
- **Standalone C99 ABI Verification**: Every change touching `gpu/shim/`, `gpu/platform/`, or `include/bine/` must pass the standalone frontend build without `BineCore` headers or libraries:
  ```bash
  cmake -S . -B out/build-fe -G Ninja \
      -DBINE_SDK_DIR=/path/to/bine-sdk \
      -DBINE_PS4_BUILD_FULL_ENGINE=OFF
  cmake --build out/build-fe
  nm -D --defined-only out/build-fe/libbine_ps4.so
  ```
  Verify that `nm -D --defined-only` lists only the 4 C symbols in `cmake/bine_ps4.map` and zero `_Z*` symbols.
