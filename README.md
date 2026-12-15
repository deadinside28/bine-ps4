<p align="left">
  <a href="https://discord.gg/hgdauHFrM">
    <img src="https://img.shields.io/badge/Discord-Join%20the%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join our Discord" height="36" />
  </a>
</p>

# `bine-ps4` Architecture

> **Russian version:** [README.ru.md](README.ru.md)

## Documentation Index

- **[System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Three-repository C99 ABI isolation, Orbis ELF/SELF loader, lock-free `memfd` write-traps, `42/42` HLE `libGnm`, D1 / R2 / Zero-CP direct Vulkan pipeline, Fossilize-style GPL cache, VRAM trimming, and live upscaler proxy sync.
- **[Shader Translator V2 (`docs/SHADER_TRANSLATOR_V2.md`)](docs/SHADER_TRANSLATOR_V2.md)** — `GCN → V2 IR → SPIR-V` compiler split, `V2Ready` Set 1/Set 2/BDA layout, semantic interpolant locations, unified FS multistage, `VK_EXT_graphics_pipeline_library` (GPL) warm-and-destroy cache, and `mmap` SPIR-V index.
- **[inFAMOUS: Second Son Status (`docs/GAMES_INFAMOUS.md`)](docs/GAMES_INFAMOUS.md)** — Subsystem audit, `PA_CL_UCP_0` & D1 `PREDISPATCH` fixes, tunnel vs. bridge telemetry, and optimization targets.
- **[Zero-CP Design Plan (`docs/ZERO_CP_PLAN.md`)](docs/ZERO_CP_PLAN.md)** — Engineering roadmap and design invariants behind direct `libGnm`-to-Vulkan submission assembly.
- **[Known Issues (`docs/KNOWN_ISSUES.md`)](docs/KNOWN_ISSUES.md)** — Current open limitations, cold-start shader scan behavior, and resolved issues log.
- **[Adding a Game or SDK Module (`docs/ADDING_A_GAME_OR_SDK.md`)](docs/ADDING_A_GAME_OR_SDK.md)** — How to add game profiles, patches, and HLE `libSce*` modules.
- **[Experiments & Lessons (`docs/EXPERIMENTS_AND_LESSONS.md`)](docs/EXPERIMENTS_AND_LESSONS.md)** — Verified architectural lessons and performance findings.
- **[Debugging & Environment (`docs/DEBUGGING.md`)](docs/DEBUGGING.md)** & **[Environment Variables (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Logging, crash diagnostics, and full `BB_*` reference.

---

## 1. Role & Scope

`bine-ps4` (`GPL-3.0-or-later`) encapsulates all PlayStation 4-specific functionality of the `bine` translation layer. It follows a strict 3-repository architecture with a pure C99 ABI boundary:

- **`bine-sdk` (`0BSD`)** — Pure C99 ABI headers separating host/core from platform frontends.
- **`bine` (`LGPL-3.0-or-later`)** — Platform-neutral Vulkan engine, shader core (`bine_shader_core`), upscalers, and runtime host.
- **`bine-ps4` (`GPL-3.0-or-later`)** — PlayStation 4 frontend: runs guest x86-64 PS4 executables (`eboot.bin` / Orbis ELF/SELF) natively on the host CPU and translates PS4 system calls, `libGnm` graphics commands, and GCN shaders into platform-neutral Vulkan calls into `bine`.

---

## 2. Core Components of `bine-ps4`

| Component | Location (monorepo → `bine-ps4`) | Responsibility |
|---|---|---|
| **Orbis ELF/SELF Loader & Runtime** | `src/` (`probe.c`, `runtime*.c`, `import_names*.inc`) + `third_party/LibAtrac9/` (`MIT`) | Loads `boot.bin` / Orbis modules, resolves NIDs, manages guest virtual memory, threads, mutexes, semaphores, file VFS (`/app0`), savedata, pad, trophies, and audio (ATRAC9) |
| **PS4 System HLE** | `gpu/platform/` (`kernel/`, `videoout/`, `avplayer/`, `gnm/`, `interrupts.*`, `f16c_emulation.*`, `sse4a_emulation.*`) | High-level implementation (HLE) and translation of `libSce*` subsystems, display flip queues, video playback, and ISA extensions (`f16c`, `sse4a`) |
| **Custom `libGnm` (42/42)** | `gpu/gnm_lib/` | Signature matching (`bbport_gnm_signatures.inc`, `bbport_gnm_variants.inc`) covering the 42 draw-path `libGnm` functions, object/descriptor registry (`T#`/`V#`/`S#`), and shadow/ready tracking |
| **PM4 Command Processor & Zero-CP** | `gpu/cp/` | Decodes AMD PM4 Type-3 command buffers (DCB/CCB), tracks `Gcn::Regs`, and executes `ZeroCp` direct submission plans (`zero_cp_records.*`, `zero_cp_assembler.*`) with automatic PM4 fallback |
| **GCN Shader Frontend (V2)** | `gpu/platforms/ps4/shader/v2/` (`decode/`, `ir/`, `mem/`, `plan/`, `spirv/`), `gpu/platforms/ps4/shader/abi_v2/`, `gpu/gcn/` | Table-driven GCN ISA decoder, memory/export lowering, SRT (`1`/`2`-level) & `V#`/`T#`/`S#` tracer, `V2Ready` flat-table emitter, and startup GPL scanner feeding `bine_shader_core` |
| **PS4 Game Profiles & Patches** | `gpu/games/`, `games/`, `profiles/`, `patches/` | Game-specific memory hooks, frame-rate/effect fixes, and XML/TOML patches (Bloodborne, inFAMOUS Second Son) |

---

## 3. Frame Lifecycle: D1 / R2 / Zero-CP Direct Vulkan Pipeline

PS4 games record GPU commands into **Draw Command Buffers (DCB)** via statically linked `libGnm` functions (or inline PM4 writes). `bine-ps4` and `bine` execute frames through a direct worker-recorded pipeline backed by automatic PM4 fallback:

```mermaid
flowchart TB
    G["PS4 Guest Thread (GXWorker / JobWorker)"] -->|"1. 4.4 ns libGnm hooks\nR2 Shadow Regs (GnmHleDirectState)"| REC["D1 Span Recorder + Zero-CP Records\n(Secondary VkCommandBuffer + 32 B DcbNonDrawRecord)"]
    REC -->|"2. SubmitGfx"| ASM["Zero-CP Assembler (AssembleSubmissionPlan)\n+ O(delta) MirrorSummary"]

    ASM -->|"3a. Covered() == true"| ZCP["CommandProcessor::RunZeroCpPlan\nPREDISPATCH + V2Ready::PreparePass + keep_open"]
    ASM -->|"3b. UncoveredReason != None\nor R2 gap fallback"| PM4["Automatic PM4 Fallback\nLazy SubmittedCopy -> CommandProcessor::RunGraphicsImpl"]

    ZCP --> Q["Vulkan Primary Queue & Present\n(FSR 3 / FSR 4 / FG / Overlay)"]
    PM4 --> Q
```

### Key Pipeline Mechanisms

1. **D1 Direct Executor (`BB_GAME_VK_DIRECT=1`) & R2 Direct Hooks (`BB_GAME_VK_DIRECT_HOOK_DIRECT=1`):**
   - Records Vulkan secondary `VkCommandBuffer` spans on the game's worker threads (`GXWorker:#`) ahead of `SubmitGfx`, using `PublishedPipeline`, `PipeMemo`, `ResCache`, `DrawCache`, and `MultiDraw` (`gpu/render/multi_draw.cpp`).
   - **R2** (`gpu/render/game_vk_hook_direct.cpp`, `BbGnmHle::GnmHleDirectState`) tracks `Gcn::Regs` and user-data SGPRs directly from `libGnm` hook arguments without re-walking PM4 (`walk_to`), guarded by `HookDirectAutoFallbackEnabled` / `TriggerHookDirectAutoFallback` on invalid packet headers or >50% unhooked PM4 gaps.
2. **Zero-CP Submission Assembly (`BB_ZERO_CP_ASSEMBLER=1` / `BB_ZERO_CP=1`):**
   - Non-draw `libGnm` calls append 32-byte POD `DcbNonDrawRecord` and `CcbHookRecord` entries (`gpu/cp/zero_cp_records.h`). At `SubmitGfx`, `AssembleSubmissionPlan` (`gpu/cp/zero_cp_assembler.cpp`) merges D1 spans and records with `ZeroCpInFlightTracker` label tracking, skips `SubmittedCopy` `memcpy` and full-DCB Stage A scans via O(delta) `MirrorSummary`, and executes directly in `CommandProcessor::RunZeroCpPlan`.
   - Any submission failing `pending_plan->Covered()` (`UncoveredReason`: `RolloverHazard`, `RepairedBuffer`, `CondExec`, `PredicationActive`, `IndirectBuffer`, `InvalidPm4`, `QueueFull`, etc.) lazily materializes `SubmittedCopy` and falls back to `CommandProcessor::RunGraphicsImpl` (`=dry_run` verifies bit-exact equivalence).
3. **`PREDISPATCH`, `keep_open` & `V2Ready` Flat Tables:**
   - Shaders read `V#`/`T#`/`S#` descriptors and flat user-data from a 1024-byte `ReadyGpuDrawRow` (`gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`) via 64-bit Buffer Device Address (BDA) and `HostPrep v2` (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`).
   - `BB_GAME_VK_DIRECT_PREDISPATCH=1` (`BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT=1`) dispatches GPU flat-prep waves before opening the render pass; `V2Ready::PreparePass` (`gpu/render/v2_ready.cpp`) synchronizes active targets, Set 2 BDA page tables, `T#`/`S#` GPU hash tables, and layout/DCC barriers; `keep_open` (`CanAppendPreRecordedSecondaries` in `gpu/render/scheduler.h`) coalesces consecutive span batches inside a single dynamic rendering pass.
4. **Coherence & Guest Memory:**
   - `bine-ps4` tracks guest `Onion`/`Garlic` memory writes via 1-byte-per-4KiB `trap_reasons`, lock-free `BineGpuChunkEpochSharedState` epochs, and `bb_gpu_pre_write_range` (`BB_LIBC_PREWRITE_TRAP=1`) batch unprotection in guest `memcpy`/`memset`/`memmove`.

---

## Status (December 2026) and Capabilities

The 3-repository C99 ABI split (`bine-sdk` / `bine` / `bine-ps4`), V2-only GCN shader translator, Fossilize-style GPL precompiler, and D1 + R2 + Zero-CP direct Vulkan pipeline are operational with automatic per-submission PM4 fallback:

### Key December 2026 Capabilities

- **Fossilize-Style GPL Precompilation & Low-RSS Warm Start:** Full `VK_EXT_graphics_pipeline_library` precompilation (`BB_SHADER_PRECOMPILE_GPL=1` default; exposed in launcher UI as `shader_precompile_gpl`: `sync` / `async` / `auto` / `off`) with warm-and-destroy driver cache (`BB_GPL_FOSSILIZE_CACHE=1`), read-only `mmap` + compact offset index for `gpl_spirv_cache.bin` (`BB_GPL_SPIRV_MMAP=1`), semantic-ID interpolant locations (`BB_V2_SEMANTIC_LOCATIONS=1`), unified single/multistage FS (`BB_V2_READY_UNIFIED_FS_MULTISTAGE=1`), and non-Ready GPL (`BB_GPL_NON_READY=1`). Warm startup loads the shader index in ~0.4 s, keeps ~3.5 GB RSS in 3D, and achieves **0** steady-state compiles.
- **Live Upscaler Preset Switching:** Switch between `FSR 4`, `FSR 3.1`, `FSR 1`, `DLSS` (on RTX), and `TAA` at runtime without restarts, flashes, or FPS drops.
- **Verified NVIDIA Limits Compatibility:** Validated with `BB_EMULATE_NV_LIMITS=turing` (Turing and later) and `=1` (Pascal), 32-lane subgroups, and manual interpolation fallback.

| Platform & Configuration | Title & Scene | Verified Throughput | Cold → Warm GPL Startup | Key Notes |
|---|---|---|---|---|
| **Desktop PC**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Native `2560×1080`, **LTO** | ***Bloodborne*** | **86.4–87.9 FPS**<br>(`1% low`: **65.9 FPS**) | **~0.4 s** warm shader index | **93.1% D1** coverage; **0** shader/pipeline compilations in steady state; ~3.5 GB RSS in 3D |
| **Desktop PC**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Native `2560×1080`, **LTO** | ***inFAMOUS: Second Son***<br>(Bridge, **12.3k draws**) | Launches & renders cleanly | **+73 s → +26 s** (~2.8× faster) | `PA_CL_UCP_0` compile storm resolved via `BB_V2_DYNAMIC_USER_CLIP_PLANES=1`; clean 8/8 burst frames |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO → LTO+PGO** | ***Bloodborne*** | **40.7 FPS** (LTO) → **42.8 FPS**<br>(peak **43.0 FPS**, LTO+PGO) | Cached GPL warm start | **91.7 µs/draw** (**−37.4% CPU/draw** with LTO+PGO) |
| **Steam Deck**<br>`1280×800`, **FSR 3** | ***inFAMOUS: Second Son***<br>(Bridge, **12.3k draws**) | **5.2 FPS** (pre-UCP fix baseline) | Cached GPL warm start | Clean image and full HUD; **0** GPU faults or resets |

**Next engineering priorities** (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SHADER_TRANSLATOR_V2.md](docs/SHADER_TRANSLATOR_V2.md)):
1. Extend D1 / Zero-CP direct execution to high-frequency compute dispatches and `DrawIndexIndirect`, and synchronize R2 gap walks on mixed inline-PM4 workloads.
2. Lower remaining `plan_dynamic` cases and divergent vertex-shader `sampler:vgpr` indexing via Set 1/Set 2 bindless arrays.

---

## 4. Integration with `bine` via `bine-sdk`

`bine-ps4` compiles as a shared library (`libbine_ps4.so` / `bine_ps4.dll`) that `#include`s **only** the 14 pure C99 headers from `bine-sdk` (`ccb63cf`, `0BSD`), with strict linker version-script symbol isolation on both sides:

- **`libbine_ps4.so` (`cmake/bine_ps4.map`, 4 exported C symbols, zero `_Z*` symbols):**
  - `BineFrontendGetModule` (`include/bine/frontend.h`, `gpu/platform/ps4_frontend_module.cpp`) — returns `BineFrontendModule` (guest memory ops, ELF/SELF boot, code hooks, frame callbacks).
  - `bine_dev_register_module`, `bine_dev_register_export`, `bine_dev_log_stub` (`include/bine/dev_module.h`, `src/runtime_dev_module.c`) — external HLE developer module registration (`BB_DEV_MODULES`).
- **`libbine_core.so` (`cmake/bine_core.map` in `bine`, 15 exported C symbols, zero `_Z*` symbols):**
  - **4 GPU C99 ABI tables:** `bine_gpu_vulkan_get_api` (`include/bine/gpu_vulkan_abi.h`), `bine_gpu_resources_get_api` (`include/bine/gpu_resources_abi.h`), `bine_gpu_upscale_get_api` (`include/bine/gpu_upscale_abi.h`), and `bine_gpu_render_get_api` (`include/bine/gpu_render_abi.h`).
  - **Shader Translator Core C99 ABI:** `bine_shader_core_get_api` (`include/bine/shader_frontend_abi.h`, paired with `BineShaderFrontendGetVtable` and `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h`).
  - **Host Registration & Standalone Core Wiring:** `bine_core_host_register_guest_memory`, `bine_core_host_register_mod_host`, `bine_core_host_register_game_hints`, `bine_core_host_register_runtime_services`, `bine_core_host_ensure_standalone_core_api` (bridged with `BineGetGpuHostApi` in `gpu/shim/bine_core_api_populate.cpp`).
  - **5 VMA C API Functions:** `vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation` operating on `BineGpuVmaAllocator`.
- **Zero Internal Coupling:** `bine-ps4` never `#include`s internal C++ headers of `bine` (`LGPL-3.0-or-later`) and enforces `PT_TLS < 0x19000` (100 KiB), preserving strict `GPL-3.0-or-later` / `LGPL-3.0-or-later` boundary independence across the `0BSD` C99 ABI.

---

## 5. Building

`bine-ps4` builds from the root `CMakeLists.txt` (or `./build.sh` wrapper).

- **Full engine (`libbine_ps4.so` + `libbbgpu.so` + `bb-probe`):** requires `bine-sdk` and an installed `BineCore` prefix from `bine`:
  ```bash
  cmake -S . -B out/build -G Ninja \
      -DBINE_SDK_DIR=/path/to/bine-sdk \
      -DBINE_CORE_DIR=/path/to/bine-install
  cmake --build out/build
  # or: BINE_SDK_DIR=/path/to/bine-sdk BINE_CORE_DIR=/path/to/bine-install ./build.sh
  ```
- **Frontend library only (`libbine_ps4.so`, no `BineCore` required):**
  ```bash
  cmake -S . -B out/build -G Ninja \
      -DBINE_SDK_DIR=/path/to/bine-sdk \
      -DBINE_PS4_BUILD_FULL_ENGINE=OFF
  cmake --build out/build
  # or: BINE_SDK_DIR=/path/to/bine-sdk BINE_PS4_BUILD_FULL_ENGINE=OFF ./build.sh
  ```

---

## 6. Contributors & AI Attribution

| Contributor | Role |
|---|---|
| [@deadinside28](https://github.com/deadinside28) | Project author & maintainer |
| [@claude](https://github.com/claude) (`Claude Opus 5.5 / Sonnet 5.5`) | Architecture, GCN/libGnm analysis, audits, code review |
| [Gemini 4](https://github.com/apps/gemini-code-assist) (`gemini-code-assist[bot]`) | Orchestration, `libGnm`/CP optimizations, verification |
| [DeepSeek](https://github.com/deepseek-ai) | Implementation and testing |
| [OpenAI Codex](https://github.com/apps/chatgpt-codex-connector) (`chatgpt-codex-connector[bot]`) | Implementation and tooling |

### Community & `bbport` Contributors

`bine-ps4` builds upon fixes and research contributed across `bbport` PRs and community forks by [@AndiMajore](https://github.com/AndiMajore), [@whp199](https://github.com/whp199), [@unTanana](https://github.com/unTanana), [@SrShadowy](https://github.com/SrShadowy), [@ayozetr](https://github.com/ayozetr), [@msisovic](https://github.com/msisovic), [@Supermedo](https://github.com/Supermedo), [@Awakenchan](https://github.com/Awakenchan), [@guutol](https://github.com/guutol), [@SaeedShow](https://github.com/SaeedShow), [@Bainianzzz](https://github.com/Bainianzzz), [@ArenaMMORPG](https://github.com/ArenaMMORPG), [@IgorWarzocha](https://github.com/IgorWarzocha), [@AyrtonSanabio](https://github.com/AyrtonSanabio), [@wheat32](https://github.com/wheat32), [@Teefpyre](https://github.com/Teefpyre), [@nick24051998](https://github.com/nick24051998), [@PabloVSouza](https://github.com/PabloVSouza), [@godlyfast](https://github.com/godlyfast), [@GoncaloLobo0](https://github.com/GoncaloLobo0), `ethan`, `Carlos Eduardo Pérez Villanueva`, and `Tobias Winkler`.

Full attribution table: [AUTHORS.md](AUTHORS.md).

---

## 7. License

`bine-ps4` is distributed under the GNU General Public License, version 3 or (at your option)
any later version (**GPL-3.0-or-later**), with additional terms under GPLv3 section 7 in
[ADDITIONAL_TERMS.md](ADDITIONAL_TERMS.md). The full license text is in [LICENSE](LICENSE).

Individual files keep the SPDX license identifier in their header. `GPL-2.0-or-later` files are
compatible with GPLv3; `MPL-2.0` files remain under MPL-2.0 and are combined into this
GPL-3.0-or-later distribution under section 3.3 of MPL-2.0. Third-party components keep their
own licenses; see [NOTICE](NOTICE).

---

## Community

- **Discord:** https://discord.gg/hgdauHFrM

## Support the Project

If you would like to support ongoing development of `bine` and `bine-ps4`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
