# `bine-ps4` Architecture

> **Russian version:** [README.ru.md](README.ru.md)

## 1. Role & Scope

`bine-ps4` (`GPL-3.0-or-later`) encapsulates all PlayStation 4-specific functionality of the `bine` meta-engine. It runs guest x86-64 PS4 executables (`eboot.bin` / Orbis ELF/SELF) natively on the host CPU and translates PS4 system calls, `libGnm` graphics commands, and GCN shaders into platform-neutral calls into `bine` via the `bine-sdk` C ABI.

---

## 2. Core Components of `bine-ps4`

| Component | Location (monorepo → `bine-ps4`) | Responsibility |
|---|---|---|
| **Orbis ELF/SELF Loader & Runtime** | `src/` (`probe.c`, `runtime*.c`, `import_names*.inc`) + `third_party/LibAtrac9/` (`MIT`) | Loads `boot.bin` / Orbis modules, resolves NIDs, manages guest virtual memory, threads, mutexes, semaphores, file VFS (`/app0`), savedata, pad, trophies, and audio (ATRAC9) |
| **PS4 System HLE** | `gpu/platform/` (`kernel/`, `videoout/`, `avplayer/`, `gnm/`, `interrupts.*`, `f16c_emulation.*`, `sse4a_emulation.*`) | High-level emulation of `libSce*` subsystems, display flip queues, video playback, and ISA extensions (`f16c`, `sse4a`) |
| **Custom `libGnm` (42/42)** | `gpu/gnm_lib/` | Signature matching (`bbport_gnm_signatures.inc`, `bbport_gnm_variants.inc`) covering the 42 draw-path `libGnm` functions, object/descriptor registry (`T#`/`V#`/`S#`), and shadow/ready tracking |
| **PM4 Command Processor** | `gpu/cp/` | Decodes AMD PM4 Type-3 command buffers (DCB/CCB), tracks `Gcn::Regs`, handles `IndirectBuffer`, `CondExec`, `EventWrite`, `DmaData`, and dispatches to the `bine` rasterizer |
| **GCN Shader Frontend** | `gpu/platforms/ps4/shader/v2/{decode,mem,plan}/`, `gpu/platforms/ps4/shader/abi_v2/`, `gpu/gcn/` | Table-driven GCN ISA decoder, memory/export lowering, SRT (`1`/`2`-level) & `V#`/`T#`/`S#` tracer, and `Ready` flat-table plan builder feeding the `bine` IR core |
| **PS4 Game Profiles & Patches** | `gpu/games/`, `games/`, `profiles/`, `patches/` | Game-specific memory hooks, frame-rate/effect fixes, and XML/TOML patches (Bloodborne, inFAMOUS Second Son) |

---

## 3. Frame Lifecycle: Stage A/B → D1 / Ready / HostPrep v2

PS4 games record GPU commands into **Draw Command Buffers (DCB)** via statically linked `libGnm` functions (or inline PM4 writes). `bine-ps4` and `bine` process each frame through a dual-path pipeline:

```mermaid
flowchart TB
    G["PS4 Guest Thread (GXWorker / JobWorker)"] -->|"1. libGnm hooks / PM4 writes"| DCB["Guest DCB Memory"]
    DCB -->|"2. D1 Recorder (WalkTo / Direct)"| SP["Span Recording\n(Secondary VkCommandBuffer + Delta)"]
    G -->|"3. SubmitGfx (DCB range)"| CP["PM4 Command Processor (bb:GpuComm)"]

    SP -->|"4a. D1 Fast Path (BB: ~96-97%, inFAMOUS: ~91%)"| EXEC["TryExecuteSpan + Ready Flat Tables\n(HostPrep v2 / ready_flat_prep.comp)"]
    CP -->|"4b. Fallback (<4% BB, ~9% inFAMOUS)"| STAB["Stage A / Stage B Inline Path\n(PM4 Decode -> Vulkan Record)"]

    EXEC --> Q["Vulkan Primary Queue & Present\n(Upscaler / FG / Overlay)"]
    STAB --> Q
```

### Key Pipeline Mechanisms

1. **D1 Direct Executor (`BB_GAME_VK_DIRECT=1`):**
   - Records Vulkan `SecondaryCommandBuffer` spans on the game's worker threads (`GXWorker:#`) ahead of `SubmitGfx`, using template seeding (`PublishedPipeline::snapshot`) to resolve cross-DCB inherited render state.
   - Zero-A/B optimizations (`STATICS_EXT`, `WITNESS_EXT`, `DEPTH_ONLY_FMT`, `g04-62` pass-merge, `C04` `DYN_DIFF`, `C01bc` `DrawCacheOpt`) push Bloodborne D1 coverage (`no_ab`) from `~95.7%` toward **`96.9%+`** (target **`≥99%`** to retire hot Stage A/B).
2. **`Ready` Flat Tables & `HostPrep v2`:**
   - Instead of rebinding descriptor sets per draw, shaders read `V#`/`T#`/`S#` descriptors and flat user-data from a 1024-byte `ReadyGpuDrawRow` (`ready_gpu_prep.h`) via Buffer Device Address (BDA).
   - `HostPrep` fills rows directly on the CPU when all descriptors are published; `HostPrep v2` (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`) isolates 16-slot chunks on snapshot/epoch boundaries and handles `ordinal >= 8` on the host, cutting GPU `ready_flat_prep.comp` work by **52%–83%**.
3. **Coherence & Guest Memory:**
   - `bine-ps4` tracks guest `Onion`/`Garlic` memory writes via write-traps and chunk epochs (`BineGuestMemoryOps`), ensuring GPU buffers and textures stay coherent when the game aliases render targets as textures or updates vertex/constant rings.

---

## Status (2026-11-29) and next steps

**Frame path today (Bloodborne, default `BB_V2_READY=full BB_GAME_VK_DIRECT=1`, "D1"):** a libGnm
draw call is recorded by our hook straight into a Vulkan secondary command buffer ("span") on the
game's own thread (libGnm still writes its PM4). The command-processor thread `bb:GpuComm` (old
stage A) still walks the whole PM4 stream: it executes spans into the primary command buffer and
does everything else itself — dispatches, CE, events, labels, waits, DMA, draws that missed a span,
submits. ~95 % of draws are recorded on game threads; stage B is gone.

**Measured CPU budget, Steam Deck, Bloodborne reference scene, D1 (~36.5 FPS, GPU ~1005 MHz):**

| Thread(s) | CPU ms / frame | cores |
|---|---:|---:|
| GXWorker ×5 (our hooks + draw recording) | 50.9 | 1.7 |
| bb:GpuComm (command processor) | 24.6 | 0.83 |
| game main thread | 21.0 | 0.7 |
| GXRenderThread | 9.2 | 0.3 |
| bb:VkRecorder (submit) | 5.8 | 0.2 |
| rest of the game | ~12 | 0.4 |
| **total** | **126.5** | **4.2 of 4C/8T** |

The Deck is CPU-full at ~15 W, so the GPU stays at ~1000 MHz. Draw recording costs ~24 µs/draw
(36.6 ms/frame); re-walking the PM4 around it ~13 ms/frame.

**Next: drop the command-processor thread** — libGnm hooks drive Vulkan, PM4 only as automatic
fallback and verifier, total CPU must go down (moving work to game threads gains nothing on a full
Deck). Steps: (1) finish `BB_GAME_VK_DIRECT_HOOK_DIRECT` (≥ 99.9 % hook coverage, no draws falling
off spans); (2) non-draw records on game threads, shadow-verified; (3) submit-hook assembler dry
run; (4) CP skips fully covered submissions; (5) cheaper draw recording and span joining; (6) PGO,
Deck run, port to bbport. Every step behind a `BB_*` flag, verify 0, frames inspected, A/B pairs,
game-agnostic code; Bloodborne is the only test game until the bine release. Details:
[docs/ZERO_CP_PLAN.md](docs/ZERO_CP_PLAN.md).

---

## 4. Integration with `bine` via `bine-sdk`

`bine-ps4` is compiled as a shared library (`libbine_ps4.so` / `bine_ps4.dll`) that **only** includes C99 headers from `bine-sdk`:

- **Entry Point (`include/bine/frontend.h`):** Exports `BineFrontendGetModule`, returning a `BineFrontendModule` table (guest memory operations, ELF/SELF boot, `install_guest_code_hook`, frame/command callbacks).
- **Core Services (`BineCoreApi`):** `bine` passes logging, environment variable lookup (`bb_env`), trophy toast notifications, game hints (`BineGameHints`), and rasterizer/buffer/texture command sinks (`ICoreCommandSink`) into `bine-ps4`.
- **Zero Internal Coupling:** `bine-ps4` never `#include`s internal C++ headers of `bine` (`LGPL-3.0-or-later`), preserving strict `GPL-3.0-or-later` / `LGPL-3.0-or-later` boundary independence across the `0BSD` C ABI.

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

## Support the Project

If you would like to support ongoing development of `bine` and `bine-ps4`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
