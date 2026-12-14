# Shader Translator V2 (`GCN → V2 IR → SPIR-V`)

> **Russian version:** [SHADER_TRANSLATOR_V2.ru.md](SHADER_TRANSLATOR_V2.ru.md) | **Related docs:** [ARCHITECTURE.md](ARCHITECTURE.md) · [ZERO_CP_PLAN.md](ZERO_CP_PLAN.md) · [GAMES_INFAMOUS.md](GAMES_INFAMOUS.md)

Shader Translator V2 is the **sole shader translator** in `bine-ps4` (the legacy V1 translator has been completely removed). It translates PlayStation 4 GFX7 (AMD Sea Islands / Bonaire-class GCN) binaries into Vulkan SPIR-V 1.3 modules. Across *inFAMOUS: Second Son* (`10,374` scanned programs) and *Bloodborne*, V2 compiles **100% valid SPIR-V** at both `subgroup_size = 64` (Wave64) and `subgroup_size = 32` (Wave32 / split-wave) with **`0` `spirv-val` errors**.

---

## 1. Frontend vs. Neutral Core Split

To keep the platform-neutral compiler (`bine`, `LGPL-3.0-or-later`) reusable across non-GCN frontends while keeping PS4 ISA/ABI specifics isolated in `bine-ps4` (`GPL-3.0-or-later`), V2 is split across `include/bine/shader_frontend_abi.h` (`bine-sdk`, `0BSD`):

```mermaid
flowchart LR
    subgraph PS4["bine-ps4 (GPL-3.0-or-later)"]
        GCN["gpu/gcn/ (20 files)\nGFX7 ISA tables, sharps,\nGcn::Regs (0xA000+)"]
        FE["gpu/platforms/ps4/shader/v2/ (88 files)\ndecode/ · ir/ · mem/ · plan/ · spirv/\nBineShaderFrontendGetVtable"]
        EMIT["Ps4SpirvContext\nps4_spirv_emitter.{h,cpp}\nBineSpirvCustomEmitterVtable"]
        GCN --> FE
        FE --> EMIT
    end

    subgraph ABI["bine-sdk (0BSD)"]
        SABI["include/bine/shader_frontend_abi.h\nBineShaderFrontendVtable\nBineShaderCoreApi\nBineSpirvCustomEmitterVtable"]
    end

    subgraph CORE["bine (LGPL-3.0-or-later)"]
        SC["gpu/shader/ (86 C/C++ files)\ncore/ · v2/cfg/ · v2/ir/\nv2/plan/ · v2/spirv/ · v2/inject*\nbine_shader_core_get_api"]
    end

    FE <-->|"ps4_core_proxy.h"| SABI
    EMIT <-->|"Custom memory/stage callbacks"| SABI
    SABI <-->|"gpu/shader/core/shader_c_abi.cpp"| SC
```

### Directory Map

| Repository & Path | File Count | Subsystems & Key Files |
|---|---|---|
| **`bine-ps4`**: `gpu/gcn/` | **20 files** (`5 .cpp`, `15 .h`/`.inc`) | GFX7 ISA encodings (`gpu/gcn/isa.h`, `gpu/gcn/isa_table.inc`), hardware context/SH/UC registers (`gpu/gcn/regs.h`, `gpu/gcn/regs_gfx7.inc`), `T#`/`V#`/`S#` descriptors (`gpu/gcn/sharps.h`), surface tiling & formats (`gpu/gcn/tiling.cpp`, `gpu/gcn/formats.cpp`). |
| **`bine-ps4`**: `gpu/platforms/ps4/shader/v2/` | **88 files** (`62 .cpp`, `26 .h`) | `decode/` (34 files: table-driven GCN ISA decoder & `gcn_register_model.h`), `ir/` (14 files: GCN-to-SSA lowering), `mem/` (10 files: buffer/image/shared/export decoding), `plan/` (11 files: 1/2-level SRT `Tracer`, buffer formats, `RequiresWave64`), `spirv/` (14 files: `Ps4SpirvContext` & `V2Ready` BDA/bindless lowering), plus `gpu/platforms/ps4/shader/v2/pipeline.cpp`, `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h`, and `gpu/platforms/ps4/shader/v2/slice.cpp`. |
| **`bine-ps4`**: `gpu/platforms/ps4/shader/abi_v2/` | **7 files** (`1 .cpp`, `6 .h`) | `V2Ready` & bindless ABI layouts: `gpu/platforms/ps4/shader/abi_v2/bindless.h`, `gpu/platforms/ps4/shader/abi_v2/ready.h`, `gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`, `gpu/platforms/ps4/shader/abi_v2/spec_constants.h`. |
| **`bine`**: `gpu/shader/` | **86 C/C++ files** (`49 .cpp`, `37 .h`, + `gpu/shader/v2/ARCHITECTURE.md`) | `core/` (5 files: `gpu/shader/core/shader_c_abi.cpp` implementing `bine_shader_core_get_api`), `v2/cfg/` (22 files: dominators, natural loops, SCC, control-flow structuring, `exec_lift.cpp`, `state_machine.cpp`), `v2/ir/` (29 files: SSA `IrProgram`, `phi.cpp`, `local_predicate.cpp`, `integer_interpolation.cpp`), `v2/plan/` (4 files: `motion_plan.cpp`, `upscale_hints.cpp`), `v2/spirv/` (19 files: Sirit-backed SPIR-V 1.3 builder), plus `gpu/shader/v2/inject.cpp`, `gpu/shader/v2/inject_eval.cpp`, and `gpu/shader/v2/validate.cpp`. |

### C99 Shader ABI Handshake (`include/bine/shader_frontend_abi.h`)

1. **`BineShaderFrontendGetVtable`** (`gpu/platforms/ps4/shader/v2/pipeline.cpp`): Exports a static `BineShaderFrontendVtable` (`"ps4-gcn-v2"`) providing `get_register_model`, `describe_stage`, and `translate_to_ir`.
2. **`bine_shader_core_get_api`** (`gpu/shader/core/shader_c_abi.cpp`): Returns `const BineShaderCoreApi*`, wrapped cleanly in `bine-ps4` by `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h` (`GcnV2::Ps4Abi::CfgState`, `IrProgram`, `SpvBuilderProxy`, `SpvModuleProxy`).
3. **`BineSpirvCustomEmitterVtable`** (`gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.h`, `gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`): Allows the neutral SPIR-V backend (`BineShaderCoreApi::spv_emit`) to delegate PS4-specific `V2Ready` BDA loads, `T#`/`S#` index picks, vertex pulling, GDS counters, tessellation LDS, and MRT export unpacking to `Ps4SpirvContext` without exposing GCN headers to `bine`.

---

## 2. Compilation Pipeline (`GCN → V2 IR → SPIR-V`)

Compilation is split into a **context-free frontend phase** (`GcnV2::AcquireFrontEnd`, cached across draws and persisted via `gpu/platforms/ps4/render/v2_frontend_cache.cpp` when `BB_V2_FRONTEND_CACHE=1`) and a **stage-specialized SPIR-V emission phase** (`GcnV2::Translate` in `gpu/platforms/ps4/shader/v2/pipeline.cpp`):

### Phase A — Context-Free Frontend (`GcnV2::AcquireFrontEnd`)

1. **GCN ISA Decode (`DecodeProgram`, `gpu/platforms/ps4/shader/v2/decode/decode.cpp`)**:
   - Decodes SOP1/SOP2/SOPC/SOPK/SOPP, VOP1/VOP2/VOP3/VOP3P/VOPC, VINTRP,DS, MUBUF/MTBUF, MIMG, SMEM, EXP, SDWA, and DPP encodings, and detects `S_SWAPPC_B64` fetch-shader prologues (`has_fetch_shader`, `fetch_sgpr_base`).
2. **CFG & `EXEC` Structuring (`CfgState`, `gpu/shader/v2/cfg/`)**:
   - `Build` constructs basic blocks from `BuildGcnFlowInsts`; `AnalyzeExec` tracks 64-bit `EXEC` mask save/restore idioms (`S_AND_SAVEEXEC_B64`, `S_OR_B64`, `S_XOR_B64`, `S_CBRANCH_EXECZ`).
   - `ComputeDominators` → `FindLoops` → `Structure` recover structured selection/loop trees; irreducible CFGs fall back cleanly to `gpu/shader/v2/cfg/state_machine.cpp`.
   - Under `BB_V2_STRUCTURED_EXEC=1` and `BB_V2_STRUCTURED_EXEC_LOOP=1`, `LiftExec` (`gpu/shader/v2/cfg/exec_lift.cpp`) lifts scalar `EXEC` mask manipulations directly into structured SPIR-V `OpSelectionMerge` (`if`/`else`), fragment `demote`, and loop-exit branches whenever cross-lane/WQM safety checks pass.
3. **Typed SSA IR Construction (`IrProgram`, `gpu/platforms/ps4/shader/v2/ir/build.cpp` & `gpu/shader/v2/ir/`)**:
   - Uses `BineShaderRegisterModel` (`gpu/platforms/ps4/shader/v2/decode/gcn_register_model.h`) to separate scalar `Uniform` banks (SGPRs, `VCC` mask predicates, `EXEC`, `SCC`, `M0`) from lane-varying `Varying` banks (VGPRs).
   - Runs `InsertPhis` (`gpu/shader/v2/ir/phi.cpp`), `Ir::BuildIr` / `TranslateProgram` (`gpu/platforms/ps4/shader/v2/ir/translate.cpp`), and `EliminateLocalBallots` (`gpu/shader/v2/ir/local_predicate.cpp`) to collapse single-lane ballot-to-predicate round-trips into pure boolean SSA values.
4. **SRT & Sharp Resource Planning (`Plan::BuildPlan`, `gpu/platforms/ps4/shader/v2/plan/build.cpp`)**:
   - `Plan::Tracer` (`gpu/platforms/ps4/shader/v2/plan/trace.cpp`) backward-slices every memory node through SGPR user-data roots (`SPI_SHADER_USER_DATA_*`), **1-level and 2-level Shader Resource Tables (SRT)** (`S_LOAD_DWORDX4` / `S_LOAD_DWORDX8`), and constant offsets to classify `V#`, `T#`, `S#`, inline constants, LDS, and GDS resources (recording `Plan::DynamicReason` such as `DynamicReason::Vgpr` when a descriptor depends on a VGPR).
   - `Plan::RequiresWave64` and `Plan::ComputeWaveScratchBytes` (`gpu/platforms/ps4/shader/v2/plan/wave32.h`, `gpu/platforms/ps4/shader/v2/plan/wave32.cpp`) statically prove whether a shader is lane-independent (eligible for native `subgroup_size = 32` under `BB_V2_AUTO_WAVE32=1`) or requires Wave64 / split-compute LDS scratch.

### Phase B — Stage Specialization & SPIR-V Emission (`GcnV2::Translate`)

1. **Fragment & Upscaler Passes**:
   - `ApplyIntegerInterpolationFix` (`gpu/shader/v2/ir/integer_interpolation.cpp`) scales truncated interpolated fragment inputs by $1 + 2^{-16}$ on GPUs lacking fragment barycentrics.
   - `AnalyzeMotionPlanAbi` (`Plan::AnalyzeMotionPlan`) and `AnalyzeUpscaleAbi` (`Plan::AnalyzeUpscale`, via `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h`) extract camera matrix bindings, jitter registers, and motion-vector export roles for temporal upscalers (FSR 3 / FSR 4 / DLSS).
2. **SPIR-V Code Generation (`spv_emit` + `Ps4SpirvContext` + `inject.cpp`)**:
   - Populates `BineShaderStageInterface` (vertex attributes, barycentrics, `user_clip_plane_mask`, MRT color conversions/specialization constants) and invokes `BineShaderCoreApi::spv_emit` (`gpu/shader/v2/spirv/spirv_generate.cpp`) paired with `Ps4SpirvContext::MakeVtable()`.
   - Optional runtime shader mods (`gpu/shader/v2/inject.cpp`, `gpu/shader/v2/inject_eval.cpp`, `gpu/shader/v2/spirv/spirv_inject.cpp`) evaluate and splice custom DSL expressions into the emitted SPIR-V module.

---

## 3. `V2Ready` Execution & Resource Model

`V2Ready` (`BB_V2_READY=full`, `gpu/render/v2_ready.h`, `gpu/platforms/ps4/shader/abi_v2/ready.h`) eliminates per-draw Vulkan descriptor set allocation and pipeline layout churn. Every `V2Ready` graphics pipeline shares a **single, immutable `VkPipelineLayout`** backed by global bindless arrays (Set 1), global GPU lookup tables (Set 2), a 240-byte push-constant block (`ReadyPushData`), and per-draw BDA flat-argument rows:

```text
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                    V2Ready Shared VkPipelineLayout (Immutable)                       │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Set 1 (BindlessSet = 1, gpu/platforms/ps4/shader/abi_v2/bindless.h)                  │
│   ├─ Bindings 0, 2..17 : 17 typed BindlessImageKind sampled-image arrays             │
│   │                      (Plain2D=4096, Array2D=1024, UInt2D=1024, SInt2D=1024, ...  │
│   │                       up to 9,984 total sampled images across 17 SPIR-V types)   │
│   └─ Binding 1         : BindlessSamplerBinding (up to 1,024 immutable/live VkSampler│
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Set 2 (ReadySet = 2, gpu/platforms/ps4/shader/abi_v2/ready.h)                        │
│   ├─ Binding 0 : 64-bit Guest-VA -> Host-BDA Page Table (u64[], non-cache fallback)  │
│   ├─ Binding 1 : 8-way GPU T# Hash Table (ReadyImageEntry,   12 dwords = 48 B/entry) │
│   ├─ Binding 2 : 8-way GPU S# Hash Table (ReadySamplerEntry,  8 dwords = 32 B/entry) │
│   ├─ Binding 3 : ReadyControlBuffer      (16 dwords = 64 B, miss telemetry/flags)    │
│   └─ Binding 4 : ReadyGpuPrepControlBinding (GPU flat-prep control block)            │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Push Constants: ReadyPushData (240 B <= 256 B Vulkan limit)                          │
│   ├─ +0..63   : vs_ud[16] (raw SPI_SHADER_USER_DATA_VS_0..15)                        │
│   ├─ +64..127 : ps_ud[16] (raw SPI_SHADER_USER_DATA_PS_0..15)                        │
│   ├─ +128..167: viewport {xoffset, yoffset, xscale, yscale}, motion_param,           │
│   │             scene_size, zero_bda_{lo,hi}, table_epoch, table_masks               │
│   ├─ +168..199: image_index[8]   (16 x packed u16: PS 0..7, VS 0..7; 0xFFFF=fallback)│
│   ├─ +200..231: sampler_index[8] (16 x packed u16: PS 0..7, VS 0..7; 0xFFFF=fallback)│
│   └─ +232..239: flat_bda_lo, flat_bda_hi -> 64-bit BDA of per-draw flat row          │
└──────────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼  64-bit PhysicalStorageBuffer (BDA)
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ Per-Draw BDA Row in Stream Ring (ReadyGpuDrawRow = 1,024 B in D1 / HostPrep v2)      │
│   ├─ ReadyFlatArgs (512 B): vs_root_bda[16], ps_root_bda[16],                        │
│   │                         vs_vsharp[8], ps_vsharp[8] (16 B ReadyFlatBufferSlot)    │
│   ├─ ReadyMultiStageFlatArgs (1,664 B when HS/DS/GS active: +3 x 384 B ReadyAuxStage)│
│   ├─ ReadyFlatExtArgs (384 B, BB_V2_READY_NESTED_SRT=1): V# 8..15 + 2-level SRT BDAs │
│   └─ ReadyFlatPullAttr[8] (8 x 32 B = 256 B): pre-resolved V# words + BDA for pull VS│
└──────────────────────────────────────────────────────────────────────────────────────┘
```

### Fast-Path Descriptor Resolution & Branchless Fallbacks

- **`T#` / `S#` Index Hinting (`BB_V2_READY_TSHARP_INDEX=1`)**: When the host CPU (`HostPrep v2`) or GPU prep (`gpu/render/shaders/ready_flat_prep.comp`) pre-resolves a texture or sampler slot, its 16-bit Set 1 bindless index is packed into `image_index` / `sampler_index`. If a slot holds `ReadyNoIndex` (`0xFFFF`), emitted SPIR-V (`gpu/platforms/ps4/shader/v2/spirv/spirv_ready_index.cpp`) probes the 8-way Set 2 GPU hash table (`ReadyImageEntry` / `ReadySamplerEntry`) in shader code without CPU intervention.
- **Branchless Dynamic BDA Fallback (`BB_V2_READY_DYNAMIC_BDA=1`)**: Buffer and SRT loads read directly through the pre-resolved 64-bit device address in `ReadyFlatArgs` when `d1_tag` matches the live `V#` and the offset lies within the verified contiguous span; on any tag mismatch or unmapped span, the shader falls back seamlessly to the Set 2 guest-VA-to-BDA page table (`ReadyZeroBda` guards out-of-bounds reads).

### Multi-Tier Memoization Hierarchy

To drive steady-state draw recording down to sub-microsecond cache hits, V2 layers seven memoization tiers:
1. **`V2FrontEndCache`** (`gpu/platforms/ps4/render/v2_frontend_cache.h`): Caches decoded `CfgState` + `IrProgram` + `Plan` keyed by 64-bit GCN code hash.
2. **`V2MaterialBundleCache`** (`gpu/render/v2_material_memo.h`): Memoizes resolved material descriptor bundles (`T#`/`S#` bindless indices) across repeated material draws.
3. **`pipeline_select_memo.h`** (`gpu/render/pipeline_select_memo.h`): Direct-mapped fast memo mapping `(program hashes, static render state)` to selected `VkPipeline`.
4. **`stage_memo.h`** (`gpu/render/stage_memo.h`): Caches per-stage `VertexStageInfo` / `FragmentStageInfo` / `ComputeInfo` extraction and `stage_state_hash`.
5. **`ready_index_memo.h`** (`gpu/platforms/ps4/resources/ready_index_memo.h`): Heap-backed (`0 B` in `PT_TLS`) memo mapping raw `T#`/`S#` dwords + epoch to Set 1 bindless indices.
6. **`ready_trap_memo.h`** (`gpu/platforms/ps4/render/ready_trap_memo.h`): Deduplicates write-trap armed checks on guest SRT and sharp pages.
7. **D1 Hot Caches (`ResCache`, `PipeMemo`, `DrawCache`)** (`gpu/render/game_vk_caches.h`): Worker-local lock-free caches on `GXWorker` threads that reuse whole `ReadyGpuDrawRow` packets across frames.

---

## 4. Full GPL Precompilation (`VK_EXT_graphics_pipeline_library`, `BB_SHADER_PRECOMPILE_GPL=1`)

`bine-ps4` eliminates in-game shader compilation stutter using `VK_EXT_graphics_pipeline_library` (GPL) combined with recipe-free offline/startup scanning:

### 4.1 Archive & Memory Scanner + Recipe-Free Stage Synthesis

- **`Vulkan::ShaderV2::ShaderScanner`** (`gpu/platforms/ps4/render/shader_scanner.h`, `gpu/platforms/ps4/render/shader_scanner.cpp`): Scans game archives (`.psarc`, `.ttdat`, unpacked `/app0` files via `gpu/platforms/ps4/render/shader_scan.cpp`) at startup across `BB_IMPORT_THREADS` worker threads to discover every embedded `OrbShdr` GCN binary before gameplay begins.
- **Recipe-Free `StageInfo` Synthesis (`gpu/platforms/ps4/render/v2_stage_synth.h`, `gpu/platforms/ps4/render/v2_stage_synth.cpp`)**: Synthesizes canonical `VertexStageInfo`, `FragmentStageInfo`, and `ComputeInfo` directly from `GcnV2::FrontEnd` IR (`VINTRP` attributes, barycentric VGPRs, `S_SWAPPC_B64` vertex fetch groups, Cube/3D `MIMG` dimensions, and 56-dword identity `ABGR_32` MRT specialization constants) without requiring pre-bundled `shader_recipes.bin`.

### 4.2 Persistent Disk Caches (`user/cache/<serial>/`) & Fossilize-Style Warm-and-Destroy

All cache files are invalidated automatically via **`BineGpuGplCacheKey`** (`gpu/render/gpl_cache_key.h`, `include/bine/gpu_render_abi.h`), which hashes the V2 translator fingerprint, driver `pipelineCacheUUID`, vendor/device IDs, subgroup size, and active `V2Ready` ABI flags:

| Disk Cache (`user/cache/<serial>/`) | Manager Implementation | Stored Payload & Purpose |
|---|---|---|
| `gpl_spirv_cache.bin` | `GplSpirvIndexedCache` (`gpu/platforms/ps4/render/gpl_spirv_indexed_cache.cpp`) & `gpu/render/gpl_spirv_cache.cpp` | Precompiled canonical + state-specialized VS/PS/CS SPIR-V modules produced by `ShaderScanner::RunStartupPrecompile`. Opened via read-only `mmap` with a compact offset index (`BB_GPL_SPIRV_MMAP=1` default) for ~0.4 s warm index load and ~3.5 GB 3D RSS. |
| `gpl_driver_warmed.bin` | `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) | Marker written after `WarmPreRasterAndDestroy` / `WarmFragmentShaderAndDestroy` (`BB_GPL_FOSSILIZE_CACHE=1` default) warm all stage libraries into `DriverPcache` and destroy their `VkPipeline` handles. On warm starts, startup skips stage-library creation and builds missing stage libraries on demand. |
| `gpl_semantics.bin` | `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) | Persists semantic-ID interpolant location mappings when `BB_V2_SEMANTIC_LOCATIONS=1`. |
| `gpl_spirv_runtime.bin` | `gpu/render/gpl_spirv_cache.cpp` | Append-only journal of new SPIR-V stage variants encountered at runtime (merged into warm startup loading on subsequent runs). |
| `gpl_states.bin` | `gpu/platforms/ps4/render/gpl_state_cache.cpp` | Observed non-canonical `VertexStageInfo`, `FragmentStageInfo`, `ComputeInfo`, and stage pairing tuples serialized via `gpu/platforms/ps4/render/stage_info_serdes.h`. |
| `gpl_pipelines.bin` | `gpu/render/gpl_pipeline_cache.cpp` (`bine` `gpu/render/gpl_pipeline_cache.cpp`) | Observed 4-part `GplFullPipelineKey` tuples (`VI + PreRaster + FS + FO`) replayed when pre-linking pipelines into the driver `VkPipelineCache`. |

### 4.3 December 2026 SPIR-V & GPL Unification Milestones

To minimize variant explosion, cold-start time, and steady-state RAM, V2 unifies shader variants across several default-on passes:

- **Semantic-ID Interpolant Locations (`BB_V2_SEMANTIC_LOCATIONS=1` default)**: Requires `maxVertexOutputComponents >= 128 && maxFragmentInputComponents >= 128`. Maps PS4 `Param0..Param31` interpolant exports and FS inputs directly to Vulkan `Location = semantic_id` (0..31) instead of compacted/shifted export indices, eliminating the 24× shifted FS precompile variants (persisted in `gpl_semantics.bin`).
- **Unified Single/Multistage FS (`BB_V2_READY_UNIFIED_FS_MULTISTAGE=1` default)**: Aligns `ReadyGpuMultiDrawRow` (`gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`) field offsets with `ReadyGpuDrawRow` and enables dynamic FS color spec for multistage draws so single-stage and multistage FS share identical SPIR-V and GPL stage libraries.
- **Unified Image Specs (`BB_V2_UNIFIED_IMAGE_SPECS=1` default)**: Omits runtime `single_mip` (`BB_V2_GATHER_OPT`) specialization from v2/Ready image stage state hashes so 1 program serves all mip-level counts with 1 SPIR-V.
- **Dynamic FS Color Spec (`BB_GPL_FS_DYNAMIC_SPEC=1` default)**: Replaces FragmentShader color-export specialization constants (`SpecId 0..55`) in Ready modules with dynamic push-constant / flat-row loads and zero `color_spec_hash` in `GplFragmentShaderKey`.
- **Non-Ready GPL (`BB_GPL_NON_READY=1` default)**: Enables GPL stage libraries and `LinkFast` for non-Ready all-V2 pipelines while preserving static `color_spec` constants on non-Ready FS libraries.
- **Opt-In Motion Variants (`BB_PRECOMPILE_MOTION_VARIANTS=0` default)**: `ShaderScanner` precompiles only `motion_vectors=false` by default; `motion_vectors=true` variants are built on demand or when opted in.

### 4.4 Four-Library GPL Architecture & Opt-In LTO Relinking

`Vulkan::GplManager` (`gpu/render/pipeline_gpl.h`, `gpu/render/pipeline_gpl.cpp`, backed across `include/bine/gpu_render_abi.h` by `bine` `gpu/render/pipeline_gpl.cpp`) partitions every graphics pipeline into the four standard Vulkan GPL libraries:
1. **`VERTEX_INPUT_INTERFACE`** (`GplVertexInputKey`: topology, primitive restart, dynamic vertex input).
2. **`PRE_RASTERIZATION_SHADERS`** (`GplPreRasterKey`: VS/GS/TCS/TES SPIR-V hashes, shared `V2Ready` `VkPipelineLayout`, polygon mode, provoking vertex, clip/clamp flags).
3. **`FRAGMENT_SHADER`** (`GplFragmentShaderKey`: FS SPIR-V hash, MRT specialization constants hash—zeroed under `BB_GPL_FS_DYNAMIC_SPEC=1`—rasterization samples, sample shading).
4. **`FRAGMENT_OUTPUT_INTERFACE`** (`GplFragmentOutputKey`: attachment formats, sample counts, blend state hash).

When a new draw combination appears at runtime:
- **Synchronous Fast Link (`GplManager::LinkFast`)**: Links the 4 pre-built library handles on the spot in **~3–9 µs**, avoiding frame-time stalls.
- **Opt-In Asynchronous Background LTO (`GplManager::LinkOptimized`, `BB_GPL_LTO=0` default)**: `BB_GPL_LTO` defaults to `0` to avoid retaining LTO metadata and high memory overhead in GPL libraries. When opted in (`BB_GPL_LTO=1`), `GplManager` retains `VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT` and dispatches background worker tasks via `gpl_enqueue_lto_task` (`BineGpuRenderApi`) to link optimized monolithic pipelines (`VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT`).

---

## 5. Current Limitations & Entry Points for Contributors

### 5.1 Dynamic User Clip Planes (`PA_CL_UCP_0`..`PA_CL_UCP_5`) — Resolved

- **Resolved (`BB_V2_DYNAMIC_USER_CLIP_PLANES=1` default)**: The six PS4 user clip-plane equations (`PA_CL_UCP_0`..`PA_CL_UCP_5`) are now loaded dynamically from per-draw data (`ReadyGpuDrawRow` / `ReadyGpuMultiDrawRow` `clip_planes`), while the vertex module key retains only the enable mask. This eliminated the *inFAMOUS: Second Son* bridge compile storm. Set `BB_V2_DYNAMIC_USER_CLIP_PLANES=0` only to restore legacy constant-baked behavior.

### 5.2 Reducing Remaining `plan_dynamic` Rejections

- **Problem**: When `Plan::Tracer` (`gpu/platforms/ps4/shader/v2/plan/trace.cpp`) cannot statically bind a memory instruction's sharp descriptor to a scalar root or 1/2-level SRT slot, `GcnV2::Plan::Plan::dynamic` (`gpu/platforms/ps4/shader/v2/plan/plan.h`) marks the resource dynamic, causing `BindablePlan` (`gpu/render/shader_v2.cpp`) to reject standard binding with `reason = "plan_dynamic"`.
- **Solution Path**: Expand `Plan::Tracer` phi/select/loop-invariant scalar constant propagation in `gpu/platforms/ps4/shader/v2/plan/trace.cpp` and route remaining runtime-computed buffer/image descriptors through `V2Ready` Set 2 GPU hash-table (`ReadyImageEntry`) and 64-bit BDA page-table paths.

### 5.3 Lowering Divergent / VGPR-Indexed Samplers in Vertex Shaders (`sampler:vgpr`)

- **Problem**: Certain vertex shaders index an array of `S#` sampler descriptors using a lane-varying VGPR offset. `Plan::Tracer` classifies the sampler origin with `DynamicReason::Vgpr` (`"vgpr"` in `gpu/platforms/ps4/shader/v2/plan/trace.cpp`), leaving `plan_.node_sampler_slots[inst.imm] == Plan::NoSlot`. During SPIR-V preflight, `Ps4SpirvContext::CheckMemorySupported` (`gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`) aborts compilation with `reason = "dynamic_resource"` and `detail = "sampler:vgpr"`.
- **Solution Path**:
  1. Load the 4-dword `S#` (`16 B`) per lane via the Set 2 64-bit BDA page table (`ReadyReadWide`) and probe the Set 2 `ReadySamplerEntry` GPU hash table (`gpu/platforms/ps4/shader/v2/spirv/spirv_ready.cpp`) to obtain each lane's Set 1 `BindlessSamplerBinding` index.
  2. Index Set 1 `BindlessSamplerArray` with `spv::Decoration::NonUniform` (`NonUniformResourceIndex` when `shaderSampledImageArrayNonUniformIndexing` covers vertex stages) or emit a subgroup `OpGroupNonUniformBroadcastFirst` waterfall loop over active lanes.
