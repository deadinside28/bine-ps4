# Engineering Experiments, Proven Wins & Dead-End Lessons

> **Russian version:** [EXPERIMENTS_AND_LESSONS.ru.md](EXPERIMENTS_AND_LESSONS.ru.md)

This document records the measured outcomes of optimization work in `bine` and `bine-ps4`: both the **proven wins** (verified by phase-matched A/B pairs on Steam Deck and PC/VVL) and the **dead ends / rollbacks** with exact numbers and root causes.

---

## 1. Proven Optimizations

All Steam Deck measurements below were taken on Bloodborne (`Cathedral Ward`, `640×400 → 1280×800`, `FSR 4.1.1 Lite`, `BB_V2_READY=full`, `LTO=ON`, `15 W` TDP, AC power) with `DIRECT=verify` (`0` mismatches) and `2×180 s` soak stability checks (`0` `GPU_RESET`).

| Optimization & Flag | Status (Default) | Measured Effect |
|---|---|---|
| **HostPrep v2** (`BB_GAME_VK_DIRECT_HOST_PREP_V2`) | Experimental (`0`) | `cs fefebf9f` (`ready_flat_prep`): **−52%** (`1.12–1.18 → 0.55–0.56 ms/f`; **−83%** `3.56 → 0.60 ms/f` in `STACK_11`). `GPU work`: `27.0 → 24.5 ms` (**−9.4%**). FPS: `36.8 → 39.9–40.0 FPS` (`A/B` medians `32.60 → 39.70 FPS`, `soak 40.00 FPS`). |
| **R2.4 `libGnm` Direct Hooks** (`BB_GAME_VK_DIRECT_HOOK_DIRECT`) | Experimental (`0`*) | On Bloodborne: **`100.00%`** direct draws (`0` mismatches), `TOTAL CPU` **−51.4 pp** (`427.5% → 376.1%`), **−0.45 W** (`14.16 → 13.71 W`), `hook` `27.65 → 6.66 µs/draw`, `walk_to` `27.80 → 0.39 µs/draw`. *Kept `default 0` globally due to inFAMOUS regression (see §2.8).* |
| **C01bc `DrawCache` & `ResCache`** (`BB_GAME_VK_DIRECT_DRAW_CACHE_OPT`) | Experimental (`0`) | `DrawCache` misses **−64.2%** (`75.3% → 91.2%` effective hit rate with `tag_refresh`), `record_draw` **−2.1 µs/draw** (`22.78–23.33 → 20.61–21.15 µs/draw`), `path_b_lookup` **−5×**, `witness` **−8×**. |
| **C04 Incremental Dynamic State** (`BB_GAME_VK_DIRECT_DYN_DIFF`) | Experimental (`0`) | `vk_calls` **−0.20 to −0.25 µs/draw** (`5.18–5.39 → 5.00–5.09 µs/draw`), `0` new VUIDs in VVL. |
| **g04-62 Pass-Merge** (`TMASK_IN_PASS`, `SMASK_IN_PASS`, `OCCLUSION_BATCH`) | Experimental (`0`) | `cb_smask` breaks `720 → 0` (**−100%**), `cb_tmask` breaks `3,480 → 60` (**−98.3%**), `span_flushes` `141.6 → 104.4–115.0/frame` (**−19% to −26%**). |
| **G05 Nested 2-Level SRT + V# `8..15`** (`BB_V2_READY_NESTED_SRT`) | Experimental (`0`) | Unlocked **492** shaders (`280` BB + `212` inFAMOUS) with `>8` V# slots; **20,221** shaders scanned with **`0` `spirv-val` errors**; **+0.54% FPS** (`36.80 → 37.00 FPS` at `1600 MHz`). |
| **G07 FSR 4.1.1 Lite Lean Wrapper** (`BB_FSR4_LEAN`) | Experimental (`0`) | Direct `ENCODE_TO_UI` eliminates `blitImage` + 3 barriers: external wrapper `0.625 → 0.382–0.417 ms` (**−36%**), `RunScaled` `3.915 → 3.683–3.718 ms`, **+1.22% FPS** (`36.90 → 37.35 FPS` median). |
| **R1 Phase 2 & 3 (`exec_lift`)** (`BB_V2_STRUCTURED_EXEC`, `_LOOP`) | Experimental (`0`) | Lifts divergent `if`, `if-else`, early `Demote`, and loops; **20,221** shaders **100% valid** at `sg=64` and `sg=32`; fixed dominance bug (`49–52` BB / `96` inFAMOUS invalid modules → `0`). |
| **Zero-A/B Coverage Flags** (`STATICS_EXT`, `WITNESS_EXT`, `DEPTH_ONLY_FMT`) | Experimental (`0`) | `rec_statics` `3,280 → 474` (**−85.5%**), `rec_witness` `2,285 → 0` (**−100%**), `pipe_fmt_mismatch (all_masked)` `2,173 → 0` (**−100%**); `no_ab` **`95.7% → 96.9%`**. |
| **Native Copy Shader (`BB_COPY_SHADER_NATIVE=1`)** | Proven (`1` faster than HLE `0`) | Executing the game's copy shader natively on GPU (`BB_COPY_SHADER_NATIVE=1`) is faster than CPU-side HLE list reading (`BB_COPY_SHADER_NATIVE=0`). |
| **`HOOK_DIRECT` `stamp_bound_mode`** | Proven (`gpu/render/game_vk_recorder.cpp`) | Using `stamp_bound_mode` (`HookDirectOn() && build.committed_hash == 0`) for indirect/hashed spans fixed `HOOK_DIRECT` + `WITNESS_EXT=1` on partial-coverage workloads (inFAMOUS `no_ab 36.3% → 94.0%`). |
| **Color RT DCC (`BB_IMAGE_DCC_RT=1`)** | Proven on inFAMOUS | Omits storage/feedback-loop/unrestricted mutable flags on color RTs: achieves **100% DCC (`48/48`)** at `960×540` and **`35/43`** at `1280×720` in inFAMOUS Second Son. |

### Latest Steam Deck 15 W Summary (2026-11-26, Bloodborne `640×400 → 1280×800`, 11 optimizations in `default 1`)
- **`LTO` without PGO:** **`44.7 FPS`** (`FPS_MEDIAN6`, `.sum` **`42.60 FPS`**).
- **With fresh `LTO + BB-Deck PGO` (A/B 3 pairs `A B B A A B`):**
  - **Base `FPS_MEDIAN6`:** **`47.2 FPS`** (`.sum` **`46.85 FPS`**, peak **`47.9 FPS`**; **`+5.6%`** / **`+10.0%`** vs no-PGO).
  - **FSR 3.1:** **`46.95 FPS`**.
  - **FSR 4.1.2 `lite_lossy`:** **`41.30 FPS`** median (**`42.9 FPS`** peak).
  - **FSR 4.1.2 `lite_lossy` + FG (`OF=0`):** **`38.30 base / ~76.6 presented FPS`**.
- **PC (`RX 7800 XT`, inFAMOUS, `NOHOOK_9`):** **`0` VUIDs** under `VK_LAYER_KHRONOS_validation`, **`0` errors** under `BB_EMULATE_NV_LIMITS=turing`, and `bb:GpuComm` CPU load dropped by **−11.3 to −12.2 pp** (`73.8%–80.2% → 62.5%–68.0%`).
- **Windows Cross-Compilation (`x86_64-w64-mingw32`):** `bb-probe.exe` builds cleanly with **`0` Linux dependencies**.

---

## 2. Dead Ends, Rollbacks & Engineering Lessons

### 2.1. Multi-Draw Indirect (`MDI` + `DrawID` + `BB_SERIES_CENSUS`)
- **Hypothesis:** Synthetic microbenchmarks (`tools/bench/mdi_bench.cpp`) showed `vkCmdDrawIndexedIndirect` + `gl_DrawID` table could save **`0.24–0.28 µs/draw`** (`~3.3 ms/frame` at `12,300` draws).
- **What Happened in Reality:**
  - On the inFAMOUS Second Son bridge (`12.3–12.4k` draws/frame), `MDI` produced **0 series of length ≥8** (`1,730,138` length-1 series out of `1,744,478`), collapsed the `v2` shader share from **`83% → 14%`**, and **corrupted the frame** (pink bands on water, `tile 0.0815` vs `0.039–0.059` baseline).
  - A dedicated `BB_SERIES_CENSUS` audit revealed why:
    - In **inFAMOUS D1**, **`96.5%`** of same-pipeline pairs break solely due to **`index-buffer` base/offset changes** per draw (`state` yields `1.03` draws/series, only `1.8%` in series ≥8). Moving the index-buffer window into a per-draw row (`+index`) would theoretically unlock **`87.6%`** of draws in series ≥8 (`13.29` draws/series).
    - In **Bloodborne**, pipelines change every `~1.9` draws (`pipe` upper bound = `1.62` draws/series, `5.9%` ≥8, **`0%` ≥32**), and push/descriptors/vertex-binds change on `83%` of pairs.
- **Lesson:** `MDI` is parked. Without per-draw index-window tables (and pipeline-key consolidation in Bloodborne), `DrawID` tables add complexity and regressions with zero real-world gain.

### 2.2. `ROWS_VRAM` (`G01b`, `BB_GAME_VK_DIRECT_ROWS_VRAM`) on UMA Steam Deck
- **Hypothesis:** Moving `me->rows` (`128 MiB`) from `HostCached` GTT to `DeviceLocal` VRAM via `vkCmdCopyBuffer2` staging would save ~`1.5 ms` on 6-MRT G-buffer reads.
- **What Happened:** On Steam Deck (Van Gogh APU), GTT and VRAM share the same physical **UMA LPDDR5** memory. The 6-MRT G-buffer (`11.119 ms` vs `11.107 ms`) saw **`−0.012 ms` (0% difference)**, while `vkCmdCopyBuffer2 + barrier` added **`+0.900 ms/frame`**. Net A/B result: **`0%`** (`37.20 → 36.80`, `36.50 → 36.40`, `36.90 → 37.00 FPS`).
- **Lesson:** Kept `default 0` (may still benefit discrete PCIe PC GPUs). The accompanying removal of redundant `1024 B` `memset` in `prep_row` was verified and kept active by default.

### 2.3. `DCC` (`BB_VK_IMAGE_FORMAT_LIST` + `BB_VK_RT_NO_STORAGE`)
- **Hypothesis:** Enabling `VkImageFormatListCreateInfo` (`G02`) and removing `VK_IMAGE_USAGE_STORAGE_BIT` from color render targets (`G02b`) would allow RADV to enable Delta Color Compression (DCC) on the 6-MRT G-buffer.
- **What Happened:**
  - `RADV_DEBUG=nodcc` vs baseline confirmed DCC was off (`15.30` vs `15.23 Gcyc` on 6-MRT).
  - `BB_VK_IMAGE_FORMAT_LIST=1` alone: `−0.035 ms` on 6-MRT (`−0.28%` FPS, in noise).
  - `BB_VK_RT_NO_STORAGE=1` alone: `−0.009 ms` on 6-MRT (`10.996 → 10.987 ms`).
  - **Combo (`G02 + G02b`) vs `RADV_DEBUG=nodcc`:** **`11.054 ms` vs `11.055 ms` (`−0.001 ms`)**.
- **Lesson:** Stopped at Step 1 (`< 0.3 ms` threshold). On Van Gogh (`has_image_load_dcc_bug=1`), remaining `eAttachmentFeedbackLoopEXT`, `eExtendedUsage`, and 4-format `eMutableFormat` flags prevent DCC—or `640×400` 6-MRT on 8 CUs is ALU/ROP-bound rather than bandwidth-bound.
- **Follow-up E1 (`1024×640` DCC `25.70` vs `nodcc 28.65 FPS`):** Even when DCC is enabled at higher internal resolution (`1024×640`) on Bloodborne, DCC **regressed** performance (`25.70 FPS` with DCC vs. `28.65 FPS` with `RADV_DEBUG=nodcc`). On Bloodborne's 6-MRT G-buffer, DCC metadata/decompression overhead outweighs any bandwidth savings, confirming DCC on Bloodborne G-buffer is not needed (whereas `BB_IMAGE_DCC_RT=1` helps inFAMOUS Second Son at `960×540` / `1280×720`).

### 2.4. Selective `Wave32` on RDNA2 Steam Deck
- **What Happened:** Even after `BB_V2_AUTO_WAVE32_SELECTIVE=1` filtered out 2,640 cheap fragment shaders (keeping only heavy 6-MRT and divergent PS in `Wave32`), `Wave32` on RDNA2 Steam Deck (`1600 MHz`) remained **`−1.36%`** slower (`36.80 → 36.30 FPS`, improved from `−4.1%` non-selective).
- **Lesson:** Kept `default 0` on RDNA2; the `Wave32` path remains valuable for NVIDIA (`subgroup_size=32`).

### 2.5. Aggressive `compute-barriers` (`PRECISE` + `RUN_MERGE`)
- **What Happened:** `BB_COMPUTE_BARRIER_PRECISE` (range-tracked paged bindings) and `BB_COMPUTE_RUN_MERGE` (omitting WAW/WAR barriers across consecutive same-program dispatches) were **rolled back**, leaving only `BB_COMPUTE_BARRIER_STATS`.
  - On the target inFAMOUS scene, **`paged write/read = 0`**: `100%` of barriers on top compute shaders (`8a4ea184` 335/336, `cde8e3d8` 168/168) were real `plain write` and `plain read` (`PagedReadNeedsBarrier`) conflicts with interleaved draws/other dispatches.
  - Both PC runs with behavioral flags hit `STUCK pass render pass` → **`ErrorDeviceLost` (`2/2` vs `0/2` baseline)**.
- **Lesson:** Never elide compute barriers without proving cross-command independence; diagnostics must precede optimization.

### 2.6. `6.3 RANGE_SKIP` (`BB_GAME_VK_DIRECT_RANGE_SKIP`) Standalone
- **What Happened:** `SubmitSpanList` + preamble capture completely eliminated `try_take_span` (`37.56–39.55 ms → 0.00 ms` per 5s), but `FastPackets` only dropped **`−9.5%`** (`86.3 → 82.0–84.4 ms` per 5s, total `~0.48 ms/frame`), because remaining `kPassRanges` (`CB_COLOR*`, `DB_Z_INFO`, `CB_TARGET_MASK`) and inter-span writes dominate. No FPS gain (`35.70 → 34.75–34.95 FPS`); kept `default 0`.

### 2.7. Optical Flow in Frame Generation (`BB_FG_OPTICAL_FLOW`)
- **What Happened:** FSR 3.1 Optical Flow consumed up to **`~44%`** of the Frame Generation budget (`~0.39 ms/frame` on PC 720p→1080p) while still struggling with particles/HUD.
- **Lesson:** Disabled via `BB_FG_OPTICAL_FLOW=0` without visual degradation; future FG relies on direct particle/translucent motion vectors and HUD-less targets.

### 2.8. `HOOK_DIRECT` Regression on inFAMOUS Second Son
- **What Happened:** While `BB_GAME_VK_DIRECT_HOOK_DIRECT=1` achieved `100.00%` direct draws and `−51.4 pp` CPU on Bloodborne, enabling it on inFAMOUS caused `no_ab` to collapse from **`91.3% → 12.9%`** (`863,560` `rejects.state`) and FPS from **`17.1 → 2.9 FPS`**.
- **Root Cause:** `HookDirectVerify` showed **`77.45%` byte gap** (`22.55%` covered, `142–175` mismatches). inFAMOUS does not call the hooked `OnGnmDraw` paths; `WithHookDirectOn` shifted `walk_cursor` while `OnGnmCmd` exited early, desynchronizing `stream.shadow`.
- **Lesson:** `HOOK_DIRECT` must remain `default 0` until a unified fallback handles non-`OnGnmDraw` command paths cleanly.
