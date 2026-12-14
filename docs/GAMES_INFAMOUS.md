# inFAMOUS Second Son: Status, Bottleneck Audit & Next Steps

> **Russian version:** [GAMES_INFAMOUS.ru.md](GAMES_INFAMOUS.ru.md)

## 1. What Works Today

- **Shader Translator v2:** All **10,374** scanned inFAMOUS Second Son (`CUSA00004`) programs compile to **100% valid SPIR-V** at both `subgroup_size=64` (AMD) and `subgroup_size=32` (NVIDIA) with **`0` `spirv-val` errors**.
- **Dynamic User Clip Planes (`BB_V2_DYNAMIC_USER_CLIP_PLANES=1`):** Eliminated the `PA_CL_UCP_0`..`PA_CL_UCP_5` pipeline compile storm on the bridge scene by loading clip-plane equations dynamically from draw data.
- **D1 `PREDISPATCH` Visual & HUD Fixes:** Bloom/flare overexposure and HUD rendering are fixed under D1 `PREDISPATCH` (`BB_GAME_VK_DIRECT_PREDISPATCH=1`), with clean **8/8** burst frames on the bridge scene and **0** GPU faults/resets.
- **Warm-Start Speedup:** GPL precompilation + `gpl_spirv_cache.bin` delivers a **~2.2–2.8× faster** warm start (`+73 s → +26 s`), further improved by `BB_GPL_FOSSILIZE_CACHE=1` and `BB_GPL_SPIRV_MMAP=1`.
- **Vulkan Validation (PC):** Under `VK_LAYER_KHRONOS_validation`, **`0` VUIDs** are emitted.
- **NVIDIA Turing Emulation:** Runs cleanly under `BB_EMULATE_NV_LIMITS=turing` with **`0` errors** (`0` SPIR-V errors, `0` `DeviceLost` / `STUCK`). *(Note: an earlier Turing comparison observed darker global exposure on the bridge scene vs. AMD, `0.107` vs. `0.287` mean luma, left for a separate shader/tone-map bisection.)*
- **DCC on Color Render Targets (`BB_IMAGE_DCC_RT=1`):** Achieves **100% DCC (`48/48`)** at `960×540` and **`35/43`** at `1280×720`.
- **D1 PC CPU Relief (`NOHOOK_9`):** Running the 9-flag D1 stack without `HOOK_DIRECT` achieves `no_ab = 90.6%–92.9%`, FPS parity (`16.3–17.3` vs. `16.3–17.1` baseline), and cuts `bb:GpuComm` load by **−11.3 to −12.2 pp** (`73.8%–80.2% → 62.5%–68.0%`).
- **Resolution Scaling (720p / 540p patches):** `games/infamous-second-son/patches.xml` supports `1280×720` and `960×540` render targets with `1920×1080` display output.

---

## 2. Bottleneck Audit: Tunnel vs. Bridge

### 2.1. Tunnel Scene (720p Patch, ~3,600 draws/frame, Steam Deck `1600 MHz`)
- **GPU Work (`720p`):** **`20.7 ms/frame`** (GPU ceiling **~48 FPS**; `1280×720` passes `11.21 ms` / 54%, compute `5.39 ms` / 26%).
- **540p Estimate:** `~13–15 ms/frame` GPU work (GPU ceiling **62–77 FPS**), leaving headroom for FSR.
- **Current Bottleneck:** **CPU-bound at 29–30 FPS** (`33 ms` frame time; Stage A `29–31 ms`, Stage B `23–24 ms` on the legacy path).

### 2.2. Bridge Scene (Steam Deck, ~12.3k–13.1k draws + ~920 compute dispatches + 78 submissions/frame)
While the `PA_CL_UCP_0` compile storm, bloom/flare overexposure, and HUD issues are resolved, the bridge scene remains heavily CPU-bound on Steam Deck (pre-UCP-fix baseline **`5.2–6.3 FPS`**; earlier `inf_g05` `BB_V2_READY=full BB_V2_READY_NESTED_SRT=1` breakdown: `8.8–9.9 FPS` at GPU `1040 MHz` / `12.21 W`):
- **CPU Thread Load:**
  - `JobWorker#`: **`102.2%`**
  - `bb:GpuComm`: **`71.2%`** (**`55–73 ms/frame`** CPU time on the GPU command thread)
  - `TOTAL CPU`: **`220.9%`**
- **D1 Coverage & Miss Breakdown (120-frame window, `1,604,676` executed draws = `13,372.3/f`):**
  - `no_ab`: **`90.6%`** (`ab_inline 9.4%` = `151,506` draws).
  - **Inline fallback breakdown:**
    - `exec_other`: **`85,264`**
    - `rec_indirect` (`DrawIndexIndirect`): **`31,080`**
    - `rec_witness`: **`23,083`**
    - `not_recorded`: `8,516`
    - `rec_statics`: `2,527`
    - `span_not_taken`: `639`, `rec_fetch`: `241`
  - **HostPrep:** `marked 102,270`, `skipped 19,749`, `not_hp 11,530`, `fail(pend=100,472, snap=6,550)` (**80.7% fail**).
  - **DrawCache:** `1,414,260` hits, **`167,410` misses** (`key 148,989`, `epoch 10,099`, `tag 4,091`, `indirect 3,921`).
  - **Pass Breaks:** `0x46` (occlusion `ZPASS_DONE`) + `cb_tmask` = **`~10.5k`** per report window; `0x46` alone often transitions into `0x50` (`DMA_DATA` reset-fill) unless `0x50` is also handled.

### 2.3. Why `HOOK_DIRECT` Currently Fails on inFAMOUS
Enabling `BB_GAME_VK_DIRECT_HOOK_DIRECT=1` on inFAMOUS drops `no_ab` from **`91.3% → 12.9%`** (`863,560` `rejects.state`) and FPS on PC from **`17.1 → 2.9 FPS`**. `HookDirectVerify` shows a **`77.45%` byte gap** (`22.55%` covered, `142–175` mismatches) because inFAMOUS uses non-`OnGnmDraw` submission paths, and `WithHookDirectOn` advances `walk_cursor` while `OnGnmCmd` exits early.

---

## 3. Prioritized Next Steps (Core & Contributors)

1. **D1 Direct Compute & `DrawIndexIndirect`:**
   - Eliminate the `~920` compute dispatches/frame and `31k` `rec_indirect` draws/120f from Stage B fallback (`bb:GpuComm`).
2. **Fix `exec_other` (`85k`) & `rec_witness` (`23k`) in D1:**
   - Resolve why `85,264` recorded D1 draws are rejected at `ExecuteGameVkSpan` (`exec_other`) and `23,083` fail witness matching on the bridge.
3. **Fix `HostPrep` `pend` Failures (`100,472` / 80.7% fail) & `DrawCache` Key Misses (`148,989`):**
   - Enable `HostPrep v2` + `DrawCacheOpt` defaults and address remaining `pend` causes on inFAMOUS descriptor rings.
4. **Unify `HOOK_DIRECT` Gap-Fallback:**
   - Support non-`OnGnmDraw` paths in `game_vk_hook_direct.cpp` so `walk_cursor` and `stream.shadow` stay synchronized on `77%+` gap workloads.
5. **Pass Consolidation (`0x46` + `0x50` `DMA_DATA` + `cb_tmask`):**
   - Handle `DMA_DATA` reset-fills after `ZPASS_DONE` (`0x46`) so pass-merge reduces `span_flushes` on the bridge.
6. **Upscaler Integration (540p → FSR 3 / FSR 4 Lite):**
   - inFAMOUS uses its own TAA (`RG16F`/`R16F` velocity) and non-864-byte camera constants; extract camera/jitter matrices or validate game velocity buffers to unlock 540p temporal upscaling.
