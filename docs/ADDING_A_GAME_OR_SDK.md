# Adding a New PS4 Game or SDK Version

> **Russian version:** [ADDING_A_GAME_OR_SDK.ru.md](ADDING_A_GAME_OR_SDK.ru.md)

This guide outlines the workflow for bringing up a new PlayStation 4 title or supporting a new PS4 SDK build in `bine-ps4`.

---

## 1. Matching `libGnm` Signatures (`gnm_find.py` & `gnm_coverage.py`)

PS4 titles statically link `libGnm` into `eboot.bin`. `bine-ps4` locates the 42 draw-path `libGnm` functions at runtime via a masked byte-pattern table (`gpu/gnm_lib/bbport_gnm_signatures.inc` and `gpu/gnm_lib/bbport_gnm_variants.inc`).

1. **Self-test the reference matcher** (must report `42/42`):
   ```bash
   python3 tools/re/gnm_find.py --self-test
   ```
2. **Search a target game by behaviour** (PM4 headers, GCN register offsets, command-buffer store sequences, RIP-relative strings, and call-graph evidence):
   ```bash
   python3 tools/re/gnm_find.py --target <TITLE_ID> --needed tools/re/gnm_needed.txt --out /tmp/target_gnm.inc
   ```
   - Inspect a sample of emitted rows in a disassembler before adding them to `bbport_gnm_variants.inc`.
3. **Check offline coverage** across supported titles:
   ```bash
   python3 tools/re/gnm_coverage.py --needed CUSA03173 CUSA00004
   ```
   - Verify the runtime startup line: `libGnm coverage: SDK 0x..., X of 42 needed functions found (...)`.

---

## 2. Census of Inline / Unhooked PM4 Packets

Not every game emits 100% of its PM4 packets through out-of-line `libGnm` functions (for example, inFAMOUS Second Son writes inline `SET_CONTEXT_REG` packets and has non-relocatable prologs).

- **Measure `libGnm` coverage & `T#`/`V#` registry learning:**
  - Run with `BB_GNM_LIB=1` and `BB_GNM_LIB_REPORT=5` to see how many `T#`/`V#` descriptors are hooked at creation vs. learned at first bind.
  - Run with `BB_GNM_OWN_CENSUS=1` to measure the exact percentage of DCB dwords/packets written via `libGnm` vs. inline writes.
- **Measure D1 coverage and reject reasons:**
  - Run with `BB_GAME_VK_DIRECT=1 BB_GAME_VK_DIRECT_REPORT=1` to inspect `no_ab %`, `Zero-AB inline breakdown` (`rec_statics`, `rec_witness`, `rec_indirect`, `exec_other`), and `HostPrep` fail reasons.

---

## 3. Creating a Game Profile & HLE Stubs

1. **Unresolved `libSce*` Imports:**
   - Run the game and check the log for `Unresolved import: <NID>#...`.
   - Prototype stubs rapidly without rebuilding the core using `bine-sdk` (`include/bine/sdk.h`, `BINE_DECLARE_MODULE`, `BINE_EXPORT_SYSV`, `BINE_STUB_LOG`) and `BB_DEV_MODULES=/path/libfoo.so`.
2. **Game Profile & Knowledge File:**
   - Add PS4-specific memory hooks and workarounds in `gpu/games/` and `games/<game-slug>/` (`game.env`, `patches.xml`).
   - Pass neutral runtime hints (dynamic writers, aspect ratio, replacement/copy shader hashes) to `bine` via `BineCoreApi::set_game_hints`.
   - Put shader aliases and semantic knowledge in TOML profiles so `bine` mod injections and Lua scripts work uniformly.

---

## 4. Validation Checklist (`DIRECT=verify`, `VVL`, `turing`)

Before enabling a new game profile or SDK variant, validate all four gates:

1. **D1 & Ready Bitwise Verification:**
   ```bash
   BB_V2_READY=verify BB_GAME_VK_DIRECT=verify BB_V2_GPU_FLAT_PREP=verify
   ```
   - Require **`0` mismatches** on `Game VK direct verify pipeline`, `Game VK direct rejects: verify`, `Ready T#/S# index`, and `flat_mismatch=0`.
2. **Vulkan Validation Layers (VVL):**
   ```bash
   BB_VK_VALIDATION=1 BB_VK_VALIDATION_SYNC=1
   ```
   - Confirm **`0` new VUIDs** and `0` `SYNC-HAZARD` errors.
3. **NVIDIA Subgroup-32 Emulation (`turing`):**
   ```bash
   BB_EMULATE_NV_LIMITS=turing
   ```
   - Confirm `0` SPIR-V validation errors (`subgroup_size=32` on fragment/compute) and `0` `DeviceLost` / `STUCK`.
4. **Offline Shader Corpus Scan:**
   - Scan captured/extracted shaders with `spirv_check` (`tools/spirv_check.cpp`) at both `BB_SPIRV_SUBGROUP_SIZE=64` and `32` to verify `0` `spirv-val` failures.
