# Plan: remove the command-processor thread (bb:GpuComm)

> **Status (December 2026):** The Zero-CP assembler (`BB_ZERO_CP_ASSEMBLER=1`), `HOOK_DIRECT` with automatic gap fallback, `PREDISPATCH`, `keep_open`, and LTO+PGO are now implemented and active. See [ARCHITECTURE.md](ARCHITECTURE.md) for the current pipeline and metrics; this document is preserved as the original design plan and invariants reference.

State of 2026-11-29 (historical baseline). Measurements: Steam Deck, Bloodborne reference save, D1
(`BB_V2_READY=full BB_GAME_VK_DIRECT=1`), LTO build, no PGO. Short version in the README.

## 1. Where the CPU goes today

| Thread(s) | CPU ms / frame | What it does |
|---|---:|---|
| GXWorker ×5 | 50.9 | game render workers; our libGnm hooks, the PM4 re-walk (`walk_to`) and draw recording (`record_draw`) run here |
| bb:GpuComm | 24.6 | command processor: PM4 walk, span execution, dispatches, CE, events, DMA, leftover draws, submits |
| game main thread | 21.0 | game logic |
| GXRenderThread | 9.2 | game render thread (submits) |
| bb:VkRecorder | 5.8 | `vkQueueSubmit` |
| rest of the game | ~12 | physics, audio, characters, streaming |
| **total** | **126.5** | 4.2 busy cores on a 4C/8T, 15 W APU |

Compared with the old path (D1 off): total 144 → 126 ms/frame; the stage B thread (32 ms) is gone,
but GXWorker grew by 33 ms — draw recording moved, it did not vanish.

**Game threads (wall profile):** `record_draw` ~24 µs/draw, 1528 calls/frame = 36.6 ms/frame;
`walk_to` minus `record_draw` (re-parsing the PM4 libGnm has just written) ~13 ms/frame.
Self-time inside `record_draw`: DrawCache lookup 16 %, Vulkan calls 16 %, Ready prep row 10 %,
`vk_record` 9 %, vertex buffers 6 %. Cache hit rates: DrawCache 91 %, ResCache 86 %,
pipeline memo 70 %.

**bb:GpuComm (per frame):** ~2100 PM4 packets through the switch (~4.6 ms own cost),
137 span executions (~40 µs each, ~5.5 ms), 101 `DISPATCH_DIRECT` (~4.5 ms), ~100 draws that
missed a span (~3–4 ms), 28 `WAIT_ON_CE_COUNTER` + 54 `DUMP_CONST_RAM` (~4.5 ms incl.),
~414 `EVENT_WRITE_EOP` (~1 ms), DMA/events/flushes/submits.

Profilers (all default off): `BB_GAME_VK_DIRECT_PROFILE=1 BB_GAME_VK_DIRECT_REPORT=1`
(buckets, per-opcode census, libGnm hook status), `BB_DRAW_STAT_SPANS=1`, thread-CPU windows
(see `docs/ENVIRONMENT.md`). The CPU-clock profile mode inflates costs by ~43 %: use the wall
profile for absolute numbers.

## 2. Target

```
game thread (entry-only libGnm hooks)
  set*/update*         → DCB shadow + delta (HOOK_DIRECT, exists)
  draw*                → Vulkan secondary ("span"), as today
  dispatch*, triggerEvent, writeAtEndOfPipe, waitOnAddress, dmaData,
  waitOnCe/incrementDeCounter, markers
                       → plain records in the DCB's record stream (arguments only, no Vulkan)
  bytes without a hook → targeted gap walk (exists in HOOK_DIRECT)
  IB / CondExec / unknown packet → "DCB not covered"

submit hook (sceGnmSubmit[AndFlip]CommandBuffers)
  every DCB covered? yes → assembler: primary = spans + records in DCB order
                           (CE from the CCB with versioned snapshots, labels written into guest
                           memory + timeline semaphores for CPU waits) → submit thread
                     no  → the whole submission goes to the old CP (automatic)
```

The CP stays as fallback and as verifier (assembler plan vs what the CP executed).

## 3. Steps

Every step: a `BB_*` flag (default 0), verify 0 mismatches, look at the frames, A/B in
interleaved pairs on the Deck plus one run without a fixed GPU clock (W → GPU MHz), total CPU
per frame reported, code game-agnostic. Bloodborne only until the bine release.

1. **Finish HOOK_DIRECT** (`BB_GAME_VK_DIRECT_HOOK_DIRECT`). Today: verify 0 / 15.3 M checks,
   game-thread `walk_to` 5.8 s → 0.55 s per 120 frames, but FPS −3.5 % because
   `DRAW_INDEX_OFFSET_2` draws fall off spans onto the CP (19 → 52 / frame; one cause seen:
   recorded upscaler scale (2,2) vs (1,1) at execution, `gpu/render/rasterizer.cpp:1013`).
   Hook byte coverage is 62–84 %, although Bloodborne writes 100 % of its DCB through out-of-line
   libGnm functions — so the gaps are missing hooks. Done when: coverage ≥ 99.9 %, leftover draws
   ≤ baseline, FPS ≥ baseline, total CPU lower; then default on with D1.
   Also: a gap walk that meets an unknown packet must mark the shadow lost and send the
   submission to the CP (today it breaks silently, `gpu/render/game_vk_hook_direct.cpp:383`).
2. **Non-draw records, shadow mode.** Hooks write POD records (32 B: kind, DCB offset, args;
   variable data such as CE words or DMA lists in a per-chunk arena) sorted by DCB offset, the
   same key as spans. The CP in verify mode compares kinds, arguments and order with what it
   sees in PM4.
3. **Assembler dry run.** In the submit hook build the plan (linear merge of spans and records),
   send nothing, compare with the CP, measure cost. Decide its thread: prefer an existing
   recording thread over a new one (4 cores). If the queue is full, never wait on the game
   thread: give that submission to the CP.
4. **Switch.** The CP skips fully covered submissions. Coverage verdict per *submission*, every
   packet, not only draws (today `cov.all_covered` only counts draws,
   `gpu/render/game_vk_recorder.cpp:1938`). First submissions without CE and without
   GPU-label waits, then the rest (including `ZeroCpInFlightTracker` inter-submission/ASC label
   tracking and all 5 `DrawIndirect*` opcodes). CE: parse the CCB (~4 k words/frame) in the
   assembler and use versioned DumpConstRam snapshots — no CPU waits on the GPU. On covered
   Zero-CP plans (`P2-1`), `SubmitGfx` bypasses `draw_prep_build`, `BbGameAsync::ObserveSubmission`,
   and `BbGnmReady::ObserveSubmission` full-DCB PM4 scans via O(delta) `MirrorSummary` fast-forwarding
   (with non-destructive `IsLibSetReg` ticket capture so any uncovered/new-shader submission runs
   the full Stage A compilation and Ready publication pipeline without starvation).
5. **Cheaper recording.** Resolve the pipeline on program change instead of per draw
   (memo keyed by programs + static version); copy cached 384-byte prep rows on DrawCache hits
   instead of rebuilding them; move remaining static state to dynamic state (depth write,
   stencil masks, depth bias, topology); join spans at record time (occlusion events and
   colour masks as records inside the pass, ≥ 10 draws per secondary).
6. Fresh PGO, Deck without fixed GPU clock (Neon's 26.11 reference with PGO: 47.2 FPS), port to
   bbport.

## 4. Lessons from earlier attempts

| Attempt | Result | Rule |
|---|---|---|
| async PM4 scan on its own thread | verify 0, record 7.1 → 2.0 ms, FPS +0 | the frame chain is serial: moving work without cutting it gains nothing |
| non-Ready draw admission | GpuComm 85 → 57 %, FPS −9.7 % | cause: CPU waits on the CE ring — CE only via versioned snapshots |
| CE host prep | verify 0, but a statue and a shadow vanished | always look at the frames |
| occlusion batching / range skip on the CP | 0 / negative | span joining must happen at record time |
| one-pass fold at submit via exit thunks | slower than the scan | entry-only hooks only (~4–60 ns) |
| memory traps on hooks | 2× slower | no |
| packet-wide lock in the pass pool | hung the Deck GPU | short locks, never wait under a lock |
| HOOK_DIRECT as is (29.11) | game threads cheaper, CP busier | fix leftover draws before turning it on |

## 5. Outside references

- **Cxbx-Reloaded** (Xbox): HLE of the statically linked D3D8 by signatures + push-buffer
  fallback — the same hybrid. Their gap: inline *state* writes never reach the HLE shadow, and
  there is no HLE-vs-LLE verifier. Take: per-submission verdict, one PM4 decoder only (reuse
  `ClassifyPacket`/`Apply*`), unknown → fallback, keep the verifier on.
- **DXVK CS thread**: the app thread only stores command data, one owner thread records Vulkan,
  a submit thread submits; the app thread never waits on the worker. Our deviation: on a full
  queue give the submission to the CP instead of waiting.
- **vkd3d-proton**: per-draw cost tricks for step 5 (lazy state, pipeline resolved on change,
  root constants via buffers, no DGC for us).
- **RPCS3 multithreaded RSX**: offload thread gave +5–10 % and moved the bottleneck — same
  lesson as our async scan.

## 6. Parts that do not depend on the GPU backend

Hook coverage (step 1), the record format and verifier (step 2), the submit-hook assembler and
the fallback verdict (steps 3–4), span-break analysis (step 5). Only "turn a draw into a backend
command buffer" and "execute the assembled plan" are backend-specific (Vulkan here).
