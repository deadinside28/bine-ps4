# Render — module map

This directory turns the guest GPU command stream into Vulkan work. It does not decode PM4
(that is `gpu/cp/`) and does not translate shaders (that is `gpu/shader/`); it selects
pipelines, binds resources, records commands and keeps the fences the guest observes.

The file headers are the authority when they disagree with this page.

## A draw's path

```text
gpu/cp/ (PM4, registers, labels, fences)
  -> Rasterizer::Draw / DrawIndirect          rasterizer.cpp:158, raster_indirect.cpp:74
  -> stage A: pipeline selection, constants, packet into DrawPipe (bb:GpuComm)
                                              raster_pipe.cpp, vk_draw_pipe.h
  -> stage B: DrawRecord applies the packet (bb:DrawRec)             rasterizer.cpp:204
       BindResources / targets / state        raster_bind.cpp, raster_targets.cpp, raster_state.cpp
       v2 binder / motion / tables            v2_bind_*.cpp, v2_table.cpp, v2_set_skip.cpp
  -> Scheduler::Record / Submit                scheduler.cpp
  -> presenter                                 presenter.cpp, present_passes.cpp
```

Direct and indirect draws share `DrawRecord`; `DrawIndirect` only reads the argument buffer and
then calls `DrawIndirectRecord` (`raster_indirect.cpp`), which resolves the indirect base
vertex/instance and enters the same record path. A draw that changes nothing may be dropped by
`IsNoopDraw` (`raster_census.cpp`).

## Stages and ownership

Stage A runs on `bb:GpuComm` and keeps the authoritative register file for the queue. It
selects the pipeline, packs user data and changed register blocks into a `DrawPacket`, and puts
it on the draw-pipe ring. The constant ring (`vk_constant_ring.*`) and the prepared-draw pool are
owned by this stage; a packet stays alive until stage B has consumed it.

Stage B runs on `bb:DrawRec`. It applies the packet to its own register copy, resolves buffer
and image bindings, sets render targets and dynamic state, and records Vulkan commands through
the scheduler. Stage B never compiles shaders and never waits for the game's CPU unless a
register read requires it.

`BB_DRAW_PIPE` (default on) selects the two-stage path. Without it, draws are recorded inline on
the GPU command thread. `BB_PASS_MT=1` cuts recording segments at render-pass ends and hands a
whole pass to a recording thread (`pass_mt.*`); `BB_PASS_WORKERS=N` adds a persistent pool that
only validates guest-memory slices and never touches Vulkan state (`pass_worker_pool.*`).

## Module map

| File group | Responsibility |
|---|---|
| `rasterizer.*`, `raster_*.cpp` | entry points, draw recording, binds, targets, state, frame bookkeeping; `raster_internal.h` is the shared seam |
| `raster_pipe.*`, `vk_draw_pipe.*` | stage A packet packing, ring, stage B worker loop |
| `raster_census.cpp` | draw/v2 census, breadcrumb reads, no-op and in-place diagnostics, profiler marks, flush anchor |
| `raster_indirect.cpp` | indirect draws and `PrepareMotion` (object/instance motion inputs) |
| `pipeline_cache.*`, `pipeline_select_*` | pipeline key -> `GraphicsPipeline`, fast paths and memoization |
| `pipeline_compile*.cpp` | graphics/compute pipeline creation, v2 module creation |
| `pipeline_store*.cpp`, `blob_store.*`, `driver_pcache.*` | disk cache (pipeline keys, shader inputs, v2 modules), warm-up and damage recovery |
| `shader_v2*.cpp` | v2 allow/deny policy, statistics, stage info and module generation |
| `v2_bind_*.cpp`, `v2_set_skip.*`, `v2_table.*`, `bindless.*` | v2 descriptor sources: per-draw bindings, set reuse, per-draw table, bindless arrays |
| `scheduler.*`, `record_chunk.h` | command recording, submissions, timeline ticks, deferred frees |
| `presenter.*`, `present_passes.*` | display buffer -> frame image -> swapchain |
| `draw_census.*`, `v2_series.*`, `rate_limit.h` | diagnostics shared with tooling |

## Pipeline cache

`PipelineCache` maps a `GraphicsPipelineKey` (shader hashes, state, formats, v2 stages) to a
pipeline. Keys are produced by `pipeline_key.cpp`; selection fast paths in
`pipeline_select_fast.cpp` and `pipeline_select_memo.cpp` avoid rebuilding state that has not
changed. Compilation is in `pipeline_compile.cpp`; the v2 module path is
`pipeline_compile_v2.cpp`. `pipeline_store.cpp` persists keys and shader inputs, and
`pipeline_store_v2.cpp` loads v2 modules before the keys that name them, because a key with
`v2_stages` is only usable when its modules are present. A damaged v2 module is counted and the
cache is rebuilt as before.

## v2 binding modes

The v2 translator can consume descriptors in three shapes, all chosen per stage at compile time:

- individual bindings written per draw (`v2_bind_buffer.cpp`, `v2_bind_image.cpp`);
- `BB_V2_SET_SKIP`: if every v2 stage of the pipeline resolves to the same descriptor set as the
  previous draw, its writes and infos are reused; per-draw user data and push constants are
  refreshed and side effects replayed (`v2_set_skip.cpp`);
- `BB_V2_TABLE`: one host-visible row holds the push block and the V# addresses/sizes; the push
  constant is the row index (`v2_table.cpp`);
- `BB_V2_BINDLESS`: sampled images and samplers live in global arrays, with slots retired at the
  submission tick (`bindless.cpp`, `bindless_index_pool.cpp`).

## Invariants

- One command thread owns stage A state. Stage B state is owned by the recording thread; the
  draw-pipe ring is the only handoff. A packet is not reused before its stage B consumer is done.
- The pipeline cache is shared: reads take `shared_lock`, inserts `unique_lock`. v2 modules and
  `v2_checked` follow the same rule (`pipeline_cache.h`).
- Bindless slots and deferred frees are retired by timeline tick; an in-flight command buffer
  must never see a rewritten descriptor for a layout it still names.
- Pass workers must not call Vulkan and must not wait on their own pool.
- The guest-visible fence/label order is produced by the scheduler, not by the caller's thread.

## Environment toggles

| Toggle | Default | Effect |
|---|---|---|
| `BB_DRAW_PIPE` | on | two-stage draw pipeline |
| `BB_PASS_MT` | off | pass-granular recording segments |
| `BB_PASS_WORKERS` | 0 | pass preflight worker pool |
| `BB_SHADER_V2` | off | `on`/`verify`/`shadow` v2 translator modes |
| `BB_V2_TABLE`, `BB_V2_BINDLESS`, `BB_V2_SET_SKIP` | off | v2 descriptor shapes |
| `BB_SKIP_NOOP_DRAWS` | off | drop draws that change nothing |
| `BB_TIMELINE`, `BB_GPU_PROFILE` | off | timeline notes / per-draw GPU profile |
| `BB_PASS_DUMP`, `BB_TRACE_GPU_INPUTS` | off | diagnostics dumps |
