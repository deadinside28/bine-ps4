# Environment variables

Every `BB_*` variable the port reads, by kind. Made by `scripts/env_vars.py --doc` from
`gpu/shim/bb_env_vars.def`; edit that list, not this file. The game prints the variables set
at its start (`Environment:` in the log) and warns about `BB_*` names it does not know.

`=1: ...` / `=0: ...` / `=N: ...` say what that value does; `set: ...` means any value
turns it on (even `0`).

## Settings (105)

What players and the launchers set. The menu, bbport.ini and the launcher write most of them; set one by hand to override them.

| Variable | What it does |
|---|---|
| `BB_ANISO` | =N: anisotropic filtering of scene textures (default 16) |
| `BB_ASYNC_PIPELINES` | =0: new pipelines of passes drawn every frame compiled at once instead of skipping a draw for a frame or two |
| `BB_AUTO_RENDER_RES` | =1: render resolution picked from the measured frame rate |
| `BB_BUTTON_PROMPTS` | =0: the game's PlayStation button icons always |
| `BB_CONFIG` | =path: the controls file (default bbport.ini) |
| `BB_CONTENT_SKU` | =full / ...: the content profile run.py prepares |
| `BB_CURSOR` | =0: the system's mouse cursor instead of the port's |
| `BB_DECK_DESKTOP_INPUT` | =1: keep keyboard and mouse on a Steam Deck in game mode |
| `BB_DEFERRED_PIPELINES` | =0: a new pipeline compiles on the GPU command thread (the game waits) instead of on workers while the draws behind it are decoded |
| `BB_DISPLAY` | =N: the monitor to open the window on |
| `BB_DLSS` | =0: no DLSS even on NVIDIA RTX |
| `BB_DMEM_EXTRA_MB` | =N (0-2048, default 512): direct memory beyond the PS4's for the port's extras |
| `BB_DMEM_MB` | =N: the game's direct memory size in MiB (PS4: 5056; raised for high resolutions and large heaps) |
| `BB_EVDEV_TOUCHPAD` | =0: no DualSense/DualShock touchpad through evdev |
| `BB_FFX_DIR` | the folder with AMD's FSR DLLs for Vulkan, amd_fidelityfx_loader_vk.dll and amd_fidelityfx_upscaler_vk.dll (upscaler fsr_amd; default <user>/fsr, then beside the game) |
| `BB_FFX_FG_ML` | =1: AMD's ML frame generation (4.0.x) accepts any GPU (AMD ships it for RDNA4); =0: refuses it (FSR 3.1) |
| `BB_FFX_FG_VERSION` | =<part of a name>: the frame generation AMD's DLL runs, from those the log lists (default: theirs) |
| `BB_FFX_VERSION` | =<part of a name>: the upscaler AMD's FSR DLLs run, from those the log lists (default: theirs) |
| `BB_FPS` | =uncap (default) / 90 / 60 / 30: the frame rate (the launcher's) |
| `BB_FPS_LIMIT` | =N: frame rate limit (the launcher's) |
| `BB_FRAME_GEN` | =fsr3 / dlss / fsr_amd (1: fsr3): frame generation |
| `BB_FRAME_GEN_MULTIPLIER` | =2..4: frames shown per rendered one with frame generation |
| `BB_FRAME_STATS` | set: frame statistics in the log every 5 s and slow frames (the launcher's statistics switch) |
| `BB_FSR411_DIR` | the FSR 4.1.1 assets folder (default fsr4_411) |
| `BB_FSR411_VARIANT` | =int8 / fp8 / fp8emu / navi2 / lite / lite_exact / lite_lossy: FSR 4.1.1 model variant (default: the menu's model) |
| `BB_FSR4_DIR` | the FSR 4 v07 assets folder (default fsr4_shaders) |
| `BB_FSR_SHARPNESS` | =0..1: RCAS sharpening (the menu's) |
| `BB_FULLSCREEN` | =0 / 1 / exclusive: window mode |
| `BB_GAMEPAD` | =SDL GUID or part of the name: the controller to use (the launcher's) |
| `BB_GAMES_DATA` | other games' data (saves, prepared images): BB_GAMES_DATA/<game> instead of games/<game>/data |
| `BB_GAME_DIR` | the game's folder (with eboot.bin) |
| `BB_GAME_MENU` | =0: no port pages in the game's System menu |
| `BB_GAME_PATCHES` | =name;name: patches of games/<game>/patches.xml marked isEnabled="false" applied (inFAMOUS on a Steam Deck: "Render at 960x540 (test);Output 1280x720") |
| `BB_GAME_PATCHES_OFF` | =name;name: patches of games/<game>/patches.xml left out |
| `BB_GAME_PROFILES_DIR` | the folder of knowledge profiles (default: <data>/profiles, <user>/profiles, ./profiles) |
| `BB_GPU_ID` | =N: the GPU to use, by Vulkan index (the launcher's) |
| `BB_GPU_PROFILE` | =1: GPU profiler: time per labelled pass in the log (the launcher's) |
| `BB_HDR` | =1: HDR output allowed |
| `BB_HUD_ANCHOR` | =0: on wide screens the HUD stays in the 16:9 middle |
| `BB_INF_FSR1` | =1: inFAMOUS Second Son: FSR 1 (EASU + RCAS) in the display pass over the game's finished frame (the profile's path; off by default; takes precedence over BB_INF_TAA_FSR) |
| `BB_INF_PARTICLE_SORT` | =1: inFAMOUS Second Son: the profile's particle-list sort shader (cs_0xa16fa93a) runs instead of the captured one (off by default; docs/inf_particle_sort.md) |
| `BB_INF_PARTICLE_SORT_VERIFY` | =1: inFAMOUS particle sort: the replacement's verify variant, its counters printed about once a second (needs BB_INF_PARTICLE_SORT) |
| `BB_INF_TAA_DEPTH_INVERTED` | =0: inFAMOUS: use the normal depth convention (default: reversed-Z, 1 near, 0 far) |
| `BB_INF_TAA_DUMP` | =trigger: dump the inFAMOUS TAA replacement's output on the display pass |
| `BB_INF_TAA_FSR` | =1 (FSR 3) / =4 (FSR 4.1.1): inFAMOUS Second Son: an upscaler in place of the game's own TAA resolve (off) |
| `BB_INF_TAA_FSR4_AUTO_EXPOSURE` | =1: inFAMOUS FSR 4.1.1: use the model's auto exposure (default: off, pre-exposure 1) |
| `BB_INF_TAA_FSR4_LINEAR` | =0: inFAMOUS FSR 4.1.1: feed the game's stored colour without sRGB decode/encode |
| `BB_INF_TAA_FSR_KIND` | =fsr3 / fsr4 / fsr4lite / fsr4navi2 / fsr4auto: the inFAMOUS TAA replacement's provider (default: FSR 3) |
| `BB_INF_TAA_JITTER` | =1: inFAMOUS TAA replacement: Halton(2,3) scene viewport jitter + FSR; =2: FSR only (diagnostic); =3/4: constant +0.5 px X/Y viewport test, native TAA; =game (5): FSR gets the game's own two-phase projection jitter (no port shift); off |
| `BB_INF_TAA_NO_UI` | =1: inFAMOUS TAA replacement: leave the UI in the game's render-size target (diagnostic) |
| `BB_INF_TAA_OUTPUT` | =WxH (1920x1080): the output size of the inFAMOUS TAA replacement |
| `BB_INF_TAA_TRACE` | =1: inFAMOUS TAA replacement: print the resolve's inputs once |
| `BB_INTEL_TONEMAP_FIX` | =0 / 1: Intel CPU tone mapping fix patch off / on (default on on Intel) |
| `BB_JITTER` | =0 / 1: upscaler camera jitter (the menu's) |
| `BB_JUMP_GAP_MS` | =N (default 70): pause around a keyboard jump while running |
| `BB_JUMP_TAP_MS` | =N (default 70): press length of a keyboard jump while running |
| `BB_KEY_FALL_MS` | =N (default 45): keyboard stick release time |
| `BB_KEY_RISE_MS` | =N (default 70): keyboard stick rise time |
| `BB_KEY_TURN_DPS` | =N (default 1100): keyboard stick turn speed in degrees a second |
| `BB_LANGUAGE` | =N: the game's language, PS4 number (1 English, 8 Russian; the launcher's) |
| `BB_LARGE_HEAPS` | =1 / 0: larger graphics heaps for texture packs on / off (default: detected) |
| `BB_LAYER_MEMORY` | =1 / 0: the layer's memory module (default on non-AMD GPUs) |
| `BB_LOW_LATENCY` | =off / on / boost: NVIDIA Reflex / AMD Anti-Lag (the menu's) |
| `BB_MENU_LANGUAGE` | =ru / en / ...: the port's menu language (default: the launcher's, else the system's) |
| `BB_MENU_POINTER` | =0: no mouse pointer in the game's menus |
| `BB_MODS_DIR` | the folder of folder mods (default <user>/mods; the launcher and run.sh set it; mod.toml mods are read here by the runtime) |
| `BB_MODS_ENABLED` | =0: no mods |
| `BB_MOD_ARCHIVES` | =0: files a mod places inside a BND archive are not rebuilt into the game's archive |
| `BB_MOD_CACHE_DIR` | the folder of archives rebuilt for mods (default <user>/modcache) |
| `BB_MOD_DCX_LEVEL` | =0..9: zlib level of a rebuilt .dcx archive (default 6; 0 stores it uncompressed) |
| `BB_MOD_LUA` | =0: no Lua mods (<mod>/scripts/*.lua, docs/MODDING.md) |
| `BB_MOD_PASSES` | =0: no full-screen GLSL passes on the final frame (<mod>/passes/*.frag, docs/MODDING.md) |
| `BB_MOD_REQUIRE_SIGNED` | =1: only mods with a mod.sig package signature are applied (tools/mod-install.sh verifies it; the runtime checks that the file is there) |
| `BB_MOD_SCRIPTS` | =0: .override / .patch.hks function files are not merged into a mod's plain-text HKS base |
| `BB_MOUSE_AUTO_CAPTURE` | =0 / 1: auto-capture the mouse on window focus without a click (default 1, off while BB_PAD_FILE or BB_PAD_TAP_TEST is set) |
| `BB_MOUSE_AUTO_ROTATE` | =1: the game's camera auto rotation also with the mouse |
| `BB_MOUSE_DEADZONE` | =N (default 16 of 127): mouse look dead zone |
| `BB_NATIVE_MOUSE` | =0: mouse look through the right stick instead of the camera hook |
| `BB_OBJECT_MOTION` | =0 / 1: motion vectors of moving objects (the menu's) |
| `BB_PAD_DEADZONE` | =N (default 5): stick inner dead zone |
| `BB_PAD_DEADZONE_OUTER` | =N (default 127): stick outer limit |
| `BB_PAD_DEADZONE_RADIAL` | =0: stick dead zone per axis instead of round |
| `BB_PAD_MOTION` | =0 / 1: motion sensor emulation (over bbport.ini pad_motion) |
| `BB_PAD_SENSORS` | =auto / 0 / 1: the controller's real motion sensors (over bbport.ini pad_sensors) |
| `BB_PAD_TOUCH_SPLIT` | =auto / half / full: two touchpads as the DS4 panel (over bbport.ini pad_touch_split) |
| `BB_PATCHES` | =name,...: extra patches by name (patches.py) |
| `BB_PROCESS_PRIORITY` | =normal / above / high: process priority on Windows (default above) |
| `BB_REACTIVE` | =1: FSR reactive mask (the menu's) |
| `BB_REACTIVE_MAX` | reactive mask maximum (the menu's) |
| `BB_REACTIVE_SCALE` | reactive mask scale (the menu's) |
| `BB_REACTIVE_THRESHOLD` | reactive mask threshold (the menu's) |
| `BB_RENDER_RES` | =WxH: render resolution through the startup patch (compatibility) |
| `BB_SAVE_LOG` | =1: the log and frame statistics also kept in logs/ |
| `BB_SHADER_PROGRESS` | =0: no shader compilation progress on screen |
| `BB_SKIP_CPU_CHECK` | =1: skip the check of the CPU's bsr/bsf behaviour before the game starts |
| `BB_SKIP_GAME_CHECK` | =1: start with game files that did not pass the check |
| `BB_TEXTURE_QUALITY` | texture quality over bbport.ini's texture_quality |
| `BB_TEX_REPLACE` | =1: sample host textures from <mods>/<mod>/textures/<key>.dds/.png (also on when such a folder exists; =0 off) |
| `BB_TOYPAD` | =0: no USB toy pad device |
| `BB_TOYPAD_FILE` | =file: figures on the toy pad (default <user>/toypad.txt) |
| `BB_TOYPAD_NAMES` | =file: '<id> <name>' lines naming toy pad figures (default figure_ids.txt beside the figures file) |
| `BB_TROPHY_KEY` | the trophy data key (from the environment or the port's .env) |
| `BB_UPSCALER` | =none / fsr3 / fsr4 / dlss / ...: the upscaler over the menu's (scripts, A/B) |
| `BB_UPSCALE_PRESET` | the upscaler quality preset (the menu's) |
| `BB_USER_NAME` | the PS4 user name (default Hunter) |

## Tuning (720)

Defaults to change on a machine where they misbehave, workarounds, and switches that turn a fix off for comparison.

| Variable | What it does |
|---|---|
| `BB_ADB` | path of adb for BB_APP0_ADB (default: adb) |
| `BB_ANTI_LAG` | =1: AMD Anti-Lag 2 through Mesa's layer (measured ~0 gain, #289) |
| `BB_APP0_ADB` | =serial: the game's files fetched from a phone over adb on first open |
| `BB_ASYNC_PIPELINE_THREADS` | =N: threads compiling pipelines in the background |
| `BB_ASYNC_SUBMIT` | =0: the presenter submits the frame itself instead of a submit thread |
| `BB_ATTACHMENT_DEFINED_FIX` | =0/1 (default 1): mark destination images as having defined contents in GlobalAttachmentContentsTracker on MarkCopied (ClearImage/CopyImage/ResolveImage/CopyDepthStencil), UploadImage, and ColorAsMsDepth so subsequent render passes load valid contents instead of LOAD_OP_DONT_CARE; =0 disables |
| `BB_AUDIO` | =none: no audio device (headless runs) |
| `BB_AUTO_NOHIZ` | =0 (run.sh): no automatic RADV_DEBUG=nohiz on the GPUs that need it |
| `BB_AVPLAYER_ASYNC_READY` | =1: movie StateReady on the controller thread, as before (crashed at 200+ FPS) |
| `BB_BATCH_EXECUTE_COMMANDS` | =0/1 (default 1): group consecutive compatible secondary command buffers inside an open render pass into a single vkCmdExecuteCommands call in FlushPendingGameVkSpans; =0 issues single-buffer executeCommands per span |
| `BB_BDA_DEDICATED_MB` | =N: buffers with GPU addresses get dedicated memory from N MiB |
| `BB_BINDING_WRITE_DEDUP` | =0 (default 1): deduplicate per-tick 64 KiB page and BbGpuWriteEpoch updates across sub-ranges in BufferCache::NoteBindingWriteTick while preserving 256-byte granule precision |
| `BB_BINDLESS_READY_TICK` | on by default since 2026-11-21, =0 disables (with BB_V2_READY): Ready draws also keep the bindless retire tick current (RecordReadyBindings and PublishReadyResources call NotifyTick), so a view or sampler released while the GPU is still behind retires at the recording tick instead of a frozen one and its set-1 slot is not handed out again until the GPU passes it; a guest view released by the deferred image cleanup keeps its descriptor until Collect clears it, and ReleaseExternalView invalidates the memos that cached its slot |
| `BB_BIND_MEMO` | =0: every resource binding takes the full path (no memo) |
| `BB_BIND_MEMO_FAST` | =0: a reading binding's in-place answer is reused only while the global CPU-change epoch holds (as before); =verify: same-frame in-place hits are checked against the full path (mismatches must be 0) |
| `BB_BIND_MEMO_SLOTS` | =2^n: slots of the reading-binding memo per thread (default 32768) |
| `BB_BIND_TABLES_FAST_MAPPED` | =1 (default) / =0: cache guest memory_generation pointer per thread and use 2-slot MRU in V2BindTables::IsMappedFast (=0 restores per-call lookup) |
| `BB_BREADCRUMBS` | =0: no GPU breadcrumbs (what the GPU was drawing at a hang) |
| `BB_CAMERA_CUT` | =<distance>,<degrees> (default 2,45): camera jump that resets upscaler history; 0: off |
| `BB_CAMERA_UBO_SIZE` | =bytes (default 864): scene camera constant buffer size for motion history classification |
| `BB_CE_LAZY_ROOTS` | =1 (default 0): resolve v2 SRT root tables from live guest memory in a game whose constant engine never dumps (no packet blob and no private snapshot until the first DumpConstRam, which waits and switches the snapshots back on) |
| `BB_CHUNK_BUMP_UNTRAPPED_CACHE` | =0 (default 1): cache per-chunk untrapped status in a 32-slot thread filter keyed by g_trap_change_epoch inside ChunkEpoch::BumpFromRuntimeHook; =0 re-queries TrapCovered on every hit |
| `BB_CHUNK_COHERENCE` | =1 (default) / 0 / shadow: reading binding, constant-ring and v2 buffer memos keep the digest of their own 64 KiB chunks' change counters instead of the global CPU-change epoch, for ranges whose pages all have write traps (others stay on the global epoch); =0: global epoch everywhere; =shadow: counts the extra hits on BB_BIND_MEMO and checks each against the full path (mismatches must be 0) |
| `BB_CHUNK_EPOCH_GATE` | =0 (default 1): bracket runtime trap updates and deduplicate repeated untrapped guest_memcpy/memset ChunkEpoch bumps within the same observation epoch |
| `BB_CHUNK_TEXTURES` | =0: texture data copied instead of read in place from guest memory chunks |
| `BB_CHUNK_UPLOADS` | =0: uploads through CPU staging instead of binding guest memory in place |
| `BB_CMD_DEDUP` | =0 (default 1): disable epoch-scoped deduplication of redundant graphics pipeline, push-constant, vertex-input and vertex/index-buffer commands |
| `BB_COMMIT_IMPORT_LOCKED` | =1: guest memory commits import under the lock |
| `BB_COMPUTE_FASTPATH` | =0/1 (default 1): enable ComputeDispatchCache fastpath (1024-slot cache, V2 compute constant-table/SRT slice caching, and DirectCompute/DirectComputeFast/DirectComputeV2Cache defaults unless explicitly disabled); =0 restores legacy opt-in and 128-slot behavior |
| `BB_COMPUTE_FAST_BIND` | =0/1 (default 1): enable pipeline-level V2 compute descriptor binding templates, epoch-gated ObtainBuffer/BDA memoization with RO->RW write-tracking, repeat-program GetComputePipeline memoization, and zero-allocation compute scratch bindings; =0 restores per-dispatch generic V2 descriptor binding |
| `BB_COMPUTE_MEMO_ALL` | =1 (default 0, opt-in): extend ComputePipelineMemo to all V2 compute shaders (including PagedBuffer, images, samplers, and formatted V#) via ComputeSpecWitness and O(1) ChunkEpoch code stamps |
| `BB_COMPUTE_MERGE_RADIX` | =0 (default 1): use 8-bit LSD radix sort with sorted fast-path instead of std::sort in DirectCompute MergeIntervalsToAddrSize; =0 restores std::sort |
| `BB_COMPUTE_PIPE_MEMO` | =0 (default 1): 4-way per-PipelineCache ComputePipelineMemo keyed by (pgm_addr, settings, resource_limits, num_thread_x/y/z, v2_on, paged_active) to bypass program binary hashing and mutex lookups across repeated compute dispatches |
| `BB_COMPUTE_RELEASE_FLUSH` | =0: work before a compute release waits for the rest of the frame |
| `BB_CONSTANTS_IN_PLACE` | =1: shader constants bound in place from guest memory instead of copied |
| `BB_CONSTANT_RING_MB` | =N: size of the constant ring in MiB |
| `BB_CONSTRAM_GPU_WAIT` | =0: a constant RAM dump does not wait for queued draws reading it (DoF artifacts #44) |
| `BB_CONSTRAM_PIPE` | =0: a constant RAM dump waits for all queued draws |
| `BB_COPY_DEST_GAP` | =bytes: merge gap of copy shader destinations (default 256) |
| `BB_COPY_DEST_PRECISE` | =0: the whole bound destination of a copy shader counts as written |
| `BB_COPY_FILTER_GATE` | =1 with BB_COPY_SKIP_SAME: the copy filter off while the draw recording thread is over 92% busy |
| `BB_COPY_GPU_BUFFERS` | =0: command buffers decoded from guest memory instead of a copy per submission |
| `BB_COPY_HLE_RADIX_MEMO` | =0 (default 1): sort copy-shader ranges with adaptive O(N) 8-bit LSD Radix Sort when runs > 34 and cache merged ranges in a 4-way 4096-slot 65536-entry ring arena without clear() |
| `BB_COPY_MERGE_KB` | =N: copy shader ranges closer than N KiB merged (default 64) |
| `BB_COPY_PAGED_RANGES` | =0: copy shader ranges whole instead of by page |
| `BB_COPY_RANGES_SINGLE_PASS` | =1 (default 0, opt-in): extract copy-shader destination writes and 64 KiB source/destination paged ranges in a single linear pass over the guest control list |
| `BB_COPY_SHADER_DEDUP_CTL` | =0/1 (default 1 on discrete GPUs, 0 on UMA): deduplicate exact-duplicate and padded CopyControlWord entries in BufferCopyShader dispatches before vkCmdDispatch |
| `BB_COPY_SHADER_NATIVE` | =0: the copy shader's list read on the CPU |
| `BB_COPY_SKIP_SAME` | =0: off (default on): of the game's copy shader calls only the copies that change their destinations run (checked on thread bb:CopyFilter) |
| `BB_COPY_THREADS` | =N (0-16): threads for large guest memory copies |
| `BB_CORE_RESERVE` | =0 / 1: keep the game's threads off a reserved core (Linux, SMT CPUs with 6+ cores) |
| `BB_CPU_DECK_OPT` | =0: off (default 1): enable Steam Deck CPU/TDP optimization pack (submit coalescing, zero VkRecorder spin and 1 thread on <=8 cores, compact DrawCache, per-stream counters, reduced getrusage/WaitRegMem lock, compute SH span continuity, lock-free host_prepped, hash skip) |
| `BB_CP_COND_EXEC_LEGACY` | =1: read every COND_EXEC with the old 3-body-dword layout (the 4-dword CIK form is read by default) |
| `BB_CP_FASTPATH` | =0: off (default on): batched PM4 walk for register packets and padding; =verify: compare every register write with the regular path |
| `BB_CP_FAST_LOOP_OPT` | =0/1 (default 1): hoist process-constant GameVkDirect/shadow/verify checks out of the inner PM4 packet loops in RunFastPackets and RunGraphics and skip RunCommands when the command queue is empty; =0 restores per-packet checks |
| `BB_CP_RUSAGE_INTERVAL_US` | =us (default 50000 on PC, 500000 with BB_CPU_DECK_OPT=1): minimum interval in microseconds between CP getrusage(RUSAGE_THREAD) samples when BB_FRAME_STATS=1; =0 samples on every guest submission |
| `BB_D1_GBUFFER_PROXIES` | =0/1 (default 1): admit >=5-MRT G-buffer writers, non-image draws, and post-upscale UI-phase spans onto V2Ready and GameVkDirect D1 when SceneTargets::Reduced() is active while keeping <5-MRT proxy-sampling scene passes on the inline SampleProxy path in the translation layer; =0 restores the whole-scene reduced fallback |
| `BB_D1_TRAPPED_STAMP_FIX` | =0/1 (default 1): reject BbMem::ChunkEpoch::GlobalFlag (untrapped CPU-hot pages) in D1 recorder SRT and V# table stamp reuse checks (dirty_fastpath, last_draw_token, SrtMaterialCache, and skip_hw_vb_rebind) so direct guest stores to untrapped per-frame descriptor rings are never mistaken for unchanged tables; =0 restores legacy StampHolds check |
| `BB_D1_UI_EDGE_STRETCH_FIX` | =0/1 (default 1): resolve live PS T# dimensions for UI edge-stretch gating on both D1 (GameVkDirect) and inline V2 Ready draws (excluding >=2048px pictures/glyph atlases, stencil-masked UI, clip-disabled draws, and 16:9 outputs) so full-screen title art and logos keep 16:9 proportions on non-16:9 displays instead of reading stale flattened user data or inheriting stale env.ui_motion_param; =0 restores legacy behavior |
| `BB_DEAD_IMAGES` | =0: images of freed memory left to the collector instead of dropped on the GPU thread |
| `BB_DEAD_IMAGES_LATE` | set: dead images dropped at the frame's end only, as before |
| `BB_DEDUP_SET0` | =1 (default 0): compare non-empty set-0 push descriptor writes against the previous draw in the same render pass |
| `BB_DEFERRED_PIPELINE_THREADS` | =N: threads compiling the pipelines the game needs at once (default 2: they share one malloc arena) |
| `BB_DETILE_SKIPPED` | =1: texture levels the quality setting leaves out are still detiled and read |
| `BB_DEV_MODULES` | =a.so:b.so: shared libraries of bine-dev-sdk modules (include/bine/dev_module.h, docs/DEV_SDK.md) loaded when the first import is resolved; their exports are asked before the built-in stubs |
| `BB_DGPU_DIRECT_ROW_VRAM_SYNC_FIX` | =0/1 (default 1): track per-slot VRAM copy dirtiness for V2DirectBindless host-prepped rows so SyncHostPreppedRows never skips copying subsequent batches' direct rows on discrete GPUs after an earlier batch clears the global dirty flag; =0 restores global dirty flag |
| `BB_DGPU_DRAIN_COALESCE` | =0/1 (default: 1 on discrete GPUs, 0 on integrated UMA): coalesce gpu_draining (IsFree(tick - 2)) signal flushes on discrete GPUs until 256 work units or 500 us elapsed while tick - 1 still runs, cutting micro-submission idle gaps; =0 flushes immediately |
| `BB_DGPU_HOST_PREP_VRAM_ROWS` | =0/1 (default 0, opt-in): allocate GameVkDirect ReadyGpuDrawRow/ReadyGpuMultiDrawRow arenas in DeviceLocal VRAM and upload host-prepped chunks from a HostCached staging buffer via coalesced pre-pass vkCmdCopyBuffer; =0 keeps rows in HostCached system memory |
| `BB_DGPU_PROMOTE_V2_FLAT_READS` | =0/1 (default 0, opt-in; active when BB_DGPU_PROMOTE_VB_MIRRORS=1): queue read-only V2Ready flat V# and ReadyTypedHw pulled-vertex guest blocks for background VRAM mirror promotion; =0 disables |
| `BB_DGPU_PROMOTE_VB_MIRRORS` | =0/1 (default 0, opt-in, with BB_LAYER_MEMORY and BB_GARLIC_VRAM): read-only vertex and index ranges that D1 binds in place or across split mirrors queue background VRAM mirror promotion and multi-mirror coalescing on the submission thread; =0 disables |
| `BB_DGPU_RENDER_PASS_OPT` | =0/1 (default 0, opt-in): enable BB_VK_READONLY_STORE_NONE and BB_VK_NARROW_BARRIERS by default unless individually set to 0; =0 keeps both opt-in |
| `BB_DGPU_SAFE_PROMOTE` | =0/1 (default 1): require armable write traps and arm-before-copy on mirror promotions, keep newly copied mirrors on in-place reads until their copy tick completes on the GPU, flush transfer barriers on submit, and drain pending write traps before D1 span execution and promotions; =0 restores legacy immediate mirror visibility |
| `BB_DIRECT_COMPUTE` | =1 (default 0, opt-in): enable ComputeDispatchCache, single-lambda compute command recording, intra-series bindPipeline/pushDescriptorSetKHR deduplication, and batched KickRecording in the compute translation layer path |
| `BB_DIRECT_COMPUTE_FAST` | =1 (default 0, opt-in): spread partial-mask ComputeDispatchCache entries across all sets via per-pipeline cached masks, validate bound images per-image instead of failing on global ImageStateEpoch bumps, and skip redundant descriptor vector copies on cache hits |
| `BB_DIRECT_COMPUTE_V2_CACHE` | =1 (default 0, opt-in): allow V2FlatStages() compute shaders into ComputeDispatchCache with cached flat user-data stream slices and single-pass monotonic copy-shader range merging |
| `BB_DIRECT_IMPORT_LOCKED` | =1: direct memory imports under the lock |
| `BB_DIRECT_SEGMENT` | =0: the presenter waits for the recording threads instead of taking its own command segment |
| `BB_DIRTY_FASTPATH_V2` | =0/1 (default 1): preserve external SRT ChunkEpoch stamps across PipeMruCache hits and material changes, expand PipeMruCache to 256 persistent entries on GameThreadCtx keyed by execution-relevant PassEnv fields, and deduplicate consecutive identical upscaler draw notes in the translation layer; =0 restores 16-entry per-span PipeMruCache |
| `BB_DISPLAY_LUT_HASH` | =hash: shader program hash refused from the v2 ready path as KnownBad (e.g. a display LUT shader) |
| `BB_DISPLAY_REDIRECT_NO_REBIND_BUMP` | =0/1 (default 1): route the single display pass under upscaler display_redirect to the non-Ready twin so ui_color does not ping-pong bindless slots in V2Ready::shadow_images and bump global image_rebind_gen twice per frame (which rejected 100% of D1 omitted-input spans); =0 restores Ready path on display_redirect |
| `BB_DRAW_PIPE` | =0 / N: the draw pipeline off, or its depth |
| `BB_DRAW_PIPE_DRAIN_WAIT` | =1: stage A's Drain sleeps on stage B's progress (an atomic wait, notified only while somebody waits) instead of spinning sched_yield, so the command thread leaves its core to the recording thread during a long compile or upload (default off) |
| `BB_DRIVER_PCACHE` | =0: no driver VkPipelineCache on disk (user/cache/<serial>/driver.pcache) |
| `BB_DRIVER_PCACHE_MAX_MB` | =N (512): the driver cache file's limit in MiB (0: no limit) |
| `BB_DYNAMIC_PRIMITIVE_TOPOLOGY` | =0 (default 1 with BB_GAME_VK_DIRECT) / =1: fold compatible VS+PS primitive topologies into canonical Vulkan 1.3 topology classes and emit vkCmdSetPrimitiveTopology dynamically |
| `BB_DYN_HASH_ACTIVE_ONLY` | =0/1 (default 1): include blend_constants in HashDynamicBaseState only when an active colour target uses a constant blend factor (alongside active-only stencil_ref and poly_offset hashing); =0 always hashes blend_constants |
| `BB_ENV_CACHE` | =0/1 (default 1): cache BB_* environment lookups in a lock-free seqlock hash table with O(1) environ mutation detection and bb_env_invalidate_cache() instead of scanning environ with strncmp on every call; =0 calls getenv directly |
| `BB_EOP_LATENCY_FLUSH` | =0/1 (default 0, opt-in): flush CPU-observed EOP/IRQ/wait boundaries and draining or idle GPU tails immediately at safe span boundaries while preserving intra-frame EOP batching and accelerating bb:GpuSignals unsubmitted-tick wakeups; =0 keeps legacy flush timing |
| `BB_FAST_DRAW_STATE` | =0: the draw's dynamic state (viewports, depth/stencil, blend, cull) is rebuilt at every draw even when its registers did not change; =verify: every reused state is checked against a rebuild without recording it (mismatches must be 0); =pipeline: a reused state is keyed on the pipeline pointer, as before the colour write masks (every pipeline switch rebuilds it) |
| `BB_FAST_FETCH_CACHE` | =0: the pipeline lookup re-decodes each fetch shader and compares its whole code on every draw; =1 (default) keeps the parse in a flat per-thread table and validates it by the code range's ChunkEpoch stamp, falling back to the code copy where the range is not write-trapped |
| `BB_FAST_PASS_TARGETS` | =0: PrepareRenderState re-resolves every render target of a draw and BeginRendering rebuilds its pass signature; =verify checks the cached targets and the fast pass check against the full paths (default on) |
| `BB_FAST_TEXTURE_SET` | =0: a stage's texture set is keyed by one hash per image (computed every draw without draw preparation) and its samplers are resolved at every bind; =1 (default) keys it by one hash over the raw T#, keeps the sets 4-way set-associative and reuses the samplers of a hit |
| `BB_FAST_WRITER_FAULTS` | =1: fast path for guest write faults (off: a device loss on a GTX 1050) |
| `BB_FAULT_WINDOW` | =KiB: window unprotected around a guest write fault (default 256) |
| `BB_FFX_OWN_SHADERS` | =0: FSR frame generation with the packaged shaders instead of the port's own |
| `BB_FG_ASYNC` | =1: FSR 3.1 frame generation on a second compute queue (no gain measured) |
| `BB_FG_EARLY_RETIRE` | =0: with frame generation the frame counts as finished only after it |
| `BB_FG_OPTICAL_FLOW` | =0/1 (default 1): =0 skips the FSR 3.1 optical-flow pass of frame generation (about 1.8 ms GPU); the interpolation then follows the game's motion vectors and depth with a zeroed flow field and no scene-change detection (FSR 3.1 portable path only, not AMD's DLL) |
| `BB_FIXED_ARENA` | =1 / 0: force the fixed arena on or off (tests) |
| `BB_FIX_CHARA_ID` | =0: without the character id guard fix |
| `BB_FIX_HIT_COLLECTOR` | =0: without the hit collector overflow fix |
| `BB_FIX_ONLINE_EVENT` | =0: without the online event guard (an event without data) |
| `BB_FIX_PLAY_TIME` | =0: without the play time fix at high frame rates |
| `BB_FLIP_AHEAD` | =N (default 1, 0 off): the buffer shown before a flip goes back to the game that many flips early |
| `BB_FLIP_RATE` | =N: the flip rate the game asks for replaced (0: every vblank; games without frame rate hooks) |
| `BB_FRAMES_AHEAD` | =N (default 1): guest frames the command processor may run ahead of the GPU |
| `BB_FRAME_HOOKS` | =0: the community's frame rate patches instead of the port's hooks |
| `BB_FSR3_FP32` | =1: FSR 3.1 without its FP16 shader variants (#85) |
| `BB_FSR3_WAVE32` | =1: FSR 3.1 without its wave64 shader variants (#85) |
| `BB_FSR411_SCRATCH` | =bytes: FSR 4.1.1 replay scratch buffer size (default: per model; diagnostics) |
| `BB_FSR411_SKIP_EMPTY_BORDER` | =0: FSR 4.1.1 records model border clears (_post) that have no cells to write |
| `BB_FSR4_LINEAR` | =0: FSR 4 gets the encoded frame as before |
| `BB_FSR4_OPT` | =0: FSR 4 v07 passes without the optimized set (opt/) |
| `BB_FX_INIT_CLEAR` | =0: the effect buffers' initialization clears through the game's path |
| `BB_GAME_ASYNC` | =0/off (default): nothing is published, stage A walks the tables itself; =1: the game's own GX threads flatten each draw's resource tables (dcb.drawIndex* hooks) and the submission thread scans each command buffer, for stage A; =sub: the submission scan only (no GX walk, which cannot be reused while the SRT pages are untrapped); =verify: both, and stage A also walks the tables live and compares |
| `BB_GAME_VK_DIRECT` | =1: the game's own GX threads record their draws into their own Vulkan secondaries (needs BB_V2_READY=1; BB_V2_GPU_FLAT_PREP, BB_V2_READY_FLAT_ROOTS, BB_V2_READY_TSHARP_INDEX, BB_V2_JITTER_SHADER, BB_GAME_VK_DIRECT_HW_VFETCH and BB_GAME_VK_DIRECT_MOTION_DYNAMIC turn on with it unless set to 0). A published pipeline must have no fixed-function vertex input, so by default it uses dynamic vertex input (BB_GAME_VK_DIRECT_HW_VFETCH=1); with =0 the catalog names a pulled twin of each Ready pipeline while the inline draw itself keeps the hardware vertex fetch (BB_V2_READY_VERTEX_PULL=1 forces the old every-selection pull). =verify: each recorded span is not executed; the GPU thread walks its packets through the ordinary path (which selects the pulled form too when HW_VFETCH=0, so the spans reach the catalog) and compares the walk's registers with the span's recorded delta (the draw pipe stays off in this mode unless BB_DRAW_PIPE is set explicitly, so the ordinary path is what draws) |
| `BB_GAME_VK_DIRECT_BATCH` | =1: batch consecutive same-pass BB_GAME_VK_DIRECT spans into one compute prep dispatch and one vkCmdExecuteCommands call (set to 0 to execute each span individually) |
| `BB_GAME_VK_DIRECT_BATCH_KEEP_DMA` | =0/1 (default 1): keep pending_game_vk batches open in RunZeroCpPlan across inert DMA_DATA (dummy 0x3022C or 0-byte) and non-occlusion EVENT_WRITE packets; =0 flushes on every DMA_DATA/EVENT_WRITE |
| `BB_GAME_VK_DIRECT_CB_SMASK_BASE_MATCH` | =0/1 (default 1): allow SnapshotMatchesWrittenStatics ColorBaseBound check to match when CB_SHADER_MASK disables the mismatched color slot; =0 requires raw base bound equality |
| `BB_GAME_VK_DIRECT_CLIP_SPACE_DUAL` | =1 (default 0, opt-in): retain both clip_space ([-1,1] and [0,1]) snapshot variants per GameVkDirect directory slot and select the live clip_space on sliced DCBs |
| `BB_GAME_VK_DIRECT_CLIP_SPACE_OPT` | =1 (default 0): allow ClipSpaceAffectsDynamicState to ignore clip_space when dynamic_depth_clip_negative_one_to_one is available even without exec_hash_ext && StaticsExtEnabled(); =0 requires exec_hash_ext && StaticsExtEnabled() |
| `BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA` | =1 (default 0, opt-in): execute non-conflicting guest-memory DMA_DATA before an un-opened pending_game_vk batch in the primary command buffer instead of flushing the span batch |
| `BB_GAME_VK_DIRECT_DELTA_FAST` | =0 (default 1): finalize a span's register delta with reusable dense stamp arrays and an in-place sort instead of a vector copy and std::stable_sort |
| `BB_GAME_VK_DIRECT_DEPTH_MASK` | =0/1 (default 0 when BB_GAME_VK_DIRECT_SAFE_DEPTH_INHERITANCE=1, else 1): mask inactive depth/stencil formats out of BB_GAME_VK_DIRECT secondary inheritance; =1 forces masking on, =0 disables |
| `BB_GAME_VK_DIRECT_DEPTH_NO_UI_SCALE` | =0/1 (default 1): prevent EffectivePassScale from misclassifying depth-only or color-disabled passes (cb0_addr == 0) outside UI phase as UI redirect targets when they bind the same depth buffer as UI; =0 restores legacy check |
| `BB_GAME_VK_DIRECT_DEPTH_ONLY_FMT` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): allow D1 secondary recording and execution when num_color_attachments == 0 and inactive depth/stencil formats are masked to VK_FORMAT_UNDEFINED (e.g. ps == 0 with depth_enable == 0 && stencil_enable == 0) |
| `BB_GAME_VK_DIRECT_DIRTY_FAST` | =0 (default 1): track per-stream DcbDirtyBits on DcbStream to bypass redundant WitnessMemo and 8-way DrawCache probes when program/static/target state is clean; =0 disables |
| `BB_GAME_VK_DIRECT_DYN_DIFF` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): emit only changed dynamic-state groups inside each BB_GAME_VK_DIRECT secondary command buffer (first draw in a secondary emits all dynamic state) |
| `BB_GAME_VK_DIRECT_EARLY_REJECT` | =0 (default 1): reject zero-index and motion_dynamic draws before program fetch/format/pipeline lookups (default: on) |
| `BB_GAME_VK_DIRECT_EXEC_HASH_EXT` | =0 (default 1 with BB_GAME_VK_DIRECT_STATICS_EXT=1): align HashGamePipelineStaticState, HashDynamicBaseState, and DescribeHashDiff with Path B / EDS3 masking (ignore inactive color_target_mask when color is disabled or no color exports, and ignore clip_space when EDS3 depth_clip_negative_one_to_one is active and Zclip/DepthRange are invariant) |
| `BB_GAME_VK_DIRECT_EXEC_OPT` | =0 (default 1): optimize TryExecuteSpan/ExecuteGameVkSpan/FlushPendingGameVkSpans/ApplyDelta (unconditional reg_gen hash memo, CPU-only DMA deferral across open passes, ClosedPassMemo target/begin fast path, zero-alloc single-span flush, and coalesced ApplyDelta reg_gen); =0 disables |
| `BB_GAME_VK_DIRECT_GPU_VB_IB` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24): =1 use exact byte ranges instead of 64 KiB BlockShift blocks for HasGpuWrittenInRange, switch GPU-written VBs per-VA (not sticky per-pipeline) to pulled CatalogTwin, and bind GPU-written IBs from GpuMemory mirrors with a compute-to-index barrier |
| `BB_GAME_VK_DIRECT_HOST_PREP` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24): =1 GX recording threads build ReadyGpuDrawRow on host-cached memory during RecordDraw so PreDispatchReadyChunks skips ready_flat_prep.comp dispatches when epochs and buffer-cache snapshot match; falls back to compute prep for multistage, pending admissions, CE overrides, or invalidated chunks (default: off) |
| `BB_GAME_VK_DIRECT_HOST_PREP_MULTI` | =0 (default 1 with BB_GAME_VK_DIRECT and HostPrepV2): build ReadyGpuMultiDrawRow (HS/DS/GS multistage draws) on host-cached memory during RecordDraw so PreDispatchReadyChunks skips ready_flat_prep.comp dispatches for multistage draws too |
| `BB_GAME_VK_DIRECT_HOST_PREP_V2` | =0 (default 1 with HostPrep since 2026-11-25): split 16-slot HostPrep chunks cleanly on resolve_snapshot/epoch/ready_set changes and isolate non-host-preppable draws (multistage, storage image, pending) into separate chunks instead of failing the whole chunk; also allow HostPrep for draws with ordinal >= 8 resources (which ready_flat_prep.comp skips) |
| `BB_GAME_VK_DIRECT_HW_VFETCH_TWIN` | =1 (default 0): enable the pulled CatalogTwin fallback for HW_VFETCH pipelines whose spans are rejected by in_place_gpu_modified; on 2026-11-23 Deck D1 (s3) =1 reduced mem rejects (~7793 -> ~4486) but raised GPU work 36.84 -> 40.84 Gcycles and dropped FPS 21.28 -> 17.55 (default off) |
| `BB_GAME_VK_DIRECT_IB_COVER_CACHE` | =0/1 (default 1, with BB_GAME_VK_DIRECT_PREP_REUSE): extend IndexCache in ResolveIndexCached from exact (va, size) to a verified covering in-place range so sequential sub-mesh draws from the same IB compute offsets in O(1); =0 keeps exact-range match |
| `BB_GAME_VK_DIRECT_INDIRECT` | =1 (default 0, opt-in): record DrawIndirect* and SetBase(1) directly inside continuing GameVkDirect secondary command buffers |
| `BB_GAME_VK_DIRECT_INPASS_PASS_FILTER` | =0/1 (default 1): allow MatchesPassRangeWords in ExecuteGameVkSpan to accept DB_RENDER_CONTROL clear-bit fall transitions when DbCtlFilterEnabled() is active, reducing diff_state batch flushes; =0 keeps raw register equality |
| `BB_GAME_VK_DIRECT_LAST_TOKEN` | =0/1 (default 1, with BB_GAME_VK_DIRECT_DRAW_CACHE): O(1) last-entry token fast path in RecordDrawCore using per-slot VS/PS UD dependency masks so flat/BDA CBV address updates reuse the last DrawCache entry without recomputing ComputeMaterialDescriptorHash or probing the set; =0 disables |
| `BB_GAME_VK_DIRECT_MIP_BIAS_KEY` | =0/1 (default 1): distinguish scene_mip_bias Ready variants in the GameVkDirect witness key so live switches between Native (UpscalerOff) and upscaled presets retain and select both mip-bias and non-mip-bias pipelines in the translation layer; =0 restores unsalted witness keys |
| `BB_GAME_VK_DIRECT_MIRROR_RANGE_CHECK` | =0/1 (default 1): when global Layer ValidVersion() moves between D1 span recording and execution, re-verify only the span's own recorded mirror VB/IB/indirect bindings instead of rejecting all mirror spans; =0 rejects on any global ValidVersion() mismatch |
| `BB_GAME_VK_DIRECT_MULTISTAGE` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24): =1 admit multi-stage Ready pipelines (ES/GS/LS/HS) in BB_GAME_VK_DIRECT, keying by (vs/ls/es, hs, ds, gs, ps) and filling aux_ud in ReadyGpuPrepInput |
| `BB_GAME_VK_DIRECT_MULTI_DRAW` | =0/1 (default 1 when VK_EXT_multi_draw and shaderDrawParameters are supported): coalesce consecutive compatible D1 Ready draws into vkCmdDrawMultiIndexedEXT / vkCmdDrawMultiEXT with base_row_id + gl_DrawID ReadyGpuDrawRow indexing; =0 restores single-draw recording |
| `BB_GAME_VK_DIRECT_NONREADY_ADMIT` | =0/1 (default 1 when BB_V2_READY_CE_RING is active, else 0): admit Ready stages whose CE-tainted roots are GPU-only constant tables (not T#/S#, formatted V#, motion V#, or pulled vertex fetch roots read on CPU) |
| `BB_GAME_VK_DIRECT_OMITTED_REPREP` | =0/1 (default 1): when a host-prepped span with omitted PrepInput sees a changed ResolveSnapshot while invalidation_epoch and ImageRebindGeneration still hold, re-resolve its flat buffer BDAs in place on bb:GpuComm instead of rejecting the span to inline |
| `BB_GAME_VK_DIRECT_PIPE_MEMO` | =0 (default 1): memoize per-GX-thread pipeline directory lookups (exact Path A and template candidates Path B) keyed by DirectoryGeneration() (default: on) |
| `BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT` | =0: dispatch coalesced prep chunks separately instead of packing a wave into a single slot-list compute dispatch (default: on) |
| `BB_GAME_VK_DIRECT_PREP_CLEAR_MOTION_PARAM` | =0/1 (default 1): always clear motion_param=0 in FillReadyPrepInputFromRegs and non-cache HostPrep rows so recycled D1 prep arena slots cannot inherit stale dynamic motion_param values under BB_GAME_VK_DIRECT_PREP_NO_ZERO=1; =0 restores legacy omission |
| `BB_GAME_VK_DIRECT_PREP_NO_ZERO` | =0 (default 1 with BB_GAME_VK_DIRECT): skip the per-draw 384-byte memset of the prep input record; the arena is zeroed once at allocation and only the recorder writes a record |
| `BB_GAME_VK_DIRECT_PREP_REUSE` | =0 (default 1 with BB_GAME_VK_DIRECT): skip a repeated index-buffer bind and reuse a resolved index binding while the GPU memory source and mirror valid versions are unchanged |
| `BB_GAME_VK_DIRECT_PREP_ROW_CACHE` | =0 (default 1 with BB_GAME_VK_DIRECT): cache pre-packed Ready T#/S# host index words and stage metadata in DrawCache::Entry to skip stage resolution and scalar index packing on DrawCache hits |
| `BB_GAME_VK_DIRECT_PREP_TEMPLATE` | =0/1 (default 1): reuse a per-thread template copy of the last host-prepared ReadyGpuDrawRow when consecutive single-stage Ready draws share the same pipeline and unchanged UD slots; =0 always rebuilds via BuildFlatRow |
| `BB_GAME_VK_DIRECT_RANGE_FAST` | =0 (default 1 with BB_GAME_VK_DIRECT): ObserveDcbRange's repeated-call fast path runs without the context lock; streams are owner-thread state and a submission only closes the build |
| `BB_GAME_VK_DIRECT_READ_IB_MIRRORS` | =0/1 (default: on discrete GPUs, off on integrated UMA, with BB_GAME_VK_DIRECT_GPU_VB_IB): D1 index resolution binds GPU-settled VRAM mirrors for read-only index ranges whose blocks are all valid without emitting per-batch index write barriers; =0 restores in-place index reads |
| `BB_GAME_VK_DIRECT_READ_VB_MIRRORS` | =0/1 (default: on discrete GPUs, off on integrated UMA, with BB_GAME_VK_DIRECT_GPU_VB_IB and BB_GAME_VK_DIRECT_GPU_VB_HW): hardware vertex fetch binds GPU-settled VRAM mirrors for read-only vertex ranges whose blocks are all valid without emitting per-batch vertex write barriers; =0 restores in-place reads |
| `BB_GAME_VK_DIRECT_REG_TABLE` | =0/1 (default 1): use consteval O(1) kSnapshotSlotTable and kRegDirtyInfoTable with single-pass register classification in WriteRegWordBatchView and DcbStream::MarkKnown; =0 falls back to the legacy multi-pass loop |
| `BB_GAME_VK_DIRECT_RES_CACHE` | =0 (default 1): cache per-GX-thread T#/S# Ready registration results keyed by sharp words, spec key, memo stamp and target write generation (default: on) |
| `BB_GAME_VK_DIRECT_SAFE_DEPTH_INHERITANCE` | =0/1 (default 1): require BB_GAME_VK_DIRECT secondary inheritance depth/stencil formats to match the pipeline key (disabling inactive depth/stencil masking unless BB_GAME_VK_DIRECT_DEPTH_MASK=1); =0 restores legacy depth-masking |
| `BB_GAME_VK_DIRECT_SAFE_PASS_END` | =0/1 (default 0): close secondary render passes and dispatch prep chunks per flushed batch; =1 disables pre-dispatch unless BB_GAME_VK_DIRECT_PREDISPATCH=1 |
| `BB_GAME_VK_DIRECT_SCALE_HISTORY` | =0/1 (default 1): predict native or scene scale from previously executed passes for the same pipeline, with live validation |
| `BB_GAME_VK_DIRECT_SCALE_KEY` | =0 (default 1): resolve each recorded draw's effective target_scale and scene_size from its render targets and published UI redirect so UI/scene transitions do not bake a stale scale (default: on; =0 restores raw PassEnv) |
| `BB_GAME_VK_DIRECT_SCALE_PREDICT` | =0/1 (default 1): predict 1:1 target scale and scene_size=0 in EffectivePassScale for off-scene/shadow targets whose extent differs from env.scene_size, eliminating late other (scale_or_scene) span rejections; =0 disables |
| `BB_GAME_VK_DIRECT_SEED_CACHE` | =0 (default 1 with BB_GAME_VK_DIRECT): a sliced DCB draw whose seed inputs did not change reuses the last template-seeded register file, the chosen pipeline variant and its state hashes instead of repeating Path B |
| `BB_GAME_VK_DIRECT_SHADOW_1PASS` | =0/1 (default 1): fuse ApplyToShadow register updates, known-mask tracking, and open-span/preamble deltas into a single pass that marks dirty UD/state flags only when register values actually change; =0 keeps the multi-pass path |
| `BB_GAME_VK_DIRECT_SPAN_FAST` | =0/1 (default 1): use a consteval 960-bit pass-range bitset with word-skipping scans in BreaksSpan/BreaksSpanForStream/InPassRange and merged unrolled memcpy spans in CaptureRegSnapshot/ApplyRegSnapshot; =0 keeps the linear range loops |
| `BB_GAME_VK_DIRECT_SPAN_NEGCACHE` | =0/1 (default 1): track consistently execute-rejected or systematically evicted secondary spans by pass/scale signature and scale_scene_epoch to skip wasted secondary command buffer recording until epoch change or periodic 64-frame probe; =0 disables |
| `BB_GAME_VK_DIRECT_SPAN_OCC_EDGE_FIX` | =1 (default 0, opt-in): track leading ZPASS_DONE occlusion preambles without RangeSkip and split uncovered spans before ZPASS_DONE instead of dropping whole occlusion spans |
| `BB_GAME_VK_DIRECT_SPAN_POOL_OPT` | =0/1 (default 1): recycle RecordedSpan heap vector capacities through a bounded pool, use O(1) swap-erase on non-duplicate SpanBucket removals, skip dead span_reads allocations when BB_GAME_VK_DIRECT_DEFER_PREPASS_DMA is off, and inline small DeferSpanRetire callbacks; =0 disables |
| `BB_GAME_VK_DIRECT_STATE_MEMO` | =0/1 (default 1): cache StateDecode results (motion classification, fetch base, self_contained) across consecutive draws on the same stream when program/static/motion-UD slots are clean; =0 disables |
| `BB_GAME_VK_DIRECT_STATICS_EXT` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): move depth clip enable, depth clip negative-one-to-one, and depth clamp enable to VK_EXT_extended_dynamic_state3 dynamic state when supported, and mask non-pipeline fields in CB_COLOR_CONTROL, CB_COLOR_ATTRIB, and DB_Z_INFO/DB_STENCIL_INFO |
| `BB_GAME_VK_DIRECT_STATICS_MASK` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24): =1 mask dynamic/unused bits in SnapshotMatchesWrittenStatics (and PA_CL_CLIP_CNTL in HashModuleInputs) to match HashStatics/pipeline state, and fall back per-draw to the pulled CatalogTwin on ResolveHwVertexBuffers failure |
| `BB_GAME_VK_DIRECT_SUBMIT_TICK` | =0/1 (default 1): retire flushed GameVkDirect secondaries, PrepArena draw rows, occlusion query slots, and CE constant segments at the actual submission tick via DeferToSubmission instead of the recording CurrentTick() so concurrent async present flushes at 120+ FPS cannot recycle in-flight resources early; =0 restores the old CurrentTick retirement |
| `BB_GAME_VK_DIRECT_TEMPLATE_EXT` | =0/1 (default 1): extend PrepRowTemplate host flat-row reuse to BB_V2_READY_TYPED_HW (pull) and BB_V2_READY_NESTED_SRT (ext) validated by used UD values and memory/table epochs; =0 restricts template reuse to plain 512-byte rows |
| `BB_GAME_VK_DIRECT_TMASK_SPAN` | =0: every CB_TARGET_MASK write breaks a span; default: a write that keeps every colour target enabled and only changes its channel mask stays (needs the dynamic colour write mask) |
| `BB_GAME_VK_DIRECT_UI_SCALE_FIX` | =0/1 (default 1): fix EffectivePassScale UI redirect detection on depth-only, MRT, pre-UI LDR, double-buffered UI, and frame-boundary G-buffer passes in the translation layer; =0 restores legacy check |
| `BB_GAME_VK_DIRECT_UNUSED_DEPTH_MATCH` | =0/1 (default 1): allow SnapshotMatchesWrittenStatics to match DB_Z_INFO=0 against depth-bearing candidates when depth/stencil/bounds tests are disabled and VK_EXT_dynamic_rendering_unused_attachments is supported; =0 disables |
| `BB_GAME_VK_DIRECT_UPSCALER` | =0 (default 1 with BB_GAME_VK_DIRECT): capture Bloodborne's 864-byte scene camera constants and compute pass V2 jitter in ExecuteGameVkSpan so temporal upscalers (FSR 3.1 / FSR 4) run in D1 |
| `BB_GAME_VK_DIRECT_VB_DESC_CACHE` | =0/1 (default 1): cache decoded HwVertexInputDesc, merged VB ranges, and resolved vk::Buffer bindings in HwVbCache::last_resolved for consecutive draws with identical fetch sharps and source_version; =0 disables |
| `BB_GAME_VK_DIRECT_WITNESS` | =0: a directory entry no longer checks the draw's live V# formats (the fetch shader's attributes and the two v2 plans' formatted buffers) against the formats its pipeline was published for; the check keeps a draw from being recorded with a module built for another format (default: on) |
| `BB_GAME_VK_DIRECT_WITNESS_EXT` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): use FetchWitnessSpec(nullptr) instead of 0 when fetch_addr == 0 in TryComputeDrawWitness so draws without a fetch shader match their published entry->witness |
| `BB_GAME_VK_DIRECT_WRITE_BARRIERS` | =0 (default 1): a recorded span joins the open mixed pass unless a write or an image transition is pending; =0 also counts read-only stages as a pending barrier (the old check, which closed the pass after every Ready draw and left 0 in-pass spans on the 2026-11-23 Deck D1 scene) |
| `BB_GAME_VK_DIRECT_ZERO_INDEX` | =0 (default 1 with BB_GAME_VK_DIRECT): absorb num_indices == 0 draws inside an open BB_GAME_VK_DIRECT span without closing the span |
| `BB_GAME_VK_DIRTY_FASTPATH` | =0 (default 1): enable VKD3D-style per-span dirty-bitmask fast path in GameVkDirect::RecordDrawCore (same-pipeline, same-dynamic, same-VB, and same-UD direct-row reuse within an open span with automatic invalidation on state/epoch/gap changes); =0 restores the previous per-draw path |
| `BB_GAME_VK_HOTPATH_OPT` | =0/1 (default 1): enable GameVkDirect CPU hotpath optimizations (direct compact SnapshotMatchesWrittenStatics without TLS expansion, multi-word unchanged fast skip and deferred dirty_lines in WriteRegWordBatchView, EffectivePassScale/ScenePassEnv per-thread memoization, precomputed contiguous SRT witness flags, fast CtxForThread TLS pointer, and 64 KiB block-aligned + MRU mirror cache with lock-free empty fast path); =0 restores legacy paths |
| `BB_GAME_VK_HOTPATH_V2` | =0/1 (default 1): enable GameVkDirect main-thread/GXWorker CPU hotpath v2 optimizations (inline ProfileEnabled/HookDirectEnabledFast, StreamElidedTracker::Seal scratch reuse + move, WriteRegWordBatchView early UserData fast path, FlatChunkSink last-chunk fast skip, mirror_refs pre-reserve); =0 restores legacy paths |
| `BB_GAME_VK_HOTPATH_V3` | =0/1 (default 1): O(1) generation-stamped mirror_refs dedup in RecordDrawCore (eliminates O(N^2) VB/IB/indirect scans), 1-entry hw_vb_pubs fast-skip on mixed-mirror path, and skip dead stack memset of DrawResTags; =0 disables |
| `BB_GAME_VK_IDLE_FLUSH_CAP` | =N (default 384; 1..16384, 0 = no forced submission): work units (a draw, a compute dispatch as three) that make BB_GAME_VK_IDLE_FLUSH start a new submission at a pass boundary even while the previous one still runs, once the GPU has finished the one before it (1-2 ticks in flight) |
| `BB_GAME_VK_IDLE_FLUSH_DRAWS` | =N (default 96; 1..4096, 0 = never): work units recorded by the BB_GAME_VK_DIRECT decode between two asks to the GPU whether BB_GAME_VK_IDLE_FLUSH may hand the unsubmitted work over (a busy answer keeps the count and asks again half an interval later) |
| `BB_GAME_VK_INDIRECT_BARRIER_FIX` | =0/1 (default 1): unconditionally arm the compute-to-indirect barrier (has_indirect_barrier) on in-place DrawIndirect* draws in GameVkDirect::RecordDrawCore so same-frame compute dispatches writing indirect arguments are visible without waiting for GPU-thread HasGpuWrittenInRange tracking; =0 restores HasGpuWrittenInRange-only detection |
| `BB_GAME_VK_JITTER_JOIN_FIX` | =0/1 (default 1): check live sub-pixel NDC jitter compatibility (depth-attachment binding and viewport scale) before merging GameVkDirect D1 spans in ExecuteGameVkSpan joins or appending pre-dispatched spans to an open render pass; =0 restores legacy UpscalerEnabled short-circuit |
| `BB_GAME_VK_MAT_RES_CACHE` | =0 (default 1): enable 64-entry per-thread material resource cache in RegisterDrawReadyResources (validated by ResCache::Epoch, DrawResTags, and external SRT ChunkEpoch); =0 restores per-draw T#/S# registration |
| `BB_GAME_VK_MIRROR_CACHE` | =0/1 (default 1): cache settled GpuMemory VRAM mirror buffer resolutions per-thread keyed on GpuMemory::ValidVersion() in TryResolveMirrorBufferFrom; =0 disables the per-thread cache |
| `BB_GAME_VK_PUBLISH_UI_MOTION_FIX` | =0/1 (default 1): do not publish an ObjectMotion history slot (when W().motion_draw is true) into D1 env.ui_motion_param so non-motion D1 spans (clouds, fog, HUD) never inherit a bogus UI-edge parameter; =0 restores legacy raw ctx.push_data.motion_param publication |
| `BB_GAME_VK_RESET_MOTION_PARAM` | =0/1 (default 1): reset ctx.push_data.motion_param to 0 before ExecuteGameVkSpan so a preceding inline object-motion draw slot never leaks into static D1 spans via PatchSpanPassParams or PublishGameVkDrawEnv; =0 keeps stale ctx.push_data.motion_param |
| `BB_GAME_VK_SKIP_IDLE_SRT_EXTRACT` | =0/1 (default 1): skip redundant ExtractSrtMaterialInfo + ChunkEpoch::StampNow on material-independent dirty_fastpath/pipe_mru hits (relies on 512-slot DrawResCache); =0 restores legacy per-draw SRT extraction |
| `BB_GARLIC_VRAM` | =0 / 1: VRAM copies of the game's GPU memory off / on (default: on discrete GPUs) |
| `BB_GCN_NAN` | =1: the PS4 GPU's rules for NaN and infinity in shaders (min/max/med3, the clamp modifier, legacy MAC/MAD, clamped rcp/rsq, negated compares) |
| `BB_GC_BUDGET_MB` | =N: texture cache budget in MiB, as on integrated GPUs |
| `BB_GC_IDLE_SECONDS` | =N (default 20): unused textures evicted after N seconds |
| `BB_GC_LIVE_BUDGET` | =0: texture cache marks from the startup budget instead of the driver's current one |
| `BB_GC_PRESSURE_IDLE_SECONDS` | =N (default 5): the same under memory pressure |
| `BB_GC_SMALL_MARKS` | =P,C: pressure and critical marks in percent on small cards |
| `BB_GC_V2_READY_TOUCH` | =0 (default 1): stamp V2Ready/D1-sampled images per second so TextureCache LRU GC never evicts live on-screen D1 textures while still collecting genuinely unused textures on both 4-6 GiB and 16 GiB VRAM GPUs |
| `BB_GNM_DCB_REPLACE` | =0 (default 1) / =1 / fast_pm4 / =state / =elide: enable fast Xbyak replace trampolines for covered libGnm DCB/CCB/ACB methods when BB_GAME_VK_DIRECT_HOOK_DIRECT=1 and BB_ZERO_CP_ASSEMBLER=1 |
| `BB_GNM_DCB_REPLACE_NOP_GUARD` | =0 (default 1): write an 8-byte PM4 IT_NOP guard header (magic 0x6875BEEF) at the start of each elided command-buffer slice in BB_GNM_DCB_REPLACE=elide mode for fallback safety |
| `BB_GNM_DIRECT_CONSTS` | =0: off; =1: small read-only constants are bound where the guest's memory is, resolved on stage A from the constant-ring tracking of the libGnm layer (needs BB_LAYER_MEMORY; no ring memcpy, no ObtainBuffer on stage B), forced on discrete GPUs too; =uma (default): the same only where small reads are in place (integrated/UMA); =shadow keeps the ring copy and samples the decision |
| `BB_GNM_HLE_DIRECT_REGS` | =0/1 (default 0, opt-in): bypass reverse PM4 packet parsing on the libGnm HLE hot path in the translation layer by recording per-DCB register deltas via the hle_synced_cmdptr watermark with automatic PM4 fallback on direct guest DCB writes; =0 disables for instant rollback |
| `BB_GNM_HLE_EXACT_GAPS` | =0/1 (default 1): preserve dirty_fastpath and exact dirty_lines across provably safe PM4 gap prefixes (IT_NOP/filler and side-effect-free graphics SetShReg/SetContextReg); =0 restores full reset on any PM4 gap |
| `BB_GNM_HLE_REG_RUNS` | =0/1 (default 1): accumulate dense contiguous register runs in Direct HLE and pass them directly to ApplyHookWriteRegRange without RegWrite re-scanning or batch_vals copying; =0 restores per-register RegWrite |
| `BB_GNM_LIB_ADMIT_CONTRACTS` | =0/1 (default 0, on in the BB_V2_READY=full preset, with BB_V2_READY): O(1) Ready draw admission contracts from intercepted libGnm and libc. A table that lies in the submitted command buffer, a called buffer, or a slice dcb.allocateFromCommandBuffer handed out (recorded per frame epoch, forgotten two GPU frame boundaries later or when a mapping goes away) is admitted without the 64 KiB mprotect trap, the chunk epoch or the global GPU-write counter, judged over the span the draw reads from it; it is refused if a GPU command write (WRITE_DATA/DMA/COPY/labels/clocks, exact page bitmap, noted before the write lands) or a CE dump (64-byte lines, tainted from the submission's CCB walk, which writes no guest memory) touched it, asked again after the admission read the table and again at BeginDraw. External pointers keep full trap protection. Game-thread T#/S# hooks prewarm pure derivations from a guarded read of the sharp. =0 keeps the prior path: the only code that runs without the flag is one relaxed-atomic test, plus the constant engine now handling SET_BASE/DUMP_CONST_RAM_OFFSET instead of aborting |
| `BB_GNM_LIB_TICKET_OPT` | =0/1 (default 1): skip BbGnmReady and BbGnmShadow NoteLibSetReg ticket writes when no consumer is active (on-demand Ready admission without shadow capture), buffer active tickets in per-thread heap rings drained on submission/query, and shard BbGnmDcbReplace hot counters per thread; =0 keeps direct global atomic updates |
| `BB_GNM_READY_LIB_TICKET_FAST` | =0/1 (default 1): batch g_lib_set_regs diagnostic counter updates in a 4-byte TLS counter on NoteLibSetReg hits to eliminate cross-core atomic cache-line ping-pong while preserving ticket visibility for ConsumeLibSetReg; =0 keeps per-hit global atomic increments |
| `BB_GNM_SUBEOP_RECOVER` | =1 (default off): a constant slab flagged as wrapping faster than the GPU (copied for the rest of the session) learns again from the start ~600 submissions after the tick it was flagged at is done |
| `BB_GPL_CANONICAL_COLOR_SPEC` | =0/1 (default 1): fill canonical identity color specialization constants for MRT slots not exported by the fragment shader so inactive target state does not cause cold-run GPL Fragment Shader stage misses; =0 hashes all 8 raw MRT slots |
| `BB_GPL_DEFER_STAGE_MISS` | =1 / =0 (default 1): offload cold GPL PreRaster/Fragment stage library misses to the deferred pipeline compiler thread instead of stalling the main GPU thread (=0 compiles missing GPL stage libraries synchronously) |
| `BB_GPL_EDS3` | =0/1 (default 1): move GplPreRasterKey rasterizer fields (polygon_mode, provoking_vertex, negative_one_to_one, depth_clip_enable, depth_clamp_enable) to VK_EXT_extended_dynamic_state3 dynamic state when supported; =0 bakes them into GplPreRasterKey |
| `BB_GPL_FOSSILIZE_CACHE` | =0/1 (default 1): Fossilize-style GPL cache: on cold/unwarmed start, warm all stage libraries into DriverPcache and immediately destroy their VkPipeline handles instead of retaining 11k+ pipelines in GplManager; on warm start (valid gpl_spirv_cache.bin + gpl_driver_warmed.bin), skip startup stage-library creation and build missing stage libraries on demand from DriverPcache; =0 restores retain-all-libs behavior |
| `BB_GPL_FOSSILIZE_WARM_HIT_FIX` | =0/1 (default 1): under BB_GPL_FOSSILIZE_CACHE=1 with a driver-warmed cache, treat stage libraries already indexed in GplSpirvIndexedCache as warmed driver-cache hits instead of runtime shader compiles (skip defer_on_stage_miss and do not increment g_bb_compiles_total / the 'Compiling shaders' HUD); =0 restores legacy GplManager RAM-map miss counting |
| `BB_GPL_FS_DYNAMIC_SPEC` | =0/1 (default 1): replace FragmentShader color-export specialization constants (SpecId 0..55) in Ready single-stage modules with dynamic push-constant / ReadyGpuDrawRow loads and zero color_spec_hash in GplFragmentShaderKey; =0 restores legacy OpSpecConstant + color_spec_hash |
| `BB_GPL_MULTISTAGE` | =0/1 (default 1): build multistage Ready graphics pipelines (VS+TCS+TES / VS+GS) via GPL PreRaster libraries instead of monolithic fallback; =0 refuses multistage in BuildWithGpl |
| `BB_GPL_NON_READY` | =0/1 (default 1): allow Graphics Pipeline Library (GPL) stage libraries and LinkFast for non-Ready all-V2 pipelines while preserving static color_spec constants on non-Ready FS libraries; =0 keeps monolithic compilation for non-Ready pipelines |
| `BB_GPL_NO_SYNC_PULLED_TWIN` | =0/1 (default 1): under BB_SHADER_PRECOMPILE_GPL=1 with dynamic HW vertex input, skip synchronous runtime CatalogTwin pulled-VS shader compilation on vfetch-rejected draws so precompiled non-pulled GPL VS modules are not replaced by runtime shader compiles; =0 restores runtime pulled-twin attachment |
| `BB_GPL_PREPUBLISH_READY` | =0/1 (default 1): prepublish ShaderScanner-compiled Ready image-bearing stage metadata into BbGnmReady (and persist gpl_ready_meta.bin for warm starts) so first-seen draws in new areas admit immediately via GPL instead of compiling a one-frame monolithic ready=0 fallback pipeline; =0 restores first-frame Stage-B publication |
| `BB_GPL_READY_HOST_HEADER` | =0/1 (default 1): read prepublished shader identities from mapped host program headers during draw admission |
| `BB_GPL_SCAN_MULTISTAGE` | =0/1 (default 1): include multistage LS/ES vertex shaders in ShaderScanner startup precompilation with ready_info.multistage=true; =0 skips LS/ES during startup scan |
| `BB_GPL_SCAN_PS_SEMANTICS` | =0/1 (default 1): extract Gnmx VS export semantics and PS input semantics from game files in ShaderScanner to precompile shifted FragmentShader interpolant location layouts before gameplay; =0 precompiles only sequential 0..N-1 locations |
| `BB_GPL_SPIRV_MMAP` | =0/1 (default 1): open gpl_spirv_cache.bin via read-only mmap with a compact offset index instead of loading all SPIR-V payloads into heap RAM; =0 uses pread/stream fallback |
| `BB_GPL_UNIFY_SYNTH` | =0/1 (default 1): unify ShaderScanner/v2_stage_synth and runtime Ready/GPL compilation (fix RdyStageStateHash buffer-offset/FloatModes/buffer-count and unbounded-root flat_only hashing, extract Gnmx VsShader/PsShader file metadata, unify F16/F64 FloatModes, Cube arrayed specialization, instanced step_rate_0/1, PS front_face_all_bits and Phi/Select FragCoord classification, precompile FP16/Gnmx color_spec_hash, 5+ MRT scene_mip_bias, and clip_disabled VS variants, use universal runtime V# format decoding on Ready modules, and enable EDS3 dynamic depth clip/clamp with GPL); =0 restores legacy behavior |
| `BB_GPUCOMM_SPAN_FAST` | =0/1 (default 1): enable TryExecuteSpan reg_gen static and dynamic hash memoization on PC and dGPU with PreambleGuard reg_gen tracking, memoize ExecuteGameVkSpan pass-register comparisons by reg_gen, reuse SlotChunk scratch storage without per-span heap allocations, cache GPU command thread identity, and coalesce Zero-CP ApplyRegSegment reg_gen bumps in the translation layer; =0 restores legacy per-span checks |
| `BB_GPU_COMMAND_WRITES` | =0: GPU command writes not done in place |
| `BB_GPU_DATA_CHECK` | =0: GPU-written data not checked before CPU reads (#122) |
| `BB_GPU_LABELS` | =1 / 0: GPU-written labels on / off (default off on AMD GFX8) |
| `BB_GPU_LABELS_PORTABLE` | =1: portable GPU label writes |
| `BB_GPU_SPIN_US` | =N: microseconds the GPU thread spins before sleeping (default 200 with 12+ threads) |
| `BB_GPU_TIMESTAMPS` | =0: timestamps written by the CPU instead of the GPU |
| `BB_GPU_WAIT_SMART_SPIN` | =0: off (default 1): two-stage WaitRegMem/Wait wait on bb:GpuComm (40 us _mm_pause spin, then 75 us submit_cv.wait_for sleep) |
| `BB_GPU_WRITES_IN_PLACE` | =1: GPU-written buffers in place with write tracking, as before |
| `BB_GPU_WRITE_TWINS` | =1: VRAM twins of GPU-written guest pages |
| `BB_GPU_WRITE_TWINS_MAX` | =N: pages with at most N GPU-written ranges get twins (default 1024) |
| `BB_GPU_WRITTEN_CHUNK_BLOOM` | =0 (default 1): accelerate GpuWrittenPageTable::ContainsRange with a 4 KiB L1-resident 64 KiB chunk bitfilter and avoid re-scanning large_ranges per page; =0 restores legacy per-page lookup |
| `BB_GUEST_FPU` | =0: the main thread and guest threads keep the host's MXCSR/x87 state (default: the PS4's 0x9fc0/0x037f) |
| `BB_GUEST_HOOKS` | =0: no guest code hooks at all (aspect ratio, HUD, mouse, fixes) |
| `BB_GUEST_LAZY` | =1: lazy guest memory with the layer's memory module (off: broke buffers) |
| `BB_GUEST_MEMORY` | =dmabuf / host / private: how guest memory is shared with the GPU (default per vendor) |
| `BB_GUEST_UNCACHED` | =1: guest memory only in memory types the GPU reads past its caches |
| `BB_GUEST_VRAM` | =1 (experiment): direct memory in VRAM mapped through the PCI BAR |
| `BB_GUEST_VRAM_RANGES` | =lo-hi,...: physical ranges for BB_GUEST_VRAM (default: the graphics heaps) |
| `BB_GX_COMMAND_HEAP` | =0: without the larger GX command heap patch (patches.py) |
| `BB_GX_QUERY_GUARD` | =0: without the GX query creation guard |
| `BB_HANDLE_SH_FAST` | =0 (default 1): fast-path contiguous graphics SetShReg packets (sh_off + count <= 0x200) inside an open GameVkDirect span directly to ApplyToShadow1Pass, bypassing BreaksSpanForStream and non-SH checks; =0 restores full HandlePacket path |
| `BB_HEAP_GROW` | =0: the graphics heap whole from the start instead of growing on demand |
| `BB_HEAP_GROW_AHEAD` | =N (default 2, 0 off): heap pieces made ahead |
| `BB_HEAP_GROW_INITIAL_MB` | =N (default 512): heap memory backed from the start |
| `BB_HEAP_GROW_PIECE_MB` | =N (default 320, at least 258): heap growth piece |
| `BB_HEAP_SHRINK` | =0: the heap only grows |
| `BB_HEAP_SHRINK_DELAY` | =seconds (default 60): a piece free this long is given back |
| `BB_HEAP_TOP_HOOK` | =0: without the hook on allocations from the heap's top |
| `BB_HIT_COLLECTOR_CAP` | =N (default 65536): hits per call before the overflow fix takes over |
| `BB_HLE_FLATBUF` | =0: the image copy/clear substitutions do not take a shader's flattened user-data buffer into account (off) |
| `BB_HONEST_DRAIN_FLUSH` | =0: no flush when the GPU is on its last submission |
| `BB_HONEST_FLIPS` | =1 (experiment): a flip completes once the GPU has finished the frame |
| `BB_HONEST_FLUSH_US` | =N (default 2000): submissions batched over N microseconds while the GPU has work |
| `BB_HONEST_IDLE_BACKLOG` | =bytes (default 64 KiB): queued draws that make an idle GPU get a flush |
| `BB_HONEST_IDLE_FLUSH` | =0: no flush for an idle GPU |
| `BB_HONEST_IDLE_US` | =N (default 200): microseconds of GPU idle before the guest may be waiting |
| `BB_HOOK_DIRECT_AUTO_FALLBACK` | =0/1 (default 1): automatically disable HookDirect for the session and fall back to pure PM4 WalkTo if WalkToStream encounters an invalid packet word under HookDirectOn() or if PM4-gap draws/bytes exceed 50% after warmup (>=256 draws or >=256 KiB); =0 disables auto-fallback |
| `BB_HOOK_DIRECT_DEDUP_DRAW` | =0 (default 1): deduplicate nested/adjacent ObserveImportedDraw calls within the last draw range already observed by ObserveDcbDraw so rejected non-ready draws do not run RecordDrawCore twice |
| `BB_HOOK_DIRECT_FAST_BATCH` | =0/1 (default 1): fuse contiguous 4-dword SH program and resource writes in HookDirect shader setters and avoid false non_program_static_version bumps on updateVsShader and updatePsShader in the translation layer; =0 restores split batch writes and version bumps |
| `BB_HOOK_DIRECT_FAST_WRITE` | =1 (default) / =0: fast-path VS/PS UserData and unchanged single-register writes in WriteRegWordBatchView when BB_GAME_VK_DIRECT_HOOK_DIRECT=1 (=0 restores general loop) |
| `BB_HOOK_DIRECT_IMPORTED_INVALID_RECOVER` | =0/1 (default 1): on synthetic imported raw-cmdbuf streams (dcb >= kImportedStreamKeyBase) whose endptr is unknown, treat an invalid packet word in WalkToStream as a stream boundary (walk_lost=true, resume at cmdptr) instead of triggering HookDirect session auto-fallback; =0 restores auto-fallback on imported streams |
| `BB_HOOK_DIRECT_SKIP_NOOP_RT_CLOSE` | =0 (default 1): skip closing the open GameVkDirect span on ReplaceSetRenderTargetFast / ReplaceSetDepthRenderTargetFast when all written target register words are already known and bit-identical in DcbStream::shadow |
| `BB_HOOK_DIRECT_SYNC_ADVANCE` | =0/1 (default 1): advance HookDirect walk_cursor across fixed-size sync/dispatch packets (writeAtEndOfPipe, waitOnAddress, dmaData, flushShaderCachesAndWait, triggerEvent, dispatch) to eliminate PM4 WalkTo gap walks; =0 restores legacy gap walks |
| `BB_HOST_COPY_WAITS` | =all: host copies always wait, as before |
| `BB_HOST_ONLY_DEFAULT` | =0: none of the game profile's allocations in host memory only |
| `BB_HOT_EFFECTS` | =0: effect settings applied as patches at start instead of live |
| `BB_HOT_PAGES` | =1: hot page tracking |
| `BB_HOT_VERTEX_COPY` | =1: vertex data bound in place copied into VRAM once per submission (no reads over the bus per pass) |
| `BB_IDLE_FLUSH_DRAWS` | =N (default 64 on integrated GPUs, else 0 = off): every N draws recorded, the work so far goes to an idle GPU without waiting for the guest submission's end |
| `BB_IMAGE_DCC_RT` | =0/1 (default 0, opt-in): omit storage, feedback-loop, and unrestricted mutable flags on color render targets to preserve hardware DCC; =0 disables |
| `BB_IMAGE_RECYCLE_MB` | =N (default 256, 0 off): memory of freed images kept for reuse |
| `BB_IMAGE_RECYCLE_SECONDS` | =N (default 90): recycled images older than this go |
| `BB_IMAGE_SPARES` | =1 / 0: spare images made ahead on a thread (default on on Windows) |
| `BB_IMAGE_SPARES_MB` | =N: memory for spare images |
| `BB_IMAGE_TRAPS` | =0: no write traps on image memory |
| `BB_IMPORT_GRANULE_MB` | =N (2..64, default 32): lazy guest memory import granule |
| `BB_IMPORT_OVERLAP_MB` | =N: overlap budget of lazy imports |
| `BB_IMPORT_PARALLEL` | =0: shader recipe import translates in one process (the old path); =1 (default): every available CPU |
| `BB_IMPORT_THREADS` | =N (1-16): processes translating shader recipes at start (default: available CPUs minus one, at most 12 for recipe import and 16 for startup shader scanning) |
| `BB_INDEX_REBASE` | =0 (default 1): disable rebasing aligned bindIndexBuffer offsets into drawIndexed firstIndex |
| `BB_INDIRECT_DRAW_GUARD` | =1 / 0: force / forbid the GPU check of indirect draw arguments (default: the game profile's choice; indirect dispatches stay guarded) |
| `BB_INDIRECT_GUARD` | =0: indirect draw and dispatch counts used as the game gives them |
| `BB_INDIRECT_GUARD_MAX` | =N (default 4M): indirect dispatch groups allowed in all |
| `BB_INDIRECT_GUARD_MAX_VERTICES` | =N (default 64M): indirect draws over this run nothing |
| `BB_INPLACE_TEXTURES` | =1: all texture data read in place (off: looked smeared) |
| `BB_INTERP_INT_FIX` | =0 / 1: flat integer interpolation fix off / on (default: on where barycentrics exist) |
| `BB_JOB_SLOT_FIX` | =0: without the render job slot leak fix |
| `BB_KEEP_DECOMPRESS_DRAWS` | =1: the game's depth decompress passes are drawn |
| `BB_KERNEL_CLAMP` | =0: without the effect kernel clamp fix |
| `BB_KICK_BYTES` | =bytes (default 131072 on integrated GPUs, 32768 otherwise): recorded commands handed to the Vulkan recording threads at once outside a forced kick; each hand-over to a sleeping thread is a futex wake |
| `BB_KIT_RESTORE` | =0: the online kit's code changes are not restored |
| `BB_LAYER_CHUNK_TABLE` | =0/1 (default 1): resolve in-place guest chunk bindings lock-free via the 512-byte L1-resident seqlock LayerChunkSnapshot without PoolLock or the 768 KiB TLS memo, and fast-skip repeated 64 KiB chunk marks in BufferCache::NoteBindingWriteTick; =0 disables |
| `BB_LAYER_COPYBACK_SPLIT` | =1: a copy-back from a VRAM mirror is cut at the guest's mappings; a piece no buffer holds keeps its GPU-modified mark (copied again later) instead of the GPU's only copy being dropped; where the caller needs the block in place at once (a written binding or a command write) the bytes that cannot be copied are counted as lost |
| `BB_LAYER_CPU_MARK_SECONDS` | =N (default 5, 0: until handed out): CPU marks of layer blocks expire after N seconds |
| `BB_LAYER_CPU_READ_SYNC` | =1: a CPU reader of shader program code (the pipeline decoder) copies the GPU's newest bytes of the range back from a VRAM mirror first (BB_LAYER_MEMORY; the reads do not go through the read traps) |
| `BB_LAYER_DEMOTE_COPY_WAIT` | =1: a block sent back in place is in place only once the copy-back recorded for it has run; a demotion that cannot wait (the recording thread inside the copy's submission) is finished by the next maintenance pass after the copy was submitted (a block with GPU bytes no buffer can copy back stays in VRAM, valid and trapped, until a later copy-back takes them) |
| `BB_LAYER_DOMAINS` | =0: mirrors not per game allocation |
| `BB_LAYER_GPU_WRITES` | =0 / 1 / 2: where GPU writes may land in VRAM copies (0 nowhere, 1 default) |
| `BB_LAYER_IDLE_DIRECT_USE` | =1/0 (default 1): track idle guest VRAM mirrors in LayerProcessIdle using direct bindings (layer_group_use) instead of broad paged bindings (group_use); =0 restores legacy group_use check |
| `BB_LAYER_MAPFIXED_REPLACE` | =1: a guest MAP_FIXED mapping over memory it had is announced to the GPU side as an unmap and then a map (the layer demotes the blocks there, the page table entries are zeroed, mapped_ranges loses the range) |
| `BB_LAYER_MIRROR_FLOOR_PERCENT` | =N (max 90): VRAM budget share kept for mirrors |
| `BB_LAYER_MIRROR_GROWTH_MB` | =N (default 64, 0 none): room a growing mirror gets |
| `BB_LAYER_MIRROR_HEADROOM_MB` | =N (0: the whole floor): mirror headroom |
| `BB_LAYER_PROMOTE_ARMABLE` | =1: a block gets a VRAM copy only when its write trap can be set (whole in one CPU-writable mapping) |
| `BB_LAYER_PROMOTE_ARM_FIRST` | =1: write traps are set before the loaded data is copied into VRAM, and a CPU write they catch sends the block back in place (no stale copy from the promotion window) |
| `BB_LAYER_READ_TRAPS` | =1: data the GPU wrote into a VRAM copy only is trapped for CPU reads |
| `BB_LAYER_RELOAD_RESET` | =0: blocks reloaded in place keep their state, as before |
| `BB_LAYER_STITCH` | =0: bindings across heap pieces from the arena, as before (exploding vertices) |
| `BB_LAYER_UNMAP_RESET` | =0: unmapped blocks keep their state, as before |
| `BB_LAYER_VOLATILE` | =1: volatile blocks |
| `BB_LAYER_VOLATILE_IN_PASS` | =0: volatile blocks refreshed in render passes too, as before |
| `BB_LAYER_WATCH` | =0: blocks with unannounced bytes get no watched VRAM copy |
| `BB_LAYER_WRITE_TRAPS` | =0: no write traps on layer blocks |
| `BB_LIBC_PREWRITE_TRAP` | =0: no userspace pre-write of the game's libc copies (the trapped pages fault through SIGSEGV, for comparison) |
| `BB_LIGHT_GRID_HOOK` | =0: without the light grid hook |
| `BB_LIGHT_GRID_OPT` | =1 / 0: light grid optimization on / off, over the setting (tests) |
| `BB_LIVE_HYBRID` | =1: the startup resolution patch with live presets over it |
| `BB_MAPPED_RANGE_CACHE` | =0 (default 1): cache up to 16 coalesced mapped Direct Memory intervals plus a 1-slot MRU range per memory_generation in V2BindTables::IsMappedFast |
| `BB_MEM_SEMAPHORE_ORDER` | =0: memory semaphores without ordering |
| `BB_MIRROR_ALLOC_PERCENT` | =N (0 off): a mirror that would take device memory past N percent is refused |
| `BB_MIRROR_CACHE_EXT` | =0 (default 1): expand per-thread MirrorResolveThreadCache to 256 slots and cache settled mirrors and negative misses keyed on ValidVersion(); =0 keeps 16-slot ready_tick==0 positive-only cache |
| `BB_MIRROR_COMPACT_AGE` | =N (default 30): mirrors younger than N seconds are left alone |
| `BB_MIRROR_COMPACT_MB` | =N (default 64): mirror memory without valid blocks over this is given back |
| `BB_MIRROR_COMPACT_SECONDS` | =N (default 1): mirror compaction interval |
| `BB_MIRROR_FREE_BACKLOG_MB` | =N (default 128): retired mirror memory allowed to wait |
| `BB_MIRROR_FREE_MB_PER_FRAME` | =N (default 64): mirror memory freed per frame |
| `BB_MIRROR_MERGE_GROWTH` | =0: a mirror made over neighbours grows at the top only, as before |
| `BB_MIRROR_POOL_MB` | =N: retired mirrors kept for new ones |
| `BB_MIRROR_REPROMOTE_SECONDS` | =N (default 0): blocks sent back are not copied again that soon |
| `BB_MIRROR_UNBOUND_SECONDS` | =N (0 never): blocks no binding named for N seconds leave VRAM |
| `BB_MIRROR_VRAM_ONLY` | =1: mirrors in VRAM or not at all |
| `BB_MOD_LUA_RELOAD_MS` | =N: milliseconds between checks of a Lua mod script for changes (default 1000; 0: every hook call) |
| `BB_MOTION_VERTICES_MI` | =N (1-8): object motion vertex buffer in Mi vertices |
| `BB_MULTI_DRAW` | =0 (default 1): disable VK_EXT_multi_draw coalescing of consecutive compatible direct draws |
| `BB_NVIDIA_EGL` | =0: the launcher leaves the EGL vendor files as they are (#107) |
| `BB_NVIDIA_LIB_DIR` | =dir: extra folder with NVIDIA's libraries for the package |
| `BB_NVIDIA_MAILBOX` | set: keep Mailbox presentation on NVIDIA Windows instead of FIFO |
| `BB_NV_POWER` | =0: leave the NVIDIA driver profile of bb-probe.exe alone (Windows; by default its power management mode is set to prefer maximum performance unless the user chose one) |
| `BB_OBJECT_MOTION_RESTORE_CLEAR` | =0/1 (default 1): restore ObjectMotion target.written=false when ExecuteGameVkSpan rejects a span after BeginRendering() consumed the per-frame motion-target clear; =0 leaves the motion target uncleared on reject |
| `BB_OCCLUSION_INTERVALS` | =0: occlusion samples counted all the time, not only while a query is open |
| `BB_OCCLUSION_KEEP_MIXED_PASS` | =0/1 (default 1): keep VK_KHR_maintenance7 mixed inline+secondary render passes open past 64 pending occlusion events (up to safety cap 512) instead of breaking active G-buffer passes; =0 flushes at 64 |
| `BB_OCCLUSION_LABEL_ORDER` | =0: occlusion labels may go ahead |
| `BB_OCCLUSION_NARROW_BARRIERS` | =0/1 (default 1): replace the two eAllCommands FullBarriers in OcclusionQueries::Resolve with narrow copy->compute and compute->indirect/host/compute barriers; =0 keeps FullBarrier |
| `BB_OCCLUSION_QUERIES` | =0: a fixed occlusion result sequence instead of real queries |
| `BB_OF_FAST` | =1: optical flow without a search on the finest level |
| `BB_PACE_CATCHUP` | =1: frame pacing catches up after a late frame |
| `BB_PACING_OVERLAP` | =1 (default 0, opt-in): defer Presenter::PrepareFrame timeline pacing wait to the start of the next frame (defaulting FramesAhead to 2 without LowLatency) and skip redundant WaitRegMemGraphics VO-label pipe drains when no unsynchronized indirect work is pending; =0 keeps end-of-frame wait |
| `BB_PAD_CENTER` | =lx,ly,rx,ry: the sticks' neutral position |
| `BB_PAD_CENTER_CAL` | =0: no measurement of the sticks' neutral position |
| `BB_PAD_WORLD_DRAWS` | =N (default 150): a frame with this many draws counts as the world for pad timing |
| `BB_PAGED_CROSSING` | =0: paged bindings only in windows |
| `BB_PAGED_FORMATTED` | =0: formatted buffers never paged |
| `BB_PAGED_HOLES` | =1 (experiment): paged reads skip memory the game never wrote |
| `BB_PAGED_MIN_MB` | =N (default 64): bindings from this size are paged |
| `BB_PAGED_READ_RANGES` | =0: a paged read waits for a barrier after any buffer write (not only one over its range) |
| `BB_PASS_DB_CTL_FILTER` | =0 (default 1 with BB_GAME_VK_DIRECT): a falling DB_RENDER_CONTROL clear bit and any CB_SHADER_MASK change stay inside a span, while a rising clear bit or a changed copy/resummarize/decompress bit still breaks; =exp:N: on while experiment bit N (1<<N) is set, for an A/B inside one run (BB_EXPERIMENT_CYCLE) |
| `BB_PASS_ENV_CACHE` | =0 (default 1): cache PassEnv per GameThreadCtx keyed by seqlock version in ReadPassEnvCached to skip copying ~200B on unchanged draws; =0 reads full seqlock every draw |
| `BB_PASS_LIGHT_VERTEX` | =memo (with BB_PASS_LIGHT): when the light draw's packet carries no V#s (a packet-less pool pass), it reads them from the fetch shader's attributes, memoizes the vertex layout and reuses the previous draw's resolved streams while its V#s are byte-identical and the buffer memo still holds; =pull: Ready vertex modules load their fetch attributes themselves (V2VertexPull), so the light draw binds no vertex streams. =pull needs BB_V2_READY=1 and switches every Ready vertex module to the pulled form, not only the light draws. Default off: the full vertex resolution |
| `BB_PASS_MT` | =0: off (default 1): cut recording segments at render-pass ends, never inside a pass; pass slices are preflighted against their chunk stamps (docs/PASS_MT.md) |
| `BB_PASS_PARAMS_BDA` | =0/1 (default 1): emit a 12-byte ReadyInlineCompactPush block (u64 pass_params_bda @ 0, u32 draw_id @ 8) with a 12-byte compact VkPipelineLayout push range and non-writable 64-byte PassParamsRing BDA loads so RADV keeps push constants inline in SGPRs and ExecuteGameVkSpan patches scene_size/motion_param in place without rejecting recorded spans; =0 falls back to the 48+4 byte ReadyCompactPassPush block |
| `BB_PASS_POOL_LOCK` | =0: the pass workers run their packets concurrently (default 1: one at a time, the draw path's caches are not thread-safe yet); =calls: the lock only around each call into the shared caches (BufferCache::PoolLock, the texture cache's lock), the workers record in parallel (experimental: without plan 2's conflict handling the frame may be wrong) |
| `BB_PASS_POOL_TASKS` | =signals (default off, BB_PASS_POOL=worker): the end-of-command-buffer submission and the EOP/EOS label tasks run on the sequencer without waiting for the pass workers |
| `BB_PASS_POOL_WORKERS` | =N (1-4, default 1): BB_PASS_POOL=worker threads, each running whole passes |
| `BB_PASS_PRELUDE` | =1 (default off): buffer fills and buffer-only dispatches inside an open render pass run in a prelude before it instead of ending it |
| `BB_PASS_PRELUDE_COPY_SHADER` | =1 (default off): hoist hazard-free mid-pass BufferCopyShader dispatches into the open render pass's prelude after checking Runtime accesses, V2ReadyReads, and D1 in-place reads |
| `BB_PASS_RECORD_DECIDE` | =shadow (default off; =1: the stage-A skip turned on like BB_PASS_RECORD_SKIP=1): the libGnm fold cuts the draw stream into passes and publishes each with its draws' pipeline keys, the read-only resolved pipeline pointer, the draw arguments and both stages' user data; a pass is certified when every draw was admitted from the record, its key resolved to a Ready pipeline and no task, port task or special draw crossed it. =shadow joins the certified passes with stage B's own pipeline pointer and prints the per-draw exclusion class (the share must stay >= 99.5% for S3); writes no commands and changes no draw. The flag turns the libGnm capture on by itself and fills both stages' user data; the draws' admission verdict is the fold's (BB_V2_READY_ADMIT_RECORD=1 reads it from the record, the scan otherwise), and the stage-B side of the comparison builds its key from the pipeline it actually chose |
| `BB_PASS_RECORD_MIXED` | =1 (default off, with BB_PASS_RECORD_SKIP=1): a target pass whose draws are not all replayable is cut into subpasses: the certified Ready run keeps its record and is skipped/replayed, the draw that is not replayable (not a plain draw, no key, refused, special) forms its own one-draw uncertified subpass, and the next Ready run starts a clean certified subpass at draw 0 (one stage B pass, one pool segment). Off: one such draw excludes the whole target pass from the record (S3) |
| `BB_PASS_RECORD_MOTION` | =0/1 (default 0, with BB_PASS_RECORD_SKIP=1, BB_V2_READY_MOTION=1 and BB_V2_JITTER_SHADER=1; otherwise ignored): the pass record admits draws with object motion vectors to its replay instead of refusing them as `motion`, so stage A can skip a pass that holds them (stage B still selects the motion attachment and binds the jitter and motion data) |
| `BB_PASS_RECORD_SKIP` | =1 (default off): stage A skips the draws of a certified pass of the pass record and sends its first draw as one short marker packet; the pass pool's worker (BB_PASS_POOL=record, BB_PASS_LIGHT=1) replays the whole pass from the record in one segment. The per-draw dynamic registers travel as deltas, the recorded user data is installed as the draws' snapshots and the record's table sequence/epoch admit them; a pass whose record and stage A cut disagree, a task, a port task or an epoch move stops the skip at once (the rest of the pass takes the ordinary path). =shadow or off: the record is built/compared as before and the draw path is unchanged |
| `BB_PASS_RECORD_STREAM` | =1 (default off, with BB_PASS_RECORD_WORKERS): the admission pool publishes the pass stream of the front submission in prefixes as its draws' verdicts arrive, outside its own lock, instead of holding the whole submission and its record work until the fold closes it; stage A waits for the draw's own decided bit (its pass's close) rather than for the whole submission's done signal, within the same 3 ms per-submission budget. =0: the one-shot flush at the submission's end |
| `BB_PASS_RECORD_VSHARP` | =1 (default off, with BB_PASS_RECORD_SKIP=1): the fold snapshots every replayed draw's vertex V#s while the draw's admission slot is still the draw's, and the replay installs them as its packet V#s: a pool worker never reads the game's SRT tables after the ring was reused (issue #44). A draw whose vertex attributes cannot be read or do not hash to the admission's ReadyFetchSpec is not certified; a pulled vertex module needs no snapshot |
| `BB_PASS_RECORD_WORKERS` | =1 (default off, with BB_V2_READY_ADMIT_WORKERS and BB_PASS_RECORD_DECIDE/SKIP): the fold hands the pass stream of a submission to the admission pool instead of publishing it on the fold thread: events and draws wait in submission order and the pool publishes them, with each draw's admission bit, right before it signals the submission done. Without it ADMIT_WORKERS keeps its verdicts off the fold whenever a pass consumer is installed |
| `BB_PASS_SCALE_MEMO_V2` | =0/1 (default 1): key EffectivePassScale per-thread memo on dedicated DcbStream::pass_scale_version instead of full seed_version/dynamic_version so blend/depth/stencil/scissor changes keep memo hits inside a pass; =0 uses legacy seed+dynamic version key |
| `BB_PASS_SCALE_SLICED_FIX` | =0/1 (default 1): publish stable scene guest dimensions and colour RT addresses in PassEnv and infer unknown target dimensions on sliced DCBs from viewport/scissor and PS/colour output so shadow and offscreen passes resolve 1:1 scale instead of inheriting stale scene scale; =0 disables |
| `BB_PASS_WORKERS` | =N (default 0 off; needs BB_PASS_MT=1): persistent pass worker pool that validates each pass's guest-memory slices off the draw thread and lets stage B skip the trap-page walk of a ChunkEpoch re-check; 1 = min(4, max(2, hw_threads/4)) threads, N >= 2 = N threads, at most 8 (docs/PASS_MT.md) |
| `BB_PENDING_DEDUP` | =1: repeated pending notes of one packet by the single writer are raised once |
| `BB_PENDING_SUMMARY` | =0: pending checks without the summary level |
| `BB_PIPELINE_CACHE` | =0: no pipeline cache on disk |
| `BB_PIPELINE_DRAW_MEMO` | =0: a draw whose stage descriptors and programs still match the last selection runs its stage matches again; =2: the draw memo is checked against the full selection |
| `BB_PIPELINE_MEMO` | =0: every draw selects its pipeline in full; =2: the remembered selection is checked against the full one |
| `BB_PIPELINE_MEMO_FAST` | =0/1 (default 1): accelerate RegsState::Update with precomputed significant/non-default block bitsets, O(dirty) CLEAR_STATE delta visits, canonicalized block cache with SSE2 masked comparison, and early stage_enable skip in TryRememberedSelection; =0 keeps the full block scan and raw word cache |
| `BB_PIPE_SIGNALS` | =0: the frame's cache work on the GPU thread instead of the recording thread |
| `BB_PIPE_SPIN_US` | =N: microseconds the draw pipe's threads spin before sleeping |
| `BB_PM4_RECOVER` | =0: a command buffer the game rewrote while read stops decoding, as before |
| `BB_PM4_REPAIR` | =0: corrupt submitted command buffers decoded as they are |
| `BB_PM4_WAIT_US` | =N (default 20000): command processor wait timeout in microseconds |
| `BB_POOL_PASS_TASKS` | =0 (default on with BB_PASS_POOL=worker): EOP/EOS labels, WRITE_DATA in place and DMA_DATA go into the open pass and its worker records them in stream order (signals queued at the stitch, in pass order) instead of the sequencer waiting for every worker; off: as before (render/pass_tasks.h) |
| `BB_POST_THREAD` | =1 (default off): stage A hands the packing of a direct draw (constants into the ring, pending reads, the draw pipe packet) to its own thread bb:PostDraw; every other command processor packet waits for that queue to run dry |
| `BB_PRECOMPILE_HEAP_TRIM` | =1/0 (default 1): release transient ShaderScanner precompile buffers and call malloc_trim(0) after precompilation finishes so freed heap pages return to the OS |
| `BB_PRECOMPILE_MOTION_VARIANTS` | =0/1 (default 0, opt-in): precompile a second canonical motion_vectors=true Ready SPIR-V and GPL stage library variant in ShaderScanner for motion-eligible VS and FS programs; =0 precompiles only motion_vectors=false |
| `BB_PRELOAD_BACKGROUND` | =0: cached pipelines loaded before the game starts instead of in the background |
| `BB_PREP_WORKERS` | =N (0-16): draw preparation threads (default 0: the draws are prepared on the game's own GX threads or on the GPU thread; a positive N starts the port's scanner and workers) |
| `BB_PRESENT_DIRECT_PATH` | =1 (default 0, opt-in): combine present command-buffer submission and swapchain.Present under one Scheduler::submit_mutex lock, skip already-completed draw timeline waits on Present, and defer mod-pass scratch allocation until active; =0 keeps split submit/present locks |
| `BB_PRESENT_MODE` | =Mailbox / Fifo / Immediate: swapchain present mode (default Mailbox) |
| `BB_PRESENT_PACE_GPU` | =0/1/auto (default auto: 1 when the selected swapchain mode is Mailbox, else 0): wait for the present command buffer's timeline tick on bb:Present before vkQueuePresentKHR so Wayland Mailbox at 100% GPU load commits an already-signaled present fence instead of overwriting unlatched pending buffers; =1 forces on, =0 disables |
| `BB_PRESENT_THREAD` | =0: present on the vblank thread instead of its own |
| `BB_PRIMARY_POOL_BATCHED` | =0/1 (default 1): allocate WorkerCommandStream slots in 32-stream PoolPages sharing a single transient VkCommandPool with epoch/tick-gated batched resets and O(1) lock-free retirement; =0 allocates 1 stream per pool page for A/B rollback |
| `BB_PRIMARY_STREAM_COMPUTE` | =0/1 (default 0, opt-in): record cached DISPATCH_DIRECT compute dispatches from ComputeDispatchCache directly into WorkerCommandStream prologue_cb or between suspend/resume passes when BB_PRIMARY_WORKER_STREAMS=1; =0 falls back to the command processor |
| `BB_PRIMARY_WORKER_STREAMS` | =0/1 (default 0, opt-in): record parallel primary WorkerCommandStream command buffers per GameThreadCtx and stitch compatible render passes on submit via VK_RENDERING_SUSPENDING_BIT / VK_RENDERING_RESUMING_BIT with zero discarded command buffers; =0 keeps the secondary command buffer path |
| `BB_PROMOTE_MB_PER_FRAME` | =N (0 none; default 32 on cards up to 4 GiB, else 256): VRAM copies per frame |
| `BB_PROXY_RO_DEPTH_FIX` | =0/1 (default 1): bind read-only SceneTargets depth proxies via SampleProxy in eDepthStencilReadOnlyOptimal instead of forcing eDepthStencilAttachmentOptimal; =0 restores Attachment layout for read-only depth proxies |
| `BB_RANGE_GENERATIONS` | =0: memoized texture lookups expire with any image registered anywhere instead of over their own memory |
| `BB_RASTER_FRAME_FLAGS` | =0/1 (default 1): aggregate V2MotionWanted, upscaler, inf_taa_fsr, FrameCapture::Active, and DrawCensus::Enabled into Rasterizer::frame_fast_flags_ refreshed on frame/display boundaries and bb_env_cache_epoch changes, and extend ClosedPassMemo hits to single-target post-process and UI passes when TargetViewDirectory generation holds; =0 disables |
| `BB_READBACKS` | =0 / 1 / 2: GPU readbacks off / relaxed (default) / precise |
| `BB_READBACK_LINEAR` | =1: linear images read back to guest memory |
| `BB_READBACK_QUEUE` | =0: no separate queue for readbacks |
| `BB_READY_CE_DUMP_SCOPED_WAIT` | =0/1 (default 1, with BB_V2_READY and !UseDrawPipe()): a constant RAM dump waits only for the newest queued Ready draw whose recorded read ranges overlap the dumped bytes via WaitForInPlaceReadsOf (or Finish() when V2ReadyReads::RangesWanted() is off); =0 keeps the unconditional Finish() |
| `BB_READY_INLINE_SHORT` | =0/1 (default 1): handle up to five draws inline when reduced Ready proxy views require a separate GPU prep dispatch |
| `BB_READY_LATE_BLEND` | =0/1 (default 1): allow multi-draw blended proxy reads with full GPU prep inputs after flushing prior writes, =0 keeps them inline |
| `BB_READY_PROXY_VIEWS` | =0/1 (default 1 on discrete GPUs, 0 on integrated GPUs): publish active SceneTargets proxy views directly in V2Ready PublishReadyResources during the reduced scene phase (and republish native views on ResolveAll); =0 keeps proxy-sampling draws on the non-Ready SampleProxy path |
| `BB_READY_SELECTIVE_PROXY` | =0/1 (default 1): keep <5-MRT scene draws and D1 spans on V2Ready/D1 under reduced SceneTargets proxies unless a sampled image is marked as a SceneTargets proxy or written target in the translation layer; =0 falls back every <5-MRT Ready-image draw to the non-Ready SampleProxy path |
| `BB_READY_VALUE_REGISTRY` | =shadow (default off, with BB_V2_READY): the by-value T#/S# registry runs beside the command-processor admission scan and changes no decision; it derives each T#/S# Ready specialization from the resolved sharp words, caches it (growing, never evicting) together with the GPU registration memo keyed by table epoch/invalidation epoch/written-target generation/registration sequence, registers the CP's CB/DB render targets once per changed register signature, and prints hit rate, derivation mismatches, lookup cost and unique counts per window; off adds only cached-bool checks and no table work to the scan |
| `BB_READY_WAIT_PIPE` | on by default since 2026-11-21, =0 disables (with BB_V2_READY_TRAP_TABLES): a trap write that finds the draw pipe busy (a draw committed but not recorded yet, so its reads are not in the table; this includes the case where the newest matching read found is an older draw the GPU already finished) asks the producer for an ordered flush task and waits for it before looking again and lifting the trap; =0 keeps the old early return that let the store land under a draw still being recorded |
| `BB_RECORDER_SESSION_PACK` | =0/1 (default 1): consolidate per-draw GameVkDirect recorder toggles into GameThreadCtx u64 session_flags and skip redundant open-span FillPassTransform/ReadyCompactPassPush memcmp in the translation layer; =0 restores per-call checks |
| `BB_RECORD_DRAW_DELTA` | =0/1 (default 1): incrementally update only dirty-SGPR roots, V# slots, nested SRTs, and pulled vertex attributes in ReadyGpuDrawRow via FlatRowDepMap instead of rebuilding the entire row; =0 always runs full BuildFlatRow on UD changes |
| `BB_REGS_FULL_RESET` | set: the whole register file reset, as before |
| `BB_RENDER_RESOURCE_CACHE_MB` | =N (160: the game's own): the game's render resource cache size |
| `BB_REPAIRED_DRAWS` | =1: repaired command buffers still draw |
| `BB_REPAIRED_WAIT_MS` | =N (default 500): waits of repaired command buffers give up after this |
| `BB_RESOLVE_WORKERS` | =N (0-4, default 0): threads that check and copy draw resources (stage 2) |
| `BB_RING_CONTENT_DEDUP` | =0: off (default on): hash small stage-A constant-ring misses with XXH3_128bits to reuse identical earlier ring slices |
| `BB_RING_DEDUP` | =1/0: force on/off (default: on discrete GPUs, off integrated): constants already in the constant ring with the same bytes bound there again, not copied over the bus once more |
| `BB_RING_MEMO` | =1/0: force on/off (default: on discrete GPUs, off integrated): a small read-only guest range copied into the constant ring again without hashing or copying when nothing changed it since its last copy |
| `BB_RING_MEMO_SLOTS` | =2^n: slots of the BB_RING_MEMO table (default 4096) |
| `BB_RT_OVERLAP_EVICT` | =0/1 (default 1): immediately evict unbound cached render/depth targets on incompatible layout/tiling or sub-range pool recycling overlap instead of waiting TicksBeforeRemoval |
| `BB_RT_SKIP_STALE_REUPLOAD` | =0/1 (default 1): skip re-uploading stale guest RAM over live GPU-written tiled render/depth targets when CPU allocator metadata touches recycled SystemShared pages |
| `BB_RUNTIME_ADAPTIVE_MUTEX` | =0/1 (default 1): use PTHREAD_MUTEX_ADAPTIVE_NP for PS4 normal/adaptive mutexes and short 24-iter pause+trylock spin before futex wait; =0 disables |
| `BB_RUNTIME_FAST_SYNC` | =0/1 (default 1): per-semaphore locks with O(1) ID lookup, per-thread cached condition variables, cached BB_TRACE_SEMA, gated sync stats counters, and waiter-gated event-flag broadcasts in PS4 sync HLE; =0 restores legacy global-lock and stats behavior |
| `BB_SCALED_GRAPHICS_HEAPS` | =0/1 (default 0): use legacy proportional (pixels/1080p-1)/3 graphics heap scaling instead of full 3952/2560 MiB heaps above 1920x1080 |
| `BB_SCENE_COPY_PROXY` | =0: disable proxy-to-proxy image copies in SceneTargets |
| `BB_SCENE_DEPTH_PROXIES` | =0: depth images read at the native size, not as reduced proxies |
| `BB_SCENE_ENV_RESET_FIX` | =0/1 (default 1): reset cached last scene_size and target_scale in GameVkDirect::InvalidateScenePassEnv() when SceneTargets resizes back to native resolution (prevents stale scaled configured_scene_scale from rejecting all scene D1 spans with scale_or_scene mismatch); =0 keeps legacy sticky last scene scale |
| `BB_SCENE_MIP_BIAS_OFFSET` | =offset (default -1): FSR scene mip bias offset, 0: the ratio alone |
| `BB_SCENE_PROXIES` | =0: the scene at the game's own size whatever the output (no reduced proxies) |
| `BB_SCENE_PROXY_EPOCH_FIX` | =0/1 (default 1): bump VideoCore::ImageStateEpoch only on first scene_proxy false->true transition in SceneTargets::Get/CopyProxy (prevents ~60/frame D1 execute epoch rejects under Reduced()), and treat <=8px patch-aligned hybrid scene sizes as native_scene; =0 restores unconditional per-Get epoch bumps |
| `BB_SCENE_SAMPLE_DEPTH` | =0: do not sample depth proxies in shaders |
| `BB_SCENE_STENCIL_ZERO` | =0: no depth proxies where stencil export is missing, the scene stays native |
| `BB_SCENE_UPSIZE` | =0: a scene larger than native drawn at the native size |
| `BB_SCENE_WITHOUT_UI` | =0: cinematics without a UI pass are not finished as scenes |
| `BB_SCHED_AVOID_DIRECT_SYNC` | =0/1 (default 1): record debug markers asynchronously via Scheduler::Record, leave sticky direct_segment command buffers before and kick chunk handoff after FlushPendingGameVkSpans so span batches record on bb:VkRecorder instead of bb:GpuComm, and count only blocking SyncRecording transitions in recorder syncs in the translation layer; =0 restores legacy CommandBuffer sync counting |
| `BB_SCHED_CLEAR_NORM` | =0: keep an open render pass's clear flags in the scheduler's stored state (default: zeroed once the pass began, so a later identical state loads instead of clearing again) |
| `BB_SCHED_KEEP_UNUSED_COLOR_PASS` | =0/1 (default 1): keep an open N-color dynamic render pass (and its writable depth layout) open across clear-free depth-only draws with 0 or unbound null-view color slots when VK_EXT_dynamic_rendering_unused_attachments is supported; =0 ends the color pass |
| `BB_SEED_DIRTY_PAGES` | =0/1 (default 1): copy only dirty 64-byte register cache lines on GameVkDirect seed-cache misses instead of full sizeof(Gcn::Regs) memcpy, with full reset on CLEAR_STATE or base epoch changes in the translation layer; =0 restores full memcpy |
| `BB_SHADER_MERGE_LOAD_MS` | =N (default 64, 0: no per-frame merging): milliseconds a loading frame (draws/frame < 600) spends merging imported shader recipes |
| `BB_SHADER_MERGE_MS` | =N (default 2, 0: no per-frame merging): milliseconds a frame in a level spends merging imported shader recipes |
| `BB_SHADER_PRECOMPILE_ASYNC_LIBS` | =0/1 (default 1): on a warm gpl_spirv_cache.bin start with BB_SHADER_PRECOMPILE_LIBS=0, warm remaining uncompiled GPL stage libraries in a low-priority background thread (nice +10); =0 skips background warming |
| `BB_SHADER_PRECOMPILE_CANONICAL_STATE` | =0/1 (default 1): synthesize scanner graphics modules with the profile-supported canonical FP32 modes and inferred position exports and FrontFacing, and key them with their actual Ready layout. Set 0 for the previous scanner defaults |
| `BB_SHADOWS` | =1: shadow copies of written buffers on discrete GPUs |
| `BB_SHADOW_FAST_NON_UD` | =0 (default 1): fast-path IndexBase and unchanged SetContextReg/SetUconfigReg/SetConfigReg writes in ApplyToShadow1Pass without per-packet env queries, program address loads, or kRegDirtyInfoTable lookups; =0 uses generic path |
| `BB_SHADOW_SH_UD_FAST` | =0 (default 1): fast-path PS/VS user_data SetShReg writes (0x2C0C..0x2C1B, 0x2C4C..0x2C5B) in ApplyToShadow1Pass without per-packet env queries, program address checks, or kRegDirtyInfoTable lookups; =0 restores generic register loop |
| `BB_SKIP_EMPTY_DRAWS` | =1 (experiment): draws that write nothing are left out |
| `BB_SKIP_NOOP_DRAWS` | =1: draws without effect left out (#352, no gain measured) |
| `BB_SKIP_UNUSED_PREP_INPUT` | =0/1 (default 1): run HostPrep row assembly first in RecordDrawCore and omit 384-byte ReadyGpuPrepInput writes and FlushInputs on chunks fully satisfied on host; =0 always writes ReadyGpuPrepInput |
| `BB_SMALL_READS_IN_PLACE` | =1 / 0: small read-only buffers read in place instead of copied per draw (default: on integrated GPUs) |
| `BB_SNAPSHOT_MATCH_FAST` | =1 (default) / =0: short-circuit equal register words before bitfield unpacking in SnapshotMatchesWrittenStaticsImpl (=0 restores full unpack) |
| `BB_SOUND_HACK` | =0: saves left untouched (no sound settings fix) |
| `BB_SPAN_ADMIT_FRAME_START` | =0/1 (default 1): publish the live frame jitter phase via PublishGameVkDrawEnv immediately in Rasterizer::OnFrameStart so opening draws of a frame's first scene pass are not rejected by env.frame != BbStats::gpu_frames; =0 disables |
| `BB_SPAN_DELTA_BITSET_V2` | =0/1 (default 1): bitset-only SpanDeltaTracker::RecordWrite/RecordCompactRangeFast/CommitDraw (eliminates pending_compact_list_ and per-dword UserData delta loop); =0 uses legacy pending_compact_list_ |
| `BB_SPAN_DELTA_COMPACT` | =0/1 (default 1): accumulate open-span register deltas in SpanDeltaTracker directly in a 1792-word compact value table and 28-word dirty bitset on GXWorker in the translation layer instead of growing per-draw pending and committed write vectors; =0 restores legacy vector accumulation |
| `BB_SPAN_NO_UNBOUND_EVICT` | =0/1 (default 1): retain live unbound RecordedSpan entries in hash-mixed SpanBucket stripes in FIFO order instead of overwriting same-address ring rollovers or 128-entry stripe caps before GpuComm consumes them; =0 restores overwrite eviction |
| `BB_SPEC_MATCH` | =0: shader specializations always built and compared |
| `BB_SRT_MATERIAL_CACHE` | =0/1 (default 1): validate external SRT table roots via 64 KiB ChunkEpoch stamps in LastDrawToken and cache material descriptor hashes in a 256-slot GameThreadCtx SrtMaterialCache; =0 recomputes ComputeMaterialDescriptorHash per SRT draw |
| `BB_STAGE_MEMO` | =census/verify/1 (default off): stage A replays a v2 stage's constant bindings and pending reads when the same program has the same user data and nothing changed the checks since (same tick, generations, no GPU write noted); census counts, verify compares with the full path |
| `BB_STAGE_PRIORITY` | =0 (default) / 1 / 2: draw stage thread priority off / above normal / highest |
| `BB_STAGING_KEEP_MB` | =N (default 512): upload staging kept when idle |
| `BB_STAGING_VRAM_IDLE_MS` | =N (default 3000): VRAM staging given back after this long unused |
| `BB_STREAM_BUFFER_MB` | =N: stream buffer size |
| `BB_STREAM_SUBMIT` | =1 (experiment): while a guest submission's decode runs long, the work recorded so far goes to an idle GPU at a PM4 packet boundary (no waiting for the submission's end) |
| `BB_STREAM_SUBMIT_US` | =N (default 300, clamped to 50..1000000): microseconds of decoding without a submission before BB_STREAM_SUBMIT checks the GPU |
| `BB_SUBMIT_AHEAD` | =N (default 2): a frame's first submissions go straight to the GPU |
| `BB_SUBMIT_COALESCE` | =1 (default 0, opt-in): coalesce libSceGnmDriver submission boundaries and track GPU-written labels lock-free in SubmitCoalescer without empty CPU signal callbacks |
| `BB_SUBMIT_COALESCE_IDLE_MIN_UNITS` | =192 (default): minimum accumulated work units in the open tick before SubmitCoalescer probes scheduler.IsFree for an idle flush |
| `BB_SUBMIT_COALESCE_MAX_UNITS` | =768 (default): upper bound on recorded work units (draws + dispatches) per open Scheduler tick before SubmitCoalescer forces a Flush |
| `BB_SUBMIT_COALESCE_MAX_US` | =6000 (default): maximum microseconds an open tick with unflushed GPU labels or work may stay deferred before anti-spin-wait Flush |
| `BB_SUBMIT_COALESCE_MULTI` | =1 (default 0, opt-in): drain ready DirectSubmitBatch bursts on bb:VkSubmit into a single multi-batch vkQueueSubmit2 under one SubmitLock with a single post-burst timeline harvest and event-driven sleep below kHarvestWatermark; =0 keeps single-batch submission |
| `BB_SUBMIT_GAPS_CUT` | =0/1 (default 0): opt-in; raise busy-GPU SubmitForSignalsNow interval from 2 ms to 8 ms when 2+ submissions are already in flight, coalesce draining flushes and SignalDecodedFrames with AfterBatch SubmitDone, and skip empty WaitForWork flushes; =0 restores legacy 2 ms HonestLabels flush timing |
| `BB_SUBMIT_LABELS_LOCKFREE` | =0/1 (default 1): record GPU-written labels in SubmitCoalescer lock-free seqlock table and skip empty PublishSignals calls without enabling BB_SUBMIT_COALESCE submission deferral; =0 uses SignalAfterGpu mutex queue |
| `BB_SUBMIT_LATENCY_BOUND` | =0/1 (default 0, opt-in): publish each completed vkQueueSubmit2 slice prefix immediately via NoteSubmitted and RunSubmissionDeferredBatch outside QueueMutex/submit_mutex, bound DirectSubmitPool burst size when GPU in-flight depth <= 1 or urgent waiters are blocked, fast-skip BbCopy::WaitAsync when no async copies are active, and apply narrow semaphore wait stage masks in QueueSubmitBatch; =0 keeps end-of-series publication |
| `BB_SUBMIT_LOCK` | =frame: a frame's last submission decoded under the lock |
| `BB_SUBMIT_ORDER` | =1: a timeline tick, the submit callback and the ordered submission that signals it under one lock (two producers otherwise may enqueue their submissions in the other order than they took their ticks: the queue signals a lower value after a higher one) |
| `BB_SUBM_CONSTS` | =1: small read-only constants are not copied into the constant ring but read in place until the submission's EOP (integrated GPUs, needs BB_LAYER_MEMORY; old binder only); =shadow: the copy stays, a sample of the copied bytes is compared against guest memory at bind time and at the submission's EOP, summary every 5 s; default 0 |
| `BB_SWAPCHAIN_IMAGES` | =N: swapchain images |
| `BB_TAA_RESIZE_FIX` | =0/1 (default 1): publish true guest scene dimensions (SceneTargets::Native()) into ScenePassEnv instead of proxy dimensions when proxy != guest, and invalidate ImageStateEpoch, V2Ready::ImageRebindGeneration, and ScenePassEnv on live SceneTargets::SetSize(); =0 restores legacy scene_size publication without resize invalidation |
| `BB_TARGET_VIEW_DIR` | =0/1 (default 1): publish resolved render and depth targets into the lock-free TargetViewDirectory so worker command streams in the translation layer resolve SET_CONTEXT_REG target switches inline; =0 disables directory publication and lookups |
| `BB_TEXTURE_HELPER` | =0 / 1: spinning texture helper thread (default: with cores to spare) |
| `BB_TEXTURE_UPLOAD_MB_PER_FRAME` | =N (default 32, 0 off): texture bytes uploaded a frame before new textures start small |
| `BB_TEX_DUMP` | =1: write each guest texture once per key into <user>/texture_dump (<key>.dds) for making replacements |
| `BB_TEX_REPLACE_DIR` | a folder of replacement files itself, instead of the mods' textures/ folders (tests, one pack) |
| `BB_TEX_STATE_FAST` | =1: a texture set bound again skips transitions of images already wholly in the sampled state |
| `BB_TILE_BIND_VRAM` | =0: tiled data read in place over the bus instead of from a VRAM copy |
| `BB_TIMELINE_POLL_US` | =N (default 50): timeline semaphore poll interval |
| `BB_UI_KEEP_DISPLAY_REDIRECT` | =0/1 (default 1): keep UI-only display redirect across frames without UI redraws until guest draws to a non-display target or starts a scene; =0 resets display_redirect every frame |
| `BB_UNIFIED_MEMORY` | =1 / 0: treat the GPU as unified memory or not (over the device type) |
| `BB_V2_ACCESS_WORDS` | =1 (default 0): a multi-dword buffer or scalar load/store of the plain V# path addresses its words with one dword index plus the word offset (index+i, the old translator's form) instead of shifting a byte address per word ((address+4i)>>2); the driver then sees adjacent dwords and widens them into one buffer_load_dwordx4 / buffer_store_dwordx4 instead of four dword accesses, and the module carries one byte-to-dword conversion per access instead of one per word. Values are the same bits as before for the dword-aligned accesses the instruction set defines; an unaligned multi-dword access (not defined by the hardware) reads the dword index's words, as the old translator did. The page-table and Set 2 readers keep their per-word bounds checks |
| `BB_V2_AUTO_WAVE32` | =1 (default 0, with BB_SHADER_V2=on): compile and run v2 modules and pipelines with a 32-lane subgroup (Wave32) on stages where the driver supports requiredSubgroupSize=32 when static IR/plan analysis proves the program has no 64-lane dependencies; wave-dependent shaders stay on Wave64 |
| `BB_V2_AUTO_WAVE32_LOCAL` | =1 (default 0, with BB_V2_AUTO_WAVE32=1): a vertex or fragment program whose only 64-lane dependency is per-lane predication may run with a 32-lane subgroup: the compare's mask is built with OpGroupNonUniformBallot and every transitive reader tests this lane's bit (lane selects, lane regions, memory/export guards, local QuadMask, bitwise combinators). A wave-wide reader keeps Wave64: the scalar mask branches (Vccz/Vccnz/Execz/Execnz), a scalar mask count (S_BCNT1/S_FF1), a mask in a phi, cross-lane value exchange (read/write/read-first lane, mbcnt), GDS append/consume, shared memory, indirect branches, tessellation/geometry stages and compute |
| `BB_V2_AUTO_WAVE32_SELECTIVE` | =1 (default 0, with BB_V2_AUTO_WAVE32=1): for fragment programs, only select Wave32 when static IR/plan heuristics indicate a benefit (lifted divergent control flow, multi-MRT exports, or high VGPR/instruction pressure); cheap uniform passes stay on Wave64 |
| `BB_V2_BINDLESS_ALL` | =0 (default 1, with BB_V2_BINDLESS=1): 1-D/3-D/cube and integer sampled images get their own set-1 arrays too, instead of a per-draw set-0 descriptor next to the stage's bindless images; =0 restores the step-1 forms (plain 2-D float, 2-D array, depth compare) |
| `BB_V2_BIND_TABLES_FAST` | =0/1 (default 1): hoist per-thread MappedRangeThreadCache and Orbis virtual-address mask lookup once per V2BindTables::Resolve call with inline MRU interval checks in the translation layer; =0 restores per-check TLS and contributor mask queries |
| `BB_V2_BIND_TABLES_FAST_V2` | =0/1 (default 1): zero-TLS-guard MappedRangeThreadCache, early pure-SGPR exit, inline sorted-range check, and contiguous nested-SRT fast path in V2BindTables::Resolve; =0 uses legacy V2BindTables::Resolve path |
| `BB_V2_BRANCHLESS_TABLE_LOAD` | =0/1 (default 0, opt-in): emit branchless OpSelect+zero_bda table loads and vec4 OpStore in EmitVertexMotion in shader/v2 |
| `BB_V2_CANONICAL_FS_INPUTS` | =0/1 (default 1): prune unreferenced fragment system entry VGPRs (dead FrontFacing, Ancillary, SampleCoverage, FragCoord tail) and dead SPI_PS_INPUT_CNTL slots in BuildFragmentStageInfo and SynthesizeCanonicalFragmentStageInfo; =0 hashes raw register flags |
| `BB_V2_CANONICAL_VERTEX_INPUT` | =0/1 (default 1): prune unreferenced vertex fetch attributes, dead v1..v3 num_input_vgprs and step rates, dead POS1..3 export map slots, and normalize numeric-class-equivalent NumberFormat and hardware-VFETCH default swizzles; =0 hashes raw fetch state |
| `BB_V2_CFG_STRUCT_OPT` | =0 (default 1): disable general loop-guard continuation recovery in BuildStructured and self-identity Phi store elision in state-machine fallback |
| `BB_V2_COMPUTE_FORMATTED` | =0/1 (default 1): decode and encode Compute BUFFER_LOAD_FORMAT_*/BUFFER_STORE_FORMAT_* data/number formats and DST_SEL from V#[3] at runtime so 1 Compute SPIR-V serves all runtime buffer formats and ShaderScanner can precompile all formatted-buffer Compute shaders; =0 restores per-V#-format Compute specialization |
| `BB_V2_COND_WAVE_SYNC` | =0 (default 1): always emit SplitComputeWave LDS phase counters, entry workgroup barrier, and full wave64_scratch reservation on subgroup32 compute dispatches even when the program performs no cross-half lane exchange or dynamic ballot |
| `BB_V2_CUBE_DUMMY` | =0/1 (default 1): bind a shared six-face black image for 1x1 RGBA8 placeholders in cube sampling slots and omit subset variants from startup precompile |
| `BB_V2_DEFER_LANE_SELECT` | =0 (default 1 for every game; a game profile may turn it off): in a divergent block with no EXEC write and no cross-lane read, one lane select per written VGPR at the block end instead of one per write |
| `BB_V2_DIRECT_BINDLESS_FAST` | =0/1 (default 0, opt-in): write resolved ReadyGpuDrawRow active prefixes directly into mapped ready_row[slot] from DirectBindlessTemplateCache or host BuildFlatRowImpl, bypassing the PrepInput, WitnessMix, compute SlotChunk pre-dispatch, and NoteDrawChunkTicksImpl in the translation layer; =0 restores the standard V2Ready prep path |
| `BB_V2_DIRECT_BINDLESS_LAZY_BARRIER` | =0/1 (default 1): rely on V2DirectBindless::FlushBatchHostWriteBarrier instead of setting span.has_indirect_barrier on every DirectBindless span, preserving open render passes and skipping redundant barriers when host rows are cached; =0 sets has_indirect_barrier |
| `BB_V2_DYNAMIC_SAMPLER` | =0/1 (default 1): lower untraced or VGPR/partially dynamic S# sampler operands in V2 graphics shaders via Ready Set-2 sampler lookup or Set-0 fallback sampler in the translation layer; =0 refuses dynamic samplers |
| `BB_V2_DYNAMIC_SCENE_JITTER` | =0/1 (default 1): bind the scene jitter buffer as a descriptor so cached vertex shaders contain no session-specific address. Set 0 to bake the address |
| `BB_V2_DYNAMIC_USER_CLIP_PLANES` | =0/1 (default 1): load the six PS4 user clip-plane equations from draw data. The vertex module key retains the enable mask. Set 0 to bake coefficients into the module |
| `BB_V2_EXPORT_F16_DIRECT` | =1 (default 0): a compressed EXP whose data is a V_CVT_PKRTZ_F16_F32 pair exports the pair's two float sources directly when the attachment's SPI_SHADER_COL_FORMAT is ABGR_FP16 (R16G16B16A16Sfloat and the like), instead of packing to f16 and immediately unpacking back to f32. The SPIR-V keeps the unpack arm behind the format specialization constant, so UNORM16/SNORM16 exports keep the old decode; with ABGR_FP16 the driver folds the dead arm away. The guest pack's round-to-zero is not reproduced for a float attachment (the attachment stores the source floats), which is what the v1 frontend emitted |
| `BB_V2_EXTENDED_IMAGES` | =0: keep 1D/1DArray/3D/Cube and integer images on the old shader backend |
| `BB_V2_FAST_SPLIT_BALLOT` | =0 (default 1): revert SplitComputeWave dynamic WaveBallot from the 1-rendezvous 3-slot LDS ring back to the 3-rendezvous atomic-exchange path |
| `BB_V2_FLAT_RESOLVER` | =0 (default 1, with BB_RESOLVE_WORKERS): disable building a v2 stage's flat user-data record on a resolve worker; stage A copies it into the constant ring instead |
| `BB_V2_FLAT_ROW_CHUNKS` | =0 (default 1): collect deduplicated 64 KiB read chunks directly inside BuildFlatRow/UpdateFlatRowDelta and HW-VB resolve so bb:GpuComm publishes span chunk ticks without re-walking guest V# descriptors; =0 falls back to NoteDrawsBatch |
| `BB_V2_FRONTEND_CACHE` | =0 (default 1): disable the thread-safe bounded v2 FrontEnd cache (decode, CFG, dominators, loops, structure, SSA IR and resource plan keyed by guest code hash and exact word comparison) |
| `BB_V2_GATHER_OPT` | =0 (default 1): disable dead-channel pruning in level-zero gather emulation and native OpImageGather specialization on single-mip views |
| `BB_V2_GPU_FLAT_PREP` | =0/1/verify (default 0, with BB_V2_READY, BB_V2_READY_TSHARP_INDEX and BB_V2_READY_FLAT_ROOTS): Ready draws take a compact 52-byte push block (48 bytes of pass constants plus a 4-byte draw row id) and a compute shader builds the per-draw row in device-local memory before the pass opens: flat roots, V# slots, T#/S# bindless indices and user data come from an immutable per-pipeline plan, the draw's input record and the same Set 2 tables the graphics modules read. The graphics module then reads user data, indices and flat arguments from the row through PhysicalStorageBuffer. =verify also builds the CPU row, has the compute shader compare every word and prints gpu_flat_mismatch (0 expected). Requires a compute pipeline and buffer device addresses; off keeps the pushed-block paths |
| `BB_V2_GPU_FLAT_PREP_NARROW` | =0/1 (default 0, experiment, with BB_V2_GPU_FLAT_PREP): the barrier after the prep dispatch waits only for the graphics stages of the plans whose rows the dispatch writes (the union over the dispatched prefix of a pass batch, or the one plan of a single draw), instead of eAllGraphics. The mask is the plan's stage mask, so it includes every graphics stage present (a tab without Ready reads only widens it); values are unchanged, and an unknown mask keeps eAllGraphics |
| `BB_V2_GPU_FLAT_PREP_SINGLE` | =0 (default 1, with BB_V2_GPU_FLAT_PREP; the BB_V2_READY=full preset sets it to 0 since 2026-11-23): keep the single-draw compute dispatch a Ready draw recorded outside an open render pass takes; =0 builds that draw's host row on the recording CPU instead. A thin pass then pays no compute dispatch and no two full pipeline barriers for one row; a pass replay batch (BB_PASS_RECORD_SKIP / BB_GAME_VK_DIRECT) is not affected. On Bloodborne D0 the prep dispatches were the largest Ready cost outside the shaders (2026-11-23 profile): =0 measured 24.30 -> 27.43 FPS on the Deck and verify was clean on 287824 words |
| `BB_V2_GRAPHICS_DYNAMIC_BDA` | =0/1 (default 0, opt-in): lower read-only dynamic Constant and Buffer accesses in non-Ready V2 graphics shaders through the BDA page table in the translation layer; =0 refuses plan_dynamic |
| `BB_V2_GS_RING_OFFSET_FIX` | =0/1 (default 1): treat copy_shader attr_map keys in BuildGeometryConfig as copy-shader byte offsets (ring_vertices * 64 per component, output_vertices * dwords_per_vertex * 64 per stream) instead of scaling by 16 a second time; =0 restores the legacy * 16 scaling |
| `BB_V2_IMAGE_MODS` | =0 (default 1): refuse v2 programs whose image samples carry coarse derivatives (_CD) or a LOD clamp (_CL); the default lowers them, exactly as the v1 frontend does (Grad for _CD, the clamp VGPR consumed without a MinLod operand) |
| `BB_V2_INSTANCE_MOTION` | =0 (default 1): instanced draws of a v2 program with a world matrix per instance and no bones keep their object motion history by the hash of the instance's world matrix, not by instance index and count; a hash seen last frame in a program without a procedural vertex offset is static (camera vectors), with one (wind) it loads its own slot of last frame's positions |
| `BB_V2_INSTANCE_QUANTIZE` | =0 (default 1): an instance world matrix is hashed after its translation is rounded to 1/1024 and its 3x3 basis to 1/4096, so the CPU's 1-3 ULP rebuild of a static matrix (and -0.0) keeps the same identity; a real move of >= ~2 mm changes it. =0 hashes the raw bytes |
| `BB_V2_JITTER_SHADER` | Move temporal upscaler scene jitter into the v2 vertex shader (clip.xy += ndc_jitter * clip.w after object motion) via a per-pass BDA uniform buffer and decouple Stage A from per-draw scene/camera probing (=1 on, default 0; turns on automatically with BB_GAME_VK_DIRECT=1 unless set to 0). |
| `BB_V2_LANE_REGIONS` | =0 (default 1 for every game; a game profile may turn it off; with BB_V2_DEFER_LANE_SELECT): a stretch's vector-only instructions run inside a structured if on the lane's EXEC bit; its register merges become OpPhi instead of selects. Instructions that need the wave together (barriers, subgroup ballots such as the VOP2 carry and GDS append, cross-lane reads, EXEC writes) end the region and keep the select path |
| `BB_V2_LOCAL_PREDICATE` | =1 (default 0, with BB_SHADER_V2=on): eliminate Op::Ballot and 64-bit mask combinators for per-lane predicates whose transitive uses are all local (LaneMask, LaneSelect); rewrites them to per-lane Type::U1 booleans and Op::Select |
| `BB_V2_MATERIAL_MEMO` | =0 (default 1): disable the v2 fragment stage's material bundle cache: the bindless image and sampler indices of a whole stage are reused while its SRT table pointers and their ChunkEpoch or stage A's snapshot, the draw state and the texture cache generations are unchanged |
| `BB_V2_MEM_LIVE_WIDE` | =0 (default 1): emit all words of scalar and buffer multi-dword loads even when destination components have no live consumers |
| `BB_V2_MODULE_KEY_CACHE` | =0 (default 1): cache the 18-flag ShaderV2 codegen bitmask by (env_epoch, game_hints) and memoize ShaderV2ModuleKey per compute ModuleEntry in the translation layer |
| `BB_V2_MULTISTAGE` | =0 (default on, with BB_SHADER_V2=on): the LsHs (local+hull+domain) and EsGs (export+geometry) configurations are translated as a whole v2 pipeline, all stages or none; a motion-vector draw or a mod injection keeps the old modules |
| `BB_V2_PASS_IMAGE_FAST` | =0 (default 1, with BB_V2_TEX_SET_MEMO / BB_V2_MATERIAL_MEMO): disable the O(1) hit of a v2 image set or material bundle already validated in the open render pass: while the render-pass serial and the image-state epoch are unchanged, a repeated bind skips the per-image layout, target, upload and range-generation checks (a layout transition, upload progress, a target/redirect flag or a CPU write into the image bumps the epoch) |
| `BB_V2_PLAN_RING` | =0 (default 1): disable indexing a v2 stage's ring entries by its plan descriptor even when the stage still has an old buffer list (the legacy buffer walk is skipped; stage B binds by descriptor index) |
| `BB_V2_PULL_OPT` | =0 (default 1): disable 32-bit index*stride fast path and miss-only V# SGPR pointer assembly in Ready vertex pulling |
| `BB_V2_PUSH_DEDUP` | =1 (default 0): deduplicate per-slot v2 set-0 descriptor and push-constant words per command buffer; its bookkeeping cost more than the writes it saved (4.63 vs 4.18 us per packet in a 4-run ABBA) |
| `BB_V2_READONLY_SSBO_DECOR` | =0/1 (default 0, opt-in): decorate read-only SSBOs with NonWritable and internal tables with Restrict in shader/v2 for RDNA2 scalar cache |
| `BB_V2_READY` | =0/1/verify/measure/full (default 0, with BB_SHADER_V2=on): experimental read-only VS/PS Ready path; raw user data and GPU guest-VA/Set 2 reads replace stage-A constants and stage-B descriptors; CE, nested/unbounded SRT, formatted/writable resources, indirect draws, game jitter and pass workers retain the old path (pass workers only with BB_PASS_LIGHT, its S1 experiment); verify counts GPU table misses; =full is the maintained preset of the functional Ready switches (no diagnostics, experiments or extra worker threads; the set is in gpu/shim/bb_env.h) and an explicitly set BB_V2_READY_* variable overrides it |
| `BB_V2_READY_ADMIT_FAST` | =1 (default off, with BB_V2_READY_ADMIT_RECORD=1 and BB_V2_READY_SCAN_OFF_CAPTURED=1): the fold keeps only what the record admission reads (the SPI_SHADER_PGM and USER_DATA_xS words; no context, uconfig, index or draw registers), collects a contiguous T#/S# as one chunk range instead of one chunk per word, and the by-value registry answers a draw's T#/S# from a per-thread memo of the pure derivation whose registration memo is still checked against the current epoch; off is the old walk, byte for byte |
| `BB_V2_READY_ADMIT_RECORD` | =shadow/=1 (default off): the Ready admission verdict computed from the libGnm record (BB_GNM_READY_CAPTURE_PASS's stream) instead of the PM4 scan; the record carries both stages' user data and valid/libGnm-write masks, the verdict repeats the scan's evaluate_variant checks against the published Ready variants and the value tables, and stage B joins it with the scan's own decision (admitted / refused class) per packet and submission stamp; =shadow is the step 3a-2 dry run (reports agree / false-admit / false-refuse / unscored, the draws whose final pipeline carries gnm_unadmitted and that the record would admit, and both sides' cost); =1 with BB_V2_READY_SCAN_OFF_CAPTURED=1 publishes the verdict as the draw's admission slot, so stage A reads it instead of waiting for a scan (step 3b); neither mode changes the pipeline selection beyond the admission it reports (also turns the Ready pass capture on) |
| `BB_V2_READY_ADMIT_WORKERS` | =N (1-8, default off, needs BB_V2_READY_ADMIT_RECORD=1 and BB_V2_READY_SCAN_OFF_CAPTURED=1): the fold keeps only each draw's admission inputs and hands them to N worker threads; the workers compute the verdict, publish the admission slot and the compact record (per-thread memo, per-image registry under its mutex) and settle the submission's record note and done signal in submission order. Stage A's BeginDraw then waits for the draw's decision as with BB_V2_READY_STITCH_OVERLAP; a draw whose verdict does not arrive goes the plain path. Off keeps the verdict on the fold thread, byte for byte |
| `BB_V2_READY_ALIGNED_FAST` | =0/1 (default 1): use cached ReadyZeroBda in ReadyWordAt, skip unaligned byte-spill branches for 4-byte-aligned GCN SMRD scalar loads, and resolve one 64 KiB page walk per in-page ReadyReadWide run instead of per-dword walks; =0 restores legacy unaligned expansion |
| `BB_V2_READY_BARRIER_FIX` | =0/1 (default 1): enable general V2Ready/GameVkDirect image write-to-read barrier flushing, non-read-only Runtime::Transit written-target tracking (ClearImage/CopyImage/ResolveImage/compute storage writes), attachment write bits in TransitionRequired, backing-promotion invalidation, and PreparePass across suspended KeepOpen passes even when BB_IMAGE_DCC_RT=0; =0 restores legacy BB_V2_READY_DCC_FIX-only gating |
| `BB_V2_READY_BDA_CONST` | =0/1 (default 0, with BB_V2_READY): every read-only PhysicalStorageBuffer load is emitted through a one-member Block whose member is NonWritable, so the driver may treat it as a constant read (its scalar path when the address is wave uniform) instead of a possibly written vector load. Addresses and loaded bytes are unchanged; changes the module, so it is part of the stage state |
| `BB_V2_READY_B_GATE_DEFER` | =0 (default 1): disable it. Default on: the Ready gate prepares only for an epoch change or when this draw's required table sequence is not published yet; other pending work (barriers, admissions, modified targets, page-table copies) is left to the dynamic-state PreparePass, which still runs before the draw is recorded |
| `BB_V2_READY_B_SKIP_IDLE` | =1 (default 0): V2Ready::PreparePass runs at a render-pass start only when the pending-work or epoch flags say there is something to publish, instead of on every new pass |
| `BB_V2_READY_B_STEP_GATE` | =0 (default 1): disable it. Default on: each V2Ready::PreparePass step runs only when its own cheap pending flag says it has work: the page table when the layer has pending maps/traps/uploads, Ready publication when a TId/SId admission or a modified/written image waits, the dirty-table flush when a bucket or the epoch changed |
| `BB_V2_READY_B_VERTEX_TRIM` | =0 (default 1): disable it. Default on: a pulled Ready vertex draw skips the per-draw in-place-stream list reset (only the in-place diagnostic reads it); the vertex-buffer count is still reset so a stale binding cannot rebase firstVertex |
| `BB_V2_READY_CE_FINE` | =0/1 (default 1): track Constant Engine dumps at 64-byte line granularity even when BB_GNM_LIB_ADMIT_CONTRACTS=0; =0 restores 64 KiB chunk tainting |
| `BB_V2_READY_CE_RANGE` | =1 (default 0, with BB_V2_READY, only while the Ready range table is live - BB_V2_READY_WRITE_WAIT=1 and no BB_PASS_POOL=stream; otherwise ignored, the old whole-packet wait stays): a constant RAM dump waits for the newest queued Ready draw whose recorded read ranges (SRT roots, constants, V# buffers, vertex pulls) overlap the dumped bytes, not for the tick of the newest packet with a Ready stage; an unresolved read still waits for that whole packet |
| `BB_V2_READY_CE_RING` | =0/1 (default 0, with BB_V2_READY, BB_V2_READY_FLAT_ROOTS and !UseDrawPipe()): snapshots Constant Engine dumps (DumpConstRam) into a versioned host-visible ring and redirects Ready/D1 constant-only roots to the immutable snapshot BDA so subsequent dumps do not wait for in-flight GPU draws |
| `BB_V2_READY_CHUNK_TICKS` | =0 (default 1): track Ready draw reads in a flat 16M-slot 64 KiB chunk_read_tick mmap(MAP_NORESERVE) table with 16-slot per-thread deduplication and lock-free KnownGpuTick checks |
| `BB_V2_READY_CPU_DIRTY_NOTIFY` | =0/1 (default 1): notify V2Ready::NoteImageModified when TextureCache::InvalidateMemory marks an image CpuDirty so CPU-updated textures (such as font glyph atlases) refresh immediately on the V2Ready/D1 path; =0 restores legacy delayed refresh |
| `BB_V2_READY_DCC_FIX` | =0/1/auto (default auto: 1 when BB_IMAGE_DCC_RT=1, else 0): flush queued image layout/DCC barriers in V2Ready::PreparePass, PublishReadySubmissionInOrder, and FlushPendingGameVkSpans, notify V2Ready/MaterialMemo on EnsureBackingUsage/SetBackingSamples, track non-read-only Runtime::Transit layouts as written targets, match FSR 3 GENERIC_READ color layouts to SHADER_READ_ONLY_OPTIMAL, and include attachment writes in TransitionRequired; =1 forces on, =0 restores legacy transitions |
| `BB_V2_READY_DEFER_ACTIVE_TARGETS` | =0 (default 1): skip re-publication of active written targets on ordinary Ready passes; D1 pre-dispatch prepares refresh sampled descriptors without transitioning active attachments |
| `BB_V2_READY_DGPU_FLAT_ONLY` | =0/1 (default 1 with BB_GAME_VK_DIRECT && !verify): enable BB_V2_READY_FLAT_ONLY automatically on discrete GPUs with dynamic fallback to flat_only=0 if ResolveExact observes a real mixed/split 64 KiB VRAM mirror range; =0 keeps the page-table fallback arm on discrete GPUs |
| `BB_V2_READY_DRAW_POOL` | =shadow (default off): dry run of the Ready draw pool (stage 2b-2a); the libGnm record builds a RecordedPass per pass (signature, start, ordered draws with the GraphicsPipelineKey of the admission slot and the draw arguments), a read-only PipelineCache lookup resolves each key without compiling or waiting, and stage B's pipeline pointer is joined per packet/submission stamp; reports the share of whole passes in the pool's future class, the pipeline-pointer match and the producer/search cost; writes no commands (also turns the Ready pass/key capture on) |
| `BB_V2_READY_DYNAMIC_BDA` | =0/1 (default 1): allow read-only Constant and Buffer plan_dynamic resources in Ready graphics shaders via the BDA page table; =0 refuses plan_dynamic |
| `BB_V2_READY_ENTRY_CACHE` | =0/1 (default 1): precomputed per-Pipeline ReadyReadPlan (deduplicated vertex attributes and non-image descriptors), batch-local mapped-page cache, and 64 KiB coarse filter with exact ring tail verification in V2ReadyReads; =0 falls back to uncached ForEachEntryRead and 3-tier Ranges |
| `BB_V2_READY_FINE_RING_LAZY` | =0 (default 1): after initial fine_ring warmup, publish V2ReadyReads fine_ring entries only when NewestOver slow-path recently demanded sub-chunk refinement (falling back conservatively to 64 KiB chunk_newest otherwise); =0 always publishes every read span into fine_ring |
| `BB_V2_READY_FLAT_CACHE` | =0/1 (default 1 with BB_GAME_VK_DIRECT && !verify, else 0; with BB_V2_READY and BB_V2_READY_FLAT_ROOTS): caches ReadyFlatBufferBda, buffer size and effective size within each straight-line basic block (label_epoch_) and hoists the zero-page OpSelect out of load_flat's chunk loop. Changes the module, so it is part of the stage state |
| `BB_V2_READY_FLAT_ONLY` | =0/1 (with BB_V2_READY and BB_V2_READY_FLAT_ROOTS; default 0 when BB_V2_READY_SAFE_FLAT_FALLBACK=1): a flat root or V# read is emitted without the page-table fallback arm; an unresolved row entry reads the pushed zero page |
| `BB_V2_READY_FLAT_ROOTS` | =0/1 (default 0, with BB_V2_READY and BB_V2_READY_TSHARP_INDEX): the recording CPU resolves each of the draw's root SRTs and its first eight dense V# slots with BbLayer::GpuMemory into device addresses (in place or VRAM mirror) and pushes one 512-byte row's BDA in a 240-byte block (members 28..29); a module then reads root words and 16-byte typed elements straight from those device addresses through PhysicalStorageBuffer with no page-table walk, and falls back to the old reader per root/V# (a zero entry or a sharp that does not match the pushed one). =verify reads both and counts disagreements in ReadyControlBuffer word 15. Needs maxPushConstantsSize >= 240; without it the 232-byte block and the page-table reader stay |
| `BB_V2_READY_FLAT_VSHARP_FAST` | =0/1 (default 1): walk only non_image_descriptors in V2Ready::FillVSharp, scan set bits in FillRoots, and batch v2_ready_flat_{memo_hits,roots,vsharp} counters in per-thread ThreadState; =0 walks all V2Descriptors and updates global counters per draw |
| `BB_V2_READY_FORMATTED` | =0/1 (default 0, with BB_V2_READY): a read-only V# whose MUBUF BUFFER_LOAD_FORMAT_* reads take the data/number format and DST_SEL from the descriptor the draw binds becomes Ready; the module decodes them from V#[3] at run time through the guest page table (the decoder shared with BB_V2_READY_TYPED and BB_V2_READY_VERTEX_PULL), so the values follow the descriptor even if it changes after selection, while the selection key (ModuleStageState) still hashes the stage's formatted V#s so a different format still selects a different module, as on the non-Ready path. BUFFER_STORE_FORMAT_* writes, formatted atomics, LDS and TFE status words keep the old path |
| `BB_V2_READY_GC_FIX` | =0/1 (default 1): touch V2Ready image LRU timestamps on DrawResCache, ResCache, and ReadyValues memo hits in RegisterDrawReadyResources and invalidate ReadyValues::ImageWriteGen(image_id.index) on V2Ready::NoteImageDeleted so idle TextureCache GC never evicts live sampled D1 textures or leaves stale cached slots; =0 restores legacy GC behavior |
| `BB_V2_READY_GEOM_TESS` | =0/1 (default 0, with BB_V2_READY and BB_V2_READY_FLAT_ROOTS): hardware tessellation (LsHs: LS+HS+DS+PS) and geometry (EsGs: ES+GS+PS) draws may take the Ready path. ReadyPushData stays 240 bytes; HS, DS and GS read their user data, root BDAs, V# slots and T#/S# bindless indices from ReadyMultiStageFlatArgs right past the first 512 bytes of the draw's flat row (flat_bda). Off keeps TryV2MultiStage and the record/replay gates on the old stage_mode refusal |
| `BB_V2_READY_GUARD_SECOND_DWORD` | =0 (default 1): unconditionally translate and load the second dword in fallback ReadyRead even when the multi-byte access fits inside the first dword |
| `BB_V2_READY_IMAGELESS_CP` | =1 (default 0, with BB_V2_READY): image-less Ready variants are candidates in the command-processor scan as well; the scan checks their SRT roots and publishes the draw slot that the image-less Ready selection already uses |
| `BB_V2_READY_IMAGES` | =0/1 (default 1 when BB_V2_READY is active): allow admitted pre-registered sampled images/samplers on Ready draws; =0 restricts Ready to the image-less subset |
| `BB_V2_READY_INDEX_MEMO` | =1 (default 0, with BB_V2_READY_TSHARP_INDEX): the recording thread remembers each T#/S# value's spec match and its published bindless index, so a repeated value costs a compare instead of MatchReady*Slot plus the host mirror's lock and hash. The remembered index is used only while the mirror's generation (every insert, delete, drop bumps it) and the table epoch are the ones the lookup saw; otherwise it asks the mirror again. Values and refusals are unchanged |
| `BB_V2_READY_INDEX_ONLY` | =0/1 (default 1 with BB_GAME_VK_DIRECT && !verify, else 0; with BB_V2_READY and BB_V2_READY_TSHARP_INDEX; off in BB_V2_READY=verify): for ordinals below ReadyIndexPerStage, a missing or stale CPU index returns 0 (bindless null) without emitting or calling the 8-way hash lookup; ordinals >= ReadyIndexPerStage and non-uniform sharps keep the hash lookup. Changes the module, so it is part of the stage state |
| `BB_V2_READY_INDEX_ON_WORKERS` | =1 (default 0, needs BB_V2_READY_TSHARP_INDEX and BB_V2_READY_ADMIT_WORKERS): the admission worker, which already resolves every T#/S# of the draw, also packs the push block's index halves (members 12..27) and publishes them with its verdict; stage A carries the block to the recording thread, which copies 32 bytes instead of walking the descriptors while the block's table epoch and mirror generation still match. Any mirror write or epoch change falls back to the old FillReadyIndexPush walk, counted by reason. Off leaves the slot and both paths byte for byte as before |
| `BB_V2_READY_INDEX_PROLOGUE` | =0/1 (default 1 with BB_GAME_VK_DIRECT && !verify, else 0; with BB_V2_READY, BB_V2_READY_TSHARP_INDEX and BB_V2_READY_FLAT_ROOTS): the T#/S# index pick reads the Ready control epoch once in the shader prologue, batches the stage's packed indices as uvec4 NonWritable BDA loads (when in the draw row), drops Coherent on ready_control outside verify, and passes the packed word and epoch_ok to every picker. Values and refusals are unchanged; changes the module, so it is part of the stage state |
| `BB_V2_READY_INDIRECT` | =0 (default 1 with BB_V2_READY): compile indirect draws (DrawIndirect*) as Ready pipelines using PrepRow + BDA and publish them to the GameVkDirect directory |
| `BB_V2_READY_LANE_OPS` | =0/1 (default 0, with BB_V2_READY): a Ready module may also carry DS_SWIZZLE_B32 (a lane permutation through subgroup shuffles) and the cache operations (a no-op in the v2 emitter) - the two lowered memory kinds that touch no guest memory, so the read-only admission still covers every guest read; a complex fragment program using them keeps the Ready path instead of falling back to the plain v2/v1 module, and its stage is published and admitted like any other Ready stage. LDS and GDS append/consume stay refused. Changes the module content, so the flag is part of the stage state |
| `BB_V2_READY_LARGE_RANGES` | =0 (default 1): track large Ready read buffers (16 MiB..4 GiB) in a lock-free 64-slot exact range table instead of raising global Unbounded::Large unknown_tick waits on unrelated CPU writes; =0 restores 16 MiB unknown_tick cutoff |
| `BB_V2_READY_LAZY_FALLBACK` | =0/1 (default 1): defer compiling the monolithic ready=0 NonReadyFallback twin of a Ready graphics pipeline until a draw actually falls back to it when BB_DRAW_PIPE is off and PassRecord is off; =0 eagerly compiles a ready=0 twin on every first Ready selection |
| `BB_V2_READY_LAZY_HOST_BARRIER` | =0/1 (default 0, opt-in): emit V2Ready::MakeReadyHostWriteBarrier at BeginRendering only when NoteHostWrite signaled a host ring/table write instead of unconditionally on every discrete-GPU pass; =0 emits on every Ready pass |
| `BB_V2_READY_LAZY_SHARP` | =0/1 (default 0, with BB_V2_READY and BB_V2_READY_TSHARP_INDEX): a descriptor S_LOAD whose every result is read only by image T#/S# operands is emitted in the image's hash-fallback branch instead of its guest position. A draw with a current CPU index then never loads the descriptor at all; a missing/stale index still runs the old hash lookup with the same words. A load shared by several images (the guest's S_LOAD_DWORDX16) is re-emitted in each image's fallback arm; a load read anywhere else or built from a lane-varying value keeps its guest position. Changes the module, so it is part of the stage state |
| `BB_V2_READY_MIP_BIAS` | =0/1 (default 1 with BB_V2_READY): admit G-buffer Ready draws while the temporal upscaler's scene LOD bias is active by plumbing sampler spec-key bit 8 (apply_scene_mip_bias) through Ready SPIR-V, stage publication, admission, index memo/push and sampler publication; =0 keeps the scene_mip_bias gate refusal |
| `BB_V2_READY_MODULE_CACHE` | =0/1 (default 1): persist translated Ready V2 modules and Ready metadata in BlobStore::ShaderV2Module across runs; =0 skips saving/loading Ready modules |
| `BB_V2_READY_MOTION` | =0/1 (default 0, with BB_V2_READY): admit Ready VS/PS and VertexPull draws with object motion vectors (selection.motion) and feed the G-buffer camera and bone/instance descriptors on Ready draws without BindResources or FlattenedBuf; =0 keeps motion draws on the plain path |
| `BB_V2_READY_NESTED_SRT` | =0 (default 1 with BB_V2_READY and BB_V2_READY_FLAT_ROOTS since 2026-11-25): resolve 2nd-level nested SRTs (ud -> SRT1 -> SRT2 -> V#/CB) and extra flat V# slots (8..15) in the v2 plan, BuildFlatRow and ready_flat_prep.comp |
| `BB_V2_READY_NOTE_BATCH` | =0/1 (default 1): batch V2ReadyReads ring insertions per span under a single note_mutex acquisition in FlushPendingGameVkSpans with adjacent-draw deduplication; =0 calls NoteDraw per draw |
| `BB_V2_READY_NOTE_BATCH_OPT` | =0 (default 1): batch-accumulate V2ReadyReads::NoteDrawsBatch counters/max_noted, hoist chunk table lookup, expand per-thread chunk/span/draw caches (1024/2048/64 entries) with fast-return span dedup on bb:GpuComm |
| `BB_V2_READY_NO_LAYOUT_REBIND_BUMP` | =0/1 (default 1): with BB_V2_READY_STABLE_SAMPLED_LAYOUT=0, suppress the Ready image rebind generation bump for an index change on the same live image view; =0 invalidates rows on all image slot changes |
| `BB_V2_READY_ONE_WALK` | =0/1 (default 0, with BB_V2_READY and BB_V2_READY_PAGE_CACHE): a read that stays inside one page resolves the page once and loads both of its aligned dwords through that base; only a read crossing the page boundary walks the next page, and a read that fits in its aligned dword skips the second load. Values and refusals are unchanged |
| `BB_V2_READY_PAGE_CACHE` | =0/1 (default 0, with BB_V2_READY): the Ready reader resolves a page once and keeps its base in a shader register, and loads the page-table entry as one 64-bit word instead of two 32-bit loads; a hit costs no page-table load and an unmapped page never enters the cache. Values and refusals are unchanged |
| `BB_V2_READY_PARTIAL_TEX_FIX` | =0/1 (default 1): register partial-mip (resident_level > 0) and replacement ImageViews via ImageView::self_id instead of null bindless slot 0, invalidate per-image ReadyValues/ResolveSnapshot on in-place bindless slot updates and NoteImageModified, and pump remaining partial mip uploads per frame on submit; =0 restores legacy partial-upload binding |
| `BB_V2_READY_PLAIN_UPGRADE` | =1 (default off, with BB_V2_READY): a remembered plain pipeline whose program and stage got a newly published Ready variant re-asks the Ready admission on its next draw (the full selection once, then its Ready gate; no compilation on the hot path) instead of drawing the plain path for the rest of the session; off adds one cached-bool check per remembered draw and changes no selection |
| `BB_V2_READY_PS_EXT_INDICES` | =0/1 (default 1 with gpu_flat_prep && slim_6mrt && index_only && index_prologue && !verify): extend fragment stage bindless T#/S# indices from 8 to 16 (ordinals 8..15) using the existing 60-byte alignment tail of ReadyGpuDrawRow/ReadyGpuMultiDrawRow, eliminating 8-way hash lookup loops in 9..16-texture fragment shaders; =0 restores 8-slot limit |
| `BB_V2_READY_PULL_DST_SEL` | =0/1 (experiment, default 0, with BB_V2_READY and BB_V2_READY_TYPED_SPEC): a pulled vertex attribute's V# DST_SEL is copied into the pulled stage state and VertexStageHash, so the folded per-format decoder emits the component selects as constants instead of reading the V# word per vertex. A draw with another select builds another module. Changes the module, so the flag is part of the pulled stage state |
| `BB_V2_READY_PULL_FLAT_ONLY` | =0/1 (experiment, default 0, with BB_V2_READY and BB_V2_READY_FLAT_ROOTS): a pulled vertex module takes the BB_V2_READY_FLAT_ONLY flat-read form (the recorder's rows are complete), while the inline hardware-fetch modules keep the page-table arm. The bit is part of the stage state, so the two forms never share a module. Changes the module, so the flag is part of the stage state |
| `BB_V2_READY_READS_OPT` | =0/1 (default 1): per-tick (addr,size) deduplication cache and 4 KiB medium tier (4 KiB < size <= 64 KiB) in V2ReadyReads::Ranges, plus batched generation/granule updates; =0 falls back to uncached 256 B / 64 KiB hashing |
| `BB_V2_READY_RECT_QUAD` | =0/1 (default 0, with BB_V2_READY): a RectList/QuadList draw may take the Ready pair. Such a draw is rasterized through the generated RectListTCS/QuadListTCS and PassthroughTES stages (pipeline_graphics.cpp) exactly like the plain v2 pair, and those stages neither read the Ready push block nor declare the table row varying: the Ready vertex and fragment modules do not name the primitive type, so the pair gate only stops refusing the configuration. Off keeps the old refusal (ReadyRefusal::RowTessellation, the census class rect_quad_tess) |
| `BB_V2_READY_RETRY_PUBLISHED` | =0/1 (default 1): repeat inline on-demand admission after selection publishes image variants before building a plain graphics pipeline |
| `BB_V2_READY_SAFE_FLAT_FALLBACK` | =0/1 (default 1): keep the page-table fallback arm enabled by default under BB_GAME_VK_DIRECT so unresolved or split flat entries do not read the zero page; =0 restores legacy auto-promotion to BB_V2_READY_FLAT_ONLY |
| `BB_V2_READY_SCAN_ASYNC` | =1/on/true (=2 or verify also accepted; default 0, with BB_V2_READY): the command processor's Ready admission scan runs on its own worker thread; the game's submission thread only queues the submission's command buffer (kept alive by the port's per-submission copy) and stage A waits by submission number. =verify: the old synchronous scan stays authoritative and a second, record-only scan on the worker compares the admission decisions; mismatches are counted and printed. With BB_V2_READY_TRAP_TABLES the plain =1 falls back to the synchronous scan: the traps must be armed before the submission returns |
| `BB_V2_READY_SCAN_OFF_CAPTURED` | =1 (default 0, needs BB_V2_READY_ADMIT_RECORD=1 and BB_GNM_READY_CAPTURE): the folds' record admission replaces the PM4 scan for a submission the libGnm capture covers; ObserveSubmission walks no words and the fold (gpu/shim/gnm_state.cpp) computes each draw's verdict from the record and publishes the same admission slot the scan did before PublishPassDraw, arming the SRT table chunks (BB_V2_READY_TRAP_TABLES) there; a submission whose record refused a publish falls back to the scan on the fold thread, starting from the mirror the fold's own stitch left. BeginDraw/SlotStillAdmissible are unchanged; off makes every path exactly what it was |
| `BB_V2_READY_SLIM_6MRT` | =0/1 (default 1 with BB_GAME_VK_DIRECT && !verify, else 0; with BB_V2_READY and BB_V2_READY_FLAT_ROOTS; off in BB_V2_READY=verify): trims residual Ready branches and SALU in fragment/buffer/index paths when flat_only/index_prologue/index_only are active: drops the page-table window fallback in ReadyTypedElement under flat_only, inlines branchless uvec4 index extraction when index_only+index_prologue are active, caches the zero-page BDA in the prologue, and uses 32-bit bounds arithmetic for flat-only buffer reads. Changes the module, so it is part of the stage state |
| `BB_V2_READY_SLIM_BOUNDS` | =0/1 (default 1 with slim_6mrt && flat_only && !verify): cache 32-bit effective buffer size, 32-bit flat base alignment, and SRT root BDA validity per block, and fold constant-offset buffer bounds/alignment checks into single comparisons; =0 restores legacy per-load 64-bit checks |
| `BB_V2_READY_SLOW_OUTLINE` | =0/1 (default 1 when !flat_only && !verify): emit the cold page-table fallback arm of flat root/buffer reads as DontInline OpFunctionCall to ready_read_aligned_u32 instead of inlining page-cache walks at every call site, cutting SPIR-V bloat on dGPUs while keeping exact split-mirror fallback; =0 restores inline slow arms |
| `BB_V2_READY_SRT_DIRECT` | =0/1 (default 0, with BB_V2_READY): a Ready module reads a run of SRT words (S_LOAD_DWORDX2/4/8) with one 16-byte physical load and one page walk per 16-byte chunk when the address is 16-aligned; an unaligned address keeps the per-dword reader. Values and refusals are unchanged |
| `BB_V2_READY_STABLE_SAMPLED_LAYOUT` | =0/1 (default 1): share the sampled depth layout with read-only depth attachments and invalidate cached D1 rows whenever a Ready sampled image changes bindless slot; =0 restores the previous layout and same-view rebind policy |
| `BB_V2_READY_STITCH_OVERLAP` | =1 (default 0, needs BB_V2_READY_ADMIT_RECORD=1, BB_V2_READY_SCAN_OFF_CAPTURED=1 and BB_GNM_READY_CAPTURE_ASYNC=1): the command processor decodes a submission without waiting for its asynchronous libGnm fold. Stage A's BeginDraw waits for that draw's own admission decision (published by the fold per draw, bounded by a per-submission budget) and a draw whose decision does not arrive goes the plain non-Ready path; SlotStillAdmissible and the trap/epoch order are unchanged. The submission's Ready pre-registrations are then drained by the next pass or submission boundary instead of before its first packet. Off keeps the decode behind the whole fold, as before |
| `BB_V2_READY_SUBMIT_DEPTH` | =N (default 0, off): before creating the next submission tick, wait until at most N ticks are in flight on the GPU; with a high Ready share this bounds how far the recorder runs ahead, so a guest write's wait for a queued Ready draw stays short (an experiment with BB_V2_READY) |
| `BB_V2_READY_SURGICAL_RELEASE` | =0 (default 1): avoid global V2Ready table_epoch/DrawCache resets when TextureCache::DeleteImage releases bindless views already surgically cleared by V2Ready::NoteImageDeleted, and skip invalidation_epoch bumps for idle GC deletions |
| `BB_V2_READY_TRAP_ON_HOOK` | =off/shadow/1 (default off, with BB_V2_READY_TRAP_TABLES): arm the draw's table chunks once per chunk on the intercepted dcb.setPointerInUserData, on the game thread before the submission, instead of on the admission scan for every draw. =shadow arms both ways and compares the chunks the scan armed with the hook's (how many the hook did not cover, the hook-only ones, and how long before the scan the hook armed them); =1 drops the scan's per-draw arm and the hook is the only owner |
| `BB_V2_READY_TRAP_PAGES` | =1: the trap waits for and lifts the 4 KiB page the write lands on, not the whole 64 KiB chunk (admission still arms every page of the chunk); =0 (default and the BB_V2_READY=full preset): the whole-chunk wait. On Bloodborne the page guard cost 1000-1900 mprotect/frame (2026-11-22 audit) |
| `BB_V2_READY_TRAP_TABLES` | =0/1 (default 0, with BB_V2_READY): a 64 KiB chunk holding the SRT words of a Ready draw (pointed to by intercepted libGnm user data, contents written by the game's own resource cache) is write-trapped under the Table reason; the game's write then waits for the queued Ready draws that read the chunk before it lands, and the next CP scan arms the chunk again, so the draw is admitted instead of cp_rej untrap |
| `BB_V2_READY_TSHARP_INDEX` | =1 (default 0, with BB_V2_READY): the draw's T#/S# bindless indices are computed on the CPU from the admission's own Resolve + spec key + publication and pushed in a 232-byte block (members 12..27); the module reads one instead of hashing the sharp, and runs the Set 2 hash lookup only for a 0xFFFF entry (a slot past the eight per stage, an unpublished or stale key). =verify compares every pushed index with the hash and counts disagreements (ReadyControlBuffer word 9). Needs maxPushConstantsSize >= 232; otherwise Ready keeps the 168-byte block and the hash lookup |
| `BB_V2_READY_TYPED` | =0/1 (default 0, with BB_V2_READY): a read-only V# whose MTBUF (TBUFFER_LOAD_FORMAT_*) reads carry the data/number format in the instruction becomes Ready; the module decodes dfmt/nfmt/DST_SEL at run time through the guest page table (the decoder shared with BB_V2_READY_VERTEX_PULL). Typed stores/atomics, BUFFER_*_FORMAT_* V#-format reads and formats the v2 path does not lower keep the old path |
| `BB_V2_READY_TYPED_FAST` | =0/1 (default 0, with BB_V2_READY): a typed element (a BB_V2_READY_TYPED buffer load or a BB_V2_READY_VERTEX_PULL pulled vertex) is read as one 16-byte-aligned physical chunk (two when the element straddles the chunk) behind one readable guard, instead of one 4-byte read per dword plus one for an unaligned element; the values are the same bits the old path returned |
| `BB_V2_READY_TYPED_HW` | =0/1 (default 0, with BB_V2_READY, BB_V2_READY_FLAT_ROOTS and BB_V2_READY_VERTEX_PULL): a pulled vertex attribute's V# words and the resolved device address of its base prefix travel in the draw's flat row (filled by the recording CPU, or by BB_V2_GPU_FLAT_PREP), so the vertex module neither reads the V# through the guest page table per vertex nor walks the page table for an element inside the resolved prefix; an attribute the row could not resolve keeps the old reader. The uniform row stride grows by the attribute array whether the flag is on or off, so the default draw count and module shape are unchanged. Changes the module, so the flag is part of the stage state |
| `BB_V2_READY_TYPED_LAZY_WINDOW` | =0/1 (default 0, with BB_V2_READY): a typed element's 8-dword page-table window is decoded only in the page-table arm, so a flat hit skips the window arithmetic; verify keeps the eager form because its comparison needs the window on both arms. Changes the module, so it is part of the stage state |
| `BB_V2_READY_TYPED_PULL` | =0/1 (default 0, with BB_V2_READY and BB_V2_READY_TYPED_SPEC): a pulled vertex attribute loaded by BUFFER_LOAD_FORMAT_* takes its dfmt/nfmt from the draw's V#; copy those two fields into the pulled stage state (and VertexStageHash) before the module is selected, so the folded per-format decoder can cover it. A V# format the typed decoder does not take keeps the generic decoder, now with the format named by the pulled stage state and by the Ready pipeline's memo and entry keys (under the same switch), so a draw with another format builds another module. Off keeps one shared pulled module across V# formats whose decoder reads the format at run time. Changes the module, so it is part of the pulled stage state |
| `BB_V2_READY_TYPED_SPEC` | =0/1 (default 0, with BB_V2_READY): a typed element whose format the module key already names is decoded by one module body per format with the component widths, number conversion and DST_SEL folded in, instead of the generic runtime decoder. The key already carries the format: an MTBUF instruction's dfmt/nfmt, a formatted V#'s through BufferFormatsState/TableFormatsState, a pulled attribute's through VertexStageHash; a formatted V#'s descriptor change after the draw was keyed is not followed at run time (the non-Ready path compiles per format too), while the sharp type/nil check stays. A BUFFER_LOAD_FORMAT_* pulled attribute has no instruction format: with BB_V2_READY_TYPED_PULL the draw's V# format is copied into the pulled stage state (and VertexStageHash) before selection so it is folded too; without that switch (or for a V# format the typed decoder does not take) the pulled module keeps the generic decoder. Changes the module, so the flag is part of the stage state |
| `BB_V2_READY_UNIFIED_FORMATS` | =0/1 (default 1 with BB_V2_READY): omit runtime BufferFormatsState and TableFormatsState (and unpulled vertex attribute formats on pulled VS) from Ready stage state hashes when BB_V2_READY_FORMATTED=1 and BB_V2_READY_TYPED_SPEC=0 so 1 program compiles 1 SPIR-V regardless of runtime V# formats; =0 restores per-format Ready keys |
| `BB_V2_READY_UNIFIED_FS_MULTISTAGE` | =0/1 (default 1): align single-stage and multistage Ready GPU prep row layouts and enable dynamic FS color spec for multistage draws so single-stage and multistage FS share identical SPIR-V and GPL stage libraries in the translation layer; =0 keeps separate multistage=0/1 FS modules |
| `BB_V2_READY_UNIFIED_MIP_BIAS` | =0/1 (default 1 with BB_V2_READY_MIP_BIAS): always tag eligible >=5-MRT Ready fragment samplers with spec-key bit 8 (apply_scene_mip_bias) so a single FS SPIR-V serves both native (extra_lod_bias=0) and upscaled modes without compiling a second FS variant or triggering scene_mip_bias gate refusals on native draws; =0 keeps separate scene_mip_bias=0/1 FS modules |
| `BB_V2_READY_UNIFORM_FLAT` | =0/1 (default 1 on discrete GPUs with BB_GAME_VK_DIRECT outside BB_V2_READY=verify, else 0; with BB_V2_READY and BB_V2_READY_FLAT_ROOTS): the flat prologue broadcasts each resolved root BDA and V# slot through the subgroup's first lane once, so each flat read's guard is a wave-uniform branch instead of a divergent one; the page-table reader's base is not broadcast (a cache miss may be lane-varying); values and refusals are unchanged. Changes the module, so it is part of the stage state |
| `BB_V2_READY_UNIFORM_INDEX` | =0/1 (default 0, with BB_V2_READY): a Ready T#/S# bindless index whose sharp operands are all statically wave uniform (GCN descriptors are SGPRs) is broadcast through the subgroup's first lane and not decorated NonUniform; the driver then keeps the bindless array access on its scalar path instead of wrapping every sample in a divergence waterfall. A sharp operand that is not statically uniform keeps the old NonUniform decoration. Changes the module, so it is part of the stage state |
| `BB_V2_READY_UNIFORM_READS` | =0/1 (default 0, with BB_V2_READY; on in the BB_V2_READY=full preset since 2026-11-22): a scalar (S_LOAD/SRT) read broadcasts its address and value through the subgroup's first lane; values and refusals are unchanged |
| `BB_V2_READY_VERTEX_PULL` | =0/1 (default 0, with BB_V2_READY): a Ready vertex module loads its fetch-shader attributes itself through the guest page table (V# read and data/number format decoded at run time) instead of Vulkan vertex input; the draw resolves and binds no vertex buffers. Only while every V# of the draw uses a decoded format (8..32-bit unorm/snorm/scaled/int, float 16/32, 10_11_11). Up to 2026-11-23 BB_GAME_VK_DIRECT=1 turned this on for every Ready pipeline, so inline draws paid the pull too; now a D1 catalog publication builds a pulled twin and the inline draw keeps the hardware fetch, and =1 is the explicit every-selection pull |
| `BB_V2_READY_VSHARP_PLAN` | =0/1 (default 1): precompute V# descriptor source plan (direct UD / 1-level SRT / fallback) per pipeline stage in V2StageSummary and execute it in V2Ready::FillVSharp; =0 delegates every V# to V2BindTables::Resolve |
| `BB_V2_READY_WAIT_FAST_SKIP` | =0/1 (default 1): O(1) fast-skip for V2ReadyReads::NewestOver via lock-free max_noted<=done check, 64-bit coarse 64 MiB region bitmap with [min_va, max_va) bounds, and 40-byte TLS negative cache for repeated non-overlapping CPU writes; =0 disables |
| `BB_V2_READY_WRITE_WAIT` | =0/1 (default 1 when BB_V2_READY is active): a CPU fallback of an ordered command write (DMA fill/copy, WRITE_DATA, GPU clock copy) waits only for the newest queued Ready draw whose SRT roots or raw V# buffers overlap it; =0 finishes the GPU before every such write |
| `BB_V2_READ_TICK_SPAN_DEDUP` | =1 (default when BB_V2_DIRECT_BINDLESS_FAST=1): deduplicate 64 KiB read chunks per span on worker threads and update chunk_read_tick in one O(1) batch on submit; =0 restores per-draw NoteDrawChunkTicksImpl |
| `BB_V2_REFUSE_FS_MOTION` | =1 (default 0): keep the legacy refusal that puts motion draws on the v1 fragment module; the default uses the v2 object motion vector emitter, which measured slower on Bloodborne 2026-11-11 (88.0-88.7 vs 100.6-102.1 FPS for the v1 module), so =1 is the performance rollback |
| `BB_V2_REFUSE_TABLE_IMAGE_MODS` | =1 (default 0): refuse v2 programs whose modified image opcodes are resolved through SRT tables; the default takes the combination now that the modifiers lower and the material table span keeps the table descriptors stable |
| `BB_V2_SCOPED_LOCAL_BALLOT` | =0/1 (default 0, opt-in): run per-block live-out analysis for EliminateLocalBallots in shader/v2 |
| `BB_V2_SEMANTIC_LOCATIONS` | =0/1 (default 1, requires maxVertexOutputComponents >= 128 && maxFragmentInputComponents >= 128): map PS4 Param0..Param31 interpolant exports and FS inputs directly to Vulkan Location = semantic_id instead of compacted/shifted export indices, skipping the 24x shifted FS precompile variants in the translation layer; =0 restores compacted export-index locations |
| `BB_V2_SINK_BDA_ADDR` | =0/1 (default 0, opt-in): sink Make64/IAdd BDA address constructs across image samples to reduce VGPR live ranges in shader/v2 |
| `BB_V2_SMART_INTERP` | =0 (default 1): disable per-attribute hardware interpolation promotion for standard VINTRP P1/P2 pairs when manual_interpolation is enabled on NVIDIA |
| `BB_V2_SMART_MIP_BIAS` | =0 (default on, with BB_SHADER_V2=on): every sampler of a G-buffer draw gets the upscaler's negative LOD bias, not only those sampled at interpolated surface UVs (screen buffers, LUTs and shadow maps keep LOD 0 otherwise) |
| `BB_V2_SPAN_DEDUP_BOUNDED` | =0/1 (default 0, opt-in): bound SpanChunkDedupSet open-addressing probes to kMaxProbe=16 with a 4-entry register MRU chunk cache, conservative overflow append without setting has_unknown, per-span identical-draw range-walk elision, relaxed-load tick guards, and single per-batch host-write barrier flush; =0 keeps 2048-slot linear probing |
| `BB_V2_SSA_OPT` | =0 (default 1): disable explicit SSA terminator operands, entry-EXEC writeback elision, trivial/dead Phi pruning, pure ALU CSE, and root-based DCE |
| `BB_V2_STAGEA_SKIP` | =0 (default 1): disable skipping dead stage-A v1 buffer collection on v2 stages without storage or written buffers |
| `BB_V2_STAGEA_TABLES` | =0 (default 1): disable snapshotting the v2 SRT root tables on stage A (GPU-side tables into the constant ring, CPU-only tables into the packet) instead of noting them as pending reads |
| `BB_V2_STRUCTURED_EXEC` | =0 (default 1 with BB_SHADER_V2=on): lift canonical divergent GCN if, if/else, and early-kill EXEC patterns into structured per-lane SPIR-V control flow (OpSelectionMerge / OpDemoteToHelperInvocationEXT) |
| `BB_V2_STRUCTURED_EXEC_LOOP` | =0 (default 1 with BB_V2_STRUCTURED_EXEC=1): lift canonical divergent GCN loops (save/narrow/restore EXEC) into structured per-lane SPIR-V loops (OpLoopMerge) |
| `BB_V2_SYNC_LIVE_ROOTS` | =0 (default 1): disable resolving a v2 SRT table root from live guest memory on stage B when no constant-RAM dump can run between the draw's stage A and its bind (without the draw pipeline); the root then keeps its snapshot and pending-read note as before |
| `BB_V2_TABLE_DRAW_ID` | =0 (with BB_V2_TABLE=1, default 1): a table vertex module adds gl_DrawID to the pushed row and hands it to the fragment stage as a flat varying, so a run of consecutive rows needs one push constant and merges into one multi-draw (indirect draws and rect/quad lists keep the pushed row) |
| `BB_V2_TABLE_OPT` | =0 (default 1): revert set-2 table BDA buffer loads and stores to per-dword metadata fetches and unguarded clamped loads instead of single-{base,size} extraction, u32 range/alignment guards, and wide uvec4/uvec2 accesses |
| `BB_V2_TEX_SET_MEMO` | =0 (default 1): disable whole-stage v2 sampled image and sampler set memoization |
| `BB_V2_TRACE_LANE_PHI` | =0/1 (default 1): trace VGPR WriteLane/ReadLane spills across Phi, Select/LaneSelect, and uniform SGPR Copy with (value, lane) memoization and depth limit 256; =0 restores legacy TraceLane |
| `BB_V2_UNIFIED_COMPUTE` | =0/1 (default 1): unify compute stage state hashes and specializations between ShaderScanner and runtime (omit single_mip/is_srgb hash splits, synthesize canonical compute image specs, ensure warm/cold compute precompilation populates ShaderV2Compute and compute_pipelines); =0 restores legacy compute hash |
| `BB_V2_UNIFIED_IMAGE_SPECS` | =0/1 (default 1): omit runtime single_mip (BB_V2_GATHER_OPT) specialization from v2/Ready image stage state hashes so 1 program serves all mip-level counts with 1 SPIR-V; =0 restores single_mip specialization |
| `BB_V2_UNIFIED_MOTION_JITTER` | =0/1 (default 1): always enable dynamic scene_jitter binding in Ready/v2 VS stage state when V2JitterShader::DynamicBinding() and BufferAddress() are active so native and upscaled modes share 1 VS SPIR-V; =0 restores separate jitter=0/1 VS modules |
| `BB_V2_UNIFORM_BINDLESS_PUSH` | =0 (default 1): keep the NonUniform decoration on constant push-block bindless image and sampler indices |
| `BB_V2_UNIVERSAL_CAMERA` | =1 (default) / 0 / verify: the scene camera comes from the v2 vertex program's motion plan (the matrix its POS0 is built from) in a game without Bloodborne's 864-byte constants; =verify reads both in Bloodborne's G-buffer draws and prints the reprojection error of a frustum between them (Camera verify:), =0 keeps only the constants |
| `BB_V2_UPSCALE_HINTS` | =0 (default on, with BB_SHADER_V2=on): the temporal upscaler tells sky, full-screen passes and translucent draws by the v2 programs' roles, not by draw size alone |
| `BB_V2_VSHARP_FMT_NULL` | =0 (default 1): disable binding formatted v2 V# buffers in place via BDA/RingDirect without texel-buffer stream copies and serving null/zero-size v2 V# descriptors with GCN zero semantics without stream descriptors or aborting BB_V2_TABLE |
| `BB_V2_VSHARP_INPLACE` | =0 (default off): =1 binds a read-only, unformatted v2 V# where the game's memory is (a RingDirect entry: no constant-ring copy, no ObtainBuffer on stage B, no per-binding BB_GNM_DIRECT_CONSTS proof; only a VRAM copy of the range and our own queued GPU writes keep it copied); =verify also hashes each such range when the draw is recorded and again once the GPU ran its tick (an upper bound where the GPU writes labels itself: the check runs after the guest could see the label and rebuild the range, so its next-frame rewrite counts as changed (98 %+ of the changes on Bloodborne; BB_GPU_LABELS=0 queues the check before the label); also a lower bound: a read whose packet lands in a later tick can be checked early and counts as verified, reads registered after the check are counted as late), prints the ranges that differ by then and returns those to the normal bind/copy path |
| `BB_V2_VSHARP_WRITABLE` | =0 (default 1): disable binding writable and atomic v2 V# buffers in place in guest memory (via BDA with bounds-guarded stores/atomics in BB_V2_TABLE or set-0 descriptors) and eliding lowered TCS tess-factor V# descriptors |
| `BB_V2_WORKER_SPAN_READ_DEDUP` | =1 (default 0, opt-in): offload V2ReadyReads 64 KiB chunk deduplication onto non-main worker threads so bb:GpuComm updates chunk_read_tick in one compact batch per span; =0 keeps NoteDrawsBatch on bb:GpuComm (faster on high-FPS PC where worker critical path dominates) |
| `BB_VBAO_BLUR` | =N (default 2, 0: raw): VBAO denoise taps per side |
| `BB_VBAO_BLUR_DEPTH` | =f (default 0.05): relative depth difference that stops the VBAO blur |
| `BB_VBAO_BLUR_NORMAL` | =f (default 8, 0 ignores normals): how sharply the VBAO blur stops at normal changes |
| `BB_VBAO_NORMALS` | =0: VBAO from depth only |
| `BB_VBAO_POWER` | =f (default 1.5): VBAO strength |
| `BB_VBAO_RADIUS` | =metres (default 1.5): VBAO radius |
| `BB_VBAO_READY_NORMALS_FIX` | =0/1 (default 1): resolve G-buffer normals T# for GT-VBAO live from ps->UserData() via V2BindTables::Resolve on V2 Ready draws (preventing stale FlatUserData() reads and GPUVM TCP faults in pass vbao) and validate AO/depth/normals images before dispatch; =0 restores legacy GetSharp() lookup |
| `BB_VBAO_THICKNESS` | =metres (default 0.4): VBAO assumed thickness |
| `BB_VBLANK_DEADLINE_WAIT` | =0/1 (default 0, opt-in): sleep bb:Vblank on absolute event deadlines via condition-variable wait_until without the 200 us active-yield tail and lazily materialize VblankStatus ticks when no vblank observers are active in the translation layer; =0 restores periodic vblank ticking |
| `BB_VBLANK_DECOUPLE_FLIP` | =0/1 (default 1): complete VideoOut flips immediately upon arrival when flip_rate==0 (respecting BB_FPS_LIMIT) instead of quantizing to the guest vblank tick grid while keeping guest vblank counters and events at BB_VBLANK_HZ; =0 restores legacy vblank-coupled flip timing |
| `BB_VB_IB_RANGE_MEMO` | =0 (default 1): disable reusing a draw's vertex and index range lookups (BufferCache::ObtainBuffer) while the range's ChunkEpoch stamp, BindingGeneration and pass generation are unchanged; a hit still notes the in-place read and the access barrier |
| `BB_VERTEX_LAYOUT_MEMO` | =0: ResolveVertexBuffers recomputes the draw's vertex input layout (GetVertexInputs, merged stream ranges, stream range indices) at every draw; =verify checks every cache hit against the full computation (default on) |
| `BB_VERTEX_READ_COPY` | =1 (experimental): vertex data bound in place copied into VRAM for the vertices each draw reads (once per guest submission) |
| `BB_VERTEX_REBASE` | =0 (default 1): disable rebasing aligned vertex-buffer offsets of one base buffer into the draw's firstVertex (the series then keeps one vertex bind) |
| `BB_VK_DIRECT_SUBMIT` | =1 (default 0, opt-in): record primary Vulkan command buffers directly on bb:GpuComm into a 16-slot DirectSubmitBatch pool and hand off completed batches over lock-free SPSC rings to lightweight thread bb:VkSubmit (vkQueueSubmit2 + timeline retirement); =0 keeps bb:VkRecorder and RecordChunk |
| `BB_VK_GAME_SECONDARIES` | =1 (default off, with BB_PASS_RECORD_SKIP=1 and BB_V2_READY): the tail of a certified Ready pass (every draw after the pass-opening one) is recorded into one native Vulkan 1.3 secondary command buffer (VK_COMMAND_BUFFER_LEVEL_SECONDARY, RENDER_PASS_CONTINUE, VkCommandBufferInheritanceRenderingInfo taken from the GraphicsPipelineKey) and executed inside the primary's dynamic render pass; the pass-opening draw stays inline because it resolves the render targets. The secondary re-emits the whole dynamic state (secondaries do not inherit it). A draw that is not Ready+VertexPulled, an index buffer that would need a staging upload, a changed table epoch or any unexpected pass command refuses the secondary and replays the pass inline |
| `BB_VK_NARROW_BARRIERS` | =0/1 (default: on discrete GPUs with BB_DGPU_RENDER_PASS_OPT=1, 0 on UMA): replace coarse eAllCommands memory barriers with exact compute/transfer-to-graphics/compute stage and access masks, narrow swapchain image_acquired waits to eColorAttachmentOutput / eAllTransfer, pass read-only access on read-only depth transits, and skip redundant global barriers on read-only eShaderReadOnlyOptimal compute bindings; =0 restores eAllCommands |
| `BB_VK_PRESERVE_DCC` | =0/1 (default 0, opt-in): transition Presenter Frame::image to eTransferSrcOptimal (eAllTransfer / eTransferRead) instead of eGeneral for blitImage when no frame dump or UAV mod pass is active, avoiding per-frame DCC decompression on RDNA2/RDNA3; =0 keeps eGeneral |
| `BB_VK_READONLY_STORE_NONE` | =0/1 (default 0, opt-in): use VK_ATTACHMENT_STORE_OP_NONE on read-only depth/stencil rendering layouts and VK_ATTACHMENT_LOAD_OP_DONT_CARE strictly when Image::has_defined_contents is false in the translation layer; =0 keeps eStore/eLoad |
| `BB_VK_RECORD_THREAD` | =0: Vulkan commands recorded on the calling thread |
| `BB_VK_RECORD_THREADS` | =N (1-8): Vulkan recording threads (default 2 from 8 hardware threads) |
| `BB_VK_SEGMENT_KB` | =N (default 256): recording segment size in KiB |
| `BB_VMA_BLOCK_MB` | =N (default 64): VMA block size |
| `BB_VMA_DEDICATED_MB` | =N (default 4): images from this size get dedicated memory |
| `BB_VO_FLIP_DEFER_LABEL_WAIT` | =0/1 (default 0, opt-in): defer VideoOut EOP flip buffer-label readiness waits off the GfxFlip IRQ mutex after snapshotting presenter frames in stream order, waking on GPU timeline or VO label completion with port and buffer generation guards; =0 keeps synchronous GfxFlip polling |
| `BB_VO_LABEL_DRAIN` | =0: a display-buffer wait whose label is free already does not drain the draw pipe first (default 1: once a frame the recording side catches up) |
| `BB_VRAM_FLOOR_IDLE_SECONDS` | =N (default 30): mirror floor idle time before textures make room |
| `BB_VRAM_IDLE_SECONDS` | =N (default 60): VRAM copies unused this long are given back |
| `BB_VRAM_LIMIT_MB` | =N: the driver's VRAM budget taken as at most N MiB |
| `BB_VRAM_PRESSURE_IDLE_SECONDS` | =N (default 10): under pressure, VRAM groups unused this long go |
| `BB_VRAM_PROMOTE_PERCENT` | =N (default 90): no new VRAM copies past this share of the budget |
| `BB_VRAM_TRIM` | =1/0 (default 1): trim oversized static VRAM allocations (StagingBufferPool keep/initial segments 128/32 MiB, ObjectMotion 1 Mi vertices / 32 MiB, MirrorPoolCap 64 MiB); =0 restores legacy defaults |
| `BB_VSHARP_SNAPSHOT` | =1: (default off) the draw's V#s resolved by the pipeline selection are reused by the constant ring's copies and the vertex-stream notes, not read again |
| `BB_VULKANINFO` | path of vulkaninfo for the launcher |
| `BB_WORKER_DMA_HOIST` | =0/1 (default 1): hoist hazard-free guest-memory 0x50 DMA_DATA copies and fills into prologue_cb ahead of open render passes with an 8-slot WAW/RAW copy tracker; =0 keeps inline DMA in stream order via suspend/resume |
| `BB_WORKER_INLINE_EOP` | =0/1 (default 1): emit 0x47 EVENT_WRITE_EOP labels inline inside active dynamic rendering passes via vkCmdWriteBufferMarker2AMD (with coalesced vkCmdUpdateBuffer fallback when unavailable) and record interrupt EOPs for bb:GpuSignals; =0 falls back to CommandProcessor |
| `BB_WORK_RETIRED` | =0: the recording thread and fences do not wait for retired work |
| `BB_ZCP_COMPACT_ACCUM` | =0/1 (default 1): index Zero-CP SegmentAccumulator and LookupCurrentRegValue in O(1) via CompactRegIndex + known[28] + dirty_lines[2] with O(dirty cache lines) Clear() reset in the translation layer; =0 falls back to pending_regs |
| `BB_ZERO_CP` | =1 (default) / =0 / =off / =dry_run: convenience alias for BB_ZERO_CP_ASSEMBLER when BB_ZERO_CP_ASSEMBLER is unset (=0 / =off rolls back) |
| `BB_ZERO_CP_ALLOW_UNMET_WAIT` | =0 (default 1): allow unmet WaitRegMem labels inside Zero-CP plans (handled natively by RunZeroCpPlan Status::Wait) unless followed by CondExec or active SetPredication in the same submission |
| `BB_ZERO_CP_ASSEMBLER` | =1 (default) / =0 / =off / =dry_run: run SubmitGfx Zero-CP assembler with versioned CCB constant-RAM snapshots and uncovered-packet fallback (=dry_run verifies all 5 state domains against live CommandProcessor execution; =1 bypasses PM4 walk on covered submissions; =0 / =off rolls back; falls back to BB_ZERO_CP when unset) |
| `BB_ZERO_CP_ELIDE_SEGMENTS` | =0/1 (default 1): capture non-span elided register, compute-shader, extent-hint, and CLEAR_STATE mutations per DcbStream under BB_GNM_DCB_REPLACE=elide and replay them in ZeroCpAssembler without reading elided guest PM4 words in the translation layer; =0 disables elided segment publication |
| `BB_ZERO_CP_FLUSH_SPANS` | =1 (default) / =0: flush pending GameVkDirect spans in RunZeroCpPlan before CcbDump and before EndGraphics/retire_submission to match RunGraphicsImpl and prevent stale mirror BDA reads across submission retirement (=0 restores legacy Zero-CP behavior) |
| `BB_ZERO_CP_IDLE_SLEEP` | =0 (default 1 with BB_ZERO_CP_ASSEMBLER=1): skip the 200 us busy-spin on bb:GpuComm in WaitForWork so bb:GpuComm sleeps immediately on submit_cv on covered frames |
| `BB_ZERO_CP_MAX_QUEUE` | =64 (default): bounded non-blocking capacity of ZeroCpSubmitQueue before clean fallback to CommandProcessor |
| `BB_ZERO_CP_PLAN_POOL` | =0 (default 1): reuse 64-slot AssembledSubmissionPlan buffers, per-thread scratch + O(1) SubmissionRegShadow, and skip steady_clock::now() when Zero-CP telemetry is disabled |
| `BB_ZERO_CP_RECORDS` | =0 (default) / =1 / =verify: emit 32-byte POD non-draw DCB records in Gnm::DrawCommandBuffer hooks (=verify checks bit-exact agreement against live PM4 packets in CommandProcessor::SubmitGfx) |
| `BB_ZERO_CP_SKIP_COPY` | =0 (default 1 with BB_ZERO_CP_ASSEMBLER=1): skip SubmittedCopy allocation, memcpy, and InspectSubmittedCopy on covered Zero-CP submissions (lazily materializes SubmittedCopy only on fallback) |
| `BB_ZERO_CP_STRICT_COMPUTE_SYNC` | =0 (default 1): enforce chronological compute-dispatch barriers before early COND_EXEC and SET_PREDICATION evaluation in Zero-CP assembler |
| `BB_ZERO_CP_TRACKER_RING` | =0 (default 1): use O(1) power-of-two SubmitSlot hash-ring and monotonic entry ring in ZeroCpInFlightTracker instead of linear deque scans and erase_if shifts |

## Diagnostics (434)

Logs, dumps, traces, probes and experiments, for finding bugs. Most cost frame time; none is meant for playing.

| Variable | What it does |
|---|---|
| `BB_ARENA_VRAM_ONLY` | =1 (tests): the arena in VRAM only, as NVIDIA's sparse buffers |
| `BB_AUDIO_DUMP` | =dir: raw converted PCM per audio port |
| `BB_AUDIO_STATS` | set: audio port statistics |
| `BB_AUDIO_TRACE` | =1: Ajm instance configurations and jobs that fail |
| `BB_AVPLAYER_TRACE` | =1: the game's movie player calls with results and times |
| `BB_BARRIER_LOG_AFTER` | =cs hash: the first barrier flush after each dispatch of that program prints its image barriers (12 times) |
| `BB_BARRIER_STATS` | =1: images whose subresource states cost the most |
| `BB_BARRIER_WHY` | =hash: the buffer bindings that make that shader's draws and dispatches wait for a barrier |
| `BB_BDA_LOG` | set: GPU addresses of buffer sources, to place a GPUVM fault |
| `BB_BIG_ALLOC_STACKS` | =1: call stacks of device memory allocations of 64 MiB and more |
| `BB_BIG_BINDINGS` | =bytes: buffer bindings at least that large by shader and slot, every 10 s |
| `BB_BINDLESS_TICK_CHECK` | =1 (diagnostic, default 0): counts (and prints the first few) bindless releases whose retire tick the GPU already passed, image and sampler separately, and of those the ones released while the port was still recording beyond the GPU; the frame line prints the window's counts. Confirms or refutes a frozen NotifyTick under BB_V2_READY (BB_BINDLESS_READY_TICK) |
| `BB_BREADCRUMBS_STALL` | =1: on a stall, name the recorded command the GPU marker has not finished (it may not be submitted yet; needs BB_BREADCRUMBS) |
| `BB_BREADCRUMB_READS` | =1 / 0: breadcrumbs of T# and V# reads everywhere / nowhere (default: NVIDIA only) |
| `BB_BUFFER_STATS` | =1: how many frames behind the GPU is when a frame starts |
| `BB_CACHE_TRACE` | =1: the pipeline cache preload's decisions: each metastage it skips or rejects and why (a diagnostic of stale pipelines) |
| `BB_CAMERA_FRAME_LOG` | set: projection of every G-buffer pass's camera with its GPU frame |
| `BB_CAMERA_INVERSE` | =own: motion vectors from the inverse of the view matrix instead of the game's stored one |
| `BB_CAMERA_LOG` | set: camera position every 100 ms |
| `BB_CAMERA_Y` | =up / down: force the camera's y direction for motion vectors |
| `BB_CAMLOG` | set: camera yaw when it changes (#325) |
| `BB_CAPTURE_DIR` | folder for frame captures (BB_CAPTURE_TRIGGER) |
| `BB_CAPTURE_TRIGGER` | =file: creating that file records the next frame for the frame analyzer |
| `BB_CE_STATS` | =1: what the constant engine's dumps feed |
| `BB_CE_WAIT_LOG` | set: constant engine waits that were not satisfied |
| `BB_CE_WATCH` | =hex address: constant RAM dumps and WRITE_DATA packets over that address |
| `BB_CLOTH_DAMPING` | =0: cloth damping and time-corrected Verlet as the frame's, not as at 60/30 FPS |
| `BB_CLOTH_STIFFNESS` | =value: cloth stiffness bound at any frame rate |
| `BB_CLOTH_TIME` | =0: the cloth's and plants' step follows the frame's time at once, not a steady one |
| `BB_COHERENCE_CENSUS` | =1: memory coherence census (with BB_GNM_LIB): object classes, write paths and the cost of write tracking, printed with the registry report |
| `BB_COMPILE_TRACE` | =1: every shader and pipeline compiled during the session |
| `BB_COMPUTE_CACHE_STATS` | =0/1 (default 0): print periodic ComputeDispatchCache hit/miss, invalidation, eligibility, and per-phase timing breakdown in DispatchDirect/DispatchRecord |
| `BB_CONSTRAM_WAIT_LOG` | set: constant RAM dumps that waited for the GPU, sampled |
| `BB_COPY_SHADER_TRACE` | set: the copy shader's buffers every 2 s |
| `BB_COPY_WHERE` | =1: the copy shader's sources and destinations per frame, VRAM or in place (log lines) |
| `BB_CP_CENSUS` | =1: every 5 s, the compute queues' submissions, dispatches, WAIT_REG_MEM, semaphore waits/signals and releases per frame and per virtual queue |
| `BB_CP_JUMP_TRACE` | =1: the body layout of the COND_EXECs seen (first of each) and their counts every 5 s; a bad-packet report always prints the last jump |
| `BB_DCB_STATS` | =1: structure of the graphics command buffers |
| `BB_DCB_THREADS` | =1 (with BB_GNM_LIB): which guest threads write draw command buffers (setVsharpInUserData calls per thread and distinct DrawCommandBuffer objects), printed every ~5 s |
| `BB_DEBUG_KEEP` | tools/debug_attach.sh --keep sets it: gdb detaches instead of killing the process |
| `BB_DEBUG_MOTION` | =1: motion vectors blended over the picture |
| `BB_DEBUG_OUT` | tools/debug_attach.sh sets it: the report file its gdb script writes |
| `BB_DISPATCH_LOG` | =1: the shape of each kind of compute dispatch, once |
| `BB_DISPATCH_START_LOG` | set: dispatches with a nonzero thread group start |
| `BB_DISPLAY_WATCH` | set: every draw into a display buffer with its sizes and state |
| `BB_DISPLAY_WATCH_TARGET` | =hex address: also every draw into that color target |
| `BB_DLSSG_CAMERA_MOTION` | =0: DLSS-G told the vectors have no camera motion |
| `BB_DLSSG_DEPTH_INVERTED` | =1: DLSS-G told the depth is the other way round |
| `BB_DLSSG_HUDLESS` | =0: DLSS-G gets no hudless frame |
| `BB_DLSSG_MATRICES` | =0: DLSS-G gets no camera matrices |
| `BB_DLSSG_MVEC_SCALE` | =f: DLSS-G motion vector scale (default 1) |
| `BB_DLSSG_PREFILL` | =0: DLSS-G outputs not filled with the real frame first (black frames when it skips) |
| `BB_DLSSG_SUBRECTS` | =0: DLSS-G gets no input sub-rectangles |
| `BB_DRAW_BREADCRUMBS` | =1 (default 0): emit per-draw VK_AMD_buffer_marker breadcrumbs instead of pass-level and dispatch-level breadcrumbs |
| `BB_DRAW_CENSUS` | =1: every 5 s, how many draws the previous frame already had and what differs, and stage B time by draws in a render pass (render/draw_census.h) |
| `BB_DRAW_SPLIT` | =verify: check that the prepared draw binding context is unchanged by the record phase; prints mismatches every 5 s |
| `BB_DRAW_STAT_SPANS` | =1: print the recorded-span draws and a us/draw corrected for them next to the classic Frame stats line (default: off) |
| `BB_DRAW_WATCH` | =1: draws whose viewport, targets or textures differ from the previous frame's |
| `BB_DRAW_WATCH_TEXTURES` | set: BB_DRAW_WATCH also lists bound textures |
| `BB_DUMP_DIR` | =dir: where upscaler dumps go (default out/dump) |
| `BB_DUMP_EVERY` | set: dump every frame while the trigger file exists |
| `BB_DUMP_FRAMES` | =N: frames per upscaler dump (default 8) |
| `BB_DUMP_GOT` | =offset: which host function a guest GOT slot calls |
| `BB_DUMP_ONLY` | =name,name: dump only those upscaler images |
| `BB_DUMP_SHADERS` | =1: translated shader programs written to the dump folder |
| `BB_DUMP_TRIGGER` | =file: creating it dumps the upscaler's inputs and outputs |
| `BB_DYNAMIC_STATE_ALWAYS` | =1: all dynamic state set again at every draw |
| `BB_DYNSTATE_CHECK` | =1: the scissor each command buffer really has, and who set it |
| `BB_EFFECT_DUMP` | set: the game's effect options objects every 10 s |
| `BB_EFFECT_TIME` | =0: effects step by the frame's time, not in whole 1/60 s steps |
| `BB_EMULATE_NV_LIMITS` | =1 (Pascal, tests on AMD) / =turing (Turing and later): BB_IMITATE_NVIDIA plus NVIDIA's 32-lane subgroups (required where the driver lists the stage) and no VK_AMD_* device extensions except VK_AMD_device_coherent_memory; =turing also keeps VK_KHR_fragment_shader_barycentric |
| `BB_EXPERIMENT_CYCLE` | =bits,bits,...:seconds: the experiment bits step through the list, over and over (test builds) |
| `BB_EXP_BARRIER_ALL` | set (experiment): a full memory barrier before every draw and dispatch |
| `BB_EXP_BARRIER_TARGET` | =hex address (experiment): a full barrier before each draw into that target |
| `BB_EXP_CALLS_PHASES` | bitmask (diagnostic, with BB_PASS_POOL_LOCK=calls): the pool's cache lock around phases of a worker: 1 draw state, 2 BindResources, 4 BeginRendering + inputs, 8 the rest of a draw, 16 the whole packet, 32 a dispatch, 64 the pass closing, 128 only its seal, 256 only its stitch (2026-11-13: 16+64 gives right frames, 128 nearly) |
| `BB_EXP_CONSTRAM_FINISH` | =1 (experiment): every constant RAM dump waits for all earlier GPU work |
| `BB_EXP_COPY_SRC_SNAPSHOT` | set (experiment): copy shader sources snapshotted as with the old memory model |
| `BB_EXP_CPU_READS_GPU_WAIT` | set (experiment): CPU-side reads also wait for the GPU, as before |
| `BB_EXP_DMA_UNTRACKED` | set (experiment): stages reading memory through pointers count as unlisted reads |
| `BB_EXP_DUMP_WORKERS_AT` | =seconds (diagnostics): then the call stacks of every bb:* thread and of the image cache lock's owner (pass pool deadlocks) |
| `BB_EXP_EXTRA_BREAKS` | =N (experiment): the render pass ended before every Nth draw, to measure breaks |
| `BB_EXP_FINISH_BEFORE_TARGET` | =hex address (experiment): the GPU finishes everything before a draw into that target |
| `BB_EXP_FINISH_FRAMES` | set (experiment): the GPU finishes each frame before the next |
| `BB_EXP_FLIP_FINISH` | set (experiment): the flip is signalled once the GPU has run the frame |
| `BB_EXP_FLIP_LAG` | set (experiment): at most one frame in flight |
| `BB_EXP_NOTED_GPU_WAIT` | set (experiment): constant RAM waits cover every read noted on stage A, as before |
| `BB_EXP_NO_CACHES_LOCK` | =1 (A/B): the sequencer's submission does not take the pass pool's owners lock around the buffer cache (render/pass_pool_caches_lock.h) |
| `BB_EXP_NO_FLUSH_FULL` | =1 (with BB_PASS_POOL_TASKS=signals): a pass with no segment left waits for the workers instead of an asynchronous submission (A/B) |
| `BB_EXP_NO_MEMORY_HOOKS` | set (experiment): no guest hooks for GPU allocations and copies |
| `BB_EXP_NO_STREAM` | set (experiment): nothing goes through the stream buffer |
| `BB_EXP_PAGED_IN_PLACE` | =1 (experiment): paged buffers bound in place |
| `BB_EXP_PASS_CONTENT` | =1 (BB_PASS_POOL=worker, default off): private image content per pass, validated and published atomically at stitch. Initial ordered reference mode; bypassing signal/DMA tasks and the temporal ordered lane are disabled until GPU body replay is implemented. =2: observe mode, workers not forced into order (BB_PASS_POOL_ORDERED decides), conflicts counted and published anyway without replay (frame may be wrong), log Pass content ... conflicts |
| `BB_EXP_PASS_DEPS` | =1 (BB_PASS_POOL=worker, 3.0e): a pass worker waits for the earlier passes it depends on (their render targets it looks up, compute passes before it) instead of recording over caches they have not changed yet (render/pass_deps.h) |
| `BB_EXP_PASS_JOURNAL` | =1 (BB_PASS_POOL=worker, default off): observe image reads/uploads and image/buffer writes in recording and pass order; report stale uploads, unpublished uploads, future metadata and aliases. Does not defer/drop commands or fix conflicts (render/pass_journal.h) |
| `BB_EXP_POOL_BEFORE_SCENE` | =1 (BB_PASS_POOL=worker, T2-BB.1): while the temporal upscaler follows the frame, the passes before the frame's first draw into the scene colour still go to the pool (shadows, G-buffer, lighting); =1 with BB_EXP_POOL_BEFORE_SCENE_STATS=1 prints the split every 10 s |
| `BB_EXP_POOL_BEFORE_SCENE_STATS` | =1: BB_EXP_POOL_BEFORE_SCENE's packets to the pool / in order, every 10 s |
| `BB_EXP_POOL_DMA_TASK` | =1 (with BB_PASS_POOL_TASKS=signals, T2.3): a DMA_DATA task runs on stage B without waiting for the pass workers, under their owners lock |
| `BB_EXP_POOL_ORDERED_LANE` | =1 (BB_PASS_POOL=worker, 2+ workers, T2-BB.1): while the temporal upscaler follows the frame, its in-order draws go to the first pool lane (after 120 frames with the same scene colour) instead of waiting for every worker on stage B |
| `BB_EXP_POOL_OWNERS` | =1 (diagnostics, BB_PASS_POOL=worker): report when a pass worker takes the sequencer's direct path (Scheduler::Record while direct_mode is set, or any Scheduler::CommandBuffer call), once per kind with the stack |
| `BB_EXP_PUSH_REPEAT` | =1: every 5 s, how many of a draw's pushed descriptors equal what the same binding of the same pipeline layout held at the previous push |
| `BB_EXP_RESET_MEMOS` | =bits (diagnostics): a pass worker clears these memos at each pass (1 texture sets, 2 image descriptions, 4 begin memo, 8 last targets, 16 dynamic state, 32 vertex layouts, 64 pass targets) |
| `BB_EXP_SEQ_STATS` | =1 (BB_PASS_POOL=worker): every 5 s, the sequencer's waits for every worker by cause (task function, display pass +0x1, no free segment +0x2, upscaler or open occlusion query +0x3) |
| `BB_EXP_SETTLED` | =1: every 5 s, the share of draws whose stage B path recorded no barrier, image transition, slow render pass begin or upload (a short recording path's reach) |
| `BB_EXP_SHARED_WORKER` | =1 (diagnostics): every pass worker uses the first one's draw state |
| `BB_EXP_STAGE_SIG` | =1: every 5 s, stage A ring bindings per stage and how often a stage's whole user data (and the buffer binding generation) equals the same program's previous draw |
| `BB_EXP_SUBMIT_NO_WAIT` | =1 (default off, with BB_PASS_POOL=worker): the end of a guest submission and a submission for want of segments go out without waiting for the pass workers (mirror moves wait for a submission with no pass open); a pass of a later guest submission records after the earlier ones are stitched. Right frames with one worker (Bloodborne PC 64-68 FPS); with several workers the passes start in order (out of order inside a submission broke frames) |
| `BB_EXP_TEXEL_STATS` | =1: every 5 s, why the texel buffer image check is not answered by its miss memo (slot taken by another range, images changed) |
| `BB_EXP_TRANSIT_TARGET` | =hex address (experiment): that target goes through TransferSrcOptimal |
| `BB_EXP_TRUST_CONSTS` | =1 (experiment, UNSAFE): with BB_GNM_DIRECT_CONSTS a small read-only constant buffer is bound where it is with no per-binding check and no pending-read note; measures what that work costs stage A |
| `BB_FAULT_WAIT` | =1: a fatal fault or GPU-library assertion keeps the process alive for a debugger (tools/debug_attach.sh, docs/DEBUGGING.md) |
| `BB_FENCE_DELAY_TEST` | =1 (test): every 200th fence comes 80 ms late |
| `BB_FFX_FG_DEBUG` | =1: AMD's frame generation draws its tear lines and reset marks |
| `BB_FG_DUMP_TRIGGER` | =file: creating it saves real and generated frames, raw |
| `BB_FG_LUT` | =0: generated frames without the game's display LUT |
| `BB_FG_PROFILE` | =1: GPU time of each FSR 3.1 frame generation pass |
| `BB_FILE_TRACE` | =1: every guest path the game opens or checks (mods, missing files) |
| `BB_FINAL_DUMP_TRIGGER` | =file: creating it saves the presented frame |
| `BB_FI_CHECK` | =1: frame interpolation samples drawn as their difference to the SDK's |
| `BB_FORCE_F16C_EMU` | =1: even on a CPU with F16C, run VCVTPH2PS/VCVTPS2PH through the trampolines (A/B; counts every 5 s) |
| `BB_FORCE_SSE4A_EMU` | =1: even on a CPU with SSE4a, run EXTRQ/INSERTQ through the trampolines (unhookable sites: SIGILL; A/B; counts every 5 s) |
| `BB_FPS_PRINT` | =1: the present rate every 5 s, without BB_FRAME_STATS's cost |
| `BB_FRAME_DT_SMOOTH` | =a (0..1): the game's frame step follows the measured frame time smoothed by a |
| `BB_FRAME_GEN_ONLY` | set: only the generated frames are shown |
| `BB_FRAME_LOG` | =path (with BB_FRAME_STATS): one line per flip |
| `BB_FRAME_STATS_CPU_WINDOW` | =1 (with BB_FRAME_STATS): print exact flip count and monotonic boundaries for external CPU snapshots |
| `BB_FREE_CHECK` | =1: guest heap corruption diagnostic around the free list |
| `BB_FSR411_POSTPASS` | =lds / orig: FSR 4.1.1 post pass variant |
| `BB_FSR4_MODEL_CYCLE` | =N: the FSR 4 model switched to the next one every N frames |
| `BB_FSR4_MOTION_Y_FLIP` | =1: flip motion vector Y passed to FSR 4 |
| `BB_FSR4_PROFILE` | =1: FSR 4.1.1 GPU time per pass every 300 frames |
| `BB_FSR4_STATS` | =1: driver statistics of every FSR 4 pass (fsr4-bench --stats) |
| `BB_GAME_ASSERT_STOP` | =1: the game's known harmless asserts stop it, as before |
| `BB_GAME_ASYNC_REPORT` | =seconds: BB_GAME_ASYNC prepared/hit/mismatch statistics every N seconds (default 0: off) |
| `BB_GAME_HUGE` | =0 (tests): no huge pages for the game's image |
| `BB_GAME_MENU_TRACE` | =1: how often the game asks for the port's menu texts |
| `BB_GAME_PROFILE` | =none: no game profile (hooks, fixes), the plain runtime |
| `BB_GAME_PROFILES` | =0: no knowledge profile files (profiles/<game>.toml, docs/MODDING.md), the code profile only |
| `BB_GAME_VK_DIRECT_GATE_CHECK` | =1: count the draws the per-draw Ready gates the old path asks would refuse among the draws D1 records (stage roots or V# buffers in CE RAM or not backed for the page table, an unready program, a stage state the GNM admission did not admit); the report prints the counts every 5 s (default: off) |
| `BB_GAME_VK_DIRECT_PROFILE` | =1: CPU time per direct-path site and per CP PM4 opcode, plus libGnm hook installation status, with BB_GAME_VK_DIRECT_REPORT=1 |
| `BB_GAME_VK_DIRECT_PROFILE_CPU` | =1 (Linux, with BB_GAME_VK_DIRECT_PROFILE): time game-thread draw recording with thread CPU clocks and report exclusive RecordDraw scopes |
| `BB_GAME_VK_DIRECT_REPORT` | =1: game-side recorder span/draw/fallback counters every 5 s |
| `BB_GAME_VK_DIRECT_TICK_CHECK` | =1 (with BB_GAME_VK_DIRECT_SUBMIT_TICK=1; the recording tick of the old path is not a submitted one): assert that a recycled secondary's retirement tick is a submission already handed to the queue, and that a reused buffer's tick finished on the GPU (default: off) |
| `BB_GAME_VK_FRAME_FATES` | =1 (default 0): log per-frame 1% low GameVkDirect draw fate deltas (record rejects, span close reasons, execute rejects) on frames with non-span draws >= BB_GAME_VK_FRAME_FATES_MIN_NONSPAN or frame_ms >= 11.0 |
| `BB_GAME_VK_FRAME_FATES_MIN_NONSPAN` | =N (default 150): minimum non-span draws in a frame to trigger BB_GAME_VK_FRAME_FATES logging |
| `BB_GARLIC_VRAM_RANGE` | =begin:end: VRAM copies only for guest addresses in that range |
| `BB_GC_TRIGGER_MB` | =N: the texture collector starts at N MiB (tests) |
| `BB_GNM_BUILD_CENSUS` | =1: at each libGnm draw import (sceGnmDrawIndex*), on the game's thread: how much of a draw's pipeline state the command buffer has set by then (run lengths, CLEAR_STATE, VS/PS/CB0/DB set in the run), every 5 s |
| `BB_GNM_CENSUS` | =1: calls per Gnm function, printed |
| `BB_GNM_CENSUS_FILE` | =path: every Gnm function's total calls written there |
| `BB_GNM_CENSUS_RANGE` | =first:last: census only for those table indices (bisecting) |
| `BB_GNM_DCB_REPLACE_STATS` | =1 (default 0): always accumulate per-call BbGnmDcbReplace counters even when BB_GAME_VK_DIRECT_REPORT=0 |
| `BB_GNM_FAST_HOOKS` | =0: with BB_GNM_LIB, the libGnm observers use the full register-snapshot trampoline and keep a registry entry for every constant-buffer slice (default 1: the cheap entry trampoline, constant-buffer slices only in the recent cache) |
| `BB_GNM_LIB` | =0: disable the libGnm replacement layer (default on): match the signature base in the loaded image and install the implementations; with BB_GNM_FAST_HOOKS only the constant producers are hooked and the rest is covered at near-zero cost |
| `BB_GNM_LIB_MODE` | =replace: run every replaceable libGnm implementation instead of the game's function (default: observe) |
| `BB_GNM_LIB_REPLACE` | =name[,name]: replace only these libGnm functions |
| `BB_GNM_LIB_REPORT` | =seconds: object registry and T#/V# hit statistics every N seconds (default 5, 0: off) |
| `BB_GNM_LIB_VERIFY` | =1 (with BB_GNM_LIB): compare T#, V# and render-target metadata recorded by the libGnm observers with what the PM4 decoder and draw path read, reported every BB_GNM_LIB_REPORT seconds |
| `BB_GNM_NATIVE_ONLY` | =1: native Gnm observers without checksum analysis |
| `BB_GNM_OBSERVE` | =1: submitted command buffers checked against the hooked API calls' packets |
| `BB_GNM_RACE_STACKS` | =1: call stacks of racing Gnm command buffer writers |
| `BB_GNM_READY_CAPTURE` | =shadow: record each Ready-admitted draw as a compact admission record (both stages' programs and user data with their valid/libGnm masks, the draw's arguments) stitched from its command buffer in submission order, and compare it with the PM4 state at the draw; the table grows with the in-flight window and never overwrites an unread live record (off by default, no cost) |
| `BB_GNM_READY_CAPTURE_ASYNC` | =1: queue the submission's command buffer and stitch it on the capture's worker thread; the game thread only enqueues (needs BB_GNM_READY_CAPTURE=shadow) |
| `BB_GNM_READY_CAPTURE_KEY` | =shadow: the Ready record also carries the missing key registers, the draw's arguments, the admitted stages' fetch spec/flags/MRT mask and the port's ordered-task positions; the GraphicsPipelineKey rebuilt from the record is compared with stage B's pipeline key field by field (also turns the pass record on; off by default) |
| `BB_GNM_READY_CAPTURE_PASS` | =shadow: join the recorded draws and stream events with stage B by packet address and submission stamp and report the pass boundaries, pass signatures and pipeline keys both sides would cut (also turns the capture on; off by default) |
| `BB_GNM_READY_CAPTURE_PROFILE` | =1 (diagnostic, default 0, with BB_GNM_READY_CAPTURE=shadow): the submission fold prints where its time goes, per part (generation lookup, state copy in/out, the register walk, the per-packet provenance+apply, the record admission verdict, the compact record publish, the pass record, the table note and the fallback mirror), in us/draw of the fold thread; the rdtsc pairs make the profiled run itself slower, so only the shares are meaningful; off by default |
| `BB_GNM_READY_HOOK_SUMMARY` | =shadow/=1 (default off, needs BB_GNM_READY_CAPTURE's v2 fold): the libGnm hook parses each call's own written range once, while it is hot, and stores a compact summary (the recorded SPI_SHADER_PGM/USER_DATA words with their libGnm provenance, the draw packets, CLEAR_STATE and the invalidation packets); at submission the fold replays the summaries instead of walking the submitted words, O(calls) instead of O(packets), and a range the summaries do not cover (an unhooked call, an indirect buffer, an allocate-fill-later block, an evicted generation) falls back to the word walk. =shadow runs both and compares every draw's admission inputs (mismatches per field in the report) and changes no decision; off adds no hook work and keeps the word path byte for byte. Only the record-admission-only fold (BB_V2_READY_ADMIT_FAST) on the submission thread uses the summaries |
| `BB_GNM_READY_PROBE` | =1: Ready-draw coverage probe: every libGnm command buffer method is captured, only draws BbGnmReady admitted are counted, per field group (programs, user data, blend, depth, raster, vertex/index, targets, viewport/scissor, draw args) |
| `BB_GNM_SHADOW` | =1: draw state from hooked libGnm calls, compared with the PM4 register state |
| `BB_GNM_TABLE` | =name: force the libGnm build table whose name contains this text instead of picking it by matching prologues |
| `BB_GNM_TRACE` | =offset[:count]: arguments, caller and packets of that Gnm function |
| `BB_GNM_WRITES_TRACE` | =1: recent Gnm builders overlapping a bad submitted buffer |
| `BB_GPL_MISS_DIAG` | =0/1 (default 0): print a structured diagnostic diff to stderr on every runtime GPL PreRaster or FragmentShader library miss after ShaderScanner finishes (scanner lookup/refusal status, mismatched GPL key fields, and StageInfo/ReadyInfo synthesis vs runtime Draw diffs); =0 has zero runtime overhead |
| `BB_GPU_LOG` | =trace / debug / info / warning / error: GPU layer log level |
| `BB_GPU_PROFILE_DRAWS` | =1: the GPU profiler times every draw |
| `BB_GPU_PROFILE_PREP` | =1 (with BB_GPU_PROFILE=1): the Ready flat-prep compute dispatch and its two pipeline barriers take a GPU-profile timestamp of their own, so their time is not charged to the game's previous dispatch or the next render pass |
| `BB_GPU_PROFILE_SPLIT` | =1: the GPU profiler separates GPU work from submission gaps, lists the 10 heaviest labels, and gives commands after a dispatch their own label until the next mark |
| `BB_GPU_PROFILE_TOP` | =N: the GPU profiler prints the N heaviest labels (default 30) |
| `BB_GPU_WATCHDOG_STACKS` | =1: when the GPU watchdog fires, print every thread's stack (the loader's SIGUSR2 dump), the ordered submission's stage and the owners of submit_mutex and QueueMutex |
| `BB_GPU_WRITE_WATCH` | =hex address: GPU writes noted over the 64 KiB page holding it |
| `BB_GUEST_HOOK_TRAPS` | =1: guest hooks stay int3 traps instead of native detours |
| `BB_GUEST_WHOLE_CHUNKS` | =1 (tests): as if offset mappings failed (the NVIDIA path) |
| `BB_GX_QUERY_FAIL` | =N: every Nth GX query creation fails as with a full heap |
| `BB_HEAP_DUMP` | =addr,...: those guest objects and the ones they point to |
| `BB_HEAP_FIND` | =hex value: once, 60 s in, where the game's data holds that value |
| `BB_HEAP_HOOKS` | =0 (bisecting): the heap's ranges not reported |
| `BB_HEAP_SITES` | =1: the game's malloc replacement sites |
| `BB_HEAP_TRACE` | =1: which 16 MiB ranges the game's GPU allocators hand out, every 60 s |
| `BB_HEAP_WALK` | =core,...: walk of the game's range allocator cores |
| `BB_HLE_FLATBUF_VERIFY` | =N: byte-compare the first N flatbuf image copies (and check the clears) against the shader's memory result |
| `BB_HLE_OFF` | =mask (experiment): 1 image copy, 2 metadata clear, 4 image clear run as real shaders |
| `BB_HLE_STATS` | set: how often the compute shader substitutions fire |
| `BB_HOST_ONLY` | =phys,... (experiment): those direct allocations in host memory only |
| `BB_HOT_CONSTS_CENSUS` | =1: every small read-only constant snapshot is classified by where its address comes from (command buffer, DumpConstRam target, Buffer.initAsConstantBuffer engine ring, other split by guest mapping), with bindings/bytes/time and 64-KiB top regions; Buffer.initAsConstantBuffer also counts engine-ring laps; reports every BB_GNM_LIB_REPORT seconds |
| `BB_HUD_DX` | =f: another HUD shift |
| `BB_IMAGE_CLEAR_LOG` | =1: why an image clear went to the real shader, once per reason |
| `BB_IMAGE_COPY_LOG` | set: also why a large copy shader was not substituted |
| `BB_IMAGE_SYNC_LOG` | set: images refreshed most per 5 s, with their flags |
| `BB_IMAGE_WATCH` | =address: what happens to the image at that address |
| `BB_IME_TEXT` | =text: the on-screen keyboard answers with that text at once (tests) |
| `BB_IMITATE_NVIDIA` | =1 (tests on AMD): the port treats this GPU as NVIDIA's |
| `BB_IMPORT_LOG` | set: lazy import requests per 10 s |
| `BB_IMPORT_TRACE` | =lo-hi (MiB): who asked for imports starting there |
| `BB_IMPORT_WRITTEN_BUDGET` | =1 (tests): written bindings under the import budget too, as before |
| `BB_INF_CAM_LOG` | =1: inFAMOUS camera position and view direction every 0.5 s (the upscaler's camera tracking; =path: written there) |
| `BB_INF_JITTER_LOG_TARGETS` | =1: inFAMOUS: the scene pass's MRT and depth addresses and view extents (for BB_PASS_DUMP) |
| `BB_INPLACE_READ_CHECK` | =1: checks of the GPU's in-place reads of game memory |
| `BB_INTERNAL_CRUMBS` | =1: crumbs on our own copies, clears, barrier batches, internal dispatches (V2 Ready prep, indirect guards, occlusion resolve, prep arena) and the end of every command stream, so a hang between two draws names the command it is stuck in (needs BB_BREADCRUMBS; costs markers) |
| `BB_LABEL_TRAP` | =1 / 2: with BB_FREE_CHECK, read-only label pages first |
| `BB_LANG_TABLES` | set: the sell regions' language tables (#269) |
| `BB_LAYER_BOUND_STATS` | =1: per-block bound stamps and the layer report by block bound (costly: every block of every binding) |
| `BB_LAYER_CHECK` | =1: stop on a stale page table entry of the layer |
| `BB_LAYER_MARK_LOG` | =lo-hi (hex): who marks layer blocks there as the CPU's |
| `BB_LAYER_PAGED` | =0 (tests): huge bindings cut in place instead of the page table |
| `BB_LAYER_PAGED_STATS` | set: paged bindings per shader every 5 s |
| `BB_LAYER_PROBE` | =1: GPU writes kept in place because the CPU once wrote the block |
| `BB_LAYER_VERIFY` | =1 / 2: verify the layer's mirrors (2: also those a paged binding reads) |
| `BB_LAYER_WATCH_HOT` | =1 (experiment): often written blocks watched and uploaded after every write |
| `BB_LAYER_WRITE_LOG` | set: large GPU writes kept in place, and the images near them |
| `BB_LIST_UNRESOLVED` | =1 (porting another game): every unresolved import, once |
| `BB_LOW_INFO_TEST` | set: test of the memory queries for the game's statics (#282) |
| `BB_MEMORY_LOCK_REPORT_MS` | =N (default 20, 0 off): memory map lock holds longer than this, with the code |
| `BB_MENU_KEYS_FILE` | =file (scripted tests): menu key tokens read from it |
| `BB_MENU_POINTER_FILE` | =file (tests): menu pointer moves and clicks read from it |
| `BB_MENU_POINTER_LOG` | =1: the signals of the in-menu check, with every change |
| `BB_META_FIXED_BASE` | set: shader prediction from metadata at a fixed program base |
| `BB_META_NO_SYNTH` | set: shader prediction without synthesized inputs |
| `BB_META_RECIPE_FETCH` | set: shader prediction without generated fetch shaders |
| `BB_MIRROR_TRACE` | set: mirror creation and growth |
| `BB_MOD_TRACE` | =1: every file a mod replaces |
| `BB_MOTION_SELECT_LOG` | =1: each G-buffer vertex shader once with the motion vector selection |
| `BB_MOTION_TRACE` | =file: the frame after the file appears prints its motion draws |
| `BB_MSG_TRACE` | =1: the game's text lookups per 2 s by category (#255) |
| `BB_NGS2_TRACE` | =1: NGS2 voice events that may be heard as clicks, every 10 s |
| `BB_NGX_LOG` | =1 / 2: NVIDIA NGX log into the port's (2: verbose) |
| `BB_NULL_GPU` | =1: no GPU work at all (tests) |
| `BB_OBJECT_MOTION_ALL` | =1: the old broad object motion selection (A/B) |
| `BB_OCCLUSION_READ_TRACE` | =1: the game's occlusion result reads |
| `BB_OCCLUSION_SAMPLES` | =N: samples the game read, for N queries |
| `BB_OCCLUSION_TRACE` | =N: the first N occlusion events with frame and render pass |
| `BB_OVERLAY_OPEN` | set (tests): the port's menu open from the start, unfolded |
| `BB_OVERLAY_TRACE` | =1: the menu's mouse buttons as SDL and ImGui see them |
| `BB_PAD_CLOCK` | =wall: pad timestamps from the wall clock, as before |
| `BB_PAD_FILE` | =file: scripted pad input for automated runs |
| `BB_PAD_RECORD` | =file: F9 starts and stops recording the pad state into it |
| `BB_PAD_REPLAY` | =file: plays a BB_PAD_RECORD recording |
| `BB_PAD_TAP_TEST` | =ms: the right stick fully right for that long (#325) |
| `BB_PAD_TRACE` | =1 / 2: gamepad buttons and touches as read (2: every sample) |
| `BB_PAGED_COPY_CROSSING` | =0 (tests): copy programs paged for size alone are not paged |
| `BB_PAGED_VERIFY` | =1: verify every block a paged binding reads |
| `BB_PARTIAL_TRACE` | set: partial image refreshes |
| `BB_PASS_BREAK_TRACE` | =1: what ended each render pass, and how many span breaks the BB_PASS_* filters prevented |
| `BB_PASS_DUMP` | =addr[@WxH],scene-color0,scene-depth,...: rows of those render targets at each display pass (with BB_PASS_DUMP_TRIGGER) |
| `BB_PASS_DUMP_AT` | =hex address: BB_PASS_DUMP's images also before the first draw into that target |
| `BB_PASS_DUMP_STEP` | =N (default 8): BB_PASS_DUMP every Nth row |
| `BB_PASS_DUMP_TRIGGER` | =file: creating it starts BB_PASS_DUMP |
| `BB_PASS_LIGHT` | =shadow: the pass pool's worker decides which Ready draws a light recorder would take and counts them, recording as before; =1: it records every Ready draw of a pass all of whose draws were Ready so far without the per-draw admission checks and, once a pass, without the render-target lookup; =mixed: the same for every Ready draw of a pass (a draw that does not fit records the ordinary way, in the same segment). Default off: no new work |
| `BB_PASS_LIGHT_STATS` | =1 (with BB_PASS_LIGHT): the light draw's phases (targets, vertex, index, pushes, dyn emit) as rdtsc ns/draw in the Pass light report line |
| `BB_PASS_POOL` | =census: count the passes cut by the render-target registers (docs/PASS_POOL.ru.md) against the Vulkan render passes stage B begins, printed every 10 s; =stream: also record each such pass into a command segment reserved for it, as a pass worker will (no parallel work yet); =worker: hand each pass to the pass worker thread (tasks wait for it) |
| `BB_PASS_POOL_ORDERED` | =1: a pass worker starts a pass only once every pass before it is stitched (checks the pool machinery with the passes in order) |
| `BB_PASS_PRELUDE_STATS` | =1: every 5 s, why dispatches inside an open render pass were not moved into its prelude |
| `BB_PASS_RECORD_MAX` | =N (default 0, no limit): the certified passes BB_PASS_RECORD_SKIP=1 may skip per frame; N > 0 is the bisection switch that keeps the first N passes of a frame on the record and draws the rest as before |
| `BB_PASS_RECORD_TASKS` | =1 (default off): BB_PASS_RECORD_SKIP=1 also skips passes that begin after a task (the task itself still runs on the sequencer before the pass's segment); off, such passes stay on the ordinary path |
| `BB_PASS_TRACE` | =1: keep a description of every render pass in the breadcrumbs (attachments: image, format, size, usage, htile/cmask/fmask, load/store, layout) and whether the image behind a view was freed or its handle reused while the recorded pass still named it; off: nothing is registered |
| `BB_PENDING_STATS` | set: pending notes and granules a second, by level |
| `BB_PICK_DEBUG` | =1: the frame picker logs each distinct draw state of a pick capture |
| `BB_PIN_CLEAR_LOG` | set: large releases of GPU-pinned memory that were cleared |
| `BB_PIPELINE_MEMO_WHY` | =1: the register words that change a draw's pipeline selection key most often |
| `BB_PIPE_VERIFY` | =N: verify the draw pipe's results every Nth frame |
| `BB_PM4_SELFTEST` | =1: tests of command processor packets Bloodborne never sends |
| `BB_PM4_SELFTEST_STEPS` | =mask: the self test steps to run |
| `BB_POLL_FIELDS` | =addr[,addr...]: a sampling thread prints every change of those guest qwords with the time since its start (no watchpoint, so no timing change) |
| `BB_POLL_US` | =N: the BB_POLL_FIELDS sampling interval in microseconds (default 200) |
| `BB_POOL_WATCH` | =1: watch of the game's pool corruption (#32) |
| `BB_POST_THREAD_OPS` | =1 (with BB_POST_THREAD): every 5 s, the command processor packets that made stage A wait for the post thread, by opcode |
| `BB_PRESENT_DUMP_COUNT` | =N: BB_PRESENT_DUMP_TRIGGER saves N consecutive frames |
| `BB_PRESENT_DUMP_TRIGGER` | =file: creating it saves the presented frame with the UI |
| `BB_PRESET_FILE` | =file: 'preset [output [upscaler [aspect]]]' read about once a second (scripted tests) |
| `BB_PRODUCER_CHECK` | =1: command producer checks (the launcher's crash diagnostics) |
| `BB_PROMPT_TRACE` | =1: key guide icon textures found for button prompts |
| `BB_READBACK_LOG` | =path: the newest GPU-written bindings behind readbacks |
| `BB_READ_SAMPLE` | =spec: sampling of which guest memory the CPU reads |
| `BB_RECORDER_TRACE` | =1: most frequent command buffer callers every 2000 calls |
| `BB_REGS_CHECK` | set: registers compared with the defaults after a reset |
| `BB_RESIDENCY_MIX` | =1 / 2: bindings per kind every 2 s |
| `BB_RESIDENCY_REPORT` | =file: when it appears, blocks bound in place and why they have no VRAM copy |
| `BB_RESIDENCY_VRAM_LIMIT_MB` | =N (tests): pretend VRAM ends at N MiB |
| `BB_RES_STATS` | =1: where bound shaders read their resource descriptors from |
| `BB_RE_ADVANCE` | =1: probe of Scaleform's MovieImpl::Advance |
| `BB_RE_ANALOG` | =1: probe of the analog getter |
| `BB_RE_CAMERA` | =1: camera probe |
| `BB_RE_CAMSTICK` | =1: probe of the camera stick getter |
| `BB_RE_CAM_ADD` | =radians: turns the camera by that much (probe) |
| `BB_RE_ENTRY` | =offset,...: entry probes at those guest offsets |
| `BB_RE_GX_QUERY` | =1: first GX query creations and guard events with their thread |
| `BB_RE_VIEWPORT` | =1: the game's viewport calls |
| `BB_RE_WATCH` | =offset: hardware watchpoint on that guest offset |
| `BB_RE_WATCH_ADDR` | =address: hardware watchpoint on that address |
| `BB_RE_WATCH_AT` | =N (default 3000): watchpoint set after that many pad reads |
| `BB_RE_WATCH_CAMANGLE` | =1: watch who writes the camera angle |
| `BB_RE_WATCH_CAMIN` | =1: watchpoint on the camera input |
| `BB_RE_WATCH_CAMSTATE` | =1: watch who reads the camera's aspect ratio |
| `BB_RE_WATCH_FILE` | =file: watch the hex address written in it once it appears |
| `BB_RE_WATCH_FOLLOW` | =N: follow the watched bytes through host copies N times |
| `BB_RE_WATCH_INDEX` | =N (default 62): virtual input index for BB_RE_WATCH_VIRTUAL |
| `BB_RE_WATCH_VIRTUAL` | =1: watchpoint on the virtual right stick X |
| `BB_RE_WATCH_WRITE` | =1: the hardware watchpoint leaves reads alone and samples stores only |
| `BB_RE_WATCH_WRITES` | =address[:4/8][,address...]: write watchpoints on up to 4 fields armed before the game's first instruction (BB_RE_WATCH_ADDR's pad trigger is too late), 8 bytes by default and ":4" for a 4-byte field; each store prints the instruction after it with registers, stack words and the field's value (the first 400 hits) |
| `BB_RE_ZERO_VIRTUAL` | =1: virtual inputs fed from the right stick's X get 0 |
| `BB_RING_MEMO_VERIFY` | =1 with BB_RING_MEMO: every hit compared against a shadow copy in ordinary memory (ranges up to 16 KiB; the first 4096 table slots), mismatches counted and copied again |
| `BB_RING_REASONS` | set: why small read-only bindings were not copied, per 5 s |
| `BB_ROBUSTNESS` | =0 (experiment): buffer and image robustness off |
| `BB_SAMPLE_ALL` | =1: every sampled address as module+offset |
| `BB_SAMPLE_RANGE` | =lo-hi: guest offsets the sampler reports |
| `BB_SAMPLE_REPORT_SECONDS` | =N: thread samples every N seconds |
| `BB_SAMPLE_THREAD` | =name: where that thread runs, sampled |
| `BB_SAVE_TRACE` | =1: every operation on save files |
| `BB_SCENE_DEBUG` | =file: when it appears, where the scene image is accessed |
| `BB_SCENE_NO_RESOLVE` | =file:line,...: those accesses read the native scene image |
| `BB_SCENE_SAMPLED_RESOLVE` | =0: shader reads take the native scene image as it is |
| `BB_SCENE_STENCIL_BITS` | =1 (tests): the eight-draw stencil reconstruction |
| `BB_SECTIONS` | =1: timing of the draw recording thread's sections |
| `BB_SECTIONS_SLOW` | =1 (with BB_SECTIONS): slow frames' sections at each flip |
| `BB_SEQUENCE_DUMP_COUNT` | =N (default 16): images per BB_SEQUENCE_DUMP_TRIGGER |
| `BB_SEQUENCE_DUMP_TRIGGER` | =file: creating it saves the next images shown (frame generation checks) |
| `BB_SHADER_CAPTURE` | =dir: shader inputs captured there |
| `BB_SHADER_OPT` | =1: translated SPIR-V optimized with SPIRV-Tools -O (Linux builds with spirv-tools) |
| `BB_SHADER_PRECOMPILE_MAX` | =N (default 0 = unlimited): cap the number of unique shader programs processed by ShaderScanner at startup (for testing and diagnostics) |
| `BB_SHADER_RECIPES_V2` | =1 (experiment, off): native input recipes with per-record schemas, current v2 translation and module-key remap; unset to roll back (docs/shader_recipes.md) |
| `BB_SHADER_STATS` | =file.csv: created pipelines' driver statistics (VK_KHR_pipeline_executable_properties) written there |
| `BB_SHADER_STATS_KEEP` | =1: bb-probe --shader-stats keeps its temporary cache copy |
| `BB_SHADER_V2` | default on (unset): v2 modules draw; =0 / =off: the old v1 translator, the reference of every A/B; =on: v2 modules draw |
| `BB_SHADER_V2_ALLOW` | =hash,... / all / none (with BB_SHADER_V2=on): programs the v2 translator may draw; unset: all, an empty value: none (the refusal path) |
| `BB_SHADER_V2_BUFFER` | =0 (with BB_SHADER_V2=on): keep read-only V# buffers on the old path (default on: the v2 binder takes them) |
| `BB_SHADER_V2_BUFFER_LOG` | =program hash/all (with BB_SHADER_V2=on): print the V# a v2 module binds reads (once per program, bounded) |
| `BB_SHADER_V2_COMPUTE` | =0 (with BB_SHADER_V2=on): diagnostic gate disabling v2 compute staging (default on; no v1 fallback in v2-only builds) |
| `BB_SHADER_V2_DENY` | =hash,... (with BB_SHADER_V2=on): replaces the built-in Bloodborne denylist (retest a subset); =none: nothing refused |
| `BB_SHADER_V2_SPIRV_DUMP` | =dir (with BB_SHADER_V2=on): write every generated v2 module there as v2_<program>_<stage>_<module key>.spv for spirv-dis; one program has one module per draw/compute state, and the key keeps them apart |
| `BB_SHADER_V2_TABLE_LIVE` | =1 (experiment, off): a v2 module's buffer table is bound through the buffer cache at draw time instead of the CPU snapshot, so a GPU writer earlier in the command buffer is visible |
| `BB_SHADER_V2_VALIDATE` | =0/1 (default 0; implicitly 1 when BB_SHADER_V2_SPIRV_DUMP is set): run SPIRV-Tools spvValidate on translated V2 graphics and compute modules on bb:GpuComm |
| `BB_SKIP_CS` | =hash,...: dispatches of these compute programs left out (measuring what they cost the GPU) |
| `BB_SKIP_PS` | =hash,...: draws with these pixel shaders left out |
| `BB_SLOW_BIND_LOG` | =microseconds: image memory binds slower than this |
| `BB_SPEC_CONST` | =1: color-export state passed as Vulkan specialization constants (one module per program; new cache version) |
| `BB_SPEC_MATCH_CHECK` | set: the built specialization must find the same one |
| `BB_STALL_REPORT` | =0: no report when the queues stop making progress |
| `BB_STALL_THREADS` | =0: a stall report covers the command thread only |
| `BB_STREAM_STATS` | =1: what a frame streams |
| `BB_SUBMIT_CALLER_STATS` | =1 (default 0): print per-caller breakdown of Scheduler::Flush and Rasterizer::Flush every 300 submissions |
| `BB_SUBMIT_LATENCY_TRACE` | =0/1 (default 0, zero-cost when 0): collect lock-free ring-buffer microsecond latency samples across DirectSubmitPool enqueue/pop, BbCopy::WaitAsync, submit_mutex/QueueMutex lock wait, vkQueueSubmit2, NoteSubmitted/deferred callbacks, vkAcquireNextImageKHR, WaitSubmitted/RenderFrame waits, vkQueuePresentKHR, and inter-submit gaps, printing one compact p50/p95/max summary line per window |
| `BB_SUBMIT_PROFILE` | =1: every 5 s, CommandProcessor::SubmitGfx's wall time on the submitting thread (steady_clock, includes waits) by site (DCB copy + submitted-copy inspection, draw-prep build, BB_GAME_ASYNC scan, BB_GAME_VK_DIRECT tail, Ready admission, record fold, submission order lock and queue) in us per submission and ms/s; off by default |
| `BB_SUBMIT_SYNC_CHECK` | =1: at vkQueueSubmit2, report a timeline wait whose signal was not submitted before it, and a signal submitted after such a pending wait on the same queue (with stacks); implies BB_SUBMIT_SYNC_LOG |
| `BB_SUBMIT_SYNC_LOG` | =1: keep the last 256 vkQueueSubmit2 calls (thread, queue, wait/signal semaphores and values); at a stall or device-lost report, print each queue's head (unfinished submission) with its waits, whether each signal was submitted and when, and the last 16 submissions |
| `BB_SUBM_CONSTS_SAMPLE` | =N with BB_SUBM_CONSTS=shadow: every Nth small constant binding is sampled (default 4) |
| `BB_TAA_DIAGNOSTICS` | set: TAA diagnostic image dumps |
| `BB_TEST_VPAD` | =1 (tests): a virtual Xbox-like gamepad |
| `BB_TICK_LOG` | set: ranges marked written by the GPU most often, per 5 s |
| `BB_TICK_WAIT_WATCHDOG` | =1: waits for a submission/timeline value print the recording, submitted and GPU ticks every 5 s while they do not end |
| `BB_TILE_BACK_LOG` | set: which shader a 'Tile back' line is for |
| `BB_TIMELINE` | =file: a timeline of frames on their way to the GPU |
| `BB_TIMELINE_START` | =seconds (default 30): BB_TIMELINE starts recording this late |
| `BB_TLS_WATCH` | =offset: who writes that static TLS variable of the main thread |
| `BB_TOGGLE_FILE` | =file: experiment bits re-read every 250 ms |
| `BB_TOYPAD_TRACE` | =1: the game's USB calls, the first of each kind |
| `BB_TRACE_ADDR` | =addr:size: that range traced from the start (with BB_TRACE_SIZE) |
| `BB_TRACE_CB` | =hash: how that shader's constant buffers were bound |
| `BB_TRACE_CB_LIST` | =hash,...: BB_TRACE_CB for several shaders |
| `BB_TRACE_CB_RANGE` | =lo-hi: constant buffer bindings over that range |
| `BB_TRACE_GPU_INPUTS` | =vs hash: the traced draw's buffer ranges, dumped at the display pass |
| `BB_TRACE_PIPELINE` | =vs hash: that draw's pipeline handle and push data |
| `BB_TRACE_SEMA` | set: blocking semaphore waits (deadlocks) |
| `BB_TRACE_SHADER` | =vs hash: that draw's counts and streams once a second |
| `BB_TRACE_SIZE` | =bytes: bindings over GPU-written buffers of that size, counted |
| `BB_TRACE_VERTEX_DATA` | set (with BB_TRACE_SHADER): the stream bytes whenever they change |
| `BB_TROPHY_TEST` | =id: that trophy's announcement once, nothing recorded |
| `BB_UI_DRAWS` | =file: while it exists, one frame's UI draws (another aspect ratio, or the upscaler's UI phase) logged with their targets, stencil, blend, clip rects and redirection |
| `BB_UI_DRAWS_PS` | =hex pixel shader hash: BB_UI_DRAWS also dumps that shader's draws' vertex streams, first constant buffer and indices |
| `BB_UI_TEXTURE_LOG` | =file: when it appears, the textures the UI binds over the next 2 s |
| `BB_UI_TRACE` | set: draws of frames that ended without the output-size UI |
| `BB_UI_TRIGGER_VS` | =hex hash: the vertex shader that starts the UI phase |
| `BB_UPSCALE_BEFORE_CS` | =hex hash: upscale before that compute shader |
| `BB_V2_BINDLESS` | =1 (with BB_SHADER_V2=on and BB_V2_BINDLESS_ALLOW): sampled images and samplers of an allowed v2 fragment program come from the set-1 descriptor arrays with the per-draw index in the push block |
| `BB_V2_BINDLESS_ALLOW` | =hash,... / all (with BB_V2_BINDLESS=1): the fragment programs whose plain 2D sampled images and samplers may use the set-1 arrays |
| `BB_V2_CLIP_EMULATION` | =0 / 1 (diagnostic): force the emulated clip-distance varying on or off; off keeps the host's built-in clip/cull-distance interface instead (a host without that built-in rejects those modules). Empty: no override |
| `BB_V2_COST` | =1: the recording thread's own time in the v2 draw's prepare, binder, plan resources (buffers, tables, images), flat record and the push/descriptor writes, without BB_SECTIONS' per-section atomics (printed every 5 s) |
| `BB_V2_DEFER_STATS` | =1: count divergent blocks by whether lane selects can be deferred, an EXEC write prevents it, or a cross-lane operation needs the current values |
| `BB_V2_EXEC_LIFT_STATS` | =1 (default 0, with BB_V2_STRUCTURED_EXEC=1): print structured EXEC lift and rejection counters at exit |
| `BB_V2_FLAT_STATS` | =1: how each v2 stage's flat user-data record reached stage B (the stage-A constant-ring copy, or the stream fallback) and why the ring copy was missing (printed every 5 s) |
| `BB_V2_INTERP` | =khr / khr-host / amd (diagnostic): force the fragment interpolation interface: KHR barycentrics with the hand-written per-vertex interpolation (khr, the emulated Turing profile), KHR barycentrics with the host interpolating (khr-host), or AMD explicit vertex parameters (amd). Empty: no override |
| `BB_V2_MATERIAL_TRACE` | =1 (with BB_V2_COST=1): count the distinct material identities among the material memo's misses, the entries found but invalidated, and the distinct bindless release epochs, to tell a varied scene or a wiped cache from a key that still changes per draw |
| `BB_V2_MOTION_LOG` | =1: print the v2 motion plan's camera layout, slots and the extracted projection of the first draws that have one, and the instance/bone/procedural flags |
| `BB_V2_READY_B_COUNTERS` | =1 (diagnostic, default 0): per frame-stats window, why V2Ready::PreparePass was called (pass start/pending/epoch), what its steps changed (page table, admissions, dirty tables, barriers), how many passes it ended, and the ns/call of each step |
| `BB_V2_READY_B_PASS_TRACE` | =1 (diagnostic, default 0): per frame-stats window, how many render passes ended between two Ready draws and the caller of each EndRendering, to tell the game's own transfers and dispatches from the Ready path |
| `BB_V2_READY_CENSUS` | =1: a periodic census of why draws are not Ready - per-draw gate and program-generation reasons, top programs by draw, and untrap chunks with their SRT words |
| `BB_V2_READY_COST` | =nopage/nophys/nohash (default off, with BB_V2_READY): diagnostic SPIR-V variants that remove one cost component of the Ready reader for a per-draw GPU-time attribution: =nopage removes the whole guest read (page-table walk and physical load), =nophys keeps the walk and drops the physical load, =nohash replaces the T#/S# lookup with bindless index 0. The variant renders wrong values and is not for play |
| `BB_V2_READY_LOG` | =1: diagnostic log for BB_V2_READY gate, GPU table updates, and fallback reasons |
| `BB_V2_READY_NO_WAIT` | =1 (diagnostic, unsafe, with BB_V2_READY_TRAP_TABLES): a table trap lifts without waiting for the queued Ready draws that read the bytes; measures the upper bound of removing every table wait (frames may be corrupt) |
| `BB_V2_READY_SCAN_ASYNC_TRAP_UNSAFE` | =1 (diagnostic, unsafe, with BB_V2_READY_SCAN_ASYNC=1 and BB_V2_READY_TRAP_TABLES): keep the scan on its worker while the table traps are armed only when the worker reaches the submission; profiles and measures the async scan, but a game write in the window is not trapped (the draw's reads are not registered yet, so it would not wait for them either) |
| `BB_V2_READY_TRACE_IMG` | =<w0>[,<w0>...] (diagnostic, default off, hex): print every pre-registration, registration, CP resolve and record of a T# whose first word is listed, and dump the live image-table entries with that word at the first verify miss |
| `BB_V2_READY_TRACE_SMP` | =<w0>[,<w0>...] (diagnostic, default off, hex): the same trace for S# first words |
| `BB_V2_READY_TRACE_UNADMITTED` | =1 (diagnostic, default off): print the first Ready draws whose stages read registered images/samplers although the command-processor scan did not admit the draw (a cached Ready pipeline chosen without the draw-time gate); with BB_V2_READY_CENSUS, the summary also names why each gate_gnm_unadmitted draw found no usable slot (the fold's record verdict class, or the slot check that moved) |
| `BB_V2_READY_TRAP_STATS` | =1 (diagnostic, default 0, with BB_V2_READY_TRAP_TABLES): per window, how many trapped-chunk writes have a queued Ready reader over the 64 KiB chunk, over the 4 KiB pages the write spans, and over its exact bytes, the queue depth at those hits, and the trap path's wait cost by guest thread |
| `BB_V2_READY_WRITE_WAIT_TEST` | =<address hex>/<size> (diagnostic, default off): a CPU fallback of an ordered command write resolves that extra guest range too, so the wait branch runs in a scene whose writes miss every Ready read; 0/0 waits for the newest queued Ready draw whatever it reads |
| `BB_V2_SERIES_CENSUS` | =1 (with BB_V2_TABLE=1): the distribution of runs of table draws a series could merge, and why a run ends |
| `BB_V2_SET_CENSUS` | =1: count how often a v2 draw binds the same descriptor set as the previous draw of its stages (T#/S# words, V# with generations, user data), and print a summary every 65536 v2 draws |
| `BB_V2_SET_SKIP` | =1: (default off) an identical descriptor set of a v2 stage (including its T#/S#/V# table words, re-read per draw) reuses its descriptor writes and only the stage's user data and flat record are refreshed |
| `BB_V2_TABLE` | =1 (with BB_SHADER_V2=on, default off): the push constant is a row index into a set-2 storage buffer of per-draw PushData and V# {address, size}; a table pair needs both stages |
| `BB_V2_TABLE_LOG` | =1 (with BB_V2_TABLE=1): print the first table rows and any V# entry whose size or address looks wrong (bounded, for diagnosing a GPU fault) |
| `BB_V2_VSHARP_VERIFY_WATCH` | =1 / chunk (default off, with BB_V2_VSHARP_INPLACE=verify): snapshot V# bytes and shader metadata at bind, print the differing words and shader on a verify mismatch, and arm a store-only hardware watchpoint on the changed bytes (=chunk: only ranges crossing a 64-KiB boundary) |
| `BB_V2_WAVE` | =32 / 64 / stage=size,... (diagnostic): force the subgroup size the v2 modules and pipelines are built for, on the stages whose driver accepts a required size (vertex, tess_control, tess_eval, geometry, fragment, compute; a plain number applies to every stage). Empty: no override, a duplicate stage keeps its first value |
| `BB_V2_WAVE64_COMPUTE` | =<hash,...> (diagnostic): build the listed compute programs' modules and pipelines for a 64-lane subgroup even when the profile (or BB_V2_WAVE) says 32; each item is a program hash in hex, with or without 0x. Empty: no override; a program the driver cannot force 64 for stays on the stage's size |
| `BB_VERTEX_IN_PLACE` | =1: vertex data bound in place per frame, by why it has no VRAM copy, and what draws read of it (log lines) |
| `BB_VK_MARKERS` | =1: the game's debug labels as Vulkan markers |
| `BB_VK_VALIDATION` | =1: Vulkan validation layers |
| `BB_VK_VALIDATION_SYNC` | =1: Vulkan synchronization validation |
| `BB_VRAM_ACCESS_TRAP` | set: blocks moved to VRAM are closed to the CPU |
| `BB_VRAM_TRAP_RANGE` | =addr:size: BB_VRAM_ACCESS_TRAP only over that range |
| `BB_WAIT_LOG` | =file: the game's kernel waits written there |
| `BB_WAIT_STATS` | =0/1 (default 0): enable per-callsite mutex/cond/sema wait timing via runtime_wait_note (also enabled when BB_WAIT_LOG is set) |
| `BB_WAIT_TRACE` | =1: where the time waiting for GPU ticks goes |
| `BB_WARN_META_TEXTURE` | set: warn about textures read from metadata memory |
| `BB_WATCH` | =addr:size: what the translator reads from that range |
| `BB_WRITER_CENSUS` | =1 (with BB_GNM_LIB): who writes the GPU-visible memory: a sampled page trap per N frames names the writing instruction, the layer's trapped writes are counted too, and declared copies (libc/file/DMA) carry their guest caller; top sites printed with the registry report |
| `BB_WRITER_CENSUS_FILE` | =path: the writer census's raw records (source, guest/host, caller or RIP, events, bytes) rewritten at every report |
| `BB_WRITER_CENSUS_PAGES` | =N: pages protected per writer-census sample (default 64, at most 128) |
| `BB_WRITER_CENSUS_PERIOD` | =frames: the writer census samples a new set of pages every N frames (default 30) |
| `BB_WRITE_LOG` | =1: GPU writes to guest memory near a fault |
| `BB_WRITE_LOG_RANGE` | =addr[:size]: the runtime's own copies (libc, file reads) into that guest range are printed the moment they happen, with or without BB_WRITE_LOG; with BB_WRITE_LOG=1 the GPU-side writes into it are printed too and its content is dumped at a fault (default size 0x400) |
| `BB_WRITE_SHADOWS` | =1: ranges the game's copy shader writes in place copied into VRAM after it, small read-only bindings read there (no gain measured) |
| `BB_WRITE_SHADOW_TRACE` | =1: why BB_WRITE_SHADOWS lookups miss and who drops the copies (log lines) |
| `BB_WRITE_TRAP` | =addr[:size]: page protection instead of a hardware watchpoint on that guest range (default 4 bytes): each storing instruction is named once with registers and the game's call chain, and a store that leaves a large value there prints it; other threads keep running; a range not mapped at start (a GPU ring slot in the game's heap) is armed when its page appears, retried every 2 ms for up to 120 s; stores made before the retry notices a newly mapped page (up to 2 ms) and stores after a later remap are not seen (the trap is not re-armed) |
| `BB_WRITE_TRAP_DUMP` | =reg+offset[@{+/-}offset],...: with BB_WRITE_TRAP, a qword at each place (e.g. rbx+0xa0, r15+0xf0@+0x28 for one indirection) printed for every first store and every large value; a page the CPU cannot touch then is read through the guest backing copy |
| `BB_WRITE_TRAP_PAGE` | =1 with BB_WRITE_TRAP: name every distinct store site in the protected page (address, stored value, rip, thread, time), not only the watched bytes, up to 256 sites (then a 'site table full' line); the big-value log is off in this mode; a store that lands while a trapping thread is in its one-instruction step window is not seen |
| `BB_WRITE_VERIFY` | =1: page protection to catch writes nothing announced |
| `BB_ZERO_SCAN` | =seconds: that long after the first mapping, how much direct memory is zero |

## Internal (30)

Passed between the launchers, run.py / run.sh and the game. Not meant to be set by hand.

| Variable | What it does |
|---|---|
| `BB_BUNDLED_VK_DRIVER_FILES` | the package's own Vulkan driver manifests (set by the launcher) |
| `BB_BUNDLED_VK_LAYER_PATH` | the package's own Vulkan layers, found before the host's (set by the launcher) |
| `BB_DATA_DIR` | the port's data folder (set by run.py) |
| `BB_FSR411_OUT` | where the launcher's FSR 4.1.1 build puts its assets |
| `BB_FSR4CAP_CLEAN` | =1: the FSR 4.1.1 build removes its work folder afterwards (set by the launcher) |
| `BB_FSR4CAP_TOOLS` | the FSR 4.1.1 build's tools folder (set by the launcher) |
| `BB_FSR4CAP_WORK` | the FSR 4.1.1 build's work folder (set by the launcher) |
| `BB_GPU_USER_DIR` | the user folder as the GPU library sees it (set by the runtime) |
| `BB_IMAGE_SHAPES` | the package's image shapes list for spare images (set by run.py) |
| `BB_INTERNAL_HEIGHT` | the game's internal screen height (default 1080; set by run.py) |
| `BB_INTERNAL_WIDTH` | the game's internal screen width (default 1920; set by run.py) |
| `BB_LAUNCHER_SECTION` | the launcher page to open |
| `BB_LIVE_RES` | =1: render resolution changes live (set by run.py) |
| `BB_MODS_CONFIG` | the mods list (default <data>/mods.json) |
| `BB_MODS_LEGACY_MERGED` | =1: the launcher already merged the loose mods; the runtime applies only mod.toml mods |
| `BB_MONITOR_SIZE` | =WxH: the monitor's size the startup patch was made for (set by the launcher) |
| `BB_OUTPUT_RES` | =WxH: the output the startup patch was made for (set by run.py) |
| `BB_PATCHES_CONFIG` | the patch choice file (default <data>/patches.json) |
| `BB_PATCHES_DIR` | the patches folder (default <data>/patches) |
| `BB_PREBUILT` | =1: packaged build, run.sh builds nothing (set by the AppImage) |
| `BB_PROBE` | path of bb-probe for run.py |
| `BB_SHADER_GAME_DIR` | the game's files the shader recipes' programs come from (set by run.py) |
| `BB_SHADER_RECIPES` | the shader recipes pack (set by run.py) |
| `BB_SHADER_STATS_LABEL` | the cache name put in each shader statistics row (bb-probe --shader-stats) |
| `BB_SKIP_NETWORK_CHOICE` | =1: no online choice at start (the launcher's) |
| `BB_STALL_THREADS_DONE` | set by the port once all threads were reported |
| `BB_STEAM_OVERLAY` | the Steam overlay's preload kept for the game (=0: off; set by the AppImage entry) |
| `BB_TIMEOUT` | =seconds: run.py stops the game after this long (tests) |
| `BB_USER_DIR` | the user folder (saves, settings; set by run.py) |
| `BB_VBLANK_HZ` | =N (default 60, 0: 480): the guest vblank rate (1000 for uncapped; set by run.py) |

## Build (16)

Read by the build and packaging scripts only.

| Variable | What it does |
|---|---|
| `BB_FSR4CAP_CHECKED` | internal to tools/fsr4cap: the tools were checked |
| `BB_FSR4CAP_FP8` | =1: also the FP8 FSR 4.1.1 variant through Proton's emulation; 0: never |
| `BB_FSR4CAP_ON_HOST` | set: the FSR 4.1.1 capture runs without systemd-run |
| `BB_FSR4CAP_OPT` | =0: the FSR 4.1.1 asset build keeps AMD's SPIR-V (no bit-exact rewrites) |
| `BB_FSR4CAP_RUNNER` | =steam: the FSR 4.1.1 capture uses Steam's runtime |
| `BB_FSR4CAP_SHELL` | internal to tools/fsr4cap: already inside the nix shell with the tools |
| `BB_FSR4CAP_SPOOF` | =0: the FSR 4.1.1 capture does not present an RDNA4 GPU to AMD's DLL |
| `BB_FSR4CAP_UMU_SHELL` | internal to tools/fsr4cap: already inside the umu nix shell |
| `BB_FSR4_DRIVER_MODELS` | FSR 4 driver models to build (default: navi2 lite) |
| `BB_FSR4_TIERS` | FSR 4 v07 asset tiers to download (tools/fetch_fsr4_assets.sh) |
| `BB_GAME_FILES` | root folder with the game dumps (<title id>/eboot.bin) for the tools/re libGnm tools (default ../game_files) |
| `BB_IN_NIX_SHELL` | internal to run.sh: already inside the nix shell |
| `BB_LTO` | =1: link-time optimization (packaging) |
| `BB_PGO` | =generate / use: profile-guided optimization (CMake option; refresh: docs/PGO.md) |
| `BB_PGO_DIR` | the PGO profile folder (CMake option) |
| `BB_TEST_SOURCE_DIR` | the checkout the tests read the SDK examples and profiles from (build.sh --test) |

## Experimental (42)

Switches for behaviour still being measured; the defaults are the shipped path.

| Variable | What it does |
|---|---|
| `BB_BARRIER_NARROW` | =0: off (default 1): narrow Runtime::FlushBarriers MemoryBarrier2 dstAccessMask (execution-only when pending_writes == 0; non-attachment accesses for compute-only shader writes) |
| `BB_COPY_SHADER_BATCH_BARRIER` | =0: off (default 1): batch consecutive native copy shader dispatches with disjoint guest ranges behind one barrier |
| `BB_D1_ALLOW_REDUCED` | =0/1 (default 0): allow GameVkDirect D1 spans when SceneTargets::Reduced() is active (live in-game upscaler preset change where size != native); default 0 keeps the proxy-rendered part of the frame inline and resolves pending proxy writes before D1 uses native views |
| `BB_DRAW_PIPE_READY` | =1 (default 0): allow V2Ready pipelines on BB_DRAW_PIPE=1 without Stage-A ring/SRT/flat snapshots; default 0 switches pipelined draws on Stage A to their non-Ready twin so Stage B never walks overwritten SRT/CE memory or stale mirrors |
| `BB_FSR4_LEAN` | =0 (default 1 since 2026-11-25): lean FSR 4.1.1 wrapper (fuse RCAS+sRGB encode directly into UI image, overlap motion+decode, merge border-clear barriers; =0 restores full barriers) |
| `BB_GAME_VK_DIRECT_BATCH_READY` | =1: a span may join a pending same-pass run while V2Ready has pending table work or the invalidation epoch moved, as long as that run is not yet part of an open pass and the table epoch and masks still match (its flush re-prepares and re-dispatches); the default keeps the strict join so a run is never extended across a table epoch it did not dispatch under |
| `BB_GAME_VK_DIRECT_CLEAR_KEEP` | =1: a game span rejected after its pass began puts the consumed colour clear bits back, so the inline fallback still executes the game's clear (default: off) |
| `BB_GAME_VK_DIRECT_DRAW_CACHE` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24): =1: granular seed_version and per-thread draw/material cache for BB_GAME_VK_DIRECT (reuses Path B lookup, witness check, Ready resource registration, and dynamic state hashes across repeated draws with the same material and static state; default: off) |
| `BB_GAME_VK_DIRECT_DRAW_CACHE_OPT` | =0 (default 1 with DrawCache since 2026-11-25): optimize BB_GAME_VK_DIRECT DrawCache/ResCache (split HostRowIndices pending vs ordinal_overflow, multi-pass lookup without ping-pong, self_contained validation across stream.serial, tag_refresh fast-path, 1024x8 DrawCache / 512x4 WitnessMemo / 2-way ResCache, and partial HostPrep row zeroing) |
| `BB_GAME_VK_DIRECT_GATE_FILTER` | =1: a draw the per-draw Ready gates would refuse (a stage root or V# in CE RAM or not backed, an unready program, an unadmitted stage state) falls back to the old path instead of being recorded; the filter also evaluates the gates BB_GAME_VK_DIRECT_GATE_CHECK counts (default: off; on the 2026-11-23 Deck D1 scene it sent back 101.8k of 182.9k draws and coverage fell 64.1 % -> 7.9 %) |
| `BB_GAME_VK_DIRECT_GPU_VB_HW` | =0 (default 1 with BB_GAME_VK_DIRECT and GPU_VB_IB since 2026-11-25): bind GPU-written vertex buffers that reside in valid GpuMemory mirrors directly via HW_VFETCH (with a compute/transfer/graphics-to-vertex-attribute-input barrier) instead of falling back to pulled CatalogTwin |
| `BB_GAME_VK_DIRECT_HOOK_DIRECT` | =1 (default) / =0 / =off / =verify: update DcbStream state directly from libGnm hook arguments with automatic gap-fallback to WalkTo; =verify compares hook-updated state bit-for-bit against WalkTo on every draw (=0 / =off rolls back to WalkTo) |
| `BB_GAME_VK_DIRECT_HW_VFETCH` | =0 (default 1 with BB_GAME_VK_DIRECT): publish and record non-pulled Ready pipelines in BB_GAME_VK_DIRECT secondaries using dynamic vertex input (VK_EXT_vertex_input_dynamic_state) and in-place vertex buffer bindings instead of pulled catalog twins (=0 restores pulled catalog twins) |
| `BB_GAME_VK_DIRECT_INHERITED_QUERIES` | =0 / 1 (default 1): allow BB_GAME_VK_DIRECT secondaries to execute inside active Vulkan occlusion queries when the device supports inheritedQueries |
| `BB_GAME_VK_DIRECT_MIXED_PASS` | =0: a game span's executeCommands and inline draws never share a render pass even where VK_KHR_maintenance7 allows it (default: on; the pinned bits also stop pass breaks) |
| `BB_GAME_VK_DIRECT_MOTION_DYNAMIC` | =0 (default 1 with BB_GAME_VK_DIRECT): record dynamic motion-vector draws (skeletons/instanced) in D1, reading motion_param from ReadyGpuDrawRow and filling it on the GPU thread before prep dispatch (=0 disables) |
| `BB_GAME_VK_DIRECT_MOTION_KEY` | =1: include the pass constant motion_param in a span's environment: a span recorded with a stale UI-edge parameter does not execute or join a batch (default: off) |
| `BB_GAME_VK_DIRECT_OCCLUSION_BATCH` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): keep a pending BB_GAME_VK_DIRECT span batch open across occlusion EVENT_WRITE (ZPASS_DONE) packets, interleaving BeginQuery/EndQuery between executeCommands inside the single render pass |
| `BB_GAME_VK_DIRECT_ON_DEMAND_ADMIT` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24): =1 with BB_GAME_VK_DIRECT, disable BbGnmShadow hooks/submission fold and BbGnmReady submission scan completely and admit remaining inline draws on demand on bb:GpuComm from liverpool->regs (default: 0) |
| `BB_GAME_VK_DIRECT_PREDISPATCH` | =0/1 (default 1): pre-dispatch queued chunks and keep compatible secondary render passes open between batches; an explicit value overrides BB_GAME_VK_DIRECT_SAFE_PASS_END |
| `BB_GAME_VK_DIRECT_PREDISPATCH_LOOKAHEAD` | =1: when FlushPendingGameVkSpans runs a prep-dispatch, include already-published future spans in the same wave so later passes reuse the pre-dispatched rows (default: off) |
| `BB_GAME_VK_DIRECT_RANGE_SKIP` | =1 (default 0): capture contiguous setup preambles into BB_GAME_VK_DIRECT spans and match submitted spans in O(1) by dword offset on work->direct_spans without FastPackets/bucket.mutex/HashPacketDwords |
| `BB_GAME_VK_DIRECT_SHADOW_SKIP` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24): =1 skip BbGnmShadow::ObserveSubmission for GFX submissions where D1 recorded every draw (default: 0) |
| `BB_GAME_VK_DIRECT_SMASK_IN_PASS` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): keep a BB_GAME_VK_DIRECT span and pending pass batch open across CB_SHADER_MASK (0xA08F) writes when attachment formats stay compatible or dynamic rendering unused attachments is supported |
| `BB_GAME_VK_DIRECT_SPAN_OCCLUSION` | =0 (default 1 with BB_GAME_VK_DIRECT): coalesce occlusion EVENT_WRITE (ZPASS_DONE / PIXEL_PIPE_STAT_DUMP) packets directly inside a continuing secondary command buffer via a dedicated VkQueryPool without breaking the secondary buffer or Zero-CP ExecuteSpan |
| `BB_GAME_VK_DIRECT_SUBMIT_CLOSE` | =0: do not close another GX thread's span that is still open inside the submitted command buffer range (default: on) |
| `BB_GAME_VK_DIRECT_SUBMIT_INTERSECT` | =1: a guest submission closes another GX thread's open span when their address ranges intersect, not only when the span starts inside the submission (default: off) |
| `BB_GAME_VK_DIRECT_TMASK_IN_PASS` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): keep colour attachments in RenderState and pipelines when CB_TARGET_MASK=0 and disable writes via dynamic colour write mask so passes do not split |
| `BB_GAME_VK_DIRECT_VBIB_FAST` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-25): accelerate resolve_vb, resolve_index, and non-Vulkan vk_record bookkeeping (O(1) empty GpuWrittenPageTable check, set-associative IndexSetCache, HwVbFastCache with precomputed vi_hash, deduplicated span VB/IB range tracking, and O(1) span.hw_vb_pubs deduplication) |
| `BB_GAME_VK_DIRECT_WITNESS_KEY` | =0 (default 1 with BB_GAME_VK_DIRECT since 2026-11-24; =0 restores the old key): include the draw's V#/T#/S# specialization witness in the directory key (KeyHash/EntrySlot) so multiple specializations of the same (vs, ps, static_hash, fetch, motion) coexist without overwriting each other (default: off) |
| `BB_GAME_VK_IDLE_FLUSH` | =1: a long BB_GAME_VK_DIRECT decode hands the spans it has accumulated to the GPU as soon as the GPU is idle instead of waiting for the guest submission's end (mid-DCB, off by default) |
| `BB_GAME_VK_PREP_BARRIER_NARROW` | =1: narrow the before-barrier of prep-dispatch (DispatchChunks/DispatchSlotListVk) to Host/Compute -> Compute and include Transfer only when prep_transfer_dirty is set (default: off) |
| `BB_GPL_LTO` | =0 / =1 (default 0, opt-in): retain link-time optimization info in GPL libraries and allow LINK_TIME_OPTIMIZATION_BIT_EXT linking |
| `BB_READY_UNKNOWN_SCOPED` | =1: a CPU fallback command write waits for a queued Ready draw with unresolved reads (unknown_tick) only when the write range has at least one 64 KiB page backed in the Ready page table; outside that window no Ready module - resolved or not - can read the bytes, so the write does not wait (default off: the old global wait) |
| `BB_SHADER_PRECOMPILE_COMPUTE` | =1 / =0 (default 1): precompile Compute shaders into DriverPcache, ShaderV2Compute, PipelineStore, and GplStateCache during startup ShaderScanner precompilation; =0 is the rollback |
| `BB_SHADER_PRECOMPILE_GPL` | =1 / =0 (default 1 with BB_GAME_VK_DIRECT=1/on/true, 0 otherwise): VK_EXT_graphics_pipeline_library precompilation and fast-linking; =0 is the rollback |
| `BB_SHADER_PRECOMPILE_LIBS` | =1 / =0 (default 1): compile a GPL stage library (PreRaster VS + Fragment PS) for every scanned program and observed stage state at startup so gameplay has zero stage-library misses; =0 skips full stage-library precompilation |
| `BB_SHADER_PRECOMPILE_SYNC` | =1 / =0 (default 1): run ShaderScanner precompilation synchronously before entering the game even on cold start so gameplay has zero warmup compiles; =0 runs cold start asynchronously in the background |
| `BB_SHADER_PRECOMPILE_UI` | =1 / =0 (default 1): show a centered ImGui progress bar in the window during synchronous startup shader precompilation before gameplay starts; =0 runs precompilation without the UI loop |
| `BB_SHADER_PRECOMPILE_V2_MODULES` | =1 / =0 (default 1): populate PipelineCache::v2_modules and BlobStore::ShaderV2Module directly from ShaderScanner Ready VS/PS translations so frame 1 has zero Ready module translations; =0 is the rollback |
| `BB_SYNC_DEPTH_ONLY_PIPELINES` | =0: off (default 1): disable async pipeline skip (AsyncSkippable) for depth-only passes (mrt_mask == 0) so single-shot static shadow cascades compile/wait synchronously instead of being skipped |
| `BB_V2_COMPUTE_DYNAMIC_BDA` | =1 (default 0): enable runtime-dynamic paged V#/constant BDA lowering for non-Ready v2 compute shaders (opt-in until SRT compute-table lowering is verified hang-free on all titles) |
