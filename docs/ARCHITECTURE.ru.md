# Системная архитектура `bine-ps4`

> **English version:** [ARCHITECTURE.md](ARCHITECTURE.md) | **Связанные документы:** [SHADER_TRANSLATOR_V2.ru.md](SHADER_TRANSLATOR_V2.ru.md) · [ZERO_CP_PLAN.md](ZERO_CP_PLAN.md) · [GAMES_INFAMOUS.ru.md](GAMES_INFAMOUS.ru.md)

`bine-ps4` (`2b544cb`, `GPL-3.0-or-later`) — фронтенд PlayStation 4 в составе прослойки трансляции `bine`. Модуль исполняет гостевые x86-64 бинарники Orbis (`eboot.bin` / `.sprx`) нативно на CPU хоста и транслирует системные сервисы ядра Orbis, вызовы графической библиотеки `libGnm`, командные потоки AMD PM4 и шейдеры GFX7 (Sea Islands / GCN класса Bonaire) в платформенно-нейтральные операции Vulkan, исполняемые ядром `bine` (`0ded8b0`, `LGPL-3.0-or-later`) строго через чистый C99 ABI из `bine-sdk` (`ccb63cf`, `0BSD`).

---

## 1. Граница трёх репозиториев и лицензирование

Стек разделён на три независимых репозитория с жёсткой изоляцией на уровне компиляции, линковки и таблицы экспортируемых символов:

```mermaid
flowchart LR
    subgraph SDK["bine-sdk (ccb63cf · 0BSD)"]
        H["include/bine/*.h\n14 чистых C99 ABI-заголовков\nНоль типов C++ / STL"]
    end

    subgraph PS4["bine-ps4 (2b544cb · GPL-3.0-or-later)"]
        FE["libbine_ps4.so\ncmake/bine_ps4.map\n4 экспортируемых C-символа\nНоль _Z* символов C++\nPT_TLS < 0x19000"]
    end

    subgraph CORE["bine (0ded8b0 · LGPL-3.0-or-later)"]
        BC["libbine_core.so\ncmake/bine_core.map\n15 экспортируемых C-символов\nНоль _Z* символов C++\nVulkan / Upscale / Shader Core"]
    end

    FE -->|"Только #include <bine/*.h>"| H
    BC -->|"#include <bine/*.h>"| H
    FE <-->|"Версионированные C99 vtable\n(dlopen / указатели на C-функции)"| BC
```

### Правила лицензионной и символьной изоляции

| Репозиторий | Базовый коммит и лицензия | Артефакт и linker script | Экспортируемые символы и инварианты |
|---|---|---|---|
| **`bine-sdk`** | `ccb63cf` (`0BSD`) | Header-only C99 SDK (`include/bine/`) | **14 чистых C99-заголовков**: `base.h`, `dev_inspector.h`, `dev_module.h`, `frame_pipeline_sdk.h`, `frame_plugin.h`, `frontend.h`, `gpu_render_abi.h`, `gpu_resources_abi.h`, `gpu_upscale_abi.h`, `gpu_vulkan_abi.h`, `mod_api.h`, `sdk.h`, `shader_frontend_abi.h`, `upscaler_backend_abi.h`. Каждая таблица содержит `abi_version` и `struct_size`. |
| **`bine`** | `0ded8b0` (`LGPL-3.0-or-later`) | `libbine_core.so` (`cmake/bine_core.map`) | **Строго 15 C-символов** (`local: *;`, ноль декорированных `_Z*` символов): `bine_gpu_vulkan_get_api`, `bine_gpu_resources_get_api`, `bine_gpu_upscale_get_api`, `bine_gpu_render_get_api`, `bine_shader_core_get_api`, `bine_core_host_register_guest_memory`, `bine_core_host_register_mod_host`, `bine_core_host_register_game_hints`, `bine_core_host_register_runtime_services`, `bine_core_host_ensure_standalone_core_api` и 5 функций C API VMA (`vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation`). |
| **`bine-ps4`** | `2b544cb` (`GPL-3.0-or-later`) | `libbine_ps4.so` (`cmake/bine_ps4.map`) | **Строго 4 C-символа** (`local: *;`, ноль декорированных `_Z*` символов): `BineFrontendGetModule`, `bine_dev_register_module`, `bine_dev_register_export`, `bine_dev_log_stub`. Ноль `#include` внутренних C++-заголовков `bine`; автономная сборка через `-DBINE_PS4_BUILD_FULL_ENGINE=OFF`. |

### Инвариант `PT_TLS < 0x19000` (100 КиБ)

В Linux/glibc статический блок `PT_TLS` динамически загружаемых библиотек (`libbine_ps4.so` / `libbbgpu.so`) вырезается непосредственно из фиксированного стека каждого потока — включая гостевые потоки Orbis с жёстко ограниченным размером стека PS4. Превышение порога `0x19000` байт (100 КиБ) приводит к переполнению стека на рабочих потоках игры (`GXWorker`, `JobWorker`). Поэтому:
- Все крупные потоковые кэши (`DirectBindlessTemplateCache`, `GnmHleDirectState`, `ReadyIndexMemo`, `GameThreadCtx`, `ZeroCpRecords`) размещаются в куче за 8-байтным указателем или ключом TLS ОС (`0` байт в `PT_TLS`).
- Тесты (`tests/test_gnm_lib_42.cpp`, `tests/test_gnm_lib_ticket_and_regs_memo.cpp`) проверяют `dl_iterate_phdr` в рантайме и блокируют CI при `p_memsz >= 0x19000`.

---

## 2. Строгий C99 ABI-мост (`include/bine/`)

`bine-ps4` никогда не линкуется с C++-классами `bine`. Взаимодействие идёт исключительно через непрозрачные C99-дескрипторы и версионированные таблицы указателей на функции из `include/bine/`:

| Заголовок `bine-sdk` | C99 Vtable / точка входа | Реализация в `bine` (`libbine_core.so`) | Адаптер / потребитель в `bine-ps4` | Зона ответственности |
|---|---|---|---|---|
| `include/bine/gpu_vulkan_abi.h` | `BineGpuVulkanApi` через `bine_gpu_vulkan_get_api()` | `gpu/vulkan/gpu_vulkan_c_abi.cpp` | `gpu/vulkan/vulkan_abi_adapter.cpp`, `gpu/vulkan/nv_emulation.h` | Инициализация `VkInstance` / `VkDevice` / swapchain, пулы команд и staging-буферов, кучи дескрипторов, timeline-семафоры, `BineGpuVmaAllocator` (+ 5 C-экспортов `vma*`) и ограничение лимитов `BB_EMULATE_NV_LIMITS`. |
| `include/bine/gpu_resources_abi.h` | `BineGpuResourcesApi` через `bine_gpu_resources_get_api()` | `gpu/resources/gpu_resources_c_abi.cpp` | `gpu/buffers/`, `gpu/memory/`, `gpu/textures/` | `BineGpuBuffer_T`, `BineGpuStreamBuffer_T`, `BineGpuFaultBuffer_T`, `BineGpuHostImage_T`, `BineGpuPageWatch_T`, `BineGpuDirtyTracker_T` и lock-free состояние эпох чанков `BineGpuChunkEpochSharedState`. |
| `include/bine/gpu_upscale_abi.h` | `BineGpuUpscaleApi` через `bine_gpu_upscale_get_api()` | `gpu/upscale/gpu_upscale_c_abi.cpp`, `gpu/capture/binecap.cpp` | `gpu/upscale/upscale_abi_adapter.cpp`, `gpu/capture/capture_abi_adapter.cpp` | FSR 3, FSR 4 / FSR 4.1.1, DLSS, SMAA, VBAO, генерация кадров, векторы движения камеры и объектов, захват `.binecap`, `btrace` и попиксельное сравнение кадров. |
| `include/bine/gpu_render_abi.h` | `BineGpuRenderApi` через `bine_gpu_render_get_api()` | `gpu/render/gpu_render_c_abi.cpp` | `gpu/render/render_abi_loader.h`, `gpu/render/pipeline_gpl.cpp` | Пулы bindless-индексов, `BineGpuSubmitMutexOpaque`, `BineGpuSubmitOrderOpaque`, `BineGpuSubmitCoalescerOpaque`, `BineGpuDirectSubmitPoolOpaque`, GPU breadcrumbs, low-latency pacing, `BineGpuGplManagerOpaque` (`GplManager`) и дисковые кэши SPIR-V/пайплайнов. |
| `include/bine/shader_frontend_abi.h` | `BineShaderFrontendVtable` (`BineShaderFrontendGetVtable`) ↔ `BineShaderCoreApi` (`bine_shader_core_get_api`) | `gpu/shader/core/shader_c_abi.cpp` | `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h`, `gpu/platforms/ps4/shader/v2/pipeline.cpp`, `gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp` | Двунаправленный C99-мост между GCN-фронтендом PS4 и нейтральным ядром `bine_shader_core` (`BineSpirvCustomEmitterVtable`). |
| `include/bine/frontend.h` | `BineFrontendModule` (`BineFrontendGetModule`), `BineCoreApi`, `BineGpuHostApi` (`BineGetGpuHostApi`) | `gpu/shim/bine_frontend_loader.cpp`, `gpu/shim/bine_host_bridge.cpp` | `gpu/platform/ps4_frontend_module.cpp`, `gpu/shim/bine_core_api_populate.cpp`, `gpu/shim/bine_host_bridge.cpp` | Инициализация модуля, запуск ELF/SELF, регистрация `BineGuestMemoryOps`, `BineGameHints`, `BineModHostOps`, `BineRuntimeServices` и приёмника команд рендера. |

### Рукопожатие модулей и поток вызовов

```text
bine-host / libbine_core.so                         libbine_ps4.so
───────────────────────────                         ──────────────
1. dlopen("libbine_ps4.so")
2. dlsym("BineFrontendGetModule") ───────────────►  gpu/platform/ps4_frontend_module.cpp
                                                      возвращает const BineFrontendModule*
3. Заполнение BineCoreApi через                     gpu/shim/bine_core_api_populate.cpp
   bine_core_host_ensure_standalone_core_api() /      (BineGetGpuHostApi + колбэки хоста)
   bine_core_host_register_{guest_memory,mod_host,
   game_hints,runtime_services}()
4. module->init(&core_api) ──────────────────────►  Привязка C99-таблиц BineGpu{Vulkan,Resources,
                                                    Upscale,Render}Api и BineShaderCoreApi
5. module->boot_executable(argc, argv) ──────────►  src/probe.c : bb_probe_main()
```

---

## 3. Полный путь исполнения игры PS4

### 3.1 Офлайн-подготовка ELF/SELF и загрузчик `src/probe.c`

Перед запуском игры Python-утилиты из `scripts/` преобразуют расшифрованные исполняемые файлы Orbis и модули `.sprx` в плоский загрузочный образ:
1. **`scripts/game_check.py` и `scripts/prepare.py`**: анализируют заголовки Orbis ELF/SELF, сегменты, динамические таблицы и версию SDK, формируя `boot.bin` (`BBPROBE1`..`BBPROBE4`).
2. **`scripts/link_modules.py` и `scripts/link_libc.py`**: многомодульный компоновщик, создающий `out/boot-linked.bin` (`BBPROBE5`) со встроенными `procparam`, TLS-шаблоном главного модуля, таблицей модулей, межмодульными NID-связями и предлинкованными хуками гостевой `libc`.
3. **Рантайм-загрузчик (`src/probe.c`)**:
   - `bb_probe_main` проверяет сигнатуру `BBPROBE1`..`BBPROBE5`, резервирует нижнее адресное пространство так, чтобы все гостевые сегменты размещались строго `< 1 TiB` (сохраняя инварианты 32/40-битных указателей игр PS4 и дескрипторов GCN), и отображает сегменты `PT_LOAD` через `mmap`.
   - `apply_patches` применяет байтовые XML/TOML-патчи (`games/`, `patches/`), а `patch_guest_tls` переписывает обращения гостя к `%fs:0x0` для безопасного сосуществования TLS glibc хоста и гостевого TLS Orbis.
   - Слоты таблицы импортов инициализируются трамплинами на `unresolved`; при вызове (или заранее при старте) импорты разрешаются через `runtime_resolve`.
   - `enter_on_stack` переключает `%rsp` на главный стек гостя (`MAIN_STACK`) и передаёт управление точке входа Orbis с `&params` и `guest_exit`. Мягкий перезапуск игры выполняется через `runtime_restart` с повторным входом в `bb_probe_main`.

### 3.2 Динамическая линковка NID, мост ABI и HLE-сервисы Orbis

- **Разрешение NID (`src/runtime.c`)**: `runtime_start` поднимает окружение процесса Orbis, VFS (`/app0`, `/data`, `/temp0`, `/download0`), потоки, файберы, мьютексы, семафоры и флаги событий. `runtime_resolve` сопоставляет 64-битные Base64 SHA-1 NID через `src/import_names.inc` и `src/import_names_extra.inc` с HLE-реализациями на хосте.
- **Соглашение о вызовах (`__attribute__((sysv_abi))`)**: PS4 использует System V AMD64 ABI (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`). Все точки входа HLE и обратные вызовы в код гостя помечены `ABI` (`__attribute__((sysv_abi))`), обеспечивая нативное исполнение кода без бинарной трансляции инструкций CPU как на Linux x86-64, так и на Windows x64.
- **Внешние dev-модули (`src/runtime_dev_module.c`)**: динамические библиотеки из `BB_DEV_MODULES` подключают `include/bine/dev_module.h` и регистрируют собственные модули и перехваты NID через `bine_dev_register_module`, `bine_dev_register_export` и `bine_dev_log_stub`.
- **Системные подсистемы HLE (`gpu/platform/`)**:
  - `gpu/platform/kernel/`: управление виртуальной памятью, очереди событий `sceKernel*` (`equeue`), таймеры, файловый ввод-вывод и планирование потоков.
  - `gpu/platform/videoout/`: очереди вывода кадров (flip queues), доставка событий VBlank и передача кадра на презентацию.
  - `gpu/platform/avplayer/` и `third_party/LibAtrac9/`: декодирование мультимедиа и аудиокодек ATRAC9.
  - `gpu/platform/gnm/`: `sceGnmSubmitCommandBuffers`, `sceGnmSubmitAndFlipCommandBuffers`, `sceGnmSubmitDone`, вычислительные очереди и метки EOP/flip.
  - `gpu/platform/f16c_emulation.cpp` и `gpu/platform/sse4a_emulation.cpp`: декодирование инструкций в обработчике сигналов на CPU без аппаратной поддержки `F16C` или AMD `SSE4a` (`extrq`/`insertq`/`movntsd`/`movntss`).

### 3.3 Виртуальная память гостя и Lock-Free ловушки записи GPU

PS4 предоставляет единое адресное пространство с пулами прямой памяти `Onion` (CPU-когерентный) и `Garlic` (GPU-оптимизированный), а также гибкой памятью (flexible memory). Модуль `src/runtime_memory.c` и его подкомпоненты (`src/runtime_memory/low.c`, `src/runtime_memory/backing.c`, `src/runtime_memory/vma.c`, `src/runtime_memory/heap_commit.c`, `src/runtime_memory/kernel_api.c`, `src/runtime_memory/gpu_traps.c`, `src/runtime_memory/gpu_interface.c`) реализуют это пространство поверх `memfd`:

```text
Запись гостевого CPU (кольцо вершин / константный буфер / реинтерпретированный RT)
  │
  ├─► [Путь A: Перехваченные гостевые libc memcpy/memset/memmove] (BB_LIBC_PREWRITE_TRAP=1)
  │     └─► bb_gpu_pre_write_range(dst, len)
  │           Пакетная проверка таблицы trap_reasons[] (1 байт на 4 КиБ) -> один mprotect(RW)
  │           + атомарный инкремент эпохи чанка (ноль входов в ядро по SIGSEGV!)
  │
  └─► [Путь B: Прямая запись гостя в защищённую 4 КиБ страницу]
        └─► SIGSEGV -> fault() в src/probe.c -> runtime_write_trap_fault()
              └─► gpu->handle_fault(ctx, si_addr) через BineGuestMemoryOps
                    Атомарно инкрементирует BineGpuChunkEpochSharedState (release/acq_rel)
                    + снимает защиту со страницы и инвалидирует затронутые диапазоны GPU
```

- **Таблица `trap_reasons` (1 байт на страницу 4 КиБ)**: раздельно отслеживает флаги защиты для кэша буферов, кэша текстур и таблиц дескрипторов `V2Ready`.
- **Lock-Free когерентность (`BineGpuChunkEpochSharedState`)**: разделяемая структура (`include/bine/gpu_resources_abi.h`, `gpu/memory/chunk_epoch.h`) хранит монотонные атомарные эпохи 64-КиБ чанков с барьерами памяти `release` / `acq_rel`, позволяя потокам `GXWorker` в D1 проверять актуальность `DrawCache` и `HostPrep` без захвата страничных мьютексов.
- **Пакетное снятие ловушек (`bb_gpu_pre_write_range`, `BB_LIBC_PREWRITE_TRAP`)**: перехватывает массовые копирования в гостевой `libc` до касания `PROT_READ`-страниц и снимает защиту со всего диапазона за один системный вызов вместо цепочки `SIGSEGV` на каждую страницу 4 КиБ.

### 3.4 HLE `libGnm` (42/42) и командный процессор PM4

Поскольку игры PS4 статически линкуют `libGnm` внутрь `eboot.bin`, подсистема `gpu/gnm_lib/` распознаёт и перехватывает функции `libGnm` прямо в гостевом коде:
- **Поиск по сигнатурам (`42/42` функций draw-пути)**: `gpu/gnm_lib/bbport_gnm_signatures.h`, `gpu/gnm_lib/bbport_gnm_signatures.cpp`, `gpu/gnm_lib/bbport_gnm_signatures.inc` и `gpu/gnm_lib/bbport_gnm_variants.inc` покрывают все 42 функции рисования, диспетчеризации и установки состояния `libGnm` для Orbis SDK 1.70–4.50+.
- **Входные хуки за 4,4 нс и замена записи в DCB**:
  - `FastEntryPrologueSafe` (`gpu/platforms/ps4/shim/fast_entry_hook.h`, `BB_GNM_FAST_HOOKS=1`) устанавливает сверхлёгкие входные перехваты (~4,4 нс) без лишнего сохранения регистров.
  - `BbGnmDcb` (`gpu/gnm_lib/bbport_gnm_dcb.cpp`) отслеживает курсоры гостевых `DrawCommandBuffer`, а `BbGnmDcbReplace` (`gpu/gnm_lib/bbport_gnm_dcb_replace.cpp`, `BB_GNM_DCB_REPLACE=1`) через Xbyak-трамплины заменяет сериализацию PM4-пакетов на покрытых вызовах.
  - `BbGnmObjects` ведёт реестр дескрипторов `T#`/`V#`/`S#`; `BbGnmConsts::DirectSlice` (`gpu/gnm_lib/bbport_gnm_consts.h`, `BB_GNM_DIRECT_CONSTS=1`) передаёт константные блоки `<= 16 KiB` без копирования (zero-copy); `BbGnmReady` (`gpu/gnm_lib/bbport_gnm_ready.cpp`) заранее публикует готовность шейдеров и дескрипторов до сабмита.
- **Командный процессор PM4 (`gpu/cp/`)**: `BbCp::CommandProcessor` (`gpu/cp/command_processor.h`), `gpu/cp/cp_decoder.h`, `gpu/cp/cp_decoder.cpp`, `gpu/cp/cp_graphics.cpp`, `gpu/cp/cp_compute.cpp` и `gpu/cp/cp_cond_exec.cpp` декодируют потоки AMD PM4 Type-3 (DCB/CCB), ведут состояние регистров `Gcn::Regs` (`gpu/gcn/regs.h`), исполняют `CondExec`, `IndirectBuffer`, `DmaData`, `EventWriteEop` и синхронизацию счётчиков CE/DE, выступая автоматическим запасным путём и побитовым верификатором для Zero-CP.

---

## 4. Прямой конвейер Vulkan: D1 / R2 / Zero-CP

```mermaid
flowchart TB
    subgraph LEGACY["Классический путь Stage A / Stage B"]
        L1["Гостевой GXWorker\nlibGnm пишет PM4 в DCB"] --> L2["SubmitGfx\nmemcpy в SubmittedCopy"]
        L2 --> L3["Stage A (bb:GpuComm)\nПолный обход PM4 + draw_prep_build"]
        L3 --> L4["Stage B / Rasterizer\nРазрешение состояния на каждый draw + VkCmd"]
    end

    subgraph MODERN["Прямой конвейер D1 + R2 + Zero-CP"]
        M1["Гостевой GXWorker\nFastEntryPrologueSafe (4,4 нс)"] --> M2["R2: GnmHleDirectState\nТеневые регистры (без PM4 walk_to)"]
        M2 --> M3["Рекордер D1 (DcbStream)\nСпаны Secondary VkCommandBuffer\n+ 1024 Б ReadyGpuDrawRow (HostPrep v2)"]
        M2 --> M4["Поток не-draw записей Zero-CP\n32 Б DcbNonDrawRecord + CcbHookRecord"]
        M3 --> M5["SubmitGfx: AssembleSubmissionPlan\n+ O(delta) MirrorSummary"]
        M4 --> M5
        M5 -->|"pending_plan->Covered()"| M6["CommandProcessor::RunZeroCpPlan\nPREDISPATCH + PreparePass + keep_open"]
        M5 -->|"UncoveredReason != None"| M7["Ленивая материализация SubmittedCopy\nCommandProcessor::RunGraphicsImpl"]
    end
```

### 4.1 Прямая запись D1 (`BB_GAME_VK_DIRECT=1`)

Реализованный в `gpu/render/game_vk_recorder.cpp`, `gpu/render/game_vk_recorder_caches.cpp`, `gpu/render/game_vk_recorder_emit.cpp`, `gpu/render/game_vk_recorder_resolve.cpp` и `gpu/render/game_vk_execute.cpp` механизм **D1** записывает команды Vulkan непосредственно на потоках `GXWorker` игры во время вызовов `libGnm`, минуя Stage A/B для **>91–93 %** вызовов рисования:
- **Потоковые спаны (`DcbStream`)**: каждый активный DCB (`gpu/render/game_vk_stream.h`) формирует спаны вторичных командных буферов `VkCommandBuffer`, привязанные к смещениям в DCB и дельтам состояния.
- **Lock-Free кэши пайплайнов и draw (`gpu/render/game_vk_caches.h`)**:
  - `PublishedPipeline`: неизменяемый снимок скомпилированного `V2Ready`-пайплайна для наследования состояния между DCB.
  - `PipeMemo` и `ResCache`: мемоизация выбора пайплайна и привязок ресурсов в куче потока.
  - `DrawCache`: переиспользует проверенные пакеты draw и 1024-байтные строки аргументов между кадрами, пока эпохи чанков (`BineGpuChunkEpochSharedState`) не изменились.
  - `MultiDraw` (`gpu/render/multi_draw.cpp`): склеивает серии совместимых вызовов рисования с общим пайплайном и состоянием.
- **1024-байтная строка `ReadyGpuDrawRow` и `HostPrep v2` (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`)**: каждый draw в D1 адресует свою строку `ReadyGpuDrawRow` (`gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`) через 64-битный Buffer Device Address (BDA) без перепривязки descriptor sets. `HostPrep v2` собирает 16-слотовые чанки и дескрипторы с `ordinal >= 8` сразу на CPU, разгружая GPU-шейдер `gpu/render/shaders/ready_flat_prep.comp` на 52 %–83 %.

### 4.2 `PREDISPATCH`, `keep_open` и `V2Ready::PreparePass`

- **`PREDISPATCH` (`BB_GAME_VK_DIRECT_PREDISPATCH=1`, `BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT=1`)**: модуль `gpu/render/game_vk_prep_arena.cpp` запускает все подготовительные волны flat-prep *до* открытия прохода динамического рендеринга Vulkan, исключая барьеры compute внутри render pass.
- **Удержание прохода открытым (`keep_open`)**: в `gpu/render/rasterizer.cpp` и `gpu/cp/cp_graphics.cpp` флаг `keep_open` сохраняет активный `vkCmdBeginRendering` между соседними пачками вторичных буферов, когда `CanAppendPreRecordedSecondaries` (`gpu/render/scheduler.h`) подтверждает совпадение цветовых/глубинных буферов, форматов, числа сэмплов и области рендеринга.
- **Единая подготовка прохода (`V2Ready::PreparePass`)**: `V2Ready::PreparePass(Rasterizer&, bool republish_active_targets)` (`gpu/render/v2_ready.h`, `gpu/render/v2_ready.cpp`) объединяет публикацию активных рендер-таргетов, синхронизацию таблицы страниц BDA в Set 2, сброс GPU хэш-таблиц `T#`/`S#` и барьеры layout / DCC перед исполнением спанов.

### 4.3 R2 (`BB_GAME_VK_DIRECT_HOOK_DIRECT=1`) и Zero-CP (`BB_ZERO_CP_ASSEMBLER=1` / `BB_ZERO_CP=1`)

- **Теневое состояние R2 (`gpu/render/game_vk_hook_direct.h`, `gpu/render/game_vk_hook_direct.cpp`)**: с помощью `BbGnmHle::GnmHleDirectState` (`gpu/gnm_lib/gnm_hle_direct_state.h`) хуки state-setter функций `libGnm` обновляют теневую копию `Gcn::Regs` и пользовательских SGPR напрямую из аргументов C++, полностью устраняя повторное сканирование PM4 (`walk_to`) на потоках игры.
- **Поток записей и сборщик Zero-CP (`gpu/cp/zero_cp_records.h`, `gpu/cp/zero_cp_records.cpp`, `gpu/cp/zero_cp_assembler.h`, `gpu/cp/zero_cp_assembler.cpp`)**:
  - Не-draw хуки `libGnm` (`dispatch*`, `writeAtEndOfPipe`, `waitOnAddress`, `dmaData`, `waitOnCe`, `incrementDeCounter`, маркеры) записывают компактные **32-байтные POD-структуры `DcbNonDrawRecord`**, упорядоченные по смещению в DCB, вместе с записями Constant Engine `CcbHookRecord` и диапазонами `ZeroCpElidedSegment`.
  - В `SubmitGfx` функция `AssembleSubmissionPlan` линейно объединяет спаны вторичных `VkCommandBuffer` из D1 с операциями `DcbNonDrawRecord` / `CcbHookRecord` и отслеживает межсабмитные и async-compute метки через `ZeroCpInFlightTracker`.
  - Для полностью покрытого сабмита `SubmitGfx` пропускает копирование `SubmittedCopy` (`memcpy`) и полные сканы DCB на Stage A за счёт быстрого продвижения состояния **O(delta) `MirrorSummary`**, исполняя готовый план напрямую через `CommandProcessor::RunZeroCpPlan`.

### 4.4 Автоматический возврат на PM4 и двойная верификация

Корректность рендеринга гарантируется двумя независимыми механизмами автоматического отката:
1. **Монитор здоровья R2**: `HookDirectAutoFallbackEnabled` / `TriggerHookDirectAutoFallback` (`gpu/render/game_vk_hook_direct.h`) контролирует обход непокрытых участков DCB; при обнаружении некорректного заголовка PM4 или росте доли непокрытых PM4-гэпов свыше 50 % по вызовам рисования либо байтам R2 автоматически отключает прямое теневое ведение и возвращает полный обход `walk_to`.
2. **Вердикт покрытия на каждый сабмит (`pending_plan->Covered()`)**: `AssembleSubmissionPlan` проверяет весь сабмит целиком и при любой неподдерживаемой конструкции выставляет `UncoveredReason` (`gpu/cp/zero_cp_assembler.h`: `UncoveredDraw`, `IndirectDraw`, `IndirectBuffer`, `CondExec`, `PredicationActive` при неразрешимом `PlanOpKind::SetPredication`, `UncoveredNonDraw`, `UnmetWaitLabel`, `CcbUnsupported`, `CcbCounterDeadlock`, `RolloverHazard`, `InvalidPm4`, `QueueFull`, `RepairedBuffer`). Если `!pending_plan->Covered()`, лениво формируется `SubmittedCopy` и весь сабмит прозрачно исполняется через `CommandProcessor::RunGraphicsImpl`. Режим `BB_ZERO_CP_ASSEMBLER=dry_run` включает побитовую сверку плана сборщика с фактическим исполнением `CommandProcessor::RunGraphicsImpl`.

---

## 5. Кэш пайплайнов, управление памятью и живая синхронизация апскейлера

### 5.1 Предкомпиляция GPL в стиле Fossilize и `mmap`-индекс SPIR-V

- **Кэш драйвера «прогрел и уничтожил» (`BB_GPL_FOSSILIZE_CACHE=1` по умолчанию):** На холодном/непрогретом старте `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) вызывает `GplManager::WarmPreRasterAndDestroy` и `GplManager::WarmFragmentShaderAndDestroy` (`gpu/render/pipeline_gpl.cpp`), прогревая библиотеки стадий в `DriverPcache` и сразу уничтожая их `VkPipeline`-дескрипторы вместо удержания 11k+ пайплайнов в `GplManager`. После завершения записывается маркер `gpl_driver_warmed.bin`; на тёплом старте (при валидных `gpl_spirv_cache.bin` и `gpl_driver_warmed.bin`) создание библиотек на старте пропускается, а недостающие стадии достраиваются по требованию из `DriverPcache`.
- **Read-only `mmap`-индекс SPIR-V (`BB_GPL_SPIRV_MMAP=1` по умолчанию):** `GplSpirvIndexedCache` (`gpu/platforms/ps4/render/gpl_spirv_indexed_cache.cpp`) открывает `gpl_spirv_cache.bin` через read-only `mmap` с компактным индексом смещений вместо загрузки всех SPIR-V модулей в кучу (~0,4 с загрузка индекса шейдеров на тёплом старте, ~3,5 ГБ RSS в 3D).
- **Отключение LTO по умолчанию и обрезка кучи:** `BB_GPL_LTO=0` (флаг `LINK_TIME_OPTIMIZATION_BIT_EXT` включается только явно) предотвращает удержание LTO-метаданных в библиотеках GPL, а `malloc_trim(0)` (`gpu/platforms/ps4/render/shader_scanner.cpp`) возвращает освобождённые страницы кучи обратно ОС.

### 5.2 Управление VRAM и гостевыми зеркалами памяти

- **Обрезка статических аллокаций VRAM (`BB_VRAM_TRIM=1` по умолчанию):** Уменьшает завышенные статические пулы VRAM (`StagingBufferPool` keep/initial сегменты 128/32 МиБ, `ObjectMotion` 1 Mi вершин / 32 МиБ, `MirrorPoolCap` 64 МиБ в `gpu/layer/buffer_cache_layer.cpp`).
- **Вытеснение неиспользуемых гостевых блоков из VRAM (`BB_LAYER_IDLE_DIRECT_USE=1` по умолчанию):** `LayerProcessIdle` (`gpu/layer/buffer_cache_layer.cpp`) отслеживает простаивающие зеркала гостевой памяти по прямым привязкам (`layer_group_use`) вместо широких страничных привязок (`group_use`), позволяя переводить неактивные блоки из VRAM в RAM.

### 5.3 Живая синхронизация прокси апскейлера

- **Гибридные пресеты (`BB_LIVE_HYBRID=1`) и `SceneTargets`:** `SceneTargets` (`gpu/upscale/upscale_abi_adapter.cpp`) управляет прокси-буферами пониженного разрешения совместно с `BB_LIVE_HYBRID=1`, обеспечивая переключение между `FSR 4`, `FSR 3.1`, `FSR 1`, `DLSS` (на RTX) и `TAA` на лету без перезапуска.
- **Исправление read-only прокси глубины (`BB_PROXY_RO_DEPTH_FIX=1` по умолчанию):** Привязывает read-only прокси глубины `SceneTargets` через `SampleProxy` в layout `eDepthStencilReadOnlyOptimal` вместо принудительного `eDepthStencilAttachmentOptimal` (`gpu/render/raster_targets.cpp`).
- **Сброс масштаба прохода сцены:** `InvalidateScenePassEnv(bool reset_last_scale)` (`gpu/render/game_vk_recorder_caches.cpp`) сбрасывает кэшированный масштаб при смене пресета апскейлера на лету, устраняя вспышки и просадки FPS.

---

## 6. Подтверждённые метрики производительности (декабрь 2026, LTO и LTO+PGO)

Все замеры выполнены с полной визуальной корректностью кадра:

| Платформа и конфигурация | Игра и сцена | Установившаяся производительность | Холодный → тёплый старт (кэш GPL) | Ключевые показатели конвейера |
|---|---|---|---|---|
| **Настольный ПК**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Нативное `2560×1080`, **LTO** | ***Bloodborne*** | **86,4–87,9 FPS**<br>(`1% low`: **65,9 FPS**) | **~0,4 с** индекс шейдеров | **93,1 % D1** прямого покрытия; **0** компиляций шейдеров и пайплайнов в установившемся режиме; ~3,5 ГБ RSS в 3D |
| **Настольный ПК**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Нативное `2560×1080`, **LTO** | ***inFAMOUS: Second Son***<br>(Сцена на мосту, **12,3k draw/кадр**) | Чистый запуск и рендеринг | **+73 с → +26 с** (~2,8× быстрее) | Шторм компиляций `PA_CL_UCP_0` устранён через `BB_V2_DYNAMIC_USER_CLIP_PLANES=1`; чистые 8/8 кадров серии |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO** | ***Bloodborne*** | **40,7 FPS** | Тёплый старт из кэша GPL | Полная загрузка 15 Вт APU до применения PGO |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO+PGO** | ***Bloodborne*** | **42,8 FPS**<br>(пик **43,0 FPS**) | Тёплый старт из кэша GPL | **91,7 мкс/draw** (**−37,4 % CPU/draw** относительно базового уровня до Zero-CP/PGO) |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO / LTO+PGO** | ***inFAMOUS: Second Son***<br>(Сцена на мосту, **12,3k draw/кадр**) | **5,2 FPS** (замер до фикса UCP) | Тёплый старт из кэша GPL | Чистое изображение и полный HUD, **0** ошибок или сбросов GPU (GPU faults/resets) |

---

## 7. Руководство для контрибьюторов и инженерные инварианты

### Приоритетные точки входа для контрибьюторов

1. **Прямой compute в D1 и `DrawIndexIndirect`**: расширение покрытия D1 / Zero-CP на высокочастотные compute-диспатчи (~920 на кадр в сцене на мосту *inFAMOUS: Second Son*) и косвенные вызовы рисования (`gpu/render/game_vk_recorder.cpp`, `gpu/cp/zero_cp_assembler.cpp`).
2. **Синхронизация гэпов R2 для игр с внехуковым PM4**: согласование `walk_cursor` и теневого состояния `DcbStream` при смешивании инлайновых пакетов PM4 с вызовами `libGnm` (`gpu/render/game_vk_hook_direct.cpp`).
3. **Покрытие транслятора шейдеров V2**: снижение числа отказов `plan_dynamic` и поддержка дивергентной индексации `sampler:vgpr` в вершинных шейдерах через bindless-массивы Set 1 / Set 2 (см. [SHADER_TRANSLATOR_V2.ru.md](SHADER_TRANSLATOR_V2.ru.md)).

### Обязательные инженерные инварианты

- **Архитектура прослойки трансляции и изоляция `gpu/games/`**: базовые подсистемы (`src/`, `gpu/cp/`, `gpu/gnm_lib/`, `gpu/render/`, `gpu/platforms/ps4/shader/v2/`) обязаны оставаться на 100 % универсальными и не зависящими от конкретной игры. Любые игровые хуки, патчи памяти и профили `BineGameHints` размещаются строго в `gpu/games/` (`gpu/games/bloodborne.cpp`, `gpu/games/infamous.cpp`), `games/`, `profiles/` или `patches/`.
- **Единый реестр переменных окружения**: каждый флаг `BB_*` декларируется в `gpu/shim/bb_env_vars.def` и проверяется скриптом:
  ```bash
  python3 scripts/env_vars.py --check
  ```
- **`PT_TLS < 0x19000`**: запрещено добавлять крупные `thread_local` массивы и структуры в код `libbine_ps4.so` и `libbbgpu.so`; потоковое состояние выделяется в куче и проверяется тестами `ctest` (`test_gnm_lib_42`, `test_gnm_lib_ticket_and_regs_memo`).
- **Проверка автономной сборки по C99 ABI**: любые правки в `gpu/shim/`, `gpu/platform/` или `include/bine/` должны проходить автономную сборку фронтенда без заголовков и библиотек `BineCore`:
  ```bash
  cmake -S . -B out/build-fe -G Ninja \
      -DBINE_SDK_DIR=/path/to/bine-sdk \
      -DBINE_PS4_BUILD_FULL_ENGINE=OFF
  cmake --build out/build-fe
  nm -D --defined-only out/build-fe/libbine_ps4.so
  ```
  Вывод `nm -D --defined-only` должен содержать ровно 4 C-символа из `cmake/bine_ps4.map` и ноль символов `_Z*`.
