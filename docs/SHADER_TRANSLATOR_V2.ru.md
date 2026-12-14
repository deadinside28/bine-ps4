# Транслятор шейдеров V2 (`GCN → V2 IR → SPIR-V`)

> **English version:** [SHADER_TRANSLATOR_V2.md](SHADER_TRANSLATOR_V2.md) | **Связанные документы:** [ARCHITECTURE.ru.md](ARCHITECTURE.ru.md) · [ZERO_CP_PLAN.md](ZERO_CP_PLAN.md) · [GAMES_INFAMOUS.ru.md](GAMES_INFAMOUS.ru.md)

Транслятор шейдеров V2 является **единственным транслятором шейдеров** в `bine-ps4` (устаревший транслятор V1 полностью удалён). Он компилирует бинарный код шейдеров PlayStation 4 GFX7 (AMD Sea Islands / GCN класса Bonaire) в модули Vulkan SPIR-V 1.3. На полном наборе программ *inFAMOUS: Second Son* (`10 374` отсканированных шейдера) и *Bloodborne* транслятор V2 генерирует **100 % валидный SPIR-V** как для `subgroup_size = 64` (Wave64), так и для `subgroup_size = 32` (Wave32 / split-wave) с **`0` ошибок `spirv-val`**.

---

## 1. Разделение фронтенда и нейтрального ядра

Чтобы платформенно-нейтральный компилятор (`bine`, `LGPL-3.0-or-later`) оставался переиспользуемым для других фронтендов, а вся специфика ISA/ABI PS4 была изолирована в `bine-ps4` (`GPL-3.0-or-later`), транслятор V2 разделён по границе C99 ABI `include/bine/shader_frontend_abi.h` (`bine-sdk`, `0BSD`):

```mermaid
flowchart LR
    subgraph PS4["bine-ps4 (GPL-3.0-or-later)"]
        GCN["gpu/gcn/ (20 файлов)\nТаблицы GFX7 ISA, sharps,\nGcn::Regs (0xA000+)"]
        FE["gpu/platforms/ps4/shader/v2/ (88 файлов)\ndecode/ · ir/ · mem/ · plan/ · spirv/\nBineShaderFrontendGetVtable"]
        EMIT["Ps4SpirvContext\nps4_spirv_emitter.{h,cpp}\nBineSpirvCustomEmitterVtable"]
        GCN --> FE
        FE --> EMIT
    end

    subgraph ABI["bine-sdk (0BSD)"]
        SABI["include/bine/shader_frontend_abi.h\nBineShaderFrontendVtable\nBineShaderCoreApi\nBineSpirvCustomEmitterVtable"]
    end

    subgraph CORE["bine (LGPL-3.0-or-later)"]
        SC["gpu/shader/ (86 файлов C/C++)\ncore/ · v2/cfg/ · v2/ir/\nv2/plan/ · v2/spirv/ · v2/inject*\nbine_shader_core_get_api"]
    end

    FE <-->|"ps4_core_proxy.h"| SABI
    EMIT <-->|"Колбэки памяти и стадий"| SABI
    SABI <-->|"gpu/shader/core/shader_c_abi.cpp"| SC
```

### Карта директорий

| Репозиторий и путь | Число файлов | Подсистемы и ключевые файлы |
|---|---|---|
| **`bine-ps4`**: `gpu/gcn/` | **20 файлов** (`5 .cpp`, `15 .h`/`.inc`) | Таблицы инструкций GFX7 (`gpu/gcn/isa.h`, `gpu/gcn/isa_table.inc`), аппаратные регистры контекста/SH/UC (`gpu/gcn/regs.h`, `gpu/gcn/regs_gfx7.inc`), дескрипторы `T#`/`V#`/`S#` (`gpu/gcn/sharps.h`), тайлинг поверхностей и форматы (`gpu/gcn/tiling.cpp`, `gpu/gcn/formats.cpp`). |
| **`bine-ps4`**: `gpu/platforms/ps4/shader/v2/` | **88 файлов** (`62 .cpp`, `26 .h`) | `decode/` (34 файла: табличный декодер GCN ISA и `gcn_register_model.h`), `ir/` (14 файлов: подъём GCN в SSA IR), `mem/` (10 файлов: декодирование буферов/текстур/LDS/экспортов), `plan/` (11 файлов: трассировщик 1/2-уровневых SRT `Tracer`, форматы буферов, `RequiresWave64`), `spirv/` (14 файлов: `Ps4SpirvContext` и генерация `V2Ready` BDA/bindless), а также `gpu/platforms/ps4/shader/v2/pipeline.cpp`, `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h` и `gpu/platforms/ps4/shader/v2/slice.cpp`. |
| **`bine-ps4`**: `gpu/platforms/ps4/shader/abi_v2/` | **7 файлов** (`1 .cpp`, `6 .h`) | Структуры `V2Ready` и bindless ABI: `gpu/platforms/ps4/shader/abi_v2/bindless.h`, `gpu/platforms/ps4/shader/abi_v2/ready.h`, `gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`, `gpu/platforms/ps4/shader/abi_v2/spec_constants.h`. |
| **`bine`**: `gpu/shader/` | **86 файлов C/C++** (`49 .cpp`, `37 .h`, + `gpu/shader/v2/ARCHITECTURE.md`) | `core/` (5 файлов: `gpu/shader/core/shader_c_abi.cpp` с реализацией `bine_shader_core_get_api`), `v2/cfg/` (22 файла: доминаторы, естественные циклы, SCC, структурирование потока управления, `exec_lift.cpp`, `state_machine.cpp`), `v2/ir/` (29 файлов: SSA `IrProgram`, `phi.cpp`, `local_predicate.cpp`, `integer_interpolation.cpp`), `v2/plan/` (4 файла: `motion_plan.cpp`, `upscale_hints.cpp`), `v2/spirv/` (19 файлов: генератор SPIR-V 1.3 на базе Sirit), плюс `gpu/shader/v2/inject.cpp`, `gpu/shader/v2/inject_eval.cpp` и `gpu/shader/v2/validate.cpp`. |

### Взаимодействие через C99 Shader ABI (`include/bine/shader_frontend_abi.h`)

1. **`BineShaderFrontendGetVtable`** (`gpu/platforms/ps4/shader/v2/pipeline.cpp`): возвращает статическую таблицу `BineShaderFrontendVtable` (`"ps4-gcn-v2"`) с методами `get_register_model`, `describe_stage` и `translate_to_ir`.
2. **`bine_shader_core_get_api`** (`gpu/shader/core/shader_c_abi.cpp`): экспортирует `const BineShaderCoreApi*`; на стороне `bine-ps4` вызовы обёрнуты в RAII-прокси `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h` (`GcnV2::Ps4Abi::CfgState`, `IrProgram`, `SpvBuilderProxy`, `SpvModuleProxy`).
3. **`BineSpirvCustomEmitterVtable`** (`gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.h`, `gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`): позволяет нейтральному генератору SPIR-V (`BineShaderCoreApi::spv_emit`) делегировать в `Ps4SpirvContext` чтения BDA в `V2Ready`, выбор bindless-индексов `T#`/`S#`, vertex pulling, счётчики GDS, тесселяционную LDS и распаковку экспортов MRT без зависимости `bine` от заголовков GCN.

---

## 2. Конвейер компиляции (`GCN → V2 IR → SPIR-V`)

Компиляция разделена на **контекстно-независимую фазу фронтенда** (`GcnV2::AcquireFrontEnd`, кэшируемую между вызовами и на диске через `gpu/platforms/ps4/render/v2_frontend_cache.cpp` при `BB_V2_FRONTEND_CACHE=1`) и **специализированную под стадию генерацию SPIR-V** (`GcnV2::Translate` в `gpu/platforms/ps4/shader/v2/pipeline.cpp`):

### Фаза A — Контекстно-независимый фронтенд (`GcnV2::AcquireFrontEnd`)

1. **Декодирование GCN ISA (`DecodeProgram`, `gpu/platforms/ps4/shader/v2/decode/decode.cpp`)**:
   - Разбирает форматы SOP1/SOP2/SOPC/SOPK/SOPP, VOP1/VOP2/VOP3/VOP3P/VOPC, VINTRP, DS, MUBUF/MTBUF, MIMG, SMEM, EXP, SDWA и DPP, а также распознаёт прологи fetch-шейдеров по инструкции `S_SWAPPC_B64` (`has_fetch_shader`, `fetch_sgpr_base`).
2. **Построение CFG и подъём `EXEC` (`CfgState`, `gpu/shader/v2/cfg/`)**:
   - `Build` формирует базовые блоки из `BuildGcnFlowInsts`; `AnalyzeExec` анализирует идиомы сохранения и восстановления 64-битной маски `EXEC` (`S_AND_SAVEEXEC_B64`, `S_OR_B64`, `S_XOR_B64`, `S_CBRANCH_EXECZ`).
   - Цепочка `ComputeDominators` → `FindLoops` → `Structure` восстанавливает дерево структурных ветвлений и циклов; для неприводимых графов (irreducible CFG) используется диспетчер `gpu/shader/v2/cfg/state_machine.cpp`.
   - При включённых `BB_V2_STRUCTURED_EXEC=1` и `BB_V2_STRUCTURED_EXEC_LOOP=1` проход `LiftExec` (`gpu/shader/v2/cfg/exec_lift.cpp`) поднимает манипуляции маской `EXEC` напрямую в структурные конструкции SPIR-V `OpSelectionMerge` (`if`/`else`), `demote` во фрагментных шейдерах и выходы из циклов при отсутствии межлейновых/WQM-конфликтов.
3. **Построение типизированного SSA IR (`IrProgram`, `gpu/platforms/ps4/shader/v2/ir/build.cpp` и `gpu/shader/v2/ir/`)**:
   - На основе `BineShaderRegisterModel` (`gpu/platforms/ps4/shader/v2/decode/gcn_register_model.h`) разделяет скалярные банки `Uniform` (SGPR, маски предикатов `VCC`, `EXEC`, `SCC`, `M0`) и векторные банки `Varying` (VGPR).
   - Выполняет расстановку φ-узлов `InsertPhis` (`gpu/shader/v2/ir/phi.cpp`), трансляцию инструкций `Ir::BuildIr` / `TranslateProgram` (`gpu/platforms/ps4/shader/v2/ir/translate.cpp`) и оптимизацию `EliminateLocalBallots` (`gpu/shader/v2/ir/local_predicate.cpp`), сворачивающую локальные преобразования ballot ↔ предикат в чистые булевы SSA-значения.
4. **Трассировка SRT и планирование ресурсов (`Plan::BuildPlan`, `gpu/platforms/ps4/shader/v2/plan/build.cpp`)**:
   - `Plan::Tracer` (`gpu/platforms/ps4/shader/v2/plan/trace.cpp`) выполняет обратный слайсинг каждого обращения к памяти через корневые SGPR (`SPI_SHADER_USER_DATA_*`), **1- и 2-уровневые таблицы ресурсов шейдера (SRT)** (`S_LOAD_DWORDX4` / `S_LOAD_DWORDX8`) и константные смещения, классифицируя слоты `V#`, `T#`, `S#`, константные буферы, LDS и GDS (фиксируя `Plan::DynamicReason`, например `DynamicReason::Vgpr`, если дескриптор зависит от VGPR).
   - `Plan::RequiresWave64` и `Plan::ComputeWaveScratchBytes` (`gpu/platforms/ps4/shader/v2/plan/wave32.h`, `gpu/platforms/ps4/shader/v2/plan/wave32.cpp`) статически определяют, независим ли шейдер от ширины волны (допуская нативный запуск с `subgroup_size = 32` при `BB_V2_AUTO_WAVE32=1`), либо требует Wave64 / LDS-буфера для split-wave compute.

### Фаза B — Специализация стадии и генерация SPIR-V (`GcnV2::Translate`)

1. **Проходы фрагментной точности и апскейлеров**:
   - `ApplyIntegerInterpolationFix` (`gpu/shader/v2/ir/integer_interpolation.cpp`) масштабирует усечение интерполированных входов на $1 + 2^{-16}$ на GPU без аппаратных барицентриков.
   - `AnalyzeMotionPlanAbi` (`Plan::AnalyzeMotionPlan`) и `AnalyzeUpscaleAbi` (`Plan::AnalyzeUpscale`, через `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h`) извлекают матрицы камеры, регистры джиттера и семантику экспортов векторов движения для темпоральных апскейлеров (FSR 3 / FSR 4 / DLSS).
2. **Эмиссия SPIR-V (`spv_emit` + `Ps4SpirvContext` + `inject.cpp`)**:
   - Заполняет `BineShaderStageInterface` (атрибуты вершин, барицентрики, `user_clip_plane_mask`, specialization-константы форматов MRT) и вызывает `BineShaderCoreApi::spv_emit` (`gpu/shader/v2/spirv/spirv_generate.cpp`) с таблицей колбэков `Ps4SpirvContext::MakeVtable()`.
   - При наличии шейдерных модов (`gpu/shader/v2/inject.cpp`, `gpu/shader/v2/inject_eval.cpp`, `gpu/shader/v2/spirv/spirv_inject.cpp`) в модуль встраиваются выражения встроенного DSL.

---

## 3. Модель исполнения и ресурсов `V2Ready`

Режим `V2Ready` (`BB_V2_READY=full`, `gpu/render/v2_ready.h`, `gpu/platforms/ps4/shader/abi_v2/ready.h`) устраняет выделение descriptor sets на каждый draw и пересоздание pipeline layout. Все графические пайплайны `V2Ready` используют **единый неизменяемый `VkPipelineLayout`**, опирающийся на глобальные bindless-массивы (Set 1), глобальные GPU-таблицы (Set 2), 240-байтный блок push-констант (`ReadyPushData`) и BDA-строки аргументов на каждый draw:

```text
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                 Единый неизменяемый VkPipelineLayout режима V2Ready                  │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Set 1 (BindlessSet = 1, gpu/platforms/ps4/shader/abi_v2/bindless.h)                  │
│   ├─ Bindings 0, 2..17 : 17 типизированных массивов текстур BindlessImageKind        │
│   │                      (Plain2D=4096, Array2D=1024, UInt2D=1024, SInt2D=1024 и др. │
│   │                       до 9 984 текстур суммарно по 17 типам SPIR-V image)        │
│   └─ Binding 1         : BindlessSamplerBinding (до 1 024 сэмплеров VkSampler)       │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Set 2 (ReadySet = 2, gpu/platforms/ps4/shader/abi_v2/ready.h)                        │
│   ├─ Binding 0 : 64-битная таблица страниц Guest-VA -> Host-BDA (u64[], fallback)    │
│   ├─ Binding 1 : 8-путевая GPU хэш-таблица T# (ReadyImageEntry,   12 dword = 48 Б)   │
│   ├─ Binding 2 : 8-путевая GPU хэш-таблица S# (ReadySamplerEntry,  8 dword = 32 Б)   │
│   ├─ Binding 3 : ReadyControlBuffer           (16 dword = 64 Б, телеметрия промахов) │
│   └─ Binding 4 : ReadyGpuPrepControlBinding   (блок управления GPU flat-prep)        │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Push Constants: ReadyPushData (240 Б <= лимита 256 Б Vulkan)                         │
│   ├─ +0..63   : vs_ud[16] (сырые SPI_SHADER_USER_DATA_VS_0..15)                      │
│   ├─ +64..127 : ps_ud[16] (сырые SPI_SHADER_USER_DATA_PS_0..15)                      │
│   ├─ +128..167: viewport {xoffset, yoffset, xscale, yscale}, motion_param,           │
│   │             scene_size, zero_bda_{lo,hi}, table_epoch, table_masks               │
│   ├─ +168..199: image_index[8]   (16 x u16: PS 0..7, VS 0..7; 0xFFFF = хэш-таблица)  │
│   ├─ +200..231: sampler_index[8] (16 x u16: PS 0..7, VS 0..7; 0xFFFF = хэш-таблица)  │
│   └─ +232..239: flat_bda_lo, flat_bda_hi -> 64-битный BDA плоской строки draw        │
└──────────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼  64-битный PhysicalStorageBuffer (BDA)
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ Строка draw в кольцевом буфере (ReadyGpuDrawRow = 1 024 Б в D1 / HostPrep v2)        │
│   ├─ ReadyFlatArgs (512 Б): vs_root_bda[16], ps_root_bda[16],                        │
│   │                         vs_vsharp[8], ps_vsharp[8] (16 Б ReadyFlatBufferSlot)    │
│   ├─ ReadyMultiStageFlatArgs (1 664 Б при активных HS/DS/GS: +3 x 384 Б aux-стадий)  │
│   ├─ ReadyFlatExtArgs (384 Б, BB_V2_READY_NESTED_SRT=1): V# 8..15 + 2-уровневые SRT  │
│   └─ ReadyFlatPullAttr[8] (8 x 32 Б = 256 Б): предразрешённые V# + BDA для pull VS   │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

### Быстрое разрешение дескрипторов и безветвевые откаты

- **Индексные подсказки `T#` / `S#` (`BB_V2_READY_TSHARP_INDEX=1`)**: когда CPU (`HostPrep v2`) или подготовительный compute-шейдер (`gpu/render/shaders/ready_flat_prep.comp`) заранее разрешает текстуру или сэмплер, его 16-битный bindless-индекс в Set 1 упаковывается в `image_index` / `sampler_index`. Если в слоте записано `ReadyNoIndex` (`0xFFFF`), сгенерированный SPIR-V (`gpu/platforms/ps4/shader/v2/spirv/spirv_ready_index.cpp`) прямо на GPU ищет дескриптор в 8-путевой хэш-таблице Set 2 (`ReadyImageEntry` / `ReadySamplerEntry`).
- **Безветвевой откат на таблицу страниц BDA (`BB_V2_READY_DYNAMIC_BDA=1`)**: чтения буферов и SRT выполняются напрямую по 64-битному BDA из `ReadyFlatArgs`, если тег `d1_tag` совпадает с текущим `V#` и смещение укладывается в непрерывный диапазон; при несовпадении тега или разрыве маппинга шейдер прозрачно переходит к таблице страниц Guest-VA-to-BDA в Set 2 (выходы за границы безопасно перенаправляются в `ReadyZeroBda`).

### Многоуровневая иерархия мемоизации

Для снижения цены записи draw в установившемся режиме до субмикросекундных попаданий в кэш V2 использует семь уровней мемоизации:
1. **`V2FrontEndCache`** (`gpu/platforms/ps4/render/v2_frontend_cache.h`): кэширует `CfgState` + `IrProgram` + `Plan` по 64-битному хэшу GCN-кода.
2. **`V2MaterialBundleCache`** (`gpu/render/v2_material_memo.h`): мемоизирует пачки разрешённых bindless-индексов материалов (`T#`/`S#`).
3. **`pipeline_select_memo.h`** (`gpu/render/pipeline_select_memo.h`): быстрый direct-mapped кэш выбора `VkPipeline` по хэшам программ и статическому состоянию рендера.
4. **`stage_memo.h`** (`gpu/render/stage_memo.h`): кэширует извлечение `VertexStageInfo` / `FragmentStageInfo` / `ComputeInfo` и расчёт `stage_state_hash`.
5. **`ready_index_memo.h`** (`gpu/platforms/ps4/resources/ready_index_memo.h`): размещённый в куче (`0 Б` в `PT_TLS`) кэш отображения сырых dword `T#`/`S#` и эпохи в индексы Set 1.
6. **`ready_trap_memo.h`** (`gpu/platforms/ps4/render/ready_trap_memo.h`): устраняет повторную установку write-trap на уже защищённые страницы SRT и дескрипторов.
7. **Горячие кэши D1 (`ResCache`, `PipeMemo`, `DrawCache`)** (`gpu/render/game_vk_caches.h`): локальные lock-free кэши потоков `GXWorker`, переиспользующие готовые строки `ReadyGpuDrawRow` между кадрами.

---

## 4. Полная предкомпиляция GPL (`VK_EXT_graphics_pipeline_library`, `BB_SHADER_PRECOMPILE_GPL=1`)

`bine-ps4` устраняет статтеры компиляции шейдеров во время игры за счёт `VK_EXT_graphics_pipeline_library` (GPL) и безрецептного стартового сканера:

### 4.1 Сканер архивов и памяти + безрецептный синтез `StageInfo`

- **`Vulkan::ShaderV2::ShaderScanner`** (`gpu/platforms/ps4/render/shader_scanner.h`, `gpu/platforms/ps4/render/shader_scanner.cpp`): при запуске параллельно на `BB_IMPORT_THREADS` потоках сканирует игровые архивы (`.psarc`, `.ttdat` и распакованные файлы `/app0` через `gpu/platforms/ps4/render/shader_scan.cpp`), находя все бинарники `OrbShdr` до входа в геймплей.
- **Безрецептный синтез стадий (`gpu/platforms/ps4/render/v2_stage_synth.h`, `gpu/platforms/ps4/render/v2_stage_synth.cpp`)**: автоматически синтезирует канонические `VertexStageInfo`, `FragmentStageInfo` и `ComputeInfo` прямо из IR `GcnV2::FrontEnd` (атрибуты `VINTRP`, входные барицентрики VGPR, группы выборки вершин `S_SWAPPC_B64`, размерности Cube/3D `MIMG` и 56-dword тождественные константы специализации `ABGR_32` MRT) без привязки к внешним файлам `shader_recipes.bin`.

### 4.2 Дисковые кэши (`user/cache/<serial>/`) и прогрев в стиле Fossilize

Все файлы кэша верифицируются ключом **`BineGpuGplCacheKey`** (`gpu/render/gpl_cache_key.h`, `include/bine/gpu_render_abi.h`), включающим хэш версии транслятора V2, `pipelineCacheUUID` драйвера, `vendorID`/`deviceID`, размер подгруппы и активные флаги ABI `V2Ready`:

| Файл кэша (`user/cache/<serial>/`) | Реализация менеджера | Содержимое и назначение |
|---|---|---|
| `gpl_spirv_cache.bin` | `GplSpirvIndexedCache` (`gpu/platforms/ps4/render/gpl_spirv_indexed_cache.cpp`) и `gpu/render/gpl_spirv_cache.cpp` | Предскомпилированные канонические и специализированные модули SPIR-V (VS/PS/CS) от `ShaderScanner::RunStartupPrecompile`. Открывается через read-only `mmap` с компактным индексом смещений (`BB_GPL_SPIRV_MMAP=1` по умолчанию): загрузка индекса за ~0,4 с, ~3,5 ГБ RSS в 3D. |
| `gpl_driver_warmed.bin` | `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) | Маркер завершения прогрева `WarmPreRasterAndDestroy` / `WarmFragmentShaderAndDestroy` (`BB_GPL_FOSSILIZE_CACHE=1` по умолчанию) в `DriverPcache` с немедленным уничтожением `VkPipeline`. На тёплом старте создание библиотек пропускается, а недостающие достраиваются по требованию. |
| `gpl_semantics.bin` | `ShaderScanner` (`gpu/platforms/ps4/render/shader_scanner.cpp`) | Сохраняет таблицу семантических локаций интерполянтов при `BB_V2_SEMANTIC_LOCATIONS=1`. |
| `gpl_spirv_runtime.bin` | `gpu/render/gpl_spirv_cache.cpp` | Дописываемый журнал новых вариантов SPIR-V, встреченных в рантайме (подхватывается при следующем тёплом запуске). |
| `gpl_states.bin` | `gpu/platforms/ps4/render/gpl_state_cache.cpp` | Наблюдавшиеся неканонические состояния `VertexStageInfo`, `FragmentStageInfo`, `ComputeInfo` и пары стадий (сериализация в `gpu/platforms/ps4/render/stage_info_serdes.h`). |
| `gpl_pipelines.bin` | `gpu/render/gpl_pipeline_cache.cpp` (в `bine`: `gpu/render/gpl_pipeline_cache.cpp`) | Полные четвёрки ключей `GplFullPipelineKey` (`VI + PreRaster + FS + FO`), используемые при предлинковке пайплайнов в драйверный `VkPipelineCache`. |

### 4.3 Унификация SPIR-V и GPL (декабрь 2026)

Для устранения взрывного роста вариантов, ускорения старта и снижения потребления RAM в V2 по умолчанию включены следующие проходы унификации:

- **Семантические локации интерполянтов (`BB_V2_SEMANTIC_LOCATIONS=1` по умолчанию):** Требует `maxVertexOutputComponents >= 128 && maxFragmentInputComponents >= 128`. Отображает экспорты `Param0..Param31` PS4 и входы FS напрямую в Vulkan `Location = semantic_id` (0..31) вместо уплотнённых/сдвинутых индексов, полностью исключая 24× сдвинутых вариантов предкомпиляции FS (сохраняется в `gpl_semantics.bin`).
- **Унифицированный одно-/мультистадийный FS (`BB_V2_READY_UNIFIED_FS_MULTISTAGE=1` по умолчанию):** Выравнивает смещения полей `ReadyGpuMultiDrawRow` (`gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`) с `ReadyGpuDrawRow` и включает динамический `color_spec` для мультистадийных draw, благодаря чему одностадийный и мультистадийный FS используют один и тот же SPIR-V и одинаковые библиотеки GPL.
- **Унифицированные image-спеки (`BB_V2_UNIFIED_IMAGE_SPECS=1` по умолчанию):** Исключает специализацию `single_mip` (`BB_V2_GATHER_OPT`) из хэшей состояния стадий v2/Ready, чтобы 1 программа обслуживала любое число mip-уровней одним модулем SPIR-V.
- **Динамический `color_spec` FS (`BB_GPL_FS_DYNAMIC_SPEC=1` по умолчанию):** Заменяет specialization-константы экспорта цвета FS (`SpecId 0..55`) в Ready-модулях на динамическую загрузку из push-констант / плоской строки, обнуляя `color_spec_hash` в `GplFragmentShaderKey`.
- **GPL для не-Ready конвейеров (`BB_GPL_NON_READY=1` по умолчанию):** Включает библиотеки стадий GPL и `LinkFast` для не-Ready V2-пайплайнов с сохранением статических `color_spec` на не-Ready FS.
- **Опциональные motion-варианты (`BB_PRECOMPILE_MOTION_VARIANTS=0` по умолчанию):** `ShaderScanner` предкомпилирует только `motion_vectors=false`; варианты `motion_vectors=true` собираются по требованию или при явном включении.

### 4.4 Четырёхбиблиотечная архитектура GPL и опциональная LTO-перелинковка

`Vulkan::GplManager` (`gpu/render/pipeline_gpl.h`, `gpu/render/pipeline_gpl.cpp`, работающий поверх `include/bine/gpu_render_abi.h` и `gpu/render/pipeline_gpl.cpp` в `bine`) декомпозирует графический пайплайн на 4 стандартные библиотеки Vulkan GPL:
1. **`VERTEX_INPUT_INTERFACE`** (`GplVertexInputKey`: топология примитивов, primitive restart, динамический vertex input).
2. **`PRE_RASTERIZATION_SHADERS`** (`GplPreRasterKey`: хэши SPIR-V VS/GS/TCS/TES, общий `VkPipelineLayout` `V2Ready`, режим полигонов, provoking vertex, clip/clamp).
3. **`FRAGMENT_SHADER`** (`GplFragmentShaderKey`: хэш SPIR-V FS, хэш specialization-констант MRT — обнуляется при `BB_GPL_FS_DYNAMIC_SPEC=1`, число сэмплов растеризации, sample shading).
4. **`FRAGMENT_OUTPUT_INTERFACE`** (`GplFragmentOutputKey`: форматы рендер-таргетов, число сэмплов, хэш состояния смешивания цветов).

При появлении новой комбинации стадий в кадре:
- **Синхронная быстрая линковка (`GplManager::LinkFast`)**: мгновенно соединяет 4 готовые библиотеки за **~3–9 мкс** без просадок времени кадра.
- **Опциональная фоновая LTO-оптимизация (`GplManager::LinkOptimized`, `BB_GPL_LTO=0` по умолчанию)**: по умолчанию `BB_GPL_LTO=0`, чтобы не удерживать LTO-метаданные и лишнюю память в библиотеках GPL. При явном включении (`BB_GPL_LTO=1`) `GplManager` сохраняет `VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT` и ставит фоновые задачи через `gpl_enqueue_lto_task` (`BineGpuRenderApi`) для сборки оптимизированных монолитных пайплайнов (`VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT`).

---

## 5. Текущие ограничения и точки входа для контрибьюторов

### 5.1 Динамические плоскости отсечения (`PA_CL_UCP_0`..`PA_CL_UCP_5`) — решено

- **Решено (`BB_V2_DYNAMIC_USER_CLIP_PLANES=1` по умолчанию):** Шесть уравнений пользовательских плоскостей отсечения PS4 (`PA_CL_UCP_0`..`PA_CL_UCP_5`) теперь загружаются динамически из данных вызова (`ReadyGpuDrawRow` / `ReadyGpuMultiDrawRow` `clip_planes`), а в ключе вершинного модуля остаётся только маска включения. Это полностью устранило шторм компиляций на мосту в *inFAMOUS: Second Son*. Значение `BB_V2_DYNAMIC_USER_CLIP_PLANES=0` оставлено только для возврата к старому запеканию констант.

### 5.2 Сокращение отказов `plan_dynamic`

- **Проблема**: когда `Plan::Tracer` (`gpu/platforms/ps4/shader/v2/plan/trace.cpp`) не может статически свести дескриптор инструкции памяти к скалярному корню или слоту 1/2-уровневой SRT, флаг `GcnV2::Plan::Plan::dynamic` (`gpu/platforms/ps4/shader/v2/plan/plan.h`) помечает план как динамический, после чего `BindablePlan` (`gpu/render/shader_v2.cpp`) отклоняет стандартную привязку с причиной `reason = "plan_dynamic"`.
- **План решения**: расширить протягивание скалярных констант через `phi`/`select` и инварианты циклов в `gpu/platforms/ps4/shader/v2/plan/trace.cpp`, а оставшиеся динамические дескрипторы буферов и текстур направить через GPU хэш-таблицу Set 2 (`ReadyImageEntry`) и 64-битную таблицу страниц BDA.

### 5.3 Поддержка дивергентных / VGPR-индексируемых сэмплеров в вершинных шейдерах (`sampler:vgpr`)

- **Проблема**: ряд вершинных шейдеров индексирует массив дескрипторов сэмплеров `S#` векторным смещением из VGPR. `Plan::Tracer` помечает источник сэмплера как `DynamicReason::Vgpr` (`"vgpr"` в `gpu/platforms/ps4/shader/v2/plan/trace.cpp`), оставляя `plan_.node_sampler_slots[inst.imm] == Plan::NoSlot`. На этапе проверки памяти `Ps4SpirvContext::CheckMemorySupported` (`gpu/platforms/ps4/shader/v2/spirv/ps4_spirv_emitter.cpp`) отклоняет компиляцию с `reason = "dynamic_resource"` и `detail = "sampler:vgpr"`.
- **План решения**:
  1. Загружать 4 dword дескриптора `S#` (`16 Б`) для каждой линии волны через 64-битную таблицу страниц BDA в Set 2 (`ReadyReadWide`) и разрешать индекс сэмплера через GPU хэш-таблицу `ReadySamplerEntry` в Set 2 (`gpu/platforms/ps4/shader/v2/spirv/spirv_ready.cpp`).
  2. Обращаться к `BindlessSamplerArray` в Set 1 с декорацией `spv::Decoration::NonUniform` (`NonUniformResourceIndex` при поддержке `shaderSampledImageArrayNonUniformIndexing` в VS) либо генерировать waterfall-цикл с `OpGroupNonUniformBroadcastFirst` по активным линиям подгруппы.
