<p align="left">
  <a href="https://discord.gg/hgdauHFrM">
    <img src="https://img.shields.io/badge/Discord-%D0%9D%D0%B0%D1%88%20%D1%81%D0%B5%D1%80%D0%B2%D0%B5%D1%80-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Наш Discord-сервер" height="36" />
  </a>
</p>

# Архитектура `bine-ps4`

> **English version:** [README.md](README.md)

## Указатель документации

- **[Системная архитектура (`docs/ARCHITECTURE.ru.md`)](docs/ARCHITECTURE.ru.md)** — Изоляция трёх репозиториев по C99 ABI, загрузчик Orbis ELF/SELF, lock-free ловушки записи `memfd`, `42/42` HLE `libGnm`, прямой конвейер Vulkan D1 / R2 / Zero-CP, кэш GPL в стиле Fossilize, обрезка VRAM и живая синхронизация прокси апскейлера.
- **[Транслятор шейдеров V2 (`docs/SHADER_TRANSLATOR_V2.ru.md`)](docs/SHADER_TRANSLATOR_V2.ru.md)** — Разделение компилятора `GCN → V2 IR → SPIR-V`, модель ресурсов `V2Ready` (Set 1 / Set 2 / BDA), семантические локации интерполянтов, унифицированный мультистадийный FS, кэш `VK_EXT_graphics_pipeline_library` (GPL) «прогрел и уничтожил» и `mmap`-индекс SPIR-V.
- **[Статус inFAMOUS: Second Son (`docs/GAMES_INFAMOUS.ru.md`)](docs/GAMES_INFAMOUS.ru.md)** — Аудит подсистем, фиксы `PA_CL_UCP_0` и D1 `PREDISPATCH`, замеры туннеля и моста, приоритетные цели оптимизации.
- **[План архитектуры Zero-CP (`docs/ZERO_CP_PLAN.md`)](docs/ZERO_CP_PLAN.md)** — Инженерный план и инварианты прямой сборки сабмитов Vulkan из хуков `libGnm`.
- **[Известные проблемы (`docs/KNOWN_ISSUES.md`)](docs/KNOWN_ISSUES.md)** — Актуальные открытые ограничения, поведение холодного сканирования шейдеров и журнал решённых проблем.
- **[Добавление игры или SDK-модуля (`docs/ADDING_A_GAME_OR_SDK.ru.md`)](docs/ADDING_A_GAME_OR_SDK.ru.md)** — Как добавлять профили игр, патчи и HLE-модули `libSce*`.
- **[Эксперименты и выводы (`docs/EXPERIMENTS_AND_LESSONS.ru.md`)](docs/EXPERIMENTS_AND_LESSONS.ru.md)** — Подтверждённые архитектурные уроки и наблюдения по производительности.
- **[Отладка (`docs/DEBUGGING.md`)](docs/DEBUGGING.md)** и **[Переменные окружения (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Логирование, диагностика падений и полный справочник `BB_*`.

---

## 1. Назначение и область ответственности

`bine-ps4` (лицензия `GPL-3.0-or-later`) объединяет всю PS4-специфичную часть прослойки трансляции `bine`. Проект построен по строгой трёхрепозиторной архитектуре с чистой границей C99 ABI:

- **`bine-sdk` (`0BSD`)** — чистые заголовочные файлы C99 ABI, отделяющие ядро от платформенных фронтендов.
- **`bine` (`LGPL-3.0-or-later`)** — платформенно-нейтральный движок Vulkan, ядро транслятора шейдеров (`bine_shader_core`), апскейлеры и хост рантайма.
- **`bine-ps4` (`GPL-3.0-or-later`)** — фронтенд PlayStation 4: исполняет гостевые x86-64 бинарники PS4 (`eboot.bin` / Orbis ELF/SELF) нативно на CPU хоста и транслирует системные вызовы PS4, команды графической библиотеки `libGnm` и шейдеры GCN в платформенно-нейтральные вызовы Vulkan ядра `bine`.

---

## 2. Основные компоненты `bine-ps4`

| Компонент | Расположение (монорепо → `bine-ps4`) | Назначение |
|---|---|---|
| **Загрузчик Orbis ELF/SELF и рантайм** | `src/` (`probe.c`, `runtime*.c`, `import_names*.inc`) + `third_party/LibAtrac9/` (`MIT`) | Загрузка `boot.bin` / модулей Orbis, разрешение NID, управление виртуальной памятью гостя, потоками, мьютексами, семафорами, VFS (`/app0`), сохранениями, геймпадом, трофеями и аудио (ATRAC9) |
| **HLE системных библиотек PS4** | `gpu/platform/` (`kernel/`, `videoout/`, `avplayer/`, `gnm/`, `interrupts.*`, `f16c_emulation.*`, `sse4a_emulation.*`) | Высокоуровневая реализация (HLE) и трансляция подсистем `libSce*`, очередей вывода изображения, видеоплеера и инструкций `f16c`/`sse4a` |
| **Собственная `libGnm` (42/42)** | `gpu/gnm_lib/` | Таблица сигнатур (`bbport_gnm_signatures.inc`, `bbport_gnm_variants.inc`) для 42 функций draw-пути `libGnm`, реестр объектов/дескрипторов (`T#`/`V#`/`S#`), трекеры тени/Ready |
| **Командный процессор PM4 и Zero-CP** | `gpu/cp/` | Декодер командных буферов AMD PM4 Type-3 (DCB/CCB), отслеживание `Gcn::Regs` и прямое исполнение планов `ZeroCp` (`zero_cp_records.*`, `zero_cp_assembler.*`) с автоматическим откатом на PM4 |
| **GCN-фронтенд транслятора (V2)** | `gpu/platforms/ps4/shader/v2/` (`decode/`, `ir/`, `mem/`, `plan/`, `spirv/`), `gpu/platforms/ps4/shader/abi_v2/`, `gpu/gcn/` | Табличный декодер GCN ISA, понижение памяти/экспортов, трассировщик SRT (`1`/`2` уровня) и `V#`/`T#`/`S#`, генератор плоских таблиц `V2Ready` и стартовый сканер GPL для ядра `bine_shader_core` |
| **Профили и патчи игр PS4** | `gpu/games/`, `games/`, `profiles/`, `patches/` | Игровые хуки памяти, фиксы частоты кадров и эффектов, XML/TOML-патчи (Bloodborne, inFAMOUS Second Son) |

---

## 3. Жизненный цикл кадра: прямой конвейер Vulkan D1 / R2 / Zero-CP

Игры PS4 записывают GPU-команды в **Draw Command Buffers (DCB)** через статически слинкованные функции `libGnm` (или инлайновую запись PM4). `bine-ps4` и `bine` исполняют кадр через прямой конвейер записи на потоках игры с автоматическим запасным путём PM4:

```mermaid
flowchart TB
    G["Гостевой поток PS4 (GXWorker / JobWorker)"] -->|"1. Хуки libGnm (4,4 нс)\nТеневые регистры R2 (GnmHleDirectState)"| REC["Рекордер спанов D1 + записи Zero-CP\n(Secondary VkCommandBuffer + 32 Б DcbNonDrawRecord)"]
    REC -->|"2. SubmitGfx"| ASM["Сборщик Zero-CP (AssembleSubmissionPlan)\n+ O(delta) MirrorSummary"]

    ASM -->|"3a. Covered() == true"| ZCP["CommandProcessor::RunZeroCpPlan\nPREDISPATCH + V2Ready::PreparePass + keep_open"]
    ASM -->|"3b. UncoveredReason != None\nили откат R2 по гэпам"| PM4["Автоматический откат на PM4\nЛенивый SubmittedCopy -> CommandProcessor::RunGraphicsImpl"]

    ZCP --> Q["Primary-очередь Vulkan и Present\n(FSR 3 / FSR 4 / FG / Оверлей)"]
    PM4 --> Q
```

### Ключевые механизмы конвейера

1. **Прямой исполнитель D1 (`BB_GAME_VK_DIRECT=1`) и прямые хуки R2 (`BB_GAME_VK_DIRECT_HOOK_DIRECT=1`):**
   - Записывает спаны вторичных буферов `VkCommandBuffer` на рабочих потоках игры (`GXWorker:#`) заранее до `SubmitGfx`, опираясь на `PublishedPipeline`, `PipeMemo`, `ResCache`, `DrawCache` и `MultiDraw` (`gpu/render/multi_draw.cpp`).
   - **R2** (`gpu/render/game_vk_hook_direct.cpp`, `BbGnmHle::GnmHleDirectState`) ведёт состояние `Gcn::Regs` и пользовательских SGPR напрямую из аргументов хуков `libGnm` без повторного обхода PM4 (`walk_to`), с автоматическим откатом через `HookDirectAutoFallbackEnabled` / `TriggerHookDirectAutoFallback` при битом заголовке пакета или доле PM4-гэпов свыше 50 %.
2. **Сборка сабмитов Zero-CP (`BB_ZERO_CP_ASSEMBLER=1` / `BB_ZERO_CP=1`):**
   - Не-draw вызовы `libGnm` формируют 32-байтные POD-записи `DcbNonDrawRecord` и `CcbHookRecord` (`gpu/cp/zero_cp_records.h`). В `SubmitGfx` сборщик `AssembleSubmissionPlan` (`gpu/cp/zero_cp_assembler.cpp`) объединяет спаны D1 и записи с отслеживанием меток `ZeroCpInFlightTracker`, пропускает копирование `SubmittedCopy` (`memcpy`) и полные сканы DCB на Stage A через O(delta) `MirrorSummary` и передаёт план напрямую в `CommandProcessor::RunZeroCpPlan`.
   - Любой сабмит с `!pending_plan->Covered()` (`UncoveredReason`: `RolloverHazard`, `RepairedBuffer`, `CondExec`, `PredicationActive`, `IndirectBuffer`, `InvalidPm4`, `QueueFull` и др.) лениво материализует `SubmittedCopy` и автоматически уходит в `CommandProcessor::RunGraphicsImpl` (`=dry_run` сверяет оба пути побитово).
3. **`PREDISPATCH`, `keep_open` и плоские таблицы `V2Ready`:**
   - Шейдеры читают дескрипторы `V#`/`T#`/`S#` и плоские user-data из 1024-байтной строки `ReadyGpuDrawRow` (`gpu/platforms/ps4/shader/abi_v2/ready_gpu_prep.h`) по 64-битному Buffer Device Address (BDA) с подготовкой `HostPrep v2` (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`).
   - `BB_GAME_VK_DIRECT_PREDISPATCH=1` (`BB_GAME_VK_DIRECT_PREDISPATCH_COMPACT=1`) запускает compute-волны подготовки до открытия render pass; `V2Ready::PreparePass` (`gpu/render/v2_ready.cpp`) синхронизирует активные таргеты, таблицу страниц BDA в Set 2, GPU хэш-таблицы `T#`/`S#` и барьеры layout/DCC; `keep_open` (`CanAppendPreRecordedSecondaries` в `gpu/render/scheduler.h`) удерживает динамический проход рендеринга открытым между соседними пачками спанов.
4. **Когерентность и память гостя:**
   - `bine-ps4` отслеживает записи в гостевую память `Onion`/`Garlic` через таблицу `trap_reasons` (1 байт на 4 КиБ), lock-free эпохи чанков `BineGpuChunkEpochSharedState` и пакетное снятие защиты `bb_gpu_pre_write_range` (`BB_LIBC_PREWRITE_TRAP=1`) в гостевых `memcpy`/`memset`/`memmove`.

---

## Состояние (декабрь 2026) и возможности

Трёхрепозиторная изоляция по C99 ABI (`bine-sdk` / `bine` / `bine-ps4`), транслятор GCN V2 (единственный в кодовой базе), предкомпилятор GPL в стиле Fossilize и прямой конвейер Vulkan D1 + R2 + Zero-CP полностью работают с автоматическим откатом на PM4 на уровне отдельных сабмитов:

### Ключевые возможности (декабрь 2026)

- **Предкомпиляция GPL в стиле Fossilize и низкий RSS на тёплом старте:** Полная предкомпиляция `VK_EXT_graphics_pipeline_library` (`BB_SHADER_PRECOMPILE_GPL=1` по умолчанию; в UI лаунчера — `shader_precompile_gpl`: `sync` / `async` / `auto` / `off`) с кэшем драйвера «прогрел и уничтожил» (`BB_GPL_FOSSILIZE_CACHE=1`), read-only `mmap` с компактным индексом смещений для `gpl_spirv_cache.bin` (`BB_GPL_SPIRV_MMAP=1`), семантическими локациями интерполянтов (`BB_V2_SEMANTIC_LOCATIONS=1`), унифицированным одно-/мультистадийным FS (`BB_V2_READY_UNIFIED_FS_MULTISTAGE=1`) и GPL для не-Ready конвейеров (`BB_GPL_NON_READY=1`). Тёплый старт загружает индекс шейдеров за ~0,4 с, удерживает ~3,5 ГБ RSS в 3D и даёт **0** компиляций в установившемся режиме.
- **Переключение пресетов апскейлера на лету:** Переключение между `FSR 4`, `FSR 3.1`, `FSR 1`, `DLSS` (на RTX) и `TAA` прямо во время игры без перезапусков, вспышек и просадок FPS.
- **Подтверждённая совместимость с лимитами NVIDIA:** Проверено с `BB_EMULATE_NV_LIMITS=turing` (Turing и новее) и `=1` (Pascal), 32-поточными подгруппами (32-lane subgroups) и ручным фоллбеком интерполяции.

| Платформа и конфигурация | Игра и сцена | Подтверждённая скорость | Холодный → тёплый старт GPL | Ключевые показатели |
|---|---|---|---|---|
| **Настольный ПК**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Нативное `2560×1080`, **LTO** | ***Bloodborne*** | **86,4–87,9 FPS**<br>(`1% low`: **65,9 FPS**) | **~0,4 с** индекс шейдеров | **93,1 % D1**; **0** компиляций шейдеров и пайплайнов в установившемся режиме; ~3,5 ГБ RSS в 3D |
| **Настольный ПК**<br>`Ryzen 7 5700X3D + RX 7800 XT`<br>Нативное `2560×1080`, **LTO** | ***inFAMOUS: Second Son***<br>(Мост, **12,3k draw**) | Чистый запуск и рендеринг | **+73 с → +26 с** (~2,8× быстрее) | Шторм компиляций `PA_CL_UCP_0` устранён через `BB_V2_DYNAMIC_USER_CLIP_PLANES=1`; чистые 8/8 кадров серии |
| **Steam Deck**<br>`1280×800`, **FSR 3**, **LTO → LTO+PGO** | ***Bloodborne*** | **40,7 FPS** (LTO) → **42,8 FPS**<br>(пик **43,0 FPS**, LTO+PGO) | Тёплый старт из кэша GPL | **91,7 мкс/draw** (**−37,4 % CPU/draw** со сборкой LTO+PGO) |
| **Steam Deck**<br>`1280×800`, **FSR 3** | ***inFAMOUS: Second Son***<br>(Мост, **12,3k draw**) | **5,2 FPS** (замер до фикса UCP) | Тёплый старт из кэша GPL | Чистая картинка и полный HUD; **0** ошибок или сбросов GPU |

**Приоритетные задачи для разработки** (подробнее в [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md) и [docs/SHADER_TRANSLATOR_V2.ru.md](docs/SHADER_TRANSLATOR_V2.ru.md)):
1. Расширить прямое исполнение D1 / Zero-CP на массовые compute-диспатчи и `DrawIndexIndirect`, а также синхронизировать обход гэпов R2 при смешанной записи PM4.
2. Снизить число отказов `plan_dynamic` и поддержать дивергентную индексацию сэмплеров `sampler:vgpr` в вершинных шейдерах через bindless-массивы Set 1 / Set 2.

---

## 4. Стыковка с `bine` через `bine-sdk`

`bine-ps4` собирается как динамическая библиотека (`libbine_ps4.so` / `bine_ps4.dll`), которая включает **только** 14 чистых C99-заголовков из `bine-sdk` (`ccb63cf`, `0BSD`), с жёстким ограничением экспортируемых символов linker-скриптами с обеих сторон:

- **`libbine_ps4.so` (`cmake/bine_ps4.map`, строго 4 экспортируемых C-символа, ноль `_Z*` символов):**
  - `BineFrontendGetModule` (`include/bine/frontend.h`, `gpu/platform/ps4_frontend_module.cpp`) — возвращает таблицу `BineFrontendModule` (память гостя, загрузка ELF/SELF, хуки кода, колбэки кадра).
  - `bine_dev_register_module`, `bine_dev_register_export`, `bine_dev_log_stub` (`include/bine/dev_module.h`, `src/runtime_dev_module.c`) — регистрация внешних HLE dev-модулей (`BB_DEV_MODULES`).
- **`libbine_core.so` (`cmake/bine_core.map` в `bine`, строго 15 экспортируемых C-символов, ноль `_Z*` символов):**
  - **4 таблицы GPU C99 ABI:** `bine_gpu_vulkan_get_api` (`include/bine/gpu_vulkan_abi.h`), `bine_gpu_resources_get_api` (`include/bine/gpu_resources_abi.h`), `bine_gpu_upscale_get_api` (`include/bine/gpu_upscale_abi.h`) и `bine_gpu_render_get_api` (`include/bine/gpu_render_abi.h`).
  - **C99 ABI ядра транслятора шейдеров:** `bine_shader_core_get_api` (`include/bine/shader_frontend_abi.h`, в паре с `BineShaderFrontendGetVtable` и `gpu/platforms/ps4/shader/v2/ps4_core_proxy.h`).
  - **Регистрация сервисов хоста:** `bine_core_host_register_guest_memory`, `bine_core_host_register_mod_host`, `bine_core_host_register_game_hints`, `bine_core_host_register_runtime_services`, `bine_core_host_ensure_standalone_core_api` (связаны с `BineGetGpuHostApi` в `gpu/shim/bine_core_api_populate.cpp`).
  - **5 функций C API VMA:** `vmaCreateBuffer`, `vmaCreateImage`, `vmaDestroyBuffer`, `vmaDestroyImage`, `vmaInvalidateAllocation` поверх `BineGpuVmaAllocator`.
- **Ноль внутренних зависимостей:** `bine-ps4` никогда не включает внутренние C++-заголовки `bine` (`LGPL-3.0-or-later`) и соблюдает бюджет `PT_TLS < 0x19000` (100 КиБ), сохраняя чистую лицензионную и бинарную границу `GPL-3.0-or-later` / `LGPL-3.0-or-later` через C99 ABI `bine-sdk` (`0BSD`).

---

## 5. Сборка

`bine-ps4` собирается через корневой `CMakeLists.txt` (или обёртку `./build.sh`).

- **Полный движок (`libbine_ps4.so` + `libbbgpu.so` + `bb-probe`):** требует `bine-sdk` и установленный префикс `BineCore` из `bine`:
  ```bash
  cmake -S . -B out/build -G Ninja \
      -DBINE_SDK_DIR=/path/to/bine-sdk \
      -DBINE_CORE_DIR=/path/to/bine-install
  cmake --build out/build
  # или: BINE_SDK_DIR=/path/to/bine-sdk BINE_CORE_DIR=/path/to/bine-install ./build.sh
  ```
- **Только библиотека фронтенда (`libbine_ps4.so`, без `BineCore`):**
  ```bash
  cmake -S . -B out/build -G Ninja \
      -DBINE_SDK_DIR=/path/to/bine-sdk \
      -DBINE_PS4_BUILD_FULL_ENGINE=OFF
  cmake --build out/build
  # или: BINE_SDK_DIR=/path/to/bine-sdk BINE_PS4_BUILD_FULL_ENGINE=OFF ./build.sh
  ```

---

## 6. Авторы, AI-ассистенты и контрибьюторы

| Участник | Роль |
|---|---|
| [@deadinside28](https://github.com/deadinside28) | Автор проекта и мейнтейнер |
| [@claude](https://github.com/claude) (`Claude Opus 5.5 / Sonnet 5.5`) | Архитектура, анализ GCN/`libGnm`, аудиты, код-ревью |
| [Gemini 4](https://github.com/apps/gemini-code-assist) (`gemini-code-assist[bot]`) | Оркестрация, оптимизации `libGnm`/CP, верификация |
| [DeepSeek](https://github.com/deepseek-ai) | Реализация и тестирование |
| [OpenAI Codex](https://github.com/apps/chatgpt-codex-connector) (`chatgpt-codex-connector[bot]`) | Реализация и инструменты |

### Контрибьюторы `bbport` и форков сообщества

В основе `bine-ps4` также лежат фиксы и исследования из PR и форков `bbport` от [@AndiMajore](https://github.com/AndiMajore), [@whp199](https://github.com/whp199), [@unTanana](https://github.com/unTanana), [@SrShadowy](https://github.com/SrShadowy), [@ayozetr](https://github.com/ayozetr), [@msisovic](https://github.com/msisovic), [@Supermedo](https://github.com/Supermedo), [@Awakenchan](https://github.com/Awakenchan), [@guutol](https://github.com/guutol), [@SaeedShow](https://github.com/SaeedShow), [@Bainianzzz](https://github.com/Bainianzzz), [@ArenaMMORPG](https://github.com/ArenaMMORPG), [@IgorWarzocha](https://github.com/IgorWarzocha), [@AyrtonSanabio](https://github.com/AyrtonSanabio), [@wheat32](https://github.com/wheat32), [@Teefpyre](https://github.com/Teefpyre), [@nick24051998](https://github.com/nick24051998), [@PabloVSouza](https://github.com/PabloVSouza), [@godlyfast](https://github.com/godlyfast), [@GoncaloLobo0](https://github.com/GoncaloLobo0), `ethan`, `Carlos Eduardo Pérez Villanueva` и `Tobias Winkler`.

Полная таблица атрибуции: [AUTHORS.md](AUTHORS.md).

---

## 7. Лицензия

`bine-ps4` распространяется под GNU General Public License, версия 3 или (по вашему выбору)
любая более поздняя (**GPL-3.0-or-later**), с дополнительными условиями по разделу 7 GPLv3 в
[ADDITIONAL_TERMS.md](ADDITIONAL_TERMS.md). Полный текст лицензии — в [LICENSE](LICENSE).

Отдельные файлы сохраняют SPDX-идентификатор в своей шапке. Файлы `GPL-2.0-or-later`
совместимы с GPLv3; файлы `MPL-2.0` остаются под MPL-2.0 и включаются в этот дистрибутив
GPL-3.0-or-later по разделу 3.3 MPL-2.0. Сторонние компоненты сохраняют свои лицензии; см.
[NOTICE](NOTICE).

---

## Сообщество

- **Discord:** https://discord.gg/hgdauHFrM

## Поддержать проект

Если вы хотите поддержать разработку `bine` и `bine-ps4`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
