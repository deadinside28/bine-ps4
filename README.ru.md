# Архитектура `bine-ps4`

> **English version:** [README.md](README.md)

## 1. Назначение и область ответственности

`bine-ps4` (лицензия `GPL-3.0-or-later`) объединяет всю PS4-специфичную часть мета-движка `bine`. Модуль исполняет гостевые x86-64 бинарники PS4 (`eboot.bin` / Orbis ELF/SELF) нативно на CPU хоста и транслирует системные вызовы PS4, команды графической библиотеки `libGnm` и шейдеры GCN в платформенно-нейтральные вызовы ядра `bine` через C ABI из `bine-sdk`.

---

## 2. Основные компоненты `bine-ps4`

| Компонент | Расположение (монорепо → `bine-ps4`) | Назначение |
|---|---|---|
| **Загрузчик Orbis ELF/SELF и рантайм** | `src/` (`probe.c`, `runtime*.c`, `import_names*.inc`) + `third_party/LibAtrac9/` (`MIT`) | Загрузка `boot.bin` / модулей Orbis, разрешение NID, управление виртуальной памятью гостя, потоками, мьютексами, семафорами, VFS (`/app0`), сохранениями, геймпадом, трофеями и аудио (ATRAC9) |
| **HLE системных библиотек PS4** | `gpu/platform/` (`kernel/`, `videoout/`, `avplayer/`, `gnm/`, `interrupts.*`, `f16c_emulation.*`, `sse4a_emulation.*`) | Высокоуровневая эмуляция подсистем `libSce*`, очередей вывода изображения, видеоплеера и инструкций `f16c`/`sse4a` |
| **Собственная `libGnm` (42/42)** | `gpu/gnm_lib/` | Таблица сигнатур (`bbport_gnm_signatures.inc`, `bbport_gnm_variants.inc`) для 42 функций draw-пути `libGnm`, реестр объектов/дескрипторов (`T#`/`V#`/`S#`), трекеры тени/Ready |
| **Командный процессор PM4** | `gpu/cp/` | Декодер командных буферов AMD PM4 Type-3 (DCB/CCB), отслеживание `Gcn::Regs`, обработка `IndirectBuffer`, `CondExec`, `EventWrite`, `DmaData` и передача в растеризатор `bine` |
| **GCN-фронтенд транслятора** | `gpu/platforms/ps4/shader/v2/{decode,mem,plan}/`, `gpu/platforms/ps4/shader/abi_v2/`, `gpu/gcn/` | Табличный декодер GCN ISA, понижение памяти/экспортов, трассировщик SRT (`1`/`2` уровня) и `V#`/`T#`/`S#`, построитель плоских таблиц `Ready` для ядра IR `bine` |
| **Профили и патчи игр PS4** | `gpu/games/`, `games/`, `profiles/`, `patches/` | Игровые хуки памяти, фиксы частоты кадров и эффектов, XML/TOML-патчи (Bloodborne, inFAMOUS Second Son) |

---

## 3. Жизненный цикл кадра: Stage A/B → D1 / Ready / HostPrep v2

Игры PS4 записывают GPU-команды в **Draw Command Buffers (DCB)** через статически слинкованные функции `libGnm` (или инлайновую запись PM4). `bine-ps4` и `bine` обрабатывают кадр через двухпутевой конвейер:

```mermaid
flowchart TB
    G["Гостевой поток PS4 (GXWorker / JobWorker)"] -->|"1. Хуки libGnm / запись PM4"| DCB["Гостевая память DCB"]
    DCB -->|"2. Рекордер D1 (WalkTo / Direct)"| SP["Запись спанов\n(Secondary VkCommandBuffer + дельта)"]
    G -->|"3. SubmitGfx (диапазон DCB)"| CP["Командный процессор PM4 (bb:GpuComm)"]

    SP -->|"4a. Быстрый путь D1 (BB: ~96-97%, inFAMOUS: ~91%)"| EXEC["TryExecuteSpan + плоские таблицы Ready\n(HostPrep v2 / ready_flat_prep.comp)"]
    CP -->|"4b. Fallback (<4% BB, ~9% inFAMOUS)"| STAB["Stage A / Stage B Inline-путь\n(декод PM4 -> запись Vulkan)"]

    EXEC --> Q["Primary-очередь Vulkan и Present\n(Апскейлер / FG / Оверлей)"]
    STAB --> Q
```

### Ключевые механизмы конвейера

1. **Прямой исполнитель D1 (`BB_GAME_VK_DIRECT=1`):**
   - Записывает спаны `SecondaryCommandBuffer` на рабочих потоках игры (`GXWorker:#`) заранее до `SubmitGfx`, используя template seeding (`PublishedPipeline::snapshot`) для восстановления меж-DCB состояния рендера.
   - Оптимизации Zero-A/B (`STATICS_EXT`, `WITNESS_EXT`, `DEPTH_ONLY_FMT`, склейка проходов `g04-62`, `C04` `DYN_DIFF`, `C01bc` `DrawCacheOpt`) поднимают долю D1 (`no_ab`) в Bloodborne с `~95,7 %` до **`96,9 %+`** (цель **`≥99 %`** для вывода горячего Stage A/B).
2. **Плоские таблицы `Ready` и `HostPrep v2`:**
   - Вместо перепривязки descriptor sets на каждый draw шейдеры читают дескрипторы `V#`/`T#`/`S#` и плоские user-data из 1024-байтной строки `ReadyGpuDrawRow` (`ready_gpu_prep.h`) по Buffer Device Address (BDA).
   - `HostPrep` заполняет строки прямо на CPU, когда все дескрипторы опубликованы; `HostPrep v2` (`BB_GAME_VK_DIRECT_HOST_PREP_V2=1`) изолирует 16-слотовые чанки на границах снэпшотов/эпох и обрабатывает `ordinal >= 8` на хосте, сокращая время GPU-шейдера `ready_flat_prep.comp` на **52 %–83 %**.
3. **Когерентность и память гостя:**
   - `bine-ps4` отслеживает записи в гостевую память `Onion`/`Garlic` через ловушки записи и эпохи чанков (`BineGuestMemoryOps`), сохраняя когерентность буферов и текстур при реинтерпретации рендер-таргетов или обновлении колец констант/вершин.

---

## Состояние (2026-11-29) и дальнейшие шаги

**Путь кадра сейчас (Bloodborne, по умолчанию `BB_V2_READY=full BB_GAME_VK_DIRECT=1`, «D1»):**
наш хук записывает draw из вызова libGnm сразу во вторичный буфер Vulkan («спан») на потоке
самой игры (libGnm по-прежнему пишет свой PM4). Поток командного процессора `bb:GpuComm` (бывшая
стадия A) всё ещё проходит весь PM4: исполняет спаны в основной буфер и всё остальное делает сам —
dispatch, CE, события, метки, ожидания, DMA, draw мимо спанов, сабмиты. На потоках игры пишется
~95 % draw; стадии B больше нет.

**Замеренный бюджет CPU, Steam Deck, эталонная сцена Bloodborne, D1 (~36,5 FPS, GPU ~1005 МГц):**

| Потоки | мс CPU на кадр | ядер |
|---|---:|---:|
| GXWorker ×5 (наши хуки и запись draw) | 50,9 | 1,7 |
| bb:GpuComm (командный процессор) | 24,6 | 0,83 |
| главный поток игры | 21,0 | 0,7 |
| GXRenderThread | 9,2 | 0,3 |
| bb:VkRecorder (сабмит) | 5,8 | 0,2 |
| остальная игра | ~12 | 0,4 |
| **всего** | **126,5** | **4,2 из 4 ядер / 8 потоков** |

Deck упирается в CPU при ~15 Вт, поэтому GPU держится на ~1000 МГц. Запись draw стоит ~24 мкс
(36,6 мс/кадр), повторный проход по PM4 вокруг неё — ~13 мс/кадр.

**Дальше: убрать поток командного процессора** — хуки libGnm сразу ведут Vulkan, PM4 только как
автоматический запасной путь и verify; суммарный CPU должен падать (перенос работы на потоки
игры на загруженном Deck ничего не даёт). Шаги: (1) довести `BB_GAME_VK_DIRECT_HOOK_DIRECT`
(покрытие хуками ≥ 99,9 %, без ухода draw со спанов); (2) записи не-draw на потоках игры со
сверкой; (3) сборщик в хуке submit вхолостую; (4) CP пропускает полностью покрытые сабмиты;
(5) удешевить запись draw и склеивать спаны; (6) PGO, замер на Deck, перенос в bbport. Каждый шаг —
за флагом `BB_*`, verify 0, просмотр кадров, A/B парами, общий для всех игр код; до релиза bine
проверяем только на Bloodborne. Подробно (англ.): [docs/ZERO_CP_PLAN.md](docs/ZERO_CP_PLAN.md).

---

## 4. Стыковка с `bine` через `bine-sdk`

`bine-ps4` собирается как динамическая библиотека (`libbine_ps4.so` / `bine_ps4.dll`), которая включает **только** C99-заголовки из `bine-sdk`:

- **Точка входа (`include/bine/frontend.h`):** экспортирует `BineFrontendGetModule`, возвращая таблицу `BineFrontendModule` (операции с памятью гостя, загрузка ELF/SELF, `install_guest_code_hook`, колбэки кадров и команд).
- **Сервисы ядра (`BineCoreApi`):** `bine` передаёт в `bine-ps4` логгер, чтение переменных окружения (`bb_env`), уведомления о трофеях, игровые подсказки (`BineGameHints`) и приёмники команд растеризатора (`ICoreCommandSink`).
- **Ноль внутренних зависимостей:** `bine-ps4` никогда не включает внутренние C++-заголовки `bine` (`LGPL-3.0-or-later`), сохраняя чистую границу `GPL-3.0-or-later` / `LGPL-3.0-or-later` через C ABI из `bine-sdk` (`0BSD`).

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

## Поддержать проект

Если вы хотите поддержать разработку `bine` и `bine-ps4`:

- **Boosty:** https://boosty.to/deadinside_28/donate
- **Lava.top:** https://app.lava.top/1588995932?tabId=donate
- **Tribute (Telegram):** https://web.tribute.tg/d/U8u
