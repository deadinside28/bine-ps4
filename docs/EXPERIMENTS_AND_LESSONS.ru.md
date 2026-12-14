# Инженерные эксперименты, результаты и уроки

> **English version:** [EXPERIMENTS_AND_LESSONS.md](EXPERIMENTS_AND_LESSONS.md)

В этом документе зафиксированы измеренные результаты оптимизаций в `bine` и `bine-ps4`: подтверждённые результаты (фазово-согласованные пары A/B на Steam Deck и ПК/VVL) и тупики/откаты с измеренными цифрами и первопричинами.

---

## 1. Подтверждённые оптимизации

Все замеры на Steam Deck ниже выполнены на Bloodborne (`Cathedral Ward`, `640×400 → 1280×800`, `FSR 4.1.1 Lite`, `BB_V2_READY=full`, `LTO=ON`, `15 Вт` TDP, от сети) с проверками `DIRECT=verify` (`0` расхождений) и стабильностью `2×180 с` (`0` `GPU_RESET`).

| Оптимизация и флаг | Статус (по умолч.) | Измеренный эффект |
|---|---|---|
| **HostPrep v2** (`BB_GAME_VK_DIRECT_HOST_PREP_V2`) | Эксперимент (`0`) | `cs fefebf9f` (`ready_flat_prep`): **−52 %** (`1,12–1,18 → 0,55–0,56 мс/к`; **−83 %** `3,56 → 0,60 мс/к` в `STACK_11`). `GPU work`: `27,0 → 24,5 мс` (**−9,4 %**). FPS: `36,8 → 39,9–40,0 FPS` (медианы A/B `32,60 → 39,70 FPS`, `soak 40,00 FPS`). |
| **R2.4 прямые хуки `libGnm`** (`BB_GAME_VK_DIRECT_HOOK_DIRECT`) | Эксперимент (`0`*) | В Bloodborne: **`100,00 %`** прямых draw (`0` расхождений), `TOTAL CPU` **−51,4 п.п.** (`427,5 % → 376,1 %`), **−0,45 Вт** (`14,16 → 13,71 Вт`), `hook` `27,65 → 6,66 мкс/draw`, `walk_to` `27,80 → 0,39 мкс/draw`. *Глобально оставлен `default 0` из-за поломки inFAMOUS (см. §2.8).* |
| **C01bc `DrawCache` и `ResCache`** (`BB_GAME_VK_DIRECT_DRAW_CACHE_OPT`) | Эксперимент (`0`) | Промахи `DrawCache` **−64,2 %** (`75,3 % → 91,2 %` с `tag_refresh`), `record_draw` **−2,1 мкс/draw** (`22,78–23,33 → 20,61–21,15 мкс/draw`), `path_b_lookup` **−5×**, `witness` **−8×**. |
| **C04 инкрементальный dynamic state** (`BB_GAME_VK_DIRECT_DYN_DIFF`) | Эксперимент (`0`) | `vk_calls` **−0,20…−0,25 мкс/draw** (`5,18–5,39 → 5,00–5,09 мкс/draw`), `0` новых VUID в VVL. |
| **g04-62 склейка проходов** (`TMASK_IN_PASS`, `SMASK_IN_PASS`, `OCCLUSION_BATCH`) | Эксперимент (`0`) | Разрывы `cb_smask` `720 → 0` (**−100 %**), `cb_tmask` `3 480 → 60` (**−98,3 %**), `span_flushes` `141,6 → 104,4–115,0/кадр` (**−19…−26 %**). |
| **G05 вложенные SRT (2 уровня) + V# `8..15`** (`BB_V2_READY_NESTED_SRT`) | Эксперимент (`0`) | Открыл **492** шейдера (`280` BB + `212` inFAMOUS) с `>8` слотами V#; **20 221** шейдер — **`0` ошибок `spirv-val`**; **+0,54 % FPS** (`36,80 → 37,00 FPS` на `1600 МГц`). |
| **G07 облегчённая обвязка FSR 4.1.1 Lite** (`BB_FSR4_LEAN`) | Эксперимент (`0`) | Прямой `ENCODE_TO_UI` убрал `blitImage` + 3 барьера: внешняя обвязка `0,625 → 0,382–0,417 мс` (**−36 %**), `RunScaled` `3,915 → 3,683–3,718 мс`, **+1,22 % FPS** (медиана `36,90 → 37,35 FPS`). |
| **R1 Фазы 2 и 3 (`exec_lift`)** (`BB_V2_STRUCTURED_EXEC`, `_LOOP`) | Эксперимент (`0`) | Подъём дивергентных `if`, `if-else`, раннего `Demote` и циклов; **20 221** шейдер **100 % valid** при `sg=64` и `sg=32`; исправлен баг доминирования (`49–52` BB / `96` inFAMOUS невалидных модулей → `0`). |
| **Флаги покрытия Zero-A/B** (`STATICS_EXT`, `WITNESS_EXT`, `DEPTH_ONLY_FMT`) | Эксперимент (`0`) | `rec_statics` `3 280 → 474` (**−85,5 %**), `rec_witness` `2 285 → 0` (**−100 %**), `pipe_fmt_mismatch (all_masked)` `2 173 → 0` (**−100 %**); `no_ab` **`95,7 % → 96,9 %`**. |
| **Нативный copy-шейдер (`BB_COPY_SHADER_NATIVE=1`)** | Подтверждено (`1` быстрее HLE `0`) | Нативное исполнение copy-шейдера игры на GPU (`BB_COPY_SHADER_NATIVE=1`) быстрее чтения списка копий на CPU в режиме HLE (`BB_COPY_SHADER_NATIVE=0`). |
| **`HOOK_DIRECT` `stamp_bound_mode`** | Подтверждено (`gpu/render/game_vk_recorder.cpp`) | Режим `stamp_bound_mode` (`HookDirectOn() && build.committed_hash == 0`) для indirect/хэшированных спанов починил `HOOK_DIRECT` + `WITNESS_EXT=1` на неполном покрытии (в inFAMOUS `no_ab 36,3 % → 94,0 %`). |
| **DCC для цветных RT (`BB_IMAGE_DCC_RT=1`)** | Подтверждено на inFAMOUS | Снимает лишние флаги storage/feedback-loop/mutable с цветных RT: даёт **100 % DCC (`48/48`)** на `960×540` и **`35/43`** на `1280×720` в inFAMOUS Second Son. |

### Проверка релиза (базовый срез 26.11.2026; актуальные итоги декабря 2026 см. в [ARCHITECTURE.ru.md](ARCHITECTURE.ru.md))
- **FPS на Deck:** цифры Bloodborne от 26.11.2026 и пары A/B с PGO записаны в
  [`STATUS_AND_CAPABILITIES.ru.md`](https://github.com/deadinside28/bine/blob/main/docs/STATUS_AND_CAPABILITIES.ru.md)
  репозитория `bine`.
- **ПК (`RX 7800 XT`, inFAMOUS, `NOHOOK_9`):** `0` VUID под `VK_LAYER_KHRONOS_validation`, `0`
  ошибок под `BB_EMULATE_NV_LIMITS=turing`, нагрузка `bb:GpuComm` снизилась на
  `−11,3…−12,2 п.п.` (`73,8 %–80,2 % → 62,5 %–68,0 %`).
- **Кросс-компиляция под Windows (`x86_64-w64-mingw32`):** `bb-probe.exe` собирается чисто с `0`
  Linux-зависимостей.

---

## 2. Тупики, откаты и инженерные уроки

### 2.1. Мультидрав (`MDI` + `DrawID` + перепись серий `BB_SERIES_CENSUS`)
- **Гипотеза:** синтетический микробенчмарк (`tools/bench/mdi_bench.cpp`) обещал экономию **`0,24–0,28 мкс/draw`** (`~3,3 мс/кадр` на `12 300` draw) за счёт `vkCmdDrawIndexedIndirect` и таблицы `gl_DrawID`.
- **Что произошло в реальности:**
  - На мосту inFAMOUS Second Son (`12,3–12,4 тыс.` draw/кадр) `MDI` дал **0 серий длиной ≥8** (`1 730 138` одиночных серий из `1 744 478`), обвалил долю `v2`-шейдеров с **`83 % → 14 %`** и **испортил кадр** (розовые полосы на воде, `tile 0,0815` при базе `0,039–0,059`).
  - Специальная перепись `BB_SERIES_CENSUS` показала причину:
    - В **inFAMOUS D1** **`96,5 %`** разрывов внутри одного пайплайна происходят из-за **смены базы/окна `index-buffer`** на каждом draw (`state` даёт `1,03` draw/серию, лишь `1,8 %` в сериях ≥8). Вынос окна индексов в строку (`+index`) теоретически дал бы **`87,6 %`** draw в сериях ≥8 (`13,29` draw/серию).
    - В **Bloodborne** сам пайплайн меняется каждые `~1,9` draw (верхняя граница `pipe` = `1,62` draw/серию, `5,9 %` ≥8, **`0 %` ≥32**), а push/дескрипторы/vertex-binds меняются на `83 %` пар.
- **Урок:** путь `MDI` запаркован. Без пер-draw таблиц окон индексов (и укрупнения ключа пайплайна в Bloodborne) таблицы `DrawID` сейчас не оправданы.

### 2.2. `ROWS_VRAM` (`G01b`, `BB_GAME_VK_DIRECT_ROWS_VRAM`) на UMA Steam Deck
- **Гипотеза:** перенос `me->rows` (`128 МиБ`) из `HostCached` GTT в `DeviceLocal` VRAM через `vkCmdCopyBuffer2` снимет штраф ~`1,5 мс` на чтении 6-MRT G-buffer.
- **Что произошло:** на Steam Deck (APU Van Gogh) GTT и VRAM физически находятся на одной **UMA LPDDR5**. Время 6-MRT G-buffer (`11,119 мс` vs `11,107 мс`) изменилось на **`−0,012 мс` (0 %)**, а копирование `vkCmdCopyBuffer2 + barrier` добавило **`+0,900 мс/кадр`**. Итоговый A/B: **`0 %`** (`37,20 → 36,80`, `36,50 → 36,40`, `36,90 → 37,00 FPS`).
- **Урок:** флаг оставлен `default 0` (может помочь на дискретных ПК-GPU с PCIe). Попутное удаление лишнего `memset(1024 B)` в `prep_row` подтверждено и включено по умолчанию.

### 2.3. `DCC` (`BB_VK_IMAGE_FORMAT_LIST` + `BB_VK_RT_NO_STORAGE`)
- **Гипотеза:** добавление `VkImageFormatListCreateInfo` (`G02`) и снятие `VK_IMAGE_USAGE_STORAGE_BIT` с цветных рендер-таргетов (`G02b`) включат Delta Color Compression (DCC) в RADV для 6-MRT G-buffer.
- **Что произошло:**
  - `RADV_DEBUG=nodcc` против базы подтвердил, что DCC выключен (`15,30` vs `15,23 Гтакт` на 6-MRT).
  - `BB_VK_IMAGE_FORMAT_LIST=1` отдельно: `−0,035 мс` на 6-MRT (`−0,28 %` FPS, в шуме).
  - `BB_VK_RT_NO_STORAGE=1` отдельно: `−0,009 мс` на 6-MRT (`10,996 → 10,987 мс`).
  - **Комбо (`G02 + G02b`) против `RADV_DEBUG=nodcc`:** **`11,054 мс` vs `11,055 мс` (`−0,001 мс`)**.
- **Урок:** эксперимент остановлен на Шаге 1 по критерию `< 0,3 мс`. На Van Gogh (`has_image_load_dcc_bug=1`) оставшиеся флаги `eAttachmentFeedbackLoopEXT`, `eExtendedUsage` и 4-форматный `eMutableFormat` не дают RADV включить DCC — либо 6-MRT при `640×400` упирается в ALU/ROP, а не в память.
- **Проверка E1 (`1024×640` DCC `25,70` против `nodcc 28,65 FPS`):** даже при включении DCC на повышенном разрешении (`1024×640`) в Bloodborne сжатие **ухудшило** производительность (`25,70 FPS` с DCC против `28,65 FPS` с `RADV_DEBUG=nodcc`). На 6-MRT G-buffer Bloodborne накладные расходы метаданных/декомпрессии DCC перевешивают экономию ПСП, поэтому DCC на G-buffer Bloodborne не нужен (тогда как `BB_IMAGE_DCC_RT=1` помогает inFAMOUS Second Son на `960×540` / `1280×720`).

### 2.4. Выборочный `Wave32` на RDNA2 Steam Deck
- **Что произошло:** даже после того как `BB_V2_AUTO_WAVE32_SELECTIVE=1` отсеял 2 640 дешёвых фрагментных шейдеров (оставив в `Wave32` только тяжёлые 6-MRT и дивергентные PS), `Wave32` на RDNA2 Steam Deck (`1600 МГц`) остался на **`−1,36 %`** медленнее (`36,80 → 36,30 FPS`, лучше неселективных `−4,1 %`).
- **Урок:** на RDNA2 оставлен `default 0`; путь `Wave32` сохраняется для NVIDIA (`subgroup_size=32`).

### 2.5. Агрессивные `compute-barriers` (`PRECISE` + `RUN_MERGE`)
- **Что произошло:** флаги `BB_COMPUTE_BARRIER_PRECISE` (диапазоны для страничных привязок) и `BB_COMPUTE_RUN_MERGE` (пропуск WAW/WAR внутри серий одной программы) были **откачены**, в коде оставлена только диагностика `BB_COMPUTE_BARRIER_STATS`.
  - На целевой сцене inFAMOUS **`paged write/read = 0`**: `100 %` барьеров у топовых compute-шейдеров (`8a4ea184` 335/336, `cde8e3d8` 168/168) — реальные конфликты `plain write` и `plain read` (`PagedReadNeedsBarrier`) с перемешанными draw и другими программами.
  - Оба ПК-прогона с поведенческими флагами закончились `STUCK pass render pass` → **`ErrorDeviceLost` (`2/2` против `0/2` на базе)**.
- **Урок:** нельзя снимать compute-барьеры без доказанной независимости от соседних команд; диагностика должна предшествовать оптимизации.

### 2.6. `6.3 RANGE_SKIP` (`BB_GAME_VK_DIRECT_RANGE_SKIP`) в одиночку
- **Что произошло:** `SubmitSpanList` и захват преамбулы полностью убрали `try_take_span` (`37,56–39,55 мс → 0,00 мс` за 5 с), но `FastPackets` снизился лишь на **`−9,5 %`** (`86,3 → 82,0–84,4 мс` за 5 с, всего `~0,48 мс/кадр`), так как доминируют пакеты `kPassRanges` (`CB_COLOR*`, `DB_Z_INFO`, `CB_TARGET_MASK`). Выигрыша по FPS нет (`35,70 → 34,75–34,95 FPS`), флаг оставлен `default 0`.

### 2.7. Optical Flow в Frame Generation (`BB_FG_OPTICAL_FLOW`)
- **Что произошло:** FSR 3.1 Optical Flow забирал до **`~44 %`** бюджета FG (`~0,39 мс/кадр` на ПК 720p→1080p), плохо справляясь с частицами и HUD.
- **Урок:** отключён через `BB_FG_OPTICAL_FLOW=0` без деградации картинки; дальнейшее развитие FG строится на векторах движения частиц/прозрачных и HUD-less выводе.

### 2.8. Урок `HOOK_DIRECT` в inFAMOUS Second Son
- **Что произошло:** если в Bloodborne `BB_GAME_VK_DIRECT_HOOK_DIRECT=1` дал `100,00 %` прямых draw и `−51,4 п.п.` CPU, то в inFAMOUS он обвалил `no_ab` с **`91,3 % → 12,9 %`** (`863 560` `rejects.state`) и FPS с **`17,1 → 2,9 FPS`**.
- **Причина:** `HookDirectVerify` выявил **`77,45 %` зазора по байтам** (`22,55 %` покрытия, `142–175` несовпадений). inFAMOUS не вызывает перехватываемые пути `OnGnmDraw`; при `WithHookDirectOn` сдвигался `walk_cursor`, тогда как `OnGnmCmd` выходил сразу, что рассинхронизировало `stream.shadow`.
- **Урок:** `HOOK_DIRECT` остаётся `default 0`, пока не будет реализован единый безопасный fallback для путей без `OnGnmDraw`.
