# Добавление новой игры или версии PS4 SDK

> **English version:** [ADDING_A_GAME_OR_SDK.md](ADDING_A_GAME_OR_SDK.md)

Практическое руководство по подключению новой игры PS4 или новой сборки PS4 SDK в модуле `bine-ps4`.

---

## 1. Поиск сигнатур `libGnm` (`gnm_find.py` и `gnm_coverage.py`)

Игры PS4 статически линкуют `libGnm` внутрь `eboot.bin`. `bine-ps4` находит 42 функции draw-пути `libGnm` в рантайме по таблице маскированных байтовых паттернов (`gpu/gnm_lib/bbport_gnm_signatures.inc` и `gpu/gnm_lib/bbport_gnm_variants.inc`).

1. **Самопроверка эталонного матчера** (должно быть `42/42`):
   ```bash
   python3 tools/re/gnm_find.py --self-test
   ```
2. **Поведенческий поиск в целевом образе** (по заголовкам PM4, смещениям регистров GCN, последовательностям записи в DCB, строкам и графу вызовов):
   ```bash
   python3 tools/re/gnm_find.py --target <TITLE_ID> --needed tools/re/gnm_needed.txt --out /tmp/target_gnm.inc
   ```
   - Перед добавлением строк в `bbport_gnm_variants.inc` проверьте выборку адресов в дизассемблере.
3. **Офлайн-проверка покрытия** по поддерживаемым играм:
   ```bash
   python3 tools/re/gnm_coverage.py --needed CUSA03173 CUSA00004
   ```
   - Проверьте стартовую строку в логе: `libGnm coverage: SDK 0x..., X of 42 needed functions found (...)`.

---

## 2. Перепись пакетов «мимо `libGnm`» (inline / unhooked)

Не каждая игра пишет 100 % PM4-пакетов через out-of-line функции `libGnm` (например, inFAMOUS Second Son использует инлайновые `SET_CONTEXT_REG` и имеет неперемещаемые прологи).

- **Оценка покрытия `libGnm` и обучения реестра `T#`/`V#`:**
  - Запустите с `BB_GNM_LIB=1` и `BB_GNM_LIB_REPORT=5`, чтобы увидеть долю дескрипторов, перехваченных при создании vs изученных при первой привязке.
  - Запустите с `BB_GNM_OWN_CENSUS=1` для точного замера доли dword и пакетов DCB, записанных через `libGnm` против инлайновых вставок.
- **Оценка покрытия D1 и причин отказов:**
  - Запустите с `BB_GAME_VK_DIRECT=1 BB_GAME_VK_DIRECT_REPORT=1`, чтобы снять `no_ab %`, `Zero-AB inline breakdown` (`rec_statics`, `rec_witness`, `rec_indirect`, `exec_other`) и причины отказов `HostPrep`.

---

## 3. Создание профиля игры и HLE-заглушек

1. **Неразрешённые импорты `libSce*`:**
   - Найдите в логе строки `Unresolved import: <NID>#...`.
   - Быстро прототипируйте заглушки без пересборки ядра через `bine-sdk` (`include/bine/sdk.h`, `BINE_DECLARE_MODULE`, `BINE_EXPORT_SYSV`, `BINE_STUB_LOG`) и `BB_DEV_MODULES=/path/libfoo.so`.
2. **Профиль игры и база знаний:**
   - Специфичные хуки памяти и фиксы разместите в `gpu/games/` и `games/<game-slug>/` (`game.env`, `patches.xml`).
   - Передайте нейтральные подсказки в ядро `bine` через `BineCoreApi::set_game_hints` (динамические писатели, соотношение сторон, хэши копирующих/замещаемых шейдеров).
   - Алиасы шейдеров и семантику опишите в TOML-профиле, чтобы моды и Lua-скрипты `bine` работали единообразно.

---

## 4. Чек-лист валидации (`DIRECT=verify`, `VVL`, `turing`)

Перед принятием профиля новой игры или SDK пройдите четыре обязательные проверки:

1. **Побитовая верификация D1 и Ready:**
   ```bash
   BB_V2_READY=verify BB_GAME_VK_DIRECT=verify BB_V2_GPU_FLAT_PREP=verify
   ```
   - Требуется **`0` расхождений** в `Game VK direct verify pipeline`, `Game VK direct rejects: verify`, `Ready T#/S# index` и `flat_mismatch=0`.
2. **Vulkan Validation Layers (VVL):**
   ```bash
   BB_VK_VALIDATION=1 BB_VK_VALIDATION_SYNC=1
   ```
   - Убедитесь в отсутствии новых `VUID` и ошибок `SYNC-HAZARD`.
3. **Эмуляция NVIDIA Subgroup-32 (`turing`):**
   ```bash
   BB_EMULATE_NV_LIMITS=turing
   ```
   - Подтвердите `0` ошибок валидации SPIR-V (`subgroup_size=32` на fragment/compute) и `0` `DeviceLost` / `STUCK`.
4. **Офлайн-скан корпуса шейдеров:**
   - Прогоните захваченные/извлечённые шейдеры через `spirv_check` (`tools/spirv_check.cpp`) при `BB_SPIRV_SUBGROUP_SIZE=64` и `32`, подтвердив `0` ошибок `spirv-val`.
