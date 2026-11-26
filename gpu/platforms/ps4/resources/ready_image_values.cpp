// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the T# half of the Ready by-value registry.
#include "resources/ready_image_values.h"

#include <span>

#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "platform/ps4_host_bridge.h"
#include "resources/ready_value_cache.h"
#include "resources/ready_value_key.h"
#include "resources/ready_value_table.h"

namespace BbResources::ReadyValues {

namespace {
using ImageTable = StripedValueTable<ImageValueKey, ImageValue, ImageValueHash>;

ImageTable& Table() {
    static ImageTable table;
    return table;
}

ImageValueKey MakeKey(const std::array<u32, 8>& words, u32 usage, bool force_degamma) noexcept {
    ImageValueKey key{};
    key.words = words;
    key.usage = usage;
    key.flags = force_degamma ? ImageValueKey::ForceDegamma : 0u;
    return key;
}

ImageValue Derive(const std::array<u32, 8>& words, u32 usage, bool force_degamma) noexcept {
    ImageValue value{};
    const auto* r = BinePs4::Ready();
    if (r && r->match_ready_image_slot) {
        std::int32_t is_null = 0;
        value.matched = r->match_ready_image_slot(
                            words.data(), u16(usage), force_degamma ? 1 : 0, &value.spec_key,
                            &value.bindless_kind, &is_null, nullptr, 0) != 0;
        value.is_null = is_null != 0;
    }
    return value;
}
} // namespace

ImageLookup LookupImage(const std::array<u32, 8>& words, u32 usage, bool force_degamma) noexcept {
    const ImageValueKey key = MakeKey(words, usage, force_degamma);
    const bool memoize = AdmitFastPath();
    if (memoize) {
        bool memo_valid = false;
        if (const ImageValue* remembered = RecallImageValue(key, memo_valid)) {
            return ImageLookup{true, true, memo_valid, *remembered};
        }
    }
    ImageValue value{};
    const bool found = Table().Find(key, value);
    if (!found) {
        if (!BbGnmAdmitContracts::LookupPrewarmedImage(words, usage, force_degamma, value)) {
            value = Derive(words, usage, force_degamma);
        }
        Table().Upsert(key, value);
    }
    const bool memo_valid = found && MemoValid(value.memo);
    if (memoize) {
        RememberImageValue(key, value);
    }
    return ImageLookup{found, found, memo_valid, value};
}

bool NoteImageMemo(const std::array<u32, 8>& words, u32 usage, bool force_degamma,
                   const MemoFill& fill) noexcept {
    const ImageValueKey key = MakeKey(words, usage, force_degamma);
    const bool noted = Table().Update(key, [&](ImageValue& value) {
        value.memo.status = fill.status;
        value.memo.table_slot = fill.table_slot;
        value.memo.required_seq = fill.required_seq;
        value.memo.image_tag = fill.image_tag;
        value.memo.image_gen = fill.image_gen;
        value.memo.epoch = fill.epoch;
    });
    // Only a memo the table accepted is remembered: a key the table lost (a failed growth, a
    // reset) must keep re-asking, exactly as the table-only path does.
    if (noted && AdmitFastPath()) {
        RememberImageMemo(key, fill);
    }
    return noted;
}

u32 ImageValueCount() noexcept {
    return Table().Size();
}

void ResetImageValuesForUnitTest() noexcept {
    Table().Clear();
    ForgetMemoizedValues();
}

} // namespace BbResources::ReadyValues
