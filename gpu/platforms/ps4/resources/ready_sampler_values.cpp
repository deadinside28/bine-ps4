// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the S# half of the Ready by-value registry.
#include "resources/ready_sampler_values.h"

#include <span>

#include "gnm_lib/bbport_gnm_admit_contracts.h"
#include "platform/ps4_host_bridge.h"
#include "resources/ready_value_cache.h"
#include "resources/ready_value_key.h"
#include "resources/ready_value_table.h"

namespace BbResources::ReadyValues {

namespace {
using SamplerTable = StripedValueTable<SamplerValueKey, SamplerValue, SamplerValueHash>;

SamplerTable& Table() {
    static SamplerTable table;
    return table;
}

SamplerValueKey MakeKey(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                        bool apply_scene_mip_bias) noexcept {
    SamplerValueKey key{};
    key.words = words;
    key.usage = usage;
    key.sampler_edits = sampler_edits;
    key.flags = apply_scene_mip_bias ? SamplerValueKey::ApplySceneMipBias : 0u;
    return key;
}

SamplerValue Derive(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                    bool apply_scene_mip_bias) noexcept {
    SamplerValue value{};
    const auto* r = BinePs4::Ready();
    if (r && r->match_ready_sampler_slot) {
        std::int32_t is_null = 0;
        value.matched = r->match_ready_sampler_slot(
                            words.data(), u16(usage), sampler_edits, &value.spec_key, &is_null,
                            apply_scene_mip_bias ? 1 : 0) != 0;
        value.is_null = is_null != 0;
    }
    return value;
}
} // namespace

SamplerLookup LookupSampler(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                            bool apply_scene_mip_bias) noexcept {
    const SamplerValueKey key = MakeKey(words, usage, sampler_edits, apply_scene_mip_bias);
    const bool memoize = AdmitFastPath();
    if (memoize) {
        bool memo_valid = false;
        if (const SamplerValue* remembered = RecallSamplerValue(key, memo_valid)) {
            return SamplerLookup{true, true, memo_valid, *remembered};
        }
    }
    SamplerValue value{};
    const bool found = Table().Find(key, value);
    if (!found) {
        if (apply_scene_mip_bias ||
            !BbGnmAdmitContracts::LookupPrewarmedSampler(words, usage, sampler_edits, value)) {
            value = Derive(words, usage, sampler_edits, apply_scene_mip_bias);
        }
        Table().Upsert(key, value);
    }
    const bool memo_valid = found && MemoValid(value.memo);
    if (memoize) {
        RememberSamplerValue(key, value);
    }
    return SamplerLookup{found, found, memo_valid, value};
}

bool NoteSamplerMemo(const std::array<u32, 4>& words, u32 usage, u32 sampler_edits,
                     const MemoFill& fill, bool apply_scene_mip_bias) noexcept {
    const SamplerValueKey key = MakeKey(words, usage, sampler_edits, apply_scene_mip_bias);
    const bool noted = Table().Update(key, [&](SamplerValue& value) {
        value.memo.status = fill.status;
        value.memo.table_slot = fill.table_slot;
        value.memo.required_seq = fill.required_seq;
        value.memo.image_tag = 0;
        value.memo.image_gen = 0;
        value.memo.epoch = fill.epoch;
    });
    if (noted && AdmitFastPath()) {
        RememberSamplerMemo(key, fill);
    }
    return noted;
}

u32 SamplerValueCount() noexcept {
    return Table().Size();
}

void ResetSamplerValuesForUnitTest() noexcept {
    Table().Clear();
    ForgetMemoizedValues();
}

} // namespace BbResources::ReadyValues
