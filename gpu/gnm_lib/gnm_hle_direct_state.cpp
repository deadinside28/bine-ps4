// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "gnm_lib/gnm_hle_direct_state.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

#include "shim/bb_env.h"

namespace BbGnmHle {
namespace {

constexpr u32 kTableWays = 4u;
constexpr u32 kTableSets = 16u;
constexpr u32 kTableSlots = kTableSets * kTableWays; // 64 tracked DCBs on the heap (0 B in PT_TLS)

struct DcbHeaderSnapshot {
    u64 beginptr = 0;
    u64 endptr = 0;
    u64 cmdptr = 0;
    bool valid = false;
};

[[nodiscard]] inline DcbHeaderSnapshot ReadDcbHeader(u64 dcb_ptr) noexcept {
    DcbHeaderSnapshot out{};
    if (dcb_ptr == 0u || (dcb_ptr & 0x7u) != 0u) {
        return out;
    }
    std::memcpy(&out.beginptr, reinterpret_cast<const void*>(dcb_ptr + 0x00u), sizeof(u64));
    std::memcpy(&out.endptr, reinterpret_cast<const void*>(dcb_ptr + 0x08u), sizeof(u64));
    std::memcpy(&out.cmdptr, reinterpret_cast<const void*>(dcb_ptr + 0x10u), sizeof(u64));
    out.valid = (out.cmdptr != 0u) && ((out.cmdptr & 0x3u) == 0u);
    return out;
}

[[nodiscard]] constexpr u32 HashDcbSet(u64 dcb_ptr) noexcept {
    u64 x = dcb_ptr >> 3;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return static_cast<u32>(x) & (kTableSets - 1u);
}

[[nodiscard]] constexpr u32 StageUserDataBase(u32 stage) noexcept {
    if (stage == 0u) {
        return 0x2E40u; // COMPUTE_USER_DATA_0..15
    }
    if (stage <= 6u) {
        return 0x2C0Cu + (stage - 1u) * 0x40u;
    }
    return 0u;
}

[[nodiscard]] constexpr u32 StageProgramBase(u32 stage) noexcept {
    if (stage == 0u) {
        return 0x2E0Cu; // COMPUTE_PGM_LO/HI
    }
    if (stage <= 6u) {
        return 0x2C08u + (stage - 1u) * 0x40u;
    }
    return 0u;
}

[[nodiscard]] constexpr bool IsTargetHintWord(u32 word) noexcept {
    if (word == 0xA010u) {
        return true;
    }
    if (word >= 0xA318u && word < 0xA390u) {
        const u32 offset = word - 0xA318u;
        return (offset % 15u) == 0u || (offset % 15u) == 7u;
    }
    return false;
}

struct alignas(64) DirectStateSlot {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::atomic<u64> key_dcb{0};
    std::atomic<u64> last_use{0};
    GnmHleDirectState state{};
};

struct DirectStateTable {
    std::array<DirectStateSlot, kTableSlots> slots{};
    std::atomic<u64> use_clock{0};
};

std::atomic<int> g_enabled_override{-1};
std::atomic<int> g_reg_runs_override{-1};
std::atomic<DirectStateTable*> g_table{nullptr};

std::atomic<u64> g_hle_draws_zero_pm4{0};
std::atomic<u64> g_hle_draws_partial_pm4{0};
std::atomic<u64> g_hle_draws_full_pm4{0};
std::atomic<u64> g_hle_pm4_dwords_skipped{0};

[[nodiscard]] DirectStateTable* GetOrCreateTable() noexcept {
    DirectStateTable* tbl = g_table.load(std::memory_order_acquire);
    if (tbl != nullptr) [[likely]] {
        return tbl;
    }
    auto* fresh = new DirectStateTable{};
    DirectStateTable* expected = nullptr;
    if (g_table.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
        return fresh;
    }
    delete fresh;
    return expected;
}

class ScopedSlotLock {
public:
    ScopedSlotLock() noexcept = default;
    explicit ScopedSlotLock(DirectStateSlot* slot) noexcept : slot_(slot) {}
    ScopedSlotLock(ScopedSlotLock&& other) noexcept : slot_(other.slot_) { other.slot_ = nullptr; }
    ScopedSlotLock& operator=(ScopedSlotLock&& other) noexcept {
        if (this != &other) {
            Release();
            slot_ = other.slot_;
            other.slot_ = nullptr;
        }
        return *this;
    }
    ScopedSlotLock(const ScopedSlotLock&) = delete;
    ScopedSlotLock& operator=(const ScopedSlotLock&) = delete;
    ~ScopedSlotLock() noexcept { Release(); }

    [[nodiscard]] DirectStateSlot* Get() const noexcept { return slot_; }
    explicit operator bool() const noexcept { return slot_ != nullptr; }

private:
    void Release() noexcept {
        if (slot_ != nullptr) {
            slot_->busy.clear(std::memory_order_release);
            slot_ = nullptr;
        }
    }
    DirectStateSlot* slot_ = nullptr;
};

[[nodiscard]] ScopedSlotLock FindLockedSlot(DirectStateTable& tbl, u64 dcb_ptr) noexcept {
    const u32 base = HashDcbSet(dcb_ptr) * kTableWays;
    for (u32 w = 0; w < kTableWays; ++w) {
        DirectStateSlot& s = tbl.slots[base + w];
        if (s.key_dcb.load(std::memory_order_acquire) != dcb_ptr) {
            continue;
        }
        if (s.busy.test_and_set(std::memory_order_acquire)) {
            return {};
        }
        if (s.key_dcb.load(std::memory_order_relaxed) == dcb_ptr && s.state.dcb_ptr == dcb_ptr) {
            const u64 stamp = tbl.use_clock.fetch_add(1u, std::memory_order_relaxed) + 1u;
            s.last_use.store(stamp, std::memory_order_relaxed);
            return ScopedSlotLock{&s};
        }
        s.busy.clear(std::memory_order_release);
    }
    return {};
}

[[nodiscard]] ScopedSlotLock AcquireOrCreateLockedSlot(DirectStateTable& tbl,
                                                       u64 dcb_ptr) noexcept {
    if (ScopedSlotLock hit = FindLockedSlot(tbl, dcb_ptr)) [[likely]] {
        return hit;
    }
    const u32 base = HashDcbSet(dcb_ptr) * kTableWays;
    DirectStateSlot* victim = nullptr;
    u64 oldest_stamp = ~u64{0};
    for (u32 w = 0; w < kTableWays; ++w) {
        DirectStateSlot& s = tbl.slots[base + w];
        const u64 cur_key = s.key_dcb.load(std::memory_order_acquire);
        if (cur_key == 0u) {
            if (!s.busy.test_and_set(std::memory_order_acquire)) {
                if (s.key_dcb.load(std::memory_order_relaxed) == 0u) {
                    s.state = GnmHleDirectState{};
                    s.state.dcb_ptr = dcb_ptr;
                    const u64 stamp = tbl.use_clock.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    s.last_use.store(stamp, std::memory_order_relaxed);
                    s.key_dcb.store(dcb_ptr, std::memory_order_release);
                    return ScopedSlotLock{&s};
                }
                s.busy.clear(std::memory_order_release);
            }
        }
        const u64 lu = s.last_use.load(std::memory_order_relaxed);
        if (lu < oldest_stamp) {
            oldest_stamp = lu;
            victim = &s;
        }
    }
    if (victim != nullptr && !victim->busy.test_and_set(std::memory_order_acquire)) {
        victim->state.ClearWrites();
        victim->state.dcb_ptr = dcb_ptr;
        victim->state.dcb_base = 0u;
        victim->state.raw_prefix_begin = 0u;
        victim->state.raw_prefix_end = 0u;
        victim->state.seg_begin_cmdptr = 0u;
        victim->state.hle_synced_cmdptr = 0u;
        ++victim->state.seq;
        victim->state.hle_valid = true;
        const u64 stamp = tbl.use_clock.fetch_add(1u, std::memory_order_relaxed) + 1u;
        victim->last_use.store(stamp, std::memory_order_relaxed);
        victim->key_dcb.store(dcb_ptr, std::memory_order_release);
        return ScopedSlotLock{victim};
    }
    return {};
}

[[nodiscard]] constexpr bool IsCsShWord(u32 reg_offset) noexcept {
    return reg_offset >= 0x2E00u && reg_offset < 0x2E80u;
}

inline u32 AppendRunValues(GnmHleDirectState& st, const u32* values, u32 count) noexcept {
    if (st.overflow_values.empty() &&
        st.inline_val_count + count <= GnmHleDirectState::kInlineWrites) [[likely]] {
        const u32 offset = st.inline_val_count;
        std::memcpy(st.inline_storage.runs.inline_values.data() + offset, values,
                    count * sizeof(u32));
        st.inline_val_count = offset + count;
        return offset;
    }
    if (st.overflow_values.empty() && st.inline_val_count != 0u) {
        st.overflow_values.assign(st.inline_storage.runs.inline_values.begin(),
                                  st.inline_storage.runs.inline_values.begin() +
                                      st.inline_val_count);
    }
    const u32 offset = static_cast<u32>(st.overflow_values.size());
    st.overflow_values.insert(st.overflow_values.end(), values, values + count);
    return offset;
}

inline void AppendRunEntry(GnmHleDirectState& st, RegRun run) noexcept {
    if (st.overflow_runs.empty() && st.inline_run_count < GnmHleDirectState::kInlineRuns) [[likely]] {
        st.inline_storage.runs.inline_runs[st.inline_run_count++] = run;
        return;
    }
    if (st.overflow_runs.empty() && st.inline_run_count != 0u) {
        st.overflow_runs.assign(st.inline_storage.runs.inline_runs.begin(),
                                st.inline_storage.runs.inline_runs.begin() + st.inline_run_count);
    }
    st.overflow_runs.push_back(run);
}

[[nodiscard]] inline RegRun* TailRun(GnmHleDirectState& st) noexcept {
    if (!st.overflow_runs.empty()) {
        return &st.overflow_runs.back();
    }
    if (st.inline_run_count != 0u) {
        return &st.inline_storage.runs.inline_runs[st.inline_run_count - 1u];
    }
    return nullptr;
}

inline void AppendWrite(GnmHleDirectState& st, u16 reg_offset, u32 value) noexcept {
    if (reg_offset < RegOp::kLimitPm4Word && IsTargetHintWord(reg_offset)) {
        st.reg_delta.has_target_hint_reg = true;
    }
    if (GnmHleRegRunsEnabled()) [[likely]] {
        RegRun* tail = TailRun(st);
        if (tail != nullptr && reg_offset < RegOp::kLimitPm4Word &&
            tail->start_reg < RegOp::kLimitPm4Word &&
            u32(tail->start_reg) + u32(tail->count) == u32(reg_offset) &&
            tail->count < 0xFFFFu &&
            IsCsShWord(reg_offset) == IsCsShWord(tail->start_reg)) {
            (void)AppendRunValues(st, &value, 1u);
            ++tail->count;
        } else {
            const u32 offset = AppendRunValues(st, &value, 1u);
            AppendRunEntry(st, RegRun{reg_offset, 1u, offset});
        }
        return;
    }
    if (st.inline_count < GnmHleDirectState::kInlineWrites) [[likely]] {
        st.inline_storage.inline_writes[st.inline_count++] = RegWrite{reg_offset, value};
    } else {
        st.overflow_writes.push_back(RegWrite{reg_offset, value});
    }
}

inline void AppendWriteRange(GnmHleDirectState& st, u32 first_reg, const u32* values,
                             u32 count) noexcept {
    if (count == 0u) {
        return;
    }
    if (GnmHleRegRunsEnabled()) [[likely]] {
        if (first_reg <= 0xA38Fu && first_reg + count > 0xA010u) {
            for (u32 i = 0; i < count; ++i) {
                if (IsTargetHintWord(first_reg + i)) {
                    st.reg_delta.has_target_hint_reg = true;
                    break;
                }
            }
        }
        RegRun* tail = TailRun(st);
        const bool range_all_cs = first_reg >= 0x2E00u && first_reg + count <= 0x2E80u;
        const bool range_no_cs = !(first_reg < 0x2E80u && first_reg + count > 0x2E00u);
        const bool same_cs_bucket = range_all_cs || range_no_cs;
        if (same_cs_bucket && tail != nullptr && tail->start_reg < RegOp::kLimitPm4Word &&
            u32(tail->start_reg) + u32(tail->count) == first_reg &&
            u32(tail->count) + count <= 0xFFFFu &&
            IsCsShWord(first_reg) == IsCsShWord(tail->start_reg)) {
            (void)AppendRunValues(st, values, count);
            tail->count = static_cast<u16>(tail->count + count);
        } else {
            const u32 offset = AppendRunValues(st, values, count);
            AppendRunEntry(st, RegRun{static_cast<u16>(first_reg), static_cast<u16>(count), offset});
        }
        return;
    }
    for (u32 i = 0; i < count; ++i) {
        AppendWrite(st, static_cast<u16>(first_reg + i), values[i]);
    }
}

inline void RecordExtentHint(GnmHleRegDelta& d, const GnmHleExtentHint& ext) noexcept {
    for (u32 i = 0; i < d.extent_count; ++i) {
        if (d.extents[i].is_db == ext.is_db && d.extents[i].slot == ext.slot) {
            d.extents[i].raw_extent = ext.raw_extent;
            return;
        }
    }
    if (d.extent_count < d.extents.size()) {
        d.extents[d.extent_count++] = ext;
    }
}

[[nodiscard]] bool BeginPacketUpdate(GnmHleDirectState& st, const DcbHeaderSnapshot& hdr,
                                     u32 packet_bytes) noexcept {
    if (!hdr.valid || packet_bytes == 0u || (packet_bytes & 0x3u) != 0u) {
        return false;
    }
    if (hdr.endptr != 0u && (hdr.cmdptr > hdr.endptr || (hdr.endptr - hdr.cmdptr) < packet_bytes)) {
        // Chunk rollover is imminent inside guest libGnm: keep pre-rollover state intact without
        // advancing hle_synced_cmdptr past endptr.
        return false;
    }

    const bool uninit = (st.seg_begin_cmdptr == 0u && st.hle_synced_cmdptr == 0u);
    const bool chunk_changed = (hdr.beginptr != 0u && st.dcb_base != hdr.beginptr);
    const bool rewound = (!uninit && hdr.cmdptr < st.seg_begin_cmdptr);
    if (uninit || chunk_changed || rewound) {
        st.dcb_base = hdr.beginptr;
        st.ClearWrites();
        ++st.seq;
        if (hdr.beginptr != 0u && hdr.cmdptr > hdr.beginptr) {
            st.raw_prefix_begin = hdr.beginptr;
            st.raw_prefix_end = hdr.cmdptr;
        } else {
            st.raw_prefix_begin = 0u;
            st.raw_prefix_end = 0u;
        }
        st.seg_begin_cmdptr = hdr.cmdptr;
        st.hle_synced_cmdptr = hdr.cmdptr;
        st.hle_valid = true;
    }

    if (!st.hle_valid) {
        return false;
    }
    if (hdr.cmdptr == st.hle_synced_cmdptr) [[likely]] {
        return true;
    }
    if (hdr.cmdptr > st.hle_synced_cmdptr && !st.HasWrites()) {
        // Unsynced raw PM4 words preceded the first HLE setter of this segment: track the prefix
        // [prefix_start .. hdr.cmdptr) for PM4 decoding and start contiguous HLE at hdr.cmdptr.
        const u64 prefix_start =
            (st.raw_prefix_begin < st.raw_prefix_end) ? st.raw_prefix_begin : st.seg_begin_cmdptr;
        st.raw_prefix_begin = prefix_start;
        st.raw_prefix_end = hdr.cmdptr;
        st.seg_begin_cmdptr = hdr.cmdptr;
        st.hle_synced_cmdptr = hdr.cmdptr;
        return true;
    }

    // Raw PM4 words were inserted after non-empty HLE writes and before another HLE setter:
    // mark this step invalid so the caller decodes the entire segment in exact program order.
    if (st.raw_prefix_begin >= st.raw_prefix_end) {
        st.raw_prefix_begin = st.seg_begin_cmdptr;
        st.raw_prefix_end = hdr.cmdptr;
    }
    st.hle_valid = false;
    st.ClearWrites();
    ++st.seq;
    return false;
}

inline void FinishPacketUpdate(GnmHleDirectState& st, u64 cmdptr, u32 packet_bytes) noexcept {
    st.hle_synced_cmdptr = cmdptr + packet_bytes;
    st.hle_covered_dwords += (packet_bytes >> 2);
    ++st.seq;
}

inline void ApplyAllStateWrites(const GnmHleDirectState& st, CompactRegs& target_regs) noexcept {
    if (st.inline_run_count != 0u || !st.overflow_runs.empty()) {
        const RegRun* const runs = st.overflow_runs.empty()
                                       ? st.inline_storage.runs.inline_runs.data()
                                       : st.overflow_runs.data();
        const std::size_t run_count =
            st.overflow_runs.empty() ? st.inline_run_count : st.overflow_runs.size();
        const u32* const vals = st.overflow_values.empty()
                                    ? st.inline_storage.runs.inline_values.data()
                                    : st.overflow_values.data();
        for (std::size_t i = 0; i < run_count; ++i) {
            const RegRun r = runs[i];
            if (r.start_reg < RegOp::kLimitPm4Word) [[likely]] {
                for (u32 j = 0; j < r.count; ++j) {
                    target_regs.reg_array[r.start_reg + j] = vals[r.value_offset + j];
                }
            } else {
                GnmHleDirectState::ApplyRegWriteToCompactRegs(
                    target_regs, RegWrite{r.start_reg, vals[r.value_offset]});
            }
        }
        return;
    }
    const u32 n = st.inline_count;
    for (u32 i = 0; i < n; ++i) {
        GnmHleDirectState::ApplyRegWriteToCompactRegs(target_regs,
                                                      st.inline_storage.inline_writes[i]);
    }
    for (const RegWrite& w : st.overflow_writes) {
        GnmHleDirectState::ApplyRegWriteToCompactRegs(target_regs, w);
    }
}

} // namespace

std::atomic<int> g_gnm_hle_direct_regs_fast{-1};
std::atomic<int> g_gnm_hle_reg_runs_fast{-1};

bool InitGnmHleDirectRegsSlow() noexcept {
    const int ov = g_enabled_override.load(std::memory_order_relaxed);
    if (ov >= 0) [[unlikely]] {
        g_gnm_hle_direct_regs_fast.store(ov != 0 ? 1 : 0, std::memory_order_relaxed);
        return ov != 0;
    }
    static const bool enabled = bb_env_on("BB_GNM_HLE_DIRECT_REGS");
    g_gnm_hle_direct_regs_fast.store(enabled ? 1 : 0, std::memory_order_relaxed);
    return enabled;
}

void SetGnmHleDirectRegsForTest(int override_mode) noexcept {
    g_enabled_override.store(override_mode, std::memory_order_relaxed);
    g_gnm_hle_direct_regs_fast.store(override_mode < 0 ? -1 : (override_mode != 0 ? 1 : 0),
                                     std::memory_order_relaxed);
}

bool InitGnmHleRegRunsSlow() noexcept {
    const int ov = g_reg_runs_override.load(std::memory_order_relaxed);
    if (ov >= 0) [[unlikely]] {
        g_gnm_hle_reg_runs_fast.store(ov != 0 ? 1 : 0, std::memory_order_relaxed);
        return ov != 0;
    }
    static const bool enabled = []() {
        const char* raw = bb_env("BB_GNM_HLE_REG_RUNS");
        if (raw == nullptr || *raw == '\0') {
            return true;
        }
        return !(raw[0] == '0' || std::strcmp(raw, "off") == 0 || std::strcmp(raw, "false") == 0);
    }();
    g_gnm_hle_reg_runs_fast.store(enabled ? 1 : 0, std::memory_order_relaxed);
    return enabled;
}

void SetGnmHleRegRunsForTest(int override_mode) noexcept {
    g_reg_runs_override.store(override_mode, std::memory_order_relaxed);
    g_gnm_hle_reg_runs_fast.store(override_mode < 0 ? -1 : (override_mode != 0 ? 1 : 0),
                                  std::memory_order_relaxed);
}

void GnmHleDirectState::ApplyRegWriteToCompactRegs(CompactRegs& target_regs, RegWrite w) noexcept {
    if (w.reg_offset < RegOp::kLimitPm4Word) [[likely]] {
        target_regs.reg_array[w.reg_offset] = w.value;
        return;
    }
    switch (w.reg_offset) {
    case RegOp::kIndexBaseLo:
        target_regs.reg_array[0xA1FAu] = w.value;
        break;
    case RegOp::kVgtDmaBaseHiByte:
        target_regs.reg_array[0xA1F9u] =
            (target_regs.reg_array[0xA1F9u] & ~0xFFu) | (w.value & 0xFFu);
        break;
    case RegOp::kIndexType:
        target_regs.reg_array[0xA29Fu] = w.value;
        break;
    case RegOp::kNumInstances:
        target_regs.reg_array[0xC24Du] = w.value;
        break;
    case RegOp::kStreamoutFlush:
        target_regs.reg_array[0xC03Fu] |= 1u;
        break;
    default:
        break;
    }
}

void GnmHleDirectState::OnSetShaderUserData(u64 dcb_ptr, u32 stage, u32 start_slot,
                                            const u32* dwords, u32 count,
                                            u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const u32 base = StageUserDataBase(stage);
    if (base == 0u || dwords == nullptr || count == 0u || start_slot >= 16u ||
        start_slot + count > 16u) {
        return;
    }
    if (packet_bytes == 0u) {
        packet_bytes = (count == 1u) ? 12u : (count == 2u ? 16u : (4u + count) * 4u);
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWriteRange(st, base + start_slot, dwords, count);

    const u16 slot_mask =
        static_cast<u16>(((count == 16u ? 0xFFFFu : ((1u << count) - 1u)) << start_slot) & 0xFFFFu);
    if (stage == 2u) {
        st.reg_delta.dirty_groups |= HleDirtyGroup::kVsUserData;
        st.reg_delta.vs_ud_mask |= slot_mask;
        std::memcpy(&st.reg_delta.vs_ud[start_slot], dwords, count * sizeof(u32));
    } else if (stage == 1u) {
        st.reg_delta.dirty_groups |= HleDirtyGroup::kPsUserData;
        st.reg_delta.ps_ud_mask |= slot_mask;
        std::memcpy(&st.reg_delta.ps_ud[start_slot], dwords, count * sizeof(u32));
    } else if (stage == 0u) {
        st.reg_delta.dirty_groups |= HleDirtyGroup::kCsUserData;
        st.reg_delta.cs_ud_mask |= slot_mask;
        std::memcpy(&st.reg_delta.cs_ud[start_slot], dwords, count * sizeof(u32));
    } else {
        st.reg_delta.dirty_groups |= HleDirtyGroup::kAuxUserData;
    }
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetPointerInUserData(u64 dcb_ptr, u32 stage, u32 start_slot,
                                               u64 gpu_addr, u32 packet_bytes) noexcept {
    if (start_slot > 14u) {
        return;
    }
    const u32 pair[2] = {static_cast<u32>(gpu_addr), static_cast<u32>(gpu_addr >> 32)};
    OnSetShaderUserData(dcb_ptr, stage, start_slot, pair, 2u, packet_bytes);
}

void GnmHleDirectState::OnSetPsShaderUsage(u64 dcb_ptr, const u32* input_table, u32 count,
                                           u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (input_table == nullptr || count == 0u || count > 32u) {
        return;
    }
    if (packet_bytes == 0u) {
        packet_bytes = (2u + count) * 4u;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWriteRange(st, 0xA191u, input_table, count);
    st.reg_delta.dirty_groups |= HleDirtyGroup::kContextReg;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetShader(u64 dcb_ptr, u32 stage, u32 pgm_lo, u32 pgm_hi, u32 rsrc1,
                                    u32 rsrc2, u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const u32 base = StageProgramBase(stage);
    if (base == 0u || packet_bytes == 0u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    const u64 pgm_va = (static_cast<u64>(pgm_lo) | (static_cast<u64>(pgm_hi & 0xFFu) << 32)) << 8;
    if (stage == 0u) {
        AppendWrite(st, 0x2E0Cu, pgm_lo);
        AppendWrite(st, 0x2E0Du, pgm_hi);
        AppendWrite(st, 0x2E12u, rsrc1);
        AppendWrite(st, 0x2E13u, rsrc2);
        st.reg_delta.cs_pgm = pgm_va;
        st.reg_delta.dirty_groups |= HleDirtyGroup::kCsShader;
    } else {
        const u32 sh[4] = {pgm_lo, pgm_hi, rsrc1, rsrc2};
        AppendWriteRange(st, base, sh, 4u);
        if (stage == 2u) {
            st.reg_delta.vs_pgm = pgm_va;
            st.reg_delta.dirty_groups |= HleDirtyGroup::kVsShader;
        } else if (stage == 1u) {
            st.reg_delta.ps_pgm = pgm_va;
            st.reg_delta.dirty_groups |= HleDirtyGroup::kPsShader;
        } else {
            st.reg_delta.dirty_groups |= HleDirtyGroup::kAuxShader;
        }
    }
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetVsShader(u64 dcb_ptr, const u32* vs_regs, u32 modifier, bool update,
                                      u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (vs_regs == nullptr || vs_regs[1] != 0u || (modifier & 0xFCFFFC3Fu) != 0u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    const u32 rsrc1 = (modifier == 0u) ? vs_regs[2] : ((vs_regs[2] & 0xFCFFFC3Fu) | modifier);
    const u32 sh[4] = {vs_regs[0], 0u, rsrc1, vs_regs[3]};
    AppendWriteRange(st, 0x2C48u, sh, 4u);
    if (!update) {
        AppendWrite(st, 0xA207u, vs_regs[6]); // PA_CL_VS_OUT_CNTL
        AppendWrite(st, 0xA1B1u, vs_regs[4]); // SPI_VS_OUT_CONFIG
        AppendWrite(st, 0xA1C3u, vs_regs[5]); // SPI_SHADER_POS_FORMAT
        st.reg_delta.dirty_groups |= HleDirtyGroup::kContextReg;
    }
    st.reg_delta.vs_pgm = static_cast<u64>(vs_regs[0]) << 8;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kVsShader;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetPsShader(u64 dcb_ptr, const u32* ps_regs, bool update, bool sdk350,
                                      u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (ps_regs != nullptr && ps_regs[1] != 0u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    if (ps_regs == nullptr) {
        const u32 zeros[2] = {0u, 0u};
        AppendWriteRange(st, 0x2C08u, zeros, 2u);
        if (!update) {
            AppendWrite(st, 0xA203u, 0u); // DB_SHADER_CONTROL
            st.reg_delta.dirty_groups |= HleDirtyGroup::kContextReg;
        }
        if (sdk350) {
            AppendWrite(st, 0xA08Fu, 0xFu); // CB_SHADER_MASK
            st.reg_delta.dirty_groups |= HleDirtyGroup::kContextReg;
        }
        st.reg_delta.ps_pgm = 0u;
    } else {
        const u32 sh[4] = {ps_regs[0], 0u, ps_regs[2], ps_regs[3]};
        AppendWriteRange(st, 0x2C08u, sh, 4u);
        if (!update) {
            AppendWriteRange(st, 0xA1C4u, &ps_regs[4], 2u); // SPI_SHADER_Z/COL_FORMAT
            AppendWriteRange(st, 0xA1B3u, &ps_regs[6], 2u); // SPI_PS_INPUT_ENA/ADDR
            AppendWrite(st, 0xA1B6u, ps_regs[8]);           // SPI_PS_IN_CONTROL
            AppendWrite(st, 0xA1B8u, ps_regs[9]);           // SPI_BARYC_CNTL
            AppendWrite(st, 0xA203u, ps_regs[10]);          // DB_SHADER_CONTROL
            AppendWrite(st, 0xA08Fu, ps_regs[11]);          // CB_SHADER_MASK
            st.reg_delta.dirty_groups |= HleDirtyGroup::kContextReg;
        }
        st.reg_delta.ps_pgm = static_cast<u64>(ps_regs[0]) << 8;
    }
    st.reg_delta.dirty_groups |= HleDirtyGroup::kPsShader;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetCsShader(u64 dcb_ptr, const u32* cs_regs, u32 modifier,
                                      u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (cs_regs == nullptr || cs_regs[1] != 0u || (modifier & 0xFFFFFC3Fu) != 0u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    const u32 rsrc1 = (modifier == 0u) ? cs_regs[2] : ((cs_regs[2] & 0xFFFFFC3Fu) | modifier);
    const u32 pgm[2] = {cs_regs[0], 0u};
    const u32 rsrc[2] = {rsrc1, cs_regs[3]};
    AppendWriteRange(st, 0x2E0Cu, pgm, 2u);
    AppendWriteRange(st, 0x2E12u, rsrc, 2u);
    AppendWriteRange(st, 0x2E07u, &cs_regs[4], 3u);
    st.reg_delta.cs_pgm = static_cast<u64>(cs_regs[0]) << 8;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kCsShader;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetEsShader(u64 dcb_ptr, const u32* es_regs, u32 modifier,
                                      u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (es_regs == nullptr || es_regs[1] != 0u || (modifier & 0xFCFFFC3Fu) != 0u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    const u32 rsrc1 = (modifier == 0u) ? es_regs[2] : ((es_regs[2] & 0xFCFFFC3Fu) | modifier);
    const u32 sh[4] = {es_regs[0], 0u, rsrc1, es_regs[3]};
    AppendWriteRange(st, 0x2CC8u, sh, 4u);
    st.reg_delta.dirty_groups |= HleDirtyGroup::kAuxShader;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetLsShader(u64 dcb_ptr, const u32* ls_regs, u32 modifier,
                                      u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (ls_regs == nullptr || ls_regs[1] != 0u) {
        return;
    }
    const u32 allowed = (modifier & 0xFFFFFC3Fu) == 0u ? 0xFFFFFC3Fu : 0xFCFFFC3Fu;
    if ((modifier & allowed) != 0u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    const u32 rsrc1 = (modifier == 0u) ? ls_regs[2] : ((ls_regs[2] & allowed) | modifier);
    const u32 sh[4] = {ls_regs[0], 0u, rsrc1, ls_regs[3]};
    AppendWriteRange(st, 0x2D48u, sh, 4u);
    st.reg_delta.dirty_groups |= HleDirtyGroup::kAuxShader;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetPrimitiveType(u64 dcb_ptr, u32 prim_type, u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    const u32 masked = prim_type & 0x3Fu;
    AppendWrite(st, 0xC242u, masked);
    st.reg_delta.vgt_primitive_type = masked;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kPrimType;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetIndexSize(u64 dcb_ptr, u32 index_size, u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWrite(st, RegOp::kIndexType, index_size);
    st.reg_delta.index_type = index_size;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kIndexType;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetIndexBuffer(u64 dcb_ptr, u64 index_addr, u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWrite(st, RegOp::kIndexBaseLo, static_cast<u32>(index_addr));
    AppendWrite(st, RegOp::kVgtDmaBaseHiByte, static_cast<u32>(index_addr >> 32) & 0xFFu);
    st.reg_delta.index_base = index_addr & 0xFFFFFFFFFFull;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kIndexBase;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetNumInstances(u64 dcb_ptr, u32 count, u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWrite(st, RegOp::kNumInstances, count);
    st.reg_delta.num_instances = count == 0u ? 1u : count;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kNumInstances;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetViewport(u64 dcb_ptr, u32 vp_id, u32 dmin_bits, u32 dmax_bits,
                                      const u32* scale, const u32* offset,
                                      u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (vp_id >= 16u || scale == nullptr || offset == nullptr) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    const u32 z[2] = {dmin_bits, dmax_bits};
    const u32 xform[6] = {scale[0], offset[0], scale[1], offset[1], scale[2], offset[2]};
    AppendWriteRange(st, 0xA0B4u + vp_id * 2u, z, 2u);
    AppendWriteRange(st, 0xA10Fu + vp_id * 6u, xform, 6u);
    if (vp_id == 0u) {
        st.reg_delta.viewport0 = {dmin_bits, dmax_bits, xform[0], xform[1],
                                  xform[2],  xform[3],  xform[4], xform[5]};
        st.reg_delta.viewport0_dirty = true;
    }
    st.reg_delta.dirty_groups |= HleDirtyGroup::kViewport;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetScreenScissor(u64 dcb_ptr, s32 left, s32 top, s32 right, s32 bottom,
                                           u32 packet_bytes) noexcept {
    const u32 tl = (static_cast<u32>(left) & 0xFFFFu) | ((static_cast<u32>(top) & 0xFFFFu) << 16);
    const u32 br =
        (static_cast<u32>(right) & 0xFFFFu) | ((static_cast<u32>(bottom) & 0xFFFFu) << 16);
    OnSetScreenScissorPacked(dcb_ptr, tl, br, packet_bytes);
}

void GnmHleDirectState::OnSetScreenScissorPacked(u64 dcb_ptr, u32 tl, u32 br,
                                                 u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWrite(st, 0xA00Cu, tl);
    AppendWrite(st, 0xA00Du, br);
    st.reg_delta.scissor_tl = tl;
    st.reg_delta.scissor_br = br;
    st.reg_delta.scissor_dirty = true;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kScissor;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetRenderTarget(u64 dcb_ptr, u32 slot, const u32* target, u32 sdk,
                                          u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (slot >= 8u) {
        return;
    }
    u32 kBytes = packet_bytes;
    if (kBytes == 0u) {
        if (target == nullptr) {
            kBytes = 12u;
        } else if (sdk != 0u && sdk < 0x04000000u) {
            kBytes = (target[0] == 0u) ? 12u : 60u;
        } else {
            return;
        }
    }
    if (kBytes != 12u && kBytes != 60u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, kBytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    constexpr u32 kColorBase = 0xA318u;
    constexpr u32 kColorStride = 15u;
    if (kBytes == 12u) {
        AppendWrite(st, static_cast<u16>(kColorBase + slot * kColorStride + 4u), 0u);
        st.reg_delta.cb_bases[slot] = 0u;
        RecordExtentHint(st.reg_delta, GnmHleExtentHint{
                                           .slot = static_cast<u8>(slot),
                                           .is_db = 0u,
                                           .reserved = 0u,
                                           .raw_extent = 0u,
                                       });
    } else {
        AppendWriteRange(st, kColorBase + slot * kColorStride, target, 11u);
        st.reg_delta.cb_bases[slot] = static_cast<u64>(target[0]) << 8;
        st.reg_delta.has_target_hint_reg = true;
        RecordExtentHint(st.reg_delta, GnmHleExtentHint{
                                           .slot = static_cast<u8>(slot),
                                           .is_db = 0u,
                                           .reserved = 0u,
                                           .raw_extent = target[6],
                                       });
    }
    st.reg_delta.cb_dirty_mask |= static_cast<u8>(1u << slot);
    st.reg_delta.dirty_groups |= HleDirtyGroup::kColorTarget;
    FinishPacketUpdate(st, hdr.cmdptr, kBytes);
}

void GnmHleDirectState::OnSetDepthRenderTarget(u64 dcb_ptr, const u32* target,
                                               u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const bool present =
        target != nullptr && (target[3] != 0u || ((target[6] >> 11) & 0x7FFu) != 0u);
    const u32 kBytes = packet_bytes != 0u ? packet_bytes : (present ? 96u : 24u);
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, kBytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    if (!present) {
        const u32 zeros[2] = {0u, 0u};
        AppendWriteRange(st, 0xA010u, zeros, 2u);
        st.reg_delta.db_base = 0u;
        RecordExtentHint(st.reg_delta,
                         GnmHleExtentHint{
                             .slot = 0u,
                             .is_db = 1u,
                             .reserved = 0u,
                             .raw_extent = 0u,
                         });
    } else {
        AppendWriteRange(st, 0xA010u, target, 8u);
        AppendWrite(st, 0xA00Fu, target[11]);
        AppendWrite(st, 0xA002u, target[8]);
        AppendWrite(st, 0xA005u, target[9]);
        AppendWrite(st, 0xA2AFu, target[10]);
        st.reg_delta.db_base = static_cast<u64>(target[2]) << 8;
        st.reg_delta.has_target_hint_reg = true;
        RecordExtentHint(st.reg_delta,
                         GnmHleExtentHint{
                             .slot = 0u,
                             .is_db = 1u,
                             .reserved = 0u,
                             .raw_extent = ExtractDepthRenderTargetExtent(target),
                         });
    }
    st.reg_delta.db_dirty = true;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kDepthTarget;
    FinishPacketUpdate(st, hdr.cmdptr, kBytes);
}

void GnmHleDirectState::OnSetContextReg(u64 dcb_ptr, u32 reg_offset, u32 value,
                                        u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (reg_offset >= RegOp::kLimitPm4Word) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWrite(st, static_cast<u16>(reg_offset), value);
    st.reg_delta.dirty_groups |= HleDirtyGroup::kContextReg;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetContextRegPair(u64 dcb_ptr, u32 first_reg_offset, u32 v0, u32 v1,
                                            u32 packet_bytes) noexcept {
    const u32 vals[2] = {v0, v1};
    OnSetContextRegRange(dcb_ptr, first_reg_offset, vals, 2u, packet_bytes);
}

void GnmHleDirectState::OnSetContextRegRange(u64 dcb_ptr, u32 first_reg_offset, const u32* values,
                                             u32 count, u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (values == nullptr || count == 0u || first_reg_offset >= RegOp::kLimitPm4Word ||
        count > RegOp::kLimitPm4Word - first_reg_offset) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    AppendWriteRange(st, first_reg_offset, values, count);
    st.reg_delta.dirty_groups |= HleDirtyGroup::kContextReg;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnSetPredication(u64 dcb_ptr, u32 pred_op, u32 packet_bytes) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    st.reg_delta.predicated = (pred_op != 0u);
    st.reg_delta.has_predication = true;
    st.reg_delta.dirty_groups |= HleDirtyGroup::kPredication;
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::OnAdvanceNoReg(u64 dcb_ptr, u32 packet_bytes,
                                       bool is_strmout_flush) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (packet_bytes == 0u) {
        return;
    }
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk || !BeginPacketUpdate(lk.Get()->state, hdr, packet_bytes)) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    if (is_strmout_flush) {
        AppendWrite(st, RegOp::kStreamoutFlush, 1u);
        st.reg_delta.has_strmout_flush = true;
    }
    FinishPacketUpdate(st, hdr.cmdptr, packet_bytes);
}

void GnmHleDirectState::NoteRangeConsumed(u64 dcb_ptr, u64 beginptr,
                                          u64 new_synced_cmdptr) noexcept {
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        return;
    }
    if (dcb_ptr == 0u || new_synced_cmdptr == 0u) {
        return;
    }
    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk) {
        return;
    }
    GnmHleDirectState& st = lk.Get()->state;
    if (beginptr != 0u) {
        st.dcb_base = beginptr;
    }
    st.ClearWrites();
    st.raw_prefix_begin = 0u;
    st.raw_prefix_end = 0u;
    st.seg_begin_cmdptr = new_synced_cmdptr;
    st.hle_synced_cmdptr = new_synced_cmdptr;
    st.hle_valid = true;
    ++st.seq;
}

void GnmHleDirectState::ResetDcb(u64 dcb_ptr) noexcept {
    DirectStateTable* tbl = g_table.load(std::memory_order_acquire);
    if (tbl == nullptr || dcb_ptr == 0u) {
        return;
    }
    ScopedSlotLock lk = FindLockedSlot(*tbl, dcb_ptr);
    if (!lk) {
        return;
    }
    DirectStateSlot* slot = lk.Get();
    slot->state.ClearWrites();
    slot->state.dcb_ptr = 0u;
    slot->state.dcb_base = 0u;
    slot->state.raw_prefix_begin = 0u;
    slot->state.raw_prefix_end = 0u;
    slot->state.seg_begin_cmdptr = 0u;
    slot->state.hle_synced_cmdptr = 0u;
    slot->state.hle_valid = true;
    ++slot->state.seq;
    slot->key_dcb.store(0u, std::memory_order_release);
}

bool GnmHleDirectState::ConsumeDirectDelta(u64 dcb_ptr, u64 cmdptr_before_draw,
                                           CompactRegs& target_regs, u64& out_pm4_fallback_begin,
                                           u64& out_pm4_fallback_end) noexcept {
    const DcbHeaderSnapshot hdr = ReadDcbHeader(dcb_ptr);
    const u64 default_begin =
        (hdr.beginptr != 0u && hdr.beginptr <= cmdptr_before_draw) ? hdr.beginptr
                                                                   : cmdptr_before_draw;
    if (!GnmHleDirectRegsEnabled()) [[likely]] {
        out_pm4_fallback_begin = default_begin;
        out_pm4_fallback_end = cmdptr_before_draw;
        return false;
    }
    if (dcb_ptr == 0u || cmdptr_before_draw == 0u) {
        out_pm4_fallback_begin = cmdptr_before_draw;
        out_pm4_fallback_end = cmdptr_before_draw;
        return false;
    }

    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk) {
        out_pm4_fallback_begin = default_begin;
        out_pm4_fallback_end = cmdptr_before_draw;
        g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    GnmHleDirectState& st = lk.Get()->state;
    const bool uninit = (st.seg_begin_cmdptr == 0u && st.hle_synced_cmdptr == 0u);
    const bool chunk_mismatch = (hdr.beginptr != 0u && st.dcb_base != hdr.beginptr);
    if (uninit || chunk_mismatch || cmdptr_before_draw < st.seg_begin_cmdptr) {
        st.dcb_base = hdr.beginptr;
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = cmdptr_before_draw;
        st.hle_synced_cmdptr = cmdptr_before_draw;
        st.hle_valid = true;
        ++st.seq;
        out_pm4_fallback_begin = default_begin;
        out_pm4_fallback_end = cmdptr_before_draw;
        if (default_begin == cmdptr_before_draw) {
            g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const bool has_raw_prefix = (st.raw_prefix_begin < st.raw_prefix_end);
    if (!st.hle_valid || has_raw_prefix || st.hle_synced_cmdptr > cmdptr_before_draw) {
        const u64 fb_begin = has_raw_prefix ? st.raw_prefix_begin : st.seg_begin_cmdptr;
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = cmdptr_before_draw;
        st.hle_synced_cmdptr = cmdptr_before_draw;
        st.hle_valid = true;
        ++st.seq;
        out_pm4_fallback_begin = fb_begin;
        out_pm4_fallback_end = cmdptr_before_draw;
        g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    if (st.hle_synced_cmdptr == cmdptr_before_draw) [[likely]] {
        const u32 skipped = st.hle_covered_dwords;
        ApplyAllStateWrites(st, target_regs);
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = cmdptr_before_draw;
        st.hle_synced_cmdptr = cmdptr_before_draw;
        st.hle_valid = true;
        ++st.seq;
        out_pm4_fallback_begin = cmdptr_before_draw;
        out_pm4_fallback_end = cmdptr_before_draw;
        g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
        if (skipped != 0u) {
            g_hle_pm4_dwords_skipped.fetch_add(skipped, std::memory_order_relaxed);
        }
        return true;
    }

    // Partial coverage: HLE covered [seg_begin_cmdptr .. hle_synced_cmdptr), and the game wrote
    // raw PM4 words in [hle_synced_cmdptr .. cmdptr_before_draw).
    if (st.hle_synced_cmdptr > st.seg_begin_cmdptr) {
        const u64 synced = st.hle_synced_cmdptr;
        const u32 skipped = st.hle_covered_dwords;
        ApplyAllStateWrites(st, target_regs);
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = cmdptr_before_draw;
        st.hle_synced_cmdptr = cmdptr_before_draw;
        st.hle_valid = true;
        ++st.seq;
        out_pm4_fallback_begin = synced;
        out_pm4_fallback_end = cmdptr_before_draw;
        g_hle_draws_partial_pm4.fetch_add(1u, std::memory_order_relaxed);
        if (skipped != 0u) {
            g_hle_pm4_dwords_skipped.fetch_add(skipped, std::memory_order_relaxed);
        }
        return false;
    }

    const u64 fb_begin = st.seg_begin_cmdptr;
    st.ClearWrites();
    st.raw_prefix_begin = 0u;
    st.raw_prefix_end = 0u;
    st.seg_begin_cmdptr = cmdptr_before_draw;
    st.hle_synced_cmdptr = cmdptr_before_draw;
    st.hle_valid = true;
    ++st.seq;
    out_pm4_fallback_begin = fb_begin;
    out_pm4_fallback_end = cmdptr_before_draw;
    g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
    return false;
}

bool GnmHleDirectState::ConsumeDirectDeltaForStream(
    u64 dcb_ptr, u64 stream_beginptr, u64 stream_walk_cursor, u64 target_cmdptr, bool is_draw,
    RegWrite* inline_out, u32 inline_cap, u32& out_inline_count,
    std::vector<RegWrite>& overflow_out, ConsumedDirectSlice& out_slice) noexcept {
    out_inline_count = 0u;
    overflow_out.clear();
    out_slice = ConsumedDirectSlice{};
    const u64 fallback_start =
        (stream_walk_cursor != 0u && stream_walk_cursor <= target_cmdptr)
            ? stream_walk_cursor
            : ((stream_beginptr != 0u && stream_beginptr <= target_cmdptr) ? stream_beginptr
                                                                           : target_cmdptr);

    if (!GnmHleDirectRegsEnabled() || dcb_ptr == 0u || target_cmdptr == 0u) [[likely]] {
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        return false;
    }

    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk) {
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        if (is_draw) {
            g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
        }
        return false;
    }

    GnmHleDirectState& st = lk.Get()->state;
    const bool uninit = (st.seg_begin_cmdptr == 0u && st.hle_synced_cmdptr == 0u);
    const bool chunk_mismatch = (stream_beginptr != 0u && st.dcb_base != stream_beginptr);
    if (uninit || chunk_mismatch || target_cmdptr < st.seg_begin_cmdptr || !st.hle_valid ||
        st.hle_synced_cmdptr > target_cmdptr || stream_walk_cursor > st.seg_begin_cmdptr) {
        st.dcb_base = stream_beginptr;
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = target_cmdptr;
        st.hle_synced_cmdptr = target_cmdptr;
        st.hle_valid = true;
        ++st.seq;
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        if (is_draw) {
            if (fallback_start == target_cmdptr) {
                g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
            } else {
                g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        return fallback_start == target_cmdptr;
    }

    const u64 hle_beg = st.seg_begin_cmdptr;
    const u64 hle_end = st.hle_synced_cmdptr;
    if (hle_end == hle_beg) {
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = target_cmdptr;
        st.hle_synced_cmdptr = target_cmdptr;
        st.hle_valid = true;
        ++st.seq;
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        if (is_draw) {
            if (fallback_start == target_cmdptr) {
                g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
            } else {
                g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        return fallback_start == target_cmdptr;
    }

    // Copy accumulated RegWrites out under the per-slot lock.
    if (st.inline_run_count != 0u || !st.overflow_runs.empty()) {
        const RegRun* const runs = st.overflow_runs.empty()
                                       ? st.inline_storage.runs.inline_runs.data()
                                       : st.overflow_runs.data();
        const std::size_t run_count =
            st.overflow_runs.empty() ? st.inline_run_count : st.overflow_runs.size();
        const u32* const vals = st.overflow_values.empty()
                                    ? st.inline_storage.runs.inline_values.data()
                                    : st.overflow_values.data();
        const u32 total_vals = st.overflow_values.empty()
                                   ? st.inline_val_count
                                   : static_cast<u32>(st.overflow_values.size());
        if (total_vals <= inline_cap) {
            u32 out_i = 0u;
            for (std::size_t r = 0; r < run_count; ++r) {
                const RegRun run = runs[r];
                for (u32 j = 0; j < run.count; ++j) {
                    inline_out[out_i++] =
                        RegWrite{static_cast<u16>(run.start_reg + j), vals[run.value_offset + j]};
                }
            }
            out_inline_count = out_i;
        } else {
            overflow_out.reserve(total_vals);
            for (std::size_t r = 0; r < run_count; ++r) {
                const RegRun run = runs[r];
                for (u32 j = 0; j < run.count; ++j) {
                    overflow_out.push_back(
                        RegWrite{static_cast<u16>(run.start_reg + j), vals[run.value_offset + j]});
                }
            }
        }
    } else {
        const u32 n_inline = st.inline_count;
        if (n_inline <= inline_cap && st.overflow_writes.empty()) [[likely]] {
            if (n_inline != 0u) {
                std::memcpy(inline_out, st.inline_storage.inline_writes.data(),
                            n_inline * sizeof(RegWrite));
            }
            out_inline_count = n_inline;
        } else {
            overflow_out.reserve(n_inline + st.overflow_writes.size());
            overflow_out.insert(overflow_out.end(), st.inline_storage.inline_writes.begin(),
                                st.inline_storage.inline_writes.begin() + n_inline);
            overflow_out.insert(overflow_out.end(), st.overflow_writes.begin(),
                                st.overflow_writes.end());
        }
    }

    out_slice.hle_applied = true;
    out_slice.pm4_prefix_begin = fallback_start;
    out_slice.pm4_prefix_end = (fallback_start < hle_beg) ? hle_beg : fallback_start;
    out_slice.hle_begin = hle_beg;
    out_slice.hle_end = hle_end;
    out_slice.pm4_fallback_begin = hle_end;
    out_slice.pm4_fallback_end = target_cmdptr;
    out_slice.hle_dwords = st.hle_covered_dwords;
    out_slice.delta_meta = st.reg_delta;

    const u32 skipped = st.hle_covered_dwords;
    st.ClearWrites();
    st.raw_prefix_begin = 0u;
    st.raw_prefix_end = 0u;
    st.seg_begin_cmdptr = target_cmdptr;
    st.hle_synced_cmdptr = target_cmdptr;
    st.hle_valid = true;
    ++st.seq;

    if (skipped != 0u) {
        g_hle_pm4_dwords_skipped.fetch_add(skipped, std::memory_order_relaxed);
    }
    const bool has_pm4_gap = (out_slice.pm4_prefix_begin < out_slice.pm4_prefix_end) ||
                             (out_slice.pm4_fallback_begin < out_slice.pm4_fallback_end);
    if (is_draw) {
        if (!has_pm4_gap) {
            g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
        } else {
            g_hle_draws_partial_pm4.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    return !has_pm4_gap;
}

bool GnmHleDirectState::ConsumeDirectDeltaForStreamRuns(
    u64 dcb_ptr, u64 stream_beginptr, u64 stream_walk_cursor, u64 target_cmdptr, bool is_draw,
    RegRun* inline_runs_out, u32 inline_runs_cap, u32& out_inline_run_count,
    std::vector<RegRun>& overflow_runs_out, u32* inline_vals_out, u32 inline_vals_cap,
    u32& out_inline_val_count, std::vector<u32>& overflow_vals_out,
    ConsumedDirectSlice& out_slice) noexcept {
    out_inline_run_count = 0u;
    out_inline_val_count = 0u;
    overflow_runs_out.clear();
    overflow_vals_out.clear();
    out_slice = ConsumedDirectSlice{};
    const u64 fallback_start =
        (stream_walk_cursor != 0u && stream_walk_cursor <= target_cmdptr)
            ? stream_walk_cursor
            : ((stream_beginptr != 0u && stream_beginptr <= target_cmdptr) ? stream_beginptr
                                                                           : target_cmdptr);

    if (!GnmHleDirectRegsEnabled() || dcb_ptr == 0u || target_cmdptr == 0u) [[likely]] {
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        return false;
    }

    DirectStateTable* tbl = GetOrCreateTable();
    ScopedSlotLock lk = AcquireOrCreateLockedSlot(*tbl, dcb_ptr);
    if (!lk) {
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        if (is_draw) {
            g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
        }
        return false;
    }

    GnmHleDirectState& st = lk.Get()->state;
    const bool uninit = (st.seg_begin_cmdptr == 0u && st.hle_synced_cmdptr == 0u);
    const bool chunk_mismatch = (stream_beginptr != 0u && st.dcb_base != stream_beginptr);
    if (uninit || chunk_mismatch || target_cmdptr < st.seg_begin_cmdptr || !st.hle_valid ||
        st.hle_synced_cmdptr > target_cmdptr || stream_walk_cursor > st.seg_begin_cmdptr) {
        st.dcb_base = stream_beginptr;
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = target_cmdptr;
        st.hle_synced_cmdptr = target_cmdptr;
        st.hle_valid = true;
        ++st.seq;
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        if (is_draw) {
            if (fallback_start == target_cmdptr) {
                g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
            } else {
                g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        return fallback_start == target_cmdptr;
    }

    const u64 hle_beg = st.seg_begin_cmdptr;
    const u64 hle_end = st.hle_synced_cmdptr;
    if (hle_end == hle_beg) {
        st.ClearWrites();
        st.raw_prefix_begin = 0u;
        st.raw_prefix_end = 0u;
        st.seg_begin_cmdptr = target_cmdptr;
        st.hle_synced_cmdptr = target_cmdptr;
        st.hle_valid = true;
        ++st.seq;
        out_slice.pm4_fallback_begin = fallback_start;
        out_slice.pm4_fallback_end = target_cmdptr;
        if (is_draw) {
            if (fallback_start == target_cmdptr) {
                g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
            } else {
                g_hle_draws_full_pm4.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        return fallback_start == target_cmdptr;
    }

    // Copy accumulated RegRuns and flat values out under the per-slot lock.
    if (st.overflow_runs.empty() && st.inline_run_count <= inline_runs_cap) [[likely]] {
        if (st.inline_run_count != 0u) {
            std::memcpy(inline_runs_out, st.inline_storage.runs.inline_runs.data(),
                        st.inline_run_count * sizeof(RegRun));
        }
        out_inline_run_count = st.inline_run_count;
    } else if (st.overflow_runs.empty()) {
        overflow_runs_out.assign(st.inline_storage.runs.inline_runs.begin(),
                                 st.inline_storage.runs.inline_runs.begin() + st.inline_run_count);
    } else {
        overflow_runs_out = st.overflow_runs;
    }

    if (st.overflow_values.empty() && st.inline_val_count <= inline_vals_cap) [[likely]] {
        if (st.inline_val_count != 0u) {
            std::memcpy(inline_vals_out, st.inline_storage.runs.inline_values.data(),
                        st.inline_val_count * sizeof(u32));
        }
        out_inline_val_count = st.inline_val_count;
    } else if (st.overflow_values.empty()) {
        overflow_vals_out.assign(st.inline_storage.runs.inline_values.begin(),
                                 st.inline_storage.runs.inline_values.begin() +
                                     st.inline_val_count);
    } else {
        overflow_vals_out = st.overflow_values;
    }

    out_slice.hle_applied = true;
    out_slice.pm4_prefix_begin = fallback_start;
    out_slice.pm4_prefix_end = (fallback_start < hle_beg) ? hle_beg : fallback_start;
    out_slice.hle_begin = hle_beg;
    out_slice.hle_end = hle_end;
    out_slice.pm4_fallback_begin = hle_end;
    out_slice.pm4_fallback_end = target_cmdptr;
    out_slice.hle_dwords = st.hle_covered_dwords;
    out_slice.delta_meta = st.reg_delta;

    const u32 skipped = st.hle_covered_dwords;
    st.ClearWrites();
    st.raw_prefix_begin = 0u;
    st.raw_prefix_end = 0u;
    st.seg_begin_cmdptr = target_cmdptr;
    st.hle_synced_cmdptr = target_cmdptr;
    st.hle_valid = true;
    ++st.seq;

    if (skipped != 0u) {
        g_hle_pm4_dwords_skipped.fetch_add(skipped, std::memory_order_relaxed);
    }
    const bool has_pm4_gap = (out_slice.pm4_prefix_begin < out_slice.pm4_prefix_end) ||
                             (out_slice.pm4_fallback_begin < out_slice.pm4_fallback_end);
    if (is_draw) {
        if (!has_pm4_gap) {
            g_hle_draws_zero_pm4.fetch_add(1u, std::memory_order_relaxed);
        } else {
            g_hle_draws_partial_pm4.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    return !has_pm4_gap;
}

GnmHleDirectStats GnmHleDirectState::GetStats() noexcept {
    return GnmHleDirectStats{
        .hle_draws_zero_pm4 = g_hle_draws_zero_pm4.load(std::memory_order_relaxed),
        .hle_draws_partial_pm4 = g_hle_draws_partial_pm4.load(std::memory_order_relaxed),
        .hle_draws_full_pm4 = g_hle_draws_full_pm4.load(std::memory_order_relaxed),
        .hle_pm4_dwords_skipped = g_hle_pm4_dwords_skipped.load(std::memory_order_relaxed),
    };
}

void GnmHleDirectState::ResetStatsForTest() noexcept {
    g_hle_draws_zero_pm4.store(0u, std::memory_order_relaxed);
    g_hle_draws_partial_pm4.store(0u, std::memory_order_relaxed);
    g_hle_draws_full_pm4.store(0u, std::memory_order_relaxed);
    g_hle_pm4_dwords_skipped.store(0u, std::memory_order_relaxed);
}

void GnmHleDirectState::ResetAllForTest() noexcept {
    ResetStatsForTest();
    DirectStateTable* tbl = g_table.load(std::memory_order_acquire);
    if (tbl == nullptr) {
        return;
    }
    for (DirectStateSlot& slot : tbl->slots) {
        if (!slot.busy.test_and_set(std::memory_order_acquire)) {
            slot.state = GnmHleDirectState{};
            slot.last_use.store(0u, std::memory_order_relaxed);
            slot.key_dcb.store(0u, std::memory_order_release);
            slot.busy.clear(std::memory_order_release);
        }
    }
}

void GnmHleDirectState::Report() noexcept {
    if (!GnmHleDirectRegsEnabled()) {
        return;
    }
    const GnmHleDirectStats s = GetStats();
    const u64 total = s.hle_draws_zero_pm4 + s.hle_draws_partial_pm4 + s.hle_draws_full_pm4;
    if (total == 0u && s.hle_pm4_dwords_skipped == 0u) {
        return;
    }
    std::printf("gnm hle direct regs: draws zero-pm4 %llu, partial-pm4 %llu, full-pm4 %llu, "
                "pm4 dwords skipped %llu\n",
                static_cast<unsigned long long>(s.hle_draws_zero_pm4),
                static_cast<unsigned long long>(s.hle_draws_partial_pm4),
                static_cast<unsigned long long>(s.hle_draws_full_pm4),
                static_cast<unsigned long long>(s.hle_pm4_dwords_skipped));
}

} // namespace BbGnmHle
