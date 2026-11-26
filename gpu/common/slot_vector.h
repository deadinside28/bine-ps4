// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: pointer-stable paged slot container indexed by 32-bit SlotId handles.
#pragma once

#include <array>
#include <bit>
#include <compare>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/types.h"

namespace Common {

struct SlotId {
    static constexpr u32 INVALID_INDEX = ~u32{0};

    u32 index = INVALID_INDEX;

    constexpr SlotId() noexcept = default;
    constexpr SlotId(u32 slot) noexcept : index{slot} {}
    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return index != INVALID_INDEX;
    }
    constexpr auto operator<=>(const SlotId&) const noexcept = default;
};

template <class T>
class SlotVector {
    static constexpr u32 kPageBits = 10;
    static constexpr u32 kPageLen = 1u << kPageBits;
    static constexpr u32 kPageMask = kPageLen - 1;
    static constexpr u32 kWordsPerPage = kPageLen / 64;
    static constexpr std::size_t kInitialPageTableReserve = 4096;

    struct Page {
        alignas(T) std::array<std::byte, sizeof(T) * kPageLen> raw_mem;
        std::array<u64, kWordsPerPage> occupied{};

        void ClearOccupied(u32 offset) noexcept {
            occupied[offset >> 6] &= ~(u64{1} << (offset & 63));
        }
        void MarkOccupied(u32 offset) noexcept {
            occupied[offset >> 6] |= (u64{1} << (offset & 63));
        }
        bool IsOccupied(u32 offset) const noexcept {
            return ((occupied[offset >> 6] >> (offset & 63)) & 1u) != 0;
        }
        const T* Slot(u32 offset) const noexcept {
            return std::launder(reinterpret_cast<const T*>(raw_mem.data()) + offset);
        }
        T* Slot(u32 offset) noexcept {
            return std::launder(reinterpret_cast<T*>(raw_mem.data()) + offset);
        }
    };

public:
    template <typename Elem, typename Container>
    class Cursor {
    public:
        using difference_type = std::ptrdiff_t;
        using value_type = std::remove_const_t<Elem>;
        using pointer = Elem*;
        using reference = Elem&;
        using iterator_concept = std::forward_iterator_tag;
        using iterator_category = std::forward_iterator_tag;

        Cursor() noexcept = default;
        Cursor(Container& host, u32 start_pos) noexcept : host_{&host}, pos_{start_pos} {
            AdvanceToNextLive();
        }

        bool operator==(const Cursor& rhs) const noexcept {
            return pos_ == rhs.pos_;
        }
        [[nodiscard]] pointer operator->() const noexcept {
            return std::addressof((*host_)[SlotId{pos_}]);
        }
        [[nodiscard]] reference operator*() const noexcept {
            return (*host_)[SlotId{pos_}];
        }
        Cursor operator++(int) noexcept {
            Cursor snapshot = *this;
            AdvanceOne();
            return snapshot;
        }
        Cursor& operator++() noexcept {
            AdvanceOne();
            return *this;
        }

    private:
        void AdvanceOne() noexcept {
            ++pos_;
            AdvanceToNextLive();
        }
        void AdvanceToNextLive() noexcept {
            const u32 cap = host_->watermark_;
            for (; pos_ < cap;) {
                const u32 page_i = pos_ >> kPageBits;
                const u32 offset_in_page = pos_ & kPageMask;
                const u32 word_i = offset_in_page >> 6;
                const u64 tail_mask = ~u64{0} << (offset_in_page & 63);
                const u64 active_word = host_->pages_[page_i]->occupied[word_i] & tail_mask;
                if (active_word != 0) {
                    const u32 tz = static_cast<u32>(std::countr_zero(active_word));
                    const u32 next_pos = (page_i << kPageBits) | (word_i << 6) | tz;
                    pos_ = std::min(next_pos, cap);
                    return;
                }
                const u32 next_block = ((pos_ >> 6) + 1) << 6;
                pos_ = std::min(next_block, cap);
            }
        }

        Container* host_;
        u32 pos_;
    };

    using const_iterator = Cursor<const T, const SlotVector>;
    using iterator = Cursor<T, SlotVector>;

    SlotVector() {
        // Pre-reserve the page directory so concurrent readers never observe reallocation.
        pages_.reserve(kInitialPageTableReserve);
    }

    ~SlotVector() {
        for (auto& pg : pages_) {
            for (u32 w = 0; w < kWordsPerPage; ++w) {
                for (u64 bits = pg->occupied[w]; bits != 0; bits &= bits - 1) {
                    const u32 bit = static_cast<u32>(std::countr_zero(bits));
                    std::destroy_at(pg->Slot((w << 6) | bit));
                }
            }
        }
    }

    SlotVector(const SlotVector&) = delete;
    SlotVector& operator=(const SlotVector&) = delete;

    [[nodiscard]] std::size_t size() const noexcept {
        return active_count_;
    }

    [[nodiscard]] bool is_allocated(SlotId id) const noexcept {
        const u32 page_idx = id.index >> kPageBits;
        return page_idx < pages_.size() && pages_[page_idx]->IsOccupied(id.index & kPageMask);
    }

    [[nodiscard]] const T& operator[](SlotId id) const noexcept {
        return *pages_[id.index >> kPageBits]->Slot(id.index & kPageMask);
    }
    [[nodiscard]] T& operator[](SlotId id) noexcept {
        return *pages_[id.index >> kPageBits]->Slot(id.index & kPageMask);
    }

    template <typename... Args>
    SlotId insert(Args&&... args) {
        const u32 idx = AcquireSlot();
        Page& pg = *pages_[idx >> kPageBits];
        const u32 offset = idx & kPageMask;
        std::construct_at(pg.Slot(offset), std::forward<Args>(args)...);
        pg.MarkOccupied(offset);
        ++active_count_;
        return SlotId{idx};
    }

    void erase(SlotId id) {
        Page& pg = *pages_[id.index >> kPageBits];
        const u32 offset = id.index & kPageMask;
        std::destroy_at(pg.Slot(offset));
        pg.ClearOccupied(offset);
        recycled_.push_back(id.index);
        --active_count_;
    }

    const_iterator cbegin() const noexcept {
        return const_iterator(*this, 0);
    }
    const_iterator cend() const noexcept {
        return const_iterator(*this, watermark_);
    }
    const_iterator begin() const noexcept {
        return cbegin();
    }
    const_iterator end() const noexcept {
        return cend();
    }
    iterator begin() noexcept {
        return iterator(*this, 0);
    }
    iterator end() noexcept {
        return iterator(*this, watermark_);
    }

private:
    u32 AcquireSlot() {
        if (!recycled_.empty()) {
            const u32 idx = recycled_.back();
            recycled_.pop_back();
            return idx;
        }
        if ((watermark_ & kPageMask) == 0) {
            pages_.push_back(std::make_unique<Page>());
        }
        return watermark_++;
    }

    std::vector<std::unique_ptr<Page>> pages_;
    std::vector<u32> recycled_;
    u32 watermark_ = 0;
    std::size_t active_count_ = 0;
};

} // namespace Common

template <>
struct std::hash<Common::SlotId> {
    std::size_t operator()(Common::SlotId id) const noexcept {
        return std::hash<u32>{}(id.index);
    }
};
