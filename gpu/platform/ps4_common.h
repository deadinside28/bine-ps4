// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MPL-2.0
// Self-contained utilities for bine-ps4 (`gpu/platforms/ps4`, `gpu/platform`, `gpu/games`,
// `gpu/cp`, `gpu/gnm_lib`, `gpu/gcn`), replacing reverse includes into `gpu/common/*` and
// `gpu/shim/core/*`.
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <compare>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stop_token>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "platform/ps4_core_api.h"

#define BINE_PS4_ENUM_FLAG_OPERATORS(EnumType)                                                     \
    constexpr EnumType operator|(EnumType a, EnumType b) noexcept {                                \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(static_cast<U>(a) | static_cast<U>(b));                       \
    }                                                                                              \
    constexpr EnumType operator&(EnumType a, EnumType b) noexcept {                                \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(static_cast<U>(a) & static_cast<U>(b));                       \
    }                                                                                              \
    constexpr EnumType operator^(EnumType a, EnumType b) noexcept {                                \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(static_cast<U>(a) ^ static_cast<U>(b));                       \
    }                                                                                              \
    constexpr EnumType operator~(EnumType a) noexcept {                                            \
        using U = std::underlying_type_t<EnumType>;                                                \
        return static_cast<EnumType>(~static_cast<U>(a));                                          \
    }                                                                                              \
    constexpr EnumType& operator|=(EnumType& a, EnumType b) noexcept {                             \
        a = a | b;                                                                                 \
        return a;                                                                                  \
    }                                                                                              \
    constexpr EnumType& operator&=(EnumType& a, EnumType b) noexcept {                             \
        a = a & b;                                                                                 \
        return a;                                                                                  \
    }                                                                                              \
    constexpr EnumType& operator^=(EnumType& a, EnumType b) noexcept {                             \
        a = a ^ b;                                                                                 \
        return a;                                                                                  \
    }

namespace BinePs4 {

template <typename T>
[[nodiscard]] constexpr T AlignUp(T value, T size) noexcept {
    static_assert(std::is_unsigned_v<T>);
    return static_cast<T>((value + (size - 1)) & ~(size - 1));
}

template <typename T>
[[nodiscard]] constexpr T AlignDown(T value, T size) noexcept {
    static_assert(std::is_unsigned_v<T>);
    return static_cast<T>(value & ~(size - 1));
}

[[nodiscard]] constexpr u64 HashCombine(u64 a, u64 b) noexcept {
    return a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
}

template <std::size_t Pos, std::size_t Bits, typename T>
class BitField {
    using Storage = std::conditional_t<std::is_enum_v<T>, std::underlying_type<T>,
                                       std::type_identity<T>>::type;
    static_assert(std::is_unsigned_v<Storage>);
    static_assert(Pos + Bits <= sizeof(Storage) * 8);
    static constexpr Storage Mask =
        (Bits == sizeof(Storage) * 8) ? ~Storage{0} : ((Storage{1} << Bits) - Storage{1});

public:
    BitField() = default;
    constexpr BitField(T val) noexcept {
        Assign(val);
    }
    constexpr BitField& operator=(T val) noexcept {
        Assign(val);
        return *this;
    }
    constexpr void Assign(T val) noexcept {
        storage = static_cast<Storage>((storage & ~(Mask << Pos)) |
                                       ((static_cast<Storage>(val) & Mask) << Pos));
    }
    [[nodiscard]] constexpr T Value() const noexcept {
        return static_cast<T>((storage >> Pos) & Mask);
    }
    [[nodiscard]] constexpr operator T() const noexcept {
        return Value();
    }

private:
    Storage storage;
};

template <typename Enum>
class Flags {
    using Storage = std::underlying_type_t<Enum>;

public:
    constexpr Flags() noexcept = default;
    constexpr explicit Flags(Storage raw_) noexcept : value{raw_} {}

    constexpr void set(Enum bit) noexcept {
        value |= static_cast<Storage>(1) << static_cast<Storage>(bit);
    }
    constexpr void reset(Enum bit) noexcept {
        value &= ~(static_cast<Storage>(1) << static_cast<Storage>(bit));
    }
    [[nodiscard]] constexpr bool test(Enum bit) const noexcept {
        return (value & (static_cast<Storage>(1) << static_cast<Storage>(bit))) != 0;
    }
    [[nodiscard]] constexpr bool operator[](Enum bit) const noexcept {
        return test(bit);
    }
    [[nodiscard]] constexpr bool any() const noexcept {
        return value != 0;
    }
    [[nodiscard]] constexpr bool none() const noexcept {
        return value == 0;
    }
    [[nodiscard]] constexpr Storage raw() const noexcept {
        return value;
    }

private:
    Storage value{};
};

struct SlotId {
    static constexpr u32 INVALID_INDEX = (std::numeric_limits<u32>::max)();

    SlotId() noexcept = default;
    constexpr SlotId(u32 index_) noexcept : index{index_} {}
    constexpr auto operator<=>(const SlotId&) const noexcept = default;
    constexpr explicit operator bool() const noexcept {
        return index != INVALID_INDEX;
    }

    u32 index = INVALID_INDEX;
};

template <class T>
class SlotVector {
    static constexpr u32 BlockShift = 10;
    static constexpr u32 BlockSize = 1u << BlockShift;

    struct Block {
        alignas(T) std::byte storage[sizeof(T) * BlockSize];
        u64 used[BlockSize / 64]{};

        T* At(u32 i) noexcept {
            return std::launder(reinterpret_cast<T*>(storage) + i);
        }
        const T* At(u32 i) const noexcept {
            return std::launder(reinterpret_cast<const T*>(storage) + i);
        }
        bool Used(u32 i) const noexcept {
            return ((used[i >> 6] >> (i & 63)) & 1ull) != 0;
        }
        void SetUsed(u32 i, bool v) noexcept {
            const u64 bit = u64{1} << (i & 63);
            if (v) {
                used[i >> 6] |= bit;
            } else {
                used[i >> 6] &= ~bit;
            }
        }
    };

public:
    SlotVector() = default;
    SlotVector(const SlotVector&) = delete;
    SlotVector& operator=(const SlotVector&) = delete;
    SlotVector(SlotVector&&) noexcept = default;
    SlotVector& operator=(SlotVector&&) noexcept = default;

    ~SlotVector() {
        for (auto& blk : blocks) {
            if (!blk) continue;
            for (u32 i = 0; i < BlockSize; ++i) {
                if (blk->Used(i)) {
                    std::destroy_at(blk->At(i));
                }
            }
        }
    }

    template <typename... Args>
    SlotId insert(Args&&... args) {
        u32 idx = 0;
        if (!free_list.empty()) {
            idx = free_list.back();
            free_list.pop_back();
        } else {
            idx = next_index++;
        }
        const u32 blk_idx = idx >> BlockShift;
        const u32 slot = idx & (BlockSize - 1);
        if (blk_idx >= blocks.size()) {
            blocks.resize(blk_idx + 1);
        }
        if (!blocks[blk_idx]) {
            blocks[blk_idx] = std::make_unique<Block>();
        }
        std::construct_at(blocks[blk_idx]->At(slot), std::forward<Args>(args)...);
        blocks[blk_idx]->SetUsed(slot, true);
        return SlotId{idx};
    }

    [[nodiscard]] bool is_allocated(SlotId id) const noexcept {
        if (!id) return false;
        const u32 blk_idx = id.index >> BlockShift;
        const u32 slot = id.index & (BlockSize - 1);
        return blk_idx < blocks.size() && blocks[blk_idx] && blocks[blk_idx]->Used(slot);
    }

    [[nodiscard]] T& operator[](SlotId id) noexcept {
        return *blocks[id.index >> BlockShift]->At(id.index & (BlockSize - 1));
    }

    [[nodiscard]] const T& operator[](SlotId id) const noexcept {
        return *blocks[id.index >> BlockShift]->At(id.index & (BlockSize - 1));
    }

    void erase(SlotId id) noexcept {
        if (!is_allocated(id)) return;
        const u32 blk_idx = id.index >> BlockShift;
        const u32 slot = id.index & (BlockSize - 1);
        std::destroy_at(blocks[blk_idx]->At(slot));
        blocks[blk_idx]->SetUsed(slot, false);
        free_list.push_back(id.index);
    }

private:
    std::vector<std::unique_ptr<Block>> blocks;
    std::vector<u32> free_list;
    u32 next_index = 0;
};

template <typename Sig>
class UniqueFunction;

template <typename Result, typename... Args>
class UniqueFunction<Result(Args...)> {
    static constexpr std::size_t InlineSize = 48;
    static constexpr std::size_t InlineAlign = alignof(std::max_align_t);

    struct Ops {
        Result (*call)(void*, Args&&...);
        void (*move)(void*, void*);
        void (*destroy)(void*);
    };

    template <typename F>
    static constexpr bool fits_inline =
        sizeof(F) <= InlineSize && alignof(F) <= InlineAlign &&
        std::is_nothrow_move_constructible_v<F>;

    template <typename F>
    static const Ops* InlineOps() noexcept {
        static constexpr Ops kOps{
            [](void* obj, Args&&... args) -> Result {
                return (*static_cast<F*>(obj))(std::forward<Args>(args)...);
            },
            [](void* from, void* to) {
                std::construct_at(static_cast<F*>(to), std::move(*static_cast<F*>(from)));
                std::destroy_at(static_cast<F*>(from));
            },
            [](void* obj) { std::destroy_at(static_cast<F*>(obj)); },
        };
        return &kOps;
    }

    template <typename F>
    static const Ops* HeapOps() noexcept {
        static constexpr Ops kOps{
            [](void* obj, Args&&... args) -> Result {
                return (**static_cast<F**>(obj))(std::forward<Args>(args)...);
            },
            [](void* from, void* to) { *static_cast<F**>(to) = *static_cast<F**>(from); },
            [](void* obj) { delete *static_cast<F**>(obj); },
        };
        return &kOps;
    }

public:
    UniqueFunction() noexcept = default;
    UniqueFunction(std::nullptr_t) noexcept {}

    template <typename F>
        requires(!std::is_same_v<std::decay_t<F>, UniqueFunction> &&
                 !std::is_same_v<std::decay_t<F>, std::nullptr_t>)
    UniqueFunction(F&& fn) {
        using Fn = std::decay_t<F>;
        if constexpr (fits_inline<Fn>) {
            std::construct_at(reinterpret_cast<Fn*>(storage), std::forward<F>(fn));
            ops = InlineOps<Fn>();
        } else {
            *reinterpret_cast<Fn**>(storage) = new Fn(std::forward<F>(fn));
            ops = HeapOps<Fn>();
        }
    }

    UniqueFunction(UniqueFunction&& other) noexcept {
        if (other.ops) {
            other.ops->move(other.storage, storage);
            ops = other.ops;
            other.ops = nullptr;
        }
    }

    UniqueFunction& operator=(UniqueFunction&& other) noexcept {
        if (this != &other) {
            Reset();
            if (other.ops) {
                other.ops->move(other.storage, storage);
                ops = other.ops;
                other.ops = nullptr;
            }
        }
        return *this;
    }

    UniqueFunction(const UniqueFunction&) = delete;
    UniqueFunction& operator=(const UniqueFunction&) = delete;

    ~UniqueFunction() {
        Reset();
    }

    void Reset() noexcept {
        if (ops) {
            ops->destroy(storage);
            ops = nullptr;
        }
    }

    explicit operator bool() const noexcept {
        return ops != nullptr;
    }

    Result operator()(Args... args) {
        return ops->call(storage, std::forward<Args>(args)...);
    }

private:
    alignas(InlineAlign) std::byte storage[InlineSize]{};
    const Ops* ops = nullptr;
};

[[nodiscard]] inline const BineHostSystemOps* SystemOps() noexcept {
    const BineCoreApi* api = CoreApi();
    if (!api || api->struct_size < offsetof(BineCoreApi, system_ops) + sizeof(void*)) {
        return nullptr;
    }
    return api->system_ops;
}

[[nodiscard]] inline std::string GetUserCacheDir() {
    const auto* sys = SystemOps();
    if (sys && sys->get_user_cache_dir) {
        const char* p = sys->get_user_cache_dir();
        if (p && *p) return p;
    }
    return "user/cache";
}

[[nodiscard]] inline std::string GetGameSerial() {
    const auto* sys = SystemOps();
    if (sys && sys->get_game_serial) {
        const char* s = sys->get_game_serial();
        if (s && *s) return s;
    }
    const auto* hints = g_game_hints.load(std::memory_order_acquire);
    return (hints && hints->title_id[0]) ? hints->title_id : "CUSA00000";
}

[[nodiscard]] inline bool GetPsfSupportHdr() noexcept {
    const auto* sys = SystemOps();
    if (sys && sys->get_psf_flags) {
        return (sys->get_psf_flags() & BINE_PSF_FLAG_SUPPORT_HDR) != 0;
    }
    return false;
}

[[nodiscard]] inline u32 GetVblankFrequency() noexcept {
    const auto* sys = SystemOps();
    return (sys && sys->get_vblank_frequency) ? sys->get_vblank_frequency() : 60u;
}

[[nodiscard]] inline u32 GetFrameLimit() noexcept {
    const auto* sys = SystemOps();
    return (sys && sys->get_frame_limit) ? sys->get_frame_limit() : 0u;
}

[[nodiscard]] inline u32 GetInternalScreenWidth() noexcept {
    const auto* sys = SystemOps();
    return (sys && sys->get_internal_width) ? sys->get_internal_width() : 1920u;
}

[[nodiscard]] inline u32 GetInternalScreenHeight() noexcept {
    const auto* sys = SystemOps();
    return (sys && sys->get_internal_height) ? sys->get_internal_height() : 1080u;
}

[[nodiscard]] inline bool IsUncappedVblank() noexcept {
    const auto* sys = SystemOps();
    return (sys && sys->get_emulator_flags)
               ? (sys->get_emulator_flags() & BINE_EMU_FLAG_UNCAPPED_VBLANK) != 0
               : false;
}

[[nodiscard]] inline bool IsVkGuestMarkersEnabled() noexcept {
    const auto* sys = SystemOps();
    return (sys && sys->get_emulator_flags)
               ? (sys->get_emulator_flags() & BINE_EMU_FLAG_VK_GUEST_MARKERS) != 0
               : false;
}

[[nodiscard]] inline bool IsCopyGpuBuffers() noexcept {
    const auto* sys = SystemOps();
    return (sys && sys->get_emulator_flags)
               ? (sys->get_emulator_flags() & BINE_EMU_FLAG_COPY_GPU_BUFFERS) != 0
               : true;
}

inline void LoadKnowledge(const char* serial, const char* profile_name) noexcept {
    const auto* sys = SystemOps();
    if (sys && sys->load_knowledge) {
        sys->load_knowledge(serial, profile_name);
    }
}

inline void RegisterAccessViolationHandler(BineAccessViolationCallbackFn fn,
                                           u32 priority) noexcept {
    const auto* sys = SystemOps();
    if (sys && sys->register_av_handler) {
        sys->register_av_handler(fn, priority);
    }
}

inline void InvalidateGpuMemory(u64 address, u64 size) noexcept {
    const auto* sys = SystemOps();
    if (sys && sys->invalidate_gpu_memory) {
        sys->invalidate_gpu_memory(address, size);
    }
}

[[nodiscard]] inline u64 FencedRDTSC() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    u32 lo = 0;
    u32 hi = 0;
    asm volatile("lfence\n\trdtsc\n\tlfence" : "=a"(lo), "=d"(hi)::"memory");
    return (static_cast<u64>(hi) << 32) | static_cast<u64>(lo);
#else
    return static_cast<u64>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

[[nodiscard]] const void* GetRip(const void* ctx) noexcept;
void SetCurrentThreadName(const char* name) noexcept;
void SleepUntil(std::chrono::steady_clock::time_point deadline) noexcept;
void AccurateSleep(std::chrono::nanoseconds duration, std::chrono::steady_clock::time_point* base,
                   bool precise) noexcept;

class AccurateTimer {
public:
    explicit AccurateTimer(std::chrono::nanoseconds period_) noexcept : period{period_} {
        next = std::chrono::steady_clock::now() + period;
    }
    void Start() noexcept {
        deadline = std::chrono::steady_clock::now() + period;
    }
    void End() noexcept {
        const auto now = std::chrono::steady_clock::now();
        total_wait = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now);
        if (now < deadline) {
            SleepUntil(deadline);
        }
    }
    [[nodiscard]] std::chrono::nanoseconds GetTotalWait() const noexcept {
        return total_wait;
    }

private:
    std::chrono::nanoseconds period;
    std::chrono::nanoseconds total_wait{};
    std::chrono::steady_clock::time_point deadline{};
    std::chrono::steady_clock::time_point next{};
};

template <typename CV, typename Lock, typename Pred>
bool WaitUntil(CV& cv, Lock& lock, std::chrono::steady_clock::time_point deadline, Pred&& pred) {
#ifdef _WIN32
    using namespace std::chrono;
    while (!pred()) {
        const auto left = deadline - steady_clock::now();
        if (left <= nanoseconds{0}) {
            return pred();
        }
        if (left > milliseconds{2}) {
            cv.wait_for(lock, floor<milliseconds>(left) - milliseconds{1});
        } else {
            lock.unlock();
            AccurateSleep(std::min<nanoseconds>(left, microseconds{250}), nullptr, false);
            lock.lock();
        }
    }
    return true;
#else
    return cv.wait_until(lock, deadline, std::forward<Pred>(pred));
#endif
}

template <typename CV, typename Lock, typename Rep, typename Period, typename Pred>
bool WaitFor(CV& cv, Lock& lock, std::chrono::duration<Rep, Period> timeout, Pred&& pred) {
    return WaitUntil(cv, lock,
                     std::chrono::steady_clock::now() +
                         std::chrono::duration_cast<std::chrono::nanoseconds>(timeout),
                     std::forward<Pred>(pred));
}

template <typename CV, typename Lock, typename Pred>
void CondvarWait(CV& cv, Lock& lock, std::stop_token stop, Pred&& pred) {
    cv.wait(lock, stop, std::forward<Pred>(pred));
}

class HleThread {
public:
    HleThread() = default;
    ~HleThread() {
        Stop();
    }

    void Run(std::function<void(std::stop_token)>&& func) {
        thread = std::jthread([fn = std::move(func)](std::stop_token stop) {
            const auto* rt = g_runtime_services.load(std::memory_order_acquire);
            if (rt && rt->thread_attach_host) {
                rt->thread_attach_host("bb:hle");
            }
            fn(stop);
        });
    }

    void Join() {
        if (!thread.joinable()) return;
        if (thread.get_id() == std::this_thread::get_id()) {
            thread.detach();
        } else {
            thread.join();
        }
    }

    [[nodiscard]] bool Joinable() const noexcept {
        return thread.joinable();
    }

    void Stop() {
        if (thread.joinable()) {
            thread.request_stop();
            Join();
        }
    }

private:
    std::jthread thread;
};

class SymbolsResolver {
public:
    virtual ~SymbolsResolver() = default;
    virtual void AddSymbol(const char* nid, const char* library, const char* module,
                           u32 type, u64 address) = 0;
};

} // namespace BinePs4

#define PS4_LIB_FUNCTION(nid, lib, libversion, mod, function)                                      \
    sym->AddSymbol(nid, lib, mod, 0u, reinterpret_cast<u64>(function))
#define PS4_LIB_OBJ(nid, lib, libversion, mod, obj)                                                \
    sym->AddSymbol(nid, lib, mod, 1u, reinterpret_cast<u64>(obj))
