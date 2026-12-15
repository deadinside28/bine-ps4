// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: what the translator learns about a program (Info): its resources,
// the user data it reads, the inputs/outputs, the features it uses, and the flattened user data
// at draw time. InfoPersistent is the part kept with cached pipelines.
#pragma once

#include <bit>
#include <span>
#include <algorithm>
#include <vector>
#include <cstring>

#include <boost/container/static_vector.hpp>

#include "gcn/xmacro.h"
#include "platform/ps4_common.h"
#include "shader/frontend/copy_shader.h"
#include "shader/backend/bindings.h"
#include "shader/frontend/tessellation.h"
#include "shader/ir/attribute.h"
#include "shader/srt_walker.h"
#include "shader/ir/reg.h"
#include "shader/ir/type.h"
#include "shader/params.h"
#include "shader/resource.h"
#include "shader/runtime_info.h"

namespace Serialization {
struct Archive;
}

namespace Shader {

#define BB_SHADER_QUALIFIERS(X)                                                                   \
    X(None) X(Smooth) X(NoPerspective) X(PerVertex) X(Flat) X(Centroid) X(Sample)

enum class Qualifier : u8 {
    BB_SHADER_QUALIFIERS(BB_X_NAME)
};

#undef BB_SHADER_QUALIFIERS

/// BB_SHADER_CAPTURE: told of guest memory the compiler reads (size 0: a program).
inline thread_local void (*guest_read_hook)(const void* address, std::size_t size) = nullptr;
/// Shader corpus replay: the flattened user data the SRT walker produced in the game,
/// used instead of running the walker (it reads guest memory the record does not hold).
inline thread_local const std::vector<u32>* flat_buf_replay = nullptr;

struct Info;
/// BB_GAME_ASYNC: the flattened user data the game's own GX thread produced when it built this
/// draw (gnm_lib/bbport_game_async.h). True: `flat` holds the copy and the walker is skipped.
using FlatBufProvider = bool (*)(const Info&, std::vector<u32>& flat);
inline thread_local FlatBufProvider flat_buf_provider = nullptr;

struct InfoPersistent {
    BB_X_PLAIN(BufferResourceList, buffers)
    BB_X_PLAIN(ImageResourceList, images)
    BB_X_PLAIN(SamplerResourceList, samplers)
    BB_X_PLAIN(FMaskResourceList, fmasks)

    /// The user data registers the shader reads (pushed in order).
    struct UserDataMask {
        void Set(IR::ScalarReg reg) noexcept {
            mask |= u32{1} << static_cast<u32>(reg);
        }

        u32 Index(IR::ScalarReg reg) const noexcept {
            const u32 below = (u32{1} << static_cast<u32>(reg)) - 1u;
            return std::popcount(mask & below);
        }

        u32 NumRegs() const noexcept {
            return std::popcount(mask);
        }

        BB_X_PLAIN(u32, mask)
    };
    BB_X_MEMBER(UserDataMask, ud_mask, {})
    BB_X_MEMBER(u32, fetch_shader_sgpr_base, {})
    BB_X_MEMBER(u32, shared_memory_scratch_size, {})

    BB_X_MEMBER(u64, pgm_hash, {})

    BB_X_MEMBER(s32, tess_consts_dword_offset, -1)
    BB_X_MEMBER(IR::ScalarReg, tess_consts_ptr_base, IR::ScalarReg::Max)
    BB_X_PLAIN(HwStage, hw_stage)
    BB_X_PLAIN(SwStage, sw_stage)

    BB_X_MEMBER(u8, mrt_mask, {})
    BB_X_MEMBER(bool, has_fetch_shader, {})
    BB_X_MEMBER(bool, has_bitwise_xor, {})
    BB_X_MEMBER(bool, uses_dma, {})

    InfoPersistent() = default;
    InfoPersistent(HwStage stage, SwStage language_stage, u64 hash) {
        pgm_hash = hash;
        hw_stage = stage;
        sw_stage = language_stage;
    }
};

struct Info : InfoPersistent {
    /// Per attribute, the components read or written.
    struct AttributeFlags {
        bool Get(IR::Attribute attrib, u32 comp = 0) const {
            const u32 bit = 1u << comp;
            return (flags[Index(attrib)] & bit) != 0;
        }

        bool GetAny(IR::Attribute attrib) const {
            return flags[Index(attrib)] != 0;
        }

        void Set(IR::Attribute attrib, u32 comp = 0) {
            flags[Index(attrib)] |= 1u << comp;
        }

        u32 NumComponents(IR::Attribute) const {
            return 4u;
        }

        static size_t Index(IR::Attribute attribute) {
            return size_t(attribute);
        }

        using FlagArray = std::array<u8, IR::NumAttributes>;
        BB_X_PLAIN(FlagArray, flags)
    };

    /// ReadConst kinds present: DMA reads (flags 0) need the page table.
#define BB_SHADER_READCONST_TYPES(X) X(None, 0) X(Immediate, 1 << 0) X(Dynamic, 1 << 1)
    enum class ReadConstType {
        BB_SHADER_READCONST_TYPES(BB_X_VALUE)
    };
#undef BB_SHADER_READCONST_TYPES

    struct Interpolation {
        BB_X_PLAIN(Qualifier, primary)
        BB_X_PLAIN(Qualifier, auxiliary)
    };

    BB_X_PLAIN(std::span<const u32>, user_data)
    BB_X_PLAIN(std::vector<u32>, flattened_ud_buf)
    BB_X_PLAIN(PersistentSrtInfo, srt_info)

    BB_X_MEMBER(AttributeFlags, loads, {})
    BB_X_MEMBER(AttributeFlags, stores, {})

    BB_X_MEMBER(ReadConstType, readconst_types, {})
    BB_X_PLAIN(CopyShaderData, gs_copy_data)
    BB_X_MEMBER(u32, uses_patches, {})

    BB_X_PLAIN(VAddr, pgm_base)
    BB_X_MEMBER(bool, has_storage_images, {})
    BB_X_MEMBER(bool, has_discard, {})
    BB_X_MEMBER(bool, has_image_gather, {})
    BB_X_MEMBER(bool, has_image_query, {})
    BB_X_MEMBER(bool, has_readconst, {})
    BB_X_MEMBER(bool, uses_buffer_atomic_float_min_max, {})
    BB_X_MEMBER(bool, uses_image_atomic_float_min_max, {})
    BB_X_MEMBER(bool, uses_lane_id, {})
    BB_X_MEMBER(bool, uses_shader_clock, {})
    /// BB_LAYER_MEMORY: some guest buffer goes through the page table (IsPagedBuffer).
    BB_X_MEMBER(bool, uses_paged_buffers, {})
    BB_X_MEMBER(bool, uses_group_quad, {})
    BB_X_MEMBER(bool, uses_group_shuffle, {})
    BB_X_MEMBER(bool, uses_group_ballot, {})
    BB_X_MEMBER(IR::Type, shared_types, {})
    BB_X_MEMBER(bool, uses_fp16, {})
    BB_X_MEMBER(bool, uses_fp64, {})
    BB_X_MEMBER(bool, uses_pack_10_11_11, {})
    BB_X_MEMBER(bool, uses_unpack_10_11_11, {})
    BB_X_MEMBER(bool, uses_buffer_int64_atomics, {})
    BB_X_MEMBER(bool, uses_shared_int64_atomics, {})
    BB_X_MEMBER(bool, stores_tess_level_outer, {})
    BB_X_MEMBER(bool, stores_tess_level_inner, {})
    BB_X_MEMBER(bool, translation_failed, {})
    /// The program's fetch shader did not decode when it was translated: the stage cannot have
    /// its vertex inputs, so the module is not used (the draw is skipped).
    BB_X_MEMBER(bool, fetch_shader_invalid, {})

    using InterpolationArray = std::array<Interpolation, IR::NumParams>;
    BB_X_MEMBER(InterpolationArray, fs_interpolation, {})

    Info() = default;
    // Members are initialized in declaration order (user_data before pgm_base); both take
    // independent values from params, so the order carries no meaning.
    Info(HwStage stage, SwStage language_stage, ShaderParams params)
        : InfoPersistent(stage, language_stage, params.hash), user_data{params.user_data},
          pgm_base{params.Base()} {}

    /// User data of this stage as a draw saw it. The GPU command thread refreshes
    /// user_data/flattened_ud_buf for every draw it decodes, while the draw recording thread
    /// (vk_draw_pipe.h) may still work on an earlier draw: that thread installs snapshots here.
    struct UdSnapshot {
        const Info* info;
        const u32* user_data;
        u32 user_data_size;
        const u32* flat;
        u32 flat_size;
        VAddr pgm_base;
    };
    static constexpr u32 MaxUdSnapshots = 6;
    static inline thread_local constinit UdSnapshot ud_snapshots[MaxUdSnapshots]{};
    static inline thread_local constinit u32 num_ud_snapshots = 0;
    /// Bumped whenever this thread's snapshot table is rewritten (raster_pipe): the cached
    /// lookup below is valid only for one table state.
    static inline thread_local u32 ud_snapshot_epoch = 0;

    /// The bind of one stage calls UserData(), FlatUserData() and ProgramBase() several times,
    /// and a linear scan of up to six records was a visible part of the draw cost: the last
    /// lookup is reused while the snapshot table stays the same.
    const UdSnapshot* Snapshot() const noexcept {
        static thread_local const Info* cached_info = nullptr;
        static thread_local u32 cached_epoch = ~0u;
        static thread_local const UdSnapshot* cached{};
        if (cached_epoch == ud_snapshot_epoch && cached_info == this) {
            return cached;
        }
        const UdSnapshot* found = nullptr;
        for (u32 i = 0; i < num_ud_snapshots; i++) {
            const UdSnapshot& candidate = ud_snapshots[i];
            if (candidate.info != this) {
                continue;
            }
            found = &candidate;
            break;
        }
        cached_info = this;
        cached_epoch = ud_snapshot_epoch;
        cached = found;
        return found;
    }
    std::span<const u32> UserData() const noexcept {
        if (const auto* s = Snapshot(); s != nullptr) {
            return {s->user_data, s->user_data_size};
        }
        return user_data;
    }
    std::span<const u32> FlatUserData() const noexcept {
        if (const auto* s = Snapshot(); s != nullptr) {
            return {s->flat, s->flat_size};
        }
        return flattened_ud_buf;
    }

    VAddr ProgramBase() const noexcept {
        if (const auto* s = Snapshot(); s != nullptr) {
            return s->pgm_base;
        }
        return pgm_base;
    }

    template <typename T>
    inline T ReadUdSharp(u32 sharp_idx) const noexcept {
        const auto flat = FlatUserData();
        return *reinterpret_cast<const T*>(flat.data() + sharp_idx);
    }

    /// A value at `dword_offset` of the table the user data pointer at `ptr_index` points to
    /// (of the user data itself for NumScalarRegs).
    template <typename T>
    T ReadUdReg(u32 ptr_index, u32 dword_offset) const noexcept {
        T result{};
        const auto regs = UserData();
        const u32* table = regs.data();
        if (ptr_index == IR::NumScalarRegs) {
            if (dword_offset > regs.size()) {
                return result;
            }
            const size_t bytes_left = (regs.size() - dword_offset) * sizeof(u32);
            if (sizeof(T) > bytes_left) {
                return result;
            }
        } else {
            const size_t count = regs.size();
            if (ptr_index >= count || count - ptr_index < 2) {
                return result;
            }
            std::memcpy(&table, regs.data() + ptr_index, sizeof(table));
            table = reinterpret_cast<const u32*>(VAddr(table) & 0xFFFFFFFFFFFFULL);
            // Missing vertex tables can follow a failed game allocation. Like an unavailable
            // SRT load, a null table supplies an empty descriptor, never a host read at +offset.
            if (table == nullptr) {
                return result;
            }
            if (guest_read_hook != nullptr) {
                guest_read_hook(table + dword_offset, sizeof(T));
            }
        }
        std::memcpy(&result, table + dword_offset, sizeof(T));
        return result;
    }

    /// Whether a v2 module of this stage reads its user data from PushData::ud_regs: the
    /// vertex-slot program (vertex, local or export) and the fragment program. The hull, domain
    /// and geometry modules read their flat record through Set 0 instead.
    bool V2PacksUserData() const noexcept {
        return sw_stage == SwStage::Vertex || sw_stage == SwStage::Fragment;
    }

    /// Copies the user data registers the shader reads into the push data.
    void PushUd(Backend::Bindings& bnd, PushData& push) const {
        const auto ud = UserData();
        u32 pending = ud_mask.mask;
        while (pending != 0) {
            const u32 reg_index = static_cast<u32>(std::countr_zero(pending));
            const u32 slot = Backend::TakeSlot(bnd.user_data);
            ASSERT(slot < NUM_USER_DATA_REGS && reg_index < NUM_USER_DATA_REGS);
            pending &= pending - 1;
            push.ud_regs[slot] = ud[reg_index];
        }
    }

    void AddBindings(Backend::Bindings& bnd) const {
        Backend::SkipSlots(bnd.buffer, u32(buffers.size()));
        bnd.unified += buffers.size() + (images.size() + samplers.size());
        Backend::SkipSlots(bnd.user_data, ud_mask.NumRegs());
    }

    /// The flat user data for the current draw: the registers, then what the SRT walker copies.
    void RefreshFlatBuf() {
        if (flat_buf_replay != nullptr) {
            flattened_ud_buf.assign(flat_buf_replay->begin(), flat_buf_replay->end());
            return;
        }
        if (flat_buf_provider != nullptr && flat_buf_provider(*this, flattened_ud_buf)) {
            return;
        }
        flattened_ud_buf.resize(srt_info.flattened_bufsize_dw);
        ASSERT(user_data.size() <= NUM_USER_DATA_REGS);
        std::copy(user_data.begin(), user_data.end(), flattened_ud_buf.begin());
        const auto walker = srt_info.walker_func;
        if (walker) {
            walker(user_data.data(), flattened_ud_buf.data());
        }
    }

    void ReadTessConstantBuffer(TessellationDataConstantBuffer& tess_constants) const {
        const s32 dword_offset = tess_consts_dword_offset;
        ASSERT(dword_offset >= 0); // (found by the tessellation pass)
        const u32 ptr_reg = static_cast<u32>(tess_consts_ptr_base);
        auto buf = ReadUdReg<::Gcn::Buffer>(ptr_reg, static_cast<u32>(dword_offset));
        const VAddr address = buf.base_address;
        if (guest_read_hook != nullptr) {
            guest_read_hook(reinterpret_cast<const void*>(address), sizeof(tess_constants));
        }
        std::memcpy(&tess_constants, reinterpret_cast<TessellationDataConstantBuffer*>(address),
                    sizeof(tess_constants));
    }

    void Serialize(Serialization::Archive&) const;
    bool Deserialize(Serialization::Archive&);
};
BINE_PS4_ENUM_FLAG_OPERATORS(Info::ReadConstType)

} // namespace Shader
