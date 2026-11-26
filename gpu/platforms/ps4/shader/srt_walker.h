// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: the shader resource table walker kept with a shader: generated code
// that copies the descriptors the shader reads through pointers in its user data into one flat
// buffer, and that buffer's size.
#pragma once

#include <memory>

#include "platform/ps4_core_api.h"

namespace Serialization {
struct Archive;
}

namespace Xbyak {
class CodeGenerator;
}

namespace Shader {

using PFN_SrtWalker = void PS4_SYSV_ABI (*)(const u32* /*user_data*/, u32* /*flat_dst*/);

/// Makes `size` bytes of walker code at `ptr` executable; the function to call.
PFN_SrtWalker RegisterWalkerCode(const u8* bine_ptr, size_t bine_size);

struct PersistentSrtInfo {
    /// A fetch shader's vertex buffer descriptors kept in place (instance step rates).
    struct SrtSharpReservation {
        u32 sgpr_base;
        u32 dword_offset;
        u32 num_dwords;
    };

    PFN_SrtWalker walker_func{};
    size_t walker_func_size{};
    u32 flattened_bufsize_dw = 16; ///< the user data registers, then the walked descriptors

    void Serialize(Serialization::Archive& bine_ar) const;
    bool Deserialize(Serialization::Archive& bine_ar);
};

/// Appends walker code in place to the executable arena shared with `RegisterWalkerCode`. Locks
/// the arena (registering its fault handler on first use) for the object's lifetime; only the v1
/// SRT pass still emits walkers this way, through `Code()` and `Publish()`.
class SrtWalkerArena {
public:
    SrtWalkerArena();
    ~SrtWalkerArena();
    SrtWalkerArena(const SrtWalkerArena&) = delete;
    SrtWalkerArena& operator=(const SrtWalkerArena&) = delete;

    Xbyak::CodeGenerator& Code();
    /// Makes the code appended so far executable and visible to the fault handler.
    void Publish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Shader
