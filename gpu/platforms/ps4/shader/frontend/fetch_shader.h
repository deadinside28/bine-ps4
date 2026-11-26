// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader translator: the fetch shader a vertex shader calls (S_SWAPPC_B64) to load its
// vertex attributes. Its loads are parsed back into the attribute list (V# location, destination
// VGPRs, instancing, typed format), which become vertex input attributes on the host.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "platform/ps4_core_api.h"
#include "shader/info.h"

namespace Serialization {
struct Archive;
struct Reader;
struct Writer;
}

namespace Shader::Gcn {

struct VertexAttribute {
    /// The index VGPR the load uses: v0 is the vertex index, v1/v2 the instance index over step
    /// rate 0/1, v3 the plain instance index.
    enum InstanceIdType : std::uint8_t {
        None = 0x0,
        OverStepRate0 = 0x1,
        OverStepRate1 = 0x2,
        Plain = 0x3,
    };

    std::uint8_t semantic;      ///< input attribute index (in load order)
    std::uint8_t dest_vgpr;     ///< first VGPR loaded
    std::uint8_t num_elements;  ///< components loaded
    std::uint8_t sgpr_base;     ///< the user data SGPR pair holding the V# table pointer
    std::uint8_t dword_offset;  ///< the V#'s dword offset in that table
    std::uint8_t instance_data; ///< InstanceIdType
    std::uint8_t inst_offset;   ///< the load's byte offset
    std::uint8_t data_format{}; ///< typed loads (TBUFFER): the instruction's format
    std::uint8_t num_format{};

    InstanceIdType GetStepRate() const {
        return InstanceIdType(instance_data);
    }

    /// The attribute's V#, with the load's offset and typed format applied.
    constexpr ::Gcn::Buffer GetSharp(const Shader::Info& bine_info) const noexcept {
        auto bine_buffer = bine_info.ReadUdReg<::Gcn::Buffer>(sgpr_base, dword_offset);
        bine_buffer.base_address += inst_offset;
        if (data_format) {
            bine_buffer.data_format = data_format;
            bine_buffer.num_format = num_format;
        }
        return bine_buffer;
    }

    bool operator==(const VertexAttribute& bine_other) const {
        return semantic == bine_other.semantic && dest_vgpr == bine_other.dest_vgpr &&
               num_elements == bine_other.num_elements && sgpr_base == bine_other.sgpr_base &&
               dword_offset == bine_other.dword_offset && instance_data == bine_other.instance_data;
    }
};

struct FetchShaderData {
    u32 size = 0U; ///< code bytes up to and including S_SETPC_B64
    std::vector<VertexAttribute> attributes{};
    std::int8_t vertex_offset_sgpr = -1;   ///< SGPR the fetch shader adds to v0 (base vertex), or -1
    std::int8_t instance_offset_sgpr = -1; ///< SGPR added to v3 (base instance), or -1

    bool operator==(const FetchShaderData& bine_other) const {
        return attributes == bine_other.attributes && vertex_offset_sgpr == bine_other.vertex_offset_sgpr &&
               instance_offset_sgpr == bine_other.instance_offset_sgpr;
    }

    void Serialize(Serialization::Archive& bine_ar) const;
    bool Deserialize(Serialization::Archive& bine_buffer);
};

/// The fetch shader's code (its address is in the user data SGPR pair at `sgpr_base`).
const u32* GetFetchShaderCode(const Info& bine_info, u32 bine_sgprBase);

/// Its length in dwords through the s_setpc_b64; 0 when the code is not a fetch shader the
/// decoder knows (garbage, SDWA/DPP, or no s_setpc_b64 within 512 dwords). Never stops the port:
/// the fetch shader is guest memory the game may still be filling.
u32 FetchShaderDwords(const u32* bine_code);

std::optional<FetchShaderData> ParseFetchShader(const Shader::Info& bine_info);

/// bbport BB_FAST_FETCH_CACHE (default on): whether a parse of this fetch shader that still holds
/// (its range's ChunkEpoch stamp, else the remembered words) is cached on this thread; no decode.
/// False: the caller runs its own check, as before.
bool VerifyFetchShaderCached(const u32* bine_code);

/// bbport: ParseFetchShader without the copy: the calling thread's cached parse, valid until its
/// next parse; null without a fetch shader.
const FetchShaderData* ParseFetchShaderRef(const Shader::Info& bine_info);

} // namespace Shader::Gcn
