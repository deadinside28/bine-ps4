// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport capture: the compact, versioned `.binecap` container. One file holds one or more
// records of what the game asked the GPU to run: a GCN program, its stage and hash, the packed
// user data, the MRT formats, the V#/T#/S# descriptors the draw binds and small constant-buffer
// slices. The replay CLI (`tools/bine_replay.cpp`) translates the records with the v2 compiler
// without the game, the guest image or a Vulkan device.
//
// The format is little-endian and self-checking: a 40-byte header (magic, version, record count,
// payload size and its XXH3-64) precedes the payload. A deserializer validates every length and
// count before it allocates, so a truncated or edited file is a refusal, never a crash.
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.h"

namespace BineCap {

/// "BINECAP\0": the eight bytes every file starts with.
inline constexpr std::array<u8, 8> Magic{'B', 'I', 'N', 'E', 'C', 'A', 'P', '\0'};
inline constexpr u32 Version = 1;
inline constexpr u32 HeaderSize = 40;
inline constexpr u32 MaxUserDataDwords = 16;
inline constexpr u32 MaxCodeDwords = 1u << 20; // 4 MiB of GCN code per record
inline constexpr u32 MaxRecords = 4096;
inline constexpr u32 MaxDescriptors = 256;
inline constexpr u32 MaxConstantSlices = 32;
inline constexpr u32 MaxSliceBytes = 4096;
inline constexpr u32 ColorTargets = 8;
/// A file larger than this is not one of ours (or is a hostile allocation request).
inline constexpr u64 MaxFileBytes = 256ull << 20;

enum class Stage : u8 { Vertex, Pixel, Compute, Geometry, Hull, Domain };

enum class DescriptorKind : u8 { Buffer, Image, Sampler };

[[nodiscard]] const char* StageName(Stage stage) noexcept;
[[nodiscard]] const char* DescriptorKindName(DescriptorKind kind) noexcept;
/// "vs", "ps", "cs", "gs", "hs", "ds" (case-insensitive), and the GCN spellings "vertex" etc.
[[nodiscard]] bool ParseStage(std::string_view text, Stage& out) noexcept;

/// One MRT format from the draw state: the raw GCN dfmt/nfmt plus the export conversion.
struct ColorFormat {
    u8 data_format = 0;
    u8 num_format = 0;
    u8 num_conversion = 0;
    u8 export_format = 0;

    [[nodiscard]] bool operator==(const ColorFormat&) const noexcept = default;
};

/// A descriptor as a draw binds it, with the SGPR root it occupies. Buffer/Sampler are four
/// dwords, Image (T#) is eight; `dword_count` records what was captured.
struct Descriptor {
    DescriptorKind kind = DescriptorKind::Buffer;
    u8 dword_count = 0;
    u16 reserved = 0;
    u32 reg = 0;
    std::array<u32, 8> dwords{};

    [[nodiscard]] bool operator==(const Descriptor&) const noexcept = default;
};

/// A small, captured piece of a constant/uniform buffer, for checking the motion plan's camera
/// matrix against the data the draw actually read.
struct ConstantSlice {
    u32 slot = 0;   ///< plan resource slot or captured buffer index
    u32 offset = 0; ///< byte offset of `bytes[0]` in that buffer
    std::vector<u8> bytes;

    [[nodiscard]] bool operator==(const ConstantSlice&) const = default;
};

struct Record {
    Stage stage = Stage::Pixel;
    u64 hash = 0; ///< the program hash the game's cache keys on
    std::vector<u32> code; ///< GCN bytecode words
    std::vector<u32> user_data; ///< packed SGPR user data (at most MaxUserDataDwords)
    u32 subgroup_size = 64; ///< 0: unknown (the CLI replays with the runtime's 64)
    u32 user_data_mask = 0;
    bool user_data_vertex = false;
    std::array<ColorFormat, ColorTargets> color_formats{};
    std::vector<Descriptor> descriptors;
    std::vector<ConstantSlice> constants;

    [[nodiscard]] bool operator==(const Record&) const = default;
};

struct File {
    std::vector<Record> records;

    [[nodiscard]] bool operator==(const File&) const = default;
};

/// Serialization. `Serialize` validates the limits above and returns false with a reason; it
/// never emits a file the loader would reject.
[[nodiscard]] bool Serialize(const File& file, std::vector<u8>& out, std::string* error = nullptr);
[[nodiscard]] bool Deserialize(std::span<const u8> data, File& out, std::string* error = nullptr);
[[nodiscard]] bool Save(const std::string& path, const File& file, std::string* error = nullptr);
[[nodiscard]] bool Load(const std::string& path, File& out, std::string* error = nullptr);

/// The header fields a caller may want to print without keeping the payload.
struct Header {
    u32 version = 0;
    u32 record_count = 0;
    u64 payload_size = 0;
    u64 payload_hash = 0;
};
[[nodiscard]] bool ReadHeader(std::span<const u8> data, Header& out, std::string* error = nullptr);

} // namespace BineCap
