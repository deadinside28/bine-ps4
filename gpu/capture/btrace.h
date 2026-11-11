// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport capture: the deterministic `.btrace` telemetry container. One file holds a slice of
// what the port observed around a frame: the GPU/driver environment, the frame's timing and
// queue counters, the shader draw records of a `.binecap` (gpu/capture/binecap.h) and optional
// reference micro-frames for a pixel compare. The format is little-endian and self-checking: a
// 48-byte header (magic, version, section count, payload size and its XXH3-64) precedes tagged
// sections. Every length and count is bounded before a buffer is allocated, so a truncated or
// edited file is a refusal, never a crash or an unbounded allocation.
//
// `Serialize` never emits a file `Deserialize` would reject; unknown section tags are skipped so
// a newer writer can add sections without breaking an older reader.
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "capture/binecap.h"
#include "common/types.h"

namespace BineTrace {

/// "BTRACE\0\0": the eight bytes every file starts with.
inline constexpr std::array<u8, 8> Magic{'B', 'T', 'R', 'A', 'C', 'E', '\0', '\0'};
inline constexpr u32 Version = 1;
inline constexpr u32 HeaderSize = 48;
inline constexpr u32 MaxSections = 16;
inline constexpr u32 MaxStringBytes = 4096;
inline constexpr u32 MaxSwitches = 256;
inline constexpr u32 MaxReferenceImages = 16;
inline constexpr u32 MaxReferenceDimension = 8192;
/// Raw RGBA8 bytes of one reference image. Compressed data is bounded by the same limit.
inline constexpr u32 MaxReferenceBytes = 16u << 20;
/// A trace larger than this is not one of ours (or is a hostile allocation request).
inline constexpr u64 MaxFileBytes = 256ull << 20;

/// Section tags in the payload. Unknown tags are skipped by the reader.
enum class Section : u32 {
    Environment = 1,
    Frame = 2,
    Shaders = 3,
    References = 4,
};

/// One non-default `BB_*` switch that was active when the frame was recorded.
struct Switch {
    std::string name;
    std::string value;

    [[nodiscard]] bool operator==(const Switch&) const = default;
};

/// What the frame ran on. The driver fields are the Vulkan physical-device properties verbatim.
struct Environment {
    u32 vendor_id = 0;
    u32 device_id = 0;
    u32 driver_version = 0;
    std::string gpu_name;
    std::string bine_version;
    std::string git_hash;
    std::vector<Switch> switches;

    [[nodiscard]] bool operator==(const Environment&) const = default;
};

/// The frame's timing/queue slice. Times are fixed-point hundredths of a microsecond so the
/// serialized bytes do not depend on the host's floating-point rounding.
struct Frame {
    u64 frame_number = 0;
    u64 fps_x100 = 0;
    u64 draws = 0;
    u64 v2_draws = 0;
    u64 stage_a_us_x100 = 0;
    u64 stage_b_us_x100 = 0;
    u64 vram_used_mb = 0;
    u64 ring_submits = 0;
    u64 ring_waits = 0;
    u64 gpu_waits = 0;

    [[nodiscard]] bool operator==(const Frame&) const = default;
};

enum class PixelFormat : u32 { RGBA8 = 0 };
enum class Encoding : u32 { Raw = 0, PackBits = 1 };

/// A small reference frame/tile for the regression compare. `pixels` is always raw RGBA8 in
/// memory; the serializer picks pack-bits or raw per image and records the choice in the file.
/// `pixel_hash` is derived: `Serialize` recomputes it from `pixels` and `Deserialize` verifies
/// it, so it is not part of equality.
struct ReferenceImage {
    std::string name;
    u32 width = 0;
    u32 height = 0;
    PixelFormat format = PixelFormat::RGBA8;
    u64 pixel_hash = 0;
    std::vector<u8> pixels;

    [[nodiscard]] bool operator==(const ReferenceImage& other) const {
        return name == other.name && width == other.width && height == other.height &&
               format == other.format && pixels == other.pixels;
    }
};

struct File {
    std::optional<Environment> environment;
    std::optional<Frame> frame;
    /// Empty when the trace carries no shader records; otherwise serialized as a nested
    /// `.binecap` section and validated by BineCap::Deserialize on load.
    BineCap::File shaders;
    std::vector<ReferenceImage> images;

    [[nodiscard]] bool operator==(const File&) const = default;
};

/// The header fields a caller may print without keeping the payload.
struct Header {
    u32 version = 0;
    u32 section_count = 0;
    u64 payload_size = 0;
    u64 payload_hash = 0;
};
[[nodiscard]] bool ReadHeader(std::span<const u8> data, Header& out, std::string* error = nullptr);

/// Serialization. `Serialize` validates every limit and returns false with a reason; it never
/// emits a file the loader would reject. The output is deterministic for equal `File`s.
[[nodiscard]] bool Serialize(const File& file, std::vector<u8>& out, std::string* error = nullptr);
[[nodiscard]] bool Deserialize(std::span<const u8> data, File& out, std::string* error = nullptr);
[[nodiscard]] bool Save(const std::string& path, const File& file, std::string* error = nullptr);
[[nodiscard]] bool Load(const std::string& path, File& out, std::string* error = nullptr);

/// XXH3-64 of raw RGBA8 pixels: what the container stores next to a reference image.
[[nodiscard]] u64 PixelHash(std::span<const u8> rgba);

} // namespace BineTrace
