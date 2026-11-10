// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture/btrace.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <utility>

#include <xxhash.h>

namespace BineTrace {

namespace {

class Writer {
public:
    std::vector<u8> bytes;

    void Raw(const void* data, size_t size) {
        const auto* first = static_cast<const u8*>(data);
        bytes.insert(bytes.end(), first, first + size);
    }
    void U8(u8 value) { bytes.push_back(value); }
    void U32(u32 value) {
        for (u32 shift = 0; shift < 32; shift += 8) {
            U8(u8(value >> shift));
        }
    }
    void U64(u64 value) {
        for (u32 shift = 0; shift < 64; shift += 8) {
            U8(u8(value >> shift));
        }
    }
    void Str(std::string_view value) {
        U32(u32(value.size()));
        if (!value.empty()) {
            Raw(value.data(), value.size());
        }
    }
};

class Reader {
public:
    explicit Reader(std::span<const u8> data) : data_(data) {}

    [[nodiscard]] bool ok() const noexcept { return error_.empty(); }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }
    [[nodiscard]] size_t remaining() const noexcept { return data_.size() - at_; }

    bool Raw(void* out, size_t size) {
        if (size > remaining()) {
            return Fail("truncated section");
        }
        std::memcpy(out, data_.data() + at_, size);
        at_ += size;
        return true;
    }
    bool U8(u8& value) { return Raw(&value, sizeof(value)); }
    bool U32(u32& value) {
        value = 0;
        for (u32 shift = 0; shift < 32; shift += 8) {
            u8 byte = 0;
            if (!U8(byte)) {
                return false;
            }
            value |= u32(byte) << shift;
        }
        return true;
    }
    bool U64(u64& value) {
        value = 0;
        for (u32 shift = 0; shift < 64; shift += 8) {
            u8 byte = 0;
            if (!U8(byte)) {
                return false;
            }
            value |= u64(byte) << shift;
        }
        return true;
    }
    bool Str(std::string& value) {
        u32 size = 0;
        if (!U32(size)) {
            return false;
        }
        if (size > MaxStringBytes) {
            return Fail("string is larger than 4096 bytes");
        }
        if (size > remaining()) {
            return Fail("string is truncated");
        }
        value.resize(size);
        return size == 0 || Raw(value.data(), size);
    }
    bool Bytes(size_t size, std::vector<u8>& value) {
        if (size > remaining()) {
            return Fail("byte block is truncated");
        }
        value.resize(size);
        return size == 0 || Raw(value.data(), size);
    }

    bool Fail(std::string message) {
        if (error_.empty()) {
            error_ = "offset " + std::to_string(at_) + ": " + std::move(message);
        }
        return false;
    }

private:
    std::span<const u8> data_;
    size_t at_ = 0;
    std::string error_;
};

bool CheckString(const std::string& value, const char* what, std::string* error) {
    if (value.size() > MaxStringBytes) {
        if (error != nullptr) {
            *error = std::string(what) + " is larger than 4096 bytes";
        }
        return false;
    }
    return true;
}

bool CheckEnvironment(const Environment& environment, std::string* error) {
    if (!CheckString(environment.gpu_name, "GPU name", error) ||
        !CheckString(environment.bine_version, "bine version", error) ||
        !CheckString(environment.git_hash, "git hash", error)) {
        return false;
    }
    if (environment.switches.size() > MaxSwitches) {
        if (error != nullptr) {
            *error = "more than 256 BB_* switches";
        }
        return false;
    }
    for (const Switch& entry : environment.switches) {
        if (entry.name.empty()) {
            if (error != nullptr) {
                *error = "a switch has an empty name";
            }
            return false;
        }
        if (!CheckString(entry.name, "switch name", error) ||
            !CheckString(entry.value, "switch value", error)) {
            return false;
        }
    }
    return true;
}

bool CheckImage(const ReferenceImage& image, std::string* error) {
    const auto fail = [error](const char* message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (image.format != PixelFormat::RGBA8) {
        return fail("only RGBA8 reference images are supported");
    }
    if (image.width == 0 || image.height == 0 || image.width > MaxReferenceDimension ||
        image.height > MaxReferenceDimension) {
        return fail("reference image dimensions are out of range");
    }
    const u64 raw_size = u64(image.width) * image.height * 4;
    if (raw_size > MaxReferenceBytes) {
        return fail("reference image is larger than 16 MiB");
    }
    if (image.pixels.size() != raw_size) {
        return fail("reference image pixels do not match its dimensions");
    }
    if (!CheckString(image.name, "reference image name", error)) {
        return false;
    }
    return true;
}

void WriteEnvironment(Writer& out, const Environment& environment) {
    out.U32(environment.vendor_id);
    out.U32(environment.device_id);
    out.U32(environment.driver_version);
    out.Str(environment.gpu_name);
    out.Str(environment.bine_version);
    out.Str(environment.git_hash);
    out.U32(u32(environment.switches.size()));
    for (const Switch& entry : environment.switches) {
        out.Str(entry.name);
        out.Str(entry.value);
    }
}

bool ReadEnvironment(Reader& in, Environment& environment) {
    if (!in.U32(environment.vendor_id) || !in.U32(environment.device_id) ||
        !in.U32(environment.driver_version) || !in.Str(environment.gpu_name) ||
        !in.Str(environment.bine_version) || !in.Str(environment.git_hash)) {
        return false;
    }
    u32 count = 0;
    if (!in.U32(count) || count > MaxSwitches) {
        return in.Fail("more than 256 BB_* switches");
    }
    environment.switches.resize(count);
    for (Switch& entry : environment.switches) {
        if (!in.Str(entry.name) || !in.Str(entry.value)) {
            return false;
        }
        if (entry.name.empty()) {
            return in.Fail("a switch has an empty name");
        }
    }
    return true;
}

void WriteFrame(Writer& out, const Frame& frame) {
    out.U64(frame.frame_number);
    out.U64(frame.fps_x100);
    out.U64(frame.draws);
    out.U64(frame.v2_draws);
    out.U64(frame.stage_a_us_x100);
    out.U64(frame.stage_b_us_x100);
    out.U64(frame.vram_used_mb);
    out.U64(frame.ring_submits);
    out.U64(frame.ring_waits);
    out.U64(frame.gpu_waits);
}

bool ReadFrame(Reader& in, Frame& frame) {
    return in.U64(frame.frame_number) && in.U64(frame.fps_x100) && in.U64(frame.draws) &&
           in.U64(frame.v2_draws) && in.U64(frame.stage_a_us_x100) &&
           in.U64(frame.stage_b_us_x100) && in.U64(frame.vram_used_mb) &&
           in.U64(frame.ring_submits) && in.U64(frame.ring_waits) && in.U64(frame.gpu_waits);
}

/// PackBits: control 0..127 is a literal run of control+1 bytes, 129..255 repeats the next byte
/// 257-control times (2..128), 128 is unused. Deterministic and dependency-free; the writer uses
/// it only when it actually shrinks the image.
std::vector<u8> PackBits(std::span<const u8> input) {
    std::vector<u8> out;
    out.reserve(input.size() + input.size() / 128 + 2);
    size_t at = 0;
    while (at < input.size()) {
        size_t run = 1;
        while (at + run < input.size() && input[at + run] == input[at] && run < 128) {
            ++run;
        }
        if (run >= 2) {
            out.push_back(u8(257 - run));
            out.push_back(input[at]);
            at += run;
            continue;
        }
        const size_t start = at;
        size_t length = 1;
        ++at;
        while (at < input.size() && length < 128) {
            if (at + 1 < input.size() && input[at] == input[at + 1]) {
                break; // the next encoder pass takes this run
            }
            ++at;
            ++length;
        }
        out.push_back(u8(length - 1));
        out.insert(out.end(), input.begin() + std::ptrdiff_t(start),
                   input.begin() + std::ptrdiff_t(start + length));
    }
    return out;
}

bool UnpackBits(std::span<const u8> input, size_t expected, std::vector<u8>& out,
                std::string& error) {
    out.clear();
    out.reserve(expected);
    size_t at = 0;
    while (at < input.size()) {
        const u8 control = input[at++];
        if (control < 128) {
            const size_t length = size_t(control) + 1;
            if (length > input.size() - at) {
                error = "pack-bits literal run is truncated";
                return false;
            }
            if (out.size() + length > expected) {
                error = "pack-bits literal run overflows the image";
                return false;
            }
            out.insert(out.end(), input.begin() + std::ptrdiff_t(at),
                       input.begin() + std::ptrdiff_t(at + length));
            at += length;
        } else if (control > 128) {
            const size_t length = size_t(257 - control);
            if (at >= input.size()) {
                error = "pack-bits repeat run has no value";
                return false;
            }
            if (out.size() + length > expected) {
                error = "pack-bits repeat run overflows the image";
                return false;
            }
            out.insert(out.end(), length, input[at++]);
        } else {
            error = "pack-bits no-op control byte";
            return false;
        }
    }
    if (out.size() != expected) {
        error = "pack-bits stream does not fill the image";
        return false;
    }
    return true;
}

bool CheckImageSize(u32 width, u32 height, std::string& error) {
    if (width == 0 || height == 0 || width > MaxReferenceDimension ||
        height > MaxReferenceDimension) {
        error = "reference image dimensions are out of range";
        return false;
    }
    if (u64(width) * height * 4 > MaxReferenceBytes) {
        error = "reference image is larger than 16 MiB";
        return false;
    }
    return true;
}

bool ReadImages(Reader& in, std::vector<ReferenceImage>& images) {
    u32 count = 0;
    if (!in.U32(count) || count > MaxReferenceImages) {
        return in.Fail("more than 16 reference images");
    }
    images.resize(count);
    for (ReferenceImage& image : images) {
        u32 width = 0, height = 0, format = 0, encoding = 0, name_size = 0, reserved = 0;
        u64 pixel_hash = 0, data_size = 0;
        if (!in.U32(width) || !in.U32(height) || !in.U32(format) || !in.U32(encoding) ||
            !in.U32(name_size) || !in.U32(reserved) || !in.U64(pixel_hash) ||
            !in.U64(data_size)) {
            return false;
        }
        if (reserved != 0) {
            return in.Fail("reference image reserved field is not zero");
        }
        std::string error;
        if (!CheckImageSize(width, height, error)) {
            return in.Fail(error);
        }
        if (format != u32(PixelFormat::RGBA8)) {
            return in.Fail("unsupported reference image format");
        }
        if (encoding != u32(Encoding::Raw) && encoding != u32(Encoding::PackBits)) {
            return in.Fail("unsupported reference image encoding");
        }
        if (name_size > MaxStringBytes || name_size > in.remaining()) {
            return in.Fail("reference image name is out of range");
        }
        if (data_size > MaxReferenceBytes || data_size > in.remaining()) {
            return in.Fail("reference image data is out of range");
        }
        image.width = width;
        image.height = height;
        image.format = PixelFormat::RGBA8;
        image.pixel_hash = pixel_hash;
        image.name.resize(name_size);
        if (name_size != 0 && !in.Raw(image.name.data(), name_size)) {
            return false;
        }
        std::vector<u8> data;
        if (!in.Bytes(size_t(data_size), data)) {
            return false;
        }
        const size_t raw_size = size_t(width) * height * 4;
        if (encoding == u32(Encoding::Raw)) {
            if (data_size != raw_size) {
                return in.Fail("raw reference image has the wrong size");
            }
            image.pixels = std::move(data);
        } else {
            std::string unpack_error;
            if (!UnpackBits(data, raw_size, image.pixels, unpack_error)) {
                return in.Fail(unpack_error);
            }
        }
        if (PixelHash(image.pixels) != pixel_hash) {
            return in.Fail("reference image checksum mismatch");
        }
    }
    return true;
}

void WriteImages(Writer& out, const std::vector<ReferenceImage>& images) {
    out.U32(u32(images.size()));
    for (const ReferenceImage& image : images) {
        const std::vector<u8> packed = PackBits(image.pixels);
        const bool use_packed = packed.size() < image.pixels.size();
        const std::vector<u8>& data = use_packed ? packed : image.pixels;
        out.U32(image.width);
        out.U32(image.height);
        out.U32(u32(PixelFormat::RGBA8));
        out.U32(u32(use_packed ? Encoding::PackBits : Encoding::Raw));
        out.U32(u32(image.name.size()));
        out.U32(0); // reserved
        out.U64(PixelHash(image.pixels));
        out.U64(u64(data.size()));
        if (!image.name.empty()) {
            out.Raw(image.name.data(), image.name.size());
        }
        if (!data.empty()) {
            out.Raw(data.data(), data.size());
        }
    }
}

struct BuiltSection {
    Section tag;
    std::vector<u8> payload;
};

} // namespace

u64 PixelHash(std::span<const u8> rgba) {
    return rgba.empty() ? 0 : XXH3_64bits(rgba.data(), rgba.size());
}

bool ReadHeader(std::span<const u8> data, Header& out, std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (data.size() < HeaderSize) {
        return fail("file is shorter than the 48-byte header");
    }
    if (!std::equal(Magic.begin(), Magic.end(), data.begin())) {
        return fail("bad magic (expected BTRACE)");
    }
    Reader in(data);
    std::array<u8, 8> magic{};
    u32 header_size = 0, flags = 0;
    u64 reserved = 0;
    if (!in.Raw(magic.data(), magic.size()) || !in.U32(out.version) ||
        !in.U32(header_size) || !in.U32(flags) || !in.U32(out.section_count) ||
        !in.U64(out.payload_size) || !in.U64(out.payload_hash) || !in.U64(reserved)) {
        return fail("truncated header");
    }
    if (out.version != Version) {
        return fail("unsupported version " + std::to_string(out.version));
    }
    if (header_size != HeaderSize) {
        return fail("unsupported header size");
    }
    if (flags != 0) {
        return fail("unknown header flags");
    }
    if (reserved != 0) {
        return fail("unknown header reserved field");
    }
    if (out.section_count == 0 || out.section_count > MaxSections) {
        return fail("section count is out of range");
    }
    if (out.payload_size != data.size() - HeaderSize) {
        return fail("payload size does not match the file");
    }
    if (XXH3_64bits(data.data() + HeaderSize, size_t(out.payload_size)) != out.payload_hash) {
        return fail("payload checksum mismatch");
    }
    return true;
}

bool Serialize(const File& file, std::vector<u8>& out, std::string* error) {
    out.clear();
    std::vector<BuiltSection> sections;
    if (file.environment.has_value()) {
        if (!CheckEnvironment(*file.environment, error)) {
            return false;
        }
        Writer writer;
        WriteEnvironment(writer, *file.environment);
        sections.push_back({Section::Environment, std::move(writer.bytes)});
    }
    if (file.frame.has_value()) {
        Writer writer;
        WriteFrame(writer, *file.frame);
        sections.push_back({Section::Frame, std::move(writer.bytes)});
    }
    if (!file.shaders.records.empty()) {
        std::vector<u8> capture;
        std::string shader_error;
        if (!BineCap::Serialize(file.shaders, capture, &shader_error)) {
            if (error != nullptr) {
                *error = "shader capture: " + shader_error;
            }
            return false;
        }
        sections.push_back({Section::Shaders, std::move(capture)});
    }
    if (!file.images.empty()) {
        if (file.images.size() > MaxReferenceImages) {
            if (error != nullptr) {
                *error = "more than 16 reference images";
            }
            return false;
        }
        for (const ReferenceImage& image : file.images) {
            if (!CheckImage(image, error)) {
                return false;
            }
        }
        Writer writer;
        WriteImages(writer, file.images);
        sections.push_back({Section::References, std::move(writer.bytes)});
    }
    if (sections.empty()) {
        if (error != nullptr) {
            *error = "a .btrace holds at least one section";
        }
        return false;
    }
    if (sections.size() > MaxSections) {
        if (error != nullptr) {
            *error = "more than 16 sections";
        }
        return false;
    }

    u64 total = HeaderSize;
    for (const BuiltSection& section : sections) {
        total += 16 + u64(section.payload.size());
        if (total > MaxFileBytes) {
            if (error != nullptr) {
                *error = "trace is larger than 256 MiB";
            }
            return false;
        }
    }
    Writer payload;
    for (const BuiltSection& section : sections) {
        payload.U32(u32(section.tag));
        payload.U32(0); // reserved
        payload.U64(u64(section.payload.size()));
        if (!section.payload.empty()) {
            payload.Raw(section.payload.data(), section.payload.size());
        }
    }

    Writer header;
    header.Raw(Magic.data(), Magic.size());
    header.U32(Version);
    header.U32(HeaderSize);
    header.U32(0); // flags
    header.U32(u32(sections.size()));
    header.U64(u64(payload.bytes.size()));
    header.U64(XXH3_64bits(payload.bytes.data(), payload.bytes.size()));
    header.U64(0); // reserved
    if (header.bytes.size() != HeaderSize) {
        if (error != nullptr) {
            *error = "internal header size mismatch";
        }
        return false;
    }
    out = std::move(header.bytes);
    out.insert(out.end(), payload.bytes.begin(), payload.bytes.end());
    return true;
}

namespace {

bool DeserializeImpl(std::span<const u8> data, File& out, std::string* error) {
    if (data.size() > MaxFileBytes) {
        if (error != nullptr) {
            *error = "file size is out of range";
        }
        return false;
    }
    Header header;
    if (!ReadHeader(data, header, error)) {
        return false;
    }
    Reader in(data.subspan(HeaderSize));
    bool seen[5] = {};
    for (u32 index = 0; index < header.section_count; ++index) {
        u32 tag = 0, reserved = 0;
        u64 size = 0;
        if (!in.U32(tag) || !in.U32(reserved) || !in.U64(size)) {
            if (error != nullptr) {
                *error = in.error();
            }
            return false;
        }
        if (reserved != 0) {
            if (error != nullptr) {
                *error = "section reserved field is not zero";
            }
            return false;
        }
        if (size > in.remaining()) {
            if (error != nullptr) {
                *error = "section size is out of range";
            }
            return false;
        }
        std::vector<u8> payload;
        payload.resize(size_t(size));
        if (size != 0 && !in.Raw(payload.data(), size_t(size))) {
            if (error != nullptr) {
                *error = in.error();
            }
            return false;
        }
        Reader section(payload);
        bool ok = true;
        bool known = true;
        bool consumed = true;
        switch (Section(tag)) {
        case Section::Environment:
            if (seen[u32(Section::Environment)]) {
                if (error != nullptr) {
                    *error = "duplicate environment section";
                }
                return false;
            }
            seen[u32(Section::Environment)] = true;
            out.environment.emplace();
            ok = ReadEnvironment(section, *out.environment);
            break;
        case Section::Frame:
            if (seen[u32(Section::Frame)]) {
                if (error != nullptr) {
                    *error = "duplicate frame section";
                }
                return false;
            }
            seen[u32(Section::Frame)] = true;
            out.frame.emplace();
            ok = ReadFrame(section, *out.frame);
            break;
        case Section::Shaders:
            if (seen[u32(Section::Shaders)]) {
                if (error != nullptr) {
                    *error = "duplicate shader section";
                }
                return false;
            }
            seen[u32(Section::Shaders)] = true;
            ok = BineCap::Deserialize(payload, out.shaders, error);
            consumed = false; // BineCap validates its own payload and its end
            break;
        case Section::References:
            if (seen[u32(Section::References)]) {
                if (error != nullptr) {
                    *error = "duplicate reference image section";
                }
                return false;
            }
            seen[u32(Section::References)] = true;
            ok = ReadImages(section, out.images);
            break;
        default:
            known = false; // unknown section: skipped, the payload hash still covers it
            break;
        }
        if (!ok) {
            if (error != nullptr) {
                if (!section.ok()) {
                    *error = section.error();
                } else if (error->empty()) {
                    *error = "malformed section";
                }
            }
            out = File{};
            return false;
        }
        if (known && consumed && section.remaining() != 0) {
            if (error != nullptr) {
                *error = "trailing bytes in a section";
            }
            out = File{};
            return false;
        }
    }
    if (in.remaining() != 0) {
        if (error != nullptr) {
            *error = "trailing bytes after the last section";
        }
        out = File{};
        return false;
    }
    return true;
}

} // namespace

bool Deserialize(std::span<const u8> data, File& out, std::string* error) {
    File parsed;
    if (!DeserializeImpl(data, parsed, error)) {
        out = File{};
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool Save(const std::string& path, const File& file, std::string* error) {
    std::vector<u8> data;
    if (!Serialize(file, data, error)) {
        return false;
    }
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        if (error != nullptr) {
            *error = "cannot open " + path + " for writing";
        }
        return false;
    }
    stream.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    if (!stream) {
        if (error != nullptr) {
            *error = "failed to write " + path;
        }
        return false;
    }
    return true;
}

bool Load(const std::string& path, File& out, std::string* error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        if (error != nullptr) {
            *error = "cannot open " + path;
        }
        return false;
    }
    const std::streamoff size = stream.tellg();
    if (size <= 0 || u64(size) > MaxFileBytes) {
        if (error != nullptr) {
            *error = "file size is out of range";
        }
        return false;
    }
    std::vector<u8> data(static_cast<size_t>(size));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
    if (!stream) {
        if (error != nullptr) {
            *error = "failed to read " + path;
        }
        return false;
    }
    return Deserialize(data, out, error);
}

} // namespace BineTrace
