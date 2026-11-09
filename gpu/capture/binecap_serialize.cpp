// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture/binecap.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <numeric>

#include <xxhash.h>

namespace BineCap {

namespace {

class Writer {
public:
    std::vector<u8> bytes;

    void Raw(const void* data, size_t size) {
        const auto* first = static_cast<const u8*>(data);
        bytes.insert(bytes.end(), first, first + size);
    }
    void U8(u8 value) { bytes.push_back(value); }
    void U16(u16 value) {
        U8(u8(value));
        U8(u8(value >> 8));
    }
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
};

class Reader {
public:
    explicit Reader(std::span<const u8> data) : data_(data) {}

    [[nodiscard]] bool ok() const noexcept { return error_.empty(); }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }
    [[nodiscard]] size_t remaining() const noexcept { return data_.size() - at_; }

    bool Raw(void* out, size_t size) {
        if (size > remaining()) {
            return Fail("truncated record");
        }
        std::memcpy(out, data_.data() + at_, size);
        at_ += size;
        return true;
    }
    bool U8(u8& value) { return Raw(&value, sizeof(value)); }
    bool U16(u16& value) {
        u8 low = 0, high = 0;
        if (!U8(low) || !U8(high)) {
            return false;
        }
        value = u16(u16(low) | (u16(high) << 8));
        return true;
    }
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

bool CheckRecord(const Record& record, std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (u32(record.stage) > u32(Stage::Domain)) {
        return fail("unknown stage");
    }
    if (record.code.empty() || record.code.size() > MaxCodeDwords) {
        return fail("GCN code size is out of range");
    }
    if (record.user_data.size() > MaxUserDataDwords) {
        return fail("user data has more than 16 dwords");
    }
    if (record.descriptors.size() > MaxDescriptors) {
        return fail("too many descriptors");
    }
    for (const Descriptor& descriptor : record.descriptors) {
        const u32 kind = u32(descriptor.kind);
        if (kind > u32(DescriptorKind::Sampler)) {
            return fail("unknown descriptor kind");
        }
        const u32 wanted = descriptor.kind == DescriptorKind::Image ? 8u : 4u;
        if (descriptor.dword_count != wanted) {
            return fail("descriptor dword count does not match its kind");
        }
    }
    if (record.constants.size() > MaxConstantSlices) {
        return fail("too many constant slices");
    }
    for (const ConstantSlice& slice : record.constants) {
        if (slice.bytes.size() > MaxSliceBytes) {
            return fail("constant slice is larger than 4096 bytes");
        }
    }
    for (const ColorFormat& format : record.color_formats) {
        if (format.data_format >= 64 || format.num_format >= 16) {
            return fail("MRT format is out of range");
        }
    }
    return true;
}

/// The exact number of payload bytes WriteRecord() emits for a valid record.
u64 RecordSize(const Record& record) {
    return 76 + 4ull * record.code.size() + 4ull * record.user_data.size() +
           40ull * record.descriptors.size() +
           std::accumulate(record.constants.begin(), record.constants.end(), u64(0),
                           [](u64 sum, const ConstantSlice& slice) {
                               return sum + 12u + slice.bytes.size();
                           });
}

void WriteRecord(Writer& out, const Record& record) {
    out.U8(u8(record.stage));
    out.U8(0);
    out.U16(0);
    out.U32(0);
    out.U64(record.hash);
    out.U32(u32(record.code.size()));
    for (const u32 word : record.code) {
        out.U32(word);
    }
    out.U32(u32(record.user_data.size()));
    for (const u32 word : record.user_data) {
        out.U32(word);
    }
    out.U32(record.subgroup_size);
    out.U32(record.user_data_mask);
    out.U8(record.user_data_vertex ? 1 : 0);
    out.U8(0);
    out.U16(0);
    for (const ColorFormat& format : record.color_formats) {
        out.U8(format.data_format);
        out.U8(format.num_format);
        out.U8(format.num_conversion);
        out.U8(format.export_format);
    }
    out.U32(u32(record.descriptors.size()));
    for (const Descriptor& descriptor : record.descriptors) {
        out.U8(u8(descriptor.kind));
        out.U8(descriptor.dword_count);
        out.U16(descriptor.reserved);
        out.U32(descriptor.reg);
        for (const u32 word : descriptor.dwords) {
            out.U32(word);
        }
    }
    out.U32(u32(record.constants.size()));
    for (const ConstantSlice& slice : record.constants) {
        out.U32(slice.slot);
        out.U32(slice.offset);
        out.U32(u32(slice.bytes.size()));
        if (!slice.bytes.empty()) {
            out.Raw(slice.bytes.data(), slice.bytes.size());
        }
    }
}

bool ReadRecord(Reader& in, Record& record) {
    u8 stage = 0, flags = 0, vertex = 0;
    u16 reserved16 = 0;
    u32 reserved32 = 0;
    if (!in.U8(stage) || stage > u32(Stage::Domain)) {
        return in.Fail("unknown stage");
    }
    record.stage = Stage(stage);
    if (!in.U8(flags) || !in.U16(reserved16) || !in.U32(reserved32) || !in.U64(record.hash)) {
        return false;
    }
    u32 count = 0;
    if (!in.U32(count) || count == 0 || count > MaxCodeDwords ||
        u64(count) * sizeof(u32) > in.remaining()) {
        return in.Fail("GCN code size is out of range");
    }
    record.code.resize(count);
    for (u32& word : record.code) {
        if (!in.U32(word)) {
            return false;
        }
    }
    if (!in.U32(count) || count > MaxUserDataDwords || u64(count) * sizeof(u32) > in.remaining()) {
        return in.Fail("user data has more than 16 dwords");
    }
    record.user_data.resize(count);
    for (u32& word : record.user_data) {
        if (!in.U32(word)) {
            return false;
        }
    }
    if (!in.U32(record.subgroup_size) || !in.U32(record.user_data_mask) || !in.U8(vertex) ||
        !in.U8(flags) || !in.U16(reserved16)) {
        return false;
    }
    record.user_data_vertex = vertex != 0;
    for (ColorFormat& format : record.color_formats) {
        if (!in.U8(format.data_format) || !in.U8(format.num_format) ||
            !in.U8(format.num_conversion) || !in.U8(format.export_format)) {
            return false;
        }
        if (format.data_format >= 64 || format.num_format >= 16) {
            return in.Fail("MRT format is out of range");
        }
    }
    if (!in.U32(count) || count > MaxDescriptors) {
        return in.Fail("too many descriptors");
    }
    record.descriptors.resize(count);
    for (Descriptor& descriptor : record.descriptors) {
        u8 kind = 0;
        if (!in.U8(kind) || kind > u32(DescriptorKind::Sampler) || !in.U8(descriptor.dword_count) ||
            !in.U16(descriptor.reserved) || !in.U32(descriptor.reg)) {
            return in.Fail("bad descriptor");
        }
        descriptor.kind = DescriptorKind(kind);
        const u32 wanted = descriptor.kind == DescriptorKind::Image ? 8u : 4u;
        if (descriptor.dword_count != wanted) {
            return in.Fail("descriptor dword count does not match its kind");
        }
        for (u32& word : descriptor.dwords) {
            if (!in.U32(word)) {
                return false;
            }
        }
    }
    if (!in.U32(count) || count > MaxConstantSlices) {
        return in.Fail("too many constant slices");
    }
    record.constants.resize(count);
    for (ConstantSlice& slice : record.constants) {
        u32 size = 0;
        if (!in.U32(slice.slot) || !in.U32(slice.offset) || !in.U32(size) ||
            size > MaxSliceBytes || size > in.remaining()) {
            return in.Fail("constant slice is out of range");
        }
        slice.bytes.resize(size);
        if (size != 0 && !in.Raw(slice.bytes.data(), size)) {
            return false;
        }
    }
    return true;
}

} // namespace
bool Serialize(const File& file, std::vector<u8>& out, std::string* error) {
    out.clear();
    if (file.records.empty() || file.records.size() > MaxRecords) {
        if (error != nullptr) {
            *error = "a .binecap holds 1 to 4096 records";
        }
        return false;
    }
    u64 payload_bytes = 0;
    for (const Record& record : file.records) {
        std::string why;
        if (!CheckRecord(record, &why)) {
            if (error != nullptr) {
                *error = why;
            }
            return false;
        }
        payload_bytes += RecordSize(record);
        if (HeaderSize + payload_bytes > MaxFileBytes) {
            if (error != nullptr) {
                *error = "capture is larger than 256 MiB";
            }
            return false;
        }
    }
    Writer payload;
    for (const Record& record : file.records) {
        WriteRecord(payload, record);
    }
    Writer header;
    header.Raw(Magic.data(), Magic.size());
    header.U32(Version);
    header.U32(HeaderSize);
    header.U32(u32(file.records.size()));
    header.U32(0); // flags
    header.U64(u64(payload.bytes.size()));
    header.U64(XXH3_64bits(payload.bytes.data(), payload.bytes.size()));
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

bool Deserialize(std::span<const u8> data, File& out, std::string* error) {
    out.records.clear();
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
    out.records.reserve(header.record_count);
    for (u32 i = 0; i < header.record_count; ++i) {
        Record record;
        if (!ReadRecord(in, record)) {
            if (error != nullptr) {
                *error = in.error();
            }
            out.records.clear();
            return false;
        }
        out.records.push_back(std::move(record));
    }
    if (in.remaining() != 0) {
        if (error != nullptr) {
            *error = "trailing bytes after the last record";
        }
        out.records.clear();
        return false;
    }
    return true;
}

} // namespace BineCap
