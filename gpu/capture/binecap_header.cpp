// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The `.binecap` header: its fields, the magic/version checks and the payload checksum. Split
// from the record codec so each translation unit stays small and the header can be inspected
// before a payload allocation.
#include "capture/binecap.h"

#include <algorithm>

#include <xxhash.h>

namespace BineCap {

namespace {

bool GetU32(std::span<const u8> data, size_t& at, u32& value) {
    if (data.size() - at < sizeof(value)) {
        return false;
    }
    value = 0;
    for (u32 shift = 0; shift < 32; shift += 8) {
        value |= u32(data[at++]) << shift;
    }
    return true;
}

bool GetU64(std::span<const u8> data, size_t& at, u64& value) {
    if (data.size() - at < sizeof(value)) {
        return false;
    }
    value = 0;
    for (u32 shift = 0; shift < 64; shift += 8) {
        value |= u64(data[at++]) << shift;
    }
    return true;
}

} // namespace

bool ReadHeader(std::span<const u8> data, Header& out, std::string* error) {
    const auto fail = [error](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (data.size() < HeaderSize) {
        return fail("file is shorter than the 40-byte header");
    }
    if (!std::equal(Magic.begin(), Magic.end(), data.begin())) {
        return fail("bad magic (expected BINECAP)");
    }
    size_t at = Magic.size();
    u32 header_size = 0, flags = 0;
    u64 payload_size = 0, payload_hash = 0;
    if (!GetU32(data, at, out.version) || !GetU32(data, at, header_size) ||
        !GetU32(data, at, out.record_count) || !GetU32(data, at, flags) ||
        !GetU64(data, at, payload_size) || !GetU64(data, at, payload_hash) ||
        at != HeaderSize) {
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
    if (out.record_count == 0 || out.record_count > MaxRecords) {
        return fail("record count is out of range");
    }
    if (payload_size != data.size() - HeaderSize) {
        return fail("payload size does not match the file");
    }
    if (XXH3_64bits(data.data() + HeaderSize, size_t(payload_size)) != payload_hash) {
        return fail("payload checksum mismatch");
    }
    out.payload_size = payload_size;
    out.payload_hash = payload_hash;
    return true;
}

} // namespace BineCap
