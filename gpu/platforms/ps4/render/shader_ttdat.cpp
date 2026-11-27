// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: TT Games .HDR/.DAT reader and the nu2api "DFLT" deflate decoder.
// The DFLT block-type mapping (0 dynamic, 1 fixed, 2 stored) follows the public clean-room
// description of nu2api's deflate; the decoder below is a standard RFC 1951 decoder with that
// one mapping change.  See shader_ttdat.h for the container layouts.
#include "render/shader_ttdat.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <fmt/format.h>

namespace BbShaderScan {

namespace {

u32 Be32(const u8* p) {
    return u32(p[0]) << 24 | u32(p[1]) << 16 | u32(p[2]) << 8 | u32(p[3]);
}

u32 Le32(const u8* p) {
    return u32(p[3]) << 24 | u32(p[2]) << 16 | u32(p[1]) << 8 | u32(p[0]);
}

u64 Be64(const u8* p) {
    return u64(Be32(p)) << 32 | Be32(p + 4);
}

bool Bounds(size_t offset, size_t count, size_t size) {
    return offset <= size && count <= size - offset;
}

std::vector<u8> ReadFile(const std::filesystem::path& path, size_t max_size, bool& ok) {
    std::ifstream file{path, std::ios::binary};
    ok = false;
    if (!file) {
        return {};
    }
    file.seekg(0, std::ios::end);
    const std::streamoff end = file.tellg();
    if (end < 0 || u64(end) > max_size) {
        return {};
    }
    file.seekg(0, std::ios::beg);
    std::vector<u8> data(static_cast<size_t>(end));
    if (!data.empty() && !file.read(reinterpret_cast<char*>(data.data()), end)) {
        return {};
    }
    ok = true;
    return data;
}

// ---- nu2api DFLT deflate -----------------------------------------------------------------

class BitReader {
public:
    explicit BitReader(std::span<const u8> data) : data_(data) {}

    u32 Get(unsigned count) {
        if (count == 0) {
            return 0;
        }
        while (bits_ < count) {
            if (position_ >= data_.size()) {
                // Fill zeros; the caller checks failed() when the stream is exhausted.
                failed_ = true;
                buffer_ |= u64(0) << bits_;
            } else {
                buffer_ |= u64(data_[position_++]) << bits_;
            }
            bits_ += 8;
        }
        const u32 value = u32(buffer_ & ((u64(1) << count) - 1));
        buffer_ >>= count;
        bits_ -= count;
        return value;
    }

    void AlignByte() {
        const unsigned drop = bits_ & 7u;
        if (drop != 0) {
            buffer_ >>= drop;
            bits_ -= drop;
        }
    }

    [[nodiscard]] bool failed() const {
        return failed_;
    }

private:
    std::span<const u8> data_;
    size_t position_ = 0;
    u64 buffer_ = 0;
    unsigned bits_ = 0;
    bool failed_ = false;
};

struct Huffman {
    std::array<u16, 16> count{};
    std::vector<u16> symbols;

    [[nodiscard]] bool Build(std::span<const u8> lengths) {
        count.fill(0);
        for (const u8 length : lengths) {
            if (length > 15) {
                return false;
            }
            ++count[length];
        }
        count[0] = 0;
        int left = 1;
        for (size_t length = 1; length < count.size(); ++length) {
            left <<= 1;
            left -= count[length];
            if (left < 0) {
                return false; // over-subscribed codes
            }
        }
        std::array<u16, 16> offsets{};
        u32 total = 0;
        for (size_t length = 1; length < offsets.size(); ++length) {
            offsets[length] = u16(total);
            total += count[length];
        }
        symbols.assign(total, 0);
        for (size_t symbol = 0; symbol < lengths.size(); ++symbol) {
            const u8 length = lengths[symbol];
            if (length != 0) {
                symbols[offsets[length]++] = u16(symbol);
            }
        }
        return true;
    }

    [[nodiscard]] int Decode(BitReader& bits) const {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int length = 1; length <= 15; ++length) {
            code |= int(bits.Get(1));
            const int count_at = count[size_t(length)];
            if (code - first < count_at) {
                const int at = index + (code - first);
                return at >= 0 && size_t(at) < symbols.size() ? int(symbols[size_t(at)]) : -1;
            }
            index += count_at;
            first = (first + count_at) << 1;
            code <<= 1;
        }
        return -1;
    }
};

struct DeflateSpec {
    u16 base;
    u8 extra;
};

constexpr std::array<DeflateSpec, 29> LengthTable = {{
    {3, 0},   {4, 0},   {5, 0},   {6, 0},   {7, 0},   {8, 0},   {9, 0},   {10, 0},
    {11, 1},  {13, 1},  {15, 1},  {17, 1},  {19, 2},  {23, 2},  {27, 2},  {31, 2},
    {35, 3},  {43, 3},  {51, 3},  {59, 3},  {67, 4},  {83, 4},  {99, 4},  {115, 4},
    {131, 5}, {163, 5}, {195, 5}, {227, 5}, {258, 0},
}};

constexpr std::array<DeflateSpec, 30> DistanceTable = {{
    {1, 0},    {2, 0},    {3, 0},    {4, 0},     {5, 1},     {7, 1},     {9, 2},     {13, 2},
    {17, 3},   {25, 3},   {33, 4},   {49, 4},    {65, 5},    {97, 5},    {129, 6},   {193, 6},
    {257, 7},  {385, 7},  {513, 8},  {769, 8},   {1025, 9},  {1537, 9},  {2049, 10}, {3073, 10},
    {4097, 11}, {6145, 11}, {8193, 12}, {12289, 12}, {16385, 13}, {24577, 13},
}};

bool BuildFixed(Huffman& literal, Huffman& distance) {
    std::array<u8, 288> lengths{};
    std::fill(lengths.begin(), lengths.begin() + 144, u8{8});
    std::fill(lengths.begin() + 144, lengths.begin() + 256, u8{9});
    std::fill(lengths.begin() + 256, lengths.begin() + 280, u8{7});
    std::fill(lengths.begin() + 280, lengths.end(), u8{8});
    std::array<u8, 32> distances{};
    distances.fill(5);
    return literal.Build(lengths) && distance.Build(distances);
}

bool ReadDynamicTrees(BitReader& bits, Huffman& literal, Huffman& distance) {
    // Code-length alphabet order (RFC 1951 section 3.2.7).
    static constexpr std::array<u8, 19> order = [] {
        std::array<u8, 19> o{16, 17, 18, 0};
        size_t pos = 4;
        for (u8 step = 0; step < 7; ++step) {
            o[pos++] = u8(8u + step);
            o[pos++] = u8(7u - step);
        }
        o[pos] = 15;
        return o;
    }();
    const u32 hlit = bits.Get(5) + 257;
    const u32 hdist = bits.Get(5) + 1;
    const u32 hclen = bits.Get(4) + 4;
    if (hlit > 288 || hdist > 32) {
        return false;
    }
    std::array<u8, 19> code_lengths{};
    for (u32 i = 0; i < hclen; ++i) {
        code_lengths[order[i]] = u8(bits.Get(3));
    }
    Huffman code_tree;
    if (!code_tree.Build(code_lengths)) {
        return false;
    }
    // A repeat can extend past hlit + hdist; keep room for the largest repeat (138).
    std::array<u8, 288 + 32 + 138> lengths{};
    size_t count = 0;
    const size_t target = hlit + hdist;
    while (count < target) {
        const int symbol = code_tree.Decode(bits);
        if (symbol < 0) {
            return false;
        }
        if (symbol < 16) {
            lengths[count++] = u8(symbol);
            continue;
        }
        u32 repeat = 0;
        u8 fill = 0;
        if (symbol == 16) {
            if (count == 0) {
                return false;
            }
            repeat = bits.Get(2) + 3;
            fill = lengths[count - 1];
        } else if (symbol == 17) {
            repeat = bits.Get(3) + 3;
        } else if (symbol == 18) {
            repeat = bits.Get(7) + 11;
        } else {
            return false;
        }
        if (count + repeat > lengths.size()) {
            return false;
        }
        std::fill_n(lengths.begin() + std::ptrdiff_t(count), repeat, fill);
        count += repeat;
    }
    if (count > target) {
        return false;
    }
    if (!literal.Build(std::span<const u8>(lengths).first(hlit))) {
        return false;
    }
    if (!distance.Build(std::span<const u8>(lengths).subspan(hlit, hdist))) {
        return false;
    }
    return true;
}

bool DecodeBlock(BitReader& bits, const Huffman& literal, const Huffman& distance,
                 std::span<u8> out, size_t& written) {
    while (true) {
        if (bits.failed()) {
            return false;
        }
        const int symbol = literal.Decode(bits);
        if (symbol < 0) {
            return false;
        }
        if (symbol < 256) {
            if (written >= out.size()) {
                return false;
            }
            out[written++] = u8(symbol);
            continue;
        }
        if (symbol == 256) {
            return true;
        }
        const int length_index = symbol - 257;
        if (length_index < 0 || size_t(length_index) >= LengthTable.size()) {
            return false;
        }
        const DeflateSpec len_spec = LengthTable[size_t(length_index)];
        size_t length = len_spec.base + (len_spec.extra != 0 ? bits.Get(len_spec.extra) : 0u);
        const int distance_symbol = distance.Decode(bits);
        if (distance_symbol < 0 || size_t(distance_symbol) >= DistanceTable.size()) {
            return false;
        }
        const DeflateSpec dist_spec = DistanceTable[size_t(distance_symbol)];
        size_t back = dist_spec.base + (dist_spec.extra != 0 ? bits.Get(dist_spec.extra) : 0u);
        if (back == 0 || back > written || written + length > out.size()) {
            return false;
        }
        size_t from = written - back;
        for (size_t i = 0; i < length; ++i) {
            out[written++] = out[from++];
        }
    }
}

} // namespace

bool InflateDflt(std::span<const u8> in, std::span<u8> out, size_t* written) {
    if (written != nullptr) {
        *written = 0;
    }
    BitReader bits{in};
    size_t out_at = 0;
    Huffman fixed_literal;
    Huffman fixed_distance;
    bool fixed_ready = false;
    while (true) {
        const u32 final = bits.Get(1);
        const u32 type = bits.Get(2);
        if (bits.failed()) {
            return false;
        }
        if (type == 2) {
            bits.AlignByte();
            const u32 length = bits.Get(16);
            const u32 inverse = bits.Get(16);
            if (bits.failed() || (length ^ inverse) != 0xffffu) {
                return false;
            }
            if (out_at + length > out.size()) {
                return false;
            }
            for (u32 i = 0; i < length; ++i) {
                out[out_at++] = u8(bits.Get(8));
            }
            if (bits.failed()) {
                return false;
            }
        } else {
            Huffman literal;
            Huffman distance;
            if (type == 0) {
                if (!ReadDynamicTrees(bits, literal, distance)) {
                    return false;
                }
            } else if (type == 1) {
                if (!fixed_ready) {
                    if (!BuildFixed(fixed_literal, fixed_distance)) {
                        return false;
                    }
                    fixed_ready = true;
                }
                literal = fixed_literal;
                distance = fixed_distance;
            } else {
                return false;
            }
            if (!DecodeBlock(bits, literal, distance, out, out_at) || bits.failed()) {
                return false;
            }
        }
        if (final != 0) {
            break;
        }
    }
    if (bits.failed() || out_at != out.size()) {
        return false;
    }
    if (written != nullptr) {
        *written = out_at;
    }
    return true;
}

// ---- TT header ---------------------------------------------------------------------------

bool ParseTtHeader(std::span<const u8> hdr, std::vector<TtEntry>& entries, bool& new_format,
                   std::string* error) {
    const auto fail = [&](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    entries.clear();
    new_format = false;
    if (hdr.size() < 12) {
        return fail("header shorter than 12 bytes");
    }
    if (std::memcmp(hdr.data() + 4, ".CC4", 4) == 0 && std::memcmp(hdr.data() + 8, "0TAD", 4) == 0) {
        new_format = true;
        const u32 header_size = Be32(hdr.data());
        if (header_size < 0x20 || u64(header_size) > u64(hdr.size()) + 4) {
            return fail("bad .CC4 header size");
        }
        const u32 version = Be32(hdr.data() + 0x10);
        const u32 files = Be32(hdr.data() + 0x14);
        const u32 names_count = Be32(hdr.data() + 0x18);
        const u32 names_size = Be32(hdr.data() + 0x1c);
        if (files > 4'000'000 || names_count > 4'000'000 || names_size > hdr.size()) {
            return fail("implausible .CC4 table counts");
        }
        const size_t names_end = 0x20 + size_t(names_size);
        if (!Bounds(names_end, 4, hdr.size())) {
            return fail("truncated .CC4 names block");
        }
        const size_t name_entry_size = version >= 2 ? 12 : 10;
        if (names_count > (hdr.size() / name_entry_size) + 1) {
            return fail("implausible .CC4 names count");
        }
        const size_t table = names_end + 4 + size_t(names_count) * name_entry_size;
        if (!Bounds(table, 8, hdr.size())) {
            return fail("truncated .CC4 file table");
        }
        const s32 type2 = s32(Be32(hdr.data() + table));
        const u32 files2 = Be32(hdr.data() + table + 4);
        if (files2 > 4'000'000) {
            return fail("implausible .CC4 file count");
        }
        if (files2 > (hdr.size() - (table + 8)) / 12) {
            return fail(".CC4 file count does not fit the header");
        }
        size_t at = table + 8;
        entries.reserve(files2);
        for (u32 i = 0; i < files2; ++i) {
            TtEntry entry;
            if (type2 <= -11) {
                if (!Bounds(at, 8, hdr.size())) {
                    return fail("truncated .CC4 file entry");
                }
                entry.offset = Be64(hdr.data() + at);
                at += 8;
            } else {
                if (!Bounds(at, 4, hdr.size())) {
                    return fail("truncated .CC4 file entry");
                }
                entry.offset = Be32(hdr.data() + at);
                at += 4;
            }
            if (!Bounds(at, 8, hdr.size())) {
                return fail("truncated .CC4 sizes");
            }
            entry.compressed_size = Be32(hdr.data() + at);
            const u32 size_bits = Be32(hdr.data() + at + 4);
            at += 8;
            if (type2 <= -10) {
                entry.packed = (size_bits >> 31) != 0 ? 2 : 0;
                entry.size = size_bits & 0x7fffffffu;
            } else {
                if (!Bounds(at, 4, hdr.size())) {
                    return fail("truncated .CC4 packed byte");
                }
                entry.packed = hdr[at];
                entry.offset = (entry.offset << 8) | hdr[at + 3];
                at += 4;
            }
            if (at > hdr.size()) {
                return fail("truncated .CC4 file table");
            }
            entries.push_back(entry);
        }
        return true;
    }

    const s32 type = s32(Le32(hdr.data() + 4));
    const u32 files = Le32(hdr.data() + 8);
    if (files == 0 || files > 4'000'000 || !Bounds(12, size_t(files) * 16, hdr.size())) {
        return fail("implausible old TT file count");
    }
    entries.reserve(files);
    size_t at = 12;
    for (u32 i = 0; i < files; ++i) {
        TtEntry entry;
        const u32 offset = Le32(hdr.data() + at);
        entry.compressed_size = Le32(hdr.data() + at + 4);
        entry.size = Le32(hdr.data() + at + 8);
        entry.packed = u32(hdr[at + 12]) | u32(hdr[at + 13]) << 8 | u32(hdr[at + 14]) << 16;
        const u32 offset_low = hdr[at + 15];
        entry.offset = (type == -1 ? u64(offset) : u64(offset) << 8) + offset_low;
        at += 16;
        entries.push_back(entry);
    }
    return true;
}

// ---- TT archive scan ---------------------------------------------------------------------

bool ScanTtArchive(const std::filesystem::path& hdr_path, const std::filesystem::path& dat_path,
                   std::string_view display_name, const ArchiveFileCallback& on_file,
                   TtStats& stats, std::string* error) {
    const auto fail = [&](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    bool ok = false;
    const std::vector<u8> hdr = ReadFile(hdr_path, 256u << 20, ok);
    if (!ok) {
        return fail("cannot read " + hdr_path.string());
    }
    std::vector<TtEntry> entries;
    bool new_format = false;
    if (!ParseTtHeader(hdr, entries, new_format, error)) {
        return false;
    }
    stats.bytes_in += hdr.size();
    std::ifstream dat{dat_path, std::ios::binary};
    if (!dat) {
        return fail("cannot read " + dat_path.string());
    }
    dat.seekg(0, std::ios::end);
    const std::streamoff dat_end = dat.tellg();
    if (dat_end < 0) {
        return fail("cannot size " + dat_path.string());
    }
    const u64 dat_size = u64(dat_end);
    ++stats.archives;
    stats.entries += entries.size();
    bool any_usable = false;
    std::vector<u8> chunk_in;
    std::vector<u8> chunk_out;
    std::vector<u8> file_out;
    constexpr u32 MaxChunk = 64u << 20;
    constexpr size_t Window = 48u << 20; // keep 16 MiB overlap for a block crossing a window
    constexpr size_t Overlap = (16u << 20) + 1024;
    for (size_t index = 0; index < entries.size(); ++index) {
        const TtEntry& entry = entries[index];
        if (entry.offset >= dat_size || entry.compressed_size == 0 || entry.size == 0) {
            continue;
        }
        any_usable = true;
        // Raw payloads were already read by the raw file scan; only chunk streams need work.
        if ((entry.packed & 2) == 0 && entry.compressed_size == entry.size) {
            ++stats.raw_skipped;
            continue;
        }
        if (entry.compressed_size > dat_size - entry.offset) {
            continue;
        }
        dat.seekg(std::streamoff(entry.offset));
        u8 signature[4];
        if (!dat.read(reinterpret_cast<char*>(signature), 4)) {
            continue;
        }
        stats.bytes_in += 4;
        if (std::memcmp(signature, "DFLT", 4) != 0) {
            if (std::memcmp(signature, "LZ2K", 4) == 0) {
                ++stats.lz2k_chunks;
            } else if (std::memcmp(signature, "OODL", 4) == 0 ||
                       std::memcmp(signature, "Oodl", 4) == 0) {
                ++stats.oodle_chunks;
            }
            ++stats.other_chunks;
            continue;
        }
        ++stats.compressed_entries;
        const std::string entry_name =
            fmt::format("{}#{}", display_name, static_cast<unsigned long long>(index));
        file_out.clear();
        u64 window_base = 0;
        u64 scanned_until = 0;
        u64 at = entry.offset;
        u64 remaining = entry.compressed_size;
        bool damaged = false;
        while (remaining >= 12) {
            u8 header[12];
            dat.seekg(std::streamoff(at));
            if (!dat.read(reinterpret_cast<char*>(header), 12)) {
                damaged = true;
                break;
            }
            if (std::memcmp(header, "DFLT", 4) != 0) {
                ++stats.other_chunks;
                break;
            }
            const u32 compressed = Le32(header + 4);
            const u32 uncompressed = Le32(header + 8);
            if (compressed == 0 || compressed > remaining - 12 || compressed > MaxChunk ||
                uncompressed > MaxChunk) {
                damaged = true;
                break;
            }
            chunk_in.resize(compressed);
            dat.seekg(std::streamoff(at + 12));
            if (!dat.read(reinterpret_cast<char*>(chunk_in.data()), compressed)) {
                damaged = true;
                break;
            }
            ++stats.dflt_chunks;
            at += 12 + compressed;
            remaining -= 12 + compressed;
            stats.bytes_in += 12 + compressed;
            if (compressed == uncompressed) {
                file_out.insert(file_out.end(), chunk_in.begin(), chunk_in.end());
                ++stats.dflt_ok;
            } else {
                chunk_out.resize(uncompressed);
                if (!InflateDflt(chunk_in, chunk_out)) {
                    ++stats.dflt_failed;
                    damaged = true;
                    break;
                }
                ++stats.dflt_ok;
                file_out.insert(file_out.end(), chunk_out.begin(), chunk_out.end());
            }
            stats.bytes_out += uncompressed;
            while (file_out.size() >= Window + Overlap) {
                // Scan a window and keep the overlap for a program that crosses the boundary.
                ++stats.windowed_entries;
                if (on_file) {
                    on_file(entry_name, file_out, window_base, scanned_until);
                }
                scanned_until = window_base + file_out.size();
                file_out.erase(file_out.begin(), file_out.begin() + std::ptrdiff_t(Window));
                window_base += Window;
            }
        }
        if (damaged) {
            ++stats.damaged;
        } else if (!file_out.empty() && on_file) {
            on_file(entry_name, file_out, window_base, scanned_until);
        }
    }
    if (!any_usable) {
        return fail("no usable TT entries");
    }
    return true;
}

} // namespace BbShaderScan
