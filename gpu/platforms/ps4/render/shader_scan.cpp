// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: bb-probe --scan-shaders, the game's shader programs found in its files before
// it runs. See shader_scan.h for the format; shader_rebuild_internal.h shares the parser.
#include "render/shader_scan.h"

#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <thread>
#include <string>
#include <mutex>
#include <map>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <cstdio>
#include <chrono>
#include <cctype>
#include <atomic>
#include <algorithm>

#include <fmt/format.h>
#include <miniz.h>

#include "render/shader_psarc.h"
#include "render/shader_ttdat.h"

namespace BbShaderScan {

namespace fs = std::filesystem;

namespace {

std::string Lower(std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](unsigned char c) { return char(std::tolower(c)); });
    return text;
}

/// A CSV field: game paths can hold commas or quotes.
std::string CsvField(const std::string& text) {
    if (text.find_first_of(",\"\r\n") == std::string::npos) {
        return text;
    }
    std::string quoted;
    quoted.reserve(text.size() + 2);
    quoted.push_back('"');
    for (char c : text) {
        if (c == '"') {
            quoted.push_back('"');
        }
        quoted.push_back(c);
    }
    quoted.push_back('"');
    return quoted;
}

std::vector<u8> ReadFile(const fs::path& path) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return {};
    }
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    if (size < 0) {
        return {};
    }
    file.seekg(0, std::ios::beg);
    std::vector<u8> data;
    data.resize(static_cast<size_t>(size));
    if (!data.empty() && !file.read(reinterpret_cast<char*>(data.data()), size)) {
        return {};
    }
    return data;
}

/// One program of the scan and the first place it was seen.
struct Hit {
    Program program;
    std::string file;
    std::string container;
    u64 occurrences = 1;
};

/// What the workers share: the programs by hash, the counters and the lock around them.
class Scanner {
public:
    Scanner(ProgramVisitor visitor, void* context) : visitor_{visitor}, context_{context} {}

    void Add(const Program& program, std::span<const u8> code, const std::string& file,
             const char* container) {
        bool first = false;
        {
            std::lock_guard lock{mutex_};
            auto [it, inserted] =
                hits_.try_emplace(program.hash, Hit{program, file, container, 1});
            first = inserted;
            if (!inserted) {
                ++it->second.occurrences;
                // The same program in several files: report the lexicographically first place,
                // so the list does not depend on the workers' order.
                if (file < it->second.file ||
                    (file == it->second.file &&
                     program.header_offset < it->second.program.header_offset)) {
                    it->second.program = program;
                    it->second.file = file;
                    it->second.container = container;
                }
            }
            ++entries_;
        }
        if (first && visitor_ != nullptr && code.size() >= program.length) {
            visitor_(context_, program, code.first(program.length));
        }
    }

    void AddFile(u64 bytes) {
        files_.fetch_add(1, std::memory_order_relaxed);
        bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }

    void AddDcx(bool inflated) {
        (inflated ? dcx_inflated_ : dcx_failed_).fetch_add(1, std::memory_order_relaxed);
    }
    void AddPsarc() {
        psarc_.fetch_add(1, std::memory_order_relaxed);
    }
    void AddPsarcFile() {
        psarc_files_.fetch_add(1, std::memory_order_relaxed);
    }
    void AddTtDat() {
        tt_dat_.fetch_add(1, std::memory_order_relaxed);
    }
    void AddTtDflt(u64 ok, u64 failed) {
        tt_dflt_.fetch_add(ok + failed, std::memory_order_relaxed);
        tt_dflt_ok_.fetch_add(ok, std::memory_order_relaxed);
        tt_dflt_failed_.fetch_add(failed, std::memory_order_relaxed);
    }
    void AddTtOther(u64 count = 1) {
        tt_other_.fetch_add(count, std::memory_order_relaxed);
    }
    void AddTtLz2k(u64 count) {
        tt_lz2k_.fetch_add(count, std::memory_order_relaxed);
    }
    void AddTtOodle(u64 count) {
        tt_oodle_.fetch_add(count, std::memory_order_relaxed);
    }
    void AddTtBytes(u64 bytes) {
        tt_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    void AddTtDamaged(u64 count) {
        tt_damaged_.fetch_add(count, std::memory_order_relaxed);
    }
    void AddTtWindowed(u64 count) {
        tt_windowed_.fetch_add(count, std::memory_order_relaxed);
    }
    void AddTtRaw(u64 count) {
        tt_raw_.fetch_add(count, std::memory_order_relaxed);
    }
    void AddUnreadable(u64 count = 1) {
        unreadable_.fetch_add(count, std::memory_order_relaxed);
    }

    [[nodiscard]] u64 Entries() const {
        return entries_;
    }
    [[nodiscard]] u64 Files() const {
        return files_;
    }
    [[nodiscard]] u64 Bytes() const {
        return bytes_;
    }
    [[nodiscard]] u64 DcxInflated() const {
        return dcx_inflated_;
    }
    [[nodiscard]] u64 DcxFailed() const {
        return dcx_failed_;
    }
    [[nodiscard]] u64 Psarc() const {
        return psarc_;
    }
    [[nodiscard]] u64 PsarcFiles() const {
        return psarc_files_;
    }
    [[nodiscard]] u64 TtDat() const {
        return tt_dat_;
    }
    [[nodiscard]] u64 TtDflt() const {
        return tt_dflt_;
    }
    [[nodiscard]] u64 TtDfltOk() const {
        return tt_dflt_ok_;
    }
    [[nodiscard]] u64 TtDfltFailed() const {
        return tt_dflt_failed_;
    }
    [[nodiscard]] u64 TtOther() const {
        return tt_other_;
    }
    [[nodiscard]] u64 TtLz2k() const {
        return tt_lz2k_;
    }
    [[nodiscard]] u64 TtOodle() const {
        return tt_oodle_;
    }
    [[nodiscard]] u64 TtBytes() const {
        return tt_bytes_;
    }
    [[nodiscard]] u64 TtDamaged() const {
        return tt_damaged_;
    }
    [[nodiscard]] u64 TtWindowed() const {
        return tt_windowed_;
    }
    [[nodiscard]] u64 TtRaw() const {
        return tt_raw_;
    }
    [[nodiscard]] u64 Unreadable() const {
        return unreadable_;
    }
    [[nodiscard]] const std::map<u64, Hit>& Hits() const {
        return hits_;
    }

private:
    ProgramVisitor visitor_ = nullptr;
    void* context_ = nullptr;
    std::mutex mutex_;
    std::map<u64, Hit> hits_;
    std::atomic<u64> entries_{0};
    std::atomic<u64> files_{0};
    std::atomic<u64> bytes_{0};
    std::atomic<u64> dcx_inflated_{0};
    std::atomic<u64> dcx_failed_{0};
    std::atomic<u64> psarc_{0};
    std::atomic<u64> psarc_files_{0};
    std::atomic<u64> tt_dat_{0};
    std::atomic<u64> tt_dflt_{0};
    std::atomic<u64> tt_dflt_ok_{0};
    std::atomic<u64> tt_dflt_failed_{0};
    std::atomic<u64> tt_other_{0};
    std::atomic<u64> tt_lz2k_{0};
    std::atomic<u64> tt_oodle_{0};
    std::atomic<u64> tt_bytes_{0};
    std::atomic<u64> tt_damaged_{0};
    std::atomic<u64> tt_windowed_{0};
    std::atomic<u64> tt_raw_{0};
    std::atomic<u64> unreadable_{0};
};

/// Reads one file in 64 MiB pieces with a 16 MiB + 1 KiB overlap: a program and its block fit in
/// one piece, and the overlap keeps a program whose code starts before the next piece's boundary.
void ScanRawFile(const fs::path& path, const std::string& name, Scanner& scanner) {
    // A block's 24-bit length can put the code start up to 16 MiB before it: the overlap must
    // cover that lookback, not just the next piece's boundary.
    constexpr u64 Piece = 64u << 20, Overlap = (16u << 20) + 1024;
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        scanner.AddUnreadable();
        return;
    }
    file.seekg(0, std::ios::end);
    const std::streamoff end = file.tellg();
    if (end < 0) {
        scanner.AddUnreadable();
        return;
    }
    const u64 size = u64(end);
    std::unordered_set<u64> headers;
    std::vector<Program> programs;
    std::vector<u8> data;
    for (u64 at = 0; at < size; at += Piece) {
        const u64 length = std::min(size - at, Piece + Overlap);
        data.resize(size_t(length));
        file.seekg(std::streamoff(at));
        if (!file.read(reinterpret_cast<char*>(data.data()), std::streamsize(length))) {
            scanner.AddUnreadable();
            return;
        }
        programs.clear();
        ScanBuffer(data, programs);
        for (const Program& program : programs) {
            const u64 header = at + program.header_offset;
            if (!headers.insert(header).second) {
                continue; // the same block in the previous piece's overlap
            }
            Program absolute = program;
            absolute.header_offset = header;
            absolute.code_offset = at + program.code_offset;
            scanner.Add(absolute, std::span<const u8>(data).subspan(
                                      program.code_offset, program.length),
                        name, "raw");
        }
    }
    scanner.AddFile(size);
}

void ScanDcxFile(const fs::path& path, const std::string& name, Scanner& scanner) {
    const std::vector<u8> dcx = ReadFile(path);
    std::vector<u8> inflated;
    if (InflateDcx(dcx, inflated)) {
        scanner.AddDcx(true);
        std::unordered_set<u64> headers;
        std::vector<Program> programs;
        ScanBuffer(inflated, programs);
        for (const Program& program : programs) {
            if (!headers.insert(program.header_offset).second) {
                continue;
            }
            scanner.Add(program, std::span<const u8>(inflated).subspan(
                                      program.code_offset, program.length),
                        name, "dcx");
        }
        scanner.AddFile(dcx.size());
        return;
    }
    scanner.AddDcx(false);
    // Some DCX variants may keep a program outside the stream, or not be zlib at all: scan the
    // bytes as they are rather than lose what is visible.
    ScanRawFile(path, name, scanner);
}

void ScanDecompressed(std::span<const u8> data, const std::string& name, const char* container,
                      u64 base, u64 ignore_before, Scanner& scanner) {
    std::vector<Program> programs;
    ScanBuffer(data, programs);
    for (Program& program : programs) {
        const u64 header = base + program.header_offset;
        if (header < ignore_before) {
            continue; // the overlap of the previous window was scanned already
        }
        const auto code = data.subspan(program.code_offset, program.length);
        program.header_offset = header;
        program.code_offset += base;
        scanner.Add(program, code, name, container);
    }
}

void ScanPsarcFile(const fs::path& path, const std::string& name, Scanner& scanner) {
    PsarcStats stats;
    std::string error;
    const auto callback = [&](std::string_view entry, std::span<const u8> data, u64 base,
                              u64 ignore_before) {
        ScanDecompressed(data, fmt::format("{}:{}", name, entry), "psarc", base, ignore_before,
                         scanner);
        scanner.AddPsarcFile();
    };
    if (ScanPsarc(path, callback, stats, &error)) {
        scanner.AddPsarc();
        if (stats.bad_blocks != 0 || stats.skipped_files != 0) {
            std::fprintf(stderr, "scan-shaders: %s: %llu bad PSARC blocks, %llu skipped files\n",
                         name.c_str(), (unsigned long long)stats.bad_blocks,
                         (unsigned long long)stats.skipped_files);
        }
        std::error_code ec;
        const auto size = fs::file_size(path, ec);
        if (!ec) {
            scanner.AddFile(u64(size));
        }
        return;
    }
    // The header is not a PSARC we know (or its TOC is damaged): scan the bytes as they are.
    std::fprintf(stderr, "scan-shaders: %s: %s (scanning raw)\n", name.c_str(), error.c_str());
    ScanRawFile(path, name, scanner);
}

void ScanTtFile(const fs::path& hdr_path, const fs::path& dat_path, const std::string& name,
                Scanner& scanner) {
    TtStats stats;
    std::string error;
    const auto callback = [&](std::string_view entry, std::span<const u8> data, u64 base,
                              u64 ignore_before) {
        ScanDecompressed(data, std::string(entry), "ttdat", base, ignore_before, scanner);
    };
    if (ScanTtArchive(hdr_path, dat_path, name, callback, stats, &error)) {
        scanner.AddTtDat();
        scanner.AddTtDflt(stats.dflt_ok, stats.dflt_failed);
        scanner.AddTtOther(stats.other_chunks);
        scanner.AddTtLz2k(stats.lz2k_chunks);
        scanner.AddTtOodle(stats.oodle_chunks);
        scanner.AddTtBytes(stats.bytes_out);
        scanner.AddTtDamaged(stats.damaged);
        scanner.AddTtWindowed(stats.windowed_entries);
        scanner.AddTtRaw(stats.raw_skipped);
        scanner.AddFile(stats.bytes_in);
        return;
    }
    std::fprintf(stderr, "scan-shaders: %s: %s (the DAT is read by the raw scan)\n",
                 name.c_str(), error.c_str());
}

struct ScanContext {
    const fs::path& root;
    Scanner& scanner;
    /// Basenames that occur exactly once in the tree; ambiguous names are not paired globally.
    const std::unordered_map<std::string, fs::path>& dat_unique;
    /// Same-directory pairs, keyed by lowercase "parent/filename".
    const std::unordered_map<std::string, fs::path>& dat_by_dir;
};

void ScanFile(const fs::path& path, const ScanContext& context) {
    std::error_code ec;
    const fs::path relative = fs::relative(path, context.root, ec);
    const std::string name = ec ? path.string() : relative.generic_string();
    const std::string extension = Lower(path.extension().string());
    if (extension == ".dcx") {
        ScanDcxFile(path, name, context.scanner);
        return;
    }
    if (extension == ".psarc") {
        ScanPsarcFile(path, name, context.scanner);
        return;
    }
    if (extension == ".hdr") {
        // The pair is handled once, from the HDR: the DAT may sit in another chunk folder
        // (STREAM0.HDR in chunk1, STREAM0.DAT in chunk2).  A same-directory sibling wins;
        // a global basename is used only when it is unambiguous.
        fs::path dat;
        const std::string dir_key = Lower(path.parent_path().string()) + "/" +
                                    Lower(path.stem().string()) + ".dat";
        const auto sibling = context.dat_by_dir.find(dir_key);
        if (sibling != context.dat_by_dir.end()) {
            dat = sibling->second;
        } else {
            const auto unique = context.dat_unique.find(Lower(path.stem().string()) + ".dat");
            if (unique != context.dat_unique.end()) {
                dat = unique->second;
            }
        }
        if (!dat.empty()) {
            ScanTtFile(path, dat, name, context.scanner);
            return;
        }
        ScanRawFile(path, name, context.scanner);
        return;
    }
    // Raw DATs are scanned even when an HDR exists: a TT payload can be uncompressed (the
    // header table's raw entries), and the previous scanner read those bytes too.  The HDR
    // reader only adds the compressed streams.
    ScanRawFile(path, name, context.scanner);
}

} // namespace

const char* StageName(u32 type) {
    static constexpr std::array<const char*, 9> kNames{
        "ps", "vs", "es", "ls", "cs", "gs", "unknown", "hs", "ds",
    };
    return type < kNames.size() ? kNames[type] : "unknown";
}

std::optional<Program> ParseProgram(std::span<const u8> data, size_t at) {
    if (at > data.size() || data.size() - at < BlockSize ||
        std::memcmp(data.data() + at, Signature, 7) != 0) {
        return std::nullopt;
    }
    u32 bits;
    std::memcpy(&bits, data.data() + at + 8, sizeof(bits));
    const u32 length = bits >> 8;
    if (length < 8 || length % 4 != 0 || length > at) {
        return std::nullopt;
    }
    // The first instruction (s_mov_b32 vcc_hi, literal) says where the code starts: literal + 1
    // 64-bit words before the block, as Gcn::FindBinaryInfo reads it. Padding can follow the code.
    const size_t last = std::min<size_t>(at, size_t{length} + 1024);
    for (size_t offset = length; offset <= last; offset += 4) {
        u32 words[2];
        std::memcpy(words, data.data() + at - offset, sizeof(words));
        if (words[0] == MovVccHi && (u64(words[1]) + 1) * 8 == offset) {
            Program program;
            std::memcpy(&program.hash, data.data() + at + 16, sizeof(program.hash));
            program.type = (bits >> 2) & 0xF;
            program.length = length;
            program.header_offset = at;
            program.code_offset = at - offset;
            // PS4 Gnm::CsShader (type == 4): try extracting m_computeNumThreadX/Y/Z from
            // ShaderFileHeader ("SHDR") + ShaderCommonData + CsStageRegisters or
            // ShaderCommonData + CsStageRegisters preceding code_offset.
            if (program.type == 4u && program.code_offset >= 44u) {
                const auto valid_threads = [](u32 rx, u32 ry, u32 rz,
                                              std::array<u32, 3>& out) -> bool {
                    if ((rx >> 16) != 0 || (ry >> 16) != 0 || (rz >> 16) != 0) {
                        return false;
                    }
                    const u32 nx = rx & 0xFFFFu;
                    const u32 ny = ry & 0xFFFFu;
                    const u32 nz = rz & 0xFFFFu;
                    if (nx < 1u || nx > 1024u || ny < 1u || ny > 1024u || nz < 1u || nz > 1024u) {
                        return false;
                    }
                    if (u64(nx) * ny * nz > 1024ull) {
                        return false;
                    }
                    out = {nx, ny, nz};
                    return true;
                };
                const size_t scan_back = std::min<size_t>(program.code_offset, 512u);
                const auto record_cs_regs = [&](const u32 cs_regs[7]) -> bool {
                    std::array<u32, 3> nt{};
                    if (cs_regs[2] == 0u || ((cs_regs[3] >> 1) & 0x1Fu) > 16u ||
                        !valid_threads(cs_regs[4], cs_regs[5], cs_regs[6], nt)) {
                        return false;
                    }
                    program.compute_num_thread = nt;
                    program.has_compute_num_thread = true;
                    program.cs_meta = CsShaderMeta{
                        .compute_pgm_rsrc1 = cs_regs[2],
                        .compute_pgm_rsrc2 = cs_regs[3],
                        .num_thread = nt,
                    };
                    program.has_cs_meta = true;
                    return true;
                };
                // 0) Compact Shdr CS header ("Shdr", stage byte 8 == 4, header dwords at byte 9).
                for (size_t back = 52u; back <= scan_back; back += 4u) {
                    const size_t pos = program.code_offset - back;
                    if (std::memcmp(data.data() + pos, "Shdr", 4) == 0 &&
                        data[pos + 8u] == 4u && size_t(data[pos + 9u]) * 4u == back - 16u) {
                        const size_t common_pos = pos + 16u;
                        const size_t available = program.code_offset - common_pos;
                        if (available >= 36u) {
                            u32 cs_regs[7]{};
                            std::memcpy(cs_regs, data.data() + common_pos + 8u, sizeof(cs_regs));
                            if (cs_regs[0] == available && record_cs_regs(cs_regs)) {
                                break;
                            }
                        }
                    }
                }
                // 1) Look for Gnmx::ShaderFileHeader ("SHDR", m_type == 3 for CS) +
                //    ShaderCommonData (16B) + CsStageRegisters (28B).
                if (!program.has_cs_meta) {
                    for (size_t back = 60u; back <= scan_back; back += 4u) {
                        const size_t pos = program.code_offset - back;
                        u32 magic = 0;
                        std::memcpy(&magic, data.data() + pos, sizeof(magic));
                        if (magic == 0x52444853u && data[pos + 6] == 3u) {
                            u32 cs_regs[7]{};
                            std::memcpy(cs_regs, data.data() + pos + 32u, sizeof(cs_regs));
                            if (record_cs_regs(cs_regs)) {
                                break;
                            }
                        }
                    }
                }
                // 2) Fallback: raw Gnm::CsShader (ShaderCommonData 16B + CsStageRegisters 28B)
                //    where ShaderCommonData.m_shaderSize matches program.length.
                if (!program.has_cs_meta) {
                    for (size_t back : {size_t{44}, size_t{48}, size_t{64}}) {
                        if (program.code_offset < back) {
                            continue;
                        }
                        const size_t pos = program.code_offset - back;
                        u32 common_dw0 = 0;
                        std::memcpy(&common_dw0, data.data() + pos, sizeof(common_dw0));
                        const u32 shader_size = common_dw0 & 0x007FFFFFu;
                        if (shader_size == program.length) {
                            u32 cs_regs[7]{};
                            std::memcpy(cs_regs, data.data() + pos + 16u, sizeof(cs_regs));
                            if (record_cs_regs(cs_regs)) {
                                break;
                            }
                        }
                    }
                }
            }
            if (program.type == 1u && program.code_offset >= 48u) {
                const auto try_parse_vs_common = [&](size_t common_pos, bool compact = false) -> bool {
                    const size_t common_size = compact ? 8u : 16u;
                    const size_t fixed_size = common_size + 32u;
                    const size_t available = program.code_offset - common_pos;
                    if (available < fixed_size) {
                        return false;
                    }
                    u32 common_dw0 = 0;
                    std::memcpy(&common_dw0, data.data() + common_pos, sizeof(common_dw0));
                    const u32 shader_size = common_dw0 & 0x007FFFFFu;
                    if (compact ? (shader_size < offset + BlockSize || shader_size > offset + 64u)
                                : shader_size != program.length) {
                        return false;
                    }
                    const u32 num_usage_slots = (common_dw0 >> 24) & 0xFFu;
                    if (num_usage_slots > 64u || fixed_size + size_t(num_usage_slots) * 4u > available) {
                        return false;
                    }
                    u32 vs_regs[7]{};
                    std::memcpy(vs_regs, data.data() + common_pos + common_size, sizeof(vs_regs));
                    if (compact && vs_regs[0] != available) {
                        return false;
                    }
                    if (vs_regs[2] == 0u || ((vs_regs[3] >> 1) & 0x1Fu) > 16u) {
                        return false;
                    }
                    if ((vs_regs[5] & 0xFFFF0000u) != 0u || (vs_regs[5] & 0xFu) == 0u ||
                        (vs_regs[6] & 0xFF000000u) != 0u) {
                        return false;
                    }
                    const u8 num_in_sem = data[common_pos + common_size + 28u];
                    const u8 num_exp_sem = data[common_pos + common_size + 29u];
                    if (num_in_sem > 32u || num_exp_sem > 32u) {
                        return false;
                    }
                    const size_t sem_off = common_pos + fixed_size + size_t(num_usage_slots) * 4u;
                    const size_t sem_end = sem_off + size_t(num_in_sem) * 4u;
                    if (sem_end > program.code_offset) {
                        return false;
                    }
                    VsShaderMeta meta{};
                    meta.spi_shader_pgm_rsrc1_vs = vs_regs[2];
                    meta.spi_shader_pgm_rsrc2_vs = vs_regs[3];
                    meta.spi_vs_out_config = vs_regs[4];
                    meta.spi_shader_pos_format = vs_regs[5];
                    meta.pa_cl_vs_out_cntl = vs_regs[6];
                    meta.num_input_semantics = num_in_sem;
                    for (u32 i = 0; i < num_in_sem; ++i) {
                        const size_t p = sem_off + size_t(i) * 4u;
                        const u8 sem = data[p + 0u];
                        const u8 vgpr = data[p + 1u];
                        const u8 elems = data[p + 2u];
                        const u8 rsv = data[p + 3u];
                        if (sem >= 32u || vgpr >= 252u || elems < 1u || elems > 4u || rsv != 0u) {
                            return false;
                        }
                        meta.input_semantics[i] = {sem, vgpr, elems, rsv};
                    }
                    // Gnmx ExportSemantic is 2 bytes: byte 0 = m_semantic, byte 1 bits 0..4 = m_outIndex.
                    const size_t exp_off = sem_end;
                    const size_t exp_end = exp_off + size_t(num_exp_sem) * 2u;
                    if (num_exp_sem > 0u && exp_end <= program.code_offset) {
                        bool exp_ok = true;
                        for (u32 i = 0; i < num_exp_sem; ++i) {
                            const size_t p = exp_off + size_t(i) * 2u;
                            const u8 sem = data[p + 0u];
                            const u8 out_idx = data[p + 1u] & 0x1Fu;
                            if (out_idx >= 32u) {
                                exp_ok = false;
                                break;
                            }
                            meta.export_semantics[i] = {sem, out_idx};
                        }
                        if (exp_ok) {
                            meta.num_export_semantics = num_exp_sem;
                        }
                    }
                    program.vs_meta = meta;
                    program.has_vs_meta = true;
                    return true;
                };
                const size_t scan_back = std::min<size_t>(program.code_offset, 1024u);
                // Compact Shdr VS header (stage byte 8 == 1, header dwords at byte 9).
                for (size_t back = 56u; back <= scan_back; back += 4u) {
                    const size_t pos = program.code_offset - back;
                    if (std::memcmp(data.data() + pos, "Shdr", 4) == 0 &&
                        data[pos + 8u] == 1u && size_t(data[pos + 9u]) * 4u == back - 16u &&
                        try_parse_vs_common(pos + 16u, true)) {
                        break;
                    }
                }
                if (!program.has_vs_meta) {
                    for (size_t back = 64u; back <= scan_back; back += 4u) {
                        const size_t pos = program.code_offset - back;
                        u32 magic = 0;
                        std::memcpy(&magic, data.data() + pos, sizeof(magic));
                        if (magic == 0x52444853u && data[pos + 6u] == 2u &&
                            try_parse_vs_common(pos + 16u, false)) {
                            break;
                        }
                    }
                }
                if (!program.has_vs_meta) {
                    for (size_t back = 48u; back <= scan_back; back += 4u) {
                        if (try_parse_vs_common(program.code_offset - back, false)) {
                            break;
                        }
                    }
                }
            }
            if (program.type == 0u && program.code_offset >= 68u) {
                const auto try_parse_ps_common = [&](size_t common_pos, bool compact = false) {
                    const size_t common_size = compact ? 8u : 16u;
                    const size_t fixed_size = common_size + 52u;
                    const size_t available = program.code_offset - common_pos;
                    if (available < fixed_size) {
                        return false;
                    }
                    u32 common_dw0 = 0;
                    std::memcpy(&common_dw0, data.data() + common_pos, sizeof(common_dw0));
                    const u32 shader_size = common_dw0 & 0x007FFFFFu;
                    // Compact Shdr includes padding, usage data and OrbShdr in shader_size.
                    if (compact ? (shader_size < offset + BlockSize || shader_size > offset + 64u)
                                : shader_size != length) {
                        return false;
                    }
                    const u32 num_usage_slots = common_dw0 >> 24;
                    if (num_usage_slots > 64u || fixed_size + size_t(num_usage_slots) * 4u > available) {
                        return false;
                    }
                    u32 ps_regs[12]{};
                    std::memcpy(ps_regs, data.data() + common_pos + common_size, sizeof(ps_regs));
                    if (compact && ps_regs[0] != available) {
                        return false;
                    }
                    if (ps_regs[2] == 0u || ((ps_regs[3] >> 1) & 0x1Fu) > 16u) {
                        return false;
                    }
                    if ((ps_regs[4] & ~0xFu) != 0u || (ps_regs[6] & ~0x7FFFu) != 0u ||
                        (ps_regs[7] & ~0x7FFFu) != 0u || (ps_regs[8] & 0x3Fu) > 32u ||
                        (ps_regs[9] & ~0x07330333u) != 0u) {
                        return false;
                    }
                    for (u32 cb = 0; cb < 8u; ++cb) {
                        if (((ps_regs[5] >> (cb * 4u)) & 0xFu) > 0xAu) {
                            return false;
                        }
                    }
                    PsShaderMeta meta{};
                    meta.spi_shader_pgm_rsrc1_ps = ps_regs[2];
                    meta.spi_shader_pgm_rsrc2_ps = ps_regs[3];
                    meta.spi_shader_z_format = ps_regs[4];
                    meta.spi_shader_col_format = ps_regs[5];
                    meta.spi_ps_input_ena = ps_regs[6];
                    meta.spi_ps_input_addr = ps_regs[7];
                    meta.spi_ps_in_control = ps_regs[8];
                    meta.spi_baryc_cntl = ps_regs[9];
                    meta.db_shader_control = ps_regs[10];
                    meta.cb_shader_mask = ps_regs[11];
                    const u8 num_in_sem = data[common_pos + common_size + 48u];
                    const size_t sem_off = common_pos + fixed_size + size_t(num_usage_slots) * 4u;
                    // Gnmx PixelInputSemantic is 2 bytes: byte 0 = m_semantic, byte 1 = flags.
                    const size_t sem_end = sem_off + size_t(num_in_sem) * 2u;
                    if (num_in_sem > 0u && num_in_sem <= 32u && sem_end <= program.code_offset) {
                        meta.num_input_semantics = num_in_sem;
                        for (u32 i = 0; i < num_in_sem; ++i) {
                            const size_t p = sem_off + size_t(i) * 2u;
                            const u8 sem = data[p + 0u];
                            const u8 flags = data[p + 1u];
                            meta.input_semantics[i] = {
                                .semantic = sem,
                                .default_value = u8(flags & 0x3u),
                                .is_flat = (flags & (1u << 2)) != 0u,
                                .is_custom = (flags & (1u << 4)) != 0u,
                            };
                        }
                    }
                    program.ps_meta = meta;
                    program.has_ps_meta = true;
                    return true;
                };
                const size_t scan_back = std::min<size_t>(program.code_offset, 1024u);
                // Shdr stores the stage and header length in bytes 8 and 9. Require
                // both that length and the relative PGM_LO offset to point to this code.
                for (size_t back = 76u; back <= scan_back; back += 4u) {
                    const size_t pos = program.code_offset - back;
                    if (std::memcmp(data.data() + pos, "Shdr", 4) == 0 &&
                        data[pos + 8u] == 2u && size_t(data[pos + 9u]) * 4u == back - 16u &&
                        try_parse_ps_common(pos + 16u, true)) {
                        return program;
                    }
                }
                for (size_t back = 84u; back <= scan_back; back += 4u) {
                    const size_t pos = program.code_offset - back;
                    u32 magic = 0;
                    std::memcpy(&magic, data.data() + pos, sizeof(magic));
                    if (magic == 0x52444853u && data[pos + 6u] == 1u &&
                        try_parse_ps_common(pos + 16u)) {
                        break;
                    }
                }
                if (!program.has_ps_meta) {
                    for (size_t back = 68u; back <= scan_back; back += 4u) {
                        if (try_parse_ps_common(program.code_offset - back)) {
                            break;
                        }
                    }
                }
            }
            return program;
        }
    }
    return std::nullopt;
}

void ScanBuffer(std::span<const u8> data, std::vector<Program>& out) {
    size_t at = 0;
    while (at + sizeof(Signature) - 1 <= data.size()) {
        const void* found =
            std::memchr(data.data() + at, Signature[0], data.size() - at - (sizeof(Signature) - 2));
        if (found == nullptr) {
            break;
        }
        const size_t position = size_t(static_cast<const u8*>(found) - data.data());
        if (data.size() - position >= sizeof(Signature) - 1 &&
            std::memcmp(data.data() + position, Signature, sizeof(Signature) - 1) == 0) {
            if (auto program = ParseProgram(data, position)) {
                out.push_back(*program);
            }
        }
        at = position + 1;
    }
}

bool InflateDcx(std::span<const u8> dcx, std::vector<u8>& out, size_t max_size) {
    out.clear();
    if (dcx.size() < 0x4c || std::memcmp(dcx.data(), "DCX", 4) != 0) {
        return false;
    }
    const auto find_tag = [&](const char* tag) -> size_t {
        const size_t scan_end = std::min<size_t>(dcx.size(), 0x100);
        for (size_t pos = 0; pos + 4 <= scan_end; ++pos) {
            if (std::memcmp(dcx.data() + pos, tag, 4) == 0) {
                return pos;
            }
        }
        return dcx.size();
    };
    const size_t dcs_pos = find_tag("DCS");
    const size_t dca_pos = find_tag("DCA");
    if (dcs_pos + 8 > dcx.size() || dca_pos + 8 > dcx.size()) {
        return false;
    }
    const u32 unpacked_size = (static_cast<u32>(dcx[dcs_pos + 4]) << 24) |
                              (static_cast<u32>(dcx[dcs_pos + 5]) << 16) |
                              (static_cast<u32>(dcx[dcs_pos + 6]) << 8) |
                              static_cast<u32>(dcx[dcs_pos + 7]);
    if (unpacked_size == 0 || (max_size != 0 && unpacked_size > max_size)) {
        return false;
    }
    out.resize(unpacked_size);
    mz_ulong dst_len = unpacked_size;
    const int rc = mz_uncompress(out.data(), &dst_len, dcx.data() + dca_pos + 8,
                                 dcx.size() - dca_pos - 8);
    if (rc != MZ_OK) {
        out.clear();
        return false;
    }
    out.resize(dst_len);
    return true;
}

namespace {

/// Walks `root` and scans every file it holds. False when nothing could be scanned (the folder
/// is not one, or the walk failed before a single file was read).
bool ScanTree(const fs::path& root, Scanner& scanner) {
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        std::fprintf(stderr, "scan-shaders: %s is not a directory\n", root.string().c_str());
        return false;
    }
    std::vector<fs::path> files;
    std::error_code walk_error;
    u64 stat_errors = 0;
    for (auto it = fs::recursive_directory_iterator{root, fs::directory_options::skip_permission_denied, ec};
         it != fs::recursive_directory_iterator{}; it.increment(ec)) {
        if (ec) {
            walk_error = ec;
            break;
        }
        ec.clear();
        if (it->is_regular_file(ec)) {
            files.push_back(it->path());
        } else if (ec) {
            ++stat_errors;
        }
    }
    if (!walk_error && ec) {
        walk_error = ec;
    }
    if (walk_error) {
        if (files.empty()) {
            std::fprintf(stderr, "scan-shaders: walking %s: %s\n", root.string().c_str(),
                         walk_error.message().c_str());
            return false;
        }
        // Scan the files collected so far: a game file's I/O error must not hide the rest.
        std::fprintf(stderr, "scan-shaders: walking %s: %s (continuing with %zu files)\n",
                     root.string().c_str(), walk_error.message().c_str(), files.size());
    }
    std::ranges::sort(files);
    scanner.AddUnreadable(stat_errors);
    std::unordered_map<std::string, std::vector<fs::path>> dat_lists;
    std::unordered_map<std::string, fs::path> dat_by_dir;
    for (const fs::path& path : files) {
        if (Lower(path.extension().string()) == ".dat") {
            const std::string filename = Lower(path.filename().string());
            dat_lists[filename].push_back(path);
            dat_by_dir.emplace(Lower(path.parent_path().string()) + "/" + filename, path);
        }
    }
    std::unordered_map<std::string, fs::path> dat_unique;
    for (const auto& [filename, list] : dat_lists) {
        if (list.size() == 1) {
            dat_unique.emplace(filename, list.front());
        }
    }
    const ScanContext context{root, scanner, dat_unique, dat_by_dir};
    const unsigned workers =
        std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (unsigned i = 0; i < workers; ++i) {
        threads.emplace_back([&] {
            while (true) {
                const size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= files.size()) {
                    return;
                }
                ScanFile(files[index], context);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    return true;
}

} // namespace

int ScanGame(const char* game_dir, const char* out_csv, ProgramVisitor visitor,
             void* visitor_context) {
    const auto start = std::chrono::steady_clock::now();
    const fs::path root{game_dir};
    Scanner scanner{visitor, visitor_context};
    if (!ScanTree(root, scanner)) {
        return 1;
    }
    const auto& hits = scanner.Hits();
    std::map<u32, u64> stages;
    for (const auto& [hash, hit] : hits) {
        ++stages[hit.program.type];
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("Shader scan: %zu programs, %llu blocks in %llu files (%.1f GiB read, %.1f s)\n",
                hits.size(), (unsigned long long)scanner.Entries(),
                (unsigned long long)scanner.Files(),
                double(scanner.Bytes()) / double(1ull << 30), seconds);
    std::printf("  stages:");
    for (const auto& [type, count] : stages) {
        std::printf(" %s(%u) %llu,", StageName(type), type, (unsigned long long)count);
    }
    std::printf("\n  dcx: %llu inflated, %llu not zlib; psarc: %llu archives, %llu entries; "
                "TT: %llu archives, %llu DFLT chunks (%llu ok, %llu failed), %llu other "
                "chunks (LZ2K %llu, Oodle %llu), %llu damaged, %llu window flushes, "
                "%llu raw entries, %.1f MiB out; unreadable files: %llu\n",
                (unsigned long long)scanner.DcxInflated(),
                (unsigned long long)scanner.DcxFailed(), (unsigned long long)scanner.Psarc(),
                (unsigned long long)scanner.PsarcFiles(), (unsigned long long)scanner.TtDat(),
                (unsigned long long)scanner.TtDflt(), (unsigned long long)scanner.TtDfltOk(),
                (unsigned long long)scanner.TtDfltFailed(), (unsigned long long)scanner.TtOther(),
                (unsigned long long)scanner.TtLz2k(), (unsigned long long)scanner.TtOodle(),
                (unsigned long long)scanner.TtDamaged(),
                (unsigned long long)scanner.TtWindowed(),
                (unsigned long long)scanner.TtRaw(),
                double(scanner.TtBytes()) / double(1ull << 20),
                (unsigned long long)scanner.Unreadable());
    if (out_csv != nullptr) {
        std::ofstream out{out_csv, std::ios::binary};
        if (!out) {
            std::fprintf(stderr, "scan-shaders: cannot write %s\n", out_csv);
            return 1;
        }
        out << "hash,stage,type,code_bytes,occurrences,container,file,header_offset,code_offset\n";
        for (const auto& [hash, hit] : hits) {
            out << fmt::format("0x{:016x},{},{},{},{},{},{},{:#x},{:#x}\n", hash,
                               StageName(hit.program.type), hit.program.type, hit.program.length,
                               hit.occurrences, CsvField(hit.container), CsvField(hit.file),
                               hit.program.header_offset, hit.program.code_offset);
        }
        out.flush();
        if (!out) {
            std::fprintf(stderr, "scan-shaders: writing %s failed\n", out_csv);
            return 1;
        }
        std::printf("  programs -> %s\n", out_csv);
    }
    return 0;
}

} // namespace BbShaderScan

extern "C" int bbgpu_scan_shaders(const char* game_dir, const char* out_csv) {
    return BbShaderScan::ScanGame(game_dir, out_csv);
}
