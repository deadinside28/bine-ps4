// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The `.binecap` container and its replay path: a roundtrip of every field, refusals on
// truncated/corrupted files, and a real GCN VS+PS encoded from raw words through the container
// into the v2 translator (SPIR-V, MotionPlan, UpscaleHints). The CLI is run as a separate
// process, exactly as a user would.
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <xxhash.h>

#include "capture/binecap.h"
#include "shader/v2/pipeline.h"

#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace {

namespace Cap = BineCap;
namespace fs = std::filesystem;

int failures = 0;

void Expect(bool condition, std::string_view what) {
    if (!condition) {
        std::printf("FAIL: %s\n", std::string(what).c_str());
        ++failures;
    }
}

// --- raw GCN encoding --------------------------------------------------------------------

void Put64(std::vector<u32>& code, u64 value) {
    code.push_back(u32(value));
    code.push_back(u32(value >> 32));
}

u32 Vop1(u32 opcode, u32 src0, u32 vdst) {
    return (0x3Fu << 25) | (opcode << 9) | src0 | (vdst << 17);
}

u32 Vop2(u32 opcode, u32 src0, u32 src1, u32 vdst) {
    return (opcode << 25) | (256u + src0) | (src1 << 9) | (vdst << 17);
}

/// BUFFER_LOAD_DWORDX4 v[data..data+3], vaddr, s[sharp..sharp+3], offset.
u64 BufferLoadX4(u32 data, u32 vaddr, u32 sharp, u32 offset) {
    const u64 word0 = (0x38ull << 26) | (14ull << 18) | (offset & 0xFFFu);
    // 0x7F in SOFFSET means "no scalar offset"; zero would name s0.
    const u64 word1 = u64(vaddr) | (u64(data) << 8) | (u64(sharp) << 16) | (0x7Full << 24);
    return word0 | (word1 << 32);
}

/// EXP: target (12 = POS0), enable mask, COMPR/DONE/VM flags, four VGPR sources.
u64 Export(u32 target, u32 en, u32 compr, u32 done, u32 vm, u32 x, u32 y, u32 z, u32 w) {
    const u64 word0 = (0x3Eull << 26) | u64(en) | (u64(target) << 4) | (u64(compr) << 10) |
                      (u64(done) << 11) | (u64(vm) << 12);
    const u64 word1 = u64(x) | (u64(y) << 8) | (u64(z) << 16) | (u64(w) << 24);
    return word0 | (word1 << 32);
}

/// A real vertex program: pos = M4x4(s0, offset 0) * (v4, v5, v6, 1).
std::vector<u32> CameraVertex() {
    std::vector<u32> code;
    for (u32 row = 0; row < 4; ++row) {
        Put64(code, BufferLoadX4(8 + row * 4, 0, 0, row * 16));
    }
    for (u32 row = 0; row < 4; ++row) {
        const u32 out = 24 + row;
        code.push_back(Vop2(8, 8 + row * 4, 4, out));     // V_MUL_F32
        code.push_back(Vop2(31, 9 + row * 4, 5, out));    // V_MAC_F32
        code.push_back(Vop2(31, 10 + row * 4, 6, out));   // V_MAC_F32
        code.push_back(Vop2(3, out, 11 + row * 4, out));  // V_ADD_F32
    }
    Put64(code, Export(12, 0xF, 0, 1, 1, 24, 25, 26, 27));
    code.push_back(0xBF810000u); // S_ENDPGM
    return code;
}

/// A real pixel program: v0..v3 = 1.0, EXP MRT0 with a constant alpha of one, ENDPGM.
std::vector<u32> ConstantPixel() {
    std::vector<u32> code;
    for (u32 reg = 0; reg < 4; ++reg) {
        code.push_back(Vop1(1, 242, reg)); // V_MOV_B32 vN, 1.0 (inline float constant)
    }
    Put64(code, Export(0, 0xF, 0, 1, 0, 0, 1, 2, 3));
    code.push_back(0xBF810000u);
    return code;
}

Cap::Record MakeRecord(Cap::Stage stage, u64 hash, std::vector<u32> code) {
    Cap::Record record;
    record.stage = stage;
    record.hash = hash;
    record.code = std::move(code);
    record.user_data = {0x03020100u, 0x07060504u, 0x0b0a0908u, 0x0f0e0d0cu};
    record.subgroup_size = 64;
    record.user_data_mask = 0xFu;
    record.color_formats[0] = Cap::ColorFormat{4, 7, 0, 0}; // Format32, Float
    Cap::Descriptor descriptor;
    descriptor.kind = Cap::DescriptorKind::Buffer;
    descriptor.dword_count = 4;
    descriptor.reg = 0;
    descriptor.dwords = {0x01020304u, 0x11121314u, 0x21222324u, 0x31323334u};
    record.descriptors.push_back(descriptor);
    Cap::ConstantSlice slice;
    slice.slot = 0;
    slice.offset = 0;
    slice.bytes.resize(64);
    for (size_t i = 0; i < slice.bytes.size(); ++i) {
        slice.bytes[i] = u8(i * 3 + 1);
    }
    record.constants.push_back(std::move(slice));
    return record;
}

Cap::File Fixture() {
    Cap::File file;
    file.records.push_back(MakeRecord(Cap::Stage::Vertex, 0x1122334455667788ull, CameraVertex()));
    file.records.push_back(MakeRecord(Cap::Stage::Pixel, 0x99aabbccddeeff00ull, ConstantPixel()));
    return file;
}

// --- tests --------------------------------------------------------------------------------

/// Recompute the header checksum after a deliberate payload edit, so the record parser (not the
/// integrity check) is what rejects the file.
void FixChecksum(std::vector<u8>& bytes) {
    const u64 hash =
        XXH3_64bits(bytes.data() + Cap::HeaderSize, bytes.size() - Cap::HeaderSize);
    for (u32 byte = 0; byte < 8; ++byte) {
        bytes[32 + byte] = u8(hash >> (byte * 8));
    }
}

void TestRoundtrip(const fs::path& dir) {
    const Cap::File file = Fixture();
    std::vector<u8> bytes;
    std::string error;
    Expect(Cap::Serialize(file, bytes, &error), "serialize a two-record file");
    Expect(bytes.size() > Cap::HeaderSize, "serialized file has a payload");
    Expect(std::equal(Cap::Magic.begin(), Cap::Magic.end(), bytes.begin()), "magic");
    Expect(bytes[8] == Cap::Version && bytes[9] == 0 && bytes[10] == 0 && bytes[11] == 0,
           "version 1 in the header");
    Expect(bytes[16] == 2 && bytes[17] == 0, "record count in the header");

    Cap::File decoded;
    Expect(Cap::Deserialize(bytes, decoded, &error), "deserialize the file");
    Expect(decoded == file, "every record field survives the roundtrip");

    const fs::path path = dir / "fixture.binecap";
    Expect(Cap::Save(path, file, &error), "save the fixture");
    Cap::File loaded;
    Expect(Cap::Load(path, loaded, &error), "load the fixture");
    Expect(loaded == file, "saved and loaded file equals the source");

    // A flipped payload byte is caught by the XXH3 checksum.
    std::vector<u8> corrupt = bytes;
    corrupt[corrupt.size() - 1] ^= 0x5A;
    Cap::File scratch;
    Expect(!Cap::Deserialize(corrupt, scratch, &error), "checksum catches a corrupt payload");

    // Every prefix must be refused, not read past its end.
    for (const size_t cut : {size_t(0), size_t(4), size_t(8), size_t(16), size_t(39),
                             size_t(40), size_t(41), bytes.size() / 2, bytes.size() - 1}) {
        if (cut >= bytes.size()) {
            continue;
        }
        Expect(!Cap::Deserialize(std::span<const u8>(bytes.data(), cut), scratch, &error),
               "truncated file is refused");
    }

    // Header fields are validated before any payload allocation.
    corrupt = bytes;
    corrupt[8] = 2; // version 2
    Expect(!Cap::Deserialize(corrupt, scratch, &error), "unknown version is refused");
    corrupt = bytes;
    corrupt[16] = 0xFF; // a record count of 255 in a two-record file
    corrupt[17] = 0;
    corrupt[18] = 0;
    corrupt[19] = 0;
    Expect(!Cap::Deserialize(corrupt, scratch, &error), "record count is validated");
    corrupt = bytes;
    corrupt[24] ^= 1; // payload size
    Expect(!Cap::Deserialize(corrupt, scratch, &error), "payload size is validated");

    // With a valid checksum the rejection must come from the record parser itself: the first
    // record starts at HeaderSize + 16, where its GCN word count lives.
    corrupt = bytes;
    for (u32 byte = 0; byte < 4; ++byte) {
        corrupt[Cap::HeaderSize + 16 + byte] = 0; // zero GCN words
    }
    FixChecksum(corrupt);
    std::string record_error;
    Expect(!Cap::Deserialize(corrupt, scratch, &record_error),
           "a record with zero GCN words is refused after the checksum passes");
    Expect(record_error.find("GCN code size") != std::string::npos,
           "the refusal comes from the record parser, not the checksum");

    Cap::File empty;
    Expect(!Cap::Serialize(empty, bytes, &error), "an empty capture is refused");
}

void TestTranslation(const Cap::File& file) {
    using namespace GcnV2;
    const Cap::Record* vertex = nullptr;
    const Cap::Record* pixel = nullptr;
    for (const Cap::Record& record : file.records) {
        if (record.stage == Cap::Stage::Vertex) {
            vertex = &record;
        } else if (record.stage == Cap::Stage::Pixel) {
            pixel = &record;
        }
    }
    Expect(vertex != nullptr && pixel != nullptr, "fixture has both stages");
    if (vertex == nullptr || pixel == nullptr) {
        return;
    }
    const Translation vs =
        Translate(vertex->code, Spirv::Stage::Vertex, nullptr, 64, nullptr, 65535, nullptr,
                  nullptr, nullptr, nullptr, vertex->user_data_mask, vertex->user_data_vertex);
    Expect(vs.ok, "the captured VS compiles through v2");
    if (vs.ok) {
        Expect(vs.motion.camera_layout == Ps4Abi::CameraLayout::ViewProjection4x4,
               "the VS motion plan finds the 4x4 camera");
        Expect(vs.motion.Valid() && vs.motion.camera_slot == 0 && vs.motion.camera_offset == 0,
               "camera slot/offset come from the V# in s0");
        Expect(vs.upscale.vs_role == Ps4Abi::VsRole::Scene3D, "the VS is a 3D scene pass");
        Expect(!vs.spirv.empty() && vs.spirv[0] == 0x07230203u, "the VS emits a SPIR-V module");
    }
    Spirv::FragmentStageInfo fragment{};
    const Translation ps =
        Translate(pixel->code, Spirv::Stage::Fragment, nullptr, 64, nullptr, 65535, nullptr,
                  nullptr, nullptr, &fragment);
    Expect(ps.ok, "the captured PS compiles through v2");
    if (ps.ok) {
        Expect(ps.upscale.ps_class == Ps4Abi::PsMaterialClass::Opaque,
               "a constant alpha=1 MRT0 export is opaque");
        Expect(!ps.spirv.empty() && ps.spirv[0] == 0x07230203u, "the PS emits a SPIR-V module");
    }
}

int Run(const fs::path& executable, const std::string& arguments, const fs::path& log) {
    const std::string command = "'" + executable.string() + "' " + arguments + " > '" +
                                log.string() + "' 2>&1";
    const int status = std::system(command.c_str());
#ifdef _WIN32
    return status;
#else
    if (status == -1 || !WIFEXITED(status)) {
        return -1;
    }
    return WEXITSTATUS(status);
#endif
}

std::string ReadLog(const fs::path& log) {
    std::ifstream stream(log, std::ios::binary | std::ios::ate);
    if (!stream) {
        return {};
    }
    const std::streamoff size = stream.tellg();
    std::string text(size_t(size), '\0');
    stream.seekg(0);
    stream.read(text.data(), std::streamsize(text.size()));
    return text;
}

void TestCli(int argc, char** argv, const fs::path& dir) {
    const fs::path executable =
        fs::absolute(fs::path(argc > 0 ? argv[0] : "out/gpu/binecap-test")).parent_path() /
        "bine-replay";
    if (!fs::exists(executable)) {
        std::printf("FAIL: CLI %s is not built\n", executable.string().c_str());
        ++failures;
        return;
    }
    const fs::path capture = dir / "fixture.binecap";
    const fs::path log = dir / "cli.log";

    Expect(Run(executable, "--inspect '" + capture.string() + "'", log) == 0, "CLI --inspect");
    std::string output = ReadLog(log);
    Expect(output.find("records=2") != std::string::npos, "inspect prints the record count");
    Expect(output.find("stage=vs") != std::string::npos &&
               output.find("stage=ps") != std::string::npos,
           "inspect prints both stages");
    Expect(output.find("user_data=4 dwords") != std::string::npos,
           "inspect prints the user data");
    Expect(output.find("V#=1") != std::string::npos, "inspect counts the V# descriptors");
    Expect(output.find("constants=1") != std::string::npos, "inspect counts the constant slices");

    Expect(Run(executable, "--compile '" + capture.string() + "'", log) == 0, "CLI --compile");
    output = ReadLog(log);
    Expect(output.find("compile: ok") != std::string::npos, "compile reports both records ok");
    Expect(output.find("motion: camera=viewproj4x4") != std::string::npos,
           "compile prints the motion plan");
    Expect(output.find("upscale: vs_role=Scene3D") != std::string::npos,
           "compile prints the upscale hints");
    Expect(output.find("spirv=") != std::string::npos, "compile prints the SPIR-V size");
    Expect(output.find("structural=ok") != std::string::npos, "SPIR-V passes the structural check");

    Expect(Run(executable, "--diff '" + capture.string() + "' '" + capture.string() + "'", log) ==
               0,
           "CLI --diff of a file with itself");
    output = ReadLog(log);
    Expect(output.find("identical") != std::string::npos, "diff reports identical records");

    // A compute program without COMPUTE_* dispatch state must be refused, not compiled with
    // guessed LocalSize/TGID/LDS values.
    Cap::File compute_capture;
    compute_capture.records.push_back(
        MakeRecord(Cap::Stage::Compute, 0x1234ull, {0xBF810000u})); // S_ENDPGM
    const fs::path compute_file = dir / "compute.binecap";
    std::string compute_error;
    Expect(Cap::Save(compute_file, compute_capture, &compute_error),
           "save a compute-only capture");
    Expect(Run(executable, "--compile '" + compute_file.string() + "'", log) != 0,
           "CLI --compile of a compute capture fails");
    Expect(ReadLog(log).find("reason=compute_info") != std::string::npos,
           "the compute refusal names the missing dispatch state");

    const Cap::File file = Fixture();
    const fs::path raw = dir / "vs.bin";
    {
        std::ofstream stream(raw, std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(file.records[0].code.data()),
                     std::streamsize(file.records[0].code.size() * sizeof(u32)));
    }
    const fs::path packed = dir / "packed.binecap";
    Expect(Run(executable,
               "--pack-raw vs '" + raw.string() + "' -o '" + packed.string() + "'", log) == 0,
           "CLI --pack-raw");
    Cap::File roundtrip;
    std::string error;
    Expect(Cap::Load(packed, roundtrip, &error), "the packed file loads");
    if (roundtrip.records.size() == 1) {
        Expect(roundtrip.records[0].stage == Cap::Stage::Vertex &&
                   roundtrip.records[0].code == file.records[0].code,
               "pack-raw preserves the stage and code");
        Expect(roundtrip.records[0].hash != 0, "pack-raw hashes the code");
    } else {
        Expect(false, "pack-raw writes one record");
    }
}

} // namespace

int main(int argc, char** argv) {
    const fs::path dir =
        fs::temp_directory_path() /
        ("binecap-test-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ignored;
    fs::create_directories(dir, ignored);

    TestRoundtrip(dir);
    Cap::File file;
    std::string error;
    if (Cap::Load((dir / "fixture.binecap").string(), file, &error)) {
        TestTranslation(file);
    } else {
        std::printf("FAIL: fixture: %s\n", error.c_str());
        ++failures;
    }
    TestCli(argc, argv, dir);

    fs::remove_all(dir, ignored);
    if (failures != 0) {
        std::printf("binecap-test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("binecap-test: ok\n");
    return 0;
}
