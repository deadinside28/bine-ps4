// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the pipeline cache after an update (shader_rebuild.h). A build whose shader
// compiler writes other SPIR-V (PipelineStore::ShaderBinaryVersion) used to clear the cache: the
// first session after every update compiled each shader again while the game ran. The cache
// keeps the inputs of every compilation (BbShaderCapture::TakeInput, ".in"); before the game
// maps its memory, those are translated again here, the SPIR-V and metadata rewritten and the
// cache marked as this build's. The pipeline keys stay valid (their permutation hashes do not
// depend on the compiler's output) and preload as usual; the driver compiles the pipelines at
// start, not in the middle of a fight.
#include "render/shader_rebuild.h"
#include "render/shader_recipes_v2.h"
#include "render/v2_jitter_shader.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <string>
#include <span>
#include <optional>
#include <tuple>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cerrno>
#include <cstddef>
#include <atomic>
#include <thread>
#include <chrono>

#include <miniz.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#include <sys/mman.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <sys/resource.h>
#include <sys/wait.h>
#include <csetjmp>
#include <dlfcn.h>
#include <ucontext.h>
#include <csignal>
#include <unistd.h>
#endif

#include "common/hash.h"
#include "common/path_util.h"
#include "common/thread.h"
#include "common/serdes.h"
#include "render/pipeline.h"
#include "render/pipeline_store.h"
#include "render/shader_capture.h"
#include "render/shader_v2.h"
#include "render/shader_v2_input.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/specialization.h"
#include "render/shader_rebuild_internal.h"

namespace BbShaderRebuild {

namespace {
constexpr u32 CacheMagic = 0x42425043u;
} // namespace
std::vector<u8> ReadFile(const fs::path& path) {
    std::ifstream file{path, std::ios::binary};
    return {std::istreambuf_iterator<char>(file), {}};
}

namespace {
bool WriteFile(const fs::path& path, std::span<const u8> bytes) {
    fs::path temp = path;
    temp += ".tmp";
    {
        std::ofstream file{temp, std::ios::binary | std::ios::trunc};
        file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        if (!file) {
            return false;
        }
    }
    std::error_code ec;
    fs::rename(temp, path, ec);
    return !ec;
}

} // namespace
std::string HexName(u64 value) {
    char name[32];
    std::snprintf(name, sizeof(name), "%#018llx", (unsigned long long)value);
    return name;
}

bool ShaderV2InputKey(const fs::path& path, u64& key) {
    // SerializeV2Input (shader_v2_input.cpp): version u32, key u64, pgm_hash u64, sw_stage u32,
    // hw_stage u32, stage_state u64, then the draw state.
    std::array<u8, 40> head{};
    std::ifstream file{path, std::ios::binary};
    if (!file.read(reinterpret_cast<char*>(head.data()), std::streamsize(head.size()))) {
        return false;
    }
    u32 version = 0, sw_stage = 0;
    u64 pgm_hash = 0, stage_state = 0;
    std::memcpy(&version, head.data(), sizeof(version));
    std::memcpy(&pgm_hash, head.data() + 12, sizeof(pgm_hash));
    std::memcpy(&sw_stage, head.data() + 20, sizeof(sw_stage));
    std::memcpy(&stage_state, head.data() + 28, sizeof(stage_state));
    if (version != Vulkan::PipelineStore::ShaderV2InputVersion) {
        return false;
    }
    key = Vulkan::PipelineStore::ShaderV2ModuleKey(
        Vulkan::ShaderV2::StageHash(pgm_hash, sw_stage, stage_state));
    return true;
}

namespace {
struct Translated {
    std::vector<u32> spv;
    std::vector<u8> info; ///< Shader::Info::Serialize of the translated program
};

/// One unit a worker translates: a recipe program (all its permutations), one cache input whose
/// SPIR-V is missing (an older build's, another GPU's, or a cleared one), or one `.v2in` record
/// whose module is missing (shader_v2_input.h).
struct ImportTask {
    const RecipeProgram* program = nullptr;
    u64 hash = 0;
    size_t perm = 0;
    fs::path input;    ///< the cache's `.in` when this task translates one
    fs::path v2_input; ///< the cache's `.v2in` when this task rebuilds a v2 module
    u64 v2_key = 0;
};

bool TranslateV2Input(const fs::path& input_path, u64 key, const Shader::Profile& profile,
                      const fs::path& out);
void AddV2Tasks(const fs::path& dir, const std::unordered_set<u64>& skip,
                std::vector<ImportTask>& tasks);
#ifndef _WIN32
void RunTasks(const fs::path& dir, const fs::path& staging, const std::vector<ImportTask>& tasks,
              const GameShaders* game, const Shader::Profile& profile,
              const std::pair<u64, u64>& motion);
#endif

/// Translates one record again with `profile`; nullopt when its memory cannot be mapped.
/// The legacy (v1) translator is gone (14C): an old `.in` record has no rebuild path, and its
/// module is never bound again, so the record is skipped (the caller leaves it as it is).
std::optional<Translated> Translate(BbShaderCapture::Input& in, const Shader::Profile& profile) {
    (void)in;
    (void)profile;
    return std::nullopt;
}

/// A permutation's metadata with the new compiler's info and this build's binary version
/// (PipelineStore::SaveShaderMeta's layout); empty when `meta` is not readable. `motion`: the
/// object motion buffer addresses to store instead of the old ones (imported recipes).
std::vector<u8> RewriteMeta(std::vector<u8>&& meta, const std::vector<u8>& info,
                            const std::pair<u64, u64>* motion = nullptr) {
    Serialization::Archive ar{std::move(meta)};
    Serialization::Reader reader{ar};
    u32 meta_version{}, binary_version{};
    u64 perm_hash{}, perm_idx{}, motion_params{}, motion_positions{};
    reader.Read(meta_version);
    reader.Read(binary_version);
    if (meta_version != Vulkan::PipelineStore::ShaderMetaVersion) {
        return {};
    }
    reader.Read(perm_hash);
    reader.Read(perm_idx);
    reader.Read(motion_params);
    reader.Read(motion_positions);
    if (motion) {
        std::tie(motion_params, motion_positions) = *motion;
    }
    Shader::Info old_info{};
    Shader::StageSpecialization spec{};
    spec.info = &old_info;
    spec.Deserialize(ar);
    spec.start = Shader::Backend::StageStart(spec.runtime_info.sw_stage == Shader::SwStage::Vertex,
                                             spec.start);
    spec.runtime_info.NormalizeColorBuffers(false);
    Serialization::Archive out;
    Serialization::Writer writer{out};
    writer.Write(Vulkan::PipelineStore::ShaderMetaVersion);
    writer.Write(Vulkan::PipelineStore::CurrentShaderBinaryVersion());
    writer.Write(perm_hash);
    writer.Write(perm_idx);
    writer.Write(motion_params);
    writer.Write(motion_positions);
    spec.Serialize(out);
    auto bytes = out.TakeOff();
    bytes.insert(bytes.end(), info.begin(), info.end());
    return bytes;
}

/// Rebuilds one game's cache directory (in a child process: a compiler assertion ends only it).
bool RebuildDirectory(const fs::path& dir, const Shader::Profile& profile, u32& translated,
                      u32& failed) {
    struct Record {
        fs::path path;
        BbShaderCapture::Input input;
    };
    std::map<u64, std::map<u64, Record>> programs; // pgm_hash -> perm_idx -> record
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        if (entry.path().extension() != ".in") {
            continue;
        }
        Record record{entry.path(), {}};
        const auto bytes = ReadFile(entry.path());
        if (!BbShaderCapture::ReadInput(bytes, record.input)) {
            fs::remove(entry.path(), ec); // another layout: of no use to this build
            continue;
        }
        const u64 hash = record.input.pgm_hash, perm = record.input.perm_idx;
        programs[hash].emplace(perm, std::move(record));
    }
    for (auto& [pgm_hash, perms] : programs) {
        std::vector<u8> program_info; // the first permutation's, as the cache keeps it
        for (auto& [perm_idx, record] : perms) {
            std::optional<Translated> result;
            try {
                result = Translate(record.input, profile);
            } catch (const std::exception&) {
                result.reset();
            }
            const std::string name = HexName(pgm_hash) + "_" + std::to_string(perm_idx);
            if (!result) {
                // Its old SPIR-V and metadata would pair with this build: dropped, compiled in
                // the game when it is needed again.
                fs::remove(dir / (name + ".spv"), ec);
                fs::remove(dir / (HexName(HashCombine(pgm_hash, perm_idx)) + ".meta"), ec);
                ++failed;
                continue;
            }
            if (program_info.empty()) {
                program_info = result->info;
            }
            const auto* words = reinterpret_cast<const u8*>(result->spv.data());
            if (!WriteFile(dir / (name + ".spv"), {words, result->spv.size() * sizeof(u32)})) {
                return false;
            }
            const fs::path meta_path = dir / (HexName(HashCombine(pgm_hash, perm_idx)) + ".meta");
            if (fs::exists(meta_path, ec)) {
                std::vector<u8> meta;
                try {
                    meta = RewriteMeta(ReadFile(meta_path), program_info);
                } catch (const std::exception&) {
                    meta.clear();
                }
                if (meta.empty()) {
                    fs::remove(meta_path, ec);
                } else if (!WriteFile(meta_path, meta)) {
                    return false;
                }
            }
            ++translated;
        }
    }
    // The v2 modules whose inputs the cache kept (BlobStore::Clear moves `.v2` away and keeps
    // `.v2in`): translated again for this build's module version, without the game.
    std::vector<ImportTask> v2_tasks;
    AddV2Tasks(dir, {}, v2_tasks);
    if (!v2_tasks.empty()) {
        const fs::path staging = dir / "v2rebuild.tmp";
        ec.clear();
        fs::remove_all(staging, ec);
        fs::create_directories(staging, ec);
#ifdef _WIN32
        for (const auto& task : v2_tasks) {
            TranslateV2Input(task.v2_input, task.v2_key, profile, staging);
        }
#else
        RunTasks(dir, staging, v2_tasks, nullptr, profile, {0, 0});
#endif
        for (const auto& entry : fs::directory_iterator{staging, ec}) {
            if (entry.path().extension() != ".v2") {
                continue;
            }
            const fs::path to = dir / entry.path().filename();
            fs::remove(to, ec);
            fs::rename(entry.path(), to, ec);
            if (!ec) {
                ++translated;
            }
        }
        fs::remove_all(staging, ec);
    }
    return true;
}

/// The recipe pack: "BBSR", the versions it was written for, then a zlib stream of the programs
/// (per permutation: its input record without code, its metadata and the programs its regions
/// held, by hash) and the pipeline keys built only from them.
constexpr std::array<char, 4> RecipeMagic{'B', 'B', 'S', 'R'};
constexpr u32 RecipeVersion = 1;

struct Bytes {
    std::vector<u8> out;
    std::span<const u8> in;
    size_t at = 0;
    bool ok = true;
    template <typename T>
    void Put(const T& value) {
        const auto* p = reinterpret_cast<const u8*>(&value);
        out.insert(out.end(), p, p + sizeof(T));
    }
    void PutBlob(std::span<const u8> blob) {
        Put(u32(blob.size()));
        out.insert(out.end(), blob.begin(), blob.end());
    }
    template <typename T>
    T Get() {
        T value{};
        if (at + sizeof(T) > in.size()) {
            ok = false;
            return value;
        }
        std::memcpy(&value, in.data() + at, sizeof(T));
        at += sizeof(T);
        return value;
    }
    std::vector<u8> GetBlob() {
        const u32 size = Get<u32>();
        if (!ok || size > in.size() - at) {
            ok = false;
            return {};
        }
        std::vector<u8> blob(in.begin() + at, in.begin() + at + size);
        at += size;
        return blob;
    }
};

/// The permutation hashes a pipeline key's stages use (graphics: every stage; compute: one).
std::vector<u64> KeyStages(std::span<const u8> bytes) {
    Serialization::Archive ar{std::vector<u8>(bytes.begin(), bytes.end())};
    Serialization::Reader reader{ar};
    u32 version{}, is_compute{};
    reader.Read(version);
    if (version != Vulkan::PipelineStore::PipelineKeyVersion) {
        return {};
    }
    reader.Read(is_compute);
    if (is_compute) {
        Vulkan::ComputePipelineKey key{};
        key.Deserialize(ar);
        return {key.value};
    }
    Vulkan::GraphicsPipelineKey key{};
    key.Deserialize(ar);
    std::vector<u64> stages;
    for (const u64 hash : key.stage_hashes) {
        if (hash) {
            stages.push_back(hash);
        }
    }
    return stages;
}

} // namespace
bool ReadPack(const fs::path& path, std::vector<RecipeProgram>& programs,
              std::vector<RecipeKey>& keys) {
    const auto file = ReadFile(path);
    Bytes header{.in = file};
    std::array<char, 4> magic{};
    for (char& c : magic) {
        c = header.Get<char>();
    }
    if (magic != RecipeMagic || header.Get<u32>() != RecipeVersion ||
        header.Get<u32>() != BbShaderCapture::InputVersion ||
        header.Get<u32>() != BbShaderCapture::InputLayoutId() ||
        header.Get<u32>() != Vulkan::PipelineStore::ShaderMetaVersion ||
        header.Get<u32>() != Vulkan::PipelineStore::PipelineKeyVersion) {
        return false;
    }
    const u64 raw_size = header.Get<u64>();
    if (!header.ok || raw_size > (u64{1} << 31)) {
        return false;
    }
    std::vector<u8> raw(raw_size);
    mz_ulong size = mz_ulong(raw_size);
    if (mz_uncompress(raw.data(), &size, file.data() + header.at, file.size() - header.at) !=
            MZ_OK ||
        size != raw_size) {
        return false;
    }
    Bytes body{.in = raw};
    programs.resize(body.Get<u32>());
    for (auto& program : programs) {
        program.hash = body.Get<u64>();
        program.perms.resize(body.Get<u32>());
        for (auto& perm : program.perms) {
            perm.input = body.GetBlob();
            perm.meta = body.GetBlob();
            perm.refs.resize(body.Get<u32>());
            for (auto& ref : perm.refs) {
                ref.address = body.Get<u64>();
                ref.hash = body.Get<u64>();
                ref.size = body.Get<u32>();
            }
            if (!body.ok) {
                return false;
            }
        }
    }
    keys.resize(body.Get<u32>());
    for (auto& key : keys) {
        const auto name = body.GetBlob();
        key.name.assign(name.begin(), name.end());
        key.bytes = body.GetBlob();
    }
    return body.ok && body.at == raw.size();
}


/// Writes a recipe pack (ReadPack's layout); its size in bytes, 0 when it could not be written.
size_t WritePack(const std::vector<RecipeProgram>& programs, const std::vector<RecipeKey>& keys,
                 const fs::path& path) {
    Bytes body;
    body.Put(u32(programs.size()));
    for (const auto& program : programs) {
        body.Put(program.hash);
        body.Put(u32(program.perms.size()));
        for (const auto& perm : program.perms) {
            body.PutBlob(perm.input);
            body.PutBlob(perm.meta);
            body.Put(u32(perm.refs.size()));
            for (const auto& ref : perm.refs) {
                body.Put(ref.address);
                body.Put(ref.hash);
                body.Put(ref.size);
            }
        }
    }
    body.Put(u32(keys.size()));
    for (const auto& key : keys) {
        body.PutBlob({reinterpret_cast<const u8*>(key.name.data()), key.name.size()});
        body.PutBlob(key.bytes);
    }
    std::vector<u8> packed(mz_compressBound(mz_ulong(body.out.size())));
    mz_ulong packed_size = mz_ulong(packed.size());
    if (mz_compress2(packed.data(), &packed_size, body.out.data(), mz_ulong(body.out.size()),
                     MZ_BEST_COMPRESSION) != MZ_OK) {
        return 0;
    }
    Bytes file;
    for (const char c : RecipeMagic) {
        file.Put(c);
    }
    file.Put(RecipeVersion);
    file.Put(BbShaderCapture::InputVersion);
    file.Put(BbShaderCapture::InputLayoutId());
    file.Put(Vulkan::PipelineStore::ShaderMetaVersion);
    file.Put(Vulkan::PipelineStore::PipelineKeyVersion);
    file.Put(u64(body.out.size()));
    file.out.insert(file.out.end(), packed.begin(), packed.begin() + packed_size);
    return WriteFile(path, file.out) ? file.out.size() : 0;
}
namespace {
/// The program hashes a cache directory has translated (its SPIR-V).
std::unordered_set<u64> CachedPrograms(const fs::path& dir) {
    std::unordered_set<u64> hashes;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        const auto ext = entry.path().extension();
        if (ext == ".spv") { // not .in: a cleared cache keeps those (BlobStore::Clear)
            hashes.insert(std::strtoull(entry.path().stem().string().c_str(), nullptr, 16));
        }
    }
    return hashes;
}

/// The guest addresses a motion-vector shader writes to. `--precompile` has no game to supply
/// them: the recipe's own record keeps the addresses the game used when it was captured, so the
/// SPIR-V and metadata still describe the same buffer (0 stays 0 for shaders without motion).
std::pair<u64, u64> EffectiveMotion(const std::pair<u64, u64>& motion,
                                    const BbShaderCapture::Input& in) {
    if (motion.first != 0 || motion.second != 0) {
        return motion;
    }
    return {in.params_address, in.positions_address};
}

/// Translates one recipe program's permutations into `out` (all of them or none).
bool TranslateRecipe(const RecipeProgram& program, const GameShaders& game,
                     const Shader::Profile& profile, const std::pair<u64, u64>& motion,
                     const fs::path& out) {
    std::vector<fs::path> written;
    const auto fail = [&] {
        std::error_code ec;
        for (const auto& path : written) {
            fs::remove(path, ec);
        }
        return false;
    };
    const auto* code = game.Code(program.hash);
    if (!code) {
        return false;
    }
    std::vector<u8> program_info;
    for (size_t perm_idx = 0; perm_idx < program.perms.size(); ++perm_idx) {
        const auto& perm = program.perms[perm_idx];
        BbShaderCapture::Input in;
        if (!BbShaderCapture::ReadInput(perm.input, in, true) || in.pgm_hash != program.hash ||
            in.perm_idx != perm_idx) {
            return fail();
        }
        in.code = *code;
        for (const auto& ref : perm.refs) {
            const auto* ref_code = game.Code(ref.hash);
            if (!ref_code || ref.size > ref_code->size() * sizeof(u32)) {
                return fail();
            }
            if (ref.address == ~u64{0}) {
                in.vs_copy = *ref_code;
                continue;
            }
            const auto* bytes = reinterpret_cast<const u8*>(ref_code->data());
            in.regions.push_back({ref.address, std::vector<u8>(bytes, bytes + ref.size)});
        }
        const auto perm_motion = EffectiveMotion(motion, in);
        in.params_address = perm_motion.first;
        in.positions_address = perm_motion.second;
        std::optional<Translated> result;
        try {
            result = Translate(in, profile);
        } catch (const std::exception&) {
            result.reset();
        }
        if (!result) {
            return fail();
        }
        if (program_info.empty()) {
            program_info = result->info;
        }
        const std::string name = HexName(program.hash) + "_" + std::to_string(perm_idx);
        std::vector<u8> meta;
        try {
            meta = RewriteMeta(std::vector<u8>(perm.meta), program_info, &perm_motion);
        } catch (const std::exception&) {
            meta.clear();
        }
        if (meta.empty()) {
            return fail();
        }
        const auto* words = reinterpret_cast<const u8*>(result->spv.data());
        const fs::path spv_path = out / (name + ".spv");
        const fs::path in_path = out / (name + ".in");
        const fs::path meta_path =
            out / (HexName(HashCombine(program.hash, u64(perm_idx))) + ".meta");
        written.insert(written.end(), {spv_path, in_path, meta_path});
        if (!WriteFile(spv_path, {words, result->spv.size() * sizeof(u32)}) ||
            !WriteFile(in_path, BbShaderCapture::WriteInput(in)) || !WriteFile(meta_path, meta)) {
            return fail();
        }
    }
    return true;
}


#ifdef _WIN32
/// Windows has no fork: this program again with `args` (bb-probe), its exit code, -1 when it could
/// not run. A translator crash ends only that process.
int RunSelf(std::initializer_list<std::string> args, bool below_normal = false) {
    wchar_t exe[MAX_PATH];
    if (!GetModuleFileNameW(nullptr, exe, MAX_PATH)) {
        return -1;
    }
    std::wstring command = L"\"" + std::wstring{exe} + L"\"";
    for (const auto& arg : args) {
        command += L" \"" + fs::path{arg}.wstring() + L"\"";
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe, command.data(), nullptr, nullptr, TRUE,
                        below_normal ? BELOW_NORMAL_PRIORITY_CLASS : 0, nullptr, nullptr, &startup,
                        &process)) {
        return -1;
    }
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = DWORD(-1);
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return int(code);
}
#endif

/// One cache directory translated again (the child of RebuildCaches): 0 when it all went through.
int RebuildOneDir(const fs::path& dir) {
    auto header = ReadFile(dir / "profile.bin");
    if (header.size() != HeaderWords * 4 + sizeof(Shader::Profile)) {
        // Not silent: a truncated or missing profile.bin used to just fail the child.
        std::fprintf(stderr, "Shader cache %s: missing or invalid profile.bin (expected %zu bytes, got %zu)\n",
                     dir.string().c_str(), HeaderWords * 4 + sizeof(Shader::Profile), header.size());
        return 1;
    }
    // Seed per-title profile defaults (e.g. CUSA03173 / CUSA00004) inside the forked rebuild
    // child before computing `ShaderV2ModuleKey` and translating Ready/v2 modules.
    const std::string title_serial = dir.filename().string();
    if (!title_serial.empty()) {
        BineHost::SelectGameProfile(title_serial.c_str());
    }
    Shader::Profile profile{};
    std::memcpy(&profile, header.data() + HeaderWords * 4, sizeof(profile));
    u32 translated = 0, failed = 0;
    const bool ok = RebuildDirectory(dir, profile, translated, failed);
    std::printf("Shader cache %s: %u shaders translated again for this build, %u left to "
                "compile in the game\n",
                dir.filename().string().c_str(), translated, failed);
    std::fflush(stdout);
    return ok ? 0 : 1;
}
} // namespace

int RebuildOne(const std::filesystem::path& dir) {
    return RebuildOneDir(dir);
}

int RebuildCaches() {
    if (bb_env_off("BB_PIPELINE_CACHE")) {
        return 0;
    }
    const fs::path root = Common::FS::GetUserPath(Common::FS::PathType::CacheDir);
    std::error_code ec;
    int rebuilt = 0;
    for (const auto& entry : fs::directory_iterator{root, ec}) {
        if (!entry.is_directory(ec)) {
            continue;
        }
        const fs::path dir = entry.path();
        auto header = ReadFile(dir / "profile.bin");
        if (header.size() != HeaderWords * 4 + sizeof(Shader::Profile)) {
            continue;
        }
        u32 versions[HeaderWords];
        std::memcpy(versions, header.data(), sizeof(versions));
        if (versions[0] != CacheMagic ||
            versions[1] == Vulkan::PipelineStore::CurrentShaderBinaryVersion() ||
            versions[2] != Vulkan::PipelineStore::ShaderMetaVersion ||
            versions[3] != Vulkan::PipelineStore::PipelineKeyVersion) {
            continue; // this build's already, or one the pipeline cache clears
        }
        Shader::Profile profile{};
        std::memcpy(&profile, header.data() + HeaderWords * 4, sizeof(profile));
        // BB_GCN_NAN changes the translated SPIR-V, but the translation below runs with the
        // profile the cache was made with. Give it the current rules and store them: otherwise
        // this version stamps modules the pipeline cache then drops for the profile mismatch, and
        // every switch of the switch translates the whole cache twice.
        const bool gcn_nan = bb_env_on("BB_GCN_NAN") != 0;
        if (profile.gcn_nan != gcn_nan) {
            profile.gcn_nan = gcn_nan;
            std::memcpy(header.data() + HeaderWords * 4, &profile, sizeof(profile));
            if (!WriteFile(dir / "profile.bin", header)) {
                continue; // the pipeline cache would drop these modules as well
            }
        }
        const auto start = std::chrono::steady_clock::now();
        std::fflush(stdout);
#ifdef _WIN32
        const bool rebuilt_ok = RunSelf({"--rebuild-shader-cache", dir.string()}) == 0;
#else
        const pid_t child = fork();
        if (child == 0) {
            _exit(RebuildOneDir(dir));
        }
        int status = 0;
        const bool rebuilt_ok = child >= 0 && waitpid(child, &status, 0) == child &&
                                WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
        if (!rebuilt_ok) {
            std::printf("Shader cache %s: rebuilding failed, it is compiled again in the game\n",
                        dir.filename().string().c_str());
            continue;
        }
        versions[1] = Vulkan::PipelineStore::CurrentShaderBinaryVersion();
        std::memcpy(header.data(), versions, sizeof(versions));
        if (WriteFile(dir / "profile.bin", header)) {
            ++rebuilt;
        }
        std::printf("Shader cache %s: rebuilt in %.1f s\n", dir.filename().string().c_str(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    return rebuilt;
}


int ExportRecipes(const char* cache_dir, const char* game_dir, const char* out_path) {
    if (const int rc = ExportRecipesV2(cache_dir, game_dir, out_path); rc >= 0) return rc;
    const fs::path dir{cache_dir};
    GameShaders game;
    game.ScanAll(game_dir);
    std::printf("Shader recipes: %zu programs in the game's files\n", game.Count());
    if (game.Count() == 0) {
        // A mistyped folder used to give up with no word about where it looked.
        std::fprintf(stderr, "Shader recipes: no shader programs found in '%s' (checked dvdroot_ps4/shader, shader and eboot.bin)\n", game_dir);
        return 1;
    }
    std::map<u64, std::map<u64, BbShaderCapture::Input>> records;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        BbShaderCapture::Input input;
        if (entry.path().extension() == ".in" &&
            BbShaderCapture::ReadInput(ReadFile(entry.path()), input)) {
            const u64 hash = input.pgm_hash, perm = input.perm_idx;
            records[hash].emplace(perm, std::move(input));
        }
    }
    std::vector<RecipeProgram> programs;
    std::unordered_set<u64> perm_hashes;
    u32 not_found = 0, other_code = 0, gaps = 0, unknown_programs = 0, no_meta = 0, refs = 0;
    for (auto& [hash, perms] : records) {
        const auto* code = game.Code(hash);
        if (!code) {
            ++not_found;
            continue;
        }
        RecipeProgram program{.hash = hash};
        bool ok = true;
        for (auto& [perm_idx, in] : perms) {
            // Indices must run from 0 without gaps: a program's permutations are matched by index.
            if (perm_idx != program.perms.size()) {
                ++gaps;
                ok = false;
                break;
            }
            if (in.code != *code) {
                ++other_code;
                ok = false;
                break;
            }
            RecipePerm perm;
            // Guest memory the compiler read: data stays, programs (code of the game) become
            // references the import fills from the player's own files.
            std::vector<BbShaderCapture::Input::Region> data;
            for (auto& region : in.regions) {
                if (const auto found = game.Find(region.bytes)) {
                    perm.refs.push_back({region.address, *found, u32(region.bytes.size())});
                    ++refs;
                    continue;
                }
                u32 first = 0;
                if (region.bytes.size() >= 4) {
                    std::memcpy(&first, region.bytes.data(), sizeof(first));
                }
                if (first == 0xBEEB03FFu ||
                    memmem(region.bytes.data(), region.bytes.size(), "OrbShdr", 7)) {
                    ok = false; // code that is not one of the game's programs from its start
                    break;
                }
                data.push_back(std::move(region));
            }
            if (ok && !in.vs_copy.empty()) {
                const auto* bytes = reinterpret_cast<const u8*>(in.vs_copy.data());
                const auto found = game.Find({bytes, in.vs_copy.size() * sizeof(u32)});
                const auto* found_code = found ? game.Code(*found) : nullptr;
                if (found_code && found_code->size() == in.vs_copy.size()) {
                    perm.refs.push_back({~u64{0}, *found, u32(in.vs_copy.size() * sizeof(u32))});
                } else {
                    ok = false;
                }
            }
            if (!ok) {
                ++unknown_programs;
                break;
            }
            in.regions = std::move(data);
            in.code.clear();
            in.vs_copy.clear();
            perm.input = BbShaderCapture::WriteInput(in);
            perm.meta = ReadFile(dir / (HexName(HashCombine(hash, perm_idx)) + ".meta"));
            if (perm.meta.empty()) {
                ++no_meta;
                ok = false;
                break;
            }
            program.perms.push_back(std::move(perm));
        }
        if (!ok || program.perms.empty()) {
            continue;
        }
        for (size_t perm_idx = 0; perm_idx < program.perms.size(); ++perm_idx) {
            perm_hashes.insert(HashCombine(hash, u64(perm_idx)));
        }
        programs.push_back(std::move(program));
    }
    std::vector<RecipeKey> keys;
    u32 keys_total = 0;
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        if (entry.path().extension() != ".key") {
            continue;
        }
        ++keys_total;
        auto bytes = ReadFile(entry.path());
        const auto stages = KeyStages(bytes);
        if (!stages.empty() && std::ranges::all_of(stages, [&](u64 stage) {
                return perm_hashes.contains(stage);
            })) {
            keys.push_back({entry.path().stem().string(), std::move(bytes)});
        }
    }
    size_t perm_count = 0;
    for (const auto& program : programs) {
        perm_count += program.perms.size();
    }
    const size_t written = WritePack(programs, keys, out_path);
    if (written == 0) {
        return 1;
    }
    // Where the programs are outside eboot.bin and the shader archives (other games).
    std::unordered_set<u64> exported;
    for (const auto& program : programs) {
        exported.insert(program.hash);
    }
    const fs::path index = fs::path{out_path}.string() + ".where";
    if (const size_t listed = game.WriteIndex(index, exported); listed != 0) {
        std::printf("Shader recipes: %zu programs located in the game's other files -> %s\n",
                    listed, index.string().c_str());
    } else {
        fs::remove(index, ec);
    }
    std::printf("Shader recipes: %zu programs (%zu permutations, %u program references), %zu of "
                "%u pipelines -> %s (%zu KiB)\n"
                "  left out: %u not in the game's files, %u other code, %u index gaps, %u unknown "
                "programs read, %u without metadata\n",
                programs.size(), perm_count, refs, keys.size(), keys_total, out_path,
                written / 1024, not_found, other_code, gaps, unknown_programs, no_meta);
    return 0;
}

namespace {

/// Why a cache's profile.bin is unusable (the import says so instead of returning 0 silently).
enum class CacheProfileProblem { None, Invalid, Version };

/// The device profile a cache directory was written for (profile.bin) and its versions.
bool ReadCacheProfile(const fs::path& dir, Shader::Profile& profile,
                      CacheProfileProblem* problem = nullptr) {
    if (problem) {
        *problem = CacheProfileProblem::None;
    }
    const auto header = ReadFile(dir / "profile.bin");
    if (header.size() != HeaderWords * 4 + sizeof(Shader::Profile)) {
        if (problem) {
            *problem = CacheProfileProblem::Invalid;
        }
        return false;
    }
    u32 versions[HeaderWords];
    std::memcpy(versions, header.data(), sizeof(versions));
    if (versions[0] != CacheMagic ||
        versions[1] != Vulkan::PipelineStore::CurrentShaderBinaryVersion() ||
        versions[2] != Vulkan::PipelineStore::ShaderMetaVersion ||
        versions[3] != Vulkan::PipelineStore::PipelineKeyVersion) {
        if (problem) {
            *problem = CacheProfileProblem::Version;
        }
        return false;
    }
    std::memcpy(&profile, header.data() + HeaderWords * 4, sizeof(profile));
    return true;
}

/// Reads a cache `.in` back and writes its SPIR-V and metadata for `profile` (no game code
/// needed: the input holds the program). False when the record is damaged or does not translate.
bool TranslateCachedInput(const fs::path& dir, const fs::path& input_path, u64 hash, size_t perm,
                          const Shader::Profile& profile, const std::pair<u64, u64>& motion,
                          const fs::path& out) {
    BbShaderCapture::Input in;
    if (!BbShaderCapture::ReadInput(ReadFile(input_path), in) || in.pgm_hash != hash ||
        in.perm_idx != perm || in.code.empty()) {
        return false;
    }
    const auto perm_motion = EffectiveMotion(motion, in);
    in.params_address = perm_motion.first;
    in.positions_address = perm_motion.second;
    std::optional<Translated> result;
    try {
        result = Translate(in, profile);
    } catch (const std::exception&) {
        result.reset();
    }
    if (!result) {
        return false;
    }
    auto meta = ReadFile(dir / (HexName(HashCombine(hash, u64(perm))) + ".meta"));
    if (meta.empty()) {
        return false;
    }
    try {
        meta = RewriteMeta(std::move(meta), result->info, &perm_motion);
    } catch (const std::exception&) {
        return false;
    }
    const std::string name = HexName(hash) + "_" + std::to_string(perm);
    const auto* words = reinterpret_cast<const u8*>(result->spv.data());
    return !meta.empty() &&
           WriteFile(out / (name + ".spv"), {words, result->spv.size() * sizeof(u32)}) &&
           WriteFile(out / (HexName(HashCombine(hash, u64(perm))) + ".meta"), meta);
}

/// Rebuilds a `<key>.v2` module from its `.v2in` record (shader_v2_input.h): the code and the
/// stage's draw state are in the record, so no guest memory is needed. False when the record is
/// of another build, damaged, or the translator refuses it (the record stays for a later run).
bool TranslateV2Input(const fs::path& input_path, u64 key, const Shader::Profile& profile,
                      const fs::path& out) {
    Vulkan::PipelineStore::V2Input record;
    std::error_code ec;
    try {
        if (!Vulkan::PipelineStore::ParseV2Input(ReadFile(input_path), record)) {
            // Another layout's record: of no use to this build (a module compiled again in it
            // writes its own).
            fs::remove(input_path, ec);
            return false;
        }
    } catch (const std::exception&) {
        fs::remove(input_path, ec);
        return false;
    }
    if (record.key == 0 || record.code.empty()) {
        return false;
    }
    // This build's key of the same module: the record's own key covers the module version of the
    // build that saved it.
    const u64 out_key = Vulkan::PipelineStore::ShaderV2ModuleKey(
        Vulkan::ShaderV2::StageHash(record.pgm_hash, record.sw_stage, record.stage_state));
    const std::span<const u32> code{record.code};
    Shader::Info info{Shader::HwStage(record.hw_stage), Shader::SwStage(record.sw_stage),
                      Shader::ShaderParams{std::span<const u32, 16>{record.user_data}, code,
                                           record.pgm_hash}};
    info.ud_mask.mask = record.ud_mask;
    // The motion-vector translator bakes the buffers' addresses into the module from these
    // globals (spirv_motion.cpp), not from the stage state: the live compile saw the draw's,
    // and the record keeps them (shader_v2_stage.cpp fills them the same way).
    Shader::MotionVectors::params_address = record.vertex.motion_params_address;
    Shader::MotionVectors::positions_address = record.vertex.motion_positions_address;
    if (record.has_vertex && record.vertex.scene_jitter &&
        Vulkan::V2JitterShader::BufferAddress() != 0) {
        record.vertex.scene_jitter_address = Vulkan::V2JitterShader::BufferAddress();
    }
    auto generated = Vulkan::ShaderV2::Generate(
        info, code, Vulkan::ShaderV2::UserDataBinding(record.sw_stage),
        record.has_vertex ? &record.vertex : nullptr,
        record.has_fragment ? &record.fragment : nullptr, profile.needs_buffer_offsets,
        &record.float_modes, nullptr, record.table, record.table_draw_id, record.bindless,
        record.wave32 ? 32u : profile.SubgroupSize(u32(info.sw_stage)));
    if (!generated.ok) {
        return false; // not_allowed without BB_SHADER_V2=on: tried again in such a run
    }
    auto bytes = Vulkan::PipelineStore::SerializeShaderV2Module(
        info, record.sw_stage, record.stage_state, generated.spirv, generated.descriptors,
        generated.interp, generated.motion, generated.table, generated.uses_flat_ud,
        generated.upscale, generated.table_draw_id, generated.elided_tcs_factors,
        record.wave32);
    // The module key covers the v2 module version: a record of an earlier one is filed under the
    // key this build names, so the next start finds it there.
    if (!WriteFile(out / (HexName(out_key) + ".v2"), bytes)) {
        return false;
    }
    if (out_key != key) {
        fs::rename(input_path, input_path.parent_path() / (HexName(out_key) + ".v2in"), ec);
    }
    return true;
}

/// The tasks only the cache's own `.in` records can give (no recipes, or a pack that lacks them):
/// every permutation without SPIR-V. `skip` holds the permutations the recipes already cover.
void AddCacheTasks(const fs::path& dir, const std::unordered_set<u64>& skip,
                   const std::unordered_set<u64>& failed, std::vector<ImportTask>& tasks) {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        if (entry.path().extension() != ".in") {
            continue;
        }
        const std::string stem = entry.path().stem().string();
        const size_t underscore = stem.rfind('_');
        if (underscore == std::string::npos) {
            continue;
        }
        const u64 hash = std::strtoull(stem.c_str(), nullptr, 16);
        const size_t perm = std::strtoull(stem.c_str() + underscore + 1, nullptr, 10);
        // Without its metadata a leftovers' `.in` gives no specialization to compile a pipeline
        // with; the game translates such a program again when it needs it.
        if (hash == 0 || failed.contains(hash) || fs::exists(dir / (stem + ".spv"), ec) ||
            !fs::exists(dir / (HexName(HashCombine(hash, u64(perm))) + ".meta"), ec) ||
            skip.contains(HashCombine(hash, u64(perm)))) {
            continue;
        }
        tasks.push_back({.hash = hash, .perm = perm, .input = entry.path()});
    }
}

/// The tasks only the cache's `.v2in` records can give: a module cleared for this build
/// (BlobStore::Clear moves the `.v2` away and keeps the record) is translated from it again.
void AddV2Tasks(const fs::path& dir, const std::unordered_set<u64>& skip,
                std::vector<ImportTask>& tasks) {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator{dir, ec}) {
        if (entry.path().extension() != ".v2in") {
            continue;
        }
        u64 key = 0;
        if (!ShaderV2InputKey(entry.path(), key)) {
            fs::remove(entry.path(), ec); // another layout's: of no use to this build
            continue;
        }
        if (key == 0 || skip.contains(key) || fs::exists(dir / (HexName(key) + ".v2"), ec)) {
            continue;
        }
        tasks.push_back({.v2_input = entry.path(), .v2_key = key});
    }
}

#ifndef _WIN32
/// Tasks for the workers: a shared, zero-filled page (children inherit it through fork) with the
/// next index, the claimed state of each task, the task each worker is on (crash recovery), and
/// the program the game asked for (import.priority).
struct SharedQueue {
    size_t next;
    size_t completed;
    u64 priority;
    size_t current[16]; ///< task index, ~0 when the worker is between tasks
    u32 state[1];       ///< 0 free, 1 claimed, 2 failed, 3 done
};

u32 AvailableCpus() {
#ifdef __linux__ // macOS has no affinity masks: every core is the process's
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const u32 count = CPU_COUNT(&set);
        if (count != 0) {
            return count;
        }
    }
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

u32 ImportWorkers() {
    if (bb_env_off("BB_IMPORT_PARALLEL")) {
        return 1;
    }
    if (const char* env = bb_env("BB_IMPORT_THREADS"); env && *env) {
        const long value = std::strtol(env, nullptr, 10);
        if (value > 0) {
            return u32(std::min<long>(value, 16));
        }
    }
    // One CPU for the game's own threads; the stage cores are already outside the inherited mask.
    return std::clamp<u32>(AvailableCpus() - 1, 1, 12);
}

u32 ClaimTask(SharedQueue* queue, size_t count, const std::vector<ImportTask>& tasks,
              u64& seen_priority) {
    const u64 priority = __atomic_load_n(&queue->priority, __ATOMIC_RELAXED);
    if (priority != 0 && priority != seen_priority) {
        seen_priority = priority;
        for (size_t i = 0; i < count; ++i) {
            if (tasks[i].hash != priority) {
                continue; // the game asked for this program's module, not the next task
            }
            u32 expected = 0;
            if (__atomic_compare_exchange_n(&queue->state[i], &expected, 1, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                return u32(i);
            }
        }
    }
    for (;;) {
        const size_t i = __atomic_fetch_add(&queue->next, 1, __ATOMIC_RELAXED);
        if (i >= count) {
            return ~0u;
        }
        u32 expected = 0;
        if (__atomic_compare_exchange_n(&queue->state[i], &expected, 1, false,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            return u32(i);
        }
    }
}

/// A worker process: claims tasks until none is left, translates, records its current task so the
/// parent can mark it failed if the translator ends the process.
void WorkerLoop(u32 index, SharedQueue* queue, size_t count, const std::vector<ImportTask>& tasks,
                const GameShaders* game, const Shader::Profile& profile,
                const std::pair<u64, u64>& motion, const fs::path& dir, const fs::path& staging) {
    Common::SetCurrentThreadName("bb:ShaderTranslate");
    u64 seen_priority = 0;
    for (;;) {
        u32 task = u32(ClaimTask(queue, count, tasks, seen_priority));
        if (task == ~0u) {
            break;
        }
        __atomic_store_n(&queue->current[index], size_t(task), __ATOMIC_RELAXED);
        bool ok;
        if (tasks[task].program) {
            ok = TranslateRecipe(*tasks[task].program, *game, profile, motion, staging);
        } else if (!tasks[task].v2_input.empty()) {
            ok = TranslateV2Input(tasks[task].v2_input, tasks[task].v2_key, profile, staging);
        } else {
            ok = TranslateCachedInput(dir, tasks[task].input, tasks[task].hash, tasks[task].perm,
                                      profile, motion, staging);
        }
        if (!ok && tasks[task].program) {
            std::ofstream{dir / "import.failed", std::ios::app}
                << HexName(tasks[task].program->hash) << '\n';
        }
        __atomic_store_n(&queue->state[task], ok ? 3 : 2, __ATOMIC_RELAXED);
        __atomic_add_fetch(&queue->completed, 1, __ATOMIC_RELAXED);
        __atomic_store_n(&queue->current[index], ~size_t{0}, __ATOMIC_RELAXED);
    }
}

/// Translates `tasks` on several forked processes (fixed guest addresses need one address space
/// each). The parent polls the game's priority requests and reports progress. A translator crash
/// loses only the task it was on: it is marked failed and another worker goes on.
void RunTasks(const fs::path& dir, const fs::path& staging, const std::vector<ImportTask>& tasks,
              const GameShaders* game, const Shader::Profile& profile,
              const std::pair<u64, u64>& motion) {
    if (tasks.empty()) {
        return;
    }
    const size_t count = tasks.size();
    const size_t states_at = offsetof(SharedQueue, state);
    const size_t bytes = states_at + count * sizeof(u32);
    auto* queue = static_cast<SharedQueue*>(
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    if (queue == MAP_FAILED) {
        std::printf("Shader recipes: cannot share the work queue, translating one at a time\n");
        for (const auto& task : tasks) {
            if (task.program) {
                TranslateRecipe(*task.program, *game, profile, motion, staging);
            } else if (!task.v2_input.empty()) {
                TranslateV2Input(task.v2_input, task.v2_key, profile, staging);
            } else {
                TranslateCachedInput(dir, task.input, task.hash, task.perm, profile, motion,
                                     staging);
            }
        }
        return;
    }
    std::memset(queue, 0, bytes);
    queue->priority = 0;
    queue->completed = 0;
    for (auto& current : queue->current) {
        current = ~size_t{0};
    }
    auto* states = reinterpret_cast<u32*>(reinterpret_cast<char*>(queue) + states_at);
    u32 workers = ImportWorkers();
    workers = u32(std::min<size_t>(workers, std::max<size_t>(count, 1)));
    std::printf("Shader recipes: translating %zu tasks on %u processes (%u CPUs available)\n",
                count, workers, AvailableCpus());
    std::vector<pid_t> children(workers, -1);
    const pid_t parent = getpid();
    const auto spawn = [&](u32 w) {
        std::fflush(stdout);
        const pid_t child = fork();
        if (child == 0) {
            // The import process is killed when the game unloads the cache; its translators go
            // with it instead of writing into a staging folder the next session will delete.
#ifdef __linux__
            prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
            if (getppid() != parent) {
                _exit(0);
            }
            WorkerLoop(w, queue, count, tasks, game, profile, motion, dir, staging);
            _exit(0);
        }
        children[w] = child;
    };
    u32 running = 0;
    for (u32 w = 0; w < workers; ++w) {
        spawn(w);
        running += children[w] > 0 ? 1 : 0;
    }
    const auto start = std::chrono::steady_clock::now();
    auto last_report = start;
    u32 crashes = 0;
    while (running != 0) {
        int status = 0;
        const pid_t pid = waitpid(-1, &status, WNOHANG);
        if (pid > 0) {
            const auto found = std::find(children.begin(), children.end(), pid);
            if (found != children.end()) {
                const u32 w = u32(std::distance(children.begin(), found));
                --running;
                children[w] = -1;
                const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
                if (!ok && crashes < 16) {
                    ++crashes;
                    const size_t task = __atomic_load_n(&queue->current[w], __ATOMIC_RELAXED);
                    if (task < count) {
                        if (tasks[task].program) {
                            std::ofstream{dir / "import.failed", std::ios::app}
                                << HexName(tasks[task].program->hash) << '\n';
                        }
                        __atomic_store_n(&states[task], 2, __ATOMIC_RELAXED);
                    }
                    std::printf("Shader recipes: a translation process ended (code %d), "
                                "starting another\n",
                                WIFEXITED(status) ? WEXITSTATUS(status) : -1);
                    std::fflush(stdout);
                    spawn(w);
                    if (children[w] > 0) {
                        ++running;
                    }
                }
            }
        } else if (pid < 0 && errno != EINTR && errno != ECHILD) {
            break;
        }
        // The game asked for one program (import.priority): its workers pick it up next.
        if (const auto wanted = ReadFile(dir / "import.priority"); !wanted.empty()) {
            char text[32]{};
            std::memcpy(text, wanted.data(), std::min<size_t>(wanted.size(), sizeof(text) - 1));
            const u64 hash = std::strtoull(text, nullptr, 16);
            if (hash != 0) {
                __atomic_store_n(&queue->priority, hash, __ATOMIC_RELAXED);
            }
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - last_report >= std::chrono::milliseconds(500)) {
            last_report = now;
            u32 files = 0;
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator{staging, ec}) {
                files += entry.path().extension() == ".spv" ? 1 : 0;
            }
            const u64 done = __atomic_load_n(&queue->completed, __ATOMIC_RELAXED);
            std::printf("Shader recipes: %llu/%zu tasks, %u permutations written, %.1f s\n",
                        (unsigned long long)done, count, files,
                        std::chrono::duration<double>(now - start).count());
            std::fflush(stdout);
        }
        usleep(20 * 1000);
    }
    for (const pid_t child : children) {
        if (child > 0) {
            int status = 0;
            waitpid(child, &status, 0);
        }
    }
    // A worker that ended between claiming a task and recording it leaves its task claimed (1);
    // a failed respawn leaves tasks free (0). Either way nobody will translate them now.
    u32 lost = 0;
    for (size_t i = 0; i < count; ++i) {
        const u32 state = __atomic_load_n(&states[i], __ATOMIC_RELAXED);
        if (state == 2 || state == 3) {
            continue;
        }
        __atomic_store_n(&states[i], 2, __ATOMIC_RELAXED);
        if (tasks[i].program) {
            std::ofstream{dir / "import.failed", std::ios::app}
                << HexName(tasks[i].program->hash) << '\n';
        }
        ++lost;
    }
    if (lost != 0) {
        std::printf("Shader recipes: %u tasks were left unfinished\n", lost);
    }
    munmap(queue, bytes);
    std::error_code ec;
    fs::remove(dir / "import.priority", ec);
}
#endif

/// Moves what an import process left in `import/` into the cache (bb-probe --precompile; the
/// game's merge does the same with shader modules). Returns the number of files moved.
u32 MergeStaged(const fs::path& dir) {
    const fs::path from = dir / "import";
    std::error_code ec;
    if (!fs::is_directory(from, ec)) {
        return 0;
    }
    u32 moved = 0;
    for (const auto& entry : fs::directory_iterator{from, ec}) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const fs::path to = dir / entry.path().filename();
        if (entry.path().extension() == ".spv" && fs::exists(to, ec)) {
            fs::remove(entry.path(), ec);
            continue;
        }
        fs::rename(entry.path(), to, ec);
        if (!ec) {
            ++moved;
        }
    }
    fs::remove_all(from, ec);
    return moved;
}

} // namespace

int ImportRecipes(const char* cache_dir, const char* pack, const char* game_dir,
                  u64 motion_params, u64 motion_positions) {
    const auto start = std::chrono::steady_clock::now();
    const fs::path dir{cache_dir};
    if (bb_env_on("BB_SHADER_RECIPES_V2")) BineHost::SelectGameProfile(dir.filename().string().c_str());
    // Where the shipped pack's programs are in the game's own files (ExportRecipes), if listed.
    std::error_code index_ec;
    const std::string pack_path = pack != nullptr ? pack : "";
    const fs::path pack_index =
        pack_path.empty() ? fs::path{} : fs::path{pack_path + ".where"};
    const fs::path index = fs::exists(pack_index, index_ec) ? pack_index : fs::path{};
    std::error_code ec;
    if (fs::exists(dir / "import", ec)) {
        return 0; // the last import is still to be merged (the pipeline cache does it)
    }
    Shader::Profile profile{};
    CacheProfileProblem problem = CacheProfileProblem::None;
    if (!ReadCacheProfile(dir, profile, &problem)) {
        // Used to return 0 (success) with nothing said: a corrupt profile.bin or a build's other
        // versions looked like an import that did nothing. Based on SrShadowy/bloodborne_pc@49250fe.
        if (problem == CacheProfileProblem::Version) {
            std::fprintf(stderr, "Shader recipes: version mismatch in %s/profile.bin (expected binary %u, meta %u, key %u)\n",
                         dir.string().c_str(),
                         Vulkan::PipelineStore::CurrentShaderBinaryVersion(),
                         Vulkan::PipelineStore::ShaderMetaVersion,
                         Vulkan::PipelineStore::PipelineKeyVersion);
        } else {
            std::fprintf(stderr, "Shader recipes: missing or invalid profile.bin in %s\n",
                         dir.string().c_str());
        }
        return 1;
    }
    // The cache of an older build, its metadata and pipeline keys kept by BlobStore::Clear: added
    // to the pack where an input gives each permutation (MergeMetas, as for another player's
    // cache), once; the merged pack is imported instead of the shipped one.
    bool has_pack = pack != nullptr && *pack != '\0' && std::strcmp(pack, "-") != 0 &&
                          fs::exists(pack, ec);
    bool native_pack = false;
    if (has_pack) {
        const int rc = PrepareRecipesV2(pack, game_dir, dir, profile);
        if (rc > 0) return rc;
        if (rc == 0) { native_pack = true; has_pack = false; }
    }
    const fs::path previous = dir / "previous", merged = dir / "previous.bin";
    fs::remove(merged, ec);
    if (has_pack && fs::is_directory(previous, ec)) {
        const fs::path work = dir / "previous.work";
#ifdef _WIN32
        // Kept from a run a translator crash ended: MergeMetas goes on from it.
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
        g_bb_assert_throws = true; // a failed check gives up one donor, not the whole process
#else
        fs::remove_all(work, ec);
        if (setpriority(PRIO_PROCESS, 0, 10) != 0) {
            // left at the caller's priority
        }
#endif
        fs::create_directories(work, ec);
        const u32 jobs = std::max(2u, std::thread::hardware_concurrency() / 2);
        std::printf("Shader recipes: the previous build's cache (%s) added to the pack first\n",
                    previous.string().c_str());
        const int merge = MergeMetas(cache_dir, pack, game_dir, previous.string().c_str(),
                                     merged.string().c_str(), work.string().c_str(), jobs);
        fs::remove_all(work, ec);
        fs::remove_all(previous, ec);
        if (merge == 0 && fs::exists(merged, ec)) {
            static std::string merged_pack;
            merged_pack = merged.string();
            pack = merged_pack.c_str();
        }
    }
    std::vector<RecipeProgram> programs;
    std::vector<RecipeKey> keys;
    // "-": no recipe pack ships with this game (any other PS4 title); the cache's own `.in` and
    // `.v2in` records still rebuild what an update cleared.
    if (has_pack && !ReadPack(pack, programs, keys)) {
        std::printf("Shader recipes: %s is not for this build\n", pack);
        if (!bb_env_on("BB_SHADER_RECIPES_V2")) return 1;
        programs.clear();
        keys.clear();
    }
    if (!has_pack && !native_pack) {
        std::printf("Shader recipes: no pack, translating the cache's own records\n");
    }
#ifdef _WIN32
    // An import that crashed (no fork here: it translates in its own process): the program it was
    // on is remembered as failed.
    if (const auto current = ReadFile(dir / "import.current"); current.size() == sizeof(u64)) {
        u64 hash = 0;
        std::memcpy(&hash, current.data(), sizeof(hash));
        std::ofstream{dir / "import.failed", std::ios::app} << HexName(hash) << '\n';
        fs::remove(dir / "import.current", ec);
    }
#endif
    const auto cached = CachedPrograms(dir);
    std::unordered_set<u64> failed;
    {
        std::ifstream list{dir / "import.failed"};
        for (std::string line; std::getline(list, line);) {
            failed.insert(std::strtoull(line.c_str(), nullptr, 16));
        }
    }
    std::vector<const RecipeProgram*> todo;
    std::unordered_set<u64> wanted;
    std::unordered_set<u64> recipe_perms;
    for (const auto& program : programs) {
        if (cached.contains(program.hash) || failed.contains(program.hash)) {
            continue;
        }
        todo.push_back(&program);
        wanted.insert(program.hash);
        for (size_t perm = 0; perm < program.perms.size(); ++perm) {
            recipe_perms.insert(HashCombine(program.hash, u64(perm)));
        }
        for (const auto& perm : program.perms) {
            for (const auto& ref : perm.refs) {
                wanted.insert(ref.hash);
            }
        }
    }
    // Programs of the cache the pack lacks (or a cache with no pack): their `.in` records hold
    // the code, so they translate without the game's files.
    std::vector<ImportTask> tasks;
    for (const auto* program : todo) {
        tasks.push_back({.program = program, .hash = program->hash});
    }
    AddCacheTasks(dir, recipe_perms, failed, tasks);
    // A key with v2_stages only loads when its module is in the cache: rebuild the cleared ones
    // from their records in the same worklist.
    AddV2Tasks(dir, {}, tasks);
    if (tasks.empty() && !native_pack) {
        return 0;
    }
    // The translation needs guest addresses free: only in its own process, before the game
    // reserves its memory (bb-probe --import-shaders); niced, the game runs meanwhile.
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    g_bb_assert_throws = true; // a failed check gives up one program, not the whole import
#else
    if (setpriority(PRIO_PROCESS, 0, 10) != 0) {
        // left at the caller's priority
    }
#endif
    GameShaders game;
    if (!todo.empty()) {
        game.Load(game_dir, &wanted, index);
    }
    const fs::path staging = dir / "import.tmp";
    fs::remove_all(staging, ec);
    fs::create_directories(staging, ec);
    const std::pair<u64, u64> motion{motion_params, motion_positions};
    size_t next = 0;
#ifdef _WIN32
    for (const auto& task : tasks) {
        if (task.program) {
            const u64 hash = task.program->hash;
            WriteFile(dir / "import.current", {reinterpret_cast<const u8*>(&hash), sizeof(hash)});
            TranslateRecipe(*task.program, game, profile, motion, staging);
        } else if (!task.v2_input.empty()) {
            TranslateV2Input(task.v2_input, task.v2_key, profile, staging);
        } else {
            TranslateCachedInput(dir, task.input, task.hash, task.perm, profile, motion, staging);
        }
    }
    fs::remove(dir / "import.current", ec);
    next = tasks.size();
#else
    RunTasks(dir, staging, tasks, todo.empty() ? nullptr : &game, profile, motion);
    next = tasks.size();
#endif
    (void)next;
    std::unordered_set<u64> perm_hashes;
    u32 imported = 0, perms = 0;
    for (const auto* program : todo) {
        if (fs::exists(staging / (HexName(program->hash) + "_0.spv"), ec)) {
            ++imported;
            perms += u32(program->perms.size());
            for (size_t perm_idx = 0; perm_idx < program->perms.size(); ++perm_idx) {
                perm_hashes.insert(HashCombine(program->hash, u64(perm_idx)));
            }
        }
    }
    u32 pipelines = 0;
    for (const auto& key : keys) {
        const auto stages = KeyStages(key.bytes);
        if (!stages.empty() && std::ranges::all_of(stages, [&](u64 stage) {
                return perm_hashes.contains(stage);
            }) && WriteFile(staging / (key.name + ".key"), key.bytes)) {
            ++pipelines;
        }
    }
    if (imported == 0) {
        // Cache inputs may still have been translated (no recipe program among them), and a
        // cleared v2 module is rebuilt as a `.v2` alone (its `.in` still has its SPIR-V): count
        // both, or a cache that only lost its v2 modules returns with nothing.
        u32 cache_files = 0;
        for (const auto& entry : fs::directory_iterator{staging, ec}) {
            const auto ext = entry.path().extension();
            cache_files += (ext == ".spv" || ext == ".v2") ? 1 : 0;
        }
        if (cache_files == 0 && !native_pack) {
            fs::remove_all(staging, ec);
            return 0;
        }
    }
    if (native_pack) {
        for (const auto& entry : fs::directory_iterator{dir / "recipes.pending", ec}) {
            fs::rename(entry.path(), staging / entry.path().filename(), ec);
            if (ec) return 1;
        }
        fs::remove_all(dir / "recipes.pending", ec);
        const std::array<u8, 1> marker{1};
        if (!WriteFile(staging / "recipes.v2", marker)) return 1;
    }
    u32 spv_written = 0;
    for (const auto& entry : fs::directory_iterator{staging, ec}) {
        const auto ext = entry.path().extension();
        spv_written += (ext == ".spv" || ext == ".v2") ? 1 : 0;
    }
    fs::rename(staging, dir / "import", ec);
    std::printf("Shader recipes: %u programs (%u permutations) and %u pipelines translated for "
                "this GPU in %.1f s (%zu tasks, %u SPIR-V files)\n",
                imported, perms, pipelines,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                tasks.size(), spv_written);
    return ec ? 1 : 0;
}

int FilterRecipes(const char* pack, const char* keep_file, const char* out_pack) {
    std::vector<RecipeProgram> programs;
    std::vector<RecipeKey> keys;
    if (!ReadPack(pack, programs, keys)) {
        std::printf("filter: %s is not for this build\n", pack);
        return 1;
    }
    std::unordered_set<u64> keep;
    {
        std::ifstream list{keep_file};
        if (!list) {
            std::printf("filter: cannot read %s\n", keep_file);
            return 1;
        }
        u32 bad = 0;
        for (std::string line; std::getline(list, line);) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            const size_t first = line.find_first_not_of(" \t");
            if (first == std::string::npos || line[first] == '#') {
                continue;
            }
            errno = 0;
            char* end = nullptr;
            const unsigned long long hash = std::strtoull(line.c_str() + first, &end, 16);
            while (end && (*end == ' ' || *end == '\t')) {
                ++end;
            }
            const bool parsed = line[first] != '-' && end != line.c_str() + first &&
                                errno != ERANGE && hash != 0 &&
                                (end == nullptr || *end == '\0' || *end == '#');
            if (!parsed) {
                if (bad++ < 8) {
                    std::printf("filter: %s: not a program hash: %s\n", keep_file, line.c_str());
                }
                continue;
            }
            keep.insert(hash);
        }
        if (bad != 0) {
            std::printf("filter: %u lines of %s are not program hashes (ignored)\n", bad,
                        keep_file);
        }
    }
    if (keep.empty()) {
        std::printf("filter: %s names no programs\n", keep_file);
        return 1;
    }
    std::unordered_set<u64> perm_hashes;
    std::vector<RecipeProgram> kept;
    size_t perms = 0;
    for (auto& program : programs) {
        if (!keep.contains(program.hash)) {
            continue;
        }
        for (size_t i = 0; i < program.perms.size(); ++i) {
            perm_hashes.insert(HashCombine(program.hash, u64(i)));
        }
        perms += program.perms.size();
        kept.push_back(std::move(program));
    }
    std::vector<RecipeKey> kept_keys;
    for (auto& key : keys) {
        const auto stages = KeyStages(key.bytes);
        if (!stages.empty() && std::ranges::all_of(stages, [&](u64 stage) {
                return perm_hashes.contains(stage);
            })) {
            kept_keys.push_back(std::move(key));
        }
    }
    if (kept.empty()) {
        std::printf("filter: none of the %zu programs named in %s is in %s\n", keep.size(),
                    keep_file, pack);
        return 1;
    }
    const size_t written = WritePack(kept, kept_keys, out_pack);
    if (written == 0) {
        std::printf("filter: cannot write %s\n", out_pack);
        return 1;
    }
    // The places of those programs in the game's own files (ExportRecipes' `.where`): the import
    // cannot reach programs outside eboot.bin and the shader archives without it. Filtered with
    // the same list, written aside and renamed: a failed write must not leave an index that
    // describes another pack.
    std::error_code ec;
    fs::path index{pack};
    index += ".where";
    fs::path out_index{out_pack};
    out_index += ".where";
    if (fs::exists(index, ec)) {
        std::unordered_map<u64, std::string> where;
        {
            std::ifstream list{index};
            if (!list) {
                std::printf("filter: cannot read %s\n", index.string().c_str());
                return 1;
            }
            for (std::string line; std::getline(list, line);) {
                if (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                const u64 hash = std::strtoull(line.c_str(), nullptr, 16);
                if (hash != 0) {
                    where.emplace(hash, std::move(line));
                }
            }
        }
        fs::path temp = out_index;
        temp += ".tmp";
        u32 missing = 0;
        {
            std::ofstream out{temp, std::ios::trunc};
            if (!out) {
                std::printf("filter: cannot write %s\n", temp.string().c_str());
                return 1;
            }
            for (const auto& program : kept) {
                if (const auto it = where.find(program.hash); it != where.end()) {
                    out << it->second << '\n';
                } else {
                    ++missing;
                }
            }
            out.close();
            if (!out) {
                std::printf("filter: cannot write %s\n", temp.string().c_str());
                fs::remove(temp, ec);
                return 1;
            }
        }
        fs::remove(out_index, ec);
        fs::rename(temp, out_index, ec);
        if (ec) {
            std::printf("filter: cannot write %s\n", out_index.string().c_str());
            fs::remove(temp, ec);
            return 1;
        }
        if (missing != 0) {
            std::printf("filter: %u programs have no place in %s\n", missing,
                        index.string().c_str());
        }
    } else {
        // No source index (a game whose programs the import finds without one): no stale one.
        fs::remove(out_index, ec);
        std::printf("filter: no %s, no index written\n", index.string().c_str());
    }
    if (keep.size() != kept.size()) {
        std::printf("filter: %zu named programs are not in the pack\n", keep.size() - kept.size());
    }
    std::printf("filter: %zu of %zu programs (%zu named), %zu permutations, %zu of %zu pipelines, "
                "%zu bytes\n",
                kept.size(), programs.size(), keep.size(), perms, kept_keys.size(), keys.size(),
                written);
    return 0;
}

int Precompile(const char* cache_dir, const char* pack, const char* game_dir) {
    const fs::path dir{cache_dir};
    Shader::Profile profile{};
    if (!ReadCacheProfile(dir, profile)) {
        std::printf("precompile: no profile.bin for this build in %s (start the game once, so it "
                    "writes this GPU's profile, then precompile)\n",
                    dir.string().c_str());
        return 1;
    }
    const auto start = std::chrono::steady_clock::now();
    std::error_code ec;
    const bool has_pack = pack && *pack && std::strcmp(pack, "-") != 0 && fs::exists(pack, ec);
    // "-" without a pack: the cache's own records (every PS4 game's cache after an update).
    if (const int rc = ImportRecipes(cache_dir, has_pack ? pack : "-", game_dir, 0, 0); rc != 0) {
        std::printf("precompile: importing the recipes failed (%d)\n", rc);
        return rc;
    }
    const u32 merged = MergeStaged(dir);
    std::vector<ImportTask> tasks;
    std::unordered_set<u64> none;
    AddCacheTasks(dir, none, {}, tasks);
    AddV2Tasks(dir, {}, tasks);
    std::printf("precompile: %u staged files merged, %zu cache permutations without SPIR-V\n",
                merged, tasks.size());
    if (!tasks.empty()) {
#ifndef _WIN32
        const fs::path staging = dir / "precompile.tmp";
        std::error_code ec;
        fs::remove_all(staging, ec);
        fs::create_directories(staging, ec);
        RunTasks(dir, staging, tasks, nullptr, profile, {0, 0});
        // The translated files go into the cache as they are (no game to merge them). The
        // metadata is rewritten too (this build's versions, the recorded motion addresses): it
        // has to go with its SPIR-V, or the cache pairs the old description with new code. The
        // metadata goes first: a shortfall there leaves the cache unchanged, not new code with
        // the old description.
        u32 metas = 0, moved = 0, failed = 0;
        u32 meta_count = 0; // a `.v2in` task writes only its module, no metadata
        for (const auto& task : tasks) {
            meta_count += task.v2_input.empty() ? 1 : 0;
        }
        for (const auto& entry : fs::directory_iterator{staging, ec}) {
            if (entry.path().extension() != ".meta") {
                continue;
            }
            fs::rename(entry.path(), dir / entry.path().filename(), ec);
            ++metas;
            failed += ec ? 1 : 0;
        }
        if (metas == meta_count && failed == 0) {
            for (const auto& entry : fs::directory_iterator{staging, ec}) {
                const auto ext = entry.path().extension();
                if (ext != ".spv" && ext != ".v2") {
                    continue;
                }
                fs::rename(entry.path(), dir / entry.path().filename(), ec);
                if (ec) {
                    ++failed;
                } else {
                    ++moved;
                }
            }
        }
        fs::remove_all(staging, ec);
        std::printf("precompile: %u permutations translated in %.1f s\n", moved,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                        .count());
        if (failed != 0 || moved != tasks.size()) {
            std::printf("precompile: %u of %zu cache permutations could not be translated\n",
                        u32(tasks.size()) - moved, tasks.size());
            return 1;
        }
#else
        std::printf("precompile: translating the cache's own inputs is not supported here\n");
        return 1;
#endif
    }
    std::printf("precompile: done in %.1f s (%s)\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                dir.string().c_str());
    return 0;
}

} // namespace BbShaderRebuild

extern "C" int bbgpu_rebuild_shader_caches(void) {
    return BbShaderRebuild::RebuildCaches();
}

extern "C" int bbgpu_export_shader_recipes(const char* cache_dir, const char* game_dir,
                                           const char* out_path) {
    return BbShaderRebuild::ExportRecipes(cache_dir, game_dir, out_path);
}

extern "C" int bbgpu_import_shader_recipes(const char* cache_dir, const char* pack,
                                           const char* game_dir, unsigned long long motion_params,
                                           unsigned long long motion_positions) {
    return BbShaderRebuild::ImportRecipes(cache_dir, pack, game_dir, motion_params,
                                          motion_positions);
}

extern "C" int bbgpu_filter_shader_recipes(const char* pack, const char* keep_file,
                                           const char* out_pack) {
    return BbShaderRebuild::FilterRecipes(pack, keep_file, out_pack);
}

extern "C" int bbgpu_precompile(const char* cache_dir, const char* pack, const char* game_dir) {
    return BbShaderRebuild::Precompile(cache_dir, pack, game_dir);
}

/// bb-probe --rebuild-shader-cache DIR: RebuildCaches' child where there is no fork (Windows).
extern "C" int bbgpu_rebuild_shader_cache(const char* dir) {
    return BbShaderRebuild::RebuildOne(dir);
}