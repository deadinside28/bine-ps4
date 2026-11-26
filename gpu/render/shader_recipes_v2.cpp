// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_recipes_v2.h"
#include "render/shader_recipe_pack.h"
#include "render/shader_recipe_input.h"
#include "render/shader_rebuild_internal.h"
#include "render/shader_v2_input.h"
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

namespace BbShaderRebuild {

int ExportRecipesV2(const char* cache, const char* game_dir, const char* path) {
    if (!bb_env_on("BB_SHADER_RECIPES_V2")) {
        return -1;
    }
    BineHost::SelectGameProfile(fs::path{cache}.filename().string().c_str());
    std::error_code ec;
    std::vector<fs::path> inputs;
    for (const auto& entry : fs::directory_iterator{cache, ec}) {
        if (entry.path().extension() == ".v2in") inputs.push_back(entry.path());
    }
    if (inputs.empty()) {
        std::printf("Shader recipes v2: no native inputs; exporting legacy records for archival only\n");
        return -1;
    }
    GameShaders game;
    game.ScanAll(game_dir);
    std::vector<RecipeEntry> entries;
    std::unordered_set<u64> modules, wanted;
    u32 dropped = 0;
    for (const auto& input : inputs) {
        try {
            auto bytes = ReadFile(input);
            Vulkan::PipelineStore::V2Input record;
            if (!Vulkan::PipelineStore::ParseV2Input(bytes, record) || record.code.empty() ||
                record.vertex.motion_vectors || record.vertex.scene_jitter ||
                record.fragment.motion_vectors) {
                ++dropped;
                continue;
            }
            const auto* code = game.Code(record.pgm_hash);
            if (!code || *code != record.code || !PortableRecipeInput(record, *code)) {
                ++dropped;
                continue;
            }
            // The code vector is the final field in .v2in. Keep its length field, now zero;
            // importing resolves the program hash against the player's own dump.
            bytes.resize(bytes.size() - record.code.size() * sizeof(u32));
            const u32 zero = 0;
            std::memcpy(bytes.data() + bytes.size() - sizeof(zero), &zero, sizeof(zero));
            // User-data words can be guest addresses. Native VS/PS generation uses its explicit
            // stage state and plan, so clear these session-local values in a distributable pack.
            std::fill(bytes.begin() + 44, bytes.begin() + 108, u8{0});
            entries.push_back({RecipeEntry::Input, Vulkan::PipelineStore::ShaderV2InputVersion,
                               record.key, std::move(bytes)});
            modules.insert(record.key);
            wanted.insert(record.pgm_hash);
        } catch (const std::exception&) {
            ++dropped;
        }
    }
    u32 metas = 0, pipelines = 0;
    for (const auto& entry : fs::directory_iterator{cache, ec}) {
        try {
            const auto ext = entry.path().extension();
            if (ext != ".meta" && ext != ".key") continue;
            auto bytes = ReadFile(entry.path());
            Serialization::Archive ar{std::vector<u8>{bytes}};
            Serialization::Reader reader{ar};
            u32 version = 0;
            reader.Read(version);
            if (ext == ".meta") {
                if (version != Vulkan::PipelineStore::ShaderMetaVersion) continue;
                u32 binary = 0;
                u64 hash = 0, perm = 0, params = 0, positions = 0;
                reader.Read(binary); reader.Read(hash); reader.Read(perm);
                reader.Read(params); reader.Read(positions);
                if (binary != Vulkan::PipelineStore::CurrentShaderBinaryVersion()) continue;
                // A backing record containing session-local motion addresses is not portable.
                Shader::Info info{};
                Shader::StageSpecialization spec{};
                spec.info = &info;
                spec.Deserialize(ar);
                info.Deserialize(ar);
                if (info.hw_stage == Shader::HwStage::Vertex && spec.runtime_info.hw.vs.motion_vectors) continue;
                if (info.hw_stage == Shader::HwStage::Fragment && spec.runtime_info.hw.fs.motion_vectors) continue;
                std::fill(bytes.begin() + 24, bytes.begin() + 40, u8{0});
                entries.push_back({RecipeEntry::Meta, version, hash, std::move(bytes)});
                ++metas;
            } else {
                if (version != Vulkan::PipelineStore::PipelineKeyVersion) continue;
                u32 compute = 0;
                reader.Read(compute);
                if (compute != 0) continue; // compute has no native .v2in capture yet
                Vulkan::GraphicsPipelineKey key{};
                key.Deserialize(ar);
                bool covered = true;
                for (u32 i = 0; i < key.stage_hashes.size(); ++i) {
                    if (key.stage_hashes[i] &&
                        (!(key.v2_stages & (1u << i)) || !modules.contains(key.stage_hashes[i]))) {
                        covered = false;
                    }
                }
                if (!covered) continue;
                entries.push_back({RecipeEntry::Pipeline, version, 0, std::move(bytes)});
                ++pipelines;
            }
        } catch (const std::exception&) {
            ++dropped;
        }
    }
    if (modules.empty()) {
        std::printf("Shader recipes v2: no compatible native inputs (%u dropped); pack unchanged\n", dropped);
        return 1;
    }
    const size_t size = WriteRecipeEntries(path, entries);
    if (!size) return 1;
    const fs::path index{std::string{path} + ".where"};
    if (!game.WriteIndex(index, wanted)) fs::remove(index, ec);
    std::printf("Shader recipes v2: %zu programs, %zu inputs, %u metadata, %u pipelines, "
                "%u dropped -> %s (%zu bytes)\n", wanted.size(), modules.size(), metas,
                pipelines, dropped, path, size);
    return 0;
}

int PrepareRecipesV2(const char* pack, const char* game_dir, const fs::path& dir,
                     const Shader::Profile& profile) {
    (void)profile;
    if (!bb_env_on("BB_SHADER_RECIPES_V2")) return -1;
    std::vector<RecipeEntry> entries;
    if (!ReadRecipeEntries(pack, entries)) return -1;
    std::unordered_set<u64> wanted;
    for (const auto& entry : entries) {
        if (entry.kind != RecipeEntry::Input ||
            entry.version != Vulkan::PipelineStore::ShaderV2InputVersion) continue;
        try {
            Vulkan::PipelineStore::V2Input record;
            if (Vulkan::PipelineStore::ParseV2Input(entry.bytes, record)) wanted.insert(record.pgm_hash);
        } catch (const std::exception&) {}
    }
    GameShaders game;
    game.Load(game_dir, &wanted, std::string{pack} + ".where");
    const fs::path pending = dir / "recipes.pending";
    std::error_code ec;
    fs::remove_all(pending, ec);
    fs::create_directories(pending, ec);
    std::unordered_map<u64, u64> remap;
    u32 restored = 0, dropped = 0;
    for (auto& entry : entries) {
        if (entry.kind != RecipeEntry::Input) continue;
        try {
            Vulkan::PipelineStore::V2Input record;
            if (entry.version != Vulkan::PipelineStore::ShaderV2InputVersion ||
                !Vulkan::PipelineStore::ParseV2Input(entry.bytes, record) || !record.code.empty() ||
                record.key != entry.id || record.vertex.motion_vectors || record.vertex.scene_jitter ||
                record.fragment.motion_vectors) {
                ++dropped;
                continue;
            }
            const auto* code = game.Code(record.pgm_hash);
            if (!code || !PortableRecipeInput(record, *code)) { ++dropped; continue; }
            const u64 key = Vulkan::PipelineStore::ShaderV2ModuleKey(
                Vulkan::ShaderV2::StageHash(record.pgm_hash, record.sw_stage, record.stage_state));
            const u32 words = code->size();
            std::memcpy(entry.bytes.data() + entry.bytes.size() - 4, &words, 4);
            const auto* first = reinterpret_cast<const u8*>(code->data());
            entry.bytes.insert(entry.bytes.end(), first, first + code->size() * 4);
            // The stored key is advisory; readers derive this build's key from the inputs.
            std::memcpy(entry.bytes.data() + 4, &key, sizeof(key));
            const auto path = dir / (HexName(key) + ".v2in");
            const fs::path temp{path.string() + ".recipe.tmp"};
            std::ofstream out{temp, std::ios::binary};
            out.write(reinterpret_cast<const char*>(entry.bytes.data()), entry.bytes.size());
            out.close();
            if (!out) { ++dropped; continue; }
            fs::rename(temp, path, ec);
            if (ec) { ++dropped; continue; }
            remap[entry.id] = key;
            ++restored;
        } catch (const std::exception&) { ++dropped; }
    }
    std::unordered_set<u64> metadata;
    for (const auto& entry : entries) {
        if (entry.kind != RecipeEntry::Meta || entry.version != Vulkan::PipelineStore::ShaderMetaVersion)
            continue;
        try {
            Serialization::Archive ar{std::vector<u8>{entry.bytes}};
            Serialization::Reader reader{ar};
            u32 version = 0, binary = 0;
            u64 hash = 0, perm = 0, params = 0, positions = 0;
            reader.Read(version); reader.Read(binary); reader.Read(hash); reader.Read(perm);
            reader.Read(params); reader.Read(positions);
            Shader::Info info{};
            Shader::StageSpecialization spec{};
            spec.info = &info;
            spec.Deserialize(ar);
            info.Deserialize(ar);
            if (version == entry.version &&
                binary == Vulkan::PipelineStore::CurrentShaderBinaryVersion() && hash == entry.id &&
                hash == HashCombine(info.pgm_hash, perm) && perm < 65536 && ar.IsEoS() &&
                !(info.hw_stage == Shader::HwStage::Vertex && spec.runtime_info.hw.vs.motion_vectors) &&
                !(info.hw_stage == Shader::HwStage::Fragment && spec.runtime_info.hw.fs.motion_vectors))
                metadata.insert(entry.id);
        } catch (const std::exception&) {}
    }
    u32 pipelines = 0, metas = 0;
    for (auto& entry : entries) {
        try {
            std::string name;
            if (entry.kind == RecipeEntry::Meta) {
                if (!metadata.contains(entry.id)) { ++dropped; continue; }
                Serialization::Archive ar{std::vector<u8>{entry.bytes}};
                Serialization::Reader reader{ar};
                u32 version = 0, binary = 0;
                u64 hash = 0;
                reader.Read(version); reader.Read(binary); reader.Read(hash);
                if (version != entry.version || hash != entry.id) { ++dropped; continue; }
                name = HexName(hash) + ".rmeta";
                ++metas;
            } else if (entry.kind == RecipeEntry::Pipeline) {
                if (entry.version != Vulkan::PipelineStore::PipelineKeyVersion) { ++dropped; continue; }
                Serialization::Archive ar{std::vector<u8>{entry.bytes}};
                Serialization::Reader reader{ar};
                u32 version = 0, compute = 0;
                reader.Read(version); reader.Read(compute);
                if (version != entry.version || compute != 0) { ++dropped; continue; }
                Vulkan::GraphicsPipelineKey key{};
                key.Deserialize(ar);
                Vulkan::GraphicsPipeline::SerializationSupport support{};
                support.Deserialize(ar);
                bool covered = true;
                for (u32 i = 0; i < key.stage_hashes.size(); ++i) {
                    auto& stage = key.stage_hashes[i];
                    if (!stage) continue;
                    const auto it = remap.find(stage);
                    if (!(key.v2_stages & (1u << i)) || it == remap.end()) { covered = false; break; }
                    if (!support.v2_backing[i] || !metadata.contains(support.v2_backing[i])) {
                        covered = false; break;
                    }
                    stage = it->second;
                }
                if (!covered) { ++dropped; continue; }
                Serialization::Archive out;
                Serialization::Writer writer{out};
                writer.Write(version); writer.Write(compute);
                key.Serialize(out); support.Serialize(out);
                entry.bytes = out.TakeOff();
                name = "g_" + HexName(std::hash<Vulkan::GraphicsPipelineKey>{}(key)) + ".key";
                ++pipelines;
            } else if (entry.kind != RecipeEntry::Input) { ++dropped; continue; }
            else continue;
            std::ofstream out{pending / name, std::ios::binary};
            out.write(reinterpret_cast<const char*>(entry.bytes.data()), entry.bytes.size());
            if (!out) return 1;
        } catch (const std::exception&) { ++dropped; }
    }
    std::printf("Shader recipes v2: %u inputs restored, %u metadata, %u pipelines, %u incompatible "
                "entries dropped (module %u, pipeline %u)\n", restored, metas, pipelines, dropped,
                Vulkan::PipelineStore::ShaderV2ModuleVersion, Vulkan::PipelineStore::PipelineKeyVersion);
    return 0;
}
} // namespace BbShaderRebuild
