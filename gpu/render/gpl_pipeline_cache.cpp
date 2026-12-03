// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/gpl_pipeline_cache.h"

#include <cstring>
#include <system_error>

#include <xxhash.h>

#include "common/elf_info.h"
#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "render/game_vk_state.h"

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace Vulkan {

namespace {

constexpr u32 GplPipelinesMagic = 0x504C5047u; // "GPLP"
constexpr u32 GplPipelinesVersion = 1u;

#pragma pack(push, 1)
struct GplPipelinesHeader {
    u32 magic = GplPipelinesMagic;
    u32 version = GplPipelinesVersion;
    u32 v2_module_version = 0;
    u32 reserved = 0;
    u64 translator_hash = 0;
    u64 ready_flags = 0;
    u64 game_scan_fingerprint = 0;
    u32 entry_count = 0;
    u32 payload_hash_lo = 0;
};

struct DiskPipelineEntry {
    // VertexInput
    u32 vi_topology = 0;
    u8 vi_primitive_restart = 0;
    u8 vi_dynamic_state = 1;
    u8 vi_dynamic_topology = 0;
    u8 pad0 = 0;
    // PreRaster
    u64 pr_vs_hash = 0;
    u64 pr_gs_hash = 0;
    u64 pr_tcs_hash = 0;
    u64 pr_tes_hash = 0;
    u32 pr_polygon_mode = 0;
    u32 pr_provoking_vertex = 0;
    u32 pr_patch_control_points = 0;
    u8 pr_negative_one_to_one = 0;
    u8 pr_depth_clip_enable = 1;
    u8 pr_depth_clamp_enable = 0;
    u8 pad1 = 0;
    u64 vs_pgm_hash = 0;
    u64 vs_stage_state_hash = 0;
    u32 vs_subgroup_size = 64;
    u32 pad2 = 0;
    // FragmentShader
    u64 fs_hash = 0;
    u64 fs_color_spec_hash = 0;
    u32 fs_rasterization_samples = 1;
    u8 fs_sample_shading_enable = 0;
    u8 fs_has_spec_constants = 0;
    u16 pad3 = 0;
    u64 fs_pgm_hash = 0;
    u64 fs_stage_state_hash = 0;
    u32 fs_subgroup_size = 64;
    u32 pad4 = 0;
    u32 fs_spec_values[ShaderV2::GplMaxSpecConstants]{};
    // FragmentOutput
    u32 fo_num_color_attachments = 0;
    u32 fo_color_formats[ShaderV2::GplMaxColorAttachments]{};
    u32 fo_depth_format = 0;
    u32 fo_stencil_format = 0;
    u32 fo_rasterization_samples = 1;
    u8 fo_sample_shading_enable = 0;
    u8 fo_logic_op_enable = 0;
    u8 fo_mixed_depth_samples = 0;
    u8 pad5 = 0;
    u32 fo_logic_op = 0;
    u32 fo_depth_samples = 1;
    u32 fo_color_samples[ShaderV2::GplMaxColorAttachments]{};
    u64 fo_blend_hash = 0;
    struct DiskBlend {
        u8 blend_enable = 0;
        u8 pad[3]{};
        u32 src_color = 0;
        u32 dst_color = 0;
        u32 color_op = 0;
        u32 src_alpha = 0;
        u32 dst_alpha = 0;
        u32 alpha_op = 0;
        u32 write_mask = 0;
    } fo_blend[ShaderV2::GplMaxColorAttachments]{};
};
#pragma pack(pop)
static_assert(sizeof(GplPipelinesHeader) == 48);

DiskPipelineEntry ToDisk(const GplPipelineStateEntry& in) noexcept {
    DiskPipelineEntry d{};
    d.vi_topology = static_cast<u32>(in.vi_key.topology);
    d.vi_primitive_restart = in.vi_key.primitive_restart_enable ? 1 : 0;
    d.vi_dynamic_state = in.vi_key.vertex_input_dynamic_state ? 1 : 0;
    d.vi_dynamic_topology = in.vi_key.dynamic_topology ? 1 : 0;

    d.pr_vs_hash = in.pr_key.vs_hash;
    d.pr_gs_hash = in.pr_key.gs_hash;
    d.pr_tcs_hash = in.pr_key.tcs_hash;
    d.pr_tes_hash = in.pr_key.tes_hash;
    d.pr_polygon_mode = static_cast<u32>(in.pr_key.polygon_mode);
    d.pr_provoking_vertex = static_cast<u32>(in.pr_key.provoking_vertex);
    d.pr_patch_control_points = in.pr_key.patch_control_points;
    d.pr_negative_one_to_one = in.pr_key.negative_one_to_one ? 1 : 0;
    d.pr_depth_clip_enable = in.pr_key.depth_clip_enable ? 1 : 0;
    d.pr_depth_clamp_enable = in.pr_key.depth_clamp_enable ? 1 : 0;
    d.vs_pgm_hash = in.vs_pgm_hash;
    d.vs_stage_state_hash = in.vs_stage_state_hash;
    d.vs_subgroup_size = in.vs_subgroup_size;

    d.fs_hash = in.fs_key.fs_hash;
    d.fs_color_spec_hash = in.fs_key.color_spec_hash;
    d.fs_rasterization_samples = static_cast<u32>(in.fs_key.rasterization_samples);
    d.fs_sample_shading_enable = in.fs_key.sample_shading_enable ? 1 : 0;
    d.fs_has_spec_constants = in.fs_key.has_spec_constants ? 1 : 0;
    d.fs_pgm_hash = in.fs_pgm_hash;
    d.fs_stage_state_hash = in.fs_stage_state_hash;
    d.fs_subgroup_size = in.fs_subgroup_size;
    std::memcpy(d.fs_spec_values, in.fs_spec_values.data(), sizeof(d.fs_spec_values));

    d.fo_num_color_attachments = in.fo_key.num_color_attachments;
    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        d.fo_color_formats[i] = static_cast<u32>(in.fo_key.color_formats[i]);
        d.fo_color_samples[i] = static_cast<u32>(in.fo_desc.color_samples[i]);
        const auto& b = in.fo_desc.blend_attachments[i];
        d.fo_blend[i].blend_enable = b.blendEnable ? 1 : 0;
        d.fo_blend[i].src_color = static_cast<u32>(b.srcColorBlendFactor);
        d.fo_blend[i].dst_color = static_cast<u32>(b.dstColorBlendFactor);
        d.fo_blend[i].color_op = static_cast<u32>(b.colorBlendOp);
        d.fo_blend[i].src_alpha = static_cast<u32>(b.srcAlphaBlendFactor);
        d.fo_blend[i].dst_alpha = static_cast<u32>(b.dstAlphaBlendFactor);
        d.fo_blend[i].alpha_op = static_cast<u32>(b.alphaBlendOp);
        d.fo_blend[i].write_mask = static_cast<u32>(static_cast<VkColorComponentFlags>(b.colorWriteMask));
    }
    d.fo_depth_format = static_cast<u32>(in.fo_key.depth_format);
    d.fo_stencil_format = static_cast<u32>(in.fo_key.stencil_format);
    d.fo_rasterization_samples = static_cast<u32>(in.fo_key.rasterization_samples);
    d.fo_sample_shading_enable = in.fo_key.sample_shading_enable ? 1 : 0;
    d.fo_logic_op_enable = in.fo_desc.logic_op_enable ? 1 : 0;
    d.fo_mixed_depth_samples = in.fo_desc.mixed_depth_samples ? 1 : 0;
    d.fo_logic_op = static_cast<u32>(in.fo_desc.logic_op);
    d.fo_depth_samples = static_cast<u32>(in.fo_desc.depth_samples);
    d.fo_blend_hash = in.fo_key.blend_hash;
    return d;
}

GplPipelineStateEntry FromDisk(const DiskPipelineEntry& d) noexcept {
    GplPipelineStateEntry out{};
    out.vi_key.topology = static_cast<vk::PrimitiveTopology>(d.vi_topology);
    out.vi_key.primitive_restart_enable = d.vi_primitive_restart != 0;
    out.vi_key.vertex_input_dynamic_state = d.vi_dynamic_state != 0;
    out.vi_key.dynamic_topology = d.vi_dynamic_topology != 0;

    out.pr_key.vs_hash = d.pr_vs_hash;
    out.pr_key.gs_hash = d.pr_gs_hash;
    out.pr_key.tcs_hash = d.pr_tcs_hash;
    out.pr_key.tes_hash = d.pr_tes_hash;
    out.pr_key.polygon_mode = static_cast<vk::PolygonMode>(d.pr_polygon_mode);
    out.pr_key.provoking_vertex = static_cast<vk::ProvokingVertexModeEXT>(d.pr_provoking_vertex);
    out.pr_key.patch_control_points = d.pr_patch_control_points;
    out.pr_key.negative_one_to_one = d.pr_negative_one_to_one != 0;
    out.pr_key.depth_clip_enable = d.pr_depth_clip_enable != 0;
    out.pr_key.depth_clamp_enable = d.pr_depth_clamp_enable != 0;
    out.vs_pgm_hash = d.vs_pgm_hash;
    out.vs_stage_state_hash = d.vs_stage_state_hash;
    out.vs_subgroup_size = d.vs_subgroup_size;

    out.fs_key.fs_hash = d.fs_hash;
    out.fs_key.color_spec_hash = d.fs_color_spec_hash;
    out.fs_key.rasterization_samples = static_cast<vk::SampleCountFlagBits>(d.fs_rasterization_samples);
    out.fs_key.sample_shading_enable = d.fs_sample_shading_enable != 0;
    out.fs_key.has_spec_constants = d.fs_has_spec_constants != 0;
    out.fs_pgm_hash = d.fs_pgm_hash;
    out.fs_stage_state_hash = d.fs_stage_state_hash;
    out.fs_subgroup_size = d.fs_subgroup_size;
    std::memcpy(out.fs_spec_values.data(), d.fs_spec_values, sizeof(out.fs_spec_values));

    out.fo_key.num_color_attachments = d.fo_num_color_attachments;
    for (u32 i = 0; i < ShaderV2::GplMaxColorAttachments; ++i) {
        out.fo_key.color_formats[i] = static_cast<vk::Format>(d.fo_color_formats[i]);
        out.fo_desc.color_samples[i] = static_cast<vk::SampleCountFlagBits>(d.fo_color_samples[i]);
        auto& b = out.fo_desc.blend_attachments[i];
        b.blendEnable = d.fo_blend[i].blend_enable != 0 ? VK_TRUE : VK_FALSE;
        b.srcColorBlendFactor = static_cast<vk::BlendFactor>(d.fo_blend[i].src_color);
        b.dstColorBlendFactor = static_cast<vk::BlendFactor>(d.fo_blend[i].dst_color);
        b.colorBlendOp = static_cast<vk::BlendOp>(d.fo_blend[i].color_op);
        b.srcAlphaBlendFactor = static_cast<vk::BlendFactor>(d.fo_blend[i].src_alpha);
        b.dstAlphaBlendFactor = static_cast<vk::BlendFactor>(d.fo_blend[i].dst_alpha);
        b.alphaBlendOp = static_cast<vk::BlendOp>(d.fo_blend[i].alpha_op);
        b.colorWriteMask = vk::ColorComponentFlags{static_cast<VkColorComponentFlags>(d.fo_blend[i].write_mask)};
    }
    out.fo_key.depth_format = static_cast<vk::Format>(d.fo_depth_format);
    out.fo_key.stencil_format = static_cast<vk::Format>(d.fo_stencil_format);
    out.fo_key.rasterization_samples = static_cast<vk::SampleCountFlagBits>(d.fo_rasterization_samples);
    out.fo_key.sample_shading_enable = d.fo_sample_shading_enable != 0;
    out.fo_desc.logic_op_enable = d.fo_logic_op_enable != 0;
    out.fo_desc.mixed_depth_samples = d.fo_mixed_depth_samples != 0;
    out.fo_desc.logic_op = static_cast<vk::LogicOp>(d.fo_logic_op);
    out.fo_desc.depth_samples = static_cast<vk::SampleCountFlagBits>(d.fo_depth_samples);
    out.fo_key.blend_hash = d.fo_blend_hash;
    return out;
}

bool HeaderMatches(const GplPipelinesHeader& h, const ShaderV2::GplStateCacheKey& key) noexcept {
    if (h.magic != GplPipelinesMagic || h.version != GplPipelinesVersion) {
        return false;
    }
    const u32 expected_dyn_topo = GameVkDirect::DynamicTopologyEnabled() ? 1u : 0u;
    if ((h.reserved & 1u) != expected_dyn_topo) {
        return false;
    }
    if (h.v2_module_version != key.v2_module_version ||
        h.translator_hash != key.translator_hash ||
        h.ready_flags != key.ready_flags) {
        return false;
    }
    if (key.game_scan_fingerprint != 0 && h.game_scan_fingerprint != 0 &&
        h.game_scan_fingerprint != key.game_scan_fingerprint) {
        return false;
    }
    return true;
}

bool WriteSnapshot(const std::filesystem::path& path, const ShaderV2::GplStateCacheKey& key,
                   const std::vector<GplPipelineStateEntry>& entries) {
    if (path.empty()) {
        return false;
    }
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return false;
        }
    }

    std::vector<DiskPipelineEntry> disk_entries;
    disk_entries.reserve(entries.size());
    for (const auto& e : entries) {
        disk_entries.push_back(ToDisk(e));
    }

    GplPipelinesHeader header{};
    header.reserved = GameVkDirect::DynamicTopologyEnabled() ? 1u : 0u;
    header.v2_module_version = key.v2_module_version;
    header.translator_hash = key.translator_hash;
    header.ready_flags = key.ready_flags;
    header.game_scan_fingerprint = key.game_scan_fingerprint;
    header.entry_count = static_cast<u32>(disk_entries.size());
    header.payload_hash_lo =
        disk_entries.empty()
            ? 0u
            : static_cast<u32>(XXH3_64bits(disk_entries.data(),
                                           disk_entries.size() * sizeof(DiskPipelineEntry)));

    std::vector<u8> bytes(sizeof(header) + disk_entries.size() * sizeof(DiskPipelineEntry));
    std::memcpy(bytes.data(), &header, sizeof(header));
    if (!disk_entries.empty()) {
        std::memcpy(bytes.data() + sizeof(header), disk_entries.data(),
                    disk_entries.size() * sizeof(DiskPipelineEntry));
    }

#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    std::filesystem::path tmp = path;
    tmp += ".tmp." + std::to_string(pid);

    bool ok = false;
    {
        const Common::FS::IOFile file{tmp, Common::FS::FileAccessMode::Create};
        ok = file.IsOpen() && file.Write(bytes) == bytes.size();
    }
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

} // namespace

GplPipelineStateCache& GplPipelineStateCache::Global() {
    static GplPipelineStateCache instance;
    return instance;
}

std::filesystem::path GplPipelineStateCache::DefaultPath() {
    return Common::FS::GetUserPath(Common::FS::PathType::CacheDir) /
           std::filesystem::path{Common::ElfInfo::Instance().GameSerial()} / "gpl_pipelines.bin";
}

GplFullPipelineKey GplPipelineStateCache::MakeDedupKey(const GplPipelineStateEntry& entry) noexcept {
    GplFullPipelineKey k{entry.vi_key, entry.pr_key, entry.fs_key, entry.fo_key};
    k.pr.layout = vk::PipelineLayout{};
    k.fs.layout = vk::PipelineLayout{};
    return k;
}

bool GplPipelineStateCache::Load(const std::filesystem::path& path,
                                 const ShaderV2::GplStateCacheKey& expected_key) {
    std::lock_guard lock{mutex_};
    entries_.clear();
    seen_.clear();
    generation_ = 0;
    dirty_ = false;

    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen()) {
        return false;
    }
    const u64 file_size = file.GetSize();
    if (file_size < sizeof(GplPipelinesHeader) || file_size > (256ull << 20)) {
        return false;
    }
    std::vector<u8> bytes(static_cast<size_t>(file_size));
    if (file.Read(bytes) != bytes.size()) {
        return false;
    }
    GplPipelinesHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (!HeaderMatches(header, expected_key)) {
        return false;
    }
    const u64 expected_payload_bytes = u64(header.entry_count) * sizeof(DiskPipelineEntry);
    if (sizeof(GplPipelinesHeader) + expected_payload_bytes != file_size) {
        return false;
    }
    std::vector<DiskPipelineEntry> disk_entries(header.entry_count);
    if (!disk_entries.empty()) {
        std::memcpy(disk_entries.data(), bytes.data() + sizeof(GplPipelinesHeader),
                    expected_payload_bytes);
    }
    const u32 actual_hash =
        disk_entries.empty()
            ? 0u
            : static_cast<u32>(XXH3_64bits(disk_entries.data(),
                                           disk_entries.size() * sizeof(DiskPipelineEntry)));
    if (actual_hash != header.payload_hash_lo) {
        return false;
    }

    entries_.reserve(disk_entries.size());
    seen_.reserve(disk_entries.size());
    for (const auto& d : disk_entries) {
        GplPipelineStateEntry entry = FromDisk(d);
        const GplFullPipelineKey dk = MakeDedupKey(entry);
        if (seen_.insert(dk).second) {
            entries_.push_back(std::move(entry));
        }
    }
    return true;
}

bool GplPipelineStateCache::Save(const std::filesystem::path& path,
                                 const ShaderV2::GplStateCacheKey& key) const {
    std::vector<GplPipelineStateEntry> snapshot;
    {
        std::lock_guard lock{mutex_};
        snapshot = entries_;
    }
    std::lock_guard save_lock{save_mutex_};
    return WriteSnapshot(path, key, snapshot);
}

bool GplPipelineStateCache::SaveIfDirty(const std::filesystem::path& path,
                                        const ShaderV2::GplStateCacheKey& key) {
    std::vector<GplPipelineStateEntry> snapshot;
    u64 snap_gen = 0;
    {
        std::lock_guard lock{mutex_};
        if (!dirty_) {
            return true;
        }
        snapshot = entries_;
        snap_gen = generation_;
    }
    std::lock_guard save_lock{save_mutex_};
    if (!WriteSnapshot(path, key, snapshot)) {
        return false;
    }
    std::lock_guard lock{mutex_};
    if (generation_ == snap_gen) {
        dirty_ = false;
    }
    return true;
}

bool GplPipelineStateCache::RecordPipeline(GplPipelineStateEntry entry) {
    entry.pr_key.layout = vk::PipelineLayout{};
    entry.fs_key.layout = vk::PipelineLayout{};
    const GplFullPipelineKey dk = MakeDedupKey(entry);
    std::lock_guard lock{mutex_};
    if (!seen_.insert(dk).second) {
        return false;
    }
    entries_.push_back(std::move(entry));
    ++generation_;
    dirty_ = true;
    return true;
}

std::vector<GplPipelineStateEntry> GplPipelineStateCache::AllEntries() const {
    std::lock_guard lock{mutex_};
    return entries_;
}

size_t GplPipelineStateCache::Count() const {
    std::lock_guard lock{mutex_};
    return entries_.size();
}

bool GplPipelineStateCache::IsDirty() const {
    std::lock_guard lock{mutex_};
    return dirty_;
}

void GplPipelineStateCache::Clear() {
    std::lock_guard lock{mutex_};
    entries_.clear();
    seen_.clear();
    ++generation_;
    dirty_ = false;
}

} // namespace Vulkan
