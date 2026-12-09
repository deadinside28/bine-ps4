// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport textures: PS4 GCN surface tiler/detiler adapter delegating Vulkan compute pipeline
// management and dispatch to `BineCore` via `bine-sdk/include/bine/gpu_resources_abi.h`.
#include "textures/detiler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <string>

#include "bbgpu/shaders/detile_macro_128_comp.h"
#include "bbgpu/shaders/detile_macro_16_comp.h"
#include "bbgpu/shaders/detile_macro_32_comp.h"
#include "bbgpu/shaders/detile_macro_64_comp.h"
#include "bbgpu/shaders/detile_macro_8_comp.h"
#include "bbgpu/shaders/detile_macro_96_comp.h"
#include "bbgpu/shaders/detile_micro_128_comp.h"
#include "bbgpu/shaders/detile_micro_16_comp.h"
#include "bbgpu/shaders/detile_micro_32_comp.h"
#include "bbgpu/shaders/detile_micro_64_comp.h"
#include "bbgpu/shaders/detile_micro_8_comp.h"
#include "bbgpu/shaders/detile_micro_96_comp.h"
#include "common/assert.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "render/vk_gpu_profiler.h"
#include "textures/image.h"
#include "textures/image_info.h"
#include "vulkan/instance.h"

namespace VideoCore {

namespace {

[[nodiscard]] const BineGpuResourcesApi* RequireResourcesApi() {
    const BineGpuResourcesApi* api = bine_gpu_resources_get_api();
    ASSERT_MSG(bine_gpu_resources_api_usable(api) != 0,
               "BineCore GPU Resources C99 ABI unavailable or version mismatch");
    return api;
}

struct LevelTableData {
    u32 bank_swizzle;
    u32 micro_tiled_levels;
    u32 num_levels;
    std::array<ImageInfo::MipInfo, 16> levels;
};

[[nodiscard]] std::span<const u32> SelectDetileShader(u32 bpp, bool is_macro) {
    struct Entry {
        u32 bits;
        std::span<const u32> micro;
        std::span<const u32> macro;
    };
    const std::array table = {
        Entry{8u, DETILE_MICRO_8_COMP, DETILE_MACRO_8_COMP},
        Entry{16u, DETILE_MICRO_16_COMP, DETILE_MACRO_16_COMP},
        Entry{32u, DETILE_MICRO_32_COMP, DETILE_MACRO_32_COMP},
        Entry{64u, DETILE_MICRO_64_COMP, DETILE_MACRO_64_COMP},
        Entry{96u, DETILE_MICRO_96_COMP, DETILE_MACRO_96_COMP},
        Entry{128u, DETILE_MICRO_128_COMP, DETILE_MACRO_128_COMP},
    };
    for (const auto& entry : table) {
        if (entry.bits == bpp) {
            return is_macro ? entry.macro : entry.micro;
        }
    }
    UNREACHABLE_MSG("tiling of {}-bit texels", bpp);
}

class ScopedProfilerSection {
public:
    ScopedProfilerSection(Vulkan::GpuProfiler* prof, const ImageInfo& info) : profiler_{prof} {
        if (profiler_ == nullptr) {
            return;
        }
        saved_key_ = profiler_->Current();
        profiler_->Mark(0x711E'0000ull ^ info.guest_size, [&info] {
            return fmt::format("tile image {}x{} fmt {} ({} bytes)", info.size.width,
                               info.size.height, static_cast<u32>(info.pixel_format),
                               info.guest_size);
        });
    }
    ~ScopedProfilerSection() {
        if (profiler_ != nullptr && saved_key_ != 0) {
            profiler_->Resume(saved_key_);
        }
    }

private:
    Vulkan::GpuProfiler* profiler_;
    u64 saved_key_{0};
};

} // namespace

Detiler::Detiler(const Vulkan::Instance& vk_instance, Vulkan::Scheduler& sched,
                 Vulkan::Runtime& rt, StreamBuffer& stream)
    : instance{vk_instance},
      scheduler{sched},
      runtime{rt},
      stream_buffer{stream},
      api_{RequireResourcesApi()} {
    const int32_t rc = api_->compute_tiler_create(instance.AbiHandle(), &handle_);
    ASSERT_MSG(rc == 0 && handle_ != nullptr, "compute_tiler_create failed ({})", rc);
}

Detiler::~Detiler() {
    if (api_ != nullptr && handle_ != nullptr) {
        api_->compute_tiler_destroy(handle_);
        handle_ = nullptr;
    }
}

vk::DescriptorBufferInfo Detiler::LevelTable(const ImageInfo& info, u32 num_levels,
                                             u32 first_level) {
    LevelTableData payload{};
    payload.bank_swizzle = info.bank_swizzle;
    payload.micro_tiled_levels = info.micro_tiled_mips >> first_level;
    payload.num_levels = num_levels;
    for (u32 lvl = 0; lvl < num_levels; ++lvl) {
        auto mip = info.mips_layout[lvl + first_level];
        if (info.props.is_block) {
            mip.pitch = std::max((mip.pitch + 3u) / 4u, 1u);
            mip.height = std::max((mip.height + 3u) / 4u, 1u);
        }
        payload.levels[lvl] = mip;
    }
    const u64 offset =
        stream_buffer.Copy(&payload, sizeof(payload), instance.UniformMinAlignment());
    return vk::DescriptorBufferInfo{stream_buffer.Handle(), offset, sizeof(payload)};
}

void Detiler::Dispatch(const ImageInfo& info, bool tiler,
                       const vk::DescriptorBufferInfo& tiled,
                       const vk::DescriptorBufferInfo& linear,
                       const vk::DescriptorBufferInfo& levels, u32 texels) {
    const auto micro = Gcn::GetMicroTileMode(info.tile_mode);
    const bool is_macro = Gcn::IsMacroTiled(info.array_mode);
    std::array<uint32_t, 12> spec_vals{
        info.num_samples,
        static_cast<uint32_t>(micro),
        Gcn::GetMicroTileThickness(info.array_mode),
        static_cast<uint32_t>(tiler),
    };
    if (is_macro) {
        const auto macro =
            Gcn::CalculateMacrotileMode(info.tile_mode, info.num_bits, info.num_samples);
        const u32 bank_count = Gcn::GetNumBanks(macro);
        spec_vals[4] = static_cast<uint32_t>(info.array_mode);
        spec_vals[5] = static_cast<uint32_t>(Gcn::GetPipeConfig(info.tile_mode));
        spec_vals[6] = Gcn::GetBankWidth(macro);
        spec_vals[7] = Gcn::GetBankHeight(macro);
        spec_vals[8] = bank_count;
        spec_vals[9] = static_cast<uint32_t>(std::bit_width(bank_count) - 1);
        spec_vals[10] =
            Gcn::CalculateTileSplit(info.tile_mode, info.array_mode, micro, info.num_bits);
        spec_vals[11] = Gcn::GetMacrotileAspect(macro);
    }

    const uint32_t spec_count = is_macro ? 12u : 4u;
    const std::span<const u32> spv = SelectDetileShader(info.num_bits, is_macro);
    const uint64_t pipeline_key =
        (static_cast<uint64_t>(info.tile_mode) & 0xFFull) |
        ((static_cast<uint64_t>(info.array_mode) & 0xFFull) << 8) |
        ((static_cast<uint64_t>(info.num_bits) & 0xFFFFull) << 16) |
        ((static_cast<uint64_t>(info.num_samples) & 0xFFull) << 32) |
        (static_cast<uint64_t>(tiler ? 1u : 0u) << 40);
    const std::string debug_label = fmt::format("{} {}-bit {}", Gcn::NameOf(info.tile_mode),
                                                info.num_bits, tiler ? "tiler" : "detiler");
    const uint32_t groups = texels / 64u;
    const BineGpuResourcesApi* api = api_;
    const BineGpuComputeTilerHandle h = handle_;

    scheduler.RecordCrumb(
        {.name = "tiling"},
        [api, h, pipeline_key, spv, spec_vals, spec_count, groups, tiled, linear, levels,
         debug_label](vk::CommandBuffer cmd) {
            BineGpuComputeTilerDispatch d{};
            bine_gpu_compute_tiler_dispatch_init(&d);
            d.pipeline_key = pipeline_key;
            d.spv_words = spv.data();
            d.spv_word_count = spv.size();
            d.spec_constants = spec_vals.data();
            d.spec_constant_count = spec_count;
            d.group_count_x = groups;
            d.tiled_buffer =
                static_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(tiled.buffer));
            d.tiled_offset = tiled.offset;
            d.tiled_range = tiled.range;
            d.linear_buffer =
                static_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(linear.buffer));
            d.linear_offset = linear.offset;
            d.linear_range = linear.range;
            d.levels_ubo_buffer =
                static_cast<BineGpuVkBuffer>(static_cast<VkBuffer>(levels.buffer));
            d.levels_ubo_offset = levels.offset;
            d.levels_ubo_range = levels.range;
            d.debug_name = debug_label.c_str();
            const int32_t rc = api->compute_tiler_record(
                h, static_cast<BineGpuVkCommandBuffer>(static_cast<VkCommandBuffer>(cmd)), &d);
            ASSERT_MSG(rc == 0, "compute_tiler_record failed ({})", rc);
        });
}

std::pair<const Buffer*, u64> Detiler::DetileImage(const Buffer* in_buffer, u64 in_offset,
                                                   const ImageInfo& info, u32 first_level) {
    if (!info.props.is_tiled) {
        return {in_buffer, in_offset};
    }
    const u32 level0 = std::min(first_level, info.resources.levels - 1u);
    const u64 skipped = level0 != 0u ? info.mips_layout[level0].offset : 0ull;
    const u64 out_bytes = info.guest_size - skipped;
    const auto lvl_desc = LevelTable(info, info.resources.levels - level0, level0);
    const auto dst = runtime.GetStagingPool().Request(out_bytes, MemoryType::DeviceLocal);

    scheduler.EndRendering();
    runtime.FlushBarriers();
    const vk::DescriptorBufferInfo src_desc{in_buffer->Handle(), in_offset, info.guest_size};
    const vk::DescriptorBufferInfo dst_desc{dst.buffer->Handle(), dst.offset, out_bytes};
    Dispatch(info, false, src_desc, dst_desc, lvl_desc,
             static_cast<u32>(out_bytes / (info.num_bits / 8u)));
    runtime.AccessBuffer(in_buffer, in_offset, info.guest_size,
                         vk::PipelineStageFlagBits2::eComputeShader,
                         vk::AccessFlagBits2::eShaderRead);
    runtime.AccessBuffer(dst.buffer, dst.offset, out_bytes,
                         vk::PipelineStageFlagBits2::eComputeShader,
                         vk::AccessFlagBits2::eShaderWrite);
    return {dst.buffer, dst.offset};
}

std::pair<const Buffer*, u64> Detiler::TileImage(Image& image,
                                                 std::span<vk::BufferImageCopy> buffer_copies,
                                                 const Buffer* out_buffer, u64 out_offset,
                                                 u64 vram_size) {
    const auto& info = image.info;
    if (!info.props.is_tiled) {
        for (auto& region : buffer_copies) {
            region.bufferOffset += out_offset;
        }
        runtime.DownloadImage(&image, out_buffer, buffer_copies);
        return {nullptr, 0};
    }

    const auto lvl_desc = LevelTable(info, static_cast<u32>(buffer_copies.size()));
    const auto linear_buf =
        runtime.GetStagingPool().Request(info.guest_size, MemoryType::DeviceLocal);
    for (auto& region : buffer_copies) {
        region.bufferOffset += linear_buf.offset;
    }
    runtime.DownloadImage(&image, linear_buf.buffer, buffer_copies);
    runtime.FlushBarriers();

    ScopedProfilerSection prof_guard{Vulkan::GpuProfiler::Get(), info};
    const u32 texel_count = info.guest_size / (info.num_bits / 8u);
    const bool to_host = (out_buffer->mem_type == MemoryType::HostCached ||
                          out_buffer->mem_type == MemoryType::HostUncached);
    u64 contig_cursor = 0;
    for (u32 lvl = 0; lvl < buffer_copies.size(); ++lvl) {
        const auto& mip = info.mips_layout[lvl];
        contig_cursor = (mip.offset == contig_cursor) ? (contig_cursor + mip.size) : ~0ull;
    }

    const vk::DescriptorBufferInfo lin_desc{linear_buf.buffer->Handle(), linear_buf.offset,
                                            info.guest_size};
    const bool stage_via_vram =
        to_host && contig_cursor == info.guest_size && texel_count % 64u == 0u;
    const Buffer* tile_target_buf = out_buffer;
    u64 tile_target_off = out_offset;
    if (stage_via_vram) {
        const auto vram_tmp = runtime.GetStagingPool().Request(
            std::max<u64>(info.guest_size, vram_size), MemoryType::DeviceLocal);
        tile_target_buf = vram_tmp.buffer;
        tile_target_off = vram_tmp.offset;
    }

    const vk::DescriptorBufferInfo tiled_desc{tile_target_buf->Handle(), tile_target_off,
                                              info.guest_size};
    Dispatch(info, true, tiled_desc, lin_desc, lvl_desc, texel_count);
    runtime.AccessBuffer(tile_target_buf, tile_target_off, info.guest_size,
                         vk::PipelineStageFlagBits2::eComputeShader,
                         vk::AccessFlagBits2::eShaderWrite);
    if (stage_via_vram) {
        const vk::BufferCopy region{tile_target_off, out_offset, info.guest_size};
        runtime.CopyBuffer(tile_target_buf, out_buffer, {&region, 1});
        return {tile_target_buf, tile_target_off};
    }
    return {nullptr, 0};
}

} // namespace VideoCore
