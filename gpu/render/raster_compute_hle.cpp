// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, dispatches done without running the shader: compute shaders that
// clear metadata (CMASK/HTILE) or copy or clear an image through its memory are recognized by
// their resources and replaced by the tracked metadata state or a Vulkan copy or clear (the
// images live in their own Vulkan memory, not in the buffers the shader would write).

#include "render/raster_internal.h"
#include "shim/bb_env.h"
#include "shim/bbport_clear_format.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace Vulkan {

namespace {

/// The two buffers the shader copies or clears, and whether a flattened user-data buffer is
/// among them. The flat buffer holds only constants; the sharp values the detectors use are
/// already read from it, so it does not take part in the copy or clear.
struct DataBuffers {
    u32 first = 0;
    u32 second = 0;
    bool flatbuf = false;
};

/// The shader's own data buffers, ignoring the metadata the translator appends: the page table
/// of the paged/DMA bindings and the flattened user-data buffer.
std::optional<DataBuffers> FindDataBuffers(const Shader::Info& info) {
    DataBuffers out{};
    u32 count = 0;
    for (u32 i = 0; i < info.buffers.size(); ++i) {
        switch (info.buffers[i].buffer_type) {
        case Shader::BufferType::Guest:
            if (count == 2) {
                return std::nullopt;
            }
            (count == 0 ? out.first : out.second) = i;
            ++count;
            break;
        case Shader::BufferType::Flatbuf:
            out.flatbuf = true;
            break;
        case Shader::BufferType::BdaPagetable:
            if (info.uses_dma) {
                return std::nullopt; // the shader reaches memory through it: not a plain copy
            }
            break;
        default:
            return std::nullopt; // GDS, shared memory, clip planes, faults: not a copy or clear
        }
    }
    if (count != 2 || !info.images.empty()) {
        return std::nullopt;
    }
    return out;
}

/// 64 threads, two own buffers, no images: the copy and clear shaders' shape.
std::optional<DataBuffers> IsTwoBufferShader(const Gcn::ComputeProgram& cs,
                                             const Shader::Info& info) {
    if (cs.num_thread_x.full != 64) {
        return std::nullopt;
    }
    return FindDataBuffers(info);
}

bool FlatbufHleEnabled() {
    static const bool on = !bb_env_off("BB_HLE_FLATBUF");
    return on;
}

u32 FlatbufVerifyLimit() {
    static const u32 limit = static_cast<u32>(bb_env_int("BB_HLE_FLATBUF_VERIFY", 0));
    return limit;
}

/// A flatbuf-shaped copy/clear the switch left to the real shader: counted for BB_HLE_STATS.
/// `count`: the copy detector runs first for every dispatch, so only it counts a shape.
bool TakeFlatbufCandidate(const DataBuffers& buffers, u32& reason, bool count = false) {
    if (!buffers.flatbuf || FlatbufHleEnabled()) {
        return true;
    }
    reason = 6;
    if (count) {
        BbStats::hle_flatbuf_blocked.fetch_add(1, std::memory_order_relaxed);
    }
    return false;
}

/// Guest bytes of level 0 of an image in its linear layout, downloaded for the verify mode.
std::vector<u8> DownloadImageBytes(Rasterizer& rasterizer, VideoCore::Image& image) {
    auto& runtime = rasterizer.GetRuntime();
    const VideoCore::ImageInfo& info = image.info;
    if (info.num_samples != 1 || info.pitch == 0 || info.size.width == 0 || info.props.is_block) {
        return {};
    }
    const u32 bytes_per_pixel = info.num_bits / 8;
    if (bytes_per_pixel == 0 || u64(info.pitch) < u64(info.size.width)) {
        return {};
    }
    // `pitch` is in texels: the buffer's row length is that value and its bytes grow by the
    // pixel size, as VkBufferImageCopy means them.
    const u64 bytes =
        u64(info.pitch) * bytes_per_pixel * info.size.height * info.size.depth * info.resources.layers;
    if (bytes == 0 || bytes > info.guest_size) {
        return {};
    }
    auto staging =
        runtime.GetStagingPool().Request(bytes, VideoCore::MemoryType::HostCached, 16, true);
    if (staging.mapped == nullptr) {
        runtime.GetStagingPool().FreeDeferred(staging);
        return {};
    }
    const vk::BufferImageCopy copy{
        .bufferOffset = staging.offset,
        .bufferRowLength = info.pitch,
        .bufferImageHeight = info.size.height,
        .imageSubresource{
            .aspectMask = info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                              : vk::ImageAspectFlagBits::eColor,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = info.resources.layers,
        },
        .imageOffset = {0, 0, 0},
        .imageExtent = {info.size.width, info.size.height, info.size.depth},
    };
    runtime.DownloadImage(&image, staging.buffer, {&copy, 1});
    runtime.GetScheduler().Finish();
    staging.Invalidate();
    std::vector<u8> out(bytes);
    std::memcpy(out.data(), staging.mapped, bytes);
    runtime.GetStagingPool().FreeDeferred(staging);
    return out;
}

/// Compares the bytes of the pixels of two same-shaped images (row padding excluded).
bool SamePixelBytes(const VideoCore::ImageInfo& a, std::span<const u8> a_bytes,
                    const VideoCore::ImageInfo& b, std::span<const u8> b_bytes, u64& mismatch) {
    const u32 bytes_per_pixel = a.num_bits / 8;
    const u64 row_bytes = u64(a.size.width) * bytes_per_pixel;
    if (a.pitch != b.pitch || a.size.height != b.size.height || a.size.depth != b.size.depth ||
        a.resources.layers != b.resources.layers || row_bytes > u64(a.pitch) * bytes_per_pixel) {
        return false;
    }
    const u64 row_stride = u64(a.pitch) * bytes_per_pixel;
    const u64 rows = u64(a.size.height) * a.size.depth * a.resources.layers;
    for (u64 row = 0; row < rows; ++row) {
        const u64 offset = row * row_stride;
        if (offset + row_bytes > a_bytes.size() || offset + row_bytes > b_bytes.size()) {
            return false;
        }
        if (std::memcmp(a_bytes.data() + offset, b_bytes.data() + offset, row_bytes) != 0) {
            mismatch = offset;
            for (u64 i = 0; i < row_bytes; ++i) {
                if (a_bytes[offset + i] != b_bytes[offset + i]) {
                    mismatch = offset + i;
                    break;
                }
            }
            return false;
        }
    }
    return true;
}

/// R11G11B10's unsigned-float encoding, as the clear shader's SPIR-V does it.
u32 EncodeUfloat5(float value, u32 mantissa_bits) {
    const u32 raw = std::bit_cast<u32>(value);
    const int exponent = int((raw >> 23) & 0xFF) < 128 ? int((raw >> 23) & 0xFF)
                                                      : int((raw >> 23) & 0xFF) - 256;
    const u32 sign = raw >> 31;
    const bool is_zero = raw == 0 || sign != 0;
    const bool is_nan = std::isnan(value);
    const bool is_inf = std::isinf(value);
    const bool is_denorm = exponent <= -15;
    const u32 denorm_mantissa =
        static_cast<u32>(std::nearbyint(value * float(1 << (mantissa_bits + 14))));
    const bool denorm_overflow = (denorm_mantissa >> mantissa_bits) != 0;
    const u32 denorm = denorm_overflow ? (1u << mantissa_bits) : denorm_mantissa;
    const u32 norm_mantissa =
        static_cast<u32>(std::nearbyint(std::ldexp(value, int(mantissa_bits) - exponent)));
    const bool norm_overflow = norm_mantissa >= (2u << mantissa_bits);
    const u32 norm_final_mantissa =
        (norm_overflow ? norm_mantissa >> 1 : norm_mantissa) & ((1u << mantissa_bits) - 1);
    const u32 norm_final_exponent =
        static_cast<u32>((norm_overflow ? exponent + 1 : exponent) + 15) & 0x1F;
    const u32 norm = norm_final_mantissa | (norm_final_exponent << mantissa_bits);
    if (is_zero) {
        return 0;
    }
    if (is_nan) {
        return (31u << mantissa_bits) | 1u;
    }
    if (is_inf) {
        return 31u << mantissa_bits;
    }
    return is_denorm ? denorm : norm;
}

std::optional<u32> ExpectedClearWord(vk::Format format, const float* color) {
    const auto unorm = [](float v) {
        return static_cast<u32>(std::clamp(std::nearbyint(v * 255.0f), 0.0f, 255.0f));
    };
    switch (format) {
    case vk::Format::eB10G11R11UfloatPack32:
        return EncodeUfloat5(color[0], 6) | (EncodeUfloat5(color[1], 6) << 11) |
               (EncodeUfloat5(color[2], 5) << 22);
    case vk::Format::eR32Sfloat:
        return std::bit_cast<u32>(color[0]);
    case vk::Format::eR8G8B8A8Unorm:
        return unorm(color[0]) | (unorm(color[1]) << 8) | (unorm(color[2]) << 16) |
               (unorm(color[3]) << 24);
    case vk::Format::eB8G8R8A8Unorm:
        return unorm(color[2]) | (unorm(color[1]) << 8) | (unorm(color[0]) << 16) |
               (unorm(color[3]) << 24);
    default:
        return std::nullopt;
    }
}

} // namespace

bool Rasterizer::IsComputeMetaClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }
    // A shader writing metadata almost always clears it: the dispatch is skipped and the
    // tracked state updated (reading cleared metadata, as HTILE introspection would, needs the
    // full emulation anyway).
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    for (const auto& desc : info.buffers) {
        if (!desc.IsSpecial() && !desc.is_written &&
            texture_cache.IsMeta(desc.GetSharp(info).base_address)) {
            return false; // reads metadata: a copy
        }
    }
    // Encoding tiled metadata (HTILE from a depth image) computes tile addresses with an xor:
    // such a shader is not a clear.
    if (info.has_bitwise_xor) {
        return false;
    }
    for (const auto& desc : info.buffers) {
        if (!desc.IsSpecial() && desc.is_written &&
            texture_cache.ClearMeta(desc.GetSharp(info).base_address)) {
            if (FrameCapture::Active()) {
                char note[128];
                std::snprintf(note, sizeof(note), "\n  compute meta clear %#llx size %u",
                              (unsigned long long)desc.GetSharp(info).base_address,
                              u32(desc.GetSharp(info).GetSize()));
                FrameCapture::Note(note);
            }
            return true; // all slices taken as cleared
        }
    }
    return false;
}

bool Rasterizer::IsComputeImageCopy(const Pipeline* pipeline, bool dry_run) {
    if (!pipeline->IsCompute()) {
        return false;
    }
    // BB_IMAGE_COPY_LOG=1: also why a copy shader over large buffers was not taken.
    static const bool reject_log = bb_env("BB_IMAGE_COPY_LOG") != nullptr;
    const auto reject = [&](int why, u64 a, u64 b, u64 size) {
        if (reject_log && size >= (1u << 20)) {
            static std::atomic<u32> told{0};
            if (told.fetch_add(1) < 60) {
                std::printf("Image copy rejected (%d): %#llx -> %#llx, %llu bytes, %u groups\n", why,
                            (unsigned long long)a, (unsigned long long)b, (unsigned long long)size,
                            CsRegs().dim_x);
            }
        }
        return false;
    };
    // Two formatted buffers of one size, one read and one written, a dword per thread: a copy
    // between the memory of two images of the same layout.
    const auto& cs = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    const auto data = IsTwoBufferShader(cs, info);
    if (!data) {
        return false;
    }
    u32 flatbuf_reason = 0;
    if (!TakeFlatbufCandidate(*data, flatbuf_reason, true)) {
        return reject(int(flatbuf_reason), 0, 0, 0);
    }
    const auto& desc0 = info.buffers[data->first];
    const auto& desc1 = info.buffers[data->second];
    if (!desc0.is_formatted || !desc1.is_formatted || desc0.is_written == desc1.is_written) {
        return false;
    }
    const Gcn::Buffer buf0 = desc0.GetSharp(info);
    const Gcn::Buffer buf1 = desc1.GetSharp(info);
    if (buf0.GetSize() != buf1.GetSize() || cs.dim_x != buf0.GetSize() / 256) {
        return reject(1, buf0.base_address, buf1.base_address, buf0.GetSize());
    }
    const auto image0_id = texture_cache.FindImageFromRange(buf0.base_address, buf0.GetSize());
    if (!image0_id) {
        return reject(2, buf0.base_address, buf1.base_address, buf0.GetSize());
    }
    auto image1_id = texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id && !desc1.is_written) {
        return reject(3, buf0.base_address, buf1.base_address, buf0.GetSize());
    }
    if (!image1_id) {
        // The destination is no image yet (the game reads it as a texture later: its previous
        // frame's targets): one like the source is made there. The shader through memory meant
        // tiling the target into the game's memory and uploading it again every frame, and with
        // a reduced preset resolving its proxy first (live preset changes).
        const auto& source = texture_cache.GetImage(image0_id);
        if (source.info.guest_size > buf1.GetSize() || source.info.num_samples != 1 ||
            BbToggle::Disabled(BbToggle::ComputeCopyNewImage)) {
            return reject(3, buf0.base_address, buf1.base_address, buf0.GetSize());
        }
        VideoCore::TextureCache::ImageDesc desc{};
        desc.info = source.info;
        desc.info.guest_address = buf1.base_address;
        desc.type = VideoCore::TextureCache::BindingType::Texture;
        image1_id = texture_cache.FindImage(desc, true);
        if (!image1_id) {
            return reject(5, buf0.base_address, buf1.base_address, buf0.GetSize());
        }
    }
    auto& image0 = texture_cache.GetImage(image0_id);
    auto& image1 = texture_cache.GetImage(image1_id);
    // The buffers may run past the images (padding up to the next one: the light shafts' 960x540
    // targets are copied as 0x241800 bytes of 0x240000): those bytes are copied as a buffer.
    // A depth image with stencil is copied with its stencil plane after it: the destination
    // (a colour image of the depth, R32F) takes the depth; the stencil bytes go as a buffer.
    const bool stencil_plane = image0.info.props.has_stencil || image1.info.props.has_stencil;
    const u64 MaxTail = stencil_plane ? image0.info.guest_size / 2 : 64_KB;
    const u64 image_size = image0.info.guest_size;
    if (image_size != image1.info.guest_size || image0.info.pitch != image1.info.pitch ||
        buf0.GetSize() < image_size || buf0.GetSize() - image_size > MaxTail ||
        image0.info.num_bits != image1.info.num_bits) {
        if (reject_log) {
            static std::atomic<u32> told{0};
            if (told.fetch_add(1) < 20) {
                std::printf("Image copy rejected (4): %ux%u fmt %u size %llu pitch %u bits %u / %ux%u fmt %u size %llu pitch %u bits %u, buffer %llu\n",
                            image0.info.size.width, image0.info.size.height, u32(image0.info.pixel_format),
                            (unsigned long long)image0.info.guest_size, image0.info.pitch, image0.info.num_bits,
                            image1.info.size.width, image1.info.size.height, u32(image1.info.pixel_format),
                            (unsigned long long)image1.info.guest_size, image1.info.pitch, image1.info.num_bits,
                            (unsigned long long)buf0.GetSize());
            }
        }
        return false;
    }
    auto& src = desc0.is_written ? image1 : image0;
    auto& dst = desc0.is_written ? image0 : image1;
    // BB_IMAGE_COPY_LOG=1 (diagnostics): the copies recognized.
    static const bool copy_log = bb_env("BB_IMAGE_COPY_LOG") != nullptr;
    if (copy_log) {
        static std::atomic<u32> printed{0};
        if (printed.fetch_add(1) < 40) {
            std::printf("Image copy: %#llx (%ux%u fmt %u flags %#x) -> %#llx (%ux%u fmt %u flags "
                        "%#x), %u bytes\n",
                        (unsigned long long)src.info.guest_address, src.info.size.width,
                        src.info.size.height, u32(src.info.pixel_format), u32(src.Content().flags),
                        (unsigned long long)dst.info.guest_address, dst.info.size.width,
                        dst.info.size.height, u32(dst.info.pixel_format), u32(dst.Content().flags),
                        u32(buf0.GetSize()));
        }
    }
    if (dry_run) {
        return false;
    }
    // Reduced presets: the proxies are copied, not the native images (a resolve each).
    const auto src_id = desc0.is_written ? image1_id : image0_id;
    const auto dst_id = desc0.is_written ? image0_id : image1_id;
    // BB_HLE_FLATBUF_VERIFY=N (diagnostics): the source and destination bytes of the first N
    // flatbuf copies, after each image is downloaded, must be equal (the shader is dst[i] =
    // src[i]; the flat buffer only carries constants).
    std::vector<u8> verify_source;
    if (data->flatbuf && FlatbufVerifyLimit() != 0) {
        static std::atomic<u32> checked{0};
        if (checked.fetch_add(1, std::memory_order_relaxed) < FlatbufVerifyLimit()) {
            verify_source = DownloadImageBytes(*this, src);
        }
    }
    const bool direct_copy = !scene_targets->CopyProxy(src_id, dst_id);
    if (direct_copy) {
        runtime.CopyColorAndDepth(&src, &dst);
    } else if (!verify_source.empty()) {
        LOG_WARNING(Render_Vulkan, "HLE flatbuf verify: copy via a reduced-preset proxy, skipped");
    }
    if (direct_copy && !verify_source.empty()) {
        if (src.info.pixel_format != dst.info.pixel_format ||
            src.info.props.is_depth != dst.info.props.is_depth) {
            LOG_WARNING(Render_Vulkan,
                        "HLE flatbuf verify: copy {:#x} -> {:#x} changes format or depth/colour, "
                        "not byte-compared",
                        (unsigned long long)src.info.guest_address,
                        (unsigned long long)dst.info.guest_address);
        } else {
            const auto destination = DownloadImageBytes(*this, dst);
            u64 mismatch = 0;
            if (destination.empty() ||
                !SamePixelBytes(src.info, verify_source, dst.info, destination, mismatch)) {
                LOG_WARNING(Render_Vulkan,
                            "HLE flatbuf verify: copy {:#x} -> {:#x} differs at byte {} of {} "
                            "(source {} bytes, destination {} bytes)",
                            (unsigned long long)src.info.guest_address,
                            (unsigned long long)dst.info.guest_address,
                            (unsigned long long)mismatch, (unsigned long long)image_size,
                            verify_source.size(), destination.size());
            } else {
                LOG_WARNING(Render_Vulkan,
                            "HLE flatbuf verify: copy {:#x} -> {:#x}, {} bytes equal",
                            (unsigned long long)src.info.guest_address,
                            (unsigned long long)dst.info.guest_address,
                            (unsigned long long)image_size);
            }
        }
    }
    // Before: the shader ran (5 times a frame over the light shafts), writing 2.3 MiB into the
    // game's memory each time (in place: those blocks are dynamic), the target then uploaded
    // from there again: 3.4 ms of GPU time a frame with BB_GUEST_UNCACHED on an RX 7800 XT.
    if (const u64 tail = buf0.GetSize() - image_size) {
        const VAddr src_tail = src.info.guest_address + image_size;
        const VAddr dst_tail = dst.info.guest_address + image_size;
        const auto [src_buffer, src_offset] = buffer_cache.ObtainBuffer(src_tail, u32(tail), false);
        const auto [dst_buffer, dst_offset] = buffer_cache.ObtainBuffer(dst_tail, u32(tail), true);
        const vk::BufferCopy copy{src_offset, dst_offset, tail};
        runtime.CopyBuffer(src_buffer, dst_buffer, {&copy, 1});
        texture_cache.InvalidateMemoryFromGPU(dst_tail, tail);
    }
    if (data->flatbuf) {
        BbStats::hle_flatbuf_copy.fetch_add(1, std::memory_order_relaxed);
        BbStats::hle_flatbuf_bytes.fetch_add(image_size, std::memory_order_relaxed);
    }
    return true;
}

/// BB_IMAGE_CLEAR_LOG=1: why a clear shader (cs 8b355b5a) went to the real shader, once per reason
/// and group count: the number of the failing check in IsComputeImageClear.
static bool RejectClear(int reason, u32 dim_x) {
    static const bool log = bb_env_on("BB_IMAGE_CLEAR_LOG");
    if (log) {
        static std::mutex mutex;
        static std::set<std::pair<int, u32>> told;
        std::scoped_lock lock{mutex};
        if (reason > 1 && told.emplace(reason, dim_x).second) {
            std::printf("Image clear HLE: rejected at check %d (%u groups)\n", reason, dim_x);
        }
    }
    return false;
}

bool Rasterizer::IsComputeImageClear(const Pipeline* pipeline) {
    int reason = 0;
    if (!pipeline->IsCompute()) {
        return RejectClear(++reason, 0);
    }
    // A raw vec4 read and a formatted buffer over one layer of a color image written, 128
    // elements per workgroup: a clear of that image to the vec4.
    const auto& cs = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    const auto data = IsTwoBufferShader(cs, info);
    if (!data) {
        return RejectClear(++reason, cs.dim_x);
    }
    u32 flatbuf_reason = 0;
    if (!TakeFlatbufCandidate(*data, flatbuf_reason)) {
        return RejectClear(int(flatbuf_reason), cs.dim_x);
    }
    const auto& value_desc = info.buffers[data->first];
    const auto& target_desc = info.buffers[data->second];
    if (value_desc.is_formatted || !target_desc.is_formatted || value_desc.is_written ||
        !target_desc.is_written) {
        return RejectClear(++reason, cs.dim_x);
    }
    const Gcn::Buffer value = value_desc.GetSharp(info);
    const Gcn::Buffer target = target_desc.GetSharp(info);
    const u32 bits = Gcn::NumBitsPerBlock(target.GetDataFmt());
    if (FrameCapture::Active()) {
        const auto id = texture_cache.FindImageFromRange(target.base_address, target.GetSize(), false);
        char note[200];
        std::snprintf(note, sizeof(note),
                      "\n  clear shader: target %#llx size %u bits %u groups %u; image %#llx size %u "
                      "layers %u",
                      (unsigned long long)target.base_address, u32(target.GetSize()), bits,
                      u32(cs.dim_x),
                      id ? (unsigned long long)texture_cache.GetImage(id).info.guest_address : 0ull,
                      id ? u32(texture_cache.GetImage(id).info.guest_size) : 0u,
                      id ? texture_cache.GetImage(id).info.resources.layers : 0u);
        FrameCapture::Note(note);
    }
    if (value.GetSize() != 16 || cs.dim_x * 128ULL * (bits / 8) != target.GetSize()) {
        return RejectClear(++reason, cs.dim_x);
    }
    // The whole image, or one layer of an array or cube (the point lights' shadow cube is cleared
    // a face at a time: the game's shader alone wrote only memory, the faces kept older shadows
    // that showed as wedges of light, 2026-10-29).
    VideoCore::ImageId image_id =
        texture_cache.FindImageFromRange(target.base_address, target.GetSize(), false);
    u32 layer = 0;
    bool one_layer = false;
    if (!image_id || texture_cache.GetImage(image_id).info.guest_size != target.GetSize()) {
        image_id = texture_cache.FindImageLayer(target.base_address, target.GetSize(), layer);
        one_layer = bool(image_id);
    }
    if (!image_id) {
        return RejectClear(++reason, cs.dim_x);
    }
    auto& image = texture_cache.GetImage(image_id);
    if ((!one_layer && image.info.guest_size != target.GetSize()) ||
        image.info.num_bits != bits || image.info.props.is_depth) {
        return RejectClear(++reason, cs.dim_x);
    }
    // vkCmdClearColorImage writes the color in the image's create format, and the image found may
    // have been created in another one of the same size (R32Sfloat where the game now writes
    // R8G8B8A8Unorm: the SSR mask smeared the world after a load). Only the format the shader
    // writes is replaced; otherwise the shader runs. Experiment 262144 restores the old path.
    using BbClearFormat::Verdict;
    const vk::Format requested =
        GcnToVk::TrySurfaceFormat(target.GetDataFmt(), target.GetNumberFmt());
    const Verdict verdict = BbClearFormat::Decide(
        requested, image.info.pixel_format, BbToggle::Experiment(BbClearFormat::AllowMismatch));
    if (verdict != Verdict::Replace && verdict != Verdict::ReplaceMismatch) {
        return RejectClear(7, cs.dim_x); // the shader runs, as with BB_HLE_OFF=4
    }
    const auto* color = reinterpret_cast<const float*>(value.base_address);
    const vk::ClearValue clear{
        .color = {.float32 = std::array<float, 4>{color[0], color[1], color[2], color[3]}},
    };
    const VideoCore::SubresourceRange range =
        one_layer ? VideoCore::SubresourceRange{.base = {.level = 0, .layer = layer},
                                                .extent = {.levels = 1, .layers = 1}}
                  : VideoCore::SubresourceRange{.base = {.level = 0, .layer = 0},
                                                .extent = image.info.resources};
    if (FrameCapture::Active()) {
        char note[96];
        std::snprintf(note, sizeof(note), "\n  clear shader: %s %u cleared",
                      one_layer ? "layer" : "image, layers", one_layer ? layer : range.extent.layers);
        FrameCapture::Note(note);
    }
    runtime.ClearImage(&image, range, clear);
    if (data->flatbuf && FlatbufVerifyLimit() != 0) {
        static std::atomic<u32> checked{0};
        if (checked.fetch_add(1, std::memory_order_relaxed) < FlatbufVerifyLimit()) {
            const auto bytes = DownloadImageBytes(*this, image);
            const u32 bytes_per_pixel = image.info.num_bits / 8;
            const auto expected = ExpectedClearWord(image.info.pixel_format, color);
            const u32 first_layer = one_layer ? layer : 0;
            const u32 layers = one_layer ? 1 : image.info.resources.layers;
            u64 bad = ~0ull, pixels = 0;
            u32 first_word = 0;
            if (!bytes.empty() && bytes_per_pixel == 4) {
                for (u32 l = 0; l < layers; ++l) {
                    const u64 layer = u64(first_layer + l) * image.info.size.depth;
                    for (u32 z = 0; z < image.info.size.depth; ++z) {
                        const u64 slice = layer + z;
                        for (u32 y = 0; y < image.info.size.height; ++y) {
                            const u64 row =
                                (slice * image.info.size.height + y) * u64(image.info.pitch) * 4;
                            for (u32 x = 0; x < image.info.size.width; ++x) {
                                const u64 at = row + u64(x) * 4;
                                if (at + 4 > bytes.size()) {
                                    bad = at;
                                    break;
                                }
                                u32 word;
                                std::memcpy(&word, bytes.data() + at, 4);
                                if (pixels++ == 0) {
                                    first_word = word;
                                }
                                if (word != (expected ? *expected : first_word)) {
                                    bad = at;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (bytes.empty() || bytes_per_pixel != 4) {
                LOG_WARNING(Render_Vulkan,
                            "HLE flatbuf verify: clear {:#x} ({} bits), not byte-checkable",
                            (unsigned long long)image.info.guest_address, image.info.num_bits);
            } else if (bad != ~0ull) {
                LOG_WARNING(Render_Vulkan,
                            "HLE flatbuf verify: clear {:#x} differs at byte {} of {} ({})",
                            (unsigned long long)image.info.guest_address,
                            (unsigned long long)bad, (unsigned long long)bytes.size(),
                            expected ? "expected value" : "non-uniform fill");
            } else {
                LOG_WARNING(Render_Vulkan,
                            "HLE flatbuf verify: clear {:#x}, {} pixels equal ({})",
                            (unsigned long long)image.info.guest_address,
                            (unsigned long long)pixels,
                            expected ? "expected value" : "uniform fill");
            }
        }
    }
    if (data->flatbuf) {
        BbStats::hle_flatbuf_clear.fetch_add(1, std::memory_order_relaxed);
        BbStats::hle_flatbuf_bytes.fetch_add(target.GetSize(), std::memory_order_relaxed);
    }
    return true;
}

} // namespace Vulkan
