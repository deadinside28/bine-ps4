// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_v2_real_verify.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <vulkan/vulkan_format_traits.hpp>

#include "render/runtime.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "textures/image.h"
#include "vulkan/instance.h"

namespace Vulkan::ShaderV2 {

namespace {

/// How a format's texels are compared on the host (the same rules as the scratch verifier, plus
/// the formats a scene pass writes).
enum class Kind { Unorm, Snorm, Float, Other };

struct FormatInfo {
    u32 channels = 4;
    u32 bits = 8;
    Kind kind = Kind::Other;
    u32 texel_bytes = 0;
};

FormatInfo Classify(vk::Format format, u32 texel_bytes) {
    using vk::Format;
    switch (format) {
    case Format::eR8Unorm:
    case Format::eR8Snorm:
        if (texel_bytes == 0) {
            texel_bytes = 1;
        }
        return {1, 8, format == Format::eR8Snorm ? Kind::Snorm : Kind::Unorm, texel_bytes};
    case Format::eR8G8Unorm:
    case Format::eR8G8Snorm:
        return {2, 8, format == Format::eR8G8Snorm ? Kind::Snorm : Kind::Unorm, texel_bytes};
    case Format::eR8G8B8A8Unorm:
    case Format::eB8G8R8A8Unorm:
        return {4, 8, Kind::Unorm, texel_bytes};
    case Format::eR8G8B8A8Srgb:
    case Format::eB8G8R8A8Srgb:
        return {4, 8, Kind::Unorm, texel_bytes};
    case Format::eR8G8B8A8Snorm:
        return {4, 8, Kind::Snorm, texel_bytes};
    case Format::eR16G16B16A16Unorm:
        return {4, 16, Kind::Unorm, texel_bytes};
    case Format::eR16G16B16A16Snorm:
        return {4, 16, Kind::Snorm, texel_bytes};
    case Format::eR16G16B16A16Sfloat:
        return {4, 16, Kind::Float, texel_bytes};
    case Format::eR16G16Unorm:
        return {2, 16, Kind::Unorm, texel_bytes};
    case Format::eR16G16Sfloat:
        return {2, 16, Kind::Float, texel_bytes};
    case Format::eR32Sfloat:
        return {1, 32, Kind::Float, texel_bytes};
    case Format::eR32G32Sfloat:
        return {2, 32, Kind::Float, texel_bytes};
    case Format::eR32G32B32A32Sfloat:
        return {4, 32, Kind::Float, texel_bytes};
    case Format::eA2B10G10R10UnormPack32:
    case Format::eA2R10G10B10UnormPack32:
        return {4, 10, Kind::Unorm, texel_bytes};
    // Depth/stencil codes: one depth code per texel, the stencil aspect as 8-bit bytes.
    case Format::eD16Unorm:
    case Format::eD16UnormS8Uint:
        return {1, 16, Kind::Unorm, texel_bytes != 0 ? texel_bytes : 2};
    case Format::eD32Sfloat:
    case Format::eD32SfloatS8Uint:
        return {1, 32, Kind::Unorm, texel_bytes != 0 ? texel_bytes : 4};
    case Format::eS8Uint:
        return {1, 8, Kind::Unorm, texel_bytes != 0 ? texel_bytes : 1};
    default:
        return {4, 8, Kind::Other, texel_bytes};
    }
}

float HalfToFloat(u16 half) {
    const u32 sign = u32(half & 0x8000) << 16;
    const u32 exponent = (half >> 10) & 0x1F;
    const u32 mantissa = half & 0x3FF;
    u32 bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            u32 m = mantissa;
            s32 e = -1;
            while ((m & 0x400) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | u32(127 + e + 1) << 23 | (u32(m & 0x3FF) << 13);
        }
    } else if (exponent == 0x1F) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | (u32(127 + s32(exponent) - 15) << 23) | (u32(mantissa) << 13);
    }
    return std::bit_cast<float>(bits);
}

float FloatComponent(const u8* texel, u32 index, const FormatInfo& info) {
    if (info.bits == 16) {
        u16 half;
        std::memcpy(&half, texel + index * 2, 2);
        return HalfToFloat(half);
    }
    float value;
    std::memcpy(&value, texel + index * 4, 4);
    return value;
}

struct ChannelValue {
    u32 raw = 0;
    float value = 0.0f;
};

float UnormToFloat(u32 raw, u32 bits) {
    const double max = bits >= 32 ? 4294967295.0 : double((u64{1} << bits) - 1);
    return float(double(raw) / max);
}

float SnormToFloat(u32 raw, u32 bits) {
    const s32 sign = s32(u64{1} << (bits - 1));
    const s32 value = (s32(raw) & sign) != 0 ? s32(raw) - s32(u64{1} << bits) : s32(raw);
    return std::max(-1.0f, float(value) / float(sign - 1));
}

/// Decodes the components as the target stores them: only for the diagnostic print, not for the
/// comparison (which works on the stored codes).
u32 DecodeChannels(const u8* texel, const FormatInfo& info, bool packed10, ChannelValue* out) {
    if (packed10) {
        u32 word;
        std::memcpy(&word, texel, 4);
        for (u32 c = 0; c < 4; ++c) {
            out[c].raw = c < 3 ? (word >> (10 * c)) & 0x3FF : (word >> 30) & 0x3;
            out[c].value = c < 3 ? float(out[c].raw) / 1023.0f : float(out[c].raw) / 3.0f;
        }
        return 4;
    }
    const u32 channels = std::min(info.channels, 4u);
    for (u32 c = 0; c < channels; ++c) {
        if (info.bits == 16) {
            u16 half;
            std::memcpy(&half, texel + c * 2, 2);
            out[c].raw = half;
            out[c].value = info.kind == Kind::Float ? HalfToFloat(half)
                           : info.kind == Kind::Snorm ? SnormToFloat(half, 16)
                                                      : UnormToFloat(half, 16);
        } else if (info.bits == 32) {
            u32 word;
            std::memcpy(&word, texel + c * 4, 4);
            out[c].raw = word;
            out[c].value = info.kind == Kind::Float ? std::bit_cast<float>(word)
                                                    : UnormToFloat(word, 32);
        } else {
            out[c].raw = texel[c];
            out[c].value = info.kind == Kind::Snorm ? SnormToFloat(texel[c], 8)
                           : info.kind == Kind::Float ? float(texel[c])
                                                      : UnormToFloat(texel[c], 8);
        }
    }
    return channels;
}

char ChannelLabel(vk::Format format, u32 channel, bool depth, bool stencil) {
    if (stencil) {
        return 'S';
    }
    if (depth) {
        return 'D';
    }
    const bool bgra = format == vk::Format::eB8G8R8A8Unorm ||
                      format == vk::Format::eB8G8R8A8Srgb ||
                      format == vk::Format::eA2R10G10B10UnormPack32;
    static const char* const rgba = "RGBA";
    static const char* const bgra_names = "BGRA";
    return (bgra ? bgra_names : rgba)[std::min(channel, 3u)];
}

u32 HexWidth(const FormatInfo& info, bool packed10) {
    return packed10 ? 3u : info.bits == 8 ? 2u : info.bits == 16 ? 4u : 8u;
}

u64 TexelDelta(const u8* a, const u8* b, const FormatInfo& info) {
    const u32 bytes = info.channels * info.bits / 8;
    u64 worst = 0;
    if (info.bits == 8) {
        for (u32 i = 0; i < bytes; ++i) {
            worst = std::max<u64>(worst, std::abs(s32(a[i]) - s32(b[i])));
        }
        return worst;
    }
    if (info.bits == 16) {
        for (u32 i = 0; i + 1 < bytes; i += 2) {
            u16 x, y;
            std::memcpy(&x, a + i, 2);
            std::memcpy(&y, b + i, 2);
            worst = std::max<u64>(worst, std::abs(s32(x) - s32(y)));
        }
        return worst;
    }
    if (info.bits == 32 && info.channels == 1) {
        u32 x, y;
        std::memcpy(&x, a, 4);
        std::memcpy(&y, b, 4);
        return x > y ? u64(x) - y : u64(y) - x;
    }
    // 10-bit components in one 32-bit word; other multi-channel 32-bit layouts compare by bytes.
    if (info.bits == 10) {
        u32 x, y;
        std::memcpy(&x, a, 4);
        std::memcpy(&y, b, 4);
        for (u32 shift = 0; shift < 30; shift += 10) {
            worst = std::max<u64>(
                worst, std::abs(s32((x >> shift) & 0x3FF) - s32((y >> shift) & 0x3FF)));
        }
        worst = std::max<u64>(worst, std::abs(s32((x >> 30) & 0x3) - s32((y >> 30) & 0x3)));
        return worst;
    }
    for (u32 i = 0; i < bytes; ++i) {
        worst = std::max<u64>(worst, std::abs(s32(a[i]) - s32(b[i])));
    }
    return worst;
}

const char* SlotName(u32 slot) {
    static const char* const colors[] = {"color0", "color1", "color2", "color3",
                                         "color4", "color5", "color6", "color7"};
    return slot < 8 ? colors[slot] : slot == 8 ? "depth" : "stencil";
}

bool ReadOnlyDepthLayout(vk::ImageLayout layout) {
    return layout == vk::ImageLayout::eDepthReadOnlyOptimal ||
           layout == vk::ImageLayout::eDepthStencilReadOnlyOptimal ||
           layout == vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal;
}

} // namespace

RealVerifier::RealVerifier(const Instance& instance_, Scheduler& scheduler_, Runtime& runtime_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_} {
    all = bb_env_on("BB_SHADER_V2_VERIFY2_ALL") != 0;
}

RealVerifier::~RealVerifier() {
    Summary();
}

bool RealVerifier::DrawDone(u64 vs_hash, u64 ps_hash) const {
    if (all) {
        return false;
    }
    std::scoped_lock lock{mutex};
    return draw_done.contains({vs_hash, ps_hash});
}

void RealVerifier::MarkDrawDone(u64 vs_hash, u64 ps_hash, bool differed) {
    if (all) {
        return;
    }
    std::scoped_lock lock{mutex};
    const u32 attempts = ++draw_attempts[{vs_hash, ps_hash}];
    if (differed || attempts >= MaxAttempts) {
        draw_done.insert({vs_hash, ps_hash});
    }
}

bool RealVerifier::ComputeDone(u64 cs_hash) const {
    if (all) {
        return false;
    }
    std::scoped_lock lock{mutex};
    return compute_done.contains(cs_hash);
}

void RealVerifier::MarkComputeDone(u64 cs_hash, bool differed) {
    if (all) {
        return;
    }
    std::scoped_lock lock{mutex};
    const u32 attempts = ++compute_attempts[cs_hash];
    if (differed || attempts >= MaxAttempts) {
        compute_done.insert(cs_hash);
    }
}

RealVerifier::ImageCopies* RealVerifier::ImageCopiesFor(const RealAttachment& attachment, u32 slot,
                                                        bool allocate) {
    if (attachment.format == vk::Format::eUndefined || attachment.width == 0 ||
        attachment.height == 0 || attachment.texel_bytes == 0) {
        return nullptr;
    }
    const auto key = std::tuple<u32, u32, u32, u32, bool, bool>{
        u32(attachment.format), attachment.width, attachment.height, slot, attachment.depth,
        attachment.stencil};
    std::scoped_lock lock{copies_mutex};
    if (const auto it = image_copies.find(key); it != image_copies.end()) {
        return it->second.get();
    }
    if (!allocate) {
        return nullptr;
    }
    const u64 bytes = u64(attachment.width) * attachment.height * attachment.texel_bytes;
    if (bytes == 0 || bytes > (u64{512} << 20)) {
        return nullptr;
    }
    auto copies = std::make_unique<ImageCopies>();
    copies->bytes = bytes;
    copies->depth = attachment.depth;
    copies->stencil = attachment.stencil;
    copies->format = attachment.format;
    copies->width = attachment.width;
    copies->height = attachment.height;
    for (auto& host : copies->host) {
        host = std::make_unique<VideoCore::Buffer>(instance, 0, bytes,
                                                   VideoCore::MemoryType::HostCached,
                                                   "V2 verify2 target");
        if (!host->Valid() || host->mapped_data.empty()) {
            return nullptr;
        }
    }
    auto [it, inserted] = image_copies.emplace(key, std::move(copies));
    (void)inserted;
    return it->second.get();
}

RealVerifier::BufferCopies* RealVerifier::BufferCopiesFor(u64 bytes, u32 slot, bool allocate) {
    if (bytes == 0 || bytes > (u64{512} << 20)) {
        return nullptr;
    }
    const auto key = std::pair<u64, u32>{bytes, slot};
    std::scoped_lock lock{copies_mutex};
    if (const auto it = buffer_copies.find(key); it != buffer_copies.end()) {
        return it->second.get();
    }
    if (!allocate) {
        return nullptr;
    }
    auto copies = std::make_unique<BufferCopies>();
    copies->bytes = bytes;
    for (auto& host : copies->host) {
        host = std::make_unique<VideoCore::Buffer>(instance, 0, bytes,
                                                   VideoCore::MemoryType::HostCached,
                                                   "V2 verify2 buffer");
        if (!host->Valid() || host->mapped_data.empty()) {
            return nullptr;
        }
    }
    auto [it, inserted] = buffer_copies.emplace(key, std::move(copies));
    (void)inserted;
    return it->second.get();
}

void RealVerifier::TransitionTo(VideoCore::Image& image, const RealAttachment& attachment,
                                vk::ImageLayout layout, vk::PipelineStageFlags2 stage,
                                vk::AccessFlags2 access) {
    const VideoCore::SubresourceRange range{{attachment.level, attachment.layer}, {1, 1}};
    runtime.Transit(&image, layout, stage, access, range);
    runtime.FlushBarriers();
}

void RealVerifier::TransitionBack(VideoCore::Image& image, const RealAttachment& attachment) {
    vk::PipelineStageFlags2 stage = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
    vk::AccessFlags2 access =
        vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
    if (attachment.depth || attachment.stencil) {
        stage = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                vk::PipelineStageFlagBits2::eLateFragmentTests;
        access = ReadOnlyDepthLayout(attachment.layout)
                     ? vk::AccessFlagBits2::eDepthStencilAttachmentRead
                     : vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                           vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
    }
    TransitionTo(image, attachment, attachment.layout, stage, access);
}

bool RealVerifier::SnapshotImage(const RealAttachment& attachment, u32 slot) {
    if (attachment.image == nullptr) {
        return false;
    }
    ImageCopies* copies = ImageCopiesFor(attachment, slot, true);
    if (copies == nullptr) {
        return false;
    }
    VideoCore::Image& image = *attachment.image;
    scheduler.EndRendering();
    TransitionTo(image, attachment, vk::ImageLayout::eTransferSrcOptimal,
                 vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
    const vk::BufferImageCopy copy{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {attachment.aspect, attachment.level, attachment.layer, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {attachment.width, attachment.height, 1},
    };
    scheduler.Record([image_handle = image.GetImage(),
                      host = copies->host[0]->Handle(), copy](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyImageToBuffer(image_handle, vk::ImageLayout::eTransferSrcOptimal, host, 1,
                                 &copy);
    });
    runtime.AccessBuffer(copies->host[0].get(), 0, copies->bytes,
                         vk::PipelineStageFlagBits2::eCopy,
                         vk::AccessFlagBits2::eTransferWrite);
    return true;
}

namespace {
bool ReadImageToHost(Scheduler& scheduler, Runtime& runtime, const RealAttachment& attachment,
                     const std::unique_ptr<VideoCore::Buffer>& host, u64 bytes) {
    if (attachment.image == nullptr || !host->Valid()) {
        return false;
    }
    VideoCore::Image& image = *attachment.image;
    const VideoCore::SubresourceRange range{{attachment.level, attachment.layer}, {1, 1}};
    scheduler.EndRendering();
    runtime.Transit(&image, vk::ImageLayout::eTransferSrcOptimal,
                    vk::PipelineStageFlagBits2::eCopy,
                    vk::AccessFlagBits2::eTransferRead, range);
    runtime.FlushBarriers();
    const vk::BufferImageCopy copy{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {attachment.aspect, attachment.level, attachment.layer, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {attachment.width, attachment.height, 1},
    };
    scheduler.Record([image_handle = image.GetImage(), host_handle = host->Handle(),
                      copy](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyImageToBuffer(image_handle, vk::ImageLayout::eTransferSrcOptimal, host_handle,
                                 1, &copy);
    });
    runtime.AccessBuffer(host.get(), 0, bytes, vk::PipelineStageFlagBits2::eCopy,
                         vk::AccessFlagBits2::eTransferWrite);
    return true;
}
} // namespace

bool RealVerifier::ReadImageA(const RealAttachment& attachment, u32 slot) {
    ImageCopies* copies = ImageCopiesFor(attachment, slot, false);
    return copies != nullptr && ReadImageToHost(scheduler, runtime, attachment, copies->host[1],
                                                copies->bytes);
}

bool RealVerifier::ReadImageB(const RealAttachment& attachment, u32 slot) {
    ImageCopies* copies = ImageCopiesFor(attachment, slot, false);
    return copies != nullptr && ReadImageToHost(scheduler, runtime, attachment, copies->host[2],
                                                copies->bytes);
}

namespace {
bool WriteImageFromHost(Scheduler& scheduler, Runtime& runtime, const RealAttachment& attachment,
                        const std::unique_ptr<VideoCore::Buffer>& host, u64 bytes) {
    if (attachment.image == nullptr || !host->Valid()) {
        return false;
    }
    VideoCore::Image& image = *attachment.image;
    const VideoCore::SubresourceRange range{{attachment.level, attachment.layer}, {1, 1}};
    scheduler.EndRendering();
    runtime.Transit(&image, vk::ImageLayout::eTransferDstOptimal,
                    vk::PipelineStageFlagBits2::eCopy,
                    vk::AccessFlagBits2::eTransferWrite, range);
    runtime.FlushBarriers();
    const vk::BufferImageCopy copy{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {attachment.aspect, attachment.level, attachment.layer, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {attachment.width, attachment.height, 1},
    };
    scheduler.Record([image_handle = image.GetImage(), host_handle = host->Handle(),
                      copy](vk::CommandBuffer cmdbuf) {
        cmdbuf.copyBufferToImage(host_handle, image_handle,
                                 vk::ImageLayout::eTransferDstOptimal, 1, &copy);
    });
    runtime.AccessBuffer(host.get(), 0, bytes, vk::PipelineStageFlagBits2::eCopy,
                         vk::AccessFlagBits2::eTransferRead);
    return true;
}
} // namespace

bool RealVerifier::RestoreImageSnapshot(const RealAttachment& attachment, u32 slot) {
    ImageCopies* copies = ImageCopiesFor(attachment, slot, false);
    if (copies == nullptr ||
        !WriteImageFromHost(scheduler, runtime, attachment, copies->host[0], copies->bytes)) {
        return false;
    }
    TransitionBack(*attachment.image, attachment);
    return true;
}

bool RealVerifier::RestoreImageA(const RealAttachment& attachment, u32 slot) {
    ImageCopies* copies = ImageCopiesFor(attachment, slot, false);
    if (copies == nullptr ||
        !WriteImageFromHost(scheduler, runtime, attachment, copies->host[1], copies->bytes)) {
        return false;
    }
    TransitionBack(*attachment.image, attachment);
    return true;
}

void RealVerifier::ReturnImageLayout(const RealAttachment& attachment) {
    if (attachment.image != nullptr) {
        TransitionBack(*attachment.image, attachment);
    }
}

bool RealVerifier::CompareDraw(u64 vs_hash, u64 ps_hash, const RealAttachment& attachment,
                               u32 slot, bool& differed) {
    ImageCopies* copies = ImageCopiesFor(attachment, slot, false);
    if (copies == nullptr) {
        return false;
    }
    const u64 bytes = copies->bytes;
    const u8* snapshot = copies->host[0]->mapped_data.data();
    const u8* a = copies->host[1]->mapped_data.data();
    const u8* b = copies->host[2]->mapped_data.data();
    copies->host[0]->Invalidate(0, bytes);
    copies->host[1]->Invalidate(0, bytes);
    copies->host[2]->Invalidate(0, bytes);

    // A stencil aspect is one byte per texel whatever the combined format says; the depth
    // aspect uses the depth classification (its stored codes).
    const FormatInfo info = copies->stencil ? FormatInfo{1, 8, Kind::Unorm, 1}
                                            : Classify(copies->format, attachment.texel_bytes);
    const u32 texel_bytes = copies->stencil ? 1 : attachment.texel_bytes;
    const u64 texels = u64(attachment.width) * attachment.height;
    u64 differing = 0;
    u64 max_code = 0;
    double max_float = 0.0;
    bool covered = false;
    std::array<u64, 8> samples{};
    u32 sample_count = 0;
    for (u64 i = 0; i < texels; ++i) {
        const u8* ta = a + i * texel_bytes;
        const u8* tb = b + i * texel_bytes;
        const u8* ts = snapshot + i * texel_bytes;
        if (!covered &&
            (std::memcmp(ta, ts, texel_bytes) != 0 || std::memcmp(tb, ts, texel_bytes) != 0)) {
            covered = true;
        }
        if (std::memcmp(ta, tb, texel_bytes) == 0) {
            continue;
        }
        ++differing;
        if (sample_count < samples.size()) {
            samples[sample_count++] = i;
        }
        if (info.kind == Kind::Float) {
            for (u32 c = 0; c < info.channels; ++c) {
                const float x = FloatComponent(ta, c, info);
                const float y = FloatComponent(tb, c, info);
                const double delta = std::fabs(double(x) - double(y));
                if (std::isfinite(delta)) {
                    max_float = std::max(max_float, delta);
                }
            }
        } else {
            max_code = std::max(max_code, TexelDelta(ta, tb, info));
        }
    }
    if (!covered) {
        return false;
    }
    differed |= differing != 0;
    {
        std::scoped_lock lock{mutex};
        DrawStat& stat = draw_stats[{vs_hash, ps_hash}];
        ++stat.draws;
        stat.pixels += differing;
        stat.total += texels;
        stat.max_code = std::max(stat.max_code, max_code);
        stat.max_float = std::max(stat.max_float, max_float);
        const bool first = draw_printed.insert({vs_hash, ps_hash}).second;
        if (differing != 0 || first) {
            std::printf("V2 verify2: draw vs %016llx ps %016llx %s: %llu of %llu pixels differ, "
                        "max code %llu, max float %g\n",
                        static_cast<unsigned long long>(vs_hash),
                        static_cast<unsigned long long>(ps_hash), SlotName(slot),
                        static_cast<unsigned long long>(differing),
                        static_cast<unsigned long long>(texels),
                        static_cast<unsigned long long>(max_code), max_float);
        }
        if (differing != 0 && sample_printed.insert({vs_hash, ps_hash}).second) {
            FormatInfo display = info;
            if (!copies->stencil && (copies->format == vk::Format::eD32Sfloat ||
                                     copies->format == vk::Format::eD32SfloatS8Uint)) {
                display.kind = Kind::Float; // the depth aspect's stored codes are floats
            }
            const bool packed10 = copies->format == vk::Format::eA2B10G10R10UnormPack32 ||
                                  copies->format == vk::Format::eA2R10G10B10UnormPack32;
            const u32 hex_width = HexWidth(display, packed10);
            for (u32 s = 0; s < sample_count; ++s) {
                const u8* ta = a + samples[s] * texel_bytes;
                const u8* tb = b + samples[s] * texel_bytes;
                ChannelValue va[4], vb[4];
                const u32 channels = DecodeChannels(ta, display, packed10, va);
                DecodeChannels(tb, display, packed10, vb);
                std::printf("V2 verify2:   %s texel %llu,%llu", SlotName(slot),
                            (unsigned long long)(samples[s] % attachment.width),
                            (unsigned long long)(samples[s] / attachment.width));
                for (u32 c = 0; c < channels; ++c) {
                    std::printf(" %c=%0*x(%g)/%0*x(%g)",
                                ChannelLabel(copies->format, c, copies->depth, copies->stencil),
                                int(hex_width), va[c].raw, double(va[c].value), int(hex_width),
                                vb[c].raw, double(vb[c].value));
                }
                std::printf("\n");
            }
        }
        std::fflush(stdout);
    }
    return true;
}

bool RealVerifier::SnapshotBuffer(const RealBufferRange& range, u32 slot) {
    if (range.buffer == nullptr || range.size == 0 || range.offset + range.size > range.buffer->SizeBytes()) {
        return false;
    }
    BufferCopies* copies = BufferCopiesFor(range.size, slot, true);
    if (copies == nullptr) {
        return false;
    }
    const vk::BufferCopy copy{range.offset, 0, range.size};
    runtime.CopyBuffer(range.buffer, copies->host[0].get(), {&copy, 1});
    return true;
}

bool RealVerifier::ReadBufferA(const RealBufferRange& range, u32 slot) {
    BufferCopies* copies = BufferCopiesFor(range.size, slot, false);
    if (copies == nullptr || range.offset + range.size > range.buffer->SizeBytes()) {
        return false;
    }
    const vk::BufferCopy copy{range.offset, 0, range.size};
    runtime.CopyBuffer(range.buffer, copies->host[1].get(), {&copy, 1});
    return true;
}

bool RealVerifier::ReadBufferB(const RealBufferRange& range, u32 slot) {
    BufferCopies* copies = BufferCopiesFor(range.size, slot, false);
    if (copies == nullptr || range.offset + range.size > range.buffer->SizeBytes()) {
        return false;
    }
    const vk::BufferCopy copy{range.offset, 0, range.size};
    runtime.CopyBuffer(range.buffer, copies->host[2].get(), {&copy, 1});
    return true;
}

bool RealVerifier::RestoreBufferSnapshot(const RealBufferRange& range, u32 slot) {
    BufferCopies* copies = BufferCopiesFor(range.size, slot, false);
    if (copies == nullptr || range.offset + range.size > range.buffer->SizeBytes()) {
        return false;
    }
    const vk::BufferCopy copy{0, range.offset, range.size};
    runtime.CopyBuffer(copies->host[0].get(), range.buffer, {&copy, 1});
    return true;
}

bool RealVerifier::RestoreBufferA(const RealBufferRange& range, u32 slot) {
    BufferCopies* copies = BufferCopiesFor(range.size, slot, false);
    if (copies == nullptr || range.offset + range.size > range.buffer->SizeBytes()) {
        return false;
    }
    const vk::BufferCopy copy{0, range.offset, range.size};
    runtime.CopyBuffer(copies->host[1].get(), range.buffer, {&copy, 1});
    return true;
}

bool RealVerifier::CompareBuffer(u64 cs_hash, const RealBufferRange& range, u32 slot,
                                 bool& differed) {
    BufferCopies* copies = BufferCopiesFor(range.size, slot, false);
    if (copies == nullptr || range.offset + range.size > range.buffer->SizeBytes()) {
        return false;
    }
    const u8* snapshot = copies->host[0]->mapped_data.data();
    const u8* a = copies->host[1]->mapped_data.data();
    const u8* b = copies->host[2]->mapped_data.data();
    copies->host[0]->Invalidate(0, range.size);
    copies->host[1]->Invalidate(0, range.size);
    copies->host[2]->Invalidate(0, range.size);
    u64 differing = 0;
    u64 max_delta = 0;
    bool covered = false;
    for (u64 i = 0; i < range.size; ++i) {
        if (!covered && (a[i] != snapshot[i] || b[i] != snapshot[i])) {
            covered = true;
        }
        if (a[i] == b[i]) {
            continue;
        }
        ++differing;
        max_delta = std::max<u64>(max_delta, u64(std::abs(s32(a[i]) - s32(b[i]))));
    }
    if (!covered) {
        return false;
    }
    differed |= differing != 0;
    {
        std::scoped_lock lock{mutex};
        ComputeStat& stat = compute_stats[cs_hash];
        ++stat.dispatches;
        stat.bytes += range.size;
        stat.differ += differing;
        stat.max_delta = std::max(stat.max_delta, max_delta);
        const bool first = compute_printed.insert(cs_hash).second;
        if (differing != 0 || first) {
            std::printf("V2 verify2: compute cs %016llx buffer %u: %llu of %llu bytes differ, "
                        "max %llu\n",
                        static_cast<unsigned long long>(cs_hash), slot,
                        static_cast<unsigned long long>(differing),
                        static_cast<unsigned long long>(range.size),
                        static_cast<unsigned long long>(max_delta));
            std::fflush(stdout);
        }
    }
    return true;
}

void RealVerifier::Summary() {
    std::scoped_lock lock{mutex};
    std::printf("V2 verify2: %zu draw programs and %zu compute programs compared\n", draw_stats.size(),
                compute_stats.size());
    for (const auto& [pair, stat] : draw_stats) {
        std::printf("V2 verify2:   vs %016llx ps %016llx: %llu draws, %llu of %llu pixels differ, "
                    "max code %llu, max float %g\n",
                    static_cast<unsigned long long>(pair.first),
                    static_cast<unsigned long long>(pair.second),
                    static_cast<unsigned long long>(stat.draws),
                    static_cast<unsigned long long>(stat.pixels),
                    static_cast<unsigned long long>(stat.total),
                    static_cast<unsigned long long>(stat.max_code), stat.max_float);
    }
    for (const auto& [hash, stat] : compute_stats) {
        std::printf("V2 verify2:   cs %016llx: %llu dispatches, %llu of %llu bytes differ, max %llu\n",
                    static_cast<unsigned long long>(hash),
                    static_cast<unsigned long long>(stat.dispatches),
                    static_cast<unsigned long long>(stat.differ),
                    static_cast<unsigned long long>(stat.bytes),
                    static_cast<unsigned long long>(stat.max_delta));
    }
    std::fflush(stdout);
}

} // namespace Vulkan::ShaderV2
