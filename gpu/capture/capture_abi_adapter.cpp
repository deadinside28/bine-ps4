// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Thin C++20 adapter routing `BineCap`, `BineTrace`, and `ImageDiff` over `<bine/gpu_upscale_abi.h>`.
#include <bine/gpu_upscale_abi.h>

#include <cstring>
#include <memory>
#include <utility>

#include "capture/binecap.h"
#include "capture/btrace.h"
#include "capture/image_diff.h"

namespace {

inline const BineGpuUpscaleApi* Api() noexcept {
    static const BineGpuUpscaleApi* cached = bine_gpu_upscale_get_api();
    return cached;
}

struct PackedCapRecord {
    BineCapRecordDesc desc{};
    std::vector<BineCapDescriptorDesc> descriptors;
    std::vector<BineCapConstSliceDesc> slices;
};

PackedCapRecord PackRecord(const BineCap::Record& r) {
    PackedCapRecord p{};
    p.descriptors.resize(r.descriptors.size());
    for (size_t i = 0; i < r.descriptors.size(); ++i) {
        p.descriptors[i].kind = static_cast<uint8_t>(r.descriptors[i].kind);
        p.descriptors[i].dword_count = r.descriptors[i].dword_count;
        p.descriptors[i].reg = r.descriptors[i].reg;
        std::memcpy(p.descriptors[i].dwords, r.descriptors[i].dwords.data(),
                    sizeof(p.descriptors[i].dwords));
    }
    p.slices.resize(r.constants.size());
    for (size_t i = 0; i < r.constants.size(); ++i) {
        p.slices[i].slot = r.constants[i].slot;
        p.slices[i].offset = r.constants[i].offset;
        p.slices[i].bytes = r.constants[i].bytes.empty() ? nullptr : r.constants[i].bytes.data();
        p.slices[i].byte_count = static_cast<uint64_t>(r.constants[i].bytes.size());
    }
    p.desc.struct_size = static_cast<uint32_t>(sizeof(p.desc));
    p.desc.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    p.desc.hash = r.hash;
    p.desc.stage = static_cast<uint8_t>(r.stage);
    p.desc.user_data_vertex = r.user_data_vertex ? 1u : 0u;
    p.desc.subgroup_size = r.subgroup_size;
    p.desc.user_data_mask = r.user_data_mask;
    for (size_t c = 0; c < 8; ++c) {
        p.desc.color_formats[c] = {r.color_formats[c].data_format, r.color_formats[c].num_format,
                                   r.color_formats[c].num_conversion,
                                   r.color_formats[c].export_format};
    }
    p.desc.code_dword_count = static_cast<uint32_t>(r.code.size());
    p.desc.code_dwords = r.code.empty() ? nullptr : r.code.data();
    p.desc.user_data_count = static_cast<uint32_t>(r.user_data.size());
    p.desc.user_data_dwords = r.user_data.empty() ? nullptr : r.user_data.data();
    p.desc.descriptor_count = static_cast<uint32_t>(p.descriptors.size());
    p.desc.descriptors = p.descriptors.empty() ? nullptr : p.descriptors.data();
    p.desc.constant_slice_count = static_cast<uint32_t>(p.slices.size());
    p.desc.constant_slices = p.slices.empty() ? nullptr : p.slices.data();
    return p;
}

BineCap::Record UnpackRecord(const BineCapRecordDesc& d) {
    BineCap::Record r{};
    r.stage = static_cast<BineCap::Stage>(d.stage);
    r.hash = d.hash;
    r.subgroup_size = d.subgroup_size;
    r.user_data_mask = d.user_data_mask;
    r.user_data_vertex = d.user_data_vertex != 0;
    for (size_t c = 0; c < 8; ++c) {
        r.color_formats[c] = {d.color_formats[c].data_format, d.color_formats[c].num_format,
                              d.color_formats[c].num_conversion, d.color_formats[c].export_format};
    }
    if (d.code_dword_count > 0 && d.code_dwords) {
        r.code.assign(d.code_dwords, d.code_dwords + d.code_dword_count);
    }
    if (d.user_data_count > 0 && d.user_data_dwords) {
        r.user_data.assign(d.user_data_dwords, d.user_data_dwords + d.user_data_count);
    }
    if (d.descriptor_count > 0 && d.descriptors) {
        r.descriptors.resize(d.descriptor_count);
        for (uint32_t i = 0; i < d.descriptor_count; ++i) {
            r.descriptors[i].kind = static_cast<BineCap::DescriptorKind>(d.descriptors[i].kind);
            r.descriptors[i].dword_count = d.descriptors[i].dword_count;
            r.descriptors[i].reg = d.descriptors[i].reg;
            std::memcpy(r.descriptors[i].dwords.data(), d.descriptors[i].dwords,
                        sizeof(d.descriptors[i].dwords));
        }
    }
    if (d.constant_slice_count > 0 && d.constant_slices) {
        r.constants.resize(d.constant_slice_count);
        for (uint32_t i = 0; i < d.constant_slice_count; ++i) {
            r.constants[i].slot = d.constant_slices[i].slot;
            r.constants[i].offset = d.constant_slices[i].offset;
            if (d.constant_slices[i].byte_count > 0 && d.constant_slices[i].bytes) {
                r.constants[i].bytes.assign(
                    d.constant_slices[i].bytes,
                    d.constant_slices[i].bytes + d.constant_slices[i].byte_count);
            }
        }
    }
    return r;
}

} // namespace

namespace BineCap {

const char* StageName(Stage stage) noexcept {
    return Api()->binecap_stage_name(static_cast<uint8_t>(stage));
}

bool ParseStage(std::string_view text, Stage& out) noexcept {
    uint8_t s = 0;
    if (!Api()->binecap_parse_stage(text.data(), text.size(), &s)) {
        return false;
    }
    out = static_cast<Stage>(s);
    return true;
}

bool ReadHeader(std::span<const u8> data, Header& out, std::string* error) {
    BineCapHeaderDesc hdr{};
    hdr.struct_size = sizeof(hdr);
    hdr.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    char err[512]{};
    if (!Api()->binecap_read_header(data.empty() ? (const uint8_t*)"" : data.data(), data.size(),
                                    &hdr, err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    out = {hdr.version, hdr.record_count, hdr.payload_size, hdr.payload_hash};
    return true;
}

bool Serialize(const File& file, std::vector<u8>& out, std::string* error) {
    std::vector<PackedCapRecord> packed;
    packed.reserve(file.records.size());
    for (const auto& r : file.records) packed.push_back(PackRecord(r));
    std::vector<BineCapRecordDesc> descs;
    descs.reserve(packed.size());
    for (const auto& p : packed) descs.push_back(p.desc);
    uint8_t* raw = nullptr;
    uint64_t sz = 0;
    char err[512]{};
    if (!Api()->binecap_serialize(descs.empty() ? nullptr : descs.data(),
                                  static_cast<uint32_t>(descs.size()), &raw, &sz, err,
                                  sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    out.assign(raw, raw + sz);
    Api()->capture_free_buffer(raw);
    return true;
}

bool Save(const std::string& path, const File& file, std::string* error) {
    std::vector<PackedCapRecord> packed;
    packed.reserve(file.records.size());
    for (const auto& r : file.records) packed.push_back(PackRecord(r));
    std::vector<BineCapRecordDesc> descs;
    descs.reserve(packed.size());
    for (const auto& p : packed) descs.push_back(p.desc);
    char err[512]{};
    if (!Api()->binecap_save(path.c_str(), descs.empty() ? nullptr : descs.data(),
                             static_cast<uint32_t>(descs.size()), err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    return true;
}

bool Deserialize(std::span<const u8> data, File& out, std::string* error) {
    char err[512]{};
    BineCapDecodedHandle dec = Api()->binecap_deserialize(
        data.empty() ? (const uint8_t*)"" : data.data(), data.size(), err, sizeof(err));
    if (!dec) {
        if (error) *error = err;
        return false;
    }
    const uint32_t count = Api()->binecap_decoded_count(dec);
    out.records.clear();
    out.records.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        BineCapRecordDesc d{};
        d.struct_size = sizeof(d);
        d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        if (Api()->binecap_decoded_get_record(dec, i, &d)) {
            out.records.push_back(UnpackRecord(d));
        }
    }
    Api()->binecap_decoded_destroy(dec);
    return true;
}

bool Load(const std::string& path, File& out, std::string* error) {
    char err[512]{};
    BineCapDecodedHandle dec = Api()->binecap_load(path.c_str(), err, sizeof(err));
    if (!dec) {
        if (error) *error = err;
        return false;
    }
    const uint32_t count = Api()->binecap_decoded_count(dec);
    out.records.clear();
    out.records.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        BineCapRecordDesc d{};
        d.struct_size = sizeof(d);
        d.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        if (Api()->binecap_decoded_get_record(dec, i, &d)) {
            out.records.push_back(UnpackRecord(d));
        }
    }
    Api()->binecap_decoded_destroy(dec);
    return true;
}

} // namespace BineCap

namespace BineTrace {

u64 PixelHash(std::span<const u8> rgba) {
    return Api()->btrace_pixel_hash(rgba.empty() ? nullptr : rgba.data(), rgba.size());
}

bool ReadHeader(std::span<const u8> data, Header& out, std::string* error) {
    BineTraceHeaderDesc hdr{};
    hdr.struct_size = sizeof(hdr);
    hdr.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    char err[512]{};
    if (!Api()->btrace_read_header(data.empty() ? (const uint8_t*)"" : data.data(), data.size(),
                                   &hdr, err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    out = {hdr.version, hdr.section_count, hdr.payload_size, hdr.payload_hash};
    return true;
}

namespace {

struct PackedTrace {
    std::vector<BineTraceSwitchDesc> switches;
    BineTraceEnvDesc env{};
    BineTraceFrameDesc frame{};
    std::vector<PackedCapRecord> packed_caps;
    std::vector<BineCapRecordDesc> cap_descs;
    std::vector<BineTraceRefImageDesc> images;
    BineTraceFileDesc desc{};
};

std::unique_ptr<PackedTrace> PackTrace(const File& file) {
    auto p = std::make_unique<PackedTrace>();
    p->desc.struct_size = sizeof(p->desc);
    p->desc.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    if (file.environment.has_value()) {
        const auto& e = *file.environment;
        p->switches.resize(e.switches.size());
        for (size_t i = 0; i < e.switches.size(); ++i) {
            p->switches[i] = {e.switches[i].name.c_str(), e.switches[i].value.c_str()};
        }
        p->env.struct_size = sizeof(p->env);
        p->env.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        p->env.vendor_id = e.vendor_id;
        p->env.device_id = e.device_id;
        p->env.driver_version = e.driver_version;
        p->env.switch_count = static_cast<uint32_t>(p->switches.size());
        p->env.gpu_name = e.gpu_name.c_str();
        p->env.bine_version = e.bine_version.c_str();
        p->env.git_hash = e.git_hash.c_str();
        p->env.switches = p->switches.empty() ? nullptr : p->switches.data();
        p->desc.environment = &p->env;
    }
    if (file.frame.has_value()) {
        const auto& f = *file.frame;
        p->frame.struct_size = sizeof(p->frame);
        p->frame.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        p->frame.frame_number = f.frame_number;
        p->frame.fps_x100 = f.fps_x100;
        p->frame.draws = f.draws;
        p->frame.v2_draws = f.v2_draws;
        p->frame.stage_a_us_x100 = f.stage_a_us_x100;
        p->frame.stage_b_us_x100 = f.stage_b_us_x100;
        p->frame.vram_used_mb = f.vram_used_mb;
        p->frame.ring_submits = f.ring_submits;
        p->frame.ring_waits = f.ring_waits;
        p->frame.gpu_waits = f.gpu_waits;
        p->desc.frame = &p->frame;
    }
    p->packed_caps.reserve(file.shaders.records.size());
    for (const auto& r : file.shaders.records) p->packed_caps.push_back(PackRecord(r));
    p->cap_descs.reserve(p->packed_caps.size());
    for (const auto& c : p->packed_caps) p->cap_descs.push_back(c.desc);
    p->desc.shader_record_count = static_cast<uint32_t>(p->cap_descs.size());
    p->desc.shader_records = p->cap_descs.empty() ? nullptr : p->cap_descs.data();

    p->images.resize(file.images.size());
    for (size_t i = 0; i < file.images.size(); ++i) {
        const auto& im = file.images[i];
        p->images[i].struct_size = sizeof(BineTraceRefImageDesc);
        p->images[i].abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
        p->images[i].name = im.name.c_str();
        p->images[i].width = im.width;
        p->images[i].height = im.height;
        p->images[i].format = static_cast<uint32_t>(im.format);
        p->images[i].pixel_hash = im.pixel_hash;
        p->images[i].pixels = im.pixels.empty() ? nullptr : im.pixels.data();
        p->images[i].pixel_byte_count = static_cast<uint64_t>(im.pixels.size());
    }
    p->desc.image_count = static_cast<uint32_t>(p->images.size());
    p->desc.images = p->images.empty() ? nullptr : p->images.data();
    return p;
}

void UnpackTrace(BineTraceDecodedHandle dec, File& out) {
    out = File{};
    BineTraceFileDesc view{};
    view.struct_size = sizeof(view);
    view.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    if (!Api()->btrace_decoded_get_view(dec, &view)) {
        return;
    }
    if (view.environment) {
        Environment e{};
        e.vendor_id = view.environment->vendor_id;
        e.device_id = view.environment->device_id;
        e.driver_version = view.environment->driver_version;
        if (view.environment->gpu_name) e.gpu_name = view.environment->gpu_name;
        if (view.environment->bine_version) e.bine_version = view.environment->bine_version;
        if (view.environment->git_hash) e.git_hash = view.environment->git_hash;
        for (uint32_t i = 0; i < view.environment->switch_count; ++i) {
            e.switches.push_back({view.environment->switches[i].name
                                      ? view.environment->switches[i].name
                                      : "",
                                  view.environment->switches[i].value
                                      ? view.environment->switches[i].value
                                      : ""});
        }
        out.environment = std::move(e);
    }
    if (view.frame) {
        out.frame = Frame{
            view.frame->frame_number,     view.frame->fps_x100,
            view.frame->draws,            view.frame->v2_draws,
            view.frame->stage_a_us_x100,  view.frame->stage_b_us_x100,
            view.frame->vram_used_mb,     view.frame->ring_submits,
            view.frame->ring_waits,       view.frame->gpu_waits,
        };
    }
    for (uint32_t i = 0; i < view.shader_record_count; ++i) {
        out.shaders.records.push_back(UnpackRecord(view.shader_records[i]));
    }
    for (uint32_t i = 0; i < view.image_count; ++i) {
        const auto& im = view.images[i];
        ReferenceImage ri{};
        if (im.name) ri.name = im.name;
        ri.width = im.width;
        ri.height = im.height;
        ri.format = static_cast<PixelFormat>(im.format);
        ri.pixel_hash = im.pixel_hash;
        if (im.pixel_byte_count > 0 && im.pixels) {
            ri.pixels.assign(im.pixels, im.pixels + im.pixel_byte_count);
        }
        out.images.push_back(std::move(ri));
    }
}

} // namespace

bool Serialize(const File& file, std::vector<u8>& out, std::string* error) {
    auto p = PackTrace(file);
    uint8_t* raw = nullptr;
    uint64_t sz = 0;
    char err[512]{};
    if (!Api()->btrace_serialize(&p->desc, &raw, &sz, err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    out.assign(raw, raw + sz);
    Api()->capture_free_buffer(raw);
    return true;
}

bool Save(const std::string& path, const File& file, std::string* error) {
    auto p = PackTrace(file);
    char err[512]{};
    if (!Api()->btrace_save(path.c_str(), &p->desc, err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    return true;
}

bool Deserialize(std::span<const u8> data, File& out, std::string* error) {
    char err[512]{};
    BineTraceDecodedHandle dec = Api()->btrace_deserialize(
        data.empty() ? (const uint8_t*)"" : data.data(), data.size(), err, sizeof(err));
    if (!dec) {
        if (error) *error = err;
        return false;
    }
    UnpackTrace(dec, out);
    Api()->btrace_decoded_destroy(dec);
    return true;
}

bool Load(const std::string& path, File& out, std::string* error) {
    char err[512]{};
    BineTraceDecodedHandle dec = Api()->btrace_load(path.c_str(), err, sizeof(err));
    if (!dec) {
        if (error) *error = err;
        return false;
    }
    UnpackTrace(dec, out);
    Api()->btrace_decoded_destroy(dec);
    return true;
}

} // namespace BineTrace

namespace ImageDiff {

bool Compare(const Image& candidate, const Image& reference, Metrics& out, std::string* error) {
    BineImageDiffImageDesc c{sizeof(c), BINE_GPU_UPSCALE_ABI_VERSION, candidate.width,
                             candidate.height,
                             candidate.rgba.empty() ? nullptr : candidate.rgba.data(),
                             static_cast<uint64_t>(candidate.rgba.size())};
    BineImageDiffImageDesc r{sizeof(r), BINE_GPU_UPSCALE_ABI_VERSION, reference.width,
                             reference.height,
                             reference.rgba.empty() ? nullptr : reference.rgba.data(),
                             static_cast<uint64_t>(reference.rgba.size())};
    BineImageDiffMetrics m{};
    m.struct_size = sizeof(m);
    m.abi_version = BINE_GPU_UPSCALE_ABI_VERSION;
    char err[512]{};
    if (!Api()->image_diff_compare(&c, &r, &m, err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    out = {m.max_abs_diff,     m.differing_pixels, m.differing_fraction, m.mean_abs_error,
           m.psnr,             m.ssim,             m.delta_e};
    return true;
}

Image DiffMap(const Image& candidate, const Image& reference) {
    if (!candidate.Valid() || !reference.Valid() || candidate.width != reference.width ||
        candidate.height != reference.height) {
        return {};
    }
    BineImageDiffImageDesc c{sizeof(c), BINE_GPU_UPSCALE_ABI_VERSION, candidate.width,
                             candidate.height, candidate.rgba.data(),
                             static_cast<uint64_t>(candidate.rgba.size())};
    BineImageDiffImageDesc r{sizeof(r), BINE_GPU_UPSCALE_ABI_VERSION, reference.width,
                             reference.height, reference.rgba.data(),
                             static_cast<uint64_t>(reference.rgba.size())};
    Image res{candidate.width, candidate.height, std::vector<u8>(candidate.rgba.size())};
    if (!Api()->image_diff_build_map(&c, &r, res.rgba.data(), res.rgba.size())) {
        return {};
    }
    return res;
}

namespace {
bool LoadKind(const std::string& path, int32_t kind, Image& out, std::string* error) {
    uint32_t w = 0, h = 0;
    uint8_t* raw = nullptr;
    uint64_t sz = 0;
    char err[512]{};
    if (!Api()->image_diff_load_file(path.c_str(), kind, &w, &h, &raw, &sz, err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgba.assign(raw, raw + sz);
    Api()->capture_free_buffer(raw);
    return true;
}

bool SaveKind(const std::string& path, int32_t kind, const Image& image, std::string* error) {
    BineImageDiffImageDesc d{sizeof(d), BINE_GPU_UPSCALE_ABI_VERSION, image.width, image.height,
                             image.rgba.empty() ? nullptr : image.rgba.data(),
                             static_cast<uint64_t>(image.rgba.size())};
    char err[512]{};
    if (!Api()->image_diff_save_file(path.c_str(), kind, &d, err, sizeof(err))) {
        if (error) *error = err;
        return false;
    }
    return true;
}
} // namespace

bool LoadPpm(const std::string& path, Image& out, std::string* error) {
    return LoadKind(path, BINE_CAPTURE_IMAGE_PPM, out, error);
}
bool SavePpm(const std::string& path, const Image& image, std::string* error) {
    return SaveKind(path, BINE_CAPTURE_IMAGE_PPM, image, error);
}
bool LoadPam(const std::string& path, Image& out, std::string* error) {
    return LoadKind(path, BINE_CAPTURE_IMAGE_PAM, out, error);
}
bool SavePam(const std::string& path, const Image& image, std::string* error) {
    return SaveKind(path, BINE_CAPTURE_IMAGE_PAM, image, error);
}
bool Load(const std::string& path, Image& out, std::string* error) {
    return LoadKind(path, BINE_CAPTURE_IMAGE_AUTO, out, error);
}

} // namespace ImageDiff
