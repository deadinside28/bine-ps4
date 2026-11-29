// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// v2-features: one line of translation features per cached program, for the frame bisection's
// denylist. Reads the cache's .in records (no game run), translates them with the old frontend
// and the v2 fragment stage state, and decodes the machine code for instruction classes. The
// output is a TSV the bisection compares between corrupted and clean programs.
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gcn/sharps.h"
#include "render/shader_capture.h"
#include "render/shader_rebuild_internal.h"
#include "render/v2_stage_info.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/v2/decode/decode.h"
#include "shader/v2/decode/mimg_modifiers.h"
#include "shader/v2/spirv/spirv.h"

extern bool g_bb_assert_throws;

namespace Vulkan::ShaderV2 {
bool BuildFragmentStageInfo(const Shader::Info& info, const Shader::RuntimeInfo& runtime,
                            const Shader::Profile& profile, std::span<const u32> code,
                            GcnV2::Spirv::FragmentStageInfo& out, std::string& reason);
}

namespace {

namespace fs = std::filesystem;
using GcnV2::Encoding;
using GcnV2::Inst;
using GcnV2::MimgModifier;

constexpr u32 MimgBit(MimgModifier modifier) {
    return 1u << u32(modifier);
}

bool Has(std::string_view name, std::string_view part) {
    return name.find(part) != std::string_view::npos;
}

struct Features {
    u32 exp_mrt_mask = 0;
    u32 exp_compr = 0;
    u32 exp_vm = 0;
    u32 exp_z = 0;
    u32 lds = 0;
    u32 lds_read = 0;
    u32 lds_write = 0;
    u32 gds = 0;
    u32 vintrp = 0;
    u32 vintrp_mov = 0;
    u32 pack = 0;
    u32 unpack = 0;
    u32 img_sample = 0;
    u32 img_sample_d = 0;
    u32 img_sample_l = 0;
    u32 img_sample_b = 0;
    u32 img_sample_c = 0;
    u32 img_gather = 0;
    u32 img_load = 0;
    u32 img_store = 0;
    u32 img_lod = 0;
    u32 img_grad = 0;
    u32 img_dmask_max = 0;
    u32 mubuf = 0;
    u32 mubuf_load = 0;
    u32 mubuf_store = 0;
    u32 mtbuf = 0;
    u32 smrd = 0;
    u32 saveexec = 0;
    u32 cbr_exec = 0;
    u32 vm_narrowed = 0;
};

Features DecodeFeatures(std::span<const u32> code) {
    Features f;
    bool narrowed = false;
    std::vector<Inst> insts;
    GcnV2::DecodeError error;
    const auto bytes = std::span<const u8>{reinterpret_cast<const u8*>(code.data()),
                                           code.size() * sizeof(u32)};
    if (!GcnV2::DecodeProgram(bytes, insts, &error)) {
        std::fprintf(stderr, "decode: %u: %s\n", error.offset, error.message.c_str());
        return f;
    }
    for (const Inst& inst : insts) {
        const std::string_view name{inst.name != nullptr ? inst.name : ""};
        if (Has(name, "SAVEEXEC_B64")) {
            ++f.saveexec;
            narrowed = true;
        } else if (Has(name, "S_CBRANCH_EXECZ")) {
            ++f.cbr_exec;
        }
        if (inst.dst_count != 0 && inst.dst[0].field == GcnV2::OperandField::ExecLo) {
            narrowed = false;
        }
        if (inst.encoding == Encoding::EXP) {
            const auto& exp = inst.control.exp;
            if (exp.en != 0 && exp.target < 8) {
                f.exp_mrt_mask |= 1u << exp.target;
            }
            if (exp.en != 0 && exp.target == 8) {
                f.exp_z = 1;
            }
            f.exp_compr += exp.compr != 0;
            f.exp_vm += exp.vm != 0;
            if (exp.vm != 0 && narrowed) {
                ++f.vm_narrowed;
            }
        } else if (inst.encoding == Encoding::VINTRP) {
            ++f.vintrp;
            f.vintrp_mov += Has(name, "MOV");
        } else if (inst.encoding == Encoding::DS) {
            ++f.lds;
            f.lds_read += Has(name, "READ");
            f.lds_write += Has(name, "WRITE");
            f.gds += inst.control.ds.gds != 0;
        } else if (inst.encoding == Encoding::MUBUF) {
            ++f.mubuf;
            f.mubuf_load += Has(name, "LOAD");
            f.mubuf_store += Has(name, "STORE");
        } else if (inst.encoding == Encoding::MTBUF) {
            ++f.mtbuf;
        } else if (inst.encoding == Encoding::SMRD) {
            ++f.smrd;
        } else if (inst.encoding == Encoding::MIMG) {
            const auto& mimg = inst.control.mimg;
            const u32 mods = u32(mimg.mod);
            f.img_lod += (mods & (MimgBit(MimgModifier::Lod) | MimgBit(MimgModifier::LodBias) |
                                  MimgBit(MimgModifier::LodClamp) |
                                  MimgBit(MimgModifier::Level0))) != 0;
            f.img_grad += (mods & (MimgBit(MimgModifier::Derivative) |
                                   MimgBit(MimgModifier::CoarseDerivative))) != 0;
            f.img_dmask_max =
                std::max(f.img_dmask_max, u32(std::popcount(u32(mimg.dmask))));
            if (Has(name, "GATHER")) {
                ++f.img_gather;
            } else if (Has(name, "SAMPLE")) {
                ++f.img_sample;
                f.img_sample_d += Has(name, "_D");
                f.img_sample_l += Has(name, "_L");
                f.img_sample_b += Has(name, "_B");
                f.img_sample_c += Has(name, "_C");
            } else if (Has(name, "LOAD")) {
                ++f.img_load;
            } else if (Has(name, "STORE")) {
                ++f.img_store;
            }
        }
        if (Has(name, "PK_") || Has(name, "V_PK") || Has(name, "V_CVT_PK")) {
            ++f.pack;
        }
        if (Has(name, "UNPACK")) {
            ++f.unpack;
        }
    }
    return f;
}

struct Translation {
    bool translated = false;
    u32 mrt_mask = 0;
    bool discard = false;
    bool fp16 = false;
    bool fp64 = false;
    u32 buffers = 0, images = 0, samplers = 0;
    u32 cube = 0, depth = 0, arrays = 0, r128 = 0, native = 0;
    Shader::RuntimeInfo runtime{};
    GcnV2::Spirv::FragmentStageInfo fragment{};
    bool fragment_ok = false;
    std::string fragment_reason;
};

Translation Translate(BbShaderCapture::Input& in, const Shader::Profile& profile) {
    Translation out;
    BbShaderRebuild::GuestMemory memory;
    auto regions = in.regions;
    regions.push_back({in.pgm_base, std::vector<u8>(reinterpret_cast<const u8*>(in.code.data()),
                                                    reinterpret_cast<const u8*>(in.code.data()) +
                                                        in.code.size() * sizeof(u32))});
    if (!memory.Map(regions)) {
        return out;
    }
    out.runtime = in.runtime_info;
    out.runtime.NormalizeColorBuffers(profile.needs_unorm_fixup);
    if (in.hw_stage == Shader::HwStage::Geometry) {
        out.runtime.hw.gs.vs_copy = in.vs_copy;
    }
    const std::span<const u32> guest_code{reinterpret_cast<const u32*>(in.pgm_base),
                                          in.code.size()};
    Shader::Info info{in.hw_stage, in.sw_stage,
                      Shader::ShaderParams{std::span<const u32, 16>{in.user_data}, guest_code,
                                           in.pgm_hash}};
    Shader::flat_buf_replay = &in.flat;
    try {
        // The v2 front end names the stage, exactly as the renderer does (14C: no v1 left).
        if (!Vulkan::PopulateInfoFromV2(info, guest_code, out.runtime, profile)) {
            Shader::flat_buf_replay = nullptr;
            std::fprintf(stderr, "translate %#llx: the v2 front end refused it\n",
                         static_cast<unsigned long long>(in.pgm_hash));
            return out;
        }
        out.translated = true;
    } catch (const std::exception& e) {
        Shader::flat_buf_replay = nullptr;
        std::fprintf(stderr, "translate %#llx: %s\n",
                     static_cast<unsigned long long>(in.pgm_hash), e.what());
        return out;
    }
    Shader::flat_buf_replay = nullptr;
    info.flattened_ud_buf = in.flat;
    out.mrt_mask = info.mrt_mask;
    out.discard = info.has_discard;
    out.fp16 = info.uses_fp16;
    out.fp64 = info.uses_fp64;
    out.buffers = u32(info.buffers.size());
    out.images = u32(info.images.size());
    out.samplers = u32(info.samplers.size());
    for (const auto& image : info.images) {
        if (image.is_depth) {
            ++out.depth;
            continue;
        }
        out.cube += image.GetSharp(info).type == u64(::Gcn::ImageType::Cube);
        out.arrays += image.is_array;
        out.r128 += image.is_r128;
        out.native += image.needs_native;
    }
    if (in.hw_stage == Shader::HwStage::Fragment) {
        out.fragment_ok = Vulkan::ShaderV2::BuildFragmentStageInfo(
            info, out.runtime, profile, guest_code, out.fragment, out.fragment_reason);
    }
    return out;
}

void PrintLine(u64 hash, const BbShaderCapture::Input& in, const Features& f,
               const Translation& t) {
    const auto& fs = t.runtime.hw.fs;
    const auto& frag = t.fragment;
    u32 flat_inputs = 0;
    for (u32 i = 0; i < frag.num_inputs && t.fragment_ok; ++i) {
        flat_inputs += frag.inputs[i].is_flat;
    }
    u32 persp = frag.persp_sample || frag.persp_center || frag.persp_centroid ||
                frag.persp_pull_model;
    u32 linear = frag.linear_sample || frag.linear_center || frag.linear_centroid;
    u32 centroid = frag.persp_centroid || frag.linear_centroid;
    u32 sample = frag.persp_sample || frag.linear_sample;
    u32 pos = u32(frag.pos_x) | (u32(frag.pos_y) << 1) | (u32(frag.pos_z) << 2) |
              (u32(frag.pos_w) << 3);
    std::string fmts;
    for (u32 cb = 0; cb < Shader::MaxColorBuffers; ++cb) {
        if ((t.mrt_mask & (1u << cb)) == 0) {
            continue;
        }
        const auto& color = fs.color_buffers[cb];
        if (!fmts.empty()) {
            fmts += ',';
        }
        fmts += std::to_string(cb) + ":" + std::to_string(u32(color.data_format)) + "/" +
                std::to_string(u32(color.num_format)) + "/" +
                std::to_string(u32(color.export_format));
    }
    std::string interp;
    for (u32 i = 0; i < frag.num_inputs && t.fragment_ok; ++i) {
        if (i != 0) {
            interp += ',';
        }
        interp += frag.inputs[i].is_flat ? "F" : "S";
        interp += frag.inputs[i].is_default ? "D" : "P";
    }
    std::cout << std::hex << hash << std::dec << '\t' << u32(in.hw_stage) << '\t' << t.translated
              << '\t' << std::popcount(t.mrt_mask) << '\t' << t.discard << '\t' << f.exp_z << '\t'
              << std::popcount(f.exp_compr) << '\t' << std::popcount(f.exp_vm) << '\t'
              << u32(fs.mrtz_mask) << '\t' << frag.num_inputs << '\t' << flat_inputs << '\t'
              << persp << '\t' << linear << '\t' << centroid << '\t' << sample << '\t' << pos
              << '\t' << frag.front_face_all_bits << '\t' << f.img_gather << '\t' << f.img_lod
              << '\t' << f.img_grad << '\t' << f.lds << '\t' << f.lds_read << '\t'
              << f.lds_write << '\t' << f.gds << '\t' << f.vintrp << '\t' << f.vintrp_mov
              << '\t' << f.pack << '\t' << f.unpack << '\t' << f.img_sample << '\t'
              << f.img_sample_d << '\t' << f.img_sample_l << '\t' << f.img_sample_b << '\t'
              << f.img_sample_c << '\t' << f.img_load << '\t' << f.img_store << '\t'
              << f.img_dmask_max << '\t' << t.cube << '\t' << t.depth << '\t' << t.buffers
              << '\t' << t.images << '\t' << t.samplers << '\t' << t.fp16 << '\t' << t.fp64 << '\t' << t.arrays << '\t' << t.r128 << '\t' << t.native
              << '\t' << f.mubuf << '\t' << f.mubuf_load << '\t' << f.mubuf_store << '\t'
              << f.mtbuf << '\t' << f.smrd << '\t' << f.saveexec << '\t' << f.cbr_exec << '\t'
              << f.vm_narrowed << '\t' << fmts << '\t' << interp << '\n';
}

void PrintOps(u64 hash, std::span<const u32> code) {
    std::vector<Inst> insts;
    if (!GcnV2::DecodeProgram(
            std::span<const u8>{reinterpret_cast<const u8*>(code.data()),
                                code.size() * sizeof(u32)},
            insts)) {
        std::printf("%016llx\tdecode_failed\n", static_cast<unsigned long long>(hash));
        return;
    }
    std::map<std::string, u32> counts;
    for (const Inst& inst : insts) {
        ++counts[inst.name != nullptr ? inst.name : "?"];
    }
    std::printf("%016llx\t", static_cast<unsigned long long>(hash));
    bool first = true;
    for (const auto& [name, count] : counts) {
        std::printf("%s%s=%u", first ? "" : ",", name.c_str(), count);
        first = false;
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    bool ops = false;
    int arg = 1;
    if (argc > 1 && std::strcmp(argv[1], "--ops") == 0) {
        ops = true;
        arg = 2;
    }
    if (argc < arg + 2) {
        std::fprintf(stderr, "usage: %s [--ops] CACHE_DIR HASH...\n", argv[0]);
        return 2;
    }
    g_bb_assert_throws = true;
    Shader::Profile profile{};
    profile.max_shared_memory_size = 65536;
    profile.subgroup_size = 64;
    profile.support_int16 = profile.support_float16 = true;
    profile.support_int64 = profile.support_float64 = true;
    profile.supports_image_load_store_lod = true;
    profile.supports_native_cube_calc = true;
    profile.supports_trinary_minmax = true;
    std::map<u64, std::string> wanted;
    for (int i = arg + 1; i < argc; ++i) {
        wanted[std::strtoull(argv[i], nullptr, 16)] = argv[i];
    }
    const fs::path dir{argv[arg]};
    if (!ops) {
        std::printf(
            "hash\tstage\ttranslated\tmrt\tdiscard\tz_export\tcompr\tvm\tmrtz\tnum_inputs\t"
            "flat_inputs\tpersp\tlinear\tcentroid\tsample\tpos_xyzw\tfrontface\tgather\tlod\tgrad\t"
            "lds\tlds_read\tlds_write\tgds\tvintrp\tvintrp_mov\tpack\tunpack\tsample\tsample_d\t"
            "sample_l\tsample_b\tsample_c\tload\tstore\tdmask\tcube\tdepth\tbuffers\timages\t"
            "samplers\tfp16\tfp64\timg_array\timg_r128\timg_native\tmubuf\tmubuf_load\tmubuf_store\t"
        "mtbuf\tsmrd\tsaveexec\tcbr_exec\tvm_narrowed\tmrt_fmts\tinterp\n");
    }
    for (const auto& entry : fs::directory_iterator{dir}) {
        if (entry.path().extension() != ".in") {
            continue;
        }
        BbShaderCapture::Input in;
        if (!BbShaderCapture::ReadInput(BbShaderRebuild::ReadFile(entry.path()), in)) {
            continue;
        }
        if (!wanted.empty() && !wanted.contains(in.pgm_hash)) {
            continue;
        }
        if (in.perm_idx != 0) {
            continue;
        }
        const auto code = std::span<const u32>{in.code};
        if (ops) {
            PrintOps(in.pgm_hash, code);
        } else {
            PrintLine(in.pgm_hash, in, DecodeFeatures(code), Translate(in, profile));
        }
    }
    return 0;
}
